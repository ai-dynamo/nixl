# RPC design

This is the reference for Manager/NSClient RPC design and current limitations.
Both TCP transports and the Global business adapters are implemented.
NSClient's binary starts the orchestrator and NIXL transfer engine
after registration, then serves connectors on its IPC socket path. Session resume/rejoin,
replay, and heartbeat messages are not implemented.

## Wire contract

- [manager.proto](../crates/types/proto/manager.proto) defines protobuf messages,
  generated with `prost-build`. Each TCP frame has a four-byte unsigned big-endian
  payload length. `max_frame_bytes` excludes the prefix and is checked before
  allocation. Partial reads/writes retain their progress; a frame finishes before
  another is written. Requests and responses flow independently in both directions.
- The first exchange is RegisterRequest/RegisterResponse, with envelope session
  and sequence zero. Registered carries nonzero peer and session IDs. Normal
  messages must match the active session and use a nonzero sequence. Both sides
  check protocol version 2 before activation.
- A `SlotRef` carries the peer, segment, pool epoch, and allocation serial for
  either allocation authority. A `SlotBufferRef` adds the offset and payload
  length. Connector IPC version 2 carries the same identity in PUT and UPSERT
  completion records.
- Both Register messages advertise `incoming_request_queue_capacity` for this
  connection. RegisterRequest and successful RegisterResponse require a nonzero
  value. The RPC layer fills it from configuration, independently of business data.
- Both Register messages advertise `max_frame_bytes`, the sender's receive limit
  for an encoded protobuf message, excluding its four-byte prefix. It must be
  nonzero in RegisterRequest and successful RegisterResponse. Each side
  caps outgoing frames at the minimum of its configured limit and the peer's
  advertisement. Its reader keeps the local configured receive limit.
- RegisterRequest carries a nonempty `client_id`, generated once at NSClient RPC
  construction and reused on reconnect: Unix time in nanoseconds, process ID, and
  `client_id_suffix` (hostname when unset), separated by commas. Manager treats the
  string as opaque. PeerId is assigned separately during registration.
- The NSClient binary gives its NIXL agent a separate creation-time/PID/hostname
  label from the same helper. Agent names identify transport endpoints and must
  differ across nodes; a shared name would make remote memory look local.
- Each endpoint allocates request sequences under its queue mutex from a
  per-session `u64` counter starting at one. Responses copy their request's session
  and sequence. Allocating a sequence does not reserve queue capacity.
  Requests are sent in allocation order. Rejected submissions can leave gaps,
  and responses can interleave with requests. Sequence wraparound is outside
  scope. Payload type distinguishes requests from responses despite independent
  sequence spaces.
- Each StartPut, Commit, or AbortPut has its own request sequence. Commit and
  AbortPut also carry `mutation_request_seq`, identifying the original StartPut.
- StartGetRequest carries the caller's destination capacity in bytes. Manager
  returns `buffer_too_small` with the required value length before acquiring a
  reader if the value cannot fit. No CompletionNotif is needed for that response.
- Every request expects one response. CompletionNotif, WriteFailed, and
  ReleaseAuthorization use GenericResponse SUCCESS after business processing.
  Generic FAILURE, OVERLOADED, or DROPPED can replace a typed response; `reason`
  remains available. Operation-specific failure semantics are still open.

## Runtime and business interface

Each endpoint owns one dedicated OS thread with a Tokio current-thread runtime.
It handles encoding, socket I/O, registration, timers, and connection lifecycle.
The Manager runs a listener task and one task per accepted connection; NSClient
runs one connect/register/active/retry loop. Manager business logic runs on separate
workers. NSClient’s integrated adapter handles inbound messages on the socket
thread after the transport releases its locks.

After registration, each TCP connection reads ahead into a reusable buffer.
The framer returns complete buffered frames without another socket read. When
it needs more bytes and has reached the end of the buffer, it moves unread bytes
to the front. A frame that exceeds the buffer capacity, including the four-byte
prefix, uses a separate allocation after validating the payload length.
Registration uses exact reads. If the read-ahead buffer allocation fails, RPC
logs a warning and uses exact reads for that connection. Each receive turn
handles up to `RpcConfig.receive_batch_frames` frames (default 32) before
polling other work. Set it with `--receive-batch-frames` on either endpoint or
`rpc_receive_batch_frames` in NSClient's TOML; zero is rejected. Complete frames
left in the buffer can be handled without another socket read. The Manager
queues the valid frames in wire order under one lock, then notifies waiting
consumers. If a frame is invalid, the Manager queues the valid prefix and
applies the usual disconnect rules: queued responses are still delivered, and
requests from the closed connection that no worker has taken are discarded.

`RpcConfig.read_ahead_bytes` sets the buffer capacity per connection and defaults
to 32 KiB. Both executables accept `--read-ahead-bytes` in bytes. NSClient's
`rpc_read_ahead_bytes` TOML key also accepts size strings such as `"64KiB"`.
RPC raises a nonzero value below four bytes to the size of the frame header and
logs a warning. This local setting is independent of the advertised frame
limit and the operating system socket buffer sizes.

Once registered, each connection encodes ready outgoing frames into a reusable
send buffer. `RpcConfig.send_batch_bytes` sets the capacity per connection
(default 32 KiB). Both executables accept `--send-batch-bytes` in bytes.
NSClient also accepts `rpc_send_batch_bytes` in TOML as a byte count or a size
string. RPC raises nonzero values below four bytes to fit the frame header and
logs a warning.

The byte budget includes frame headers. `RpcConfig.send_batch_frames` caps the
frame count to bound queue and encoding work even when frames are small. The
default is 32. Set it with `--send-batch-frames` on either endpoint or
`rpc_send_batch_frames` in NSClient's TOML. The writer sends the batch as soon
as it can and keeps the offset when the socket accepts only part of it. A
frame that exceeds the batch capacity uses temporary storage and goes out
alone, subject to the negotiated frame size limit. Selecting messages from the
queue and encoding them into the batch use the same admission rule, so every
selected message fits when it is encoded. Registration sends one frame.

The Manager and standalone NSClient (`start()`) use separate incoming request and
response queues and one mixed outgoing queue. Consumers can dequeue synchronously
or poll. Condition variables wake blocked consumers, and Tokio Notify wakes the
I/O worker. Manager frame delivery signals a condition variable only when a
consumer is blocked on it, since each signal is a futex syscall on Linux.
Integrated NSClient startup (`start_with_handler`) delivers inbound messages
directly through `InboundHandler` (`request`, `response`, `stopped`).
Both incoming queue receivers report disconnection, including handles obtained
before startup, and blocked receivers wake. Outgoing messages still use the queue.

One mutex per RPC instance protects queues and session transitions. Socket I/O
and encoding happen outside the lock. A separate credit pool protects reservation
counts, so dropping a credit never takes the queue mutex.

Request submission has two steps. NSClient's
`reserve_credits(session_id, count)` and Manager's
`reserve_credits(peer_id, session_id, count)` return a vector of owned
`RequestCredit` objects. Reservation succeeds for all requested credits or reserves
nothing. Zero returns an empty vector after checking the binding. Insufficient
capacity returns Overloaded; before initial registration, reservation returns
NotConnected.

Each typed request method takes one credit and the request payload, and returns a
RequestSeq when queued. The credit supplies the destination and session; it cannot
be cloned or used on another RPC instance. Submission validates the current binding
and size under the queue mutex. `SubmitError` returns both the local RpcError and
the original credit, allowing retry or release. Errors include InvalidCredit,
NotConnected, StaleSession, Stopped, and MessageTooLarge. Capacity exhaustion is
reported when reserving credits; a valid reserved submission has outgoing space.

The credit travels with the queued request, the send batch, the sent
request entry, and finally its `IncomingResponse`. A queue consumer takes ownership
on dequeue. In inline mode the adapter takes ownership when its response handler
is called. In either case the reservation stays live until its owner drops the
credit or reuses it for another request in the session. NSClient registration
notifications carry no credit (`IncomingResponse.credit` is `None`). Ordinary
NSClient responses carry `Some(credit)`, and Manager responses carry a credit directly.

NSClient’s `ManagerConnection` implements the business `ManagerPort`. It installs
the handler before starting the socket worker. That worker calls the handler
serially and without transport locks. Submission takes the adapter lock before
the RPC lock whenever both are needed. The handler may enqueue a reply or submit
cleanup for a late placement or acquisition. Waiting for network progress on the
same connection would block the worker that must make that progress. Once the
router and `LocalSlots` are attached, the handler applies `ReleaseAuthorization`
inline on `LocalSlots` and routes `InstallReadFence` and `ResolveReadFence` to
key shards; before attach, the handler rejects incoming requests through their
responders. This inline delivery
replaces the two `nsclient-manager-*` threads. When the worker exits, `stopped()`
calls `fail()` to signal unexpected termination. TRACE logging on this path also
runs on the socket thread. Disable TRACE when measuring latency and throughput.

`reserve_credits(session, count)` returns an opaque `ManagerReservation` handle.
The adapter's credit-bounded pending table records reservation owners and request
context under the same lock as submission. It returns credits before routing domain
responses and consumes notification acknowledgements itself. The
[business capacity contract](manager-capacity-integration.md) defines per-operation
reservations, frame-size checks, cleanup ownership, and admission errors.

Manager's `business::Manager` connects one worker per request queue to the shared
`ManagerService`, plus one single-threaded outbound/response actor on
`nixl-store-manager-responses`. Request workers run `ManagerService` concurrently
through its shard locks. Request workers queue `SizeQuery` and
`StableMetadataQuery` replies directly on the TCP responder. Those replies can
overtake earlier replies or Manager-initiated requests waiting in the actor
because those actions cannot change how the same peer interprets or acts on
the query reply. Other post-registration replies (including parked `Clear` and
`Commit` responders) and Manager-initiated Local requests (`InstallReadFence`,
`ResolveReadFence`, `ReleaseAuthorization`) flow through an unbounded business
MPSC into the actor. `SlotTable` and `ClearHandler` emit
`ManagerOutbound` actions via callback while holding their locks, so causal
ordering is preserved without mutexes on outbound state: for example, a plain
Local Clear using `InstallReadFence(Remove)` queues `ClearResponse` before
`ReleaseAuthorization`, and an Update commit queues `CommitResponse` before
follow-up fence resolution and release. When a Clear instead takes over an
Update's `Hold` fence, `ReleaseAuthorization` can be queued as soon as readers
drain while `ClearResponse` waits for `ReadFenceResolved`, so the owner may see
the release authorization first. `SlotTable` owns the in-flight read-fence
lifecycle per Local binding (`Clear` cancelling a Local `Update` takes over its
active fence, and `RestoreOld` is emitted under the object-shard lock before any
subsequent `InstallReadFence` on the same key can be queued). The actor runs a
current-thread Tokio `select!` loop over the business MPSC and
`ResponseQueue::recv()`, reserves RPC wire credits lazily (one credit per
in-flight Manager-initiated request, bounded by
`RpcConfig.incoming_response_queue_capacity`, default
1024), and queues excess Manager-initiated requests per peer in FIFO
order for round-robin flushing as replies return credits. Per-peer FIFO applies
only to Manager-initiated requests: client replies bypass the credit queue and
can overtake a Manager-initiated request that is waiting for a wire credit.
NSClient's Local handler must process `InstallReadFence` and `ResolveReadFence`
for the same key in wire order, and accept `CommitResponse(LocalPublish)` on a
same-owner Local update before `ResolveReadFence(ReplaceWith)` arrives. Because
a reply can overtake a waiting resolve, the owner may already have published a
newer binding for the key when the resolve arrives. `ResolveReadFence` therefore
names the fenced slot (`old_slot_ref`): the owner changes its entry for the key
only while that entry still names that slot, and otherwise only lifts the fence.
Neither side waits for a peer response inside a request worker. Conversion and
business ownership remain outside the TCP transport.

`Manager::start(rpc_config, business_config)` takes `RpcConfig` for transport and
`business::ManagerConfig` for business settings. The latter configures object,
slot, and peer shard counts, the per-key retained-generation limit, the per-peer
Global slot limit, placement policy, and key/namespace length limits.
`ManagerConfig::default()` uses 16 shards per table, two retained generations per
key, 1,048,576 Global slots per peer, LocalFirst placement, and key/namespace limits
of 4096/1024 bytes. Zero shard counts or a zero generation limit return `InvalidInput`
before TCP starts. A zero slot limit still permits peers that advertise no segments.
Local workflow backpressure (bounding active Local fences and queued outbound
work) will be added alongside the Local `Update` and `Clear` service paths. The
binary uses the business defaults.

Business logic can request a TCP close through `RpcClient::disconnect(session)`
on NSClient or `disconnect(peer, session)` on Manager. The session check and close
request are atomic; a stale caller cannot close a replacement session. The call
wakes I/O independently of message-queue capacity. While closing, new submissions
return NotConnected and responders report invalid. Incoming queue admission checks
closing state under the same mutex. A requested close logs at info.

Business logic correlates replies by session and request sequence. Manager
also uses the peer identity. NSClient's adapter records the originating shard's
mailbox with the pending request and sends the reply there after returning its
credit. A reply can reach the mailbox before submission returns. The shard
finishes recording the request before it reads the next mailbox message.

Incoming requests carry a typed, one-use responder. Business logic chooses when
to respond; responses may follow completion order. Invalid or oversized replies
return a local error and attempt Generic FAILURE. Dropping an unused live
responder logs a business bug and attempts DROPPED. If even the fallback cannot be
queued or sent, the connection closes. Stale responders cannot target a replacement;
purges invalidate them first and drop responder-owning entries outside the mutex.
Abandoning a registration responder closes the handshake instead.

This table describes the transport API. The business adapters apply the stricter
stop-on-loss policy described below.

| Interface | NSClient | Manager |
| --- | --- | --- |
| Connection role | Connects to one Manager; retries after failure | Listens for many clients; one failure affects only that client |
| Request receiver | Cloneable, multiple consumers allowed | One unique receiver per configured queue; one consumer per queue preserves per-client wire order |
| Incoming requests | InstallReadFence, ResolveReadFence, ReleaseAuthorization | StartPut, Commit, AbortPut, StartGet, Clear, SizeQuery, StableMetadataQuery, CompletionNotif, WriteFailed |
| Response receiver | Cloneable; contains wire envelopes and optional credit; successful RegisterResponse has no credit | Cloneable; contains peer identity, wire envelope, and credit |
| Lifecycle visibility | Latest-state observer. Standalone `start()` delivers successful registration through the response queue. Integrated `ManagerConnection` receives it through `handler.response()`. | Register, Registered, and Disconnected events go to request queue |

Manager has `incoming_request_queue_count` request queues, defaulting to one.
`take_incoming_requests()` returns their unique receivers in queue-index order.
The RPC thread decodes RegisterRequest, hashes `client_id` with `DefaultHasher`,
and selects `hash % queue_count` before forwarding registration to business logic.
The connection retains that queue index for Register, Registered, ordinary requests,
and Disconnected. Reconnects with the same ID select the same queue; no assignment
map is retained. Queue count is fixed for the Rpc instance. Hashing distributes
clients, not measured workload; a busy client stays on its assigned consumer.
The Manager executable uses `--request-queues` to configure one business worker
per queue. Socket I/O still runs on one RPC thread.

Manager queue capacity is derived, rather than configured independently:

```text
per-queue ceiling = max_connections * (per_peer_request_queue_capacity + 2)
```

The two extra slots cover Register or Registered and the reserved Disconnected
event. Hashing can assign all clients to one queue, so each queue uses the full
connection bound. Entries are allocated as needed. Checked arithmetic rejects an
unrepresentable ceiling; `RpcConfig::incoming_request_queue_capacity()` returns the
derived value. The defaults give 128 clients a 256-request window each, for a ceiling
of 33,024 slots per queue.

Configuration is fixed at construction in RpcConfig: addresses, queue/connection
limits, maximum frame size, timeouts/retry delays, TCP_NODELAY, optional TCP
keepalive idle/interval/probe count, and OS buffer sizes. Validation is local;
OS-specific constraints can still reject socket settings. NSClient rejects an
unspecified destination or port zero; Manager permits wildcard listeners and
port zero. NSClient `start(registration)` fills the instance's `client_id` and
retains a registration snapshot for retries. Manager `start()` binds before starting
its thread and returns the bound address. Instances start once. Shutdown cancels I/O, joins the RPC thread,
invalidates responders, discards queued requests/outgoing work, and wakes waiters.
Completed incoming responses remain drainable before the response queue reports closure.
They also survive new-session registration and retain their original identity and credit.
Manager also discards queued lifecycle events on shutdown; it does not emit
Disconnected for each remaining connection. Business cleanup must handle closure
of each request queue.

Unexpected/error events log at error; differing configured/peer flow limits at
warn; routine attempts, retries, backpressure, stale submissions, and heartbeat
timer placeholders at debug. Manager logs listener startup, connection acceptance,
successful registration, shutdown requests, connection closure, and RPC stop at info.
Each admitted connection has one close summary, including replacement and shutdown,
with peer (if registered), session, remote address, and reason. Summaries are logged
outside the queue mutex and do not depend on business queue consumption.
Registration rejection logs include the code and reason; version mismatches include
received and supported versions. Admission backpressure logs include usage and
capacity for each applicable response-credit and outgoing-queue limit.

Business spans are off at the default `info` log level. Warnings and errors
keep their explicit correlation fields. When enabled, Manager
request spans carry `peer_id`, `rpc_session`, and `request_seq`. NSClient shard
steps re-enter their operation's span with `ipc_session` and `operation`. One
operation can send several RPCs. Logs at the RPC handoff identify each request
and response by its RPC session and sequence. Socket I/O runs outside the spans.

Set the span target to `debug` in `RUST_LOG` to enable its context. A global
`debug` or `trace` filter enables both spans as well. `RUST_LOG` targets match
by prefix, so a crate-level filter such as `nixl_store_manager=debug` or
`nixl_store_nsclient=debug` also enables that crate's span.

- For Manager service events, use
  `RUST_LOG=info,nixl_store_manager::service=debug,nixl_store_manager::request=debug`.
- For NSClient shard events, use
  `RUST_LOG=info,nixl_store_nsclient::orchestration::shard=trace,nixl_store_nsclient::operation=debug`.

## Local slot proposal

These fields implement delegated Local allocation: a writer places a Local
value itself and the Manager confirms it. The writer's
NSClient allocates a slot in one of its own Local segments and sends
`StartPutRequest.local_proposal`, a `SlotBufferRef` naming that slot. It may
start copying the value into the slot at once, so the copy overlaps the round
trip. The Manager answers in one of two ways:

- `local_accepted` in the Put or Update placement, echoing the proposal
  exactly. An accepted proposal binds exactly the proposed slot; the writer
  checks the echo against what it proposed.
- An ordinary `global_buffer` placement, which refuses the proposal. The
  Manager may refuse any proposal. A refused slot was never bound, so the
  writer frees it itself.

Decoding requires a Local segment, a nonzero serial, and a representable range
large enough for the value. The Manager validates the sender, registered
epoch, allowed value size, alignment, and segment bounds. The Local owner
guarantees that active allocations are disjoint. The Manager rejects a
reference that already names a live slot. The Manager accepts every proposal that passes. A Put whose key is already bound,
contended or at its retained-generation limit is rejected as without a
proposal. For an Upsert whose admission ends before the Local slot is installed
(for example, due to a concurrent Clear or read-fence failure), StartPut is
rejected immediately without Global fallback. For any other proposal refusal
while admission remains live, the Manager attempts Global placement (rejecting
if no eligible Global slot is available).

When a Local slot commits, `CommitResponse` carries `LocalPublish`, and the
owning NSClient validates `(object_id, slot_ref, value_length)` against the
committed Local PUT before recording `Published(slot_ref)` in the key's shard.
An unfenced GET on the owner pins the slot (`local_ref_count`) in `LocalSlots`
and serves `CopyingLocal` without contacting the Manager. `LocalSlots`
physically frees a bound slot once both `ReleaseAuthorization` and
`local_ref_count == 0` hold, returning the block to its segment allocator and removing the serial record. An orphaned PUT slot has `local_ref_count == 0`
and frees immediately on a matching `ReleaseAuthorization`. Before a Local
binding changes, the Manager fences the owner's local reads with
`InstallReadFence`. Each fence message names its `FenceOwner`, the client
request that caused it. A Clear's fence (`kind: Remove`) deletes the shard's
binding and replies `ReadFenceInstalled`, completing the Clear without another
message. An Update's fence (`kind: Hold`) marks the binding `Fenced` and
replies `ReadFenceInstalled`; a session or binding mismatch rejects with
`GenericResponse` `FAILURE`. `ResolveReadFence` mutates the binding only while `Fenced` matches
`(slot_ref, fence_owner)` — `RestoreOld` restores `Published(slot_ref)`, while
`RemoveOld` and an unconfirmed `ReplaceWith` delete the fenced binding (a
same-owner Update's replacement becomes readable through its prior validated
`LocalPublish` commit, which `ResolveReadFence` preserves) — and always replies
`ReadFenceResolved`. A
Clear that takes over an Update's fence resolves the fence with `RemoveOld`.

Current state: `ManagerService` registers Local segments, binds accepted
proposals, returns `LocalPublish` on commit, and sends `InstallReadFence`,
`ResolveReadFence`, and `ReleaseAuthorization` through `business::Manager`'s
outbound actor, while NSClient still leaves Local segments out of
`RegisterRequest`. From the NSClient binary, the Manager therefore refuses a
proposal for an unknown segment and attempts Global placement (rejecting if no
Global slot is available). NSClient sends a proposal when `local_proposals` is
on and a Local slot fits the value. NSClient fails its Manager connection on a
mismatched or unsolicited `local_accepted`, on a `CommitResponse` whose
`LocalPublish` contradicts the committed Local or Global PUT, or on a
`ResolveReadFence(ReplaceWith)` naming a non-Local or foreign slot. NSClient
publishes `LocalPublish` into its key shard, serves `CopyingLocal` GETs, routes
`InstallReadFence` and `ResolveReadFence` by key, and applies
`ReleaseAuthorization` on `LocalSlots`. `local_segment`
grants a Local segment without a slot for caller allocation; the current
Manager does not send it.

## Flow control and limits

Reservation counts every live credit, including credits held outside RPC queues:

```text
H = credits held by business logic, unused or returned with a response
Q = outgoing requests in the queue or the active send batch
I = requests fully written and awaiting a response
R = received operation responses queued for business logic
H + Q + I + R <= reserved-credit capacity
```

Frame size bounds bytes; queue/credit capacities count messages. Incoming-request
limits exclude work already dequeued by business logic.
RPC credits count exchanges. A future RPC carrying several operation items also
needs bounds on item count and on the resources retained for each item.
Reservations guarantee logical capacity; queues and encoded frames still allocate
memory as needed. They do not reserve physical memory or guarantee allocation success.
A submission moves H to Q, a complete write moves Q to I, a valid response moves I
to R, and dequeue moves R to H. Only dropping the credit returns it to the pool.
A sequential operation can reuse one credit; overlapping requests need separate
credits. Business logic chooses the required count and owns its lifetime, including
cleanup that outlives the operation's normal result.

NSClient's reservable capacity is `incoming_response_queue_capacity`. Manager
applies `per_peer_response_queue_capacity` per PeerId, plus the shared
`incoming_response_queue_capacity` limit. Replies owed to the peer share the
outgoing queue but use no local request credits.

Outgoing capacity is derived from these budgets, with checked addition:

```text
NSClient = incoming_response_queue_capacity + incoming_request_queue_capacity
Manager  = per_peer_response_queue_capacity + per_peer_request_queue_capacity
           (for each connection)
```

`RpcConfig::outgoing_queue_capacity()` reports the derived value. There is no
independent outgoing-size setting and storage grows on demand. Both defaults give
512 outgoing queue slots per connection. The active send batch has its own frame
and byte bounds.

Local queued requests, including those in the active send batch, cannot exceed the
credit budget C. Replies queued or staged for a compliant peer cannot
exceed our advertised incoming-request window W. A caller submitting an unused
credit accounts for at most C-1 other local requests; a response being submitted
accounts for at most W-1 other replies. Therefore an outgoing queue of C+W always
has space for either submission. Responses can still pass requests blocked by
the in-flight limit during batch selection. The writer finishes the active batch
before taking more messages. It stages at most as many requests as there are free
in-flight slots and records each request as in-flight when its complete frame
has been written.

Manager retains each credit's PeerId charge across connection replacement.
Dropping zero-use peer accounts removes them; the global credit budget bounds the
account table. Completed responses and business-held credits remain charged until
dropped. Purging queued or sent requests drops their credits. Unused and returned
credits from an old session cannot submit into a new one; business logic must drop
them to release their capacity. NSClient retains its shared queues across an
ordinary disconnect until fresh registration, as described below.

NSClient has one additional reserved slot for the current RegisterResponse
notification. Obsolete registration notifications are replaced. FIFO keeps old
operation replies before the new registration notification and new-session replies
after it.

Each registration establishes the outgoing in-flight limit:

```text
effective limit = min(config.max_in_flight_requests,
                      peer.incoming_request_queue_capacity)
```

NSClient advertises `incoming_request_queue_capacity`; Manager advertises
`per_peer_request_queue_capacity`. Each connection uses its effective
limit without changing configuration. A difference between the configured limit
and advertised capacity logs a warning with both values and the effective minimum,
even if the configured limit is already smaller. Zero capacity closes registration;
NSClient retries. Limits are recalculated on each successful new registration.

The registration exchange also establishes the send frame-size limit:

```text
send limit = min(config.max_frame_bytes, peer.max_frame_bytes)
```

Both limits belong to the TCP connection. A zero advertised frame limit rejects
registration; differing frame limits log a warning with both values and the
effective send limit. Request admission, response admission and fallback, and
socket encoding all use that limit. A too-large request returns its credit with
`SubmitError`; a too-large response uses the existing Generic FAILURE fallback.
If that fallback cannot fit, the connection closes.

The initial RegisterRequest is sent before Manager's limit is known. NSClient
checks it against its configured limit, and Manager checks it against its own
receive limit. The registration payload must fit both; an oversized initial frame
closes the connection. Manager already knows NSClient's receive limit when sending
RegisterResponse, so it applies the negotiated send limit, including on rejection.

The effective limit separately bounds I. Batch selection follows TCP outgoing
queue order and can pass requests waiting for in-flight slots to reach a
response. It preserves enqueue order among requests and among responses.
The limit need not cover all admitted business operations. Reads and writes
remain independent under TCP backpressure.
Reads continue when business queues are full.

| Limit | NSClient | Manager |
| --- | --- | --- |
| Incoming requests | One configured queue capacity | Derived per-queue ceiling plus fixed per-connection request window; held business work is not counted |
| Reserved credits | Incoming response capacity, including business-held credits | Global incoming response capacity plus the per-PeerId response-credit limit |
| Mixed outgoing queue | Derived credit budget + incoming-request window | Same derivation per connection, using per-peer budgets |
| Connections/lifecycle | One connection | Global `max_connections` TCP limit; each queue has that many client slots, retained until Disconnected dequeue |

Incoming queue overflow logs an error and closes the affected connection; NSClient
then retries. Reservation exhaustion returns Overloaded. Outgoing overflow cannot
occur with valid credits and a peer obeying its request window. Defensive checks
still enforce the bound: an overflow logs an error, schedules connection closure,
and returns NotConnected, including the original credit on a failed request.
Manager pauses acceptance at its global TCP connection limit.

Forwarding Register consumes one client slot in the selected Manager queue. That
slot backs the full advertised request window and the two lifecycle slots. It
remains charged through failed registration or TCP disconnect until business logic
dequeues Disconnected. This bounds old lifecycle events during reconnect churn.
When all client slots are occupied, registration closes before reaching business
logic and emits no lifecycle event. Other queues remain independent.

The client slot guarantees space for Registered after a successful wire reply and
Disconnected when the connection ends. The per-connection queued-request limit and
backed windows prevent compliant clients from overrunning a shared queue. Exceeding
the queued-request limit logs an error and closes that connection. RPC does not
count peer requests held by business logic or their pending replies against a
separate inbound window. Business operation limits must separately bound work
already dequeued from RPC.

Each endpoint tracks the sequence, request kind, and credit of every fully written request.
The effective in-flight limit bounds this table; request payloads are not retained.
A response must match an outstanding sequence and an allowed response kind before
it moves I to R and removes the table entry. Unknown sequences, duplicate replies,
and wrong response kinds log an error and close the affected connection without
queuing the invalid reply. Generic errors can answer any request; Generic SUCCESS
only acknowledges requests without a dedicated response type. Responses may arrive
in any order. Business logic still owns correlation to operations and must consume
both queues.

## Registration and connection loss

Manager allocates a candidate session ID at TCP accept from a checked counter
starting at one per Rpc instance. Failed handshakes consume IDs. Recreating Rpc
resets the counter, so IDs can repeat after Manager restart. Business logic accepts
with `RegistrationResponder::accept(peer_id)` using a nonzero PeerId, or rejects
registration. The RPC thread writes the complete RegisterResponse before publishing
the binding and enqueueing Registered. Real admission must provisionally create
domain state, activate it only after Registered, and roll back failed/late
registration. Retain the candidate-session to provisional-PeerId mapping until
activation or rollback: accepting the responder only submits a decision, and a
disconnect before binding has no PeerId. Replacing a peer's binding invalidates its
old connection; stale cleanup cannot remove the replacement.

Before RegisterRequest is forwarded, failures and timeouts only log and close TCP:
business logic has no state to clean up. After forwarding, the selected queue's
client slot guarantees a Disconnected event, including failed or rejected
registration. Dequeuing that event releases its client slot. The same queue carries
the whole connection lifecycle.

Responders check the stable session object's identity. NSClient keeps the sequence
counter in queue state and Manager keeps it in connection state. Manager separately
checks a local connection token for registration, socket callbacks, and cleanup.
A delayed callback from an old socket cannot act on a replacement connection.
The negotiated send window and frame-size limit belong to the connection,
separately from logical session identity.

Manager business registration assigns a catalog PeerId, creates provisional slot
and allocator state, activates only after Registered, and rolls back failed
handshakes. Registration accepts both Global and Local segments.
`ManagerService::handle_register` checks the protocol version and registers the peer
in the catalog, which validates the request, and in the slot table. It builds an
allocator for every Manager-owned segment from the capacity and allocation
constraints the segment advertises, then activates every segment (Global and
Local). The peer is not a placement candidate until `activate_peer` activates it.

The slot sizes of a Manager-owned segment are the powers of two from the
smallest that holds the minimum object, rounded to the alignment, to the
smallest that holds the maximum one. With `GlobalSlotLayout::Buddy` (the
default), the segment is split into buddy blocks that split and merge as values
come and go; every block that can exist has a fixed slot index, larger sizes
first. With `GlobalSlotLayout::SizeClasses`, each size gets an equal share of the
capacity, rounded down to a multiple of the largest slot size. When a share
cannot hold one slot of the largest size, the smallest classes are left out; a
segment that cannot hold one such slot rejects the registration. Each Global
arena numbers its private allocation tokens starting at zero. Local allocators also keep their private indices within the segment.

`max_global_slots_per_peer` (the Manager's `--max-global-slots-per-peer`, default
2^20) bounds the total across all Global segments of each peer; with the buddy
layout it counts every possible block. The running total and free-list byte size
are checked before allocating each class's bookkeeping. Unrepresentable free lists
or an exceeded budget log an error, reject registration with `RegistrationFailed`,
and roll back provisional state. The selected size classes remain unchanged.

`abort_registration` removes a provisional peer from the catalog first, then
its allocators and slot-table indexes; it leaves an active peer untouched. A
failure during setup uses the same rollback. NSClient publishes the
initial peer/session pair before operation admission. Its binary registers its
Global pools with `--manager`, waits for registration, starts the orchestrator
with a NIXL transfer backend built on the engine thread, attaches its router and `LocalSlots`
to ManagerConnection, and binds its IPC socket path. It serves until a shutdown
signal, a connection failure or a listener failure, then stops the IPC
listener, the orchestrator, RPC, and memory registration in that order.

The business integration stops on loss of any registered connection.
Manager closes its listener and every client connection, without reclaiming domain
allocations. NSClient's adapter disables reconnect after registration, refuses new
reservations, and notifies its Router of session loss. Both runtimes expose failure
observers. Restart the deployment; do not register the old live pools again.
Initial registration failures may retry normally. A valid Global WriteFailed
quarantines the destination in the Manager slot table and lets service
continue. The retained reservation keeps the bytes unavailable for reuse.

The table below describes the raw transport's default reconnect policy.
`reconnect_after_registration = false` instead stops NSClient RPC after its first
registered connection ends; the business adapter always uses that policy.

| Event | NSClient | Manager |
| --- | --- | --- |
| Ordinary TCP failure | Retains old session, queues, and responders while retrying; old-session submissions remain admissible within limits | Removes binding, invalidates responders, purges queued requests/outgoing work, releases unanswered credits, and queues Disconnected with peer (if registered), session, and reason |
| Requested or fault-triggered close | Rejects new submissions while closing; reconnect/new registration follows | Rejects new submissions while closing, then removes the affected binding |
| Successful new registration | Discards unfinished old work and invalidates old responders; resets request sequences, preserves completed replies/credits, and queues RegisterResponse | Activates the new binding and queues Registered; completed old-session responses remain drainable |

A TCP failure discards the connection's active send batch. The retention timing
after ordinary TCP failure remains temporary. Harmonizing it
requires bounded session retention and rejoin. The disconnect API requests a TCP
close and does not introduce a new terminal-session operation. Nothing is
retransmitted; incoming requests are assumed unique. Raw RPC exposes connection
state separately; discarding unfinished work logs an error but produces no
per-request result. The business adapters report failure as described above.
Connect/register timeouts are implemented. NSClient's registration timeout covers
sending and receiving; Manager's also covers business admission and response writing.
The heartbeat timer only logs; liveness and request timeouts remain open.

## Business-handler status

Wire/domain converters cover the Global request and response set, the Local
slot proposal and `local_accepted` placement, and the fence and release messages
(`InstallReadFence`, `ReadFenceInstalled`, `ResolveReadFence`,
`ReadFenceResolved`, `ReleaseAuthorization`), whose domain types carry the
wire's `FenceOwner`. Manager dispatches client requests to ManagerService and
sends outbound Local fence and release requests through its response actor.
NSClient's adapter connects PUT/upsert, GET, Clear, and SizeQuery orchestration
to RPC, routes inbound `InstallReadFence` and `ResolveReadFence` requests to
key shards, and applies `ReleaseAuthorization` on `LocalSlots`.

| Handler | Current behavior |
| --- | --- |
| Register | Global and Local catalog, slot-table, and Global allocator admission, activation, and rollback (NSClient still leaves Local segments out of `RegisterRequest`). Manager-owned segments get power-of-two slots built from their capacity and constraints; NSClient-owned segments are activated in the catalog without a Manager allocator. |
| StartPut/Commit/StartGet/Clear/Completion | Global handlers and NSClient orchestration are connected. A valid Local slot proposal on StartPut is accepted, Commit returns `LocalPublish` so NSClient publishes the binding in its key shard, and NSClient serves unfenced Local bindings via `CopyingLocal` GETs without contacting Manager (see [Local slot proposal](#local-slot-proposal)). Manager clears Local bindings via `InstallReadFence` (`Remove`) before `ClearResponse::Completed`. Manager validates completion ownership and acknowledges processing. For Global GET, NSClient can append completion records to the last queued completion frame, up to 32 records and the negotiated frame limit. Each record retains its business and RPC credits through acknowledgement of the frame. |
| InstallReadFence / ResolveReadFence / ReleaseAuthorization | Manager's response actor sends these outbound requests; NSClient's `ManagerConnection` applies `ReleaseAuthorization` inline on `LocalSlots` (acknowledging `GenericResponse` `SUCCESS`; `BOUND` slots free once `local_ref_count == 0`, matching `ORPHANED` PUT slots free immediately) and routes `InstallReadFence` (`Hold` or `Remove`, replying `ReadFenceInstalled` or `GenericResponse` `FAILURE`) and `ResolveReadFence` (preserving an already-published replacement, restoring `Published` on `RestoreOld`, or deleting a still-fenced binding on `RemoveOld` or unconfirmed `ReplaceWith`, always replying `ReadFenceResolved`) by key to the owning shard. |
| WriteFailed | Validates the reporting writer/session, exact destination SlotRef, and registered epoch. Quarantines an unpublished Global slot before acknowledging SUCCESS, including a writer cancelled by Clear. The slot cannot be committed or reused. AbortPut cancels the mutation separately. Local handling and physical reclamation remain open. |
| AbortPut | Distinguishes a slotless reservation from an exact allocated SlotRef; validates identifiers and the original StartPut sequence. Cancels Put/Upsert mutations, preserving an Update's base and restoring any Local Update read fence (immediately if installed, or on install if still in flight). Rejected while a Commit is parked awaiting its Update read fence. Healthy Global slots are released; quarantined slots stay unavailable. Exact late aborts can retire cancelled writers; committed values survive. A Local slot leaves Manager bookkeeping, and its writer frees it. Internal can mean cancellation failed with the mutation still live, or cancellation succeeded but slot release failed; it guarantees neither cancellation nor reclamation. |
| SizeQuery | Reads committed value length from SlotTable without reader acquisition, catalog/allocator lookup, or a live-peer requirement. Missing/non-readable gives MissingKey; other failures give Internal. SessionExpired is reserved. Results are hints; later GET may see a different value. |
| StableMetadataQuery | Reads a segment's descriptor, transport metadata, and pool epoch, plus agent-wide connection metadata. Load connection metadata first; segment metadata is epoch-bound. UnknownSegment covers missing peers/segments; active membership is not required. |

## Code and tests

- [Shared RPC crate](../crates/rpc/src/lib.rs): framing, protocol rules, TCP options,
  validation, async frame I/O, and owned-credit accounting. Endpoint queues and
  connection management remain separate.
- [NSClient RPC](../crates/nsclient/src/rpc.rs) and
  [Manager RPC](../crates/manager/src/rpc/tcp/mod.rs): public API and runtime behavior.
- Shared tests cover framing/protocol boundaries and independent TCP peers.
  Endpoint tests cover lifecycle, flow control, response bypass, IPv6 registration,
  unknown/duplicate/wrong-kind response rejection, valid responses in completion
  order, generic replies, stale-responder drops, shutdown response
  draining, completed replies across new sessions, explicit/stale disconnects,
  outgoing queue bounds, registration limit exchange/renegotiation, and 4 MiB
  transfers with small socket buffers. IPv6 tests skip only when IPv6 loopback
  is unavailable.
- Frame-limit tests cover unequal advertisements, zero limits, initial registration
  bounds, response fallback, fresh-session renegotiation, and credit-preserving
  request rejection. Real endpoints exercise both directions with unequal limits.
- Manager queue tests cover client affinity across reconnects, independent queue
  client-slot budgets, full concurrent request windows, registration admission,
  lifecycle reservations, reconnect churn, cross-queue peer replacement, derived
  capacity overflow, and shutdown wakeups.
- Credit tests cover atomic batch reservation, quota exhaustion, ownership across
  queues and business dequeue, reuse, drop, failed submission, session replacement,
  and shutdown. Partial-write disconnect tests verify credit recovery with a
  one-credit budget. Both real endpoints reuse returned credits during
  interoperability tests. Failed reservation allocation logs an error and leaves
  the credit pool unchanged.
- Outgoing-capacity tests fill all local credits and the peer's full request window
  under TCP write backpressure, checking response bypass and subsequent progress.
  Defensive overflow tests explicitly violate a peer window or inject invalid state.
- [Manager/NSClient interoperability](../crates/nsclient/tests/rpc_manager.rs)
  uses three Manager request queues, tests both transports in both directions, then requests a per-peer disconnect
  with work pending and verifies automatic reconnect with a fresh session and no
  replay. It uses fake business consumers to isolate the transport contract.
- [Business interoperability](../crates/nsclient/tests/business_integration.rs)
  uses real adapters, ManagerService, and PUT orchestration with a simulated
  transfer backend. It covers metadata lookup, Commit, Upsert of an existing
  Global value, two-credit reuse, frame-size refusal before admission, Clear/SizeQuery
  missing-key responses, and whole-service termination after a registered
  connection fails.
- [Native binary integration](../crates/nsclient/tests/binary.rs) runs a connector
  against the NSClient binary and a real Manager using NIXL self-transfers. It
  covers PUT, GET, Upsert, Clear, SizeQuery, callbacks, batches, and SIGTERM shutdown.
  Remote transfers between NSClients and native transfer-failure/late-cleanup
  integration remain open.
