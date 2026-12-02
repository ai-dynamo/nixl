# NSClient Transfer Orchestration

Global PUT/upsert, GET, clear, and size query are implemented through the IPC
frontend and Manager adapter. Native tests cover the single-NSClient path;
remote-transfer and failure-path integration coverage remain incomplete.
Local-storage workflows are not enabled.

## Purpose

Define how the NSClient drives a connector PUT or GET, including upsert, and a
clear or size query, from
admission to its last reply and the release of its last resource. It covers:
- which component owns each piece of state;
- which thread runs it;
- which events move an operation forward;
- how resources stay bounded;
- how failures of the connector, the Manager and NIXL are handled.

Out of scope: wire and shared-record formats (IPC design), Manager internals,
the internal design of the IPC frontend and the Manager communication layer,
and epoch refresh and region re-registration.

## Goals

- **Safety:** no buffer is reused while a connector or a transfer may still
  access it, no Manager reference is leaked, and every operation gets exactly
  one terminal result.
- **Bounded resources:** memory, queues, staging and outstanding Manager
  requests are bounded by configuration, not by load.
- **Latency:** a local hit needs no Manager round trip, and peer metadata
  lookup overlaps the connector's copy.
- **Throughput:** independent keys progress in parallel, and no thread waits
  on I/O while holding a lock.

## Architecture

```mermaid
flowchart LR
    CON[NSConnector] <--> FE
    subgraph NSC[NSClient]
        FE[IPC frontend]
        SH["Key shards<br/>N tasks"]
        MS[Manager communication layer]
        TE["Transfer engine<br/>NIXL owner thread"]
        PT["NIXL progress thread"]
        SVC[("Shared services<br/>StorageHost, peer metadata cache,<br/>wait queues")]
    end
    MGR[Manager]

    FE -- "commands" --> SH
    SH -- "replies" --> FE
    SH -- "requests, notices, completions" --> MS
    MS -- "responses, Manager-initiated messages" --> SH
    MS <--> MGR
    SH -- "transfer plans" --> TE
    TE -- "transfer results" --> SH
    PT -. "UCX progress" .- TE
    SH -- "short calls inside a step" --> SVC
    SVC -- "wake-ups" --> SH
```

The IPC frontend and the Manager communication layer are separate
components. They send events to the shards and receive the shards' effects.

| Component | Owns | Runs on |
| --- | --- | --- |
| Key shard | The live operations of its keys, the local bindings of its keys, and its waiting operations | One Tokio task per shard |
| Manager communication layer (RPC and `ManagerConnection`) | Manager session, request credits and pending request table | One dedicated OS thread (`nixl-store-rpc`) with a current-thread Tokio runtime. The adapter handles inbound messages inline and routes operation responses to shard mailboxes. |
| Transfer engine | The NIXL agent, loaded peer metadata, in-flight transfer requests | One dedicated OS thread (the NIXL owner) |
| NIXL progress thread | UCX progress for this agent's workers | A thread inside NIXL |
| StorageHost | Region allocators, slot generations, the staging wait queue | Shared; one short mutex per region |
| Peer metadata cache | Validated remote segment metadata and in-flight metadata queries | Shared; one read-write lock |

The shard count, the Tokio worker count and the NIXL poll interval are
independent settings.

### Concurrency rules

1. An operation and the local binding of its key belong to exactly one shard,
   chosen by hashing the key. Only that shard reads or changes them, so they
   need no lock.
2. A shard handles one mailbox message at a time, as one synchronous step. A
   step never awaits and never performs I/O. Its effects are queued after the
   step.
3. Shared services are leaves. A step may call them, each call takes at most
   one short lock, and no lock is held while sending or awaiting.
4. All cross-component traffic goes through queues whose send never blocks.
   Queue sizes are bounded by admission (see below), not by the queues.
5. Only the NIXL owner calls the NIXL agent.

## State machines

### Step model

Each PUT, upsert and GET is a state machine owned by its key's shard. The
shard feeds it one event at a time. A step:
1. reads the event and the operation's current state;
2. may make short calls to the shared services, for example to allocate
   staging or look up peer metadata;
3. moves the operation to its next state;
4. returns effects: messages for the connector, the Manager or the transfer
   engine, and wake-ups for other operations.

Each state holds exactly the resources valid in it. A transition either passes
a resource to the next state or releases it, so a state never refers to a
resource it does not own. An event that the current state does not expect is
logged and ignored.

### Shard mailbox

Each shard has one mailbox: an unbounded FIFO channel. Every event for the
shard goes through it, and it is the shard's only queue.
- **Order:** the shard takes events in arrival order and finishes each step
  before taking the next. Events that arrive during a step wait in the
  mailbox.
- **Size:** the channel has no limit of its own. Admission bounds it (see
  "Admission and backpressure").
- **No deferred events:** the shard never holds an event back for a later
  state. An event the operation's state does not expect is logged and dropped.
  So is an event for an unknown or retired operation. A "staging available"
  wake-up is the exception: if its operation is gone or no longer in
  `AwaitingStaging`, for example because it moved to `Aborting`, the wake-up
  goes to the next waiter, so the freed staging is not lost and other waiters
  are not left blocked.
- **Waits live outside the shard:** operations waiting for staging are queued
  in the StorageHost's wait queue. Operations waiting for peer metadata are
  listed in the peer metadata cache. When a wait ends, a wake-up goes into the
  waiter's mailbox.

### What drives the transitions

| Event | Comes from | Reaches the shard through | Drives |
| --- | --- | --- | --- |
| `put`, `get`, `clear`, `size_query` | Connector, through the IPC frontend | Hash of the key; refused if invalid (see "Request validation"), or with `Busy` when local admission or RPC reservation capacity is exhausted | The first state |
| `copy_done(outcome)` | Connector | The shard recorded at admission | Leaving a copying state |
| `abort` | Connector, once its protocol has a cancel message (not in the connector design yet) | The shard recorded at admission | Ending an operation that has not published a buffer |
| Staging-wait deadline | The shard's timer | The waiting operation's shard | Leaving `AwaitingStaging` |
| Manager response | Manager layer | The session ID and request sequence saved at submission | Leaving an admitting, acquiring, committing or aborting state |
| Metadata answer | Manager layer | The session ID and request sequence of the shared query | Waking every operation waiting for that segment |
| Wake-up: staging available | The step that released staging | The waiter's shard | Leaving `AwaitingStaging` |
| Wake-up: peer resolved | The step that handled the metadata answer | The waiter's shard | Leaving `ResolvingPeer`, or recording the peer during the copy |
| Transfer result | Transfer engine | The shard carried with the transfer | Leaving `Reading` or `Writing` |
| Fence result | Transfer engine | The shard carried with the fence | Leaving `Fencing` |
| Session teardown, connector exited | IPC frontend | Every shard | Fixing the outcome of the session's operations |

| Effect | Goes to |
| --- | --- |
| `Publish(grant)` or `Completed(outcome)` | The connector, through the IPC frontend |
| Manager request (`StartPut`, `Commit`, `AbortPut`, `StartGet`, `StableMetadataQuery`, `WriteFailed`) | The Manager layer; save the returned request sequence to route its response |
| Response to a Manager request about a local binding | The request's one-use RPC responder |
| GET completion | The Manager layer, which may send completions in batches as requests acknowledged by `GenericResponse` |
| Transfer plan or fence | The transfer engine |
| Wake-up | Another operation's shard |

### Identities

- **`OperationRef`:** `(session, operation id)`. The connector mints the
  operation id. It names the operation inside the NSClient.
- **`request_seq`:** allocated during RPC request submission, under the RPC
  queue mutex, from a per-session counter that starts at one. Requests are
  written in allocation order; a rejected submission can leave a gap.
  Business logic routes responses by session ID and request sequence.
  `Commit` and `AbortPut` name the original `StartPut` through
  `mutation_request_seq`, independently of their own envelope sequences.
- **`acquire_seq_num`:** one per GET acquisition, unique for this peer. The
  GET completion releases it.

### Lifecycle milestones

Every operation moves through three milestones:
1. **Admitted:** it has an `OperationRef`, a shard and a slot in the
   admission counts.
2. **Terminal:** the connector has been sent its one `Completed` result.
3. **Retired:** it owns nothing, no Manager answer or transfer result is still
   expected, and its admission slot is returned.

Terminal and retired are separate. An aborted put, for example, is terminal at
once, but retires only after the Manager answers its `AbortPut`.

### Request validation

Before admission, the core validates each `put`, `upsert` and `get` and
refuses an invalid one at once, with no Manager contact and no operation
state:
- the namespace matches the session's attachment, and the key is within the
  key length limits;
- the copy mode (`CopySpec`) is supported: AUTO or CALLBACK in the MVP;
- the device is supported: CPU DRAM in the MVP;
- a PUT or upsert value is at least one byte, and a GET destination capacity
  is at least one byte;
- once the core has a baseline to compare against, every region epoch named
  in the request is current.

A clear or size query names only a key, so only the namespace and key length
are checked.

### PUT and upsert

The current implementation supports only Global placements, which all use
staging. At operation startup, a value larger than the largest staging slot
completes as `ValueTooLarge`, without sending `StartPut` or `AbortPut`. Its
admission permit and route are released before the terminal reply is sent.
When direct-to-local-slot placement is implemented, this limit must apply
only to paths that need staging.

```mermaid
stateDiagram-v2
    [*] --> Retired : staging-only path, value too large
    [*] --> Admitting : value fits staging, send StartPut
    [*] --> CopyingLocal : delegated, allocate and publish local slot, send StartPut
    Admitting --> CopyingLocal : Local placement, allocate and publish local slot
    Admitting --> CopyingStaging : Global placement, publish staging, look up peer
    Admitting --> AwaitingStaging : Global placement, no staging free
    Admitting --> Retired : rejected
    Admitting --> Aborting : placement after abort or teardown, or Update for a plain put
    AwaitingStaging --> CopyingStaging : staging freed, publish staging
    AwaitingStaging --> Aborting : abort, staging-wait deadline, or session teardown
    CopyingLocal --> Committing : copy ok and admitted, send Commit
    CopyingLocal --> Retired : delegated put rejected, copy ended
    CopyingLocal --> Aborting : copy failed, or copy ended after teardown
    CopyingStaging --> Writing : copy ok, peer known, submit write
    CopyingStaging --> ResolvingPeer : copy ok, peer pending
    CopyingStaging --> Aborting : copy failed, peer failed, or copy ended after teardown
    ResolvingPeer --> Writing : peer resolved, submit write
    ResolvingPeer --> Aborting : peer failed, or session teardown
    Writing --> Committing : write ok, connector session open, release staging, send Commit
    Writing --> Aborting : write ok, connector session closed, release staging, send AbortPut
    Writing --> Fencing : write failed, lost, or past deadline
    Fencing --> Aborting : fence done, send WriteFailed
    Committing --> Retired : committed or cancelled
    Committing --> Aborting : commit rejected
    Aborting --> Retired : AbortPut answer
    Retired --> [*]
```

| State | Owns | Waits for | Transitions |
| --- | --- | --- | --- |
| `Admitting` | Nothing | The `StartPut` answer | A Local placement allocates a local slot and publishes it, going to `CopyingLocal`. A Global placement takes staging and publishes it, going to `CopyingStaging`, or waits in `AwaitingStaging`. A rejection ends the put; a `KeyAlreadyBound` rejection of an upsert breaks the Manager's contract and ends it as `Internal`. After an abort or session teardown, or on an `Update` answer for a plain put, the placement is cancelled, going to `Aborting`. |
| `AwaitingStaging` | The Manager placement | A staging wake-up, or the staging-wait deadline | Staging freed: publish staging, going to `CopyingStaging`. Deadline: cancel the wait, ending as `StagingExhausted`, going to `Aborting`. Abort or session teardown: cancel the wait, ending as `Aborted`, going to `Aborting`. |
| `CopyingLocal` | The local slot | `copy_done`, and for a delegated put also the `StartPut` answer, in either order | Copy ok, put admitted, session open: send `Commit`, going to `Committing`. Delegated put rejected: once the copy ends, release the slot, ending with the rejection, `Retired`. Otherwise, once the copy ends, release the slot, going to `Aborting`. Session teardown does not end this state: the slot stays pinned until `CopyDone`, `NotStarted` or proof that the connector exited. |
| `CopyingStaging` | Staging, the placement, the peer lookup | `copy_done`, and the peer answer | A peer answer, including a failure, is recorded and the state stays. Copy ok: with the peer known, submit the write (`Writing`); still pending, `ResolvingPeer`; failed, release staging and go to `Aborting`. Copy failed: release staging, going to `Aborting`. Session teardown does not end this state: staging stays pinned until `CopyDone`, `NotStarted` or proof that the connector exited, then it is released and the put aborts. |
| `ResolvingPeer` | Staging, the placement | The peer answer | Resolved: submit the write, going to `Writing`. Failed: release staging, ending as `StalePlacement` or `PeerMetadataUnavailable`, going to `Aborting`. Session teardown: the copy has ended and no write was submitted, so release staging, ending as `Aborted`, going to `Aborting`. |
| `Writing` | Staging, the placement, the peer | The transfer result | Ok: release staging and send `Commit` if the connector session is open, or `AbortPut` if it closed. Manager-session loss suppresses both messages. `PeerFenced`: no write was posted, so release staging and cancel the placement, going to `Aborting`, without fencing again or sending `WriteFailed`. Other failures, lost completion, or transfer deadline: retain staging, end as `TransferFailed`, fence the endpoint, going to `Fencing`. The fence is a temporary remediation until OD-009 is resolved. |
| `Fencing` | Staging, the placement | The fence result | Quarantine staging regardless of the fence result: even a successful fence only blocks new transfers and does not prove the abandoned write stopped reading it. Send `WriteFailed`, then cancel the placement, going to `Aborting`. |
| `Committing` | The local slot, for a Local placement | The `Commit` answer | Committed: publish the local binding for a Local placement, ending as `Stored`. Rejected or cancelled: release the local slot. Committed or cancelled: `Retired`. Rejected: the Manager may still hold the admission, so cancel the placement, going to `Aborting`. |
| `Aborting` | Nothing | The `AbortPut` answer | Classify the response as below, then retire local tracking. Retirement does not confirm physical reclamation. |

- **Placement:** Global placements go through staging and a NIXL write. Local
  placements, on this NSClient's own shared-memory segment, are copied by the
  connector straight into the slot.
- **Delegated local put:** when this NSClient holds a Local placement
  delegation for the value's size class and has room, it allocates the local
  slot before contacting the Manager, publishes it and sends `StartPut` with
  the slot, so the copy and the admission run at once. A rejected put frees
  the slot itself once the copy ends; nothing at the Manager needs undoing.
  Without a delegation, or if the allocation fails, the put asks the Manager
  first. This path needs the delegation messages and a `StartPut` carrying the
  slot, which the Manager protocol does not have yet.
- **Upsert:** an `Update` admission carries `base_version`, which the commit
  sends back (`CommitRequest::new_upsert`).
- **Abort:** accepted in `Admitting` and `AwaitingStaging`, because no buffer
  is published there. Later it answers `TooLate`. It needs a cancel message
  that the connector protocol does not have yet. After publication, a failed
  `CopyDone` or `NotStarted` already ends the put.
- **Abort reply:** `Aborted` and `NotFound` retire local tracking; `NotFound`
  only says that no matching mutation or placement was found. `SessionExpired`
  takes the Manager-session-loss path. `Internal` logs a cleanup error and
  retires local tracking without claiming cancellation or reclamation succeeded.
  The connector's terminal result was already reported and is not replaced.
  No automatic retry is added here.

  TODO: implement bounded Manager-owned recovery for unfinished cancellation and
  release coordination, retaining cleanup progress across partial success.
  Cancellation may succeed before physical release fails; blindly repeating
  `AbortPut` can then return `NotFound` without recovering stranded capacity.
  Until recovery exists, an internal abort failure can leave Manager resources
  allocated even after the client operation retires.
- **Commit gate:** once the connector session closes, no new write or commit is
  submitted. A write already in flight finishes before staging is released and
  the placement is aborted. A commit already sent may have published, so its
  actual result is awaited rather than attempting to undo publication.

### GET

```mermaid
stateDiagram-v2
    [*] --> CopyingLocal : usable local binding that fits, take local reference, publish slot
    [*] --> Retired : usable local binding, too small
    [*] --> Acquiring : no usable local binding, send StartGet
    Acquiring --> ResolvingPeer : acquired, peer pending
    Acquiring --> AwaitingStaging : acquired, peer known, no staging free
    Acquiring --> Reading : acquired, peer known, submit read
    Acquiring --> Retired : rejected or too small, too large for staging, or aborted
    ResolvingPeer --> Reading : peer resolved, submit read
    ResolvingPeer --> AwaitingStaging : peer resolved, no staging free
    ResolvingPeer --> Retired : peer failed, abort, or session teardown
    AwaitingStaging --> Reading : staging freed, submit read
    AwaitingStaging --> Retired : abort, staging-wait deadline, or session teardown
    Reading --> CopyingStaging : read ok, release reference, publish staging
    Reading --> Retired : read failed, or read ended after abort or teardown
    CopyingStaging --> Retired : copy_done, release staging
    CopyingLocal --> Retired : copy_done, release local reference
    Retired --> [*]
```

| State | Owns | Waits for | Transitions |
| --- | --- | --- | --- |
| `CopyingLocal` | A local reference on the slot (`local_ref_count`) | `copy_done` | Release the local reference, ending with the copy's result, `Retired`. If it was the last local reference and the Manager has authorized release, the slot is freed now. Session teardown does not end this state: the local reference stays until `CopyDone`, `NotStarted` or proof that the connector exited. |
| `Acquiring` | Nothing | The `StartGet` answer | Rejected, including `BufferTooSmall`: end, with no reference taken. Value larger than the staging capacity: release the reference, ending as `ValueTooLarge`. Otherwise resolve the peer: known, take staging and submit the read (`Reading`) or wait (`AwaitingStaging`); pending, `ResolvingPeer`. If already aborted or the session closed: release the reference, `Retired`. |
| `ResolvingPeer` | The Manager reference | The peer answer | Resolved: take staging and read, or wait. Failed: release the reference, ending as `StalePlacement` or `PeerMetadataUnavailable`. Abort or session teardown: cancel the wait, release the reference, `Retired`. |
| `AwaitingStaging` | The Manager reference, the peer | A staging wake-up, or the staging-wait deadline | Staging freed: submit the read, going to `Reading`. Deadline: cancel the wait, release the reference, ending as `StagingExhausted`, `Retired`. Abort or session teardown: cancel the wait, release the reference, `Retired`. |
| `Reading` | Staging, the Manager reference | The transfer result | Always release the reference first. Ok: publish staging, going to `CopyingStaging`, or, if already aborted or the session closed, release staging and retire. Failed: release staging only if the read was refused before it was posted (`PeerFenced`); otherwise quarantine it, because the read may still write it. Either way, end as `TransferFailed`. Quarantine is a temporary remediation until OD-009 is resolved. |
| `CopyingStaging` | Staging | `copy_done` | Release staging, ending with the copy's result, `Retired`. Session teardown does not end this state: staging stays pinned until `CopyDone`, `NotStarted` or proof that the connector exited. |

- **Local reads:** a GET reads locally only a binding that the Manager has
  published and not yet fenced or drained, and whose pool epoch and slot
  generation match. The same step checks the value length against the
  caller's capacity and takes the local reference, so no invalidation can free
  the slot in between. A value that does not fit ends as `BufferTooSmall`
  without taking a local reference. A binding that fails the checks is a miss,
  and the GET goes to the Manager.
- **Size check:** `StartGet` carries the caller's capacity, a `u64`, and the
  Manager refuses a larger value with `BufferTooSmall` before taking a
  reference. The response carries the required value length. A zero capacity
  rejects every nonempty value. The NSClient separately checks staging capacity;
  that limit produces `ValueTooLarge` after releasing the acquired reference.
- **Reference release:** the Manager read reference is released, by queuing a
  GET completion, as soon as the read ends or the GET fails after `Acquired`.
- **Staging release:** staging is released before `Completed` is sent.
- **Abort:** accepted until a buffer is published, once the connector protocol
  has a cancel message. The GET answers `Aborted` at once.

### Clear and size query

Neither moves bytes. Each has its own small state machine, `ClearOperation`
or `SizeQueryOperation`, that sends one Manager request, `Clear` or
`SizeQuery`, and ends with its answer: `Cleared` or `Size(length)`, or the
Manager's refusal. It holds only its admission slot, and runs in the
key's shard like a PUT or GET, so routing, admission, session teardown and
Manager session loss work the same way.

- **Session teardown:** a clear already sent may take effect, so it ends with
  the Manager's answer, as a PUT does after `Commit`. A size query changes
  nothing, so it ends as `Aborted` at once, but waits for the answer before it
  retires.
- **Local bindings:** an `InvalidateLocally` answer to a clear needs a local
  segment, which this NSClient does not host yet. It ends as a clear refused
  with `Internal`.

## Admission and backpressure

New work is bounded where it enters. Work already admitted always makes
progress.

- **Sessions:** a connector attaches by opening a session. Opening one is
  refused when the maximum number of sessions is open.
- **Manager reservation:** before admitting an operation, orchestration
  reserves reusable RPC credits through ManagerPort: two for a PUT/upsert or GET,
  and one for a clear or size query, which sends one request. Exhaustion returns Busy
  without sending anything. Local admission or routing failure releases the
  reservation. The operation captures its session and submits through an opaque
  ManagerReservation; responses restore its credit before reaching the shard.
  There is no queue watermark check. RPC continues reading during exhaustion.
- **Admission:** the core admits the new operation only if all of these have
  room, and otherwise answers `Busy` with no peer effect:
  - the session's configured limit;
  - the process-wide limit on active operations;
  - for a GET, a free GET completion credit.

  The counts drop when an operation retires, not when its connector gets its
  result. The session's limit therefore does not depend on the session's
  completion-record capacity. The records already bound the unfinished
  operations of a session, and the connector reuses a record once it has the
  result. A limit at the record capacity would refuse that reuse as `Busy`
  while an earlier operation still cleans up.
- **Progress traffic is never refused:** `copy_done`, `abort`, Manager answers,
  transfer results and session events always reach their shard. The connector
  design requires this, so that returning credits never waits behind new work.
  The Manager requests, notices and GET completions of an admitted operation
  use the capacity already reserved for them.
- **Why queues stay bounded:** an admitted operation has at most a fixed number
  of messages in flight at once: two Manager requests, one transfer, one
  publication and one terminal reply. So these queues are bounded by the
  admission limits times that constant, and need no limit of their own.
  RPC limits and operation reservations support these progress guarantees. See
  [RPC design](manager-rpc-readme.md#flow-control-and-limits)
  for response-credit reservations and peer flow limits.
- **Manager port contract:**
  Every reservation captures an RPC session: the one its operation started under.
  The layer refuses a message when that session is no longer
  current, and the core records no answer for it. Returning `QueueFull` for
  admitted work instead violates the port's capacity guarantee: the shard logs
  an error and aborts the entire NSClient process without Rust unwinding,
  including in release builds. A task panic would only stop one shard because
  Tokio catches it. Process abort does not synthesize Manager session loss or
  prove that outstanding transfers or Manager cleanup have finished. This guard
  does not replace the capacity guarantee: the real adapter enforces it through
  owned reservations. InvalidRequest for admitted work is also an invariant failure.
  See the
  [capacity integration requirement](manager-capacity-integration.md).
- **Manager session loss:** the initial integration stops on established
  connection loss and requires a deployment restart. It blocks new reservations
  and notifies the Router of the lost session; Manager retains domain allocations.
  Session replacement and recovery are deferred. The full design allows a new
  session, whose layer tells the orchestrator, which
  atomically replaces the current session id and tells every shard which
  session was replaced. Each shard sends one `ManagerSessionLost` event only
  to live operations that started under that replaced session. A delayed
  notification cannot cancel operations using a later session, even after
  multiple changes; repeating the current session produces no invalidation.
  A message refused with `SessionMismatch` gives its operation the same event;
  queue saturation does not.
  Response routing and shard correlation use `(RpcSessionId, RequestSeq)`,
  because sequences restart in each RPC session. The session travels with the
  response into the shard mailbox, and cleanup removes only requests belonging
  to the operation's original session. The router checks the current session
  under the response-table lock before recording a route or an early answer.
  See "Manager session loss" below. The peer metadata cache is kept, because
  its entries are keyed by segment epoch.
- **GET completion credits:** a GET completion stays with the Manager layer
  after its GET retires, so the active-operation limit does not bound the
  completions the layer holds.
  A GET takes one credit at admission, and the credit returns once the
  completion's delivery is resolved: the Manager acknowledged it, or session
  cleanup settled it. The credit pool has its own limit, larger than the
  active-operation limit.
- **Waiting for staging:** an operation that needs staging when none is free
  waits in `AwaitingStaging`, in a FIFO wait queue, instead of failing.
  - A release returns the slot to the allocator (where buddy allocation can
    merge it with free neighbours), grants a buffer to every queued waiter that
    now fits in queue order, and wakes each by sending a message to its shard.
    Each waiter takes its granted slot when the wake-up arrives, so it never
    races for it. A slot is free only when no waiter fits it, so a new request
    may take a free slot. Because smaller requests are served ahead of larger
    waiters that do not fit, a steady stream of small requests can starve a
    large waiter until its staging-wait deadline passes.
  - A waiter that ends its wait while holding a granted slot passes the slot to
    the next fitting waiter.
  - Allocation and queuing happen under the queue's lock, so no release can
    slip in between and be missed.
  - A wait ends when staging is released, when the staging-wait deadline
    passes, or when the session closes. Before a buffer is published nothing
    else can end it, because the connector protocol has no cancel message.
    The deadline is at least the transfer deadline, since a transfer can hold
    staging that long; it guards against an endless wait and a staging leak.
    Admission bounds how many operations can wait.
  - A value larger than the staging capacity never waits: a GET fails as
    `ValueTooLarge` after acquisition, and a Global PUT is rejected at
    `StartPut` as `ValueTooLarge`.

## Transfers

- **Ownership:** the NIXL owner thread constructs and owns the transfer backend
  using a shared handle to Core's agent after startup registration. Core retains
  the registered regions and agent until shutdown. The backend retains the
  addressing of the local regions, staging and each registered Local segment,
  keyed by region ID. The backend also retains the remote metadata loaded into
  the agent, one entry per peer segment incarnation. Every transfer plan
  carries a `local` range in one of the local regions: a GET reads into it, a
  PUT writes from it. Every transfer plan also carries the validated metadata
  of its remote segment, so the owner never reads shared state.
- **Progress and completion:** NIXL's progress thread runs with NIXL's default
  settings, so UCX progresses even when the NSClient is idle. That matters
  when other peers access this NSClient's segments. The owner learns
  completion by polling `get_xfer_status`. While transfers are running, it
  polls without sleeping for `transfer_spin` after progress, then waits up to
  `transfer_poll_interval` between rounds. With no running transfers, it waits
  for commands.
- **Transfers to self:** a value the Manager places on this NSClient's own
  global segment uses the same path, through staging and NIXL loopback. That
  keeps one completion and fencing path. A direct copy is a later optimization
  if measurements justify it.
- **Transfer deadline:** this and the staging-wait deadline are the core's
  only timeouts. A transfer still running after it is reported as
  `CompletionLost`, as the three-layer design requires for an indefinitely
  pending write. Read staging is quarantined. Write staging stays pinned while
  fencing is attempted, then is quarantined regardless of the fence result.
  Fencing blocks new transfers but does not prove outstanding accesses ended;
  the fenced endpoint cannot be loaded again by that transfer engine.
  Quarantined allocations remain unavailable for the life of the process.
  This is a temporary remediation until OD-009 is resolved.
- **Previously fenced peers:** submission returns `PeerFenced` before posting
  any NIXL transfer. The connector copy has already ended, so the PUT releases
  its staging and sends ordinary `AbortPut`, without another fence or
  `WriteFailed`. A GET whose read is refused this way releases its staging.
  Earlier uncertain transfers remain quarantined. Other submission errors do
  not establish that no access occurred and remain conservative.
- **Peer metadata:** the peer metadata cache holds metadata by
  `(peer, segment, pool_epoch)`.
  - Concurrent misses for the same key are coalesced: the first sends one
    `StableMetadataQuery`, the others wait, and the answer wakes every waiter
    through its shard.
  - An answer for another epoch fails the operation as `StalePlacement`.
  - Entries are dropped on peer death or re-registration notices. The cache
    has a fixed capacity, and the least recently used entry is evicted first.
  - This NSClient's own segments are seeded at registration.

## Session teardown, connector exit and shutdown

Connection loss starts session teardown; there is no separate orphaned
state. The session stops admitting work, and every shard fixes each of the
session's operations:

| Phase at teardown | Outcome |
| --- | --- |
| No buffer published, including a GET still reading | Terminal as `Aborted` now; cleanup when pending answers or transfer results arrive |
| Buffer published, no copy report | Buffer stays pinned until `CopyDone`, `NotStarted` or proven exit, then the operation aborts |
| PUT copy ended, write not yet submitted (`ResolvingPeer`) | Aborts: staging is released and the placement cancelled |
| Write in flight | Waits for the write to finish. Success releases staging and aborts the placement without Commit; failure follows the fencing/abort path |
| Commit already sent | Waits for the actual result; publication may already have happened |

## Manager session loss

The current integration stops Manager and its connected adapters, without
reclaiming old allocations or registering their memory again. An operation sends
the Manager nothing more and ends as ManagerSessionLost. Recovery will need safe
reconciliation of old references and placements. A transfer cannot be cancelled,
so one under way finishes first.

| Phase at loss | Outcome |
| --- | --- |
| PUT or GET waiting for a Manager answer, or waiting for staging | Terminal now; staging wait cancelled; a held GET reference is queued as a completion |
| Clear or size query waiting for its answer | Terminal now; whether a clear took effect is unknown |
| PUT buffer published, no copy report | Staging stays pinned until the copy report, then is released without a write |
| PUT copy ended, write not yet submitted | Staging released, no write |
| PUT write in flight | The write finishes. Ok: staging released, no `Commit`. Failed: fencing is attempted and staging is quarantined regardless of the fence result; no `WriteFailed` or `AbortPut` is sent |
| PUT commit or abort in flight | Terminal now; whether the commit took effect is unknown |
| GET read in flight | Terminal now; the read finishes and its data is discarded |
| GET buffer published | The copy finishes normally |

A PUT write that lands after the Manager reclaimed its slot could corrupt a
reused slot. The Manager must keep such slots out of reuse until the write
cannot land; the NSClient cannot tell it, because the new session does not
know the old placement.

Socket loss alone does not prove the connector stopped copying. When the
frontend has proof that the connector process exited, it reports
`ConnectorExited` for any still-pinned buffer. Unlike `NotStarted`, it does
not claim that the copy never ran, and it ends the operation as `Aborted`. The
session is freed when its last operation retires.

NSClient shutdown:
1. Close admission on every session.
2. Let admitted operations finish, or settle them through session teardown.
   Wait until no operation is active; there is no drain deadline.
3. Wait until the delivery of the last GET completions is resolved, which
   returns every completion credit.
4. Stop the shards and the transfer engine.
5. Deregister regions.

An NSClient restart is cold and currently requires a deployment restart. Safe
dead-peer cleanup and reclamation of old references and slots remain to be
implemented.

## Configuration

| Setting | Purpose |
| --- | --- |
| Shard count | Parallelism across keys, one worker task per shard |
| Maximum sessions | Bound the connector attachments open at once |
| Per-session and process-wide admission limits | Bound all queues and memory |
| GET completion credits | Bound GET completions waiting to be sent |
| RPC request credits | Reserved before admission; the initial budget is two per PUT or GET and one per clear or size query. Cleanup and completion owners retain the credits they need after retirement |
| Staging-wait deadline | End a wait for staging; at least the transfer deadline |
| Transfer deadline | Detect lost completions |
| Transfer poll interval | CPU versus completion latency |
| Transfer spin duration | How long to poll without sleeping after progress before using the poll interval; zero disables spinning |
| Peer metadata cache capacity | Bound cached metadata; startup constructs the cache using `OrchestrationConfig.peer_cache_capacity` |
