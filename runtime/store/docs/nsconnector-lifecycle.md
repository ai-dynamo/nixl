# NSConnector session and resource lifecycles

This document describes attachment resources, shared records, fixed regions and
safe teardown. See [the architecture](nsconnector-readme.md) for components and
[operation execution](nsconnector-operations.md) for submission, handles, copying,
admission, FIFO dispatch and operation outcomes.

## Ownership

| Owner | State and responsibility |
| --- | --- |
| Connector session | Socket, region table and mapped backings, current epochs, namespace, identity source, copy registry and admission limits |
| Coordinator | Logical-call and item metadata, transport progress, record credits, private results and teardown ordering |
| IPC transport | Validated framing/FDs, region address translation, shared-record access and notifications |
| NSClient | Allocations, grants, store interaction, terminal publication, retained readers/writers and safe physical reuse |

Ending connector access does not prove that NSClient ended its own access or
reclaimed an allocation. Record retirement, data-buffer release and downstream
resource cleanup are distinct events with separate owners.

## Attachment setup and memory

Connection setup and attachment establish the protocol version, session identity,
namespace, region table and record capacity before operation admission opens.
NSClient admits the peer using Unix peer credentials with matching effective UID
and obtains process identity/death evidence that cannot be confused by PID reuse.
The handshake passes one memfd per data region, the completion memfd and both
eventfds through SCM_RIGHTS. The connector validates descriptor count, region
kinds, seals, sizes and layout bounds, then maps them with MADV_DONTFORK.
Each data region has an independent NSClient mapping and NIXL registration;
connector validation and leases follow the corresponding region.

Handshake progress has a deadline. A logical FD exchange need not fit one socket
read or write; truncated ancillary data, incomplete exchange and malformed tables
are rejected. Completion capacity is a configurable limit fixed at attachment
creation. Data-region backing, geometry and epoch remain fixed until the
attachment ends. A resource change requires a fresh validated attachment; live
refresh is outside the implemented scope.

Record capacity and assignments are defined under
[shared completion records](#shared-completion-records).

A buffer publication has reserved shared storage and needs no socket reply queue.
Socket requests and control still require bounded buffering, correct partial-frame
handling and regular read/write progress. Accepted messages are never silently
dropped because a socket buffer is full.

The attachment namespace is fixed. Every operation constructs its object identity
from that namespace and the supplied key. NSClient must reject a request naming a
different namespace from its attachment.

After the attachment handshake, only the connector sends session frames:
`Requests` and final `Detach`. NSClient publishes buffer grants and terminal
results in shared records, with eventfds as wakeup hints. There is no NSClient
session frame or Detach acknowledgement; an incoming frame is a protocol fault.
The progress thread monitors the socket while the application is idle.
See [fixed-region attachment](#fixed-region-attachment) for region lifetime rules.

Each socket message is carried in a frame: a length prefix followed by encoded
message bytes. The receiver checks the declared length against a configured
maximum before reserving a message-sized receive buffer or decoding the bytes
into message fields. Every decoded message is untrusted: validate its kind,
identities, namespace, lengths and references before acting. Invalid framing or
safely identified protocol violations initiate session teardown while retaining
outstanding access obligations.

### Trust model

The MVP assumes cooperative participants in a single-tenant deployment. Data
regions are mapped read-write; grant validation cannot prevent an attached
process from deliberately accessing bytes outside its granted buffer. UID and
namespace consistency checks do not provide per-namespace authorization or
isolation between hostile applications. Namespace selection remains caller-managed.
Protocol messages are still validated against invalid and stale input; stronger
authorization and memory isolation require a separate design.

## Operation identity

The connector's completion role mints IpcOperationIds: `prepare` assigns the
next checked, strictly increasing ID for every operation kind. Minting where the
record is written keeps IDs increasing without a caller-side lock. Each item
receives one identity; its publication, copy outcome and terminal result use
that identity. An attachment has one session ID and one completion mapping, so
IDs are unique per session, as NSClient's `(session, operation id)` key requires.
Independent attachments have independent counters. Exhaustion closes admission
instead of wrapping or repeating a tag. Items queued behind full record credits,
settled locally or rejected before dispatch have no operation ID; their batch
and input indices identify them.

The logical record identity is the session, operation ID and record index. The
operation ID is also the record's tag in its shared state word, and the request
carries that assignment. Both endpoints validate updates against it. IDs do not
wrap within an attachment; exhaustion closes admission and requires a fresh
attachment. Record indices are
reusable storage locations, not operation identities. Private logical-call,
microbatch and original input indices preserve slicing and result order; no
batch ID is added to the wire frame. They do not replace item identities or the
NSClient/Manager identities used for mutation/acquisition accounting.

A record permits one initiating item dispatch and one actual copy outcome when a
copy phase exists. Stale or duplicate requests cannot reset a newer record.
Ready bits and eventfd wakeups carry no operation identity. A delayed hint can
refer to a reused index, so its reader checks the current record assignment and
published state before payload access. The coordinator never replays an unresolved operation in a new
attachment. Outstanding work is bounded by logical-call admission and record credits.

## Shared completion records

NSClient creates and initializes a dedicated completion memfd for each attachment.
Its record count is a configurable limit, fixed for that attachment. Connector and
NSClient map the same memory at potentially different virtual addresses. Record
capacity bounds simultaneously reserved items and
terminal results not yet observed; it does not bound the full logical batch size.

The coordinator owns a private free-index list, initially containing every record
index. Reserving one index or returning it requires constant work without scanning
the shared table. Reserving a microbatch requires its complete set of indices;
check that enough are free before taking any. One coordinator serializes allocation
and retirement, so callers do not compete to partially reserve a batch. Logical-call
admission and record-credit limits remain separate.

The connector first reserves an unpublished Prepared token and initializes its
fields. Dispatch consumes it and release-publishes Assigned before the first
socket write. The request identifies the operation, index and counter.
NSClient acquires the matching
assignment before initializing its own fields for that valid request. A retained
state from the previous assignment cannot be interpreted as buffer readiness or
completion of the new one.

One state word passes record ownership between endpoints. Only the current owner
writes, then passes the turn with a release store. The 128-byte record holds
NSClient's buffer reference and terminal result, and the connector's actual copy
result. The buffer reference includes region, offset, length, direction and epoch.
Variable-length request/control metadata remains on the socket. Exact layouts,
alignment, atomic widths, tags and enum encodings belong in the IPC specification;
shared atomics must be supported across processes on the negotiated host layout.

### State ownership

| Writer | State | Meaning |
| --- | --- | --- |
| NSClient | BufferReady | A retained buffer's complete reference is published for validation; copying still requires local region readiness and copy permission |
| NSClient | Completed | Terminal status/result is available; NSClient has ended all old-record payload access |
| Connector | Assigned | Request identity is published; NSClient owns the next turn |
| Connector | CopyDone | Actual copy outcome is published and connector data-buffer access has ended |

The four shared phases alternate ownership. Copying remains local while the
connector holds the BufferReady turn; it has no separate shared publication.

NSClient keeps request receipt and admission bookkeeping internal. There is no
separate shared acceptance publication.

BufferReady publishes the complete retained buffer reference; it does not bypass
local grant validation or the copy-start gate.
NSClient retains the allocation before writing the reference, publishes readiness
with release ordering and signals the connector through the ready bitmap/eventfd.
The reference remains valid and its fields immutable while the permitted copy can
access it. There is no socket buffer-publication reply. Early refusals, clear and
size query can reach Completed without a buffer or copy phase.

For a published grant, Completed waits for ended-access evidence even when
cancellation or rejection is decided earlier. Until CopyDone, truthful NotStarted
or reliably attributed connector process exit establishes safety, NSClient retains
the grant and records its pending failure privately. It cannot publish a terminal
state allowing reuse while old connector work can still access the record.

NotStarted is a copy outcome proving that the operation never accessed the grant
and can never start copying. A private Idle-to-Excluded decision atomically
excludes the worker's Idle-to-Started decision. Only the winner can supply its
report. NotStarted is distinct from a callback that ran and failed or
partially copied bytes. Internal request admission or BufferReady does not prove
a successful store mutation. A dispatched request cannot be presumed to have no
effect merely because no matching shared publication is observable.

Operation result semantics are defined under
[operation outcomes](nsconnector-operations.md#operation-outcomes).

### Visibility and record reuse

Writers publish payload before the matching state using release ordering. Readers
acquire that publication before reading its payload. Consumed local tokens and
runtime turn checks enforce allowed state changes; shared transitions use release
stores. Each reader also validates the operation tag. An endpoint
serializes its own tasks that could otherwise
access its fields concurrently. A publisher consuming peer data first acquires
that peer publication; a release-only update is not a substitute for that acquire.

Operation tags identify record assignments. They do not make separately written
payload safe to reuse. Reading a tag twice cannot protect a non-atomic payload while
another process rewrites it. Reuse requires quiescence: every old payload reader
and writer has finished. A completed operation cannot write another payload after
its index has been returned. Delayed ready bits or wakeups only request inspection
and do not write an old result into the reused record.

The handoff is:

1. NSClient finishes all old-record payload access before publishing Completed.
   Deferred cleanup retains any required information privately.
2. Connector acquires the matching Completed state, saves terminal status and
   returned metadata privately, and ends all old record access, including report work.
3. The coordinator retires the active assignment and returns its index exactly
   once to the private free list. There is no shared or local Consumed state and
   no extra consumption acknowledgement.
4. A later request can reserve the index with a new counter. Private result
   snapshots remain available to application observers and logical batches.

A local refusal can consume its unpublished Prepared token to return the
reservation. The operation ID still advances. After dispatch consumes Prepared, no
token can abandon the assignment. Once any request may have
been dispatched, session failure does not authorize reusing its record for another
operation. A closing attachment never admits replacement work; a fresh attachment
has a separate completion mapping and identity.

Completed does not mean all physical buffers have been reclaimed. Cleanup after
record retirement uses private state and retains its buffer/reference holds until
those accesses end. Counter and operation tags cannot repeat within an attachment.

### Notifications

Each direction has one ready bitmap and one non-semaphore eventfd. The bitmap has
two levels:

- Record level: one bit per index, packed into 64-bit words.
- Summary level: one bit per record-level word, indicating a word to inspect.

For a configured limit of N records, each direction has ceil(N/64) record-level
words and ceil(N/4096) summary words.
NSClient marks the connector's bitmap for BufferReady and terminal updates; the
connector marks NSClient's bitmap for copy outcomes. Eventfds carry wakeups, not
record indices or counts of completed operations.

A writer:

1. Writes its owned payload and publishes the matching state with Release.
2. Atomically sets the index's record-level bit using fetch_or with Release.
3. Atomically sets that word's summary bit using fetch_or with Release.
4. Signals the peer eventfd. Several updates may share a wakeup.

A reader:

1. Reads/resets the eventfd counter before inspecting ready work.
2. Uses swap(0, Acquire) on each summary word to take its marked groups.
3. Uses swap(0, Acquire) on those record-level words to take their marked indices.
4. Acquires and validates each indicated record's current state/assignment, then
   processes that state. Claimed work exceeding a processing budget remains in a
   private pending-work set; it is never discarded when the shared bits are cleared.

fetch_or preserves concurrently set bits. swap atomically takes the existing bits
and clears that word: an update before the swap is included in the captured value;
an update afterward remains for the next pass. A writer setting a record bit after
its word was taken subsequently marks the summary and signals the eventfd. A
summary bit leading to an empty record-level word is harmless. The eventfd's
increment and read/reset are serialized; a new signal is either covered by the
current inspection or remains pending. Interrupted system calls must be handled;
a saturated nonblocking eventfd is already readable. Other notification failures
follow session teardown.

Normal detection checks the small summary and marked groups rather than all record
payloads. Its work is proportional to summary size, selected words and indicated
records; it is not constant for arbitrarily large tables. Duplicate/coalesced hints
cannot repeat copies, result settlement or index return. A healthy publication
sequence does not require a periodic full-record rescan. During teardown, however,
inspect tracked outstanding records directly: a peer may publish Completed and
fail before setting either bitmap level or signalling the eventfd.

## Buffer grants and copy permission

A buffer publication identifies the operation and record index,
region, offset, length, access direction and pool epoch. NSClient retains the
allocation, writes this reference in the shared record and publishes BufferReady
before signalling the connector. Each process derives an address from its own
mapping; the record carries no cross-process pointer.

The coordinator acquires BufferReady and validates its reference against the
outstanding operation, record index/counter, region metadata, bounds, logical
length, direction and caller buffer. Checked bounds precede address derivation.
Lease acquisition is local and adds no IPC permission request. Invalid references
never invoke copy code. If the record is safely correlated, the connector supplies
truthful NotStarted and tears down the faulty session; it cannot write an arbitrary
index merely because untrusted metadata named it.

Acquiring copy permission and closing that permission on failure are arbitrated
atomically when the worker is ready to begin, rather than when BufferReady first
arrives or work enters the pending queue. A lease retains the original mapping and
grant contract until access ends. Closure cannot retract permission from an
acquired lease. The worker tries Idle to Started on the private gate immediately
before touching bytes. The coordinator can instead win Idle to Excluded. No
Copying state is published. After the worker reports actual ended access, the
coordinator publishes the copy outcome and CopyDone and notifies NSClient.
A callback cannot report success merely because it scheduled background access,
or keep the scoped buffer after
returning.

Size query and clear use their terminal metadata/status without a copy phase.
The connector checks consistency with its own copy outcome: peer terminal success
cannot turn a failed or unperformed required copy into a successful value operation.
A contradictory result is a protocol fault, not permission to release active access.

## Fixed-region attachment

PoolEpoch identifies a region's registration incarnation. It is distinct from a
reservation serial and a completion-record operation tag. Local and Staging regions
have independent metadata; a Staging epoch is not compared with an unrelated
Global destination's epoch.

Backing, geometry and epoch remain fixed after attach. Every buffer grant must
match the attached region and epoch and pass direction, length and bounds checks.
The connector does not install replacement descriptors, pause regions or resume
old operations under a new epoch. Live refresh requires a separate protocol and
implementation.

Changing region resources requires ending the old attachment and establishing a
fresh validated one. Closing the old socket or changing an epoch number does not
end a running copy or permit early reuse of its mapping or caller buffers.
NSClient owns NIXL registration, store references and physical reclamation.

## Session failure and teardown

Connector failure, NSClient failure, socket EOF/error and protocol faults close
the affected session. Unexpected copy-worker termination uses the same teardown
path. Admission, new dispatch and copy permissions close immediately.
The attachment cannot resume or reattach under the same identity. Logical closure
is separate from finishing old access and freeing its resources.

The coordinator selects each item's outcome during failure handling. It exposes
that outcome only after all application-buffer and callback access has ended:

| Evidence when the item is inspected | Selected application outcome |
| --- | --- |
| Terminal result already saved privately | Preserve it |
| Matching valid Completed record observed with acquire ordering | Save and preserve that terminal result |
| Proven never dispatched | Local failure with no peer effect |
| Dispatched without an observed definitive terminal result | Session failure; store effect may be unknown |

Inspect tracked outstanding records directly even when their ready bits are clear.
A peer may have published Completed before failing to mark or signal it. This is
a teardown pass, not a simultaneous snapshot of all records and not a wait for
future results. Once an item is failed, a later Completed publication never revises
its application outcome. An already-issued mutation can still have committed;
failure does not promise rollback, definite cancellation or safe automatic retry.

A copy permission not acquired before closure is excluded from starting, including
published work still waiting for the worker. When safe to correlate, publish
NotStarted so NSClient knows no access occurred and none can begin. An acquired
copy lease remains retained until its access actually ends. A surviving copy worker
finishes and reports the actual copy outcome; the connector publishes CopyDone
and retains the selected session-failure outcome.
This post-closure reporting is for cleanup only; it does not resume the operation
or recover a later peer result. The handle remains pending until all application
access ends, then exposes that selected failure. Neither a synchronous wrapper nor
unwinding may release borrowed caller memory while that copy is active.

NSClient closes its admission, serializes safe abort/settlement against its store
work and retains one cleanup owner. Work that can safely be aborted is aborted.
Already-issued irreversible work follows the required store settlement path; it
cannot be recalled merely by closing the socket. This private settlement does not
turn a connector's frozen failure into a late success. Application outcomes are
settled from observed terminal records and local dispatch/access facts.

NSClient keeps every published buffer pinned until positive ended-access evidence
CopyDone/NotStarted, or reliably attributed connector process exit. A free
liveness lock of the connector ([attachment handshake](ipc-attach-handshake.md#liveness-locks))
supplies that evidence without PID-reuse ambiguity. Cleanup retains
the record mapping, notification resources and peer-owned holds needed to obtain
that evidence. NSClient's own transfers/readers/guards must also end before allocator
reuse. EOF, a deadline, a mapped page or memfd seals do not prove ended access.

The connector retains its progress/cleanup owner, mappings and FDs while local
copies or record work still use them. Its failed attachment never reuses unresolved
records for new operations. NSClient may still own its mapping and pending cleanup
after connector-local resources are released. A fresh attachment has independent
identity and completion storage; operations and unknown results never migrate or
replay automatically.

## Deadlines, peer death and resource bounds

Connection/handshake budgets bound setup. `Options::operation_timeout` supplies
separate queue and execution budgets. The queue clock starts at submission and
continues for every undispatched item, including the tail of a partially
dispatched batch. Queue expiry settles only those items locally with
`LocalFailure::Deadline`, without closing the attachment or affecting the peer.
Saved results and already-dispatched items remain tracked; the call retains its
ticket until every item settles and all application access ends. Later slice
dispatch does not restart the tail's queue clock.

Each dispatched item starts its own execution clock when its record is dispatched,
before sending the request. That budget covers grant waiting, copying and terminal
completion. Later slice dispatch never restarts an older active clock. An active
execution deadline closes the attachment with `LocalFailure::Deadline` and uses
the failure/teardown rules above, including preservation of observed terminal
results. It does not permit early release of an active copy. A handle's
`wait_timeout` returns `Ok(None)` while not ready; it does not cancel execution,
select an outcome or end memory-lifetime obligations. Closing a socket or reaching
a deadline does not prove that any old access has ended.

Socket failure is a session failure regardless of whether peer process death has
been proved. Process-exit evidence is a separate cleanup fact. Preserve observed
terminal results under the teardown pass; unresolved dispatched work fails with
possibly unknown effect. A running copy must end before its handle becomes ready,
its borrowed application memory is released or its synchronous wrapper returns.
Neither socket failure nor peer death undoes an already-issued store mutation or
downstream transfer.

Per-session active/queued limits, maximum logical-batch size and the configurable
record limit bound accepted work and private result storage. The record limit
does not guarantee throughput. The buffer reference increases record payload
requirements; exact byte size is determined
by the IPC layout, rather than an assumed per-record allocation estimate.

Completed observers retain private status/metadata, not session mappings or
allocations. Applications own handles they keep.

A configurable timeout measured from callback start closes admission, excludes
unstarted copies and begins session teardown. The application stays alive; the
timeout does not interrupt the callback. Quarantine affected resources until access
ends, with no additional quarantine timer. Application buffers and callback context
must remain valid, and the affected result handle stays pending. Reclamation
requires callback return or connector-process exit proving its access ended, plus
the end of NSClient's accesses. A callback which never returns can retain resources
and block affected-region drain indefinitely; the coordinator remains responsive.

These bounds do not impose a per-process attachment cap or guarantee eventual
peer reclamation. Repeated fresh attachments while failed-session cleanup retains
work can increase aggregate usage. Attachment quotas and peer retention policy
are separate extensions. Settling local responsibility or reporting uncertainty
never authorizes physical peer reclamation by itself.

## Shutdown, fork and recovery

```text
Normal:  Connecting -> Open -> Draining -> Detaching -> Closed
Failure: any live phase -> Closing -> Closed after local access/cleanup ends
```

Only Open admits new logical calls. Normal shutdown:

1. Close logical-call admission and initiating dispatch.
2. Settle queued work and undispatched batch tails locally with no peer effect.
3. Finish dispatched items and copy work, including shared reports/results.
4. Save terminal results and retire records after old accesses end.
5. Detach on the usable connection and release local mappings/FDs after local
   access and progress obligations end.

Shutdown preserves settled batch results and marks only undispatched items with
a local shutdown outcome. It does not roll back successful or already-issued
work. Keep the copy worker available while dispatched items may still publish
buffers or need copies; an empty pending-copy queue alone does not prove shutdown
can stop it. The coordinator continues protocol progress until these obligations
end, rather than blocking that progress while waiting for the worker to exit.
A shutdown wait timeout cannot destroy either thread or a mapping under an active
callback. Dropping the last connector handle requests drain. Dropping result
observers alone does not request drain or cancel work.

Completion wakers, which notify the application that a result is ready, run on
the coordinator. Blocking `put`, `upsert`, `get`, `size_query`, their blocking
batch forms (including `_with`) and `shutdown` on that connector would make the
coordinator wait for itself. These calls return
`LocalFailure::Reentrant` before submitting work or requesting closure; a rejected
GET leaves its destination unchanged. The waker should notify the application
and return; an application thread makes blocking calls.

Submissions and blocking Connector wrappers called from a copy function or its
context on the same attachment return `LocalFailure::Reentry`, distinct from the
coordinator's `Reentrant` error. Registry replacement remains permitted. Generic
handle waits first check the creating PID. A copy callback or retained-context
destructor waiting on a pending handle from the same attachment receives
`LocalFailure::Reentry`, including with a zero timeout. Ready results remain
readable and nonblocking Future polling remains available. This guard does not
cover coordinator reentry: a handle wait must not block a completion waker.

Failure uses Closing, fails unresolved work and retains only the cleanup progress
needed to end old accesses; it does not attempt detach on a broken socket. Closed
is irreversible and means local access/progress have ended, not that every peer
hold or quarantine has been reclaimed. NSClient gives detach/hangup one cleanup
owner and cannot revive a closed attachment during cleanup.

Independent attachments have separate identities, record tables, queues, copy
registries and coordinator/copy-worker threads. One connection failure does not
close another.
A whole NSClient failure affects its connections and fails their unresolved work
under the same access-retention rules.

Connector and result handles record their creating PID. Operational methods,
blocking waits and Future polling reject post-fork use with `LocalFailure::PostFork`
before acquiring internal locks or touching socket/mapping state. Clone and drop
use separate child-safe handling; child drops leave inherited state untouched.
Data and completion mappings use MADV_DONTFORK. A child
creates a fresh connector; mapping flags do not replace the PID gate or authorize
inherited FD use.

Restart, a region-resource change or session-failure recovery requires a fresh
attachment and validated resources. Old grants and operations do not migrate, and
unknown mutations are not replayed. Warm restart/resumption and live region
refresh are extensions.

## Validation requirements

Portable tests must cover checked operation/counter identities, free-index
accounting, record state and notification races. Linux integration must use separate
processes and actual Unix sockets, SCM_RIGHTS, memfds, shared atomics and eventfds.
These are acceptance requirements, not a statement of existing test coverage.
[Operation validation](nsconnector-operations.md#validation-requirements) covers
submission, copying, FIFO dispatch and result observation.

Required session/resource scenarios include:

- Record credits under logical batches larger than the table; exactly-once index
  return without Consumed, new operation tags, delayed hints and no old task
  accessing a retired record payload.
- BufferReady as the first shared publication for a copy operation, with a complete
  buffer reference and bounds/direction/epoch validation. Invalid references are
  rejected. Early refusal, clear and size query can publish Completed directly,
  without BufferReady. Saturated socket request/control buffers cannot cause
  dropped frames or block shared copy/completion progress.
- Two-level bitmap publication/clearing races, concurrent bit setters, multiple
  records sharing a wakeup, empty marked groups, bounded processing of claimed bits
  and eventfd read/reset racing a signal.
- Failure after publishing Completed but before either bitmap/eventfd update;
  direct inspection of outstanding records, preserved valid results, frozen local
  failures and no later outcome recovery. Absence of BufferReady or Completed is
  not proof of no effect for a dispatched request.
- Failure before/during copy, CopyDone for cleanup after closure, truthful NotStarted,
  no mapping/allocator reuse under old access and continued progress in another
  independent attachment.
- Fixed region backing, geometry and epoch throughout the attachment; grants with
  unknown regions, stale epochs, wrong directions or invalid bounds cannot start a
  copy. Closing an attachment does not release an old mapping while access remains.
- Shutdown with undispatched batch tails, queued published copies and acquired
  leases, including a dispatched request publishing a buffer after shutdown begins:
  the worker remains available until that work ends. Include dropped operation
  observers, post-fork rejection and explicit fresh attachment after failure.
- Required peer retention through clear/replacement and reference completion;
  these verify the exposed-buffer lifetime contract within this module boundary.

Controlled tests validate connector behavior and its required peer contracts.
The [real test coverage](nsconnector-readme.md#implemented-test-coverage) also uses
NSClient, Manager and NIXL self transfers. These paths do not establish general
distributed placement, fencing or production reclamation; those remain
NSClient/store responsibilities. Exact shared layouts and message encodings belong to the separate IPC specification; these
documents define the connector behavior that its implementation must support.
