# NSConnector operation execution

This document describes the operation core, copying and result behavior introduced
in [the connector architecture](nsconnector-readme.md). Attachment resources,
shared-record mechanics, fixed-region lifetimes and teardown are defined in
[session and resource lifecycles](nsconnector-lifecycle.md). Current Rust batch
entry points are listed below; bindings and safe borrowed asynchronous adapters
remain separate work.

## Submission, observation and readiness

The coordinator retains each operation's request metadata, selected copy context
and access obligations independently of result observers. Handles only observe
progress. Readiness establishes that no connector task can later access the
operation's application buffers or callbacks.

Submission performs local validation and bounded admission and returns a result
handle without waiting for a peer reply, buffer availability or operation completion.
Accepted work starts through the coordinator and progresses even if its handle is
never polled or awaited. Dropping the last observer neither cancels execution nor requests
session shutdown.

Every whole-call local refusal, including invalid input, Busy and a closed session,
returns an already-completed failed handle without dispatch. Batch-local item
failures remain in their original result positions while valid items can execute.
The batch handle becomes ready only after all items settle and all application
access has ended.

Put and upsert require at least one logical value byte. Reject zero-length values
locally before completion-record reservation, IPC dispatch or copy invocation.
A single-key call returns a ready failed handle with an invalid-value-size error;
its synchronous wrapper returns the same error. In put/upsert batches, reject
only the affected items and let valid items continue under the existing per-item
validation rules.

A handle exposes one private completion state through blocking waiting and Rust
Future observation. A synchronous wrapper submits through the common core, waits
for readiness and returns that terminal success or failure. Neither waiting nor
polling performs a copy or drives IPC. Polling checks the result and subscribes to
readiness without losing concurrent notifications. Result publication is once-only;
blocking and asynchronous observers are notified without running their wakeup code
under internal state locks.

Keep three facts distinct:

- A shared Completed record supplies the peer's terminal outcome and permits
  record retirement under its ownership rules.
- The coordinator selects and preserves the application's outcome, including a
  local failure chosen during teardown without a peer terminal result.
- The result handle becomes ready only when that outcome is selected and every
  connector access to its application buffers and callbacks has ended.

A selected failure therefore remains private while a copy still runs. Once access
ends, publish that failure to observers; a later peer result cannot replace it.
If a callback never ends, the handle may remain pending after the session fails.
Readiness does not require all NSClient/store resources to be physically reclaimed.

`OperationHandle::wait_timeout` can return `Ok(None)` without making the
operation terminal.
It does not cancel execution or end memory-lifetime obligations. Saving results
privately lets completed observers outlive shared-record reuse without pinning
record slots, data-region mappings or the operation's execution context.

### Application-memory lifetime

The application owns its source/destination buffers and callback storage. They
remain valid through completion; put/upsert sources remain immutable and get
destinations are reserved for connector access. The retained execution context
does not itself extend the lifetime of borrowed application storage. Dropping an
observer does not end these obligations; another completion observation or a proven
drain is needed before releasing or reusing that storage.

An internal interface relying on unchecked lifetime promises has an explicitly
unsafe boundary. A droppable borrowed Future alone does not keep memory valid for
independent background execution. Safe asynchronous API adapters must enforce
appropriate ownership or lifetimes when that API is designed; the core need not
copy or take ownership of the value bytes.

Synchronous wrappers keep their borrows valid through normal completion, errors
and unwinding until no connector work can access them. A timeout or an early
selected error cannot release those borrows while a copy remains active.

## Copy selection and execution

| Mode | Selection | Execution |
| --- | --- | --- |
| AUTO | Registered `(src_device, dst_device)` override, otherwise built-in CPU byte copy (`CpuDram <-> CpuDram`) | Attachment's copy worker, under the scoped lease |
| CALLBACK | Caller-supplied `CopyFunction` with context valid through completion and compatible with worker execution | Attachment's copy worker, under the scoped lease |

`Connector::register_copy_fn(src_device, dst_device, function)` sets or clears
(`None`) the `AUTO` override for `(CpuDram, CpuDram)`, `(Vram, CpuDram)`, or
`(CpuDram, Vram)`. `(Vram, Vram)` is rejected with `LocalFailure::InvalidInput`
until GPU-backed store pools exist. `Connector::clear_copy_fns()` clears all
overrides.

The call takes a strong snapshot of its selected registered function before
admission. One logical batch retains that function across all its slices, while
each item retains only the selection for its own `(src_device, dst_device)` pair.
Registry changes affect later calls, including when an earlier call waits in the
queue. Registered functions must support simultaneous calls from
independent attachments. All copies within one attachment execute serially,
including callbacks from different calls and batches. Copies on different
attachments may run concurrently. The worker uses FIFO order among ready copy
jobs, which need not match request submission order.

No connector lock is held while application copy code executes or a replaced
registered function is destroyed. Copy failure or panic is reported as the actual
copy outcome. A callback or retained-context destructor cannot recursively
submit work, wait on a pending operation handle, or wait for shutdown on the same
attachment. Both handle wait methods return `LocalFailure::Reentry` for a pending
handle, including a zero timeout. Ready results remain readable, nonblocking
Future polling remains available, and independent attachments can make progress.
Rejected waits do not cancel the operation or end its memory obligations.

A copy function returns only after its actual memory access has ended. It cannot
retain the scoped buffers for later background access or report success merely
because it scheduled a copy (custom GPU callbacks must synchronize their stream
before returning `Ok(())`).

### MVP execution policy

The coordinator owns operation transitions and connector-side shared-record
publications. The copy-execution component uses one dedicated worker per attachment.
It runs AUTO copies and CALLBACK functions independently of the submitting thread
and of result observation. Callback code and captured context must permit execution on
that worker; callbacks tied to an application thread are unsupported by this MVP
policy. The core retains its copy context independently of observers, while the
application retains its memory-lifetime obligations.

Validated grants enter the copy worker's FIFO queue once eligible for copying.
An earlier request with no ready grant does not reserve the worker or prevent a
later ready job from copying. Request dispatch order does not impose copy order.

Pending copy work is bounded by the existing admission and completion-record
limits. A published grant remains retained while waiting for the worker; this
wait adds neither an independent copy-queue limit nor a new Busy result after
publication. Copy permission is acquired only when the worker is ready to begin.
Work still waiting without permission can be excluded from starting and reported
NotStarted during teardown. An acquired lease remains retained until access ends,
even if the session closes before the worker receives start permission. Excluded
jobs cannot later access their buffers or retired record payloads. The worker's
start decision and ended-access reports are local. The worker tries Idle to
Started immediately before access; the coordinator can instead win Idle to
Excluded. The coordinator publishes CopyDone after actual access ends or proven
exclusion. There is no shared Copying phase. See
[copy permission](nsconnector-lifecycle.md#buffer-grants-and-copy-permission)
for grant validation and start-gate arbitration.

The coordinator continues servicing IPC while a copy executes. A callback that
never returns stalls subsequent copies on that attachment and can prevent drain;
it does not block the coordinator's event loop. A configurable callback execution
timeout initiates [session teardown](nsconnector-lifecycle.md#deadlines-peer-death-and-resource-bounds)
while retaining resources until access ends. Copy errors and caught callback
panics report failed copies without terminating the worker. Unexpected worker
termination closes the attachment, with no automatic copy retry and no reclamation
without positive ended-access evidence.

Normal shutdown keeps the worker available while dispatched items may still need
copy work. The copy-execution boundary allows future worker pools, shared executors
or application-driven execution without changing the operation core or IPC
contract. Those policies are separate designs; MVP requests use the FIFO dispatch
rules below.

## Admission, validation and dispatch

A session has configurable active and queued logical-call limits. A single-key
call and a whole logical batch each consume one ticket when admitted. Empty or
all-invalid batches settle locally before admission and consume no ticket. When
capacity is exhausted, the call returns a ready handle containing local Busy without dispatching a request.
The connector does not retry automatically; the application may retry.

Accepted queued calls enter active admission in FIFO order. Each attachment's
coordinator establishes submission-queue order, including for concurrent callers.
Dispatch the oldest admitted call's undispatched valid items before dispatching
the next call. A batch's bounded microbatches follow input order and do not
interleave with another call's requests. Locally rejected items require no dispatch.

After a call is fully dispatched, the next admitted call can dispatch without
waiting for that call's completion, subject to the existing limits. This permits
concurrent in-flight operations and out-of-order completion. If the oldest
undispatched work is blocked by record credits, later calls do not bypass it,
even when they need fewer credits.
There are no priorities or round-robin interleaving. Copy reports, completions,
record retirement and session control remain independent of this request
queue; copies use their separate FIFO of ready jobs. This request order applies
only within the attachment and does not order independent attachments.

A ticket remains owned until the whole call settles, including its locally cached
item results. The maximum logical-batch item count bounds metadata and result
storage per ticket. Completion records supply a separate credit bound on dispatched
items. These bounds do not require retaining a record for every item in a large
logical batch at once.

Before dispatching a microbatch, reserve all of its item records together. Do not
hold partial reservations while waiting for the rest. Each microbatch must fit
half the negotiated record capacity (at least one item) and configured
item/encoded-byte limits. An item
that exceeds a configured microbatch bound is rejected rather than bypassing it.

For example, a 1,000-item logical batch can progress through a 64-record completion
table using slices of at most 32 items, further limited by configured item and
encoded-byte bounds. This leaves credits for another slice while earlier items
are still active.
Terminal statuses and returned metadata are saved privately by input index, and
records are reused for later items. This is a result snapshot, not an object-value
or placement cache. The call retains its ticket until all 1,000 results settle.
Active/queued call limits also bound other accepted calls; returning record credit
does not admit unlimited new logical calls. A later call waits until all valid
items of this batch are dispatched, even while the batch waits for credits for
its next slice. After the last slice is dispatched, the later call may dispatch
as capacity permits without waiting for all 1,000 terminal results. See
[batched operations](#batched-operations) for per-item result bookkeeping.

The connector validates the complete logical batch before dispatching its first
microbatch. Validation preserves original input indices:

- **Batch structure:** malformed structure, such as mismatched key/value vector
  lengths, rejects the whole call locally before any item is dispatched.
- **Individual items:** a malformed object receives its own local failure. Other
  valid items remain eligible for execution; the rejected item is neither submitted
  nor copied.
- **Empty values:** a zero-length put/upsert value receives a local invalid-value-size
  item error without record reservation, dispatch or copying. Valid items continue.
- **Duplicate keys:** if a key appears more than once in the logical batch, reject
  every occurrence locally, including the first. Detect duplicates across the whole
  input before dispatch, including occurrences in different microbatches. Unrelated
  valid items remain eligible for execution.

`Options::operation_timeout` supplies separate queue and execution budgets.
The queue budget runs from submission and applies only to items not yet dispatched.
Queue expiry settles those items locally with `LocalFailure::Deadline`, without
closing the attachment or causing a peer effect. For a partially dispatched batch,
only its undispatched tail expires; saved results and dispatched items remain
tracked until the whole call is ready. Dispatching a slice does not restart the
remaining tail's queue budget.

Each item's execution budget starts when its record is dispatched, before its
request is sent. It includes waiting for a grant, copy execution and the peer's
terminal result. Dispatching later slices never restarts earlier items' execution
clocks. An active execution deadline closes the attachment with
`LocalFailure::Deadline`; observed terminal results and actual ended-access
requirements follow the normal failure rules. Dispatched work can have an unknown
effect. A handle's observation timeout is separate: it leaves execution and
memory-lifetime obligations active.

Existing operations' copy reports, terminal observations, session control and
record retirement have a progress path independent of new-call admission. A full
queue or an exhausted record table must not block the work needed to return credits.
The event loop services nonblocking socket reads/writes, notifications and local
wakeups with bounded work per source. It never sleeps waiting for an item's whole
operation while unrelated events need service.

## Operation flows

### Put and upsert

Empty put/upsert values are rejected under the local validation rules above.

1. Submit through the common core and obtain a result handle. Local validation or
   admission refusal returns a ready failure; accepted work progresses independently.
2. The coordinator reserves an unpublished Prepared record, then dispatch consumes
   it and publishes Assigned before sending the request with its identity.
3. NSClient validates and tracks the request internally. It publishes an early
   terminal refusal, or allocates and retains a buffer, then publishes its complete
   reference with BufferReady. The coordinator validates that reference.
4. The coordinator queues the validated grant. When the copy worker is ready,
   it tries Idle to Started on the private lease before accessing data. If the
   coordinator already won Idle to Excluded, the worker cannot start.
5. After actual access ends, the worker reports its outcome locally. The coordinator
   publishes that outcome and CopyDone in shared memory and notifies NSClient.
6. The coordinator observes the shared terminal result, saves it privately and
   retires the record after all old record accesses end. Once application access
   has ended, the handle exposes the terminal result. A synchronous wrapper waits
   on this same handle.

```mermaid
sequenceDiagram
    participant App as Application
    participant Conn as Connector coordinator
    participant Copy as Copy worker
    participant Client as NSClient
    participant Record as Shared operation record
    App->>Conn: Local submit put
    Conn-->>App: Result handle
    Conn->>Record: Release Assigned before dispatch
    Conn->>Client: Socket request with operation and record identity
    Note over Client: Validate request, allocate and retain the buffer
    Client->>Record: Shared memory buffer reference and BufferReady
    Client-->>Conn: Eventfd wakeup
    Conn->>Record: Acquire readiness and validate the reference
    Conn->>Copy: Local queue validated work and retained context
    Note over Copy: Win Idle to Started in the private gate
    Note over Copy: Copy value into the granted data buffer
    Copy-->>Conn: Actual copy result after access ends
    Conn->>Record: Shared memory copy result and CopyDone
    Conn-->>Client: Eventfd wakeup
    Client->>Record: Acquire the copy report
    Note over Client: Complete the required store operation
    Client->>Record: Shared memory terminal result and Completed
    Client-->>Conn: Eventfd wakeup
    Conn->>Record: Acquire the terminal result
    Note over Conn: Save result, retire record and complete private result state
    opt Observe the result
        App->>Conn: Local wait or await on the handle
        Conn-->>App: Terminal result
    end
```

The diagram shows an accepted put and separates socket traffic, shared-record
access, eventfd wakeups and local copy/observer coordination. The worker-ready and
start-permission arrows are local coordination between the two connector threads.
Acquiring the scoped lease adds no IPC permission exchange. The copied value resides
in a separate data-region mapping.
NSClient can publish a terminal refusal without BufferReady or a copy phase.
Saved results contain terminal status and returned metadata, not cached object
value bytes or placement decisions.

Receiving a buffer or completing the local copy does not mean a write committed.
A successful mutation requires NSClient's terminal success under the store's
commit/publication contract. NSClient owns subsequent transfers, commit and
cleanup. The connector does not repeat a mutation when its outcome is unknown.

Mutation results preserve contention, cancellation, copy failure or
non-execution, transfer failure, commit/replacement rejection and success.
The [operation-outcome contract](nsconnector-operations.md#operation-outcomes)
keeps these distinct from session failure and an unknown operation outcome;
copying successfully cannot hide a rejected replacement.

`upsert` uses one peer operation. The store authority chooses the create or
replacement branch from the authoritative key binding, including local placement.
The connector does not issue an existence query followed by `put`. Pending-writer
arbitration belongs to the store authority; connector-local per-key locks cannot
enforce it across sessions. Existing readers may finish on a retained old value.

### Get

`get` supplies the caller destination capacity. A missing key or an undersized
destination produces an early shared refusal without copying. Otherwise NSClient
publishes a ready Local or Staging source in the shared record. The connector
acquires BufferReady, validates the reference and copies exactly the value's
logical length.

The connector publishes CopyDone after ending source access. NSClient processes
that report and publishes the terminal result. The connector saves the result
privately and returns the record index after all old record accesses end; there
is no Consumed state or extra acknowledgement. A successful get handle becomes
ready with its destination filled and its required peer completion processed. NSClient
discharges the local read hold or reliably queues the required remote reference completion.
For a staged get, NSClient also releases Staging or establishes ordering that
serializes subsequent allocation after that release. Success does not wait for a
Manager acknowledgement or complete downstream reclamation. Record retirement
and data-buffer reclamation remain separate.

Unused destination bytes remain unchanged. A failed copy may have written a
prefix; failure does not promise restoration of the previous contents. Batch get
results retain per-item dispositions of untouched, possibly partial or complete.
Once the get handle is ready, no connector task may access its destination or callback.
The synchronous wrapper waits for that same readiness condition.

### Size query

`size_query` uses an item record for its shared terminal metadata result, but
does not acquire a data buffer or perform a copy. Its answer is a snapshot: a
later get validates its own capacity because another operation may replace or
clear the value between the calls.

### Clear

`clear` uses the common asynchronous submission and result handle without a copy
phase. Its MVP entry point exposes that handle immediately. Waiting observes
completion; dropping the handle does not cancel execution. A wait timeout leaves
the operation running.

The application must wait for a clear result before issuing work that depends on
that clear having completed. Independent operations can complete out of order.
NSClient owns clear's interaction with pending mutations: a cancelled publication
must not recreate a cleared key when its delayed copy outcome arrives. An already
pinned reader may finish on a retained old value. Clear completion does not imply
physical reclamation.

## Operation outcomes

Operation results preserve the following distinctions per single-key or batch
item. Exact enum names and record encoding belong in the IPC specification.

| Outcome | Meaning |
| --- | --- |
| Mutation contention | Store mutation admission was refused because another writer owns conflicting work |
| Copy failure | The required copy failed (`CallbackFailed` / `CopyFunctionMissing`, etc.); a get destination may be modified if a copy ran, or stays `Unchanged` when `CopyFunctionMissing` fails at grant time before any copy runs |
| Copy non-execution | The required copy never started and cannot start; preserve the NotStarted fact |
| Transfer failure | NSClient's required byte movement failed |
| Commit/replacement rejection | Required copy/transfer succeeded, but publishing or replacing the binding was rejected |
| Cancellation | The operation was safely aborted under the protocol; session loss alone does not prove cancellation of a dispatched request |
| Success | All operation-specific success conditions hold |
| Session failure, local | The attachment is closing; preserve observed terminal results and fail remaining operations |
| Unknown operation outcome, local | No definitive peer outcome is observable; a dispatched mutation may have committed and a get retains its known copy disposition |
| Unknown store outcome, peer | NSClient reports that it cannot tell whether a Put/Upsert mutation took effect after a successful copy |

Known peer outcomes use shared Completed records. Session failure and the
connector's own uncertainty are local results; the connector does not invent a
peer Completed record. NSClient publishes its own uncertainty about a store
mutation as the OutcomeUnknown status ([shared completion](ipc-shared-completion.md)). During
failure handling it inspects matching outstanding records once, preserves terminal
results observed there and selects failure for the rest. Later peer publications do not change
a selected application outcome. Exposing it still waits for ended application
access. An observation timeout alone remains
nonterminal and does not imply session failure or cancellation.

## Batched operations

`put_many`, `get_many`, `upsert_many`, `clear_many` and batched size query use the
same per-item lifecycle as their single-key forms. Every internal batch submission
returns a handle for its ordered per-item result vector. MVP wrappers wait on that
handle for writes, gets, upserts and size queries; batched clear exposes the handle.
The current Rust entry points are:

| Method | Arguments after `&self` | Return |
| --- | --- | --- |
| `put_many`, `upsert_many` | `keys: &[&[u8]], sources: &[&[u8]]` | `BatchResult` |
| `get_many` | `keys: &[&[u8]], destinations: &mut [&mut [u8]]` | `BatchResult` |
| `size_query_many` | `keys: &[&[u8]]` | `BatchResult` |
| `submit_size_query_many`, `clear_many` | `keys: &[&[u8]]` | `OperationHandle<BatchResult>` |

The value wrappers also have `put_many_with`, `get_many_with` and
`upsert_many_with` forms with a final `CopyMode` argument. The forms without
`_with` use AUTO. The wrappers keep all source or exclusive destination borrows
until whole-batch readiness, including errors, shutdown and unwinding.

`BatchResult` is `Result<Vec<ItemResult>, LocalFailure>`: `Err` refuses the
whole call; `Ok` contains one outcome per original input, including local item
failures. A peer result still has its own `CompletionStatus`; `Ok` does not
mean every item succeeded. GET items expose `get_disposition()` independently of
their outcome: `Unchanged`, `Copied(length)` or `MayBeModified`.
An empty call that passes entry checks completes locally as `Ok(Vec::new())`.
For a batch handle, `wait()` adds the observation layer:
`Result<BatchResult, LocalFailure>`; `wait_timeout()` adds `Option` for readiness.

The low-level `unsafe submit_many(kind, keys, buffers, mode)` returns an
`OperationHandle<BatchResult>`. `BatchKind` selects Put, Upsert, Get, SizeQuery
or Clear. Copying calls require one `BatchBuffer` per key; metadata calls require
an empty buffer vector. Each raw buffer includes its address, length, `device`
(`MemoryType`), and retained context. All ranges must remain valid through
whole-batch readiness or proven drain and must not alias a granted mapping.
Sources stay immutable and GET destinations stay exclusive and disjoint.
Dropping the observer does not cancel the call or end these promises, and a context
does not extend borrowed storage's lifetime. Prefer the safe blocking wrappers for
borrowed buffers.

### Batch limits

`Options::new` supplies these local defaults; the handshake does not negotiate
them:

| Option | Default | Bound |
| --- | ---: | --- |
| `maximum_batch_items` | 4,096 | Total items in a logical call, including invalid items |
| `microbatch_items` | 64 | Items per request message, also limited to half the negotiated record capacity (minimum one) |
| `microbatch_encoded_bytes` | 65,536 | Encoded request payload bytes per message, also capped by the IPC protocol maximum |

These three limits must be positive. A call above `maximum_batch_items` fails
wholly with `InvalidInput`; an individual item that cannot fit a message fails
locally while valid neighbors continue. Singles share the configured encoded
bound. There is no separate requested-value byte budget: GET destination capacity
is not transferred value size. Nonempty-write, valid caller-buffer,
granted-buffer and NSClient storage checks still apply.

### Slicing and results

A logical batch contains independent items. Private logical-call IDs and stable
microbatch indices are currently reserved local metadata, with no behavioral
consumers. They are not sent on the wire. Result routing uses shared call state
and original input indices. The wire frame contains existing request items,
without a new batch ID or protocol format.
Each dispatched item has its own session-scoped operation identity, completion record and result, with a buffer
grant when copying is required. Locally rejected items retain their original result
indices without dispatch or record reservation. IPC item identity is separate from
NSClient/Manager mutation and acquisition IDs.

Batching currently covers the connector API and local IPC request framing.
NSClient submits the received items individually; downstream Manager/NIXL grouping
is future work. Real NSClient/Manager/NIXL tests validate functional end-to-end
behavior and do not establish downstream batch execution.

The connector splits inputs deterministically into bounded microbatches. It sends
one batch frame per slice, reserves that slice's completion credits together and
accepts partial buffer publications. Ready items can copy while other items wait.
There is no requirement that a whole microbatch's buffers become ready together.

Terminal statuses and returned metadata are saved privately by original index
and returned in input order despite out-of-order execution. Record credits can be
reused as individual items settle; a logical batch may exceed the completion table. One item failing does
not roll back another item's success. Different keys have no atomic visibility,
ordering or snapshot guarantee; same-key store linearizability still applies.

## Validation requirements

Portable tests must cover admission, input validation, deterministic slicing,
copy selection, result ordering and observation. Separate-process Linux integration
must exercise the operation contract over actual IPC. These are acceptance
requirements, not a statement of existing test coverage. Session/resource cases
are listed in [lifecycle validation](nsconnector-lifecycle.md#validation-requirements).

Required operation scenarios include:

- Single-key and batched put/get/upsert/size-query/clear, early refusals, mixed
  per-item outcomes and unchanged destination tails.
- Duplicate keys within a slice and across microbatch boundaries: every occurrence
  fails locally, none is dispatched, and unrelated valid items still execute.
- Malformed individual objects alongside valid items: only the invalid items fail
  locally. Malformed batch structure rejects the whole call before any item dispatch.
- Zero-length put/upsert values in single-key and mixed batches: local
  invalid-value-size errors, no record reservation, IPC dispatch or copy invocation,
  valid batch items continuing, and the same failure through synchronous wrappers.
- Autonomous progress without polling/awaiting, dropping the last result handle
  before/during execution, ready local rejections without dispatch, and identical
  outcomes through the blocking wrapper and Future adapter.
- Once-only private result publication, blocking/Future notification races, and
  retained completed handles not pinning shared records or region mappings.
- Copies and callbacks running on the attachment's dedicated worker, serial copies
  within one attachment, concurrent callers and independent attachments, and IPC
  progress while copy code runs.
- Pending copy work bounded by existing record/admission limits; retained grants
  while waiting, no new post-publication Busy result, local start permission only
  when the worker is ready, and failure racing that permission with truthful NotStarted.
- Copy errors and caught callback panics allowing later copies, unexpected worker
  termination closing the attachment without retry, and a held copy stalling later
  copies/drain while the coordinator remains responsive.
- Per-attachment FIFO request dispatch, including concurrent callers and batches
  larger than the record table: no interleaving with a later call until all valid
  batch items dispatch; later dispatch can overlap earlier unfinished operations.
- A FIFO head blocked by record credits, with no bypass by smaller requests.
  Existing copies/completions, record retirement and session control keep progressing.
- Ready-copy FIFO independent of submission order: a later request with an eligible
  grant copies while an earlier request still waits for its buffer.
- Progress with full queues or exhausted credits.
- Failure selected during a held copy: no ready result or released caller borrows
  until access ends; late peer results cannot replace the frozen outcome. Check
  borrowed synchronous wrappers through errors and unwinding.
- Logical batches larger than record capacity, partial readiness and out-of-order
  completion, with final per-item results kept in input order.

Verify request dispatch order separately from copy, terminal publication and
result order. FIFO provides no bounded-wait guarantee behind a large or blocked
call and no ordering between independent attachments.
