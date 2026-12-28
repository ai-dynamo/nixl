# Python bindings design

## Purpose

Define the MVP Python interface to NSConnector and its backend boundary. The
bindings expose Store operations and preserve their results, memory obligations
and completion rules.

This revision records the implemented MVP choices: direct NSConnector
integration, one copy selection per logical batch, whole-batch Python buffer
retention and polled asyncio observation. Tests use the actual extension with a
separate Rust peer or real services. Store semantics remain defined by the
language-neutral contract; post-MVP API extensions are marked below.

## Scope and contract sources

The MVP includes:

- GENERAL mode and CPU DRAM.
- Single-key and batched put, get, upsert, clear and size query.
- Synchronous put, get, upsert and size query.
- Eager asynchronous clear with a Python completion handle, blocking waits and
  asyncio observation.
- AUTO copying and registered or per-call Python copy functions.
- Python-managed buffers and caller-managed raw addresses.
- A separate bindings crate, Python package, type hints and wheel packaging.
- Controlled failure tests through a separate Rust peer and real-service E2E tests.

GPU transfers, registered application-buffer transfers, streaming, EAGER reads,
Store-owned destination handles and public async put/get are extensions.
CPU data calls accept direct C-contiguous Python buffers and CPU `BufferRef`
values. Framework adapters perform serialization outside Store.

The [NIXL Store RFC][rfc] defines the language-neutral operation contract.
The [connector architecture][connector] defines the asynchronous internal core.
[Operation execution][operations] defines copying, admission and batching.
[Session lifecycles][lifecycles] defines readiness, shutdown and safe cleanup.

This design makes the following public-interface choices explicit:

- Batches are part of the bindings MVP, following the connector design.
- Scalar `size_query` returns an integer or raises `StoreError` with `.status`.
  `size_query_many` returns ordered `SizeResult(status, size)` entries.
  No output parameter is required.
- `GetResult.destination_state` and `bytes_copied` expose native copy disposition.
- GET has no placement-descriptor input. Its result's
  `corrected_placement_descriptor` and `value` are always `None` in the MVP.
  EAGER reads are post-MVP.

## Architecture and tools

[PyO3][pyo3] supplies the Rust-to-Python interface, object references and callback
conversion. [maturin][maturin] compiles and packages that interface as a Python
extension. Keeping PyO3 in a separate crate leaves ordinary Rust clients
independent of Python.

```text
Python application
  -> nixl_store package
     -> nixl_store._native (PyO3)
        -> public Rust NSConnector
           -> IPC / NSClient / Manager / NIXL
```

| Component | Responsibility |
| --- | --- |
| Python package | Public exports, type hints and the asyncio observation adapter |
| Native bindings | Argument validation, buffer guards, callback conversion and result conversion |
| NSConnector | Store admission, copy selection, logical-batch scheduling, workers and lifecycle |
| Separate Rust test peer | Controlled native IPC scenarios for tests |
| Real Manager/NSClient/NIXL | End-to-end service and transport execution |

The bindings do not implement placement, Manager RPC, IPC framing, shared
completion records or NIXL transfers. The binding obtains those behaviors
from NSConnector. It uses the connector's copy worker instead of
creating a second copy executor.

## Public Python interface

The package name is `nixl_store`. `Connector(socket, namespace)` and
`Connector.connect(socket, namespace)` attach using a Unix socket path and a
caller-selected byte namespace. The namespace is fixed for that connector.
Native options and limits are set internally; Python exposes no limits argument.
Keys are opaque `bytes`; Store does not implicitly encode strings or serialize
application objects.

The source byte length determines the write size. The destination byte length
determines the GET capacity. Integer arguments accept the Python index
protocol. Result records expose read-only getters. Batch item constructors
`PutItem(key, value, /)` and `GetItem(key, dest, /)` keep their inputs private.

```text
put(key: bytes, value: Buffer | BufferRef, /, *, copy: CopyFunction | None = None) -> PutResult
upsert(key: bytes, value: Buffer | BufferRef, /, *, copy: CopyFunction | None = None) -> PutResult
get(key: bytes, dest: Buffer | BufferRef, /, *, copy: CopyFunction | None = None) -> GetResult
size_query(key: bytes) -> int
clear(key: bytes) -> Future

put_many(items: Sequence[PutItem], *, copy: CopyFunction | None = None) -> list[PutResult]
upsert_many(items: Sequence[PutItem], *, copy: CopyFunction | None = None) -> list[PutResult]
get_many(items: Sequence[GetItem], *, copy: CopyFunction | None = None) -> list[GetResult]
size_query_many(keys: Sequence[bytes]) -> list[SizeResult]
clear_many(keys: Sequence[bytes]) -> Future

register_copy_fn(
    src_device: MemoryType,
    dst_device: MemoryType,
    fn: CopyFunction | None,
) -> None
close() -> None
```

| Request item | Inputs |
| --- | --- |
| `PutItem` | `key: bytes`, `value: Buffer \| BufferRef` |
| `GetItem` | `key: bytes`, `dest: Buffer \| BufferRef` |

Put is create-only. Upsert lets the Store select creation or replacement.
Successful writes return after publication. Empty write values produce a
local operation failure before copy or backend dispatch.

Write sources may be read-only or writable. GET destinations must be writable.
Direct buffer arguments must export C-contiguous bytes for CPython's
`PyBUF_SIMPLE` source or `PyBUF_WRITABLE` destination request. If an exporter
requires fuller layout information, a C-contiguous `memoryview(value)` can
supply the required view over the same storage.

A buffer's entire byte extent supplies the operation length. Use a contiguous
slice to limit the range. A batch can mix buffer types and selects one copy
function before native slicing. It returns results in input order.

Get fills the supplied destination and leaves its unused tail unchanged.
`GetResult.value` is `None` for this variant. A failed copy can modify a prefix;
failure does not restore old bytes. Size query is a snapshot and is not atomic
with a later get. A successful CLEAR (`Status.COMPLETED`) establishes
invisibility to new readers; physical reclamation can finish later. A ready
Future can also contain a failure. Inspect every `clear_many` status.

### Results and statuses

| Result | Fields and meaning |
| --- | --- |
| `PutResult` | `status`, `placement_descriptor`; descriptor is absent on failure |
| `GetResult` | `status`, `value`, `corrected_placement_descriptor`, `destination_state`, `bytes_copied` |
| `SizeResult` | `status`, `size`; size is an integer on success and `None` on failure |
| Clear result | One `Status`, or an ordered list of statuses for a batch |

`GetResult` preserves the RFC fields. Its additional `destination_state` property
exposes the connector's required copy disposition: `UNTOUCHED`,
`MAY_BE_PARTIAL` or `COMPLETE`. This is an additive diagnostic field. A failed
operation can have a complete destination copy but lack confirmed Store success.
The binding must not infer success from that copy alone. `bytes_copied` is an
integer when native disposition reports a count and `None` otherwise.

Results are immutable snapshots. They retain neither active buffer exports nor
session mappings. Repeated observation yields the same statuses and metadata;
mutable list containers are independent snapshots. Placement descriptors remain
opaque Store metadata, not addresses that an application can dereference.

The binding maps Rust success payloads and errors to these result fields.
There is no `placement_descriptor` argument on `get` or `GetItem`.
`GetResult.corrected_placement_descriptor` is always `None` in the MVP.
The enum member is `STALE_PLACEMENT_FALLBACK`; exposing that native status does
not enable EAGER execution in Python.

The [shared API types](../crates/types/src/api.rs) are the source for Python status
meanings. The binding requires an exhaustive mapping from domain outcomes to
Python statuses. Required outcomes include invalid item/value size, Busy,
mutation contention, copy failure, copy non-execution, commit rejection,
cancellation, closed/failed session and unknown operation outcome.

The binding must preserve those distinctions. In particular, an unknown mutation
outcome is not a confirmed transfer failure or cancellation. The adapter must not
invent a peer completion or replay an uncertain mutation. Numeric Python enum
values are not IPC discriminants; exact wire encodings remain IPC-owned.

### Python exceptions and operation failures

| Condition | Python behavior |
| --- | --- |
| Wrong argument or request-item type | `TypeError` before dispatch |
| Binding detects an unsupported buffer layout or a read-only GET destination | `BufferError` before submission |
| Direct data buffer request fails with an exporter `ValueError` | `BufferError` with the exporter exception as its cause |
| Fetching or converting a data batch item raises `BufferError` | `BufferError` with the zero-based item index, chained from the original error |
| Other buffer exporter exceptions | The exporter exception propagates |
| Invalid raw address range or overlapping nonempty batch destinations | `ValueError` before submission |
| A supplied callback is non-callable or detectably asynchronous | `TypeError` before submission |
| Scalar PUT/UPSERT/GET/clear operation fails | Native status in the method's result shape |
| Scalar size query fails | `StoreError` with the native `.status` |
| Whole logical batch is refused, including an excessive item count | `StoreError`; for `clear_many` it is raised when observing the Future |
| An item in an accepted batch fails | Its status remains at the corresponding input position |
| Valid destination is too small for the stored object | `Status.BUFFER_TOO_SMALL` with no destination copy |
| `Future.wait()` reaches its deadline while pending | `Status.NOT_READY`; operation remains active |
| Invalid wait timeout | Conversion errors propagate; negative, non-finite or unrepresentable durations/deadlines raise `ValueError` |
| Python signal handler raises during a main-thread clear wait | Propagate its exception; only that observation ends |
| Awaiting task is cancelled | `asyncio.CancelledError` for that observer; clear remains active |
| Connection construction fails | `OSError` |
| Same-attachment callback reentry | Method-specific result/status or exception; see the callback section |

Constructor and argument errors have no operation result to return. The binding
converts the complete input sequence before native batch admission. A malformed
container rejects the Python call. It does not pre-check a whole-call item limit
before materializing that sequence.

The binding validates Python types and checks existing `BufferRef` arguments
when constructing request records. Batch conversion acquires direct exports,
checks buffer ranges and verifies that GET destinations are disjoint. NSConnector
owns Store admission, whole-call bounds, duplicate handling and semantic item
validation. Empty values and other native item failures retain their statuses.

Local range checks cannot determine a stored object's length without a lookup.
A destination that passes those checks can still yield `BUFFER_TOO_SMALL`.
Raw addresses have no verified allocation extent; the caller owns that promise.

Data batches take request records; metadata batches take byte keys. They do not
take parallel arrays. A future parallel-array convenience API must reject unequal
lengths before dispatch.

## Buffer ownership and direct access

`BufferRef` names CPU-addressable bytes. It has two constructors:

```text
BufferRef.from_buffer(obj) -> BufferRef
BufferRef.from_address(ptr: int, nbytes: int, device: MemoryType = MemoryType.CPU_DRAM) -> BufferRef
```

Each reference exposes read-only `ptr`, `nbytes` and `device` properties.
Export-backed references also record writability for validation. Callback
references expose these properties during their invocation.

### Python-managed buffers

`from_buffer` obtains a [Python buffer export][pybuffer] and derives its address
and byte capacity. It accepts C-contiguous buffers with no indirect elements.
GET requires write access and uses the exported byte length as its capacity.
Store treats the contiguous extent as bytes. Unsupported layouts fail without
an implicit copy.

The BufferRef keeps the export and owning object alive. An admitted operation
retains its own guard independently of the caller's references. Dropping the
caller reference cannot invalidate active native access. A BufferRef that remains
alive after the operation can continue to hold its export and prevent resizing.

Data calls retain their `BufferRef` or immutable `bytes` sources through native
completion. They acquire an operation-scoped export for other Python buffers.
`PutItem` and `GetItem` retain their input objects and defer direct buffer export
until batch submission. Writes use the exported memory when the connector
copies the payload into a Store slot or staging allocation.

Retention establishes lifetime, not exclusive access. The application must not
change source bytes, resize/reallocate storage or read/write a destination in
conflict with the operation. This rule also covers aliases and overlapping
destinations across batch items or concurrent calls. The GIL is not a lock on
application memory, and other native code can access memory independently.

### Caller-managed raw addresses

`from_address` does not take ownership, free the allocation or require an owner
object. The caller keeps the memory valid, correctly sized and available until
the operation ends all access. A raw address has no verified allocation extent.

Construction checks integer representation, rejects a null address and checks
the address-plus-length bounds. The caller remains responsible for ensuring the
allocation covers `nbytes` and supports the requested access, including during
failures and shutdown.

### End of access

A selected error is not sufficient to release a guard. Native and Python copy
access must actually end first. Synchronous data methods and `close()` keep
required access guards through normal completion, failure and unwinding. A
Python signal or exception cannot make such a call return while its worker can
still access the borrowed memory; exception delivery must wait for ended access.

For a synchronous batch, the binding retains the converted request records,
Python references and their buffer exports through whole-batch native readiness.
It does not release Python roots per item while another item is pending.
An early item's exporter can remain pinned after that item's access has ended.
Caller-held objects, input containers and BufferRefs can extend the pin further.

The batch method returns after every item settles and all application access
ends. Record reuse or peer cleanup cannot shorten these memory obligations.

Clear-handle observation borrows no application payload buffer. Its blocking
wait can be interrupted without ending the clear operation. Native execution
retains its context independently of that observer.

## Copy worker, callbacks and the GIL

Each attachment uses one dedicated copy-worker thread, as specified by the
connector design. Copies within one attachment are serial. Independent
attachments can copy concurrently. NSConnector owns worker scheduling and
keeps completion/control progress independent of that worker.

The Global Interpreter Lock (GIL) permits one thread at a time to execute Python
code in conventional CPython. The calling thread detaches from Python while it
waits for native completion or shutdown. Otherwise a worker needing Python could
wait for the GIL while its caller waits for that worker. The worker attaches to
Python before invoking a Python callback or accessing Python objects.

The built-in CPU copy uses validated native byte ranges. Only the audited buffer
bridge forms these ranges. It preserves export guards and the caller's access
obligations; it must not manufacture an unrestricted Rust borrow over arbitrary
Python storage. No connector lock or Python object borrow needed by the worker
is held across a blocking wait, callback, result notification or captured-object
destruction. See [PyO3 parallelism][parallelism].

The Python copy-function contract follows the RFC:

```text
copy(dst: BufferRef, src: BufferRef, nbytes: int) -> Status
```

All single and batched data methods accept `copy=None` to select AUTO or
`copy=fn` to select a synchronous callback. AUTO selects the built-in CPU copy
or the registered function for the memory pair. Passing `None` to
`register_copy_fn` restores the built-in copy. Native selection is snapshotted
once per batch and retained across microbatches.

A non-callable callback raises `TypeError`. Detectably async callables raise
`TypeError` during registration or per-call selection.

Each call retains a snapshot of its selected functions and context before
admission. Registry replacement affects later calls. Callback references remain
valid independently of result observers. Registered functions must permit
concurrent execution from independent attachments.

Callbacks are synchronous functions compatible with worker execution. They must
finish the actual copy before returning. An async function or an awaitable return
does not establish completed copying. Only `Status.COMPLETED` confirms the copy.
The native copy-error statuses `NO_COPY_FN_REGISTERED`, `UNSUPPORTED_DEVICE` and
`UNEXPECTED_COPY_SPEC` retain their meaning. A raised exception, other status or
invalid return maps to `COPY_FAILED`. No diagnostic text or traceback is stored
in the result. A synchronous wrapper that returns an awaitable still fails at
invocation; registration-time detection cannot establish its future return type.

Store buffer references passed to callbacks are borrowed for that invocation.
They must not escape for later access. The binding does not export an owning
memoryview over Store memory. Retaining a numeric pointer does not extend the
Store's grant. Same-attachment recursive operations follow native reentry
restrictions and the called method's result shape: PUT/GET return a failure
status, clear returns a Future containing that status, and size query raises
`StoreError`. Close and pending Future observation raise `RuntimeError`.
Both `done()` and `wait()`, including `wait(0)`, reject pending same-attachment
observation. Native waits inspect a ready result first, so a ready handle can
still be observed. There is no `result()` method.

Callback execution timeout follows the connector lifecycle contract: it starts
session teardown but cannot interrupt the callback or permit memory reuse.
Affected resources remain retained until access ends. A callback that never
returns can prevent operation readiness and shutdown indefinitely. Controlled
tests hold and release callbacks; they do not use unsafe forced thread cancellation.

## Clear Futures, blocking waits and asyncio

`Future` is a binding-owned completion handle. It is not a request to
execute the operation later. `clear` and `clear_many` are ordinary Python methods
that submit immediately and return this handle. They are not lazy `async def`
entry points. Submission and progress require no running Python event loop.

| Observation | Behavior |
| --- | --- |
| `future.done()` | Return a readiness snapshot; a ready outcome can be a failure |
| `future.wait(timeout=None)` | Return the native outcome when ready; return `Status.NOT_READY` if a finite deadline expires while pending |
| `await future` | Suspend the awaiting coroutine until completion; return the same result |

There is no operation-cancellation method in the MVP. Blocking waiting, polling,
awaiting and retaining a handle do not drive native progress. Clear may complete
before the caller first observes it. Dropping all observers does not cancel
execution or release the backend's outstanding work.

NSConnector stores and publishes the native terminal result. The binding
observes that state; clear progress does not require a Python observer or loop.
A ready failure does not prove a successful deletion. Whole-call clear-batch
refusals raise `StoreError` when the result is retrieved.

### Blocking wait

The stubs describe `clear()` as `Future[Status]` and `clear_many()` as
`Future[list[Status]]`. For the operation's result type `T`, they provide:

```text
wait(timeout: None = None) -> T
wait(timeout: SupportsFloat) -> T | Status
__await__() -> Generator[Any, None, T]
```

The finite-wait union includes `Status.NOT_READY`; runtime timeout behavior is
unchanged. `Future[T]` is a static annotation and requires postponed annotations
when written in Python source because the native class is not subscriptable.

`wait()` returns `Status` for a clear or the ordered list of statuses for a
batch clear. Scalar failures remain statuses; whole-call batch refusal raises
`StoreError`. A completed handle can be
waited on repeatedly; list containers follow the independent-snapshot rule.
Waiting submits no additional clear. There is no `result()` method, and a
blocking wait requires no running Python event loop.

| Timeout | Behavior |
| --- | --- |
| `None` | Wait without a deadline |
| `0` | Return an available result; otherwise return `Status.NOT_READY` |
| Positive number | Wait until readiness or the deadline; return `Status.NOT_READY` if still pending |

Timeouts are seconds converted to a native float, including Python `int`,
`float` and objects implementing `__float__`. Check the originating process before
conversion. Validate the timeout before the native wait even for a ready handle.
Conversion errors propagate; negative, non-finite or unrepresentable durations
or deadlines raise `ValueError`.

For a finite timeout, use one monotonic deadline per call, computed after
validation. A spurious wakeup or a signal check does not restart the timeout.
If the native wait returns a result, return it. If it returns no result and the
deadline has expired, return `Status.NOT_READY`. OS scheduling and GIL
reacquisition can delay delivery to Python beyond the deadline.

A timeout ends only that wait. Clear retains its execution context and native
result state. The timeout does not cancel work, select an operation failure,
initiate teardown or release outstanding execution resources.
The caller can call `wait()` again, inspect `done()`, or await the same handle. Other blocking waiters and asyncio observers remain independent.
Closing the connector preserves saved results and the normal readiness rules;
a wait returns the operation's settled status rather than inventing a new
failure merely because the connector closed.

The native wait uses NSConnector's private completion state and a condition
variable. Check the persistent readiness predicate under the same mutex used
for result publication. Sleeping atomically releases that mutex; recheck the
predicate after every wakeup. Publish once, release the lock and notify all
blocking waiters. This handles completion before registration, concurrent
completion and spurious wakeups without losing a notification. See
[Rust condition-variable behavior][condvar].

Release the GIL while sleeping in native code. Main-thread waits use bounded
native wait intervals, including with `timeout=None`, to reattach and call
`Python::check_signals`. These intervals service Python signals; operation
completion still wakes the waiter through notification. Use no busy-wait loop,
Python event loop or helper thread per waiter. Drop native lock guards before
reattaching, checking signals or converting results to Python. Signal handlers
can execute Python code, so no session/completion lock or conflicting Python
object borrow may remain held. See [PyO3 detach and signal checking][pyo3-signals].

With Python's default SIGINT handler, Ctrl+C raises `KeyboardInterrupt` during
a main-thread wait, including an indefinite wait. This ends only that observer's
wait; clear and its other observers remain active. Propagate exceptions raised
by custom signal handlers as well. If a handler returns normally, continue
observing with the original deadline. Once Python delivers a signal exception,
propagate it even if completion races with that check; the saved operation
result remains available for later observation.

Python handles signals on the main thread of the main interpreter. A blocking
wait on another thread therefore ends through completion or its timeout; it
does not promise Ctrl+C interruption of that thread. Signal responsiveness also
depends on Python being able to acquire the GIL. See [Python signal rules][signals].

### Asyncio observation

Each await creates an independent Python observer. It checks `future.done()`,
sleeps with `asyncio.sleep(0.005)` while pending, then retrieves the outcome with
`future.wait(0)`. This adds no worker thread per awaiter or Tokio runtime.
It uses no native readiness subscription or `loop.call_soon_threadsafe`.

Cancelling an observer, including through an asyncio timeout, leaves clear and
other observers active. No native subscription needs unregistering. A later
`done()`, `wait()` or await can observe the same native result. Stopping a Python
event loop does not stop native execution. See
[Python Future behavior][asyncio-futures] for asyncio's observation/cancellation
concepts; this binding's `Future` is its own native-backed type.

## Batched calls

The binding materializes the finite len/index input sequence and retains its
Python references before native submission. Data batches take PutItem/GetItem
records; metadata batches take byte keys. Conversion validates Python arguments,
GET capacity/writeability and overlapping nonempty destinations. NSConnector
then applies whole-call admission and semantic item rules. Empty batches return
empty results; clear_many returns a ready Future containing that list.

Duplicate keys follow the connector contract: reject every occurrence across the
whole logical call, including across microbatch boundaries. Unrelated valid items
can proceed. Empty write values and other invalid semantic items fail in place.
An excessive whole-call item count is a native refusal after Python conversion,
reported as `StoreError` (on observation for `clear_many`). No successful item is rolled back
because another item fails.

A native whole-call refusal is separate from an accepted call's ordered
per-item results. Initial Busy or a closed session can refuse the logical call
without peer effects. The binding raises `StoreError` for that whole-call result;
it does not invent a list of per-item statuses.

The connector admits the logical batch once and retains its admission ticket
until the whole call settles. If completion-record credits are temporarily
unavailable, wait before dispatching the next microbatch. Credit exhaustion does
not cause a new whole-call Busy refusal. Keep the connector's FIFO rules.

Once any item is dispatched, preserve every settled item result. A later peer
refusal or session failure can leave a partially executed batch. Report later
refusals or failures only for the affected items. Other valid items can continue
while the attachment remains usable. If dispatch stops, report a local failure
with no peer effect only for items proven undispatched. Dispatched items keep
their confirmed outcome or the required uncertainty status. Never replace an
earlier success or roll it back because a later microbatch fails.

NSConnector receives the logical batch and owns bounded microbatch scheduling,
item identities and admission/credit/FIFO/per-key ordering. The binding makes one
native batch submission; it does not use N independent synchronous calls. A logical batch may exceed completion-record capacity.

Synchronous batch methods return after all items settle and application access
ends. `clear_many` exposes the same condition through its Future. Result order
is input order; execution and completion can occur out of order. There is no
cross-key atomicity, snapshot guarantee or batch-wide placement decision.

### Usage example

This complete example uses an installed wheel and real services. Start a
configured Manager and NSClient with NIXL/UCX, then set `NIXL_STORE_SOCKET` to
the NSClient socket. It shows batch records, destination buffers, SizeResult
and clear observation; [the usage guide](python-bindings.md) has build commands.

```python
import asyncio
import os

from nixl_store import Connector, GetItem, PutItem, Status


async def round_trip(socket):
    store = Connector(socket, b"example")
    try:
        keys = [b"a", b"b"]
        writes = store.put_many([
            PutItem(b"a", b"first"),
            PutItem(b"b", b"second"),
        ])
        assert all(item.status == Status.COMPLETED for item in writes)

        sizes = store.size_query_many(keys)
        assert all(item.status == Status.COMPLETED for item in sizes)
        buffers = [bytearray(item.size) for item in sizes]
        reads = store.get_many([
            GetItem(key, buf)
            for key, buf in zip(keys, buffers)
        ])
        assert all(item.status == Status.COMPLETED for item in reads)
        assert [bytes(buf) for buf in buffers] == [b"first", b"second"]

        pending = store.clear_many(keys)
        statuses = await pending
        assert all(status == Status.COMPLETED for status in statuses)
    finally:
        store.close()


asyncio.run(round_trip(os.environ["NIXL_STORE_SOCKET"]))
```

An application can retain a clear handle and check `done()` between other work,
then retrieve its outcome with `wait(0)` when ready. Ordinary Python code can instead block
for the result:

```python
pending = store.clear(key)
status = pending.wait(timeout=1.0)
```

If this wait returns `Status.NOT_READY` or is interrupted, retain `pending`
for later observation.
No observation is needed to advance clear. In an asyncio coroutine, use
`await pending` to keep the event-loop thread available. Synchronous data
methods, `wait()` and `close()` block their calling thread; releasing the GIL
does not make them asyncio methods.

## NSConnector boundary and test peer

The binding directly calls the public Rust NSConnector API. That connector owns
submission/admission, operation handles, copy selection, workers, bounded batch
scheduling and drain. The binding owns Python conversion, buffer/export guards,
GIL release, method-specific result conversion and asyncio observation.
It adds no alternate Store implementation or second copy executor.

Requests use the connector's public domain records, not Python-specific protobuf
or shared-record layouts. Raw-address use remains a narrow unsafe boundary.
Python references are kept at the calling boundary through synchronous native
readiness; native callback registration retains its selected callable.

### Test peer behavior and selection

Tests launch a separate Rust peer to exercise the actual extension/connector/IPC
path with controlled responses, malformed grants, EOF, copy failures and held
operations. The peer is selected by the test harness through an explicit binary
path. It is not an in-process Python backend or a public package factory.

Real-service tests launch Manager and NSClient and require actual NIXL/UCX.
They fail if those dependencies are unavailable. Normal Connector construction
always connects to the supplied service; it never falls back to test storage.
Use explicit barriers/acknowledgements for failure tests. Peer tests alone do not
establish real transport, placement, fencing or reclamation correctness.

## Shutdown and process lifetime

`close()` is idempotent. It closes admission and initiating dispatch, settles
queued calls and undispatched batch tails locally with no peer effect, and
finishes dispatched items. Preserve settled item results. Mark only the
undispatched items with a local shutdown outcome.

Close waits for ended application access while releasing the GIL. It keeps the
copy worker available while dispatched operations can still publish buffers or
require callbacks. Completed results stay observable after close. A closed-session
refusal submits no work and reports `Status.CLOSED` through the method's normal
status result or `StoreError`. A whole-call `clear_many` refusal is raised when
its Future is observed.

There are no public Python context-manager methods. Use explicit `close()`,
normally in a `try/finally` block. Finalization requests native drain while
avoiding a blocking wait with the GIL held. It does not force-stop a callback. Applications close connectors before
interpreter shutdown; arbitrary callback completion has no bounded finalization
guarantee. The supported interpreter-shutdown sequence closes connectors while
Python is still usable, then finalizes Python. A worker must not attach to Python
or enter a callback after interpreter finalization starts. Normal connector
close still permits callbacks needed to finish already-dispatched work.

The backend owns active execution even if Python observers disappear. Dropping
the final connector handle requests drain; dropping only a result handle does
not. Session failure preserves definitive observed results and reports unresolved
dispatched work with its known uncertainty. Memory release still waits for ended
access. Failed operations are not automatically retried through a new attachment.

Python argument conversion and validation can run first and raise their own errors.
For valid arguments, the Connector binding checks its creating PID before using
the native session. Future observation delegates that check to the native
operation handle before it locks any state, including for completed handles.
This applies to `done()`, `wait()` and the first step of an await. A child creates
a new connector. The immutable result snapshot previously returned by a handle
is an ordinary value and does not acquire session resources.

Automatic deallocation and native destructors also check the creating PID.
In a child, disposing of an inherited Connector or Future must not acquire
inherited session locks, join worker threads, initiate drain, invoke backend
callbacks or mutate shared session state. Release only child-local resources
that can be disposed of independently; leave resources requiring inherited
execution to process-exit cleanup. The child need not call `close()` on an
inherited handle before dropping it.

## Build and package boundary

Keep the native bindings in the workspace crate `crates/python-bindings`.
Keep the Python package under `python/nixl_store` in a mixed Rust/Python project.
The native module is `nixl_store._native`.
The package exports typed API records, enums and Connector; a small Python helper
implements asyncio observation. Include type declarations and `py.typed`.

The bindings depend directly on NSConnector. The crate's optional `python`
feature enables PyO3, and `extension-module` enables the extension build.
There is no selectable stub or production-backend feature. Native compilation
uses the workspace's normal toolchain and dependency contracts.
Importing the module creates no connector, thread or service connection and
requires no running Store services. Real operations require configured services
and the native NIXL/UCX runtime.

maturin uses a `pyproject.toml` build configuration and the bindings crate's Cargo
manifest. Development uses `maturin develop`; wheel validation uses `maturin build`
followed by installation in a clean environment. Packaging does not require
changing NIXL's existing Python API or Meson build.

Production connector integration targets Linux. MVP interpreter support is
conventional GIL-enabled CPython with platform/version-specific wheels. Supporting
free-threaded Python, subinterpreters or a stable-ABI wheel requires separate
validation of object, buffer and worker rules; this design makes no such claim.
Declare supported Python versions and the matching integration environments in
package metadata and CI.

## Validation requirements

These are acceptance requirements for the bindings implementation. Use Rust unit
tests for native behavior and pytest against the actual built extension for
Python behavior. Controlled peer tests use the separate Rust process; real
E2E tests require actual Manager/NSClient/NIXL. Pure Python mocks are not
substitutes for native callback, GIL or buffer-lifetime tests.

| Area | Required evidence |
| --- | --- |
| API and results | All single and batch methods, binary keys/values, namespace separation, result getters, request constructors, scalar size errors and batched SizeResult statuses |
| EAGER scope | No descriptor input on GET/GetItem; corrected descriptor/value remain None; native status mapping uses STALE_PLACEMENT_FALLBACK without enabling EAGER reads |
| Status mapping | Exhaustive shared/domain mapping; distinct copy-not-started, partial-copy, session-failure and unknown-outcome facts |
| Python errors | Type/shape errors before dispatch, semantic item failures in place, unsupported layouts and invalid integer/address ranges |
| Local validation | Binding range/export/overlap errors are distinct from connector semantic item statuses and whole-call StoreError; stored-object capacity failures remain BUFFER_TOO_SMALL |
| Direct buffers | The native copy uses the exported application address without an intermediate payload allocation; retained exports survive dropped caller references |
| Batch guard retention | Python records and exports survive through whole-batch readiness, including failures; caller-owned references and exports can extend the pin |
| Raw addresses | Valid caller-owned allocations, byte-capacity checks and overflow rejection; tests never dereference intentionally invalid addresses |
| Copy results | Exact logical bytes, unchanged destination tails, undersized destination without copying, and partial-copy failure disposition |
| Callbacks and GIL | Worker thread identity, serial copies per attachment, independent attachments, reentry rejection, exception conversion and progress while a callback is held |
| Registry lifetime | A call retains its selected callback after registry replacement; completed results do not retain callback tracebacks or buffer guards |
| Clear readiness | Eager submission and native completion without polling, awaiting or a running event loop; immediate and delayed completion |
| Future observation | done/wait/await, ready failures, repeated observations, multiple awaiters, cancellation isolation and polling/completion races |
| Blocking wait | Single/batch outcome equivalence with await, repeated waits, None/zero/finite/float-convertible timeouts, NOT_READY, validation even when ready and deadline behavior |
| Wait isolation and lifecycle | Concurrent blocking waiters and awaiters; one timeout/interruption leaves others and clear active; ended-access gating, close behavior, callback reentry rejection and post-fork rejection even when ready |
| Wait signals and GIL | Main-thread SIGINT during finite and indefinite waits, custom handlers that return or raise, GIL release allowing worker progress, completion racing signal delivery, and completion without a Python event loop |
| Batches | Typed request sequences, mixed statuses, duplicate rejection across microbatches, ordered results after out-of-order completion and batches larger than record capacity |
| Batch refusals | Initial whole-call refusal before dispatch, later peer/item refusal after earlier success, preserved settled results and uncertainty, and record-credit waiting without a new whole-call Busy refusal |
| Failure and shutdown | Error selected during held access, no premature method return or guard release, undispatched shutdown tails, observer/connector drop and post-fork rejection of pending and completed handles |
| Child-side destruction | A forked child drops inherited connectors and pending/completed Futures without calling their methods; the child terminates normally and the parent attachment keeps working |
| Packaging | Build/install/import a wheel in a clean environment; normal construction cannot silently select test storage |

Run binding contract coverage through both the controlled peer and real services. Separate-process Linux IPC tests and two-node NIXL tests validate
integration. Neither peer-only tests nor Python API tests alone establish
production transport, placement, fencing or reclamation correctness.

## Integration requirements

1. Keep the thin binding aligned with NSConnector's current public records,
   method-specific outcomes and native status mapping.
2. Preserve native worker, admission, batch and buffer-lifetime contracts.
3. Exercise the actual installed extension through controlled peer cases and
   real services. Validate distributed behavior separately on actual nodes.
4. Maintain stub/runtime parity and clean-wheel packaging. Type stubs and
   `py.typed` are packaging requirements implemented by the distribution unit.

Future buffer writes, EAGER reads and public Python async data methods require
their own API, lifetime and validation work. Current Rust already exposes
asynchronous submission handles; the Python data methods wait synchronously.

[rfc]: https://github.com/ai-dynamo/nixl/issues/2779
[connector]: nsconnector-readme.md
[operations]: nsconnector-operations.md
[lifecycles]: nsconnector-lifecycle.md
[pyo3]: https://pyo3.rs/
[maturin]: https://www.maturin.rs/
[pybuffer]: https://docs.python.org/3/c-api/buffer.html
[parallelism]: https://pyo3.rs/main/parallelism.html
[asyncio-futures]: https://docs.python.org/3/library/asyncio-future.html
[asyncio-threads]: https://docs.python.org/3/library/asyncio-dev.html#concurrency-and-multithreading
[condvar]: https://doc.rust-lang.org/std/sync/struct.Condvar.html
[pyo3-signals]: https://pyo3.rs/main/doc/pyo3/marker/struct.Python.html#method.check_signals
[signals]: https://docs.python.org/3/library/signal.html#signals-and-threads
