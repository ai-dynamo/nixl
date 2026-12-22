# NIXL Store Python bindings

Direct bindings to the public Rust NSConnector API for Linux and conventional
CPython 3.10 through 3.14, with native AUTO copies and registered Python functions
for CPU DRAM. See the [validation guide](../../docs/python-bindings.md#validation-and-scope)
for the wheel matrix and real-service coverage.

## Install from source

Run these commands from `runtime/store` with Rust/Cargo 1.95 or newer,
a C toolchain, and development headers and venv support for the selected CPython.
This example uses CPython 3.12 on x86_64.
Dependencies and Python tools stay local to the project; PyO3 is Cargo-managed.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r python/requirements-dev.txt
.venv/bin/maturin build --release --locked --compatibility linux --interpreter .venv/bin/python --out target/python-wheels
.venv/bin/python -m pip install target/python-wheels/nixl_store-0.1.0-cp312-cp312-linux_*.whl
.venv/bin/python -c "import nixl_store._native as native; print(native.__file__)"
```

The wheel contains the Python package and compiled Rust extension. It does not
install Store services. Before connecting, run a configured Manager and NSClient
with NIXL/UCX and a CPU pool; use that NSClient's Unix socket below.
An unavailable service raises an exception; construction never selects test storage.

## Connect, write and read

Keys and namespaces are bytes. PUT rejects an existing key;
UPSERT creates or replaces it. Run this example with the installed environment's
Python, replacing the socket path with your deployment's path.

```python
import nixl_store as ns

store = ns.Connector("/run/nixl-store.sock", b"python-example")
try:
    written = store.put(b"key", b"hello")
    assert written.status in (ns.Status.COMPLETED, ns.Status.PUT_REJECT)
    assert store.upsert(b"key", b"updated").status == ns.Status.COMPLETED

    destination = bytearray(16)
    result = store.get(b"key", destination)
    assert result.status == ns.Status.COMPLETED
    assert result.destination_state == ns.DestinationState.COMPLETE
    assert result.bytes_copied == 7
    assert destination[:7] == b"updated"
    assert destination[7:] == bytes(9)
finally:
    store.close()
```

`Connector.connect(socket, namespace)` remains available with the same arguments and errors.

GET writes into the caller's writable destination and uses its byte length as
capacity. PUT and UPSERT return a `status` and an optional placement descriptor.
GET reports `status`, `destination_state` and `bytes_copied`. A failed read can
leave a partial destination.



## Registered AUTO copies

`register_copy_fn(CPU_DRAM, CPU_DRAM, fn)` adapts a synchronous Python callable
to Rust's per-connector AUTO function. It applies to native PUT, UPSERT and GET.
Passing None restores the built-in CPU copy. Rust snapshots the function for
each submitted call; replacement affects later calls.

```python
import ctypes
import nixl_store as ns

def copy_cpu(dst, src, nbytes):
    ctypes.memmove(dst.ptr, src.ptr, nbytes)
    return ns.Status.COMPLETED

store = ns.Connector.connect("/run/nixl-store.sock", b"registered-example")
try:
    cpu = ns.MemoryType.CPU_DRAM
    store.register_copy_fn(cpu, cpu, copy_cpu)
    assert store.upsert(b"key", b"value").status == ns.Status.COMPLETED
    destination = bytearray(8)
    result = store.get(b"key", destination)
    assert result.status == ns.Status.COMPLETED
    assert destination == b"value\0\0\0"
finally:
    store.close()
```

The callback receives destination, source and the exact logical byte count.
Return Status.COMPLETED only after all copying ends. Exceptions, invalid returns
and unsupported failure statuses map to COPY_FAILED; the three matching native
copy-error statuses retain their meaning. No byte count or awaitable is accepted.

Detectable coroutine callbacks (async functions, methods, partials and ordinary
async callable instances) raise TypeError at registration or explicit callback
admission, before replacing the AUTO callback or submitting the operation.
Synchronous wrappers and custom descriptors can hide their return type; their
results are still checked during execution and invalid results map to COPY_FAILED.

Callbacks execute on Rust's copy worker. Callback BufferRefs expire on return;
do not retain their raw addresses, modify source bytes or schedule background
access. Calls into the same attachment follow Rust's reentry restrictions.

Close drains native work and releases the registered callable. Explicitly close
or unregister when a callable captures its connector: Python cyclic GC cannot
discover references held by the native registration.


## Explicit copy callbacks

Pass a synchronous function as `copy` to select it for a data call.

```python
result = store.get(b"key", destination, copy=copy_cpu)
```

Omit `copy` or pass `None` to use the registered AUTO function or the built-in
CPU copy. The same selection applies to PUT, UPSERT and all three batch forms.
Data operations are synchronous.

Callback errors retain native result status and destination disposition; a failed
copy may have changed destination bytes. Same-attachment operations, shutdown
and unfinished-handle waits follow Rust's reentry rejection. Independent
attachments can progress; callbacks on one attachment execute serially.

## Metadata and clear completion

`store.size_query(key)` returns the native length as an integer. Failure raises
`ns.StoreError` with the native status in `.status`, such as MISSING_KEY.
It is a separate operation, not a guarantee about a later GET.

`future = store.clear(key)` submits immediately. `future.done()` observes readiness;
`future.wait(timeout=None)` waits and returns the native status. A finite timeout
returns `ns.Status.NOT_READY` if still pending; it does not raise TimeoutError,
cancel execution or close the connection. Repeated waits observe the same work.
There is no `future.result()` method.

Inside an async function, `status = await future` observes that native clear.
Each awaiter is independent; cancelling one leaves native work and other
observers active. Observation polls readiness every 5 ms. Readiness makes the
operation's outcome available, including failures. A successful CLEAR
(Status.COMPLETED) establishes invisibility to new readers; physical reclamation
may happen later.

## Metadata batches

`size_query_many(keys)` returns ordered `SizeResult` entries with `status` and
an optional `size`. `clear_many(keys)` submits one native logical batch and
returns a Future of the ordered status list; wait, timeout and asyncio observation
follow the single clear contract. Inspect each item's status to establish which
clears succeeded. An empty batch returns an empty list.
Rust applies its duplicate-key policy and whole-call limits. Whole-call refusal
raises StoreError; accepted batches retain one native result for each input.

## Data batches

`put_many([PutItem(key, value), ...])` and `upsert_many(...)` return ordered
PutResults. `get_many([GetItem(key, dest), ...])` returns ordered GetResults.
Construct each item with positional arguments. Each item follows the buffer
rules for its single-key method. Pass `copy=None`
or one callable to the batch method. Rust selects one function for the complete
batch and owns slicing and admission. Replacing registration during a call
affects later calls only.

Read buffers follow the single GET capacity contract. GET destinations in one
batch must be disjoint. All input owners stay alive until the complete native
logical call is ready, including on exceptional return.

Select one explicit function for every copied item in a GET batch:

```python
results = store.get_many(
    [ns.GetItem(b"key", destination)],
    copy=copy_cpu,
)
```

Callback status, scoped views, ownership and worker rules are the same as for
single GET. Accepted mixed-result batches preserve input
order and each GET's destination state. Native duplicate validation covers the
whole call before slicing. This exposes native connector/IPC batching; grouped
Manager RPCs and NIXL transfers remain native backend work.

## Write sources

`put(key, value, /, *, copy=None)` and `upsert(...)` take a direct C-contiguous
Python buffer such as `bytes`, `bytearray` or `memoryview`, or a CPU `BufferRef`.
Writes accept read-only and writable buffers and use the full byte extent.
To write a prefix, pass a contiguous slice.

Direct sources must supply a contiguous byte view for CPython's `PyBUF_SIMPLE`
request. If an exporter requires a fuller layout request, pass a C-contiguous
`memoryview(value)` over the same storage to the write call or `PutItem`.

```python
assert store.put(b"prefix", memoryview(b"hello-unused")[:5]).status == ns.Status.COMPLETED
results = store.upsert_many(
    [ns.PutItem(b"key", b"hello"), ns.PutItem(b"next", bytearray(b"world"))],
    copy=copy_cpu,
)
assert all(result.status == ns.Status.COMPLETED for result in results)
```

These methods block and retain Python buffer exports through native completion,
including when a Python signal interrupts the wait. A `PutItem` holds its value.
For a direct Python buffer, the batch acquires its export at submission and
releases it after the batch completes. Keep source bytes unchanged through all
aliases while the call is active. With `BufferRef.from_address`, keep the
allocation valid and readable through return. Keep source ranges disjoint from
Store-granted memory. Callback-scoped BufferRefs are rejected as write inputs.

## Buffer ownership and errors

`get(key, dest, /, *, copy=None)` accepts a writable direct C-contiguous Python
buffer or a writable `BufferRef`. Direct destinations must support CPython's
`PyBUF_WRITABLE` request. Both forms use their byte length as capacity.

`BufferRef.from_buffer(obj)` pins a direct C-contiguous Python export. Its
`nbytes` property reports the size in bytes. Destroy the wrapper before
resizing its exporter. Callback-scoped references are valid only during the
callback's copy. Store data calls reject them.

`BufferRef.from_address(ptr, nbytes, device=MemoryType.CPU_DRAM)` describes a
caller-owned range. Keep that range valid through return, including an
exceptional return. Keep GET destinations writable and exclusively available
during the call, including through aliases and concurrent calls.

Store failures remain native statuses in operation results. Before submission,
the binding raises `TypeError` for invalid argument types, `BufferError` for
unsupported buffer layouts or read-only GET destinations, and `ValueError` for
invalid raw address ranges or overlapping GET destinations. An exporter can raise
its own exception. A direct data buffer request that fails with `ValueError`
raises `BufferError` with the exporter exception as its cause. In a data batch,
a `BufferError` raised while fetching or converting an item reports its
zero-based index and chains the original error.
Connection failures raise OSError.
Data calls retain Python owners through native readiness, including when signal
delivery is delayed. `close()` invokes native shutdown/drain.

The [Python design](../../docs/python-bindings-design.md) describes the
interface and its lifetime rules. Rust owns Store admission, limits, execution
and lifecycle decisions.

## Fork

Forking between binding calls is supported. Connectors, futures and BufferRefs
belong to the process that created them. In a forked child, an inherited one
called with valid arguments raises RuntimeError before accessing native session
state; argument conversion and validation may run first, so invalid arguments may raise their
own error. Dropping an inherited object in the child leaves the parent's state
and the exporter's buffer untouched. The child creates its own Connector and constructs fresh PutItem and
GetItem records. Submitting an inherited record raises RuntimeError before its
buffer is exported.

If Python code invoked during a binding call forks, continuing that call in the
child is unsupported. This covers copy callbacks, finalizers, argument
conversion such as `__index__` and `__float__`, sequence access, buffer export
and release hooks, and signal handlers.

## Service-free checks

These tests explicitly launch the Rust peer; production construction is unchanged.

```sh
cargo build --locked -p nixl-store-nsconnector-test-peer
NSCONNECTOR_TEST_PEER="${CARGO_TARGET_DIR:-$PWD/target}/debug/nixl-store-nsconnector-test-peer" .venv/bin/python -m pytest python/tests -q
```

The wheel includes type stubs and `py.typed`. Combined acceptance checks positive
and negative Future type-use cases with pinned mypy against the installed wheel.
Its reports retain the pre-build HEAD, dirty state and source fingerprint; checks
verify that the checkout still matches those inputs before acceptance. See the [complete guide](../../docs/python-bindings.md)
for batches, callbacks and an executable real-service example. Run
`bash scripts/test-python-bindings.sh` for combined acceptance.
