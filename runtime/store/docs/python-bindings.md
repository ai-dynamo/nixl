# Python bindings

The `nixl-store` wheel provides a direct adapter over the public Rust NSConnector.
The bindings support conventional CPython 3.10 through 3.14 on Linux.
The standalone clean-wheel peer suite was tested for `manylinux_2_28` on x86_64 and emulated aarch64.
Full real-service acceptance uses CPython 3.12 on Linux x86_64, GENERAL mode
and CPU DRAM. Rust/Cargo 1.95 or newer builds the extension. PyO3 remains an
optional Cargo dependency. The wheel includes public type stubs and `py.typed`.

The stubs distinguish `Future[Status]` from `clear()` and `Future[list[Status]]`
from `clear_many()`. Untimed waits (including `wait(None)`) and `await` return
that operation's result type. Finite waits also permit `Status.NOT_READY` while
pending. `Future[...]` is a static annotation: use postponed annotations
(`from __future__ import annotations`) when writing it; the native runtime class
does not support subscripting.

## Installation and services

From `runtime/store`, create a project-local environment and build a wheel:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r python/requirements-dev.txt
.venv/bin/maturin build --release --locked --compatibility linux --interpreter .venv/bin/python --out target/python-wheels
.venv/bin/python -m pip install target/python-wheels/nixl_store-0.1.0-cp312-cp312-linux_*.whl
```

Run a configured Manager and NSClient with NIXL/UCX and a CPU pool separately.
Set `NIXL_STORE_SOCKET` to the NSClient's Unix socket for the complete example.
Importing the package needs no NIXL/UCX runtime. An unavailable socket raises
OSError; construction always connects to the real supplied service.

## Complete example

```python
import asyncio
import ctypes
import os

import nixl_store as ns


def copy_cpu(dst: ns.BufferRef, src: ns.BufferRef, nbytes: int) -> ns.Status:
    ctypes.memmove(dst.ptr, src.ptr, nbytes)
    return ns.Status.COMPLETED


store = ns.Connector.connect(os.environ["NIXL_STORE_SOCKET"], b"python-guide")
try:
    cpu = ns.MemoryType.CPU_DRAM
    store.register_copy_fn(cpu, cpu, copy_cpu)
    assert store.upsert(b"key", b"hello").status == ns.Status.COMPLETED
    assert store.size_query(b"key") == 5
    destination = bytearray(b"????????")
    result = store.get(b"key", destination, copy=copy_cpu)
    assert result.status == ns.Status.COMPLETED
    assert result.bytes_copied == 5 and destination == b"hello???"

    writes = store.put_many([ns.PutItem(b"a", b"one"), ns.PutItem(b"b", b"four")])
    assert [value.status for value in writes] == [ns.Status.COMPLETED] * 2
    assert store.upsert_many([ns.PutItem(b"a", b"edited")])[0].status == ns.Status.COMPLETED
    targets = [bytearray(b"????????") for _ in range(2)]
    reads = store.get_many([
        ns.GetItem(key, target)
        for key, target in zip([b"b", b"a"], targets)
    ], copy=copy_cpu)
    assert [value.status for value in reads] == [ns.Status.COMPLETED] * 2
    assert targets == [b"four????", b"edited??"]
    sizes = store.size_query_many([b"b", b"missing", b"a"])
    assert [(value.status, value.size) for value in sizes] == [
        (ns.Status.COMPLETED, 4), (ns.Status.MISSING_KEY, None),
        (ns.Status.COMPLETED, 6),
    ]
    cleared = store.clear_many([b"a", b"missing", b"b"])

    async def observe():
        return await cleared

    assert asyncio.run(observe()) == [
        ns.Status.COMPLETED, ns.Status.MISSING_KEY, ns.Status.COMPLETED,
    ]
    assert store.clear(b"key").wait() == ns.Status.COMPLETED
    store.register_copy_fn(cpu, cpu, None)
finally:
    store.close()
```

## Results, observation and memory

Keys and namespaces are bytes. Pass the key and source or destination by position
to `put`, `upsert`, `get`, `PutItem` and `GetItem`. Write sources and GET
destinations accept direct C-contiguous Python buffers and CPU `BufferRef` values. Writes accept read-only
and writable buffers. GET requires a writable destination. The buffer's byte
length determines the write size or GET capacity. To write the first `n` bytes
of a byte buffer, pass a contiguous `memoryview(value)[:n]`. To use the first
`n` bytes of a writable byte buffer as the GET destination, pass
`memoryview(destination)[:n]`.

Direct sources must support CPython's `PyBUF_SIMPLE` request. Direct destinations
must support `PyBUF_WRITABLE`. If an exporter requires a fuller layout request,
a C-contiguous `memoryview(value)` can supply the required view over the same memory.

PUT rejects an existing key. UPSERT creates or replaces it. PUT and GET results
preserve native status. GET also reports `destination_state` and `bytes_copied`.
A failed read can leave a partial destination.
Single size query returns an integer or raises StoreError with its native
`.status`. It is a separate operation from a later GET.

Clear submits immediately. Future.wait returns a status for single clear or an
ordered status list for clear_many. A finite wait timeout returns Status.NOT_READY
and leaves native execution active. Independent awaiters poll readiness every
5 ms; cancelling an observer leaves other observers and native work active.
Readiness makes the operation's outcome available, including failures. A successful
CLEAR (Status.COMPLETED) establishes invisibility to new readers; physical
reclamation may happen later. For clear_many, inspect each item's status.

`BufferRef.from_buffer(obj)` pins a direct C-contiguous export. Its `nbytes`
property reports the byte length, including for typed storage. Destroy the
wrapper before resizing its exporter. `BufferRef.from_address(ptr, nbytes,
device=MemoryType.CPU_DRAM)` describes caller-owned memory. Keep the full raw
range valid through return, including exceptional return. Keep sources unchanged
and destinations writable and exclusive during the call. GET destinations in one
batch must be disjoint.

## Copy functions and native batches

A `CopyFunction` receives `(dst, src, nbytes)` and returns a `Status` after
copying ends. For put, upsert, get and their batch forms, `copy=None` selects
AUTO and `copy=fn` selects a synchronous callback for the call. AUTO uses
the registered function or the built-in CPU copy. Passing `None` to
`register_copy_fn` restores the built-in copy. Each batch uses one copy
selection. Rust snapshots the registered function for the logical batch.
Later replacement affects later calls.

Callbacks run on Rust's copy worker. Callback BufferRefs are valid only during
the callback's own copy. Store operations reject them as sources or destinations.
Do not retain their raw pointers, mutate the source or start background access. Exceptions
and unsupported returns map to native copy failures. Close drains native work;
explicitly close/unregister callbacks that capture their connector, because
Python GC cannot discover native-captured cycles. Same-attachment callback
reentry follows native rejection. Fork inside a callback/finalizer followed by
child return into native execution remains unsupported.

Batch inputs use the finite len/index protocol. Every logical batch has one
native submission, including one-item calls. Empty calls produce empty results.
The binding checks Python arguments, records, buffer exports and GET destination
overlap before submission. Its layout and writability checks raise `BufferError`.
If fetching or converting a data batch item raises `BufferError`, the binding
reports the item's zero-based index and chains the original error. NSConnector
owns Store admission, whole-call bounds, duplicate handling, credits, slicing
and execution. Its duplicate policy rejects every occurrence while unrelated
items continue.
Results retain input order. Whole-call refusal raises StoreError; accepted calls
retain an outcome per input. Python roots stay alive through whole-batch readiness.
Inherited connector, buffer and observer use after fork is rejected.

## Validation and scope

Run these commands from `runtime/store` on Linux with Python 3.12 and
Rust 1.95. Both test commands build a release wheel and install it in a fresh
virtual environment.

- `bash scripts/test-python-msrv.sh --suite=peer` builds the Rust test peer,
  sets `NSCONNECTOR_TEST_PEER`, and runs `python/tests`. It also checks the
  installed wheel's public types for the selected Python version. The peer
  exercises the connector and IPC paths without the live service stack.
- `bash scripts/test-python-msrv.sh --suite=e2e` builds Manager and NSClient,
  then runs `python/e2e`. Configure the real NIXL and UCX runtime before running
  this command. The tests fail if the required services or libraries are unavailable.

For wheel compatibility checks, run the peer suite with each interpreter in the
PyPA `manylinux_2_28` image for the target architecture. For example:

```sh
for abi in cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313 cp314-cp314; do
    NIXL_STORE_TEST_PYTHON="/opt/python/$abi/bin/python" \
        NIXL_STORE_WHEEL_COMPATIBILITY=manylinux_2_28 \
        bash scripts/test-python-msrv.sh --suite=peer || exit
done
```

The interpreter selector is specific to the peer suite. Tests that need
Python-defined buffer hooks run on CPython 3.12 and newer.

With the same real-service runtime configured, run
`bash scripts/test-python-bindings.sh` for full acceptance.
It runs both installed-wheel suites and the native tests, checks public stubs,
and executes the example above. It also checks formatting, strict Clippy, Ruff,
Rust-only feature isolation, ELF NODELETE, and library dependencies.
Pass `--skip-workspace-checks` when formatting and native workspace tests have already run. The binding crate still runs its Rust tests with Python enabled.

Each acceptance run retains a private artifact directory under
`$CARGO_TARGET_DIR/verification/python-bindings/run.*`. It contains the built wheel,
its tested identity, inspection logs and final report. The wrapper inspects and
hashes that exact tested wheel; prior wheel outputs are preserved. The conventional
`verification/python-bindings/final-wheel.json` points to the latest accepted wheel.
Standalone peer and E2E runs retain their wheel and tested identity under
`$CARGO_TARGET_DIR/verification/python-msrv-peer/run.*` and
`$CARGO_TARGET_DIR/verification/python-msrv-e2e/run.*`, respectively.
Standalone E2E writes service logs to `e2e-runtime/` inside its run directory
by default. To override that location, set `NIXL_STORE_E2E_LOG_DIR` to an absolute
path outside the checkout or inside an ignored output directory, such as
`$PWD/target/e2e-logs`.
The MSRV command without the suite option runs both suites and retains its wheel and
tested identity under `$CARGO_TARGET_DIR/verification/python-msrv/run.*`.
Compilation and dependency caches remain reusable.

The cross-host tests in `python/cross_host/` use the same installed wheel and
service binaries on two Slurm hosts. The writer completes a PUT before the reader
registers its NSClient. The reader then checks the exact bytes returned by GET.
The follow-up test checks that the reader sees the replacement from UPSERT and a
missing key after CLEAR completes. The tests skip unless `NIXL_STORE_E2E_NODES`
lists the two hostnames of the Slurm allocation.

The standard real-service acceptance covers CPU, conventional CPython 3.12 and
single-node services. The wheel matrix uses conventional interpreters and the
Rust test peer.
GPU, free-threaded interpreters and subinterpreters are outside this acceptance
scope. Rust provides connector/IPC
batching; grouped Manager RPCs/NIXL transfers remain native backend work.
Pop, EAGER/descriptor reads, streaming and allocated reads are outside the
current Python API. Python put/get/upsert methods and their batch forms are
synchronous; Rust already provides asynchronous submission handles. Public
Python async data methods are post-MVP. Canonical PRD/RFC/Store design and
batching requirements define Store behavior; the Python design describes its
binding interface.
