# NIXL SSD Pooling: usage, build and test

Technical guide for developers: Rust and Python examples, logging, build, test, benchmark and architecture.
The user documentation is in the [Fern guide](../../fern/docs/pages/user-guide/nixl-ssd-pooling/index.md).

NIXL SSD Pooling is a distributed, persistent, object cache built on [NIXL](https://github.com/ai-dynamo/nixl) (NVIDIA Inference Xfer Library). Each Agent stores
objects on its local SSDs and loads them back, from its own disks or from other
Agents' disks over UCX/RDMA. It is written in Rust (async, tokio) and has a Rust API
([`ssd_pooling::agent::SsdPoolingAgent`](crates/ssd_pooling/src/agent/README.md)) and a Python API
(`nixl.ssd_pooling`, a thin layer over the PyO3 extension module `nixl.ssd_pooling._native`). Disk I/O goes
through NIXL POSIX (AIO / io_uring), remote transfers through NIXL UCX, using the stock
[`nixl-sys`](https://github.com/ai-dynamo/nixl) bindings.

<img src="../../fern/docs/assets/figures/nixl-ssd-pooling/NIXL_SSD_Pooling_Architecture.png" alt="NIXL SSD Pooling components and ownership" width="600">

The figure is exported from the editable [`NIXL_SSD_Pooling_Architecture.drawio`](docs/figures/NIXL_SSD_Pooling_Architecture.drawio) with `docs/figures/drawio_to_png.sh docs/figures/NIXL_SSD_Pooling_Architecture.drawio ../../fern/docs/assets/figures/nixl-ssd-pooling/NIXL_SSD_Pooling_Architecture.png` (the PNG lives in the Fern assets).

NIXL SSD Pooling supports different metadata strategies. Either using an external database (etcd or PyTorch TCPStore), or for clients that have key and peer metadata handling in place already, with externally managed metadata. In this case, the caller supplies key locations using "hints" and installs callbacks to receive key change notifications from NIXL SSD Pooling.

Cargo workspace:

* `crates/ssd_pooling`: the library (plus `examples/` used by tests and benchmarks),
* `crates/ssd_pooling_py`: the PyO3 cdylib `_native`, built by maturin and added with `python/ssd_pooling` to the NIXL wheel (`contrib/build-wheel.sh --build-ssd-pooling`).

## Using NIXL SSD Pooling

### Minimal Rust example

Store a buffer on a local disk and load it back (`crates/ssd_pooling/examples/quickstart.rs`,
`cargo run -p ssd_pooling --example quickstart`):

```rust
use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{
    AgentConfig, BufferDescriptor, DeviceConfig, DiskConfig, ObjectDescriptor, TerminalStatus,
    TransferStatus,
};

const BLOCK: usize = 4096;

/// Wait until the batch behind `handle` is terminal and return its status.
fn wait(agent: &SsdPoolingAgent, handle: u64) -> ssd_pooling::Result<TerminalStatus> {
    while agent.poll(handle)? == TransferStatus::InProg {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let result = agent.get_results(handle)?;
    agent.release(handle)?;
    Ok(result.status)
}

fn main() -> ssd_pooling::Result<()> {
    // One agent with one disk file of 64 MiB.
    let agent = SsdPoolingAgent::new(AgentConfig {
        name: "agent0".into(),
        disks: vec![DiskConfig {
            device: DeviceConfig {
                device_id: 1,
                path: "/tmp/ssd_pooling-disk.bin".into(),
                allow_creation: true,
                capacity_bytes: 64 << 20,
                unit_bytes: BLOCK as u64,
                ..Default::default()
            },
            numa_node: None,
        }],
        ..Default::default()
    })?;

    // Caller-owned memory (page aligned), registered once before any transfer.
    let mut memory = vec![0u8; 3 * BLOCK];
    let base = (memory.as_mut_ptr() as usize).next_multiple_of(BLOCK);
    let region = BufferDescriptor {
        address: base as u64,
        length: BLOCK as u64,
        device_id: 0,
        numa_node: None,
    };
    agent.register_memory(&[region])?;

    let object = ObjectDescriptor {
        key: b"greeting".to_vec(),
        namespace: "demo".into(),
        buffer: Some(region),
        location_hints: vec![],
    };

    // Store "hello" ...
    unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 5) }.copy_from_slice(b"hello");
    let handle = agent.batch_store(std::slice::from_ref(&object), "")?;
    assert_eq!(wait(&agent, handle)?, TerminalStatus::Success);

    // ... clear the buffer and load it back.
    unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 5) }.fill(0);
    let handle = agent.batch_load(std::slice::from_ref(&object), "")?;
    assert_eq!(wait(&agent, handle)?, TerminalStatus::Success);
    let loaded = unsafe { std::slice::from_raw_parts(base as *const u8, 5) };
    assert_eq!(loaded, b"hello");

    agent.close("CLEAN")
}
```

The example in the repository carries the `// SAFETY:` comments omitted here. Batches
(`batch_store` / `batch_load` / `batch_exists` / `batch_delete`) have no fixed object-count limit and
return a handle immediately; store/load require at least one object and exists may be empty.
`poll`, `get_results` and `release` follow the handle. Peers are added with `add_peer` or
discovered through a metadata provider (etcd, TCPStore or a lookup callback); see the
[`agent` module README](crates/ssd_pooling/src/agent/README.md).

### Minimal Python example

Store a buffer on a local disk and load it back:

```python
import ctypes
import time

from nixl.ssd_pooling import Agent

agent = Agent({
    "name": "agent0",
    "disks": [{"path": "/tmp/ssd_pooling-disk.bin", "create": True,
               "capacity_bytes": 64 << 20, "unit_bytes": 4096}],
})
src = ctypes.create_string_buffer(b"hello ssd_pooling", 4096)
dst = ctypes.create_string_buffer(4096)
src_addr, dst_addr = ctypes.addressof(src), ctypes.addressof(dst)
agent.register_memory([(src_addr, 4096, 0), (dst_addr, 4096, 0)])  # once, before any I/O


def run(handle):
    while agent.poll(handle) == "IN_PROG":
        time.sleep(0.0001)
    status = agent.poll(handle)
    agent.release(handle)
    return status


run(agent.batch_store([{"key": b"my-key", "buffer": (src_addr, 4096, 0)}]))
run(agent.batch_load([{"key": b"my-key", "buffer": (dst_addr, 4096, 0)}]))
print(dst.value)  # b'hello ssd_pooling'
agent.close()
```

### Install

NIXL SSD Pooling is part of the NIXL source tree and of the NIXL Python wheel when NIXL is built
with NIXL SSD Pooling (`contrib/build-wheel.sh --build-ssd-pooling`, see [Building](#building-nixl-ssd-pooling)). It needs Python 3.10+
(the extension is built for the stable ABI, `abi3-py310`). It links, and at run time loads, the
libnixl of the same wheel, so no `LD_LIBRARY_PATH` or `NIXL_PLUGIN_DIR` is needed:

```python
from nixl.ssd_pooling import Agent
```

A NIXL built without the option raises an `ImportError` that names the option. The module is built
with the cargo feature `otel`. Telemetry is off by default; set
`OTEL_EXPORTER_OTLP_ENDPOINT` (e.g. `http://localhost:4318`) before creating the first Agent
to export traces and metrics, see [Telemetry](docs/telemetry.md).

## Logging

**Rust.** The `ssd_pooling` crate reports warnings and errors as `tracing` events and installs no
subscriber. To see them, install one in your binary (e.g. `tracing-subscriber`), or enable the
`log` feature of `tracing` and use any `log` implementation (events become `log` records while
no tracing subscriber is set).

**Python.** Logging is **off by default**: silent and free (one atomic check per event, no GIL).
Opt in with `log_level` in the `AgentConfig`. The extension installs a `log` logger that routes
the events either to Python's `logging` or to stderr. They are logged on `ssd_pooling.<module>` loggers (e.g. `ssd_pooling.peer.control`),
so `logging.getLogger("ssd_pooling")` configures all of them:

```python
import logging
import nixl.ssd_pooling
logging.basicConfig()                                  # the app configures logging (standard)
agent = nixl.ssd_pooling.Agent({"name": "a", "log_level": "warn"})   # opt in
logging.getLogger("ssd_pooling").setLevel(logging.DEBUG)    # more detail (needs log_level, below)
nixl.ssd_pooling.reset_log_levels()                          # after changing a ssd_pooling.* logger level
```

Two `AgentConfig` keys choose the route:

- `log_target`: `"python"` (default) or `"stderr"` (one line per record,
  `[ssd_pooling WARN ssd_pooling::peer::control] message`, no Python involved).
- `log_level`: `"off"` (default), `"error"`, `"warn"`, `"info"`, `"debug"` or `"trace"`. The Rust code
  drops more verbose records after one atomic check, before any formatting, lookup or GIL. With
  `"python"` it is an upper bound: the level of the Python logger filters further.

In `"python"` mode the app has to configure logging (`logging.basicConfig()`, handlers on the
root or the `"ssd_pooling"` logger), as with any Python library. The package adds a `NullHandler` to
the `"ssd_pooling"` logger, so an app that opted in but never configured logging prints nothing
(no `lastResort` stderr output). `log_target="stderr"` needs a level other than `"off"`.

Exceptions raised by Python callbacks (`key_lookup_method` callables, the key-change
callback) are not log records: their traceback is always printed to stderr, like Python's
`sys.unraisablehook`, whatever `log_level` and `log_target` say.

Python levels are cached on the Rust side (a record a Python logger would drop does not take
the GIL); call `nixl.ssd_pooling.reset_log_levels()` after changing the level of a `ssd_pooling.*` logger
or the filters of its handlers at runtime. A record that passes takes the GIL on the Agent's
thread; every blocking binding call releases the GIL, so this cannot deadlock a caller.

The logger is process-global (records do not say which Agent they belong to). While several
Agents are alive the level is the most verbose of theirs (`"off"` is the least verbose) and the
target is `"python"` if any Agent that is not `"off"` chose it, else `"stderr"`. Before the first
Agent and after the last one is closed the level is `"off"`. Another extension that installed a global `log` logger first wins; then nothing is routed.

## Building NIXL SSD Pooling

### Requirements

* the requirements of NIXL itself (UCX; the POSIX and UCX plugins are the ones used),
* Rust >= 1.88 (`rust-version`); `rust-toolchain.toml` pins the toolchain that rustup installs for you,
* **libclang** for bindgen: `apt-get install libclang-dev` (Debian/Ubuntu),
* network access to crates.io on the first build.

### Build, wheel and install

Meson builds NIXL only and knows nothing of Rust. `contrib/build-wheel.sh --build-ssd-pooling` makes the wheel in three steps, the first and last of NIXL's own wheel build (`uv build` in `build/`, `auditwheel repair`, UCX modules):

1. `uv build --wheel` (meson-python) builds the NIXL backend wheel `nixl_<cuda variant>-*.whl` (for example
   `nixl_cu13`) and, in the same meson build tree, the `nixl-*.whl` meta wheel;
2. the build tree is installed (`meson install` into `build/nixl-prefix`) and
   `maturin build` builds the package `ssd_pooling` (PyO3 module `ssd_pooling._native`,
   `crates/ssd_pooling_py`) against that install through `NIXL_PREFIX`, as NIXL Store links an installed
   NIXL. The build is described by `pyproject.toml` (maturin 1.9.6 as the build backend, manifest, features,
   `--locked`, release profile; `maturin build` and `maturin develop` work in this directory when
   `NIXL_PREFIX` names a NIXL install); `tools/add_ssd_pooling.py` runs it with the runpath;
3. `tools/add_ssd_pooling.py OUT_DIR` (env `NIXL_PREFIX`, `CARGO_TARGET_DIR`) adds the package as `nixl_<cuda variant>/ssd_pooling` (`_native.abi3.so` plus the
   Python sources of `python/ssd_pooling`) to the backend wheel with `python -m wheel unpack` / `pack` (same
   file name, `RECORD` regenerated).

```sh
# from the repository root; needs uv, cargo, libclang (the venv of the script gets meson-python, maturin)
meson setup build -Ducx_path=<UCX install>                  # NIXL's meson options, as for any NIXL build
contrib/build-wheel.sh --build-ssd-pooling --output-dir dist --nixl-plugins-dir build/nixl-prefix/lib/<arch>-linux-gnu/plugins \
    --ucx-plugins-dir <UCX install>/lib/ucx                    # needs cargo, libclang, maturin; see --help
cp build/src/bindings/python/nixl-meta/nixl-*.whl dist/        # the meta wheel
```

`nixl.ssd_pooling` (in the `nixl` meta package) re-exports the package. The `nixl-sys` crate comes
from this checkout (`src/bindings/rust`). The build points it at the libnixl, libnixl_build and
libnixl_common of the meson build tree of step 1 (the install of step 2: the files that go into the wheel), so
the module links the library it ships with. Its runpath `$ORIGIN/../../.nixl_<cuda variant>.mesonpy.libs`
is the library directory of the wheel. Rust's `nixl-sys` loads `libnixl_capi.so` at runtime: use a
complete NIXL install (`build/nixl-prefix` is the install of the meson build tree of step 1).

A runpath does not decide which `libnixl.so` a process loads (`LD_LIBRARY_PATH`, or a libnixl.so
that is already loaded, win), so the build records the GNU build id of the library it linked
(`tools/add_ssd_pooling.py`, `_native.nixl_build_id()`) and `import nixl.ssd_pooling` compares it with
the `libnixl.so` mapped into the process (`python/ssd_pooling/_nixl_check.py`). A different build
raises `ImportError` naming both; `NIXL_SSD_POOLING_ALLOW_NIXL_MISMATCH=1` turns it into a warning.
The crates form their own cargo workspace (`Cargo.lock` here), excluded from the root workspace.

### OpenTelemetry (cargo feature `otel`)

`--features ssd_pooling/otel` (workspace root) or `--features otel` (`-p ssd_pooling` / `-p ssd_pooling_py`):
traces and metrics over OTLP/HTTP with the spans, attributes, instruments and environment
variables of [docs/telemetry.md](docs/telemetry.md) (`OTEL_EXPORTER_OTLP_ENDPOINT`,
`OTEL_SERVICE_NAME`, `OTEL_TRACES_SAMPLER`, `NIXL_SSD_POOLING_TRACE_DETAIL`, ...). It adds the crates
`opentelemetry`, `opentelemetry_sdk` and `opentelemetry-otlp` (HTTP/protobuf over a blocking
`reqwest` client, no TLS: use `http://` endpoints); the batch span processor and the metric
reader run on their own threads, and the SDK is created and shut down on a scratch thread, so
the Agent's `current_thread` runtime is never involved. Without the feature, or without an
endpoint, every instrumentation site is a no-op: one relaxed atomic load, no clock read, no
allocation (`telemetry/mod.rs`). The `traceparent` argument of `batch_store` / `batch_load` /
`batch_exists` parents the batch's root span; peer requests carry the context of their `rpc`
span and the requester's per-object `key.*` span ids on the wire, so an owner's spans join the
requester's trace.

## Testing

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=1 --skip slow_   # fast phase; Agents with disks: one test at a time
cargo test --workspace --tests -- --test-threads=1 slow_  # slow phase (docs/testing.md)
cargo clippy --workspace --all-targets --features ssd_pooling/otel -- -D warnings
cargo test --workspace --features ssd_pooling/otel-testing -- --test-threads=1   # + tests/telemetry*.rs
```

`cargo test` needs `/dev/shm`, and `etcd` on `PATH` (or `NIXL_SSD_POOLING_ETCD_BINARY`) for the etcd
tests.

### Without libnixl (stub API)

Like NIXL Store, the crates build, lint and document without a NIXL install: when `NIXL_PREFIX`
(default `/opt/nvidia/nvda_nixl`) has no libnixl, or its headers do not compile, the `nixl-sys`
build script falls back to its stub API (NIXL functions resolved at run time through `dlopen`;
`NIXL_NO_STUBS_FALLBACK=1` turns the fallback into an error, as the jobs that need a real NIXL
set it). With no `NIXL_PREFIX`/`LD_LIBRARY_PATH` of a NIXL set:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --no-run      # compiles the tests; running them needs a real NIXL
```

The Python suites in `tests/` run against the installed `nixl.ssd_pooling`, one test id per process (several
Agents with disks in one process crash NIXL's POSIX backend):

```sh
tools/run_py_each.sh test_api test_store_load.StoreLoadTest test_store_load.RemoteStoreTest \
    test_store_load.ExecutionThreadsStoreLoadTest test_store_load.UringStoreLoadTest \
    test_key_change.KeyChangeTest.test_replay_reports_many_keys test_etcd.EtcdDiscoveryTest \
    test_remote_keys.RemoteKeysTest test_peers.PeerPoolTest test_metadata_restart.EtcdRestartTest
python tests/with_tcpstore.py tools/run_py_tests.sh test_tcpstore.TcpStoreTest  # needs torch
tools/run_e2e.sh                               # tests/test_e2e_etcd.py, test_e2e_placement.py
```

`tools/run_py_tests.sh` builds the `peer_process` example with cargo (`SKIP_BUILD=1` reuses the last
build) and
runs `tests/python_build_runner.py`. The peer processes of the Python tests are that example
(`NIXL_SSD_POOLING_PEER_PROCESS`); run them with the `LD_LIBRARY_PATH` of the NIXL it was built
against. `tools/run_otel_check.sh` runs the OTLP export check, `tools/chaos_local.sh` the chaos test
on the installed wheels ([docs/chaos_test.md](docs/chaos_test.md)).

### Checks

Run the checks on NIXL built from the checkout. The test inventory and how to run each layer:
[docs/testing.md](docs/testing.md); the build and test environment (UCX, loop devices, known
pitfalls): [docs/environment.md](docs/environment.md). The wheel build is `contrib/build-wheel.sh --build-ssd-pooling` +
`tools/smoke_wheel.sh`; the cargo tests link the NIXL that
`tools/build_nixl.sh` installs (`nixl-install/`, `NIXL_PREFIX`). Type check and format:
`python -m mypy --config-file mypy.ini`, `python -m black --check python tests benchmark/basic benchmark/common`
(pins in `.pre-commit-config.yaml`, which runs the same plus `cargo fmt`/`clippy` and `tools/check_format.sh`).

## Benchmark

`benchmark/basic/bench_load.py` measures local, remote and mixed loads through the public Python
API, with `nixl.ssd_pooling` installed:

```sh
python benchmark/basic/bench_load.py ...      # see benchmark/basic/README.md
```

The `crates/ssd_pooling/examples/` binaries are component micro-benchmarks
(`cargo run --release --example ...`): `g3_bench` (LocalG3 store/load), `posix_read_lat`,
`ucx_pingpong`, `rpc_lat`, `remote_load_bw`. `serve` is a standalone peer Agent that only serves
its disks.

## Architecture

### Module map

| Module (`crates/ssd_pooling/src/`) | Contents |
|---|---|
| `error/`, `types/` | errors (leaf module), public types (incl. `key_text`, `types/key.rs`: `QueryStatus`, `PresenceResult`) |
| `directory/` | `PeerDirectory` trait and error, `RemoteKeyLookup` trait, shared by `etcd/`, `tcpstore/` and `agent/` |
| `nixl_rt/` | tokio <-> NIXL bridge: agent thread, reactor, NIXL agents, timerfd, busy counter |
| `g3/` | on-disk format (`docs/g3_disk_format.md`), extent allocator, device index, `LocalG3`, execute lanes (`execute_threads`) |
| `staging/` | staging buffer pool |
| `peer/` | wire format, control channel (greetings, ping), connection pool, RPC client, dispatcher, `protocol/` (load/store request, reply and outcome value types, `PeerStatus`, `Delivery`) |
| `transport/` | UCX transfers (`RemoteTransfer`; single context or grouped contexts: `registry.rs`, `imports.rs`, `routing.rs`, `envelope.rs`); depends on `nixl_rt`/`types` only |
| `telemetry/` | OpenTelemetry facade: spans, metrics, session, in-memory test sink (cargo feature `otel`; test sink: `otel-testing`) |
| `placement/` | pure helpers without I/O: key conversions (`keys.rs`), `key_span.rs`, location hints, node selector, owner windows, store placement (`store_placement.rs`), store reclaimer |
| `task/` | task factory (local and remote half), load/store/exists tasks, `local_storer.rs`; `task/requester/` is the requester side of remote traffic (`loader.rs`, `storer.rs`; `api.rs` holds the traits and the item / result / `RemoteStatus` types); `task/serve/` is the owner side of remote requests (`load.rs`, `store.rs`, `api.rs` traits, `sink.rs` the `LocalStoreSink` contract, `numa.rs` staging plan) |
| `tracked_g3/` | `TrackedLocalG3` (LRU bookkeeping over `LocalG3`, `store.rs`) and the LRU disk reclaimer (`reclaimer.rs`) |
| `events/` | key-change notifier and fan-out, `key_change.rs` (`KeyChange`, `KeyChanges`, `KeyChangeObserver`) |
| `etcd/` | HTTP client (hyper), etcd client (leases, watches), disk catalog, codec |
| `tcpstore/` | TCPStore metadata provider (transport, client) |
| `agent/` | `SsdPoolingAgent` facade, operation/handle table, admission, memory regions |
| `crates/ssd_pooling_py/src/lib.rs` | PyO3 `Agent`: conversion and forwarding only |

Every module has a README.md with its API and the rules for callers.

### Runtime model

* One Agent is one OS thread (the *agent thread*) running a tokio `current_thread` runtime with
  a `LocalSet`. All Agent state lives there (`Rc`, `RefCell`, `Cell`; no locks).
* The `nixl_rt` **reactor** is the root future. Each turn it drains commands, polls all NIXL
  agents (in-flight NIXL transfers, notifications) and then either *spins* (`yield_now`) while
  work is outstanding (busy counter, pending transfers) or for a short **spin tail** after the
  last activity (default 300 us), or *parks* on a command/wake-up/periodic **timerfd** (idle
  poll, default 100 us, only while a NIXL agent polls notifications). Tasks `await` a
  `NixlAsyncAgent` transfer directly, there is no channel hop.
* A **transfer keepalive** (`NixlAsyncAgent::transfer` takes a `Keepalive`) pins the buffers,
  extents and leases a request uses until NIXL reports completion, even when the owning future
  or object is dropped (cancelled) meanwhile.
* Public API calls arrive from arbitrary threads and are sent to the agent thread as commands;
  `poll()` reads a shared result table without a round trip.
* G3 payload I/O can run on extra per-lane POSIX agent threads (`execute_threads`) with
  mirrored registrations and round-robin dispatch.

## Docs

- API Reference: Rust [`SsdPoolingAgent`](crates/ssd_pooling/src/agent/README.md) and [types](crates/ssd_pooling/src/types/README.md), Python [`Agent`](python/ssd_pooling/agent.py) and [types](python/ssd_pooling/types.py)
- [Design](docs/design.md): constraints and design choices
- [Stores](docs/store.md), [remote stores](docs/remote_store.md): local placement and storing on another Agent
- [Remote loads](docs/remote_load.md), [remote transfer](docs/remote_transfer.md): loading from other Agents' disks over UCX
- [Peer channel](docs/peerconnection.md), [peer RPC](docs/rpc.md): how Agents talk to each other through NIXL
- [Peer discovery and key lookup](docs/discovery_key_lookup.md): configuring them independently
- [Recipes](../../fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/index.md) (runnable examples in `examples/recipes/`): [blackbox](../../fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/blackbox.md) (etcd discovery and key lookup, reclaimer on; SGLang HiCache), [indexed](../../fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/indexed.md) (etcd discovery only, no reclaimer, client index and hints, `disk_capacity` and `batch_delete`), [kvcr](../../fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/kvcr.md) (no discovery or lookup, `add_peer`, key-change callback and replay, local placement; KVCR's SSD tier)
- [Remote keys](docs/remote_keys.md), [key changes](docs/key_changes.md), [ETCD client](docs/etcdclient.md), [TCPStore provider](docs/tcpstore.md): discovery and key locations
- [Local G3 contract](docs/g3_contract.md), [G3 disk format](docs/g3_disk_format.md): the local storage layer
- [Telemetry](docs/telemetry.md): OpenTelemetry traces and metrics
- [Benchmarks](benchmark/README.md), [basic load benchmark](benchmark/basic/README.md), [chaos test](docs/chaos_test.md)
- [Build and test environment](docs/environment.md), [testing](docs/testing.md)
