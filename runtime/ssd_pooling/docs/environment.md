# Build and test environment notes

Read this before changing anything that starts a NIXL Agent in a test, or the build scripts. Known
pitfalls.

## Building and running

* NIXL is built from this checkout, never taken from a system installation: the cargo tests link
  the install of `tools/build_nixl.sh` (`nixl-install/`, `NIXL_PREFIX`), and the Python tests and
  benchmarks use the wheels of `contrib/build-wheel.sh --build-ssd-pooling`
  (`tools/smoke_wheel.sh` checks them in a clean venv without `LD_LIBRARY_PATH`). Both need UCX
  (`UCX_PATH`, default `/opt/nixl-install`; UCX 1.20) and, for the wheel, the Python tools
  `meson`, `meson-python`, `ninja`, `maturin`, `patchelf`, `pybind11` and `auditwheel`
  (see `contrib/build-wheel.sh --help`).
* The Rust toolchain is the one pinned in `rust-toolchain.toml`; `nixl-sys` needs libclang
  (bindgen).
* The test hosts **may have a GPU and RDMA NICs**; do not assume a CPU-only, single-NIC box. A
  container's external IP is generally not reachable through `lo`.
* **Loop devices.** The block-device tests (`crates/ssd_pooling/tests/block_device.rs`) create a
  loop device over a temporary file (`/dev/loop-control` + `LOOP_SET_FD`) and need
  `CAP_SYS_ADMIN`, the host's loop driver and `/dev/loop-control`. An ordinary unprivileged
  container has none of that (`ls /dev/loop-control` fails, `losetup` reports "Operation not
  permitted"), so the tests print `SKIP ...` and pass. To run them, use a privileged container or
  a host with root and set `NSP_REQUIRE_BLOCK_DEVICE=1` (a missing loop device then fails). Gotchas:
  a container's `/dev` does not show loop nodes created after it started, so the tests `mknod`
  their own node (block major 7) in their temporary directory; the loop device is set to autoclear
  and detached in `Drop`, so nothing outlives the test process; the tests never open an existing
  block device.
* `contrib/build-wheel.sh --build-ssd-pooling` builds NIXL with meson-python and the Rust extension
  `nixl_cu13/ssd_pooling/_native` (cargo feature `otel`) with maturin against that libnixl;
  `tools/add_ssd_pooling.py` packs it into the wheel, then `auditwheel repair` sets the manylinux tag
  and the UCX modules are added. The NIXL libraries must come from the build of the checkout,
  not from an installed NIXL.

## UCX / NIXL pitfalls

* TCPStore tests run their server with `NIXL_SSD_POOLING_TCPSTORE_PYTHON`, an interpreter
  with PyTorch. The Agent interpreter does not need PyTorch; without this variable the TCPStore
  tests are skipped.

* **Do not set `UCX_TLS` or `UCX_NET_DEVICES` for single-host Agent tests.** Leave them
  unset, as the Python Agent tests do (`tools/run_py_tests.sh`, `docs/remote_transfer.md`), so UCX
  also uses its in-process/shared-memory transports. Two failures we hit by forcing them:
  * `UCX_TLS=tcp,self` on a GPU host: NIXL refuses it (`Invalid UCX_TLS ... NVIDIA GPU(s)
    are present`) and the backend is unavailable. If you must set it, include `cuda_copy`.
  * `UCX_TLS=tcp,self,cuda_copy` (with or without `UCX_NET_DEVICES=lo`): the Agent's
    endpoint to itself cannot use `self` (no peer failure handler), so UCX uses TCP and
    fails with `tcp/lo - no route to <ip>:<port>` -> `UCX endpoint create failed` ->
    `NIXL UCX backend is unavailable`.
  The RDMA chaos run pins the device instead (`tools/chaos_wheels.sh` with `CHAOS_TRANSPORT=rdma`).
* Give containers running many Agents at once (the 16-process chaos test) at least
  `--shm-size=1g`. Docker's default 64 MiB shared-memory allocation can make UCX
  crash in `uct_mm_iface_t_new` while creating the later Agents; the same run
  passes with the larger allocation and unchanged transport selection.
* `ibv_reg_dm_mr ... Invalid argument` and `CUDA_IPC_ENABLE_GET_ZCOPY` warnings from UCX on
  hosts with NICs are noise; look for the first `ERROR` after them.
* **The Python test runner preloads `libnixl_common.so` (LD_PRELOAD) to work around an NIXL build bug.**
  `tools/run_py_tests.sh` sets it for the Python processes (unless `LD_PRELOAD` is already set);
  the preload is not exported to the toolchain commands.
  NIXL built with `--force-fallback-for=absl_base` (upstream `ai-dynamo/nixl` v1.5.0 and the NIXL of this checkout) exports its vendored absl symbols (`GraphCycles::*`,
  `DeadlockCheck`, `Mutex::lock`, ...) with GLOBAL visibility from several of its libraries
  (`libnixl_common.so`, `libserdes.so`, the plugins). The dynamic linker then binds each call
  to whichever copy is found first, so the deadlock detector's per-DSO static state gets mixed
  across copies: when any NIXL mutex is *contended*, `Mutex::lock` takes the slow path,
  `DeadlockCheck` (in `libnixl_common`) calls `GraphCycles::Ptr` (which binds to `libserdes`)
  with a GraphId that belongs to another copy's graph, and the process dies with SIGSEGV at a
  null-slot deref (address 0x4). `test_metadata_restart`
  (TCPStore and etcd) hits it deterministically on hosts with NICs because a restarted owner's
  G3 initialization contends a NIXL POSIX mutex. Preloading one NIXL library makes every absl
  symbol resolve to the same copy and fixes the crash. The real fix is upstream: NIXL must
  build absl with hidden visibility (`-fvisibility=hidden` / version script, or link
  `-Bsymbolic-functions`).
* Build deps (`libaio-dev`, `liburing-dev`) must be installed **before** NIXL is built, otherwise
  the POSIX plugin has no AIO queue.

## Running the Rust and Python tests

* `nixl-sys` (a path dependency, `src/bindings/rust`) binds the NIXL libraries of `NIXL_PREFIX`
  (`nixl-install/`); a successful Cargo build
  does not prove that the install is complete. Use a complete, matching NIXL installation for
  compilation and execution, with its libraries on `LD_LIBRARY_PATH` and its plugins on
  `NIXL_PLUGIN_DIR`. When mounting an installation into a container, also provide its
  system-library dependencies. A missing library shows up as a SIGSEGV at the first NIXL call.
* `UCX_TLS`/`UCX_NET_DEVICES` stay unset for the Rust and Python tests; the RDMA chaos run
  pins the device (`tools/chaos_wheels.sh`). `cargo test` runs with `--test-threads=1` and the Python suites
  one test id per process (`tools/run_py_each.sh`).
* With per-NIC scheduling a host with several RDMA devices gets one UCX context per NIC, which
  makes NIXL mutexes contended and triggers the absl `GraphCycles::Ptr` SIGSEGV described
  above (seen in `test_metadata_restart.EtcdRestartTest` on a two-NIC host).
  `tools/run_py_tests.sh` therefore preloads `libnixl_common.so` for the Python processes.
* The peer processes of the Python tests are the `peer_process` example
  (`NIXL_SSD_POOLING_PEER_PROCESS`, set by `tools/run_py_tests.sh`). TCPStore tests use
  `NIXL_SSD_POOLING_TCPSTORE_PYTHON` (an interpreter with PyTorch).

## Two-host benchmark notes

* RDMA devices, GIDs, addresses and NUMA nodes are discovered per host. `PERF_ADDR_FAMILY=auto`
  prefers RoCE v2 GIDs with a global IPv6 address and falls back to IPv4-mapped GIDs
  (some hosts only have the latter). Control traffic
  (HTTP + SSD Pooling peer connections) uses the RDMA interface address of the first pair
  (`PERF_CTRL_ADDR_A/B` override). The variables are in `benchmark/basic/README.md`.
* All objects on the hosts are named `nixl_ssd_pooling-perf-*` (`PERF_PREFIX`): containers, labels,
  `/tmp` payload dir, block/fio files. Leftovers with that prefix are removed at the start of a
  run; do not use the prefix for anything else.
* Do not flush the hosts' static ARP entries (they pin each peer address to its NIC).
* On networks where an IPv6 path black-holes packets above ~1500 bytes although
  the route advertises MTU 9000 (ICMPv6 packet-too-big does not arrive; `ping -6 -s 4000`
  fails, ssh hangs in key exchange). If you use that network for the control path or ssh,
  clamp the MTU (`ip -6 route add <peer>/128 dev <interface> mtu 1400`) or use IPv4.

## Production Rust feature checks

`cargo clippy --workspace --all-targets` and library tests enable dev dependencies,
which can enable optional features in production dependencies by feature unification.
They do not replace a production `cargo build --release -p ssd_pooling_py`.
