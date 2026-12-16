# NIXL Tests

This directory contains NIXL's C++ and Python test suites, plus backend unit tests under `unit/plugins/` and `unit/utils/`.

## CPU-Only Test Suites (Tier 0 `cpu-fast` & Tier 1 `cpu-service`)

CPU tests are split into two tiers so developers and CI can catch bugs quickly without a GPU or special network hardware:

- **Tier 0 (`cpu-fast`)**: Pure-CPU, self-contained tests using mocks and temporary files. No GPU, no special network cards, and no background servers.
- **Tier 1 (`cpu-service`)**: CPU tests that use local loopback networking (`127.0.0.1`) or short-lived local services (`etcd`, `redis-server`, `Azurite`, TCPStore).

### Local Runner (`scripts/run_cpu_tests.sh`)

Use `scripts/run_cpu_tests.sh` to configure, build, and run CPU tests with optional coverage:

```bash
# Default: build CPU-only (build-cpu/) and run Tier-0 C++ and Python tests
./scripts/run_cpu_tests.sh

# Select a tier: fast (default), service, or all
./scripts/run_cpu_tests.sh --tier=fast
./scripts/run_cpu_tests.sh --tier=service
./scripts/run_cpu_tests.sh --tier=all

# Run a single language suite: cpp, python, or rust
./scripts/run_cpu_tests.sh --only=cpp --tier=fast
./scripts/run_cpu_tests.sh --only=python --tier=fast
./scripts/run_cpu_tests.sh --only=rust --tier=fast

# Reuse an existing build directory or pick a custom one
./scripts/run_cpu_tests.sh --build-dir=build-cpu --skip-build

# Collect code coverage (gcovr for C++, pytest-cov for Python, cargo-llvm-cov for Rust)
./scripts/run_cpu_tests.sh --tier=fast --coverage
```

Options summary:

| Flag | Values / Default | Purpose |
| :--- | :--- | :--- |
| `--tier=...` | `fast` (default), `service`, `all` | Choose Tier 0 (`cpu-fast`), Tier 1 (`cpu-service`), or both |
| `--only=...` | `cpp`, `python`, `rust` (default: `cpp` + `python`) | Limit execution to one language |
| `--coverage` | flag | Enable `-Db_coverage=true` + `gcovr`, `pytest-cov`, and `cargo-llvm-cov` |
| `--build-dir=...` | default: `build-cpu` (`build-cpu-cov` with `--coverage`) | Set the Meson build directory |
| `--skip-build` | flag | Skip `meson setup` and `ninja` |

### Direct Meson CPU-Only Build & Suites

```bash
# Configure and compile without CUDA
meson setup build-cpu --buildtype=debug -Ddisable_cuda=true -Dbuild_tests=true -Dbuild_examples=false
ninja -C build-cpu -j "$(nproc)"

# Run Tier-0 pure-CPU tests in parallel
meson test -C build-cpu --suite cpu-fast --print-errorlogs --num-processes "$(nproc)"

# Run Tier-1 local-service CPU tests in parallel (requires etcd / redis / Azurite as applicable)
meson test -C build-cpu --suite cpu-service --print-errorlogs --num-processes "$(nproc)"
```

#### Pure-CPU Unit Suite (`test/gtest/unit/cpu_suite/`)

All 13 pure-CPU test files under `test/gtest/unit/cpu_suite/` compile into `./build-cpu/test/gtest/unit/unit` and run across the domain-grouped `unit_*` targets in `--suite cpu-fast`:

- `agent_lifecycle_sync_test.cpp` — Agent lifecycle, `nixl_thread_sync_t` modes, config edge cases, and `nixlEnumStrings`
- `descriptors_sections_test.cpp` — `nixlBasicDesc`, `nixlStrideDesc`, `nixlDescList`, and local/remote memory sections
- `device_proxy_cpu_test.cpp` — CPU host-proxy command rings and request lifecycle
- `file_serdes_config_test.cpp` — `file_utils` path-mode/`queryMem`/`scopedFd`, serdes edge cases, and env/TOML config parsing
- `md_manager_mock_test.cpp` — Mock `nixlMetadataBackend` tests for `nixlMDManager` and metadata worker
- `notifications_mock_test.cpp` — Pure-CPU `genNotif`/`getNotifs` filtering, merging, binary payloads, and capability errors
- `obj_redis_config_test.cpp` — Object-store config utilities and Redis backend config/error paths without a daemon
- `plugin_manager_abi_test.cpp` — `NIXL_PLUGIN_DIR` search order, invalid `.so` handling, static/dynamic loading, and stale ABI checks
- `posix_backend_gtest.cpp` — POSIX `FILE_SEG` path-mode, `queryMem`, error handling, and AIO/`io_uring` fallback
- `tcpstore_md_backend_test.cpp` — Async TCPStore client and metadata backend against an in-process fake TCPStore server
- `telemetry_logging_extra_test.cpp` — Telemetry `NOP`/glob/histograms, deterministic cyclic-buffer reader, and log levels
- `transfer_mock_test.cpp` — Mock transfers: `estimateXferCost`, multi-backend routing, loopback, repost/cancel state machine, and strided descriptors
- `ucx_tcp_extra_test.cpp` — UCX `tcp,self` configuration, multi-worker, cancel, and cost tests

#### Meson `cpu-fast` & `cpu-service` Targets

Targets tagged `cpu-fast` (optional plugin targets build automatically when their dependencies/options are present):

- **Core & unit**: domain-grouped `unit_*` targets (13 groups covering `./build-cpu/test/gtest/unit/unit --gtest_filter=-redis*`, including `cpu_suite/`), domain-grouped `core_*` targets (6 groups covering the pure-CPU subset of `gtest`), and `mt_test` — all reporting per-group subtest counts via TAP (`--tap`)
- **Storage & mocked plugins**: `wqs_unit`, `posix_plugin_test` (with Linux AIO; falls back to `cpu-service` if only `io_uring` is enabled), `posix_aio_backend_test`, `doca_memos_backend_unit_test` (`doca_memos`), `gds_batch_short_completion` (`cuda_gds` batch mock when built with CUDA/GDS)
- **Network mocks & loopback**: `tcpxo` stub suite (8 binaries when `-Ddisable_rxdm_dxs=true` without CUDA), `libfabric` wrapped-mock suite (`libfabric_topology_test`, `rail_active_refcount_test`, `src_addr_resolution_test`, `libfabric_dmabuf_test`, `libfabric_loopback_ctrl_test`, `libfabric_cq_error_test`), `ucx_worker_test`, `gpunetio_netif_discovery`
- **Benchmark unit tests**: `memos_key_tests` (`benchmark/nixlbench/tests/`)

Targets tagged `cpu-service`:

- `gtest` (full suite including UCX/etcd/TCPStore), `unit_redis`, `posix_uring_backend_test`, `azure_blob_gtest` (run with Azurite via `.gitlab/test_azure.sh`), and `nixlbench_tests`.

### Python Tests (`pytest`)

Pytest markers `cpu_fast` and `cpu_service` are registered in `pyproject.toml` (`-n auto` requires `pytest-xdist`):

```bash
# Tier 0: pure-CPU tests (works without torch or compiled nixl._bindings)
pytest -m cpu_fast -n auto --strict-markers -W error \
  test/python/test_logging.py \
  test/python/test_nixl_api_cpu_mock.py \
  test/python/test_cute_packaging.py \
  test/python/test_nixl_meta_dispatch.py

# Or, when full NIXL bindings and torch are installed:
pytest -m cpu_fast -n auto test/python

# Tier 1: loopback / local-service tests (test_nixl_api.py,
# test_nixl_bindings.py, test_tcpstore_metadata.py)
pytest -m cpu_service -n auto test/python
```

### Rust Bindings (`src/bindings/rust/`)

```bash
# Tier 0: pure-CPU stub-api checks (no libnixl or GPU required)
cd src/bindings/rust
cargo fmt --check
cargo clippy --features stub-api --all-targets -- -D warnings
cargo test --features stub-api

# Tier 1: full native bindings tests in parallel (requires libnixl + etcd)
cargo test --jobs "$(nproc)"
```

### 30-Run Flake Verification

Run the Tier-0 CPU suites 30 times in a row to confirm zero flaky tests (`-n auto` requires `pytest-xdist`):

```bash
# C++ (30 consecutive parallel runs)
meson test -C build-cpu --suite cpu-fast --repeat=30 --num-processes "$(nproc)" --print-errorlogs

# Python (30 consecutive parallel runs; works without torch or compiled nixl._bindings)
for i in $(seq 1 30); do
  pytest -m cpu_fast -n auto --strict-markers -W error \
    test/python/test_logging.py \
    test/python/test_nixl_api_cpu_mock.py \
    test/python/test_cute_packaging.py \
    test/python/test_nixl_meta_dispatch.py || exit 1
done

# Rust stub-api (30 consecutive runs)
for i in $(seq 1 30); do
  (cd src/bindings/rust && cargo test --features stub-api) || exit 1
done
```

## Standalone Tests & Examples

- `test/nixl/agent_example.cpp` — Single-threaded test of the `nixlAgent` API
- `test/nixl/desc_example.cpp` — Test of NIXL descriptors and `nixlDescList`
- `test/nixl/nixl_test.cpp` — Single- or multi-node test of the `nixlAgent` API
- `test/unit/plugins/ucx/ucx_backend_test.cpp` — Single-threaded test of `ucxBackendEngine`
- `test/unit/plugins/ucx/ucx_backend_multi.cpp` — Multi-threaded test of UCX connection setup/teardown
- `test/python/test_nixl_bindings.py` — Python tests for `nixlAgent`, `nixlBasicDesc`, and `nixlDescList` bindings

## Google Test Binaries (`test/gtest/`)

- `test/gtest/telemetry_test.cpp` — Telemetry initialization, data tracking, thread safety, and edge cases
- `test/gtest/query_mem.cpp` — Memory query functionality
- `test/gtest/error_handling.cpp` — Error handling and status codes
- `test/gtest/test_transfer.cpp` — Data transfer operations
- `test/gtest/plugin_manager.cpp` — Plugin loading and management
- `test/gtest/multi_threading.cpp` — Multi-threaded scenarios (`mt_test`)
- `test/gtest/metadata_exchange.cpp` — Metadata exchange functionality

To run a single Google Test filter directly:

```bash
./build-cpu/test/gtest/gtest --gtest_filter="TelemetryTest*"
./build-cpu/test/gtest/gtest --gtest_filter="QueryMemTest*"
```
