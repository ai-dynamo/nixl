# Testing

How the tests are organised and run.

## Organisation

| Layer | Where | Runs with |
|---|---|---|
| Rust unit tests | `#[cfg(test)] mod tests` next to the code in `crates/ssd_pooling/src` | `cargo test` |
| Delete (owners in subprocesses, ETCD) | `tests/test_delete.py`, `tests/delete_worker.py`; Rust: `task_local.rs`, `peer_rpc.rs` | `tools/run_py_each.sh test_delete.DeleteTest` |
| Recipes (`examples/recipes/*.py` as separate processes, ETCD; `fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/index.md`) | `tests/test_recipes.py` | `tools/run_py_each.sh test_recipes.RecipesTest.test_blackbox_loads_without_hints_from_another_process test_recipes.RecipesTest.test_indexed_deletes_and_reads_with_the_owner_as_hint test_recipes.RecipesTest.test_kvcr_spills_replays_and_loads_from_the_owner_with_hints` |
| Rust integration tests (several Agents, real NIXL/UCX/POSIX files, etcd, a fake TCPStore) | `crates/ssd_pooling/tests/*.rs`, helpers in `tests/{peer,remote}_common/` | `cargo test` |
| Block-device tests (a loop device the tests create over a temporary file; skipped without `/dev/loop-control` and privileges unless `NSP_REQUIRE_BLOCK_DEVICE=1`) | `crates/ssd_pooling/tests/block_device.rs`, unit tests in `g3/block_device.rs` | `NSP_REQUIRE_BLOCK_DEVICE=1 cargo test -p ssd_pooling --test block_device -- --test-threads=1` |
| Telemetry tests (spans and metrics from the SDK's in-memory exporters) | `tests/telemetry.rs`, `tests/telemetry_unit.rs` | `cargo test -p ssd_pooling --features otel-testing` |
| Python API tests on the installed wheels built from the checkout (`tools/run_py_tests.sh`, `python_build_runner.py`), one test id per process | `tests/test_*.py` | `tools/run_py_each.sh <ids>` |
| etcd end-to-end scripts (`e2e_client` example + etcd) | `tests/test_e2e_*.py` | `tools/run_e2e.sh` |
| OTLP export check | `tools/otel_check.py` | `tools/run_otel_check.sh` |
| Python API tests (discover) and `mypy --strict` / `black --check` on the installed wheels | `tests/`, `mypy.ini` | `python -m mypy --config-file mypy.ini`, `python -m black --check python tests benchmark/basic benchmark/common`, `python -m unittest discover -s tests` |
| Multi-process chaos test (8 Agent processes on one etcd, killed at random) | `tests/chaos_test.py`, `docs/chaos_test.md` | `tools/chaos_wheels.sh` |
| Benchmark tooling | `benchmark/*/tests` | `unittest` |

The tests run on NIXL built from this checkout (`contrib/build-wheel.sh --build-ssd-pooling`: the
wheels; `tools/build_nixl.sh`: `nixl-install/` for the cargo tests), see [environment.md](environment.md).

Agents with disks must not run concurrently in one process (NIXL's POSIX backend crashes), so
the cargo tests run with `--test-threads=1` and each integration test binary takes a global
lock (`serialize()`); the Python tests run one test id per process.

### Fast and slow phase

Tests that take over about 3 s, or start many Agents, are **slow tests: their name starts with
`slow_`** (`fn slow_many_objects_direct()`); nothing else may contain the text `slow_`
(the filter is a substring match). No `#[ignore]`: `ignore` is already used for tests that need
hardware (`ucx_groups`: RDMA devices) and `cargo test` should run everything by default.

```sh
cargo test --workspace -- --test-threads=1 --skip slow_            # fast phase
cargo test -p ssd_pooling --features otel-testing -- --test-threads=1 --skip slow_   # + telemetry
cargo test --workspace --tests -- --test-threads=1 slow_           # slow phase
cargo test --workspace -- --test-threads=1                         # everything (locally)
```

Run both phases before merging. When a test becomes slow, rename it
`slow_...`; nothing else to change.

## Sanitizers

There is no sanitizer run in the regular checks, on purpose:

* `-Zsanitizer=address|thread` needs a **nightly** toolchain (plus `-Zbuild-std` and the
  `rust-src` component for a usable TSan); the repository pins stable 1.95.0. A nightly run would break whenever the nightly changes.
* The memory-unsafe code is small and confined to FFI and registered memory (every `unsafe` block
  carries a `// SAFETY:` comment); the rest is safe Rust, where ASan finds nothing the borrow
  checker does not. The interesting memory (NIXL, UCX, the POSIX backend) is C/C++ that Rust's
  sanitizer runtime does not instrument; a pre-built NIXL/UCX is uninstrumented
  and has known false positives (absl symbol clash, `docs/environment.md`).
* TSan would need the whole process (NIXL and UCX too) built with the sanitizer to be reliable,
  and the Agents are single-threaded by design (state is `!Send`), which the compiler checks.

If one wants a run by hand: `RUSTFLAGS=-Zsanitizer=address cargo +nightly test -Zbuild-std
--target x86_64-unknown-linux-gnu -p ssd_pooling --lib` (unit tests only, no UCX). `cargo +nightly
miri test` is possible for the pure unit tests (`wire`, `format`, allocators), but not part of the regular checks.

## Hardware-dependent tests

Tests that need RDMA devices are `#[ignore]`d and not part of the regular runs:
`cargo test -p ssd_pooling --test ucx_groups -- --ignored` with
`NIXL_SSD_POOLING_UCX_GROUP_DEVICES` set.

## Environment variables of the tests

* `SSD_POOLING_TEST_DIR`: the directory under which the tests create their disk files: the Rust
  integration tests `g3_io`, `g3_snapshots`, `task_local` and those using `tests/remote_common`
  (a subdirectory each, removed afterwards) and the disk tests of `tests/test_api.py`. The
  directory must exist, be writable and be on a file system that supports `O_DIRECT` (not
  tmpfs). Default: the Rust tests use `target/tmp` of the build (`CARGO_TARGET_TMPDIR`),
  `test_api.py` the system temporary directory. Set it to place the files on a disk with more
  room.
* `E2E_PLACEMENT`: the placement policy (`--placement`) of the agents of
  `tests/test_e2e_placement.py` (default `RR`).
* `CHAOS_LOG_LEVEL`: the log level of the Rust agents in the chaos test workers
  (`warn`, `info`, `debug`, `trace`; default `off`); their logs go to the node's log.
* `NIXL_SSD_POOLING_UCX_GROUP_DEVICES`: see "Hardware-dependent tests".
