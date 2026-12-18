# Design

Usage, build instructions and the module map are in the [developer guide](../DEVELOPING.md); every module
under `crates/ssd_pooling/src/` has a README of its own.

## Goals

A tiered object store over NIXL: values live on local disks (NIXL POSIX) and are served to peers
over the network (NIXL UCX). The Rust crate `ssd_pooling` is the implementation; the PyO3 crate
`ssd_pooling_py` exposes it as the extension module `nixl.ssd_pooling._native`, which the pure-Python layer
(`python/ssd_pooling`) wraps.

## Fixed constraints

* The on-disk G3 format is specified in [g3_disk_format.md](g3_disk_format.md).
* Disk I/O goes only through NIXL POSIX, the network only through NIXL UCX; no direct io_uring,
  no sockets for the data path. The stock `nixl-sys` bindings are used unmodified.
* The Python API is the Rust facade `SsdPoolingAgent` seen through PyO3: the Python layer forwards
  one to one (see `AGENTS.md`, "Python / Rust API consistency").
* The wire format between peers is versioned (`PEER_PROTOCOL_VERSION`, checked by the HELLO
  exchange); Agents of different protocol versions do not talk to each other.

## Design choices

* **Single-threaded Agent.** One Agent is one OS thread running a tokio `current_thread` runtime
  with a `LocalSet`, so state needs no locks and the hot paths avoid atomics and allocation.
  Callers on other threads send commands over a channel.
* **Custom reactor instead of the tokio IO driver for NIXL.** NIXL has no file descriptor to
  wait on, it is polled (`getXferStatus`, notification lists). The reactor busy-polls while work
  is outstanding, spins for a short tail, and otherwise parks on a timerfd (spin tail, idle
  poll); a plain `spawn_blocking` or wake-up-per-completion design costs a thread hand-off per
  transfer. See [nixl_rt](../crates/ssd_pooling/src/nixl_rt/README.md).
* **Keepalives on transfers.** NIXL may still be reading or writing a buffer after the Rust
  future that started the transfer has been dropped. Every transfer carries a keepalive owning
  the extents, leases and buffers, released only when NIXL reports completion. This is what makes
  cancellation memory-safe without `unsafe` lifetimes leaking into the task code.
* **Transfer completion.** Success and error statuses both end polling. POSIX
  releases the request and keepalive immediately. The UCX peer transport retains
  failed transfers' keepalives for 30 seconds while any outstanding sub-requests
  wind down. A remote load with an undelivered reply can still leave a peer
  writing into its destination, which the peer protocol handles separately: the
  staging slot is quarantined (`staging_quarantined_slots`) and returns to the pool
  after a hold, see [remote_load](remote_load.md).
* **Cancel/timeout semantics.** A cancelled operation finishes its in-flight NIXL transfers
  before resources are released.
* **Owner deadline counts from receipt.** The owner decodes `STORE_BATCH` / `LOAD_BATCH` and
  stamps the receive instant; the owner deadline `min(request budget, own budget)` runs from
  there, not from the start of serving. The metadata import, the staging wait and the disk
  locate are bounded by it and nothing is posted once it has passed (the owner answers
  `Timeout` per object, or `NotReady` if the import itself timed out).
* **Telemetry is a facade, not a dependency of the hot paths.** `crates/ssd_pooling/src/telemetry`:
  spans take their parent context explicitly (tasks of one Agent interleave on one thread, so
  there is no "current span"), nullable spans and instruments make every site one branch while
  telemetry is off, and a `Timing` is an `Option<Instant>` that only exists if a recorder will
  use it (no clock reads while inactive). The OpenTelemetry crates sit behind the cargo feature
  `otel`; without it the facade compiles to no-ops. In-memory exporters (`telemetry::testing`, feature `otel-testing`)
  back the tests. The spans, metrics, detail levels and `OTEL_*` variables are in
  [telemetry.md](telemetry.md). Export is OTLP/HTTP without TLS (`http://` endpoints only),
  results carry no `trace` entry, and when an owner answers `NO_SPACE` the requester's
  `key.remote` spans of the oversized request end with status `no_space` and the halves get
  new ones.
* **Grouped UCX contexts live in the transport, not above it.** `RemoteTransfer` is either one
  context or a composite of up to 64 (1-64 explicit groups or one per NIC;
  `transport/mod.rs`, helpers in `transport/{routing,envelope,registry,imports}.rs`); everything above sees one
  transport with one metadata blob. The composite metadata is the envelope
  `NIXL_SSD_POOLING_UCX_GROUPS_V1:{...}`; context zero keeps the agent's canonical NIXL identity and
  carries the control notifications. Configuration (`ucx`: `grouped`, `progress_threads`,
  `pin_progress`, `groups`) uses per-NIC scheduling: without explicit groups, one context per NIC
  (1-64), named by an explicit `UCX_NET_DEVICES` list of unique RDMA `device:1` selectors, else
  every active accessible RDMA port-1 device (respecting `UCX_TLS` / `UCX_NET_DEVICES`);
  transfers go to the context with the fewest cumulative useful bytes (first on ties, no
  source-NUMA lookup, no constructor affinity); one NIC keeps single-context metadata;
  duplicates or more than 64 NICs are rejected. Explicit groups (1-64, any size; source-NUMA locality,
  affinity pinning while a context is constructed) take precedence, `grouped=false` disables
  both. The envelope has 1-64 children (node -1 for NICs; peers need matching counts, a
  single-context peer uses child zero) and there is a progress thread per context. The default
  is a single context on hosts without two accessible RDMA devices. The pure helpers have unit
  tests; `crates/ssd_pooling/tests/ucx_groups.rs` runs agents with forced contexts over whatever
  transports the host has. Only RDMA hosts exercise the real NIC fan-out.
* **Python binding.** `crates/ssd_pooling_py/src/lib.rs` only converts and forwards. Its header comment
  lists the contract details: parse order of the config, exception classes and messages, result
  shapes, argument cast failures as `RuntimeError("Unable to cast ...")`, callback failures as
  `Result`s (the Python exception is printed and the batch counts as failed). The Python metadata
  lookup callable runs inline on the agent thread: a slow callable (or one waiting for the GIL)
  stalls that Agent's loads and NIXL progress.
* **Self-contained build.** `nixl-sys` is the path dependency `src/bindings/rust` of this NIXL
  checkout, so the crates build against the NIXL they ship with: a NIXL install of the same
  checkout (`NIXL_PREFIX`, e.g. `tools/build_nixl.sh`) and libclang.

## Validation

`cargo test` (unit and integration tests, including the etcd and TCPStore clients against real
or fake servers), the repo's Python suites run against the built module (`tools/run_py_tests.sh`,
see [testing.md](testing.md)), the etcd end-to-end scripts (`tools/run_e2e.sh`), the chaos test
([chaos_test.md](chaos_test.md)) and the benchmark harness in `benchmark/`.
