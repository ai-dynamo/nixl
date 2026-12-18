# Benchmarks

| directory | what | docs |
|---|---|---|
| `basic/` | load benchmark through the public Python API (`bench_load.py`): local / remote / mixed bandwidth and latency; two-host run with fio and `ib_write_bw` baselines; automatic checks | [basic/README.md](basic/README.md) |
| `fanin/` | ingress fan-in: one reader loads from N owners at once (cargo example `fanin_bw`, orchestrator `run_fanin.sh`, report and plot); verifies every owner, prorated fixed-window GB/s; small default run, full N = 1..8 sweep with one-rail / all-rail NIC selection | [fanin/README.md](fanin/README.md) |
| `common/` | helpers shared by the orchestrators: `remote.sh` (ssh / staging / `docker run` / cleanup) and `discover.py` (RDMA/GID/IPv6 discovery and pairing) | [common/README.md](common/README.md) |

Component micro-benchmarks are cargo examples of the `ssd_pooling` crate
(`cargo run --release -p ssd_pooling --example <name>`): `g3_bench` (LocalG3 store/load),
`posix_read_lat`, `ucx_pingpong`, `rpc_lat`, `remote_load_bw`, `fanin_bw` (fan-in, see `fanin/`).
`g3_bench` and `posix_read_lat` write a file under `$SSD_POOLING_BENCH_DIR` (default: the
system temporary directory), which must support `O_DIRECT`.

**Telemetry.** The orchestrator `basic/run_two_host.sh` forwards `OTEL_*` and
`NIXL_SSD_POOLING_TRACE_DETAIL` to the benchmark processes when they are set in its environment;
nothing is set by default, so telemetry stays off. Use it to watch a run in the dashboard of
[tools/telemetry](../tools/telemetry/README.md) (for example
`OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector-host>:4318`, sampled traces). **Reference
performance runs and control runs must run with telemetry off**: it costs throughput, most at the
`key` trace detail ([telemetry.md](../docs/telemetry.md), "Overhead").
