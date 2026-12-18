# Basic benchmark (load bandwidth and latency)

`benchmark/basic/bench_load.py` measures load bandwidth and per-batch latency through the public
Python API only. `--help` lists all options; this page is the short guide.

## Building the module

The benchmark imports `nixl.ssd_pooling`: the NIXL wheels built by `contrib/build-wheel.sh --build-ssd-pooling`, which
ship the Rust extension module `nixl_cu13/ssd_pooling/_native` (`crates/ssd_pooling_py`) together
with their own NIXL/UCX libraries. Build them from the repository root:

```
# Produces dist/nixl_cu13-*.whl and dist/nixl-*.whl:
meson setup build -Ducx_path=<UCX install>                  # NIXL's meson options, as for any NIXL build
contrib/build-wheel.sh --build-ssd-pooling --output-dir dist --nixl-plugins-dir build/nixl-prefix/lib/<arch>-linux-gnu/plugins \
    --ucx-plugins-dir <UCX install>/lib/ucx                    # needs cargo, libclang, maturin; see --help
cp build/src/bindings/python/nixl-meta/nixl-*.whl dist/        # the meta wheel
```

`bench_load.py` run by hand finds the package through the installed wheels or through `PYTHONPATH`
(both wheels unpacked into one directory). `run_two_host.sh` stages the wheels itself (see
[two-host run](#two-host-run)): `PERF_WHEEL_DIR`, default `dist/` of the repository root.

## Running

Modes (positional): `serve` (store objects, then serve peers), `local` (load own keys from
local disks), `remote` (diskless requester loading the peer's keys), `mixed` (own and
peer's keys together, `--mixed-style batch|streams`, `--remote-ratio`).

```
# host A: owner
A$ python benchmark/basic/bench_load.py serve --num-objects 256 --object-size 8MiB
# host A alternative: local-only read bandwidth
A$ python benchmark/basic/bench_load.py local --num-objects 256 --object-size 8MiB --duration 20
# host B: remote requester
B$ python benchmark/basic/bench_load.py remote --peer-url http://A:18080 --inflight 8 --duration 20 --json-out b.json
```

Hosts exchange the Agents' transfer metadata over a small HTTP control channel (`--http-port`, default
18080). The last stdout line is a JSON document; logs go to stderr.

Practical notes:

- Disks are opened with `O_DIRECT` by default; `--no-direct-io` makes runs page-cache
  dependent. The block files' cache is dropped first (`--no-fadvise` to skip,
  `--owner-fadvise` to also drop it on the owner).
- Staging knobs (`--staging-slots`, `--staging-slot-bytes`) matter on
  the *owner*; `--object-size` must fit one staging slot.
- UCX/NIXL settings are inherited from the environment or given with `--env KEY=VAL`.
- Telemetry (`OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, `NIXL_SSD_POOLING_TRACE_DETAIL`, ...;
  [telemetry.md](../../docs/telemetry.md)) is inherited the same way, and `run_two_host.sh` forwards the `OTEL_*` and
  `NIXL_SSD_POOLING_TRACE_DETAIL` variables of its environment to both hosts. It is off unless set:
  **reference performance runs must run with telemetry off.** Give the two processes distinct
  `OTEL_SERVICE_NAME`s (`bench_load.py` takes it from its own environment).
- If several RoCE ports of a host share a subnet, ARP flux can send all traffic through one
  port. Use static neighbour entries (or `arp_ignore`/`arp_announce`) per peer address.
- Benchmarks are noisy when run alongside other load; pin CPUs with `--cpu-node`/`--cpus`.

## What it measures

After a warm-up, each stream keeps `--inflight` batches of `--batch` objects outstanding for
`--duration` seconds (or `--iters` batches). Bytes of successfully loaded objects divided by the
measured window give bandwidth (GB = 1e9 bytes); each batch's submit-to-completion time gives
latency. `--verify N` compares N objects per batch byte-for-byte.

## Latency mode

For per-batch latency at low queue depth use `--iters` instead of `--duration`, one batch in
flight and a spinning poll loop:

```
# local, 64 KiB objects, batch 1, io_uring backend, 200 warm-up + 3000 measured batches
$ python benchmark/basic/bench_load.py local --num-objects 4096 --object-size 64KiB --unit-bytes 4KiB \
    --batch 1 --inflight 1 --iters 3000 --warmup-iters 200 --poll-sleep 0 --io-backend uring \
    --lat-out lat.csv --json-out lat.json
# remote: owner `serve` as above (--io-backend applies to the owner's Agent), requester:
B$ python benchmark/basic/bench_load.py remote --peer-url http://A:18080 --object-size 64KiB \
    --batch 1 --inflight 1 --iters 3000 --warmup-iters 200 --poll-sleep 0
```

- `--warmup-iters N`: the first N completed batches of each stream are not measured.
- `--poll-sleep 0`: busy-poll without sleeping (the default 100 us sleep adds up to 100 us).
- `--io-backend {aio,uring}`: disk I/O backend of this process's Agent (config `io_backend`).
- `--config KEY=VALUE` (repeatable): set any Agent config key in this process (requester and
  `serve` alike; pass it to both sides when it matters on both), e.g.
  `--config loop_spin_tail_us=0 --config net_poll_interval_us=20`. The value is parsed as
  int, float, `true`/`false` or else string; it overrides the dedicated options and is recorded
  in the JSON as `config`. `disks` is not settable this way.
- `--lat-out FILE`: CSV `stream,index,lat_us` of every measured batch.
- JSON `streams[].lat_us`: `min`, `p50`, `p90`, `p99`, `p99.9`, `max`, `mean`, `n` in microseconds
  (`lat_ms` is kept). Objects should be chosen so that they are not cached (O_DIRECT, many objects).

## Reading the JSON

- `total_gbps`, `total_bytes`, `window_s`: aggregate result.
- `streams[]`: per stream `name`, `remote_fraction`, `batches`, `objects_ok`/`objects_bad`,
  `gbps`, `lat_ms` (`p50`, `p99`, `max`, `mean`), `served_by` and `bad_status`.
- `verified` / `mismatches`: must be non-zero / zero when `--verify` is used; any
  `objects_bad` or `error` means the run is not valid.
- `store`: store time and bandwidth (or `skipped`). `stats`, `owner_stats`: Agent counters.
- `page_cache_*` and `page_cache_note`: whether reads could be served from the page cache.
- `staging_slots`, `staging_slot_bytes`, `objects_per_remote_request`, `env`: the settings used.

## IPv6

The HTTP control channel accepts IPv6: pass `--peer-url http://[addr]:18080`; the family of
`--control-host` (default: that of `--peer-url`) selects the wildcard the HTTP server binds,
`[::]` for IPv6 (dual stack). The Agents themselves reach each other through NIXL (UCX) with
the transfer metadata exchanged over this channel. Control traffic never uses an HTTP proxy.

## Loopback run (`run_two_host.sh --local`)

Functional check of the whole flow (staging, owner start-up, `local` / `remote` / `mixed` runs,
verification, stop, report) with both roles on one host. No RDMA, docker, fio or `ib_write_bw`
is needed; the numbers do not describe the hardware.

```
# needs the wheels in dist/ (or PERF_WHEEL_DIR)
benchmark/basic/run_two_host.sh --local
# explicit wheels, interpreter and transports (UCX_TLS must keep cuda_copy on hosts with GPUs)
PERF_WHEEL_DIR=/tmp/wheels PERF_PYTHON=python3 PERF_UCX_TLS=tcp,shm,cuda_copy \
    PERF_OBJECTS=64 PERF_DURATION=5 benchmark/basic/run_two_host.sh --local
```

`--local` sets `HOST_A=HOST_B=localhost`, `PERF_EXEC=direct`, `PERF_BASELINES=0` (no discovery,
pairing, fio, `ib_write_bw`), one storage dir under `/dev/shm` (a 1 GiB block file per role),
16 objects of 1 MiB, buffered I/O (`PERF_DIRECT_IO=0`), `--hugepages` off, 3 s runs, control
addresses `127.0.0.1`, owner on port 18080 and requester on 18081; every one of them is
overridable. The result is `perf-out/perf-results.txt` (`PERF_OUT`). The EXIT trap (also on
`^C` / `kill`) stops the owner and removes the block files and the payload.

## Two-host run

The two-host experiment: host A is the owner, host B the requester.
`benchmark/basic/run_two_host.sh` (control host, bash+ssh+tar+python3; the generic part is
`benchmark/common/remote.sh`) stages the payload (the unpacked NIXL wheels with the SSD Pooling module,
`bench_load.py`, helpers) to both hosts,
starts a container of `PERF_IMAGE` on each (`docker run --init` with `PERF_DOCKER_RUN_ARGS`, the
full command is printed in the log), and runs `benchmark/basic/node.py` in it:

1. discovery: ACTIVE RoCE ports, RoCE v2 GIDs (global IPv6 first, IPv4-mapped fallback),
   netdevs, NUMA node of NICs and NVMe, free space;
2. baselines: fio (8 MiB, O_DIRECT, libaio, iodepth 16, sequential read over all storage
   dirs; installed at run time if missing) on both hosts, `ib_write_bw` A -> B per device pair
   and all pairs concurrently (`-q 4`, `--report_gbits`, `--ipv6 --ipv6-addr` for IPv6 GIDs);
3. NIXL SSD Pooling: A `serve` (stores the objects), B `local`, `remote`, `mixed` (ratio 0.5) with
   O_DIRECT, `--hugepages`, `--cpu-node` of the NVMe NUMA node, batch 64;
4. `perf-out/perf-results.txt`: setup, baselines, GB/s (1e9), % of the baseline (local: B fio;
   remote: min(network, A fio); mixed: B fio + min(network, A fio)), p50/p99 latency.

On two hosts reachable by ssh (key based, docker on both; the control host needs only bash, ssh,
tar and python3):

```
HOST_A=hostA HOST_B=hostB PERF_WHEEL_DIR=dist PERF_IMAGE=<image> \
    benchmark/basic/run_two_host.sh
HOST_A=a HOST_B=b PERF_EXEC=direct PERF_WHEEL_DIR=/tmp/wheels benchmark/basic/run_two_host.sh  # ssh target = the container
```

Variables (all but the hosts and `PERF_IMAGE` optional):

| variable | default | meaning |
|---|---|---|
| `HOST_A`, `HOST_B` | required | ssh targets (`localhost` = run locally, no ssh) |
| `PERF_SSH_OPTS` | BatchMode, accept-new | ssh options |
| `PERF_EXEC` | `docker` | `direct`: the ssh target already is the container (tests) |
| `PERF_DOCKER_RUN_ARGS` | `--gpus all --shm-size=10gb --network=host --device=/dev/infiniband --ulimit memlock=-1:-1 --cap-add=IPC_LOCK --cap-add=NET_ADMIN --security-opt seccomp=unconfined` | `docker run` settings (plus `-v <dir>:<dir>` per storage dir and the payload dir) |
| `PERF_NIXL` | `pip` (`auto` with `--local`) | `pip`: NIXL/UCX of the pip `nixl` wheel installed for `PERF_PYTHON` (the shipped configuration); `image`: the NIXL install of the container image; `auto` |
| `PERF_PYTHON` | `python3` | python in the container (needs the pip `nixl` wheel for `PERF_NIXL=pip`) |
| `PERF_IMAGE` | required for `PERF_EXEC=docker` | container image on the hosts |
| `PERF_STORAGE` | `/mnt/nvme0 /mnt/nvme1 /mnt/nvme2` | storage dirs (block/fio files live there) |
| `PERF_WHEEL_DIR` | `dist/` of the repository root | directory with the NIXL wheels to benchmark (`nixl_cu*-*.whl` with SSD Pooling and `nixl-*.whl`) |
| `PERF_OBJECT_SIZE`, `PERF_DIRECT_IO`, `PERF_UCX_TLS`, `PERF_BENCH_ARGS` | `8MiB`, `1`, unset, unset | object size, O_DIRECT, `UCX_TLS` and extra `bench_load.py` options of the SSD Pooling runs |
| `PERF_BASELINES` | `1` | `0`: skip discovery / RDMA pairing / fio / `ib_write_bw` (needs no RDMA; the loopback mode) |
| `PERF_LOCAL`, `--local` | `0` | [loopback run](#loopback-run-run_two_hostsh---local) |
| `PERF_ADDR_FAMILY` | `auto` | `auto`, `ipv6`, `ipv4` (RoCE v2 GID family) |
| `PERF_CTRL_ADDR_A/B` | RDMA address | control-path addresses |
| `PERF_PAIRS` | discovered | `mlx5_2:mlx5_0,mlx5_3:mlx5_1` (A:B) |
| `PERF_DISK_GIB`, `PERF_OBJECTS` | 64, 8192 | block file size, 8 MiB objects per owner |
| `PERF_DURATION`, `PERF_BATCH`, `PERF_INFLIGHT` | 20, 64, 16 | SSD Pooling runs |
| `PERF_FIO_SECS`, `PERF_FIO_GIB`, `PERF_IB_SECS`, `PERF_IB_SIZE`, `PERF_IB_QPS` | 10, 8, 10, 1 MiB, 4 | baselines |
| `PERF_HUGEPAGES` | 1 | requester `--hugepages` |
| `PERF_HTTP_PORT`, `PERF_HTTP_PORT_B` | 18080, +1 | control port of the owner (A) / of B's own runs (differs so that `HOST_A=HOST_B=localhost` works) |
| `PERF_MAX_PAIRS`, `PERF_IB_PORT_BASE` | 8, 18500 | most device pairs used, first TCP port of the `ib_write_bw` runs (read by `plan.py`) |
| `PERF_STORE_TIMEOUT`, `PERF_BENCH_TIMEOUT` | 1800, 1800 (300 with `--local`) | seconds the owner may take to store its objects / one `bench_load.py` run may take |
| `PERF_PREFIX` | `nixl_ssd_pooling-perf` | name prefix of everything created on the hosts (see below) |
| `PERF_BLOCK_NAME`, `PERF_BLOCK_NAME_B`, `PERF_FIO_NAME` | `<prefix>.blk`, `<prefix>-b.blk`, `<prefix>-fio.bin` | file names of A's / B's block files and of the fio file in each storage dir |
| `PERF_RUN_ID` | the PID of the script | id of the run, part of the names on the hosts |
| `PERF_WORKDIR` | `/tmp/<prefix>-<run id>` | payload dir on the hosts |
| `PERF_OUT` | `perf-out` | result directory on the control host (relative to `runtime/ssd_pooling`) |
| `PERF_CLEANUP` | 1 | remove block/fio files and payload at the end (containers always) |
| `PERF_DRY_RUN` | 0 | print the ssh/docker commands only |

Everything the script creates on the hosts starts with `PERF_PREFIX` (default
`nixl_ssd_pooling-perf`): containers `<prefix>-<run id>-a|b` (labels `<prefix>=1`,
`<prefix>.run`), payload dir `/tmp/<prefix>-<run id>`, block files
`<storage>/<prefix>.blk`, fio files `<storage>/<prefix>-fio.bin`, tmp files `/tmp/<prefix>-*`.
At the start the script removes containers (by label/name prefix) and `/tmp/<prefix>-*` dirs left
by earlier runs on both hosts and recreates the block files; an EXIT trap removes everything
again (`PERF_CLEANUP=0` keeps block/fio files and the payload for debugging, containers are
always removed).

`--init` is always added by the script (not part of `PERF_DOCKER_RUN_ARGS`): the container's
PID 1 is `sleep infinity`, which never reaps, so an exited detached `serve` would stay a zombie
that `kill(pid, 0)` still reports as alive. `node.py` additionally decides liveness from
`/proc/<pid>/stat` (`discover.pid_alive`: zombie = exited).

## Layout

| file | role |
|---|---|
| `bench_load.py` | the benchmark (serve / local / remote / mixed) |
| `run_two_host.sh` | orchestrator on the control host (uses `../common/remote.sh`) |
| `node.py` | per-host helper in the container: discovery, fio, `ib_write_bw`, `bench_load.py`, cleanup |
| `plan.py` | control-host side: pairing plan (uses `../common/discover.py`) and `perf-results.txt` report |
| `smoke.py` | tiny functional run of `bench_load.py` for the automatic checks |
| `tests/` | unit tests (plan, report, node helpers, orchestrator dry-run) |

## Automatic checks

No RDMA needed: `black --check`, `mypy --strict` (`mypy.ini`) and `bash -n`
(`remote.sh`, `run_two_host.sh`, `run_fanin.sh`; shellcheck runs in `tools/check_format.sh`) over
`benchmark/{common,basic,fanin}`, `python -m unittest discover -s benchmark/{common,basic,fanin}/tests`, the orchestrator in
dry-run mode for two fake hosts and `python benchmark/basic/smoke.py --wheel-dir
dist` (local, and serve + remote over loopback, `UCX_TLS` unset like the Python tests; few 1 MiB objects, short duration, data verified). `smoke.py` probes O_DIRECT on `--workdir` and
uses `--no-direct-io` if the file system refuses it.
