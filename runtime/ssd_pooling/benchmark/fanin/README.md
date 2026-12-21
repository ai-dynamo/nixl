# benchmark/fanin: one reader, N owners (ingress fan-in)

How much can ONE reader node ingest when it loads objects from N owner nodes at the same time?
The cargo example `fanin_bw` (`crates/ssd_pooling/examples/fanin_bw.rs`) has two subcommands:

- `serve NAME FILE... --etcd URL`: an owner Agent with O_DIRECT disks that stores K objects of S
  bytes (content = a pure function of key and offset) and serves peer loads;
- `read --etcd URL --owners s1,s2,...`: a disk-less reader Agent that keeps F batches of B remote
  loads in flight over the owners and prints one JSON line. The owner of every object is named in
  `ObjectDescriptor.location_hints`, so the timed loop does no placement lookup.

`run_fanin.sh` drives it over ssh (etcd on the reader, one `serve` per owner, a `read` per N and
repetition); `fanin_report.py` summarises the runs, `plot_fanin.py` draws the bar plot.
Mind the baselines: the reader's NICs (`ib_write_bw`) and the owners' SSDs (`fio`) are the ceilings.

| file | purpose |
|---|---|
| `run_fanin.sh` | orchestrator (control host: bash + ssh + tar + python3; hosts: the example binary, NIXL, `etcd`) |
| `fanin_report.py` | markdown table of `nN-repR.json` runs; `--check` = pass/fail (stdlib only) |
| `plot_fanin.py` | bars per N with optional NIC / SSD lines (matplotlib) |
| `tests/` | unit tests |

## What is measured

- **Throughput** `gbps` (1e9 B/s): a fixed wall window `[from, to]` = `[end of warmup, + duration]`.
  Every batch overlapping it (also those still in flight at `to`, which are waited for)
  contributes its successful bytes times the fraction of `[submitted, completed]` inside the
  window (prorated); `gbps` = sum / (to - from). `gbps_completion_span` is a second figure: the
  bytes of the batches completing between the first and last completion in the window divided by
  that span. It is biased up by the lock-step waves of F batches; use `gbps`. The warmup should
  cover a wave (F x B x S bytes at the link rate).
- **Verification of every owner.** Per batch `--verify-per-batch` (1) objects, picked by a hash of
  the batch number (so every owner and position is covered for any N, a plain rotation aliases
  with N), are checked against the pattern at head, middle and tail (`--verify-bytes`, 1 MiB).
  `verified_per_owner` lists the count per owner.
- **Exit code 1**: a failed object (also outside the window), a verify mismatch, fewer than 3
  batches in the window, or a stop signal. The JSON line is printed first. `fanin_report.py
  --check` additionally fails an owner that was never verified.
- JSON fields: `gbps`, `gbps_completion_span`, `bytes`, `duration_s`, `per_owner_bytes`,
  `batches`, `batch_latency_ms` {`p50`, `p99`, `max`}, `failed_objects`, `failed_outside_window`,
  `verified_objects`, `verified_per_owner`, `verify_mismatches`, `owners`, `n_owners`, `size`,
  `batch`, `inflight`, `warmup_s`, `config` {`buffer_bytes`, `hugetlb`, `verify_*`,
  `ucx_net_devices`, `ucx_tls`}.

Workload defaults of the example: 32 MiB objects, batch 64, inflight 16, 20 s + 2 s warmup (the
full profile uses 3 s), 2048 objects (64 GiB) per owner, io_uring, O_DIRECT. The reader maps ONE
host buffer of F x B x S (32 GiB) with THP (`MADV_HUGEPAGE`; `--hugetlb` for explicit huge pages:
`vm.nr_hugepages` >= buffer / 2 MiB). A peer request of B/N objects fits one owner staging slot
(`--staging-slot-bytes`, default max(256 MiB, S), 16 slots; the `full` profile sets 2 GiB).

## Prerequisites

- Hosts: one reader, N owners (one Agent per host for a network result), all on the same RoCE v2
  / IB fabric, **the same rails** (mlx5_K of the reader talks to mlx5_K of the owners, so each NIC index
  is one rail). The reference setup is a GB200 cluster with 4 x 400G ConnectX-7 (mlx5_0..3) and 4
  local NVMe per node in an md0 RAID0.
- Storage on every owner: the `FANIN_STORAGE` dirs (default `/mnt/nvme0 /mnt/nvme1 /mnt/nvme2`, one
  O_DIRECT disk file per dir; any filesystem or device that supports O_DIRECT, so not tmpfs) with
  room for objects x size per owner (64 GiB for the full run).
- `etcd` in the image on the reader (e.g. `/usr/bin/etcd`); the owners reach it over the
  network (`FANIN_ETCD_ADDR`, port 23790).
- The NIXL install the binary was built against on every host (`FANIN_NIXL_PREFIX`, default
  `/opt/nixl-install`; a build of this checkout, see [environment.md](../../docs/environment.md): `nixl-install/` of `tools/build_nixl.sh`, libraries in `lib/<arch>-linux-gnu`). Same binary and NIXL everywhere.
- Hugepages / THP: `cat /sys/kernel/mm/transparent_hugepage/enabled` must be `madvise` or
  `always`; otherwise use `FANIN_EXTRA_READ=--hugetlb` with enough `vm.nr_hugepages`.
- Baselines (not run by the orchestrator; same session as the run):
  `ib_write_bw -d mlx5_K -p PORT -x 3 -s 1048576 -q 4 -D 10 -F --report_gbits [SERVER_IP]` for each
  NIC pair (server on the reader), `fio` O_DIRECT sequential read per owner (8 MiB, libaio,
  iodepth 16, one job per storage dir). `benchmark/basic` runs both automatically for one pair.
- Passwordless ssh from the control host to all hosts, docker on them (`FANIN_EXEC=docker`, as
  `benchmark/basic`), or `FANIN_EXEC=direct` when the ssh targets already are the containers.

## Build

From `runtime/ssd_pooling`, with NIXL set up for cargo (`NIXL_PREFIX`, `LD_LIBRARY_PATH`:
[environment.md](../../docs/environment.md)):

```bash
cargo build --release -p ssd_pooling --example fanin_bw
# -> target/release/examples/fanin_bw   (FANIN_BIN, default; honours CARGO_TARGET_DIR)
cargo test -p ssd_pooling --example fanin_bw      # pattern and verify-selection unit tests
```

## Small default run (about 20 s)

N = 2 owners, 256 objects of 4 MiB (1 GiB) per owner, batch 16, inflight 4, 5 s + 2 s warmup,
1 repetition. All processes on this host over loopback:

```bash
export NIXL_PREFIX=...                      # the NIXL install (see Build)
FANIN_NIXL_PREFIX="$NIXL_PREFIX" benchmark/fanin/run_fanin.sh --local
# results: fanin-out/results.md, fanin-out/runs/n2-rep1.json, fanin-out/logs/
```

`--local` needs no ssh or docker and puts the disk files under the work dir (`/tmp`), so the
number is the speed of that disk (compare with an `fio` O_DIRECT read of the same disk), not a
network result. Two or more hosts:

```bash
FANIN_READER=hostR FANIN_OWNERS="hostA hostB" FANIN_EXEC=direct \
FANIN_STORAGE="/mnt/nvme0" FANIN_NIXL_PREFIX=/opt/nixl-install \
  benchmark/fanin/run_fanin.sh
```

The number of owners is configurable: `FANIN_NS="1 2 3 4"` (N values, interleaved per repetition)
with `FANIN_OWNERS` listing at least max(N) hosts (a host may repeat), `FANIN_REPS`,
`FANIN_OBJECTS`, `FANIN_SIZE`, `FANIN_BATCH`, `FANIN_INFLIGHT`, `FANIN_DURATION`, `FANIN_WARMUP`.
`run_fanin.sh --help` lists every variable; `FANIN_DRY_RUN=1` prints the ssh/docker commands.

## Selecting the NICs

Transport (`crates/ssd_pooling/src/transport`: `mod.rs`, `routing.rs`; `UcxConfig`): an Agent
with the default `UcxConfig` (`grouped = true`, no `groups`) creates **one UCX context per NIC**
("per-NIC scheduling"): the RDMA devices named by `UCX_NET_DEVICES` if it is a comma list of
`mlx5_K:1` selectors, else every discovered device (`/sys/class/infiniband`: port 1 ACTIVE, NUMA
node known, CPUs of that node allowed to this process, device accessible), restricted by
`UCX_TLS` (must allow rc/dc/ud) and a name filter in `UCX_NET_DEVICES`. Each transfer goes to the
context that moved the fewest useful bytes so far. One NIC or none gives a single context.
`UcxConfig.groups` (explicit NUMA/device groups) is an API setting that this example does not
expose; the example always uses the default.

| goal | setting |
|---|---|
| all NICs (default) | nothing: no `UCX_NET_DEVICES`, no `UCX_TLS` |
| one rail | `FANIN_ENV="UCX_NET_DEVICES=mlx5_0:1"` (all processes: owners and reader) |
| a subset | `FANIN_ENV="UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1"` |

`FANIN_ENV` goes to every benchmark process; they otherwise run with a clean environment
(`env -i`), so a stray `UCX_*` of the host is not inherited. The reader's JSON `config` echoes
`ucx_net_devices` / `ucx_tls`. The example installs no tracing subscriber, so the per-NIC context
log lines are not printed: check the NIC use with the counters (`ethtool -S ethK
rx_vport_rdma_unicast_bytes`, sampled once a second; map each `ethK` to its `mlx5_K` first).

## Full sweep

`FANIN_PROFILE=full` (or `--full`): 2048 x 32 MiB per owner, batch 64, inflight 16, 20 s + 3 s
warmup, N = 1..8, 3 repetitions interleaved, owners with `--io-backend uring --staging-slots 16
--staging-slot-bytes 2147483648 --stats-secs 10`, three disk files per owner.

```bash
FANIN_PROFILE=full FANIN_READER=pod-r FANIN_OWNERS="pod-s1 ... pod-s8" FANIN_EXEC=direct \
FANIN_STORAGE="/workspace/f1 /workspace/f2 /workspace/f3" \
  benchmark/fanin/run_fanin.sh                                   # all NICs
FANIN_NS="1 2 3 4 5 6" FANIN_ENV="UCX_NET_DEVICES=mlx5_0:1" ... # one rail
```

Compare the result with the baselines (`ib_write_bw` per NIC pair and for all pairs at once, `fio`
per owner): the aggregate is bounded by the smaller of the reader's NIC bandwidth and N x the
per-owner SSD bandwidth.

## Plot

```bash
python3 benchmark/fanin/plot_fanin.py fanin-out fanin.png \
    --nic-gbps 191.0 --one-nic-gbps 47.76 --ssd-gbps 27.6
```

Bars = mean of the repetitions (error bar min..max) per N; solid red = reader NICs
(`ib_write_bw`), dotted = one NIC, dashed green = N x per-owner SSD (`fio`). Any Python with
matplotlib works.
