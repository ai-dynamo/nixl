---
title: Benchmarking
description: Measure load bandwidth and latency through the Python API.
---

The [`bench_load.py`](https://github.com/ai-dynamo/nixl/blob/main/runtime/ssd_pooling/benchmark/basic/bench_load.py) script measures load bandwidth and per-batch latency through the public Python API. `--help` lists all options.

## Get the module

The script imports `nixl.ssd_pooling`. Install the NIXL wheels that ship SSD Pooling (built by `contrib/build-wheel.sh --build-ssd-pooling`). They bring their own NIXL and UCX libraries. To build them from the repository root:

```bash
meson setup build -Ducx_path=<UCX install>                  # NIXL's meson options, as for any NIXL build
contrib/build-wheel.sh --build-ssd-pooling --output-dir dist --nixl-plugins-dir build/nixl-prefix/lib/<arch>-linux-gnu/plugins \
    --ucx-plugins-dir <UCX install>/lib/ucx                    # needs cargo, libclang, maturin; see --help
cp build/src/bindings/python/nixl-meta/nixl-*.whl dist/        # the meta wheel
```

Install the wheels from `dist/`, or unpack both into one directory and add it to `PYTHONPATH`.

## Modes

The first argument selects the mode:

| Mode | What it does |
|---|---|
| `serve` | Stores `--num-objects` objects on the local disks, then serves peers. |
| `local` | Stores the objects (unless present) and loads them from the local disks. |
| `remote` | Diskless requester. Loads the keys of the peer given by `--peer-url`. The peer runs `serve` or `mixed`. |
| `mixed` | Loads a mix of own and peer keys. `--mixed-style batch` puts `--remote-ratio` remote objects in every batch. `streams` runs one local and one remote stream at the same time. Run `mixed` on both hosts for symmetric traffic. |

## Single node

```bash
python benchmark/basic/bench_load.py local --num-objects 256 --object-size 8MiB --duration 20
```

By default the script uses the disks `/mnt/nvme0/nixl.ssd_pooling.blk`, `/mnt/nvme1/...` and `/mnt/nvme2/...`. Create missing block files with `--disks` and `--disk-size` (default 200GiB per file):

```bash
python benchmark/basic/bench_load.py local --disks /nvme0/nsp.blk,/nvme1/nsp.blk --disk-size 64GiB \
    --num-objects 256 --object-size 8MiB --duration 20
```

## Two hosts

Host A stores the objects and serves them. Host B loads them over the network.

```bash
# host A
python benchmark/basic/bench_load.py serve --num-objects 256 --object-size 8MiB
# host B
python benchmark/basic/bench_load.py remote --peer-url http://A:18080 --inflight 8 --duration 20 \
    --owner-fadvise --json-out b.json
```

The hosts exchange transfer metadata over a small HTTP control channel (`--http-port`, default 18080). To use IPv6, pass `--peer-url http://[addr]:18080`. Control traffic never uses an HTTP proxy.

For a mix of local and remote loads, run `mixed --peer-url http://<other host>:18080 --remote-ratio 0.5` on both hosts.

## Key options

| Option | Meaning |
|---|---|
| `--num-objects`, `--object-size` | Objects stored per owner (default 4096) and their size (default 8MiB). |
| `--batch` | Objects per `batch_load` (default 64). |
| `--inflight` | Batches kept outstanding per stream (default 8). |
| `--duration`, `--iters` | Measured seconds (default 10), or batches per stream instead. |
| `--warmup`, `--warmup-iters` | Warm-up seconds, or batches excluded from the statistics with `--iters`. |
| `--verify N` | Compare N objects per batch byte for byte. |
| `--no-direct-io` | Use buffered I/O. Reads may then come from the page cache. |
| `--no-fadvise`, `--owner-fadvise` | Skip dropping the local page cache first, or also ask the owner to drop its cache. |
| `--staging-slots`, `--staging-slot-bytes` | Staging pool of the owner. An object must fit one slot. |
| `--io-backend aio\|uring` | Disk I/O backend of this process. |
| `--config KEY=VALUE` | Set any Agent config key in this process. Repeatable. `disks` is not settable this way. |
| `--env KEY=VAL` | Set an environment variable, for example `UCX_TLS=rc_x,sm`. Repeatable. |
| `--cpu-node`, `--cpus` | Pin the process to a NUMA node or a CPU list. |
| `--hugepages` | Back the registered memory with transparent huge pages. |
| `--lat-out FILE` | Write every measured batch latency as CSV (`stream,index,lat_us`). |
| `--json-out FILE` | Write the result JSON to a file. |

Runs on a loaded host are noisy. If several RoCE ports of a host share one subnet, Linux may send all traffic through one port. Pin each peer address to its port with static neighbour entries or the `arp_ignore` and `arp_announce` sysctls.

Run reference measurements with telemetry off (see [Telemetry](/nixl/user-guide/nixl-ssd-pooling/telemetry)).

## Latency runs

For per-batch latency use one batch in flight, `--iters` and busy polling:

```bash
python benchmark/basic/bench_load.py local --num-objects 4096 --object-size 64KiB --unit-bytes 4KiB \
    --batch 1 --inflight 1 --iters 3000 --warmup-iters 200 --poll-sleep 0 --io-backend uring \
    --lat-out lat.csv --json-out lat.json
```

`--poll-sleep 0` spins instead of sleeping 100 us between polls. Use many objects and `O_DIRECT` so the reads do not hit a cache. For remote latency start `serve` as above and run `remote` with the same batch options.

## Read the results

Each stream keeps `--inflight` batches of `--batch` objects outstanding after the warm-up. Bandwidth is the bytes of successfully loaded objects divided by the measured window (GB means 1e9 bytes). Latency is the time from submit to completion of a batch.

The last stdout line is a JSON document. Logs go to stderr.

- `total_gbps`, `total_bytes`, `window_s`: the aggregate result.
- `streams[]`: per stream `name`, `remote_fraction`, `batches`, `objects_ok`, `objects_bad`, `gbps`, `served_by`, `bad_status` and `lat_us` (`min`, `p50`, `p90`, `p99`, `p99.9`, `max`, `mean`, `n`).
- `verified`, `mismatches`: with `--verify`, `verified` must be non-zero and `mismatches` zero.
- `store`: store time and bandwidth, or `skipped`.
- `page_cache_*`: whether the page cache could serve the reads.
- `staging_slots`, `staging_slot_bytes`, `env`: the settings used.

A run is not valid if any `objects_bad` is non-zero or `error` is present.
