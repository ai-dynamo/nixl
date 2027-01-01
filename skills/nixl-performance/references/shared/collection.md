# Data collection

Run this when inspect (SKILL spine step 1) shows missing or thin evidence — for
an **incident** during the slow-but-running window, or for **maintenance** to
build a baseline. Collect on both initiator and target. Steady runs of about
60 s give stable medians. If the capture shows zero transfer bytes, hard errors
ending the run, or hang before first TX, stop and use nixl-install transfer-path
instead of these performance routes.

Privacy: scrapes, `env` dumps, and stderr can include hostnames, IPs, and
workload identifiers — keep captures off shared logs unless the user agrees,
and redact before pasting into tickets.

## 1. NIXL telemetry (both processes)

```bash
export NIXL_TELEMETRY_ENABLE=y
export NIXL_TELEMETRY_EXPORTER=prometheus
export NIXL_TELEMETRY_PROMETHEUS_PORT=19090      # a different port per process on the same host
export NIXL_TELEMETRY_BUFFER_SIZE=1048576        # default 4096 drops events at high request rates
```

Scrape both exporters every 0.5-1 s from one host, and keep scraping until both processes have exited:

```bash
CAP=/tmp/nixl-<run>.prom   # new empty path per run; scrape.sh refuses a non-empty file
scripts/scrape.sh "$CAP" 0.5 init=127.0.0.1:19090 tgt=<target-ip>:19091 &
SCRAPE_PID=$!
# ... run the workload ...
kill "$SCRAPE_PID"   # stops only this scrape loop, not the NIXL processes
python3 scripts/nixl_telemetry.py "$CAP" --block <descriptor bytes>
```

## 2. Logs and settings

- Every `UCX_*` and `NIXL_*` variable on both sides (`env | grep -E '^(UCX|NIXL)_' | sort`). Leftover settings are a common cause.
- `UCX_PROTO_INFO=y` for one run: UCX prints the selected protocol per message range (zero-copy, copy-in, `sgl`, "software emulation").
- UCX version: `ucx_info -v`; and which libucp the process actually loads (`LD_DEBUG=libs <cmd> 2>&1 | grep libucp`).
- NIXL version or commit; whether the UCX plugin has SGL: `nm -D libplugin_UCX.so | grep -c writeSgl` (0 means no SGL path).
- Application facts: descriptor size, descriptors per request, requests in flight
  (nixlbench: `--pipeline_depth`, default 1), threads per agent, READ or WRITE,
  memory types.
- Full stderr of both sides. Errors such as "cannot find remote protocol" appear only there.

## 3. Raw fabric reference (same NIC, GID, direction)

Optional external baselines (`ib_write_bw` / `ucx_perftest`) — not part of the
bundled scrape/summarize scripts. Compare NIXL rates against the raw link (host
or GPU memory, matching the workload); run them only with the user's agreement.

```bash
# target side
ib_write_bw -d <dev> -x <gid> -s <size> -D 15 [--use_cuda=<gpu>]
# initiator side, deep queue (line-rate reference)
ib_write_bw -d <dev> -x <gid> -s <size> -D 15 <target-ip>
# initiator side, one write in flight (compare with a one-request-in-flight NIXL workload)
ib_write_bw -d <dev> -x <gid> -s 4096 -D 15 --tx-depth=1 <target-ip>
```

`ucx_perftest -t ucp_put_bw` measures UCX without NIXL (default window 32 in flight). It allocates every memory type in both processes, so it cannot test DRAM to VRAM when one host has no GPU.

## 4. nixlbench probe (when nothing is running, or to A/B one change)

The [measured-evidence](measured-evidence.md) numbers come from this run. Change only one thing between A and B.

On both sides, before launching:

- `ulimit -c 0`, since a crash otherwise writes a multi-GB core.
- Unset all inherited `UCX_*` and `NIXL_UCX_*` variables. Check all
  `NIXL_PLUGIN_UCX_*` variables. Set this host's NIC and GID:
  `NIXL_UCX_NET_DEVICES=<dev>:1 NIXL_UCX_IB_GID_INDEX=<gid> NIXL_UCX_PROTO_INFO=y`.
- Enable telemetry as in §1, with port 19090 or 19091.

Then run the identical command on both sides; `--asio_address` is the
INITIATOR's IP, the side that starts first:

`timeout 400 taskset -c <CPUs of the NIC's NUMA node> nixlbench
--runtime_type=ASIO --asio_address=<initiator-ip> --asio_port=<free port>
--asio_recv_timeout_s=300 --backend=UCX --op_type=WRITE --scheme=pairwise
--initiator_seg_type=DRAM --target_seg_type=VRAM --start_block_size=<B>
--max_block_size=<B> [--start_batch_size=<K> --max_batch_size=<K>]
[--num_threads=<T>] --num_iter=<N> --warmup_iter=1000 --large_blk_iter_ftr=1`,
keeping its output in `nixlbench.log`.

| Probe | B | K | T | N (about 60 s at 100 Gb/s) |
|---|---|---|---|---|
| small, latency-bound | 4096 | 1 | 1 | 12000000 |
| bulk | 1048576 | 1 | 1 | 600000 |
| line rate | 67108864 | 1 | 1 | 10000 |
| descriptor cost | 4096 | 16 | 1 | 5200000 |
| thread scaling | 4096 | 1 | 4 | 28000000 |

- Start `scripts/scrape.sh` with a new `/tmp/nixl-<run>.prom` before the
  processes and stop it a few seconds after BOTH have exited. A failed
  initiator leaves the target waiting until its timeout, and that hang is part
  of the evidence.
- `--large_blk_iter_ftr=1` keeps nixlbench from cutting iterations for large blocks. Scale N to the link speed.
- Default buffer is 8 GiB per side (`--total_buffer_size`). Startup costs ~0.5 s/GiB with 4 KiB pages, so expect seconds before the first transfer.
- Sample `/proc/<pid>/numa_maps` and `/proc/<pid>/status` about 40 s in, while memory is touched and the run is steady.
- "ASIO Connection timeout" at startup just means the peer was not up yet: start it again.
- Unpinned runs land on any node and mix pattern 7 into the result. Record the pinning with the numbers.
- The VRAM side needs a GPU and a CUDA-enabled UCX (`cuda_copy` in `UCX_TLS` if TLS is restricted). Use `--target_seg_type=DRAM` to test without the GPU.

## 5. Host facts

- NIC NUMA node: `cat /sys/class/infiniband/<dev>/device/numa_node`; CPUs per node: `lscpu`.
- Process placement, mid-run: `/proc/<pid>/numa_maps` (sum `N<node>=` pages), `Cpus_allowed_list` in `/proc/<pid>/status`.
- CPU contention: `voluntary_ctxt_switches` and `nonvoluntary_ctxt_switches` in `/proc/<pid>/status`, sampled twice; process CPU share; run queue.
- Huge pages: `AnonHugePages` and `Rss` in `/proc/<pid>/smaps_rollup`; `/sys/kernel/mm/transparent_hugepage/enabled`.
- GPU and NIC topology: `nvidia-smi topo -m`.
- Link: `ibv_devinfo -v` (active MTU, state), GID table (`show_gids` if available). Link rate: `cat /sys/class/infiniband/<dev>/ports/<port>/rate`; `active_speed` in `ibv_devinfo` is per lane, multiply by `active_width`.
