# Measured evidence (performance routes)

Field numbers from a 100 Gb/s testbed. Scale absolute rates to the fabric under
diagnosis. **Lifecycle hang/fail / zero-byte / backend-creation failures are owned
by nixl-install transfer-path** — rows below that end in fail/hang are retained
only so agents recognize them and hand off, not as performance patterns.

## Testbed (scale every absolute number to the system you diagnose)

- Initiator: 2-socket EPYC 7453, DRAM buffer, one ConnectX port (mlx5) on NUMA node 1, no GPU.
- Target: 2-socket EPYC 7F72, NVIDIA L4 GPU (VRAM buffer) and its NIC on the same NUMA node.
- One 100 Gb/s RoCE v2 link, MTU 1500. Raw line rate 11.5 GB/s (92.4 Gb/s). One 4 KiB round trip ≈ 3.9 µs raw.
- NIXL 1.6.0-dev (commit 8f1e6d8), UCX 1.19.0 (1.23.0 for the version comparison), UCX backend.
- nixlbench WRITE, DRAM to VRAM, pairwise, one request in flight per thread, 8 GiB buffer, about 60 s per run, 2 repeats.
  Healthy UCX env: `UCX_NET_DEVICES=<dev>:1 UCX_IB_GID_INDEX=<RoCEv2 GID> UCX_TLS=rc,ud,tcp,sm,self` (+ `cuda_copy` on the GPU side).

## Healthy baseline

| Block, batch 1 | GB/s | Transfer time | Post time | In flight |
|---|---|---|---|---|
| 4 KiB | 0.83 | 4.18 µs | 0.002 µs | 0.85 |
| 1 MiB | 10.95 | 95 µs | ≈0 | ~1 |
| 64 MiB | 11.55 | 5,810 µs | ≈0 | ~1 |

Errors 0, dropped events 0, both sides register at start and deregister at exit. DRAM to DRAM gives the same numbers as DRAM to VRAM.

## Is it even NIXL? (raw fabric vs NIXL)

| Tool | 4 KiB | 1 MiB | 64 MiB |
|---|---|---|---|
| `ib_write_bw` (depth 128), DRAM to DRAM or to VRAM | 11.5 GB/s | 11.56 | 11.55 |
| `ucx_perftest ucp_put_bw` (window 32), DRAM to DRAM | 11.51 | 11.56 | 11.55 |
| `ib_write_bw --tx-depth=1` | 1.06 GB/s (3.86 µs/op) | | |
| nixlbench, batch 1 | 0.83 GB/s (4.93 µs/op; telemetry 4.19 µs) | 10.6-10.95 | 11.53 |

At depth 1, nixlbench reaches 0.83 vs 1.06 GB/s for raw verbs (~1 µs more per op via `4 KiB / GB/s`, including benchmark loop overhead; telemetry `avg_xfer_us` excludes the loop and truncates to whole µs). At 1 MiB the idle round trip between requests costs ~4%; at 64 MiB nothing.

## Fabric contention

A competing `ib_write_bw` flow for 30 s on the same link: 1 MiB 10.5 → 5.37 GB/s (transfer 94.7 → 186.8 µs), 64 MiB 11.08 → 5.53, 4 KiB 0.83 → 0.64 (4.18 → 5.87 µs). Post time unchanged (≈0.004 µs), no errors; recovers when the flow stops. The script reports it in `drops_below_70pct`.

## CPU starvation

| Case | 4 KiB | 1 MiB | Post time | Other |
|---|---|---|---|---|
| Sender pinned to one free core | 0.84 GB/s | 10.94 | ≈0 | No effect |
| Sender shares its core with one busy process (50% CPU) | 0.43 (8.8 µs) | 5.47 (190 µs) | 0.5-1.7 µs, noisy | Nonvoluntary ctx switches ≈2k vs ≈150 per 20 s |
| Sender with three busy processes (25% CPU) | 0.22 | | | |
| Receiver shares its core (50% CPU) | 0.61 (6.0 µs) | 10.94 | ≈0 | Target counters show nothing |

## NUMA placement

| Sender process and buffer | 4 KiB batch 1 | 4 KiB batch 16 | Per-descriptor post | 1 MiB / 64 MiB |
|---|---|---|---|---|
| NIC's node | 0.83 GB/s, 4.19 µs | 5.85 GB/s | 0.20 µs | 10.95 / 11.5 |
| Other socket | 0.68 GB/s, 5.23 µs | 3.52 GB/s | 0.38 µs | unchanged |

Receiver CPU on the far socket has no effect (GPUDirect writes bypass its CPU). Verified with `numa_maps`: ~8.15 GiB of the buffer on the expected node.
Not reproducible on the testbed (one GPU, one active NIC per host): NIC on a different node than the GPU, too few rails, uneven GPU-NIC mapping. UCX may then stage VRAM through host memory silently (openucx/ucx#11121); check UCX_PROTO_INFO for `cuda_copy` staging instead of rc zero-copy.

## Leftover settings (performance vs handoff)

**Performance (pattern 8):**

| Setting | Effect |
|---|---|
| `UCX_ZCOPY_THRESH=inf` | 4 KiB unaffected; 1 MiB post share 0 → ~60% with only −2% GB/s; 64 MiB post share ~11%, GB/s −11% and −30% in two repeats (unstable) |
| `UCX_CUDA_IPC_CACHE=n` | No effect for cross-host transfers (still note in env audit) |

**Handoff to nixl-install (not performance patterns):**

| Setting / fault | Effect |
|---|---|
| `UCX_IB_GPU_DIRECT_RDMA=no` | Protocol mismatch; zero bytes; initiator errors; target may appear hung |
| `UCX_TLS=tcp,sm,self` with RDMA `UCX_NET_DEVICES` | Backend creation failure; no initiator series |
| Stub `libcuda.so.1` earlier in library path | Fails before memory registration |

## Descriptors, batching and posting

4 KiB descriptors, one request in flight:

| Descriptors per request | GB/s | Transfer time | Post time | Post share |
|---|---|---|---|---|
| 1 | 0.84 | 4.18 µs | 0.002 µs | 0 |
| 16 | 5.85 | 10.3 µs | 3.1 µs | 0.31 |
| 128 | 10.2 | 50 µs | 28.7 µs | 0.57 |
| 1024 | 11.29 | 370 µs | 229 µs | 0.62 |

- Post cost ≈ 0.2 µs per descriptor with UCX 1.19: NIXL loops one `ucp_put_nbx` per descriptor.
- With UCX 1.23 (NIXL built with `HAVE_UCX_SGL_API`, protocol `sgl` on rc_mlx5) post time collapses (batch 16: 3.13 → 0.007 µs; 1024: 229 → 5.2 µs) but GB/s is unchanged (±2%). Post time overlapped the wire; batch 16 is bound by wire time (64 KiB ≈ 5.7 µs) + one round trip (~4.2 µs).
- 64 KiB descriptors: batch 1 6.4 GB/s, batch 16 10.95 GB/s (post share 0.03).
- nixlbench puts the descriptors of a batch next to each other in memory; real scattered blocks (KV-cache pages) cost the same per descriptor. Contiguous blocks sent as separate descriptors can simply be merged.
- Version fingerprint: UCX 1.19 with this NIXL prints `UCX WARN invalid configurations: CUDA_IPC_ENABLE_GET_ZCOPY=on,ROCM_IPC_MIN_ZCOPY=0` on both sides and has no `from sgl host memory` protocol table. A `sgl software emulation` or `sgl per-element zero-copy` line means the transport lacks hardware SGL.

## Threads on one agent

4 KiB batch 1: 1 thread 0.84 GB/s, 2 threads 1.36 (1.6×), 4 threads 2.3 (2.8×, in flight 3.2). Transfer time 4.18 → 5.35 µs, post 0.002 → 0.68 µs. 4 threads × batch 16 reaches 11.23 GB/s.

## Startup and registration

Gap from the peer's agent appearing to this side's memory registration (initiator DRAM):

| Buffer | 4 KiB pages | glibc THP (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) | hugetlbfs |
|---|---|---|---|
| 1 GiB | 0.6 s | 0.2 s | 0.13 s |
| 8 GiB | 4.1 s | 0.8 s | 0.6 s |
| 16 GiB | 7.8 s | 1.5 s | 1.15 s |

Teardown with 4 KiB pages also grows (2.4 s at 16 GiB). Steady GB/s is ~1% lower with 4 KiB pages at 8-16 GiB. VRAM registration on the target takes 0.2-0.7 s at any size. Registration holds the agent lock, so registering while transferring stalls transfers (nixl#2861).

## Telemetry quirks

- Initiator-only byte counters for one-sided operations; target shows only registration.
- Keep scraping until both sides exit so late samples are not cut off.
- Default telemetry buffer (4096 events) dropped 11-14 thousand events per short run at ~200k requests/s — raise `NIXL_TELEMETRY_BUFFER_SIZE`.
- Histogram buckets: 10, 25, 50, 100, 250, ... µs.
- An initiator that waits for its peer shows a long `seen_s` → `registered_s` gap that is not slow startup (pattern 11); measure from the peer's `seen_s`.

## Known issues (check state before citing)

| Issue | Relevance |
|---|---|
| [nixl#813](https://github.com/ai-dynamo/nixl/issues/813) | Threads on one agent do not scale (agent lock) |
| [nixl#1320](https://github.com/ai-dynamo/nixl/issues/1320) | Progress thread (`enable_pt`) adds overhead at small messages |
| [nixl#1021](https://github.com/ai-dynamo/nixl/issues/1021), [nixl#1598](https://github.com/ai-dynamo/nixl/issues/1598) | "nixlbench much slower than raw UCX" = queue-depth mismatch |
| [nixl#2861](https://github.com/ai-dynamo/nixl/issues/2861) | Transfers stall while another thread registers memory |
| [nixl#201](https://github.com/ai-dynamo/nixl/issues/201) | RoCE needs an explicit `UCX_IB_GID_INDEX` |
| [ucx#11121](https://github.com/openucx/ucx/issues/11121) | GPUDirect not used when GPU and RoCE NIC are on different NUMA nodes |
| [ucx#11048](https://github.com/openucx/ucx/issues/11048) | GPU RDMA not working with RoCE via PHB (NIC advertises only host memory) |
| [ucx#6264](https://github.com/openucx/ucx/issues/6264) | `ibv_reg_mr` ENOMEM with many registrations |
| [ucx#9485](https://github.com/openucx/ucx/issues/9485), [ucx#6985](https://github.com/openucx/ucx/issues/6985) | Huge-page registration failures |
