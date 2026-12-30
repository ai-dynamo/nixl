# NIXL EP

Use `ElasticBuffer` for wide expert parallelism. For attention–FFN disaggregation
(AFD), use `AFDAttentionBuffer` on Attention ranks and `AFDFFNBuffer` on FFN ranks.
All three support BF16/FP8/NVFP4 dispatch and BF16 combine using a fixed launch
grid. Direct and hybrid modes share one
kernel family. Kernels read the mode and membership from a device topology descriptor. The
NIXL/UCX transport supports planned membership changes between
completed dispatch/combine pairs, including replay of retained CUDA graphs.

## Quick start

### Requirements

- Hopper (SM90) or newer GPUs with the required TMA instructions.
- PyTorch 2.14 or newer, with a matching Python and CUDA installation.
  Wheels must include an EP extension matching the installed PyTorch major/minor version.
- CUDA 13.0 or newer toolkit with `nvcc` and `cuobjdump` on JIT hosts, including
  wheel installations, supporting the target GPU and the selected NIXL/UCX builds.
- NIXL and UCX builds with the GPU device API, CUDA IPC, and GPU notification
  support (`ucp_device_put_with_notif` and `ucp_device_read_notif`)
  ([UCX notification API](https://github.com/openucx/ucx/pull/12557)).
- For `max_num_scaleout_ranks > 1`, use a GDA-enabled UCX build.
  Build NIXL and its plugin against that UCX installation and use the same build at runtime.
  The JIT needs its matching device headers and `infiniband/mlx5dv.h` from rdma-core or OFED.
  Each worker’s local and remote memory views must expose one device lane for inter-domain transfers.
- NVLink within scale-up domains and RDMA between domains.
- `nvidia-ml-py>=13.580.65` for NVLink domain discovery during peer connection.
  The wheel builder adds this dependency automatically. For EP wheels built directly
  with pip or uv, prepare the metadata with `contrib/tomlutil.py` using `--build-nixl-ep-runtime true`.
  For a native Meson install, install the dependency separately.

### Installation

Configure Meson from the NIXL repository root with `build_nixl_ep_runtime` enabled and
`ucx_path` pointing to the UCX installation, then compile and install the build.
Set `CUDA_HOME` to the toolkit installation directory to select which toolkit the JIT uses.

`nixl_cuda_arch_list` selects extension targets (for example `100` for
B200/GB200); communication kernels are JIT-compiled for the running GPU.
Formatting uses NIXL's Abseil dependency.
`build_nixl_ep` separately enables the `nixl_ep` example. Both Meson options default
to false. The wheel and container builders accept `--build-nixl-ep-runtime` for this
runtime. The wheel builder can include both implementations in one CUDA 13 wheel by
also enabling `--build-nixl-ep`. Its `--torch-versions` option selects the Torch versions to include.

The public import is `nixl.runtime.ep`, routed through the selected NIXL CUDA
backend wheel. For a Meson installation, put its Python site-packages and
`src/bindings/python/nixl-meta` on `PYTHONPATH`; installed wheels handle this.
NIXL's wheel builder includes the matching Torch-versioned extension and
NIXL/UCX device headers. The JIT uses those packaged headers directly.

Runtime settings use `NIXL_EP_*`; compiler macros retain `EP_*`. Set
`NIXL_EP_NUM_TOPK_IDX_BITS` to 32 or 64 when building to choose the routing-index
width. The JIT uses the extension's compiled width; this setting has no
effect at runtime.

EP's UCX backend defaults `UD_LINGER_TIMEOUT` to `1s` to avoid matching a
replacement process to a stale wire-up endpoint, without changing the process
environment. Explicit `NIXL_UCX_UD_LINGER_TIMEOUT` or `UCX_UD_LINGER_TIMEOUT`
settings override this default; the NIXL-prefixed setting takes precedence.

Set `num_channels` on any buffer to choose the GPU RDMA channels per peer.
Use the same value on every rank, including replacement ranks. The constructor
value (default 64) overrides both `NIXL_UCX_RC_GDA_NUM_CHANNELS` and
`UCX_RC_GDA_NUM_CHANNELS`. Hybrid-capable buffers take 2–64 channels and
reserve channel 0 for control traffic. UCX pools channels by default.
Replacement peers start polling at logical index zero even when UCX reuses a receive CQ.
Direct-only buffers accept 1–64 channels.
Buffers with `max_num_scaleout_ranks == 1` omit the local RDMA source view and
default to excluding UCX's `rc_gda` transport, avoiding GPU RDMA queue allocations.
NVLink mappings and CPU connection setup, including CPU-managed RDMA, remain available.
Explicit `NIXL_UCX_TLS` or `UCX_TLS` settings in `ucx.conf` or the environment
take precedence. To retain the queue-memory saving, select transports that exclude `rc_gda`.

### Wide EP dispatch and combine

BF16 combine requires `hidden` divisible by 256, including pairs that use
FP8 or NVFP4 dispatch.

Construct an `ElasticBuffer` per GPU with its stable world rank,
maximum topology dimensions, workload capacities
and a shared `torch.distributed.Store`. Connect peers with `connect_ranks`, then
activate membership with `set_active_ranks`.

Pass `dispatch` BF16 token rows shaped `[tokens, hidden]`, routing indices of type
`nixl.runtime.ep.topk_idx_t` shaped `[tokens, topk]`, and optional float32 routing
weights of the same shape. Run local experts on the received rows, then pass their
BF16 output and the dispatch handle to `combine`. When using explicit destruction,
call `destroy` locally after the drain and rendezvous described below, once peers
will no longer access this buffer. Other ranks need not destroy their buffers.

Construction does not use the Python Store or wait for peers. Peer connection exchanges
metadata; activation selects the participating ranks. Communication is
collective over the committed active world.
When `async_with_compute_stream` is enabled, wait on the returned event
before consuming the result. Deterministic sorting is supported only in eager
execution. Disable `do_cpu_sync` for graph capture;
receive tensors then have maximum capacity, with actual counts in the
handle. See the `ElasticBuffer` method docstrings for expanded layouts and
FP8 scale-factor inputs.

Direct combine can send into separate receive storage when every active rank has
at most 256 input tokens. A single-domain buffer sizes this storage for the
configured hidden width and top-k. Calls that exceed it use shared storage.
Buffers sized for multiple domains reuse space reserved for hybrid communication.

Compact, nondeterministic dispatch uses zero copy in direct mode when every rank
has more than 1024 tokens, alignment 1 and row-major scales. One registered output
slot is reserved by default. Set `num_zero_copy_slots=2` and pass a different
`zero_copy_slot` to each dispatch to retain two batches' outputs, or set the
slot count to zero to disable zero copy. Finish all readers, including combine, before reusing a slot or
destroying the buffer. Large eligible calls borrow the same slot during hybrid
fallback, allowing retained graphs to switch modes.

## Attention–FFN exchange

Choose the buffer class for the local rank. Use the same class for construction
and `get_buffer_size_hint()`.

| Endpoint | Python class | Required rank limit | Operations |
| --- | --- | --- | --- |
| Attention | `ep.AFDAttentionBuffer` | `max_ffn_ranks` | `dispatch_send`, `combine_recv` |
| FFN | `ep.AFDFFNBuffer` | `max_attention_ranks` | `dispatch_recv`, `combine_send` |

When migrating from `ep.ElasticBuffer(..., role=...)`, select the class above
and omit `role` and `num_zero_copy_slots`. Only FFNs accept `deterministic` to
sort received tokens. Replace `use_fp8_dispatch=True` with `dispatch_format="fp8"`.
If you already specify `afd_dispatch_format`, rename it to `dispatch_format`
and remove `use_fp8_dispatch`.

Direct AFD serves Attention and FFN ranks within one NVLink domain. All ranks
must agree on the hidden size, top-k, expert slots per FFN, dispatch format,
weight mode, reduction setting and maximum token capacity. Call `connect_ranks`
with every participating peer in the same round. `set_active_ranks` activates
the connected role roster. For `E = num_experts_per_rank`, the AFD expert ID is
`ffn_ordinal * E + local_expert_idx`, where FFNs are numbered in ascending
world-rank order starting at zero. Map model experts to these slots before dispatch.

Activation checks that the FFN count times `E` fits the 2,048 outgoing expert
counters. Direct AFD also needs one incoming row of `E` counters per Attention
sender on each FFN, with a separate limit of 2,048. For example, 64 Attention
ranks and 8 FFNs with 32 slots each use 256 outgoing and 2,048 incoming counters.
Hybrid AFD aggregates counts through relays. Each domain's physical row must
fit 2,048 expert counters, so its scale-up width times `E` also has to fit.
That width includes Attention positions and any gaps in the active mask.

Both the constructor and `get_buffer_size_hint()` require the maximum number
of ranks of the opposite role. Pass this limit by name or positionally after
`max_num_scaleup_ranks`. It must be an integer from 1 to the maximum world
size minus one. Use the same limit, `dispatch_format` and
`allow_multiple_reduction` for construction and sizing.

For example, with one Attention rank and seven FFNs, use
`ep.AFDAttentionBuffer(max_ffn_ranks=7, **config)` on Attention and
`ep.AFDFFNBuffer(max_attention_ranks=1, **config)` on each FFN. Query the FFN
allocation with `ep.AFDFFNBuffer.get_buffer_size_hint(max_attention_ranks=1, **sizing)`.

For direct-only buffers (`max_num_scaleout_ranks=1`), each FFN reserves dispatch
space for `max_attention_ranks` senders. In the example above, passing 1 instead
of 7 reserves space for a single sender before alignment. Each Attention rank
reserves `min(max_ffn_ranks, num_topk)`
reply slots per token with multiple reduction enabled and `num_topk` otherwise.
For hybrid-capable buffers, the rank limit constrains membership while allocation
uses the declared topology, even when only one domain is active.

Attention ranks call `dispatch_send` with tokens and routes, then use its handle
in `output, event = buffer.combine_recv(handle)`. FFN ranks call `dispatch_recv`,
apply routing weights to their expert outputs, and return BF16 replies with `combine_send`.

Set `with_weights` on both AFD constructors. Direct and hybrid `connect_ranks`
reject mismatched settings before connecting peers. The mode stays fixed for
the buffer's lifetime. It does not affect `get_buffer_size_hint()`.

- With `with_weights=True`, pass a contiguous FP32 `topk_weights` tensor of
  shape `[num_tokens, num_topk]` to every `dispatch_send`. An idle sender passes
  an empty `[0, num_topk]` tensor. Supply explicit ones for unit weights.
  `dispatch_recv()` returns the routing weights as its third result.
- With the default `with_weights=False`, omit `topk_weights` or pass `None`.
  The third result of `dispatch_recv()` is `None`.

Missing or unexpected weights raise `ValueError` on Attention before dispatch
launches. If you previously set `with_weights` on `dispatch_recv`, move it to
both constructors.

To reuse output storage, call `buffer.combine_recv(handle, out=destination)`.
Supply a contiguous, 16-byte-aligned BF16 tensor on the same GPU as `handle.topk_idx`.
Its shape is `[num_tokens, hidden]` in the original Attention token order, even for
expanded dispatch. With asynchronous combine, wait on the event before reading or reusing it.

In direct AFD, dispatch writes to FFNs and combine writes to Attention ranks.
The first combine immediately following dispatch can skip READY at any batch
size. Consecutive combines and intervening barriers restore the handshake.

The directional calls support the same stream and event controls as regular EP.
Use `previous_event_before_epilogue` on receive calls. Only FFNs set
`expert_alignment` in `dispatch_recv`. It aligns per-expert counts in both
layouts and pads the received rows in expanded mode. FFNs can also accumulate
per-expert counts and zero expanded padding.

Keep one exchange outstanding per buffer in both direct and hybrid modes.
Submit the current exchange's combine before the next dispatch on each rank.
Reversing this order can stall the communication stream until timeout.

Use the same token bucket on every endpoint in a round. It controls the transport
row stride, source token IDs, and receive allocation, and defaults to the
configured capacity.

Choose `do_expand` per exchange to match the FFN layout. Use the same value in
`dispatch_send` and `dispatch_recv` on all ranks. Each rank saves its own
setting in the dispatch handle. For example,
with `allow_multiple_reduction=False`, a token routed to two experts on one FFN
rank gets one subtotal in compact mode or two separate replies in expanded mode.
If the FFN sends two replies and Attention expects one, Attention skips the
second contribution. In the reverse case, Attention can read an unwritten slot.
The default `allow_multiple_reduction=True` can hide a mismatch by summing
expert replies before they reach Attention.

Set the same `dispatch_format` on every endpoint. Supported values are
`bf16` (default), `fp8` (FP32 block-128 scales), `fp8_ue8m0` (four packed scale bytes per
int32), `fp8_unscaled`, and `nvfp4` (packed e2m1 codes with e4m3 block-16 scales).
Quantized formats automatically select the smaller dispatch capacity.
Replies always use BF16.

### Hybrid Attention–FFN exchange

For hybrid AFD, size the buffer for all participating NVLink domains and
connect and activate the complete role roster. AFD uses the same-position
RDMA forwarding path from hybrid EP. All ranks use the same token bucket per
exchange and share the dispatch format. The four directional calls use the same
API as direct AFD. Before native connection, hybrid AFD checks that all ranks
use the same launch SM count and derive the same dispatch channel count.
Different GPUs can satisfy this requirement. The channel count depends on
the wire format, available shared memory and compute overlap preference.

Both hybrid roles reserve space for forwarding over RDMA and NVLink. FFNs also
reserve the dispatch token inbox. Attention ranks reserve dispatch send staging
and the final combine inbox. Each role uses one registration with separate receive
and send regions. Each region fits the larger of its dispatch and combine needs.
This lets NVLink peers deliver new tokens while the NIC is still reading the
previous replies. The FFN allocation can equal the regular EP allocation.

## Topology and graph replay

The membership changes described here apply to `ElasticBuffer`. Both AFD classes
keep their roster fixed after activation, including during graph replay.

Constructor `num_launch_sms` fixes the main dispatch/combine block count for
this buffer (default 24; even, from 2 through 64, matching across peers).
All blocks participate; the count does not change with membership or dispatch
inputs. The topology descriptor selects the active ranks and communication
mode, so captured graphs can reuse the fixed grid through shrink/expansion.
Topology changes are collective, between completed pairs, with updates and
replay ordered on the same stream or through explicit event dependencies.
Python handle fields and tensor shapes still describe capture-time metadata.

Dispatch/combine support a single active GPU. The calling rank must be active,
checked before launch and again inside the kernels for graph replay.
The required positive `num_experts_per_rank` fixes the physical routing
slot capacity per GPU at construction; peers, including joiners, must agree on it.
Choose it for the largest per-GPU expert placement across all intended
topologies, including shrink, rather than just the initial placement.
Local expert metadata and `cumulative_local_expert_recv_stats` retain that
fixed length through shrink/expand. Without a CPU sync, received token
storage covers the declared maximum world, including expanded outputs and
alignment padding, so one captured graph can reuse those allocations.

The model's logical expert count is separate from these physical slots.
Unused slots may remain unrouted; the transport does not replicate experts
or create weights. The caller owns the mapping from logical experts to
physical slots and supplies the corresponding routing weights.

For S = `num_experts_per_rank` slots per GPU, the public expert ID is
`world_rank * S + local_expert_idx`, where `0 <= local_expert_idx < S`.
IDs range from zero through `max_num_scaleout_ranks * max_num_scaleup_ranks * S - 1`.
Slot `e` belongs to world rank `e // S`. Caller-assigned rank IDs do not encode
physical topology. IDs stay fixed across membership and
extent changes, including graph replay; holes are not packed away. `-1` means
no selection, and selections owned by inactive ranks are dropped. The caller
does not renumber IDs solely because an extent changes, but still owns logical
expert placement and routing weights. Internal source metadata continues to
use committed-extent rank encoding.

`connect_ranks` prepares peer views; `set_active_ranks` validates and activates
the requested membership and prepared views. `disconnect_ranks` excludes departing
peers from an active caller's membership and retires their connections in one update;
the remaining ranks must still form a product of domains and positions. An inactive
caller only retires connections, preserving its membership descriptor.
An empty disconnect does nothing.
Size the buffer for its maximum world at construction. Active ranks form a
product of active domains and positions within those domains. New-peer
connections may run while the committed graph replays. Activation and peer
retirement run outside graph capture. Use one CUDA device per process. Serialize control operations
on each buffer and select that device in any background setup thread. Before
activation, peer retirement or destruction, every old-world rank must finish
queued CUDA work, call `barrier` with `with_cpu_sync` enabled to drain the
transport, and complete a host rendezvous before any peer departs. Joining
ranks construct their buffers independently, then call `connect_ranks` with
their peers' stable world IDs. Mid-launch rank failure and transport recovery
are unsupported.

An idle joiner can warm up and capture dispatch/combine on its own GPU before
connecting peers, then reuse the graph after coordinated activation of the new
world. Construction precompiles the barrier without launching it.

`connect_ranks` exchanges agent names, region descriptors and NIXL transport metadata through the supplied Store,
publishing under `NIXL_EP/<world_rank>` and deleting it after the requested peers
have read it and native preparation finishes. Already-connected peers are ignored;
if no new peers remain, the call does nothing. Complete each join across the group
before starting another, or prepare all joiners together in one coordinated round.
See `connect_ranks` and `disconnect_ranks` for peer participation and retirement requirements.
World IDs must be unique within the Store, and
all participants must finish an exchange before reusing its keys.
Restrict access to the supplied Python Store to trusted participants; peer
records are deserialized using `pickle`.
It also exchanges GPU discovery records and agrees on private domain/position mappings.
Mappings of connected ranks are preserved. Ranks that retire all peer connections
may receive new internal coordinates on reconnection. Prepared mappings become
live only on activation.

NIXL's metadata manager cannot reuse the supplied Python Store, so EP carries the
transport metadata in the same exchange instead; no separate metadata server
configuration is required. Native metadata export and connection preparation
release the GIL, allowing another Python thread to replay the active graph.

Failed connection preparation restores local prepared state and preserves the serving world.
Before retrying, finish the failed round on every participant and retire any new connections
that succeeded, following the drain and rendezvous requirements above. Never activate a failed round.
If local rollback cannot clean up the new endpoints, recreate the buffer before further membership changes;
the committed world may continue serving.
Invalid inputs and mapping refusals before peer retirement preserve active views.
Failures after peer retirement or view activation terminate the process; restart
it instead of attempting recovery.

## API changes from upstream V2

- Import `nixl.runtime.ep`. The component has no separate `__version__`;
  its release version is the installed NIXL distribution version.
  Root exports are `ElasticBuffer`, `AFDAttentionBuffer`, `AFDFFNBuffer`, `EPHandle`,
  `EventHandle`, `EventOverlap` and `topk_idx_t`. Wildcard imports exclude initialization helpers.

- This fork exposes V2 dispatch/combine only. Legacy `Buffer`/`Config`,
  NVSHMEM, Engram, PP, AGRS and CPU-segment APIs are removed.
- Construction takes a stable `world_rank` and both maximum world dimensions;
  it creates only that rank's local buffer. Connect peers explicitly, then activate
  the intended world with `set_active_ranks`.
  The Python Store is required at construction; `store` and subsequent constructor
  options are keyword-only. Construction saves the Store without accessing it.
- Required positive constructor argument `num_experts_per_rank` fixes physical routing slots
  per GPU. `num_experts` is removed from `dispatch`,
  `EPHandle`, and native dispatch/combine; slot
  IDs span the declared maximum world. The cached `dispatch` path accepting a `handle` is
  removed, along with `allow_hybrid_mode`, the buffer's `group` and alignment
  exports.
- Constructor `num_bytes` is removed. Allocation is calculated from the workload
  settings and maximum world dimensions; positive `num_max_tokens_per_rank` and
  `hidden` are required constructor arguments.
  `get_buffer_size_hint` uses explicit maxima for local memory planning, and `buffer.num_bytes`
  reports the communication allocation excluding workspace.
- Constructor and size-hint `num_topk` are required integers from 1 through 32 for buffer sizing;
  pass `32` to reserve maximum top-k capacity. Dispatch uses the width of `topk_idx`.
- `combine` takes no top-k weights and returns `(combined_x, event)`.
  Upstream used the optional weight return for routing-weight gradients in
  dispatch backward; this fork omits that path. It is independent of cached
  dispatch, which upstream used for combine backward.
- Dispatch and combine have no `num_sms` argument. Constructor `num_launch_sms`
  fixes the block count for the buffer's lifetime. There is no separate active
  SM count or automatic estimator. Communicator, QP and service-level arguments are removed.
- For wide EP, enabling `use_fp8_dispatch` in the `ElasticBuffer` constructor
  and size hint reserves smaller FP8 dispatch capacity. Peers must use matching
  capacity settings. These buffers accept FP8/NVFP4 and reject BF16 dispatch.
  Default BF16-capacity buffers
  accept all three wire formats, selected by dispatch input tensors.
- Active and connected world-rank queries replace static domain
  attributes/accessors; topology helpers are internal. `get_physical_domain_size` and the
  `sequential` argument of `barrier` are removed.
- `get_theoretical_num_sms` is removed. `EPHandle.deterministic_sort` uses the
  handle's channel list instead of accepting a separate one. The constant-true private
  `_C.is_sm90_compiled` query is removed.

## NVFP4 dispatch

Construct the buffer with the model's logical `hidden`. Pass `dispatch`
an already quantized `(codes, scales)` tuple: contiguous uint8 codes shaped
`[tokens, hidden // 2]` and contiguous float8_e4m3fn or uint8 scales shaped
`[tokens, hidden // 16]`, with `hidden` divisible by 64. Scale storage offsets
must be divisible by four; clone unaligned scale slices before dispatch. Each code byte holds
two e2m1 values, with the even element in its low nibble. Dispatch returns
the codes unchanged and row-major float8_e4m3fn block scales. Combine remains
BF16 and requires the logical hidden size divisible by 256; use this stricter
alignment for a complete dispatch/combine pair.

Both `ElasticBuffer` capacity settings fit NVFP4. Enabling `use_fp8_dispatch`
reserves the smaller one. For both AFD classes, set `dispatch_format="nvfp4"`. Dispatch does
not quantize, apply scales, or transmit a global scale. The caller must
supply the consuming GEMM's global scale and any required scale swizzle;
using one shared GEMM scale requires inputs quantized with that same scale.
Column-major scale output is unsupported for NVFP4.

## Hybrid token completion

Across NVLink domains, dispatch includes the logical channel and receive slot in the
RDMA write's 32-bit immediate value. Combine attaches the original token index to
the last write from each contributing domain. Each receiver warp scans its peer's
shared completion queue with a private absolute cursor and consumes only its own
entries. Reading the last entry in either half of the queue returns credits to the NIC.
At the start of each hybrid dispatch or combine, one warp per channel advances the
starting index past the completions already consumed on each peer's queue.

For hybrid-capable buffers, EP sizes each peer's receive queues at construction from
`num_max_tokens_per_rank`, `num_launch_sms` and `num_channels`. Channel 0 is reserved
for control traffic. EP uses the maximum number of notifications any data channel
can receive from a peer in a single dispatch or combine. Each kernel sends at most
one notification per token to that peer. The entry barrier ensures that peers have
consumed the previous kernel's notifications before new sends begin.

UCX rounds the notification budget up to a power of two and allocates twice
that many entries in each receive queue and its completion queue. For example,
8,192 tokens per rank, 26 SMs and 64 channels require at most 316 notifications
per channel. EP requests 316 notifications and UCX allocates 1,024 entries
in each queue.

In both direct and hybrid modes, `dispatch` can lower `num_max_tokens_per_rank`
for a call but cannot exceed the constructor value.

## Tests

Run `tests/elastic/test_elastic_ep.py` from `runtime/ep` after installing the
package. Each invocation launches `--num-processes` workers once. Each assigned
worker uses one visible GPU. Workers that cannot claim a rank at launch exit
without initializing a GPU, even if a rank will become available in a later phase.
Use `--help` for workload, format and timing options.

`tests/elastic/test_elastic_ep.py` accepts an inline JSON plan or a
plan file through `--plan`. `--benchmark` reports dispatch, the gap before combine,
combine and end-to-end latency from the same pair. `--kineto` profiles the four
communication kernels in a pair. `--save-output` saves per-rank results
to the selected path. Payload byte counts exclude transport overhead and are
not per-NIC bandwidth measurements. `--dtype` selects BF16, FP8 or NVFP4
dispatch for checked and timed pairs, with matching buffer capacity.
Payload values and scales are checked byte for byte; combine stays BF16.

A worker may start before its rank first participates. For a two-to-four
expansion, CI launches all four workers at startup. Ranks 0 and 1 run the
first phase. Ranks 2 and 3 initialize and wait for expansion. A manual run
can also supply those two workers later in a separate invocation.

Each invocation takes the lowest available public rank IDs that still have work
in the plan. A worker exits when its rank leaves. If that rank will return, it
becomes available to a fresh invocation when the next phase opens, after the
old worker has exited. The new worker waits until the plan activates its rank.
Surviving workers retain their CUDA graphs. Each membership must form a product of
domains and positions. In every phase, active ranks run the full eager API
sweep and check graph replay with both the original and updated routing.

The runner defaults to one NVLink domain and reserves capacity through the
highest public rank ID anywhere in the plan, including gaps. For a multi-domain
run, supply both `--max-scaleout-ranks` (domains) and `--max-scaleup-ranks`
(positions per domain). Their product must exceed the highest public rank ID.
The runtime discovers actual peer connectivity when workers connect.

Omit `--master-ip` on the coordinator to start the Store. Give each joining
launcher the coordinator's reachable address, the same `--master-port`
(default 8361), and matching workload options. It reads the plan and join
phase from the Store. Concurrent launchers on the same node need separate
visible GPUs.

For example, to grow back onto a different node, start two workers on A
(the coordinator) and two on B. Let the plan shrink from
ranks 0–3 to ranks 0 and 1. After B exits, start two workers on C with B's
settings. They take ranks 2 and 3 for the final four-rank phase.

When generating a multi-domain plan, the runner probes the local GPUs to
determine how many positions in each domain are occupied.

## Phase profiling

Applications can set `NIXL_EP_ADAPTIVE_PROFILE` to 1 before importing NIXL EP
to record diagnostic timestamps. Dispatch and combine keep their existing arguments. Profiling
adds one buffer-owned timestamp table and a descriptor after the workspace
controls; existing control offsets and kernel signatures are unchanged.
Without the flag, timestamp recording is compiled out.

`buffer.read_profile()` returns named CPU tensors indexed by `[block, warp]`.
Each nonzero value is a device global-timer timestamp in nanoseconds; zero
means that warp did not reach the phase. The call synchronizes the device,
copies the samples, and completes their reset before returning. Discard
warm-up samples with one read, then read after each isolated pair or graph
replay. The method cannot run inside graph capture. Resetting between
replays also removes samples from blocks or roles that become inactive.

Pass `--profile` to each elastic test launcher to record and print timestamps
alongside the eager and graph-replay correctness checks.

`PROFILE` reports the first and last observed phase boundaries relative to
the earliest entry of that operation, in microseconds, plus the number of
writers. These are samples from different warps, not additive phase durations:

- Entry and barrier markers sample each participating warp. Dispatch count
  reduction/exchange markers sample block 0's notify warps; prefix markers
  sample its two prefix-sum warps.
- In direct mode, block 0 publishes READY at entry. A combine using separate receive
  storage skips READY for peers whose preceding dispatch has retired the previous
  reduction. Shared storage and consecutive combines use the entry handshake. The last
  `dispatch.final_barrier` and `combine.main_end`
  samples include the peer ARRIVED exchange; dispatch also includes the notify
  tail. Earlier samples can precede ARRIVED.
- `copy_ready` and `reduce_ready` follow the PDL dependency wait. Incremental
  combine can still wait for remote contributions inside the reduction body.
- `*_submitted` markers mean the role issued its work; they do not wait for
  asynchronous stores to complete. `combine.main_end` likewise does not imply
  remote readiness when incremental completion is active.

No per-token counters, profiling atomics or extra kernel barriers are added.
Instrumentation still changes execution, so use profiling to locate work and
waits, and use the uninstrumented `PERF` measurements for performance claims.

## Logging

Host diagnostics use `NIXL_LOG_LEVEL`; select `DEBUG` for EP and JIT details.
This replaces `NIXL_EP_BUFFER_DEBUG` and `NIXL_EP_JIT_PRINT_COMPILER_COMMAND`.
`NIXL_EP_JIT_DEBUG` still enables compiler line information and verbose PTXAS
output, and `NIXL_EP_JIT_PTXAS_VERBOSE` enables verbose PTXAS output alone;
viewing that output requires the `DEBUG` log level. GPU timeout and assertion
diagnostics continue to use CUDA device printing.

## JIT cache

The JIT cache defaults to `~/.nixl_ep_v2`; `NIXL_EP_JIT_CACHE_DIR` selects another
directory. NIXL and UCX dependency headers are not fingerprinted by the cache key.

Token capacity is a runtime kernel argument, so changing it between eager
calls or new captures reuses the compiled specialization. Each existing
graph retains the capacity supplied at capture. Compilation uses `cuobjdump`
once to store the kernel symbol with the CUBIN; cached loads read that symbol
file. Clear caches created before `kernel.symbol` was introduced, or select a
fresh cache directory when upgrading.

When changing NIXL or UCX builds between runs, including build configuration or
device-header changes, clear the existing cache or set `NIXL_EP_JIT_CACHE_DIR` to a
directory dedicated to the new dependency builds before starting the process.
This requirement also applies to persistent or shared caches across container
images.
