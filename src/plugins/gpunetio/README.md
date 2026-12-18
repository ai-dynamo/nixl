<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NIXL DOCA GPUNetIO Plugin

This plugin uses NVIDIA DOCA GPUNetIO library to enable GPUDirect Async Kernel-Initiated (GDAKI) network communications (a.k.a. GPU-driven communications) for NIXL as a backend.
In order to correctly enable and use this backend, please refer to the [DOCA GPUNetIO](https://docs.nvidia.com/doca/sdk/doca+gpunetio/index.html) programming guide to properly configure the system.

## Mode of operations

DOCA GPUNetIO backend enhances NIXL with GPU communications in "stream" mode. It means the backend provides an internal CUDA kernel to execute RDMA Write or RDMA Read to be launched on a CUDA stream.

There are two mode of operation:
- Stream attached: when a transfer request is created with `createXferRequest`, a CUDA stream is specified in the `extra_params.customParam` parameter. When postXfer is called, the backend will launch the CUDA kernel responsible for the RDMA Write or RDMA Read using the CUDA stream specified by the application.
- Stream pool: when a transfer request is created with `createXferRequest`, no CUDA stream is specified in the `extra_params.customParam` parameter. When postXfer is called, the backend will launch the CUDA kernel responsible for the RDMA Write or RDMA Read using a CUDA stream from an internal pool of streams created by the backend at setup time.

Stream attached mode is optimal when the application has a sequence of CUDA tasks enqueued on the GPU to process data so it can attach, on the same stream, a final RDMA Write CUDA kernel. This way, the CPU can asynchronously submit on a single CUDA stream both data processing and network communications.

Stream pool mode instead is when applications mostly wants to process data on the CPU but still wants to take the advange of GPU taking care of network communications in a parallel way (every CUDA communication kernel will be executed in parallel to others on a different stream).

## Input parameters

`progress_owners` selects 1–4 independent GPU progress owners (default 1).
A peer's data QPs and notification CQ remain with one owner, including striped
WRITE, while different peers can progress concurrently. Separate active masks
prevent a stale cross-owner slot snapshot from being treated as a new request.

`ordered_notifications=1` routes data through the existing notification RC QP
and may prepost a fenced SEND behind the data prefix. It still waits for both
data and SEND completion before reporting success and drains a preposted SEND
before releasing an errored request. The default is 0; this option currently
requires `data_qp_count=1`. Set both options at backend creation. The receiver
must call `getNotifs` regularly to replenish receive slots; if it stops, the
notification QP can exhaust its RNR retries and the sender reports an error.

Compact affine WRITE requires `data_qp_count=1` and uses the opt-in request parameter
`gpunetio_strided_write_v1=rows,item_size,local_stride,remote_stride`.
The compact request examples use the C++ `customParam` argument. The high-level
Python prepared-transfer API currently has no `customParam` argument.
Strides are in items. Each payload descriptor represents one affine run; the
last descriptor is an ordinary ordering marker. With the core and plugin from
this revision, `makeXferReq` automatically preserves adjacent runs and the marker
as separate descriptors for compact requests. Malformed compact geometry keeps
these boundaries and is rejected during backend preparation. For earlier builds
that support compact requests, set `nixl_opt_args_t::skipDescMerge = true` when
using `makeXferReq`. `createXferReq` already preserves the supplied descriptor
boundaries. Expanded spans must fit their registered MRs. See the manual
[PD replay](https://github.com/foraxe/nixl/tree/ace61d9a59be1519c2c31dea0eacb51215ea91a1/contrib/gpunetio_pd).

`strided_rows_per_wqe` sets how many rows a compact WRITE gathers into one WQE
when the remote rows are contiguous (`remote_stride` 1): an integer in [1, 14]
or `auto`. An omitted or empty value selects 14 when sparse completions are
available and the device reports at least 14 send SGEs; otherwise it selects 2.
Plugin defaults and direct backend creation use this same selection. An explicit
`2` keeps two rows. `auto` selects up to 14 rows, capped by the device's reported send SGE
limit; each transfer also respects the maximum transfer size. Set this option
at backend creation. The compact WRITE QP is configured for the effective
maximum SGE count, with its WR capacity adjusted to preserve the existing SQ
basic-block and CQ budgets. QP query and queue readback verify the configuration
and backing-memory capacity. An explicit value above the device SGE limit fails
initialization in sparse completion mode. The reported SGE limit screens the
default selection. QP creation provides the final maximum-WQE-size check. For
the default selection, an `INVALID_VALUE` result from the first peer's compact
QP creation triggers a two-row retry after successful cleanup of that QP.
The selected width is fixed before publishing the first peer. Explicit values
and `auto` report the original DOCA creation error; other errors and cleanup
failures also propagate. This setup has passed compilation with DOCA 3.5.0098
and 3.6.1007. Device validation used DOCA 3.6.1007. The NIC splits each WRITE
into MTU-size packets.

On SM90 and newer builds, the last data WQE in each slot requests a completion.
An ordered SEND requests its own completion. When the GPU runs kernels built for an older
architecture (A100, L40, or a build without SM90 code), every WQE asks for one and
compact WRITEs gather at most 2 rows; larger `strided_rows_per_wqe` values are
reduced to 2.

`lag_tx_policy=spread` requires DOCA 3.6.1007 or newer, LAG and INIT2 affinity
capabilities and at least two ports. It assigns peer base ports round-robin;
data/notification QPs use that base and striped WRITE QPs rotate across ports.
The public SDK setter and QP query run in INIT before traffic; failure or a
readback mismatch rejects setup. The default policy preserves SDK routing.
Native device GET QPs retain their current policy. Historical balanced-LAG
measurements remain tied to their recorded implementation and SDK version.

`data_qp_count` optionally selects 1–4 WRITE QPs per peer (default 1). Both peers
must use the same count. Counts above 1 retain a dedicated READ QP, stripe WRITE
chunks over one block per QP in a single kernel launch and require
`data_qp_count <= cuda_streams <= 4`.
Each block
posts its non-final chunks and publishes arrival without waiting for other
blocks. The last arriving block posts the final chunk. Requests share one
posting stream, avoiding cross-stream
events while potentially reducing overlap between requests. Attached CUDA
streams are supported for WRITE only with count 1. Peers keep the legacy OOB
format only with `data_qp_count=1` and `native_qp_count=0`; any other setting uses
a versioned QPN exchange.

DOCA GPUNetIO backend takes these input parameters:
- network_devices: network device to be used during the execution (e.g. mlx5_0). Current release supports only 1 network device.
- oob_interface: network interface to be used when exchanging control info during initiator/target connection. Optional parameter, not needed if the network device is set in Ethernet mode.
- oob_port: TCP port used to listen for OOB connection setup. It must be an integer in the inclusive range [1, 65535] and defaults to 6544. Set a distinct port for each GPUNETIO backend sharing a host network namespace.
- gid_index: RoCE GID table index, in [0, 255]. Defaults to 0; select the GID for the test fabric when a non-default index is required.
- gpu_devices: GPU CUDA ID to be used during the execution (e.g. 0). Current release supports only 1 GPU device.
- write_stripe: WRITE distribution across QPs: `slots` (default) or `bytes`. Byte balancing can help use multiple physical links with RoCE LAG.
- write_stripe_min_bytes: minimum bytes per WRITE QP in `bytes` mode (default `4194304`); must be positive.
- cuda_streams: how many CUDA streams the backend should create at setup time in the internal pool. Relevant only if the application wants to use the "stream pool" mode. It must be an integer in the inclusive range [1, 4]; if this parameter is not specified, default value is `DOCA_POST_STREAM_NUM` (4).
- native_qp_count: device GET QPs per peer, one per device channel, in [0, 32]. Defaults to 1 when NIXL is built with `-Dgpunetio_device_api=enabled`, otherwise 0. See [GPU-initiated GET](#gpu-initiated-get).

### GPU-initiated GET

Build with `-Dgpunetio_device_api=enabled` (DOCA 3.5 or newer). Every GPUNETIO
backend then supports GPU-initiated GET together with host transfer requests and
notifications: one agent, one backend and one memory registration serve both.
GET reads registered remote VRAM or Host memory into local VRAM of the backend's
GPU.

Device GET runs on its own QPs, which host transfers never use.
`native_qp_count=N` (0 to 32, default 1) creates N of them per peer, one per
device channel, next to the host data QPs (`data_qp_count`, 1 to 4) and the
notification QP. Both peers must configure the same `native_qp_count` and
`data_qp_count`; a mismatch fails the connection. With `native_qp_count=0` the
backend creates no device GET QPs and `prepMemView` returns
`NIXL_ERR_NOT_SUPPORTED`. Without the build option, 0 is the default and the only
accepted value.

Host transfers and device GET are not ordered with respect to each other:
synchronize between them before one reads data the other writes. A failed device
channel does not fail host transfers, and a failed host transfer does not fail
device channels. The resident progress kernel that serves host transfers and
notifications keeps running while device GET kernels run, so calls that wait for
the whole device do not return while the backend exists: `cudaDeviceSynchronize`,
`cudaFree` and `cudaFreeHost`, for example. Synchronize the streams that run the
GET kernels and free device memory with `cudaFreeAsync` instead. With lazy module
loading (`CUDA_MODULE_LOADING=LAZY`, the CUDA default), loading a module waits
the same way, and CUDA loads one when a kernel or variable in it is first used:
load the GET kernels before creating the backend, for example with
`cudaFuncGetAttributes`, or set `CUDA_MODULE_LOADING=EAGER`.

Device view storage uses CUDA stream-ordered allocation and requires CUDA
memory-pool support; set `native_qp_count=0` where it is missing.
Uploads and lane snapshots use an engine-private nonblocking stream. Callers must
finish their kernels and retire NIC work before releasing views or destroying the engine;
active or failed lanes retain their backing resources.
Destroying a backend unexports QPs and frees CUDA memory, which waits for every
kernel in the process. Meanwhile it pauses the progress kernels of the other
GPUNETIO backends in the process, after their posted transfers and notifications
finish, so backends sharing a GPU can be destroyed in any order. If those do not
finish within 10 seconds, the backend keeps its resources rather than hang. Stop
your own persistent kernels before destroying a backend. View preparation needs no
such device-wide wait.

Prepare local and remote views once, then select a channel per GET call with
`channel_id` in `[0, native_qp_count)`. GET uses the standard destination-first
signature and requires no caller scratch.

```cpp
// Device code; views were prepared with agent.prepMemView on the host.
nixl::gpu::xferStatusH status{};
auto rc = nixl::gpu::get({local_view, 0, 0}, {remote_view, 0, 0},
                          bytes, 0, nixl::gpu::flags::defer, &status);
// Check rc == NIXL_IN_PROG before using the accepted request.
while (rc == NIXL_IN_PROG) {
    rc = nixl::gpu::getXferStatus(status);
}
// Check rc == NIXL_SUCCESS before consuming data or reusing buffers.
```

GET and getXferStatus support THREAD, WARP and BLOCK
cooperation with one-dimensional blocks. WARP calls require all 32 lanes of a
full warp; BLOCK calls require every thread in the block. A collective call
requires matching arguments and a shared status handle when one is supplied.
GRID returns
`NIXL_ERR_NOT_SUPPORTED`. `getPtr` returns nullptr because an RDMA registration
does not provide a local mapping of remote memory. GPUNETIO PUT, atomicAdd and flush
return `NIXL_ERR_NOT_SUPPORTED` in this GET-only implementation.

GET validates the entire requested range before posting and splits transfers
above the SDK WQE limit into bounded chunks. A status covers the complete request.
A successful submission returns `NIXL_IN_PROG`. Its status pointer is optional.
Supply a status on the last GET in each channel's sequence and poll it to a
terminal result. Its successful FIFO completion also covers earlier statusless
GETs on that channel. A supplied status can be polled in any order and reused
once its request is final: retired by a status poll or on a failed channel;
reusing it earlier returns
`NIXL_ERR_REPOST_ACTIVE`. Until getXferStatus has returned a terminal result for
a status, polling it or passing it to `get` reads the state of the channel that
accepted the request, so the engine that owns the channel must still exist.
After that engine is torn down, reset the status (`xferStatusH{}`) before using
it again. Every CQE is checked in FIFO order, including those
from requests without a status. Completed requests stay complete if a later
request fails; the failed channel rejects new work until teardown.

`flags::defer` postpones doorbell publication until a nondeferred submission,
status poll, or queue-capacity pressure drives progress. Other flags are
rejected. Multiple producers may submit on the same channel; a per-channel lock
serializes queue reservation and completion checks, and contending callers spin
until it is released. When the channel queue is full, `get` waits under that
lock until completions free a slot. With an unresponsive peer this lasts until
the transport reports an error, and other GETs on the channel wait behind it.
Concurrent requests on different channels remain independent. A channel held by a backend readSession returns
`NIXL_ERR_NOT_ALLOWED` to standard calls until the session finishes.

getXferStatus acquires completed RDMA reads before reporting success.
The GET completion path checks every CQE, including requests without a status.
A nondeferred last GET publishes earlier deferred requests; polling its status
provides their completion boundary.

The backend-specific readSession extension retains its prepared-lane selector:
set `nixl_opt_args_t::customParam` to `"native_channel=N"` when preparing matching
local/remote views. Omitted/empty selects channel 0. This selector only affects
readSession; standard operations use their explicit channel argument. Rebuild
experimental scalar callers using `get(dst, src, bytes, channel, flags, status)`;
the earlier extra-scratch scalar overload has been removed. This GET-only
context uses device-view ABI 3, distinct from the earlier ABI 2 context layout.
Rebuild device consumers with the matching backend; layout IDs are checked for
exact equality.

Each pool channel has independent ownership, generations, SQ/CQ and FIFO
submission/completion tracking. Independent GETs may be in flight concurrently,
including on the same channel. Keep in-flight GET destination ranges disjoint.
Before consuming or reusing a destination, or issuing a GET that depends on its
data, wait for its status (or a later GET's status on the same channel) to return
`NIXL_SUCCESS`. Batch owners follow the readSession polling/retirement
contract below.

Device channels serve one peer per engine: the first remote view binds them to
its peer's device GET QPs, and remote views of other peers return
`NIXL_ERR_NOT_SUPPORTED`. Host transfers still reach every peer. Re-preparing a
bound channel does not reset its generation or credits. Views retain their MR pins while any channel is busy or failed, until safe teardown. A
mismatched pool size between peers is rejected, not silently resized.

The device GET QPNs follow the data QPNs in the versioned multi-QP connection
exchange. Peers with `data_qp_count=1` and `native_qp_count=0` keep the legacy
single-QPN format.

The experimental split-phase session also offers `acquireFifo()` and
`pollFifo(ticket)` for single-thread, ordered checks through the public DOCA
poll helper. `pollFifo` rejects out-of-order tickets and `retire` rejects a
range that has not been checked. Do not mix this mode with parallel `poll` in
one session. The default public-only profile does not reference the SDK
internal CQ helper; a non-FIFO session cannot reserve READs, and parallel
`poll()` returns `NIXL_ERR_NOT_SUPPORTED`. A non-FIFO `acquire()` can still be
used for lane qualification and then finished without reserving. To experiment with the unsupported private helper, define
`NIXL_GPUNETIO_PUBLIC_FIFO_ONLY=0` consistently in every CUDA consumer.
Applications must still retire successful reads, perform any required
consistency operation and keep all graph resources alive. The public FIFO mode has workload-dependent cost.

When combining GPUNETIO and UCX device code, include `<gpu/nixl_device.cuh>`
before any UCX device header. This selects the installed DOCA SDK before UCX's
bundled legacy headers, which reuse its include guards.

CUDA consumers define `NIXL_ENABLE_GPUNETIO_DEVICE_API=1` and include
`<gpu/nixl_device.cuh>` for scalar `get`, or
`<gpu/impl/gpunetio/device_gpunetio_batch.cuh>` for the backend-specific
`nixl::gpu::gpunetio::experimental::readSession`. Builds require DOCA 3.5 or newer;
hardware qualification uses DOCA 3.5. Its opt-in parallel batch completion path uses an internal SDK
helper; that path has no SDK compatibility guarantee. For batch reads, one CTA owns a session;
the caller must synchronize WQE builders, poll every completion, retire in FIFO
order, and keep the views, registrations and buffers alive until work retires.
When required, `postConsistency` also needs a registered disjoint scratch byte.
Standard GET checks the exported QP's `need_mcst` capability. When required, it
appends a one-byte DUMP using the registered GET destination and completes the
status only after both READ and DUMP CQEs have been checked. No caller scratch
buffer is needed; retain the destination until successful completion. The
experimental `readSession` path still requires `need_mcst=false` and returns
`NIXL_ERR_NOT_SUPPORTED` before posting otherwise. Hardware qualification of
MCST ordering requires a QP that actually reports `need_mcst=true`; forcing the
branch on an H20 only checks queue mechanics and buffer integrity.
An unsuccessful or abandoned operation must be failed and its resources kept
until the engine is safely torn down. For a standard GET example, see
`benchmark/nixlbench` with `--use_device_api --backend GPUNETIO --op_type READ`; add
`--device_api_mixed` to also post host READs through the same backend while the GETs run.

## Example

In directory `test/unit/plugins/doca` there is a sample named `nixl_gpunetio_stream_test.cu` where initiator and target exchange data through DOCA GPUNetIO backend.

NIXL bench also has the option to specify the DOCA GPUNetIO backend. An example command line to launch NIXL bench with GPU 0 andh 512 buffers per transfer can be:
```
 LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/path/to/gdrcopy/src:/opt/mellanox/doca NIXL_PLUGIN_DIR=/path/to/nixl/lib/x86_64-linux-gnu/plugins CUDA_MODULE_LOADING=EAGER ./nixlbench --etcd-endpoints http://etc_server_ip:2379 --backend=GPUNETIO --initiator_seg_type=VRAM --target_seg_type=DRAM --runtime_type=ETCD --gpunetio_device_list=0 --device_list=mlx5_0 --start_batch_size=512 --max_batch_size=512 --total_buffer_size=34359738368
```

## Caveats

### Descriptor size

One RDMA operation carries at most `DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE` (1 GiB), so a larger
descriptor is posted as several consecutive operations of at most 1 GiB each. A request holds at
most 32 x 512 operations; `prepXfer` rejects larger requests with `NIXL_ERR_INVALID_PARAM`.

### Notifications

Each peer has 4096 notification send buffers. A prepared request with a notification owns one
until the request is released, and `genNotif` holds one while it sends. When all of them are owned,
`prepXfer` and `genNotif` return `NIXL_ERR_BACKEND`.

### Comparing striped WRITE submission designs

For a matched comparison, build both versions with the same release toolchain
and DOCA SDK, then use one common core/NIXLBench executable and switch only
`NIXL_PLUGIN_DIR`. Use two GPUs with MPS off. Set `GPU`, `OOB_PORT`, `NIC`,
`IFACE`, `GID` and `ASIO_PORT` for your system; each worker gets a different GPU
and OOB port, but the same ASIO address/port and remaining options. Start the
first worker before the second:

```bash
CUDA_VISIBLE_DEVICES="$GPU" CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=8 \
nixlbench --runtime_type=ASIO --asio_address=127.0.0.1 --asio_port="$ASIO_PORT" \
  --backend=GPUNETIO --worker_type=nixl --device_list="$NIC" \
  --gpunetio_device_list=0 --gpunetio_oob_list="$IFACE" \
  --gpunetio_gid_index="$GID" --gpunetio_oob_port="$OOB_PORT" \
  --gpunetio_data_qp_count=4 --initiator_seg_type=VRAM --target_seg_type=VRAM \
  --op_type=WRITE --scheme=pairwise --mode=SG --num_threads=1 \
  --num_initiator_dev=1 --num_target_dev=1 --total_buffer_size=268435456 \
  --start_block_size=4096 --max_block_size=4096 \
  --start_batch_size=4096 --max_batch_size=4096 --pipeline_depth=1 \
  --num_iter=100 --warmup_iter=20 --large_blk_iter_ftr=1 --check_consistency=true
```

Repeat five fresh-worker pairs per version, alternating their order. Repeat with
`--pipeline_depth=4` to check request overlap and count1/depth1 as the default-path
control. Report Post/Prep times, Tx p99 and payload bandwidth separately. These
are component measurements, not serving latency or NIC-only latency.

### Peer-owned GPU memory and two-SGE WRITE

`gpu_devices` selects the communication GPU. In stream-pool mode, a VRAM
descriptor may name another visible GPU as its memory owner. Registration runs
under that owner's CUDA device; posting runs on the communication GPU and
restores the caller's device. Foreign VRAM uses legacy PeerDirect registration
(`ibv_reg_mr`, requiring compatible peer-memory support), rather than exporting
it with the communication GPU's DOCA handle. Synchronize producer writes before
posting, retain allocations and registrations until completion, and establish
receiver GPU visibility before consumption. Attached application streams are
not supported for peer-owned payloads. This is ordinary GPU memory, not VMM or
multicast-memory support.

Eligible consecutive WRITE descriptors with adjacent remote ranges and the same
remote key use one two-SGE WQE. Source addresses and local keys may differ; no
gather buffer is allocated. Non-adjacent or different-key ranges, zero lengths,
and pairs exceeding the SDK transfer limit keep the one-SGE path. The final
descriptor stays separate for arrival-marker ordering. READ, dense CQ signaling,
request completion and notification polling policies are unchanged.

For a component comparison, build main and this PR with the same supported
DOCA SDK and run the existing NIXLBench pairwise WRITE with fixed bytes,
descriptor count, pipeline depth and consistency checking, selecting one GPU
per worker. This measures WRITE pairing with owner-matching memory; it does not
by itself validate peer ownership or serving performance.

To run for performance (e.g. with NIXL bench) it's highly recommended to build NIXL with `buildtype=release`.
For debugging purposes, NIXL can be built with `buildtype=debug`.
