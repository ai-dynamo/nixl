/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <doca_gpunetio_dev_verbs_onesided.cuh>
#include <doca_gpunetio_dev_verbs_twosided.cuh>
#include <cuda.h>
#include <cuda/atomic>

#include "gpunetio_backend.h"
#include "gpunetio_completion.cuh"

#define ENABLE_DEBUG 0

__device__ uint32_t
nixl_gpunetio_dev_load_host_state(uint32_t &state) {
    return cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(state).load(
        cuda::std::memory_order_acquire);
}

__device__ void
nixl_gpunetio_dev_store_host_state(uint32_t &state, uint32_t value) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(state).store(
        value, cuda::std::memory_order_release);
}

// Progress loops end on EXIT, or on a host pause; they check it only between iterations, so a
// relaunched kernel resumes from the state in GPU memory.
__device__ bool
nixl_gpunetio_dev_keep_progressing(docaGpuState *gpu_state) {
    return (nixl_gpunetio_dev_load_host_state(gpu_state->control) & DOCA_GPU_EXIT) == 0U &&
        nixl_gpunetio_dev_load_host_state(gpu_state->pause) == 0U;
}

__device__ bool
nixl_gpunetio_dev_has_sq_credit(doca_gpu_dev_verbs_qp *qp, uint32_t count) {
    auto *cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
    const uint64_t reserved =
        doca_gpu_dev_verbs_atomic_read<uint64_t, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &qp->sq_rsvd_index);
    const uint64_t completed =
        doca_gpu_dev_verbs_atomic_read<uint64_t, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &cq->cqe_ci);
    return reserved + count <= completed + __ldg(&qp->sq_wqe_num);
}

__device__ void
nixl_gpunetio_dev_mark_failed(docaGpuState *gpu_state, docaHostState *host_state) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(gpu_state->control)
        .fetch_or(DOCA_GPU_ABORT, cuda::std::memory_order_release);
    nixl_gpunetio_dev_store_host_state(host_state->failed, 1U);
}

__device__ void
nixl_gpunetio_dev_finish_request(docaGpuState *gpu_state,
                                 docaHostState *host_state,
                                 uint32_t pos,
                                 uint32_t terminal,
                                 uint32_t owner) {
    auto *completion = &host_state->slot[pos];
    if (gpu_state->ownerCount > 1) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(gpu_state->ownerActive[owner])
            .fetch_and(~(1U << pos), cuda::std::memory_order_release);
    }
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(gpu_state->inflight)
        .fetch_and(~(1U << pos), cuda::std::memory_order_release);
    // Last publication: CPU may rearm/release the slot immediately afterwards.
    nixl_gpunetio_dev_store_host_state(*completion, terminal);
}

__device__ void
nixl_gpunetio_dev_fail_request(docaGpuState *gpu_state,
                               docaHostState *host_state,
                               uint32_t pos,
                               uint32_t owner) {
    nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
    nixl_gpunetio_dev_finish_request(gpu_state, host_state, pos, DOCA_XFER_STATE_ERROR, owner);
}

__device__ bool
nixl_gpunetio_dev_reserve_sq(doca_gpu_dev_verbs_qp *qp,
                             docaQpProgress *progress,
                             uint32_t count,
                             docaGpuState *gpu_state,
                             uint64_t *base_wqe_idx) {
    while (true) {
        doca_gpu_dev_verbs_lock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &progress->data_producer_lock);
        if (nixl_gpunetio_dev_load_host_state(gpu_state->control) != 0U) {
            doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                &progress->data_producer_lock);
            return false;
        }
        if (!nixl_gpunetio_dev_has_sq_credit(qp, count)) {
            doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                &progress->data_producer_lock);
            continue;
        }

        *base_wqe_idx =
            doca_gpu_dev_verbs_reserve_wq_slots<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                                DOCA_GPUNETIO_VERBS_QP_SQ>(
                qp, count, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
        doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &progress->data_producer_lock);
        return true;
    }
}

__device__ void
nixl_gpunetio_dev_publish_data(docaGpuState *gpu_state, uint32_t pos, uint32_t owner) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(gpu_state->inflight)
        .fetch_or(1U << pos, cuda::std::memory_order_release);
    if (gpu_state->ownerCount > 1) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(gpu_state->ownerActive[owner])
            .fetch_or(1U << pos, cuda::std::memory_order_release);
    }
}

__device__ inline bool
hasOrderedNotification(const docaSlotDesc &request) {
    return request.orderedNotif && request.has_notif_msg_idx != DOCA_NOTIF_NULL;
}

__device__ inline uint64_t
prepareOrderedNotification(docaSlotDesc &request, uint64_t last_data_wqe) {
    if (!hasOrderedNotification(request)) {
        return last_data_wqe;
    }
    const uint64_t index = last_data_wqe + 1;
    doca_gpu_dev_verbs_wqe_prepare_send(
        request.qp_notif,
        doca_gpu_dev_verbs_get_wqe_ptr(request.qp_notif, index),
        index,
        DOCA_GPUNETIO_MLX5_OPCODE_SEND,
        static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE |
                                                       MLX5_WQE_CTRL_FENCE),
        0,
        request.lbuf_notif,
        request.lkey_notif,
        request.msg_sz);
    request.notifWqe = index;
    request.dataFailed = false;
    return index;
}

__global__ void
kernel_read(doca_gpu_dev_verbs_qp *qp,
            struct docaSlotDesc *xferReqRing,
            docaGpuState *gpu_state,
            docaHostState *host_state,
            uint32_t pos,
            bool wait_for_completion) {
    uint64_t wqe_idx = 0;
    doca_gpu_dev_verbs_wqe *wqe_ptr;
    enum doca_gpu_dev_verbs_wqe_ctrl_flags cflag = DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE;
    uint32_t tot_wqe, idx = 0;
    __shared__ uint64_t base_wqe_idx;
    __shared__ uint64_t last_wqe_idx;
    __shared__ uint32_t reserved;

    // Warmup
    if (xferReqRing == nullptr) {
        return;
    }

    tot_wqe = xferReqRing[pos].num;

    if (threadIdx.x == 0) {
        const uint32_t count =
            tot_wqe + (qp->need_mcst ? 1 : 0) + hasOrderedNotification(xferReqRing[pos]);
        reserved = nixl_gpunetio_dev_reserve_sq(
            qp, xferReqRing[pos].qp_progress, count, gpu_state, &base_wqe_idx);
        if (reserved == 0U) {
            nixl_gpunetio_dev_fail_request(
                gpu_state, host_state, pos, xferReqRing[pos].qp_progress->owner);
        }
    }
    __syncthreads();
    if (reserved == 0U) {
        return;
    }

    for (idx = threadIdx.x; idx < tot_wqe; idx += blockDim.x) {
        wqe_idx = base_wqe_idx + idx;
        wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

        doca_gpu_dev_verbs_wqe_prepare_read(qp,
                                            wqe_ptr,
                                            wqe_idx,
                                            cflag,
                                            (uint64_t)(xferReqRing[pos].rbuf[idx]),
                                            xferReqRing[pos].rkey[idx],
                                            (uint64_t)(xferReqRing[pos].lbuf[idx]),
                                            xferReqRing[pos].lkey[idx],
                                            xferReqRing[pos].size[idx]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        last_wqe_idx = base_wqe_idx + tot_wqe - 1;
        if (qp->need_mcst == true) {
            ++last_wqe_idx;
            wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, last_wqe_idx);

            doca_gpu_dev_verbs_wqe_prepare_dump(qp,
                                                wqe_ptr,
                                                last_wqe_idx,
                                                DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                                (uint64_t)(xferReqRing[pos].lbuf[tot_wqe - 1]),
                                                xferReqRing[pos].lkey[tot_wqe - 1],
                                                1);
        }
        doca_gpu_dev_verbs_cq *const cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
        const uint64_t completion_wqe = last_wqe_idx;
        const uint64_t last_posted = prepareOrderedNotification(xferReqRing[pos], last_wqe_idx);
        doca_gpu_dev_verbs_mark_wqes_ready(qp, base_wqe_idx, last_posted);
        doca_gpu_dev_verbs_submit(qp, last_posted + 1);
        xferReqRing[pos].last_wqe = last_wqe_idx;
        nixl_gpunetio_dev_publish_data(gpu_state, pos, xferReqRing[pos].qp_progress->owner);
        if (wait_for_completion) {
            while (nixl_gpunetio_dev_load_host_state(gpu_state->control) == 0U &&
                   doca_gpu_dev_verbs_atomic_read<uint64_t,
                                                  DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                       &cq->cqe_ci) <= completion_wqe) {}
            if (doca_gpu_dev_verbs_atomic_read<uint64_t,
                                               DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                    &cq->cqe_ci) > completion_wqe) {
                doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
            }
        }
    }

#if ENABLE_DEBUG == 1
    if (threadIdx.x == 0) {
        printf(">>>>>>> CUDA rdma read kernel pos %d posted %d buffers from base_wqe_idx %ld\n",
               pos,
               xferReqRing[pos].num,
               base_wqe_idx);
    }
#endif
}

__global__ void
kernel_write_strided(docaSlotDesc *requests,
                     docaGpuState *gpu_state,
                     docaHostState *host_state,
                     uint32_t pos,
                     docaStridedWriteLaunch launch) {
    if (requests == nullptr) {
        return;
    }
    __shared__ uint64_t base_wqe_idx;
    __shared__ uint32_t reserved;
    const uint32_t group = launch.pairRows ? 2 : 1;
    const uint32_t per_run = (launch.rows + group - 1) / group;
    const uint32_t payload_wqes = per_run * launch.count;
    const uint32_t total = payload_wqes + (launch.tailSize != 0);

    if (threadIdx.x == 0) {
        reserved = nixl_gpunetio_dev_reserve_sq(requests[pos].qp_data,
                                                requests[pos].qp_progress,
                                                total + hasOrderedNotification(requests[pos]),
                                                gpu_state,
                                                &base_wqe_idx);
        if (reserved == 0U) {
            nixl_gpunetio_dev_fail_request(
                gpu_state, host_state, pos, requests[pos].qp_progress->owner);
        }
    }
    __syncthreads();
    if (reserved == 0U) {
        return;
    }

    const uint32_t index = threadIdx.x;
    if (index < total) {
        const uint64_t wqe_index = base_wqe_idx + index;
        auto *wqe = doca_gpu_dev_verbs_get_wqe_ptr(requests[pos].qp_data, wqe_index);
        constexpr auto flags = DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE;
        if (index < payload_wqes) {
            const auto &run = launch.runs[index / per_run];
            const uint32_t row = (index % per_run) * group;
            const uintptr_t local = run.localAddress + row * launch.localStrideBytes;
            const uintptr_t remote = run.remoteAddress + row * launch.remoteStrideBytes;
            if (launch.pairRows && row + 1 < launch.rows) {
                doca_gpu_dev_verbs_wqe_prepare_write(requests[pos].qp_data,
                                                     wqe,
                                                     wqe_index,
                                                     MLX5_OPCODE_RDMA_WRITE,
                                                     flags,
                                                     0,
                                                     remote,
                                                     run.remoteKey,
                                                     local,
                                                     run.localKey,
                                                     launch.itemSize,
                                                     local + launch.localStrideBytes,
                                                     run.localKey,
                                                     launch.itemSize);
            } else {
                doca_gpu_dev_verbs_wqe_prepare_write(requests[pos].qp_data,
                                                     wqe,
                                                     wqe_index,
                                                     MLX5_OPCODE_RDMA_WRITE,
                                                     flags,
                                                     0,
                                                     remote,
                                                     run.remoteKey,
                                                     local,
                                                     run.localKey,
                                                     launch.itemSize);
            }
        } else {
            doca_gpu_dev_verbs_wqe_prepare_write(requests[pos].qp_data,
                                                 wqe,
                                                 wqe_index,
                                                 MLX5_OPCODE_RDMA_WRITE,
                                                 flags,
                                                 0,
                                                 launch.tailRemote,
                                                 launch.tailRemoteKey,
                                                 launch.tailLocal,
                                                 launch.tailLocalKey,
                                                 launch.tailSize);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint64_t last_wqe_idx = base_wqe_idx + total - 1;
        const uint64_t last_posted = prepareOrderedNotification(requests[pos], last_wqe_idx);
        doca_gpu_dev_verbs_mark_wqes_ready(requests[pos].qp_data, base_wqe_idx, last_posted);
        doca_gpu_dev_verbs_submit(requests[pos].qp_data, last_posted + 1);
        requests[pos].last_wqe = last_wqe_idx;
        nixl_gpunetio_dev_publish_data(gpu_state, pos, requests[pos].qp_progress->owner);
    }
}

__device__ __forceinline__ void
nixl_gpunetio_dev_write_chunk(doca_gpu_dev_verbs_qp *qp,
                              struct docaSlotDesc *xferReqRing,
                              docaGpuState *gpu_state,
                              docaHostState *host_state,
                              uint32_t pos) {
    uint64_t wqe_idx = 0;
    doca_gpu_dev_verbs_wqe *wqe_ptr;
    enum doca_gpu_dev_verbs_wqe_ctrl_flags cflag = DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE;
    uint32_t tot_wqe, idx = 0;
    __shared__ uint64_t base_wqe_idx;
    __shared__ bool abort_write;

    // Warmup
    if (xferReqRing == nullptr) {
        return;
    }

    tot_wqe = xferReqRing[pos].num;

    if (threadIdx.x == 0) {
        abort_write =
            !nixl_gpunetio_dev_reserve_sq(qp,
                                          xferReqRing[pos].qp_progress,
                                          tot_wqe + hasOrderedNotification(xferReqRing[pos]),
                                          gpu_state,
                                          &base_wqe_idx);
        if (abort_write) {
            nixl_gpunetio_dev_fail_request(
                gpu_state, host_state, pos, xferReqRing[pos].qp_progress->owner);
        }
    }
    __syncthreads();
    if (abort_write) {
        return;
    }

    for (idx = threadIdx.x; idx < tot_wqe; idx += blockDim.x) {
        wqe_idx = base_wqe_idx + idx;
        wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

#if ENABLE_DEBUG == 1
        printf("prepare_write radd %lx rkey %x ladd %lx lkey %x size %ld\n",
               (uint64_t)(xferReqRing[pos].rbuf[idx]),
               xferReqRing[pos].rkey[idx],
               (uint64_t)(xferReqRing[pos].lbuf[idx]),
               xferReqRing[pos].lkey[idx],
               (uint64_t)xferReqRing[pos].size[idx]);
#endif
        if (xferReqRing[pos].has_two_sge && xferReqRing[pos].num_sge[idx] == 2) {
            doca_gpu_dev_verbs_wqe_prepare_write(qp,
                                                 wqe_ptr,
                                                 wqe_idx,
                                                 MLX5_OPCODE_RDMA_WRITE,
                                                 cflag,
                                                 0,
                                                 (uint64_t)xferReqRing[pos].rbuf[idx],
                                                 xferReqRing[pos].rkey[idx],
                                                 (uint64_t)xferReqRing[pos].lbuf[idx],
                                                 xferReqRing[pos].lkey[idx],
                                                 xferReqRing[pos].size[idx],
                                                 (uint64_t)xferReqRing[pos].lbuf2[idx],
                                                 xferReqRing[pos].lkey2[idx],
                                                 xferReqRing[pos].size2[idx]);
        } else {
            doca_gpu_dev_verbs_wqe_prepare_write(qp,
                                                 wqe_ptr,
                                                 wqe_idx,
                                                 MLX5_OPCODE_RDMA_WRITE,
                                                 cflag,
                                                 0,
                                                 (uint64_t)(xferReqRing[pos].rbuf[idx]),
                                                 xferReqRing[pos].rkey[idx],
                                                 (uint64_t)(xferReqRing[pos].lbuf[idx]),
                                                 xferReqRing[pos].lkey[idx],
                                                 xferReqRing[pos].size[idx]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint64_t last_wqe_idx = base_wqe_idx + tot_wqe - 1;
        const uint64_t last_posted = prepareOrderedNotification(xferReqRing[pos], last_wqe_idx);
        doca_gpu_dev_verbs_mark_wqes_ready(qp, base_wqe_idx, last_posted);
        doca_gpu_dev_verbs_submit(qp, last_posted + 1);
        xferReqRing[pos].last_wqe = last_wqe_idx;
        nixl_gpunetio_dev_publish_data(gpu_state, pos, xferReqRing[pos].qp_progress->owner);
    }

#if ENABLE_DEBUG == 1
    if (threadIdx.x == 0) {
        printf(">>>>>>> CUDA rdma write kernel pos %d posted %d buffers from base_wqe_idx %ld\n",
               pos,
               tot_wqe,
               base_wqe_idx);
    }
#endif
}

__global__ void
kernel_write(doca_gpu_dev_verbs_qp *qp,
             struct docaSlotDesc *xferReqRing,
             docaGpuState *gpu_state,
             docaHostState *host_state,
             uint32_t pos) {
    nixl_gpunetio_dev_write_chunk(qp, xferReqRing, gpu_state, host_state, pos);
}

__global__ void
kernel_write_striped(struct docaSlotDesc *xferReqRing,
                     docaGpuState *gpu_state,
                     docaHostState *host_state,
                     docaStripedWriteLaunch launch) {
    if (xferReqRing == nullptr) {
        return;
    }
    __shared__ bool final_owner;
    const uint32_t final_pos = launch.positions[launch.count - 1];

    for (uint32_t ordinal = 0; ordinal + 1 < launch.count; ++ordinal) {
        if (launch.owners[ordinal] != blockIdx.x) {
            continue;
        }
        const uint32_t pos = launch.positions[ordinal];
        nixl_gpunetio_dev_write_chunk(
            xferReqRing[pos].qp_data, xferReqRing, gpu_state, host_state, pos);
        // Reuse the helper's CTA-local state only after the posting lane finishes.
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        final_owner = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                          xferReqRing[final_pos].posting_ctas_done)
                          .fetch_add(1U, cuda::std::memory_order_acq_rel) == gridDim.x - 1;
    }
    __syncthreads();
    if (final_owner) {
        // The last arrival acquired every CTA's completed posting publications.
        nixl_gpunetio_dev_write_chunk(
            xferReqRing[final_pos].qp_data, xferReqRing, gpu_state, host_state, final_pos);
    }
}

__global__ void
kernel_progress(struct docaSlotDesc *xfer_req_ring,
                struct docaGpuState *gpu_state,
                struct docaNotif *notif_fill,
                struct docaNotif *notif_progress,
                struct docaNotif *notif_send_gpu,
                docaHostState *host_state,
                uint32_t progress_owners) {
    doca_gpu_dev_verbs_ticket_t out_ticket;

    // Warmup
    if (xfer_req_ring == nullptr) {
        return;
    }

    // Only the data scheduler uses a warp; notification blocks retain one worker.
    if (blockIdx.x >= progress_owners && threadIdx.x != 0) {
        return;
    }

    // Data QPs progress independently; notification SEND remains synchronous.
    if (blockIdx.x < progress_owners) {
        static_assert(DOCA_XFER_REQ_MAX == 32, "One warp owns the data request slots");
        const uint32_t pos = threadIdx.x;
        while (__all_sync(0xffffffffU, nixl_gpunetio_dev_keep_progressing(gpu_state))) {
            // Every polling lane acquires the descriptor's publication, including last_wqe.
            // A nonowner never sees this slot's old publication across CPU reuse.
            auto &owner_mask =
                progress_owners == 1 ? gpu_state->inflight : gpu_state->ownerActive[blockIdx.x];
            const uint32_t active =
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(owner_mask)
                    .load(cuda::std::memory_order_acquire);
            docaSlotDesc *request = &xfer_req_ring[pos];
            bool send_notification = false;
            if ((active & (1U << pos)) != 0U &&
                ((progress_owners == 1 ?
                      active :
                      cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(gpu_state->inflight)
                          .load(cuda::std::memory_order_acquire)) &
                 request->wait_completion_mask) == 0U) {
                const int poll_status =
                    nixl_gpunetio_dev_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                                     DOCA_GPUNETIO_VERBS_QP_SQ>(
                        doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_data), request->last_wqe);
                if (hasOrderedNotification(*request)) {
                    if (poll_status != 0 && poll_status != EBUSY) {
                        request->dataFailed = true;
                        nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                    }
                    if (poll_status != EBUSY) {
                        const int send_status = nixl_gpunetio_dev_poll_one_cq_at<
                            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                            DOCA_GPUNETIO_VERBS_QP_SQ>(
                            doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_notif), request->notifWqe);
                        if (send_status != EBUSY) {
                            if (request->dataFailed || send_status != 0) {
                                nixl_gpunetio_dev_fail_request(
                                    gpu_state, host_state, pos, blockIdx.x);
                            } else {
                                nixl_gpunetio_dev_finish_request(gpu_state,
                                                                 host_state,
                                                                 pos,
                                                                 DOCA_XFER_STATE_COMPLETE,
                                                                 blockIdx.x);
                            }
                        }
                    }
                } else if (poll_status == 0) {
                    if (request->wait_completion_mask != 0U &&
                        nixl_gpunetio_dev_load_host_state(gpu_state->control) != 0U) {
                        nixl_gpunetio_dev_fail_request(gpu_state, host_state, pos, blockIdx.x);
                    } else if (DOCA_GPUNETIO_VOLATILE(request->has_notif_msg_idx) !=
                               DOCA_NOTIF_NULL) {
                        send_notification = true;
                    } else {
                        nixl_gpunetio_dev_finish_request(
                            gpu_state, host_state, pos, DOCA_XFER_STATE_COMPLETE, blockIdx.x);
                    }
                } else if (poll_status != EBUSY) {
                    nixl_gpunetio_dev_fail_request(gpu_state, host_state, pos, blockIdx.x);
                }
            }

            // Keep the baseline's synchronous notification and shared-QP ordering.
            uint32_t senders = __ballot_sync(0xffffffffU, send_notification);
            while (senders != 0U) {
                if (pos == static_cast<uint32_t>(__ffs(senders) - 1)) {
#if ENABLE_DEBUG == 1
                    printf("Notif after completion at %d id %d sz %d\n",
                           pos,
                           DOCA_GPUNETIO_VOLATILE(request->has_notif_msg_idx),
                           (int)request->msg_sz);
#endif
                    doca_gpu_dev_verbs_send(
                        request->qp_notif,
                        doca_gpu_dev_verbs_addr{.addr = (uint64_t)(request->lbuf_notif),
                                                .key = request->lkey_notif},
                        request->msg_sz,
                        &out_ticket);
                    int notif_status;
                    do {
                        notif_status = nixl_gpunetio_dev_poll_one_cq_at<
                            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                            DOCA_GPUNETIO_VERBS_QP_SQ>(
                            doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_notif), out_ticket);
                    } while (notif_status == EBUSY &&
                             nixl_gpunetio_dev_load_host_state(gpu_state->control) == 0U);
                    if (notif_status != 0) {
                        nixl_gpunetio_dev_fail_request(gpu_state, host_state, pos, blockIdx.x);
                        printf("kernel_progress: notification CQ error %d wqe %ld\n",
                               notif_status,
                               out_ticket);
                    } else {
                        nixl_gpunetio_dev_finish_request(
                            gpu_state, host_state, pos, DOCA_XFER_STATE_COMPLETE, blockIdx.x);
                    }
#if ENABLE_DEBUG == 1
                    printf("Notif correctly sent %ld\n", out_ticket);
#endif
                }
                senders &= senders - 1;
            }
        }
    } // Block 0

    // Receive notif: fill recv in new queue and progress queue
    if (blockIdx.x == progress_owners) {
        while (nixl_gpunetio_dev_keep_progressing(gpu_state)) {
            // Check received notifications
            cuda::atomic_ref<doca_gpu_dev_verbs_qp *, cuda::thread_scope_system> mailbox(
                notif_progress->qp_gpu);
            if (auto *qp = mailbox.load(cuda::std::memory_order_acquire)) {
                const uint64_t posted =
                    doca_gpu_dev_verbs_atomic_read<uint64_t,
                                                   DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                        &qp->rq_wqe_pi);
                const uint32_t recycle =
                    notif_progress->consumed - uint32_t(posted - DOCA_MAX_NOTIF_INFLIGHT);
                if (posted < DOCA_MAX_NOTIF_INFLIGHT || recycle > DOCA_MAX_NOTIF_INFLIGHT) {
                    nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                    mailbox.store(nullptr, cuda::std::memory_order_release);
                    continue;
                }
                if (recycle != 0U) {
                    doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                              DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                              DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
                                              DOCA_GPUNETIO_VERBS_QP_RQ>(qp, posted + recycle);
                }
                // Each peer's notification QP has its own RQ CQ: poll that CQ's next CQE.
                doca_gpu_dev_verbs_cq *const cq_rq =
                    doca_gpu_dev_verbs_qp_get_cq_rq(notif_progress->qp_gpu);
                const uint64_t msg_last =
                    doca_gpu_dev_verbs_atomic_read<uint64_t,
                                                   DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                        &cq_rq->cqe_ci);
                int ret =
                    nixl_gpunetio_dev_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                                     DOCA_GPUNETIO_VERBS_QP_RQ>(cq_rq, msg_last);
                if (ret == 0) {
#if ENABLE_DEBUG == 1
                    printf("kernel received notification at %ld ret %d\n", msg_last, ret);
#endif

                    DOCA_GPUNETIO_VOLATILE(notif_progress->msg_num) = 1;

                    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
                    mailbox.store(nullptr, cuda::std::memory_order_release);
                } else {
#if ENABLE_DEBUG == 1
                    if (ret == EBUSY) {
                        printf("kernel received notification EBUSY at %ld ret %d\n", msg_last, ret);
                    } else {
                        printf("kernel notification CQ poll failed at %ld ret %d\n", msg_last, ret);
                    }
#endif
                    DOCA_GPUNETIO_VOLATILE(notif_progress->msg_num) = 0;
                    if (ret < 0) {
                        nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                    }
                    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
                    mailbox.store(nullptr, cuda::std::memory_order_release);
                }
            }

            if (DOCA_GPUNETIO_VOLATILE(notif_fill->qp_gpu) != nullptr) {
                for (int idx = 0; idx < DOCA_MAX_NOTIF_INFLIGHT; idx++) {
                    struct mlx5_wqe_data_seg *rwqe_ptr =
                        doca_gpu_dev_verbs_get_rwqe_ptr(notif_fill->qp_gpu, idx);
                    doca_gpu_dev_verbs_wqe_prepare_recv(
                        notif_fill->qp_gpu,
                        rwqe_ptr,
                        (uint64_t)(notif_fill->msg_buf + (notif_fill->msg_size * idx)),
                        notif_fill->msg_lkey,
                        notif_fill->msg_size);
                }

                doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                          DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                          DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
                                          DOCA_GPUNETIO_VERBS_QP_RQ>(notif_fill->qp_gpu,
                                                                     DOCA_MAX_NOTIF_INFLIGHT);

                DOCA_GPUNETIO_VOLATILE(notif_fill->qp_gpu) = nullptr;
            }
        }
    }

    // Send standalone notifications
    if (blockIdx.x == progress_owners + 1) {
        while (nixl_gpunetio_dev_keep_progressing(gpu_state)) {
            if (DOCA_GPUNETIO_VOLATILE(notif_send_gpu->qp_gpu) != nullptr) {
                if (notif_send_gpu->qpProgress != nullptr) {
                    uint64_t index = 0;
                    if (!nixl_gpunetio_dev_reserve_sq(notif_send_gpu->qp_gpu,
                                                      notif_send_gpu->qpProgress,
                                                      1,
                                                      gpu_state,
                                                      &index)) {
                        nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                        DOCA_GPUNETIO_VOLATILE(notif_send_gpu->qp_gpu) = nullptr;
                        continue;
                    }
                    doca_gpu_dev_verbs_wqe_prepare_send(
                        notif_send_gpu->qp_gpu,
                        doca_gpu_dev_verbs_get_wqe_ptr(notif_send_gpu->qp_gpu, index),
                        index,
                        DOCA_GPUNETIO_MLX5_OPCODE_SEND,
                        static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(
                            DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE | MLX5_WQE_CTRL_FENCE),
                        0,
                        notif_send_gpu->msg_buf,
                        notif_send_gpu->msg_lkey,
                        notif_send_gpu->msg_size);
                    doca_gpu_dev_verbs_mark_wqes_ready(notif_send_gpu->qp_gpu, index, index);
                    doca_gpu_dev_verbs_submit(notif_send_gpu->qp_gpu, index + 1);
                    out_ticket = index;
                } else {
                    doca_gpu_dev_verbs_send(
                        notif_send_gpu->qp_gpu,
                        doca_gpu_dev_verbs_addr{.addr = (uint64_t)notif_send_gpu->msg_buf,
                                                .key = notif_send_gpu->msg_lkey},
                        notif_send_gpu->msg_size,
                        &out_ticket);
                }
                int notif_status;
                do {
                    notif_status = nixl_gpunetio_dev_poll_one_cq_at<
                        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                        DOCA_GPUNETIO_VERBS_QP_SQ>(
                        doca_gpu_dev_verbs_qp_get_cq_sq(notif_send_gpu->qp_gpu), out_ticket);
                } while (notif_status == EBUSY &&
                         nixl_gpunetio_dev_load_host_state(gpu_state->control) == 0U);
                if (notif_status != 0) {
                    nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                    printf("kernel_progress: standalone notification CQ error %d wqe %ld\n",
                           notif_status,
                           out_ticket);
                }
#if ENABLE_DEBUG == 1
                if (notif_status == 0) {
                    printf("Notif correctly sent %ld addr %lx msg_lkey %x qp %p size %d\n",
                           out_ticket,
                           notif_send_gpu->msg_buf,
                           notif_send_gpu->msg_lkey,
                           (void *)notif_send_gpu->qp_gpu,
                           (int)notif_send_gpu->msg_size);
                }
#endif
                DOCA_GPUNETIO_VOLATILE(notif_send_gpu->qp_gpu) = nullptr;
            }
        }
    }
}

doca_error_t
doca_kernel_write(cudaStream_t stream,
                  doca_gpu_dev_verbs_qp *qp,
                  struct docaSlotDesc *xferReqRing,
                  struct docaGpuState *gpu_state,
                  docaHostState *host_state,
                  uint32_t pos) {
    cudaError_t result = cudaSuccess;

    /* Check no previous CUDA errors */
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    kernel_write<<<1, DOCA_XFER_REQ_SIZE, 0, stream>>>(qp, xferReqRing, gpu_state, host_state, pos);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    return DOCA_SUCCESS;
}

doca_error_t
doca_kernel_write_striped(cudaStream_t stream,
                          struct docaSlotDesc *xferReqRing,
                          struct docaGpuState *gpu_state,
                          docaHostState *host_state,
                          docaStripedWriteLaunch launch,
                          uint32_t qp_count) {
    if (xferReqRing != nullptr &&
        (launch.count == 0 || launch.count > DOCA_XFER_REQ_MAX || qp_count < 2 ||
         qp_count > DOCA_POST_STREAM_NUM)) {
        return DOCA_ERROR_INVALID_VALUE;
    }
    cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) {
        return DOCA_ERROR_BAD_STATE;
    }
    const uint32_t cta_count = xferReqRing == nullptr ? 1U : qp_count;
    kernel_write_striped<<<cta_count, DOCA_XFER_REQ_SIZE, 0, stream>>>(
        xferReqRing, gpu_state, host_state, launch);
    result = cudaGetLastError();
    return result == cudaSuccess ? DOCA_SUCCESS : DOCA_ERROR_BAD_STATE;
}

doca_error_t
doca_kernel_read(cudaStream_t stream,
                 doca_gpu_dev_verbs_qp *qp,
                 struct docaSlotDesc *xferReqRing,
                 struct docaGpuState *gpu_state,
                 docaHostState *host_state,
                 uint32_t pos,
                 bool wait_for_completion) {
    cudaError_t result = cudaSuccess;

    /* Check no previous CUDA errors */
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    kernel_read<<<1, DOCA_XFER_REQ_SIZE, 0, stream>>>(
        qp, xferReqRing, gpu_state, host_state, pos, wait_for_completion);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    return DOCA_SUCCESS;
}

doca_error_t
doca_kernel_progress(cudaStream_t stream,
                     struct docaSlotDesc *xfer_req_ring,
                     struct docaGpuState *gpu_state,
                     struct docaNotif *notif_fill,
                     struct docaNotif *notif_progress,
                     struct docaNotif *notif_send_gpu,
                     docaHostState *host_state,
                     uint32_t progress_owners) {
    cudaError_t result = cudaSuccess;

    /* Check no previous CUDA errors */
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    kernel_progress<<<progress_owners + 2, 32, 0, stream>>>(xfer_req_ring,
                                                            gpu_state,
                                                            notif_fill,
                                                            notif_progress,
                                                            notif_send_gpu,
                                                            host_state,
                                                            progress_owners);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    return DOCA_SUCCESS;
}

doca_error_t
doca_kernel_write_strided(cudaStream_t stream,
                          docaSlotDesc *requests,
                          docaGpuState *gpu_state,
                          docaHostState *host_state,
                          uint32_t pos,
                          docaStridedWriteLaunch launch) {
    if (cudaGetLastError() != cudaSuccess) {
        return DOCA_ERROR_BAD_STATE;
    }
    kernel_write_strided<<<1, DOCA_XFER_REQ_SIZE, 0, stream>>>(
        requests, gpu_state, host_state, pos, launch);
    return cudaGetLastError() == cudaSuccess ? DOCA_SUCCESS : DOCA_ERROR_BAD_STATE;
}
