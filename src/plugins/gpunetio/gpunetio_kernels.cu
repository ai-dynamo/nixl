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

#ifndef ENABLE_DEBUG
#define ENABLE_DEBUG 0
#endif
// Validation builds add -DGPUNETIO_DRAIN_LOG=1 to record which CQ ordinals the drain consumed
// and the resulting sqDone. The logic is identical with and without the log.
#ifndef GPUNETIO_DRAIN_LOG
#define GPUNETIO_DRAIN_LOG 0
#endif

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
// relaunched kernel resumes from the state kept in GPU memory.
__device__ bool
nixl_gpunetio_dev_keep_progressing(docaGpuState *gpu_state) {
    return (nixl_gpunetio_dev_load_host_state(gpu_state->control) & DOCA_GPU_EXIT) == 0U &&
        nixl_gpunetio_dev_load_host_state(gpu_state->pause) == 0U;
}

// The failing lane publishes host_state->failed before it drains error CQEs, and the drain advances
// cqe_ci with a device-scope relaxed RMW. A lane that observed that index through the SDK's relaxed
// load needs an acquire fence before it reads failed; otherwise SM90 independent thread scheduling
// can expose the advanced index while failed still reads 0 and a flushed slot would look complete.
// The flag is engine-global: once any QP fails, healthy slots on other QPs also resolve as ERROR.
__device__ bool
nixl_gpunetio_dev_engine_failed(docaHostState *host_state) {
    doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    return nixl_gpunetio_dev_load_host_state(host_state->failed) != 0U;
}

// A CQE belongs to this slot when its WQE counter falls in [data_start, data_end]. The terminal
// ordered SEND sits at data_end, so the range is inclusive. wqe_counter is 16-bit and the
// subtraction is modulo 65536; the SQ is 2048 BBs, so a slot span never reaches the alias distance.
__device__ inline bool
nixl_gpunetio_dev_cqe_in_slot(doca_gpu_dev_verbs_cqe64 *cqe,
                              uint64_t data_start,
                              uint64_t data_end) {
    if (cqe == nullptr) {
        return false;
    }
    const uint32_t span = static_cast<uint32_t>(data_end - data_start);
    if (span > 0xFFFFU) {
        return false;
    }
    return static_cast<uint32_t>(static_cast<uint16_t>(nixl_gpunetio_dev_cqe_wqe_counter(cqe) -
                                                       static_cast<uint16_t>(data_start))) <= span;
}

// One CQE per slot ("sparse CQEs") needs device code built for SM90 or newer: built for an older
// architecture, DOCA's CQ poll also requires a CQE's WQE counter to equal the polled index. There,
// every WQE asks for a CQE and takes one BB, so CQE numbers are SQ indexes. kernel_progress's
// warmup tells the host which applies; without sparse CQEs it keeps compact WRITEs to one BB.
// Ordinary transfers always request a CQE for every WQE; compact WRITE slots gathering more than
// one BB use sparse CQEs when this capability is available.
__device__ constexpr bool
nixl_gpunetio_dev_sparse_cqes() {
#if __CUDA_ARCH__ >= 900
    return true;
#else
    return false;
#endif
}

__device__ inline bool
nixl_gpunetio_dev_sparse_enabled(uint8_t requested) {
    return requested != 0U && nixl_gpunetio_dev_sparse_cqes();
}

__device__ inline bool
nixl_gpunetio_dev_slot_sparse(const docaSlotDesc &request) {
    return nixl_gpunetio_dev_sparse_enabled(request.sparseCqes);
}

// SQ indexes count 64-byte WQE basic blocks (BBs), and a gathered WRITE takes several. With sparse
// CQEs only the last WQE of a slot produces a CQE, so the CQ consumer index cannot tell how much of
// the SQ is free: the completion path records that in progress->sqDone instead.
__device__ bool
nixl_gpunetio_dev_has_sq_credit(doca_gpu_dev_verbs_qp *qp,
                                docaQpProgress *progress,
                                uint32_t count) {
    const uint64_t reserved =
        doca_gpu_dev_verbs_atomic_read<uint64_t, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &qp->sq_rsvd_index);
    // Relaxed, like the CQ consumer index this replaces: the NIC finished reading the WQEs below
    // sqDone before it wrote their CQE, and no WQE store is issued before this check passes.
    const uint64_t done = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(progress->sqDone)
                              .load(cuda::std::memory_order_relaxed);
    return reserved + count <= done + __ldg(&qp->sq_wqe_num);
}

// A CQE for the WQE ending just before SQ index `end` arrived: RC completes an SQ in order, so
// every WQE before `end` has completed and its BBs may be reused. Lanes of one owner can complete
// a QP's slots in any order, hence the max.
__device__ inline void
nixl_gpunetio_dev_sq_done(docaQpProgress *progress, uint64_t end) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(progress->sqDone)
        .fetch_max(end, cuda::std::memory_order_relaxed);
}

// After a failed WQE the NIC flushes the rest of the SQ and writes an error or flush CQE for every
// later WQE, including the ones that did not set CQ_UPDATE. Sparse CQEs reserve one data CQE for
// the slot, so those extra CQEs shift every later CQ ordinal; the SDK poll also leaves cqe_ci in
// place on errors. Consume the slot's CQEs through its last data WQE, and through the ordered SEND
// posted at `data_end` when there is one, before another slot is polled.
__device__ inline bool
nixl_gpunetio_dev_drain_error_slot(docaGpuState *gpu_state,
                                   doca_gpu_dev_verbs_cq *cq,
                                   uint32_t pos,
                                   uint64_t data_cqe,
                                   doca_gpu_dev_verbs_cqe64 *first_cqe,
                                   uint64_t data_start,
                                   uint64_t data_end,
                                   uint64_t data_last,
                                   bool ordered) {
    const uint64_t span = data_end - data_start;
    const uint64_t terminal = ordered ? data_end : data_last;
    const uint16_t terminal_wc = static_cast<uint16_t>(terminal);
    doca_gpu_dev_verbs_cqe64 *cqe = first_cqe;
    // A slot cannot produce more CQEs than it has BBs, plus the ordered SEND.
    const uint64_t max_cqes = span + (ordered ? 1U : 0U);
    uint64_t index = data_cqe;
    uint64_t consumed = 0;
    uint64_t spins = 0;
    while (consumed < max_cqes) {
        if (cqe == nullptr) {
            const int status =
                nixl_gpunetio_dev_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                                 DOCA_GPUNETIO_VERBS_QP_SQ>(cq, index, &cqe);
            if (status == EBUSY) {
                // The first error CQE is already visible; the NIC may still be writing the flush
                // CQEs for the WQEs posted behind it. Stop for teardown and bound the wait.
                if (!nixl_gpunetio_dev_keep_progressing(gpu_state) || ++spins > (1U << 20)) {
                    return false;
                }
                continue;
            }
            if (cqe == nullptr) {
                return false; // consumed by a concurrent poll
            }
        }
        // Validate every CQE, including the first one handed in by the caller: after an ordinal
        // shift this range can hold another slot's flush.
        if (!nixl_gpunetio_dev_cqe_in_slot(cqe, data_start, data_end)) {
            return false;
        }
        const uint16_t wc = nixl_gpunetio_dev_cqe_wqe_counter(cqe);
#if GPUNETIO_DRAIN_LOG == 1
        printf("GPUNETIO_DRAIN_CONSUME pos=%u index=%llu wc=%u\n",
               pos,
               static_cast<unsigned long long>(index),
               static_cast<unsigned>(wc));
#endif
        nixl_gpunetio_dev_consume_cqe(cq, index);
        ++consumed;
        if (wc == terminal_wc) {
            return true;
        }
        ++index;
        cqe = nullptr;
    }
    return false;
}

// Control flags of a data WQE: with sparse CQEs only the slot's last data WQE asks for a CQE.
__device__ inline uint8_t
nixl_gpunetio_dev_data_signal(bool last, bool sparse) {
    return last || !sparse ? static_cast<uint8_t>(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE) : 0U;
}

__device__ inline uint32_t
nixl_gpunetio_dev_wqe_key(uint32_t key) {
#if defined(DOCA_GPUNETIO_VERBS_MKEY_SWAPPED) && DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 0
    return doca_gpu_dev_verbs_bswap32(key);
#else
    // Like the DOCA WQE builders: keys arrive big-endian.
    return key;
#endif
}

// 64-byte BBs taken by a WRITE that gathers `rows` local segments: control and remote-address
// segments plus one 16-byte data segment per row.
__host__ __device__ inline uint32_t
nixl_gpunetio_wqe_bbs(uint32_t rows) {
    return (2U + rows + 3U) / 4U;
}

// Writes an RDMA WRITE of `rows` local rows, `local_stride` bytes apart, to `rows * item_size`
// contiguous remote bytes. The WQE may span several BBs and wrap around the end of the SQ.
__device__ inline void
nixl_gpunetio_dev_prepare_gather_write(doca_gpu_dev_verbs_qp *qp,
                                       uint64_t index,
                                       uint8_t ctrl_flags,
                                       uint64_t raddr,
                                       uint32_t rkey,
                                       uint64_t laddr,
                                       uint32_t lkey,
                                       uint32_t rows,
                                       uint32_t item_size,
                                       uint64_t local_stride) {
    auto segment = [&](uint32_t seg) {
        auto *bb =
            reinterpret_cast<uint8_t *>(doca_gpu_dev_verbs_get_wqe_ptr(qp, index + seg / 4U));
        return reinterpret_cast<uint64_t *>(bb + (seg % 4U) * 16U);
    };
    doca_gpu_dev_verbs_wqe_ctrl_seg cseg{};
    cseg.opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
        (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
        MLX5_OPCODE_RDMA_WRITE);
    cseg.qpn_ds = doca_gpu_dev_verbs_load_const(&qp->sq_num_shift8_be) |
        doca_gpu_dev_verbs_bswap32(2U + rows);
    cseg.fm_ce_se = ctrl_flags;
    mlx5_wqe_raddr_seg rseg{};
    rseg.raddr = doca_gpu_dev_verbs_bswap64(raddr);
    rseg.rkey = nixl_gpunetio_dev_wqe_key(rkey);
    doca_gpu_dev_verbs_store_wqe_seg(segment(0), reinterpret_cast<uint64_t *>(&cseg));
    doca_gpu_dev_verbs_store_wqe_seg(segment(1), reinterpret_cast<uint64_t *>(&rseg));
    mlx5_wqe_data_seg dseg{};
    dseg.byte_count = doca_gpu_dev_verbs_bswap32(item_size);
    dseg.lkey = nixl_gpunetio_dev_wqe_key(lkey);
    for (uint32_t row = 0; row < rows; ++row) {
        dseg.addr = doca_gpu_dev_verbs_bswap64(laddr + row * local_stride);
        doca_gpu_dev_verbs_store_wqe_seg(segment(2 + row), reinterpret_cast<uint64_t *>(&dseg));
    }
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
                                 uint32_t owner,
                                 bool multi_owner) {
    auto *completion = &host_state->slot[pos];
    if (multi_owner) {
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
                               uint32_t owner,
                               bool multi_owner) {
    nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
    nixl_gpunetio_dev_finish_request(
        gpu_state, host_state, pos, DOCA_XFER_STATE_ERROR, owner, multi_owner);
}

// Reserves `count` SQ BBs and `cqes` CQE numbers, in the order the SQ will execute and complete
// them. Ordinary slots reserve one CQE per WQE; sparse slots reserve one per slot plus the ordered
// SEND. Every QP with a docaQpProgress posts only through here.
__device__ bool
nixl_gpunetio_dev_reserve_sq(doca_gpu_dev_verbs_qp *qp,
                             docaQpProgress *progress,
                             uint32_t count,
                             uint32_t cqes,
                             docaGpuState *gpu_state,
                             uint64_t *base_wqe_idx,
                             uint64_t *base_cqe) {
    // A reservation larger than the exported queue can never gain enough credit.
    if (count > __ldg(&qp->sq_wqe_num)) {
        return false;
    }
    while (true) {
        doca_gpu_dev_verbs_lock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &progress->data_producer_lock);
        if (nixl_gpunetio_dev_load_host_state(gpu_state->control) != 0U) {
            doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                &progress->data_producer_lock);
            return false;
        }
        if (!nixl_gpunetio_dev_has_sq_credit(qp, progress, count)) {
            doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                &progress->data_producer_lock);
            continue;
        }

        *base_wqe_idx =
            doca_gpu_dev_verbs_reserve_wq_slots<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                                DOCA_GPUNETIO_VERBS_QP_SQ>(
                qp, count, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
        // CQE ordinals stay aligned across interleaved ordinary (every WQE) and sparse slots.
        // Without sparse CQEs every WQE has a CQE, so the count matches SQ indexes throughout.
        *base_cqe = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(progress->cqeReserved)
                        .fetch_add(cqes, cuda::std::memory_order_relaxed);
        doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &progress->data_producer_lock);
        return true;
    }
}

__device__ inline uint32_t
nixl_gpunetio_dev_owner(const docaSlotDesc *request, bool multi_owner) {
    return multi_owner ? request->qp_progress->owner : 0U;
}

__device__ void
nixl_gpunetio_dev_publish_data(docaGpuState *gpu_state,
                               uint32_t pos,
                               uint32_t owner,
                               bool multi_owner) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(gpu_state->inflight)
        .fetch_or(1U << pos, cuda::std::memory_order_release);
    if (multi_owner) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(gpu_state->ownerActive[owner])
            .fetch_or(1U << pos, cuda::std::memory_order_release);
    }
}

__device__ inline bool
hasOrderedNotification(const docaSlotDesc &request) {
    return request.orderedNotif && request.has_notif_msg_idx != DOCA_NOTIF_NULL;
}

// Prepares the ordered notification SEND at SQ index `end`, right after the slot's data, when the
// slot has one. Returns the SQ index of the last WQE to submit.
__device__ inline uint64_t
prepareOrderedNotification(docaSlotDesc &request, uint64_t end, bool ordered) {
    if (!ordered) {
        return end - 1;
    }
    doca_gpu_dev_verbs_wqe_prepare_send(
        request.qp_notif,
        doca_gpu_dev_verbs_get_wqe_ptr(request.qp_notif, end),
        end,
        DOCA_GPUNETIO_MLX5_OPCODE_SEND,
        static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE |
                                                       MLX5_WQE_CTRL_FENCE),
        0,
        request.lbuf_notif,
        request.lkey_notif,
        request.msg_sz);
    return end;
}

// Records where the slot completes and returns the number of its data CQE: with sparse CQEs the
// first one it reserved (`base_cqe`), else the CQE of its last data WQE, after one CQE per
// preceding data WQE. The SQ is then free up to `end`; an ordered notification SEND follows as the
// next CQE, freeing `end + 1`. `start` and `last` are the SQ indexes of the slot's first and last
// data WQEs; the error path uses them to find the end of the NIC's flush sequence. Called after the
// doorbell, which then does not wait for these stores: the ring may sit in host memory.
__device__ inline uint64_t
recordCompletions(docaSlotDesc &request,
                  uint64_t start,
                  uint64_t end,
                  uint64_t last,
                  uint64_t base_cqe,
                  bool sparse,
                  bool ordered) {
    const uint64_t cqe = sparse ? base_cqe : base_cqe + (end - start) - 1;
    request.dataCqe = cqe;
    request.dataStart = start;
    request.dataEnd = end;
    request.dataLast = last;
    if (ordered) {
        request.notifCqe = cqe + 1;
        request.notifEnd = end + 1;
        request.dataFailed = false;
    }
    return cqe;
}

__global__ void
kernel_read(doca_gpu_dev_verbs_qp *qp,
            struct docaSlotDesc *xferReqRing,
            docaGpuState *gpu_state,
            docaHostState *host_state,
            uint32_t pos,
            bool wait_for_completion,
            bool multi_owner) {
    uint64_t wqe_idx = 0;
    doca_gpu_dev_verbs_wqe *wqe_ptr;
    uint32_t tot_wqe, idx = 0;
    __shared__ uint64_t base_wqe_idx;
    __shared__ uint64_t base_cqe;
    __shared__ uint64_t last_wqe_idx;
    __shared__ uint32_t reserved;
    __shared__ bool sparse;

    // Warmup
    if (xferReqRing == nullptr) {
        return;
    }

    tot_wqe = xferReqRing[pos].num;
    const bool need_mcst = qp->need_mcst;
    bool ordered = false;

    if (threadIdx.x == 0) {
        ordered = hasOrderedNotification(xferReqRing[pos]);
        sparse = nixl_gpunetio_dev_slot_sparse(xferReqRing[pos]);
        const uint32_t data_cqes = sparse ? 1U : tot_wqe + (need_mcst ? 1U : 0U);
        const uint32_t count = tot_wqe + (need_mcst ? 1 : 0) + ordered;
        reserved = nixl_gpunetio_dev_reserve_sq(qp,
                                                xferReqRing[pos].qp_progress,
                                                count,
                                                data_cqes + (ordered ? 1U : 0U),
                                                gpu_state,
                                                &base_wqe_idx,
                                                &base_cqe);
        if (reserved == 0U) {
            nixl_gpunetio_dev_fail_request(gpu_state,
                                           host_state,
                                           pos,
                                           nixl_gpunetio_dev_owner(&xferReqRing[pos], multi_owner),
                                           multi_owner);
        }
    }
    __syncthreads();
    if (reserved == 0U) {
        return;
    }

    for (idx = threadIdx.x; idx < tot_wqe; idx += blockDim.x) {
        wqe_idx = base_wqe_idx + idx;
        wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

        doca_gpu_dev_verbs_wqe_prepare_read(
            qp,
            wqe_ptr,
            wqe_idx,
            static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(
                nixl_gpunetio_dev_data_signal(!need_mcst && idx == tot_wqe - 1, sparse)),
            (uint64_t)(xferReqRing[pos].rbuf[idx]),
            xferReqRing[pos].rkey[idx],
            (uint64_t)(xferReqRing[pos].lbuf[idx]),
            xferReqRing[pos].lkey[idx],
            xferReqRing[pos].size[idx]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        last_wqe_idx = base_wqe_idx + tot_wqe - 1;
        if (need_mcst) {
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
        const uint64_t last_posted =
            prepareOrderedNotification(xferReqRing[pos], last_wqe_idx + 1, ordered);
        doca_gpu_dev_verbs_mark_wqes_ready(qp, base_wqe_idx, last_posted);
        doca_gpu_dev_verbs_submit(qp, last_posted + 1);
        const uint64_t completion_cqe = recordCompletions(xferReqRing[pos],
                                                          base_wqe_idx,
                                                          last_wqe_idx + 1,
                                                          last_wqe_idx,
                                                          base_cqe,
                                                          sparse,
                                                          ordered);
        nixl_gpunetio_dev_publish_data(
            gpu_state, pos, nixl_gpunetio_dev_owner(&xferReqRing[pos], multi_owner), multi_owner);
        if (wait_for_completion) {
            // The progress kernel polls this CQE and advances cqe_ci past it.
            while (nixl_gpunetio_dev_load_host_state(gpu_state->control) == 0U &&
                   doca_gpu_dev_verbs_atomic_read<uint64_t,
                                                  DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                       &cq->cqe_ci) <= completion_cqe) {}
            if (doca_gpu_dev_verbs_atomic_read<uint64_t,
                                               DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                    &cq->cqe_ci) > completion_cqe) {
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
                     docaStridedWriteLaunch launch,
                     bool multi_owner) {
    if (requests == nullptr) {
        return;
    }
    __shared__ uint64_t base_wqe_idx;
    __shared__ uint64_t base_cqe;
    __shared__ uint32_t reserved;
    // Each run is `rows` rows: per_run WQEs of `group` rows, the last one holding what remains.
    // A WQE takes nixl_gpunetio_wqe_bbs(rows it gathers) SQ BBs, so a run takes run_bbs.
    const uint32_t group = launch.rowsPerWqe;
    const uint32_t per_run = (launch.rows + group - 1) / group;
    const uint32_t last_rows = launch.rows - (per_run - 1) * group;
    const uint32_t full_bbs = nixl_gpunetio_wqe_bbs(group);
    const uint32_t run_bbs = (per_run - 1) * full_bbs + nixl_gpunetio_wqe_bbs(last_rows);
    const uint32_t payload_wqes = per_run * launch.count;
    const uint32_t payload_bbs = run_bbs * launch.count;
    const uint32_t total = payload_wqes + (launch.tailSize != 0);
    const uint32_t data_bbs = payload_bbs + (launch.tailSize != 0);
    const bool sparse = nixl_gpunetio_dev_sparse_enabled(launch.sparseCqes);

    bool ordered = false;

    if (threadIdx.x == 0) {
        ordered = hasOrderedNotification(requests[pos]);
        reserved = nixl_gpunetio_dev_reserve_sq(requests[pos].qp_data,
                                                requests[pos].qp_progress,
                                                data_bbs + ordered,
                                                (sparse ? 1U : total) + (ordered ? 1U : 0U),
                                                gpu_state,
                                                &base_wqe_idx,
                                                &base_cqe);
        if (reserved == 0U) {
            nixl_gpunetio_dev_fail_request(gpu_state,
                                           host_state,
                                           pos,
                                           nixl_gpunetio_dev_owner(&requests[pos], multi_owner),
                                           multi_owner);
        }
    }
    __syncthreads();
    if (reserved == 0U) {
        return;
    }

    const uint32_t index = threadIdx.x;
    if (index < total) {
        const uint8_t flags = nixl_gpunetio_dev_data_signal(index == total - 1, sparse);
        if (index < payload_wqes) {
            const uint32_t run_index = index / per_run;
            const uint32_t wqe_in_run = index % per_run;
            const auto &run = launch.runs[run_index];
            const uint32_t row = wqe_in_run * group;
            nixl_gpunetio_dev_prepare_gather_write(
                requests[pos].qp_data,
                base_wqe_idx + uint64_t(run_index) * run_bbs + uint64_t(wqe_in_run) * full_bbs,
                flags,
                run.remoteAddress + row * launch.remoteStrideBytes,
                run.remoteKey,
                run.localAddress + row * launch.localStrideBytes,
                run.localKey,
                wqe_in_run + 1 == per_run ? last_rows : group,
                launch.itemSize,
                launch.localStrideBytes);
        } else {
            const uint64_t wqe_index = base_wqe_idx + payload_bbs;
            doca_gpu_dev_verbs_wqe_prepare_write(
                requests[pos].qp_data,
                doca_gpu_dev_verbs_get_wqe_ptr(requests[pos].qp_data, wqe_index),
                wqe_index,
                MLX5_OPCODE_RDMA_WRITE,
                static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(flags),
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
        const uint64_t last_posted =
            prepareOrderedNotification(requests[pos], base_wqe_idx + data_bbs, ordered);
        doca_gpu_dev_verbs_mark_wqes_ready(requests[pos].qp_data, base_wqe_idx, last_posted);
        doca_gpu_dev_verbs_submit(requests[pos].qp_data, last_posted + 1);
        // The tail WQE, when present, is the last one; otherwise the last gather WQE is.
        const uint64_t data_last = base_wqe_idx + payload_bbs -
            (launch.tailSize != 0 ? 0 : nixl_gpunetio_wqe_bbs(last_rows));
        recordCompletions(requests[pos],
                          base_wqe_idx,
                          base_wqe_idx + data_bbs,
                          data_last,
                          base_cqe,
                          sparse,
                          ordered);
        nixl_gpunetio_dev_publish_data(
            gpu_state, pos, nixl_gpunetio_dev_owner(&requests[pos], multi_owner), multi_owner);
    }
}

__device__ __forceinline__ void
nixl_gpunetio_dev_write_chunk(doca_gpu_dev_verbs_qp *qp,
                              struct docaSlotDesc *xferReqRing,
                              docaGpuState *gpu_state,
                              docaHostState *host_state,
                              uint32_t pos,
                              bool multi_owner) {
    uint64_t wqe_idx = 0;
    doca_gpu_dev_verbs_wqe *wqe_ptr;
    uint32_t tot_wqe, idx = 0;
    __shared__ uint64_t base_wqe_idx;
    __shared__ uint64_t base_cqe;
    __shared__ bool abort_write;
    __shared__ bool sparse;

    // Warmup
    if (xferReqRing == nullptr) {
        return;
    }

    tot_wqe = xferReqRing[pos].num;
    bool ordered = false;

    if (threadIdx.x == 0) {
        ordered = hasOrderedNotification(xferReqRing[pos]);
        sparse = nixl_gpunetio_dev_slot_sparse(xferReqRing[pos]);
        abort_write = !nixl_gpunetio_dev_reserve_sq(qp,
                                                    xferReqRing[pos].qp_progress,
                                                    tot_wqe + ordered,
                                                    (sparse ? 1U : tot_wqe) + (ordered ? 1U : 0U),
                                                    gpu_state,
                                                    &base_wqe_idx,
                                                    &base_cqe);
        if (abort_write) {
            nixl_gpunetio_dev_fail_request(gpu_state,
                                           host_state,
                                           pos,
                                           nixl_gpunetio_dev_owner(&xferReqRing[pos], multi_owner),
                                           multi_owner);
        }
    }
    __syncthreads();
    if (abort_write) {
        return;
    }

    for (idx = threadIdx.x; idx < tot_wqe; idx += blockDim.x) {
        wqe_idx = base_wqe_idx + idx;
        wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
        const auto cflag = static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(
            nixl_gpunetio_dev_data_signal(idx == tot_wqe - 1, sparse));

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
        const uint64_t last_posted =
            prepareOrderedNotification(xferReqRing[pos], base_wqe_idx + tot_wqe, ordered);
        doca_gpu_dev_verbs_mark_wqes_ready(qp, base_wqe_idx, last_posted);
        doca_gpu_dev_verbs_submit(qp, last_posted + 1);
        recordCompletions(xferReqRing[pos],
                          base_wqe_idx,
                          base_wqe_idx + tot_wqe,
                          base_wqe_idx + tot_wqe - 1,
                          base_cqe,
                          sparse,
                          ordered);
        nixl_gpunetio_dev_publish_data(
            gpu_state, pos, nixl_gpunetio_dev_owner(&xferReqRing[pos], multi_owner), multi_owner);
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
             uint32_t pos,
             bool multi_owner) {
    nixl_gpunetio_dev_write_chunk(qp, xferReqRing, gpu_state, host_state, pos, multi_owner);
}

__global__ void
kernel_write_striped(struct docaSlotDesc *xferReqRing,
                     docaGpuState *gpu_state,
                     docaHostState *host_state,
                     docaStripedWriteLaunch launch,
                     bool multi_owner) {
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
            xferReqRing[pos].qp_data, xferReqRing, gpu_state, host_state, pos, multi_owner);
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
        nixl_gpunetio_dev_write_chunk(xferReqRing[final_pos].qp_data,
                                      xferReqRing,
                                      gpu_state,
                                      host_state,
                                      final_pos,
                                      multi_owner);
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

    // Warmup: also tells the host whether this device code supports sparse CQEs.
    if (xfer_req_ring == nullptr) {
        if (host_state != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            host_state->sparseCqes = nixl_gpunetio_dev_sparse_cqes();
        }
        return;
    }

    const bool multi_owner = progress_owners > 1U;
    // Only the data scheduler uses a warp; notification blocks retain one worker.
    if (blockIdx.x >= progress_owners && threadIdx.x != 0) {
        return;
    }

    // Data QPs progress independently; notification SEND remains synchronous.
    if (blockIdx.x < progress_owners) {
        static_assert(DOCA_XFER_REQ_MAX == 32, "One warp owns the data request slots");
        const uint32_t pos = threadIdx.x;
        while (__all_sync(0xffffffffU, nixl_gpunetio_dev_keep_progressing(gpu_state))) {
            // Every polling lane acquires the descriptor's publication, including dataCqe.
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
                // Read the completion fields before polling, together: the ring may sit in host
                // memory, and the CPU may reuse the slot once it is finished. SQ credit is
                // released after the finish, off the completion's latency.
                const uint64_t data_cqe = request->dataCqe;
                const uint64_t data_start = request->dataStart;
                const uint64_t data_end = request->dataEnd;
                const uint64_t data_last = request->dataLast;
                const bool sparse = nixl_gpunetio_dev_slot_sparse(*request);
                const bool ordered = hasOrderedNotification(*request);
                const uint64_t notif_end = ordered ? request->notifEnd : 0U;
                docaQpProgress *const qp_progress = request->qp_progress;
                doca_gpu_dev_verbs_cqe64 *data_cqe64 = nullptr;
                const int poll_status =
                    nixl_gpunetio_dev_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                                     DOCA_GPUNETIO_VERBS_QP_SQ>(
                        doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_data), data_cqe, &data_cqe64);
                // A retry after a busy SEND can find the data CQE already consumed.
                const bool own_data_cqe = data_cqe64 != nullptr &&
                    nixl_gpunetio_dev_cqe_wqe_counter(data_cqe64) ==
                        static_cast<uint16_t>(data_last);
                if (ordered) {
                    bool drained = false;
                    bool sparse_data_error = false;
                    if (poll_status != 0 && poll_status != EBUSY) {
                        request->dataFailed = true;
                        nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                        if (sparse) {
                            // The data and the notification SEND share this QP and CQ, so the
                            // slot's flush CQEs run through the SEND CQE at dataEnd.
                            sparse_data_error = true;
                            drained = nixl_gpunetio_dev_drain_error_slot(
                                gpu_state,
                                doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_data),
                                pos,
                                data_cqe,
                                data_cqe64,
                                data_start,
                                data_end,
                                data_last,
                                true);
                        }
                    }
                    if (drained) {
#if GPUNETIO_DRAIN_LOG == 1
                        printf("GPUNETIO_DRAIN_DONE pos=%u sqDone=%llu ordered=1\n",
                               pos,
                               static_cast<unsigned long long>(notif_end));
#endif
                        nixl_gpunetio_dev_sq_done(qp_progress, notif_end);
                        nixl_gpunetio_dev_fail_request(
                            gpu_state, host_state, pos, blockIdx.x, multi_owner);
                    } else if (sparse_data_error) {
                        // The data error may have moved notifCqe onto another slot's CQE. Fail
                        // without polling or consuming it; the abort guard below keeps later
                        // skipped slots from reporting success.
                        nixl_gpunetio_dev_fail_request(
                            gpu_state, host_state, pos, blockIdx.x, multi_owner);
                    } else if (poll_status != EBUSY) {
                        doca_gpu_dev_verbs_cqe64 *send_cqe64 = nullptr;
                        const int send_status = nixl_gpunetio_dev_poll_one_cq_at<
                            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                            DOCA_GPUNETIO_VERBS_QP_SQ>(
                            doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_notif),
                            request->notifCqe,
                            &send_cqe64);
                        if (send_status != EBUSY) {
                            // The ordered SEND is at data_end. Check its own counter before
                            // consuming an error, since a prior failure can shift CQ ordinals.
                            if (sparse && send_status != 0 &&
                                nixl_gpunetio_dev_cqe_in_slot(send_cqe64, data_end, data_end)) {
                                nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
#if GPUNETIO_DRAIN_LOG == 1
                                printf("GPUNETIO_NOTIF_CONSUME pos=%u index=%llu\n",
                                       pos,
                                       static_cast<unsigned long long>(request->notifCqe));
#endif
                                nixl_gpunetio_dev_consume_cqe(
                                    doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_notif),
                                    request->notifCqe);
                            }
                            // A drained error can leave later slots behind the shared consumer
                            // index: their poll returns 0 without (or with another slot's) CQE.
                            // Those slots must not report success after a failure; a poll that
                            // read its own data CQE can.
                            if (request->dataFailed || send_status != 0 ||
                                (nixl_gpunetio_dev_sparse_cqes() && !own_data_cqe &&
                                 nixl_gpunetio_dev_engine_failed(host_state))) {
                                nixl_gpunetio_dev_fail_request(
                                    gpu_state, host_state, pos, blockIdx.x, multi_owner);
                            } else {
                                nixl_gpunetio_dev_finish_request(gpu_state,
                                                                 host_state,
                                                                 pos,
                                                                 DOCA_XFER_STATE_COMPLETE,
                                                                 blockIdx.x,
                                                                 multi_owner);
                            }
                            if (send_status == 0) {
                                nixl_gpunetio_dev_sq_done(qp_progress, notif_end);
                            }
                        }
                    }
                } else if (poll_status == 0) {
                    // A sparse error drain moves the shared CQ consumer index past later slots'
                    // reserved ordinals; a skipped poll returns 0 without a CQE and must not
                    // report success after a failure. The pre-existing wait-completion check
                    // still follows control.
                    if ((request->wait_completion_mask != 0U &&
                         nixl_gpunetio_dev_load_host_state(gpu_state->control) != 0U) ||
                        (nixl_gpunetio_dev_sparse_cqes() && !own_data_cqe &&
                         nixl_gpunetio_dev_engine_failed(host_state))) {
                        nixl_gpunetio_dev_fail_request(
                            gpu_state, host_state, pos, blockIdx.x, multi_owner);
                    } else if (DOCA_GPUNETIO_VOLATILE(request->has_notif_msg_idx) !=
                               DOCA_NOTIF_NULL) {
                        send_notification = true;
                    } else {
                        nixl_gpunetio_dev_finish_request(gpu_state,
                                                         host_state,
                                                         pos,
                                                         DOCA_XFER_STATE_COMPLETE,
                                                         blockIdx.x,
                                                         multi_owner);
                    }
                    nixl_gpunetio_dev_sq_done(qp_progress, data_end);
                } else if (poll_status != EBUSY) {
                    bool drained = false;
                    if (sparse) {
                        nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                        drained = nixl_gpunetio_dev_drain_error_slot(
                            gpu_state,
                            doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_data),
                            pos,
                            data_cqe,
                            data_cqe64,
                            data_start,
                            data_end,
                            data_last,
                            false);
                    }
                    if (drained) {
#if GPUNETIO_DRAIN_LOG == 1
                        printf("GPUNETIO_DRAIN_DONE pos=%u sqDone=%llu ordered=0\n",
                               pos,
                               static_cast<unsigned long long>(data_end));
#endif
                        nixl_gpunetio_dev_sq_done(qp_progress, data_end);
                    }
                    nixl_gpunetio_dev_fail_request(
                        gpu_state, host_state, pos, blockIdx.x, multi_owner);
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
                    doca_gpu_dev_verbs_cqe64 *notif_cqe = nullptr;
                    int notif_status;
                    do {
                        notif_status = nixl_gpunetio_dev_poll_one_cq_at<
                            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                            DOCA_GPUNETIO_VERBS_QP_SQ>(
                            doca_gpu_dev_verbs_qp_get_cq_sq(request->qp_notif),
                            out_ticket,
                            &notif_cqe);
                    } while (notif_status == EBUSY &&
                             nixl_gpunetio_dev_load_host_state(gpu_state->control) == 0U);
                    // A drain can move this ordinal past the poll; a null CQE with 0 status is
                    // not a completion once the engine has failed.
                    const bool notif_skipped = notif_status == 0 && notif_cqe == nullptr &&
                        nixl_gpunetio_dev_sparse_cqes() &&
                        nixl_gpunetio_dev_engine_failed(host_state);
                    if (notif_status != 0 || notif_skipped) {
                        nixl_gpunetio_dev_fail_request(
                            gpu_state, host_state, pos, blockIdx.x, multi_owner);
                        printf("kernel_progress: notification CQ error %d wqe %ld\n",
                               notif_status,
                               out_ticket);
                    } else {
                        nixl_gpunetio_dev_finish_request(gpu_state,
                                                         host_state,
                                                         pos,
                                                         DOCA_XFER_STATE_COMPLETE,
                                                         blockIdx.x,
                                                         multi_owner);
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
                doca_gpu_dev_verbs_cq *const cq_rq = doca_gpu_dev_verbs_qp_get_cq_rq(qp);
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
                // With a docaQpProgress, the SQ also carries data and counts BBs and CQEs apart:
                // poll by CQE number. Without one, the DOCA helper keeps one CQE per WQE.
                uint64_t sq_end = 0;
                if (notif_send_gpu->qpProgress != nullptr) {
                    uint64_t index = 0;
                    if (!nixl_gpunetio_dev_reserve_sq(notif_send_gpu->qp_gpu,
                                                      notif_send_gpu->qpProgress,
                                                      1,
                                                      1,
                                                      gpu_state,
                                                      &index,
                                                      &out_ticket)) {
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
                    sq_end = index + 1;
                } else {
                    doca_gpu_dev_verbs_send(
                        notif_send_gpu->qp_gpu,
                        doca_gpu_dev_verbs_addr{.addr = (uint64_t)notif_send_gpu->msg_buf,
                                                .key = notif_send_gpu->msg_lkey},
                        notif_send_gpu->msg_size,
                        &out_ticket);
                }
                doca_gpu_dev_verbs_cqe64 *notif_cqe = nullptr;
                int notif_status;
                do {
                    notif_status = nixl_gpunetio_dev_poll_one_cq_at<
                        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                        DOCA_GPUNETIO_VERBS_QP_SQ>(
                        doca_gpu_dev_verbs_qp_get_cq_sq(notif_send_gpu->qp_gpu),
                        out_ticket,
                        &notif_cqe);
                } while (notif_status == EBUSY &&
                         nixl_gpunetio_dev_load_host_state(gpu_state->control) == 0U);
                // This QP can share its SQ with data, so a drain may have consumed the ordinal.
                const bool notif_skipped = notif_status == 0 && notif_cqe == nullptr &&
                    nixl_gpunetio_dev_sparse_cqes() && nixl_gpunetio_dev_engine_failed(host_state);
                if (notif_status != 0 || notif_skipped) {
                    nixl_gpunetio_dev_mark_failed(gpu_state, host_state);
                    printf("kernel_progress: standalone notification CQ error %d wqe %ld\n",
                           notif_status,
                           out_ticket);
                } else if (sq_end != 0) {
                    nixl_gpunetio_dev_sq_done(notif_send_gpu->qpProgress, sq_end);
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
                  uint32_t pos,
                  uint32_t progress_owners) {
    cudaError_t result = cudaSuccess;

    /* Check no previous CUDA errors */
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    kernel_write<<<1, DOCA_XFER_REQ_SIZE, 0, stream>>>(
        qp, xferReqRing, gpu_state, host_state, pos, progress_owners > 1U);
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
                          uint32_t qp_count,
                          uint32_t progress_owners) {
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
        xferReqRing, gpu_state, host_state, launch, progress_owners > 1U);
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
                 bool wait_for_completion,
                 uint32_t progress_owners) {
    cudaError_t result = cudaSuccess;

    /* Check no previous CUDA errors */
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        fprintf(
            stderr, "[%s:%d] cuda failed with %s", __FILE__, __LINE__, cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    kernel_read<<<1, DOCA_XFER_REQ_SIZE, 0, stream>>>(
        qp, xferReqRing, gpu_state, host_state, pos, wait_for_completion, progress_owners > 1U);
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
                          docaStridedWriteLaunch launch,
                          uint32_t progress_owners) {
    if (cudaGetLastError() != cudaSuccess) {
        return DOCA_ERROR_BAD_STATE;
    }
    kernel_write_strided<<<1, DOCA_XFER_REQ_SIZE, 0, stream>>>(
        requests, gpu_state, host_state, pos, launch, progress_owners > 1U);
    return cudaGetLastError() == cudaSuccess ? DOCA_SUCCESS : DOCA_ERROR_BAD_STATE;
}
