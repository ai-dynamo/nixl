/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXL_SRC_PLUGINS_GPUNETIO_GPUNETIO_COMPLETION_CUH
#define NIXL_SRC_PLUGINS_GPUNETIO_GPUNETIO_COMPLETION_CUH

#include <doca_gpunetio_dev_verbs_cq.cuh>
#include <infiniband/mlx5dv.h>
#include <cuda/atomic>

// WQE counter of a completed CQE: the SQ index (in 64-byte basic blocks) of the WQE that produced
// it. The field is valid for error/flush CQEs on every architecture; on SM90 the poll helper only
// checks the owner bit, so the error path reads it here.
__device__ inline uint16_t
nixl_gpunetio_dev_cqe_wqe_counter(doca_gpu_dev_verbs_cqe64 *cqe) {
    const uint32_t raw = doca_gpu_dev_verbs_load_relaxed_sys_global(
        reinterpret_cast<uint32_t *>(&cqe->wqe_counter_sig_op_own_raw));
    return static_cast<uint16_t>(doca_gpu_dev_verbs_bswap32(raw) >> 16);
}

__device__ inline void
nixl_gpunetio_dev_cq_print_cqe_err(struct mlx5_cqe64 *cqe64) {
    struct mlx5_err_cqe_ex *err_cqe = (struct mlx5_err_cqe_ex *)cqe64;

    printf("got completion with err: "
           "syndrome=%#x, vendor_err_synd=%#x, "
           "hw_err_synd=%#x, hw_synd_type=%#x, wqe_counter=%u wqe_qpn=%x\n",
           err_cqe->syndrome,
           err_cqe->vendor_err_synd,
           err_cqe->hw_err_synd,
           err_cqe->hw_synd_type,
           nixl_gpunetio_dev_cqe_wqe_counter(reinterpret_cast<doca_gpu_dev_verbs_cqe64 *>(cqe64)),
           err_cqe->s_wqe_opcode_qpn);
}

// NIXL creates ordinary GPU-resident 64-byte CQs. Let the SDK account for
// reserved CQEs, owner-bit wrap and completions already consumed by kernel_read. The caller may ask
// for the raw CQE so the error path can read the WQE counter the SDK's SM90 owner-bit check skips.
template<enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
             DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
         enum doca_gpu_dev_verbs_qp_type qp_type = DOCA_GPUNETIO_VERBS_QP_SQ>
__device__ inline int
nixl_gpunetio_dev_poll_one_cq_at(doca_gpu_dev_verbs_cq *cq,
                                 uint64_t cons_index,
                                 doca_gpu_dev_verbs_cqe64 **cqe_out = nullptr) {
    doca_gpu_dev_verbs_cqe64 *cqe = nullptr;
    const int status = doca_gpu_dev_verbs_poll_one_cq_device_at<resource_sharing_mode, qp_type>(
        cq, cons_index, &cqe);
    if (cqe_out != nullptr) {
        *cqe_out = cqe;
    }
    if (status < 0 && cqe != nullptr) {
        nixl_gpunetio_dev_cq_print_cqe_err(reinterpret_cast<mlx5_cqe64 *>(cqe));
    }
    return status;
}

// The SDK advances cq->cqe_ci only for successful polls. The error path consumes the error/flush
// CQEs itself and must move the same consumer index, or the next slot poll would read the ring at
// an ordinal the NIC has already passed. The release fence orders the failure publication (stored
// before draining) ahead of the index update, so a lane that observes the advanced index and then
// acquire-fences also observes the failure.
__device__ inline void
nixl_gpunetio_dev_consume_cqe(doca_gpu_dev_verbs_cq *cq, uint64_t cons_index) {
    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    doca_gpu_dev_verbs_fence_acquire_nvidia_nic();
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(cq->cqe_ci)
        .fetch_max(cons_index + 1, cuda::std::memory_order_relaxed);
}

#endif // NIXL_SRC_PLUGINS_GPUNETIO_GPUNETIO_COMPLETION_CUH
