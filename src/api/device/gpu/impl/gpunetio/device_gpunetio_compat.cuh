/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_COMPAT_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_COMPAT_CUH

#include <gpu/impl/gpunetio/device_gpunetio_types.h>

// The supported SDK FIFO path is the default. Private CQ inspection is an
// explicit, unsupported SDK-profile opt-in and must agree across consumers.
#ifndef NIXL_GPUNETIO_PUBLIC_FIFO_ONLY
#define NIXL_GPUNETIO_PUBLIC_FIFO_ONLY 1
#endif

// Device templates depend on the consumer's SDK headers, independently of the
// backend library's build options. Keep the former explicit switch as an
// optional override: 0 disables the SDK path; 1 requires a supported SDK.
#if (!defined(NIXL_ENABLE_GPUNETIO_DEVICE_API) || NIXL_ENABLE_GPUNETIO_DEVICE_API) && \
    __has_include(<doca_version.h>) && __has_include(<doca_gpunetio_dev_verbs_cq.cuh>) && \
    __has_include(<doca_gpunetio_dev_verbs_onesided.cuh>)
#include <doca_version.h>
#if DOCA_VERSION_MAJOR > 3 || (DOCA_VERSION_MAJOR == 3 && DOCA_VERSION_MINOR >= 5)
#define NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE 1
#endif
#endif

#ifndef NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
#define NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE 0
#endif

#if defined(NIXL_ENABLE_GPUNETIO_DEVICE_API) && NIXL_ENABLE_GPUNETIO_DEVICE_API && \
    !NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
#error "NIXL_ENABLE_GPUNETIO_DEVICE_API=1 requires available DOCA 3.5 or newer device headers"
#endif

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE &&                                             \
    (defined(DOCA_GPUNETIO_DEV_VERBS_COMMON_H) || defined(DOCA_GPUNETIO_DEV_VERBS_QP_H)) && \
    !defined(DOCA_GPUNETIO_MLX5_WQE_SQ_SHIFT)
#if defined(NIXL_ENABLE_GPUNETIO_DEVICE_API) && NIXL_ENABLE_GPUNETIO_DEVICE_API
#error \
    "Legacy DOCA device headers are already loaded; include gpu/nixl_device.cuh before UCX device headers when GPUNETIO is enabled"
#else
// Preserve existing UCX-first consumers; native templates require SDK-first inclusion.
#undef NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
#define NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE 0
#endif
#endif

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
#include <cerrno>
#include <doca_gpunetio_dev_verbs_cq.cuh>
#include <doca_gpunetio_dev_verbs_onesided.cuh>
#endif

namespace nixl::gpu::impl::gpunetio::compat {

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE

static_assert(sizeof(doca_gpu_dev_verbs_ticket_t) == sizeof(uint64_t));

__device__ inline uint64_t
ticketToBits(doca_gpu_dev_verbs_ticket_t ticket) {
    uint64_t bits;
    __builtin_memcpy(&bits, &ticket, sizeof(bits));
    return bits;
}

__device__ inline doca_gpu_dev_verbs_ticket_t
ticketFromBits(uint64_t bits) {
    doca_gpu_dev_verbs_ticket_t ticket;
    __builtin_memcpy(&ticket, &bits, sizeof(ticket));
    return ticket;
}

// Same constant-field load as the SDK's own handler dispatch in doca_gpu_dev_verbs_submit,
// so it follows DOCA_GPUNETIO_VERBS_USE_LDG.
__device__ inline bool
usesGpuSmDoorbell(const doca_gpu_dev_verbs_qp *qp) {
    return static_cast<enum doca_gpu_dev_verbs_nic_handler>(
               doca_gpu_dev_verbs_load_const(reinterpret_cast<const int *>(&qp->nic_handler))) ==
        DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB;
}

#if !defined(NIXL_GPUNETIO_PUBLIC_FIFO_ONLY) || !NIXL_GPUNETIO_PUBLIC_FIFO_ONLY
// This internal SDK helper does not advance the CQ; independent CTA threads
// check every CQE before the leader advances the consumer index.
template<enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
             DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
         enum doca_gpu_dev_verbs_qp_type qp_type = DOCA_GPUNETIO_VERBS_QP_SQ>
__device__ int
nixl_gpunetio_dev_priv_poll_one_cq_at(doca_gpu_dev_verbs_cq *cq, uint64_t index) {
    return doca_priv_gpu_dev_verbs_poll_one_cq_device_at<resource_sharing_mode, qp_type>(cq, index);
}

#endif

__device__ inline bool
needsDump(const doca_gpu_dev_verbs_qp *qp) {
    return qp->need_mcst;
}

template<enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
             DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>
__device__ int
pollOne(doca_gpu_dev_verbs_qp *qp, uint64_t ticket_bits) {
    const auto ticket = ticketFromBits(ticket_bits);
    return doca_gpu_dev_verbs_poll_one_cq_at<resource_sharing_mode, DOCA_GPUNETIO_VERBS_QP_SQ>(
        qp, ticket);
}

#endif // NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE

} // namespace nixl::gpu::impl::gpunetio::compat

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_COMPAT_CUH
