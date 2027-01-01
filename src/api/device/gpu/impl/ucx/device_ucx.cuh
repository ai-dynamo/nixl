/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_UCX_DEVICE_UCX_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_UCX_DEVICE_UCX_CUH

#include <gpu/device_types.cuh>

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
// UCX 1.24 bundles older DOCA headers with the same guards as the installed SDK.
// Its endpoint layout is UCX-owned; adapt only the legacy wire helpers it uses.
namespace nixl::gpu::impl::ucx::detail {
__device__ __forceinline__ void
legacyRingDoorbell(uint64_t *doorbell, uint32_t qpn_ds, uint64_t producer) {
    doca_gpu_dev_verbs_wqe_ctrl_seg segment{};
    segment.qpn_ds = qpn_ds;
    segment.opmod_idx_opcode =
        doca_gpu_dev_verbs_bswap32(producer << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT);
    uint64_t value;
    __builtin_memcpy(&value, &segment, sizeof(value));
    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
#ifdef DOCA_GPUNETIO_VERBS_HAS_STORE_RELAXED_MMIO
    doca_gpu_dev_verbs_store_relaxed_mmio(doorbell, value);
#else
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*doorbell).store(
        value, cuda::memory_order_relaxed);
#endif
}

__device__ __forceinline__ void
legacyUpdateDoorbellRecord(uint32_t *record, uint32_t producer) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(*record).store(
        doca_gpu_dev_verbs_prepare_dbr(producer), cuda::memory_order_relaxed);
}
} // namespace nixl::gpu::impl::ucx::detail

// Limit the legacy spellings to UCX's include; preserve application macros.
#pragma push_macro("READ_ONCE")
#pragma push_macro("DOCA_GPUNETIO_IB_MLX5_WQE_SQ_SHIFT")
#pragma push_macro("DOCA_GPUNETIO_IB_MLX5_OPCODE_NOP")
#pragma push_macro("DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE")
#pragma push_macro("DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_FENCE")
#pragma push_macro("doca_gpunetio_ib_mlx5_wqe_ctrl_seg")
#pragma push_macro("doca_gpu_dev_common_ring_db")
#pragma push_macro("doca_gpu_dev_common_update_dbr")
#ifndef READ_ONCE
#define READ_ONCE(x) DOCA_GPUNETIO_VERBS_VOLATILE(x)
#endif
#undef DOCA_GPUNETIO_IB_MLX5_WQE_SQ_SHIFT
#define DOCA_GPUNETIO_IB_MLX5_WQE_SQ_SHIFT DOCA_GPUNETIO_MLX5_WQE_SQ_SHIFT
#undef DOCA_GPUNETIO_IB_MLX5_OPCODE_NOP
#define DOCA_GPUNETIO_IB_MLX5_OPCODE_NOP DOCA_GPUNETIO_MLX5_OPCODE_NOP
#undef DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE
#define DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE
#undef DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_FENCE
// The legacy FENCE is fence + initiator-small (0x80), not SDK FENCE (0x40).
static_assert(DOCA_GPUNETIO_MLX5_WQE_CTRL_SMALL_FENCE == 0x80);
#define DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_FENCE DOCA_GPUNETIO_MLX5_WQE_CTRL_SMALL_FENCE
#undef doca_gpunetio_ib_mlx5_wqe_ctrl_seg
#define doca_gpunetio_ib_mlx5_wqe_ctrl_seg doca_gpu_dev_verbs_wqe_ctrl_seg
#undef doca_gpu_dev_common_ring_db
#define doca_gpu_dev_common_ring_db ::nixl::gpu::impl::ucx::detail::legacyRingDoorbell
#undef doca_gpu_dev_common_update_dbr
#define doca_gpu_dev_common_update_dbr ::nixl::gpu::impl::ucx::detail::legacyUpdateDoorbellRecord
#endif

#include <ucp/api/device/ucp_device_impl.h>

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
#pragma pop_macro("doca_gpu_dev_common_update_dbr")
#pragma pop_macro("doca_gpu_dev_common_ring_db")
#pragma pop_macro("doca_gpunetio_ib_mlx5_wqe_ctrl_seg")
#pragma pop_macro("DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_FENCE")
#pragma pop_macro("DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE")
#pragma pop_macro("DOCA_GPUNETIO_IB_MLX5_OPCODE_NOP")
#pragma pop_macro("DOCA_GPUNETIO_IB_MLX5_WQE_SQ_SHIFT")
#pragma pop_macro("READ_ONCE")
#endif

#include <cassert>
#include <cstring>
#include <type_traits>

struct ucp_device_xfer_ctx;

namespace nixl::gpu::impl::ucx {

template<level_t level> struct ucsDeviceLevel;

template<> struct ucsDeviceLevel<level_t::THREAD> {
    static constexpr ucs_device_level_t value = UCS_DEVICE_LEVEL_THREAD;
};

template<> struct ucsDeviceLevel<level_t::WARP> {
    static constexpr ucs_device_level_t value = UCS_DEVICE_LEVEL_WARP;
};

template<> struct ucsDeviceLevel<level_t::BLOCK> {
    static constexpr ucs_device_level_t value = UCS_DEVICE_LEVEL_BLOCK;
};

template<> struct ucsDeviceLevel<level_t::GRID> {
    static constexpr ucs_device_level_t value = UCS_DEVICE_LEVEL_GRID;
};

__device__ inline uint64_t
toUcpFlags(uint64_t nixl_flags) noexcept {
    constexpr uint64_t all_known_nixl_flags{flags::defer};
    assert((nixl_flags & ~all_known_nixl_flags) == 0);

    uint64_t ucp_flags{UCP_DEVICE_FLAG_NODELAY};
    if (nixl_flags & flags::defer) {
        ucp_flags &= ~UCP_DEVICE_FLAG_NODELAY;
    }
    return ucp_flags;
}

/**
 * Convert the status of a *submission*, which is not the same mapping as a
 * completion poll. UCS_OK here means UCX accepted the operation, not that it
 * finished: the transfer is reported complete later, through getXferStatus.
 * Any non-error therefore reports NIXL_IN_PROG, and only getXferStatus is
 * allowed to return NIXL_SUCCESS.
 */
__device__ inline nixl_status_t
convertSubmitStatus(ucs_status_t status) {
    if (!UCS_STATUS_IS_ERR(status)) {
        return NIXL_IN_PROG;
    }
    printf("UCX returned error: %d\n", status);
    return NIXL_ERR_BACKEND;
}

__device__ inline ucp_device_request_t *
requestPtr(xferStatusH *xfer_status) {
    static_assert(sizeof(ucp_device_request_t) <= xfer_status_payload_size,
                  "transfer-status payload is too small for UCX device request");
    return xfer_status ? reinterpret_cast<ucp_device_request_t *>(xfer_status->storage) : nullptr;
}

__device__ inline ucp_device_local_mem_list_h
localMemList(nixlMemViewH mvh) {
    return static_cast<ucp_device_local_mem_list_h>(mvh);
}

__device__ inline ucp_device_remote_mem_list_h
remoteMemList(nixlMemViewH mvh) {
    return static_cast<ucp_device_remote_mem_list_h>(mvh);
}

template<typename Context>
inline constexpr bool supportsXferCtx =
    requires(Context &ctx, ucp_device_local_mem_list_h local, ucp_device_remote_mem_list_h remote) {
        ucp_device_prepare_xfer_ctx(local, 0, remote, 0, ctx);
        ucp_device_put<UCS_DEVICE_LEVEL_THREAD>(ctx, 0, 0, 0, 0, 0, nullptr);
    };

inline constexpr bool xferCtxAvailable = supportsXferCtx<::ucp_device_xfer_ctx>;

struct EmptyXferCtx {};

using xferCtx = std::conditional_t<xferCtxAvailable, ::ucp_device_xfer_ctx, EmptyXferCtx>;

template<typename Context>
__device__ inline nixl_status_t
prepareXferCtx(nixlMemViewH local,
               unsigned local_index,
               nixlMemViewH remote,
               unsigned channel_id,
               Context &ctx) {
    if constexpr (supportsXferCtx<Context>) {
        const auto status = ucp_device_prepare_xfer_ctx(
            localMemList(local), local_index, remoteMemList(remote), channel_id, ctx);
        return status == UCS_OK ? NIXL_SUCCESS : NIXL_ERR_INVALID_PARAM;
    } else {
        return NIXL_ERR_NOT_SUPPORTED;
    }
}

template<level_t level, typename Context>
__device__ inline nixl_status_t
put(const Context &ctx,
    size_t local_offset,
    unsigned remote_index,
    size_t remote_offset,
    size_t size,
    uint64_t flags,
    xferStatusH *xfer_status) {
    if constexpr (supportsXferCtx<Context>) {
        const auto status = ucp_device_put<ucsDeviceLevel<level>::value>(ctx,
                                                                         local_offset,
                                                                         remote_index,
                                                                         remote_offset,
                                                                         size,
                                                                         toUcpFlags(flags),
                                                                         requestPtr(xfer_status));
        return convertSubmitStatus(status);
    } else {
        return NIXL_ERR_NOT_SUPPORTED;
    }
}

template<level_t level>
__device__ nixl_status_t
getXferStatus(xferStatusH &xfer_status) {
    const auto status =
        ucp_device_progress_req<ucsDeviceLevel<level>::value>(requestPtr(&xfer_status));

    switch (status) {
    case UCS_OK:
        return NIXL_SUCCESS;
    case UCS_INPROGRESS:
        return NIXL_IN_PROG;
    default:
        return NIXL_ERR_BACKEND;
    }
}

template<level_t level>
__device__ nixl_status_t
put(const memViewElem &src,
    const memViewElem &dst,
    size_t size,
    unsigned channel_id,
    uint64_t flags,
    xferStatusH *xfer_status) {
    auto src_mem_list = localMemList(src.mvh);
    auto dst_mem_list = remoteMemList(dst.mvh);
    const auto status = ucp_device_put<ucsDeviceLevel<level>::value>(src_mem_list,
                                                                     src.index,
                                                                     src.offset,
                                                                     dst_mem_list,
                                                                     dst.index,
                                                                     dst.offset,
                                                                     size,
                                                                     channel_id,
                                                                     toUcpFlags(flags),
                                                                     requestPtr(xfer_status));
    return convertSubmitStatus(status);
}

template<typename Channel>
inline constexpr bool notif_api_available = requires(ucp_device_local_mem_list_h local,
                                                     ucp_device_remote_mem_list_h remote,
                                                     Channel channel,
                                                     uint32_t *notif,
                                                     ucp_device_request_t *req) {
    ucp_device_put_with_notif<UCS_DEVICE_LEVEL_THREAD>(
        local, 0, 0, remote, 0, 0, 1, 0, channel, 0, req);
    ucp_device_read_notif(remote, 0, channel, 0, notif);
};

static_assert(notif_api_available<unsigned>,
              "The NIXL UCX GPU device backend requires UCX device put and read notification APIs");

/** Post one write whose receive completion carries an immutable 32-bit value. */
template<level_t level, typename Channel>
__device__ nixl_status_t
putWithNotif(const memViewElem &src,
             const memViewElem &dst,
             size_t size,
             uint32_t notif,
             Channel channel_id,
             uint64_t flags,
             xferStatusH *xfer_status) {
    const auto status =
        ucp_device_put_with_notif<ucsDeviceLevel<level>::value>(localMemList(src.mvh),
                                                                src.index,
                                                                src.offset,
                                                                remoteMemList(dst.mvh),
                                                                dst.index,
                                                                dst.offset,
                                                                size,
                                                                notif,
                                                                channel_id,
                                                                toUcpFlags(flags),
                                                                requestPtr(xfer_status));
    return status == UCS_ERR_UNSUPPORTED ? NIXL_ERR_NOT_SUPPORTED : convertSubmitStatus(status);
}

template<typename Channel>
__device__ nixl_status_t
readNotif(nixlMemViewH mvh,
          size_t index,
          Channel channel_id,
          uint64_t notif_index,
          uint32_t &notif) {
    switch (ucp_device_read_notif(remoteMemList(mvh), index, channel_id, notif_index, &notif)) {
    case UCS_OK:
        return NIXL_SUCCESS;
    case UCS_INPROGRESS:
        return NIXL_IN_PROG;
    case UCS_ERR_INVALID_PARAM:
        return NIXL_ERR_INVALID_PARAM;
    case UCS_ERR_UNSUPPORTED:
        return NIXL_ERR_NOT_SUPPORTED;
    default:
        return NIXL_ERR_BACKEND;
    }
}

template<level_t level>
__device__ nixl_status_t
atomicAdd(uint64_t value,
          const memViewElem &counter,
          unsigned channel_id,
          uint64_t flags,
          xferStatusH *xfer_status) {
    auto mem_list = remoteMemList(counter.mvh);
    const auto status =
        ucp_device_counter_inc<ucsDeviceLevel<level>::value>(value,
                                                             mem_list,
                                                             counter.index,
                                                             counter.offset,
                                                             channel_id,
                                                             toUcpFlags(flags),
                                                             requestPtr(xfer_status));
    return convertSubmitStatus(status);
}

__device__ inline void *
getPtr(nixlMemViewH mvh, size_t index) {
    auto mem_list = remoteMemList(mvh);
    void *ptr = nullptr;
    ucp_device_get_ptr(mem_list, index, &ptr);
    return ptr;
}

// PUSH was introduced with ucp_device_flush. Probe the flag without making a
// device-function call in this host-side constant expression.
template<level_t level, typename UcpFlags = ucp_device_flags_t>
inline constexpr bool flush_supported = requires { UcpFlags::UCP_DEVICE_FLAG_PUSH; };

template<level_t level, typename UcpFlags = ucp_device_flags_t>
__device__ nixl_status_t
flush(const nixlMemViewH &remote, unsigned channel_id, xferStatusH *) {
    if constexpr (flush_supported<level, UcpFlags>) {
        constexpr auto ucs_level = ucsDeviceLevel<level>::value;
        const auto status = ucp_device_flush<ucs_level>(
            remoteMemList(remote), channel_id, UcpFlags::UCP_DEVICE_FLAG_PUSH);
        if (status == UCS_OK) [[likely]] {
            return NIXL_SUCCESS;
        }
        return NIXL_ERR_BACKEND;
    } else {
        return NIXL_ERR_NOT_SUPPORTED;
    }
}

} // namespace nixl::gpu::impl::ucx

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_UCX_DEVICE_UCX_CUH
