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
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_DEVICE_DISPATCH_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_DEVICE_DISPATCH_CUH

#include <cassert>

#include <gpu/device_types.cuh>
#include <gpu/impl/level_utils.cuh>

// Select the enabled DOCA SDK before UCX can include its bundled legacy headers.
#include <gpu/impl/gpunetio/device_gpunetio.cuh>

namespace nixl::gpu::impl::gpunetio {
inline constexpr bool available = NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE;
}

#if __has_include(<ucp/api/device/ucp_device_impl.h>)
#include <gpu/impl/ucx/device_ucx.cuh>

namespace nixl::gpu::impl::ucx {
inline constexpr bool available = true;
} // namespace nixl::gpu::impl::ucx
#else
namespace nixl::gpu::impl::ucx {

inline constexpr bool available = false;

template<level_t level>
__device__ nixl_status_t
getXferStatus(xferStatusH &) {
    return NIXL_ERR_NOT_SUPPORTED;
}

template<level_t level>
__device__ nixl_status_t
put(const memViewElem &, const memViewElem &, size_t, unsigned, uint64_t, xferStatusH *) {
    return NIXL_ERR_NOT_SUPPORTED;
}

template<level_t level>
__device__ nixl_status_t
putWithNotif(const memViewElem &,
             const memViewElem &,
             size_t,
             uint32_t,
             unsigned,
             uint64_t,
             xferStatusH *) {
    return NIXL_ERR_NOT_SUPPORTED;
}

__device__ inline nixl_status_t
readNotif(nixlMemViewH, size_t, unsigned, uint64_t, uint32_t &) {
    return NIXL_ERR_NOT_SUPPORTED;
}

template<level_t level>
__device__ nixl_status_t
atomicAdd(uint64_t, const memViewElem &, unsigned, uint64_t, xferStatusH *) {
    return NIXL_ERR_NOT_SUPPORTED;
}

__device__ inline void *
getPtr(nixlMemViewH, size_t) {
    return nullptr;
}

template<level_t level>
__device__ nixl_status_t
flush(const nixlMemViewH &, unsigned, xferStatusH *) {
    return NIXL_ERR_NOT_SUPPORTED;
}

} // namespace nixl::gpu::impl::ucx
#endif

// The proxy implementation needs only CUDA, so unlike the UCX arm it is always
// present and needs no capability gate.
#include "proxy/device_proxy.cuh"

namespace nixl::gpu::impl {

namespace detail {

    __device__ __forceinline__ const memViewWrapper *
    asDeviceMemView(nixlMemViewH handle) {
        return static_cast<const memViewWrapper *>(handle);
    }

    template<exec_mode_t mode>
    inline constexpr bool buildable = (mode != exec_mode_t::UCX_DIRECT || ucx::available) &&
        (mode != exec_mode_t::GPUNETIO_DIRECT || gpunetio::available);

    template<exec_mode_t mode>
    __device__ __forceinline__ exec_mode_t
    executionMode(const memViewWrapper &view) {
        static_assert(buildable<mode>,
                      "The selected execution mode needs its GPU device API: UCX_DIRECT needs "
                      "UCX device headers; GPUNETIO_DIRECT needs DOCA 3.5 or newer device headers "
                      "included before legacy UCX headers, and must not be explicitly disabled");
        if constexpr (mode == exec_mode_t::DYNAMIC) {
            return view.execution_mode;
        } else {
            assert(view.execution_mode == mode);
            return mode;
        }
    }

    template<exec_mode_t mode>
    __device__ __forceinline__ exec_mode_t
    executionMode(const xferStatusH &status) {
        static_assert(buildable<mode>,
                      "The selected execution mode needs its GPU device API: UCX_DIRECT needs "
                      "UCX device headers; GPUNETIO_DIRECT needs DOCA 3.5 or newer device headers "
                      "included before legacy UCX headers, and must not be explicitly disabled");
        if constexpr (mode == exec_mode_t::DYNAMIC) {
            return status.mode;
        } else {
            return mode;
        }
    }

    /** Tag accepted (NIXL_IN_PROG) submissions for a DYNAMIC getXferStatus. */
    template<level_t level, exec_mode_t mode>
    __device__ __forceinline__ void
    writeExecutionMode(xferStatusH *status,
                       nixl_status_t submission_status,
                       exec_mode_t execution_mode) {
        if constexpr (mode == exec_mode_t::DYNAMIC) {
            if (status != nullptr && submission_status >= 0 && isLeader<level>()) {
                status->mode = execution_mode;
            }
            // Collective pollers share the leader's tag.
            sync<level>();
        }
    }

} // namespace detail

template<level_t level, exec_mode_t mode>
__device__ nixl_status_t
getXferStatus(xferStatusH &xfer_status) {
    switch (detail::executionMode<mode>(xfer_status)) {
    case exec_mode_t::UCX_DIRECT:
        return ucx::getXferStatus<level>(xfer_status);
    case exec_mode_t::PROXY:
        return proxy::getXferStatus<level>(xfer_status);
    case exec_mode_t::GPUNETIO_DIRECT:
        return gpunetio::getXferStatus<level>(xfer_status);
    default:
        return NIXL_ERR_INVALID_PARAM;
    }
}

template<level_t level, exec_mode_t mode>
__device__ nixl_status_t
put(const memViewElem &src,
    const memViewElem &dst,
    size_t size,
    unsigned channel_id,
    uint64_t flags,
    xferStatusH *xfer_status) {
    if (!src.mvh || !dst.mvh) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto *src_view = detail::asDeviceMemView(src.mvh);
    const auto *dst_view = detail::asDeviceMemView(dst.mvh);
    const memViewElem backend_src{src_view->backend_memview, src.index, src.offset};
    const memViewElem backend_dst{dst_view->backend_memview, dst.index, dst.offset};

    // The destination decides: it is the view that names the peer.
    const exec_mode_t execution_mode = detail::executionMode<mode>(*dst_view);
    nixl_status_t status;
    if (execution_mode == exec_mode_t::UCX_DIRECT) {
        status = ucx::put<level>(backend_src, backend_dst, size, channel_id, flags, xfer_status);
    } else if (execution_mode == exec_mode_t::PROXY) {
        status = proxy::put<level>(backend_src, backend_dst, size, channel_id, flags, xfer_status);
    } else if (execution_mode == exec_mode_t::GPUNETIO_DIRECT) {
        return NIXL_ERR_NOT_SUPPORTED;
    } else {
        status = NIXL_ERR_INVALID_PARAM;
    }
    detail::writeExecutionMode<level, mode>(xfer_status, status, execution_mode);
    return status;
}

template<level_t level, exec_mode_t mode>
__device__ nixl_status_t
get(const memViewElem &dst,
    const memViewElem &src,
    size_t size,
    unsigned channel_id,
    uint64_t flags,
    xferStatusH *status) {
    if (!src.mvh || !dst.mvh) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto *remote = detail::asDeviceMemView(src.mvh);
    const auto *local = detail::asDeviceMemView(dst.mvh);
    const auto execution_mode = detail::executionMode<mode>(*remote);
    if (execution_mode != exec_mode_t::GPUNETIO_DIRECT) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (local->execution_mode != execution_mode) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return gpunetio::get<level>({local->backend_memview, dst.index, dst.offset},
                                {remote->backend_memview, src.index, src.offset},
                                size,
                                channel_id,
                                flags,
                                status);
}

template<level_t level, exec_mode_t mode>
__device__ nixl_status_t
putWithNotif(const memViewElem &src,
             const memViewElem &dst,
             size_t size,
             uint32_t notif,
             unsigned channel_id,
             uint64_t flags,
             xferStatusH *xfer_status) {
    if (!src.mvh || !dst.mvh) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto *src_view = detail::asDeviceMemView(src.mvh);
    const auto *dst_view = detail::asDeviceMemView(dst.mvh);
    const memViewElem backend_src{src_view->backend_memview, src.index, src.offset};
    const memViewElem backend_dst{dst_view->backend_memview, dst.index, dst.offset};

    // The destination decides: it is the view that names the peer.
    const exec_mode_t execution_mode = detail::executionMode<mode>(*dst_view);
    nixl_status_t status;
    if (execution_mode == exec_mode_t::UCX_DIRECT) {
        if (detail::executionMode<mode>(*src_view) == exec_mode_t::UCX_DIRECT) {
            status = ucx::putWithNotif<level>(
                backend_src, backend_dst, size, notif, channel_id, flags, xfer_status);
        } else {
            status = NIXL_ERR_NOT_SUPPORTED;
        }
    } else if (execution_mode == exec_mode_t::PROXY ||
               execution_mode == exec_mode_t::GPUNETIO_DIRECT) {
        status = NIXL_ERR_NOT_SUPPORTED;
    } else {
        status = NIXL_ERR_INVALID_PARAM;
    }

    detail::writeExecutionMode<level, mode>(xfer_status, status, execution_mode);
    return status;
}

template<exec_mode_t mode>
__device__ nixl_status_t
readNotif(nixlMemViewH mvh,
          size_t index,
          unsigned channel_id,
          uint64_t notif_index,
          uint32_t &notif) {
    if (!mvh) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto *view = detail::asDeviceMemView(mvh);

    switch (detail::executionMode<mode>(*view)) {
    case exec_mode_t::UCX_DIRECT:
        return ucx::readNotif(view->backend_memview, index, channel_id, notif_index, notif);
    case exec_mode_t::PROXY:
    case exec_mode_t::GPUNETIO_DIRECT:
        return NIXL_ERR_NOT_SUPPORTED;
    default:
        return NIXL_ERR_INVALID_PARAM;
    }
}

template<level_t level, exec_mode_t mode>
__device__ nixl_status_t
atomicAdd(uint64_t value,
          const memViewElem &counter,
          unsigned channel_id,
          uint64_t flags,
          xferStatusH *xfer_status) {
    if (!counter.mvh) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto *view = detail::asDeviceMemView(counter.mvh);
    const memViewElem backend_counter{view->backend_memview, counter.index, counter.offset};

    const exec_mode_t execution_mode = detail::executionMode<mode>(*view);
    nixl_status_t status;
    if (execution_mode == exec_mode_t::UCX_DIRECT) {
        status = ucx::atomicAdd<level>(value, backend_counter, channel_id, flags, xfer_status);
    } else if (execution_mode == exec_mode_t::PROXY) {
        status = proxy::atomicAdd<level>(value, backend_counter, channel_id, flags, xfer_status);
    } else if (execution_mode == exec_mode_t::GPUNETIO_DIRECT) {
        return NIXL_ERR_NOT_SUPPORTED;
    } else {
        status = NIXL_ERR_INVALID_PARAM;
    }
    detail::writeExecutionMode<level, mode>(xfer_status, status, execution_mode);
    return status;
}

template<exec_mode_t mode>
__device__ inline void *
getPtr(nixlMemViewH mvh, size_t index) {
    const auto *view = detail::asDeviceMemView(mvh);
    switch (detail::executionMode<mode>(*view)) {
    case exec_mode_t::UCX_DIRECT:
        return ucx::getPtr(view->backend_memview, index);
    case exec_mode_t::PROXY:
        return proxy::getPtr(view->backend_memview, index);
    default:
        return nullptr;
    }
}

template<level_t level, exec_mode_t mode>
__device__ nixl_status_t
flush(const nixlMemViewH &remote, unsigned channel_id, xferStatusH *xfer_status) {
    if (!remote) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto *view = detail::asDeviceMemView(remote);
    const exec_mode_t execution_mode = detail::executionMode<mode>(*view);
    nixl_status_t status;

    switch (execution_mode) {
    case exec_mode_t::UCX_DIRECT:
        status = ucx::flush<level>(view->backend_memview, channel_id, xfer_status);
        break;
    case exec_mode_t::PROXY:
    case exec_mode_t::GPUNETIO_DIRECT:
        status = NIXL_ERR_NOT_SUPPORTED;
        break;
    default:
        status = NIXL_ERR_INVALID_PARAM;
        break;
    }

    detail::writeExecutionMode<level, mode>(xfer_status, status, execution_mode);
    return status;
}

} // namespace nixl::gpu::impl

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_DEVICE_DISPATCH_CUH
