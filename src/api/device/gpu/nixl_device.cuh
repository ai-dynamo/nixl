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
/**
 * @file nixl_device.cuh
 * @brief GPU Device API for in-kernel memory transfers
 *
 * Include this header from CUDA device code. The namespaced nixl::gpu API is
 * the canonical interface; the nixlPut / nixlGpuGetXferStatus wrappers keep
 * the original C-style names.
 */

#ifndef NIXL_SRC_API_DEVICE_GPU_NIXL_DEVICE_CUH
#define NIXL_SRC_API_DEVICE_GPU_NIXL_DEVICE_CUH

#include <gpu/impl/device_dispatch.cuh>

namespace nixl::gpu {

/**
 * @brief Get the status of the transfer request.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param xfer_status [in]  Status of the transfer.
 *
 * @return NIXL_SUCCESS     The request has completed, no more operations are
 *                          in progress.
 * @return NIXL_IN_PROG     One or more operations in the request have not
 *                          completed.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
getXferStatus(xferStatusH &xfer_status) {
    return impl::getXferStatus<level, mode>(xfer_status);
}

/**
 * @brief Post a single-region memory transfer from local to remote GPU.
 *
 * This function creates and posts a transfer request using memory view
 * elements @a src and @a dst.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param src         [in]  Source memory view element
 * @param dst         [in]  Destination memory view element
 * @param size        [in]  Size in bytes to transfer
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle
 *                            (use @ref nixl::gpu::getXferStatus)
 *
 * @return NIXL_IN_PROG     Transfer posted successfully.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
put(const memViewElem &src,
    const memViewElem &dst,
    size_t size,
    unsigned channel_id = 0,
    uint64_t flags = 0,
    xferStatusH *xfer_status = nullptr) {
    return impl::put<level, mode>(src, dst, size, channel_id, flags, xfer_status);
}

inline constexpr bool xferCtxAvailable = impl::ucx::xferCtxAvailable;

/** @brief Prepared GPU transfer context for a pair of views and channel. */
struct xferCtx {
    impl::ucx::xferCtx ucx;
};

/**
 * @brief Prepare a UCX_DIRECT transfer from a fixed local entry to varying peers.
 *
 * Both views must remain valid until submitted transfers complete.
 * Returns NIXL_ERR_NOT_SUPPORTED for other execution modes or older UCX headers.
 */
template<exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ inline nixl_status_t
prepareXferCtx(nixlMemViewH local,
               unsigned local_index,
               nixlMemViewH remote,
               unsigned channel_id,
               xferCtx &ctx) {
    if (local == nullptr || remote == nullptr) {
        return NIXL_ERR_INVALID_PARAM;
    }

    const auto *local_view = impl::detail::asDeviceMemView(local);
    const auto *remote_view = impl::detail::asDeviceMemView(remote);
    if ((mode != exec_mode_t::DYNAMIC && mode != exec_mode_t::UCX_DIRECT) ||
        local_view->execution_mode != exec_mode_t::UCX_DIRECT ||
        remote_view->execution_mode != exec_mode_t::UCX_DIRECT) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    return impl::ucx::prepareXferCtx(local_view->backend_memview,
                                     local_index,
                                     remote_view->backend_memview,
                                     channel_id,
                                     ctx.ucx);
}

/** @brief Prepare a transfer context for local entry zero. */
template<exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ inline nixl_status_t
prepareXferCtx(nixlMemViewH local, nixlMemViewH remote, unsigned channel_id, xferCtx &ctx) {
    return prepareXferCtx<mode>(local, 0, remote, channel_id, ctx);
}

/**
 * @brief Submit a PUT to a remote entry using a prepared transfer context.
 *
 * The handle must point to device-accessible storage initialized by prepareXferCtx
 * and remain valid for the duration of this call. The backing views must remain
 * valid until all submitted transfers complete.
 * Offsets and size must fit their entries. Poll a request using the same
 * execution mode as the submission.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ inline nixl_status_t
put(xferCtxH ctx,
    size_t local_offset,
    unsigned remote_index,
    size_t remote_offset,
    size_t size,
    uint64_t flags = 0,
    xferStatusH *xfer_status = nullptr) {
    if (ctx == nullptr) {
        return NIXL_ERR_INVALID_PARAM;
    }

    if constexpr (mode != exec_mode_t::DYNAMIC && mode != exec_mode_t::UCX_DIRECT) {
        return NIXL_ERR_NOT_SUPPORTED;
    } else {
        const auto status = impl::ucx::put<level>(
            ctx->ucx, local_offset, remote_index, remote_offset, size, flags, xfer_status);
        impl::detail::writeExecutionMode<level, mode>(xfer_status, status, exec_mode_t::UCX_DIRECT);
        return status;
    }
}

/**
 * @brief Post a single-region memory transfer from local to remote GPU.
 *
 * This function creates and posts a transfer request using memory view
 * elements @a src and @a dst.
 * The write carries @a notif, a 32-bit value that the receiver can read
 * with readNotif() on the same channel.
 *
 * For each peer and channel, the sender must not exceed the receiver's
 * configured notification limit. Once the limit is reached, the sender
 * must wait for the receiver to finish reading those notifications before
 * sending more on that channel.
 *
 * @tparam level    Level of cooperation of the transfer.
 * @tparam mode     Execution mode. DYNAMIC (default) reads it from the memory view at
 *                  run time. A fixed mode must match the view.
 *
 * @param src         [in]  Source memory view element
 * @param dst         [in]  Destination memory view element
 * @param size        [in]  Size in bytes to transfer
 * @param notif       [in]  32-bit notification value
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle for getXferStatus()
 *
 * @return NIXL_IN_PROG     Transfer posted successfully.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 * @return NIXL_ERR_INVALID_PARAM Either memory view handle is null or the destination
 *                                has an invalid execution mode.
 * @return NIXL_ERR_NOT_SUPPORTED The destination uses PROXY or GPUNETIO_DIRECT,
 *                                a UCX_DIRECT destination is paired with a non-UCX_DIRECT
 *                                source, or the backend does not support notifications.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
putWithNotif(const memViewElem &src,
             const memViewElem &dst,
             size_t size,
             uint32_t notif,
             unsigned channel_id = 0,
             uint64_t flags = 0,
             xferStatusH *xfer_status = nullptr) {
    return impl::putWithNotif<level, mode>(src, dst, size, notif, channel_id, flags, xfer_status);
}

/**
 * @brief Attempt to read a notification from a peer on a channel using a single thread.
 *
 * Each reader maintains its own absolute notification index for that peer and channel.
 * If the notification is pending, NIXL returns NIXL_IN_PROG and leaves @a notif
 * unchanged. The application retries with the same @a notif_index.
 * When the notification is ready, NIXL writes its value to @a notif and returns
 * NIXL_SUCCESS. The application increments its index by one to read the next
 * notification.
 *
 * On NIXL_SUCCESS, the data written by the corresponding putWithNotif()
 * and all preceding puts to the same peer on the same channel is visible
 * to the calling thread. Other threads must synchronize with the calling
 * thread before accessing that data.
 *
 * The receiver must successfully read each notification at least once
 * to make room for new notifications.
 * A notification remains outstanding and available for repeated reads
 * until all intended readers have finished reading it, provided the
 * sender respects the configured limit of outstanding notifications.
 * If the sender exceeds this limit for a peer and channel, unread
 * notifications may be lost.
 *
 * @tparam mode  DYNAMIC selects the execution mode from the peer's memory view.
 *               A fixed mode must match the view.
 *
 * @param mvh         [in]  Receiver's remote memory view handle
 * @param index       [in]  Index of the sender's entry in the memory view
 * @param channel_id  [in]  Channel the sender used for putWithNotif()
 * @param notif_index [in]  Absolute index of the notification to read
 * @param notif       [out] 32-bit value supplied by the sender, written only on success
 *
 * @return NIXL_SUCCESS The notification was read.
 * @return NIXL_IN_PROG The notification is pending.
 * @return NIXL_ERR_INVALID_PARAM @a mvh is null, the view has an invalid execution mode,
 *                                or the backend reports an invalid parameter.
 * @return NIXL_ERR_NOT_SUPPORTED The view uses PROXY or GPUNETIO_DIRECT, or the backend
 *                                does not support notifications.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
readNotif(nixlMemViewH mvh,
          size_t index,
          unsigned channel_id,
          uint64_t notif_index,
          uint32_t &notif) {
    return impl::readNotif<mode>(mvh, index, channel_id, notif_index, notif);
}

/**
 * @brief Post a single-region memory transfer from remote to local GPU.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param dst         [in]  Destination (local) memory view element
 * @param src         [in]  Source (remote) memory view element
 * @param size        [in]  Size in bytes to transfer
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle
 *                            (use @ref nixl::gpu::getXferStatus)
 *
 * @return NIXL_IN_PROG Transfer posted successfully.
 * @return NIXL_ERR_NOT_SUPPORTED The backend does not support GET.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
get(const memViewElem &dst,
    const memViewElem &src,
    size_t size,
    unsigned channel_id = 0,
    uint64_t flags = 0,
    xferStatusH *xfer_status = nullptr) {
    return impl::get<level, mode>(dst, src, size, channel_id, flags, xfer_status);
}

/**
 * @brief Atomic add to remote GPU memory.
 *
 * This function performs an atomic increment on a remote counter.
 * The increment is visible only after previous writes complete.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param value       [in]  Value to add to the counter
 * @param counter     [in]  Counter memory view element
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle
 *                            (use @ref nixl::gpu::getXferStatus)
 *
 * @return NIXL_IN_PROG     Atomic add posted successfully.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
atomicAdd(uint64_t value,
          const memViewElem &counter,
          unsigned channel_id = 0,
          uint64_t flags = 0,
          xferStatusH *xfer_status = nullptr) {
    return impl::atomicAdd<level, mode>(value, counter, channel_id, flags, xfer_status);
}

/**
 * @brief Get a local pointer to remote memory.
 *
 * This function returns a local pointer to the mapped memory of the
 * remote memory view handle at the given index.
 * The memory view must be prepared on the host using
 * @ref nixlAgent::prepMemView.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param mvh    [in]  Memory view handle (remote buffers)
 * @param index  [in]  Index in the memory view
 *
 * @return Pointer to the mapped memory, or nullptr if not available.
 */
template<exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ inline void *
getPtr(nixlMemViewH mvh, size_t index) {
    return impl::getPtr<mode>(mvh, index);
}

/**
 * @brief Post a flush of all outstanding operations through a channel.
 *
 * @tparam level    Level of cooperation of the flush operation.
 * @tparam mode     Execution mode; DYNAMIC reads it from the memory view,
 *                  a fixed mode must match the view.
 * @param remote     [in] Remote memory view to flush.
 * @param channel_id [in] Channel used by the preceding operations.
 * @param xfer_status [out] Status handle (use @ref nixl::gpu::getXferStatus).
 *
 * @return NIXL_SUCCESS           All prior operations completed immediately.
 * @return NIXL_IN_PROG           Flush posted successfully.
 * @return NIXL_ERR_BACKEND       An error occurred in the backend.
 * @return NIXL_ERR_NOT_SUPPORTED Backend or execution mode does not support flush.
 * @return NIXL_ERR_INVALID_PARAM The view has an invalid execution mode.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
flush(const nixlMemViewH &remote, unsigned channel_id, xferStatusH &xfer_status) {
    return impl::flush<level, mode>(remote, channel_id, &xfer_status);
}

} // namespace nixl::gpu

/**
 * @brief Get the status of the transfer request.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param xfer_status [in]  Status of the transfer.
 *
 * @return NIXL_SUCCESS     The request has completed, no more operations are
 *                          in progress.
 * @return NIXL_IN_PROG     One or more operations in the request have not
 *                          completed.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<nixl_gpu_level_t level = nixl_gpu_level_t::THREAD,
         nixl::gpu::exec_mode_t mode = nixl::gpu::exec_mode_t::DYNAMIC>
__device__ nixl_status_t
nixlGpuGetXferStatus(nixlGpuXferStatusH &xfer_status) {
    return nixl::gpu::getXferStatus<level, mode>(xfer_status);
}

/**
 * @brief Post a single-region memory transfer from local to remote GPU.
 *
 * This function creates and posts a transfer request using memory view
 * elements @a src and @a dst.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param src         [in]  Source memory view element
 * @param dst         [in]  Destination memory view element
 * @param size        [in]  Size in bytes to transfer
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle
 *                            (use @ref nixlGpuGetXferStatus)
 *
 * @return NIXL_IN_PROG     Transfer posted successfully.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<nixl_gpu_level_t level = nixl_gpu_level_t::THREAD,
         nixl::gpu::exec_mode_t mode = nixl::gpu::exec_mode_t::DYNAMIC>
__device__ nixl_status_t
nixlPut(const nixlMemViewElem &src,
        const nixlMemViewElem &dst,
        size_t size,
        unsigned channel_id = 0,
        uint64_t flags = 0,
        nixlGpuXferStatusH *xfer_status = nullptr) {
    return nixl::gpu::put<level, mode>(src, dst, size, channel_id, flags, xfer_status);
}

/**
 * @brief Atomic add to remote GPU memory.
 *
 * This function performs an atomic increment on a remote counter.
 * The increment is visible only after previous writes complete.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param value       [in]  Value to add to the counter
 * @param counter     [in]  Counter memory view element
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle
 *                            (use @ref nixlGpuGetXferStatus)
 *
 * @return NIXL_IN_PROG     Atomic add posted successfully.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<nixl_gpu_level_t level = nixl_gpu_level_t::THREAD,
         nixl::gpu::exec_mode_t mode = nixl::gpu::exec_mode_t::DYNAMIC>
__device__ nixl_status_t
nixlAtomicAdd(uint64_t value,
              const nixlMemViewElem &counter,
              unsigned channel_id = 0,
              uint64_t flags = 0,
              nixlGpuXferStatusH *xfer_status = nullptr) {
    return nixl::gpu::atomicAdd<level, mode>(value, counter, channel_id, flags, xfer_status);
}

/**
 * @brief Get a local pointer to remote memory.
 *
 * This function returns a local pointer to the mapped memory of the
 * remote memory view handle at the given index.
 * The memory view must be prepared on the host using
 * @ref nixlAgent::prepMemView.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param mvh    [in]  Memory view handle (remote buffers)
 * @param index  [in]  Index in the memory view
 *
 * @return Pointer to the mapped memory, or nullptr if not available.
 */
template<nixl::gpu::exec_mode_t mode = nixl::gpu::exec_mode_t::DYNAMIC>
__device__ inline void *
nixlGetPtr(nixlMemViewH mvh, size_t index) {
    return nixl::gpu::getPtr<mode>(mvh, index);
}

#endif // NIXL_SRC_API_DEVICE_GPU_NIXL_DEVICE_CUH
