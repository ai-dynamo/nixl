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

/**
 * @brief Post a single-region memory transfer from local to remote GPU.
 *
 * This function creates and posts a transfer request using memory view
 * elements @a src and @a dst.
 * The write carries @a notif, a 32-bit value that the receiver can read
 * with @ref nixl::gpu::pollNotif on the same channel.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param src         [in]  Source memory view element
 * @param dst         [in]  Destination memory view element
 * @param size        [in]  Size in bytes to transfer
 * @param notif       [in]  32-bit notification value
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle
 *                            (use @ref nixl::gpu::getXferStatus)
 *
 * @return NIXL_IN_PROG     Transfer posted successfully.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 * @return NIXL_ERR_INVALID_PARAM Invalid memory view or execution mode.
 * @return NIXL_ERR_NOT_SUPPORTED Notifications are unavailable for these views.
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
 * @brief Poll once for a notification from a peer on a channel.
 *
 * Each reader maintains its own absolute notification index for that peer and channel.
 * If the notification is pending, NIXL returns NIXL_IN_PROG and leaves @a notif
 * unchanged. The application retries with the same @a notif_index.
 * When the notification is ready, NIXL writes its value to @a notif and returns
 * NIXL_SUCCESS. The application increments its index by one to poll for the next
 * notification.
 *
 * @tparam level Polling scope. Use THREAD.
 * @tparam mode  DYNAMIC selects the execution mode from the peer's memory view.
 *               A fixed mode must match the view.
 *
 * @param peer        [in]  The receiver sets `peer.mvh` to its remote memory view and
 *                          `peer.index` to the sender's entry in that view. The offset is unused.
 * @param channel_id  [in]  Channel the sender used for @ref nixl::gpu::putWithNotif
 * @param notif_index [in]  Absolute index of the notification to poll
 * @param notif       [out] 32-bit value supplied by the sender, written only on success
 *
 * @return NIXL_SUCCESS The notification was written to @a notif.
 * @return NIXL_IN_PROG The notification is pending.
 * @return NIXL_ERR_INVALID_PARAM An argument is invalid.
 * @return NIXL_ERR_NOT_SUPPORTED The backend or polling scope does not support notifications.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
pollNotif(const memViewElem &peer,
          unsigned channel_id,
          uint64_t notif_index,
          uint32_t &notif) {
    return impl::pollNotif<level, mode>(peer, channel_id, notif_index, notif);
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
 * @brief Flush all outstanding operations posted through a channel.
 * Block until prior operations on the remote view's channel complete.
 *
 * @tparam level    Level of cooperation of the flush operation.
 * @tparam mode     Execution mode; DYNAMIC reads it from the memory view,
 *                  a fixed mode must match the view.
 * @param remote     [in] Remote memory view to flush.
 * @param channel_id [in] Channel used by the preceding operations.
 *
 * @return NIXL_SUCCESS           All prior operations on the channel completed.
 * @return NIXL_ERR_BACKEND       An error occurred in the backend.
 * @return NIXL_ERR_NOT_SUPPORTED Backend or execution mode does not support flush.
 * @return NIXL_ERR_INVALID_PARAM The view has an invalid execution mode.
 */
template<level_t level = level_t::THREAD, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
flush(const nixlMemViewH &remote, unsigned channel_id = 0) {
    return impl::flush<level, mode>(remote, channel_id);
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
         nixl_device_exec_mode_t mode = nixl_device_exec_mode_t::DYNAMIC>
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
         nixl_device_exec_mode_t mode = nixl_device_exec_mode_t::DYNAMIC>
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
 * @brief Post a single-region memory transfer from local to remote GPU.
 *
 * This function creates and posts a transfer request using memory view
 * elements @a src and @a dst.
 * The write carries @a notif, a 32-bit value that the receiver can read
 * with @ref nixlPollNotif on the same channel.
 *
 * @tparam mode     Execution mode; DYNAMIC (default) reads it from the memory view at run
 *                  time, a fixed mode must match the view.
 *
 * @param src         [in]  Source memory view element
 * @param dst         [in]  Destination memory view element
 * @param size        [in]  Size in bytes to transfer
 * @param notif       [in]  32-bit notification value
 * @param channel_id  [in]  Channel ID to use for the transfer
 * @param flags       [in]  Transfer flags
 * @param xfer_status [in,out] Optional status handle
 *                            (use @ref nixlGpuGetXferStatus)
 *
 * @return NIXL_IN_PROG     Transfer posted successfully.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 * @return NIXL_ERR_INVALID_PARAM Invalid memory view or execution mode.
 * @return NIXL_ERR_NOT_SUPPORTED Notifications are unavailable for these views.
 */
template<nixl_gpu_level_t level = nixl_gpu_level_t::THREAD,
         nixl_device_exec_mode_t mode = nixl_device_exec_mode_t::DYNAMIC>
__device__ nixl_status_t
nixlPutWithNotif(const nixlMemViewElem &src,
                 const nixlMemViewElem &dst,
                 size_t size,
                 uint32_t notif,
                 unsigned channel_id = 0,
                 uint64_t flags = 0,
                 nixlGpuXferStatusH *xfer_status = nullptr) {
    return nixl::gpu::putWithNotif<level, mode>(src, dst, size, notif, channel_id, flags, xfer_status);
}

/**
 * @brief Poll once for a notification from a peer on a channel.
 *
 * Each reader maintains its own absolute notification index for that peer and channel.
 * If the notification is pending, NIXL returns NIXL_IN_PROG and leaves @a notif
 * unchanged. The application retries with the same @a notif_index.
 * When the notification is ready, NIXL writes its value to @a notif and returns
 * NIXL_SUCCESS. The application increments its index by one to poll for the next
 * notification.
 *
 * @tparam level Polling scope. Use THREAD.
 * @tparam mode  DYNAMIC selects the execution mode from the peer's memory view.
 *               A fixed mode must match the view.
 *
 * @param peer        [in]  The receiver sets `peer.mvh` to its remote memory view and
 *                          `peer.index` to the sender's entry in that view. The offset is unused.
 * @param channel_id  [in]  Channel the sender used for @ref nixlPutWithNotif
 * @param notif_index [in]  Absolute index of the notification to poll
 * @param notif       [out] 32-bit value supplied by the sender, written only on success
 *
 * @return NIXL_SUCCESS The notification was written to @a notif.
 * @return NIXL_IN_PROG The notification is pending.
 * @return NIXL_ERR_INVALID_PARAM An argument is invalid.
 * @return NIXL_ERR_NOT_SUPPORTED The backend or polling scope does not support notifications.
 * @return NIXL_ERR_BACKEND An error occurred in the backend.
 */
template<nixl_gpu_level_t level = nixl_gpu_level_t::THREAD,
         nixl_device_exec_mode_t mode = nixl_device_exec_mode_t::DYNAMIC>
__device__ nixl_status_t
nixlPollNotif(const nixlMemViewElem &peer,
              unsigned channel_id,
              uint64_t notif_index,
              uint32_t &notif) {
    return nixl::gpu::pollNotif<level, mode>(peer, channel_id, notif_index, notif);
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
         nixl_device_exec_mode_t mode = nixl_device_exec_mode_t::DYNAMIC>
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
template<nixl_device_exec_mode_t mode = nixl_device_exec_mode_t::DYNAMIC>
__device__ inline void *
nixlGetPtr(nixlMemViewH mvh, size_t index) {
    return nixl::gpu::getPtr<mode>(mvh, index);
}

#endif // NIXL_SRC_API_DEVICE_GPU_NIXL_DEVICE_CUH
