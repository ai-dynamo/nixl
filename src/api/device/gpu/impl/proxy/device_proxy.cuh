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
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_CUH

#include "device_proxy_ring.cuh"
#include <nixl_types.h>

namespace nixl::gpu::impl::proxy {

namespace detail {
    // A flush walks the rings of a remote view one group at a time: it records where each ring of
    // the group ends, and once the host has completed those ops it records the next group, and so
    // on.
    constexpr uint32_t flush_group = 3;

    // Written into xferStatusH::storage by flush(). Its first word is null, which tells it apart
    // from a transfer's proxyXferStatus, whose first word is a completion slot pointer.
    struct proxyFlushStatus {
        const void *transfer_slot;
        const nixlProxyDeviceMemView *view;
        uint32_t channel;
        /** Position, in the view's peer list, of the first ring of the current group. */
        uint32_t group_first;
        /** The producer index recorded for each ring of the current group. */
        uint64_t marks[flush_group];
    };

    static_assert(sizeof(proxyFlushStatus) <= xfer_status_payload_size,
                  "proxyFlushStatus must fit in the transfer-status payload");
    static_assert(offsetof(proxyFlushStatus, transfer_slot) == offsetof(proxyXferStatus, slot),
                  "a flush status must be distinguishable by its first word");

    __device__ __forceinline__ uint32_t
    flushGroupSize(const proxyFlushStatus &fs) {
        return min(flush_group, fs.view->peer_count - fs.group_first);
    }

    __device__ __forceinline__ const nixlProxyRingDesc &
    flushRing(const proxyDeviceContext *ctx, const proxyFlushStatus &fs, uint32_t i) {
        return ctx->rings[ctx->ringIndex(nixlProxyDeviceMemViewPeer(fs.view, fs.group_first + i),
                                         fs.channel)];
    }

    __device__ __forceinline__ bool
    proxyShuttingDown(const proxyDeviceContext *ctx) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> shut(*ctx->shutdown_word);
        return shut.load(cuda::memory_order_relaxed) ==
            static_cast<uint64_t>(nixl_proxy_control_state_t::SHUTDOWN);
    }

    // Record where each ring of the current group ends right now (GPU memory, cheap).
    __device__ __forceinline__ void
    flushMarkGroup(proxyFlushStatus &fs, const proxyDeviceContext *ctx) {
        const uint32_t n = flushGroupSize(fs);
        for (uint32_t i = 0; i < n; ++i) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device> posted(
                *flushRing(ctx, fs, i).work_ring->producer_idx);
            fs.marks[i] = posted.load(cuda::memory_order_relaxed);
        }
    }

    // Same rule as proxyDeviceContext::pollXferStatus, written against the public slot fields:
    // has op `op_idx` finished, failed, or is it still pending?
    __device__ __forceinline__ nixl_status_t
    pollCompletion(nixlProxyCompletionSlot *slot, uint64_t op_idx) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> comp_idx(slot->completed_idx);
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> fail_idx(slot->failed_idx);
        const uint64_t completed_idx = comp_idx.load(cuda::memory_order_acquire);
        const uint64_t failed_idx = fail_idx.load(cuda::memory_order_acquire);
        if (failed_idx != 0 && op_idx >= failed_idx) {
            return slot->completion_status;
        }
        return completed_idx >= op_idx ? NIXL_SUCCESS : NIXL_IN_PROG;
    }

    // Advance a flush as far as the host's progress allows. Read-only with respect to the rings and
    // the host proxy, which do not know a flush is happening.
    __device__ inline nixl_status_t
    pollFlush(proxyFlushStatus &fs) {
        assert(fs.view != nullptr);
        const auto *ctx = proxyContextFromMemView(fs.view);

        for (;;) {
            const uint32_t n = flushGroupSize(fs);

            // 1. Has the host retired every op up to the marks? consumer_idx is published into GPU
            //    memory after the completion slot, so this does not read host memory.
            for (uint32_t i = 0; i < n; ++i) {
                cuda::atomic_ref<uint64_t, cuda::thread_scope_system> retired(
                    *flushRing(ctx, fs, i).work_ring->consumer_idx);
                if (retired.load(cuda::memory_order_relaxed) < fs.marks[i]) {
                    return proxyShuttingDown(ctx) ? NIXL_ERR_BACKEND : NIXL_IN_PROG;
                }
            }
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);

            // 2. Final check per ring: success, or the error the host latched.
            for (uint32_t i = 0; i < n; ++i) {
                const nixl_status_t status =
                    pollCompletion(flushRing(ctx, fs, i).completion_slot, fs.marks[i]);
                if (status == NIXL_IN_PROG) {
                    return proxyShuttingDown(ctx) ? NIXL_ERR_BACKEND : NIXL_IN_PROG;
                }
                if (status != NIXL_SUCCESS) {
                    return status;
                }
            }

            // 3. The group is done: finish, or record the next group and carry on.
            fs.group_first += n;
            if (fs.group_first >= fs.view->peer_count) {
                // The host can also advance consumer_idx while shutting down without completing
                // ops.
                return proxyShuttingDown(ctx) ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
            }
            flushMarkGroup(fs, ctx);
        }
    }

    __device__ __forceinline__ nixl_status_t
    pollStatus(xferStatusH &xfer_status) {
        auto *fs = reinterpret_cast<proxyFlushStatus *>(xfer_status.storage);
        if (fs->transfer_slot == nullptr) {
            return pollFlush(*fs);
        }
        return proxyDeviceContext::pollXferStatus(xfer_status);
    }
} // namespace detail

template<level_t level>
__device__ __forceinline__ nixl_status_t
getXferStatus(xferStatusH &xfer_status) {
    if constexpr (level == level_t::GRID) {
        return detail::pollStatus(xfer_status);
    }

    nixl_status_t status = NIXL_IN_PROG;
    if (isLeader<level>()) {
        status = detail::pollStatus(xfer_status);
    }
    return broadcastStatus<level>(status);
}

static __device__ nixlProxyCompletionSlot direct_completion_slot;

namespace detail {
    __device__ __forceinline__ void *
    getPtr(nixlMemViewH mvh, size_t index) {
        auto memview = static_cast<const nixlProxyDeviceMemView *>(mvh);
        if (index >= memview->direct_ptr_count) {
            return nullptr;
        }

        return nixlProxyDeviceMemViewDirectPtrs(memview)[index];
    }

    __device__ __forceinline__ void *
    elemPtr(const memViewElem &e) {
        auto base = static_cast<char *>(getPtr(e.mvh, e.index));
        return base ? base + e.offset : nullptr;
    }

    __device__ __forceinline__ void
    completeDirect(xferStatusH *xfer_status) {
        if (xfer_status != nullptr) {
            const proxyXferStatus pxs{&direct_completion_slot, 0};
            memcpy(xfer_status->storage, &pxs, sizeof(pxs));
        }
    }

    __device__ __forceinline__ void
    copyDirect(const void *src, void *dst, size_t size, xferStatusH *xfer_status) {
        memcpy(dst, src, size);
        __threadfence_system();
        completeDirect(xfer_status);
    }

    /**
     * Post one transfer from `src` to `dst`, copying directly when both sides are mapped and
     * otherwise enqueuing `opcode` for the proxy. `remote` is whichever of the two names the peer:
     * the destination for a PUT, the source for a GET.
     */
    template<level_t level>
    __device__ __forceinline__ nixl_status_t
    postTransfer(nixl_proxy_opcode_t opcode,
                 const memViewElem &src,
                 const memViewElem &dst,
                 const memViewElem &remote,
                 size_t size,
                 unsigned channel_id,
                 xferStatusH *xfer_status) {
        nixl_status_t status = NIXL_IN_PROG;
        if (isLeader<level>()) {
            const void *src_ptr = elemPtr(src);
            void *dst_ptr = elemPtr(dst);
            if (src_ptr != nullptr && dst_ptr != nullptr) {
                copyDirect(src_ptr, dst_ptr, size, xfer_status);
            } else {
                auto src_memview = static_cast<const nixlProxyDeviceMemView *>(src.mvh);
                auto dst_memview = static_cast<const nixlProxyDeviceMemView *>(dst.mvh);
                auto remote_memview = static_cast<const nixlProxyDeviceMemView *>(remote.mvh);
                auto ctx = proxyContextFromMemView(remote_memview);
                assert(src_memview->context == dst_memview->context);
                status =
                    ctx->enqueue(nixlProxyCommand{.operand = static_cast<uint64_t>(src.offset),
                                                  .dst_offset = static_cast<uint64_t>(dst.offset),
                                                  .size = static_cast<uint64_t>(size),
                                                  .src_view = proxyHostViewFromHandle(src.mvh),
                                                  .dst_view = proxyHostViewFromHandle(dst.mvh),
                                                  .src_index = static_cast<uint32_t>(src.index),
                                                  .dst_index = static_cast<uint32_t>(dst.index),
                                                  .opcode = opcode},
                                 nixlProxyDeviceMemViewPeer(remote_memview, remote.index),
                                 channel_id,
                                 xfer_status);
            }
        }
        return broadcastStatus<level>(status);
    }
} // namespace detail

template<level_t level>
__device__ __forceinline__ nixl_status_t
put(const memViewElem &src,
    const memViewElem &dst,
    size_t size,
    unsigned channel_id,
    uint64_t,
    xferStatusH *xfer_status) {
    return detail::postTransfer<level>(
        nixl_proxy_opcode_t::PUT, src, dst, dst, size, channel_id, xfer_status);
}

template<level_t level>
__device__ __forceinline__ nixl_status_t
get(const memViewElem &dst,
    const memViewElem &src,
    size_t size,
    unsigned channel_id,
    uint64_t,
    xferStatusH *xfer_status) {
    return detail::postTransfer<level>(
        nixl_proxy_opcode_t::GET, src, dst, src, size, channel_id, xfer_status);
}

template<level_t level>
__device__ __forceinline__ nixl_status_t
atomicAdd(uint64_t value,
          const memViewElem &counter,
          unsigned channel_id,
          uint64_t,
          xferStatusH *xfer_status) {
    nixl_status_t status = NIXL_IN_PROG;
    if (isLeader<level>()) {
        auto counter_ptr = static_cast<uint64_t *>(detail::elemPtr(counter));
        if (counter_ptr != nullptr) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ref(*counter_ptr);
            ref.fetch_add(value, cuda::memory_order_release);
            detail::completeDirect(xfer_status);
        } else {
            auto memview = static_cast<const nixlProxyDeviceMemView *>(counter.mvh);
            auto ctx = proxyContextFromMemView(memview);
            status =
                ctx->enqueue(nixlProxyCommand{.operand = value,
                                              .dst_offset = static_cast<uint64_t>(counter.offset),
                                              .dst_view = proxyHostViewFromHandle(counter.mvh),
                                              .dst_index = static_cast<uint32_t>(counter.index),
                                              .opcode = nixl_proxy_opcode_t::ATOMIC_ADD},
                             nixlProxyDeviceMemViewPeer(memview, counter.index),
                             channel_id,
                             xfer_status);
        }
    }
    return broadcastStatus<level>(status);
}

// Post a flush of the ops already posted on `channel_id` to every peer of the remote view. The
// handle in `xfer_status` completes (see getXferStatus) once the host has completed them.
template<level_t level>
__device__ __forceinline__ nixl_status_t
flush(nixlMemViewH remote, unsigned channel_id, xferStatusH *xfer_status) {
    if (xfer_status == nullptr) {
        return NIXL_ERR_INVALID_PARAM;
    }
    nixl_status_t status = NIXL_IN_PROG;
    if (isLeader<level>()) {
        auto view = static_cast<const nixlProxyDeviceMemView *>(remote);
        const auto *ctx = proxyContextFromMemView(view);
        assert(ctx->num_channels != 0);
        detail::proxyFlushStatus fs{};
        fs.view = view;
        fs.channel = channel_id % ctx->num_channels;
        if (view->peer_count == 0) {
            status = NIXL_SUCCESS;
        } else {
            detail::flushMarkGroup(fs, ctx);
        }
        memcpy(xfer_status->storage, &fs, sizeof(fs));
    }
    return broadcastStatus<level>(status);
}

__device__ __forceinline__ void *
getPtr(nixlMemViewH mvh, size_t index) {
    return detail::getPtr(mvh, index);
}

} // namespace nixl::gpu::impl::proxy

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_CUH
