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
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_CUH

#include "device_proxy_ring.cuh"
#include <nixl_types.h>

namespace nixl::gpu::impl::proxy {

namespace detail {
    // A flush walks the rings in groups that fit the handle: mark a group, wait, mark the next.
    using flushMark = uint64_t;

    struct proxyFlushHeader {
        statusKind kind;
        uint32_t channel;
        // Position, in the view's distinct-peer list, of the first ring of the current group.
        uint32_t group_first;
        // The first error the host reported so far; kept so the flush still waits for later groups.
        int32_t error;
        const nixlProxyDeviceMemView *view;
    };

    // How many rings one group covers: what the header leaves of the payload, in marks.
    constexpr uint32_t flush_group =
        (xfer_status_payload_size - sizeof(proxyFlushHeader)) / sizeof(flushMark);

    // Written into xferStatusH::storage by flush().
    struct proxyFlushStatus {
        proxyFlushHeader header;
        flushMark marks[flush_group]; // the producer index recorded for each ring of the group
    };

    static_assert(sizeof(proxyFlushStatus) <= xfer_status_payload_size,
                  "proxyFlushStatus must fit in the transfer-status payload");
    static_assert(sizeof(proxyFlushStatus) ==
                      sizeof(proxyFlushHeader) + flush_group * sizeof(flushMark),
                  "the marks must follow the header without padding");
    static_assert(offsetof(proxyFlushStatus, header) + offsetof(proxyFlushHeader, kind) ==
                      offsetof(statusHeader, kind),
                  "the kind must be the first word of a flush status");

    __device__ __forceinline__ bool
    isFlush(const xferStatusH &xfer_status) {
        return reinterpret_cast<const statusHeader *>(xfer_status.storage)->kind ==
            statusKind::FLUSH;
    }

    __device__ __forceinline__ proxyFlushStatus &
    flushStatusOf(xferStatusH &xfer_status) {
        return *reinterpret_cast<proxyFlushStatus *>(xfer_status.storage);
    }

    __device__ __forceinline__ uint32_t
    flushGroupSize(const proxyFlushStatus &fs) {
        return min(flush_group, fs.header.view->unique_peer_count - fs.header.group_first);
    }

    __device__ __forceinline__ uint32_t
    flushPeer(const proxyFlushStatus &fs, uint32_t i) {
        return nixlProxyDeviceMemViewUniquePeer(fs.header.view, fs.header.group_first + i);
    }

    // Record where each ring of the current group ends right now.
    __device__ __forceinline__ void
    flushMarkGroup(proxyFlushStatus &fs, const proxyDeviceContext *ctx) {
        const uint32_t n = flushGroupSize(fs);
        for (uint32_t i = 0; i < n; ++i) {
            fs.marks[i] = ctx->postedOpIdx(flushPeer(fs, i), fs.header.channel);
        }
    }

    // Store the final status in the handle: polling again returns it, and the other threads of a
    // grid read it.
    __device__ __forceinline__ nixl_status_t
    flushFinish(proxyFlushStatus &fs, nixl_status_t status) {
        fs.header.error = static_cast<int32_t>(status);
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> first(fs.header.group_first);
        first.store(fs.header.view->unique_peer_count, cuda::memory_order_release);
        return status;
    }

    __device__ __forceinline__ nixl_status_t
    flushWaiting(proxyFlushStatus &fs, const proxyDeviceContext *ctx) {
        return ctx->shuttingDown() ? flushFinish(fs, NIXL_ERR_BACKEND) : NIXL_IN_PROG;
    }

    // Advance a flush as far as the host's progress allows. Read-only with respect to the rings and
    // the host proxy, which do not know a flush is happening.
    __device__ inline nixl_status_t
    pollFlush(proxyFlushStatus &fs) {
        assert(fs.header.view != nullptr);
        const auto *ctx = proxyContextFromMemView(fs.header.view);
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> first(fs.header.group_first);
        const uint32_t peer_count = fs.header.view->unique_peer_count;

        if (first.load(cuda::memory_order_relaxed) >= peer_count) {
            return static_cast<nixl_status_t>(fs.header.error);
        }
        for (;;) {
            const uint32_t n = flushGroupSize(fs);

            // The host retires ops in order and publishes consumer_idx after the completion slot.
            // It lives in GPU memory unless the host fell back to mapped host memory (no GDRCopy).
            for (uint32_t i = 0; i < n; ++i) {
                if (ctx->retiredOpIdx(flushPeer(fs, i), fs.header.channel) < fs.marks[i]) {
                    return flushWaiting(fs, ctx);
                }
            }
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);

            // Each ring's final status: success, or the error the host latched.
            for (uint32_t i = 0; i < n; ++i) {
                const nixl_status_t status = proxyDeviceContext::pollSlot(
                    ctx->completionSlot(flushPeer(fs, i), fs.header.channel), fs.marks[i]);
                if (status == NIXL_IN_PROG) {
                    return flushWaiting(fs, ctx);
                }
                if (status != NIXL_SUCCESS && fs.header.error == NIXL_SUCCESS) {
                    fs.header.error = static_cast<int32_t>(status);
                }
            }

            const uint32_t next = fs.header.group_first + n;
            if (next >= peer_count) {
                // The host can also advance consumer_idx while shutting down without completing
                // ops.
                return flushFinish(fs,
                                   ctx->shuttingDown() ?
                                       NIXL_ERR_BACKEND :
                                       static_cast<nixl_status_t>(fs.header.error));
            }
            first.store(next, cuda::memory_order_relaxed);
            flushMarkGroup(fs, ctx);
        }
    }
} // namespace detail

template<level_t level>
__device__ __forceinline__ nixl_status_t
getXferStatus(xferStatusH &xfer_status) {
    const bool flush = detail::isFlush(xfer_status);

    if constexpr (level == level_t::GRID) {
        // A transfer handle is only read when polled, so every thread can poll it.
        if (!flush) {
            return proxyDeviceContext::pollXferStatus(xfer_status);
        }
        // A flush handle is shared by the grid and written when polled, so only the leader
        // advances it. The other threads read the final status it stores: there is no barrier,
        // and a thread that does not poll never holds the others up.
        auto &fs = detail::flushStatusOf(xfer_status);
        if (isLeader<level>()) {
            return detail::pollFlush(fs);
        }
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> first(fs.header.group_first);
        if (first.load(cuda::memory_order_acquire) < fs.header.view->unique_peer_count) {
            return NIXL_IN_PROG;
        }
        return static_cast<nixl_status_t>(fs.header.error);
    }

    nixl_status_t status = NIXL_IN_PROG;
    if (isLeader<level>()) {
        status = flush ? detail::pollFlush(detail::flushStatusOf(xfer_status)) :
                         proxyDeviceContext::pollXferStatus(xfer_status);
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
            const proxyXferStatus pxs{statusKind::TRANSFER, &direct_completion_slot, 0};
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
// handle in `xfer_status` completes (see getXferStatus) once the host has completed them. That
// does not guarantee the data is visible at the destination yet. The rings of a later group are
// marked when polling reaches them, so ops posted to them after the flush may also be waited for.
template<level_t level>
__device__ __forceinline__ nixl_status_t
flush(nixlMemViewH remote, unsigned channel_id, xferStatusH *xfer_status) {
    assert(xfer_status != nullptr);
    // Every thread of the group must have posted its ops before the leader marks the rings.
    sync<level>();
    nixl_status_t status = NIXL_IN_PROG;
    if (isLeader<level>()) {
        auto view = static_cast<const nixlProxyDeviceMemView *>(remote);
        const auto *ctx = proxyContextFromMemView(view);
        detail::proxyFlushStatus fs{};
        fs.header.kind = statusKind::FLUSH;
        fs.header.view = view;
        fs.header.channel = ctx->channelOf(channel_id);
        if (view->unique_peer_count == 0) {
            status = NIXL_SUCCESS; // no ring to wait for: the flush is finished (group_first == 0)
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
