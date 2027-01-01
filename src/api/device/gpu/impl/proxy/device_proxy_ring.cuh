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
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_RING_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_RING_CUH

#include <cuda/atomic>
#include <cassert>

#include "../../device_types.cuh"
#include "../level_utils.cuh"
#include <device/proxy/proxy_protocol.h>

namespace nixl::gpu::impl::proxy {

// What the proxy wrote into an xferStatusH. It is the first word of every layout below, so the
// polling path is chosen from it in one place.
enum class statusKind : uint32_t { TRANSFER, FLUSH };

struct statusHeader {
    statusKind kind;
};

// Written into xferStatusH::storage by enqueue() and read back by pollXferStatus().
struct proxyXferStatus {
    statusKind kind;
    nixlProxyCompletionSlot *slot; // device pointer to the channel's nixlProxyCompletionSlot
    uint64_t opIdx;
};

static_assert(sizeof(proxyXferStatus) <= xfer_status_payload_size,
              "proxyXferStatus must fit in the transfer-status payload");
static_assert(offsetof(proxyXferStatus, kind) == offsetof(statusHeader, kind),
              "the kind must be the first word of a transfer status");

__device__ __forceinline__ uint64_t
proxyHostViewFromHandle(nixlMemViewH mvh) {
    return static_cast<const nixlProxyDeviceMemView *>(mvh)->host_view;
}

struct proxyDeviceContext;

__device__ __forceinline__ const proxyDeviceContext *
proxyContextFromMemView(const nixlProxyDeviceMemView *memview) {
    assert(memview != nullptr && memview->context != nullptr);
    return reinterpret_cast<const proxyDeviceContext *>(memview->context);
}

struct proxyDeviceContext : nixlProxyDeviceContextData {

    __device__ __forceinline__ size_t
    ringIndex(uint32_t peer_index, uint32_t channel_id) const {
        return static_cast<size_t>(channel_id) * max_peers + peer_index;
    }

    __device__ __forceinline__ bool
    shuttingDown() const {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> shut(*shutdown_word);
        return shut.load(cuda::memory_order_relaxed) ==
            static_cast<uint64_t>(nixl_proxy_control_state_t::SHUTDOWN);
    }

    // The channel a caller's channel id maps to: ids wrap around the channels the context has.
    __device__ __forceinline__ uint32_t
    channelOf(uint32_t channel_id) const {
        assert(num_channels != 0);
        return channel_id % num_channels;
    }

    // The op index of the newest op posted to a ring (producer_idx).
    __device__ __forceinline__ uint64_t
    postedOpIdx(uint32_t peer, uint32_t channel_id) const {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> posted(
            *rings[ringIndex(peer, channel_id)].work_ring->producer_idx);
        return posted.load(cuda::memory_order_relaxed);
    }

    // The op index up to which the host has retired a ring's ops (consumer_idx).
    __device__ __forceinline__ uint64_t
    retiredOpIdx(uint32_t peer, uint32_t channel_id) const {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> retired(
            *rings[ringIndex(peer, channel_id)].work_ring->consumer_idx);
        return retired.load(cuda::memory_order_relaxed);
    }

    __device__ __forceinline__ nixlProxyCompletionSlot *
    completionSlot(uint32_t peer, uint32_t channel_id) const {
        return rings[ringIndex(peer, channel_id)].completion_slot;
    }

    __device__ inline nixl_status_t
    enqueue(nixlProxyCommand command,
            uint32_t peer,
            uint32_t channel_id,
            xferStatusH *xfer_status = nullptr) const {
        assert(peer < max_peers);
        channel_id = channelOf(channel_id);

        if (shuttingDown()) {
            return NIXL_ERR_BACKEND;
        }

        nixlProxyRingDesc &ring_desc = rings[ringIndex(peer, channel_id)];
        assert(ring_desc.work_ring != nullptr && ring_desc.completion_slot != nullptr);
        nixlProxyWorkRing *ring = ring_desc.work_ring;

        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> producer_idx(*ring->producer_idx);
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> cons(*ring->consumer_idx);

        // Atomically claim a unique slot in the ring.
        const uint64_t ticket = producer_idx.fetch_add(1, cuda::memory_order_relaxed);

        // Fast path: use the device cache. Refresh from host only if the ring
        // appears full, since mapped-host loads are much slower than HBM loads.
        uint64_t cached_consumer_idx = *ring->consumer_idx_cache;
        while (ticket - cached_consumer_idx >= ring->depth) {
            cached_consumer_idx = cons.load(cuda::memory_order_acquire);
            *ring->consumer_idx_cache = cached_consumer_idx;

            if (shuttingDown()) {
                return NIXL_ERR_BACKEND;
            }
        }

        const uint64_t submission_op_idx = ticket + 1;
        const uint32_t slot = static_cast<uint32_t>(ticket % ring->depth);

        // Signal this slot is ready for the consumer. The release
        // guarantees the command write above is visible before the
        // consumer reads op_idx via an acquire load. op_idx == 0 means empty.
        command.op_idx = 0;
        ring->commands[slot] = command;

        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> command_op_idx(
            ring->commands[slot].op_idx);
        command_op_idx.store(submission_op_idx, cuda::memory_order_release);

        if (xfer_status != nullptr) {
            proxyXferStatus pxs{statusKind::TRANSFER, ring_desc.completion_slot, submission_op_idx};
            memcpy(xfer_status->storage, &pxs, sizeof(proxyXferStatus));
        }

        return NIXL_IN_PROG;
    }

    // Poll the completion slot recorded by enqueue().
    //
    // The completion slot implements collapsed-CQ semantics:
    // - op_idx >= failed_idx != 0 => the first failure latched the channel; report its status
    // - completed_idx >= op_idx   => this op completed, so it succeeded
    // - otherwise                 => this op is still pending
    __device__ inline static nixl_status_t
    pollSlot(nixlProxyCompletionSlot *slot, uint64_t op_idx) {
        assert(slot != nullptr);
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> comp_idx(slot->completed_idx);
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> fail_idx(slot->failed_idx);
        const uint64_t completed_idx = comp_idx.load(cuda::memory_order_acquire);
        const uint64_t failed_idx = fail_idx.load(cuda::memory_order_acquire);

        if (failed_idx != 0 && op_idx >= failed_idx) {
            return slot->completion_status;
        }
        return completed_idx >= op_idx ? NIXL_SUCCESS : NIXL_IN_PROG;
    }

    __device__ inline static nixl_status_t
    pollXferStatus(const xferStatusH &xfer_status) {
        const proxyXferStatus *pxs = reinterpret_cast<const proxyXferStatus *>(xfer_status.storage);
        return pollSlot(pxs->slot, pxs->opIdx);
    }
};

} // namespace nixl::gpu::impl::proxy

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_PROXY_DEVICE_PROXY_RING_CUH
