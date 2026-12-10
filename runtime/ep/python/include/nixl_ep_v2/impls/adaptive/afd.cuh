// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nixl_ep_v2/common/comm.cuh>

namespace nixl::runtime::ep::elastic::adaptive {

template<int kDirection, bool kDispatch>
__device__ __forceinline__ bool
is_afd_peer(const topology::EPTopology &topo, int pos) {
    constexpr bool kPeerIsFfn = (kDirection == kSend) == kDispatch;
    return (kPeerIsFfn ? topo.afd->ffn_mask : topo.afd->attention_mask).test(pos);
}

// Producers acquire READY, then signal ARRIVED. Each endpoint receives one signal per peer per
// phase.
template<int kDirection, bool kDispatch, int64_t kTimeout, int kTag, int kMaxPositions>
__device__ __forceinline__ void
finish_afd_exchange(const nixl::NIXLTransport &transport,
                    const layout::WorkspaceLayout &workspace,
                    const topology::EPTopology &topo,
                    int lane) {
    for (int pos = lane; pos < topo.num_scaleup_ranks; pos += 32) {
        if (not is_afd_peer<kDirection, kDispatch>(topo, pos)) {
            continue;
        }
        const int peer = topology::scaleup_peer<kMaxPositions>(topo, pos);
        auto *expected = workspace.get_peer_barrier_expected_ptr(peer);
        const int64_t next = *expected + 1;
        comm::peer_signal_wait_rt<kTimeout, kTag>(
            workspace, topo, pos, peer, next, kDirection == kRecv);
        if constexpr (kDirection == kSend) {
            transport.red_add_rel(
                workspace.get_peer_barrier_signal_ptr(transport.ctx.world_rank), int64_t{1}, peer);
        }
        *expected = next;
    }
    __syncwarp();
}

} // namespace nixl::runtime::ep::elastic::adaptive
