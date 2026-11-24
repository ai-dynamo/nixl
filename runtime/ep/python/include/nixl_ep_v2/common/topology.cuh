// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <nixl_ep_v2/common/exception.cuh>
#include <nixl_ep_v2/common/nixl_transport.cuh>
#include <nixl_ep_v2/common/ptx.cuh>

namespace nixl::runtime::ep::elastic::topology {

// Each buffer fixes the adaptive launch grid at construction so that a captured CUDA graph survives a change of
// topology. Every launched block participates. Clusters have two blocks.
// Hard cap used for buffer sizing; per-buffer launch counts are even and cannot exceed it.
constexpr int kNumMaxLaunchSMs = 64;

// Hard caps of the rank decomposition: the workspace control words are sized by them (the transport tables by the
// maximum world, which they bound), so no offset depends on the committed world; a world-rank-indexed word depends on
// the maximum world only through `world_rank` (128 positions hold a GB200 NVL72 domain)
constexpr int kNumMaxScaleoutRanksCap = 32;
static_assert(kNumMaxScaleoutRanksCap <= 32, "The scale-out mask is one 32-bit word");
constexpr int kNumMaxScaleupRanksCap = 128;
constexpr int kNumScaleupMaskWords = kNumMaxScaleupRanksCap / 64;
constexpr int kNumMaxRanksCap = kNumMaxScaleoutRanksCap * kNumMaxScaleupRanksCap;   // The caps' product: the world-rank-indexed workspace rows
static_assert(kNumMaxScaleupRanksCap % 64 == 0, "The position mask is whole 64-bit words");

// The active positions of a domain (bit k across the words): a plain array, so the topology descriptor (`EPTopology`) stays a POD
struct ScaleupMask {
    uint64_t words[kNumScaleupMaskWords];

    __device__ __host__ __forceinline__ bool test(int idx) const {
        // A predicate chain, not a dynamic index (a dynamically indexed register array goes to local memory; per token and lane)
        uint64_t word = 0ull;
        #pragma unroll
        for (int i = 0; i < kNumScaleupMaskWords; ++ i)
            word = (idx >> 6) == i ? words[i] : word;
        return idx >= 0 and idx < kNumMaxScaleupRanksCap and ((word >> (idx & 63)) & 1ull);
    }

    __device__ __host__ __forceinline__ int popc() const {
        int count = 0;
        #pragma unroll
        for (int i = 0; i < kNumScaleupMaskWords; ++ i) {
#ifdef __CUDA_ARCH__
            count += __popcll(words[i]);
#else
            count += __builtin_popcountll(words[i]);
#endif
        }
        return count;
    }

    // Highest active position + 1 (0 when empty).
    __host__ int extent() const {
        for (int i = kNumScaleupMaskWords - 1; i >= 0; -- i)
            if (words[i] != 0)
                return i * 64 + 64 - __builtin_clzll(words[i]);
        return 0;
    }
};

// Kernel mode, decided by the host from the world's NVLink domains (never a user input)
enum Mode : int {
    kModeDirect = 0,  // a single NVLink domain
    kModeHybrid = 1,  // RDMA between NVLink domains, NVLink inside them
};

// Per peer and QP, readers share a fixed starting index and count only the entries they own.
struct CompletionUsageState {
    unsigned long long start_ci;
    unsigned long long consumed;
};

// Device-resident topology descriptor (`EPTopology`): written by the host between launches, read by every adaptive kernel block at entry
// The active ranks are the product of the active domains (`scaleout_mask`, bit d) and the active positions of a domain
// (`scaleup_mask`, bit k): rank (d, k) takes part iff both bits are set; `num_scaleout_ranks` / `num_scaleup_ranks`
// are the extents of the masks (highest active index + 1), so physical coordinates do not change with holes.
// With S fixed physical expert slots per rank, internal routing slot e has extent rank e / S, whose coordinates
// are (rank / num_scaleup_ranks, rank % num_scaleup_ranks). Holes retain their slots; they are not packed
// away. The slot range is num_scaleout_ranks * num_scaleup_ranks * S, not the active rank count times S.
struct alignas(128) EPTopology {
    Mode mode;
    int num_scaleout_ranks, num_scaleup_ranks;
    int scaleout_rank_idx, scaleup_rank_idx;
    // Active domains (bit d) and active positions (bit k, `kNumScaleupMaskWords` words)
    uint32_t scaleout_mask;
    ScaleupMask scaleup_mask;
    const int* slot_to_world;
    // The transport context (memory views, p2p pointers, channels): loaded from here, so a change of peers needs no re-capture
    const nixl::NIXLDeviceContext* transport;
    CompletionUsageState* completion_usage;  // Indexed by public peer rank and physical NIXL channel.
    // The first rank-map row is specific to the kernel's routing scheme.
    union {
        const int* world_to_slot;
        const int* peer_map;  // Attention maps FFN ordinals to extent ranks. Direct FFNs map source positions to inboxes.
    };
    union {
        int num_world_ranks;
        int num_ffn_ranks_;
    };
    int role_index;
    ScaleupMask peer_mask;  // Opposite-role positions for direct exchanges

    __device__ __host__ __forceinline__ bool is_scaleout_active(int idx) const {
        return idx >= 0 and idx < num_scaleout_ranks and ((scaleout_mask >> idx) & 1u);
    }

    // The range check is `ScaleupMask::test`'s: bits at or beyond the extent `num_scaleup_ranks` are zero by construction
    // (the host derives the extent from the mask)
    __device__ __host__ __forceinline__ bool is_scaleup_active(int idx) const {
        return scaleup_mask.test(idx);
    }

    __device__ __host__ __forceinline__ bool is_active(int scaleout_idx, int scaleup_idx) const {
        return is_scaleout_active(scaleout_idx) and is_scaleup_active(scaleup_idx);
    }

    __device__ __host__ __forceinline__ int num_active_scaleout_ranks() const {
#ifdef __CUDA_ARCH__
        return __popc(scaleout_mask);
#else
        return __builtin_popcount(scaleout_mask);
#endif
    }

    __device__ __host__ __forceinline__ int num_active_scaleup_ranks() const {
        return scaleup_mask.popc();
    }

    __device__ __host__ __forceinline__ int num_ffn_ranks() const {
        return num_ffn_ranks_;
    }

    __device__ __forceinline__ int afd_role_index() const {
        return role_index;
    }

    __device__ __forceinline__ const ScaleupMask& afd_peer_mask() const {
        return peer_mask;
    }

    __device__ __forceinline__ int afd_inbox_index(int source_position) const {
#ifdef __CUDA_ARCH__
        return __ldg(peer_map + source_position);
#else
        return peer_map[source_position];
#endif
    }

    // Whether this rank is active (in the committed world): the host refuses `dispatch` / `combine` for a rank outside
    // it; `barrier_impl` is launched by every rank of the collective call and returns at once for an outsider
    __device__ __host__ __forceinline__ bool is_active() const {
        return is_active(scaleout_rank_idx, scaleup_rank_idx);
    }

    __device__ __host__ __forceinline__ void check_launch() const {
        EP_UNIFIED_ASSERT(is_active() and "This rank is not active in the committed world (see `set_active_ranks`)");
    }
};
static_assert(sizeof(EPTopology) == 128, "The topology descriptor is one 128-byte line");

// Membership specialised on the declared maximum: with at most 64 positions only word 0 can hold an active bit (per token and lane)
template <int kNumMaxScaleupRanks>
__device__ __forceinline__ bool is_scaleup_active(const EPTopology& topo, int idx) {
    if constexpr (kNumMaxScaleupRanks <= 64)
        return idx >= 0 and idx < topo.num_scaleup_ranks and ((topo.scaleup_mask.words[0] >> idx) & 1ull);
    return topo.is_scaleup_active(idx);
}

template <int kNumMaxScaleupRanks>
__device__ __forceinline__ bool is_rank_active(const EPTopology& topo, int rank_idx) {
    return topo.is_scaleout_active(rank_idx / topo.num_scaleup_ranks) and is_scaleup_active<kNumMaxScaleupRanks>(topo, rank_idx % topo.num_scaleup_ranks);
}

// Public rank IDs are independent of the internal domain/position layout.
__device__ __host__ __forceinline__ int rank_slot(const EPTopology& topo, int world_rank) {
    if (world_rank < 0 or world_rank >= topo.num_world_ranks)
        return -1;
#ifdef __CUDA_ARCH__
    return __ldg(topo.world_to_slot + world_rank);
#else
    return topo.world_to_slot[world_rank];
#endif
}

__device__ __forceinline__ int ffn_extent_rank(const EPTopology& topo, int owner) {
    if (owner < 0 or owner >= topo.num_ffn_ranks_)
        return -1;
#ifdef __CUDA_ARCH__
    return __ldg(topo.peer_map + owner);
#else
    return topo.peer_map[owner];
#endif
}

// AFD numbers experts by FFN roster order. Other paths use world-rank order.
template <int kNumMaxScaleupRanks, int kNumExpertsPerRank, bool kAfd = false>
__device__ __forceinline__ int world_expert_to_extent(const EPTopology& topo, int expert_idx) {
    if (expert_idx < 0)
        return -1;
    const int owner = expert_idx / kNumExpertsPerRank;
    if constexpr (kAfd) {
        const int extent = ffn_extent_rank(topo, owner);
        return extent < 0 ? -1 : extent * kNumExpertsPerRank + expert_idx % kNumExpertsPerRank;
    }
    const int slot = rank_slot(topo, owner);
    if (slot < 0)
        return -1;
    const int domain = slot / kNumMaxScaleupRanks, position = slot % kNumMaxScaleupRanks;
    // Check before changing strides: an inactive position must not alias a rank in another domain.
    if (not topo.is_scaleout_active(domain) or not is_scaleup_active<kNumMaxScaleupRanks>(topo, position))
        return -1;
    return (domain * topo.num_scaleup_ranks + position) * kNumExpertsPerRank + expert_idx % kNumExpertsPerRank;
}

// World ranks of our peers (`world_rank`): the scale-up peer at position `k` of our domain, the rail peer in domain `d`
template <int kNumMaxScaleupRanks>
__device__ __host__ __forceinline__ int scaleup_peer(const EPTopology& topo, int k) {
    return topo.slot_to_world[topo.scaleout_rank_idx * kNumMaxScaleupRanks + k];
}

template <int kNumMaxScaleupRanks>
__device__ __host__ __forceinline__ int scaleout_peer(const EPTopology& topo, int d) {
    return topo.slot_to_world[d * kNumMaxScaleupRanks + topo.scaleup_rank_idx];
}

// The kernels read the topology descriptor (`EPTopology`) once per block, field by field through the read-only
// path into registers; a whole-struct copy is materialised in local memory and read back from the stack
__device__ __forceinline__ EPTopology load_common(const EPTopology* ptr) {
#if defined(__CUDA_ARCH__)
    EPTopology topo;
    topo.mode = static_cast<Mode>(__ldg(reinterpret_cast<const int*>(&ptr->mode)));
    topo.num_scaleout_ranks = __ldg(&ptr->num_scaleout_ranks);
    topo.num_scaleup_ranks = __ldg(&ptr->num_scaleup_ranks);
    topo.scaleout_rank_idx = __ldg(&ptr->scaleout_rank_idx);
    topo.scaleup_rank_idx = __ldg(&ptr->scaleup_rank_idx);
    topo.slot_to_world = ptx::ldg_ptr(&ptr->slot_to_world);
    topo.scaleout_mask = __ldg(&ptr->scaleout_mask);
    #pragma unroll
    for (int i = 0; i < kNumScaleupMaskWords; ++ i)
        topo.scaleup_mask.words[i] = __ldg(&ptr->scaleup_mask.words[i]);
    topo.transport = ptx::ldg_ptr(&ptr->transport);
    topo.completion_usage = ptx::ldg_ptr(&ptr->completion_usage);
    return topo;
#else
    return *ptr;
#endif
}

// Barriers use only the common fields. Directional kernels know the active union member at compile time.
template <bool kAfd>
__device__ __forceinline__ EPTopology load(const EPTopology* ptr) {
    auto topo = load_common(ptr);
#ifdef __CUDA_ARCH__
    if constexpr (kAfd) {
        topo.peer_map = ptx::ldg_ptr(&ptr->peer_map);
        topo.num_ffn_ranks_ = __ldg(&ptr->num_ffn_ranks_);
        topo.role_index = __ldg(&ptr->role_index);
        #pragma unroll
        for (int i = 0; i < kNumScaleupMaskWords; ++ i)
            topo.peer_mask.words[i] = __ldg(&ptr->peer_mask.words[i]);
    } else {
        topo.world_to_slot = ptx::ldg_ptr(&ptr->world_to_slot);
        topo.num_world_ranks = __ldg(&ptr->num_world_ranks);
    }
#endif
    return topo;
}

}  // namespace nixl::runtime::ep::elastic::topology

namespace nixl::runtime::ep::elastic::adaptive {

enum Direction { kFused, kSend, kRecv };

// Compile-time channel maxima: the block shape and the channel slack of the buffers follow the fixed grid.
constexpr int kNumMaxChannelsPerSM = 8;
constexpr int kNumMaxChannels = kNumMaxChannelsPerSM * topology::kNumMaxLaunchSMs;
EP_STATIC_ASSERT(kNumMaxChannels <= ::nixl::runtime::ep::kNumMaxChannels, "The workspace channel arrays are sized by `nixl::runtime::ep::kNumMaxChannels`");

// Maximum rows per slot in the small direct combine receive buffer.
constexpr int kNumMaxSeparateCombineTokens = 256;

}  // namespace nixl::runtime::ep::elastic::adaptive
