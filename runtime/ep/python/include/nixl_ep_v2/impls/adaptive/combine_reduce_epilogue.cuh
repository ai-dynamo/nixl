// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <nixl_ep_v2/common/comm.cuh>
#include <nixl_ep_v2/common/compiled.cuh>
#include <nixl_ep_v2/common/ptx.cuh>
#include <nixl_ep_v2/common/layout.cuh>
#include <nixl_ep_v2/common/topology.cuh>
#include <nixl_ep_v2/impls/adaptive/combine_policy.cuh>

#include <nixl_ep_v2/impls/combine_utils.cuh>


namespace nixl::runtime::ep::elastic::adaptive {

// Reduce epilogue of the adaptive combine: given the buffer base, it derives the rows to reduce from the topology descriptor (`EPTopology`)
template <bool kUseExpandedLayout, bool kAllowMultipleReduction, bool kDirectOnly,
          int kNumSMs, int kNumLaunchSMs, int kNumWarps, int kNumChannelsPerSM,
          int kNumMaxScaleupRanks,
          int kHidden,
          int kNumExpertsPerRank, int kNumTopk,
          int64_t kNumTimeoutCycles,
          int kDirection = kFused,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16)>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_reduce_epilogue_impl(nv_bfloat16* combined_x,
                             topk_idx_t* combined_topk_idx,
                             layout::CombineRecvBuffers buffer,
                             void* bias_0, void* bias_1,
                             const int num_combined_tokens,
                             const topology::EPTopology* topology_ptr,
                             const int num_max_tokens_per_rank) {
    // Topology
    const bool isAfd = kDirection != kFused;
    const auto topo = topology::load<isAfd>(topology_ptr);
#if defined(EP_ADAPTIVE_PROFILE) && EP_ADAPTIVE_PROFILE
    const auto profile_workspace = nixl::load_context(topo.transport).local_base;
#endif
    EP_PROFILE_STAMP(profile_workspace, CombineReduceEntry);
    const int num_scaleout_ranks = topo.num_scaleout_ranks, num_scaleup_ranks = topo.num_scaleup_ranks;
    constexpr int num_channels = kNumChannelsPerSM * kNumLaunchSMs;
    const int num_experts_per_rank = kNumExpertsPerRank;
    const bool is_direct = kDirectOnly or topo.mode == topology::kModeDirect;
    const int reply_ranks = is_direct and isAfd ? topo.num_ffn_ranks() : num_scaleup_ranks;
    const int num_tokens_in_scaleup_layout =
        get_num_tokens_in_layout(kAllowMultipleReduction, reply_ranks, kNumTopk);

    // Which rows hold the data to reduce:
    //   hybrid: the scale-out receive rows, indexed by the scale-out rank (domain) owning the expert
    //   direct: the scale-up rows (the direct receive buffer), indexed by the position of the rank owning the expert
    //           (see the direct-mode note in `dispatch.cuh`)
    const bool use_incremental_combine = not isAfd and not kDirectOnly and
        combine_policy::use_incremental(topo, num_combined_tokens);
    const int num_reduce_ranks = is_direct ? reply_ranks : num_scaleout_ranks;
    const bool use_rank_layout = elastic::use_rank_layout(kAllowMultipleReduction, num_reduce_ranks, kNumTopk);
    const int num_tokens_in_layout = get_num_tokens_in_layout(kAllowMultipleReduction, num_reduce_ranks, kNumTopk);

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;   // NOTES: Here we prioritize distributing tasks to different SMs to ensure that the last wave is evenly concentrated on each SM.

    // Load buffers from scale-out or scale-up ranks
    // The scale-out receive buffer sits right after the scale-up buffer
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    const auto comm_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);
    const auto scaleup_buffer = buffer.scaleup(comm_token_layout, num_tokens_in_scaleup_layout,
                                              num_scaleout_ranks, num_max_tokens_per_rank, is_direct);
    // Direct: the rows are the scale-up buffer the combine kernel wrote (its layout, its row stride); hybrid: the
    // scale-out receive rows after it, one `num_max_tokens_per_rank` row per reduce rank
    const auto comm_buffer = is_direct ? scaleup_buffer : layout::BufferLayout<false>(
        comm_token_layout, num_tokens_in_layout, num_max_tokens_per_rank, scaleup_buffer.get_buffer_end_ptr());

    // Store buffers
    const auto output_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);
    const auto output_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, combined_x);
    const auto tma_buffer = layout::BufferLayout<false>(output_token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);

    // Bias layout
    const auto bias_0_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, bias_0);
    const auto bias_1_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, bias_1);

    struct TokenIndices {
        int stored_dst_rank_idx;
        uint32_t reduce_valid_mask;
    };
    const auto preprocess_token = [&](const int token_idx) -> TokenIndices {
        // NOTES: the "destination rank" here is the rank owning the expert: its domain (hybrid) or its position (direct)
        int stored_dst_rank_idx = -1, owner = -1;
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        if (lane_idx < kNumTopk) {
            const int dst_expert_idx = static_cast<int>(combined_topk_idx[token_idx * kNumTopk + lane_idx]);
            owner = dst_expert_idx >= 0 ? dst_expert_idx / num_experts_per_rank : -1;
            if constexpr (kDirection == kRecv) {
                // Direct AFD replies use FFN roster order. Hybrid replies use the FFN's domain.
                const int extent = topology::ffn_extent_rank(topo, owner);
                if (extent < 0)
                    owner = -1;
                else
                    stored_dst_rank_idx = is_direct ? owner : extent / num_scaleup_ranks;
            } else {
                const int owner_slot = topology::rank_slot(topo, owner);
                const int owner_domain = owner_slot / kNumMaxScaleupRanks, owner_position = owner_slot % kNumMaxScaleupRanks;
                // A selection of a masked rank's expert was dropped at dispatch: no row to reduce, weight zero
                if (owner >= 0 and (owner_slot < 0 or not topo.is_active(owner_domain, owner_position)))
                    owner = -1;
                stored_dst_rank_idx = owner >= 0 ? (is_direct ? owner_position : owner_domain) : -1;
            }
        }
        __syncwarp();

        // Sort valid top-k indices to front
        const auto [should_deduplicate, deduplicate_key] = [&]() -> std::pair<bool, int> {
            if constexpr (kUseExpandedLayout and not kAllowMultipleReduction) {
                // Activations are never reduced before
                return {false, 0};
            } else if constexpr (not kUseExpandedLayout and not kAllowMultipleReduction) {
                // Without expanded layout and multiple reduction. Should deduplicate on a per-rank basis
                return {true, owner};
            } else {
                // Should deduplicate on a per-rank (for non-hybrid mode) or a per-scale-rank (for hybrid mode) basis
                return {true, stored_dst_rank_idx};
            }
        }();
        const auto reduce_valid_mask = should_deduplicate ?
            ptx::gather(ptx::deduplicate(deduplicate_key, lane_idx) and stored_dst_rank_idx >= 0) :
            ptx::gather(stored_dst_rank_idx >= 0);
        return {stored_dst_rank_idx, reduce_valid_mask};
    };

    using combine_vec_t = int4;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);
    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
    constexpr int kChunkVec = kUnrollFactor * 32;
    constexpr int kSmallChunkVec = 32, kNumMaxSmallBatchTokens = 16;
    const bool use_chunking = is_direct and num_combined_tokens < 1024;
    const bool is_small_batch = use_chunking and num_combined_tokens <= kNumMaxSmallBatchTokens;
    const int chunk_vec = is_small_batch ? kSmallChunkVec : kChunkVec;
    // Small direct batches assign disjoint hidden slices to warps; otherwise each warp owns a row.
    const int num_items_per_token = use_chunking ? kHiddenVec / chunk_vec : 1;
    const int num_work_items = num_combined_tokens * num_items_per_token;

    // These indices are immutable inputs; receive payload and bias loads stay after the main-kernel wait.
    int cached_token_idx = -1;
    TokenIndices token_indices = {-1, 0u};
    if (use_chunking and global_warp_idx < num_work_items) {
        cached_token_idx = global_warp_idx / num_items_per_token;
        token_indices = preprocess_token(cached_token_idx);
    }

    // Main combine waits for final completion at larger batches; small hybrid batches poll their rows below.
    // NOTES: PDL is used, please do not use `__ldg`
    cudaGridDependencySynchronize();
    EP_PROFILE_STAMP(profile_workspace, CombineReduceReady);

    int64_t* ready_atomic_buff = nullptr;
    if (use_incremental_combine) {
        const auto ctx = nixl::load_context(topo.transport);
        ready_atomic_buff = layout::WorkspaceLayout(ctx.local_base).get_combine_ready_atomic_buff();
    }

    // Read from buffers and do reduction
    for (int item_idx = global_warp_idx; item_idx < num_work_items; item_idx += kNumWarps * kNumSMs) {
        const int token_idx = item_idx / num_items_per_token;
        const int chunk_idx = item_idx % num_items_per_token;
        if (token_idx != cached_token_idx) {
            token_indices = preprocess_token(token_idx);
            cached_token_idx = token_idx;
        }
        const int stored_dst_rank_idx = token_indices.stored_dst_rank_idx;
        const auto reduce_valid_mask = token_indices.reduce_valid_mask;

        // One lane per remote producing domain waits for this token's cumulative channel watermark
        if (use_incremental_combine) {
            const bool lane_polls = ptx::deduplicate(stored_dst_rank_idx, lane_idx) and
                                    stored_dst_rank_idx >= 0 and stored_dst_rank_idx != topo.scaleout_rank_idx;
            if (lane_polls) {
                const int channel_idx = token_idx % num_channels;
                const auto completion_ptr = ready_atomic_buff +
                    channel_idx * topology::kNumMaxScaleoutRanksCap + stored_dst_rank_idx;
                comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
                    const auto signal = ptx::ld_volatile<int64_t>(completion_ptr);
                    if (signal > token_idx) {
                        ptx::fence_acq_rel_sys();
                        return true;
                    }
                    if (is_last_check) {
                        printf("NIXL EP adaptive combine (reduce epilogue) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "channel: %d, source domain: %d, token: %d, signal: %lld\n",
                               topo.scaleout_rank_idx, num_scaleout_ranks, topo.scaleup_rank_idx, num_scaleup_ranks,
                               channel_idx, stored_dst_rank_idx, token_idx, static_cast<long long>(signal));
                    }
                    return false;
                });
            }
            __syncwarp();
        }

        // Iterate over per-hidden-chunk stage
        // Specialize the gather slot count for the runtime layout.
        const auto reduce_with = [&]<int kNumTokensInLayout>() {
            int topk_slot_idx[kNumTokensInLayout];
            compute_topk_slots(
                topk_slot_idx, reduce_valid_mask,
                [=](int idx) {
                    return use_rank_layout ? ptx::exchange(stored_dst_rank_idx, idx) : idx;
                }
            );
            const auto reduce_chunk = [&]<int kChunkHiddenVec, int kChunkUnroll, bool kBatchRowLoads = false>(int vec_offset) {
                combine_reduce<kChunkHiddenVec, kChunkUnroll, kNumTokensInLayout, kBatchRowLoads>(
                    lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()) + vec_offset,
                    [=](int slot_idx) {
                        return static_cast<combine_vec_t*>(
                            comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx).get_base_ptr()) + vec_offset;
                    },
                    [=]() {
                        ptx::tma_store_wait();
                        __syncwarp();
                    },
                    bias_0 == nullptr ? nullptr :
                        static_cast<combine_vec_t*>(bias_0_buffer.get_token_buffer(token_idx).get_base_ptr()) + vec_offset,
                    bias_1 == nullptr ? nullptr :
                        static_cast<combine_vec_t*>(bias_1_buffer.get_token_buffer(token_idx).get_base_ptr()) + vec_offset);
            };
            if (not use_chunking)
                reduce_chunk.template operator()<kHiddenVec, kUnrollFactor>(0);
            else if (is_small_batch)
                reduce_chunk.template operator()<kSmallChunkVec, 1, true>(chunk_idx * kSmallChunkVec);
            else
                reduce_chunk.template operator()<kChunkVec, kUnrollFactor>(chunk_idx * kChunkVec);
        };
        switch (num_tokens_in_layout) {
            case 1: reduce_with.template operator()<1>(); break;
            case 2: reduce_with.template operator()<2>(); break;
            case 4: reduce_with.template operator()<(kNumTopk >= 4 ? 4 : kNumTopk)>(); break;
            default: reduce_with.template operator()<kNumTopk>(); break;
        }
        ptx::tma_store_fence();
        __syncwarp();

        // Issue TMA copy
        if (ptx::elect_one_sync()) {
            const int byte_offset = chunk_idx * chunk_vec * sizeof(combine_vec_t);
            const int num_bytes = use_chunking ? chunk_vec * sizeof(combine_vec_t) : kNumHiddenBytes;
            ptx::tma_store_1d(math::advance_ptr<int8_t>(output_buffer.get_token_buffer(token_idx).get_base_ptr(), byte_offset),
                              math::advance_ptr<int8_t>(tma_buffer.get_base_ptr(), byte_offset), num_bytes);
            ptx::tma_store_commit();
        }
        __syncwarp();
    }
    EP_PROFILE_STAMP(profile_workspace, CombineReduceSubmitted);
    ptx::tma_store_wait();
}

}  // namespace nixl::runtime::ep::elastic::adaptive
