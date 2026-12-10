// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <nixl_ep_v2/common/comm.cuh>
#include <nixl_ep_v2/common/compiled.cuh>
#include <nixl_ep_v2/common/ptx.cuh>
#include <nixl_ep_v2/common/layout.cuh>
#include <nixl_ep_v2/common/topology.cuh>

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
                             uint8_t* token_result_imm_completions,
                             layout::CombineRecvBuffers buffer,
                             void* bias_0, void* bias_1,
                             const int num_combined_tokens,
                             const topology::EPTopology* topology_ptr,
                             const int num_max_tokens_per_rank) {
    // Topology
    const auto topo = topology::load(topology_ptr);
#if defined(EP_ADAPTIVE_PROFILE) && EP_ADAPTIVE_PROFILE
    const auto profile_workspace = nixl::load_context(topo.transport).local_base;
#endif
    EP_PROFILE_STAMP(profile_workspace, CombineReduceEntry);
    const int num_scaleout_ranks = topo.num_scaleout_ranks, num_scaleup_ranks = topo.num_scaleup_ranks;
    constexpr int num_channels = kNumChannelsPerSM * kNumLaunchSMs;
    const int num_experts_per_rank = kNumExpertsPerRank;
    const bool is_direct = kDirectOnly or topo.mode == topology::kModeDirect;
    const int reply_ranks = is_direct and kDirection != kFused ? topo.afd->num_ffn_ranks : num_scaleup_ranks;
    const int num_tokens_in_scaleup_layout =
        get_num_tokens_in_layout(kAllowMultipleReduction, reply_ranks, kNumTopk);

    // Which rows hold the data to reduce:
    //   hybrid: the scale-out receive rows, indexed by the scale-out rank (domain) owning the expert
    //   direct: the scale-up rows (the direct receive buffer), indexed by the position of the rank owning the expert
    //           (see the direct-mode note in `dispatch.cuh`)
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
            const auto expert = combined_topk_idx[token_idx * kNumTopk + lane_idx];
            const int extent_expert =
                topology::world_expert_to_extent<kNumMaxScaleupRanks, kNumExpertsPerRank, kDirection == kRecv>(topo, static_cast<int>(expert));
            owner = extent_expert >= 0 ? extent_expert / num_experts_per_rank : -1;
            if (owner >= 0) {
                if (is_direct and kDirection == kRecv) {
                    // AFD expert IDs index the dense FFN roster used for reply rows.
                    stored_dst_rank_idx = expert / num_experts_per_rank;
                } else {
                    stored_dst_rank_idx =
                        is_direct ? owner % num_scaleup_ranks : owner / num_scaleup_ranks;
                }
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
    constexpr int kNumChunks = kHiddenVec / kChunkVec;
    const int hybrid_warps_per_token = not is_direct and num_combined_tokens > 0 and num_combined_tokens <= kNumWarps * kNumSMs / 2 ?
        min(kNumChunks, kNumWarps * kNumSMs / num_combined_tokens) : 1;
    const bool use_chunking = is_direct ? num_combined_tokens < 1024 : hybrid_warps_per_token > 1;
    const bool is_small_batch = is_direct and use_chunking and num_combined_tokens <= kNumMaxSmallBatchTokens;
    const int chunk_vec = is_small_batch ? kSmallChunkVec : kChunkVec;
    const int num_items_per_token = is_direct ? (use_chunking ? kHiddenVec / chunk_vec : 1) : hybrid_warps_per_token;
    const int num_work_items = num_combined_tokens * num_items_per_token;

    // These indices are immutable inputs; receive payload and bias loads stay after the main-kernel wait.
    const int first_token_idx = global_warp_idx / num_items_per_token;
    int cached_token_idx = -1;
    TokenIndices token_indices = {-1, 0u};
    if ((use_chunking or not is_direct) and global_warp_idx < num_work_items) {
        cached_token_idx = first_token_idx;
        token_indices = preprocess_token(cached_token_idx);
    }

    // NOTES: PDL is used, please do not use `__ldg`
    cudaGridDependencySynchronize();
    EP_PROFILE_STAMP(profile_workspace, CombineReduceReady);

    const auto finish_token = [&](const int token_idx, const int chunk_idx, const TokenIndices& indices, const int num_chunks = 1) {
        const int stored_dst_rank_idx = indices.stored_dst_rank_idx;
        const auto reduce_valid_mask = indices.reduce_valid_mask;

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
            const auto reduce_chunk = [&]<int kChunkHiddenVec, int kChunkUnroll, bool kBatchRowLoads = false>(int vec_offset, bool wait_for_staging = true) {
                combine_reduce<kChunkHiddenVec, kChunkUnroll, kNumTokensInLayout, kBatchRowLoads>(
                    lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()) + vec_offset,
                    [=](int slot_idx) {
                        return static_cast<combine_vec_t*>(
                            comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx).get_base_ptr()) + vec_offset;
                    },
                    [=]() {
                        if (wait_for_staging) {
                            ptx::tma_store_wait();
                            __syncwarp();
                        }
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
            else {
                #pragma unroll 1
                for (int i = 0; i < num_chunks; ++ i)
                    reduce_chunk.template operator()<kChunkVec, kUnrollFactor>((chunk_idx + i) * kChunkVec, i == 0);
            }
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
            const int num_bytes = use_chunking ? num_chunks * chunk_vec * sizeof(combine_vec_t) : kNumHiddenBytes;
            ptx::tma_store_1d(math::advance_ptr<int8_t>(output_buffer.get_token_buffer(token_idx).get_base_ptr(), byte_offset),
                              math::advance_ptr<int8_t>(tma_buffer.get_base_ptr(), byte_offset), num_bytes);
            ptx::tma_store_commit();
        }
        __syncwarp();
    };

    if (is_direct) {
        for (int item_idx = global_warp_idx; item_idx < num_work_items; item_idx += kNumWarps * kNumSMs) {
            const int token_idx = item_idx / num_items_per_token;
            if (token_idx != cached_token_idx) {
                token_indices = preprocess_token(token_idx);
                cached_token_idx = token_idx;
            }
            finish_token(token_idx, item_idx % num_items_per_token, token_indices);
        }
        EP_PROFILE_STAMP(profile_workspace, CombineReduceSubmitted);
        ptx::tma_store_wait();
        return;
    }

    // Every worker for a token polls the channel used by that token's forwarder.
    const int fw_logical_channel = first_token_idx % num_channels;
    const auto ctx = nixl::load_context(topo.transport);
    const int rx_nixl_channel = comm::get_nixl_channel_idx(
        fw_logical_channel % kNumLaunchSMs, fw_logical_channel / kNumLaunchSMs,
        kNumLaunchSMs, ctx.num_channels);
    const nixl::NIXLTransport completion_transport(ctx, rx_nixl_channel);
    const int peer_id = topo.is_scaleout_active(lane_idx) ? topology::scaleout_peer<kNumMaxScaleupRanks>(topo, lane_idx) : -1;

    if (hybrid_warps_per_token > 1) {
        if (global_warp_idx < num_work_items) {
            const int worker = global_warp_idx % hybrid_warps_per_token;
            const unsigned domains = ptx::reduce_or(token_indices.stored_dst_rank_idx >= 0 ?
                                                    1u << token_indices.stored_dst_rank_idx : 0u);
            const unsigned remote_domains = domains & ~(1u << topo.scaleout_rank_idx);
            const bool reads_peer = (remote_domains & (1u << lane_idx)) != 0;
            if (remote_domains != 0) {
                uint64_t ci = 0;
                if (reads_peer) {
                    const auto& usage = topo.completion_usage[peer_id * ctx.num_channels + rx_nixl_channel];
                    ci = usage.dispatch_start_ci + usage.dispatch_consumed;
                }
                bool waiting = reads_peer;
                comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
                    uint32_t immediate;
                    if (waiting and completion_transport.poll_signal(peer_id, ci, immediate))
                        waiting = immediate != static_cast<uint32_t>(first_token_idx);
                    const bool ready = __all_sync(0xffffffffu, not waiting);
                    if (is_last_check and not ready and lane_idx == 0)
                        printf("NIXL EP V2 combine CQ timeout, token: %d, warp: %d\n", first_token_idx, global_warp_idx);
                    return ready;
                });
                __syncwarp();
            }
            const int chunk_begin = worker * kNumChunks / hybrid_warps_per_token;
            const int chunk_end = (worker + 1) * kNumChunks / hybrid_warps_per_token;
            finish_token(first_token_idx, chunk_begin, token_indices, chunk_end - chunk_begin);
            // Each worker reads the same notification, so only one counts it for this peer.
            if (worker == 0 and reads_peer)
                atomicAdd(&topo.completion_usage[peer_id * ctx.num_channels + rx_nixl_channel].combined_consumed, 1ull);
        }
        EP_PROFILE_STAMP(profile_workspace, CombineReduceSubmitted);
        ptx::tma_store_wait();
        return;
    }

    const int warps_per_fw_channel = 1 + (kNumWarps * kNumSMs - 1 - fw_logical_channel) / num_channels;
    const int token_stride = warps_per_fw_channel * num_channels;

    // Lane d polls one CQ for domain d, with its own cursor and consumed-completion count.
    uint64_t local_ci_per_peer = 0;
    unsigned int completions_per_peer = 0;
    bool lane_has_remote_tokens = false;
    int pending_tokens = 0;

    // Every token's state is initialized before this warp starts consuming CQEs.
    for (int token_idx = global_warp_idx; token_idx < num_combined_tokens; token_idx += token_stride) {
        const auto indices = token_idx == cached_token_idx ? token_indices : preprocess_token(token_idx);
        const unsigned domains = ptx::reduce_or(indices.stored_dst_rank_idx >= 0 ?
                                                1u << indices.stored_dst_rank_idx : 0u);
        const unsigned remote_domains = domains & ~(1u << topo.scaleout_rank_idx);
        const int remaining = __popc(remote_domains);
        if (lane_idx == 0)
            token_result_imm_completions[token_idx] = remaining;
        if ((remote_domains & (1u << lane_idx)) != 0) {
            if (not lane_has_remote_tokens) {
                const auto& usage = topo.completion_usage[peer_id * ctx.num_channels + rx_nixl_channel];
                local_ci_per_peer = usage.dispatch_start_ci + usage.dispatch_consumed;
            }
            lane_has_remote_tokens = true;
        }
        if (remaining == 0)
            finish_token(token_idx, 0, indices);
        else
            ++ pending_tokens;
    }

    int pending_token = -1;
    while (pending_tokens > 0) {
        unsigned ready = 0;
        comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
            if (lane_has_remote_tokens and pending_token < 0) {
                uint32_t immediate;
                while (completion_transport.poll_signal(
                           peer_id, local_ci_per_peer, immediate)) {
                    EP_DEVICE_ASSERT(immediate < static_cast<uint32_t>(num_combined_tokens));
                    const int received_token = static_cast<int>(immediate);
                    if (received_token % token_stride == global_warp_idx) {
                        pending_token = received_token;
                        ++ completions_per_peer;
                        break;
                    }
                }
            }
            ready = ptx::gather(pending_token >= 0);
            if (is_last_check and not ready and lane_idx == 0)
                printf("NIXL EP V2 shared combine CQ timeout, domain: %d, position: %d, warp: %d, pending tokens: %d\n",
                       topo.scaleout_rank_idx, topo.scaleup_rank_idx, global_warp_idx, pending_tokens);
            return !!ready;
        });
        // The poller's CQ acquire must precede every lane's payload reads.
        __syncwarp();
        while (ready != 0) {
            const int domain = __ffs(ready) - 1;
            const int token_idx = ptx::exchange(pending_token, domain);
            int remaining = 0;
            if (lane_idx == 0)
                remaining = -- token_result_imm_completions[token_idx];
            remaining = ptx::exchange(remaining, 0);
            if (remaining == 0) {
                const auto indices = token_idx == cached_token_idx ? token_indices : preprocess_token(token_idx);
                finish_token(token_idx, 0, indices);
                -- pending_tokens;
            }
            if (lane_idx == domain)
                pending_token = -1;
            ready &= ready - 1;
        }
    }

    // Record this warp's consumed completions with one relaxed GPU atomic per used
    // peer/NIXL channel. CQEs belonging to other warps are not counted.
    // The next dispatch adds both counts to its starting index.
    if (completions_per_peer != 0)
        atomicAdd(&topo.completion_usage[peer_id * ctx.num_channels + rx_nixl_channel].combined_consumed,
                  static_cast<unsigned long long>(completions_per_peer));
    EP_PROFILE_STAMP(profile_workspace, CombineReduceSubmitted);
    ptx::tma_store_wait();
}

}  // namespace nixl::runtime::ep::elastic::adaptive
