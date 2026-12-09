// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <nixl_ep_v2/impls/adaptive/afd.cuh>
#include <nixl_ep_v2/common/layout.cuh>
#include <nixl_ep_v2/common/math.cuh>
#include <nixl_ep_v2/common/nixl_transport.cuh>
#include <nixl_ep_v2/common/ptx.cuh>
#include <nixl_ep_v2/common/topology.cuh>
#include <nixl_ep_v2/impls/adaptive/combine_policy.cuh>
#include <nixl_ep_v2/impls/combine_utils.cuh>

namespace nixl::runtime::ep::elastic::adaptive {

// Combine on a fixed grid; `EPTopology` supplies the rank decomposition.
// Elastic on the NIXL transport: masked positions have no linked list and get no tails, masked domains are not sent to (see `topology.cuh`)
template <bool kUseExpandedLayout, bool kAllowMultipleReduction, bool kDirectOnly,
          int kNumLaunchSMs,
          int kNumChannelsPerSM,
          int kNumMaxScaleupRanks,
          int kHidden,
          int kNumTopk,
          int64_t kNumTimeoutCycles,
          int kNumWarps,
          int kDirection = kFused,
          int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumMaxScaleupRanks, 32),
          int kNumScaleupUpdateInterval = 3,
          int kNumScaleupWarps = kNumChannelsPerSM,
          int kNumForwardWarps = kNumChannelsPerSM,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16)>
__global__ void __launch_bounds__(kNumThreads, 1)
adaptive_combine_impl(nv_bfloat16* x,
                      int* src_metadata,
                      int* psum_num_recv_tokens_per_scaleup_rank,
                      int* channel_linked_list,
                      layout::CombineRecvBuffers buffer, void* send_buffer,
                      const topology::EPTopology* topology_ptr,
                      int num_reduced_tokens,
                      const int num_combined_tokens,
                      const int num_max_tokens_per_rank) {
    nixl::require_gpu_rdma<not kDirectOnly>();
    EP_STATIC_ASSERT(kNumMaxScaleupRanks <= topology::kNumMaxScaleupRanksCap, "Too many scale-up ranks");
    EP_STATIC_ASSERT(kNumLaunchSMs % 2 == 0, "The adaptive grid is launched in clusters of two");
    EP_STATIC_ASSERT(kDirectOnly or (kNumScaleupWarps == kNumChannelsPerSM and kNumForwardWarps == kNumChannelsPerSM and
                                    kNumWarps == kNumScaleupWarps + kNumForwardWarps),
                     "Hybrid combine requires one scale-up and one forward warp per channel");
    EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    // Topology: uniform per block, read once
    auto topo = topology::load(topology_ptr);

    topo.check_launch();
    const bool is_direct = kDirectOnly or topo.mode == topology::kModeDirect;
    if (is_direct and kDirection != kFused) {
        topo.scaleup_mask = kDirection == kSend ? topo.afd->attention_mask : topo.afd->ffn_mask;
    }

    // The transport context comes from the topology descriptor (`EPTopology`)
    const auto ctx = nixl::load_context(topo.transport);
    EP_PROFILE_STAMP(ctx.local_base, CombineEntry);

    const int num_scaleout_ranks = topo.num_scaleout_ranks, num_scaleup_ranks = topo.num_scaleup_ranks;
    const int scaleout_rank_idx = topo.scaleout_rank_idx, scaleup_rank_idx = topo.scaleup_rank_idx;
    constexpr int num_channels = kNumChannelsPerSM * kNumLaunchSMs;
    const int num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels);
    const int num_tokens_in_linked_list = num_scaleout_ranks * num_max_tokens_per_channel + 1;

    // Layout decisions
    const bool use_scaleout_rank_layout = use_rank_layout(kAllowMultipleReduction, num_scaleout_ranks, kNumTopk);
    const int reply_ranks = is_direct and kDirection != kFused ? topo.afd->num_ffn_ranks : num_scaleup_ranks;
    const bool use_scaleup_rank_layout =
        use_rank_layout(kAllowMultipleReduction, reply_ranks, kNumTopk);
    const int num_tokens_in_scaleout_layout = get_num_tokens_in_layout(kAllowMultipleReduction, num_scaleout_ranks, kNumTopk);
    const int num_tokens_in_scaleup_layout =
        get_num_tokens_in_layout(kAllowMultipleReduction, reply_ranks, kNumTopk);

    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;
    constexpr int kMetadataStride = 2 + kNumTopk;

    using combine_vec_t = int4;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);

    // Workspaces
    const auto workspace_layout = layout::WorkspaceLayout(ctx.local_base);
    const auto ready_atomic_buff = workspace_layout.get_combine_ready_atomic_buff();

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens < 0)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumMaxScaleupRanks);

    // Token layouts
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);

    // TMA buffers
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    const auto tma_buffer = layout::BufferLayout<true>(
        token_layout, kNumWarps, 1, smem).get_rank_buffer(warp_idx).get_token_buffer(0);

    // All the buffer layouts
    auto scaleup_buffer = buffer.scaleup(token_layout, num_tokens_in_scaleup_layout,
                                        num_scaleout_ranks, num_max_tokens_per_rank, is_direct);
    auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_tokens_in_scaleout_layout, num_max_tokens_per_rank,
        scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, kAllowMultipleReduction ? 1 : kNumTopk, num_channels * (num_scaleout_ranks * num_max_tokens_per_channel),
        send_buffer);

    // Init TMA for scale-up and forward warps
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // The data warp's channel: SM-major, one scale-up and one forward warp per channel
    const int channel_in_sm_idx = warp_idx % kNumChannelsPerSM;
    const int channel_idx = sm_idx * kNumChannelsPerSM + channel_in_sm_idx;

    // Transport handle. Each warp is a channel, spread over the fixed launch grid and the context's channel count (`comm::get_channel_idx`)
    const auto transport = nixl::NIXLTransport(ctx, comm::get_channel_idx<kNumLaunchSMs, kNumChannelsPerSM>(sm_idx, channel_in_sm_idx, ctx.num_channels));

    const bool use_incremental_combine = kDirection == kFused and not kDirectOnly and combine_policy::use_incremental(topo, num_combined_tokens);
    const bool separate_buffer = kDirection == kFused and scaleup_buffer.base == buffer.separate;
    if (is_direct) {
        if constexpr (kDirection != kSend) {
            comm::peer_ready_publish_rt<kNumThreads, kNumMaxScaleupRanks>(
                transport, workspace_layout, topo, sm_idx, thread_idx, [&](int peer) {
                    return not comm::skip_combine_ready(workspace_layout, peer, separate_buffer);
                });
        }
    } else {
        // Reset both completion protocols before the entry barrier lets remote producers send.
        if (warp_idx >= kNumScaleupWarps and topo.is_scaleout_active(lane_idx)) {
            ptx::st_relaxed_sys(ready_atomic_buff + channel_idx * topology::kNumMaxScaleoutRanksCap + lane_idx,
                                int64_t{0});
        }
        comm::gpu_barrier_rt<kNumThreads, kNumTimeoutCycles, comm::kHybridCombineTag0, kNumMaxScaleupRanks, false, true, true>(
            ctx, workspace_layout, topo, sm_idx, thread_idx);
    }
    EP_PROFILE_STAMP(ctx.local_base, CombineEntryBarrier);

    // Adjust register count at certain cases
    // TODO: support more cases, or try to make channel count more aligned
    const bool kAdjustRegisters = (kNumChannelsPerSM == 4 or kNumChannelsPerSM == 8) and not kUseExpandedLayout;
    constexpr int kNumRegistersForScaleupWarps = 40;
    constexpr int kNumRegistersForForwardWarps = 256 - kNumRegistersForScaleupWarps;

    // Local reduction of a token's valid top-k rows of `x` into the warp's TMA buffer (direct path and hybrid scale-up warps)
    const auto reduce_topk_into_smem = [&](int stored_topk_slot_idx, uint32_t reduce_valid_mask) {
        // Sort valid top-k indices to front
        int topk_slot_idx[kNumTopk];
        compute_topk_slots(
            topk_slot_idx, reduce_valid_mask,
            [=](int idx) {
                return ptx::exchange(stored_topk_slot_idx, idx);
            }
        );

        // Reduce into shared memory
        constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
        combine_reduce<kHiddenVec, kUnrollFactor, 1>(
            lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
            /* Get source base */ [=](int slot_idx) {
                return math::advance_ptr<combine_vec_t>(
                    x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
            },
            /* Wait buffer release */ [=]() {
                ptx::tma_store_wait();
                __syncwarp();
            }
        );
        ptx::tma_store_fence();
        __syncwarp();
    };

    // Direct mode: every warp TMA-stores its share of the tokens straight into the source rank's receive rows over NVLink,
    // and the reduce epilogue reads those rows from the scale-up buffer, addressed by the source rank's position.
    // Direct mode uses no forwarding stage or linked list.
    if (is_direct) {
        // A rank's position inside its domain (from its rank index): the NVLink peer the direct path addresses
        const auto position_of = [=](int rank) { return rank % num_scaleup_ranks; };

        // Rotate the warp index by rank so that peers spread their writes.
        const auto rotated_warp_idx = (warp_idx + scaleup_rank_idx) % kNumWarps;
        const auto global_warp_idx = rotated_warp_idx * kNumLaunchSMs + sm_idx;

        comm::AcquiredReadyMask<kNumMaxScaleupRanks> acquired_ready;
        const auto acquire_ready = [&](int pos) {
            comm::peer_ready_acquire_rt<kNumTimeoutCycles, comm::kDirectCombineTag, kNumMaxScaleupRanks>(
                acquired_ready, workspace_layout, topo, pos, separate_buffer);
        };

        // Static scheduling keeps one contiguous share per warp. Dynamic scheduling uses 1--8-row chunks;
        // the first wave is static and later chunks are claimed while the preceding stores drain.
        constexpr int kNumMaxChunkRows = 8, kNumChunkWaves = 4;
        constexpr int num_total_warps = kNumLaunchSMs * kNumWarps;
        const int num_tokens_per_warp = math::ceil_div(num_reduced_tokens, num_total_warps);
        const int dyn_chunk_rows = max(1, min(kNumMaxChunkRows, num_reduced_tokens / (kNumChunkWaves * num_total_warps)));
        const int dyn_num_chunks = math::ceil_div(num_reduced_tokens, dyn_chunk_rows);
        const bool take_chunks = dyn_num_chunks > num_total_warps;
        const int chunk_rows = take_chunks ? dyn_chunk_rows : num_tokens_per_warp;
        const int num_chunks = chunk_rows > 0 ? math::ceil_div(num_reduced_tokens, chunk_rows) : 0;
        // Interleave equal row regions and rotate by position to spread writes. Under uneven routing these
        // regions need not match source-rank boundaries; skipping the padded end still visits every chunk once.
        const int num_regions = take_chunks ? num_scaleup_ranks : 1;
        const int chunks_per_region = math::ceil_div(num_chunks, num_regions);
        const int num_sequence = num_regions * chunks_per_region;
        const auto next_chunk = [&]() {
            if (not take_chunks)
                return num_sequence;
            int next = 0;
            if (lane_idx == 0)
                next = num_total_warps + static_cast<int>(atomicAdd(workspace_layout.get_take_counter_ptr(1), 1u));
            return __shfl_sync(0xffffffff, next, 0);
        };
        const auto process_token = [&](const int i) {
            // Source token: rank from the global index, master top-k lane from the slot-relative field
            const int src_global_token_idx = __ldg(src_metadata + i * kMetadataStride);
            const int src_token_idx = src_global_token_idx % num_max_tokens_per_rank;
            const int src_rank_idx = src_global_token_idx / num_max_tokens_per_rank;
            const int src_peer = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, position_of(src_rank_idx));   // the source rank's NVLink peer, by its position
            const int src_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1) % kNumTopk;

            // Destination row in the source rank's receive rows, addressed over NVLink.
            auto peer_buffer = scaleup_buffer;
            peer_buffer.base = transport.get_p2p_ptr(peer_buffer.base, src_peer);
            EP_DEVICE_ASSERT(peer_buffer.base != nullptr);
            const int reply_index =
                kDirection == kSend ? topo.afd->role_index[scaleup_rank_idx] : scaleup_rank_idx;
            auto master_token_buffer =
                peer_buffer.get_rank_buffer(use_scaleup_rank_layout ? reply_index : src_topk_idx)
                    .get_token_buffer(src_token_idx);

            // Read source indices for expand mode
            int stored_topk_slot_idx = -1;
            if constexpr (kUseExpandedLayout) {
                if (lane_idx < kNumTopk)
                    stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
                __syncwarp();
            }

            // Every lane acquires before any arm can issue the row's remote TMA stores.
            acquire_ready(position_of(src_rank_idx));

            // 3 cases:
            //  - no expand + no reduce, or expand + no reduce
            //  - expand + reduce
            //  - expand + send all
            auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
            auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
            if (no_local_reduce) {
                int token_idx_in_tensor = i;
                if constexpr (kUseExpandedLayout)
                    token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

                // No reduce
                if (ptx::elect_one_sync()) {
                    const auto load_ptr =
                        math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                    ptx::tma_store_wait();
                    ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                    ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                    ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                    ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                    ptx::tma_store_commit();
                }
                __syncwarp();
            } else if constexpr (kAllowMultipleReduction) {
                // Do local reduction
                reduce_topk_into_smem(stored_topk_slot_idx, reduce_valid_mask);

                // Issue TMA stores
                if (ptx::elect_one_sync()) {
                    ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                    ptx::tma_store_commit();
                }
                __syncwarp();
            } else {
                // No local reduction, send all data (expanded send)
                #pragma unroll
                for (int k = 0; k < kNumTopk; ++ k) {
                    const auto slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                    if (slot_idx >= 0) {
                        const auto src_token_ptr = math::advance_ptr<int4>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                        const auto token_buffer =
                            peer_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx);
                        if (ptx::elect_one_sync()) {
                            ptx::tma_store_wait();
                            ptx::tma_load_1d(tma_buffer.get_base_ptr(), src_token_ptr, mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                            ptx::tma_store_1d(token_buffer.get_base_ptr(),
                                              tma_buffer.get_base_ptr(), kNumHiddenBytes);
                            ptx::tma_store_commit();
                        }
                        __syncwarp();
                    }
                }
            }
            __syncwarp();
        };

        for (int chunk = global_warp_idx; chunk < num_sequence; chunk = next_chunk()) {
            const int mapped_chunk = take_chunks ?
                ((chunk % num_regions + scaleup_rank_idx) % num_regions) * chunks_per_region + chunk / num_regions : chunk;
            if (mapped_chunk >= num_chunks)
                continue;
            const int token_start_idx = mapped_chunk * chunk_rows;
            const int token_end_idx = min(token_start_idx + chunk_rows, num_reduced_tokens);
            for (int i = token_start_idx; i < token_end_idx; ++ i)
                process_token(i);
        }

        EP_PROFILE_STAMP(ctx.local_base, CombineScaleupSubmitted);

        // Every row store completes before the grid arrival; only the last block exchanges ARRIVED.
        constexpr int kEndBarrierIndex = 1;
        const bool is_last = comm::direct_grid_arrive<kNumThreads, kEndBarrierIndex>(
            workspace_layout.get_direct_grid_counter_ptr(), kNumLaunchSMs);
        if (is_last and warp_idx == 0) {
            // Every data warp has finished claiming; reset before publishing ARRIVED.
            if (lane_idx == 0)
                *workspace_layout.get_take_counter_ptr(1) = 0u;
            if constexpr (kDirection == kFused) {
                comm::peer_arrived_exchange_rt<kNumTimeoutCycles,
                                               comm::kDirectCombineTag,
                                               kNumMaxScaleupRanks>(
                    transport, workspace_layout, topo, lane_idx, separate_buffer);
            }
            if constexpr (kDirection == kSend or kDirection == kRecv) {
                finish_afd_exchange<kDirection,
                                    false,
                                    kNumTimeoutCycles,
                                    comm::kDirectCombineTag,
                                    kNumMaxScaleupRanks>(
                    transport, workspace_layout, topo, lane_idx);
            }
            cudaTriggerProgrammaticLaunchCompletion();
        }
        EP_PROFILE_STAMP(ctx.local_base, CombineMainEnd);
        return;
    }

    // Different warp roles (hybrid mode)
    if (warp_idx < kNumScaleupWarps) {
        // Adjust registers
        if constexpr (kAdjustRegisters)
            ptx::warpgroup_reg_dealloc<kNumRegistersForScaleupWarps>();

        // Shift into the right buffer if using rank layout
        if (use_scaleup_rank_layout)
            scaleup_buffer = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Tail issuer
        // `st.release.sys` is pretty slow, so do it by an interval
        int update_counter = 0;
        int stored_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        int stored_old_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
        const auto update_tails = [&](bool finish = false) {
            ++ update_counter;
            if (finish or update_counter == kNumScaleupUpdateInterval) {
                // Wait all TMA stores to finish
                ptx::tma_store_wait();
                __syncwarp();

                // Issue
                #pragma unroll
                for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                    if (const auto j = i * 32 + lane_idx; topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, j)) {
                        // NOTES: save some traffic with `stored_old_num_tokens_sent`
                        // Also, we cannot rewrite a finished slot, if the peer is going to clean it
                        if (stored_num_tokens_sent[i] != stored_old_num_tokens_sent[i]) {
                            ptx::st_release_sys(transport.get_p2p_ptr(
                                tail_ptr, topology::scaleup_peer<kNumMaxScaleupRanks>(topo, j)), stored_num_tokens_sent[i]);
                        }
                        stored_old_num_tokens_sent[i] = stored_num_tokens_sent[i];
                    }
                }
                update_counter = 0;
            }
            __syncwarp();
        };

        // Shape of `channel_linked_list`: `[num_channels, num_scaleout_ranks * num_max_tokens_per_channel + 1, num_scaleup_ranks]`
        // Iterate until all scale-up peers finish
        int dst_scaleup_rank_idx = channel_idx;
        int stored_ll_idx[kNumScaleupRanksPerLane] = {}, stored_token_idx[kNumScaleupRanksPerLane] = {};
        while (kDirection != kRecv) {
            // Load token indices in the list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                const auto j = i * 32 + lane_idx;
                stored_token_idx[i] = topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, j) ?
                    __ldg(channel_linked_list +
                          channel_idx * num_tokens_in_linked_list * num_scaleup_ranks +
                          stored_ll_idx[i] * num_scaleup_ranks + j) : -1;
            }
            __syncwarp();

            // Check whether all ranks are finished
            bool exited = true;
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                exited &= ptx::all(stored_token_idx[i] < 0);
            if (exited)
                break;

            // Process tokens for all ranks together using bitmask to skip inactive ranks
            unsigned wip_mask[kNumScaleupRanksPerLane];
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                wip_mask[j] = ptx::gather(stored_token_idx[j] >= 0);
            const auto any_wip = [&]() {
                bool any = false;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    any |= wip_mask[j] != 0;
                return any;
            };
            while (any_wip()) {
                // Find next active rank after `dst_scaleup_rank_idx` (round-robin)
                const auto start = (dst_scaleup_rank_idx + 1) % num_scaleup_ranks;
                int next_idx = -1, lowest_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto shift = start - j * 32;  // bits of this word below `start`
                    const auto hi_mask = shift <= 0 ? wip_mask[j] : (shift >= 32 ? 0u : ((wip_mask[j] >> shift) << shift));
                    if (next_idx < 0 and hi_mask != 0)
                        next_idx = j * 32 + ptx::ffs(hi_mask);
                    if (lowest_idx < 0 and wip_mask[j] != 0)
                        lowest_idx = j * 32 + ptx::ffs(wip_mask[j]);
                }
                dst_scaleup_rank_idx = next_idx >= 0 ? next_idx : lowest_idx;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    wip_mask[j] ^= (dst_scaleup_rank_idx >> 5) == j ? (1u << (dst_scaleup_rank_idx & 31)) : 0u;

                // Exchange token index from the owning lane using static partition iteration
                int token_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = dst_scaleup_rank_idx - j * 32;
                    token_idx = src_lane_idx == lane_idx ? stored_token_idx[j] : token_idx;
                }
                token_idx = ptx::exchange(token_idx, dst_scaleup_rank_idx % 32);

                // Get source metadata and decide the destination buffer
                const auto src_global_token_idx = __ldg(src_metadata + token_idx * kMetadataStride + 0);
                const auto src_token_idx = src_global_token_idx % num_max_tokens_per_rank;
                const auto src_scaleout_rank_idx = src_global_token_idx / (num_max_tokens_per_rank * num_scaleup_ranks);
                auto token_buffer = [&]() {
                    if (use_scaleup_rank_layout) {
                        const auto src_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) / kNumTopk;
                        return scaleup_buffer.get_token_buffer(src_slot_idx);
                    } else {
                        const auto master_topk_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) % kNumTopk;
                        return scaleup_buffer
                            .get_rank_buffer(master_topk_idx)
                            .get_token_buffer(src_scaleout_rank_idx * num_max_tokens_per_rank + src_token_idx);
                    }
                }();
                token_buffer.set_base_ptr(transport.get_p2p_ptr(
                    token_buffer.get_base_ptr(), topology::scaleup_peer<kNumMaxScaleupRanks>(topo, dst_scaleup_rank_idx)));

                // Read source indices for expand mode
                int stored_topk_slot_idx = -1;
                if constexpr (kUseExpandedLayout) {
                    if (lane_idx < kNumTopk)
                        stored_topk_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + (2 + lane_idx));
                    __syncwarp();
                }

                // 3 cases:
                //  - no-expand, expand + no-reduce
                //  - expand + reduce
                //  - expand + send all
                auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
                auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
                if (no_local_reduce) {
                    int token_idx_in_tensor = token_idx;
                    if constexpr (kUseExpandedLayout)
                        token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

                    // Directly load
                    if (ptx::elect_one_sync()) {
                        const auto load_ptr =
                            math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                        ptx::tma_store_wait();
                        ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                    }
                    __syncwarp();
                } else if constexpr (kAllowMultipleReduction) {
                    // Do local reduction
                    reduce_topk_into_smem(stored_topk_slot_idx, reduce_valid_mask);
                } else {
                    // No local reduction, send all data (expanded send)
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        int topk_slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                        if (topk_slot_idx < 0)
                            continue;

                        if (ptx::elect_one_sync()) {
                            // Load
                            const auto load_ptr = math::advance_ptr(x, static_cast<int64_t>(topk_slot_idx) * kNumHiddenBytes);
                            ptx::tma_store_wait();
                            ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                            // Store
                            const auto dst_token_buffer = scaleup_buffer
                                .get_rank_buffer(k)
                                .get_token_buffer(src_scaleout_rank_idx * num_max_tokens_per_rank + src_token_idx);
                            ptx::tma_store_1d(
                                transport.get_p2p_ptr(dst_token_buffer.get_base_ptr(),
                                    topology::scaleup_peer<kNumMaxScaleupRanks>(topo, dst_scaleup_rank_idx)),
                                tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
                            ptx::tma_store_commit();
                        }
                        __syncwarp();
                    }
                }
                __syncwarp();

                // Issue TMA stores into remote scale-up buffer
                // NOTES: `kDoExpandedSend` mode has already issued
                if (not kDoExpandedSend and ptx::elect_one_sync()) {
                    // Wait TMA arrival (only for non-reduced cases)
                    if (no_local_reduce) {
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                    }

                    // Issue stores
                    ptx::tma_store_1d(
                        token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(),
                        token_layout.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    stored_num_tokens_sent[j] += (j * 32 + lane_idx) == dst_scaleup_rank_idx;
                __syncwarp();
            }

            // Update the tails together
            // NOTES: TMA wait is inside
            update_tails();

            // Move linked list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                stored_ll_idx[i] += (stored_token_idx[i] >= 0);
        }

        // Update for the unissued ones
        update_tails(true);
        EP_PROFILE_STAMP(ctx.local_base, CombineScaleupSubmitted);
    } else {
        // Adjust registers
        if constexpr (kAdjustRegisters)
            ptx::warpgroup_reg_alloc<kNumRegistersForForwardWarps>();

        // Shift into the right buffer
        scaleout_send_buffer = scaleout_send_buffer.get_channel_buffer(channel_idx, num_scaleout_ranks * num_max_tokens_per_channel);

        // Shape of `token_metadata_at_forward`: `[num_channels, num_scaleout_ranks * num_max_tokens_per_channel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        const int* token_metadata_at_forward = buffer.token_metadata_at_forward +
            channel_idx * (num_tokens_in_linked_list * kNumForwardMetadataDims);
        const auto incremental_combine_domains = static_cast<uint32_t>(__ldg(token_metadata_at_forward +
            (num_tokens_in_linked_list - 1) * kNumForwardMetadataDims + 1));

        // Each destination selects its own protocol using its original batch size, including empty sends.
        auto* channel_ready_atomic_buff = ready_atomic_buff +
            channel_idx * topology::kNumMaxScaleoutRanksCap + scaleout_rank_idx;
        // Lane d tracks the exclusive original-token watermark published to destination domain d.
        int stored_last_published_token_end = 0;

        // Return each reduced token to its source domain; publish small-batch progress at forward chunk ends.
        // Overlap TMA stores and reduction
        int last_src_scaleout_rank_idx = -1, last_src_token_idx = -1;
        bool last_is_token_last_in_chunk = false, last_publish_progress = false;
        void* last_recv_token_buffer_ptr = nullptr;
        void* last_send_token_buffer_ptr = nullptr;
        const auto flush_last_tma_and_issue_rdma = [&]() {
            int64_t signal_delta = 0;
            if (last_src_scaleout_rank_idx >= 0 and last_src_scaleout_rank_idx != scaleout_rank_idx and last_publish_progress) {
                signal_delta = last_src_token_idx + 1 - ptx::exchange(stored_last_published_token_end, last_src_scaleout_rank_idx);
                if (lane_idx == last_src_scaleout_rank_idx)
                    stored_last_published_token_end = last_src_token_idx + 1;
            }
            if (last_src_scaleout_rank_idx >= 0 and ptx::elect_one_sync()) {
                ptx::tma_store_wait();

                // Issue only if not local rank
                if (last_src_scaleout_rank_idx != scaleout_rank_idx) {
                    if (last_publish_progress) {
                        transport.rdma_put_and_signal(
                            last_recv_token_buffer_ptr,
                            last_send_token_buffer_ptr,
                            token_layout.get_num_bytes<false>(),
                            channel_ready_atomic_buff,
                            topology::scaleout_peer<kNumMaxScaleupRanks>(topo, last_src_scaleout_rank_idx),
                            static_cast<uint64_t>(signal_delta));
                    } else {
                        transport.rdma_put(
                            last_recv_token_buffer_ptr,
                            last_send_token_buffer_ptr,
                            token_layout.get_num_bytes<false>(),
                            topology::scaleout_peer<kNumMaxScaleupRanks>(topo, last_src_scaleout_rank_idx),
                            last_is_token_last_in_chunk);
                    }
                }
            }
            __syncwarp();
        };

        // Replay the dispatch
        int stored_num_tokens_recv[kNumScaleupRanksPerLane] = {}, stored_cached_scaleup_tail[kNumScaleupRanksPerLane] = {};
        for (int i = 0; ; ++ i) {
            const auto src_token_global_idx = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims);
            if (src_token_global_idx < 0)
                break;
            const auto is_token_last_in_chunk = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 1);
            const auto src_rank_idx = src_token_global_idx / num_max_tokens_per_rank;
            const auto src_scaleout_rank_idx = src_rank_idx / num_scaleup_ranks;
            const auto src_token_idx = src_token_global_idx % num_max_tokens_per_rank;
            const bool publish_progress = is_token_last_in_chunk and
                ((incremental_combine_domains >> src_scaleout_rank_idx) & 1u);
            auto stored_src_scaleup_rank_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + lane_idx) : -1;
            auto stored_src_slot_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + kNumTopk + lane_idx) : -1;

            // Scaleup rank mask
            bool stored_is_scaleup_rank_needed[kNumScaleupRanksPerLane];
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                const auto group_mask = ptx::gather_position_group(stored_src_scaleup_rank_idx, j);
                stored_is_scaleup_rank_needed[j] = (group_mask >> lane_idx) & 1;
            }

            // Wait all tails to arrive
            comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
                bool arrived = true;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    arrived &= not stored_is_scaleup_rank_needed[j] or stored_num_tokens_recv[j] < stored_cached_scaleup_tail[j];
                if (ptx::all(arrived))
                    return true;

                // Reload cached
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto k = j * 32 + lane_idx;
                    stored_cached_scaleup_tail[j] = topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, k) ?
                        ptx::ld_acquire_sys(workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k)) : -1;
                }

                // Timeout
                if (is_last_check) {
                    #pragma unroll
                    for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                        printf("NIXL EP adaptive combine (scale-up wait) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "channel: %d, lane: %d, recv: %d, tail: %d (wait=%d)\n",
                               scaleout_rank_idx, num_scaleout_ranks, scaleup_rank_idx, num_scaleup_ranks,
                               channel_idx, j * 32 + lane_idx,
                               stored_num_tokens_recv[j],
                               stored_cached_scaleup_tail[j],
                               stored_is_scaleup_rank_needed[j]);
                    }
                }
                return false;
            });

            // Increase received count
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_num_tokens_recv[j] += static_cast<int>(stored_is_scaleup_rank_needed[j]);

            if constexpr (not kAllowMultipleReduction) {
                // Cases where multiple reduction is disabled. We need to forward all data from scaleup peers to scaleout peers
                // TODO: Let scale-up warps directly put data into `send_buffer`?
                const auto src_slot_idx = src_scaleout_rank_idx * num_max_tokens_per_rank + src_token_idx;
                auto topk_valid_mask = kUseExpandedLayout ?
                    ptx::gather(stored_src_scaleup_rank_idx >= 0) :
                    ptx::gather(ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);  // Deduplicate w.r.t. scaleup rank index if expanded mode is disabled
                int64_t signal_delta = 0;
                if (src_scaleout_rank_idx != scaleout_rank_idx and publish_progress) {
                    signal_delta = src_token_idx + 1 - ptx::exchange(stored_last_published_token_end, src_scaleout_rank_idx);
                    if (lane_idx == src_scaleout_rank_idx)
                        stored_last_published_token_end = src_token_idx + 1;
                }
                if (ptx::elect_one_sync()) {
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        if ((topk_valid_mask & (1u << k)) == 0u)
                            continue;

                        // Issue TMA load, and wait
                        ptx::tma_load_1d(
                            tma_buffer.get_base_ptr(), scaleup_buffer.get_rank_buffer(k).get_token_buffer(src_slot_idx).get_base_ptr(),
                            mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                        // The send buffer for RDMA, else our receive buffer
                        const auto recv_buffer_ptr = scaleout_recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx).get_base_ptr();
                        const auto send_buffer_ptr = src_scaleout_rank_idx == scaleout_rank_idx ?
                            recv_buffer_ptr : scaleout_send_buffer.get_rank_buffer(k).get_token_buffer(i).get_base_ptr();
                        ptx::tma_store_1d(send_buffer_ptr, tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
                        ptx::tma_store_commit();
                        ptx::tma_store_wait();

                        // Issue the RDMA put
                        topk_valid_mask ^= 1u << k;
                        if (src_scaleout_rank_idx != scaleout_rank_idx) {
                            if (topk_valid_mask == 0 and publish_progress) {
                                transport.rdma_put_and_signal(
                                    recv_buffer_ptr,
                                    send_buffer_ptr,
                                    token_layout.get_num_bytes<false>(),
                                    channel_ready_atomic_buff,
                                    topology::scaleout_peer<kNumMaxScaleupRanks>(topo, src_scaleout_rank_idx),
                                    static_cast<uint64_t>(signal_delta));
                            } else {
                                transport.rdma_put(
                                    recv_buffer_ptr,
                                    send_buffer_ptr,
                                    token_layout.get_num_bytes<false>(),
                                    topology::scaleout_peer<kNumMaxScaleupRanks>(topo, src_scaleout_rank_idx),
                                    topk_valid_mask == 0 and is_token_last_in_chunk);
                            }
                        }
                    }
                }
                __syncwarp();
            } else {
                // NOTES: we must do deduplicate and only add once from one rank
                auto reduce_valid_mask = ptx::gather(
                    ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);

                // Calculate the source buffer index
                int stored_src_buffer_idx = 0;
                if (use_scaleup_rank_layout) {
                    stored_src_buffer_idx =
                        stored_src_scaleup_rank_idx * scaleup_buffer.num_max_tokens_per_rank + stored_src_slot_idx;
                } else {
                    const auto src_slot_idx = src_scaleout_rank_idx * num_max_tokens_per_rank + src_token_idx;
                    stored_src_buffer_idx = stored_src_slot_idx == -1 ? -1 :
                        lane_idx * scaleup_buffer.num_max_tokens_per_rank + src_slot_idx;
                }

                // Preprocess top-k indices
                int topk_slot_idx[kNumTopk];
                compute_topk_slots(
                    topk_slot_idx, reduce_valid_mask,
                    [=](int idx) {
                        return ptx::exchange(stored_src_buffer_idx, idx);
                    }
                );

                // Do reduce
                constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, kAdjustRegisters ? 8 : 4>();
                combine_reduce<kHiddenVec, kUnrollFactor, 1>(
                    lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                    /* Get source base */ [=](int slot_idx) {
                        return static_cast<combine_vec_t*>(scaleup_buffer.get_token_buffer(slot_idx, true).get_base_ptr());
                    },
                    /* Wait buffer release */ [=]() {
                        flush_last_tma_and_issue_rdma();
                    }
                );
                ptx::tma_store_fence();
                __syncwarp(); // Necessary to let the leader lane see the writes

                // Assign send and receive buffers
                // NOTES: as we only have 1 destination, we will use "send" as "recv" for local transfer
                int scaleout_recv_buffer_rank_idx;
                if (use_scaleout_rank_layout) {
                    scaleout_recv_buffer_rank_idx = scaleout_rank_idx;
                } else {
                    const int src_topk_idx = ptx::get_master_lane_idx(ptx::gather(stored_src_scaleup_rank_idx >= 0));
                    scaleout_recv_buffer_rank_idx = src_topk_idx;
                }
                const auto recv_token_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_recv_buffer_rank_idx).get_token_buffer(src_token_idx);
                const auto send_token_buffer = src_scaleout_rank_idx == scaleout_rank_idx ?
                    recv_token_buffer :
                    scaleout_send_buffer.get_token_buffer(i);

                if (ptx::elect_one_sync()) {
                    ptx::tma_store_1d(send_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                __syncwarp();

                // Defer the put until its TMA store completes; publish completion at the recorded chunk end
                last_src_scaleout_rank_idx = src_scaleout_rank_idx;
                last_src_token_idx = src_token_idx;
                last_is_token_last_in_chunk = is_token_last_in_chunk;
                last_publish_progress = publish_progress;
                last_recv_token_buffer_ptr = recv_token_buffer.get_base_ptr();
                last_send_token_buffer_ptr = send_token_buffer.get_base_ptr();
            }
        }

        // Issue the last RDMA
        if constexpr (kAllowMultipleReduction)
            flush_last_tma_and_issue_rdma();

        // Clean scaleup tails
        #pragma unroll
        for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
            const auto k = j * 32 + lane_idx;
            if (topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, k))
                *workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k) = 0;
        }
        __syncwarp();

        // Other destinations use a final channel marker, including empty sends. Local stores must also finish.
        if (ptx::elect_one_sync())
            ptx::tma_store_wait();
        __syncwarp();
        const auto kExpectedSignal = math::pack2<int, int64_t>(1, 0);
        if (topo.is_scaleout_active(lane_idx) and ((incremental_combine_domains >> lane_idx) & 1u) == 0) {
            transport.red_add_rel(channel_ready_atomic_buff, kExpectedSignal,
                                  topology::scaleout_peer<kNumMaxScaleupRanks>(topo, lane_idx));
        }
        __syncwarp();

        EP_PROFILE_STAMP(ctx.local_base, CombineForwardSubmitted);

        // Small destinations defer remote waits to their epilogue; other destinations wait for every producer.
        // The next entry barrier orders reuse of completion words and the shared SEND arena.
        if (not use_incremental_combine and topo.is_scaleout_active(lane_idx)) {
            const auto wait_ptr = ready_atomic_buff + channel_idx * topology::kNumMaxScaleoutRanksCap + lane_idx;
            comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
                const auto signal = ptx::ld_acquire_sys<int64_t>(wait_ptr);
                if (signal == kExpectedSignal)
                    return true;
                if (is_last_check) {
                    printf("NIXL EP adaptive combine (scale-out wait all) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                           "channel: %d, lane: %d, signal: %lld, expected: %lld\n",
                           scaleout_rank_idx, num_scaleout_ranks, scaleup_rank_idx, num_scaleup_ranks,
                           channel_idx, lane_idx, static_cast<long long>(signal), static_cast<long long>(kExpectedSignal));
                }
                return false;
            });
        }
        __syncwarp();
    }

    // No barrier at epilogue
    EP_PROFILE_STAMP(ctx.local_base, CombineMainEnd);
}

}  // namespace nixl::runtime::ep::elastic::adaptive
