// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <utility>

#include <nixl_ep_v2/common/comm.cuh>
#include <nixl_ep_v2/common/compiled.cuh>
#include <nixl_ep_v2/common/exception.cuh>
#include <nixl_ep_v2/common/layout.cuh>
#include <nixl_ep_v2/common/math.cuh>
#include <nixl_ep_v2/common/nixl_transport.cuh>
#include <nixl_ep_v2/common/ptx.cuh>
#include <nixl_ep_v2/common/topology.cuh>


namespace nixl::runtime::ep::elastic::adaptive {

// Dispatch on a fixed grid; `EPTopology` supplies the rank decomposition.
// Elastic on the NIXL transport: the active ranks are the mask product of `topology.cuh`; masked peers are not counted, written, signalled or waited for
template <bool kDoCPUSync, bool kZeroCopy,
          int kNumLaunchSMs,
          int kNumNotifyWarps, int kNumChannelsPerSM,
          int kNumMaxScaleoutRanks, int kNumMaxScaleupRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumExpertsPerRank, int kNumTopk, int kExpertAlignment,
          int64_t kNumTimeoutCycles, bool kEnableBlockLocalCounts = false,
          int kDirection = kFused,
          int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumMaxScaleupRanks, 32),
          int kNumScaleoutWarps = kNumChannelsPerSM,
          int kNumForwardWarps = kNumChannelsPerSM,
          int kScaleoutUpdateInterval = 3,
          int kNumMaxRanks = kNumMaxScaleoutRanks * kNumMaxScaleupRanks,
          int kNumNotifyThreads = kNumNotifyWarps * 32,
          int kNumScaleoutSendThreads = kNumScaleoutWarps * 32,
          int kNumForwardThreads = kNumForwardWarps * 32,
          int kNumThreads = kNumNotifyThreads + kNumScaleoutSendThreads + kNumForwardThreads>
__global__ void __launch_bounds__(kNumThreads, 1)
adaptive_dispatch_impl(
    void* x, sf_pack_t* sf, topk_idx_t* topk_idx, float* topk_weights,
    topk_idx_t* copied_topk_idx,
    int* cumulative_local_expert_recv_stats,
    int* psum_num_recv_tokens_per_scaleup_rank,
    int* psum_num_recv_tokens_per_expert,
    int* num_unaligned_recv_tokens_per_expert,
    int* token_metadata_at_forward,
    const int num_tokens,
    const int sf_token_stride, const int sf_hidden_stride,
    void* buffer, void* send_buffer,
    void* mapped_host_workspace,
    const topology::EPTopology* topology_ptr,
    const int num_max_tokens_per_rank,
    const layout::ZeroCopyDispatch zero_copy) {
    nixl::require_gpu_rdma<(kNumMaxScaleoutRanks > 1)>();
    EP_STATIC_ASSERT(kNumNotifyWarps % 4 == 0, "Invalid warpgroup size");
    EP_STATIC_ASSERT(kNumMaxScaleoutRanks <= topology::kNumMaxScaleoutRanksCap, "Too many scale-out ranks");
    EP_STATIC_ASSERT(kNumMaxScaleupRanks <= topology::kNumMaxScaleupRanksCap, "Too many scale-up ranks");
    EP_STATIC_ASSERT(kNumMaxScaleoutRanks <= kNumNotifyThreads, "kNumMaxScaleoutRanks must be less than kNumNotifyThreads");
    EP_STATIC_ASSERT(kNumScaleoutWarps == kNumChannelsPerSM and kNumForwardWarps == kNumChannelsPerSM, "The channel indices assume one scale-out and one forward warp per channel");
    EP_STATIC_ASSERT(kNumLaunchSMs % 2 == 0, "The adaptive grid is launched in clusters of two");
    EP_STATIC_ASSERT(kNumMaxScaleupRanks <= kNumThreads, "Insufficient threads to clean the sender counters");
    EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes for top-k selections");

    // Topology: uniform per block, read once
    const bool isAfd = kDirection != kFused;
    auto topo = topology::load<isAfd>(topology_ptr);
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);

    topo.check_launch();

    // Direct mode: one active NVLink domain, including a nonzero domain index.
    // Data warps write to each peer's position without scale-out staging or forwarding.
    const bool is_direct = kNumMaxScaleoutRanks == 1 or topo.mode == topology::kModeDirect;

    if (isAfd and is_direct)
        topo.scaleup_mask = topo.afd_peer_mask();

    // The transport context comes from the topology descriptor (`EPTopology`), not from the launch
    const auto ctx = nixl::load_context(topo.transport);
    EP_PROFILE_STAMP(ctx.local_base, DispatchEntry);

    // Runtime topology-derived values
    const int num_scaleout_ranks = topo.num_scaleout_ranks, num_scaleup_ranks = topo.num_scaleup_ranks;
    const int scaleout_rank_idx = topo.scaleout_rank_idx, scaleup_rank_idx = topo.scaleup_rank_idx;
    const int num_ranks = num_scaleout_ranks * num_scaleup_ranks;
    const int num_active_scaleup_ranks = topo.num_active_scaleup_ranks();
    const int num_experts_per_rank = kNumExpertsPerRank;
    // AFD counts public FFN slots. Token metadata still uses physical extent coordinates.
    const int num_experts = (isAfd ? topo.num_ffn_ranks() : num_ranks) * kNumExpertsPerRank;
    const int num_experts_per_scaleout = num_scaleup_ranks * kNumExpertsPerRank;
    constexpr int num_channels = kNumChannelsPerSM * kNumLaunchSMs;
    const int num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels);

    // Utils
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto rank_idx = scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx;

    // A rank's position inside its domain (from its rank index)
    const auto position_of = [=](int rank) { return rank % num_scaleup_ranks; };

    // Workspaces
    const auto workspace_layout = layout::WorkspaceLayout(ctx.local_base);
    const auto host_workspace_layout = layout::WorkspaceLayout(mapped_host_workspace);

    const auto scaleout_peer_id = [&](const int d) { return topology::scaleout_peer<kNumMaxScaleupRanks>(topo, d); };
    // A single count row per rail peer contains expert, rank and per-channel record counts.
    const auto scaleout_count_ptr = [&](const int d, const int word) {
        return d == scaleout_rank_idx ? workspace_layout.get_scaleout_count_ptr<false>(d, word)
                                      : workspace_layout.get_scaleout_count_ptr<true>(d, word);
    };

    // The kernel uses a fixed space of dynamic shared memory (no static shared memory)
    // The notify region is sized for the compile-time maxima
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    constexpr int kMaxExpertCounts = layout::WorkspaceLayout::expert_capacity(kNumMaxRanks, kNumExpertsPerRank);
    constexpr int kNumSmemBytesForNotify = layout::get_num_notify_smem_bytes(kNumMaxRanks, kMaxExpertCounts,
        kNumNotifyThreads, kNumMaxScaleoutRanks > 1 ? num_channels * kNumMaxScaleoutRanks : 0);
    EP_STATIC_ASSERT(kNumSmemBytesForNotify % ptx::kNumTMAAlignBytes == 0, "Invalid TMA alignment");

    // Named barrier indices
    constexpr int kNotifyBarrierIndex = 1;
    constexpr int kEndBarrierIndex = 2;
    constexpr int kCountBarrierIndex = 3;

    // Notify uses QP 0. Hybrid senders and forwarders sharing a QP identify their own completions by logical channel.
    const int channel_in_sm_idx = (warp_idx - kNumNotifyWarps) % kNumChannelsPerSM;
    const int channel_idx = channel_in_sm_idx * kNumLaunchSMs + sm_idx;
    const int transport_channel = is_direct or warp_idx < kNumNotifyWarps ? 0 :
        comm::get_nixl_channel_idx(sm_idx, channel_in_sm_idx, kNumLaunchSMs, ctx.num_channels);
    const auto transport = nixl::NIXLTransport(ctx, transport_channel);
    if (not is_direct)
        comm::advance_signal_cursors<kNumNotifyWarps, kNumScaleoutWarps, kNumMaxScaleupRanks>(
            transport, topo, sm_idx, warp_idx, lane_idx, kNumLaunchSMs);

    // Direct writers acquire each destination's READY below; hybrid retains its team entry barrier.
    const bool small_capacity = num_max_tokens_per_rank <= kNumMaxSeparateCombineTokens;
    const bool small_batch = num_tokens <= kNumMaxSeparateCombineTokens;
    if (is_direct) {
        if constexpr (kDirection != kSend) {
            // With a small declared capacity every rank's batch is small and none can take zero copy.
            const int flags = (kZeroCopy ? comm::kZeroCopyEligible : 0) | (small_batch ? comm::kSmallCombineEligible : 0);
            comm::peer_ready_publish_rt<kNumThreads, kNumMaxScaleupRanks>(
                transport, workspace_layout, topo, sm_idx, thread_idx, [&](int peer) {
                    if (not isAfd and not small_capacity)
                        transport.put_value<int>(workspace_layout.get_dispatch_flags_ptr(ctx.world_rank), flags, peer);
                    return true;
                });
        }
    } else
        comm::gpu_barrier_rt<kNumThreads, kNumTimeoutCycles, comm::kHybridDispatchTag0, kNumMaxScaleupRanks, false, false, true>(
            ctx, workspace_layout, topo, sm_idx, thread_idx, kNumMaxScaleoutRanks > 1);
    EP_PROFILE_STAMP(ctx.local_base, DispatchEntryBarrier);

    // Every peer must select the same protocol, including mixed local batch sizes.
    bool use_zero_copy = false;
    if constexpr (kZeroCopy) {
        if (is_direct) {
            bool eligible = true;
            if (warp_idx == 0) {
                for (int pos = lane_idx; pos < num_scaleup_ranks; pos += 32) {
                    if (pos == scaleup_rank_idx or not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, pos))
                        continue;
                    const int peer = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, pos);
                    comm::peer_signal_wait_rt<kNumTimeoutCycles, comm::kDirectDispatchTag>(
                        workspace_layout, topo, pos, peer, *workspace_layout.get_peer_barrier_expected_ptr(peer) + 1, false);
                    const int flags = ptx::ld_volatile<int>(workspace_layout.get_dispatch_flags_ptr(peer));
                    eligible &= (flags & comm::kZeroCopyEligible) != 0;
                }
            }
            use_zero_copy = __syncthreads_and(eligible);
        }
    }
    if (sm_idx == 0 and thread_idx == 0 and zero_copy.enabled != nullptr)
        *zero_copy.enabled = use_zero_copy;

    // The golden layout during the whole process for both scale-out and forward warps
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumScaleoutWarps + kNumForwardWarps, 1,
            math::advance_ptr<int>(smem, kNumSmemBytesForNotify)).get_rank_buffer(warp_idx - kNumNotifyWarps).get_token_buffer(0);

    // All the buffers
    // RDMA sources use the shared SEND arena, separate from RECEIVE; `comm::gpu_barrier_rt` protects reuse.
    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, num_scaleup_ranks, (is_direct ? 1 : num_scaleout_ranks) * num_max_tokens_per_rank, buffer);
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, 1, num_max_tokens_per_rank, send_buffer);
    auto scaleout_recv_buffer = layout::dispatch_relay_layout(
        token_layout, num_scaleout_ranks, num_channels, num_max_tokens_per_rank,
        isAfd and not is_direct ? buffer : scaleup_buffer.get_buffer_end_ptr());

    // Init TMA for scale-out and forward warps
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (warp_idx >= kNumNotifyWarps and ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // Preload next token
    const auto preload_next_token = [&](int token_idx) {
        if (token_idx >= num_tokens)
            return;

        // Issue TMA load
        const auto token_i64_idx = static_cast<int64_t>(token_idx);
        if (ptx::elect_one_sync()) {
            ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), math::advance_ptr(x, token_i64_idx * kNumHiddenBytes),
                             mbarrier_ptr, kNumHiddenBytes);
        }
        __syncwarp();

        // Issue SF `cp.async`
        if constexpr (kNumSFPacks > 0) {
            EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");
            const auto gmem_src_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
            const auto smem_dst_ptr = tma_buffer.get_sf_ptr();

            constexpr auto kNumFullIters = kNumSFPacks / 32;
            #pragma unroll
            for (int k = 0; k < kNumFullIters; ++ k) {
                ptx::cp_async_ca(gmem_src_ptr + (k * 32 + lane_idx) * sf_hidden_stride,
                                 smem_dst_ptr + k * 32 + lane_idx);
            }
            if (kNumFullIters * 32 + lane_idx < kNumSFPacks) {
                ptx::cp_async_ca(gmem_src_ptr + (kNumFullIters * 32 + lane_idx) * sf_hidden_stride,
                                 smem_dst_ptr + kNumFullIters * 32 + lane_idx);
            }
            ptx::cp_async_mbarrier_arrive(mbarrier_ptr);
            __syncwarp();
        }
    };

    comm::AcquiredReadyMask<kNumMaxScaleupRanks> acquired_ready;
    const auto acquire_ready = [&](int pos) {
        comm::peer_ready_acquire_rt<kNumTimeoutCycles, comm::kDirectDispatchTag, kNumMaxScaleupRanks>(
            acquired_ready, workspace_layout, topo, pos);
    };

    // Every launched thread joins exactly once. Without zero copy, SM 0's notify warps join after outgoing counts, then receive counts
    // and form prefix sums while the last block's final data warp handles ARRIVED. The epilogue's dependency wait
    // still waits for full kernel completion, including that deferred notify tail.
    constexpr int kArrivedExchangeWarpIndex = kNumThreads / 32 - 1;
    EP_STATIC_ASSERT(kArrivedExchangeWarpIndex >= kNumNotifyWarps, "ARRIVED requires a data warp");
    bool end_sequence_done = false;
    const auto end_sequence = [&]() {
        const bool is_last = comm::direct_grid_arrive<kNumThreads, kEndBarrierIndex>(
            workspace_layout.get_direct_grid_counter_ptr(), kNumLaunchSMs);
        if (is_last and warp_idx == kArrivedExchangeWarpIndex) {
            // Every data warp has finished claiming; reset before publishing ARRIVED.
            if (lane_idx == 0)
                *workspace_layout.get_take_counter_ptr(0) = 0u;
            for (int pos = lane_idx; pos < num_scaleup_ranks; pos += 32) {
                workspace_layout.get_scaleup_atomic_sender_counter()[pos] = 0;
                if constexpr (kZeroCopy)
                    *workspace_layout.get_zero_copy_base_ptr(pos) = 0;
            }
            bool all_small = small_batch;
            const auto read_peer_flags = [&](int peer) {
                // Read this dispatch's vote before ARRIVED lets the peer publish its next one.
                if (not small_capacity) {
                    const int flags = ptx::ld_volatile<int>(workspace_layout.get_dispatch_flags_ptr(peer));
                    all_small &= (flags & comm::kSmallCombineEligible) != 0;
                }
            };
            comm::peer_arrived_exchange_rt<kNumTimeoutCycles, comm::kDirectDispatchTag, kNumMaxScaleupRanks, kDirection>(
                transport, workspace_layout, topo, lane_idx, false, read_peer_flags);
            if (not isAfd and not small_capacity) {
                const bool use_separate = ptx::all(all_small);
                if (lane_idx == 0)
                    *token_metadata_at_forward = use_separate ? layout::CombineRecvBuffers::kAllSmall : 0;
            }
            cudaTriggerProgrammaticLaunchCompletion();
        }
        end_sequence_done = true;
    };

    const auto count_tokens = [&](int num_count_warps) {
        if constexpr (kDirection == kRecv)
            return;  // FFNs still publish zero counts and relay incoming tokens.
        auto rank_count = reinterpret_cast<int*>(smem);
        auto expert_count = rank_count + num_ranks;
        for (int i = sm_idx * num_count_warps + warp_idx; i < num_tokens; i += num_count_warps * kNumLaunchSMs) {
            const int expert = lane_idx < kNumTopk ? static_cast<int>(__ldg(topk_idx + i * kNumTopk + lane_idx)) : -1;
            const int count_idx = isAfd ? (expert < num_experts ? expert : -1) :
                topology::world_expert_to_extent<kNumMaxScaleupRanks, kNumExpertsPerRank>(topo, expert);
            if (count_idx >= 0)
                atomicAdd_block(expert_count + count_idx, 1);
            const int owner = count_idx >= 0 ? count_idx / num_experts_per_rank : -1;
            const int dst_rank_idx = isAfd ? topology::ffn_extent_rank(topo, owner) : owner;
            if (ptx::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0)
                atomicAdd_block(rank_count + dst_rank_idx, 1);
            if (not is_direct) {
                const auto domain_mask = ptx::reduce_or(dst_rank_idx >= 0 ? (1u << (dst_rank_idx / num_scaleup_ranks)) : 0u);
                if ((domain_mask >> lane_idx) & 1)
                    atomicAdd_block(expert_count + num_experts + (i % num_channels) * num_scaleout_ranks + lane_idx, 1);
            }
        }
    };

    // Different warp roles
    if (warp_idx < kNumNotifyWarps) {
        // Assign shared memory
        constexpr int kNumRankExpertElems = layout::get_num_notify_smem_bytes(
            kNumMaxRanks, kMaxExpertCounts, kNumNotifyThreads, 0) / sizeof(int);
        const int num_reduction_entries = num_ranks + num_experts + (is_direct ? 0 : num_channels * num_scaleout_ranks);
        const auto rank_expert_count = math::advance_ptr<int>(smem, 0);
        int *rank_count = rank_expert_count, *expert_count = rank_expert_count + num_ranks;

        // Only the direct specialization can keep all counts in block 0's shared memory.
        const bool counts_are_local = kEnableBlockLocalCounts and is_direct;
        if constexpr (kDirection != kRecv) {
            if constexpr (kDirection == kSend) {
                for (int i = thread_idx; i < num_reduction_entries; i += kNumNotifyThreads)
                    rank_expert_count[i] = 0;
            } else {
                #pragma unroll
                for (int i = 0; i < kNumRankExpertElems / kNumNotifyThreads; ++ i)
                    rank_expert_count[i * kNumNotifyThreads + thread_idx] = 0;
                if (not is_direct)
                    for (int i = kNumRankExpertElems + thread_idx; i < num_reduction_entries; i += kNumNotifyThreads)
                        rank_expert_count[i] = 0;
            }
            // Zero-copy sends need the counts first, so data warps help; fallback keeps count/send overlap.
            if (use_zero_copy)
                ptx::cta_barrier<kNumThreads>(kCountBarrierIndex);
            else
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
            count_tokens(use_zero_copy ? kNumThreads / 32 : kNumNotifyWarps);
            if (use_zero_copy)
                ptx::cta_barrier<kNumThreads>(kCountBarrierIndex);
            else
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            EP_PROFILE_STAMP(ctx.local_base, DispatchCountLocal);

            if (not counts_are_local) {
                for (int i = thread_idx; i < num_reduction_entries; i += kNumNotifyThreads) {
                    const int64_t counter = (1ll << 32ll) | rank_expert_count[i];
                    ptx::red_add(workspace_layout.get_notify_reduction_workspace_ptr() + i, counter);
                }
            }
        }

        if (isAfd and not is_direct and sm_idx == 0) {
            // Physical rows include Attention positions and holes. FFNs originate no tokens, so
            // their entire row is ready. Senders must leave channel words pending for forwarders.
            const int words = num_experts_per_scaleout + (kDirection == kRecv ? num_scaleup_ranks + num_channels : 0);
            for (int d = 0; d < num_scaleout_ranks; ++ d) {
                if (not topo.is_scaleout_active(d))
                    continue;
                for (int i = thread_idx; i < words; i += kNumNotifyThreads)
                    ptx::st_relaxed_sys(scaleout_count_ptr(d, i), math::encode_decode_positive(0));
            }
            // Complete initialization before scattering FFN counts or exchanging the zero rows.
            ptx::cta_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
        }

        // Do the remaining work by SM 0
        if (sm_idx == 0 and kDirection != kRecv) {
            for (int i = thread_idx; i < num_reduction_entries; i += kNumNotifyThreads) {
                if (counts_are_local) {
                    rank_expert_count[i] = math::encode_decode_positive<int>(rank_expert_count[i]);
                    continue;
                }
                // Wait for every block to publish its partial counts.
                comm::timeout_while<kNumTimeoutCycles>([=](bool is_last_check) {
                    const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_notify_reduction_workspace_ptr() + i);
                    if ((status >> 32) == kNumLaunchSMs) {
                        // Encode and write into the send buffer (hybrid) or shared memory (direct)
                        const auto encoded = math::encode_decode_positive<int>(status & 0xffffffffll);
                        if (is_direct) {
                            rank_expert_count[i] = encoded;
                        } else {
                            if (i < num_ranks) {
                                *scaleout_count_ptr(i / num_scaleup_ranks, num_experts_per_scaleout + i % num_scaleup_ranks) = encoded;
                            } else if (i < num_ranks + num_experts) {
                                const int expert = isAfd ?
                                    topology::world_expert_to_extent<kNumMaxScaleupRanks, kNumExpertsPerRank, true>(topo, i - num_ranks) :
                                    i - num_ranks;
                                if (expert >= 0)
                                    *scaleout_count_ptr(expert / num_experts_per_scaleout, expert % num_experts_per_scaleout) = encoded;
                            } else {
                                const int slot = i - num_ranks - num_experts;
                                ptx::st_relaxed_sys(scaleout_count_ptr(slot % num_scaleout_ranks,
                                    num_experts_per_scaleout + num_scaleup_ranks + slot / num_scaleout_ranks), encoded);
                            }
                        }

                        // Clean for the next usage
                        workspace_layout.get_notify_reduction_workspace_ptr()[i] = 0;
                        return true;
                    }

                    if (is_last_check) {
                        printf("NIXL EP adaptive notify (GPU reduction) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "slot: %d, status: %d | %d, expected: %d\n",
                               scaleout_rank_idx, num_scaleout_ranks, scaleup_rank_idx, num_scaleup_ranks, i,
                               static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumLaunchSMs);
                    }
                    return false;
                });
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
        }

        if (sm_idx == 0) {
            EP_PROFILE_STAMP(ctx.local_base, DispatchCountReduction);
            if (is_direct and kDirection != kRecv) {
                // Direct mode uses a single-stage exchange over the flat NVLink team. Every
                // rank writes its (encoded) per-rank and per-expert counts into its own slots of every peer,
                // waits for all peers' slots, and reduces the expert counts locally. No release atomics.
                // Rank counts use physical positions. For expert counts AFD uses one row per
                // Attention sender, while regular EP uses the writer's full extent rank.
                // Zero copy allgathers rank counts; adjacent lanes write adjacent columns of a peer's row.
                if (use_zero_copy) {
                    for (int i = thread_idx; i < num_scaleup_ranks * num_scaleup_ranks; i += kNumNotifyThreads) {
                        const int peer_pos = i / num_scaleup_ranks, dst = i % num_scaleup_ranks;
                        if (not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, peer_pos) or
                            not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, dst))
                            continue;
                        acquire_ready(peer_pos);
                        transport.put_value<int64_t>(workspace_layout.get_zero_copy_count_ptr(scaleup_rank_idx, dst),
                            static_cast<int64_t>(rank_count[scaleout_rank_idx * num_scaleup_ranks + dst]),
                            topology::scaleup_peer<kNumMaxScaleupRanks>(topo, peer_pos));
                    }
                } else {
                    for (int i = thread_idx; i < num_scaleup_ranks; i += kNumNotifyThreads) {
                        if (not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, i))
                            continue;
                        acquire_ready(i);
                        transport.put_value<int64_t>(workspace_layout.get_scaleup_rank_count_ptr<false>() + scaleup_rank_idx,
                            static_cast<int64_t>(rank_count[scaleout_rank_idx * num_scaleup_ranks + i]),
                            topology::scaleup_peer<kNumMaxScaleupRanks>(topo, i));
                    }
                }
                __syncwarp();

                const auto acquire_expert_count_destination = [&](int i) -> std::pair<int64_t*, int> {
                    const int owner = i / num_experts_per_rank;
                    const int dst_rank = isAfd ? topology::ffn_extent_rank(topo, owner) : owner;
                    if (dst_rank < 0 or not topology::is_rank_active<kNumMaxScaleupRanks>(topo, dst_rank))
                        return {nullptr, -1};
                    const int dst_pos = position_of(dst_rank);
                    acquire_ready(dst_pos);
                    const int source = isAfd ? topo.afd_role_index() : rank_idx;
                    const int idx = num_experts_per_rank * source + i % num_experts_per_rank;
                    auto* dst = workspace_layout.get_scaleup_expert_count_ptr<false>() + idx;
                    return {dst, topology::scaleup_peer<kNumMaxScaleupRanks>(topo, dst_pos)};
                };
                // Even slots keep each 16-byte pair aligned and within one destination rank.
                if (num_tokens > 0 and not use_zero_copy and kNumExpertsPerRank % 2 == 0) {
                    for (int i = 2 * thread_idx; i < num_experts; i += 2 * kNumNotifyThreads) {
                        if (const auto [dst, peer] = acquire_expert_count_destination(i); dst != nullptr)
                            transport.put_value(reinterpret_cast<longlong2*>(dst), make_longlong2(expert_count[i], expert_count[i + 1]), peer);
                    }
                } else {
                    for (int i = thread_idx; i < num_experts; i += kNumNotifyThreads) {
                        if (const auto [dst, peer] = acquire_expert_count_destination(i); dst != nullptr)
                            transport.put_value(dst, static_cast<int64_t>(expert_count[i]), peer);
                    }
                }
            }
            if (is_direct) {
                // Zero-copy data waits for these bases, so notify must finish before joining the block's arrival.
                if (not use_zero_copy)
                    end_sequence();
                else {
                    // Finish reading outgoing counts before reusing shared memory for incoming counts.
                    ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
                    for (int dst = thread_idx; dst < num_scaleup_ranks; dst += kNumNotifyThreads) {
                        if (not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, dst))
                            continue;
                        int base = 0;
                        for (int src = 0; src < num_scaleup_ranks; ++ src) {
                            if (not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, src))
                                continue;
                            const auto count_ptr = workspace_layout.get_zero_copy_count_ptr(src, dst);
                            int count = 0;
                            comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
                                count = static_cast<int>(math::encode_decode_positive(ptx::ld_volatile<int64_t>(count_ptr)));
                                if (math::is_decoded_positive_ready(count))
                                    return true;
                                if (is_last_check)
                                    printf("NIXL EP zero-copy count timeout, rank: %d, source: %d, destination: %d\n", rank_idx, src, dst);
                                return false;
                            });
                            *count_ptr = 0;
                            if (src < scaleup_rank_idx)
                                base += count;
                            if (dst == scaleup_rank_idx)
                                rank_count[src] = count;
                        }
                        // Data warps acquire this word once; the last block clears it after all readers arrive.
                        ptx::st_release_sys(workspace_layout.get_zero_copy_base_ptr(dst), math::encode_decode_positive(int64_t{base}));
                    }
                }

                if constexpr (kDirection == kSend) {
                    // The send-only handle exposes zero received tokens for every rank and expert.
                    for (int i = thread_idx; i <= kNumMaxScaleupRanks; i += kNumNotifyThreads)
                        psum_num_recv_tokens_per_scaleup_rank[i] = 0;
                    for (int i = thread_idx; i <= num_experts_per_rank; i += kNumNotifyThreads)
                        psum_num_recv_tokens_per_expert[i] = 0;
                    for (int i = thread_idx; i < num_experts_per_rank; i += kNumNotifyThreads)
                        num_unaligned_recv_tokens_per_expert[i] = 0;
                    return;
                }
                // The direct FFN's peer mask contains just the Attention sources. All of their
                // compact rows are live, even when there are holes in the physical position mask.
                const int count_sources = isAfd ? num_active_scaleup_ranks : num_ranks;
                const auto start_clock = clock64();
                for (int i = thread_idx; i < num_scaleup_ranks + count_sources * num_experts_per_rank; i += kNumNotifyThreads) {
                    const bool is_rank_slot = i < num_scaleup_ranks;
                    const int expert_slot = i - num_scaleup_ranks;
                    if (use_zero_copy and is_rank_slot and topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, i))
                        continue;
                    const bool active = is_rank_slot ? topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, i)
                                                     : isAfd or topology::is_rank_active<kNumMaxScaleupRanks>(topo, expert_slot / num_experts_per_rank);
                    int* smem_dst = is_rank_slot ? rank_count + i : expert_count + expert_slot;
                    if (not active) {
                        *smem_dst = 0;
                        continue;
                    }
                    const auto slot_ptr = workspace_layout.get_scaleup_count_ptr<false>(i, num_scaleup_ranks);
                    comm::timeout_while<kNumTimeoutCycles>([=](bool is_last_check) {
                        // NOTES: the global memory type has 64 bits
                        const auto count = static_cast<int>(ptx::ld_volatile<int64_t>(slot_ptr));
                        const auto decoded = math::encode_decode_positive(count);
                        if (math::is_decoded_positive_ready(decoded)) {
                            *slot_ptr = 0;
                            *smem_dst = decoded;
                            return true;
                        }

                        if (is_last_check) {
                            printf("NIXL EP adaptive notify (direct) timeout, rank: %d, slot: %d, wait %s: %d, count: %d\n",
                                   rank_idx, i, i < num_scaleup_ranks ? "position" : "rank",
                                   i < num_scaleup_ranks ? i : (i - num_scaleup_ranks) / num_experts_per_rank, decoded);
                        }
                        return false;
                    }, start_clock);
                }
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

                // Reduce expert count and add stats
                for (int i = thread_idx; i < num_experts_per_rank; i += kNumNotifyThreads) {
                    int sum = 0;
                    for (int j = 0; j < count_sources; ++ j)
                        sum += expert_count[j * num_experts_per_rank + i];

                    // Write unaligned count before aligning
                    num_unaligned_recv_tokens_per_expert[i] = sum;

                    expert_count[i] = math::align(sum, kExpertAlignment);

                    // Update statistics counters
                    if (cumulative_local_expert_recv_stats != nullptr)
                        atomicAdd(cumulative_local_expert_recv_stats + i, sum);
                }
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

                // Write host workspace: the `num_scaleup_ranks` position-space rank counts, then the local expert counts
                // (what the host reads back under `topo.num_scaleup_ranks` rank slots)
                if constexpr (kDoCPUSync) {
                    for (int i = thread_idx; i < num_scaleup_ranks + num_experts_per_rank; i += kNumNotifyThreads) {
                        *host_workspace_layout.get_scaleup_count_ptr<false>(i, num_scaleup_ranks) =
                            math::encode_decode_positive(i < num_scaleup_ranks ? rank_count[i] : expert_count[i - num_scaleup_ranks]);
                    }
                    __syncwarp();
                }
            } else {
                // Hybrid mode: two-stage exchange, scale-out over the rail peers then scale-up over NVLink
                const bool warp_per_domain = num_scaleout_ranks <= kNumNotifyWarps;
                const int domain = warp_per_domain ? (lane_idx == 0 ? warp_idx : num_scaleout_ranks) : thread_idx;
                if (domain != scaleout_rank_idx and topo.is_scaleout_active(domain)) {
                    transport.put_words(
                        workspace_layout.get_scaleout_count_ptr<false>(scaleout_rank_idx),
                        workspace_layout.get_scaleout_count_ptr<true>(domain),
                        (num_experts_per_scaleout + num_scaleup_ranks + num_channels) * sizeof(int), scaleout_peer_id(domain), true);
                }
                __syncwarp();

                // Util functions to get metadata from scale-out peers
                // NOTES: each count word is polled on its own until it reads as ready: a 4-byte word lands whole (see `put_words`)
                const auto recv_and_reduce = [=](const auto& get_ptr_func, int slot, bool is_expert_reduction = false) -> int {
                    int count = 0;
                    for (int j = 0; j < num_scaleout_ranks; ++ j) {
                        // Masked domains send nothing
                        if (not topo.is_scaleout_active(j))
                            continue;
                        const auto ptr = get_ptr_func(j);
                        int decoded;
                        comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check){
                            decoded = math::encode_decode_positive(ptx::ld_acquire_sys<int>(ptr));
                            if (math::is_decoded_positive_ready(decoded))
                                return true;

                            if (is_last_check) {
                                printf("NIXL EP adaptive notify (scale-out %s reduction) timeout, "
                                       "scale-out: %d, scale-up: %d, "
                                       "slot: %d, wait scale-out: %d, decoded: %d\n",
                                       is_expert_reduction ? "expert" : "rank",
                                       scaleout_rank_idx, scaleup_rank_idx, slot, j,
                                       decoded);
                            }
                            return false;
                        });

                        // Add and clean for next usages
                        count += decoded, *ptr = 0;
                    }
                    return count;
                };

                // Write into all scale-up peers' rank-level counters
                for (int i = thread_idx; i < num_scaleup_ranks; i += kNumNotifyThreads) {
                    // Wait scale-out arrival and reduce (a masked position's words too: the active domains send an encoded zero for it)
                    const auto count = recv_and_reduce([=](int scaleout_peer_idx) {
                        return workspace_layout.get_scaleout_count_ptr<false>(scaleout_peer_idx, num_experts_per_scaleout + i);
                    }, i);
                    if (not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, i))
                        continue;

                    // Write into the remote scale-up peer
                    const int64_t counter = (static_cast<int64_t>(num_active_scaleup_ranks) << 32ll) | count;
                    transport.put_value<int64_t>(
                        workspace_layout.get_scaleup_rank_count_ptr<false>() + scaleup_rank_idx,
                        counter, topology::scaleup_peer<kNumMaxScaleupRanks>(topo, i));
                }
                __syncwarp();

                // Atomic add into all scale-up peers' expert-level counters
                for (int i = thread_idx; i < num_experts_per_scaleout; i += kNumNotifyThreads) {
                    // Wait scale-out arrival and reduce
                    const auto count = recv_and_reduce([=](int scaleout_peer_idx) {
                        return workspace_layout.get_scaleout_count_ptr<false>(scaleout_peer_idx, i);
                    }, i, true);

                    // Write into the remote scale-up peer
                    const int64_t counter = (1ll << 32ll) | count;
                    const auto dst_scaleup_rank_idx = i / num_experts_per_rank;
                    if (not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, dst_scaleup_rank_idx))
                        continue;
                    const auto expert_idx_in_dst_rank = i % num_experts_per_rank;
                    transport.red_add_rel<int64_t>(
                        workspace_layout.get_scaleup_expert_count_ptr<false>() + expert_idx_in_dst_rank,
                        counter, topology::scaleup_peer<kNumMaxScaleupRanks>(topo, dst_scaleup_rank_idx));
                }
                // There are shared memory reads above, a barrier is necessary
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

                // NOTES: from now on, the `rank` and `expert`s size change into the local size
                expert_count = rank_expert_count + num_scaleup_ranks;

                // Wait local counters to be ready
                // NOTES: here we only care the prefix sum by scale-up peers (used for later epilogue), not all ranks
                // Strided over the notify threads: a small world can have more counters than the notify warps have threads
                comm::timeout_while_strided<kNumTimeoutCycles>(thread_idx, num_scaleup_ranks + num_experts_per_rank, kNumNotifyThreads,
                    [&](int i, bool is_last_check) {
                    if (i < num_scaleup_ranks and not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, i)) {
                        rank_expert_count[i] = 0;
                        if constexpr (kDoCPUSync)
                            *host_workspace_layout.get_scaleup_count_ptr<false>(i, num_scaleup_ranks) = math::encode_decode_positive(0);
                        return true;
                    }
                    const auto slot_ptr = workspace_layout.get_scaleup_count_ptr<false>(i, num_scaleup_ranks);
                    const auto status = ptx::ld_volatile<int64_t>(slot_ptr);
                    if ((status >> 32ull) == num_active_scaleup_ranks) {
                        // Clean GPU workspace and write into host workspace
                        const auto count = static_cast<int>(status & 0xffffffffll);
                        const auto aligned_count = math::align<int>(
                            count, i < num_scaleup_ranks ? 1 : kExpertAlignment);

                        *slot_ptr = 0;
                        if constexpr (kDoCPUSync) {
                            *host_workspace_layout.get_scaleup_count_ptr<false>(i, num_scaleup_ranks) =
                                math::encode_decode_positive(aligned_count);
                        }

                        // Update statistics counters
                        if (cumulative_local_expert_recv_stats != nullptr and i >= num_scaleup_ranks)
                            atomicAdd(cumulative_local_expert_recv_stats + (i - num_scaleup_ranks), count);

                        // Write unaligned count before aligning
                        if (i >= num_scaleup_ranks)
                            num_unaligned_recv_tokens_per_expert[i - num_scaleup_ranks] = count;

                        // Save for later prefix sum calculation
                        rank_expert_count[i] = aligned_count;
                        return true;
                    }

                    if (is_last_check) {
                        printf("NIXL EP adaptive notify (scale-up reduction) timeout, "
                               "scale-out: %d/%d, scale-up: %d/%d, "
                               "slot: %d, status: %d | %d, expected: %d\n",
                               scaleout_rank_idx, num_scaleout_ranks, scaleup_rank_idx, num_scaleup_ranks, i,
                               static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), num_active_scaleup_ranks);
                    }
                    return false;
                });
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
            }  // hybrid mode

            EP_PROFILE_STAMP(ctx.local_base, DispatchCountExchange);

            // Do prefix sum by the warps of the first SM
            // NOTES: we may have fast implementation with `cub::BlockScan`, but it is too heavy to use
            // NOTES: in direct mode the rank counts are in position space (the first `num_scaleup_ranks` entries of
            // `rank_count`) and `expert_count` still points at `rank_expert_count + num_ranks`
            const auto do_psum = [=](const int* count, int* out, const int n, const int is_exclusive) {
                int psum = 0;
                for (int i = 0; i < math::ceil_div(n + is_exclusive, 32); ++ i) {
                    const auto idx = i * 32 + lane_idx;
                    const auto mem_idx = idx - is_exclusive;
                    const auto value = (0 <= mem_idx and mem_idx < n) ? count[mem_idx] : 0;
                    const auto sum = psum + ptx::warp_inclusive_sum(value, lane_idx);

                    // Store into global memory
                    if (idx < n + is_exclusive)
                        out[idx] = sum;

                    // Update `psum` by using the last lane's value
                    psum = ptx::exchange(sum, 31);
                }
                return psum;
            };
            if (warp_idx == 0) {
                // Inclusive prefix sum
                // The total goes into the fixed slot `[kNumMaxScaleupRanks]`, which the epilogue and the combine read whatever the active ranks
                const auto total = do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, num_scaleup_ranks, 0);
                if (lane_idx == 0)
                    psum_num_recv_tokens_per_scaleup_rank[kNumMaxScaleupRanks] = total;
                for (int i = num_scaleup_ranks + lane_idx; i < kNumMaxScaleupRanks; i += 32)
                    psum_num_recv_tokens_per_scaleup_rank[i] = 0;
                EP_PROFILE_STAMP(ctx.local_base, DispatchCountPrefix);
            } else if (warp_idx == 1) {
                // Exclusive prefix sum for later expanding
                do_psum(expert_count, psum_num_recv_tokens_per_expert, num_experts_per_rank, 1);
                EP_PROFILE_STAMP(ctx.local_base, DispatchCountPrefix);
            }
        }
    } else if (is_direct) {
        if (use_zero_copy) {
            ptx::cta_barrier<kNumThreads>(kCountBarrierIndex);
            count_tokens(kNumThreads / 32);
            ptx::cta_barrier<kNumThreads>(kCountBarrierIndex);
        }
        // Direct mode: every data warp (scale-out and forward warps alike) is a channel that TMA-stores its
        // tokens straight into the destination peers' scale-up buffers over NVLink; linked-list slots stay unused.
        constexpr int kNumDataWarps = kNumScaleoutWarps + kNumForwardWarps;
        const int data_warp_idx = warp_idx - kNumNotifyWarps;
        // Warp-major channel numbering spreads consecutive tokens across blocks even for small batches.
        constexpr int num_data_channels = kNumDataWarps * kNumLaunchSMs;
        const int channel_idx = data_warp_idx * kNumLaunchSMs + sm_idx;

        // AFD inboxes reserve rows only for Attention sources.
        const int source_index = kDirection == kSend ? topo.afd_role_index() : scaleup_rank_idx;
        const int64_t source_offset = source_index * scaleup_buffer.get_num_bytes_per_rank();

        // Keep the first wave static; faster warps claim subsequent tokens while their previous stores drain.
        // Small batches issue no scheduling atomics.
        const bool take_tokens = num_tokens > num_data_channels;
        const auto next_token = [&](int token_idx) {
            if (not take_tokens)
                return token_idx + num_data_channels;
            int next = 0;
            if (lane_idx == 0)
                next = num_data_channels + static_cast<int>(atomicAdd(workspace_layout.get_take_counter_ptr(0), 1u));
            return __shfl_sync(0xffffffff, next, 0);
        };

        int zero_copy_bases[kZeroCopy ? kNumScaleupRanksPerLane : 1] = {};
        bool bases_acquired = false;
        const auto acquire_bases = [&]() {
            if constexpr (kZeroCopy) {
                if (bases_acquired)
                    return;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const int pos = j * 32 + lane_idx;
                    if (topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, pos)) {
                        comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
                            const int64_t word = ptx::ld_acquire_sys<int64_t>(workspace_layout.get_zero_copy_base_ptr(pos));
                            const int64_t base = math::encode_decode_positive(word);
                            if (math::is_decoded_positive_ready(base)) {
                                zero_copy_bases[j] = static_cast<int>(base);
                                return true;
                            }
                            if (is_last_check)
                                printf("NIXL EP zero-copy base timeout, rank: %d, destination: %d\n", rank_idx, pos);
                            return false;
                        });
                    }
                }
                __syncwarp();
                bases_acquired = true;
            }
        };

        // Iterate all tokens
        for (int token_idx = channel_idx; token_idx < num_tokens; token_idx = next_token(token_idx)) {
            // Wait TMA store arrivals
            ptx::tma_store_wait();
            __syncwarp();

            // Issue data TMA and SF `cp.async`
            preload_next_token(token_idx);

            // Load top-k indices and weights
            int stored_dst_rank_idx = -1;
            if (lane_idx < kNumTopk) {
                const auto uncasted_dst_expert_idx = __ldg(topk_idx + token_idx * kNumTopk + lane_idx);
                const auto dst_expert_idx =
                    topology::world_expert_to_extent<kNumMaxScaleupRanks, kNumExpertsPerRank, kDirection == kSend>(
                        topo, static_cast<int>(uncasted_dst_expert_idx));
                // The destination rank uses the current extent; its NVLink peer is its position.
                stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / num_experts_per_rank : -1;
                tma_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                if (topk_weights != nullptr) {
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
                } else if constexpr (kDirection == kSend) {
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = 1.0f;
                }
                if (copied_topk_idx != nullptr)
                    copied_topk_idx[token_idx * kNumTopk + lane_idx] = uncasted_dst_expert_idx;
            }
            __syncwarp();

            // Add source metadata (rank index and token index)
            // Fence metadata writes here; SF copies are fenced after their completion wait below
            if (ptx::elect_one_sync())
                *tma_buffer.get_src_token_global_idx_ptr() = rank_idx * num_max_tokens_per_rank + token_idx;
            ptx::tma_store_fence();
            __syncwarp();

            // Deduplicate ranks and assign slots
            int stored_dst_slot_idx = -1;
            if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)
                stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + position_of(stored_dst_rank_idx), 1);
            __syncwarp();

            // Wait TMA load arrival
            // NOTES: this arrive must be after the `ptx::cp_async_mbarrier_arrive`
            if (ptx::elect_one_sync()) {
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                // Make completed SF cp.async writes visible to the TMA stores
                ptx::tma_store_fence();
            }
            __syncwarp();

            // Zero copy writes compact outputs directly; fallback keeps the ordinary staged token layout.
            if (use_zero_copy) {
                acquire_bases();
                int base = 0;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const int pos = stored_dst_rank_idx >= 0 ? position_of(stored_dst_rank_idx) : 0;
                    const int value = ptx::exchange(zero_copy_bases[j], pos % 32);
                    if (pos / 32 == j)
                        base = value;
                }
                const int row = stored_dst_slot_idx >= 0 ? base + stored_dst_slot_idx : -1;
                if (stored_dst_slot_idx >= 0) {
                    const int peer = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, position_of(stored_dst_rank_idx));
                    ptx::tma_store_1d(transport.get_p2p_ptr(math::advance_ptr(zero_copy.x, static_cast<int64_t>(row) * kNumHiddenBytes), peer),
                                     tma_buffer.get_hidden_ptr(), kNumHiddenBytes);
                    auto* metadata = transport.get_p2p_ptr(zero_copy.src_metadata + static_cast<int64_t>(row) * (2 + kNumTopk), peer);
                    metadata[0] = rank_idx * num_max_tokens_per_rank + token_idx;
                    metadata[1] = stored_dst_slot_idx * kNumTopk + lane_idx;
                }

                // Flatten destination-owner lanes and routing entries; every lane participates in each shuffle.
                for (int first = 0; first < kNumTopk * kNumTopk; first += 32) {
                    const int task = first + lane_idx;
                    const int owner_lane = task < kNumTopk * kNumTopk ? task / kNumTopk : 0;
                    const int entry = task % kNumTopk;
                    const int dst_rank = ptx::exchange(stored_dst_rank_idx, owner_lane);
                    const int dst_row = ptx::exchange(row, owner_lane);
                    const int entry_rank = ptx::exchange(stored_dst_rank_idx, entry);
                    if (task < kNumTopk * kNumTopk and dst_row >= 0) {
                        const int peer = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, position_of(dst_rank));
                        const int expert = tma_buffer.get_topk_idx_ptr()[entry];
                        *transport.get_p2p_ptr(zero_copy.topk_idx + static_cast<int64_t>(dst_row) * kNumTopk + entry, peer) =
                            static_cast<topk_idx_t>(entry_rank == dst_rank ? expert - dst_rank * num_experts_per_rank : -1);
                        if (topk_weights != nullptr)
                            *transport.get_p2p_ptr(zero_copy.topk_weights + static_cast<int64_t>(dst_row) * kNumTopk + entry, peer) =
                                tma_buffer.get_topk_weights_ptr()[entry];
                    }
                }
                if constexpr (kNumSFPacks > 0) {
                    for (int first = 0; first < kNumTopk * kNumSFPacks; first += 32) {
                        const int task = first + lane_idx;
                        const int owner_lane = task < kNumTopk * kNumSFPacks ? task / kNumSFPacks : 0;
                        const int pack = task % kNumSFPacks;
                        const int dst_rank = ptx::exchange(stored_dst_rank_idx, owner_lane);
                        const int dst_row = ptx::exchange(row, owner_lane);
                        if (task < kNumTopk * kNumSFPacks and dst_row >= 0) {
                            const int peer = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, position_of(dst_rank));
                            *transport.get_p2p_ptr(zero_copy.sf + static_cast<int64_t>(dst_row) * kNumSFPacks + pack, peer) =
                                tma_buffer.get_sf_ptr()[pack];
                        }
                    }
                }
            } else if (stored_dst_slot_idx >= 0) {
                acquire_ready(position_of(stored_dst_rank_idx));
                const int peer = topology::scaleup_peer<kNumMaxScaleupRanks>(
                    topo, position_of(stored_dst_rank_idx));
                const auto dst_ptr = transport.get_p2p_ptr(
                    scaleup_buffer.base, peer, source_offset + stored_dst_slot_idx * scaleup_buffer.get_num_bytes_per_token());
                ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            }
            ptx::tma_store_commit();
            __syncwarp();
        }
        EP_PROFILE_STAMP(ctx.local_base, DispatchSendSubmitted);
    } else if (warp_idx < kNumNotifyWarps + kNumScaleoutWarps) {
        scaleout_recv_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx);
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer(channel_idx, num_max_tokens_per_channel);

        // Ring on each interval and on the final write to each domain, including partial intervals.
        const bool at_most_one_token = channel_idx + num_channels >= num_tokens;
        int stored_num_records_to_domain = at_most_one_token ? 1 : 0;
        for (int token_idx = channel_idx; kDirection != kRecv and not at_most_one_token and token_idx < num_tokens; token_idx += num_channels) {
            const int expert = lane_idx < kNumTopk ?
                topology::world_expert_to_extent<kNumMaxScaleupRanks, kNumExpertsPerRank, kDirection == kSend>(
                    topo, static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx))) : -1;
            const auto domain_mask = ptx::reduce_or(expert >= 0 ? (1u << (expert / num_experts_per_scaleout)) : 0u);
            stored_num_records_to_domain += (domain_mask >> lane_idx) & 1;
        }
        int stored_scaleout_tail = 0;
        auto* local_ready = workspace_layout.get_dispatch_local_ready_ptr(channel_idx);

        // Iterate all tokens
        if constexpr (kDirection != kRecv)
            preload_next_token(channel_idx);
        for (int token_idx = channel_idx; kDirection != kRecv and token_idx < num_tokens; token_idx += num_channels) {
            // Load top-k indices and weights
            int stored_dst_scaleout_rank_idx = -1;
            if (lane_idx < kNumTopk) {
                const auto uncasted_dst_expert_idx = __ldg(topk_idx + token_idx * kNumTopk + lane_idx);
                const auto dst_expert_idx =
                    topology::world_expert_to_extent<kNumMaxScaleupRanks, kNumExpertsPerRank, kDirection == kSend>(
                        topo, static_cast<int>(uncasted_dst_expert_idx));
                stored_dst_scaleout_rank_idx = dst_expert_idx >= 0 ?
                    dst_expert_idx / num_experts_per_scaleout : -1;
                tma_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                if (topk_weights != nullptr) {
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
                } else if constexpr (kDirection == kSend) {
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = 1.0f;
                }
                if (copied_topk_idx != nullptr)
                    copied_topk_idx[token_idx * kNumTopk + lane_idx] = uncasted_dst_expert_idx;
            }
            __syncwarp();

            // Add source metadata (rank index and token index)
            if (ptx::elect_one_sync())
                *tma_buffer.get_src_token_global_idx_ptr() = rank_idx * num_max_tokens_per_rank + token_idx;
            ptx::tma_store_fence();
            __syncwarp();

            // Deduplicate ranks and assign slots
            int stored_dst_slot_idx = -1;
            const auto stored_old_slot_idx = ptx::exchange(
                stored_scaleout_tail, stored_dst_scaleout_rank_idx >= 0 ? stored_dst_scaleout_rank_idx : 0);
            if (ptx::deduplicate(stored_dst_scaleout_rank_idx, lane_idx) and stored_dst_scaleout_rank_idx >= 0)
                stored_dst_slot_idx = stored_old_slot_idx;

            // Update scale-out tail
            const auto scaleout_rank_mask = ptx::reduce_or(stored_dst_scaleout_rank_idx >= 0 ? (1u << stored_dst_scaleout_rank_idx) : 0u);
            stored_scaleout_tail += (scaleout_rank_mask >> lane_idx) & 1;

            // Our own domain's record is stored into our receive slot; another domain's goes through the send buffer and an RDMA put
            const bool needs_rdma = stored_dst_slot_idx >= 0 and stored_dst_scaleout_rank_idx != scaleout_rank_idx;
            const bool own_domain_row = stored_dst_slot_idx >= 0 and stored_dst_scaleout_rank_idx == scaleout_rank_idx;
            const bool any_rdma = ptx::any(needs_rdma);
            const int num_records_to_dst = ptx::exchange(stored_num_records_to_domain,
                stored_dst_scaleout_rank_idx >= 0 ? stored_dst_scaleout_rank_idx : 0);
            const bool ring_now = stored_dst_slot_idx + 1 == num_records_to_dst or (stored_dst_slot_idx + 1) % kScaleoutUpdateInterval == 0;

            // Wait TMA arrival and store into the send buffer when any lane goes by RDMA
            if (ptx::elect_one_sync()) {
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                // Make completed SF cp.async writes visible to the TMA stores
                ptx::tma_store_fence();
            }
            __syncwarp();
            // `any_rdma` is a full-warp vote: consume it in warp-uniform control flow, never inside the elected lane's block alone
            if (any_rdma) {
                if (ptx::elect_one_sync()) {
                    ptx::tma_store_1d(scaleout_send_buffer.get_token_buffer(token_idx).get_base_ptr(),
                                      tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
                }
                __syncwarp();
            }

            // Own-domain rows: store the payload before publishing completion
            // Local rank can be bypassed
            if (own_domain_row) {
                ptx::tma_store_1d(scaleout_recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                                  tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            }
            ptx::tma_store_commit();
            ptx::tma_store_wait();
            __syncwarp();

            if (own_domain_row and ring_now)
                ptx::st_release_gpu(local_ready, int64_t(stored_dst_slot_idx + 1));
            __syncwarp();

            preload_next_token(token_idx + num_channels);
            if (needs_rdma) {
                transport.rdma_put_with_signal(
                    scaleout_recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                    scaleout_send_buffer.get_token_buffer(token_idx).get_base_ptr(),
                    tma_buffer.get_num_bytes<false>(), scaleout_peer_id(stored_dst_scaleout_rank_idx),
                    nixl::NIXLTransport::dispatch_payload(channel_idx, stored_dst_slot_idx), ring_now);
            }
            __syncwarp();
        }
        EP_PROFILE_STAMP(ctx.local_base, DispatchSendSubmitted);
    } else {
        const auto inbox_offset = (isAfd ? scaleout_recv_buffer.get_num_bytes() : 0) +
                                  scaleup_rank_idx * scaleup_buffer.get_num_bytes_per_rank();
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer(channel_idx, num_max_tokens_per_channel);

        // Shape of `token_metadata_at_forward`: `[num_channels, num_scaleout_ranks * num_max_tokens_per_channel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        const int num_tokens_in_linked_list = num_max_tokens_per_channel * num_scaleout_ranks + 1;
        token_metadata_at_forward += channel_idx * (num_tokens_in_linked_list * kNumForwardMetadataDims);

        // Transform linked list index
        const auto transform_linked_list_idx = [=](int idx) {
            return channel_idx * (num_tokens_in_linked_list * num_scaleup_ranks) +
                idx * num_scaleup_ranks + scaleup_rank_idx;
        };

        // Forward tokens from scale-out ranks. Lane `d` tracks domain `d`: the record count from the notify exchange (-1 until
        // it arrived) and how many it has consumed. A remote CQE identifies its logical channel and receive slot;
        // only our own domain uses a GPU-local cumulative ready count.
        int num_tokens_processed = 0;
        int stored_scaleup_send_counters[kNumScaleupRanksPerLane] = {};
        const bool lane_tracks_active_domain = topo.is_scaleout_active(lane_idx);
        const auto count_word_ptr = workspace_layout.get_scaleout_count_ptr<false>(
            lane_tracks_active_domain ? lane_idx : 0, num_experts_per_scaleout + num_scaleup_ranks + channel_idx);
        int stored_num_records = lane_tracks_active_domain ? -1 : 0, stored_num_consumed = 0, stored_num_ready = 0;
        uint64_t private_ci = 0;
        // Lanes polling different remote domains can find ready tokens in the same polling cycle.
        // The warp handles them one at a time, so each polling lane keeps its receive-buffer slot until selected.
        int ready_token_slot = -1;
        if (lane_tracks_active_domain and lane_idx != scaleout_rank_idx) {
            const auto& usage = topo.completion_usage[scaleout_peer_id(lane_idx) * ctx.num_channels + transport.channel];
            private_ci = usage.start_ci;
        }
        auto* local_ready = workspace_layout.get_dispatch_local_ready_ptr(channel_idx);
        int recv_scaleout_rank_idx = channel_idx % num_scaleout_ranks;
        uint32_t wip_mask;
        while ((wip_mask = ptx::gather(stored_num_records < 0 or stored_num_consumed < stored_num_records))) {
            uint32_t ready_mask = 0;
            comm::timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
                bool ready = false;
                if ((wip_mask >> lane_idx) & 1) {
                    if (stored_num_records < 0) {
                        const auto decoded = math::encode_decode_positive(ptx::ld_acquire_sys<int>(count_word_ptr));
                        if (math::is_decoded_positive_ready(decoded))
                            stored_num_records = decoded, *count_word_ptr = 0;
                    }
                    if ((stored_num_records < 0 or stored_num_consumed < stored_num_records) and
                        stored_num_consumed < num_max_tokens_per_channel) {
                        if (lane_idx == scaleout_rank_idx) {
                            stored_num_ready = static_cast<int>(ptx::ld_acquire_sys<int64_t>(local_ready));
                        } else if (ready_token_slot < 0) {
                            uint32_t payload;
                            if (transport.poll_signal(
                                    scaleout_peer_id(lane_idx), private_ci, payload) and
                                nixl::NIXLTransport::dispatch_channel(payload) == channel_idx)
                                ready_token_slot = nixl::NIXLTransport::dispatch_slot(payload);
                        }
                        ready = lane_idx == scaleout_rank_idx ? stored_num_ready > stored_num_consumed : ready_token_slot >= 0;
                    }
                }
                ready_mask = ptx::gather(ready);
                wip_mask = ptx::gather(stored_num_records < 0 or stored_num_consumed < stored_num_records);
                if (ready_mask != 0 or wip_mask == 0)
                    return true;

                if (is_last_check and lane_tracks_active_domain) {
                    printf("NIXL EP hybrid dispatch (forwarding) timeout, scale-out: %d, scale-up: %d, "
                           "channel: %d, lane: %d, records: %d, consumed: %d\n",
                           scaleout_rank_idx, scaleup_rank_idx, channel_idx, lane_idx,
                           stored_num_records, stored_num_consumed);
                }
                return false;
            });
            if (ready_mask == 0)
                continue;   // Every remaining domain turned out complete (its count arrived and was consumed)

            // Pick next rank in round-robin
            const auto offset = (recv_scaleout_rank_idx + 1) % num_scaleout_ranks;
            const auto hi_mask = (ready_mask >> offset) << offset;
            recv_scaleout_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(ready_mask);

            // Process one remote CQE or at most one own-domain batch
            const auto recv_buffer = scaleout_recv_buffer.get_rank_buffer(recv_scaleout_rank_idx);
            const bool is_remote_token = recv_scaleout_rank_idx != scaleout_rank_idx;
            const auto start_slot_idx = ptx::exchange(is_remote_token ? ready_token_slot : stored_num_consumed, recv_scaleout_rank_idx);
            const int end_slot_idx = is_remote_token ? start_slot_idx + 1 :
                min(start_slot_idx + kScaleoutUpdateInterval, ptx::exchange(stored_num_ready, recv_scaleout_rank_idx));
            if (lane_idx == recv_scaleout_rank_idx) {
                if (is_remote_token) {
                    ++ stored_num_consumed;
                    ready_token_slot = -1;
                } else {
                    stored_num_consumed = end_slot_idx;
                }
            }

            // Order the polling lane's acquire before the TMA issuer's proxy fence.
            __syncwarp();
            ptx::fence_proxy_async_global();

            for (int slot_idx = start_slot_idx; slot_idx < end_slot_idx; ++ slot_idx) {
                const auto token_buffer = recv_buffer.get_token_buffer(slot_idx);

                // Wait TMA arrival
                ptx::tma_store_wait();
                __syncwarp();

                // TMA load into shared memory
                if (ptx::elect_one_sync()) {
                    ptx::tma_load_1d(tma_buffer.get_base_ptr(), token_buffer.get_base_ptr(),
                                     mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                }
                __syncwarp();

                // Read top-k indices
                int stored_dst_scaleup_rank_idx = -1;
                auto dst_expert_idx = lane_idx < kNumTopk ? tma_buffer.get_topk_idx_ptr()[lane_idx] : -1;
                dst_expert_idx -= scaleout_rank_idx * num_experts_per_scaleout;
                stored_dst_scaleup_rank_idx = 0 <= dst_expert_idx and dst_expert_idx < num_experts_per_scaleout ?
                    dst_expert_idx / num_experts_per_rank : -1;
                if (stored_dst_scaleup_rank_idx >= 0 and not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, stored_dst_scaleup_rank_idx))
                    stored_dst_scaleup_rank_idx = -1;

                // Write the per-scaleup channel index for this token
                int linked_list_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = stored_dst_scaleup_rank_idx - j * 32;
                    const bool valid = 0 <= src_lane_idx and src_lane_idx < 32;
                    const auto exchanged = ptx::exchange(
                        stored_scaleup_send_counters[j], valid ? src_lane_idx : 0);
                    linked_list_idx = valid ? exchanged : linked_list_idx;
                }
                if (lane_idx < kNumTopk) {
                    tma_buffer.get_linked_list_idx_ptr()[lane_idx] = transform_linked_list_idx(linked_list_idx);
                    ptx::tma_store_fence();
                }
                __syncwarp();

                // Deduplicate for scale-up ranks
                int stored_dst_slot_idx = -1;
                if (ptx::deduplicate(stored_dst_scaleup_rank_idx, lane_idx) and stored_dst_scaleup_rank_idx >= 0)
                    stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_scaleup_rank_idx, 1);
                __syncwarp();

                // Issue TMAs
                if (stored_dst_slot_idx >= 0) {
                    const auto dst_ptr = transport.get_p2p_ptr(
                        buffer, topology::scaleup_peer<kNumMaxScaleupRanks>(topo, stored_dst_scaleup_rank_idx),
                        inbox_offset + stored_dst_slot_idx * scaleup_buffer.get_num_bytes_per_token());
                    ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                __syncwarp();

                // Add per-scale-up counter: one 32-bit mask per lane group of positions (lane `l` of group `j` is position `j * 32 + l`)
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto group_mask = ptx::gather_position_group(stored_dst_scaleup_rank_idx, j);
                    stored_scaleup_send_counters[j] += (group_mask >> lane_idx) & 1;
                }

                // Record metadata at forward
                const auto metadata_ptr = token_metadata_at_forward +
                    num_tokens_processed * kNumForwardMetadataDims;

                if (ptx::elect_one_sync())
                    metadata_ptr[0] = tma_buffer.get_src_token_global_idx_ptr()[0];

                // Top-k destination peers and slots
                if (lane_idx < kNumTopk) {
                    metadata_ptr[2 + lane_idx] = stored_dst_scaleup_rank_idx;
                    metadata_ptr[2 + kNumTopk + lane_idx] = stored_dst_slot_idx;
                }
                num_tokens_processed += 1;
                __syncwarp();
            }
        }

        if (lane_idx == scaleout_rank_idx)
            ptx::st_relaxed_sys(local_ready, int64_t(0));
        if (lane_tracks_active_domain and lane_idx != scaleout_rank_idx and stored_num_consumed != 0)
            atomicAdd(&topo.completion_usage[scaleout_peer_id(lane_idx) * ctx.num_channels + transport.channel].consumed,
                      static_cast<unsigned long long>(stored_num_consumed));
        if (ptx::elect_one_sync()) {
            token_metadata_at_forward[num_tokens_processed * kNumForwardMetadataDims] = -1;
            // Store the row count in the last allocated metadata row for reverse Combine traversal.
            token_metadata_at_forward[(num_tokens_in_linked_list - 1) * kNumForwardMetadataDims] =
                -num_tokens_processed - 1;
        }
        __syncwarp();

        // Update linked list's ending position
        const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
        #pragma unroll
        for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
            if (const auto j = i * 32 + lane_idx; topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, j)) {
                const auto dst_ptr = transport.get_p2p_ptr(tail_ptr, topology::scaleup_peer<kNumMaxScaleupRanks>(topo, j));
                ptx::st_relaxed_sys(dst_ptr, transform_linked_list_idx(stored_scaleup_send_counters[i]));
            }
        }
        __syncwarp();
        EP_PROFILE_STAMP(ctx.local_base, DispatchForwardSubmitted);
    }

    if (is_direct) {
        if (not end_sequence_done)
            end_sequence();
        EP_PROFILE_STAMP(ctx.local_base, DispatchFinalBarrier);
        return;
    }

    // Scale-up barrier to ensure data arrival
    // As scale-out tokens have already been consumed by forwarders, no need to do scale-out barrier again
    comm::gpu_barrier_rt<kNumThreads, kNumTimeoutCycles, comm::kHybridDispatchTag1, kNumMaxScaleupRanks, true, true, false>(
        ctx, workspace_layout, topo, sm_idx, thread_idx, /* do not scale-out */ false);
    EP_PROFILE_STAMP(ctx.local_base, DispatchFinalBarrier);

    // Trigger the copy epilogue kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Clean scale-up counters
    // All scale-out counters should be cleaned before
    if (sm_idx == 0 and thread_idx < num_scaleup_ranks)
        workspace_layout.get_scaleup_atomic_sender_counter()[thread_idx] = 0;
}

}  // namespace nixl::runtime::ep::elastic::adaptive
