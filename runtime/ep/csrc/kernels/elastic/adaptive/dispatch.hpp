// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <absl/strings/str_format.h>
#include <vector>

#include <nixl_ep_v2/common/compiled.cuh>
#include <nixl_ep_v2/common/exception.cuh>
#include <nixl_ep_v2/common/layout.cuh>
#include <nixl_ep_v2/common/nixl_channels.cuh>
#include <nixl_ep_v2/common/topology.cuh>

#include "../../../jit/compiler.hpp"
#include "../../../jit/launch_runtime.hpp"

namespace nixl::runtime::ep::elastic::adaptive {

class DispatchRuntime final : public jit::LaunchRuntime<DispatchRuntime> {
public:
    struct Args {
        // Templated arguments
        bool do_cpu_sync;
        int num_notify_warps, num_channels_per_sm;
        int num_max_scaleout_ranks, num_max_scaleup_ranks;
        int num_hidden_bytes, num_sf_packs;
        int num_experts_per_rank, num_topk, expert_alignment;
        int64_t num_timeout_cycles;
        Direction direction;

        // Parameters
        void* x; sf_pack_t* sf; topk_idx_t* topk_idx; float* topk_weights;
        topk_idx_t* copied_topk_idx;
        int* cumulative_local_expert_recv_stats;
        int* psum_num_recv_tokens_per_scaleup_rank;
        int* psum_num_recv_tokens_per_expert;
        int* num_unaligned_recv_tokens_per_expert;
        int* token_metadata_at_forward;
        int num_tokens;
        int sf_token_stride, sf_hidden_stride;
        void* buffer; void* send_buffer;
        void* mapped_host_workspace;
        const topology::EPTopology* topology;
        int num_max_tokens_per_rank;
        layout::ZeroCopyDispatch zero_copy;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return absl::StrFormat(R"(
#include <nixl_ep_v2/impls/adaptive/dispatch.cuh>

using namespace nixl::runtime::ep::elastic::adaptive;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&adaptive_dispatch_impl<%s, %s, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %s, %d>);
}
)",
            args.do_cpu_sync ? "true" : "false",
            args.zero_copy.x != nullptr ? "true" : "false",
            args.launch_args.grid_dim.first,
            args.num_notify_warps,
            args.num_channels_per_sm,
            args.num_max_scaleout_ranks,
            args.num_max_scaleup_ranks,
            args.num_hidden_bytes,
            args.num_sf_packs,
            args.num_experts_per_rank,
            args.num_topk,
            args.expert_alignment,
            args.num_timeout_cycles,
            args.num_tokens <= args.num_notify_warps ? "true" : "false",
            static_cast<int>(args.direction));
    }

    static void launch_impl(jit::KernelHandle kernel, const jit::LaunchConfigHandle& config, Args args) {
        EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(
            kernel, config,
            args.x, args.sf, args.topk_idx, args.topk_weights,
            args.copied_topk_idx,
            args.cumulative_local_expert_recv_stats,
            args.psum_num_recv_tokens_per_scaleup_rank,
            args.psum_num_recv_tokens_per_expert,
            args.num_unaligned_recv_tokens_per_expert,
            args.token_metadata_at_forward,
            args.num_tokens,
            args.sf_token_stride, args.sf_hidden_stride,
            args.buffer, args.send_buffer,
            args.mapped_host_workspace,
            args.topology,
            args.num_max_tokens_per_rank,
            args.zero_copy));
    }
};

constexpr int kNumNotifyWarps = 4;

// Dispatch token layout with routing metadata
static layout::TokenLayout get_dispatch_token_layout(
    int num_hidden_bytes, int num_sf_packs, int num_topk) {
    return layout::TokenLayout(num_hidden_bytes, num_sf_packs * sizeof(sf_pack_t), num_topk, /* with_metadata */ true);
}

static layout::TokenLayout get_combine_token_layout(int hidden) {
    return layout::TokenLayout(hidden * sizeof(nv_bfloat16), 0, 0, /* with_metadata */ false);
}

// Decide the number of channels per SM by shared memory consumption (both dispatch and combine must fit)
static int get_num_channels_per_sm(int hidden, int num_hidden_bytes, int num_sf_packs, int num_topk,
                                   int num_max_expert_slots, int num_max_ranks,
                                   int num_smem_bytes,
                                   bool prefer_overlap_with_compute, int num_max_scaleout_ranks, int num_launch_sms) {
    const auto dispatch_token_layout = get_dispatch_token_layout(num_hidden_bytes, num_sf_packs, num_topk);
    const auto combine_token_layout = get_combine_token_layout(hidden);
    // Each logical channel uses one send warp and one forward/reduce warp.
    int num_channels_per_sm = std::min((32 - kNumNotifyWarps) / 2, prefer_overlap_with_compute ? kNumMaxChannelsPerSM : 4);
    for (; num_channels_per_sm > 0; --num_channels_per_sm) {
        const int channel_words = num_max_scaleout_ranks > 1 ? num_channels_per_sm * num_launch_sms * num_max_scaleout_ranks : 0;
        const int notify_bytes = layout::get_num_notify_smem_bytes(num_max_ranks, num_max_expert_slots,
                                                                   kNumNotifyWarps * 32, channel_words);
        if (notify_bytes + 2 * num_channels_per_sm * dispatch_token_layout.get_num_bytes<true>() <= num_smem_bytes and
            2 * num_channels_per_sm * combine_token_layout.get_num_bytes<true>() <= num_smem_bytes)
            break;
    }
    EP_HOST_ASSERT(num_channels_per_sm >= 1);
    return num_channels_per_sm;
}

// Each token can generate one dispatch and one combine CQE from a given peer on the same QP.
static void check_hybrid_queue_capacity(int max_tokens_per_rank, int num_launch_sms, int channels_per_sm,
                                        int num_nixl_channels, int max_signals_per_channel) {
    if (max_tokens_per_rank <= max_signals_per_channel / 2)
        return;
    const int logical_channels = num_launch_sms * channels_per_sm;
    std::vector<int> rows_per_qp(num_nixl_channels);
    for (int c = 0; c < logical_channels; ++c) {
        const int qp = comm::get_nixl_channel_idx(c % num_launch_sms, c / num_launch_sms, num_launch_sms, num_nixl_channels);
        rows_per_qp[qp] += max_tokens_per_rank / logical_channels + (c < max_tokens_per_rank % logical_channels);
        if (rows_per_qp[qp] > max_signals_per_channel / 2)
            EP_HOST_UNREACHABLE(absl::StrFormat(
                "Hybrid token capacity %d exceeds the budget of %d signals on NIXL channel %d: reduce num_max_tokens_per_rank or increase the signal budget or channel count",
                max_tokens_per_rank, max_signals_per_channel, qp));
    }
}

static void launch_dispatch(void* x, void* sf,
                            topk_idx_t* topk_idx, float* topk_weights,
                            topk_idx_t* copied_topk_idx,
                            int* cumulative_local_expert_recv_stats,
                            int* psum_num_recv_tokens_per_scaleup_rank,
                            int* psum_num_recv_tokens_per_expert,
                            int* num_unaligned_recv_tokens_per_expert,
                            int* token_metadata_at_forward,
                            int num_tokens, int num_max_tokens_per_rank,
                            int num_hidden_bytes,
                            int num_sf_packs, int sf_token_stride, int sf_hidden_stride,
                            int num_experts_per_rank, int num_topk, int expert_alignment,
                            void* buffer, void* send_buffer,
                            void* mapped_host_workspace,
                            const topology::EPTopology* topology,
                            int num_max_scaleout_ranks, int num_max_scaleup_ranks,
                            int num_launch_sms,
                            int num_channels_per_sm,
                            int num_smem_bytes,
                            int64_t num_timeout_cycles,
                            bool do_cpu_sync,
                            const layout::ZeroCopyDispatch& zero_copy,
                            const at::cuda::CUDAStream &stream,
                            Direction direction = kFused) {
    // Notify warps, then the scale-out and forward warps: each channel owns one warp of each kind
    const int num_threads = (kNumNotifyWarps + 2 * num_channels_per_sm) * 32;

    // Generate, build and launch
    const DispatchRuntime::Args args = {
        .do_cpu_sync = do_cpu_sync,
        .num_notify_warps = kNumNotifyWarps, .num_channels_per_sm = num_channels_per_sm,
        .num_max_scaleout_ranks = num_max_scaleout_ranks, .num_max_scaleup_ranks = num_max_scaleup_ranks,
        .num_hidden_bytes = num_hidden_bytes, .num_sf_packs = num_sf_packs,
        .num_experts_per_rank = num_experts_per_rank, .num_topk = num_topk, .expert_alignment = expert_alignment,
        .num_timeout_cycles = num_timeout_cycles,
        .direction = direction,
        .x = x, .sf = static_cast<sf_pack_t*>(sf), .topk_idx = topk_idx, .topk_weights = topk_weights,
        .copied_topk_idx = copied_topk_idx,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats,
        .psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank,
        .psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert,
        .num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert,
        .token_metadata_at_forward = token_metadata_at_forward,
        .num_tokens = num_tokens,
        .sf_token_stride = sf_token_stride, .sf_hidden_stride = sf_hidden_stride,
        .buffer = buffer, .send_buffer = send_buffer,
        .mapped_host_workspace = mapped_host_workspace,
        .topology = topology,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .zero_copy = zero_copy,
        // NOTES: make cluster dim 2 to overlap with clustered computation kernels
        .launch_args = jit::LaunchArgs(num_launch_sms, num_threads, num_smem_bytes, 2, true)};
    const auto code = DispatchRuntime::generate(args);
    const auto runtime = jit::compiler->build("adaptive_dispatch", code);
    DispatchRuntime::launch(runtime, args, stream);
}

class DispatchCopyEpilogueRuntime final : public jit::LaunchRuntime<DispatchCopyEpilogueRuntime> {
public:
    struct Args {
        // Templated arguments
        bool do_expand, do_zero_padding, direct_only, afd;
        int num_launch_sms, num_channels_per_sm;
        int num_warps;
        int num_max_scaleup_ranks;
        int num_hidden_bytes, num_sf_packs;
        int num_experts_per_rank, num_topk, expert_alignment;

        // Parameters
        void *buffer, *workspace;
        int* psum_num_recv_tokens_per_scaleup_rank;
        int* psum_num_recv_tokens_per_expert;
        void* recv_x; void* recv_sf;
        topk_idx_t* recv_topk_idx; float* recv_topk_weights;
        int* recv_src_metadata;
        int* channel_linked_list;
        int* num_unaligned_recv_tokens_per_expert;
        int num_recv_tokens;
        int recv_sf_token_stride, recv_sf_hidden_stride;
        const topology::EPTopology* topology;
        int num_max_tokens_per_rank;
        int* zero_copy_enabled;
        int compact_capacity, expanded_capacity;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return absl::StrFormat(R"(
#include <nixl_ep_v2/impls/adaptive/dispatch_copy_epilogue.cuh>

using namespace nixl::runtime::ep::elastic::adaptive;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&dispatch_copy_epilogue_impl<%s, %s, %s, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %s>);
}
)",
                               args.do_expand ? "true" : "false",
                               args.do_zero_padding ? "true" : "false",
                               args.direct_only ? "true" : "false",
                               args.launch_args.grid_dim.first,
                               args.num_launch_sms,
                               args.num_channels_per_sm,
                               args.num_warps,
                               args.num_max_scaleup_ranks,
                               args.num_hidden_bytes,
                               args.num_sf_packs,
                               args.num_experts_per_rank,
                               args.num_topk,
                               args.expert_alignment,
                               args.afd ? "true" : "false");
    }

    static void launch_impl(jit::KernelHandle kernel, const jit::LaunchConfigHandle& config, Args args) {
        EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(kernel, config,
                                                 args.buffer, args.workspace,
                                                 args.psum_num_recv_tokens_per_scaleup_rank,
                                                 args.psum_num_recv_tokens_per_expert,
                                                 args.recv_x, args.recv_sf, args.recv_topk_idx, args.recv_topk_weights,
                                                 args.recv_src_metadata,
                                                 args.channel_linked_list,
                                                 args.num_unaligned_recv_tokens_per_expert,
                                                 args.num_recv_tokens,
                                                 args.recv_sf_token_stride, args.recv_sf_hidden_stride,
                                                 args.topology,
                                                 args.num_max_tokens_per_rank,
                                                 args.zero_copy_enabled,
                                                 args.compact_capacity,
                                                 args.expanded_capacity));
    }
};

static void launch_dispatch_copy_epilogue(void* buffer, void* workspace,
                                          int* psum_num_recv_tokens_per_scaleup_rank,
                                          int* psum_num_recv_tokens_per_expert,
                                          void* recv_x, void* recv_sf,
                                          topk_idx_t* recv_topk_idx, float* recv_topk_weights,
                                          int* recv_src_metadata,
                                          int* channel_linked_list,
                                          int* num_unaligned_recv_tokens_per_expert,
                                          int num_recv_tokens, bool direct_only, int num_max_scaleup_ranks, int num_max_tokens_per_rank,
                                          int num_hidden_bytes,
                                          int num_sf_packs, int recv_sf_token_stride, int recv_sf_hidden_stride,
                                          int num_experts_per_rank, int num_topk, int expert_alignment,
                                          const topology::EPTopology* topology,
                                          int num_sms, int num_launch_sms, int num_smem_bytes,
                                          int num_channels_per_sm,
                                          bool do_expand, bool do_zero_padding,
                                          int* zero_copy_enabled,
                                          const at::cuda::CUDAStream &stream,
                                          bool afd,
                                          int compact_capacity,
                                          int expanded_capacity) {
    // Maximize shared memory utilization
    const auto token_layout = get_dispatch_token_layout(num_hidden_bytes, num_sf_packs, num_topk);
    const auto num_warps = std::min(num_smem_bytes / token_layout.get_num_bytes<true>(), 32);
    const auto num_threads = num_warps * 32;

    // Generate, build and launch
    const DispatchCopyEpilogueRuntime::Args args = {
        .do_expand = do_expand,
        .do_zero_padding = do_zero_padding,
        .direct_only = direct_only,
        .afd = afd,
        .num_launch_sms = num_launch_sms, .num_channels_per_sm = num_channels_per_sm, .num_warps = num_warps,
        .num_max_scaleup_ranks = num_max_scaleup_ranks,
        .num_hidden_bytes = num_hidden_bytes, .num_sf_packs = num_sf_packs,
        .num_experts_per_rank = num_experts_per_rank, .num_topk = num_topk, .expert_alignment = expert_alignment,
        .buffer = buffer, .workspace = workspace,
        .psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank,
        .psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert,
        .recv_x = recv_x, .recv_sf = recv_sf,
        .recv_topk_idx = recv_topk_idx, .recv_topk_weights = recv_topk_weights,
        .recv_src_metadata = recv_src_metadata,
        .channel_linked_list = channel_linked_list,
        .num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert,
        .num_recv_tokens = num_recv_tokens,
        .recv_sf_token_stride = recv_sf_token_stride, .recv_sf_hidden_stride = recv_sf_hidden_stride,
        .topology = topology,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .zero_copy_enabled = zero_copy_enabled,
        .compact_capacity = compact_capacity,
        .expanded_capacity = expanded_capacity,
        .launch_args = jit::LaunchArgs(num_sms, num_threads, num_smem_bytes, 1, false, true)};
    const auto code = DispatchCopyEpilogueRuntime::generate(args);
    const auto runtime = jit::compiler->build("adaptive_dispatch_copy_epilogue", code);
    DispatchCopyEpilogueRuntime::launch(runtime, args, stream);
}

}  // namespace nixl::runtime::ep::elastic::adaptive
