// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <absl/strings/str_format.h>

#include <nixl_ep_v2/common/compiled.cuh>
#include <nixl_ep_v2/common/exception.cuh>
#include <nixl_ep_v2/common/topology.cuh>

#include "../../../jit/compiler.hpp"
#include "../../../jit/launch_runtime.hpp"
#include "../../../utils/system.hpp"
#include "dispatch.hpp"

namespace nixl::runtime::ep::elastic::adaptive {

class CombineRuntime final : public jit::LaunchRuntime<CombineRuntime> {
public:
    struct Args {
        // Templated arguments
        bool use_expanded_layout, allow_multiple_reduction, direct_only;
        int num_channels_per_sm;
        int num_max_scaleup_ranks;
        int hidden;
        int num_topk;
        int64_t num_timeout_cycles;

        // Parameters
        nv_bfloat16* x;
        int* src_metadata;
        int* psum_num_recv_tokens_per_scaleup_rank;
        int* channel_linked_list;
        layout::CombineRecvBuffers buffer; void* send_buffer;
        const topology::EPTopology* topology;
        int num_reduced_tokens;
        int num_combined_tokens;
        int num_max_tokens_per_rank;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return absl::StrFormat(R"(
#include <nixl_ep_v2/impls/adaptive/combine.cuh>

using namespace nixl::runtime::ep::elastic::adaptive;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&adaptive_combine_impl<%s, %s, %s, %d, %d, %d, %d, %d, %d, %d>);
}
)",
                           args.use_expanded_layout ? "true" : "false", args.allow_multiple_reduction ? "true" : "false",
                           args.direct_only ? "true" : "false",
                           args.launch_args.grid_dim.first,
                           args.num_channels_per_sm,
                           args.num_max_scaleup_ranks,
                           args.hidden,
                           args.num_topk,
                           args.num_timeout_cycles,
                           args.launch_args.num_threads / 32);
    }

    static void launch_impl(jit::KernelHandle kernel, const jit::LaunchConfigHandle& config, Args args) {
        EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(kernel, config,
                                                 args.x,
                                                 args.src_metadata,
                                                 args.psum_num_recv_tokens_per_scaleup_rank,
                                                 args.channel_linked_list,
                                                 args.buffer, args.send_buffer,
                                                 args.topology,
                                                 args.num_reduced_tokens,
                                                 args.num_combined_tokens,
                                                 args.num_max_tokens_per_rank));
    }
};

static void launch_combine(void* x,
                           int* src_metadata,
                           int* psum_num_recv_tokens_per_scaleup_rank,
                           int* channel_linked_list,
                           layout::CombineRecvBuffers buffer, void* send_buffer,
                           const topology::EPTopology* topology,
                           int num_reduced_tokens, int num_combined_tokens, int num_max_tokens_per_rank,
                           int hidden,
                           int num_topk,
                           int64_t num_timeout_cycles,
                           bool direct_only, int num_max_scaleup_ranks,
                           int num_launch_sms,
                           int num_channels_per_sm,
                           int num_smem_bytes,
                           bool use_expanded_layout, bool allow_multiple_reduction,
                           const at::cuda::CUDAStream& stream) {
    // Direct-only combine fills shared memory independently; hybrid keeps dispatch's two warps per channel.
    const auto token_layout = get_combine_token_layout(hidden);
    const int num_warps = direct_only ? std::min<int>(num_smem_bytes / token_layout.get_num_bytes<true>(), 32) : 2 * num_channels_per_sm;
    EP_HOST_ASSERT(num_warps * token_layout.get_num_bytes<true>() <= num_smem_bytes and
                   "The combine block's per-warp token buffers exceed the available shared memory");
    EP_HOST_ASSERT(num_max_scaleup_ranks <= num_warps * 32 and
                   "The combine block has fewer threads than the declared scale-up positions: "
                   "use a smaller hidden dimension or declare fewer scale-up positions");

    // Generate, build and launch
    const auto num_threads = num_warps * 32;
    const CombineRuntime::Args args = {
        .use_expanded_layout = use_expanded_layout,
        .allow_multiple_reduction = allow_multiple_reduction,
        .direct_only = direct_only,
        .num_channels_per_sm = num_channels_per_sm,
        .num_max_scaleup_ranks = num_max_scaleup_ranks,
        .hidden = hidden,
        .num_topk = num_topk,
        .num_timeout_cycles = num_timeout_cycles,
        .x = static_cast<nv_bfloat16*>(x),
        .src_metadata = src_metadata,
        .psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank,
        .channel_linked_list = channel_linked_list,
        .buffer = buffer, .send_buffer = send_buffer,
        .topology = topology,
        .num_reduced_tokens = num_reduced_tokens,
        .num_combined_tokens = num_combined_tokens,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        // NOTES: make cluster dim 2 to overlap with clustered computation kernels
        .launch_args = jit::LaunchArgs(num_launch_sms, num_threads, num_smem_bytes, 2, true)
    };
    const auto code = CombineRuntime::generate(args);
    const auto runtime = jit::compiler->build("adaptive_combine", code);
    CombineRuntime::launch(runtime, args, stream);
}

class CombineReduceEpilogueRuntime final : public jit::LaunchRuntime<CombineReduceEpilogueRuntime> {
public:
    struct Args {
        // Templated arguments
        bool use_expanded_layout, allow_multiple_reduction, direct_only;
        int num_launch_sms, num_channels_per_sm;
        int num_max_scaleup_ranks;
        int hidden;
        int num_experts_per_rank, num_topk;
        int64_t num_timeout_cycles;

        // Parameters
        nv_bfloat16* combined_x;
        topk_idx_t* combined_topk_idx;
        layout::CombineRecvBuffers buffer;
        void* bias_0;
        void* bias_1;
        int num_combined_tokens;
        const topology::EPTopology* topology;
        int num_max_tokens_per_rank;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return absl::StrFormat(R"(
#include <nixl_ep_v2/impls/adaptive/combine_reduce_epilogue.cuh>

using namespace nixl::runtime::ep::elastic::adaptive;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&combine_reduce_epilogue_impl<%s, %s, %s, %d, %d, %d, %d, %d, %d, %d, %d, %d>);
}
)",                        args.use_expanded_layout ? "true" : "false", args.allow_multiple_reduction ? "true" : "false",
                           args.direct_only ? "true" : "false",
                           args.launch_args.grid_dim.first, args.num_launch_sms,
                           args.launch_args.num_threads / 32,
                           args.num_channels_per_sm,
                           args.num_max_scaleup_ranks,
                           args.hidden,
                           args.num_experts_per_rank, args.num_topk,
                           args.num_timeout_cycles);
    }

    static void launch_impl(jit::KernelHandle kernel, const jit::LaunchConfigHandle& config, Args args) {
        EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(kernel, config,
                                                 args.combined_x,
                                                 args.combined_topk_idx,
                                                 args.buffer,
                                                 args.bias_0, args.bias_1,
                                                 args.num_combined_tokens,
                                                 args.topology,
                                                 args.num_max_tokens_per_rank));
    }
};

static int select_combine_epilogue_sms(int num_max_tokens_per_rank, int num_sms) {
    static const bool auto_sms = get_env("NIXL_EP_COMBINE_EPILOGUE_AUTO_SMS", 1) != 0;
    // The Dispatch handle owns the capacity used across graph captures and replays.
    if (not auto_sms or num_max_tokens_per_rank <= 0)
        return num_sms;
    if (num_max_tokens_per_rank == 1)
        return 4;
    if (num_max_tokens_per_rank == 2)
        return 8;
    if (num_max_tokens_per_rank <= 4)
        return 16;
    if (num_max_tokens_per_rank <= 8)
        return 32;
    if (num_max_tokens_per_rank <= 16)
        return 64;
    if (num_max_tokens_per_rank < 64)
        return 96;
    if (num_max_tokens_per_rank <= 128)
        return 124;
    return num_sms;
}

static void launch_combine_reduce_epilogue(void* combined_x,
                                           topk_idx_t* combined_topk_idx,
                                           int num_combined_tokens, int num_max_tokens_per_rank,
                                           int hidden,
                                           int num_experts_per_rank, int num_topk,
                                           int64_t num_timeout_cycles,
                                           layout::CombineRecvBuffers buffer,
                                           void* bias_0, void* bias_1,
                                           const topology::EPTopology* topology,
                                           int num_sms, int num_launch_sms, int num_smem_bytes,
                                           bool direct_only, int num_max_scaleup_ranks,
                                           int num_channels_per_sm,
                                           bool use_expanded_layout, bool allow_multiple_reduction,
                                           const at::cuda::CUDAStream& stream) {
    // Maximize shared memory utilization
    // Too many warps may cause performance degrade, so we limit into 1024
    const auto token_layout = get_combine_token_layout(hidden);
    const auto num_warps = std::min<int>(num_smem_bytes / token_layout.get_num_bytes<false>(), 32);
    const auto num_threads = num_warps * 32;
    // A captured launch retains its grid if an elastic buffer switches modes on replay.
    const int epilogue_sms = direct_only
        ? std::min(num_sms, select_combine_epilogue_sms(num_max_tokens_per_rank, num_sms))
        : num_sms;

    // Generate, build and launch
    const CombineReduceEpilogueRuntime::Args args = {
        .use_expanded_layout = use_expanded_layout,
        .allow_multiple_reduction = allow_multiple_reduction,
        .direct_only = direct_only,
        .num_launch_sms = num_launch_sms, .num_channels_per_sm = num_channels_per_sm,
        .num_max_scaleup_ranks = num_max_scaleup_ranks,
        .hidden = hidden,
        .num_experts_per_rank = num_experts_per_rank, .num_topk = num_topk,
        .num_timeout_cycles = num_timeout_cycles,
        .combined_x = static_cast<nv_bfloat16*>(combined_x),
        .combined_topk_idx = combined_topk_idx,
        .buffer = buffer,
        .bias_0 = bias_0, .bias_1 = bias_1,
        .num_combined_tokens = num_combined_tokens,
        .topology = topology,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .launch_args = jit::LaunchArgs(epilogue_sms, num_threads, num_smem_bytes, 1, false, true)
    };
    const auto code = CombineReduceEpilogueRuntime::generate(args);
    const auto runtime = jit::compiler->build("adaptive_combine_reduce_epilogue", code);
    CombineReduceEpilogueRuntime::launch(runtime, args, stream);
}

}  // namespace nixl::runtime::ep::elastic::adaptive
