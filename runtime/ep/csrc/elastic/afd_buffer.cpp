// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "afd_buffer.hpp"

#include <algorithm>
#include <stdexcept>
#include <nixl_ep_v2/common/layout.cuh>
#include <nixl_ep_v2/common/math.cuh>

namespace nixl::runtime::ep::elastic {

AFDBuffer::Options AFDBuffer::resolve_options(const BufferShape& shape, AFDRole role, const std::string& format,
                                              int max_attention_ranks, int max_ffn_ranks) {
    const int hidden = shape.hidden;
    if (hidden <= 0 or hidden % 256)
        throw std::invalid_argument("AFD requires hidden divisible by 256");
    validate_shape(shape);
    const int limit = shape.max_num_scaleout_ranks * shape.max_num_scaleup_ranks - 1;
    if (max_attention_ranks < 1 or max_attention_ranks > limit or max_ffn_ranks < 1 or max_ffn_ranks > limit)
        throw std::invalid_argument("AFD role bounds must leave space for each role");

    const auto resolve_layout = [&]() -> DispatchLayout {
        if (format == "bf16")
            return {torch::kBFloat16, hidden, {}, 0};
        if (format == "fp8")
            return {at::kFloat8_e4m3fn, hidden, torch::kFloat, hidden / 128};
        if (format == "fp8_ue8m0")
            return {at::kFloat8_e4m3fn, hidden, torch::kInt, math::ceil_div(hidden, 512)};
        if (format == "fp8_unscaled")
            return {at::kFloat8_e4m3fn, hidden, {}, 0};
        if (format == "nvfp4")
            return {torch::kByte, hidden / 2, torch::kInt, hidden / 64};
        throw std::invalid_argument("Unsupported AFD dispatch format: '" + format + "'");
    };
    return {role, resolve_layout(), max_attention_ranks, max_ffn_ranks};
}

AFDBuffer::Arena AFDBuffer::calculate_arena(BufferShape shape, const Options& options) {
    const bool attention = options.role == AFDRole::Attention;
    const bool direct_only = shape.max_num_scaleout_ranks == 1;
    // All quantized formats share one reservation. Actual row sizes still determine the channel count.
    const bool quantized = options.layout.dtype != torch::kBFloat16;
    const int hidden_bytes = shape.hidden * (quantized ? 1 : 2);
    const int packs = quantized ? (direct_only ? shape.hidden / 128 : get_max_num_fp8_sf_packs(shape.hidden)) : 0;
    if (direct_only) {
        shape.max_num_scaleup_ranks = attention ? options.max_ffn_ranks : options.max_attention_ranks;
        const auto recv = attention ? combine_bytes(shape).scaleup_recv : dispatch_bytes(shape, hidden_bytes, packs).scaleup_recv;
        return {math::align(recv, kNumAlignmentBytes), 0};
    }

    // The next dispatch can write over NVLink while the NIC still reads the previous
    // combine send. Keep all receive rows below the shared RDMA send region.
    const auto dispatch = dispatch_bytes(shape, hidden_bytes, packs);
    const auto combine = combine_bytes(shape);
    const auto dispatch_recv = dispatch.scaleout_recv + (attention ? 0 : dispatch.scaleup_recv);
    const auto combine_recv = combine.scaleup_recv + (attention ? combine.scaleout_recv : 0);
    const auto send = std::max(attention ? dispatch.scaleout_send : 0, combine.scaleout_send);
    return {math::align(std::max(dispatch_recv, combine_recv) + send, kNumAlignmentBytes), send};
}

int64_t AFDBuffer::get_buffer_size_hint(const BufferShape& shape, AFDRole role, const std::string& dispatch_format,
                                        int max_attention_ranks, int max_ffn_ranks) {
    return calculate_arena(shape, resolve_options(shape, role, dispatch_format, max_attention_ranks, max_ffn_ranks)).shared_bytes;
}

AFDBuffer::AFDBuffer(const BufferConfig& config, AFDRole role, const std::string& dispatch_format,
                     int max_attention_ranks, int max_ffn_ranks, bool with_weights):
    AFDBuffer(config, resolve_options(config.shape, role, dispatch_format, max_attention_ranks, max_ffn_ranks), with_weights) {}

AFDBuffer::AFDBuffer(const BufferConfig& config, Options options, bool with_weights):
    BufferBase(config, calculate_arena(config.shape, options).shared_bytes, workspace_bytes()),
    with_weights(with_weights), options(options) {
    auto initial = prepare_topology(topology::kModeDirect, 1u, {1});
    prepare_routing(initial, {}, {});
    finish_initialization(initial);
}

int AFDBuffer::get_afd_dispatch_channels() const {
    return config.num_launch_sms * channels_per_sm(options.layout, config.shape.num_topk);
}

int64_t AFDBuffer::send_offset(int bucket) const {
    const auto shape = exchange_shape(bucket, config.shape.hidden, config.shape.num_topk);
    if (active_rank_topology().mode == topology::kModeDirect)
        return 0;
    const auto arena = calculate_arena(shape, options);
    EP_HOST_ASSERT(arena.shared_bytes <= get_num_bytes() and "Exchange requires more than the reserved shared buffer capacity");
    return get_num_bytes() - arena.send_bytes;
}

void AFDBuffer::prepare_routing(topology::EPTopology& next, const std::vector<int>& attention_ranks,
                                const std::vector<int>& ffn_ranks) {
    EP_HOST_ASSERT(attention_ranks.size() <= static_cast<size_t>(options.max_attention_ranks) and
                   ffn_ranks.size() <= static_cast<size_t>(options.max_ffn_ranks) and
                   "AFD roster exceeds the configured capacity for a role");
    next.peer_map = device_routing_row();
    next.num_ffn_ranks_ = static_cast<int>(ffn_ranks.size());
    next.role_index = -1;
    const bool attention = options.role == AFDRole::Attention;
    const bool direct = next.mode == topology::kModeDirect;
    const int slots = config.num_experts_per_rank;
    EP_HOST_ASSERT(next.num_ffn_ranks() * slots <= layout::WorkspaceLayout::kNumMaxExperts and
                   "AFD outgoing expert counts exceed workspace capacity");
    if (direct) {
        EP_HOST_ASSERT(static_cast<int>(attention_ranks.size()) * slots <= layout::WorkspaceLayout::kNumMaxExperts and
                       "AFD incoming expert counts exceed direct workspace capacity");
        // Bootstrap and retirement before activation have no role roster.
        const auto& local = attention ? attention_ranks : ffn_ranks;
        const auto self = std::find(local.begin(), local.end(), config.world_rank);
        if (self != local.end())
            next.role_index = static_cast<int>(self - local.begin());
    } else {
        // Hybrid count rows retain one slice per physical scale-up position, including Attention and holes.
        EP_HOST_ASSERT(next.num_scaleup_ranks * slots <= layout::WorkspaceLayout::kNumMaxExperts and
                       "AFD hybrid expert counts exceed per-domain workspace capacity");
    }
    const auto& peers = attention ? ffn_ranks : attention_ranks;
    auto* routing = routing_row();
    for (size_t i = 0; i < peers.size(); ++i) {
        EP_HOST_ASSERT(peers[i] >= 0 and peers[i] < max_num_ranks);
        const int slot = world_to_slot()[peers[i]];
        const int domain = slot / config.shape.max_num_scaleup_ranks, pos = slot % config.shape.max_num_scaleup_ranks;
        if (slot < 0 or not next.is_active(domain, pos))
            continue;
        if (attention)
            routing[i] = domain * next.num_scaleup_ranks + pos;
        if (direct) {
            next.peer_mask.words[pos / 64] |= uint64_t{1} << (pos % 64);
            if (not attention)
                routing[pos] = static_cast<int>(i);
        }
    }
}

void AFDBuffer::update_topology_masks(int mode, uint32_t scaleout_mask, const std::vector<uint64_t>& scaleup_mask_words,
                                      const std::vector<int>& disconnect_ranks, const std::vector<int>& attention_ranks,
                                      const std::vector<int>& ffn_ranks) {
    EP_HOST_ASSERT(not is_activated() and "AFD membership is fixed after activation");
    auto next = prepare_topology(mode, scaleout_mask, scaleup_mask_words);
    if (disconnect_ranks.empty()) {
        const auto& local = options.role == AFDRole::Attention ? attention_ranks : ffn_ranks;
        EP_HOST_ASSERT(not attention_ranks.empty() and not ffn_ranks.empty() and
                       std::find(local.begin(), local.end(), config.world_rank) != local.end() and
                       "AFD requires both roles and a matching local role");
    } else {
        EP_HOST_ASSERT(attention_ranks.empty() and ffn_ranks.empty() and "Cannot activate AFD while retiring peers");
    }
    prepare_routing(next, attention_ranks, ffn_ranks);
    commit_topology(next, disconnect_ranks);
}

void AFDBuffer::require_role(AFDRole expected) const {
    if (not is_activated() or options.role != expected)
        throw std::invalid_argument(expected == AFDRole::Attention ? "Operation requires an initialized AFD attention role"
                                                                   : "Operation requires an initialized AFD ffn role");
}

std::tuple<HandleFields, OptionalEvent>
AFDBuffer::dispatch_send(const torch::Tensor& x, const OptionalTensor& sf, const torch::Tensor& topk_idx,
                         const OptionalTensor& topk_weights, int bucket, bool do_expand, bool do_handle_copy,
                         const StreamOptions& streams) const {
    require_role(AFDRole::Attention);
    if (topk_weights.has_value() != with_weights)
        throw std::invalid_argument(with_weights ? "AFD requires topk_weights when with_weights=True"
                                                 : "AFD requires topk_weights=None when with_weights=False");
    const auto& layout = options.layout;
    if (x.scalar_type() != layout.dtype or x.dim() != 2 or x.size(1) != layout.cols)
        throw std::invalid_argument("AFD activations must match the configured dispatch format");
    if (layout.scale_dtype and not sf)
        throw std::invalid_argument("This AFD dispatch format requires a pair of activations and scales");
    OptionalTensor packs = sf;
    if (sf and layout.dtype == torch::kByte) {
        if ((sf->scalar_type() != at::kFloat8_e4m3fn and sf->scalar_type() != torch::kByte) or
            not sf->is_contiguous() or sf->dim() != 2 or sf->size(0) != x.size(0) or
            sf->size(1) != layout.num_sf_packs * 4 or sf->storage_offset() % 4)
            throw std::invalid_argument("NVFP4 scales require aligned contiguous e4m3 or uint8 blocks of 16 channels");
        packs = sf->view(torch::kInt);
    }
    if (packs and (packs->scalar_type() != layout.scale_dtype or packs->dim() != 2 or packs->size(0) != x.size(0) or
                   packs->size(1) != layout.num_sf_packs or packs->device() != x.device() or not packs->is_contiguous()))
        throw std::invalid_argument("AFD scales must match the configured dispatch format and device");

    auto result = run_dispatch({.direction = adaptive::kSend, .layout = layout, .num_topk = config.shape.num_topk,
                                .num_max_tokens_per_rank = bucket, .expert_alignment = 1,
                                .receive_sources = 0, .send_offset = send_offset(bucket), .streams = streams,
                                .x = x, .topk_idx = topk_idx, .sf = packs, .topk_weights = topk_weights,
                                .do_handle_copy = do_handle_copy, .do_expand = do_expand});
    return {std::move(std::get<4>(result)), std::move(std::get<5>(result))};
}

DispatchOutput AFDBuffer::dispatch_recv(bool do_cpu_sync, bool do_expand, int bucket,
                                        int expert_alignment, const OptionalTensor& cumulative_local_expert_recv_stats,
                                        bool do_zero_padding, bool use_tma_aligned_col_major_sf, const StreamOptions& streams) const {
    require_role(AFDRole::FFN);
    const auto& topo = active_rank_topology();
    const int sources = topo.num_active_scaleout_ranks() * topo.num_active_scaleup_ranks() - topo.num_ffn_ranks();
    return run_dispatch({.direction = adaptive::kRecv, .layout = options.layout, .num_topk = config.shape.num_topk,
                         .num_max_tokens_per_rank = bucket, .expert_alignment = expert_alignment,
                         .receive_sources = sources, .send_offset = send_offset(bucket), .streams = streams,
                         .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats,
                         .with_weights = with_weights, .do_cpu_sync = do_cpu_sync, .do_expand = do_expand,
                         .do_zero_padding = do_zero_padding, .use_tma_aligned_col_major_sf = use_tma_aligned_col_major_sf});
}

OptionalEvent AFDBuffer::combine_send(const torch::Tensor& x, const torch::Tensor& src_metadata, const torch::Tensor& psum,
                                      const torch::Tensor& forward, const torch::Tensor& linked_list,
                                      bool recv_count_is_exact, int bucket, const StreamOptions& streams, bool expanded) const {
    require_role(AFDRole::FFN);
    auto result = run_combine({.direction = adaptive::kSend, .hidden = config.shape.hidden, .num_topk = config.shape.num_topk,
                               .num_max_tokens_per_rank = bucket, .send_offset = send_offset(bucket), .streams = streams,
                               .x = x, .src_metadata = src_metadata, .psum_num_recv_tokens_per_scaleup_rank = psum,
                               .token_metadata_at_forward = forward, .channel_linked_list = linked_list,
                               .recv_count_is_exact = recv_count_is_exact, .use_expanded_layout = expanded});
    return std::move(std::get<1>(result));
}

CombineOutput AFDBuffer::combine_recv(const torch::Tensor& topk_idx, const torch::Tensor& psum, const torch::Tensor& forward,
                                      const torch::Tensor& linked_list, int bucket, bool expanded,
                                      const OptionalTensor& bias_0, const OptionalTensor& bias_1, const StreamOptions& streams,
                                      const OptionalTensor& out) const {
    require_role(AFDRole::Attention);
    return run_combine({.direction = adaptive::kRecv, .hidden = config.shape.hidden, .num_topk = config.shape.num_topk,
                        .num_max_tokens_per_rank = bucket, .send_offset = send_offset(bucket), .streams = streams,
                        .combined_topk_idx = topk_idx, .psum_num_recv_tokens_per_scaleup_rank = psum,
                        .token_metadata_at_forward = forward, .channel_linked_list = linked_list,
                        .bias_0 = bias_0, .bias_1 = bias_1, .out = out, .recv_count_is_exact = true, .use_expanded_layout = expanded});
}

}  // namespace nixl::runtime::ep::elastic
