// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "elastic_buffer.hpp"

#include <algorithm>
#include <nixl_ep_v2/common/layout.cuh>

#include "utils.hpp"

namespace nixl::runtime::ep::elastic {

static const BufferConfig& validate_expert_capacity(const BufferConfig& config) {
    // Regular EP can activate any declared rank, including currently inactive ones.
    const auto& shape = config.shape;
    const int64_t ranks = int64_t{shape.max_num_scaleout_ranks} * shape.max_num_scaleup_ranks;
    EP_HOST_ASSERT(ranks * config.num_experts_per_rank <= layout::WorkspaceLayout::kNumMaxExperts and
                   "The declared maximum world's physical expert slots exceed workspace capacity");
    return config;
}

ElasticBuffer::ElasticBuffer(const BufferConfig& config, bool use_fp8_dispatch, int num_zero_copy_slots):
    ElasticBuffer(config, use_fp8_dispatch, calculate_allocation(config.shape, use_fp8_dispatch, num_zero_copy_slots)) {}

ElasticBuffer::ElasticBuffer(const BufferConfig& config, bool use_fp8_dispatch, Allocation allocation):
    BufferBase(validate_expert_capacity(config), allocation.total_bytes(), 0), use_fp8_dispatch(use_fp8_dispatch), allocation(allocation) {
    auto initial = prepare_topology(topology::kModeDirect, 1u, {1});
    prepare_routing(initial);
    finish_initialization(initial);
}

void ElasticBuffer::prepare_routing(topology::EPTopology& next) {
    next.world_to_slot = device_routing_row();
    next.num_world_ranks = max_num_ranks;
    std::copy(world_to_slot().begin(), world_to_slot().end(), routing_row());
}

void ElasticBuffer::update_topology_masks(int mode, uint32_t scaleout_mask, const std::vector<uint64_t>& scaleup_mask_words,
                                          const std::vector<int>& disconnect_ranks) {
    if (retire_inactive_peers(disconnect_ranks))
        return;
    auto next = prepare_topology(mode, scaleout_mask, scaleup_mask_words);
    prepare_routing(next);
    commit_topology(next, disconnect_ranks);
}

int64_t ElasticBuffer::Allocation::total_bytes() const {
    return arena_bytes() + math::align(zero_copy_slot_bytes * num_zero_copy_slots, kNumAlignmentBytes);
}

std::pair<int64_t, int64_t> ElasticBuffer::arena_bytes(const BufferShape& shape, bool fp8) {
    const auto dispatch = dispatch_bytes(shape, shape.hidden * (fp8 ? 1 : 2), fp8 ? get_max_num_fp8_sf_packs(shape.hidden) : 0);
    const auto combine = combine_bytes(shape);
    const auto recv = std::max(dispatch.scaleup_recv + dispatch.scaleout_recv, combine.scaleup_recv + combine.scaleout_recv);
    const auto send = std::max(dispatch.scaleout_send, combine.scaleout_send);
    return {recv + send, send};
}

int64_t ElasticBuffer::direct_combine_bytes(BufferShape shape) {
    if (shape.max_num_scaleout_ranks != 1)
        return 0;
    shape.num_max_tokens_per_rank = std::min(shape.num_max_tokens_per_rank, adaptive::kNumMaxSeparateCombineTokens);
    return combine_bytes(shape).scaleup_recv;
}

int64_t ElasticBuffer::zero_copy_slot_bytes(const BufferShape& shape, bool fp8) {
    if (shape.num_max_tokens_per_rank <= kNumZeroCopyThreshold)
        return 0;
    const int64_t rows = static_cast<int64_t>(shape.num_max_tokens_per_rank) * shape.max_num_scaleout_ranks * shape.max_num_scaleup_ranks;
    const int hidden = shape.hidden, topk = shape.num_topk;
    if (fp8)
        return layout::ZeroCopyLayout(rows, hidden, get_max_num_fp8_sf_packs(hidden), topk).get_num_bytes();
    // BF16 capacity also accepts quantized rows whose activation and scale bytes together fit BF16.
    return std::max(layout::ZeroCopyLayout(rows, hidden * 2, 0, topk).get_num_bytes(),
                    layout::ZeroCopyLayout(rows, hidden, hidden / sizeof(sf_pack_t), topk).get_num_bytes());
}

ElasticBuffer::Allocation ElasticBuffer::calculate_allocation(const BufferShape& shape, bool fp8, int slots) {
    validate_shape(shape);
    EP_HOST_ASSERT(slots >= 0);
    return {math::align(arena_bytes(shape, fp8).first, kNumAlignmentBytes),
            math::align(direct_combine_bytes(shape), kNumAlignmentBytes), zero_copy_slot_bytes(shape, fp8), slots};
}

int64_t ElasticBuffer::get_buffer_size_hint(const BufferShape& shape, bool use_fp8_dispatch, int num_zero_copy_slots) {
    return calculate_allocation(shape, use_fp8_dispatch, num_zero_copy_slots).total_bytes();
}

int64_t ElasticBuffer::send_offset(const BufferShape& shape) const {
    const auto [required, send] = arena_bytes(shape, use_fp8_dispatch);
    EP_HOST_ASSERT(required <= allocation.shared_bytes and "Exchange requires more than the reserved shared buffer capacity");
    return allocation.shared_bytes - send;
}

void* ElasticBuffer::small_combine_buffer(const BufferShape& shape) const {
    // Hybrid capacity reserves at least two domains' scale-up rows. Direct dispatch fits in the first half.
    if (shape.max_num_scaleout_ranks > 1)
        return math::advance_ptr(buffer_ptr, allocation.arena_bytes() / 2);
    if (allocation.direct_combine_bytes == 0 or direct_combine_bytes(shape) > allocation.direct_combine_bytes)
        return nullptr;
    return math::advance_ptr(buffer_ptr, allocation.shared_bytes);
}

bool ElasticBuffer::needs_batch_vote(int bucket) const {
    return config.shape.max_num_scaleout_ranks == 1 and bucket > adaptive::kNumMaxSeparateCombineTokens;
}

DispatchOutput ElasticBuffer::dispatch(const torch::Tensor& x, const OptionalTensor& sf, const torch::Tensor& topk_idx,
                                       const OptionalTensor& topk_weights, const OptionalTensor& cumulative_local_expert_recv_stats,
                                       int bucket, int expert_alignment, const StreamOptions& streams,
                                       bool do_handle_copy, bool do_cpu_sync, bool do_expand, bool do_zero_padding,
                                       bool use_tma_aligned_col_major_sf, bool allow_zero_copy, int zero_copy_slot) const {
    const auto [tokens, cols] = get_shape<2>(x);
    const int topk = std::get<1>(get_shape<2>(topk_idx));
    const int packs = sf ? std::get<1>(get_shape<2>(*sf)) : 0;
    const DispatchLayout layout{x.scalar_type(), cols, sf ? std::optional(sf->scalar_type()) : std::nullopt, packs};
    const int hidden = layout.hidden();
    if (x.scalar_type() == torch::kByte) {
        EP_HOST_ASSERT(sf and hidden % 64 == 0 and "NVFP4 requires packed uint8 codes and block scales, with logical hidden divisible by 64");
        EP_HOST_ASSERT(sf->scalar_type() == torch::kInt and packs == hidden / 64 and sf->is_contiguous() and
                       "NVFP4 block scales require contiguous int32 packs of shape [tokens, hidden / 64]");
    }
    EP_HOST_ASSERT((not use_fp8_dispatch or x.element_size() == sizeof(__nv_fp8_e4m3)) and
                   "An FP8-capacity buffer requires one-byte dispatch activations; construct with use_fp8_dispatch=False for BF16");
    EP_HOST_ASSERT((use_fp8_dispatch ? packs <= get_max_num_fp8_sf_packs(hidden) : packs * sizeof(sf_pack_t) <= hidden) and
                   "Too many dispatch SF packs for the selected capacity; use at most ceil(hidden / 32) packs for an FP8-capacity buffer");
    EP_HOST_ASSERT((x.element_size() == 1 or (x.element_size() == sizeof(nv_bfloat16) and packs == 0)) and
                   "Dispatch requires one-byte activations with optional SF, or two-byte activations without SF");
    EP_HOST_ASSERT(zero_copy_slot >= 0 and (zero_copy_slot == 0 or zero_copy_slot < allocation.num_zero_copy_slots) and
                   "zero_copy_slot must select a reserved output slot");

    void* slot = nullptr;
    if (allow_zero_copy and allocation.num_zero_copy_slots > 0 and tokens > kNumZeroCopyThreshold and
        not do_expand and expert_alignment == 1 and not use_tma_aligned_col_major_sf)
        slot = math::advance_ptr(buffer_ptr, allocation.arena_bytes() + zero_copy_slot * allocation.zero_copy_slot_bytes);

    return run_dispatch({.direction = adaptive::kFused, .layout = layout, .num_topk = topk,
                         .num_max_tokens_per_rank = bucket, .expert_alignment = expert_alignment,
                         .receive_sources = max_num_ranks, .send_offset = send_offset(exchange_shape(bucket, hidden, topk)),
                         .streams = streams, .x = x, .topk_idx = topk_idx, .sf = sf, .topk_weights = topk_weights,
                         .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats,
                         .with_weights = topk_weights.has_value(), .do_handle_copy = do_handle_copy,
                         .do_cpu_sync = do_cpu_sync, .do_expand = do_expand, .do_zero_padding = do_zero_padding,
                         .use_tma_aligned_col_major_sf = use_tma_aligned_col_major_sf,
                         .needs_batch_vote = needs_batch_vote(bucket), .zero_copy_slot = slot,
                         .zero_copy_slot_bytes = allocation.zero_copy_slot_bytes});
}

CombineOutput ElasticBuffer::combine(const torch::Tensor& x, const OptionalTensor& bias_0, const OptionalTensor& bias_1,
                                     const torch::Tensor& src_metadata, const torch::Tensor& combined_topk_idx,
                                     const torch::Tensor& psum, const torch::Tensor& forward, const torch::Tensor& linked_list,
                                     bool recv_count_is_exact, int bucket, const StreamOptions& streams, bool expanded,
                                     const OptionalTensor& out) const {
    const auto shape = exchange_shape(bucket, std::get<1>(get_shape<2>(x)), std::get<1>(get_shape<2>(combined_topk_idx)));
    return run_combine({.direction = adaptive::kFused, .hidden = shape.hidden, .num_topk = shape.num_topk,
                        .num_max_tokens_per_rank = bucket, .send_offset = send_offset(shape), .streams = streams,
                        .x = x, .src_metadata = src_metadata, .combined_topk_idx = combined_topk_idx,
                        .psum_num_recv_tokens_per_scaleup_rank = psum, .token_metadata_at_forward = forward,
                        .channel_linked_list = linked_list, .bias_0 = bias_0, .bias_1 = bias_1, .out = out,
                        .recv_count_is_exact = recv_count_is_exact, .use_expanded_layout = expanded,
                        .needs_batch_vote = needs_batch_vote(bucket), .small_combine_buffer = small_combine_buffer(shape)});
}

}  // namespace nixl::runtime::ep::elastic
