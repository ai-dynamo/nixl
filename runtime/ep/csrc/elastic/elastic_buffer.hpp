// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include "buffer_base.hpp"

namespace nixl::runtime::ep::elastic {

class ElasticBuffer final : public BufferBase {
public:
    ElasticBuffer(const BufferConfig& config, bool use_fp8_dispatch, int num_zero_copy_slots);
    static int64_t get_buffer_size_hint(const BufferShape& shape, bool use_fp8_dispatch, int num_zero_copy_slots);
    void update_topology_masks(int mode, uint32_t scaleout_mask, const std::vector<uint64_t>& scaleup_mask_words,
                               const std::vector<int>& disconnect_ranks);

    DispatchOutput dispatch(const torch::Tensor& x, const OptionalTensor& sf, const torch::Tensor& topk_idx,
                            const OptionalTensor& topk_weights, const OptionalTensor& cumulative_local_expert_recv_stats,
                            int bucket, int expert_alignment, const StreamOptions& streams,
                            bool do_handle_copy, bool do_cpu_sync, bool do_expand, bool do_zero_padding,
                            bool use_tma_aligned_col_major_sf, bool allow_zero_copy, int zero_copy_slot) const;

    CombineOutput combine(const torch::Tensor& x, const OptionalTensor& bias_0, const OptionalTensor& bias_1,
                          const torch::Tensor& src_metadata, const torch::Tensor& combined_topk_idx,
                          const torch::Tensor& psum, const torch::Tensor& forward, const torch::Tensor& linked_list,
                          bool recv_count_is_exact, int bucket, const StreamOptions& streams, bool expanded,
                          const OptionalTensor& out) const;

private:
    static constexpr int kNumZeroCopyThreshold = 1024;
    struct Allocation {
        int64_t shared_bytes, direct_combine_bytes, zero_copy_slot_bytes;
        int num_zero_copy_slots;
        int64_t arena_bytes() const { return shared_bytes + direct_combine_bytes; }
        int64_t total_bytes() const;
    };
    ElasticBuffer(const BufferConfig& config, bool use_fp8_dispatch, Allocation allocation);
    const bool use_fp8_dispatch;
    const Allocation allocation;

    void prepare_routing(topology::EPTopology& next);
    static Allocation calculate_allocation(const BufferShape& shape, bool fp8, int slots);
    static std::pair<int64_t, int64_t> arena_bytes(const BufferShape& shape, bool fp8);
    static int64_t direct_combine_bytes(BufferShape shape);
    static int64_t zero_copy_slot_bytes(const BufferShape& shape, bool fp8);
    int64_t send_offset(const BufferShape& shape) const;
    void* small_combine_buffer(const BufferShape& shape) const;
    bool needs_batch_vote(int bucket) const;
};

}  // namespace nixl::runtime::ep::elastic
