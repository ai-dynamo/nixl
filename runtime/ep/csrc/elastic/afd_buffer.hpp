// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include "buffer_base.hpp"

namespace nixl::runtime::ep::elastic {

enum class AFDRole { Attention, FFN };

class AFDBuffer final : public BufferBase {
public:
    AFDBuffer(const BufferConfig& config, AFDRole role, const std::string& dispatch_format,
              int max_attention_ranks, int max_ffn_ranks);
    static int64_t get_buffer_size_hint(const BufferShape& shape, AFDRole role, const std::string& dispatch_format,
                                        int max_attention_ranks, int max_ffn_ranks);
    // Only activation commits a nonempty FFN roster.
    bool is_activated() const { return active_rank_topology().num_ffn_ranks() > 0; }
    int get_afd_dispatch_channels() const;
    void update_topology_masks(int mode, uint32_t scaleout_mask, const std::vector<uint64_t>& scaleup_mask_words,
                               const std::vector<int>& disconnect_ranks, const std::vector<int>& attention_ranks,
                               const std::vector<int>& ffn_ranks);

    std::tuple<HandleFields, OptionalEvent>
    dispatch_send(const torch::Tensor& x, const OptionalTensor& sf, const torch::Tensor& topk_idx,
                  const OptionalTensor& topk_weights, int bucket, int expert_alignment,
                  bool do_expand, bool do_handle_copy, const StreamOptions& streams) const;
    DispatchOutput dispatch_recv(bool with_weights, bool do_cpu_sync, bool do_expand, int bucket,
                                 int expert_alignment, const OptionalTensor& cumulative_local_expert_recv_stats,
                                 bool do_zero_padding, bool use_tma_aligned_col_major_sf, const StreamOptions& streams) const;
    OptionalEvent combine_send(const torch::Tensor& x, const torch::Tensor& src_metadata, const torch::Tensor& psum,
                               const torch::Tensor& forward, const torch::Tensor& linked_list,
                               bool recv_count_is_exact, int bucket, const StreamOptions& streams, bool expanded) const;
    CombineOutput combine_recv(const torch::Tensor& topk_idx, const torch::Tensor& psum, const torch::Tensor& forward,
                               const torch::Tensor& linked_list, int bucket, bool expanded,
                               const OptionalTensor& bias_0, const OptionalTensor& bias_1, const StreamOptions& streams,
                               const OptionalTensor& out) const;

private:
    struct Options {
        AFDRole role;
        DispatchLayout layout;
        int max_attention_ranks, max_ffn_ranks;
    };
    struct Arena {
        int64_t shared_bytes, dispatch_send_bytes, combine_send_bytes;
    };
    const Options options;

    AFDBuffer(const BufferConfig& config, Options options);
    static Options resolve_options(const BufferShape& shape, AFDRole role, const std::string& dispatch_format,
                                   int max_attention_ranks, int max_ffn_ranks);
    static Arena calculate_arena(BufferShape shape, const Options& options);
    int64_t send_offset(int bucket, bool dispatch) const;
    void require_role(AFDRole expected) const;
    void prepare_routing(topology::EPTopology& next, const std::vector<int>& attention_ranks,
                         const std::vector<int>& ffn_ranks);
};

}  // namespace nixl::runtime::ep::elastic
