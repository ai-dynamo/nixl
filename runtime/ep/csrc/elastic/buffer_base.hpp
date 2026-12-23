// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>
#include <torch/python.h>
#include <c10/cuda/CUDAGuard.h>

#include <nixl_ep_v2/common/topology.cuh>

#include "../kernels/backend/nixl.hpp"
#include "../utils/event.hpp"

namespace nixl::runtime::ep::elastic {

// The same capacity descriptor is used for construction and allocation hints.
struct BufferShape {
    int max_num_scaleout_ranks, max_num_scaleup_ranks;
    int num_max_tokens_per_rank, hidden, num_topk;
    bool allow_multiple_reduction;
};

struct BufferConfig {
    BufferShape shape;
    int world_rank, num_experts_per_rank, num_launch_sms, num_nixl_channels;
    std::string agent_name_prefix;
    bool prefer_overlap_with_compute, explicitly_destroy;
    int num_cpu_timeout_secs, num_gpu_timeout_secs;
};

using OptionalTensor = std::optional<torch::Tensor>;
using OptionalEvent = std::optional<EventHandle>;

struct StreamOptions {
    OptionalEvent previous_event, previous_event_before_epilogue;
    bool async_with_compute_stream, allocate_on_comm_stream;
};

// EPHandle fields in Python constructor order, after expand, alignment and bucket.
using HandleFields = std::tuple<torch::Tensor, int, std::vector<int>, torch::Tensor, torch::Tensor,
                                torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;
using DispatchOutput = std::tuple<torch::Tensor, OptionalTensor, OptionalTensor, OptionalTensor,
                                  HandleFields, OptionalEvent>;
using CombineOutput = std::tuple<torch::Tensor, OptionalEvent>;

class BufferBase {
public:
    BufferBase(const BufferBase&) = delete;
    BufferBase& operator=(const BufferBase&) = delete;
    virtual ~BufferBase() noexcept;

    using peer_info_t = std::tuple<uint64_t, int, int, uint64_t>;

    int64_t get_num_bytes() const { return num_bytes; }
    void destroy() noexcept;
    torch::Stream get_comm_stream() const;
    int get_mode() const;
    std::vector<int> get_active_ranks() const;
    std::vector<int> get_rank_mapping() const;
    std::tuple<uint32_t, std::vector<uint64_t>> get_topology_masks() const;

    std::string get_local_agent_name() const;
    std::string get_local_metadata() const;
    peer_info_t get_local_peer_info() const;
    void connect_ranks(const std::vector<int>& world_ranks, const std::vector<std::string>& remote_agent_names,
                       const std::vector<peer_info_t>& peer_infos, const std::vector<int>& world_to_slot,
                       const std::vector<std::string>& remote_metadata, const std::string& connection_id,
                       const std::vector<std::string>& remote_connection_ids);

    std::vector<int> get_connected_ranks() const;

    // One isolated pair or graph replay between reads; synchronization and reset are diagnostic-only.
    std::tuple<torch::Tensor, std::vector<std::string>> read_profile() const;

    void barrier(bool use_comm_stream, bool with_cpu_sync) const;

protected:
    static constexpr int64_t kNumAlignmentBytes = 2097152;
    static int64_t workspace_bytes();
    BufferBase(const BufferConfig& config, int64_t num_bytes, int64_t min_peer_region_bytes);

    const BufferConfig config;
    const int max_num_ranks;
    void* buffer_ptr;

    // Derived classes populate the first routing row between preparation and publication.
    topology::EPTopology prepare_topology(int mode, uint32_t scaleout_mask,
                                          const std::vector<uint64_t>& scaleup_mask_words);
    void finish_initialization(const topology::EPTopology& initial);
    void commit_topology(const topology::EPTopology& next, const std::vector<int>& disconnect_ranks);
    bool retire_inactive_peers(const std::vector<int>& disconnect_ranks);
    const std::vector<int>& world_to_slot() const { return nixl_context->get_world_to_slot(); }
    int* routing_row() { return prepared_rank_maps.data(); }
    const int* device_routing_row() const { return rank_mapping_tensor.data_ptr<int>(); }
    const topology::EPTopology& active_rank_topology() const;

    // Raw layout components. The concrete buffer decides which areas overlap or are omitted.
    struct LayoutBytes {
        int64_t scaleup_recv, scaleout_recv, scaleout_send;
    };
    static LayoutBytes dispatch_bytes(const BufferShape& shape, int num_hidden_bytes, int num_sf_packs);
    static LayoutBytes combine_bytes(const BufferShape& shape);
    static int get_max_num_fp8_sf_packs(int hidden);
    static void validate_shape(const BufferShape& shape);
    BufferShape exchange_shape(int bucket, int hidden, int topk) const;

    struct DispatchLayout {
        torch::ScalarType dtype;
        int cols;
        std::optional<torch::ScalarType> scale_dtype;
        int num_sf_packs;
        int hidden() const { return dtype == torch::kByte ? 2 * cols : cols; }
        int hidden_bytes() const { return cols * static_cast<int>(c10::elementSize(dtype)); }
    };
    int channels_per_sm(const DispatchLayout& layout, int topk) const;

    struct DispatchRequest {
        adaptive::Direction direction;
        DispatchLayout layout;
        int num_topk, num_max_tokens_per_rank, expert_alignment;
        int receive_sources;
        int64_t send_offset;
        StreamOptions streams;
        torch::Tensor x, topk_idx;  // Undefined on receive-only ranks.
        OptionalTensor sf, topk_weights, cumulative_local_expert_recv_stats;
        bool with_weights = false;
        bool do_handle_copy = false, do_cpu_sync = false, do_expand = false, do_zero_padding = false;
        bool use_tma_aligned_col_major_sf = false;
        bool needs_batch_vote = false;
        void* zero_copy_slot = nullptr;
        int64_t zero_copy_slot_bytes = 0;
    };

    struct CombineRequest {
        adaptive::Direction direction;
        int hidden, num_topk, num_max_tokens_per_rank;
        int64_t send_offset;
        StreamOptions streams;
        torch::Tensor x, src_metadata;  // Undefined on receive-only ranks.
        torch::Tensor combined_topk_idx;  // Undefined on send-only ranks.
        torch::Tensor psum_num_recv_tokens_per_scaleup_rank, token_metadata_at_forward, channel_linked_list;
        OptionalTensor bias_0, bias_1, out;
        bool recv_count_is_exact, use_expanded_layout;
        bool needs_batch_vote = false;
        void* small_combine_buffer = nullptr;
    };

    DispatchOutput run_dispatch(const DispatchRequest& request) const;
    CombineOutput run_combine(const CombineRequest& request) const;

private:
    const topology::EPTopology* get_topology_ptr() const;
    void publish_topology(const topology::EPTopology& next, const at::cuda::CUDAStream& stream);
    torch::cuda::CUDAStream stream_control_prologue(const std::optional<EventHandle>& previous_event,
                                                    bool allocate_on_comm_stream,
                                                    c10::cuda::OptionalCUDAStreamGuard& stream_guard) const;

    void stream_control_before_epilogue(const std::optional<EventHandle>& previous_event_before_epilogue) const;

    std::optional<EventHandle> stream_control_epilogue(const std::vector<std::optional<torch::Tensor>>& tensors,
                                                       const at::cuda::CUDAStream& compute_stream,
                                                       bool allocate_on_comm_stream,
                                                       bool async_with_compute_stream) const;

    const int64_t num_bytes;
    bool initialized = false;
    bool destroyed = false;
    void* workspace;
    void* host_workspace = nullptr;
    torch::Tensor profile_storage, token_result_imm_completions;
    at::cuda::CUDAStream comm_stream;
    int64_t num_gpu_timeout_cycles;
    std::shared_ptr<nixl::NIXLEPContext> nixl_context;

    // Adaptive kernels: device-side topology descriptor (+ host mirror)
    torch::Tensor topology_tensor, rank_mapping_tensor, completion_usage_tensor;
    std::vector<int> prepared_rank_maps, committed_rank_maps;  // EP or AFD routing followed by slot-to-world
    topology::EPTopology topology_host;
};

void register_jit_apis(pybind11::module_& m);

}  // namespace nixl::runtime::ep::elastic
