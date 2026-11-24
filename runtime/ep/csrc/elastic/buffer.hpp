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

enum class BufferRole { Regular, Attention, FFN };

class buffer {
public:
    // `(region base, device, world rank, registered bytes)`
    using peer_info_t = std::tuple<uint64_t, int, int, uint64_t>;

    buffer(bool allow_multiple_reduction,
           bool use_fp8_dispatch,
           bool prefer_overlap_with_compute,
           int num_cpu_timeout_secs, int num_gpu_timeout_secs,
           bool explicitly_destroy,
           int max_num_scaleout_ranks, int max_num_scaleup_ranks,
           int world_rank,
           int num_nixl_channels, int max_signals_per_channel, const std::string& agent_name_prefix,
           int num_experts_per_rank, int num_launch_sms,
           int num_max_tokens_per_rank, int hidden, int num_topk,
           int num_zero_copy_slots, BufferRole role, int max_attention_ranks, int max_ffn_ranks);

    ~buffer() noexcept;

    void destroy() noexcept;

    torch::Stream get_comm_stream() const;

    // ---- Topology descriptor (`EPTopology`) ----
    // Validate the new world before activating prepared views and publishing it to the device.

    // Python-facing: the position mask as 64-bit words, least significant first (missing words are zero)
    void update_topology_masks(int mode, uint32_t scaleout_mask, const std::vector<uint64_t>& scaleup_mask_words,
                               const std::vector<int> &disconnect_ranks,
                               const std::vector<int> &attention_ranks,
                               const std::vector<int> &ffn_ranks);

    int get_mode() const;

    const topology::EPTopology* get_topology_ptr() const;

    std::vector<int> get_active_ranks() const;

    std::vector<int> get_rank_mapping() const;

    // The masks of the active domains and positions of the committed topology descriptor (`EPTopology`), the position mask as its 64-bit words
    std::tuple<uint32_t, std::vector<uint64_t>> get_topology_masks() const;

    // ---- Peers ----
    // Join: `connect_ranks`, then `set_active_ranks`. Leave: `disconnect_ranks` excludes and retires peers.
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

    torch::cuda::CUDAStream stream_control_prologue(const std::optional<EventHandle>& previous_event,
                                                    bool allocate_on_comm_stream,
                                                    c10::cuda::OptionalCUDAStreamGuard& stream_guard) const;

    void stream_control_before_epilogue(const std::optional<EventHandle>& previous_event_before_epilogue) const;

    std::optional<EventHandle> stream_control_epilogue(const std::vector<std::optional<torch::Tensor>>& tensors,
                                                       const at::cuda::CUDAStream& compute_stream,
                                                       bool allocate_on_comm_stream,
                                                       bool async_with_compute_stream) const;

    static std::tuple<int64_t, int64_t> get_dispatch_buffer_size(int num_max_tokens_per_rank,
                                            int num_hidden_bytes, int num_sf_packs, int num_topk,
                                            int num_scaleout_ranks, int num_scaleup_ranks);

    static std::tuple<int64_t, int64_t> get_combine_buffer_size(int num_max_tokens_per_rank, int hidden, int num_topk,
                                           int num_scaleout_ranks, int num_scaleup_ranks,
                                           bool allow_multiple_reduction);

    static int get_max_num_fp8_sf_packs(int hidden);

    // Dispatch and combine share RECEIVE at the start and SEND at the end, each sized for the larger requirement.
    // A declared one-domain maximum also reserves a compact buffer for small combine calls.
    static std::tuple<int64_t, int64_t> get_buffer_arena_sizes(int num_max_tokens_per_rank, int hidden, int num_topk,
                                                               bool allow_multiple_reduction, bool use_fp8_dispatch,
                                                               int num_scaleout_ranks, int num_scaleup_ranks,
                                                               BufferRole role, int max_attention_ranks, int max_ffn_ranks);

    int64_t get_send_buffer_offset(int num_max_tokens_per_rank, int hidden, int num_topk) const;

    static int64_t get_direct_combine_bytes(int num_max_tokens_per_rank, int hidden, int num_topk,
                                            int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                            bool allow_multiple_reduction, BufferRole role);
    void* get_small_combine_buffer(int num_max_tokens_per_rank, int hidden, int num_topk) const;

    static int64_t get_zero_copy_slot_bytes(int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                           int num_max_tokens_per_rank, int hidden, int num_topk,
                                           bool use_fp8_dispatch, BufferRole role);

    // Includes the output slots; the committed extent's communication sub-layouts are prefixes of the maximum ones.
    static int64_t calculate_buffer_size(int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                         int num_max_tokens_per_rank, int hidden,
                                         int num_topk,
                                         bool use_fp8_dispatch,
                                         bool allow_multiple_reduction, int num_zero_copy_slots,
                                         BufferRole role = BufferRole::Regular,
                                         std::optional<int> max_attention_ranks = std::nullopt,
                                         std::optional<int> max_ffn_ranks = std::nullopt);

    int64_t get_num_bytes() const;

    std::tuple<torch::Tensor, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               int,
               std::vector<int>,
               torch::Tensor, torch::Tensor, torch::Tensor,
               torch::Tensor,
               torch::Tensor, torch::Tensor,
               std::optional<EventHandle>>
    dispatch(const torch::Tensor& x,
             const std::optional<torch::Tensor>& sf,
             const torch::Tensor& topk_idx,
             const std::optional<torch::Tensor>& topk_weights,
             const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
             int num_max_tokens_per_rank,
             int expert_alignment,
             const std::optional<EventHandle>& previous_event,
             const std::optional<EventHandle>& previous_event_before_epilogue,
             bool async_with_compute_stream,
             bool allocate_on_comm_stream,
             bool do_handle_copy, bool do_cpu_sync,
             bool do_expand, bool do_zero_padding,
             bool use_tma_aligned_col_major_sf,
             bool allow_zero_copy,
             int zero_copy_slot) const;

    std::tuple<torch::Tensor, std::optional<EventHandle>>
    combine(const torch::Tensor& x,
            const std::optional<torch::Tensor>& bias_0,
            const std::optional<torch::Tensor>& bias_1,
            const torch::Tensor& src_metadata,
            const torch::Tensor& combined_topk_idx,
            const torch::Tensor& psum_num_recv_tokens_per_scaleup_rank,
            const torch::Tensor& token_metadata_at_forward,
            const torch::Tensor& channel_linked_list,
            bool recv_count_is_exact,
            int num_max_tokens_per_rank,
            const std::optional<EventHandle>& previous_event,
            const std::optional<EventHandle>& previous_event_before_epilogue,
            bool async_with_compute_stream,
            bool allocate_on_comm_stream,
            bool use_expanded_layout) const;

    // The 2 MB unit of the workspace, the GPU buffer and `calculate_buffer_size`
    static constexpr int64_t kNumAlignmentBytes = 2097152;
    static constexpr int kNumZeroCopyThreshold = 1024;

private:
    struct BufferSizes {
        int64_t shared_bytes;
        int64_t direct_combine_bytes;
        int64_t zero_copy_slot_bytes;
        int num_zero_copy_slots;

        int64_t arena_bytes() const { return shared_bytes + direct_combine_bytes; }
        int64_t zero_copy_bytes() const;
        int64_t total_bytes() const { return arena_bytes() + zero_copy_bytes(); }
    };

    static BufferSizes calculate_buffer_sizes(int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                               int num_max_tokens_per_rank, int hidden, int num_topk,
                                               bool use_fp8_dispatch, bool allow_multiple_reduction,
                                               int num_zero_copy_slots, BufferRole role = BufferRole::Regular,
                                               std::optional<int> max_attention_ranks = std::nullopt,
                                               std::optional<int> max_ffn_ranks = std::nullopt);

    topology::EPTopology make_topology(int mode, uint32_t scaleout_mask, const topology::ScaleupMask& scaleup_mask) const;

    topology::AFDTopology
    make_afd_topology(const topology::EPTopology &next,
                      const std::vector<int> &attention_ranks,
                      const std::vector<int> &ffn_ranks) const;

    void publish_topology(const topology::EPTopology& next, const at::cuda::CUDAStream& stream);

    // The committed topology descriptor of an active rank: `dispatch` / `combine` refuse a rank outside the committed world
    const topology::EPTopology& active_rank_topology() const;

    // Registered region: [workspace][communication buffer, including optional direct combine tail][zero-copy output slots].
    BufferSizes buffer_sizes{};
    void* buffer_ptr;
    uint8_t* zero_copy_base = nullptr;
    const int zero_copy_num_max_tokens;

    // Destructor settings
    bool explicitly_destroy;
    bool destroyed = false;

    // Workspace
    // Control words reset at rest except combine readiness; barrier counters retain their epochs.
    void *workspace;
    void* host_workspace;
    torch::Tensor profile_storage;

    // CUDA streams
    at::cuda::CUDAStream comm_stream;

    // Whether to allow multiple reductions
    bool allow_multiple_reduction;

    // Fixed dispatch capacity; both operations derive their source arena offsets from it.
    const bool use_fp8_dispatch;

    // Whether to prefer overlapping communication with compute
    bool prefer_overlap_with_compute;

    // Timeout settings
    int num_cpu_timeout_secs;
    int64_t num_gpu_timeout_cycles;

    // The transport: this rank's NIXL agent, its registered region (workspace + GPU buffer) and the peers' views
    std::shared_ptr<nixl::NIXLEPContext> nixl_context;

    // Capacity bounds; caller-assigned world ranks are independent of topology coordinates.
    int max_num_scaleout_ranks = 0, max_num_scaleup_ranks = 0, max_num_ranks = 0;
    // Physical routing slots per rank; independent of the model's logical expert count.
    int num_experts_per_rank = 0;
    // Fixed number of participating main-kernel blocks for this buffer.
    const int num_launch_sms;
    const int configured_hidden, configured_topk;
    const BufferRole role;
    const int max_attention_ranks, max_ffn_ranks;
    torch::Tensor afd_topology_tensor;
    topology::AFDTopology afd_topology_host{};
    // Adaptive kernels: device-side topology descriptor (+ host mirror)
    torch::Tensor topology_tensor, rank_mapping_tensor, completion_usage_tensor;
    std::vector<int> committed_rank_maps;  // world-to-slot followed by slot-to-world
    topology::EPTopology topology_host;
};

void register_apis(pybind11::module_& m);

}  // namespace nixl::runtime::ep::elastic
