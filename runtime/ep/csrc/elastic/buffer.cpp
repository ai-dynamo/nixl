// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "buffer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/util/ScopeExit.h>
#include <absl/strings/str_format.h>

#include <nixl_ep_v2/common/compiled.cuh>
#include <nixl_ep_v2/common/layout.cuh>

#include "../jit/api.hpp"
#include "../kernels/elastic/api.hpp"
#include "../utils/cuda_cleanup.hpp"
#include "nixl_log.h"
#include "utils.hpp"

namespace nixl::runtime::ep::elastic {

using namespace adaptive;

buffer::buffer(bool allow_multiple_reduction,
               bool use_fp8_dispatch,
               bool prefer_overlap_with_compute,
               int num_cpu_timeout_secs, int num_gpu_timeout_secs,
               bool explicitly_destroy,
               int max_num_scaleout_ranks, int max_num_scaleup_ranks,
               int world_rank,
               int num_nixl_channels, int max_signals_per_channel, const std::string& agent_name_prefix,
               int num_experts_per_rank, int num_launch_sms,
               int num_max_tokens_per_rank, int hidden, int num_topk,
               int num_zero_copy_slots, BufferRole role, int max_attention_ranks, int max_ffn_ranks):
    zero_copy_num_max_tokens(num_max_tokens_per_rank),
    explicitly_destroy(explicitly_destroy),
    comm_stream(get_global_comm_stream()),
    allow_multiple_reduction(allow_multiple_reduction),
    use_fp8_dispatch(use_fp8_dispatch),
    prefer_overlap_with_compute(prefer_overlap_with_compute),
    max_num_scaleout_ranks(max_num_scaleout_ranks), max_num_scaleup_ranks(max_num_scaleup_ranks),
    num_experts_per_rank(num_experts_per_rank),
    num_launch_sms(num_launch_sms),
    configured_hidden(hidden), configured_topk(num_topk),
    role(role), max_attention_ranks(max_attention_ranks), max_ffn_ranks(max_ffn_ranks) {
    EP_HOST_ASSERT(2 <= num_launch_sms and num_launch_sms <= topology::kNumMaxLaunchSMs and num_launch_sms % 2 == 0 and
                   "`num_launch_sms` must be even, between 2 and 64");

    // Workspace is aligned to 2 MB so that it sits cleanly at the front of the symmetric memory
    const auto num_workspace_bytes = math::align<int64_t>(
        layout::WorkspaceLayout::get_num_bytes(), kNumAlignmentBytes);

    // Capacity and wire-format settings must match across peers.
    EP_HOST_ASSERT(0 < max_num_scaleout_ranks and max_num_scaleout_ranks <= topology::kNumMaxScaleoutRanksCap and
                   0 < max_num_scaleup_ranks and max_num_scaleup_ranks <= topology::kNumMaxScaleupRanksCap and "Bad declared maximum world");
    max_num_ranks = max_num_scaleout_ranks * max_num_scaleup_ranks;
    EP_HOST_ASSERT(0 <= world_rank and world_rank < max_num_ranks and
                   "World rank is outside the declared maximum world");

    // All declared slots must fit, including currently inactive ranks.
    EP_HOST_ASSERT(0 < num_experts_per_rank and
                   "The number of physical expert slots per rank must be positive");
    EP_HOST_ASSERT(static_cast<int64_t>(max_num_ranks) * num_experts_per_rank <= layout::WorkspaceLayout::kNumMaxExperts and
                   "The declared maximum world's physical expert slots exceed workspace capacity");

    EP_HOST_ASSERT(role == BufferRole::Regular or num_zero_copy_slots == 0);
    buffer_sizes = calculate_buffer_sizes(max_num_scaleout_ranks, max_num_scaleup_ranks,
                                          num_max_tokens_per_rank, hidden, num_topk,
                                          use_fp8_dispatch, allow_multiple_reduction,
                                          num_zero_copy_slots, role, max_attention_ranks, max_ffn_ranks);
    const auto num_bytes = get_num_bytes();
    EP_HOST_ASSERT(num_bytes > 0 and num_bytes % kNumAlignmentBytes == 0);
    EP_HOST_ASSERT(buffer_sizes.arena_bytes() > 0);
    NIXL_DEBUG << "Initializing NIXL runtime ep buffer with " << num_bytes << " bytes at world rank " << world_rank;

    // One symmetric region includes the output slots so peers can address them over NVLink.
    this->nixl_context = std::make_shared<nixl::NIXLEPContext>(
        agent_name_prefix + "_" + std::to_string(world_rank), world_rank, max_num_ranks,
                                              max_num_scaleup_ranks,
                                              num_workspace_bytes + num_bytes,
                                              num_nixl_channels,
                                              max_signals_per_channel,
                                              role != BufferRole::Regular ? num_workspace_bytes : 0);
    workspace = this->nixl_context->region_base();

    // Topology descriptor (`EPTopology`); Python derives its mode from the active domains.
    topology_tensor = torch::empty({static_cast<int64_t>(sizeof(topology::EPTopology))},
                                   torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA));

    if (max_num_scaleout_ranks > 1)
        completion_usage_tensor = torch::empty({max_num_ranks, num_nixl_channels, static_cast<int64_t>(sizeof(topology::CompletionUsageState))},
                                               topology_tensor.options());

    // Fixed device addresses let captured kernels use a newly activated rank mapping.
    rank_mapping_tensor = torch::empty({2, max_num_ranks}, torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA));
    committed_rank_maps.resize(2 * max_num_ranks, -1);

    // Timeout
    this->num_cpu_timeout_secs = num_cpu_timeout_secs;
    this->num_gpu_timeout_cycles = static_cast<int64_t>(num_gpu_timeout_secs);
    this->num_gpu_timeout_cycles *= jit::device_runtime->get_clock_rate();
    // Compile during setup so the first barrier never triggers compilation.
    build_barrier(max_num_scaleout_ranks == 1, max_num_scaleup_ranks, num_gpu_timeout_cycles);

    // Assign workspaces and buffers
    buffer_ptr = static_cast<uint8_t*>(workspace) + num_workspace_bytes;
    zero_copy_base = static_cast<uint8_t*>(buffer_ptr) + buffer_sizes.arena_bytes();
    CUDA_RUNTIME_CHECK(cudaMemset(workspace, 0, num_workspace_bytes));

    if (jit::Compiler::profiling_enabled()) {
        const auto workspace_layout = layout::WorkspaceLayout(workspace);
        const int num_blocks = std::max(num_launch_sms, jit::device_runtime->get_num_sms());
        const int num_warps = jit::device_runtime->get_max_warps_per_block();
        profile_storage = torch::empty({profile::kNumPhases, num_blocks, num_warps},
                                       torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
        CUDA_RUNTIME_CHECK(cudaMemset(profile_storage.data_ptr(), 0, profile_storage.nbytes()));
        const profile::Header profile_header{profile_storage.data_ptr<int64_t>(), num_blocks, num_warps};
        CUDA_RUNTIME_CHECK(cudaMemcpy(workspace_layout.get_profile_header(), &profile_header,
                                      sizeof(profile_header), cudaMemcpyHostToDevice));
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    }

    // Initial topology: this rank alone in direct mode.
    topology::ScaleupMask self = {};
    self.words[0] = 1;
    // No live topology exists yet: an upload failure unwinds the constructor's owned resources.
    publish_topology(make_topology(topology::kModeDirect, 1u, self),
                     at::cuda::getCurrentCUDAStream());

    // Allocate host workspaces
    CUDA_RUNTIME_CHECK(cudaMallocHost(&host_workspace, layout::WorkspaceLayout::kNumHostBytes, cudaHostAllocMapped));
    std::memset(host_workspace, 0, layout::WorkspaceLayout::kNumHostBytes);

    // Construction is local; callers connect peers and commit the active world explicitly.
}

buffer::~buffer() noexcept {
    if (not explicitly_destroy and not destroyed)
        destroy();

    if (not destroyed) {
        NIXL_WARN << "`destroy()` is not called before NIXL runtime ep buffer destruction, which can leak resources.";
    }
}

void buffer::destroy() noexcept {
    if (destroyed)
        return;

    // Finalization attempts local synchronization and every resource release, warning on failure.
    nixl_context->finalize();

    // Deallocate host workspaces
    warn_cuda_cleanup("free host workspace", cudaFreeHost(host_workspace));
    host_workspace = nullptr;
    profile_storage = torch::Tensor();
    completion_usage_tensor = torch::Tensor();

    // Cannot use anymore
    destroyed = true;
}

torch::Stream buffer::get_comm_stream() const {
    return comm_stream;
}

void buffer::update_topology_masks(int mode, uint32_t scaleout_mask, const std::vector<uint64_t>& scaleup_mask_words,
                                   const std::vector<int> &disconnect_ranks,
                                   const std::vector<int> &attention_ranks,
                                   const std::vector<int> &ffn_ranks) {
    EP_HOST_ASSERT(c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None and
                   "Topology updates must run outside CUDA-graph capture, between launches");
    EP_HOST_ASSERT(scaleup_mask_words.size() <= static_cast<size_t>(topology::kNumScaleupMaskWords) and
                   "The position mask exceeds `kNumMaxScaleupRanksCap` bits");
    topology::ScaleupMask scaleup_mask = {};
    for (size_t i = 0; i < scaleup_mask_words.size(); ++ i)
        scaleup_mask.words[i] = scaleup_mask_words[i];
    // The finalized role masks refer to the active transport slots.
    if (topology_host.afd) {
        EP_HOST_ASSERT(disconnect_ranks.empty() and mode == topology_host.mode and
                       scaleout_mask == topology_host.scaleout_mask and
                       std::equal(std::begin(scaleup_mask.words),
                                  std::end(scaleup_mask.words),
                                  std::begin(topology_host.scaleup_mask.words)) and
                       "AFD membership is fixed");
        return;
    }
    const bool inactive_retirement = not disconnect_ranks.empty() and not topology_host.is_active();
    auto next =
        inactive_retirement ? topology_host : make_topology(mode, scaleout_mask, scaleup_mask);
    if (next.is_active())
        for (const int wr: disconnect_ranks) {
            const int slot = 0 <= wr and wr < max_num_ranks ? nixl_context->get_world_to_slot()[wr] : -1;
            EP_HOST_ASSERT((slot < 0 or not next.is_active(slot / max_num_scaleup_ranks, slot % max_num_scaleup_ranks)) and
                           "Disconnecting peers must be excluded from the requested active topology");
        }
    topology::AFDTopology descriptor{};
    torch::Tensor device_descriptor;
    if (role != BufferRole::Regular) {
        descriptor = make_afd_topology(next, attention_ranks, ffn_ranks);
        device_descriptor =
            torch::empty({static_cast<int64_t>(sizeof(descriptor))}, topology_tensor.options());
        next.afd = static_cast<const topology::AFDTopology *>(device_descriptor.data_ptr());
    }
    const auto stream = at::cuda::getCurrentCUDAStream();
    // Activate prepared transport views before publishing the topology.
    if (disconnect_ranks.empty())
        nixl_context->commit(next, stream);
    else
        nixl_context->disconnect_ranks(disconnect_ranks, next, stream);

    if (inactive_retirement)
        return;

    // The descriptor may already have changed if the stream dependency fails; do not expose a stale host mirror.
    nixl::mutate_transport_or_abort(nixl_context->world_rank, "topology update", [&] {
        if (next.afd) {
            afd_topology_host = descriptor;
            afd_topology_tensor = std::move(device_descriptor);
            CUDA_RUNTIME_CHECK(cudaMemcpyAsync(afd_topology_tensor.data_ptr(),
                                               &afd_topology_host,
                                               sizeof(descriptor),
                                               cudaMemcpyHostToDevice,
                                               stream));
        }
        publish_topology(next, stream);
    });
}

topology::EPTopology buffer::make_topology(int mode, uint32_t scaleout_mask, const topology::ScaleupMask& scaleup_mask) const {
    EP_HOST_ASSERT(mode == topology::kModeDirect or mode == topology::kModeHybrid);
    EP_HOST_ASSERT((max_num_scaleout_ranks > 1 or mode == topology::kModeDirect) and
                   "A buffer with max_num_scaleout_ranks=1 reserves no scale-out storage; use direct mode");
    EP_HOST_ASSERT(scaleout_mask != 0 and scaleup_mask.popc() > 0 and "No rank is active");
    const int num_scaleout_ranks = 32 - __builtin_clz(scaleout_mask);
    const int num_scaleup_ranks = scaleup_mask.extent();
    EP_HOST_ASSERT(num_scaleout_ranks <= max_num_scaleout_ranks and num_scaleup_ranks <= max_num_scaleup_ranks and
                   "The world exceeds the declared maximum (`max_num_scaleout_ranks` / `max_num_scaleup_ranks`)");
    topology::EPTopology next{};
    next.mode = static_cast<topology::Mode>(mode);
    next.num_scaleout_ranks = num_scaleout_ranks;
    next.num_scaleup_ranks = num_scaleup_ranks;
    const auto& world_to_slot = nixl_context->get_world_to_slot();
    const int self_slot = world_to_slot[nixl_context->world_rank];
    next.scaleout_rank_idx = self_slot / max_num_scaleup_ranks;
    next.scaleup_rank_idx = self_slot % max_num_scaleup_ranks;
    next.num_world_ranks = max_num_ranks;
    next.world_to_slot = rank_mapping_tensor.data_ptr<int>();
    next.slot_to_world = rank_mapping_tensor.data_ptr<int>() + max_num_ranks;
    next.scaleout_mask = scaleout_mask;
    next.scaleup_mask = scaleup_mask;
    next.transport = nixl_context->get_device_context_ptr();
    next.completion_usage = completion_usage_tensor.defined() ?
        static_cast<topology::CompletionUsageState*>(completion_usage_tensor.data_ptr()) : nullptr;
    EP_HOST_ASSERT((mode == topology::kModeHybrid or next.num_active_scaleout_ranks() == 1) and
                   "Direct mode needs exactly one active NVLink domain");

    // An active rank requires every active peer in its logical membership; the transport chooses the endpoints.
    if (next.is_active()) {
        std::vector<int> slot_to_world(max_num_ranks, -1);
        for (int wr = 0; wr < max_num_ranks; ++ wr)
            if (world_to_slot[wr] >= 0)
                slot_to_world[world_to_slot[wr]] = wr;
        for (int d = 0; d < next.num_scaleout_ranks; ++ d) for (int k = 0; k < next.num_scaleup_ranks; ++ k) {
            const int wr = slot_to_world[d * max_num_scaleup_ranks + k];
            if (next.is_active(d, k) and (wr < 0 or not nixl_context->is_connected(wr)))
                EP_HOST_UNREACHABLE(absl::StrFormat("Rank %d requests domain %d, position %d without a connected peer: call `connect_ranks` first", nixl_context->world_rank, d, k));
        }
    }
    return next;
}

void buffer::publish_topology(const topology::EPTopology& next, const at::cuda::CUDAStream& stream) {
    // The caller drained the old world; publish maps and descriptor on the same ordered stream.
    const auto& prepared = nixl_context->get_world_to_slot();
    std::copy(prepared.begin(), prepared.end(), committed_rank_maps.begin());
    std::fill(committed_rank_maps.begin() + max_num_ranks, committed_rank_maps.end(), -1);
    for (int wr = 0; wr < max_num_ranks; ++ wr)
        if (prepared[wr] >= 0)
            committed_rank_maps[max_num_ranks + prepared[wr]] = wr;
    CUDA_RUNTIME_CHECK(cudaMemcpyAsync(rank_mapping_tensor.data_ptr(), committed_rank_maps.data(),
                                       2 * max_num_ranks * sizeof(int), cudaMemcpyHostToDevice, stream));
    topology_host = next;
    CUDA_RUNTIME_CHECK(cudaMemcpyAsync(topology_tensor.data_ptr(), &topology_host, sizeof(topology::EPTopology),
                                       cudaMemcpyHostToDevice, stream));
    stream_wait(comm_stream, stream);
    NIXL_INFO << "runtime ep topology: world_rank=" << nixl_context->world_rank
              << " mode=" << (next.mode == topology::kModeDirect ? "direct" : "hybrid")
              << " active_domains=" << next.num_active_scaleout_ranks();
}

topology::AFDTopology
buffer::make_afd_topology(const topology::EPTopology &next,
                          const std::vector<int> &attention_ranks,
                          const std::vector<int> &ffn_ranks) const {
    EP_HOST_ASSERT(next.is_active() and not attention_ranks.empty() and not ffn_ranks.empty());
    EP_HOST_ASSERT(attention_ranks.size() <= static_cast<size_t>(max_attention_ranks) and
                   ffn_ranks.size() <= static_cast<size_t>(max_ffn_ranks));
    EP_HOST_ASSERT(attention_ranks.size() + ffn_ranks.size() ==
                   static_cast<size_t>(next.num_active_scaleup_ranks() * next.num_active_scaleout_ranks()));
    const bool direct = next.mode == topology::kModeDirect;

    topology::AFDTopology descriptor{};
    descriptor.num_attention_ranks = static_cast<int>(attention_ranks.size());
    descriptor.num_ffn_ranks = static_cast<int>(ffn_ranks.size());
    const auto &rank_to_slot = nixl_context->get_world_to_slot();
    std::vector<bool> seen(max_num_ranks);
    for (BufferRole peer_role : {BufferRole::Attention, BufferRole::FFN}) {
        const bool attention = peer_role == BufferRole::Attention;
        const auto &ranks = attention ? attention_ranks : ffn_ranks;
        const auto inbox_offset =
            reinterpret_cast<uintptr_t>(buffer_ptr) - reinterpret_cast<uintptr_t>(workspace);
        const auto required_bytes = inbox_offset + calculate_buffer_size(
            direct ? 1 : max_num_scaleout_ranks, max_num_scaleup_ranks, zero_copy_num_max_tokens,
            configured_hidden, configured_topk, use_fp8_dispatch, allow_multiple_reduction, 0,
            peer_role, descriptor.num_attention_ranks, descriptor.num_ffn_ranks);
        for (size_t i = 0; i < ranks.size(); ++i) {
            const int rank = ranks[i];
            EP_HOST_ASSERT(0 <= rank and rank < max_num_ranks);
            const int slot = rank_to_slot[rank];
            const int pos = slot % max_num_scaleup_ranks;
            EP_HOST_ASSERT(slot >= 0 and next.is_active(slot / max_num_scaleup_ranks, pos) and
                           not seen[rank] and "AFD roles must partition the active world");
            seen[rank] = true;
            EP_HOST_ASSERT(rank != nixl_context->world_rank or peer_role == role);
            if (!attention)
                descriptor.ffn_extent_ranks[i] = (slot / max_num_scaleup_ranks) * next.num_scaleup_ranks + pos;
            EP_HOST_ASSERT(nixl_context->get_peer_region_bytes(rank) >= required_bytes and
                           "Destination registration is too small for its AFD role");
            if (not direct)
                continue;
            auto &mask = attention ? descriptor.attention_mask : descriptor.ffn_mask;
            mask.words[pos / 64] |= uint64_t{1} << (pos % 64);
            descriptor.role_index[pos] = static_cast<int>(i);
        }
    }
    return descriptor;
}

int buffer::get_mode() const {
    return static_cast<int>(topology_host.mode);
}

const topology::EPTopology* buffer::get_topology_ptr() const {
    return static_cast<const topology::EPTopology*>(topology_tensor.data_ptr());
}

std::vector<int> buffer::get_active_ranks() const {
    std::vector<int> active;
    for (int wr = 0; wr < max_num_ranks; ++ wr) {
        const int slot = committed_rank_maps[wr];
        if (slot >= 0 and topology_host.is_active(slot / max_num_scaleup_ranks, slot % max_num_scaleup_ranks))
            active.push_back(wr);
    }
    return active;
}

std::vector<int> buffer::get_rank_mapping() const {
    return {committed_rank_maps.begin(), committed_rank_maps.begin() + max_num_ranks};
}

std::tuple<uint32_t, std::vector<uint64_t>> buffer::get_topology_masks() const {
    std::vector<uint64_t> words(topology_host.scaleup_mask.words, topology_host.scaleup_mask.words + topology::kNumScaleupMaskWords);
    return {topology_host.scaleout_mask, words};
}

const topology::EPTopology& buffer::active_rank_topology() const {
    topology_host.check_launch();
    return topology_host;
}

std::string buffer::get_local_agent_name() const {
    return nixl_context->get_local_agent_name();
}

std::string buffer::get_local_metadata() const {
    pybind11::gil_scoped_release release;
    return nixl_context->get_local_metadata();
}

buffer::peer_info_t buffer::get_local_peer_info() const {
    const auto info = nixl_context->get_local_peer_info();
    return {info.region_base, info.device_id, info.world_rank, info.num_region_bytes};
}

void buffer::connect_ranks(const std::vector<int>& world_ranks, const std::vector<std::string>& remote_agent_names,
                           const std::vector<peer_info_t>& peer_infos, const std::vector<int>& world_to_slot,
                           const std::vector<std::string>& remote_metadata, const std::string& connection_id,
                           const std::vector<std::string>& remote_connection_ids) {
    EP_HOST_ASSERT(c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None and
                   "`connect_ranks` inside a CUDA-graph capture: prepare peers outside capture");
    std::vector<nixl::NIXLPeerInfo> infos;
    for (const auto& [base, device, world_rank, num_bytes]: peer_infos)
        infos.push_back({base, device, world_rank, num_bytes});
    // Native preparation may wait for joining peers while another Python thread replays the committed graph.
    pybind11::gil_scoped_release release;
    // A connected pair counts its barriers from zero on both sides (the peer runs this for us too): zero our words for
    // the world rank now, before our hello goes out, since the peer can write to us only once it has our hello and committed
    const auto stream = at::cuda::getStreamFromPool();
    const auto wl = layout::WorkspaceLayout(workspace);
    for (const int wr: world_ranks) {
        if (nixl_context->is_connected(wr))
            EP_HOST_UNREACHABLE(absl::StrFormat("Rank %d: world rank %d is this rank or already connected", nixl_context->world_rank, wr));
        // A fresh peer endpoint starts its completion queue at zero, including when a world rank is replaced.
        if (completion_usage_tensor.defined()) {
            const auto row_bytes = completion_usage_tensor.stride(0);
            CUDA_RUNTIME_CHECK(cudaMemsetAsync(completion_usage_tensor.data_ptr<uint8_t>() + wr * row_bytes, 0, row_bytes, stream));
        }
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(wl.get_peer_barrier_signal_ptr(wr), 0, sizeof(int64_t), stream));
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(wl.get_peer_barrier_expected_ptr(wr), 0, sizeof(int64_t), stream));
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(wl.get_dispatch_arrived_epoch_ptr(wr), 0, sizeof(int64_t), stream));
    }
    CUDA_RUNTIME_CHECK(cudaStreamSynchronize(stream));
    nixl_context->connect_ranks(world_ranks, remote_agent_names, infos, world_to_slot, remote_metadata, connection_id, remote_connection_ids);
}

std::vector<int> buffer::get_connected_ranks() const {
    return nixl_context->get_connected_ranks();
}

std::tuple<torch::Tensor, std::vector<std::string>> buffer::read_profile() const {
    EP_HOST_ASSERT(not destroyed and "`read_profile` after buffer destruction: create a new buffer");
    EP_HOST_ASSERT(profile_storage.defined() and
                   "Profiling is disabled: set NIXL_EP_ADAPTIVE_PROFILE=1 before importing NIXL EP and creating the buffer");
    EP_HOST_ASSERT(c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None and
                   "`read_profile` inside CUDA-graph capture: read after the captured graph has replayed");
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    auto values = torch::empty(profile_storage.sizes(), torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    CUDA_RUNTIME_CHECK(cudaMemcpy(values.data_ptr(), profile_storage.data_ptr(), profile_storage.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_RUNTIME_CHECK(cudaMemset(profile_storage.data_ptr(), 0, profile_storage.nbytes()));
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    return {values, std::vector<std::string>(profile::kPhaseNames, profile::kPhaseNames + profile::kNumPhases)};
}

void buffer::barrier(bool use_comm_stream, bool with_cpu_sync) const {
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    const auto stream = use_comm_stream ? comm_stream : compute_stream;
    if (use_comm_stream)
        stream_wait(comm_stream, compute_stream);

    // Wait all streams to finish on this GPU
    if (with_cpu_sync)
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

    // Launch GPU barrier
    launch_barrier(get_topology_ptr(), max_num_scaleout_ranks == 1, max_num_scaleup_ranks, num_gpu_timeout_cycles, stream);

    // Let CPU wait
    if (with_cpu_sync)
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

    // Compute stream should also wait for the barrier
    if (use_comm_stream)
        stream_wait(compute_stream, comm_stream);
}

torch::cuda::CUDAStream buffer::stream_control_prologue(const std::optional<EventHandle>& previous_event,
                                                        bool allocate_on_comm_stream,
                                                        c10::cuda::OptionalCUDAStreamGuard& stream_guard) const {
    // Allocate all tensors on communication stream if set
    // NOTES: do not allocate tensors upfront!
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (allocate_on_comm_stream)
        stream_guard.reset_stream(comm_stream);

    // Assertion for safety
    // `previous_event` implicitly means the overlapping computation kernels are launched first,
    // in order not to use the memory on the compute stream, we must allocate on the communication stream.
    // If you launch the communication kernels firstly, then `previous_event` must be unnecessary.
    if (previous_event.has_value())
        EP_HOST_ASSERT(allocate_on_comm_stream);

    // Wait previous tasks to finish
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }
    return compute_stream;
}

void buffer::stream_control_before_epilogue(const std::optional<EventHandle>& previous_event_before_epilogue) const {
    if (previous_event_before_epilogue.has_value())
        stream_wait(comm_stream, previous_event_before_epilogue.value());
}

std::optional<EventHandle> buffer::stream_control_epilogue(const std::vector<std::optional<torch::Tensor>>& tensors,
                                                           const at::cuda::CUDAStream& compute_stream,
                                                           bool allocate_on_comm_stream,
                                                           bool async_with_compute_stream) const {
    // Ensure memory access safety between two streams
    std::optional<EventHandle> event;
    if (async_with_compute_stream) {
        event = EventHandle(comm_stream);

        if (get_env<int>("NIXL_EP_AVOID_RECORD_STREAM", 0)) {
            event->tensors_to_record = tensors;
        } else {
            for (auto& t: tensors) if (t.has_value()) {
                t->record_stream(compute_stream);
                t->record_stream(comm_stream);
            }
        }
    } else {
        stream_wait(compute_stream, comm_stream);
        // Keep communication-stream allocations alive for subsequent compute-stream consumers.
        if (allocate_on_comm_stream)
            for (auto& t: tensors) if (t.has_value())
                t->record_stream(compute_stream);
    }

    // The CUDA event marking the finishing
    return event;
}

std::tuple<int64_t, int64_t> buffer::get_dispatch_buffer_size(int num_max_tokens_per_rank,
                                                              int num_hidden_bytes, int num_sf_packs, int num_topk,
                                                              int num_scaleout_ranks, int num_scaleup_ranks, BufferRole role) {
    const auto token_layout = get_dispatch_token_layout(num_hidden_bytes, num_sf_packs, num_topk);

    const auto scaleup_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_scaleup_ranks, num_scaleout_ranks * num_max_tokens_per_rank);
    if (num_scaleout_ranks == 1)
        return {scaleup_recv_buffer.get_num_bytes(), 0};
    const auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, 1, num_max_tokens_per_rank);
    const auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_scaleout_ranks,
        /* num_channels * num_max_tokens_per_channel */ num_max_tokens_per_rank + adaptive::kNumMaxChannels);
    return {scaleout_recv_buffer.get_num_bytes() + (role == BufferRole::Attention ? 0 : scaleup_recv_buffer.get_num_bytes()),
            role == BufferRole::FFN ? 0 : scaleout_send_buffer.get_num_bytes()};
}

std::tuple<int64_t, int64_t> buffer::get_combine_buffer_size(int num_max_tokens_per_rank, int hidden, int num_topk,
                                                             int num_scaleout_ranks, int num_scaleup_ranks,
                                                             bool allow_multiple_reduction, BufferRole role) {
    const auto token_layout = get_combine_token_layout(hidden);

    const int num_tokens_in_scaleup_layout = allow_multiple_reduction ? std::min(num_scaleup_ranks, num_topk) : num_topk;
    const int num_tokens_in_scaleout_layout = allow_multiple_reduction ? std::min(num_scaleout_ranks, num_topk) : num_topk;
    const auto scaleup_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_tokens_in_scaleup_layout, num_scaleout_ranks * num_max_tokens_per_rank);
    if (num_scaleout_ranks == 1)
        return {scaleup_recv_buffer.get_num_bytes(), 0};
    const auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_tokens_in_scaleout_layout, num_max_tokens_per_rank);
    const auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, allow_multiple_reduction ? 1 : num_topk,
        /* num_channels * num_scaleout_ranks * num_max_tokens_per_channel */
        num_scaleout_ranks * (num_max_tokens_per_rank + adaptive::kNumMaxChannels));
    return {scaleup_recv_buffer.get_num_bytes() + (role == BufferRole::FFN ? 0 : scaleout_recv_buffer.get_num_bytes()),
            scaleout_send_buffer.get_num_bytes()};
}

int buffer::get_max_num_fp8_sf_packs(int hidden) {
    return math::ceil_div(hidden, 32);
}

int64_t buffer::get_direct_combine_bytes(int num_max_tokens_per_rank, int hidden, int num_topk,
                                         int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                         bool allow_multiple_reduction, BufferRole role) {
    if (role != BufferRole::Regular or max_num_scaleout_ranks != 1)
        return 0;
    return std::get<0>(get_combine_buffer_size(std::min(num_max_tokens_per_rank, adaptive::kNumMaxSeparateCombineTokens),
        hidden, num_topk, 1, max_num_scaleup_ranks, allow_multiple_reduction));
}

void* buffer::get_small_combine_buffer(int num_max_tokens_per_rank, int hidden, int num_topk) const {
    // Hybrid capacity reserves at least two domains' scale-up rows. Direct dispatch fits in the first
    // half for every accepted shape, leaving the second half free even if successive handles differ.
    if (max_num_scaleout_ranks > 1)
        return math::advance_ptr(buffer_ptr, buffer_sizes.arena_bytes() / 2);
    if (buffer_sizes.direct_combine_bytes == 0 or get_direct_combine_bytes(num_max_tokens_per_rank, hidden, num_topk,
            max_num_scaleout_ranks, max_num_scaleup_ranks, allow_multiple_reduction, role) > buffer_sizes.direct_combine_bytes)
        return nullptr;
    return math::advance_ptr(buffer_ptr, buffer_sizes.shared_bytes);
}

buffer::ArenaSizes buffer::get_buffer_arena_sizes(int num_max_tokens_per_rank, int hidden, int num_topk,
                                                  bool allow_multiple_reduction, bool use_fp8_dispatch,
                                                  int num_scaleout_ranks, int num_scaleup_ranks,
                                                  BufferRole role, int max_attention_ranks, int max_ffn_ranks) {
    const bool direct_afd = num_scaleout_ranks == 1 and role != BufferRole::Regular;
    const auto elem_size = use_fp8_dispatch ? sizeof(__nv_fp8_e4m3) : sizeof(nv_bfloat16);
    const int num_sf_packs = use_fp8_dispatch ? (direct_afd ? hidden / 128 : get_max_num_fp8_sf_packs(hidden)) : 0;
    const auto [dispatch_recv, dispatch_send] = get_dispatch_buffer_size(
        num_max_tokens_per_rank, hidden * elem_size, num_sf_packs, num_topk, num_scaleout_ranks,
        direct_afd ? max_attention_ranks : num_scaleup_ranks, role);
    const auto [combine_recv, combine_send] = get_combine_buffer_size(
        num_max_tokens_per_rank, hidden, num_topk, num_scaleout_ranks,
        direct_afd ? max_ffn_ranks : num_scaleup_ranks, allow_multiple_reduction, role);
    if (direct_afd)
        return {role == BufferRole::Attention ? combine_recv : dispatch_recv, 0, 0};
    if (role != BufferRole::Regular) {
        // Hybrid AFD reuses the registration between phases. Each phase stages sends at its own tail.
        return {std::max(dispatch_recv + dispatch_send, combine_recv + combine_send), dispatch_send, combine_send};
    }
    const auto send = std::max(dispatch_send, combine_send);
    return {std::max(dispatch_recv, combine_recv) + send, send, send};
}

int64_t buffer::get_send_buffer_offset(int num_max_tokens_per_rank, int hidden, int num_topk, bool dispatch) const {
    const auto sizes = get_buffer_arena_sizes(
        num_max_tokens_per_rank, hidden, num_topk, allow_multiple_reduction, use_fp8_dispatch,
        max_num_scaleout_ranks, max_num_scaleup_ranks, role, max_attention_ranks, max_ffn_ranks);
    EP_HOST_ASSERT(sizes.shared_bytes <= buffer_sizes.shared_bytes);
    return buffer_sizes.shared_bytes - (dispatch ? sizes.dispatch_send_bytes : sizes.combine_send_bytes);
}

int64_t buffer::get_zero_copy_slot_bytes(int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                       int num_max_tokens_per_rank, int hidden, int num_topk,
                                       bool use_fp8_dispatch, BufferRole role) {
    if (role != BufferRole::Regular or num_max_tokens_per_rank <= kNumZeroCopyThreshold)
        return 0;
    const int64_t rows = static_cast<int64_t>(num_max_tokens_per_rank) * max_num_scaleout_ranks * max_num_scaleup_ranks;
    if (use_fp8_dispatch)
        return layout::ZeroCopyLayout(rows, hidden, get_max_num_fp8_sf_packs(hidden), num_topk).get_num_bytes();
    // BF16 capacity also accepts quantized rows whose activation and scale bytes together fit BF16.
    return std::max(layout::ZeroCopyLayout(rows, hidden * 2, 0, num_topk).get_num_bytes(),
                    layout::ZeroCopyLayout(rows, hidden, hidden / sizeof(sf_pack_t), num_topk).get_num_bytes());
}

buffer::BufferSizes buffer::calculate_buffer_sizes(int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                                    int num_max_tokens_per_rank, int hidden, int num_topk,
                                                    bool use_fp8_dispatch, bool allow_multiple_reduction,
                                                    int num_zero_copy_slots, BufferRole role, std::optional<int> max_attention_ranks,
                                                    std::optional<int> max_ffn_ranks) {
    EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and hidden > 0);
    EP_HOST_ASSERT(num_zero_copy_slots >= 0);

    const int limit = max_num_scaleup_ranks > 1 ? max_num_scaleup_ranks - 1 : 0;
    const int attention_ranks = max_attention_ranks.value_or(limit);
    const int ffn_ranks = max_ffn_ranks.value_or(limit);

    // The worst case SF bytes must be less than the main part
    EP_HOST_ASSERT(get_max_num_fp8_sf_packs(hidden) * sizeof(sf_pack_t) <= hidden);

    // Separate receive and send arenas, shared by dispatch and combine, aligned to 2 MB
    const auto arenas = get_buffer_arena_sizes(
        num_max_tokens_per_rank, hidden, num_topk, allow_multiple_reduction, use_fp8_dispatch,
        max_num_scaleout_ranks, max_num_scaleup_ranks, role, attention_ranks, ffn_ranks);
    const auto slot_bytes = get_zero_copy_slot_bytes(max_num_scaleout_ranks, max_num_scaleup_ranks,
                                                    num_max_tokens_per_rank, hidden, num_topk, use_fp8_dispatch, role);
    const auto direct_bytes = get_direct_combine_bytes(num_max_tokens_per_rank, hidden, num_topk,
        max_num_scaleout_ranks, max_num_scaleup_ranks, allow_multiple_reduction, role);
    return {math::align(arenas.shared_bytes, kNumAlignmentBytes),
            math::align(direct_bytes, kNumAlignmentBytes), slot_bytes, num_zero_copy_slots};
}

int64_t buffer::BufferSizes::zero_copy_bytes() const {
    return math::align(zero_copy_slot_bytes * num_zero_copy_slots, kNumAlignmentBytes);
}

int64_t buffer::calculate_buffer_size(int max_num_scaleout_ranks, int max_num_scaleup_ranks,
                                      int num_max_tokens_per_rank, int hidden, int num_topk,
                                      bool use_fp8_dispatch, bool allow_multiple_reduction, int num_zero_copy_slots,
                                      BufferRole role, std::optional<int> max_attention_ranks,
                                      std::optional<int> max_ffn_ranks) {
    return calculate_buffer_sizes(max_num_scaleout_ranks, max_num_scaleup_ranks, num_max_tokens_per_rank,
                                  hidden, num_topk, use_fp8_dispatch, allow_multiple_reduction,
                                  num_zero_copy_slots, role, max_attention_ranks, max_ffn_ranks).total_bytes();
}

int64_t buffer::get_num_bytes() const {
    return buffer_sizes.total_bytes();
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>,
           std::optional<torch::Tensor>, std::optional<torch::Tensor>,
           std::optional<torch::Tensor>,
           int,
           std::vector<int>,
           torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor,
           torch::Tensor, torch::Tensor,
           std::optional<EventHandle>>
buffer::dispatch(const torch::Tensor& x,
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
                 int zero_copy_slot) const {
    // Zero padding only makes sense with expand mode
    EP_HOST_ASSERT(not do_zero_padding or do_expand);
    EP_HOST_ASSERT(zero_copy_slot >= 0 and
                   (zero_copy_slot == 0 or zero_copy_slot < buffer_sizes.num_zero_copy_slots) and
                   "zero_copy_slot must select a reserved output slot");

    const auto& topo = active_rank_topology();

    const bool afd = role != BufferRole::Regular;
    const auto direction = !afd ? kFused : (role == BufferRole::Attention ? kSend : kRecv);
    const bool hybrid_afd = afd and topo.mode == topology::kModeHybrid;
    EP_HOST_ASSERT(afd == (topo.afd != nullptr) and
                   "Use directional operations on an initialized AFD buffer");
    if (afd) {
        EP_HOST_ASSERT(0 < num_max_tokens_per_rank and
                       num_max_tokens_per_rank <= zero_copy_num_max_tokens);
    }

    // Check data tensor
    const auto [num_tokens, num_cols] = get_shape<2>(x);
    const bool nvfp4 = x.scalar_type() == torch::kByte;
    const int hidden = nvfp4 ? 2 * num_cols : num_cols;
    const auto num_hidden_bytes = num_cols * static_cast<int>(x.element_size());
    EP_HOST_ASSERT((not nvfp4 or (sf.has_value() and hidden % 64 == 0)) and
                   "NVFP4 requires packed uint8 codes and block scales, with logical hidden divisible by 64");
    EP_HOST_ASSERT(not (nvfp4 and use_tma_aligned_col_major_sf) and "NVFP4 scales must use row-major layout");
    const int num_local_experts = num_experts_per_rank;
    EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous());
    EP_HOST_ASSERT((not use_fp8_dispatch or x.element_size() == sizeof(__nv_fp8_e4m3)) and
                   "An FP8-capacity buffer requires one-byte dispatch activations; construct with use_fp8_dispatch=False for BF16");
    EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
    EP_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);

    // Check SF stuffs
    int num_sf_packs = 0;
    void* sf_ptr = nullptr;
    int sf_token_stride = 0, sf_hidden_stride = 0;
    if (sf.has_value()) {
        // SF is FP32, packed UE8M0x4, or packed NVFP4 block-scale bytes.
        const auto [num_tokens_, num_sf_packs_] = get_shape<2>(sf.value());
        EP_HOST_ASSERT(num_tokens == num_tokens_);
        EP_HOST_ASSERT(sf->is_cuda());
        EP_HOST_ASSERT(sf->element_size() == sizeof(sf_pack_t));
        EP_HOST_ASSERT((not nvfp4 or (sf->scalar_type() == torch::kInt and num_sf_packs_ == hidden / 64 and sf->is_contiguous())) and
                       "NVFP4 block scales require contiguous int32 packs of shape [tokens, hidden / 64]");
        num_sf_packs = num_sf_packs_;
        sf_ptr = sf->data_ptr();
        sf_token_stride = sf->stride(0);
        sf_hidden_stride = sf->stride(1);
    }
    EP_HOST_ASSERT((use_fp8_dispatch ? num_sf_packs <= get_max_num_fp8_sf_packs(hidden) : num_sf_packs * sizeof(sf_pack_t) <= hidden) and
                   "Too many dispatch SF packs for the selected capacity; use at most ceil(hidden / 32) packs for an FP8-capacity buffer");

    EP_HOST_ASSERT((x.element_size() == 1 or (x.element_size() == sizeof(nv_bfloat16) and num_sf_packs == 0)) and
                   "Dispatch requires one-byte activations with optional SF, or two-byte activations without SF");

    // Check top-k stuffs
    const auto [num_tokens_, num_topk] = get_shape<2>(topk_idx);
    EP_HOST_ASSERT(num_tokens == num_tokens_);
    EP_HOST_ASSERT(topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
    EP_HOST_ASSERT(topk_idx.is_cuda() and topk_idx.is_contiguous());

    float* topk_weights_ptr = nullptr;
    if (topk_weights.has_value()) {
        const auto [num_tokens__, num_topk_] = get_shape<2>(topk_weights.value());
        EP_HOST_ASSERT(num_tokens == num_tokens__ and num_topk == num_topk_);
        EP_HOST_ASSERT(topk_weights->is_cuda() and topk_weights->is_contiguous());
        topk_weights_ptr = topk_weights->data_ptr<float>();
    }

    if (afd) {
        EP_HOST_ASSERT(hidden == configured_hidden and num_topk == configured_topk);
        EP_HOST_ASSERT(nvfp4 or x.scalar_type() == c10::ScalarType::Float8_e4m3fn or
                       x.scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT(not sf or (sf->get_device() == x.get_device() and sf->is_contiguous()));
        EP_HOST_ASSERT(expert_alignment > 0 and (do_expand or expert_alignment == 1) and
                       not allow_zero_copy);
        EP_HOST_ASSERT(direction != kRecv or num_tokens == 0);
    }

    // Expert receiving counter
    const bool is_capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None;
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value()) {
        const auto [num_local_experts_] = get_shape<1>(cumulative_local_expert_recv_stats.value());
        EP_HOST_ASSERT(cumulative_local_expert_recv_stats->is_cuda() and
                       cumulative_local_expert_recv_stats->is_contiguous());
        if (num_local_experts_ < num_local_experts)
            EP_HOST_UNREACHABLE(absl::StrFormat("`cumulative_local_expert_recv_stats` has %d entries: allocate at least %d for the fixed local expert slots",
                                           num_local_experts_, num_local_experts));
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
    }

    // Under stream capture the kernel does not run, so the host spin of a CPU sync would end in the CPU timeout: refuse it
    if (do_cpu_sync)
        EP_HOST_ASSERT(not is_capturing and
                       "`dispatch(do_cpu_sync=True)` inside a CUDA-graph capture: capture without the CPU sync");

    // Stream control
    // All new tensor allocations should happen after this
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream, stream_guard);

    // Handle tensors: maximum-world storage handed back as extent-shaped views
    const auto int_options = at::TensorOptions(torch::kCUDA).dtype(torch::kInt);
    const int64_t zero_copy_rows = static_cast<int64_t>(num_max_tokens_per_rank) * max_num_ranks;
    const auto zero_copy_layout = layout::ZeroCopyLayout(
        zero_copy_rows, num_hidden_bytes, num_sf_packs, num_topk,
        zero_copy_base + zero_copy_slot * buffer_sizes.zero_copy_slot_bytes);
    const bool use_zero_copy_slot = allow_zero_copy and buffer_sizes.num_zero_copy_slots > 0 and
        num_tokens > kNumZeroCopyThreshold and num_max_tokens_per_rank <= zero_copy_num_max_tokens and
        not do_expand and expert_alignment == 1 and not use_tma_aligned_col_major_sf and
        zero_copy_layout.get_num_bytes() <= buffer_sizes.zero_copy_slot_bytes;
    auto zero_copy_enabled = std::optional<torch::Tensor>();
    layout::ZeroCopyDispatch zero_copy;
    if (use_zero_copy_slot) {
        zero_copy_enabled = torch::empty({}, int_options);
        zero_copy = {zero_copy_layout.get_x(), sf.has_value() ? zero_copy_layout.get_sf() : nullptr,
                     zero_copy_layout.get_topk_idx(), topk_weights.has_value() ? zero_copy_layout.get_topk_weights() : nullptr,
                     zero_copy_layout.get_src_metadata(), zero_copy_enabled->data_ptr<int>()};
    }
    const auto alloc_flat = [&](int64_t capacity, const std::vector<int64_t>& extent_shape) {
        const auto extent_numel = std::accumulate(extent_shape.begin(), extent_shape.end(), int64_t(1), std::multiplies<>());
        EP_HOST_ASSERT(extent_numel <= capacity);
        return torch::empty({capacity}, int_options).slice(0, 0, extent_numel).view(extent_shape);
    };

    // Per-expert token prefix sums; sliced for the selected output layout below.
    auto psum_num_recv_tokens_per_expert = torch::empty({num_local_experts + 1}, int_options);

    // Actual expert counts: notify warps write them; the epilogue uses them for zero padding.
    auto num_unaligned_recv_tokens_per_expert = torch::empty({num_local_experts}, int_options);
    int* num_unaligned_recv_tokens_per_expert_ptr = num_unaligned_recv_tokens_per_expert.data_ptr<int>();

    // Dispatch fills the prefix, zero padding, and the total in the fixed last slot.
    auto psum_num_recv_tokens_per_scaleup_rank = torch::empty({max_num_scaleup_ranks + 1}, int_options);

    // Decide number of channels by shared memory consumption
    const int num_smem_bytes = jit::device_runtime->get_num_smem_bytes();
    const int num_channels_per_sm = get_num_channels_per_sm(
        hidden, num_hidden_bytes, num_sf_packs, num_topk, max_num_ranks * num_experts_per_rank,
        max_num_ranks, num_smem_bytes, prefer_overlap_with_compute, max_num_scaleout_ranks, num_launch_sms);
    if (completion_usage_tensor.defined() and (is_capturing or topo.mode == topology::kModeHybrid))
        check_hybrid_queue_capacity(num_max_tokens_per_rank, num_launch_sms, num_channels_per_sm,
                                    completion_usage_tensor.size(1), nixl_context->max_signals_per_channel);
    NIXL_DEBUG << "NIXL runtime ep buffer uses " << num_channels_per_sm << " channels per SM";
    const int num_channels = num_launch_sms * num_channels_per_sm;

    // Retain forwarding capacity for graph mode changes only when multiple domains are possible.
    // The linked list retains the channel dimension even when forwarding is disabled.
    const bool needs_forwarding = max_num_scaleout_ranks > 1;
    const auto num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels);
    const int64_t max_linked_list_len = needs_forwarding ? static_cast<int64_t>(num_channels) *
        (static_cast<int64_t>(max_num_scaleout_ranks) * num_max_tokens_per_channel + 1) : 0;

    // Forwarded token [channel, token]: source rank/token (0), reserved (1),
    // top-k scale-up peers (2:2+topk), then their destination slots (2+topk:).
    const auto num_max_forwarded_tokens = needs_forwarding ? topo.num_scaleout_ranks * num_max_tokens_per_channel + 1 : 0;
    const auto num_forward_metadata_dims = 2 + num_topk * 2;
    const bool needs_batch_vote =
        not afd and not needs_forwarding and num_max_tokens_per_rank > kNumMaxSeparateCombineTokens;
    auto token_metadata_at_forward = needs_batch_vote ? torch::empty({1}, int_options) : alloc_flat(
        max_linked_list_len * num_forward_metadata_dims,
        {num_channels, num_max_forwarded_tokens, num_forward_metadata_dims});
    int* token_metadata_at_forward_ptr = token_metadata_at_forward.data_ptr<int>();

    // [channel, token, scale-up peer] -> index in combine's input.
    auto channel_linked_list = alloc_flat(
        // Index 0 of the list means the starting item
        max_linked_list_len * max_num_scaleup_ranks,
        {num_channels, num_max_forwarded_tokens, topo.num_scaleup_ranks});
    int* channel_linked_list_ptr = channel_linked_list.data_ptr<int>();

    // Clone `topk_idx` for saving in the handle (to prevent users' modification)
    auto copied_topk_idx = std::optional<torch::Tensor>();
    topk_idx_t* copied_topk_idx_ptr = nullptr;
    if (do_handle_copy) {
        copied_topk_idx = torch::empty_like(topk_idx);
        copied_topk_idx_ptr = copied_topk_idx->data_ptr<topk_idx_t>();
    }

    // Check buffer size
    const auto send_buffer_offset =
        afd and not hybrid_afd ? 0 : get_send_buffer_offset(num_max_tokens_per_rank, hidden, num_topk, true);

    // Ready and clean host workspace for this round
    const auto host_workspace_layout = layout::WorkspaceLayout(host_workspace);
    std::fill_n(host_workspace_layout.get_scaleup_rank_count_ptr<false>(), topo.num_scaleup_ranks, 0);
    std::fill_n(host_workspace_layout.get_scaleup_expert_count_ptr<false>(), num_local_experts, 0);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    // Keep queued tensor storage alive if dispatch unwinds before returning its handle.
    const int exceptions_on_entry = std::uncaught_exceptions();
    auto preserve_dispatch_on_failure = c10::make_scope_exit([&] {
        if (std::uncaught_exceptions() > exceptions_on_entry) {
            for (const auto* tensor : std::initializer_list<const torch::Tensor*>{
                     &x, &topk_idx, &psum_num_recv_tokens_per_scaleup_rank,
                     &psum_num_recv_tokens_per_expert, &num_unaligned_recv_tokens_per_expert,
                     &token_metadata_at_forward})
                tensor->record_stream(comm_stream);
            for (const auto* tensor : std::initializer_list<const std::optional<torch::Tensor>*>{
                     &sf, &topk_weights, &copied_topk_idx, &cumulative_local_expert_recv_stats, &zero_copy_enabled})
                if (tensor->has_value())
                    tensor->value().record_stream(comm_stream);
        }
    });
    // Do dispatch into the buffers (with SM limitation)
    launch_dispatch(x.data_ptr(), sf_ptr,
                    topk_idx.data_ptr<topk_idx_t>(), topk_weights_ptr,
                    copied_topk_idx_ptr,
                    cumulative_local_expert_recv_stats_ptr,
                    psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                    psum_num_recv_tokens_per_expert.data_ptr<int>(),
                    num_unaligned_recv_tokens_per_expert_ptr,
                    token_metadata_at_forward_ptr,
                    num_tokens,
                    num_max_tokens_per_rank,
                    num_hidden_bytes,
                    num_sf_packs, sf_token_stride, sf_hidden_stride,
                    num_experts_per_rank, num_topk, expert_alignment,
                    buffer_ptr, math::advance_ptr(buffer_ptr, send_buffer_offset),
                    host_workspace,
                    get_topology_ptr(),
                    max_num_scaleout_ranks, max_num_scaleup_ranks,
                    num_launch_sms,
                    num_channels_per_sm,
                    num_smem_bytes,
                    num_gpu_timeout_cycles,
                    do_cpu_sync,
                    zero_copy,
                    comm_stream,
                    direction);

    if (direction == kSend and not hybrid_afd) {
        const auto event = stream_control_epilogue(
            {x, sf, topk_idx, topk_weights, copied_topk_idx, psum_num_recv_tokens_per_scaleup_rank,
             psum_num_recv_tokens_per_expert, num_unaligned_recv_tokens_per_expert},
            compute_stream, allocate_on_comm_stream, async_with_compute_stream);
        auto empty_metadata = torch::empty({0, num_topk + 2}, int_options);
        return {x,
                {},
                {},
                {},
                copied_topk_idx,
                0,
                {},
                psum_num_recv_tokens_per_scaleup_rank,
                psum_num_recv_tokens_per_expert,
                num_unaligned_recv_tokens_per_expert,
                empty_metadata,
                token_metadata_at_forward,
                channel_linked_list,
                event};
    }

    // Received token counters
    int num_recv_tokens = 0, num_expanded_tokens = 0;
    int counter_scaleup_rank_idx = 0, counter_local_expert_idx = 0;
    std::vector<int> num_recv_tokens_per_expert_list;

    // Assign these values according to modes
    if (do_cpu_sync) {
        // With CPU sync, the exact counts
        const auto start_cpu_time = std::chrono::high_resolution_clock::now();
        while (true) {
            bool ready = true;

            // Read number of received tokens from each scaleup rank
            while (counter_scaleup_rank_idx < topo.num_scaleup_ranks and ready) {
                const auto count = math::encode_decode_positive(
                    host_workspace_layout.get_scaleup_rank_count_ptr<false>()[counter_scaleup_rank_idx]);
                if ((ready = math::is_decoded_positive_ready(count))) {
                    num_recv_tokens += count;
                    ++ counter_scaleup_rank_idx;
                }
            }

            // Read expert counts
            while (counter_local_expert_idx < num_local_experts and ready) {
                const auto count = math::encode_decode_positive(
                    host_workspace_layout.get_scaleup_expert_count_ptr<false>()[counter_local_expert_idx]);
                if ((ready = math::is_decoded_positive_ready(count))) {
                    num_recv_tokens_per_expert_list.push_back(count);
                    num_expanded_tokens += count;
                    ++ counter_local_expert_idx;
                }
            }

            // Ready and do next steps
            const auto get_buffer_info = [&]() {
                std::stringstream ss;
                ss << "CPU side received count (rank " << topo.scaleout_rank_idx << "/" << topo.scaleup_rank_idx << "): ";
                for (int i = 0; i < topo.num_scaleup_ranks; ++ i)
                    ss << host_workspace_layout.get_scaleup_rank_count_ptr<false>()[i] << " ";
                ss << "# ";
                for (int i = 0; i < num_local_experts; ++ i)
                    ss << host_workspace_layout.get_scaleup_expert_count_ptr<false>()[i] << " ";
                return ss.str();
            };
            if (ready) {
                NIXL_DEBUG << "NIXL runtime ep: " << get_buffer_info();
                break;
            }

            // Timeout checks
            const auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - start_cpu_time).count() > num_cpu_timeout_secs)
                throw EPExceptionWithLineInfo("Dispatch CPU wait", get_buffer_info());
        }
    } else if (direction != kSend) {
        // Reserve every source token in each local slot it may select, plus fixed local alignment slack.
        num_recv_tokens =
            num_max_tokens_per_rank * (afd ? afd_topology_host.num_attention_ranks : max_num_ranks);
        const int64_t expanded =
            math::align(int64_t{num_recv_tokens} * std::min(num_topk, num_local_experts) +
                            int64_t{expert_alignment - 1} * num_local_experts,
                        int64_t{expert_alignment});
        EP_HOST_ASSERT(expanded <= std::numeric_limits<int>::max());
        num_expanded_tokens = static_cast<int>(expanded);
    }

    // Allocate received tensors
    // `recv_src_metadata` includes source token indices and buffer slot indices
    const auto num_allocated_tokens = do_expand ? num_expanded_tokens : num_recv_tokens;
    const auto output_tensor = [&](void* ptr, const std::vector<int64_t>& shape, const at::TensorOptions& options) {
        // Borrowed views remain valid until this slot is reused or the buffer is destroyed.
        return use_zero_copy_slot ? torch::from_blob(ptr, shape, options) : torch::empty(shape, options);
    };
    auto recv_x = output_tensor(zero_copy.x, {num_allocated_tokens, num_cols}, x.options());
    auto recv_sf = std::optional<torch::Tensor>();
    auto recv_topk_idx = std::optional<torch::Tensor>();
    auto recv_topk_weights = std::optional<torch::Tensor>();
    auto recv_src_metadata = output_tensor(zero_copy.src_metadata, {num_recv_tokens, num_topk + 2}, int_options);

    // Optional tensors
    void* recv_sf_ptr = nullptr;
    topk_idx_t* recv_topk_idx_ptr = nullptr;
    float* recv_topk_weights_ptr = nullptr;
    int recv_sf_token_stride = 0, recv_sf_hidden_stride = 0;
    if (sf.has_value()) {
        if (not use_tma_aligned_col_major_sf) {
            recv_sf_token_stride = num_sf_packs, recv_sf_hidden_stride = 1;
        } else {
            // TMA-aligned layout for the next GEMM input
            recv_sf_token_stride = 1, recv_sf_hidden_stride = math::align(num_allocated_tokens, kNumAlignedSFPacks);
        }
        recv_sf = use_zero_copy_slot ? output_tensor(zero_copy.sf, {num_allocated_tokens, num_sf_packs}, sf->options()) :
            torch::empty_strided({num_allocated_tokens, num_sf_packs},
                                {recv_sf_token_stride, recv_sf_hidden_stride}, sf->options());
        recv_sf_ptr = recv_sf->data_ptr();
    }
    if (not do_expand) {
        recv_topk_idx = output_tensor(zero_copy.topk_idx, {num_allocated_tokens, num_topk}, topk_idx.options());
        recv_topk_idx_ptr = recv_topk_idx->data_ptr<topk_idx_t>();
    }
    if (topk_weights.has_value()) {
        recv_topk_weights = do_expand ?
            torch::empty({num_allocated_tokens}, topk_weights->options()) :
            output_tensor(zero_copy.topk_weights, {num_allocated_tokens, num_topk}, topk_weights->options());
        recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
    }

    // Expanded mode atomically advances exclusive prefixes; compact mode exposes inclusive prefixes.
    const int prefix_start = do_expand ? 0 : 1;
    psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert.slice(
        0, prefix_start, prefix_start + num_local_experts);

    // Launch copy kernels with full SMs
    stream_control_before_epilogue(previous_event_before_epilogue);
    auto preserve_outputs_on_failure = c10::make_scope_exit([&] {
        if (std::uncaught_exceptions() > exceptions_on_entry) {
            for (const auto* tensor : {&recv_x, &recv_src_metadata, &channel_linked_list})
                tensor->record_stream(comm_stream);
            for (const auto* tensor : {&recv_sf, &recv_topk_idx, &recv_topk_weights})
                if (tensor->has_value())
                    tensor->value().record_stream(comm_stream);
        }
    });
    // Without a CPU sync the count is the worst case: a negative value tells the epilogue to read the fixed slot
    launch_dispatch_copy_epilogue(buffer_ptr, workspace,
                                  psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                                  psum_num_recv_tokens_per_expert.data_ptr<int>(),
                                  recv_x.data_ptr(), recv_sf_ptr,
                                  recv_topk_idx_ptr, recv_topk_weights_ptr,
                                  recv_src_metadata.data_ptr<int>(),
                                  channel_linked_list_ptr,
                                  num_unaligned_recv_tokens_per_expert_ptr,
                                  (do_cpu_sync or direction == kSend) ? num_recv_tokens : -1,
                                  max_num_scaleout_ranks == 1,
                                  max_num_scaleup_ranks,
                                  num_max_tokens_per_rank,
                                  num_hidden_bytes,
                                  num_sf_packs, recv_sf_token_stride, recv_sf_hidden_stride,
                                  num_experts_per_rank, num_topk, expert_alignment,
                                  get_topology_ptr(),
                                  jit::device_runtime->get_num_sms(), num_launch_sms,
                                  jit::device_runtime->get_num_smem_bytes(),
                                  num_channels_per_sm,
                                  do_expand, do_zero_padding,
                                  zero_copy.enabled,
                                  comm_stream,
                                  afd,
                                  num_recv_tokens,
                                  num_expanded_tokens);

    // Stream control
    const auto event = stream_control_epilogue(
        {x, sf, topk_idx, topk_weights,
         recv_x, recv_sf, recv_topk_idx, recv_topk_weights,
         cumulative_local_expert_recv_stats,
         copied_topk_idx,
         psum_num_recv_tokens_per_scaleup_rank,
         psum_num_recv_tokens_per_expert,
         num_unaligned_recv_tokens_per_expert,
         zero_copy_enabled,
         recv_src_metadata,
         token_metadata_at_forward,
         channel_linked_list},
        compute_stream,
        allocate_on_comm_stream, async_with_compute_stream);

    return {recv_x, recv_sf,
            recv_topk_idx, recv_topk_weights,
            copied_topk_idx,
            num_recv_tokens,
            num_recv_tokens_per_expert_list,
            psum_num_recv_tokens_per_scaleup_rank,
            psum_num_recv_tokens_per_expert,
            num_unaligned_recv_tokens_per_expert,
            recv_src_metadata,
            token_metadata_at_forward,
            channel_linked_list,
            event};
}

std::tuple<torch::Tensor, std::optional<EventHandle>>
buffer::combine(const torch::Tensor& x,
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
                bool use_expanded_layout) const {
    const auto& topo = active_rank_topology();

    const bool afd = role != BufferRole::Regular;
    const auto direction = !afd ? kFused : (role == BufferRole::Attention ? kRecv : kSend);
    const bool hybrid_afd = afd and topo.mode == topology::kModeHybrid;
    EP_HOST_ASSERT(afd == (topo.afd != nullptr) and
                   "Use directional operations on an initialized AFD buffer");
    if (afd) {
        EP_HOST_ASSERT(0 < num_max_tokens_per_rank and
                       num_max_tokens_per_rank <= zero_copy_num_max_tokens);
    }

    // Check data
    const auto [num_tokens, hidden] = get_shape<2>(x);
    EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous());
    EP_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(hidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0 and
                   "Combine requires hidden divisible by 256");

    // Check tensors at dispatch
    const auto [num_combined_tokens, num_topk] = get_shape<2>(combined_topk_idx);
    const auto [num_psum_slots] = get_shape<1>(psum_num_recv_tokens_per_scaleup_rank);
    EP_HOST_ASSERT(combined_topk_idx.is_cuda() and combined_topk_idx.is_contiguous());
    EP_HOST_ASSERT(combined_topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
    EP_HOST_ASSERT(num_psum_slots == max_num_scaleup_ranks + 1);
    EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.is_cuda() and psum_num_recv_tokens_per_scaleup_rank.is_contiguous());
    EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.scalar_type() == torch::kInt);
    EP_HOST_ASSERT(num_combined_tokens <= num_max_tokens_per_rank);

    // Check metadata
    // For reduction mode, `num_reduced_tokens` means the number of unexpanded tokens
    const auto [num_reduced_tokens, num_topk_p2] = get_shape<2>(src_metadata);
    EP_HOST_ASSERT(use_expanded_layout or num_reduced_tokens == num_tokens);
    EP_HOST_ASSERT(num_topk_p2 == num_topk + 2);
    EP_HOST_ASSERT(src_metadata.is_cuda() and src_metadata.is_contiguous());
    EP_HOST_ASSERT(src_metadata.scalar_type() == torch::kInt);

    if (afd) {
        EP_HOST_ASSERT(hidden == configured_hidden and num_topk == configured_topk);
    }

    // Check optional tensors
    const auto bias_opts = std::vector({bias_0, bias_1});
    void* bias_ptrs[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++ i) {
        if (bias_opts[i].has_value()) {
            auto bias = bias_opts[i].value();
            EP_HOST_ASSERT(bias.is_cuda() and bias.dim() == 2 and bias.is_contiguous());
            EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
            EP_HOST_ASSERT(bias.size(0) == num_combined_tokens and bias.size(1) == hidden);
            bias_ptrs[i] = bias.data_ptr();
        }
    }

    // Stream control
    // All new tensor allocations should happen after this
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream, stream_guard);

    // Check buffer size
    const auto send_buffer_offset =
        afd and not hybrid_afd ? 0 : get_send_buffer_offset(num_max_tokens_per_rank, hidden, num_topk, false);

    // The linked list retains the channel count in both modes.
    const auto [num_channels, list_len, list_width] = get_shape<3>(channel_linked_list);
    EP_HOST_ASSERT(num_channels > 0 and num_channels % num_launch_sms == 0 and
                   num_channels / num_launch_sms <= kNumMaxChannelsPerSM and
                   "Invalid dispatch handle channel count");
    const int num_channels_per_sm = num_channels / num_launch_sms;
    const auto num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels);
    const auto num_max_forwarded_tokens = max_num_scaleout_ranks > 1 ? topo.num_scaleout_ranks * num_max_tokens_per_channel + 1 : 0;
    const bool needs_batch_vote = not afd and max_num_scaleout_ranks == 1 and
        num_max_tokens_per_rank > kNumMaxSeparateCombineTokens;
    if (needs_batch_vote) {
        EP_HOST_ASSERT(token_metadata_at_forward.dim() == 1 and token_metadata_at_forward.numel() == 1 and
                       "Direct combine requires the batch-size decision from its dispatch handle");
    } else {
        const auto [channels, rows, width] = get_shape<3>(token_metadata_at_forward);
        EP_HOST_ASSERT(channels == num_channels and rows == num_max_forwarded_tokens and width == 2 + num_topk * 2);
    }
    EP_HOST_ASSERT(token_metadata_at_forward.is_cuda() and token_metadata_at_forward.is_contiguous());

    // Per-scaleup-peer-per-channel linked list
    int* channel_linked_list_ptr = channel_linked_list.data_ptr<int>();
    EP_HOST_ASSERT(list_len == num_max_forwarded_tokens and list_width == topo.num_scaleup_ranks);
    EP_HOST_ASSERT(channel_linked_list.is_cuda() and channel_linked_list.is_contiguous());

    torch::Tensor combined_x;
    std::optional<torch::Tensor> token_result_imm_completions;
    // Protect queued reads and writes through epilogue setup and return-value construction.
    const int exceptions_on_entry = std::uncaught_exceptions();
    auto preserve_combine_on_failure = c10::make_scope_exit([&] {
        if (std::uncaught_exceptions() > exceptions_on_entry) {
            for (const auto* tensor : {&x, &src_metadata, &combined_topk_idx,
                                      &psum_num_recv_tokens_per_scaleup_rank,
                                      &token_metadata_at_forward, &channel_linked_list})
                tensor->record_stream(comm_stream);
            for (const auto* tensor : {&bias_0, &bias_1})
                if (tensor->has_value())
                    tensor->value().record_stream(comm_stream);
            if (token_result_imm_completions)
                token_result_imm_completions->record_stream(comm_stream);
            if (combined_x.defined())
                combined_x.record_stream(comm_stream);
        }
    });

    const layout::CombineRecvBuffers recv_buffers{
        buffer_ptr,
        afd ? nullptr : get_small_combine_buffer(num_max_tokens_per_rank, hidden, num_topk),
        token_metadata_at_forward.data_ptr<int>()};
    // Push data into remote buffers
    launch_combine(
        x.data_ptr(),
        src_metadata.data_ptr<int>(),
        psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
        channel_linked_list_ptr,
        recv_buffers, math::advance_ptr(buffer_ptr, send_buffer_offset),
        get_topology_ptr(),
        recv_count_is_exact ? num_reduced_tokens : -1,
        num_max_tokens_per_rank,
        hidden,
        num_topk,
        num_gpu_timeout_cycles,
        max_num_scaleout_ranks == 1,
        max_num_scaleup_ranks,
        num_launch_sms,
        num_channels_per_sm,
        jit::device_runtime->get_num_smem_bytes(),
        use_expanded_layout,
        allow_multiple_reduction,
        comm_stream,
        direction);

    // Allocate output tensors
    combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
    if (max_num_scaleout_ranks > 1 and direction != kSend)
        token_result_imm_completions = torch::empty({num_combined_tokens}, x.options().dtype(torch::kByte));

    // Combine pushed data
    stream_control_before_epilogue(previous_event_before_epilogue);
    if (direction != kSend) {
        launch_combine_reduce_epilogue(combined_x.data_ptr(),
                                       combined_topk_idx.data_ptr<topk_idx_t>(),
                                       token_result_imm_completions ?
                                           token_result_imm_completions->data_ptr<uint8_t>() :
                                           nullptr,
                                       num_combined_tokens,
                                       num_max_tokens_per_rank,
                                       hidden,
                                       num_experts_per_rank,
                                       num_topk,
                                       num_gpu_timeout_cycles,
                                       recv_buffers,
                                       bias_ptrs[0],
                                       bias_ptrs[1],
                                       get_topology_ptr(),
                                       jit::device_runtime->get_num_sms(),
                                       num_launch_sms,
                                       jit::device_runtime->get_num_smem_bytes(),
                                       max_num_scaleout_ranks == 1,
                                       max_num_scaleup_ranks,
                                       num_channels_per_sm,
                                       use_expanded_layout,
                                       allow_multiple_reduction,
                                       comm_stream,
                                       direction);
    }

    // Stream control
    const auto event = stream_control_epilogue(
        {x, bias_0, bias_1,
         src_metadata,
         combined_topk_idx,
         combined_x, token_result_imm_completions,
         psum_num_recv_tokens_per_scaleup_rank,
         token_metadata_at_forward,
         channel_linked_list},
        compute_stream,
        allocate_on_comm_stream, async_with_compute_stream);
    return {combined_x, event};
}

void register_apis(pybind11::module_& m) {
    jit::register_apis(m);

    pybind11::class_<EventHandle>(m, "EventHandle")
        .def(pybind11::init<>())
        .def("current_stream_wait", &EventHandle::current_stream_wait);

    pybind11::enum_<BufferRole>(m, "BufferRole")
        .value("REGULAR", BufferRole::Regular)
        .value("ATTENTION", BufferRole::Attention)
        .value("FFN", BufferRole::FFN);

    pybind11::class_<buffer>(m, "ElasticBuffer")
        .def(pybind11::init<bool, bool, bool, int, int, bool, int, int, int, int, int, std::string, int, int, int, int, int, int, BufferRole, int, int>())
        .def_property_readonly("num_bytes", &buffer::get_num_bytes)
        .def("destroy", &buffer::destroy)
        .def("get_comm_stream", &buffer::get_comm_stream)
        .def("update_topology_masks", &buffer::update_topology_masks)
        .def("get_mode", &buffer::get_mode)
        .def("get_topology_masks", &buffer::get_topology_masks)
        .def("get_active_ranks", &buffer::get_active_ranks)
        .def("get_rank_mapping", &buffer::get_rank_mapping)
        .def("get_local_agent_name", &buffer::get_local_agent_name)
        .def("get_local_metadata", [](const buffer& self) { return pybind11::bytes(self.get_local_metadata()); })
        .def("get_local_peer_info", &buffer::get_local_peer_info)
        .def("connect_ranks", &buffer::connect_ranks)
        .def("get_connected_ranks", &buffer::get_connected_ranks)
        .def("read_profile", &buffer::read_profile)
        .def("barrier", &buffer::barrier)
        .def("dispatch", &buffer::dispatch)
        .def("combine", &buffer::combine);
    m.def("calculate_elastic_buffer_size", [](int scaleout, int scaleup, int tokens, int hidden,
                                              int topk, bool fp8, bool multiple_reduction, int slots) {
        return buffer::calculate_buffer_size(scaleout, scaleup, tokens, hidden, topk,
                                             fp8, multiple_reduction, slots);
    });
    m.def("calculate_elastic_buffer_size", &buffer::calculate_buffer_size);
}

}  // namespace nixl::runtime::ep::elastic
