// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "buffer_base.hpp"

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

int64_t BufferBase::workspace_bytes() {
    return math::align<int64_t>(layout::WorkspaceLayout::get_num_bytes(), kNumAlignmentBytes);
}

void BufferBase::validate_shape(const BufferShape& shape) {
    EP_HOST_ASSERT(0 < shape.max_num_scaleout_ranks and shape.max_num_scaleout_ranks <= topology::kNumMaxScaleoutRanksCap and
                   0 < shape.max_num_scaleup_ranks and shape.max_num_scaleup_ranks <= topology::kNumMaxScaleupRanksCap and
                   "Bad declared maximum world");
    EP_HOST_ASSERT(shape.num_max_tokens_per_rank > 0 and shape.hidden > 0 and shape.num_topk > 0 and shape.num_topk <= 32);
    EP_HOST_ASSERT(get_max_num_fp8_sf_packs(shape.hidden) * sizeof(sf_pack_t) <= shape.hidden);
}

BufferBase::BufferBase(const BufferConfig& config, int64_t num_bytes, int64_t min_peer_region_bytes):
    config(config),
    max_num_ranks(config.shape.max_num_scaleout_ranks * config.shape.max_num_scaleup_ranks),
    num_bytes(num_bytes),
    comm_stream(get_global_comm_stream()) {
    const auto world_rank = config.world_rank;
    const auto num_workspace_bytes = workspace_bytes();
    EP_HOST_ASSERT(2 <= config.num_launch_sms and config.num_launch_sms <= topology::kNumMaxLaunchSMs and config.num_launch_sms % 2 == 0 and
                   "`num_launch_sms` must be even, between 2 and 64");

    EP_HOST_ASSERT(0 <= world_rank and world_rank < max_num_ranks and
                   "World rank is outside the declared maximum world");

    // All declared slots must fit, including currently inactive ranks.
    EP_HOST_ASSERT(0 < config.num_experts_per_rank and
                   "The number of physical expert slots per rank must be positive");
    EP_HOST_ASSERT(static_cast<int64_t>(max_num_ranks) * config.num_experts_per_rank <= layout::WorkspaceLayout::kNumMaxExperts and
                   "The declared maximum world's physical expert slots exceed workspace capacity");

    EP_HOST_ASSERT(num_bytes > 0 and num_bytes % kNumAlignmentBytes == 0);
    NIXL_DEBUG << "Initializing NIXL runtime ep buffer with " << num_bytes << " bytes at world rank " << world_rank;

    const auto required_notifs = config.shape.max_num_scaleout_ranks > 1 ?
        required_notif_per_channel(config.shape.num_max_tokens_per_rank, config.num_launch_sms, config.num_nixl_channels) : 0;

    // One symmetric region includes the output slots so peers can address them over NVLink.
    this->nixl_context = std::make_shared<nixl::NIXLEPContext>(
        config.agent_name_prefix + "_" + std::to_string(world_rank), world_rank, max_num_ranks,
        config.shape.max_num_scaleup_ranks, num_workspace_bytes + num_bytes, config.num_nixl_channels, required_notifs,
        min_peer_region_bytes);
    workspace = this->nixl_context->region_base();

    // Topology descriptor (`EPTopology`); Python derives its mode from the active domains.
    topology_tensor = torch::empty({static_cast<int64_t>(sizeof(topology::EPTopology))},
                                   torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA));

    if (config.shape.max_num_scaleout_ranks > 1) {
        completion_usage_tensor = torch::empty({max_num_ranks, config.num_nixl_channels, static_cast<int64_t>(sizeof(topology::CompletionUsageState))},
                                               topology_tensor.options());
        token_result_imm_completions = torch::empty({config.shape.num_max_tokens_per_rank}, topology_tensor.options());
    }

    // Fixed device addresses let captured kernels use a newly activated rank mapping.
    rank_mapping_tensor = torch::empty({2, max_num_ranks}, torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA));
    prepared_rank_maps.resize(2 * max_num_ranks);
    committed_rank_maps.resize(2 * max_num_ranks);

    // Timeout
    this->num_gpu_timeout_cycles = static_cast<int64_t>(config.num_gpu_timeout_secs);
    this->num_gpu_timeout_cycles *= jit::device_runtime->get_clock_rate();
    // Compile during setup so the first barrier never triggers compilation.
    build_barrier(config.shape.max_num_scaleout_ranks == 1, config.shape.max_num_scaleup_ranks, num_gpu_timeout_cycles);

    // Assign workspaces and buffers
    buffer_ptr = static_cast<uint8_t*>(workspace) + num_workspace_bytes;
    CUDA_RUNTIME_CHECK(cudaMemset(workspace, 0, num_workspace_bytes));

    if (jit::Compiler::profiling_enabled()) {
        const auto workspace_layout = layout::WorkspaceLayout(workspace);
        const int num_blocks = std::max(config.num_launch_sms, jit::device_runtime->get_num_sms());
        const int num_warps = jit::device_runtime->get_max_warps_per_block();
        profile_storage = torch::empty({profile::kNumPhases, num_blocks, num_warps},
                                       torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
        CUDA_RUNTIME_CHECK(cudaMemset(profile_storage.data_ptr(), 0, profile_storage.nbytes()));
        const profile::Header profile_header{profile_storage.data_ptr<int64_t>(), num_blocks, num_warps};
        CUDA_RUNTIME_CHECK(cudaMemcpy(workspace_layout.get_profile_header(), &profile_header,
                                      sizeof(profile_header), cudaMemcpyHostToDevice));
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    }
}

void BufferBase::finish_initialization(const topology::EPTopology& initial) {
    // The initial singleton has no live peers. A failed upload unwinds owned resources.
    publish_topology(initial, at::cuda::getCurrentCUDAStream());
    // Allocate host workspaces
    CUDA_RUNTIME_CHECK(cudaMallocHost(&host_workspace, layout::WorkspaceLayout::kNumHostBytes, cudaHostAllocMapped));
    std::memset(host_workspace, 0, layout::WorkspaceLayout::kNumHostBytes);

    initialized = true;
}

BufferBase::~BufferBase() noexcept {
    if (not initialized)
        return;
    if (not config.explicitly_destroy and not destroyed)
        destroy();

    if (not destroyed) {
        NIXL_WARN << "`destroy()` is not called before NIXL runtime ep buffer destruction, which can leak resources.";
    }
}

void BufferBase::destroy() noexcept {
    if (destroyed)
        return;

    // Finalization attempts local synchronization and every resource release, warning on failure.
    nixl_context->finalize();

    // Deallocate host workspaces
    warn_cuda_cleanup("free host workspace", cudaFreeHost(host_workspace));
    host_workspace = nullptr;
    profile_storage = torch::Tensor();
    completion_usage_tensor = torch::Tensor();
    token_result_imm_completions = torch::Tensor();

    // Cannot use anymore
    destroyed = true;
}

torch::Stream BufferBase::get_comm_stream() const {
    return comm_stream;
}

topology::EPTopology BufferBase::prepare_topology(int mode, uint32_t scaleout_mask,
                                                  const std::vector<uint64_t>& scaleup_mask_words) {
    EP_HOST_ASSERT(c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None and
                   "Topology updates must run outside CUDA-graph capture, between launches");
    EP_HOST_ASSERT(scaleup_mask_words.size() <= static_cast<size_t>(topology::kNumScaleupMaskWords) and
                   "The position mask exceeds `kNumMaxScaleupRanksCap` bits");
    topology::ScaleupMask scaleup_mask = {};
    for (size_t i = 0; i < scaleup_mask_words.size(); ++ i)
        scaleup_mask.words[i] = scaleup_mask_words[i];
    EP_HOST_ASSERT(mode == topology::kModeDirect or mode == topology::kModeHybrid);
    EP_HOST_ASSERT((config.shape.max_num_scaleout_ranks > 1 or mode == topology::kModeDirect) and
                   "A buffer with max_num_scaleout_ranks=1 reserves no scale-out storage; use direct mode");
    EP_HOST_ASSERT(scaleout_mask != 0 and scaleup_mask.popc() > 0 and "No rank is active");
    const int num_scaleout_ranks = 32 - __builtin_clz(scaleout_mask);
    const int num_scaleup_ranks = scaleup_mask.extent();
    EP_HOST_ASSERT(num_scaleout_ranks <= config.shape.max_num_scaleout_ranks and num_scaleup_ranks <= config.shape.max_num_scaleup_ranks and
                   "The world exceeds the declared maximum (`max_num_scaleout_ranks` / `max_num_scaleup_ranks`)");
    topology::EPTopology next{};
    next.mode = static_cast<topology::Mode>(mode);
    next.num_scaleout_ranks = num_scaleout_ranks;
    next.num_scaleup_ranks = num_scaleup_ranks;
    const auto& world_to_slot = nixl_context->get_world_to_slot();
    const int self_slot = world_to_slot[nixl_context->world_rank];
    next.scaleout_rank_idx = self_slot / config.shape.max_num_scaleup_ranks;
    next.scaleup_rank_idx = self_slot % config.shape.max_num_scaleup_ranks;
    next.slot_to_world = rank_mapping_tensor.data_ptr<int>() + max_num_ranks;
    next.scaleout_mask = scaleout_mask;
    next.scaleup_mask = scaleup_mask;
    next.transport = nixl_context->get_device_context_ptr();
    next.completion_usage = completion_usage_tensor.defined() ?
        static_cast<topology::CompletionUsageState*>(completion_usage_tensor.data_ptr()) : nullptr;
    EP_HOST_ASSERT((mode == topology::kModeHybrid or next.num_active_scaleout_ranks() == 1) and
                   "Direct mode needs exactly one active NVLink domain");

    // Stage both rows before transport commit. Every role uses the same inverse map for peer access.
    std::fill(prepared_rank_maps.begin(), prepared_rank_maps.end(), -1);
    auto* routing = prepared_rank_maps.data();
    auto* slot_to_world = routing + max_num_ranks;
    for (int wr = 0; wr < max_num_ranks; ++ wr)
        if (world_to_slot[wr] >= 0)
            slot_to_world[world_to_slot[wr]] = wr;

    // An active rank requires every active peer in its logical membership; the transport chooses the endpoints.
    if (next.is_active()) {
        for (int d = 0; d < next.num_scaleout_ranks; ++ d) for (int k = 0; k < next.num_scaleup_ranks; ++ k) {
            const int wr = slot_to_world[d * config.shape.max_num_scaleup_ranks + k];
            if (next.is_active(d, k) and (wr < 0 or not nixl_context->is_connected(wr)))
                EP_HOST_UNREACHABLE(absl::StrFormat("Rank %d requests domain %d, position %d without a connected peer: call `connect_ranks` first", nixl_context->world_rank, d, k));
        }
    }
    return next;
}

bool BufferBase::retire_inactive_peers(const std::vector<int>& disconnect_ranks) {
    if (disconnect_ranks.empty() or topology_host.is_active())
        return false;
    EP_HOST_ASSERT(c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None and
                   "Topology updates must run outside CUDA-graph capture, between launches");
    nixl_context->disconnect_ranks(disconnect_ranks, topology_host, at::cuda::getCurrentCUDAStream());
    return true;
}

void BufferBase::commit_topology(const topology::EPTopology& next, const std::vector<int>& disconnect_ranks) {
    if (next.is_active())
        for (const int wr: disconnect_ranks) {
            const int slot = 0 <= wr and wr < max_num_ranks ? nixl_context->get_world_to_slot()[wr] : -1;
            EP_HOST_ASSERT((slot < 0 or not next.is_active(slot / config.shape.max_num_scaleup_ranks, slot % config.shape.max_num_scaleup_ranks)) and
                           "Disconnecting peers must be excluded from the requested active topology");
        }
    const auto stream = at::cuda::getCurrentCUDAStream();
    // Activate prepared transport views before publishing the topology.
    if (disconnect_ranks.empty())
        nixl_context->commit(next, stream);
    else
        nixl_context->disconnect_ranks(disconnect_ranks, next, stream);

    // The descriptor may already have changed if the stream dependency fails; do not expose a stale host mirror.
    nixl::mutate_transport_or_abort(nixl_context->world_rank, "topology update", [&] { publish_topology(next, stream); });
}

void BufferBase::publish_topology(const topology::EPTopology& next, const at::cuda::CUDAStream& stream) {
    // The caller drained the old world; publish both rows and the descriptor on the same ordered stream.
    committed_rank_maps.swap(prepared_rank_maps);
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

int BufferBase::get_mode() const {
    return static_cast<int>(topology_host.mode);
}

const topology::EPTopology* BufferBase::get_topology_ptr() const {
    return static_cast<const topology::EPTopology*>(topology_tensor.data_ptr());
}

std::vector<int> BufferBase::get_active_ranks() const {
    const auto world_to_slot = get_rank_mapping();
    std::vector<int> active;
    for (int wr = 0; wr < max_num_ranks; ++ wr) {
        const int slot = world_to_slot[wr];
        if (slot >= 0 and topology_host.is_active(slot / config.shape.max_num_scaleup_ranks, slot % config.shape.max_num_scaleup_ranks))
            active.push_back(wr);
    }
    return active;
}

std::vector<int> BufferBase::get_rank_mapping() const {
    // The first row is specific to the routing scheme. Both buffers share the committed inverse row.
    std::vector<int> mapping(max_num_ranks, -1);
    const auto* slot_to_world = committed_rank_maps.data() + max_num_ranks;
    for (int slot = 0; slot < max_num_ranks; ++ slot)
        if (slot_to_world[slot] >= 0)
            mapping[slot_to_world[slot]] = slot;
    return mapping;
}

std::tuple<uint32_t, std::vector<uint64_t>> BufferBase::get_topology_masks() const {
    std::vector<uint64_t> words(topology_host.scaleup_mask.words, topology_host.scaleup_mask.words + topology::kNumScaleupMaskWords);
    return {topology_host.scaleout_mask, words};
}

const topology::EPTopology& BufferBase::active_rank_topology() const {
    topology_host.check_launch();
    return topology_host;
}

std::string BufferBase::get_local_agent_name() const {
    return nixl_context->get_local_agent_name();
}

std::string BufferBase::get_local_metadata() const {
    pybind11::gil_scoped_release release;
    return nixl_context->get_local_metadata();
}

BufferBase::peer_info_t BufferBase::get_local_peer_info() const {
    const auto info = nixl_context->get_local_peer_info();
    return {info.region_base, info.device_id, info.world_rank, info.num_region_bytes};
}

void BufferBase::connect_ranks(const std::vector<int>& world_ranks, const std::vector<std::string>& remote_agent_names,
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

std::vector<int> BufferBase::get_connected_ranks() const {
    return nixl_context->get_connected_ranks();
}

std::tuple<torch::Tensor, std::vector<std::string>> BufferBase::read_profile() const {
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

void BufferBase::barrier(bool use_comm_stream, bool with_cpu_sync) const {
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    const auto stream = use_comm_stream ? comm_stream : compute_stream;
    if (use_comm_stream)
        stream_wait(comm_stream, compute_stream);

    // Wait all streams to finish on this GPU
    if (with_cpu_sync)
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

    // Launch GPU barrier
    launch_barrier(get_topology_ptr(), config.shape.max_num_scaleout_ranks == 1, config.shape.max_num_scaleup_ranks, num_gpu_timeout_cycles, stream);

    // Let CPU wait
    if (with_cpu_sync)
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

    // Compute stream should also wait for the barrier
    if (use_comm_stream)
        stream_wait(compute_stream, comm_stream);
}

torch::cuda::CUDAStream BufferBase::stream_control_prologue(const std::optional<EventHandle>& previous_event,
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

void BufferBase::stream_control_before_epilogue(const std::optional<EventHandle>& previous_event_before_epilogue) const {
    if (previous_event_before_epilogue.has_value())
        stream_wait(comm_stream, previous_event_before_epilogue.value());
}

std::optional<EventHandle> BufferBase::stream_control_epilogue(const std::vector<std::optional<torch::Tensor>>& tensors,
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
            for (auto& t: tensors) if (t.has_value() and t->defined()) {
                t->record_stream(compute_stream);
                t->record_stream(comm_stream);
            }
        }
    } else {
        stream_wait(compute_stream, comm_stream);
        // Keep communication-stream allocations alive for subsequent compute-stream consumers.
        if (allocate_on_comm_stream)
            for (auto& t: tensors) if (t.has_value() and t->defined())
                t->record_stream(compute_stream);
    }

    // The CUDA event marking the finishing
    return event;
}

BufferShape BufferBase::exchange_shape(int bucket, int hidden, int topk) const {
    EP_HOST_ASSERT(bucket > 0 and bucket <= config.shape.num_max_tokens_per_rank and
                   "Exchange token bucket exceeds the constructor limit");
    return {config.shape.max_num_scaleout_ranks, config.shape.max_num_scaleup_ranks, bucket, hidden, topk,
            config.shape.allow_multiple_reduction};
}

BufferBase::LayoutBytes BufferBase::dispatch_bytes(const BufferShape& shape, int num_hidden_bytes, int num_sf_packs) {
    const auto& [num_scaleout_ranks, num_scaleup_ranks, num_max_tokens_per_rank, hidden, num_topk, multiple] = shape;
    const auto token_layout = get_dispatch_token_layout(num_hidden_bytes, num_sf_packs, num_topk);

    const auto scaleup_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_scaleup_ranks, num_scaleout_ranks * num_max_tokens_per_rank);
    if (num_scaleout_ranks == 1)
        return {scaleup_recv_buffer.get_num_bytes(), 0, 0};
    const auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, 1, num_max_tokens_per_rank);
    const auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_scaleout_ranks,
        /* num_channels * num_max_tokens_per_channel */ num_max_tokens_per_rank + adaptive::kNumMaxChannels);
    return {scaleup_recv_buffer.get_num_bytes(), scaleout_recv_buffer.get_num_bytes(), scaleout_send_buffer.get_num_bytes()};
}

BufferBase::LayoutBytes BufferBase::combine_bytes(const BufferShape& shape) {
    const auto& [num_scaleout_ranks, num_scaleup_ranks, num_max_tokens_per_rank, hidden, num_topk, allow_multiple_reduction] = shape;
    const auto token_layout = get_combine_token_layout(hidden);

    const int num_tokens_in_scaleup_layout = allow_multiple_reduction ? std::min(num_scaleup_ranks, num_topk) : num_topk;
    const int num_tokens_in_scaleout_layout = allow_multiple_reduction ? std::min(num_scaleout_ranks, num_topk) : num_topk;
    const auto scaleup_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_tokens_in_scaleup_layout, num_scaleout_ranks * num_max_tokens_per_rank);
    if (num_scaleout_ranks == 1)
        return {scaleup_recv_buffer.get_num_bytes(), 0, 0};
    const auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, num_tokens_in_scaleout_layout, num_max_tokens_per_rank);
    const auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, allow_multiple_reduction ? 1 : num_topk,
        /* num_channels * num_scaleout_ranks * num_max_tokens_per_channel */
        num_scaleout_ranks * (num_max_tokens_per_rank + adaptive::kNumMaxChannels));
    return {scaleup_recv_buffer.get_num_bytes(), scaleout_recv_buffer.get_num_bytes(), scaleout_send_buffer.get_num_bytes()};
}

int BufferBase::get_max_num_fp8_sf_packs(int hidden) {
    return math::ceil_div(hidden, 32);
}

int BufferBase::channels_per_sm(const DispatchLayout& layout, int topk) const {
    return get_num_channels_per_sm(layout.hidden(), layout.hidden_bytes(), layout.num_sf_packs, topk,
                                   max_num_ranks * config.num_experts_per_rank, max_num_ranks,
                                   jit::device_runtime->get_num_smem_bytes(), config.prefer_overlap_with_compute,
                                   config.shape.max_num_scaleout_ranks, config.num_launch_sms);
}

DispatchOutput BufferBase::run_dispatch(const DispatchRequest& request) const {
    const auto& [previous_event, previous_event_before_epilogue, async_with_compute_stream, allocate_on_comm_stream] = request.streams;
    const auto& x = request.x;
    const auto& sf = request.sf;
    const auto& topk_idx = request.topk_idx;
    const auto& topk_weights = request.topk_weights;
    const auto& cumulative_local_expert_recv_stats = request.cumulative_local_expert_recv_stats;
    const auto direction = request.direction;
    const auto& topo = active_rank_topology();
    const auto& layout_info = request.layout;
    const int num_topk = request.num_topk;
    const int num_max_tokens_per_rank = request.num_max_tokens_per_rank;
    const int expert_alignment = request.expert_alignment;
    const bool do_expand = request.do_expand, do_zero_padding = request.do_zero_padding;
    const bool do_cpu_sync = request.do_cpu_sync;
    const bool use_tma_aligned_col_major_sf = request.use_tma_aligned_col_major_sf;
    const bool nvfp4 = layout_info.dtype == torch::kByte;
    const int num_cols = layout_info.cols;
    const int num_hidden_bytes = layout_info.hidden_bytes();
    const int num_sf_packs = layout_info.num_sf_packs;
    const int num_local_experts = config.num_experts_per_rank;
    EP_HOST_ASSERT(not do_zero_padding or do_expand);
    EP_HOST_ASSERT(expert_alignment > 0 and num_max_tokens_per_rank > 0 and num_max_tokens_per_rank <= config.shape.num_max_tokens_per_rank);
    EP_HOST_ASSERT(not (nvfp4 and use_tma_aligned_col_major_sf) and "NVFP4 scales must use row-major layout");

    // A receive-only rank participates in the same launch with no outgoing token rows.
    int num_tokens = 0;
    void* sf_ptr = nullptr;
    float* topk_weights_ptr = nullptr;
    int sf_token_stride = 0, sf_hidden_stride = 0;
    if (direction != kRecv) {
        num_tokens = std::get<0>(get_shape<2>(x));
        EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous() and num_hidden_bytes % sizeof(int4) == 0);
        EP_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
        if (sf) {
            const auto [rows, packs] = get_shape<2>(*sf);
            EP_HOST_ASSERT(rows == num_tokens and packs == num_sf_packs);
            EP_HOST_ASSERT(sf->is_cuda() and sf->element_size() == sizeof(sf_pack_t));
            sf_ptr = sf->data_ptr();
            sf_token_stride = sf->stride(0);
            sf_hidden_stride = sf->stride(1);
        }
        const auto [rows, topk] = get_shape<2>(topk_idx);
        EP_HOST_ASSERT(rows == num_tokens and topk == num_topk);
        EP_HOST_ASSERT(topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
        EP_HOST_ASSERT(topk_idx.is_cuda() and topk_idx.is_contiguous());
        if (topk_weights) {
            const auto [weight_rows, weight_topk] = get_shape<2>(*topk_weights);
            EP_HOST_ASSERT(num_tokens == weight_rows and num_topk == weight_topk);
            EP_HOST_ASSERT(topk_weights->is_cuda() and topk_weights->is_contiguous());
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }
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
    const auto output_options = direction == kRecv ? int_options.dtype(layout_info.dtype) : x.options();
    const auto index_options = direction == kRecv ? int_options.dtype(c10::CppTypeToScalarType<topk_idx_t>::value) : topk_idx.options();
    auto zero_copy_enabled = std::optional<torch::Tensor>();
    layout::ZeroCopyDispatch zero_copy{};
    if (request.zero_copy_slot) {
        const auto zero_copy_layout = layout::ZeroCopyLayout(
            static_cast<int64_t>(num_max_tokens_per_rank) * max_num_ranks, num_hidden_bytes, num_sf_packs, num_topk,
            request.zero_copy_slot);
        if (zero_copy_layout.get_num_bytes() <= request.zero_copy_slot_bytes) {
            zero_copy_enabled = torch::empty({}, int_options);
            zero_copy = {zero_copy_layout.get_x(), sf ? zero_copy_layout.get_sf() : nullptr,
                         zero_copy_layout.get_topk_idx(), request.with_weights ? zero_copy_layout.get_topk_weights() : nullptr,
                         zero_copy_layout.get_src_metadata(), zero_copy_enabled->data_ptr<int>()};
        }
    }
    const bool use_zero_copy_slot = zero_copy_enabled.has_value();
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
    auto psum_num_recv_tokens_per_scaleup_rank = torch::empty({config.shape.max_num_scaleup_ranks + 1}, int_options);

    // Decide number of channels by shared memory consumption
    const int num_smem_bytes = jit::device_runtime->get_num_smem_bytes();
    const int num_channels_per_sm = channels_per_sm(layout_info, num_topk);
    NIXL_DEBUG << "NIXL runtime ep buffer uses " << num_channels_per_sm << " channels per SM";
    const int num_channels = config.num_launch_sms * num_channels_per_sm;

    // Retain forwarding capacity for graph mode changes only when multiple domains are possible.
    // The linked list retains the channel dimension even when forwarding is disabled.
    const bool needs_forwarding = config.shape.max_num_scaleout_ranks > 1;
    const auto num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels);
    const int64_t max_linked_list_len = needs_forwarding ? static_cast<int64_t>(num_channels) *
        (static_cast<int64_t>(config.shape.max_num_scaleout_ranks) * num_max_tokens_per_channel + 1) : 0;

    // Forwarded token [channel, token]: source rank/token (0), reserved (1),
    // top-k scale-up peers (2:2+topk), then their destination slots (2+topk:).
    const auto num_max_forwarded_tokens = needs_forwarding ? topo.num_scaleout_ranks * num_max_tokens_per_channel + 1 : 0;
    const auto num_forward_metadata_dims = 2 + num_topk * 2;
    auto token_metadata_at_forward = request.needs_batch_vote ? torch::empty({1}, int_options) : alloc_flat(
        max_linked_list_len * num_forward_metadata_dims,
        {num_channels, num_max_forwarded_tokens, num_forward_metadata_dims});
    int* token_metadata_at_forward_ptr = token_metadata_at_forward.data_ptr<int>();

    // [channel, token, scale-up peer] -> index in combine's input.
    auto channel_linked_list = alloc_flat(
        // Index 0 of the list means the starting item
        max_linked_list_len * config.shape.max_num_scaleup_ranks,
        {num_channels, num_max_forwarded_tokens, topo.num_scaleup_ranks});
    int* channel_linked_list_ptr = channel_linked_list.data_ptr<int>();

    // Clone `topk_idx` for saving in the handle (to prevent users' modification)
    auto copied_topk_idx = std::optional<torch::Tensor>();
    topk_idx_t* copied_topk_idx_ptr = nullptr;
    if (request.do_handle_copy) {
        copied_topk_idx = torch::empty_like(topk_idx);
        copied_topk_idx_ptr = copied_topk_idx->data_ptr<topk_idx_t>();
    }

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
                if (tensor->defined())
                    tensor->record_stream(comm_stream);
            for (const auto* tensor : std::initializer_list<const std::optional<torch::Tensor>*>{
                     &sf, &topk_weights, &copied_topk_idx, &cumulative_local_expert_recv_stats, &zero_copy_enabled})
                if (tensor->has_value())
                    tensor->value().record_stream(comm_stream);
        }
    });
    // Do dispatch into the buffers (with SM limitation)
    launch_dispatch(x.defined() ? x.data_ptr() : nullptr, sf_ptr,
                    topk_idx.defined() ? topk_idx.data_ptr<topk_idx_t>() : nullptr, topk_weights_ptr,
                    copied_topk_idx_ptr,
                    cumulative_local_expert_recv_stats_ptr,
                    psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                    psum_num_recv_tokens_per_expert.data_ptr<int>(),
                    num_unaligned_recv_tokens_per_expert_ptr,
                    token_metadata_at_forward_ptr,
                    num_tokens, num_max_tokens_per_rank,
                    num_hidden_bytes,
                    num_sf_packs, sf_token_stride, sf_hidden_stride,
                    config.num_experts_per_rank, num_topk, expert_alignment,
                    buffer_ptr, math::advance_ptr(buffer_ptr, request.send_offset),
                    host_workspace,
                    get_topology_ptr(),
                    config.shape.max_num_scaleout_ranks, config.shape.max_num_scaleup_ranks,
                    config.num_launch_sms,
                    num_channels_per_sm,
                    num_smem_bytes,
                    num_gpu_timeout_cycles,
                    do_cpu_sync,
                    zero_copy,
                    comm_stream, direction);

    // The public handle retains [0, topk] routing on FFN ranks, even for expanded receives.
    const auto saved_topk = direction == kRecv ? torch::empty({0, num_topk}, index_options)
                                              : copied_topk_idx.value_or(topk_idx);
    if (direction == kSend and topo.mode == topology::kModeDirect) {
        const auto event = stream_control_epilogue(
            {x, sf, topk_idx, topk_weights, copied_topk_idx, psum_num_recv_tokens_per_scaleup_rank,
             psum_num_recv_tokens_per_expert, num_unaligned_recv_tokens_per_expert},
            compute_stream, allocate_on_comm_stream, async_with_compute_stream);
        auto empty_metadata = torch::empty({0, num_topk + 2}, int_options);
        return {{}, {}, {}, {},
                HandleFields{saved_topk, 0, {}, psum_num_recv_tokens_per_scaleup_rank, psum_num_recv_tokens_per_expert,
                             num_unaligned_recv_tokens_per_expert, empty_metadata, token_metadata_at_forward, channel_linked_list},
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
            if (std::chrono::duration_cast<std::chrono::seconds>(now - start_cpu_time).count() > config.num_cpu_timeout_secs)
                throw EPExceptionWithLineInfo("Dispatch CPU wait", get_buffer_info());
        }
    } else if (direction != kSend) {
        // Reserve every source token in each local slot it may select, plus fixed local alignment slack.
        num_recv_tokens = num_max_tokens_per_rank * request.receive_sources;
        const int64_t expanded =
            math::align(int64_t{num_recv_tokens} * std::min(num_topk, num_local_experts) +
                            int64_t{expert_alignment - 1} * num_local_experts,
                        int64_t{expert_alignment});
        EP_HOST_ASSERT(expanded <= std::numeric_limits<int>::max() and
                       "Expanded dispatch receive capacity exceeds INT_MAX");
        num_expanded_tokens = static_cast<int>(expanded);
    }

    // Allocate received tensors
    // `recv_src_metadata` includes source token indices and buffer slot indices
    const auto num_allocated_tokens = do_expand ? num_expanded_tokens : num_recv_tokens;
    const auto output_tensor = [&](void* ptr, const std::vector<int64_t>& shape, const at::TensorOptions& options) {
        // Borrowed views remain valid until this slot is reused or the buffer is destroyed.
        return use_zero_copy_slot ? torch::from_blob(ptr, shape, options) : torch::empty(shape, options);
    };
    torch::Tensor recv_x;
    if (direction != kSend)
        recv_x = output_tensor(zero_copy.x, {num_allocated_tokens, num_cols}, output_options);
    auto recv_sf = std::optional<torch::Tensor>();
    auto recv_topk_idx = std::optional<torch::Tensor>();
    auto recv_topk_weights = std::optional<torch::Tensor>();
    auto recv_src_metadata = output_tensor(zero_copy.src_metadata, {num_recv_tokens, num_topk + 2}, int_options);

    // Optional tensors
    void* recv_sf_ptr = nullptr;
    topk_idx_t* recv_topk_idx_ptr = nullptr;
    float* recv_topk_weights_ptr = nullptr;
    int recv_sf_token_stride = 0, recv_sf_hidden_stride = 0;
    if (direction != kSend and layout_info.scale_dtype) {
        if (not use_tma_aligned_col_major_sf) {
            recv_sf_token_stride = num_sf_packs, recv_sf_hidden_stride = 1;
        } else {
            // TMA-aligned layout for the next GEMM input
            recv_sf_token_stride = 1, recv_sf_hidden_stride = math::align(num_allocated_tokens, kNumAlignedSFPacks);
        }
        const auto scale_options = sf ? sf->options() : int_options.dtype(*layout_info.scale_dtype);
        recv_sf = use_zero_copy_slot ? output_tensor(zero_copy.sf, {num_allocated_tokens, num_sf_packs}, scale_options) :
            torch::empty_strided({num_allocated_tokens, num_sf_packs},
                                {recv_sf_token_stride, recv_sf_hidden_stride}, scale_options);
        recv_sf_ptr = recv_sf->data_ptr();
    }
    if (direction != kSend and not do_expand) {
        recv_topk_idx = output_tensor(zero_copy.topk_idx, {num_allocated_tokens, num_topk}, index_options);
        recv_topk_idx_ptr = recv_topk_idx->data_ptr<topk_idx_t>();
    }
    if (direction != kSend and request.with_weights) {
        const auto weight_options = topk_weights ? topk_weights->options() : int_options.dtype(torch::kFloat);
        recv_topk_weights = do_expand ?
            torch::empty({num_allocated_tokens}, weight_options) :
            output_tensor(zero_copy.topk_weights, {num_allocated_tokens, num_topk}, weight_options);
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
                if (tensor->defined())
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
                                  recv_x.defined() ? recv_x.data_ptr() : nullptr, recv_sf_ptr,
                                  recv_topk_idx_ptr, recv_topk_weights_ptr,
                                  recv_src_metadata.data_ptr<int>(),
                                  channel_linked_list_ptr,
                                  num_unaligned_recv_tokens_per_expert_ptr,
                                  (do_cpu_sync or direction == kSend) ? num_recv_tokens : -1,
                                  config.shape.max_num_scaleout_ranks == 1, config.shape.max_num_scaleup_ranks, num_max_tokens_per_rank,
                                  num_hidden_bytes,
                                  num_sf_packs, recv_sf_token_stride, recv_sf_hidden_stride,
                                  config.num_experts_per_rank, num_topk, expert_alignment,
                                  get_topology_ptr(),
                                  jit::device_runtime->get_num_sms(), config.num_launch_sms,
                                  jit::device_runtime->get_num_smem_bytes(),
                                  num_channels_per_sm,
                                  do_expand, do_zero_padding,
                                  zero_copy.enabled,
                                  comm_stream, direction != kFused);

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

    return {recv_x, recv_sf, recv_topk_idx, recv_topk_weights,
            HandleFields{saved_topk, num_recv_tokens, std::move(num_recv_tokens_per_expert_list),
                         psum_num_recv_tokens_per_scaleup_rank, psum_num_recv_tokens_per_expert,
                         num_unaligned_recv_tokens_per_expert, recv_src_metadata, token_metadata_at_forward, channel_linked_list},
            event};
}

CombineOutput BufferBase::run_combine(const CombineRequest& request) const {
    const auto& [previous_event, previous_event_before_epilogue, async_with_compute_stream, allocate_on_comm_stream] = request.streams;
    const auto& x = request.x;
    const auto& src_metadata = request.src_metadata;
    const auto& combined_topk_idx = request.combined_topk_idx;
    const auto& psum_num_recv_tokens_per_scaleup_rank = request.psum_num_recv_tokens_per_scaleup_rank;
    const auto& token_metadata_at_forward = request.token_metadata_at_forward;
    const auto& channel_linked_list = request.channel_linked_list;
    const auto& bias_0 = request.bias_0;
    const auto& bias_1 = request.bias_1;
    const auto& out = request.out;
    const auto& topo = active_rank_topology();
    const auto direction = request.direction;
    const int hidden = request.hidden, num_topk = request.num_topk;
    const int num_max_tokens_per_rank = request.num_max_tokens_per_rank;
    const bool use_expanded_layout = request.use_expanded_layout;
    EP_HOST_ASSERT(hidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0 and
                   "Combine requires hidden divisible by 256");
    EP_HOST_ASSERT(0 < num_max_tokens_per_rank and num_max_tokens_per_rank <= config.shape.num_max_tokens_per_rank);

    int num_combined_tokens = 0, num_reduced_tokens = 0;
    if (direction != kSend) {
        const auto [tokens, topk] = get_shape<2>(combined_topk_idx);
        EP_HOST_ASSERT(topk == num_topk and tokens <= num_max_tokens_per_rank);
        EP_HOST_ASSERT(combined_topk_idx.is_cuda() and combined_topk_idx.is_contiguous());
        EP_HOST_ASSERT(combined_topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
        num_combined_tokens = tokens;
    }
    if (direction != kRecv) {
        const auto [tokens, cols] = get_shape<2>(x);
        EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous() and x.scalar_type() == torch::kBFloat16 and cols == hidden);
        const auto [rows, width] = get_shape<2>(src_metadata);
        EP_HOST_ASSERT(use_expanded_layout or rows == tokens);
        EP_HOST_ASSERT(width == num_topk + 2);
        EP_HOST_ASSERT(src_metadata.is_cuda() and src_metadata.is_contiguous() and src_metadata.scalar_type() == torch::kInt);
        num_reduced_tokens = request.recv_count_is_exact ? rows : -1;
    }
    const auto [num_psum_slots] = get_shape<1>(psum_num_recv_tokens_per_scaleup_rank);
    EP_HOST_ASSERT(num_psum_slots == config.shape.max_num_scaleup_ranks + 1);
    EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.is_cuda() and psum_num_recv_tokens_per_scaleup_rank.is_contiguous());
    EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.scalar_type() == torch::kInt);
    // Check optional tensors
    const auto bias_opts = std::vector({bias_0, bias_1});
    void* bias_ptrs[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++ i) {
        if (bias_opts[i].has_value()) {
            auto bias = bias_opts[i].value();
            EP_HOST_ASSERT(bias.is_cuda() and bias.dim() == 2 and bias.is_contiguous());
            EP_HOST_ASSERT(bias.scalar_type() == torch::kBFloat16);
            EP_HOST_ASSERT(bias.size(0) == num_combined_tokens and bias.size(1) == hidden);
            bias_ptrs[i] = bias.data_ptr();
        }
    }

    if (out.has_value()) {
        // The epilogue writes dense BF16 rows into the destination.
        EP_HOST_ASSERT(out->dim() == 2);
        EP_HOST_ASSERT(out->size(0) == num_combined_tokens and out->size(1) == hidden);
        EP_HOST_ASSERT(out->device() == x.device() and out->is_contiguous());
        EP_HOST_ASSERT(out->scalar_type() == torch::kBFloat16);
        // The raw write must agree with how PyTorch reads the stored values.
        EP_HOST_ASSERT(not out->is_neg());
        // TMA requires 16-byte alignment, including for contiguous slices.
        EP_HOST_ASSERT(reinterpret_cast<uintptr_t>(out->data_ptr()) % sizeof(int4) == 0);
    }

    // Stream control
    // All new tensor allocations should happen after this
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream, stream_guard);

    // The linked list retains the channel count in both modes.
    const auto [num_channels, list_len, list_width] = get_shape<3>(channel_linked_list);
    EP_HOST_ASSERT(num_channels > 0 and num_channels % config.num_launch_sms == 0 and
                   num_channels / config.num_launch_sms <= kNumMaxChannelsPerSM and
                   "Invalid dispatch handle channel count");
    const int num_channels_per_sm = num_channels / config.num_launch_sms;
    const auto num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels);
    const auto num_max_forwarded_tokens = config.shape.max_num_scaleout_ranks > 1 ? topo.num_scaleout_ranks * num_max_tokens_per_channel + 1 : 0;
    if (request.needs_batch_vote) {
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
    // Protect queued reads and writes through epilogue setup and return-value construction.
    const int exceptions_on_entry = std::uncaught_exceptions();
    auto preserve_combine_on_failure = c10::make_scope_exit([&] {
        if (std::uncaught_exceptions() > exceptions_on_entry) {
            for (const auto* tensor : {&x, &src_metadata, &combined_topk_idx,
                                      &psum_num_recv_tokens_per_scaleup_rank,
                                      &token_metadata_at_forward, &channel_linked_list})
                if (tensor->defined())
                    tensor->record_stream(comm_stream);
            for (const auto* tensor : {&bias_0, &bias_1})
                if (tensor->has_value())
                    tensor->value().record_stream(comm_stream);
            if (combined_x.defined())
                combined_x.record_stream(comm_stream);
        }
    });

    const layout::CombineRecvBuffers recv_buffers{
        buffer_ptr, request.small_combine_buffer, token_metadata_at_forward.data_ptr<int>()};
    // Push data into remote buffers
    launch_combine(
        x.defined() ? x.data_ptr() : nullptr,
        src_metadata.defined() ? src_metadata.data_ptr<int>() : nullptr,
        psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
        channel_linked_list_ptr,
        recv_buffers, math::advance_ptr(buffer_ptr, request.send_offset),
        get_topology_ptr(),
        num_reduced_tokens, num_combined_tokens, num_max_tokens_per_rank,
        hidden, num_topk,
        num_gpu_timeout_cycles,
        config.shape.max_num_scaleout_ranks == 1, config.shape.max_num_scaleup_ranks,
        config.num_launch_sms,
        num_channels_per_sm,
        jit::device_runtime->get_num_smem_bytes(),
        use_expanded_layout, config.shape.allow_multiple_reduction,
        comm_stream, direction);

    stream_control_before_epilogue(previous_event_before_epilogue);
    if (direction != kSend) {
        const auto options = direction == kRecv ? combined_topk_idx.options().dtype(torch::kBFloat16) : x.options();
        combined_x = out.has_value() ? *out : torch::empty({num_combined_tokens, hidden}, options);
        launch_combine_reduce_epilogue(combined_x.data_ptr(),
                                       combined_topk_idx.data_ptr<topk_idx_t>(),
                                       token_result_imm_completions.defined() ? token_result_imm_completions.data_ptr<uint8_t>() : nullptr,
                                       num_combined_tokens, num_max_tokens_per_rank,
                                       hidden,
                                       config.num_experts_per_rank, num_topk,
                                       num_gpu_timeout_cycles,
                                       recv_buffers,
                                       bias_ptrs[0], bias_ptrs[1],
                                       get_topology_ptr(),
                                       jit::device_runtime->get_num_sms(), config.num_launch_sms,
                                       jit::device_runtime->get_num_smem_bytes(),
                                       config.shape.max_num_scaleout_ranks == 1, config.shape.max_num_scaleup_ranks,
                                       num_channels_per_sm,
                                       use_expanded_layout, config.shape.allow_multiple_reduction,
                                       comm_stream, direction);
    }

    // Stream control
    const auto event = stream_control_epilogue(
        {x, bias_0, bias_1,
         src_metadata,
         combined_topk_idx,
         combined_x,
         psum_num_recv_tokens_per_scaleup_rank,
         token_metadata_at_forward,
         channel_linked_list},
        compute_stream,
        allocate_on_comm_stream, async_with_compute_stream);
    return {combined_x, event};
}

void register_jit_apis(pybind11::module_& m) {
    jit::register_apis(m);
}

}  // namespace nixl::runtime::ep::elastic
