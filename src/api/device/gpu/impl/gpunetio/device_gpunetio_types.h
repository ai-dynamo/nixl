/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_TYPES_H
#define NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_TYPES_H

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Keep this header CUDA- and DOCA-header-free: host preparation and CUDA
// consumers share these POD layouts.  The complete type is required only by
// device_gpunetio_compat.cuh.
struct doca_gpu_dev_verbs_qp;

namespace nixl::gpu::impl::gpunetio {

constexpr uint32_t gpunetio_device_view_abi_version = 5;
// Every view layout since ABI 3 is at least this long: standard operations read only the
// first gpunetio_device_view_min_size bytes of a view before checking its abi_version.
constexpr size_t gpunetio_device_view_min_size = 48;
constexpr uint32_t gpunetio_device_view_role_local = 1;
constexpr uint32_t gpunetio_device_view_role_remote = 2;
constexpr uint32_t gpunetio_local_peer_slot = ~uint32_t{0};
constexpr uint32_t gpunetio_remote_peer_slot = 0;

constexpr uint32_t gpunetio_lane_phase_idle = 0;
constexpr uint32_t gpunetio_lane_phase_posting = 1;
constexpr uint32_t gpunetio_lane_phase_posted = 2;
constexpr uint32_t gpunetio_lane_phase_failed = 3;
constexpr uint32_t gpunetio_lane_phase_scalar = 4;
// Tail WQEs have been enqueued with flags::defer or a manual batch and still need a doorbell.
constexpr uint32_t gpunetio_lane_phase_posted_unpublished = 5;

struct alignas(16) GpunetioDeviceLane {
    doca_gpu_dev_verbs_qp *qp;
    alignas(8) uint64_t generation;
    // One past the last accepted standard-operation ticket.
    alignas(8) uint64_t active_ticket;
    // First ticket whose completion has not been checked successfully.
    alignas(8) uint64_t next_retire;
    alignas(4) uint32_t phase;
    alignas(4) uint32_t failed;
    // Standard GET/PUT queue capacity, cached only for a need_mcst=false QP.
    // MCST QPs keep it zero so later GETs recheck consistency. The host initializes it to zero.
    alignas(4) uint32_t capacity;
    // Set by the host when this lane's QP owns a BlueFlame UAR. DOCA 3.6
    // exports a BF QP with the generic GPU doorbell tag, so the device cannot
    // infer the notification mechanism from nic_handler alone.
    alignas(4) uint32_t blue_flame;
};

// Each prepared context retains a selected lane for the batch extension.
// Standard operations select from the shared channel array at call time.
struct GpunetioDeviceContext {
    GpunetioDeviceLane *lane;
    GpunetioDeviceLane *channels;
    uint32_t channel_count;
};

struct GpunetioViewElem {
    uint64_t base;
    uint64_t length;
    uint32_t key;
    uint32_t peer_slot;
    uint32_t valid;
    uint32_t reserved;
};

struct GpunetioDeviceView {
    uint32_t abi_version;
    uint32_t role;
    uint64_t count;
    uint64_t context_cookie;
    uint32_t execution_gpu;
    // Copies of context->channel_count and context->channels: standard operations reach
    // their lane without loading the context first.
    uint32_t channel_count;
    const GpunetioViewElem *elems;
    GpunetioDeviceLane *channels;
    // ABI 3 and 4 views end here. Read this field, and any field added after it, only once
    // abi_version matches.
    GpunetioDeviceContext *context;
};

struct GpunetioStatusPayload {
    GpunetioDeviceLane *lane;
    uint64_t ticket;
    int32_t cached_status;
    uint32_t initialized;
};

static_assert(sizeof(GpunetioViewElem) == 32);
static_assert(sizeof(GpunetioStatusPayload) == 24);
static_assert(sizeof(GpunetioStatusPayload) <= 60);
static_assert(sizeof(GpunetioDeviceLane) == 48);
static_assert(offsetof(GpunetioDeviceLane, capacity) == 40);
static_assert(offsetof(GpunetioDeviceLane, blue_flame) == 44);
static_assert(alignof(GpunetioDeviceLane) >= 16);
static_assert(std::is_standard_layout_v<GpunetioDeviceLane>);
static_assert(std::is_trivial_v<GpunetioDeviceLane>);
static_assert(std::is_standard_layout_v<GpunetioDeviceContext>);
static_assert(std::is_trivial_v<GpunetioDeviceContext>);
static_assert(std::is_standard_layout_v<GpunetioDeviceView>);
static_assert(std::is_trivial_v<GpunetioDeviceView>);
static_assert(offsetof(GpunetioDeviceView, context) == gpunetio_device_view_min_size);

} // namespace nixl::gpu::impl::gpunetio

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_TYPES_H
