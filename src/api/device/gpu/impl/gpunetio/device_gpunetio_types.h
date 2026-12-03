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

constexpr uint32_t device_view_abi_version = 3;
constexpr uint32_t device_view_role_local = 1;
constexpr uint32_t device_view_role_remote = 2;
constexpr uint32_t local_peer_slot = ~uint32_t{0};
constexpr uint32_t remote_peer_slot = 0;

constexpr uint32_t lane_phase_idle = 0;
constexpr uint32_t lane_phase_posting = 1;
constexpr uint32_t lane_phase_posted = 2;
constexpr uint32_t lane_phase_failed = 3;
constexpr uint32_t lane_phase_scalar = 4;

struct alignas(16) DeviceLane {
    doca_gpu_dev_verbs_qp *qp;
    alignas(8) uint64_t generation;
    // One past the last accepted standard-operation ticket.
    alignas(8) uint64_t active_ticket;
    // First ticket whose completion has not been checked successfully.
    alignas(8) uint64_t next_retire;
    alignas(4) uint32_t phase;
    alignas(4) uint32_t failed;
    // Standard GET queue capacity, stored by the first GET whose QP checks pass and 0 until
    // then. The host never sets it. It takes what was tail padding, which hosts zero.
    alignas(4) uint32_t capacity;
};

// Each prepared context retains a selected lane for the batch extension.
// Standard operations select from the shared channel array at call time.
struct DeviceContext {
    DeviceLane *lane;
    DeviceLane *channels;
    uint32_t channel_count;
};

struct ViewElem {
    uint64_t base;
    uint64_t length;
    uint32_t key;
    uint32_t peer_slot;
    uint32_t valid;
    uint32_t reserved;
};

struct DeviceView {
    uint32_t abi_version;
    uint32_t role;
    uint64_t count;
    uint64_t context_cookie;
    uint32_t execution_gpu;
    uint32_t reserved;
    const ViewElem *elems;
    DeviceContext *context;
};

struct StatusPayload {
    DeviceLane *lane;
    uint64_t ticket;
    int32_t cached_status;
    uint32_t initialized;
};

static_assert(sizeof(ViewElem) == 32);
static_assert(sizeof(StatusPayload) == 24);
static_assert(sizeof(StatusPayload) <= 60);
static_assert(sizeof(DeviceLane) == 48);
static_assert(offsetof(DeviceLane, capacity) == 40);
static_assert(alignof(DeviceLane) >= 16);
static_assert(std::is_standard_layout_v<DeviceLane>);
static_assert(std::is_trivial_v<DeviceLane>);
static_assert(std::is_standard_layout_v<DeviceContext>);
static_assert(std::is_trivial_v<DeviceContext>);
static_assert(std::is_standard_layout_v<DeviceView>);
static_assert(std::is_trivial_v<DeviceView>);

} // namespace nixl::gpu::impl::gpunetio

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_TYPES_H
