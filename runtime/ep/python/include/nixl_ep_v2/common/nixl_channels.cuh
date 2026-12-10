// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <utility>

namespace nixl::runtime::ep::elastic::comm {

// Data channel group for an SM, when every active SM has at least one channel.
__host__ __device__ __forceinline__ std::pair<int, int> get_sm_nixl_channels(
    const int sm_idx, const int num_active_sms, const int nixl_data_channels) {
    const int num_nixl_channels_per_sm = nixl_data_channels / num_active_sms;
    const int num_extra_nixl_channels = nixl_data_channels % num_active_sms;
    const int start = 1 + sm_idx * num_nixl_channels_per_sm +
                      (sm_idx < num_extra_nixl_channels ? sm_idx : num_extra_nixl_channels);
    const int count = num_nixl_channels_per_sm + (sm_idx < num_extra_nixl_channels);
    return {start, count};
}

// Data warps share their SM's group; channel 0 is reserved for notify traffic.
__host__ __device__ __forceinline__ int get_nixl_channel_idx(
    const int sm_idx, const int warp_in_sm_idx, const int num_active_sms, const int num_nixl_channels) {
    const int nixl_data_channels = num_nixl_channels - 1;
    if (num_active_sms <= nixl_data_channels) {
        const auto [start, count] = get_sm_nixl_channels(sm_idx, num_active_sms, nixl_data_channels);
        return start + warp_in_sm_idx % count;
    }
    return 1 + (warp_in_sm_idx * num_active_sms + sm_idx) % nixl_data_channels;
}

// The first local warp using each QP advances its cursor; the first SMs own the wrapped fallback QPs.
__host__ __device__ __forceinline__ bool owns_signal_cursor(
    const int sm_idx, const int warp_in_sm_idx, const int num_active_sms, const int nixl_data_channels) {
    if (num_active_sms <= nixl_data_channels) {
        return warp_in_sm_idx < get_sm_nixl_channels(sm_idx, num_active_sms, nixl_data_channels).second;
    }
    return warp_in_sm_idx == 0 and sm_idx < nixl_data_channels;
}

}  // namespace nixl::runtime::ep::elastic::comm
