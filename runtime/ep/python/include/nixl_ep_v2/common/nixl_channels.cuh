// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <cuda_runtime.h>

namespace nixl::runtime::ep::elastic::comm {

// Stripe data QPs across blocks, reserving channel 0 for notify traffic.
__host__ __device__ __forceinline__ int get_nixl_channel_idx(
    const int sm_idx, const int warp_in_sm_idx, const int num_active_sms, const int num_nixl_channels) {
    const int nixl_data_channels = num_nixl_channels - 1;
    if (num_active_sms <= nixl_data_channels) {
        const int count = nixl_data_channels / num_active_sms + (sm_idx < nixl_data_channels % num_active_sms);
        return 1 + sm_idx + (warp_in_sm_idx % count) * num_active_sms;
    }
    return 1 + (warp_in_sm_idx * num_active_sms + sm_idx) % nixl_data_channels;
}

// In both mappings the first logical channel to use data QP q is q - 1.
__host__ __device__ __forceinline__ bool owns_signal_cursor(
    const int sm_idx, const int warp_in_sm_idx, const int num_active_sms, const int nixl_data_channels) {
    return warp_in_sm_idx * num_active_sms + sm_idx < nixl_data_channels;
}

}  // namespace nixl::runtime::ep::elastic::comm
