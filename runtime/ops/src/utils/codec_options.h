/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef NIXL_RUNTIME_OPS_SRC_UTILS_CODEC_OPTIONS_H
#define NIXL_RUNTIME_OPS_SRC_UTILS_CODEC_OPTIONS_H

#include "nixl_operations_agent_types.h"

#include <string_view>

namespace nixlOperations {

inline constexpr size_t payload_slot_bytes = 32 * 1024 * 1024;
inline constexpr size_t symmetric_send_slots = 2;
inline constexpr size_t symmetric_receive_slots = 2;
inline constexpr size_t symmetric_payload_slots = symmetric_send_slots + symmetric_receive_slots;
inline constexpr size_t storage_payload_slots = 4;
inline constexpr size_t payload_slot_count = symmetric_payload_slots + storage_payload_slots;
inline constexpr size_t payload_slot_stride = 2;
inline constexpr size_t storage_payload_first_slot = 1;

struct codecBackend {
    nixlBackendH *handle;
    nixl_mem_list_t mems;
    nixl_b_params_t params;
};

using codec_map_t = std::unordered_map<nixl_backend_t, codecBackend>;

[[nodiscard]] bool
validCodecRequirements(const nixl_b_params_t &params);

} // namespace nixlOperations

#endif
