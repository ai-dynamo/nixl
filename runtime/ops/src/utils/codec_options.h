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

#include "codec_storage.h"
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
inline constexpr size_t max_chunks_per_descriptor = 1024;

struct codecBackend {
    nixlBackendH *handle;
    nixl_mem_list_t mems;
    nixl_b_params_t params;
    const nixl::detail::StorageCodec *storage = nullptr;
};

using codec_map_t = std::unordered_map<nixl_backend_t, codecBackend>;

struct codecOptions {
    nixl_backend_t type;
    nixl_opt_args_t args;
    size_t alignment = 1;
    size_t granularity = 1;
    size_t decodeBatchSize = 1;
    const nixl::detail::StorageCodec *storage = nullptr;
};

[[nodiscard]] bool
validCodecRequirements(const nixl_b_params_t &params, bool whole_block_storage);

[[nodiscard]] size_t
payloadAlignment(const codec_map_t &codecs, nixl_mem_t mem);

[[nodiscard]] nixl_status_t
resolveCodec(const codec_map_t &codecs, const nixl::ops::opElement &element, codecOptions &out);

[[nodiscard]] nixl_status_t
resolvePeerCodec(const codec_map_t &codecs,
                 const nixl_backend_t &type,
                 std::string_view parameters,
                 nixl_mem_t mem,
                 codecOptions &out);

[[nodiscard]] bool
supportsMemory(const codec_map_t &codecs, const codecOptions &codec, nixl_mem_t mem);

[[nodiscard]] size_t
encodedExtent(const nixl_xfer_entry_events_t &events, size_t capacity);

} // namespace nixlOperations

#endif
