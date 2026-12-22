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
#ifndef NIXL_RUNTIME_OPS_SRC_UTILS_STORAGE_HEADER_H
#define NIXL_RUNTIME_OPS_SRC_UTILS_STORAGE_HEADER_H

#include "codec_options.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace nixlOperations {

inline constexpr size_t storage_header_slot_bytes = 64 * 1024;
inline constexpr size_t storage_header_slots = 64;
inline constexpr size_t storage_read_header_batch_size = 4;
inline constexpr size_t storage_file_alignment = 4096;
inline constexpr size_t aligned_storage_header_bytes = 3 * storage_file_alignment;
inline constexpr size_t storage_payload_alignment = 8;
inline constexpr std::array<char, 4> storage_magic{'N', 'X', 'S', 'T'};
inline constexpr uint16_t storage_header_version = 1;
// Same aligned file layout, with one independently relocatable codec block per chunk.
inline constexpr uint16_t whole_block_storage_header_version = 3;
inline constexpr size_t storage_codec_name_bytes = 64;
inline constexpr uint32_t storage_raw_flag = uint32_t{1} << 31;

struct storedChunk {
    uint32_t plainBytes = 0;
    uint32_t wireBytesAndRaw = 0;
};

// Integer fields are little endian. The codec applies to every chunk without the raw bit.
struct storageHeader {
    std::array<char, 4> magic = storage_magic;
    uint16_t version = 0;
    uint16_t headerBytes = 0;
    uint64_t plainBytes = 0;
    std::array<char, storage_codec_name_bytes> codec{};
    std::array<storedChunk, max_chunks_per_descriptor> chunks{};
};

inline constexpr size_t storage_header_bytes = sizeof(storageHeader);
static_assert(std::is_trivially_copyable_v<storageHeader>);
static_assert(offsetof(storageHeader, version) == 4);
static_assert(offsetof(storageHeader, headerBytes) == 6);
static_assert(offsetof(storageHeader, plainBytes) == 8);
static_assert(storage_header_bytes == 8272);
static_assert(storage_header_bytes < aligned_storage_header_bytes);
static_assert(payload_slot_bytes % storage_file_alignment == 0);
static_assert(storage_read_header_batch_size * aligned_storage_header_bytes <=
              storage_header_slot_bytes);
static_assert(storage_file_alignment % alignof(storageHeader) == 0);
static_assert(storage_header_slot_bytes % storage_file_alignment == 0);
static_assert(payload_slot_bytes < storage_raw_flag);

} // namespace nixlOperations

#endif
