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

#ifndef NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_FRAME_H
#define NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_FRAME_H

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace nixl::nvcomp {

constexpr size_t chunk_bytes = size_t{64} << 10;
constexpr size_t max_compressed_chunk_bytes = chunk_bytes * 3 / 2;
constexpr size_t max_plain_bytes = size_t{64} << 30;
constexpr size_t frame_alignment = 16;
constexpr uint32_t frame_magic = 0x564e584e; // NXNV
constexpr uint16_t frame_version = 1;

enum class phase_action : uint16_t {
    COMPRESS = 0,
    COPY = 1,
};

struct phaseHeader {
    uint32_t magic;
    uint16_t version;
    phase_action action;
    uint64_t payloadSize;
    uint64_t originalSize;
    uint64_t numChunks;
};

// CUDA writes these fields and the uint64_t chunk tables in little-endian order.
static_assert(std::endian::native == std::endian::little && sizeof(size_t) == sizeof(uint64_t));
static_assert(sizeof(phaseHeader) == 32 && offsetof(phaseHeader, version) == 4 &&
              offsetof(phaseHeader, action) == 6 && offsetof(phaseHeader, payloadSize) == 8 &&
              offsetof(phaseHeader, originalSize) == 16 && offsetof(phaseHeader, numChunks) == 24);

constexpr size_t
phaseOneBytes(size_t plain_bytes) {
    // The validated length is at most 64 GiB. Round two thirds up before taking whole chunks.
    return ((plain_bytes * 2 + 2) / 3) / chunk_bytes * chunk_bytes;
}

constexpr size_t
chunkCount(size_t plain_bytes) {
    return (plain_bytes + chunk_bytes - 1) / chunk_bytes;
}

constexpr size_t
tableBytes(size_t chunks) {
    return 2 * sizeof(uint64_t) * chunks;
}

constexpr size_t
alignUp(size_t size, size_t alignment) {
    return (size + alignment - 1) & ~(alignment - 1);
}

constexpr bool
fits(size_t capacity, size_t payload_bytes, size_t chunks = 0, size_t stride = 0) {
    if (capacity < sizeof(phaseHeader) || payload_bytes > capacity - sizeof(phaseHeader)) {
        return false;
    }
    // Bound the tables plus reserved output for each chunk without multiplying by its count.
    constexpr size_t table_entry_bytes = 2 * sizeof(uint64_t);
    return chunks == 0 ||
        (stride <= std::numeric_limits<size_t>::max() - table_entry_bytes &&
         chunks <= (capacity - sizeof(phaseHeader) - payload_bytes) / (table_entry_bytes + stride));
}

constexpr std::optional<phase_action>
selectTail(size_t remaining, size_t plain_bytes, size_t chunk_stride) {
    if (fits(remaining, 0, chunkCount(plain_bytes), chunk_stride)) {
        return phase_action::COMPRESS;
    }
    if (fits(remaining, plain_bytes)) {
        return phase_action::COPY;
    }
    return std::nullopt;
}

} // namespace nixl::nvcomp

#endif
