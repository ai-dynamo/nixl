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

#ifndef NIXL_SRC_PLUGINS_KVTC_KVTC_LAYOUT_H
#define NIXL_SRC_PLUGINS_KVTC_KVTC_LAYOUT_H

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

// Maps a chunk of a contiguous KV buffer to the kvtc calls that encode it. A block is
// [K plane: T rows x N features][V plane: T rows x N features] in BF16, or only the V plane
// when the key calibration is null. A segment is a maximal run of rows inside one plane of one
// block; each segment is one kvtc_compress / kvtc_decompress call, and the segments' blobs are
// written back to back into the packed slot: at its start without base_addr, after a 32-byte
// chunkHeader with base_addr. planChunk's offsets and wireBytes describe the blobs only.

namespace nixl::kvtc {

constexpr uint32_t chunk_magic = 0x564b584e; // NXKV
constexpr uint16_t chunk_version = 1;

// Starts every chunk encoded with base_addr. The decoder builds the header it expects and
// compares all 32 bytes before it decompresses.
struct chunkHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t planes;
    uint64_t calibration; // layoutGeometry::fingerprint()
    uint32_t seqOffset; // sequence position of the chunk's first row
    uint32_t rowInBlock; // plane * blockRows + row of the chunk's first row
    uint64_t plainBytes; // chunk length

    bool
    operator==(const chunkHeader &) const = default;
};

// The header is stored little-endian, byte for byte as this struct.
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(chunkHeader) == 32 && offsetof(chunkHeader, version) == 4 &&
              offsetof(chunkHeader, planes) == 6 && offsetof(chunkHeader, calibration) == 8 &&
              offsetof(chunkHeader, seqOffset) == 16 && offsetof(chunkHeader, rowInBlock) == 20 &&
              offsetof(chunkHeader, plainBytes) == 24);

// Compressed bytes of one kvtc call on `rows` rows (rows >= sink tokens): fixedBytes + rows *
// rowBytes.
struct planeSize {
    size_t fixedBytes = 0;
    size_t rowBytes = 0;
};

struct layoutGeometry {
    size_t features = 0; // N, elements per token row
    size_t sinkTokens = 0; // S
    size_t blockRows = 0; // T, rows per plane in a block
    size_t planes = 2; // 2: [K][V]; 1: value plane only
    planeSize key; // unused when planes == 1
    planeSize value;

    // 2 * features
    size_t
    rowBytes() const noexcept {
        return 2 * features;
    }

    // blockRows * rowBytes()
    size_t
    planeBytes() const noexcept {
        return blockRows * rowBytes();
    }

    // planes * planeBytes()
    size_t
    blockBytes() const noexcept {
        return planes * planeBytes();
    }

    // Smallest divisor of blockRows that is >= max(sinkTokens, 1).
    size_t
    groupRows() const noexcept {
        for (size_t rows = std::max<size_t>(sinkTokens, 1); rows <= blockRows; ++rows) {
            if (blockRows % rows == 0) {
                return rows;
            }
        }
        return 0; // sinkTokens > blockRows: no chunk is valid
    }

    // groupRows() * rowBytes()
    size_t
    groupBytes() const noexcept {
        return groupRows() * rowBytes();
    }

    // FNV-1a 64 over features, sinkTokens, blockRows, planes, value.fixedBytes, value.rowBytes
    // and, with two planes, key.fixedBytes, key.rowBytes, each as 8 little-endian bytes.
    uint64_t
    fingerprint() const noexcept {
        uint64_t hash = 0xcbf29ce484222325ULL; // FNV-1a 64 offset basis
        const auto feed = [&hash](uint64_t value) {
            for (int i = 0; i < 8; ++i) {
                hash ^= (value >> (8 * i)) & 0xff;
                hash *= 0x100000001b3ULL; // FNV-1a 64 prime
            }
        };
        feed(features);
        feed(sinkTokens);
        feed(blockRows);
        feed(planes);
        feed(value.fixedBytes);
        feed(value.rowBytes);
        if (planes == 2) {
            feed(key.fixedBytes);
            feed(key.rowBytes);
        }
        return hash;
    }

    // True when, for every plane in use, the header plus one row group's blob fits in the row
    // group (32 + fixedBytes + groupRows() * rowBytes <= groupBytes()) and a compressed row is no
    // larger than a plain one (rowBytes <= rowBytes()).
    bool
    chunksFit() const noexcept {
        const auto fits = [this](const planeSize &size) {
            return size.rowBytes <= rowBytes() &&
                sizeof(chunkHeader) + size.fixedBytes + groupRows() * size.rowBytes <= groupBytes();
        };
        return fits(value) && (planes == 1 || fits(key));
    }
};

struct segment {
    bool key = false; // true: key calibration, false: value calibration
    size_t plainOffset = 0; // offset of the segment's first row from the chunk start, bytes
    size_t rows = 0;
    uint32_t seqOffset = 0; // batch_seq_offset for this kvtc call
    size_t packedOffset = 0; // offset of the segment's blob from the slot start, bytes
    size_t packedBytes = 0; // blob size

    bool
    operator==(const segment &) const = default;
};

struct chunkLayout {
    std::vector<segment> segments;
    size_t wireBytes = 0; // sum of packedBytes
};

// Maps one chunk to its segments. Returns nullopt for a chunk that is invalid for this
// geometry; the plugin reports that as NIXL_ERR_INVALID_PARAM.
inline std::optional<chunkLayout>
planChunk(const layoutGeometry &geometry,
          uintptr_t addr,
          size_t len,
          std::optional<uintptr_t> base_addr,
          uint32_t batch_seq_offset) {
    const size_t group_bytes = geometry.groupBytes();
    if (group_bytes == 0 || len == 0 || len % group_bytes != 0) {
        return std::nullopt;
    }
    // Without base_addr the chunk must be one whole block and is its own anchor.
    if (!base_addr && len != geometry.blockBytes()) {
        return std::nullopt;
    }
    const uintptr_t base = base_addr.value_or(addr);
    if (addr < base || (addr - base) % group_bytes != 0) {
        return std::nullopt;
    }

    const size_t row_bytes = geometry.rowBytes();
    const size_t plane_bytes = geometry.planeBytes();
    const size_t block_bytes = geometry.blockBytes();
    chunkLayout layout;
    size_t offset = addr - base; // from the anchor
    for (size_t done = 0; done < len;) {
        const size_t block = offset / block_bytes;
        const size_t in_block = offset % block_bytes;
        const size_t row = in_block % plane_bytes / row_bytes;
        const size_t rows = std::min(geometry.blockRows - row, (len - done) / row_bytes);
        const bool key = geometry.planes == 2 && in_block < plane_bytes;
        // block * blockRows + row <= offset / row_bytes, so this cannot wrap in 64 bits.
        const uint64_t first = uint64_t{batch_seq_offset} + block * geometry.blockRows + row;
        if (first + rows - 1 > std::numeric_limits<uint32_t>::max()) {
            return std::nullopt;
        }
        const auto &size = key ? geometry.key : geometry.value;
        const size_t packed_bytes = size.fixedBytes + rows * size.rowBytes;
        layout.segments.push_back(
            {key, done, rows, static_cast<uint32_t>(first), layout.wireBytes, packed_bytes});
        layout.wireBytes += packed_bytes;
        offset += rows * row_bytes;
        done += rows * row_bytes;
    }
    return layout;
}

// The header of a chunk located by base_addr. nullopt exactly when planChunk rejects the chunk.
inline std::optional<chunkHeader>
describeChunk(const layoutGeometry &geometry,
              uintptr_t addr,
              size_t len,
              uintptr_t base_addr,
              uint32_t batch_seq_offset) {
    const auto layout = planChunk(geometry, addr, len, base_addr, batch_seq_offset);
    if (!layout) {
        return std::nullopt;
    }
    const size_t in_block = (addr - base_addr) % geometry.blockBytes();
    return chunkHeader{chunk_magic,
                       chunk_version,
                       static_cast<uint16_t>(geometry.planes),
                       geometry.fingerprint(),
                       layout->segments.front().seqOffset,
                       static_cast<uint32_t>(in_block / geometry.rowBytes()),
                       len};
}

} // namespace nixl::kvtc

#endif
