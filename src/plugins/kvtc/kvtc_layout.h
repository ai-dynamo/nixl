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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

// Maps a chunk of a contiguous KV buffer to the kvtc calls that encode it. A block is
// [K plane: T rows x N features][V plane: T rows x N features] in BF16, or only the V plane
// when the key calibration is null. A segment is a maximal run of rows inside one plane of one
// block; each segment is one kvtc_compress / kvtc_decompress call, and the segments' blobs are
// written back to back into the packed slot.
//
// A layer-major buffer (layers != 0) holds each plane of a block as [layer][T rows][N / layers]:
// all tokens of one layer, then the next. Chunk offsets and base_addr still index the
// token-major view above; a token-major row is gathered from every layer before encoding and
// scattered back after decoding, so the packed bytes do not depend on the layout.

namespace nixl::kvtc {

// Compressed bytes of one kvtc call on `rows` rows (rows >= sink tokens): fixedBytes + rows *
// rowBytes.
struct planeSize {
    size_t fixedBytes = 0;
    size_t rowBytes = 0;

    bool
    operator==(const planeSize &) const = default;
};

struct calibrationShape {
    size_t features = 0;
    size_t sinkTokens = 0;

    bool
    operator==(const calibrationShape &) const = default;
};

struct layoutGeometry {
    size_t features = 0; // N, elements per token row
    size_t sinkTokens = 0; // S
    size_t blockRows = 0; // T, rows per plane in a block
    size_t planes = 2; // 2: [K][V]; 1: value plane only
    planeSize key; // unused when planes == 1
    planeSize value;
    planeSize keyNoSink; // same calibration with sink count overridden to zero
    planeSize valueNoSink;
    size_t layers = 0; // 0: token-major buffer; otherwise layer-major with this many layers

    bool
    operator==(const layoutGeometry &) const = default;

    // Bytes of one layer of one row in a layer-major buffer: rowBytes() / layers
    size_t
    layerBytes() const noexcept {
        return rowBytes() / layers;
    }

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

    size_t
    compressedBlockBytes() const noexcept {
        const auto bytes = [this](const planeSize &size) {
            return size.fixedBytes + blockRows * size.rowBytes;
        };
        const auto sink = bytes(value) + (planes == 2 ? bytes(key) : 0);
        const auto no_sink =
            bytes(valueNoSink) + (planes == 2 ? bytes(keyNoSink) : 0);
        return std::max(sink, no_sink);
    }

    // Conservative maximum packed bytes for any valid chunk no larger than plainBytes.
    size_t
    compressedBytesBound(size_t plainBytes) const noexcept {
        const auto group_rows = groupRows();
        const auto plain_row_bytes = rowBytes();
        if (group_rows == 0 || plain_row_bytes == 0 || blockRows == 0) {
            return 0;
        }
        auto rows = plainBytes / plain_row_bytes;
        rows -= rows % group_rows;
        if (rows == 0) {
            return 0;
        }
        const auto compressed_row_bytes = planes == 2 ?
            std::max({key.rowBytes,
                      value.rowBytes,
                      keyNoSink.rowBytes,
                      valueNoSink.rowBytes}) :
            std::max(value.rowBytes, valueNoSink.rowBytes);
        const auto fixed_bytes = planes == 2 ?
            std::max({key.fixedBytes,
                      value.fixedBytes,
                      keyNoSink.fixedBytes,
                      valueNoSink.fixedBytes}) :
            std::max(value.fixedBytes, valueNoSink.fixedBytes);
        // A valid segment starts on a group boundary and ends at a plane boundary.
        const auto complete = (rows - 1) / blockRows;
        const auto remainder = (rows - 1) % blockRows;
        const auto segments =
            1 + complete + static_cast<size_t>(remainder >= group_rows);
        if (compressed_row_bytes > std::numeric_limits<size_t>::max() / rows ||
            fixed_bytes > (std::numeric_limits<size_t>::max() -
                           rows * compressed_row_bytes) /
                    segments) {
            return 0;
        }
        return rows * compressed_row_bytes + segments * fixed_bytes;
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

    // True when one row group's blob fits in the plain row group for every plane in use.
    bool
    chunksFit() const noexcept {
        const auto rows = groupRows();
        const auto plain = rows * rowBytes();
        const auto fits = [rows, plain](const planeSize &size) {
            return size.fixedBytes <= plain && size.rowBytes <= (plain - size.fixedBytes) / rows;
        };
        return rows != 0 && fits(value) && fits(valueNoSink) &&
            (planes == 1 || (fits(key) && fits(keyNoSink)));
    }
};

template<typename ValueSizeFn,
         typename KeySizeFn,
         typename ValueNoSinkSizeFn,
         typename KeyNoSinkSizeFn>
layoutGeometry
makeCodecGeometry(calibrationShape value,
                  std::optional<calibrationShape> key,
                  size_t block_rows,
                  ValueSizeFn value_size,
                  KeySizeFn key_size,
                  ValueNoSinkSizeFn value_no_sink_size,
                  KeyNoSinkSizeFn key_no_sink_size) {
    constexpr size_t elem_bytes = sizeof(uint16_t);

    if (key && *key != value) {
        throw std::runtime_error("KVTC: key and value calibrations disagree on geometry");
    }
    if (value.features == 0 || block_rows == 0 || block_rows < value.sinkTokens ||
        value.features > std::numeric_limits<size_t>::max() / elem_bytes ||
        block_rows > std::numeric_limits<size_t>::max() / (value.features * elem_bytes)) {
        throw std::invalid_argument("KVTC: invalid block geometry");
    }

    const auto plane_bytes = block_rows * value.features * elem_bytes;
    if (key && plane_bytes > std::numeric_limits<size_t>::max() / 2) {
        throw std::invalid_argument("KVTC: decoded block geometry overflows");
    }
    const auto decoded_bytes = key ? 2 * plane_bytes : plane_bytes;
    const auto key_compressed = key ? key_size(block_rows) : 0;
    const auto value_compressed = value_size(block_rows);
    if (value_compressed == 0 || (key && key_compressed == 0) ||
        key_compressed > std::numeric_limits<size_t>::max() - value_compressed) {
        throw std::runtime_error("KVTC: invalid compressed block geometry");
    }
    const auto compressed_bytes = key_compressed + value_compressed;
    if (compressed_bytes > decoded_bytes) {
        throw std::runtime_error("KVTC: compressed block is larger than the decoded block");
    }

    const auto plane_size = [](size_t sinks, const auto &size) {
        const size_t rows = sinks + 1;
        const auto one = size(rows);
        const auto two = size(rows + 1);
        if (two < one || one < rows * (two - one)) {
            throw std::runtime_error("KVTC: calibration size is not a fixed part plus rows");
        }
        return planeSize{one - rows * (two - one), two - one};
    };

    layoutGeometry layout;
    layout.features = value.features;
    layout.sinkTokens = value.sinkTokens;
    layout.blockRows = block_rows;
    layout.planes = key ? 2 : 1;
    if (key) {
        layout.key = plane_size(value.sinkTokens, key_size);
        layout.keyNoSink = plane_size(0, key_no_sink_size);
    }
    layout.value = plane_size(value.sinkTokens, value_size);
    layout.valueNoSink = plane_size(0, value_no_sink_size);
    const auto initial_bytes = layout.value.fixedBytes + block_rows * layout.value.rowBytes +
        (key ? layout.key.fixedBytes + block_rows * layout.key.rowBytes : 0);
    if (initial_bytes != compressed_bytes) {
        throw std::runtime_error("KVTC: calibration size is not affine in the row count");
    }
    if (!layout.chunksFit()) {
        throw std::runtime_error("KVTC: a row group cannot hold its compressed rows");
    }
    return layout;
}

struct segment {
    bool key = false; // true: key calibration, false: value calibration
    size_t plainOffset = 0; // offset of the segment's first row from the chunk start, bytes
    size_t rows = 0;
    uint32_t seqOffset = 0; // batch_seq_offset for this kvtc call
    size_t packedOffset = 0; // offset of the segment's blob from the slot start, bytes
    size_t packedBytes = 0; // blob size
    bool sinks = false; // use the archive sink count; false selects the zero-sink config

    bool
    operator==(const segment &) const = default;
};

struct chunkLayout {
    std::vector<segment> segments;
    size_t wireBytes = 0; // sum of packedBytes
    size_t anchorOffset = 0; // chunk start minus anchor (base_addr, or the chunk itself), bytes
};

// Maps one chunk to its segments. Returns nullopt for a chunk that is invalid for this
// geometry; the plugin reports that as NIXL_ERR_INVALID_PARAM.
// For an independent stored block, the anchor is only for memory placement. Each plane
// starts at codec position zero and uses the configured sinks regardless of its address.
inline std::optional<chunkLayout>
planChunk(const layoutGeometry &geometry,
          uintptr_t addr,
          size_t len,
          std::optional<uintptr_t> base_addr,
          uint32_t batch_seq_offset,
          std::optional<size_t> base_len,
          bool independent_block = false) {
    const size_t group_rows = geometry.groupRows();
    const size_t row_bytes = geometry.rowBytes();
    const size_t group_bytes = group_rows * row_bytes;
    if (group_rows == 0 || len == 0 || len % group_bytes != 0) {
        return std::nullopt;
    }
    if (base_addr.has_value() != base_len.has_value()) {
        return std::nullopt;
    }
    // Without an anchor range the chunk must be one whole block and is its own anchor.
    if (!base_addr && len != geometry.blockBytes()) {
        return std::nullopt;
    }
    const uintptr_t base = base_addr.value_or(addr);
    const size_t extent = base_len.value_or(len);
    if (extent == 0 || extent % geometry.blockBytes() != 0 ||
        extent > std::numeric_limits<uintptr_t>::max() - base || addr < base ||
        addr - base > extent || len > extent - (addr - base) ||
        (addr - base) % group_bytes != 0) {
        return std::nullopt;
    }

    const size_t plane_bytes = geometry.planeBytes();
    const size_t block_bytes = geometry.blockBytes();
    if (independent_block && (len != block_bytes || (addr - base) % block_bytes != 0)) {
        return std::nullopt;
    }
    chunkLayout layout;
    layout.anchorOffset = addr - base;
    size_t offset = addr - base; // from the anchor
    for (size_t done = 0; done < len;) {
        const size_t block = offset / block_bytes;
        const size_t in_block = offset % block_bytes;
        const size_t row = in_block % plane_bytes / row_bytes;
        const size_t rows = std::min(geometry.blockRows - row, (len - done) / row_bytes);
        const bool key = geometry.planes == 2 && in_block < plane_bytes;
        // block * blockRows + row <= offset / row_bytes, so this cannot wrap in 64 bits.
        const uint64_t first = independent_block ? 0 :
            uint64_t{batch_seq_offset} + block * geometry.blockRows + row;
        if (first + rows - 1 > std::numeric_limits<uint32_t>::max()) {
            return std::nullopt;
        }
        const bool sinks = geometry.sinkTokens != 0 && first == 0;
        const auto &size = key ?
            (sinks ? geometry.key : geometry.keyNoSink) :
            (sinks ? geometry.value : geometry.valueNoSink);
        const size_t packed_bytes = size.fixedBytes + rows * size.rowBytes;
        layout.segments.push_back(
            {key,
             done,
             rows,
             static_cast<uint32_t>(first),
             layout.wireBytes,
             packed_bytes,
             sinks});
        layout.wireBytes += packed_bytes;
        offset += rows * row_bytes;
        done += rows * row_bytes;
    }
    return layout;
}

// Layer-major buffer: offset from the anchor of layer `layer` of the row whose token-major
// offset from the anchor is `logical`. The rows of one plane of one block are consecutive in
// every layer.
inline size_t
layerMajorOffset(const layoutGeometry &geometry, size_t logical, size_t layer) noexcept {
    const size_t block_bytes = geometry.blockBytes();
    const size_t plane_bytes = geometry.planeBytes();
    const size_t in_block = logical % block_bytes;
    const size_t row = in_block % plane_bytes / geometry.rowBytes();
    return logical - in_block + in_block / plane_bytes * plane_bytes +
        (layer * geometry.blockRows + row) * geometry.layerBytes();
}

// Host copies between a layer-major buffer at `anchor` and `rows` token-major rows that start
// at token-major offset `logical` and stay inside one plane of one block.
inline void
gatherRows(const layoutGeometry &geometry,
           const std::byte *anchor,
           size_t logical,
           size_t rows,
           std::byte *out) {
    const size_t layer_bytes = geometry.layerBytes();
    for (size_t l = 0; l < geometry.layers; ++l) {
        const std::byte *from = anchor + layerMajorOffset(geometry, logical, l);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(
                out + r * geometry.rowBytes() + l * layer_bytes, from + r * layer_bytes, layer_bytes);
        }
    }
}

inline void
scatterRows(const layoutGeometry &geometry,
            const std::byte *in,
            size_t logical,
            size_t rows,
            std::byte *anchor) {
    const size_t layer_bytes = geometry.layerBytes();
    for (size_t l = 0; l < geometry.layers; ++l) {
        std::byte *to = anchor + layerMajorOffset(geometry, logical, l);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(
                to + r * layer_bytes, in + r * geometry.rowBytes() + l * layer_bytes, layer_bytes);
        }
    }
}

} // namespace nixl::kvtc

#endif
