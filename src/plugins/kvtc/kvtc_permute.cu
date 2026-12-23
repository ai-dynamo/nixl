/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kvtc_permute.h"

#include <algorithm>
#include <cstdint>

namespace nixl::kvtc {
namespace {

struct blockOffsets {
    uint32_t values[block_decode_batch_size];
};

__global__ void
uploadBlockSequenceOffsetsKernel(uint32_t *device, blockOffsets offsets, uint32_t count) {
    if (threadIdx.x < count) {
        device[threadIdx.x] = offsets.values[threadIdx.x];
    }
}

// grid.y is the layer. Within one layer the segment's rows are contiguous in the physical
// buffer (rows x vectors_per_row) and land in runs of vectors_per_row in the token-major
// buffer, so each thread moves one vector of type V with one 32-bit divide for its index.
// The loop counter is 64-bit so that adding the grid stride cannot wrap; every index below
// `count` fits in 32 bits (checked by the launcher).
template<typename V>
__global__ void
permuteLayerRowsKernel(bool gather,
                       V *physical,
                       V *token_major,
                       uint32_t rows,
                       uint32_t block_rows,
                       uint32_t layers,
                       uint32_t vectors_per_row) {
    const uint32_t layer = blockIdx.y;
    V *layer_rows = physical + size_t(layer) * block_rows * vectors_per_row;
    const size_t count = size_t(rows) * vectors_per_row;
    for (size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x; j < count;
         j += size_t(gridDim.x) * blockDim.x) {
        const uint32_t i = static_cast<uint32_t>(j);
        const uint32_t row = i / vectors_per_row;
        const uint32_t v = i - row * vectors_per_row;
        V *token = token_major + (size_t(row) * layers + layer) * vectors_per_row + v;
        if (gather) {
            *token = layer_rows[i];
        } else {
            layer_rows[i] = *token;
        }
    }
}

} // namespace

cudaError_t
uploadBlockSequenceOffsets(
    uint32_t *device,
    const std::array<uint32_t, block_decode_batch_size> &values,
    size_t count,
    cudaStream_t stream) {
    if (!device || count == 0 || count > values.size()) {
        return cudaErrorInvalidValue;
    }
    blockOffsets offsets{};
    std::copy(values.begin(), values.end(), offsets.values);
    uploadBlockSequenceOffsetsKernel<<<1, static_cast<unsigned>(count), 0, stream>>>(
        device, offsets, static_cast<uint32_t>(count));
    return cudaGetLastError();
}

cudaError_t
permuteLayerRows(bool gather,
                 void *physical,
                 void *token_major,
                 size_t rows,
                 size_t block_rows,
                 size_t layers,
                 size_t layer_elements,
                 int sm_count,
                 cudaStream_t stream) {
    if (rows == 0 || layers == 0 || layer_elements == 0) {
        return cudaSuccess;
    }
    // Kernel indices are 32-bit: one layer's vectors and the grid's y dimension must fit.
    if (block_rows * layer_elements > UINT32_MAX || layers > 65535 || rows > block_rows ||
        sm_count <= 0) {
        return cudaErrorInvalidValue;
    }
    // 16-byte vectors when every layer row and both bases allow it, else one BF16 at a time.
    const bool wide = layer_elements % 8 == 0 &&
        reinterpret_cast<uintptr_t>(physical) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(token_major) % 16 == 0;
    const size_t vectors_per_row = wide ? layer_elements / 8 : layer_elements;

    // About eight 256-thread blocks per SM in total, split across the layers.
    constexpr unsigned threads = 256;
    const size_t per_layer = rows * vectors_per_row;
    const size_t wanted = std::max<size_t>(1, (size_t(sm_count) * 8 + layers - 1) / layers);
    const dim3 grid(
        static_cast<unsigned>(std::min((per_layer + threads - 1) / threads, wanted)),
        static_cast<unsigned>(layers));
    if (wide) {
        permuteLayerRowsKernel<uint4><<<grid, threads, 0, stream>>>(
            gather,
            static_cast<uint4 *>(physical),
            static_cast<uint4 *>(token_major),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(block_rows),
            static_cast<uint32_t>(layers),
            static_cast<uint32_t>(vectors_per_row));
    } else {
        permuteLayerRowsKernel<uint16_t><<<grid, threads, 0, stream>>>(
            gather,
            static_cast<uint16_t *>(physical),
            static_cast<uint16_t *>(token_major),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(block_rows),
            static_cast<uint32_t>(layers),
            static_cast<uint32_t>(vectors_per_row));
    }
    return cudaGetLastError();
}

} // namespace nixl::kvtc
