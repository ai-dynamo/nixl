/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kvtc_permute.h"

#include <algorithm>
#include <cstdint>

namespace nixl::kvtc {
namespace {

__global__ void
permuteLayerRowsKernel(bool gather,
                       uint16_t *physical,
                       uint16_t *token_major,
                       size_t elements,
                       size_t block_rows,
                       size_t layers,
                       size_t layer_elements) {
    const size_t row_elements = layers * layer_elements;
    for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < elements;
         index += gridDim.x * blockDim.x) {
        const size_t row = index / row_elements;
        const size_t in_row = index % row_elements;
        const size_t layer = in_row / layer_elements;
        const size_t feature = in_row % layer_elements;
        const size_t physical_index =
            (layer * block_rows + row) * layer_elements + feature;
        if (gather) {
            token_major[index] = physical[physical_index];
        } else {
            physical[physical_index] = token_major[index];
        }
    }
}

} // namespace

cudaError_t
permuteLayerRows(bool gather,
                 void *physical,
                 void *token_major,
                 size_t rows,
                 size_t block_rows,
                 size_t layers,
                 size_t layer_elements,
                 cudaStream_t stream) {
    constexpr unsigned threads = 256;
    const size_t elements = rows * layers * layer_elements;
    const unsigned blocks =
        static_cast<unsigned>(std::min<size_t>((elements + threads - 1) / threads, 4096));
    permuteLayerRowsKernel<<<blocks, threads, 0, stream>>>(
        gather,
        static_cast<uint16_t *>(physical),
        static_cast<uint16_t *>(token_major),
        elements,
        block_rows,
        layers,
        layer_elements);
    return cudaGetLastError();
}

} // namespace nixl::kvtc
