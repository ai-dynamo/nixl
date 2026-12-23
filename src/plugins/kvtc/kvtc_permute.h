/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace nixl::kvtc {

inline constexpr size_t block_decode_batch_size = 16; // Maximum supported batch.

// Enqueues a tiny kernel whose launch arguments carry the host values by copy. This avoids
// retaining or synchronizing host memory while kvtc_decompress_blocks consumes the device array.
cudaError_t
uploadBlockSequenceOffsets(uint32_t *device,
                           const std::array<uint32_t, block_decode_batch_size> &values,
                           size_t count,
                           cudaStream_t stream);

// Copies `rows` consecutive tokens of one layer-major plane between `physical` and a
// token-major buffer, on `stream`. `physical` points at layer 0 of the first token; layer l
// of token r is at physical + (l * block_rows + r) * layer_elements BF16 elements.
// `token_major` is [rows][layers][layer_elements]. gather copies physical -> token_major,
// otherwise the reverse. `sm_count` is the device's multiprocessor count, which sizes the grid;
// callers query it once rather than per launch. Returns cudaErrorInvalidValue when one layer
// of a block exceeds 2^32 - 1 elements, layers exceed 65535, rows exceed block_rows or
// sm_count is not positive.
cudaError_t
permuteLayerRows(bool gather,
                 void *physical,
                 void *token_major,
                 size_t rows,
                 size_t block_rows,
                 size_t layers,
                 size_t layer_elements,
                 int sm_count,
                 cudaStream_t stream);

} // namespace nixl::kvtc
