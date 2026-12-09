/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>

#include <cuda_runtime_api.h>

namespace nixl::kvtc {

cudaError_t
permuteLayerRows(bool gather,
                 void *physical,
                 void *token_major,
                 size_t rows,
                 size_t block_rows,
                 size_t layers,
                 size_t layer_elements,
                 cudaStream_t stream);

} // namespace nixl::kvtc
