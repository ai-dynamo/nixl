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

#ifndef NIXL_TEST_GTEST_UNIT_NVCOMP_TEST_DATA_H
#define NIXL_TEST_GTEST_UNIT_NVCOMP_TEST_DATA_H

#include <algorithm>
#include <span>
#include <vector>
#include "nvcomp_kernels.cuh"
#include <gtest/gtest.h>

namespace nixl::nvcomp::test {

constexpr size_t slot_bytes = 32U << 20;
constexpr size_t tested_chunk_bytes = 65536;

inline void
queryPackingGrid(cudaStream_t stream, unsigned int &grid_size) {
    nvcompBatchedANSCompressOpts_t options{};
    options.type = nvcomp_rANS;
    options.data_type = NVCOMP_TYPE_UCHAR;
    options.states_per_lane = 1;
    options.histogram_reduction_log2 = 4;
    size_t max_chunk_bytes = 0;
    ASSERT_EQ(nvcompBatchedANSCompressGetMaxOutputChunkSize(
                  tested_chunk_bytes, options, &max_chunk_bytes),
              nvcompSuccess);
    const size_t stride = (std::max(tested_chunk_bytes, max_chunk_bytes) + 15) / 16 * 16;
    coalesceLaunch resident{};
    ASSERT_EQ(getCoalesceLaunch(stride, stream, resident), cudaSuccess);
    grid_size = resident.gridSize;
}

inline size_t
multiwaveInputBytes(unsigned int resident_grid) {
    // Each group of three plain chunks gives the first phase two chunks.
    return (resident_grid / 2 + 1) * 3 * tested_chunk_bytes;
}

inline std::vector<uint8_t>
distinctChunkData(size_t bytes) {
    std::vector<uint8_t> plain(bytes);
    for (size_t i = 0; i < bytes; i += tested_chunk_bytes) {
        const auto chunk = std::span{plain}.subspan(i, std::min(tested_chunk_bytes, bytes - i));
        const size_t chunk_index = i / tested_chunk_bytes;
        const size_t midpoint = std::min(chunk.size(), tested_chunk_bytes / 2);
        std::ranges::fill(chunk.first(midpoint), static_cast<uint8_t>(chunk_index));
        std::ranges::fill(chunk.subspan(midpoint), static_cast<uint8_t>(chunk_index >> 8));
    }
    return plain;
}

} // namespace nixl::nvcomp::test

#endif
