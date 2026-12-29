/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace nixlbench {

inline constexpr size_t max_memos_keys_per_thread = 1'000'000;

inline void
validateMemosKeyPoolSize(size_t keys,
                         size_t batch,
                         size_t max_block_size,
                         size_t total_buffer_size,
                         size_t threads,
                         int pipeline_depth = 1,
                         bool reuse_local = false) {
    if (batch == 0 || keys < batch || keys % batch != 0) {
        throw std::invalid_argument("key count must be a positive multiple of batch size");
    }
    if (pipeline_depth <= 0 || static_cast<size_t>(pipeline_depth) > keys / batch) {
        throw std::invalid_argument("pipeline depth must fit in the number of key-pool banks");
    }
    // Division avoids overflowing either the working-set size or descriptor IDs.
    if (threads == 0 || keys > static_cast<size_t>(std::numeric_limits<int>::max()) / threads) {
        throw std::invalid_argument("total key count exceeds the descriptor ID range");
    }
    if (reuse_local && (keys / batch) % static_cast<size_t>(pipeline_depth) != 0) {
        throw std::invalid_argument("reuse requires key-pool banks divisible by pipeline depth");
    }
    // Depth is bounded by keys / batch above, so this multiplication cannot overflow.
    const size_t local_values = reuse_local ? batch * static_cast<size_t>(pipeline_depth) : keys;
    if (max_block_size == 0 || local_values > (total_buffer_size / threads) / max_block_size) {
        throw std::invalid_argument("local values exceed the per-thread buffer at max_block_size");
    }
}

} // namespace nixlbench
