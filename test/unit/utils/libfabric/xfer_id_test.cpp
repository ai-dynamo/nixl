/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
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

// LibfabricUtils::getNextXferId() across wraparound. Drawn in sequence over two cycles, each id
// must follow the previous one (65535 is followed by 1). Then kThreads threads each draw one cycle
// of NIXL_XFER_ID_MASK ids, so every id of 1..NIXL_XFER_ID_MASK must be drawn exactly kThreads
// times and 0 never.

#include "libfabric/libfabric_common.h"
#include "common/nixl_log.h"

#include <atomic>
#include <cstdint>
#include <latch>
#include <thread>
#include <vector>

namespace {
constexpr uint32_t kThreads = 8;
constexpr uint32_t kIdsPerCycle = NIXL_XFER_ID_MASK;

int
checkSequence() {
    uint16_t prev = LibfabricUtils::getNextXferId();
    for (uint32_t i = 0; i < 2 * kIdsPerCycle; ++i) {
        const uint16_t id = LibfabricUtils::getNextXferId();
        if (id != prev % kIdsPerCycle + 1) {
            NIXL_ERROR << "XFER_ID " << id << " followed " << prev << ", expected "
                       << prev % kIdsPerCycle + 1;
            return 1;
        }
        prev = id;
    }
    return 0;
}

int
checkConcurrent() {
    std::vector<std::atomic<uint32_t>> draws(kIdsPerCycle + 1);
    std::latch start(kThreads);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&draws, &start] {
            start.arrive_and_wait();
            for (uint32_t i = 0; i < kIdsPerCycle; ++i) {
                draws[LibfabricUtils::getNextXferId()].fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }

    int rc = 0;
    if (const uint32_t zeros = draws[0].load(); zeros != 0) {
        NIXL_ERROR << "XFER_ID 0 drawn " << zeros << " times";
        rc = 1;
    }
    for (uint32_t id = 1; id <= kIdsPerCycle; ++id) {
        if (const uint32_t n = draws[id].load(); n != kThreads) {
            NIXL_ERROR << "XFER_ID " << id << " drawn " << n << " times, expected " << kThreads;
            rc = 1;
            break;
        }
    }
    return rc;
}
} // namespace

int
main() {
    const int rc = checkSequence() | checkConcurrent();
    if (rc == 0) {
        NIXL_INFO << "xfer_id_test OK";
    }
    return rc;
}
