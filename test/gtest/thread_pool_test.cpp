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

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

#include "thread_pool.h"

namespace nixl {

// Backends rely on this to finish work, such as freeing transfers, on shutdown.
TEST(threadPoolTest, RunsQueuedTasksBeforeDestruction) {
    constexpr size_t num_tasks = 1000;
    std::atomic<size_t> runs{0};
    {
        threadPool pool("test", 2);
        EXPECT_EQ(pool.size(), 2);
        for (size_t i = 0; i < num_tasks; ++i) {
            EXPECT_TRUE(pool.submit([&runs] { runs.fetch_add(1, std::memory_order_relaxed); }));
        }
        // Still running when the pool is destroyed, so the destructor has to wait for it.
        EXPECT_TRUE(pool.submit([&runs] {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            runs.fetch_add(1, std::memory_order_relaxed);
        }));
    }
    EXPECT_EQ(runs.load(), num_tasks + 1);
}

TEST(threadPoolTest, RejectsZeroThreads) {
    EXPECT_THROW(threadPool("test", 0), std::invalid_argument);
}

} // namespace nixl
