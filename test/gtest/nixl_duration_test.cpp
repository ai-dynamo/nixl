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

#include <chrono>
#include <cstdint>
#include <thread>

#include "nixl_duration.h"

using namespace std::chrono;

TEST(nixlDurationTest, ElapsedIsMonotonic) {
    nixlTime::nixlDuration d;
    auto prev = d.elapsed();
    for (int i = 0; i < 100000; ++i) {
        const auto cur = d.elapsed();
        ASSERT_GE(cur.count(), 0);
        ASSERT_GE(cur.count(), prev.count());
        prev = cur;
    }
}

TEST(nixlDurationTest, MeasuresIntervalAccurately) {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "timing-sensitive; unreliable under sanitizers";
#endif
    constexpr auto window = milliseconds(20);

    nixlTime::nixlDuration d;
    const auto steady_start = steady_clock::now();
    std::this_thread::sleep_for(window);
    const auto steady_ns = duration_cast<nanoseconds>(steady_clock::now() - steady_start).count();
    const auto measured_ns = d.elapsed().count();

    EXPECT_GT(measured_ns, 0);
    const auto tolerance = steady_ns / 10;
    EXPECT_NEAR(measured_ns, steady_ns, tolerance)
        << "measured=" << measured_ns << "ns steady=" << steady_ns
        << "ns hw_counter=" << nixlTime::fastClockUsesHwCounter();
}

TEST(nixlDurationTest, RestartRebasesTheStopwatch) {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "timing-sensitive; unreliable under sanitizers";
#endif
    nixlTime::nixlDuration d;
    std::this_thread::sleep_for(milliseconds(20));
    d.restart();
    EXPECT_LT(d.elapsed().count(), 10'000'000);
}

TEST(nixlDurationTest, ResolvesSubMicrosecondIntervals) {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "timing-sensitive; unreliable under sanitizers";
#endif
    bool saw_sub_us = false;
    const nixlTime::nixlDuration d;
    for (int i = 0; i < 10000 && !saw_sub_us; ++i) {
        const int64_t ns = d.elapsed().count();
        if (ns > 0 && (ns % 1000) != 0) {
            saw_sub_us = true;
        }
    }
    EXPECT_TRUE(saw_sub_us) << "expected at least one non-1000ns-multiple reading "
                            << "(hw_counter=" << nixlTime::fastClockUsesHwCounter() << ")";
}

TEST(nixlDurationTest, NegativeIntervalClampsToZero) {
    const uint64_t future_base = nixlTime::internal::baseReading() + 1'000'000'000'000ULL;
    EXPECT_EQ(nixlTime::internal::elapsedSince(future_base).count(), 0);
}
