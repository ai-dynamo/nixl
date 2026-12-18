/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/asio_runtime.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using namespace std::chrono_literals;

const std::string loopback = "127.0.0.1";

std::uint16_t
freePort() {
    asio::io_context context;
    asio::ip::tcp::acceptor acceptor(context,
                                     asio::ip::tcp::endpoint(asio::ip::make_address(loopback), 0));
    return acceptor.local_endpoint().port();
}

} // namespace

TEST(AsioRuntimeTest, BarrierCompletesWhenBothInstancesReachIt) {
    const std::uint16_t port = freePort();
    xferBenchAsioRT first(loopback, port, 10s);
    xferBenchAsioRT second(loopback, port, 10s);

    auto other = std::async(std::launch::async, [&]() { return second.barrier("sync", false); });
    EXPECT_EQ(first.barrier("sync", false), 0);
    EXPECT_EQ(other.get(), 0);
}

TEST(AsioRuntimeTest, WaitGivesUpAfterTheConfiguredTime) {
    const std::uint16_t port = freePort();
    xferBenchAsioRT first(loopback, port, 1s);
    xferBenchAsioRT second(loopback, port, 1s);

    const auto start = std::chrono::steady_clock::now();
    try {
        first.barrier("sync", false);
        FAIL() << "the barrier returned though the other instance never reached it";
    }
    catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("ASIO Receive timeout after 1 s"),
                  std::string::npos)
            << error.what();
    }
    const auto waited = std::chrono::steady_clock::now() - start;
    EXPECT_GE(waited, 1s);
    EXPECT_LT(waited, 10s);
}

TEST(AsioRuntimeTest, LongerWaitOutlastsASlowInstance) {
    const std::uint16_t port = freePort();
    xferBenchAsioRT first(loopback, port, 10s);
    xferBenchAsioRT second(loopback, port, 10s);

    // Slower than the wait of the test above, which gave up.
    auto other = std::async(std::launch::async, [&]() {
        std::this_thread::sleep_for(2s);
        return second.barrier("sync", false);
    });
    EXPECT_EQ(first.barrier("sync", false), 0);
    EXPECT_EQ(other.get(), 0);
}

TEST(AsioRuntimeTest, PeerLivenessDetectsDisconnect) {
    const std::uint16_t port = freePort();
    xferBenchAsioRT first(loopback, port, 10s);
    {
        xferBenchAsioRT second(loopback, port, 10s);
        auto other =
            std::async(std::launch::async, [&]() { return second.barrier("sync", false); });
        ASSERT_EQ(first.barrier("sync", false), 0);
        ASSERT_EQ(other.get(), 0);
        EXPECT_TRUE(first.areAllPeersAlive());
    }

    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (first.areAllPeersAlive() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    EXPECT_FALSE(first.areAllPeersAlive());
}
