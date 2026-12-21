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

// Stands in for the other instance: connects, sends a barrier message unless the name is empty,
// and exits.
void
sendAndExit(std::uint16_t port, const std::string &barrier_name) {
    asio::io_context context;
    asio::ip::tcp::socket socket(context);
    socket.connect(asio::ip::tcp::endpoint(asio::ip::make_address(loopback), port));
    if (!barrier_name.empty()) {
        const std::uint32_t head =
            barrier_name.size() | (std::uint32_t(asio_msg_type_t::BARRIER) << 24);
        asio::write(socket, asio::buffer(&head, sizeof(head)));
        asio::write(socket, asio::buffer(barrier_name));
    }
    socket.close();
    // Let the runtime read the message and the end of the stream
    std::this_thread::sleep_for(200ms);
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

TEST(AsioRuntimeTest, BarrierCompletesWhenTheOtherInstanceLeftAfterReachingIt) {
    const std::uint16_t port = freePort();
    xferBenchAsioRT first(loopback, port, 10s);

    sendAndExit(port, "sync/1");
    EXPECT_EQ(first.barrier("sync", false), 0);
}

TEST(AsioRuntimeTest, SendFailsWhenTheOtherInstanceLeft) {
    const std::uint16_t port = freePort();
    xferBenchAsioRT first(loopback, port, 10s);

    sendAndExit(port, "");
    try {
        int value = 1;
        first.sendInt(&value, 1);
        FAIL() << "the send succeeded though the other instance left";
    }
    catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("ASIO peer closed the connection"),
                  std::string::npos)
            << error.what();
    }
}

TEST(AsioRuntimeTest, WaitFailsPromptlyWhenTheOtherInstanceLeft) {
    const std::uint16_t port = freePort();
    xferBenchAsioRT first(loopback, port, 10s);

    sendAndExit(port, "");
    const auto start = std::chrono::steady_clock::now();
    try {
        int value;
        first.recvInt(&value, 1);
        FAIL() << "the receive returned though the other instance left without sending";
    }
    catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("ASIO peer closed the connection"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
}
