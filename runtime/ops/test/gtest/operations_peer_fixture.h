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
#ifndef NIXL_RUNTIME_OPS_TEST_GTEST_OPERATIONS_PEER_FIXTURE_H
#define NIXL_RUNTIME_OPS_TEST_GTEST_OPERATIONS_PEER_FIXTURE_H

#include "common.h"
#include "mocks/gmock_engine.h"
#include "mocks/mock_codec.h"
#include "nixl_operations_agent.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

namespace nixlOperations::test {

inline constexpr size_t block_bytes = 64;
inline constexpr char sender_name[] = "write-sender";
inline constexpr char target_name[] = "write-target";

struct operationsPeer {
    std::unique_ptr<testing::NiceMock<mocks::GMockBackendEngine>> transportObserver;
    mocks::codecControl control;
    std::unique_ptr<nixlAgent> agent;
    std::unique_ptr<nixlOperationsAgent> operations;
    nixlBackendH *ucx = nullptr;
    nixlBackendH *codec = nullptr;
    nixl_thread_sync_t syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    bool useUcx = true;
    bool nativeCapture = true;
    bool operationsCapture = false;
    bool transportProgress = true;
    bool operationsProgress = false;
    std::string supportedOps = "compress_lossless,decompress_lossless";
    size_t decodeBatchSize = 1;
};

template<typename Condition>
bool
waitUntil(Condition condition, std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

class operationsPeerTest : public testing::Test {
protected:
    ~operationsPeerTest() override;

    void
    resetPeers();

    void
    SetUp() override;

    void
    createPeer(operationsPeer &peer,
               const std::string &name,
               bool real_codec = false,
               bool attach = true,
               size_t granularity = 16);

    static void
    attachPeer(operationsPeer &peer, bool real_codec = false);

    static void
    createTransportObserver(operationsPeer &peer, nixlBackendH *&handle);

    void
    createPeers(bool attach_sender = true, bool real_codec = false);

    static void
    registerBuffer(operationsPeer &peer,
                   const nixlBasicDesc &desc,
                   nixl_mem_t type,
                   const nixl_opt_args_t *args = nullptr);

    static void
    loadPeer(operationsPeer &local, operationsPeer &remote, const std::string &name);

    void
    exchange();

    static nixl_operations_opt_args_t
    optionsFor(const operationsPeer &peer, bool override_dtype = false);

    nixl_operations_opt_args_t
    options(bool override_dtype = false) const {
        return optionsFor(sender_, override_dtype);
    }

    template<typename Condition>
    bool
    progressPeersUntil(Condition condition) {
        return waitUntil([&] {
            if (sender_.operations) {
                nixl_notifs_t incoming;
                EXPECT_EQ(sender_.operations->getNotifs(incoming), NIXL_SUCCESS);
            }
            EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
            return condition();
        });
    }

    nixl_status_t
    awaitWithPeerProgress(nixlOperationsXferReqH *request);

    void
    makeRequest(nixl_xfer_op_t op,
                size_t first,
                size_t count,
                nixlOperationsXferReqH *&request,
                const nixl_operations_opt_args_t &args);

    template<size_t N>
    static uintptr_t
    address(const std::array<uint8_t, N> &buffer) {
        return reinterpret_cast<uintptr_t>(buffer.data());
    }

    void
    registerHostBuffers(const nixl_opt_args_t *sender_hints = nullptr);

    void
    checkInvalidEncodedSize(nixl_xfer_op_t op);

    void
    checkMixedChunkDescriptors(nixl_xfer_op_t op);

    gtest::ScopedEnv env_;
    gtest::ScopedEnv ucxTls_;
    const gtest::LogIgnoreGuard ibWarning_{
        "IB device\\(s\\) were detected, but accelerated IB support was not found"};
    const gtest::LogIgnoreGuard efaWarning_{
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured"};
    alignas(64) std::array<uint8_t, block_bytes * 4> source_{};
    alignas(64) std::array<uint8_t, block_bytes * 4> destination_{};
    // Registered buffers and test controls outlive the agents that use them.
    using host_buffer_t = std::unique_ptr<void, decltype(&std::free)>;
    host_buffer_t largeSource_{nullptr, std::free};
    host_buffer_t largeDestination_{nullptr, std::free};
    using device_buffer_t = std::unique_ptr<void, decltype(&cudaFree)>;
    device_buffer_t gpuSource_{nullptr, cudaFree};
    device_buffer_t gpuDestination_{nullptr, cudaFree};
    operationsPeer sender_, target_;
    nixl_notifs_t received_;
};

} // namespace nixlOperations::test

#endif
