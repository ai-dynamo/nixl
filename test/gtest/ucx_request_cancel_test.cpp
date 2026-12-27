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
#include "common.h"
#include "nixl.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

constexpr size_t desc_size = 4 * 1024 * 1024;
constexpr size_t num_descs = 4;
constexpr size_t half = num_descs / 2;

/**
 * READs over TCP from a connected target that receives the request but does not progress,
 * so that the READ stays in flight until it is canceled. The parameters are the number of dedicated
 * threads and whether the initiator has a progress thread.
 */
class ucxRequestCancel : public testing::TestWithParam<std::tuple<size_t, bool>> {
protected:
    void
    SetUp() override {
        // TCP READ has no asynchronous data progress on the target. cuda_copy satisfies
        // CUDA-enabled UCX validation.
        env_.addVar("UCX_TLS", "tcp,cuda_copy");
        env_.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");

        const auto [num_threads, progress_thread] = GetParam();
        nixlAgentConfig cfg;
        cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        cfg.useProgThread = false;
        target_ = std::make_unique<nixlAgent>("cancel_target", cfg);
        cfg.useProgThread = progress_thread;
        initiator_ = std::make_unique<nixlAgent>("cancel_initiator", cfg);

        nixlBackendH *backend = nullptr;
        ASSERT_EQ(target_->createBackend("UCX", {}, backend), NIXL_SUCCESS);
        const nixl_b_params_t params{{"num_threads", std::to_string(num_threads)},
                                     {"split_batch_size", "0"}};
        ASSERT_EQ(initiator_->createBackend("UCX", params, backend), NIXL_SUCCESS);

        sourceRegs_.addDesc(nixlBlobDesc(address(source_), source_.size(), 0));
        destinationRegs_.addDesc(nixlBlobDesc(address(destination_), destination_.size(), 0));
        ASSERT_EQ(target_->registerMem(sourceRegs_), NIXL_SUCCESS);
        ASSERT_EQ(initiator_->registerMem(destinationRegs_), NIXL_SUCCESS);
        loadTarget();
    }

    void
    TearDown() override {
        for (nixlXferReqH *request : requests_) {
            EXPECT_EQ(initiator_->releaseXferReq(request), NIXL_SUCCESS);
        }
        EXPECT_EQ(initiator_->deregisterMem(destinationRegs_), NIXL_SUCCESS);
        EXPECT_EQ(target_->deregisterMem(sourceRegs_), NIXL_SUCCESS);
    }

    void
    loadTarget() {
        std::string metadata;
        ASSERT_EQ(target_->getLocalMD(metadata), NIXL_SUCCESS);
        ASSERT_EQ(initiator_->loadRemoteMD(metadata, targetName_), NIXL_SUCCESS);
        // Connect, so that a later request reaches the target without its progress
        nixlXferReqH *const request = post(0);
        ASSERT_EQ(wait(request, true), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(release(request));
    }

    // READ of half of the descriptors
    [[nodiscard]] nixlXferReqH *
    post(size_t first) {
        nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
        for (size_t i = first; i < first + half; ++i) {
            local.addDesc(nixlBasicDesc(address(destination_) + i * desc_size, desc_size, 0));
            remote.addDesc(nixlBasicDesc(address(source_) + i * desc_size, desc_size, 0));
        }
        nixlXferReqH *request = nullptr;
        EXPECT_EQ(initiator_->createXferReq(NIXL_READ, local, remote, targetName_, request),
                  NIXL_SUCCESS);
        requests_.push_back(request);
        EXPECT_EQ(initiator_->postXferReq(request), NIXL_IN_PROG);
        return request;
    }

    void
    release(nixlXferReqH *request) {
        ASSERT_EQ(initiator_->releaseXferReq(request), NIXL_SUCCESS);
        std::erase(requests_, request);
    }

    void
    progressTarget() {
        nixl_notifs_t notifs;
        EXPECT_EQ(target_->getNotifs(notifs), NIXL_SUCCESS);
    }

    [[nodiscard]] nixl_status_t
    wait(nixlXferReqH *request, bool progress_target = false) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        nixl_status_t status;
        while (((status = initiator_->getXferStatus(request)) == NIXL_IN_PROG) &&
               (std::chrono::steady_clock::now() < deadline)) {
            if (progress_target) {
                progressTarget();
            }
        }
        return status;
    }

    // The target answers what it received earlier while the initiator keeps progressing
    void
    expectNoWrites(char expected) {
        std::fill(destination_.begin(), destination_.end(), expected);
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        nixl_notifs_t notifs;
        while (std::chrono::steady_clock::now() < end) {
            progressTarget();
            EXPECT_EQ(initiator_->getNotifs(notifs), NIXL_SUCCESS);
        }
        const size_t kept = std::count(destination_.begin(), destination_.end(), expected);
        EXPECT_EQ(kept, destination_.size());
    }

    [[nodiscard]] nixlAgent &
    initiator() noexcept {
        return *initiator_;
    }

    void
    reconnect() {
        ASSERT_EQ(initiator_->invalidateRemoteMD(targetName_), NIXL_SUCCESS);
        loadTarget();
    }

    [[nodiscard]] bool
    received(size_t first) const {
        const auto begin = destination_.begin() + first * desc_size;
        return std::count(begin, begin + half * desc_size, 'x') ==
            static_cast<std::ptrdiff_t>(half * desc_size);
    }

private:
    [[nodiscard]] static uintptr_t
    address(const std::vector<char> &buffer) {
        return reinterpret_cast<uintptr_t>(buffer.data());
    }

    gtest::ScopedEnv env_;
    const gtest::LogIgnoreGuard ibWarning_{
        "IB device\\(s\\) were detected, but accelerated IB support was not found"};
    const gtest::LogIgnoreGuard efaWarning_{
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured"};
    const gtest::LogIgnoreGuard mockPluginProbe_{
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so"};
    const gtest::LogIgnoreGuard canceled_{
        "getXferStatus: backend 'UCX' returned error status NIXL_ERR_CANCELED"};
    const std::vector<char> source_ = std::vector<char>(num_descs * desc_size, 'x');
    std::vector<char> destination_ = std::vector<char>(num_descs * desc_size, 0);
    nixl_reg_dlist_t sourceRegs_{DRAM_SEG};
    nixl_reg_dlist_t destinationRegs_{DRAM_SEG};
    std::unique_ptr<nixlAgent> target_;
    std::unique_ptr<nixlAgent> initiator_;
    std::string targetName_;
    std::vector<nixlXferReqH *> requests_;
};

TEST_P(ucxRequestCancel, NothingIsWrittenAfterTheCanceledStatus) {
    nixlXferReqH *const request = post(0);
    ASSERT_EQ(initiator().getXferStatus(request), NIXL_IN_PROG);

    initiator().cancelXferReq(*request);
    ASSERT_EQ(wait(request), NIXL_ERR_CANCELED);
    ASSERT_NO_FATAL_FAILURE(release(request));
    expectNoWrites('z');
}

TEST_P(ucxRequestCancel, OtherRequestsFailAndAReloadedPeerWorks) {
    nixlXferReqH *const canceled = post(0);
    nixlXferReqH *const other = post(half);
    ASSERT_EQ(initiator().getXferStatus(canceled), NIXL_IN_PROG);
    ASSERT_EQ(initiator().getXferStatus(other), NIXL_IN_PROG);

    initiator().cancelXferReq(*canceled);
    ASSERT_EQ(wait(canceled), NIXL_ERR_CANCELED);
    // Never a false success: the target did not send the data
    ASSERT_EQ(wait(other), NIXL_ERR_REMOTE_DISCONNECT);
    ASSERT_NO_FATAL_FAILURE(release(canceled));
    ASSERT_NO_FATAL_FAILURE(release(other));
    expectNoWrites('z');

    ASSERT_NO_FATAL_FAILURE(reconnect());
    ASSERT_EQ(wait(post(0), true), NIXL_SUCCESS);
    EXPECT_TRUE(received(0));
}

INSTANTIATE_TEST_SUITE_P(SingleAndComposite,
                         ucxRequestCancel,
                         testing::Combine(testing::Values(0, 2), testing::Bool()));

} // namespace
