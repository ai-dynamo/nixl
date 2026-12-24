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
#include "common/hw_info.h"
#include "ucx_backend.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

namespace {

// An engine whose first worker always has something to progress: notifications that the engine
// sends to itself, and that it sends again as soon as they arrive. They end after a limit, so that
// a call that waits for an idle worker fails the test instead of hanging it.
class ucxBusyWorker : public ::testing::Test,
                      private nixlBackendNotifSink,
                      private nixlBackendReqCallback {
protected:
    void
    TearDown() override {
        received_ = limit; // ends the notifications
        if (handle_ != nullptr) {
            // Also after a failure, the write must be over before its handle and memory go
            if (!waitUntil([this] { return checkXfer() != NIXL_IN_PROG; })) {
                ADD_FAILURE() << "the write is stuck, so its handle and memory are leaked";
                destroyEngine(); // its callbacks use the fixture
                return;
            }
            EXPECT_EQ(NIXL_SUCCESS, engine_->releaseReqH(handle_));
        }
        if (remoteMd_ != nullptr) {
            EXPECT_EQ(NIXL_SUCCESS, engine_->unloadMD(remoteMd_));
        }
        if (localMd_ != nullptr) {
            EXPECT_EQ(NIXL_SUCCESS, engine_->deregisterMem(localMd_));
        }
        destroyEngine();
    }

    void
    createBusyEngine(bool progress_thread, size_t num_workers = 1) {
        // On a host with NVIDIA GPUs, NIXL rejects transports without CUDA support
        env_.addVar("UCX_TLS",
                    (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy");
        customParams_["num_workers"] = std::to_string(num_workers);

        nixlBackendInitParams params;
        params.localAgent = agent_;
        params.type = "UCX";
        params.customParams = &customParams_;
        params.enableProgTh = progress_thread;
        params.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT;
        params.notifSink = this;
        engine_ = nixlUcxEngine::create(params);
        sender_ = engine_.get();
        ASSERT_EQ(NIXL_SUCCESS, engine_->connect(agent_));
        // Enough notifications in flight for every progress call to find some
        constexpr size_t num_notifs = 64;
        for (size_t i = 0; i < num_notifs; ++i) {
            ASSERT_EQ(NIXL_SUCCESS, engine_->genNotif(agent_, "again"));
        }
        // The worker is idle now and then until the connection is up
        ASSERT_TRUE(waitUntil([&] {
            if (!progress_thread) {
                engine_->progress();
            }
            return received_ >= 2 * num_notifs;
        }));
    }

    void
    destroyEngine() {
        engine_.reset();
    }

    // Whether the notifications still go round
    [[nodiscard]] bool
    isBusy() const {
        return received_ < limit;
    }

    [[nodiscard]] nixl_status_t
    getNotifs() {
        notif_list_t notifs;
        return engine_->getNotifs(notifs);
    }

    void
    postWrite(size_t worker_id) {
        const auto address = reinterpret_cast<uintptr_t>(buffer_.data());
        ASSERT_EQ(
            NIXL_SUCCESS,
            engine_->registerMem(nixlBlobDesc(address, buffer_.size(), 0), DRAM_SEG, localMd_));
        ASSERT_EQ(NIXL_SUCCESS, engine_->loadLocalMD(localMd_, remoteMd_));
        nixl_meta_dlist_t local(DRAM_SEG);
        nixl_meta_dlist_t remote(DRAM_SEG);
        local.addDesc(nixlMetaDesc(address, 8, 0, localMd_));
        remote.addDesc(nixlMetaDesc(address + 8, 8, 0, remoteMd_));

        nixl_opt_b_args_t opt_args;
        opt_args.customParam = "worker_id=" + std::to_string(worker_id);
        opt_args.callback = this;
        ASSERT_EQ(NIXL_SUCCESS,
                  engine_->prepXfer(NIXL_WRITE, local, remote, agent_, handle_, &opt_args));
        // TCP completes a write only once the peer has acknowledged it. If the write were already
        // complete here, the tests would pass without testing anything.
        ASSERT_EQ(NIXL_IN_PROG,
                  engine_->postXfer(NIXL_WRITE, local, remote, agent_, handle_, &opt_args));
    }

    [[nodiscard]] nixl_status_t
    checkXfer() const {
        return engine_->checkXfer(handle_);
    }

    // The status that the write reported when it completed
    [[nodiscard]] nixl_status_t
    completionStatus() const {
        return completionStatus_;
    }

    template<typename Predicate>
    [[nodiscard]] static bool
    waitUntil(Predicate predicate) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!predicate()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }

private:
    // Far more notifications than the calls under test need to receive
    static constexpr size_t limit = 1000000;

    [[nodiscard]] bool
    dispatch(std::string_view, std::string_view) const noexcept override {
        if (++received_ < limit) {
            EXPECT_EQ(NIXL_SUCCESS, sender_->genNotif(agent_, "again"));
        }
        return true;
    }

    void
    completed(nixl_status_t status) override {
        completionStatus_ = status;
    }

    // The engine goes with notifications in flight
    const gtest::LogIgnoreGuard sendCanceled_{"UCX AM send failed with status .*canceled"};
    gtest::ScopedEnv env_;
    const std::string agent_ = "busy";
    std::string buffer_ = std::string(16, 'x');
    nixl_b_params_t customParams_;
    std::unique_ptr<nixlUcxEngine> engine_;
    // Stays valid while the destructor of the engine stops its progress thread
    const nixlUcxEngine *sender_ = nullptr;
    nixlBackendMD *localMd_ = nullptr;
    nixlBackendMD *remoteMd_ = nullptr;
    nixlBackendReqH *handle_ = nullptr;
    mutable std::atomic<size_t> received_ = 0;
    std::atomic<nixl_status_t> completionStatus_ = NIXL_IN_PROG;
};

TEST_F(ucxBusyWorker, GetNotifsReturns) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(false));
    EXPECT_EQ(NIXL_SUCCESS, getNotifs());
    EXPECT_TRUE(isBusy()) << "returned only once the worker was idle";
}

TEST_F(ucxBusyWorker, CheckXferReturns) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(false));
    ASSERT_NO_FATAL_FAILURE(postWrite(0));
    EXPECT_TRUE(waitUntil([this] { return checkXfer() != NIXL_IN_PROG; }));
    EXPECT_TRUE(isBusy()) << "returned only once the worker was idle";
    EXPECT_EQ(NIXL_SUCCESS, completionStatus());
}

TEST_F(ucxBusyWorker, ProgressThreadServesOtherWorkers) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(true, 2));
    ASSERT_NO_FATAL_FAILURE(postWrite(1));
    EXPECT_TRUE(waitUntil([this] { return completionStatus() != NIXL_IN_PROG; }));
    EXPECT_TRUE(isBusy()) << "the write completed only once the first worker was idle";
    EXPECT_EQ(NIXL_SUCCESS, completionStatus());
}

TEST_F(ucxBusyWorker, ProgressThreadStops) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(true));
    destroyEngine();
    EXPECT_TRUE(isBusy()) << "stopped only once the worker was idle";
}

} // namespace
