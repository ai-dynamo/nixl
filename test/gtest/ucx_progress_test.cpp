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
#include "ucx_backend_req.h"
#include "ucx_thread_engine.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {

class testEngine : public nixlUcxThreadEngine {
public:
    using nixlUcxThreadEngine::nixlUcxThreadEngine;
    using nixlUcxThreadEngine::getSharedWorker;
};

// An engine whose first worker always has something to progress: notifications that the engine
// sends to itself, and that it sends again as soon as they arrive. They end after a limit, so that
// a call that waits for an idle worker fails the test instead of hanging it.
class ucxBusyWorker : public ::testing::Test, private nixlBackendNotifSink {
protected:
    void
    TearDown() override {
        received_ = limit;
        if (handle_) {
            // Drain the flush after an early assertion. It has no user callback
            // or registered buffer to keep alive if it still needs cancellation.
            EXPECT_TRUE(waitUntil([this] { return checkXfer() != NIXL_IN_PROG; }));
            handle_->release();
            handle_.reset();
        }
        ep_.reset();
        destroyEngine();
    }

    void
    createBusyEngine(bool progress_thread, size_t num_workers = 1) {
        // On a host with NVIDIA GPUs, NIXL rejects transports without CUDA support
        env_.addVar("UCX_TLS",
                    (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy");
        customParams_["num_workers"] = std::to_string(num_workers);
        customParams_["ucx_progress_limit_ms"] = "10";

        nixlBackendInitParams params;
        params.localAgent = agent_;
        params.type = "UCX";
        params.customParams = &customParams_;
        params.enableProgTh = progress_thread;
        params.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT;
        params.notifSink = this;
        engine_ = std::make_unique<testEngine>(params, 0);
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

    // A fresh TCP endpoint needs progress on the sending worker to establish the
    // connection. The active message owns its payload even if the test times out.
    void
    sendProbe(size_t worker_id) {
        auto address = engine_->getSharedWorker(0)->epAddr();
        ep_ = engine_->getSharedWorker(worker_id)->connect(address.data());
        ASSERT_NE(nullptr, ep_);
        const auto status = ep_->sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR,
                                        nixl::ucx::serializeNotif(agent_, "probe"),
                                        UCP_AM_SEND_FLAG_EAGER);
        ASSERT_TRUE(status == NIXL_IN_PROG || status == NIXL_SUCCESS);
    }

    void
    postFlush() {
        ASSERT_NO_FATAL_FAILURE(sendProbe(0));
        handle_ = std::make_unique<nixlUcxBackendReqH>(engine_->getSharedWorker(0).get());
        handle_->init({}, *ep_);
        ASSERT_EQ(NIXL_SUCCESS, handle_->flush());
        // checkXfer only drives progress for a pending request.
        ASSERT_TRUE(handle_->hasPendingRequests());
    }

    [[nodiscard]] nixl_status_t
    checkXfer() const {
        return engine_->checkXfer(handle_.get());
    }

    [[nodiscard]] bool
    probeReceived() const {
        return probeReceived_;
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
    dispatch(std::string_view, std::string_view message) const noexcept override {
        if (message == "probe") {
            probeReceived_ = true;
            return true;
        }
        if (++received_ < limit) {
            EXPECT_EQ(NIXL_SUCCESS, sender_->genNotif(agent_, "again"));
        }
        return true;
    }

    // The engine goes with notifications in flight
    const gtest::LogIgnoreGuard sendCanceled_{"UCX AM send failed with status .*canceled"};
    gtest::ScopedEnv env_;
    const std::string agent_ = "busy";
    nixl_b_params_t customParams_;
    std::unique_ptr<testEngine> engine_;
    // Stays valid while the destructor of the engine stops its progress thread
    const nixlUcxEngine *sender_ = nullptr;
    std::unique_ptr<nixlUcxEp> ep_;
    std::unique_ptr<nixlUcxBackendReqH> handle_;
    mutable std::atomic<size_t> received_ = 0;
    mutable std::atomic<bool> probeReceived_ = false;
};

TEST(UcxProgressLimit, DefaultIsUnlimited) {
    EXPECT_EQ("0", get_ucx_backend_common_options().at("ucx_progress_limit_ms"));
}

TEST(UcxProgressLimit, RejectsInvalidValues) {
    nixlBackendInitParams params;
    params.localAgent = "invalid_limit";
    params.type = "UCX";
    params.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT;
    for (const auto *value : {"-1", "10ms", "4294967296"}) {
        nixl_b_params_t custom_params{{"ucx_progress_limit_ms", value}};
        params.customParams = &custom_params;
        EXPECT_THROW(nixlUcxEngine::create(params), std::runtime_error) << value;
    }
}

TEST_F(ucxBusyWorker, GetNotifsReturns) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(false));
    EXPECT_EQ(NIXL_SUCCESS, getNotifs());
    EXPECT_TRUE(isBusy()) << "returned only once the worker was idle";
}

TEST_F(ucxBusyWorker, CheckXferReturns) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(false));
    ASSERT_NO_FATAL_FAILURE(postFlush());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        status = checkXfer();
        return status != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    EXPECT_TRUE(isBusy()) << "returned only once the worker was idle";
}

TEST_F(ucxBusyWorker, ProgressThreadServesOtherWorkers) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(true, 2));
    ASSERT_NO_FATAL_FAILURE(sendProbe(1));
    EXPECT_TRUE(waitUntil([this] { return probeReceived(); }));
    EXPECT_TRUE(isBusy()) << "the probe arrived only once the first worker was idle";
}

TEST_F(ucxBusyWorker, ProgressThreadStops) {
    ASSERT_NO_FATAL_FAILURE(createBusyEngine(true));
    destroyEngine();
    EXPECT_TRUE(isBusy()) << "stopped only once the worker was idle";
}

} // namespace
