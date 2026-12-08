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

#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace {

// Far more than the sockets take from an idle receiver with the 64 KiB buffers set below.
constexpr size_t large_notif_size = 16 * 1024 * 1024;

struct engineKind {
    const char *name;
    bool progressThread;
    unsigned numThreads;
};

// Checks that nixlUcxEngine::disconnect keeps a connection until the flushes of its endpoints
// are done, and then releases it.
// The target never has a progress thread, so a test decides when the target receives.
class ucxDisconnectFlush : public ::testing::TestWithParam<engineKind> {
protected:
    void
    SetUp() override {
        // On a host with NVIDIA GPUs, NIXL rejects transports without CUDA support.
        const std::string tls =
            (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy";
        env_.addVar("UCX_TLS", tls);
        // Small socket buffers keep a large send in progress while the target does not progress.
        env_.addVar("UCX_TCP_SNDBUF", "65536");
        env_.addVar("UCX_TCP_RCVBUF", "65536");

        target_ = createEngine("target", false, 0);
        ASSERT_NE(nullptr, target_);
        initiator_ = createEngine("initiator", GetParam().progressThread, GetParam().numThreads);
        ASSERT_NE(nullptr, initiator_);
        ASSERT_EQ(NIXL_SUCCESS, target_->getConnInfo(targetConnInfo_));
        ASSERT_EQ(NIXL_SUCCESS, initiator_->loadRemoteConnInfo("target", targetConnInfo_));
    }

    std::unique_ptr<nixlUcxEngine>
    createEngine(const std::string &name, bool progress_thread, unsigned num_threads) {
        nixlBackendInitParams init;
        init.localAgent = name;
        init.type = "UCX";
        init.customParams = &params_;
        init.enableProgTh = progress_thread;
        init.pthrDelay = 100;
        init.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        // Two shared workers give the connection two endpoints.
        // Only one of them sends the notification, so its flush is the only pending one.
        params_["num_workers"] = "2";
        params_["num_threads"] = std::to_string(num_threads);
        auto engine = nixlUcxEngine::create(init);
        if (engine->getInitErr()) {
            return nullptr;
        }
        return engine;
    }

    // Calls step until it returns true, and reports what it waits for every two seconds.
    template<typename Step>
    bool
    waitUntil(const char *what, Step step) {
        const auto start = std::chrono::steady_clock::now();
        auto next_report = start + std::chrono::seconds(2);
        while (!step()) {
            const auto now = std::chrono::steady_clock::now();
            if (now - start > std::chrono::seconds(30)) {
                return false;
            }
            if (now > next_report) {
                std::cerr << "still waiting for " << what << " after "
                          << std::chrono::duration_cast<std::chrono::seconds>(now - start).count()
                          << " s" << std::endl;
                next_report = now + std::chrono::seconds(2);
            }
            std::this_thread::yield();
        }
        return true;
    }

    // Starts a large notification and disconnects before the target has received any of it.
    void
    disconnectWithPendingNotif() {
        ASSERT_EQ(NIXL_SUCCESS, initiator_->genNotif("target", notif_));
        ASSERT_EQ(NIXL_SUCCESS, initiator_->disconnect("target"));
        ASSERT_EQ(1u, initiator_->closingConnectionCount())
            << "the flush of the notification's endpoint must still be pending";
    }

    // Progresses the target until it has the notification.
    void
    receiveNotif() {
        notif_list_t received;
        ASSERT_TRUE(waitUntil("the notification", [&] {
            notif_list_t notifs;
            EXPECT_EQ(NIXL_SUCCESS, target_->getNotifs(notifs));
            for (auto &notif : notifs) {
                received.push_back(std::move(notif));
            }
            if (!GetParam().progressThread) {
                initiator_->progress();
            }
            return !received.empty();
        }));
        ASSERT_EQ(1u, received.size());
        EXPECT_EQ("initiator", received.front().first);
        EXPECT_TRUE(received.front().second == notif_);
    }

    gtest::ScopedEnv env_;
    nixl_b_params_t params_;
    std::unique_ptr<nixlUcxEngine> target_;
    std::unique_ptr<nixlUcxEngine> initiator_;
    std::string targetConnInfo_;
    const std::string notif_ = std::string(large_notif_size, 'n');
};

// A disconnect with nothing in flight releases the connection once its flushes are done.
TEST_P(ucxDisconnectFlush, IdleConnectionIsReleased) {
    ASSERT_EQ(NIXL_SUCCESS, initiator_->disconnect("target"));
    EXPECT_TRUE(waitUntil("the closing connection to be released", [&] {
        notif_list_t notifs;
        EXPECT_EQ(NIXL_SUCCESS, target_->getNotifs(notifs));
        EXPECT_EQ(NIXL_SUCCESS, initiator_->getNotifs(notifs));
        return initiator_->closingConnectionCount() == 0;
    }));
}

// The connection is kept while its flush is pending, and getNotifs releases it once the
// notification has reached the target.
TEST_P(ucxDisconnectFlush, PendingFlushKeepsConnectionUntilDone) {
    ASSERT_NO_FATAL_FAILURE(disconnectWithPendingNotif());

    // The target does not progress, so the flush cannot finish.
    for (int i = 0; i < 100; ++i) {
        notif_list_t notifs;
        ASSERT_EQ(NIXL_SUCCESS, initiator_->getNotifs(notifs));
    }
    EXPECT_EQ(1u, initiator_->closingConnectionCount());

    ASSERT_NO_FATAL_FAILURE(receiveNotif());
    EXPECT_TRUE(waitUntil("the closing connection to be released", [&] {
        notif_list_t notifs;
        EXPECT_EQ(NIXL_SUCCESS, initiator_->getNotifs(notifs));
        return initiator_->closingConnectionCount() == 0;
    }));
}

// loadRemoteConnInfo also releases a connection whose flush is done.
TEST_P(ucxDisconnectFlush, ReconnectReleasesFlushedConnection) {
    ASSERT_NO_FATAL_FAILURE(disconnectWithPendingNotif());
    ASSERT_NO_FATAL_FAILURE(receiveNotif());

    // Progress the initiator without getNotifs, which would release the connection itself.
    if (!GetParam().progressThread) {
        for (int i = 0; i < 1000; ++i) {
            initiator_->progress();
            target_->progress();
        }
    } else {
        for (int i = 0; i < 1000; ++i) {
            target_->progress();
            std::this_thread::yield();
        }
    }
    EXPECT_EQ(1u, initiator_->closingConnectionCount());

    ASSERT_EQ(NIXL_SUCCESS, initiator_->loadRemoteConnInfo("target", targetConnInfo_));
    EXPECT_EQ(0u, initiator_->closingConnectionCount());
}

// When the target goes away, the pending flush fails, and the connection is still released.
TEST_P(ucxDisconnectFlush, FailedFlushReleasesConnection) {
    ASSERT_NO_FATAL_FAILURE(disconnectWithPendingNotif());

    // The notification cannot be delivered, so its send fails.
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed");
    target_.reset();
    EXPECT_TRUE(waitUntil("the closing connection to be released", [&] {
        notif_list_t notifs;
        EXPECT_EQ(NIXL_SUCCESS, initiator_->getNotifs(notifs));
        return initiator_->closingConnectionCount() == 0;
    }));
}

// The engine can be destroyed while a flush is still pending.
// Destroying the sender cancels the notification, as it did before the flush.
TEST_P(ucxDisconnectFlush, DestroyWithPendingFlush) {
    ASSERT_NO_FATAL_FAILURE(disconnectWithPendingNotif());
    const gtest::LogIgnoreGuard send_canceled("UCX AM send failed");
    initiator_.reset();
}

INSTANTIATE_TEST_SUITE_P(ucx,
                         ucxDisconnectFlush,
                         ::testing::Values(engineKind{"no_progress_thread", false, 0},
                                           engineKind{"progress_thread", true, 0},
                                           engineKind{"thread_pool", true, 2}),
                         [](const ::testing::TestParamInfo<engineKind> &info) {
                             return std::string(info.param.name);
                         });

} // namespace
