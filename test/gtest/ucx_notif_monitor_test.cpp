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
#include "nixl.h"
#include "nixl_monitor.h"

#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;

// Far more than the sockets take from an idle receiver: about 256 KiB with the
// 64 KiB buffers set below
constexpr size_t large_payload_size = 16 * 1024 * 1024;

// A sender agent with a progress thread, which UCX needs to report completions, and a
// receiver agent without one, which reads its socket only while it gets notifications.
// A large notification therefore stays in progress until the receiver gets notifications.
class ucxNotifMonitor : public ::testing::Test {
protected:
    void
    SetUp() override {
        // On a host with NVIDIA GPUs, NIXL rejects transports without CUDA support
        const std::string tls =
            (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy";
        env_.addVar("UCX_TLS", tls);
        // Small socket buffers keep a large send in progress while the receiver is idle
        env_.addVar("UCX_TCP_SNDBUF", "65536");
        env_.addVar("UCX_TCP_RCVBUF", "65536");
        // With bcopy, since UCX TCP can complete a zero-copy send twice when its
        // connection fails while it is partly written (openucx/ucx#12376)
        env_.addVar("UCX_ZCOPY_THRESH", "inf");

        sender_ = makeAgent("sender", true);
        receiver_ = makeAgent("receiver", false);
        std::string md;
        ASSERT_EQ(receiver_->getLocalMD(md), NIXL_SUCCESS);
        ASSERT_EQ(sender_->loadRemoteMD(md, receiverName_), NIXL_SUCCESS);
        monitor_ = std::make_unique<nixlCompletionMonitor>(*sender_);
        monitored_.monitor = monitor_.get();
    }

    void
    TearDown() override {
        monitor_.reset();
        sender_.reset();
        receiver_.reset();
    }

    static std::unique_ptr<nixlAgent>
    makeAgent(const std::string &name, bool progress_thread) {
        nixlAgentConfig cfg;
        cfg.useProgThread = progress_thread;
        auto agent = std::make_unique<nixlAgent>(name, cfg);
        nixl_b_params_t params;
        nixl_mem_list_t mems;
        EXPECT_EQ(agent->getPluginParams("UCX", mems, params), NIXL_SUCCESS);
        nixlBackendH *backend = nullptr;
        EXPECT_EQ(agent->createBackend("UCX", params, backend), NIXL_SUCCESS);
        return agent;
    }

    // Gets notifications on the receiver until it has the message
    void
    receive(const std::string &msg) {
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (std::chrono::steady_clock::now() < deadline) {
            nixl_notifs_t notifs;
            ASSERT_EQ(receiver_->getNotifs(notifs), NIXL_SUCCESS);
            for (const auto &received : notifs["sender"]) {
                if (received == msg) {
                    return;
                }
            }
            std::this_thread::yield();
        }
        FAIL() << "the receiver did not get a notification of " << msg.size() << " bytes";
    }

    // Exchanges a first notification, so that the connection is up before a send is held
    void
    establish() {
        ASSERT_EQ(sender_->genNotif(receiverName_, "ready"), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(receive("ready"));
    }

    // Sends a large notification with the monitor, and checks that the idle receiver
    // holds it back.
    // Skips the test where the sockets take the send without the receiver.
    void
    holdLargeNotification(const std::string &payload) {
        ASSERT_EQ(sender_->genNotif(receiverName_, payload, &monitored_), NIXL_SUCCESS);
        ASSERT_EQ(monitor_->size(), 1u);
        const nixl_status_t status = monitor_->waitAny(completions_, 200ms);
        // Only a send that completed is a reason to skip, so that a lost completion still fails
        if ((status == NIXL_SUCCESS) && (completions_.size() == 1) &&
            (completions_[0].status == NIXL_SUCCESS)) {
            GTEST_SKIP() << "the sockets take a send of " << payload.size()
                         << " bytes without the receiver";
        }
        ASSERT_EQ(status, NIXL_IN_PROG);
        ASSERT_TRUE(completions_.empty());
    }

    gtest::ScopedEnv env_;
    std::unique_ptr<nixlAgent> sender_;
    std::unique_ptr<nixlAgent> receiver_;
    std::string receiverName_;
    std::unique_ptr<nixlCompletionMonitor> monitor_;
    nixl_opt_args_t monitored_;
    std::vector<nixlXferCompletion> completions_;
};

TEST_F(ucxNotifMonitor, SmallNotificationCompletes) {
    ASSERT_EQ(sender_->genNotif(receiverName_, "small", &monitored_), NIXL_SUCCESS);
    // The first send also waits for the receiver to set up the connection
    ASSERT_NO_FATAL_FAILURE(receive("small"));
    // UCX may complete the send at once or later in its callback: both are reported
    ASSERT_EQ(monitor_->waitAll(completions_, 10s), NIXL_SUCCESS);
    ASSERT_EQ(completions_.size(), 1u);
    EXPECT_EQ(completions_[0].req, nullptr);
    EXPECT_EQ(completions_[0].status, NIXL_SUCCESS);
    EXPECT_EQ(monitor_->size(), 0u);
}

TEST_F(ucxNotifMonitor, HeldNotificationCompletesOnceSent) {
    ASSERT_NO_FATAL_FAILURE(establish());
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(holdLargeNotification(payload));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(receive(payload));
    ASSERT_EQ(monitor_->waitAll(completions_, 10s), NIXL_SUCCESS);
    ASSERT_EQ(completions_.size(), 1u);
    EXPECT_EQ(completions_[0].req, nullptr);
    EXPECT_EQ(completions_[0].status, NIXL_SUCCESS);
}

TEST_F(ucxNotifMonitor, InvalidateRemoteMDReportsCanceledNotification) {
    ASSERT_NO_FATAL_FAILURE(establish());
    ASSERT_NO_FATAL_FAILURE(holdLargeNotification(std::string(large_payload_size, 'c')));
    if (IsSkipped()) {
        return;
    }

    // The forced close of the endpoint cancels the send that the receiver holds back
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    ASSERT_EQ(sender_->invalidateRemoteMD(receiverName_), NIXL_SUCCESS);
    ASSERT_EQ(monitor_->waitAll(completions_, 10s), NIXL_SUCCESS);
    ASSERT_EQ(completions_.size(), 1u);
    EXPECT_EQ(completions_[0].req, nullptr);
    EXPECT_EQ(completions_[0].status, NIXL_ERR_REMOTE_DISCONNECT);
}

TEST_F(ucxNotifMonitor, NotificationWithoutMonitorIsUnchanged) {
    ASSERT_EQ(sender_->genNotif(receiverName_, "plain"), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(receive("plain"));
    EXPECT_EQ(monitor_->size(), 0u);
    EXPECT_EQ(monitor_->waitAny(completions_, 0ms), NIXL_SUCCESS);
    EXPECT_TRUE(completions_.empty());
}

TEST_F(ucxNotifMonitor, SenderWithoutProgressThreadIsNotSupported) {
    const auto sender = makeAgent("sender-no-pt", false);
    std::string md;
    ASSERT_EQ(receiver_->getLocalMD(md), NIXL_SUCCESS);
    std::string name;
    ASSERT_EQ(sender->loadRemoteMD(md, name), NIXL_SUCCESS);
    nixlCompletionMonitor monitor(*sender);
    nixl_opt_args_t params;
    params.monitor = &monitor;

    const gtest::LogIgnoreGuard unsupported("does not support completion monitors");
    const gtest::LogIgnoreGuard failed("returned error status NIXL_ERR_NOT_SUPPORTED");
    EXPECT_EQ(sender->genNotif(name, "msg", &params), NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(monitor.size(), 0u);
}

} // namespace
