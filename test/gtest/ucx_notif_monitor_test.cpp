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
// A monitored notification therefore stays in progress until the receiver gets notifications.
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
        ASSERT_NO_FATAL_FAILURE(connect(*receiver_, receiverName_));
        monitor_ = std::make_unique<nixlCompletionMonitor>(*sender_);
        monitored_.monitor = monitor_.get();
    }

    // The sender reports its pending sends when it goes, so the monitor goes after it
    void
    TearDown() override {
        sender_.reset();
        monitor_.reset();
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

    void
    connect(const nixlAgent &receiver, std::string &name) {
        std::string md;
        ASSERT_EQ(receiver.getLocalMD(md), NIXL_SUCCESS);
        ASSERT_EQ(sender_->loadRemoteMD(md, name), NIXL_SUCCESS);
    }

    // Gets notifications on the receiver until it has the message
    static void
    receive(nixlAgent &receiver, const std::string &msg) {
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (std::chrono::steady_clock::now() < deadline) {
            nixl_notifs_t notifs;
            ASSERT_EQ(receiver.getNotifs(notifs), NIXL_SUCCESS);
            for (const auto &received : notifs["sender"]) {
                // Not EXPECT_EQ, which would print a large message
                ASSERT_TRUE(received == msg)
                    << "received a different notification of " << received.size() << " bytes";
                return;
            }
            std::this_thread::yield();
        }
        FAIL() << "the receiver did not get a notification of " << msg.size() << " bytes";
    }

    void
    receive(const std::string &msg) {
        receive(*receiver_, msg);
    }

    // Exchanges a first notification, so that the connection is up before a send is held
    void
    establish() {
        ASSERT_EQ(sender_->genNotif(receiverName_, "ready"), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(receive("ready"));
    }

    // Sends a notification with the monitor, and checks that the idle receiver holds it back
    void
    hold(const std::string &payload) {
        ASSERT_EQ(sender_->genNotif(receiverName_, payload, &monitored_), NIXL_SUCCESS);
        ASSERT_EQ(monitor_->size(), 1u);
        ASSERT_EQ(monitor_->waitAny(completions_, 50ms), NIXL_IN_PROG);
        ASSERT_TRUE(completions_.empty());
    }

    void
    expectCompletion(nixl_status_t status) {
        ASSERT_EQ(monitor_->waitAll(completions_, 10s), NIXL_SUCCESS);
        ASSERT_EQ(completions_.size(), 1u);
        EXPECT_EQ(completions_[0].req, nullptr);
        EXPECT_EQ(completions_[0].status, status);
        EXPECT_EQ(monitor_->size(), 0u);
    }

    gtest::ScopedEnv env_;
    std::unique_ptr<nixlAgent> sender_;
    std::unique_ptr<nixlAgent> receiver_;
    std::string receiverName_;
    std::unique_ptr<nixlCompletionMonitor> monitor_;
    nixl_opt_args_t monitored_;
    std::vector<nixlXferCompletion> completions_;
};

// A small notification travels in the AM header, and a large one as rendezvous data
class ucxNotifMonitorSize : public ucxNotifMonitor, public ::testing::WithParamInterface<size_t> {
protected:
    // Bytes that differ, to see a payload that is cut or shifted
    [[nodiscard]] static std::string
    payload() {
        std::string payload(GetParam(), '\0');
        for (size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<char>((i * 31) + (i >> 8));
        }
        return payload;
    }
};

TEST_P(ucxNotifMonitorSize, CompletesOnceReceivedIntact) {
    ASSERT_NO_FATAL_FAILURE(establish());
    const std::string msg = payload();
    ASSERT_NO_FATAL_FAILURE(hold(msg));
    ASSERT_NO_FATAL_FAILURE(receive(msg));
    ASSERT_NO_FATAL_FAILURE(expectCompletion(NIXL_SUCCESS));
}

TEST_P(ucxNotifMonitorSize, FirstMessageOfAConnectionCompletes) {
    const std::string msg = payload();
    ASSERT_EQ(sender_->genNotif(receiverName_, msg, &monitored_), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(receive(msg));
    ASSERT_NO_FATAL_FAILURE(expectCompletion(NIXL_SUCCESS));
}

TEST_P(ucxNotifMonitorSize, ReceiverWithProgressThreadGetsIt) {
    const auto receiver = makeAgent("receiver-pt", true);
    std::string name;
    ASSERT_NO_FATAL_FAILURE(connect(*receiver, name));
    const std::string msg = payload();
    ASSERT_EQ(sender_->genNotif(name, msg, &monitored_), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(expectCompletion(NIXL_SUCCESS));
    ASSERT_NO_FATAL_FAILURE(receive(*receiver, msg));
}

TEST_P(ucxNotifMonitorSize, DestroyedReceiverReportsRemoteDisconnect) {
    ASSERT_NO_FATAL_FAILURE(establish());
    ASSERT_NO_FATAL_FAILURE(hold(payload()));
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    receiver_.reset();
    ASSERT_NO_FATAL_FAILURE(expectCompletion(NIXL_ERR_REMOTE_DISCONNECT));
}

TEST_P(ucxNotifMonitorSize, InvalidateRemoteMDReportsCanceled) {
    ASSERT_NO_FATAL_FAILURE(establish());
    ASSERT_NO_FATAL_FAILURE(hold(payload()));
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    ASSERT_EQ(sender_->invalidateRemoteMD(receiverName_), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(expectCompletion(NIXL_ERR_CANCELED));
}

TEST_P(ucxNotifMonitorSize, DestroyedSenderReportsPendingSends) {
    ASSERT_NO_FATAL_FAILURE(establish());
    ASSERT_NO_FATAL_FAILURE(hold(payload()));
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    sender_.reset();
    ASSERT_NO_FATAL_FAILURE(expectCompletion(NIXL_ERR_CANCELED));
}

INSTANTIATE_TEST_SUITE_P(ucxNotif,
                         ucxNotifMonitorSize,
                         ::testing::Values(1, 1000, 100 * 1000, large_payload_size));

TEST_F(ucxNotifMonitor, StalledReceiverDoesNotHideTheFailureOfAnother) {
    auto failing = makeAgent("failing", false);
    std::string failing_name;
    ASSERT_NO_FATAL_FAILURE(connect(*failing, failing_name));
    ASSERT_NO_FATAL_FAILURE(establish());
    ASSERT_EQ(sender_->genNotif(failing_name, "ready"), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(receive(*failing, "ready"));

    ASSERT_NO_FATAL_FAILURE(hold("stalled"));
    ASSERT_EQ(sender_->genNotif(failing_name, "lost", &monitored_), NIXL_SUCCESS);
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    failing.reset();
    ASSERT_EQ(monitor_->waitAny(completions_, 10s), NIXL_SUCCESS);
    ASSERT_EQ(completions_.size(), 1u);
    EXPECT_EQ(completions_[0].status, NIXL_ERR_REMOTE_DISCONNECT);

    ASSERT_NO_FATAL_FAILURE(receive("stalled"));
    ASSERT_NO_FATAL_FAILURE(expectCompletion(NIXL_SUCCESS));
}

// The receiver starts to fetch the data, and goes before or after it has all of it
TEST_F(ucxNotifMonitor, ReceiverCanGoWhileItFetchesANotification) {
    ASSERT_NO_FATAL_FAILURE(establish());
    ASSERT_NO_FATAL_FAILURE(hold(std::string(large_payload_size, 'r')));
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    const gtest::LogIgnoreGuard dropped("Dropped a notification of");
    nixl_notifs_t notifs;
    ASSERT_EQ(receiver_->getNotifs(notifs), NIXL_SUCCESS);
    receiver_.reset();
    ASSERT_EQ(monitor_->waitAll(completions_, 10s), NIXL_SUCCESS);
    ASSERT_EQ(completions_.size(), 1u);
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

    const gtest::LogIgnoreGuard unsupported("supports monitored notifications");
    EXPECT_EQ(sender->genNotif(name, "msg", &params), NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(monitor.size(), 0u);
}

} // namespace
