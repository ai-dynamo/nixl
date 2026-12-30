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
#include "nixl.h"
#include "nixl_monitor.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <poll.h>
#include <pthread.h>

#include "common.h"
#include "mocks/gmock_engine.h"

namespace {

using namespace std::chrono_literals;
using testing::ElementsAre;
using testing::UnorderedElementsAre;

// A backend request that completes when the test says so
struct mockRequest : public nixlBackendReqH {
    std::atomic<nixl_status_t> status = NIXL_IN_PROG;
    std::atomic<size_t> checks = 0;
    nixlBackendReqCallback *callback = nullptr;

    void
    complete(nixl_status_t result = NIXL_SUCCESS) {
        status = result;
        callback->completed(result);
    }
};

struct request {
    nixlXferReqH *handle;
    mockRequest *backend;
};

class completionMonitor : public testing::Test {
protected:
    void
    SetUp() override {
        ON_CALL(engine_, capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::NOTIF |
                                           nixl_backend_capability_t::COMPLETION));
        ON_CALL(engine_, prepXfer).WillByDefault(testing::WithArg<4>([this](nixlBackendReqH *&req) {
            req = &backendRequests_.emplace_back();
            return NIXL_SUCCESS;
        }));
        ON_CALL(engine_, postXfer)
            .WillByDefault(
                testing::WithArgs<4, 5>([](nixlBackendReqH *&req, const nixl_opt_b_args_t *args) {
                    auto *const backend = static_cast<mockRequest *>(req);
                    backend->callback = args->callback;
                    const nixl_status_t status = backend->status;
                    // Like a real backend, report a completion inside the post
                    if ((status == NIXL_SUCCESS) && (args->callback != nullptr)) {
                        args->callback->completed(status);
                    }
                    return status;
                }));
        ON_CALL(engine_, checkXfer).WillByDefault([](nixlBackendReqH *req) {
            auto *const backend = static_cast<mockRequest *>(req);
            const auto status = backend->status.load();
            ++backend->checks;
            return status;
        });

        agent_ = std::make_unique<nixlAgent>(name_, nixlAgentConfig());
        nixl_b_params_t params;
        engine_.SetToParams(params);
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(agent_->createBackend(gtest::GetMockBackendName(), params, backend),
                  NIXL_SUCCESS);

        const nixlBasicDesc desc(reinterpret_cast<uintptr_t>(buffer_.data()), buffer_.size(), 0);
        nixl_reg_dlist_t reg(DRAM_SEG);
        reg.addDesc(nixlBlobDesc(desc, ""));
        opts_.backends.push_back(backend);
        ASSERT_EQ(agent_->registerMem(reg, &opts_), NIXL_SUCCESS);
        descs_.addDesc(desc);
        monitor_ = std::make_unique<nixlCompletionMonitor>(*agent_);
    }

    void
    TearDown() override {
        for (auto &backend : backendRequests_) {
            backend.status = NIXL_SUCCESS;
        }
        for (nixlXferReqH *handle : handles_) {
            EXPECT_EQ(agent_->releaseXferReq(handle), NIXL_SUCCESS);
        }
    }

    [[nodiscard]] request
    createRequest() {
        nixlXferReqH *handle = nullptr;
        if (agent_->createXferReq(NIXL_WRITE, descs_, descs_, name_, handle, &opts_) !=
            NIXL_SUCCESS) {
            throw std::runtime_error("Failed to create a transfer request");
        }
        handles_.push_back(handle);
        return {handle, &backendRequests_.back()};
    }

    [[nodiscard]] nixl_status_t
    post(const request &req, nixlCompletionMonitor *monitor) {
        nixl_opt_args_t opts;
        opts.monitor = monitor;
        return agent_->postXferReq(req.handle, &opts);
    }

    [[nodiscard]] nixl_status_t
    post(const request &req) {
        return post(req, monitor_.get());
    }

    [[nodiscard]] bool
    readable() const {
        pollfd pfd = {monitor_->fd(), POLLIN, 0};
        return poll(&pfd, 1, 0) == 1;
    }

    [[nodiscard]] static auto
    completed(const request &req, nixl_status_t status = NIXL_SUCCESS) {
        return testing::FieldsAre(req.handle, status, 0u);
    }

    const std::string name_ = "monitor-agent";
    testing::NiceMock<mocks::GMockBackendEngine> engine_;
    std::deque<mockRequest> backendRequests_;
    std::vector<nixlXferReqH *> handles_;
    std::vector<char> buffer_ = std::vector<char>(64);
    nixl_opt_args_t opts_;
    nixl_xfer_dlist_t descs_{DRAM_SEG};
    std::vector<nixlXferCompletion> done_;
    std::unique_ptr<nixlAgent> agent_;
    std::unique_ptr<nixlCompletionMonitor> monitor_;
};

TEST_F(completionMonitor, WaitReturnsCompletedRequestOnce) {
    EXPECT_EQ(monitor_->waitAny(done_), NIXL_SUCCESS);
    EXPECT_TRUE(done_.empty());

    const request req = createRequest();
    ASSERT_EQ(post(req), NIXL_IN_PROG);
    EXPECT_EQ(monitor_->size(), 1u);
    EXPECT_TRUE(monitor_->contains(req.handle));
    EXPECT_EQ(monitor_->waitAny(done_, 0ms), NIXL_IN_PROG);
    EXPECT_TRUE(done_.empty());
    EXPECT_FALSE(readable());

    req.backend->complete();
    EXPECT_TRUE(readable());
    EXPECT_EQ(monitor_->waitAny(done_), NIXL_SUCCESS);
    EXPECT_THAT(done_, ElementsAre(completed(req)));
    EXPECT_EQ(monitor_->size(), 0u);
    EXPECT_FALSE(readable());
}

TEST_F(completionMonitor, RequestCompletedInPostIsReturned) {
    const request req = createRequest();
    req.backend->status = NIXL_SUCCESS;
    ASSERT_EQ(post(req), NIXL_SUCCESS);
    EXPECT_EQ(monitor_->size(), 1u);
    EXPECT_TRUE(readable());
    EXPECT_EQ(monitor_->waitAll(done_), NIXL_SUCCESS);
    EXPECT_THAT(done_, ElementsAre(completed(req)));
}

TEST_F(completionMonitor, WaitAllReturnsPartialResultsOnTimeout) {
    const gtest::LogIgnoreGuard guard("returned error status");
    const request first = createRequest(), second = createRequest(), third = createRequest();
    for (const request &req : {first, second, third}) {
        ASSERT_EQ(post(req), NIXL_IN_PROG);
    }

    first.backend->complete();
    EXPECT_EQ(monitor_->waitAny(done_), NIXL_SUCCESS);
    EXPECT_THAT(done_, ElementsAre(completed(first)));

    second.backend->complete(NIXL_ERR_BACKEND);
    EXPECT_EQ(monitor_->waitAll(done_, 10ms), NIXL_IN_PROG);
    EXPECT_THAT(done_, ElementsAre(completed(second, NIXL_ERR_BACKEND)));
    EXPECT_EQ(monitor_->size(), 1u);

    third.backend->complete();
    EXPECT_EQ(monitor_->waitAll(done_), NIXL_SUCCESS);
    EXPECT_THAT(done_, ElementsAre(completed(third)));
}

TEST_F(completionMonitor, WaitBlocksUntilCallbackOrTimeout) {
    const request req = createRequest();
    ASSERT_EQ(post(req), NIXL_IN_PROG);

    auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(monitor_->waitAny(done_, 20ms), NIXL_IN_PROG);
    EXPECT_GE(std::chrono::steady_clock::now() - start, 20ms);

    // Complete only after the wait has seen the request in progress, so that it must block
    const std::jthread backend([&, checks = req.backend->checks.load()](std::stop_token stop) {
        while (req.backend->checks == checks) {
            if (stop.stop_requested()) {
                return;
            }
            std::this_thread::yield();
        }
        req.backend->complete();
    });
    start = std::chrono::steady_clock::now();
    EXPECT_EQ(monitor_->waitAny(done_, 10s), NIXL_SUCCESS);
    // A wait that misses the wake-up also succeeds, but only at its time limit
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
    EXPECT_THAT(done_, ElementsAre(completed(req)));
}

TEST_F(completionMonitor, ReleaseAndRepostDetach) {
    nixlCompletionMonitor other(*agent_);
    const request released = createRequest(), moved = createRequest(), plain = createRequest();
    for (const request &req : {released, moved, plain}) {
        ASSERT_EQ(post(req), NIXL_IN_PROG);
        req.backend->status = NIXL_SUCCESS;
    }

    handles_.erase(handles_.begin());
    EXPECT_EQ(agent_->releaseXferReq(released.handle), NIXL_SUCCESS);
    EXPECT_FALSE(monitor_->contains(released.handle));

    EXPECT_EQ(post(moved, &other), NIXL_SUCCESS);
    EXPECT_FALSE(monitor_->contains(moved.handle));
    EXPECT_EQ(other.waitAll(done_), NIXL_SUCCESS);
    EXPECT_THAT(done_, ElementsAre(completed(moved)));

    EXPECT_EQ(post(plain, nullptr), NIXL_SUCCESS);
    EXPECT_EQ(monitor_->size(), 0u);
}

TEST_F(completionMonitor, FailedRepostDetachesFromBothMonitors) {
    const gtest::LogIgnoreGuard guard("failed to post the transfer request");
    nixlCompletionMonitor other(*agent_);
    const request req = createRequest();
    req.backend->status = NIXL_SUCCESS;
    ASSERT_EQ(post(req), NIXL_SUCCESS);
    EXPECT_TRUE(monitor_->contains(req.handle));

    req.backend->status = NIXL_ERR_BACKEND;
    EXPECT_EQ(post(req, &other), NIXL_ERR_BACKEND);
    EXPECT_FALSE(monitor_->contains(req.handle));
    EXPECT_FALSE(other.contains(req.handle));
}

TEST_F(completionMonitor, PostRejectsMonitorOfAnotherAgent) {
    const gtest::LogIgnoreGuard guard("completion monitor belongs to a different agent");
    const nixlAgent other_agent("other-agent", nixlAgentConfig());
    nixlCompletionMonitor other(other_agent);
    const request req = createRequest();

    EXPECT_EQ(post(req, &other), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(other.size(), 0u);
}

TEST_F(completionMonitor, SignalInterruptsWait) {
    const request first = createRequest(), second = createRequest();
    for (const request &req : {first, second}) {
        ASSERT_EQ(post(req), NIXL_IN_PROG);
    }
    first.backend->complete();

    struct sigaction action = {}, previous = {};
    action.sa_handler = [](int) {};
    ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
    std::jthread sender([waiter = pthread_self()](std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::this_thread::sleep_for(1ms);
            pthread_kill(waiter, SIGUSR1);
        }
    });
    EXPECT_EQ(monitor_->waitAll(done_, 10s), NIXL_ERR_CANCELED);
    sender.request_stop();
    sender.join();
    ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);

    // The request that completed before the signal stays attached
    EXPECT_TRUE(done_.empty());
    EXPECT_EQ(monitor_->size(), 2u);
    EXPECT_TRUE(readable());

    second.backend->complete();
    EXPECT_EQ(monitor_->waitAll(done_), NIXL_SUCCESS);
    EXPECT_THAT(done_, UnorderedElementsAre(completed(first), completed(second)));
}

} // namespace
