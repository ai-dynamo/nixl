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

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <poll.h>
#include <pthread.h>
#include <chrono>
#include <csignal>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "common.h"
#include "agent_data.h"
#include "nixl.h"
#include "nixl_monitor.h"
#include "mocks/gmock_engine.h"
#include "mocks/mock_backend_engine.h"

namespace gtest {
namespace agent {
    static constexpr const char *local_agent_name = "LocalAgent";

    // An agent whose backend reports completions, for notifications sent with a monitor
    class notifMonitorFixture : public testing::Test {
    protected:
        void
        SetUp() override {
            constexpr auto capabilities =
                nixl_backend_capability_t::NOTIF | nixl_backend_capability_t::COMPLETION;
            ON_CALL(engine_, capabilities()).WillByDefault(testing::Return(capabilities));
            nixlAgentConfig config;
            config.useProgThread = true;
            agent_ = std::make_unique<nixlAgent>(local_agent_name, config);
            nixl_b_params_t params;
            engine_.SetToParams(params);
            ASSERT_EQ(agent_->createBackend(GetMockBackendName(), params, backend_), NIXL_SUCCESS);
            monitor_ = std::make_unique<nixlCompletionMonitor>(*agent_);
            monitored_.monitor = monitor_.get();
        }

        // The monitor must not go while a send is pending.
        // A test that stopped early completes the rest here.
        void
        TearDown() override {
            for (size_t i = 0; i < callbacks_.size(); ++i) {
                complete(i, NIXL_ERR_CANCELED);
            }
        }

        // Completes the send with this index once, and forgets its callback
        void
        complete(size_t index, nixl_status_t status) {
            if (auto *callback = std::exchange(callbacks_.at(index), nullptr)) {
                callback->completed(status);
            }
        }

        // Leaves each send in progress, and keeps its callback to complete it later
        void
        holdSends() {
            ON_CALL(engine(), genNotif(testing::_, testing::_, testing::_))
                .WillByDefault(testing::WithArg<2>([this](const nixl_opt_b_args_t *args) {
                    callbacks_.push_back(args->callback);
                    return NIXL_IN_PROG;
                }));
        }

        [[nodiscard]] nixl_status_t
        send(const std::string &msg) {
            return agent_->genNotif(local_agent_name, msg, &monitored_);
        }

        mocks::GMockBackendEngine &
        engine() {
            return engine_;
        }

    private:
        // The agent calls it when it is destroyed
        testing::NiceMock<mocks::GMockBackendEngine> engine_;

    protected:
        std::unique_ptr<nixlAgent> agent_;
        nixlBackendH *backend_ = nullptr;
        std::unique_ptr<nixlCompletionMonitor> monitor_;
        nixl_opt_args_t monitored_;
        std::vector<nixlBackendReqCallback *> callbacks_;
        std::vector<nixlXferCompletion> completions_;
    };

    MATCHER_P(notifCompletion, status, "") {
        return (arg.req == nullptr) && (arg.status == status) && (arg.notifId == 0);
    }

    TEST_F(notifMonitorFixture, StalledSendDoesNotHoldBackOthers) {
        holdSends();
        ASSERT_EQ(send("stalled"), NIXL_SUCCESS);
        ASSERT_EQ(send("failed"), NIXL_SUCCESS);
        ASSERT_EQ(send("sent"), NIXL_SUCCESS);
        ASSERT_EQ(callbacks_.size(), 3u);
        EXPECT_EQ(monitor_->size(), 3u);

        // One wait returns all the ready ones
        complete(2, NIXL_SUCCESS);
        complete(1, NIXL_ERR_REMOTE_DISCONNECT);
        EXPECT_EQ(monitor_->waitAny(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_THAT(completions_,
                    testing::UnorderedElementsAre(notifCompletion(NIXL_SUCCESS),
                                                  notifCompletion(NIXL_ERR_REMOTE_DISCONNECT)));
        EXPECT_EQ(monitor_->size(), 1u);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds::zero()), NIXL_IN_PROG);
        EXPECT_TRUE(completions_.empty());

        complete(0, NIXL_SUCCESS);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::seconds(10)), NIXL_SUCCESS);
        EXPECT_THAT(completions_, testing::ElementsAre(notifCompletion(NIXL_SUCCESS)));
        EXPECT_EQ(monitor_->size(), 0u);
    }

    TEST_F(notifMonitorFixture, TimedOutWaitAllReturnsTheReadyOnes) {
        holdSends();
        ASSERT_EQ(send("stalled"), NIXL_SUCCESS);
        ASSERT_EQ(send("sent"), NIXL_SUCCESS);
        complete(1, NIXL_SUCCESS);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds(1)), NIXL_IN_PROG);
        EXPECT_THAT(completions_, testing::ElementsAre(notifCompletion(NIXL_SUCCESS)));
        EXPECT_EQ(monitor_->size(), 1u);
    }

    TEST_F(notifMonitorFixture, CompletionSignalsTheEventFd) {
        holdSends();
        ASSERT_EQ(send("msg"), NIXL_SUCCESS);
        pollfd pfd = {monitor_->fd(), POLLIN, 0};
        EXPECT_EQ(poll(&pfd, 1, 0), 0);
        complete(0, NIXL_SUCCESS);
        EXPECT_EQ(poll(&pfd, 1, 0), 1);
        EXPECT_EQ(monitor_->waitAny(completions_), NIXL_SUCCESS);
        EXPECT_THAT(completions_, testing::ElementsAre(notifCompletion(NIXL_SUCCESS)));
    }

    TEST_F(notifMonitorFixture, CompletionsFromAnotherThreadAreAllReported) {
        constexpr size_t count = 200;
        std::vector<std::jthread> backend;
        ON_CALL(engine(), genNotif(testing::_, testing::_, testing::_))
            .WillByDefault(testing::WithArg<2>([&](const nixl_opt_b_args_t *args) {
                backend.emplace_back(
                    [callback = args->callback] { callback->completed(NIXL_SUCCESS); });
                return NIXL_IN_PROG;
            }));
        size_t completed = 0;
        for (size_t i = 0; i < count; ++i) {
            ASSERT_EQ(send("msg"), NIXL_SUCCESS);
            ASSERT_EQ(monitor_->waitAny(completions_, std::chrono::milliseconds::zero()) < 0,
                      false);
            completed += completions_.size();
            EXPECT_EQ(monitor_->size(), i + 1 - completed);
        }
        ASSERT_EQ(monitor_->waitAll(completions_, std::chrono::seconds(10)), NIXL_SUCCESS);
        EXPECT_EQ(completed + completions_.size(), count);
        EXPECT_EQ(monitor_->size(), 0u);
        // The threads can still be returning from their callback
        monitor_.reset();
    }

    TEST_F(notifMonitorFixture, SendCompletedAtOnceIsReported) {
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        ASSERT_EQ(send("msg"), NIXL_SUCCESS);
        EXPECT_EQ(monitor_->size(), 1u);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_THAT(completions_, testing::ElementsAre(notifCompletion(NIXL_SUCCESS)));
    }

    TEST_F(notifMonitorFixture, CallbackInsideTheSendIsReportedOnce) {
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_))
            .WillOnce(testing::WithArg<2>([](const nixl_opt_b_args_t *args) {
                args->callback->completed(NIXL_ERR_REMOTE_DISCONNECT);
                return NIXL_IN_PROG;
            }));
        ASSERT_EQ(send("msg"), NIXL_SUCCESS);
        EXPECT_EQ(monitor_->size(), 1u);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_THAT(completions_,
                    testing::ElementsAre(notifCompletion(NIXL_ERR_REMOTE_DISCONNECT)));
        EXPECT_EQ(monitor_->size(), 0u);
    }

    TEST_F(notifMonitorFixture, RejectedSendIsReturnedAndNotAttached) {
        const gtest::LogIgnoreGuard failed("returned error status");
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_))
            .WillOnce(testing::Return(NIXL_ERR_REMOTE_DISCONNECT));
        EXPECT_EQ(send("msg"), NIXL_ERR_REMOTE_DISCONNECT);
        EXPECT_EQ(monitor_->size(), 0u);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_TRUE(completions_.empty());
    }

    TEST_F(notifMonitorFixture, SendThatThrowsIsNotAttached) {
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_))
            .WillOnce(testing::Throw(std::bad_alloc()))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_THROW((void)send("thrown"), std::bad_alloc);
        EXPECT_EQ(monitor_->size(), 0u);
        ASSERT_EQ(send("sent"), NIXL_SUCCESS);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_THAT(completions_, testing::ElementsAre(notifCompletion(NIXL_SUCCESS)));
    }

    TEST_F(notifMonitorFixture, SendWithoutMonitorKeepsThePlainPath) {
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_)).Times(0);
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_EQ(agent_->genNotif(local_agent_name, "msg"), NIXL_SUCCESS);
        EXPECT_EQ(monitor_->size(), 0u);
    }

    TEST_F(notifMonitorFixture, DestroyingTheMonitorWithAPendingSendAborts) {
        holdSends();
        ASSERT_EQ(send("msg"), NIXL_SUCCESS);
        EXPECT_DEATH(monitor_.reset(), "destroyed with pending notifications");
    }

    TEST_F(notifMonitorFixture, MonitorCanGoWithUncollectedResults) {
        holdSends();
        ASSERT_EQ(send("msg"), NIXL_SUCCESS);
        complete(0, NIXL_SUCCESS);
        monitor_.reset();
    }

    TEST_F(notifMonitorFixture, InterruptedWaitKeepsTheNotificationsAttached) {
        holdSends();
        ASSERT_EQ(send("sent"), NIXL_SUCCESS);
        ASSERT_EQ(send("failed"), NIXL_SUCCESS);
        ASSERT_EQ(send("stalled"), NIXL_SUCCESS);
        complete(0, NIXL_SUCCESS);
        complete(1, NIXL_ERR_REMOTE_DISCONNECT);

        struct sigaction action = {}, previous = {};
        action.sa_handler = [](int) {};
        ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
        // Declared before the sender, so the sender has stopped when the handler goes back
        const absl::Cleanup restore = [&previous] {
            EXPECT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
        };
        std::jthread sender([waiter = pthread_self()](std::stop_token stop) {
            while (!stop.stop_requested()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                pthread_kill(waiter, SIGUSR1);
            }
        });
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::seconds(10)), NIXL_ERR_CANCELED);
        sender.request_stop();
        sender.join();

        EXPECT_TRUE(completions_.empty());
        EXPECT_EQ(monitor_->size(), 3u);
        // An event loop learns that there is something to collect
        pollfd pfd = {monitor_->fd(), POLLIN, 0};
        EXPECT_EQ(poll(&pfd, 1, 0), 1);

        complete(2, NIXL_ERR_CANCELED);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::seconds(10)), NIXL_SUCCESS);
        EXPECT_THAT(completions_,
                    testing::UnorderedElementsAre(notifCompletion(NIXL_SUCCESS),
                                                  notifCompletion(NIXL_ERR_REMOTE_DISCONNECT),
                                                  notifCompletion(NIXL_ERR_CANCELED)));
        EXPECT_EQ(monitor_->size(), 0u);
    }

    TEST_F(notifMonitorFixture, TransferAndNotificationShareTheMonitor) {
        std::string buffer(256, 'x');
        const nixlBlobDesc desc(reinterpret_cast<uintptr_t>(buffer.data()), buffer.size(), 0);
        nixl_opt_args_t with_backend;
        with_backend.backends = {backend_};
        nixl_reg_dlist_t registered(DRAM_SEG);
        registered.addDesc(desc);
        ASSERT_EQ(agent_->registerMem(registered, &with_backend), NIXL_SUCCESS);
        nixl_xfer_dlist_t descs(DRAM_SEG);
        descs.addDesc(desc);
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            agent_->createXferReq(NIXL_WRITE, descs, descs, local_agent_name, req, &with_backend),
            NIXL_SUCCESS);

        nixlBackendReqCallback *xfer_callback = nullptr;
        nixl_status_t xfer_status = NIXL_IN_PROG;
        const absl::Cleanup release = [&] {
            if (xfer_callback && xfer_status == NIXL_IN_PROG) {
                xfer_status = NIXL_SUCCESS;
                xfer_callback->completed(NIXL_SUCCESS);
            }
            EXPECT_EQ(agent_->releaseXferReq(req), NIXL_SUCCESS);
        };
        EXPECT_CALL(engine(), postXfer)
            .WillOnce(testing::WithArg<5>([&](const nixl_opt_b_args_t *args) {
                xfer_callback = args->callback;
                return NIXL_IN_PROG;
            }));
        ON_CALL(engine(), checkXfer).WillByDefault([&](nixlBackendReqH *) { return xfer_status; });
        ASSERT_EQ(agent_->postXferReq(req, &monitored_), NIXL_IN_PROG);
        ASSERT_NE(xfer_callback, nullptr);
        holdSends();
        ASSERT_EQ(send("msg"), NIXL_SUCCESS);
        EXPECT_EQ(monitor_->size(), 2u);

        pollfd pfd = {monitor_->fd(), POLLIN, 0};
        xfer_status = NIXL_SUCCESS;
        xfer_callback->completed(NIXL_SUCCESS);
        EXPECT_EQ(poll(&pfd, 1, 0), 1);
        EXPECT_EQ(monitor_->waitAny(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_THAT(completions_,
                    testing::ElementsAre(
                        testing::AllOf(testing::Field(&nixlXferCompletion::req, req),
                                       testing::Field(&nixlXferCompletion::status, NIXL_SUCCESS))));

        complete(0, NIXL_SUCCESS);
        EXPECT_EQ(poll(&pfd, 1, 0), 1);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_THAT(completions_, testing::ElementsAre(notifCompletion(NIXL_SUCCESS)));
        EXPECT_EQ(monitor_->size(), 0u);
    }

    TEST_F(notifMonitorFixture, MonitorOfAnotherAgentIsRejected) {
        const nixlAgent other("OtherAgent", nixlAgentConfig());
        nixlCompletionMonitor foreign(other);
        nixl_opt_args_t params;
        params.monitor = &foreign;
        const gtest::LogIgnoreGuard rejected("completion monitor belongs to a different agent");
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_)).Times(0);
        EXPECT_EQ(agent_->genNotif(local_agent_name, "msg", &params), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(foreign.size(), 0u);
    }

    // A second backend, since an agent creates only one of each type
    class extraBackend {
    public:
        explicit extraBackend(nixl_backend_capability_t capabilities) {
            ON_CALL(gmock, capabilities()).WillByDefault(testing::Return(capabilities));
            gmock.SetToParams(params_);
            nixlBackendInitParams init;
            init.type = "EXTRA_BACKEND";
            init.customParams = &params_;
            engine_.emplace(&init);
            handle_.emplace(&*engine_);
        }

        [[nodiscard]] nixlBackendH *
        handle() {
            return &*handle_;
        }

        testing::NiceMock<mocks::GMockBackendEngine> gmock;

    private:
        nixl_b_params_t params_;
        std::optional<mocks::MockBackendEngine> engine_;
        std::optional<nixlBackendH> handle_;
    };

    TEST_F(notifMonitorFixture, BackendsThatCannotMonitorAreSkipped) {
        extraBackend no_completion(nixl_backend_capability_t::NOTIF);
        extraBackend transfers_only(nixl_backend_capability_t::NOTIF |
                                    nixl_backend_capability_t::COMPLETION);
        EXPECT_CALL(no_completion.gmock, genNotif(testing::_, testing::_, testing::_)).Times(0);
        EXPECT_CALL(no_completion.gmock, genNotif(testing::_, testing::_)).Times(0);
        EXPECT_CALL(transfers_only.gmock, genNotif(testing::_, testing::_, testing::_))
            .Times(2)
            .WillRepeatedly(testing::Return(NIXL_ERR_NOT_SUPPORTED));
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_))
            .WillOnce(testing::Return(NIXL_SUCCESS));

        monitored_.backends = {no_completion.handle(), transfers_only.handle(), backend_};
        ASSERT_EQ(send("msg"), NIXL_SUCCESS);
        EXPECT_EQ(monitor_->waitAll(completions_, std::chrono::milliseconds::zero()), NIXL_SUCCESS);
        EXPECT_THAT(completions_, testing::ElementsAre(notifCompletion(NIXL_SUCCESS)));

        monitored_.backends = {no_completion.handle(), transfers_only.handle()};
        const gtest::LogIgnoreGuard unsupported("supports monitored notifications");
        EXPECT_EQ(send("msg"), NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(monitor_->size(), 0u);
    }

    TEST_F(notifMonitorFixture, OtherErrorsDoNotTryTheNextBackend) {
        extraBackend failing(nixl_backend_capability_t::NOTIF |
                             nixl_backend_capability_t::COMPLETION);
        EXPECT_CALL(failing.gmock, genNotif(testing::_, testing::_, testing::_))
            .WillOnce(testing::Return(NIXL_ERR_BACKEND));
        EXPECT_CALL(engine(), genNotif(testing::_, testing::_, testing::_)).Times(0);
        monitored_.backends = {failing.handle(), backend_};
        const gtest::LogIgnoreGuard failed("returned error status NIXL_ERR_BACKEND");
        EXPECT_EQ(send("msg"), NIXL_ERR_BACKEND);
        EXPECT_EQ(monitor_->size(), 0u);
    }
} // namespace agent
} // namespace gtest
