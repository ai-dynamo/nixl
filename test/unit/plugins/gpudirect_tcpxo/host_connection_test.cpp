/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Google LLC. All rights reserved.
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

#include <cstdint>

#include <algorithm>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nixl_types.h"

#include "control_channel.h"
#include "control_channel.pb.h"
#include "dxs_endpoint.h"
#include "host_connection.h"
#include "mpmc_queue.h"
#include "params.h"
#include "tcpxo_common.h"
#include "test_common.h"

#ifndef TCPXO_STUB_RXDM_DXS
#include "dxs/client/dxs-client-interface.h"
#else
#include "rxdm_dxs_stub.h"
#endif

namespace tcpxo {
namespace {
    using ::dxs::LinearizedRecvOpInterface;
    using ::dxs::RecvSocketInterface;
    using ::dxs::Reg;
    using ::dxs::SendOpInterface;
    using ::dxs::SendSocketInterface;
    using ::testing::ByMove;
    using ::testing::HasSubstr;
    using ::testing::Return;
    using ::testing::Test;
    using ::testing::UnorderedElementsAre;

    static constexpr char kDefaultNicDevName[] = "lo";

    static constexpr absl::Duration kConnectionReadyTimeout = absl::Seconds(5);
    static constexpr absl::Duration kPollInterval = absl::Milliseconds(10);

    class MockSendOp : public SendOpInterface {
    public:
        MOCK_METHOD(std::optional<absl::Status>, Test, (), (override));
#ifndef TCPXO_STUB_RXDM_DXS
        dxs::OpId
        GetOpId() const override {
            return 0;
        }

        dxs::MonotonicTs
        GetCompletionTime() const override {
            return {};
        }
#endif
    };

    class MockRecvOp : public LinearizedRecvOpInterface {
    public:
        MOCK_METHOD(std::optional<absl::StatusOr<uint64_t>>, Test, (), (override));
#ifndef TCPXO_STUB_RXDM_DXS
        dxs::OpId
        GetOpId() const override {
            return 0;
        }

        dxs::MonotonicTs
        GetCompletionTime() const override {
            return {};
        }
#endif
    };

    class MockSendSocket : public SendSocketInterface {
    public:
        std::optional<absl::Status>
        SocketReady() override {
            return absl::OkStatus();
        }
#ifndef TCPXO_STUB_RXDM_DXS
        dxs::WireSocketAddr
        Peer() const override {
            return {};
        }

        std::string
        Address() const override {
            return "";
        }
#endif

        MOCK_METHOD(absl::StatusOr<std::unique_ptr<SendOpInterface>>,
                    Send,
                    (uint64_t offset, size_t size, Reg reg_handle),
                    (override));
    };

    class MockRecvSocket : public RecvSocketInterface {
    public:
        std::optional<absl::Status>
        SocketReady() override {
            return absl::OkStatus();
        }
#ifndef TCPXO_STUB_RXDM_DXS
        dxs::WireSocketAddr
        Peer() const override {
            return {};
        }
#endif

        MOCK_METHOD(absl::StatusOr<std::unique_ptr<LinearizedRecvOpInterface>>,
                    RecvLinearized,
                    (uint64_t offset, size_t size, Reg reg_handle),
                    (override));
    };

    class MockHostConnection : public HostConnection {
    public:
        MockHostConnection(
            std::string remote_name,
            PeerHandle remote_handle,
            ControlChannel &channel,
            absl::flat_hash_map<EndpointPair, EndpointConnection> &&connection_map,
            MPMCQueue<std::pair<std::string, std::string>> &pending_notifs,
            HostConnectionTaskCallback host_connection_task_cb = []() {})
            : HostConnection(remote_name,
                             remote_handle,
                             channel,
                             std::move(connection_map),
                             GetUnsetParams(),
                             pending_notifs,
                             std::move(host_connection_task_cb)) {}

        MOCK_METHOD(bool,
                    EstablishEndpointConnections,
                    (const absl::flat_hash_set<EndpointPair> &),
                    (override));
    };

    class MockDxsEndpoint : public DxsEndpoint {
    public:
        MockDxsEndpoint(absl::string_view nic_dev_name,
                        absl::string_view nic_pci_path,
                        uint8_t fastrak_idx,
                        GpuDev &&gpu_dev)
            : DxsEndpoint(nic_dev_name, nic_pci_path, fastrak_idx, std::move(gpu_dev)) {}

        MOCK_METHOD(absl::StatusOr<DxsConnection>,
                    Listen,
                    (uint64_t max_num_flows_per_dxs_conn, absl::Duration dxs_listen_timeout_ms),
                    (override));
    };

    class HostConnectionTest : public Test {
    protected:
        void
        SetUp() override {
            initiator_control_channel_ = test::MakeControlChannel();

            ConnectionCallback target_connection_callback =
                [this](PeerHandle handle,
                       const AgentAddress &addr,
                       const AgentAddress &service_add,
                       const std::string &agent_name,
                       const DxsAddressExchangeMessage & /* unused */) {
                    auto mock_connection_map =
                        absl::flat_hash_map<EndpointPair, EndpointConnection>();
                    target_ = std::make_unique<HostConnection>("test_remote_2",
                                                               handle,
                                                               *target_control_channel_,
                                                               std::move(mock_connection_map),
                                                               GetUnsetParams(),
                                                               target_pending_notifs_,
                                                               []() {});
                };
            NotificationCallback target_notification_callback =
                [this](
                    PeerHandle handle, const AgentAddress &src, WorkloadNotificationMessage &&msg) {
                    target_pending_notifs_.Enqueue({src.ip(), msg.message()});
                };

            target_control_channel_ = test::MakeControlChannel(
                std::move(target_connection_callback),
                [this](PeerHandle handle,
                       const AgentAddress &socket_addr,
                       const AgentAddress &service_addr) {
                    if (optional_disconnection_callback_) {
                        optional_disconnection_callback_(handle, socket_addr, service_addr);
                    }
                },
                std::move(target_notification_callback));

            ASSERT_TRUE(initiator_control_channel_->Listen().ok());
            ASSERT_TRUE(target_control_channel_->Listen().ok());

            static constexpr char kInitiatorAgentName[] = "test_remote_1";
            auto handle_or_status = initiator_control_channel_->Connect(
                target_control_channel_->GetServiceAddress(), kInitiatorAgentName, {});
            ASSERT_TRUE(handle_or_status.ok());
            auto mock_connection_map = absl::flat_hash_map<EndpointPair, EndpointConnection>();
            initiator_ = std::make_unique<HostConnection>(kInitiatorAgentName,
                                                          *handle_or_status,
                                                          *initiator_control_channel_,
                                                          std::move(mock_connection_map),
                                                          GetUnsetParams(),
                                                          initiator_pending_notifs_,
                                                          []() {});
        }

        void
        WaitForConnectionReady(HostConnection &conn) {
            const auto start_wait = absl::Now();
            bool connected = false;
            while (absl::Now() - start_wait < kConnectionReadyTimeout) {
                const auto ready = conn.IsConnectionReady();
                if (ready.ok() && *ready) {
                    connected = true;
                    break;
                }
                absl::SleepFor(kPollInterval);
            }
            ASSERT_TRUE(connected);
        }

        DisconnectionCallback optional_disconnection_callback_{nullptr};

        MPMCQueue<std::pair<std::string, std::string>> initiator_pending_notifs_;
        MPMCQueue<std::pair<std::string, std::string>> target_pending_notifs_;

        std::unique_ptr<ControlChannel> initiator_control_channel_;
        std::unique_ptr<ControlChannel> target_control_channel_;

        std::unique_ptr<HostConnection> initiator_;
        std::unique_ptr<HostConnection> target_;
    };

    TEST_F(HostConnectionTest, ConnectionWorks) {
        WaitForConnectionReady(*initiator_);
    }

    TEST_F(HostConnectionTest, DisconnectionWorks) {
        WaitForConnectionReady(*initiator_);

        absl::Notification disconnected;
        optional_disconnection_callback_ = [&disconnected](PeerHandle /* unused */,
                                                           const AgentAddress & /* unused */,
                                                           const AgentAddress & /* unused */) {
            disconnected.Notify();
        };

        // speed up this test
        EXPECT_TRUE(initiator_control_channel_->Disconnect(initiator_->remote_handle()).ok());
        initiator_.reset();

        ASSERT_TRUE(disconnected.WaitForNotificationWithTimeout(test::kHeartbeatTimeout +
                                                                absl::Seconds(1)));
    }

    TEST_F(HostConnectionTest, SendNotification) {
        const std::string kExpectedMessage = "test message 1";

        // Send the notification now, even before we know the connection is ready
        EXPECT_TRUE(initiator_->SendNotification(kExpectedMessage).ok());

        const auto start_wait = absl::Now();
        while (absl::Now() - start_wait < kConnectionReadyTimeout) {
            if (target_pending_notifs_.size() > 0) {
                break;
            }
            absl::SleepFor(kPollInterval);
        }

        EXPECT_FALSE(target_pending_notifs_.size() == 0);
        auto msg_or_status = target_pending_notifs_.TryDequeue();
        ASSERT_TRUE(msg_or_status.ok());
        EXPECT_EQ(msg_or_status->second, kExpectedMessage);
    }

    TEST_F(HostConnectionTest, XferLifecycle) {
        WaitForConnectionReady(*initiator_);

        nixlTcpxoInitiatorReqH *handle = nullptr;
        EXPECT_EQ(initiator_->PrepXfer(NIXL_WRITE, {}, handle), absl::OkStatus());
        ASSERT_NE(handle, nullptr);

        // Before posting, CheckXfer reports kNotPosted.
        auto pre_post_status = initiator_->CheckXfer(*handle);
        ASSERT_TRUE(pre_post_status.ok());
        EXPECT_EQ(pre_post_status->state, XferState::kNotPosted);
        EXPECT_FALSE(pre_post_status->status.has_value());

        EXPECT_EQ(initiator_->PostXfer(*handle), absl::OkStatus());

        // Completed status is sticky across repeated CheckXfer calls.
        auto status_1 = initiator_->CheckXfer(*handle);
        ASSERT_TRUE(status_1.ok());
        EXPECT_EQ(status_1->state, XferState::kCompleted);
        EXPECT_EQ(status_1->status, absl::OkStatus());

        auto status_2 = initiator_->CheckXfer(*handle);
        ASSERT_TRUE(status_2.ok());
        EXPECT_EQ(status_2->state, XferState::kCompleted);
        EXPECT_EQ(status_2->status, absl::OkStatus());

        EXPECT_EQ(initiator_->ReleaseReqH(*handle), NIXL_SUCCESS);

        // Verify operations fail properly for an untracked/invalid request handle
        nixlTcpxoInitiatorReqH dummy_handle(NIXL_WRITE, *initiator_, {});
        EXPECT_EQ(initiator_->PostXfer(dummy_handle).code(), absl::StatusCode::kNotFound);
        auto dummy_status = initiator_->CheckXfer(dummy_handle);
        EXPECT_EQ(dummy_status.status().code(), absl::StatusCode::kNotFound);
    }

    // Verifies nixlTcpxoDxsOp transitions from unissued/in-progress to sticky completion and
    // Reset(), and confirms recv failures preserve their DXS absl::Status code and message.
    TEST(NixlTcpxoDxsOpTest, SendAndRecvLifecycle) {
        const DxsOpParams params = {{0, 0}, {0x1000, 128}, {0x2000, 128}, 1, 2, 0};

        // Unissued op returns std::nullopt.
        nixlTcpxoDxsOp send_op(NIXL_WRITE, nullptr, params, 0);
        EXPECT_EQ(send_op.checkXfer(absl::ZeroDuration(), absl::ZeroDuration()), std::nullopt);

        // In progress -> success, and terminal status is sticky without re-polling Test().
        auto mock_send = std::make_unique<MockSendOp>();
        EXPECT_CALL(*mock_send, Test())
            .WillOnce(Return(std::nullopt))
            .WillOnce(Return(absl::OkStatus()));
        send_op.set_dxs_op(std::move(mock_send));
        send_op.MarkStarted();

        EXPECT_EQ(send_op.checkXfer(absl::ZeroDuration(), absl::ZeroDuration()), std::nullopt);
        auto completed = send_op.checkXfer(absl::ZeroDuration(), absl::ZeroDuration());
        ASSERT_TRUE(completed.has_value());
        EXPECT_EQ(*completed, absl::OkStatus());
        auto sticky = send_op.checkXfer(absl::ZeroDuration(), absl::ZeroDuration());
        ASSERT_TRUE(sticky.has_value());
        EXPECT_EQ(*sticky, absl::OkStatus());

        // Reset clears completion state and underlying dxs_op.
        send_op.Reset();
        EXPECT_EQ(send_op.dxs_op(), nullptr);
        EXPECT_EQ(send_op.checkXfer(absl::ZeroDuration(), absl::ZeroDuration()), std::nullopt);

        // Recv op preserves DXS failure code and message.
        const std::string kRecvError = "recv ring full";
        auto mock_recv = std::make_unique<MockRecvOp>();
        EXPECT_CALL(*mock_recv, Test()).WillOnce(Return(absl::ResourceExhaustedError(kRecvError)));
        nixlTcpxoDxsOp recv_op(NIXL_READ, std::move(mock_recv), params, 1);
        recv_op.MarkStarted();

        auto recv_res = recv_op.checkXfer(absl::ZeroDuration(), absl::ZeroDuration());
        ASSERT_TRUE(recv_res.has_value());
        EXPECT_EQ(recv_res->code(), absl::StatusCode::kResourceExhausted);
        EXPECT_THAT(recv_res->message(), HasSubstr(kRecvError));
    }

    // Verifies an in-progress op exceeding its timeout completes with kCancelled, which maps to
    // NIXL_ERR_CANCELED at the top TCPXO boundary.
    TEST(NixlTcpxoDxsOpTest, TimeoutProducesCancelled) {
        const DxsOpParams params = {{0, 0}, {0x1000, 128}, {0x2000, 128}, 1, 2, 0};
        auto mock_send = std::make_unique<MockSendOp>();
        EXPECT_CALL(*mock_send, Test()).WillOnce(Return(std::nullopt));

        nixlTcpxoDxsOp op(NIXL_WRITE, std::move(mock_send), params, 0);
        op.MarkStarted();
        absl::SleepFor(absl::Milliseconds(5));

        auto res = op.checkXfer(absl::ZeroDuration(), absl::Nanoseconds(1));
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(res->code(), absl::StatusCode::kCancelled);
        EXPECT_EQ(AbslStatusToNixlStatus(*res, __FILE__, __LINE__), NIXL_ERR_CANCELED);
    }

    class ConnectedHostConnectionTest : public Test {
    protected:
        void
        SetUp() override {
            target_channel_ = test::MakeControlChannel();
            ASSERT_TRUE(target_channel_->Listen().ok());

            initiator_channel_ = test::MakeControlChannel();
            ASSERT_TRUE(initiator_channel_->Listen().ok());
            auto handle_or_status = initiator_channel_->Connect(
                target_channel_->GetServiceAddress(), "test_initiator", {});
            ASSERT_TRUE(handle_or_status.ok());

            endpoint_ = std::make_unique<MockDxsEndpoint>("lo", "0000:00:00.0", 0, GpuDev{});

            auto send_socket = std::make_unique<MockSendSocket>();
            mock_send_socket_ = send_socket.get();
            auto recv_socket = std::make_unique<MockRecvSocket>();
            mock_recv_socket_ = recv_socket.get();

            std::vector<DxsFlow> flows;
            flows.push_back(DxsFlow{
                .listen_socket = std::make_unique<test::MockListenSocket>(
                    test::kDefaultListenSocketPort, test::kDefaultNicAddr),
                .recv_socket = std::move(recv_socket),
                .send_socket = std::move(send_socket),
            });

            absl::flat_hash_map<EndpointPair, EndpointConnection> connection_map;
            connection_map.insert(
                {EndpointPair{0, 0},
                 EndpointConnection{*endpoint_, DxsConnection(std::move(flows))}});

            conn_ = std::make_unique<HostConnection>("test_remote",
                                                     *handle_or_status,
                                                     *initiator_channel_,
                                                     std::move(connection_map),
                                                     GetUnsetParams(),
                                                     pending_notifs_,
                                                     []() {});

            DxsAddressExchangeMessage listen_msg;
            auto *ep_pair = listen_msg.add_endpoint_pairs();
            ep_pair->set_local_fastrak_idx(0);
            ep_pair->set_remote_fastrak_idx(0);
            auto *addr = ep_pair->add_listen_handles();
            addr->mutable_addr()->set_addr("127.0.0.1");
            addr->set_port(12345);
            ASSERT_EQ(conn_->ParseRemoteListenMap(listen_msg), absl::OkStatus());
        }

        MPMCQueue<std::pair<std::string, std::string>> pending_notifs_;
        std::unique_ptr<ControlChannel> target_channel_;
        std::unique_ptr<ControlChannel> initiator_channel_;
        std::unique_ptr<MockDxsEndpoint> endpoint_;
        MockSendSocket *mock_send_socket_{nullptr};
        MockRecvSocket *mock_recv_socket_{nullptr};
        std::unique_ptr<HostConnection> conn_;
    };

    // Verifies a multi-op transfer stays kInProgress until every DXS op finishes, then transitions
    // to kCompleted with OkStatus.
    TEST_F(ConnectedHostConnectionTest, MultiOpInProgressThenSuccess) {
        std::vector<DxsOpParams> ops = {{{0, 0}, {0x1000, 100}, {0x2000, 100}, 1, 1, 0},
                                        {{0, 0}, {0x3000, 200}, {0x4000, 200}, 2, 2, 0}};
        nixlTcpxoInitiatorReqH *handle = nullptr;
        ASSERT_EQ(conn_->PrepXfer(NIXL_WRITE, std::move(ops), handle), absl::OkStatus());

        auto op0 = std::make_unique<MockSendOp>();
        auto op1 = std::make_unique<MockSendOp>();
        EXPECT_CALL(*op0, Test()).WillOnce(Return(absl::OkStatus()));
        EXPECT_CALL(*op1, Test()).WillOnce(Return(std::nullopt)).WillOnce(Return(absl::OkStatus()));

        EXPECT_CALL(*mock_send_socket_, Send(0, 100, 1)).WillOnce(Return(ByMove(std::move(op0))));
        EXPECT_CALL(*mock_send_socket_, Send(0, 200, 2)).WillOnce(Return(ByMove(std::move(op1))));

        ASSERT_EQ(conn_->PostXfer(*handle), absl::OkStatus());

        // First check: op0 succeeded, op1 still in progress -> overall kInProgress.
        auto in_prog = conn_->CheckXfer(*handle);
        ASSERT_TRUE(in_prog.ok());
        EXPECT_EQ(in_prog->state, XferState::kInProgress);
        EXPECT_FALSE(in_prog->status.has_value());

        // Second check: op1 completes -> overall kCompleted + OkStatus.
        auto done = conn_->CheckXfer(*handle);
        ASSERT_TRUE(done.ok());
        EXPECT_EQ(done->state, XferState::kCompleted);
        EXPECT_EQ(done->status, absl::OkStatus());
    }

    // Verifies that when multiple ops in a transfer fail, CheckXfer aggregates all failure reasons
    // into one sticky error status.
    TEST_F(ConnectedHostConnectionTest, MultiOpAggregatesAllFailureReasons) {
        std::vector<DxsOpParams> ops = {{{0, 0}, {0x1000, 100}, {0x2000, 100}, 1, 1, 0},
                                        {{0, 0}, {0x3000, 200}, {0x4000, 200}, 2, 2, 0},
                                        {{0, 0}, {0x5000, 300}, {0x6000, 300}, 3, 3, 0}};
        nixlTcpxoInitiatorReqH *handle = nullptr;
        ASSERT_EQ(conn_->PrepXfer(NIXL_WRITE, std::move(ops), handle), absl::OkStatus());

        const std::string kOp0Error = "ack error -5";
        const std::string kOp2Error = "queue full";
        auto op0 = std::make_unique<MockSendOp>();
        auto op1 = std::make_unique<MockSendOp>();
        auto op2 = std::make_unique<MockSendOp>();
        EXPECT_CALL(*op0, Test()).WillOnce(Return(absl::InternalError(kOp0Error)));
        EXPECT_CALL(*op1, Test()).WillOnce(Return(absl::OkStatus()));
        EXPECT_CALL(*op2, Test()).WillOnce(Return(absl::ResourceExhaustedError(kOp2Error)));

        EXPECT_CALL(*mock_send_socket_, Send(0, 100, 1)).WillOnce(Return(ByMove(std::move(op0))));
        EXPECT_CALL(*mock_send_socket_, Send(0, 200, 2)).WillOnce(Return(ByMove(std::move(op1))));
        EXPECT_CALL(*mock_send_socket_, Send(0, 300, 3)).WillOnce(Return(ByMove(std::move(op2))));

        ASSERT_EQ(conn_->PostXfer(*handle), absl::OkStatus());

        auto res1 = conn_->CheckXfer(*handle);
        ASSERT_TRUE(res1.ok());
        EXPECT_EQ(res1->state, XferState::kCompleted);
        ASSERT_TRUE(res1->status.has_value());
        EXPECT_EQ(res1->status->code(), absl::StatusCode::kInternal);
        EXPECT_THAT(res1->status->message(), HasSubstr(kOp0Error));
        EXPECT_THAT(res1->status->message(), HasSubstr("RESOURCE_EXHAUSTED"));
        EXPECT_THAT(res1->status->message(), HasSubstr(kOp2Error));

        // Failure status stays sticky until reposted.
        auto res2 = conn_->CheckXfer(*handle);
        ASSERT_TRUE(res2.ok());
        EXPECT_EQ(res2->state, XferState::kCompleted);
        EXPECT_EQ(res2->status, res1->status);
    }

    // Verifies reposting an in-progress handle fails with kAlreadyExists (NIXL_ERR_REPOST_ACTIVE),
    // while reposting after completion resets op/handle state and succeeds.
    TEST_F(ConnectedHostConnectionTest, ParallelRepostRejectedAndSequentialRepostSucceeds) {
        std::vector<DxsOpParams> ops = {{{0, 0}, {0x1000, 100}, {0x2000, 100}, 1, 1, 0}};
        nixlTcpxoInitiatorReqH *handle = nullptr;
        ASSERT_EQ(conn_->PrepXfer(NIXL_WRITE, std::move(ops), handle), absl::OkStatus());

        // First post stays in progress, then fails.
        const std::string kTransientError = "transient send error";
        auto first_op = std::make_unique<MockSendOp>();
        EXPECT_CALL(*first_op, Test())
            .WillOnce(Return(std::nullopt))
            .WillOnce(Return(absl::InternalError(kTransientError)));
        // Second post (after completion) succeeds.
        auto second_op = std::make_unique<MockSendOp>();
        EXPECT_CALL(*second_op, Test()).WillOnce(Return(absl::OkStatus()));

        EXPECT_CALL(*mock_send_socket_, Send(0, 100, 1))
            .WillOnce(Return(ByMove(std::move(first_op))))
            .WillOnce(Return(ByMove(std::move(second_op))));

        ASSERT_EQ(conn_->PostXfer(*handle), absl::OkStatus());
        auto in_prog = conn_->CheckXfer(*handle);
        ASSERT_TRUE(in_prog.ok());
        EXPECT_EQ(in_prog->state, XferState::kInProgress);

        // Parallel repost while in progress returns kAlreadyExists -> NIXL_ERR_REPOST_ACTIVE.
        absl::Status parallel_status = conn_->PostXfer(*handle);
        EXPECT_EQ(parallel_status.code(), absl::StatusCode::kAlreadyExists);
        EXPECT_EQ(AbslStatusToNixlStatus(parallel_status, __FILE__, __LINE__),
                  NIXL_ERR_REPOST_ACTIVE);

        // First post completes with failure.
        auto first_done = conn_->CheckXfer(*handle);
        ASSERT_TRUE(first_done.ok());
        EXPECT_EQ(first_done->state, XferState::kCompleted);
        ASSERT_TRUE(first_done->status.has_value());
        EXPECT_EQ(first_done->status->code(), absl::StatusCode::kInternal);
        EXPECT_THAT(first_done->status->message(), HasSubstr(kTransientError));

        // Sequential repost after completion succeeds and resets op/handle state cleanly.
        ASSERT_EQ(conn_->PostXfer(*handle), absl::OkStatus());
        auto second_done = conn_->CheckXfer(*handle);
        ASSERT_TRUE(second_done.ok());
        EXPECT_EQ(second_done->state, XferState::kCompleted);
        EXPECT_EQ(second_done->status, absl::OkStatus());
    }

    // Verifies that if PostXfer fails partway through issuing ops, the handle is marked inactive
    // and CheckXfer preserves the exact DXS error status.
    TEST_F(ConnectedHostConnectionTest, PostXferPartialIssueFailurePreservesError) {
        std::vector<DxsOpParams> ops = {{{0, 0}, {0x1000, 100}, {0x2000, 100}, 1, 1, 0},
                                        {{0, 0}, {0x3000, 200}, {0x4000, 200}, 2, 2, 0}};
        nixlTcpxoInitiatorReqH *handle = nullptr;
        ASSERT_EQ(conn_->PrepXfer(NIXL_WRITE, std::move(ops), handle), absl::OkStatus());

        const std::string kSlotsExhaustedError = "dxs op slots exhausted";
        auto op0 = std::make_unique<MockSendOp>();
        EXPECT_CALL(*mock_send_socket_, Send(0, 100, 1)).WillOnce(Return(ByMove(std::move(op0))));
        EXPECT_CALL(*mock_send_socket_, Send(0, 200, 2))
            .WillOnce(Return(ByMove(absl::ResourceExhaustedError(kSlotsExhaustedError))));

        absl::Status post_status = conn_->PostXfer(*handle);
        EXPECT_EQ(post_status.code(), absl::StatusCode::kResourceExhausted);
        EXPECT_FALSE(handle->post_active());

        auto check_status = conn_->CheckXfer(*handle);
        ASSERT_TRUE(check_status.ok());
        EXPECT_EQ(check_status->state, XferState::kCompleted);
        ASSERT_TRUE(check_status->status.has_value());
        EXPECT_EQ(check_status->status->code(), absl::StatusCode::kResourceExhausted);
        EXPECT_THAT(check_status->status->message(), HasSubstr(kSlotsExhaustedError));
    }

    // Verifies TestProgress polls remote-initiated transfers and enqueues the completion
    // notification only after the underlying DXS recv op completes.
    TEST_F(ConnectedHostConnectionTest, TestProgressHandlesRemoteInitiatedTransfers) {
        const DxsOpParams params = {{0, 0}, {0x1000, 128}, {0x2000, 128}, 1, 2, 0};
        auto mock_recv = std::make_unique<MockRecvOp>();
        EXPECT_CALL(*mock_recv, Test())
            .WillOnce(Return(std::nullopt))
            .WillOnce(Return(uint64_t{128}));
        EXPECT_CALL(*mock_recv_socket_, RecvLinearized(0, 128, 1))
            .WillOnce(Return(ByMove(std::move(mock_recv))));

        const std::string kExpectedNotif = "done_notif";
        std::vector<nixlTcpxoDxsOp> remote_ops;
        remote_ops.emplace_back(NIXL_READ, nullptr, params, 0);
        ASSERT_EQ(conn_->HandleRemoteXferOps(NIXL_READ, std::move(remote_ops), kExpectedNotif),
                  absl::OkStatus());

        // First tick: still in progress -> notification not enqueued yet.
        conn_->TestProgress();
        EXPECT_EQ(pending_notifs_.size(), 0);

        // Second tick: completes -> notification enqueued.
        conn_->TestProgress();
        ASSERT_EQ(pending_notifs_.size(), 1);
        auto notif = pending_notifs_.TryDequeue();
        ASSERT_TRUE(notif.ok());
        EXPECT_EQ(notif->second, kExpectedNotif);
    }

    TEST_F(HostConnectionTest, PostXferTriggersEstablishEndpointConnections) {
        static constexpr int kNumConns = 2;

        auto mock_target_channel = test::MakeControlChannel();
        ASSERT_TRUE(mock_target_channel->Listen().ok());

        auto mock_channel = test::MakeControlChannel();
        ASSERT_TRUE(mock_channel->Listen().ok());
        auto handle_or_status =
            mock_channel->Connect(mock_target_channel->GetServiceAddress(), "test_agent", {});
        ASSERT_TRUE(handle_or_status.ok());

        MPMCQueue<std::pair<std::string, std::string>> mock_notifs;

        std::vector<std::unique_ptr<DxsEndpoint>> mock_endpoints;
        absl::flat_hash_map<EndpointPair, EndpointConnection> mock_connection_map;
        for (uint8_t i = 0; i < kNumConns; ++i) {
            mock_endpoints.push_back(
                std::make_unique<MockDxsEndpoint>("lo", "0000:00:00.0", i, GpuDev{}));
        }
        for (auto i = 0u; i < kNumConns; ++i) {
            std::vector<DxsFlow> mock_flows;
            mock_flows.push_back(
                DxsFlow{.listen_socket = std::make_unique<test::MockListenSocket>(
                            test::kDefaultListenSocketPort, test::kDefaultNicAddr)});
            DxsConnection dummy_conn(std::move(mock_flows));
            mock_connection_map.insert(
                {EndpointPair{i, i},
                 EndpointConnection{*(mock_endpoints[i]), std::move(dummy_conn)}});
        }

        MockHostConnection mock_conn("test_remote_mock",
                                     *handle_or_status,
                                     *mock_channel,
                                     std::move(mock_connection_map),
                                     mock_notifs);

        std::vector<DxsOpParams> ops = {{{0, 0}, {0x1000, 100}, {0x2000, 100}, 1, 1, 0},
                                        {{1, 1}, {0x3000, 100}, {0x4000, 100}, 2, 2, 0},
                                        {{0, 0}, {0x5000, 100}, {0x6000, 100}, 3, 3, 0}};

        DxsAddressExchangeMessage dummy_msg;
        for (int i = 0; i < kNumConns; ++i) {
            auto *ep_pair = dummy_msg.add_endpoint_pairs();
            ep_pair->set_local_fastrak_idx(i);
            ep_pair->set_remote_fastrak_idx(i);
            auto *handle = ep_pair->add_listen_handles();
            handle->mutable_addr()->set_addr("127.0.0.1");
            handle->set_port(12345 + i);
        }
        EXPECT_EQ(mock_conn.ParseRemoteListenMap(dummy_msg), absl::OkStatus());

        nixlTcpxoInitiatorReqH *handle = nullptr;
        EXPECT_EQ(mock_conn.PrepXfer(NIXL_WRITE, std::move(ops), handle), absl::OkStatus());
        ASSERT_NE(handle, nullptr);

        const absl::flat_hash_set<EndpointPair> kEndpointsToEstablish = {{0, 0}, {1, 1}};
        EXPECT_CALL(mock_conn,
                    EstablishEndpointConnections(
                        UnorderedElementsAre(EndpointPair{0, 0}, EndpointPair{1, 1})))
            .WillOnce(Return(true));

        EXPECT_EQ(mock_conn.PostXfer(*handle), absl::OkStatus());
    }

    TEST_F(HostConnectionTest, ConstructXferMessageIncludesNotification) {
        nixlTcpxoInitiatorReqH handle_with_notif(NIXL_WRITE, *initiator_, {}, "xfer_notif");
        auto msg_with_notif = initiator_->ConstructXferMessageAndAssignFlows(handle_with_notif);
        ASSERT_TRUE(msg_with_notif.ok());
        EXPECT_TRUE(msg_with_notif->xfer().has_notif_message());
        EXPECT_EQ(msg_with_notif->xfer().notif_message(), "xfer_notif");

        nixlTcpxoInitiatorReqH handle_without_notif(NIXL_WRITE, *initiator_, {});
        auto msg_without_notif =
            initiator_->ConstructXferMessageAndAssignFlows(handle_without_notif);
        ASSERT_TRUE(msg_without_notif.ok());
        EXPECT_FALSE(msg_without_notif->xfer().has_notif_message());
    }

} // namespace
} // namespace tcpxo

int
main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
