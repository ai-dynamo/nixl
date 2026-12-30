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
#include "mocks/gmock_engine.h"
#include "mocks/mock_codec.h"
#include "nixl_operations_agent.h"
#include "notif_registration.h"

#include <cuda_runtime_api.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using testing::_;
using testing::HasSubstr;
using testing::NiceMock;
using testing::Return;
using testing::ThrowsMessage;

constexpr char initiator_name[] = "operations-initiator";
constexpr char target_name[] = "operations-target";
constexpr char partial_deregistration[] =
    "^deregisterMem: deregistration failed on at least one backend with status NIXL_ERR_NOT_FOUND$";

template<size_t Size>
nixlBlobDesc
describe(const std::array<uint8_t, Size> &buffer) {
    return {reinterpret_cast<uintptr_t>(buffer.data()), buffer.size(), 0};
}

nixlAgentConfig
agentConfig() {
    nixlAgentConfig cfg;
    cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    cfg.captureTelemetry = true;
    return cfg;
}

class ignoreOperationsNotifs final : public nixlNotifCallback {
public:
    void
    received(std::string_view, std::string_view) override {}
};

class operationsAgentTest : public testing::Test {
protected:
    void
    SetUp() override {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
            (status == cudaSuccess && count == 0)) {
            GTEST_SKIP() << "Operations pools require a CUDA device";
        }
        ASSERT_EQ(status, cudaSuccess);
        env_.addVar("UCX_TLS", "tcp,cuda_copy");
        // These fixtures use contiguous transfers over TCP and CUDA copy.
        env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
    }

    void
    createUcx(nixlAgent &agent, nixlBackendH *&backend) {
        ASSERT_EQ(agent.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    }

    void
    createMockCodec(nixlAgent &agent,
                    mocks::codecControl &control,
                    nixlBackendH *&backend,
                    nixl_b_params_t params = {{"alignment_bytes", "64"},
                                              {"granularity_bytes", "16"}}) {
        params.emplace("control", std::to_string(reinterpret_cast<uintptr_t>(&control)));
        ASSERT_EQ(agent.createBackend("MOCK_CODEC", params, backend), NIXL_SUCCESS);
    }

    void
    createMemoryBackend(nixlAgent &agent,
                        NiceMock<mocks::GMockBackendEngine> &mock,
                        nixlBackendH *&backend) {
        ON_CALL(mock, supportsRemote()).WillByDefault(Return(false));
        ON_CALL(mock, supportsLocal()).WillByDefault(Return(false));
        ON_CALL(mock, capabilities()).WillByDefault(Return(nixl_backend_capability_t::NONE));
        ON_CALL(mock, getSupportedMems()).WillByDefault(Return(nixl_mem_list_t{DRAM_SEG}));
        nixl_b_params_t params;
        mock.SetToParams(params);
        ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, backend), NIXL_SUCCESS);
    }

    void
    registerBuffer(nixlAgent &agent,
                   const nixlBlobDesc &buffer,
                   nixl_mem_t mem = DRAM_SEG,
                   const nixl_opt_args_t *opts = nullptr) {
        nixl_reg_dlist_t descs(mem);
        descs.addDesc(buffer);
        ASSERT_EQ(agent.registerMem(descs, opts), NIXL_SUCCESS);
    }

    static void
    expectRegistration(nixlAgent &agent,
                       const nixl_xfer_dlist_t &descs,
                       nixlBackendH *backend,
                       nixl_status_t expected) {
        nixl_opt_args_t opts;
        opts.backends = {backend};
        nixlDlistH *list = nullptr;
        EXPECT_EQ(agent.prepXferDlist(descs, list, &opts), expected);
        EXPECT_EQ(list != nullptr, expected == NIXL_SUCCESS);
        if (list) {
            EXPECT_EQ(agent.releasedDlistH(list), NIXL_SUCCESS);
        }
    }

    void
    loadTarget(bool connection_only = false) {
        nixl_blob_t metadata;
        const auto status = connection_only ?
            target_->getLocalPartialMD(nixl_reg_dlist_t(DRAM_SEG), metadata) :
            target_->getLocalMD(metadata);
        ASSERT_EQ(status, NIXL_SUCCESS);
        std::string loaded_name;
        ASSERT_EQ(initiator_->loadRemoteMD(metadata, loaded_name), NIXL_SUCCESS);
        ASSERT_EQ(loaded_name, target_name);
    }

    void
    createPeers() {
        initiator_ = std::make_unique<nixlAgent>(initiator_name, agentConfig());
        target_ = std::make_unique<nixlAgent>(target_name, agentConfig());
        ASSERT_NO_FATAL_FAILURE(createUcx(*initiator_, initiatorUcx_));
        ASSERT_NO_FATAL_FAILURE(createUcx(*target_, targetUcx_));
    }

    void
    prepareBuffers() {
        ASSERT_NO_FATAL_FAILURE(registerBuffer(*initiator_, describe(local_)));
        ASSERT_NO_FATAL_FAILURE(registerBuffer(*target_, describe(remote_)));
        ASSERT_NO_FATAL_FAILURE(loadTarget());
    }

    nixl_status_t
    await(nixlOperationsAgent &operations,
          nixlOperationsXferReqH *request,
          nixl_status_t status,
          nixl_notifs_t &received) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            if (target_) {
                EXPECT_EQ(target_->getNotifs(received), NIXL_SUCCESS);
            }
            status = operations.getXferStatus(request);
            if (status == NIXL_IN_PROG) {
                std::this_thread::sleep_for(1ms);
            }
        }
        return status;
    }

    gtest::ScopedEnv env_;
    const gtest::LogIgnoreGuard ibWarning_{
        "IB device\\(s\\) were detected, but accelerated IB support was not found"};
    const gtest::LogIgnoreGuard efaWarning_{
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured"};
    const gtest::LogIgnoreGuard mockPluginProbe_{
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so"};
    std::array<uint8_t, 64> local_{};
    std::array<uint8_t, 64> remote_{};
    std::unique_ptr<nixlAgent> initiator_;
    std::unique_ptr<nixlAgent> target_;
    nixlBackendH *initiatorUcx_ = nullptr;
    nixlBackendH *targetUcx_ = nullptr;
};

TEST(OperationsAgent, RequiresCoreAgent) {
    EXPECT_THROW(nixlOperationsAgent{nixlOperationsAgentConfig{}}, std::runtime_error);
}

TEST_F(operationsAgentTest, EmptyCodecMapRegistersOnlyStorageHeaders) {
    NiceMock<mocks::GMockBackendEngine> mock;
    nixlBackendMD headers(true);
    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *backend = nullptr;
    ASSERT_NO_FATAL_FAILURE(createMemoryBackend(agent, mock, backend));
    EXPECT_CALL(mock, registerMem(_, DRAM_SEG, _))
        .WillOnce([&](const nixlBlobDesc &desc, auto, auto *&out) {
            EXPECT_EQ(desc.len, 4 * 1024 * 1024);
            out = &headers;
            return NIXL_SUCCESS;
        });
    EXPECT_CALL(mock, deregisterMem(&headers)).Times(1);
    EXPECT_NO_THROW(nixlOperationsAgent({.agent = &agent, .backends = {}}));
}

TEST_F(operationsAgentTest, DramOnlyCodecDoesNotRequireVramBackend) {
    mocks::codecControl control;
    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *codec = nullptr;
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec));

    const nixlOperationsAgentConfig config{
        .agent = &agent,
        .backends = {{"MOCK_CODEC", codec}},
    };
    EXPECT_NO_THROW((void)nixlOperationsAgent(config));
    EXPECT_EQ(control.registrationCalls, 2u); // DRAM payload and storage headers
    EXPECT_EQ(control.deregistrationCalls, 2u);
}

TEST_F(operationsAgentTest, VramOnlyCodecDoesNotRequireDramPayload) {
    NiceMock<mocks::GMockBackendEngine> dram_backend_engine;
    mocks::codecControl control;
    nixlBackendMD headers(true);
    nixlAgent agent(initiator_name, agentConfig());
    control.registerVramOnly = true;
    nixlBackendH *dram_backend = nullptr, *codec = nullptr;
    ASSERT_NO_FATAL_FAILURE(createMemoryBackend(agent, dram_backend_engine, dram_backend));
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec));
    EXPECT_CALL(dram_backend_engine, registerMem(_, DRAM_SEG, _))
        .WillOnce([&](const nixlBlobDesc &desc, auto, auto *&out) {
            EXPECT_EQ(desc.len, 4 * 1024 * 1024);
            out = &headers;
            return NIXL_SUCCESS;
        });
    EXPECT_CALL(dram_backend_engine, deregisterMem(&headers)).Times(1);

    const nixlOperationsAgentConfig config{
        .agent = &agent,
        .backends = {{"MOCK_CODEC", codec}},
    };
    EXPECT_NO_THROW((void)nixlOperationsAgent(config));
    EXPECT_EQ(control.registrationCalls, 1u); // VRAM payload only
    EXPECT_EQ(control.deregistrationCalls, 1u);
}

TEST_F(operationsAgentTest, RejectsRequiredPayloadRegistrationFailure) {
    const gtest::LogIgnoreGuard failed_registration("registration failed for the specified");
    constexpr size_t payload_bytes = 256 * 1024 * 1024;

    for (const auto memory : {DRAM_SEG, VRAM_SEG}) {
        SCOPED_TRACE(memory);
        NiceMock<mocks::GMockBackendEngine> mock;
        mocks::codecControl control;
        nixlBackendMD dram_registration(true);
        nixlAgent agent(initiator_name, agentConfig());

        ON_CALL(mock, supportsRemote()).WillByDefault(Return(false));
        ON_CALL(mock, capabilities())
            .WillByDefault(
                Return(nixl_backend_capability_t::LOCAL | nixl_backend_capability_t::TRANSFORM));
        ON_CALL(mock, getSupportedMems())
            .WillByDefault(Return(nixl_mem_list_t{DRAM_SEG, VRAM_SEG}));
        ON_CALL(mock, loadLocalMD(_, _)).WillByDefault([](auto *input, auto *&output) {
            output = input;
            return NIXL_SUCCESS;
        });
        if (memory == VRAM_SEG) {
            EXPECT_CALL(mock, registerMem(_, DRAM_SEG, _))
                .WillOnce([&](const nixlBlobDesc &desc, auto, auto *&out) {
                    EXPECT_EQ(desc.len, payload_bytes);
                    out = &dram_registration;
                    return NIXL_SUCCESS;
                });
            EXPECT_CALL(mock, deregisterMem(&dram_registration)).Times(1);
        } else {
            EXPECT_CALL(mock, deregisterMem(_)).Times(0);
        }
        EXPECT_CALL(mock, registerMem(_, memory, _))
            .WillOnce([&](const nixlBlobDesc &desc, auto, auto *&) {
                EXPECT_EQ(desc.len, payload_bytes);
                return NIXL_ERR_NOT_ALLOWED;
            });

        nixlBackendH *both = nullptr, *rejecting = nullptr;
        nixl_b_params_t params{{"alignment_bytes", "64"}, {"granularity_bytes", "16"}};
        mock.SetToParams(params);
        const auto mock_type = gtest::GetMockBackendName();
        ASSERT_EQ(agent.createBackend(mock_type, params, both), NIXL_SUCCESS);
        control.registerVramOnly = memory == VRAM_SEG;
        control.rejectRegistration = true;
        ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, rejecting));

        const nixlOperationsAgentConfig config{
            .agent = &agent,
            .backends = {{mock_type, both}, {"MOCK_CODEC", rejecting}},
        };
        EXPECT_THAT(
            [&] { nixlOperationsAgent operations(config); },
            ThrowsMessage<std::runtime_error>("Register operations pool: NIXL_ERR_BACKEND"));
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&mock));
        EXPECT_EQ(control.registrationCalls, 1u);
        EXPECT_EQ(control.deregistrationCalls, 0u);
        EXPECT_EQ(
            agent.registerNotifCallback("_NIXLS_", std::make_shared<ignoreOperationsNotifs>()),
            NIXL_SUCCESS);
        EXPECT_EQ(agent.deregisterNotifCallback("_NIXLS_"), NIXL_SUCCESS);
    }
}

TEST_F(operationsAgentTest, CodecWithoutPayloadMemoryIsRejected) {
    mocks::codecControl control;
    nixlAgent agent(initiator_name, agentConfig());
    control.registerNoMemory = true;
    nixlBackendH *codec = nullptr;
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec));

    const nixlOperationsAgentConfig config{
        .agent = &agent,
        .backends = {{"MOCK_CODEC", codec}},
    };
    EXPECT_THAT([&] { nixlOperationsAgent operations(config); },
                ThrowsMessage<std::runtime_error>(
                    HasSubstr("Operations codec MOCK_CODEC supports no payload memory")));
    EXPECT_EQ(control.registrationCalls, 0u);
}

TEST_F(operationsAgentTest, DirectReadWriteWithCorePeer) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlOperationsAgent operations({.agent = initiator_.get(), .backends = {}});
    ASSERT_NO_FATAL_FAILURE(prepareBuffers());

    nixl_xfer_dlist_t local_descs(DRAM_SEG), remote_descs(DRAM_SEG);
    local_descs.addDesc(describe(local_));
    remote_descs.addDesc(describe(remote_));
    std::iota(local_.begin(), local_.end(), uint8_t{1});

    for (const auto operation : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(nixlEnumStrings::xferOpStr(operation));
        const std::string expected_notif = operation == NIXL_WRITE ? "write" : "";
        if (operation == NIXL_READ) {
            local_.fill(0);
        }
        nixl_operations_opt_args_t args;
        args.notif = operation == NIXL_WRITE ? "write" : "replaced on post";
        args.trackFlags = operation == NIXL_WRITE ? NIXL_XFER_TRACK_SUCCESSES : 0;
        const auto post_notif =
            operation == NIXL_READ ? std::optional<nixl_blob_t>{""} : std::nullopt;
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(operations.createXferReq(
                      operation, local_descs, remote_descs, target_name, request, &args),
                  NIXL_SUCCESS);
        EXPECT_EQ(operations.getXferStatus(request), NIXL_ERR_NOT_POSTED);
        nixl_notifs_t received;
        ASSERT_EQ(await(operations, request, operations.postXferReq(request, post_notif), received),
                  NIXL_SUCCESS);
        nixl_xfer_entry_events_t events{{99, NIXL_ERR_BACKEND}};
        EXPECT_EQ(operations.getXferStatus(request, events),
                  args.trackFlags ? NIXL_ERR_NOT_SUPPORTED : NIXL_ERR_INVALID_PARAM);
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events.front().index, 99u);
        EXPECT_EQ(events.front().status, NIXL_ERR_BACKEND);
        EXPECT_EQ(local_, remote_);
        EXPECT_EQ(local_.front(), 1);
        nixl_xfer_telem_t telemetry;
        ASSERT_EQ(operations.getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.totalBytes, local_.size());
        EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_NOT_ALLOWED);
        ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (received.empty() && std::chrono::steady_clock::now() < deadline) {
            nixl_notifs_t unused;
            ASSERT_EQ(operations.getNotifs(unused), NIXL_SUCCESS);
            ASSERT_EQ(target_->getNotifs(received), NIXL_SUCCESS);
            if (received.empty()) {
                std::this_thread::sleep_for(1ms);
            }
        }
        EXPECT_EQ(received[initiator_name], (std::vector<nixl_blob_t>{expected_notif}));
    }
}

TEST_F(operationsAgentTest, RejectsBackendConfigurationOnPlainTransferAtCreation) {
    env_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    mocks::codecControl control;
    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *codec = nullptr;
    ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec));
    nixlOperationsAgent operations({.agent = &agent, .backends = {{"MOCK_CODEC", codec}}});
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, describe(local_)));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, describe(remote_)));

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc(describe(local_));
    remote.addDesc(describe(remote_));
    nixl_operations_opt_args_t args;
    nixlOperationsXferReqH *request = nullptr;
    const auto create = [&] {
        return operations.createXferReq(NIXL_WRITE, local, remote, initiator_name, request, &args);
    };
    ASSERT_EQ(create(), NIXL_SUCCESS);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

    request = nullptr;
    args.ops.front().backendCfg = nixl::ops::backendSpecificCfg{codec, {}};
    EXPECT_EQ(create(), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(request, nullptr);
}

TEST_F(operationsAgentTest, PreparedSelectionsSurviveListReleaseAndRejectStaleMetadata) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlOperationsAgent operations({.agent = initiator_.get(), .backends = {}});
    ASSERT_NO_FATAL_FAILURE(prepareBuffers());
    std::iota(local_.begin(), local_.end(), uint8_t{1});

    constexpr size_t block_bytes = 4;
    constexpr size_t stride = 8;
    nixl_stride_dlist_t local_descs(DRAM_SEG), remote_descs(DRAM_SEG);
    local_descs.addDesc({describe(local_).addr, block_bytes, 0, stride, 4});
    remote_descs.addDesc({describe(remote_).addr, block_bytes, 0, stride, 4});
    const std::array local_indices{3, 0};
    const std::array remote_indices{1, 2};
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(operations.prepXferDlist(local_descs, local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(target_name, remote_descs, remote_list), NIXL_SUCCESS);

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_WRITE, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_SUCCESS);
    ASSERT_EQ(initiator_->invalidateRemoteMD(target_name), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(loadTarget());

    const gtest::LogIgnoreGuard stale_request("not posting stale handle");
    EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(operations.getXferStatus(request), NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_NOT_ALLOWED);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

    const gtest::LogIgnoreGuard stale_list("prepped descriptor lists must be re-created");
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_WRITE, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_ERR_NOT_FOUND);
    ASSERT_EQ(request, nullptr);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(target_name, remote_descs, remote_list), NIXL_SUCCESS);

    std::array<uint8_t, 64> expected_remote{};
    for (size_t i = 0; i < local_indices.size(); ++i) {
        std::copy_n(local_.begin() + local_indices[i] * stride,
                    block_bytes,
                    expected_remote.begin() + remote_indices[i] * stride);
    }
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_WRITE, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_SUCCESS);
    nixl_notifs_t received;
    ASSERT_EQ(await(operations, request, operations.postXferReq(request), received), NIXL_SUCCESS);
    EXPECT_EQ(remote_, expected_remote);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

    local_.fill(0);
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_READ, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(await(operations, request, operations.postXferReq(request), received), NIXL_SUCCESS);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
    std::array<uint8_t, 64> expected_local{};
    for (size_t i = 0; i < local_indices.size(); ++i) {
        std::copy_n(expected_remote.begin() + remote_indices[i] * stride,
                    block_bytes,
                    expected_local.begin() + local_indices[i] * stride);
    }
    EXPECT_EQ(local_, expected_local);
}

TEST_F(operationsAgentTest, DuplicateAttachmentKeepsOriginalCallbackAndRollsBackPools) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixl_blob_t baseline;
    ASSERT_EQ(target_->getLocalMD(baseline), NIXL_SUCCESS);
    const nixlOperationsAgentConfig cfg{.agent = target_.get(), .backends = {}};
    {
        nixlOperationsAgent operations(cfg);
        nixl_blob_t attached, after_duplicate;
        ASSERT_EQ(target_->getLocalMD(attached), NIXL_SUCCESS);
        EXPECT_NE(attached, baseline);
        EXPECT_THROW(nixlOperationsAgent{cfg}, std::runtime_error);
        ASSERT_EQ(target_->getLocalMD(after_duplicate), NIXL_SUCCESS);
        EXPECT_EQ(after_duplicate, attached);

        ASSERT_NO_FATAL_FAILURE(loadTarget(true));
        ASSERT_EQ(initiator_->genNotif(target_name, "_NIXLS_unknown"), NIXL_SUCCESS);
        ASSERT_EQ(initiator_->genNotif(target_name, "application"), NIXL_SUCCESS);
        nixl_notifs_t received;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (received.empty() && std::chrono::steady_clock::now() < deadline) {
            ASSERT_EQ(operations.getNotifs(received), NIXL_SUCCESS);
            nixl_notifs_t unused;
            ASSERT_EQ(initiator_->getNotifs(unused), NIXL_SUCCESS);
            if (received.empty()) {
                std::this_thread::sleep_for(1ms);
            }
        }
        EXPECT_EQ(received[initiator_name], (std::vector<nixl_blob_t>{"application"}));
    }
    nixl_blob_t detached;
    ASSERT_EQ(target_->getLocalMD(detached), NIXL_SUCCESS);
    EXPECT_EQ(detached, baseline);
    ASSERT_EQ(target_->registerNotifCallback("_NIXLS_", std::make_shared<ignoreOperationsNotifs>()),
              NIXL_SUCCESS);
    ASSERT_EQ(target_->deregisterNotifCallback("_NIXLS_"), NIXL_SUCCESS);
    EXPECT_NO_THROW(nixlOperationsAgent{cfg});
}

TEST_F(operationsAgentTest, RegistrationUnwindsAfterFailure) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    const auto receiver = std::make_shared<ignoreOperationsNotifs>();
    EXPECT_THAT(
        [&] {
            // Use the same guard that owns the prefix during operations construction, before the
            // optional progress worker has started successfully.
            nixlOperations::operationsNotifRegistration registration(*target_);
            EXPECT_EQ(registration.attach(receiver), NIXL_SUCCESS);
            EXPECT_EQ(target_->registerNotifCallback("_NIXLS_", receiver), NIXL_ERR_INVALID_PARAM);
            throw std::runtime_error("failure after registration");
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("failure after registration")));
    EXPECT_EQ(target_->deregisterNotifCallback("_NIXLS_"), NIXL_ERR_NOT_FOUND);
    EXPECT_NO_THROW(nixlOperationsAgent({.agent = target_.get(), .backends = {}}));
}

TEST_F(operationsAgentTest, PlainPreparedTransferHonorsStepMergeOption) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlOperationsAgent operations({.agent = initiator_.get(), .backends = {}});
    ASSERT_NO_FATAL_FAILURE(prepareBuffers());

    const auto src = describe(local_);
    const auto dst = describe(remote_);
    const auto block_bytes = local_.size() / 2;
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (const size_t offset : {size_t{0}, block_bytes}) {
        local.addDesc({src.addr + offset, block_bytes, src.devId});
        remote.addDesc({dst.addr + offset, block_bytes, dst.devId});
    }
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(operations.prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(target_name, remote, remote_list), NIXL_SUCCESS);

    std::iota(local_.begin(), local_.end(), uint8_t{1});
    constexpr std::array indices{0, 1};
    for (const bool skip_merge : {false, true}) {
        SCOPED_TRACE(skip_merge);
        remote_.fill(0);
        nixl_operations_opt_args_t opts;
        if (skip_merge) {
            opts.ops = {nixl::ops::op_xfer_t{.skipDescMerge = true}};
        }
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(operations.makeXferReq(
                      NIXL_WRITE, local_list, indices, remote_list, indices, request, &opts),
                  NIXL_SUCCESS);
        nixl_notifs_t received;
        ASSERT_EQ(await(operations, request, operations.postXferReq(request), received),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_, local_);
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(operations.getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.descCount, skip_merge ? 2u : 1u);
        EXPECT_EQ(telemetry.totalBytes, local_.size());
        ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
    }
    ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, ActiveReleasePreservesSinglePostRequest) {
    env_.unsetVar("NIXL_TELEMETRY_ENABLE");
    env_.unsetVar("NIXL_TELEMETRY_DIR");
    env_.unsetVar("NIXL_TELEMETRY_EXPORTER");
    const gtest::LogIgnoreGuard no_telemetry("cannot return values when telemetry is not enabled");
    const gtest::LogIgnoreGuard incomplete("Transfer is not complete yet");
    for (const bool native_capture : {true, false}) {
        SCOPED_TRACE(native_capture);
        NiceMock<mocks::GMockBackendEngine> mock;
        nixlBackendMD registration_md(true);
        nixlBackendReqH request_md;
        std::atomic<bool> complete{false};
        ON_CALL(mock, supportsRemote()).WillByDefault(Return(false));
        ON_CALL(mock, registerMem(_, _, _)).WillByDefault([&](const auto &, auto, auto *&out) {
            out = &registration_md;
            return NIXL_SUCCESS;
        });
        ON_CALL(mock, loadLocalMD(_, _)).WillByDefault([](auto *in, auto *&out) {
            out = in;
            return NIXL_SUCCESS;
        });
        const auto prepare = [&](auto &, auto &, auto &, auto &, auto *&out, auto *opts) {
            EXPECT_EQ(opts->customParam, "local transport parameters");
            out = &request_md;
            return NIXL_SUCCESS;
        };
        ON_CALL(mock, prepXfer(_, _, _, _, _, _)).WillByDefault(prepare);
        EXPECT_CALL(mock, postXfer(_, _, _, _, _, _))
            .WillOnce(Return(NIXL_IN_PROG))
            .WillOnce(Return(NIXL_SUCCESS));
        EXPECT_CALL(mock, checkXfer(&request_md)).WillRepeatedly([&](auto *) {
            return complete.load() ? NIXL_SUCCESS : NIXL_IN_PROG;
        });
        if (native_capture) {
            EXPECT_CALL(mock, checkXferEvents(&request_md, _))
                .WillRepeatedly([&](auto *, auto &events) {
                    if (!complete.load()) {
                        return NIXL_IN_PROG;
                    }
                    events.push_back({0, NIXL_SUCCESS});
                    return NIXL_SUCCESS;
                });
        }
        EXPECT_CALL(mock, releaseReqH(&request_md)).Times(2);

        auto core_cfg = agentConfig();
        core_cfg.captureTelemetry = native_capture;
        nixlAgent agent(initiator_name, core_cfg);
        nixlBackendH *ucx = nullptr, *backend = nullptr;
        ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
        nixl_b_params_t params;
        mock.SetToParams(params);
        ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, backend), NIXL_SUCCESS);
        nixlOperationsAgent operations({.agent = &agent,
                                        .useProgThread = true,
                                        .backends = {},
                                        .captureTelemetry = !native_capture});
        nixl_opt_args_t mock_only;
        mock_only.backends = {backend};
        ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, describe(local_), DRAM_SEG, &mock_only));
        nixl_operations_opt_args_t opts;
        opts.customParam = "local transport parameters";
        opts.trackFlags = native_capture ? NIXL_XFER_TRACK_SUCCESSES : 0;
        nixl_xfer_dlist_t descs(DRAM_SEG);
        descs.addDesc(describe(local_));

        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(operations.createXferReq(NIXL_READ, descs, descs, initiator_name, request, &opts),
                  NIXL_SUCCESS);
        const auto check_telemetry = [&](nixl_status_t request_status) {
            nixl_xfer_telem_t telemetry{};
            constexpr size_t untouched = 79;
            telemetry.totalBytes = untouched;
            EXPECT_EQ(operations.getXferTelemetry(request, telemetry),
                      native_capture ? request_status : NIXL_ERR_NO_TELEMETRY);
            EXPECT_EQ(telemetry.totalBytes,
                      native_capture && request_status == NIXL_SUCCESS ? local_.size() : untouched);
        };

        check_telemetry(NIXL_ERR_NOT_POSTED);
        ASSERT_EQ(operations.postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_EQ(operations.releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_EQ(operations.getXferStatus(request), NIXL_IN_PROG);
        check_telemetry(NIXL_IN_PROG);
        complete.store(true);
        nixl_notifs_t unused;
        ASSERT_EQ(await(operations, request, NIXL_IN_PROG, unused), NIXL_SUCCESS);
        check_telemetry(NIXL_SUCCESS);
        if (native_capture) {
            nixl_xfer_entry_events_t events;
            ASSERT_EQ(operations.getXferStatus(request, events), NIXL_SUCCESS);
            EXPECT_EQ(operations.getXferStatus(request, events), NIXL_SUCCESS);
            ASSERT_EQ(events.size(), 1u);
            EXPECT_EQ(events.front().index, 0u);
            EXPECT_EQ(events.front().status, NIXL_SUCCESS);
            EXPECT_FALSE(events.front().bytes);
        }
        EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_NOT_ALLOWED);
        ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

        ASSERT_EQ(operations.createXferReq(NIXL_READ, descs, descs, initiator_name, request, &opts),
                  NIXL_SUCCESS);
        ASSERT_EQ(operations.postXferReq(request), NIXL_SUCCESS);
        EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_NOT_ALLOWED);
        EXPECT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
    }
}

TEST_F(operationsAgentTest, PlainEventsWaitForTheWholeRequest) {
    NiceMock<mocks::GMockBackendEngine> mock;
    nixlBackendMD registration_md(true);
    nixlBackendReqH request_md;
    nixl_status_t status = NIXL_ERR_NOT_POSTED;
    bool single_pair = false;
    size_t event_queries = 0;
    ON_CALL(mock, capabilities()).WillByDefault(Return(nixl_backend_capability_t::XFER_EVENTS));
    ON_CALL(mock, supportsRemote()).WillByDefault(Return(false));
    ON_CALL(mock, registerMem(_, _, _)).WillByDefault([&](const auto &, auto, auto *&out) {
        out = &registration_md;
        return NIXL_SUCCESS;
    });
    ON_CALL(mock, loadLocalMD(_, _)).WillByDefault([](auto *in, auto *&out) {
        out = in;
        return NIXL_SUCCESS;
    });
    ON_CALL(mock, prepXfer(_, _, _, _, _, _))
        .WillByDefault(
            [&](auto &, const auto &local, const auto &remote, auto &, auto *&out, auto *) {
                EXPECT_EQ(local.descCount(), single_pair ? 1 : 2);
                EXPECT_EQ(remote.descCount(), local.descCount());
                out = &request_md;
                return NIXL_SUCCESS;
            });
    EXPECT_CALL(mock, postXfer(_, _, _, _, _, _)).Times(5).WillRepeatedly(Return(NIXL_IN_PROG));
    ON_CALL(mock, checkXfer(&request_md)).WillByDefault([&](auto *) { return status; });
    ON_CALL(mock, checkXferEvents(&request_md, _)).WillByDefault([&](auto *, auto &events) {
        ++event_queries;
        events.push_back({0, NIXL_SUCCESS});
        if (status == NIXL_SUCCESS) {
            events.push_back({1, NIXL_SUCCESS});
            return NIXL_SUCCESS;
        }
        return NIXL_IN_PROG;
    });
    EXPECT_CALL(mock, releaseReqH(&request_md)).Times(5);

    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *backend = nullptr;
    ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
    nixl_b_params_t params;
    mock.SetToParams(params);
    ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, backend), NIXL_SUCCESS);
    nixlOperationsAgent operations({.agent = &agent, .backends = {}});
    nixl_opt_args_t mock_only;
    mock_only.backends = {backend};
    const auto region = describe(local_);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, region, DRAM_SEG, &mock_only));
    nixl_xfer_dlist_t descs(DRAM_SEG);
    descs.addDesc({region.addr + region.len / 2, region.len / 2, 0});
    descs.addDesc({region.addr, region.len / 2, 0});
    nixlOperationsDlistH *local = nullptr, *remote = nullptr;
    ASSERT_EQ(operations.prepXferDlist(descs, local), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(initiator_name, descs, remote), NIXL_SUCCESS);
    // Submit adjacent buffers in address order with list indices distinct from request positions.
    const std::array indices{1, 0};

    constexpr nixl_xfer_track_flags_t successes = NIXL_XFER_TRACK_SUCCESSES;
    constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
    nixl_operations_opt_args_t opts;
    for (const bool prepared : {false, true}) {
        SCOPED_TRACE(prepared);
        const auto create = [&](nixlOperationsXferReqH *&request) {
            return prepared ?
                operations.makeXferReq(NIXL_READ, local, indices, remote, indices, request, &opts) :
                operations.createXferReq(NIXL_WRITE, descs, descs, initiator_name, request, &opts);
        };
        nixlOperationsXferReqH *request = nullptr;
        for (const auto flags : {errors, errors | successes}) {
            opts.trackFlags = flags;
            EXPECT_EQ(create(request), NIXL_ERR_NOT_SUPPORTED);
            ASSERT_EQ(request, nullptr);
        }

        opts.trackFlags = successes;
        for (const auto terminal : {NIXL_SUCCESS, NIXL_ERR_REMOTE_DISCONNECT}) {
            SCOPED_TRACE(terminal);
            status = NIXL_IN_PROG;
            const auto previous_queries = event_queries;
            ASSERT_EQ(create(request), NIXL_SUCCESS);
            nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
            ASSERT_EQ(operations.postXferReq(request), NIXL_IN_PROG);
            EXPECT_EQ(operations.getXferStatus(request, events), NIXL_IN_PROG);
            EXPECT_EQ(operations.getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(operations.releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            EXPECT_EQ(events.size(), 1u);
            EXPECT_EQ(event_queries, previous_queries);

            status = terminal;
            EXPECT_EQ(operations.getXferStatus(request, events), terminal);
            EXPECT_EQ(operations.getXferStatus(request, events), terminal);
            ASSERT_EQ(events.size(), terminal == NIXL_SUCCESS ? 3u : 1u);
            EXPECT_EQ(events.front().index, 99u);
            EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
            if (terminal == NIXL_SUCCESS) {
                for (size_t i = 0; i < 2; ++i) {
                    EXPECT_EQ(events[i + 1].index, i);
                    EXPECT_EQ(events[i + 1].status, NIXL_SUCCESS);
                    EXPECT_FALSE(events[i + 1].bytes);
                }
            }
            ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
        }
    }
    EXPECT_EQ(event_queries, 2u);

    single_pair = true;
    opts.trackFlags = errors | successes;
    const std::array selected{1};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(operations.makeXferReq(NIXL_READ, local, selected, remote, selected, request, &opts),
              NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(local), NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(remote), NIXL_SUCCESS);
    ASSERT_EQ(operations.postXferReq(request), NIXL_IN_PROG);
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    EXPECT_EQ(operations.getXferStatus(request), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(operations.getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(operations.getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    ASSERT_EQ(events.size(), 2u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(events.back().index, 0u);
    EXPECT_EQ(events.back().status, NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(event_queries, 2u);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, PlainPollingPreservesPostRejection) {
    NiceMock<mocks::GMockBackendEngine> mock;
    nixlBackendMD registration_md(true);
    nixlBackendReqH request_md;
    ON_CALL(mock, supportsRemote()).WillByDefault(Return(false));
    ON_CALL(mock, capabilities()).WillByDefault(Return(nixl_backend_capability_t::NONE));
    ON_CALL(mock, registerMem(_, _, _)).WillByDefault([&](const auto &, auto, auto *&out) {
        out = &registration_md;
        return NIXL_SUCCESS;
    });
    ON_CALL(mock, loadLocalMD(_, _)).WillByDefault([](auto *in, auto *&out) {
        out = in;
        return NIXL_SUCCESS;
    });
    EXPECT_CALL(mock, prepXfer(_, _, _, _, _, _))
        .WillOnce([&](auto &, auto &, auto &, auto &, auto *&out, auto *) {
            out = &request_md;
            return NIXL_SUCCESS;
        });
    EXPECT_CALL(mock, postXfer(_, _, _, _, _, _)).Times(0);
    EXPECT_CALL(mock, checkXferEvents(_, _)).Times(0);
    EXPECT_CALL(mock, releaseReqH(&request_md)).Times(1);

    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *backend = nullptr;
    nixl_b_params_t params;
    mock.SetToParams(params);
    ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, backend), NIXL_SUCCESS);
    nixlOperationsAgent operations({.agent = &agent, .backends = {}});
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, describe(local_)));
    nixl_xfer_dlist_t descs(DRAM_SEG);
    descs.addDesc(describe(local_));

    nixl_operations_opt_args_t args;
    args.trackFlags = NIXL_XFER_TRACK_ERRORS;
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(operations.createXferReq(NIXL_WRITE, descs, descs, initiator_name, request, &args),
              NIXL_SUCCESS);
    const gtest::LogIgnoreGuard unsupported_notif("does not support notifications");
    EXPECT_EQ(operations.postXferReq(request, nixl_blob_t{"post notification"}), NIXL_ERR_BACKEND);
    EXPECT_EQ(operations.getXferStatus(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_NOT_ALLOWED);
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    EXPECT_EQ(operations.getXferStatus(request, events), NIXL_ERR_BACKEND);
    EXPECT_EQ(operations.getXferStatus(request, events), NIXL_ERR_BACKEND);
    ASSERT_EQ(events.size(), 2u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(events.back().index, 0u);
    EXPECT_EQ(events.back().status, NIXL_ERR_BACKEND);
    EXPECT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, RejectsStorageHeaderRegistrationFailure) {
    const gtest::LogIgnoreGuard failed_registration("registration failed for the specified");
    NiceMock<mocks::GMockBackendEngine> mock;
    mocks::codecControl control;
    control.registerVramOnly = true;
    EXPECT_CALL(mock, registerMem(_, DRAM_SEG, _))
        .WillOnce([](const nixlBlobDesc &desc, auto, auto *&) {
            EXPECT_EQ(desc.len, 4 * 1024 * 1024);
            return NIXL_ERR_NOT_ALLOWED;
        });

    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *backend = nullptr, *codec = nullptr;
    ASSERT_NO_FATAL_FAILURE(createMemoryBackend(agent, mock, backend));
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec));
    EXPECT_THROW(nixlOperationsAgent({.agent = &agent, .backends = {{"MOCK_CODEC", codec}}}),
                 std::runtime_error);
    EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&mock));
    EXPECT_EQ(control.registrationCalls, 1u);
    EXPECT_EQ(control.deregistrationCalls, 1u);

    EXPECT_EQ(agent.registerNotifCallback("_NIXLS_", std::make_shared<ignoreOperationsNotifs>()),
              NIXL_SUCCESS);
    EXPECT_EQ(agent.deregisterNotifCallback("_NIXLS_"), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, RequiresBothScalarCodecRequirementsAtAttachment) {
    for (const auto *missing : {"alignment_bytes", "granularity_bytes"}) {
        SCOPED_TRACE(missing);
        mocks::codecControl control;
        nixlAgent agent(initiator_name, agentConfig());
        nixlBackendH *ucx = nullptr, *codec = nullptr;
        ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
        nixl_b_params_t params{{"alignment_bytes", "64"},
                               {"granularity_bytes", "16"},
                               {"alignment_bytes.UCHAR", "8"},
                               {"granularity_bytes.UCHAR", "4"}};
        params.erase(missing);
        ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec, std::move(params)));
        nixl_blob_t before, after;
        ASSERT_EQ(agent.getLocalMD(before), NIXL_SUCCESS);
        EXPECT_THAT(
            [&] {
                nixlOperationsAgent operations(
                    {.agent = &agent, .backends = {{"MOCK_CODEC", codec}}});
            },
            ThrowsMessage<std::runtime_error>(HasSubstr("Invalid operations codec requirements")));
        EXPECT_EQ(control.registrationCalls, 0u);
        ASSERT_EQ(agent.getLocalMD(after), NIXL_SUCCESS);
        EXPECT_EQ(after, before);
        EXPECT_EQ(
            agent.registerNotifCallback("_NIXLS_", std::make_shared<ignoreOperationsNotifs>()),
            NIXL_SUCCESS);
        EXPECT_EQ(agent.deregisterNotifCallback("_NIXLS_"), NIXL_SUCCESS);
    }
}

TEST_F(operationsAgentTest, CodecPoolRejectionRollsBackSuccessfulUcxRegistrations) {
    mocks::codecControl control;
    control.registerVramOnly = true;
    NiceMock<mocks::GMockBackendEngine> transport;
    ON_CALL(transport, supportsRemote()).WillByDefault(Return(false));
    ON_CALL(transport, supportsLocal()).WillByDefault(Return(false));
    ON_CALL(transport, capabilities()).WillByDefault(Return(nixl_backend_capability_t::NONE));
    ON_CALL(transport, getSupportedMems()).WillByDefault(Return(nixl_mem_list_t{VRAM_SEG}));

    nixlBackendMD metadata(true);
    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *codec = nullptr, *observer = nullptr;
    ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec));
    nixl_b_params_t params;
    transport.SetToParams(params);
    ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, observer), NIXL_SUCCESS);

    const nixlOperationsAgentConfig cfg{.agent = &agent, .backends = {{"MOCK_CODEC", codec}}};
    for (const bool reject : {true, false}) {
        SCOPED_TRACE(reject);
        control.rejectRegistration = reject;
        std::optional<nixlBasicDesc> pool_desc;
        EXPECT_CALL(transport, registerMem(_, VRAM_SEG, _))
            .WillOnce([&](const nixlBlobDesc &desc, auto, auto *&out) {
                pool_desc = desc;
                out = &metadata;
                return NIXL_SUCCESS;
            });
        EXPECT_CALL(transport, deregisterMem(&metadata)).Times(1);
        if (reject) {
            const gtest::LogIgnoreGuard no_codec_registration(
                "failed to prepare the descriptors for any");
            const gtest::LogIgnoreGuard rejected_cleanup(partial_deregistration);
            EXPECT_THAT([&] { nixlOperationsAgent operations(cfg); },
                        ThrowsMessage<std::runtime_error>(
                            HasSubstr("Prepare operations payload pool for codec MOCK_CODEC")));
        } else {
            EXPECT_NO_THROW(nixlOperationsAgent{cfg});
        }
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&transport));
        ASSERT_TRUE(pool_desc);
        nixl_xfer_dlist_t pool(VRAM_SEG);
        pool.addDesc(*pool_desc);
        const gtest::LogIgnoreGuard deregistered("failed to prepare the descriptors for any");
        expectRegistration(agent, pool, ucx, NIXL_ERR_NOT_FOUND);
    }
    EXPECT_EQ(control.registrationCalls, 2u);
}

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
TEST_F(operationsAgentTest, DirectAndPreparedLoopbackSkipTransformingCodec) {
    // Exercise contiguous GPU copies on UCX's self route.
    env_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    constexpr size_t bytes = 1024 * 1024;
    using device_buffer_t = std::unique_ptr<void, decltype(&cudaFree)>;
    device_buffer_t source(nullptr, cudaFree), destination(nullptr, cudaFree);
    void *ptr = nullptr;
    ASSERT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    source.reset(ptr);
    ASSERT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    destination.reset(ptr);
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    const auto dev_id = static_cast<uint64_t>(device);
    const nixlBlobDesc src{reinterpret_cast<uintptr_t>(source.get()), bytes, dev_id};
    const nixlBlobDesc dst{reinterpret_cast<uintptr_t>(destination.get()), bytes, dev_id};

    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *nvcomp = nullptr;
    ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
    nixl_mem_list_t mems;
    nixl_b_params_t params;
    ASSERT_EQ(agent.getPluginParams("NVCOMP", mems, params), NIXL_SUCCESS);
    ASSERT_EQ(agent.createBackend("NVCOMP", params, nvcomp), NIXL_SUCCESS);
    ASSERT_EQ(agent.getBackendParams(nvcomp, mems, params), NIXL_SUCCESS);

    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, src, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, dst, VRAM_SEG));
    ASSERT_EQ(cudaMemset(source.get(), 0x31, bytes), cudaSuccess);
    // Prove the ambiguity exists: both descriptors can prepare directly on NVCOMP.
    nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
    local.addDesc(src);
    remote.addDesc(dst);
    nixl_opt_args_t codec_only;
    codec_only.backends = {nvcomp};
    nixlDlistH *native = nullptr;
    ASSERT_EQ(agent.prepXferDlist(local, native, &codec_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.releasedDlistH(native), NIXL_SUCCESS);
    ASSERT_EQ(agent.prepXferDlist(initiator_name, remote, native, &codec_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.releasedDlistH(native), NIXL_SUCCESS);

    const std::array indices{0};
    for (const bool configure_codec : {false, true}) {
        SCOPED_TRACE(configure_codec);
        nixlOperationsAgentConfig cfg{.agent = &agent, .backends = {}};
        if (configure_codec) {
            cfg.backends.emplace("NVCOMP", nvcomp);
        }
        nixlOperationsAgent operations(cfg);
        ASSERT_EQ(agent.genNotif(initiator_name, "_NIXLS_unknown"), NIXL_SUCCESS);
        ASSERT_EQ(agent.genNotif(initiator_name, "application"), NIXL_SUCCESS);
        nixl_notifs_t received_notifs;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        do {
            ASSERT_EQ(operations.getNotifs(received_notifs), NIXL_SUCCESS);
            std::this_thread::yield();
        } while (received_notifs.empty() && std::chrono::steady_clock::now() < deadline);
        EXPECT_EQ(received_notifs[initiator_name], (std::vector<nixl_blob_t>{"application"}));

        for (const bool prepared : {false, true}) {
            SCOPED_TRACE(prepared);
            ASSERT_EQ(cudaMemset(destination.get(), 0x6a, bytes), cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            nixlOperationsXferReqH *request = nullptr;
            if (prepared) {
                nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
                ASSERT_EQ(operations.prepXferDlist(local, local_list), NIXL_SUCCESS);
                ASSERT_EQ(operations.prepXferDlist(initiator_name, remote, remote_list),
                          NIXL_SUCCESS);
                ASSERT_EQ(operations.makeXferReq(
                              NIXL_WRITE, local_list, indices, remote_list, indices, request),
                          NIXL_SUCCESS);
                ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
                ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
            } else {
                ASSERT_EQ(
                    operations.createXferReq(NIXL_WRITE, local, remote, initiator_name, request),
                    NIXL_SUCCESS);
            }
            nixl_notifs_t unused;
            ASSERT_EQ(await(operations, request, operations.postXferReq(request), unused),
                      NIXL_SUCCESS);
            ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
            std::vector<uint8_t> received(bytes);
            ASSERT_EQ(cudaMemcpy(received.data(), destination.get(), bytes, cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_TRUE(std::ranges::all_of(received, [](uint8_t byte) { return byte == 0x31; }));
        }
    }

    // Leave this destination registered only on the codec. Neither entry point can copy it.
    nixl_reg_dlist_t registration(VRAM_SEG);
    registration.addDesc(dst);
    nixl_opt_args_t ucx_only;
    ucx_only.backends = {ucx};
    ASSERT_EQ(agent.deregisterMem(registration, &ucx_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.prepXferDlist(initiator_name, remote, native, &codec_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.releasedDlistH(native), NIXL_SUCCESS);

    nixlOperationsAgent operations({.agent = &agent, .backends = {{"NVCOMP", nvcomp}}});
    const gtest::LogIgnoreGuard no_coverage("no backend has the required registrations");
    const gtest::LogIgnoreGuard no_transport("could not find a common backend");
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(operations.createXferReq(NIXL_WRITE, local, remote, initiator_name, request),
              NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(request, nullptr);
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(operations.prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(initiator_name, remote, remote_list), NIXL_SUCCESS);
    EXPECT_EQ(
        operations.makeXferReq(NIXL_WRITE, local_list, indices, remote_list, indices, request),
        NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(request, nullptr);
    ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, TransportPoolRejectionIsReportedByTransferPreparation) {
    // Restrict this UCX context to host memory using its per-engine configuration.
    env_.unsetVar("UCX_TLS");
    env_.unsetVar("NIXL_UCX_TLS");
    const gtest::LogIgnoreGuard no_cuda_support(
        "NVIDIA GPU\\(s\\) were detected, but UCX CUDA support was not found");
    const gtest::LogIgnoreGuard failed_mem_map(
        "VRAM memory is detected as host by UCX|failed to ucp_mem_map");

    mocks::codecControl control;
    control.registerVramOnly = true;
    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *nvcomp = nullptr, *mock = nullptr;
    ASSERT_EQ(agent.createBackend(
                  "UCX", {{"engine_config", "TLS=tcp"}, {"ucx_vram_memtype_hint", "none"}}, ucx),
              NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, describe(local_)));
    ASSERT_EQ(agent.createBackend("NVCOMP", {}, nvcomp), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, mock));
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);

    nixl_xfer_dlist_t pool(VRAM_SEG), destination(DRAM_SEG);
    {
        const gtest::LogIgnoreGuard rejected_cleanup(partial_deregistration);
        nixlOperationsAgent operations(
            {.agent = &agent, .backends = {{"NVCOMP", nvcomp}, {"MOCK_CODEC", mock}}});
        ASSERT_NE(control.payload, 0u);
        ASSERT_EQ(control.registrationCalls, 1u);
        EXPECT_EQ(control.deregistrationCalls, 0u);
        pool.addDesc({control.payload, local_.size(), static_cast<uint64_t>(device)});
        destination.addDesc(describe(local_));
        expectRegistration(agent, pool, nvcomp, NIXL_SUCCESS);

        {
            const gtest::LogIgnoreGuard missing_registration(
                "failed to prepare the descriptors for any");
            expectRegistration(agent, pool, ucx, NIXL_ERR_NOT_FOUND);
        }
        const gtest::LogIgnoreGuard missing_coverage(
            "no backend (found to be able to do the transfer|has the required registrations)");
        nixlOperationsXferReqH *request = nullptr;
        EXPECT_EQ(operations.createXferReq(NIXL_WRITE, pool, destination, initiator_name, request),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(request, nullptr);
        if (request) {
            EXPECT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
        }
    }
    EXPECT_EQ(control.deregistrationCalls, 1u);
    const gtest::LogIgnoreGuard deregistered("failed to prepare the descriptors for any");
    expectRegistration(agent, pool, nvcomp, NIXL_ERR_NOT_FOUND);
}

#endif

} // namespace
