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

#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common.h"
#include "mocks/gmock_engine.h"
#include "nixl.h"
#include "nixl_monitor.h"

namespace gtest {
namespace agent {
    namespace {

        constexpr const char *kLocalAgent = "ZeroLenLocal";
        constexpr const char *kRemoteAgent = "ZeroLenRemote";

        class ZeroLenAgentHelper {
        public:
            explicit ZeroLenAgentHelper(const std::string &name) {
                nixlAgentConfig cfg;
                cfg.useProgThread = true;
                agent_ = std::make_unique<nixlAgent>(name, cfg);
            }

            ~ZeroLenAgentHelper() {
                // Destroy agent before gmockEngine_ so backend cleanup callbacks stay valid.
                agent_.reset();
            }

            nixlAgent *
            agent() const {
                return agent_.get();
            }

            mocks::GMockBackendEngine &
            mock() {
                return gmockEngine_;
            }

            nixl_status_t
            createMockBackend(nixlBackendH *&backend) {
                nixl_b_params_t params;
                gmockEngine_.SetToParams(params);
                return agent_->createBackend(GetMockBackendName(), params, backend);
            }

        private:
            testing::NiceMock<mocks::GMockBackendEngine> gmockEngine_;
            std::unique_ptr<nixlAgent> agent_;
        };

        class agentZeroLengthXfer : public ::testing::Test {
        protected:
            void
            SetUp() override {
                traceEnv_.addVar("NIXL_TRACE_BACKENDS", "");
                traceEnv_.addVar("NIXL_TRACE_SAMPLE_RATIO", "0");
            }

        private:
            ScopedEnv traceEnv_;
        };

    } // namespace

    TEST_F(agentZeroLengthXfer, DropsZeroLengthMemoryDescriptorsAndCompressesNonZeroRuns) {
        ZeroLenAgentHelper helper(kLocalAgent);
        nixlAgent *agent = helper.agent();
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(helper.createMockBackend(backend), NIXL_SUCCESS);
        auto &mock = helper.mock();

        std::vector<char> memory(512);
        const auto base = reinterpret_cast<uintptr_t>(memory.data());
        nixl_reg_dlist_t reg_dlist(DRAM_SEG);
        reg_dlist.addDesc(nixlBlobDesc(0, 0, 0));
        reg_dlist.addDesc(nixlBlobDesc(base, memory.size(), 0));

        // Backend must only see the non-zero descriptor during registerMem / deregisterMem.
        EXPECT_CALL(
            mock,
            registerMem(testing::Field(&nixlBlobDesc::len, memory.size()), DRAM_SEG, testing::_))
            .Times(1);
        EXPECT_CALL(mock, registerMem(testing::Field(&nixlBlobDesc::len, 0u), DRAM_SEG, testing::_))
            .Times(0);
        EXPECT_CALL(mock, deregisterMem).Times(1);
        ASSERT_EQ(agent->registerMem(reg_dlist), NIXL_SUCCESS);

        nixl_blob_t partial_md;
        EXPECT_EQ(agent->getLocalPartialMD(reg_dlist, partial_md), NIXL_SUCCESS);

        // Mixed dlist: zero-length descriptor followed by 3 contiguous 64-byte blocks.
        nixl_xfer_dlist_t mixed_local(DRAM_SEG), mixed_remote(DRAM_SEG);
        mixed_local.addDesc(nixlBasicDesc(0, 0, 0));
        mixed_local.addDesc(nixlBasicDesc(base, 64, 0));
        mixed_local.addDesc(nixlBasicDesc(base + 64, 64, 0));
        mixed_local.addDesc(nixlBasicDesc(base + 128, 64, 0));
        mixed_remote.addDesc(nixlBasicDesc(0, 0, 0));
        mixed_remote.addDesc(nixlBasicDesc(base + 256, 64, 0));
        mixed_remote.addDesc(nixlBasicDesc(base + 320, 64, 0));
        mixed_remote.addDesc(nixlBasicDesc(base + 384, 64, 0));

        nixl_meta_dlist_t seen_src(DRAM_SEG), seen_dst(DRAM_SEG);
        EXPECT_CALL(mock, prepXfer)
            .Times(2)
            .WillRepeatedly(testing::DoAll(testing::SaveArg<1>(&seen_src),
                                           testing::SaveArg<2>(&seen_dst),
                                           testing::Return(NIXL_SUCCESS)));

        // 1) createXferReq drops the zero-length pair and forwards the 3 non-zero pairs.
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent->createXferReq(NIXL_WRITE, mixed_local, mixed_remote, kLocalAgent, req),
                  NIXL_SUCCESS);
        ASSERT_EQ(seen_src.descCount(), 3);
        EXPECT_EQ(seen_src[0].addr, base);
        EXPECT_EQ(seen_src[0].len, 64u);
        EXPECT_EQ(seen_dst[2].addr, base + 384);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);

        // 2) prepXferDlist + makeXferReq drops index 0 and retains stride compression so the
        //    3 contiguous non-zero blocks merge into one 192-byte descriptor.
        nixlDlistH *local_dlist = nullptr;
        nixlDlistH *remote_dlist = nullptr;
        ASSERT_EQ(agent->prepXferDlist(mixed_local, local_dlist), NIXL_SUCCESS);
        ASSERT_EQ(agent->prepXferDlist(kLocalAgent, mixed_remote, remote_dlist), NIXL_SUCCESS);

        const std::vector<int> all_indices{0, 1, 2, 3};
        ASSERT_EQ(agent->makeXferReq(
                      NIXL_READ, *local_dlist, all_indices, *remote_dlist, all_indices, req),
                  NIXL_SUCCESS);
        ASSERT_EQ(seen_src.descCount(), 1);
        ASSERT_EQ(seen_dst.descCount(), 1);
        EXPECT_EQ(seen_src[0].addr, base);
        EXPECT_EQ(seen_src[0].len, 192u);
        EXPECT_EQ(seen_dst[0].addr, base + 256);
        EXPECT_EQ(seen_dst[0].len, 192u);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);

        // 3) Length mismatch involving zero-length descriptors must still fail.
        const std::vector<int> idx_zero{0}, idx_nonzero{1};
        EXPECT_EQ(
            agent->makeXferReq(NIXL_WRITE, *local_dlist, idx_zero, *remote_dlist, idx_nonzero, req),
            NIXL_ERR_INVALID_PARAM);
        nixl_xfer_dlist_t zero_one(DRAM_SEG), nonzero_one(DRAM_SEG);
        zero_one.addDesc(nixlBasicDesc(0, 0, 0));
        nonzero_one.addDesc(nixlBasicDesc(base, 64, 0));
        EXPECT_EQ(agent->createXferReq(NIXL_WRITE, zero_one, nonzero_one, kLocalAgent, req),
                  NIXL_ERR_INVALID_PARAM);

        EXPECT_EQ(agent->releasedDlistH(local_dlist), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(remote_dlist), NIXL_SUCCESS);
        EXPECT_EQ(agent->deregisterMem(reg_dlist), NIXL_SUCCESS);
    }

    TEST_F(agentZeroLengthXfer, AllZeroOnlyMemoryLifecycleSingleAndDualAgent) {
        ZeroLenAgentHelper local_helper(kLocalAgent);
        ZeroLenAgentHelper remote_helper(kRemoteAgent);
        for (auto *h : {&local_helper, &remote_helper}) {
            ON_CALL(h->mock(), getSupportedMems())
                .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG, VRAM_SEG}));
            EXPECT_CALL(h->mock(), registerMem).Times(0);
            EXPECT_CALL(h->mock(), deregisterMem).Times(0);
            EXPECT_CALL(h->mock(), prepXfer).Times(0);
            EXPECT_CALL(h->mock(), postXfer).Times(0);
            EXPECT_CALL(h->mock(), checkXfer).Times(0);
            EXPECT_CALL(h->mock(), estimateXferCost).Times(0);
            EXPECT_CALL(h->mock(), releaseReqH).Times(0);
        }

        ON_CALL(local_helper.mock(), capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::NOTIF |
                                           nixl_backend_capability_t::COMPLETION));
        nixlBackendH *local_bknd = nullptr;
        nixlBackendH *remote_bknd = nullptr;
        ASSERT_EQ(local_helper.createMockBackend(local_bknd), NIXL_SUCCESS);
        ASSERT_EQ(remote_helper.createMockBackend(remote_bknd), NIXL_SUCCESS);

        nixlAgent *local_agent = local_helper.agent();
        nixlAgent *remote_agent = remote_helper.agent();
        EXPECT_CALL(local_helper.mock(), genNotif(kLocalAgent, "done")).Times(2);
        EXPECT_CALL(local_helper.mock(), genNotif(kRemoteAgent, "done")).Times(1);

        auto verify = [&](nixl_mem_t mem_type, const std::string &target_name) {
            nixl_reg_dlist_t zero_reg(mem_type);
            zero_reg.addDesc(nixlBlobDesc(0, 0, 0));
            ASSERT_EQ(local_agent->registerMem(zero_reg), NIXL_SUCCESS);

            nixl_blob_t partial_md;
            EXPECT_EQ(local_agent->getLocalPartialMD(zero_reg, partial_md), NIXL_SUCCESS);

            nixl_xfer_dlist_t zero_xfer(mem_type);
            zero_xfer.addDesc(nixlBasicDesc(0, 0, 0));
            if (target_name != kLocalAgent) {
                ASSERT_EQ(remote_agent->registerMem(zero_reg), NIXL_SUCCESS);
                nixl_blob_t remote_md;
                std::string loaded_name;
                ASSERT_EQ(remote_agent->getLocalMD(remote_md), NIXL_SUCCESS);
                ASSERT_EQ(local_agent->loadRemoteMD(remote_md, loaded_name), NIXL_SUCCESS);
                ASSERT_EQ(loaded_name, target_name);
                EXPECT_EQ(local_agent->checkRemoteMD(target_name, zero_xfer), NIXL_SUCCESS);
            }

            nixl_opt_args_t notif_args;
            notif_args.notif = "done";
            nixlXferReqH *req = nullptr;
            ASSERT_EQ(local_agent->createXferReq(
                          NIXL_READ, zero_xfer, zero_xfer, target_name, req, &notif_args),
                      NIXL_SUCCESS);

            std::chrono::microseconds dur(42), err(42);
            nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
            nixlBackendH *queried = nullptr;
            EXPECT_EQ(local_agent->estimateXferCost(req, dur, err, method), NIXL_SUCCESS);
            EXPECT_EQ(dur.count(), 0);
            EXPECT_EQ(err.count(), 0);
            EXPECT_EQ(local_agent->queryXferBackend(req, queried), NIXL_SUCCESS);
            EXPECT_EQ(queried, local_bknd);

            // Post twice on self-loopback to verify reposting works on no-op requests.
            EXPECT_EQ(local_agent->postXferReq(req), NIXL_SUCCESS);
            if (target_name == kLocalAgent) {
                EXPECT_EQ(local_agent->postXferReq(req), NIXL_SUCCESS);
            }
            EXPECT_EQ(local_agent->getXferStatus(req), NIXL_SUCCESS);
            EXPECT_EQ(local_agent->releaseXferReq(req), NIXL_SUCCESS);

            // Verify prepXferDlist + makeXferReq path without notification.
            nixlDlistH *ld = nullptr;
            nixlDlistH *rd = nullptr;
            ASSERT_EQ(local_agent->prepXferDlist(zero_xfer, ld), NIXL_SUCCESS);
            ASSERT_EQ(local_agent->prepXferDlist(target_name, zero_xfer, rd), NIXL_SUCCESS);
            const std::vector<int> idx{0};
            ASSERT_EQ(local_agent->makeXferReq(NIXL_WRITE, *ld, idx, *rd, idx, req), NIXL_SUCCESS);
            // A no-op has no backend callback, so the agent must signal the monitor itself.
            nixlCompletionMonitor monitor(*local_agent);
            nixl_opt_args_t post_args;
            post_args.monitor = &monitor;
            ASSERT_EQ(local_agent->postXferReq(req, &post_args), NIXL_SUCCESS);
            pollfd event{monitor.fd(), POLLIN, 0};
            EXPECT_EQ(poll(&event, 1, 0), 1);
            std::vector<nixlXferCompletion> completions;
            ASSERT_EQ(monitor.waitAny(completions, std::chrono::milliseconds(0)), NIXL_SUCCESS);
            ASSERT_EQ(completions.size(), 1u);
            EXPECT_EQ(completions[0].req, req);
            EXPECT_EQ(completions[0].status, NIXL_SUCCESS);
            EXPECT_EQ(local_agent->getXferStatus(req), NIXL_SUCCESS);
            EXPECT_EQ(local_agent->releaseXferReq(req), NIXL_SUCCESS);
            EXPECT_EQ(local_agent->releasedDlistH(ld), NIXL_SUCCESS);
            EXPECT_EQ(local_agent->releasedDlistH(rd), NIXL_SUCCESS);

            EXPECT_EQ(local_agent->deregisterMem(zero_reg), NIXL_SUCCESS);
            if (target_name != kLocalAgent) {
                EXPECT_EQ(remote_agent->deregisterMem(zero_reg), NIXL_SUCCESS);
            }
        };

        verify(DRAM_SEG, kLocalAgent);
        verify(VRAM_SEG, kRemoteAgent);
    }

    TEST_F(agentZeroLengthXfer, PreservesZeroLengthStorageDescriptors) {
        ZeroLenAgentHelper helper(kLocalAgent);
        nixlAgent *agent = helper.agent();
        auto &mock = helper.mock();
        ON_CALL(mock, getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG, FILE_SEG, BLK_SEG, OBJ_SEG}));

        nixlBackendH *backend = nullptr;
        ASSERT_EQ(helper.createMockBackend(backend), NIXL_SUCCESS);

        // Zero-length DRAM must be skipped by registerMem/deregisterMem, while FILE/BLK/OBJ must
        // not.
        EXPECT_CALL(mock, registerMem(testing::Field(&nixlBlobDesc::len, 0u), DRAM_SEG, testing::_))
            .Times(0);
        for (const nixl_mem_t seg : {FILE_SEG, BLK_SEG, OBJ_SEG}) {
            EXPECT_CALL(mock, registerMem(testing::Field(&nixlBlobDesc::len, 0u), seg, testing::_))
                .Times(1);
        }
        EXPECT_CALL(mock, deregisterMem).Times(4);

        nixl_reg_dlist_t zero_dram_reg(DRAM_SEG);
        zero_dram_reg.addDesc(nixlBlobDesc(0, 0, 0));
        ASSERT_EQ(agent->registerMem(zero_dram_reg), NIXL_SUCCESS);

        for (const nixl_mem_t seg : {BLK_SEG, OBJ_SEG}) {
            nixl_reg_dlist_t reg(seg);
            reg.addDesc(nixlBlobDesc(0, 0, 2, "zero_storage"));
            ASSERT_EQ(agent->registerMem(reg), NIXL_SUCCESS);
            EXPECT_EQ(agent->deregisterMem(reg), NIXL_SUCCESS);
        }

        nixl_reg_dlist_t file_reg(FILE_SEG);
        file_reg.addDesc(nixlBlobDesc(0, 0, 1, "zero_file"));
        ASSERT_EQ(agent->registerMem(file_reg), NIXL_SUCCESS);

        // Uncovered zero-length DRAM against storage must fail with NIXL_ERR_NOT_FOUND rather than
        // passing a null metadataP to the backend.
        nixl_xfer_dlist_t uncov_dram(DRAM_SEG), remote_file(FILE_SEG);
        uncov_dram.addDesc(nixlBasicDesc(0, 0, 0));
        remote_file.addDesc(nixlBasicDesc(0, 0, 1));
        EXPECT_CALL(mock, prepXfer).Times(0);

        nixlXferReqH *req = nullptr;
        EXPECT_EQ(agent->createXferReq(NIXL_WRITE, uncov_dram, remote_file, kLocalAgent, req),
                  NIXL_ERR_NOT_FOUND);

        nixlDlistH *uncov_ld = nullptr;
        nixlDlistH *rd = nullptr;
        ASSERT_EQ(agent->prepXferDlist(uncov_dram, uncov_ld), NIXL_SUCCESS);
        ASSERT_EQ(agent->prepXferDlist(kLocalAgent, remote_file, rd), NIXL_SUCCESS);
        const std::vector<int> idx{0};
        EXPECT_EQ(agent->makeXferReq(NIXL_READ, *uncov_ld, idx, *rd, idx, req), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(agent->releasedDlistH(uncov_ld), NIXL_SUCCESS);

        // Register a covering DRAM buffer: zero-length DRAM->FILE transfers must now be forwarded
        // with the covering registration's metadataP.
        std::vector<char> memory(128);
        const auto base = reinterpret_cast<uintptr_t>(memory.data());
        nixlBackendMD dram_meta(false);
        EXPECT_CALL(
            mock,
            registerMem(testing::Field(&nixlBlobDesc::len, memory.size()), DRAM_SEG, testing::_))
            .Times(1)
            .WillOnce(testing::DoAll(testing::SetArgReferee<2>(&dram_meta),
                                     testing::Return(NIXL_SUCCESS)));
        nixl_reg_dlist_t dram_reg(DRAM_SEG);
        dram_reg.addDesc(nixlBlobDesc(base, memory.size(), 0));
        ASSERT_EQ(agent->registerMem(dram_reg), NIXL_SUCCESS);

        nixl_xfer_dlist_t cov_dram(DRAM_SEG);
        cov_dram.addDesc(nixlBasicDesc(base, 0, 0));
        nixl_meta_dlist_t seen_src(DRAM_SEG), seen_dst(FILE_SEG);
        EXPECT_CALL(mock, prepXfer)
            .Times(2)
            .WillRepeatedly(testing::DoAll(testing::SaveArg<1>(&seen_src),
                                           testing::SaveArg<2>(&seen_dst),
                                           testing::Return(NIXL_SUCCESS)));

        ASSERT_EQ(agent->createXferReq(NIXL_WRITE, cov_dram, remote_file, kLocalAgent, req),
                  NIXL_SUCCESS);
        ASSERT_EQ(seen_src.descCount(), 1);
        ASSERT_EQ(seen_dst.descCount(), 1);
        EXPECT_EQ(seen_src[0].len, 0u);
        EXPECT_EQ(seen_src[0].metadataP, &dram_meta);
        EXPECT_EQ(seen_dst[0].len, 0u);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);

        nixlDlistH *cov_ld = nullptr;
        ASSERT_EQ(agent->prepXferDlist(cov_dram, cov_ld), NIXL_SUCCESS);
        ASSERT_EQ(agent->makeXferReq(NIXL_READ, *cov_ld, idx, *rd, idx, req), NIXL_SUCCESS);
        ASSERT_EQ(seen_src.descCount(), 1);
        ASSERT_EQ(seen_dst.descCount(), 1);
        EXPECT_EQ(seen_src[0].len, 0u);
        EXPECT_EQ(seen_src[0].metadataP, &dram_meta);
        EXPECT_EQ(seen_dst[0].len, 0u);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);

        EXPECT_EQ(agent->releasedDlistH(cov_ld), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(rd), NIXL_SUCCESS);
        EXPECT_EQ(agent->deregisterMem(zero_dram_reg), NIXL_SUCCESS);
        EXPECT_EQ(agent->deregisterMem(dram_reg), NIXL_SUCCESS);
        EXPECT_EQ(agent->deregisterMem(file_reg), NIXL_SUCCESS);
    }

    TEST_F(agentZeroLengthXfer, PreppedAllZeroPrefersNotifCapableBackend) {
        {
            ZeroLenAgentHelper probe(kLocalAgent);
            std::vector<nixl_backend_t> plugins;
            ASSERT_EQ(probe.agent()->getAvailPlugins(plugins), NIXL_SUCCESS);
            if (std::find(plugins.begin(), plugins.end(), "UCX") == plugins.end()) {
                GTEST_SKIP() << "UCX plugin not available";
            }
        }

        // Verify both createXferReq and makeXferReq when the default (no-notification) selection
        // picks the notification-incapable mock backend first, ensuring the fallback branch is
        // genuinely exercised. Direct requests use backend creation order, while prepared
        // requests iterate an unordered map. Exercise both creation orders.
        bool saw_create_fallback = false;
        bool saw_make_fallback = false;
        std::vector<std::unique_ptr<ZeroLenAgentHelper>> kept_helpers;

        for (int attempt = 0; attempt < 8 && (!saw_create_fallback || !saw_make_fallback);
             ++attempt) {
            auto helper = std::make_unique<ZeroLenAgentHelper>(kLocalAgent);
            nixlAgent *agent = helper->agent();

            // Create a local-only mock backend without notification support alongside UCX, and
            // register a non-zero DRAM buffer only on the mock backend so the section intersection
            // is non-empty.
            auto &mock = helper->mock();
            ON_CALL(mock, supportsRemote()).WillByDefault(testing::Return(false));
            ON_CALL(mock, supportsLocal()).WillByDefault(testing::Return(true));
            ON_CALL(mock, capabilities())
                .WillByDefault(testing::Return(nixl_backend_capability_t::NONE));

            nixlBackendH *mock_bknd = nullptr;
            nixlBackendH *ucx_bknd = nullptr;
            nixl_b_params_t ucx_params;
            if ((attempt % 2) == 0) {
                ASSERT_EQ(helper->createMockBackend(mock_bknd), NIXL_SUCCESS);
                ASSERT_EQ(agent->createBackend("UCX", ucx_params, ucx_bknd), NIXL_SUCCESS);
            } else {
                ASSERT_EQ(agent->createBackend("UCX", ucx_params, ucx_bknd), NIXL_SUCCESS);
                ASSERT_EQ(helper->createMockBackend(mock_bknd), NIXL_SUCCESS);
            }

            std::vector<char> dummy(64);
            nixl_reg_dlist_t mock_only_reg(DRAM_SEG);
            mock_only_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(dummy.data()), dummy.size(), 0));
            nixl_opt_args_t mock_only_args;
            mock_only_args.backends.push_back(mock_bknd);
            ASSERT_EQ(agent->registerMem(mock_only_reg, &mock_only_args), NIXL_SUCCESS);

            EXPECT_CALL(mock, registerMem).Times(0);
            EXPECT_CALL(mock, deregisterMem).Times(0);

            nixl_reg_dlist_t zero_reg(DRAM_SEG);
            zero_reg.addDesc(nixlBlobDesc(0, 0, 0));
            ASSERT_EQ(agent->registerMem(zero_reg), NIXL_SUCCESS);

            nixl_xfer_dlist_t zero_xfer(DRAM_SEG);
            zero_xfer.addDesc(nixlBasicDesc(0, 0, 0));

            nixl_opt_args_t notif_args;
            notif_args.notif = "prepped_done";
            nixlXferReqH *req = nullptr;
            nixlBackendH *selected = nullptr;

            // Probe default createXferReq choice without notifications, then verify with notif.
            ASSERT_EQ(agent->createXferReq(NIXL_WRITE, zero_xfer, zero_xfer, kLocalAgent, req),
                      NIXL_SUCCESS);
            EXPECT_EQ(agent->queryXferBackend(req, selected), NIXL_SUCCESS);
            const bool create_mock_first = (selected == mock_bknd);
            EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);

            ASSERT_EQ(agent->createXferReq(
                          NIXL_WRITE, zero_xfer, zero_xfer, kLocalAgent, req, &notif_args),
                      NIXL_SUCCESS);
            selected = nullptr;
            EXPECT_EQ(agent->queryXferBackend(req, selected), NIXL_SUCCESS);
            EXPECT_EQ(selected, ucx_bknd);
            EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
            if (create_mock_first) {
                saw_create_fallback = true;
            }

            // Probe default makeXferReq choice without notifications, then verify fallback + notif.
            nixlDlistH *ld = nullptr;
            nixlDlistH *rd = nullptr;
            ASSERT_EQ(agent->prepXferDlist(zero_xfer, ld), NIXL_SUCCESS);
            ASSERT_EQ(agent->prepXferDlist(kLocalAgent, zero_xfer, rd), NIXL_SUCCESS);

            const std::vector<int> idx{0};
            ASSERT_EQ(agent->makeXferReq(NIXL_WRITE, *ld, idx, *rd, idx, req), NIXL_SUCCESS);
            selected = nullptr;
            EXPECT_EQ(agent->queryXferBackend(req, selected), NIXL_SUCCESS);
            const bool make_mock_first = (selected == mock_bknd);
            EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);

            // Explicit non-notification backend must still fail rather than silently falling back.
            nixl_opt_args_t explicit_mock_notif = notif_args;
            explicit_mock_notif.backends.push_back(mock_bknd);
            EXPECT_EQ(agent->makeXferReq(NIXL_WRITE, *ld, idx, *rd, idx, req, &explicit_mock_notif),
                      NIXL_ERR_BACKEND);

            ASSERT_EQ(agent->makeXferReq(NIXL_WRITE, *ld, idx, *rd, idx, req, &notif_args),
                      NIXL_SUCCESS);
            selected = nullptr;
            EXPECT_EQ(agent->queryXferBackend(req, selected), NIXL_SUCCESS);
            EXPECT_EQ(selected, ucx_bknd);

            if (make_mock_first && !saw_make_fallback) {
                EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);

                nixl_notifs_t notifs;
                for (int i = 0; i < 500 && notifs.empty(); ++i) {
                    ASSERT_EQ(agent->getNotifs(notifs), NIXL_SUCCESS);
                    if (notifs.empty()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                }
                ASSERT_EQ(notifs.count(kLocalAgent), 1u);
                EXPECT_EQ(notifs[kLocalAgent], std::vector<nixl_blob_t>{"prepped_done"});
                saw_make_fallback = true;
            }

            EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
            EXPECT_EQ(agent->releasedDlistH(ld), NIXL_SUCCESS);
            EXPECT_EQ(agent->releasedDlistH(rd), NIXL_SUCCESS);
            EXPECT_EQ(agent->deregisterMem(zero_reg), NIXL_SUCCESS);
            testing::Mock::VerifyAndClearExpectations(&mock);
            EXPECT_EQ(agent->deregisterMem(mock_only_reg, &mock_only_args), NIXL_SUCCESS);

            kept_helpers.push_back(std::move(helper));
        }

        EXPECT_TRUE(saw_create_fallback);
        EXPECT_TRUE(saw_make_fallback);
    }

    TEST_F(agentZeroLengthXfer, RejectsIncompatibleExplicitBackendForAllZero) {
        ZeroLenAgentHelper local_helper(kLocalAgent);
        nixlAgent *local_agent = local_helper.agent();
        auto &local_mock = local_helper.mock();
        ON_CALL(local_mock, getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG}));

        nixlBackendH *local_mock_bknd = nullptr;
        ASSERT_EQ(local_helper.createMockBackend(local_mock_bknd), NIXL_SUCCESS);

        nixl_opt_args_t mock_args;
        mock_args.backends.push_back(local_mock_bknd);

        // Register a DRAM buffer so self-loopback metadata (remoteSections_[kLocalAgent]) exists
        // and the calls below exercise explicit-backend validation rather than missing-agent MD.
        std::vector<char> dummy(64);
        nixl_reg_dlist_t dram_reg(DRAM_SEG);
        dram_reg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(dummy.data()), dummy.size(), 0));
        ASSERT_EQ(local_agent->registerMem(dram_reg, &mock_args), NIXL_SUCCESS);

        // A DRAM-only backend explicitly selected for all-zero VRAM operations must be rejected.
        nixl_reg_dlist_t zero_vram_reg(VRAM_SEG);
        zero_vram_reg.addDesc(nixlBlobDesc(0, 0, 0));
        EXPECT_EQ(local_agent->registerMem(zero_vram_reg, &mock_args), NIXL_ERR_BACKEND);
        EXPECT_EQ(local_agent->deregisterMem(zero_vram_reg, &mock_args), NIXL_ERR_NOT_FOUND);

        nixl_xfer_dlist_t zero_vram(VRAM_SEG);
        zero_vram.addDesc(nixlBasicDesc(0, 0, 0));
        nixlXferReqH *req = nullptr;
        EXPECT_EQ(local_agent->createXferReq(
                      NIXL_WRITE, zero_vram, zero_vram, kLocalAgent, req, &mock_args),
                  NIXL_ERR_NOT_FOUND);
        nixlDlistH *ld = nullptr;
        nixlDlistH *rd = nullptr;
        EXPECT_EQ(local_agent->prepXferDlist(zero_vram, ld, &mock_args), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(local_agent->prepXferDlist(kLocalAgent, zero_vram, rd, &mock_args),
                  NIXL_ERR_NOT_FOUND);

        // If UCX is available locally, explicitly requesting UCX against a remote peer that only
        // advertises the mock backend must also be rejected.
        std::vector<nixl_backend_t> plugins;
        ASSERT_EQ(local_agent->getAvailPlugins(plugins), NIXL_SUCCESS);
        if (std::find(plugins.begin(), plugins.end(), "UCX") != plugins.end()) {
            nixlBackendH *ucx_bknd = nullptr;
            nixl_b_params_t ucx_params;
            ASSERT_EQ(local_agent->createBackend("UCX", ucx_params, ucx_bknd), NIXL_SUCCESS);

            ZeroLenAgentHelper remote_helper(kRemoteAgent);
            ON_CALL(remote_helper.mock(), getSupportedMems())
                .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG}));
            nixlBackendH *remote_mock_bknd = nullptr;
            ASSERT_EQ(remote_helper.createMockBackend(remote_mock_bknd), NIXL_SUCCESS);
            EXPECT_EQ(remote_helper.agent()->registerMem(zero_vram_reg), NIXL_ERR_NOT_FOUND);

            nixl_blob_t remote_md;
            std::string loaded_name;
            ASSERT_EQ(remote_helper.agent()->getLocalMD(remote_md), NIXL_SUCCESS);
            ASSERT_EQ(local_agent->loadRemoteMD(remote_md, loaded_name), NIXL_SUCCESS);
            ASSERT_EQ(loaded_name, kRemoteAgent);

            nixl_xfer_dlist_t zero_dram(DRAM_SEG);
            zero_dram.addDesc(nixlBasicDesc(0, 0, 0));
            nixl_opt_args_t ucx_args;
            ucx_args.backends.push_back(ucx_bknd);

            EXPECT_EQ(local_agent->createXferReq(
                          NIXL_WRITE, zero_dram, zero_dram, kRemoteAgent, req, &ucx_args),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(local_agent->prepXferDlist(kRemoteAgent, zero_dram, rd, &ucx_args),
                      NIXL_ERR_NOT_FOUND);

            // The mock backend advertised by both peers remains valid.
            ASSERT_EQ(local_agent->createXferReq(
                          NIXL_WRITE, zero_dram, zero_dram, kRemoteAgent, req, &mock_args),
                      NIXL_SUCCESS);
            EXPECT_EQ(local_agent->releaseXferReq(req), NIXL_SUCCESS);
        }

        EXPECT_EQ(local_agent->deregisterMem(dram_reg, &mock_args), NIXL_SUCCESS);
    }

    TEST_F(agentZeroLengthXfer, MixedZeroAndOverflowingLengthsNotTreatedAsAllZero) {
        ZeroLenAgentHelper helper(kLocalAgent);
        nixlAgent *agent = helper.agent();
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(helper.createMockBackend(backend), NIXL_SUCCESS);
        EXPECT_CALL(helper.mock(), prepXfer).Times(0);

        std::vector<char> dummy(64);
        nixl_reg_dlist_t dram_reg(DRAM_SEG);
        dram_reg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(dummy.data()), dummy.size(), 0));
        ASSERT_EQ(agent->registerMem(dram_reg), NIXL_SUCCESS);

        nixl_xfer_dlist_t overflow_descs(DRAM_SEG);
        overflow_descs.addDesc(nixlBasicDesc(0, 0, 0));
        overflow_descs.addDesc(nixlBasicDesc(0, std::numeric_limits<size_t>::max(), 0));
        overflow_descs.addDesc(nixlBasicDesc(0, 1, 0));

        nixlXferReqH *req = nullptr;
        EXPECT_EQ(
            agent->createXferReq(NIXL_WRITE, overflow_descs, overflow_descs, kLocalAgent, req),
            NIXL_ERR_INVALID_PARAM);

        nixl_xfer_dlist_t unreg_mixed(DRAM_SEG);
        unreg_mixed.addDesc(nixlBasicDesc(0, 0, 0));
        unreg_mixed.addDesc(nixlBasicDesc(0, 64, 0));
        EXPECT_EQ(agent->createXferReq(NIXL_WRITE, unreg_mixed, unreg_mixed, kLocalAgent, req),
                  NIXL_ERR_NOT_FOUND);

        EXPECT_EQ(agent->deregisterMem(dram_reg), NIXL_SUCCESS);
    }

} // namespace agent
} // namespace gtest
