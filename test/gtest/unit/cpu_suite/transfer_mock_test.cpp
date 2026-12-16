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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <link.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common.h"
#include "mocks/gmock_engine.h"
#include "nixl.h"
#include "plugin_manager.h"
#include "transfer_request.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        constexpr size_t default_buf_len = 256;
        constexpr const char *alt_mock_backend_name = "MOCK_BACKEND_ALT";

        class memBuffer {
        public:
            explicit memBuffer(size_t len = default_buf_len, uint64_t dev_id = 0)
                : buf_(len, 0),
                  desc_(reinterpret_cast<uintptr_t>(buf_.data()), buf_.size(), dev_id) {}

            memBuffer(const memBuffer &) = delete;
            memBuffer &
            operator=(const memBuffer &) = delete;
            memBuffer(memBuffer &&) noexcept = default;
            memBuffer &
            operator=(memBuffer &&) noexcept = default;

            [[nodiscard]] const nixlBlobDesc &
            desc() const noexcept {
                return desc_;
            }

            [[nodiscard]] uintptr_t
            addr() const noexcept {
                return desc_.addr;
            }

            [[nodiscard]] size_t
            size() const noexcept {
                return desc_.len;
            }

        private:
            std::vector<char> buf_;
            nixlBlobDesc desc_;
        };

        // Registers a second plugin alias pointing to the already-loaded MOCK_BACKEND shared
        // object so a single nixlAgent can host two independent GMockBackendEngine instances.
        bool
        ensureAltMockBackendPlugin() {
            static std::once_flag init_flag;
            static bool initialized = false;

            std::call_once(init_flag, []() {
                auto &pm = nixlPluginManager::getInstance();
                if (pm.getBackendPlugin(alt_mock_backend_name) != nullptr) {
                    initialized = true;
                    return;
                }

                if (pm.loadBackendPlugin(GetMockBackendName()) == nullptr) {
                    return;
                }

                std::string mock_so_path;
                dl_iterate_phdr(
                    [](struct dl_phdr_info *info, size_t, void *data) -> int {
                        if (info->dlpi_name == nullptr) {
                            return 0;
                        }
                        const std::string_view name(info->dlpi_name);
                        if (name.ends_with("libplugin_MOCK_BACKEND.so")) {
                            *static_cast<std::string *>(data) = std::string(name);
                            return 1;
                        }
                        return 0;
                    },
                    &mock_so_path);

                if (mock_so_path.empty()) {
                    return;
                }

                const std::filesystem::path tmp_list = std::filesystem::temp_directory_path() /
                    ("nixl_alt_mock_pluginlist_" + std::to_string(getpid()) + ".txt");
                {
                    std::ofstream out(tmp_list, std::ios::trunc);
                    if (!out) {
                        return;
                    }
                    out << alt_mock_backend_name << '=' << mock_so_path << '\n';
                }

                pm.discoverPluginsFromList(tmp_list.string());
                const auto loaded = pm.loadBackendPlugin(alt_mock_backend_name);

                std::error_code ec;
                std::filesystem::remove(tmp_list, ec);
                initialized = (loaded != nullptr);
            });

            return initialized;
        }

        class mockAgentContext {
        public:
            explicit mockAgentContext(const std::string &name,
                                      const nixlAgentConfig &cfg = nixlAgentConfig{})
                : name_(name),
                  agent_(std::make_unique<nixlAgent>(name, cfg)) {}

            ~mockAgentContext() {
                // Release nixlAgent before GMock engines because agent teardown invokes
                // backend cleanup (deregisterMem / unloadMD).
                agent_.reset();
            }

            mockAgentContext(const mockAgentContext &) = delete;
            mockAgentContext &
            operator=(const mockAgentContext &) = delete;

            [[nodiscard]] nixlAgent &
            agent() noexcept {
                return *agent_;
            }

            [[nodiscard]] testing::NiceMock<mocks::GMockBackendEngine> &
            engine() noexcept {
                return primaryEngine_;
            }

            [[nodiscard]] testing::NiceMock<mocks::GMockBackendEngine> &
            secondaryEngine() noexcept {
                return secondaryEngine_;
            }

            [[nodiscard]] const std::string &
            name() const noexcept {
                return name_;
            }

            [[nodiscard]] nixl_status_t
            createPrimaryBackend(nixlBackendH *&backend) {
                nixl_b_params_t params;
                primaryEngine_.SetToParams(params);
                return agent_->createBackend(GetMockBackendName(), params, backend);
            }

            [[nodiscard]] nixl_status_t
            createSecondaryBackend(nixlBackendH *&backend) {
                nixl_b_params_t params;
                secondaryEngine_.SetToParams(params);
                return agent_->createBackend(alt_mock_backend_name, params, backend);
            }

        private:
            std::string name_;
            testing::NiceMock<mocks::GMockBackendEngine> primaryEngine_;
            testing::NiceMock<mocks::GMockBackendEngine> secondaryEngine_;
            std::unique_ptr<nixlAgent> agent_;
        };

        nixl_reg_dlist_t
        makeRegDlist(const memBuffer &buf, nixl_mem_t mem_type = DRAM_SEG) {
            nixl_reg_dlist_t dlist(mem_type);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        nixl_xfer_dlist_t
        makeXferDlist(const memBuffer &buf, nixl_mem_t mem_type = DRAM_SEG) {
            nixl_xfer_dlist_t dlist(mem_type);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        nixl_opt_args_t
        makeBackendOptArgs(std::initializer_list<nixlBackendH *> backends) {
            nixl_opt_args_t args;
            args.backends.assign(backends.begin(), backends.end());
            return args;
        }

        nixl_status_t
        exchangeRemoteMD(nixlAgent &source, nixlAgent &target, std::string &loaded_name) {
            nixl_blob_t md;
            const nixl_status_t get_ret = source.getLocalMD(md);
            if (get_ret != NIXL_SUCCESS) {
                return get_ret;
            }
            return target.loadRemoteMD(md, loaded_name);
        }

        class transferMockTest : public testing::Test {
        protected:
            void
            SetUp() override {
                env_.unsetVar("NIXL_ETCD_ENDPOINTS");
                env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
                env_.unsetVar("NIXL_TELEMETRY_ENABLE");
                env_.addVar("NIXL_TRACE_BACKENDS", "");
            }

            ScopedEnv env_;
        };

        void
        setupSingleBackendPair(mockAgentContext &local_ctx,
                               mockAgentContext &remote_ctx,
                               const memBuffer &local_buf,
                               const memBuffer &remote_buf,
                               nixlBackendH *&local_backend,
                               nixlBackendH *&remote_backend,
                               std::string &remote_name) {
            ASSERT_EQ(local_ctx.createPrimaryBackend(local_backend), NIXL_SUCCESS);
            ASSERT_NE(local_backend, nullptr);
            ASSERT_EQ(remote_ctx.createPrimaryBackend(remote_backend), NIXL_SUCCESS);
            ASSERT_NE(remote_backend, nullptr);

            const auto local_args = makeBackendOptArgs({local_backend});
            const auto remote_args = makeBackendOptArgs({remote_backend});
            ASSERT_EQ(local_ctx.agent().registerMem(makeRegDlist(local_buf), &local_args),
                      NIXL_SUCCESS);
            ASSERT_EQ(remote_ctx.agent().registerMem(makeRegDlist(remote_buf), &remote_args),
                      NIXL_SUCCESS);
            ASSERT_EQ(exchangeRemoteMD(remote_ctx.agent(), local_ctx.agent(), remote_name),
                      NIXL_SUCCESS);
            ASSERT_EQ(remote_name, remote_ctx.name());
        }

    } // namespace

    // -------------------------------------------------------------------------
    // 1. estimateXferCost
    // -------------------------------------------------------------------------

    TEST_F(transferMockTest, EstimateXferCostAnalyticalSuccessAndForwardsArguments) {
        mockAgentContext local_ctx("CostLocalAgent");
        mockAgentContext remote_ctx("CostRemoteAgent");
        memBuffer local_buf(512);
        memBuffer remote_buf(512);
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_buf,
                               remote_buf,
                               local_backend,
                               remote_backend,
                               remote_name);

        nixlBackendReqH backend_req;
        EXPECT_CALL(local_ctx.engine(), prepXfer)
            .WillOnce([&backend_req](const nixl_xfer_op_t &,
                                     const nixl_meta_dlist_t &,
                                     const nixl_meta_dlist_t &,
                                     const std::string &,
                                     nixlBackendReqH *&req,
                                     const nixl_opt_b_args_t *) {
                req = &backend_req;
                return NIXL_SUCCESS;
            });

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            local_ctx.agent().createXferReq(
                NIXL_READ, makeXferDlist(local_buf), makeXferDlist(remote_buf), remote_name, req),
            NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        nixl_opt_args_t cost_opt_args;
        cost_opt_args.customParam = "cost_hint";

        EXPECT_CALL(local_ctx.engine(),
                    estimateXferCost(NIXL_READ,
                                     testing::_,
                                     testing::_,
                                     remote_name,
                                     &backend_req,
                                     testing::_,
                                     testing::_,
                                     testing::_,
                                     &cost_opt_args))
            .WillOnce([&](const nixl_xfer_op_t &,
                          const nixl_meta_dlist_t &local_descs,
                          const nixl_meta_dlist_t &remote_descs,
                          const std::string &,
                          nixlBackendReqH *const &,
                          std::chrono::microseconds &duration,
                          std::chrono::microseconds &err_margin,
                          nixl_cost_t &method,
                          const nixl_opt_args_t *) {
                EXPECT_EQ(local_descs.descCount(), 1);
                EXPECT_EQ(remote_descs.descCount(), 1);
                EXPECT_EQ(local_descs[0].addr, local_buf.addr());
                EXPECT_EQ(local_descs[0].len, local_buf.size());
                EXPECT_EQ(remote_descs[0].addr, remote_buf.addr());
                EXPECT_EQ(remote_descs[0].len, remote_buf.size());
                duration = std::chrono::microseconds(42);
                err_margin = std::chrono::microseconds(5);
                method = nixl_cost_t::ANALYTICAL_BACKEND;
                return NIXL_SUCCESS;
            });

        std::chrono::microseconds duration(0);
        std::chrono::microseconds err_margin(0);
        auto method = nixl_cost_t::ANALYTICAL_BACKEND;
        EXPECT_EQ(
            local_ctx.agent().estimateXferCost(req, duration, err_margin, method, &cost_opt_args),
            NIXL_SUCCESS);
        EXPECT_EQ(duration, std::chrono::microseconds(42));
        EXPECT_EQ(err_margin, std::chrono::microseconds(5));
        EXPECT_EQ(method, nixl_cost_t::ANALYTICAL_BACKEND);

        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, EstimateXferCostDefaultUnsupportedAndErrorPropagation) {
        mockAgentContext local_ctx("CostErrLocal");
        mockAgentContext remote_ctx("CostErrRemote");
        memBuffer local_buf;
        memBuffer remote_buf;
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_buf,
                               remote_buf,
                               local_backend,
                               remote_backend,
                               remote_name);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            local_ctx.agent().createXferReq(
                NIXL_WRITE, makeXferDlist(local_buf), makeXferDlist(remote_buf), remote_name, req),
            NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        std::chrono::microseconds duration(0);
        std::chrono::microseconds err_margin(0);
        auto method = nixl_cost_t::ANALYTICAL_BACKEND;

        // GMockBackendEngine default returns NIXL_ERR_NOT_SUPPORTED.
        EXPECT_EQ(local_ctx.agent().estimateXferCost(req, duration, err_margin, method),
                  NIXL_ERR_NOT_SUPPORTED);

        // Backend errors are propagated verbatim.
        EXPECT_CALL(local_ctx.engine(), estimateXferCost)
            .WillOnce(testing::Return(NIXL_ERR_BACKEND))
            .WillOnce(testing::Return(NIXL_ERR_INVALID_PARAM));
        EXPECT_EQ(local_ctx.agent().estimateXferCost(req, duration, err_margin, method),
                  NIXL_ERR_BACKEND);
        EXPECT_EQ(local_ctx.agent().estimateXferCost(req, duration, err_margin, method),
                  NIXL_ERR_INVALID_PARAM);

        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, EstimateXferCostRejectsStaleAndInvalidHandles) {
        mockAgentContext local_ctx("CostInvalidLocal");
        mockAgentContext remote_ctx("CostInvalidRemote");
        memBuffer local_buf;
        memBuffer remote_buf;
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_buf,
                               remote_buf,
                               local_backend,
                               remote_backend,
                               remote_name);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            local_ctx.agent().createXferReq(
                NIXL_WRITE, makeXferDlist(local_buf), makeXferDlist(remote_buf), remote_name, req),
            NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        // Invalidating remote metadata makes the request handle stale before backend dispatch.
        ASSERT_EQ(local_ctx.agent().invalidateRemoteMD(remote_name), NIXL_SUCCESS);

        std::chrono::microseconds duration(0);
        std::chrono::microseconds err_margin(0);
        auto method = nixl_cost_t::ANALYTICAL_BACKEND;
        EXPECT_CALL(local_ctx.engine(), estimateXferCost).Times(0);
        EXPECT_EQ(local_ctx.agent().estimateXferCost(req, duration, err_margin, method),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        // Uninitialized request handles (null remoteSection or null engine) fail safely.
        const nixlXferReqH missing_section_req(
            "UnregisteredPeer", NIXL_WRITE, DRAM_SEG, DRAM_SEG, 1, nullptr);
        EXPECT_EQ(
            local_ctx.agent().estimateXferCost(&missing_section_req, duration, err_margin, method),
            NIXL_ERR_NOT_FOUND);

        const nixlXferReqH null_engine_req("", NIXL_WRITE, DRAM_SEG, DRAM_SEG, 1, nullptr);
        EXPECT_EQ(
            local_ctx.agent().estimateXferCost(&null_engine_req, duration, err_margin, method),
            NIXL_ERR_UNKNOWN);
    }

    // -------------------------------------------------------------------------
    // 2. Multi-backend routing & opt_args.backends hints
    // -------------------------------------------------------------------------

    TEST_F(transferMockTest, MultiBackendCreateXferReqSelectsHintedBackendAndQueriesHandle) {
        ASSERT_TRUE(ensureAltMockBackendPlugin());

        mockAgentContext local_ctx("RouteLocal");
        mockAgentContext remote_ctx("RouteRemote");

        nixlBackendH *local_primary = nullptr;
        nixlBackendH *local_secondary = nullptr;
        nixlBackendH *remote_primary = nullptr;
        nixlBackendH *remote_secondary = nullptr;
        ASSERT_EQ(local_ctx.createPrimaryBackend(local_primary), NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.createSecondaryBackend(local_secondary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createPrimaryBackend(remote_primary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createSecondaryBackend(remote_secondary), NIXL_SUCCESS);
        ASSERT_NE(local_primary, local_secondary);

        memBuffer local_buf;
        memBuffer remote_buf;
        // Register on both backends on both agents.
        ASSERT_EQ(local_ctx.agent().registerMem(makeRegDlist(local_buf)), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.agent().registerMem(makeRegDlist(remote_buf)), NIXL_SUCCESS);

        std::string remote_name;
        ASSERT_EQ(exchangeRemoteMD(remote_ctx.agent(), local_ctx.agent(), remote_name),
                  NIXL_SUCCESS);

        // Request explicitly hinted to secondary must dispatch exclusively to secondaryEngine.
        nixlBackendReqH sec_req_h;
        EXPECT_CALL(local_ctx.engine(), prepXfer).Times(0);
        EXPECT_CALL(local_ctx.secondaryEngine(), prepXfer)
            .WillOnce([&sec_req_h](const nixl_xfer_op_t &,
                                   const nixl_meta_dlist_t &,
                                   const nixl_meta_dlist_t &,
                                   const std::string &,
                                   nixlBackendReqH *&handle,
                                   const nixl_opt_b_args_t *) {
                handle = &sec_req_h;
                return NIXL_SUCCESS;
            });
        EXPECT_CALL(local_ctx.secondaryEngine(), postXfer).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(local_ctx.secondaryEngine(), releaseReqH(&sec_req_h))
            .WillOnce(testing::Return(NIXL_SUCCESS));

        const auto secondary_hint = makeBackendOptArgs({local_secondary});
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf),
                                                  makeXferDlist(remote_buf),
                                                  remote_name,
                                                  req,
                                                  &secondary_hint),
                  NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        nixlBackendH *selected_backend = nullptr;
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected_backend), NIXL_SUCCESS);
        EXPECT_EQ(selected_backend, local_secondary);
        EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.secondaryEngine()));

        // Request explicitly hinted to primary must dispatch exclusively to primaryEngine.
        EXPECT_CALL(local_ctx.secondaryEngine(), prepXfer).Times(0);
        EXPECT_CALL(local_ctx.engine(), prepXfer).WillOnce(testing::Return(NIXL_SUCCESS));

        const auto primary_hint = makeBackendOptArgs({local_primary});
        req = nullptr;
        ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf),
                                                  makeXferDlist(remote_buf),
                                                  remote_name,
                                                  req,
                                                  &primary_hint),
                  NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        selected_backend = nullptr;
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected_backend), NIXL_SUCCESS);
        EXPECT_EQ(selected_backend, local_primary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, MultiBackendMakeXferReqHonorsHintPriorityOrder) {
        ASSERT_TRUE(ensureAltMockBackendPlugin());

        mockAgentContext local_ctx("PriorityLocal");
        mockAgentContext remote_ctx("PriorityRemote");

        nixlBackendH *local_primary = nullptr;
        nixlBackendH *local_secondary = nullptr;
        nixlBackendH *remote_primary = nullptr;
        nixlBackendH *remote_secondary = nullptr;
        ASSERT_EQ(local_ctx.createPrimaryBackend(local_primary), NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.createSecondaryBackend(local_secondary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createPrimaryBackend(remote_primary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createSecondaryBackend(remote_secondary), NIXL_SUCCESS);

        memBuffer local_buf;
        memBuffer remote_buf;
        ASSERT_EQ(local_ctx.agent().registerMem(makeRegDlist(local_buf)), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.agent().registerMem(makeRegDlist(remote_buf)), NIXL_SUCCESS);

        std::string remote_name;
        ASSERT_EQ(exchangeRemoteMD(remote_ctx.agent(), local_ctx.agent(), remote_name),
                  NIXL_SUCCESS);

        nixlDlistH *local_h = nullptr;
        nixlDlistH *remote_h = nullptr;
        ASSERT_EQ(local_ctx.agent().prepXferDlist(makeXferDlist(local_buf), local_h), NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.agent().prepXferDlist(remote_name, makeXferDlist(remote_buf), remote_h),
                  NIXL_SUCCESS);

        const std::vector<int> indices{0};

        // makeXferReq inspects extra_params->backends in order: {secondary, primary} picks
        // secondary.
        const auto secondary_first = makeBackendOptArgs({local_secondary, local_primary});
        EXPECT_CALL(local_ctx.secondaryEngine(), prepXfer).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(local_ctx.engine(), prepXfer).Times(0);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(local_ctx.agent().makeXferReq(
                      NIXL_WRITE, *local_h, indices, *remote_h, indices, req, &secondary_first),
                  NIXL_SUCCESS);
        nixlBackendH *selected = nullptr;
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected), NIXL_SUCCESS);
        EXPECT_EQ(selected, local_secondary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.secondaryEngine()));

        // Reversed order {primary, secondary} picks primary.
        const auto primary_first = makeBackendOptArgs({local_primary, local_secondary});
        EXPECT_CALL(local_ctx.engine(), prepXfer).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(local_ctx.secondaryEngine(), prepXfer).Times(0);

        req = nullptr;
        ASSERT_EQ(local_ctx.agent().makeXferReq(
                      NIXL_WRITE, *local_h, indices, *remote_h, indices, req, &primary_first),
                  NIXL_SUCCESS);
        selected = nullptr;
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected), NIXL_SUCCESS);
        EXPECT_EQ(selected, local_primary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        EXPECT_EQ(local_ctx.agent().releasedDlistH(local_h), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().releasedDlistH(remote_h), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, MultiBackendRejectsUnknownOrIncompatibleHintAndFallsBack) {
        ASSERT_TRUE(ensureAltMockBackendPlugin());

        mockAgentContext local_ctx("FallbackLocal");
        mockAgentContext remote_ctx("FallbackRemote");
        mockAgentContext foreign_ctx("ForeignAgent");

        nixlBackendH *local_primary = nullptr;
        nixlBackendH *local_secondary = nullptr;
        nixlBackendH *remote_primary = nullptr;
        nixlBackendH *remote_secondary = nullptr;
        nixlBackendH *foreign_backend = nullptr;
        ASSERT_EQ(local_ctx.createPrimaryBackend(local_primary), NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.createSecondaryBackend(local_secondary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createPrimaryBackend(remote_primary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createSecondaryBackend(remote_secondary), NIXL_SUCCESS);
        ASSERT_EQ(foreign_ctx.createPrimaryBackend(foreign_backend), NIXL_SUCCESS);

        // Register buf_a exclusively on primary, and buf_b exclusively on secondary.
        memBuffer local_buf_a;
        memBuffer local_buf_b;
        memBuffer remote_buf_a;
        memBuffer remote_buf_b;

        const auto local_p_args = makeBackendOptArgs({local_primary});
        const auto local_s_args = makeBackendOptArgs({local_secondary});
        const auto remote_p_args = makeBackendOptArgs({remote_primary});
        const auto remote_s_args = makeBackendOptArgs({remote_secondary});

        ASSERT_EQ(local_ctx.agent().registerMem(makeRegDlist(local_buf_a), &local_p_args),
                  NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.agent().registerMem(makeRegDlist(local_buf_b), &local_s_args),
                  NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.agent().registerMem(makeRegDlist(remote_buf_a), &remote_p_args),
                  NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.agent().registerMem(makeRegDlist(remote_buf_b), &remote_s_args),
                  NIXL_SUCCESS);

        std::string remote_name;
        ASSERT_EQ(exchangeRemoteMD(remote_ctx.agent(), local_ctx.agent(), remote_name),
                  NIXL_SUCCESS);

        // Unknown backend handle belonging to another agent is rejected cleanly.
        const auto foreign_hint = makeBackendOptArgs({foreign_backend});
        nixlXferReqH *req = nullptr;
        EXPECT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf_b),
                                                  makeXferDlist(remote_buf_b),
                                                  remote_name,
                                                  req,
                                                  &foreign_hint),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(req, nullptr);

        // Incompatible hint (primary does not cover buf_b) is rejected.
        EXPECT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf_b),
                                                  makeXferDlist(remote_buf_b),
                                                  remote_name,
                                                  req,
                                                  &local_p_args),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(req, nullptr);

        // Multi-hint list {primary, secondary} skips incompatible primary and falls back to
        // secondary.
        const auto fallback_hints = makeBackendOptArgs({local_primary, local_secondary});
        ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf_b),
                                                  makeXferDlist(remote_buf_b),
                                                  remote_name,
                                                  req,
                                                  &fallback_hints),
                  NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);
        nixlBackendH *selected = nullptr;
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected), NIXL_SUCCESS);
        EXPECT_EQ(selected, local_secondary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        // Automatic routing without hints selects whichever single backend covers the descriptors.
        req = nullptr;
        ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf_b),
                                                  makeXferDlist(remote_buf_b),
                                                  remote_name,
                                                  req),
                  NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected), NIXL_SUCCESS);
        EXPECT_EQ(selected, local_secondary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        req = nullptr;
        ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf_a),
                                                  makeXferDlist(remote_buf_a),
                                                  remote_name,
                                                  req),
                  NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected), NIXL_SUCCESS);
        EXPECT_EQ(selected, local_primary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        // Same unknown/incompatible rejection and fallback checks via prepXferDlist + makeXferReq.
        nixlDlistH *local_b_h = nullptr;
        nixlDlistH *remote_b_h = nullptr;
        ASSERT_EQ(local_ctx.agent().prepXferDlist(makeXferDlist(local_buf_b), local_b_h),
                  NIXL_SUCCESS);
        ASSERT_EQ(
            local_ctx.agent().prepXferDlist(remote_name, makeXferDlist(remote_buf_b), remote_b_h),
            NIXL_SUCCESS);

        const std::vector<int> indices{0};
        req = nullptr;
        EXPECT_EQ(local_ctx.agent().makeXferReq(
                      NIXL_WRITE, *local_b_h, indices, *remote_b_h, indices, req, &foreign_hint),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(req, nullptr);
        EXPECT_EQ(local_ctx.agent().makeXferReq(
                      NIXL_WRITE, *local_b_h, indices, *remote_b_h, indices, req, &local_p_args),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(req, nullptr);

        ASSERT_EQ(local_ctx.agent().makeXferReq(
                      NIXL_WRITE, *local_b_h, indices, *remote_b_h, indices, req, &fallback_hints),
                  NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected), NIXL_SUCCESS);
        EXPECT_EQ(selected, local_secondary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        EXPECT_EQ(local_ctx.agent().releasedDlistH(local_b_h), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().releasedDlistH(remote_b_h), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, MultiBackendRoutesByMemoryTypeAndRejectsUncoveredSegments) {
        ASSERT_TRUE(ensureAltMockBackendPlugin());

        mockAgentContext local_ctx("MemTypeLocal");
        mockAgentContext remote_ctx("MemTypeRemote");

        // Primary supports DRAM_SEG only; secondary supports both DRAM_SEG and FILE_SEG.
        ON_CALL(local_ctx.engine(), getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG}));
        ON_CALL(local_ctx.secondaryEngine(), getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG, FILE_SEG}));
        ON_CALL(remote_ctx.engine(), getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG}));
        ON_CALL(remote_ctx.secondaryEngine(), getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG, FILE_SEG}));

        nixlBackendH *local_primary = nullptr;
        nixlBackendH *local_secondary = nullptr;
        nixlBackendH *remote_primary = nullptr;
        nixlBackendH *remote_secondary = nullptr;
        ASSERT_EQ(local_ctx.createPrimaryBackend(local_primary), NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.createSecondaryBackend(local_secondary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createPrimaryBackend(remote_primary), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.createSecondaryBackend(remote_secondary), NIXL_SUCCESS);

        memBuffer local_dram;
        memBuffer remote_file;
        ASSERT_EQ(local_ctx.agent().registerMem(makeRegDlist(local_dram, DRAM_SEG)), NIXL_SUCCESS);
        ASSERT_EQ(remote_ctx.agent().registerMem(makeRegDlist(remote_file, FILE_SEG)),
                  NIXL_SUCCESS);

        std::string remote_name;
        ASSERT_EQ(exchangeRemoteMD(remote_ctx.agent(), local_ctx.agent(), remote_name),
                  NIXL_SUCCESS);

        // Cross-segment DRAM -> FILE transfer routes automatically to secondary.
        EXPECT_CALL(local_ctx.engine(), prepXfer).Times(0);
        EXPECT_CALL(local_ctx.secondaryEngine(), prepXfer).WillOnce(testing::Return(NIXL_SUCCESS));

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_dram, DRAM_SEG),
                                                  makeXferDlist(remote_file, FILE_SEG),
                                                  remote_name,
                                                  req),
                  NIXL_SUCCESS);
        nixlBackendH *selected = nullptr;
        ASSERT_EQ(local_ctx.agent().queryXferBackend(req, selected), NIXL_SUCCESS);
        EXPECT_EQ(selected, local_secondary);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        // Hinting primary (DRAM-only) for DRAM -> FILE fails with NIXL_ERR_NOT_FOUND.
        const auto primary_only = makeBackendOptArgs({local_primary});
        req = nullptr;
        EXPECT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_dram, DRAM_SEG),
                                                  makeXferDlist(remote_file, FILE_SEG),
                                                  remote_name,
                                                  req,
                                                  &primary_only),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(req, nullptr);

        // Unregistered segment type (BLK_SEG) has no covering backend.
        memBuffer blk_buf;
        EXPECT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_dram, DRAM_SEG),
                                                  makeXferDlist(blk_buf, BLK_SEG),
                                                  remote_name,
                                                  req),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(req, nullptr);
    }

    // -------------------------------------------------------------------------
    // 3. NIXL_INIT_AGENT loopback transfer
    // -------------------------------------------------------------------------

    TEST_F(transferMockTest, LoopbackTransferEndToEndWithoutRemoteMetadata) {
        mockAgentContext ctx("LoopbackAgent");
        // Local-only backend: verifies loopback does not require remote support or loadRemoteMD.
        ON_CALL(ctx.engine(), supportsRemote()).WillByDefault(testing::Return(false));
        ON_CALL(ctx.engine(), supportsLocal()).WillByDefault(testing::Return(true));
        ON_CALL(ctx.engine(), capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::LOCAL));

        nixlBackendH *backend = nullptr;
        ASSERT_EQ(ctx.createPrimaryBackend(backend), NIXL_SUCCESS);
        ASSERT_NE(backend, nullptr);

        memBuffer src_buf(256);
        memBuffer dst_buf(256);
        nixl_reg_dlist_t reg_dlist(DRAM_SEG);
        reg_dlist.addDesc(src_buf.desc());
        reg_dlist.addDesc(dst_buf.desc());
        ASSERT_EQ(ctx.agent().registerMem(reg_dlist), NIXL_SUCCESS);

        nixlDlistH *local_side = nullptr;
        nixlDlistH *target_side = nullptr;
        ASSERT_EQ(ctx.agent().prepXferDlist(NIXL_INIT_AGENT, makeXferDlist(src_buf), local_side),
                  NIXL_SUCCESS);
        ASSERT_EQ(ctx.agent().prepXferDlist(ctx.name(), makeXferDlist(dst_buf), target_side),
                  NIXL_SUCCESS);

        nixlBackendReqH backend_req;
        EXPECT_CALL(
            ctx.engine(),
            prepXfer(NIXL_WRITE, testing::_, testing::_, ctx.name(), testing::_, testing::_))
            .WillOnce([&](const nixl_xfer_op_t &,
                          const nixl_meta_dlist_t &src,
                          const nixl_meta_dlist_t &dst,
                          const std::string &,
                          nixlBackendReqH *&handle,
                          const nixl_opt_b_args_t *) {
                EXPECT_EQ(src.descCount(), 1);
                EXPECT_EQ(dst.descCount(), 1);
                EXPECT_EQ(src[0].addr, src_buf.addr());
                EXPECT_EQ(dst[0].addr, dst_buf.addr());
                EXPECT_EQ(src[0].len, src_buf.size());
                handle = &backend_req;
                return NIXL_SUCCESS;
            });
        EXPECT_CALL(ctx.engine(),
                    postXfer(NIXL_WRITE,
                             testing::_,
                             testing::_,
                             ctx.name(),
                             testing::Eq(&backend_req),
                             testing::_))
            .WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(ctx.engine(), checkXfer(&backend_req)).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(ctx.engine(), releaseReqH(&backend_req))
            .WillOnce(testing::Return(NIXL_SUCCESS));

        const std::vector<int> indices{0};
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            ctx.agent().makeXferReq(NIXL_WRITE, *local_side, indices, *target_side, indices, req),
            NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);
        EXPECT_EQ(ctx.agent().postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(ctx.agent().getXferStatus(req), NIXL_SUCCESS);
        EXPECT_EQ(ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&ctx.engine()));

        // Also verify combined createXferReq loopback with NIXL_READ.
        nixlBackendReqH read_req_h;
        EXPECT_CALL(ctx.engine(),
                    prepXfer(NIXL_READ, testing::_, testing::_, ctx.name(), testing::_, testing::_))
            .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&read_req_h),
                                     testing::Return(NIXL_SUCCESS)));
        EXPECT_CALL(ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(ctx.engine(), releaseReqH(&read_req_h)).WillOnce(testing::Return(NIXL_SUCCESS));

        nixlXferReqH *read_req = nullptr;
        ASSERT_EQ(
            ctx.agent().createXferReq(
                NIXL_READ, makeXferDlist(src_buf), makeXferDlist(dst_buf), ctx.name(), read_req),
            NIXL_SUCCESS);
        EXPECT_EQ(ctx.agent().postXferReq(read_req), NIXL_SUCCESS);
        EXPECT_EQ(ctx.agent().getXferStatus(read_req), NIXL_SUCCESS);
        EXPECT_EQ(ctx.agent().releaseXferReq(read_req), NIXL_SUCCESS);

        EXPECT_EQ(ctx.agent().releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(ctx.agent().releasedDlistH(target_side), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, LoopbackRejectsInvalidInitAgentUsageAndLocalUnsupportedBackend) {
        // Case 1: Invalid NIXL_INIT_AGENT placement in makeXferReq / createXferReq.
        {
            mockAgentContext ctx("LoopbackArgCheck");
            nixlBackendH *backend = nullptr;
            ASSERT_EQ(ctx.createPrimaryBackend(backend), NIXL_SUCCESS);

            memBuffer buf;
            ASSERT_EQ(ctx.agent().registerMem(makeRegDlist(buf)), NIXL_SUCCESS);

            nixlDlistH *init_h = nullptr;
            nixlDlistH *self_h = nullptr;
            ASSERT_EQ(ctx.agent().prepXferDlist(NIXL_INIT_AGENT, makeXferDlist(buf), init_h),
                      NIXL_SUCCESS);
            ASSERT_EQ(ctx.agent().prepXferDlist(ctx.name(), makeXferDlist(buf), self_h),
                      NIXL_SUCCESS);

            const std::vector<int> indices{0};
            nixlXferReqH *req = nullptr;
            // Both sides prepared as NIXL_INIT_AGENT -> invalid.
            EXPECT_EQ(ctx.agent().makeXferReq(NIXL_WRITE, *init_h, indices, *init_h, indices, req),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(req, nullptr);
            // Swapped sides (self as local, NIXL_INIT_AGENT as remote) -> invalid.
            EXPECT_EQ(ctx.agent().makeXferReq(NIXL_WRITE, *self_h, indices, *init_h, indices, req),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(req, nullptr);
            // Passing NIXL_INIT_AGENT directly as remote_agent to createXferReq -> not found.
            EXPECT_EQ(ctx.agent().createXferReq(
                          NIXL_WRITE, makeXferDlist(buf), makeXferDlist(buf), NIXL_INIT_AGENT, req),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(req, nullptr);

            EXPECT_EQ(ctx.agent().releasedDlistH(init_h), NIXL_SUCCESS);
            EXPECT_EQ(ctx.agent().releasedDlistH(self_h), NIXL_SUCCESS);
        }

        // Case 2: Backend with supportsLocal() == false cannot prepare self loopback transfers.
        {
            mockAgentContext ctx("RemoteOnlyLoopback");
            ON_CALL(ctx.engine(), supportsLocal()).WillByDefault(testing::Return(false));
            ON_CALL(ctx.engine(), supportsRemote()).WillByDefault(testing::Return(true));

            nixlBackendH *backend = nullptr;
            ASSERT_EQ(ctx.createPrimaryBackend(backend), NIXL_SUCCESS);

            memBuffer buf;
            ASSERT_EQ(ctx.agent().registerMem(makeRegDlist(buf)), NIXL_SUCCESS);

            nixlDlistH *self_h = nullptr;
            EXPECT_EQ(ctx.agent().prepXferDlist(ctx.name(), makeXferDlist(buf), self_h),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(self_h, nullptr);

            nixlXferReqH *req = nullptr;
            EXPECT_EQ(ctx.agent().createXferReq(
                          NIXL_WRITE, makeXferDlist(buf), makeXferDlist(buf), ctx.name(), req),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(req, nullptr);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Full repost / cancel / NIXL_ERR_REPOST_ACTIVE state machine
    // -------------------------------------------------------------------------

    TEST_F(transferMockTest, StateMachineRepostActiveTransitionAndCompletionRepost) {
        mockAgentContext local_ctx("StateLocal");
        mockAgentContext remote_ctx("StateRemote");
        memBuffer local_buf;
        memBuffer remote_buf;
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_buf,
                               remote_buf,
                               local_backend,
                               remote_backend,
                               remote_name);

        nixlBackendReqH backend_req;
        EXPECT_CALL(local_ctx.engine(), prepXfer)
            .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req),
                                     testing::Return(NIXL_SUCCESS)));

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            local_ctx.agent().createXferReq(
                NIXL_WRITE, makeXferDlist(local_buf), makeXferDlist(remote_buf), remote_name, req),
            NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        // Before any post, status is NIXL_ERR_NOT_POSTED without invoking checkXfer.
        EXPECT_CALL(local_ctx.engine(), checkXfer).Times(0);
        EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_ERR_NOT_POSTED);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));

        // Post #1 -> NIXL_IN_PROG; checkXfer stays NIXL_IN_PROG on status check and repost attempt.
        {
            const testing::InSequence seq;
            EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
            EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
                .WillOnce(testing::Return(NIXL_IN_PROG))
                .WillOnce(testing::Return(NIXL_IN_PROG))
                .WillOnce(testing::Return(NIXL_SUCCESS));
            // Post #2 after completion -> NIXL_IN_PROG.
            EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
            // Direct repost without getXferStatus observes completion via checkXfer and posts #3.
            EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));
        }

        EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_IN_PROG);
        EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_ERR_REPOST_ACTIVE);

        // Transition to NIXL_SUCCESS; repeated getXferStatus returns cached state without
        // checkXfer.
        EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_SUCCESS);

        // Repost #2 succeeds, then direct repost #3 auto-completes #2 and completes immediately.
        EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_SUCCESS);

        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, StateMachineReleaseWhileInProgressCancelAndAutoDrain) {
        mockAgentContext local_ctx("CancelReleaseLocal");
        mockAgentContext remote_ctx("CancelReleaseRemote");
        ON_CALL(local_ctx.engine(), capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::NOTIF |
                                           nixl_backend_capability_t::XFER_CANCEL));

        memBuffer local_buf;
        memBuffer remote_buf;
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_buf,
                               remote_buf,
                               local_backend,
                               remote_backend,
                               remote_name);

        // Case A: releaseXferReq refuses while active (never cancels), then succeeds after cancel.
        {
            nixlBackendReqH backend_req;
            EXPECT_CALL(local_ctx.engine(), prepXfer)
                .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req),
                                         testing::Return(NIXL_SUCCESS)));
            {
                const testing::InSequence seq;
                EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
                EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
                    .WillOnce(testing::Return(NIXL_IN_PROG));
                EXPECT_CALL(local_ctx.engine(), cancelXfer(&backend_req)).Times(1);
                EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
                    .WillOnce(testing::Return(NIXL_ERR_CANCELED));
                EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
                    .WillOnce(testing::Return(NIXL_SUCCESS));
            }

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                      makeXferDlist(local_buf),
                                                      makeXferDlist(remote_buf),
                                                      remote_name,
                                                      req),
                      NIXL_SUCCESS);
            ASSERT_EQ(local_ctx.agent().postXferReq(req), NIXL_IN_PROG);
            ASSERT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_ERR_REPOST_ACTIVE);

            local_ctx.agent().cancelXferReq(*req);
            // Release refreshes via checkXfer, observes NIXL_ERR_CANCELED, and releases handle.
            EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        }

        // Case B: releaseXferReq directly drains a request whose checkXfer now reports
        // NIXL_SUCCESS.
        {
            nixlBackendReqH backend_req;
            EXPECT_CALL(local_ctx.engine(), prepXfer)
                .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req),
                                         testing::Return(NIXL_SUCCESS)));
            EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
            EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                      makeXferDlist(local_buf),
                                                      makeXferDlist(remote_buf),
                                                      remote_name,
                                                      req),
                      NIXL_SUCCESS);
            ASSERT_EQ(local_ctx.agent().postXferReq(req), NIXL_IN_PROG);
            EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        }

        // Case C: releaseXferReq on an unposted handle never polls checkXfer and releases cleanly.
        {
            nixlBackendReqH backend_req;
            EXPECT_CALL(local_ctx.engine(), prepXfer)
                .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req),
                                         testing::Return(NIXL_SUCCESS)));
            EXPECT_CALL(local_ctx.engine(), checkXfer).Times(0);
            EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                      makeXferDlist(local_buf),
                                                      makeXferDlist(remote_buf),
                                                      remote_name,
                                                      req),
                      NIXL_SUCCESS);
            EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        }
    }

    TEST_F(transferMockTest, StateMachineBackendErrorsOnPrepPostCheckAndRecoveryRepost) {
        mockAgentContext local_ctx("ErrLocal");
        mockAgentContext remote_ctx("ErrRemote");
        memBuffer local_buf;
        memBuffer remote_buf;
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_buf,
                               remote_buf,
                               local_backend,
                               remote_backend,
                               remote_name);

        // 1. prepXfer failure returns backend error and leaves handle null.
        {
            EXPECT_CALL(local_ctx.engine(), prepXfer).WillOnce(testing::Return(NIXL_ERR_BACKEND));
            nixlXferReqH *req = nullptr;
            EXPECT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                      makeXferDlist(local_buf),
                                                      makeXferDlist(remote_buf),
                                                      remote_name,
                                                      req),
                      NIXL_ERR_BACKEND);
            EXPECT_EQ(req, nullptr);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        }

        // 2. postXfer failure caches error, allows subsequent recovery repost, and releases
        // cleanly.
        {
            nixlBackendReqH backend_req;
            EXPECT_CALL(local_ctx.engine(), prepXfer)
                .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req),
                                         testing::Return(NIXL_SUCCESS)));
            EXPECT_CALL(local_ctx.engine(), postXfer)
                .WillOnce(testing::Return(NIXL_ERR_BACKEND))
                .WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_CALL(local_ctx.engine(), checkXfer).Times(0);
            EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                      makeXferDlist(local_buf),
                                                      makeXferDlist(remote_buf),
                                                      remote_name,
                                                      req),
                      NIXL_SUCCESS);
            EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_ERR_BACKEND);
            EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_ERR_BACKEND);
            EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_SUCCESS);
            EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_SUCCESS);
            EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        }

        // 3. checkXfer failure caches error without re-polling and still calls releaseReqH.
        {
            nixlBackendReqH backend_req;
            EXPECT_CALL(local_ctx.engine(), prepXfer)
                .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req),
                                         testing::Return(NIXL_SUCCESS)));
            EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
            EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
                .WillOnce(testing::Return(NIXL_ERR_BACKEND));
            EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                      makeXferDlist(local_buf),
                                                      makeXferDlist(remote_buf),
                                                      remote_name,
                                                      req),
                      NIXL_SUCCESS);
            EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_IN_PROG);
            EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_ERR_BACKEND);
            EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_ERR_BACKEND);
            EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        }

        // 4. Remote disconnect observed by checkXfer during repost aborts repost cleanly.
        {
            nixlBackendReqH backend_req;
            EXPECT_CALL(local_ctx.engine(), prepXfer)
                .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req),
                                         testing::Return(NIXL_SUCCESS)));
            EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
            EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
                .WillOnce(testing::Return(NIXL_ERR_REMOTE_DISCONNECT));
            EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
                .WillOnce(testing::Return(NIXL_SUCCESS));

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                      makeXferDlist(local_buf),
                                                      makeXferDlist(remote_buf),
                                                      remote_name,
                                                      req),
                      NIXL_SUCCESS);
            EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_IN_PROG);
            EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_ERR_REMOTE_DISCONNECT);
            EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_ERR_REMOTE_DISCONNECT);
            EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_ctx.engine()));
        }
    }

    // -------------------------------------------------------------------------
    // 5. Strided transfer path (prepXferDlist + makeXferReq with nixl_stride_dlist_t)
    // -------------------------------------------------------------------------

    TEST_F(transferMockTest, StridedTransferGappedAndMultiRunEndToEnd) {
        mockAgentContext local_ctx("StrideLocal");
        mockAgentContext remote_ctx("StrideRemote");

        // Layout per agent: 1024-byte region holding two runs:
        //   Run 0 (indices 0..3): offset 0,   len 32, stride 64, count 4 (gapped -> never merged)
        //   Run 1 (indices 4..6): offset 512, len 64, stride 64, count 3 (dense  -> merged)
        memBuffer local_region(1024);
        memBuffer remote_region(1024);
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_region,
                               remote_region,
                               local_backend,
                               remote_backend,
                               remote_name);

        nixl_stride_dlist_t local_strides(DRAM_SEG);
        local_strides.emplace(local_region.addr(), 32, 0, 64, 4);
        local_strides.emplace(local_region.addr() + 512, 64, 0, 64, 3);

        nixl_stride_dlist_t remote_strides(DRAM_SEG);
        remote_strides.emplace(remote_region.addr(), 32, 0, 64, 4);
        remote_strides.emplace(remote_region.addr() + 512, 64, 0, 64, 3);

        nixlDlistH *local_h = nullptr;
        nixlDlistH *remote_h = nullptr;
        ASSERT_EQ(local_ctx.agent().prepXferDlist(local_strides, local_h), NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.agent().prepXferDlist(remote_name, remote_strides, remote_h),
                  NIXL_SUCCESS);

        nixlBackendReqH backend_req;
        nixl_meta_dlist_t observed_src(DRAM_SEG);
        nixl_meta_dlist_t observed_dst(DRAM_SEG);
        EXPECT_CALL(local_ctx.engine(), prepXfer)
            .WillOnce([&](const nixl_xfer_op_t &op,
                          const nixl_meta_dlist_t &src,
                          const nixl_meta_dlist_t &dst,
                          const std::string &peer,
                          nixlBackendReqH *&handle,
                          const nixl_opt_b_args_t *) {
                EXPECT_EQ(op, NIXL_WRITE);
                EXPECT_EQ(peer, remote_name);
                observed_src = src;
                observed_dst = dst;
                handle = &backend_req;
                return NIXL_SUCCESS;
            });
        EXPECT_CALL(local_ctx.engine(), postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(local_ctx.engine(), checkXfer(&backend_req))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(local_ctx.engine(), releaseReqH(&backend_req))
            .WillOnce(testing::Return(NIXL_SUCCESS));

        // Indices 0, 1, 3 are in Run 0 (gapped, stay separate); 4, 5 are in Run 1 (dense, merge).
        const std::vector<int> local_indices{0, 1, 3, 4, 5};
        const std::vector<int> remote_indices{1, 2, 0, 5, 6};
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(local_ctx.agent().makeXferReq(
                      NIXL_WRITE, *local_h, local_indices, *remote_h, remote_indices, req),
                  NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        ASSERT_EQ(observed_src.descCount(), 4);
        ASSERT_EQ(observed_dst.descCount(), 4);

        // Run 0 blocks (unmerged despite consecutive indices 0, 1).
        EXPECT_EQ(observed_src[0].addr, local_region.addr() + 0 * 64);
        EXPECT_EQ(observed_src[0].len, size_t{32});
        EXPECT_EQ(observed_dst[0].addr, remote_region.addr() + 1 * 64);
        EXPECT_EQ(observed_dst[0].len, size_t{32});

        EXPECT_EQ(observed_src[1].addr, local_region.addr() + 1 * 64);
        EXPECT_EQ(observed_src[1].len, size_t{32});
        EXPECT_EQ(observed_dst[1].addr, remote_region.addr() + 2 * 64);
        EXPECT_EQ(observed_dst[1].len, size_t{32});

        EXPECT_EQ(observed_src[2].addr, local_region.addr() + 3 * 64);
        EXPECT_EQ(observed_src[2].len, size_t{32});
        EXPECT_EQ(observed_dst[2].addr, remote_region.addr() + 0 * 64);
        EXPECT_EQ(observed_dst[2].len, size_t{32});

        // Run 1 consecutive indices 4,5 -> remote 5,6 merged into a single 128-byte descriptor.
        EXPECT_EQ(observed_src[3].addr, local_region.addr() + 512 + 0 * 64);
        EXPECT_EQ(observed_src[3].len, size_t{128});
        EXPECT_EQ(observed_dst[3].addr, remote_region.addr() + 512 + 1 * 64);
        EXPECT_EQ(observed_dst[3].len, size_t{128});

        EXPECT_EQ(local_ctx.agent().postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(local_ctx.agent().getXferStatus(req), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().releasedDlistH(local_h), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().releasedDlistH(remote_h), NIXL_SUCCESS);
    }

    TEST_F(transferMockTest, StridedPrepAndMakeRejectUnregisteredInvalidGeometryAndMismatches) {
        mockAgentContext local_ctx("StrideErrLocal");
        mockAgentContext remote_ctx("StrideErrRemote");

        memBuffer local_region(256);
        memBuffer remote_region(256);
        memBuffer unregistered_buf(256);
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_region,
                               remote_region,
                               local_backend,
                               remote_backend,
                               remote_name);

        // Unregistered buffer and span exceeding registered region fail prepXferDlist.
        {
            nixl_stride_dlist_t unreg_strides(DRAM_SEG);
            unreg_strides.emplace(unregistered_buf.addr(), 32, 0, 32, 2);
            nixlDlistH *dlist_h = nullptr;
            EXPECT_EQ(local_ctx.agent().prepXferDlist(unreg_strides, dlist_h), NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(dlist_h, nullptr);

            nixl_stride_dlist_t oob_strides(DRAM_SEG);
            // Ends at offset 4 * 64 + 32 = 288 > 256.
            oob_strides.emplace(local_region.addr(), 32, 0, 64, 5);
            EXPECT_EQ(local_ctx.agent().prepXferDlist(oob_strides, dlist_h), NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(dlist_h, nullptr);
        }

        // Unsupported segment type (FILE_SEG when backend supports DRAM_SEG only).
        {
            nixl_stride_dlist_t file_strides(FILE_SEG);
            file_strides.emplace(local_region.addr(), 32, 0, 32, 2);
            nixlDlistH *dlist_h = nullptr;
            EXPECT_EQ(local_ctx.agent().prepXferDlist(file_strides, dlist_h), NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(dlist_h, nullptr);
        }

        // Invalid stride geometries: count == 0, len == 0, stride < len.
        const std::vector<nixlStrideDesc> bad_runs = {
            nixlStrideDesc(local_region.addr(), 32, 0, 32, 0),
            nixlStrideDesc(local_region.addr(), 0, 0, 32, 2),
            nixlStrideDesc(local_region.addr(), 64, 0, 32, 2),
        };
        for (const auto &bad : bad_runs) {
            nixl_stride_dlist_t bad_strides(DRAM_SEG);
            bad_strides.addDesc(bad);
            nixlDlistH *dlist_h = nullptr;
            EXPECT_EQ(local_ctx.agent().prepXferDlist(bad_strides, dlist_h), NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(dlist_h, nullptr);
        }

        // Prepare valid local (32-byte blocks) and remote (64-byte blocks) stride handles.
        nixl_stride_dlist_t local_strides(DRAM_SEG);
        local_strides.emplace(local_region.addr(), 32, 0, 64, 4);
        nixl_stride_dlist_t remote_strides(DRAM_SEG);
        remote_strides.emplace(remote_region.addr(), 64, 0, 64, 4);

        nixlDlistH *local_h = nullptr;
        nixlDlistH *remote_h = nullptr;
        ASSERT_EQ(local_ctx.agent().prepXferDlist(local_strides, local_h), NIXL_SUCCESS);
        ASSERT_EQ(local_ctx.agent().prepXferDlist(remote_name, remote_strides, remote_h),
                  NIXL_SUCCESS);

        nixlXferReqH *req = nullptr;
        const std::vector<int> one{0};
        const std::vector<int> two{0, 1};
        const std::vector<int> empty{};
        const std::vector<int> negative{-1};

        // Block length mismatch (32 vs 64).
        EXPECT_EQ(local_ctx.agent().makeXferReq(NIXL_WRITE, *local_h, one, *remote_h, one, req),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(req, nullptr);

        // Empty indices, mismatched index counts, negative index, and null handle pointers.
        EXPECT_EQ(local_ctx.agent().makeXferReq(NIXL_WRITE, *local_h, empty, *remote_h, empty, req),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(local_ctx.agent().makeXferReq(NIXL_WRITE, *local_h, two, *remote_h, one, req),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(
            local_ctx.agent().makeXferReq(NIXL_WRITE, *local_h, negative, *remote_h, one, req),
            NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(local_ctx.agent().makeXferReq(NIXL_WRITE, nullptr, one, remote_h, one, req),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(local_ctx.agent().makeXferReq(NIXL_WRITE, local_h, one, nullptr, one, req),
                  NIXL_ERR_INVALID_PARAM);

        // Stale remote strided dlist after invalidateRemoteMD fails with NIXL_ERR_NOT_FOUND.
        ASSERT_EQ(local_ctx.agent().invalidateRemoteMD(remote_name), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().makeXferReq(NIXL_WRITE, *local_h, one, *remote_h, one, req),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(req, nullptr);

        EXPECT_EQ(local_ctx.agent().releasedDlistH(local_h), NIXL_SUCCESS);
        EXPECT_EQ(local_ctx.agent().releasedDlistH(remote_h), NIXL_SUCCESS);
    }

    // -------------------------------------------------------------------------
    // 6. customParam pass-through across createXferReq reposts
    // -------------------------------------------------------------------------

    TEST_F(transferMockTest, CreateXferReqCustomParamUpdatesAcrossRepostsAndResetsWhenOmitted) {
        mockAgentContext local_ctx("CustomRepostLocal");
        mockAgentContext remote_ctx("CustomRepostRemote");
        memBuffer local_buf;
        memBuffer remote_buf;
        nixlBackendH *local_backend = nullptr;
        nixlBackendH *remote_backend = nullptr;
        std::string remote_name;
        setupSingleBackendPair(local_ctx,
                               remote_ctx,
                               local_buf,
                               remote_buf,
                               local_backend,
                               remote_backend,
                               remote_name);

        const std::string prep_param("\x00prep\x01", 6);
        const std::string repost_param_1("\xaa\x00first", 7);
        const std::string repost_param_2("\xbb\x00second\x00", 9);

        nixl_blob_t observed_prep_param;
        std::vector<nixl_blob_t> observed_post_params;
        std::vector<std::string> observed_post_notifs;

        EXPECT_CALL(local_ctx.engine(), prepXfer)
            .WillOnce([&](const nixl_xfer_op_t &,
                          const nixl_meta_dlist_t &,
                          const nixl_meta_dlist_t &,
                          const std::string &,
                          nixlBackendReqH *&,
                          const nixl_opt_b_args_t *opt_args) {
                if (opt_args != nullptr) {
                    observed_prep_param = opt_args->customParam;
                }
                return NIXL_SUCCESS;
            });
        EXPECT_CALL(local_ctx.engine(), postXfer)
            .Times(4)
            .WillRepeatedly([&](const nixl_xfer_op_t &,
                                const nixl_meta_dlist_t &,
                                const nixl_meta_dlist_t &,
                                const std::string &,
                                nixlBackendReqH *&,
                                const nixl_opt_b_args_t *opt_args) {
                observed_post_params.push_back(opt_args != nullptr ? opt_args->customParam : "");
                observed_post_notifs.push_back(
                    (opt_args != nullptr && opt_args->hasNotif) ? opt_args->notifMsg : "");
                return NIXL_SUCCESS;
            });

        nixl_opt_args_t create_args;
        create_args.customParam = prep_param;
        create_args.notif = "keep_notif";

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(local_ctx.agent().createXferReq(NIXL_WRITE,
                                                  makeXferDlist(local_buf),
                                                  makeXferDlist(remote_buf),
                                                  remote_name,
                                                  req,
                                                  &create_args),
                  NIXL_SUCCESS);
        EXPECT_EQ(observed_prep_param, prep_param);

        // First post with nullptr extra_params must not carry over prep's customParam.
        ASSERT_EQ(local_ctx.agent().postXferReq(req), NIXL_SUCCESS);

        nixl_opt_args_t post_args;
        post_args.customParam = repost_param_1;
        ASSERT_EQ(local_ctx.agent().postXferReq(req, &post_args), NIXL_SUCCESS);

        post_args.customParam = repost_param_2;
        ASSERT_EQ(local_ctx.agent().postXferReq(req, &post_args), NIXL_SUCCESS);

        // Subsequent post with nullptr resets customParam to empty while preserving notif.
        ASSERT_EQ(local_ctx.agent().postXferReq(req), NIXL_SUCCESS);

        EXPECT_THAT(observed_post_params,
                    testing::ElementsAre("", repost_param_1, repost_param_2, ""));
        EXPECT_THAT(observed_post_notifs,
                    testing::ElementsAre("keep_notif", "keep_notif", "keep_notif", "keep_notif"));

        EXPECT_EQ(local_ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
    }

} // namespace cpu_suite
} // namespace gtest
