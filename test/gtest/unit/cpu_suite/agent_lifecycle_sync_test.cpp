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

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <latch>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common.h"
#include "mocks/gmock_engine.h"
#include "nixl.h"
#include "telemetry_event.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        constexpr size_t sync_num_threads = 4;
        constexpr size_t sync_iterations = 25;
        constexpr size_t test_buf_len = 256;

        class memBuffer {
        public:
            explicit memBuffer(size_t len = test_buf_len, uint64_t dev_id = 0)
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

        private:
            std::vector<char> buf_;
            nixlBlobDesc desc_;
        };

        class mockAgentContext {
        public:
            mockAgentContext(const std::string &name, const nixlAgentConfig &cfg)
                : name_(name),
                  agent_(std::make_unique<nixlAgent>(name, cfg)) {}

            ~mockAgentContext() {
                // Release nixlAgent before gmockEngine_ because teardown invokes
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
                return gmockEngine_;
            }

            [[nodiscard]] const std::string &
            name() const noexcept {
                return name_;
            }

            [[nodiscard]] nixl_status_t
            createMockBackend(nixlBackendH *&backend) {
                nixl_b_params_t params;
                gmockEngine_.SetToParams(params);
                return agent_->createBackend(GetMockBackendName(), params, backend);
            }

            void
            configureAsyncXferDefaults() {
                using testing::_;
                using testing::Return;

                ON_CALL(gmockEngine_, prepXfer(_, _, _, _, _, _))
                    .WillByDefault([this](const nixl_xfer_op_t &,
                                          const nixl_meta_dlist_t &,
                                          const nixl_meta_dlist_t &,
                                          const std::string &,
                                          nixlBackendReqH *&req,
                                          const nixl_opt_b_args_t *) {
                        req = &dummyReq_;
                        return NIXL_SUCCESS;
                    });
                ON_CALL(gmockEngine_, postXfer(_, _, _, _, _, _))
                    .WillByDefault(Return(NIXL_IN_PROG));
                ON_CALL(gmockEngine_, checkXfer(_)).WillByDefault(Return(NIXL_SUCCESS));
                ON_CALL(gmockEngine_, releaseReqH(_)).WillByDefault(Return(NIXL_SUCCESS));
            }

            void
            resetAgent() {
                agent_.reset();
            }

        private:
            std::string name_;
            testing::NiceMock<mocks::GMockBackendEngine> gmockEngine_;
            nixlBackendReqH dummyReq_;
            std::unique_ptr<nixlAgent> agent_;
        };

        nixl_reg_dlist_t
        makeRegDlist(const memBuffer &buf) {
            nixl_reg_dlist_t dlist(DRAM_SEG);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        nixl_xfer_dlist_t
        makeXferDlist(const memBuffer &buf) {
            nixl_xfer_dlist_t dlist(DRAM_SEG);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        nixl_opt_args_t
        makeBackendOptArgs(nixlBackendH *backend) {
            nixl_opt_args_t args;
            args.backends.push_back(backend);
            return args;
        }

        nixl_blob_t
        buildRemotePeerMD(
            const std::string &peer_name,
            const std::vector<memBuffer> &remote_bufs,
            nixl_thread_sync_t sync_mode = nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE) {
            nixlAgentConfig cfg;
            cfg.syncMode = sync_mode;
            mockAgentContext peer(peer_name, cfg);
            nixlBackendH *backend = nullptr;
            EXPECT_EQ(peer.createMockBackend(backend), NIXL_SUCCESS);
            EXPECT_NE(backend, nullptr);
            if (backend == nullptr) {
                return {};
            }

            nixl_reg_dlist_t reg_dlist(DRAM_SEG);
            for (const auto &buf : remote_bufs) {
                reg_dlist.addDesc(buf.desc());
            }
            const auto extra_params = makeBackendOptArgs(backend);
            EXPECT_EQ(peer.agent().registerMem(reg_dlist, &extra_params), NIXL_SUCCESS);

            nixl_blob_t md;
            EXPECT_EQ(peer.agent().getLocalMD(md), NIXL_SUCCESS);
            EXPECT_FALSE(md.empty());
            return md;
        }

        void
        expectNullMetricDescriptor(const nixlTelemetryMetricDescriptor &desc) {
            EXPECT_EQ(desc.counterName, nullptr);
            EXPECT_EQ(desc.counterHelp, nullptr);
            EXPECT_EQ(desc.gaugeName, nullptr);
            EXPECT_EQ(desc.gaugeHelp, nullptr);
            EXPECT_EQ(desc.histogramName, nullptr);
            EXPECT_EQ(desc.histogramHelp, nullptr);
        }

        void
        expectOptionalMetricField(const char *actual_name,
                                  const char *actual_help,
                                  const char *expected_name) {
            if (expected_name == nullptr) {
                EXPECT_EQ(actual_name, nullptr);
                EXPECT_EQ(actual_help, nullptr);
            } else {
                ASSERT_NE(actual_name, nullptr);
                EXPECT_STREQ(actual_name, expected_name);
                ASSERT_NE(actual_help, nullptr);
                EXPECT_GT(std::strlen(actual_help), 0U);
            }
        }

        std::string
        syncModeParamName(const testing::TestParamInfo<nixl_thread_sync_t> &info) {
            switch (info.param) {
            case nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT:
                return "Strict";
            case nixl_thread_sync_t::NIXL_THREAD_SYNC_RW:
                return "RW";
            case nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE:
                return "None";
            }
            return "Unknown";
        }

    } // namespace

    // -------------------------------------------------------------------------
    // 1. Exhaustive nixlEnumStrings tests
    // -------------------------------------------------------------------------

    TEST(nixlEnumStringsTest, MemTypeStrCoversAllValidAndBoundaryValues) {
        EXPECT_EQ(nixlEnumStrings::memTypeStr(DRAM_SEG), "DRAM_SEG");
        EXPECT_EQ(nixlEnumStrings::memTypeStr(VRAM_SEG), "VRAM_SEG");
        EXPECT_EQ(nixlEnumStrings::memTypeStr(BLK_SEG), "BLK_SEG");
        EXPECT_EQ(nixlEnumStrings::memTypeStr(OBJ_SEG), "OBJ_SEG");
        EXPECT_EQ(nixlEnumStrings::memTypeStr(FILE_SEG), "FILE_SEG");

        // Unscoped nixl_mem_t has values 0..4 (representable bitfield range [0, 7]).
        EXPECT_EQ(nixlEnumStrings::memTypeStr(static_cast<nixl_mem_t>(FILE_SEG + 1)), "BAD_SEG");
        EXPECT_EQ(nixlEnumStrings::memTypeStr(static_cast<nixl_mem_t>(7)), "BAD_SEG");
    }

    TEST(nixlEnumStringsTest, XferOpStrCoversAllValidValues) {
        // Unscoped nixl_xfer_op_t has values {0, 1}, so its entire representable range [0, 1] is
        // valid; casting outside [0, 1] would trigger UB under -fsanitize=enum / -fstrict-enums.
        EXPECT_EQ(nixlEnumStrings::xferOpStr(NIXL_READ), "READ");
        EXPECT_EQ(nixlEnumStrings::xferOpStr(NIXL_WRITE), "WRITE");
    }

    TEST(nixlEnumStringsTest, StatusStrCoversAllValidAndBoundaryValues) {
        struct statusExpectation {
            nixl_status_t status;
            const char *expected;
        };

        constexpr std::array<statusExpectation, 14> valid_statuses = {{
            {NIXL_IN_PROG, "NIXL_IN_PROG"},
            {NIXL_SUCCESS, "NIXL_SUCCESS"},
            {NIXL_ERR_NOT_POSTED, "NIXL_ERR_NOT_POSTED"},
            {NIXL_ERR_INVALID_PARAM, "NIXL_ERR_INVALID_PARAM"},
            {NIXL_ERR_BACKEND, "NIXL_ERR_BACKEND"},
            {NIXL_ERR_NOT_FOUND, "NIXL_ERR_NOT_FOUND"},
            {NIXL_ERR_MISMATCH, "NIXL_ERR_MISMATCH"},
            {NIXL_ERR_NOT_ALLOWED, "NIXL_ERR_NOT_ALLOWED"},
            {NIXL_ERR_REPOST_ACTIVE, "NIXL_ERR_REPOST_ACTIVE"},
            {NIXL_ERR_UNKNOWN, "NIXL_ERR_UNKNOWN"},
            {NIXL_ERR_NOT_SUPPORTED, "NIXL_ERR_NOT_SUPPORTED"},
            {NIXL_ERR_REMOTE_DISCONNECT, "NIXL_ERR_REMOTE_DISCONNECT"},
            {NIXL_ERR_CANCELED, "NIXL_ERR_CANCELED"},
            {NIXL_ERR_NO_TELEMETRY, "NIXL_ERR_NO_TELEMETRY"},
        }};

        for (const auto &entry : valid_statuses) {
            EXPECT_EQ(nixlEnumStrings::statusStr(entry.status), entry.expected);
        }

        // Unscoped nixl_status_t spans [-12, 1] (representable signed range [-16, 15]).
        EXPECT_EQ(nixlEnumStrings::statusStr(static_cast<nixl_status_t>(2)), "BAD_STATUS");
        EXPECT_EQ(nixlEnumStrings::statusStr(static_cast<nixl_status_t>(-13)), "BAD_STATUS");
    }

    TEST(nixlEnumStringsTest, BackendCapabilityStrCoversCombinationsAndOutOfRangeBits) {
        using nixlEnumStrings::backendCapabilityStr;

        // Single flags are already covered by unit/agent/agent.cpp; verify bitwise operators,
        // multi-flag combinations, and out-of-range uint64_t values here.
        const auto combined = nixl_backend_capability_t::REMOTE | nixl_backend_capability_t::NOTIF |
            nixl_backend_capability_t::TRANSFORM;
        EXPECT_EQ(combined & nixl_backend_capability_t::REMOTE, nixl_backend_capability_t::REMOTE);
        EXPECT_EQ(combined & nixl_backend_capability_t::LOCAL, nixl_backend_capability_t::NONE);
        EXPECT_EQ(backendCapabilityStr(combined), "UNKNOWN");
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::LOCAL |
                                       nixl_backend_capability_t::XFER_CANCEL),
                  "UNKNOWN");

        EXPECT_EQ(backendCapabilityStr(static_cast<nixl_backend_capability_t>(1ULL << 6)),
                  "UNKNOWN");
        EXPECT_EQ(backendCapabilityStr(static_cast<nixl_backend_capability_t>(1ULL << 32)),
                  "UNKNOWN");
        EXPECT_EQ(backendCapabilityStr(static_cast<nixl_backend_capability_t>(1ULL << 63)),
                  "UNKNOWN");
        EXPECT_EQ(backendCapabilityStr(
                      static_cast<nixl_backend_capability_t>(std::numeric_limits<uint64_t>::max())),
                  "UNKNOWN");
    }

    TEST(nixlEnumStringsTest, TelemetryMetricDescriptorCoversAllMetricEvents) {
        struct metricExpectation {
            nixl_telemetry_event_type_t type;
            std::string_view eventStr;
            const char *counterName;
            const char *gaugeName;
            const char *histogramName;
        };

        constexpr std::array<metricExpectation, telemetry_metric_event_types.size()> expectations =
            {{{nixl_telemetry_event_type_t::AGENT_TX_BYTES,
               "agent_tx_bytes",
               "agent_tx_bytes_total",
               "agent_tx_last_bytes",
               nullptr},
              {nixl_telemetry_event_type_t::AGENT_RX_BYTES,
               "agent_rx_bytes",
               "agent_rx_bytes_total",
               "agent_rx_last_bytes",
               nullptr},
              {nixl_telemetry_event_type_t::AGENT_TX_REQUESTS_NUM,
               "agent_tx_requests_num",
               "agent_tx_requests_num_total",
               nullptr,
               nullptr},
              {nixl_telemetry_event_type_t::AGENT_RX_REQUESTS_NUM,
               "agent_rx_requests_num",
               "agent_rx_requests_num_total",
               nullptr,
               nullptr},
              {nixl_telemetry_event_type_t::AGENT_MEMORY_REGISTERED,
               "agent_memory_registered",
               "agent_memory_registered_total",
               "agent_memory_registered_last_bytes",
               nullptr},
              {nixl_telemetry_event_type_t::AGENT_MEMORY_DEREGISTERED,
               "agent_memory_deregistered",
               "agent_memory_deregistered_total",
               "agent_memory_deregistered_last_bytes",
               nullptr},
              {nixl_telemetry_event_type_t::AGENT_XFER_TIME,
               "agent_xfer_time",
               "agent_xfer_time_total",
               "agent_xfer_time",
               "agent_xfer_time_us"},
              {nixl_telemetry_event_type_t::AGENT_XFER_POST_TIME,
               "agent_xfer_post_time",
               "agent_xfer_post_time_total",
               "agent_xfer_post_time",
               "agent_xfer_post_time_us"},
              {nixl_telemetry_event_type_t::AGENT_TRACE_PHASES_DROPPED,
               "agent_trace_phases_dropped",
               "agent_trace_phases_dropped_total",
               nullptr,
               nullptr},
              {nixl_telemetry_event_type_t::AGENT_TELEMETRY_EVENTS_DROPPED,
               "agent_telemetry_events_dropped",
               "agent_telemetry_events_dropped_total",
               nullptr,
               nullptr}}};

        for (const auto &entry : expectations) {
            EXPECT_EQ(nixlEnumStrings::telemetryEventTypeStr(entry.type), entry.eventStr);
            EXPECT_EQ(nixlEnumStrings::telemetryErrorStatusLabel(entry.type), nullptr);

            const auto desc = nixlEnumStrings::telemetryMetricDescriptor(entry.type);
            expectOptionalMetricField(desc.counterName, desc.counterHelp, entry.counterName);
            expectOptionalMetricField(desc.gaugeName, desc.gaugeHelp, entry.gaugeName);
            expectOptionalMetricField(desc.histogramName, desc.histogramHelp, entry.histogramName);
        }
    }

    TEST(nixlEnumStringsTest, TelemetryMetricDescriptorCoversAllErrorEventsAndBoundaryValues) {
        struct errorEventExpectation {
            nixl_telemetry_event_type_t type;
            std::string_view eventStr;
            const char *statusLabel;
        };

        constexpr std::array<errorEventExpectation, telemetry_error_event_types.size()>
            error_events = {{
                {nixl_telemetry_event_type_t::AGENT_ERR_NOT_POSTED,
                 "agent_err_not_posted",
                 "not_posted"},
                {nixl_telemetry_event_type_t::AGENT_ERR_INVALID_PARAM,
                 "agent_err_invalid_param",
                 "invalid_param"},
                {nixl_telemetry_event_type_t::AGENT_ERR_BACKEND, "agent_err_backend", "backend"},
                {nixl_telemetry_event_type_t::AGENT_ERR_NOT_FOUND,
                 "agent_err_not_found",
                 "not_found"},
                {nixl_telemetry_event_type_t::AGENT_ERR_MISMATCH, "agent_err_mismatch", "mismatch"},
                {nixl_telemetry_event_type_t::AGENT_ERR_NOT_ALLOWED,
                 "agent_err_not_allowed",
                 "not_allowed"},
                {nixl_telemetry_event_type_t::AGENT_ERR_REPOST_ACTIVE,
                 "agent_err_repost_active",
                 "repost_active"},
                {nixl_telemetry_event_type_t::AGENT_ERR_UNKNOWN, "agent_err_unknown", "unknown"},
                {nixl_telemetry_event_type_t::AGENT_ERR_NOT_SUPPORTED,
                 "agent_err_not_supported",
                 "not_supported"},
                {nixl_telemetry_event_type_t::AGENT_ERR_REMOTE_DISCONNECT,
                 "agent_err_remote_disconnect",
                 "remote_disconnect"},
                {nixl_telemetry_event_type_t::AGENT_ERR_CANCELED, "agent_err_canceled", "canceled"},
                {nixl_telemetry_event_type_t::AGENT_ERR_NO_TELEMETRY,
                 "agent_err_no_telemetry",
                 "no_telemetry"},
            }};

        for (const auto &entry : error_events) {
            EXPECT_EQ(nixlEnumStrings::telemetryEventTypeStr(entry.type), entry.eventStr);
            ASSERT_NE(nixlEnumStrings::telemetryErrorStatusLabel(entry.type), nullptr);
            EXPECT_STREQ(nixlEnumStrings::telemetryErrorStatusLabel(entry.type), entry.statusLabel);
            expectNullMetricDescriptor(nixlEnumStrings::telemetryMetricDescriptor(entry.type));
        }

        const std::array<nixl_telemetry_event_type_t, 3> invalid_events = {
            static_cast<nixl_telemetry_event_type_t>(nixl_telemetry_event_type_count),
            static_cast<nixl_telemetry_event_type_t>(nixl_telemetry_event_type_count + 100),
            static_cast<nixl_telemetry_event_type_t>(std::numeric_limits<uint32_t>::max()),
        };

        for (const auto invalid_type : invalid_events) {
            EXPECT_EQ(nixlEnumStrings::telemetryEventTypeStr(invalid_type), "unknown_event");
            EXPECT_EQ(nixlEnumStrings::telemetryErrorStatusLabel(invalid_type), nullptr);
            expectNullMetricDescriptor(nixlEnumStrings::telemetryMetricDescriptor(invalid_type));
        }
    }

    // -------------------------------------------------------------------------
    // 2. nixlAgentConfig, nixlAgentOptionalArgs, and agent lifecycle edge cases
    // -------------------------------------------------------------------------

    class agentLifecycleTest : public testing::Test {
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

    TEST_F(agentLifecycleTest, DefaultAndExplicitAgentConfigFields) {
        const nixlAgentConfig default_cfg;
        EXPECT_EQ(default_cfg.useProgThread, nixlAgentConfig::kDefaultUseProgThread);
        EXPECT_EQ(default_cfg.useListenThread, nixlAgentConfig::kDefaultUseListenThread);
        EXPECT_EQ(default_cfg.listenPort, nixlAgentConfig::kDefaultListenPort);
        EXPECT_EQ(default_cfg.syncMode, nixlAgentConfig::kDefaultSyncMode);
        EXPECT_EQ(default_cfg.syncMode, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE);
        EXPECT_EQ(default_cfg.captureTelemetry, nixlAgentConfig::kDefaultCaptureTelemetry);
        EXPECT_EQ(default_cfg.pthrDelay, nixlAgentConfig::kDefaultPthrDelayUs);
        EXPECT_EQ(default_cfg.lthrDelay, nixlAgentConfig::kDefaultLthrDelayUs);
        EXPECT_EQ(default_cfg.etcdWatchTimeout, nixlAgentConfig::kDefaultEtcdWatchTimeout);

        const nixlAgentConfig prog_only_cfg(true);
        EXPECT_TRUE(prog_only_cfg.useProgThread);
        EXPECT_EQ(prog_only_cfg.useListenThread, nixlAgentConfig::kDefaultUseListenThread);
        EXPECT_EQ(prog_only_cfg.listenPort, nixlAgentConfig::kDefaultListenPort);
        EXPECT_EQ(prog_only_cfg.syncMode, nixlAgentConfig::kDefaultSyncMode);
        EXPECT_EQ(prog_only_cfg.captureTelemetry, nixlAgentConfig::kDefaultCaptureTelemetry);
        EXPECT_EQ(prog_only_cfg.pthrDelay, nixlAgentConfig::kDefaultPthrDelayUs);
        EXPECT_EQ(prog_only_cfg.lthrDelay, nixlAgentConfig::kDefaultLthrDelayUs);
        EXPECT_EQ(prog_only_cfg.etcdWatchTimeout, nixlAgentConfig::kDefaultEtcdWatchTimeout);

        // num_workers (5th parameter) is accepted by the constructor for API compatibility
        // and is not stored as a member on nixlAgentConfig.
        const nixlAgentConfig explicit_cfg(true,
                                           true,
                                           0,
                                           nixl_thread_sync_t::NIXL_THREAD_SYNC_RW,
                                           /*num_workers=*/4,
                                           250,
                                           50000,
                                           true,
                                           std::chrono::microseconds(1234567));
        EXPECT_TRUE(explicit_cfg.useProgThread);
        EXPECT_TRUE(explicit_cfg.useListenThread);
        EXPECT_EQ(explicit_cfg.listenPort, 0U);
        EXPECT_EQ(explicit_cfg.syncMode, nixl_thread_sync_t::NIXL_THREAD_SYNC_RW);
        EXPECT_TRUE(explicit_cfg.captureTelemetry);
        EXPECT_EQ(explicit_cfg.pthrDelay, 250U);
        EXPECT_EQ(explicit_cfg.lthrDelay, 50000U);
        EXPECT_EQ(explicit_cfg.etcdWatchTimeout, std::chrono::microseconds(1234567));
    }

    TEST_F(agentLifecycleTest, OptionalArgsDefaultsAndCustomParamPreservation) {
        static_assert(std::is_same_v<nixl_opt_args_t, nixlAgentOptionalArgs>);

        nixlAgentOptionalArgs args;
        EXPECT_TRUE(args.backends.empty());
        EXPECT_FALSE(args.notif.has_value());
        EXPECT_TRUE(args.notifMsg.empty());
        EXPECT_FALSE(args.hasNotif);
        EXPECT_FALSE(args.skipDescMerge);
        EXPECT_FALSE(args.includeConnInfo);
        EXPECT_TRUE(args.ipAddr.empty());
        EXPECT_EQ(args.port, default_comm_port);
        EXPECT_TRUE(args.metadataLabel.empty());
        EXPECT_TRUE(args.customParam.empty());
        EXPECT_TRUE(args.traceContext.empty());

        const std::string binary_param("\x00\x01nixl\x00\xfe\xff", 9);
        args.customParam = binary_param;
        EXPECT_EQ(args.customParam.size(), binary_param.size());
        EXPECT_EQ(args.customParam, binary_param);

        const nixlAgentOptionalArgs copied(args);
        EXPECT_EQ(copied.customParam.size(), binary_param.size());
        EXPECT_EQ(copied.customParam, binary_param);

        nixlAgentOptionalArgs assigned;
        assigned = copied;
        EXPECT_EQ(assigned.customParam, binary_param);

        const nixlAgentOptionalArgs moved(std::move(assigned));
        EXPECT_EQ(moved.customParam.size(), binary_param.size());
        EXPECT_EQ(moved.customParam, binary_param);

        // Verify createXferReq and postXferReq preserve binary customParam with embedded NULs.
        mockAgentContext ctx("CustomParamAgent", nixlAgentConfig{});
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(ctx.createMockBackend(backend), NIXL_SUCCESS);

        memBuffer buf;
        const auto reg_dlist = makeRegDlist(buf);
        const auto xfer_dlist = makeXferDlist(buf);
        nixl_opt_args_t reg_args = makeBackendOptArgs(backend);
        ASSERT_EQ(ctx.agent().registerMem(reg_dlist, &reg_args), NIXL_SUCCESS);

        nixl_blob_t prep_param_seen;
        nixl_blob_t post_param_seen;
        const std::string post_binary_param("\xff\x00post\x00\x42", 8);

        EXPECT_CALL(ctx.engine(), prepXfer)
            .WillOnce([&prep_param_seen](const nixl_xfer_op_t &,
                                         const nixl_meta_dlist_t &,
                                         const nixl_meta_dlist_t &,
                                         const std::string &,
                                         nixlBackendReqH *&,
                                         const nixl_opt_b_args_t *opt_args) {
                if (opt_args != nullptr) {
                    prep_param_seen = opt_args->customParam;
                }
                return NIXL_SUCCESS;
            });
        EXPECT_CALL(ctx.engine(), postXfer)
            .WillOnce([&post_param_seen](const nixl_xfer_op_t &,
                                         const nixl_meta_dlist_t &,
                                         const nixl_meta_dlist_t &,
                                         const std::string &,
                                         nixlBackendReqH *&,
                                         const nixl_opt_b_args_t *opt_args) {
                if (opt_args != nullptr) {
                    post_param_seen = opt_args->customParam;
                }
                return NIXL_SUCCESS;
            });

        nixl_opt_args_t create_args = makeBackendOptArgs(backend);
        create_args.customParam = binary_param;
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(ctx.agent().createXferReq(
                      NIXL_WRITE, xfer_dlist, xfer_dlist, ctx.name(), req, &create_args),
                  NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);
        EXPECT_EQ(prep_param_seen, binary_param);

        nixl_opt_args_t post_args;
        post_args.customParam = post_binary_param;
        ASSERT_EQ(ctx.agent().postXferReq(req, &post_args), NIXL_SUCCESS);
        EXPECT_EQ(post_param_seen, post_binary_param);

        EXPECT_EQ(ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(agentLifecycleTest, CreateAndDestroyWithoutProgOrListenThread) {
        nixlAgentConfig cfg;
        cfg.useProgThread = false;
        cfg.useListenThread = false;

        for (int i = 0; i < 3; ++i) {
            nixlAgent agent("MinimalLifecycleAgent_" + std::to_string(i), cfg);
            std::vector<nixl_backend_t> plugins;
            EXPECT_EQ(agent.getAvailPlugins(plugins), NIXL_SUCCESS);
        }
    }

    TEST_F(agentLifecycleTest, InvalidOperationsAndZeroPortWithListenerDisabled) {
        nixlAgentConfig cfg;
        cfg.useProgThread = false;
        cfg.useListenThread = false;
        cfg.listenPort = 0;

        nixlAgent agent("EdgeCaseAgent", cfg);

        // Exporting metadata without any remote-capable backend returns invalid param.
        nixl_blob_t local_md;
        EXPECT_EQ(agent.getLocalMD(local_md), NIXL_ERR_INVALID_PARAM);

        // Null backend/request handles are rejected cleanly.
        nixl_mem_list_t mems;
        nixl_b_params_t params;
        EXPECT_EQ(agent.getBackendParams(nullptr, mems, params), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(agent.postXferReq(nullptr), NIXL_ERR_INVALID_PARAM);

        // Deregistering unregistered memory and invalidating self or unknown peers fail cleanly.
        memBuffer unregistered_buf;
        const auto reg_dlist = makeRegDlist(unregistered_buf);
        EXPECT_EQ(agent.deregisterMem(reg_dlist), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(agent.invalidateRemoteMD("EdgeCaseAgent"), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(agent.invalidateRemoteMD("NonExistentPeer"), NIXL_ERR_NOT_FOUND);
    }

    TEST_F(agentLifecycleTest, EmptyAgentNameThrowsAndUnusualNamesRoundTrip) {
        EXPECT_THROW((void)nixlAgent("", nixlAgentConfig{}), std::invalid_argument);

        const std::vector<std::string> unusual_names = {
            "a",
            "agent with spaces",
            "node-01.cluster:8888/rank_0",
            "1234567890",
            std::string(512, 'x'),
        };

        mockAgentContext receiver("UnusualNameReceiver", nixlAgentConfig{});
        nixlBackendH *receiver_backend = nullptr;
        ASSERT_EQ(receiver.createMockBackend(receiver_backend), NIXL_SUCCESS);

        for (const auto &unusual_name : unusual_names) {
            mockAgentContext sender(unusual_name, nixlAgentConfig{});
            nixlBackendH *sender_backend = nullptr;
            ASSERT_EQ(sender.createMockBackend(sender_backend), NIXL_SUCCESS);

            memBuffer buf;
            const auto reg_dlist = makeRegDlist(buf);
            const auto extra_params = makeBackendOptArgs(sender_backend);
            ASSERT_EQ(sender.agent().registerMem(reg_dlist, &extra_params), NIXL_SUCCESS);

            nixl_blob_t md;
            ASSERT_EQ(sender.agent().getLocalMD(md), NIXL_SUCCESS);

            std::string loaded_name;
            ASSERT_EQ(receiver.agent().loadRemoteMD(md, loaded_name), NIXL_SUCCESS);
            EXPECT_EQ(loaded_name, unusual_name);
            EXPECT_EQ(receiver.agent().invalidateRemoteMD(loaded_name), NIXL_SUCCESS);
        }
    }

    TEST_F(agentLifecycleTest, DuplicateBackendCreationReturnsError) {
        mockAgentContext ctx("DuplicateBackendAgent", nixlAgentConfig{});

        nixlBackendH *first_backend = nullptr;
        ASSERT_EQ(ctx.createMockBackend(first_backend), NIXL_SUCCESS);
        ASSERT_NE(first_backend, nullptr);

        nixlBackendH *second_backend = nullptr;
        EXPECT_EQ(ctx.createMockBackend(second_backend), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(second_backend, nullptr);

        nixl_mem_list_t mems;
        nixl_b_params_t params;
        EXPECT_EQ(ctx.agent().getBackendParams(first_backend, mems, params), NIXL_SUCCESS);
        EXPECT_FALSE(mems.empty());
    }

    TEST_F(agentLifecycleTest, CleanTeardownWithRegisteredMemoryAndLoadedRemoteMD) {
        constexpr size_t local_buf_count = 3;
        constexpr size_t remote_buf_count = 2;

        std::vector<memBuffer> local_bufs(local_buf_count);
        std::vector<memBuffer> remote_bufs(remote_buf_count);
        const nixl_blob_t remote_md = buildRemotePeerMD("TeardownRemotePeer", remote_bufs);

        mockAgentContext ctx("TeardownLocalAgent", nixlAgentConfig{});
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(ctx.createMockBackend(backend), NIXL_SUCCESS);

        nixl_reg_dlist_t local_reg_dlist(DRAM_SEG);
        for (const auto &buf : local_bufs) {
            local_reg_dlist.addDesc(buf.desc());
        }
        const auto extra_params = makeBackendOptArgs(backend);
        ASSERT_EQ(ctx.agent().registerMem(local_reg_dlist, &extra_params), NIXL_SUCCESS);

        std::string remote_name;
        ASSERT_EQ(ctx.agent().loadRemoteMD(remote_md, remote_name), NIXL_SUCCESS);
        ASSERT_EQ(remote_name, "TeardownRemotePeer");

        // Destroying nixlAgent without explicit deregisterMem/invalidateRemoteMD must
        // cleanly deregister all local descriptors and unload both self-local and remote MDs.
        EXPECT_CALL(ctx.engine(), deregisterMem(testing::_))
            .Times(static_cast<int>(local_buf_count));
        EXPECT_CALL(ctx.engine(), unloadMD(testing::_))
            .Times(static_cast<int>(local_buf_count + remote_buf_count));

        ctx.resetAgent();
    }

    TEST_F(agentLifecycleTest, SingleThreadedSyncModeNoneFullLifecycle) {
        nixlAgentConfig cfg;
        cfg.useProgThread = false;
        cfg.useListenThread = false;
        cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE;

        std::vector<memBuffer> remote_bufs(1);
        const nixl_blob_t remote_md = buildRemotePeerMD(
            "SyncNoneRemotePeer", remote_bufs, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE);

        mockAgentContext ctx("SyncNoneLocalAgent", cfg);
        ctx.configureAsyncXferDefaults();
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(ctx.createMockBackend(backend), NIXL_SUCCESS);

        memBuffer local_buf;
        const auto reg_dlist = makeRegDlist(local_buf);
        const auto extra_params = makeBackendOptArgs(backend);
        ASSERT_EQ(ctx.agent().registerMem(reg_dlist, &extra_params), NIXL_SUCCESS);

        nixl_blob_t local_md;
        ASSERT_EQ(ctx.agent().getLocalMD(local_md), NIXL_SUCCESS);
        EXPECT_FALSE(local_md.empty());

        std::string loaded_name;
        ASSERT_EQ(ctx.agent().loadRemoteMD(remote_md, loaded_name), NIXL_SUCCESS);
        EXPECT_EQ(loaded_name, "SyncNoneRemotePeer");

        const auto local_xfer = makeXferDlist(local_buf);
        const auto remote_xfer = makeXferDlist(remote_bufs[0]);
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(ctx.agent().createXferReq(
                      NIXL_WRITE, local_xfer, remote_xfer, loaded_name, req, &extra_params),
                  NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);
        ASSERT_EQ(ctx.agent().postXferReq(req), NIXL_IN_PROG);
        ASSERT_EQ(ctx.agent().getXferStatus(req), NIXL_SUCCESS);
        ASSERT_EQ(ctx.agent().releaseXferReq(req), NIXL_SUCCESS);

        ASSERT_EQ(ctx.agent().invalidateRemoteMD(loaded_name), NIXL_SUCCESS);
        ASSERT_EQ(ctx.agent().deregisterMem(reg_dlist, &extra_params), NIXL_SUCCESS);
    }

    // -------------------------------------------------------------------------
    // 3. Concurrent nixl_thread_sync_t stress tests
    // -------------------------------------------------------------------------

    class agentThreadSyncTest : public testing::TestWithParam<nixl_thread_sync_t> {
    protected:
        void
        SetUp() override {
            env_.unsetVar("NIXL_ETCD_ENDPOINTS");
            env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
            env_.unsetVar("NIXL_TELEMETRY_ENABLE");
            env_.addVar("NIXL_TRACE_BACKENDS", "");

            nixlAgentConfig cfg;
            cfg.useProgThread = false;
            cfg.useListenThread = false;
            cfg.syncMode = GetParam();

            ctx_ = std::make_unique<mockAgentContext>("SyncTestAgent", cfg);
            ctx_->configureAsyncXferDefaults();
            ASSERT_EQ(ctx_->createMockBackend(backend_), NIXL_SUCCESS);
            ASSERT_NE(backend_, nullptr);
            extraParams_ = makeBackendOptArgs(backend_);
        }

        void
        TearDown() override {
            ctx_.reset();
        }

        ScopedEnv env_;
        std::unique_ptr<mockAgentContext> ctx_;
        nixlBackendH *backend_ = nullptr;
        nixl_opt_args_t extraParams_;
    };

    TEST_P(agentThreadSyncTest, ConcurrentRegisterAndDeregisterMem) {
        std::vector<memBuffer> thread_bufs(sync_num_threads);
        std::latch start_gate(static_cast<std::ptrdiff_t>(sync_num_threads));
        std::vector<std::thread> workers;
        workers.reserve(sync_num_threads);

        for (size_t t = 0; t < sync_num_threads; ++t) {
            workers.emplace_back([&, t]() {
                const auto reg_dlist = makeRegDlist(thread_bufs[t]);
                start_gate.arrive_and_wait();
                for (size_t i = 0; i < sync_iterations; ++i) {
                    EXPECT_EQ(ctx_->agent().registerMem(reg_dlist, &extraParams_), NIXL_SUCCESS);
                    EXPECT_EQ(ctx_->agent().deregisterMem(reg_dlist, &extraParams_), NIXL_SUCCESS);
                }
            });
        }

        for (auto &worker : workers) {
            worker.join();
        }
    }

    TEST_P(agentThreadSyncTest, ConcurrentMetadataOperations) {
        std::vector<std::vector<memBuffer>> peer_bufs(sync_num_threads);
        std::vector<std::string> peer_names(sync_num_threads);
        std::vector<nixl_blob_t> peer_mds(sync_num_threads);

        for (size_t t = 0; t < sync_num_threads; ++t) {
            peer_bufs[t].emplace_back();
            peer_names[t] = "SyncMetaPeer_" + std::to_string(t);
            peer_mds[t] = buildRemotePeerMD(peer_names[t], peer_bufs[t]);
        }

        std::latch start_gate(static_cast<std::ptrdiff_t>(sync_num_threads));
        std::vector<std::thread> workers;
        workers.reserve(sync_num_threads);

        for (size_t t = 0; t < sync_num_threads; ++t) {
            workers.emplace_back([&, t]() {
                start_gate.arrive_and_wait();
                for (size_t i = 0; i < sync_iterations; ++i) {
                    nixl_blob_t local_md;
                    EXPECT_EQ(ctx_->agent().getLocalMD(local_md), NIXL_SUCCESS);
                    EXPECT_FALSE(local_md.empty());

                    std::string loaded_name;
                    EXPECT_EQ(ctx_->agent().loadRemoteMD(peer_mds[t], loaded_name), NIXL_SUCCESS);
                    EXPECT_EQ(loaded_name, peer_names[t]);

                    EXPECT_EQ(ctx_->agent().invalidateRemoteMD(peer_names[t]), NIXL_SUCCESS);
                }
            });
        }

        for (auto &worker : workers) {
            worker.join();
        }
    }

    TEST_P(agentThreadSyncTest, ConcurrentTransferLifecycle) {
        std::vector<memBuffer> local_bufs(sync_num_threads);
        std::vector<memBuffer> remote_bufs(sync_num_threads);

        nixl_reg_dlist_t local_reg(DRAM_SEG);
        for (const auto &buf : local_bufs) {
            local_reg.addDesc(buf.desc());
        }
        ASSERT_EQ(ctx_->agent().registerMem(local_reg, &extraParams_), NIXL_SUCCESS);

        const nixl_blob_t remote_md = buildRemotePeerMD("SyncXferPeer", remote_bufs);
        std::string remote_name;
        ASSERT_EQ(ctx_->agent().loadRemoteMD(remote_md, remote_name), NIXL_SUCCESS);
        ASSERT_EQ(remote_name, "SyncXferPeer");

        std::latch start_gate(static_cast<std::ptrdiff_t>(sync_num_threads));
        std::vector<std::thread> workers;
        workers.reserve(sync_num_threads);

        for (size_t t = 0; t < sync_num_threads; ++t) {
            workers.emplace_back([&, t]() {
                const auto local_dlist = makeXferDlist(local_bufs[t]);
                const auto remote_dlist = makeXferDlist(remote_bufs[t]);
                start_gate.arrive_and_wait();
                for (size_t i = 0; i < sync_iterations; ++i) {
                    const nixl_xfer_op_t op = ((i % 2) == 0) ? NIXL_WRITE : NIXL_READ;
                    nixlXferReqH *req = nullptr;
                    ASSERT_EQ(ctx_->agent().createXferReq(
                                  op, local_dlist, remote_dlist, remote_name, req, &extraParams_),
                              NIXL_SUCCESS);
                    ASSERT_NE(req, nullptr);
                    EXPECT_EQ(ctx_->agent().postXferReq(req), NIXL_IN_PROG);
                    EXPECT_EQ(ctx_->agent().getXferStatus(req), NIXL_SUCCESS);
                    EXPECT_EQ(ctx_->agent().releaseXferReq(req), NIXL_SUCCESS);
                }
            });
        }

        for (auto &worker : workers) {
            worker.join();
        }

        EXPECT_EQ(ctx_->agent().invalidateRemoteMD(remote_name), NIXL_SUCCESS);
        EXPECT_EQ(ctx_->agent().deregisterMem(local_reg, &extraParams_), NIXL_SUCCESS);
    }

    TEST_P(agentThreadSyncTest, ConcurrentMixedMemMetadataAndTransfers) {
        constexpr size_t xfer_threads = 2;
        std::vector<memBuffer> stable_local_bufs(xfer_threads);
        std::vector<memBuffer> stable_remote_bufs(xfer_threads);
        memBuffer scratch_local_buf;
        std::vector<memBuffer> churn_remote_bufs(1);

        nixl_reg_dlist_t stable_reg(DRAM_SEG);
        for (const auto &buf : stable_local_bufs) {
            stable_reg.addDesc(buf.desc());
        }
        ASSERT_EQ(ctx_->agent().registerMem(stable_reg, &extraParams_), NIXL_SUCCESS);

        const nixl_blob_t stable_remote_md =
            buildRemotePeerMD("StableSyncPeer", stable_remote_bufs);
        std::string stable_remote_name;
        ASSERT_EQ(ctx_->agent().loadRemoteMD(stable_remote_md, stable_remote_name), NIXL_SUCCESS);
        ASSERT_EQ(stable_remote_name, "StableSyncPeer");

        const nixl_blob_t churn_remote_md = buildRemotePeerMD("ChurnSyncPeer", churn_remote_bufs);

        std::latch start_gate(static_cast<std::ptrdiff_t>(sync_num_threads));
        std::vector<std::thread> workers;
        workers.reserve(sync_num_threads);

        // Two threads exercise shared-lock transfer paths continuously.
        for (size_t t = 0; t < xfer_threads; ++t) {
            workers.emplace_back([&, t]() {
                const auto local_dlist = makeXferDlist(stable_local_bufs[t]);
                const auto remote_dlist = makeXferDlist(stable_remote_bufs[t]);
                start_gate.arrive_and_wait();
                for (size_t i = 0; i < sync_iterations; ++i) {
                    const nixl_xfer_op_t op = ((i % 2) == 0) ? NIXL_WRITE : NIXL_READ;
                    nixlXferReqH *req = nullptr;
                    ASSERT_EQ(
                        ctx_->agent().createXferReq(
                            op, local_dlist, remote_dlist, stable_remote_name, req, &extraParams_),
                        NIXL_SUCCESS);
                    ASSERT_NE(req, nullptr);
                    EXPECT_EQ(ctx_->agent().postXferReq(req), NIXL_IN_PROG);
                    EXPECT_EQ(ctx_->agent().getXferStatus(req), NIXL_SUCCESS);
                    EXPECT_EQ(ctx_->agent().releaseXferReq(req), NIXL_SUCCESS);
                }
            });
        }

        // One thread exercises exclusive-lock memory registration/deregistration.
        workers.emplace_back([&]() {
            const auto scratch_reg = makeRegDlist(scratch_local_buf);
            start_gate.arrive_and_wait();
            for (size_t i = 0; i < sync_iterations; ++i) {
                EXPECT_EQ(ctx_->agent().registerMem(scratch_reg, &extraParams_), NIXL_SUCCESS);
                EXPECT_EQ(ctx_->agent().deregisterMem(scratch_reg, &extraParams_), NIXL_SUCCESS);
            }
        });

        // One thread exercises exclusive-lock metadata export/load/invalidate.
        workers.emplace_back([&]() {
            start_gate.arrive_and_wait();
            for (size_t i = 0; i < sync_iterations; ++i) {
                nixl_blob_t local_md;
                EXPECT_EQ(ctx_->agent().getLocalMD(local_md), NIXL_SUCCESS);
                EXPECT_FALSE(local_md.empty());

                std::string loaded_name;
                EXPECT_EQ(ctx_->agent().loadRemoteMD(churn_remote_md, loaded_name), NIXL_SUCCESS);
                EXPECT_EQ(loaded_name, "ChurnSyncPeer");

                EXPECT_EQ(ctx_->agent().invalidateRemoteMD("ChurnSyncPeer"), NIXL_SUCCESS);
            }
        });

        for (auto &worker : workers) {
            worker.join();
        }

        EXPECT_EQ(ctx_->agent().invalidateRemoteMD(stable_remote_name), NIXL_SUCCESS);
        EXPECT_EQ(ctx_->agent().deregisterMem(stable_reg, &extraParams_), NIXL_SUCCESS);
    }

    INSTANTIATE_TEST_SUITE_P(SyncModes,
                             agentThreadSyncTest,
                             testing::Values(nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT,
                                             nixl_thread_sync_t::NIXL_THREAD_SYNC_RW),
                             syncModeParamName);

} // namespace cpu_suite
} // namespace gtest
