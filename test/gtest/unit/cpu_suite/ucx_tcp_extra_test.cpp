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

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common.h"
#include "common/hw_info.h"
#include "nixl.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        constexpr auto kPollDeadline = std::chrono::seconds(30);
        constexpr size_t kDefaultBufLen = 4096;

        [[nodiscard]] std::string
        cpuLoopbackTls(bool include_self) {
            const bool has_nvidia_gpu = nixl::hwInfo::instance().numNvidiaGpus > 0;
            if (include_self) {
                return has_nvidia_gpu ? "tcp,self,cuda_copy" : "tcp,self";
            }
            return has_nvidia_gpu ? "tcp,cuda_copy" : "tcp";
        }

        class dramBuffer {
        public:
            explicit dramBuffer(size_t len = kDefaultBufLen, uint8_t fill = 0, uint64_t dev_id = 0)
                : buf_(len, fill),
                  desc_(reinterpret_cast<uintptr_t>(buf_.data()), buf_.size(), dev_id) {}

            dramBuffer(const dramBuffer &) = delete;
            dramBuffer &
            operator=(const dramBuffer &) = delete;
            dramBuffer(dramBuffer &&) noexcept = default;
            dramBuffer &
            operator=(dramBuffer &&) noexcept = default;

            void
            fillPattern(uint8_t base) {
                for (size_t i = 0; i < buf_.size(); ++i) {
                    buf_[i] = static_cast<uint8_t>((base + i * 131U) & 0xFFU);
                }
            }

            void
            clear() {
                std::fill(buf_.begin(), buf_.end(), 0);
            }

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
                return buf_.size();
            }

            [[nodiscard]] const std::vector<uint8_t> &
            bytes() const noexcept {
                return buf_;
            }

        private:
            std::vector<uint8_t> buf_;
            nixlBlobDesc desc_;
        };

        [[nodiscard]] nixl_reg_dlist_t
        makeRegDlist(const dramBuffer &buf) {
            nixl_reg_dlist_t dlist(DRAM_SEG);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        [[nodiscard]] nixl_xfer_dlist_t
        makeXferDlist(const dramBuffer &buf) {
            nixl_xfer_dlist_t dlist(DRAM_SEG);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        [[nodiscard]] nixl_opt_args_t
        makeBackendArgs(nixlBackendH *backend) {
            nixl_opt_args_t args;
            if (backend != nullptr) {
                args.backends.push_back(backend);
            }
            return args;
        }

        [[nodiscard]] nixlAgentConfig
        makeAgentConfig(bool use_prog_thread = false) {
            nixlAgentConfig cfg;
            cfg.useProgThread = use_prog_thread;
            cfg.useListenThread = false;
            cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE;
            return cfg;
        }

        [[nodiscard]] bool
        hasUcxPlugin() {
            nixlAgent probe("UcxProbeAgent", makeAgentConfig());
            std::vector<nixl_backend_t> plugins;
            if (probe.getAvailPlugins(plugins) != NIXL_SUCCESS) {
                return false;
            }
            return std::find(plugins.begin(), plugins.end(), "UCX") != plugins.end();
        }

        [[nodiscard]] nixl_status_t
        pollTransferWithTargetProgress(nixlAgent &initiator,
                                       nixlXferReqH *req,
                                       nixlAgent &target,
                                       nixl_notifs_t &collected_notifs) {
            const auto deadline = std::chrono::steady_clock::now() + kPollDeadline;
            nixl_status_t status = initiator.getXferStatus(req);
            while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
                EXPECT_EQ(target.getNotifs(collected_notifs), NIXL_SUCCESS);
                status = initiator.getXferStatus(req);
                if (status == NIXL_IN_PROG) {
                    std::this_thread::yield();
                }
            }
            return status;
        }

        [[nodiscard]] bool
        waitForNotif(nixlAgent &receiver,
                     nixlAgent &sender,
                     const std::string &sender_name,
                     const std::string &expected_msg,
                     nixl_notifs_t &notifs) {
            const auto has_expected = [&]() {
                const auto it = notifs.find(sender_name);
                if (it == notifs.end()) {
                    return false;
                }
                return std::find(it->second.begin(), it->second.end(), expected_msg) !=
                    it->second.end();
            };

            const auto deadline = std::chrono::steady_clock::now() + kPollDeadline;
            nixl_notifs_t sender_notifs;
            while (!has_expected() && (std::chrono::steady_clock::now() < deadline)) {
                EXPECT_EQ(sender.getNotifs(sender_notifs), NIXL_SUCCESS);
                EXPECT_EQ(receiver.getNotifs(notifs), NIXL_SUCCESS);
                if (!has_expected()) {
                    std::this_thread::yield();
                }
            }
            return has_expected();
        }

        class ucxTcpExtraTest : public testing::Test {
        protected:
            void
            SetUp() override {
                env_.unsetVar("NIXL_ETCD_ENDPOINTS");
                env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
                env_.unsetVar("NIXL_TELEMETRY_ENABLE");
                env_.addVar("NIXL_TRACE_BACKENDS", "");
                env_.unsetVar("NIXL_UCX_TLS");
                env_.unsetVar("NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE");
                env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "n");
                env_.addVar("UCX_TLS", cpuLoopbackTls(/*include_self=*/true));

                if (!hasUcxPlugin()) {
                    GTEST_SKIP() << "UCX plugin is not available";
                }
            }

            ScopedEnv env_;
        };

        class ucxMultiWorkerTest : public ucxTcpExtraTest,
                                   public testing::WithParamInterface<size_t> {};

    } // namespace

    // -------------------------------------------------------------------------
    // 1. Plugin defaults and capabilities
    // -------------------------------------------------------------------------

    TEST_F(ucxTcpExtraTest, PluginParamsAndCapabilitiesMatchUcxDefaults) {
        nixlAgent agent("UcxDefaultsAgent", makeAgentConfig());

        nixl_mem_list_t plugin_mems;
        nixl_b_params_t plugin_params;
        ASSERT_EQ(agent.getPluginParams("UCX", plugin_mems, plugin_params), NIXL_SUCCESS);
        EXPECT_NE(std::find(plugin_mems.begin(), plugin_mems.end(), DRAM_SEG), plugin_mems.end());
        EXPECT_NE(std::find(plugin_mems.begin(), plugin_mems.end(), VRAM_SEG), plugin_mems.end());
        EXPECT_EQ(plugin_params["num_workers"], "1");
        EXPECT_EQ(plugin_params["ucx_error_handling_mode"], "peer");
        EXPECT_EQ(plugin_params["ucx_vram_memtype_hint"], "auto");

        nixlBackendH *backend = nullptr;
        ASSERT_EQ(agent.createBackend("UCX", {}, backend), NIXL_SUCCESS);
        ASSERT_NE(backend, nullptr);

        const auto caps = agent.getBackendCapabilities(backend);
        EXPECT_EQ(caps & nixl_backend_capability_t::REMOTE, nixl_backend_capability_t::REMOTE);
        EXPECT_EQ(caps & nixl_backend_capability_t::LOCAL, nixl_backend_capability_t::LOCAL);
        EXPECT_EQ(caps & nixl_backend_capability_t::NOTIF, nixl_backend_capability_t::NOTIF);
        EXPECT_EQ(caps & nixl_backend_capability_t::TRACE_CONTEXT,
                  nixl_backend_capability_t::TRACE_CONTEXT);
        EXPECT_EQ(caps & nixl_backend_capability_t::XFER_CANCEL, nixl_backend_capability_t::NONE);
    }

    // -------------------------------------------------------------------------
    // 2. Multi-worker configuration (num_workers > 1)
    // -------------------------------------------------------------------------

    TEST_P(ucxMultiWorkerTest, DramWriteReadAndNotifRoundTrip) {
        const size_t num_workers = GetParam();
        const nixl_b_params_t init_params{{"num_workers", std::to_string(num_workers)}};

        nixlAgent initiator("UcxMultiInit_" + std::to_string(num_workers), makeAgentConfig());
        nixlAgent target("UcxMultiTarget_" + std::to_string(num_workers), makeAgentConfig());

        nixlBackendH *init_backend = nullptr;
        nixlBackendH *target_backend = nullptr;
        ASSERT_EQ(initiator.createBackend("UCX", init_params, init_backend), NIXL_SUCCESS);
        ASSERT_EQ(target.createBackend("UCX", init_params, target_backend), NIXL_SUCCESS);

        nixl_mem_list_t mems;
        nixl_b_params_t reported_params;
        ASSERT_EQ(initiator.getBackendParams(init_backend, mems, reported_params), NIXL_SUCCESS);
        EXPECT_EQ(reported_params["num_workers"], std::to_string(num_workers));

        dramBuffer src_buf(kDefaultBufLen);
        dramBuffer dst_buf(kDefaultBufLen);
        dramBuffer readback_buf(kDefaultBufLen);

        nixl_reg_dlist_t init_reg(DRAM_SEG);
        init_reg.addDesc(src_buf.desc());
        init_reg.addDesc(readback_buf.desc());
        const auto target_reg = makeRegDlist(dst_buf);

        const auto init_opt = makeBackendArgs(init_backend);
        const auto target_opt = makeBackendArgs(target_backend);
        ASSERT_EQ(initiator.registerMem(init_reg, &init_opt), NIXL_SUCCESS);
        ASSERT_EQ(target.registerMem(target_reg, &target_opt), NIXL_SUCCESS);

        nixl_blob_t target_md;
        std::string target_name;
        ASSERT_EQ(target.getLocalMD(target_md), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteMD(target_md, target_name), NIXL_SUCCESS);
        ASSERT_EQ(target_name, "UcxMultiTarget_" + std::to_string(num_workers));

        const auto src_xfer = makeXferDlist(src_buf);
        const auto dst_xfer = makeXferDlist(dst_buf);
        const auto readback_xfer = makeXferDlist(readback_buf);

        // Exercise each shared worker explicitly via worker_id=<w>.
        for (size_t w = 0; w < num_workers; ++w) {
            src_buf.fillPattern(static_cast<uint8_t>(0x10U + w * 17U));
            dst_buf.clear();
            readback_buf.clear();

            nixl_opt_args_t write_args = makeBackendArgs(init_backend);
            write_args.customParam = "worker_id=" + std::to_string(w);
            write_args.hasNotif = true;
            write_args.notifMsg = "multi-worker-write-" + std::to_string(w);

            nixlXferReqH *write_req = nullptr;
            ASSERT_EQ(initiator.createXferReq(
                          NIXL_WRITE, src_xfer, dst_xfer, target_name, write_req, &write_args),
                      NIXL_SUCCESS);
            ASSERT_NE(write_req, nullptr);

            nixl_status_t status = initiator.postXferReq(write_req);
            ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
            nixl_notifs_t target_notifs;
            if (status == NIXL_IN_PROG) {
                status =
                    pollTransferWithTargetProgress(initiator, write_req, target, target_notifs);
            }
            ASSERT_EQ(status, NIXL_SUCCESS);
            EXPECT_EQ(dst_buf.bytes(), src_buf.bytes());
            EXPECT_TRUE(waitForNotif(target,
                                     initiator,
                                     "UcxMultiInit_" + std::to_string(num_workers),
                                     write_args.notifMsg,
                                     target_notifs));
            ASSERT_EQ(initiator.releaseXferReq(write_req), NIXL_SUCCESS);

            // Read back on a rotated worker_id to verify every worker's rkey unpack.
            nixl_opt_args_t read_args = makeBackendArgs(init_backend);
            read_args.customParam = "worker_id=" + std::to_string((w + 1U) % num_workers);

            nixlXferReqH *read_req = nullptr;
            ASSERT_EQ(initiator.createXferReq(
                          NIXL_READ, readback_xfer, dst_xfer, target_name, read_req, &read_args),
                      NIXL_SUCCESS);
            ASSERT_NE(read_req, nullptr);

            status = initiator.postXferReq(read_req);
            ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
            nixl_notifs_t ignored_notifs;
            if (status == NIXL_IN_PROG) {
                status =
                    pollTransferWithTargetProgress(initiator, read_req, target, ignored_notifs);
            }
            ASSERT_EQ(status, NIXL_SUCCESS);
            EXPECT_EQ(readback_buf.bytes(), src_buf.bytes());
            ASSERT_EQ(initiator.releaseXferReq(read_req), NIXL_SUCCESS);
        }

        // Invalid or out-of-range worker_id strings fall back to a valid shared worker.
        for (const char *fallback_param : {"worker_id=999", "worker_id=not_a_number"}) {
            src_buf.fillPattern(0x7AU);
            dst_buf.clear();

            nixl_opt_args_t fallback_args = makeBackendArgs(init_backend);
            fallback_args.customParam = fallback_param;

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(initiator.createXferReq(
                          NIXL_WRITE, src_xfer, dst_xfer, target_name, req, &fallback_args),
                      NIXL_SUCCESS);
            nixl_status_t status = initiator.postXferReq(req);
            ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
            nixl_notifs_t target_notifs;
            if (status == NIXL_IN_PROG) {
                status = pollTransferWithTargetProgress(initiator, req, target, target_notifs);
            }
            ASSERT_EQ(status, NIXL_SUCCESS);
            EXPECT_EQ(dst_buf.bytes(), src_buf.bytes());
            ASSERT_EQ(initiator.releaseXferReq(req), NIXL_SUCCESS);
        }

        // Verify standalone genNotif delivery with multi-worker UCX backend.
        const std::string standalone_msg = "standalone-notif-" + std::to_string(num_workers);
        ASSERT_EQ(initiator.genNotif(target_name, standalone_msg, &init_opt), NIXL_SUCCESS);
        nixl_notifs_t standalone_notifs;
        EXPECT_TRUE(waitForNotif(target,
                                 initiator,
                                 "UcxMultiInit_" + std::to_string(num_workers),
                                 standalone_msg,
                                 standalone_notifs));

        ASSERT_EQ(initiator.invalidateRemoteMD(target_name), NIXL_SUCCESS);
        ASSERT_EQ(initiator.deregisterMem(init_reg, &init_opt), NIXL_SUCCESS);
        ASSERT_EQ(target.deregisterMem(target_reg, &target_opt), NIXL_SUCCESS);
    }

    INSTANTIATE_TEST_SUITE_P(WorkerCounts,
                             ucxMultiWorkerTest,
                             testing::Values(size_t{2}, size_t{4}),
                             [](const testing::TestParamInfo<size_t> &info) {
                                 return "Workers" + std::to_string(info.param);
                             });

    // -------------------------------------------------------------------------
    // 3. ucx_error_handling_mode parameter validation
    // -------------------------------------------------------------------------

    TEST_F(ucxTcpExtraTest, ErrorHandlingModeValidNoneAndPeerRoundTrip) {
        for (const std::string mode : {"none", "peer"}) {
            SCOPED_TRACE("ucx_error_handling_mode=" + mode);
            const nixl_b_params_t params{{"ucx_error_handling_mode", mode}};

            nixlAgent initiator("UcxErrModeInit_" + mode, makeAgentConfig());
            nixlAgent target("UcxErrModeTarget_" + mode, makeAgentConfig());
            nixlBackendH *init_backend = nullptr;
            nixlBackendH *target_backend = nullptr;
            ASSERT_EQ(initiator.createBackend("UCX", params, init_backend), NIXL_SUCCESS);
            ASSERT_EQ(target.createBackend("UCX", params, target_backend), NIXL_SUCCESS);

            nixl_mem_list_t mems;
            nixl_b_params_t reported;
            ASSERT_EQ(initiator.getBackendParams(init_backend, mems, reported), NIXL_SUCCESS);
            EXPECT_EQ(reported["ucx_error_handling_mode"], mode);

            dramBuffer src_buf(kDefaultBufLen);
            dramBuffer dst_buf(kDefaultBufLen);
            src_buf.fillPattern(0x33U);

            const auto init_reg = makeRegDlist(src_buf);
            const auto target_reg = makeRegDlist(dst_buf);
            ASSERT_EQ(initiator.registerMem(init_reg), NIXL_SUCCESS);
            ASSERT_EQ(target.registerMem(target_reg), NIXL_SUCCESS);

            nixl_blob_t target_md;
            std::string target_name;
            ASSERT_EQ(target.getLocalMD(target_md), NIXL_SUCCESS);
            ASSERT_EQ(initiator.loadRemoteMD(target_md, target_name), NIXL_SUCCESS);

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(
                initiator.createXferReq(
                    NIXL_WRITE, makeXferDlist(src_buf), makeXferDlist(dst_buf), target_name, req),
                NIXL_SUCCESS);
            nixl_status_t status = initiator.postXferReq(req);
            ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
            nixl_notifs_t notifs;
            if (status == NIXL_IN_PROG) {
                status = pollTransferWithTargetProgress(initiator, req, target, notifs);
            }
            ASSERT_EQ(status, NIXL_SUCCESS);
            EXPECT_EQ(dst_buf.bytes(), src_buf.bytes());
            ASSERT_EQ(initiator.releaseXferReq(req), NIXL_SUCCESS);
            ASSERT_EQ(initiator.invalidateRemoteMD(target_name), NIXL_SUCCESS);
        }
    }

    TEST_F(ucxTcpExtraTest, ErrorHandlingModeAndNumWorkersInvalidValuesRejected) {
        for (const std::string bad_mode : {"invalid_mode", "PEER", "None", ""}) {
            SCOPED_TRACE("bad ucx_error_handling_mode=" + bad_mode);
            nixlAgent agent("UcxBadErrModeAgent", makeAgentConfig());
            nixlBackendH *backend = nullptr;
            const nixl_b_params_t params{{"ucx_error_handling_mode", bad_mode}};
            EXPECT_EQ(agent.createBackend("UCX", params, backend), NIXL_ERR_BACKEND);
            EXPECT_EQ(backend, nullptr);
        }

        nixlAgent bad_workers_agent("UcxBadWorkersAgent", makeAgentConfig());
        nixlBackendH *backend = nullptr;
        const nixl_b_params_t bad_worker_params{{"num_workers", "not_a_number"}};
        EXPECT_EQ(bad_workers_agent.createBackend("UCX", bad_worker_params, backend),
                  NIXL_ERR_BACKEND);
        EXPECT_EQ(backend, nullptr);
    }

    // -------------------------------------------------------------------------
    // 4. device_list and NET_DEVICES validation
    // -------------------------------------------------------------------------

    TEST_F(ucxTcpExtraTest, EngineConfigNetDevicesAllSupportsPeerTransfer) {
        const nixl_b_params_t params{{"engine_config", "NET_DEVICES=all"}};

        nixlAgent initiator("UcxNetDevAllInit", makeAgentConfig());
        nixlAgent target("UcxNetDevAllTarget", makeAgentConfig());
        nixlBackendH *init_backend = nullptr;
        nixlBackendH *target_backend = nullptr;
        ASSERT_EQ(initiator.createBackend("UCX", params, init_backend), NIXL_SUCCESS);
        ASSERT_EQ(target.createBackend("UCX", params, target_backend), NIXL_SUCCESS);

        dramBuffer src_buf(kDefaultBufLen);
        dramBuffer dst_buf(kDefaultBufLen);
        src_buf.fillPattern(0x55U);

        ASSERT_EQ(initiator.registerMem(makeRegDlist(src_buf)), NIXL_SUCCESS);
        ASSERT_EQ(target.registerMem(makeRegDlist(dst_buf)), NIXL_SUCCESS);

        nixl_blob_t target_md;
        std::string target_name;
        ASSERT_EQ(target.getLocalMD(target_md), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteMD(target_md, target_name), NIXL_SUCCESS);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(initiator.createXferReq(
                      NIXL_WRITE, makeXferDlist(src_buf), makeXferDlist(dst_buf), target_name, req),
                  NIXL_SUCCESS);
        nixl_status_t status = initiator.postXferReq(req);
        ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
        nixl_notifs_t notifs;
        if (status == NIXL_IN_PROG) {
            status = pollTransferWithTargetProgress(initiator, req, target, notifs);
        }
        ASSERT_EQ(status, NIXL_SUCCESS);
        EXPECT_EQ(dst_buf.bytes(), src_buf.bytes());
        ASSERT_EQ(initiator.releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(ucxTcpExtraTest, DeviceListNonexistentDeviceFailsTcpAndIsolatesSelfLoopback) {
        // nixlUcxContext splits device_list on ", " and appends ":1" to each name before passing
        // it to UCX_NET_DEVICES. Under TCP-only (without self), a nonexistent device fails
        // ucp_init() directly with UCS_ERR_NO_DEVICE -> NIXL_ERR_BACKEND.
        if (nixl::hwInfo::instance().numNvidiaGpus == 0) {
            ScopedEnv tcp_only_env;
            tcp_only_env.addVar("UCX_TLS", cpuLoopbackTls(/*include_self=*/false));

            for (const std::string dev_list :
                 {"nonexistent_nixl_dev_xyz", "nonexistent_dev_a, nonexistent_dev_b", "all"}) {
                SCOPED_TRACE("tcp-only device_list=" + dev_list);
                nixlAgent agent("UcxBadDevTcpOnly", makeAgentConfig());
                nixlBackendH *backend = nullptr;
                const nixl_b_params_t params{{"device_list", dev_list}};
                EXPECT_EQ(agent.createBackend("UCX", params, backend), NIXL_ERR_BACKEND);
                EXPECT_EQ(backend, nullptr);
            }
        }

        // With UCX_TLS=tcp,self and ucx_error_handling_mode=none (self transport lacks a peer
        // failure handler), self transport allows context creation and same-agent loopback,
        // while cross-agent connection fails because no TCP network device matches the filter.
        for (const std::string dev_list : {"all", "nonexistent_nixl_dev_xyz"}) {
            SCOPED_TRACE("tcp+self device_list=" + dev_list);
            const nixl_b_params_t params{{"device_list", dev_list},
                                         {"ucx_error_handling_mode", "none"}};

            nixlAgent local_agent("UcxDevSelfAgent", makeAgentConfig());
            nixlAgent remote_agent("UcxDevRemoteAgent", makeAgentConfig());
            nixlBackendH *local_backend = nullptr;
            nixlBackendH *remote_backend = nullptr;
            ASSERT_EQ(local_agent.createBackend("UCX", params, local_backend), NIXL_SUCCESS);
            ASSERT_EQ(remote_agent.createBackend("UCX", params, remote_backend), NIXL_SUCCESS);

            dramBuffer src_buf(kDefaultBufLen);
            dramBuffer dst_buf(kDefaultBufLen);
            src_buf.fillPattern(0x42U);

            nixl_reg_dlist_t local_reg(DRAM_SEG);
            local_reg.addDesc(src_buf.desc());
            local_reg.addDesc(dst_buf.desc());
            ASSERT_EQ(local_agent.registerMem(local_reg), NIXL_SUCCESS);

            // Same-agent loopback succeeds via self transport.
            nixlXferReqH *self_req = nullptr;
            ASSERT_EQ(local_agent.createXferReq(NIXL_WRITE,
                                                makeXferDlist(src_buf),
                                                makeXferDlist(dst_buf),
                                                "UcxDevSelfAgent",
                                                self_req),
                      NIXL_SUCCESS);
            nixl_status_t status = local_agent.postXferReq(self_req);
            ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
            const auto deadline = std::chrono::steady_clock::now() + kPollDeadline;
            while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
                status = local_agent.getXferStatus(self_req);
                if (status == NIXL_IN_PROG) {
                    std::this_thread::yield();
                }
            }
            ASSERT_EQ(status, NIXL_SUCCESS);
            EXPECT_EQ(dst_buf.bytes(), src_buf.bytes());
            ASSERT_EQ(local_agent.releaseXferReq(self_req), NIXL_SUCCESS);

            // Cross-agent metadata load fails because no matching TCP device is available.
            dramBuffer remote_buf(kDefaultBufLen);
            ASSERT_EQ(remote_agent.registerMem(makeRegDlist(remote_buf)), NIXL_SUCCESS);
            nixl_blob_t remote_md;
            std::string loaded_name;
            ASSERT_EQ(remote_agent.getLocalMD(remote_md), NIXL_SUCCESS);
            EXPECT_EQ(local_agent.loadRemoteMD(remote_md, loaded_name), NIXL_ERR_BACKEND);
        }
    }

    // -------------------------------------------------------------------------
    // 5. estimateXferCost on UCX DRAM transfers
    // -------------------------------------------------------------------------

    TEST_F(ucxTcpExtraTest, EstimateXferCostReturnsAnalyticalBackendDuration) {
        constexpr size_t kSmallLen = 64;
        constexpr size_t kLargeLen = 1024 * 1024;
        constexpr size_t kChunkLen = 4096;
        constexpr size_t kChunkCount = 4;

        nixlAgent initiator("UcxCostInit", makeAgentConfig());
        nixlAgent target("UcxCostTarget", makeAgentConfig());
        nixlBackendH *init_backend = nullptr;
        nixlBackendH *target_backend = nullptr;
        ASSERT_EQ(initiator.createBackend("UCX", {}, init_backend), NIXL_SUCCESS);
        ASSERT_EQ(target.createBackend("UCX", {}, target_backend), NIXL_SUCCESS);

        dramBuffer src_buf(kLargeLen);
        dramBuffer dst_buf(kLargeLen);
        ASSERT_EQ(initiator.registerMem(makeRegDlist(src_buf)), NIXL_SUCCESS);
        ASSERT_EQ(target.registerMem(makeRegDlist(dst_buf)), NIXL_SUCCESS);

        nixl_blob_t target_md;
        std::string target_name;
        ASSERT_EQ(target.getLocalMD(target_md), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteMD(target_md, target_name), NIXL_SUCCESS);

        // Small single-descriptor request.
        nixl_xfer_dlist_t small_local(DRAM_SEG);
        nixl_xfer_dlist_t small_remote(DRAM_SEG);
        small_local.addDesc(nixlBasicDesc(src_buf.addr(), kSmallLen, 0));
        small_remote.addDesc(nixlBasicDesc(dst_buf.addr(), kSmallLen, 0));

        nixlXferReqH *small_req = nullptr;
        ASSERT_EQ(
            initiator.createXferReq(NIXL_WRITE, small_local, small_remote, target_name, small_req),
            NIXL_SUCCESS);

        std::chrono::microseconds small_duration(-1);
        std::chrono::microseconds small_margin(-1);
        nixl_cost_t small_method = nixl_cost_t::ANALYTICAL_BACKEND;
        ASSERT_EQ(initiator.estimateXferCost(small_req, small_duration, small_margin, small_method),
                  NIXL_SUCCESS);
        EXPECT_EQ(small_method, nixl_cost_t::ANALYTICAL_BACKEND);
        EXPECT_GE(small_duration.count(), 0);
        EXPECT_EQ(small_margin, std::chrono::microseconds(0));

        // Large single-descriptor request.
        nixlXferReqH *large_req = nullptr;
        ASSERT_EQ(
            initiator.createXferReq(
                NIXL_READ, makeXferDlist(src_buf), makeXferDlist(dst_buf), target_name, large_req),
            NIXL_SUCCESS);

        std::chrono::microseconds large_duration(-1);
        std::chrono::microseconds large_margin(-1);
        nixl_cost_t large_method = nixl_cost_t::ANALYTICAL_BACKEND;
        ASSERT_EQ(initiator.estimateXferCost(large_req, large_duration, large_margin, large_method),
                  NIXL_SUCCESS);
        EXPECT_EQ(large_method, nixl_cost_t::ANALYTICAL_BACKEND);
        EXPECT_GE(large_duration.count(), 0);
        EXPECT_EQ(large_margin, std::chrono::microseconds(0));
        EXPECT_GE(large_duration, small_duration);

        // Multi-descriptor request (non-contiguous chunks so descriptors are not merged).
        nixl_xfer_dlist_t multi_local(DRAM_SEG);
        nixl_xfer_dlist_t multi_remote(DRAM_SEG);
        for (size_t i = 0; i < kChunkCount; ++i) {
            const size_t offset = i * (2 * kChunkLen);
            multi_local.addDesc(nixlBasicDesc(src_buf.addr() + offset, kChunkLen, 0));
            multi_remote.addDesc(nixlBasicDesc(dst_buf.addr() + offset, kChunkLen, 0));
        }

        nixlXferReqH *multi_req = nullptr;
        ASSERT_EQ(
            initiator.createXferReq(NIXL_WRITE, multi_local, multi_remote, target_name, multi_req),
            NIXL_SUCCESS);
        std::chrono::microseconds multi_duration(-1);
        std::chrono::microseconds multi_margin(-1);
        nixl_cost_t multi_method = nixl_cost_t::ANALYTICAL_BACKEND;
        ASSERT_EQ(initiator.estimateXferCost(multi_req, multi_duration, multi_margin, multi_method),
                  NIXL_SUCCESS);
        EXPECT_EQ(multi_method, nixl_cost_t::ANALYTICAL_BACKEND);
        EXPECT_GE(multi_duration.count(), 0);
        EXPECT_EQ(multi_margin, std::chrono::microseconds(0));

        // After invalidating the remote peer, estimateXferCost rejects the stale handle.
        ASSERT_EQ(initiator.invalidateRemoteMD(target_name), NIXL_SUCCESS);
        EXPECT_EQ(initiator.estimateXferCost(small_req, small_duration, small_margin, small_method),
                  NIXL_ERR_NOT_FOUND);

        ASSERT_EQ(initiator.releaseXferReq(small_req), NIXL_SUCCESS);
        ASSERT_EQ(initiator.releaseXferReq(large_req), NIXL_SUCCESS);
        ASSERT_EQ(initiator.releaseXferReq(multi_req), NIXL_SUCCESS);
    }

    // -------------------------------------------------------------------------
    // 6. Cancellation, releaseXferReq cleanup, repost, and error paths
    // -------------------------------------------------------------------------

    TEST_F(ucxTcpExtraTest, CancelReleaseAndRepostLifecycle) {
        nixlAgent initiator("UcxLifecycleInit", makeAgentConfig());
        nixlAgent target("UcxLifecycleTarget", makeAgentConfig());
        nixlBackendH *init_backend = nullptr;
        nixlBackendH *target_backend = nullptr;
        ASSERT_EQ(initiator.createBackend("UCX", {}, init_backend), NIXL_SUCCESS);
        ASSERT_EQ(target.createBackend("UCX", {}, target_backend), NIXL_SUCCESS);

        dramBuffer src_buf(2 * kDefaultBufLen);
        dramBuffer dst_buf(2 * kDefaultBufLen);
        ASSERT_EQ(initiator.registerMem(makeRegDlist(src_buf)), NIXL_SUCCESS);
        ASSERT_EQ(target.registerMem(makeRegDlist(dst_buf)), NIXL_SUCCESS);

        nixl_blob_t target_md;
        std::string target_name;
        ASSERT_EQ(target.getLocalMD(target_md), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteMD(target_md, target_name), NIXL_SUCCESS);

        const auto src_xfer = makeXferDlist(src_buf);
        const auto dst_xfer = makeXferDlist(dst_buf);

        // 1. Prepared but never-posted request: cancel is a safe no-op and release succeeds.
        nixlXferReqH *unposted_req = nullptr;
        ASSERT_EQ(
            initiator.createXferReq(NIXL_WRITE, src_xfer, dst_xfer, target_name, unposted_req),
            NIXL_SUCCESS);
        ASSERT_NE(unposted_req, nullptr);
        initiator.cancelXferReq(*unposted_req);
        ASSERT_EQ(initiator.releaseXferReq(unposted_req), NIXL_SUCCESS);

        // 2. Repost the same WRITE request handle with updated payload and notification.
        nixlXferReqH *repost_req = nullptr;
        ASSERT_EQ(initiator.createXferReq(NIXL_WRITE, src_xfer, dst_xfer, target_name, repost_req),
                  NIXL_SUCCESS);
        ASSERT_NE(repost_req, nullptr);

        for (int round = 0; round < 2; ++round) {
            src_buf.fillPattern(static_cast<uint8_t>(0x21U + round * 0x30U));
            dst_buf.clear();

            nixl_opt_args_t post_args;
            post_args.hasNotif = true;
            post_args.notifMsg = "repost-round-" + std::to_string(round);

            nixl_status_t status = initiator.postXferReq(repost_req, &post_args);
            ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
            nixl_notifs_t target_notifs;
            if (status == NIXL_IN_PROG) {
                status =
                    pollTransferWithTargetProgress(initiator, repost_req, target, target_notifs);
            }
            ASSERT_EQ(status, NIXL_SUCCESS);
            EXPECT_EQ(dst_buf.bytes(), src_buf.bytes());
            EXPECT_TRUE(waitForNotif(
                target, initiator, "UcxLifecycleInit", post_args.notifMsg, target_notifs));
        }

        // Canceling a completed request is a safe no-op; releasing succeeds.
        initiator.cancelXferReq(*repost_req);
        ASSERT_EQ(initiator.releaseXferReq(repost_req), NIXL_SUCCESS);

        // 3. In-flight TCP READ while target does not progress: cancelXferReq is a safe no-op
        // (UCX lacks XFER_CANCEL), active release/repost returns NIXL_ERR_REPOST_ACTIVE, and
        // once target progresses the read completes and releases cleanly.
        dst_buf.fillPattern(0xA5U);
        src_buf.clear();

        nixlXferReqH *read_req = nullptr;
        ASSERT_EQ(initiator.createXferReq(NIXL_READ, src_xfer, dst_xfer, target_name, read_req),
                  NIXL_SUCCESS);
        ASSERT_NE(read_req, nullptr);

        nixl_status_t status = initiator.postXferReq(read_req);
        ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
        if (status == NIXL_IN_PROG) {
            // UCX does not support XFER_CANCEL, so cancelXferReq must leave the transfer
            // intact and pollable to completion.
            initiator.cancelXferReq(*read_req);

            const nixl_status_t repost_status = initiator.postXferReq(read_req);
            if (repost_status == NIXL_ERR_REPOST_ACTIVE) {
                const nixl_status_t release_status = initiator.releaseXferReq(read_req);
                if (release_status == NIXL_SUCCESS) {
                    read_req = nullptr;
                } else {
                    EXPECT_EQ(release_status, NIXL_ERR_REPOST_ACTIVE);
                }
            } else {
                // Transfer finished between postXferReq and the repost attempt.
                EXPECT_TRUE(repost_status == NIXL_SUCCESS || repost_status == NIXL_IN_PROG);
            }
        }

        if (read_req != nullptr) {
            nixl_notifs_t target_notifs;
            status = pollTransferWithTargetProgress(initiator, read_req, target, target_notifs);
            ASSERT_EQ(status, NIXL_SUCCESS);
            ASSERT_EQ(initiator.releaseXferReq(read_req), NIXL_SUCCESS);
        }
        EXPECT_EQ(src_buf.bytes(), dst_buf.bytes());

        // 4. Error paths: empty descriptor list, null request, and stale handle after invalidate.
        const nixl_xfer_dlist_t empty_dlist(DRAM_SEG);
        nixlXferReqH *bad_req = nullptr;
        EXPECT_EQ(initiator.createXferReq(NIXL_WRITE, empty_dlist, dst_xfer, target_name, bad_req),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(bad_req, nullptr);
        EXPECT_EQ(initiator.postXferReq(nullptr), NIXL_ERR_INVALID_PARAM);

        nixlXferReqH *stale_req = nullptr;
        ASSERT_EQ(initiator.createXferReq(NIXL_WRITE, src_xfer, dst_xfer, target_name, stale_req),
                  NIXL_SUCCESS);
        ASSERT_EQ(initiator.invalidateRemoteMD(target_name), NIXL_SUCCESS);
        EXPECT_EQ(initiator.postXferReq(stale_req), NIXL_ERR_NOT_FOUND);
        ASSERT_EQ(initiator.releaseXferReq(stale_req), NIXL_SUCCESS);
    }

} // namespace cpu_suite
} // namespace gtest
