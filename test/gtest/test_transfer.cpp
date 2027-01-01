/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include "gtest/gtest.h"

#include "nixl.h"
#include "nixl_monitor.h"
#include "nixl_types.h"
#include "plugin_manager.h"
#include "transfer_request.h"

#include <absl/strings/str_format.h>
#include <absl/time/clock.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include <thread>
#include <mutex>
#include <set>
#include <poll.h>

#include "gpu_utils.h"
#include "mocks/gmock_engine.h"
#ifdef HAVE_UCX_BACKEND
#include "ucx_utils.h"
#endif

constexpr auto min_chrono_time = std::chrono::steady_clock::time_point::min();

namespace gtest {

class MemBuffer : std::shared_ptr<void> {
public:
    MemBuffer(size_t size, nixl_mem_t mem_type = DRAM_SEG) :
        std::shared_ptr<void>(allocate(size, mem_type),
                              [mem_type](void *ptr) {
                                  release(ptr, mem_type);
                              }),
        size(size)
    {
    }

    operator uintptr_t() const
    {
        return reinterpret_cast<uintptr_t>(get());
    }

    size_t getSize() const
    {
        return size;
    }

private:
    static void *allocate(size_t size, nixl_mem_t mem_type)
    {
        switch (mem_type) {
        case DRAM_SEG:
            return malloc(size);
#if defined(HAVE_GPU)
        case VRAM_SEG: {
            void *ptr = nullptr;
            gpuMalloc(&ptr, size, "MemBuffer allocation");
            return ptr;
        }
#endif
        default:
            return nullptr; // TODO
        }
    }

    static void release(void *ptr, nixl_mem_t mem_type)
    {
        switch (mem_type) {
        case DRAM_SEG:
            free(ptr);
            break;
#if defined(HAVE_GPU)
        case VRAM_SEG:
            gpuFree(ptr, "MemBuffer release");
            break;
#endif
        default:
            return; // TODO
        }
    }

    const size_t size;
};

class TestTransfer : public nixl_test_t {
protected:
    nixlAgentConfig
    getConfig(int listen_port, bool capture_telemetry) {
        nixlAgentConfig cfg;
        cfg.useProgThread = isProgressThreadEnabled();
        cfg.useListenThread = (listen_port > 0);
        cfg.listenPort = listen_port;
        cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        cfg.captureTelemetry = capture_telemetry;
        return cfg;
    }

    uint16_t
    getPort(int i) const {
        return ports.at(i);
    }

    nixl_b_params_t getBackendParams()
    {
        nixl_b_params_t params;

        if (getBackendName() == "UCX") {
            params["num_workers"] = std::to_string(getNumWorkers());
            params["num_threads"] = std::to_string(getNumThreads());
            params["split_batch_size"] = "32";
        } else if (getBackendName() == "MOONCAKE") {
            params["num_threads"] = std::to_string(getNumThreads());
            params["split_batch_size"] = "256";
        }

        params["engine_config"] = GetParam().engineConfig;
        return params;
    }

    void
    addAgent(unsigned int agent_num, bool capture_telemetry = false) {
        ports.push_back(PortAllocator::next_tcp_port());
        agents.emplace_back(std::make_unique<nixlAgent>(
            getAgentName(agent_num), getConfig(getPort(agent_num), capture_telemetry)));
        nixlBackendH *backend_handle = nullptr;
        nixl_status_t status =
            agents.back()->createBackend(getBackendName(), getBackendParams(), backend_handle);
        ASSERT_EQ(status, NIXL_SUCCESS);
        EXPECT_NE(backend_handle, nullptr);
        backend_handles.push_back(backend_handle);
    }

    void SetUp() override
    {
        int gpu_count = 0;
        gpuGetDeviceCount(&gpu_count, "Probing GPU devices");
        m_gpu_device = (gpu_count > 0);

        // Disabling Telemetry until the corresponding test
        env.addVar("NIXL_TELEMETRY_ENABLE", "n");

        env.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", isSglEnabled() ? "y" : "n");

        if (getBackendName() == "MOONCAKE") {
            // TCP loopback on host memory: CI hosts may expose RDMA devices the
            // test cannot use, and build.sh builds Mooncake without GPU support.
            env.addVar("MC_FORCE_TCP", "1");
            env.addVar("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1");
            m_gpu_device = false;
        }

        // MOONCAKE ignores num_threads, with a warning, on engines without
        // getBatchTransferStatus().
        const LogIgnoreGuard lig("ignoring num_threads=");

        // Create two agents
        for (size_t i = 0; i < 2; i++) {
            addAgent(i);
        }
    }

    void TearDown() override
    {
        agents.clear();
    }

    std::string getBackendName() const
    {
        return GetParam().backendName;
    }

    bool
    isProgressThreadEnabled() const {
        return GetParam().progressThreadEnabled;
    }

    size_t
    getNumWorkers() const {
        return GetParam().numWorkers;
    }

    size_t
    getNumThreads() const {
        return GetParam().numThreads;
    }

    bool
    isSglEnabled() const {
        return GetParam().sglEnabled;
    }

    nixl_opt_args_t
    extra_params_ip(int remote) {
        nixl_opt_args_t extra_params;

        extra_params.ipAddr = "127.0.0.1";
        extra_params.port   = getPort(remote);
        return extra_params;
    }

    nixl_status_t fetchRemoteMD(int local = 0, int remote = 1)
    {
        auto extra_params = extra_params_ip(remote);

        return agents[local]->fetchRemoteMD(getAgentName(remote),
                                            &extra_params);
    }

    nixl_status_t checkRemoteMD(int local = 0, int remote = 1)
    {
        nixl_xfer_dlist_t descs(DRAM_SEG);
        return agents[local]->checkRemoteMD(getAgentName(remote), descs);
    }

    template<typename Desc>
    nixlDescList<Desc>
    makeDescList(const std::vector<MemBuffer> &buffers, nixl_mem_t mem_type) const {
        nixlDescList<Desc> desc_list(mem_type);
        for (const auto &buffer : buffers) {
            desc_list.addDesc(Desc(buffer, buffer.getSize(), DEV_ID));
        }
        return desc_list;
    }

    void registerMem(nixlAgent &agent, const std::vector<MemBuffer> &buffers,
                     nixl_mem_t mem_type)
    {
        std::optional<gtest::LogIgnoreGuard> lig_efa_warn;

        if (getBackendName() == "UCX") {
            // Ignore EFA hardware mismatch warning
            lig_efa_warn.emplace(
                "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
        }

        auto reg_list = makeDescList<nixlBlobDesc>(buffers, mem_type);
        agent.registerMem(reg_list);
    }

    static bool wait_until_true(std::function<bool()> func, int retries = 500) {
        bool result;

        while (!(result = func()) && retries-- > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }

        return result;
    }

    void
    exchangeMDIP(size_t start, size_t end) {
        // Exchange metadata for the agents in the specified range using their IP
        for (size_t i = start; i <= end; i++) {
            for (size_t j = start; j <= end; j++) {
                if (i == j) {
                    continue;
                }

                auto status = fetchRemoteMD(i, j);
                ASSERT_EQ(NIXL_SUCCESS, status);
                ASSERT_TRUE(wait_until_true(
                    [&]() { return checkRemoteMD(i, j) == NIXL_SUCCESS; }));
            }
        }
    }

    void
    exchangeMD(size_t start, size_t end) {
        // Exchange metadata for the agents in the specified range
        for (size_t i = start; i <= end; i++) {
            nixl_blob_t md;
            nixl_status_t status = agents[i]->getLocalMD(md);
            ASSERT_EQ(status, NIXL_SUCCESS);

            for (size_t j = start; j <= end; j++) {
                if (i == j)
                    continue;
                std::string remote_agent_name;
                status = agents[j]->loadRemoteMD(md, remote_agent_name);
                ASSERT_EQ(status, NIXL_SUCCESS);
                EXPECT_EQ(remote_agent_name, getAgentName(i));
            }
        }
    }

    void
    invalidateMD(size_t start, size_t end) {
        // Invalidate each other's metadata for the agents in the specified range
        for (size_t i = start; i <= end; i++) {
            for (size_t j = start; j <= end; j++) {
                if (i == j)
                    continue;
                nixl_status_t status = agents[j]->invalidateRemoteMD(
                        getAgentName(i));
                ASSERT_EQ(status, NIXL_SUCCESS);
            }
        }
    }

    void createRegisteredMem(nixlAgent& agent,
                             size_t size, size_t count,
                             nixl_mem_t mem_type,
                             std::vector<MemBuffer>& out)
    {
        while (count-- != 0) {
            out.emplace_back(size, mem_type);
        }

        registerMem(agent, out, mem_type);
    }

    static void
    fillPayloads(const std::vector<MemBuffer> &buffers, uint32_t seed) {
        for (size_t i = 0; i < buffers.size(); ++i) {
            fillPayload(reinterpret_cast<void *>(static_cast<uintptr_t>(buffers[i])),
                        buffers[i].getSize(),
                        i,
                        seed);
        }
    }

    // Returns the first buffer that doesn't hold the payload, or buffers.size().
    static size_t
    findPayloadMismatch(const std::vector<MemBuffer> &buffers, uint32_t seed) {
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (!checkPayload(reinterpret_cast<const void *>(static_cast<uintptr_t>(buffers[i])),
                              buffers[i].getSize(),
                              i,
                              seed)) {
                return i;
            }
        }
        return buffers.size();
    }

    static void
    checkPayloads(const std::vector<MemBuffer> &buffers, uint32_t seed) {
        const size_t i = findPayloadMismatch(buffers, seed);
        if (i < buffers.size()) {
            ADD_FAILURE() << "buffer " << i << " does not hold payload " << seed;
        }
    }

    void
    deregisterMem(nixlAgent &agent,
                  const std::vector<MemBuffer> &buffers,
                  nixl_mem_t mem_type) const {
        const auto desc_list = makeDescList<nixlBlobDesc>(buffers, mem_type);
        agent.deregisterMem(desc_list);
    }

    void
    verifyNotifs(nixlAgent &agent,
                 const std::string &from_name,
                 size_t expected_count,
                 const std::string &expected_notif,
                 nixl_notifs_t notif_map = {},
                 nixlAgent *sender = nullptr,
                 int retries = retry_count) {
        // Without a progress thread nothing else advances the sender's worker,
        // so its queued notifications would never be flushed to the receiver.
        // When the sender is the receiver, polling it below already does that.
        nixl_notifs_t sender_notifs;
        for (int i = 0; i < retries; i++) {
            if (sender != nullptr && sender != &agent && !isProgressThreadEnabled()) {
                ASSERT_EQ(NIXL_SUCCESS, sender->getNotifs(sender_notifs));
            }

            nixl_status_t status = agent.getNotifs(notif_map);
            ASSERT_EQ(status, NIXL_SUCCESS);

            if (notif_map[from_name].size() >= expected_count) {
                break;
            }
            std::this_thread::sleep_for(retry_timeout);
        }

        auto& notif_list = notif_map[from_name];
        EXPECT_EQ(notif_list.size(), expected_count);

        for (const auto& notif : notif_list) {
            EXPECT_EQ(notif, expected_notif);
        }
    }

    void
    doNotificationTest(nixlAgent &from,
                       const std::string &from_name,
                       nixlAgent &to,
                       const std::string &to_name,
                       size_t repeat,
                       size_t num_threads,
                       const std::string &notif_msg = NOTIF_MSG) {
        const size_t total_notifs = repeat * num_threads;

        exchangeMD(0, 1);

        std::vector<std::thread> threads;
        nixl_notifs_t notif_map;
        for (size_t thread = 0; thread < num_threads; ++thread) {
            threads.emplace_back([&]() {
                for (size_t i = 0; i < repeat; ++i) {
                    nixl_status_t status = from.genNotif(to_name, notif_msg);
                    ASSERT_EQ(status, NIXL_SUCCESS);

                    if (!isProgressThreadEnabled()) {
                        ASSERT_EQ(NIXL_SUCCESS, from.getNotifs(notif_map));
                        ASSERT_EQ(NIXL_SUCCESS, to.getNotifs(notif_map));
                    }
                }
            });
        }

        for (auto &thread : threads) {
            thread.join();
        }

        verifyNotifs(to, from_name, total_notifs, notif_msg, std::move(notif_map), &from);
        invalidateMD(0, 1);
    }

    void
    doTransfer(nixlAgent &from,
               const std::string &from_name,
               nixlAgent &to,
               const std::string &to_name,
               nixl_xfer_op_t op,
               size_t size,
               size_t count,
               size_t repeat,
               size_t num_threads,
               nixl_mem_t src_mem_type,
               std::vector<MemBuffer> src_buffers,
               nixl_mem_t dst_mem_type,
               std::vector<MemBuffer> dst_buffers,
               nixl_status_t expected_telem_status = NIXL_ERR_NO_TELEMETRY,
               const std::string &notif_msg = NOTIF_MSG,
               bool expect_trace_context = false) {
        std::mutex logger_mutex;
        std::vector<std::thread> threads;
        nixl_notifs_t notif_map;
        for (size_t thread = 0; thread < num_threads; ++thread) {
            threads.emplace_back([&, thread]() {
                nixl_opt_args_t extra_params;
                extra_params.notif = notif_msg;

                nixlXferReqH *xfer_req = nullptr;
                nixl_status_t status =
                    from.createXferReq(op,
                                       makeDescList<nixlBasicDesc>(src_buffers, src_mem_type),
                                       makeDescList<nixlBasicDesc>(dst_buffers, dst_mem_type),
                                       to_name,
                                       xfer_req,
                                       &extra_params);
                ASSERT_EQ(status, NIXL_SUCCESS);
                EXPECT_NE(xfer_req, nullptr);
                const auto trace_request_id = *xfer_req->traceable().requestIdentity().requestId;
                if (expect_trace_context) {
                    EXPECT_NE(trace_request_id, 0u);
                }

                auto start_time = absl::Now();

                for (size_t i = 0; i < repeat; i++) {
                    status = from.postXferReq(xfer_req);
                    ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
                    EXPECT_EQ(*xfer_req->traceable().postIdentity().requestId, trace_request_id);

                    for (int i = 0; i < retry_count; i++) {
                        status = from.getXferStatus(xfer_req);
                        EXPECT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
                        EXPECT_EQ(*xfer_req->traceable().postIdentity().requestId,
                                  trace_request_id);
                        if (status == NIXL_SUCCESS) {
                            break;
                        }
                        if (!isProgressThreadEnabled()) {
                            ASSERT_EQ(NIXL_SUCCESS, to.getNotifs(notif_map));
                        }
                        std::this_thread::sleep_for(retry_timeout);
                    }
                    EXPECT_TRUE(status == NIXL_SUCCESS);
                    if (status != NIXL_SUCCESS) {
                        break;
                    }
                }

                auto total_time = absl::ToDoubleSeconds(absl::Now() - start_time);
                auto total_size = size * count * repeat;
                auto bandwidth  = total_size / total_time / (1024 * 1024 * 1024);
                {
                    const std::lock_guard<std::mutex> lock(logger_mutex);
                    Logger() << "Thread " << thread << " " << nixlEnumStrings::xferOpStr(op) << ": "
                             << size << "x" << count << "x" << repeat << "=" << total_size
                             << " bytes in " << total_time << " seconds "
                             << "(" << bandwidth << " GB/s)";
                }

                nixl_xfer_telem_t telemetry;
                if (expected_telem_status == NIXL_ERR_NO_TELEMETRY) {
                    const LogIgnoreGuard lig("cannot return values when telemetry is not enabled");
                    status = from.getXferTelemetry(xfer_req, telemetry);
                    EXPECT_EQ(status, expected_telem_status);
                } else {
                    status = from.getXferTelemetry(xfer_req, telemetry);
                    EXPECT_EQ(status, expected_telem_status);
                    if (expected_telem_status == NIXL_SUCCESS) {
                        EXPECT_TRUE(telemetry.startTime > min_chrono_time);
                        EXPECT_TRUE(telemetry.postDuration > chrono_period_us_t(0));
                        EXPECT_TRUE(telemetry.xferDuration > chrono_period_us_t(0));
                        EXPECT_TRUE(telemetry.xferDuration >= telemetry.postDuration);
                    }
                }

                status = from.releaseXferReq(xfer_req);
                EXPECT_EQ(status, NIXL_SUCCESS);
            });
        }

        for (auto& thread : threads) {
            thread.join();
        }

        // After a stalled transfer, waiting for its notifications would only burn another full
        // retry period: poll once to report how many arrived.
        verifyNotifs(to,
                     from_name,
                     repeat * num_threads,
                     notif_msg,
                     std::move(notif_map),
                     &from,
                     HasFailure() ? 1 : retry_count);
    }

    // Whether UCX takes a sequence of strided local blocks as one SGL entry
    [[nodiscard]] bool
    hasSglStrides() const {
#ifdef HAVE_UCX_BACKEND
        return getBackendName() == "UCX" && isSglEnabled() && nixl::ucx::sglStridesSupported();
#else
        return false;
#endif
    }

    // Moves the blocks that the indices select between agents 2 and 3, which capture telemetry,
    // with one request posted twice with a fresh payload. Each side is one buffer of `block`-byte
    // blocks in stride runs of the given sizes. Every selected block must arrive, no other block
    // may change, and the request must have `entries` entries.
    void
    transferBlocks(nixl_xfer_op_t op,
                   size_t block,
                   const std::vector<size_t> &local_runs,
                   const std::vector<size_t> &remote_runs,
                   const std::vector<int> &local_idx,
                   const std::vector<int> &remote_idx,
                   size_t entries) {
        SCOPED_TRACE(nixlEnumStrings::xferOpStr(op));
        constexpr nixl_mem_t mem_type = DRAM_SEG;
        nixlAgent &agent = getAgent(2);
        nixlAgent &peer = getAgent(3);
        const size_t local_blocks =
            std::accumulate(local_runs.begin(), local_runs.end(), size_t{0});
        const size_t remote_blocks =
            std::accumulate(remote_runs.begin(), remote_runs.end(), size_t{0});

        std::vector<MemBuffer> local_buffers, remote_buffers;
        createRegisteredMem(agent, block * local_blocks, 1, mem_type, local_buffers);
        createRegisteredMem(peer, block * remote_blocks, 1, mem_type, remote_buffers);
        exchangeMD(2, 3);

        const auto make_list = [&](uintptr_t addr, const std::vector<size_t> &runs) {
            nixl_stride_dlist_t list(mem_type);
            for (const size_t count : runs) {
                list.emplace(addr, block, DEV_ID, block, count);
                addr += block * count;
            }
            return list;
        };
        nixlDlistH *local_side = nullptr;
        nixlDlistH *remote_side = nullptr;
        ASSERT_EQ(agent.prepXferDlist(make_list(local_buffers[0], local_runs), local_side),
                  NIXL_SUCCESS);
        ASSERT_EQ(agent.prepXferDlist(
                      getAgentName(3), make_list(remote_buffers[0], remote_runs), remote_side),
                  NIXL_SUCCESS);

        const bool write = op == NIXL_WRITE;
        const auto src_base = reinterpret_cast<char *>(
            static_cast<uintptr_t>(write ? local_buffers[0] : remote_buffers[0]));
        const auto dst_base = reinterpret_cast<char *>(
            static_cast<uintptr_t>(write ? remote_buffers[0] : local_buffers[0]));
        const size_t src_blocks = write ? local_blocks : remote_blocks;
        const size_t dst_blocks = write ? remote_blocks : local_blocks;
        const auto &src_idx = write ? local_idx : remote_idx;
        const auto &dst_idx = write ? remote_idx : local_idx;

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent.makeXferReq(op, *local_side, local_idx, *remote_side, remote_idx, req),
                  NIXL_SUCCESS);
        for (uint32_t seed = 1; seed <= 2; ++seed) {
            for (size_t i = 0; i < src_blocks; ++i) {
                fillPayload(src_base + i * block, block, i, seed);
            }
            std::fill_n(dst_base, block * dst_blocks, 0);

            nixl_status_t status = agent.postXferReq(req);
            ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
            ASSERT_TRUE(wait_until_true([&]() {
                status = agent.getXferStatus(req);
                if (!isProgressThreadEnabled()) {
                    nixl_notifs_t notifs;
                    peer.getNotifs(notifs);
                }
                return status != NIXL_IN_PROG;
            }));
            ASSERT_EQ(NIXL_SUCCESS, status);

            std::vector<bool> written(dst_blocks);
            for (size_t i = 0; i < dst_idx.size(); ++i) {
                EXPECT_TRUE(checkPayload(dst_base + dst_idx[i] * block, block, src_idx[i], seed))
                    << "block " << dst_idx[i] << " does not hold block " << src_idx[i];
                written[dst_idx[i]] = true;
            }
            for (size_t i = 0; i < dst_blocks; ++i) {
                const auto zero = [](char byte) { return byte == 0; };
                EXPECT_TRUE(written[i] ||
                            std::all_of(dst_base + i * block, dst_base + (i + 1) * block, zero))
                    << "block " << i << " was not selected but was written";
            }
        }

        nixl_xfer_telem_t telemetry;
        ASSERT_EQ(agent.getXferTelemetry(req, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.descCount, entries);
        EXPECT_EQ(agent.releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent.releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(agent.releasedDlistH(remote_side), NIXL_SUCCESS);
        invalidateMD(2, 3);
        deregisterMem(agent, local_buffers, mem_type);
        deregisterMem(peer, remote_buffers, mem_type);
    }

    nixlAgent &getAgent(size_t idx)
    {
        return *agents[idx];
    }

    std::string getAgentName(size_t idx)
    {
        return absl::StrFormat("agent_%d", idx);
    }

    static constexpr uint64_t DEV_ID = 0;
    bool m_gpu_device = false;
    gtest::ScopedEnv env;
    std::vector<nixlBackendH *> backend_handles;

private:
    static const std::string NOTIF_MSG;
    // TODO: with error handling enabled by default we get poor performance with UCX1.18.
    // Before we upgrade to UCX1.19, we need to temporarily increase the retry count,
    // in order to pass threadpool tests.
    // TODO: revert this to 1000 once we upgrade to UCX1.19.
    static constexpr int retry_count{10000};
    static constexpr std::chrono::milliseconds retry_timeout{10};

    std::vector<std::unique_ptr<nixlAgent>> agents;
    std::vector<uint16_t> ports;
};

class TestTransferTelemetry : public TestTransfer {
protected:
    void
    SetUp() override {
        // Do not create agents here, the test will create them with custom parameters
    }

    void
    runTelemetryTransferTest(size_t size,
                             nixl_status_t expected_telem_status,
                             bool capture_telemetry) {
        constexpr size_t count = 1;
        constexpr size_t repeat = 1;
        constexpr size_t num_threads = 1;

        addAgent(0, capture_telemetry);
        addAgent(1, capture_telemetry);

        std::vector<MemBuffer> src_buffers, dst_buffers;
        createRegisteredMem(getAgent(0), size, count, DRAM_SEG, src_buffers);
        createRegisteredMem(getAgent(1), size, count, DRAM_SEG, dst_buffers);

        exchangeMD(0, 1);
        doTransfer(getAgent(0),
                   getAgentName(0),
                   getAgent(1),
                   getAgentName(1),
                   NIXL_WRITE,
                   size,
                   count,
                   repeat,
                   num_threads,
                   DRAM_SEG,
                   src_buffers,
                   DRAM_SEG,
                   dst_buffers,
                   expected_telem_status);

        invalidateMD(0, 1);
        deregisterMem(getAgent(0), src_buffers, DRAM_SEG);
        deregisterMem(getAgent(1), dst_buffers, DRAM_SEG);
    }
};

const std::string TestTransfer::NOTIF_MSG = "notification";

TEST_P(TestTransfer, RandomSizes)
{
    // Tuple fields are: size, count, repeat, num_threads
    constexpr std::array<std::tuple<size_t, size_t, size_t, size_t>, 5> test_cases = {
        {{4096, 8, 3, 1},
         {32768, 64, 3, 2},
         {1000000, 100, 3, 4},
         {40, 1000, 1, 4},
         {40, 2048, 2, 1}}};
    constexpr nixl_mem_t mem_type = DRAM_SEG;

    // After a stalled transfer, every later one would wait out its full retry period too
    for (const auto &[size, count, repeat, num_threads] : test_cases) {
        if (HasFailure()) {
            break;
        }
        std::vector<MemBuffer> src_buffers, dst_buffers;

        createRegisteredMem(getAgent(0), size, count, mem_type, src_buffers);
        createRegisteredMem(getAgent(1), size, count, mem_type, dst_buffers);

        exchangeMD(0, 1);
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            if (HasFailure()) {
                break;
            }
            doTransfer(getAgent(0),
                       getAgentName(0),
                       getAgent(1),
                       getAgentName(1),
                       op,
                       size,
                       count,
                       repeat,
                       num_threads,
                       mem_type,
                       src_buffers,
                       mem_type,
                       dst_buffers);
        }
        invalidateMD(0, 1);
        deregisterMem(getAgent(0), src_buffers, mem_type);
        deregisterMem(getAgent(1), dst_buffers, mem_type);
    }
}

// A zero-length DRAM_SEG is kept by addDesc() and UCX packs a key for it. Importing
// that metadata must still leave the nonempty buffer usable.
TEST_P(TestTransfer, ZeroLengthDramSegKeepsNonemptyTransfer) {
    if (getBackendName() != "UCX") {
        GTEST_SKIP() << "Zero-length DRAM_SEG export is a UCX metadata case";
    }

    constexpr size_t size = 64;
    std::vector<MemBuffer> src_buffers, dst_buffers;
    createRegisteredMem(getAgent(0), size, 1, DRAM_SEG, src_buffers);
    createRegisteredMem(getAgent(1), size, 1, DRAM_SEG, dst_buffers);

    alignas(64) char zero_anchor = 0;
    nixl_reg_dlist_t zero_length(DRAM_SEG);
    {
        // Registration and metadata exchange also copy the descriptor via addDesc().
        const LogIgnoreGuard lig("addDesc: zero-length descriptor detected");
        zero_length.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(&zero_anchor), 0, DEV_ID, ""));
        ASSERT_EQ(getAgent(1).registerMem(zero_length), NIXL_SUCCESS);
        exchangeMD(0, 1);
    }

    doTransfer(getAgent(0),
               getAgentName(0),
               getAgent(1),
               getAgentName(1),
               NIXL_WRITE,
               size,
               1,
               1,
               1,
               DRAM_SEG,
               src_buffers,
               DRAM_SEG,
               dst_buffers);

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), src_buffers, DRAM_SEG);
    deregisterMem(getAgent(1), dst_buffers, DRAM_SEG);
    ASSERT_EQ(getAgent(1).deregisterMem(zero_length), NIXL_SUCCESS);
}

// Checks the bytes of every post of a transfer with more descriptors than a
// Mooncake batch used to hold (1024). Reposts the same request, without a
// notification, with a fresh payload each time.
TEST_P(TestTransfer, ManyDescriptorsPayload) {
    constexpr size_t size = 64;
    constexpr size_t count = 1025;
    constexpr size_t posts = 2;
    constexpr nixl_mem_t mem_type = DRAM_SEG;

    std::vector<MemBuffer> local_buffers, remote_buffers;
    createRegisteredMem(getAgent(0), size, count, mem_type, local_buffers);
    createRegisteredMem(getAgent(1), size, count, mem_type, remote_buffers);
    exchangeMD(0, 1);

    uint32_t seed = 0;
    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        const auto &src = (op == NIXL_WRITE) ? local_buffers : remote_buffers;
        const auto &dst = (op == NIXL_WRITE) ? remote_buffers : local_buffers;

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(NIXL_SUCCESS,
                  getAgent(0).createXferReq(op,
                                            makeDescList<nixlBasicDesc>(local_buffers, mem_type),
                                            makeDescList<nixlBasicDesc>(remote_buffers, mem_type),
                                            getAgentName(1),
                                            req));
        for (size_t post = 0; post < posts; ++post) {
            fillPayloads(src, ++seed);
            fillPayloads(dst, 0);

            nixl_status_t status = getAgent(0).postXferReq(req);
            ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
            ASSERT_TRUE(wait_until_true([&]() {
                status = getAgent(0).getXferStatus(req);
                if (!isProgressThreadEnabled()) {
                    nixl_notifs_t notifs;
                    getAgent(1).getNotifs(notifs);
                }
                return status != NIXL_IN_PROG;
            }));
            ASSERT_EQ(NIXL_SUCCESS, status);
            checkPayloads(dst, seed);
        }
        EXPECT_EQ(NIXL_SUCCESS, getAgent(0).releaseXferReq(req));
    }

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), local_buffers, mem_type);
    deregisterMem(getAgent(1), remote_buffers, mem_type);
}

// Blocks selected with strided indices. A UCX that supports strides takes each sequence of
// strided local blocks as one SGL entry, on WRITE and READ. The remote blocks of an entry are
// contiguous, so strided remote blocks stay one entry each.
TEST_P(TestTransfer, StridedBlocks) {
    if (getBackendName() != "UCX") {
        GTEST_SKIP() << "Strided SGL entries are a UCX case";
    }

    // The request reports its number of entries in its telemetry.
    env.addVar("NIXL_TELEMETRY_ENABLE", "y");
    addAgent(2, true);
    addAgent(3, true);

    // Long and short strided sequences, contiguous blocks, and blocks with backward steps
    std::vector<int> strided, dense;
    size_t sequences = 0;
    const auto add = [&](int first, int count, int step) {
        for (int i = 0; i < count; ++i) {
            strided.push_back(first + i * step);
            dense.push_back(static_cast<int>(dense.size()));
        }
        ++sequences;
    };
    add(1, 40, 2);
    add(100, 10, 1);
    for (int i = 0; i < 40; ++i) {
        add(120 + 5 * i, 2, 3);
    }
    add(400, 12, 3);
    for (const int first : {500, 490, 480}) {
        add(first, 1, 1);
    }
    // Without strides, only the 10 contiguous blocks merge
    const size_t unstrided_entries = strided.size() - 9;
    const size_t strided_entries = hasSglStrides() ? sequences : unstrided_entries;

    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        transferBlocks(op, 256, {512}, {512}, strided, dense, strided_entries);
        transferBlocks(op, 256, {512}, {512}, dense, strided, unstrided_entries);
    }
}

// Asymmetric TP with 4 layers of K and V, each a stride run of 64 KV pages, and a request for
// 3 groups of pages. When prefill has the smaller TP, each prefill page holds the heads of both
// decode ranks as two halves, and decode rank 1 moves the second halves: its prefill blocks are
// strided and its decode blocks contiguous. When prefill has the larger TP, it is the other way
// around. The strided blocks are local when prefill pushes in the first case, and when decode
// pulls in the second.
TEST_P(TestTransfer, StridedBlocksAsymmetricTp) {
    if (getBackendName() != "UCX") {
        GTEST_SKIP() << "Strided SGL entries are a UCX case";
    }

    env.addVar("NIXL_TELEMETRY_ENABLE", "y");
    addAgent(2, true);
    addAgent(3, true);

    constexpr size_t runs = 8;
    constexpr int pages = 64;
    std::vector<int> halves, whole;
    for (int run = 0; run < static_cast<int>(runs); ++run) {
        for (const auto &[first, count] :
             {std::pair{0, 24}, std::pair{30, 16}, std::pair{50, 14}}) {
            for (int page = first; page < first + count; ++page) {
                halves.push_back(run * 2 * pages + 2 * page + 1);
                whole.push_back(run * pages + page);
            }
        }
    }
    const std::vector<size_t> half_runs(runs, 2 * pages);
    const std::vector<size_t> page_runs(runs, pages);
    // A sequence ends with its group or its run, and without strides every block is an entry
    const size_t strided_entries = hasSglStrides() ? runs * 3 : halves.size();

    // Prefill with the smaller TP: prefill pushes strided blocks, or decode pulls them
    transferBlocks(NIXL_WRITE, 256, half_runs, page_runs, halves, whole, strided_entries);
    transferBlocks(NIXL_READ, 256, page_runs, half_runs, whole, halves, halves.size());
    // Prefill with the larger TP: prefill pushes into strided blocks, or decode pulls into them
    transferBlocks(NIXL_WRITE, 256, page_runs, half_runs, whole, halves, halves.size());
    transferBlocks(NIXL_READ, 256, half_runs, page_runs, halves, whole, strided_entries);
}

// The thread pool engine splits a request with strided entries between its 4 workers by
// entries, so a request with fewer entries than workers leaves some of them with nothing.
TEST_P(TestTransfer, StridedBlocksFewerEntriesThanWorkers) {
    if (getBackendName() != "UCX") {
        GTEST_SKIP() << "Strided SGL entries are a UCX case";
    }

    env.addVar("NIXL_TELEMETRY_ENABLE", "y");
    addAgent(2, true);
    addAgent(3, true);

    struct sequence {
        int first;
        int count;
        int step;
    };

    // The sequences of a request, and its entries without strides
    struct testCase {
        std::vector<sequence> sequences;
        size_t unstrided_entries;
    };

    const std::vector<testCase> cases = {
        // One strided entry
        {{{1, 40, 2}}, 40},
        // A contiguous entry and a strided one
        {{{300, 120, 1}, {100, 40, 2}}, 41},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "case " << i);
        std::vector<int> strided, dense;
        for (const sequence &s : cases[i].sequences) {
            for (int k = 0; k < s.count; ++k) {
                strided.push_back(s.first + k * s.step);
                dense.push_back(static_cast<int>(dense.size()));
            }
        }
        const size_t entries =
            hasSglStrides() ? cases[i].sequences.size() : cases[i].unstrided_entries;
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            transferBlocks(op, 256, {512}, {512}, strided, dense, entries);
        }
    }
}

TEST_P(TestTransfer, remoteMDFromSocket)
{
    std::vector<MemBuffer> src_buffers, dst_buffers;
    constexpr size_t size = 16 * 1024;
    constexpr size_t count = 4;
    nixl_mem_t mem_type = m_gpu_device ? VRAM_SEG : DRAM_SEG;

    createRegisteredMem(getAgent(0), size, count, mem_type, src_buffers);
    createRegisteredMem(getAgent(1), size, count, mem_type, dst_buffers);

    exchangeMDIP(0, 1);
    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        doTransfer(getAgent(0),
                   getAgentName(0),
                   getAgent(1),
                   getAgentName(1),
                   op,
                   size,
                   count,
                   1,
                   1,
                   mem_type,
                   src_buffers,
                   mem_type,
                   dst_buffers);
    }

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), src_buffers, mem_type);
    deregisterMem(getAgent(1), dst_buffers, mem_type);
}

TEST_P(TestTransfer, NotificationOnly) {
    constexpr size_t repeat = 100;
    constexpr size_t num_threads = 4;
    doNotificationTest(
            getAgent(0), getAgentName(0), getAgent(1), getAgentName(1), repeat, num_threads);
}

TEST_P(TestTransfer, SelfNotification) {
    if (getBackendName() == "MOONCAKE") {
        GTEST_SKIP() << "The Mooncake plugin cannot notify its own agent";
    }
    constexpr size_t repeat = 100;
    constexpr size_t num_threads = 4;
    doNotificationTest(
            getAgent(0), getAgentName(0), getAgent(0), getAgentName(0), repeat, num_threads);
}

TEST_P(TestTransfer, DrainAfterInvalidation) {
    constexpr size_t size = 64 * 1024;
    constexpr size_t count = 32;
    constexpr nixl_mem_t mem_type = DRAM_SEG;
    constexpr uint32_t seed = 0x5a3c;

    std::vector<MemBuffer> local_buffers, remote_buffers;
    createRegisteredMem(getAgent(0), size, count, mem_type, local_buffers);
    createRegisteredMem(getAgent(1), size, count, mem_type, remote_buffers);
    fillPayloads(remote_buffers, seed);
    fillPayloads(local_buffers, 0);
    exchangeMD(0, 1);

    nixlXferReqH *req = nullptr;
    ASSERT_EQ(NIXL_SUCCESS,
              getAgent(0).createXferReq(NIXL_READ,
                                        makeDescList<nixlBasicDesc>(local_buffers, mem_type),
                                        makeDescList<nixlBasicDesc>(remote_buffers, mem_type),
                                        getAgentName(1),
                                        req));
    nixl_status_t status = getAgent(0).postXferReq(req);
    ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));

    ASSERT_EQ(NIXL_SUCCESS, getAgent(0).invalidateRemoteMD(getAgentName(1)));
    ASSERT_TRUE(wait_until_true([&]() {
        if (status == NIXL_IN_PROG) {
            status = getAgent(0).getXferStatus(req);
            if (!isProgressThreadEnabled()) {
                nixl_notifs_t notifs;
                getAgent(1).getNotifs(notifs);
            }
        }
        return status != NIXL_IN_PROG;
    }));
    ASSERT_EQ(NIXL_SUCCESS, status);
    checkPayloads(local_buffers, seed);

    // Reloading the peer must not allow reposting the stale request handle.
    exchangeMD(0, 1);
    {
        const LogIgnoreGuard lig("invalidated or re-registered after");
        EXPECT_EQ(NIXL_ERR_NOT_FOUND, getAgent(0).postXferReq(req));
    }
    ASSERT_EQ(NIXL_SUCCESS, getAgent(0).releaseXferReq(req));

    // A fresh request against the reloaded registration succeeds.
    fillPayloads(local_buffers, 0);
    ASSERT_EQ(NIXL_SUCCESS,
              getAgent(0).createXferReq(NIXL_READ,
                                        makeDescList<nixlBasicDesc>(local_buffers, mem_type),
                                        makeDescList<nixlBasicDesc>(remote_buffers, mem_type),
                                        getAgentName(1),
                                        req));
    status = getAgent(0).postXferReq(req);
    ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
    ASSERT_TRUE(wait_until_true([&]() {
        if (status == NIXL_IN_PROG) {
            status = getAgent(0).getXferStatus(req);
            if (!isProgressThreadEnabled()) {
                nixl_notifs_t notifs;
                getAgent(1).getNotifs(notifs);
            }
        }
        return status != NIXL_IN_PROG;
    }));
    ASSERT_EQ(NIXL_SUCCESS, status);
    checkPayloads(local_buffers, seed);
    EXPECT_EQ(NIXL_SUCCESS, getAgent(0).releaseXferReq(req));

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), local_buffers, mem_type);
    deregisterMem(getAgent(1), remote_buffers, mem_type);
}

TEST_P(TestTransfer, EmptyNotificationPayload) {
    constexpr size_t repeat = 16;
    constexpr size_t num_threads = 2;
    doNotificationTest(
        getAgent(0), getAgentName(0), getAgent(1), getAgentName(1), repeat, num_threads, "");
}

// Waits on a completion monitor for notifying requests. The largest one is split
// by a thread pool.
TEST_P(TestTransfer, CompletionMonitorWaitAll) {
    constexpr size_t size = 64;
    constexpr uint32_t posts = 2;
    constexpr nixl_mem_t mem_type = DRAM_SEG;
    const std::string notif = "monitored";

    struct transfer {
        std::vector<MemBuffer> local, remote;
        nixlXferReqH *req = nullptr;
    };

    std::vector<transfer> transfers(3);
    size_t count = 1;
    for (auto &xfer : transfers) {
        createRegisteredMem(getAgent(0), size, count, mem_type, xfer.local);
        createRegisteredMem(getAgent(1), size, count, mem_type, xfer.remote);
        count *= 8;
    }
    exchangeMD(0, 1);

    nixlCompletionMonitor monitor(getAgent(0));
    nixl_opt_args_t opts;
    opts.notif = notif;
    opts.monitor = &monitor;
    for (auto &xfer : transfers) {
        ASSERT_EQ(NIXL_SUCCESS,
                  getAgent(0).createXferReq(NIXL_WRITE,
                                            makeDescList<nixlBasicDesc>(xfer.local, mem_type),
                                            makeDescList<nixlBasicDesc>(xfer.remote, mem_type),
                                            getAgentName(1),
                                            xfer.req));
    }

    if (!isProgressThreadEnabled() || (getBackendName() != "UCX")) {
        const LogIgnoreGuard lig("does not support completion monitors");
        EXPECT_EQ(NIXL_ERR_NOT_SUPPORTED, getAgent(0).postXferReq(transfers[0].req, &opts));
        EXPECT_EQ(0u, monitor.size());
    } else {
        std::vector<nixlXferCompletion> done;
        for (uint32_t seed = 1; seed <= posts; ++seed) {
            std::vector<nixlXferReqH *> posted, returned;
            for (const auto &xfer : transfers) {
                fillPayloads(xfer.local, seed);
                const nixl_status_t status = getAgent(0).postXferReq(xfer.req, &opts);
                ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
                posted.push_back(xfer.req);
            }
            EXPECT_EQ(transfers.size(), monitor.size());
            ASSERT_EQ(NIXL_SUCCESS, monitor.waitAll(done, std::chrono::seconds(30)));
            for (const auto &completion : done) {
                EXPECT_EQ(NIXL_SUCCESS, completion.status);
                returned.push_back(completion.req);
            }
            EXPECT_THAT(returned, testing::UnorderedElementsAreArray(posted));
            for (const auto &xfer : transfers) {
                checkPayloads(xfer.remote, seed);
            }
        }
        verifyNotifs(getAgent(1), getAgentName(0), posts * transfers.size(), notif);
    }

    for (const auto &xfer : transfers) {
        EXPECT_EQ(NIXL_SUCCESS, getAgent(0).releaseXferReq(xfer.req));
    }
    invalidateMD(0, 1);
    for (const auto &xfer : transfers) {
        deregisterMem(getAgent(0), xfer.local, mem_type);
        deregisterMem(getAgent(1), xfer.remote, mem_type);
    }
}

// Collects completions like an event loop, which polls the monitor descriptor
TEST_P(TestTransfer, CompletionMonitorDescriptor) {
    if (!isProgressThreadEnabled() || (getBackendName() != "UCX")) {
        GTEST_SKIP() << "Completion monitors need UCX with a progress thread";
    }
    constexpr size_t size = 64;
    constexpr size_t count = 4;
    constexpr nixl_mem_t mem_type = DRAM_SEG;

    std::vector<MemBuffer> local, remote;
    createRegisteredMem(getAgent(0), size, count, mem_type, local);
    createRegisteredMem(getAgent(1), size, count, mem_type, remote);
    exchangeMD(0, 1);

    nixlCompletionMonitor monitor(getAgent(0));
    nixl_opt_args_t opts;
    opts.monitor = &monitor;
    std::set<nixlXferReqH *> pending;
    for (size_t i = 0; i < count; ++i) {
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(NIXL_SUCCESS,
                  getAgent(0).createXferReq(NIXL_WRITE,
                                            makeDescList<nixlBasicDesc>({local[i]}, mem_type),
                                            makeDescList<nixlBasicDesc>({remote[i]}, mem_type),
                                            getAgentName(1),
                                            req));
        const nixl_status_t status = getAgent(0).postXferReq(req, &opts);
        ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
        pending.insert(req);
    }

    std::vector<nixlXferCompletion> done;
    while (!pending.empty()) {
        pollfd pfd = {monitor.fd(), POLLIN, 0};
        ASSERT_EQ(1, poll(&pfd, 1, 30000));
        const nixl_status_t status = monitor.waitAny(done, std::chrono::milliseconds(0));
        ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
        for (const auto &completion : done) {
            EXPECT_EQ(NIXL_SUCCESS, completion.status);
            if (pending.erase(completion.req) == 1) {
                EXPECT_EQ(NIXL_SUCCESS, getAgent(0).releaseXferReq(completion.req));
            } else {
                ADD_FAILURE() << "the monitor returned a request twice";
            }
        }
    }
    EXPECT_EQ(0u, monitor.size());

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), local, mem_type);
    deregisterMem(getAgent(1), remote, mem_type);
}

// TCP with small socket buffers: an agent that does not progress holds back a
// large notification sent to it
class TestTransferTcp : public TestTransfer {
protected:
    void
    SetUp() override {
        // On a host with NVIDIA GPUs, NIXL rejects transports without CUDA support
        env.addVar("UCX_TLS",
                   (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy");
        env.addVar("UCX_TCP_SNDBUF", "65536");
        env.addVar("UCX_TCP_RCVBUF", "65536");
        TestTransfer::SetUp();
    }
};

TEST_P(TestTransferTcp, ReleaseRefusedUntilNotificationIsSent) {
    constexpr size_t size = 4096;
    constexpr uint32_t seed = 1;
    // Far more than the sockets take from an idle receiver
    const std::string notif(16 * 1024 * 1024, 'n');
    nixlAgent &sender = getAgent(0);
    nixlAgent &receiver = getAgent(1);

    std::vector<MemBuffer> src_buffers, dst_buffers;
    createRegisteredMem(sender, size, 1, DRAM_SEG, src_buffers);
    createRegisteredMem(receiver, size, 1, DRAM_SEG, dst_buffers);
    exchangeMD(0, 1);
    fillPayloads(src_buffers, seed);
    fillPayloads(dst_buffers, 0);

    nixl_opt_args_t extra_params;
    extra_params.notif = notif;
    nixlXferReqH *xfer_req = nullptr;
    ASSERT_EQ(NIXL_SUCCESS,
              sender.createXferReq(NIXL_WRITE,
                                   makeDescList<nixlBasicDesc>(src_buffers, DRAM_SEG),
                                   makeDescList<nixlBasicDesc>(dst_buffers, DRAM_SEG),
                                   getAgentName(1),
                                   xfer_req,
                                   &extra_params));
    ASSERT_EQ(NIXL_IN_PROG, sender.postXferReq(xfer_req));

    // Progress both agents until the data is in place. The receiver acknowledges
    // the data only then, so the notification is not sent yet.
    nixl_notifs_t notifs;
    ASSERT_TRUE(wait_until_true([&]() {
        EXPECT_EQ(NIXL_SUCCESS, receiver.getNotifs(notifs));
        if (findPayloadMismatch(dst_buffers, seed) == dst_buffers.size()) {
            return true;
        }
        EXPECT_EQ(NIXL_IN_PROG, sender.getXferStatus(xfer_req));
        return false;
    }));

    // Only the sender progresses: the notification goes out, and the idle
    // receiver holds it back, unless the sockets take all of it
    nixl_status_t status = NIXL_IN_PROG;
    for (int i = 0; (i < 100) && (status == NIXL_IN_PROG); ++i) {
        status = sender.getXferStatus(xfer_req);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool held = (status == NIXL_IN_PROG);
    if (held) {
        ASSERT_EQ(NIXL_ERR_REPOST_ACTIVE, sender.releaseXferReq(xfer_req));
    }

    // Once the receiver progresses, the transfer is done
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        ASSERT_EQ(NIXL_SUCCESS, receiver.getNotifs(notifs));
        status = sender.getXferStatus(xfer_req);
    }
    ASSERT_EQ(NIXL_SUCCESS, status);
    EXPECT_EQ(NIXL_SUCCESS, sender.releaseXferReq(xfer_req));

    const std::string sender_name = getAgentName(0);
    ASSERT_TRUE(wait_until_true([&]() {
        EXPECT_EQ(NIXL_SUCCESS, receiver.getNotifs(notifs));
        return !notifs[sender_name].empty();
    }));
    ASSERT_EQ(1u, notifs[sender_name].size());
    EXPECT_TRUE(notifs[sender_name].front() == notif)
        << "received " << notifs[sender_name].front().size() << " bytes";

    invalidateMD(0, 1);
    deregisterMem(sender, src_buffers, DRAM_SEG);
    deregisterMem(receiver, dst_buffers, DRAM_SEG);
    if (!held) {
        GTEST_SKIP() << "the notification was sent before the receiver progressed";
    }
}

NIXL_INSTANTIATE_TEST(ucx_no_pt, TestTransferTcp, "UCX", false, 2, 0, "");

class TestListener : public TestTransfer {};

TEST_P(TestListener, CommSize) {
    std::vector<MemBuffer> buffers;
    createRegisteredMem(getAgent(1), 64, 10000, DRAM_SEG, buffers);
    auto status = fetchRemoteMD(0, 1);
    ASSERT_EQ(NIXL_SUCCESS, status);
    ASSERT_TRUE(
        wait_until_true([&]() { return checkRemoteMD(0, 1) == NIXL_SUCCESS; }));
    deregisterMem(getAgent(1), buffers, DRAM_SEG);
}

NIXL_INSTANTIATE_TEST(ucx, TestListener, "UCX", true, 1, 0, "");

TEST_P(TestTransferTelemetry, GetXferTelemetryFile) {
    env.addVar("NIXL_TELEMETRY_ENABLE", "y");
    env.addVar("NIXL_TELEMETRY_DIR", "/tmp/");
    runTelemetryTransferTest(1024, NIXL_SUCCESS, false);
}

TEST_P(TestTransferTelemetry, GetXferTelemetryAPI) {
    // Telemetry explicitly enabled via NIXL_TELEMETRY_ENABLE=y but with no sink
    // (no NIXL_TELEMETRY_DIR/EXPORTER) collects in-process via the collect-only
    // NOP fallback, so getXferTelemetry() still works.
    env.addVar("NIXL_TELEMETRY_ENABLE", "y");
    runTelemetryTransferTest(1024, NIXL_SUCCESS, false);
}

TEST_P(TestTransferTelemetry, GetXferTelemetryCaptureNoSink) {
    // Telemetry requested only via capture_telemetry=true (no
    // NIXL_TELEMETRY_ENABLE, no sink): the in-process NOP fallback keeps
    // getXferTelemetry() working.
    runTelemetryTransferTest(1024, NIXL_SUCCESS, true);
}

TEST_P(TestTransferTelemetry, GetXferTelemetryAPICfg) {
    // An explicit disabled environment variable overrides agent config telemetry.
    env.addVar("NIXL_TELEMETRY_ENABLE", "n");

    const LogIgnoreGuard lig("ignoring telemetry requested through agent config");

    runTelemetryTransferTest(1024, NIXL_ERR_NO_TELEMETRY, true);

    EXPECT_EQ(lig.getIgnoredCount(), 2);
}

TEST_P(TestTransferTelemetry, GetXferTelemetryDisabled) {
    env.addVar("NIXL_TELEMETRY_ENABLE", "n");
    const LogIgnoreGuard lig("cannot return values when telemetry is not enabled");
    runTelemetryTransferTest(512, NIXL_ERR_NO_TELEMETRY, false);
    EXPECT_LE(lig.getIgnoredCount(), 1);
}

NIXL_INSTANTIATE_TEST(ucx, TestTransfer, "UCX", true, 2, 0, "");
NIXL_INSTANTIATE_TEST(ucx_no_pt, TestTransfer, "UCX", false, 2, 0, "");
NIXL_INSTANTIATE_TEST(ucx_threadpool, TestTransfer, "UCX", true, 6, 4, "");
NIXL_INSTANTIATE_TEST(ucx_threadpool_no_pt, TestTransfer, "UCX", false, 6, 4, "");
#ifdef HAVE_MOONCAKE
NIXL_INSTANTIATE_TEST(mooncake, TestTransfer, "MOONCAKE", false, 1, 0, "");
NIXL_INSTANTIATE_TEST(mooncake_threadpool, TestTransfer, "MOONCAKE", false, 1, 4, "");
#endif

#ifdef HAVE_UCX_SGL_API

NIXL_INSTANTIATE_TEST_SGL(ucx_sgl, TestTransfer, "UCX", true, 2, 0, "");
NIXL_INSTANTIATE_TEST_SGL(ucx_sgl_no_pt, TestTransfer, "UCX", false, 2, 0, "");
NIXL_INSTANTIATE_TEST_SGL(ucx_sgl_threadpool, TestTransfer, "UCX", true, 6, 4, "");
NIXL_INSTANTIATE_TEST_SGL(ucx_sgl_threadpool_no_pt, TestTransfer, "UCX", false, 6, 4, "");
#endif

NIXL_INSTANTIATE_TEST(ucx_telemetry, TestTransferTelemetry, "UCX", true, 2, 0, "");
NIXL_INSTANTIATE_TEST(ucx_telemetry_no_pt, TestTransferTelemetry, "UCX", false, 2, 0, "");
NIXL_INSTANTIATE_TEST(ucx_telemetry_threadpool, TestTransferTelemetry, "UCX", true, 6, 4, "");
NIXL_INSTANTIATE_TEST(ucx_telemetry_threadpool_no_pt,
                      TestTransferTelemetry,
                      "UCX",
                      false,
                      6,
                      4,
                      "");

#if defined(NIXL_TRACE_ENABLED)
// End-to-end test with real agents and the NVTX trace backend active. It passes
// standalone (NVTX ranges are no-op stubs with no profiler attached) and is also
// the binary profiled under nsys to capture the NVTX timeline as an artifact.
class TestTransferTracing : public TestTransfer {
protected:
    // False when this build did not produce libtrace_backend_nvtx.so.
    static bool nvtxPluginAvailable_;

    // The NVTX backend is an on-demand plugin (libtrace_backend_nvtx.so); point
    // the manager at its build-tree location once for the whole suite. Guarded so
    // a build without the NVTX plugin doesn't log a missing-directory error, and
    // added a single time so re-entry across instantiations doesn't warn about a
    // duplicate directory.
    static void
    SetUpTestSuite() {
        static bool added = false;
        if (added) {
            nvtxPluginAvailable_ = true;
            return;
        }
        const std::string nvtx_plugin_dir = std::string(BUILD_DIR) + "/src/plugins/tracing/nvtx";
        if (std::filesystem::exists(nvtx_plugin_dir)) {
            const LogIgnoreGuard registered("Plugin directory already registered");
            nixlPluginManager::getInstance().addPluginDirectory(nvtx_plugin_dir);
            added = true;
            nvtxPluginAvailable_ = true;
        } else {
            nvtxPluginAvailable_ = false;
        }
    }

    void
    SetUp() override {
        // Nothing to validate without the plugin -- skip instead of running blind.
        if (!nvtxPluginAvailable_) {
            GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
        }
        // Activate NVTX tracing before the agents are created (the constructor
        // reads NIXL_TRACE_BACKENDS). Keep telemetry off.
        env.addVar("NIXL_TELEMETRY_ENABLE", "n");
        env.addVar("NIXL_TRACE_BACKENDS", "nvtx");
        if (std::getenv("NVTX_INJECTION64_PATH") == nullptr) {
            env.addVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1");
        }
        for (size_t i = 0; i < 2; i++) {
            addAgent(i);
        }
    }

    void
    runTracingTransferTest() {
        constexpr size_t size = 4096;
        constexpr size_t count = 4;
        // A few iterations so the captured NVTX timeline shows repeated ranges.
        constexpr size_t repeat = 8;
        constexpr size_t num_threads = 1;

        std::vector<MemBuffer> src_buffers, dst_buffers;
        createRegisteredMem(getAgent(0), size, count, DRAM_SEG, src_buffers);
        createRegisteredMem(getAgent(1), size, count, DRAM_SEG, dst_buffers);

        exchangeMD(0, 1);
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            doTransfer(getAgent(0),
                       getAgentName(0),
                       getAgent(1),
                       getAgentName(1),
                       op,
                       size,
                       count,
                       repeat,
                       num_threads,
                       DRAM_SEG,
                       src_buffers,
                       DRAM_SEG,
                       dst_buffers,
                       NIXL_ERR_NO_TELEMETRY,
                       "notification",
                       true);
        }
        invalidateMD(0, 1);
        deregisterMem(getAgent(0), src_buffers, DRAM_SEG);
        deregisterMem(getAgent(1), dst_buffers, DRAM_SEG);
    }
};

bool TestTransferTracing::nvtxPluginAvailable_ = false;

TEST_P(TestTransferTracing, NvtxTransferLoop) {
    runTracingTransferTest();
}

// Exercises the genNotif/getNotifs trace call sites under active NVTX.
TEST_P(TestTransferTracing, NvtxNotifications) {
    doNotificationTest(getAgent(0),
                       getAgentName(0),
                       getAgent(1),
                       getAgentName(1),
                       /*repeat=*/4,
                       /*num_threads=*/1);
}

// Exercises loadRemoteMD via direct metadata blob exchange (exchangeMD path).
TEST_P(TestTransferTracing, NvtxMetadataExchange) {
    constexpr size_t size = 4096;
    constexpr size_t count = 1;

    std::vector<MemBuffer> src_buffers, dst_buffers;
    createRegisteredMem(getAgent(0), size, count, DRAM_SEG, src_buffers);
    createRegisteredMem(getAgent(1), size, count, DRAM_SEG, dst_buffers);

    exchangeMD(0, 1);

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), src_buffers, DRAM_SEG);
    deregisterMem(getAgent(1), dst_buffers, DRAM_SEG);
}

// Single clean pass through every traced agent op in lifecycle order, so the
// nsys capture is an easy-to-narrate demo timeline (see the demo plan in
// docs/proposals/shared-tracing-api-plan.md). makeConnection is invoked
// explicitly: the loop/notif tests connect implicitly via exchangeMD, so the
// Connection span would otherwise never appear on the timeline.
TEST_P(TestTransferTracing, NvtxDemoWalkthrough) {
    constexpr size_t size = 4096;
    constexpr size_t count = 1;

    std::vector<MemBuffer> src_buffers, dst_buffers;
    createRegisteredMem(getAgent(0), size, count, DRAM_SEG, src_buffers);
    createRegisteredMem(getAgent(1), size, count, DRAM_SEG, dst_buffers);

    exchangeMD(0, 1);

    ASSERT_EQ(getAgent(0).makeConnection(getAgentName(1)), NIXL_SUCCESS);

    doTransfer(getAgent(0),
               getAgentName(0),
               getAgent(1),
               getAgentName(1),
               NIXL_WRITE,
               size,
               count,
               /*repeat=*/1,
               /*num_threads=*/1,
               DRAM_SEG,
               src_buffers,
               DRAM_SEG,
               dst_buffers);

    ASSERT_EQ(getAgent(0).genNotif(getAgentName(1), "nixl::demo"), NIXL_SUCCESS);
    // Drain the notification until it is actually delivered, so no UCX active
    // message is left in flight at teardown (a canceled AM logs a warning).
    constexpr int max_drain_polls = 1000;
    constexpr std::chrono::milliseconds drain_poll_interval{10};
    nixl_notifs_t notif_map;
    for (int i = 0; i < max_drain_polls; ++i) {
        ASSERT_EQ(getAgent(0).getNotifs(notif_map), NIXL_SUCCESS);
        ASSERT_EQ(getAgent(1).getNotifs(notif_map), NIXL_SUCCESS);
        if (!notif_map[getAgentName(0)].empty()) {
            break;
        }
        std::this_thread::sleep_for(drain_poll_interval);
    }
    ASSERT_FALSE(notif_map[getAgentName(0)].empty());

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), src_buffers, DRAM_SEG);
    deregisterMem(getAgent(1), dst_buffers, DRAM_SEG);
}

NIXL_INSTANTIATE_TEST(ucx_tracing, TestTransferTracing, "UCX", true, 2, 0, "");
NIXL_INSTANTIATE_TEST(ucx_tracing_no_pt, TestTransferTracing, "UCX", false, 2, 0, "");

// Auto-enable path (NIX-1576): with NIXL_TRACE_BACKENDS unset, a process running
// under Nsight Systems (nsys injects NVTX_INJECTION64_PATH) must activate the
// NVTX backend on its own. Reuses TestTransferTracing's plugin-dir registration
// and transfer body; only the environment differs.
class TestTransferTracingNsysAuto : public TestTransferTracing {
protected:
    void
    SetUp() override {
        if (!nvtxPluginAvailable_) {
            GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
        }
        env.addVar("NIXL_TELEMETRY_ENABLE", "n");
        // Leave NIXL_TRACE_BACKENDS unset so the NVTX backend can only come from
        // nsys auto-enable. Under a real nsys run NVTX_INJECTION64_PATH is already
        // set (real injection library) -- don't clobber it. Otherwise simulate an
        // nsys process; the path need not exist, as the NVTX runtime falls back to
        // no-op ranges when injection is absent.
        if (std::getenv("NVTX_INJECTION64_PATH") == nullptr) {
            env.addVar("NVTX_INJECTION64_PATH", "/nonexistent/libInjectionNvtx64.so");
            env.addVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1");
        }
        for (size_t i = 0; i < 2; i++) {
            addAgent(i);
        }
    }
};

TEST_P(TestTransferTracingNsysAuto, AutoEnabledTransferLoop) {
    runTracingTransferTest();
}

NIXL_INSTANTIATE_TEST(ucx_tracing_nsys_auto, TestTransferTracingNsysAuto, "UCX", true, 2, 0, "");

class TestTransferTracingSampled : public TestTransferTracing {
protected:
    void
    SetUp() override {
        env.addVar("NIXL_TRACE_SAMPLE_RATIO", "1");
        TestTransferTracing::SetUp();
    }
};

TEST_P(TestTransferTracingSampled, NotifyingWritePostedTwice) {
    constexpr size_t size = 4096;
    constexpr size_t posts = 2;
    const std::string notif_msg = "notification";

    std::vector<MemBuffer> src_buffers, dst_buffers;
    createRegisteredMem(getAgent(0), size, 1, DRAM_SEG, src_buffers);
    createRegisteredMem(getAgent(1), size, 1, DRAM_SEG, dst_buffers);
    exchangeMD(0, 1);

    nixl_opt_args_t extra_params;
    extra_params.notif = notif_msg;
    nixlXferReqH *xfer_req = nullptr;
    ASSERT_EQ(getAgent(0).createXferReq(NIXL_WRITE,
                                        makeDescList<nixlBasicDesc>(src_buffers, DRAM_SEG),
                                        makeDescList<nixlBasicDesc>(dst_buffers, DRAM_SEG),
                                        getAgentName(1),
                                        xfer_req,
                                        &extra_params),
              NIXL_SUCCESS);
    ASSERT_TRUE(xfer_req->traceable().requestIdentity().context.sampled());
    ASSERT_NE(*xfer_req->traceable().requestIdentity().requestId, 0u);
    RecordProperty("xfer_request_id",
                   std::to_string(*xfer_req->traceable().requestIdentity().requestId));

    for (size_t post = 0; post < posts; ++post) {
        nixl_status_t status = getAgent(0).postXferReq(xfer_req);
        ASSERT_TRUE(wait_until_true([&]() {
            if (status == NIXL_IN_PROG) {
                status = getAgent(0).getXferStatus(xfer_req);
            }
            return status != NIXL_IN_PROG;
        }));
        ASSERT_EQ(status, NIXL_SUCCESS);
    }
    ASSERT_EQ(getAgent(0).releaseXferReq(xfer_req), NIXL_SUCCESS);
    verifyNotifs(getAgent(1), getAgentName(0), posts, notif_msg, {}, &getAgent(0));

    invalidateMD(0, 1);
    deregisterMem(getAgent(0), src_buffers, DRAM_SEG);
    deregisterMem(getAgent(1), dst_buffers, DRAM_SEG);
}

NIXL_INSTANTIATE_TEST(ucx_tracing_sampled, TestTransferTracingSampled, "UCX", true, 2, 0, "");
#endif

TEST(InvalidatedTransferMock, KeepsMetadataUntilRelease) {
    using testing::_;
    using testing::Return;

    testing::NiceMock<mocks::GMockBackendEngine> local_engine, remote_engine;
    nixlAgentConfig cfg;
    cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    auto local_agent = std::make_unique<nixlAgent>("local_agent", cfg);
    auto remote_agent = std::make_unique<nixlAgent>("remote_agent", cfg);

    nixl_b_params_t local_params, remote_params;
    local_engine.SetToParams(local_params);
    remote_engine.SetToParams(remote_params);
    nixlBackendH *local_backend = nullptr, *remote_backend = nullptr;
    ASSERT_EQ(local_agent->createBackend(GetMockBackendName(), local_params, local_backend),
              NIXL_SUCCESS);
    ASSERT_EQ(remote_agent->createBackend(GetMockBackendName(), remote_params, remote_backend),
              NIXL_SUCCESS);

    std::vector<char> local_buf(1024), remote_buf(1024);
    const nixlBasicDesc local_desc(
        reinterpret_cast<uintptr_t>(local_buf.data()), local_buf.size(), 0);
    const nixlBasicDesc remote_desc(
        reinterpret_cast<uintptr_t>(remote_buf.data()), remote_buf.size(), 0);
    nixl_reg_dlist_t local_reg(DRAM_SEG), remote_reg(DRAM_SEG);
    local_reg.addDesc(nixlBlobDesc(local_desc, ""));
    remote_reg.addDesc(nixlBlobDesc(remote_desc, ""));
    nixl_opt_args_t local_opt, remote_opt;
    local_opt.backends.push_back(local_backend);
    remote_opt.backends.push_back(remote_backend);
    ASSERT_EQ(local_agent->registerMem(local_reg, &local_opt), NIXL_SUCCESS);
    ASSERT_EQ(remote_agent->registerMem(remote_reg, &remote_opt), NIXL_SUCCESS);

    nixl_blob_t remote_md;
    std::string remote_name;
    ASSERT_EQ(remote_agent->getLocalMD(remote_md), NIXL_SUCCESS);
    nixlBackendMD remote_backend_md(false);
    EXPECT_CALL(local_engine, loadRemoteMD(_, DRAM_SEG, _, _))
        .WillOnce(
            testing::DoAll(testing::SetArgReferee<3>(&remote_backend_md), Return(NIXL_SUCCESS)));
    ASSERT_EQ(local_agent->loadRemoteMD(remote_md, remote_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t local_xfer(DRAM_SEG), remote_xfer(DRAM_SEG);
    local_xfer.addDesc(local_desc);
    remote_xfer.addDesc(remote_desc);
    nixlDlistH *local_dlist = nullptr, *remote_dlist = nullptr;
    ASSERT_EQ(local_agent->prepXferDlist(local_xfer, local_dlist), NIXL_SUCCESS);
    ASSERT_EQ(local_agent->prepXferDlist(remote_name, remote_xfer, remote_dlist), NIXL_SUCCESS);
    const std::vector<int> indices{0};

    nixlBackendReqH backend_req;
    EXPECT_CALL(local_engine, prepXfer(_, _, _, _, _, _))
        .WillOnce(testing::DoAll(testing::SetArgReferee<4>(&backend_req), Return(NIXL_SUCCESS)));
    nixlXferReqH *req = nullptr;
    ASSERT_EQ(
        local_agent->makeXferReq(NIXL_READ, *local_dlist, indices, *remote_dlist, indices, req),
        NIXL_SUCCESS);
    EXPECT_CALL(local_engine, postXfer(_, _, _, _, _, _)).WillOnce(Return(NIXL_IN_PROG));
    ASSERT_EQ(local_agent->postXferReq(req), NIXL_IN_PROG);

    EXPECT_CALL(local_engine, unloadMD(_)).Times(0);
    ASSERT_EQ(local_agent->invalidateRemoteMD(remote_name), NIXL_SUCCESS);

    EXPECT_CALL(local_engine, checkXfer(&backend_req))
        .WillOnce(Return(NIXL_IN_PROG))
        .WillOnce(Return(NIXL_IN_PROG))
        .WillOnce(Return(NIXL_SUCCESS));
    EXPECT_EQ(local_agent->getXferStatus(req), NIXL_IN_PROG);
    EXPECT_CALL(local_engine, releaseReqH(_)).Times(0);
    ASSERT_EQ(local_agent->releaseXferReq(req), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_EQ(local_agent->getXferStatus(req), NIXL_SUCCESS);
    {
        const LogIgnoreGuard lig("invalidated or re-registered after");
        EXPECT_CALL(local_engine, estimateXferCost).Times(0);
        std::chrono::microseconds duration{}, err_margin{};
        nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
        EXPECT_EQ(local_agent->estimateXferCost(req, duration, err_margin, method),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(local_agent->postXferReq(req), NIXL_ERR_NOT_FOUND);
        nixlXferReqH *stale = nullptr;
        EXPECT_EQ(local_agent->makeXferReq(
                      NIXL_READ, *local_dlist, indices, *remote_dlist, indices, stale),
                  NIXL_ERR_NOT_FOUND);
    }
    EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_engine));

    {
        const LogIgnoreGuard lig("could not release transfer request");
        EXPECT_CALL(local_engine, releaseReqH(&backend_req)).WillOnce(Return(NIXL_ERR_BACKEND));
        EXPECT_CALL(local_engine, unloadMD(_)).Times(0);
        ASSERT_EQ(local_agent->releaseXferReq(req), NIXL_ERR_REPOST_ACTIVE);
    }
    EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_engine));

    testing::Sequence cleanup;
    EXPECT_CALL(local_engine, releaseReqH(&backend_req))
        .InSequence(cleanup)
        .WillOnce(Return(NIXL_SUCCESS));
    EXPECT_CALL(local_engine, unloadMD(&remote_backend_md))
        .InSequence(cleanup)
        .WillOnce(Return(NIXL_SUCCESS));
    ASSERT_EQ(local_agent->releaseXferReq(req), NIXL_SUCCESS);
    EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_engine));

    EXPECT_EQ(local_agent->releasedDlistH(local_dlist), NIXL_SUCCESS);
    EXPECT_EQ(local_agent->releasedDlistH(remote_dlist), NIXL_SUCCESS);
    EXPECT_EQ(local_agent->deregisterMem(local_reg, &local_opt), NIXL_SUCCESS);
    EXPECT_EQ(remote_agent->deregisterMem(remote_reg, &remote_opt), NIXL_SUCCESS);
    local_agent.reset();
    remote_agent.reset();
}

} // namespace gtest
