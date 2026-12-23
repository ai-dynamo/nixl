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
#include "nixl.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace {

class UcxRequestRelease : public testing::TestWithParam<size_t> {};

/** Exercise retained ownership over TCP without counting unobserved refusal as coverage. */
TEST_P(UcxRequestRelease, ActiveReadRemainsPollableAfterRefusedRelease) {
    gtest::ScopedEnv env;
    // TCP READ has no asynchronous data progress on the target. Withholding target
    // progress keeps the request pending. cuda_copy satisfies CUDA-enabled UCX validation.
    env.addVar("UCX_TLS", "tcp,cuda_copy");
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    const gtest::LogIgnoreGuard ib_warning(
        "IB device\\(s\\) were detected, but accelerated IB support was not found");
    const gtest::LogIgnoreGuard efa_warning(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    const gtest::LogIgnoreGuard mock_plugin_probe(
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so");

    constexpr size_t chunk_size = 4096;
    const std::vector<char> source(2 * chunk_size, 'x');
    std::vector<char> destination(2 * chunk_size, 0);
    nixlAgentConfig cfg;
    cfg.useProgThread = false;
    cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    nixlAgent target("release_target", cfg);
    nixlAgent initiator("release_initiator", cfg);
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(target.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    const nixl_b_params_t params{{"num_threads", std::to_string(GetParam())},
                                 {"split_batch_size", "0"}};
    ASSERT_EQ(initiator.createBackend("UCX", params, backend), NIXL_SUCCESS);

    const auto source_addr = reinterpret_cast<uintptr_t>(source.data());
    const auto destination_addr = reinterpret_cast<uintptr_t>(destination.data());
    nixl_reg_dlist_t source_regs(DRAM_SEG), destination_regs(DRAM_SEG);
    source_regs.addDesc(nixlBlobDesc(source_addr, source.size(), 0));
    destination_regs.addDesc(nixlBlobDesc(destination_addr, destination.size(), 0));
    ASSERT_EQ(target.registerMem(source_regs), NIXL_SUCCESS);
    ASSERT_EQ(initiator.registerMem(destination_regs), NIXL_SUCCESS);
    std::string metadata, target_name;
    ASSERT_EQ(target.getLocalMD(metadata), NIXL_SUCCESS);
    ASSERT_EQ(initiator.loadRemoteMD(metadata, target_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (size_t i = 0; i < 2; ++i) {
        local.addDesc(nixlBasicDesc(destination_addr + i * chunk_size, chunk_size, 0));
        remote.addDesc(nixlBasicDesc(source_addr + i * chunk_size, chunk_size, 0));
    }
    nixlXferReqH *request = nullptr;
    // A prepared request that was never posted must remain immediately releasable.
    ASSERT_EQ(initiator.createXferReq(NIXL_READ, local, remote, target_name, request),
              NIXL_SUCCESS);
    ASSERT_EQ(initiator.releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_EQ(initiator.createXferReq(NIXL_READ, local, remote, target_name, request),
              NIXL_SUCCESS);
    const nixl_status_t post_status = initiator.postXferReq(request);
    ASSERT_TRUE(post_status == NIXL_IN_PROG || post_status == NIXL_SUCCESS);

    bool saw_refusal = false;
    if (post_status == NIXL_IN_PROG) {
        for (size_t attempt = 0; attempt < 3; ++attempt) {
            const nixl_status_t release_status = initiator.releaseXferReq(request);
            if (release_status == NIXL_SUCCESS) {
                request = nullptr; // Success invalidates the handle; never poll it again.
                break;
            }
            ASSERT_EQ(release_status, NIXL_ERR_REPOST_ACTIVE);
            saw_refusal = true;
            const auto polled = initiator.getXferStatus(request);
            ASSERT_TRUE(polled == NIXL_IN_PROG || polled == NIXL_SUCCESS);
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    nixl_notifs_t notifs;
    nixl_status_t status = request ? initiator.getXferStatus(request) : NIXL_SUCCESS;
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        EXPECT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
        status = initiator.getXferStatus(request);
    }
    ASSERT_EQ(status, NIXL_SUCCESS);
    ASSERT_EQ(destination, source);
    if (request) {
        ASSERT_EQ(initiator.releaseXferReq(request), NIXL_SUCCESS);
    }
    EXPECT_EQ(initiator.deregisterMem(destination_regs), NIXL_SUCCESS);
    EXPECT_EQ(target.deregisterMem(source_regs), NIXL_SUCCESS);
    if (!saw_refusal) {
        GTEST_SKIP() << "transfer completed before a pending release refusal was observable";
    }
}

TEST(UcxDedicatedTarget, RejectsAdvertisementWithoutDedicatedWorkers) {
    gtest::ScopedEnv env;
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    nixlAgentConfig cfg;
    cfg.useProgThread = true;
    nixlAgent target("invalid_target", cfg);
    nixlBackendH *backend = nullptr;
    const nixl_b_params_t params{{"num_threads", "0"}, {"advertise_dedicated_workers", "1"}};
    const gtest::LogIgnoreGuard invalid(
        "Failed to create engine: advertise_dedicated_workers must be 0 or 1 and requires");
    const gtest::LogIgnoreGuard failed("backend creation failed for 'UCX'");
    EXPECT_EQ(target.createBackend("UCX", params, backend), NIXL_ERR_BACKEND);
    EXPECT_EQ(invalid.getIgnoredCount(), 1u);
}

TEST(UcxDedicatedTarget, PassiveTcpWriteWithUnequalWorkerCounts) {
    gtest::ScopedEnv env;
    env.addVar("UCX_TLS", "tcp,cuda_copy");
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    const gtest::LogIgnoreGuard efa_warning(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    constexpr size_t chunk = 65536;
    std::vector<char> source(8 * chunk, 0), destination(source.size(), 0);
    nixlAgentConfig cfg;
    cfg.useProgThread = true;
    nixlAgent target("passive_target", cfg);
    nixlAgent initiator("active_sender", cfg);
    nixlBackendH *backend = nullptr;
    const nixl_b_params_t receiver{{"num_threads", "2"}, {"advertise_dedicated_workers", "1"}};
    const nixl_b_params_t sender{{"num_threads", "4"}, {"split_batch_size", "4"}};
    ASSERT_EQ(target.createBackend("UCX", receiver, backend), NIXL_SUCCESS);
    ASSERT_EQ(initiator.createBackend("UCX", sender, backend), NIXL_SUCCESS);
    const auto src = reinterpret_cast<uintptr_t>(source.data());
    const auto dst = reinterpret_cast<uintptr_t>(destination.data());
    nixl_reg_dlist_t a(DRAM_SEG), b(DRAM_SEG);
    a.addDesc(nixlBlobDesc(src, source.size(), 0));
    b.addDesc(nixlBlobDesc(dst, destination.size(), 0));
    ASSERT_EQ(initiator.registerMem(a), NIXL_SUCCESS);
    ASSERT_EQ(target.registerMem(b), NIXL_SUCCESS);
    std::string metadata, name;
    ASSERT_EQ(target.getLocalMD(metadata), NIXL_SUCCESS);
    ASSERT_NE(metadata.find("NIXL-UCX-TARGETS-1:"), std::string::npos);
    ASSERT_EQ(initiator.loadRemoteMD(metadata, name), NIXL_SUCCESS);
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (size_t i = 0; i < 8; ++i) {
        source[i * chunk] = static_cast<char>(i + 1);
        local.addDesc(nixlBasicDesc(src + i * chunk, chunk, 0));
        remote.addDesc(nixlBasicDesc(dst + (7 - i) * chunk, chunk, 0));
    }
    nixlXferReqH *request = nullptr;
    ASSERT_EQ(initiator.createXferReq(NIXL_WRITE, local, remote, name, request), NIXL_SUCCESS);
    nixl_opt_args_t opts;
    opts.notif = "split-write-complete";
    auto status = initiator.postXferReq(request, &opts);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
        status = initiator.getXferStatus(request);
    }
    ASSERT_EQ(status, NIXL_SUCCESS);
    nixl_notifs_t notifs;
    while (notifs.empty() && std::chrono::steady_clock::now() < deadline) {
        ASSERT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
    }
    ASSERT_EQ(notifs.count("active_sender"), 1u);
    EXPECT_EQ(notifs.at("active_sender"), std::vector<nixl_blob_t>{"split-write-complete"});
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(destination[i * chunk], 8 - i);
    }
    ASSERT_EQ(initiator.releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(initiator.deregisterMem(a), NIXL_SUCCESS);
    EXPECT_EQ(target.deregisterMem(b), NIXL_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(SingleAndComposite, UcxRequestRelease, testing::Values(0, 2));

} // namespace
