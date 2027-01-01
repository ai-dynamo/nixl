/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "transfer_request.h"
#include "ucx_backend.h"
#include "ucx_utils.h"

#include <gtest/gtest.h>

#include <algorithm>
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

TEST(UcxDedicatedTarget, SelectsRemoteAddressByWorkerRole) {
    using nixl::ucx::selectTargetAddress;
    constexpr size_t shared = 2;
    std::vector<std::string> addresses{"shared", "first", "second"};
    EXPECT_EQ(selectTargetAddress(addresses, 0, shared), "shared");
    EXPECT_EQ(selectTargetAddress(addresses, 1, shared), "shared");
    EXPECT_EQ(selectTargetAddress(addresses, 2, shared), "first");
    EXPECT_EQ(selectTargetAddress(addresses, 3, shared), "second");
    EXPECT_EQ(selectTargetAddress(addresses, 4, shared), "first");

    std::vector<std::string> legacy{"only"};
    EXPECT_EQ(selectTargetAddress(legacy, 2, shared), "only");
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

TEST(UcxDedicatedTarget, IncomingWriteWhileSplitNotificationIsPending) {
    gtest::ScopedEnv env;
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    env.addVar("UCX_TLS", "tcp,cuda_copy");
    env.addVar("UCX_TCP_SNDBUF", "65536");
    env.addVar("UCX_TCP_RCVBUF", "65536");
    const gtest::LogIgnoreGuard efa_warning(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    const gtest::LogIgnoreGuard ib_warning(
        "IB device\\(s\\) were detected, but accelerated IB support was not found");

    constexpr size_t size = 4096;
    std::vector<char> source(size, 'a'), incoming(size, 0);
    std::vector<char> outgoing(2 * size, 'b'), sink(2 * size, 0);
    nixlAgentConfig cfg;
    cfg.useProgThread = true;
    nixlAgent a("writer", cfg);
    nixlAgent b("busy_target", cfg);
    cfg.useProgThread = false;
    nixlAgent c("manual_target", cfg);
    nixlBackendH *backend = nullptr;
    const nixl_b_params_t sender{{"num_threads", "1"}, {"split_batch_size", "1"}};
    const nixl_b_params_t target{
        {"num_threads", "2"}, {"split_batch_size", "2"}, {"advertise_dedicated_workers", "1"}};
    ASSERT_EQ(a.createBackend("UCX", sender, backend), NIXL_SUCCESS);
    ASSERT_EQ(b.createBackend("UCX", target, backend), NIXL_SUCCESS);
    ASSERT_EQ(c.createBackend("UCX", {}, backend), NIXL_SUCCESS);

    const auto src = reinterpret_cast<uintptr_t>(source.data());
    const auto dst = reinterpret_cast<uintptr_t>(incoming.data());
    const auto out = reinterpret_cast<uintptr_t>(outgoing.data());
    const auto end = reinterpret_cast<uintptr_t>(sink.data());
    nixl_reg_dlist_t ra(DRAM_SEG), rb(DRAM_SEG), rc(DRAM_SEG);
    ra.addDesc(nixlBlobDesc(src, size, 0));
    rb.addDesc(nixlBlobDesc(dst, size, 0));
    rb.addDesc(nixlBlobDesc(out, 2 * size, 0));
    rc.addDesc(nixlBlobDesc(end, 2 * size, 0));
    ASSERT_EQ(a.registerMem(ra), NIXL_SUCCESS);
    ASSERT_EQ(b.registerMem(rb), NIXL_SUCCESS);
    ASSERT_EQ(c.registerMem(rc), NIXL_SUCCESS);
    std::string md, b_name, c_name;
    ASSERT_EQ(b.getLocalMD(md), NIXL_SUCCESS);
    ASSERT_NE(md.find("NIXL-UCX-TARGETS-1:"), std::string::npos);
    ASSERT_EQ(a.loadRemoteMD(md, b_name), NIXL_SUCCESS);
    ASSERT_EQ(c.getLocalMD(md), NIXL_SUCCESS);
    ASSERT_EQ(b.loadRemoteMD(md, c_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t ab_src(DRAM_SEG), ab_dst(DRAM_SEG), bc_src(DRAM_SEG), bc_dst(DRAM_SEG);
    ab_src.addDesc(nixlBasicDesc(src, size, 0));
    ab_dst.addDesc(nixlBasicDesc(dst, size, 0));
    for (size_t i = 0; i < 2; ++i) {
        bc_src.addDesc(nixlBasicDesc(out + i * size, size, 0));
        bc_dst.addDesc(nixlBasicDesc(end + (1 - i) * size, size, 0));
    }
    nixlXferReqH *ab = nullptr, *bc = nullptr;
    ASSERT_EQ(a.createXferReq(NIXL_WRITE, ab_src, ab_dst, b_name, ab), NIXL_SUCCESS);
    ASSERT_EQ(b.createXferReq(NIXL_WRITE, bc_src, bc_dst, c_name, bc), NIXL_SUCCESS);
    nixl_opt_args_t opts;
    opts.notif = std::string(16 * 1024 * 1024, 'n');
    ASSERT_EQ(b.postXferReq(bc, &opts), NIXL_IN_PROG);

    // Stop progressing C once both chunks arrive. B's notification exceeds the TCP buffers.
    using Clock = std::chrono::steady_clock;
    auto deadline = Clock::now() + std::chrono::seconds(10);
    nixl_notifs_t notifs;
    while (sink != outgoing && Clock::now() < deadline) {
        ASSERT_EQ(c.getNotifs(notifs), NIXL_SUCCESS);
    }
    ASSERT_EQ(sink, outgoing);
    ASSERT_EQ(b.getXferStatus(bc), NIXL_IN_PROG);

    // A's write must complete without any further progress on C.
    auto status = a.postXferReq(ab);
    deadline = Clock::now() + std::chrono::seconds(10);
    while (status == NIXL_IN_PROG && Clock::now() < deadline) {
        status = a.getXferStatus(ab);
    }
    EXPECT_EQ(status, NIXL_SUCCESS);
    EXPECT_EQ(b.getXferStatus(bc), NIXL_IN_PROG);

    deadline = Clock::now() + std::chrono::seconds(30);
    auto busy = NIXL_IN_PROG;
    while ((busy == NIXL_IN_PROG || notifs.empty() || status == NIXL_IN_PROG) &&
           Clock::now() < deadline) {
        ASSERT_EQ(c.getNotifs(notifs), NIXL_SUCCESS);
        if (busy == NIXL_IN_PROG) {
            busy = b.getXferStatus(bc);
        }
        if (status == NIXL_IN_PROG) {
            status = a.getXferStatus(ab);
        }
    }
    ASSERT_EQ(busy, NIXL_SUCCESS);
    ASSERT_EQ(status, NIXL_SUCCESS);
    EXPECT_EQ(incoming, source);
    ASSERT_EQ(notifs[b_name].size(), 1u);
    EXPECT_TRUE(notifs[b_name].front() == *opts.notif);
    EXPECT_EQ(a.releaseXferReq(ab), NIXL_SUCCESS);
    EXPECT_EQ(b.releaseXferReq(bc), NIXL_SUCCESS);
    EXPECT_EQ(a.deregisterMem(ra), NIXL_SUCCESS);
    EXPECT_EQ(b.deregisterMem(rb), NIXL_SUCCESS);
    EXPECT_EQ(c.deregisterMem(rc), NIXL_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(SingleAndComposite, UcxRequestRelease, testing::Values(0, 2));

class UcxFailedChunk : public testing::TestWithParam<bool> {};

/** A failed chunk must not release the reads of the other chunks while they are in progress. */
TEST_P(UcxFailedChunk, FailsAfterOtherChunksComplete) {
    gtest::ScopedEnv env;
    // TCP READ has no asynchronous data progress on the target. Withholding target
    // progress keeps the reads pending. cuda_copy satisfies CUDA-enabled UCX validation.
    env.addVar("UCX_TLS", "tcp,cuda_copy");
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    env.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", GetParam() ? "y" : "n");
    const gtest::LogIgnoreGuard ib_warning(
        "IB device\\(s\\) were detected, but accelerated IB support was not found");
    const gtest::LogIgnoreGuard efa_warning(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    const gtest::LogIgnoreGuard mock_plugin_probe(
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so");
    const gtest::LogIgnoreGuard no_sgl(
        "NIXL_PLUGIN_UCX_SGL_ENABLE is set but NIXL was built without UCX SGL support");
    const gtest::LogIgnoreGuard in_progress(
        "request handle .* released with .* requests in progress");

    // Each chunk runs on its own dedicated worker, after the shared worker 0
    constexpr size_t num_chunks = 3;
    constexpr size_t num_workers = num_chunks + 1;
    constexpr size_t chunk_size = 4096;
    const std::vector<char> source(num_chunks * chunk_size, 'x');
    std::vector<char> destination(num_chunks * chunk_size, 0);
    nixlAgentConfig cfg;
    cfg.useProgThread = false;
    cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    nixlAgent target("failed_chunk_target", cfg);
    nixlAgent initiator("failed_chunk_initiator", cfg);
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(target.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    const nixl_b_params_t params{{"num_workers", std::to_string(num_workers)},
                                 {"num_threads", std::to_string(num_chunks)},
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
    for (size_t i = 0; i < num_chunks; ++i) {
        local.addDesc(nixlBasicDesc(destination_addr + i * chunk_size, chunk_size, 0));
        remote.addDesc(nixlBasicDesc(source_addr + i * chunk_size, chunk_size, 0));
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    nixl_notifs_t notifs;
    nixlXferReqH *request = nullptr;
    // Connect the endpoints of all the chunks
    ASSERT_EQ(initiator.createXferReq(NIXL_READ, local, remote, target_name, request),
              NIXL_SUCCESS);
    nixl_status_t status = initiator.postXferReq(request);
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        EXPECT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
        status = initiator.getXferStatus(request);
    }
    ASSERT_EQ(status, NIXL_SUCCESS);
    ASSERT_EQ(initiator.releaseXferReq(request), NIXL_SUCCESS);
    std::fill(destination.begin(), destination.end(), 0);

    // The endpoint of the last chunk fails, so that chunk fails to post
    nixlDlistH *remote_side = nullptr;
    ASSERT_EQ(initiator.prepXferDlist(target_name, remote, remote_side), NIXL_SUCCESS);
    const auto *remote_md = static_cast<const nixlUcxPublicMetadata *>(
        (*remote_side->descs.begin()->second)[0].metadataP);
    const auto &failed_ep = remote_md->conn->getEp(num_workers - 1);
    failed_ep->err_cb(failed_ep->getEp(), UCS_ERR_CONNECTION_RESET);
    ASSERT_EQ(initiator.releasedDlistH(remote_side), NIXL_SUCCESS);

    ASSERT_EQ(initiator.createXferReq(NIXL_READ, local, remote, target_name, request),
              NIXL_SUCCESS);
    status = initiator.postXferReq(request);
    const auto hold_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < hold_end)) {
        status = initiator.getXferStatus(request);
    }
    EXPECT_EQ(status, NIXL_IN_PROG) << "the failure was reported while the other chunks read";

    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        EXPECT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
        status = initiator.getXferStatus(request);
    }
    EXPECT_EQ(status, NIXL_ERR_REMOTE_DISCONNECT);
    const auto healthy_end = destination.begin() + (num_chunks - 1) * chunk_size;
    EXPECT_TRUE(std::all_of(destination.begin(), healthy_end, [](char c) { return c == 'x'; }));
    EXPECT_EQ(initiator.releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(0, in_progress.getIgnoredCount());

    EXPECT_EQ(initiator.deregisterMem(destination_regs), NIXL_SUCCESS);
    EXPECT_EQ(target.deregisterMem(source_regs), NIXL_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(SglOffload, UcxFailedChunk, testing::Bool());

} // namespace
