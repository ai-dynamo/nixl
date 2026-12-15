/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cerrno>
#include <net/if.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <random>
#include "absl/cleanup/cleanup.h"
#include "nixl.h"
#include "common.h"
#include "common/nixl_log.h"
#include "common/scoped_fd.h"

// Used to avoid failures when etcd is not available
#if HAVE_ETCD
#define VERIFY_ETCD_MODE()                                                                  \
    do {                                                                                    \
        const char *etcd_endpoints = std::getenv("NIXL_ETCD_ENDPOINTS");                    \
        if (!etcd_endpoints || !*etcd_endpoints) {                                          \
            GTEST_SKIP() << "NIXL_ETCD_ENDPOINTS is empty or not set, skipping etcd tests"; \
            return;                                                                         \
        }                                                                                   \
    } while (0)
#else
#define VERIFY_ETCD_MODE()                                                         \
    do {                                                                           \
        GTEST_SKIP() << "NIXL compiled without etcd support, skipping etcd tests"; \
        return;                                                                    \
    } while (0)
#endif

namespace gtest {
namespace metadata_exchange {
class MemBuffer {
public:
    explicit MemBuffer(size_t size) : vec_(size) {}

    operator uintptr_t() const
    {
        return reinterpret_cast<uintptr_t>(vec_.data());
    }

    nixlBasicDesc getBasicDesc() const
    {
        return nixlBasicDesc(static_cast<uintptr_t>(*this), vec_.size(), dev_id_);
    }

    nixlBlobDesc getBlobDesc() const
    {
        return nixlBlobDesc(getBasicDesc(), "");
    }

    size_t getSize() const
    {
        return vec_.size();
    }

private:
    std::vector<std::byte> vec_;
    constexpr static uint64_t dev_id_ = 0;
};

class MetadataExchangeTestFixture : public testing::Test {

    struct AgentContext {
        static constexpr size_t BUFF_COUNT_ = 5;
        static constexpr size_t BUFF_SIZE_ = 1024;

        std::unique_ptr<nixlAgent> agent;
        const std::string name;
        const std::string ip = "127.0.0.1";
        const int port;
        nixlBackendH *backend_handle = nullptr;
        std::vector<MemBuffer> buffers;

        AgentContext(std::unique_ptr<nixlAgent> agent, std::string name, int port) :
            agent(std::move(agent)), name(std::move(name)), port(port)
        {
        }

        void createAgentBackend()
        {
            ASSERT_EQ(agent->createBackend("UCX", {}, backend_handle), NIXL_SUCCESS);
            ASSERT_NE(backend_handle, nullptr);
        }

        void initAndRegisterBuffers(size_t count, size_t size)
        {
            for (size_t i = 0; i < count; i++) {
                buffers.emplace_back(size);
            }

            nixl_reg_dlist_t dlist(DRAM_SEG);
            for (const auto &buffer : buffers) {
                dlist.addDesc(buffer.getBlobDesc());
            }

            // Ignore EFA hardware mismatch warning
            const gtest::LogIgnoreGuard lig_efa_warn(
                "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");

            ASSERT_EQ(agent->registerMem(dlist), NIXL_SUCCESS);
        }

        void initDefault() {
            createAgentBackend();
            initAndRegisterBuffers(BUFF_COUNT_, BUFF_SIZE_);
        }
    };

protected:

    void SetUp() override
    {
        // Create two agents
        for (int i = 0; i < AGENT_COUNT_; i++) {
            const auto port = PortAllocator::next_tcp_port();
            std::string name = "agent_" + std::to_string(i);
            nixlAgentConfig cfg;
            cfg.useListenThread = true;
            cfg.listenPort = port;
            cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT;

            auto agent = std::make_unique<nixlAgent>(name, cfg);

            agents_.emplace_back(std::move(agent), std::move(name), port);
        }
    }

    void TearDown() override
    {
        // Destroying an agent does not require invalidating its metadata, so the
        // fixture does not do it: a test that publishes metadata invalidates it
        // through the same route it published on.
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        agents_.clear();
    }

    void initAgentsDefault()
    {
        for (auto &agent : agents_) {
            agent.initDefault();
        }
    }

    static constexpr int AGENT_COUNT_ = 2;

    std::vector<AgentContext> agents_;
};

TEST_F(MetadataExchangeTestFixture, GetLocalAndLoadRemote) {
    initAgentsDefault();

    nixl_xfer_dlist_t dlist(DRAM_SEG);
    for (const auto &buffer : agents_[1].buffers) {
        dlist.addDesc(buffer.getBasicDesc());
    }

    std::string remote_name;
    nixl_blob_t md;

    auto &src = agents_[1];
    auto &dst = agents_[0];

    ASSERT_EQ(src.agent->getLocalMD(md), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, dlist), NIXL_SUCCESS);

    // Invalidate
    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, dlist), NIXL_ERR_NOT_FOUND);

    // Remote does not exist so cannot invalidate
    ASSERT_NE(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, LoadRemoteWithErrors) {
    auto &src = agents_[0];
    auto &dst = agents_[1];

    src.initDefault();

    std::string remote_name;
    nixl_blob_t md;

    ASSERT_EQ(src.agent->getLocalMD(md), NIXL_SUCCESS);

    // No backend on dst agent
    {
        const LogIgnoreGuard lig("loadRemoteMD: no common backend found");

        ASSERT_NE(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
        ASSERT_NE(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

        EXPECT_EQ(lig.getIgnoredCount(), 1);
    }

    dst.initDefault();

    // Invalid metadata
    {
        const LogIgnoreGuard lig1("Deserialization failed, missing nixlSerDes tag");
        const LogIgnoreGuard lig2("loadRemoteMD: failed to deserialize remote metadata");

        ASSERT_NE(dst.agent->loadRemoteMD("invalid", remote_name), NIXL_SUCCESS);

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    }

    // Remote does not exist so cannot invalidate
    ASSERT_NE(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, GetLocalPartialAndLoadRemote) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    std::string remote_name;
    nixl_blob_t md;

    // Step 1: Get and load connection info

    ASSERT_EQ(src.agent->getLocalPartialMD({DRAM_SEG}, md, nullptr), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    // Step 2: Get partial metadata for agent 0 buffers except the last one

    nixl_reg_dlist_t valid_descs(DRAM_SEG);
    for (size_t i = 0; i < src.buffers.size() - 1; i++) {
        valid_descs.addDesc(src.buffers[i].getBlobDesc());
    }
    nixl_reg_dlist_t invalid_descs(DRAM_SEG);
    invalid_descs.addDesc(src.buffers.back().getBlobDesc());

    ASSERT_EQ(src.agent->getLocalPartialMD(valid_descs, md, nullptr), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, invalid_descs.trim()), NIXL_ERR_NOT_FOUND);

    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);

    // Step 3: Get and load again but with extra params

    nixl_opt_args_t extra_params;
    extra_params.backends.push_back(src.backend_handle);
    extra_params.includeConnInfo = true;

    ASSERT_EQ(src.agent->getLocalPartialMD(valid_descs, md, &extra_params), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, invalid_descs.trim()), NIXL_ERR_NOT_FOUND);

    // Step 4: add the last buffer to the valid descriptors

    valid_descs.addDesc(src.buffers.back().getBlobDesc());

    ASSERT_EQ(src.agent->getLocalPartialMD(valid_descs, md, nullptr), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
}

static void
postReadAndWait(nixlAgent &reader, nixlAgent &source, nixlXferReqH *request) {
    auto status = reader.postXferReq(request);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    nixl_notifs_t notifs;
    nixl_status_t progress = NIXL_SUCCESS;
    while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
        const auto ret = source.getNotifs(notifs);
        if (ret != NIXL_SUCCESS) {
            progress = ret;
        }
        status = reader.getXferStatus(request);
    }
    // UCX cannot cancel an active read. Fixture teardown would free its buffers.
    NIXL_ASSERT_ALWAYS(status != NIXL_IN_PROG) << "UCX read still active at the test deadline";
    EXPECT_EQ(progress, NIXL_SUCCESS);
    ASSERT_EQ(status, NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, ReadAfterFullAndPartialRefresh) {
    initAgentsDefault();
    auto &src = agents_[0];
    auto &dst = agents_[1];

    nixl_reg_dlist_t first(DRAM_SEG);
    first.addDesc(src.buffers[0].getBlobDesc());
    nixl_opt_args_t opts;
    opts.includeConnInfo = true;
    nixl_blob_t partial, full;
    std::string peer;
    ASSERT_EQ(src.agent->getLocalPartialMD(first, partial, &opts), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->loadRemoteMD(partial, peer), NIXL_SUCCESS);

    nixlXferReqH *requests[2]{};
    absl::Cleanup release = [&] {
        for (auto *request : requests) {
            if (request) {
                EXPECT_EQ(dst.agent->releaseXferReq(request), NIXL_SUCCESS);
            }
        }
    };
    auto prepareRead = [&](unsigned i) {
        const auto source = src.buffers[i].getBasicDesc();
        fillPayload(reinterpret_cast<void *>(source.addr), source.len, i, 123);
        nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
        local.addDesc(dst.buffers[i].getBasicDesc());
        remote.addDesc(source);
        ASSERT_EQ(dst.agent->createXferReq(NIXL_READ, local, remote, peer, requests[i]),
                  NIXL_SUCCESS);
    };
    ASSERT_NO_FATAL_FAILURE(prepareRead(0));

    // The full snapshot adds buffer 1. Replaying the older partial snapshot must keep both.
    ASSERT_EQ(src.agent->getLocalMD(full), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->loadRemoteMD(full, peer), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->loadRemoteMD(partial, peer), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(prepareRead(1));

    for (unsigned i = 0; i < 2; ++i) {
        ASSERT_NO_FATAL_FAILURE(postReadAndWait(*dst.agent, *src.agent, requests[i]));
        const auto dest = dst.buffers[i].getBasicDesc();
        EXPECT_TRUE(checkPayload(reinterpret_cast<const void *>(dest.addr), dest.len, i, 123));
    }
}

TEST_F(MetadataExchangeTestFixture, GetLocalPartialWithErrors) {
    auto &src = agents_[0];
    auto &dst = agents_[1];

    src.initDefault();

    std::string remote_name;
    nixl_blob_t md;

    // Case 1: Use unregistered descriptors
    MemBuffer unregistered_buffer(1024);
    nixl_reg_dlist_t unregistered_descs(DRAM_SEG);
    unregistered_descs.addDesc(unregistered_buffer.getBlobDesc());

    {
        const LogIgnoreGuard lig("getLocalPartialMD: serialization failed");

        ASSERT_NE(src.agent->getLocalPartialMD(unregistered_descs, md, nullptr), NIXL_SUCCESS);

        EXPECT_EQ(lig.getIgnoredCount(), 1);
    }

    // Case 2: Attempt to load connection info on agent without backend
    ASSERT_EQ(src.agent->getLocalPartialMD({DRAM_SEG}, md, nullptr), NIXL_SUCCESS);

    // Agent 1 has no backend
    {
        const LogIgnoreGuard lig("loadRemoteMD: no common backend found");

        ASSERT_NE(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);

        EXPECT_EQ(lig.getIgnoredCount(), 1);
    }

    // Case 3: Attempt to load metadata without connection info

    dst.initDefault();

    nixl_reg_dlist_t valid_descs(DRAM_SEG);
    for (const auto& buffer : src.buffers) {
        valid_descs.addDesc(buffer.getBlobDesc());
    }

    ASSERT_EQ(src.agent->getLocalPartialMD(valid_descs, md, nullptr), NIXL_SUCCESS);

    // Agent 1 has no connection info of agent 0
    {
        const LogIgnoreGuard lig("loadRemoteMD: error loading remote metadata for agent 'agent_0' "
                                 "with status NIXL_ERR_NOT_FOUND");

        ASSERT_NE(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);

        EXPECT_EQ(lig.getIgnoredCount(), 1);
    }

    // Case 4: Attempt to reload connection info with changed metadata

    md.clear();
    ASSERT_EQ(src.agent->getLocalPartialMD({DRAM_SEG}, md, nullptr), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    // Change the metadata before loading
    {
        const LogIgnoreGuard lig("loadRemoteMD: error loading connection info for backend 'UCX' "
                                 "with status NIXL_ERR_NOT_ALLOWED");

        md[100] += 1;
        ASSERT_NE(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);

        EXPECT_EQ(lig.getIgnoredCount(), 1);
    }
}

TEST_F(MetadataExchangeTestFixture, RejectsTruncatedMetadataThenLoadsCompleteBlob) {
    auto &src = agents_[0];
    auto &dst = agents_[1];
    src.createAgentBackend();
    dst.createAgentBackend();

    // With no registered buffers, the section count is the last field in the blob.
    nixl_blob_t md;
    ASSERT_EQ(src.agent->getLocalMD(md), NIXL_SUCCESS);
    ASSERT_FALSE(md.empty());
    std::string remote_name;
    {
        const LogIgnoreGuard incomplete(
            "Deserialization of tag nixlSecElms failed for incomplete data");
        const LogIgnoreGuard rejected("loadRemoteMD: error loading remote metadata for agent '" +
                                      src.name + "' with status NIXL_ERR_MISMATCH");
        EXPECT_EQ(dst.agent->loadRemoteMD(md.substr(0, md.size() - 1), remote_name),
                  NIXL_ERR_MISMATCH);
        EXPECT_EQ(incomplete.getIgnoredCount(), 1u);
    }
    EXPECT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    EXPECT_EQ(remote_name, src.name);
    EXPECT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, LoadRemoteAfterSectionError) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    std::string remote_name;
    nixl_blob_t md;

    ASSERT_EQ(src.agent->getLocalMD(md), NIXL_SUCCESS);

    // Corrupt the memory section tag, so that the connection info loads and the section fails
    nixl_blob_t invalid_md = md;
    const size_t pos = invalid_md.find("nixlSecElms");
    ASSERT_NE(pos, nixl_blob_t::npos);
    invalid_md[pos] = 'X';

    const auto loadInvalidMD = [&]() {
        const LogIgnoreGuard lig1("Deserialization of tag nixlSecElms failed for tag mismatch");
        const LogIgnoreGuard lig2("loadRemoteMD: error loading remote metadata for agent 'agent_0' "
                                  "with status NIXL_ERR_MISMATCH");

        ASSERT_EQ(dst.agent->loadRemoteMD(invalid_md, remote_name), NIXL_ERR_MISMATCH);

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    };

    // Check both the memory section and the cached connection before invalidating anything.
    ASSERT_NO_FATAL_FAILURE(loadInvalidMD());
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);
    {
        const LogIgnoreGuard missing("makeConnection: metadata for remote agent '" + src.name +
                                     "' not found");
        ASSERT_EQ(dst.agent->makeConnection(src.name), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(missing.getIgnoredCount(), 1);
    }
    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_ERR_NOT_FOUND);

    ASSERT_EQ(dst.agent->loadRemoteMD(md, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    // A request prepared before the rejected refresh can still read the original registration.
    const auto source = src.buffers.front().getBasicDesc();
    const auto dest = dst.buffers.front().getBasicDesc();
    fillPayload(reinterpret_cast<void *>(source.addr), source.len, 0, 123);
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc(dest);
    remote.addDesc(source);
    nixlXferReqH *request = nullptr;
    ASSERT_EQ(dst.agent->createXferReq(NIXL_READ, local, remote, src.name, request), NIXL_SUCCESS);
    absl::Cleanup release = [&] { EXPECT_EQ(dst.agent->releaseXferReq(request), NIXL_SUCCESS); };

    ASSERT_NO_FATAL_FAILURE(loadInvalidMD());
    EXPECT_EQ(dst.agent->checkRemoteMD(src.name, remote), NIXL_SUCCESS);

    ASSERT_NO_FATAL_FAILURE(postReadAndWait(*dst.agent, *src.agent, request));
    EXPECT_TRUE(checkPayload(reinterpret_cast<const void *>(dest.addr), dest.len, 0, 123));
    std::move(release).Invoke();

    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, RollBackMiddleAndTailAfterRejectedRefresh) {
    initAgentsDefault();
    auto &src = agents_[0];
    auto &dst = agents_[1];
    std::vector<nixlBlobDesc> sorted;
    for (const auto &buf : src.buffers) {
        sorted.push_back(buf.getBlobDesc());
    }
    ASSERT_GE(sorted.size(), 4U);
    std::sort(sorted.begin(), sorted.end());

    nixl_reg_dlist_t keep(DRAM_SEG), update(DRAM_SEG);
    keep.addDesc(sorted[1]);
    for (const auto i : {0, 2, 3}) {
        update.addDesc(sorted[i]);
    }
    nixl_opt_args_t opts;
    opts.includeConnInfo = true;
    nixl_blob_t metadata;
    std::string peer;
    ASSERT_EQ(src.agent->getLocalPartialMD(keep, metadata, &opts), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->loadRemoteMD(metadata, peer), NIXL_SUCCESS);
    ASSERT_EQ(src.agent->getLocalPartialMD(update, metadata), NIXL_SUCCESS);
    // Keep the first two real UCX keys; make the final descriptor overlap the appended key.
    const auto last = sorted[3].nixlBasicDesc::serialize();
    const auto pos = metadata.find(last);
    ASSERT_NE(pos, std::string::npos);
    metadata.replace(
        pos, last.size(), nixlBasicDesc(sorted[2].addr + 1, sorted[2].len - 1, 0).serialize());
    const LogIgnoreGuard overlap("remote descriptor overlaps existing descriptor");
    const LogIgnoreGuard rejected("loadRemoteMD: error loading remote metadata for agent 'agent_0' "
                                  "with status NIXL_ERR_NOT_ALLOWED");
    EXPECT_EQ(dst.agent->loadRemoteMD(metadata, peer), NIXL_ERR_NOT_ALLOWED);
    EXPECT_EQ(dst.agent->checkRemoteMD(src.name, keep.trim()), NIXL_SUCCESS);
    for (const auto i : {0, 2}) {
        nixl_xfer_dlist_t query(DRAM_SEG);
        query.addDesc(sorted[i]);
        EXPECT_EQ(dst.agent->checkRemoteMD(src.name, query), NIXL_ERR_NOT_FOUND);
    }
}

TEST_F(MetadataExchangeTestFixture, RejectOverlappingRemoteDescriptor) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    constexpr size_t half_size = 1 << 16;
    std::vector<uint8_t> buffer(3 * half_size, 0x5a);
    std::vector<uint8_t> recv_buf(3 * half_size, 0);
    const auto prefix_addr = reinterpret_cast<uintptr_t>(buffer.data());
    const auto base_addr = prefix_addr + half_size;
    const auto recv_addr = reinterpret_cast<uintptr_t>(recv_buf.data());

    nixl_reg_dlist_t dst_reg(DRAM_SEG);
    dst_reg.addDesc(nixlBlobDesc(recv_addr, recv_buf.size(), 0));
    ASSERT_EQ(dst.agent->registerMem(dst_reg), NIXL_SUCCESS);
    absl::Cleanup dereg_dst = [&] { EXPECT_EQ(dst.agent->deregisterMem(dst_reg), NIXL_SUCCESS); };

    nixl_opt_args_t partial_args;
    partial_args.includeConnInfo = true;

    nixl_reg_dlist_t reg_half(DRAM_SEG);
    reg_half.addDesc(nixlBlobDesc(base_addr, half_size, 0));
    ASSERT_EQ(src.agent->registerMem(reg_half), NIXL_SUCCESS);

    nixl_blob_t md_half;
    ASSERT_EQ(src.agent->getLocalPartialMD(reg_half, md_half, &partial_args), NIXL_SUCCESS);

    std::string remote_name;
    ASSERT_EQ(dst.agent->loadRemoteMD(md_half, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    // Keep an unreleased transfer handle referencing reg_half on dst.
    nixl_xfer_dlist_t local_half(DRAM_SEG), remote_half(DRAM_SEG);
    local_half.addDesc(nixlBasicDesc(recv_addr, half_size, 0));
    remote_half.addDesc(nixlBasicDesc(base_addr, half_size, 0));
    nixlXferReqH *active_req = nullptr;
    ASSERT_EQ(dst.agent->createXferReq(NIXL_READ, local_half, remote_half, src.name, active_req),
              NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(postReadAndWait(*dst.agent, *src.agent, active_req));
    EXPECT_EQ(recv_buf[0], 0x5a);

    ASSERT_EQ(src.agent->deregisterMem(reg_half), NIXL_SUCCESS);
    fillPayload(buffer.data(), buffer.size(), 1, 77);

    nixl_reg_dlist_t reg_full(DRAM_SEG);
    // While active_req still pins reg_half, neither prefix_addr nor the wider base_addr
    // replacement may be committed.
    reg_full.addDesc(nixlBlobDesc(prefix_addr, half_size, 0));
    reg_full.addDesc(nixlBlobDesc(base_addr, 2 * half_size, 0));
    ASSERT_EQ(src.agent->registerMem(reg_full), NIXL_SUCCESS);

    nixl_blob_t md_full;
    ASSERT_EQ(src.agent->getLocalPartialMD(reg_full, md_full, &partial_args), NIXL_SUCCESS);

    {
        const LogIgnoreGuard lig1("remote descriptor overlaps active descriptor");
        const LogIgnoreGuard lig2("loadRemoteMD: error loading remote metadata for agent 'agent_0' "
                                  "with status NIXL_ERR_NOT_ALLOWED");

        ASSERT_EQ(dst.agent->loadRemoteMD(md_full, remote_name), NIXL_ERR_NOT_ALLOWED);
        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    }

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, reg_half.trim()), NIXL_SUCCESS);
    nixl_xfer_dlist_t prefix(DRAM_SEG);
    prefix.addDesc(nixlBasicDesc(prefix_addr, half_size, 0));
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, prefix), NIXL_ERR_NOT_FOUND);

    // Once the handle referencing reg_half is released, loadRemoteMD replaces the idle
    // descriptor in place without requiring invalidateRemoteMD.
    ASSERT_EQ(dst.agent->releaseXferReq(active_req), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->loadRemoteMD(md_full, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, reg_full.trim()), NIXL_SUCCESS);

    nixl_xfer_dlist_t local_full(DRAM_SEG);
    local_full.addDesc(nixlBasicDesc(recv_addr, half_size, 0));
    local_full.addDesc(nixlBasicDesc(recv_addr + half_size, 2 * half_size, 0));
    nixlXferReqH *full_req = nullptr;
    ASSERT_EQ(dst.agent->createXferReq(NIXL_READ, local_full, reg_full.trim(), src.name, full_req),
              NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(postReadAndWait(*dst.agent, *src.agent, full_req));
    EXPECT_TRUE(checkPayload(recv_buf.data(), recv_buf.size(), 1, 77));
    ASSERT_EQ(dst.agent->releaseXferReq(full_req), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
    ASSERT_EQ(src.agent->deregisterMem(reg_full), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, RepeatedSameAddressReregistrationKeepsSiblingHandleRepostable) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    constexpr size_t buf_size = 1 << 16;
    std::vector<uint8_t> src_a(buf_size, 0), src_b(buf_size, 0);
    std::vector<uint8_t> dst_a(buf_size, 0), dst_b(buf_size, 0);
    const auto addr_src_a = reinterpret_cast<uintptr_t>(src_a.data());
    const auto addr_src_b = reinterpret_cast<uintptr_t>(src_b.data());
    const auto addr_dst_a = reinterpret_cast<uintptr_t>(dst_a.data());
    const auto addr_dst_b = reinterpret_cast<uintptr_t>(dst_b.data());

    nixl_reg_dlist_t dst_reg(DRAM_SEG);
    dst_reg.addDesc(nixlBlobDesc(addr_dst_a, buf_size, 0));
    dst_reg.addDesc(nixlBlobDesc(addr_dst_b, buf_size, 0));
    ASSERT_EQ(dst.agent->registerMem(dst_reg), NIXL_SUCCESS);
    absl::Cleanup dereg_dst = [&] { EXPECT_EQ(dst.agent->deregisterMem(dst_reg), NIXL_SUCCESS); };

    nixl_reg_dlist_t reg_a(DRAM_SEG), reg_b(DRAM_SEG);
    reg_a.addDesc(nixlBlobDesc(addr_src_a, buf_size, 0));
    reg_b.addDesc(nixlBlobDesc(addr_src_b, buf_size, 0));
    ASSERT_EQ(src.agent->registerMem(reg_a), NIXL_SUCCESS);
    ASSERT_EQ(src.agent->registerMem(reg_b), NIXL_SUCCESS);

    nixl_opt_args_t conn_opts;
    conn_opts.includeConnInfo = true;
    nixl_blob_t md_init;
    std::string peer;
    ASSERT_EQ(src.agent->getLocalMD(md_init), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->loadRemoteMD(md_init, peer), NIXL_SUCCESS);

    // Persistent repostable handle on sibling buffer B stays live across all updates to A.
    nixl_xfer_dlist_t local_b(DRAM_SEG), remote_b(DRAM_SEG);
    local_b.addDesc(nixlBasicDesc(addr_dst_b, buf_size, 0));
    remote_b.addDesc(nixlBasicDesc(addr_src_b, buf_size, 0));
    nixlXferReqH *req_b = nullptr;
    ASSERT_EQ(dst.agent->createXferReq(NIXL_READ, local_b, remote_b, src.name, req_b),
              NIXL_SUCCESS);

    nixl_reg_dlist_t active_reg_a = reg_a;
    for (int round = 1; round <= 8; ++round) {
        ASSERT_EQ(src.agent->deregisterMem(active_reg_a), NIXL_SUCCESS);
        fillPayload(src_a.data(), buf_size, round, 31 + round);
        fillPayload(src_b.data(), buf_size, round, 91 + round);

        // Alternate between 1 full-buffer registration and 2 split half-buffer registrations
        // at the exact same virtual address range!
        active_reg_a.clear();
        if (round % 2 == 1) {
            active_reg_a.addDesc(nixlBlobDesc(addr_src_a, buf_size / 2, 0));
            active_reg_a.addDesc(nixlBlobDesc(addr_src_a + buf_size / 2, buf_size / 2, 0));
        } else {
            active_reg_a.addDesc(nixlBlobDesc(addr_src_a, buf_size, 0));
        }
        ASSERT_EQ(src.agent->registerMem(active_reg_a), NIXL_SUCCESS);

        nixl_blob_t md_a;
        ASSERT_EQ(src.agent->getLocalPartialMD(active_reg_a, md_a, &conn_opts), NIXL_SUCCESS);
        ASSERT_EQ(dst.agent->loadRemoteMD(md_a, peer), NIXL_SUCCESS);

        nixl_xfer_dlist_t local_a(DRAM_SEG), remote_a(DRAM_SEG);
        local_a.addDesc(nixlBasicDesc(addr_dst_a, buf_size / 2, 0));
        local_a.addDesc(nixlBasicDesc(addr_dst_a + buf_size / 2, buf_size / 2, 0));
        remote_a.addDesc(nixlBasicDesc(addr_src_a, buf_size / 2, 0));
        remote_a.addDesc(nixlBasicDesc(addr_src_a + buf_size / 2, buf_size / 2, 0));

        nixlXferReqH *req_a = nullptr;
        ASSERT_EQ(dst.agent->createXferReq(NIXL_READ, local_a, remote_a, src.name, req_a),
                  NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(postReadAndWait(*dst.agent, *src.agent, req_a));
        EXPECT_TRUE(checkPayload(dst_a.data(), buf_size, round, 31 + round));
        ASSERT_EQ(dst.agent->releaseXferReq(req_a), NIXL_SUCCESS);

        // Sibling persistent request req_b must remain repostable without re-creation!
        ASSERT_NO_FATAL_FAILURE(postReadAndWait(*dst.agent, *src.agent, req_b));
        EXPECT_TRUE(checkPayload(dst_b.data(), buf_size, round, 91 + round));
    }

    ASSERT_EQ(dst.agent->releaseXferReq(req_b), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
    ASSERT_EQ(src.agent->deregisterMem(active_reg_a), NIXL_SUCCESS);
    ASSERT_EQ(src.agent->deregisterMem(reg_b), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, SocketSendLocalAndInvalidateLocal) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    nixl_blob_t md;

    nixl_opt_args_t send_args;
    send_args.ipAddr = dst.ip;
    send_args.port = dst.port;

    ASSERT_EQ(src.agent->sendLocalMD(&send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(std::chrono::seconds(1));

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    ASSERT_EQ(src.agent->invalidateLocalMD(&send_args), NIXL_SUCCESS);

    // Send to invalid IP address, should not block the test
    const std::string ip_str = "10.10.10.10";
    const uint16_t port = 1234;
    const std::string port_str = std::to_string(port);
    send_args.ipAddr = ip_str;
    send_args.port = port;
    const LogIgnoreGuard lig(
        std::regex("\\[Peer: " + ip_str + ":" + port_str + "\\] connect failed with error:"));

    ASSERT_EQ(src.agent->sendLocalMD(&send_args), NIXL_SUCCESS);

    auto start_time = std::chrono::steady_clock::now();
    while (lig.getIgnoredCount() == 0 &&
           (std::chrono::steady_clock::now() - start_time < std::chrono::seconds(10))) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    EXPECT_GE(lig.getIgnoredCount(), 1);

    start_time = std::chrono::steady_clock::now();
    while (dst.agent->checkRemoteMD(src.name, {DRAM_SEG}) != NIXL_ERR_NOT_FOUND &&
           (std::chrono::steady_clock::now() - start_time < std::chrono::seconds(10))) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);

    // Stop the agent explicitly to ignore the retry connection failure logs.
    src.agent.reset();
}

TEST_F(MetadataExchangeTestFixture, SocketFetchRemoteAndInvalidateLocal) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    auto sleep_time = std::chrono::seconds(1);
    nixl_blob_t md;

    nixl_opt_args_t fetch_args;
    fetch_args.ipAddr = src.ip;
    fetch_args.port = src.port;

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &fetch_args), NIXL_SUCCESS);
    std::this_thread::sleep_for(sleep_time);
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    nixl_opt_args_t invalidate_args;
    invalidate_args.ipAddr = dst.ip;
    invalidate_args.port = dst.port;

    ASSERT_EQ(src.agent->invalidateLocalMD(&invalidate_args), NIXL_SUCCESS);
    std::this_thread::sleep_for(sleep_time);
    ASSERT_NE(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, SocketClosesOnPeerEOF) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    const auto wait_for = [](const auto &done) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!done() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return done();
    };

    const LogMessageCounter disconnects("disconnected, closing its metadata socket");

    // Fetching leaves dst connected to src's listener.
    nixl_opt_args_t fetch_args;
    fetch_args.ipAddr = src.ip;
    fetch_args.port = src.port;

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &fetch_args), NIXL_SUCCESS);
    ASSERT_TRUE(
        wait_for([&] { return dst.agent->checkRemoteMD(src.name, {DRAM_SEG}) == NIXL_SUCCESS; }));

    // An idle peer stays connected until it sends EOF.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    ASSERT_EQ(disconnects.count(), 0u);

    // Destroying the peer agent closes its end; src must drop the socket.
    dst.agent.reset();
    EXPECT_TRUE(wait_for([&] { return disconnects.count() == 1; }))
        << "The listener did not close the disconnected peer's socket";
}

TEST_F(MetadataExchangeTestFixture, SocketExchangeIPv6) {
    nixl::scopedFd fd(socket(AF_INET6, SOCK_STREAM, 0));
    if (!fd.valid() &&
        (errno == EAFNOSUPPORT || errno == EPROTONOSUPPORT || errno == EACCES || errno == EPERM)) {
        GTEST_SKIP() << "IPv6 is unavailable";
    }
    ASSERT_TRUE(fd.valid());
    const int v6only = 0;
    const int option_result =
        setsockopt(fd.get(), IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
    if (option_result < 0 && errno == ENOPROTOOPT) {
        GTEST_SKIP() << "Dual-stack IPv6 sockets are unavailable";
    }
    ASSERT_EQ(option_result, 0);

    sockaddr_in6 loopback{};
    loopback.sin6_family = AF_INET6;
    loopback.sin6_addr = in6addr_loopback;
    const int bind_result =
        bind(fd.get(), reinterpret_cast<sockaddr *>(&loopback), sizeof(loopback));
    const int bind_error = errno;
    fd.reset();
    if (bind_result < 0 &&
        (bind_error == EADDRNOTAVAIL || bind_error == EADDRINUSE || bind_error == EACCES ||
         bind_error == EPERM)) {
        GTEST_SKIP() << "IPv6 loopback is unavailable";
    }
    ASSERT_EQ(bind_result, 0);

    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];
    nixl_opt_args_t args;
    args.ipAddr = "::1";
    args.port = src.port;

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &args), NIXL_SUCCESS);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    const auto scope_id = if_nametoindex("lo");
    ASSERT_NE(scope_id, 0);
    args.ipAddr = "::1%" + std::to_string(scope_id);
    ASSERT_EQ(dst.agent->sendLocalMD(&args), NIXL_SUCCESS);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    ASSERT_EQ(src.agent->checkRemoteMD(dst.name, {DRAM_SEG}), NIXL_SUCCESS);

    args.port = dst.port;
    ASSERT_EQ(src.agent->invalidateLocalMD(&args), NIXL_SUCCESS);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);
}

TEST_F(MetadataExchangeTestFixture, SocketSendPartialLocal) {
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    auto sleep_time = std::chrono::seconds(1);
    nixl_blob_t md;

    nixl_opt_args_t send_args;
    send_args.ipAddr = dst.ip;
    send_args.port = dst.port;

    // Step 1: Get and load connection info

    ASSERT_EQ(src.agent->sendLocalPartialMD({DRAM_SEG}, &send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    // Step 2: Get partial metadata for agent 0 buffers except the last one

    nixl_reg_dlist_t valid_descs(DRAM_SEG);
    for (size_t i = 0; i < src.buffers.size() - 1; i++) {
        valid_descs.addDesc(src.buffers[i].getBlobDesc());
    }
    nixl_reg_dlist_t invalid_descs(DRAM_SEG);
    invalid_descs.addDesc(src.buffers.back().getBlobDesc());

    ASSERT_EQ(src.agent->sendLocalPartialMD(valid_descs, &send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, invalid_descs.trim()), NIXL_ERR_NOT_FOUND);

    ASSERT_EQ(src.agent->invalidateLocalMD(&send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    // Step 3: Get and load again but with additional extra params

    send_args.backends.push_back(src.backend_handle);
    send_args.includeConnInfo = true;

    ASSERT_EQ(src.agent->sendLocalPartialMD(valid_descs, &send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, invalid_descs.trim()), NIXL_ERR_NOT_FOUND);

    ASSERT_EQ(src.agent->invalidateLocalMD(&send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);
}

TEST_F(MetadataExchangeTestFixture, SocketSendLocalPartialWithErrors) {
    auto &src = agents_[0];
    auto &dst = agents_[1];

    src.initDefault();

    nixl_blob_t md;

    nixl_opt_args_t send_args;
    send_args.ipAddr = dst.ip;
    send_args.port = dst.port;

    // Case 1: Use unregistered descriptors
    MemBuffer unregistered_buffer(1024);
    nixl_reg_dlist_t unregistered_descs(DRAM_SEG);
    unregistered_descs.addDesc(unregistered_buffer.getBlobDesc());

    {
        // The serialization failure is still surfaced by getLocalPartialMD; the
        // public method now delegates to the manager, so the redundant wrapper
        // log ("error getting local partial metadata") no longer applies.
        const LogIgnoreGuard lig1("getLocalPartialMD: serialization failed");

        ASSERT_NE(src.agent->sendLocalPartialMD(unregistered_descs, &send_args), NIXL_SUCCESS);

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
    }

    // Case 2: Attempt to load connection info on agent without backend
    {
        const LogIgnoreGuard lig1("loadRemoteMD: no common backend found");
        const LogIgnoreGuard lig2(
            std::regex("\\[Peer: 127.0.0.1:[0-9]+\\] loadRemoteMD in P2P backend "
                       "failed with error NIXL_ERR_BACKEND"));

        ASSERT_EQ(src.agent->sendLocalPartialMD({DRAM_SEG}, &send_args), NIXL_SUCCESS);

        std::this_thread::sleep_for(std::chrono::seconds(1));

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    }

    // Agent 1 has no backend

    ASSERT_NE(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);
}

TEST_F(MetadataExchangeTestFixture, LocalNonLocalMDExchange) {
    auto &src = agents_[0];
    auto &dst = agents_[1];

    std::vector<nixl_backend_t> plugins;
    ASSERT_EQ(src.agent->getAvailPlugins(plugins), NIXL_SUCCESS);

    nixl_status_t status = NIXL_ERR_NOT_FOUND;
    nixlBackendH *backend;
    std::string backend_name;
    for (const auto& name : std::set<std::string>{"GDS", "POSIX"}) {
        // Requesting a backend the plugin manager does not list warns once per
        // plugin directory and then reports an unsupported backend, so only ask
        // for the local-only plugins it actually found.
        if (std::find(plugins.begin(), plugins.end(), name) == plugins.end()) {
            continue;
        }

        const LogIgnoreGuard lig1("GDS: error initializing GPU Direct Storage driver");
        const LogIgnoreGuard lig2("createBackend: backend initialization error for 'GDS'");
        status = src.agent->createBackend(name, {}, backend);
        if (status == NIXL_SUCCESS) {
            backend_name = name;
            break;
        }
    }

    if (status != NIXL_SUCCESS) {
        GTEST_SKIP() << "No local-only backend found";
    }

    ASSERT_EQ(NIXL_SUCCESS, dst.agent->createBackend(backend_name, {}, backend));

    initAgentsDefault();

    std::string meta, remote_name;
    ASSERT_EQ(NIXL_SUCCESS, src.agent->getLocalMD(meta));
    ASSERT_EQ(NIXL_SUCCESS, dst.agent->loadRemoteMD(meta, remote_name));
    ASSERT_EQ("agent_0", remote_name);
}

TEST_F(MetadataExchangeTestFixture, EtcdSendLocalAndFetchRemote) {
    VERIFY_ETCD_MODE();
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    auto sleep_time = std::chrono::seconds(10);
    nixl_blob_t md;

    {
        // Expected due to failure of checkRemoteMd() below?
        const LogIgnoreGuard lig1(std::regex("Watch timed out for key: .*/agent_0/metadata"));
        const LogIgnoreGuard lig2("Failed to fetch metadata from etcd for agent: " + src.name);

        ASSERT_EQ(dst.agent->fetchRemoteMD(src.name), NIXL_SUCCESS);

        std::this_thread::sleep_for(sleep_time);

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    }
    ASSERT_NE(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    ASSERT_EQ(src.agent->sendLocalMD(), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    ASSERT_EQ(src.agent->invalidateLocalMD(), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);

    ASSERT_NE(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);

    // Fetch invalid agent name. This should not block the commWorker thread forever
    {
        const LogIgnoreGuard lig1(
            std::regex("Watch timed out for key: .*/invalid_agent_name/metadata"));
        const LogIgnoreGuard lig2("Failed to fetch metadata from etcd for agent: "
                                  "invalid_agent_name");

        ASSERT_EQ(dst.agent->fetchRemoteMD("invalid_agent_name"), NIXL_SUCCESS);

        // Sleep to make sure commWorker started handling the fetch before exiting
        std::this_thread::sleep_for(sleep_time);

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    }
}

TEST_F(MetadataExchangeTestFixture, EtcdSendLocalPartialAndFetchRemote) {
    VERIFY_ETCD_MODE();
    initAgentsDefault();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    auto sleep_time = std::chrono::seconds(10);
    nixl_blob_t md;

    nixl_opt_args_t send_args;
    send_args.metadataLabel = "conn_info";

    // Step 1: Get and load connection info

    ASSERT_EQ(src.agent->sendLocalPartialMD({DRAM_SEG}, &send_args), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS);

    // Step 2: Send partial metadata for agent 0 buffers except the last one

    send_args.metadataLabel = "first_partial";

    nixl_reg_dlist_t valid_descs(DRAM_SEG);
    for (size_t i = 0; i < src.buffers.size() - 1; i++) {
        valid_descs.addDesc(src.buffers[i].getBlobDesc());
    }
    nixl_reg_dlist_t invalid_descs(DRAM_SEG);
    invalid_descs.addDesc(src.buffers.back().getBlobDesc());

    ASSERT_EQ(src.agent->sendLocalPartialMD(valid_descs, &send_args), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, invalid_descs.trim()), NIXL_ERR_NOT_FOUND);

    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);

    // Step 3: Send and fetch again but with additional extra params

    send_args.metadataLabel = "second_partial";
    send_args.backends.push_back(src.backend_handle);
    send_args.includeConnInfo = true;

    ASSERT_EQ(src.agent->sendLocalPartialMD(valid_descs, &send_args), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, invalid_descs.trim()), NIXL_ERR_NOT_FOUND);

    // Step 4: add the last buffer to the valid descriptors

    send_args.metadataLabel = "third_partial";
    send_args.backends.clear();
    send_args.includeConnInfo = false;

    valid_descs.addDesc(src.buffers.back().getBlobDesc());

    ASSERT_EQ(src.agent->sendLocalPartialMD(valid_descs, &send_args), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &send_args), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS);

    // Step 5: Invalidate local metadata

    ASSERT_EQ(src.agent->invalidateLocalMD(nullptr), NIXL_SUCCESS);

    std::this_thread::sleep_for(sleep_time);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, valid_descs.trim()), NIXL_ERR_NOT_FOUND);
}

TEST_F(MetadataExchangeTestFixture, EtcdSendLocalPartialAndFetchRemoteWithErrors) {
    VERIFY_ETCD_MODE();

    auto &src = agents_[0];
    auto &dst = agents_[1];

    src.initDefault();

    auto sleep_time = std::chrono::seconds(10);
    nixl_blob_t md;
    nixl_opt_args_t send_args;

    // Case 1: Send without label
    {
        const LogIgnoreGuard lig("sendLocalPartial: metadata label is required for etcd send of "
                                 "local partial metadata");

        ASSERT_NE(src.agent->sendLocalPartialMD({DRAM_SEG}, nullptr), NIXL_SUCCESS);

        ASSERT_NE(src.agent->sendLocalPartialMD({DRAM_SEG}, &send_args), NIXL_SUCCESS);

        EXPECT_EQ(lig.getIgnoredCount(), 2);
    }

    // Case 2: Fetch without backend (currently only prints error)
    send_args.metadataLabel = "conn_info";

    ASSERT_EQ(src.agent->sendLocalPartialMD({DRAM_SEG}, &send_args), NIXL_SUCCESS);

    {
        const LogIgnoreGuard lig1(std::regex("Watch timed out for key: .*/agent_0/metadata"));
        const LogIgnoreGuard lig2("Failed to fetch metadata from etcd for agent: " + src.name);

        nixl_opt_args_t fetch_args;
        ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &fetch_args), NIXL_SUCCESS);

        std::this_thread::sleep_for(sleep_time);

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    }

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND);

    // Case 3: Fetch with invalid label (should not block the test)
    {
        const LogIgnoreGuard lig1(std::regex("Watch timed out for key: .*/agent_0/invalid_label"));
        const LogIgnoreGuard lig2("Failed to fetch metadata from etcd for agent: " + src.name);

        nixl_opt_args_t fetch_args;
        fetch_args.metadataLabel = "invalid_label";
        ASSERT_EQ(dst.agent->fetchRemoteMD(src.name, &fetch_args), NIXL_SUCCESS);

        std::this_thread::sleep_for(sleep_time);

        EXPECT_EQ(lig1.getIgnoredCount(), 1);
        EXPECT_EQ(lig2.getIgnoredCount(), 1);
    }

    // Remove the label published in case 2, so the agent name is reusable.
    ASSERT_EQ(src.agent->invalidateLocalMD(), NIXL_SUCCESS);
}

} // namespace metadata_exchange
} // namespace gtest
