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
#include <arpa/inet.h>
#include <cerrno>
#include <net/if.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/ioctl.h>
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
    const auto prefix_addr = reinterpret_cast<uintptr_t>(buffer.data());
    const auto base_addr = prefix_addr + half_size;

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

    ASSERT_EQ(src.agent->deregisterMem(reg_half), NIXL_SUCCESS);

    nixl_reg_dlist_t reg_full(DRAM_SEG);
    // This lower-addressed descriptor will be unpacked before the overlap is detected.
    reg_full.addDesc(nixlBlobDesc(prefix_addr, half_size, 0));
    reg_full.addDesc(nixlBlobDesc(base_addr, 2 * half_size, 0));
    ASSERT_EQ(src.agent->registerMem(reg_full), NIXL_SUCCESS);

    nixl_blob_t md_full;
    ASSERT_EQ(src.agent->getLocalPartialMD(reg_full, md_full, &partial_args), NIXL_SUCCESS);

    {
        const LogIgnoreGuard lig1("remote descriptor overlaps existing descriptor");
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

    // Replacing the original registration requires explicit invalidation.
    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
    ASSERT_EQ(dst.agent->loadRemoteMD(md_full, remote_name), NIXL_SUCCESS);
    ASSERT_EQ(remote_name, src.name);

    ASSERT_EQ(dst.agent->checkRemoteMD(src.name, reg_full.trim()), NIXL_SUCCESS);

    ASSERT_EQ(dst.agent->invalidateRemoteMD(src.name), NIXL_SUCCESS);
    ASSERT_EQ(src.agent->deregisterMem(reg_full), NIXL_SUCCESS);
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

namespace {
    bool
    readExactFd(int fd, void *buf, size_t len) {
        auto *p = static_cast<uint8_t *>(buf);
        size_t done = 0;
        while (done < len) {
            const ssize_t n = ::recv(fd, p + done, len - done, 0);
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                return false;
            }
        }
        return true;
    }

    // Reads one length-prefixed P2P metadata frame. Returns false on EOF, error, or a
    // length outside (0, 1 MiB], which would mean the stream is not frame-aligned.
    bool
    readFrameFd(int fd, std::string &frame) {
        uint64_t len = 0;
        if (!readExactFd(fd, &len, sizeof(len)) || len == 0 || len > 1024 * 1024) {
            return false;
        }
        frame.assign(len, '\0');
        return readExactFd(fd, frame.data(), len);
    }

    // Waits until the unread byte count on fd stops growing, i.e. the sender has filled
    // our receive window and its own send buffer and is parked waiting for EPOLLOUT.
    // Returns the stable byte count, or 0 if it never stabilized before the deadline.
    int
    waitForStalledSender(int fd, std::chrono::milliseconds deadline) {
        using clock = std::chrono::steady_clock;
        constexpr auto settle = std::chrono::milliseconds(100);
        const auto end = clock::now() + deadline;
        int last = -1;
        auto last_change = clock::now();
        while (clock::now() < end) {
            int queued = 0;
            if (::ioctl(fd, FIONREAD, &queued) != 0) {
                return 0;
            }
            if (queued != last) {
                last = queued;
                last_change = clock::now();
            } else if (queued > 0 && clock::now() - last_change >= settle) {
                return queued;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return 0;
    }
} // namespace

// Regression test for #2871. A CONNECTED outbound peer keeps socket_.async_wait(wait_read)
// armed next to an in-flight async_write, both tagged with the same generation_. When the
// remote side resets the connection, both operations complete with an error. Without the
// generation_++ in onError(), the second completion re-enters onError(), sees the retry
// timer already armed, and falls into cleanup(): the session dies after 0 retries and the
// queued metadata is silently dropped. With the fix, the second completion is dropped as
// stale, the peer reconnects after connection_retry_interval (1 s), and resends the queue.
TEST_F(MetadataExchangeTestFixture, SocketRetrySurvivesDisconnectDuringSend) {
    auto &src = agents_[0];
    src.createAgentBackend();
    src.initAndRegisterBuffers(1000, 64);

    nixl::scopedFd listen_fd(::socket(AF_INET, SOCK_STREAM, 0));
    ASSERT_TRUE(listen_fd.valid());
    const int reuse = 1;
    ASSERT_EQ(::setsockopt(listen_fd.get(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)), 0);
    // A small receive window (inherited by accepted sockets) makes the sender stall quickly.
    const int rcvbuf = 4096;
    ASSERT_EQ(::setsockopt(listen_fd.get(), SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf)), 0);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    ASSERT_EQ(::bind(listen_fd.get(), reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
    ASSERT_EQ(::listen(listen_fd.get(), 4), 0);

    socklen_t addr_len = sizeof(addr);
    ASSERT_EQ(::getsockname(listen_fd.get(), reinterpret_cast<sockaddr *>(&addr), &addr_len), 0);
    const uint16_t port = ntohs(addr.sin_port);

    nixl_opt_args_t send_args;
    send_args.ipAddr = "127.0.0.1";
    send_args.port = port;
    ASSERT_EQ(src.agent->sendLocalMD(&send_args), NIXL_SUCCESS);

    pollfd pfd{listen_fd.get(), POLLIN, 0};
    ASSERT_GT(::poll(&pfd, 1, 3000), 0) << "Peer never made the initial connection";
    nixl::scopedFd conn1(::accept(listen_fd.get(), nullptr, nullptr));
    ASSERT_TRUE(conn1.valid());

    // Drain the initial frame so the outbound session is CONNECTED with wait_read armed.
    std::string frame;
    ASSERT_TRUE(readFrameFd(conn1.get(), frame)) << "Initial metadata frame was not received";
    ASSERT_TRUE(frame.starts_with("NIXLCOMM:LOAD"));
    const size_t frame_len = frame.size();

    // Queue more than 8 MiB, above the default Linux tcp_wmem max of 4 MiB, so the sender's
    // async_write cannot finish and stays parked on EPOLLOUT.
    constexpr size_t target_bytes = 8ULL * 1024 * 1024;
    const size_t burst_count = std::max<size_t>(20, (target_bytes / frame_len) + 20);
    for (size_t i = 0; i < burst_count; ++i) {
        ASSERT_EQ(src.agent->sendLocalMD(&send_args), NIXL_SUCCESS);
    }
    // Instead of a fixed sleep, wait until the bytes queued to us stop growing.
    ASSERT_GT(waitForStalledSender(conn1.get(), std::chrono::milliseconds(3000)), 0)
        << "Sender never stalled, so the disconnect would not hit an in-flight async_write";

    const LogIgnoreGuard lig(
        std::regex("\\[Peer: 127\\.0\\.0\\.1:" + std::to_string(port) +
                   "\\] (send message|receive message size) failed with error: "));
    const LogMessageCounter died("Peer session died. Cleaning up.");
    const LogMessageCounter stale("Connection has been reset. Drop stale");

    // Abort with RST (linger 0) so the read and the write both fail at once.
    const linger abort_linger{1, 0};
    ASSERT_EQ(::setsockopt(conn1.get(), SOL_SOCKET, SO_LINGER, &abort_linger, sizeof(abort_linger)),
              0);
    conn1.reset();

    // Retry interval is 1 s; allow 2.5 s. If both completions reach onError(), the session is
    // cleaned up and no reconnect ever arrives.
    pfd.revents = 0;
    ASSERT_GT(::poll(&pfd, 1, 2500), 0)
        << "Peer never reconnected after the reset. The sibling operation re-entered onError() "
           "and killed the session (died count="
        << died.count() << ", stale drops=" << stale.count() << ")";
    EXPECT_EQ(died.count(), 0u) << "onError() fell into cleanup() instead of retrying";
    EXPECT_GE(stale.count(), 1u)
        << "The sibling completion of the reset connection was not dropped as stale";

    nixl::scopedFd conn2(::accept(listen_fd.get(), nullptr, nullptr));
    ASSERT_TRUE(conn2.valid());
    pollfd pfd2{conn2.get(), POLLIN, 0};
    ASSERT_GT(::poll(&pfd2, 1, 2000), 0) << "Reconnected peer sent nothing";

    // Everything after the reconnect must be whole, frame-aligned LOAD frames. A short read or a
    // bad length means the queue was cleared or a partial frame was resent mid-stream.
    // Reading concurrently with the agent's graceful shutdown lets it flush the whole queue
    // before closing, so the stream must end with a clean EOF on a frame boundary.
    size_t resent = 0;
    bool malformed = false;
    std::thread drainer([fd = conn2.get(), &resent, &malformed]() {
        std::string f;
        char probe;
        while (::recv(fd, &probe, 1, MSG_PEEK) > 0) {
            if (!readFrameFd(fd, f) || !f.starts_with("NIXLCOMM:LOAD")) {
                malformed = true;
                return;
            }
            ++resent;
        }
    });
    src.agent.reset();
    drainer.join();
    conn2.reset();
    EXPECT_GT(resent, 0u) << "The queued metadata was dropped instead of resent after reconnect";
    EXPECT_FALSE(malformed) << "Frame " << resent
                            << " after reconnect was truncated, had a bad length, or was not a "
                               "LOAD frame";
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
