/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Muyu Yang. All rights reserved.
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
#include "ucx_utils.h"

#include <gtest/gtest.h>
#include <ucp/api/ucp.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {
// Observe real UCX calls in this executable only. TCP does not necessarily fault
// on an early unmap, unlike an RDMA completion that still references the memh.
struct observedRegion {
    std::atomic<void *> address{nullptr};
    std::atomic<size_t> unmaps{0};
    std::atomic<size_t> workersAtUnmap{0};

    void
    watch(void *base) {
        unmaps = 0;
        workersAtUnmap = 0;
        address = base;
    }
};

std::array<observedRegion, 2> regions;
std::atomic<size_t> destroyed_workers{0};
std::atomic<size_t> cleaned_contexts{0};
std::atomic<ucp_ep_h> last_read_ep{nullptr};
std::atomic<bool> multiple_read_eps{false};
std::atomic<bool> posted_sgl{false};
thread_local size_t packs_until_failure = 0;
thread_local bool fail_next_unmap = false;
} // namespace

extern "C" ucs_status_t
ucp_rkey_pack(ucp_context_h context, ucp_mem_h memh, void **buffer, size_t *size) {
    if (packs_until_failure != 0 && --packs_until_failure == 0) {
        return UCS_ERR_NO_MEMORY;
    }
    static const auto real_pack =
        reinterpret_cast<decltype(&ucp_rkey_pack)>(dlsym(RTLD_NEXT, "ucp_rkey_pack"));
    if (real_pack == nullptr) {
        std::abort();
    }
    return real_pack(context, memh, buffer, size);
}

extern "C" ucs_status_ptr_t
ucp_get_nbx(ucp_ep_h ep,
            void *buffer,
            size_t count,
            uint64_t remote_addr,
            ucp_rkey_h rkey,
            const ucp_request_param_t *param) {
    static const auto real_get =
        reinterpret_cast<decltype(&ucp_get_nbx)>(dlsym(RTLD_NEXT, "ucp_get_nbx"));
    if (real_get == nullptr) {
        std::abort();
    }
    const auto result = real_get(ep, buffer, count, remote_addr, rkey, param);
    if (!UCS_PTR_IS_ERR(result)) {
#ifdef HAVE_UCX_SGL_API
        if ((param->op_attr_mask & UCP_OP_ATTR_FIELD_DATATYPE) != 0 &&
            param->datatype == ucp_dt_make_sgl()) {
            posted_sgl = true;
        }
#endif
        const auto previous = last_read_ep.exchange(ep);
        if (previous != nullptr && previous != ep) {
            multiple_read_eps = true;
        }
    }
    return result;
}

extern "C" void
ucp_cleanup(ucp_context_h context) {
    static const auto real_cleanup =
        reinterpret_cast<decltype(&ucp_cleanup)>(dlsym(RTLD_NEXT, "ucp_cleanup"));
    if (real_cleanup == nullptr) {
        std::abort();
    }
    ++cleaned_contexts;
    real_cleanup(context);
}

extern "C" void
ucp_worker_destroy(ucp_worker_h worker) {
    static const auto real_destroy =
        reinterpret_cast<decltype(&ucp_worker_destroy)>(dlsym(RTLD_NEXT, "ucp_worker_destroy"));
    if (real_destroy == nullptr) {
        std::abort();
    }
    real_destroy(worker);
    ++destroyed_workers;
}

extern "C" ucs_status_t
ucp_mem_unmap(ucp_context_h context, ucp_mem_h memh) {
    static const auto real_unmap =
        reinterpret_cast<decltype(&ucp_mem_unmap)>(dlsym(RTLD_NEXT, "ucp_mem_unmap"));
    if (real_unmap == nullptr) {
        std::abort();
    }
    ucp_mem_attr_t attr{};
    attr.field_mask = UCP_MEM_ATTR_FIELD_ADDRESS;
    const auto queried = ucp_mem_query(memh, &attr);
    const auto workers = destroyed_workers.load();
    const auto status = real_unmap(context, memh);
    if (queried == UCS_OK && attr.address != nullptr) {
        for (auto &region : regions) {
            if (attr.address == region.address.load()) {
                EXPECT_EQ(status, UCS_OK);
                EXPECT_EQ(cleaned_contexts.load(), 0);
                region.workersAtUnmap = workers;
                ++region.unmaps;
                // Report an error only after releasing the real mapping.
                if (fail_next_unmap && status == UCS_OK) {
                    fail_next_unmap = false;
                    return UCS_ERR_IO_ERROR;
                }
            }
        }
    }
    return status;
}

namespace {
void
configureTcp(gtest::ScopedEnv &env) {
    env.unsetVar("NIXL_ETCD_ENDPOINTS");
    env.unsetVar("NIXL_TCPSTORE_ENDPOINT");
    env.unsetVar("UCX_NET_DEVICES");
    env.addVar("UCX_TLS", "tcp,cuda_copy");
    env.addVar("NIXL_UCX_TLS", "tcp,cuda_copy");
    env.addVar("NIXL_UCX_NET_DEVICES", "all");
    env.addVar("UCX_MAX_RMA_RAILS", "2");
    env.addVar("NIXL_UCX_MAX_RMA_RAILS", "2");
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    env.addVar("NIXL_PLUGIN_UCX_DEEPBIND", "0");
}

void
addRegions(std::vector<char> &buffer, nixl_reg_dlist_t &regs) {
    destroyed_workers = 0;
    cleaned_contexts = 0;
    const auto size = buffer.size() / regions.size();
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *base = buffer.data() + i * size;
        regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(base), size, 0));
        regions[i].watch(base);
    }
}

void
checkUnmaps(size_t expected_workers = 0) {
    for (auto &region : regions) {
        EXPECT_EQ(region.unmaps.load(), 1) << region.address.load();
        EXPECT_EQ(region.workersAtUnmap.load(), expected_workers) << region.address.load();
        region.address = nullptr;
    }
}

TEST(UcxRegistration, ContextOwnsRemainingMappingsWithoutAnEngine) {
    gtest::ScopedEnv env;
    configureTcp(env);
    std::vector<char> buffer(8192);
    nixl_reg_dlist_t regs(DRAM_SEG);
    addRegions(buffer, regs);
    {
        nixlUcxContext context({}, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0);
        const auto first = context.memReg(buffer.data(), regs[0].len, DRAM_SEG);
        auto *other = buffer.data() + regs[0].len;
        const auto second = context.memReg(other, regs[1].len, DRAM_SEG);
        context.memDereg(first);
        EXPECT_NE(second->getMemh(), nullptr);
        EXPECT_FALSE(second->getPackedRkey().empty());
        EXPECT_EQ(regions[0].unmaps.load(), 1);
        EXPECT_EQ(regions[1].unmaps.load(), 0);
    }
    EXPECT_EQ(cleaned_contexts.load(), 1);
    checkUnmaps();
}

TEST(UcxRegistration, UnmapFailureWarnsAndCleanupContinues) {
    gtest::ScopedEnv env;
    configureTcp(env);
    std::vector<char> buffer(8192);
    nixl_reg_dlist_t regs(DRAM_SEG);
    addRegions(buffer, regs);
    const gtest::LogIgnoreGuard warning("ucp_mem_unmap failed");
    {
        nixlUcxContext context({}, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0);
        for (const auto &reg : regs) {
            (void)context.memReg(reinterpret_cast<void *>(reg.addr), reg.len, DRAM_SEG);
        }
        fail_next_unmap = true;
    }
    EXPECT_FALSE(fail_next_unmap);
    fail_next_unmap = false;
    EXPECT_EQ(warning.getIgnoredCount(), 1u);
    checkUnmaps();
}

TEST(UcxRegistration, RejectedHostMemoryUnmapsBeforeContextCleanup) {
    gtest::ScopedEnv env;
    configureTcp(env);
    std::vector<char> buffer(8192);
    nixl_reg_dlist_t regs(VRAM_SEG);
    addRegions(buffer, regs);
    nixlUcxContext context({},
                           false,
                           1,
                           nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE,
                           0,
                           "",
                           "",
                           nixl_ucx_vram_memtype_hint_t::NONE);
    for (const auto &reg : regs) {
        EXPECT_THROW((void)context.memReg(reinterpret_cast<void *>(reg.addr), reg.len, VRAM_SEG),
                     std::runtime_error);
    }
    checkUnmaps();
}

TEST(UcxRegistration, FailedRkeyPackRollsBackBothRegions) {
    gtest::ScopedEnv env;
    configureTcp(env);
    const gtest::LogIgnoreGuard ib_warning(
        "IB device\\(s\\) were detected, but accelerated IB support was not found");
    const gtest::LogIgnoreGuard efa_warning(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    std::vector<char> buffer(8192);
    nixlAgentConfig cfg;
    cfg.useProgThread = false;
    nixlAgent agent("registration_rollback", cfg);
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(agent.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    nixl_reg_dlist_t regs(DRAM_SEG);
    addRegions(buffer, regs);
    {
        const gtest::LogIgnoreGuard pack_error("failed to ucp_rkey_pack");
        const gtest::LogIgnoreGuard registration_error("registration failed for the specified");
        // The second mapping must unwind before it can enter the batch rollback list.
        packs_until_failure = 2;
        EXPECT_EQ(agent.registerMem(regs), NIXL_ERR_BACKEND);
        EXPECT_EQ(packs_until_failure, 0);
        packs_until_failure = 0;
    }
    checkUnmaps();
}

// 0: application progress, 1: shared progress thread, 2: two dedicated threads.
using teardown_params = std::tuple<int, const char *, bool>;

class UcxAgentTeardown : public testing::TestWithParam<teardown_params> {
protected:
    void
    exercise(bool pending) {
        gtest::ScopedEnv env;
        configureTcp(env);
        env.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", std::get<2>(GetParam()) ? "1" : "0");
        env.addVar("NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE", std::get<1>(GetParam()));
        const gtest::LogIgnoreGuard ib_warning(
            "IB device\\(s\\) were detected, but accelerated IB support was not found");
        const gtest::LogIgnoreGuard efa_warning(
            "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");

        constexpr size_t chunk_size = 1024 * 1024;
        constexpr size_t chunks = 16;
        const std::vector<char> source(chunks * chunk_size, 'x');
        std::vector<char> destination(source.size(), 0);
        nixlAgentConfig cfg;
        cfg.useProgThread = false;
        cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        nixlAgent target("teardown_target", cfg);
        cfg.useProgThread = std::get<0>(GetParam()) == 1;
        auto initiator = std::make_unique<nixlAgent>("teardown_initiator", cfg);
        nixlBackendH *backend = nullptr;
        const size_t threads = std::get<0>(GetParam()) == 2 ? 2 : 0;
        const nixl_b_params_t params{{"num_threads", std::to_string(threads)},
                                     {"split_batch_size", "0"},
                                     {"ucx_error_handling_mode", std::get<1>(GetParam())}};
        ASSERT_EQ(target.createBackend("UCX", {}, backend), NIXL_SUCCESS);
        ASSERT_EQ(initiator->createBackend("UCX", params, backend), NIXL_SUCCESS);

        const auto src = reinterpret_cast<uintptr_t>(source.data());
        const auto dst = reinterpret_cast<uintptr_t>(destination.data());
        nixl_reg_dlist_t source_regs(DRAM_SEG), destination_regs(DRAM_SEG);
        source_regs.addDesc(nixlBlobDesc(src, source.size(), 0));
        addRegions(destination, destination_regs);
        ASSERT_EQ(target.registerMem(source_regs), NIXL_SUCCESS);
        ASSERT_EQ(initiator->registerMem(destination_regs), NIXL_SUCCESS);
        std::string metadata, target_name;
        ASSERT_EQ(target.getLocalMD(metadata), NIXL_SUCCESS);
        ASSERT_EQ(initiator->loadRemoteMD(metadata, target_name), NIXL_SUCCESS);

        nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
        for (size_t i = 0; i < chunks; ++i) {
            local.addDesc(nixlBasicDesc(dst + i * chunk_size, chunk_size, 0));
            remote.addDesc(nixlBasicDesc(src + i * chunk_size, chunk_size, 0));
        }
        nixlXferReqH *request = nullptr;
        ASSERT_EQ(initiator->createXferReq(NIXL_READ, local, remote, target_name, request),
                  NIXL_SUCCESS);
        auto status = initiator->postXferReq(request);
        nixl_notifs_t notifs;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            ASSERT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
            status = initiator->getXferStatus(request);
        }
        ASSERT_EQ(status, NIXL_SUCCESS);
        ASSERT_EQ(destination, source);
        ASSERT_EQ(initiator->releaseXferReq(request), NIXL_SUCCESS);

        if (pending) {
            // The connection is established. Withhold target progress so the next
            // READ cannot finish, including on dedicated initiator workers.
            ASSERT_EQ(initiator->createXferReq(NIXL_READ, local, remote, target_name, request),
                      NIXL_SUCCESS);
            last_read_ep = nullptr;
            multiple_read_eps = false;
            posted_sgl = false;
            ASSERT_EQ(initiator->postXferReq(request), NIXL_IN_PROG);
            // Posting waits for all dedicated workers to submit their chunks.
            ASSERT_NE(last_read_ep.load(), nullptr) << "READ never reached UCX";
            EXPECT_EQ(multiple_read_eps.load(), threads > 1);
            const bool expect_sgl =
                std::get<2>(GetParam()) && nixlUcxRuntimeVersion() >= UCP_VERSION(1, 24);
            EXPECT_EQ(posted_sgl.load(), expect_sgl);
            ASSERT_EQ(initiator->getXferStatus(request), NIXL_IN_PROG);
            ASSERT_EQ(initiator->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

            const gtest::LogIgnoreGuard dropping_requests(".*dropping [0-9]+ requests on exit");
            const gtest::LogIgnoreGuard releasing_requests(
                "request handle 0x[0-9a-f]+ released with [0-9]+ requests in progress");
            initiator.reset();
        } else {
            // Explicit deregistration after completion must remain immediate.
            ASSERT_EQ(initiator->deregisterMem(destination_regs), NIXL_SUCCESS);
            for (const auto &region : regions) {
                EXPECT_EQ(region.unmaps.load(), 1);
            }
            initiator.reset();
        }
        EXPECT_EQ(destroyed_workers.load(), threads + 1);
        EXPECT_EQ(cleaned_contexts.load(), 1);
        checkUnmaps(pending ? threads + 1 : 0);
        // An unreleased request is invalid after its Agent dies. The child process
        // exits below without touching that handle or progressing its former peer.
    }
};

TEST_P(UcxAgentTeardown, PendingReadKeepsMemoryRegisteredThroughWorkerDestruction) {
    // Start with fresh UCX state even if a previous test initialized CUDA.
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
            alarm(45);
            exercise(true);
            EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), 0u);
            const auto *result = testing::UnitTest::GetInstance()->current_test_info()->result();
            for (int i = 0; i < result->total_part_count(); ++i) {
                if (result->GetTestPartResult(i).failed()) {
                    std::cerr << result->GetTestPartResult(i).summary() << std::endl;
                }
            }
            std::_Exit(testing::Test::HasFailure() ? 1 : 0);
        },
        testing::ExitedWithCode(0),
        "");
}

TEST_P(UcxAgentTeardown, CompletedReadCanDeregisterBeforeWorkerDestruction) {
    exercise(false);
}

INSTANTIATE_TEST_SUITE_P(WorkerModes,
                         UcxAgentTeardown,
                         testing::Combine(testing::Values(0, 1, 2),
                                          testing::Values("none", "peer"),
#ifdef HAVE_UCX_SGL_API
                                          testing::Values(false, true)
#else
                                          testing::Values(false)
#endif
                                              ));
} // namespace
