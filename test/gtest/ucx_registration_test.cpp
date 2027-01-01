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
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Observe the real UCX mappings in this test executable only.
struct observedRegion {
    std::atomic<void *> address{nullptr};
    std::atomic<size_t> unmaps{0};

    void
    watch(void *base) {
        unmaps = 0;
        address = base;
    }
};

std::array<observedRegion, 2> regions;
std::atomic<size_t> cleaned_contexts{0};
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
    const auto status = real_unmap(context, memh);
    if (queried == UCS_OK && attr.address != nullptr) {
        for (auto &region : regions) {
            if (attr.address == region.address.load()) {
                EXPECT_EQ(status, UCS_OK);
                EXPECT_EQ(cleaned_contexts.load(), 0);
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
    cleaned_contexts = 0;
    const auto size = buffer.size() / regions.size();
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *base = buffer.data() + i * size;
        regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(base), size, 0));
        regions[i].watch(base);
    }
}

void
checkUnmaps() {
    for (auto &region : regions) {
        EXPECT_EQ(region.unmaps.load(), 1) << region.address.load();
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
} // namespace
