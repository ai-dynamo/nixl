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
#include "ucx_backend.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>

#include <dlfcn.h>

namespace {

// Makes ucp_worker_query() below answer like a UCX built without multi-threading support
bool without_multi_threading = false;

} // namespace

// Overrides the function of UCX for the whole test binary, and forwards to it
extern "C" ucs_status_t
ucp_worker_query(ucp_worker_h worker, ucp_worker_attr_t *attr) {
    static const auto query =
        reinterpret_cast<decltype(&ucp_worker_query)>(dlsym(RTLD_NEXT, "ucp_worker_query"));
    if (query == nullptr) {
        return UCS_ERR_UNSUPPORTED;
    }
    const ucs_status_t status = query(worker, attr);
    if (without_multi_threading && (attr->field_mask & UCP_WORKER_ATTR_FIELD_THREAD_MODE) &&
        (attr->thread_mode == UCS_THREAD_MODE_MULTI)) {
        attr->thread_mode = UCS_THREAD_MODE_SINGLE;
    }
    return status;
}

namespace {

class ucxThreadMode : public ::testing::Test {
protected:
    void
    SetUp() override {
        without_multi_threading = true;
    }

    void
    TearDown() override {
        without_multi_threading = false;
    }

    [[nodiscard]] static std::unique_ptr<nixlUcxEngine>
    createEngine(nixl_thread_sync_t sync_mode,
                 bool progress_thread = false,
                 const std::string &num_threads = "0") {
        nixl_b_params_t custom_params{{"num_threads", num_threads}};
        nixlBackendInitParams params;
        params.localAgent = "agent";
        params.type = "UCX";
        params.customParams = &custom_params;
        params.enableProgTh = progress_thread;
        params.syncMode = sync_mode;
        return nixlUcxEngine::create(params);
    }

    template<typename... Args>
    static void
    expectRefused(const Args &...args) {
        EXPECT_THAT([&] { (void)createEngine(args...); },
                    ::testing::ThrowsMessage<std::runtime_error>(
                        ::testing::HasSubstr("needs thread mode multi but got single")));
    }
};

TEST_F(ucxThreadMode, SerializedAccessNeedsNoMultiThreading) {
    EXPECT_NE(nullptr, createEngine(nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT));
}

TEST_F(ucxThreadMode, ProgressThreadNeedsMultiThreading) {
    expectRefused(nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT, true);
}

TEST_F(ucxThreadMode, ConcurrentCallsNeedMultiThreading) {
    expectRefused(nixl_thread_sync_t::NIXL_THREAD_SYNC_RW);
}

TEST_F(ucxThreadMode, DedicatedThreadsNeedMultiThreading) {
    expectRefused(nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT, false, "2");
}

} // namespace
