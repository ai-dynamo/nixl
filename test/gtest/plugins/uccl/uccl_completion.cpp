/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Ziming Wang. All rights reserved.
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

#include "absl/cleanup/cleanup.h"
#include "common.h"
#include "common/nixl_log.h"
#include "gpu_utils.h"
#include "nixl.h"
#include <gtest/gtest.h>
#include <uccl_engine.h>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {
uccl_xfer_state_t completion = UCCL_XFER_PENDING;
}

// This executable alone interposes the plugin's poll. Let UCCL finish the real
// loopback copy and retire its ID before injecting the requested terminal state.
uccl_xfer_state_t
uccl_engine_xfer_poll(uccl_conn_t *conn, uint64_t id) {
    if (completion == UCCL_XFER_PENDING || !uccl_engine_xfer_status(conn, id)) {
        return UCCL_XFER_PENDING;
    }
    return std::exchange(completion, UCCL_XFER_PENDING);
}

TEST(UcclCompletion, FailedTransferCanBeRepostedWithoutNotifyingThePeer) {
    int devices = 0;
    gpuGetDeviceCount(&devices, "UCCL loopback");
    if (!devices) {
        GTEST_SKIP() << "UCCL loopback requires a CUDA device";
    }

    gtest::ScopedEnv env;
    if (!std::getenv("UCCL_P2P_TRANSPORT")) {
        env.addVar("UCCL_P2P_TRANSPORT", "tcp");
        // UCCL validates the transport at engine creation. RDMA-only builds
        // reject the default for this test before allocating an endpoint.
        auto *probe = uccl_engine_create(0, false);
        if (!probe) {
            GTEST_SKIP() << "UCCL TCP unavailable, select a supported UCCL_P2P_TRANSPORT";
        }
        uccl_engine_destroy(probe);
    }
    constexpr size_t size = 512;
    auto allocate = [] {
        void *ptr = nullptr;
        gpuMalloc(&ptr, size, "UCCL loopback");
        return std::unique_ptr<void, decltype(&cudaFree)>(ptr, cudaFree);
    };
    const auto src = allocate();
    const auto dst = allocate();
    nixlAgent agent("local", {});
    nixlBackendH *backend = nullptr;
    nixl_reg_dlist_t regs(VRAM_SEG);
    nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
    for (void *ptr : {src.get(), dst.get()}) {
        nixlBasicDesc desc(reinterpret_cast<uintptr_t>(ptr), size, 0);
        regs.addDesc(nixlBlobDesc(desc, ""));
        (ptr == src.get() ? local : remote).addDesc(desc);
    }

    nixlXferReqH *req = nullptr;
    nixl_opt_args_t opts;
    opts.notif = "ready";
    if (agent.createBackend("UCCL", {{"in_python", "0"}}, backend) != NIXL_SUCCESS ||
        agent.registerMem(regs) != NIXL_SUCCESS) {
        throw std::runtime_error("Could not register UCCL loopback buffers");
    }
    absl::Cleanup release = [&] {
        if (req && agent.releaseXferReq(req) != NIXL_SUCCESS) {
            NIXL_FATAL << "Cannot free buffers while the UCCL transfer is active";
        }
        if (agent.deregisterMem(regs) != NIXL_SUCCESS) {
            NIXL_ERROR << "Could not deregister UCCL loopback buffers";
        }
    };
    if (agent.createXferReq(NIXL_WRITE, local, remote, "local", req, &opts) != NIXL_SUCCESS) {
        throw std::runtime_error("Could not prepare UCCL loopback");
    }

    const gtest::LogIgnoreGuard failed(
        "getXferStatus: backend 'UCCL' returned error status NIXL_ERR_BACKEND");
    for (auto terminal : {UCCL_XFER_FAILED, UCCL_XFER_DONE}) {
        completion = UCCL_XFER_PENDING;
        if (agent.postXferReq(req) != NIXL_IN_PROG || agent.getXferStatus(req) != NIXL_IN_PROG) {
            throw std::runtime_error("Expected a pending UCCL transfer");
        }
        const auto released = agent.releaseXferReq(req);
        if (released == NIXL_SUCCESS) {
            req = nullptr;
        }
        if (released != NIXL_ERR_REPOST_ACTIVE) {
            throw std::runtime_error("Pending UCCL transfer did not retain its request");
        }

        completion = terminal;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        auto status = NIXL_IN_PROG;
        while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            status = agent.getXferStatus(req);
        }
        const auto expected = terminal == UCCL_XFER_FAILED ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
        if (status != expected || agent.getXferStatus(req) != expected) {
            throw std::runtime_error("Wrong UCCL completion status");
        }

        nixl_notifs_t notifs;
        const nixl_notifs_t success{{"local", {"ready"}}};
        if (agent.getNotifs(notifs) != NIXL_SUCCESS ||
            (terminal == UCCL_XFER_FAILED ? !notifs.empty() : notifs != success)) {
            throw std::runtime_error("Only a successful UCCL transfer should notify once");
        }
    }
}
