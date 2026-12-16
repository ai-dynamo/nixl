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

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/hw_info.h"
#include "rkey.h"
#include "test_utils.h"
#include "ucx_utils.h"

#ifdef USE_VRAM
#include "gpu_utils.h"
#endif

namespace {

constexpr auto kTransferDeadline = std::chrono::seconds(30);

void
completeRequest(nixlUcxWorker w[2],
                const std::string &op,
                bool is_flush,
                nixl_status_t ret,
                nixlUcxReq &req) {
    nixl_exit_on_failure(ret == NIXL_SUCCESS || ret == NIXL_IN_PROG,
                         op + " request failed to post");
    if (ret == NIXL_SUCCESS) {
        if (!is_flush) {
            std::cout << "WARNING: " << op
                      << " request completed immediately - no testing non-inline path" << std::endl;
        }
        return;
    }

    if (!is_flush) {
        std::cout << "NOTE: Testing non-inline " << op << " path!" << std::endl;
    }

    const auto deadline = std::chrono::steady_clock::now() + kTransferDeadline;
    ret = NIXL_IN_PROG;
    do {
        ret = w[0].test(req);
        w[1].progress();
        if (ret == NIXL_IN_PROG) {
            std::this_thread::yield();
        }
    } while ((ret == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline));

    nixl_exit_on_failure(ret == NIXL_SUCCESS, op + " request did not complete successfully");
    w[0].reqRelease(req);
}

#ifndef USE_VRAM
void
configureDefaultCpuTls() {
    if ((std::getenv("UCX_TLS") == nullptr) && (std::getenv("NIXL_UCX_TLS") == nullptr)) {
        const char *tls =
            (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp,self" : "tcp,self,cuda_copy";
        setenv("UCX_TLS", tls, 0);
    }
}
#endif

} // namespace

int
main() {
#ifndef USE_VRAM
    configureDefaultCpuTls();
#endif

    std::vector<std::string> devs;
    // TODO: pass dev name for testing
    // in CI it would be good to test both SHM and IB
    // devs.push_back("mlx5_0");
    nixlUcxContext c[2] = {{devs, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 1},
                           {devs, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 1}};

    nixlUcxWorker w[2] = {nixlUcxWorker(c[0]), nixlUcxWorker(c[1])};
    std::unique_ptr<nixlUcxEp> ep[2];
    nixlUcxMem mem[2];
    std::unique_ptr<nixl::ucx::rkey> rkey[2];
    nixlUcxReq req = nullptr;
    uint8_t *buffer[2] = {nullptr, nullptr};
    nixl_status_t ret;
#ifdef USE_VRAM
    constexpr size_t buf_size = 128 * 1024 * 1024; /* Large buffer for non-inline VRAM transfer */
#else
    constexpr size_t buf_size = 4 * 1024 * 1024; /* Above UCX inline/eager threshold for DRAM */
#endif
    nixl_mem_t nixl_mem_type;

#ifdef USE_VRAM
    int gpu_id = 0;
    gpuSetDevice(gpu_id, "Failed to set device");
    gpuMalloc(reinterpret_cast<void **>(&buffer[0]), buf_size, "Failed to allocate GPU buffer 0");
    gpuMalloc(reinterpret_cast<void **>(&buffer[1]), buf_size, "Failed to allocate GPU buffer 1");
    nixl_mem_type = VRAM_SEG;
#else
    buffer[0] = static_cast<uint8_t *>(calloc(1, buf_size));
    buffer[1] = static_cast<uint8_t *>(calloc(1, buf_size));
    nixl_mem_type = DRAM_SEG;
#endif
    std::vector<uint8_t> chk_buffer(buf_size, 0);

    nixl_exit_on_failure(buffer[0] != nullptr, "Failed to allocate buffer 0");
    nixl_exit_on_failure(buffer[1] != nullptr, "Failed to allocate buffer 1");

    /* Test control path */
    for (size_t i = 0; i < 2; i++) {
        const std::string addr = w[i].epAddr();
        nixl_exit_on_failure(!addr.empty(), "Failed to query worker address");
        auto result = w[!i].connect(const_cast<char *>(addr.data()));
        nixl_exit_on_failure(result != nullptr, "Failed to connect UCX endpoint");
        ep[!i] = std::move(result);
        nixl_exit_on_failure(0 == c[i].memReg(buffer[i], buf_size, mem[i], nixl_mem_type),
                             "Failed to register UCX memory");
        const std::string rkey_tmp = c[i].packRkey(mem[i]);
        nixl_exit_on_failure(!rkey_tmp.empty(), "Failed to pack UCX rkey");
        rkey[!i] = std::make_unique<nixl::ucx::rkey>(*ep[!i], rkey_tmp.data());
    }

    /* =========================================
     *   Test Write operation
     * ========================================= */

#ifdef USE_VRAM
    gpuMemset(buffer[1], 0xbb, buf_size, "Failed to memset");
    gpuMemset(buffer[0], 0xda, buf_size, "Failed to memset");
#else
    std::memset(buffer[1], 0xbb, buf_size);
    std::memset(buffer[0], 0xda, buf_size);
#endif

    // Write request
    ret = ep[0]->write(
        buffer[0], mem[0], reinterpret_cast<uint64_t>(buffer[1]), *rkey[0], buf_size / 2, req);
    completeRequest(w, "WRITE", false, ret, req);

    // Flush to ensure that all data is in-place
    ret = ep[0]->flushEp(req);
    completeRequest(w, "WRITE", true, ret, req);

#ifdef USE_VRAM
    gpuMemcpyD2H(chk_buffer.data(), buffer[1], buf_size, "Failed to memcpy");
#else
    std::memcpy(chk_buffer.data(), buffer[1], buf_size);
#endif

    for (size_t i = 0; i < buf_size / 2; i++) {
        nixl_exit_on_failure(chk_buffer[i] == 0xda, "WRITE verification mismatch in written half");
    }
    for (size_t i = buf_size / 2; i < buf_size; i++) {
        nixl_exit_on_failure(chk_buffer[i] == 0xbb,
                             "WRITE verification mismatch in untouched half");
    }

    /* =========================================
     *   Test Read operation
     * ========================================= */

#ifdef USE_VRAM
    gpuMemset(buffer[0], 0xbb, buf_size, "Failed to memset");
    gpuMemset(buffer[1], 0xbb, buf_size / 3, "Failed to memset");
    gpuMemset(buffer[1] + buf_size / 3, 0xda, buf_size - buf_size / 3, "Failed to memset");
#else
    std::memset(buffer[0], 0xbb, buf_size);
    std::memset(buffer[1], 0xbb, buf_size / 3);
    std::memset(buffer[1] + buf_size / 3, 0xda, buf_size - buf_size / 3);
#endif

    // Read request
    ret = ep[0]->read(
        reinterpret_cast<uint64_t>(buffer[1]), *rkey[0], buffer[0], mem[0], buf_size, req);
    completeRequest(w, "READ", false, ret, req);

    // Flush to ensure that all data is in-place
    ret = ep[0]->flushEp(req);
    completeRequest(w, "READ", true, ret, req);

#ifdef USE_VRAM
    gpuMemcpyD2H(chk_buffer.data(), buffer[0], buf_size, "Failed to memcpy");
#else
    std::memcpy(chk_buffer.data(), buffer[0], buf_size);
#endif

    for (size_t i = 0; i < buf_size / 3; i++) {
        nixl_exit_on_failure(chk_buffer[i] == 0xbb, "READ verification mismatch in first third");
    }
    for (size_t i = buf_size / 3; i < buf_size; i++) {
        nixl_exit_on_failure(chk_buffer[i] == 0xda,
                             "READ verification mismatch in remaining bytes");
    }

    /* Test shutdown: destroy rkeys and disconnect endpoints before deregistering and cleanup */
    for (size_t i = 0; i < 2; i++) {
        rkey[i].reset();
        ep[i].reset();
        c[i].memDereg(mem[i]);
    }

#ifdef USE_VRAM
    gpuFree(buffer[0], "Failed to free GPU buffer 0");
    gpuFree(buffer[1], "Failed to free GPU buffer 1");
#else
    free(buffer[0]);
    free(buffer[1]);
#endif
    return 0;
}
