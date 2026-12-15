/*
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

// GPU memory registered as VRAM_SEG, written to and read from a file or block device
// through a NIXL agent with the POSIX backend, the storage device doing DMA straight to/from
// a dma-buf of the GPU memory. See dmabuf_test_common.h for what it needs.

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>
#include <sys/utsname.h>

#include "dmabuf_test_common.h"
#include "nixl.h"
#include "nixl_descriptors.h"
#include "nixl_params.h"

namespace {
const std::string agent_name = "PosixDmabufTester";

nixl_status_t
agentTransfer(nixlAgent &agent,
              nixl_xfer_op_t op,
              const nixl_xfer_dlist_t &mem,
              const nixl_xfer_dlist_t &file) {
    nixlXferReqH *req = nullptr;
    nixl_status_t status = agent.createXferReq(op, mem, file, agent_name, req);
    if (status != NIXL_SUCCESS) {
        return status;
    }

    status = agent.postXferReq(req);
    while (status == NIXL_IN_PROG) {
        std::this_thread::sleep_for(poll_pause);
        status = agent.getXferStatus(req);
    }

    agent.releaseXferReq(req);
    return status;
}

// Linux 7.4 is the first release with dma-buf registered buffers.
bool
kernelHasDmabufIo() {
    struct utsname name;
    int major = 0;
    int minor = 0;
    if (uname(&name) != 0 || sscanf(name.release, "%d.%d", &major, &minor) != 2) {
        return false;
    }
    return major > 7 || (major == 7 && minor >= 4);
}

bool
posixComesUp(const nixl_b_params_t &params) {
    nixlAgentConfig cfg(false);
    nixlAgent agent(agent_name + "Probe", cfg);
    nixlBackendH *posix = nullptr;
    return agent.createBackend("POSIX", params, posix) == NIXL_SUCCESS;
}

result_t
testGpu(const char *path) {
    void *gpu_src = nullptr;
    void *gpu_dst = nullptr;
    int num_gpus = 0;
    if (hipInit(0) != hipSuccess || hipGetDeviceCount(&num_gpus) != hipSuccess || num_gpus == 0) {
        std::cout << "gpu: SKIPPED, no GPU\n";
        return result_t::SKIPPED;
    }

    // Skipped for what the system lacks only: with io_uring and a kernel that has dma-buf
    // I/O, a backend that does not come up is a failure.
    if (!posixComesUp({{"use_uring", "true"}})) {
        std::cout << "gpu: SKIPPED, the POSIX backend has no io_uring queue here\n";
        return result_t::SKIPPED;
    }

    nixlAgentConfig cfg(false);
    nixlAgent agent(agent_name, cfg);
    nixl_b_params_t params = {{"use_uring", "true"}, {"uring_dmabuf", "true"}};
    nixlBackendH *posix = nullptr;
    if (agent.createBackend("POSIX", params, posix) != NIXL_SUCCESS) {
        if (!kernelHasDmabufIo()) {
            std::cout << "gpu: SKIPPED, the kernel is older than Linux 7.4 and the POSIX "
                         "backend does not come up with uring_dmabuf\n";
            return result_t::SKIPPED;
        }
        TEST_CHECK(false, "the POSIX backend does not come up with uring_dmabuf");
    }

    TEST_CHECK(hipMalloc(&gpu_src, total_size) == hipSuccess, "hipMalloc");
    TEST_CHECK(hipMalloc(&gpu_dst, total_size) == hipSuccess, "hipMalloc");

    std::vector<char> pattern(total_size);
    std::vector<char> host(total_size);
    fillPattern(pattern.data(), total_size, freshSeed());
    TEST_CHECK(hipMemcpy(gpu_src, pattern.data(), total_size, hipMemcpyHostToDevice) == hipSuccess,
               "hipMemcpy to the GPU");
    TEST_CHECK(hipMemcpy(gpu_dst, host.data(), total_size, hipMemcpyHostToDevice) == hipSuccess,
               "hipMemcpy to the GPU");

    nixl_opt_args_t opt_args;
    opt_args.backends.push_back(posix);

    nixl_reg_dlist_t mem_reg(VRAM_SEG);
    for (void *buf : {gpu_src, gpu_dst}) {
        nixlBlobDesc desc;
        desc.addr = reinterpret_cast<uintptr_t>(buf);
        desc.len = total_size;
        desc.devId = 0;
        mem_reg.addDesc(desc);
    }
    TEST_CHECK(agent.registerMem(mem_reg, &opt_args) == NIXL_SUCCESS, "registering VRAM_SEG");

    nixl_reg_dlist_t file_reg(FILE_SEG);
    nixlBlobDesc file_desc;
    file_desc.addr = 0;
    file_desc.len = total_size;
    file_desc.devId = 1;
    file_desc.metaInfo = std::string("rw,direct:") + path;
    file_reg.addDesc(file_desc);
    TEST_CHECK(agent.registerMem(file_reg, &opt_args) == NIXL_SUCCESS, "registering " << path);

    // One descriptor per block, so that the I/O is to offsets within the memory.
    nixl_xfer_dlist_t src_list(VRAM_SEG);
    nixl_xfer_dlist_t dst_list(VRAM_SEG);
    nixl_xfer_dlist_t file_list(FILE_SEG);
    for (size_t i = 0; i < num_blocks; i++) {
        const size_t off = i * block_size;
        src_list.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(gpu_src) + off, block_size, 0));
        dst_list.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(gpu_dst) + off, block_size, 0));
        file_list.addDesc(nixlBasicDesc(off, block_size, 1));
    }

    nixl_status_t status = agentTransfer(agent, NIXL_WRITE, src_list, file_list);
    TEST_CHECK(status == NIXL_SUCCESS,
               "write from the GPU: " << nixlEnumStrings::statusStr(status));
    TEST_CHECK(targetHolds(path, pattern.data()),
               "the target does not hold what was written from the GPU");

    status = agentTransfer(agent, NIXL_READ, dst_list, file_list);
    TEST_CHECK(status == NIXL_SUCCESS, "read to the GPU: " << nixlEnumStrings::statusStr(status));
    TEST_CHECK(hipMemcpy(host.data(), gpu_dst, total_size, hipMemcpyDeviceToHost) == hipSuccess,
               "hipMemcpy from the GPU");
    TEST_CHECK(host == pattern, "the GPU does not hold what was read from the target");

    TEST_CHECK(agent.deregisterMem(file_reg, &opt_args) == NIXL_SUCCESS, "deregistering the file");
    TEST_CHECK(agent.deregisterMem(mem_reg, &opt_args) == NIXL_SUCCESS, "deregistering VRAM_SEG");
    TEST_CHECK(hipFree(gpu_src) == hipSuccess, "hipFree");
    TEST_CHECK(hipFree(gpu_dst) == hipSuccess, "hipFree");

    std::cout << "gpu: PASSED\n";
    return result_t::PASSED;
}
} // namespace

int
main(int argc, char *argv[]) {
    const char *path = targetPath(argc, argv);
    return path ? exitCode(testGpu(path)) : exit_skip;
}
