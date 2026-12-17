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

// Memory registered as VRAM_SEG by its dma-buf, written to and read from a file or block
// device through a NIXL agent with the POSIX backend, the storage device doing DMA straight
// to/from the dma-buf. The dma-buf is system memory (udmabuf), which takes the same path
// through the backend as GPU memory an application exported, and needs no GPU. See
// dmabuf_test_common.h for what the test needs.

#include <cstdio>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <thread>
#include <vector>

#include <linux/udmabuf.h>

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

// One VRAM_SEG of @p len bytes at @p addr, with what @p meta says of its dma-buf.
nixl_reg_dlist_t
vramReg(const char *addr, size_t len, const std::string &meta) {
    nixl_reg_dlist_t reg(VRAM_SEG);
    nixlBlobDesc desc;
    desc.addr = reinterpret_cast<uintptr_t>(addr);
    desc.len = len;
    desc.devId = 0;
    desc.metaInfo = meta;
    reg.addDesc(desc);
    return reg;
}

result_t
testVram(const char *path) {
    // Skipped for what the system lacks only: with io_uring and a kernel that has dma-buf
    // I/O, a backend that does not come up is a failure.
    if (!posixComesUp({{"use_uring", "true"}})) {
        std::cout << "vram: SKIPPED, the POSIX backend has no io_uring queue here\n";
        return result_t::SKIPPED;
    }

    nixlAgentConfig cfg(false);
    nixlAgent agent(agent_name, cfg);
    nixl_b_params_t params = {{"use_uring", "true"}, {"uring_dmabuf", "true"}};
    nixlBackendH *posix = nullptr;
    if (agent.createBackend("POSIX", params, posix) != NIXL_SUCCESS) {
        if (!kernelHasDmabufIo()) {
            std::cout << "vram: SKIPPED, the kernel is older than Linux 7.4 and the POSIX "
                         "backend does not come up with uring_dmabuf\n";
            return result_t::SKIPPED;
        }
        TEST_CHECK(false, "the POSIX backend does not come up with uring_dmabuf");
    }

    const int dev_fd = open("/dev/udmabuf", O_RDWR);
    if (dev_fd < 0) {
        std::cout << "vram: SKIPPED, cannot open /dev/udmabuf: " << strerror(errno) << "\n";
        return result_t::SKIPPED;
    }

    // One dma-buf with the memory to write from in its first half and the memory to read
    // to in its second, so that a registration which starts within the dma-buf is tested.
    const size_t dmabuf_size = 2 * total_size;
    const int mem_fd = memfd_create("nixl-posix-vram-dmabuf-test", MFD_ALLOW_SEALING);
    TEST_CHECK(mem_fd >= 0, "memfd_create: " << strerror(errno));
    TEST_CHECK(ftruncate(mem_fd, dmabuf_size) == 0, "ftruncate: " << strerror(errno));
    TEST_CHECK(fcntl(mem_fd, F_ADD_SEALS, F_SEAL_SHRINK) == 0,
               "F_SEAL_SHRINK: " << strerror(errno));

    struct udmabuf_create create = {};
    create.memfd = mem_fd;
    create.size = dmabuf_size;
    const int dmabuf_fd = ioctl(dev_fd, UDMABUF_CREATE, &create);
    TEST_CHECK(dmabuf_fd >= 0, "UDMABUF_CREATE: " << strerror(errno));

    char *mem = static_cast<char *>(
        mmap(nullptr, dmabuf_size, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, 0));
    TEST_CHECK(mem != MAP_FAILED, "mmap: " << strerror(errno));
    char *src = mem;
    char *dst = mem + total_size;

    nixl_opt_args_t opt_args;
    opt_args.backends.push_back(posix);
    const std::string meta = "dmabuf:" + std::to_string(dmabuf_fd);

    // What the backend has to refuse: memory with no dma-buf, a descriptor that is not one,
    // and memory that does not fit the dma-buf.
    int pipe_fds[2];
    TEST_CHECK(pipe(pipe_fds) == 0, "pipe: " << strerror(errno));
    for (const std::string &bad : {std::string(),
                                   std::string("dmabuf:"),
                                   meta + ":x",
                                   "dmabuf:" + std::to_string(pipe_fds[0]),
                                   meta + ":" + std::to_string(total_size + host_align)}) {
        nixl_reg_dlist_t bad_reg = vramReg(src, total_size, bad);
        TEST_CHECK(agent.registerMem(bad_reg, &opt_args) != NIXL_SUCCESS,
                   "VRAM_SEG was registered with metaInfo \"" << bad << "\"");
    }
    close(pipe_fds[0]);
    close(pipe_fds[1]);

    // No offset is offset 0.
    nixl_reg_dlist_t src_reg = vramReg(src, total_size, meta);
    nixl_reg_dlist_t dst_reg = vramReg(dst, total_size, meta + ":" + std::to_string(total_size));
    TEST_CHECK(agent.registerMem(src_reg, &opt_args) == NIXL_SUCCESS,
               "registering VRAM_SEG at the start of the dma-buf");
    TEST_CHECK(agent.registerMem(dst_reg, &opt_args) == NIXL_SUCCESS,
               "registering VRAM_SEG within the dma-buf");

    // The backend keeps a descriptor of its own: the application may close its one.
    close(dmabuf_fd);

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
        src_list.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(src) + off, block_size, 0));
        dst_list.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(dst) + off, block_size, 0));
        file_list.addDesc(nixlBasicDesc(off, block_size, 1));
    }

    std::vector<char> pattern(total_size);
    fillPattern(pattern.data(), total_size, freshSeed());
    memcpy(src, pattern.data(), total_size);
    memset(dst, 0, total_size);

    nixl_status_t status = agentTransfer(agent, NIXL_WRITE, src_list, file_list);
    TEST_CHECK(status == NIXL_SUCCESS,
               "write from the dma-buf: " << nixlEnumStrings::statusStr(status));
    TEST_CHECK(targetHolds(path, pattern.data()),
               "the target does not hold what was written from the dma-buf");

    status = agentTransfer(agent, NIXL_READ, dst_list, file_list);
    TEST_CHECK(status == NIXL_SUCCESS,
               "read to the dma-buf: " << nixlEnumStrings::statusStr(status));
    TEST_CHECK(memcmp(dst, pattern.data(), total_size) == 0,
               "the dma-buf does not hold what was read from the target");

    TEST_CHECK(agent.deregisterMem(file_reg, &opt_args) == NIXL_SUCCESS, "deregistering the file");
    TEST_CHECK(agent.deregisterMem(src_reg, &opt_args) == NIXL_SUCCESS, "deregistering VRAM_SEG");
    TEST_CHECK(agent.deregisterMem(dst_reg, &opt_args) == NIXL_SUCCESS, "deregistering VRAM_SEG");

    munmap(mem, dmabuf_size);
    close(mem_fd);
    close(dev_fd);
    std::cout << "vram: PASSED\n";
    return result_t::PASSED;
}
} // namespace

int
main(int argc, char *argv[]) {
    const char *path = targetPath(argc, argv);
    return path ? exitCode(testVram(path)) : exit_skip;
}
