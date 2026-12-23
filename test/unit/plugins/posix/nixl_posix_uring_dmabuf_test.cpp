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

// System memory as a dma-buf (udmabuf), written to and read from a file or block device
// through the io_uring queue of the POSIX backend, the storage device doing DMA straight
// to/from the dma-buf. See dmabuf_test_common.h for what it needs.

#include <functional>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <vector>

#include <linux/udmabuf.h>

#include "dmabuf_test_common.h"
#include "io_queue.h"

namespace {
constexpr auto io_timeout = std::chrono::seconds(60);

struct ioCounts {
    size_t done = 0;
    size_t errors = 0;
};

void
ioDone(void *ctx, uint32_t, int error) {
    auto *counts = static_cast<ioCounts *>(ctx);
    counts->done++;
    counts->errors += error != 0;
}

// One I/O per block, to block offsets within the dma-buf.
bool
queueTransfer(nixlPosixIOQueue &queue,
              int fd,
              uint32_t buf_index,
              bool read,
              const std::function<bool()> &before_post = {}) {
    ioCounts counts;
    for (size_t i = 0; i < num_blocks; i++) {
        const size_t off = i * block_size;
        if (queue.enqueueDmabuf(fd, buf_index, off, block_size, off, read, ioDone, &counts) !=
            NIXL_SUCCESS) {
            return false;
        }
    }
    if (before_post && !before_post()) {
        return false;
    }
    if (queue.post() < 0) {
        return false;
    }

    const auto deadline = std::chrono::steady_clock::now() + io_timeout;
    while (counts.done < num_blocks) {
        if (queue.poll() < 0 || std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(poll_pause);
    }
    return counts.errors == 0;
}

result_t
testUdmabuf(const char *path) {
    auto queue = nixlPosixIOQueue::instantiate("URING", 64, 16);
    TEST_CHECK(queue, "creating the io_uring queue");
    if (!queue->supportsDmabuf()) {
        std::cout << "udmabuf: SKIPPED, the kernel has no dma-buf registered buffers\n";
        return result_t::SKIPPED;
    }

    const int dev_fd = open("/dev/udmabuf", O_RDWR);
    if (dev_fd < 0) {
        std::cout << "udmabuf: SKIPPED, cannot open /dev/udmabuf: " << strerror(errno) << "\n";
        return result_t::SKIPPED;
    }

    const int mem_fd = memfd_create("nixl-posix-dmabuf-test", MFD_ALLOW_SEALING);
    TEST_CHECK(mem_fd >= 0, "memfd_create: " << strerror(errno));
    TEST_CHECK(ftruncate(mem_fd, total_size) == 0, "ftruncate: " << strerror(errno));
    TEST_CHECK(fcntl(mem_fd, F_ADD_SEALS, F_SEAL_SHRINK) == 0,
               "F_SEAL_SHRINK: " << strerror(errno));

    struct udmabuf_create create = {};
    create.memfd = mem_fd;
    create.size = total_size;
    const int dmabuf_fd = ioctl(dev_fd, UDMABUF_CREATE, &create);
    TEST_CHECK(dmabuf_fd >= 0, "UDMABUF_CREATE: " << strerror(errno));

    char *mem = static_cast<char *>(
        mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, 0));
    TEST_CHECK(mem != MAP_FAILED, "mmap: " << strerror(errno));

    const int fd = open(path, O_RDWR | O_DIRECT);
    TEST_CHECK(fd >= 0, "open " << path << ": " << strerror(errno));

    std::vector<char> pattern(total_size);
    fillPattern(pattern.data(), total_size, 0x75646d6100000000ULL);

    // Twice, the second time with a mapping that reuses what the first one released.
    for (int round = 0; round < 2; round++) {
        uint32_t buf_index = 0;
        TEST_CHECK(queue->registerDmabuf(dmabuf_fd, fd, buf_index) == NIXL_SUCCESS,
                   "registering the udmabuf for " << path);

        memcpy(mem, pattern.data(), total_size);
        TEST_CHECK(queueTransfer(*queue, fd, buf_index, false), "write from the udmabuf");
        TEST_CHECK(targetHolds(path, pattern.data()),
                   "the target does not hold what was written from the udmabuf");

        memset(mem, 0, total_size);
        TEST_CHECK(queueTransfer(*queue, fd, buf_index, true), "read to the udmabuf");
        TEST_CHECK(memcmp(mem, pattern.data(), total_size) == 0,
                   "the udmabuf does not hold what was read from the target");

        queue->unregisterDmabuf(buf_index);
    }

    // Queued I/O goes to the dma-buf it was queued for, also if that is unregistered and
    // another one registered before the I/O is submitted.
    const int other_mem_fd = memfd_create("nixl-posix-dmabuf-test-other", MFD_ALLOW_SEALING);
    TEST_CHECK(other_mem_fd >= 0, "memfd_create: " << strerror(errno));
    TEST_CHECK(ftruncate(other_mem_fd, total_size) == 0, "ftruncate: " << strerror(errno));
    TEST_CHECK(fcntl(other_mem_fd, F_ADD_SEALS, F_SEAL_SHRINK) == 0,
               "F_SEAL_SHRINK: " << strerror(errno));
    create.memfd = other_mem_fd; // left zeroed, unlike the pattern
    const int other_dmabuf_fd = ioctl(dev_fd, UDMABUF_CREATE, &create);
    TEST_CHECK(other_dmabuf_fd >= 0, "UDMABUF_CREATE: " << strerror(errno));

    fillPattern(pattern.data(), total_size, 0x7265757300000000ULL);
    memcpy(mem, pattern.data(), total_size);
    uint32_t buf_index = 0;
    uint32_t other_index = 0;
    TEST_CHECK(queue->registerDmabuf(dmabuf_fd, fd, buf_index) == NIXL_SUCCESS,
               "registering the udmabuf for " << path);
    const auto replace = [&]() {
        ioCounts unused;
        queue->unregisterDmabuf(buf_index);
        return queue->registerDmabuf(other_dmabuf_fd, fd, other_index) == NIXL_SUCCESS &&
            other_index != buf_index &&
            queue->enqueueDmabuf(fd, buf_index, 0, block_size, 0, false, ioDone, &unused) !=
            NIXL_SUCCESS;
    };
    TEST_CHECK(queueTransfer(*queue, fd, buf_index, false, replace),
               "write from a udmabuf that was unregistered while the write was queued");
    TEST_CHECK(targetHolds(path, pattern.data()),
               "the target does not hold what was queued from the unregistered udmabuf");
    queue->unregisterDmabuf(other_index);

    // An unregistered index takes no I/O, also before its slot is handed out again.
    TEST_CHECK(queue->registerDmabuf(dmabuf_fd, fd, buf_index) == NIXL_SUCCESS,
               "registering the udmabuf for " << path);
    queue->unregisterDmabuf(buf_index);
    ioCounts stale;
    TEST_CHECK(queue->enqueueDmabuf(fd, buf_index, 0, block_size, 0, false, ioDone, &stale) ==
                   NIXL_ERR_INVALID_PARAM,
               "I/O was queued for an unregistered index");
    TEST_CHECK(queue->post() >= 0 && queue->poll() >= 0, "driving the queue");
    TEST_CHECK(stale.done == 0, "I/O for an unregistered index completed");

    // Unregistering an index twice releases its slot once: the next two registrations do
    // not share an index.
    queue->unregisterDmabuf(buf_index);
    TEST_CHECK(queue->registerDmabuf(dmabuf_fd, fd, buf_index) == NIXL_SUCCESS,
               "registering the udmabuf for " << path);
    TEST_CHECK(queue->registerDmabuf(other_dmabuf_fd, fd, other_index) == NIXL_SUCCESS,
               "registering the other udmabuf for " << path);
    TEST_CHECK(other_index != buf_index, "two registered dma-bufs share an index");
    fillPattern(pattern.data(), total_size, 0x7477696365000000ULL);
    memcpy(mem, pattern.data(), total_size);
    TEST_CHECK(queueTransfer(*queue, fd, buf_index, false),
               "write from the udmabuf registered first");
    TEST_CHECK(targetHolds(path, pattern.data()),
               "the target does not hold what the udmabuf registered first has");
    queue->unregisterDmabuf(buf_index);
    queue->unregisterDmabuf(other_index);

    close(other_dmabuf_fd);
    close(other_mem_fd);

    close(fd);
    munmap(mem, total_size);
    close(dmabuf_fd);
    close(mem_fd);
    close(dev_fd);
    std::cout << "udmabuf: PASSED\n";
    return result_t::PASSED;
}
} // namespace

int
main(int argc, char *argv[]) {
    const char *path = targetPath(argc, argv);
    return path ? exitCode(testUdmabuf(path)) : exit_skip;
}
