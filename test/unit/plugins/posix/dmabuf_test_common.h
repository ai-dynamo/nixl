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

#ifndef NIXL_TEST_UNIT_PLUGINS_POSIX_DMABUF_TEST_COMMON_H
#define NIXL_TEST_UNIT_PLUGINS_POSIX_DMABUF_TEST_COMMON_H

// Shared by the tests of I/O between a dma-buf and a file or block device. They need Linux
// 7.4 or later and a target that supports dma-buf I/O, such as an NVMe block device, and
// OVERWRITE the start of the target.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <random>
#include <unistd.h>

constexpr int exit_skip = 77; // what meson takes for a skipped test
constexpr size_t block_size = 1024 * 1024;
constexpr size_t num_blocks = 8;
constexpr size_t total_size = block_size * num_blocks;
constexpr size_t host_align = 4096;
constexpr auto poll_pause = std::chrono::microseconds(100);

enum class result_t { PASSED, SKIPPED, FAILED };

#define TEST_CHECK(cond, msg)                       \
    do {                                            \
        if (!(cond)) {                              \
            std::cerr << "FAILED: " << msg << "\n"; \
            return result_t::FAILED;                \
        }                                           \
    } while (0)

inline int
exitCode(result_t result) {
    switch (result) {
    case result_t::PASSED:
        return EXIT_SUCCESS;
    case result_t::SKIPPED:
        return exit_skip;
    default:
        return EXIT_FAILURE;
    }
}

// The file or block device to overwrite: the first argument, or the environment.
inline const char *
targetPath(int argc, char *argv[]) {
    const char *path = argc > 1 ? argv[1] : getenv("NIXL_POSIX_DMABUF_TEST_PATH");
    if (!path) {
        std::cout << "SKIPPED: no target. Pass a file or block device to OVERWRITE the start "
                     "of, or set NIXL_POSIX_DMABUF_TEST_PATH\n";
    }
    return path;
}

// A seed no earlier run or round had, so that a target still holding what an earlier one
// wrote does not pass for one that was written to.
inline uint64_t
freshSeed() {
    static std::mt19937_64 gen(
        std::random_device{}() ^
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    return gen();
}

inline void
fillPattern(char *buf, size_t len, uint64_t seed) {
    for (size_t i = 0; i < len; i += sizeof(uint64_t)) {
        const uint64_t val = seed + i; // differs in every block
        memcpy(buf + i, &val, sizeof(val));
    }
}

// What the target holds, read without the page cache.
inline bool
targetHolds(const char *path, const char *expected) {
    void *buf = nullptr;
    if (posix_memalign(&buf, host_align, total_size) != 0) {
        return false;
    }
    const int fd = open(path, O_RDONLY | O_DIRECT);
    const bool ok = fd >= 0 && pread(fd, buf, total_size, 0) == static_cast<ssize_t>(total_size) &&
        memcmp(buf, expected, total_size) == 0;
    if (fd >= 0) {
        close(fd);
    }
    free(buf);
    return ok;
}

#endif // NIXL_TEST_UNIT_PLUGINS_POSIX_DMABUF_TEST_COMMON_H
