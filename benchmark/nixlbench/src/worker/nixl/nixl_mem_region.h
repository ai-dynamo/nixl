/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_WORKER_NIXL_NIXL_MEM_REGION_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_WORKER_NIXL_NIXL_MEM_REGION_H

#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>
#include <nixl.h>
#include "utils/utils.h"

#define CHECK_NIXL_ERROR(result, message)                                                     \
    do {                                                                                      \
        const nixl_status_t _r = (result);                                                    \
        if (0 != _r) {                                                                        \
            std::cerr << "NIXL: " << message << " (" << nixlEnumStrings::statusStr(_r) << ")" \
                      << std::endl;                                                           \
            exit(EXIT_FAILURE);                                                               \
        }                                                                                     \
    } while (0)

// Convert a vector of xferBenchIOV into a nixl_reg_dlist_t of the given segment type.
inline nixl_reg_dlist_t
iovListToNixlRegDlist(const std::vector<xferBenchIOV> &iov_list,
                      nixl_mem_t seg_type,
                      bool for_query = false) {
    // Size the list up front to avoid re-allocations while filling it.
    nixl_reg_dlist_t dlist(seg_type, iov_list.size());
    for (size_t i = 0; i < iov_list.size(); ++i) {
        const xferBenchIOV &iov = iov_list[i];
        nixlBlobDesc &desc = dlist[i];
        desc.addr = iov.addr;
        desc.len = iov.len;
        desc.devId = iov.devId;
        // File queries need the path, but FD registration could parse it as a path-mode spec.
        if (seg_type != FILE_SEG || for_query) {
            desc.metaInfo = iov.metaInfo;
        }
    }
    return dlist;
}

// RAII wrapper around a backing file descriptor: closes the fd on destruction.
struct xferFileState {
    int fd = -1;
    std::string filename;
    uint64_t file_size = 0;
    uint64_t offset = 0;

    xferFileState() = default;

    xferFileState(int fd, std::string filename, uint64_t file_size, uint64_t offset) noexcept
        : fd(fd),
          filename(std::move(filename)),
          file_size(file_size),
          offset(offset) {}

    ~xferFileState() {
        closeFd();
    }

    xferFileState(xferFileState &&o) noexcept
        : fd(std::exchange(o.fd, -1)),
          filename(std::move(o.filename)),
          file_size(o.file_size),
          offset(o.offset) {}

    xferFileState &
    operator=(xferFileState &&o) noexcept {
        if (this != &o) {
            closeFd();
            fd = std::exchange(o.fd, -1);
            filename = std::move(o.filename);
            file_size = o.file_size;
            offset = o.offset;
        }
        return *this;
    }

    xferFileState(const xferFileState &) = delete;
    xferFileState &
    operator=(const xferFileState &) = delete;

private:
    void
    closeFd() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

// Per-IOV cleanup for the given segment type; no-op for types that own nothing.
void
cleanupIov(nixl_mem_t seg_type, xferBenchIOV &iov);

// RAII wrapper around a NIXL memory registration: deregisters the memory and
// runs the per-IOV cleanup on destruction.
class NixlMemRegion {
    nixlAgent &agent_;
    nixlBackendH *backend_ = nullptr;
    nixl_mem_t seg_type_ = DRAM_SEG;
    std::vector<xferBenchIOV> iovs_;
    nixl_opt_args_t cached_opt_args_;

public:
    NixlMemRegion(nixlAgent &agent,
                  nixlBackendH *backend,
                  nixl_mem_t seg_type,
                  std::vector<xferBenchIOV> iovs);
    ~NixlMemRegion();
    NixlMemRegion(NixlMemRegion &&o) noexcept;
    // Move-only; a reference member makes the region non-assignable, which is
    // fine since it is only ever emplaced into / cleared from vectors.
    NixlMemRegion &
    operator=(NixlMemRegion &&o) = delete;
    NixlMemRegion(const NixlMemRegion &) = delete;
    NixlMemRegion &
    operator=(const NixlMemRegion &) = delete;

    const std::vector<xferBenchIOV> &
    iovs() const {
        return iovs_;
    }

    std::vector<xferBenchIOV> &
    iovs() {
        return iovs_;
    }

private:
    void
    release();
};

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_WORKER_NIXL_NIXL_MEM_REGION_H
