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

#ifndef POSIX_IO_URING_DMABUF_H
#define POSIX_IO_URING_DMABUF_H

#include <cstdint>

// The io_uring interface for dma-buf backed registered buffers, added in Linux 7.4. It is
// declared here under names of our own, as the liburing that NIXL builds against may ship
// kernel headers that predate it or, later, ones that define it.

// io_uring_register(2) opcodes
constexpr unsigned NIXL_IORING_REGISTER_BUFFERS2 = 15;
constexpr unsigned NIXL_IORING_REGISTER_BUFFERS_UPDATE = 16;

// io_uring_rsrc_register::flags: register a table of empty slots.
constexpr uint32_t NIXL_IORING_RSRC_REGISTER_SPARSE = 1U << 0;

// struct io_uring_rsrc_register
struct nixlIoUringRsrcRegister {
    uint32_t nr;
    uint32_t flags;
    uint64_t resv2;
    uint64_t data;
    uint64_t tags;
};

// struct io_uring_rsrc_update2
struct nixlIoUringRsrcUpdate2 {
    uint32_t offset;
    uint32_t flags;
    uint64_t data;
    uint64_t tags;
    uint32_t nr;
    uint32_t resv2;
};

// io_uring_params::features: the kernel takes struct io_uring_regbuf_desc.
constexpr uint32_t NIXL_IORING_FEAT_REGBUF_TYPES = 1U << 18;

// io_uring_rsrc_update2::flags, the field older headers call resv: data points to an array
// of struct io_uring_regbuf_desc instead of struct iovec.
constexpr uint32_t NIXL_IORING_RSRC_UPDATE_EXTENDED = 1U << 1;

// io_uring_regbuf_desc::type
constexpr uint32_t NIXL_IO_REGBUF_TYPE_EMPTY = 0;
constexpr uint32_t NIXL_IO_REGBUF_TYPE_DMABUF = 2;

// struct io_uring_regbuf_desc
struct nixlIoUringRegbufDesc {
    uint32_t type;
    uint32_t flags;
    uint64_t size;
    uint64_t uaddr;
    int32_t dmabuf_fd;
    int32_t target_fd;
    uint64_t resv[6];
};

static_assert(sizeof(nixlIoUringRsrcRegister) == 32, "must match struct io_uring_rsrc_register");
static_assert(sizeof(nixlIoUringRsrcUpdate2) == 32, "must match struct io_uring_rsrc_update2");
static_assert(sizeof(nixlIoUringRegbufDesc) == 80, "must match struct io_uring_regbuf_desc");

#endif // POSIX_IO_URING_DMABUF_H
