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
#ifndef NIXL_SRC_PLUGINS_UCX_UCX_SGL_H
#define NIXL_SRC_PLUGINS_UCX_UCX_SGL_H

#ifdef HAVE_UCX_SGL_API

#include <cstddef>
#include <cstdint>
#include <memory>

extern "C" {
#include <ucp/api/ucp.h>
}

#include "ucx_backend.h"

namespace nixl::ucx {

class sglXfer {
public:
    sglXfer(const nixl_meta_dlist_t &local,
            const nixl_meta_dlist_t &remote,
            size_t worker_id,
            bool save_remote_md = false);

    explicit sglXfer(size_t capacity, bool save_remote_md = false);

    // With local_strides, an entry may be strided local blocks to contiguous remote memory
    [[nodiscard]] nixlXferPrepResult
    fill(const nixlXferDescs &descs, size_t worker_id, bool local_strides);

    // Makes the entry `count` local blocks of `block_len` bytes, `stride` bytes apart
    void
    setStrided(size_t entry, size_t block_len, size_t count, size_t stride);

    void
    bindRkeys(size_t worker_id, size_t offset, size_t count);

    [[nodiscard]] size_t
    size() const noexcept {
        return size_;
    }

    [[nodiscard]] bool
    hasStrides() const noexcept {
        return counts_ != nullptr;
    }

    [[nodiscard]] const ucx_connection_ptr_t &
    conn() const noexcept {
        return conn_;
    }

    [[nodiscard]] nixl_status_t
    post(nixl_xfer_op_t operation, nixlUcxEp &ep, nixlUcxReq &req, size_t offset, size_t count)
        const;

    // Adds the cost of every entry to `duration` and `err_margin`
    [[nodiscard]] nixl_status_t
    estimateCost(size_t worker_id,
                 std::chrono::microseconds &duration,
                 std::chrono::microseconds &err_margin,
                 nixl_cost_t &method) const;

private:
    [[nodiscard]] ucp_dt_local_sgl_t
    localView(size_t offset) const noexcept {
        ucp_dt_local_sgl_t view = {
            .field_mask = UCP_DT_LOCAL_SGL_FIELD_BUFFERS | UCP_DT_LOCAL_SGL_FIELD_LENGTHS |
                UCP_DT_LOCAL_SGL_FIELD_MEMHS,
            .buffers = localAddrs_ + offset,
            .lengths = lengths_ + offset,
            .memhs = memhs_ + offset,
        };
        if (counts_ != nullptr) {
            view.field_mask |= UCP_DT_LOCAL_SGL_FIELD_COUNTS | UCP_DT_LOCAL_SGL_FIELD_STRIDES;
            view.lengths = blockLengths_ + offset;
            view.counts = counts_ + offset;
            view.strides = strides_ + offset;
        }
        return view;
    }

    [[nodiscard]] ucp_dt_remote_sgl_t
    remoteView(size_t offset) const noexcept {
        return {
            .field_mask = UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS | UCP_DT_REMOTE_SGL_FIELD_LENGTHS |
                UCP_DT_REMOTE_SGL_FIELD_RKEYS,
            .remote_addrs = remoteAddrs_ + offset,
            .lengths = lengths_ + offset,
            .rkeys = rkeys_ + offset,
        };
    }

    // Local block geometry of the entries from blocksEnd_ to `end`, which are contiguous
    void
    setContiguous(size_t end) noexcept;

    static constexpr size_t num_fields = 5;

    std::unique_ptr<std::byte[]> storage_;
    void **localAddrs_;
    uint64_t *remoteAddrs_;
    size_t *lengths_;
    ucp_mem_h *memhs_;
    ucp_rkey_h *rkeys_;
    nixlUcxPublicMetadata **remoteMds_ = nullptr;
    // Local block geometry of every entry, allocated at the first strided one. lengths_ keeps
    // the bytes of each entry for the remote side.
    std::unique_ptr<size_t[]> blocks_;
    size_t *blockLengths_ = nullptr;
    size_t *counts_ = nullptr;
    size_t *strides_ = nullptr;
    size_t blocksEnd_ = 0;
    size_t capacity_;
    size_t size_ = 0;
    ucx_connection_ptr_t conn_;
};

} // namespace nixl::ucx

#endif // HAVE_UCX_SGL_API

#endif // NIXL_SRC_PLUGINS_UCX_UCX_SGL_H
