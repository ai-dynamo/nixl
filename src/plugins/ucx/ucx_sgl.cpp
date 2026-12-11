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

#include "ucx_sgl.h"

#ifdef HAVE_UCX_SGL_API

#include "backend/backend_merge.h"
#include "common/nixl_log.h"

namespace {

// Merge impl that writes each block straight to the SGL arrays. The memory handle and the
// rkey are looked up only when a block leaves the cached stride runs.
struct sglMergeImpl {
    void
    operator()(const nixlMetaStrideDesc &local_run,
               size_t local_idx,
               const nixlMetaStrideDesc &remote_run,
               size_t remote_idx,
               size_t seq_count) {
        if (&local_run != localRun) [[unlikely]] {
            localRun = &local_run;
            memh = static_cast<nixlUcxPrivateMetadata *>(local_run.metadataP)->getMem().getMemh();
        }
        if (&remote_run != remoteRun) [[unlikely]] {
            const auto md = static_cast<nixlUcxPublicMetadata *>(remote_run.metadataP);
            NIXL_ASSERT(remoteMd == nullptr || remoteMd->conn == md->conn);
            remoteRun = &remote_run;
            remoteMd = md;
            rkey = md->getRkey(workerId).get();
        }

        // Advanced before the stores, which may alias the count
        const size_t entry = count;
        count = entry + 1;
        localAddrs[entry] = reinterpret_cast<void *>(
            local_run.addr + (local_idx - local_run.start_idx) * local_run.stride);
        remoteAddrs[entry] =
            remote_run.addr + (remote_idx - remote_run.start_idx) * remote_run.stride;
        lengths[entry] = local_run.len * seq_count;
        memhs[entry] = memh;
        rkeys[entry] = rkey;
    }

    // Results, kept by the caller: the merge takes the impl by value
    size_t &count;
    nixlUcxPublicMetadata *&remoteMd;

    const size_t workerId;
    void **const localAddrs;
    uint64_t *const remoteAddrs;
    size_t *const lengths;
    ucp_mem_h *const memhs;
    ucp_rkey_h *const rkeys;

    const nixlMetaStrideDesc *localRun = nullptr;
    const nixlMetaStrideDesc *remoteRun = nullptr;
    ucp_mem_h memh = nullptr;
    ucp_rkey_h rkey = nullptr;
};

} // namespace

namespace nixl::ucx {

sglXfer::sglXfer(const nixl_meta_dlist_t &local,
                 const nixl_meta_dlist_t &remote,
                 size_t worker_id,
                 size_t start_idx,
                 size_t end_idx) {
    NIXL_ASSERT(end_idx > start_idx);
    size_ = end_idx - start_idx;
    conn_ = static_cast<nixlUcxPublicMetadata *>(remote[start_idx].metadataP)->conn;
    allocate(size_);

    for (size_t i = start_idx; i < end_idx; ++i) {
        const size_t out = i - start_idx;
        const auto lmd = static_cast<nixlUcxPrivateMetadata *>(local[i].metadataP);
        const auto rmd = static_cast<nixlUcxPublicMetadata *>(remote[i].metadataP);
        NIXL_ASSERT(local[i].len == remote[i].len);
        NIXL_ASSERT(rmd->conn == conn_);

        localAddrs_[out] = reinterpret_cast<void *>(local[i].addr);
        remoteAddrs_[out] = static_cast<uint64_t>(remote[i].addr);
        lengths_[out] = local[i].len;
        memhs_[out] = lmd->getMem().getMemh();
        rkeys_[out] = rmd->getRkey(worker_id).get();
    }
}

sglXfer::sglXfer(size_t capacity) {
    allocate(capacity);
}

nixl_status_t
sglXfer::merge(nixlIndexMerge &merge, size_t worker_id, size_t offset, size_t count) {
    size_t entries = 0;
    nixlUcxPublicMetadata *remote_md = nullptr;
    const nixl_status_t status = merge.run(
        sglMergeImpl{
            entries, remote_md, worker_id, localAddrs_, remoteAddrs_, lengths_, memhs_, rkeys_},
        offset,
        count);
    if (status != NIXL_SUCCESS) {
        return status;
    }

    size_ = entries;
    conn_ = remote_md->conn;
    return NIXL_SUCCESS;
}

void
sglXfer::allocate(size_t capacity) {
    static_assert(sizeof(void *) == sizeof(uint64_t) && sizeof(size_t) == sizeof(uint64_t) &&
                      sizeof(ucp_mem_h) == sizeof(uint64_t) &&
                      sizeof(ucp_rkey_h) == sizeof(uint64_t),
                  "sglXfer assumes all field types are 8 bytes wide");
    constexpr size_t field_bytes = sizeof(uint64_t);
    const size_t array_bytes = capacity * field_bytes;

    storage_ = std::make_unique_for_overwrite<std::byte[]>(num_fields * array_bytes);
    std::byte *const base = storage_.get();
    localAddrs_ = reinterpret_cast<void **>(base + 0 * array_bytes);
    remoteAddrs_ = reinterpret_cast<uint64_t *>(base + 1 * array_bytes);
    lengths_ = reinterpret_cast<size_t *>(base + 2 * array_bytes);
    memhs_ = reinterpret_cast<ucp_mem_h *>(base + 3 * array_bytes);
    rkeys_ = reinterpret_cast<ucp_rkey_h *>(base + 4 * array_bytes);
}

nixl_status_t
sglXfer::post(nixl_xfer_op_t operation, nixlUcxEp &ep, nixlUcxReq &req) const {
    return operation == NIXL_WRITE ? ep.writeSgl(localView(), remoteView(), size_, req) :
                                     ep.readSgl(localView(), remoteView(), size_, req);
}

nixl_status_t
sglXfer::estimateCost(size_t worker_id,
                      std::chrono::microseconds &duration,
                      std::chrono::microseconds &err_margin,
                      nixl_cost_t &method) const {
    nixlUcxEp &ep = *conn_->getEp(worker_id);
    for (size_t i = 0; i < size_; ++i) {
        std::chrono::microseconds entry_duration;
        std::chrono::microseconds entry_err_margin;
        const nixl_status_t status =
            ep.estimateCost(lengths_[i], entry_duration, entry_err_margin, method);
        if (status != NIXL_SUCCESS) {
            NIXL_ERROR << "Worker failed to estimate cost for segment " << i
                       << " status: " << status;
            return status;
        }

        duration += entry_duration;
        err_margin += entry_err_margin;
    }

    return NIXL_SUCCESS;
}

} // namespace nixl::ucx

#endif // HAVE_UCX_SGL_API
