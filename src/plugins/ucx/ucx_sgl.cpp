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

#include "backend/backend_xfer_descs.h"
#include "common/nixl_log.h"

namespace {

// Impl that writes each descriptor pair straight to the SGL arrays. The memory handle and
// the rkey are looked up only when the metadata changes.
struct sglDescImpl {
    void
    operator()(size_t entry,
               const nixlMetaStrideDesc &local,
               size_t local_idx,
               const nixlMetaStrideDesc &remote,
               size_t remote_idx,
               size_t count) {
        const size_t length = local.len * count;

        if (local.metadataP != localMd) [[unlikely]] {
            localMd = local.metadataP;
            memh = static_cast<nixlUcxPrivateMetadata *>(localMd)->getMem().getMemh();
        }
        if (remote.metadataP != remoteMd) [[unlikely]] {
            const auto md = static_cast<nixlUcxPublicMetadata *>(remote.metadataP);
            NIXL_ASSERT(remoteMd == nullptr || remoteMd->conn == md->conn);
            remoteMd = md;
            rkey = md->getRkey(workerId).get();
        }

        localAddrs[entry] = reinterpret_cast<void *>(local.addrAt(local_idx));
        remoteAddrs[entry] = remote.addrAt(remote_idx);
        lengths[entry] = length;
        memhs[entry] = memh;
        rkeys[entry] = rkey;
    }

    // `count` local blocks `stride` bytes apart, to contiguous remote memory
    void
    operator()(size_t entry,
               const nixlMetaStrideDesc &local,
               size_t local_idx,
               const nixlMetaStrideDesc &remote,
               size_t remote_idx,
               size_t count,
               size_t stride) {
        (*this)(entry, local, local_idx, remote, remote_idx, count);
        sgl.setStrided(entry, local.len, count, stride);
    }

    nixlUcxPublicMetadata *&remoteMd;
    const size_t workerId;
    void **const localAddrs;
    uint64_t *const remoteAddrs;
    size_t *const lengths;
    ucp_mem_h *const memhs;
    ucp_rkey_h *const rkeys;
    nixl::ucx::sglXfer &sgl;

    nixlBackendMD *localMd = nullptr;
    ucp_mem_h memh = nullptr;
    ucp_rkey_h rkey = nullptr;
};

} // namespace

namespace nixl::ucx {

sglXfer::sglXfer(const nixl_meta_dlist_t &local,
                 const nixl_meta_dlist_t &remote,
                 size_t worker_id,
                 bool save_remote_md)
    : sglXfer(local.descCount(), save_remote_md) {
    size_ = local.descCount();
    NIXL_ASSERT(size_ > 0);
    conn_ = static_cast<nixlUcxPublicMetadata *>(remote[0].metadataP)->conn;

    for (size_t i = 0; i < size_; ++i) {
        const auto lmd = static_cast<nixlUcxPrivateMetadata *>(local[i].metadataP);
        const auto rmd = static_cast<nixlUcxPublicMetadata *>(remote[i].metadataP);
        NIXL_ASSERT(local[i].len == remote[i].len);
        NIXL_ASSERT(rmd->conn == conn_);

        localAddrs_[i] = reinterpret_cast<void *>(local[i].addr);
        remoteAddrs_[i] = remote[i].addr;
        lengths_[i] = local[i].len;
        memhs_[i] = lmd->getMem().getMemh();
        rkeys_[i] = rmd->getRkey(worker_id).get();
        if (remoteMds_) {
            remoteMds_[i] = rmd;
        }
    }
}

nixlXferPrepResult
sglXfer::fill(const nixlXferDescs &descs, size_t worker_id, bool local_strides) {
    nixlUcxPublicMetadata *remote_md = nullptr;
    sglDescImpl impl{
        remote_md, worker_id, localAddrs_, remoteAddrs_, lengths_, memhs_, rkeys_, *this};
    const auto side = local_strides ? nixl_strided_side_t::LOCAL : nixl_strided_side_t::NONE;
    // Only requests large enough to split need metadata for the dedicated workers.
    auto save_md = [impl, mds = remoteMds_](size_t entry, const auto &...args) mutable {
        impl(entry, args...);
        mds[entry] = impl.remoteMd;
    };
    const auto result = remoteMds_ ? descs.forEach(save_md, side) : descs.forEach(impl, side);
    if (result.status != NIXL_SUCCESS) {
        return result;
    }
    if (remote_md == nullptr) {
        return {NIXL_ERR_INVALID_PARAM};
    }

    size_ = result.descCount;
    conn_ = remote_md->conn;
    if (counts_ != nullptr) {
        setContiguous(size_);
    }
    return result;
}

void
sglXfer::setStrided(size_t entry, size_t block_len, size_t count, size_t stride) {
    NIXL_ASSERT(entry >= blocksEnd_ && entry < capacity_);
    if (counts_ == nullptr) {
        blocks_ = std::make_unique_for_overwrite<size_t[]>(3 * capacity_);
        blockLengths_ = blocks_.get();
        counts_ = blockLengths_ + capacity_;
        strides_ = counts_ + capacity_;
    }
    setContiguous(entry);
    blockLengths_[entry] = block_len;
    counts_[entry] = count;
    strides_[entry] = stride;
    blocksEnd_ = entry + 1;
}

void
sglXfer::setContiguous(size_t end) noexcept {
    for (; blocksEnd_ < end; ++blocksEnd_) {
        blockLengths_[blocksEnd_] = lengths_[blocksEnd_];
        counts_[blocksEnd_] = 1;
        strides_[blocksEnd_] = 0;
    }
}

sglXfer::sglXfer(size_t capacity, bool save_remote_md) : capacity_(capacity) {
    static_assert(sizeof(void *) == sizeof(uint64_t) && sizeof(size_t) == sizeof(uint64_t) &&
                      sizeof(nixlUcxPublicMetadata *) == sizeof(uint64_t) &&
                      sizeof(ucp_mem_h) == sizeof(uint64_t) &&
                      sizeof(ucp_rkey_h) == sizeof(uint64_t),
                  "sglXfer assumes all field types are 8 bytes wide");
    constexpr size_t field_bytes = sizeof(uint64_t);
    const size_t array_bytes = capacity * field_bytes;

    storage_ =
        std::make_unique_for_overwrite<std::byte[]>((num_fields + save_remote_md) * array_bytes);
    std::byte *const base = storage_.get();
    localAddrs_ = reinterpret_cast<void **>(base + 0 * array_bytes);
    remoteAddrs_ = reinterpret_cast<uint64_t *>(base + 1 * array_bytes);
    lengths_ = reinterpret_cast<size_t *>(base + 2 * array_bytes);
    memhs_ = reinterpret_cast<ucp_mem_h *>(base + 3 * array_bytes);
    rkeys_ = reinterpret_cast<ucp_rkey_h *>(base + 4 * array_bytes);
    if (save_remote_md) {
        remoteMds_ = reinterpret_cast<nixlUcxPublicMetadata **>(base + num_fields * array_bytes);
    }
}

void
sglXfer::bindRkeys(size_t worker_id, size_t offset, size_t count) {
    NIXL_ASSERT(remoteMds_ && offset < size_ && count <= size_ - offset);
    // A range is always bound as a whole, so its first entry tells if an earlier post did it
    if (rkeys_[offset] == remoteMds_[offset]->getRkey(worker_id).get()) {
        return;
    }
    for (size_t i = offset; i < offset + count; ++i) {
        rkeys_[i] = remoteMds_[i]->getRkey(worker_id).get();
    }
}

nixl_status_t
sglXfer::post(nixl_xfer_op_t operation, nixlUcxEp &ep, nixlUcxReq &req, size_t offset, size_t count)
    const {
    NIXL_ASSERT(offset < size_ && count <= size_ - offset);
    return operation == NIXL_WRITE ?
        ep.writeSgl(localView(offset), remoteView(offset), count, req) :
        ep.readSgl(localView(offset), remoteView(offset), count, req);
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
