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

#include <algorithm>

#include "common/nixl_log.h"

namespace nixl::ucx {

sglXfer::sglXfer(const nixl_meta_dlist_t &local,
                 const nixl_meta_dlist_t &remote,
                 size_t worker_id,
                 size_t start_idx,
                 size_t end_idx) {
    NIXL_ASSERT(end_idx > start_idx);
    size_ = end_idx - start_idx;
    conn_ = static_cast<nixlUcxPublicMetadata *>(remote[start_idx].metadataP)->conn;

    const std::span<const nixlDescStride> strides = local.strides();
    auto next_stride = std::lower_bound(
        strides.begin(), strides.end(), start_idx, [](const nixlDescStride &s, size_t idx) {
            return s.descIdx < idx;
        });
    localStrided_ = next_stride != strides.end() && next_stride->descIdx < end_idx;

    static_assert(sizeof(void *) == sizeof(uint64_t) && sizeof(size_t) == sizeof(uint64_t) &&
                      sizeof(ucp_mem_h) == sizeof(uint64_t) &&
                      sizeof(ucp_rkey_h) == sizeof(uint64_t),
                  "sglXfer assumes all field types are 8 bytes wide");
    constexpr size_t field_bytes = sizeof(uint64_t);
    const size_t array_bytes = size_ * field_bytes;
    const size_t num_fields = num_base_fields + (localStrided_ ? num_strided_fields : 0);

    storage_ = std::make_unique_for_overwrite<std::byte[]>(num_fields * array_bytes);
    std::byte *const base = storage_.get();
    size_t next_field = 0;
    const auto nextArray = [&]() { return base + next_field++ * array_bytes; };
    localAddrs_ = reinterpret_cast<void **>(nextArray());
    remoteAddrs_ = reinterpret_cast<uint64_t *>(nextArray());
    lengths_ = reinterpret_cast<size_t *>(nextArray());
    memhs_ = reinterpret_cast<ucp_mem_h *>(nextArray());
    rkeys_ = reinterpret_cast<ucp_rkey_h *>(nextArray());
    remoteLengths_ = lengths_;
    if (localStrided_) {
        counts_ = reinterpret_cast<size_t *>(nextArray());
        strides_ = reinterpret_cast<size_t *>(nextArray());
        remoteLengths_ = reinterpret_cast<size_t *>(nextArray());
    }

    for (size_t i = start_idx; i < end_idx; ++i) {
        const size_t out = i - start_idx;
        const auto lmd = static_cast<nixlUcxPrivateMetadata *>(local[i].metadataP);
        const auto rmd = static_cast<nixlUcxPublicMetadata *>(remote[i].metadataP);
        NIXL_ASSERT(rmd->conn == conn_);

        localAddrs_[out] = reinterpret_cast<void *>(local[i].addr);
        remoteAddrs_[out] = static_cast<uint64_t>(remote[i].addr);
        lengths_[out] = local[i].len;
        memhs_[out] = lmd->getMem().getMemh();
        rkeys_[out] = rmd->getRkey(worker_id).get();

        /* TODO: Support a strided remote side */
        if (!localStrided_) {
            NIXL_ASSERT(local[i].len == remote[i].len);
        } else if (next_stride != strides.end() && next_stride->descIdx == i) {
            size_t extent;
            NIXL_ASSERT(!__builtin_mul_overflow(local[i].len, next_stride->count, &extent) &&
                        extent == remote[i].len);
            counts_[out] = next_stride->count;
            strides_[out] = next_stride->stride;
            remoteLengths_[out] = remote[i].len;
            ++next_stride;
        } else {
            NIXL_ASSERT(local[i].len == remote[i].len);
            counts_[out] = 1;
            strides_[out] = 0;
            remoteLengths_[out] = remote[i].len;
        }
    }
}

nixl_status_t
sglXfer::post(nixl_xfer_op_t operation, nixlUcxEp &ep, nixlUcxReq &req) const {
    NIXL_ASSERT(operation == NIXL_WRITE || !localStrided_);
    return operation == NIXL_WRITE ? ep.writeSgl(localView(), remoteView(), size_, req) :
                                     ep.readSgl(localView(), remoteView(), size_, req);
}

} // namespace nixl::ucx

#endif // HAVE_UCX_SGL_API
