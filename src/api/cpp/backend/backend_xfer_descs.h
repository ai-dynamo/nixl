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
#ifndef NIXL_SRC_API_CPP_BACKEND_BACKEND_XFER_DESCS_H
#define NIXL_SRC_API_CPP_BACKEND_BACKEND_XFER_DESCS_H

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <variant>

#include "common/nixl_log.h"
#include "backend_aux.h"
#include "mem_section.h"

// The pairs that the indices select from two prepared lists, merged inside dense runs
class nixlIndexDescs {
public:
    nixlIndexDescs(const nixl_meta_stride_dlist_t &local_descs,
                   const nixl_meta_stride_dlist_t &remote_descs,
                   std::span<const int> local_indices,
                   std::span<const int> remote_indices,
                   bool skip_desc_merge) noexcept
        : localRuns_(local_descs),
          remoteRuns_(remote_descs),
          localIndices_(local_indices),
          remoteIndices_(remote_indices),
          skipDescMerge_(skip_desc_merge) {}

    [[nodiscard]] size_t
    maxCount() const noexcept {
        return localIndices_.size();
    }

    // Returns NIXL_ERR_INVALID_PARAM for empty or unequal index lists.
    template<typename impl>
    [[nodiscard]] nixlXferPrepResult
    forEach(impl &desc_impl) const {
        if (localIndices_.empty() || localIndices_.size() != remoteIndices_.size()) {
            return {NIXL_ERR_INVALID_PARAM};
        }
        return mergeIndices(
            localRuns_, remoteRuns_, localIndices_, remoteIndices_, skipDescMerge_, desc_impl);
    }

private:
    class nixlContinuationBitmap;

    // Inlined or IPA-cloned into its caller, the merge loop gets slower code.
    template<typename impl>
    [[gnu::noinline, gnu::noclone]] static nixlXferPrepResult
    mergeIndices(const nixl_meta_stride_dlist_t &local_descs,
                 const nixl_meta_stride_dlist_t &remote_descs,
                 std::span<const int> local_indices,
                 std::span<const int> remote_indices,
                 bool skip_desc_merge,
                 impl desc_impl);

    const nixl_meta_stride_dlist_t &localRuns_;
    const nixl_meta_stride_dlist_t &remoteRuns_;
    const std::span<const int> localIndices_;
    const std::span<const int> remoteIndices_;
    const bool skipDescMerge_;
};

// One continuation bit per index pair: set when both indices grow by one from the pair before.
// Filled on the stack one chunk of pairs at a time.
class nixlIndexDescs::nixlContinuationBitmap {
public:
    nixlContinuationBitmap(const unsigned *local, const unsigned *remote, size_t count) noexcept
        : local_(local),
          remote_(remote),
          count_(count) {}

    // Length of the sequence starting at `pair`, including that pair, up to `limit`.
    size_t
    countSequence(size_t pair, size_t limit) noexcept {
        const size_t end = pair + limit;
        size_t next = pair + 1;
        while (next < end) {
            if (next >= chunkEnd_) [[unlikely]] {
                fillChunk(next);
            }
            const size_t bit = next - chunkFirst_;
            const size_t offset = bit % wordBits;
            const size_t ones = std::countr_one(words_[bit / wordBits] >> offset);
            next += ones;
            // Only a run that reaches the word boundary can continue in the next word.
            if (offset + ones < wordBits) [[likely]] {
                break;
            }
        }
        return std::min(next, end) - pair;
    }

private:
    static constexpr size_t chunkPairs = 8192;
    static constexpr size_t wordBits = 64;
    static constexpr size_t halfBits = wordBits / 2;

    static bool
    isContinuation(const unsigned *local, const unsigned *remote, size_t pair) noexcept {
        return (local[pair] - local[pair - 1] == 1) & (remote[pair] - remote[pair - 1] == 1);
    }

    // Continuation bits of half a word of pairs
    static unsigned
    continuationBits(const unsigned *local, const unsigned *remote, size_t first) noexcept {
        // The vectorizer cannot form 1u << lane on its own.
        static constexpr auto lane_bits = [] {
            std::array<unsigned, halfBits> bits{};
            for (unsigned lane = 0; lane < halfBits; ++lane) {
                bits[lane] = 1u << lane;
            }
            return bits;
        }();

        unsigned bits = 0;
        for (unsigned lane = 0; lane < halfBits; ++lane) {
            bits += (lane_bits[lane]) & (0u - isContinuation(local, remote, first + lane));
        }
        return bits;
    }

    void
    fillChunk(size_t first) noexcept {
        chunkFirst_ = first;
        chunkEnd_ = std::min(first + chunkPairs, count_);
        size_t i = 0;
        for (; first + wordBits <= chunkEnd_; ++i, first += wordBits) {
            const uint64_t high = continuationBits(local_, remote_, first + halfBits);
            words_[i] = continuationBits(local_, remote_, first) | high << halfBits;
        }
        if (first == chunkEnd_) {
            return;
        }
        uint64_t tail = 0;
        for (size_t bit = 0; first < chunkEnd_; ++first, ++bit) {
            tail |= uint64_t{isContinuation(local_, remote_, first)} << bit;
        }
        words_[i] = tail;
    }

    const unsigned *local_;
    const unsigned *remote_;
    size_t count_;
    uint64_t words_[chunkPairs / wordBits];
    size_t chunkFirst_ = 0;
    size_t chunkEnd_ = 0;
};

// The pairs of two descriptor lists, looked up in the registrations of the backend
class nixlListDescs {
public:
    nixlListDescs(const nixl_xfer_dlist_t &local_descs,
                  const nixl_xfer_dlist_t &remote_descs,
                  const nixlSecDescList &local_regs,
                  const nixlSecDescList &remote_regs) noexcept
        : localList_(local_descs),
          remoteList_(remote_descs),
          localRegs_(local_regs),
          remoteRegs_(remote_regs) {}

    [[nodiscard]] size_t
    maxCount() const noexcept {
        return localList_.descCount();
    }

    template<typename impl>
    [[nodiscard]] nixlXferPrepResult
    forEach(impl &desc_impl) const;

private:
    static void
    setMetaDesc(nixlMetaStrideDesc &desc,
                const nixlBasicDesc &basic,
                nixlBackendMD *metadata) noexcept {
        desc.addr = basic.addr;
        desc.len = basic.len;
        desc.devId = basic.devId;
        desc.metadataP = metadata;
        desc.stride = basic.len;
        desc.count = 1;
    }

    const nixl_xfer_dlist_t &localList_;
    const nixl_xfer_dlist_t &remoteList_;
    const nixlSecDescList &localRegs_;
    const nixlSecDescList &remoteRegs_;
};

// The descriptor pairs of a transfer request, produced one at a time instead of stored in lists
class nixlXferDescs {
public:
    explicit nixlXferDescs(nixlIndexDescs src) noexcept : source_(src) {}

    explicit nixlXferDescs(nixlListDescs src) noexcept : source_(src) {}

    // Upper bound of the number of pairs
    [[nodiscard]] size_t
    maxCount() const noexcept {
        return std::visit([](const auto &src) { return src.maxCount(); }, source_);
    }

    // The callback receives the output index, each run with its flat index, and the block count.
    template<typename impl>
    [[nodiscard]] nixlXferPrepResult
    forEach(impl &&desc_impl) const {
        return std::visit([&](const auto &src) { return src.forEach(desc_impl); }, source_);
    }

private:
    const std::variant<nixlIndexDescs, nixlListDescs> source_;
};

template<typename impl>
nixlXferPrepResult
nixlListDescs::forEach(impl &desc_impl) const {
    if (localList_.isEmpty() || localList_.descCount() != remoteList_.descCount()) {
        return {NIXL_ERR_INVALID_PARAM};
    }

    nixlSecLookup local_lookup(localRegs_);
    nixlSecLookup remote_lookup(remoteRegs_);

    // Each list entry is a single-block run.
    nixlMetaStrideDesc local_desc;
    nixlMetaStrideDesc remote_desc;
    const size_t count = maxCount();
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        const nixlSectionDesc *local_reg = local_lookup.find(localList_[i]);
        const nixlSectionDesc *remote_reg = remote_lookup.find(remoteList_[i]);
        if ((local_reg == nullptr) || (remote_reg == nullptr)) [[unlikely]] {
            return {NIXL_ERR_NOT_FOUND};
        }

        setMetaDesc(local_desc, localList_[i], local_reg->metadataP);
        setMetaDesc(remote_desc, remoteList_[i], remote_reg->metadataP);
        desc_impl(i, local_desc, 0, remote_desc, 0, 1);
        bytes += local_desc.len;
    }

    return {.status = NIXL_SUCCESS, .descCount = count, .totalBytes = bytes};
}

template<typename impl>
nixlXferPrepResult
nixlIndexDescs::mergeIndices(const nixl_meta_stride_dlist_t &local_descs,
                             const nixl_meta_stride_dlist_t &remote_descs,
                             std::span<const int> local_indices,
                             std::span<const int> remote_indices,
                             bool skip_desc_merge,
                             impl desc_impl) {
    const size_t desc_count = local_indices.size();
    // Compared as unsigned, so that the difference of two indices wraps instead of overflowing.
    auto local = reinterpret_cast<const unsigned *>(local_indices.data());
    auto remote = reinterpret_cast<const unsigned *>(remote_indices.data());
    const size_t local_size = local_descs.flatSize();
    const size_t remote_size = remote_descs.flatSize();
    if (local_size == 0 || remote_size == 0) [[unlikely]] {
        return {NIXL_ERR_INVALID_PARAM};
    }
    // Ceiling division so that find()'s first probe (flat_idx / run_size) can never exceed
    // the last run index, letting find() skip a bounds clamp on its hot path.
    const size_t local_run_size =
        (local_size + local_descs.descCount() - 1) / local_descs.descCount();
    const size_t remote_run_size =
        (remote_size + remote_descs.descCount() - 1) / remote_descs.descCount();

    // Cached stride runs, none before the first pair
    const nixlMetaStrideDesc *local_run = nullptr;
    const nixlMetaStrideDesc *remote_run = nullptr;
    bool dense = false;
    nixlContinuationBitmap bitmap(local, remote, desc_count);

    nixlXferPrepResult result{NIXL_SUCCESS};
    size_t seq_count = 1;
    for (size_t i = 0; i < desc_count; i += seq_count) {
        // A negative index becomes a huge one and fails the range check.
        const size_t local_idx = local_indices[i];
        const size_t remote_idx = remote_indices[i];

        // The checks run only when a pair leaves the cached runs; inside them an index is valid.
        if (local_run == nullptr || local_idx - local_run->start_idx >= local_run->count ||
            remote_idx - remote_run->start_idx >= remote_run->count) [[unlikely]] {
            if (local_idx >= local_size) {
                NIXL_ERROR_FUNC << "local index out of range at index " << i << " with value "
                                << local_indices[i];
                return {NIXL_ERR_INVALID_PARAM};
            }
            if (remote_idx >= remote_size) {
                NIXL_ERROR_FUNC << "remote index out of range at index " << i << " with value "
                                << remote_indices[i];
                return {NIXL_ERR_INVALID_PARAM};
            }
            local_run = &local_descs.find(local_idx, local_run_size, local_run);
            remote_run = &remote_descs.find(remote_idx, remote_run_size, remote_run);
            if (local_run->len != remote_run->len) {
                NIXL_ERROR_FUNC << "length mismatch at index " << i << " with local index "
                                << local_indices[i] << " and remote index " << remote_indices[i];
                return {NIXL_ERR_INVALID_PARAM};
            }
            // Merge only dense strides
            dense = !skip_desc_merge && local_run->stride == local_run->len &&
                local_run->stride == remote_run->stride;
        }

        seq_count = 1;
        if (dense) [[likely]] {
            const size_t cap =
                std::min(std::min(local_run->start_idx + local_run->count - local_idx,
                                  remote_run->start_idx + remote_run->count - remote_idx),
                         desc_count - i);
            seq_count = bitmap.countSequence(i, cap);
        }

        result.totalBytes += local_run->len * seq_count;
        desc_impl(result.descCount++, *local_run, local_idx, *remote_run, remote_idx, seq_count);
    }
    return result;
}

#endif
