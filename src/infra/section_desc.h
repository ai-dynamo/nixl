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
#ifndef NIXL_SRC_INFRA_SECTION_DESC_H
#define NIXL_SRC_INFRA_SECTION_DESC_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend_aux.h"
#include "nixl_descriptors.h"

/**
 * @brief Section descriptor for nixl
 *
 * This class is used to store a section descriptor for nixl.
 * It is derived from nixlMetaDesc and contains the meta blob for the section.
 */
class nixlSectionDesc : public nixlMetaDesc {
public:
    nixl_blob_t metaBlob;

    using nixlMetaDesc::nixlMetaDesc;

    nixl_blob_t
    serialize() const {
        // Serialize only the meta blob. metadataP is private so we don't include it.
        // The other side will deserialize it as nixlBlobDesc.
        return nixlBasicDesc::serialize() + metaBlob;
    }

    inline friend bool
    operator==(const nixlSectionDesc &lhs, const nixlSectionDesc &rhs) {
        return static_cast<const nixlMetaDesc &>(lhs) == static_cast<const nixlMetaDesc &>(rhs);
    }

    inline void
    print(const std::string &suffix) const {
        nixlMetaDesc::print(", meta blob: " + metaBlob + suffix);
    }
};

class nixlSecDescList : public nixlDescList<nixlSectionDesc> {
public:
    enum class order : bool { UNSORTED, SORTED };

    explicit nixlSecDescList(const nixl_mem_t &type) : nixlDescList<nixlSectionDesc>(type, 0) {}

    using nixlDescList<nixlSectionDesc>::operator[]; // bring in const overload

    void
    addDesc(const nixlSectionDesc &desc) override;

    void
    addDesc(nixlSectionDesc &&desc);

    void
    addDescs(std::vector<nixlSectionDesc> batch, order ord = order::UNSORTED);

    void
    addDescs(nixlSecDescList &&other);

    void
    remDescs(std::vector<size_t> indices, order ord = order::UNSORTED);

    template<class... Args>
    nixlSectionDesc &
    emplace(Args &&...args) = delete;

    // Shadow the parent's non-const operator[] to return a const ref,
    // this prevents mutation of descriptor fields after insertion
    const nixlSectionDesc &
    operator[](size_t index) {
        return descs[index];
    }

    int
    getIndex(const nixlBasicDesc &query) const override;

    int
    getCoveringIndex(const nixlBasicDesc &query) const;

    bool
    overlapsAny(const nixlBasicDesc &query) const noexcept;

    enum class slot : uint8_t { FREE, EXACT, OVERLAP };

    [[nodiscard]] std::pair<size_t, slot>
    findSlot(const nixlBasicDesc &query) const noexcept;

    // Insert at the free position returned by findSlot for this descriptor.
    void
    addDescAt(size_t index, nixlSectionDesc &&desc);

    size_t
    size() const noexcept {
        return descs.size();
    }

    void
    eraseDescAt(size_t index) {
        descs.erase(descs.begin() + index);
    }

    void
    resize(const size_t &count) override;

    // Disable parent's convenience constructors that allow pre-sizing
    nixlSecDescList(const nixlSecDescList &) = default;
    nixlSecDescList &
    operator=(const nixlSecDescList &) = default;
    nixlSecDescList(nixlSecDescList &&) = default;
    nixlSecDescList &
    operator=(nixlSecDescList &&) = default;

private:
    void
    addSortedDescs(std::vector<nixlSectionDesc> batch);

    bool
    usesUnboundedLen() const noexcept {
        return type == BLK_SEG || type == OBJ_SEG || type == FILE_SEG;
    }

    void
    normalizeSecDesc(nixlSectionDesc &desc) const noexcept {
        if (usesUnboundedLen() && desc.len == 0) {
            desc.len = SIZE_MAX;
        }
    }

    void
    normalizeSecDescBatch(std::vector<nixlSectionDesc> &batch) const noexcept {
        if (!usesUnboundedLen()) {
            return;
        }
        for (auto &d : batch) {
            if (d.len == 0) {
                d.len = SIZE_MAX;
            }
        }
    }

    nixlBasicDesc
    normalizeQuery(const nixlBasicDesc &query) const noexcept {
        if (!usesUnboundedLen() || query.len != 0) {
            return query;
        }
        return nixlBasicDesc(query.addr, SIZE_MAX, query.devId);
    }
};

using nixl_sec_dlist_t = nixlSecDescList;

// Finds the registration that covers a descriptor. The registration found last is tried
// first, then the one after it, then a logN search.
class nixlSecLookup {
public:
    explicit nixlSecLookup(const nixlSecDescList &base) noexcept : base_(base) {}

    // Returns nullptr when no registration covers the descriptor
    [[nodiscard]] const nixlSectionDesc *
    find(const nixlBasicDesc &desc) {
        if (covering_ != nullptr && coversWithEnd(desc)) [[likely]] {
            return covering_;
        }

        const int next = index_ + 1;
        if (covering_ != nullptr && next < base_.descCount() && base_[next].covers(desc)) {
            index_ = next;
        } else {
            index_ = base_.getCoveringIndex(desc);
        }
        if (index_ < 0) [[unlikely]] {
            return nullptr;
        }
        covering_ = &base_[index_];
        coveringEnd_ = covering_->rangeEnd();
        return covering_;
    }

private:
    [[nodiscard]] bool
    coversWithEnd(const nixlBasicDesc &query) const noexcept {
        const uintptr_t query_end = query.addr + query.len;
        return covering_->devId == query.devId && covering_->addr <= query.addr &&
            query_end >= query.addr && query_end <= coveringEnd_;
    }

    const nixlSecDescList &base_;
    const nixlSectionDesc *covering_ = nullptr;
    uintptr_t coveringEnd_ = 0;
    int index_ = -1;
};

#endif
