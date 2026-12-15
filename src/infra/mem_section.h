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
#ifndef NIXL_SRC_INFRA_MEM_SECTION_H
#define NIXL_SRC_INFRA_MEM_SECTION_H

#include <vector>
#include <unordered_map>
#include <map>
#include <array>
#include <atomic>
#include <string>
#include <set>
#include <utility>
#include <cassert>

#include "absl/container/inlined_vector.h"
#include "nixl_descriptors.h"
#include "nixl.h"
#include "backend/backend_engine.h"

using section_key_t = std::pair<nixl_mem_t, nixlBackendEngine*>;
using backend_set_t = std::set<nixlBackendEngine*>;

struct nixlRemoteDescRef {
    std::atomic<size_t> refs{1};

    void
    acquire() noexcept {
        refs.fetch_add(1, std::memory_order_relaxed);
    }

    void
    release() noexcept {
        if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete this;
        }
    }

    // Checked under exclusive data->lock: true iff only nixlSectionDesc owns a ref.
    [[nodiscard]] bool
    isIdle() const noexcept {
        return refs.load(std::memory_order_acquire) == 1;
    }
};

class nixlDescRefPtr {
public:
    nixlDescRefPtr() noexcept = default;

    [[nodiscard]] static nixlDescRefPtr
    make() {
        return nixlDescRefPtr(new nixlRemoteDescRef());
    }

    nixlDescRefPtr(const nixlDescRefPtr &other) noexcept : ptr_(other.ptr_) {
        if (ptr_ != nullptr) {
            ptr_->acquire();
        }
    }

    nixlDescRefPtr(nixlDescRefPtr &&other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}

    nixlDescRefPtr &
    operator=(const nixlDescRefPtr &other) noexcept {
        if (this != &other) {
            if (other.ptr_ != nullptr) {
                other.ptr_->acquire();
            }
            if (ptr_ != nullptr) {
                ptr_->release();
            }
            ptr_ = other.ptr_;
        }
        return *this;
    }

    nixlDescRefPtr &
    operator=(nixlDescRefPtr &&other) noexcept {
        if (this != &other) {
            if (ptr_ != nullptr) {
                ptr_->release();
            }
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    ~nixlDescRefPtr() {
        if (ptr_ != nullptr) {
            ptr_->release();
        }
    }

    [[nodiscard]] explicit
    operator bool() const noexcept {
        return ptr_ != nullptr;
    }

    [[nodiscard]] const nixlRemoteDescRef *
    get() const noexcept {
        return ptr_;
    }

    [[nodiscard]] bool
    isIdle() const noexcept {
        return ptr_ == nullptr || ptr_->isIdle();
    }

private:
    explicit nixlDescRefPtr(nixlRemoteDescRef *ptr) noexcept : ptr_(ptr) {}

    nixlRemoteDescRef *ptr_ = nullptr;
};

using nixlDescRefVec = absl::InlinedVector<nixlDescRefPtr, 4>;

struct nixlEngineDeleter {
    void
    operator()(nixlBackendEngine *) const noexcept;
};

using backend_ptr_t = std::unique_ptr<nixlBackendEngine, nixlEngineDeleter>;
using backend_map_t = std::unordered_map<nixl_backend_t, backend_ptr_t>;

/**
 * @brief Section descriptor for nixl
 *
 * This class is used to store a section descriptor for nixl.
 * It is derived from nixlMetaDesc and contains the meta blob for the section.
 */
class nixlSectionDesc : public nixlMetaDesc {
    nixlDescRefPtr ref_;

public:
    nixl_blob_t metaBlob;

    using nixlMetaDesc::nixlMetaDesc;

    void
    initRemoteRef() {
        ref_ = nixlDescRefPtr::make();
    }

    [[nodiscard]] const nixlDescRefPtr &
    ref() const noexcept {
        return ref_;
    }

    [[nodiscard]] bool
    isIdle() const noexcept {
        return ref_.isIdle();
    }

    nixl_blob_t serialize() const {
        // Serialize only the meta blob. metadataP is private so we don't include it.
        // The other side will deserialize it as nixlBlobDesc.
        return nixlBasicDesc::serialize() + metaBlob;
    }

    inline friend bool operator==(const nixlSectionDesc &lhs, const nixlSectionDesc &rhs) {
        return static_cast<const nixlMetaDesc &>(lhs) == static_cast<const nixlMetaDesc &>(rhs);
    }

    inline void print(const std::string &suffix) const {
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

    // Returns [first, last) of existing descriptors overlapping (or equal to) query;
    // when first == last, first is the sorted insertion index for query.
    [[nodiscard]] std::pair<size_t, size_t>
    findOverlappingRange(const nixlBasicDesc &query) const noexcept;

    [[nodiscard]] static nixlBasicDesc
    normalizeForMem(nixl_mem_t mem, const nixlBasicDesc &query) noexcept {
        if (!usesUnboundedLen(mem) || query.len != 0) {
            return query;
        }
        return nixlBasicDesc(query.addr, SIZE_MAX, query.devId);
    }

    [[nodiscard]] nixlBasicDesc
    normalizeDescQuery(const nixlBasicDesc &query) const noexcept {
        return normalizeQuery(query);
    }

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
    eraseRange(size_t first, size_t last) {
        if (first < last) {
            descs.erase(descs.begin() + first, descs.begin() + last);
        }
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

    static bool
    usesUnboundedLen(nixl_mem_t mem) noexcept {
        return mem == BLK_SEG || mem == OBJ_SEG || mem == FILE_SEG;
    }

    bool
    usesUnboundedLen() const noexcept {
        return usesUnboundedLen(type);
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
using section_map_t = std::map<section_key_t, nixlSecDescList>;

class nixlMemSection {
    protected:
        std::array<backend_set_t, FILE_SEG+1>         memToBackend;
        section_map_t                                 sectionMap;

        ~nixlMemSection() = default;

        [[nodiscard]] nixlSecDescList &
        emplace(nixl_mem_t nixl_mem, nixlBackendEngine *backend);

    public:
        nixlMemSection() = default;

        backend_set_t *
        queryBackends(nixl_mem_t mem) noexcept;
        const backend_set_t *
        queryBackends(nixl_mem_t mem) const noexcept;

        nixl_status_t
        populate(const nixl_xfer_dlist_t &query,
                 nixlBackendEngine *backend,
                 nixl_meta_dlist_t &resp,
                 nixlDescRefVec *refs = nullptr) const;

        nixl_status_t
        populate(const nixl_xfer_dlist_t &query,
                 nixlBackendEngine *backend,
                 nixl_meta_stride_dlist_t &resp,
                 std::vector<nixlDescRefPtr> *stride_refs = nullptr) const;

        nixl_status_t
        populate(const nixl_stride_dlist_t &query,
                 nixlBackendEngine *backend,
                 nixl_meta_stride_dlist_t &resp,
                 std::vector<nixlDescRefPtr> *stride_refs = nullptr) const;

        [[nodiscard]] nixl_status_t
        addElement(const nixlRemoteDesc &query,
                   nixlBackendEngine *backend,
                   nixl_remote_meta_dlist_t &resp,
                   nixlDescRefVec *refs = nullptr) const;
};


class nixlLocalSection : public nixlMemSection {
    public:
        nixl_status_t
        addDescList(const nixl_reg_dlist_t &mem_elms,
                    nixlBackendEngine *backend,
                    nixlSecDescList &remote_self);

        // Each nixlBasicDesc should be same as original registration region
        nixl_status_t remDescList (const nixl_reg_dlist_t &mem_elms,
                                   nixlBackendEngine* backend);

        nixl_status_t serialize(nixlSerDes* serializer) const;

        nixl_status_t serializePartial(nixlSerDes* serializer,
                                       const backend_set_t &backends,
                                       const nixl_reg_dlist_t &mem_elms) const;

        ~nixlLocalSection();
};


class nixlRemoteSection : public nixlMemSection {
    // Pure tail appends track only pureTailStart (zero heap allocations).
    // Interior insertions or evictions switch pureTail to false and record exact
    // inserted keys plus any evicted descriptors so rollback can restore the section.
    struct Change {
        section_map_t::iterator section;
        size_t pureTailStart;
        bool created;
        bool pureTail{true};
        std::vector<nixlBasicDesc> insertedKeys;
        std::vector<nixlBlobDesc> evicted;
    };

    using changes_t = absl::InlinedVector<Change, 1>;

    nixl_status_t
    applySortedDescs(nixl_mem_t mem,
                     nixlBackendEngine *backend,
                     const std::vector<const nixlBlobDesc *> &sorted_descs,
                     changes_t &changes);

    void
    undo(const changes_t &changes) noexcept;

    std::string agentName;
    bool valid_{true};

public:
    explicit nixlRemoteSection(std::string agent_name) noexcept;

    nixl_status_t
    loadRemoteData(nixlSerDes *deserializer, backend_map_t &backendToEngineMap);

    // When adding self as a remote agent for local operations
    nixl_status_t
    loadLocalData(nixlSecDescList mem_elms, nixlBackendEngine *backend);
    void
    removeLocalData(const nixl_reg_dlist_t &mem_elms, nixlBackendEngine &backend);

    void
    invalidate() noexcept {
        valid_ = false;
    }

    [[nodiscard]] bool
    isValid() const noexcept {
        return valid_;
    }

    ~nixlRemoteSection();
};

#endif
