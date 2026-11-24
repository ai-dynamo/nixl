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
#include <string>
#include <set>
#include <cassert>

#include "absl/container/inlined_vector.h"
#include "nixl_descriptors.h"
#include "nixl.h"
#include "backend/backend_engine.h"

using section_key_t = std::pair<nixl_mem_t, nixlBackendEngine*>;
using backend_set_t = std::set<nixlBackendEngine*>;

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
public:
    nixl_blob_t metaBlob;

    using nixlMetaDesc::nixlMetaDesc;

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

        nixl_status_t populate (const nixl_xfer_dlist_t &query,
                                nixlBackendEngine* backend,
                                nixl_meta_dlist_t &resp) const;

        nixl_status_t
        populate(const nixl_xfer_dlist_t &query,
                 nixlBackendEngine *backend,
                 nixl_meta_stride_dlist_t &resp) const;

        nixl_status_t
        populate(const nixl_stride_dlist_t &query,
                 nixlBackendEngine *backend,
                 nixl_meta_stride_dlist_t &resp) const;

        [[nodiscard]] nixl_status_t
        addElement(const nixlRemoteDesc &query,
                   nixlBackendEngine *backend,
                   nixl_remote_meta_dlist_t &resp) const;
};

// The results of a backend's registerMem() for the elements of a descriptor list, obtained
// ahead of the section that will hold them. take() gives them out in order, so that
// nixlLocalSection::addDescList() can go through the list as if it registered each element
// itself. Whatever was registered and not given out is deregistered on destruction.
class nixlStagedReg {
public:
    explicit nixlStagedReg(nixlBackendEngine &backend) noexcept : backend_(backend) {}

    ~nixlStagedReg();

    nixlStagedReg(const nixlStagedReg &) = delete;
    nixlStagedReg &
    operator=(const nixlStagedReg &) = delete;

    // Registers mem_elms with the backend one at a time and stops at the first failure.
    // To be called once.
    [[nodiscard]] nixl_status_t
    registerAll(const nixl_reg_dlist_t &mem_elms);

    // What registerMem() returned for the next element. It belongs to the caller from here on.
    [[nodiscard]] nixlBackendMD *
    take() noexcept;

private:
    nixlBackendEngine &backend_;
    std::vector<nixlBackendMD *> metadata_;
    size_t next_ = 0;
};

class nixlLocalSection : public nixlMemSection {
    public:
        // Registers mem_elms with the backend and adds them to the section. With a non-null
        // `staged`, on which registerAll(mem_elms) succeeded, the result of each registration
        // is taken from it instead.
        nixl_status_t
        addDescList(const nixl_reg_dlist_t &mem_elms,
                    nixlBackendEngine *backend,
                    nixlSecDescList &remote_self,
                    nixlStagedReg *staged = nullptr);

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
    // A tail append needs only the original size. Interior insertions also record
    // their position so rollback can remove them in reverse insertion order.
    struct Change {
        section_map_t::iterator section;
        size_t oldSize;
        bool created;
        std::vector<size_t> middle;
    };

    using changes_t = absl::InlinedVector<Change, 1>;

    nixl_status_t
    addDescList(const nixl_reg_dlist_t &descs, nixlBackendEngine *backend, changes_t &changes);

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
