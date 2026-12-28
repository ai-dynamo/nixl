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
#include "section_desc.h"

using section_key_t = std::pair<nixl_mem_t, nixlBackendEngine*>;
using backend_set_t = std::set<nixlBackendEngine*>;

struct nixlEngineDeleter {
    void
    operator()(nixlBackendEngine *) const noexcept;
};

using backend_ptr_t = std::unique_ptr<nixlBackendEngine, nixlEngineDeleter>;
using backend_map_t = std::unordered_map<nixl_backend_t, backend_ptr_t>;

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

        [[nodiscard]] const nixlSecDescList *
        queryDescList(nixl_mem_t mem, nixlBackendEngine *backend) const;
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
