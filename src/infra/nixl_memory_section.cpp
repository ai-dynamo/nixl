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
#include <atomic>
#include "absl/cleanup/cleanup.h"
#include <map>
#include <algorithm>
#include <limits>
#include <iostream>
#include "nixl.h"
#include "nixl_descriptors.h"
#include "mem_section.h"
#include "backend/backend_engine.h"
#include "nixl_types.h"
#include "serdes/serdes.h"

/*** Class nixlMemSection implementation ***/

namespace {
uintptr_t
rangeEnd(const nixlBasicDesc &desc) noexcept {
    const uintptr_t max_addr = std::numeric_limits<uintptr_t>::max();
    return desc.len == SIZE_MAX ? max_addr : desc.addr + desc.len;
}

bool
coversWithEnd(const nixlBasicDesc &covering,
              const uintptr_t covering_end,
              const nixlBasicDesc &query) noexcept {
    const uintptr_t query_end = query.addr + query.len;
    return covering.devId == query.devId && covering.addr <= query.addr &&
        query_end >= query.addr && query_end <= covering_end;
}

bool
coversFollowingWithEnd(const nixlBasicDesc &covering,
                       const uintptr_t covering_end,
                       const nixlBasicDesc &query) noexcept {
    const uintptr_t query_end = query.addr + query.len;
    return covering.devId == query.devId && query_end >= query.addr && query_end <= covering_end;
}
} // namespace

nixlSecDescList &
nixlMemSection::emplace(const nixl_mem_t nixl_mem, nixlBackendEngine *backend) {
    const section_key_t sec_key(nixl_mem, backend);
    const auto [it, inserted] = sectionMap.try_emplace(sec_key, sec_key.first);
    if (inserted) {
        memToBackend[sec_key.first].emplace(sec_key.second);
    }
    return it->second;
}

backend_set_t *
nixlMemSection::queryBackends(const nixl_mem_t mem) noexcept {
    if ((mem < DRAM_SEG) || (mem > FILE_SEG)) {
        return nullptr;
    }
    return &memToBackend[mem];
}

const backend_set_t *
nixlMemSection::queryBackends(const nixl_mem_t mem) const noexcept {
    if ((mem < DRAM_SEG) || (mem > FILE_SEG)) {
        return nullptr;
    }
    return &memToBackend[mem];
}

nixl_status_t
nixlMemSection::populate(const nixl_xfer_dlist_t &query,
                         nixlBackendEngine *backend,
                         nixl_meta_dlist_t &resp,
                         nixlDescRefVec *refs) const {
    if (refs != nullptr) {
        refs->clear();
    }

    if ((query.getType() != resp.getType()) || (query.isEmpty())) {
        return NIXL_ERR_INVALID_PARAM;
    }

    const section_key_t sec_key(query.getType(), backend);
    const auto it = sectionMap.find(sec_key);
    if (it == sectionMap.end()) {
        return NIXL_ERR_NOT_FOUND;
    }

    const nixlSecDescList &base = it->second;

    resp.clear();
    resp.reserve(query.descCount());

    // Use logN search for the first element, instead of linear search
    int s_index = base.getCoveringIndex(query[0]);
    if (s_index < 0) {
        return NIXL_ERR_UNKNOWN;
    }
    const nixlSectionDesc *covering = &base[s_index];
    if (refs != nullptr && covering->ref()) {
        refs->push_back(covering->ref());
    }
    resp.emplace(query[0].addr, query[0].len, query[0].devId, covering->metadataP);
    uintptr_t covering_end = rangeEnd(*covering);

    for (int i = 1; i < query.descCount(); ++i) {
        const int prev_s_index = s_index;
        if (query[i] < query[i - 1]) [[unlikely]] {
            // Disorder in the list, resolve this element using logN search
            s_index = base.getCoveringIndex(query[i]);
            if (s_index < 0) [[unlikely]] {
                resp.clear();
                if (refs != nullptr) {
                    refs->clear();
                }
                return NIXL_ERR_UNKNOWN;
            }
            covering = &base[s_index];
            covering_end = rangeEnd(*covering);
        } else if (!coversFollowingWithEnd(*covering, covering_end, query[i])) {
            const int next = s_index + 1;
            if (next < base.descCount() && base[next].covers(query[i])) {
                s_index = next;
            } else {
                s_index = base.getCoveringIndex(query[i]);
                if (s_index < 0) [[unlikely]] {
                    resp.clear();
                    if (refs != nullptr) {
                        refs->clear();
                    }
                    return NIXL_ERR_UNKNOWN;
                }
            }
            covering = &base[s_index];
            covering_end = rangeEnd(*covering);
        }

        if (refs != nullptr && s_index != prev_s_index && covering->ref()) {
            refs->push_back(covering->ref());
        }
        resp.emplace(query[i].addr, query[i].len, query[i].devId, covering->metadataP);
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlMemSection::populate(const nixl_xfer_dlist_t &query,
                         nixlBackendEngine *backend,
                         nixl_meta_stride_dlist_t &resp,
                         std::vector<nixlDescRefPtr> *stride_refs) const {
    if (stride_refs != nullptr) {
        stride_refs->clear();
    }

    if ((query.getType() != resp.getType()) || (query.isEmpty())) {
        return NIXL_ERR_INVALID_PARAM;
    }

    const section_key_t sec_key(query.getType(), backend);
    const auto it = sectionMap.find(sec_key);
    if (it == sectionMap.end()) {
        return NIXL_ERR_NOT_FOUND;
    }

    const nixlSecDescList &base = it->second;
    const int n = query.descCount();

    resp.clear();

    int s_index = base.getCoveringIndex(query[0]);
    if (s_index < 0) {
        return NIXL_ERR_UNKNOWN;
    }

    int current_s_index = s_index;
    nixlMetaStrideDesc current(
        query[0].addr, query[0].len, query[0].devId, base[s_index].metadataP, query[0].len, 1);
    uintptr_t covering_end = rangeEnd(base[s_index]);
    uintptr_t prev_addr = query[0].addr;

    for (int i = 1; i < n; ++i) {
        const nixlBasicDesc &it = query[i];

        if (!coversWithEnd(base[s_index], covering_end, it)) [[unlikely]] {
            const int next = s_index + 1;
            if (next < base.descCount() && base[next].covers(it)) {
                s_index = next;
            } else {
                s_index = base.getCoveringIndex(it);
            }
            if (s_index < 0) {
                resp.clear();
                if (stride_refs != nullptr) {
                    stride_refs->clear();
                }
                return NIXL_ERR_UNKNOWN;
            }
            covering_end = rangeEnd(base[s_index]);
        }

        nixlBackendMD *const meta = base[s_index].metadataP;

        bool extends;
        if ((it.len != current.len) || (it.devId != current.devId) || (meta != current.metadataP) ||
            (base[s_index].ref().get() != base[current_s_index].ref().get())) {
            extends = false;
        } else if (current.count == 1) {
            extends = (it.addr > prev_addr);
            if (extends) {
                current.stride = it.addr - prev_addr;
            }
        } else {
            extends = ((it.addr - prev_addr) == current.stride);
        }

        if (extends) {
            ++current.count;
            prev_addr = it.addr;
        } else {
            resp.addDesc(current);
            if (stride_refs != nullptr) {
                stride_refs->push_back(base[current_s_index].ref());
            }
            current_s_index = s_index;
            current = nixlMetaStrideDesc(it.addr, it.len, it.devId, meta, it.len, 1);
            current.start_idx = static_cast<size_t>(i);
            prev_addr = it.addr;
        }
    }

    resp.addDesc(current);
    if (stride_refs != nullptr) {
        stride_refs->push_back(base[current_s_index].ref());
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlMemSection::populate(const nixl_stride_dlist_t &query,
                         nixlBackendEngine *backend,
                         nixl_meta_stride_dlist_t &resp,
                         std::vector<nixlDescRefPtr> *stride_refs) const {
    if (stride_refs != nullptr) {
        stride_refs->clear();
    }

    if ((query.getType() != resp.getType()) || (query.isEmpty())) {
        return NIXL_ERR_INVALID_PARAM;
    }

    const section_key_t sec_key(query.getType(), backend);
    const auto it = sectionMap.find(sec_key);
    if (it == sectionMap.end()) {
        return NIXL_ERR_NOT_FOUND;
    }

    const nixlSecDescList &base = it->second;
    const int n = query.descCount();

    resp.clear();
    resp.reserve(n);
    if (stride_refs != nullptr) {
        stride_refs->reserve(n);
    }

    size_t start_idx = 0;
    for (int i = 0; i < n; ++i) {
        const nixlStrideDesc &run = query[i];
        if (run.count == 0 || run.len == 0 || run.stride < run.len ||
            run.len > UINTPTR_MAX - run.addr ||
            run.count - 1 > (UINTPTR_MAX - run.addr - run.len) / run.stride ||
            run.count > SIZE_MAX - start_idx) [[unlikely]] {
            resp.clear();
            if (stride_refs != nullptr) {
                stride_refs->clear();
            }
            return NIXL_ERR_INVALID_PARAM;
        }

        // Full byte extent of the run: from the first block start to the last block end.
        // Covering this single span guarantees every block in the run is registered.
        const size_t span_len = (run.count - 1) * run.stride + run.len;
        const int s_index = base.getCoveringIndex(nixlBasicDesc(run.addr, span_len, run.devId));
        if (s_index < 0) [[unlikely]] {
            resp.clear();
            if (stride_refs != nullptr) {
                stride_refs->clear();
            }
            return NIXL_ERR_UNKNOWN;
        }

        nixlMetaStrideDesc &md = resp.emplace(
            run.addr, run.len, run.devId, base[s_index].metadataP, run.stride, run.count);
        md.start_idx = start_idx;
        if (stride_refs != nullptr) {
            stride_refs->push_back(base[s_index].ref());
        }
        start_idx += run.count;
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlMemSection::addElement(const nixlRemoteDesc &query,
                           nixlBackendEngine *backend,
                           nixl_remote_meta_dlist_t &resp,
                           nixlDescRefVec *refs) const {
    const section_key_t sec_key{resp.getType(), backend};
    const auto it = sectionMap.find(sec_key);
    if (it == sectionMap.end()) {
        return NIXL_ERR_NOT_FOUND;
    }

    const nixlSecDescList &base = it->second;

    const int s_index = base.getCoveringIndex(query);
    if (s_index < 0) {
        return NIXL_ERR_UNKNOWN;
    }

    if (refs != nullptr && base[s_index].ref()) {
        if (refs->empty() || refs->back().get() != base[s_index].ref().get()) {
            refs->push_back(base[s_index].ref());
        }
    }
    resp.addDesc({query.addr, query.len, query.devId, base[s_index].metadataP, query.remoteAgent});
    return NIXL_SUCCESS;
}

/*** Class nixlLocalSection implementation ***/

// Calls into backend engine to register the memories in the desc list
nixl_status_t
nixlLocalSection::addDescList(const nixl_reg_dlist_t &mem_elms,
                              nixlBackendEngine *backend,
                              nixlSecDescList &remote_self) {

    if (!backend) {
        return NIXL_ERR_INVALID_PARAM;
    }
    // Find the MetaDesc list, or add it to the map
    const nixl_mem_t nixl_mem = mem_elms.getType();

    nixlSecDescList &target = emplace(nixl_mem, backend);

    nixlSectionDesc local_sec, self_sec;
    nixlBasicDesc *lp = &local_sec;
    nixlBasicDesc *rp = &self_sec;
    nixl_status_t ret = NIXL_SUCCESS;

    // Accumulate entries into batches, then merge on success
    std::vector<nixlSectionDesc> local_batch;
    std::vector<nixlSectionDesc> self_batch;
    local_batch.reserve(mem_elms.descCount());
    if (backend->supportsLocal()) {
        self_batch.reserve(mem_elms.descCount());
    }

    for (const auto &mem : mem_elms) {
        // TODO: For now trusting the user, but there can be a more checks mode
        //       where we find overlaps and split the memories or warn the user
        ret = backend->registerMem(mem, nixl_mem, local_sec.metadataP);
        if (ret != NIXL_SUCCESS)
            break;

        if (backend->supportsLocal()) {
            ret = backend->loadLocalMD(local_sec.metadataP, self_sec.metadataP);
            if (ret != NIXL_SUCCESS) {
                backend->deregisterMem(local_sec.metadataP);
                break;
            }
        }
        if (backend->supportsRemote()) {
            ret = backend->getPublicData(local_sec.metadataP, local_sec.metaBlob);
            if (ret != NIXL_SUCCESS) {
                // A backend might use the same object for both initiator/target
                // side of a transfer, so no need for unloadMD in that case.
                if (backend->supportsLocal() && self_sec.metadataP != local_sec.metadataP)
                    backend->unloadMD(self_sec.metadataP);
                backend->deregisterMem(local_sec.metadataP);
                break;
            }
        }

        *lp = mem; // Copy the basic desc part

        local_batch.push_back(local_sec);

        if (backend->supportsLocal()) {
            *rp = *lp;
            self_batch.push_back(self_sec);
        }
    }

    if (ret == NIXL_SUCCESS) {
        target.addDescs(std::move(local_batch));
        if (backend->supportsLocal()) {
            remote_self.addDescs(std::move(self_batch));
        }
    } else {
        for (size_t j = 0; j < local_batch.size(); ++j) {
            if (backend->supportsLocal()) {
                if (self_batch[j].metadataP != local_batch[j].metadataP)
                    backend->unloadMD(self_batch[j].metadataP);
            }
            backend->deregisterMem(local_batch[j].metadataP);
        }
    }
    return ret;
}

nixl_status_t nixlLocalSection::remDescList (const nixl_reg_dlist_t &mem_elms,
                                             nixlBackendEngine *backend) {
    if (!backend) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const nixl_mem_t nixl_mem = mem_elms.getType();
    const section_key_t sec_key(nixl_mem, backend);
    const auto it = sectionMap.find(sec_key);
    if (it == sectionMap.end()) {
        return NIXL_ERR_NOT_FOUND;
    }

    nixlSecDescList &target = it->second;

    // First check if the mem_elms are present in the list,
    // don't deregister anything in case any is missing.
    std::vector<size_t> indices;
    indices.reserve(mem_elms.descCount());
    for (auto &elm : mem_elms) {
        int index = target.getIndex(elm);
        if (index < 0)
            return NIXL_ERR_NOT_FOUND;
        indices.push_back(static_cast<size_t>(index));
    }

    for (size_t idx : indices) {
        backend->deregisterMem(target[idx].metadataP);
    }

    target.remDescs(std::move(indices));

    if (target.isEmpty()) {
        sectionMap.erase(sec_key); // Invalidates target.
        // Note that sectionMap contains one entry per memory type and backend pair,
        // wherefore each backend can only have been inserted once into a memory type
        // specific memToBackend and we can now erase it when the sectionMap entry
        // for that memory type and backend is erased above.
        memToBackend[nixl_mem].erase(backend);
    }

    return NIXL_SUCCESS;
}

namespace {
nixl_status_t
serializeSections(nixlSerDes *serializer, const section_map_t &sectionMap) {
    size_t seg_count = std::count_if(sectionMap.begin(), sectionMap.end(), [](const auto &pair) {
        const section_key_t &sec_key = pair.first;
        return sec_key.second->supportsRemote();
    });

    auto ret = serializer->addBuf("nixlSecElms", &seg_count, sizeof(seg_count));
    if (ret) {
        return ret;
    }

    for (const auto &[sec_key, dlist] : sectionMap) {
        nixlBackendEngine *eng = sec_key.second;
        if (!eng->supportsRemote()) {
            continue;
        }

        ret = serializer->addStr("bknd", eng->getType());
        if (ret) {
            return ret;
        }

        ret = dlist.serialize(serializer);
        if (ret) {
            return ret;
        }
    }

    return NIXL_SUCCESS;
}
};

nixl_status_t nixlLocalSection::serialize(nixlSerDes* serializer) const {
    return serializeSections(serializer, sectionMap);
}

nixl_status_t nixlLocalSection::serializePartial(nixlSerDes* serializer,
                                                 const backend_set_t &backends,
                                                 const nixl_reg_dlist_t &mem_elms) const {
    const nixl_mem_t nixl_mem = mem_elms.getType();
    nixl_status_t ret = NIXL_SUCCESS;
    section_map_t mem_elms_to_serialize;

    // If there are no descriptors to serialize, just serialize empty list of sections
    if (mem_elms.isEmpty()) {
        return serializeSections(serializer, mem_elms_to_serialize);
    }

    // TODO: consider concatenating 2 serializers instead of using mem_elms_to_serialize
    for (const auto &backend : backends) {
        const section_key_t sec_key(nixl_mem, backend);
        const auto it = sectionMap.find(sec_key);
        if (it == sectionMap.end()) {
            continue;
        }

        const nixlSecDescList &base = it->second;
        std::vector<nixlSectionDesc> descs;
        descs.reserve(mem_elms.descCount());
        for (const auto &desc : mem_elms) {
            const int index = base.getIndex(desc);
            if (index < 0) {
                ret = NIXL_ERR_NOT_FOUND;
                break;
            }
            descs.push_back(base[index]);
        }
        if (ret != NIXL_SUCCESS) {
            break;
        }
        nixlSecDescList resp(nixl_mem);
        resp.addDescs(std::move(descs));
        mem_elms_to_serialize.try_emplace(sec_key, std::move(resp));
    }

    if (ret == NIXL_SUCCESS) {
        ret = serializeSections(serializer, mem_elms_to_serialize);
    }

    return ret;
}

nixlLocalSection::~nixlLocalSection() {
    for (auto &[sec_key, dlist] : sectionMap) {
        nixlBackendEngine* eng = sec_key.second;
        for (auto &elm : dlist) {
            eng->deregisterMem(elm.metadataP);
        }
    }
}

/*** Class nixlRemoteSection implementation ***/

nixlRemoteSection::nixlRemoteSection(std::string agent_name) noexcept
    : agentName(std::move(agent_name)) {}

void
nixlRemoteSection::undo(const changes_t &changes) noexcept {
    for (auto c = changes.rbegin(); c != changes.rend(); ++c) {
        const auto [mem, backend] = c->section->first;
        auto &list = c->section->second;
        if (c->pureTail) {
            for (size_t i = list.size(); i > c->pureTailStart; --i) {
                backend->unloadMD(list[i - 1].metadataP);
            }
            list.resize(c->pureTailStart);
        } else {
            for (auto k = c->insertedKeys.rbegin(); k != c->insertedKeys.rend(); ++k) {
                const int idx = list.getIndex(*k);
                if (idx >= 0) {
                    backend->unloadMD(list[idx].metadataP);
                    list.eraseDescAt(static_cast<size_t>(idx));
                }
            }
            for (const auto &ev : c->evicted) {
                nixlSectionDesc restored(ev.addr, ev.len, ev.devId, nullptr);
                restored.metaBlob = ev.metaInfo;
                restored.initRemoteRef();
                if (backend->loadRemoteMD(ev, mem, agentName, restored.metadataP) == NIXL_SUCCESS) {
                    const auto [ins, ins_end] = list.findOverlappingRange(ev);
                    (void)ins_end;
                    list.addDescAt(ins, std::move(restored));
                }
            }
        }
        if (c->created || list.isEmpty()) {
            memToBackend[mem].erase(backend);
            sectionMap.erase(c->section);
        }
    }
}

nixl_status_t
nixlRemoteSection::applySortedDescs(nixl_mem_t mem,
                                    nixlBackendEngine *backend,
                                    const std::vector<const nixlBlobDesc *> &sorted_descs,
                                    changes_t &changes) {
    auto section = sectionMap.find({mem, backend});
    const bool created = section == sectionMap.end();
    if (created) {
        // Reserve the undo entry before making the new section visible.
        changes.reserve(changes.size() + 1);
        section = sectionMap.try_emplace(section, {mem, backend}, mem);
    }
    auto &list = section->second;
    auto &change = changes.emplace_back(Change{section, list.size(), created, true, {}, {}});
    if (created) {
        memToBackend[mem].insert(backend);
    }

    auto ensureGeneralMode = [&]() {
        if (change.pureTail) {
            change.insertedKeys.reserve((list.size() - change.pureTailStart) + 1);
            for (size_t k = change.pureTailStart; k < list.size(); ++k) {
                change.insertedKeys.push_back(static_cast<const nixlBasicDesc &>(list[k]));
            }
            change.pureTail = false;
        }
    };

    for (const nixlBlobDesc *desc_ptr : sorted_descs) {
        const nixlBlobDesc &desc = *desc_ptr;
        const nixlBasicDesc key = list.normalizeDescQuery(desc);
        const auto [first, last] = list.findOverlappingRange(desc);

        if (last - first == 1 && static_cast<const nixlBasicDesc &>(list[first]) == key &&
            list[first].metaBlob == desc.metaInfo) {
            continue;
        }

        if (first < last) {
            ensureGeneralMode();
            change.evicted.reserve(change.evicted.size() + (last - first));
            for (size_t idx = first; idx < last; ++idx) {
                change.evicted.emplace_back(static_cast<const nixlBasicDesc &>(list[idx]),
                                            std::move(list[idx].metaBlob));
                // Must unload stale rkey synchronously BEFORE unpacking replacement at same VA.
                backend->unloadMD(list[idx].metadataP);
            }
            list.eraseRange(first, last);
        }

        nixlSectionDesc out(desc.addr, desc.len, desc.devId, nullptr);
        out.metaBlob = desc.metaInfo;
        out.initRemoteRef();
        const auto ret = backend->loadRemoteMD(desc, mem, agentName, out.metadataP);
        if (ret < 0) {
            return ret;
        }
        absl::Cleanup release = [&] { backend->unloadMD(out.metadataP); };

        if (change.pureTail && first != list.size()) {
            ensureGeneralMode();
        }
        if (!change.pureTail) {
            change.insertedKeys.push_back(key);
        }
        absl::Cleanup undoKey = [&] {
            if (!change.pureTail) {
                change.insertedKeys.pop_back();
            }
        };
        list.addDescAt(first, std::move(out));
        std::move(undoKey).Cancel();
        std::move(release).Cancel();
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlRemoteSection::loadRemoteData(nixlSerDes *deserializer, backend_map_t &backendToEngineMap) {
    size_t seg_count;
    nixl_status_t ret = deserializer->getBuf("nixlSecElms", &seg_count, sizeof(seg_count));
    if (ret != NIXL_SUCCESS) {
        return ret;
    }

    struct SegmentPlan {
        nixl_mem_t mem;
        nixlBackendEngine *backend;
        std::vector<const nixlBlobDesc *> descs;
    };

    // Phase 1: deserialize and validate all segments before mutating sectionMap or backends.
    std::vector<nixl_reg_dlist_t> raw_lists;
    raw_lists.reserve(seg_count);
    absl::InlinedVector<SegmentPlan, 2> plans;

    for (size_t i = 0; i < seg_count; ++i) {
        const nixl_backend_t name = deserializer->getStr("bknd");
        if (name.empty()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        nixl_reg_dlist_t &descs = raw_lists.emplace_back(deserializer);
        if (descs.isEmpty()) {
            return NIXL_ERR_NOT_FOUND;
        }
        const auto it = backendToEngineMap.find(name);
        if (it == backendToEngineMap.end()) {
            continue;
        }
        nixlBackendEngine *backend = it->second.get();
        if (!backend->supportsRemote()) {
            return NIXL_ERR_UNKNOWN;
        }

        const nixl_mem_t mem = descs.getType();
        SegmentPlan *plan = nullptr;
        for (auto &existing_plan : plans) {
            if (existing_plan.mem == mem && existing_plan.backend == backend) {
                plan = &existing_plan;
                break;
            }
        }
        if (plan == nullptr) {
            plan = &plans.emplace_back(SegmentPlan{mem, backend, {}});
        }
        plan->descs.reserve(plan->descs.size() + static_cast<size_t>(descs.descCount()));
        for (const auto &d : descs) {
            plan->descs.push_back(&d);
        }
    }

    for (auto &plan : plans) {
        auto keyLess = [mem = plan.mem](const nixlBlobDesc *a, const nixlBlobDesc *b) noexcept {
            return nixlSecDescList::normalizeForMem(mem, *a) <
                nixlSecDescList::normalizeForMem(mem, *b);
        };
        if (plan.descs.size() > 1 &&
            !std::is_sorted(plan.descs.begin(), plan.descs.end(), keyLess)) {
            std::sort(plan.descs.begin(), plan.descs.end(), keyLess);
        }

        // Deduplicate identical entries and reject intra-blob overlaps or conflicting duplicates.
        size_t write = 0;
        for (size_t read = 0; read < plan.descs.size(); ++read) {
            const nixlBlobDesc *cur = plan.descs[read];
            if (write > 0) {
                const nixlBlobDesc *prev = plan.descs[write - 1];
                const nixlBasicDesc prev_key = nixlSecDescList::normalizeForMem(plan.mem, *prev);
                const nixlBasicDesc cur_key = nixlSecDescList::normalizeForMem(plan.mem, *cur);
                if (prev_key == cur_key) {
                    if (prev->metaInfo != cur->metaInfo) {
                        NIXL_ERROR_FUNC << "conflicting duplicate remote descriptor for agent '"
                                        << agentName << "'";
                        return NIXL_ERR_NOT_ALLOWED;
                    }
                    continue;
                }
                if (prev_key.overlaps(cur_key)) {
                    NIXL_ERROR_FUNC << "remote descriptor overlaps existing descriptor for agent '"
                                    << agentName << "'";
                    return NIXL_ERR_NOT_ALLOWED;
                }
            }
            plan.descs[write++] = cur;
        }
        plan.descs.resize(write);

        // Reject replacement of any descriptor currently referenced by an active handle.
        const auto existing_it = sectionMap.find({plan.mem, plan.backend});
        if (existing_it != sectionMap.end()) {
            const nixlSecDescList &existing_list = existing_it->second;
            for (const nixlBlobDesc *cur : plan.descs) {
                const nixlBasicDesc cur_key = existing_list.normalizeDescQuery(*cur);
                const auto [first, last] = existing_list.findOverlappingRange(*cur);
                if (first == last) {
                    continue;
                }
                if (last - first == 1 &&
                    static_cast<const nixlBasicDesc &>(existing_list[first]) == cur_key &&
                    existing_list[first].metaBlob == cur->metaInfo) {
                    continue;
                }
                for (size_t idx = first; idx < last; ++idx) {
                    if (!existing_list[idx].isIdle()) {
                        NIXL_ERROR_FUNC
                            << "remote descriptor overlaps active descriptor for agent '"
                            << agentName << "'";
                        return NIXL_ERR_NOT_ALLOWED;
                    }
                }
            }
        }
    }

    // Phase 2: apply validated plans with transactional rollback on backend errors.
    changes_t changes;
    absl::Cleanup rollback = [&] { undo(changes); };
    for (const auto &plan : plans) {
        ret = applySortedDescs(plan.mem, plan.backend, plan.descs, changes);
        if (ret != NIXL_SUCCESS) {
            return ret;
        }
    }
    std::move(rollback).Cancel();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlRemoteSection::loadLocalData(nixlSecDescList mem_elms, nixlBackendEngine *backend) {
    if (mem_elms.isEmpty()) { // Shouldn't happen
        return NIXL_ERR_UNKNOWN;
    }

    const nixl_mem_t nixl_mem = mem_elms.getType();

    nixlSecDescList &target = emplace(nixl_mem, backend);

    target.addDescs(std::move(mem_elms));

    return NIXL_SUCCESS;
}

void
nixlRemoteSection::removeLocalData(const nixl_reg_dlist_t &mem_elms, nixlBackendEngine &backend) {
    const nixl_mem_t nixl_mem = mem_elms.getType();
    const section_key_t sec_key(nixl_mem, &backend);
    const auto it = sectionMap.find(sec_key);
    if (it == sectionMap.end()) {
        return;
    }

    nixlSecDescList &target = it->second;

    std::vector<size_t> indices;
    indices.reserve(mem_elms.descCount());
    for (auto &elm : mem_elms) {
        const int index = target.getIndex(elm);
        if (index >= 0) {
            indices.push_back(static_cast<size_t>(index));
        }
    }

    for (size_t idx : indices) {
        backend.unloadMD(target[idx].metadataP);
    }

    target.remDescs(std::move(indices));

    if (target.isEmpty()) {
        sectionMap.erase(it);
        memToBackend[nixl_mem].erase(&backend);
    }
}

nixlRemoteSection::~nixlRemoteSection() {
    for (auto &[sec_key, dlist] : sectionMap) {
        nixlBackendEngine* eng = sec_key.second;
        for (auto &elm : dlist) {
            eng->unloadMD(elm.metadataP);
        }
    }
}
