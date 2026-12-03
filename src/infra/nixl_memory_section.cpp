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

nixl_status_t nixlMemSection::populate (const nixl_xfer_dlist_t &query,
                                        nixlBackendEngine* backend,
                                        nixl_meta_dlist_t &resp) const {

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
    resp.emplace(query[0].addr, query[0].len, query[0].devId, covering->metadataP);
    uintptr_t covering_end = rangeEnd(*covering);

    for (int i = 1; i < query.descCount(); ++i) {
        if (query[i] < query[i - 1]) [[unlikely]] {
            // Disorder in the list, resolve this element using logN search
            s_index = base.getCoveringIndex(query[i]);
            if (s_index < 0) [[unlikely]] {
                resp.clear();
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
                    return NIXL_ERR_UNKNOWN;
                }
            }
            covering = &base[s_index];
            covering_end = rangeEnd(*covering);
        }

        resp.emplace(query[i].addr, query[i].len, query[i].devId, covering->metadataP);
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlMemSection::populate(const nixl_xfer_dlist_t &query,
                         nixlBackendEngine *backend,
                         nixl_meta_stride_dlist_t &resp) const {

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
                return NIXL_ERR_UNKNOWN;
            }
            covering_end = rangeEnd(base[s_index]);
        }

        nixlBackendMD *const meta = base[s_index].metadataP;

        bool extends;
        if ((it.len != current.len) || (it.devId != current.devId) || (meta != current.metadataP)) {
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
            current = nixlMetaStrideDesc(it.addr, it.len, it.devId, meta, it.len, 1);
            current.start_idx = static_cast<size_t>(i);
            prev_addr = it.addr;
        }
    }

    resp.addDesc(current);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlMemSection::populate(const nixl_stride_dlist_t &query,
                         nixlBackendEngine *backend,
                         nixl_meta_stride_dlist_t &resp) const {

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

    size_t start_idx = 0;
    for (int i = 0; i < n; ++i) {
        const nixlStrideDesc &run = query[i];
        if (run.count == 0 || run.len == 0 || run.stride < run.len ||
            run.len > UINTPTR_MAX - run.addr ||
            run.count - 1 > (UINTPTR_MAX - run.addr - run.len) / run.stride ||
            run.count > SIZE_MAX - start_idx) [[unlikely]] {
            resp.clear();
            return NIXL_ERR_INVALID_PARAM;
        }

        // Full byte extent of the run: from the first block start to the last block end.
        // Covering this single span guarantees every block in the run is registered.
        const size_t span_len = (run.count - 1) * run.stride + run.len;
        const int s_index = base.getCoveringIndex(nixlBasicDesc(run.addr, span_len, run.devId));
        if (s_index < 0) [[unlikely]] {
            resp.clear();
            return NIXL_ERR_UNKNOWN;
        }

        nixlMetaStrideDesc &md = resp.emplace(
            run.addr, run.len, run.devId, base[s_index].metadataP, run.stride, run.count);
        md.start_idx = start_idx;
        start_idx += run.count;
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlMemSection::addElement(const nixlRemoteDesc &query,
                           nixlBackendEngine *backend,
                           nixl_remote_meta_dlist_t &resp) const {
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

    resp.addDesc({query.addr, query.len, query.devId, base[s_index].metadataP, query.remoteAgent});
    return NIXL_SUCCESS;
}

template<class dlist_t>
bool
nixlMemSection::isRegistered(const dlist_t &descs,
                             nixlBackendEngine *backend,
                             uint64_t epoch) const {
    const auto it = sectionMap.find(section_key_t(descs.getType(), backend));
    if (it == sectionMap.end()) {
        return false;
    }

    // A later re-registration may reuse a freed metadata address, hence the epoch check.
    const nixlSecDescList &base = it->second;
    for (const auto &desc : descs) {
        const int s_index = base.getCoveringIndex(desc);
        if ((s_index < 0) || (base[s_index].metadataP != desc.metadataP) ||
            (base[s_index].regEpoch > epoch)) {
            return false;
        }
    }
    return true;
}

template bool
nixlMemSection::isRegistered(const nixl_meta_dlist_t &, nixlBackendEngine *, uint64_t) const;
template bool
nixlMemSection::isRegistered(const nixl_meta_stride_dlist_t &, nixlBackendEngine *, uint64_t) const;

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
    local_sec.regEpoch = epoch_;
    self_sec.regEpoch = epoch_;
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
    // Also covers the self section entries that deregisterMem removed just before.
    ++epoch_;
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

nixl_status_t nixlRemoteSection::addDescList (
                                 const nixl_reg_dlist_t& mem_elms,
                                 nixlBackendEngine* backend) {
    if (!backend->supportsRemote()) {
        return NIXL_ERR_UNKNOWN;
    }

    // Fewer checks than LocalSection, as it's private and called by loadRemoteData
    // In RemoteSection, if we support updates, value for a key gets overwritten
    // Without it, it's corrupt data, we keep the last option without raising an error
    const nixl_mem_t nixl_mem = mem_elms.getType();

    nixlSecDescList &target = emplace(nixl_mem, backend);

    // Add entries to the target list.
    nixl_status_t ret;
    for (int i = 0; i < mem_elms.descCount(); ++i) {
        int idx = target.getIndex(mem_elms[i]);
        if (idx < 0) {
            if (target.overlapsAny(mem_elms[i])) {
                NIXL_ERROR_FUNC << "remote descriptor overlaps existing descriptor for agent '"
                                << agentName << "'";
                return NIXL_ERR_NOT_ALLOWED;
            }
            nixlSectionDesc out(mem_elms[i].addr, mem_elms[i].len, mem_elms[i].devId, nullptr);
            out.metaBlob = mem_elms[i].metaInfo;
            ret = backend->loadRemoteMD(mem_elms[i], nixl_mem, agentName, out.metadataP);
            // In case of errors, no need to remove the previous entries
            // Agent will delete the full object.
            if (ret < 0) {
                return ret;
            }
            target.addDesc(std::move(out));
        } else {
            const nixl_blob_t &prev_meta_info = target[idx].metaBlob;
            // TODO: Support metadata updates
            if (prev_meta_info != mem_elms[i].metaInfo)
                return NIXL_ERR_NOT_ALLOWED;
        }
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlRemoteSection::loadRemoteData(nixlSerDes *deserializer, backend_map_t &backendToEngineMap) {
    nixl_status_t ret;
    size_t seg_count;

    ret = deserializer->getBuf("nixlSecElms", &seg_count, sizeof(seg_count));
    if (ret != NIXL_SUCCESS) {
        return ret;
    }

    for (size_t i = 0; i < seg_count; ++i) {
        // In case of errors, no need to remove the previous entries
        // Agent will delete the full object.
        const nixl_backend_t nixl_backend = deserializer->getStr("bknd");
        if (nixl_backend.empty()) {
            return NIXL_ERR_INVALID_PARAM;
        }

        nixl_reg_dlist_t s_desc(deserializer);
        if (s_desc.isEmpty()) { // can be used for entry removal in future
            return NIXL_ERR_NOT_FOUND;
        }

        const auto it = backendToEngineMap.find(nixl_backend);
        if (it != backendToEngineMap.end()) {
            ret = addDescList(s_desc, it->second.get());
            if (ret != NIXL_SUCCESS) {
                return ret;
            }
        }
    }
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
