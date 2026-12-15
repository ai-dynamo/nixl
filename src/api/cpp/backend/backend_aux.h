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
#ifndef __BACKEND_AUX_H_
#define __BACKEND_AUX_H_

#include <cstdint>
#include <iostream>
#include <mutex>
#include <span>
#include <string>
#include <vector>
#include "common/nixl_log.h"
#include "nixl_types.h"
#include "nixl_descriptors.h"
#include "common/nixl_time.h"

class nixlBackendTraceSink;

namespace nixl::trace {
struct TraceContext;
}

// Might be removed to be decided by backend, or changed to high
// level direction or so.
typedef std::vector<std::pair<std::string, std::string>> notif_list_t;


struct nixlBackendOptionalArgs {
    // During postXfer, user might ask for a notification if supported
    nixl_blob_t notifMsg;
    bool        hasNotif = false;
    nixl_blob_t customParam;
    // The request's trace context in prepXfer and the post's in postXfer: the trace
    // id and flags are the request's, and each post of a sampled request has a span
    // id of its own. Valid for the call only, so copy it at each post to keep it.
    // Null when no request is involved (prepMemView).
    const nixl::trace::TraceContext *traceContext = nullptr;
    std::uint64_t traceRequestId = 0;
    std::uint64_t traceExecution = 0;
};

using nixl_opt_b_args_t = nixlBackendOptionalArgs;


// A base class to point to backend initialization data
// User doesn't know about fields such as local_agent but can access it
// after the backend is initialized by agent. If we needed to make it private
// from the user, we should make nixlBackendEngine/nixlAgent friend classes.
class nixlBackendInitParams {
    public:
        std::string localAgent;

        nixl_backend_t type;
        nixl_b_params_t *customParams = nullptr;

        bool enableProgTh = false;
        nixlTime::us_t pthrDelay = 0;
        nixl_thread_sync_t syncMode;
        bool enableTelemetry_ = false;
        nixlBackendTraceSink *traceSink = nullptr;
};

// Pure virtual class to have a common pointer type
class nixlBackendReqH {
public:
    nixlBackendReqH() { }
    virtual ~nixlBackendReqH() { }
};

// Pure virtual class to have a common pointer type for different backendMD.
class nixlBackendMD {
    protected:
        bool isPrivateMD;

    public:
        nixlBackendMD(bool isPrivate){
            isPrivateMD = isPrivate;
        }

        virtual ~nixlBackendMD(){
        }
};

// Each backend can have different connection requirement
// This class would include the required information to make
// a connection to a remote node. Note that local information
// is passed during the constructor and through BackendInitParams
class nixlBackendConnMD {
  public:
    // And some other details
    std::string dstIpAddress;
    uint16_t    dstPort;
};

// A pointer required to a metadata object for backends next to each BasicDesc
class nixlMetaDesc : public nixlBasicDesc {
  public:
        // To be able to point to any object
        nixlBackendMD* metadataP;

        // Reuse parent constructor without the metadata pointer
        using nixlBasicDesc::nixlBasicDesc;

        nixlMetaDesc() : nixlBasicDesc() { metadataP = nullptr; }

        nixlMetaDesc(uintptr_t addr, size_t len, uint64_t dev_id, nixlBackendMD *metadata)
            : nixlBasicDesc(addr, len, dev_id),
              metadataP(metadata) {}

        // No serializer or deserializer, using parent not to expose the metadata

        inline friend bool operator==(const nixlMetaDesc &lhs, const nixlMetaDesc &rhs) {
            return (((nixlBasicDesc)lhs == (nixlBasicDesc)rhs) &&
                          (lhs.metadataP == rhs.metadataP));
        }

        inline void print(const std::string &suffix) const {
            nixlBasicDesc::print(", Backend ptr val: " +
                                 std::to_string((uintptr_t)metadataP) + suffix);
        }
};

struct nixlRemoteMetaDesc : public nixlMetaDesc {
    std::string remoteAgent;

    nixlRemoteMetaDesc() = default;

    nixlRemoteMetaDesc(uintptr_t addr,
                       size_t len,
                       uint64_t dev_id,
                       nixlBackendMD *metadata,
                       const std::string &remote_agent)
        : nixlMetaDesc(addr, len, dev_id, metadata),
          remoteAgent(remote_agent) {}

    explicit nixlRemoteMetaDesc(const std::string &remote_agent)
        : nixlMetaDesc(),
          remoteAgent(remote_agent) {}
};

inline bool
operator==(const nixlRemoteMetaDesc &lhs, const nixlRemoteMetaDesc &rhs) {
    return (static_cast<const nixlMetaDesc &>(lhs) == static_cast<const nixlMetaDesc &>(rhs)) &&
        (lhs.remoteAgent == rhs.remoteAgent);
}

// Stride geometry of the descriptor at descIdx: count blocks of the descriptor's len,
// consecutive block starts stride bytes apart.
struct nixlDescStride {
    size_t descIdx;
    size_t stride;
    size_t count;

    friend bool
    operator==(const nixlDescStride &, const nixlDescStride &) = default;
};

// Transfer descriptor list. A descriptor without a stride entry is contiguous.
// Operations that would move descriptors, drop the stride table or convert the list
// to its base are not available.
class nixlMetaDescList : private nixlDescList<nixlMetaDesc> {
public:
    using nixlDescList<nixlMetaDesc>::nixlDescList;
    using nixlDescList<nixlMetaDesc>::getType;
    using nixlDescList<nixlMetaDesc>::descCount;
    using nixlDescList<nixlMetaDesc>::isEmpty;
    using nixlDescList<nixlMetaDesc>::operator[];
    using nixlDescList<nixlMetaDesc>::begin;
    using nixlDescList<nixlMetaDesc>::end;
    using nixlDescList<nixlMetaDesc>::reserve;
    using nixlDescList<nixlMetaDesc>::addDesc;
    using nixlDescList<nixlMetaDesc>::emplace;
    using nixlDescList<nixlMetaDesc>::getIndex;

    [[nodiscard]] std::string
    to_string(bool compact = false) const {
        std::string out = nixlDescList<nixlMetaDesc>::to_string(compact);
        out += " strides=" + std::to_string(strides_.size());
        if (!compact) {
            for (const nixlDescStride &s : strides_) {
                out += " {idx=" + std::to_string(s.descIdx) +
                    ", stride=" + std::to_string(s.stride) + ", count=" + std::to_string(s.count) +
                    "}";
            }
        }
        return out;
    }

    void
    print() const {
        std::cout << to_string() << std::endl;
    }

    void
    clear() {
        nixlDescList<nixlMetaDesc>::clear();
        strides_.clear();
    }

    template<class... Args>
    nixlMetaDesc &
    emplaceStrided(size_t stride, size_t count, Args &&...args) {
        strides_.push_back({descs.size(), stride, count});
        try {
            return emplace(std::forward<Args>(args)...);
        }
        catch (...) {
            strides_.pop_back();
            throw;
        }
    }

    // Ordered by descIdx
    [[nodiscard]] std::span<const nixlDescStride>
    strides() const noexcept {
        return strides_;
    }

    friend bool
    operator==(const nixlMetaDescList &, const nixlMetaDescList &) = delete;

private:
    std::vector<nixlDescStride> strides_;
};

typedef nixlMetaDescList nixl_meta_dlist_t;
using nixl_remote_meta_dlist_t = nixlDescList<nixlRemoteMetaDesc>;

// Internal compressed descriptor: extends the public nixlStrideDesc geometry with
// the backend metadata pointer.
class nixlMetaStrideDesc : public nixlStrideDesc {
public:
    nixlBackendMD *metadataP = nullptr;
    size_t start_idx = 0;

    nixlMetaStrideDesc() = default;

    using nixlStrideDesc::nixlStrideDesc;

    nixlMetaStrideDesc(uintptr_t addr,
                       size_t len,
                       uint64_t dev_id,
                       nixlBackendMD *metadata,
                       size_t stride,
                       size_t count)
        : nixlStrideDesc(addr, len, dev_id, stride, count),
          metadataP(metadata) {}

    void
    getMetaDesc(nixlMetaDesc &desc, size_t idx, size_t size) const noexcept {
        // TODO: Use nixlMetaDesc once it's inlined (API breaking release)
        desc.addr = addr + static_cast<uintptr_t>(idx - start_idx) * stride;
        desc.len = len * size;
        desc.devId = devId;
        desc.metadataP = metadataP;
    }

    // Blocks of this run from idx to its end, including idx
    [[nodiscard]] size_t
    blocksFrom(size_t idx) const noexcept {
        return start_idx + count - idx;
    }
};

class nixlMetaStrideDescList : public nixlDescList<nixlMetaStrideDesc> {
public:
    using nixlDescList<nixlMetaStrideDesc>::nixlDescList;

    // Returns the total number of logical blocks across all runs (the decompressed size).
    [[nodiscard]] size_t
    flatSize() const {
        if (descs.empty()) {
            return 0;
        }
        const nixlMetaStrideDesc &last = descs.back();
        return last.start_idx + last.count;
    }

    // Returns the run covering the given flat block index, using an educated probe
    // with a binary-search fallback.
    [[nodiscard]] const nixlMetaStrideDesc &
    find(size_t flat_idx, size_t run_size) const noexcept {
        NIXL_ASSERT(run_size > 0);
        // Educated first probe: assume uniform runs
        size_t mid = flat_idx / run_size;
        if (flat_idx - descs[mid].start_idx < descs[mid].count) [[likely]] {
            return descs[mid];
        }

        // Binary search otherwise
        size_t lo = 0;
        size_t hi = descs.size() - 1;
        while (lo < hi) {
            if (descs[mid].start_idx <= flat_idx) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
            mid = (lo + hi + 1) >> 1;
        }
        return descs[lo];
    }
};

using nixl_meta_stride_dlist_t = nixlMetaStrideDescList;

#endif
