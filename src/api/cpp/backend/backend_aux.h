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
#include <mutex>
#include <string>
#include <string_view>
#include "common/nixl_log.h"
#include "nixl_types.h"
#include "nixl_descriptors.h"
#include "common/nixl_time.h"

class nixlBackendTraceSink;

// Receive-only interface to the agent's notification callback registry.
class nixlBackendNotifSink {
public:
    virtual ~nixlBackendNotifSink() = default;

    // False means the plugin should queue the unchanged notification for getNotifs().
    [[nodiscard]] virtual bool
    dispatch(std::string_view remote_agent, std::string_view message) const noexcept = 0;
};

namespace nixl::trace {
struct TraceContext;
}

// Might be removed to be decided by backend, or changed to high
// level direction or so.
typedef std::vector<std::pair<std::string, std::string>> notif_list_t;

/**
 * @brief Callback of a request posted with nixl_opt_b_args_t::callback. The backend calls
 *        completed() from any thread when the request completes, and never after the
 *        request is released.
 */
class nixlBackendReqCallback {
public:
    virtual ~nixlBackendReqCallback() = default;

    virtual void
    completed(nixl_status_t status) = 0;
};

struct nixlBackendOptionalArgs {
    // During postXfer, user might ask for a notification if supported
    nixl_blob_t notifMsg;
    bool        hasNotif = false;
    nixl_blob_t customParam;
    nixlBackendReqCallback *callback = nullptr;
    /** Per-entry tracking mode for this transfer. Default 0 = no per-entry events.
     *  Set NIXL_XFER_TRACK_ERRORS to append error events, NIXL_XFER_TRACK_SUCCESSES
     *  to also append success events. Propagated from nixlAgentOptionalArgs::trackFlags
     *  by the agent during prepXfer/postXfer. */
    nixl_xfer_track_flags_t trackFlags = 0;
    // The request's trace context in prepXfer and the post's in postXfer: the trace
    // id and flags are the request's, and each post of a sampled request has a span
    // id of its own. Valid for the call only, so copy it at each post to keep it.
    // Null when no request is involved (prepMemView).
    const nixl::trace::TraceContext *traceContext = nullptr;
    std::uint64_t traceRequestId = 0;
    std::uint64_t traceExecution = 0;

    /** Per-entry tracking mode for this transfer. Default 0 = no per-entry events.
     *  Set NIXL_XFER_TRACK_ERRORS to collect errors and NIXL_XFER_TRACK_SUCCESSES
     *  to collect successes. The agent supplies these flags during prepXfer and postXfer. */
    nixl_xfer_track_flags_t trackFlags = 0;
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
        const nixlBackendNotifSink *notifSink = nullptr;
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

typedef nixlDescList<nixlMetaDesc> nixl_meta_dlist_t;
using nixl_remote_meta_dlist_t = nixlDescList<nixlRemoteMetaDesc>;

struct nixlXferPrepResult {
    nixl_status_t status;
    size_t descCount = 0;
    size_t totalBytes = 0;
};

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

    [[nodiscard]] uintptr_t
    addrAt(size_t idx) const noexcept {
        return addr + static_cast<uintptr_t>(idx - start_idx) * stride;
    }

    void
    getMetaDesc(nixlMetaDesc &desc, size_t idx, size_t size) const noexcept {
        // TODO: Use nixlMetaDesc once it's inlined (API breaking release)
        desc.addr = addrAt(idx);
        desc.len = len * size;
        desc.devId = devId;
        desc.metadataP = metadataP;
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
    // with a binary-search fallback. The run after `prev` is tried first: the indices
    // of a request mostly grow.
    [[nodiscard]] const nixlMetaStrideDesc &
    find(size_t flat_idx,
         size_t run_size,
         const nixlMetaStrideDesc *prev = nullptr) const noexcept {
        NIXL_ASSERT(run_size > 0);
        if (prev != nullptr && prev != &descs.back()) {
            const nixlMetaStrideDesc &next = prev[1];
            if (flat_idx - next.start_idx < next.count) [[likely]] {
                return next;
            }
        }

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
