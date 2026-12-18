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
#ifndef NIXL_SRC_CORE_TRANSFER_REQUEST_H
#define NIXL_SRC_CORE_TRANSFER_REQUEST_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

#include "nixl_types.h"
#include "nixl_monitor_impl.h"
#include "backend_engine.h"
#include "telemetry.h"
#include "common/nixl_duration.h"
#include "tracing/api/tracing.h"

enum nixl_telemetry_stat_status_t {
    NIXL_TELEMETRY_POST = 0,
    NIXL_TELEMETRY_POST_AND_FINISH = 1,
    NIXL_TELEMETRY_FINISH = 2
};

class nixlRemoteSection;

// Weak ref to the owning remote section: expires when that registration generation is
// invalidated or replaced, which is the staleness signal for handles created against it.
using nixl_remote_section_weak_t = std::weak_ptr<nixlRemoteSection>;

// Contains pointers to corresponding backend engine and its handler, and populated
// and verified DescLists, and other state and metadata needed for a NIXL transfer
class nixlXferReqH : private nixlBackendReqCallback {
public:
    nixlXferReqH(const std::string &remote_agent,
                 const nixl_xfer_op_t backend_op,
                 const nixl_mem_t local_type,
                 const nixl_mem_t remote_type,
                 const size_t desc_count,
                 std::shared_ptr<nixlRemoteSection> remote_section_ref);

    nixlXferReqH(nixlXferReqH &&) = delete;
    nixlXferReqH(const nixlXferReqH &) = delete;

    void
    operator=(nixlXferReqH &&) = delete;
    void
    operator=(const nixlXferReqH &) = delete;

    ~nixlXferReqH() {
        if ((backendHandle != nullptr) && (engine != nullptr)) {
            engine->releaseReqH(backendHandle);
        }
    }

    void
    updateRequestStats(nixlTelemetry *telemetry, nixl_telemetry_stat_status_t stat_status);

    [[nodiscard]] const nixl::trace::Traceable &
    traceable() const noexcept {
        return traceable_;
    }

    [[nodiscard]] nixl::trace::TraceContext
    traceContext() const noexcept {
        return traceable_.requestIdentity().context;
    }

    [[nodiscard]] nixl::trace::TraceContext
    tracePostContext() const noexcept {
        return traceable_.postIdentity().context;
    }

    [[nodiscard]] std::uint64_t
    traceRequestId() const noexcept {
        return *traceable_.requestIdentity().requestId;
    }

    void
    setMonitor(nixlCompletionMonitor::impl *monitor) {
        if (auto *const prev = monitor_.exchange(monitor)) {
            prev->detach(this);
        }
        if (monitor != nullptr) {
            monitor->attach(this);
        }
    }

    void
    clearMonitor() noexcept {
        monitor_ = nullptr;
    }

    [[nodiscard]] nixl_status_t
    tryBackendPrep(nixlBackendEngine &backend,
                   const nixlXferDescs &descs,
                   const nixl_opt_b_args_t &opt_args);

    [[nodiscard]] nixl_status_t
    finalizePrep(nixl_opt_b_args_t &opt_args);

    friend class nixlAgent;

private:
    void
    completed(nixl_status_t status) override {
        nixlCompletionMonitor::impl *const monitor = monitor_.load();
        if (monitor != nullptr) {
            monitor->completed({this, status});
        }
    }

    void
    setStatus(nixl_status_t new_status) {
        status = new_status;
        if (status == NIXL_SUCCESS) {
            traceable_.trace(nixl::trace::Record::XferComplete);
        } else if (status < 0) {
            traceable_.trace(nixl::trace::Record::XferError,
                             nixl::trace::Attribute{nixl::trace::AttributeKey::NixlStatus, status});
        }
    }

    nixlBackendEngine *engine = nullptr;
    nixlBackendReqH *backendHandle = nullptr;

    nixl_meta_dlist_t initiatorDescs;
    nixl_meta_dlist_t targetDescs;

    const std::string remoteAgent;
    const std::shared_ptr<nixlRemoteSection> remoteSection;
    nixl::trace::Traceable traceable_;
    nixl_blob_t notifMsg;
    bool hasNotif = false;

    const nixl_xfer_op_t backendOp;
    nixl_status_t status = NIXL_ERR_NOT_POSTED;
    std::atomic<nixlCompletionMonitor::impl *> monitor_ = nullptr;

    nixl_xfer_telem_t telemetry;
    nixlTime::nixlDuration timer;
};

struct nixlDlistH {
    using descs_t =
        std::unordered_map<nixlBackendEngine *, std::unique_ptr<nixl_meta_stride_dlist_t>>;

    nixlDlistH(const std::string &remote_agent,
               descs_t &&descs,
               const nixl_remote_section_weak_t &remote_section_ref);

    const std::string remoteAgent; // Empty means "local".
    const descs_t descs;
    // Empty for local descriptor lists.
    const nixl_remote_section_weak_t remoteSectionRef;
};

#endif
