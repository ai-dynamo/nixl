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
#ifndef NIXL_SRC_CORE_AGENT_DATA_H
#define NIXL_SRC_CORE_AGENT_DATA_H

#include "mem_section.h"
#include "nixl_md_manager.h"
#include "nixl_metadata_context.h"
#include "telemetry.h"
#include "tracing/trace.h"
#include "tracing/trace_context.h"
#include "sync.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <functional>
#include <limits>
#include <memory>

using backend_list_t = std::vector<nixlBackendEngine*>;

// Set of backends: bit N stands for the Nth created backend
using backend_mask_t = uint64_t;

// Maps backend engines to their bits in backend_mask_t and back
class nixlBackendIds {
public:
    [[nodiscard]] bool
    full() const noexcept {
        return size_ == engines_.size();
    }

    void
    add(nixlBackendEngine *engine) noexcept {
        engines_[size_++] = engine;
    }

    [[nodiscard]] backend_mask_t
    mask(const nixlBackendEngine *engine) const noexcept {
        const auto end = engines_.begin() + size_;
        const size_t id = std::find(engines_.begin(), end, engine) - engines_.begin();
        return (id < size_) ? backend_mask_t{1} << id : backend_mask_t{0};
    }

    // Removes the first backend from the mask and returns it
    [[nodiscard]] nixlBackendEngine *
    pop(backend_mask_t &mask) const noexcept {
        nixlBackendEngine *engine = engines_[std::countr_zero(mask)];
        mask &= mask - 1;
        return engine;
    }

private:
    std::array<nixlBackendEngine *, std::numeric_limits<backend_mask_t>::digits> engines_{};
    size_t size_ = 0;
};

// Implements nixlMetadataContext, which is the whole surface a metadata backend
// sees of the agent: serialization, cache load and invalidation, nothing else.
// Preserve the grandfathered 8-space class layout below.
// clang-format off
class nixlAgentData final : public nixlMetadataContext {
    private:
        const std::string name_;
        const nixlAgentConfig config_;
        // Agent-owned metadata manager; always built (single metadata path).
        // It owns the pluggable backends, which own their own transport state
        // (sockets/listener for P2P, client for ETCD) and their own threads.
        // Declared before `lock` because whether any backend runs a thread is
        // what decides the effective sync mode.
        nixlMDManager md_;
        nixlLock        lock;
        std::atomic<bool> efaWarningChecked = false;

        // some handle that can be used to instantiate an object from the lib
        std::map<std::string, void*> backendLibs;

        // Bookkeeping from backend type and memory type to backend engine
        backend_list_t                         notifEngines;
        std::array<backend_list_t, FILE_SEG+1> memToBackend;

        // Bookkeeping from memory view handles to backend engines
        std::unordered_map<nixlMemViewH, nixlBackendEngine &> mvhToEngine;

        std::unordered_map<std::string, std::unordered_map<nixl_backend_t, nixl_blob_t>>
            remoteBackends_;

        // The order of the following data members is crucial for destruction.
        std::unique_ptr<nixlTelemetry> telemetry_;
        // Composite tracer (fans out to every enabled backend); null when no
        // backend is active.
        const std::unique_ptr<nixl::trace::Tracer> tracer_;
        std::unordered_map<nixl_backend_t, std::unique_ptr<nixlBackendTraceSink>> traceSinks_;
        std::unordered_map<nixl_backend_t, std::atomic<bool>> traceContextUnsupported_;
        // Bookkeeping for local connection metadata and user handles per backend
        std::unordered_map<nixl_backend_t, std::unique_ptr<nixlBackendH>> backendHandles_;
        nixlBackendIds backendIds_;
        std::unordered_map<nixl_backend_t, nixl_blob_t> connMd_;
        backend_map_t backendEngines_;
        // Owning shared_ptr per registration generation; weak refs in handles expire on
        // invalidation or re-registration.
        std::unordered_map<std::string, std::shared_ptr<nixlRemoteSection>> remoteSections_;
        nixlLocalSection localSection_;

        // nixlMetadataContext impl; private as before (backends call via the interface).
        [[nodiscard]] nixl_status_t
        getLocalMD(nixl_blob_t &blob) override;
        [[nodiscard]] nixl_status_t
        getLocalPartialMD(const nixl_reg_dlist_t &descs,
                          nixl_blob_t &blob,
                          const nixl_opt_args_t *extra_params) override;
        [[nodiscard]] const std::string &
        agentName() const noexcept override {
            return name_;
        }
        [[nodiscard]] nixl_status_t
        loadRemoteMD(const nixl_blob_t &blob, std::string &out_name) override;
        nixl_status_t
        invalidateRemoteMD(const std::string &remote_name) override;

        nixl_status_t
        invalidateRemoteMDLocked(const std::string &remote_name);

        nixl_status_t
        loadConnInfo(const std::string &remote_name,
                     const nixl_backend_t &backend,
                     const nixl_blob_t &conn_info);
        nixl_status_t
        loadRemoteSections(const std::string &remote_name, nixlSerDes &sd);
        [[nodiscard]] backend_mask_t
        getBackends(const nixl_opt_args_t *opt_args,
                    const nixlMemSection &section,
                    nixl_mem_t mem_type) const;
        [[nodiscard]] nixlBackendEngine *
        findBackend(backend_mask_t backends,
                    const nixl_xfer_dlist_t &local_descs,
                    const nixl_xfer_dlist_t &remote_descs,
                    const nixlRemoteSection &remote_section,
                    nixl_meta_dlist_t &initiator_descs,
                    nixl_meta_dlist_t &target_descs) const;
        void
        warnAboutEfaHardwareMismatch();
        void
        warnIfTraceContextUnsupported(const nixlBackendEngine &backend,
                                      const nixl::trace::TraceContext &context) noexcept;

        template<class dlist_t>
        nixl_status_t
        prepXferDlist(const std::string &agent_name,
                      const dlist_t &descs,
                      nixlDlistH *&dlist_hndl,
                      const nixl_opt_args_t *extra_params);

    public:
        nixlAgentData(const std::string &name, const nixlAgentConfig &config);

        // Stops and joins the metadata backends' worker threads before any
        // member is destroyed, so no backend work can touch the caches
        // (remoteSections_, backendEngines_) torn down after this body runs.
        ~nixlAgentData();

        void
        addErrorTelemetry(nixl_status_t err_status) {
            if (telemetry_) {
                telemetry_->updateErrorCount(err_status);
            }
        }

    friend class nixlAgent;
};

// clang-format on

class nixlBackendEngine;

// This class hides away the nixlBackendEngine from user of the Agent API
class nixlBackendH {
public:
    explicit nixlBackendH(nixlBackendEngine *engine) noexcept : engine_(engine) {}

    [[nodiscard]] nixlBackendEngine *
    getEngine() const noexcept {
        return engine_;
    }

private:
    nixlBackendEngine *const engine_;
};

#endif
