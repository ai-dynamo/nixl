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
#ifndef NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_H
#define NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_H

#include <vector>
#include <span>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <atomic>
#include <chrono>
#include <poll.h>
#include <optional>
#include <utility>

#include "backend/backend_engine.h"
#include "tracing/api/phase_sink.h"

#include "mem_list.h"
#include "rkey.h"
#include "ucx_utils.h"
#include "memory_policy.h"

namespace nixl::ucx {
struct notifMessage {
    std::string agent;
    std::string msg;
};

[[nodiscard]] std::string
serializeNotif(const std::string &agent,
               const std::string &msg,
               const nixlBackendPostTrace &trace = {});

[[nodiscard]] notifMessage
deserializeNotif(const std::string &buffer, nixlBackendTraceSink *sink);
} // namespace nixl::ucx

class nixlUcxConnection : public nixlBackendConnMD {
    private:
        std::vector<std::unique_ptr<nixlUcxEp>> eps;

    public:
        [[nodiscard]] const std::unique_ptr<nixlUcxEp>& getEp(size_t ep_id) const noexcept {
            return eps[ep_id];
        }

    friend class nixlUcxEngine;
};

using ucx_connection_ptr_t = std::shared_ptr<nixlUcxConnection>;

// A private metadata has to implement get, and has all the metadata
class nixlUcxPrivateMetadata : public nixlBackendMD {
    private:
        nixlUcxMem mem;
        nixl_blob_t rkeyStr;

    public:
        nixlUcxPrivateMetadata() : nixlBackendMD(true) {
        }

        [[nodiscard]] const std::string& get() const noexcept {
            return rkeyStr;
        }

        [[nodiscard]] const nixlUcxMem &
        getMem() const noexcept {
            return mem;
        }

    friend class nixlUcxEngine;
};

// A public metadata has to implement put, and only has the remote metadata
class nixlUcxPublicMetadata : public nixlBackendMD {
public:
    nixlUcxPublicMetadata() = delete;
    nixlUcxPublicMetadata(const ucx_connection_ptr_t &conn, std::vector<nixl::ucx::rkey> &&rkeys);

    [[nodiscard]] const nixl::ucx::rkey &
    getRkey(const size_t id) const {
        return rkeys_[id];
    }

    const ucx_connection_ptr_t conn;

private:
    const std::vector<nixl::ucx::rkey> rkeys_;
};

namespace nixl::ucx {
// Callbacks of the monitored notifications in flight.
// UCX can destroy a worker without calling back for its pending sends.
// The destructor reports those, so it must run after the workers are gone.
class notifSends {
public:
    notifSends() = default;
    ~notifSends();

    notifSends(const notifSends &) = delete;
    notifSends &
    operator=(const notifSends &) = delete;

    // Returns the callback to pass to the send, which removes itself once called
    [[nodiscard]] nixlBackendReqCallback *
    add(nixlBackendReqCallback *callback);

    void
    remove(nixlBackendReqCallback *send);

    [[nodiscard]] bool
    empty();

private:
    struct entry final : public nixlBackendReqCallback {
        entry(notifSends &owner, nixlBackendReqCallback *callback)
            : owner(owner),
              callback(callback) {}

        void
        completed(nixl_status_t status) override;

        notifSends &owner;
        nixlBackendReqCallback *const callback;
        std::list<entry>::iterator self;
    };

    std::mutex mutex_;
    std::list<entry> entries_;
};
} // namespace nixl::ucx

class nixlUcxEngine : public nixlBackendEngine {
public:
    // nullopt keeps stock UCX. A value requires that UCX memory type and enables the
    // strict descriptor checks. The caller passes the ucs_memory_type_t directly.
    static std::unique_ptr<nixlUcxEngine>
    create(const nixlBackendInitParams &init_params,
           std::optional<ucs_memory_type_t> required_device_type = std::nullopt);

    ~nixlUcxEngine();

    nixl_mem_list_t
    getSupportedMems() const override;

    /* Object management */
    nixl_status_t
    getPublicData(const nixlBackendMD *meta, std::string &str) const override;
    nixl_status_t
    getConnInfo(std::string &str) const override;
    nixl_status_t
    loadRemoteConnInfo(const std::string &remote_agent,
                       const std::string &remote_conn_info) override;

    nixl_status_t
    connect(const std::string &remote_agent) override;
    nixl_status_t
    disconnect(const std::string &remote_agent) override;

    nixl_status_t
    registerMem(const nixlBlobDesc &mem, const nixl_mem_t &nixl_mem, nixlBackendMD *&out) override;
    nixl_status_t
    deregisterMem(nixlBackendMD *meta) override;

    nixl_status_t
    loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override;

    nixl_status_t
    loadRemoteMD(const nixlBlobDesc &input,
                 const nixl_mem_t &nixl_mem,
                 const std::string &remote_agent,
                 nixlBackendMD *&output) override;
    nixl_status_t
    unloadMD(nixlBackendMD *input) override;

    // Data transfer
    nixl_status_t
    prepXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;

#ifdef HAVE_UCX_SGL_API
    [[nodiscard]] nixlXferPrepResult
    prepXfer(nixl_xfer_op_t operation,
             const nixlXferDescs &descs,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;
#endif

    nixl_status_t
    estimateXferCost(const nixl_xfer_op_t &operation,
                     const nixl_meta_dlist_t &local,
                     const nixl_meta_dlist_t &remote,
                     const std::string &remote_agent,
                     nixlBackendReqH *const &handle,
                     std::chrono::microseconds &duration,
                     std::chrono::microseconds &err_margin,
                     nixl_cost_t &method,
                     const nixl_opt_args_t *opt_args = nullptr) const override;

    nixl_status_t
    postXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;

    nixl_status_t
    checkXfer(nixlBackendReqH *handle) const override;
    nixl_status_t
    releaseReqH(nixlBackendReqH *handle) const override;

    unsigned
    progress();

    void
    progressLoop();

    nixl_status_t
    getNotifs(notif_list_t &notif_list) override;
    nixl_status_t
    genNotif(const std::string &remote_agent, const std::string &msg) const override;
    nixl_status_t
    genNotif(const std::string &remote_agent,
             const std::string &msg,
             const nixl_opt_b_args_t *opt_args) const override;

    nixl_status_t
    prepMemView(const nixl_remote_meta_dlist_t &,
                nixlMemViewH &,
                const nixl_opt_b_args_t * = nullptr) const override;

    nixl_status_t
    prepMemView(const nixl_meta_dlist_t &,
                nixlMemViewH &,
                const nixl_opt_b_args_t * = nullptr) const override;

    void releaseMemView(nixlMemViewH) const override;

protected:
    using worker_span_t = std::span<const std::unique_ptr<nixlUcxWorker>>;

    template<typename workerType, typename... argTypes>
    void
    addWorker(argTypes &&...args) {
        workers_.emplace_back(std::make_unique<workerType>(
            *uc, errHandlingMode_, workers_.size(), std::forward<argTypes>(args)...));
    }

    [[nodiscard]] worker_span_t
    getSharedWorkers() const {
        return {workers_.data(), numSharedWorkers_};
    }

    [[nodiscard]] worker_span_t
    getDedicatedWorkers() const {
        return {workers_.data() + numSharedWorkers_, workers_.size() - numSharedWorkers_};
    }

    [[nodiscard]] const std::unique_ptr<nixlUcxWorker> &
    getSharedWorker(size_t worker_id) const {
        if (worker_id >= numSharedWorkers_) [[unlikely]] {
            throw std::out_of_range("Worker ID out of range");
        }
        return workers_[worker_id];
    }

    [[nodiscard]] size_t
    getSharedWorkerId(const nixl_opt_b_args_t *opt_args = nullptr) const noexcept;

    [[nodiscard]] size_t
    getSharedWorkersSize() const {
        return numSharedWorkers_;
    }

    [[nodiscard]] bool
    isSglEnabled() const noexcept {
        return sglEnabled_;
    }

    virtual void
    appendNotif(std::string &&remote_name, std::string &&msg);

    virtual nixl_status_t
    sendXferRange(const nixl_xfer_op_t &operation,
                  const nixl_meta_dlist_t &local,
                  const nixl_meta_dlist_t &remote,
                  const std::string &remote_agent,
                  nixlBackendReqH *handle,
                  size_t start_idx,
                  size_t end_idx) const;

    nixlUcxEngine(const nixlBackendInitParams &init_params,
                  size_t num_dedicated_workers = 0,
                  nixl_backend_capability_t extra_capabilities = nixl_backend_capability_t::NONE,
                  std::optional<ucs_memory_type_t> required_device_type = std::nullopt);

    notif_list_t notifList_;

private:
    /** Shared by the local and remote prepMemView overloads; kind names which. */
    template<typename DlistT>
    nixl_status_t
    prepMemViewImpl(const DlistT &dlist,
                    nixlMemViewH &mvh,
                    const nixl_opt_b_args_t *opt_args,
                    const char *kind) const;

    // Memory management helpers
    nixl_status_t
    internalMDHelper(const nixl_blob_t &blob, const std::string &agent, nixlBackendMD *&output);

    // Notifications
    static ucs_status_t
    notifAmCb(void *arg,
              const void *header,
              size_t header_length,
              void *data,
              size_t length,
              const ucp_am_recv_param_t *param);

    static void
    notifRecvCb(void *request, ucs_status_t status, size_t length, void *user_data);

    void
    startNotifRecv(void *data_desc, size_t length);

    void
    handleNotif(const std::string &payload);

    [[nodiscard]] std::string
    buildNotif(const std::string &msg, const nixlBackendPostTrace &trace = {}) const;

    nixl_status_t
    notifSendPriv(const std::string &remote_agent,
                  const std::string &msg,
                  uint32_t flags,
                  nixlBackendReqCallback *callback = nullptr) const;

    ucx_connection_ptr_t
    getConnection(const std::string &remote_agent) const;

#ifdef HAVE_UCX_SGL_API
    nixl_status_t
    prepXferSgl(const nixl_meta_dlist_t &local,
                const nixl_meta_dlist_t &remote,
                nixlBackendReqH *handle) const;

    nixl_status_t
    sendXferSgl(nixl_xfer_op_t operation,
                nixlBackendReqH *handle,
                size_t offset,
                size_t count) const;
#endif

    /**
     * Get the worker ID from the optional arguments.
     * Returns std::nullopt if the 'worker_id' option extraction fails.
     */
    [[nodiscard]] std::optional<size_t>
    getWorkerIdFromOptArgs(const nixl_opt_b_args_t &opt_args) const noexcept;

    // A notification whose data the receiver fetches
    struct notifRecv {
        nixlUcxEngine *engine;
        std::string payload;
        std::list<notifRecv>::iterator self;

        void
        finish(ucs_status_t status);
    };

    /* UCX data */
    const std::optional<ucs_memory_type_t> requiredDeviceType_;
    // Used only by callbacks of the first worker, which UCX serializes.
    // Declared before the workers, since UCX may write into the payloads until they are destroyed.
    std::list<notifRecv> notifRecvs_;
    mutable nixl::ucx::notifSends notifSends_;
    std::unique_ptr<nixlUcxContext> uc;
    std::vector<std::unique_ptr<nixlUcxWorker>> workers_;
    size_t numSharedWorkers_;
    const ucp_err_handling_mode_t errHandlingMode_;
    std::string workerAddr;
    mutable std::atomic<size_t> sharedWorkerIndex_;
    const bool sglEnabled_;
    const bool deviceApiEnabled_;
    nixlBackendTraceSink *const traceSink_;

    // Map of agent name to saved nixlUcxConnection info
    std::unordered_map<std::string, ucx_connection_ptr_t> remoteConnMap;
};

#endif
