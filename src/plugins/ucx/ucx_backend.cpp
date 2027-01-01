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

#include "ucx_backend.h"
#include "ucx_proxy_engine.h"
#include "ucx_thread_engine.h"
#include "ucx_thread_pool_engine.h"
#include "ucx_backend_req.h"
#include "ucx_sgl.h"
#include "backend/backend_xfer_descs.h"
#include "common/nixl_log.h"
#include "serdes/serdes.h"
#include "common/backend.h"
#include "common/configuration.h"
#include "common/nixl_log.h"
#include "tracing/backend_trace.h"

#include <algorithm>
#include <array>
#include <absl/cleanup/cleanup.h>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string.h>
#include <utility>
#include "absl/strings/str_split.h"

#include "device/device_memview.h"
#include "device/device_ops.h"
#include "device/proxy/proxy_config.h"

namespace {
/**
 * @brief SGL offload from config, disabled when the error-handling mode is failover
 *        or the loaded UCX is older than 1.24
 */
[[nodiscard]] bool
sglEnabledFromConfig([[maybe_unused]] ucp_err_handling_mode_t err_handling_mode) {
    // TODO: Remove NIXL_PLUGIN_UCX_SGL_ENABLE once SGL has had enough field exposure.
    const auto configured =
        nixl::config::getValueOptional<bool>("NIXL_PLUGIN_UCX_SGL_ENABLE", "NIXL_UCX_SGL_ENABLE");
#ifdef HAVE_UCX_SGL_API
    const bool enabled = configured.value_or(true);
    if (enabled && isFailoverErrHandlingMode(err_handling_mode)) {
        NIXL_DEBUG << "UCX SGL offload is not supported with failover error handling,"
                   << " disabling SGL offload";
        return false;
    }
    // UCX headers declare the SGL API from 1.22, but SGL READ needs UCX 1.24.
    if (enabled && nixlUcxRuntimeVersion() < UCP_VERSION(1, 24)) {
        NIXL_DEBUG << "UCX SGL offload requires UCX 1.24 or later, disabling SGL offload";
        return false;
    }
    NIXL_DEBUG << "UCX SGL offload " << (enabled ? "enabled" : "disabled");
    return enabled;
#else
    if (configured.value_or(false)) {
        NIXL_WARN << "NIXL_PLUGIN_UCX_SGL_ENABLE is set but NIXL was built without UCX SGL support";
    }
    return false;
#endif
}

[[nodiscard]] ucp_err_handling_mode_t
errHandlingModeFromParams(const nixl_b_params_t *custom_params) {
    const auto opt = nixl::getBackendParamOptional<std::string>(
        custom_params, std::string(nixl_ucx_err_handling_param_name));
    return opt ? ucx_err_mode(ucx_err_mode_from_string(*opt)) : ucx_err_mode();
}

// The descriptors go straight to the SGL, so the capability follows the SGL offload
[[nodiscard]] nixl_backend_capability_t
rawDescsCapability(const nixl_b_params_t *custom_params,
                   std::optional<ucs_memory_type_t> required_device_type) {
    if (required_device_type) {
        return nixl_backend_capability_t::NONE;
    }
    return sglEnabledFromConfig(errHandlingModeFromParams(custom_params)) ?
        nixl_backend_capability_t::PREP_RAW_DESCS :
        nixl_backend_capability_t::NONE;
}

/**
 * @brief Device API from params, disabled by device_api=none
 */
[[nodiscard]] bool
deviceApiEnabledFromParams(const nixl_b_params_t *custom_params) {
    const auto opt = nixl::getBackendParamOptional<std::string>(
        custom_params, std::string(nixl_ucx_device_api_param_name));
    if (!opt) {
        return true;
    }

    if (*opt != "none") {
        nixl::throwRuntimeError("unsupported ",
                                nixl_ucx_device_api_param_name,
                                " value '",
                                *opt,
                                "'; only 'none' is supported");
    }
    return false;
}

// Each skipped endpoint keeps a socket open
constexpr size_t max_skipped_eps = 64;

[[nodiscard]] std::optional<uint64_t>
workerUid(std::string addr) {
    ucp_worker_address_attr_t attr = {.field_mask = UCP_WORKER_ADDRESS_ATTR_FIELD_UID};
    if (ucp_worker_address_query(reinterpret_cast<ucp_address_t *>(addr.data()), &attr) != UCS_OK) {
        return std::nullopt;
    }
    return attr.worker_uid;
}
} // namespace

/****************************************
 * Constructor/Destructor
 *****************************************/

std::unique_ptr<nixlUcxEngine>
nixlUcxEngine::create(const nixlBackendInitParams &init_params,
                      std::optional<ucs_memory_type_t> required_device_type) {
    nixlUcxEngine *engine;
    const size_t num_threads =
        nixl::getBackendParamDefaulted(init_params.customParams, "num_threads", 0u);

    nixl::proxyConfig proxy_config;
    if (nixl::parseProxyConfig(init_params, proxy_config) != NIXL_SUCCESS) {
        nixl::throwRuntimeError("invalid device proxy configuration");
    }

    if (proxy_config.enabled) {
        if (num_threads > 0) {
            nixl::throwRuntimeError(
                "num_threads is not supported with device_proxy=true; use proxy_thread_count");
        }
        if (required_device_type) {
            nixl::throwRuntimeError(
                "A required device memory type is not supported with device_proxy=true");
        }
        if (!deviceApiEnabledFromParams(init_params.customParams)) {
            nixl::throwRuntimeError(nixl_ucx_device_api_param_name,
                                    "=none is not supported with device_proxy=true");
        }
        engine = new nixl::ucx::proxyEngine(init_params, proxy_config);
    } else if (num_threads > 0) {
        engine = new nixlUcxThreadPoolEngine(init_params, num_threads, required_device_type);
    } else if (init_params.enableProgTh) {
        engine = new nixlUcxThreadEngine(init_params, 0, required_device_type);
    } else {
        engine = new nixlUcxEngine(
            init_params, 0, nixl_backend_capability_t::NONE, required_device_type);
    }
    return std::unique_ptr<nixlUcxEngine>(engine);
}

nixlUcxEngine::nixlUcxEngine(const nixlBackendInitParams &init_params,
                             size_t num_dedicated_workers,
                             nixl_backend_capability_t extra_capabilities,
                             std::optional<ucs_memory_type_t> required_device_type)
    : nixlBackendEngine(&init_params,
                        nixl_backend_capability_t::REMOTE | nixl_backend_capability_t::LOCAL |
                            nixl_backend_capability_t::NOTIF |
                            nixl_backend_capability_t::TRACE_CONTEXT |
                            nixl_backend_capability_t::NOTIF_CALLBACK |
                            rawDescsCapability(init_params.customParams, required_device_type) |
                            extra_capabilities),
      requiredDeviceType_(required_device_type),
      errHandlingMode_(errHandlingModeFromParams(init_params.customParams)),
      sharedWorkerIndex_(1),
      sglEnabled_(supportsCapability(nixl_backend_capability_t::PREP_RAW_DESCS)),
      deviceApiEnabled_(deviceApiEnabledFromParams(init_params.customParams)),
      traceSink_(init_params.traceSink) {
    NIXL_DEBUG << "UCX error handling mode " << ucx_err_mode_to_string(errHandlingMode_);
    std::vector<std::string> devs; /* Empty vector */
    nixl_b_params_t *custom_params = init_params.customParams;

    if (const auto opt = nixl::getBackendParamOptional<std::string>(custom_params, "device_list");
        opt && !opt->empty()) {
        devs = absl::StrSplit(*opt, ", ");
    }

    size_t num_workers = nixl::getBackendParamDefaulted(custom_params, "num_workers", 1u);
    if (num_workers <= num_dedicated_workers) {
        num_workers = num_dedicated_workers + 1;
    }
    numSharedWorkers_ = num_workers - num_dedicated_workers;

    std::optional<size_t> num_device_channels;
    if (const auto opt = nixl::getBackendParamOptional<std::string>(
            custom_params, std::string(nixl_ucx_num_device_channels_param_name));
        opt && !opt->empty()) {
        num_device_channels = nixl::config::configTraits<size_t>::convert(*opt);
        if (*num_device_channels == 0) {
            nixl::throwRuntimeError(nixl_ucx_num_device_channels_param_name, " must be at least 1");
        }
    }

    std::optional<uint32_t> max_notif_per_channel;
    if (const auto opt = nixl::getBackendParamOptional<std::string>(
            custom_params, std::string(nixl_ucx_max_notif_per_channel_param_name));
        opt && !opt->empty()) {
        max_notif_per_channel = nixl::config::configTraits<uint32_t>::convert(*opt);
    }

    nixl_ucx_vram_memtype_hint_t vram_memtype_hint_policy = nixl_ucx_vram_memtype_hint_t::AUTO;
    if (const auto opt = nixl::getBackendParamOptional<std::string>(
            custom_params, std::string(nixl_ucx_vram_memtype_hint_param_name))) {
        vram_memtype_hint_policy = ucx_vram_memtype_hint_from_string(*opt);
    }

    const auto engine_config =
        nixl::getBackendParamDefaulted(custom_params, "engine_config", std::string());

    // Dedicated threads progress their workers concurrently with the agent's calls into them
    // (connect, rkey unpack, disconnect) under any agent lock mode.
    // TODO: remove once access to dedicated workers is properly serialized.
    const nixl_thread_sync_t sync_mode = (num_dedicated_workers > 0) ?
        nixl_thread_sync_t::NIXL_THREAD_SYNC_RW :
        init_params.syncMode;

    uc = std::make_unique<nixlUcxContext>(devs,
                                          init_params.enableProgTh,
                                          num_workers,
                                          sync_mode,
                                          num_device_channels,
                                          max_notif_per_channel,
                                          engine_config,
                                          localAgent,
                                          vram_memtype_hint_policy,
                                          errHandlingMode_,
                                          deviceApiEnabled_,
                                          requiredDeviceType_);

    if (!requiredDeviceType_) {
        uc->warnAboutHardwareSupportMismatch();
    }

    workers_.reserve(num_workers);
    for (size_t i = 0; i < numSharedWorkers_; i++) {
        addWorker<nixlUcxWorker>();
    }

    auto &worker = workers_.front();
    workerAddr = worker->epAddr();
    const auto uid = workerUid(workerAddr);
    if (!uid) {
        nixl::throwRuntimeError("failed to read the uid of the UCX worker");
    }
    workerUid_ = *uid;
    worker->regAmCallback(nixl::ucx::am_cb_op_t::NOTIF_STR, notifAmCb, this);
    if (errHandlingMode_ != UCP_ERR_HANDLING_MODE_NONE) {
        worker->regAmCallback(nixl::ucx::am_cb_op_t::RECONNECT, reconnectAmCb, this);
    }
}

nixl_mem_list_t nixlUcxEngine::getSupportedMems () const {
    nixl_mem_list_t mems;
    mems.push_back(DRAM_SEG);
    mems.push_back(VRAM_SEG);
    return mems;
}

static std::unordered_map<const nixlUcxEngine *, size_t> &
tlsSharedWorkerMap() {
    static thread_local std::unordered_map<const nixlUcxEngine *, size_t> map;
    return map;
}

// Through parent destructor the unregister will be called.
nixlUcxEngine::~nixlUcxEngine() {
    tlsSharedWorkerMap().erase(this);
}

/****************************************
 * Connection management
*****************************************/

nixl_status_t nixlUcxEngine::getConnInfo(std::string &str) const {
    str = workerAddr;
    return NIXL_SUCCESS;
}

nixl_status_t nixlUcxEngine::connect(const std::string &remote_agent) {
    if(remote_agent == localAgent) {
        return loadRemoteConnInfo(remote_agent, workerAddr);
    }

    return (remoteConnMap.find(remote_agent) == remoteConnMap.end()) ? NIXL_ERR_NOT_FOUND :
                                                                       NIXL_SUCCESS;
}

nixl_status_t nixlUcxEngine::disconnect(const std::string &remote_agent) {
    const auto it = remoteConnMap.find(remote_agent);

    if (it == remoteConnMap.end()) {
        return NIXL_ERR_NOT_FOUND;
    }

    // thread safety?
    const ucx_connection_ptr_t conn = std::move(it->second);
    remoteConnMap.erase(it);

    const std::lock_guard lock(peersMutex_);
    peers_[conn->peerUid].conn.reset();
    return NIXL_SUCCESS;
}

nixl_status_t nixlUcxEngine::loadRemoteConnInfo (const std::string &remote_agent,
                                                 const std::string &remote_conn_info)
{
    size_t size = remote_conn_info.size();
    std::vector<char> addr(size);

    if(remoteConnMap.count(remote_agent)) {
        return NIXL_ERR_INVALID_PARAM;
    }

    nixlSerDes::_stringToBytes(addr.data(), remote_conn_info, size);
    const auto peer_uid = workerUid(remote_conn_info);
    if (!peer_uid) {
        return NIXL_ERR_BACKEND;
    }

    std::shared_ptr<nixlUcxConnection> conn = std::make_shared<nixlUcxConnection>();
    conn->peerUid = *peer_uid;

    uint64_t num;
    while (true) {
        {
            const std::lock_guard lock(peersMutex_);
            auto &peer = peers_[conn->peerUid];
            num = ++peer.num; // UCX counts an endpoint even if creating it fails
            if ((num >= peer.peerNum) || (conn->skippedEps.size() == max_skipped_eps)) {
                break;
            }
        }
        // The peer has closed the counterpart already. Keep this endpoint open, because closing
        // it can break a newer TCP connection of the peer.
        conn->skippedEps.push_back(workers_.front()->connect(addr.data()));
        if (!conn->skippedEps.back()) {
            return NIXL_ERR_BACKEND;
        }
    }

    for (const auto &uw : workers_) {
        std::unique_ptr<nixlUcxEp> ep = uw->connect(addr.data());
        if (!ep) {
            return NIXL_ERR_BACKEND;
        }
        conn->eps.push_back(std::move(ep));
    }

    if (errHandlingMode_ != UCP_ERR_HANDLING_MODE_NONE) {
        if (num > 1) {
            const reconnectMsg msg{workerUid_, num};
            const nixl_status_t status =
                conn->getEp(0)->sendAm(nixl::ucx::am_cb_op_t::RECONNECT,
                                       nixlSerDes::_bytesToString(&msg, sizeof(msg)),
                                       UCP_AM_SEND_FLAG_EAGER);
            if ((status != NIXL_SUCCESS) && (status != NIXL_IN_PROG)) {
                return status;
            }
        }

        const std::lock_guard lock(peersMutex_);
        auto &peer = peers_[conn->peerUid];
        peer.conn = conn;
        markIfStale(peer);
    }

    remoteConnMap.insert({remote_agent, conn});

    return NIXL_SUCCESS;
}

/*
 * UCX pairs the n-th endpoint to a worker with the n-th endpoint of that worker to us, but does
 * not tell the peer when we close ours by force. So a reconnect announces the number of the new
 * connection. A peer that still uses an older one marks it as stale.
 */
ucs_status_t
nixlUcxEngine::reconnectAmCb(void *arg,
                             const void *header,
                             size_t header_length,
                             void *data,
                             size_t length,
                             const ucp_am_recv_param_t *param) {
    reconnectMsg msg;
    NIXL_ASSERT(length == sizeof(msg)) << "length " << length;
    std::memcpy(&msg, data, sizeof(msg));

    auto &engine = *static_cast<nixlUcxEngine *>(arg);
    const std::lock_guard lock(engine.peersMutex_);
    auto &peer = engine.peers_[msg.workerUid];
    peer.peerNum = std::max(peer.peerNum, msg.connNum);
    markIfStale(peer);
    return UCS_OK;
}

void
nixlUcxEngine::markIfStale(const peerConns &peer) {
    if (peer.conn && (peer.num < peer.peerNum)) {
        peer.conn->getEp(0)->markStale();
    }
}

/****************************************
 * Memory management
*****************************************/
nixl_status_t
nixlUcxEngine::registerMem(const nixlBlobDesc &mem,
                           const nixl_mem_t &nixl_mem,
                           nixlBackendMD *&out) {
    out = nullptr;
    try {
        if (requiredDeviceType_) {
            const auto status = nixl::ucx::validateMemoryDescriptor(mem, nixl_mem);
            if (status != NIXL_SUCCESS) {
                return status;
            }
        }
        auto priv = std::make_unique<nixlUcxPrivateMetadata>();
        if (uc->memReg(reinterpret_cast<void *>(mem.addr), mem.len, priv->mem, nixl_mem) != 0) {
            return NIXL_ERR_BACKEND;
        }
        auto rollback = absl::MakeCleanup([&]() noexcept { uc->memDereg(priv->mem); });
        priv->rkeyStr = uc->packRkey(priv->mem);
        if (priv->rkeyStr.empty()) {
            return NIXL_ERR_BACKEND;
        }
        std::move(rollback).Cancel();
        out = priv.release();
        return NIXL_SUCCESS;
    }
    catch (const std::exception &error) {
        NIXL_ERROR << "Memory registration failed: " << error.what();
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t nixlUcxEngine::deregisterMem (nixlBackendMD* meta)
{
    nixlUcxPrivateMetadata *priv = (nixlUcxPrivateMetadata*) meta;
    uc->memDereg(priv->mem);
    delete priv;
    return NIXL_SUCCESS;
}

nixl_status_t nixlUcxEngine::getPublicData (const nixlBackendMD* meta,
                                            std::string &str) const {
    const nixlUcxPrivateMetadata *priv = (nixlUcxPrivateMetadata*) meta;
    str = priv->get();
    return NIXL_SUCCESS;
}

namespace {

[[nodiscard]] std::vector<nixl::ucx::rkey>
makePublicMetadataRkeys(const ucx_connection_ptr_t &conn, const size_t count, const void *buffer) {
    std::vector<nixl::ucx::rkey> result;
    result.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        result.emplace_back(*conn->getEp(i), buffer);
    }
    return result;
}

} // namespace

nixlUcxPublicMetadata::nixlUcxPublicMetadata(const ucx_connection_ptr_t &conn,
                                             std::vector<nixl::ucx::rkey> &&rkeys)
    : nixlBackendMD(false),
      conn(conn),
      rkeys_(std::move(rkeys)) {}

nixl_status_t
nixlUcxEngine::internalMDHelper (const nixl_blob_t &blob,
                                 const std::string &agent,
                                 nixlBackendMD* &output) {
    output = nullptr;
    if (blob.empty()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    try {
        const auto it = remoteConnMap.find(agent);

        if (it == remoteConnMap.end()) {
            // TODO: err: remote connection not found
            return NIXL_ERR_NOT_FOUND;
        }
        for (size_t i = 0; i < workers_.size(); ++i) {
            const nixl_status_t status = it->second->getEp(i)->checkTxState();
            if (status != NIXL_SUCCESS) {
                return status;
            }
        }
        // nixlSerDes::_stringToBytes() was used to "unpack" blob here.
        output = new nixlUcxPublicMetadata(
            it->second, makePublicMetadataRkeys(it->second, workers_.size(), blob.data()));
        return NIXL_SUCCESS;
    }
    catch (const std::exception &e) {
        NIXL_ERROR << e.what();
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t
nixlUcxEngine::loadLocalMD (nixlBackendMD* input,
                            nixlBackendMD* &output)
{
    nixlUcxPrivateMetadata* input_md = (nixlUcxPrivateMetadata*) input;
    return internalMDHelper(input_md->rkeyStr, localAgent, output);
}

// To be cleaned up
nixl_status_t nixlUcxEngine::loadRemoteMD (const nixlBlobDesc &input,
                                           const nixl_mem_t &nixl_mem,
                                           const std::string &remote_agent,
                                           nixlBackendMD* &output)
{
    output = nullptr;
    // Stock UCX registers a zero-length DRAM_SEG and packs a key for it. Rejecting
    // that descriptor here fails the whole metadata import, including real buffers.
    if (requiredDeviceType_) {
        if (!nixl::ucx::validMemoryRange(input.addr, input.len)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (nixl_mem != DRAM_SEG && nixl_mem != VRAM_SEG) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
    }
    return internalMDHelper(input.metaInfo, remote_agent, output);
}

nixl_status_t nixlUcxEngine::unloadMD (nixlBackendMD* input) {

    nixlUcxPublicMetadata *md = (nixlUcxPublicMetadata*) input; //typecast?
    delete md;

    return NIXL_SUCCESS;
}

/****************************************
 * Data movement
*****************************************/

size_t
nixlUcxEngine::getSharedWorkerId(const nixl_opt_b_args_t *opt_args) const noexcept {
    if (opt_args) {
        const std::optional<size_t> worker_id = getWorkerIdFromOptArgs(*opt_args);
        if (worker_id) {
            return *worker_id;
        }
    }

    auto it = tlsSharedWorkerMap().find(this);
    if (it == tlsSharedWorkerMap().end()) {
        const size_t index = sharedWorkerIndex_.fetch_add(1) % getSharedWorkersSize();
        it = tlsSharedWorkerMap().emplace(this, index).first;
        NIXL_DEBUG << "engine " << this << " bound shared worker " << index << " to thread "
                   << std::this_thread::get_id();
    }
    return it->second;
}

std::optional<size_t>
nixlUcxEngine::getWorkerIdFromOptArgs(const nixl_opt_b_args_t &opt_args) const noexcept {
    constexpr std::string_view worker_id_key = "worker_id=";
    size_t pos = opt_args.customParam.find(worker_id_key);
    if (pos == std::string::npos) {
        return std::nullopt;
    }

    try {
        size_t worker_id = std::stoull(opt_args.customParam.substr(pos + worker_id_key.length()));

        if (worker_id >= getSharedWorkersSize()) {
            NIXL_WARN << "Invalid worker_id " << worker_id << " (must be < "
                      << getSharedWorkersSize() << ")";
            return std::nullopt;
        }

        return worker_id;
    }
    catch (const std::exception &e) {
        NIXL_WARN << "Failed to parse worker_id from customParam: " << e.what();
        return std::nullopt;
    }
}

namespace {

[[nodiscard]] std::optional<nixl::trace::TraceContext>
sampledTraceContext(const nixlBackendTraceSink *sink, const nixl_opt_b_args_t *opt_args) noexcept {
    if ((sink == nullptr) || (opt_args == nullptr) || (opt_args->traceContext == nullptr) ||
        !opt_args->traceContext->sampled()) {
        return std::nullopt;
    }
    return *opt_args->traceContext;
}

void
recordPhase(nixlBackendTraceSink *sink,
            nixl_trace_phase_t phase,
            const nixlUcxBackendReqH &handle) noexcept {
    if ((sink != nullptr) && handle.traceContext) {
        sink->recordPhase(phase,
                          {},
                          nixlTime::getUs(),
                          {},
                          &*handle.traceContext,
                          handle.traceRequestId,
                          handle.traceExecution);
    }
}

} // namespace

nixl_status_t nixlUcxEngine::prepXfer (const nixl_xfer_op_t &operation,
                                       const nixl_meta_dlist_t &local,
                                       const nixl_meta_dlist_t &remote,
                                       const std::string &remote_agent,
                                       nixlBackendReqH* &handle,
                                       const nixl_opt_b_args_t* opt_args) const
{
    if (local.descCount() == 0 || remote.descCount() == 0) {
        NIXL_ERROR << "Local or remote descriptor list is empty";
        return NIXL_ERR_INVALID_PARAM;
    }

    const size_t worker_id = getSharedWorkerId(opt_args);
    /* TODO: try to get from a pool first */
    handle = new nixlUcxBackendReqH(getSharedWorker(worker_id).get());

#ifdef HAVE_UCX_SGL_API
    if (sglEnabled_) {
        return prepXferSgl(local, remote, handle);
    }
#endif

    return NIXL_SUCCESS;
}

nixl_status_t nixlUcxEngine::estimateXferCost (const nixl_xfer_op_t &operation,
                                               const nixl_meta_dlist_t &local,
                                               const nixl_meta_dlist_t &remote,
                                               const std::string &remote_agent,
                                               nixlBackendReqH* const &handle,
                                               std::chrono::microseconds &duration,
                                               std::chrono::microseconds &err_margin,
                                               nixl_cost_t &method,
                                               const nixl_opt_args_t* opt_args) const
{
    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    const size_t worker_id = int_handle->getWorkerId();

    if (local.descCount() != remote.descCount()) {
        NIXL_ERROR << "Local (" << local.descCount() << ") and remote (" << remote.descCount()
                   << ") descriptor lists differ in size for cost estimation";
        return NIXL_ERR_MISMATCH;
    }

    duration = std::chrono::microseconds(0);
    err_margin = std::chrono::microseconds(0);

    if (local.descCount() == 0) {
#ifdef HAVE_UCX_SGL_API
        if (sglEnabled_) {
            // A request prepared from an index merge has its blocks only in the SGL
            return int_handle->getSgl()->estimateCost(worker_id, duration, err_margin, method);
        }
#endif
        // Nothing to do, use a default value
        method = nixl_cost_t::ANALYTICAL_BACKEND;
        return NIXL_SUCCESS;
    }

    for (int i = 0; i < local.descCount(); i++) {
        const size_t lsize = local[i].len;
        const size_t rsize = remote[i].len;

        const auto lmd = static_cast<nixlUcxPrivateMetadata *>(local[i].metadataP);
        const auto rmd = static_cast<nixlUcxPublicMetadata *>(remote[i].metadataP);

        NIXL_ASSERT(lmd && rmd) << "No metadata found in descriptor lists at index " << i << " during cost estimation";
        NIXL_ASSERT(lsize == rsize) << "Local size (" << lsize << ") != Remote size (" << rsize
                                    << ") at index " << i << " during cost estimation";

        std::chrono::microseconds msg_duration;
        std::chrono::microseconds msg_err_margin;
        nixl_cost_t msg_method;
        const nixl_status_t ret = rmd->conn->getEp(worker_id)->estimateCost(
            lsize, msg_duration, msg_err_margin, msg_method);
        if (ret != NIXL_SUCCESS) {
            NIXL_ERROR << "Worker failed to estimate cost for segment " << i << " status: " << ret;
            return ret;
        }

        duration += msg_duration;
        err_margin += msg_err_margin;
        method = msg_method;
    }

    return NIXL_SUCCESS;
}

#ifdef HAVE_UCX_SGL_API
nixl_status_t
nixlUcxEngine::prepXferSgl(const nixl_meta_dlist_t &local,
                           const nixl_meta_dlist_t &remote,
                           nixlBackendReqH *handle) const {
    NIXL_ASSERT(local.descCount() == remote.descCount());

    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    int_handle->getSgl().emplace(local, remote, int_handle->getWorkerId());
    return NIXL_SUCCESS;
}

nixlXferPrepResult
nixlUcxEngine::prepXfer(nixl_xfer_op_t operation,
                        const nixlXferDescs &descs,
                        const std::string &remote_agent,
                        nixlBackendReqH *&handle,
                        const nixl_opt_b_args_t *opt_args) const {
    const size_t worker_id = getSharedWorkerId(opt_args);
    auto int_handle = std::make_unique<nixlUcxBackendReqH>(getSharedWorker(worker_id).get());
    auto &sgl = int_handle->getSgl().emplace(descs.maxCount());
    const auto result = sgl.fill(descs, worker_id);
    if (result.status == NIXL_SUCCESS) {
        handle = int_handle.release();
    }
    return result;
}

nixl_status_t
nixlUcxEngine::sendXferSgl(nixl_xfer_op_t operation,
                           nixlBackendReqH *handle,
                           size_t offset,
                           size_t count) const {
    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    const auto &sgl = int_handle->getSgl();
    NIXL_ASSERT(sgl);

    const ucx_connection_ptr_t &conn = sgl->conn();

    auto &ep = conn->getEp(int_handle->getWorkerId());
    int_handle->init(conn, *ep);

    nixlUcxReq req = nullptr;
    nixl_status_t post_ret = ep->checkTxState();
    if (post_ret == NIXL_SUCCESS) {
        post_ret = sgl->post(operation, *ep, req, offset, count);
    }
    if (int_handle->append(post_ret, req) != NIXL_SUCCESS) {
        return post_ret;
    }

    return int_handle->flush();
}
#endif

nixl_status_t
nixlUcxEngine::sendXferRange(const nixl_xfer_op_t &operation,
                             const nixl_meta_dlist_t &local,
                             const nixl_meta_dlist_t &remote,
                             const std::string &remote_agent,
                             nixlBackendReqH *handle,
                             size_t start_idx,
                             size_t end_idx) const {
    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    const size_t worker_id = int_handle->getWorkerId();

    if (operation != NIXL_WRITE && operation != NIXL_READ) {
        return NIXL_ERR_INVALID_PARAM;
    }

#ifdef HAVE_UCX_SGL_API
    if (sglEnabled_) {
        return sendXferSgl(operation, handle, start_idx, end_idx - start_idx);
    }
#endif

    const ucx_connection_ptr_t &conn =
        static_cast<nixlUcxPublicMetadata *>(remote[start_idx].metadataP)->conn;
    auto &ep = conn->getEp(worker_id);
    int_handle->init(conn, *ep);

    nixl_status_t status = ep->checkTxState();
    nixlUcxReq pending_req = nullptr;

    for (size_t i = start_idx; (i < end_idx) && (status == NIXL_SUCCESS); ++i) {
        void *laddr = (void *)local[i].addr;
        size_t lsize = local[i].len;
        uint64_t raddr = static_cast<uint64_t>(remote[i].addr);
        NIXL_ASSERT(lsize == remote[i].len);

        const auto lmd = static_cast<nixlUcxPrivateMetadata *>(local[i].metadataP);
        const auto rmd = static_cast<nixlUcxPublicMetadata *>(remote[i].metadataP);
        NIXL_ASSERT(rmd->conn->getEp(worker_id).get() == ep.get());

        nixlUcxReq req;
        const nixl_status_t ret = operation == NIXL_READ ?
            ep->read(raddr, rmd->getRkey(worker_id), laddr, lmd->mem, lsize, req) :
            ep->write(laddr, lmd->mem, raddr, rmd->getRkey(worker_id), lsize, req);

        if (ret == NIXL_IN_PROG) {
            if (pending_req != nullptr) [[likely]] {
                ucp_request_free(pending_req);
            }
            pending_req = req;
        } else if (ret != NIXL_SUCCESS) {
            status = ret;
            if (pending_req != nullptr) {
                ucp_request_free(pending_req);
                pending_req = nullptr;
            }
        }
    }

    if (status == NIXL_SUCCESS && pending_req) {
        status = NIXL_IN_PROG;
    }

    if (int_handle->append(status, pending_req) != NIXL_SUCCESS) {
        return status;
    }

    /*
     * Flush keeps int_handle non-empty until the operation is actually
     * completed, which can happen after local requests completion.
     */
    return int_handle->flush();
}

nixl_status_t
nixlUcxEngine::postXfer(const nixl_xfer_op_t &operation,
                        const nixl_meta_dlist_t &local,
                        const nixl_meta_dlist_t &remote,
                        const std::string &remote_agent,
                        nixlBackendReqH *&handle,
                        const nixl_opt_b_args_t *opt_args) const {
    const size_t lcnt = local.descCount();
    const size_t rcnt = remote.descCount();
    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    nixl_status_t ret;

    if (lcnt != rcnt) {
        NIXL_ERROR << "Local (" << lcnt << ") and remote (" << rcnt
                   << ") descriptor lists differ in size";
        return NIXL_ERR_INVALID_PARAM;
    }

    int_handle->traceContext = sampledTraceContext(traceSink_, opt_args);
    int_handle->traceRequestId = int_handle->traceContext ? opt_args->traceRequestId : 0;
    int_handle->traceExecution = int_handle->traceContext ? opt_args->traceExecution : 0;
    recordPhase(traceSink_, nixl_trace_phase_t::SUBMIT, *int_handle);

    // TODO: assert that handle is empty/completed, as we can't post request before completion

    // TODO: build the notification lazily, after the data is posted (slightly faster).
    // Revisit with the serdes optimization and UCX memory pool for notifications.
    std::string notif;
    if (opt_args && opt_args->hasNotif) {
        notif = buildNotif(opt_args->notifMsg, nixlBackendPostTrace{traceSink_});
    }
    int_handle->setNotif(std::move(notif));
    int_handle->setCallback(opt_args ? opt_args->callback : nullptr);

    size_t count = lcnt;
#ifdef HAVE_UCX_SGL_API
    if (sglEnabled_) {
        count = int_handle->getSgl()->size();
    }
#endif
    ret = sendXferRange(operation, local, remote, remote_agent, handle, 0, count);
    if (ret == NIXL_SUCCESS) {
        recordPhase(traceSink_, nixl_trace_phase_t::WIRE_SUBMITTED, *int_handle);
        ret = int_handle->hasPendingRequests() ? NIXL_IN_PROG : int_handle->status();
    }

    if (ret < 0) {
        int_handle->setCallback(nullptr);
    }

    return ret;
}

nixl_status_t nixlUcxEngine::checkXfer (nixlBackendReqH* handle) const
{
    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    return int_handle->status();
}

nixl_status_t nixlUcxEngine::releaseReqH(nixlBackendReqH* handle) const
{
    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    int_handle->release();

    /* TODO: return to a pool instead. */
    delete int_handle;

    return NIXL_SUCCESS;
}

unsigned
nixlUcxEngine::progress() {
    // TODO: add listen for connection handling if necessary
    unsigned ret = 0;
    for (const auto &uw : getSharedWorkers()) {
        ret += uw->progress();
    }
    return ret;
}

void
nixlUcxEngine::progressLoop() {
    while (progress() != 0)
        ;
}

/****************************************
 * Notifications
*****************************************/

std::string
nixl::ucx::serializeNotif(const std::string &agent,
                          const std::string &msg,
                          const nixlBackendPostTrace &trace) {
    constexpr size_t notif_overhead = 128;
    nixlSerDes ser_des;

    ser_des.reserve(agent.size() + msg.size() + trace.encodedSize() + notif_overhead);
    ser_des.addStr("name", agent);
    ser_des.addStr("msg", msg);
    nixl::trace::addTraceTags(ser_des, trace);
    return std::move(ser_des).exportMoveStr();
}

nixl::ucx::notifMessage
nixl::ucx::deserializeNotif(const std::string &buffer, nixlBackendTraceSink *sink) {
    nixlSerDes ser_des;
    ser_des.importStr(buffer);

    notifMessage notif;
    notif.agent = ser_des.getStr("name");
    notif.msg = ser_des.getStr("msg");
    nixl::trace::recordNotifReceived(ser_des, sink, notif.agent);
    return notif;
}

std::string
nixlUcxEngine::buildNotif(const std::string &msg, const nixlBackendPostTrace &trace) const {
    // TODO: replace with mpool for performance
    return nixl::ucx::serializeNotif(localAgent, msg, trace);
}

nixl_status_t
nixlUcxEngine::notifSendPriv(const std::string &remote_agent,
                             const std::string &msg,
                             const nixlUcxEp &ep) const {
    const nixl_status_t status = ep.checkTxState();
    if (status != NIXL_SUCCESS) {
        return status;
    }
    return ep.sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR,
                     buildNotif(msg, nixlBackendPostTrace{traceSink_}),
                     UCP_AM_SEND_FLAG_EAGER);
}

ucx_connection_ptr_t
nixlUcxEngine::getConnection(const std::string &remote_agent) const {
    const auto it = remoteConnMap.find(remote_agent);
    return (it != remoteConnMap.end()) ? it->second : nullptr;
}

void
nixlUcxEngine::appendNotif(std::string &&remote_name, std::string &&msg) {
    // In the "no progress thread" case the lock in nixlAgent is sufficient.
    notifList_.emplace_back(std::move(remote_name), std::move(msg));
}

ucs_status_t
nixlUcxEngine::notifAmCb(void *arg, const void *header,
                         size_t header_length, void *data,
                         size_t length,
                         const ucp_am_recv_param_t *param)
{
    std::string ser_str( (char*) data, length);
    nixlUcxEngine* engine = (nixlUcxEngine*) arg;

    // send_am should be forcing EAGER protocol
    NIXL_ASSERT(!(param->recv_attr & UCP_AM_RECV_ATTR_FLAG_RNDV));
    NIXL_ASSERT(header_length == 0) << "header_length " << header_length;

    nixl::ucx::notifMessage notif = nixl::ucx::deserializeNotif(ser_str, engine->traceSink_);

    if (!engine->deliverNotif(notif.agent, notif.msg)) {
        engine->appendNotif(std::move(notif.agent), std::move(notif.msg));
    }
    return UCS_OK;
}

nixl_status_t
nixlUcxEngine::getNotifs(notif_list_t &notif_list) {
    if (!notif_list.empty()) {
        return NIXL_ERR_INVALID_PARAM;
    }

    progressLoop();

    // In the "no progress thread" case the lock in nixlAgent is sufficient.
    notifList_.swap(notif_list);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlUcxEngine::genNotif(const std::string &remote_agent, const std::string &msg) const {
    const auto conn = getConnection(remote_agent);
    if (!conn) {
        return NIXL_ERR_NOT_FOUND;
    }

    const nixlUcxEp &ep = *conn->getEp(getSharedWorkerId());
    const nixl_status_t ret = notifSendPriv(remote_agent, msg, ep);
    if (ret == NIXL_IN_PROG) {
        return NIXL_SUCCESS;
    }
    return ret;
}

nixl_status_t
nixlUcxEngine::prepMemView(const nixl_remote_meta_dlist_t &dlist,
                           nixlMemViewH &mvh,
                           const nixl_opt_b_args_t *opt_args) const {
    if (requiredDeviceType_) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    return prepMemViewImpl(dlist, mvh, opt_args, "remote");
}

nixl_status_t
nixlUcxEngine::prepMemView(const nixl_meta_dlist_t &dlist,
                           nixlMemViewH &mvh,
                           const nixl_opt_b_args_t *opt_args) const {
    if (requiredDeviceType_) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    return prepMemViewImpl(dlist, mvh, opt_args, "local");
}

template<typename DlistT>
nixl_status_t
nixlUcxEngine::prepMemViewImpl(const DlistT &dlist,
                               nixlMemViewH &mvh,
                               const nixl_opt_b_args_t *opt_args,
                               const char *kind) const {
    if (!deviceApiEnabled_) {
        NIXL_ERROR << "Cannot prepare " << kind
                   << " memory view: UCX device API is disabled (device_api=none)";
        return NIXL_ERR_NOT_SUPPORTED;
    }

    nixl::deviceOps *ops = nixl::getDeviceOps();
    if (ops == nullptr) {
        NIXL_ERROR << "No device operations implementation is loaded";
        return NIXL_ERR_NOT_SUPPORTED;
    }

    nixlMemViewH backend_mvh = nullptr;
    const size_t worker_id = getSharedWorkerId(opt_args);
    try {
        backend_mvh = nixl::ucx::createMemList(dlist, *getSharedWorker(worker_id));
    }
    catch (const std::exception &e) {
        NIXL_ERROR << "Failed to prepare " << kind << " memory view: " << e.what();
        return NIXL_ERR_BACKEND;
    }

    // Device code takes the backend handle out of a tagged wrapper: the tag picks the
    // implementation at run time, or checks a mode a caller fixed at compile time.
    const nixl_status_t status =
        nixl::deviceMemViewAllocate(*ops, nixl::gpu::exec_mode_t::UCX_DIRECT, backend_mvh, mvh);
    if (status != NIXL_SUCCESS) {
        nixl::ucx::releaseMemList(backend_mvh);
    }
    return status;
}

void
nixlUcxEngine::releaseMemView(nixlMemViewH mem_view) const {
    if (mem_view == nullptr) {
        return;
    }

    // prepMemView allocated the wrapper through the same process-wide instance.
    nixl::deviceOps &ops = *nixl::getDeviceOps();
    nixlMemViewH backend_mvh = nullptr;
    if (nixl::deviceMemViewGetBackend(ops, mem_view, backend_mvh) != NIXL_SUCCESS) {
        NIXL_ERROR << "Failed to read device memview wrapper for handle " << mem_view;
        nixl::deviceMemViewFree(ops, mem_view);
        return;
    }

    nixl::ucx::releaseMemList(backend_mvh);
    nixl::deviceMemViewFree(ops, mem_view);
}
