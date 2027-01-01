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

#include <algorithm>
#include <iostream>
#include <cmath>
#include <errno.h>
#include <fcntl.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include "posix_backend.h"
#include <absl/log/log.h>
#include <absl/strings/str_format.h>
#include "common/backend.h"
#include "common/nixl_log.h"
#include "nixl_types.h"
#include "file/file_utils.h"

namespace {
bool
isValidPrepXferParams(const nixl_xfer_op_t &operation,
                      const nixl_meta_dlist_t &local,
                      const nixl_meta_dlist_t &remote,
                      const std::string &remote_agent,
                      const std::string &local_agent) {
    if (remote_agent != local_agent) {
        NIXL_ERROR << absl::StrFormat(
            "Error: Remote agent must match the requesting agent (%s). Got %s",
            local_agent,
            remote_agent);
        return false;
    }

    if (local.getType() != DRAM_SEG) {
        NIXL_ERROR << absl::StrFormat("Error: Local memory type must be DRAM_SEG, got %d",
                                      local.getType());
        return false;
    }

    if (remote.getType() != FILE_SEG) {
        NIXL_ERROR << absl::StrFormat("Error: Remote memory type must be FILE_SEG, got %d",
                                      remote.getType());
        return false;
    }

    if (local.descCount() != remote.descCount()) {
        NIXL_ERROR << absl::StrFormat(
            "Error: Mismatch in descriptor counts - local: %d, remote: %d",
            local.descCount(),
            remote.descCount());
        return false;
    }

    return true;
}

nixlPosixBackendReqH &
castPosixHandle(nixlBackendReqH *handle) {
    if (!handle) {
        throw nixlPosixBackendReqH::exception("received null handle", NIXL_ERR_INVALID_PARAM);
    }
    return static_cast<nixlPosixBackendReqH &>(*handle);
}

static std::string_view
getIoQueueType(const nixl_b_params_t *custom_params) {
    std::string_view selected;
    const auto select = [&](const char *parameter, std::string_view queue_type) {
        if (!nixl::getBackendParamDefaulted(custom_params, parameter, false)) {
            return;
        }
        if (!selected.empty()) {
            throw std::invalid_argument(
                "POSIX I/O queue parameters use_aio, use_uring, and use_posix_aio are "
                "mutually exclusive");
        }
        selected = queue_type;
    };

    select("use_aio", "AIO");
    select("use_uring", "URING");
    select("use_posix_aio", "POSIXAIO");
    return selected.empty() ? nixlPosixIOQueue::getDefaultIoQueueType() : selected;
}

// Log completion percentage at regular intervals (every log_percent_step percent)
void
logOnPercentStep(unsigned int completed, unsigned int total) {
    constexpr unsigned int default_log_percent_step = 10;
    static_assert(default_log_percent_step >= 1 && default_log_percent_step <= 100,
                  "log_percent_step must be in [1, 100]");
    unsigned int log_percent_step = total < 10 ? 1 : default_log_percent_step;

    if (total == 0) {
        NIXL_ERROR << "Tried to log completion percentage with total == 0";
        return;
    }
    // Only log at each percentage step
    if (completed % (total / log_percent_step) == 0) {
        NIXL_DEBUG << absl::StrFormat("Queue progress: %.1f%% complete",
                                      (completed * 100.0 / total));
    }
}
} // namespace

// -----------------------------------------------------------------------------
// POSIX Backend Request Handle Implementation
// -----------------------------------------------------------------------------

nixlPosixBackendReqH::nixlPosixBackendReqH(const nixl_xfer_op_t &op,
                                           const nixl_meta_dlist_t &loc,
                                           const nixl_meta_dlist_t &rem,
                                           nixlPosixIOQueueShard &shard)
    : operation(op),
      local(loc),
      remote(rem),
      shard_(shard) {
    NIXL_ASSERT(local.descCount());
    NIXL_ASSERT(remote.descCount());
}

void
nixlPosixBackendReqH::ioDone(uint32_t data_size, int error) {
    num_confirmed_ios_++;
    if (error && !transfer_failed_) {
        NIXL_ERROR << "POSIX transfer failed: an io completed short or with an error";
        transfer_failed_ = true;
    }
    logOnPercentStep(num_confirmed_ios_, enqueued_ios_);
}

void
nixlPosixBackendReqH::ioDoneClb(void *ctx, uint32_t data_size, int error) {
    nixlPosixBackendReqH *self = static_cast<nixlPosixBackendReqH *>(ctx);
    self->ioDone(data_size, error);
}

void
nixlPosixBackendReqH::cancelDone() {
    cancels_seen_++;
}

void
nixlPosixBackendReqH::cancelDoneClb(void *ctx) {
    nixlPosixBackendReqH *self = static_cast<nixlPosixBackendReqH *>(ctx);
    self->cancelDone();
}

nixl_status_t
nixlPosixBackendReqH::prepXfer() {
    return NIXL_SUCCESS;
}

unsigned
nixlPosixBackendReqH::requestCancellation() {
    if (cancellation_requested_ || isComplete()) {
        return 0;
    }

    cancellation_requested_ = true;
    cancels_expected_ = shard_.queue->cancel(this, cancelDoneClb);
    return cancels_expected_;
}

nixl_status_t
nixlPosixBackendReqH::queueResult(nixl_status_t queue_result) {
    if (queue_result < 0) {
        transfer_failed_ = true;
    }

    if (transfer_failed_) {
        requestCancellation();
    }
    if (!isComplete()) {
        return NIXL_IN_PROG;
    }
    if (queue_result < 0) {
        return queue_result;
    }
    return transfer_failed_ ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
}

nixl_status_t
nixlPosixBackendReqH::checkXfer() {
    if (isComplete()) {
        return queueResult(NIXL_SUCCESS);
    }

    nixl_status_t status = shard_.queue->poll();
    if (isComplete()) {
        return queueResult(NIXL_SUCCESS);
    }
    if (status < 0) {
        // poll() errors are terminal and queue-wide. Outstanding work may remain.
        return status;
    }

    return queueResult(status);
}

nixl_status_t
nixlPosixBackendReqH::postXfer() {
    if (__builtin_expect(!shard_.queue, 0)) {
        NIXL_ERROR << "POSIX I/O queue is not initialized";
        return NIXL_ERR_BACKEND;
    }
    enqueued_ios_ = 0;
    num_confirmed_ios_ = 0;
    transfer_failed_ = false;
    cancellation_requested_ = false;
    cancels_expected_ = 0;
    cancels_seen_ = 0;

    for (auto [local_it, remote_it] = std::make_pair(local.begin(), remote.begin());
         local_it != local.end() && remote_it != remote.end();
         ++local_it, ++remote_it) {
        int fd = static_cast<nixlPosixFileMD *>(remote_it->metadataP)->file_fd.fd();
        nixl_status_t status = shard_.queue->enqueue(fd,
                                                     reinterpret_cast<void *>(local_it->addr),
                                                     remote_it->len,
                                                     remote_it->addr,
                                                     operation == NIXL_READ,
                                                     ioDoneClb,
                                                     this);

        if (status != NIXL_SUCCESS) {
            // Currently we do not support partial submissions, so it's all or nothing
            NIXL_ERROR << absl::StrFormat("Error preparing I/O operation: %d", status);
            return queueResult(status);
        }
        enqueued_ios_++;
    }

    return queueResult(shard_.queue->post());
}

// -----------------------------------------------------------------------------
// POSIX Engine Implementation
// -----------------------------------------------------------------------------

nixl_b_params_t
nixlPosixEngine::getPluginParams() {
    nixl_b_params_t params = {
        {"ios_pool_size", std::to_string(nixlPosixIOQueue::DEF_IOS_POOL_SIZE)},
        {"kernel_queue_size", std::to_string(nixlPosixIOQueue::DEF_KERNEL_QUEUE_SIZE)},
        {"num_io_queues", "0"}};
#ifdef HAVE_LINUXAIO
    params["use_aio"] = "false";
#endif
#ifdef HAVE_LIBURING
    params["use_uring"] = "false";
#endif
#ifdef HAVE_POSIXAIO
    params["use_posix_aio"] = "false";
#endif
    return params;
}

namespace {
// Default upper bound on the queues of a multi-threaded engine. Each Linux AIO queue reserves
// kernel events against the system-wide fs.aio-max-nr limit.
constexpr uint32_t kDefaultMaxIoQueues = 8;
constexpr uint32_t kMaxIoQueues = 64;

uint32_t
getNumIoQueues(const nixlBackendInitParams *init_params) {
    const uint32_t requested =
        nixl::getBackendParamDefaulted(init_params->customParams, "num_io_queues", 0u);
    // Without concurrent callers (NONE), or with the agent serializing them (STRICT), extra
    // queues add memory and kernel resources without adding parallelism.
    if (init_params->syncMode != nixl_thread_sync_t::NIXL_THREAD_SYNC_RW) {
        if (requested > 1) {
            NIXL_INFO << "POSIX backend: num_io_queues applies only to NIXL_THREAD_SYNC_RW; "
                         "using 1 io queue";
        }
        return 1;
    }
    if (requested == 0) {
        return std::clamp(std::thread::hardware_concurrency(), 1u, kDefaultMaxIoQueues);
    }
    return std::min(requested, kMaxIoQueues);
}
} // namespace

nixlPosixEngine::nixlPosixEngine(const nixlBackendInitParams *init_params)
    : nixlBackendEngine(init_params, nixl_backend_capability_t::LOCAL),
      io_queue_type_(getIoQueueType(init_params->customParams)) {
    if (io_queue_type_.empty()) {
        initErr = true;
        NIXL_ERROR << "Failed to initialize POSIX backend - no supported io queue type found";
        return;
    }

    const uint32_t ios_pool_size =
        nixl::getBackendParamDefaulted(init_params->customParams, "ios_pool_size", 0u);
    const uint32_t kernel_queue_size =
        nixl::getBackendParamDefaulted(init_params->customParams, "kernel_queue_size", 0u);
    const uint32_t num_queues = getNumIoQueues(init_params);

    io_queues_.reserve(num_queues);
    for (uint32_t i = 0; i < num_queues; i++) {
        std::unique_ptr<nixlPosixIOQueue> queue;
        try {
            queue = nixlPosixIOQueue::instantiate(io_queue_type_, ios_pool_size, kernel_queue_size);
        }
        catch (const std::exception &e) {
            if (i == 0) {
                throw;
            }
            // E.g. fs.aio-max-nr exhausted: run with the queues that were created.
            NIXL_WARN << absl::StrFormat(
                "POSIX backend: creating io queue %u of %u failed (%s); using %u io queues",
                i + 1,
                num_queues,
                e.what(),
                i);
            break;
        }
        if (!queue) {
            initErr = true;
            NIXL_ERROR
                << "Failed to initialize POSIX backend - unavailable io queue type requested: "
                << io_queue_type_;
            return;
        }
        io_queues_.push_back(
            std::make_unique<nixlPosixIOQueueShard>(std::move(queue), init_params->syncMode));
    }
    NIXL_INFO << absl::StrFormat(
        "POSIX backend initialized using io queue type: %s (%zu io queues)",
        io_queue_type_,
        io_queues_.size());
}

nixl_status_t
nixlPosixEngine::registerMem(const nixlBlobDesc &mem,
                             const nixl_mem_t &nixl_mem,
                             nixlBackendMD *&out) {
    auto supported_mems = getSupportedMems();
    if (std::find(supported_mems.begin(), supported_mems.end(), nixl_mem) != supported_mems.end()) {
        out = nullptr;
        if (nixl_mem == FILE_SEG) {
            auto resv = path_mode_devids_.reserve(mem.devId, mem.metaInfo);
            if (!resv.ok()) {
                NIXL_ERROR << "POSIX path-mode requires a unique devId per file (devId="
                           << mem.devId << " already registered)";
                return NIXL_ERR_INVALID_PARAM;
            }
            try {
                out = new nixlPosixFileMD(mem.devId, mem.metaInfo);
            }
            catch (const std::system_error &e) {
                NIXL_ERROR << "POSIX path-mode open failed: " << e.what();
                return NIXL_ERR_BACKEND;
            }
            resv.commit();
        }
        return NIXL_SUCCESS;
    }

    return NIXL_ERR_NOT_SUPPORTED;
}

nixl_status_t
nixlPosixEngine::deregisterMem(nixlBackendMD *meta) {
    // non-null meta is always a file MD. Release the path-mode reservation (path() empty in
    // fd-mode)
    if (meta) {
        auto *file_md = static_cast<nixlPosixFileMD *>(meta);
        if (!file_md->file_fd.path().empty()) {
            path_mode_devids_.release(file_md->devId);
        }
    }
    delete meta;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlPosixEngine::prepXfer(const nixl_xfer_op_t &operation,
                          const nixl_meta_dlist_t &local,
                          const nixl_meta_dlist_t &remote,
                          const std::string &remote_agent,
                          nixlBackendReqH *&handle,
                          const nixl_opt_b_args_t *opt_args) const {
    if (!isValidPrepXferParams(operation, local, remote, remote_agent, localAgent)) {
        return NIXL_ERR_INVALID_PARAM;
    }

    try {
        // Round-robin: concurrent requests land on different queues regardless of how the
        // caller allocates or reuses handles.
        auto &shard =
            *io_queues_[next_queue_.fetch_add(1, std::memory_order_relaxed) % io_queues_.size()];
        auto posix_handle = std::make_unique<nixlPosixBackendReqH>(operation, local, remote, shard);
        NIXL_LOCK_GUARD(shard.lock);
        nixl_status_t status = posix_handle->prepXfer();
        if (status != NIXL_SUCCESS) {
            return status;
        }

        handle = posix_handle.release();
        return NIXL_SUCCESS;
    }
    catch (const nixlPosixBackendReqH::exception &e) {
        NIXL_ERROR << absl::StrFormat("Error: %s", e.what());
        return e.code();
    }
    catch (const std::exception &e) {
        NIXL_ERROR << absl::StrFormat("Unexpected error: %s", e.what());
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t
nixlPosixEngine::postXfer(const nixl_xfer_op_t &operation,
                          const nixl_meta_dlist_t &local,
                          const nixl_meta_dlist_t &remote,
                          const std::string &remote_agent,
                          nixlBackendReqH *&handle,
                          const nixl_opt_b_args_t *opt_args) const {
    try {
        auto &posix_handle = castPosixHandle(handle);
        NIXL_LOCK_GUARD(posix_handle.queueLock());
        nixl_status_t status = posix_handle.postXfer();
        if (status != NIXL_IN_PROG) {
            NIXL_ERROR << "Error in submitting queue";
        }
        return status;
    }
    catch (const nixlPosixBackendReqH::exception &e) {
        NIXL_ERROR << e.what();
        return e.code();
    }
    return NIXL_ERR_BACKEND;
}

nixl_status_t
nixlPosixEngine::checkXfer(nixlBackendReqH *handle) const {
    try {
        auto &posix_handle = castPosixHandle(handle);
        NIXL_LOCK_GUARD(posix_handle.queueLock());
        return posix_handle.checkXfer();
    }
    catch (const nixlPosixBackendReqH::exception &e) {
        NIXL_ERROR << e.what();
        return e.code();
    }
    return NIXL_ERR_BACKEND;
}

// A request with outstanding I/O is refused rather than freed: queue entries reference it
// as their completion callback context. The refusal requests cancellation of the remaining
// I/O, and the caller polls the request to completion before retrying the release.
nixl_status_t
nixlPosixEngine::releaseReqH(nixlBackendReqH *handle) const {
    try {
        auto &posix_handle = castPosixHandle(handle);
        NIXL_LOCK_GUARD(posix_handle.queueLock());
        if (!posix_handle.isComplete()) {
            posix_handle.requestCancellation();
            NIXL_DEBUG << "POSIX request has outstanding completions; "
                          "cancellation requested, not releasing";
            return NIXL_ERR_REPOST_ACTIVE;
        }
        delete handle;
        return NIXL_SUCCESS;
    }
    catch (const nixlPosixBackendReqH::exception &e) {
        NIXL_ERROR << e.what();
        return e.code();
    }
}

nixl_status_t
nixlPosixEngine::queryMem(const nixl_reg_dlist_t &descs,
                          std::vector<nixl_query_resp_t> &resp) const {
    resp = nixl::queryFileInfoFromDescList(descs);
    return NIXL_SUCCESS;
}
