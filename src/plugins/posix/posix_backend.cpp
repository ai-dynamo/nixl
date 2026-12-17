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

#include <charconv>
#include <iostream>
#include <cmath>
#include <errno.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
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
                      const std::string &local_agent,
                      bool dmabuf_enabled) {
    if (remote_agent != local_agent) {
        NIXL_ERROR << absl::StrFormat(
            "Error: Remote agent must match the requesting agent (%s). Got %s",
            local_agent,
            remote_agent);
        return false;
    }

    if (local.getType() != DRAM_SEG && !(dmabuf_enabled && local.getType() == VRAM_SEG)) {
        NIXL_ERROR << absl::StrFormat("Error: Local memory type must be DRAM_SEG%s, got %d",
                                      dmabuf_enabled ? " or VRAM_SEG" : "",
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

// What metaInfo says of a VRAM_SEG: "dmabuf:<fd>[:<offset>]", both in decimal.
constexpr std::string_view dmabuf_meta_prefix = "dmabuf:";

bool
parseNumber(std::string_view text, uint64_t &value) {
    const char *end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, value);
    return !text.empty() && ec == std::errc() && ptr == end;
}

bool
parseDmabufMeta(std::string_view meta, int &fd, uint64_t &offset) {
    if (meta.substr(0, dmabuf_meta_prefix.size()) != dmabuf_meta_prefix) {
        return false;
    }
    meta.remove_prefix(dmabuf_meta_prefix.size());

    const size_t colon = meta.find(':');
    uint64_t fd_value = 0;
    if (!parseNumber(meta.substr(0, colon), fd_value) ||
        fd_value > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    fd = static_cast<int>(fd_value);
    offset = 0;
    return colon == std::string_view::npos || parseNumber(meta.substr(colon + 1), offset);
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
    if (selected.empty() && nixl::getBackendParamDefaulted(custom_params, "uring_dmabuf", false)) {
        return "URING";
    }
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
                                           std::unique_ptr<nixlPosixIOQueue> &io_queue,
                                           std::vector<nixlPosixDmabufBindingPtr> dmabuf_bindings)
    : operation(op),
      local(loc),
      remote(rem),
      io_queue_(io_queue),
      dmabuf_bindings_(std::move(dmabuf_bindings)) {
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
    cancels_expected_ = io_queue_->cancel(this, cancelDoneClb);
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

    nixl_status_t status = io_queue_->poll();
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
    if (__builtin_expect(!io_queue_, 0)) {
        NIXL_ERROR << "POSIX I/O queue is not initialized";
        return NIXL_ERR_BACKEND;
    }
    enqueued_ios_ = 0;
    num_confirmed_ios_ = 0;
    transfer_failed_ = false;
    cancellation_requested_ = false;
    cancels_expected_ = 0;
    cancels_seen_ = 0;

    size_t desc_idx = 0;
    for (auto [local_it, remote_it] = std::make_pair(local.begin(), remote.begin());
         local_it != local.end() && remote_it != remote.end();
         ++local_it, ++remote_it, ++desc_idx) {
        int fd = static_cast<nixlPosixFileMD *>(remote_it->metadataP)->file_fd.fd();
        nixl_status_t status;
        if (dmabuf_bindings_.empty()) {
            status = io_queue_->enqueue(fd,
                                        reinterpret_cast<void *>(local_it->addr),
                                        remote_it->len,
                                        remote_it->addr,
                                        operation == NIXL_READ,
                                        ioDoneClb,
                                        this);
        } else {
            auto *mem_md = static_cast<nixlPosixDmabufMD *>(local_it->metadataP);
            status = io_queue_->enqueueDmabuf(fd,
                                              dmabuf_bindings_[desc_idx]->bufIndex(),
                                              mem_md->dmabufOffset(local_it->addr),
                                              remote_it->len,
                                              remote_it->addr,
                                              operation == NIXL_READ,
                                              ioDoneClb,
                                              this);
        }

        if (status != NIXL_SUCCESS) {
            // Currently we do not support partial submissions, so it's all or nothing
            NIXL_ERROR << absl::StrFormat("Error preparing I/O operation: %d", status);
            return queueResult(status);
        }
        enqueued_ios_++;
    }

    return queueResult(io_queue_->post());
}

// -----------------------------------------------------------------------------
// POSIX Engine Implementation
// -----------------------------------------------------------------------------

nixl_b_params_t
nixlPosixEngine::getPluginParams() {
    nixl_b_params_t params = {
        {"ios_pool_size", std::to_string(nixlPosixIOQueue::DEF_IOS_POOL_SIZE)},
        {"kernel_queue_size", std::to_string(nixlPosixIOQueue::DEF_KERNEL_QUEUE_SIZE)}};
#ifdef HAVE_LINUXAIO
    params["use_aio"] = "false";
#endif
#ifdef HAVE_LIBURING
    params["use_uring"] = "false";
    params["uring_dmabuf"] = "false";
#endif
#ifdef HAVE_POSIXAIO
    params["use_posix_aio"] = "false";
#endif
    return params;
}

nixl_mem_list_t
nixlPosixEngine::getPluginMems() {
    nixl_mem_list_t mems = {DRAM_SEG, FILE_SEG};
#ifdef HAVE_LIBURING
    mems.push_back(VRAM_SEG);
#endif
    return mems;
}

nixlPosixEngine::nixlPosixEngine(const nixlBackendInitParams *init_params)
    : nixlBackendEngine(init_params, nixl_backend_capability_t::LOCAL),
      io_queue_type_(getIoQueueType(init_params->customParams)),
      io_queue_(nixlPosixIOQueue::instantiate(
          io_queue_type_,
          nixl::getBackendParamDefaulted(init_params->customParams, "ios_pool_size", 0u),
          nixl::getBackendParamDefaulted(init_params->customParams, "kernel_queue_size", 0u))),
      io_queue_lock_(init_params->syncMode) {
    if (io_queue_type_.empty()) {
        initErr = true;
        NIXL_ERROR << "Failed to initialize POSIX backend - no supported io queue type found";
        return;
    }
    if (!io_queue_) {
        initErr = true;
        NIXL_ERROR << "Failed to initialize POSIX backend - unavailable io queue type requested: "
                   << io_queue_type_;
        return;
    }
    if (nixl::getBackendParamDefaulted(init_params->customParams, "uring_dmabuf", false)) {
        const char *reason = nullptr;
        if (io_queue_type_ != "URING") {
            reason = "it needs the io_uring queue";
        } else if (!io_queue_->supportsDmabuf()) {
            reason = "the kernel has no dma-buf registered buffers (Linux 7.4 or later)";
        }
        if (reason) {
            initErr = true;
            NIXL_ERROR << "Failed to initialize POSIX backend - uring_dmabuf requested but "
                       << reason;
            return;
        }
        dmabuf_enabled_ = true;
    }
    NIXL_INFO << absl::StrFormat("POSIX backend initialized using io queue type: %s%s",
                                 io_queue_type_,
                                 dmabuf_enabled_ ? ", with dma-buf I/O for VRAM_SEG" : "");
}

nixlPosixDmabufMD::~nixlPosixDmabufMD() {
    close(fd_);
}

bool
nixlPosixEngine::evictIdleDmabufBindings() const {
    bool evicted = false;
    for (auto it = dmabuf_bindings_.begin(); it != dmabuf_bindings_.end();) {
        if (it->second.use_count() == 1) {
            it = dmabuf_bindings_.erase(it);
            evicted = true;
        } else {
            ++it;
        }
    }
    return evicted;
}

nixl_status_t
nixlPosixEngine::getDmabufBinding(const nixlPosixDmabufMD &mem_md,
                                  const nixlPosixFileMD &file_md,
                                  nixlPosixDmabufBindingPtr &binding) const {
    const dmabuf_binding_key_t key(&mem_md, &file_md);
    if (auto it = dmabuf_bindings_.find(key); it != dmabuf_bindings_.end()) {
        binding = it->second;
        return NIXL_SUCCESS;
    }

    const int fd = file_md.file_fd.fd();
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || !(flags & O_DIRECT)) {
        NIXL_ERROR << "I/O to VRAM_SEG needs a file opened with O_DIRECT (fd=" << fd << ")";
        return NIXL_ERR_INVALID_PARAM;
    }

    uint32_t buf_index = 0;
    nixl_status_t status = io_queue_->registerDmabuf(mem_md.fd(), fd, buf_index);
    if (status == NIXL_ERR_NOT_ALLOWED && evictIdleDmabufBindings()) {
        status = io_queue_->registerDmabuf(mem_md.fd(), fd, buf_index);
    }
    if (status != NIXL_SUCCESS) {
        if (status == NIXL_ERR_NOT_ALLOWED) {
            NIXL_ERROR << "Too many VRAM_SEG and file pairs are in use by transfer requests";
        }
        return status;
    }

    binding = std::make_shared<nixlPosixDmabufBinding>(*io_queue_, buf_index);
    dmabuf_bindings_.emplace(key, binding);
    return NIXL_SUCCESS;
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
        if (nixl_mem == VRAM_SEG) {
            return registerDmabuf(mem, out);
        }
        return NIXL_SUCCESS;
    }

    return NIXL_ERR_NOT_SUPPORTED;
}

// The application exports the memory as a dma-buf and says where the registration is in
// it. The backend does not export device memory itself, which would tie it to one vendor's
// runtime.
nixl_status_t
nixlPosixEngine::registerDmabuf(const nixlBlobDesc &mem, nixlBackendMD *&out) const {
    int fd = -1;
    uint64_t offset = 0;
    if (!parseDmabufMeta(mem.metaInfo, fd, offset)) {
        NIXL_ERROR << "POSIX takes VRAM_SEG as a dma-buf: metaInfo has to be \""
                   << dmabuf_meta_prefix << "<fd>[:<offset>]\", got \"" << mem.metaInfo << "\"";
        return NIXL_ERR_INVALID_PARAM;
    }

    // A dma-buf gives its size to lseek(), and has no file position to disturb.
    const off_t size = lseek(fd, 0, SEEK_END);
    if (size < 0) {
        NIXL_ERROR << "fd " << fd << " of a VRAM_SEG is not a dma-buf: " << nixl_strerror(errno);
        return NIXL_ERR_INVALID_PARAM;
    }
    if (offset > static_cast<uint64_t>(size) || mem.len > static_cast<uint64_t>(size) - offset) {
        NIXL_ERROR << "VRAM_SEG of " << mem.len << " bytes at offset " << offset
                   << " does not fit the dma-buf of " << size << " bytes (fd " << fd << ")";
        return NIXL_ERR_INVALID_PARAM;
    }

    // The registration outlives what the application does with its descriptor.
    const int own_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (own_fd < 0) {
        NIXL_ERROR << "Failed to duplicate dma-buf fd " << fd << ": " << nixl_strerror(errno);
        return NIXL_ERR_BACKEND;
    }

    out = new nixlPosixDmabufMD(mem.addr, own_fd, offset);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlPosixEngine::deregisterMem(nixlBackendMD *meta) {
    if (!meta) {
        return NIXL_SUCCESS;
    }

    if (dmabuf_enabled_) {
        // Requests that still use a mapping keep it alive until they are released.
        NIXL_LOCK_GUARD(io_queue_lock_);
        for (auto it = dmabuf_bindings_.begin(); it != dmabuf_bindings_.end();) {
            if (it->first.first == meta || it->first.second == meta) {
                it = dmabuf_bindings_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Anything but device memory is a file MD. Release the path-mode reservation (path()
    // empty in fd-mode)
    if (auto *file_md = dynamic_cast<nixlPosixFileMD *>(meta)) {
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
    if (!isValidPrepXferParams(
            operation, local, remote, remote_agent, localAgent, dmabuf_enabled_)) {
        return NIXL_ERR_INVALID_PARAM;
    }

    try {
        // Taken first: dropping a dma-buf binding, as a failure below does, needs the queue.
        NIXL_LOCK_GUARD(io_queue_lock_);
        std::vector<nixlPosixDmabufBindingPtr> dmabuf_bindings;
        if (local.getType() == VRAM_SEG) {
            dmabuf_bindings.resize(local.descCount());
            for (int i = 0; i < local.descCount(); i++) {
                nixl_status_t status =
                    getDmabufBinding(*static_cast<nixlPosixDmabufMD *>(local[i].metadataP),
                                     *static_cast<nixlPosixFileMD *>(remote[i].metadataP),
                                     dmabuf_bindings[i]);
                if (status != NIXL_SUCCESS) {
                    return status;
                }
            }
        }

        auto posix_handle = std::make_unique<nixlPosixBackendReqH>(
            operation, local, remote, io_queue_, std::move(dmabuf_bindings));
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
        NIXL_LOCK_GUARD(io_queue_lock_);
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
        NIXL_LOCK_GUARD(io_queue_lock_);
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
        NIXL_LOCK_GUARD(io_queue_lock_);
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
