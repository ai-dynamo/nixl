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

#ifndef NIXL_SRC_PLUGINS_POSIX_POSIX_BACKEND_H
#define NIXL_SRC_PLUGINS_POSIX_POSIX_BACKEND_H

#include <exception>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend_engine.h"
#include "file/file_path_mode.h"
#include "io_queue.h"
#include "sync.h"

// POSIX reuses the shared owned-fd base (path-mode devId stored for dereg).
using nixlPosixFileMD = nixlFilePathMD;

// Memory registered for I/O through a dma-buf that the application exported. The
// registration starts @p offset bytes into the dma-buf. Owns @p fd, a duplicate of the
// application's.
class nixlPosixDmabufMD : public nixlBackendMD {
public:
    nixlPosixDmabufMD(uintptr_t addr, int fd, uint64_t offset)
        : nixlBackendMD(true /*isPrivate*/),
          addr_(addr),
          fd_(fd),
          offset_(offset) {}

    ~nixlPosixDmabufMD() override;

    nixlPosixDmabufMD(const nixlPosixDmabufMD &) = delete;
    nixlPosixDmabufMD &
    operator=(const nixlPosixDmabufMD &) = delete;

    int
    fd() const {
        return fd_;
    }

    // Where @p addr, an address within the registration, is in the dma-buf.
    uint64_t
    dmabufOffset(uintptr_t addr) const {
        return offset_ + (addr - addr_);
    }

private:
    const uintptr_t addr_;
    const int fd_;
    const uint64_t offset_;
};

// A dma-buf mapped for I/O on one file. Requests share the mapping and keep it alive.
class nixlPosixDmabufBinding {
public:
    nixlPosixDmabufBinding(nixlPosixIOQueue &io_queue, uint32_t buf_index)
        : io_queue_(io_queue),
          buf_index_(buf_index) {}

    ~nixlPosixDmabufBinding() {
        io_queue_.unregisterDmabuf(buf_index_);
    }

    nixlPosixDmabufBinding(const nixlPosixDmabufBinding &) = delete;
    nixlPosixDmabufBinding &
    operator=(const nixlPosixDmabufBinding &) = delete;

    uint32_t
    bufIndex() const {
        return buf_index_;
    }

private:
    nixlPosixIOQueue &io_queue_;
    const uint32_t buf_index_;
};

using nixlPosixDmabufBindingPtr = std::shared_ptr<nixlPosixDmabufBinding>;

class nixlPosixBackendReqH : public nixlBackendReqH {
public:
    // @p dmabuf_bindings has one entry per descriptor if the local memory is device memory,
    // and is empty otherwise.
    nixlPosixBackendReqH(const nixl_xfer_op_t &operation,
                         const nixl_meta_dlist_t &local,
                         const nixl_meta_dlist_t &remote,
                         std::unique_ptr<nixlPosixIOQueue> &io_queue,
                         std::vector<nixlPosixDmabufBindingPtr> dmabuf_bindings = {});
    ~nixlPosixBackendReqH() {};

    nixl_status_t
    postXfer();
    nixl_status_t
    prepXfer();
    nixl_status_t
    checkXfer();

    // True once every completion (confirmed I/Os and expected cancellations) has been reaped.
    bool
    isComplete() const {
        return num_confirmed_ios_ == enqueued_ios_ && cancels_expected_ == cancels_seen_;
    }

    // Best-effort abort of outstanding I/O. Queued entries fail synchronously; in-flight
    // ones get async cancels that isComplete() waits for. Idempotent, and a no-op on a
    // complete request. Returns the number of async cancellations requested.
    unsigned
    requestCancellation();

    // Exception classes
    class exception : public std::exception {
    private:
        const nixl_status_t code_;

    public:
        exception(const std::string &msg, nixl_status_t code) : std::exception(), code_(code) {}

        nixl_status_t
        code() const noexcept {
            return code_;
        }
    };

private:
    void
    ioDone(uint32_t data_size, int error);
    static void
    ioDoneClb(void *ctx, uint32_t data_size, int error);
    void
    cancelDone();
    static void
    cancelDoneClb(void *ctx);
    nixl_status_t
    queueResult(nixl_status_t queue_result);

    const nixl_xfer_op_t &operation; // The transfer operation (read/write)
    const nixl_meta_dlist_t &local; // Local memory descriptor list
    const nixl_meta_dlist_t &remote; // Remote memory descriptor list
    int enqueued_ios_ = 0; // Number of accepted IOs
    int num_confirmed_ios_ = 0; // Number of confirmed IOs
    bool transfer_failed_ = false; // Set if any io of the current transfer failed
    bool cancellation_requested_ = false; // Set when cancellation begins for this transfer
    unsigned cancels_expected_ = 0; // Cancellations expected for this request
    unsigned cancels_seen_ = 0; // Cancellations completed for this request
    std::unique_ptr<nixlPosixIOQueue> &io_queue_; // Async I/O queue instance
    const std::vector<nixlPosixDmabufBindingPtr> dmabuf_bindings_;
};

class nixlPosixEngine : public nixlBackendEngine {
private:
    std::string_view io_queue_type_;
    mutable std::unique_ptr<nixlPosixIOQueue> io_queue_;
    mutable nixlLock io_queue_lock_;
    nixl::PathModeDevIdRegistry path_mode_devids_;
    bool dmabuf_enabled_ = false;
    // Keyed by the memory and the file registration. Declared after io_queue_, which the
    // bindings refer to.
    using dmabuf_binding_key_t = std::pair<const nixlBackendMD *, const nixlBackendMD *>;
    mutable std::map<dmabuf_binding_key_t, nixlPosixDmabufBindingPtr> dmabuf_bindings_;

    nixl_status_t
    getDmabufBinding(const nixlPosixDmabufMD &mem_md,
                     const nixlPosixFileMD &file_md,
                     nixlPosixDmabufBindingPtr &binding) const;
    bool
    evictIdleDmabufBindings() const;
    nixl_status_t
    registerDmabuf(const nixlBlobDesc &mem, nixlBackendMD *&out) const;

public:
    static nixl_b_params_t
    getPluginParams();

    // What a backend can support. VRAM_SEG is there if the build has io_uring, a backend
    // only takes it if created with uring_dmabuf.
    static nixl_mem_list_t
    getPluginMems();

    nixlPosixEngine(const nixlBackendInitParams *init_params);
    virtual ~nixlPosixEngine() = default;

    nixl_mem_list_t
    getSupportedMems() const override {
        if (dmabuf_enabled_) {
            return {FILE_SEG, DRAM_SEG, VRAM_SEG};
        }
        return {FILE_SEG, DRAM_SEG};
    }

    nixl_status_t
    registerMem(const nixlBlobDesc &mem, const nixl_mem_t &nixl_mem, nixlBackendMD *&out) override;

    nixl_status_t
    deregisterMem(nixlBackendMD *meta) override;

    nixl_status_t
    connect(const std::string &remote_agent) override {
        return NIXL_SUCCESS;
    }

    nixl_status_t
    disconnect(const std::string &remote_agent) override {
        return NIXL_SUCCESS;
    }

    nixl_status_t
    unloadMD(nixlBackendMD *input) override {
        return NIXL_SUCCESS;
    }

    nixl_status_t
    prepXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;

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

    nixl_status_t
    queryMem(const nixl_reg_dlist_t &descs, std::vector<nixl_query_resp_t> &resp) const override;

    nixl_status_t
    loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override {
        output = input;
        return NIXL_SUCCESS;
    }
};

#endif
