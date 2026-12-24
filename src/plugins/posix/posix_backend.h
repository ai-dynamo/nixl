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

#include <atomic>
#include <exception>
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

// An I/O queue and the lock that serializes access to it. A request is bound to one shard for
// its lifetime, and all of its state (including completion callbacks that another thread's poll
// may run) is touched only under that shard's lock.
struct nixlPosixIOQueueShard {
    std::unique_ptr<nixlPosixIOQueue> queue;
    nixlLock lock;

    nixlPosixIOQueueShard(std::unique_ptr<nixlPosixIOQueue> q, nixl_thread_sync_t sync_mode)
        : queue(std::move(q)),
          lock(sync_mode) {}
};

class nixlPosixBackendReqH : public nixlBackendReqH {
public:
    nixlPosixBackendReqH(const nixl_xfer_op_t &operation,
                         const nixl_meta_dlist_t &local,
                         const nixl_meta_dlist_t &remote,
                         nixlPosixIOQueueShard &shard);
    ~nixlPosixBackendReqH() {};

    nixlLock &
    queueLock() const {
        return shard_.lock;
    }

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
    nixlPosixIOQueueShard &shard_; // Queue shard this request is bound to
};

class nixlPosixEngine : public nixlBackendEngine {
private:
    std::string_view io_queue_type_;
    std::vector<std::unique_ptr<nixlPosixIOQueueShard>> io_queues_;
    mutable std::atomic<size_t> next_queue_{0}; // Round-robin shard for the next request
    nixl::PathModeDevIdRegistry path_mode_devids_;

public:
    static nixl_b_params_t
    getPluginParams();

    nixlPosixEngine(const nixlBackendInitParams *init_params);
    virtual ~nixlPosixEngine() = default;

    nixl_mem_list_t
    getSupportedMems() const override {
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
