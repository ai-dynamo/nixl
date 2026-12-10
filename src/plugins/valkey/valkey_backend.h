/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NIXL_SRC_PLUGINS_VALKEY_VALKEY_BACKEND_H
#define NIXL_SRC_PLUGINS_VALKEY_VALKEY_BACKEND_H

#include "backend/backend_engine.h"
#include "valkey_client.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

inline constexpr const char *VALKEY_PLUGIN_NAME = "VALKEY";
inline constexpr const char *VALKEY_PLUGIN_VERSION = "0.1.0";

class nixlValkeyBackendReqH;

/**
 * Storage backend for Valkey with the valkey-large-object module, through
 * GLIDE. Payloads move by server-initiated RDMA (BLOB.RDMA_SET/GET).
 */
class nixlValkeyEngine : public nixlBackendEngine {
public:
    explicit nixlValkeyEngine(const nixlBackendInitParams *init_params);
    nixlValkeyEngine(const nixlBackendInitParams *init_params, nixl::valkey::client_factory_t open);
    ~nixlValkeyEngine() override;

    // Also the plugin's list (valkey_plugin.cpp).
    static nixl_mem_list_t
    supportedMems() {
        return {DRAM_SEG, OBJ_SEG};
    }

    nixl_mem_list_t
    getSupportedMems() const override {
        return supportedMems();
    }

    nixl_status_t
    registerMem(const nixlBlobDesc &mem, const nixl_mem_t &nixl_mem, nixlBackendMD *&out) override;
    nixl_status_t
    deregisterMem(nixlBackendMD *meta) override;
    nixl_status_t
    queryMem(const nixl_reg_dlist_t &descs, std::vector<nixl_query_resp_t> &resp) const override;

    nixl_status_t
    connect(const std::string &) override {
        return NIXL_SUCCESS;
    }

    nixl_status_t
    disconnect(const std::string &) override {
        return NIXL_SUCCESS;
    }

    nixl_status_t
    unloadMD(nixlBackendMD *) override {
        return NIXL_SUCCESS;
    }

    nixl_status_t
    loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override {
        output = input;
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

private:
    using region = nixl::valkey::region;

    // One descriptor (a whole object), run by a worker.
    struct job {
        nixl_xfer_op_t op;
        uint64_t regionId; // local region holding [addr, addr + len)
        std::string key;
        uintptr_t addr;
        size_t len;
        nixlValkeyBackendReqH *req;
    };

    struct memRegion {
        uintptr_t addr;
        size_t len;
    };

    struct registration {
        region *registered = nullptr;
        nixl::valkey::memoryHold *hold = nullptr;
    };

    // lock guards conn, the registrations, and the active region (0 = idle).
    // The active region and its client stay alive until the transfer call returns.
    // cancelLock also guards conn so the watchdog can cancel without taking lock.
    struct worker {
        std::mutex lock;
        std::mutex cancelLock;
        std::unique_ptr<nixl::valkey::iValkeyClient> conn;
        std::unordered_map<uint64_t, registration> regions;
        // One entry per detached registration, even across overlapping client drops.
        std::multiset<uint64_t> pendingRelease;
        bool parked = false;
        bool connLeaked = false;
        uint64_t active = 0;
        std::condition_variable idle;
        std::atomic<int64_t> deadline{0}; // steady_clock ns; 0 = idle or claimed
    };

    std::string
    objectKey(const nixlBlobDesc &desc) const;

    nixl_status_t
    registerDram(const nixlBlobDesc &mem, nixlBackendMD *&out);
    nixl_status_t
    dropRegistrations(uint64_t id) const;
    void
    recordLeak(uint64_t id) const;
    std::vector<worker *>
    workers() const;

    void
    shutdown();
    void
    workerLoop(size_t idx);
    void
    watchdogLoop();
    nixl_status_t
    runJob(worker &w, const job &j, bool &closed) const;
    nixl_status_t
    regionFor(worker &w, uint64_t id, const memRegion &reg, region *&registered) const;
    void
    finishJob(worker &w, bool closed, nixl_status_t &status) const;
    // lk owns w.lock on entry and return.
    void
    dropConn(worker &w, std::unique_lock<std::mutex> &lk) const;

    const nixlValkeyConfig config_;
    const nixl::valkey::client_factory_t open_;
    mutable std::mutex reconnectMutex_;
    mutable std::chrono::steady_clock::time_point retryAfter_{};

    // One blocking client per worker thread: num_workers is the transfer
    // concurrency.
    std::vector<std::thread> workers_;
    std::thread watchdog_; // cancels transfers past transfer_timeout_ms
    mutable std::mutex queueMutex_;
    mutable std::condition_variable queueCv_;
    mutable std::deque<job> queue_;
    bool stop_ = false;
    bool watchdogStop_ = false; // set only after the workers have joined
    size_t started_ = 0; // workers past open_
    // Filled before any thread starts and freed only with the engine, so the
    // watchdog and registration may hold a pointer after a worker exits.
    std::vector<std::unique_ptr<worker>> workerState_;
    std::condition_variable startCv_;

    mutable std::mutex regMutex_;
    std::unordered_set<uint64_t> registeredObjectIds_;

    // DRAM regions, registered on every worker's client; a worker without one
    // registers on its next transfer. Deregistration waits for active use and for
    // GLIDE to release the memory.
    std::unordered_map<uint64_t, memRegion> liveRegions_;
    mutable std::unordered_set<uint64_t> leakedRegions_;
    uint64_t nextRegion_ = 1;

    // Non-RDMA client for queryMem.
    mutable std::mutex ctrlMutex_;
    std::unique_ptr<nixl::valkey::iValkeyClient> ctrl_;
};

#endif // NIXL_SRC_PLUGINS_VALKEY_VALKEY_BACKEND_H
