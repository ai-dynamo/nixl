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

// Same model as the OBJ backend: an OBJ_SEG descriptor is a Valkey key
// (metaInfo, or devId), NIXL_WRITE is BLOB.RDMA_SET, NIXL_READ is
// BLOB.RDMA_GET, queryMem is BLOB.INFO LEN. A descriptor must cover the whole
// object: BLOB has no range commands.
//
// Every DRAM region is registered with each worker's GLIDE client at
// registerMem and a transfer passes its window of that region.

#include "valkey_backend.h"

#include "common/nixl_log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <utility>

class nixlValkeyBackendReqH : public nixlBackendReqH {
public:
    std::atomic<int> pending{0};
    std::atomic<int> status{NIXL_SUCCESS};

    void
    fail(nixl_status_t st) {
        int expected = NIXL_SUCCESS;
        status.compare_exchange_strong(expected, st);
    }
};

class nixlValkeyMetadata : public nixlBackendMD {
public:
    nixlValkeyMetadata(nixl_mem_t nixl_mem,
                       uint64_t registration_id,
                       uintptr_t addr,
                       size_t len,
                       std::string key)
        : nixlBackendMD(true),
          mem(nixl_mem),
          registrationId(registration_id),
          addr(addr),
          len(len),
          key(std::move(key)) {}

    nixl_mem_t mem;
    uint64_t registrationId;
    uintptr_t addr;
    size_t len;
    std::string key;
};

namespace {

int64_t
nowNanos() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

template<typename T, typename Fn>
size_t
inParallel(const std::vector<T *> &items, Fn fn) {
    std::vector<std::thread> threads;
    try {
        threads.reserve(items.size());
        for (T *item : items) {
            threads.emplace_back([&fn, item] { fn(*item); });
        }
    }
    catch (const std::exception &) {
        // Join what started before reporting the failure.
    }
    for (auto &t : threads) {
        t.join();
    }
    if (threads.size() != items.size()) {
        NIXL_ERROR << "VALKEY: could not start all registration threads";
    }
    return threads.size();
}

nixl::valkey::client_factory_t
glideFactory() {
    if (!nixl::valkey::rdmaUsable()) {
        NIXL_ERROR << "VALKEY: GLIDE RDMA unavailable (built without the rdma feature, or "
                      "libfabric not loadable)";
        return {};
    }
    return nixl::valkey::openGlide;
}

} // namespace

nixlValkeyEngine::nixlValkeyEngine(const nixlBackendInitParams *init_params)
    : nixlValkeyEngine(init_params, glideFactory()) {}

nixlValkeyEngine::nixlValkeyEngine(const nixlBackendInitParams *init_params,
                                   nixl::valkey::client_factory_t open)
    : nixlBackendEngine(init_params, nixl_backend_capability_t::LOCAL),
      config_(nixlValkeyConfig::fromBackendParams(init_params->customParams)),
      open_(std::move(open)) {

    // A wrong address or a server without the module fails here.
    try {
        ctrl_ = open_ ? open_(config_, false) : nullptr;
        if (!ctrl_ ||
            ctrl_->blobLen(config_.keyPrefix + "nixl-valkey-probe") == nixl::valkey::BLOB_ERROR) {
            initErr = true;
            return;
        }
    }
    catch (...) {
        initErr = true;
        return;
    }

    // Every worker opens its fabric session before the backend is usable.
    for (int i = 0; i < config_.numWorkers; i++) {
        workerState_.push_back(std::make_unique<worker>());
    }
    try {
        workers_.reserve(workerState_.size());
        for (size_t i = 0; i < workerState_.size(); ++i) {
            workers_.emplace_back(&nixlValkeyEngine::workerLoop, this, i);
        }
        {
            std::unique_lock<std::mutex> lk(queueMutex_);
            startCv_.wait(lk, [&] { return started_ == workerState_.size(); });
            initErr = std::any_of(workerState_.begin(),
                                  workerState_.end(),
                                  [](const std::unique_ptr<worker> &w) { return !w->conn; });
        }
        if (initErr) {
            return;
        }
        if (config_.transferTimeoutMs > 0) {
            watchdog_ = std::thread(&nixlValkeyEngine::watchdogLoop, this);
        }
        NIXL_INFO << "VALKEY: backend " << config_.host << ":" << config_.port
                  << " rdma_provider=" << config_.rdmaProvider << " workers=" << config_.numWorkers;
    }
    catch (...) {
        shutdown();
        throw;
    }
}

nixlValkeyEngine::~nixlValkeyEngine() {
    shutdown();
}

void
nixlValkeyEngine::shutdown() {
    {
        std::lock_guard<std::mutex> lk(queueMutex_);
        stop_ = true;
    }
    queueCv_.notify_all();
    // The watchdog outlives the workers so it can still cancel a transfer that
    // stalls while they drain the queue.
    for (auto &t : workers_) {
        t.join();
    }
    {
        std::lock_guard<std::mutex> lk(queueMutex_);
        watchdogStop_ = true;
    }
    queueCv_.notify_all();
    if (watchdog_.joinable()) {
        watchdog_.join();
    }
    if (ctrl_) {
        ctrl_->close();
    }
}

std::string
nixlValkeyEngine::objectKey(const nixlBlobDesc &desc) const {
    return config_.keyPrefix + (desc.metaInfo.empty() ? std::to_string(desc.devId) : desc.metaInfo);
}

// ---- registration ----------------------------------------------------------

nixl_status_t
nixlValkeyEngine::registerMem(const nixlBlobDesc &mem,
                              const nixl_mem_t &nixl_mem,
                              nixlBackendMD *&out) {
    out = nullptr;
    if (nixl_mem == OBJ_SEG) {
        auto md =
            std::make_unique<nixlValkeyMetadata>(OBJ_SEG, mem.devId, 0, mem.len, objectKey(mem));
        std::lock_guard<std::mutex> lk(regMutex_);
        if (!registeredObjectIds_.insert(mem.devId).second) {
            NIXL_ERROR << "VALKEY: object devId " << mem.devId << " is already registered";
            return NIXL_ERR_INVALID_PARAM;
        }
        out = md.release();
        return NIXL_SUCCESS;
    }
    if (nixl_mem == DRAM_SEG) {
        if (mem.len == 0) {
            return NIXL_ERR_INVALID_PARAM;
        }
        return registerDram(mem, out);
    }
    return NIXL_ERR_NOT_SUPPORTED;
}

// Every worker's client registers the region now, in parallel; any failure
// rolls back.
nixl_status_t
nixlValkeyEngine::registerDram(const nixlBlobDesc &mem, nixlBackendMD *&out) {
    const memRegion reg = {mem.addr, mem.len};
    uint64_t id;
    {
        std::lock_guard<std::mutex> lk(regMutex_);
        id = nextRegion_++;
    }
    auto md = std::make_unique<nixlValkeyMetadata>(DRAM_SEG, id, reg.addr, reg.len, "");
    std::atomic<bool> failed{false};
    const auto ws = workers();
    const auto count = inParallel(ws, [&](worker &w) {
        try {
            std::lock_guard<std::mutex> lk(w.lock);
            region *registered;
            if (w.conn && regionFor(w, id, reg, registered) != NIXL_SUCCESS) {
                failed = true;
            }
        }
        catch (...) {
            failed = true;
        }
    });
    if (count != ws.size() || failed) {
        dropRegistrations(id);
        return NIXL_ERR_BACKEND;
    }
    try {
        std::lock_guard<std::mutex> lk(regMutex_);
        liveRegions_.emplace(id, reg);
    }
    catch (...) {
        dropRegistrations(id);
        return NIXL_ERR_BACKEND;
    }
    out = md.release();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlValkeyEngine::deregisterMem(nixlBackendMD *meta) {
    auto *md = static_cast<nixlValkeyMetadata *>(meta);
    nixl_status_t status = NIXL_SUCCESS;
    if (md && md->mem == OBJ_SEG) {
        std::lock_guard<std::mutex> lk(regMutex_);
        registeredObjectIds_.erase(md->registrationId);
    } else if (md && md->mem == DRAM_SEG) {
        {
            std::lock_guard<std::mutex> lk(regMutex_);
            liveRegions_.erase(md->registrationId);
        }
        status = dropRegistrations(md->registrationId);
    }
    delete md;
    return status;
}

nixl_status_t
nixlValkeyEngine::dropRegistrations(uint64_t id) const {
    std::atomic<bool> failed{false};
    const auto release = [&](worker &w) {
        try {
            std::unique_lock<std::mutex> lk(w.lock);
            // The transfer and any detached registration still own the region.
            w.idle.wait(lk, [&] { return w.active != id && !w.pendingRelease.contains(id); });
            if (auto it = w.regions.find(id); it != w.regions.end()) {
                auto &entry = it->second;
                entry.hold = w.conn->freeRegion(entry.registered);
                entry.registered = nullptr;
                if (!entry.hold) {
                    w.regions.erase(it);
                } else if (w.conn->holdLeaked(entry.hold)) {
                    w.connLeaked = true;
                    recordLeak(id);
                    w.conn->freeHold(entry.hold);
                    w.regions.erase(it);
                } else {
                    w.parked = true;
                    // Closing a client with a transfer still in flight is unsafe.
                    w.idle.wait(lk, [&] {
                        return !w.pendingRelease.contains(id) &&
                            (w.active == 0 || !w.regions.contains(id));
                    });
                    if (w.regions.contains(id)) {
                        dropConn(w, lk);
                    }
                }
            }
        }
        catch (...) {
            failed = true;
        }
    };
    const auto ws = workers();
    const auto count = inParallel(ws, release);
    // Release on the workers whose thread did not start, too.
    for (size_t i = count; i < ws.size(); ++i) {
        release(*ws[i]);
    }
    std::lock_guard<std::mutex> lk(regMutex_);
    if (leakedRegions_.erase(id)) {
        NIXL_ERROR << "VALKEY: cannot deregister RDMA region " << id
                   << "; its buffer must stay allocated for the life of the process";
        return NIXL_ERR_BACKEND;
    }
    return count == ws.size() && !failed ? NIXL_SUCCESS : NIXL_ERR_BACKEND;
}

void
nixlValkeyEngine::recordLeak(uint64_t id) const {
    std::lock_guard<std::mutex> lk(regMutex_);
    leakedRegions_.insert(id);
    NIXL_ERROR << "VALKEY: GLIDE could not release RDMA region " << id
               << "; its buffer must stay allocated for the life of the process";
}

std::vector<nixlValkeyEngine::worker *>
nixlValkeyEngine::workers() const {
    std::vector<worker *> ws;
    for (const auto &w : workerState_) {
        ws.push_back(w.get());
    }
    return ws;
}

nixl_status_t
nixlValkeyEngine::queryMem(const nixl_reg_dlist_t &descs,
                           std::vector<nixl_query_resp_t> &resp) const {
    if (descs.getType() != OBJ_SEG) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    std::vector<std::string> keys;
    keys.reserve(descs.descCount());
    for (int i = 0; i < descs.descCount(); i++) {
        keys.push_back(objectKey(descs[i]));
    }
    std::vector<long long> lens;
    {
        std::lock_guard<std::mutex> lk(ctrlMutex_);
        lens = ctrl_->blobLens(keys);
    }
    resp.assign(descs.descCount(), std::nullopt);
    nixl_status_t status = NIXL_SUCCESS;
    for (size_t i = 0; i < lens.size(); i++) {
        if (lens[i] == nixl::valkey::BLOB_ERROR) {
            status = NIXL_ERR_BACKEND;
        } else if (lens[i] > 0) {
            resp[i] = nixl_b_params_t{{"size", std::to_string(lens[i])}};
        }
    }
    return status;
}

// ---- transfer requests -----------------------------------------------------

nixl_status_t
nixlValkeyEngine::prepXfer(const nixl_xfer_op_t &operation,
                           const nixl_meta_dlist_t &local,
                           const nixl_meta_dlist_t &remote,
                           const std::string &remote_agent,
                           nixlBackendReqH *&handle,
                           const nixl_opt_b_args_t *) const {
    if (operation != NIXL_WRITE && operation != NIXL_READ) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (remote_agent != localAgent) {
        NIXL_WARN << "VALKEY: remote agent " << remote_agent << " is not the local agent "
                  << localAgent;
    }
    if (local.getType() != DRAM_SEG || remote.getType() != OBJ_SEG) {
        NIXL_ERROR << "VALKEY: local must be DRAM_SEG and remote OBJ_SEG";
        return NIXL_ERR_INVALID_PARAM;
    }
    if (local.descCount() == 0 || local.descCount() != remote.descCount()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    handle = new nixlValkeyBackendReqH();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlValkeyEngine::postXfer(const nixl_xfer_op_t &operation,
                           const nixl_meta_dlist_t &local,
                           const nixl_meta_dlist_t &remote,
                           const std::string &,
                           nixlBackendReqH *&handle,
                           const nixl_opt_b_args_t *) const {
    try {
        auto *req = static_cast<nixlValkeyBackendReqH *>(handle);
        if (!req) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (req->pending.load(std::memory_order_acquire) > 0) {
            return NIXL_ERR_REPOST_ACTIVE;
        }

        // Validate everything before queuing anything.
        std::vector<job> jobs;
        jobs.reserve(local.descCount());
        for (int i = 0; i < local.descCount(); i++) {
            const auto *obj = static_cast<const nixlValkeyMetadata *>(remote[i].metadataP);
            const auto *reg = static_cast<const nixlValkeyMetadata *>(local[i].metadataP);
            if (!obj || obj->mem != OBJ_SEG || obj->len == 0 || !reg || reg->mem != DRAM_SEG) {
                return NIXL_ERR_INVALID_PARAM;
            }
            if (remote[i].addr != 0 || remote[i].len != obj->len || local[i].len != obj->len) {
                NIXL_ERROR << "VALKEY: object " << obj->key
                           << ": a descriptor must cover the whole object (offset "
                           << remote[i].addr << ", local length " << local[i].len
                           << ", remote length " << remote[i].len << ", object length " << obj->len
                           << ")";
                return NIXL_ERR_NOT_SUPPORTED;
            }
            const auto addr = local[i].addr;
            if (addr < reg->addr || obj->len > reg->len || addr - reg->addr > reg->len - obj->len) {
                return NIXL_ERR_INVALID_PARAM;
            }
            jobs.push_back({operation, reg->registrationId, obj->key, addr, obj->len, req});
        }

        {
            std::lock_guard<std::mutex> lk(queueMutex_);
            if (req->pending.load(std::memory_order_acquire) > 0) {
                return NIXL_ERR_REPOST_ACTIVE;
            }
            const auto old_size = queue_.size();
            try {
                for (auto &j : jobs) {
                    queue_.push_back(std::move(j));
                }
            }
            catch (...) {
                while (queue_.size() > old_size) {
                    queue_.pop_back();
                }
                throw;
            }
            req->status.store(NIXL_SUCCESS, std::memory_order_relaxed);
            req->pending.store(jobs.size(), std::memory_order_release);
        }
        queueCv_.notify_all();
        return NIXL_IN_PROG;
    }
    catch (...) {
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t
nixlValkeyEngine::checkXfer(nixlBackendReqH *handle) const {
    auto *req = static_cast<nixlValkeyBackendReqH *>(handle);
    if (!req) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (req->pending.load(std::memory_order_acquire) > 0) {
        return NIXL_IN_PROG;
    }
    return (nixl_status_t)req->status.load(std::memory_order_relaxed);
}

nixl_status_t
nixlValkeyEngine::releaseReqH(nixlBackendReqH *handle) const {
    auto *req = static_cast<nixlValkeyBackendReqH *>(handle);
    if (!req) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (req->pending.load(std::memory_order_acquire) > 0) {
        return NIXL_ERR_NOT_ALLOWED;
    }
    delete req;
    return NIXL_SUCCESS;
}

// ---- workers ---------------------------------------------------------------

void
nixlValkeyEngine::workerLoop(size_t idx) {
    worker &w = *workerState_[idx];
    try {
        w.conn = open_(config_, true);
    }
    catch (...) {
        // A throw counts as a failed open.
    }
    {
        std::lock_guard<std::mutex> lk(queueMutex_);
        started_++;
    }
    startCv_.notify_all();

    while (true) {
        job j;
        {
            std::unique_lock<std::mutex> lk(queueMutex_);
            queueCv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                break;
            }
            j = std::move(queue_.front());
            queue_.pop_front();
        }
        bool closed = false;
        nixl_status_t st;
        try {
            st = runJob(w, j, closed);
        }
        catch (...) {
            closed = true;
            st = NIXL_ERR_BACKEND;
        }
        finishJob(w, closed, st);
        if (st != NIXL_SUCCESS) {
            j.req->fail(st);
        }
        j.req->pending.fetch_sub(1, std::memory_order_acq_rel);
    }
    std::unique_lock<std::mutex> lk(w.lock);
    dropConn(w, lk);
}

nixl_status_t
nixlValkeyEngine::runJob(worker &w, const job &j, bool &closed) const {
    memRegion reg;
    region *registered = nullptr;
    {
        // Checked under w.lock: deregisterMem either has already removed the
        // region, or finds this transfer active and waits for it.
        std::unique_lock<std::mutex> lk(w.lock);
        for (;;) {
            {
                std::lock_guard<std::mutex> rlk(regMutex_);
                if (leakedRegions_.contains(j.regionId)) {
                    return NIXL_ERR_BACKEND;
                }
                auto live = liveRegions_.find(j.regionId);
                if (live == liveRegions_.end()) {
                    NIXL_ERROR << "VALKEY: " << j.key << ": local memory was deregistered";
                    return NIXL_ERR_INVALID_PARAM;
                }
                reg = live->second;
            }
            if (w.conn) {
                break;
            }
            lk.unlock();
            std::unique_ptr<nixl::valkey::iValkeyClient> conn;
            {
                std::lock_guard<std::mutex> reconnect(reconnectMutex_);
                if (std::chrono::steady_clock::now() < retryAfter_) {
                    return NIXL_ERR_BACKEND;
                }
                try {
                    conn = open_(config_, true);
                }
                catch (...) {
                    // A throw counts as a failed open.
                }
                if (!conn) {
                    // Give the server time to recover without making each queued job wait.
                    retryAfter_ = std::chrono::steady_clock::now() + std::chrono::seconds(1);
                    return NIXL_ERR_BACKEND;
                }
            }
            lk.lock();
            std::lock_guard<std::mutex> cancel(w.cancelLock);
            w.conn = std::move(conn);
        }
        nixl_status_t st = regionFor(w, j.regionId, reg, registered);
        if (st != NIXL_SUCCESS) {
            return st;
        }
        w.active = j.regionId;
    }

    const bool write = j.op == NIXL_WRITE;
    if (config_.transferTimeoutMs > 0) {
        w.deadline = nowNanos() + int64_t(config_.transferTimeoutMs) * 1000000;
    }
    nixl_status_t st = w.conn->transfer(
        write, j.key, registered, j.addr - reg.addr, j.len, config_.writeChecksum, closed);
    // A zero here means the watchdog claimed the deadline and closed the
    // regions, possibly after the transfer returned, so the client must go.
    if (config_.transferTimeoutMs > 0 && w.deadline.exchange(0) == 0) {
        closed = true;
    }
    return st;
}

void
nixlValkeyEngine::finishJob(worker &w, bool closed, nixl_status_t &status) const {
    if (closed) {
        w.deadline.exchange(0);
    }
    {
        std::unique_lock<std::mutex> lk(w.lock);
        if (w.active == 0) {
            return;
        }
        if (closed || w.parked) {
            dropConn(w, lk);
            std::lock_guard<std::mutex> rlk(regMutex_);
            if (leakedRegions_.contains(w.active)) {
                status = NIXL_ERR_BACKEND;
            }
        }
        w.active = 0;
    }
    w.idle.notify_all();
}

// Cancel transfers that outlived transfer_timeout_ms: the worker's transfer
// then returns closed and it drops the client (dropConn).
void
nixlValkeyEngine::watchdogLoop() {
    const auto period =
        std::chrono::milliseconds(std::clamp(config_.transferTimeoutMs / 10, 1, 100));
    while (true) {
        {
            std::unique_lock<std::mutex> lk(queueMutex_);
            if (queueCv_.wait_for(lk, period, [&] { return watchdogStop_; })) {
                return;
            }
        }
        for (const auto &w : workerState_) {
            int64_t deadline = w->deadline.load();
            if (deadline == 0 || nowNanos() < deadline) {
                continue;
            }
            std::lock_guard<std::mutex> lk(w->cancelLock);
            if (w->deadline.compare_exchange_strong(deadline, 0)) {
                NIXL_ERROR << "VALKEY: transfer exceeded " << config_.transferTimeoutMs
                           << " ms, cancelling";
                w->conn->closeRegions();
            }
        }
    }
}

// Registers a region missing on this client. Caller holds w.lock.
nixl_status_t
nixlValkeyEngine::regionFor(worker &w,
                            uint64_t id,
                            const memRegion &reg,
                            region *&registered) const {
    auto [it, inserted] = w.regions.try_emplace(id);
    if (inserted) {
        try {
            it->second.registered = w.conn->registerHost(reg.addr, reg.len);
        }
        catch (...) {
            w.regions.erase(it);
            throw;
        }
        if (!it->second.registered) {
            w.regions.erase(it);
            return NIXL_ERR_BACKEND;
        }
    }
    registered = it->second.registered;
    return NIXL_SUCCESS;
}

// Detach the client under w.lock, then release its registrations and wait for
// parked memory with the lock released.
void
nixlValkeyEngine::dropConn(worker &w, std::unique_lock<std::mutex> &lk) const {
    if (!w.conn) {
        return;
    }
    decltype(w.regions) regions;
    // Until freeRegion runs, any detached registration may still own its buffer.
    std::multiset<uint64_t> pending;
    for (const auto &entry : w.regions) {
        pending.insert(entry.first);
    }
    std::unique_ptr<nixl::valkey::iValkeyClient> conn;
    {
        // Drain a cancellation already claimed by the watchdog before closing.
        std::lock_guard<std::mutex> cancel(w.cancelLock);
        w.deadline = 0;
        conn = std::move(w.conn);
    }
    w.pendingRelease.merge(pending);
    regions.swap(w.regions);
    const bool connLeaked = std::exchange(w.connLeaked, false);
    w.parked = false;
    lk.unlock();

    const auto released = [&](uint64_t id) {
        {
            std::lock_guard<std::mutex> guard(w.lock);
            w.pendingRelease.erase(w.pendingRelease.find(id));
        }
        w.idle.notify_all();
    };
    for (auto &[id, entry] : regions) {
        if (entry.registered) {
            entry.hold = conn->freeRegion(entry.registered);
        }
        if (!entry.hold) {
            released(id);
        }
    }
    conn->close();
    std::erase_if(regions, [](const auto &entry) { return !entry.second.hold; });
    // A failed region close can also pin every parked region on this client.
    const bool leaked =
        connLeaked || std::any_of(regions.begin(), regions.end(), [&](const auto &entry) {
            return conn->holdLeaked(entry.second.hold);
        });
    while (!regions.empty()) {
        std::erase_if(regions, [&](const auto &entry) {
            auto *hold = entry.second.hold;
            if (!conn->holdReleased(hold)) {
                if (!leaked) {
                    return false;
                }
                recordLeak(entry.first);
            }
            conn->freeHold(hold);
            released(entry.first);
            return true;
        });
        if (!regions.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    lk.lock();
}
