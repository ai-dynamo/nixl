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

#include "ucx_thread_pool_engine.h"
#include "ucx_backend_req.h"
#include "backend/backend_xfer_descs.h"

#include "common/backend.h"
#include "common/blocking_queue.h"
#include "common/nixl_log.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <latch>
#include <mutex>
#include <new>
#include <optional>
#include <ostream>
#include <utility>

#include "absl/container/inlined_vector.h"

#include "ucx_utils.h"

namespace {

constexpr size_t inline_worker_tasks = 16;

class nixlUcxDedicatedWorker;
struct nixlUcxBackendSharedState;

/**
 * @brief Task executed by a single dedicated worker thread.
 */
class nixlUcxThreadTask : public nixl::blockingQueue<nixlUcxThreadTask>::node {
public:
    virtual void
    run(nixlUcxDedicatedWorker &worker) noexcept = 0;

protected:
    ~nixlUcxThreadTask() = default;
};

/**
 * @brief Task executed by multiple dedicated threads, with shared completion tracking.
 */
template<typename taskFunctionType> class nixlUcxThreadPoolTask final {
public:
    nixlUcxThreadPoolTask(size_t num_tasks, taskFunctionType &task_function)
        : taskFunction_(task_function),
          status_(NIXL_SUCCESS),
          completed_(num_tasks) {
        tasks_.reserve(num_tasks);
        for (size_t i = 0; i < num_tasks; ++i) {
            tasks_.emplace_back(*this);
        }
    }

    [[nodiscard]] nixlUcxThreadTask *
    getTask(size_t idx) {
        return &tasks_[idx];
    }

    void
    run(nixlUcxDedicatedWorker &worker) noexcept {
        try {
            const nixl_status_t ret = taskFunction_(worker);
            if (ret != NIXL_SUCCESS) {
                status_.store(ret);
            }
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Threadpool task failed: " << e.what();
            status_.store(NIXL_ERR_BACKEND);
        }
        completed_.count_down();
    }

    [[nodiscard]] nixl_status_t
    waitAll() {
        completed_.wait();
        return status_.load();
    }

private:
    struct subtask final : nixlUcxThreadTask {
        explicit subtask(nixlUcxThreadPoolTask &task) noexcept : task(task) {}

        void
        run(nixlUcxDedicatedWorker &worker) noexcept override {
            task.run(worker);
        }

        nixlUcxThreadPoolTask &task;
    };

    taskFunctionType &taskFunction_;
    std::atomic<nixl_status_t> status_;
    std::latch completed_;
    absl::InlinedVector<subtask, inline_worker_tasks> tasks_;
};

/*
 * This class represents a chunk of a composite request.
 * It is used to encapsulate a batch of requests (subset of the larger batch)
 * performed by a dedicated worker thread of threadpool. It holds a shared state
 * with the main request to track its completion status and control the lifetime.
 */
class nixlUcxChunkBackendReqH : public nixlUcxBackendReqH {
public:
    nixlUcxChunkBackendReqH() : nixlUcxBackendReqH(nullptr) {}

    void
    startXfer(const std::shared_ptr<nixlUcxBackendSharedState> &shared_state,
              nixlUcxWorker *worker) {
        NIXL_ASSERT(sharedState_.get() == nullptr);
        sharedState_ = shared_state;
        setWorker(worker);
    }

    void
    complete(nixl_status_t status);

    [[nodiscard]] nixl_status_t
    status() override;

    void
    reportPhase(nixl_trace_phase_t phase, nixl_status_t status) noexcept override;

#ifdef HAVE_UCX_SGL_API
    [[nodiscard]] std::optional<nixl::ucx::sglXfer> &
    getSgl() noexcept override;
#endif

    friend std::ostream &
    operator<<(std::ostream &os, const nixlUcxChunkBackendReqH &chunk) {
        std::string id = chunk.getWorker() ? std::to_string(chunk.getWorkerId()) : "none";
        os << "chunk " << &chunk << "{worker_id: " << id << ", state: " << chunk.sharedState_.get()
           << "}";
        return os;
    }

protected:
    void
    failureRecorded(ucs_status_t failure) noexcept override {
        publishFailure(failedStatus(failure), failure);
    }

private:
    void
    publishFailure(nixl_status_t status, ucs_status_t failure) noexcept;

    std::shared_ptr<nixlUcxBackendSharedState> sharedState_;
};

/*
 * This class represents a shared state between a main request and all of its
 * chunks. It is used to track the completion status of the request and the
 * number of pending requests, and to control the lifetime of the chunks.
 */
struct nixlUcxBackendSharedState {
    std::atomic<nixl_status_t> status;
    std::atomic<ucs_status_t> failure;
    std::atomic<size_t> pendingReqs;
    std::atomic<size_t> unsubmittedChunks;
    std::string notif;
    std::mutex callbackMutex;
    nixlBackendReqCallback *callback = nullptr;
    std::atomic<bool> hasCallback;
    bool finalized = true;
    bool wireCompleted = false;
#ifdef HAVE_UCX_SGL_API
    std::optional<nixl::ucx::sglXfer> sgl;
#endif
    std::vector<nixlUcxChunkBackendReqH> chunks;

    explicit nixlUcxBackendSharedState(size_t num_chunks)
        : status(NIXL_SUCCESS),
          failure(UCS_OK),
          pendingReqs(0),
          unsubmittedChunks(0),
          hasCallback(false),
          chunks(num_chunks) {}

    void
    reportPhase(nixl_trace_phase_t phase, nixl_status_t phase_status) noexcept {
        if (!hasCallback.load(std::memory_order_relaxed)) {
            return;
        }
        const std::lock_guard lock(callbackMutex);
        if (callback != nullptr) {
            callback->phaseChanged(phase, phase_status);
        }
    }

    void
    reportWireCompletedLocked(nixl_status_t phase_status) noexcept {
        if ((callback != nullptr) && !wireCompleted &&
            (unsubmittedChunks.load(std::memory_order_acquire) == 0)) {
            wireCompleted = true;
            callback->phaseChanged(nixl_trace_phase_t::WIRE_COMPLETED, phase_status);
        }
    }

    friend std::ostream &
    operator<<(std::ostream &os, const nixlUcxBackendSharedState &state) {
        return os << "state " << &state << "{status: " << state.status.load()
                  << ", pending=" << state.pendingReqs.load() << "}";
    }
};

#ifdef HAVE_UCX_SGL_API
std::optional<nixl::ucx::sglXfer> &
nixlUcxChunkBackendReqH::getSgl() noexcept {
    return sharedState_->sgl;
}
#endif

void
nixlUcxChunkBackendReqH::publishFailure(nixl_status_t status, ucs_status_t failure) noexcept {
    nixl_status_t expected = NIXL_SUCCESS;
    if (sharedState_->status.compare_exchange_strong(expected, status)) {
        sharedState_->failure.store(failure, std::memory_order_relaxed);
    }
}

void
nixlUcxChunkBackendReqH::complete(const nixl_status_t status) {
    NIXL_ASSERT(sharedState_.get() != nullptr);
    if (status != NIXL_SUCCESS) {
        publishFailure(status, takeFailure());
        nixlUcxBackendReqH::release();
    }
    NIXL_TRACE << *this << " completed with status: " << status << ", " << *sharedState_;
    setWorker(nullptr);
    const auto state = std::move(sharedState_);
    if (state->pendingReqs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        const std::lock_guard lock(state->callbackMutex);
        if (state->callback != nullptr) {
            const nixl_status_t final_status = state->status.load();
            state->reportWireCompletedLocked(final_status);
            state->callback->completed(final_status);
        }
        state->finalized = true;
    }
}

nixl_status_t
nixlUcxChunkBackendReqH::status() {
    // Read before the shared status: a failed chunk stores its status before it decrements
    const bool last = sharedState_->pendingReqs.load() == 1;
    // First check if entire request was cancelled or failed
    const nixl_status_t status = sharedState_->status.load();
    const nixl_status_t ret = nixlUcxBackendReqH::status();
    if (status != NIXL_SUCCESS) {
        return (ret == NIXL_IN_PROG) ? NIXL_IN_PROG : status;
    }

    if ((ret != NIXL_SUCCESS) || (this != &sharedState_->chunks.front()) ||
        sharedState_->notif.empty()) {
        return ret;
    }

    if (last) {
        if (sharedState_->hasCallback.load(std::memory_order_relaxed)) {
            const std::lock_guard lock(sharedState_->callbackMutex);
            sharedState_->reportWireCompletedLocked(NIXL_SUCCESS);
        }
        try {
            setNotif(std::exchange(sharedState_->notif, {}));
        }
        catch (const std::bad_alloc &) {
            noteFailure(UCS_ERR_NO_MEMORY);
            return NIXL_ERR_BACKEND;
        }
        sendNotif();
    }

    return NIXL_IN_PROG;
}

void
nixlUcxChunkBackendReqH::reportPhase(nixl_trace_phase_t phase, nixl_status_t status) noexcept {
    if ((phase == nixl_trace_phase_t::WIRE_COMPLETED) ||
        !sharedState_->hasCallback.load(std::memory_order_relaxed)) {
        return;
    }
    if ((phase == nixl_trace_phase_t::WIRE_SUBMITTED) &&
        (sharedState_->unsubmittedChunks.fetch_sub(1, std::memory_order_acq_rel) != 1)) {
        return;
    }
    sharedState_->reportPhase(phase, status);
}

/*
 * This class represents a composite request handle for a UCX backend.
 * It is used to encapsulate multiple parallel requests performed by dedicated
 * worker threads of threadpool, with a single request handle, that it returned
 * to the user.
 */
class nixlUcxCompositeBackendReqH : public nixlUcxBackendReqH {
public:
    nixlUcxCompositeBackendReqH(nixlUcxWorker *worker, size_t num_chunks)
        : nixlUcxBackendReqH(worker),
          sharedState_(std::make_shared<nixlUcxBackendSharedState>(num_chunks)) {}

    [[nodiscard]] size_t
    getNumChunks() const noexcept {
        return sharedState_ ? sharedState_->chunks.size() : 0;
    }

    void
    startXfer() {
        const std::lock_guard lock(sharedState_->callbackMutex);
        NIXL_ASSERT(sharedState_->pendingReqs.load() == 0);
        NIXL_ASSERT(sharedState_->finalized);
        sharedState_->finalized = false;
        sharedState_->wireCompleted = false;
        sharedState_->status.store(NIXL_SUCCESS);
        sharedState_->failure.store(UCS_OK, std::memory_order_relaxed);
        sharedState_->unsubmittedChunks.store(getNumChunks(), std::memory_order_relaxed);
        sharedState_->pendingReqs.store(getNumChunks());
        backendStatus.reset();
    }

    [[nodiscard]] nixl_status_t
    prepareChunks(size_t data_requests, std::span<const std::unique_ptr<nixlUcxWorker>> workers) {
        const size_t num_chunks = sharedState_->chunks.size();
        for (size_t i = 0; i < num_chunks; ++i) {
            const size_t chunk_requests =
                (i + 1) * data_requests / num_chunks - i * data_requests / num_chunks;
            const nixl_status_t status =
                sharedState_->chunks[i].prepare(*workers[i], chunk_requests);
            if (status != NIXL_SUCCESS) {
                return status;
            }
        }
        return NIXL_SUCCESS;
    }

    [[nodiscard]] nixlUcxChunkBackendReqH *
    startChunk(size_t idx, nixlUcxWorker *worker) {
        nixlUcxChunkBackendReqH *chunk = &sharedState_->chunks[idx];
        chunk->startXfer(sharedState_, worker);
        NIXL_TRACE << "dedicated " << *nixlUcxThread::tlsThread() << " starting " << *chunk;
        return chunk;
    }

    [[nodiscard]] bool
    isComposite() const noexcept override {
        return true;
    }

#ifdef HAVE_UCX_SGL_API
    [[nodiscard]] std::optional<nixl::ucx::sglXfer> &
    getSgl() noexcept override {
        return sharedState_->sgl;
    }
#endif

    void
    setNotif(std::string &&notif) override {
        sharedState_->notif = std::move(notif);
    }

    void
    setCallback(nixlBackendReqCallback *callback) override {
        const std::lock_guard lock(sharedState_->callbackMutex);
        sharedState_->callback = callback;
        sharedState_->hasCallback.store(callback != nullptr, std::memory_order_relaxed);
    }

    void
    reportPhase(nixl_trace_phase_t phase, nixl_status_t status) noexcept override {
        sharedState_->reportPhase(phase, status);
    }

    void
    release() override {
        NIXL_TRACE << *this << " releasing";
        nixlUcxBackendReqH::release();
        if (sharedState_) {
            setCallback(nullptr);
            // Set failed status to stop progress chunks
            sharedState_->status.store(NIXL_ERR_NOT_FOUND);
            // Reset shared state - it will be effectively released when the last chunk
            // resets the shared state pointer
            sharedState_.reset();
        }
    }

    [[nodiscard]] nixl_status_t
    status() override {
        getWorker()->progressLoop();

        if (sharedState_->pendingReqs.load(std::memory_order_acquire)) {
            return NIXL_IN_PROG;
        }

        const std::lock_guard lock(sharedState_->callbackMutex);
        if (!sharedState_->finalized) {
            return NIXL_IN_PROG;
        }
        const nixl_status_t ret = sharedState_->status.load();
        if (ret != NIXL_SUCCESS) {
            noteFailure(sharedState_->failure.load(std::memory_order_relaxed));
        }
        return ret;
    }

    friend std::ostream &
    operator<<(std::ostream &os, const nixlUcxCompositeBackendReqH &handle) {
        os << "composite handle " << &handle << "{chunks: " << handle.getNumChunks();
        if (handle.sharedState_) {
            os << ", " << *handle.sharedState_;
        } else {
            os << ", state: nullptr";
        }
        return os << "}}";
    }

private:
    std::shared_ptr<nixlUcxBackendSharedState> sharedState_;
};

class nixlUcxDedicatedThread final : public nixlUcxThread {
public:
    nixlUcxDedicatedThread(nixlUcxEngine *engine, nixlUcxDedicatedWorker &worker);

    static nixlUcxDedicatedThread *
    getDedicatedThread() {
        return static_cast<nixlUcxDedicatedThread *>(tlsThread());
    }

    /**
     * @brief Queue a task for execution on this thread without taking ownership
     * @param task Task the caller must keep alive until execution completes
     */
    void
    post(nixlUcxThreadTask *task) {
        queue_.push(task);
    }

    void
    reserveRequest() {
        if (requests_.size() == requests_.capacity()) {
            requests_.reserve(std::max<size_t>(2 * requests_.capacity(), 8));
        }
    }

    void
    addRequest(nixlUcxChunkBackendReqH *handle) {
        NIXL_TRACE << "dedicated " << *this << " sent " << *handle;
        requests_.push_back(handle);
    }

protected:
    void
    run(std::stop_token token) override {
        NIXL_DEBUG << "dedicated " << *this << " running";

        while (!token.stop_requested()) {
            nixlUcxThreadTask *task;
            if (!requests_.empty()) {
                task = queue_.tryPop();
            } else {
                NIXL_TRACE << "dedicated " << *this << " waiting for requests";
                // We need to progress idle worker to terminate closed connections
                getWorkers().front()->progressLoop();
                task = queue_.pop(token, std::chrono::seconds(1));
            }

            if (task != nullptr) {
                task->run(worker_);
            }

            for (auto it = requests_.begin(); it != requests_.end();) {
                nixl_status_t status = (*it)->status();
                if (status != NIXL_IN_PROG) {
                    NIXL_TRACE << "dedicated " << *this << " completing " << *(*it)
                               << " with status: " << status;
                    (*it)->complete(status);
                    it = requests_.erase(it);
                } else {
                    ++it;
                }
            }
        }

        if (!requests_.empty()) {
            NIXL_WARN << "dedicated " << *this << " dropping " << requests_.size()
                      << " requests on exit";
            for (auto *req : requests_) {
                NIXL_INFO << "dropping " << *req;
                req->complete(NIXL_ERR_BACKEND);
            }
            requests_.clear();
        }

        NIXL_DEBUG << "dedicated " << *this << " exiting";
    }

private:
    nixlUcxDedicatedWorker &worker_;
    nixl::blockingQueue<nixlUcxThreadTask> queue_;
    std::vector<nixlUcxChunkBackendReqH *> requests_;
    std::jthread thread_;
};

/**
 * @brief UCX worker that owns its dedicated thread.
 */
class nixlUcxDedicatedWorker : public nixlUcxWorker {
public:
    nixlUcxDedicatedWorker(const nixlUcxContext &context,
                           ucp_err_handling_mode_t err_handling_mode,
                           size_t id,
                           nixlUcxEngine *engine)
        : nixlUcxWorker(context, err_handling_mode, id),
          thread_(std::in_place, engine, *this) {}

    void
    stopThread() {
        thread_.reset();
    }

    [[nodiscard]] nixlUcxDedicatedThread &
    getThread() noexcept {
        return *thread_;
    }

private:
    std::optional<nixlUcxDedicatedThread> thread_;
};

nixlUcxDedicatedThread::nixlUcxDedicatedThread(nixlUcxEngine *engine,
                                               nixlUcxDedicatedWorker &worker)
    : nixlUcxThread(engine, {&worker}),
      worker_(worker),
      thread_(startThread()) {}

} // namespace

nixlUcxThreadPoolEngine::nixlUcxThreadPoolEngine(
    const nixlBackendInitParams &init_params,
    size_t num_threads,
    std::optional<ucs_memory_type_t> required_device_type)
    : nixlUcxThreadEngine(init_params, num_threads, required_device_type),
      splitBatchSize_(
          std::max<size_t>(num_threads,
                           nixl::getBackendParamDefaulted(init_params.customParams,
                                                          "split_batch_size",
                                                          isSglEnabled() ? 4096u : 1024u))) {

    for (size_t i = 0; i < num_threads; ++i) {
        addWorker<nixlUcxDedicatedWorker>(this);
    }
}

nixlUcxThreadPoolEngine::~nixlUcxThreadPoolEngine() {
    for (const auto &worker : getDedicatedWorkers()) {
        static_cast<nixlUcxDedicatedWorker *>(worker.get())->stopThread();
    }
}

template<typename callbackType>
nixl_status_t
nixlUcxThreadPoolEngine::execute(callbackType &&callback) const {
    const auto workers = getDedicatedWorkers();
    nixlUcxThreadPoolTask task(workers.size(), callback);

    for (size_t i = 0; i < workers.size(); ++i) {
        auto &worker = *static_cast<nixlUcxDedicatedWorker *>(workers[i].get());
        worker.getThread().post(task.getTask(i));
    }

    return task.waitAll();
}

nixl_status_t
nixlUcxThreadPoolEngine::prepXfer(const nixl_xfer_op_t &operation,
                                  const nixl_meta_dlist_t &local,
                                  const nixl_meta_dlist_t &remote,
                                  const std::string &remote_agent,
                                  nixlBackendReqH *&handle,
                                  const nixl_opt_b_args_t *opt_args) const {
    size_t batch_size = local.descCount();
    if (batch_size < splitBatchSize_) {
        return nixlUcxEngine::prepXfer(operation, local, remote, remote_agent, handle, opt_args);
    }

    const size_t num_chunks = getDedicatedWorkers().size();
    auto comp_handle = std::make_unique<nixlUcxCompositeBackendReqH>(
        getSharedWorker(getSharedWorkerId(opt_args)).get(), num_chunks);
    const ucx_connection_ptr_t &conn =
        static_cast<nixlUcxPublicMetadata *>(remote[0].metadataP)->conn;
    comp_handle->init(conn, *conn->getEp(comp_handle->getWorkerId()));
    size_t data_requests = batch_size;
#ifdef HAVE_UCX_SGL_API
    if (isSglEnabled()) {
        // TODO: remove the list path with SGL once createXferReq passes raw descriptors too.
        comp_handle->getSgl().emplace(local, remote, comp_handle->getWorkerId(), true);
        data_requests = num_chunks;
    }
#endif
    const nixl_status_t status = comp_handle->prepareChunks(data_requests, getDedicatedWorkers());
    if (status != NIXL_SUCCESS) {
        return status;
    }
    NIXL_TRACE << "created " << *comp_handle;
    handle = comp_handle.release();
    return NIXL_SUCCESS;
}

#ifdef HAVE_UCX_SGL_API
nixlXferPrepResult
nixlUcxThreadPoolEngine::prepXfer(nixl_xfer_op_t operation,
                                  const nixlXferDescs &descs,
                                  const std::string &remote_agent,
                                  nixlBackendReqH *&handle,
                                  const nixl_opt_b_args_t *opt_args) const {
    if (descs.maxCount() < splitBatchSize_) {
        return nixlUcxEngine::prepXfer(operation, descs, remote_agent, handle, opt_args);
    }

    // Merge across the entire request before deciding whether to dispatch workers.
    auto *worker = getSharedWorker(getSharedWorkerId(opt_args)).get();
    nixl::ucx::sglXfer sgl(descs.maxCount(), true);
    const auto result = sgl.fill(descs, worker->getId());
    if (result.status != NIXL_SUCCESS) {
        return result;
    }

    std::unique_ptr<nixlUcxBackendReqH> request;
    if (result.descCount < splitBatchSize_) {
        request = std::make_unique<nixlUcxBackendReqH>(worker);
        const nixl_status_t status = request->prepare(1);
        if (status != NIXL_SUCCESS) {
            return {status};
        }
    } else {
        auto comp_handle =
            std::make_unique<nixlUcxCompositeBackendReqH>(worker, getDedicatedWorkers().size());
        comp_handle->init(sgl.conn(), *sgl.conn()->getEp(worker->getId()));
        const nixl_status_t status =
            comp_handle->prepareChunks(getDedicatedWorkers().size(), getDedicatedWorkers());
        if (status != NIXL_SUCCESS) {
            return {status};
        }
        NIXL_TRACE << "created " << *comp_handle;
        request = std::move(comp_handle);
    }
    request->getSgl().emplace(std::move(sgl));
    handle = request.release();
    return result;
}
#endif

nixl_status_t
nixlUcxThreadPoolEngine::sendXferRange(const nixl_xfer_op_t &operation,
                                       const nixl_meta_dlist_t &local,
                                       const nixl_meta_dlist_t &remote,
                                       const std::string &remote_agent,
                                       nixlBackendReqH *handle,
                                       size_t start_idx,
                                       size_t end_idx) const {
    const auto int_handle = static_cast<nixlUcxBackendReqH *>(handle);
    if (!int_handle->isComposite()) {
        return nixlUcxEngine::sendXferRange(
            operation, local, remote, remote_agent, handle, start_idx, end_idx);
    }

    const auto comp_handle = static_cast<nixlUcxCompositeBackendReqH *>(int_handle);
    comp_handle->startXfer();

    const size_t batch_size = end_idx - start_idx;
    const size_t num_chunks = comp_handle->getNumChunks();
    NIXL_TRACE << "sending " << *comp_handle;

    const nixl_status_t status = execute([&](nixlUcxDedicatedWorker &worker) {
        const size_t i = worker.getId() - getSharedWorkersSize();
        nixlUcxChunkBackendReqH *chunk_handle = comp_handle->startChunk(i, &worker);

        const size_t chunk_start = start_idx + i * batch_size / num_chunks;
        const size_t chunk_end = start_idx + (i + 1) * batch_size / num_chunks;
        try {
#ifdef HAVE_UCX_SGL_API
            if (isSglEnabled()) {
                chunk_handle->getSgl()->bindRkeys(
                    worker.getId(), chunk_start, chunk_end - chunk_start);
            }
#endif
            worker.getThread().reserveRequest();
            const nixl_status_t ret = nixlUcxEngine::sendXferRange(
                operation, local, remote, remote_agent, chunk_handle, chunk_start, chunk_end);
            if (ret < 0) {
                chunk_handle->complete(ret);
                return ret;
            }
            worker.getThread().addRequest(chunk_handle);
            return NIXL_SUCCESS;
        }
        catch (const std::exception &) {
            chunk_handle->complete(NIXL_ERR_BACKEND);
            throw;
        }
    });

    NIXL_TRACE << "sent " << *comp_handle << " with status: " << status;
    // A failed submission can leave other chunks in progress.
    return status == NIXL_SUCCESS ? NIXL_SUCCESS : comp_handle->status();
}
