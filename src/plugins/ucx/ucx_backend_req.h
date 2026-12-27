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
#ifndef NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H
#define NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "absl/container/inlined_vector.h"

#include "backend/backend_engine.h"
#include "common/nixl_log.h"

#include "ucx_backend.h"
#include "ucx_sgl.h"
#include "ucx_utils.h"

/*
 * Tracks every data request of a post until it completes, so that the transfer reports
 * a terminal status, and the error of any request, only once UCX no longer uses its
 * buffers. The owner frees the requests; with a notification or a callback, only once
 * state_ is done, since the flush callback or the worker's pending completion read them.
 */
class nixlUcxBackendReqH : public nixlBackendReqH, private nixlUcxPendingCompletion {
public:
    std::optional<nixl::trace::TraceContext> traceContext;
    std::uint64_t traceRequestId = 0;
    std::uint64_t traceExecution = 0;

    explicit nixlUcxBackendReqH(nixlUcxWorker *worker) {
        setWorker(worker);
    }

    void
    init(const ucx_connection_ptr_t &conn, const nixlUcxEp &ep) {
        NIXL_ASSERT(!hasPendingRequests());
        conn_ = conn;
        ep_ = &ep;
        error_.store(NIXL_SUCCESS, std::memory_order_relaxed);
        canceled_.store(false, std::memory_order_relaxed);
        state_.store(state::pending, std::memory_order_relaxed);
        if (notif_.empty()) {
            notifStatus_.reset();
        }
    }

    [[nodiscard]] const nixlUcxEp &
    getEp() const {
        NIXL_ASSERT(ep_ != nullptr);
        return *ep_;
    }

    // Room for the data requests of a post, so that posting does not allocate
    void
    reserve(size_t count) {
        requests_.reserve(count);
    }

    // False if the post failed: the transfer then fails with that error once the data
    // requests in flight complete
    [[nodiscard]] bool
    track(nixl_status_t status, nixlUcxReq req) {
        if (status == NIXL_IN_PROG) [[likely]] {
            requests_.push_back(req);
            return true;
        }
        if (status == NIXL_SUCCESS) {
            return true;
        }
        setError(status);
        return false;
    }

    /**
     * @brief Flush the bound endpoint and track the flush request
     * @return The error of a failed post or flush when no data request is in flight
     */
    [[nodiscard]] nixl_status_t
    flush() {
        NIXL_ASSERT(notif_.empty() == (notifStatus_ == nullptr));
        const bool need_cb = (callback_ != nullptr) || !notif_.empty();
        if (!need_cb) {
            // Nothing to deliver: status() checks the requests
            state_.store(state::done, std::memory_order_relaxed);
        }
        const nixl_status_t error = error_.load(std::memory_order_relaxed);
        if ((error != NIXL_SUCCESS) && requests_.empty()) {
            return error;
        }

        nixlUcxReq req = nullptr;
        const nixl_status_t status = ep_->flushEp(req, need_cb ? flushCb : nullptr, this);
        if (status == NIXL_IN_PROG) {
            flushReq_ = req;
            return NIXL_SUCCESS;
        }
        if ((status != NIXL_SUCCESS) && requests_.empty()) {
            return status;
        }

        flushed(status);
        return NIXL_SUCCESS;
    }

    virtual void
    setNotif(std::string &&notif) {
        NIXL_ASSERT(!hasPendingRequests());
        notif_ = std::move(notif);
        notifStatus_ =
            notif_.empty() ? nullptr : std::make_shared<nixl::ucx::amSendStatus>(NIXL_IN_PROG);
    }

    // The callback is not owned and must stay valid until the request is released
    virtual void
    setCallback(nixlBackendReqCallback *callback) {
        callback_ = callback;
    }

    [[nodiscard]] virtual bool
    isComposite() const noexcept {
        return false;
    }

#ifdef HAVE_UCX_SGL_API
    [[nodiscard]] virtual std::optional<nixl::ucx::sglXfer> &
    getSgl() noexcept {
        return sgl_;
    }
#endif

    virtual void
    release() {
        // Once freed, the flush callback has returned or will never run; once removed,
        // the pending completion will not start; and a started one returns before done
        if (flushReq_ != nullptr) {
            worker_->reqRelease(std::exchange(flushReq_, nullptr));
        }
        if (state_.load(std::memory_order_acquire) == state::registered) {
            worker_->removePending(*this);
        }
        waitDelivered();
        size_t incomplete_reqs = 0;
        for (size_t i = head_.load(std::memory_order_relaxed); i < requests_.size(); ++i) {
            incomplete_reqs += releaseRequest(requests_[i]);
        }
        if (incomplete_reqs != 0) {
            NIXL_WARN << "request handle " << this << " released with " << incomplete_reqs
                      << " requests in progress";
        }
        reset();
    }

    // Only starts the cancellation: status() stays in progress until every UCX request ended
    virtual void
    cancel() {
        NIXL_ASSERT(ep_ != nullptr);
        canceled_.store(true, std::memory_order_release);
        conn_->getEp(getWorkerId())->cancel();
    }

    [[nodiscard]] virtual nixl_status_t
    status() {
        // The requests are freed only once the notification or the callback was delivered
        state current = state_.load(std::memory_order_acquire);
        if (current != state::done) {
            if (current != state::delivering) {
                worker_->progressLoop();
                current = state_.load(std::memory_order_acquire);
            }
            if ((current == state::pending) || (current == state::registered)) {
                return NIXL_IN_PROG;
            }
            waitDelivered();
        }

        if (hasPendingRequests() ||
            (notifStatus_ && (notifStatus_->load(std::memory_order_relaxed) == NIXL_IN_PROG))) {
            worker_->progressLoop();
        }
        if (!pollRequests()) {
            return NIXL_IN_PROG;
        }
        return terminalStatus();
    }

    [[nodiscard]] bool
    hasPendingRequests() const noexcept {
        return (head_.load(std::memory_order_relaxed) < requests_.size()) || (flushReq_ != nullptr);
    }

    [[nodiscard]] nixlUcxWorker *
    getWorker() const noexcept {
        return worker_;
    }

    [[nodiscard]] size_t
    getWorkerId() const noexcept {
        return worker_->getId();
    }

protected:
    [[nodiscard]] const ucx_connection_ptr_t &
    getConn() const noexcept {
        return conn_;
    }

    void
    setWorker(nixlUcxWorker *worker) {
        NIXL_ASSERT(worker_ == nullptr || worker == nullptr);
        worker_ = worker;
    }

    nixl_status_t
    sendNotif() {
        NIXL_ASSERT(!notif_.empty());
        const nixl_status_t status = getEp().sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR,
                                                    std::exchange(notif_, {}),
                                                    UCP_AM_SEND_FLAG_EAGER,
                                                    notifStatus_,
                                                    callback_);
        if (status != NIXL_IN_PROG) {
            notifStatus_->store(status);
        }
        return status;
    }

private:
    // With a notification or a callback: registered while the worker's pending completion
    // waits for the data requests, delivering from the decision until it returned
    enum class state : uint8_t { pending, registered, delivering, done };

    // SGL posts one data request; contiguous posts reserve a request per descriptor
    static constexpr size_t max_requests = 2;

    // Frees the completed requests, in posting order while the flush is in progress,
    // records their errors and returns whether all completed
    [[nodiscard]] bool
    pollRequests() {
        size_t head = head_.load(std::memory_order_relaxed);
        while ((head < requests_.size()) && releaseCompleted(requests_[head])) {
            head_.store(++head, std::memory_order_release);
        }
        if (flushReq_ != nullptr) {
            if (!releaseCompleted(flushReq_)) {
                return false;
            }
            flushReq_ = nullptr;
        }

        // After a failed flush, a later request can complete before an earlier one
        size_t incomplete_reqs = 0;
        for (size_t i = head; i < requests_.size(); ++i) {
            if (!releaseCompleted(requests_[i])) {
                requests_[incomplete_reqs++] = requests_[i];
            }
        }
        requests_.resize(incomplete_reqs);
        head_.store(0, std::memory_order_relaxed);
        return incomplete_reqs == 0;
    }

    // Frees a completed request and records its error; false if it is in progress
    [[nodiscard]] bool
    releaseCompleted(nixlUcxReq req) {
        const ucs_status_t status = ucp_request_check_status(req);
        if (status == UCS_INPROGRESS) {
            return false;
        }
        if (status != UCS_OK) {
            setError(nixl::ucx::ucsToNixlStatus(status));
        }
        worker_->reqRelease(req);
        return true;
    }

    static void
    flushCb(void *, ucs_status_t status, void *user_data) {
        static_cast<nixlUcxBackendReqH *>(user_data)->flushed(nixl::ucx::ucsToNixlStatus(status));
    }

    // Completes the transfer, with its notification or callback, once every data request has
    void
    flushed(nixl_status_t status) {
        if (status != NIXL_SUCCESS) {
            setError(status);
        }
        if (state_.load(std::memory_order_relaxed) == state::done) {
            return;
        }
        if (dataComplete()) {
            finish();
        } else {
            // A failed flush ends before the data requests, as does a successful one before
            // UCX 1.24 with pending RMA: progress() checks them, also without a status() call
            state_.store(state::registered, std::memory_order_relaxed);
            worker_->addPending(*this);
        }
    }

    [[nodiscard]] bool
    ready() override {
        if (!dataComplete()) {
            return false;
        }
        state_.store(state::delivering, std::memory_order_seq_cst);
        return true;
    }

    void
    complete() override {
        finish();
    }

    // Records the errors of the completed data requests; returns whether all completed
    [[nodiscard]] bool
    dataComplete() {
        bool complete = true;
        for (size_t i = head_.load(std::memory_order_acquire); i < requests_.size(); ++i) {
            const ucs_status_t status = ucp_request_check_status(requests_[i]);
            if (status == UCS_INPROGRESS) {
                complete = false;
            } else if (status != UCS_OK) {
                setError(nixl::ucx::ucsToNixlStatus(status));
            }
        }
        return complete;
    }

    // Sends the notification if every request succeeded and calls the callback, once
    void
    finish() {
        state_.store(state::delivering, std::memory_order_seq_cst);
        nixl_status_t result = error_.load(std::memory_order_acquire);
        if (result != NIXL_SUCCESS) {
            result = checkConnection(result);
        } else if (!notif_.empty()) {
            result = sendNotif();
        }
        if ((callback_ != nullptr) && (result != NIXL_IN_PROG)) {
            // Otherwise the send callback calls it
            callback_->completed(result);
        }
        state_.store(state::done, std::memory_order_seq_cst);
    }

    void
    waitDelivered() const noexcept {
        while (state_.load(std::memory_order_acquire) == state::delivering) {
            std::this_thread::yield();
        }
    }

    void
    setError(nixl_status_t status) noexcept {
        nixl_status_t expected = NIXL_SUCCESS;
        error_.compare_exchange_strong(expected, status, std::memory_order_acq_rel);
    }

    [[nodiscard]] nixl_status_t
    terminalStatus() {
        const nixl_status_t error = error_.load(std::memory_order_acquire);
        return (error != NIXL_SUCCESS) ? checkConnection(error) : notifStatus();
    }

    [[nodiscard]] nixl_status_t
    notifStatus() {
        if (!notifStatus_) {
            return NIXL_SUCCESS;
        }

        const nixl_status_t status = notifStatus_->load(std::memory_order_acquire);
        if ((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG)) {
            return status;
        }

        return checkConnection(status);
    }

    [[nodiscard]] bool
    releaseRequest(nixlUcxReq req) {
        const bool incomplete =
            nixl::ucx::ucsToNixlStatus(ucp_request_check_status(req)) == NIXL_IN_PROG;
        if (incomplete) {
            // TODO: Need process this properly.
            // it may not be enough to cancel UCX request
            worker_->reqCancel(req);
        }
        worker_->reqRelease(req);
        return incomplete;
    }

    void
    reset() noexcept {
        requests_.clear();
        head_.store(0, std::memory_order_relaxed);
        flushReq_ = nullptr;
        notifStatus_.reset();
        notif_.clear();
        conn_.reset();
        ep_ = nullptr;
    }

    [[nodiscard]] nixl_status_t
    checkConnection(const nixl_status_t status = NIXL_SUCCESS) const {
        NIXL_ASSERT(ep_ != nullptr);
        if (canceled_.load(std::memory_order_acquire) && ep_->isCanceled()) {
            return NIXL_ERR_CANCELED;
        }
        const nixl_status_t conn_status = ep_->checkTxState();
        return (conn_status != NIXL_SUCCESS) ? conn_status : status;
    }

#ifdef HAVE_UCX_SGL_API
    std::optional<nixl::ucx::sglXfer> sgl_;
#endif

    // Set by cancel(), read by the thread that completes the transfer
    std::atomic<bool> canceled_{false};
    // Keeps the connection (which owns the endpoint) alive for the lifetime
    // of the request handle.
    ucx_connection_ptr_t conn_;
    // Resolved endpoint over which data and notifications are sent.
    const nixlUcxEp *ep_ = nullptr;
    // Data requests of the post, in posting order
    absl::InlinedVector<nixlUcxReq, max_requests> requests_;
    // Polling has freed the data requests before head_; the flush callback reads from it
    std::atomic<size_t> head_ = 0;
    nixlUcxReq flushReq_ = nullptr;
    // First error of the post, from the owner and the flush callbacks
    std::atomic<nixl_status_t> error_ = NIXL_SUCCESS;
    std::atomic<state> state_ = state::pending;
    nixlUcxWorker *worker_ = nullptr;
    std::string notif_;
    // Status of the notification send, shared with that send; null without a notification.
    std::shared_ptr<nixl::ucx::amSendStatus> notifStatus_;
    nixlBackendReqCallback *callback_ = nullptr;
};

#endif // NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H
