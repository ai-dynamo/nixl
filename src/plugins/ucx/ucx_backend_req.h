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
#include <limits>
#include <memory>
#include <mutex>
#include <new>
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

class nixlUcxBackendReqH : public nixlBackendReqH {
public:
    explicit nixlUcxBackendReqH(nixlUcxWorker *worker) {
        setWorker(worker);
    }

    ~nixlUcxBackendReqH() override {
        returnFlushRequest();
    }

    void
    init(const ucx_connection_ptr_t &conn, const nixlUcxEp &ep) {
        NIXL_ASSERT(requests_.empty());
        conn_ = conn;
        ep_ = &ep;
        if (notif_.empty()) {
            notifStatus_.reset();
        }
        backendStatus.reset();
        acceptedAtOnce_ = false;
        firstFailure_.store(UCS_OK, std::memory_order_relaxed);
        dataUnfinished_.store(data_posting, std::memory_order_relaxed);
        wireState_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] ucs_status_t
    failure() const noexcept {
        return backendStatus ? static_cast<ucs_status_t>(backendStatus->code) : UCS_OK;
    }

    [[nodiscard]] const nixlUcxEp &
    getEp() const {
        NIXL_ASSERT(ep_ != nullptr);
        return *ep_;
    }

    [[nodiscard]] nixl_status_t
    prepare(size_t data_requests) {
        try {
            requests_.reserve(data_requests);
            if (flushRequest_ == nullptr) {
                flushRequest_ = worker_->acquireFlushRequest(this);
                flushRequest_->retry = retryFlush;
            }
        }
        catch (const std::bad_alloc &) {
            NIXL_ERROR << "request handle " << this << " has no memory to post";
            return NIXL_ERR_BACKEND;
        }
        return NIXL_SUCCESS;
    }

    [[nodiscard]] nixl_status_t
    append(nixl_status_t status, nixlUcxReq req, ucs_status_t failure = UCS_OK) {
        if (status == NIXL_IN_PROG) [[likely]] {
            track(req);
        } else if (status == NIXL_SUCCESS) {
            acceptedAtOnce_ = true;
        } else {
            return failPosting(status, failure);
        }

        return NIXL_SUCCESS;
    }

    /**
     * @brief Flush the bound endpoint and track the flush request
     */
    [[nodiscard]] nixl_status_t
    flush() {
        ucs_status_t failure = UCS_OK;
        NIXL_ASSERT(notif_.empty() == (notifStatus_ == nullptr));
        const bool need_cb = needsCallbacks();
        reportPhase(nixl_trace_phase_t::WIRE_SUBMITTED);
        flushing_.store(need_cb, std::memory_order_relaxed);
        if (need_cb) {
            dataPosted();
        }
        const nixl_status_t status = postFlush(&failure);
        if (need_cb && (status == NIXL_SUCCESS)) {
            flushCompleted(UCS_OK);
        } else if ((status < 0) && !requests_.empty()) {
            return failAfterRequests(failure);
        } else if (status < 0) {
            flushing_.store(false, std::memory_order_relaxed);
            reportPhase(nixl_trace_phase_t::WIRE_COMPLETED, status);
            return failAtOnce(status, failure);
        }

        return NIXL_SUCCESS;
    }

    [[nodiscard]] nixl::ucx::sendCallback
    dataCallback() noexcept {
        return {dataCb, this};
    }

    virtual void
    reportPhase(nixl_trace_phase_t phase, nixl_status_t status = NIXL_SUCCESS) noexcept {
        if (callback_ != nullptr) {
            callback_->phaseChanged(phase, status);
        }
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
        size_t incomplete_reqs = 0;
        for (nixlUcxReq req : requests_) {
            incomplete_reqs += releaseRequest(req);
        }
        if (flushRequest_ != nullptr) {
            detachFlushRequest();
        }
        if (incomplete_reqs != 0) {
            NIXL_WARN << "request handle " << this << " released with " << incomplete_reqs
                      << " requests in progress";
        }
        reset();
    }

    [[nodiscard]] virtual nixl_status_t
    status() {
        if (requests_.empty() && !flushInFlight()) {
            /* No pending transmissions */
            noteFailure(firstFailure_.load(std::memory_order_relaxed));
            if (backendStatus) {
                return failedStatus(failure());
            }
            if (notifStatus_ &&
                (notifStatus_->status.load(std::memory_order_relaxed) == NIXL_IN_PROG)) {
                worker_->progressLoop();
            }
            return notifStatus();
        }

        worker_->progressLoop();
        waitForFlushCallback();
        if (callbacksPending() || flushInFlight()) {
            return NIXL_IN_PROG;
        }

        /* If last request is incomplete, return NIXL_IN_PROG early without
         * checking other requests */
        if (!requests_.empty() && (ucp_request_check_status(requests_.back()) == UCS_INPROGRESS)) {
            return NIXL_IN_PROG;
        }

        noteFailure(firstFailure_.load(std::memory_order_relaxed));
        size_t incomplete_reqs = 0;
        for (nixlUcxReq req : requests_) {
            const ucs_status_t status = ucp_request_check_status(req);
            if (status != UCS_INPROGRESS) [[likely]] {
                noteFailure(status);
                worker_->reqRelease(req);
            } else {
                requests_[incomplete_reqs++] = req;
            }
        }

        requests_.resize(incomplete_reqs);
        if (incomplete_reqs != 0) {
            return NIXL_IN_PROG;
        }
        if (backendStatus) {
            return failedStatus(failure());
        }
        return notifStatus();
    }

    [[nodiscard]] bool
    hasPendingRequests() const noexcept {
        return !requests_.empty() || flushInFlight();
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
    void
    setWorker(nixlUcxWorker *worker) {
        NIXL_ASSERT(worker_ == nullptr || worker == nullptr);
        worker_ = worker;
    }

    [[nodiscard]] ucs_status_t
    takeFailure() noexcept {
        const ucs_status_t taken = failure();
        backendStatus.reset();
        return taken;
    }

    void
    noteFailure(ucs_status_t failure) noexcept {
        if ((failure != UCS_OK) && !backendStatus) {
            backendStatus = nixlBackendStatus{failure, ucs_status_string(failure)};
        }
    }

    virtual void
    failureRecorded(ucs_status_t) noexcept {}

    [[nodiscard]] virtual ucs_status_ptr_t
    flushEndpoint(ucp_send_nbx_callback_t callback, void *user_data, void *request) {
        return ep_->flushNbx(callback, user_data, request);
    }

    [[nodiscard]] nixl_status_t
    failedStatus(ucs_status_t failure) const {
        return checkConnection(nixl::ucx::ucsToNixlStatus(failure));
    }

    nixl_status_t
    sendNotif() {
        NIXL_ASSERT(!notif_.empty());
        ucs_status_t failure = UCS_OK;
        nixl_status_t status;
        try {
            status = getEp().sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR,
                                    std::exchange(notif_, {}),
                                    UCP_AM_SEND_FLAG_EAGER,
                                    notifStatus_,
                                    callback_,
                                    &failure);
        }
        catch (const std::bad_alloc &) {
            failure = UCS_ERR_NO_MEMORY;
            status = NIXL_ERR_BACKEND;
        }
        if ((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG)) {
            reportPhase(nixl_trace_phase_t::NOTIF_SENT);
        }
        if (status == NIXL_IN_PROG) {
            markSignaling();
            if (notifStatus_->unfinished.fetch_sub(1, std::memory_order_acq_rel) != 1) {
                return NIXL_IN_PROG;
            }
            failure = notifStatus_->failure.load(std::memory_order_relaxed);
            status = nixl::ucx::amSendResult(failure);
        }
        notifStatus_->failure.store(failure, std::memory_order_relaxed);
        notifStatus_->status.store(status);
        return status;
    }

private:
    // A post keeps each put or get that UCX did not complete at once; this many fit
    // without allocating.
    static constexpr size_t inline_requests = 16;

    static constexpr std::uint8_t flush_done = 1;
    static constexpr std::uint8_t data_done = 2;
    static constexpr std::uint8_t posting_failed = 4;

    static constexpr std::size_t data_posting = std::numeric_limits<std::size_t>::max();

    static void
    flushRequestCb(void *, ucs_status_t status, void *user_data) {
        completeFlush(*static_cast<nixlUcxFlushRequest *>(user_data), status);
    }

    static void
    completeFlush(nixlUcxFlushRequest &flush, ucs_status_t status) noexcept {
        auto expected = nixl::ucx::flush_state_t::IN_FLIGHT;
        if (!flush.state.compare_exchange_strong(
                expected, nixl::ucx::flush_state_t::COMPLETING, std::memory_order_acq_rel)) {
            flush.state.store(nixl::ucx::flush_state_t::IDLE, std::memory_order_relaxed);
            flush.worker.releaseFlushRequest(&flush);
            return;
        }
        if (status == UCS_ERR_NO_MEMORY) {
            expected = nixl::ucx::flush_state_t::COMPLETING;
            if (flush.state.compare_exchange_strong(
                    expected, nixl::ucx::flush_state_t::RETRYING, std::memory_order_acq_rel)) {
                flush.worker.deferFlush();
            } else {
                flush.state.store(nixl::ucx::flush_state_t::DONE, std::memory_order_release);
            }
            return;
        }
        flush.owner->flushCompleted(status);
        expected = flush.state.load(std::memory_order_acquire);
        while ((expected != nixl::ucx::flush_state_t::DETACHED) &&
               !flush.state.compare_exchange_weak(
                   expected, nixl::ucx::flush_state_t::IDLE, std::memory_order_acq_rel)) {}
        if (expected == nixl::ucx::flush_state_t::DETACHED) {
            flush.state.store(nixl::ucx::flush_state_t::DONE, std::memory_order_release);
        }
    }

    static void
    retryFlush(nixlUcxFlushRequest &flush) noexcept {
        const std::lock_guard posting(flush.posting);
        auto expected = nixl::ucx::flush_state_t::RETRYING;
        if (!flush.state.compare_exchange_strong(
                expected, nixl::ucx::flush_state_t::IN_FLIGHT, std::memory_order_acq_rel)) {
            if ((expected == nixl::ucx::flush_state_t::ABANDONED) &&
                flush.state.compare_exchange_strong(
                    expected, nixl::ucx::flush_state_t::IDLE, std::memory_order_acq_rel)) {
                flush.worker.releaseFlushRequest(&flush);
            }
            return;
        }
        const ucs_status_ptr_t posted = flush.ep->flushNbx(flushRequestCb, &flush, flush.request());
        if (UCS_PTR_IS_PTR(posted)) {
            return;
        }
        const ucs_status_t status = UCS_PTR_STATUS(posted);
        if (status == UCS_ERR_NO_MEMORY) {
            expected = nixl::ucx::flush_state_t::IN_FLIGHT;
            if (flush.state.compare_exchange_strong(
                    expected, nixl::ucx::flush_state_t::RETRYING, std::memory_order_acq_rel)) {
                flush.worker.deferFlush();
                return;
            }
            flush.state.store(nixl::ucx::flush_state_t::IDLE, std::memory_order_relaxed);
            flush.worker.releaseFlushRequest(&flush);
            return;
        }
        completeFlush(flush, status);
    }

    void
    flushCompleted(ucs_status_t status) {
        recordFailure(status);
        if (wireState_.fetch_or(flush_done, std::memory_order_acq_rel) & data_done) {
            completeWire();
        }
    }

    [[nodiscard]] nixl_status_t
    postFlush(ucs_status_t *failure) {
        flushRequest_->ep = ep_;
        flushRequest_->state.store(nixl::ucx::flush_state_t::IN_FLIGHT, std::memory_order_relaxed);
        const ucs_status_ptr_t posted =
            flushEndpoint(flushRequestCb, flushRequest_, flushRequest_->request());
        if (UCS_PTR_IS_PTR(posted)) {
            NIXL_ASSERT(posted == flushRequest_->request());
            return NIXL_IN_PROG;
        }
        const ucs_status_t status = UCS_PTR_STATUS(posted);
        if (status == UCS_ERR_NO_MEMORY) {
            flushRequest_->state.store(nixl::ucx::flush_state_t::RETRYING,
                                       std::memory_order_release);
            flushRequest_->worker.deferFlush();
            return NIXL_IN_PROG;
        }
        flushRequest_->state.store(nixl::ucx::flush_state_t::IDLE, std::memory_order_relaxed);
        *failure = status;
        return nixl::ucx::ucsToNixlStatus(status);
    }

    void
    waitForFlushCallback() const noexcept {
        while ((flushRequest_ != nullptr) &&
               (flushRequest_->state.load(std::memory_order_acquire) ==
                nixl::ucx::flush_state_t::SIGNALING)) {
            std::this_thread::yield();
        }
    }

    void
    markSignaling() noexcept {
        if (flushRequest_ != nullptr) {
            auto expected = nixl::ucx::flush_state_t::COMPLETING;
            flushRequest_->state.compare_exchange_strong(
                expected, nixl::ucx::flush_state_t::SIGNALING, std::memory_order_acq_rel);
        }
    }

    [[nodiscard]] bool
    flushInFlight() const noexcept {
        return (flushRequest_ != nullptr) &&
            (flushRequest_->state.load(std::memory_order_acquire) !=
             nixl::ucx::flush_state_t::IDLE);
    }

    void
    detachFlushRequest() noexcept {
        auto state = flushRequest_->state.load(std::memory_order_acquire);
        while (true) {
            switch (state) {
            case nixl::ucx::flush_state_t::IN_FLIGHT:
                if (flushRequest_->state.compare_exchange_weak(
                        state, nixl::ucx::flush_state_t::DETACHED, std::memory_order_acq_rel)) {
                    const std::lock_guard posting(flushRequest_->posting);
                    flushRequest_ = nullptr;
                    return;
                }
                break;
            case nixl::ucx::flush_state_t::RETRYING:
                if (flushRequest_->state.compare_exchange_weak(
                        state, nixl::ucx::flush_state_t::ABANDONED, std::memory_order_acq_rel)) {
                    flushRequest_->worker.deferFlush();
                    flushRequest_ = nullptr;
                    return;
                }
                break;
            case nixl::ucx::flush_state_t::COMPLETING:
            case nixl::ucx::flush_state_t::SIGNALING:
                if (flushRequest_->state.compare_exchange_weak(
                        state, nixl::ucx::flush_state_t::DETACHED, std::memory_order_acq_rel)) {
                    while (flushRequest_->state.load(std::memory_order_acquire) !=
                           nixl::ucx::flush_state_t::DONE) {
                        std::this_thread::yield();
                    }
                    flushRequest_->state.store(nixl::ucx::flush_state_t::IDLE,
                                               std::memory_order_relaxed);
                    return;
                }
                break;
            default:
                return;
            }
        }
    }

    void
    returnFlushRequest() noexcept {
        if (flushRequest_ == nullptr) {
            return;
        }
        detachFlushRequest();
        if (flushRequest_ != nullptr) {
            flushRequest_->worker.releaseFlushRequest(flushRequest_);
            flushRequest_ = nullptr;
        }
    }

    static void
    dataCb(void *, ucs_status_t status, void *user_data) {
        const auto handle = static_cast<nixlUcxBackendReqH *>(user_data);
        handle->recordFailure(status);
        if ((handle->dataUnfinished_.fetch_sub(1, std::memory_order_acq_rel) == 1) &&
            (handle->wireState_.fetch_or(data_done, std::memory_order_acq_rel) & flush_done)) {
            handle->completeWire();
        }
    }

    [[nodiscard]] bool
    needsCallbacks() const noexcept {
        return !notif_.empty() || (callback_ != nullptr);
    }

    void
    recordFailure(ucs_status_t status) noexcept {
        if (status != UCS_OK) {
            ucs_status_t expected = UCS_OK;
            if (firstFailure_.compare_exchange_strong(
                    expected, status, std::memory_order_relaxed)) {
                failureRecorded(status);
            }
        }
    }

    void
    dataPosted() noexcept {
        const std::size_t hold = data_posting - requests_.size();
        if (dataUnfinished_.fetch_sub(hold, std::memory_order_acq_rel) == hold) {
            wireState_.fetch_or(data_done, std::memory_order_acq_rel);
        }
    }

    void
    track(nixlUcxReq req) {
        NIXL_ASSERT(requests_.size() < requests_.capacity());
        requests_.push_back(req);
    }

    [[nodiscard]] nixl_status_t
    failAfterRequests(ucs_status_t failure) {
        NIXL_ASSERT(failure != UCS_OK);
        flushCompleted(failure);
        return NIXL_IN_PROG;
    }

    [[nodiscard]] nixl_status_t
    failPosting(nixl_status_t status, ucs_status_t failure) {
        NIXL_ASSERT(failure != UCS_OK);
        if (requests_.empty() && !acceptedAtOnce_) {
            return failAtOnce(status, failure);
        }
        const bool need_cb = needsCallbacks();
        recordFailure(failure);
        if (need_cb) {
            flushing_.store(true, std::memory_order_relaxed);
            wireState_.fetch_or(posting_failed, std::memory_order_relaxed);
            dataPosted();
        }
        ucs_status_t flush_failure = UCS_OK;
        const nixl_status_t flushed = postFlush(&flush_failure);
        if ((flushed != NIXL_IN_PROG) && requests_.empty()) {
            flushing_.store(false, std::memory_order_relaxed);
            return failAtOnce(status, failure);
        }
        if (flushed != NIXL_IN_PROG) {
            flushCompleted(flush_failure);
        }
        return NIXL_IN_PROG;
    }

    [[nodiscard]] nixl_status_t
    failAtOnce(nixl_status_t status, ucs_status_t failure) {
        noteFailure(failure);
        release();
        return status;
    }

    void
    completeWire() {
        const ucs_status_t failure = firstFailure_.load(std::memory_order_relaxed);
        nixl_status_t result =
            (failure == UCS_OK) ? NIXL_SUCCESS : nixl::ucx::ucsToNixlStatus(failure);
        if (!(wireState_.load(std::memory_order_relaxed) & posting_failed)) {
            reportPhase(nixl_trace_phase_t::WIRE_COMPLETED, result);
        }
        if ((result == NIXL_SUCCESS) && !notif_.empty()) {
            result = sendNotif();
            if (result == NIXL_IN_PROG) {
                // The send callback calls the request callback
                flushing_.store(false, std::memory_order_release);
                return;
            }
        }
        if (callback_ != nullptr) {
            markSignaling();
            callback_->completed(result);
        }
        flushing_.store(false, std::memory_order_release);
    }

    [[nodiscard]] bool
    callbacksPending() const noexcept {
        return flushing_.load(std::memory_order_acquire) ||
            ((callback_ != nullptr) && notif_.empty() && notifStatus_ &&
             (notifStatus_->status.load(std::memory_order_acquire) == NIXL_IN_PROG));
    }

    [[nodiscard]] nixl_status_t
    notifStatus() {
        if (!notifStatus_) {
            return NIXL_SUCCESS;
        }

        const nixl_status_t status = notifStatus_->status.load(std::memory_order_acquire);
        if ((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG)) {
            return status;
        }

        noteFailure(notifStatus_->failure.load(std::memory_order_relaxed));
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
        notifStatus_.reset();
        notif_.clear();
        conn_.reset();
        ep_ = nullptr;
    }

    [[nodiscard]] nixl_status_t
    checkConnection(const nixl_status_t status = NIXL_SUCCESS) const {
        NIXL_ASSERT(ep_ != nullptr);
        const nixl_status_t conn_status = ep_->checkTxState();
        return (conn_status != NIXL_SUCCESS) ? conn_status : status;
    }

#ifdef HAVE_UCX_SGL_API
    std::optional<nixl::ucx::sglXfer> sgl_;
#endif

    // Keeps the connection (which owns the endpoint) alive for the lifetime
    // of the request handle.
    ucx_connection_ptr_t conn_;
    // Resolved endpoint over which data and notifications are sent.
    const nixlUcxEp *ep_ = nullptr;
    absl::InlinedVector<nixlUcxReq, inline_requests> requests_;
    nixlUcxWorker *worker_ = nullptr;
    std::string notif_;
    // Status of the notification send, shared with that send; null without a notification.
    std::shared_ptr<nixl::ucx::amSendStatus> notifStatus_;
    nixlBackendReqCallback *callback_ = nullptr;
    nixlUcxFlushRequest *flushRequest_ = nullptr;
    bool acceptedAtOnce_ = false;
    std::atomic<bool> flushing_ = false;
    std::atomic<std::size_t> dataUnfinished_ = 0;
    std::atomic<ucs_status_t> firstFailure_ = UCS_OK;
    std::atomic<std::uint8_t> wireState_ = 0;
};

#endif // NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H
