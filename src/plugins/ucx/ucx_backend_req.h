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

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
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

    void
    init(const ucx_connection_ptr_t &conn, const nixlUcxEp &ep) {
        NIXL_ASSERT(requests_.empty());
        conn_ = conn;
        ep_ = &ep;
        if (notif_.empty()) {
            notifStatus_.reset();
        }
        backendStatus.reset();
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
    append(nixl_status_t status, nixlUcxReq req, ucs_status_t failure = UCS_OK) {
        if (status == NIXL_IN_PROG) [[likely]] {
            requests_.push_back(req);
        } else if (status != NIXL_SUCCESS) {
            noteFailure(failure);
            // Error. Release all previously initiated ops and exit:
            release();
            return status;
        }

        return NIXL_SUCCESS;
    }

    /**
     * @brief Flush the bound endpoint and track the flush request
     */
    [[nodiscard]] nixl_status_t
    flush() {
        nixlUcxReq req = nullptr;
        ucs_status_t failure = UCS_OK;
        const bool has_notif = !notif_.empty();
        NIXL_ASSERT(has_notif == (notifStatus_ != nullptr));
        const bool need_cb = has_notif || (callback_ != nullptr);
        reportPhase(nixl_trace_phase_t::WIRE_SUBMITTED);
        flushing_.store(need_cb, std::memory_order_relaxed);
        wireFailure_ = UCS_OK;
        if (need_cb) {
            requests_.reserve(requests_.size() + 1);
            dataRequests_ = {requests_.data(), requests_.size()};
        }
        const nixl_status_t status = ep_->flushEp(req, need_cb ? flushCb : nullptr, this, &failure);
        if (need_cb && (status == NIXL_SUCCESS)) {
            flushedAtOnce();
        } else if (status < 0) {
            flushing_.store(false, std::memory_order_relaxed);
            reportPhase(nixl_trace_phase_t::WIRE_COMPLETED, status);
        }

        return append(status, req, failure);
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
        if (recheck_) {
            {
                const std::lock_guard lock(recheck_->mutex);
                recheck_->handle = nullptr;
            }
            recheck_.reset();
        }
        size_t incomplete_reqs = 0;
        for (nixlUcxReq req : requests_) {
            incomplete_reqs += releaseRequest(req);
        }
        if (incomplete_reqs != 0) {
            NIXL_WARN << "request handle " << this << " released with " << incomplete_reqs
                      << " requests in progress";
        }
        reset();
    }

    [[nodiscard]] virtual nixl_status_t
    status() {
        if (requests_.empty()) {
            /* No pending transmissions */
            if (notifStatus_ &&
                (notifStatus_->status.load(std::memory_order_relaxed) == NIXL_IN_PROG)) {
                worker_->progressLoop();
            }
            return notifStatus();
        }

        worker_->progressLoop();
        if (callbacksPending()) {
            return NIXL_IN_PROG;
        }
        if (wireFailure_ != UCS_OK) {
            noteFailure(wireFailure_);
            return checkConnection(nixl::ucx::ucsToNixlStatus(wireFailure_));
        }

        /* If last request is incomplete, return NIXL_IN_PROG early without
         * checking other requests */
        nixlUcxReq req = requests_.back();
        const nixl_status_t ret = nixl::ucx::ucsToNixlStatus(ucp_request_check_status(req));
        if (ret == NIXL_IN_PROG) {
            return NIXL_IN_PROG;
        } else if (ret != NIXL_SUCCESS) {
            noteFailure(ucp_request_check_status(req));
            return checkConnection(ret);
        }

        /* Last request completed successfully, all the others must be in the
         * same state. TODO: remove extra checks? */
        size_t incomplete_reqs = 0;
        nixl_status_t out_ret = NIXL_SUCCESS;
        for (nixlUcxReq req : requests_) {
            const nixl_status_t ret = nixl::ucx::ucsToNixlStatus(ucp_request_check_status(req));
            if (ret == NIXL_SUCCESS) [[likely]] {
                worker_->reqRelease(req);
            } else if (ret == NIXL_IN_PROG) {
                if (out_ret == NIXL_SUCCESS) {
                    out_ret = NIXL_IN_PROG;
                }
                requests_[incomplete_reqs++] = req;
            } else {
                // Any other ret value is ERR and will be returned
                noteFailure(ucp_request_check_status(req));
                worker_->reqRelease(req);
                out_ret = checkConnection(ret);
            }
        }

        requests_.resize(incomplete_reqs);
        return (out_ret == NIXL_SUCCESS) ? notifStatus() : out_ret;
    }

    [[nodiscard]] bool
    hasPendingRequests() const noexcept {
        return !requests_.empty();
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

    nixl_status_t
    sendNotif() {
        NIXL_ASSERT(!notif_.empty());
        ucs_status_t failure = UCS_OK;
        nixl_status_t status = getEp().sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR,
                                              std::exchange(notif_, {}),
                                              UCP_AM_SEND_FLAG_EAGER,
                                              notifStatus_,
                                              callback_,
                                              &failure);
        if ((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG)) {
            reportPhase(nixl_trace_phase_t::NOTIF_SENT);
        }
        if (status == NIXL_IN_PROG) {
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
    // A post keeps its flush request and each put or get that UCX did not complete at
    // once; this many fit without allocating.
    static constexpr size_t inline_requests = 16;

    static void
    flushCb(void *, ucs_status_t status, void *user_data) {
        const auto handle = static_cast<nixlUcxBackendReqH *>(user_data);
        if (status == UCS_OK) {
            handle->checkData(false);
        } else {
            handle->completeWire(status);
        }
    }

    struct recheckState {
        std::mutex mutex;
        nixlUcxBackendReqH *handle;
    };

    static void
    recheckCb(void *request, ucs_status_t, void *user_data) {
        const std::unique_ptr<std::shared_ptr<recheckState>> state(
            static_cast<std::shared_ptr<recheckState> *>(user_data));
        ucp_request_free(request);
        const std::lock_guard lock((*state)->mutex);
        if ((*state)->handle != nullptr) {
            (*state)->handle->checkData(true);
        }
    }

    void
    flushedAtOnce() {
        const auto pending = std::ranges::partition(dataRequests_, [](nixlUcxReq req) {
            return ucp_request_check_status(req) != UCS_INPROGRESS;
        });
        const std::span<nixlUcxReq> completed(dataRequests_.begin(), pending.begin());
        if (!completed.empty()) {
            worker_->progress();
        }
        const ucs_status_t failure = scanData(completed).failure;
        if ((failure == UCS_OK) && !pending.empty()) {
            recheckData();
            return;
        }
        completeWire(failure);
    }

    void
    recheckData() {
        if (!recheck_) {
            recheck_ = std::make_shared<recheckState>();
            recheck_->handle = this;
        }
        auto state = std::make_unique<std::shared_ptr<recheckState>>(recheck_);
        ucp_request_param_t param;
        param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
        param.cb.send = recheckCb;
        param.user_data = state.get();
        if (UCS_PTR_IS_PTR(ucp_worker_flush_nbx(worker_->get(), &param))) {
            static_cast<void>(state.release());
        } else {
            checkData(true);
        }
    }

    struct dataState {
        ucs_status_t failure = UCS_OK;
        bool pending = false;
    };

    [[nodiscard]] static dataState
    scanData(std::span<const nixlUcxReq> requests) noexcept {
        dataState state;
        for (const nixlUcxReq req : requests) {
            const ucs_status_t status = ucp_request_check_status(req);
            if (status == UCS_INPROGRESS) {
                state.pending = true;
            } else if (status != UCS_OK) {
                state.failure = status;
                break;
            }
        }
        return state;
    }

    void
    checkData(bool rechecked) {
        const auto [failure, pending] = scanData(dataRequests_);
        if ((failure == UCS_OK) && pending && !rechecked) {
            recheckData();
            return;
        }
        completeWire(failure);
    }

    void
    completeWire(ucs_status_t failure) {
        wireFailure_ = failure;
        nixl_status_t result =
            (failure == UCS_OK) ? NIXL_SUCCESS : nixl::ucx::ucsToNixlStatus(failure);
        reportPhase(nixl_trace_phase_t::WIRE_COMPLETED, result);
        if ((result == NIXL_SUCCESS) && !notif_.empty()) {
            result = sendNotif();
            if (result == NIXL_IN_PROG) {
                // The send callback calls the request callback
                flushing_.store(false, std::memory_order_release);
                return;
            }
        }
        if (callback_ != nullptr) {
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
    std::atomic<bool> flushing_ = false;
    std::span<nixlUcxReq> dataRequests_;
    std::shared_ptr<recheckState> recheck_;
    ucs_status_t wireFailure_ = UCS_OK;
};

#endif // NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H
