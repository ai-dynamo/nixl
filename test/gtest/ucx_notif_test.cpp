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
#include "common.h"
#include "common/hw_info.h"
#include "ucx_backend_req.h"
#include "ucx_utils.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Far more than the sockets take from an idle receiver: about 256 KiB with the
// 64 KiB buffers set below
constexpr size_t large_payload_size = 16 * 1024 * 1024;

using event_t = std::pair<std::string, nixl_status_t>;

class recordingCallback final : public nixlBackendReqCallback {
public:
    void
    completed(nixl_status_t status) override {
        events.emplace_back("completed", status);
        if (onCompleted) {
            onCompleted();
        }
    }

    void
    phaseChanged(nixl_trace_phase_t phase, nixl_status_t status) noexcept override {
        if (onPhase) {
            onPhase(phase);
        }
        events.emplace_back(toStringView(phase), status);
    }

    std::function<void(nixl_trace_phase_t)> onPhase;
    std::function<void()> onCompleted;
    std::vector<event_t> events;
};

struct heldFlush {
    void
    complete(ucs_status_t status) const {
        callback(request, status, data);
    }

    ucp_send_nbx_callback_t callback = nullptr;
    void *data = nullptr;
    void *request = nullptr;
};

struct postedData {
    [[nodiscard]] bool
    done() const noexcept {
        return status.load() != UCS_INPROGRESS;
    }

    static void
    completed(void *request, ucs_status_t status, void *user_data) {
        auto *const posted = static_cast<postedData *>(user_data);
        posted->status.store(status);
        posted->forward.function(request, status, posted->forward.data);
    }

    nixl::ucx::sendCallback forward;
    std::atomic<ucs_status_t> status = UCS_INPROGRESS;
};

class noticingTransfer final : public nixlUcxBackendReqH {
public:
    using nixlUcxBackendReqH::nixlUcxBackendReqH;

    [[nodiscard]] heldFlush
    held() const noexcept {
        return held_;
    }

    bool noticed = false;
    bool refuseFlush = false;
    bool rejectFlush = false;
    bool failFlush = false;
    bool holdFlush = false;

protected:
    void
    failureRecorded(ucs_status_t) noexcept override {
        noticed = true;
    }

    [[nodiscard]] ucs_status_ptr_t
    flushEndpoint(ucp_send_nbx_callback_t callback, void *user_data, void *request) override {
        if (std::exchange(refuseFlush, false)) {
            return UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);
        }
        if (std::exchange(rejectFlush, false)) {
            return UCS_STATUS_PTR(UCS_ERR_CONNECTION_RESET);
        }
        if (std::exchange(holdFlush, false)) {
            held_ = {callback, user_data, request};
            return static_cast<ucs_status_ptr_t>(request);
        }
        if (std::exchange(failFlush, false)) {
            held_ = {callback, user_data, request};
            return nixlUcxBackendReqH::flushEndpoint(outOfMemory, this, request);
        }
        return nixlUcxBackendReqH::flushEndpoint(callback, user_data, request);
    }

private:
    static void
    outOfMemory(void *request, ucs_status_t, void *user_data) {
        const heldFlush &held = static_cast<noticingTransfer *>(user_data)->held_;
        held.callback(request, UCS_ERR_NO_MEMORY, held.data);
    }

    heldFlush held_;
};

// A sender and a receiver worker of one UCX context, and a transfer with no
// data and a large notification. The flush of the transfer completes without
// the receiver, and the idle receiver then holds back the send of the
// notification.
class ucxNotification : public ::testing::Test {
protected:
    void
    SetUp() override {
        // On a host with NVIDIA GPUs, NIXL rejects transports without CUDA support
        const std::string tls =
            (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy";
        env_.addVar("UCX_TLS", tls);
        env_.addVar("UCX_ZCOPY_THRESH", zcopyThresh());
        // Small socket buffers keep a large send in progress while the
        // receiver does not progress
        env_.addVar("UCX_TCP_SNDBUF", "65536");
        env_.addVar("UCX_TCP_RCVBUF", "65536");
        context_ = std::make_unique<nixlUcxContext>(
            std::vector<std::string>{}, false, 2, syncMode(), 0, "");
        receiver_ = std::make_unique<nixlUcxWorker>(*context_);
        ASSERT_EQ(UCS_OK,
                  receiver_->regAmCallback(nixl::ucx::am_cb_op_t::NOTIF_STR, receive, &received_));
        sender_ = std::make_unique<nixlUcxWorker>(*context_);
        auto address = receiver_->epAddr();
        ep_ = sender_->connect(address.data());
        ASSERT_NE(nullptr, ep_);
        ASSERT_NO_FATAL_FAILURE(establish());
    }

    void
    TearDown() override {
        callback_.onPhase = nullptr;
        callback_.onCompleted = nullptr;
        if (UCS_PTR_IS_PTR(heldSend_)) {
            static_cast<void>(waitUntil([&] {
                sender_->progress();
                if (receiver_) {
                    receiver_->progress();
                }
                return ucp_request_check_status(heldSend_) != UCS_INPROGRESS;
            }));
            ucp_request_free(heldSend_);
        }
        if (UCS_PTR_IS_PTR(unrelatedSend_)) {
            unrelatedEp_.reset();
            static_cast<void>(waitUntil([&] {
                sender_->progress();
                return ucp_request_check_status(unrelatedSend_) != UCS_INPROGRESS;
            }));
            ucp_request_free(unrelatedSend_);
        }
    }

    // UCX_ZCOPY_THRESH of the sends: the notification is sent zero-copy
    [[nodiscard]] virtual std::string
    zcopyThresh() const {
        return "0";
    }

    [[nodiscard]] virtual nixl_thread_sync_t
    syncMode() const {
        return nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE;
    }

    template<typename Predicate>
    bool
    waitUntil(Predicate predicate) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do {
            if (predicate()) {
                return true;
            }
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    // Progress both workers until the receiver has the payload
    void
    progressUntilReceived(const std::string &payload) {
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            receiver_->progress();
            return received_.size() == payload.size();
        }));
        EXPECT_TRUE(payload == received_)
            << "expected bytes=" << payload.size() << ", received bytes=" << received_.size();
    }

    // Start the transfer, and wait until only the send of its notification
    // is in progress. Skips the test where the sockets take a large send
    // without the receiver: there is nothing to hold.
    void
    holdNotification(const std::string &payload, nixlBackendReqCallback *callback = nullptr) {
        ASSERT_NO_FATAL_FAILURE(startTransfer(payload, callback));
        if (IsSkipped()) {
            return;
        }
        nixl_status_t status = NIXL_IN_PROG;
        ASSERT_TRUE(waitUntil([&] {
            status = transfer_->status();
            return (status != NIXL_IN_PROG) || !transfer_->hasPendingRequests();
        }));
        ASSERT_EQ(NIXL_IN_PROG, status);
        ASSERT_EQ(NIXL_IN_PROG, transfer_->status());
    }

    void
    startTransfer(const std::string &payload, nixlBackendReqCallback *callback) {
        ASSERT_NO_FATAL_FAILURE(createTransfer(payload, callback));
        if (IsSkipped()) {
            return;
        }
        ASSERT_NO_FATAL_FAILURE(flushTransfer());
    }

    void
    createTransfer(const std::string &payload, nixlBackendReqCallback *callback) {
        ASSERT_EQ(large_payload_size, payload.size());
        ASSERT_NO_FATAL_FAILURE(createPolledTransfer());
        if (IsSkipped()) {
            return;
        }
        transfer_->setCallback(callback);
        transfer_->setNotif(std::string(payload));
    }

    void
    createPolledTransfer() {
        if (!heldBack_) {
            GTEST_SKIP() << "the sockets take a send of " << large_payload_size
                         << " bytes without the receiver";
        }
        ASSERT_NO_FATAL_FAILURE(newTransfer());
    }

    void
    newTransfer(nixlBackendReqCallback *callback = nullptr) {
        noticing_ = new noticingTransfer(sender_.get());
        transfer_.reset(noticing_);
        ASSERT_NO_FATAL_FAILURE(initTransfer());
        transfer_->setCallback(callback);
    }

    void
    initTransfer() {
        transfer_->init({}, *ep_);
        ASSERT_EQ(NIXL_SUCCESS, transfer_->prepare());
    }

    void
    createTransferWithoutNotification(nixlBackendReqCallback *callback) {
        ASSERT_NO_FATAL_FAILURE(createPolledTransfer());
        if (IsSkipped()) {
            return;
        }
        transfer_->setCallback(callback);
    }

    [[nodiscard]] bool
    failureNoticed() const {
        return noticing_->noticed;
    }

    void
    refuseFlushForMemory() {
        noticing_->refuseFlush = true;
    }

    void
    rejectFlush() {
        noticing_->rejectFlush = true;
    }

    void
    failFlushForMemory() {
        noticing_->failFlush = true;
    }

    void
    holdFlush() {
        noticing_->holdFlush = true;
    }

    [[nodiscard]] heldFlush
    heldTransferFlush() const {
        return noticing_->held();
    }

    [[nodiscard]] std::size_t
    idleFlushes() const {
        return sender_->flushPool().available();
    }

    void
    flushTransfer() {
        ASSERT_EQ(NIXL_SUCCESS, transfer_->flush());
    }

    [[nodiscard]] nixl_status_t
    flushTransferStatus() {
        return transfer_->flush();
    }

    [[nodiscard]] nixl_status_t
    appendFailedData(ucs_status_t failure) {
        return transfer_->append(nixl::ucx::ucsToNixlStatus(failure), failure);
    }

    void
    sendToIdleWorker() {
        idle_ = std::make_unique<nixlUcxWorker>(*context_);
        ASSERT_EQ(UCS_OK,
                  idle_->regAmCallback(nixl::ucx::am_cb_op_t::NOTIF_STR, receive, &idleReceived_));
        auto address = idle_->epAddr();
        idleEp_ = sender_->connect(address.data());
        ASSERT_NE(nullptr, idleEp_);
        ASSERT_NO_FATAL_FAILURE(postData(*idleEp_, idleSend_));
    }

    void
    holdUnrelatedSend() {
        unrelated_ = std::make_unique<nixlUcxWorker>(*context_);
        auto address = unrelated_->epAddr();
        unrelatedEp_ = sender_->connect(address.data());
        ASSERT_NE(nullptr, unrelatedEp_);
        ucp_request_param_t param;
        param.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
        param.flags = UCP_AM_SEND_FLAG_EAGER;
        unrelatedSend_ = ucp_am_send_nbx(unrelatedEp_->getEp(),
                                         unsigned(nixl::ucx::am_cb_op_t::NOTIF_STR),
                                         nullptr,
                                         0,
                                         idlePayload_.data(),
                                         idlePayload_.size(),
                                         &param);
        ASSERT_TRUE(UCS_PTR_IS_PTR(unrelatedSend_));
    }

    [[nodiscard]] bool
    unrelatedSendHeld() const {
        return ucp_request_check_status(unrelatedSend_) == UCS_INPROGRESS;
    }

    [[nodiscard]] bool
    transferPending() const {
        return transfer_->hasPendingRequests();
    }

    void
    repostTransfer(const std::string &payload) {
        transfer_->setCallback(&callback_);
        transfer_->setNotif(std::string(payload));
        ASSERT_NO_FATAL_FAILURE(initTransfer());
        ASSERT_NO_FATAL_FAILURE(flushTransfer());
    }

    void
    sendToReceiver() {
        postedData *posted = nullptr;
        ASSERT_NO_FATAL_FAILURE(postData(*ep_, posted));
    }

    void
    sendSmallToReceiver() {
        const nixl_status_t status =
            ep_->sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR, "x", UCP_AM_SEND_FLAG_EAGER);
        ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
        ASSERT_NO_FATAL_FAILURE(acceptDataAtOnce());
    }

    void
    acceptDataAtOnce() {
        ASSERT_EQ(NIXL_SUCCESS, transfer_->append(NIXL_SUCCESS));
    }

    void
    completeHeldSend() {
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            receiver_->progress();
            return ucp_request_check_status(heldSend_) != UCS_INPROGRESS;
        }));
        EXPECT_EQ(UCS_OK, ucp_request_check_status(heldSend_));
        nixlUcxReq request = nullptr;
        const nixl_status_t flushed = ep_->flushEp(request);
        ASSERT_TRUE((flushed == NIXL_SUCCESS) || (flushed == NIXL_IN_PROG));
        if (flushed == NIXL_IN_PROG) {
            ASSERT_TRUE(waitUntil([&] {
                sender_->progress();
                receiver_->progress();
                return ucp_request_check_status(request) != UCS_INPROGRESS;
            }));
            sender_->reqRelease(request);
        }
    }

    void
    holdSendToReceiver() {
        ucp_request_param_t param;
        param.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
        param.flags = UCP_AM_SEND_FLAG_EAGER;
        heldSend_ = ucp_am_send_nbx(ep_->getEp(),
                                    unsigned(nixl::ucx::am_cb_op_t::NOTIF_STR),
                                    nullptr,
                                    0,
                                    idlePayload_.data(),
                                    idlePayload_.size(),
                                    &param);
        ASSERT_TRUE(UCS_PTR_IS_PTR(heldSend_));
    }

    void
    receiveSentData() {
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            receiver_->progress();
            return received_.size() == idlePayload_.size();
        }));
        EXPECT_TRUE(received_ == idlePayload_);
        received_.clear();
    }

    void
    appendCanceledSend() {
        nixlUcxWorker idle(*context_);
        auto address = idle.epAddr();
        std::unique_ptr<nixlUcxEp> ep = sender_->connect(address.data());
        ASSERT_NE(nullptr, ep);
        postedData *posted = nullptr;
        ASSERT_NO_FATAL_FAILURE(postData(*ep, posted));
        ep.reset();
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            return posted->done();
        }));
        canceledFailure_ = posted->status.load();
    }

    void
    postData(const nixlUcxEp &ep, postedData *&posted) {
        posted = &posted_.emplace_back();
        posted->forward = transfer_->dataCallback();
        ucp_request_param_t param;
        param.op_attr_mask =
            UCP_OP_ATTR_FIELD_FLAGS | UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
        param.flags = UCP_AM_SEND_FLAG_EAGER;
        param.cb.send = postedData::completed;
        param.user_data = posted;
        const ucs_status_ptr_t request = ucp_am_send_nbx(ep.getEp(),
                                                         unsigned(nixl::ucx::am_cb_op_t::NOTIF_STR),
                                                         nullptr,
                                                         0,
                                                         idlePayload_.data(),
                                                         idlePayload_.size(),
                                                         &param);
        ASSERT_TRUE(UCS_PTR_IS_PTR(request));
        ASSERT_EQ(NIXL_SUCCESS, transfer_->append(NIXL_IN_PROG));
    }

    void
    cancelIdleSend() {
        idleEp_.reset();
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            return idleSend_->done();
        }));
    }

    void
    completeIdleSend() {
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            idle_->progress();
            return idleSend_->done() && (idleReceived_.size() == idlePayload_.size());
        }));
        EXPECT_EQ(UCS_OK, idleSend_->status.load());
        EXPECT_TRUE(idleReceived_ == idlePayload_);
    }

    void
    progressReceiver() {
        receiver_->progress();
    }

    void
    progressSender() {
        sender_->progress();
    }

    void
    progressWorkers() {
        sender_->progress();
        receiver_->progress();
    }

    void
    destroyReceiver() {
        receiver_.reset();
    }

    void
    failEndpoint() {
        destroyReceiver();
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            return ep_->checkTxState() != NIXL_SUCCESS;
        }));
    }

    [[nodiscard]] nixl_status_t
    transferStatus() {
        return transfer_->status();
    }

    [[nodiscard]] ucs_status_t
    transferFailure() const {
        return transfer_->failure();
    }

    [[nodiscard]] ucs_status_t
    canceledFailure() const {
        return canceledFailure_;
    }

    // Release the transfer and destroy it, as the engine does
    void
    releaseTransfer() {
        transfer_.reset();
    }

    void
    deferOtherFlushForMemory() {
        auto *const other = new noticingTransfer(sender_.get());
        otherTransfer_.reset(other);
        other->init({}, *ep_);
        ASSERT_EQ(NIXL_SUCCESS, other->prepare());
        other->refuseFlush = true;
        ASSERT_EQ(NIXL_SUCCESS, other->flush());
        EXPECT_TRUE(other->hasPendingRequests());
    }

    void
    releaseOtherTransfer() {
        otherTransfer_.reset();
    }

private:
    static ucs_status_t
    receive(void *arg,
            const void *,
            size_t,
            void *data,
            size_t length,
            const ucp_am_recv_param_t *) {
        static_cast<std::string *>(arg)->append(static_cast<const char *>(data), length);
        return UCS_OK;
    }

    // Whether the sockets hold back a large send while the receiver does not
    // progress, seen on a plain UCP send rather than on the transfer under test
    void
    probeHold() {
        const std::string payload(large_payload_size, 'p');
        ucp_request_param_t param;
        param.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
        param.flags = UCP_AM_SEND_FLAG_EAGER;
        const ucs_status_ptr_t request = ucp_am_send_nbx(ep_->getEp(),
                                                         unsigned(nixl::ucx::am_cb_op_t::NOTIF_STR),
                                                         nullptr,
                                                         0,
                                                         payload.data(),
                                                         payload.size(),
                                                         &param);
        ASSERT_FALSE(UCS_PTR_IS_ERR(request)) << ucs_status_string(UCS_PTR_STATUS(request));
        const auto in_progress = [request] {
            return UCS_PTR_IS_PTR(request) && (ucp_request_check_status(request) == UCS_INPROGRESS);
        };
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        while (in_progress() && (std::chrono::steady_clock::now() < deadline)) {
            sender_->progress();
        }
        heldBack_ = in_progress();
        progressUntilReceived(payload);
        if (UCS_PTR_IS_PTR(request)) {
            EXPECT_EQ(UCS_OK, ucp_request_check_status(request));
            ucp_request_free(request);
        }
        received_.clear();
    }

    // Exchange a message, see whether the sockets hold back a large send, then
    // leave the receiver idle
    void
    establish() {
        const nixl_status_t status =
            ep_->sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR, "ready", UCP_AM_SEND_FLAG_EAGER);
        ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
        ASSERT_NO_FATAL_FAILURE(progressUntilReceived("ready"));
        received_.clear();
        ASSERT_NO_FATAL_FAILURE(probeHold());
        // A TCP flush after a send waits for the peer. Flush now, so that a
        // flush with no sends after this one completes without the receiver.
        nixlUcxReq req;
        const nixl_status_t flushed = ep_->flushEp(req);
        ASSERT_TRUE(flushed == NIXL_SUCCESS || flushed == NIXL_IN_PROG);
        if (flushed == NIXL_IN_PROG) {
            ASSERT_TRUE(waitUntil([&] {
                sender_->progress();
                receiver_->progress();
                return ucp_request_check_status(req) != UCS_INPROGRESS;
            }));
            EXPECT_EQ(UCS_OK, ucp_request_check_status(req));
            sender_->reqRelease(req);
        }
        received_.clear();
    }

    // Releases a transfer and then destroys it, as the engine does
    struct transferDeleter {
        void
        operator()(nixlUcxBackendReqH *transfer) const {
            transfer->release();
            delete transfer;
        }
    };

protected:
    recordingCallback callback_;

private:
    gtest::ScopedEnv env_;
    std::string received_;
    std::string idleReceived_;
    const std::string idlePayload_ = std::string(large_payload_size, 'd');
    // Whether the sockets hold back a large send while the receiver does not
    // progress
    bool heldBack_ = false;
    std::deque<postedData> posted_;
    std::unique_ptr<nixlUcxContext> context_;
    std::unique_ptr<nixlUcxWorker> receiver_;
    std::unique_ptr<nixlUcxWorker> sender_;
    std::unique_ptr<nixlUcxWorker> idle_;
    std::unique_ptr<nixlUcxWorker> unrelated_;
    std::unique_ptr<nixlUcxEp> ep_;
    std::unique_ptr<nixlUcxEp> idleEp_;
    std::unique_ptr<nixlUcxEp> unrelatedEp_;
    postedData *idleSend_ = nullptr;
    nixlUcxReq unrelatedSend_ = nullptr;
    nixlUcxReq heldSend_ = nullptr;
    ucs_status_t canceledFailure_ = UCS_OK;
    noticingTransfer *noticing_ = nullptr;
    // Released before the endpoint and the worker go, also when a failed
    // assertion ends a test early: a flush in progress must not call back
    // into a destroyed transfer
    std::unique_ptr<nixlUcxBackendReqH, transferDeleter> transfer_;
    std::unique_ptr<nixlUcxBackendReqH, transferDeleter> otherTransfer_;
};

TEST_F(ucxNotification, TransferIsDoneOnceNotificationIsSent) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(holdNotification(payload));
    if (IsSkipped()) {
        return;
    }

    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    releaseTransfer();
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

TEST_F(ucxNotification, ReleaseLeavesNotificationSendToItsCallback) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(holdNotification(payload));
    if (IsSkipped()) {
        return;
    }

    // Release the transfer before it is done, as the engine does. Only the
    // send of its notification is in progress: it goes on, and its callback
    // releases the request and the payload.
    const gtest::LogIgnoreGuard in_progress(
        "request handle .* released with .* requests in progress");
    releaseTransfer();
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
    EXPECT_EQ(0, in_progress.getIgnoredCount());
}

TEST_F(ucxNotification, FailedRequestFailsTransferOnceNotificationIsSent) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(holdNotification(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(cancelIdleSend());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
    releaseTransfer();
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

TEST_F(ucxNotification, NotificationThatEndsWhileReportedCompletesTransferAfterwards) {
    const std::string payload(large_payload_size, 'n');
    callback_.onPhase = [&](nixl_trace_phase_t phase) {
        if (phase == nixl_trace_phase_t::NOTIF_SENT) {
            progressUntilReceived(payload);
        }
    };
    ASSERT_NO_FATAL_FAILURE(startTransfer(payload, &callback_));
    callback_.onPhase = nullptr;
    if (IsSkipped()) {
        return;
    }

    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, DataFailedBeforeTheFlushFailsWireCompletionWithoutNotification) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(cancelIdleSend());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_ERR_REMOTE_DISCONNECT},
                                    {"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, DataFailingAfterTheFlushFailsWireCompletionWithoutNotification) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(cancelIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_ERR_REMOTE_DISCONNECT},
                                    {"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, EarlierFailedDataRequestFailsWireCompletionWithoutNotification) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(appendCanceledSend());
    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_ERR_REMOTE_DISCONNECT},
                                    {"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, HeldSendToAnotherPeerDoesNotDelayTheTransfer) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(holdUnrelatedSend());
    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    EXPECT_TRUE(unrelatedSendHeld());
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

TEST_F(ucxNotification, TransferFailedOnItsDataPostsAgain) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(appendCanceledSend());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, transferStatus());
    EXPECT_FALSE(transferPending());
    ASSERT_NO_FATAL_FAILURE(repostTransfer(payload));
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

TEST_F(ucxNotification, PolledTransferFailsOnceItsRequestsCompleteAndPostsAgain) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createPolledTransfer());
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(appendCanceledSend());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, transferStatus());
    EXPECT_FALSE(transferPending());
    ASSERT_NO_FATAL_FAILURE(repostTransfer(payload));
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

TEST_F(ucxNotification, FlushFailingAtOnceFailsTransferOnceItsDataCompletes) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(failEndpoint());
    EXPECT_EQ(NIXL_IN_PROG, flushTransferStatus());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_ERR_REMOTE_DISCONNECT},
                                    {"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, FlushRejectedAtOnceWithoutDataFailsTransferAtOnce) {
    ASSERT_NO_FATAL_FAILURE(newTransfer(&callback_));

    rejectFlush();
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, flushTransferStatus());
    EXPECT_FALSE(transferPending());
    EXPECT_EQ(UCS_ERR_CONNECTION_RESET, transferFailure());
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, FlushFailingInItsCallbackFailsTransfer) {
    ASSERT_NO_FATAL_FAILURE(newTransfer(&callback_));

    holdFlush();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    heldTransferFlush().complete(UCS_ERR_CONNECTION_RESET);
    EXPECT_FALSE(transferPending());
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, transferStatus());
    EXPECT_EQ(UCS_ERR_CONNECTION_RESET, transferFailure());
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_ERR_REMOTE_DISCONNECT},
                                    {"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, DataFailingAtOnceFailsTransferOnceEarlierDataCompletes) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    EXPECT_EQ(NIXL_IN_PROG, appendFailedData(UCS_ERR_CONNECTION_RESET));
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_TRUE(callback_.events.empty());
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(UCS_ERR_CONNECTION_RESET, transferFailure());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, TransferWithoutNotificationFailsOnceEarlierDataCompletes) {
    ASSERT_NO_FATAL_FAILURE(createTransferWithoutNotification(&callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    EXPECT_EQ(NIXL_IN_PROG, appendFailedData(UCS_ERR_CONNECTION_RESET));
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, DataFailingAtOnceAfterASendFailsTransferOnceTheFlushCompletes) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendSmallToReceiver());
    EXPECT_EQ(NIXL_IN_PROG, appendFailedData(UCS_ERR_CONNECTION_RESET));
    EXPECT_TRUE(transferPending());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(UCS_ERR_CONNECTION_RESET, transferFailure());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

TEST_F(ucxNotification, FailedTransferCompletedByProgressAloneReportsItsFailure) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendSmallToReceiver());
    EXPECT_EQ(NIXL_IN_PROG, appendFailedData(UCS_ERR_CONNECTION_RESET));
    ASSERT_TRUE(waitUntil([&] {
        progressWorkers();
        return !callback_.events.empty();
    }));
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
    EXPECT_FALSE(transferPending());
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, transferStatus());
    EXPECT_EQ(UCS_ERR_CONNECTION_RESET, transferFailure());
}

TEST_F(ucxNotification, PolledTransferFailingAtOnceAfterASendEndsOnceTheFlushCompletes) {
    ASSERT_NO_FATAL_FAILURE(createPolledTransfer());
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendSmallToReceiver());
    EXPECT_EQ(NIXL_IN_PROG, appendFailedData(UCS_ERR_CONNECTION_RESET));
    EXPECT_TRUE(failureNoticed());
    EXPECT_TRUE(transferPending());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(UCS_ERR_CONNECTION_RESET, transferFailure());
    EXPECT_FALSE(transferPending());
}

TEST_F(ucxNotification, ReleaseLeavesAFlushInFlightToUcx) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    const std::size_t idle = idleFlushes();
    ASSERT_NO_FATAL_FAILURE(holdSendToReceiver());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_TRUE(transferPending());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    releaseTransfer();
    EXPECT_EQ(idle, idleFlushes());
    ASSERT_NO_FATAL_FAILURE(completeHeldSend());
    EXPECT_EQ(idle + 1, idleFlushes());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, FlushCompletingAfterItsTransferIsReleasedReturnsToThePool) {
    ASSERT_NO_FATAL_FAILURE(newTransfer(&callback_));

    const std::size_t idle = idleFlushes();
    holdFlush();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    const heldFlush flush = heldTransferFlush();
    EXPECT_TRUE(transferPending());
    releaseTransfer();
    EXPECT_EQ(idle, idleFlushes());
    flush.complete(UCS_OK);
    EXPECT_EQ(idle + 1, idleFlushes());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, FlushFailingForMemoryAfterItsTransferIsReleasedReturnsToThePool) {
    ASSERT_NO_FATAL_FAILURE(newTransfer(&callback_));

    const std::size_t idle = idleFlushes();
    holdFlush();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    const heldFlush flush = heldTransferFlush();
    releaseTransfer();
    EXPECT_EQ(idle, idleFlushes());
    flush.complete(UCS_ERR_NO_MEMORY);
    EXPECT_EQ(idle + 1, idleFlushes());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, DataCompletingAfterItsTransferIsReleasedReturnsItsFlushToThePool) {
    ASSERT_NO_FATAL_FAILURE(createTransferWithoutNotification(&callback_));
    if (IsSkipped()) {
        return;
    }

    const std::size_t idle = idleFlushes();
    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_TRUE(transferPending());
    const gtest::LogIgnoreGuard in_progress(
        "request handle .* released with 1 requests in progress");
    releaseTransfer();
    EXPECT_EQ(1, in_progress.getIgnoredCount());
    EXPECT_EQ(idle, idleFlushes());
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    EXPECT_EQ(idle + 1, idleFlushes());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, DataFailingAfterItsTransferIsReleasedReturnsItsFlushToThePool) {
    ASSERT_NO_FATAL_FAILURE(createTransferWithoutNotification(&callback_));
    if (IsSkipped()) {
        return;
    }

    const std::size_t idle = idleFlushes();
    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    const gtest::LogIgnoreGuard in_progress(
        "request handle .* released with 1 requests in progress");
    releaseTransfer();
    EXPECT_EQ(1, in_progress.getIgnoredCount());
    EXPECT_EQ(idle, idleFlushes());
    ASSERT_NO_FATAL_FAILURE(cancelIdleSend());
    EXPECT_EQ(idle + 1, idleFlushes());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, PolledTransferIsDoneOnceItsDataCompletes) {
    ASSERT_NO_FATAL_FAILURE(createTransferWithoutNotification(nullptr));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_TRUE(transferPending());
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    EXPECT_FALSE(transferPending());
}

TEST_F(ucxNotification, OnlyTheFirstStatusOfATransferCompletedElsewhereProgressesTheWorker) {
    ASSERT_NO_FATAL_FAILURE(createTransferWithoutNotification(nullptr));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    EXPECT_FALSE(transferPending());
    ASSERT_NO_FATAL_FAILURE(deferOtherFlushForMemory());
    releaseOtherTransfer();
    const std::size_t idle = idleFlushes();
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    EXPECT_EQ(idle + 1, idleFlushes());

    ASSERT_NO_FATAL_FAILURE(deferOtherFlushForMemory());
    releaseOtherTransfer();
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    EXPECT_EQ(idle, idleFlushes());
    progressSender();
    EXPECT_EQ(idle + 1, idleFlushes());
}

TEST_F(ucxNotification, FirstStatusOfATransferWhoseFlushCompletedElsewhereProgressesTheWorker) {
    ASSERT_NO_FATAL_FAILURE(newTransfer());

    holdFlush();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    heldTransferFlush().complete(UCS_OK);
    EXPECT_FALSE(transferPending());
    ASSERT_NO_FATAL_FAILURE(deferOtherFlushForMemory());
    releaseOtherTransfer();
    const std::size_t idle = idleFlushes();
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    EXPECT_EQ(idle + 1, idleFlushes());
}

TEST_F(ucxNotification, StatusOfATransferCompletedAtOnceDoesNotProgressTheWorker) {
    ASSERT_NO_FATAL_FAILURE(newTransfer());

    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    ASSERT_FALSE(transferPending());
    ASSERT_NO_FATAL_FAILURE(deferOtherFlushForMemory());
    releaseOtherTransfer();
    const std::size_t idle = idleFlushes();
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    EXPECT_EQ(idle, idleFlushes());
    progressSender();
    EXPECT_EQ(idle + 1, idleFlushes());
}

TEST_F(ucxNotification, ReleaseRacingTheFlushCallbackWaitsForIt) {
    ASSERT_NO_FATAL_FAILURE(newTransfer(&callback_));

    std::atomic<bool> completing = false;
    std::atomic<bool> proceed = false;
    callback_.onPhase = [&](nixl_trace_phase_t phase) {
        if (phase == nixl_trace_phase_t::WIRE_COMPLETED) {
            completing = true;
            static_cast<void>(waitUntil([&] { return proceed.load(); }));
        }
    };
    const std::size_t idle = idleFlushes();
    holdFlush();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    const heldFlush flush = heldTransferFlush();
    std::thread callback([&] { flush.complete(UCS_OK); });
    const bool entered = waitUntil([&] { return completing.load(); });
    std::atomic<bool> released = false;
    std::thread release([&] {
        releaseTransfer();
        released = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool released_early = released;
    proceed = true;
    callback.join();
    const bool finished = waitUntil([&] { return released.load(); });
    release.join();
    ASSERT_TRUE(entered);
    EXPECT_FALSE(released_early);
    ASSERT_TRUE(finished);
    EXPECT_EQ(idle + 1, idleFlushes());
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, FlushRefusedForMemoryIsRetriedByWorkerProgress) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendSmallToReceiver());
    refuseFlushForMemory();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_TRUE(transferPending());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
    ASSERT_TRUE(waitUntil([&] {
        progressWorkers();
        return callback_.events.size() == 4;
    }));
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived("x" + payload));
}

TEST_F(ucxNotification, FlushFailingForMemoryIsRetriedByWorkerProgress) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendSmallToReceiver());
    failFlushForMemory();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_TRUE(transferPending());
    ASSERT_TRUE(waitUntil([&] {
        progressWorkers();
        return callback_.events.size() == 4;
    }));
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived("x" + payload));
}

TEST_F(ucxNotification, ReleaseLeavesAFlushWaitingForMemoryToTheWorker) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    const std::size_t idle = idleFlushes();
    ASSERT_NO_FATAL_FAILURE(sendSmallToReceiver());
    refuseFlushForMemory();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_TRUE(transferPending());
    releaseTransfer();
    EXPECT_EQ(idle, idleFlushes());
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived("x"));
    EXPECT_EQ(idle + 1, idleFlushes());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
}

TEST_F(ucxNotification, FlushesWaitingForMemoryReturnToThePoolInOneRetryPass) {
    ASSERT_NO_FATAL_FAILURE(newTransfer());

    ASSERT_NO_FATAL_FAILURE(deferOtherFlushForMemory());
    const std::size_t idle = idleFlushes();
    refuseFlushForMemory();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_TRUE(transferPending());
    releaseTransfer();
    releaseOtherTransfer();
    EXPECT_EQ(idle, idleFlushes());
    progressSender();
    EXPECT_EQ(idle + 2, idleFlushes());
}

TEST_F(ucxNotification, DataRefusedFirstFailsTransferAtOnceWhileTheEndpointIsBusy) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(holdSendToReceiver());
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, appendFailedData(UCS_ERR_CONNECTION_RESET));
    EXPECT_FALSE(transferPending());
    EXPECT_TRUE(callback_.events.empty());
}

TEST_F(ucxNotification, DataEndingAfterTheFlushCallbackCompletesWireThenNotifies) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(sendToReceiver());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    ASSERT_NO_FATAL_FAILURE(receiveSentData());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

TEST_F(ucxNotification, DataEndingAfterTheFlushCompletesWireThenNotifies) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(sendToIdleWorker());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(completeIdleSend());
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        progressReceiver();
        return (status = transferStatus()) != NIXL_IN_PROG;
    }));
    EXPECT_EQ(NIXL_SUCCESS, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

// The notification is sent with bcopy: when the connection fails while a
// zero-copy send is partly written, UCX TCP can complete it twice
// (openucx/ucx#12376)
class ucxNotificationBcopy : public ucxNotification {
protected:
    [[nodiscard]] std::string
    zcopyThresh() const override {
        return "inf";
    }
};

TEST_F(ucxNotificationBcopy, FailedNotificationSendFailsTransfer) {
    ASSERT_NO_FATAL_FAILURE(holdNotification(std::string(large_payload_size, 'f')));
    if (IsSkipped()) {
        return;
    }

    // The receiver goes away while it holds back the notification. The send
    // fails, and so does the transfer.
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    destroyReceiver();
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
}

TEST_F(ucxNotificationBcopy, PolledTransferKeepsTheDataFailureWhenTheFlushFailsLater) {
    ASSERT_NO_FATAL_FAILURE(createPolledTransfer());
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(appendCanceledSend());
    EXPECT_TRUE(failureNoticed());
    ASSERT_NO_FATAL_FAILURE(sendToReceiver());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    destroyReceiver();
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(canceledFailure(), transferFailure());
}

TEST_F(ucxNotificationBcopy, FlushFailingAfterTheDataKeepsTheDataFailure) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    ASSERT_NO_FATAL_FAILURE(appendCanceledSend());
    ASSERT_NO_FATAL_FAILURE(sendToReceiver());
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    EXPECT_EQ(callback_.events, (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS}}));
    destroyReceiver();
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] { return (status = transferStatus()) != NIXL_IN_PROG; }));
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
    EXPECT_EQ(canceledFailure(), transferFailure());
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_ERR_REMOTE_DISCONNECT},
                                    {"completed", NIXL_ERR_REMOTE_DISCONNECT}}));
}

class ucxNotificationMt : public ucxNotification {
protected:
    [[nodiscard]] nixl_thread_sync_t
    syncMode() const override {
        return nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    }
};

TEST_F(ucxNotificationMt, TransferCompletedByAFlushRetryIsDoneOnceItsCallbackReturns) {
    ASSERT_NO_FATAL_FAILURE(newTransfer(&callback_));

    std::atomic<bool> completing = false;
    callback_.onCompleted = [&] {
        completing = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    };
    refuseFlushForMemory();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    std::atomic<bool> stop = false;
    std::thread progress([&] {
        while (!completing && !stop) {
            progressWorkers();
        }
    });
    const bool completed = waitUntil([&] { return completing.load(); });
    const nixl_status_t status = completed ? transferStatus() : NIXL_IN_PROG;
    stop = true;
    progress.join();
    ASSERT_TRUE(completed);
    EXPECT_EQ(NIXL_SUCCESS, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
}

TEST_F(ucxNotificationMt, StatusCheckDoesNotWaitForTheTracingOfARetriedFlush) {
    ASSERT_NO_FATAL_FAILURE(newTransfer(&callback_));

    std::atomic<bool> tracing = false;
    std::atomic<bool> checked = false;
    std::atomic<bool> done = false;
    callback_.onPhase = [&](nixl_trace_phase_t phase) {
        if (phase == nixl_trace_phase_t::WIRE_COMPLETED) {
            tracing = true;
            static_cast<void>(waitUntil([&] { return checked.load(); }));
        }
    };
    callback_.onCompleted = [&] { done = true; };
    refuseFlushForMemory();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    std::atomic<bool> stop = false;
    std::thread progress([&] {
        while (!done && !stop) {
            progressWorkers();
        }
    });
    const bool traced = waitUntil([&] { return tracing.load(); });
    const nixl_status_t during = traced ? transferStatus() : NIXL_SUCCESS;
    checked = true;
    const bool completed = waitUntil([&] { return done.load(); });
    stop = true;
    progress.join();
    ASSERT_TRUE(traced);
    EXPECT_EQ(NIXL_IN_PROG, during);
    ASSERT_TRUE(completed);
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
}

TEST_F(ucxNotificationMt, NotificationOfARetriedFlushCompletesTheTransferFromAnotherThread) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    std::atomic<bool> sent = false;
    std::atomic<bool> done = false;
    callback_.onPhase = [&](nixl_trace_phase_t phase) {
        if (phase == nixl_trace_phase_t::NOTIF_SENT) {
            sent = true;
        }
    };
    callback_.onCompleted = [&] { done = true; };
    refuseFlushForMemory();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    std::atomic<bool> stop = false;
    std::thread retry([&] {
        while (!sent && !stop) {
            progressSender();
        }
    });
    const bool notified = waitUntil([&] { return sent.load(); });
    stop = true;
    retry.join();
    ASSERT_TRUE(notified);
    EXPECT_FALSE(done);
    stop = false;
    std::thread send([&] {
        while (!done && !stop) {
            progressWorkers();
        }
    });
    const bool completed = waitUntil([&] { return done.load(); });
    const nixl_status_t status = completed ? transferStatus() : NIXL_IN_PROG;
    stop = true;
    send.join();
    ASSERT_TRUE(completed);
    EXPECT_EQ(NIXL_SUCCESS, status);
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
}

TEST_F(ucxNotificationMt, StatusCheckedWhileAnotherThreadSendsTheNotificationStaysInProgress) {
    const std::string payload(large_payload_size, 'n');
    ASSERT_NO_FATAL_FAILURE(createTransfer(payload, &callback_));
    if (IsSkipped()) {
        return;
    }

    std::atomic<bool> sent = false;
    callback_.onPhase = [&](nixl_trace_phase_t phase) {
        if (phase == nixl_trace_phase_t::NOTIF_SENT) {
            sent = true;
        }
    };
    holdFlush();
    ASSERT_NO_FATAL_FAILURE(flushTransfer());
    const heldFlush flush = heldTransferFlush();
    std::thread completing([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        flush.complete(UCS_OK);
    });
    nixl_status_t status = NIXL_IN_PROG;
    const bool reported = waitUntil([&] {
        status = transferStatus();
        return (status != NIXL_IN_PROG) || sent.load();
    });
    completing.join();
    ASSERT_TRUE(reported);
    EXPECT_EQ(NIXL_IN_PROG, status);
    EXPECT_EQ(NIXL_IN_PROG, transferStatus());
    ASSERT_NO_FATAL_FAILURE(progressUntilReceived(payload));
    EXPECT_EQ(NIXL_SUCCESS, transferStatus());
    EXPECT_EQ(callback_.events,
              (std::vector<event_t>{{"nixl::wire.submitted", NIXL_SUCCESS},
                                    {"nixl::wire.completed", NIXL_SUCCESS},
                                    {"nixl::notif.sent", NIXL_SUCCESS},
                                    {"completed", NIXL_SUCCESS}}));
}

} // namespace
