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

// A peer that does not answer the handshake, on a mocked loopback fabric (see
// libfabric_mock_loopback.h), with and without a progress thread on the waiting side.
// Checks that:
//  - the peer costs one handshake timeout in total, not one per call or per waiting thread;
//  - an answer that arrives during the wait ends it at once;
//  - a handshake that arrives after the timeout still brings the connection up;
//  - a peer that was disconnected and loaded again gets a new timeout;
//  - without a progress thread, a rail error ends the wait, but hides neither a handshake nor a
//    rejected protocol version that was already processed, and leaves the timeout running.
//
// The peer engine runs without a progress thread, so it stays silent until it is polled.
// meson.build sets NIXL_LIBFABRIC_HANDSHAKE_TIMEOUT_S to a few seconds for this test.

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "serdes/serdes.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static const string kLocal("HandshakeLocal");
static const string kPeer("HandshakePeer");
static const milliseconds kTimeout = seconds(NIXL_LIBFABRIC_HANDSHAKE_TIMEOUT_S);
static const seconds kDeadline(10);
static const int kOverlapAttempts = 3;

extern "C" int
__wrap_numa_max_node() {
    return 1;
}

extern "C" int
__wrap_numa_num_configured_nodes() {
    return 2;
}

extern "C" int
__wrap_fi_getinfo(uint32_t /*version*/,
                  const char * /*node*/,
                  const char * /*service*/,
                  uint64_t /*flags*/,
                  const struct fi_info * /*hints*/,
                  struct fi_info **info) {
    *info = mock_fi_info_chain(1, 100ull * NIXL_LIBFABRIC_GIGA);
    return 0;
}

extern "C" int
__wrap_fi_fabric(struct fi_fabric_attr * /*attr*/, struct fid_fabric **fabric, void * /*context*/) {
    *fabric = mock_fabric_create();
    return 0;
}

namespace {

class Engine {
public:
    Engine(const string &name, bool progress_thread) {
        nixlBackendInitParams init;
        init.localAgent = name;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = progress_thread;
        init.pthrDelay = 10;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", name);
    }

    nixlLibfabricEngine *
    operator->() {
        return engine_.get();
    }

private:
    nixl_b_params_t params_;
    unique_ptr<nixlLibfabricEngine> engine_;
};

struct Result {
    nixl_status_t status;
    milliseconds elapsed;
};

Result
notifyPeer(Engine &local) {
    const auto start = steady_clock::now();
    const nixl_status_t status = local->genNotif(kPeer, "hello");
    return {status, duration_cast<milliseconds>(steady_clock::now() - start)};
}

void
loadPeer(Engine &local, Engine &peer) {
    string conn_info;
    nixl_exit_on_failure(peer->getConnInfo(conn_info), "getConnInfo failed", kPeer);
    nixl_exit_on_failure(
        local->loadRemoteConnInfo(kPeer, conn_info), "loadRemoteConnInfo failed", kLocal);
}

void
checkStatus(const Result &result, nixl_status_t expected, const string &what) {
    cout << what << ": status=" << result.status << " elapsed=" << result.elapsed.count() << "ms"
         << endl;
    nixl_exit_on_failure(result.status == expected,
                         what + " did not end with " + nixlEnumStrings::statusStr(expected),
                         kLocal);
}

void
checkTimedOut(const Result &result, const string &what) {
    checkStatus(result, NIXL_ERR_REMOTE_DISCONNECT, what);
}

// Lets the peer answer, then checks that a notification reaches it.
void
checkRecovers(Engine &local, Engine &peer, bool progress_thread) {
    const auto deadline = steady_clock::now() + kDeadline;
    notif_list_t notifs;
    peer->getNotifs(notifs);

    // The answer is queued now, so without a progress thread the first call must find it.
    // A progress thread may still have to process it, so only then can the first call be early.
    nixl_status_t status = notifyPeer(local).status;
    while (progress_thread && status == NIXL_ERR_REMOTE_DISCONNECT &&
           steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(1));
        status = notifyPeer(local).status;
    }
    nixl_exit_on_failure(status, "a late handshake did not bring the connection up", kLocal);

    while (notifs.empty() && steady_clock::now() < deadline) {
        peer->getNotifs(notifs);
        this_thread::sleep_for(milliseconds(1));
    }
    nixl_exit_on_failure(notifs.size() == 1 && notifs[0].first == kLocal,
                         "the notification sent after the late handshake was not delivered",
                         kPeer);
}

void
restartPeer(Engine &local, unique_ptr<Engine> &peer) {
    nixl_exit_on_failure(local->disconnect(kPeer), "disconnect failed", kLocal);
    peer = make_unique<Engine>(kPeer, false);
    loadPeer(local, *peer);
}

// Makes the first call to a silent peer and a second one during its wait.
// Returns whether one of them waited for less than the timeout.
// That is impossible if each call has a timeout of its own, however the threads are scheduled.
bool
overlappingCallsShareTimeout(Engine &local) {
    promise<void> started;
    auto async_call = async(launch::async, [&] {
        started.set_value();
        return notifyPeer(local);
    });
    started.get_future().wait();
    this_thread::sleep_for(kTimeout / 2);
    const Result second = notifyPeer(local);
    const Result first = async_call.get();
    checkTimedOut(first, "first call");
    checkTimedOut(second, "call during the first wait");
    nixl_exit_on_failure(
        max(first.elapsed, second.elapsed) >= kTimeout, "no call waited for the timeout", kLocal);
    return min(first.elapsed, second.elapsed) < kTimeout;
}

void
run(bool progress_thread) {
    cout << "--- progress_thread=" << progress_thread << endl;
    Engine local(kLocal, progress_thread);
    auto peer = make_unique<Engine>(kPeer, false);
    loadPeer(local, *peer);

    // A thread that is held up just before it waits can hide the sharing, so try again then.
    for (int attempt = 1; !overlappingCallsShareTimeout(local); attempt++) {
        nixl_exit_on_failure(
            attempt < kOverlapAttempts, "a second waiter got a timeout of its own", kLocal);
        restartPeer(local, peer);
    }

    const Result later = notifyPeer(local);
    checkTimedOut(later, "call after the timeout");
    nixl_exit_on_failure(later.elapsed < kTimeout, "a call after the timeout waited again", kLocal);

    checkRecovers(local, *peer, progress_thread);

    restartPeer(local, peer);
    const Result restarted = notifyPeer(local);
    checkTimedOut(restarted, "first call to the restarted peer");
    nixl_exit_on_failure(
        restarted.elapsed >= kTimeout, "the restarted peer did not get a new timeout", kLocal);
    checkRecovers(local, *peer, progress_thread);
}

// Queues a completion that no request owns, so the rail reports an error after it has processed the
// rest of the batch.
void
queueBadCompletion(fid_cq *cq) {
    mock_loopback::CqEntry bad;
    bad.entry.flags = FI_MSG | FI_SEND;
    mock_loopback::push(mock_loopback::state(), cq, bad);
}

void
queueCqError(fid_cq *cq) {
    mock_loopback::CqEntry error;
    error.is_error = true;
    error.err.err = FI_EIO;
    mock_loopback::push(mock_loopback::state(), cq, error);
}

// Queues an answer from a peer with another protocol version.
void
queueIncompatibleAnswer(fid_cq *cq) {
    const uint16_t version = NIXL_LIBFABRIC_PROTO_VERSION + 1;
    nixlSerDes sd;
    sd.addBuf(NIXL_HANDSHAKE_TAG_VER, &version, sizeof(version));
    sd.addStr(NIXL_HANDSHAKE_TAG_NAME, kPeer);
    const string payload = sd.exportStr();

    auto &state = mock_loopback::state();
    const lock_guard<mutex> lock(state.mutex);
    const auto ep = find_if(
        state.eps.begin(), state.eps.end(), [cq](const auto &e) { return e.second.cq == cq; });
    nixl_exit_on_failure(
        ep != state.eps.end() && !ep->second.recvs.empty(), "no posted receive", kLocal);
    const mock_loopback::PostedRecv recv = ep->second.recvs.front();
    ep->second.recvs.pop_front();
    memcpy(recv.buf, payload.data(), payload.size());

    mock_loopback::CqEntry answer;
    answer.entry.op_context = recv.context;
    answer.entry.flags = FI_MSG | FI_RECV | FI_REMOTE_CQ_DATA;
    answer.entry.len = payload.size();
    answer.entry.buf = recv.buf;
    answer.entry.data = NIXL_MAKE_IMM_DATA(NIXL_LIBFABRIC_MSG_HANDSHAKE, 0);
    mock_loopback::push(state, cq, answer);
}

// Call it before the peer engine exists, so that the only CQ is the local one.
fid_cq *
localCq() {
    auto &state = mock_loopback::state();
    const lock_guard<mutex> lock(state.mutex);
    nixl_exit_on_failure(state.cqs.size() == 1, "expected one CQ", kLocal);
    return state.cqs.begin()->first;
}

size_t
queuedEntries(fid_cq *cq) {
    auto &state = mock_loopback::state();
    const lock_guard<mutex> lock(state.mutex);
    return state.cqs[cq].entries.size();
}

void
runAnswerDuringWait(bool progress_thread, bool compatible_peer) {
    cout << "--- answer during the wait, progress_thread=" << progress_thread
         << " compatible_peer=" << compatible_peer << endl;
    Engine local(kLocal, progress_thread);
    fid_cq *const cq = localCq();
    Engine peer(kPeer, false);
    loadPeer(local, peer);

    auto call = async(launch::async, [&] { return notifyPeer(local); });
    // The first poll takes the completion of our own handshake, so the answer needs a later one.
    const auto deadline = steady_clock::now() + kDeadline;
    while (queuedEntries(cq) != 0 && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(1));
    }
    nixl_exit_on_failure(queuedEntries(cq) == 0, "the CQ was not polled", kLocal);
    // With a progress thread that poll says nothing about the call, so give it time to wait.
    this_thread::sleep_for(kTimeout / 4);

    if (compatible_peer) {
        notif_list_t notifs;
        peer->getNotifs(notifs);
    } else {
        queueIncompatibleAnswer(cq);
    }
    const Result result = call.get();
    checkStatus(result, compatible_peer ? NIXL_SUCCESS : NIXL_ERR_MISMATCH, "answered call");
    nixl_exit_on_failure(result.elapsed < kTimeout, "the answer did not end the wait", kLocal);
}

// Rail errors during the wait.
// No engine has a progress thread here, so nothing else reads the CQs.
void
runRailErrors(bool compatible_peer) {
    cout << "--- rail errors, compatible_peer=" << compatible_peer << endl;
    Engine local(kLocal, false);
    fid_cq *const cq = localCq();
    Engine peer(kPeer, false);
    loadPeer(local, peer);

    const auto start = steady_clock::now();
    queueCqError(cq);
    const Result unanswered = notifyPeer(local);
    checkStatus(unanswered, NIXL_ERR_BACKEND, "CQ error before the answer");
    nixl_exit_on_failure(
        unanswered.elapsed < kTimeout, "a rail error did not end the wait", kLocal);

    if (compatible_peer) {
        // The call that got the error started the timeout, and the peer is still silent.
        this_thread::sleep_for(kTimeout / 2);
        const Result retry = notifyPeer(local);
        checkTimedOut(retry, "call after the CQ error");
        nixl_exit_on_failure(
            steady_clock::now() - start >= kTimeout, "a rail error shortened the timeout", kLocal);
        nixl_exit_on_failure(
            retry.elapsed < kTimeout, "a rail error started a new timeout", kLocal);
        const Result later = notifyPeer(local);
        checkTimedOut(later, "call after the CQ error and the timeout");
        nixl_exit_on_failure(
            later.elapsed < kTimeout, "a call after the timeout waited again", kLocal);

        queueCqError(cq);
        checkStatus(notifyPeer(local), NIXL_ERR_BACKEND, "CQ error after the timeout");
        nixl_exit_on_failure(queuedEntries(cq) == 0, "the CQ error was not consumed", kLocal);

        queueBadCompletion(cq);
        checkRecovers(local, peer, false);
        return;
    }

    // The timeout is still running, so it is the rejection that ends the wait.
    // The CQ error is queued behind it and must stay there.
    queueBadCompletion(cq);
    queueIncompatibleAnswer(cq);
    queueCqError(cq);
    checkStatus(notifyPeer(local), NIXL_ERR_MISMATCH, "bad completion with the rejected answer");
    nixl_exit_on_failure(
        queuedEntries(cq) == 1, "the rails were progressed after the rejection", kLocal);
    checkStatus(notifyPeer(local), NIXL_ERR_MISMATCH, "call to the rejected peer");
    nixl_exit_on_failure(
        queuedEntries(cq) == 1, "a call to a rejected peer progressed the rails", kLocal);
}

} // namespace

int
main() {
    mock_loopback_install();

    run(true);
    run(false);
    for (const bool progress_thread : {true, false}) {
        runAnswerDuringWait(progress_thread, true);
        runAnswerDuringWait(progress_thread, false);
    }
    runRailErrors(true);
    runRailErrors(false);
    cout << "libfabric_handshake_test OK" << endl;
    return 0;
}
