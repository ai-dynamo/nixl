/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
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

// Regression test for ai-dynamo/nixl#2759: after the xfer_id counter wraps, a stale pending entry
// on the target could release a WRITE notification before that WRITE's data had landed.
//
// Runs one engine on the mocked loopback fabric (libfabric_mock_loopback.h), no NIC needed. The
// mock can hold every write back while the notification goes through at once, which is the order
// EFA may deliver them in. With the writes held, a correct engine must not deliver the
// notification: none of its writes have been counted yet.
//
// Cases:
//  control         A WRITE with a notification, then a WRITE B that reuses A's xfer_id after one
//                  wrap. A's entry was released, so B's notification waits for B's writes. PASS.
//  stale_entry     Same, but A has no notification. Before the fix its N write completions stayed
//                  in the pending entry (sender, X) forever; B's notification landed on that
//                  entry, saw received(N) >= expected(N) and was delivered with 0 of B's writes
//                  placed. Now A's writes carry no remote CQ data and leave nothing behind.
//  gennotif_id0    A WRITE C is pending (notification in, writes held) when a genNotif arrives.
//                  Before the fix genNotif always used xfer_id 0, which the counter also issued
//                  to transfers, so it landed on C's entry and was dropped as a duplicate
//                  fragment. Now transfers never get 0 and genNotif draws its own id.
//  partial_post    WRITE A (with a notification, no progress thread) fails to post its 7th write,
//                  so postXfer fails after 6 writes went out and before the notification. Before
//                  the fix those 6 writes stayed in the pending entry (sender, X), and a later
//                  4-write WRITE B reusing X was released by them. Now postXfer waits for the 6
//                  writes and tells the target to drop the transfer.
//  notif_send_fail Same, but all of A's writes go out and the notification send fails; run with
//                  and without the progress thread.
//  notif_cq_fail   A's writes land and its notification is lost, its send failing in the CQ.
//                  Before, postXfer and checkXfer both succeeded and the target kept A's 8 write
//                  counts. Now checkXfer waits for the send, fails, and has the target drop A.
//  notif_cq_fail_delivered
//                  The same CQ error, but the notification did arrive (only the ack was lost), so
//                  the target delivered it before being told to drop A. It must not then wait
//                  forever for A's writes: the entry expires (stale_entry_timeout_ms) and a later
//                  WRITE B with A's id is delivered.
//  late_fragment   A's 2-fragment notification: fragment 0 is held back by the fabric, fragment 1
//                  fails to send. The target drops A, then fragment 0 arrives. It must be ignored,
//                  not start a new entry that a later transfer with A's id would run into.
//  peer_purge      Two engines. The target holds a WRITE's pending notification when the sender
//                  rebuilds its side (disconnect + connect): the target drops the sender's
//                  entries. Writes of the old side that land afterwards expire. Then the same when
//                  the target disconnects the sender.
//  version_reject  Two engines. The target holds a WRITE's pending notification when the sender
//                  comes back speaking another protocol version: the target rejects it and drops
//                  its entries, which could otherwise never complete, and some never expire.
//  wait_timeout    WRITE A fails in postXfer while the fabric holds the writes that went out, past
//                  stale_entry_timeout_ms: postXfer gives up waiting instead of blocking for good,
//                  refuses to post the handle again while they are in flight, and the released
//                  handle is kept until they complete. With the progress thread the notification
//                  send fails after all 8 writes (the progress thread posts writes, so a write post
//                  error does not reach postXfer); without it the 7th write fails to post.
//
// Exit status: 0 if every case passes, 1 otherwise.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "libfabric/libfabric_common.h"
#include "test_utils.h"
#include "serdes/serdes.h"

using namespace std;
using namespace std::chrono;

static const size_t kFakeRails = 4;
static const string kAgent("XferIdWrapAgent");
static const seconds kDeadline(10);
static const size_t kDescs = 8;
static const size_t kDescSize = 4096;
static const uint8_t kOld = 0x00; // target contents before the transfer under test (P0)
static const uint8_t kNew = 0x5a; // source contents of the transfer under test (P1)
// stale_entry_timeout_ms for the cases that let entries expire, and how long they wait for it
static const size_t kShortTimeoutMs = 300;
static const milliseconds kPastTimeout(kShortTimeoutMs + 200);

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
    *info = mock_fi_info_chain(kFakeRails, 100ull * NIXL_LIBFABRIC_GIGA);
    for (fi_info *fi = *info; fi; fi = fi->next) {
        fi->domain_attr->mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;
    }
    return 0;
}

extern "C" int
__wrap_fi_fabric(struct fi_fabric_attr * /*attr*/, struct fid_fabric **fabric, void * /*context*/) {
    *fabric = mock_fabric_create();
    return 0;
}

// Friend of nixlLibfabricEngine: feeds it a handshake as if it came off the wire
struct nixlLibfabricEngineTestAccess {
    static void
    handshake(nixlLibfabricEngine &e, uint16_t ver, const std::string &name) {
        nixlSerDes sd;
        sd.addBuf(NIXL_HANDSHAKE_TAG_VER, &ver, sizeof(ver));
        sd.addStr(NIXL_HANDSHAKE_TAG_NAME, name);
        const uint8_t has_conn = 0;
        sd.addBuf(NIXL_HANDSHAKE_TAG_HAS_CONN, &has_conn, sizeof(has_conn));
        e.handleHandshake(sd.exportStr());
    }
};

namespace {

// Draw ids from the process-wide counter until the next one it hands out is `next`. Returns false
// if `next` is never issued (e.g. a fix that skips id 0).
bool
advanceXferIdTo(uint32_t next) {
    const uint32_t last = (next - 1) & NIXL_XFER_ID_MASK;
    for (uint64_t i = 0; i <= uint64_t(NIXL_XFER_ID_MASK) + 1; i++) {
        if (LibfabricUtils::getNextXferId() == last) {
            return true;
        }
    }
    return false;
}

uint32_t
xferIdOf(nixlBackendReqH *h) {
    return static_cast<nixlLibfabricBackendH *>(h)->post_xfer_id;
}

class Fixture {
public:
    // stale_timeout_ms: the "stale_entry_timeout_ms" backend parameter; 0 keeps the default
    explicit Fixture(bool progress_thread = true, size_t stale_timeout_ms = 0)
        : progress_thread_(progress_thread) {
        if (stale_timeout_ms) {
            params_["stale_entry_timeout_ms"] = to_string(stale_timeout_ms);
        }
        nixlBackendInitParams init;
        init.localAgent = kAgent;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = progress_thread;
        init.pthrDelay = 10;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", kAgent);

        // src and dst are halves of one registration; same-agent writes go through the rails
        buf_.assign(2 * total(), 0);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf_.data());
        reg.len = buf_.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine_->registerMem(reg, DRAM_SEG, local_md_), "registerMem failed", kAgent);
        nixl_exit_on_failure(
            engine_->loadLocalMD(local_md_, remote_md_), "loadLocalMD failed", kAgent);

        // descs_[n - 1]: the first n descriptors, for transfers of fewer than kDescs writes
        for (size_t n = 1; n <= kDescs; n++) {
            descs_.emplace_back(nixl_meta_dlist_t(DRAM_SEG), nixl_meta_dlist_t(DRAM_SEG));
            for (size_t k = 0; k < n; k++) {
                nixlMetaDesc d;
                d.addr = reinterpret_cast<uintptr_t>(src() + k * kDescSize);
                d.len = kDescSize;
                d.devId = 0;
                d.metadataP = local_md_;
                descs_.back().first.addDesc(d);
                d.addr = reinterpret_cast<uintptr_t>(dst() + k * kDescSize);
                d.metadataP = remote_md_;
                descs_.back().second.addDesc(d);
            }
        }
    }

    ~Fixture() {
        mock_loopback_defer_writes(false);
        mock_loopback_release_writes();
        waitSettled();
        for (auto *h : handles_) {
            engine_->releaseReqH(h);
        }
        engine_->unloadMD(remote_md_);
        engine_->deregisterMem(local_md_);
        engine_.reset();
    }

    static size_t
    total() {
        return kDescs * kDescSize;
    }

    uint8_t *
    src() {
        return buf_.data();
    }

    uint8_t *
    dst() {
        return buf_.data() + total();
    }

    // prepXfer a WRITE of the first n descriptors; notif empty means no notification.
    nixlBackendReqH *
    prep(const string &notif, size_t n = kDescs) {
        opt_.hasNotif = !notif.empty();
        opt_.notifMsg = notif;
        nixlBackendReqH *h = nullptr;
        nixl_exit_on_failure(
            engine_->prepXfer(NIXL_WRITE, srcDescs(n), dstDescs(n), kAgent, h, &opt_) ==
                NIXL_SUCCESS,
            "prepXfer failed",
            kAgent);
        handles_.push_back(h);
        return h;
    }

    nixl_status_t
    post(nixlBackendReqH *h, const string &notif, size_t n = kDescs) {
        opt_.hasNotif = !notif.empty();
        opt_.notifMsg = notif;
        return engine_->postXfer(NIXL_WRITE, srcDescs(n), dstDescs(n), kAgent, h, &opt_);
    }

    // releaseReqH now instead of in the destructor
    void
    release(nixlBackendReqH *h) {
        handles_.erase(std::find(handles_.begin(), handles_.end(), h));
        engine_->releaseReqH(h);
    }

    nixl_status_t
    wait(nixlBackendReqH *h, nixl_status_t status) {
        const auto deadline = steady_clock::now() + kDeadline;
        while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
            this_thread::sleep_for(milliseconds(1));
            status = engine_->checkXfer(h);
        }
        return status;
    }

    // Wait until every queued completion and message has been processed: by the progress
    // thread, or without one by progressing the engine here (getNotifs does).
    bool
    waitSettled() {
        const auto deadline = steady_clock::now() + kDeadline;
        while (!mock_loopback_settled() && steady_clock::now() < deadline) {
            if (!progress_thread_) {
                collect();
            }
            this_thread::sleep_for(milliseconds(1));
        }
        return mock_loopback_settled();
    }

    notif_list_t
    drainNotifs() {
        collect();
        notif_list_t all;
        all.swap(collected_);
        return all;
    }

    // Bytes of the first n descriptors of the destination that equal v
    size_t
    dstBytesEqual(uint8_t v, size_t n = kDescs) {
        size_t count = 0;
        for (size_t i = 0; i < n * kDescSize; i++) {
            count += dst()[i] == v;
        }
        return count;
    }

    nixlLibfabricEngine &
    engine() {
        return *engine_;
    }

private:
    const nixl_meta_dlist_t &
    srcDescs(size_t n) const {
        return descs_.at(n - 1).first;
    }

    const nixl_meta_dlist_t &
    dstDescs(size_t n) const {
        return descs_.at(n - 1).second;
    }

    // getNotifs also progresses the engine without a progress thread, so keep what it returns
    void
    collect() {
        notif_list_t got;
        if (engine_->getNotifs(got) == NIXL_SUCCESS) {
            collected_.insert(collected_.end(), got.begin(), got.end());
        }
    }

    const bool progress_thread_;
    nixl_b_params_t params_;
    nixl_opt_b_args_t opt_;
    unique_ptr<nixlLibfabricEngine> engine_;
    vector<uint8_t> buf_;
    nixlBackendMD *local_md_ = nullptr;
    nixlBackendMD *remote_md_ = nullptr;
    vector<pair<nixl_meta_dlist_t, nixl_meta_dlist_t>> descs_;
    notif_list_t collected_;
    vector<nixlBackendReqH *> handles_;
};

int
fail(const char *name, const string &why) {
    cerr << "FAIL " << name << ": " << why << endl;
    return 1;
}

bool
contains(const notif_list_t &l, const string &msg) {
    for (const auto &n : l) {
        if (n.first == kAgent && n.second == msg) {
            return true;
        }
    }
    return false;
}

// Wrap the counter back to x, then WRITE B of b_descs descriptors with a notification and its
// writes held back. B's notification must not surface before B's data. Returns 0 if it did not.
int
checkReuse(Fixture &f, const char *name, uint32_t x, size_t b_descs) {
    // 2. Wrap the counter so B's post draws X again
    nixlBackendReqH *b = f.prep("notif-B", b_descs);
    if (!advanceXferIdTo(x)) {
        return fail(name, "could not advance the xfer_id counter");
    }

    // 3. Hold B's writes; its notification goes out at once, as postXfer sends it after posting
    memset(f.src(), kNew, Fixture::total());
    memset(f.dst(), kOld, Fixture::total());
    mock_loopback_defer_writes(true);
    nixl_status_t post_b = f.post(b, "notif-B", b_descs);
    if (post_b != NIXL_IN_PROG) {
        return fail(name, "postXfer B returned " + to_string(post_b) + ", expected IN_PROG");
    }
    if (xferIdOf(b) != x) {
        return fail(name,
                    "WRITE B got xfer_id " + to_string(xferIdOf(b)) + " instead of " +
                        to_string(x) + " (another caller drew an id); rerun");
    }
    if (!f.waitSettled()) {
        return fail(name, "notification of WRITE B was not processed");
    }
    const size_t held = mock_loopback_deferred_writes();
    notif_list_t n = f.drainNotifs();
    const bool early = contains(n, "notif-B");
    const size_t landed = f.dstBytesEqual(kNew, b_descs);
    cout << "WRITE B xfer_id=" << xferIdOf(b) << " writes held=" << held
         << " notification delivered=" << (early ? "YES" : "no") << " dst bytes new=" << landed
         << "/" << b_descs * kDescSize << endl;

    // 4. Let B's writes land and finish
    mock_loopback_defer_writes(false);
    mock_loopback_release_writes();
    if (f.wait(b, NIXL_IN_PROG) != NIXL_SUCCESS || !f.waitSettled()) {
        return fail(name, "WRITE B did not complete after its writes were released");
    }
    if (early) {
        return fail(name,
                    "BUG: WRITE B's notification was delivered with " + to_string(held) +
                        " of its writes not yet placed (dst holds old data in " +
                        to_string(b_descs * kDescSize - landed) +
                        " bytes). The stale pending entry for xfer_id " + to_string(x) +
                        " satisfied the completion count.");
    }
    if (!contains(n, "notif-B")) {
        n = f.drainNotifs();
    }
    if (!contains(n, "notif-B")) {
        return fail(name, "notification of WRITE B was never delivered");
    }
    if (f.dstBytesEqual(kNew, b_descs) != b_descs * kDescSize) {
        return fail(name, "destination data mismatch after WRITE B");
    }
    return 0;
}

// WRITE A (with or without a notification), wrap the counter back to A's id, then WRITE B with a
// notification and its writes held back. B's notification must not surface before B's data.
int
runWrap(const char *name, bool a_has_notif) {
    cout << "--- " << name << endl;
    Fixture f;

    // 1. WRITE A, data delivered normally
    const string notif_a = a_has_notif ? "notif-A" : "";
    nixlBackendReqH *a = f.prep(notif_a);
    memset(f.src(), 0x11, Fixture::total());
    if (f.wait(a, f.post(a, notif_a)) != NIXL_SUCCESS) {
        return fail(name, "WRITE A did not complete");
    }
    if (!f.waitSettled()) {
        return fail(name, "CQs did not drain after WRITE A");
    }
    notif_list_t n = f.drainNotifs();
    if (a_has_notif && !contains(n, notif_a)) {
        return fail(name, "notification of WRITE A was not delivered");
    }
    const uint32_t x = xferIdOf(a);
    cout << "WRITE A xfer_id=" << x << " notif=" << (a_has_notif ? "yes" : "no (stranded entry)")
         << endl;

    if (checkReuse(f, name, x, kDescs)) {
        return 1;
    }
    cout << "PASS " << name << endl;
    return 0;
}

// WRITE C with xfer_id 0 and its writes held; then a genNotif, which always uses xfer_id 0.
int
runGenNotifId0() {
    const char *name = "gennotif_id0";
    cout << "--- " << name << endl;
    Fixture f;

    nixlBackendReqH *c = f.prep("notif-C");
    // Aim C at id 0, which genNotif used to send with. If the counter skips 0, C gets 1;
    // genNotif must still not collide with it.
    advanceXferIdTo(0);
    memset(f.src(), kNew, Fixture::total());
    mock_loopback_defer_writes(true);
    if (f.post(c, "notif-C") != NIXL_IN_PROG) {
        return fail(name, "postXfer C did not return IN_PROG");
    }
    const uint32_t c_id = xferIdOf(c);
    if (!f.waitSettled()) {
        return fail(name, "notification of WRITE C was not processed");
    }
    if (f.engine().genNotif(kAgent, "notif-G") != NIXL_SUCCESS) {
        return fail(name, "genNotif failed");
    }
    if (!f.waitSettled()) {
        return fail(name, "genNotif was not processed");
    }
    notif_list_t n = f.drainNotifs();

    mock_loopback_defer_writes(false);
    mock_loopback_release_writes();
    if (f.wait(c, NIXL_IN_PROG) != NIXL_SUCCESS || !f.waitSettled()) {
        return fail(name, "WRITE C did not complete after its writes were released");
    }
    notif_list_t more = f.drainNotifs();
    n.insert(n.end(), more.begin(), more.end());

    const bool got_c = contains(n, "notif-C");
    const bool got_g = contains(n, "notif-G");
    cout << "WRITE C xfer_id=" << c_id << " notif-C delivered=" << (got_c ? "yes" : "NO")
         << " genNotif delivered=" << (got_g ? "yes" : "NO") << endl;
    if (!got_g) {
        return fail(name,
                    "BUG: genNotif collided with pending WRITE C (xfer_id " + to_string(c_id) +
                        ") and was dropped as a duplicate fragment");
    }
    if (!got_c) {
        return fail(name, "notification of WRITE C was never delivered");
    }
    cout << "PASS " << name << endl;
    return 0;
}

// WRITE A with a notification fails in postXfer after some of its writes went out: a write fails
// to post (write_err_idx >= 0), or the notification send does. The target must drop A's entry
// without delivering notif-A, so that a smaller WRITE B reusing A's id is not released by A's
// writes.
int
runAbort(const char *name, bool progress_thread, long write_err_idx, bool fail_notif) {
    cout << "--- " << name << endl;
    Fixture f(progress_thread, kShortTimeoutMs);

    nixlBackendReqH *a = f.prep("notif-A");
    memset(f.src(), 0x11, Fixture::total());
    mock_loopback_arm_post_errors(write_err_idx, fail_notif ? 1 : 0);
    const nixl_status_t post_a = f.post(a, "notif-A");
    const long injected = mock_loopback_post_errors();
    mock_loopback_arm_post_errors(-1, 0);
    if (injected != 1) {
        return fail(name, "expected 1 injected post error, got " + to_string(injected));
    }
    if (post_a >= 0) {
        return fail(name, "postXfer A returned " + to_string(post_a) + ", expected an error");
    }
    if (!f.waitSettled()) {
        return fail(name, "CQs did not drain after failed WRITE A");
    }
    if (contains(f.drainNotifs(), "notif-A")) {
        return fail(name, "notification of failed WRITE A was delivered");
    }
    const uint32_t x = xferIdOf(a);
    const size_t pending = f.engine().getPendingNotificationCount();
    cout << "WRITE A xfer_id=" << x << " postXfer=" << post_a
         << (fail_notif ? " (notification send failed)" : " (write post failed)")
         << " pending=" << pending << endl;
    // At once, not by expiry: the initiator told the target to drop A
    if (pending != 0) {
        return fail(name, "BUG: target still holds " + to_string(pending) + " entries for A");
    }

    // Late traffic for A's id is ignored for stale_entry_timeout_ms: wait that out (a 28-bit id
    // takes minutes to come round), then reuse it. B has fewer writes than A got out, so a
    // leftover entry for A would release B at once.
    this_thread::sleep_for(kPastTimeout);
    if (checkReuse(f, name, x, 4)) {
        return 1;
    }
    cout << "PASS " << name << endl;
    return 0;
}

// WRITE A fails in postXfer, at its write_err_idx-th write or at its notification send, while the
// writes that went out are held past the timeout
int
runWaitTimeout(const char *name, bool progress_thread, long write_err_idx, bool fail_notif) {
    cout << "--- " << name << endl;
    Fixture f(progress_thread, kShortTimeoutMs);

    nixlBackendReqH *a = f.prep("notif-A");
    memset(f.src(), kNew, Fixture::total());
    memset(f.dst(), kOld, Fixture::total());
    mock_loopback_defer_writes(true);
    mock_loopback_arm_post_errors(write_err_idx, fail_notif ? 1 : 0);
    const auto t0 = steady_clock::now();
    const nixl_status_t post_a = f.post(a, "notif-A");
    const auto waited = duration_cast<milliseconds>(steady_clock::now() - t0);
    const long injected = mock_loopback_post_errors();
    mock_loopback_arm_post_errors(-1, 0);
    const size_t held = mock_loopback_deferred_writes();
    const uint32_t x = xferIdOf(a);
    cout << "WRITE A xfer_id=" << x << " postXfer=" << post_a << " after " << waited.count()
         << " ms, writes held=" << held << endl;
    const size_t want_held = write_err_idx >= 0 ? static_cast<size_t>(write_err_idx) : kDescs;
    if (injected != 1 || held != want_held) {
        return fail(name,
                    "expected 1 injected post error and " + to_string(want_held) +
                        " held writes, got " + to_string(injected) + " and " + to_string(held));
    }
    if (post_a >= 0) {
        return fail(name, "postXfer A returned " + to_string(post_a) + ", expected an error");
    }
    if (waited < milliseconds(kShortTimeoutMs)) {
        return fail(name, "postXfer A returned before the timeout, with its writes in flight");
    }
    if (waited >= kDeadline) {
        return fail(name, "BUG: postXfer A blocked on writes that never complete");
    }

    // Reposting would reset the counts that the held writes' completions still update
    const nixl_status_t repost = f.post(a, "notif-A");
    if (repost != NIXL_ERR_BACKEND || mock_loopback_deferred_writes() != held) {
        return fail(name,
                    "repost of A returned " + to_string(repost) +
                        " with its writes in flight, expected NIXL_ERR_BACKEND and no new writes");
    }

    // Released now, the handle must outlive the completions of the held writes
    f.release(a);
    mock_loopback_defer_writes(false);
    mock_loopback_release_writes();
    if (!f.waitSettled()) {
        return fail(name, "CQs did not drain after A's writes were released");
    }
    if (contains(f.drainNotifs(), "notif-A")) {
        return fail(name, "notification of failed WRITE A was delivered");
    }
    // The next release frees A
    f.release(f.prep("notif-reap"));

    this_thread::sleep_for(kPastTimeout);
    const size_t pending = f.engine().getPendingNotificationCount();
    if (pending > 1) {
        return fail(name, "target holds " + to_string(pending) + " entries for A's id");
    }
    if (checkReuse(f, name, x, 4)) {
        return 1;
    }
    cout << "PASS " << name << endl;
    return 0;
}

// WRITE A's notification send fails in its CQ; delivered: the message reached the target anyway.
// checkXfer must fail A, and the target must not keep A's entry around to meet a later WRITE B.
int
runNotifCqFail(const char *name, bool progress_thread, bool delivered) {
    cout << "--- " << name << endl;
    Fixture f(progress_thread, kShortTimeoutMs);

    nixlBackendReqH *a = f.prep("notif-A");
    memset(f.src(), 0x11, Fixture::total());
    mock_loopback_arm_notif_faults(0, 0, 1, delivered);
    const nixl_status_t post_a = f.post(a, "notif-A");
    // Without a progress thread postXfer may read the send's CQ error itself and fail the post;
    // otherwise checkXfer must report it
    const nixl_status_t check_a = post_a < 0 ? post_a : f.wait(a, post_a);
    const long cq_errors = mock_loopback_notif_cq_errors();
    mock_loopback_arm_notif_faults(0, 0, 0, false);
    if (cq_errors != 1) {
        return fail(name, "expected 1 notification CQ error, got " + to_string(cq_errors));
    }
    if (!f.waitSettled()) {
        return fail(name, "CQs did not drain after WRITE A");
    }
    const bool got_a = contains(f.drainNotifs(), "notif-A");
    const size_t pending = f.engine().getPendingNotificationCount();
    const uint32_t x = xferIdOf(a);
    cout << "WRITE A xfer_id=" << x << " postXfer=" << post_a << " checkXfer=" << check_a
         << " notif-A delivered=" << (got_a ? "yes" : "no") << " pending=" << pending << endl;
    if (check_a >= 0) {
        return fail(name,
                    "WRITE A completed with " + to_string(check_a) +
                        " although its notification failed to send");
    }
    if (!delivered && got_a) {
        return fail(name, "lost notification of WRITE A was delivered");
    }
    if (!delivered && pending != 0) {
        return fail(name, "target still holds " + to_string(pending) + " entries for WRITE A");
    }
    // Delivered: the drop request found no entry and waits for writes that already came, so it
    // must expire. Otherwise late traffic for A's id is ignored for the timeout. Either way, wait
    // the timeout out before reusing the id (a 28-bit id takes minutes to come round).
    this_thread::sleep_for(kPastTimeout);

    if (checkReuse(f, name, x, 4)) {
        return 1;
    }
    if (f.engine().getPendingNotificationCount() != 0) {
        return fail(name, "pending entries left after WRITE B");
    }
    cout << "PASS " << name << endl;
    return 0;
}

// WRITE A's notification has 2 fragments: fragment 0 is held back, fragment 1 fails to send. The
// target drops A; then fragment 0 arrives late and must be ignored.
int
runLateFragment() {
    const char *name = "late_fragment";
    cout << "--- " << name << endl;
    Fixture f(true, kShortTimeoutMs);

    const string msg(BinaryNotification::MAX_FRAGMENT_SIZE + 1000, 'L');
    nixlBackendReqH *a = f.prep(msg);
    memset(f.src(), 0x11, Fixture::total());
    mock_loopback_arm_notif_faults(1, 1, 0, false);
    mock_loopback_defer_notifications(true);
    const nixl_status_t post_a = f.post(a, msg);
    mock_loopback_defer_notifications(false);
    mock_loopback_arm_notif_faults(0, 0, 0, false);
    if (post_a >= 0) {
        return fail(name, "postXfer A returned " + to_string(post_a) + ", expected an error");
    }
    if (!f.waitSettled()) {
        return fail(name, "CQs did not drain after failed WRITE A");
    }
    const size_t pending_before = f.engine().getPendingNotificationCount();
    const size_t released = mock_loopback_release_notifications();
    if (!f.waitSettled()) {
        return fail(name, "late fragment was not processed");
    }
    const size_t pending_after = f.engine().getPendingNotificationCount();
    const uint32_t x = xferIdOf(a);
    cout << "WRITE A xfer_id=" << x << " postXfer=" << post_a << " pending=" << pending_before
         << " late fragments=" << released << " pending after them=" << pending_after << endl;
    if (released != 1) {
        return fail(name, "expected 1 held fragment, got " + to_string(released));
    }
    if (contains(f.drainNotifs(), msg)) {
        return fail(name, "notification of failed WRITE A was delivered");
    }
    if (pending_before != 0 || pending_after != 0) {
        return fail(name,
                    "BUG: target holds " + to_string(pending_after) +
                        " entries after the late fragment of dropped WRITE A");
    }

    // Wait out the window in which late traffic for A's id is ignored, then reuse the id
    this_thread::sleep_for(kPastTimeout);
    if (checkReuse(f, name, x, 4)) {
        return 1;
    }
    cout << "PASS " << name << endl;
    return 0;
}

// One engine of the two-engine case
struct Peer {
    string name;
    nixl_b_params_t params;
    unique_ptr<nixlLibfabricEngine> engine;
    vector<uint8_t> buf = vector<uint8_t>(2 * kDescSize, 0);
    nixlBackendMD *md = nullptr;
    string conn_info;

    Peer(const string &n, size_t stale_timeout_ms) : name(n) {
        params["stale_entry_timeout_ms"] = to_string(stale_timeout_ms);
        nixlBackendInitParams init;
        init.localAgent = name;
        init.type = "LIBFABRIC";
        init.customParams = &params;
        init.enableProgTh = true;
        init.pthrDelay = 10;
        engine = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine->getInitErr(), "Failed to initialize engine", name);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf.data());
        reg.len = buf.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine->registerMem(reg, DRAM_SEG, md) == NIXL_SUCCESS, "registerMem failed", name);
        nixl_exit_on_failure(
            engine->getConnInfo(conn_info) == NIXL_SUCCESS, "getConnInfo failed", name);
    }
};

// Sender x writes 2 descriptors of its buffer to target y's, with a notification, the writes held
// back. Returns the handle; remote_md is y's memory as loaded on x.
nixlBackendReqH *
postHeldWrite(Peer &x, Peer &y, nixlBackendMD *remote_md, const string &notif) {
    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    for (size_t k = 0; k < 2; k++) {
        nixlMetaDesc d;
        d.addr = reinterpret_cast<uintptr_t>(x.buf.data() + k * kDescSize);
        d.len = kDescSize;
        d.devId = 0;
        d.metadataP = x.md;
        src.addDesc(d);
        d.addr = reinterpret_cast<uintptr_t>(y.buf.data() + k * kDescSize);
        d.metadataP = remote_md;
        dst.addDesc(d);
    }
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = notif;
    nixlBackendReqH *h = nullptr;
    nixl_exit_on_failure(x.engine->prepXfer(NIXL_WRITE, src, dst, y.name, h, &opt) == NIXL_SUCCESS,
                         "prepXfer failed",
                         x.name);
    mock_loopback_defer_writes(true);
    const nixl_status_t st = x.engine->postXfer(NIXL_WRITE, src, dst, y.name, h, &opt);
    nixl_exit_on_failure(st >= 0, "postXfer failed", x.name);
    return h;
}

nixlBackendMD *
loadRemote(Peer &x, Peer &y) {
    string pub;
    nixl_exit_on_failure(
        y.engine->getPublicData(y.md, pub) == NIXL_SUCCESS, "getPublicData failed", y.name);
    nixlBlobDesc blob;
    blob.addr = reinterpret_cast<uintptr_t>(y.buf.data());
    blob.len = y.buf.size();
    blob.devId = 0;
    blob.metaInfo = pub;
    nixlBackendMD *rmd = nullptr;
    nixl_exit_on_failure(x.engine->loadRemoteMD(blob, DRAM_SEG, y.name, rmd) == NIXL_SUCCESS,
                         "loadRemoteMD failed",
                         x.name);
    return rmd;
}

bool
waitFor(const function<bool()> &cond) {
    const auto deadline = steady_clock::now() + kDeadline;
    while (!cond() && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(1));
    }
    return cond();
}

bool
gotNotif(Peer &p, const string &msg) {
    notif_list_t l;
    p.engine->getNotifs(l);
    for (const auto &n : l) {
        if (n.second == msg) {
            return true;
        }
    }
    return false;
}

int
runPeerPurge() {
    const char *name = "peer_purge";
    cout << "--- " << name << endl;
    Peer x("PurgeSender", NIXL_LIBFABRIC_DEFAULT_STALE_ENTRY_TIMEOUT_MS);
    Peer y("PurgeTarget", kShortTimeoutMs);
    nixl_exit_on_failure(x.engine->loadRemoteConnInfo(y.name, y.conn_info) == NIXL_SUCCESS,
                         "loadRemoteConnInfo(x, y) failed");
    nixl_exit_on_failure(y.engine->loadRemoteConnInfo(x.name, x.conn_info) == NIXL_SUCCESS,
                         "loadRemoteConnInfo(y, x) failed");
    nixl_exit_on_failure(x.engine->connect(y.name) == NIXL_SUCCESS, "connect(x, y) failed");
    nixl_exit_on_failure(y.engine->connect(x.name) == NIXL_SUCCESS, "connect(y, x) failed");
    auto pending = [&y]() { return y.engine->getPendingNotificationCount(); };

    // 1. The sender rebuilds its side while the target holds its WRITE's notification
    nixlBackendMD *rmd = loadRemote(x, y);
    nixlBackendReqH *h1 = postHeldWrite(x, y, rmd, "notif-1");
    if (!waitFor([&] { return pending() == 1; })) {
        return fail(name, "target did not get the notification of the held WRITE");
    }
    nixl_exit_on_failure(x.engine->disconnect(y.name) == NIXL_SUCCESS, "disconnect(x, y) failed");
    nixl_exit_on_failure(x.engine->loadRemoteConnInfo(y.name, y.conn_info) == NIXL_SUCCESS,
                         "loadRemoteConnInfo(x, y) after disconnect failed");
    nixl_exit_on_failure(x.engine->connect(y.name) == NIXL_SUCCESS, "reconnect(x, y) failed");
    const size_t after_rebuild = pending();
    // The old side's writes land after the purge and leave a placeholder that cannot complete
    mock_loopback_defer_writes(false);
    mock_loopback_release_writes();
    waitFor([&] { return x.engine->checkXfer(h1) != NIXL_IN_PROG; });
    waitFor([] { return mock_loopback_settled(); });
    const size_t after_late_writes = pending();
    // Past the timeout, any new entry on the target sweeps the placeholder away
    this_thread::sleep_for(kPastTimeout);
    x.engine->genNotif(y.name, "ping-1");
    waitFor([&] { return gotNotif(y, "ping-1"); });
    const size_t after_expiry = pending();
    cout << "rebuild: pending before=1 after rebuild=" << after_rebuild
         << " after late writes=" << after_late_writes << " after expiry=" << after_expiry << endl;
    if (after_rebuild != 0) {
        return fail(name, "BUG: target kept the rebuilt sender's pending notification");
    }
    if (after_expiry != 0) {
        return fail(name, "BUG: the old side's late writes left an entry that never expired");
    }

    // 2. The target disconnects the sender while it holds its WRITE's notification
    x.engine->unloadMD(rmd);
    rmd = loadRemote(x, y);
    nixlBackendReqH *h2 = postHeldWrite(x, y, rmd, "notif-2");
    if (!waitFor([&] { return pending() == 1; })) {
        return fail(name, "target did not get the notification of the second held WRITE");
    }
    nixl_exit_on_failure(y.engine->disconnect(x.name) == NIXL_SUCCESS, "disconnect(y, x) failed");
    const size_t after_disconnect = pending();
    mock_loopback_defer_writes(false);
    mock_loopback_release_writes();
    waitFor([&] { return x.engine->checkXfer(h2) != NIXL_IN_PROG; });
    waitFor([] { return mock_loopback_settled(); });
    this_thread::sleep_for(kPastTimeout);
    y.engine->genNotif(y.name, "ping-2");
    waitFor([&] { return gotNotif(y, "ping-2"); });
    const size_t after_expiry2 = pending();
    cout << "disconnect: pending before=1 after disconnect=" << after_disconnect
         << " after expiry=" << after_expiry2 << endl;
    if (after_disconnect != 0) {
        return fail(name, "BUG: target kept the disconnected sender's pending notification");
    }
    if (after_expiry2 != 0) {
        return fail(name, "BUG: late writes from the disconnected sender never expired");
    }

    x.engine->releaseReqH(h1);
    x.engine->releaseReqH(h2);
    x.engine->unloadMD(rmd);
    x.engine->disconnect(y.name);
    x.engine->deregisterMem(x.md);
    y.engine->deregisterMem(y.md);
    // The target replied to the sender's re-establishment: tear it down first (see
    // libfabric_backend_test)
    y.engine.reset();
    x.engine.reset();
    cout << "PASS " << name << endl;
    return 0;
}

int
runVersionReject() {
    const char *name = "version_reject";
    cout << "--- " << name << endl;
    Peer x("RejectSender", NIXL_LIBFABRIC_DEFAULT_STALE_ENTRY_TIMEOUT_MS);
    Peer y("RejectTarget", NIXL_LIBFABRIC_DEFAULT_STALE_ENTRY_TIMEOUT_MS);
    nixl_exit_on_failure(x.engine->loadRemoteConnInfo(y.name, y.conn_info) == NIXL_SUCCESS,
                         "loadRemoteConnInfo(x, y) failed");
    nixl_exit_on_failure(y.engine->loadRemoteConnInfo(x.name, x.conn_info) == NIXL_SUCCESS,
                         "loadRemoteConnInfo(y, x) failed");
    nixl_exit_on_failure(x.engine->connect(y.name) == NIXL_SUCCESS, "connect(x, y) failed");
    nixl_exit_on_failure(y.engine->connect(x.name) == NIXL_SUCCESS, "connect(y, x) failed");
    auto pending = [&y]() { return y.engine->getPendingNotificationCount(); };

    // The default timeout: the entry, complete but for its writes, must go without expiring
    nixlBackendMD *rmd = loadRemote(x, y);
    nixlBackendReqH *h = postHeldWrite(x, y, rmd, "notif-1");
    if (!waitFor([&] { return pending() == 1; })) {
        return fail(name, "target did not get the notification of the held WRITE");
    }
    nixlLibfabricEngineTestAccess::handshake(
        *y.engine, static_cast<uint16_t>(NIXL_LIBFABRIC_PROTO_VERSION - 1), x.name);
    const size_t after_reject = pending();
    cout << "version reject: pending before=1 after=" << after_reject << endl;

    mock_loopback_defer_writes(false);
    mock_loopback_release_writes();
    waitFor([&] { return x.engine->checkXfer(h) != NIXL_IN_PROG; });
    waitFor([] { return mock_loopback_settled(); });
    x.engine->releaseReqH(h);
    x.engine->unloadMD(rmd);
    x.engine->disconnect(y.name);
    x.engine->deregisterMem(x.md);
    y.engine->deregisterMem(y.md);
    y.engine.reset();
    x.engine.reset();
    if (after_reject != 0) {
        return fail(name, "BUG: target kept the pending notification of a rejected peer");
    }
    cout << "PASS " << name << endl;
    return 0;
}

} // namespace

int
main() {
    mock_loopback_install();

    int failures = 0;
    failures += runWrap("control", true);
    failures += runWrap("stale_entry", false);
    failures += runGenNotifId0();
    failures += runAbort("partial_post", /*progress_thread=*/false, /*write_err_idx=*/6, false);
    failures += runAbort("notif_send_fail", /*progress_thread=*/true, -1, /*fail_notif=*/true);
    failures += runAbort("notif_send_fail_nopt", /*progress_thread=*/false, -1, true);
    failures += runNotifCqFail("notif_cq_fail", /*progress_thread=*/true, /*delivered=*/false);
    failures += runNotifCqFail("notif_cq_fail_nopt", /*progress_thread=*/false, false);
    failures += runNotifCqFail("notif_cq_fail_delivered", true, /*delivered=*/true);
    failures += runLateFragment();
    failures += runPeerPurge();
    failures += runVersionReject();
    failures += runWaitTimeout("wait_timeout", /*progress_thread=*/true, -1, /*fail_notif=*/true);
    failures += runWaitTimeout("wait_timeout_nopt", /*progress_thread=*/false, 6, false);
    if (failures) {
        cerr << failures << " case(s) failed" << endl;
        return 1;
    }
    cout << "libfabric_xfer_id_wrap_test OK" << endl;
    return 0;
}
