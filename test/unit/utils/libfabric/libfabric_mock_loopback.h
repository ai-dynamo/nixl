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

/*
 * In-process loopback data path on top of libfabric_mock_stubs.h, so a whole
 * nixlLibfabricEngine can move data and control messages between its own
 * endpoints without hardware, and a test can make a chosen write fail with a
 * CQ error.
 *
 *  - fi_getname gives every endpoint a unique name, so the AV stub hands out
 *    one fi_addr per endpoint.
 *  - fi_writemsg copies the data (FI_MR_VIRT_ADDR: the RMA address is the
 *    target's virtual address), queues the local completion on the sender's CQ
 *    and, with FI_REMOTE_CQ_DATA, the remote completion on the target's CQ.
 *  - fi_senddata copies the payload into a buffer the target posted with
 *    fi_recvmsg and queues the FI_SEND / FI_RECV completions.
 *  - fi_cq_readfrom / fi_cq_readerr return the queued entries; an error entry
 *    makes readfrom return -FI_EAVAIL until readerr consumes it, as libfabric
 *    does.
 *
 * Call mock_loopback_install() before creating any rail. Include this header
 * in exactly one translation unit per test executable.
 */
#ifndef NIXL_TEST_UNIT_UTILS_LIBFABRIC_LIBFABRIC_MOCK_LOOPBACK_H
#define NIXL_TEST_UNIT_UTILS_LIBFABRIC_LIBFABRIC_MOCK_LOOPBACK_H

#include "libfabric_mock_stubs.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <rdma/fi_errno.h>

namespace mock_loopback {

struct CqEntry {
    fi_cq_data_entry entry{};
    fi_addr_t src_addr = FI_ADDR_NOTAVAIL;
    bool is_error = false;
    fi_cq_err_entry err{};
};

struct Cq {
    std::deque<CqEntry> entries;
    // True once a read found the queue empty after the last push or pop. The progress thread
    // runs a batch's callbacks before it reads that CQ again, so this also means those
    // callbacks have returned.
    bool settled = true;
};

struct PostedRecv {
    void *buf;
    size_t len;
    void *context;
};

struct Ep {
    std::string name; // LF_EP_NAME_MAX_LEN bytes, the key the AV stub uses
    fid_cq *cq = nullptr;
    std::deque<PostedRecv> recvs;
};

// A write held back by defer_writes: its data, local and remote completions are applied together
// by mock_loopback_release_writes().
struct DeferredWrite {
    void *dst;
    std::vector<uint8_t> data; // source bytes as they were at post time
    fid_cq *src_cq;
    CqEntry local;
    fid_cq *dst_cq; // nullptr without FI_REMOTE_CQ_DATA
    CqEntry remote;
};

// A NOTIFICATION send held back by defer_notifications: the sender already has its successful
// send completion; mock_loopback_release_notifications() delivers it to the receiver.
struct DeferredSend {
    Ep *dst;
    std::vector<uint8_t> data;
    uint64_t imm;
    fi_addr_t src_addr;
};

struct State {
    std::mutex mutex;
    std::unordered_map<fid_cq *, Cq> cqs;
    std::unordered_map<fid_ep *, Ep> eps;
    uint64_t next_ep_id = 0;

    // Failure injection: the fail_write_index-th write with remote CQ data posted since the
    // last arm (0-based) completes with a CQ error, and its data and remote completion are
    // never delivered. -1 disables it.
    long fail_write_index = -1;
    long writes_seen = 0;
    long writes_failed = 0;

    // When set, fi_senddata returns -FI_EAGAIN for the next NOTIFICATION message until
    // hold_writes writes were posted (the progress thread may post them from its queue) and every
    // CQ is drained and settled, so the progress thread has run every write completion (the CQ
    // error included) before postXfer reaches its immediate completion check. Cleared once that
    // message is released, so a retry of it for another reason is not held or counted again.
    bool hold_notification = false;
    long hold_writes = 0;
    long notifications_held = 0;
    bool hold_timed_out = false;
    std::chrono::steady_clock::time_point hold_start{};
    bool holding = false;

    // When set, writes are queued instead of executed, while sends still go through at once. This
    // models an out-of-order fabric (EFA) on which a small notification reaches the target before
    // the data of the writes posted ahead of it.
    bool defer_writes = false;
    std::deque<DeferredWrite> deferred;

    // Post-time failures, as a provider returning an error from the call itself (not a CQ error):
    // fi_writemsg returns -FI_EIO for the post_error_write_index-th write with remote CQ data
    // since the last mock_loopback_arm_post_errors() (0-based; -1: never), and fi_senddata returns
    // -FI_EIO for the next fail_notification_sends NOTIFICATION messages.
    long post_error_write_index = -1;
    long fail_notification_sends = 0;
    long post_errors = 0;

    // NOTIFICATION faults armed by mock_loopback_arm_notif_faults(). The first notif_skip
    // NOTIFICATION sends go through untouched, then fail_notification_sends (above) fail at the
    // call, then cq_fail_notification_sends complete with a CQ error: delivered to the receiver
    // first when cq_fail_delivers (the message arrived, the ack did not), else lost.
    long notif_skip = 0;
    long cq_fail_notification_sends = 0;
    bool cq_fail_delivers = false;
    long notif_cq_errors = 0;

    // When set, NOTIFICATION sends complete at once on the sender but reach the receiver only on
    // mock_loopback_release_notifications(): a fragment that arrives late, after messages sent
    // after it.
    bool defer_notifications = false;
    std::deque<DeferredSend> deferred_sends;
};

static State &
state() {
    static State s;
    return s;
}

static constexpr auto kHoldTimeout = std::chrono::seconds(5);

static Ep *
findEpByName(State &s, const std::string &name) {
    for (auto &[ep, info] : s.eps) {
        if (info.name == name) {
            return &info;
        }
    }
    return nullptr;
}

static Ep *
findEpByAddr(State &s, fi_addr_t addr) {
    for (const auto &[name, fi_addr] : av_inserted_stub) {
        if (fi_addr == addr) {
            return findEpByName(s, name);
        }
    }
    return nullptr;
}

static fi_addr_t
addrOfName(const std::string &name) {
    auto it = av_inserted_stub.find(name);
    return it == av_inserted_stub.end() ? FI_ADDR_NOTAVAIL : it->second;
}

static void
push(State &s, fid_cq *cq, const CqEntry &e) {
    Cq &q = s.cqs[cq];
    q.entries.push_back(e);
    q.settled = false;
}

// --- CQ ---

static int
cqOpen(struct fid_domain *domain, struct fi_cq_attr *attr, struct fid_cq **cq, void *context) {
    int ret = fi_cq_open_stub(domain, attr, cq, context);
    if (ret == 0) {
        std::lock_guard<std::mutex> lock(state().mutex);
        state().cqs[*cq] = Cq{};
    }
    return ret;
}

static int
cqClose(struct fid *fid) {
    {
        std::lock_guard<std::mutex> lock(state().mutex);
        state().cqs.erase(reinterpret_cast<fid_cq *>(fid));
    }
    return fi_cq_close_stub(fid);
}

static ssize_t
cqReadfrom(struct fid_cq *cq, void *buf, size_t count, fi_addr_t *src_addr) {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto it = s.cqs.find(cq);
    if (it == s.cqs.end()) {
        return -FI_EINVAL;
    }
    Cq &q = it->second;
    if (q.entries.empty()) {
        q.settled = true;
        return -FI_EAGAIN;
    }
    if (q.entries.front().is_error) {
        return -FI_EAVAIL;
    }
    auto *out = static_cast<fi_cq_data_entry *>(buf);
    size_t n = 0;
    while (n < count && !q.entries.empty() && !q.entries.front().is_error) {
        out[n] = q.entries.front().entry;
        if (src_addr) {
            src_addr[n] = q.entries.front().src_addr;
        }
        q.entries.pop_front();
        ++n;
    }
    q.settled = false;
    return static_cast<ssize_t>(n);
}

static ssize_t
cqRead(struct fid_cq *cq, void *buf, size_t count) {
    return cqReadfrom(cq, buf, count, nullptr);
}

static ssize_t
cqReaderr(struct fid_cq *cq, struct fi_cq_err_entry *buf, uint64_t flags) {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto it = s.cqs.find(cq);
    if (it == s.cqs.end() || it->second.entries.empty() || !it->second.entries.front().is_error) {
        return -FI_EAGAIN;
    }
    *buf = it->second.entries.front().err;
    it->second.entries.pop_front();
    it->second.settled = false;
    return 1;
}

// --- AV ---

static int
avInsert(struct fid_av *av,
         const void *addr,
         size_t count,
         fi_addr_t *fi_addr,
         uint64_t flags,
         void *context) {
    std::lock_guard<std::mutex> lock(state().mutex);
    return fi_av_insert_stub(av, addr, count, fi_addr, flags, context);
}

// --- EP ---

static int
epOpen(struct fid_domain *domain, struct fi_info *info, struct fid_ep **ep, void *context);

static int
epBind(struct fid *fid, struct fid *bfid, uint64_t flags) {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto cq = reinterpret_cast<fid_cq *>(bfid);
    if (s.cqs.count(cq)) {
        s.eps[reinterpret_cast<fid_ep *>(fid)].cq = cq;
    }
    return 0;
}

static int
epClose(struct fid *fid) {
    {
        std::lock_guard<std::mutex> lock(state().mutex);
        state().eps.erase(reinterpret_cast<fid_ep *>(fid));
    }
    return fi_ep_close_stub(fid);
}

static int
epGetname(fid_t fid, void *addr, size_t *addrlen) {
    // As libfabric: a buffer too small for the name gets -FI_ETOOSMALL and the size it needs
    if (*addrlen < LF_EP_NAME_MAX_LEN) {
        *addrlen = LF_EP_NAME_MAX_LEN;
        return -FI_ETOOSMALL;
    }
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    memset(addr, 0, LF_EP_NAME_MAX_LEN);
    snprintf(static_cast<char *>(addr),
             LF_EP_NAME_MAX_LEN,
             "mock-loopback-ep-%lu",
             static_cast<unsigned long>(s.next_ep_id++));
    *addrlen = LF_EP_NAME_MAX_LEN;
    s.eps[reinterpret_cast<fid_ep *>(fid)].name =
        std::string(static_cast<const char *>(addr), LF_EP_NAME_MAX_LEN);
    return 0;
}

static ssize_t
epRecvmsg(struct fid_ep *ep, const struct fi_msg *msg, uint64_t flags) {
    std::lock_guard<std::mutex> lock(state().mutex);
    state().eps[ep].recvs.push_back(
        {msg->msg_iov[0].iov_base, msg->msg_iov[0].iov_len, msg->context});
    return 0;
}

static bool
allCqsSettled(State &s) {
    for (const auto &[cq, q] : s.cqs) {
        if (!q.entries.empty() || !q.settled) {
            return false;
        }
    }
    return true;
}

static ssize_t
epSenddata(struct fid_ep *ep,
           const void *buf,
           size_t len,
           void *desc,
           uint64_t data,
           fi_addr_t dest_addr,
           void *context) {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);

    if (s.hold_notification && NIXL_GET_MSG_TYPE_FROM_IMM(data) == NIXL_LIBFABRIC_MSG_NOTIFICTION) {
        const auto now = std::chrono::steady_clock::now();
        if (!s.holding) {
            s.holding = true;
            s.hold_start = now;
            ++s.notifications_held;
        }
        if (s.writes_seen < s.hold_writes || !allCqsSettled(s)) {
            if (now - s.hold_start < kHoldTimeout) {
                return -FI_EAGAIN;
            }
            s.hold_timed_out = true;
        }
        s.holding = false;
        s.hold_notification = false;
    }

    const bool is_notif = NIXL_GET_MSG_TYPE_FROM_IMM(data) == NIXL_LIBFABRIC_MSG_NOTIFICTION;
    // Decide this message's fault first, and commit it only once the send goes ahead: a send
    // retried after -FI_EAGAIN must meet the same fault, not skip it or take the next one's
    enum class Fault { none, skip, sync_fail, cq_fail };
    Fault fault = Fault::none;
    if (is_notif) {
        if (s.notif_skip > 0) {
            fault = Fault::skip;
        } else if (s.fail_notification_sends > 0) {
            fault = Fault::sync_fail;
        } else if (s.cq_fail_notification_sends > 0) {
            fault = Fault::cq_fail;
        }
    }
    if (fault == Fault::sync_fail) {
        --s.fail_notification_sends;
        ++s.post_errors;
        return -FI_EIO;
    }

    Ep &src = s.eps[ep];
    Ep *dst = findEpByAddr(s, dest_addr);
    if (!dst || !dst->cq || !src.cq) {
        return -FI_EINVAL;
    }
    const bool cq_fail = fault == Fault::cq_fail;
    // Not delivered now: lost with its CQ error, or held for a later release
    const bool held = is_notif && !cq_fail && s.defer_notifications;
    const bool deliver_now = !held && (!cq_fail || s.cq_fail_delivers);
    if (deliver_now && dst->recvs.empty()) {
        return -FI_EAGAIN; // receiver not ready, the caller retries like on RNR
    }
    if (fault == Fault::skip) {
        --s.notif_skip;
    } else if (cq_fail) {
        --s.cq_fail_notification_sends;
        ++s.notif_cq_errors;
    }

    CqEntry tx;
    tx.entry.op_context = context;
    tx.entry.flags = FI_MSG | FI_SEND;
    tx.entry.len = len;
    if (cq_fail) {
        tx.is_error = true;
        tx.err.op_context = context;
        tx.err.flags = FI_MSG | FI_SEND;
        tx.err.len = len;
        tx.err.err = FI_EIO;
        tx.err.prov_errno = FI_EIO;
    }
    if (!deliver_now) {
        if (held) {
            const auto *p = static_cast<const uint8_t *>(buf);
            s.deferred_sends.push_back(
                {dst, std::vector<uint8_t>(p, p + len), data, addrOfName(src.name)});
        }
        push(s, src.cq, tx);
        return 0;
    }

    PostedRecv recv = dst->recvs.front();
    if (len > recv.len) {
        return -FI_ETRUNC;
    }
    dst->recvs.pop_front();
    memcpy(recv.buf, buf, len);

    CqEntry rx;
    rx.entry.op_context = recv.context;
    rx.entry.flags = FI_MSG | FI_RECV | FI_REMOTE_CQ_DATA;
    rx.entry.len = len;
    rx.entry.buf = recv.buf;
    rx.entry.data = data;
    rx.src_addr = addrOfName(src.name);
    push(s, dst->cq, rx);
    push(s, src.cq, tx);
    return 0;
}

static ssize_t
epWritemsg(struct fid_ep *ep, const struct fi_msg_rma *msg, uint64_t flags) {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);

    Ep &src = s.eps[ep];
    Ep *dst = findEpByAddr(s, msg->addr);
    if (!dst || !dst->cq || !src.cq || msg->iov_count != 1 || msg->rma_iov_count != 1) {
        return -FI_EINVAL;
    }
    const size_t len = msg->msg_iov[0].iov_len;
    const bool remote_cq_data = flags & FI_REMOTE_CQ_DATA;

    if (remote_cq_data && s.writes_seen == s.post_error_write_index) {
        s.post_error_write_index = -1;
        ++s.post_errors;
        return -FI_EIO;
    }

    bool fail = false;
    if (remote_cq_data) {
        fail = (s.writes_seen == s.fail_write_index);
        ++s.writes_seen;
    }

    CqEntry local;
    local.entry.op_context = msg->context;
    local.entry.flags = FI_RMA | FI_WRITE;
    local.entry.len = len;
    if (fail) {
        ++s.writes_failed;
        local.is_error = true;
        local.err.op_context = msg->context;
        local.err.flags = FI_RMA | FI_WRITE;
        local.err.len = len;
        local.err.err = FI_EIO;
        local.err.prov_errno = FI_EIO;
        push(s, src.cq, local);
        return 0;
    }

    if (s.defer_writes) {
        DeferredWrite w;
        w.dst = reinterpret_cast<void *>(msg->rma_iov[0].addr);
        const auto *p = static_cast<const uint8_t *>(msg->msg_iov[0].iov_base);
        w.data.assign(p, p + len);
        w.src_cq = src.cq;
        w.local = local;
        w.dst_cq = remote_cq_data ? dst->cq : nullptr;
        w.remote.entry.flags = FI_RMA | FI_REMOTE_WRITE | FI_REMOTE_CQ_DATA;
        w.remote.entry.len = len;
        w.remote.entry.data = msg->data;
        w.remote.src_addr = addrOfName(src.name);
        s.deferred.push_back(std::move(w));
        return 0;
    }

    memcpy(reinterpret_cast<void *>(msg->rma_iov[0].addr), msg->msg_iov[0].iov_base, len);
    if (remote_cq_data) {
        CqEntry remote;
        remote.entry.flags = FI_RMA | FI_REMOTE_WRITE | FI_REMOTE_CQ_DATA;
        remote.entry.len = len;
        remote.entry.data = msg->data;
        remote.src_addr = addrOfName(src.name);
        push(s, dst->cq, remote);
    }
    push(s, src.cq, local);
    return 0;
}

static fi_ops_rma rma_ops{};

static int
epOpen(struct fid_domain *domain, struct fi_info *info, struct fid_ep **ep, void *context) {
    int ret = fi_endpoint_stub(domain, info, ep, context);
    if (ret == 0) {
        (*ep)->rma = &rma_ops;
        std::lock_guard<std::mutex> lock(state().mutex);
        state().eps[*ep] = Ep{};
    }
    return ret;
}

} // namespace mock_loopback

// Point the shared stub ops tables at the loopback implementation.
[[maybe_unused]] static void
mock_loopback_install() {
    using namespace mock_loopback;
    rma_ops.size = sizeof(rma_ops);
    rma_ops.writemsg = epWritemsg;

    domain_ops_stub.cq_open = cqOpen;
    domain_ops_stub.endpoint = epOpen;
    fi_cq_fid_ops_stub.close = cqClose;
    cq_ops_stub.size = sizeof(cq_ops_stub);
    cq_ops_stub.read = cqRead;
    cq_ops_stub.readfrom = cqReadfrom;
    cq_ops_stub.readerr = cqReaderr;
    av_ops_stub.insert = avInsert;
    fi_ep_fid_ops_stub.bind = epBind;
    fi_ep_fid_ops_stub.close = epClose;
    fi_ep_cm_ops_stub.getname = epGetname;
    fi_ep_msg_ops_stub.recvmsg = epRecvmsg;
    fi_ep_msg_ops_stub.senddata = epSenddata;
}

// Make the k-th write with remote CQ data from now on (0-based) fail with a CQ error; -1 for
// none. With hold_writes > 0, hold the next notification once, until that many writes were
// posted and their completions processed. Also clears the counters.
[[maybe_unused]] static void
mock_loopback_arm(long fail_write_index, long hold_writes) {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.fail_write_index = fail_write_index;
    s.writes_seen = 0;
    s.writes_failed = 0;
    s.hold_notification = hold_writes > 0;
    s.hold_writes = hold_writes;
    s.notifications_held = 0;
    s.hold_timed_out = false;
    s.holding = false;
}

// True when every CQ is drained and was read empty since its last entry: the progress thread has
// run the callbacks of everything it read, so no completion or message is still to be processed.
[[maybe_unused]] static bool
mock_loopback_settled() {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return mock_loopback::allCqsSettled(s);
}

// Make the write_index-th write with remote CQ data from now on (0-based; -1: none) fail to post,
// and the next notification_sends NOTIFICATION messages fail to send, both with -FI_EIO returned by
// the call. Also clears the write counter and post_errors.
[[maybe_unused]] static void
mock_loopback_arm_post_errors(long write_index, long notification_sends) {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.writes_seen = 0;
    s.post_error_write_index = write_index;
    s.fail_notification_sends = notification_sends;
    s.post_errors = 0;
}

// NOTIFICATION faults: let the next skip NOTIFICATION sends through, then fail sync_fail at the
// call (-FI_EIO), then complete cq_fail with a CQ error, delivering them to the receiver first if
// cq_fail_delivers. Also clears the counter read by mock_loopback_notif_cq_errors().
[[maybe_unused]] static void
mock_loopback_arm_notif_faults(long skip, long sync_fail, long cq_fail, bool cq_fail_delivers) {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.notif_skip = skip;
    s.fail_notification_sends = sync_fail;
    s.cq_fail_notification_sends = cq_fail;
    s.cq_fail_delivers = cq_fail_delivers;
    s.notif_cq_errors = 0;
}

[[maybe_unused]] static long
mock_loopback_notif_cq_errors() {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.notif_cq_errors;
}

// Hold NOTIFICATION sends from now on (see State::defer_notifications); false stops holding new
// ones. Held sends stay held until mock_loopback_release_notifications().
[[maybe_unused]] static void
mock_loopback_defer_notifications(bool on) {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.defer_notifications = on;
}

// Deliver every held NOTIFICATION send to its receiver. Returns how many were delivered.
[[maybe_unused]] static size_t
mock_loopback_release_notifications() {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    size_t n = 0;
    while (!s.deferred_sends.empty() && !s.deferred_sends.front().dst->recvs.empty()) {
        mock_loopback::DeferredSend d = std::move(s.deferred_sends.front());
        s.deferred_sends.pop_front();
        mock_loopback::PostedRecv recv = d.dst->recvs.front();
        d.dst->recvs.pop_front();
        const size_t len = std::min(d.data.size(), recv.len);
        memcpy(recv.buf, d.data.data(), len);
        mock_loopback::CqEntry rx;
        rx.entry.op_context = recv.context;
        rx.entry.flags = FI_MSG | FI_RECV | FI_REMOTE_CQ_DATA;
        rx.entry.len = len;
        rx.entry.buf = recv.buf;
        rx.entry.data = d.imm;
        rx.src_addr = d.src_addr;
        if (s.cqs.count(d.dst->cq)) {
            mock_loopback::push(s, d.dst->cq, rx);
        }
        ++n;
    }
    return n;
}

[[maybe_unused]] static long
mock_loopback_post_errors() {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.post_errors;
}

// Queue writes from now on instead of executing them (see State::defer_writes); false stops
// queueing new ones. Queued writes stay queued until mock_loopback_release_writes().
[[maybe_unused]] static void
mock_loopback_defer_writes(bool on) {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.defer_writes = on;
}

[[maybe_unused]] static size_t
mock_loopback_deferred_writes() {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.deferred.size();
}

// Apply every queued write in order: copy its data, then queue its remote and local completions.
// Returns how many were released.
[[maybe_unused]] static size_t
mock_loopback_release_writes() {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    size_t n = 0;
    while (!s.deferred.empty()) {
        mock_loopback::DeferredWrite w = std::move(s.deferred.front());
        s.deferred.pop_front();
        memcpy(w.dst, w.data.data(), w.data.size());
        if (w.dst_cq && s.cqs.count(w.dst_cq)) {
            mock_loopback::push(s, w.dst_cq, w.remote);
        }
        if (s.cqs.count(w.src_cq)) {
            mock_loopback::push(s, w.src_cq, w.local);
        }
        ++n;
    }
    return n;
}

#endif // NIXL_TEST_UNIT_UTILS_LIBFABRIC_LIBFABRIC_MOCK_LOOPBACK_H
