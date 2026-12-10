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

    // With defer_error, the failed write's CQ error is held back instead of being queued at once.
    // The next write from another endpoint queues it on the failed write's CQ and gets
    // -FI_EAGAIN eagain_writes times, so that poster's EAGAIN retries (no progress thread)
    // progress the other rails while another transfer's error is waiting on one of them.
    bool defer_error = false;
    bool error_deferred = false;
    bool deferred_error_released = false;
    fid_ep *deferred_ep = nullptr;
    fid_cq *deferred_cq = nullptr;
    CqEntry deferred_entry{};
    long eagain_writes = 0;
    long eagains_returned = 0;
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

    Ep &src = s.eps[ep];
    Ep *dst = findEpByAddr(s, dest_addr);
    if (!dst || !dst->cq || !src.cq) {
        return -FI_EINVAL;
    }
    if (dst->recvs.empty()) {
        return -FI_EAGAIN; // receiver not ready, the caller retries like on RNR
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

    CqEntry tx;
    tx.entry.op_context = context;
    tx.entry.flags = FI_MSG | FI_SEND;
    tx.entry.len = len;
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

    if (s.error_deferred && ep != s.deferred_ep && s.eagains_returned < s.eagain_writes) {
        if (!s.deferred_error_released) {
            push(s, s.deferred_cq, s.deferred_entry);
            s.deferred_error_released = true;
        }
        ++s.eagains_returned;
        return -FI_EAGAIN;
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
        if (s.defer_error) {
            s.error_deferred = true;
            s.deferred_ep = ep;
            s.deferred_cq = src.cq;
            s.deferred_entry = local;
            return 0;
        }
        push(s, src.cq, local);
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
    s.defer_error = false;
    s.error_deferred = false;
    s.deferred_error_released = false;
    s.deferred_ep = nullptr;
    s.deferred_cq = nullptr;
    s.eagain_writes = 0;
    s.eagains_returned = 0;
}

// Like mock_loopback_arm(fail_write_index, 0), but hold the failed write's CQ error back until
// a write from another endpoint arrives; that write then gets -FI_EAGAIN eagain_writes times
// (see State::defer_error).
[[maybe_unused]] static void
mock_loopback_arm_foreign_error(long fail_write_index, long eagain_writes) {
    mock_loopback_arm(fail_write_index, 0);
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.defer_error = true;
    s.eagain_writes = eagain_writes;
}

// What mock_loopback_arm_foreign_error() did: whether the deferred error was queued, and how
// many -FI_EAGAIN it returned.
[[maybe_unused]] static void
mock_loopback_foreign_error_stats(bool &released, long &eagains) {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    released = s.deferred_error_released;
    eagains = s.eagains_returned;
}

// True when every CQ is drained and was read empty since its last entry: the progress thread has
// run the callbacks of everything it read, so no completion or message is still to be processed.
[[maybe_unused]] static bool
mock_loopback_settled() {
    auto &s = mock_loopback::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return mock_loopback::allCqsSettled(s);
}

#endif // NIXL_TEST_UNIT_UTILS_LIBFABRIC_LIBFABRIC_MOCK_LOOPBACK_H
