/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 Amazon.com, Inc. and affiliates.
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
 * Unit tests for bounded -FI_EAGAIN retry, non-HOL-blocking drainPostQueue(),
 * sequence-tagged MpscRing::tryPush(), partial FI_MORE batch failure, and
 * destructor cleanup on nixlLibfabricRail / nixlLibfabricRailManager.
 */

#include "libfabric/libfabric_rail.h"
#include "libfabric/libfabric_rail_manager.h"
#include "libfabric/libfabric_common.h"
#include "common/nixl_log.h"
#include "libfabric_mock_stubs.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <thread>
#include <vector>

namespace {

static constexpr size_t NUM_FAKE_RAILS = 2;
static constexpr fi_addr_t PEER_DEGRADED = 100;
static constexpr fi_addr_t PEER_HEALTHY = 200;

struct MockLibfabricState {
    std::map<fi_addr_t, int> write_ret_by_peer;
    std::map<fi_addr_t, int> read_ret_by_peer;
    std::map<fi_addr_t, int> send_ret_by_peer;
    int write_calls_before_eagain = -1;
    int total_write_calls = 0;
    int total_read_calls = 0;
    int total_send_calls = 0;
    int cq_poll_calls = 0;
    int write_calls_before_hard_err = -1;
    bool inject_cq_err_once = false;
    void *cq_err_context = nullptr;
    std::vector<std::pair<fi_addr_t, uint64_t>> posted_writes; // (dest_addr, flags)
    std::vector<uint64_t> posted_write_imm;

    void
    reset() {
        write_ret_by_peer.clear();
        read_ret_by_peer.clear();
        send_ret_by_peer.clear();
        write_calls_before_eagain = -1;
        write_calls_before_hard_err = -1;
        total_write_calls = 0;
        total_read_calls = 0;
        total_send_calls = 0;
        cq_poll_calls = 0;
        inject_cq_err_once = false;
        cq_err_context = nullptr;
        posted_writes.clear();
        posted_write_imm.clear();
    }
};

MockLibfabricState g_mock;

ssize_t
mock_rma_writemsg(struct fid_ep * /*ep*/, const struct fi_msg_rma *msg, uint64_t flags) {
    g_mock.total_write_calls++;
    if (g_mock.write_calls_before_hard_err >= 0 &&
        g_mock.total_write_calls > g_mock.write_calls_before_hard_err) {
        return -FI_EIO;
    }
    if (g_mock.write_calls_before_eagain >= 0 &&
        g_mock.total_write_calls > g_mock.write_calls_before_eagain) {
        return -FI_EAGAIN;
    }
    auto it = g_mock.write_ret_by_peer.find(msg->addr);
    if (it != g_mock.write_ret_by_peer.end() && it->second != 0) {
        return it->second;
    }
    g_mock.posted_writes.emplace_back(msg->addr, flags);
    g_mock.posted_write_imm.push_back(msg->data);
    return 0;
}

ssize_t
mock_rma_readmsg(struct fid_ep * /*ep*/, const struct fi_msg_rma *msg, uint64_t /*flags*/) {
    g_mock.total_read_calls++;
    auto it = g_mock.read_ret_by_peer.find(msg->addr);
    if (it != g_mock.read_ret_by_peer.end() && it->second != 0) {
        return it->second;
    }
    return 0;
}

ssize_t
mock_rma_read(struct fid_ep * /*ep*/,
              void * /*buf*/,
              size_t /*len*/,
              void * /*desc*/,
              fi_addr_t dest_addr,
              uint64_t /*addr*/,
              uint64_t /*key*/,
              void * /*context*/) {
    g_mock.total_read_calls++;
    auto it = g_mock.read_ret_by_peer.find(dest_addr);
    if (it != g_mock.read_ret_by_peer.end() && it->second != 0) {
        return it->second;
    }
    return 0;
}

ssize_t
mock_msg_senddata(struct fid_ep * /*ep*/,
                  const void * /*buf*/,
                  size_t /*len*/,
                  void * /*desc*/,
                  uint64_t /*data*/,
                  fi_addr_t dest_addr,
                  void * /*context*/) {
    g_mock.total_send_calls++;
    auto it = g_mock.send_ret_by_peer.find(dest_addr);
    if (it != g_mock.send_ret_by_peer.end() && it->second != 0) {
        return it->second;
    }
    return 0;
}

ssize_t
mock_cq_readfrom(struct fid_cq * /*cq*/,
                 void * /*buf*/,
                 size_t /*count*/,
                 fi_addr_t * /*src_addr*/) {
    g_mock.cq_poll_calls++;
    if (g_mock.inject_cq_err_once) {
        g_mock.inject_cq_err_once = false;
        return -FI_EAVAIL;
    }
    return -FI_EAGAIN;
}

ssize_t
mock_cq_readerr(struct fid_cq * /*cq*/, struct fi_cq_err_entry *buf, uint64_t /*flags*/) {
    std::memset(buf, 0, sizeof(*buf));
    buf->err = FI_EIO;
    buf->prov_errno = -5;
    buf->op_context = g_mock.cq_err_context;
    return 1;
}

fi_ops_rma g_mock_rma_ops = {
    .size = sizeof(fi_ops_rma),
    .read = mock_rma_read,
    .readv = nullptr,
    .readmsg = mock_rma_readmsg,
    .write = nullptr,
    .writev = nullptr,
    .writemsg = mock_rma_writemsg,
    .inject = nullptr,
    .writedata = nullptr,
    .injectdata = nullptr,
};

void
installMockOps(nixlLibfabricRail &rail) {
    // Attach mock RMA, senddata, and CQ ops to the stubbed libfabric handles.
    fi_ep_msg_ops_stub.senddata = mock_msg_senddata;
    cq_ops_stub.readfrom = mock_cq_readfrom;
    cq_ops_stub.readerr = mock_cq_readerr;
    rail.endpoint->rma = &g_mock_rma_ops;
}

} // namespace

extern "C" int
__wrap_numa_max_node() {
    return 0;
}

extern "C" int
__wrap_numa_num_configured_nodes() {
    return 1;
}

extern "C" int
__wrap_fi_getinfo(uint32_t /*version*/,
                  const char * /*node*/,
                  const char * /*service*/,
                  uint64_t /*flags*/,
                  const struct fi_info * /*hints*/,
                  struct fi_info **info) {
    *info = mock_fi_info_chain(NUM_FAKE_RAILS, 100ull * NIXL_LIBFABRIC_GIGA);
    return 0;
}

extern "C" int
__wrap_fi_fabric(struct fi_fabric_attr * /*attr*/, struct fid_fabric **fabric, void * /*context*/) {
    *fabric = mock_fabric_create();
    return 0;
}

#define TEST_ASSERT(cond, msg)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL: " << (msg) << " [" << __FILE__ << ":" << __LINE__ << "]" \
                      << std::endl;                                                      \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

static int
testMpscRingBoundedNoHole() {
    NIXL_INFO << "  testMpscRingBoundedNoHole";
    MpscRing<int> ring;
    TEST_ASSERT(ring.initialize(3), "ring initialize(3)");

    TEST_ASSERT(ring.tryPush(10, std::chrono::milliseconds(10)), "push 10");
    TEST_ASSERT(ring.tryPush(20, std::chrono::milliseconds(10)), "push 20");
    TEST_ASSERT(ring.tryPush(30, std::chrono::milliseconds(10)), "push 30");

    // Full ring must time out cleanly without corrupting head_ / creating holes.
    const auto t0 = std::chrono::steady_clock::now();
    TEST_ASSERT(!ring.tryPush(40, std::chrono::milliseconds(15)), "push on full ring must fail");
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    TEST_ASSERT(elapsed >= 10 && elapsed < 500, "timeout duration bounded");

    // Verify all 3 entries still pop in strict FIFO order and ring recovers cleanly.
    int v = 0;
    TEST_ASSERT(ring.pop(v) && v == 10, "pop 10");
    TEST_ASSERT(ring.tryPush(40, std::chrono::milliseconds(0)), "push 40 after slot freed");
    TEST_ASSERT(ring.pop(v) && v == 20, "pop 20");
    TEST_ASSERT(ring.pop(v) && v == 30, "pop 30");
    TEST_ASSERT(ring.pop(v) && v == 40, "pop 40");
    TEST_ASSERT(!ring.pop(v) && ring.empty(), "ring empty after draining all entries");
    return 0;
}

static int
testDirectPostEagainDeadlines(nixlLibfabricRail &rail) {
    NIXL_INFO << "  testDirectPostEagainDeadlines";
    g_mock.reset();
    rail.setProgressThreadEnabled(false);
    rail.setEagainTimeout(std::chrono::milliseconds(25));

    g_mock.write_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;
    g_mock.read_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;
    g_mock.send_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;

    char buf[64] = {};

    // 1. postWrite bounded timeout
    nixlLibfabricReq *wreq = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 1);
    TEST_ASSERT(wreq != nullptr, "allocate write req");
    const auto t0 = std::chrono::steady_clock::now();
    nixl_status_t st =
        rail.postWrite(buf, sizeof(buf), nullptr, 0, PEER_DEGRADED, 0x1000, 0x1, wreq, 0);
    const auto w_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    rail.releaseRequest(wreq);
    TEST_ASSERT(st == NIXL_ERR_BACKEND, "postWrite must fail with NIXL_ERR_BACKEND on timeout");
    TEST_ASSERT(w_ms >= 20 && w_ms < 1000, "postWrite timeout bounded");
    TEST_ASSERT(g_mock.cq_poll_calls > 0, "postWrite progressed CQ during retries");

    // 2. postRead bounded timeout
    nixlLibfabricReq *rreq = rail.allocateDataRequest(nixlLibfabricReq::READ, 2);
    TEST_ASSERT(rreq != nullptr, "allocate read req");
    st = rail.postRead(buf, sizeof(buf), nullptr, PEER_DEGRADED, 0x1000, 0x1, rreq);
    rail.releaseRequest(rreq);
    TEST_ASSERT(st == NIXL_ERR_BACKEND, "postRead must fail with NIXL_ERR_BACKEND on timeout");

    // 3. postSend bounded timeout
    nixlLibfabricReq *sreq = rail.allocateControlRequest(nixlLibfabricReq::SEND, 3);
    TEST_ASSERT(sreq != nullptr, "allocate send req");
    sreq->buffer_size = 16;
    st = rail.postSend(0, PEER_DEGRADED, sreq);
    rail.releaseRequest(sreq);
    TEST_ASSERT(st == NIXL_ERR_BACKEND, "postSend must fail with NIXL_ERR_BACKEND on timeout");

    return 0;
}

static int
testPostWriteBatchPartialEagain(nixlLibfabricRail &rail) {
    NIXL_INFO << "  testPostWriteBatchPartialEagain";
    g_mock.reset();
    rail.setProgressThreadEnabled(false);
    rail.setEagainTimeout(std::chrono::milliseconds(20));
    g_mock.write_calls_before_eagain = 2; // First 2 writes succeed, 3rd stays -FI_EAGAIN

    char buf[64] = {};
    nixlLibfabricPostRequest batch[4]{};
    for (size_t i = 0; i < 4; ++i) {
        nixlLibfabricReq *req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 10 + i);
        TEST_ASSERT(req != nullptr, "allocate batch req");
        batch[i] = {nixlLibfabricPostRequest::WRITE,
                    buf,
                    sizeof(buf),
                    nullptr,
                    i,
                    PEER_HEALTHY,
                    0x2000 + i * 64,
                    0x1,
                    req,
                    (i < 3) ? static_cast<uint64_t>(FI_MORE) : 0,
                    0,
                    false};
    }

    size_t posted_out = 99;
    nixl_status_t st = rail.postWriteBatch(batch, 4, posted_out);
    TEST_ASSERT(st == NIXL_ERR_BACKEND, "postWriteBatch returns NIXL_ERR_BACKEND on timeout");
    TEST_ASSERT(posted_out == 2, "posted_out reports exact 2 leading writes posted");
    TEST_ASSERT(g_mock.posted_writes.size() == 2, "mock saw exact 2 accepted leading writes");
    for (size_t i = 0; i < g_mock.posted_writes.size(); ++i) {
        TEST_ASSERT((g_mock.posted_writes[i].second & FI_MORE) == 0,
                    "direct postWriteBatch strips FI_MORE so accepted prefix cannot strand");
    }

    for (size_t i = 0; i < 4; ++i) {
        rail.releaseRequest(batch[i].req);
    }
    return 0;
}

static int
testDrainPostQueueNonHolBlockingAndExpiry(nixlLibfabricRail &rail) {
    NIXL_INFO << "  testDrainPostQueueNonHolBlockingAndExpiry";
    g_mock.reset();
    rail.setProgressThreadEnabled(true);
    TEST_ASSERT(rail.initPostQueue(16), "initPostQueue(16)");
    rail.setEagainTimeout(std::chrono::milliseconds(40));

    // Peer 100 returns -FI_EAGAIN; Peer 200 succeeds immediately.
    g_mock.write_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;
    g_mock.write_ret_by_peer[PEER_HEALTHY] = 0;

    char buf[64] = {};
    std::atomic<int> degraded_failed{0};
    std::atomic<int> healthy_failed{0};

    // Enqueue 2 writes to degraded peer (with FI_MORE on the first), then 2 writes to healthy peer.
    for (int i = 0; i < 2; ++i) {
        nixlLibfabricReq *req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 100 + i);
        TEST_ASSERT(req != nullptr, "alloc degraded req");
        req->completion_callback = [&](nixl_status_t st) {
            if (st == NIXL_ERR_BACKEND) {
                degraded_failed++;
            }
        };
        nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    static_cast<uint64_t>(i),
                                    PEER_DEGRADED,
                                    0x3000,
                                    0x1,
                                    req,
                                    i == 0 ? static_cast<uint64_t>(FI_MORE) : 0,
                                    0,
                                    false};
        TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue degraded req");
    }

    std::vector<nixlLibfabricReq *> healthy_reqs;
    for (int i = 0; i < 2; ++i) {
        nixlLibfabricReq *req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 200 + i);
        TEST_ASSERT(req != nullptr, "alloc healthy req");
        req->completion_callback = [&](nixl_status_t st) {
            if (st != NIXL_SUCCESS) {
                healthy_failed++;
            }
        };
        healthy_reqs.push_back(req);
        nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    static_cast<uint64_t>(10 + i),
                                    PEER_HEALTHY,
                                    0x4000,
                                    0x1,
                                    req,
                                    0,
                                    0,
                                    false};
        TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue healthy req");
    }

    // Single drainPostQueue() tick must NOT block on PEER_DEGRADED and MUST post both PEER_HEALTHY
    // writes.
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drainPostQueue tick 1");
    TEST_ASSERT(g_mock.posted_writes.size() == 2, "both healthy writes posted in tick 1");
    TEST_ASSERT(g_mock.posted_writes[0].first == PEER_HEALTHY &&
                    g_mock.posted_writes[1].first == PEER_HEALTHY,
                "only healthy peer posted");
    TEST_ASSERT(rail.getDeferredPostCount() == 2, "both degraded writes parked in deferred_posts_");
    TEST_ASSERT(degraded_failed == 0 && healthy_failed == 0, "no premature failure before timeout");

    // Now wait past eagain_timeout (40ms) and verify next drain expires both degraded writes.
    std::this_thread::sleep_for(std::chrono::milliseconds(55));
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drainPostQueue tick 2");
    TEST_ASSERT(degraded_failed == 2,
                "both degraded writes failed with NIXL_ERR_BACKEND on expiry");
    TEST_ASSERT(rail.getDeferredPostCount() == 0, "deferred_posts_ empty after expiry");

    // Verify FI_MORE is stripped when a deferred write eventually recovers before timeout.
    g_mock.reset();
    g_mock.write_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;
    nixlLibfabricReq *rec_req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 300);
    TEST_ASSERT(rec_req != nullptr, "alloc recovery req");
    nixlLibfabricPostRequest rec_pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    42,
                                    PEER_DEGRADED,
                                    0x5000,
                                    0x1,
                                    rec_req,
                                    FI_MORE,
                                    0,
                                    false};
    TEST_ASSERT(rail.enqueuePost(rec_pr) == NIXL_SUCCESS, "enqueue recovery req");
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "park recovery req");
    TEST_ASSERT(rail.getDeferredPostCount() == 1, "recovery req deferred");

    g_mock.write_ret_by_peer[PEER_DEGRADED] = 0; // Peer recovers!
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "retry recovered req");
    TEST_ASSERT(rail.getDeferredPostCount() == 0, "recovery req posted");
    TEST_ASSERT(g_mock.posted_writes.size() == 1, "one recovered write posted");
    TEST_ASSERT((g_mock.posted_writes[0].second & FI_MORE) == 0,
                "FI_MORE stripped on deferred retry");

    rail.releaseRequest(rec_req);
    for (auto *r : healthy_reqs) {
        rail.releaseRequest(r);
    }
    return 0;
}

static int
testCqErrorDuringInterleaveNotifiesCallback(nixlLibfabricRail &rail) {
    NIXL_INFO << "  testCqErrorDuringInterleaveNotifiesCallback";
    g_mock.reset();
    rail.setProgressThreadEnabled(true);
    rail.setEagainTimeout(std::chrono::milliseconds(50));

    // Allocate a previously-posted request whose CQ entry will report an error during interleave.
    nixlLibfabricReq *inflight_req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 400);
    TEST_ASSERT(inflight_req != nullptr, "alloc inflight req");
    std::atomic<int> cq_err_cb_count{0};
    inflight_req->completion_callback = [&](nixl_status_t st) {
        if (st == NIXL_ERR_BACKEND) {
            cq_err_cb_count++;
        }
    };
    g_mock.inject_cq_err_once = true;
    g_mock.cq_err_context = &inflight_req->ctx;
    g_mock.write_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;

    char buf[64] = {};
    nixlLibfabricReq *new_req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 401);
    TEST_ASSERT(new_req != nullptr, "alloc new req");
    nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                buf,
                                sizeof(buf),
                                nullptr,
                                1,
                                PEER_DEGRADED,
                                0x6000,
                                0x1,
                                new_req,
                                0,
                                0,
                                false};
    TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue new req");
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drain triggers pollForCompletions");
    TEST_ASSERT(cq_err_cb_count == 1, "CQ error callback invoked during drain interleave");

    // Expire deferred new_req cleanly
    rail.setEagainTimeout(std::chrono::milliseconds(0));
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "expire new_req");
    return 0;
}

static int
testConfigParamAndDestructorDrain() {
    NIXL_INFO << "  testConfigParamAndDestructorDrain";
    g_mock.reset();
    nixl_b_params_t params;
    params["eagain_timeout_ms"] = "123";
    nixlLibfabricRailManager mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, params);
    TEST_ASSERT(mgr.init(params) == NIXL_SUCCESS, "rail manager init with eagain_timeout_ms");
    TEST_ASSERT(mgr.getRail(0).getEagainTimeout() == std::chrono::milliseconds(123),
                "rail 0 inherited eagain_timeout_ms=123");
    TEST_ASSERT(mgr.getRail(1).getEagainTimeout() == std::chrono::milliseconds(123),
                "rail 1 inherited eagain_timeout_ms=123");

    // Negative values must be rejected by getCustomIntParam and fall back to default (never wrap).
    {
        nixl_b_params_t neg_params;
        neg_params["eagain_timeout_ms"] = "-1";
        nixlLibfabricRailManager neg_mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, neg_params);
        TEST_ASSERT(neg_mgr.init(neg_params) == NIXL_SUCCESS,
                    "init with negative eagain_timeout_ms");
        TEST_ASSERT(neg_mgr.getRail(0).getEagainTimeout() ==
                        std::chrono::milliseconds(NIXL_LIBFABRIC_DEFAULT_EAGAIN_TIMEOUT_MS),
                    "negative eagain_timeout_ms falls back to default");
    }
    // Huge unsigned values must be capped safely instead of wrapping signed milliseconds.
    {
        nixl_b_params_t huge_params;
        huge_params["eagain_timeout_ms"] = "18446744073709551615";
        nixlLibfabricRailManager huge_mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, huge_params);
        TEST_ASSERT(huge_mgr.init(huge_params) == NIXL_SUCCESS, "init with huge eagain_timeout_ms");
        TEST_ASSERT(huge_mgr.getRail(0).getEagainTimeout() ==
                        std::chrono::milliseconds(24LL * 60LL * 60LL * 1000LL),
                    "huge eagain_timeout_ms capped at 24h without signed wrap");
    }

    // Park one entry in deferred_posts_ and leave one entry unread in post_ring_,
    // then let mgr destroy cleanly (exercises cleanup() drain under ASan/LSan).
    nixlLibfabricRail &rail = mgr.getRail(0);
    installMockOps(rail);
    rail.setProgressThreadEnabled(true);
    TEST_ASSERT(rail.initPostQueue(2), "initPostQueue(2)");
    g_mock.write_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;

    char buf[64] = {};
    nixlLibfabricReq *r1 = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 501);
    nixlLibfabricReq *r2 = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 502);
    nixlLibfabricPostRequest pr1{nixlLibfabricPostRequest::WRITE,
                                 buf,
                                 sizeof(buf),
                                 nullptr,
                                 1,
                                 PEER_DEGRADED,
                                 0x7000,
                                 0x1,
                                 r1,
                                 0,
                                 0,
                                 false};
    nixlLibfabricPostRequest pr2{nixlLibfabricPostRequest::WRITE,
                                 buf,
                                 sizeof(buf),
                                 nullptr,
                                 2,
                                 PEER_DEGRADED,
                                 0x7000,
                                 0x1,
                                 r2,
                                 0,
                                 0,
                                 false};
    TEST_ASSERT(rail.enqueuePost(pr1) == NIXL_SUCCESS, "enqueue pr1");
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "park pr1 in deferred_posts_");
    TEST_ASSERT(rail.getDeferredPostCount() == 1, "pr1 parked");
    TEST_ASSERT(rail.enqueuePost(pr2) == NIXL_SUCCESS, "leave pr2 in post_ring_");

    // Full ring rejection test via rail.enqueuePost()
    nixlLibfabricReq *r3 = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 503);
    nixlLibfabricReq *r4 = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 504);
    nixlLibfabricPostRequest pr3{nixlLibfabricPostRequest::WRITE,
                                 buf,
                                 sizeof(buf),
                                 nullptr,
                                 3,
                                 PEER_DEGRADED,
                                 0x7000,
                                 0x1,
                                 r3,
                                 0,
                                 0,
                                 false};
    nixlLibfabricPostRequest pr4{nixlLibfabricPostRequest::WRITE,
                                 buf,
                                 sizeof(buf),
                                 nullptr,
                                 4,
                                 PEER_DEGRADED,
                                 0x7000,
                                 0x1,
                                 r4,
                                 0,
                                 0,
                                 false};
    rail.setEagainTimeout(std::chrono::milliseconds(10));
    TEST_ASSERT(rail.enqueuePost(pr3) == NIXL_SUCCESS, "fill ring slot 2");
    TEST_ASSERT(rail.enqueuePost(pr4) == NIXL_ERR_BACKEND,
                "enqueuePost returns NIXL_ERR_BACKEND on full ring");
    rail.releaseRequest(r4);

    return 0;
}

static int
testMpscRingMultiProducerContention() {
    NIXL_INFO << "  testMpscRingMultiProducerContention";
    MpscRing<int> ring;
    TEST_ASSERT(ring.initialize(7), "ring initialize(7) non-power-of-two");

    constexpr int kProducers = 4;
    constexpr int kItemsPerProducer = 250;
    std::atomic<int> pushed_total{0};
    std::atomic<int> timed_out_total{0};
    std::atomic<bool> producers_done{false};

    std::vector<int> consumed;
    consumed.reserve(kProducers * kItemsPerProducer);

    std::thread consumer([&]() {
        int val = 0;
        while (!producers_done.load(std::memory_order_acquire) || !ring.empty()) {
            if (ring.pop(val)) {
                consumed.push_back(val);
            } else {
                std::this_thread::yield();
            }
        }
        while (ring.pop(val)) {
            consumed.push_back(val);
        }
    });

    std::vector<std::thread> producers;
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p]() {
            for (int i = 0; i < kItemsPerProducer; ++i) {
                int token = p * 10000 + i;
                if (ring.tryPush(token, std::chrono::milliseconds(50))) {
                    pushed_total.fetch_add(1, std::memory_order_relaxed);
                } else {
                    timed_out_total.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto &t : producers) {
        t.join();
    }
    producers_done.store(true, std::memory_order_release);
    consumer.join();

    TEST_ASSERT(pushed_total.load() + timed_out_total.load() == kProducers * kItemsPerProducer,
                "every attempt either pushed or timed out");
    TEST_ASSERT(static_cast<int>(consumed.size()) == pushed_total.load(),
                "exact 1:1 delivery of every pushed item with zero holes/drops");
    TEST_ASSERT(ring.empty(), "ring empty after consumer drain");

    // Verify per-producer FIFO ordering and uniqueness
    std::vector<int> last_seen(kProducers, -1);
    for (int token : consumed) {
        int p = token / 10000;
        int seq = token % 10000;
        TEST_ASSERT(p >= 0 && p < kProducers, "valid producer id");
        TEST_ASSERT(seq > last_seen[p], "strict per-producer FIFO ordering");
        last_seen[p] = seq;
    }
    return 0;
}

static int
testDrainPostQueuePerPeerFifoOnRecovery(nixlLibfabricRail &rail) {
    NIXL_INFO << "  testDrainPostQueuePerPeerFifoOnRecovery";
    g_mock.reset();
    rail.setProgressThreadEnabled(true);
    rail.setEagainTimeout(std::chrono::milliseconds(200));

    // Park 3 writes to PEER_DEGRADED with distinct imm_data 101, 102, 103
    g_mock.write_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;
    char buf[64] = {};
    std::vector<nixlLibfabricReq *> reqs;
    for (uint64_t seq = 101; seq <= 103; ++seq) {
        nixlLibfabricReq *r = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 600 + seq);
        TEST_ASSERT(r != nullptr, "alloc fifo req");
        reqs.push_back(r);
        nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    seq,
                                    PEER_DEGRADED,
                                    0x8000,
                                    0x1,
                                    r,
                                    0,
                                    0,
                                    false};
        TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue fifo req");
    }

    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "tick 1 parks all 3 in FIFO");
    TEST_ASSERT(rail.getDeferredPostCount() == 3, "3 deferred");

    // Add a 4th write (seq 104) while still congested and run another tick
    nixlLibfabricReq *r4 = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 604);
    TEST_ASSERT(r4 != nullptr, "alloc fifo req 4");
    reqs.push_back(r4);
    nixlLibfabricPostRequest pr4{nixlLibfabricPostRequest::WRITE,
                                 buf,
                                 sizeof(buf),
                                 nullptr,
                                 104,
                                 PEER_DEGRADED,
                                 0x8000,
                                 0x1,
                                 r4,
                                 0,
                                 0,
                                 false};
    TEST_ASSERT(rail.enqueuePost(pr4) == NIXL_SUCCESS, "enqueue fifo req 4");
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "tick 2 keeps all 4 in strict FIFO");
    TEST_ASSERT(rail.getDeferredPostCount() == 4, "4 deferred");

    // Peer recovers -> all 4 must post in exact order 101, 102, 103, 104
    g_mock.write_ret_by_peer[PEER_DEGRADED] = 0;
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "tick 3 drains all 4 in order");
    TEST_ASSERT(rail.getDeferredPostCount() == 0, "0 deferred after recovery");
    TEST_ASSERT(g_mock.posted_write_imm.size() == 4, "4 writes posted");
    TEST_ASSERT(g_mock.posted_write_imm[0] == 101 && g_mock.posted_write_imm[1] == 102 &&
                    g_mock.posted_write_imm[2] == 103 && g_mock.posted_write_imm[3] == 104,
                "strict per-peer FIFO order preserved across ticks");

    for (auto *r : reqs) {
        rail.releaseRequest(r);
    }
    return 0;
}

static int
testMpscRingCapacityOne() {
    NIXL_INFO << "  testMpscRingCapacityOne";
    MpscRing<int> ring;
    TEST_ASSERT(ring.initialize(1), "ring initialize(1)");
    TEST_ASSERT(ring.empty(), "cap-1 ring initially empty");

    TEST_ASSERT(ring.tryPush(42, std::chrono::milliseconds(0)), "first push into cap-1 succeeds");
    TEST_ASSERT(!ring.empty(), "cap-1 ring non-empty after first push");

    // Second push while full must fail without overwriting unread slot 0.
    TEST_ASSERT(!ring.tryPush(99, std::chrono::milliseconds(5)),
                "second push into full cap-1 ring times out without overwrite");

    int val = 0;
    TEST_ASSERT(ring.pop(val) && val == 42, "pop returns original item 42 (not overwritten)");
    TEST_ASSERT(!ring.pop(val), "pop on empty cap-1 ring returns false");
    TEST_ASSERT(ring.empty(), "cap-1 ring empty after pop");

    // Next cycle works cleanly
    TEST_ASSERT(ring.tryPush(77, std::chrono::milliseconds(0)), "push after pop succeeds");
    TEST_ASSERT(ring.pop(val) && val == 77, "pop returns 77");
    TEST_ASSERT(ring.empty(), "cap-1 ring empty at end");
    return 0;
}

static int
testDrainPostQueueReservesPhase2BudgetUnderFullCongestedPeers() {
    NIXL_INFO << "  testDrainPostQueueReservesPhase2BudgetUnderFullCongestedPeers";
    g_mock.reset();
    nixl_b_params_t params;
    nixlLibfabricRailManager mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, params);
    TEST_ASSERT(mgr.init(params) == NIXL_SUCCESS, "rail manager init");
    nixlLibfabricRail &rail = mgr.getRail(0);
    installMockOps(rail);
    rail.setProgressThreadEnabled(true);
    constexpr size_t kPostMaxBatch = 256; // matches POST_MAX_BATCH_SIZE
    TEST_ASSERT(rail.initPostQueue(kPostMaxBatch * 2), "initPostQueue");
    rail.setEagainTimeout(std::chrono::milliseconds(5000));

    char buf[64] = {};
    std::vector<nixlLibfabricReq *> reqs;
    reqs.reserve(kPostMaxBatch + 1);

    // Park kPostMaxBatch distinct congested peers in deferred_posts_.
    for (size_t i = 0; i < kPostMaxBatch; ++i) {
        const fi_addr_t peer = static_cast<fi_addr_t>(10000 + i);
        g_mock.write_ret_by_peer[peer] = -FI_EAGAIN;
        nixlLibfabricReq *r =
            rail.allocateDataRequest(nixlLibfabricReq::WRITE, static_cast<uint16_t>(700 + i));
        TEST_ASSERT(r != nullptr, "alloc congested req");
        reqs.push_back(r);
        nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    i,
                                    peer,
                                    0x9000,
                                    0x1,
                                    r,
                                    0,
                                    0,
                                    false};
        TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue congested peer");
    }
    // Drain tick 0 populates deferred_posts_ with all kPostMaxBatch distinct peers.
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "populate deferred_posts_");
    TEST_ASSERT(rail.getDeferredPostCount() == kPostMaxBatch,
                "all kPostMaxBatch congested peers deferred");

    // Enqueue 1 fresh request for a healthy peer; it must be posted in the VERY FIRST tick.
    g_mock.posted_writes.clear();
    nixlLibfabricReq *healthy_req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 999);
    TEST_ASSERT(healthy_req != nullptr, "alloc healthy req");
    reqs.push_back(healthy_req);
    nixlLibfabricPostRequest pr_h{nixlLibfabricPostRequest::WRITE,
                                  buf,
                                  sizeof(buf),
                                  nullptr,
                                  9999,
                                  PEER_HEALTHY,
                                  0xA000,
                                  0x1,
                                  healthy_req,
                                  0,
                                  0,
                                  false};
    TEST_ASSERT(rail.enqueuePost(pr_h) == NIXL_SUCCESS, "enqueue healthy req");

    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "tick with full congested set");
    bool healthy_posted = false;
    for (const auto &entry : g_mock.posted_writes) {
        if (entry.first == PEER_HEALTHY) {
            healthy_posted = true;
        }
    }
    TEST_ASSERT(healthy_posted, "healthy fresh request attempted and posted in first tick");

    // Expire deferred requests before destroying manager so callbacks/reqs clean up cleanly.
    rail.setEagainTimeout(std::chrono::milliseconds(0));
    while (rail.getDeferredPostCount() > 0) {
        TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "expire deferred");
    }
    rail.releaseRequest(healthy_req);
    return 0;
}

static int
testDrainPostQueueAlwaysStripsFiMore() {
    NIXL_INFO << "  testDrainPostQueueAlwaysStripsFiMore";
    g_mock.reset();
    nixl_b_params_t params;
    nixlLibfabricRailManager mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, params);
    TEST_ASSERT(mgr.init(params) == NIXL_SUCCESS, "rail manager init");
    nixlLibfabricRail &rail = mgr.getRail(0);
    installMockOps(rail);
    rail.setProgressThreadEnabled(true);
    TEST_ASSERT(rail.initPostQueue(16), "initPostQueue(16)");
    rail.setEagainTimeout(std::chrono::milliseconds(200));

    // Part A: Truncated FI_MORE batch (3 writes all carrying FI_MORE) strips FI_MORE on every
    // write.
    char buf[64] = {};
    std::vector<nixlLibfabricReq *> reqs;
    for (uint64_t i = 0; i < 3; ++i) {
        nixlLibfabricReq *r =
            rail.allocateDataRequest(nixlLibfabricReq::WRITE, static_cast<uint16_t>(800 + i));
        TEST_ASSERT(r != nullptr, "alloc fi_more req");
        reqs.push_back(r);
        nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    200 + i,
                                    PEER_HEALTHY,
                                    0xB000,
                                    0x1,
                                    r,
                                    FI_MORE,
                                    0,
                                    false};
        TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue fi_more req");
    }
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drain truncated FI_MORE batch");
    TEST_ASSERT(g_mock.posted_writes.size() == 3, "all 3 writes posted");
    for (size_t i = 0; i < 3; ++i) {
        TEST_ASSERT((g_mock.posted_writes[i].second & FI_MORE) == 0,
                    "drainPostQueue clears FI_MORE so writes cannot strand in provider");
    }
    for (auto *r : reqs) {
        rail.releaseRequest(r);
    }

    // Part B: Hard failure on write 1 after write 0 carried FI_MORE cannot strand write 0.
    g_mock.reset();
    g_mock.write_calls_before_hard_err = 1;
    int hard_err_cb = 0;
    nixlLibfabricReq *w0 = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 810);
    nixlLibfabricReq *w1 = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 811);
    TEST_ASSERT(w0 != nullptr && w1 != nullptr, "alloc w0/w1");
    w1->completion_callback = [&hard_err_cb](nixl_status_t st) {
        if (st == NIXL_ERR_BACKEND) {
            hard_err_cb++;
        }
    };
    nixlLibfabricPostRequest pw0{nixlLibfabricPostRequest::WRITE,
                                 buf,
                                 sizeof(buf),
                                 nullptr,
                                 210,
                                 PEER_HEALTHY,
                                 0xB000,
                                 0x1,
                                 w0,
                                 FI_MORE,
                                 0,
                                 false};
    nixlLibfabricPostRequest pw1 = pw0;
    pw1.req = w1;
    pw1.immediate_data = 211;
    pw1.fi_flags = 0;

    TEST_ASSERT(rail.enqueuePost(pw0) == NIXL_SUCCESS, "enqueue pw0");
    TEST_ASSERT(rail.enqueuePost(pw1) == NIXL_SUCCESS, "enqueue pw1");
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drain with failing second write");
    TEST_ASSERT(g_mock.posted_writes.size() == 1, "write 0 posted, write 1 failed");
    TEST_ASSERT((g_mock.posted_writes[0].second & FI_MORE) == 0,
                "write 0 posted without FI_MORE so failure of write 1 leaves nothing unflushed");
    TEST_ASSERT(hard_err_cb == 1, "write 1 hard failure notified callback");

    rail.releaseRequest(w0);
    return 0;
}

static int
testDrainPostQueuePreservesPerPeerFifoAcrossPhase1Cutoff() {
    NIXL_INFO << "  testDrainPostQueuePreservesPerPeerFifoAcrossPhase1Cutoff";
    g_mock.reset();
    nixl_b_params_t params;
    nixlLibfabricRailManager mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, params);
    TEST_ASSERT(mgr.init(params) == NIXL_SUCCESS, "rail manager init");
    nixlLibfabricRail &rail = mgr.getRail(0);
    installMockOps(rail);
    rail.setProgressThreadEnabled(true);
    TEST_ASSERT(rail.initPostQueue(512), "initPostQueue(512)");
    rail.setEagainTimeout(std::chrono::milliseconds(5000));

    // Fill deferred_posts_ with POST_MAX_BATCH_SIZE distinct congested peers [3000..3255].
    // Peer 3200 sits beyond phase1_budget (POST_MAX_BATCH_SIZE / 2 = 128).
    constexpr size_t kNumPeers = 256; // Matches nixlLibfabricRail::POST_MAX_BATCH_SIZE.
    constexpr fi_addr_t kBasePeer = 3000;
    constexpr fi_addr_t kCutoffPeer = kBasePeer + 200;
    char buf[64] = {};
    for (size_t i = 0; i < kNumPeers; ++i) {
        g_mock.write_ret_by_peer[kBasePeer + i] = -FI_EAGAIN;
        nixlLibfabricReq *r =
            rail.allocateDataRequest(nixlLibfabricReq::WRITE, static_cast<uint16_t>(900 + i));
        TEST_ASSERT(r != nullptr, "alloc cutoff peer req");
        nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    static_cast<uint64_t>(1000 + i),
                                    kBasePeer + i,
                                    0xC000,
                                    0x1,
                                    r,
                                    0,
                                    0,
                                    false};
        TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue cutoff peer");
    }
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "defer all 256 peers");
    TEST_ASSERT(rail.getDeferredPostCount() == kNumPeers, "all 256 peers deferred");

    // Now make kCutoffPeer healthy on the provider and enqueue a NEWER write (imm=99999) for it.
    // Phase 1 stops at phase1_budget (128), so kCutoffPeer's older write (imm=1200) is NOT visited
    // in Phase 1. Phase 2 must still see kCutoffPeer in deferred_posts_ and defer the newer write
    // behind the older one instead of overtaking it!
    g_mock.write_ret_by_peer[kCutoffPeer] = 0;
    nixlLibfabricReq *newer_req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 999);
    TEST_ASSERT(newer_req != nullptr, "alloc newer req for cutoff peer");
    nixlLibfabricPostRequest newer_pr{nixlLibfabricPostRequest::WRITE,
                                      buf,
                                      sizeof(buf),
                                      nullptr,
                                      99999,
                                      kCutoffPeer,
                                      0xC000,
                                      0x1,
                                      newer_req,
                                      0,
                                      0,
                                      false};
    TEST_ASSERT(rail.enqueuePost(newer_pr) == NIXL_SUCCESS, "enqueue newer req for cutoff peer");
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "tick with cutoff peer fresh req");

    for (const auto &pw : g_mock.posted_writes) {
        TEST_ASSERT(pw.first != kCutoffPeer,
                    "Phase 2 must not overtake older deferred write beyond Phase-1 cutoff");
    }

    // Recover all peers and drain until both writes for kCutoffPeer have been posted; verify FIFO.
    g_mock.write_ret_by_peer.clear();
    while (rail.getDeferredPostCount() > 0) {
        TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drain recovered peers");
    }
    std::vector<uint64_t> cutoff_imms;
    for (size_t i = 0; i < g_mock.posted_writes.size(); ++i) {
        if (g_mock.posted_writes[i].first == kCutoffPeer) {
            cutoff_imms.push_back(g_mock.posted_write_imm[i]);
        }
    }
    TEST_ASSERT(cutoff_imms.size() == 2, "both writes for cutoff peer posted");
    TEST_ASSERT(cutoff_imms[0] == 1200 && cutoff_imms[1] == 99999,
                "strict per-peer FIFO preserved across Phase-1 cutoff");
    return 0;
}

static int
testDrainPostQueueFairRotationPreventsRecoveredPeerStarvation() {
    NIXL_INFO << "  testDrainPostQueueFairRotationPreventsRecoveredPeerStarvation";
    g_mock.reset();
    nixl_b_params_t params;
    nixlLibfabricRailManager mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, params);
    TEST_ASSERT(mgr.init(params) == NIXL_SUCCESS, "rail manager init");
    nixlLibfabricRail &rail = mgr.getRail(0);
    installMockOps(rail);
    rail.setProgressThreadEnabled(true);
    TEST_ASSERT(rail.initPostQueue(512), "initPostQueue(512)");
    rail.setEagainTimeout(std::chrono::milliseconds(5000));

    // Defer 129 distinct peers [4000..4128]: peers 4000..4127 stay perpetually congested,
    // while peer 4128 recovers. Fresh healthy work keeps post_ring_ nonempty every tick so
    // phase1_budget stays at 128. Fair peer rotation must retry peer 4128 on tick 2!
    constexpr size_t kCongestedPrefix = 128;
    constexpr fi_addr_t kBasePeer = 4000;
    constexpr fi_addr_t kRecoveredPeer = kBasePeer + kCongestedPrefix;
    char buf[64] = {};
    for (size_t i = 0; i <= kCongestedPrefix; ++i) {
        g_mock.write_ret_by_peer[kBasePeer + i] = -FI_EAGAIN;
        nixlLibfabricReq *r =
            rail.allocateDataRequest(nixlLibfabricReq::WRITE, static_cast<uint16_t>(1100 + i));
        TEST_ASSERT(r != nullptr, "alloc rotation peer req");
        nixlLibfabricPostRequest pr{nixlLibfabricPostRequest::WRITE,
                                    buf,
                                    sizeof(buf),
                                    nullptr,
                                    static_cast<uint64_t>(4000 + i),
                                    kBasePeer + i,
                                    0xD000,
                                    0x1,
                                    r,
                                    0,
                                    0,
                                    false};
        TEST_ASSERT(rail.enqueuePost(pr) == NIXL_SUCCESS, "enqueue rotation peer");
    }
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "initial defer of 129 peers");
    TEST_ASSERT(rail.getDeferredPostCount() == kCongestedPrefix + 1, "all 129 peers deferred");

    // Peer 4128 recovers while peers 4000..4127 stay congested.
    g_mock.write_ret_by_peer[kRecoveredPeer] = 0;
    std::vector<nixlLibfabricReq *> fresh_reqs;
    auto hasRecoveredPosted = []() {
        for (const auto &pw : g_mock.posted_writes) {
            if (pw.first == kRecoveredPeer) {
                return true;
            }
        }
        return false;
    };
    auto runTickWithFreshTraffic = [&](int tick) -> int {
        nixlLibfabricReq *fh =
            rail.allocateDataRequest(nixlLibfabricReq::WRITE, static_cast<uint16_t>(1400 + tick));
        TEST_ASSERT(fh != nullptr, "alloc fresh healthy req");
        fresh_reqs.push_back(fh);
        nixlLibfabricPostRequest pr_h{nixlLibfabricPostRequest::WRITE,
                                      buf,
                                      sizeof(buf),
                                      nullptr,
                                      static_cast<uint64_t>(8000 + tick),
                                      PEER_HEALTHY,
                                      0xD000,
                                      0x1,
                                      fh,
                                      0,
                                      0,
                                      false};
        TEST_ASSERT(rail.enqueuePost(pr_h) == NIXL_SUCCESS, "enqueue fresh healthy req");
        TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drain tick under sustained prefix");
        return 0;
    };

    // Tick 1 consumes phase1_budget (128) on congested prefix 4000..4127 and rotates them behind
    // 4128.
    if (runTickWithFreshTraffic(1) != 0) {
        return 1;
    }
    TEST_ASSERT(!hasRecoveredPosted(), "tick 1 exhausted phase1_budget on congested prefix");

    // Tick 2 visits rotated front peer 4128 immediately and posts it before any starvation.
    if (runTickWithFreshTraffic(2) != 0) {
        return 1;
    }
    TEST_ASSERT(hasRecoveredPosted(),
                "tick 2 immediately progressed recovered peer beyond phase1_budget");

    // Cleanly expire remaining congested peers.
    rail.setEagainTimeout(std::chrono::milliseconds(0));
    while (rail.getDeferredPostCount() > 0) {
        TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "expire congested prefix");
    }
    for (auto *r : fresh_reqs) {
        rail.releaseRequest(r);
    }
    return 0;
}

template<typename Fn>
static int
runWithFreshRail(Fn &&fn, bool init_queue) {
    g_mock.reset();
    nixl_b_params_t params;
    nixlLibfabricRailManager mgr(NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD, params);
    if (mgr.init(params) != NIXL_SUCCESS) {
        std::cerr << "FAIL: rail manager init failed" << std::endl;
        return 1;
    }
    nixlLibfabricRail &rail = mgr.getRail(0);
    installMockOps(rail);
    if (init_queue) {
        rail.setProgressThreadEnabled(true);
        if (!rail.initPostQueue(64)) {
            std::cerr << "FAIL: initPostQueue failed" << std::endl;
            return 1;
        }
    }
    return fn(rail);
}

static int
testDrainPostQueueExpiredRunRespectsBudget(nixlLibfabricRail &rail) {
    NIXL_INFO << "  testDrainPostQueueExpiredRunRespectsBudget";
    constexpr size_t kMaxBatchSize = 256;
    constexpr size_t kPhase1Cap = kMaxBatchSize / 2;
    constexpr size_t kExpiredCount = kMaxBatchSize + 16;
    constexpr size_t kRingCap = kExpiredCount * 2;

    rail.setProgressThreadEnabled(true);
    TEST_ASSERT(rail.initPostQueue(kRingCap), "initPostQueue for expired run budget test");
    rail.setEagainTimeout(std::chrono::milliseconds(5000));

    // Step 1: Enqueue kExpiredCount entries for PEER_DEGRADED and park all of them in deferred_by_peer_.
    g_mock.write_ret_by_peer[PEER_DEGRADED] = -FI_EAGAIN;
    g_mock.write_ret_by_peer[PEER_HEALTHY] = 0;

    char buf[64] = {};
    std::atomic<size_t> expired_callbacks{0};
    for (size_t i = 0; i < kExpiredCount; ++i) {
        nixlLibfabricReq *req =
            rail.allocateDataRequest(nixlLibfabricReq::WRITE, static_cast<uint16_t>(1000 + i));
        TEST_ASSERT(req != nullptr, "alloc expired-run req");
        req->completion_callback = [&expired_callbacks](nixl_status_t status) {
            if (status == NIXL_ERR_BACKEND) {
                expired_callbacks.fetch_add(1, std::memory_order_relaxed);
            }
        };
        TEST_ASSERT(rail.enqueuePost({nixlLibfabricPostRequest::WRITE,
                                      buf,
                                      sizeof(buf),
                                      nullptr,
                                      static_cast<uint64_t>(i),
                                      PEER_DEGRADED,
                                      0x40000 + i * 64,
                                      0x1,
                                      req,
                                      0,
                                      0,
                                      false}) == NIXL_SUCCESS,
                    "enqueue degraded entry");
    }

    for (int tick = 0; tick < 8 && rail.getDeferredPostCount() < kExpiredCount; ++tick) {
        TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "park degraded run");
    }
    TEST_ASSERT(rail.getDeferredPostCount() == kExpiredCount,
                "all degraded entries parked in deferred queue");
    TEST_ASSERT(expired_callbacks.load() == 0, "none expired while parking");

    // Step 2: Enqueue 1 fresh healthy entry and deterministically expire the parked run via timeout=0.
    nixlLibfabricReq *healthy_req = rail.allocateDataRequest(nixlLibfabricReq::WRITE, 9999);
    TEST_ASSERT(healthy_req != nullptr, "alloc healthy req");
    TEST_ASSERT(rail.enqueuePost({nixlLibfabricPostRequest::WRITE,
                                  buf,
                                  sizeof(buf),
                                  nullptr,
                                  9999,
                                  PEER_HEALTHY,
                                  0x90000,
                                  0x1,
                                  healthy_req,
                                  0,
                                  0,
                                  false}) == NIXL_SUCCESS,
                "enqueue fresh healthy entry behind expired run");
    rail.setEagainTimeout(std::chrono::milliseconds(0));

    // Step 3: Single tick must cap expired processing at phase1_budget (kPhase1Cap) and still post
    // the fresh healthy entry in Phase 2 on that very same tick.
    TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "single tick over expired run + healthy");
    TEST_ASSERT(expired_callbacks.load() == kPhase1Cap,
                "single tick charges expired entries against phase1_budget");
    TEST_ASSERT(rail.getDeferredPostCount() == kExpiredCount - kPhase1Cap,
                "remaining expired entries stay deferred for later ticks");
    TEST_ASSERT(g_mock.posted_writes.size() == 1 && g_mock.posted_writes[0].first == PEER_HEALTHY,
                "fresh healthy entry posted in Phase 2 on the same tick");

    // Step 4: Drain remaining expired entries cleanly across subsequent ticks.
    for (int tick = 0; tick < 8 && rail.getDeferredPostCount() > 0; ++tick) {
        TEST_ASSERT(rail.drainPostQueue() == NIXL_SUCCESS, "drain remaining expired entries");
    }
    TEST_ASSERT(rail.getDeferredPostCount() == 0, "all expired entries drained");
    TEST_ASSERT(expired_callbacks.load() == kExpiredCount, "all expired callbacks invoked");

    rail.releaseRequest(healthy_req);
    return 0;
}

int
main() {
    NIXL_INFO << "Running rail_eagain_timeout_test";

    if (testMpscRingBoundedNoHole() != 0) {
        return 1;
    }
    if (testMpscRingCapacityOne() != 0) {
        return 1;
    }
    if (testMpscRingMultiProducerContention() != 0) {
        return 1;
    }
    if (runWithFreshRail(testDirectPostEagainDeadlines, false) != 0) {
        return 1;
    }
    if (runWithFreshRail(testPostWriteBatchPartialEagain, false) != 0) {
        return 1;
    }
    if (runWithFreshRail(testDrainPostQueueNonHolBlockingAndExpiry, false) != 0) {
        return 1;
    }
    if (runWithFreshRail(testDrainPostQueuePerPeerFifoOnRecovery, true) != 0) {
        return 1;
    }
    if (runWithFreshRail(testCqErrorDuringInterleaveNotifiesCallback, true) != 0) {
        return 1;
    }
    if (testDrainPostQueueReservesPhase2BudgetUnderFullCongestedPeers() != 0) {
        return 1;
    }
    if (testDrainPostQueueAlwaysStripsFiMore() != 0) {
        return 1;
    }
    if (testDrainPostQueuePreservesPerPeerFifoAcrossPhase1Cutoff() != 0) {
        return 1;
    }
    if (testDrainPostQueueFairRotationPreventsRecoveredPeerStarvation() != 0) {
        return 1;
    }
    if (runWithFreshRail(testDrainPostQueueExpiredRunRespectsBudget, false) != 0) {
        return 1;
    }
    if (testConfigParamAndDestructorDrain() != 0) {
        return 1;
    }

    NIXL_INFO << "All rail_eagain_timeout_test cases PASSED";
    return 0;
}
