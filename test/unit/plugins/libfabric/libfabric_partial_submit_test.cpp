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

// Deterministic backend-handle lifetime and notification-suppression regression tests for partial
// submission failures, parallel worker submission failures, completion-before-failure races,
// premature releaseReqH() guards, and exact partial ring enqueue timeouts on nixlLibfabricEngine.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static size_t g_fake_rails = 4;
static const string kAgent("PartialSubmitAgent");
static const seconds kDeadline(10);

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
    *info = mock_fi_info_chain(g_fake_rails, 100ull * NIXL_LIBFABRIC_GIGA);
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

namespace {

using WritemsgFn = ssize_t (*)(struct fid_ep *, const struct fi_msg_rma *, uint64_t);
using CqReadfromFn = ssize_t (*)(struct fid_cq *, void *, size_t, fi_addr_t *);
using SenddataFn =
    ssize_t (*)(struct fid_ep *, const void *, size_t, void *, uint64_t, fi_addr_t, void *);

struct FaultHooks {
    mutex mu;
    condition_variable cv;
    WritemsgFn orig_writemsg = nullptr;
    CqReadfromFn orig_cq_readfrom = nullptr;
    SenddataFn orig_senddata = nullptr;

    long fail_from_write = -1; // >= 0: fail writes with index >= fail_from_write
    int fail_ret = -FI_EIO;
    long write_calls = 0;
    set<void *> distinct_write_contexts;
    set<thread::id> write_worker_threads;

    atomic<bool> hold_cq_completions{false};
    atomic<long> cq_write_completions_drained{0};
    atomic<long> xfer_error_msgs_sent{0};
    atomic<long> notif_msgs_sent{0};

    // Deterministic parallel worker entry barrier:
    size_t parallel_barrier_target = 0;
    bool parallel_barrier_timed_out = false;

    // Deterministic synchronous completion-before-failure hook:
    // Write 0 succeeds -> write 1 returns -FI_EAGAIN once so postWriteBatch() unlocks ep_mutex_ and
    // calls progressCompletionQueue() (executing write 0's complete_request() callback) -> retry of
    // write 1 directly verifies backend_handle->get_completed_requests_count() >= 1 before failing.
    nixlLibfabricBackendH *race_backend_handle = nullptr;
    bool race_injected_eagain_once = false;
    bool race_observed_completion_before_fail = false;

    // Deterministic progress-thread pause inside CQ read (before drainPostQueue):
    bool pause_pt_in_cq = false;
    bool pt_is_paused_in_cq = false;
    bool pt_pause_timed_out = false;

    void
    arm(long fail_from, int ret_err, bool hold_cq) {
        lock_guard<mutex> lk(mu);
        fail_from_write = fail_from;
        fail_ret = ret_err;
        write_calls = 0;
        distinct_write_contexts.clear();
        write_worker_threads.clear();
        hold_cq_completions.store(hold_cq, memory_order_release);
        cq_write_completions_drained.store(0, memory_order_release);
        xfer_error_msgs_sent.store(0, memory_order_release);
        notif_msgs_sent.store(0, memory_order_release);
        parallel_barrier_target = 0;
        parallel_barrier_timed_out = false;
        race_backend_handle = nullptr;
        race_injected_eagain_once = false;
        race_observed_completion_before_fail = false;
        pause_pt_in_cq = false;
        pt_is_paused_in_cq = false;
        pt_pause_timed_out = false;
    }

    void
    reset() {
        {
            lock_guard<mutex> lk(mu);
            pause_pt_in_cq = false;
            race_backend_handle = nullptr;
            parallel_barrier_target = 0;
        }
        cv.notify_all();
        arm(-1, -FI_EIO, false);
    }
};

FaultHooks g_hooks;

ssize_t
hookWritemsg(struct fid_ep *ep, const struct fi_msg_rma *msg, uint64_t flags) {
    {
        unique_lock<mutex> lk(g_hooks.mu);
        g_hooks.distinct_write_contexts.insert(msg->context);
        g_hooks.write_worker_threads.insert(this_thread::get_id());
        if (g_hooks.parallel_barrier_target > 0) {
            g_hooks.cv.notify_all();
            if (!g_hooks.cv.wait_for(lk, seconds(5), [] {
                    return g_hooks.parallel_barrier_target == 0 ||
                        g_hooks.write_worker_threads.size() >= g_hooks.parallel_barrier_target;
                })) {
                g_hooks.parallel_barrier_timed_out = true;
            }
        }
        if (g_hooks.fail_from_write >= 0 && g_hooks.write_calls >= g_hooks.fail_from_write) {
            if (g_hooks.race_backend_handle != nullptr) {
                if (!g_hooks.race_injected_eagain_once) {
                    g_hooks.race_injected_eagain_once = true;
                    return -FI_EAGAIN;
                }
                g_hooks.race_observed_completion_before_fail =
                    (g_hooks.race_backend_handle->get_completed_requests_count() >= 1);
            }
            return g_hooks.fail_ret;
        }
        g_hooks.write_calls++;
    }
    return g_hooks.orig_writemsg(ep, msg, flags);
}

ssize_t
hookCqReadfrom(struct fid_cq *cq, void *buf, size_t count, fi_addr_t *src_addr) {
    {
        unique_lock<mutex> lk(g_hooks.mu);
        if (g_hooks.pause_pt_in_cq) {
            g_hooks.pt_is_paused_in_cq = true;
            g_hooks.cv.notify_all();
            if (!g_hooks.cv.wait_for(lk, seconds(5), [] { return !g_hooks.pause_pt_in_cq; })) {
                g_hooks.pt_pause_timed_out = true;
            }
            g_hooks.pt_is_paused_in_cq = false;
        }
    }
    if (g_hooks.hold_cq_completions.load(memory_order_acquire)) {
        return -FI_EAGAIN;
    }
    const ssize_t n = g_hooks.orig_cq_readfrom(cq, buf, count, src_addr);
    if (n > 0) {
        auto *entries = static_cast<fi_cq_data_entry *>(buf);
        for (ssize_t i = 0; i < n; ++i) {
            if ((entries[i].flags & (FI_RMA | FI_WRITE)) == (FI_RMA | FI_WRITE)) {
                g_hooks.cq_write_completions_drained.fetch_add(1, memory_order_release);
            }
        }
    }
    return n;
}

ssize_t
hookSenddata(struct fid_ep *ep,
             const void *buf,
             size_t len,
             void *desc,
             uint64_t data,
             fi_addr_t dest_addr,
             void *context) {
    const ssize_t ret = g_hooks.orig_senddata(ep, buf, len, desc, data, dest_addr, context);
    if (ret == 0) {
        const uint64_t msg_type = NIXL_GET_MSG_TYPE_FROM_IMM(data);
        if (msg_type == NIXL_LIBFABRIC_MSG_XFER_ERROR) {
            g_hooks.xfer_error_msgs_sent.fetch_add(1, memory_order_release);
        } else if (msg_type == NIXL_LIBFABRIC_MSG_NOTIFICTION) {
            g_hooks.notif_msgs_sent.fetch_add(1, memory_order_release);
        }
    }
    return ret;
}

class Fixture {
public:
    Fixture(size_t total,
            bool enable_prog_th,
            uint64_t pthr_delay_us,
            nixl_b_params_t custom_params,
            size_t fake_rails = 4)
        : total_(total),
          params_(std::move(custom_params)) {
        g_fake_rails = fake_rails;
        nixlBackendInitParams init;
        init.localAgent = kAgent;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = enable_prog_th;
        init.pthrDelay = pthr_delay_us;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", kAgent);

        buf_.assign(2 * total_, 0);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf_.data());
        reg.len = buf_.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine_->registerMem(reg, DRAM_SEG, local_md_), "registerMem failed", kAgent);
        nixl_exit_on_failure(
            engine_->loadLocalMD(local_md_, remote_md_), "loadLocalMD failed", kAgent);
    }

    ~Fixture() {
        g_hooks.reset();
        engine_->unloadMD(remote_md_);
        engine_->deregisterMem(local_md_);
        engine_.reset();
        g_fake_rails = 4;
    }

    void
    buildDescs(size_t count,
               size_t desc_size,
               nixl_meta_dlist_t &src_descs,
               nixl_meta_dlist_t &dst_descs) {
        uint8_t *src = buf_.data();
        uint8_t *dst = buf_.data() + total_;
        memset(src, 0x3c, count * desc_size);
        memset(dst, 0, count * desc_size);
        for (size_t k = 0; k < count; ++k) {
            nixlMetaDesc d;
            d.addr = reinterpret_cast<uintptr_t>(src + k * desc_size);
            d.len = desc_size;
            d.devId = 0;
            d.metadataP = local_md_;
            src_descs.addDesc(d);
            d.addr = reinterpret_cast<uintptr_t>(dst + k * desc_size);
            d.metadataP = remote_md_;
            dst_descs.addDesc(d);
        }
    }

    nixlLibfabricEngine &
    engine() {
        return *engine_;
    }

private:
    size_t total_;
    nixl_b_params_t params_;
    unique_ptr<nixlLibfabricEngine> engine_;
    vector<uint8_t> buf_;
    nixlBackendMD *local_md_ = nullptr;
    nixlBackendMD *remote_md_ = nullptr;
};

static int
failCase(const char *name, const string &why) {
    cerr << "FAIL " << name << ": " << why << endl;
    return 1;
}

static int
testFailBeforeAcceptingAnything() {
    const char *name = "fail_before_accepting_anything";
    cout << "--- " << name << endl;
    nixl_b_params_t params;
    params["eagain_timeout_ms"] = "0";
    Fixture fx(4 * 4096, /*enable_prog_th=*/false, 0, params);

    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    fx.buildDescs(4, 4096, src, dst);
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = "notif-zero-accepted";

    nixlBackendReqH *handle = nullptr;
    if (fx.engine().prepXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt) != NIXL_SUCCESS) {
        return failCase(name, "prepXfer failed");
    }

    mock_loopback_arm(-1, 0);
    g_hooks.arm(/*fail_from=*/0, -FI_EIO, /*hold_cq=*/false);

    const nixl_status_t st = fx.engine().postXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt);
    if (st != NIXL_ERR_BACKEND) {
        return failCase(name, "expected immediate NIXL_ERR_BACKEND, got " + to_string(st));
    }
    if (g_hooks.xfer_error_msgs_sent.load() != 0 || g_hooks.notif_msgs_sent.load() != 0) {
        return failCase(name, "expected 0 notif/XFER_ERROR messages when 0 writes accepted");
    }
    if (fx.engine().releaseReqH(handle) != NIXL_SUCCESS) {
        return failCase(name, "releaseReqH should succeed immediately when 0 writes were accepted");
    }
    cout << "PASS " << name << endl;
    return 0;
}

static int
testSerialPartialSubmitHoldsHandleUntilCompletion() {
    const char *name = "serial_partial_submit_holds_handle_until_completion";
    cout << "--- " << name << endl;
    nixl_b_params_t params;
    params["eagain_timeout_ms"] = "0";
    Fixture fx(4 * 4096, /*enable_prog_th=*/false, 0, params);

    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    fx.buildDescs(4, 4096, src, dst);
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = "notif-serial-partial";

    nixlBackendReqH *handle = nullptr;
    if (fx.engine().prepXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt) != NIXL_SUCCESS) {
        return failCase(name, "prepXfer failed");
    }

    mock_loopback_arm(-1, 0);
    // Accept write 0 (with CQ held so it stays in-flight), fail write 1 hard.
    g_hooks.arm(/*fail_from=*/1, -FI_EIO, /*hold_cq=*/true);

    const nixl_status_t post_st = fx.engine().postXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt);
    if (post_st != NIXL_IN_PROG) {
        return failCase(name,
                        "expected NIXL_IN_PROG with 1 accepted in-flight write, got " +
                            to_string(post_st));
    }
    if (fx.engine().releaseReqH(handle) != NIXL_ERR_REPOST_ACTIVE) {
        return failCase(name, "releaseReqH must reject release while accepted write is in flight");
    }

    g_hooks.hold_cq_completions.store(false, memory_order_release);
    nixl_status_t st = fx.engine().checkXfer(handle);
    const auto deadline = steady_clock::now() + kDeadline;
    while (st == NIXL_IN_PROG && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(1));
        st = fx.engine().checkXfer(handle);
    }
    if (st != NIXL_ERR_BACKEND) {
        return failCase(name,
                        "expected NIXL_ERR_BACKEND after final completion, got " + to_string(st));
    }
    if (g_hooks.xfer_error_msgs_sent.load() != 0 || g_hooks.notif_msgs_sent.load() != 0) {
        return failCase(name, "partial submit failure must not emit spurious XFER_ERROR/notif");
    }
    if (fx.engine().releaseReqH(handle) != NIXL_SUCCESS) {
        return failCase(name, "releaseReqH must succeed once all accepted writes completed");
    }
    cout << "PASS " << name << endl;
    return 0;
}

static int
testParallelPoolPartialSubmitHoldsHandle() {
    const char *name = "parallel_pool_partial_submit_holds_handle";
    cout << "--- " << name << endl;
    nixl_b_params_t params;
    params["eagain_timeout_ms"] = "0";
    params["num_threads"] = "2";
    params["split_batch_size"] = "2";
    // 32 descriptors (2 * NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE) across 4 rails -> chunk 0 [0..15]
    // and chunk 1 [16..31] target distinct rails (distinct ep_mutex_ locks), so both workers
    // deterministically reach hookWritemsg concurrently.
    constexpr size_t kDescs = 2 * NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE;
    Fixture fx(kDescs * 4096, /*enable_prog_th=*/false, 0, params);

    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    fx.buildDescs(kDescs, 4096, src, dst);
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = "notif-parallel-partial";

    nixlBackendReqH *handle = nullptr;
    if (fx.engine().prepXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt) != NIXL_SUCCESS) {
        return failCase(name, "prepXfer failed");
    }

    mock_loopback_arm(-1, 0);
    g_hooks.arm(/*fail_from=*/2, -FI_EIO, /*hold_cq=*/true);
    {
        lock_guard<mutex> lk(g_hooks.mu);
        // Synchronize both workers on entry so parallel execution is scheduler-independent.
        g_hooks.parallel_barrier_target = 2;
    }

    const nixl_status_t post_st = fx.engine().postXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt);
    if (post_st != NIXL_IN_PROG) {
        return failCase(
            name, "expected NIXL_IN_PROG on parallel partial submit, got " + to_string(post_st));
    }
    {
        lock_guard<mutex> lk(g_hooks.mu);
        if (g_hooks.parallel_barrier_timed_out || g_hooks.write_worker_threads.size() < 2) {
            return failCase(name, "parallel worker entry barrier did not observe 2 workers");
        }
    }
    if (fx.engine().releaseReqH(handle) != NIXL_ERR_REPOST_ACTIVE) {
        return failCase(name,
                        "releaseReqH must reject release while parallel writes are in flight");
    }

    g_hooks.hold_cq_completions.store(false, memory_order_release);
    nixl_status_t st = fx.engine().checkXfer(handle);
    const auto deadline = steady_clock::now() + kDeadline;
    while (st == NIXL_IN_PROG && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(1));
        st = fx.engine().checkXfer(handle);
    }
    if (st != NIXL_ERR_BACKEND) {
        return failCase(name,
                        "expected NIXL_ERR_BACKEND after parallel completions drain, got " +
                            to_string(st));
    }
    if (g_hooks.xfer_error_msgs_sent.load() != 0 || g_hooks.notif_msgs_sent.load() != 0) {
        return failCase(name, "parallel partial submit must not emit spurious XFER_ERROR/notif");
    }
    if (fx.engine().releaseReqH(handle) != NIXL_SUCCESS) {
        return failCase(name, "releaseReqH must succeed after parallel completions drain");
    }
    cout << "PASS " << name << endl;
    return 0;
}

static int
testCompletionRacesBeforeSubmissionFailure() {
    const char *name = "completion_races_before_submission_failure";
    cout << "--- " << name << endl;
    nixl_b_params_t params;
    // Allow one -FI_EAGAIN retry so postWriteBatch() unlocks ep_mutex_ and runs
    // progressCompletionQueue(), completing write 0's callback BEFORE write 1 fails with -FI_EIO.
    params["eagain_timeout_ms"] = "500";
    Fixture fx(4 * 4096, /*enable_prog_th=*/false, 0, params);

    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    fx.buildDescs(4, 4096, src, dst);
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = "notif-race-complete-before-fail";

    nixlBackendReqH *handle = nullptr;
    if (fx.engine().prepXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt) != NIXL_SUCCESS) {
        return failCase(name, "prepXfer failed");
    }

    auto *backend_h = static_cast<nixlLibfabricBackendH *>(handle);
    mock_loopback_arm(-1, 0);
    g_hooks.arm(/*fail_from=*/1, -FI_EIO, /*hold_cq=*/false);
    {
        lock_guard<mutex> lk(g_hooks.mu);
        g_hooks.race_backend_handle = backend_h;
    }

    const nixl_status_t post_st = fx.engine().postXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt);

    bool observed_completion_before_fail = false;
    {
        lock_guard<mutex> lk(g_hooks.mu);
        observed_completion_before_fail = g_hooks.race_observed_completion_before_fail;
        g_hooks.race_backend_handle = nullptr;
    }
    if (!observed_completion_before_fail) {
        return failCase(
            name, "write 0 completion callback did not finish before write 1 submission failed");
    }
    if (post_st != NIXL_ERR_BACKEND) {
        return failCase(name,
                        "expected NIXL_ERR_BACKEND after completion-before-failure race, got " +
                            to_string(post_st));
    }
    if (g_hooks.xfer_error_msgs_sent.load() != 0 || g_hooks.notif_msgs_sent.load() != 0) {
        return failCase(name, "completion-before-failure race must not emit spurious XFER_ERROR");
    }
    if (fx.engine().releaseReqH(handle) != NIXL_SUCCESS) {
        return failCase(name, "releaseReqH must succeed when accepted write already completed");
    }
    cout << "PASS " << name << endl;
    return 0;
}

struct PtPauseGuard {
    bool active = false;
    bool reset_on_exit = true;

    void
    releasePauseOnly() {
        {
            lock_guard<mutex> lk(g_hooks.mu);
            g_hooks.pause_pt_in_cq = false;
        }
        g_hooks.cv.notify_all();
        active = false;
    }

    void
    disarmReset() {
        reset_on_exit = false;
    }

    ~PtPauseGuard() {
        if (active) {
            releasePauseOnly();
        }
        if (reset_on_exit) {
            g_hooks.reset();
        }
    }
};

static int
testProgressThreadReleaseRejectedBeforeDeferredExpiry() {
    const char *name = "progress_thread_release_rejected_before_deferred_expiry";
    cout << "--- " << name << endl;
    nixl_b_params_t params;
    params["eagain_timeout_ms"] = "150";
    Fixture fx(2 * 4096, /*enable_prog_th=*/true, /*pthr_delay_us=*/1000, params);

    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    fx.buildDescs(2, 4096, src, dst);
    nixlBackendReqH *handle = nullptr;
    if (fx.engine().prepXfer(NIXL_WRITE, src, dst, kAgent, handle, nullptr) != NIXL_SUCCESS) {
        return failCase(name, "prepXfer failed");
    }

    mock_loopback_arm(-1, 0);
    g_hooks.arm(/*fail_from=*/0, -FI_EAGAIN, /*hold_cq=*/false);

    PtPauseGuard pause_guard;
    {
        unique_lock<mutex> lk(g_hooks.mu);
        g_hooks.pt_pause_timed_out = false;
        g_hooks.pause_pt_in_cq = true;
        pause_guard.active = true;
        const bool paused =
            g_hooks.cv.wait_for(lk, seconds(5), [] { return g_hooks.pt_is_paused_in_cq; });
        if (!paused) {
            return failCase(name, "progress thread did not reach deterministic CQ pause point");
        }
    }

    const nixl_status_t post_st =
        fx.engine().postXfer(NIXL_WRITE, src, dst, kAgent, handle, nullptr);
    if (post_st != NIXL_IN_PROG) {
        return failCase(name, "expected NIXL_IN_PROG on PT enqueue, got " + to_string(post_st));
    }
    if (fx.engine().releaseReqH(handle) != NIXL_ERR_REPOST_ACTIVE) {
        return failCase(name, "releaseReqH must reject release before deferred expiry");
    }

    bool pause_expired = false;
    {
        lock_guard<mutex> lk(g_hooks.mu);
        pause_expired = g_hooks.pt_pause_timed_out;
    }
    pause_guard.releasePauseOnly();
    if (pause_expired) {
        return failCase(name, "progress-thread CQ pause expired prematurely");
    }
    pause_guard.disarmReset();

    nixl_status_t st = fx.engine().checkXfer(handle);
    const auto deadline = steady_clock::now() + kDeadline;
    while (st == NIXL_IN_PROG && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(5));
        st = fx.engine().checkXfer(handle);
    }
    if (st != NIXL_ERR_BACKEND) {
        return failCase(name,
                        "expected NIXL_ERR_BACKEND after deferred expiry, got " + to_string(st));
    }
    if (fx.engine().releaseReqH(handle) != NIXL_SUCCESS) {
        return failCase(name, "releaseReqH must succeed after deferred expiry completes");
    }
    cout << "PASS " << name << endl;
    return 0;
}

static int
testProgressThreadPartialEnqueueTimeoutDeterministic() {
    const char *name = "progress_thread_partial_enqueue_timeout_deterministic";
    cout << "--- " << name << endl;
    nixl_b_params_t params;
    // Single rail + capacity-1 ring + deterministic PT pause in CQ poll guarantees exactly 1/4
    // descriptors is accepted into the ring and descriptor 1 times out enqueuePost() at 80 ms.
    params["post_queue_size"] = "1";
    params["eagain_timeout_ms"] = "80";
    Fixture fx(4 * 4096, /*enable_prog_th=*/true, /*pthr_delay_us=*/1000, params, /*fake_rails=*/1);

    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    fx.buildDescs(4, 4096, src, dst);
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = "notif-partial-ring-timeout";

    nixlBackendReqH *handle = nullptr;
    if (fx.engine().prepXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt) != NIXL_SUCCESS) {
        return failCase(name, "prepXfer failed");
    }

    mock_loopback_arm(-1, 0);
    g_hooks.arm(/*fail_from=*/0, -FI_EAGAIN, /*hold_cq=*/false);

    {
        unique_lock<mutex> lk(g_hooks.mu);
        g_hooks.pause_pt_in_cq = true;
        const bool paused =
            g_hooks.cv.wait_for(lk, seconds(5), [] { return g_hooks.pt_is_paused_in_cq; });
        if (!paused) {
            return failCase(name, "progress thread did not reach deterministic CQ pause point");
        }
    }

    const nixl_status_t post_st = fx.engine().postXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt);
    if (post_st != NIXL_IN_PROG) {
        g_hooks.reset();
        return failCase(name,
                        "expected NIXL_IN_PROG after partial ring enqueue timeout, got " +
                            to_string(post_st));
    }
    auto *backend_h = static_cast<nixlLibfabricBackendH *>(handle);
    if (backend_h->get_submitted_requests_count() != 1) {
        g_hooks.reset();
        return failCase(name,
                        "expected adjusted submitted_requests_count == 1 while PT paused, got " +
                            to_string(backend_h->get_submitted_requests_count()));
    }
    if (fx.engine().releaseReqH(handle) != NIXL_ERR_REPOST_ACTIVE) {
        g_hooks.reset();
        return failCase(name, "releaseReqH must reject release while accepted ring entry is live");
    }

    bool pause_expired = false;
    {
        lock_guard<mutex> lk(g_hooks.mu);
        pause_expired = g_hooks.pt_pause_timed_out;
        g_hooks.pause_pt_in_cq = false;
    }
    g_hooks.cv.notify_all();
    if (pause_expired) {
        return failCase(name, "progress-thread CQ pause expired prematurely");
    }

    nixl_status_t st = fx.engine().checkXfer(handle);
    const auto deadline = steady_clock::now() + kDeadline;
    while (st == NIXL_IN_PROG && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(5));
        st = fx.engine().checkXfer(handle);
    }
    if (st != NIXL_ERR_BACKEND) {
        return failCase(name,
                        "expected NIXL_ERR_BACKEND after accepted ring entry expired, got " +
                            to_string(st));
    }
    {
        lock_guard<mutex> lk(g_hooks.mu);
        if (g_hooks.distinct_write_contexts.size() != 1) {
            return failCase(name,
                            "expected exactly 1 accepted ring entry out of 4 descriptors, saw " +
                                to_string(g_hooks.distinct_write_contexts.size()));
        }
    }
    if (g_hooks.xfer_error_msgs_sent.load() != 0 || g_hooks.notif_msgs_sent.load() != 0) {
        return failCase(name, "partial ring timeout must not emit spurious XFER_ERROR/notif");
    }
    if (fx.engine().releaseReqH(handle) != NIXL_SUCCESS) {
        return failCase(name, "releaseReqH must succeed after accepted ring entry expired");
    }
    cout << "PASS " << name << endl;
    return 0;
}

static int
testFullSubmitCqErrorSendsSingleXferError() {
    const char *name = "full_submit_cq_error_sends_single_xfer_error";
    cout << "--- " << name << endl;
    nixl_b_params_t params;
    params["eagain_timeout_ms"] = "200";
    Fixture fx(4 * 4096, /*enable_prog_th=*/true, /*pthr_delay_us=*/1000, params);

    nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
    fx.buildDescs(4, 4096, src, dst);
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = "notif-full-submit-cq-err";

    nixlBackendReqH *handle = nullptr;
    if (fx.engine().prepXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt) != NIXL_SUCCESS) {
        return failCase(name, "prepXfer failed");
    }

    g_hooks.arm(/*fail_from=*/-1, -FI_EIO, /*hold_cq=*/false);
    mock_loopback_arm(/*fail_write_index=*/0, /*hold_writes=*/0);

    const nixl_status_t post_st = fx.engine().postXfer(NIXL_WRITE, src, dst, kAgent, handle, &opt);
    if (post_st != NIXL_IN_PROG) {
        return failCase(name,
                        "expected NIXL_IN_PROG on full submit with async CQ error, got " +
                            to_string(post_st));
    }

    nixl_status_t st = fx.engine().checkXfer(handle);
    const auto deadline = steady_clock::now() + kDeadline;
    while (st == NIXL_IN_PROG && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(2));
        st = fx.engine().checkXfer(handle);
    }
    if (st != NIXL_ERR_BACKEND) {
        return failCase(name, "expected NIXL_ERR_BACKEND from CQ error, got " + to_string(st));
    }
    if (g_hooks.notif_msgs_sent.load() != 1 || g_hooks.xfer_error_msgs_sent.load() != 1) {
        return failCase(name,
                        "expected 1 notif and 1 XFER_ERROR on fully submitted CQ error, got " +
                            to_string(g_hooks.notif_msgs_sent.load()) + "/" +
                            to_string(g_hooks.xfer_error_msgs_sent.load()));
    }
    if (fx.engine().releaseReqH(handle) != NIXL_SUCCESS) {
        return failCase(name, "releaseReqH must succeed after CQ error completes");
    }
    cout << "PASS " << name << endl;
    return 0;
}

} // namespace

int
main() {
    mock_loopback_install();
    g_hooks.orig_writemsg = mock_loopback::rma_ops.writemsg;
    g_hooks.orig_cq_readfrom = cq_ops_stub.readfrom;
    g_hooks.orig_senddata = fi_ep_msg_ops_stub.senddata;
    mock_loopback::rma_ops.writemsg = hookWritemsg;
    cq_ops_stub.readfrom = hookCqReadfrom;
    fi_ep_msg_ops_stub.senddata = hookSenddata;

    if (testFailBeforeAcceptingAnything() != 0) {
        return 1;
    }
    if (testSerialPartialSubmitHoldsHandleUntilCompletion() != 0) {
        return 1;
    }
    if (testParallelPoolPartialSubmitHoldsHandle() != 0) {
        return 1;
    }
    if (testCompletionRacesBeforeSubmissionFailure() != 0) {
        return 1;
    }
    if (testProgressThreadReleaseRejectedBeforeDeferredExpiry() != 0) {
        return 1;
    }
    if (testProgressThreadPartialEnqueueTimeoutDeterministic() != 0) {
        return 1;
    }
    if (testFullSubmitCqErrorSendsSingleXferError() != 0) {
        return 1;
    }

    cout << "libfabric_partial_submit_test OK" << endl;
    return 0;
}
