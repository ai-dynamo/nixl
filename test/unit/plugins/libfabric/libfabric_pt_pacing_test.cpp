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

// Progress-thread pacing on a mocked loopback fabric (see libfabric_mock_loopback.h): pthrDelay
// bounds how long an idle progress thread sleeps, and must not delay a transfer or its
// notification. With pthrDelay 200 ms, anything that waits out a sleep fails the 50 ms limit.
// Each case waits for the thread to reach the phase it measures (asleep, polling, stalled)
// through nixlLibfabricEngineTestPeer, and fails if it does not get there.

#include <time.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static const size_t kFakeRails = 4;
static const string kAgent("PtPacingAgent");
static const uint64_t kLongDelayUs = 200000;
static const milliseconds kMaxLatency(50);
static const seconds kDeadline(10);
static const seconds kPhaseTimeout(2);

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
    // As EFA: RMA addresses are virtual addresses, which the loopback write copies to directly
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

class nixlLibfabricEngineTestPeer {
public:
    static const nixlLibfabricProgressSignal &
    signal(const nixlLibfabricEngine &engine) {
        return engine.progressSignal_;
    }
};

namespace {

template<typename Pred>
bool
waitUntil(Pred pred, milliseconds timeout) {
    const auto deadline = steady_clock::now() + timeout;
    while (!pred()) {
        if (steady_clock::now() >= deadline) {
            return false;
        }
        this_thread::sleep_for(microseconds(100));
    }
    return true;
}

double
processCpuSeconds() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

// Fraction of one core the process used over @p window while this thread slept
double
cpuShareOver(milliseconds window) {
    const double cpu0 = processCpuSeconds();
    this_thread::sleep_for(window);
    return (processCpuSeconds() - cpu0) / duration<double>(window).count();
}

int
fail(const string &name, const string &why) {
    cerr << "FAIL " << name << ": " << why << endl;
    return 1;
}

struct handleReleaser {
    const nixlLibfabricEngine *engine;

    void
    operator()(nixlBackendReqH *handle) const {
        engine->releaseReqH(handle);
    }
};

using handle_ptr_t = unique_ptr<nixlBackendReqH, handleReleaser>;

// An engine with the progress thread on, writing the first half of a buffer to the second half
class fixture {
public:
    fixture(uint64_t pthr_delay_us, nixl_b_params_t params, size_t descs, size_t desc_size)
        : bytes_(descs * desc_size),
          params_(std::move(params)) {
        nixlBackendInitParams init;
        init.localAgent = kAgent;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = true;
        init.pthrDelay = pthr_delay_us;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", kAgent);

        buf_.assign(2 * bytes_, 0);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf_.data());
        reg.len = buf_.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine_->registerMem(reg, DRAM_SEG, localMd_), "registerMem failed", kAgent);
        nixl_exit_on_failure(
            engine_->loadLocalMD(localMd_, remoteMd_), "loadLocalMD failed", kAgent);

        for (size_t k = 0; k < descs; k++) {
            nixlMetaDesc d;
            d.addr = reinterpret_cast<uintptr_t>(buf_.data() + k * desc_size);
            d.len = desc_size;
            d.devId = 0;
            d.metadataP = localMd_;
            src_.addDesc(d);
            d.addr = reinterpret_cast<uintptr_t>(buf_.data() + bytes_ + k * desc_size);
            d.metadataP = remoteMd_;
            dst_.addDesc(d);
        }
    }

    fixture(const fixture &) = delete;
    fixture &
    operator=(const fixture &) = delete;

    ~fixture() {
        engine_->unloadMD(remoteMd_);
        engine_->deregisterMem(localMd_);
    }

    // Posts one WRITE of every descriptor, with a notification unless @p notif is empty
    nixl_status_t
    post(const string &notif, handle_ptr_t &handle) {
        opt_ = nixl_opt_b_args_t();
        opt_.hasNotif = !notif.empty();
        opt_.notifMsg = notif;
        nixlBackendReqH *raw = nullptr;
        const nixl_status_t status = engine_->prepXfer(NIXL_WRITE, src_, dst_, kAgent, raw, &opt_);
        handle = handle_ptr_t(raw, handleReleaser{engine_.get()});
        if (status != NIXL_SUCCESS) {
            return status;
        }
        memset(buf_.data(), 0x5a, bytes_);
        memset(buf_.data() + bytes_, 0, bytes_);
        return engine_->postXfer(NIXL_WRITE, src_, dst_, kAgent, raw, &opt_);
    }

    nixl_status_t
    check(const handle_ptr_t &handle) const {
        return engine_->checkXfer(handle.get());
    }

    size_t
    notifCount() {
        notif_list_t notifs;
        engine_->getNotifs(notifs);
        return notifs.size();
    }

    // True if @p notif is delivered within kPhaseTimeout
    bool
    waitNotif(const string &notif) {
        notif_list_t notifs;
        const bool got = waitUntil(
            [&] {
                engine_->getNotifs(notifs);
                return !notifs.empty();
            },
            kPhaseTimeout);
        return got && notifs.size() == 1 && notifs[0].second == notif;
    }

    // Outstanding work the progress thread polls for: counted and not presumed lost
    uint32_t
    live() const {
        return nixlLibfabricProgressSignal::liveOf(
            nixlLibfabricEngineTestPeer::signal(*engine_).outstanding());
    }

    bool
    sleeping() const {
        return nixlLibfabricEngineTestPeer::signal(*engine_).sleeping();
    }

    bool
    waitSleeping() const {
        return waitUntil([this] { return sleeping(); }, kPhaseTimeout);
    }

    bool
    waitPolling() const {
        return waitUntil([this] { return live() > 0; }, kPhaseTimeout);
    }

    // The thread presumed the outstanding work lost and went back to sleeping between polls
    bool
    waitStalled() const {
        return waitUntil([this] { return live() == 0 && sleeping(); }, kPhaseTimeout);
    }

    // Writes and waits for completion and, with a notification, its delivery. Returns the time
    // from postXfer to each.
    nixl_status_t
    write(const string &notif, microseconds &xfer_time, microseconds &notif_time) {
        const auto start = steady_clock::now();
        const auto deadline = start + kDeadline;
        handle_ptr_t handle;
        nixl_status_t status = post(notif, handle);
        while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
            status = check(handle);
        }
        xfer_time = duration_cast<microseconds>(steady_clock::now() - start);
        notif_time = microseconds(0);
        if (status == NIXL_IN_PROG) {
            // Still in flight: leak the handle rather than free it under the progress thread
            static_cast<void>(handle.release());
        }
        if (status != NIXL_SUCCESS) {
            return status;
        }
        if (!notif.empty()) {
            notif_list_t notifs;
            while (notifs.empty() && steady_clock::now() < deadline) {
                engine_->getNotifs(notifs);
            }
            notif_time = duration_cast<microseconds>(steady_clock::now() - start);
            if (notifs.size() != 1 || notifs[0].second != notif) {
                return NIXL_ERR_MISMATCH;
            }
        }
        return memcmp(buf_.data(), buf_.data() + bytes_, bytes_) == 0 ? NIXL_SUCCESS :
                                                                        NIXL_ERR_MISMATCH;
    }

private:
    size_t bytes_;
    nixl_b_params_t params_;
    vector<uint8_t> buf_;
    unique_ptr<nixlLibfabricEngine> engine_;
    nixlBackendMD *localMd_ = nullptr;
    nixlBackendMD *remoteMd_ = nullptr;
    nixl_meta_dlist_t src_{DRAM_SEG};
    nixl_meta_dlist_t dst_{DRAM_SEG};
    nixl_opt_b_args_t opt_;
};

bool
waitSettled() {
    return waitUntil([] { return mock_loopback_settled(); }, kDeadline);
}

// With no spin window the thread is asleep before every post: a post that does not wake it
// waits out the 200 ms sleep
int
testPostWakesIdleThread() {
    const string name = "post_wakes_idle_thread";
    cout << "--- " << name << endl;
    fixture f(kLongDelayUs, {{"progress_spin_us", "0"}}, 1, 4096);
    mock_loopback_arm(-1, 0);
    for (int i = 0; i < 5; i++) {
        if (!f.waitSleeping()) {
            return fail(name, "the progress thread did not go to sleep");
        }
        microseconds xfer_time, notif_time;
        const nixl_status_t status = f.write("", xfer_time, notif_time);
        cout << "iter=" << i << " status=" << status << " xfer_us=" << xfer_time.count() << endl;
        if (status != NIXL_SUCCESS) {
            return fail(name, "write failed");
        }
        if (xfer_time > kMaxLatency) {
            return fail(name, "write waited for the progress thread's sleep");
        }
    }
    cout << "PASS " << name << endl;
    return 0;
}

int
testNotificationWithoutSleep() {
    const string name = "notification_without_sleep";
    cout << "--- " << name << endl;
    fixture f(kLongDelayUs, {}, 16, 4096);
    mock_loopback_arm(-1, 0);
    for (int i = 0; i < 5; i++) {
        if (!f.waitSleeping()) {
            return fail(name, "the progress thread did not go to sleep");
        }
        microseconds xfer_time, notif_time;
        const string notif = "pacing-" + to_string(i);
        const nixl_status_t status = f.write(notif, xfer_time, notif_time);
        cout << "iter=" << i << " status=" << status << " xfer_us=" << xfer_time.count()
             << " notif_us=" << notif_time.count() << endl;
        if (status != NIXL_SUCCESS) {
            return fail(name, "write or notification failed");
        }
        if (xfer_time > kMaxLatency || notif_time > kMaxLatency) {
            return fail(name, "write or notification waited for the progress thread's sleep");
        }
    }
    cout << "PASS " << name << endl;
    return 0;
}

// pthrDelay 1 ms: an idle thread wakes about 1000 times a second, far below a core. Work that
// stayed counted as outstanding, here after a CQ error, would keep it polling for the 100 ms
// stall limit.
int
testIdleCpu(const string &name, long fail_write_index) {
    cout << "--- " << name << endl;
    fixture f(1000, {}, 8, 4096);
    mock_loopback_arm(fail_write_index, 0);
    microseconds xfer_time, notif_time;
    const nixl_status_t status = f.write("idle-" + name, xfer_time, notif_time);
    const nixl_status_t expected = fail_write_index >= 0 ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
    cout << "status=" << status << " (expected " << expected << ")" << endl;
    if (status != expected) {
        return fail(name, "unexpected transfer status");
    }
    if (!waitSettled() || !f.waitSleeping()) {
        return fail(name, "the progress thread did not settle and sleep");
    }
    const double idle = cpuShareOver(milliseconds(80));
    cout << "idle CPU " << idle * 100 << "% of a core" << endl;
    if (idle > 0.2) {
        return fail(name, "the progress thread does not sleep when idle");
    }
    cout << "PASS " << name << endl;
    return 0;
}

// Work that never progresses keeps the thread polling until the stall limit, and after that
// no longer makes it poll after other work
int
testStalled(const string &name, uint64_t pthr_delay_us, bool whole_write) {
    cout << "--- " << name << endl;
    fixture f(pthr_delay_us, {}, 1, 4096);
    mock_loopback_arm(-1, 0);
    mock_loopback_lose_write(0, whole_write);
    const auto start = steady_clock::now();
    handle_ptr_t lost;
    nixl_status_t status = f.post("lost", lost);
    if (!whole_write) {
        // Only the remote completion is lost: the write completes, its notification waits
        while (status == NIXL_IN_PROG && steady_clock::now() < start + kDeadline) {
            status = f.check(lost);
        }
    }
    const nixl_status_t lost_status = whole_write ? NIXL_IN_PROG : NIXL_SUCCESS;
    if (status != lost_status) {
        return fail(name, "unexpected transfer status " + to_string(status));
    }
    if (!f.waitPolling()) {
        return fail(name, "the lost work was not counted as outstanding");
    }
    const double polling = cpuShareOver(milliseconds(50));
    if (!f.waitStalled()) {
        return fail(name, "the progress thread did not stop polling for the lost work");
    }
    const auto stalled_after = duration_cast<milliseconds>(steady_clock::now() - start);
    const double stalled = cpuShareOver(milliseconds(300));
    microseconds xfer_time, notif_time;
    status = f.write("after-" + name, xfer_time, notif_time);
    const double after = cpuShareOver(milliseconds(50));
    cout << "CPU " << polling * 100 << "% polling, stalled after " << stalled_after.count()
         << " ms, " << stalled * 100 << "% past the stall limit, " << after * 100
         << "% after the next write (status=" << status << " xfer_us=" << xfer_time.count()
         << " notif_us=" << notif_time.count() << ")" << endl;
    if (polling < 0.5) {
        return fail(name, "the progress thread does not poll for outstanding work");
    }
    if (stalled > 0.2 || after > 0.2) {
        return fail(name, "the progress thread polls for work past the stall limit");
    }
    if (status != NIXL_SUCCESS || xfer_time > kMaxLatency || notif_time > kMaxLatency) {
        return fail(name, "the next write failed or waited for the progress thread's sleep");
    }
    if (f.check(lost) != lost_status || f.notifCount() != 0) {
        return fail(name, "the lost write completed or its notification was delivered");
    }
    cout << "PASS " << name << endl;
    return 0;
}

// Work counted after a stall is polled for, also when stalled work completes while it is
// outstanding: the first notification's data is lost until the thread has stalled, a second
// notification then waits for its data, and the first completes.
int
testStallThenNewNotification() {
    const string name = "stall_then_new_notification";
    cout << "--- " << name << endl;
    fixture f(kLongDelayUs, {}, 1, 4096);
    mock_loopback_arm(-1, 0);
    mock_loopback_lose_write(0, false);
    handle_ptr_t first;
    nixl_status_t status = f.post("first", first);
    if (!waitUntil([&] { return (status = f.check(first)) != NIXL_IN_PROG; }, kPhaseTimeout) ||
        status != NIXL_SUCCESS || !f.waitPolling() || !f.waitStalled()) {
        return fail(name, "the first notification did not stall");
    }
    mock_loopback_lose_write(1, false);
    handle_ptr_t second;
    status = f.post("second", second);
    if (!waitUntil([&] { return (status = f.check(second)) != NIXL_IN_PROG; }, kPhaseTimeout) ||
        status != NIXL_SUCCESS || !f.waitPolling()) {
        return fail(name, "the second notification was not counted as outstanding");
    }
    mock_loopback_deliver_lost(1);
    if (!f.waitNotif("first")) {
        return fail(name, "the first notification was not delivered");
    }
    const double polling = cpuShareOver(milliseconds(50));
    mock_loopback_deliver_lost(1);
    const bool second_delivered = f.waitNotif("second");
    cout << "CPU " << polling * 100 << "% while the second notification waits for its data" << endl;
    if (polling < 0.5) {
        return fail(name, "the progress thread does not poll for work counted after a stall");
    }
    if (!second_delivered) {
        return fail(name, "the second notification was not delivered");
    }
    cout << "PASS " << name << endl;
    return 0;
}

// progress_fixed_delay=1 brings back the fixed sleep after every pass without completions. A
// write posted in any phase of that loop waits for at least one whole sleep before it completes.
int
testFixedDelayOptOut() {
    const string name = "fixed_delay_opt_out";
    cout << "--- " << name << endl;
    fixture f(kLongDelayUs, {{"progress_fixed_delay", "1"}}, 1, 4096);
    mock_loopback_arm(-1, 0);
    for (int i = 0; i < 2; i++) {
        microseconds xfer_time, notif_time;
        const nixl_status_t status = f.write("", xfer_time, notif_time);
        cout << "iter=" << i << " status=" << status << " xfer_us=" << xfer_time.count() << endl;
        if (status != NIXL_SUCCESS) {
            return fail(name, "write failed");
        }
        if (xfer_time < microseconds(kLongDelayUs)) {
            return fail(name, "write did not wait for the progress thread's fixed sleep");
        }
    }
    cout << "PASS " << name << endl;
    return 0;
}
} // namespace

int
main() {
    mock_loopback_install();

    int failures = 0;
    failures += testPostWakesIdleThread();
    failures += testNotificationWithoutSleep();
    failures += testIdleCpu("idle_cpu", -1);
    failures += testIdleCpu("idle_cpu_after_cq_error", 3);
    // Initiator side: the write never completes
    failures += testStalled("stalled_write", 1000, true);
    // Target side: the notification arrives, its data never does
    failures += testStalled("awaited_notification", kLongDelayUs, false);
    failures += testStallThenNewNotification();
    failures += testFixedDelayOptOut();
    if (failures) {
        cerr << failures << " case(s) failed" << endl;
        return 1;
    }
    cout << "libfabric_pt_pacing_test OK" << endl;
    return 0;
}
