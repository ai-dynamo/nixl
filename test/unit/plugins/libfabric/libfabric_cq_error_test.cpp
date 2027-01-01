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

// Same-agent LIBFABRIC WRITEs with a notification, on a mocked loopback fabric that can fail one
// write with a CQ error (see libfabric_mock_loopback.h). Checks that:
//  - a failed write is reported to the caller, and never as success by postXfer's immediate
//    completion check;
//  - the notification is still delivered: the initiator tells itself, through the transfer-error
//    message, how many writes will arrive, so the pending notification is released;
//  - the same holds for every post of a handle that is reposted after a failed transfer.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static const size_t kFakeRails = 4;
static const string kAgent("CqErrorAgent");
static const seconds kDeadline(10);

// This test builds the plugin without the shorter timeout of libfabric_handshake_test.
static_assert(NIXL_LIBFABRIC_HANDSHAKE_TIMEOUT_S == 60, "the default handshake timeout changed");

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

namespace {

struct Case {
    const char *name;
    size_t descs;
    size_t desc_size;
    long fail_write_index; // -1: no failure
    bool hold_notification; // force postXfer's immediate completion check to see the result
    int posts = 1; // posts of the same handle, each checked like the first
};

// One engine and buffer per case. A failed case may leave a transfer in flight, its handle
// unreleased (releasing it under in-flight writes would be unsafe) or its notification pending;
// a fresh engine keeps any of that from failing the next case.
class Fixture {
public:
    explicit Fixture(size_t total) : total_(total) {
        nixlBackendInitParams init;
        init.localAgent = kAgent;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = true;
        init.pthrDelay = 10;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", kAgent);

        // src and dst are halves of one registration, as in libfabric_same_agent_test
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
        engine_->unloadMD(remote_md_);
        engine_->deregisterMem(local_md_);
        engine_.reset();
    }

    // Returns 0 on success, 1 on a test failure.
    int
    run(const Case &c) {
        cout << "--- " << c.name << endl;
        uint8_t *src = buf_.data();
        uint8_t *dst = buf_.data() + total_;

        nixl_meta_dlist_t src_descs(DRAM_SEG), dst_descs(DRAM_SEG);
        for (size_t k = 0; k < c.descs; k++) {
            nixlMetaDesc d;
            d.addr = reinterpret_cast<uintptr_t>(src + k * c.desc_size);
            d.len = c.desc_size;
            d.devId = 0;
            d.metadataP = local_md_;
            src_descs.addDesc(d);
            d.addr = reinterpret_cast<uintptr_t>(dst + k * c.desc_size);
            d.metadataP = remote_md_;
            dst_descs.addDesc(d);
        }

        nixl_opt_b_args_t opt;
        opt.hasNotif = true;
        opt.notifMsg = string("notif-") + c.name;

        nixlBackendReqH *handle = nullptr;
        if (engine_->prepXfer(NIXL_WRITE, src_descs, dst_descs, kAgent, handle, &opt) !=
            NIXL_SUCCESS) {
            return fail(c, "prepXfer failed");
        }

        for (int p = 0; p < c.posts; p++) {
            // A distinct message per post, so a notification left over from an earlier post
            // cannot pass for this one
            opt.notifMsg = string("notif-") + c.name + "-" + to_string(p);
            if (postAndCheck(c, p, handle, src_descs, dst_descs, opt) != 0) {
                return 1;
            }
        }
        engine_->releaseReqH(handle);
        cout << "PASS " << c.name << endl;
        return 0;
    }

private:
    // Posts handle once and checks the result and the notification. Returns 0 on success.
    int
    postAndCheck(const Case &c,
                 int p,
                 nixlBackendReqH *handle,
                 const nixl_meta_dlist_t &src_descs,
                 const nixl_meta_dlist_t &dst_descs,
                 const nixl_opt_b_args_t &opt) {
        uint8_t *src = buf_.data();
        uint8_t *dst = buf_.data() + total_;
        memset(src, 0x5a, c.descs * c.desc_size);
        memset(dst, 0, c.descs * c.desc_size);
        const string &notif = opt.notifMsg;

        // One write per descriptor: each descriptor is below the striping threshold
        mock_loopback_arm(c.fail_write_index, c.hold_notification ? static_cast<long>(c.descs) : 0);
        nixl_status_t post =
            engine_->postXfer(NIXL_WRITE, src_descs, dst_descs, kAgent, handle, &opt);
        nixl_status_t status = post;
        const auto deadline = steady_clock::now() + kDeadline;
        while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
            this_thread::sleep_for(milliseconds(1));
            status = engine_->checkXfer(handle);
        }

        auto &ms = mock_loopback::state();
        long failed, held;
        bool timed_out;
        {
            lock_guard<mutex> lock(ms.mutex);
            failed = ms.writes_failed;
            held = ms.notifications_held;
            timed_out = ms.hold_timed_out;
        }
        cout << "post=" << p << " postXfer=" << post << " final=" << status
             << " writes_failed=" << failed << " notifications_held=" << held << endl;

        const bool expect_error = c.fail_write_index >= 0;
        if (status == NIXL_IN_PROG) {
            return fail(c, "transfer did not finish");
        }

        if (c.hold_notification && (held != 1 || timed_out)) {
            return fail(c, "the mock did not hold the notification until the CQs were drained");
        }
        if (expect_error) {
            if (failed != 1) {
                return fail(c, "the mock did not fail exactly one write");
            }
            // The write fails asynchronously, so postXfer only accepts the batch and leaves the
            // error to checkXfer, also when its immediate completion check already sees it
            if (post != NIXL_IN_PROG) {
                return fail(c, "postXfer did not return NIXL_IN_PROG for an asynchronous failure");
            }
            // The rail reports a CQ error entry to the request as NIXL_ERR_BACKEND
            if (status != NIXL_ERR_BACKEND) {
                return fail(c, "a transfer with a failed write did not end with NIXL_ERR_BACKEND");
            }
        } else {
            if (status != NIXL_SUCCESS) {
                return fail(c, "transfer without injected failure did not succeed");
            }
            for (size_t i = 0; i < c.descs * c.desc_size; i++) {
                if (dst[i] != 0x5a) {
                    return fail(c, "destination data mismatch");
                }
            }
        }

        // The notification must arrive whether or not a write failed
        notif_list_t notifs;
        while (steady_clock::now() < deadline) {
            nixl_status_t ret = engine_->getNotifs(notifs);
            if (ret != NIXL_SUCCESS && ret != NIXL_IN_PROG) {
                return fail(c, "getNotifs failed");
            }
            if (!notifs.empty()) {
                break;
            }
            this_thread::sleep_for(milliseconds(1));
        }
        if (notifs.size() != 1 || notifs[0].first != kAgent || notifs[0].second != notif) {
            return fail(c,
                        "notification of post " + to_string(p) + " was not delivered exactly once");
        }

        // getNotifs returns only what has arrived so far. Wait until the progress thread has
        // processed every queued completion and message, then check that nothing else came.
        while (!mock_loopback_settled() && steady_clock::now() < deadline) {
            this_thread::sleep_for(milliseconds(1));
        }
        if (!mock_loopback_settled()) {
            return fail(c, "completion queues did not drain after the notification");
        }
        notifs.clear();
        if (engine_->getNotifs(notifs) == NIXL_SUCCESS && !notifs.empty()) {
            return fail(c, "notification of post " + to_string(p) + " was delivered again");
        }
        return 0;
    }

    static int
    fail(const Case &c, const string &why) {
        cerr << "FAIL " << c.name << ": " << why << endl;
        return 1;
    }

    size_t total_;
    nixl_b_params_t params_;
    unique_ptr<nixlLibfabricEngine> engine_;
    vector<uint8_t> buf_;
    nixlBackendMD *local_md_ = nullptr;
    nixlBackendMD *remote_md_ = nullptr;
};

} // namespace

int
main() {
    mock_loopback_install();

    const Case cases[] = {
        // Baseline: the loopback mock delivers data, completions and the notification
        {"success", 64, 4096, -1, false},
        // The progress thread runs every completion, the CQ error included, before postXfer
        // checks for immediate completion: postXfer must not report success, and checkXfer
        // reports the error and tells the target
        {"error_at_immediate_completion", 8, 4096, 3, true},
        // The error is found by checkXfer or by postXfer's immediate check, whichever runs first
        {"error_first_write", 64, 4096, 0, false},
        {"error_last_write", 64, 4096, 63, false},
        // A handle reposted after a failed transfer fails again: the second post must tell the
        // target too, so its notification is delivered
        {"error_on_repost", 64, 4096, 5, false, 2},
    };

    int failures = 0;
    for (const auto &c : cases) {
        Fixture f(c.descs * c.desc_size);
        failures += f.run(c);
    }
    if (failures) {
        cerr << failures << " case(s) failed" << endl;
        return 1;
    }
    cout << "libfabric_cq_error_test OK" << endl;
    return 0;
}
