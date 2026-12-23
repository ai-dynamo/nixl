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

// Same-agent LIBFABRIC WRITEs on the mocked loopback fabric (see libfabric_mock_loopback.h).
// A WRITE without a notification must post no write with FI_REMOTE_CQ_DATA and leave no
// pending notification on the target; a WRITE with one must post every write with it and
// deliver the notification once. One handle is reposted with the notification off, on, off.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

namespace {
constexpr size_t kFakeRails = 4;
const string kAgent("NotifFreeWriteAgent");
constexpr seconds kDeadline(10);
} // namespace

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

class nixlLibfabricEngineTestPeer {
public:
    static size_t
    pendingNotifications(nixlLibfabricEngine &engine) {
        const lock_guard<mutex> lock(engine.receiver_tracking_mutex_);
        return engine.pending_notifications_.size();
    }
};

namespace {

struct testCase {
    const char *name;
    bool progressThread;
    size_t descs;
    size_t descSize;
    bool striped; // each descriptor is split across the rails
};

class fixture {
public:
    explicit fixture(const testCase &c) : c_(c), total_(c.descs * c.descSize) {
        nixlBackendInitParams init;
        init.localAgent = kAgent;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = c.progressThread;
        init.pthrDelay = 10;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", kAgent);

        buf_.assign(2 * total_, 0);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf_.data());
        reg.len = buf_.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine_->registerMem(reg, DRAM_SEG, localMd_), "registerMem failed", kAgent);
        nixl_exit_on_failure(
            engine_->loadLocalMD(localMd_, remoteMd_), "loadLocalMD failed", kAgent);

        for (size_t k = 0; k < c.descs; k++) {
            nixlMetaDesc d;
            d.addr = reinterpret_cast<uintptr_t>(src() + k * c.descSize);
            d.len = c.descSize;
            d.devId = 0;
            d.metadataP = localMd_;
            srcDescs_.addDesc(d);
            d.addr = reinterpret_cast<uintptr_t>(dst() + k * c.descSize);
            d.metadataP = remoteMd_;
            dstDescs_.addDesc(d);
        }
    }

    fixture(const fixture &) = delete;
    fixture &
    operator=(const fixture &) = delete;

    ~fixture() {
        engine_->unloadMD(remoteMd_);
        engine_->deregisterMem(localMd_);
    }

    // Returns 0 on success. A failed case leaves its handle unreleased, since its writes may
    // still be in flight.
    int
    run(const vector<bool> &notif_per_post) {
        cout << "--- " << c_.name << endl;
        nixl_opt_b_args_t opt;
        opt.hasNotif = false;
        nixlBackendReqH *handle = nullptr;
        if (engine_->prepXfer(NIXL_WRITE, srcDescs_, dstDescs_, kAgent, handle, &opt) !=
            NIXL_SUCCESS) {
            return fail("prepXfer failed");
        }
        for (size_t p = 0; p < notif_per_post.size(); p++) {
            opt.hasNotif = notif_per_post[p];
            opt.notifMsg = opt.hasNotif ? string("notif-") + c_.name + "-" + to_string(p) : "";
            if (postAndCheck(p, handle, opt) != 0) {
                return 1;
            }
        }
        engine_->releaseReqH(handle);
        cout << "PASS " << c_.name << endl;
        return 0;
    }

private:
    uint8_t *
    src() {
        return buf_.data();
    }

    uint8_t *
    dst() {
        return buf_.data() + total_;
    }

    int
    postAndCheck(size_t p, nixlBackendReqH *handle, const nixl_opt_b_args_t &opt) {
        const string post = "post " + to_string(p) + ": ";
        const auto pattern = static_cast<uint8_t>(0x11 + p);
        memset(src(), pattern, total_);
        memset(dst(), 0, total_);

        mock_loopback_arm(-1, 0);
        nixl_status_t status =
            engine_->postXfer(NIXL_WRITE, srcDescs_, dstDescs_, kAgent, handle, &opt);
        const auto deadline = steady_clock::now() + kDeadline;
        while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
            this_thread::yield();
            status = engine_->checkXfer(handle);
        }
        if (status != NIXL_SUCCESS) {
            return fail(post + "transfer ended with status " + to_string(status));
        }
        for (size_t i = 0; i < total_; i++) {
            if (dst()[i] != pattern) {
                return fail(post + "destination data mismatch at byte " + to_string(i));
            }
        }

        // getNotifs progresses the rails when the progress thread is off. Once every CQ has
        // settled, every completion and message of this post has been processed.
        notif_list_t notifs;
        while (!mock_loopback_settled() && steady_clock::now() < deadline) {
            engine_->getNotifs(notifs);
            this_thread::sleep_for(milliseconds(1));
        }
        if (!mock_loopback_settled()) {
            return fail(post + "completion queues did not drain");
        }
        engine_->getNotifs(notifs);

        long with_cq_data = 0;
        long without_cq_data = 0;
        {
            auto &ms = mock_loopback::state();
            const lock_guard<mutex> lock(ms.mutex);
            with_cq_data = ms.writes_seen;
            without_cq_data = ms.writes_without_cq_data;
        }
        const long writes = with_cq_data + without_cq_data;
        const long descs = static_cast<long>(c_.descs);
        const size_t pending = nixlLibfabricEngineTestPeer::pendingNotifications(*engine_);
        cout << "post=" << p << " notif=" << opt.hasNotif << " writes_with_cq_data=" << with_cq_data
             << " writes_without_cq_data=" << without_cq_data << " notifs=" << notifs.size()
             << " pending_notifications=" << pending << endl;

        if (c_.striped ? writes <= descs : writes != descs) {
            return fail(post + to_string(writes) + " writes for " + to_string(descs) +
                        " descriptors");
        }
        if (opt.hasNotif) {
            if (without_cq_data != 0) {
                return fail(post + to_string(without_cq_data) +
                            " writes without FI_REMOTE_CQ_DATA in a WRITE with a notification");
            }
            if (notifs.size() != 1 || notifs[0].first != kAgent ||
                notifs[0].second != opt.notifMsg) {
                return fail(post + "notification not delivered exactly once");
            }
        } else {
            if (with_cq_data != 0) {
                return fail(post + to_string(with_cq_data) +
                            " writes with FI_REMOTE_CQ_DATA in a WRITE without a notification");
            }
            if (!notifs.empty()) {
                return fail(post + "a WRITE without a notification delivered one");
            }
        }
        if (pending != 0) {
            return fail(post + to_string(pending) + " pending notification(s) left on the target");
        }
        return 0;
    }

    int
    fail(const string &why) const {
        cerr << "FAIL " << c_.name << ": " << why << endl;
        return 1;
    }

    const testCase c_;
    const size_t total_;
    nixl_b_params_t params_;
    vector<uint8_t> buf_;
    unique_ptr<nixlLibfabricEngine> engine_;
    nixlBackendMD *localMd_ = nullptr;
    nixlBackendMD *remoteMd_ = nullptr;
    nixl_meta_dlist_t srcDescs_{DRAM_SEG};
    nixl_meta_dlist_t dstDescs_{DRAM_SEG};
};

} // namespace

int
main() {
    mock_loopback_install();

    // DRAM registers on several rails, so a descriptor at the striping threshold is split into
    // one write per rail. With the progress thread on, every write is posted by drainPostQueue;
    // with it off, unstriped writes go through postWriteBatch and striped ones through postWrite.
    constexpr size_t striped_size = NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD;
    const testCase cases[] = {
        {"pt_on", true, 64, 4096, false},
        {"pt_on_striped", true, 2, striped_size, true},
        {"pt_off", false, 64, 4096, false},
        {"pt_off_striped", false, 2, striped_size, true},
    };
    const vector<bool> notif_per_post = {false, true, false};

    int failures = 0;
    for (const auto &c : cases) {
        fixture f(c);
        failures += f.run(notif_per_post);
    }
    if (failures != 0) {
        cerr << failures << " case(s) failed" << endl;
        return 1;
    }
    cout << "libfabric_notif_free_write_test OK" << endl;
    return 0;
}
