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

// Without a progress thread, a direct post that gets -FI_EAGAIN progresses the other rails on
// every NIXL_LIBFABRIC_RETRY_ALL_RAILS_INTERVAL-th retry, because clearing the EAGAIN can need
// another rail's progress. A CQ error found on another rail then belongs to another transfer:
// the owning request's callback takes it, and it must not fail the post that happened to read it.
//
// On a mocked loopback fabric (libfabric_mock_loopback.h), transfer A's write fails and its CQ
// error is held back. Transfer B's write, on another rail, releases that error onto A's rail and
// gets -FI_EAGAIN often enough for its retries to progress A's rail. B must still complete
// successfully, and A must still report its error.

#include <chrono>
#include <cstdint>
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
static const string kAgent("RetryForeignErrorAgent");
static const seconds kDeadline(10);
static const size_t kLen = 4096; // below the striping threshold: one write on one rail
// Enough -FI_EAGAIN for B's retries to reach the retry that also progresses the other rails
static const long kEagainWrites = 3 * NIXL_LIBFABRIC_RETRY_ALL_RAILS_INTERVAL;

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

static int
fail(const string &why) {
    cerr << "libfabric_retry_foreign_error_test FAIL: " << why << endl;
    return 1;
}

static void
addSpan(nixl_meta_dlist_t &list, uint8_t *addr, nixlBackendMD *md) {
    nixlMetaDesc d;
    d.addr = reinterpret_cast<uintptr_t>(addr);
    d.len = kLen;
    d.devId = 0;
    d.metadataP = md;
    list.addDesc(d);
}

int
main() {
    mock_loopback_install();

    nixl_b_params_t params;
    nixlBackendInitParams init;
    init.localAgent = kAgent;
    init.type = "LIBFABRIC";
    init.customParams = &params;
    init.enableProgTh = false;
    auto engine = make_unique<nixlLibfabricEngine>(&init);
    nixl_exit_on_failure(!engine->getInitErr(), "Failed to initialize engine", kAgent);

    // [src A | src B | dst A | dst B] in one registration
    vector<uint8_t> buf(4 * kLen, 0);
    uint8_t *src_a = buf.data(), *src_b = src_a + kLen, *dst_a = src_b + kLen,
            *dst_b = dst_a + kLen;
    memset(src_a, 0xa1, kLen);
    memset(src_b, 0xb2, kLen);
    nixlBlobDesc reg;
    reg.addr = reinterpret_cast<uintptr_t>(buf.data());
    reg.len = buf.size();
    reg.devId = 0;
    nixlBackendMD *local_md = nullptr, *remote_md = nullptr;
    nixl_exit_on_failure(
        engine->registerMem(reg, DRAM_SEG, local_md) == NIXL_SUCCESS, "registerMem failed", kAgent);
    nixl_exit_on_failure(
        engine->loadLocalMD(local_md, remote_md) == NIXL_SUCCESS, "loadLocalMD failed", kAgent);

    nixl_meta_dlist_t a_src(DRAM_SEG), a_dst(DRAM_SEG), b_src(DRAM_SEG), b_dst(DRAM_SEG);
    addSpan(a_src, src_a, local_md);
    addSpan(a_dst, dst_a, remote_md);
    addSpan(b_src, src_b, local_md);
    addSpan(b_dst, dst_b, remote_md);
    nixl_opt_b_args_t opt;
    nixlBackendReqH *a = nullptr, *b = nullptr;
    nixl_exit_on_failure(engine->prepXfer(NIXL_WRITE, a_src, a_dst, kAgent, a, &opt) ==
                             NIXL_SUCCESS,
                         "prepXfer A failed",
                         kAgent);
    nixl_exit_on_failure(engine->prepXfer(NIXL_WRITE, b_src, b_dst, kAgent, b, &opt) ==
                             NIXL_SUCCESS,
                         "prepXfer B failed",
                         kAgent);

    // A's only write fails, and its error waits until B's write arrives on another rail
    mock_loopback_arm_foreign_error(0, kEagainWrites);
    const nixl_status_t post_a = engine->postXfer(NIXL_WRITE, a_src, a_dst, kAgent, a, &opt);
    if (post_a != NIXL_IN_PROG && post_a != NIXL_SUCCESS) {
        return fail("postXfer A returned " + to_string(post_a));
    }

    const nixl_status_t post_b = engine->postXfer(NIXL_WRITE, b_src, b_dst, kAgent, b, &opt);
    bool released = false;
    long eagains = 0;
    mock_loopback_foreign_error_stats(released, eagains);
    cout << "postXfer A=" << post_a << " postXfer B=" << post_b
         << " A's error released by B's write=" << released << " EAGAIN returned=" << eagains
         << endl;
    // B's retries reached the one that also progresses the other rails, where A's error waits
    if (!released || eagains < NIXL_LIBFABRIC_RETRY_ALL_RAILS_INTERVAL) {
        return fail("B's write was not on another rail or did not retry; nothing was tested");
    }
    if (post_b != NIXL_IN_PROG && post_b != NIXL_SUCCESS) {
        return fail("postXfer B returned " + to_string(post_b) +
                    ": another transfer's CQ error, read while B retried, failed B's post");
    }

    nixl_status_t status_b = post_b;
    const auto deadline = steady_clock::now() + kDeadline;
    while (status_b == NIXL_IN_PROG && steady_clock::now() < deadline) {
        status_b = engine->checkXfer(b);
    }
    if (status_b != NIXL_SUCCESS) {
        return fail("transfer B ended with " + to_string(status_b));
    }
    for (size_t i = 0; i < kLen; i++) {
        if (dst_b[i] != 0xb2) {
            return fail("transfer B's data did not land");
        }
    }

    nixl_status_t status_a = engine->checkXfer(a);
    while (status_a == NIXL_IN_PROG && steady_clock::now() < deadline) {
        status_a = engine->checkXfer(a);
    }
    if (status_a != NIXL_ERR_BACKEND) {
        return fail("transfer A ended with " + to_string(status_a) +
                    " instead of reporting its CQ error");
    }

    engine->releaseReqH(a);
    engine->releaseReqH(b);
    engine->unloadMD(remote_md);
    engine->deregisterMem(local_md);
    engine.reset();
    cout << "libfabric_retry_foreign_error_test OK: B completed, A reported its own error" << endl;
    return 0;
}
