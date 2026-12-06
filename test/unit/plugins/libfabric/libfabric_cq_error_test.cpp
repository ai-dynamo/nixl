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

// Regression test: without the progress thread, a CQ error of a transfer to one
// peer must not be returned as the status of a transfer to another peer.

#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static constexpr size_t kBlock = 1 << 20;
static constexpr int kBlocks = 64;

static nixlLibfabricEngine *
createEngine(const string &name, bool progress_thread) {
    nixlBackendInitParams init;
    nixl_b_params_t custom_params;

    init.enableProgTh = progress_thread;
    init.pthrDelay = 100;
    init.localAgent = name;
    init.customParams = &custom_params;
    init.type = "LIBFABRIC";

    auto *engine = new nixlLibfabricEngine(&init);
    nixl_exit_on_failure(!engine->getInitErr(), "Failed to initialize engine " + name);
    return engine;
}

static void
connectPeers(nixlLibfabricEngine *a,
             const string &name_a,
             nixlLibfabricEngine *b,
             const string &name_b) {
    string conn_a, conn_b;
    nixl_exit_on_failure(a->getConnInfo(conn_a) == NIXL_SUCCESS, "getConnInfo failed");
    nixl_exit_on_failure(b->getConnInfo(conn_b) == NIXL_SUCCESS, "getConnInfo failed");
    nixl_exit_on_failure(a->loadRemoteConnInfo(name_b, conn_b) == NIXL_SUCCESS,
                         "loadRemoteConnInfo failed");
    nixl_exit_on_failure(b->loadRemoteConnInfo(name_a, conn_a) == NIXL_SUCCESS,
                         "loadRemoteConnInfo failed");
    nixl_exit_on_failure(a->connect(name_b) == NIXL_SUCCESS, "connect failed");
}

static nixlBackendMD *
registerBuffer(nixlLibfabricEngine *engine, vector<char> &buf) {
    nixlBlobDesc desc;
    desc.addr = reinterpret_cast<uintptr_t>(buf.data());
    desc.len = buf.size();
    desc.devId = 0;
    nixlBackendMD *md = nullptr;
    nixl_exit_on_failure(engine->registerMem(desc, DRAM_SEG, md) == NIXL_SUCCESS,
                         "registerMem failed");
    return md;
}

static nixlBackendMD *
loadRemoteBuffer(nixlLibfabricEngine *local,
                 nixlLibfabricEngine *remote,
                 const string &remote_name,
                 nixlBackendMD *remote_md,
                 vector<char> &remote_buf) {
    nixlBlobDesc info;
    info.addr = reinterpret_cast<uintptr_t>(remote_buf.data());
    info.len = remote_buf.size();
    info.devId = 0;
    nixl_exit_on_failure(remote->getPublicData(remote_md, info.metaInfo) == NIXL_SUCCESS,
                         "getPublicData failed");
    nixlBackendMD *rmd = nullptr;
    nixl_exit_on_failure(local->loadRemoteMD(info, DRAM_SEG, remote_name, rmd) == NIXL_SUCCESS,
                         "loadRemoteMD failed");
    return rmd;
}

// Posts a READ of count blocks from remote into local and returns the status of postXfer.
static nixl_status_t
postRead(nixlLibfabricEngine *engine,
         const string &remote_name,
         char *local,
         nixlBackendMD *local_md,
         char *remote,
         nixlBackendMD *remote_md,
         int count,
         nixlBackendReqH *&handle) {
    nixl_meta_dlist_t local_descs(DRAM_SEG), remote_descs(DRAM_SEG);
    for (int i = 0; i < count; ++i) {
        nixlMetaDesc desc;
        desc.len = kBlock;
        desc.devId = 0;
        desc.addr = reinterpret_cast<uintptr_t>(local + i * kBlock);
        desc.metadataP = local_md;
        local_descs.addDesc(desc);
        desc.addr = reinterpret_cast<uintptr_t>(remote + i * kBlock);
        desc.metadataP = remote_md;
        remote_descs.addDesc(desc);
    }
    nixl_exit_on_failure(
        engine->prepXfer(NIXL_READ, local_descs, remote_descs, remote_name, handle) == NIXL_SUCCESS,
        "prepXfer failed");
    return engine->postXfer(NIXL_READ, local_descs, remote_descs, remote_name, handle);
}

static nixl_status_t
waitForXfer(nixlLibfabricEngine *engine, nixlBackendReqH *handle, nixl_status_t status) {
    const auto deadline = steady_clock::now() + seconds(20);
    while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
        status = engine->checkXfer(handle);
    }
    return status;
}

int
main() {
    // The initiator progresses its rails from postXfer and checkXfer; the peers use the
    // progress thread.
    auto *initiator = createEngine("initiator", false);
    auto *peer_a = createEngine("peerA", true);
    auto *peer_b = createEngine("peerB", true);
    connectPeers(initiator, "initiator", peer_a, "peerA");
    connectPeers(initiator, "initiator", peer_b, "peerB");

    vector<char> local(2 * kBlocks * kBlock, 0), buf_a(kBlocks * kBlock, 'a'),
        buf_b(kBlocks * kBlock, 'b');
    nixlBackendMD *local_md = registerBuffer(initiator, local);
    nixlBackendMD *md_a = registerBuffer(peer_a, buf_a);
    nixlBackendMD *md_b = registerBuffer(peer_b, buf_b);
    nixlBackendMD *remote_a = loadRemoteBuffer(initiator, peer_a, "peerA", md_a, buf_a);
    nixlBackendMD *remote_b = loadRemoteBuffer(initiator, peer_b, "peerB", md_b, buf_b);

    // B drops its registration after the initiator has loaded it, so a READ from B can only
    // fail, and its errors arrive in the initiator's CQ while B stays up.
    nixl_exit_on_failure(peer_b->deregisterMem(md_b) == NIXL_SUCCESS, "deregisterMem(B) failed");
    nixlBackendReqH *from_b = nullptr;
    const nixl_status_t post_b = postRead(initiator,
                                          "peerB",
                                          local.data() + kBlocks * kBlock,
                                          local_md,
                                          buf_b.data(),
                                          remote_b,
                                          8,
                                          from_b);
    // postXfer must not report a READ whose requests failed as done; checkXfer reports it.
    nixl_exit_on_failure(post_b == NIXL_IN_PROG,
                         "postXfer of the READ from peerB returned " + to_string(post_b));
    const auto *failing = static_cast<nixlLibfabricBackendH *>(from_b);

    nixlBackendReqH *from_a = nullptr;
    nixl_status_t status_a = postRead(
        initiator, "peerA", local.data(), local_md, buf_a.data(), remote_a, kBlocks, from_a);
    nixl_exit_on_failure(status_a >= NIXL_SUCCESS,
                         "postXfer of the READ from the healthy peerA returned " +
                             to_string(status_a));

    // Until the READ from B has failed, only calls for the READ from A progress the rails, so
    // they are the calls that read B's error entries.
    const auto deadline = steady_clock::now() + seconds(20);
    while (!(failing->is_completed() && failing->get_error_status() != NIXL_SUCCESS)) {
        nixl_exit_on_failure(steady_clock::now() < deadline, "READ from peerB did not fail");
        status_a = initiator->checkXfer(from_a);
        nixl_exit_on_failure(status_a >= NIXL_SUCCESS,
                             "checkXfer of the READ from the healthy peerA returned " +
                                 to_string(status_a));
    }

    status_a = waitForXfer(initiator, from_a, status_a);
    nixl_exit_on_failure(status_a == NIXL_SUCCESS,
                         "READ from the healthy peerA ended with " + to_string(status_a));
    for (int i = 0; i < kBlocks; ++i) {
        nixl_exit_on_failure(local[i * kBlock] == 'a', "READ from peerA left a block unwritten");
    }

    const nixl_status_t status_b = initiator->checkXfer(from_b);
    nixl_exit_on_failure(status_b < 0, "READ from peerB ended with " + to_string(status_b));
    cout << "libfabric_cq_error_test OK: READ from peerA " << status_a << ", from peerB "
         << status_b << endl;

    initiator->releaseReqH(from_a);
    initiator->releaseReqH(from_b);
    initiator->unloadMD(remote_a);
    initiator->unloadMD(remote_b);
    initiator->deregisterMem(local_md);
    peer_a->deregisterMem(md_a);
    initiator->disconnect("peerA");
    initiator->disconnect("peerB");
    peer_a->disconnect("initiator");
    peer_b->disconnect("initiator");
    delete peer_b;
    delete peer_a;
    delete initiator;
    return 0;
}
