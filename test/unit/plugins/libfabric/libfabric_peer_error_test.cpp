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

// A transfer to peer B fails while a transfer to the healthy peer A is in flight. The transfer to A
// must succeed, and the transfer to B must return its error, also when B is gone by then.

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static constexpr size_t kBlock = 1 << 20;
static constexpr int kBlocksA = 64;
static constexpr int kBlocksB = 8;

static unique_ptr<nixlLibfabricEngine>
createEngine(const string &name, bool progress_thread) {
    nixlBackendInitParams init;
    nixl_b_params_t custom_params;

    init.enableProgTh = progress_thread;
    init.pthrDelay = 100;
    init.localAgent = name;
    init.customParams = &custom_params;
    init.type = "LIBFABRIC";

    auto engine = make_unique<nixlLibfabricEngine>(&init);
    nixl_exit_on_failure(!engine->getInitErr(), "Failed to initialize engine " + name);
    return engine;
}

// A peer with the progress thread on, connected to the initiator, and one registered buffer.
struct Peer {
    Peer(nixlLibfabricEngine &initiator, const string &peer_name, char fill, int blocks)
        : name(peer_name),
          engine(createEngine(peer_name, true)),
          buf(blocks * kBlock, fill) {
        string conn, initiator_conn;
        nixl_exit_on_failure(engine->getConnInfo(conn), "getConnInfo failed", name);
        nixl_exit_on_failure(initiator.getConnInfo(initiator_conn), "getConnInfo failed", name);
        nixl_exit_on_failure(
            initiator.loadRemoteConnInfo(name, conn), "loadRemoteConnInfo failed", name);
        nixl_exit_on_failure(engine->loadRemoteConnInfo("initiator", initiator_conn),
                             "loadRemoteConnInfo failed",
                             name);
        nixl_exit_on_failure(initiator.connect(name), "connect failed", name);

        nixlBlobDesc desc;
        desc.addr = reinterpret_cast<uintptr_t>(buf.data());
        desc.len = buf.size();
        desc.devId = 0;
        nixl_exit_on_failure(engine->registerMem(desc, DRAM_SEG, md), "registerMem failed", name);
        nixl_exit_on_failure(
            engine->getPublicData(md, desc.metaInfo), "getPublicData failed", name);
        nixl_exit_on_failure(
            initiator.loadRemoteMD(desc, DRAM_SEG, name, remote_md), "loadRemoteMD failed", name);
    }

    const string name;
    unique_ptr<nixlLibfabricEngine> engine;
    vector<char> buf;
    nixlBackendMD *md = nullptr;
    nixlBackendMD *remote_md = nullptr; // md as the initiator loaded it
};

// Posts a transfer between the start of local and the whole buffer of peer.
static nixl_status_t
post(nixlLibfabricEngine &initiator,
     nixl_xfer_op_t op,
     vector<char> &local,
     nixlBackendMD *local_md,
     Peer &peer,
     nixlBackendReqH *&handle) {
    nixl_meta_dlist_t local_descs(DRAM_SEG), remote_descs(DRAM_SEG);
    for (size_t offset = 0; offset < peer.buf.size(); offset += kBlock) {
        nixlMetaDesc desc;
        desc.len = kBlock;
        desc.devId = 0;
        desc.addr = reinterpret_cast<uintptr_t>(local.data() + offset);
        desc.metadataP = local_md;
        local_descs.addDesc(desc);
        desc.addr = reinterpret_cast<uintptr_t>(peer.buf.data() + offset);
        desc.metadataP = peer.remote_md;
        remote_descs.addDesc(desc);
    }
    nixl_opt_b_args_t opt;
    opt.hasNotif = op == NIXL_WRITE;
    opt.notifMsg = "written";
    nixl_exit_on_failure(initiator.prepXfer(op, local_descs, remote_descs, peer.name, handle, &opt),
                         "prepXfer failed",
                         peer.name);
    return initiator.postXfer(op, local_descs, remote_descs, peer.name, handle, &opt);
}

static nixl_status_t
waitForXfer(nixlLibfabricEngine &initiator, nixlBackendReqH *handle, nixl_status_t status) {
    const auto deadline = steady_clock::now() + seconds(20);
    while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
        status = initiator.checkXfer(handle);
    }
    return status;
}

// Peer B drops its registration after the initiator has loaded it, so the transfer to B can only
// fail. With b_goes_away, B is also destroyed before the initiator learns about the failure.
static void
runTest(nixl_xfer_op_t op_b, bool b_goes_away) {
    const string test =
        string(op_b == NIXL_READ ? "READ from B" : "WRITE to B with a notification") +
        (b_goes_away ? ", B goes away" : "");

    // The initiator progresses its rails from postXfer and checkXfer.
    auto initiator = createEngine("initiator", false);
    Peer a(*initiator, "peerA", 'a', kBlocksA);
    Peer b(*initiator, "peerB", 'b', kBlocksB);
    vector<char> local(a.buf.size(), 0), local_b(b.buf.size(), 0);
    nixlBackendMD *local_md = nullptr, *local_b_md = nullptr;
    for (auto [buf, md] : {pair(&local, &local_md), pair(&local_b, &local_b_md)}) {
        nixlBlobDesc desc;
        desc.addr = reinterpret_cast<uintptr_t>(buf->data());
        desc.len = buf->size();
        desc.devId = 0;
        nixl_exit_on_failure(initiator->registerMem(desc, DRAM_SEG, *md), "registerMem failed");
    }
    nixl_exit_on_failure(b.engine->deregisterMem(b.md), "deregisterMem failed", b.name);

    // The requests fail after the post, so checkXfer reports the error, not postXfer.
    nixlBackendReqH *to_b = nullptr;
    const nixl_status_t post_b = post(*initiator, op_b, local_b, local_b_md, b, to_b);
    nixl_exit_on_failure(post_b == NIXL_IN_PROG,
                         test + ": posting the transfer to B returned " + to_string(post_b));
    if (b_goes_away) {
        b.engine.reset();
    }

    // Until the transfer to B has failed, only calls for the READ from A progress the rails, so
    // they are the calls that read B's errors.
    nixlBackendReqH *from_a = nullptr;
    nixl_status_t status_a = post(*initiator, NIXL_READ, local, local_md, a, from_a);
    const auto *failing = static_cast<nixlLibfabricBackendH *>(to_b);
    const auto deadline = steady_clock::now() + seconds(20);
    while (status_a >= NIXL_SUCCESS && !failing->is_completed()) {
        nixl_exit_on_failure(steady_clock::now() < deadline,
                             test + ": the transfer to B did not fail");
        status_a = initiator->checkXfer(from_a);
    }
    status_a = waitForXfer(*initiator, from_a, status_a);
    nixl_exit_on_failure(status_a == NIXL_SUCCESS,
                         test + ": the READ from A ended with " + to_string(status_a));
    nixl_exit_on_failure(local == a.buf, test + ": the READ from A left data unwritten");

    const nixl_status_t status_b = waitForXfer(*initiator, to_b, NIXL_IN_PROG);
    nixl_exit_on_failure(status_b == NIXL_ERR_BACKEND,
                         test + ": the transfer to B ended with " + to_string(status_b));
    cout << "OK " << test << endl;

    initiator->releaseReqH(from_a);
    initiator->releaseReqH(to_b);
    initiator->unloadMD(a.remote_md);
    initiator->unloadMD(b.remote_md);
    initiator->deregisterMem(local_md);
    initiator->deregisterMem(local_b_md);
    a.engine->deregisterMem(a.md);
}

int
main() {
    // On tcp, a transfer to a dropped registration fails, and a send to a peer that is gone keeps
    // returning -FI_EAGAIN.
    setenv("FI_PROVIDER", "tcp", 1);
    alarm(120); // ends the test if a call never returns

    runTest(NIXL_READ, false);
    runTest(NIXL_WRITE, true);
    cout << "libfabric_peer_error_test OK" << endl;
    return 0;
}
