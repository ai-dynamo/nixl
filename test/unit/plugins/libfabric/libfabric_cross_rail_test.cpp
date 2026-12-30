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

// Regression test: same-agent (loopback) transfers between registrations on different rails
// (ai-dynamo/nixl#2696). With shm on, a same-host write from one rail's endpoint to another's
// gets -FI_EAGAIN until the target endpoint answers shm's connection request, which only that
// endpoint's progress does. Retry loops that progress only the posting rail never get there:
// drainPostQueue() with a progress thread, postWrite(), postWriteBatch() and postRead() without
// one.
//
// Needs real completion tracking for same-agent transfers (libfabric_same_agent_test): without
// it, these transfers reported done at post time and the stuck posts went unnoticed.
//
// Everything runs twice: with a progress thread (posts are queued and posted by that thread)
// and without one (postXfer posts directly on the caller's thread).
//
// The engine limits each DRAM registration to one rail (max_bw_per_dram_seg), so the layout
// is fixed: section 1 keeps src and dst in one registration and so on one rail; sections 2
// and 3 register them separately, and the transfers cross from one EFA device to another on
// this host exactly when the two registrations got different rails. The rail policy can still
// put a registration on several rails (it falls back to all rails for a buffer on a NUMA node
// without NICs); the sections then classify themselves by their actual (initiator rail, target
// rail) pairs, as postXfer() forms them. Sections 2 and 3 are skipped only when no transfer
// crosses rails, and if that leaves no cross-rail section at all (e.g. a single NIC), the test
// exits 77 (skipped).
//
// With shm on, libfabric 2.5 to 2.7 segfault in shm progress on a cross-rail READ within one
// process; libfabric 2.8 fixes it (ofiwg/libfabric 7549ff0ec, "prov/shm: Map same-process peers
// to endpoints in smr_map_to_region"). On those versions with shm on, the test skips only the
// cross-rail READs: section 1 and the cross-rail WRITEs, which the EAGAIN deadlock affects, still
// run. With shm off, or on libfabric 2.8 or later, everything runs.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <rdma/fabric.h>

#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

// Generous for one loopback transfer; a transfer that hangs fails here, not at the
// meson test timeout.
static const seconds kMaxXferWait(10);

// Without a progress thread a stuck post hangs inside postXfer(), where kMaxXferWait never runs.
// The watchdog fails the test with the name of the transfer that stopped making progress.
static const seconds kWatchdogLimit(30);
static mutex g_step_mutex;
static string g_step = "startup";
static atomic<uint64_t> g_step_count{0};

static void
markStep(const string &what) {
    lock_guard<mutex> lock(g_step_mutex);
    g_step = what;
    ++g_step_count;
}

static void
startWatchdog() {
    thread([] {
        uint64_t last = g_step_count.load();
        auto since = steady_clock::now();
        while (true) {
            this_thread::sleep_for(seconds(1));
            const uint64_t now_count = g_step_count.load();
            if (now_count != last) {
                last = now_count;
                since = steady_clock::now();
            } else if (steady_clock::now() - since > kWatchdogLimit) {
                lock_guard<mutex> lock(g_step_mutex);
                cerr << "libfabric_cross_rail_test FAIL: no progress for " << kWatchdogLimit.count()
                     << " s, stuck in: " << g_step << endl;
                _Exit(1);
            }
        }
    }).detach();
}

static nixlLibfabricEngine *
createEngine(const string &name, bool progress_thread) {
    nixlBackendInitParams init;
    nixl_b_params_t custom_params;
    // One rail per DRAM registration: a limit below one NIC's speed is raised to one NIC.
    custom_params["max_bw_per_dram_seg"] = "1";

    init.enableProgTh = progress_thread;
    init.pthrDelay = 100;
    init.localAgent = name;
    init.customParams = &custom_params;
    init.type = "LIBFABRIC";

    auto *engine = new nixlLibfabricEngine(&init);
    nixl_exit_on_failure(!engine->getInitErr(), "Failed to initialize engine " + name);
    return engine;
}

// A DRAM buffer registered with the engine, plus the metadata used to target it as
// the "remote" side of a same-agent transfer.
struct SelfBuffer {
    vector<uint8_t> data;
    nixlBackendMD *local_md = nullptr;
    nixlBackendMD *remote_md = nullptr;

    SelfBuffer(nixlLibfabricEngine *engine, size_t len) : data(len) {
        nixlBlobDesc desc(reinterpret_cast<uintptr_t>(data.data()), len, 0, nixl_blob_t());
        nixl_exit_on_failure(engine->registerMem(desc, DRAM_SEG, local_md) == NIXL_SUCCESS,
                             "registerMem failed");
        nixl_exit_on_failure(engine->loadLocalMD(local_md, remote_md) == NIXL_SUCCESS,
                             "loadLocalMD failed");
    }

    void
    release(nixlLibfabricEngine *engine) {
        engine->unloadMD(remote_md);
        engine->deregisterMem(local_md);
    }
};

// A contiguous range inside a SelfBuffer: what a transfer copies from or into.
struct Span {
    SelfBuffer *buf;
    size_t offset;

    uint8_t *
    ptr() const {
        return buf->data.data() + offset;
    }
};

// Number of cross-rail sections that ran; the test exits 77 (skipped) if none did.
static int g_cross_rail_sections = 0;

// Why cross-rail READs are skipped (shm on and libfabric older than 2.8), or empty if they run
static string g_cross_rail_read_skip;

using RailPair = pair<size_t, size_t>; // (initiator rail, target rail)

// The (initiator rail, target rail) pairs that transfers from `initiator` into `target` can
// use, as postXfer() forms them. All transfers in this test are at least 1 MiB, above the
// striping threshold: over several initiator rails, stripe i goes from the i-th initiator rail
// to the (i mod n)-th rail the target exposes; from one initiator rail, a transfer goes to one
// of the target's rails in round-robin order, so every target rail is a possible pair.
static vector<RailPair>
railPairs(const SelfBuffer &initiator, const SelfBuffer &target) {
    const vector<size_t> &init_rails =
        static_cast<const nixlLibfabricPrivateMetadata *>(initiator.local_md)->getSelectedRails();
    const vector<size_t> &target_rails =
        static_cast<const nixlLibfabricPublicMetadata *>(target.remote_md)
            ->getRemoteSelectedEndpoints();
    nixl_exit_on_failure(!init_rails.empty() && !target_rails.empty(), "registration has no rails");
    vector<RailPair> pairs;
    if (init_rails.size() > 1) {
        for (size_t i = 0; i < init_rails.size(); ++i) {
            pairs.emplace_back(init_rails[i], target_rails[i % target_rails.size()]);
        }
    } else {
        for (size_t target_rail : target_rails) {
            pairs.emplace_back(init_rails[0], target_rail);
        }
    }
    return pairs;
}

// Pairs of a section's WRITEs (src -> dst) and READs (dst initiates, from src)
static vector<RailPair>
sectionPairs(const SelfBuffer &src, const SelfBuffer &dst) {
    vector<RailPair> pairs = railPairs(src, dst), reads = railPairs(dst, src);
    pairs.insert(pairs.end(), reads.begin(), reads.end());
    return pairs;
}

static bool
anyCrossesRails(const vector<RailPair> &pairs) {
    for (const auto &[from, to] : pairs) {
        if (from != to) {
            return true;
        }
    }
    return false;
}

static string
pairList(const vector<RailPair> &pairs) {
    string out;
    for (const auto &[from, to] : pairs) {
        out += (out.empty() ? "" : ", ") + to_string(from) + "->" + to_string(to);
    }
    return out;
}

static void
printSkip(const string &mode, const string &section, const string &reason) {
    cout << "libfabric_cross_rail_test SKIP [" << mode << "]: " << section << ": " << reason
         << endl;
}

// Section 1 keeps src and dst in one registration: on its one rail, every transfer stays on
// that rail. It runs either way, and reports which it was.
static void
reportSection1(const SelfBuffer &buf, const string &mode) {
    const vector<RailPair> pairs = sectionPairs(buf, buf);
    cout << "libfabric_cross_rail_test [" << mode << "]: section 1: rail pairs " << pairList(pairs)
         << (anyCrossesRails(pairs) ? " (crosses rails)" : " (same-rail)") << endl;
}

// Sections 2 and 3 exist to test transfers that cross rails. Returns whether any of the
// section's transfers does; if none does (e.g. a single-NIC host), the section is skipped.
static bool
checkCrossRail(const SelfBuffer &src,
               const SelfBuffer &dst,
               const string &mode,
               const string &section) {
    const vector<RailPair> pairs = sectionPairs(src, dst);
    if (!anyCrossesRails(pairs)) {
        printSkip(mode,
                  section,
                  "no transfer crosses rails (rail pairs " + pairList(pairs) +
                      "), so this host does not exercise cross-rail transfers");
        return false;
    }
    cout << "libfabric_cross_rail_test [" << mode << "]: " << section << ": rail pairs "
         << pairList(pairs) << " (cross-rail)" << endl;
    ++g_cross_rail_sections;
    return true;
}

// Every byte equals the first and the first is `value`. memcmp of the buffer against itself
// shifted by one keeps this fast even in debug builds.
static bool
allBytesAre(const uint8_t *p, size_t len, uint8_t value) {
    return len == 0 || (p[0] == value && memcmp(p, p + 1, len - 1) == 0);
}

// Runs one same-agent transfer that copies src into dst: a WRITE from src to dst, or a
// READ into dst from src, split into `descs` descriptors of len / descs bytes. If `notif`
// is not empty, the transfer carries it as its notification, which must then arrive.
// The handle is released as soon as it reports done, as a caller would, and only then is
// dst checked: done must already mean that every byte landed.
static void
copyToSelf(nixlLibfabricEngine *engine,
           const string &self,
           nixl_xfer_op_t op,
           const Span &src,
           const Span &dst,
           size_t len,
           size_t descs,
           uint8_t pattern,
           const string &notif,
           const string &what) {
    markStep(what);
    const size_t desc_len = len / descs;
    nixl_meta_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (size_t k = 0; k < descs; ++k) {
        const uintptr_t s = reinterpret_cast<uintptr_t>(src.ptr()) + k * desc_len;
        const uintptr_t d = reinterpret_cast<uintptr_t>(dst.ptr()) + k * desc_len;
        if (op == NIXL_WRITE) {
            local.addDesc(nixlMetaDesc(s, desc_len, 0, src.buf->local_md));
            remote.addDesc(nixlMetaDesc(d, desc_len, 0, dst.buf->remote_md));
        } else {
            local.addDesc(nixlMetaDesc(d, desc_len, 0, dst.buf->local_md));
            remote.addDesc(nixlMetaDesc(s, desc_len, 0, src.buf->remote_md));
        }
    }

    nixl_opt_b_args_t opt;
    opt.hasNotif = !notif.empty();
    opt.notifMsg = notif;

    nixlBackendReqH *handle = nullptr;
    nixl_exit_on_failure(engine->prepXfer(op, local, remote, self, handle, &opt) == NIXL_SUCCESS,
                         what + ": prepXfer failed");
    const auto t0 = steady_clock::now();
    nixl_status_t status = engine->postXfer(op, local, remote, self, handle, &opt);
    nixl_exit_on_failure(status == NIXL_SUCCESS || status == NIXL_IN_PROG,
                         what + ": postXfer failed with status " + to_string(status));
    while (status == NIXL_IN_PROG && steady_clock::now() - t0 < kMaxXferWait) {
        status = engine->checkXfer(handle);
    }
    nixl_exit_on_failure(status != NIXL_IN_PROG,
                         what + ": did not complete within " + to_string(kMaxXferWait.count()) +
                             " s (completions of earlier transfers landed on a reused handle, "
                             "or a post is stuck)");
    nixl_exit_on_failure(status == NIXL_SUCCESS,
                         what + ": failed with status " + to_string(status));

    // Release first: if done came early, the requests still in flight complete on a freed
    // handle, and the next transfer's handle may reuse this address.
    nixl_exit_on_failure(engine->releaseReqH(handle) == NIXL_SUCCESS,
                         what + ": releaseReqH failed");
    nixl_exit_on_failure(allBytesAre(dst.ptr(), len, pattern),
                         what + ": reported complete before the data landed");

    if (!notif.empty()) {
        bool got = false;
        while (!got && steady_clock::now() - t0 < kMaxXferWait) {
            notif_list_t notifs;
            engine->getNotifs(notifs);
            for (const auto &[agent, msg] : notifs) {
                got = got || (agent == self && msg == notif);
            }
            if (!got) {
                this_thread::sleep_for(microseconds(100));
            }
        }
        nixl_exit_on_failure(got, what + ": its notification never arrived");
    }
}

static const char *
opName(nixl_xfer_op_t op) {
    return op == NIXL_WRITE ? "WRITE" : "READ";
}

static void
runSections(nixlLibfabricEngine *engine, const string &self, const string &mode) {

    // 1. Same rails: src and dst are the two halves of one registration. Each transfer is
    //    64 descriptors of 1 MiB, so requests are still being posted when the first ones
    //    complete. WRITEs carry a notification, which must arrive.
    {
        const size_t descs = 64, len = descs << 20;
        const int iterations = 20;
        SelfBuffer buf(engine, 2 * len);
        const Span src{&buf, 0}, dst{&buf, len};
        reportSection1(buf, mode);
        for (nixl_xfer_op_t op : {NIXL_WRITE, NIXL_READ}) {
            for (int i = 0; i < iterations; ++i) {
                const auto pattern = static_cast<uint8_t>(i % 250 + 1);
                memset(src.ptr(), pattern, len);
                memset(dst.ptr(), 0, len);
                const string notif = op == NIXL_WRITE ? "same-agent-" + to_string(i) : string();
                copyToSelf(engine,
                           self,
                           op,
                           src,
                           dst,
                           len,
                           descs,
                           pattern,
                           notif,
                           mode + ": same-rail " + opName(op) + " " + to_string(i + 1) + "/" +
                               to_string(iterations));
            }
            cout << "libfabric_cross_rail_test OK [" << mode << "]: " << iterations << " same-rail "
                 << opName(op) << "s of " << descs << " x 1 MiB"
                 << (op == NIXL_WRITE ? ", each with its notification" : "") << endl;
        }
        buf.release(engine);
    }

    // 2. One large transfer between separate registrations: its rail requests take long
    //    enough that a transfer reported complete at post time is caught with the data
    //    still missing.
    {
        const size_t len = 64ull << 20;
        SelfBuffer a(engine, len), b(engine, len);
        const Span src{&a, 0}, dst{&b, 0};
        const bool cross = checkCrossRail(a, b, mode, "section 2");
        for (nixl_xfer_op_t op : {NIXL_WRITE, NIXL_READ}) {
            if (!cross) {
                break;
            }
            if (op == NIXL_READ && !g_cross_rail_read_skip.empty()) {
                printSkip(mode, "section 2 READ", g_cross_rail_read_skip);
                continue;
            }
            memset(src.ptr(), 0xa5, len);
            memset(dst.ptr(), 0x00, len);
            copyToSelf(engine,
                       self,
                       op,
                       src,
                       dst,
                       len,
                       1,
                       0xa5,
                       "",
                       mode + ": separate-registration large " + opName(op));
            cout << "libfabric_cross_rail_test OK [" << mode << "]: separate-registration "
                 << opName(op) << " of " << (len >> 20) << " MiB" << endl;
        }
        b.release(engine);
        a.release(engine);
    }

    // 3. Many back-to-back transfers between separate registrations, each released right
    //    after it completes. Without real completion tracking, a handle is freed while its
    //    requests are still in flight; their completions land on the next handle at the same
    //    address, whose count then never matches and the transfer hangs.
    {
        const size_t len = 4ull << 20;
        const int iterations = 2000;
        SelfBuffer a(engine, len), b(engine, len);
        const Span src{&a, 0}, dst{&b, 0};
        const bool cross = checkCrossRail(a, b, mode, "section 3");
        for (nixl_xfer_op_t op : {NIXL_WRITE, NIXL_READ}) {
            if (!cross) {
                break;
            }
            if (op == NIXL_READ && !g_cross_rail_read_skip.empty()) {
                printSkip(mode, "section 3 READ", g_cross_rail_read_skip);
                continue;
            }
            const auto t0 = steady_clock::now();
            for (int i = 0; i < iterations; ++i) {
                const auto pattern = static_cast<uint8_t>(i % 250 + 1);
                memset(src.ptr(), pattern, len);
                memset(dst.ptr(), 0, len);
                copyToSelf(engine,
                           self,
                           op,
                           src,
                           dst,
                           len,
                           1,
                           pattern,
                           "",
                           mode + ": separate-registration " + opName(op) + " " + to_string(i + 1) +
                               "/" + to_string(iterations));
            }
            cout << "libfabric_cross_rail_test OK [" << mode << "]: " << iterations
                 << " back-to-back separate-registration " << opName(op) << "s of " << (len >> 20)
                 << " MiB in " << duration_cast<milliseconds>(steady_clock::now() - t0).count()
                 << " ms" << endl;
        }
        b.release(engine);
        a.release(engine);
    }
}

// The EFA provider uses shm for same-host peers unless FI_EFA_ENABLE_SHM_TRANSFER is false.
static bool
shmTransferEnabled() {
    const char *env = getenv("FI_EFA_ENABLE_SHM_TRANSFER");
    if (!env) {
        return true;
    }
    string value(env);
    transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(tolower(c));
    });
    return !(value == "0" || value == "false" || value == "no" || value == "off");
}

int
main() {
    const uint32_t version = fi_version();
    if (shmTransferEnabled() && FI_VERSION_LT(version, FI_VERSION(2, 8))) {
        g_cross_rail_read_skip = "shm is on and libfabric is " + to_string(FI_MAJOR(version)) +
            "." + to_string(FI_MINOR(version)) +
            ": 2.5 to 2.7 segfault in shm progress on a cross-rail READ (fixed in 2.8; "
            "FI_EFA_ENABLE_SHM_TRANSFER=0 runs it)";
        cout << "libfabric_cross_rail_test: cross-rail READs skipped, " << g_cross_rail_read_skip
             << endl;
    }
    startWatchdog();
    for (const bool progress_thread : {true, false}) {
        const string mode = progress_thread ? "progress thread" : "no progress thread";
        const string self = progress_thread ? "AgentSelfPT" : "AgentSelfNoPT";
        auto *engine = createEngine(self, progress_thread);
        runSections(engine, self, mode);
        delete engine;
    }
    if (g_cross_rail_sections == 0) {
        cout << "libfabric_cross_rail_test SKIP: no cross-rail section ran on this host" << endl;
        return 77; // meson: skipped
    }
    return 0;
}
