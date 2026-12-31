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

#include "libfabric/libfabric_rail_manager.h"
#include "libfabric/libfabric_common.h"
#include "libfabric_backend.h"
#include "libfabric_mock_loopback.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

size_t g_mock_num_rails = 4;
uint64_t g_mock_mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;
uint64_t g_next_mr_key = 0xBEEF0000ULL;

struct RecordedRmaOp {
    bool is_write = true;
    fid_ep *src_ep = nullptr;
    fi_addr_t dest_addr = FI_ADDR_NOTAVAIL;
    const void *local_addr = nullptr;
    size_t len = 0;
    uint64_t remote_addr = 0;
    uint64_t remote_key = 0;
    uint64_t flags = 0;
};

struct RecorderState {
    std::mutex mutex;
    std::vector<RecordedRmaOp> ops;
    uint64_t offset_mode_remote_base = 0;
    long fail_sync_write_idx = -1;
    long sync_writes_seen = 0;
    std::unordered_set<fid_mr *> live_mrs;
};

RecorderState &
recorder() {
    static RecorderState r;
    return r;
}

void
resetRecorder(uint64_t offset_mode_base = 0, long fail_sync_write_idx = -1) {
    RecorderState &r = recorder();
    const std::lock_guard<std::mutex> lock(r.mutex);
    r.ops.clear();
    r.offset_mode_remote_base = offset_mode_base;
    r.fail_sync_write_idx = fail_sync_write_idx;
    r.sync_writes_seen = 0;
}

std::vector<RecordedRmaOp>
snapshotOps() {
    RecorderState &r = recorder();
    const std::lock_guard<std::mutex> lock(r.mutex);
    return r.ops;
}

static_assert(offsetof(struct fid_mr, fid) == 0,
              "trackingMrClose requires fid to be the first member of fid_mr");

int
trackingMrClose(struct fid *fid) {
    if (fid != nullptr) {
        RecorderState &r = recorder();
        const std::lock_guard<std::mutex> lock(r.mutex);
        r.live_mrs.erase(reinterpret_cast<fid_mr *>(fid));
    }
    return fi_mr_close_stub(fid);
}

fi_ops g_tracking_mr_ops = {
    .close = trackingMrClose,
};

size_t
trackedLiveMrCount() {
    RecorderState &r = recorder();
    const std::lock_guard<std::mutex> lock(r.mutex);
    return r.live_mrs.size();
}

// Mock-stub-only cleanup for abnormal unwind when a transfer was still in flight:
// normal paths call engine.deregisterMem() explicitly before engine teardown, whereas
// calling deregisterMem() after ~nixlLibfabricEngine() would touch a destroyed rail_manager_.
// Under libfabric_mock_stubs.h, fi_mr_close_stub() only frees the standalone fid_mr struct.
void
closeOrphanedLiveMrs() {
    std::vector<fid_mr *> mrs;
    {
        RecorderState &r = recorder();
        const std::lock_guard<std::mutex> lock(r.mutex);
        mrs.assign(r.live_mrs.begin(), r.live_mrs.end());
    }
    for (fid_mr *mr : mrs) {
        fi_close(&mr->fid);
    }
}

int
mrRegattrWithUniqueKey(struct fid *fid,
                       const struct fi_mr_attr *attr,
                       uint64_t flags,
                       struct fid_mr **mr) {
    const int ret = fi_mr_regattr_stub(fid, attr, flags, mr);
    if (ret == 0 && *mr != nullptr) {
        (*mr)->fid.ops = &g_tracking_mr_ops;
        RecorderState &r = recorder();
        const std::lock_guard<std::mutex> lock(r.mutex);
        (*mr)->key = g_next_mr_key++;
        r.live_mrs.insert(*mr);
    }
    return ret;
}

ssize_t
recordingWritemsg(struct fid_ep *ep, const struct fi_msg_rma *msg, uint64_t flags) {
    if (!msg || msg->iov_count != 1 || msg->rma_iov_count != 1) {
        return -FI_EINVAL;
    }

    uint64_t offset_base = 0;
    {
        RecorderState &r = recorder();
        const std::lock_guard<std::mutex> lock(r.mutex);
        const long idx = r.sync_writes_seen++;
        if (r.fail_sync_write_idx >= 0 && idx == r.fail_sync_write_idx) {
            return -FI_EIO;
        }
        RecordedRmaOp op;
        op.is_write = true;
        op.src_ep = ep;
        op.dest_addr = msg->addr;
        op.local_addr = msg->msg_iov[0].iov_base;
        op.len = msg->msg_iov[0].iov_len;
        op.remote_addr = msg->rma_iov[0].addr;
        op.remote_key = msg->rma_iov[0].key;
        op.flags = flags;
        r.ops.push_back(op);
        offset_base = r.offset_mode_remote_base;
    }

    if (offset_base != 0) {
        fi_rma_iov translated_rma = msg->rma_iov[0];
        translated_rma.addr += offset_base;
        fi_msg_rma translated_msg = *msg;
        translated_msg.rma_iov = &translated_rma;
        return mock_loopback::epWritemsg(ep, &translated_msg, flags);
    }
    return mock_loopback::epWritemsg(ep, msg, flags);
}

ssize_t
recordingRead(struct fid_ep *ep,
              void *buf,
              size_t len,
              void * /*desc*/,
              fi_addr_t src_addr,
              uint64_t addr,
              uint64_t key,
              void *context) {
    uint64_t offset_base = 0;
    {
        RecorderState &r = recorder();
        const std::lock_guard<std::mutex> lock(r.mutex);
        RecordedRmaOp op;
        op.is_write = false;
        op.src_ep = ep;
        op.dest_addr = src_addr;
        op.local_addr = buf;
        op.len = len;
        op.remote_addr = addr;
        op.remote_key = key;
        op.flags = FI_RMA | FI_READ;
        r.ops.push_back(op);
        offset_base = r.offset_mode_remote_base;
    }

    mock_loopback::State &s = mock_loopback::state();
    const std::lock_guard<std::mutex> lock(s.mutex);
    mock_loopback::Ep &local_ep = s.eps[ep];
    mock_loopback::Ep *remote_ep = mock_loopback::findEpByAddr(s, src_addr);
    if (!remote_ep || !local_ep.cq) {
        return -FI_EINVAL;
    }

    const uint64_t effective_addr = addr + offset_base;
    std::memcpy(buf, reinterpret_cast<const void *>(effective_addr), len);

    mock_loopback::CqEntry local;
    local.entry.op_context = context;
    local.entry.flags = FI_RMA | FI_READ;
    local.entry.len = len;
    mock_loopback::push(s, local_ep.cq, local);
    return 0;
}

void
installRecordingLoopback() {
    mock_loopback_install();
    mock_loopback::rma_ops.writemsg = recordingWritemsg;
    mock_loopback::rma_ops.read = recordingRead;
    fi_mr_ops_stub.regattr = mrRegattrWithUniqueKey;
}

struct PeerPair {
    std::unique_ptr<nixlLibfabricRailManager> initiator;
    std::unique_ptr<nixlLibfabricRailManager> target;
    std::unordered_map<size_t, std::vector<fi_addr_t>> initiator_to_target_addrs;
    std::unordered_map<size_t, std::vector<fi_addr_t>> target_to_initiator_addrs;
    std::unordered_map<fid_ep *, size_t> initiator_ep_to_rail;
    std::unordered_map<fi_addr_t, size_t> dest_addr_to_target_rail;
    std::vector<size_t> remote_writes_per_target_rail;

    PeerPair(size_t initiator_rails,
             size_t target_rails,
             size_t striping_threshold,
             uint64_t mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY) {
        g_mock_mr_mode = mr_mode;

        g_mock_num_rails = initiator_rails;
        initiator = std::make_unique<nixlLibfabricRailManager>(striping_threshold);

        g_mock_num_rails = target_rails;
        target = std::make_unique<nixlLibfabricRailManager>(striping_threshold);

        std::string target_conn;
        EXPECT_EQ(target->serializeConnectionInfo("target", target_conn), NIXL_SUCCESS);
        std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> target_eps;
        EXPECT_EQ(initiator->deserializeConnectionInfo("target", target_conn, target_eps),
                  NIXL_SUCCESS);
        std::vector<char *> initiator_ep_names;
        EXPECT_EQ(initiator->insertAllAddresses(
                      target_eps, /*agent_idx=*/1, initiator_to_target_addrs, initiator_ep_names),
                  NIXL_SUCCESS);

        std::string initiator_conn;
        EXPECT_EQ(initiator->serializeConnectionInfo("init", initiator_conn), NIXL_SUCCESS);
        std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> initiator_eps;
        EXPECT_EQ(target->deserializeConnectionInfo("init", initiator_conn, initiator_eps),
                  NIXL_SUCCESS);
        std::vector<char *> target_ep_names;
        EXPECT_EQ(target->insertAllAddresses(
                      initiator_eps, /*agent_idx=*/0, target_to_initiator_addrs, target_ep_names),
                  NIXL_SUCCESS);

        for (size_t l = 0; l < initiator->getNumRails(); ++l) {
            initiator_ep_to_rail[initiator->getRail(l).endpoint] = l;
        }
        for (size_t r = 0; r < target->getNumRails(); ++r) {
            dest_addr_to_target_rail[initiator_to_target_addrs.at(0).at(r)] = r;
        }

        remote_writes_per_target_rail.assign(target->getNumRails(), 0);
        for (size_t r = 0; r < target->getNumRails(); ++r) {
            target->getRail(r).setXferIdCallback([this, r](uint64_t /*imm*/, uint32_t agent_idx) {
                if (agent_idx == 0) {
                    ++remote_writes_per_target_rail[r];
                }
            });
        }
    }

    PeerPair(const PeerPair &) = delete;
    PeerPair &
    operator=(const PeerPair &) = delete;
    PeerPair(PeerPair &&) = delete;
    PeerPair &
    operator=(PeerPair &&) = delete;

    void
    drainCompletions() const {
        for (int iter = 0; iter < 16; ++iter) {
            const nixl_status_t init_st = initiator->progressActiveRails(
                nixlLibfabricRailManager::ProgressCudaDevice::SetAndRestore);
            const nixl_status_t tgt_st = target->progressActiveRails(
                nixlLibfabricRailManager::ProgressCudaDevice::SetAndRestore);
            if (init_st == NIXL_IN_PROG && tgt_st == NIXL_IN_PROG && mock_loopback_settled()) {
                break;
            }
        }
    }
};

struct RegisteredBuffer {
    static constexpr size_t kGuardBytes = 64;
    static constexpr uint8_t kGuardValue = 0xCC;

    nixlLibfabricRailManager *owner = nullptr;
    std::vector<uint8_t> storage;
    uint8_t *payload = nullptr;
    size_t payload_len = 0;
    std::vector<struct fid_mr *> mrs;
    std::vector<uint64_t> keys;
    std::vector<size_t> all_selected_rails;

    RegisteredBuffer(nixlLibfabricRailManager &mgr, size_t len, uint8_t fill)
        : owner(&mgr),
          storage(len + 2 * kGuardBytes, kGuardValue),
          payload(storage.data() + kGuardBytes),
          payload_len(len) {
        std::memset(payload, fill, len);
        EXPECT_EQ(mgr.registerMemory(payload, len, DRAM_SEG, 0, "", mrs, keys, all_selected_rails),
                  NIXL_SUCCESS);
    }

    ~RegisteredBuffer() {
        if (owner && !all_selected_rails.empty()) {
            EXPECT_EQ(owner->deregisterMemory(all_selected_rails, mrs, DRAM_SEG, 0), NIXL_SUCCESS);
        }
    }

    RegisteredBuffer(const RegisteredBuffer &) = delete;
    RegisteredBuffer &
    operator=(const RegisteredBuffer &) = delete;

    void
    fillPattern(uint8_t seed) {
        for (size_t i = 0; i < payload_len; ++i) {
            payload[i] = static_cast<uint8_t>((seed + i * 31u + (i >> 8)) & 0xFFu);
        }
    }

    void
    verifyGuardsIntact() const {
        for (size_t i = 0; i < kGuardBytes; ++i) {
            ASSERT_EQ(storage[i], kGuardValue) << "leading guard corrupted at " << i;
            ASSERT_EQ(storage[kGuardBytes + payload_len + i], kGuardValue)
                << "trailing guard corrupted at " << i;
        }
    }
};

struct ScopedUnsetEnv {
    std::string name;
    std::optional<std::string> saved;

    explicit ScopedUnsetEnv(const char *var_name) : name(var_name) {
        if (const char *val = std::getenv(var_name); val != nullptr) {
            saved.emplace(val);
        }
        unsetenv(var_name);
    }

    ~ScopedUnsetEnv() {
        if (saved.has_value()) {
            setenv(name.c_str(), saved->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedUnsetEnv(const ScopedUnsetEnv &) = delete;
    ScopedUnsetEnv &
    operator=(const ScopedUnsetEnv &) = delete;
};

struct DeferredTransferCleanup {
    bool in_flight = false;
    bool close_orphaned_mrs = false;
    std::unique_ptr<nixlBackendReqH> req;
    std::unique_ptr<nixlBackendMD> remote_md;
    std::unique_ptr<nixlBackendMD> local_md;
    std::unique_ptr<nixlBackendMD> target_md;

    ~DeferredTransferCleanup() {
        // Runs only after both initiator and target engine destructors have stopped CM,
        // post-pool, and progress threads and torn down their rail managers.
        req.reset();
        remote_md.reset();
        local_md.reset();
        target_md.reset();
        if (close_orphaned_mrs) {
            closeOrphanedLiveMrs();
        }
    }

    DeferredTransferCleanup() = default;
    DeferredTransferCleanup(const DeferredTransferCleanup &) = delete;
    DeferredTransferCleanup &
    operator=(const DeferredTransferCleanup &) = delete;
};

struct ScopedDeregisterMem {
    nixlLibfabricEngine &engine;
    const bool &in_flight;
    std::unique_ptr<nixlBackendMD> &deferred_md;
    bool &close_orphaned_mrs;
    nixlBackendMD *md = nullptr;

    ScopedDeregisterMem(nixlLibfabricEngine &eng,
                        const bool &transfer_in_flight,
                        std::unique_ptr<nixlBackendMD> &deferred,
                        bool &close_mrs)
        : engine(eng),
          in_flight(transfer_in_flight),
          deferred_md(deferred),
          close_orphaned_mrs(close_mrs) {}

    ~ScopedDeregisterMem() {
        if (md == nullptr) {
            return;
        }
        if (in_flight) {
            // Keep registered MR descriptors valid until engine destructors stop queued
            // writes and progress threads; release metadata and mock fid_mr allocations
            // afterwards via DeferredTransferCleanup without touching destroyed rails.
            deferred_md.reset(md);
            md = nullptr;
            close_orphaned_mrs = true;
            return;
        }
        EXPECT_EQ(engine.deregisterMem(md), NIXL_SUCCESS);
    }

    nixl_status_t
    reset() {
        if (md == nullptr) {
            return NIXL_SUCCESS;
        }
        nixlBackendMD *tmp = md;
        md = nullptr;
        return engine.deregisterMem(tmp);
    }

    ScopedDeregisterMem(const ScopedDeregisterMem &) = delete;
    ScopedDeregisterMem &
    operator=(const ScopedDeregisterMem &) = delete;
};

struct ScopedUnloadMD {
    nixlLibfabricEngine &engine;
    const bool &in_flight;
    std::unique_ptr<nixlBackendMD> &deferred_md;
    nixlBackendMD *md = nullptr;

    ScopedUnloadMD(nixlLibfabricEngine &eng,
                   const bool &transfer_in_flight,
                   std::unique_ptr<nixlBackendMD> &deferred)
        : engine(eng),
          in_flight(transfer_in_flight),
          deferred_md(deferred) {}

    ~ScopedUnloadMD() {
        if (md == nullptr) {
            return;
        }
        if (in_flight) {
            // Defer remote metadata deletion until after engine threads stop.
            deferred_md.reset(md);
            md = nullptr;
            return;
        }
        EXPECT_EQ(engine.unloadMD(md), NIXL_SUCCESS);
    }

    nixl_status_t
    reset() {
        if (md == nullptr) {
            return NIXL_SUCCESS;
        }
        nixlBackendMD *tmp = md;
        md = nullptr;
        return engine.unloadMD(tmp);
    }

    ScopedUnloadMD(const ScopedUnloadMD &) = delete;
    ScopedUnloadMD &
    operator=(const ScopedUnloadMD &) = delete;
};

struct ScopedReqH {
    nixlLibfabricEngine &engine;
    bool &in_flight;
    std::unique_ptr<nixlBackendReqH> &deferred_cleanup;
    nixlBackendReqH *handle = nullptr;

    ScopedReqH(nixlLibfabricEngine &eng,
               bool &transfer_in_flight,
               std::unique_ptr<nixlBackendReqH> &deferred)
        : engine(eng),
          in_flight(transfer_in_flight),
          deferred_cleanup(deferred) {}

    ~ScopedReqH() {
        if (handle == nullptr) {
            return;
        }
        if (in_flight) {
            // Defer deletion until after engine destructors join their progress threads so an
            // in-flight completion callback cannot touch a freed request handle during unwind.
            deferred_cleanup.reset(handle);
            handle = nullptr;
            return;
        }
        EXPECT_EQ(engine.releaseReqH(handle), NIXL_SUCCESS);
    }

    nixl_status_t
    reset() {
        if (handle == nullptr) {
            return NIXL_SUCCESS;
        }
        nixlBackendReqH *tmp = handle;
        handle = nullptr;
        in_flight = false;
        return engine.releaseReqH(tmp);
    }

    ScopedReqH(const ScopedReqH &) = delete;
    ScopedReqH &
    operator=(const ScopedReqH &) = delete;
};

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
    *info = mock_fi_info_chain(g_mock_num_rails, 100ull * NIXL_LIBFABRIC_GIGA);
    for (fi_info *fi = *info; fi != nullptr; fi = fi->next) {
        fi->domain_attr->mr_mode = g_mock_mr_mode;
    }
    return 0;
}

extern "C" int
__wrap_fi_fabric(struct fi_fabric_attr * /*attr*/, struct fid_fabric **fabric, void * /*context*/) {
    *fabric = mock_fabric_create();
    return 0;
}

TEST(LibfabricRailStripingTest, AsymmetricL2R4StripesAcrossAllRemoteRails) {
    constexpr size_t kThreshold = 128 * 1024;
    constexpr size_t kTransferSize = 256 * 1024;
    resetRecorder();

    PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, kThreshold);
    RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
    src.fillPattern(0x13);
    RegisteredBuffer dst(*peers.target, kTransferSize, 0);

    size_t local_completions = 0;
    size_t submitted = 0;
    const nixl_status_t st = peers.initiator->prepareAndSubmitTransfer(
        nixlLibfabricReq::WRITE,
        src.payload,
        kTransferSize,
        reinterpret_cast<uint64_t>(dst.payload),
        reinterpret_cast<uint64_t>(dst.payload),
        /*selected_rails=*/{0, 1},
        src.mrs,
        dst.keys,
        /*remote_selected_endpoints=*/{0, 1, 2, 3},
        peers.initiator_to_target_addrs,
        /*xfer_id=*/42,
        /*remote_cq_data=*/true,
        [&local_completions](nixl_status_t cb_status) {
            EXPECT_EQ(cb_status, NIXL_SUCCESS);
            ++local_completions;
        },
        submitted,
        /*desc_idx=*/0,
        /*base_offset=*/0);

    ASSERT_EQ(st, NIXL_SUCCESS);
    peers.drainCompletions();

    const auto ops = snapshotOps();
    std::vector<size_t> ops_per_remote_rail(4, 0);
    std::vector<size_t> ops_per_local_rail(2, 0);
    size_t total_bytes = 0;
    for (const auto &op : ops) {
        const size_t local_rail = peers.initiator_ep_to_rail.at(op.src_ep);
        const size_t remote_rail = peers.dest_addr_to_target_rail.at(op.dest_addr);
        ++ops_per_local_rail[local_rail];
        ++ops_per_remote_rail[remote_rail];
        EXPECT_EQ(op.remote_key, dst.keys[remote_rail]);
        EXPECT_EQ(op.flags & FI_MORE, 0ULL);
        total_bytes += op.len;
    }

    EXPECT_EQ(submitted, 4u);
    EXPECT_EQ(local_completions, submitted);
    EXPECT_EQ(total_bytes, kTransferSize);
    for (size_t r = 0; r < 4; ++r) {
        EXPECT_EQ(ops_per_remote_rail[r], 1u) << "remote rail " << r << " received 0 operations";
        EXPECT_EQ(peers.remote_writes_per_target_rail[r], 1u)
            << "target CQ on rail " << r << " observed 0 remote write completions";
    }
    for (size_t l = 0; l < 2; ++l) {
        EXPECT_EQ(ops_per_local_rail[l], 2u) << "local rail " << l;
    }

    dst.verifyGuardsIntact();
    EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
}

TEST(LibfabricRailStripingTest, AsymmetricL2R4NonZeroRemoteRailSubset) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 64 * 1024;
    resetRecorder();

    // Simulate a 2-rail initiator writing to a GPU buffer registered on rails {4, 5, 6, 7}
    // of an 8-rail target, with FI_KEY_NOTAVAIL on unselected target rails {0, 1, 2, 3}.
    PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/8, kThreshold);
    RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
    src.fillPattern(0x29);
    RegisteredBuffer dst(*peers.target, kTransferSize, 0);

    std::vector<uint64_t> subset_remote_keys = dst.keys;
    for (size_t r = 0; r < 4; ++r) {
        subset_remote_keys[r] = FI_KEY_NOTAVAIL;
    }
    const std::vector<size_t> remote_subset = {4, 5, 6, 7};

    size_t local_completions = 0;
    size_t submitted = 0;
    ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                  nixlLibfabricReq::WRITE,
                  src.payload,
                  kTransferSize,
                  reinterpret_cast<uint64_t>(dst.payload),
                  reinterpret_cast<uint64_t>(dst.payload),
                  /*selected_rails=*/{0, 1},
                  src.mrs,
                  subset_remote_keys,
                  remote_subset,
                  peers.initiator_to_target_addrs,
                  /*xfer_id=*/77,
                  /*remote_cq_data=*/true,
                  [&local_completions](nixl_status_t cb_status) {
                      EXPECT_EQ(cb_status, NIXL_SUCCESS);
                      ++local_completions;
                  },
                  submitted,
                  /*desc_idx=*/0,
                  /*base_offset=*/0),
              NIXL_SUCCESS);

    peers.drainCompletions();
    EXPECT_EQ(submitted, 4u);
    EXPECT_EQ(local_completions, 4u);

    const auto ops = snapshotOps();
    ASSERT_EQ(ops.size(), 4u);
    for (size_t i = 0; i < 4; ++i) {
        const size_t expected_remote = remote_subset[i];
        EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr), expected_remote);
        EXPECT_EQ(ops[i].remote_key, subset_remote_keys[expected_remote]);
        EXPECT_NE(ops[i].remote_key, FI_KEY_NOTAVAIL);
    }
    for (size_t r = 0; r < 4; ++r) {
        EXPECT_EQ(peers.remote_writes_per_target_rail[r], 0u);
    }
    for (size_t r = 4; r < 8; ++r) {
        EXPECT_EQ(peers.remote_writes_per_target_rail[r], 1u);
    }
    dst.verifyGuardsIntact();
    EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
}

TEST(LibfabricRailStripingTest, AsymmetricL2R3CoprimeAndUnalignedRemainder) {
    constexpr size_t kThreshold = 4096;
    // Both remainder == 1 and remainder == 2 modulo 3
    for (size_t transfer_size : {size_t{131077}, size_t{131078}}) {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/3, kThreshold);
        RegisteredBuffer src(*peers.initiator, transfer_size, 0);
        src.fillPattern(static_cast<uint8_t>(transfer_size & 0xFFu));
        RegisteredBuffer dst(*peers.target, transfer_size, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      transfer_size,
                      reinterpret_cast<uint64_t>(dst.payload),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0, 1},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/99,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      /*base_offset=*/3),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 3u);
        EXPECT_EQ(completions, 3u);

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 3u);
        uint64_t expected_remote_addr = reinterpret_cast<uint64_t>(dst.payload);
        const uint8_t *expected_local_addr = src.payload;
        size_t sum_len = 0;
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_GT(ops[i].len, 0u);
            EXPECT_EQ(ops[i].local_addr, expected_local_addr);
            EXPECT_EQ(ops[i].remote_addr, expected_remote_addr);
            EXPECT_EQ(peers.initiator_ep_to_rail.at(ops[i].src_ep), i % 2);
            EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr), i);
            EXPECT_EQ(peers.remote_writes_per_target_rail[i], 1u);
            expected_local_addr += ops[i].len;
            expected_remote_addr += ops[i].len;
            sum_len += ops[i].len;
        }
        EXPECT_EQ(sum_len, transfer_size);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, transfer_size), 0);
    }
}

TEST(LibfabricRailStripingTest, AsymmetricL1R4AndSingleRailL1R1) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 32 * 1024 + 3;

    // L=1, R=4: single local rail stripes across all 4 remote rails.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/1, /*target_rails=*/4, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        src.fillPattern(0x51);
        RegisteredBuffer dst(*peers.target, kTransferSize, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kTransferSize,
                      reinterpret_cast<uint64_t>(dst.payload),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2, 3},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/101,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      /*base_offset=*/0),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 4u);
        EXPECT_EQ(completions, 4u);
        for (size_t r = 0; r < 4; ++r) {
            EXPECT_EQ(peers.remote_writes_per_target_rail[r], 1u) << "remote rail " << r;
        }
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }

    // L=1, R=1: single rail on both sides stays non-striped (1 operation).
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/1, /*target_rails=*/1, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        src.fillPattern(0x63);
        RegisteredBuffer dst(*peers.target, kTransferSize, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kTransferSize,
                      reinterpret_cast<uint64_t>(dst.payload),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/102,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      /*base_offset=*/0),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 1u);
        EXPECT_EQ(completions, 1u);
        EXPECT_EQ(peers.remote_writes_per_target_rail[0], 1u);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }
}

TEST(LibfabricRailStripingTest, AsymmetricL4R2AndSymmetricL2R2PreserveUpstreamBehavior) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 64 * 1024 + 5;

    // L=4, R=2: all 4 local rails send 1 chunk each, cycling across the 2 remote rails.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/4, /*target_rails=*/2, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        src.fillPattern(0x77);
        RegisteredBuffer dst(*peers.target, kTransferSize, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kTransferSize,
                      reinterpret_cast<uint64_t>(dst.payload),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0, 1, 2, 3},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/201,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      /*base_offset=*/5),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 4u);
        EXPECT_EQ(completions, 4u);

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 4u);
        for (size_t i = 0; i < 4; ++i) {
            EXPECT_EQ(peers.initiator_ep_to_rail.at(ops[i].src_ep), i);
            EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr), i % 2);
        }
        EXPECT_EQ(peers.remote_writes_per_target_rail[0], 2u);
        EXPECT_EQ(peers.remote_writes_per_target_rail[1], 2u);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }

    // L=2, R=2 symmetric: chunk i always maps selected_rails[i] -> remote_selected_endpoints[i]
    // regardless of base_offset or desc_idx.
    for (size_t base_offset : {size_t{0}, size_t{1}, size_t{7}}) {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/2, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        src.fillPattern(static_cast<uint8_t>(0x81 + base_offset));
        RegisteredBuffer dst(*peers.target, kTransferSize, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kTransferSize,
                      reinterpret_cast<uint64_t>(dst.payload),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0, 1},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/202,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/3,
                      base_offset),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 2u);
        EXPECT_EQ(completions, 2u);
        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 2u);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(peers.initiator_ep_to_rail.at(ops[i].src_ep), i);
            EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr), i);
        }
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }
}

TEST(LibfabricRailStripingTest, SmallAndSubStripeCountTransfersFallbackToSingleRail) {
    // 1. Transfer size >= L (2) but < R (4) when striping_threshold == 0:
    //    must NOT produce 0-byte chunks or lose data; falls back to 1 single-rail request.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, /*striping_threshold=*/0);
        constexpr size_t kTinySize = 3; // 3 >= L(2), but 3 < max(L, R)(4)
        RegisteredBuffer src(*peers.initiator, kTinySize, 0);
        src.fillPattern(0xA5);
        RegisteredBuffer dst(*peers.target, kTinySize, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kTinySize,
                      reinterpret_cast<uint64_t>(dst.payload),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0, 1},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2, 3},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/301,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      /*base_offset=*/0),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 1u);
        EXPECT_EQ(completions, 1u);
        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 1u);
        EXPECT_EQ(ops[0].len, kTinySize);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTinySize), 0);
    }

    // 2. Below striping_threshold: non-striped round-robin covers all 4 remote rails across
    //    4 successive base_offsets.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, /*striping_threshold=*/131072);
        constexpr size_t kSmallDesc = 1024;
        RegisteredBuffer src(*peers.initiator, 4 * kSmallDesc, 0);
        src.fillPattern(0x3C);
        RegisteredBuffer dst(*peers.target, 4 * kSmallDesc, 0);

        size_t completions = 0;
        for (size_t k = 0; k < 4; ++k) {
            size_t submitted = 0;
            ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                          nixlLibfabricReq::WRITE,
                          src.payload + k * kSmallDesc,
                          kSmallDesc,
                          reinterpret_cast<uint64_t>(dst.payload + k * kSmallDesc),
                          reinterpret_cast<uint64_t>(dst.payload),
                          /*selected_rails=*/{0, 1},
                          src.mrs,
                          dst.keys,
                          /*remote_selected_endpoints=*/{0, 1, 2, 3},
                          peers.initiator_to_target_addrs,
                          static_cast<uint16_t>(310 + k),
                          /*remote_cq_data=*/true,
                          [&completions](nixl_status_t cb_status) {
                              EXPECT_EQ(cb_status, NIXL_SUCCESS);
                              ++completions;
                          },
                          submitted,
                          /*desc_idx=*/0,
                          /*base_offset=*/k),
                      NIXL_SUCCESS);
            EXPECT_EQ(submitted, 1u);
        }
        peers.drainCompletions();
        EXPECT_EQ(completions, 4u);
        for (size_t r = 0; r < 4; ++r) {
            EXPECT_EQ(peers.remote_writes_per_target_rail[r], 1u);
        }
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, 4 * kSmallDesc), 0);
    }
}

TEST(LibfabricRailStripingTest, OffsetBasedAddressingAndStripedReadL2R4) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kBaseSubOffset = 4096;
    constexpr size_t kTransferSize = 32 * 1024 + 7;

    // 1. Offset-based addressing (provider without FI_MR_VIRT_ADDR) on L=2, R=4 WRITE.
    {
        PeerPair peers(/*initiator_rails=*/2,
                       /*target_rails=*/4,
                       kThreshold,
                       /*mr_mode=*/FI_MR_PROV_KEY);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        src.fillPattern(0x44);
        RegisteredBuffer dst(*peers.target, kBaseSubOffset + kTransferSize, 0);
        resetRecorder(reinterpret_cast<uint64_t>(dst.payload));

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kTransferSize,
                      reinterpret_cast<uint64_t>(dst.payload + kBaseSubOffset),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0, 1},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2, 3},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/401,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      /*base_offset=*/0),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 4u);
        EXPECT_EQ(completions, 4u);
        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 4u);
        EXPECT_EQ(ops[0].remote_addr, kBaseSubOffset);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload + kBaseSubOffset, kTransferSize), 0);
    }

    // 2. Striped READ on L=2, R=4 pulls across all 4 remote rails.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, kThreshold);
        RegisteredBuffer local_dst(*peers.initiator, kTransferSize, 0);
        RegisteredBuffer remote_src(*peers.target, kTransferSize, 0);
        remote_src.fillPattern(0x9E);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::READ,
                      local_dst.payload,
                      kTransferSize,
                      reinterpret_cast<uint64_t>(remote_src.payload),
                      reinterpret_cast<uint64_t>(remote_src.payload),
                      /*selected_rails=*/{0, 1},
                      local_dst.mrs,
                      remote_src.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2, 3},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/402,
                      /*remote_cq_data=*/false,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      /*base_offset=*/0),
                  NIXL_SUCCESS);

        peers.drainCompletions();
        EXPECT_EQ(submitted, 4u);
        EXPECT_EQ(completions, 4u);
        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 4u);
        std::vector<size_t> reads_per_remote(4, 0);
        for (const auto &op : ops) {
            EXPECT_FALSE(op.is_write);
            ++reads_per_remote[peers.dest_addr_to_target_rail.at(op.dest_addr)];
        }
        for (size_t r = 0; r < 4; ++r) {
            EXPECT_EQ(reads_per_remote[r], 1u);
        }
        local_dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(local_dst.payload, remote_src.payload, kTransferSize), 0);
    }
}

TEST(LibfabricRailStripingTest, PartialFailureAndEmptyRailValidation) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 32 * 1024;

    PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, kThreshold);
    RegisteredBuffer src(*peers.initiator, kTransferSize, 0x11);
    RegisteredBuffer dst(*peers.target, kTransferSize, 0);

    // Empty local or remote rail lists fail fast without divide-by-zero.
    size_t submitted = 99;
    EXPECT_EQ(peers.initiator->prepareAndSubmitTransfer(nixlLibfabricReq::WRITE,
                                                        src.payload,
                                                        kTransferSize,
                                                        reinterpret_cast<uint64_t>(dst.payload),
                                                        reinterpret_cast<uint64_t>(dst.payload),
                                                        /*selected_rails=*/{},
                                                        src.mrs,
                                                        dst.keys,
                                                        /*remote_selected_endpoints=*/{0, 1, 2, 3},
                                                        peers.initiator_to_target_addrs,
                                                        /*xfer_id=*/501,
                                                        /*remote_cq_data=*/true,
                                                        nullptr,
                                                        submitted,
                                                        0,
                                                        0),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(submitted, 0u);

    submitted = 99;
    EXPECT_EQ(peers.initiator->prepareAndSubmitTransfer(nixlLibfabricReq::WRITE,
                                                        src.payload,
                                                        kTransferSize,
                                                        reinterpret_cast<uint64_t>(dst.payload),
                                                        reinterpret_cast<uint64_t>(dst.payload),
                                                        /*selected_rails=*/{0, 1},
                                                        src.mrs,
                                                        dst.keys,
                                                        /*remote_selected_endpoints=*/{},
                                                        peers.initiator_to_target_addrs,
                                                        /*xfer_id=*/502,
                                                        /*remote_cq_data=*/true,
                                                        nullptr,
                                                        submitted,
                                                        0,
                                                        0),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(submitted, 0u);

    // Fail the 3rd stripe (index 2): chunks 0 and 1 were posted, chunk 2 fails and releases
    // its request immediately without leaking pool entries.
    resetRecorder(/*offset_mode_base=*/0, /*fail_sync_write_idx=*/2);
    size_t completions = 0;
    EXPECT_EQ(peers.initiator->prepareAndSubmitTransfer(
                  nixlLibfabricReq::WRITE,
                  src.payload,
                  kTransferSize,
                  reinterpret_cast<uint64_t>(dst.payload),
                  reinterpret_cast<uint64_t>(dst.payload),
                  /*selected_rails=*/{0, 1},
                  src.mrs,
                  dst.keys,
                  /*remote_selected_endpoints=*/{0, 1, 2, 3},
                  peers.initiator_to_target_addrs,
                  /*xfer_id=*/503,
                  /*remote_cq_data=*/true,
                  [&completions](nixl_status_t cb_status) {
                      EXPECT_EQ(cb_status, NIXL_SUCCESS);
                      ++completions;
                  },
                  submitted,
                  0,
                  0),
              NIXL_ERR_BACKEND);
    EXPECT_EQ(submitted, 2u);
    peers.drainCompletions();
    EXPECT_EQ(completions, 2u);

    // Verify no leaked data request remains allocated on any initiator rail: initial pool entries
    // carry pool_index < NIXL_LIBFABRIC_DATA_REQUESTS_PER_RAIL, whereas a leaked slot forces
    // DataRequestPool::expandPool() on the final probe and yields pool_index >= initial size.
    for (size_t rail_id = 0; rail_id < peers.initiator->getNumRails(); ++rail_id) {
        std::vector<nixlLibfabricReq *> probes;
        probes.reserve(NIXL_LIBFABRIC_DATA_REQUESTS_PER_RAIL);
        for (size_t i = 0; i < NIXL_LIBFABRIC_DATA_REQUESTS_PER_RAIL; ++i) {
            nixlLibfabricReq *req =
                peers.initiator->getRail(rail_id).allocateDataRequest(nixlLibfabricReq::WRITE, 1);
            ASSERT_NE(req, nullptr);
            EXPECT_LT(req->pool_index, static_cast<size_t>(NIXL_LIBFABRIC_DATA_REQUESTS_PER_RAIL))
                << "pool expanded on rail " << rail_id << ", indicating a leaked request";
            probes.push_back(req);
        }
        for (nixlLibfabricReq *req : probes) {
            peers.initiator->getRail(rail_id).releaseRequest(req);
        }
    }
}

TEST(LibfabricRailStripingTest, EngineAsymmetricFiMoreFlushAndNotificationCompletion) {
    const ScopedUnsetEnv unset_striping_threshold("NIXL_LIBFABRIC_STRIPING_THRESHOLD");
    constexpr auto kDeadline = std::chrono::seconds(10);

    // 1. L=1 initiator -> R=4 target with progress thread OFF (FI_MORE write_batch enabled):
    //    posting a small non-striped WRITE followed by a striped WRITE on the same local rail
    //    must flush the non-striped WRITE without leaving FI_MORE set on the rail's final post.
    {
        resetRecorder();
        g_mock_mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;

        constexpr size_t kSmallLen = 4096;
        constexpr size_t kStripedLen = 256 * 1024;
        constexpr size_t kTotalLen = kSmallLen + kStripedLen;
        std::vector<uint8_t> src_buf(kTotalLen);
        for (size_t i = 0; i < kTotalLen; ++i) {
            src_buf[i] = static_cast<uint8_t>((0x37 + i * 17u) & 0xFFu);
        }
        std::vector<uint8_t> dst_buf(kTotalLen, 0);
        DeferredTransferCleanup deferred;

        // Construct buffers and deferred cleanup before target, and target before initiator, so
        // reverse unwinding stops initiator first, then target, before releasing any in-flight
        // request handle, metadata, mock MRs, or transfer buffers.
        nixl_b_params_t params;
        nixlBackendInitParams tgt_cfg;
        tgt_cfg.localAgent = "TgtEngineR4";
        tgt_cfg.type = "LIBFABRIC";
        tgt_cfg.customParams = &params;
        tgt_cfg.enableProgTh = false;
        g_mock_num_rails = 4;
        nixlLibfabricEngine target(&tgt_cfg);
        ASSERT_FALSE(target.getInitErr());
        ScopedDeregisterMem target_md_guard(
            target, deferred.in_flight, deferred.target_md, deferred.close_orphaned_mrs);

        nixlBackendInitParams init_cfg;
        init_cfg.localAgent = "InitEngineL1";
        init_cfg.type = "LIBFABRIC";
        init_cfg.customParams = &params;
        init_cfg.enableProgTh = false;
        g_mock_num_rails = 1;
        nixlLibfabricEngine initiator(&init_cfg);
        ASSERT_FALSE(initiator.getInitErr());
        ScopedDeregisterMem local_md_guard(
            initiator, deferred.in_flight, deferred.local_md, deferred.close_orphaned_mrs);
        ScopedUnloadMD remote_md_guard(initiator, deferred.in_flight, deferred.remote_md);
        ScopedReqH req_guard(initiator, deferred.in_flight, deferred.req);

        std::string init_conn;
        std::string tgt_conn;
        ASSERT_EQ(initiator.getConnInfo(init_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.getConnInfo(tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteConnInfo("TgtEngineR4", tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.loadRemoteConnInfo("InitEngineL1", init_conn), NIXL_SUCCESS);
        notif_list_t drain_notifs;
        target.getNotifs(drain_notifs);
        ASSERT_EQ(initiator.connect("TgtEngineR4"), NIXL_SUCCESS);

        nixlBlobDesc src_reg;
        src_reg.addr = reinterpret_cast<uintptr_t>(src_buf.data());
        src_reg.len = kTotalLen;
        src_reg.devId = 0;
        ASSERT_EQ(initiator.registerMem(src_reg, DRAM_SEG, local_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc dst_reg;
        dst_reg.addr = reinterpret_cast<uintptr_t>(dst_buf.data());
        dst_reg.len = kTotalLen;
        dst_reg.devId = 0;
        ASSERT_EQ(target.registerMem(dst_reg, DRAM_SEG, target_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc remote_blob = dst_reg;
        ASSERT_EQ(target.getPublicData(target_md_guard.md, remote_blob.metaInfo), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteMD(remote_blob, DRAM_SEG, "TgtEngineR4", remote_md_guard.md),
                  NIXL_SUCCESS);

        nixl_meta_dlist_t local_descs(DRAM_SEG);
        nixl_meta_dlist_t remote_descs(DRAM_SEG);
        const size_t lens[2] = {kSmallLen, kStripedLen};
        size_t off = 0;
        for (size_t len : lens) {
            nixlMetaDesc ld;
            ld.addr = reinterpret_cast<uintptr_t>(src_buf.data() + off);
            ld.len = len;
            ld.devId = 0;
            ld.metadataP = local_md_guard.md;
            local_descs.addDesc(ld);

            nixlMetaDesc rd;
            rd.addr = reinterpret_cast<uintptr_t>(dst_buf.data() + off);
            rd.len = len;
            rd.devId = 0;
            rd.metadataP = remote_md_guard.md;
            remote_descs.addDesc(rd);
            off += len;
        }

        nixl_opt_b_args_t opt;
        opt.hasNotif = true;
        opt.notifMsg = "notif-l1-r4";
        ASSERT_EQ(initiator.prepXfer(
                      NIXL_WRITE, local_descs, remote_descs, "TgtEngineR4", req_guard.handle, &opt),
                  NIXL_SUCCESS);

        // Mark in-flight before postXfer so even a partial-submission error or timeout leaves
        // MR/metadata teardown deferred until after both engines stop their progress threads.
        req_guard.in_flight = true;
        nixl_status_t xfer_st = initiator.postXfer(
            NIXL_WRITE, local_descs, remote_descs, "TgtEngineR4", req_guard.handle, &opt);
        const auto deadline = std::chrono::steady_clock::now() + kDeadline;
        while (xfer_st == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            xfer_st = initiator.checkXfer(req_guard.handle);
        }
        if (xfer_st == NIXL_SUCCESS) {
            req_guard.in_flight = false;
        }
        ASSERT_EQ(xfer_st, NIXL_SUCCESS);
        ASSERT_EQ(req_guard.reset(), NIXL_SUCCESS);

        notif_list_t notifs;
        while (notifs.empty() && std::chrono::steady_clock::now() < deadline) {
            const nixl_status_t nst = target.getNotifs(notifs);
            ASSERT_TRUE(nst == NIXL_SUCCESS || nst == NIXL_IN_PROG);
        }
        ASSERT_EQ(notifs.size(), 1u);
        EXPECT_EQ(notifs[0].first, "InitEngineL1");
        EXPECT_EQ(notifs[0].second, "notif-l1-r4");

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 5u);
        std::unordered_map<fid_ep *, uint64_t> last_flags_per_ep;
        std::unordered_set<fi_addr_t> striped_remote_addrs;
        for (size_t i = 0; i < ops.size(); ++i) {
            last_flags_per_ep[ops[i].src_ep] = ops[i].flags;
            if (i >= 1) {
                EXPECT_EQ(ops[i].flags & FI_MORE, 0ULL);
                striped_remote_addrs.insert(ops[i].dest_addr);
            }
        }
        for (const auto &[ep, last_flags] : last_flags_per_ep) {
            EXPECT_EQ(last_flags & FI_MORE, 0ULL) << "endpoint left with unflushed FI_MORE post";
        }
        EXPECT_EQ(striped_remote_addrs.size(), 4u);
        EXPECT_EQ(std::memcmp(src_buf.data(), dst_buf.data(), kTotalLen), 0);

        EXPECT_EQ(remote_md_guard.reset(), NIXL_SUCCESS);
        EXPECT_EQ(local_md_guard.reset(), NIXL_SUCCESS);
        EXPECT_EQ(target_md_guard.reset(), NIXL_SUCCESS);
    }
    EXPECT_EQ(trackedLiveMrCount(), 0u);

    // 2. L=2 initiator -> R=4 target with progress thread ON: 16 striped descriptors post
    //    64 writes (> 16 * L = 32), verifying max_possible_requests prevents premature completion
    //    and remote notification waits for all 64 write completions across all 4 target rails.
    {
        resetRecorder();
        g_mock_mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;

        constexpr size_t kDescs = 16;
        constexpr size_t kDescLen = 256 * 1024;
        constexpr size_t kTotalLen = kDescs * kDescLen;
        std::vector<uint8_t> src_buf(kTotalLen);
        for (size_t i = 0; i < kTotalLen; ++i) {
            src_buf[i] = static_cast<uint8_t>((0x91 + i * 13u + (i >> 10)) & 0xFFu);
        }
        std::vector<uint8_t> dst_buf(kTotalLen, 0);
        DeferredTransferCleanup deferred;

        // Construct buffers and deferred cleanup before target, and target before initiator, so
        // reverse unwinding stops initiator's and target's progress threads before releasing any
        // in-flight request handle, metadata, mock MRs, or transfer buffers.
        nixl_b_params_t params;
        nixlBackendInitParams tgt_cfg;
        tgt_cfg.localAgent = "TgtEngineR4Pt";
        tgt_cfg.type = "LIBFABRIC";
        tgt_cfg.customParams = &params;
        tgt_cfg.enableProgTh = true;
        tgt_cfg.pthrDelay = 10;
        g_mock_num_rails = 4;
        nixlLibfabricEngine target(&tgt_cfg);
        ASSERT_FALSE(target.getInitErr());
        ScopedDeregisterMem target_md_guard(
            target, deferred.in_flight, deferred.target_md, deferred.close_orphaned_mrs);

        nixlBackendInitParams init_cfg;
        init_cfg.localAgent = "InitEngineL2";
        init_cfg.type = "LIBFABRIC";
        init_cfg.customParams = &params;
        init_cfg.enableProgTh = true;
        init_cfg.pthrDelay = 10;
        g_mock_num_rails = 2;
        nixlLibfabricEngine initiator(&init_cfg);
        ASSERT_FALSE(initiator.getInitErr());
        ScopedDeregisterMem local_md_guard(
            initiator, deferred.in_flight, deferred.local_md, deferred.close_orphaned_mrs);
        ScopedUnloadMD remote_md_guard(initiator, deferred.in_flight, deferred.remote_md);
        ScopedReqH req_guard(initiator, deferred.in_flight, deferred.req);

        std::string init_conn;
        std::string tgt_conn;
        ASSERT_EQ(initiator.getConnInfo(init_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.getConnInfo(tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteConnInfo("TgtEngineR4Pt", tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.loadRemoteConnInfo("InitEngineL2", init_conn), NIXL_SUCCESS);
        ASSERT_EQ(initiator.connect("TgtEngineR4Pt"), NIXL_SUCCESS);

        nixlBlobDesc src_reg;
        src_reg.addr = reinterpret_cast<uintptr_t>(src_buf.data());
        src_reg.len = kTotalLen;
        src_reg.devId = 0;
        ASSERT_EQ(initiator.registerMem(src_reg, DRAM_SEG, local_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc dst_reg;
        dst_reg.addr = reinterpret_cast<uintptr_t>(dst_buf.data());
        dst_reg.len = kTotalLen;
        dst_reg.devId = 0;
        ASSERT_EQ(target.registerMem(dst_reg, DRAM_SEG, target_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc remote_blob = dst_reg;
        ASSERT_EQ(target.getPublicData(target_md_guard.md, remote_blob.metaInfo), NIXL_SUCCESS);
        ASSERT_EQ(
            initiator.loadRemoteMD(remote_blob, DRAM_SEG, "TgtEngineR4Pt", remote_md_guard.md),
            NIXL_SUCCESS);

        nixl_meta_dlist_t local_descs(DRAM_SEG);
        nixl_meta_dlist_t remote_descs(DRAM_SEG);
        for (size_t k = 0; k < kDescs; ++k) {
            nixlMetaDesc ld;
            ld.addr = reinterpret_cast<uintptr_t>(src_buf.data() + k * kDescLen);
            ld.len = kDescLen;
            ld.devId = 0;
            ld.metadataP = local_md_guard.md;
            local_descs.addDesc(ld);

            nixlMetaDesc rd;
            rd.addr = reinterpret_cast<uintptr_t>(dst_buf.data() + k * kDescLen);
            rd.len = kDescLen;
            rd.devId = 0;
            rd.metadataP = remote_md_guard.md;
            remote_descs.addDesc(rd);
        }

        nixl_opt_b_args_t opt;
        opt.hasNotif = true;
        opt.notifMsg = "notif-l2-r4-pt";
        ASSERT_EQ(
            initiator.prepXfer(
                NIXL_WRITE, local_descs, remote_descs, "TgtEngineR4Pt", req_guard.handle, &opt),
            NIXL_SUCCESS);

        // Mark in-flight before postXfer so even a partial-submission error or timeout leaves
        // MR/metadata teardown deferred until after both engines stop their progress threads.
        req_guard.in_flight = true;
        nixl_status_t xfer_st = initiator.postXfer(
            NIXL_WRITE, local_descs, remote_descs, "TgtEngineR4Pt", req_guard.handle, &opt);
        const auto deadline = std::chrono::steady_clock::now() + kDeadline;
        while (xfer_st == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            xfer_st = initiator.checkXfer(req_guard.handle);
        }
        if (xfer_st == NIXL_SUCCESS) {
            req_guard.in_flight = false;
        }
        ASSERT_EQ(xfer_st, NIXL_SUCCESS);
        ASSERT_EQ(req_guard.reset(), NIXL_SUCCESS);
        EXPECT_EQ(std::memcmp(src_buf.data(), dst_buf.data(), kTotalLen), 0);

        notif_list_t notifs;
        while (notifs.empty() && std::chrono::steady_clock::now() < deadline) {
            const nixl_status_t nst = target.getNotifs(notifs);
            ASSERT_TRUE(nst == NIXL_SUCCESS || nst == NIXL_IN_PROG);
            if (notifs.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ASSERT_EQ(notifs.size(), 1u);
        EXPECT_EQ(notifs[0].first, "InitEngineL2");
        EXPECT_EQ(notifs[0].second, "notif-l2-r4-pt");

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), kDescs * 4);
        std::unordered_map<fi_addr_t, size_t> per_remote_count;
        for (const auto &op : ops) {
            ++per_remote_count[op.dest_addr];
        }
        ASSERT_EQ(per_remote_count.size(), 4u);
        for (const auto &[addr, count] : per_remote_count) {
            EXPECT_EQ(count, kDescs);
        }

        EXPECT_EQ(remote_md_guard.reset(), NIXL_SUCCESS);
        EXPECT_EQ(local_md_guard.reset(), NIXL_SUCCESS);
        EXPECT_EQ(target_md_guard.reset(), NIXL_SUCCESS);
    }
    EXPECT_EQ(trackedLiveMrCount(), 0u);
}

TEST(LibfabricRailStripingTest, EngineInFlightUnwindDefersDeregisterUntilEnginesStop) {
    // Verify the early-assertion unwind path when a transfer is still marked in-flight:
    // local/target MRs and loaded metadata stay live while engine threads shut down, then
    // DeferredTransferCleanup frees the metadata objects and closes orphaned mock MRs.
    const ScopedUnsetEnv unset_num_rails("NIXL_LIBFABRIC_NUM_RAILS");
    const ScopedUnsetEnv unset_threshold("NIXL_LIBFABRIC_STRIPING_THRESHOLD");
    const ScopedUnsetEnv unset_max_rails("NIXL_LIBFABRIC_MAX_RAILS");
    const ScopedUnsetEnv unset_rail_ids("NIXL_LIBFABRIC_RAIL_IDS");
    const ScopedUnsetEnv unset_disable_fi_more("NIXL_LIBFABRIC_DISABLE_FI_MORE");
    resetRecorder();
    g_mock_mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;

    constexpr size_t kLen = 64 * 1024;
    std::vector<uint8_t> src_buf(kLen, 0x5A);
    std::vector<uint8_t> dst_buf(kLen, 0);
    size_t live_mrs_before_engine_teardown = 0;
    size_t live_mrs_after_engines_stop = 0;

    {
        DeferredTransferCleanup deferred;
        struct PostEngineTeardownProbe {
            size_t &observed_live_mrs;
            ~PostEngineTeardownProbe() { observed_live_mrs = trackedLiveMrCount(); }
        } post_engine_probe{live_mrs_after_engines_stop};

        nixl_b_params_t params;
        nixlBackendInitParams tgt_cfg;
        tgt_cfg.localAgent = "TgtUnwindR4";
        tgt_cfg.type = "LIBFABRIC";
        tgt_cfg.customParams = &params;
        tgt_cfg.enableProgTh = true;
        tgt_cfg.pthrDelay = 10;
        g_mock_num_rails = 4;
        nixlLibfabricEngine target(&tgt_cfg);
        ASSERT_FALSE(target.getInitErr());
        ScopedDeregisterMem target_md_guard(
            target, deferred.in_flight, deferred.target_md, deferred.close_orphaned_mrs);

        nixlBackendInitParams init_cfg;
        init_cfg.localAgent = "InitUnwindL2";
        init_cfg.type = "LIBFABRIC";
        init_cfg.customParams = &params;
        init_cfg.enableProgTh = true;
        init_cfg.pthrDelay = 10;
        g_mock_num_rails = 2;
        nixlLibfabricEngine initiator(&init_cfg);
        ASSERT_FALSE(initiator.getInitErr());
        ScopedDeregisterMem local_md_guard(
            initiator, deferred.in_flight, deferred.local_md, deferred.close_orphaned_mrs);
        ScopedUnloadMD remote_md_guard(initiator, deferred.in_flight, deferred.remote_md);
        ScopedReqH req_guard(initiator, deferred.in_flight, deferred.req);

        std::string init_conn;
        std::string tgt_conn;
        ASSERT_EQ(initiator.getConnInfo(init_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.getConnInfo(tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteConnInfo("TgtUnwindR4", tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.loadRemoteConnInfo("InitUnwindL2", init_conn), NIXL_SUCCESS);
        notif_list_t drain_notifs;
        target.getNotifs(drain_notifs);
        ASSERT_EQ(initiator.connect("TgtUnwindR4"), NIXL_SUCCESS);

        nixlBlobDesc src_reg{reinterpret_cast<uintptr_t>(src_buf.data()), kLen, 0};
        ASSERT_EQ(initiator.registerMem(src_reg, DRAM_SEG, local_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc dst_reg{reinterpret_cast<uintptr_t>(dst_buf.data()), kLen, 0};
        ASSERT_EQ(target.registerMem(dst_reg, DRAM_SEG, target_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc remote_blob = dst_reg;
        ASSERT_EQ(target.getPublicData(target_md_guard.md, remote_blob.metaInfo), NIXL_SUCCESS);
        ASSERT_EQ(
            initiator.loadRemoteMD(remote_blob, DRAM_SEG, "TgtUnwindR4", remote_md_guard.md),
            NIXL_SUCCESS);

        nixl_meta_dlist_t local_descs(DRAM_SEG);
        nixl_meta_dlist_t remote_descs(DRAM_SEG);
        nixlMetaDesc ld{reinterpret_cast<uintptr_t>(src_buf.data()), kLen, 0, local_md_guard.md};
        nixlMetaDesc rd{reinterpret_cast<uintptr_t>(dst_buf.data()), kLen, 0, remote_md_guard.md};
        local_descs.addDesc(ld);
        remote_descs.addDesc(rd);

        ASSERT_EQ(initiator.prepXfer(
                      NIXL_WRITE, local_descs, remote_descs, "TgtUnwindR4", req_guard.handle),
                  NIXL_SUCCESS);
        req_guard.in_flight = true;
        const nixl_status_t st = initiator.postXfer(
            NIXL_WRITE, local_descs, remote_descs, "TgtUnwindR4", req_guard.handle);
        ASSERT_TRUE(st == NIXL_SUCCESS || st == NIXL_IN_PROG);

        // Observe tracked MRs right before simulating an early-ASSERT unwind with in_flight=true.
        // Reverse stack destruction runs guards (which defer cleanup), then ~initiator and
        // ~target (stopping progress threads while all 6 MRs remain valid), then ~deferred.
        live_mrs_before_engine_teardown = trackedLiveMrCount();
    }

    EXPECT_EQ(live_mrs_before_engine_teardown, 6u);
    EXPECT_EQ(live_mrs_after_engines_stop, 6u);
    EXPECT_EQ(trackedLiveMrCount(), 0u);
}

int
main(int argc, char **argv) {
    installRecordingLoopback();
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
