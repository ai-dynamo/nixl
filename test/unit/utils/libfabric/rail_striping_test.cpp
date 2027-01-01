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
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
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

int
mrRegattrWithUniqueKey(struct fid *fid,
                       const struct fi_mr_attr *attr,
                       uint64_t flags,
                       struct fid_mr **mr) {
    const int ret = fi_mr_regattr_stub(fid, attr, flags, mr);
    if (ret == 0 && *mr != nullptr) {
        RecorderState &r = recorder();
        const std::lock_guard<std::mutex> lock(r.mutex);
        (*mr)->key = g_next_mr_key++;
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

struct ScopedDeregisterMem {
    nixlLibfabricEngine &engine;
    nixlBackendMD *md = nullptr;

    explicit ScopedDeregisterMem(nixlLibfabricEngine &eng) : engine(eng) {}

    ~ScopedDeregisterMem() {
        if (md != nullptr) {
            EXPECT_EQ(engine.deregisterMem(md), NIXL_SUCCESS);
        }
    }

    ScopedDeregisterMem(const ScopedDeregisterMem &) = delete;
    ScopedDeregisterMem &
    operator=(const ScopedDeregisterMem &) = delete;
};

struct ScopedUnloadMD {
    nixlLibfabricEngine &engine;
    nixlBackendMD *md = nullptr;

    explicit ScopedUnloadMD(nixlLibfabricEngine &eng) : engine(eng) {}

    ~ScopedUnloadMD() {
        if (md != nullptr) {
            EXPECT_EQ(engine.unloadMD(md), NIXL_SUCCESS);
        }
    }

    ScopedUnloadMD(const ScopedUnloadMD &) = delete;
    ScopedUnloadMD &
    operator=(const ScopedUnloadMD &) = delete;
};

struct ScopedReqH {
    nixlLibfabricEngine &engine;
    nixlBackendReqH *handle = nullptr;

    explicit ScopedReqH(nixlLibfabricEngine &eng) : engine(eng) {}

    ~ScopedReqH() {
        if (handle != nullptr) {
            EXPECT_EQ(engine.releaseReqH(handle), NIXL_SUCCESS);
        }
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

TEST(LibfabricRailStripingTest, AsymmetricL2R4RotatesAcrossAllRemoteRails) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 64 * 1024;

    // Successive single-descriptor transfers (base_offset = 0, 1) keep L=2 posts per transfer
    // while rotating remote endpoints across {0, 1} then {2, 3}.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        RegisteredBuffer dst(*peers.target, kTransferSize, 0);

        for (size_t base_offset = 0; base_offset < 2; ++base_offset) {
            resetRecorder();
            src.fillPattern(static_cast<uint8_t>(0x11 + base_offset * 0x20));
            std::memset(dst.payload, 0, kTransferSize);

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
                          /*remote_selected_endpoints=*/{0, 1, 2, 3},
                          peers.initiator_to_target_addrs,
                          static_cast<uint16_t>(10 + base_offset),
                          /*remote_cq_data=*/true,
                          [&completions](nixl_status_t cb_status) {
                              EXPECT_EQ(cb_status, NIXL_SUCCESS);
                              ++completions;
                          },
                          submitted,
                          /*desc_idx=*/0,
                          base_offset),
                      NIXL_SUCCESS);
            peers.drainCompletions();

            ASSERT_EQ(submitted, 2u);
            ASSERT_EQ(completions, 2u);

            const auto ops = snapshotOps();
            ASSERT_EQ(ops.size(), 2u);
            for (size_t i = 0; i < 2; ++i) {
                const size_t expected_remote = (base_offset * 2 + i) % 4;
                EXPECT_EQ(peers.initiator_ep_to_rail.at(ops[i].src_ep), i);
                EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr), expected_remote);
                EXPECT_EQ(ops[i].remote_key, dst.keys[expected_remote]);
                EXPECT_EQ(ops[i].len, kTransferSize / 2);
                EXPECT_EQ(ops[i].local_addr, src.payload + i * (kTransferSize / 2));
                EXPECT_EQ(ops[i].remote_addr,
                          reinterpret_cast<uint64_t>(dst.payload) + i * (kTransferSize / 2));
                EXPECT_EQ(ops[i].flags & FI_MORE, 0u);
            }
            dst.verifyGuardsIntact();
            EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
        }

        for (size_t r = 0; r < 4; ++r) {
            EXPECT_EQ(peers.remote_writes_per_target_rail[r], 1u) << "remote rail " << r;
        }
    }

    // Multiple descriptors in one transfer (fixed base_offset, desc_idx = 0, 1) also rotate
    // across all 4 remote rails while posting L=2 writes per descriptor.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize * 2, 0);
        src.fillPattern(0x41);
        RegisteredBuffer dst(*peers.target, kTransferSize * 2, 0);

        size_t completions = 0;
        for (int desc_idx = 0; desc_idx < 2; ++desc_idx) {
            size_t submitted = 0;
            const size_t off = static_cast<size_t>(desc_idx) * kTransferSize;
            ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                          nixlLibfabricReq::WRITE,
                          src.payload + off,
                          kTransferSize,
                          reinterpret_cast<uint64_t>(dst.payload + off),
                          reinterpret_cast<uint64_t>(dst.payload),
                          /*selected_rails=*/{0, 1},
                          src.mrs,
                          dst.keys,
                          /*remote_selected_endpoints=*/{0, 1, 2, 3},
                          peers.initiator_to_target_addrs,
                          /*xfer_id=*/20,
                          /*remote_cq_data=*/true,
                          [&completions](nixl_status_t cb_status) {
                              EXPECT_EQ(cb_status, NIXL_SUCCESS);
                              ++completions;
                          },
                          submitted,
                          desc_idx,
                          /*base_offset=*/std::numeric_limits<size_t>::max()),
                      NIXL_SUCCESS);
            EXPECT_EQ(submitted, 2u);
        }
        peers.drainCompletions();
        EXPECT_EQ(completions, 4u);
        for (size_t r = 0; r < 4; ++r) {
            EXPECT_EQ(peers.remote_writes_per_target_rail[r], 1u) << "remote rail " << r;
        }
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize * 2), 0);
    }
}

TEST(LibfabricRailStripingTest, AsymmetricL2R4NonZeroRemoteRailSubset) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 32 * 1024;
    const std::vector<size_t> kRemoteSubset = {2, 3, 5, 7};

    resetRecorder();
    PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/8, kThreshold);
    RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
    RegisteredBuffer dst(*peers.target, kTransferSize, 0);

    for (size_t base_offset = 0; base_offset < 2; ++base_offset) {
        resetRecorder();
        src.fillPattern(static_cast<uint8_t>(0x33 + base_offset));
        std::memset(dst.payload, 0, kTransferSize);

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
                      kRemoteSubset,
                      peers.initiator_to_target_addrs,
                      static_cast<uint16_t>(30 + base_offset),
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      base_offset),
                  NIXL_SUCCESS);
        peers.drainCompletions();
        EXPECT_EQ(submitted, 2u);
        EXPECT_EQ(completions, 2u);

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 2u);
        for (size_t i = 0; i < 2; ++i) {
            const size_t expected_ep = kRemoteSubset[(base_offset * 2 + i) % kRemoteSubset.size()];
            EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr), expected_ep);
            EXPECT_EQ(ops[i].remote_key, dst.keys[expected_ep]);
        }
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }

    for (size_t r = 0; r < 8; ++r) {
        const bool in_subset = (r == 2 || r == 3 || r == 5 || r == 7);
        EXPECT_EQ(peers.remote_writes_per_target_rail[r], in_subset ? 1u : 0u) << "rail " << r;
    }
}

TEST(LibfabricRailStripingTest, AsymmetricL2R3BalancedAcrossLocalAndRemoteRails) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 16 * 1024 + 7; // odd remainder across L=2 rails

    resetRecorder();
    PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/3, kThreshold);
    RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
    RegisteredBuffer dst(*peers.target, kTransferSize, 0);

    std::array<size_t, 2> local_bytes = {0, 0};
    std::array<size_t, 2> local_ops = {0, 0};
    std::array<size_t, 3> remote_ops = {0, 0, 0};

    // Over 3 successive transfers (base_offset = 0, 1, 2), each local rail sends 3 chunks
    // (balanced 50/50) and each remote rail receives 2 chunks (balanced 1/3 each).
    for (size_t base_offset = 0; base_offset < 3; ++base_offset) {
        resetRecorder();
        src.fillPattern(static_cast<uint8_t>(0x71 + base_offset * 13));
        std::memset(dst.payload, 0, kTransferSize);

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
                      /*remote_selected_endpoints=*/{0, 1, 2},
                      peers.initiator_to_target_addrs,
                      static_cast<uint16_t>(40 + base_offset),
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      base_offset),
                  NIXL_SUCCESS);
        peers.drainCompletions();
        ASSERT_EQ(submitted, 2u);
        ASSERT_EQ(completions, 2u);

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 2u);
        size_t sum_len = 0;
        for (size_t i = 0; i < 2; ++i) {
            const size_t local_rail = peers.initiator_ep_to_rail.at(ops[i].src_ep);
            const size_t remote_rail = peers.dest_addr_to_target_rail.at(ops[i].dest_addr);
            EXPECT_EQ(local_rail, i);
            EXPECT_EQ(remote_rail, (base_offset * 2 + i) % 3);
            local_ops[local_rail] += 1;
            local_bytes[local_rail] += ops[i].len;
            remote_ops[remote_rail] += 1;
            sum_len += ops[i].len;
        }
        EXPECT_EQ(sum_len, kTransferSize);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }

    EXPECT_EQ(local_ops[0], 3u);
    EXPECT_EQ(local_ops[1], 3u);
    EXPECT_EQ(local_bytes[0], 3u * (kTransferSize / 2));
    EXPECT_EQ(local_bytes[1], 3u * (kTransferSize / 2 + kTransferSize % 2));
    for (size_t r = 0; r < 3; ++r) {
        EXPECT_EQ(remote_ops[r], 2u) << "remote rail " << r;
        EXPECT_EQ(peers.remote_writes_per_target_rail[r], 2u) << "target rail " << r;
    }

    // Overflow-safe modulo check: on 64-bit platforms SIZE_MAX % 3 == 0, so
    // ((SIZE_MAX % 3 + 1 % 3) % 3) * 2 % 3 == 2 -> remote endpoints {2, 0}.
    // Naive (base_offset + desc_idx) would wrap to 0 and hit {0, 1}.
    {
        resetRecorder();
        src.fillPattern(0x99);
        std::memset(dst.payload, 0, kTransferSize);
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
                      /*remote_selected_endpoints=*/{0, 1, 2},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/49,
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/1,
                      /*base_offset=*/std::numeric_limits<size_t>::max()),
                  NIXL_SUCCESS);
        peers.drainCompletions();
        ASSERT_EQ(submitted, 2u);
        ASSERT_EQ(completions, 2u);
        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 2u);
        const size_t expected_start = (((std::numeric_limits<size_t>::max() % 3) + 1) % 3 * 2) % 3;
        EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[0].dest_addr), expected_start);
        EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[1].dest_addr), (expected_start + 1) % 3);
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }
}

TEST(LibfabricRailStripingTest, AsymmetricL1R2StaysUnstripedWithFiMoreAndL1R1) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 32 * 1024 + 3;

    // L=1, R=2: single local rail is already the bottleneck, so large descriptors stay unstriped
    // (1 write per descriptor, FI_MORE preserved) and round-robin across remote rails {0, 1}.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/1, /*target_rails=*/2, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        RegisteredBuffer dst(*peers.target, kTransferSize, 0);

        for (size_t base_offset = 0; base_offset < 2; ++base_offset) {
            resetRecorder();
            src.fillPattern(static_cast<uint8_t>(0x51 + base_offset));
            std::memset(dst.payload, 0, kTransferSize);

            size_t completions = 0;
            size_t submitted = 0;
            const bool apply_fi_more = (base_offset == 0);
            ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                          nixlLibfabricReq::WRITE,
                          src.payload,
                          kTransferSize,
                          reinterpret_cast<uint64_t>(dst.payload),
                          reinterpret_cast<uint64_t>(dst.payload),
                          /*selected_rails=*/{0},
                          src.mrs,
                          dst.keys,
                          /*remote_selected_endpoints=*/{0, 1},
                          peers.initiator_to_target_addrs,
                          static_cast<uint16_t>(100 + base_offset),
                          /*remote_cq_data=*/true,
                          [&completions](nixl_status_t cb_status) {
                              EXPECT_EQ(cb_status, NIXL_SUCCESS);
                              ++completions;
                          },
                          submitted,
                          /*desc_idx=*/0,
                          base_offset,
                          apply_fi_more),
                      NIXL_SUCCESS);
            peers.drainCompletions();

            EXPECT_EQ(submitted, 1u);
            EXPECT_EQ(completions, 1u);
            const auto ops = snapshotOps();
            ASSERT_EQ(ops.size(), 1u);
            EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[0].dest_addr), base_offset % 2);
            EXPECT_EQ(ops[0].len, kTransferSize);
            EXPECT_EQ((ops[0].flags & FI_MORE) != 0, apply_fi_more);
            dst.verifyGuardsIntact();
            EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
        }
        EXPECT_EQ(peers.remote_writes_per_target_rail[0], 1u);
        EXPECT_EQ(peers.remote_writes_per_target_rail[1], 1u);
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
        src.fillPattern(0x21);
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
                      /*base_offset=*/1),
                  NIXL_SUCCESS);
        peers.drainCompletions();

        ASSERT_EQ(submitted, 4u);
        ASSERT_EQ(completions, 4u);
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

    // L=2, R=2: symmetric striping sends 1 chunk per rail pair.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/2, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        src.fillPattern(0x27);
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
                      /*desc_idx=*/0,
                      /*base_offset=*/0),
                  NIXL_SUCCESS);
        peers.drainCompletions();

        ASSERT_EQ(submitted, 2u);
        ASSERT_EQ(completions, 2u);
        EXPECT_EQ(peers.remote_writes_per_target_rail[0], 1u);
        EXPECT_EQ(peers.remote_writes_per_target_rail[1], 1u);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
    }

    // L=3, R=2 (non-multiple L > R): rotating remote start balances {0,1,0} then {1,0,1}.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/3, /*target_rails=*/2, kThreshold);
        RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
        RegisteredBuffer dst(*peers.target, kTransferSize, 0);
        for (size_t base_offset = 0; base_offset < 2; ++base_offset) {
            resetRecorder();
            src.fillPattern(static_cast<uint8_t>(0x35 + base_offset));
            std::memset(dst.payload, 0, kTransferSize);
            size_t completions = 0;
            size_t submitted = 0;
            ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                          nixlLibfabricReq::WRITE,
                          src.payload,
                          kTransferSize,
                          reinterpret_cast<uint64_t>(dst.payload),
                          reinterpret_cast<uint64_t>(dst.payload),
                          /*selected_rails=*/{0, 1, 2},
                          src.mrs,
                          dst.keys,
                          /*remote_selected_endpoints=*/{0, 1},
                          peers.initiator_to_target_addrs,
                          static_cast<uint16_t>(210 + base_offset),
                          /*remote_cq_data=*/true,
                          [&completions](nixl_status_t cb_status) {
                              EXPECT_EQ(cb_status, NIXL_SUCCESS);
                              ++completions;
                          },
                          submitted,
                          /*desc_idx=*/0,
                          base_offset),
                      NIXL_SUCCESS);
            peers.drainCompletions();
            ASSERT_EQ(submitted, 3u);
            ASSERT_EQ(completions, 3u);
            const auto ops = snapshotOps();
            ASSERT_EQ(ops.size(), 3u);
            for (size_t i = 0; i < 3; ++i) {
                EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr),
                          (base_offset * 3 + i) % 2);
            }
            dst.verifyGuardsIntact();
            EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTransferSize), 0);
        }
        EXPECT_EQ(peers.remote_writes_per_target_rail[0], 3u);
        EXPECT_EQ(peers.remote_writes_per_target_rail[1], 3u);
    }
}

TEST(LibfabricRailStripingTest, SmallAndSubStripeCountTransfersFallbackToSingleRail) {
    // Below striping threshold stays single-rail.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, /*striping_threshold=*/4096);
        constexpr size_t kSmallSize = 2048;
        RegisteredBuffer src(*peers.initiator, kSmallSize, 0);
        src.fillPattern(0x81);
        RegisteredBuffer dst(*peers.target, kSmallSize, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kSmallSize,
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
                      /*base_offset=*/1),
                  NIXL_SUCCESS);
        peers.drainCompletions();
        EXPECT_EQ(submitted, 1u);
        EXPECT_EQ(completions, 1u);
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kSmallSize), 0);
    }

    // Transfer smaller than local rail count stays single-rail even with threshold = 1.
    {
        resetRecorder();
        PeerPair peers(/*initiator_rails=*/4, /*target_rails=*/4, /*striping_threshold=*/1);
        constexpr size_t kTinySize = 3;
        RegisteredBuffer src(*peers.initiator, kTinySize, 0);
        src.fillPattern(0x91);
        RegisteredBuffer dst(*peers.target, kTinySize, 0);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload,
                      kTinySize,
                      reinterpret_cast<uint64_t>(dst.payload),
                      reinterpret_cast<uint64_t>(dst.payload),
                      /*selected_rails=*/{0, 1, 2, 3},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2, 3},
                      peers.initiator_to_target_addrs,
                      /*xfer_id=*/302,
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
        dst.verifyGuardsIntact();
        EXPECT_EQ(std::memcmp(src.payload, dst.payload, kTinySize), 0);
    }
}

TEST(LibfabricRailStripingTest, OffsetBasedAddressingAndStripedReadL2R4) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kRegSize = 64 * 1024;
    constexpr size_t kOffset = 4096;
    constexpr size_t kTransferSize = 32 * 1024;

    PeerPair peers(/*initiator_rails=*/2,
                   /*target_rails=*/4,
                   kThreshold,
                   /*mr_mode=*/FI_MR_PROV_KEY); // offset-based addressing (no FI_MR_VIRT_ADDR)
    RegisteredBuffer src(*peers.initiator, kRegSize, 0);
    RegisteredBuffer dst(*peers.target, kRegSize, 0);
    const uint64_t remote_base = reinterpret_cast<uint64_t>(dst.payload);

    // Offset-based striped WRITE across base_offset = 0, 1 covers all 4 remote rails.
    for (size_t base_offset = 0; base_offset < 2; ++base_offset) {
        resetRecorder(remote_base);
        src.fillPattern(static_cast<uint8_t>(0xA1 + base_offset));
        std::memset(dst.payload, 0, kRegSize);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::WRITE,
                      src.payload + kOffset,
                      kTransferSize,
                      remote_base + kOffset,
                      remote_base,
                      /*selected_rails=*/{0, 1},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2, 3},
                      peers.initiator_to_target_addrs,
                      static_cast<uint16_t>(400 + base_offset),
                      /*remote_cq_data=*/true,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      base_offset),
                  NIXL_SUCCESS);
        peers.drainCompletions();
        ASSERT_EQ(submitted, 2u);
        ASSERT_EQ(completions, 2u);

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 2u);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(ops[i].remote_addr, kOffset + i * (kTransferSize / 2));
            EXPECT_EQ(peers.dest_addr_to_target_rail.at(ops[i].dest_addr),
                      (base_offset * 2 + i) % 4);
        }
        EXPECT_EQ(std::memcmp(src.payload + kOffset, dst.payload + kOffset, kTransferSize), 0);
    }

    // Offset-based striped READ across base_offset = 0, 1 covers all 4 remote rails.
    dst.fillPattern(0xB7);
    std::array<size_t, 4> read_remote_counts = {0, 0, 0, 0};
    for (size_t base_offset = 0; base_offset < 2; ++base_offset) {
        resetRecorder(remote_base);
        std::memset(src.payload, 0, kRegSize);

        size_t completions = 0;
        size_t submitted = 0;
        ASSERT_EQ(peers.initiator->prepareAndSubmitTransfer(
                      nixlLibfabricReq::READ,
                      src.payload + kOffset,
                      kTransferSize,
                      remote_base + kOffset,
                      remote_base,
                      /*selected_rails=*/{0, 1},
                      src.mrs,
                      dst.keys,
                      /*remote_selected_endpoints=*/{0, 1, 2, 3},
                      peers.initiator_to_target_addrs,
                      static_cast<uint16_t>(410 + base_offset),
                      /*remote_cq_data=*/false,
                      [&completions](nixl_status_t cb_status) {
                          EXPECT_EQ(cb_status, NIXL_SUCCESS);
                          ++completions;
                      },
                      submitted,
                      /*desc_idx=*/0,
                      base_offset),
                  NIXL_SUCCESS);
        peers.drainCompletions();
        ASSERT_EQ(submitted, 2u);
        ASSERT_EQ(completions, 2u);

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), 2u);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_FALSE(ops[i].is_write);
            EXPECT_EQ(ops[i].remote_addr, kOffset + i * (kTransferSize / 2));
            ++read_remote_counts[peers.dest_addr_to_target_rail.at(ops[i].dest_addr)];
        }
        EXPECT_EQ(std::memcmp(src.payload + kOffset, dst.payload + kOffset, kTransferSize), 0);
    }
    for (size_t r = 0; r < 4; ++r) {
        EXPECT_EQ(read_remote_counts[r], 1u) << "remote rail " << r;
    }
}

TEST(LibfabricRailStripingTest, PartialFailureAndEmptyRailValidation) {
    constexpr size_t kThreshold = 4096;
    constexpr size_t kTransferSize = 16 * 1024;
    PeerPair peers(/*initiator_rails=*/2, /*target_rails=*/4, kThreshold);
    RegisteredBuffer src(*peers.initiator, kTransferSize, 0);
    RegisteredBuffer dst(*peers.target, kTransferSize, 0);

    size_t submitted = 99;
    EXPECT_EQ(peers.initiator->prepareAndSubmitTransfer(
                  nixlLibfabricReq::WRITE,
                  src.payload,
                  kTransferSize,
                  reinterpret_cast<uint64_t>(dst.payload),
                  reinterpret_cast<uint64_t>(dst.payload),
                  /*selected_rails=*/{0, 1},
                  src.mrs,
                  dst.keys,
                  /*remote_selected_endpoints=*/{},
                  peers.initiator_to_target_addrs,
                  /*xfer_id=*/501,
                  /*remote_cq_data=*/true,
                  [](nixl_status_t) {},
                  submitted,
                  /*desc_idx=*/0,
                  /*base_offset=*/0),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(submitted, 0u);

    // Inject synchronous write failure on the second striped chunk.
    resetRecorder(/*offset_mode_base=*/0, /*fail_sync_write_idx=*/1);
    size_t completions = 0;
    EXPECT_NE(peers.initiator->prepareAndSubmitTransfer(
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
                  /*xfer_id=*/502,
                  /*remote_cq_data=*/true,
                  [&completions](nixl_status_t) { ++completions; },
                  submitted,
                  /*desc_idx=*/0,
                  /*base_offset=*/0),
              NIXL_SUCCESS);
    peers.drainCompletions();
    EXPECT_EQ(completions, 1u);
}

TEST(LibfabricRailStripingTest, EngineAsymmetricFiMoreBatchingAndL2R4StripedRotation) {
    const ScopedUnsetEnv unset_striping_threshold("NIXL_LIBFABRIC_STRIPING_THRESHOLD");
    constexpr auto kDeadline = std::chrono::seconds(10);

    // 1. L=1 initiator -> R=2 target with progress thread OFF:
    //    large descriptors (>= 128 KiB) remain unstriped (1 write per descriptor) so FI_MORE
    //    batching is preserved on the single local rail while the final post flushes.
    {
        resetRecorder();
        g_mock_mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;

        constexpr size_t kDescLen = 256 * 1024;
        constexpr size_t kDescs = 2;
        constexpr size_t kTotalLen = kDescLen * kDescs;
        std::vector<uint8_t> src_buf(kTotalLen);
        for (size_t i = 0; i < kTotalLen; ++i) {
            src_buf[i] = static_cast<uint8_t>((0x37 + i * 17u) & 0xFFu);
        }
        std::vector<uint8_t> dst_buf(kTotalLen, 0);

        nixl_b_params_t params;
        nixlBackendInitParams tgt_cfg;
        tgt_cfg.localAgent = "TgtEngineR2";
        tgt_cfg.type = "LIBFABRIC";
        tgt_cfg.customParams = &params;
        tgt_cfg.enableProgTh = false;
        g_mock_num_rails = 2;
        nixlLibfabricEngine target(&tgt_cfg);
        ASSERT_FALSE(target.getInitErr());
        ScopedDeregisterMem target_md_guard(target);

        nixlBackendInitParams init_cfg;
        init_cfg.localAgent = "InitEngineL1";
        init_cfg.type = "LIBFABRIC";
        init_cfg.customParams = &params;
        init_cfg.enableProgTh = false;
        g_mock_num_rails = 1;
        nixlLibfabricEngine initiator(&init_cfg);
        ASSERT_FALSE(initiator.getInitErr());
        ScopedDeregisterMem local_md_guard(initiator);
        ScopedUnloadMD remote_md_guard(initiator);

        std::string init_conn, tgt_conn;
        ASSERT_EQ(initiator.getConnInfo(init_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.getConnInfo(tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteConnInfo("TgtEngineR2", tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.loadRemoteConnInfo("InitEngineL1", init_conn), NIXL_SUCCESS);
        notif_list_t drain_notifs;
        target.getNotifs(drain_notifs);
        ASSERT_EQ(initiator.connect("TgtEngineR2"), NIXL_SUCCESS);

        nixlBlobDesc src_reg{reinterpret_cast<uintptr_t>(src_buf.data()), kTotalLen, 0};
        nixlBlobDesc dst_reg{reinterpret_cast<uintptr_t>(dst_buf.data()), kTotalLen, 0};
        ASSERT_EQ(initiator.registerMem(src_reg, DRAM_SEG, local_md_guard.md), NIXL_SUCCESS);
        ASSERT_EQ(target.registerMem(dst_reg, DRAM_SEG, target_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc remote_blob = dst_reg;
        ASSERT_EQ(target.getPublicData(target_md_guard.md, remote_blob.metaInfo), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteMD(remote_blob, DRAM_SEG, "TgtEngineR2", remote_md_guard.md),
                  NIXL_SUCCESS);

        nixl_meta_dlist_t local_descs(DRAM_SEG);
        nixl_meta_dlist_t remote_descs(DRAM_SEG);
        for (size_t k = 0; k < kDescs; ++k) {
            local_descs.addDesc({reinterpret_cast<uintptr_t>(src_buf.data() + k * kDescLen),
                                 kDescLen,
                                 0,
                                 local_md_guard.md});
            remote_descs.addDesc({reinterpret_cast<uintptr_t>(dst_buf.data() + k * kDescLen),
                                  kDescLen,
                                  0,
                                  remote_md_guard.md});
        }

        nixl_opt_b_args_t opt;
        opt.hasNotif = true;
        opt.notifMsg = "notif-l1-r2-fimore";
        ScopedReqH req_guard(initiator);
        ASSERT_EQ(initiator.prepXfer(
                      NIXL_WRITE, local_descs, remote_descs, "TgtEngineR2", req_guard.handle, &opt),
                  NIXL_SUCCESS);

        nixl_status_t xfer_st = initiator.postXfer(
            NIXL_WRITE, local_descs, remote_descs, "TgtEngineR2", req_guard.handle, &opt);
        const auto deadline = std::chrono::steady_clock::now() + kDeadline;
        while (xfer_st == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            xfer_st = initiator.checkXfer(req_guard.handle);
        }
        ASSERT_EQ(xfer_st, NIXL_SUCCESS);
        EXPECT_EQ(std::memcmp(src_buf.data(), dst_buf.data(), kTotalLen), 0);

        notif_list_t notifs;
        while (notifs.empty() && std::chrono::steady_clock::now() < deadline) {
            const nixl_status_t nst = target.getNotifs(notifs);
            ASSERT_TRUE(nst == NIXL_SUCCESS || nst == NIXL_IN_PROG);
        }
        ASSERT_EQ(notifs.size(), 1u);
        EXPECT_EQ(notifs[0].second, "notif-l1-r2-fimore");

        const auto ops = snapshotOps();
        ASSERT_EQ(ops.size(), kDescs);
        EXPECT_NE(ops[0].flags & FI_MORE, 0u);
        EXPECT_EQ(ops[1].flags & FI_MORE, 0u);
    }

    // 2. L=2 initiator -> R=4 target with progress thread ON:
    //    kDescs=4 striped WRITE descriptors post L=2 writes each (8 total, not 16) while rotating
    //    across all 4 remote rails (2 writes per remote rail).
    {
        resetRecorder();
        g_mock_mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;

        constexpr size_t kDescLen = 256 * 1024;
        constexpr size_t kDescs = 4;
        constexpr size_t kTotalLen = kDescLen * kDescs;
        std::vector<uint8_t> src_buf(kTotalLen);
        for (size_t i = 0; i < kTotalLen; ++i) {
            src_buf[i] = static_cast<uint8_t>((0x5B + i * 29u) & 0xFFu);
        }
        std::vector<uint8_t> dst_buf(kTotalLen, 0);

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
        ScopedDeregisterMem target_md_guard(target);

        nixlBackendInitParams init_cfg;
        init_cfg.localAgent = "InitEngineL2";
        init_cfg.type = "LIBFABRIC";
        init_cfg.customParams = &params;
        init_cfg.enableProgTh = true;
        init_cfg.pthrDelay = 10;
        g_mock_num_rails = 2;
        nixlLibfabricEngine initiator(&init_cfg);
        ASSERT_FALSE(initiator.getInitErr());
        ScopedDeregisterMem local_md_guard(initiator);
        ScopedUnloadMD remote_md_guard(initiator);

        std::string init_conn, tgt_conn;
        ASSERT_EQ(initiator.getConnInfo(init_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.getConnInfo(tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(initiator.loadRemoteConnInfo("TgtEngineR4Pt", tgt_conn), NIXL_SUCCESS);
        ASSERT_EQ(target.loadRemoteConnInfo("InitEngineL2", init_conn), NIXL_SUCCESS);
        notif_list_t drain_notifs;
        target.getNotifs(drain_notifs);
        ASSERT_EQ(initiator.connect("TgtEngineR4Pt"), NIXL_SUCCESS);

        nixlBlobDesc src_reg{reinterpret_cast<uintptr_t>(src_buf.data()), kTotalLen, 0};
        nixlBlobDesc dst_reg{reinterpret_cast<uintptr_t>(dst_buf.data()), kTotalLen, 0};
        ASSERT_EQ(initiator.registerMem(src_reg, DRAM_SEG, local_md_guard.md), NIXL_SUCCESS);
        ASSERT_EQ(target.registerMem(dst_reg, DRAM_SEG, target_md_guard.md), NIXL_SUCCESS);

        nixlBlobDesc remote_blob = dst_reg;
        ASSERT_EQ(target.getPublicData(target_md_guard.md, remote_blob.metaInfo), NIXL_SUCCESS);
        ASSERT_EQ(
            initiator.loadRemoteMD(remote_blob, DRAM_SEG, "TgtEngineR4Pt", remote_md_guard.md),
            NIXL_SUCCESS);

        nixl_meta_dlist_t local_descs(DRAM_SEG);
        nixl_meta_dlist_t remote_descs(DRAM_SEG);
        for (size_t k = 0; k < kDescs; ++k) {
            local_descs.addDesc({reinterpret_cast<uintptr_t>(src_buf.data() + k * kDescLen),
                                 kDescLen,
                                 0,
                                 local_md_guard.md});
            remote_descs.addDesc({reinterpret_cast<uintptr_t>(dst_buf.data() + k * kDescLen),
                                  kDescLen,
                                  0,
                                  remote_md_guard.md});
        }

        nixl_opt_b_args_t opt;
        opt.hasNotif = true;
        opt.notifMsg = "notif-l2-r4-pt";
        ScopedReqH req_guard(initiator);
        ASSERT_EQ(
            initiator.prepXfer(
                NIXL_WRITE, local_descs, remote_descs, "TgtEngineR4Pt", req_guard.handle, &opt),
            NIXL_SUCCESS);

        nixl_status_t xfer_st = initiator.postXfer(
            NIXL_WRITE, local_descs, remote_descs, "TgtEngineR4Pt", req_guard.handle, &opt);
        const auto deadline = std::chrono::steady_clock::now() + kDeadline;
        while (xfer_st == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            xfer_st = initiator.checkXfer(req_guard.handle);
        }
        ASSERT_EQ(xfer_st, NIXL_SUCCESS);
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
        ASSERT_EQ(ops.size(), kDescs * 2);
        std::unordered_map<fi_addr_t, size_t> per_remote_count;
        for (const auto &op : ops) {
            ++per_remote_count[op.dest_addr];
        }
        ASSERT_EQ(per_remote_count.size(), 4u);
        for (const auto &[addr, count] : per_remote_count) {
            EXPECT_EQ(count, 2u);
        }
    }
}

int
main(int argc, char **argv) {
    installRecordingLoopback();
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
