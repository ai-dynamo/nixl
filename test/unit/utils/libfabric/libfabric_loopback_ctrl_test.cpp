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

/*
 * Pure-CPU loopback control-path and data-path tests for nixlLibfabricRailManager
 * and nixlLibfabricRail using the wrapped libfabric loopback mock (libfabric_mock_loopback.h).
 *
 * Covers:
 *  - Rail initialization, connection/memory-key SerDes round-trip & error paths, AV setup/cleanup
 *  - Control messages (HANDSHAKE, BinaryNotification NOTIFICATION, XFER_ERROR) and error paths
 *  - Loopback RDMA WRITE transfers: single-rail round-robin, multi-rail striping with remainder,
 *    and FI_MORE write batching (flushWriteBatch / discardWriteBatch)
 *  - CQ error injection and propagation across local/remote completion callbacks
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/nixl_log.h"
#include "libfabric/libfabric_common.h"
#include "libfabric/libfabric_rail_manager.h"
#include "libfabric_mock_loopback.h"

namespace {

constexpr size_t kFakeRails = 4;
constexpr uint32_t kSelfAgentIdx = 42;
constexpr auto kPollDeadline = std::chrono::seconds(10);

bool
checkCond(bool cond, const std::string &msg, const char *file, int line) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << " [" << file << ":" << line << "]" << std::endl;
        return false;
    }
    return true;
}

#define CHECK_OR_RETURN(cond, msg)                           \
    do {                                                     \
        if (!checkCond((cond), (msg), __FILE__, __LINE__)) { \
            return 1;                                        \
        }                                                    \
    } while (0)

[[nodiscard]] bool
progressUntil(nixlLibfabricRailManager &mgr,
              const std::function<bool()> &done,
              size_t *error_count_out = nullptr) {
    const auto deadline = std::chrono::steady_clock::now() + kPollDeadline;
    while (!done() && (std::chrono::steady_clock::now() < deadline)) {
        const nixl_status_t st =
            mgr.progressActiveRails(nixlLibfabricRailManager::ProgressCudaDevice::SetAndRestore);
        if ((st != NIXL_SUCCESS) && (st != NIXL_IN_PROG) && (error_count_out != nullptr)) {
            ++(*error_count_out);
        }
        if (!done()) {
            std::this_thread::yield();
        }
    }
    return done();
}

void
fillPattern(std::vector<uint8_t> &buf, uint8_t seed) {
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((seed + i * 73U) & 0xFFU);
    }
}

struct loopbackConnection {
    std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> endpoints;
    std::unordered_map<size_t, std::vector<fi_addr_t>> fiAddrs;
    std::vector<char *> epNames;
};

int
setupSelfConnection(nixlLibfabricRailManager &mgr, loopbackConnection &conn) {
    std::string serialized_conn;
    CHECK_OR_RETURN(mgr.serializeConnectionInfo("loopback", serialized_conn) == NIXL_SUCCESS,
                    "serializeConnectionInfo failed");
    CHECK_OR_RETURN(!serialized_conn.empty(), "serialized connection info is empty");

    CHECK_OR_RETURN(mgr.deserializeConnectionInfo("loopback", serialized_conn, conn.endpoints) ==
                        NIXL_SUCCESS,
                    "deserializeConnectionInfo failed");
    CHECK_OR_RETURN(conn.endpoints.size() == kFakeRails, "unexpected deserialized endpoint count");

    CHECK_OR_RETURN(mgr.insertAllAddresses(
                        conn.endpoints, kSelfAgentIdx, conn.fiAddrs, conn.epNames) == NIXL_SUCCESS,
                    "insertAllAddresses failed");
    return 0;
}

int
testRailAndConnectionSetup() {
    NIXL_INFO << "  testRailAndConnectionSetup";
    mock_av_reset();
    mock_loopback_arm(-1, 0);

    nixlLibfabricRailManager mgr(/*striping_threshold=*/4096);
    nixl_b_params_t params;
    CHECK_OR_RETURN(mgr.init(params) == NIXL_SUCCESS, "rail manager init failed");
    CHECK_OR_RETURN(mgr.validateAllRailsInitialized() == NIXL_SUCCESS,
                    "validateAllRailsInitialized failed");
    CHECK_OR_RETURN(mgr.getNumRails() == kFakeRails, "unexpected rail count");

    // Verify each rail obtained a unique non-empty endpoint name from loopback epGetname.
    for (size_t r = 0; r < kFakeRails; ++r) {
        const std::string name(mgr.getRail(r).ep_name);
        CHECK_OR_RETURN(!name.empty(), "rail ep_name is empty");
        for (size_t other = 0; other < r; ++other) {
            CHECK_OR_RETURN(name != std::string(mgr.getRail(other).ep_name),
                            "duplicate rail ep_name");
        }
    }

    // Connection SerDes round-trip and negative paths.
    std::string serialized_conn;
    CHECK_OR_RETURN(mgr.serializeConnectionInfo("peer", serialized_conn) == NIXL_SUCCESS,
                    "serializeConnectionInfo failed");
    std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> endpoints;
    CHECK_OR_RETURN(mgr.deserializeConnectionInfo("peer", serialized_conn, endpoints) ==
                        NIXL_SUCCESS,
                    "deserializeConnectionInfo failed");
    CHECK_OR_RETURN(endpoints.size() == kFakeRails, "deserialized endpoint count mismatch");
    for (size_t r = 0; r < kFakeRails; ++r) {
        CHECK_OR_RETURN(
            std::memcmp(endpoints[r].data(), mgr.getRail(r).ep_name, LF_EP_NAME_MAX_LEN) == 0,
            "deserialized endpoint bytes mismatch");
    }

    std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> bad_eps;
    CHECK_OR_RETURN(mgr.deserializeConnectionInfo("wrong_prefix", serialized_conn, bad_eps) !=
                        NIXL_SUCCESS,
                    "wrong prefix should fail deserializeConnectionInfo");
    CHECK_OR_RETURN(mgr.deserializeConnectionInfo("peer", "not-a-valid-serdes-blob", bad_eps) !=
                        NIXL_SUCCESS,
                    "corrupted blob should fail deserializeConnectionInfo");

    // Address insertion, resolution, and cleanupConnection (invalid and valid).
    std::unordered_map<size_t, std::vector<fi_addr_t>> fi_addrs;
    std::vector<char *> ep_names;
    CHECK_OR_RETURN(mgr.insertAllAddresses(endpoints, kSelfAgentIdx, fi_addrs, ep_names) ==
                        NIXL_SUCCESS,
                    "insertAllAddresses failed");
    CHECK_OR_RETURN(fi_addrs.size() == kFakeRails, "fi_addrs rail count mismatch");
    for (size_t r = 0; r < kFakeRails; ++r) {
        CHECK_OR_RETURN(fi_addrs.at(r).size() == kFakeRails, "fi_addrs per-rail entry mismatch");
        for (fi_addr_t addr : fi_addrs.at(r)) {
            CHECK_OR_RETURN(mgr.getRail(r).resolveSourceAddress(addr) == kSelfAgentIdx,
                            "resolveSourceAddress mismatch");
        }
    }

    // Memory registration + key SerDes round-trip + negative paths.
    std::vector<uint8_t> buf(4096, 0xAB);
    std::vector<struct fid_mr *> mr_list;
    std::vector<uint64_t> key_list;
    std::vector<size_t> selected_rails;
    CHECK_OR_RETURN(
        mgr.registerMemory(
            buf.data(), buf.size(), DRAM_SEG, 0, "", mr_list, key_list, selected_rails) ==
            NIXL_SUCCESS,
        "registerMemory failed");
    CHECK_OR_RETURN(selected_rails.size() == kFakeRails, "expected all rails selected for DRAM");

    std::string serialized_keys;
    CHECK_OR_RETURN(mgr.serializeMemoryKeys(key_list, buf.data(), serialized_keys) == NIXL_SUCCESS,
                    "serializeMemoryKeys failed");
    std::vector<uint64_t> unpacked_keys;
    uint64_t unpacked_addr = 0;
    CHECK_OR_RETURN(mgr.deserializeMemoryKeys(
                        serialized_keys, kFakeRails, unpacked_keys, unpacked_addr) == NIXL_SUCCESS,
                    "deserializeMemoryKeys failed");
    CHECK_OR_RETURN(unpacked_keys == key_list, "unpacked memory keys mismatch");
    CHECK_OR_RETURN(unpacked_addr == reinterpret_cast<uint64_t>(buf.data()),
                    "unpacked memory address mismatch");

    CHECK_OR_RETURN(mgr.deserializeMemoryKeys(
                        "bad-serdes", kFakeRails, unpacked_keys, unpacked_addr) != NIXL_SUCCESS,
                    "corrupted key blob should fail deserializeMemoryKeys");
    CHECK_OR_RETURN(
        mgr.deserializeMemoryKeys(serialized_keys, kFakeRails + 1, unpacked_keys, unpacked_addr) !=
            NIXL_SUCCESS,
        "extra requested keys should fail deserializeMemoryKeys");

    CHECK_OR_RETURN(mgr.deregisterMemory(selected_rails, mr_list, DRAM_SEG, 0) == NIXL_SUCCESS,
                    "deregisterMemory failed");

    // cleanupConnection rejects wrong vector size and clears valid per-rail addresses.
    const std::vector<fi_addr_t> wrong_size_addrs(1, fi_addrs.at(0)[0]);
    CHECK_OR_RETURN(mgr.cleanupConnection(wrong_size_addrs) == NIXL_ERR_INVALID_PARAM,
                    "cleanupConnection must reject mismatched vector size");

    std::vector<fi_addr_t> diag_addrs(kFakeRails, FI_ADDR_UNSPEC);
    for (size_t r = 0; r < kFakeRails; ++r) {
        diag_addrs[r] = fi_addrs.at(r)[r];
    }
    CHECK_OR_RETURN(mgr.cleanupConnection(diag_addrs) == NIXL_SUCCESS, "cleanupConnection failed");
    for (size_t r = 0; r < kFakeRails; ++r) {
        CHECK_OR_RETURN(mgr.getRail(r).resolveSourceAddress(diag_addrs[r]) ==
                            nixlLibfabricRail::kUnknownAgentIdx,
                        "address still resolved after cleanupConnection");
    }

    return 0;
}

int
testLoopbackControlMessages() {
    NIXL_INFO << "  testLoopbackControlMessages";
    mock_av_reset();
    mock_loopback_arm(-1, 0);

    nixlLibfabricRailManager mgr(/*striping_threshold=*/4096);
    nixl_b_params_t params;
    CHECK_OR_RETURN(mgr.init(params) == NIXL_SUCCESS, "rail manager init failed");

    loopbackConnection conn;
    if (setupSelfConnection(mgr, conn) != 0) {
        return 1;
    }

    nixlLibfabricRail &ctrl_rail = mgr.getRail(0);
    const fi_addr_t self_ctrl_addr = conn.fiAddrs.at(0)[0];

    // 1. HANDSHAKE control message round-trip.
    std::string rx_handshake;
    bool handshake_send_done = false;
    ctrl_rail.setHandshakeCallback(
        [&rx_handshake](const std::string &payload) { rx_handshake = payload; });

    const std::string hs_payload = "nixl-lf-handshake-v2";
    nixlLibfabricReq *hs_req =
        ctrl_rail.allocateControlRequest(hs_payload.size(), LibfabricUtils::getNextXferId());
    CHECK_OR_RETURN(hs_req != nullptr, "allocateControlRequest for handshake failed");
    std::memcpy(hs_req->buffer, hs_payload.data(), hs_payload.size());
    CHECK_OR_RETURN(mgr.postControlMessage(nixlLibfabricRailManager::ControlMessageType::HANDSHAKE,
                                           hs_req,
                                           self_ctrl_addr,
                                           [&handshake_send_done](nixl_status_t st) {
                                               handshake_send_done = (st == NIXL_SUCCESS);
                                           }) == NIXL_SUCCESS,
                    "postControlMessage(HANDSHAKE) failed");
    CHECK_OR_RETURN(
        progressUntil(mgr, [&]() { return handshake_send_done && !rx_handshake.empty(); }),
        "handshake control message did not complete");
    CHECK_OR_RETURN(rx_handshake == hs_payload, "handshake payload mismatch");

    // 2. NOTIFICATION control message with BinaryNotification serialization.
    std::string rx_notif_raw;
    uint32_t rx_notif_sender = nixlLibfabricRail::kUnknownAgentIdx;
    bool notif_send_done = false;
    ctrl_rail.setNotificationCallback([&](const std::string &msg, uint32_t sender_idx) {
        rx_notif_raw = msg;
        rx_notif_sender = sender_idx;
    });

    const uint16_t notif_xfer_id = 77;
    const std::string agent_name = "LoopbackCtrlAgent";
    const std::string user_msg = "hello-libfabric-loopback";
    const std::string combined = agent_name + user_msg;

    BinaryNotification bn;
    BinaryNotificationHeader hdr{};
    hdr.notif_xfer_id = notif_xfer_id;
    hdr.notif_seq_id = 0;
    hdr.notif_seq_len = 1;
    bn.setHeader(hdr);
    bn.setMetadata(static_cast<uint32_t>(combined.size()),
                   /*expected_completions=*/4,
                   static_cast<uint16_t>(agent_name.size()));
    bn.setPayload(combined);

    const size_t wire_size =
        sizeof(BinaryNotificationHeader) + sizeof(BinaryNotificationMetadata) + combined.size();
    nixlLibfabricReq *notif_req = ctrl_rail.allocateControlRequest(wire_size, notif_xfer_id);
    CHECK_OR_RETURN(notif_req != nullptr, "allocateControlRequest for notification failed");
    const size_t written = bn.serialize(notif_req->buffer);
    CHECK_OR_RETURN(written == wire_size, "BinaryNotification serialized size mismatch");

    CHECK_OR_RETURN(
        mgr.postControlMessage(nixlLibfabricRailManager::ControlMessageType::NOTIFICATION,
                               notif_req,
                               self_ctrl_addr,
                               [&notif_send_done](nixl_status_t st) {
                                   notif_send_done = (st == NIXL_SUCCESS);
                               }) == NIXL_SUCCESS,
        "postControlMessage(NOTIFICATION) failed");
    CHECK_OR_RETURN(progressUntil(mgr, [&]() { return notif_send_done && !rx_notif_raw.empty(); }),
                    "notification control message did not complete");
    CHECK_OR_RETURN(rx_notif_sender == kSelfAgentIdx, "notification sender attribution mismatch");

    BinaryNotification decoded;
    BinaryNotification::deserialize(rx_notif_raw.data(), rx_notif_raw.size(), decoded);
    CHECK_OR_RETURN(decoded.getHeader().notif_xfer_id == notif_xfer_id,
                    "decoded notif_xfer_id mismatch");
    CHECK_OR_RETURN(decoded.getMetadata().expected_completions == 4U,
                    "decoded expected_completions mismatch");
    CHECK_OR_RETURN(decoded.getPayload().substr(0, decoded.getMetadata().agent_name_length) ==
                        agent_name,
                    "decoded agent_name mismatch");
    CHECK_OR_RETURN(decoded.getPayload().substr(decoded.getMetadata().agent_name_length) ==
                        user_msg,
                    "decoded user notification message mismatch");

    // 3. XFER_ERROR control message round-trip.
    uint16_t rx_err_xfer_id = 0;
    uint32_t rx_err_sender = nixlLibfabricRail::kUnknownAgentIdx;
    uint32_t rx_err_final_comps = 0;
    bool err_rx_seen = false;
    bool err_send_done = false;
    ctrl_rail.setXferErrorCallback(
        [&](uint16_t xfer_id, uint32_t sender_idx, uint32_t final_comps) {
            rx_err_xfer_id = xfer_id;
            rx_err_sender = sender_idx;
            rx_err_final_comps = final_comps;
            err_rx_seen = true;
        });

    const uint16_t failed_xfer_id = 123;
    const XferErrorPayload err_payload{3U};
    nixlLibfabricReq *err_req =
        ctrl_rail.allocateControlRequest(sizeof(err_payload), failed_xfer_id);
    CHECK_OR_RETURN(err_req != nullptr, "allocateControlRequest for xfer error failed");
    std::memcpy(err_req->buffer, &err_payload, sizeof(err_payload));
    CHECK_OR_RETURN(mgr.postControlMessage(nixlLibfabricRailManager::ControlMessageType::XFER_ERROR,
                                           err_req,
                                           self_ctrl_addr,
                                           [&err_send_done](nixl_status_t st) {
                                               err_send_done = (st == NIXL_SUCCESS);
                                           }) == NIXL_SUCCESS,
                    "postControlMessage(XFER_ERROR) failed");
    CHECK_OR_RETURN(progressUntil(mgr, [&]() { return err_send_done && err_rx_seen; }),
                    "XFER_ERROR control message did not complete");
    CHECK_OR_RETURN(rx_err_xfer_id == failed_xfer_id, "XFER_ERROR xfer_id mismatch");
    CHECK_OR_RETURN(rx_err_sender == kSelfAgentIdx, "XFER_ERROR sender mismatch");
    CHECK_OR_RETURN(rx_err_final_comps == 3U, "XFER_ERROR final_completions mismatch");

    // 4. Control-path negative / error tests.
    CHECK_OR_RETURN(
        mgr.postControlMessage(nixlLibfabricRailManager::ControlMessageType::NOTIFICATION,
                               nullptr,
                               self_ctrl_addr) == NIXL_ERR_INVALID_PARAM,
        "postControlMessage must reject nullptr request");

    // Sending to FI_ADDR_NOTAVAIL fails with NIXL_ERR_BACKEND and releases the request.
    nixlLibfabricReq *bad_dest_req =
        ctrl_rail.allocateControlRequest(16, LibfabricUtils::getNextXferId());
    CHECK_OR_RETURN(bad_dest_req != nullptr, "allocateControlRequest for bad dest failed");
    std::memset(bad_dest_req->buffer, 0xEE, 16);
    CHECK_OR_RETURN(mgr.postControlMessage(nixlLibfabricRailManager::ControlMessageType::HANDSHAKE,
                                           bad_dest_req,
                                           FI_ADDR_NOTAVAIL) == NIXL_ERR_BACKEND,
                    "postControlMessage to FI_ADDR_NOTAVAIL must return NIXL_ERR_BACKEND");

    // Truncated (< 4 byte) HANDSHAKE payload triggers NIXL_ERR_BACKEND in CQ recv processing.
    nixlLibfabricReq *short_hs_req =
        ctrl_rail.allocateControlRequest(2, LibfabricUtils::getNextXferId());
    CHECK_OR_RETURN(short_hs_req != nullptr, "allocateControlRequest for short handshake failed");
    std::memcpy(short_hs_req->buffer, "hi", 2);
    CHECK_OR_RETURN(mgr.postControlMessage(nixlLibfabricRailManager::ControlMessageType::HANDSHAKE,
                                           short_hs_req,
                                           self_ctrl_addr) == NIXL_SUCCESS,
                    "postControlMessage for short handshake failed");

    size_t rx_errors = 0;
    CHECK_OR_RETURN(progressUntil(
                        mgr, [&]() { return mock_loopback_settled(); }, &rx_errors),
                    "CQ did not settle after truncated handshake");
    CHECK_OR_RETURN(rx_errors >= 1U, "truncated handshake did not report CQ processing error");

    ctrl_rail.setHandshakeCallback(nullptr);
    ctrl_rail.setNotificationCallback(nullptr);
    ctrl_rail.setXferErrorCallback(nullptr);
    return 0;
}

int
testLoopbackWriteSingleStripedAndBatch() {
    NIXL_INFO << "  testLoopbackWriteSingleStripedAndBatch";
    mock_av_reset();
    mock_loopback_arm(-1, 0);

    constexpr size_t kStripingThreshold = 4096;
    nixlLibfabricRailManager mgr(kStripingThreshold);
    nixl_b_params_t params;
    CHECK_OR_RETURN(mgr.init(params) == NIXL_SUCCESS, "rail manager init failed");

    loopbackConnection conn;
    if (setupSelfConnection(mgr, conn) != 0) {
        return 1;
    }

    constexpr size_t kTotalBufSize = 32 * 1024;
    std::vector<uint8_t> src(kTotalBufSize, 0);
    std::vector<uint8_t> dst(kTotalBufSize, 0);

    std::vector<struct fid_mr *> src_mrs;
    std::vector<uint64_t> src_keys;
    std::vector<size_t> src_rails;
    CHECK_OR_RETURN(
        mgr.registerMemory(src.data(), src.size(), DRAM_SEG, 0, "", src_mrs, src_keys, src_rails) ==
            NIXL_SUCCESS,
        "registerMemory(src) failed");

    std::vector<struct fid_mr *> dst_mrs;
    std::vector<uint64_t> dst_keys;
    std::vector<size_t> dst_rails;
    CHECK_OR_RETURN(
        mgr.registerMemory(dst.data(), dst.size(), DRAM_SEG, 0, "", dst_mrs, dst_keys, dst_rails) ==
            NIXL_SUCCESS,
        "registerMemory(dst) failed");

    std::mutex remote_mutex;
    std::vector<std::pair<uint16_t, uint32_t>> remote_writes;
    for (size_t r = 0; r < kFakeRails; ++r) {
        mgr.getRail(r).setXferIdCallback([&](uint64_t imm_data, uint32_t agent_idx) {
            std::lock_guard<std::mutex> lock(remote_mutex);
            remote_writes.emplace_back(static_cast<uint16_t>(NIXL_GET_XFER_ID_FROM_IMM(imm_data)),
                                       agent_idx);
        });
    }

    // 1. Non-striped single-rail WRITE (< striping threshold).
    constexpr size_t kSmallSize = 1024;
    fillPattern(src, 0x11U);
    std::fill(dst.begin(), dst.end(), 0);

    std::atomic<size_t> local_ok{0};
    size_t submitted = 0;
    const uint16_t small_xfer_id = 301;
    CHECK_OR_RETURN(mgr.prepareAndSubmitTransfer(
                        nixlLibfabricReq::WRITE,
                        src.data(),
                        kSmallSize,
                        reinterpret_cast<uint64_t>(dst.data()),
                        reinterpret_cast<uint64_t>(dst.data()),
                        src_rails,
                        src_mrs,
                        dst_keys,
                        dst_rails,
                        conn.fiAddrs,
                        small_xfer_id,
                        [&local_ok](nixl_status_t st) {
                            if (st == NIXL_SUCCESS) {
                                local_ok.fetch_add(1);
                            }
                        },
                        submitted,
                        /*desc_idx=*/0,
                        mgr.reserveBaseOffset()) == NIXL_SUCCESS,
                    "non-striped prepareAndSubmitTransfer failed");
    CHECK_OR_RETURN(submitted == 1U, "non-striped WRITE must submit exactly 1 request");

    CHECK_OR_RETURN(progressUntil(mgr,
                                  [&]() {
                                      std::lock_guard<std::mutex> lock(remote_mutex);
                                      return (local_ok.load() == 1U) &&
                                          (remote_writes.size() == 1U) && mock_loopback_settled();
                                  }),
                    "non-striped WRITE did not complete");
    CHECK_OR_RETURN(std::memcmp(dst.data(), src.data(), kSmallSize) == 0,
                    "non-striped WRITE data mismatch");
    CHECK_OR_RETURN(dst[kSmallSize] == 0U, "non-striped WRITE overwrote past end of range");
    CHECK_OR_RETURN(remote_writes[0].first == small_xfer_id &&
                        remote_writes[0].second == kSelfAgentIdx,
                    "non-striped remote write completion attribution mismatch");

    // 2. Multi-rail striped WRITE (>= striping threshold) with non-divisible remainder.
    constexpr size_t kStripedSize = 16384 + 137;
    fillPattern(src, 0x5AU);
    std::fill(dst.begin(), dst.end(), 0);
    local_ok.store(0);
    remote_writes.clear();

    const uint16_t striped_xfer_id = 302;
    CHECK_OR_RETURN(mgr.prepareAndSubmitTransfer(
                        nixlLibfabricReq::WRITE,
                        src.data(),
                        kStripedSize,
                        reinterpret_cast<uint64_t>(dst.data()),
                        reinterpret_cast<uint64_t>(dst.data()),
                        src_rails,
                        src_mrs,
                        dst_keys,
                        dst_rails,
                        conn.fiAddrs,
                        striped_xfer_id,
                        [&local_ok](nixl_status_t st) {
                            if (st == NIXL_SUCCESS) {
                                local_ok.fetch_add(1);
                            }
                        },
                        submitted,
                        /*desc_idx=*/0,
                        mgr.reserveBaseOffset()) == NIXL_SUCCESS,
                    "striped prepareAndSubmitTransfer failed");
    CHECK_OR_RETURN(submitted == kFakeRails, "striped WRITE must submit across all rails");

    CHECK_OR_RETURN(progressUntil(mgr,
                                  [&]() {
                                      std::lock_guard<std::mutex> lock(remote_mutex);
                                      return (local_ok.load() == kFakeRails) &&
                                          (remote_writes.size() == kFakeRails) &&
                                          mock_loopback_settled();
                                  }),
                    "striped WRITE did not complete");
    CHECK_OR_RETURN(std::memcmp(dst.data(), src.data(), kStripedSize) == 0,
                    "striped WRITE data mismatch");
    CHECK_OR_RETURN(dst[kStripedSize] == 0U, "striped WRITE overwrote past end of range");
    for (const auto &[rx_id, rx_agent] : remote_writes) {
        CHECK_OR_RETURN(rx_id == striped_xfer_id && rx_agent == kSelfAgentIdx,
                        "striped remote write completion attribution mismatch");
    }

    // 3. FI_MORE write batching: queue 3 descriptors, flush on the 4th, verify all 4 copy.
    constexpr size_t kBatchCount = 4;
    constexpr size_t kBatchChunk = 512;
    fillPattern(src, 0xC3U);
    std::fill(dst.begin(), dst.end(), 0);
    local_ok.store(0);
    remote_writes.clear();

    nixlLibfabricWriteBatch batch{};
    const size_t batch_base_offset = mgr.reserveBaseOffset();
    const uint16_t batch_xfer_id = 303;
    size_t total_batch_posted = 0;

    for (size_t i = 0; i < kBatchCount; ++i) {
        const bool keep_batching = (i + 1U) < kBatchCount;
        size_t step_submitted = 0;
        CHECK_OR_RETURN(mgr.prepareAndSubmitTransfer(
                            nixlLibfabricReq::WRITE,
                            src.data() + i * kBatchChunk,
                            kBatchChunk,
                            reinterpret_cast<uint64_t>(dst.data() + i * kBatchChunk),
                            reinterpret_cast<uint64_t>(dst.data()),
                            src_rails,
                            src_mrs,
                            dst_keys,
                            dst_rails,
                            conn.fiAddrs,
                            batch_xfer_id,
                            [&local_ok](nixl_status_t st) {
                                if (st == NIXL_SUCCESS) {
                                    local_ok.fetch_add(1);
                                }
                            },
                            step_submitted,
                            static_cast<int>(i),
                            batch_base_offset,
                            /*apply_fi_more=*/keep_batching,
                            /*device_id=*/-1,
                            /*is_cuda_vram=*/false,
                            &batch) == NIXL_SUCCESS,
                        "batched prepareAndSubmitTransfer failed");
        total_batch_posted += step_submitted;
        if (keep_batching) {
            CHECK_OR_RETURN(batch.count == (i + 1U), "expected write to remain buffered in batch");
        } else {
            CHECK_OR_RETURN(batch.count == 0U, "expected batch to flush on final descriptor");
        }
    }
    CHECK_OR_RETURN(total_batch_posted == kBatchCount, "unexpected batched post count");
    CHECK_OR_RETURN(progressUntil(mgr,
                                  [&]() {
                                      std::lock_guard<std::mutex> lock(remote_mutex);
                                      return (local_ok.load() == kBatchCount) &&
                                          (remote_writes.size() == kBatchCount) &&
                                          mock_loopback_settled();
                                  }),
                    "batched WRITE did not complete");
    CHECK_OR_RETURN(std::memcmp(dst.data(), src.data(), kBatchCount * kBatchChunk) == 0,
                    "batched WRITE data mismatch");

    // 4. discardWriteBatch cleanly empties an unflushed batch without posting it.
    size_t discard_submitted = 0;
    CHECK_OR_RETURN(mgr.prepareAndSubmitTransfer(nixlLibfabricReq::WRITE,
                                                 src.data(),
                                                 kBatchChunk,
                                                 reinterpret_cast<uint64_t>(dst.data()),
                                                 reinterpret_cast<uint64_t>(dst.data()),
                                                 src_rails,
                                                 src_mrs,
                                                 dst_keys,
                                                 dst_rails,
                                                 conn.fiAddrs,
                                                 /*xfer_id=*/304,
                                                 nullptr,
                                                 discard_submitted,
                                                 /*desc_idx=*/0,
                                                 mgr.reserveBaseOffset(),
                                                 /*apply_fi_more=*/true,
                                                 /*device_id=*/-1,
                                                 /*is_cuda_vram=*/false,
                                                 &batch) == NIXL_SUCCESS,
                    "prepareAndSubmitTransfer for discard batch failed");
    CHECK_OR_RETURN(batch.count == 1U && discard_submitted == 0U,
                    "discard test write should be buffered, not posted");
    mgr.discardWriteBatch(batch);
    CHECK_OR_RETURN(batch.count == 0U, "discardWriteBatch must empty the batch");

    for (size_t r = 0; r < kFakeRails; ++r) {
        mgr.getRail(r).setXferIdCallback(nullptr);
    }
    CHECK_OR_RETURN(mgr.deregisterMemory(src_rails, src_mrs, DRAM_SEG, 0) == NIXL_SUCCESS,
                    "deregisterMemory(src) failed");
    CHECK_OR_RETURN(mgr.deregisterMemory(dst_rails, dst_mrs, DRAM_SEG, 0) == NIXL_SUCCESS,
                    "deregisterMemory(dst) failed");
    return 0;
}

int
testCqErrorPropagationAndValidationErrors() {
    NIXL_INFO << "  testCqErrorPropagationAndValidationErrors";
    mock_av_reset();

    constexpr size_t kStripingThreshold = 4096;
    nixlLibfabricRailManager mgr(kStripingThreshold);
    nixl_b_params_t params;
    CHECK_OR_RETURN(mgr.init(params) == NIXL_SUCCESS, "rail manager init failed");

    loopbackConnection conn;
    if (setupSelfConnection(mgr, conn) != 0) {
        return 1;
    }

    constexpr size_t kTotalSize = 16 * 1024;
    constexpr size_t kChunkSize = kTotalSize / kFakeRails;
    std::vector<uint8_t> src(kTotalSize, 0x7EU);
    std::vector<uint8_t> dst(kTotalSize, 0x00U);

    std::vector<struct fid_mr *> src_mrs;
    std::vector<uint64_t> src_keys;
    std::vector<size_t> src_rails;
    CHECK_OR_RETURN(
        mgr.registerMemory(src.data(), src.size(), DRAM_SEG, 0, "", src_mrs, src_keys, src_rails) ==
            NIXL_SUCCESS,
        "registerMemory(src) failed");

    std::vector<struct fid_mr *> dst_mrs;
    std::vector<uint64_t> dst_keys;
    std::vector<size_t> dst_rails;
    CHECK_OR_RETURN(
        mgr.registerMemory(dst.data(), dst.size(), DRAM_SEG, 0, "", dst_mrs, dst_keys, dst_rails) ==
            NIXL_SUCCESS,
        "registerMemory(dst) failed");

    // Validation error checks.
    std::vector<struct fid_mr *> bad_mrs;
    std::vector<uint64_t> bad_keys;
    std::vector<size_t> bad_rails;
    CHECK_OR_RETURN(
        mgr.registerMemory(nullptr, kTotalSize, DRAM_SEG, 0, "", bad_mrs, bad_keys, bad_rails) ==
            NIXL_ERR_INVALID_PARAM,
        "registerMemory(nullptr) must fail with NIXL_ERR_INVALID_PARAM");
    CHECK_OR_RETURN(mgr.deregisterMemory({}, src_mrs, DRAM_SEG, 0) == NIXL_ERR_INVALID_PARAM,
                    "deregisterMemory(empty rails) must fail with NIXL_ERR_INVALID_PARAM");
    CHECK_OR_RETURN(mgr.deregisterMemory(src_rails, {}, DRAM_SEG, 0) == NIXL_ERR_INVALID_PARAM,
                    "deregisterMemory(empty mr_list) must fail with NIXL_ERR_INVALID_PARAM");

    size_t bad_submitted = 99;
    const std::vector<size_t> empty_rails;
    CHECK_OR_RETURN(mgr.prepareAndSubmitTransfer(nixlLibfabricReq::WRITE,
                                                 src.data(),
                                                 kTotalSize,
                                                 reinterpret_cast<uint64_t>(dst.data()),
                                                 reinterpret_cast<uint64_t>(dst.data()),
                                                 empty_rails,
                                                 src_mrs,
                                                 dst_keys,
                                                 dst_rails,
                                                 conn.fiAddrs,
                                                 /*xfer_id=*/400,
                                                 nullptr,
                                                 bad_submitted,
                                                 0,
                                                 0) == NIXL_ERR_INVALID_PARAM,
                    "prepareAndSubmitTransfer with empty selected_rails must fail");
    CHECK_OR_RETURN(bad_submitted == 0U, "submitted_count_out must be reset to 0 on error");

    // Arm CQ error on the 2nd write (0-based index 1) of a 4-rail striped WRITE.
    mock_loopback_arm(/*fail_write_index=*/1, /*hold_writes=*/0);

    std::atomic<size_t> local_success{0};
    std::atomic<size_t> local_error{0};
    std::atomic<size_t> remote_success{0};

    for (size_t r = 0; r < kFakeRails; ++r) {
        mgr.getRail(r).setXferIdCallback(
            [&remote_success](uint64_t, uint32_t) { remote_success.fetch_add(1); });
    }

    size_t submitted = 0;
    CHECK_OR_RETURN(mgr.prepareAndSubmitTransfer(
                        nixlLibfabricReq::WRITE,
                        src.data(),
                        kTotalSize,
                        reinterpret_cast<uint64_t>(dst.data()),
                        reinterpret_cast<uint64_t>(dst.data()),
                        src_rails,
                        src_mrs,
                        dst_keys,
                        dst_rails,
                        conn.fiAddrs,
                        /*xfer_id=*/401,
                        [&](nixl_status_t st) {
                            if (st == NIXL_SUCCESS) {
                                local_success.fetch_add(1);
                            } else if (st == NIXL_ERR_BACKEND) {
                                local_error.fetch_add(1);
                            }
                        },
                        submitted,
                        /*desc_idx=*/0,
                        mgr.reserveBaseOffset()) == NIXL_SUCCESS,
                    "striped WRITE with armed CQ error failed to submit");
    CHECK_OR_RETURN(submitted == kFakeRails, "expected 4 striped chunks submitted");

    size_t progress_errors = 0;
    CHECK_OR_RETURN(progressUntil(
                        mgr,
                        [&]() {
                            return (local_success.load() + local_error.load() == kFakeRails) &&
                                mock_loopback_settled();
                        },
                        &progress_errors),
                    "CQ error propagation did not settle");

    CHECK_OR_RETURN(progress_errors >= 1U, "progressActiveRails did not propagate CQ error");
    CHECK_OR_RETURN(local_success.load() == kFakeRails - 1U, "expected 3 successful local writes");
    CHECK_OR_RETURN(local_error.load() == 1U, "expected 1 failed local write callback");
    CHECK_OR_RETURN(remote_success.load() == kFakeRails - 1U,
                    "expected 3 remote write completions (failed write must not reach target)");

    // Chunk 1 failed, so its bytes must stay 0 while chunks 0, 2, 3 received 0x7E.
    for (size_t chunk = 0; chunk < kFakeRails; ++chunk) {
        const uint8_t expected = (chunk == 1U) ? 0x00U : 0x7EU;
        for (size_t i = 0; i < kChunkSize; ++i) {
            CHECK_OR_RETURN(dst[chunk * kChunkSize + i] == expected,
                            "destination byte mismatch on chunk " + std::to_string(chunk));
        }
    }

    for (size_t r = 0; r < kFakeRails; ++r) {
        mgr.getRail(r).setXferIdCallback(nullptr);
    }
    CHECK_OR_RETURN(mgr.deregisterMemory(src_rails, src_mrs, DRAM_SEG, 0) == NIXL_SUCCESS,
                    "deregisterMemory(src) failed");
    CHECK_OR_RETURN(mgr.deregisterMemory(dst_rails, dst_mrs, DRAM_SEG, 0) == NIXL_SUCCESS,
                    "deregisterMemory(dst) failed");
    mock_loopback_arm(-1, 0);
    return 0;
}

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
    *info = mock_fi_info_chain(kFakeRails, 100ULL * NIXL_LIBFABRIC_GIGA);
    for (fi_info *fi = *info; fi != nullptr; fi = fi->next) {
        fi->domain_attr->mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;
    }
    return 0;
}

extern "C" int
__wrap_fi_fabric(struct fi_fabric_attr * /*attr*/, struct fid_fabric **fabric, void * /*context*/) {
    *fabric = mock_fabric_create();
    return 0;
}

int
main() {
    NIXL_INFO << "=== Libfabric Loopback Control & Data Path Test ===";
    mock_loopback_install();

    if (const int res = testRailAndConnectionSetup(); res != 0) {
        return res;
    }
    if (const int res = testLoopbackControlMessages(); res != 0) {
        return res;
    }
    if (const int res = testLoopbackWriteSingleStripedAndBatch(); res != 0) {
        return res;
    }
    if (const int res = testCqErrorPropagationAndValidationErrors(); res != 0) {
        return res;
    }

    NIXL_INFO << "=== All libfabric loopback control & data path tests PASSED ===";
    return 0;
}
