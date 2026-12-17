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
#include "codec_options.h"
#include "operations_peer_fixture.h"
#include "storage_header.h"

#include <endian.h>
#include <unistd.h>

#ifdef HAVE_POSIX_OPERATIONS_TEST
#include <spawn.h>
#include <sys/wait.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace std::chrono_literals;
using namespace nixlOperations;
using namespace nixlOperations::test;

void
expectStorageBytes(const nixl_xfer_entry_event_t &event, size_t index, size_t bytes) {
    EXPECT_EQ(event.index, index);
    EXPECT_EQ(event.status, NIXL_SUCCESS);
    const auto *size = std::get_if<xferEntryEventDataCompression>(&event.data);
    ASSERT_NE(size, nullptr);
    EXPECT_EQ(size->compressedSize, bytes);
}

struct recordedStorageTransfer {
    nixl_xfer_op_t op;
    uintptr_t localAddress;
    uintptr_t remoteAddress;
    size_t bytes;
    std::optional<nixl_blob_t> notif;
    bool released = false;
};

struct mockStorageRequest : nixlBackendReqH {
    std::optional<size_t> transfer;
};

struct mockStorageTransport {
    mockStorageTransport() {
        using testing::_;
        ON_CALL(engine, getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG, VRAM_SEG}));
        ON_CALL(engine, registerMem(_, _, _)).WillByDefault([this](const auto &, auto, auto *&out) {
            out = &registration;
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, getPublicData(_, _)).WillByDefault([](const auto *, auto &description) {
            description = "mock storage";
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, loadLocalMD(_, _)).WillByDefault([](auto *in, auto *&out) {
            out = in;
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, loadRemoteMD(_, _, _, _))
            .WillByDefault([this](const auto &, auto, const auto &, auto *&out) {
                out = &registration;
                return NIXL_SUCCESS;
            });
        ON_CALL(engine, prepXfer(_, _, _, _, _, _))
            .WillByDefault([](auto, const auto &, const auto &, const auto &, auto *&handle, auto) {
                handle = new mockStorageRequest;
                return NIXL_SUCCESS;
            });
        ON_CALL(engine, postXfer(_, _, _, _, _, _))
            .WillByDefault([this](auto op,
                                  const auto &local,
                                  const auto &remote,
                                  const auto &,
                                  auto *&handle,
                                  const auto *opts) {
                if (local.descCount() != 1 || remote.descCount() != 1 ||
                    local[0].len != remote[0].len) {
                    return NIXL_ERR_MISMATCH;
                }
                auto &request = *static_cast<mockStorageRequest *>(handle);
                request.transfer = transfers.size();
                const std::optional<nixl_blob_t> notif =
                    opts && opts->hasNotif ? std::optional{opts->notifMsg} : std::nullopt;
                transfers.push_back({op, local[0].addr, remote[0].addr, remote[0].len, notif});
                return complete(transfers.back());
            });
        ON_CALL(engine, checkXfer(_)).WillByDefault([this](auto *handle) {
            const auto &request = *static_cast<mockStorageRequest *>(handle);
            return complete(transfers[*request.transfer]);
        });
        ON_CALL(engine, releaseReqH(_)).WillByDefault([this](auto *handle) {
            const std::unique_ptr<mockStorageRequest> request(
                static_cast<mockStorageRequest *>(handle));
            if (request->transfer) {
                transfers[*request->transfer].released = true;
            }
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, genNotif(_, _)).WillByDefault([this](const auto &, const auto &message) {
            notifications.push_back(message);
            return NIXL_SUCCESS;
        });
    }

    nixl_status_t
    complete(const recordedStorageTransfer &transfer) {
        const auto status = blocked.find(transfer.remoteAddress);
        if (status != blocked.end() && status->second != NIXL_SUCCESS) {
            return status->second;
        }
        const bool write = transfer.op == NIXL_WRITE;
        const auto from = write ? transfer.localAddress : transfer.remoteAddress;
        const auto to = write ? transfer.remoteAddress : transfer.localAddress;
        std::memcpy(
            reinterpret_cast<void *>(to), reinterpret_cast<const void *>(from), transfer.bytes);
        if (transfer.notif) {
            notifications.push_back(*transfer.notif);
        }
        return NIXL_SUCCESS;
    }

    testing::NiceMock<mocks::GMockBackendEngine> engine;
    nixlBackendMD registration{true};
    std::vector<recordedStorageTransfer> transfers;
    std::map<uintptr_t, nixl_status_t> blocked;
    std::vector<nixl_blob_t> notifications;
};

void
makeEncodedObject(std::span<uint8_t> object, size_t chunk_bytes, std::span<const uint8_t> values) {
    storageHeader header;
    header.version = htole32(storage_header_version);
    header.plainBytes = htole64(values.size() * chunk_bytes);
    std::ranges::copy(std::string_view("MOCK_CODEC"), header.codec.begin());
    for (size_t i = 0; i < values.size(); ++i) {
        header.chunks[i] = {htole32(static_cast<uint32_t>(chunk_bytes)), htole32(2)};
        const auto offset = storage_header_bytes + i * storage_payload_alignment;
        object[offset] = 0xff;
        object[offset + 1] = values[i];
    }
    std::memcpy(object.data(), &header, sizeof(header));
}

class operationsStorageTest : public operationsPeerTest {
protected:
    mockStorageTransport senderTransport_, targetTransport_;
    nixlBackendH *senderAlternate_ = nullptr, *targetAlternate_ = nullptr;

    void
    SetUp() override {
        operationsPeerTest::SetUp();
        sender_.operationsCapture = true;
    }

    ~operationsStorageTest() override {
        // Tear down the agents while their recording backends still exist.
        resetPeers();
    }

    void
    createStoragePeers(bool real_codec = false) {
        // Exercise contiguous UCX I/O for the storage headers and payloads.
        env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
        ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, real_codec));
        ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, real_codec, false));
    }

    void
    createMockStoragePeers() {
        sender_.useUcx = false;
        target_.useUcx = false;
        ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
        ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
        const auto type = gtest::GetMockBackendName();
        nixl_b_params_t sender_params, target_params;
        senderTransport_.engine.SetToParams(sender_params);
        targetTransport_.engine.SetToParams(target_params);
        ASSERT_EQ(sender_.agent->createBackend(type, sender_params, senderAlternate_),
                  NIXL_SUCCESS);
        ASSERT_EQ(target_.agent->createBackend(type, target_params, targetAlternate_),
                  NIXL_SUCCESS);
        // The recording transport handles storage I/O and has no callback path.
        const gtest::LogIgnoreGuard no_callback(
            "registered a notification callback, but no loaded backend supports it");
        ASSERT_NO_FATAL_FAILURE(attachPeer(sender_));
    }

    template<typename Condition>
    bool
    progressStorageUntil(nixlOperationsXferReqH *request, Condition condition) {
        return waitUntil([&] {
            sender_.operations->getXferStatus(request);
            return condition();
        });
    }

    nixl_operations_opt_args_t
    storageOptions(nixl_xfer_op_t op) const {
        nixl_operations_opt_args_t args;
        const nixl::ops::backendSpecificCfg codec{sender_.codec, {}};
        if (op == NIXL_WRITE) {
            args.ops = {
                nixl::ops::opElement(nixl::ops::compression::op_compress_lossless_t{}, codec),
                nixl::ops::op_xfer_t{}};
        } else {
            args.ops = {
                nixl::ops::op_xfer_t{},
                nixl::ops::opElement(nixl::ops::compression::op_decompress_lossless_t{}, codec)};
        }
        return args;
    }

    nixl_status_t
    awaitStorage(nixlOperationsXferReqH *request) {
        auto status = NIXL_IN_PROG;
        waitUntil([&] {
            status = sender_.operations->getXferStatus(request);
            return status != NIXL_IN_PROG;
        });
        return status;
    }

    void
    makeStorage(nixl_xfer_op_t op,
                const nixl_xfer_dlist_t &local,
                const nixl_xfer_dlist_t &stored,
                nixlOperationsXferReqH *&request,
                bool prepared = false,
                nixl_xfer_track_flags_t track_flags = 0) {
        auto args = storageOptions(op);
        args.trackFlags = track_flags;
        if (!prepared) {
            ASSERT_EQ(
                sender_.operations->createXferReq(op, local, stored, target_name, request, &args),
                NIXL_SUCCESS);
            return;
        }
        nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
        ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list),
                  NIXL_SUCCESS);
        std::vector<int> indices;
        for (int i = 0; i < local.descCount(); ++i) {
            indices.push_back(i);
        }
        const auto status = sender_.operations->makeXferReq(
            op, local_list, indices, remote_list, indices, request, &args);
        EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
        ASSERT_EQ(status, NIXL_SUCCESS);
    }

    void
    checkMixedPayloadAndSkippedGap(bool fail_encode_poll);

    void
    checkAllRawTelemetry(bool capture);

#ifdef HAVE_POSIX_OPERATIONS_TEST
    void
    transferPosixStoredObject(nixl_xfer_op_t op, const char *path);
#endif

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
    void
    checkNvcompRoundTrip(nixl_mem_t memory);
#endif

    void
    completeStorage(nixlOperationsXferReqH *request,
                    size_t bytes,
                    const std::optional<nixl_blob_t> &notif = std::nullopt,
                    bool check_size_event = false) {
        const auto before_post = std::chrono::steady_clock::now();
        ASSERT_EQ(sender_.operations->postXferReq(request, notif), NIXL_IN_PROG);
        const auto after_post = std::chrono::steady_clock::now();
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        const auto completed = std::chrono::steady_clock::now();
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.totalBytes, bytes);
        EXPECT_GE(telemetry.startTime, before_post);
        EXPECT_LE(telemetry.startTime, after_post);
        EXPECT_GE(telemetry.postDuration, chrono_period_us_t::zero());
        EXPECT_LE(telemetry.postDuration,
                  std::chrono::duration_cast<chrono_period_us_t>(after_post - telemetry.startTime));
        EXPECT_GE(telemetry.xferDuration, telemetry.postDuration);
        EXPECT_LE(telemetry.xferDuration,
                  std::chrono::duration_cast<chrono_period_us_t>(completed - telemetry.startTime));
        if (check_size_event) {
            nixl_xfer_entry_events_t events;
            ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
            ASSERT_EQ(events.size(), 1u);
            ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events.front(), 0, bytes));
            EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
            EXPECT_EQ(events.size(), 1u);
        }
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
};

TEST_F(operationsStorageTest, PublishesHeadersOutOfOrderAndNotifiesAfterAllComplete) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    constexpr size_t descriptor_count = 3;
    std::vector<uint8_t> object(descriptor_count * extent, 0xa5);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    auto &mock = senderTransport_;
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0x31);
    std::fill_n(source_.begin() + block_bytes, block_bytes, 0x42);
    constexpr std::array<size_t, descriptor_count> sizes{
        storage_header_bytes + 2, storage_header_bytes + block_bytes, storage_header_bytes + 2};
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    for (size_t i = 0; i < descriptor_count; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        stored.addDesc({object_addr + i * extent, extent, 0});
        mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
    }

    auto args = storageOptions(NIXL_WRITE);
    args.notif = "published";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NOT_POSTED);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 5; }));
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(mock.transfers[1].remoteAddress, object_addr);
    EXPECT_EQ(mock.transfers[3].remoteAddress, object_addr + extent);
    EXPECT_NE(mock.transfers[1].localAddress, mock.transfers[3].localAddress);
    EXPECT_EQ(mock.transfers[4].remoteAddress, object_addr + 2 * extent + storage_header_bytes);
    for (size_t i = 0; i < descriptor_count; ++i) {
        EXPECT_EQ(object[i * extent], 0xa5);
        EXPECT_EQ(object[i * extent + storage_header_bytes + 1], i == 1 ? 0xc2 : 0x31);
    }
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked[object_addr + extent] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[3].released; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(object[extent], 'N');
    EXPECT_EQ(object[0], 0xa5);
    EXPECT_EQ(mock.transfers.size(), 5u);
    EXPECT_TRUE(mock.notifications.empty());

    mock.blocked[object_addr] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 6; }));
    EXPECT_EQ(object[0], 'N');
    EXPECT_EQ(object[2 * extent], 0xa5);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(mock.transfers.back().remoteAddress, object_addr + 2 * extent);
    EXPECT_EQ(mock.transfers.back().notif, "published");

    mock.blocked[object_addr + 2 * extent] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    EXPECT_EQ(object[2 * extent], 'N');
    EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"published"}));
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, sizes[0] + sizes[1] + sizes[2]);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 4u);
    for (size_t i = 0; i < sizes.size(); ++i) {
        ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[i + 1], i, sizes[i]));
    }
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    EXPECT_EQ(events.size(), 4u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    // A failed header leaves the request active until all other posted headers drain.
    mock.transfers.clear();
    mock.notifications.clear();
    for (size_t i = 0; i < descriptor_count; ++i) {
        mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
    }
    args.notif.reset();
    events.resize(1);
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 6; }));
    mock.blocked[object_addr + extent] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[3].released; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);
    mock.blocked[object_addr] = NIXL_ERR_REMOTE_DISCONNECT;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[1].released; }));
    EXPECT_FALSE(mock.transfers[5].released);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    mock.blocked[object_addr + 2 * extent] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_TRUE(mock.transfers[3].released);
    EXPECT_TRUE(mock.transfers[5].released);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, OrdersPackedWritesAndDrainsHeldSiblingOnPayloadError) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    constexpr size_t plain_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t second_offset = storage_header_bytes + storage_payload_alignment;
    constexpr size_t extent = second_offset + block_bytes;
    std::unique_ptr<uint8_t, decltype(&std::free)> plain(
        static_cast<uint8_t *>(std::aligned_alloc(64, plain_bytes)), std::free);
    ASSERT_NE(plain, nullptr);
    std::fill_n(plain.get(), payload_slot_bytes, 0x31);
    std::fill_n(plain.get() + payload_slot_bytes, block_bytes, 0x42);
    std::vector<uint8_t> object(2 * extent, 0xa5);
    const auto plain_addr = reinterpret_cast<uintptr_t>(plain.get());
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {plain_addr, plain_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({plain_addr, plain_bytes, 0});
    local.addDesc({plain_addr + payload_slot_bytes, block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    stored.addDesc({object_addr + extent, extent, 0});
    auto &mock = senderTransport_;
    mock.blocked[object_addr + storage_header_bytes] = NIXL_IN_PROG;
    mock.blocked[object_addr + second_offset] = NIXL_IN_PROG;
    sender_.control.holdEncode = 1;
    sender_.control.failEncodePost = 2;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "unpublished";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return sender_.control.encodePosts == 2; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_TRUE(mock.transfers.empty());
    sender_.control.holdEncode = 0;

    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 2; }));
    EXPECT_EQ(mock.transfers[0].remoteAddress, object_addr + storage_header_bytes);
    EXPECT_EQ(mock.transfers[0].bytes, 2u);
    EXPECT_EQ(mock.transfers[1].remoteAddress, object_addr + second_offset);
    EXPECT_EQ(mock.transfers[1].bytes, block_bytes);
    mock.blocked[object_addr + storage_header_bytes] = NIXL_ERR_REMOTE_DISCONNECT;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[0].released; }));
    EXPECT_FALSE(mock.transfers[1].released);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked[object_addr + second_offset] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(events.size(), 1u);
    EXPECT_TRUE(mock.transfers[1].released);
    EXPECT_EQ(mock.transfers.size(), 2u);
    EXPECT_EQ(sender_.control.encodePosts, 2u);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_TRUE(std::ranges::all_of(std::span(object).first(second_offset),
                                    [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(object).subspan(second_offset, block_bytes),
                                    [](uint8_t value) { return value == 0x42; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(object).subspan(extent),
                                    [](uint8_t value) { return value == 0xa5; }));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, OverlapsPayloadReadWithDecodeAndDrainsOnDecodeError) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    const gtest::LogIgnoreGuard decode_poll("MOCK_CODEC.*returned error status");
    constexpr size_t chunks = 3;
    constexpr size_t extent = storage_header_bytes + chunks * storage_payload_alignment;
    constexpr size_t first_wire_bytes = storage_header_bytes + 2;
    constexpr size_t second_wire_bytes = storage_header_bytes + 2 * chunks;
    std::vector<uint8_t> object(2 * extent, 0xa5);
    constexpr std::array<uint8_t, 1> first{0x43};
    constexpr std::array<uint8_t, chunks> values{0x31, 0x32, 0x33};
    makeEncodedObject(std::span(object).first(extent), block_bytes, first);
    makeEncodedObject(std::span(object).subspan(extent), block_bytes, values);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    const auto held_payload =
        object_addr + extent + storage_header_bytes + storage_payload_alignment;
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    local.addDesc({address(source_) + block_bytes, chunks * block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    stored.addDesc({object_addr + extent, extent, 0});
    auto &mock = senderTransport_;
    mock.blocked[held_payload] = NIXL_IN_PROG;
    sender_.control.holdDecodeAttempt = 2;
    sender_.control.failDecode = 2;
    source_.fill(0x6a);

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_READ);
    args.notif = "decoded";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(
        request, [&] { return mock.transfers.size() == 5 && sender_.control.decodePosts == 2; }));
    EXPECT_TRUE(mock.transfers[0].released);
    EXPECT_EQ(mock.transfers[0].bytes, storage_header_bytes);
    EXPECT_EQ(mock.transfers[4].remoteAddress, held_payload);
    EXPECT_FALSE(mock.transfers[4].released);
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).first(block_bytes),
                                    [&](uint8_t value) { return value == first[0]; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).subspan(block_bytes),
                                    [](uint8_t value) { return value == 0x6a; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);

    sender_.control.holdDecodeAttempt = 0;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return sender_.control.decodeFailures == 1; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);
    EXPECT_FALSE(mock.transfers[4].released);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    mock.blocked[held_payload] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_NOT_ALLOWED);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(mock.transfers.size(), 5u);
    EXPECT_TRUE(mock.transfers[4].released);
    EXPECT_EQ(sender_.control.decodePosts, 2u);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).subspan(2 * block_bytes),
                                    [](uint8_t value) { return value == 0x6a; }));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_READ, local, stored, request, true, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"decoded"}), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, first_wire_bytes + second_wire_bytes);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 3u);
    ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[1], 0, first_wire_bytes));
    ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[2], 1, second_wire_bytes));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    EXPECT_EQ(events.size(), 3u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"decoded"}));
    for (size_t i = 0; i < chunks; ++i) {
        EXPECT_TRUE(
            std::ranges::all_of(std::span(source_).subspan((i + 1) * block_bytes, block_bytes),
                                [i](uint8_t value) { return value == 0x31 + i; }));
    }
}

TEST_F(operationsStorageTest, DelaysFinalNotificationWhileDecodingAtDescriptorBoundary) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + 2 * storage_payload_alignment;
    constexpr size_t second_offset = 3 * block_bytes;
    constexpr size_t second_plain_bytes = block_bytes / 2;
    std::vector<uint8_t> objects(2 * extent, 0xa5);
    constexpr std::array<uint8_t, 2> first{0x31, 0x32};
    constexpr std::array<uint8_t, 1> second{0x43};
    makeEncodedObject(std::span(objects).first(extent), block_bytes, first);
    makeEncodedObject(std::span(objects).subspan(extent), second_plain_bytes, second);
    const auto stored_addr = reinterpret_cast<uintptr_t>(objects.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, objects.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), first.size() * block_bytes, 0});
    local.addDesc({address(source_) + second_offset, second_plain_bytes, 0});
    stored.addDesc({stored_addr, extent, 0});
    stored.addDesc({stored_addr + extent, extent, 0});
    source_.fill(0x6a);
    sender_.control.holdDecodeAttempt = 2;

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"both decoded"}), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return sender_.control.decodePosts >= 2; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_TRUE(senderTransport_.notifications.empty());

    sender_.control.holdDecodeAttempt = 0;
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    auto expected = source_;
    expected.fill(0x6a);
    std::fill_n(expected.begin(), block_bytes, first[0]);
    std::fill_n(expected.begin() + block_bytes, block_bytes, first[1]);
    std::fill_n(expected.begin() + second_offset, second_plain_bytes, second[0]);
    EXPECT_EQ(source_, expected);
    EXPECT_EQ(senderTransport_.notifications, (std::vector<nixl_blob_t>{"both decoded"}));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, ValidatesStorageDirectionAndTrackingFlagsAtCreation) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(2 * extent);
    const auto address_on_peer = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), 2 * block_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {address_on_peer, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    for (size_t i = 0; i < 2; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        stored.addDesc({address_on_peer + i * extent, extent, 0});
    }
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    const std::array selected{1, 0};
    const std::array single{1};
    nixl_xfer_dlist_t single_local(DRAM_SEG), single_stored(DRAM_SEG);
    single_local.addDesc(local[single.front()]);
    single_stored.addDesc(stored[single.front()]);
    constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
    constexpr nixl_xfer_track_flags_t unknown_flag = 4;
    for (const auto invalid_direction : {NIXL_READ, NIXL_WRITE}) {
        SCOPED_TRACE(invalid_direction);
        const auto direction = invalid_direction == NIXL_READ ? NIXL_WRITE : NIXL_READ;
        auto args = storageOptions(direction);
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(sender_.operations->createXferReq(
                      direction, local, stored, target_name, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

        EXPECT_EQ(sender_.operations->createXferReq(
                      invalid_direction, local, stored, target_name, request, &args),
                  NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(request, nullptr);
        for (const auto flags : {errors, errors | NIXL_XFER_TRACK_SUCCESSES}) {
            args.trackFlags = flags;
            EXPECT_EQ(sender_.operations->createXferReq(
                          direction, local, stored, target_name, request, &args),
                      NIXL_ERR_NOT_SUPPORTED);
            EXPECT_EQ(request, nullptr);
            EXPECT_EQ(sender_.operations->makeXferReq(
                          direction, local_list, selected, remote_list, selected, request, &args),
                      NIXL_ERR_NOT_SUPPORTED);
            EXPECT_EQ(request, nullptr);
        }
        for (const auto flags :
             {unknown_flag, unknown_flag | errors, unknown_flag | NIXL_XFER_TRACK_SUCCESSES}) {
            SCOPED_TRACE(flags);
            auto invalid = args;
            invalid.trackFlags = flags;
            EXPECT_EQ(sender_.operations->createXferReq(
                          direction, single_local, single_stored, target_name, request, &invalid),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(request, nullptr);
            EXPECT_EQ(sender_.operations->makeXferReq(
                          direction, local_list, single, remote_list, single, request, &invalid),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(request, nullptr);
        }
        ASSERT_EQ(sender_.operations->makeXferReq(
                      direction, local_list, single, remote_list, single, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
    EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    EXPECT_TRUE(senderTransport_.transfers.empty());
}

TEST_F(operationsStorageTest, EnforcesPlaintextChunkCeilingAtCreationForDirectAndPrepared) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t ceiling = payload_slot_bytes * max_chunks_per_descriptor;
    constexpr size_t granularity = 16; // Default scalar geometry in createPeer.
    constexpr uintptr_t plain_address = uintptr_t{1} << 44;
    constexpr uintptr_t stored_address = uintptr_t{2} << 44;
    constexpr size_t extent = storage_header_bytes + block_bytes;
    nixl_opt_args_t local_hint, remote_hint;
    local_hint.backends = {senderAlternate_};
    remote_hint.backends = {targetAlternate_};
    // The mock registers these extents without accessing them. No request is posted.
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {plain_address, ceiling + granularity, 0}, DRAM_SEG, &local_hint));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        target_, {stored_address, ceiling + granularity, 0}, DRAM_SEG, &remote_hint));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t stored(DRAM_SEG);
    stored.addDesc({stored_address, extent, 0});
    nixlOperationsDlistH *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    constexpr std::array indices{0};
    for (const size_t length : {ceiling, ceiling + granularity}) {
        SCOPED_TRACE(length);
        const auto expected = length == ceiling ? NIXL_SUCCESS : NIXL_ERR_INVALID_PARAM;
        nixl_xfer_dlist_t local(DRAM_SEG);
        local.addDesc({plain_address, length, 0});
        nixlOperationsDlistH *local_list = nullptr;
        ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
        for (auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            auto args = storageOptions(op);
            nixlOperationsXferReqH *request = nullptr;
            EXPECT_EQ(
                sender_.operations->createXferReq(op, local, stored, target_name, request, &args),
                expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
            EXPECT_EQ(sender_.operations->makeXferReq(
                          op, local_list, indices, remote_list, indices, request, &args),
                      expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
        }
        nixl_xfer_dlist_t symmetric_remote(DRAM_SEG);
        symmetric_remote.addDesc({stored_address, length, 0});
        nixlOperationsDlistH *symmetric_remote_list = nullptr;
        ASSERT_EQ(
            sender_.operations->prepXferDlist(target_name, symmetric_remote, symmetric_remote_list),
            NIXL_SUCCESS);
        const auto args = options();
        for (auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            nixlOperationsXferReqH *request = nullptr;
            EXPECT_EQ(sender_.operations->createXferReq(
                          op, local, symmetric_remote, target_name, request, &args),
                      expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
            EXPECT_EQ(sender_.operations->makeXferReq(
                          op, local_list, indices, symmetric_remote_list, indices, request, &args),
                      expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
        }
        EXPECT_EQ(sender_.operations->releasedDlistH(symmetric_remote_list), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    }
    EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    EXPECT_TRUE(senderTransport_.transfers.empty());
}

void
operationsStorageTest::checkMixedPayloadAndSkippedGap(bool fail_encode_poll) {
    sender_.nativeCapture = false;
    sender_.control.inlineEncode = !fail_encode_poll;
    if (fail_encode_poll) {
        sender_.control.failEncodePoll = 2;
    } else {
        sender_.control.failEncodePrepare = 2;
    }
    const gtest::LogIgnoreGuard encode_prepare("MOCK_CODEC.*failed to prepare the transfer");
    const gtest::LogIgnoreGuard encode_poll("MOCK_CODEC.*returned error status");
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());

    constexpr size_t plain_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t wire_bytes = storage_header_bytes + 2 + block_bytes;
    constexpr size_t raw_offset = storage_header_bytes + storage_payload_alignment;
    constexpr size_t stored_bytes = raw_offset + block_bytes;
    std::unique_ptr<uint8_t, decltype(&std::free)> plain(
        static_cast<uint8_t *>(std::aligned_alloc(64, plain_bytes)), std::free);
    ASSERT_NE(plain, nullptr);
    std::fill_n(plain.get(), payload_slot_bytes, 0x31);
    std::fill_n(plain.get() + payload_slot_bytes, block_bytes, 0x42);
    std::vector<uint8_t> object(stored_bytes + block_bytes, 0xa5);
    const auto plain_addr = reinterpret_cast<uintptr_t>(plain.get());
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {plain_addr, plain_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({plain_addr, plain_bytes, 0});
    stored.addDesc({stored_addr, stored_bytes, 0});
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_WRITE, local, stored, request, false, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, wire_bytes, std::nullopt, true));
    EXPECT_EQ(sender_.control.encodePrepares, 2u);
    EXPECT_EQ(sender_.control.encodePosts, fail_encode_poll ? 2u : 1u);

    storageHeader header;
    std::memcpy(&header, object.data(), sizeof(header));
    EXPECT_EQ(header.magic, (std::array<char, 4>{'N', 'X', 'S', 'T'}));
    EXPECT_EQ(le32toh(header.version), storage_header_version);
    EXPECT_EQ(le64toh(header.plainBytes), plain_bytes);
    EXPECT_EQ(std::string_view(header.codec.data(), 10), "MOCK_CODEC");
    EXPECT_EQ(le32toh(header.chunks[0].plainBytes), payload_slot_bytes);
    EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
    EXPECT_EQ(le32toh(header.chunks[1].plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks[1].wireBytesAndRaw), storage_raw_flag | block_bytes);
    EXPECT_EQ(object[storage_header_bytes], 0xff);
    EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
    EXPECT_TRUE(std::all_of(object.begin() + storage_header_bytes + 2,
                            object.begin() + raw_offset,
                            [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::all_of(object.begin() + raw_offset,
                            object.begin() + stored_bytes,
                            [](uint8_t value) { return value == 0x42; }));

    std::fill_n(plain.get(), plain_bytes, 0x6a);
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_READ, local, stored, request, true, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, wire_bytes, std::nullopt, true));
    EXPECT_EQ(sender_.control.decodePrepares, 1u);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(plain.get(), plain.get() + payload_slot_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
    EXPECT_TRUE(std::all_of(plain.get() + payload_slot_bytes,
                            plain.get() + plain_bytes,
                            [](uint8_t value) { return value == 0x42; }));
    EXPECT_TRUE(std::all_of(
        object.begin() + stored_bytes, object.end(), [](uint8_t value) { return value == 0xa5; }));

    const auto &transfers = senderTransport_.transfers;
    ASSERT_EQ(transfers.size(), 6u);
    const std::array expected_offsets{
        storage_header_bytes, raw_offset, size_t{0}, size_t{0}, storage_header_bytes, raw_offset};
    const std::array expected_sizes{
        size_t{2}, block_bytes, storage_header_bytes, storage_header_bytes, size_t{2}, block_bytes};
    size_t written = 0, read = 0;
    for (size_t i = 0; i < transfers.size(); ++i) {
        EXPECT_EQ(transfers[i].op, i < 3 ? NIXL_WRITE : NIXL_READ);
        EXPECT_EQ(transfers[i].remoteAddress, stored_addr + expected_offsets[i]);
        EXPECT_EQ(transfers[i].bytes, expected_sizes[i]);
        (i < 3 ? written : read) += transfers[i].bytes;
    }
    EXPECT_EQ(written, wire_bytes);
    EXPECT_EQ(read, wire_bytes);

    nixl_xfer_dlist_t short_plain(DRAM_SEG);
    short_plain.addDesc({plain_addr, block_bytes, 0});
    std::fill_n(plain.get(), block_bytes, 0x53);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, short_plain, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + block_bytes));
    std::memcpy(&header, object.data(), sizeof(header));
    EXPECT_EQ(le64toh(header.plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks.front().plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks.front().wireBytesAndRaw), block_bytes);
    EXPECT_TRUE(std::ranges::all_of(std::span(header.chunks).subspan(1), [](const auto &entry) {
        return entry.plainBytes == 0 && entry.wireBytesAndRaw == 0;
    }));
    std::fill_n(plain.get(), block_bytes, 0x6a);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, short_plain, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + block_bytes));
    EXPECT_TRUE(std::ranges::all_of(std::span(plain.get(), block_bytes),
                                    [](uint8_t value) { return value == 0x53; }));

    // The first payload fits, but the raw tail would cross the descriptor boundary.
    std::fill_n(plain.get(), block_bytes, 0x31);
    std::fill(object.begin(), object.end(), 0xa5);
    sender_.control.failEncodePost = sender_.control.encodePosts + 2;
    senderTransport_.transfers.clear();
    nixl_xfer_dlist_t short_store(DRAM_SEG);
    short_store.addDesc({stored_addr, stored_bytes - 1, 0});
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, short_store, request));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_EQ(transfers.size(), 1u);
    EXPECT_EQ(transfers.front().remoteAddress, stored_addr + storage_header_bytes);
    EXPECT_EQ(transfers.front().bytes, 2u);
    EXPECT_TRUE(std::all_of(object.begin(),
                            object.begin() + storage_header_bytes,
                            [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::all_of(object.begin() + storage_header_bytes + 2,
                            object.end(),
                            [](uint8_t value) { return value == 0xa5; }));
}

TEST_F(operationsStorageTest, RecordsMixedPayloadAndSkippedGapInBothDirections) {
    ASSERT_NO_FATAL_FAILURE(checkMixedPayloadAndSkippedGap(false));
}

TEST_F(operationsStorageTest, FallsBackToOriginalBytesAfterEncodePollError) {
    ASSERT_NO_FATAL_FAILURE(checkMixedPayloadAndSkippedGap(true));
}

TEST_F(operationsStorageTest, RejectsMalformedHeadersBeforeReadingPayload) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({stored_addr, object.size(), 0});
    source_.fill(0x31);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    storageHeader valid;
    std::memcpy(&valid, object.data(), sizeof(valid));
    using edit_t = void (*)(storageHeader &);
    const std::array<edit_t, 8> edits{
        [](storageHeader &h) { h.magic[0] = '?'; },
        [](storageHeader &h) { h.version = htole32(storage_header_version + 1); },
        [](storageHeader &h) { h.plainBytes = htole64(block_bytes + 1); },
        [](storageHeader &h) { h.chunks[0].wireBytesAndRaw = htole32(storage_raw_flag | 2); },
        [](storageHeader &h) { h.codec[0] = '?'; },
        [](storageHeader &h) { h.chunks[1].wireBytesAndRaw = htole32(1); },
        [](storageHeader &h) { h.chunks[0] = {}; },
        nullptr, // Keep a valid header and truncate only the declared extent.
    };
    source_.fill(0x6a);
    for (size_t i = 0; i < edits.size(); ++i) {
        SCOPED_TRACE(i);
        auto broken = valid;
        nixl_xfer_dlist_t extent(DRAM_SEG);
        if (edits[i]) {
            edits[i](broken);
            extent.addDesc(stored[0]);
        } else {
            extent.addDesc({stored_addr, storage_header_bytes + 1, 0});
        }
        std::memcpy(object.data(), &broken, sizeof(broken));
        senderTransport_.transfers.clear();
        ASSERT_NO_FATAL_FAILURE(
            makeStorage(NIXL_READ, local, extent, request, false, NIXL_XFER_TRACK_ERRORS));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        nixl_xfer_entry_events_t events;
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_INVALID_PARAM);
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events.front().index, 0u);
        EXPECT_EQ(events.front().status, NIXL_ERR_INVALID_PARAM);
        EXPECT_TRUE(std::holds_alternative<std::monostate>(events.front().data));
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        ASSERT_EQ(senderTransport_.transfers.size(), 1u);
        EXPECT_EQ(senderTransport_.transfers[0].bytes, storage_header_bytes);
        EXPECT_EQ(sender_.control.decodePosts, 0u);
        EXPECT_TRUE(std::ranges::all_of(source_, [](uint8_t value) { return value == 0x6a; }));
    }
    std::memcpy(object.data(), &valid, sizeof(valid));
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_EQ(source_.front(), 0x31);
}

TEST_F(operationsStorageTest, InvalidEncodedSizeFailsBeforePayloadWrite) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    std::vector<uint8_t> object(storage_header_bytes + block_bytes, 0xa5);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({stored_addr, object.size(), 0});
    source_.fill(0x31);
    for (const size_t reported : {size_t{0}, block_bytes + 1}) {
        SCOPED_TRACE(reported);
        senderTransport_.transfers.clear();
        senderTransport_.notifications.clear();
        std::ranges::fill(object, 0xa5);
        sender_.control.reportedEncodedBytes = reported;
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
        ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"stored"}), NIXL_IN_PROG);
        EXPECT_EQ(awaitStorage(request), NIXL_ERR_BACKEND);
        EXPECT_TRUE(senderTransport_.transfers.empty());
        EXPECT_TRUE(senderTransport_.notifications.empty());
        EXPECT_EQ(sender_.control.decodePosts, 0u);
        EXPECT_TRUE(std::ranges::all_of(object, [](uint8_t byte) { return byte == 0xa5; }));
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

        sender_.control.reportedEncodedBytes.reset();
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
        ASSERT_NO_FATAL_FAILURE(
            completeStorage(request, storage_header_bytes + 2, nixl_blob_t{"stored"}));
        EXPECT_EQ(senderTransport_.notifications, (std::vector<nixl_blob_t>{"stored"}));
        EXPECT_EQ(object[storage_header_bytes], 0xff);
        EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
        EXPECT_TRUE(
            std::ranges::equal(storage_magic, std::span(object).first(storage_magic.size())));
    }
}

void
operationsStorageTest::checkAllRawTelemetry(bool capture) {
    env_.unsetVar("NIXL_TELEMETRY_ENABLE");
    sender_.nativeCapture = !capture;
    sender_.operationsCapture = capture;
    sender_.control.failEncodePost = 1;
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());

    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(extent, 0xa5);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    source_.fill(0x31);

    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(op);
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(op, local, stored, request));
        nixl_xfer_telem_t telemetry{};
        telemetry.totalBytes = 17;
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_ERR_NOT_POSTED : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, 17u);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_IN_PROG : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, 17u);
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_SUCCESS : NIXL_ERR_NO_TELEMETRY);
        if (capture) {
            EXPECT_EQ(telemetry.descCount, 1u);
            EXPECT_EQ(telemetry.totalBytes, extent);
        } else {
            EXPECT_EQ(telemetry.totalBytes, 17u);
        }
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        if (op == NIXL_WRITE) {
            source_.fill(0xa5);
        }
    }
    EXPECT_EQ(sender_.control.decodePrepares, 0u);
    EXPECT_TRUE(std::equal(
        source_.begin(), source_.begin() + block_bytes, object.begin() + storage_header_bytes));
    EXPECT_EQ(source_.front(), 0x31);
}

TEST_F(operationsStorageTest, DisabledTelemetryTakesPrecedenceOverRequestStatus) {
    ASSERT_NO_FATAL_FAILURE(checkAllRawTelemetry(false));
}

TEST_F(operationsStorageTest, CapturesAllRawTransfersWithNativeCaptureDisabled) {
    ASSERT_NO_FATAL_FAILURE(checkAllRawTelemetry(true));
}

TEST_F(operationsStorageTest, WaitsForHeaderSlotAndReusesItBeforeReleasingEarlierRequest) {
    constexpr size_t count = storage_header_slots + 1;
    // Keep the mock decoder's admission limit above the load in this header-pool test.
    sender_.control.decodeLimit = count;
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    constexpr size_t plain_bytes = count * block_bytes;
    alignas(64) std::array<uint8_t, plain_bytes> plaintext{};
    plaintext.fill(0x31);
    std::vector<uint8_t> objects(count * extent, 0xa5);
    const auto input_addr = address(plaintext);
    const auto object_addr = reinterpret_cast<uintptr_t>(objects.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {input_addr, plaintext.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, objects.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    auto &mock = senderTransport_;
    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(op);
        mock.transfers.clear();
        mock.notifications.clear();
        if (op == NIXL_READ) {
            plaintext.fill(0x6a);
        }
        std::array<nixlOperationsXferReqH *, count> requests{};
        for (size_t i = 0; i < count; ++i) {
            mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
        }
        const auto post = [&](size_t i, const std::optional<nixl_blob_t> &notif = std::nullopt) {
            nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
            local.addDesc({input_addr + i * block_bytes, block_bytes, 0});
            stored.addDesc({object_addr + i * extent, extent, 0});
            ASSERT_NO_FATAL_FAILURE(makeStorage(op, local, stored, requests[i]));
            ASSERT_EQ(sender_.operations->postXferReq(requests[i], notif), NIXL_IN_PROG);
        };
        for (size_t i = 0; i < storage_header_slots; ++i) {
            ASSERT_NO_FATAL_FAILURE(post(i));
        }
        const auto headers = [&] {
            return static_cast<size_t>(std::ranges::count(
                mock.transfers, storage_header_bytes, &recordedStorageTransfer::bytes));
        };
        ASSERT_TRUE(progressStorageUntil(requests.front(),
                                         [&] { return headers() == storage_header_slots; }));
        EXPECT_TRUE(std::ranges::none_of(mock.transfers, [](const auto &transfer) {
            return transfer.bytes == storage_header_bytes && transfer.released;
        }));
        const auto admitted = mock.transfers.size();
        const auto encode_posts = sender_.control.encodePosts.load();
        const auto encode_prepares = sender_.control.encodePrepares.load();
        ASSERT_NO_FATAL_FAILURE(post(storage_header_slots, nixl_blob_t{"waiter completed"}));
        auto *const waiter = requests.back();
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(sender_.operations->getXferStatus(waiter), NIXL_IN_PROG);
        }
        EXPECT_EQ(mock.transfers.size(), admitted);
        EXPECT_EQ(sender_.control.encodePosts, encode_posts);
        EXPECT_EQ(sender_.control.encodePrepares, encode_prepares);
        EXPECT_TRUE(mock.notifications.empty());

        mock.blocked[object_addr] = NIXL_SUCCESS;
        const auto waiter_addr = object_addr + storage_header_slots * extent;
        ASSERT_TRUE(progressStorageUntil(waiter, [&] {
            return std::ranges::any_of(mock.transfers, [&](const auto &transfer) {
                return transfer.remoteAddress == waiter_addr &&
                    transfer.bytes == storage_header_bytes;
            });
        }));
        EXPECT_EQ(sender_.operations->getXferStatus(waiter), NIXL_IN_PROG);
        ASSERT_EQ(awaitStorage(requests.front()), NIXL_SUCCESS);
        EXPECT_TRUE(mock.notifications.empty());
        mock.blocked[waiter_addr] = NIXL_SUCCESS;
        ASSERT_EQ(awaitStorage(waiter), NIXL_SUCCESS);
        EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"waiter completed"}));

        mock.blocked.clear();
        for (auto *request : requests) {
            EXPECT_EQ(awaitStorage(request), NIXL_SUCCESS);
            EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        }
        EXPECT_EQ(headers(), count);
        EXPECT_TRUE(std::ranges::all_of(mock.transfers, &recordedStorageTransfer::released));
        EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"waiter completed"}));
        if (op == NIXL_WRITE) {
            for (size_t i = 0; i < count; ++i) {
                EXPECT_EQ(objects[i * extent + storage_header_bytes], 0xff);
                EXPECT_EQ(objects[i * extent + storage_header_bytes + 1], 0x31);
                EXPECT_EQ(objects[(i + 1) * extent - 1], 0xa5);
            }
        }
    }
    EXPECT_EQ(sender_.control.decodePosts, count);
    EXPECT_EQ(sender_.control.decodeRefusals, 0u);
    EXPECT_TRUE(std::ranges::all_of(plaintext, [](uint8_t byte) { return byte == 0x31; }));
}

TEST_F(operationsStorageTest, OverflowReturnsTerminalErrorAndReleasesLeases) {
    ASSERT_NO_FATAL_FAILURE(createStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(2 * extent, 0xa5);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), short_store(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    short_store.addDesc({stored_addr, storage_header_bytes + 1, 0});
    stored.addDesc({stored_addr, extent, 0});
    source_.fill(0x31);

    // Cycle beyond the header pool capacity with a failure after encoding.
    for (size_t i = 0; i <= storage_header_slots; ++i) {
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, short_store, request));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        if (i == 0) {
            sender_.control.holdEncode = 1;
            EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            sender_.control.holdEncode = 0;
        }
        ASSERT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
    EXPECT_TRUE(std::ranges::all_of(object, [](uint8_t value) { return value == 0xa5; }));

    local.addDesc({address(source_) + block_bytes, block_bytes, 0});
    stored.addDesc({stored_addr + extent, extent, 0});
    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "creation";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"published"}), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 2 * (storage_header_bytes + 2));
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    nixl_notifs_t messages;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
        ASSERT_EQ(target_.agent->getNotifs(messages), NIXL_SUCCESS);
        if (!messages.empty()) {
            break;
        }
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(messages[sender_name], (std::vector<nixl_blob_t>{"published"}));
    EXPECT_EQ(object[storage_header_bytes], 0xff);
    EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
    EXPECT_EQ(object[extent + storage_header_bytes], 0xff);
    EXPECT_EQ(object[extent + storage_header_bytes + 1], 0x31);
    source_.fill(0x6a);

    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, 2 * (storage_header_bytes + 2)));
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + 2 * block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
}

TEST_F(operationsStorageTest, RecreatesPreparedStorageHandlesAfterMetadataReload) {
    ASSERT_NO_FATAL_FAILURE(createStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> original(extent, 0xa5), replacement(extent, 0x6a);
    const nixlBasicDesc old_object{reinterpret_cast<uintptr_t>(original.data()), extent, 0};
    const nixlBasicDesc new_object{reinterpret_cast<uintptr_t>(replacement.data()), extent, 0};
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, old_object, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0x31);

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc(old_object);
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    const std::array indices{0};
    const auto args = storageOptions(NIXL_WRITE);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, local_list, indices, remote_list, indices, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);

    ASSERT_EQ(sender_.agent->invalidateRemoteMD(target_name), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    nixl_reg_dlist_t registration(DRAM_SEG);
    registration.addDesc(nixlBlobDesc(old_object, {}));
    ASSERT_EQ(target_.agent->deregisterMem(registration), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, new_object, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, target_, target_name));

    stored[0] = new_object;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_TRUE(std::ranges::all_of(original, [](uint8_t value) { return value == 0xa5; }));
    EXPECT_EQ(replacement[storage_header_bytes + 1], 0x31);

    source_.fill(0x6a);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
}

TEST_F(operationsStorageTest, DefaultCodecMustAdvertiseLosslessDecode) {
    sender_.supportedOps = "compress_lossless";
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    // Install a test codec in the lossless default slot with an encode-only instance.
    sender_.operations = std::make_unique<nixlOperationsAgent>(nixlOperationsAgentConfig{
        .agent = sender_.agent.get(), .backends = {{"NVCOMP", sender_.codec}}});

    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const nixlBasicDesc input{address(source_), block_bytes, 0};
    const nixlBasicDesc extent{reinterpret_cast<uintptr_t>(object.data()), object.size(), 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, input, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, extent, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc(input);
    stored.addDesc(extent);

    nixlOperationsXferReqH *request = nullptr;
    nixl_operations_opt_args_t args;
    args.ops = {nixl::ops::compression::op_compress_lossless_t{}, nixl::ops::op_xfer_t{}};
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    args.ops = {nixl::ops::op_xfer_t{}, nixl::ops::compression::op_decompress_lossless_t{}};
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, target_name, request, &args),
        NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    EXPECT_EQ(sender_.control.decodePrepares, 0u);
}

#ifdef HAVE_POSIX_OPERATIONS_TEST
void
operationsStorageTest::transferPosixStoredObject(nixl_xfer_op_t op, const char *path) {
    ucxTls_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *posix = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("POSIX", {}, posix), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(attachPeer(sender_));

    const bool write = op == NIXL_WRITE;
    const auto close_file = [](FILE *file) { std::fclose(file); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::fopen(path, write ? "w+b" : "rb"),
                                                           close_file);
    ASSERT_NE(file, nullptr) << path;
    const int fd = fileno(file.get());
    constexpr size_t file_bytes = storage_header_bytes + block_bytes;
    constexpr uint8_t plaintext = 0x31;
    if (write) {
        ASSERT_EQ(ftruncate(fd, file_bytes), 0);
    }
    const nixlBasicDesc extent{0, file_bytes, static_cast<uint64_t>(fd)};
    const nixlBasicDesc buffer{address(source_), block_bytes, 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, extent, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, buffer, DRAM_SEG));

    nixl_xfer_dlist_t local(DRAM_SEG), stored(FILE_SEG);
    local.addDesc(buffer);
    stored.addDesc(extent);
    source_.fill(0x6a);
    if (write) {
        std::fill_n(source_.begin(), block_bytes, plaintext);
    }
    const auto args = storageOptions(op);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(sender_.operations->createXferReq(op, local, stored, sender_name, request, &args),
              NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));

    if (write) {
        storageHeader header;
        ASSERT_EQ(pread(fd, &header, sizeof(header), 0), static_cast<ssize_t>(sizeof(header)));
        EXPECT_EQ(header.magic, storage_magic);
        EXPECT_EQ(le32toh(header.version), storage_header_version);
        EXPECT_EQ(le64toh(header.plainBytes), block_bytes);
        EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
        EXPECT_EQ(sender_.control.encodePosts, 1u);
    } else {
        EXPECT_EQ(sender_.control.decodePosts, 1u);
        EXPECT_TRUE(std::ranges::all_of(std::span(source_).first(block_bytes),
                                        [](uint8_t value) { return value == plaintext; }));
    }
    resetPeers();
}

TEST_F(operationsStorageTest, PosixStorageRoundTrip) {
    // POSIX handles the stored extent locally and UCX delivers the completion notification.
    ucxTls_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *posix = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("POSIX", {}, posix), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(attachPeer(sender_));

    const auto close_file = [](FILE *file) { std::fclose(file); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    ASSERT_NE(file, nullptr);
    const auto fd = fileno(file.get());
    constexpr size_t file_bytes = storage_header_bytes + block_bytes;
    ASSERT_EQ(ftruncate(fd, file_bytes), 0);
    const nixlBasicDesc extent{0, file_bytes, static_cast<uint64_t>(fd)};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, extent, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    nixl_xfer_dlist_t local(DRAM_SEG), stored(FILE_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc(extent);
    source_.fill(0x31);

    const auto expect_notification = [&](const nixl_blob_t &expected) {
        nixl_notifs_t messages;
        auto status = NIXL_SUCCESS;
        waitUntil(
            [&] {
                status = sender_.operations->getNotifs(messages);
                return status != NIXL_SUCCESS || !messages.empty();
            },
            5s);
        ASSERT_EQ(status, NIXL_SUCCESS);
        EXPECT_EQ(messages, (nixl_notifs_t{{sender_name, {expected}}}));
        messages.clear();
        ASSERT_EQ(sender_.operations->getNotifs(messages), NIXL_SUCCESS);
        EXPECT_TRUE(messages.empty());
    };

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "write at creation";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2, nixl_blob_t{}));
    storageHeader header;
    ASSERT_EQ(pread(fd, &header, sizeof(header), 0), static_cast<ssize_t>(sizeof(header)));
    EXPECT_EQ(header.magic, storage_magic);
    EXPECT_EQ(le32toh(header.version), storage_header_version);
    EXPECT_EQ(le64toh(header.plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
    ASSERT_NO_FATAL_FAILURE(expect_notification(""));

    source_.fill(0x6a);
    args = storageOptions(NIXL_READ);
    args.notif = "read decoded";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
    ASSERT_NO_FATAL_FAILURE(expect_notification("read decoded"));
}

TEST_F(operationsStorageTest, PosixStoredObjectSurvivesWriterExit) {
    constexpr char writer_env[] = "NIXL_TEST_OPS_STORAGE_WRITER";
    constexpr char reader_env[] = "NIXL_TEST_OPS_STORAGE_READER";
    constexpr char writer_marker[] = ".write-complete";
    constexpr char reader_marker[] = ".read-complete";
    const char *write_path = std::getenv(writer_env);
    const char *read_path = std::getenv(reader_env);
    if (write_path || read_path) {
        ASSERT_FALSE(write_path && read_path);
        const bool write = write_path != nullptr;
        const auto *path = write ? write_path : read_path;
        ASSERT_NO_FATAL_FAILURE(transferPosixStoredObject(write ? NIXL_WRITE : NIXL_READ, path));
        if (!HasFailure()) {
            const auto marker_path = std::string(path) + (write ? writer_marker : reader_marker);
            std::ofstream marker(marker_path);
            marker.close();
            ASSERT_TRUE(marker.good()) << marker_path;
        }
        return;
    }

    std::string directory = testing::TempDir() + "/nixl-ops-storage-XXXXXX";
    ASSERT_NE(mkdtemp(directory.data()), nullptr) << std::strerror(errno);
    const auto remove_directory = [](const char *dir) {
        std::error_code error;
        std::filesystem::remove_all(dir, error);
    };
    const std::unique_ptr<char, decltype(remove_directory)> cleanup(directory.data(),
                                                                    remove_directory);
    const auto path = directory + "/object";

    std::vector<std::string> args{
        "nixl_ops_storage",
        "--gtest_filter=operationsStorageTest.PosixStoredObjectSurvivesWriterExit"};
    // Preserve each plugin directory argument exactly as passed to this process.
    std::ifstream cmdline("/proc/self/cmdline", std::ios::binary);
    ASSERT_TRUE(cmdline.is_open());
    for (std::string arg; std::getline(cmdline, arg, '\0');) {
        if (arg.starts_with("--tests_plugin_dirs=")) {
            args.push_back(arg);
        }
    }
    std::vector<char *> argv;
    for (auto &arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    std::vector<std::string> child_env;
    for (char **entry = environ; *entry != nullptr; ++entry) {
        const std::string_view var(*entry);
        if (!var.starts_with("GTEST_") && !var.starts_with("XML_OUTPUT_FILE=") &&
            !var.starts_with("TEST_PREMATURE_EXIT_FILE=")) {
            child_env.emplace_back(var);
        }
    }

    for (const bool write : {true, false}) {
        const char *role = write ? writer_env : reader_env;
        SCOPED_TRACE(role);
        std::string data = std::string(role) + "=" + path;
        std::vector<char *> envp;
        for (auto &var : child_env) {
            envp.push_back(var.data());
        }
        envp.push_back(data.data());
        envp.push_back(nullptr);

        pid_t child{};
        ASSERT_EQ(posix_spawn(&child, "/proc/self/exe", nullptr, nullptr, argv.data(), envp.data()),
                  0);
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(child, &status, 0);
        } while (waited == -1 && errno == EINTR);
        ASSERT_EQ(waited, child);
        ASSERT_TRUE(WIFEXITED(status)) << status;
        ASSERT_EQ(WEXITSTATUS(status), EXIT_SUCCESS);

        // A skipped child can exit successfully without exercising storage.
        const auto marker_path = path + (write ? writer_marker : reader_marker);
        ASSERT_TRUE(std::filesystem::is_regular_file(marker_path)) << marker_path;
    }
}
#endif

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
TEST_F(operationsStorageTest, ExplicitCodecMustAdvertiseLossyEncode) {
    sender_.control.registerVramOnly = true;
    sender_.supportedOps = "compress_lossy";
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    nixlBackendH *nvcomp = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("NVCOMP", {}, nvcomp), NIXL_SUCCESS);
    sender_.operations = std::make_unique<nixlOperationsAgent>(
        nixlOperationsAgentConfig{.agent = sender_.agent.get(),
                                  .backends = {{"NVCOMP", nvcomp}, {"MOCK_CODEC", sender_.codec}}});

    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *plaintext = nullptr;
    ASSERT_EQ(cudaMalloc(&plaintext, block_bytes), cudaSuccess);
    gpuSource_.reset(plaintext);
    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const nixlBasicDesc input{
        reinterpret_cast<uintptr_t>(plaintext), block_bytes, static_cast<uint64_t>(device)};
    const nixlBasicDesc extent{reinterpret_cast<uintptr_t>(object.data()), object.size(), 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, input, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, extent, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(VRAM_SEG), stored(DRAM_SEG);
    local.addDesc(input);
    stored.addDesc(extent);

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.ops.front().backendCfg->handle = nvcomp;
    const auto create = [&] {
        return sender_.operations->createXferReq(
            NIXL_WRITE, local, stored, target_name, request, &args);
    };
    ASSERT_EQ(create(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    args.ops.front().op = nixl::ops::compression::op_compress_lossy_t{};
    EXPECT_EQ(create(), NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);

    args.ops.front().backendCfg->handle = sender_.codec;
    ASSERT_EQ(create(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePrepares, 0u);
}

void
operationsStorageTest::checkNvcompRoundTrip(nixl_mem_t memory) {
    sender_.nativeCapture = false;
    ASSERT_NO_FATAL_FAILURE(createStoragePeers(true));
    constexpr size_t bytes = 1024 * 1024;
    constexpr size_t capacity = bytes + storage_header_bytes;
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    const auto device_id = static_cast<uint64_t>(device);
    void *plain = nullptr, *object = nullptr;
    ASSERT_EQ(cudaMalloc(&plain, bytes), cudaSuccess);
    gpuSource_.reset(plain);
    if (memory == VRAM_SEG) {
        ASSERT_EQ(cudaMalloc(&object, capacity), cudaSuccess);
        gpuDestination_.reset(object);
    } else {
        largeDestination_.reset(std::malloc(capacity));
        object = largeDestination_.get();
        ASSERT_NE(object, nullptr);
    }
    const nixlBasicDesc local_desc{reinterpret_cast<uintptr_t>(plain), bytes, device_id};
    const nixlBasicDesc stored_desc{
        reinterpret_cast<uintptr_t>(object), capacity, memory == VRAM_SEG ? device_id : 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, local_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, stored_desc, memory));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(VRAM_SEG), stored(memory);
    local.addDesc(local_desc);
    stored.addDesc(stored_desc);
    ASSERT_EQ(cudaMemset(plain, 0x31, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_WRITE, local, stored, request, false, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    storageHeader header;
    if (memory == VRAM_SEG) {
        ASSERT_EQ(cudaMemcpy(&header, object, sizeof(header), cudaMemcpyDeviceToHost), cudaSuccess);
    } else {
        std::memcpy(&header, object, sizeof(header));
    }
    EXPECT_EQ(std::string_view(header.codec.data(), 6), "NVCOMP");
    const auto encoded = le32toh(header.chunks[0].wireBytesAndRaw);
    EXPECT_EQ(encoded & storage_raw_flag, 0u);
    EXPECT_GT(encoded, 0u);
    EXPECT_LT(encoded, bytes);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, storage_header_bytes + encoded);
    nixl_xfer_entry_events_t events;
    ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 1u);
    ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events.front(), 0, storage_header_bytes + encoded));
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    ASSERT_EQ(cudaMemset(plain, 0x6a, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + encoded));
    std::vector<uint8_t> restored(bytes);
    ASSERT_EQ(cudaMemcpy(restored.data(), plain, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::ranges::all_of(restored, [](uint8_t byte) { return byte == 0x31; }));
}

TEST_F(operationsStorageTest, UcxNvcompStorageRoundTrip) {
    ASSERT_NO_FATAL_FAILURE(checkNvcompRoundTrip(VRAM_SEG));
}

TEST_F(operationsStorageTest, UcxNvcompDramStorageRoundTrip) {
    ASSERT_NO_FATAL_FAILURE(checkNvcompRoundTrip(DRAM_SEG));
}
#endif

} // namespace
