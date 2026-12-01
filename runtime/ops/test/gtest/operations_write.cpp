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
#include "write_wire.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <memory>
#include <thread>
#include <tuple>

namespace {

using namespace std::chrono_literals;
using namespace nixlOperations;

using namespace nixlOperations::test;

class operationsWriteTest : public operationsPeerTest {
protected:
    void
    checkTelemetry(bool capture);
};

TEST_F(operationsWriteTest, WaitsForDecodeAndRetriesDecodeAfterMixedChunks) {
    sender_.operationsCapture = true;
    sender_.control.failEncodePrepare = 1;
    sender_.control.failEncodePoll = 1;
    target_.control.holdDecode = true;
    target_.control.decodeLimit = 1;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());

    for (size_t i = 0; i < 4; ++i) {
        std::fill_n(source_.begin() + i * block_bytes, block_bytes, i == 2 ? 0x31 : 0x21 + i);
    }
    destination_.fill(0xa5);
    const gtest::LogIgnoreGuard encode_prepare("MOCK_CODEC.*failed to prepare the transfer");
    const gtest::LogIgnoreGuard decode_retry(
        "MOCK_CODEC.*failed to post the transfer request with status NIXL_ERR_NOT_ALLOWED");
    const gtest::LogIgnoreGuard encode_poll("MOCK_CODEC.*returned error status");
    auto args = options(true);
    args.notif = "at creation";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 4, request, args));
    nixl_xfer_telem_t telemetry{};
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NOT_POSTED);
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"decoded"}), NIXL_IN_PROG);
    const bool held = progressPeersUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
        EXPECT_EQ(events.size(), 1u);
        return target_.control.decodeRefusals > 0;
    });
    EXPECT_TRUE(held);
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_TRUE(received_.empty());
    target_.control.holdDecode = false;

    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePrepares, 4u);
    EXPECT_EQ(sender_.control.encodePosts, 3u);
    EXPECT_EQ(target_.control.decodePrepares, 2u);
    EXPECT_EQ(target_.control.decodePosts, 2u);
    EXPECT_EQ(destination_, source_);
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 3 * block_bytes + 2);
    ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    const std::array<size_t, 4> expected_sizes{block_bytes, block_bytes, 2, block_bytes};
    ASSERT_EQ(events.size(), expected_sizes.size() + 1);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    for (size_t i = 0; i < expected_sizes.size(); ++i) {
        const auto &event = events[i + 1];
        EXPECT_EQ(event.index, i);
        EXPECT_EQ(event.status, NIXL_SUCCESS);
        const auto *size = std::get_if<xferEntryEventDataCompression>(&event.data);
        ASSERT_NE(size, nullptr);
        EXPECT_EQ(size->compressedSize, expected_sizes[i]);
    }
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    EXPECT_EQ(events.size(), expected_sizes.size() + 1);
    EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_NOT_ALLOWED);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"decoded"}));

    // The poll failure left partial output in its slot. Reuse the slot pairs and
    // check that the second request writes only its own destination range.
    destination_.fill(0x6a);
    args.notif.reset();
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 3, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_TRUE(std::all_of(destination_.begin(),
                            destination_.begin() + 3 * block_bytes,
                            [](uint8_t value) { return value == 0x6a; }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"decoded"}));
}

TEST_F(operationsWriteTest, SurvivesFortyEncodeSubmissionFailuresAndRecovers) {
    constexpr size_t descriptor_count = 40;
    constexpr size_t bytes = descriptor_count * block_bytes;
    largeSource_.reset(std::aligned_alloc(block_bytes, bytes));
    largeDestination_.reset(std::aligned_alloc(block_bytes, bytes));
    ASSERT_NE(largeSource_, nullptr);
    ASSERT_NE(largeDestination_, nullptr);
    const std::span source{static_cast<uint8_t *>(largeSource_.get()), bytes};
    const std::span destination{static_cast<uint8_t *>(largeDestination_.get()), bytes};
    const auto source_address = reinterpret_cast<uintptr_t>(source.data());
    const auto destination_address = reinterpret_cast<uintptr_t>(destination.data());

    sender_.control.failAllEncodePosts = true;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {source_address, bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {destination_address, bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (size_t i = 0; i < descriptor_count; ++i) {
        const auto offset = i * block_bytes;
        std::ranges::fill(source.subspan(offset, block_bytes), static_cast<uint8_t>(0x21 + i));
        local.addDesc({source_address + offset, block_bytes, 0});
        remote.addDesc({destination_address + offset, block_bytes, 0});
    }
    constexpr uint8_t sentinel = 0xa5;
    std::ranges::fill(destination, sentinel);

    auto args = options();
    args.ops[1] = nixl::ops::op_xfer_t{.skipDescMerge = true};
    const auto transfer = [&](const nixl_xfer_dlist_t &input, const nixl_xfer_dlist_t &output) {
        SCOPED_TRACE(input.descCount());
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(sender_.operations->createXferReq(
                      NIXL_WRITE, input, output, target_name, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    };

    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer request");
    ASSERT_NO_FATAL_FAILURE(transfer(local, remote));
    ASSERT_EQ(sender_.control.encodePosts, descriptor_count);
    ASSERT_EQ(target_.control.decodePosts, 0u);
    ASSERT_TRUE(std::ranges::equal(destination, source));

    sender_.control.failAllEncodePosts = false;
    const auto input = source.first(block_bytes);
    const auto output = destination.first(block_bytes);
    std::ranges::fill(input, 0x31);
    std::ranges::fill(output, sentinel);
    nixl_xfer_dlist_t recovery_local(DRAM_SEG), recovery_remote(DRAM_SEG);
    recovery_local.addDesc(local[0]);
    recovery_remote.addDesc(remote[0]);

    ASSERT_NO_FATAL_FAILURE(transfer(recovery_local, recovery_remote));
    EXPECT_EQ(sender_.control.encodePosts, descriptor_count + 1);
    EXPECT_EQ(target_.control.decodePosts, 1u);
    EXPECT_TRUE(std::ranges::equal(output, input));
}

TEST_F(operationsWriteTest, DecodeFailureWaitsForAdmittedWorkAndIsolatesConcurrentWrite) {
    target_.control.failDecode = 1;
    target_.control.holdDecode = true;
    target_.control.holdDecodeAttempt = 2;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x31);
    destination_.fill(0x6a);
    const gtest::LogIgnoreGuard decode_failure("MOCK_CODEC.*returned error status");

    const auto args = options();
    nixlOperationsXferReqH *bad = nullptr, *good = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 2, bad, args));
    ASSERT_EQ(sender_.operations->postXferReq(bad), NIXL_IN_PROG);
    const bool admitted = progressPeersUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
        return target_.control.decodePosts == 2;
    });
    if (!admitted) {
        target_.control.holdDecode = false;
        target_.control.holdDecodeAttempt = 0;
    }
    ASSERT_TRUE(admitted);
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 2, 1, good, args));
    ASSERT_EQ(sender_.operations->postXferReq(good), NIXL_IN_PROG);
    target_.control.holdDecode = false;
    const bool saw_failure = progressPeersUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
        return target_.control.decodeFailures == 1;
    });
    EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
    target_.control.holdDecodeAttempt = 0;
    ASSERT_TRUE(saw_failure);
    ASSERT_EQ(awaitWithPeerProgress(bad), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->postXferReq(bad), NIXL_ERR_NOT_ALLOWED);
    ASSERT_EQ(sender_.operations->releaseXferReq(bad), NIXL_SUCCESS);
    std::fill_n(destination_.begin(), block_bytes * 2, 0x6a);
    ASSERT_EQ(awaitWithPeerProgress(good), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(good), NIXL_SUCCESS);
    EXPECT_TRUE(std::all_of(destination_.begin(),
                            destination_.begin() + 2 * block_bytes,
                            [](uint8_t value) { return value == 0x6a; }));
    EXPECT_TRUE(std::equal(source_.begin() + 2 * block_bytes,
                           source_.begin() + 3 * block_bytes,
                           destination_.begin() + 2 * block_bytes));
}

TEST_F(operationsWriteTest, MultiDescriptorDecodeFailureLeavesEventsUntouched) {
    target_.control.failDecode = 2;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x31);
    destination_.fill(0x6a);
    const gtest::LogIgnoreGuard decode_failure("MOCK_CODEC.*returned error status");

    auto args = options();
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 2, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    auto status = NIXL_IN_PROG;
    ASSERT_TRUE(progressPeersUntil([&] {
        status = sender_.operations->getXferStatus(request, events);
        EXPECT_EQ(events.size(), 1u);
        return status != NIXL_IN_PROG;
    }));
    EXPECT_EQ(status, NIXL_ERR_BACKEND);
    EXPECT_EQ(target_.control.decodeFailures, 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    EXPECT_EQ(destination_[block_bytes], 0xed);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, RawSendFailureReturnsTransportErrorWithoutTargetProgress) {
    sender_.control.failEncodePost = 1;
    sender_.control.holdEncode = 2;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixl_opt_args_t codec_only;
    codec_only.backends = {sender_.codec};
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers(&codec_only));
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    const gtest::LogIgnoreGuard transport_submit("has the required registrations");
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 3, request, options()));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    sender_.control.holdEncode = 0;
    auto status = NIXL_IN_PROG;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
        status = sender_.operations->getXferStatus(request);
    }
    ASSERT_EQ(status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(sender_.control.encodePosts, 2u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(target_.control.decodePosts, 0u);
}

TEST_F(operationsWriteTest, DiscardsPreparedFinalPayloadWhenPriorPutFails) {
    using testing::_;

    ucxTls_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *backend = nullptr;
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, backend));
    attachPeer(sender_);
    auto &transport = *sender_.transportObserver;

    // Only the mock transport can reach the destination. The codecs still run normally.
    nixl_opt_args_t mock_only;
    mock_only.backends = {backend};
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        sender_, {address(destination_), destination_.size(), 0}, DRAM_SEG, &mock_only));

    size_t prepared = 0;
    size_t posted = 0;
    size_t released = 0;
    nixlBackendReqH *pending = nullptr;
    auto pending_status = NIXL_IN_PROG;
    ON_CALL(transport, prepXfer(_, _, _, _, _, _))
        .WillByDefault([&](auto &, auto &, auto &, auto &, nixlBackendReqH *&child, auto *) {
            ++prepared;
            child = new nixlBackendReqH();
            return NIXL_SUCCESS;
        });
    ON_CALL(transport, postXfer(_, _, _, _, _, _))
        .WillByDefault([&](auto &, auto &, auto &, auto &, nixlBackendReqH *&child, auto *) {
            if (++posted == 2) {
                pending = child;
            }
            return NIXL_IN_PROG;
        });
    ON_CALL(transport, checkXfer(_)).WillByDefault([&](nixlBackendReqH *child) {
        return child == pending ? pending_status : NIXL_SUCCESS;
    });
    ON_CALL(transport, releaseReqH(_)).WillByDefault([&](nixlBackendReqH *child) {
        ++released;
        delete child;
        return NIXL_SUCCESS;
    });

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (size_t i = 0; i < 3; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        remote.addDesc({address(destination_) + i * block_bytes, block_bytes, 0});
    }
    auto args = options();
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(posted, 2u);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(prepared, 3u);
    EXPECT_EQ(posted, 2u);
    EXPECT_EQ(released, 1u);

    const gtest::LogIgnoreGuard transport_poll("MOCK_BACKEND.*returned error status");
    pending_status = NIXL_ERR_BACKEND;
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(posted, 2u);
    EXPECT_EQ(released, 3u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, ValidatesSelectedGeometryAndUsesDtypeOverrides) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x31);
    const auto args = options(true);
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_) + 8, 12, 0});
    remote.addDesc({address(destination_) + 8, 12, 0});
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    local[0].addr += 1;
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_ERR_INVALID_PARAM);
    local[0].addr -= 1;
    const gtest::LogIgnoreGuard zero_length("^addDesc: zero-length descriptor detected");
    for (const size_t invalid_length : {10u, 0u}) {
        SCOPED_TRACE(invalid_length);
        local[0].len = remote[0].len = invalid_length;
        EXPECT_EQ(sender_.operations->createXferReq(
                      NIXL_WRITE, local, remote, target_name, request, &args),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(request, nullptr);
    }

    nixlOperationsDlistH *empty_source = nullptr, *empty_target = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, empty_source), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, empty_target), NIXL_SUCCESS);
    const std::array empty_index{0};
    EXPECT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, empty_source, empty_index, empty_target, empty_index, request, &args),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(request, nullptr);
    EXPECT_EQ(sender_.operations->releasedDlistH(empty_source), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releasedDlistH(empty_target), NIXL_SUCCESS);

    nixl_stride_dlist_t strided(DRAM_SEG);
    strided.addDesc({address(source_) + 8, 12, 0, 20, 2});
    remote[0].len = 12;
    nixlOperationsDlistH *source_list = nullptr, *target_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(strided, source_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, target_list), NIXL_SUCCESS);
    const std::array valid{0}, invalid{1};
    EXPECT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, source_list, invalid, target_list, valid, request, &args),
              NIXL_ERR_INVALID_PARAM);
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, source_list, valid, target_list, valid, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(source_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(target_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(destination_[8], 0x31);
    EXPECT_EQ(destination_[7], 0);
}

TEST_F(operationsWriteTest, KeepsSuccessiveChunkStartsAlignedWithShortTail) {
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, true, 12));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, true, 12));

    constexpr size_t slot = 32 * 1024 * 1024;
    constexpr size_t bytes = (slot / 12 + 1) * 12;
    constexpr size_t allocation_bytes = (bytes + 63) / 64 * 64;
    largeSource_.reset(std::aligned_alloc(64, allocation_bytes));
    largeDestination_.reset(std::aligned_alloc(64, allocation_bytes));
    ASSERT_NE(largeSource_, nullptr);
    ASSERT_NE(largeDestination_, nullptr);
    std::fill_n(static_cast<uint8_t *>(largeSource_.get()), bytes, 0x31);
    std::fill_n(static_cast<uint8_t *>(largeDestination_.get()), bytes, 0xa5);
    const nixlBasicDesc src_desc(reinterpret_cast<uintptr_t>(largeSource_.get()), bytes, 0);
    const nixlBasicDesc dst_desc(reinterpret_cast<uintptr_t>(largeDestination_.get()), bytes, 0);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, src_desc, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, dst_desc, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc(src_desc);
    remote.addDesc(dst_desc);
    const auto args = options();
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePosts, 2u);
    EXPECT_EQ(target_.control.decodePosts, 2u);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    const auto *output = static_cast<const uint8_t *>(largeDestination_.get());
    EXPECT_TRUE(std::all_of(output, output + bytes, [](uint8_t value) { return value == 0x31; }));
}

TEST_F(operationsWriteTest, RejectsOversizedGranularityAndAcceptsSlotSizedGranularity) {
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false, 32 * 1024 * 1024 + 1));
    const nixlOperationsAgentConfig invalid{.agent = sender_.agent.get(),
                                            .backends = {{"MOCK_CODEC", sender_.codec}}};
    EXPECT_THROW(nixlOperationsAgent{invalid}, std::runtime_error);
    EXPECT_EQ(sender_.control.payload, 0u);
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, true, 32 * 1024 * 1024));
    EXPECT_NE(target_.control.payload, 0u);
}

TEST_F(operationsWriteTest, ReplaysEarlyPostedAfterStart) {
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    destination_.fill(0x6a);
    source_[0] = 0xff;
    source_[1] = 0x31;
    constexpr uint64_t id = 1;
    const nixlBasicDesc decoded{address(destination_), block_bytes, 0};
    const postedChunk posted{id, 0, decoded, 2, false};
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_), 2, 0});
    remote.addDesc({decoded.addr, 2, 0});
    nixl_opt_args_t ucx, payload;
    ucx.backends = {sender_.ucx};
    payload = ucx;
    payload.notif = serialize(posted);
    nixlXferReqH *raw = nullptr;
    ASSERT_EQ(sender_.agent->createXferReq(NIXL_WRITE, local, remote, target_name, raw, &payload),
              NIXL_SUCCESS);
    auto status = sender_.agent->postXferReq(raw);
    ASSERT_TRUE(progressPeersUntil([&] {
        if (status == NIXL_IN_PROG) {
            status = sender_.agent->getXferStatus(raw);
        }
        return status != NIXL_IN_PROG;
    }));
    ASSERT_EQ(status, NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->releaseXferReq(raw), NIXL_SUCCESS);

    // The small messages use the same UCX TCP endpoint. Wait for the marker
    // with a wrapper progress pass before the sender issues the RTS.
    ASSERT_EQ(sender_.agent->genNotif(target_name, "payload barrier", &ucx), NIXL_SUCCESS);
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"payload barrier"}));
    received_.clear();
    EXPECT_EQ(target_.control.decodePrepares, 0u);
    EXPECT_EQ(destination_[0], 0xff);
    EXPECT_EQ(destination_[1], 0x31);

    nixl_notifs_t replies;
    ASSERT_EQ(sender_.agent->getNotifs(replies), NIXL_SUCCESS);
    EXPECT_TRUE(replies.empty());
    ASSERT_EQ(sender_.agent->genNotif(
                  target_name,
                  serialize(writeStart{id, 1, payload_slot_bytes, DRAM_SEG, "MOCK_CODEC", {}}),
                  &ucx),
              NIXL_SUCCESS);
    ASSERT_TRUE(progressPeersUntil([&] {
        EXPECT_EQ(sender_.agent->getNotifs(replies), NIXL_SUCCESS);
        return !replies.empty();
    }));
    ASSERT_EQ(replies[target_name].size(), 1u);
    const auto reply = parseWriteMessage(replies[target_name].front());
    ASSERT_TRUE(reply);
    const auto *done = std::get_if<writeDone>(&*reply);
    ASSERT_NE(done, nullptr);
    EXPECT_EQ(done->id, id);
    EXPECT_EQ(done->status, NIXL_SUCCESS);
    EXPECT_EQ(target_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(destination_.begin(),
                            destination_.begin() + block_bytes,
                            [](uint8_t byte) { return byte == 0x31; }));

    // A duplicate POSTED cannot produce a second decode or WDONE. Complete
    // the simulated sender lifecycle with the ordinary application message.
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(posted), &ucx), NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(writeDelete{id}), &ucx), NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->genNotif(target_name, "decoded", &ucx), NIXL_SUCCESS);
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"decoded"}));
    ASSERT_EQ(sender_.agent->getNotifs(replies), NIXL_SUCCESS);
    EXPECT_EQ(replies[target_name].size(), 1u);
    EXPECT_EQ(target_.control.decodePosts, 1u);
}

TEST_F(operationsWriteTest, RejectsInvalidPreparedCodecTransferArguments) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (const size_t offset : {size_t{0}, block_bytes}) {
        local.addDesc({address(source_) + offset, block_bytes, 0});
        remote.addDesc({address(destination_) + offset, block_bytes, 0});
    }
    nixlOperationsDlistH *source = nullptr, *destination = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, source), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, destination), NIXL_SUCCESS);

    const auto args = options();
    const std::array indices{0, 1};
    const std::array out_of_range{0, 2};
    const std::array shorter{0};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, source, indices, destination, indices, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    request = nullptr;
    constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
    for (const auto flags : {errors, errors | NIXL_XFER_TRACK_SUCCESSES}) {
        SCOPED_TRACE(flags);
        auto tracked = args;
        tracked.trackFlags = flags;
        EXPECT_EQ(sender_.operations->createXferReq(
                      NIXL_WRITE, local, remote, target_name, request, &tracked),
                  NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(request, nullptr);
        EXPECT_EQ(sender_.operations->makeXferReq(
                      NIXL_WRITE, source, indices, destination, indices, request, &tracked),
                  NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(request, nullptr);
    }

    nixl_xfer_dlist_t single_local(DRAM_SEG), single_remote(DRAM_SEG);
    single_local.addDesc(local[0]);
    single_remote.addDesc(remote[0]);
    constexpr nixl_xfer_track_flags_t unknown_flag = 4;
    for (const auto &base_args : {nixl_operations_opt_args_t{}, args}) {
        SCOPED_TRACE(base_args.ops.size());
        for (const auto flags :
             {unknown_flag, unknown_flag | errors, unknown_flag | NIXL_XFER_TRACK_SUCCESSES}) {
            SCOPED_TRACE(flags);
            auto invalid = base_args;
            invalid.trackFlags = flags;
            EXPECT_EQ(sender_.operations->createXferReq(
                          NIXL_WRITE, single_local, single_remote, target_name, request, &invalid),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(request, nullptr);
            EXPECT_EQ(sender_.operations->makeXferReq(
                          NIXL_WRITE, source, shorter, destination, shorter, request, &invalid),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(request, nullptr);
        }
    }

    const auto expect_invalid = [&](const char *label,
                                    const nixlOperationsDlistH *local_list,
                                    std::span<const int> local_indices,
                                    const nixlOperationsDlistH *remote_list,
                                    std::span<const int> remote_indices) {
        SCOPED_TRACE(label);
        EXPECT_EQ(
            sender_.operations->makeXferReq(
                NIXL_WRITE, local_list, local_indices, remote_list, remote_indices, request, &args),
            NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(request, nullptr);
    };

    expect_invalid("index past the end", source, out_of_range, destination, indices);
    expect_invalid("unequal index counts", source, shorter, destination, indices);
    expect_invalid("swapped list handles", destination, indices, source, indices);
    expect_invalid("null local handle", nullptr, indices, destination, indices);
    expect_invalid("null remote handle", source, indices, nullptr, indices);
    EXPECT_EQ(sender_.operations->releasedDlistH(source), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releasedDlistH(destination), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, PreparedSelfWritePreservesAdjacentPairs) {
    sender_.operationsCapture = true;
    ucxTls_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(destination_), destination_.size(), 0}, DRAM_SEG));
    std::fill_n(source_.begin(), block_bytes, 0x31);
    std::fill_n(source_.begin() + block_bytes, block_bytes, 0x42);

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (const size_t offset : {size_t{0}, block_bytes}) {
        local.addDesc({address(source_) + offset, block_bytes, 0});
        remote.addDesc({address(destination_) + offset, block_bytes, 0});
    }
    nixlOperationsDlistH *source = nullptr, *destination = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, source), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(sender_name, remote, destination), NIXL_SUCCESS);
    const std::array indices{0, 1};

    size_t expected_chunks = 0;
    for (const bool preserve : {false, true}) {
        SCOPED_TRACE(preserve);
        auto args = options();
        args.notif = "self decoded";
        args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
        sender_.control.inlineEncode = preserve;
        const auto selected = preserve ? std::array{1, 0} : indices;
        if (preserve) {
            args.ops[1] = nixl::ops::op_xfer_t{.skipDescMerge = true};
        }
        destination_.fill(0x6a);
        received_.clear();
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(sender_.operations->makeXferReq(
                      NIXL_WRITE, source, selected, destination, selected, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);

        auto status = NIXL_IN_PROG;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        do {
            ASSERT_EQ(sender_.operations->getNotifs(received_), NIXL_SUCCESS);
            status = sender_.operations->getXferStatus(request);
            if (status == NIXL_SUCCESS && !received_.empty()) {
                break;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        ASSERT_EQ(status, NIXL_SUCCESS);
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.descCount, indices.size());
        nixl_xfer_entry_events_t events;
        ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
        ASSERT_EQ(events.size(), selected.size());
        for (size_t i = 0; i < events.size(); ++i) {
            EXPECT_EQ(events[i].index, i);
            EXPECT_EQ(events[i].status, NIXL_SUCCESS);
            const auto *size = std::get_if<xferEntryEventDataCompression>(&events[i].data);
            ASSERT_NE(size, nullptr);
            EXPECT_EQ(size->compressedSize, selected[i] == 0 ? 2u : block_bytes);
        }
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

        expected_chunks += indices.size();
        EXPECT_EQ(sender_.control.encodePrepares, expected_chunks);
        EXPECT_EQ(sender_.control.decodePosts, expected_chunks);
        EXPECT_TRUE(
            std::equal(source_.begin(), source_.begin() + 2 * block_bytes, destination_.begin()));
        EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"self decoded"}));
    }
    ASSERT_EQ(sender_.operations->releasedDlistH(source), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(destination), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, PassesAlternativeCodecParametersToBothPeers) {
    sender_.control.expectedCustomParam = "mock_dictionary=encoder=v2\n";
    target_.control.expectedCustomParam = "mock_dictionary=decoder=v3\n";
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    std::fill_n(source_.begin(), block_bytes, 0x31);

    auto args = options();
    args.ops.front().backendCfg->params = {{"mock_dictionary", "encoder=v2"}};
    args.ops.back().backendCfg->params = {{"mock_dictionary", "decoder=v3"}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    EXPECT_EQ(sender_.control.encodePosts, 1u);
    EXPECT_EQ(target_.control.decodePosts, 1u);
    EXPECT_EQ(destination_, source_);
}

TEST_F(operationsWriteTest, RejectsUnsupportedCodecStepAtCreation) {
    sender_.supportedOps = "compress_lossless,decompress_lossy,decompress_lossless_extra";
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    remote.addDesc({address(destination_), block_bytes, 0});

    const auto args = options();
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    EXPECT_EQ(sender_.control.encodePrepares, 0u);
    EXPECT_EQ(target_.control.decodePrepares, 0u);
}

void
operationsWriteTest::checkTelemetry(bool capture) {
    env_.unsetVar("NIXL_TELEMETRY_ENABLE");
    env_.unsetVar("NIXL_TELEMETRY_DIR");
    env_.unsetVar("NIXL_TELEMETRY_EXPORTER");
    sender_.nativeCapture = !capture;
    sender_.operationsCapture = capture;
    if (capture) {
        sender_.control.failEncodePost = 1;
    }
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x31);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 1, request, options()));

    const auto check_status = [&](nixl_status_t status) {
        nixl_xfer_telem_t telemetry{};
        constexpr size_t untouched = 17;
        telemetry.totalBytes = untouched;
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? status : NIXL_ERR_NO_TELEMETRY);
        if (capture && status == NIXL_SUCCESS) {
            EXPECT_EQ(telemetry.descCount, 1u);
            EXPECT_EQ(telemetry.totalBytes, block_bytes);
        } else {
            EXPECT_EQ(telemetry.totalBytes, untouched);
        }
    };
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);
    check_status(NIXL_ERR_NOT_POSTED);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    check_status(NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    check_status(NIXL_SUCCESS);
    EXPECT_EQ(target_.control.decodePosts, capture ? 0u : 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, DisabledCaptureTakesPrecedenceOverWriteStatus) {
    ASSERT_NO_FATAL_FAILURE(checkTelemetry(false));
}

TEST_F(operationsWriteTest, CapturesAllRawWriteWithNativeCaptureDisabled) {
    ASSERT_NO_FATAL_FAILURE(checkTelemetry(true));
}

TEST_F(operationsWriteTest, RejectsCodecOperandMemoryTypes) {
    target_.control.registerVramOnly = true;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *source = nullptr, *destination = nullptr;
    ASSERT_EQ(cudaMalloc(&source, block_bytes), cudaSuccess);
    gpuSource_.reset(source);
    ASSERT_EQ(cudaMalloc(&destination, block_bytes), cudaSuccess);
    gpuDestination_.reset(destination);
    const auto device_id = static_cast<uint64_t>(device);
    const nixlBasicDesc gpu_source(reinterpret_cast<uintptr_t>(source), block_bytes, device_id);
    const nixlBasicDesc gpu_destination(
        reinterpret_cast<uintptr_t>(destination), block_bytes, device_id);
    const nixlBasicDesc host_source(address(source_), block_bytes, 0);
    const nixlBasicDesc host_destination(address(destination_), block_bytes, 0);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, gpu_source, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, gpu_destination, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, host_source, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, host_destination, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t gpu_local(VRAM_SEG), gpu_remote(VRAM_SEG);
    gpu_local.addDesc(gpu_source);
    gpu_remote.addDesc(gpu_destination);
    const auto host_codec = options();
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(sender_.operations->createXferReq(
                  NIXL_WRITE, gpu_local, gpu_remote, target_name, request, &host_codec),
              NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);

    nixl_xfer_dlist_t host_local(DRAM_SEG), host_remote(DRAM_SEG);
    host_local.addDesc(host_destination);
    host_remote.addDesc(host_source);
    const auto gpu_codec = optionsFor(target_);
    EXPECT_EQ(target_.operations->createXferReq(
                  NIXL_WRITE, host_local, host_remote, sender_name, request, &gpu_codec),
              NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    EXPECT_EQ(sender_.control.encodePosts, 0u);
    EXPECT_EQ(target_.control.encodePosts, 0u);
}

TEST_F(operationsWriteTest, InvalidEncodedSizeFailsBeforePayloadWrite) {
    using testing::_;
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    nixlBackendH *sender_observer = nullptr, *target_observer = nullptr;
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, sender_observer));
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(target_, target_observer));
    ON_CALL(*target_.transportObserver, getPublicData(_, _))
        .WillByDefault([](const auto *, auto &metadata) {
            metadata = "payload observer";
            return NIXL_SUCCESS;
        });
    attachPeer(sender_);
    attachPeer(target_);

    // Only the observer covers the rejected destination. UCX still carries controls and
    // serves the valid transfer to a disjoint destination on the same peer.
    nixl_opt_args_t observer_only, ucx_only;
    observer_only.backends = {target_observer};
    ucx_only.backends = {target_.ucx, target_.codec};
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        target_, {address(destination_), 2 * block_bytes, 0}, DRAM_SEG, &observer_only));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        target_, {address(destination_) + 2 * block_bytes, block_bytes, 0}, DRAM_SEG, &ucx_only));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({sender_.control.payload, block_bytes, 0});
    remote.addDesc({address(destination_), block_bytes, 0});
    nixlXferReqH *route_check = nullptr;
    ASSERT_EQ(sender_.agent->createXferReq(NIXL_WRITE, local, remote, target_name, route_check),
              NIXL_SUCCESS);
    nixlBackendH *selected = nullptr;
    ASSERT_EQ(sender_.agent->queryXferBackend(route_check, selected), NIXL_SUCCESS);
    EXPECT_EQ(selected, sender_observer);
    ASSERT_EQ(sender_.agent->releaseXferReq(route_check), NIXL_SUCCESS);
    EXPECT_CALL(*sender_.transportObserver, prepXfer(NIXL_WRITE, _, _, _, _, _)).Times(0);
    EXPECT_CALL(*sender_.transportObserver, postXfer(NIXL_WRITE, _, _, _, _, _)).Times(0);
    source_.fill(0x31);
    destination_.fill(0xa5);
    auto args = options();
    args.notif = "bad encoded size";
    for (const auto reported : {size_t{0}, block_bytes + 1}) {
        SCOPED_TRACE(reported);
        sender_.control.reportedEncodedBytes = reported;
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 1, request, args));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(awaitWithPeerProgress(request), NIXL_ERR_BACKEND);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        sender_.control.reportedEncodedBytes.reset();
        EXPECT_EQ(target_.control.decodePosts, 0u);
        EXPECT_TRUE(received_.empty());
        EXPECT_TRUE(std::ranges::all_of(destination_, [](uint8_t value) { return value == 0xa5; }));
    }
    EXPECT_EQ(sender_.control.encodePosts, 2u);

    args.notif = "valid encoded size";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 2, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(target_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(destination_.begin(),
                            destination_.begin() + 2 * block_bytes,
                            [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::all_of(destination_.begin() + 2 * block_bytes,
                            destination_.begin() + 3 * block_bytes,
                            [](uint8_t value) { return value == 0x31; }));
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"valid encoded size"}));
}

TEST_F(operationsWriteTest, OppositeWritesShareAnIdAndNotifyBothPeers) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0xa5);
    destination_.fill(0x6a);
    std::fill_n(source_.begin(), block_bytes, 0x31);
    std::fill_n(destination_.begin() + 2 * block_bytes, 2 * block_bytes, 0x52);
    auto forward_args = options();
    forward_args.notif = "forward write";
    auto reverse_args = optionsFor(target_);
    reverse_args.notif = "reverse write";

    nixlOperationsXferReqH *forward = nullptr, *reverse = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 1, forward, forward_args));
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(destination_) + 2 * block_bytes, 2 * block_bytes, 0});
    remote.addDesc({address(source_) + 2 * block_bytes, 2 * block_bytes, 0});
    ASSERT_EQ(target_.operations->createXferReq(
                  NIXL_WRITE, local, remote, sender_name, reverse, &reverse_args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(forward), NIXL_IN_PROG);
    ASSERT_EQ(target_.operations->postXferReq(reverse), NIXL_IN_PROG);
    auto forward_status = NIXL_IN_PROG;
    auto reverse_status = NIXL_IN_PROG;
    nixl_notifs_t incoming;
    ASSERT_TRUE(waitUntil([&] {
        EXPECT_EQ(sender_.operations->getNotifs(incoming), NIXL_SUCCESS);
        EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
        forward_status = sender_.operations->getXferStatus(forward);
        reverse_status = target_.operations->getXferStatus(reverse);
        return forward_status != NIXL_IN_PROG && reverse_status != NIXL_IN_PROG &&
            !incoming.empty() && !received_.empty();
    }));
    EXPECT_EQ(forward_status, NIXL_SUCCESS);
    EXPECT_EQ(reverse_status, NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releaseXferReq(forward), NIXL_SUCCESS);
    EXPECT_EQ(target_.operations->releaseXferReq(reverse), NIXL_SUCCESS);

    auto expected_source = source_;
    auto expected_destination = destination_;
    expected_source.fill(0xa5);
    expected_destination.fill(0x6a);
    std::fill_n(expected_source.begin(), block_bytes, 0x31);
    std::fill_n(expected_source.begin() + 2 * block_bytes, 2 * block_bytes, 0x52);
    std::fill_n(expected_destination.begin(), block_bytes, 0x31);
    std::fill_n(expected_destination.begin() + 2 * block_bytes, 2 * block_bytes, 0x52);
    EXPECT_EQ(source_, expected_source);
    EXPECT_EQ(destination_, expected_destination);
    EXPECT_EQ(incoming[target_name], (std::vector<nixl_blob_t>{"reverse write"}));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"forward write"}));
}

TEST_F(operationsWriteTest, WritesSingleAndMultiChunkDescriptorsWithGuards) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    constexpr size_t offset = 2 * block_bytes;
    constexpr size_t long_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t bytes = offset + long_bytes + block_bytes;
    largeSource_.reset(std::aligned_alloc(block_bytes, bytes));
    largeDestination_.reset(std::aligned_alloc(block_bytes, bytes));
    ASSERT_NE(largeSource_, nullptr);
    ASSERT_NE(largeDestination_, nullptr);
    auto *source = static_cast<uint8_t *>(largeSource_.get());
    auto *destination = static_cast<uint8_t *>(largeDestination_.get());
    std::fill_n(source, bytes, 0x74);
    std::fill_n(source, block_bytes, 0x21);
    std::fill_n(source + offset, payload_slot_bytes, 0x31);
    std::fill_n(source + offset + payload_slot_bytes, block_bytes, 0x42);
    std::fill_n(destination, bytes, 0xa5);
    const auto local_addr = reinterpret_cast<uintptr_t>(source);
    const auto remote_addr = reinterpret_cast<uintptr_t>(destination);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {local_addr, bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {remote_addr, bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({local_addr, block_bytes, 0});
    local.addDesc({local_addr + offset, long_bytes, 0});
    remote.addDesc({remote_addr, block_bytes, 0});
    remote.addDesc({remote_addr + offset, long_bytes, 0});
    auto args = options();
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePosts, 3u);
    EXPECT_EQ(target_.control.decodePosts, 3u);
    nixl_xfer_entry_events_t events;
    ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 2u);
    const std::array<size_t, 2> expected_sizes{block_bytes, 2 + block_bytes};
    for (size_t i = 0; i < events.size(); ++i) {
        EXPECT_EQ(events[i].index, i);
        EXPECT_EQ(events[i].status, NIXL_SUCCESS);
        const auto *size = std::get_if<xferEntryEventDataCompression>(&events[i].data);
        ASSERT_NE(size, nullptr);
        EXPECT_EQ(size->compressedSize, expected_sizes[i]);
    }
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_TRUE(std::equal(source, source + block_bytes, destination));
    EXPECT_TRUE(std::equal(source + offset, source + offset + long_bytes, destination + offset));
    const auto sentinel = [](uint8_t value) { return value == 0xa5; };
    EXPECT_TRUE(std::all_of(destination + block_bytes, destination + offset, sentinel));
    EXPECT_TRUE(std::all_of(destination + offset + long_bytes, destination + bytes, sentinel));

    const gtest::LogIgnoreGuard decode_failure("MOCK_CODEC.*returned error status");
    target_.control.failDecode = 5;
    args.trackFlags = NIXL_XFER_TRACK_ERRORS | NIXL_XFER_TRACK_SUCCESSES;
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, remote_list), NIXL_SUCCESS);
    const std::array selected{1};
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, local_list, selected, remote_list, selected, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(target_.control.decodePosts, 5u);
    events.clear();
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 0u);
    EXPECT_EQ(events.front().status, NIXL_ERR_BACKEND);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(events.front().data));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, ChecksEncodedDestinationBeforeCopyInAndRejectsSlotMismatch) {
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    // The sender has no operations wrapper so this test can inject one protocol message
    // at a time and observe WDONE using ordinary core notification delivery.
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(target_, {address(destination_), block_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        target_, {address(destination_) + 2 * block_bytes, block_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    const gtest::LogIgnoreGuard absent_registration("has the required registrations");
    const auto send_case = [&](uint64_t id,
                               size_t slot_size,
                               uintptr_t destination,
                               nixl_status_t expected,
                               size_t plain_bytes = block_bytes,
                               bool raw = false) {
        ASSERT_EQ(
            sender_.agent->genNotif(
                target_name, serialize(writeStart{id, 1, slot_size, DRAM_SEG, "MOCK_CODEC", {}})),
            NIXL_SUCCESS);
        if (slot_size == 32 * 1024 * 1024) {
            ASSERT_EQ(sender_.agent->genNotif(
                          target_name,
                          serialize(postedChunk{
                              id, 0, {destination, plain_bytes, 0}, raw ? plain_bytes : 2, raw})),
                      NIXL_SUCCESS);
        }
        nixl_notifs_t message;
        ASSERT_TRUE(progressPeersUntil([&] {
            EXPECT_EQ(sender_.agent->getNotifs(message), NIXL_SUCCESS);
            return !message.empty();
        }));
        ASSERT_EQ(message[target_name].size(), 1u);
        const auto reply = parseWriteMessage(message[target_name][0]);
        ASSERT_TRUE(reply);
        const auto *done = std::get_if<writeDone>(&*reply);
        ASSERT_NE(done, nullptr);
        EXPECT_EQ(done->id, id);
        EXPECT_EQ(done->status, expected);
        ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(writeDelete{id})), NIXL_SUCCESS);
    };

    const auto alternate = address(destination_) + 2 * block_bytes;
    destination_[2 * block_bytes] = 0xff;
    destination_[2 * block_bytes + 1] = 0x31;
    constexpr size_t slot = 32 * 1024 * 1024;
    ASSERT_NO_FATAL_FAILURE(send_case(1, slot, alternate, NIXL_SUCCESS));
    EXPECT_EQ(destination_[2 * block_bytes + block_bytes - 1], 0x31);
    EXPECT_EQ(destination_.front(), 0);
    ASSERT_NO_FATAL_FAILURE(send_case(2, slot / 2, alternate, NIXL_ERR_INVALID_PARAM));
    ASSERT_NO_FATAL_FAILURE(send_case(
        3, slot, std::numeric_limits<uintptr_t>::max() - block_bytes + 1, NIXL_ERR_INVALID_PARAM));
    ASSERT_NE(target_.control.payload, 0u);
    ASSERT_NE(target_.control.headers, 0u);
    ASSERT_NO_FATAL_FAILURE(send_case(
        4, slot, target_.control.payload - block_bytes, NIXL_ERR_INVALID_PARAM, 2 * block_bytes));
    ASSERT_NO_FATAL_FAILURE(send_case(5, slot, target_.control.headers, NIXL_ERR_INVALID_PARAM));
    // Only the first half of this range has codec registration.
    ASSERT_NO_FATAL_FAILURE(
        send_case(6, slot, address(destination_), NIXL_ERR_NOT_FOUND, 2 * block_bytes));
    ASSERT_NO_FATAL_FAILURE(send_case(7,
                                      slot,
                                      std::numeric_limits<uintptr_t>::max() - block_bytes + 1,
                                      NIXL_SUCCESS,
                                      block_bytes,
                                      true));
    EXPECT_EQ(target_.control.decodePosts, 1u);
}

using caller_case_t = std::tuple<nixl_xfer_op_t, nixl_thread_sync_t>;

class operationsConcurrentTest : public operationsPeerTest,
                                 public testing::WithParamInterface<caller_case_t> {};

TEST_P(operationsConcurrentTest, FourCallersShareOneInitiator) {
    const auto [direction, sync_mode] = GetParam();
    sender_.syncMode = sync_mode;
    target_.syncMode = sync_mode;
    sender_.operationsProgress = true;
    target_.operationsProgress = true;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());

    constexpr size_t num_callers = 4;
    auto &input = direction == NIXL_WRITE ? source_ : destination_;
    auto &output = direction == NIXL_WRITE ? destination_ : source_;
    auto &decoder = direction == NIXL_WRITE ? target_.control : sender_.control;
    const auto args = options();
    for (size_t round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);
        output.fill(0xa5);
        for (size_t i = 0; i < num_callers; ++i) {
            const auto pattern = static_cast<uint8_t>(0x20 + round * num_callers + i);
            std::fill_n(input.begin() + i * block_bytes, block_bytes, pattern);
        }

        const auto decodes_before = decoder.decodePosts.load();
        std::atomic<size_t> posted{0}, finished{0};
        std::array<std::jthread, num_callers> callers;

        struct releaseGate {
            std::atomic<bool> &gate;

            ~releaseGate() {
                gate.store(false);
            }
        } release_gate{decoder.holdDecode};

        decoder.holdDecode.store(true);
        for (size_t i = 0; i < callers.size(); ++i) {
            callers[i] = std::jthread([&, i] {
                SCOPED_TRACE(i);
                nixlOperationsXferReqH *request = nullptr;
                ASSERT_NO_FATAL_FAILURE(makeRequest(direction, i, 1, request, args));
                auto status = sender_.operations->postXferReq(request);
                EXPECT_EQ(status, NIXL_IN_PROG);
                if (status == NIXL_IN_PROG) {
                    ++posted;
                    EXPECT_TRUE(waitUntil([&] {
                        status = sender_.operations->getXferStatus(request);
                        return status != NIXL_IN_PROG;
                    }));
                }
                EXPECT_EQ(status, NIXL_SUCCESS);
                if (status != NIXL_IN_PROG) {
                    ++finished;
                    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
                }
            });
        }
        const bool held = waitUntil(
            [&] {
                return posted.load() == num_callers && decoder.decodePosts.load() > decodes_before;
            },
            5s);
        const auto early = finished.load();
        decoder.holdDecode.store(false);
        for (auto &caller : callers) {
            caller.join();
        }
        ASSERT_TRUE(held);
        EXPECT_EQ(early, 0u);
        EXPECT_EQ(finished.load(), num_callers);
        EXPECT_EQ(decoder.decodePosts.load() - decodes_before, num_callers);
        EXPECT_EQ(output, input);
    }
}

INSTANTIATE_TEST_SUITE_P(
    SharedAgent,
    operationsConcurrentTest,
    testing::Combine(testing::Values(NIXL_WRITE),
                     testing::Values(nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT,
                                     nixl_thread_sync_t::NIXL_THREAD_SYNC_RW)));

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
TEST_F(operationsWriteTest, UcxNvcompWrite) {
    // Restore the caller's UCX_TLS for this GPU-to-GPU WRITE.
    ucxTls_.popVar();
    sender_.operationsProgress = true;
    sender_.operationsCapture = true;
    sender_.nativeCapture = false;
    target_.nativeCapture = false;
    target_.operationsProgress = true;
    ASSERT_NO_FATAL_FAILURE(createPeers(true, true));
    constexpr size_t bytes = 1024 * 1024;
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *src = nullptr, *dst = nullptr;
    ASSERT_EQ(cudaMalloc(&src, bytes), cudaSuccess);
    gpuSource_.reset(src);
    ASSERT_EQ(cudaMalloc(&dst, bytes), cudaSuccess);
    gpuDestination_.reset(dst);
    ASSERT_EQ(cudaMemset(src, 0x19, bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst, 0xa5, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const nixlBasicDesc src_desc(reinterpret_cast<uintptr_t>(src), bytes, device);
    const nixlBasicDesc dst_desc(reinterpret_cast<uintptr_t>(dst), bytes, device);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, src_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, dst_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
    local.addDesc(src_desc);
    remote.addDesc(dst_desc);
    auto args = options(true);
    args.notif = "idle target write";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixlOperationsXferReqH *request = nullptr;
    const std::array invalid_params{
        nixl_b_params_t{{"mock_dictionary", "encoder=v2"}},
        nixl_b_params_t{{"data_type", "int16"}},
        nixl_b_params_t{{"compression_algorithm", "ans"}},
        nixl_b_params_t{{"data_type", "UCHAR\ncompression_algorithm=ANS"}},
    };
    for (const auto &params : invalid_params) {
        auto invalid_args = args;
        invalid_args.ops.front().backendCfg->params = params;
        EXPECT_EQ(sender_.operations->createXferReq(
                      NIXL_WRITE, local, remote, target_name, request, &invalid_args),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(request, nullptr);
    }
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    auto status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        status = sender_.operations->getXferStatus(request);
        return status != NIXL_IN_PROG;
    }));
    ASSERT_EQ(status, NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_GT(telemetry.totalBytes, 0u);
    EXPECT_LT(telemetry.totalBytes, bytes);
    nixl_xfer_entry_events_t events;
    ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 0u);
    EXPECT_EQ(events.front().status, NIXL_SUCCESS);
    const auto *size = std::get_if<xferEntryEventDataCompression>(&events.front().data);
    ASSERT_NE(size, nullptr);
    EXPECT_EQ(size->compressedSize, telemetry.totalBytes);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    std::vector<uint8_t> output(bytes);
    ASSERT_EQ(cudaMemcpy(output.data(), dst, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::ranges::all_of(output, [](uint8_t value) { return value == 0x19; }));
    ASSERT_TRUE(waitUntil([&] {
        EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
        return !received_.empty();
    }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"idle target write"}));
}
#endif

} // namespace
