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
#include "operations_peer_fixture.h"
#include "codec_options.h"
#include "symmetric_wire.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <thread>

namespace {

using namespace std::chrono_literals;
using namespace nixlOperations;
using namespace nixlOperations::test;

TEST(SymmetricWire, ParsesReadQueryAndRejectsMalformedControl) {
    const readQuery query{17,
                          2,
                          payload_slot_bytes,
                          payload_slot_bytes,
                          VRAM_SEG,
                          DRAM_SEG,
                          "MOCK_CODEC",
                          "data_type=UCHAR\n",
                          {{{0x1000, block_bytes, 2}, {0x2000, block_bytes, 0}},
                           {{0x1100, block_bytes, 2}, {0x2100, block_bytes, 0}}}};
    const auto message = serialize(query);
    const auto control = parseSymmetricMessage(message);
    ASSERT_TRUE(control);
    const auto *parsed = std::get_if<readQuery>(&*control);
    ASSERT_NE(parsed, nullptr);
    EXPECT_EQ(parsed->id, query.id);
    EXPECT_EQ(parsed->chunks, query.chunks);
    EXPECT_EQ(parsed->slotBytes, query.slotBytes);
    EXPECT_EQ(parsed->stride, query.stride);
    EXPECT_EQ(parsed->sourceMem, query.sourceMem);
    EXPECT_EQ(parsed->destinationMem, query.destinationMem);
    EXPECT_EQ(parsed->codec, query.codec);
    EXPECT_EQ(parsed->parameters, query.parameters);
    ASSERT_EQ(parsed->pairs.size(), query.pairs.size());
    for (size_t i = 0; i < query.pairs.size(); ++i) {
        EXPECT_EQ(parsed->pairs[i].source, query.pairs[i].source);
        EXPECT_EQ(parsed->pairs[i].destination, query.pairs[i].destination);
    }
    auto unknown = message;
    unknown[operations_prefix.size()] = '?';
    EXPECT_FALSE(parseSymmetricMessage(unknown));
    EXPECT_FALSE(parseSymmetricMessage(std::string_view(message).substr(0, message.size() - 1)));
}

class operationsReadTest : public operationsPeerTest {
protected:
    void
    checkFirstRawRead(bool capture) {
        env_.unsetVar("NIXL_TELEMETRY_ENABLE");
        sender_.nativeCapture = !capture;
        sender_.operationsCapture = capture;
        target_.nativeCapture = false;
        target_.control.failEncodePost = 1;
        const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
        ASSERT_NO_FATAL_FAILURE(createPeers());
        ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
        source_.fill(0xa5);
        destination_.fill(0x31);

        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, request, options()));
        nixl_xfer_telem_t telemetry{};
        telemetry.totalBytes = 17;
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_ERR_NOT_POSTED : NIXL_ERR_NO_TELEMETRY);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_IN_PROG : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, 17u);
        ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
        EXPECT_EQ(target_.control.encodePosts, 1u);
        EXPECT_EQ(sender_.control.decodePrepares, 0u);
        EXPECT_TRUE(
            std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_SUCCESS : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, capture ? block_bytes : size_t{17});
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
};

TEST_F(operationsReadTest, ReportsWireBytesOnFirstAllRawRead) {
    ASSERT_NO_FATAL_FAILURE(checkFirstRawRead(true));
}

TEST_F(operationsReadTest, FirstAllRawReadCompletesWithCaptureDisabled) {
    ASSERT_NO_FATAL_FAILURE(checkFirstRawRead(false));
}

TEST_F(operationsReadTest, InvalidEncodedSizeFailsBeforePayloadWrite) {
    ASSERT_NO_FATAL_FAILURE(checkInvalidEncodedSize(NIXL_READ));
}

TEST_F(operationsReadTest, CompletesViaGetNotifsAlone) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0xa5);
    destination_.fill(0x31);
    auto args = options();
    args.notif = "notification-driven read";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    nixl_notifs_t incoming;
    ASSERT_TRUE(waitUntil([&] {
        EXPECT_EQ(sender_.operations->getNotifs(incoming), NIXL_SUCCESS);
        EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
        const auto from = received_.find(sender_name);
        return from != received_.end() &&
            std::ranges::find(from->second, *args.notif) != from->second.end();
    }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{*args.notif}));
    EXPECT_TRUE(incoming.empty());
    EXPECT_EQ(target_.control.encodePosts, 1u);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    EXPECT_TRUE(std::all_of(
        source_.begin() + block_bytes, source_.end(), [](uint8_t value) { return value == 0xa5; }));
}

TEST_F(operationsReadTest, PassesAlternativeCodecParametersToBothPeers) {
    target_.control.expectedCustomParam = "mock_dictionary=encoder=v2\n";
    sender_.control.expectedCustomParam = "mock_dictionary=decoder=v3\n";
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0xa5);
    destination_.fill(0xa5);
    std::fill_n(destination_.begin(), block_bytes, 0x31);

    auto args = options();
    args.ops.front().backendCfg->params = {{"mock_dictionary", "encoder=v2"}};
    args.ops.back().backendCfg->params = {{"mock_dictionary", "decoder=v3"}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    EXPECT_EQ(target_.control.encodePosts, 1u);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_EQ(source_, destination_);
}

TEST_F(operationsReadTest, ReportsUnregisteredDestinationAndReusesItAfterRegistration) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(target_, {address(destination_), destination_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0xa5);
    destination_.fill(0x31);
    const gtest::LogIgnoreGuard no_registration("has the required registrations");

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    remote.addDesc({address(destination_), block_bytes, 0});
    auto args = options();
    args.notif = "read into unregistered memory";
    nixlOperationsXferReqH *request = nullptr;
    auto status =
        sender_.operations->createXferReq(NIXL_READ, local, remote, target_name, request, &args);
    const char *failure_stage = "creation";
    if (status == NIXL_SUCCESS) {
        ASSERT_NE(request, nullptr);
        failure_stage = "post";
        status = sender_.operations->postXferReq(request);
        if (status == NIXL_IN_PROG) {
            failure_stage = "completion";
            status = awaitWithPeerProgress(request);
        }
    }
    RecordProperty("unregistered_destination_failure_stage", failure_stage);
    EXPECT_TRUE(std::ranges::all_of(source_, [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(received_.empty());
    ASSERT_EQ(status, NIXL_ERR_NOT_FOUND);
    if (request) {
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }

    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    args.notif = "read into registered memory";
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{*args.notif}));
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    EXPECT_TRUE(std::all_of(
        source_.begin() + block_bytes, source_.end(), [](uint8_t value) { return value == 0xa5; }));
}

TEST_F(operationsReadTest, RejectsMultiPairErrorTracking) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    std::fill_n(destination_.begin(), block_bytes, 0x31);
    std::fill_n(destination_.begin() + block_bytes, block_bytes, 0x42);
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (const size_t offset : {size_t{0}, block_bytes}) {
        local.addDesc({address(source_) + offset, block_bytes, 0});
        remote.addDesc({address(destination_) + offset, block_bytes, 0});
    }
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, remote_list), NIXL_SUCCESS);
    const std::array selected{1, 0};
    nixlOperationsXferReqH *request = nullptr;
    auto args = options();
    constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
    for (const auto flags : {errors, errors | NIXL_XFER_TRACK_SUCCESSES}) {
        SCOPED_TRACE(flags);
        args.trackFlags = flags;
        EXPECT_EQ(sender_.operations->createXferReq(
                      NIXL_READ, local, remote, target_name, request, &args),
                  NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(request, nullptr);
        EXPECT_EQ(sender_.operations->makeXferReq(
                      NIXL_READ, local_list, selected, remote_list, selected, request, &args),
                  NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(request, nullptr);
    }
    EXPECT_EQ(target_.control.encodePosts, 0u);
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_READ, local_list, selected, remote_list, selected, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    nixl_xfer_entry_events_t events;
    ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    const std::array<size_t, 2> expected_sizes{block_bytes, 2};
    ASSERT_EQ(events.size(), expected_sizes.size());
    for (size_t i = 0; i < events.size(); ++i) {
        EXPECT_EQ(events[i].index, i);
        EXPECT_EQ(events[i].status, NIXL_SUCCESS);
        const auto *size = std::get_if<xferEntryEventDataCompression>(&events[i].data);
        ASSERT_NE(size, nullptr);
        EXPECT_EQ(size->compressedSize, expected_sizes[i]);
    }
    EXPECT_EQ(source_, destination_);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, ResponderRejectionLeavesEventsUntouchedAfterEarlierDecode) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {address(source_), block_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(target_, {address(destination_), destination_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0xa5);
    destination_.fill(0x31);
    target_.control.holdEncode = 2;
    const gtest::LogIgnoreGuard no_registration("has the required registrations");
    auto args = options();
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixlOperationsXferReqH *request = nullptr;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_BACKEND}};
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 2, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    const bool earlier_decoded = progressPeersUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
        EXPECT_EQ(events.size(), 1u);
        return target_.control.encodePosts == 2 &&
            std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin());
    });
    target_.control.holdEncode = 0;
    ASSERT_TRUE(earlier_decoded);
    EXPECT_EQ(awaitWithPeerProgress(request), NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_NOT_FOUND);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_BACKEND);
    EXPECT_EQ(source_[block_bytes], 0xa5);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, IgnoresDuplicateQueryAndWrongPeerOrDirectionWhileActive) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    constexpr char stranger_name[] = "read-control-stranger";
    operationsPeer stranger;
    nixlAgentConfig core;
    core.useProgThread = true;
    stranger.agent = std::make_unique<nixlAgent>(stranger_name, core);
    ASSERT_EQ(stranger.agent->createBackend("UCX", {}, stranger.ucx), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(loadPeer(stranger, sender_, sender_name));
    ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, stranger, stranger_name));

    source_.fill(0xa5);
    destination_.fill(0x31);
    auto args = options();
    args.notif = "verified read";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, request, args));
    target_.control.holdEncode = 1;
    const auto posted = sender_.operations->postXferReq(request);
    const bool admitted = progressPeersUntil([&] { return target_.control.encodePosts == 1; });
    if (posted != NIXL_IN_PROG || !admitted) {
        target_.control.holdEncode = 0;
    }
    ASSERT_EQ(posted, NIXL_IN_PROG);
    ASSERT_TRUE(admitted);

    const nixlBasicDesc remote_source{address(destination_), block_bytes, 0};
    const nixlBasicDesc local_destination{address(source_), block_bytes, 0};
    const readQuery duplicate{1,
                              1,
                              payload_slot_bytes,
                              payload_slot_bytes,
                              DRAM_SEG,
                              DRAM_SEG,
                              "MOCK_CODEC",
                              {},
                              {{remote_source, local_destination}}};
    const postedChunk wrong_peer{1, 0, local_destination, block_bytes, true, true};
    const postedChunk wrong_direction{1, 0, local_destination, block_bytes, true, false};
    EXPECT_EQ(sender_.agent->genNotif(target_name, serialize(duplicate)), NIXL_SUCCESS);
    EXPECT_EQ(sender_.agent->genNotif(target_name, "duplicate delivered"), NIXL_SUCCESS);
    EXPECT_EQ(stranger.agent->genNotif(sender_name, serialize(wrong_peer)), NIXL_SUCCESS);
    EXPECT_EQ(stranger.agent->genNotif(sender_name, "stranger delivered"), NIXL_SUCCESS);
    EXPECT_EQ(target_.agent->genNotif(sender_name, serialize(wrong_direction)), NIXL_SUCCESS);
    EXPECT_EQ(target_.agent->genNotif(sender_name, "wrong direction delivered"), NIXL_SUCCESS);

    nixl_notifs_t incoming;
    const bool controls_delivered = waitUntil([&] {
        EXPECT_EQ(sender_.operations->getNotifs(incoming), NIXL_SUCCESS);
        EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
        return incoming.contains(stranger_name) && incoming.contains(target_name) &&
            received_.contains(sender_name);
    });
    EXPECT_EQ(incoming[stranger_name], (std::vector<nixl_blob_t>{"stranger delivered"}));
    EXPECT_EQ(incoming[target_name], (std::vector<nixl_blob_t>{"wrong direction delivered"}));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"duplicate delivered"}));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(target_.control.encodePosts, 1u);
    EXPECT_EQ(sender_.control.decodePosts, 0u);
    EXPECT_TRUE(std::ranges::all_of(source_, [](uint8_t value) { return value == 0xa5; }));
    EXPECT_EQ(target_.agent->genNotif(sender_name, serialize(writeDelete{1})), NIXL_SUCCESS);
    target_.control.holdEncode = 0;
    ASSERT_TRUE(controls_delivered);

    received_.clear();
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(target_.control.encodePosts, 1u);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    EXPECT_TRUE(std::all_of(
        source_.begin() + block_bytes, source_.end(), [](uint8_t value) { return value == 0xa5; }));
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{*args.notif}));
}

TEST_F(operationsReadTest, PreparedReadUsesResponderTransportWithManualProgress) {
    sender_.transportProgress = false;
    target_.transportProgress = false;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlBackendH *sender_observer = nullptr, *target_observer = nullptr;
    const gtest::LogIgnoreGuard observer_warning("does not support notification callbacks");
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, sender_observer));
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(target_, target_observer));
    using testing::_;
    EXPECT_CALL(*sender_.transportObserver, prepXfer(NIXL_READ, _, _, _, _, _)).Times(0);

    const nixlBasicDesc source_desc(address(source_), source_.size(), 0);
    const nixlBasicDesc target_desc(address(destination_), destination_.size(), 0);
    nixl_opt_args_t local_registration;
    local_registration.backends = {sender_observer, sender_.codec};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, source_desc, DRAM_SEG, &local_registration));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, target_desc, DRAM_SEG));
    source_.fill(0xa5);
    destination_.fill(0x31);

    constexpr size_t offset = 8;
    constexpr size_t length = 12;
    const std::array indices{0};
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_) + offset, length, 0});
    remote.addDesc({address(destination_) + offset, length, 0});
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    // Capture a local prepared list in which the observer is the only data transport.
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    nixl_opt_args_t incoming_write;
    incoming_write.backends = {sender_.ucx};
    incoming_write.includeConnInfo = true;
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, source_desc, DRAM_SEG, &incoming_write));
    ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, target_, target_name));
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, remote_list), NIXL_SUCCESS);

    // Give the responder only the UCX registration for its payload WRITEs.
    nixl_reg_dlist_t exposed(DRAM_SEG);
    exposed.addDesc(nixlBlobDesc(source_desc, {}));
    nixl_blob_t metadata;
    ASSERT_EQ(sender_.agent->getLocalPartialMD(exposed, metadata, &incoming_write), NIXL_SUCCESS);
    std::string loaded;
    ASSERT_EQ(target_.agent->loadRemoteMD(metadata, loaded), NIXL_SUCCESS);
    ASSERT_EQ(loaded, sender_name);

    auto args = options(true);
    nixlOperationsXferReqH *request = nullptr;
    const auto prepare = [&] {
        return sender_.operations->makeXferReq(
            NIXL_READ, local_list, indices, remote_list, indices, request, &args);
    };

    ASSERT_EQ(prepare(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin() + offset,
                           source_.begin() + offset + length,
                           destination_.begin() + offset));
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    source_.fill(0xa5);
    args.notif = "read completed";

    // Only the responder's encoded staging buffer loses UCX coverage. Both
    // user buffers and the RREQ notification still have a working UCX path.
    nixl_opt_args_t ucx_only;
    ucx_only.backends = {target_.ucx};
    ASSERT_NE(target_.control.payload, 0u);
    nixl_reg_dlist_t pool(DRAM_SEG);
    pool.addDesc({target_.control.payload, 8 * payload_slot_bytes, 0});
    ASSERT_EQ(target_.agent->deregisterMem(pool, &ucx_only), NIXL_SUCCESS);
    const gtest::LogIgnoreGuard transport_submit("has the required registrations");
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");

    ASSERT_EQ(prepare(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_ERR_NOT_FOUND);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(target_.control.encodePosts, 2u);
    EXPECT_EQ(source_[offset], 0xa5);
    EXPECT_TRUE(received_.empty());

    target_.control.failEncodePost = 3;
    ASSERT_EQ(prepare(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{}), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    EXPECT_TRUE(std::equal(source_.begin() + offset,
                           source_.begin() + offset + length,
                           destination_.begin() + offset));
    EXPECT_EQ(source_[offset - 1], 0xa5);
    EXPECT_EQ(source_[offset + length], 0xa5);
    EXPECT_EQ(target_.control.encodePosts, 3u);
    EXPECT_EQ(sender_.control.decodePrepares, 1u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{nixl_blob_t{}}));

    ASSERT_EQ(target_.agent->registerMem(pool, &ucx_only), NIXL_SUCCESS);

    // These observer registrations cover user buffers only. Remove them before pool teardown.
    nixl_opt_args_t observer_only;
    observer_only.backends = {sender_observer};
    ASSERT_EQ(sender_.agent->deregisterMem(exposed, &observer_only), NIXL_SUCCESS);
    observer_only.backends = {target_observer};
    exposed[0] = nixlBlobDesc(target_desc, {});
    ASSERT_EQ(target_.agent->deregisterMem(exposed, &observer_only), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, PostsFinalPayloadWithPriorPutOutstanding) {
    using testing::_;

    sender_.transportProgress = false;
    target_.transportProgress = false;
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    nixlBackendH *sender_observer = nullptr, *target_observer = nullptr;
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, sender_observer));
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(target_, target_observer));
    attachPeer(sender_);
    attachPeer(target_);

    // The responder must use the mock transport for the destination buffer.
    nixl_opt_args_t mock_only;
    mock_only.backends = {sender_observer};
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers(&mock_only));

    size_t posts = 0;
    auto payload_status = NIXL_IN_PROG;
    auto &transport = *target_.transportObserver;
    ON_CALL(transport, postXfer(NIXL_WRITE, _, _, _, _, _))
        .WillByDefault([&](auto &, auto &, auto &, auto &, nixlBackendReqH *&, auto *) {
            ++posts;
            return NIXL_IN_PROG;
        });
    ON_CALL(transport, checkXfer(_)).WillByDefault([&](nixlBackendReqH *) {
        return payload_status;
    });

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 2, request, options()));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_TRUE(progressPeersUntil([&] { return target_.control.encodePosts == 2; }));
    // The next manual pass polls the two encodes and posts both payloads.
    EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
    EXPECT_EQ(posts, 2u);

    const gtest::LogIgnoreGuard transport_poll("MOCK_BACKEND.*returned error status");
    payload_status = NIXL_ERR_BACKEND;
    EXPECT_EQ(awaitWithPeerProgress(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, ReturnsDecodedAndRawChunksWithIdleResponder) {
    sender_.operationsProgress = true;
    sender_.operationsCapture = true;
    target_.operationsProgress = true;
    target_.nativeCapture = false;
    sender_.control.holdDecode = true;
    target_.control.failEncodePrepare = 1;
    target_.control.failEncodePoll = 1;
    const gtest::LogIgnoreGuard encode_prepare("MOCK_CODEC.*failed to prepare the transfer");
    const gtest::LogIgnoreGuard encode_poll("MOCK_CODEC.*returned error status");
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());

    for (size_t i = 0; i < 4; ++i) {
        std::fill_n(destination_.begin() + i * block_bytes, block_bytes, i == 2 ? 0x31 : 0x21 + i);
    }
    auto args = options(true);
    args.notif = "at creation";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 4, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"read decoded"}), NIXL_IN_PROG);

    const bool held = waitUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
        EXPECT_EQ(events.size(), 1u);
        return sender_.control.decodePosts == 2;
    });
    sender_.control.holdDecode = false;
    EXPECT_TRUE(held);

    auto status = NIXL_IN_PROG;
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    do {
        status = sender_.operations->getXferStatus(request, events);
        std::this_thread::sleep_for(1ms);
    } while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline);
    ASSERT_EQ(status, NIXL_SUCCESS);
    EXPECT_EQ(source_, destination_);
    EXPECT_EQ(sender_.control.decodePrepares, 2u);
    EXPECT_EQ(sender_.control.decodePosts, 2u);
    EXPECT_EQ(target_.control.encodePrepares, 4u);
    EXPECT_EQ(target_.control.encodePosts, 3u);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 3 * block_bytes + 2);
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
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"read decoded"}));
}

TEST_F(operationsReadTest, ShutsDownWithActivePeerWork) {
    target_.operationsProgress = true;
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    destination_.fill(0x31);
    target_.control.holdEncode = 1;

    // Start responder-owned work without creating an initiator request to release.
    const nixlBasicDesc source{address(destination_), block_bytes, 0};
    const nixlBasicDesc destination{address(source_), block_bytes, 0};
    readQuery query{};
    query.id = 1;
    query.chunks = 1;
    query.slotBytes = payload_slot_bytes;
    query.stride = payload_slot_bytes;
    query.sourceMem = DRAM_SEG;
    query.destinationMem = DRAM_SEG;
    query.codec = "MOCK_CODEC";
    query.pairs.push_back({source, destination});
    nixl_opt_args_t ucx;
    ucx.backends = {sender_.ucx};
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(query), &ucx), NIXL_SUCCESS);
    const bool started = progressPeersUntil([&] { return target_.control.encodePosts == 1; });
    if (!started) {
        target_.control.holdEncode = 0;
    }
    ASSERT_TRUE(started);

    // A native child may need to finish during teardown. Let it drain after requesting stop.
    const std::jthread release_codec([&] {
        std::this_thread::sleep_for(10ms);
        target_.control.holdEncode = 0;
    });
    target_.operations.reset();
}

TEST_F(operationsReadTest, DecodeFailureDrainsBothPeersAndIsolatesConcurrentRead) {
    sender_.control.failDecode = 1;
    sender_.control.holdDecode = true;
    sender_.control.holdDecodeAttempt = 2;
    target_.control.holdEncode = 3;
    const gtest::LogIgnoreGuard decode_failure("MOCK_CODEC.*returned error status");
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    destination_.fill(0x31);
    source_.fill(0x6a);

    nixlOperationsXferReqH *bad = nullptr, *good = nullptr;
    auto args = options();
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 3, bad, args));
    ASSERT_EQ(sender_.operations->postXferReq(bad), NIXL_IN_PROG);
    const bool admitted = progressPeersUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad, events), NIXL_IN_PROG);
        return sender_.control.decodePosts == 2 && target_.control.encodePosts == 3;
    });
    EXPECT_TRUE(admitted);
    EXPECT_EQ(events.size(), 1u);
    sender_.control.holdDecode = false;
    EXPECT_TRUE(progressPeersUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad, events), NIXL_IN_PROG);
        return sender_.control.decodeFailures == 1;
    }));

    // Let the local decode drain while the responder still owns the third encode.
    sender_.control.holdDecodeAttempt = 0;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 3, 1, good, args));
    ASSERT_EQ(sender_.operations->postXferReq(good), NIXL_IN_PROG);
    const auto good_status = awaitWithPeerProgress(good);
    const auto bad_while_responder_held = sender_.operations->getXferStatus(bad, events);
    target_.control.holdEncode = 0;
    ASSERT_EQ(good_status, NIXL_SUCCESS);
    EXPECT_EQ(bad_while_responder_held, NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(bad), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->postXferReq(bad), NIXL_ERR_NOT_ALLOWED);
    EXPECT_EQ(sender_.operations->getXferStatus(bad, events), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->getXferStatus(bad, events), NIXL_ERR_BACKEND);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    ASSERT_EQ(sender_.operations->releaseXferReq(bad), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(good), NIXL_SUCCESS);

    std::fill_n(source_.begin(), 3 * block_bytes, 0x6a);
    const auto decoded = sender_.control.decodePosts.load();
    const postedChunk late{1, 0, {address(source_), block_bytes, 0}, 2, false, true};
    ASSERT_EQ(target_.agent->genNotif(sender_name, serialize(late)), NIXL_SUCCESS);
    ASSERT_EQ(target_.agent->genNotif(sender_name, "late read control delivered"), NIXL_SUCCESS);
    nixl_notifs_t late_marker;
    ASSERT_TRUE(waitUntil([&] {
        EXPECT_EQ(sender_.operations->getNotifs(late_marker), NIXL_SUCCESS);
        return !late_marker.empty();
    }));
    EXPECT_EQ(late_marker[target_name], (std::vector<nixl_blob_t>{"late read control delivered"}));
    EXPECT_EQ(sender_.control.decodePosts, decoded);

    auto fresh_args = args;
    fresh_args.notif = "read after abort";
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 3, 1, good, fresh_args));
    ASSERT_EQ(sender_.operations->postXferReq(good), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(good), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(good), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.decodePosts, decoded + 1);
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{*fresh_args.notif}));
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + 3 * block_bytes, [](uint8_t value) {
        return value == 0x6a;
    }));
    EXPECT_TRUE(std::equal(
        source_.begin() + 3 * block_bytes, source_.end(), destination_.begin() + 3 * block_bytes));
}

TEST_F(operationsReadTest, CapturesEncodedSizeOnResponderAndRejectsSelfRead) {
    sender_.nativeCapture = false;
    sender_.operationsCapture = true;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    const auto args = options();
    nixl_xfer_dlist_t local(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, local, sender_name, request, &args),
        NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);

    nixlOperationsDlistH *local_list = nullptr, *self_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(sender_name, local, self_list), NIXL_SUCCESS);
    const std::array indices{0};
    EXPECT_EQ(sender_.operations->makeXferReq(
                  NIXL_READ, local_list, indices, self_list, indices, request, &args),
              NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(self_list), NIXL_SUCCESS);

    destination_.fill(0x31);
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, request, args));
    nixl_xfer_telem_t telemetry{};
    telemetry.totalBytes = 17;
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NOT_POSTED);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_IN_PROG);
    EXPECT_EQ(telemetry.totalBytes, 17u);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 2u);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, OppositeReadsShareAnIdAndIgnoreLateControls) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    std::fill_n(destination_.begin(), block_bytes, 0x31);
    std::fill_n(source_.begin() + block_bytes, block_bytes, 0x32);

    nixlOperationsXferReqH *forward = nullptr, *reverse = nullptr;
    const auto args = options();
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, forward, args));
    auto reverse_args = args;
    reverse_args.ops.front().backendCfg->handle = target_.codec;
    reverse_args.ops.back().backendCfg->handle = target_.codec;
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(destination_) + block_bytes, block_bytes, 0});
    remote.addDesc({address(source_) + block_bytes, block_bytes, 0});
    ASSERT_EQ(target_.operations->createXferReq(
                  NIXL_READ, local, remote, sender_name, reverse, &reverse_args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(forward), NIXL_IN_PROG);
    ASSERT_EQ(target_.operations->postXferReq(reverse), NIXL_IN_PROG);

    auto forward_status = NIXL_IN_PROG, reverse_status = NIXL_IN_PROG;
    ASSERT_TRUE(progressPeersUntil([&] {
        forward_status = sender_.operations->getXferStatus(forward);
        reverse_status = target_.operations->getXferStatus(reverse);
        return forward_status != NIXL_IN_PROG && reverse_status != NIXL_IN_PROG;
    }));
    EXPECT_EQ(forward_status, NIXL_SUCCESS);
    EXPECT_EQ(reverse_status, NIXL_SUCCESS);
    EXPECT_TRUE(
        std::equal(source_.begin(), source_.begin() + 2 * block_bytes, destination_.begin()));
    ASSERT_EQ(sender_.operations->releaseXferReq(forward), NIXL_SUCCESS);
    ASSERT_EQ(target_.operations->releaseXferReq(reverse), NIXL_SUCCESS);

    ASSERT_EQ(target_.agent->genNotif(sender_name, serialize(readAbortAck{1})), NIXL_SUCCESS);
    ASSERT_EQ(target_.agent->genNotif(sender_name, serialize(readReject{1, NIXL_ERR_BACKEND})),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(readAbort{1})), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, 0, 1, forward, args));
    ASSERT_EQ(sender_.operations->postXferReq(forward), NIXL_IN_PROG);
    EXPECT_EQ(awaitWithPeerProgress(forward), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(forward), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, PeerReadAndWriteShareAnIdAndNotifyBothPeers) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x6a);
    destination_.fill(0xa5);
    std::fill_n(source_.begin(), block_bytes, 0x31);
    std::fill_n(source_.begin() + 2 * block_bytes, 2 * block_bytes, 0x52);
    const auto original_source = source_;
    auto expected = destination_;
    std::copy_n(source_.begin(), block_bytes, expected.begin());
    std::copy_n(
        source_.begin() + 2 * block_bytes, 2 * block_bytes, expected.begin() + 2 * block_bytes);

    auto write_args = options();
    write_args.notif = "concurrent write";
    auto read_args = optionsFor(target_);
    read_args.notif = "concurrent read";
    nixlOperationsXferReqH *write_request = nullptr, *read_request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, 0, 1, write_request, write_args));
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(destination_) + 2 * block_bytes, 2 * block_bytes, 0});
    remote.addDesc({address(source_) + 2 * block_bytes, 2 * block_bytes, 0});
    ASSERT_EQ(target_.operations->createXferReq(
                  NIXL_READ, local, remote, sender_name, read_request, &read_args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(write_request), NIXL_IN_PROG);
    ASSERT_EQ(target_.operations->postXferReq(read_request), NIXL_IN_PROG);
    auto write_status = NIXL_IN_PROG;
    auto read_status = NIXL_IN_PROG;
    nixl_notifs_t incoming;
    ASSERT_TRUE(waitUntil([&] {
        EXPECT_EQ(sender_.operations->getNotifs(incoming), NIXL_SUCCESS);
        EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
        write_status = sender_.operations->getXferStatus(write_request);
        read_status = target_.operations->getXferStatus(read_request);
        return write_status != NIXL_IN_PROG && read_status != NIXL_IN_PROG && !incoming.empty() &&
            !received_.empty();
    }));
    EXPECT_EQ(write_status, NIXL_SUCCESS);
    EXPECT_EQ(read_status, NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releaseXferReq(write_request), NIXL_SUCCESS);
    EXPECT_EQ(target_.operations->releaseXferReq(read_request), NIXL_SUCCESS);
    EXPECT_EQ(source_, original_source);
    EXPECT_EQ(destination_, expected);
    EXPECT_EQ(incoming[target_name], (std::vector<nixl_blob_t>{*read_args.notif}));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{*write_args.notif}));
}

TEST_F(operationsReadTest, ReadsSingleAndMultiChunkDescriptorsWithGuards) {
    ASSERT_NO_FATAL_FAILURE(checkMixedChunkDescriptors(NIXL_READ));
}

TEST_F(operationsReadTest, ResolvesResponderCodecAndWritesRawPayload) {
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    target_.control.failEncodePost = 1;
    destination_.fill(0x31);
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    constexpr size_t slot = 32 * 1024 * 1024;
    readQuery query{
        1,
        1,
        slot,
        slot,
        DRAM_SEG,
        DRAM_SEG,
        "ABSENT_CODEC",
        {},
        {{{address(destination_), block_bytes, 0}, {address(source_), block_bytes, 0}}}};
    const auto exchange_query = [&](nixl_notifs_t &messages) {
        ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(query)), NIXL_SUCCESS);
        EXPECT_TRUE(progressPeersUntil([&] {
            EXPECT_EQ(sender_.agent->getNotifs(messages), NIXL_SUCCESS);
            return !messages.empty();
        }));
        ASSERT_EQ(messages[target_name].size(), 1u);
    };
    nixl_notifs_t messages;
    ASSERT_NO_FATAL_FAILURE(exchange_query(messages));
    const auto rejected = parseSymmetricMessage(messages[target_name].front());
    ASSERT_TRUE(rejected);
    const auto *reject = std::get_if<readReject>(&*rejected);
    ASSERT_NE(reject, nullptr);
    EXPECT_EQ(reject->id, query.id);
    EXPECT_EQ(reject->status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(target_.control.encodePosts, 0u);
    EXPECT_EQ(source_.front(), 0);

    query.id++;
    query.slotBytes /= 2;
    query.codec = "MOCK_CODEC";
    messages.clear();
    ASSERT_NO_FATAL_FAILURE(exchange_query(messages));
    const auto mismatch = parseSymmetricMessage(messages[target_name].front());
    ASSERT_TRUE(mismatch);
    reject = std::get_if<readReject>(&*mismatch);
    ASSERT_NE(reject, nullptr);
    EXPECT_EQ(reject->status, NIXL_ERR_INVALID_PARAM);

    query.id++;
    query.slotBytes = slot;
    messages.clear();
    ASSERT_NO_FATAL_FAILURE(exchange_query(messages));
    const auto accepted = parseSymmetricMessage(messages[target_name].front());
    ASSERT_TRUE(accepted);
    const auto *posted = std::get_if<postedChunk>(&*accepted);
    ASSERT_NE(posted, nullptr);
    EXPECT_EQ(posted->id, query.id);
    EXPECT_TRUE(posted->read);
    EXPECT_TRUE(posted->raw);
    EXPECT_EQ(target_.control.encodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
}

} // namespace
