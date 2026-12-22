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

#include <algorithm>

namespace nixlOperations::test {

operationsPeerTest::~operationsPeerTest() {
    resetPeers();
}

void
operationsPeerTest::resetPeers() {
    target_.operations.reset();
    sender_.operations.reset();
    target_.agent.reset();
    sender_.agent.reset();
}

void
operationsPeerTest::SetUp() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
        (status == cudaSuccess && count == 0)) {
        GTEST_SKIP() << "Operations pools require a CUDA device";
    }
    ASSERT_EQ(status, cudaSuccess);
    env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
    ucxTls_.addVar("UCX_TLS", "tcp,cuda_copy");
}

void
operationsPeerTest::createPeer(operationsPeer &peer,
                               const std::string &name,
                               bool real_codec,
                               bool attach,
                               size_t granularity) {
    nixlAgentConfig core;
    core.syncMode = peer.syncMode;
    core.useProgThread = peer.transportProgress;
    core.captureTelemetry = peer.nativeCapture;
    peer.agent = std::make_unique<nixlAgent>(name, core);
    if (peer.useUcx) {
        ASSERT_EQ(peer.agent->createBackend("UCX", {}, peer.ucx), NIXL_SUCCESS);
    }
    if (real_codec) {
        ASSERT_EQ(peer.agent->createBackend("NVCOMP", {}, peer.codec), NIXL_SUCCESS);
    } else {
        ASSERT_EQ(peer.agent->createBackend(
                      "MOCK_CODEC",
                      {{"control", std::to_string(reinterpret_cast<uintptr_t>(&peer.control))},
                       {"alignment_bytes", "64"},
                       {"granularity_bytes", std::to_string(granularity)},
                       {"alignment_bytes.UCHAR", "8"},
                       {"granularity_bytes.UCHAR", "4"},
                       {"decode_batch_size", std::to_string(peer.decodeBatchSize)},
                       {"supported_ops", peer.supportedOps}},
                      peer.codec),
                  NIXL_SUCCESS);
    }
    if (attach) {
        attachPeer(peer, real_codec);
    }
}

void
operationsPeerTest::attachPeer(operationsPeer &peer, bool real_codec) {
    peer.operations = std::make_unique<nixlOperationsAgent>(
        nixlOperationsAgentConfig{.agent = peer.agent.get(),
                                  .useProgThread = peer.operationsProgress,
                                  .backends = {{real_codec ? "NVCOMP" : "MOCK_CODEC", peer.codec}},
                                  .captureTelemetry = peer.operationsCapture});
}

void
operationsPeerTest::createTransportObserver(operationsPeer &peer, nixlBackendH *&handle) {
    peer.transportObserver = std::make_unique<testing::NiceMock<mocks::GMockBackendEngine>>();
    nixl_b_params_t params;
    peer.transportObserver->SetToParams(params);
    ASSERT_EQ(peer.agent->createBackend(gtest::GetMockBackendName(), params, handle), NIXL_SUCCESS);
}

void
operationsPeerTest::createPeers(bool attach_sender, bool real_codec) {
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, real_codec, attach_sender));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, real_codec));
}

void
operationsPeerTest::registerBuffer(operationsPeer &peer,
                                   const nixlBasicDesc &desc,
                                   nixl_mem_t type,
                                   const nixl_opt_args_t *args) {
    nixl_reg_dlist_t regs(type);
    regs.addDesc(nixlBlobDesc(desc, {}));
    ASSERT_EQ(peer.agent->registerMem(regs, args), NIXL_SUCCESS);
}

void
operationsPeerTest::loadPeer(operationsPeer &local,
                             operationsPeer &remote,
                             const std::string &name) {
    nixl_blob_t metadata;
    ASSERT_EQ(remote.agent->getLocalMD(metadata), NIXL_SUCCESS);
    std::string loaded;
    ASSERT_EQ(local.agent->loadRemoteMD(metadata, loaded), NIXL_SUCCESS);
    ASSERT_EQ(loaded, name);
}

void
operationsPeerTest::exchange() {
    ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, target_, target_name));
    ASSERT_NO_FATAL_FAILURE(loadPeer(target_, sender_, sender_name));
}

nixl_operations_opt_args_t
operationsPeerTest::optionsFor(const operationsPeer &peer, bool override_dtype) {
    nixl_operations_opt_args_t args;
    nixl::ops::backendSpecificCfg codec{peer.codec, {}};
    if (override_dtype) {
        codec.params = {{"data_type", "UCHAR"}, {"compression_algorithm", "ANS"}};
    }
    args.ops = {nixl::ops::opElement(nixl::ops::compression::op_compress_lossless_t{}, codec),
                nixl::ops::op_xfer_t{},
                nixl::ops::opElement(nixl::ops::compression::op_decompress_lossless_t{}, codec)};
    return args;
}

nixl_status_t
operationsPeerTest::awaitWithPeerProgress(nixlOperationsXferReqH *request) {
    nixl_status_t status = NIXL_IN_PROG;
    EXPECT_TRUE(progressPeersUntil([&] {
        status = sender_.operations->getXferStatus(request);
        return status != NIXL_IN_PROG;
    }));
    return status;
}

void
operationsPeerTest::makeRequest(nixl_xfer_op_t op,
                                size_t first,
                                size_t count,
                                nixlOperationsXferReqH *&request,
                                const nixl_operations_opt_args_t &args) {
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (size_t i = first; i < first + count; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        remote.addDesc({address(destination_) + i * block_bytes, block_bytes, 0});
    }
    ASSERT_EQ(sender_.operations->createXferReq(op, local, remote, target_name, request, &args),
              NIXL_SUCCESS);
}

void
operationsPeerTest::registerHostBuffers(const nixl_opt_args_t *sender_hints) {
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG, sender_hints));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(target_, {address(destination_), destination_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
}

void
operationsPeerTest::checkInvalidEncodedSize(nixl_xfer_op_t op) {
    using testing::_;
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    nixlBackendH *sender_observer = nullptr, *target_observer = nullptr;
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, sender_observer));
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(target_, target_observer));
    const bool writing = op == NIXL_WRITE;
    auto &encoder = writing ? sender_ : target_;
    auto &decoder = writing ? target_ : sender_;
    const auto *receive_name = writing ? target_name : sender_name;
    auto &input = writing ? source_ : destination_;
    auto &output = writing ? destination_ : source_;
    auto *encode_observer = writing ? sender_observer : target_observer;
    auto *decode_observer = writing ? target_observer : sender_observer;
    ON_CALL(*decoder.transportObserver, getPublicData(_, _))
        .WillByDefault([](const auto *, auto &metadata) {
            metadata = "payload observer";
            return NIXL_SUCCESS;
        });
    attachPeer(sender_);
    attachPeer(target_);

    // Only the observer covers the rejected destination. UCX still carries controls and
    // serves the valid transfer to a disjoint destination on the same peer.
    nixl_opt_args_t observer_only, ucx_only;
    observer_only.backends = {decode_observer};
    ucx_only.backends = {decoder.ucx, decoder.codec};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(encoder, {address(input), input.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(decoder, {address(output), 2 * block_bytes, 0}, DRAM_SEG, &observer_only));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        decoder, {address(output) + 2 * block_bytes, block_bytes, 0}, DRAM_SEG, &ucx_only));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({encoder.control.payload, block_bytes, 0});
    remote.addDesc({address(output), block_bytes, 0});
    nixlXferReqH *route_check = nullptr;
    ASSERT_EQ(encoder.agent->createXferReq(NIXL_WRITE, local, remote, receive_name, route_check),
              NIXL_SUCCESS);
    nixlBackendH *selected = nullptr;
    ASSERT_EQ(encoder.agent->queryXferBackend(route_check, selected), NIXL_SUCCESS);
    EXPECT_EQ(selected, encode_observer);
    ASSERT_EQ(encoder.agent->releaseXferReq(route_check), NIXL_SUCCESS);
    EXPECT_CALL(*encoder.transportObserver, prepXfer(NIXL_WRITE, _, _, _, _, _)).Times(0);
    EXPECT_CALL(*encoder.transportObserver, postXfer(NIXL_WRITE, _, _, _, _, _)).Times(0);
    input.fill(0x31);
    output.fill(0xa5);
    auto args = options();
    args.notif = "bad encoded size";
    for (const auto reported : {size_t{0}, block_bytes + 1}) {
        SCOPED_TRACE(reported);
        encoder.control.reportedEncodedBytes = reported;
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeRequest(op, 0, 1, request, args));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(awaitWithPeerProgress(request), NIXL_ERR_BACKEND);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        encoder.control.reportedEncodedBytes.reset();
        EXPECT_EQ(decoder.control.decodePosts, 0u);
        EXPECT_TRUE(received_.empty());
        EXPECT_TRUE(std::ranges::all_of(output, [](uint8_t value) { return value == 0xa5; }));
    }
    EXPECT_EQ(encoder.control.encodePosts, 2u);

    args.notif = "valid encoded size";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRequest(op, 2, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(decoder.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(output.begin(), output.begin() + 2 * block_bytes, [](uint8_t value) {
        return value == 0xa5;
    }));
    EXPECT_TRUE(std::all_of(output.begin() + 2 * block_bytes,
                            output.begin() + 3 * block_bytes,
                            [](uint8_t value) { return value == 0x31; }));
    ASSERT_TRUE(progressPeersUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"valid encoded size"}));
}

void
operationsPeerTest::checkMixedChunkDescriptors(nixl_xfer_op_t op) {
    const bool writing = op == NIXL_WRITE;
    auto &encoder = writing ? sender_ : target_;
    auto &decoder = writing ? target_ : sender_;
    encoder.nativeCapture = false;
    decoder.nativeCapture = false;
    encoder.control.inlineEncode = !writing;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    constexpr size_t offset = 2 * block_bytes;
    constexpr size_t long_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t bytes = offset + long_bytes + block_bytes;
    largeSource_.reset(std::aligned_alloc(block_bytes, bytes));
    largeDestination_.reset(std::aligned_alloc(block_bytes, bytes));
    ASSERT_NE(largeSource_, nullptr);
    ASSERT_NE(largeDestination_, nullptr);
    auto *local_buffer = static_cast<uint8_t *>(largeSource_.get());
    auto *remote_buffer = static_cast<uint8_t *>(largeDestination_.get());
    auto *source = writing ? local_buffer : remote_buffer;
    auto *destination = writing ? remote_buffer : local_buffer;
    std::fill_n(source, bytes, 0x74);
    std::fill_n(source, block_bytes, 0x21);
    std::fill_n(source + offset, payload_slot_bytes, 0x31);
    std::fill_n(source + offset + payload_slot_bytes, block_bytes, 0x42);
    std::fill_n(destination, bytes, 0xa5);
    const auto local_addr = reinterpret_cast<uintptr_t>(local_buffer);
    const auto remote_addr = reinterpret_cast<uintptr_t>(remote_buffer);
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
    ASSERT_EQ(sender_.operations->createXferReq(op, local, remote, target_name, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_SUCCESS);
    EXPECT_EQ(encoder.control.encodePosts, 3u);
    EXPECT_EQ(decoder.control.decodePosts, 3u);
    nixl_xfer_entry_events_t events;
    ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    const std::array<size_t, 2> expected_sizes{block_bytes, 2 + block_bytes};
    ASSERT_EQ(events.size(), expected_sizes.size());
    for (size_t i = 0; i < events.size(); ++i) {
        EXPECT_EQ(events[i].index, i);
        EXPECT_EQ(events[i].status, NIXL_SUCCESS);
        const auto *size = std::get_if<xferEntryEventDataCompression>(&events[i].data);
        ASSERT_NE(size, nullptr);
        EXPECT_EQ(size->compressedSize, expected_sizes[i]);
    }
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    EXPECT_EQ(events.size(), expected_sizes.size());
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_TRUE(std::equal(source, source + block_bytes, destination));
    EXPECT_TRUE(std::equal(source + offset, source + offset + long_bytes, destination + offset));
    const auto sentinel = [](uint8_t value) { return value == 0xa5; };
    EXPECT_TRUE(std::all_of(destination + block_bytes, destination + offset, sentinel));
    EXPECT_TRUE(std::all_of(destination + offset + long_bytes, destination + bytes, sentinel));

    const gtest::LogIgnoreGuard decode_failure("MOCK_CODEC.*returned error status");
    decoder.control.failDecode = 5;
    args.trackFlags = NIXL_XFER_TRACK_ERRORS | NIXL_XFER_TRACK_SUCCESSES;
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, remote_list), NIXL_SUCCESS);
    const std::array selected{1};
    ASSERT_EQ(sender_.operations->makeXferReq(
                  op, local_list, selected, remote_list, selected, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitWithPeerProgress(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(decoder.control.decodePosts, 5u);
    events.clear();
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 0u);
    EXPECT_EQ(events.front().status, NIXL_ERR_BACKEND);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(events.front().data));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

} // namespace nixlOperations::test
