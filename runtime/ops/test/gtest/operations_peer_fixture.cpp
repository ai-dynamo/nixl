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
    ASSERT_EQ(peer.agent->createBackend("UCX", {}, peer.ucx), NIXL_SUCCESS);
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

} // namespace nixlOperations::test
