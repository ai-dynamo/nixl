/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "obj_test_base.h"
#include <atomic>
#include <future>
#include <thread>

namespace gtest::obj {
/**
 * Object Plugin Unit Tests
 *
 * Test suites use parameterized testing to reduce code duplication:
 * - ObjClientTests: Runs common tests for all client types (Standard S3, S3 CRT, S3 Accel)
 * - Specialized tests: Client-specific tests (e.g., CRT threshold testing)
 *
 * All tests use a mockS3Client to simulate S3 operations without requiring AWS credentials.
 */

// Test configurations
static const ObjTestConfig standardConfig = {"Standard", {}, "test-standard-agent"};
static const ObjTestConfig crtConfig = {"CRT", {{"crtMinLimit", "1024"}}, "test-crt-agent"};

#if defined HAVE_CUOBJ_CLIENT
static const ObjTestConfig accelConfig = {"Accel",
                                          {{"accelerated", "true"}},
                                          "test-accel-agent",
                                          false};
static const ObjTestConfig dellConfig = {"Dell",
                                         {{"accelerated", "true"}, {"type", "dell"}},
                                         "test-dell-agent",
                                         true};
#endif

// Parameterized tests - run for all client types
TEST_P(objParamTestFixture, EngineInitialization) {
    ASSERT_NE(objEngine_, nullptr);
    EXPECT_EQ(objEngine_->getType(), "OBJ");
    EXPECT_TRUE(objEngine_->supportsCapability(nixl_backend_capability_t::LOCAL));
    EXPECT_FALSE(objEngine_->supportsCapability(nixl_backend_capability_t::REMOTE));
    EXPECT_FALSE(objEngine_->supportsCapability(nixl_backend_capability_t::NOTIF));
    EXPECT_TRUE(mockS3Client_->hasExecutor());
}

TEST_P(objParamTestFixture, GetSupportedMems) {
    auto supported_mems = objEngine_->getSupportedMems();

    // Check expected number of supported memory types based on configuration
    const auto &config = GetParam();
    if (config.supportsVram) {
        EXPECT_EQ(supported_mems.size(), 3); // OBJ_SEG, DRAM_SEG, VRAM_SEG
    } else {
        EXPECT_EQ(supported_mems.size(), 2); // OBJ_SEG, DRAM_SEG
    }

    EXPECT_TRUE(std::find(supported_mems.begin(), supported_mems.end(), OBJ_SEG) !=
                supported_mems.end());
    EXPECT_TRUE(std::find(supported_mems.begin(), supported_mems.end(), DRAM_SEG) !=
                supported_mems.end());

    // Dell configuration should also support VRAM_SEG
    if (config.supportsVram) {
        EXPECT_TRUE(std::find(supported_mems.begin(), supported_mems.end(), VRAM_SEG) !=
                    supported_mems.end());
    }
}

TEST_P(objParamTestFixture, RegisterMemoryObjSeg) {
    nixlBlobDesc mem_desc;
    mem_desc.devId = 42;
    mem_desc.metaInfo = "test-object-key";

    nixlBackendMD *metadata = nullptr;
    nixl_status_t status = objEngine_->registerMem(mem_desc, OBJ_SEG, metadata);

    EXPECT_EQ(status, NIXL_SUCCESS);
    EXPECT_NE(metadata, nullptr);

    status = objEngine_->deregisterMem(metadata);
    EXPECT_EQ(status, NIXL_SUCCESS);
}

TEST_P(objParamTestFixture, RegisterMemoryObjSegWithoutKey) {
    nixlBlobDesc mem_desc;
    mem_desc.devId = 99;
    mem_desc.metaInfo = ""; // Empty key - engine will generate a key

    nixlBackendMD *metadata = nullptr;
    nixl_status_t status = objEngine_->registerMem(mem_desc, OBJ_SEG, metadata);

    EXPECT_EQ(status, NIXL_SUCCESS);
    EXPECT_NE(metadata, nullptr);

    status = objEngine_->deregisterMem(metadata);
    EXPECT_EQ(status, NIXL_SUCCESS);
}

TEST_P(objParamTestFixture, RegisterMemoryDuplicateObjDevId) {
    std::vector<char> test_buffer(64, 'x');

    nixlBlobDesc local_desc(
        reinterpret_cast<uintptr_t>(test_buffer.data()), test_buffer.size(), 1, "");
    nixlBackendMD *local_metadata = nullptr;
    ASSERT_EQ(objEngine_->registerMem(local_desc, DRAM_SEG, local_metadata), NIXL_SUCCESS);

    constexpr uint64_t dev_id = 42;
    nixlBlobDesc registered_desc(0, 512, dev_id, "test-object-key-1");
    nixlBlobDesc duplicate_desc(1024, 512, dev_id, "test-object-key-2");
    nixlBackendMD *registered_metadata = nullptr;
    nixlBackendMD *duplicate_metadata = nullptr;
    ASSERT_EQ(objEngine_->registerMem(registered_desc, OBJ_SEG, registered_metadata), NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->registerMem(duplicate_desc, OBJ_SEG, duplicate_metadata),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(duplicate_metadata, nullptr);

    // A rejected duplicate must leave the original registration usable.
    nixl_meta_dlist_t local_descs(DRAM_SEG);
    nixl_meta_dlist_t remote_descs(OBJ_SEG);
    local_descs.addDesc(nixlMetaDesc(local_desc.addr, local_desc.len, local_desc.devId));
    remote_descs.addDesc(nixlMetaDesc(registered_desc.addr, test_buffer.size(), dev_id));

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(objEngine_->prepXfer(
                  NIXL_WRITE, local_descs, remote_descs, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->postXfer(
                  NIXL_WRITE, local_descs, remote_descs, initParams_.localAgent, handle, nullptr),
              NIXL_IN_PROG);
    mockS3Client_->execAsync();
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_SUCCESS);
    EXPECT_EQ(objEngine_->releaseReqH(handle), NIXL_SUCCESS);

    ASSERT_EQ(objEngine_->deregisterMem(registered_metadata), NIXL_SUCCESS);

    // Deregistration makes the devId available for a new object registration.
    EXPECT_EQ(objEngine_->registerMem(duplicate_desc, OBJ_SEG, duplicate_metadata), NIXL_SUCCESS);

    EXPECT_EQ(objEngine_->deregisterMem(duplicate_metadata), NIXL_SUCCESS);
    EXPECT_EQ(objEngine_->deregisterMem(local_metadata), NIXL_SUCCESS);
}

TEST_P(objParamTestFixture, RegisterMemoryDramSeg) {
    nixlBlobDesc mem_desc;
    mem_desc.devId = 123;

    nixlBackendMD *metadata = nullptr;
    nixl_status_t status = objEngine_->registerMem(mem_desc, DRAM_SEG, metadata);

    EXPECT_EQ(status, NIXL_SUCCESS);
    if (GetParam().supportsVram) {
        EXPECT_NE(metadata, nullptr);
    } else {
        EXPECT_EQ(metadata, nullptr);
    }

    if (metadata) {
        status = objEngine_->deregisterMem(metadata);
        EXPECT_EQ(status, NIXL_SUCCESS);
    }
}

TEST_P(objParamTestFixture, RegisterMemoryVramSeg) {
    if (!GetParam().supportsVram) {
        GTEST_SKIP() << "Test requires VRAM support";
    }
    nixlBlobDesc mem_desc;
    mem_desc.devId = 123;

    nixlBackendMD *metadata = nullptr;
    nixl_status_t status = objEngine_->registerMem(mem_desc, VRAM_SEG, metadata);

    EXPECT_EQ(status, NIXL_SUCCESS);
    EXPECT_NE(metadata, nullptr);

    status = objEngine_->deregisterMem(metadata);
    EXPECT_EQ(status, NIXL_SUCCESS);
}

TEST_P(objParamTestFixture, NullHandlePostXfer) {
    nixlBackendReqH *handle = nullptr;
    nixl_meta_dlist_t local_descs(DRAM_SEG);
    nixl_meta_dlist_t remote_descs(OBJ_SEG);
    nixl_status_t status =
        objEngine_->postXfer(NIXL_WRITE, local_descs, remote_descs, "", handle, nullptr);
    EXPECT_EQ(status, NIXL_ERR_INVALID_PARAM);
}

TEST_P(objParamTestFixture, NullHandleCheckXfer) {
    nixl_status_t status = objEngine_->checkXfer(nullptr);
    EXPECT_EQ(status, NIXL_ERR_INVALID_PARAM);
}

TEST_P(objParamTestFixture, NullHandleReleaseReqH) {
    nixl_status_t status = objEngine_->releaseReqH(nullptr);
    EXPECT_EQ(status, NIXL_ERR_INVALID_PARAM);
}

TEST_P(objParamTestFixture, WriteTransfer) {
    testTransferWithSize(NIXL_WRITE, 1024, "-" + GetParam().name);
}

TEST_P(objParamTestFixture, ReadTransfer) {
    testTransferWithSize(NIXL_READ, 1024, "-" + GetParam().name);
}

TEST_P(objParamTestFixture, MultiDescriptorWrite) {
    testMultiDescriptorWithSizes(NIXL_WRITE, 1024, 1024, "-" + GetParam().name);
}

TEST_P(objParamTestFixture, MultiDescriptorRead) {
    testMultiDescriptorWithSizes(NIXL_READ, 1024, 1024, "-" + GetParam().name);
}

TEST_P(objParamTestFixture, TransferFailureHandling) {
    testTransferFailure(NIXL_WRITE, 1024, "-" + GetParam().name);
}

TEST_P(objParamTestFixture, CheckObjectExists) {
    std::string suffix = "-" + GetParam().name;
    nixl_reg_dlist_t descs(OBJ_SEG);
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "test-key-1" + suffix));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "test-key-2" + suffix));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "test-key-3" + suffix));
    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);
    ASSERT_EQ(status, NIXL_SUCCESS);

    EXPECT_EQ(resp.size(), 3);
    EXPECT_EQ(resp[0].has_value(), true);
    EXPECT_EQ(resp[1].has_value(), true);
    EXPECT_EQ(resp[2].has_value(), true);

    EXPECT_EQ(mockS3Client_->getCheckedKeys().size(), 3);
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("test-key-1" + suffix));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("test-key-2" + suffix));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("test-key-3" + suffix));
}

TEST_P(objParamTestFixture, CheckObjectExistsAsyncOrdering) {
    std::string suffix = "-" + GetParam().name;

    // Single combined queryMem call with per-key outcomes and staggered delays
    // so responses complete out of order, exercising the slot-mapping logic.
    nixl_reg_dlist_t combined_descs(OBJ_SEG);
    combined_descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "async-key-1" + suffix)); // exists
    combined_descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "async-key-2" + suffix)); // missing
    combined_descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "async-key-3" + suffix)); // exists
    combined_descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "async-key-4" + suffix)); // missing
    combined_descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "async-key-5" + suffix)); // exists

    // Drive per-key outcomes so exist/missing alternate
    mockS3Client_->setKeyOutcome("async-key-1" + suffix, true);
    mockS3Client_->setKeyOutcome("async-key-2" + suffix, false);
    mockS3Client_->setKeyOutcome("async-key-3" + suffix, true);
    mockS3Client_->setKeyOutcome("async-key-4" + suffix, false);
    mockS3Client_->setKeyOutcome("async-key-5" + suffix, true);

    // Stagger delays: earlier keys complete later to force out-of-order completion
    mockS3Client_->setKeyDelay("async-key-1" + suffix, std::chrono::milliseconds(50));
    mockS3Client_->setKeyDelay("async-key-2" + suffix, std::chrono::milliseconds(40));
    mockS3Client_->setKeyDelay("async-key-3" + suffix, std::chrono::milliseconds(30));
    mockS3Client_->setKeyDelay("async-key-4" + suffix, std::chrono::milliseconds(20));
    mockS3Client_->setKeyDelay("async-key-5" + suffix, std::chrono::milliseconds(10));

    std::vector<nixl_query_resp_t> combined_resp;
    nixl_status_t status = objEngine_->queryMem(combined_descs, combined_resp);
    ASSERT_EQ(status, NIXL_SUCCESS);

    ASSERT_EQ(combined_resp.size(), 5);

    // Assert each response corresponds to the descriptor at that index
    EXPECT_TRUE(combined_resp[0].has_value()) << "async-key-1 should exist";
    EXPECT_FALSE(combined_resp[1].has_value()) << "async-key-2 should not exist";
    EXPECT_TRUE(combined_resp[2].has_value()) << "async-key-3 should exist";
    EXPECT_FALSE(combined_resp[3].has_value()) << "async-key-4 should not exist";
    EXPECT_TRUE(combined_resp[4].has_value()) << "async-key-5 should exist";

    // Verify all keys were checked
    EXPECT_EQ(mockS3Client_->getCheckedKeys().size(), 5);
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("async-key-1" + suffix));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("async-key-2" + suffix));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("async-key-3" + suffix));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("async-key-4" + suffix));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("async-key-5" + suffix));
}

TEST_P(objParamTestFixture, CheckObjectExistsAsyncFailure) {
    mockS3Client_->setSimulateSuccess(false);

    std::string suffix = "-" + GetParam().name;
    nixl_reg_dlist_t descs(OBJ_SEG);
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "fail-key-1" + suffix));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "fail-key-2" + suffix));

    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);
    ASSERT_EQ(status, NIXL_SUCCESS);

    EXPECT_EQ(resp.size(), 2);

    // When simulateSuccess is false, objects should appear as non-existent
    EXPECT_EQ(resp[0].has_value(), false);
    EXPECT_EQ(resp[1].has_value(), false);

    EXPECT_EQ(mockS3Client_->getCheckedKeys().size(), 2);
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("fail-key-1" + suffix));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("fail-key-2" + suffix));
}

TEST_P(objParamTestFixture, CheckObjectExistsAsyncEmptyList) {
    nixl_reg_dlist_t descs(OBJ_SEG);
    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);
    ASSERT_EQ(status, NIXL_SUCCESS);

    EXPECT_EQ(resp.size(), 0);
    EXPECT_EQ(mockS3Client_->getCheckedKeys().size(), 0);
}

TEST_P(objParamTestFixture, CheckObjectExistsAsyncRequestError) {
    // Simulate a transient error (e.g. 5xx / auth failure) that should
    // propagate as NIXL_ERR_BACKEND rather than being treated as "not found".
    mockS3Client_->setSimulateError(true);

    std::string suffix = "-" + GetParam().name;
    nixl_reg_dlist_t descs(OBJ_SEG);
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "error-key-1" + suffix));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "error-key-2" + suffix));

    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);

    EXPECT_EQ(status, NIXL_ERR_BACKEND);
    EXPECT_EQ(mockS3Client_->getCheckedKeys().size(), 2);
}

// Instantiate parameterized tests for all client configurations
#if defined HAVE_CUOBJ_CLIENT
INSTANTIATE_TEST_SUITE_P(ObjClientTests,
                         objParamTestFixture,
                         testing::Values(standardConfig, crtConfig, accelConfig, dellConfig),
                         [](const testing::TestParamInfo<ObjTestConfig> &info) {
                             return info.param.name;
                         });
#else
INSTANTIATE_TEST_SUITE_P(ObjClientTests,
                         objParamTestFixture,
                         testing::Values(standardConfig, crtConfig),
                         [](const testing::TestParamInfo<ObjTestConfig> &info) {
                             return info.param.name;
                         });
#endif

// Specialized tests for non-parameterized fixture
/** @brief Release a pending transfer handle before running its completion callback. */
TEST_F(objTestFixture, CancelTransfer) {
    mockS3Client_->setSimulateSuccess(true);

    nixlBlobDesc local_desc, remote_desc;
    local_desc.devId = 1;
    remote_desc.devId = 2;
    remote_desc.metaInfo = "test-cancel-key";

    nixlBackendMD *local_metadata = nullptr;
    nixlBackendMD *remote_metadata = nullptr;

    ASSERT_EQ(objEngine_->registerMem(local_desc, DRAM_SEG, local_metadata), NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->registerMem(remote_desc, OBJ_SEG, remote_metadata), NIXL_SUCCESS);

    nixl_meta_dlist_t local_descs(DRAM_SEG);
    nixl_meta_dlist_t remote_descs(OBJ_SEG);

    std::vector<char> test_buffer(1024);
    nixlMetaDesc local_meta_desc(
        reinterpret_cast<uintptr_t>(test_buffer.data()), test_buffer.size(), 1);
    local_descs.addDesc(local_meta_desc);

    nixlMetaDesc remote_meta_desc(0, test_buffer.size(), 2);
    remote_descs.addDesc(remote_meta_desc);

    nixlBackendReqH *handle = nullptr;

    ASSERT_EQ(objEngine_->prepXfer(
                  NIXL_WRITE, local_descs, remote_descs, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_NE(handle, nullptr);

    nixl_status_t status = objEngine_->postXfer(
        NIXL_WRITE, local_descs, remote_descs, initParams_.localAgent, handle, nullptr);
    EXPECT_EQ(status, NIXL_IN_PROG);
    EXPECT_EQ(mockS3Client_->getPendingCount(), 1);

    status = objEngine_->checkXfer(handle);
    EXPECT_EQ(status, NIXL_IN_PROG);

    // Cancel the transfer before completion by releasing the handle
    // This simulates the cancellation behavior from nixlAgent::releaseXferReq
    status = objEngine_->releaseReqH(handle);
    EXPECT_EQ(status, NIXL_SUCCESS);
    mockS3Client_->execAsync();

    // After cancellation/release, we can't check the transfer status anymore
    // as the handle has been released. This verifies that cancelling pending
    // async tasks is handled correctly by properly cleaning up resources.
    status = objEngine_->deregisterMem(local_metadata);
    EXPECT_EQ(status, NIXL_SUCCESS);
    status = objEngine_->deregisterMem(remote_metadata);
    EXPECT_EQ(status, NIXL_SUCCESS);
}

/** @brief Read the requested object range and leave the unused destination tail zeroed. */
TEST_F(objTestFixture, ReadFromOffset) {
    mockS3Client_->setSimulateSuccess(true);

    std::vector<char> test_buffer(1024);

    nixlBlobDesc local_desc;
    local_desc.devId = 1;
    nixlBackendMD *local_metadata = nullptr;
    ASSERT_EQ(objEngine_->registerMem(local_desc, DRAM_SEG, local_metadata), NIXL_SUCCESS);

    nixlBlobDesc remote_desc;
    remote_desc.devId = 2;
    remote_desc.metaInfo = "test-offset-key";
    nixlBackendMD *remote_metadata = nullptr;
    ASSERT_EQ(objEngine_->registerMem(remote_desc, OBJ_SEG, remote_metadata), NIXL_SUCCESS);

    nixl_meta_dlist_t local_descs(DRAM_SEG);
    nixl_meta_dlist_t remote_descs(OBJ_SEG);

    const size_t offset = 256;
    const size_t length = 512;
    nixlMetaDesc local_meta_desc(
        reinterpret_cast<uintptr_t>(test_buffer.data()), length, local_desc.devId);
    nixlMetaDesc remote_meta_desc(offset, length, remote_desc.devId);
    local_descs.addDesc(local_meta_desc);
    remote_descs.addDesc(remote_meta_desc);

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(objEngine_->prepXfer(
                  NIXL_READ, local_descs, remote_descs, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_NE(handle, nullptr);

    nixl_status_t status = objEngine_->postXfer(
        NIXL_READ, local_descs, remote_descs, initParams_.localAgent, handle, nullptr);
    EXPECT_EQ(status, NIXL_IN_PROG);
    EXPECT_EQ(mockS3Client_->getPendingCount(), 1);
    status = objEngine_->checkXfer(handle);
    EXPECT_EQ(status, NIXL_IN_PROG);

    mockS3Client_->execAsync();
    status = objEngine_->checkXfer(handle);
    EXPECT_EQ(status, NIXL_SUCCESS);
    expectReadPattern({test_buffer.data(), length}, offset);
    EXPECT_TRUE(std::all_of(
        test_buffer.begin() + length, test_buffer.end(), [](char c) { return c == '\0'; }));

    objEngine_->releaseReqH(handle);
    objEngine_->deregisterMem(local_metadata);
    objEngine_->deregisterMem(remote_metadata);
}

// CRT-specific tests for threshold behavior.
// crtMinLimit is set to 5 MiB (the S3 minimum part size) so that partSize is
// not clamped by the CRT SDK and MPU is properly exercised for objects above
// the threshold.
class objCrtTestFixture : public objTestBase, public testing::Test {
protected:
    static constexpr size_t kCrtMinLimit = 5242880; // 5 MiB

    void
    SetUp() override {
        setupEngine("test-crt-agent", {{"crtMinLimit", std::to_string(kCrtMinLimit)}});
    }
};

TEST_F(objCrtTestFixture, TransferAboveThreshold) {
    // 6 MiB: above the 5 MiB CRT threshold, triggers MPU (two parts: 5 MiB + 1 MiB)
    testTransferWithSize(NIXL_WRITE, 6291456, "-crt-above");
}

TEST_F(objCrtTestFixture, TransferBelowThreshold) {
    // 1 MiB: below the 5 MiB CRT threshold, uses standard S3 client
    testTransferWithSize(NIXL_READ, 1048576, "-crt-below");
}

/** @brief Complete WRITE descriptors on opposite sides of the configured CRT threshold. */
TEST_F(objCrtTestFixture, MixedSizeThreshold) {
    // Mixed: 1 MiB (standard client) + 6 MiB (CRT client via MPU)
    testMultiDescriptorWithSizes(NIXL_WRITE, 1048576, 6291456, "-crt-mixed");
}

/** @brief Exercise descriptor routing with independently observable Standard and CRT clients. */
class objCrtRoutingTest : public objTestBase, public testing::TestWithParam<nixl_xfer_op_t> {
protected:
    /**
     * @brief Check routing, completion, payloads, failures, and descriptor cleanup.
     * @param params Backend settings, including the CRT selection threshold.
     * @param sizes Byte count for each transfer descriptor.
     * @param use_crt Expected client for each descriptor; true selects CRT.
     * @param fail_standard Make Standard callbacks report failure.
     * @param fail_crt Make CRT callbacks report failure.
     */
    void
    testRouting(nixl_b_params_t params,
                const std::vector<size_t> &sizes,
                const std::vector<bool> &use_crt,
                bool fail_standard = false,
                bool fail_crt = false) {
        ASSERT_EQ(sizes.size(), use_crt.size());
        auto crt_client = std::make_shared<mockS3Client>();
        setupEngine("test-routing-agent", std::move(params), crt_client);
        mockS3Client_->setSimulateSuccess(!fail_standard);
        crt_client->setSimulateSuccess(!fail_crt);

        std::vector<std::vector<char>> buffers;
        std::vector<nixlBackendMD *> local_metadata(sizes.size(), nullptr);
        std::vector<nixlBackendMD *> remote_metadata(sizes.size(), nullptr);
        nixl_meta_dlist_t local_descs(DRAM_SEG);
        nixl_meta_dlist_t remote_descs(OBJ_SEG);
        for (size_t i = 0; i < sizes.size(); ++i) {
            buffers.emplace_back(sizes[i], '?');
            nixlBlobDesc local_desc(
                reinterpret_cast<uintptr_t>(buffers.back().data()), sizes[i], 1, "");
            nixlBlobDesc remote_desc(0, sizes[i], i + 2, "routing-key-" + std::to_string(i));
            ASSERT_EQ(objEngine_->registerMem(local_desc, DRAM_SEG, local_metadata[i]),
                      NIXL_SUCCESS);
            ASSERT_EQ(objEngine_->registerMem(remote_desc, OBJ_SEG, remote_metadata[i]),
                      NIXL_SUCCESS);
            local_descs.addDesc(nixlMetaDesc(local_desc.addr, sizes[i], local_desc.devId));
            // Nonzero, distinct offsets also exercise read-pattern validation.
            remote_descs.addDesc(nixlMetaDesc(7 + i * 29, sizes[i], remote_desc.devId));
        }

        nixlBackendReqH *handle = nullptr;
        ASSERT_EQ(
            objEngine_->prepXfer(
                GetParam(), local_descs, remote_descs, initParams_.localAgent, handle, nullptr),
            NIXL_SUCCESS);
        ASSERT_NE(handle, nullptr);
        EXPECT_EQ(
            objEngine_->postXfer(
                GetParam(), local_descs, remote_descs, initParams_.localAgent, handle, nullptr),
            NIXL_IN_PROG);
        const size_t crt_count = std::count(use_crt.begin(), use_crt.end(), true);
        EXPECT_EQ(mockS3Client_->getPendingCount(), sizes.size() - crt_count);
        EXPECT_EQ(crt_client->getPendingCount(), crt_count);
        std::multiset<std::string> expected_standard_keys, expected_crt_keys;
        for (size_t i = 0; i < sizes.size(); ++i) {
            (use_crt[i] ? expected_crt_keys : expected_standard_keys)
                .insert("routing-key-" + std::to_string(i));
        }
        const auto &standard_keys = mockS3Client_->getRequestedKeys();
        const auto &crt_keys = crt_client->getRequestedKeys();
        EXPECT_EQ(std::multiset<std::string>(standard_keys.begin(), standard_keys.end()),
                  expected_standard_keys);
        EXPECT_EQ(std::multiset<std::string>(crt_keys.begin(), crt_keys.end()), expected_crt_keys);
        EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);

        crt_client->execAsync();
        if (crt_count > 0 && crt_count < sizes.size()) {
            EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);
        }
        mockS3Client_->execAsync();
        bool failed = false;
        for (size_t i = 0; i < sizes.size(); ++i) {
            const bool client_failed = use_crt[i] ? fail_crt : fail_standard;
            failed |= client_failed;
            if (GetParam() == NIXL_READ) {
                if (client_failed) {
                    EXPECT_EQ(buffers[i], std::vector<char>(sizes[i], '?'));
                } else {
                    expectReadPattern(buffers[i], 7 + i * 29);
                }
            }
        }
        EXPECT_EQ(objEngine_->checkXfer(handle), failed ? NIXL_ERR_BACKEND : NIXL_SUCCESS);
        EXPECT_EQ(objEngine_->releaseReqH(handle), NIXL_SUCCESS);
        for (size_t i = 0; i < sizes.size(); ++i) {
            EXPECT_EQ(objEngine_->deregisterMem(local_metadata[i]), NIXL_SUCCESS);
            EXPECT_EQ(objEngine_->deregisterMem(remote_metadata[i]), NIXL_SUCCESS);
        }
    }
};

/** @brief An absent CRT threshold sends every descriptor to Standard. */
TEST_P(objCrtRoutingTest, DisabledUsesStandard) {
    testRouting({}, {1023, 1024, 1025}, {false, false, false});
}

/** @brief An explicit zero threshold disables CRT for every descriptor. */
TEST_P(objCrtRoutingTest, ZeroDisablesCrt) {
    testRouting({{"crtMinLimit", "0"}}, {1023, 1024, 1025}, {false, false, false});
}

/** @brief A descriptor one byte below the threshold uses Standard. */
TEST_P(objCrtRoutingTest, BelowThresholdUsesStandard) {
    testRouting({{"crtMinLimit", "1024"}}, {1023}, {false});
}

/** @brief A descriptor exactly at the threshold uses CRT. */
TEST_P(objCrtRoutingTest, AtThresholdUsesCrt) {
    testRouting({{"crtMinLimit", "1024"}}, {1024}, {true});
}

/** @brief A descriptor one byte above the threshold uses CRT. */
TEST_P(objCrtRoutingTest, AboveThresholdUsesCrt) {
    testRouting({{"crtMinLimit", "1024"}}, {1025}, {true});
}

/** @brief Route each descriptor by size and wait for both clients to complete. */
TEST_P(objCrtRoutingTest, MixedDescriptorsUseBothClients) {
    testRouting({{"crtMinLimit", "1024"}}, {1023, 1024, 1025}, {false, true, true});
}

/** @brief A threshold of one selects CRT for every tested descriptor. */
TEST_P(objCrtRoutingTest, CrtOnlyUsesCrt) {
    testRouting({{"crtMinLimit", "1"}}, {1, 1024}, {true, true});
}

/** @brief A failed Standard callback becomes a backend error without changing READ data. */
TEST_P(objCrtRoutingTest, StandardFailurePropagates) {
    testRouting({{"crtMinLimit", "1024"}}, {1023}, {false}, true);
}

/** @brief A failed CRT callback becomes a backend error without changing READ data. */
TEST_P(objCrtRoutingTest, CrtFailurePropagates) {
    testRouting({{"crtMinLimit", "1024"}}, {1024}, {true}, false, true);
}

/** @brief Run every routing case for READ and WRITE with descriptive operation suffixes. */
INSTANTIATE_TEST_SUITE_P(ClientRouting,
                         objCrtRoutingTest,
                         testing::Values(NIXL_READ, NIXL_WRITE),
                         // Use the transfer operation as the parameterized case suffix.
                         [](const testing::TestParamInfo<nixl_xfer_op_t> &info) {
                             return info.param == NIXL_READ ? "Read" : "Write";
                         });


// ---------------------------------------------------------------------------
// Exact-once callback guard tests
// ---------------------------------------------------------------------------

// Fixture that injects the double-callback mock so that every
// checkObjectExistsAsync invocation fires the callback twice.
class objDoubleCallbackFixture : public testing::Test {
protected:
    std::unique_ptr<nixlObjEngine> objEngine_;
    nixlBackendInitParams initParams_;
    nixl_b_params_t customParams_;

    void
    SetUp() override {
        initParams_.localAgent = "test-double-callback";
        initParams_.type = "OBJ";
        initParams_.customParams = &customParams_;
        initParams_.enableProgTh = false;
        initParams_.pthrDelay = 0;
        initParams_.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;

        auto mockClient = std::make_shared<doubleCallbackMockS3Client>();
        objEngine_ = std::make_unique<nixlObjEngine>(&initParams_, mockClient);
    }
};

TEST_F(objDoubleCallbackFixture, QueryMemDuplicateCallback) {
    // Verify that a duplicate callback invocation from the SDK doesn't cause
    // exceptions or corrupt results.  The exact-once guard in engine_impl.cpp
    // (completed->exchange(true)) should make the second invocation a no-op.
    nixl_reg_dlist_t descs(OBJ_SEG);
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "dup-key-1"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "dup-key-2"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "dup-key-3"));

    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);
    ASSERT_EQ(status, NIXL_SUCCESS);

    EXPECT_EQ(resp.size(), 3);
    EXPECT_TRUE(resp[0].has_value());
    EXPECT_TRUE(resp[1].has_value());
    EXPECT_TRUE(resp[2].has_value());
}

// ---------------------------------------------------------------------------
// queryMem robustness tests
// ---------------------------------------------------------------------------

TEST_F(objTestFixture, QueryMemClearsStaleResp) {
    // First queryMem: 3 keys, all exist
    mockS3Client_->setSimulateSuccess(true);

    nixl_reg_dlist_t descs1(OBJ_SEG);
    descs1.addDesc(nixlBlobDesc(nixlBasicDesc(), "stale-key-1"));
    descs1.addDesc(nixlBlobDesc(nixlBasicDesc(), "stale-key-2"));
    descs1.addDesc(nixlBlobDesc(nixlBasicDesc(), "stale-key-3"));

    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs1, resp);
    ASSERT_EQ(status, NIXL_SUCCESS);
    ASSERT_EQ(resp.size(), 3);
    EXPECT_TRUE(resp[0].has_value());
    EXPECT_TRUE(resp[1].has_value());
    EXPECT_TRUE(resp[2].has_value());

    // Second queryMem: 2 keys, both missing — reuses the same resp vector.
    // resp.assign() must clear the 3 stale entries from the first call.
    mockS3Client_->setSimulateSuccess(false);

    nixl_reg_dlist_t descs2(OBJ_SEG);
    descs2.addDesc(nixlBlobDesc(nixlBasicDesc(), "stale-key-4"));
    descs2.addDesc(nixlBlobDesc(nixlBasicDesc(), "stale-key-5"));

    status = objEngine_->queryMem(descs2, resp);
    ASSERT_EQ(status, NIXL_SUCCESS);

    // resp must reflect the second call only: 2 items, both not found
    EXPECT_EQ(resp.size(), 2);
    EXPECT_FALSE(resp[0].has_value());
    EXPECT_FALSE(resp[1].has_value());
}

TEST_F(objTestFixture, QueryMemMixedPerKeyErrors) {
    // Mix of outcomes in a single queryMem call: some keys exist, some are
    // missing, and one returns an error (std::nullopt).  The error should
    // cause NIXL_ERR_BACKEND while the other slots are still populated.
    mockS3Client_->setKeyOutcome("mix-key-1", true); // exists
    mockS3Client_->setKeyOutcome("mix-key-2", false); // missing
    mockS3Client_->setKeyError("mix-key-3"); // transient error

    nixl_reg_dlist_t descs(OBJ_SEG);
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "mix-key-1"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "mix-key-2"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "mix-key-3"));

    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);

    // Should fail because mix-key-3 errored
    EXPECT_EQ(status, NIXL_ERR_BACKEND);

    // Non-error slots should still carry the correct values
    ASSERT_EQ(resp.size(), 3);
    EXPECT_TRUE(resp[0].has_value()) << "mix-key-1 should exist";
    EXPECT_FALSE(resp[1].has_value()) << "mix-key-2 should not exist";
    EXPECT_FALSE(resp[2].has_value()) << "mix-key-3 errored, should be nullopt";

    // All 3 keys should still have been checked
    EXPECT_EQ(mockS3Client_->getCheckedKeys().size(), 3);
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("mix-key-1"));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("mix-key-2"));
    EXPECT_TRUE(mockS3Client_->getCheckedKeys().count("mix-key-3"));
}

// ---------------------------------------------------------------------------
// Exception path tests
// ---------------------------------------------------------------------------

// Mock that throws an exception during checkObjectExistsAsync to test the
// exception handling path in engine_impl.cpp's queryMem.
class exceptionThrowingMockS3Client : public iS3Client {
private:
    std::shared_ptr<asioThreadPoolExecutor> executor_;
    int throw_after_calls_ = 0;
    int call_count_ = 0;

public:
    exceptionThrowingMockS3Client() = default;

    exceptionThrowingMockS3Client(
        [[maybe_unused]] nixl_b_params_t *custom_params,
        std::shared_ptr<Aws::Utils::Threading::Executor> executor = nullptr,
        int throw_after_calls = 0)
        : throw_after_calls_(throw_after_calls) {
        if (executor) {
            executor_ = std::dynamic_pointer_cast<asioThreadPoolExecutor>(executor);
        }
    }

    void
    setExecutor(std::shared_ptr<Aws::Utils::Threading::Executor> executor) override {
        executor_ = std::dynamic_pointer_cast<asioThreadPoolExecutor>(executor);
    }

    void
    putObjectAsync(std::string_view, uintptr_t, size_t, size_t, put_object_callback_t callback)
        override {
        callback(true);
    }

    void
    getObjectAsync(std::string_view, uintptr_t, size_t, size_t, get_object_callback_t callback)
        override {
        callback(true);
    }

    void
    checkObjectExistsAsync(std::string_view key, check_object_callback_t callback) override {
        call_count_++;
        if (call_count_ > throw_after_calls_) {
            throw std::runtime_error("Simulated exception in checkObjectExistsAsync");
        }

        if (executor_) {
            executor_->Submit([callback]() { callback(true); });
        } else {
            callback(true);
        }
    }
};

// Fixture for exception path tests
class objExceptionFixture : public testing::Test {
protected:
    std::unique_ptr<nixlObjEngine> objEngine_;
    nixlBackendInitParams initParams_;
    nixl_b_params_t customParams_;

    void
    SetUp() override {
        initParams_.localAgent = "test-exception";
        initParams_.type = "OBJ";
        initParams_.customParams = &customParams_;
        initParams_.enableProgTh = false;
        initParams_.pthrDelay = 0;
        initParams_.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    }
};

TEST_F(objExceptionFixture, QueryMemExceptionDuringLaunch) {
    // Test that exceptions during async request launch are handled gracefully.
    // The mock throws after N calls, triggering the catch block in queryMem.
    // This verifies the fix for the use-after-free race: the catch block should
    // wait for all in-flight callbacks to complete before returning.
    auto mockClient = std::make_shared<exceptionThrowingMockS3Client>(&customParams_, nullptr, 2);
    objEngine_ = std::make_unique<nixlObjEngine>(&initParams_, mockClient);

    nixl_reg_dlist_t descs(OBJ_SEG);
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "exception-key-1"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "exception-key-2"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "exception-key-3"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "exception-key-4"));

    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);

    // Should return error due to exception during launch
    EXPECT_EQ(status, NIXL_ERR_BACKEND);

    // Response vector should be sized correctly (all slots initialized to nullopt)
    EXPECT_EQ(resp.size(), 4);
}

TEST_F(objExceptionFixture, QueryMemExceptionOnFirstCall) {
    // Test exception on the very first async request launch.
    auto mockClient = std::make_shared<exceptionThrowingMockS3Client>(&customParams_, nullptr, 0);
    objEngine_ = std::make_unique<nixlObjEngine>(&initParams_, mockClient);

    nixl_reg_dlist_t descs(OBJ_SEG);
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "exception-immediate-1"));
    descs.addDesc(nixlBlobDesc(nixlBasicDesc(), "exception-immediate-2"));

    std::vector<nixl_query_resp_t> resp;
    nixl_status_t status = objEngine_->queryMem(descs, resp);

    EXPECT_EQ(status, NIXL_ERR_BACKEND);
    EXPECT_EQ(resp.size(), 2);
}

// ---------------------------------------------------------------------------
// In-flight completion before terminal error reporting tests (issue #3046)
// ---------------------------------------------------------------------------

// Mock S3 client that lets tests complete individual queued callbacks in any
// order without sleeps.
class controlledMockS3Client : public mockS3Client {
public:
    std::function<void()>
    takeCallback(size_t index) {
        auto &callbacks = getPendingCallbacks();
        return std::move(callbacks.at(index));
    }

    void
    completeOne(size_t index) {
        auto cb = takeCallback(index);
        ASSERT_TRUE(cb);
        cb();
    }

    void
    clearCallbacks() {
        getPendingCallbacks().clear();
    }
};

class objErrorWaitFixture : public objTestBase, public testing::TestWithParam<nixl_xfer_op_t> {
protected:
    static constexpr size_t kBufSize = 256;

    std::shared_ptr<controlledMockS3Client> mockClient_;
    std::vector<std::vector<char>> buffers_;
    std::vector<nixlBackendMD *> localMetadata_;
    std::vector<nixlBackendMD *> remoteMetadata_;
    nixl_meta_dlist_t localDescs_{DRAM_SEG};
    nixl_meta_dlist_t remoteDescs_{OBJ_SEG};

    void
    SetUp() override {
        mockClient_ = std::make_shared<controlledMockS3Client>();
        mockS3Client_ = mockClient_;
        initParams_.localAgent = "test-error-wait-agent";
        initParams_.type = "OBJ";
        initParams_.customParams = &customParams_;
        initParams_.enableProgTh = false;
        initParams_.pthrDelay = 0;
        initParams_.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        objEngine_ = std::make_unique<nixlObjEngine>(&initParams_, mockClient_);
    }

    void
    TearDown() override {
        for (nixlBackendMD *md : localMetadata_) {
            EXPECT_EQ(objEngine_->deregisterMem(md), NIXL_SUCCESS);
        }
        for (nixlBackendMD *md : remoteMetadata_) {
            EXPECT_EQ(objEngine_->deregisterMem(md), NIXL_SUCCESS);
        }
    }

    void
    addObjects(const std::vector<std::string> &keys) {
        for (size_t i = 0; i < keys.size(); ++i) {
            buffers_.emplace_back(kBufSize, 'Z');
            nixlBlobDesc local_desc(
                reinterpret_cast<uintptr_t>(buffers_.back().data()), kBufSize, 1, "");
            nixlBlobDesc remote_desc(0, kBufSize, i + 2, keys[i]);
            nixlBackendMD *local_md = nullptr;
            nixlBackendMD *remote_md = nullptr;
            ASSERT_EQ(objEngine_->registerMem(local_desc, DRAM_SEG, local_md), NIXL_SUCCESS);
            ASSERT_EQ(objEngine_->registerMem(remote_desc, OBJ_SEG, remote_md), NIXL_SUCCESS);
            localMetadata_.push_back(local_md);
            remoteMetadata_.push_back(remote_md);
            localDescs_.addDesc(nixlMetaDesc(local_desc.addr, kBufSize, local_desc.devId));
            remoteDescs_.addDesc(nixlMetaDesc(0, kBufSize, remote_desc.devId));
        }
    }
};

/** @brief Wait for all in-flight objects when the first object fails immediately. */
TEST_P(objErrorWaitFixture, EarlyFailureWaitsForRemainingObjects) {
    addObjects({"err-first-0", "err-first-1", "err-first-2"});
    mockClient_->setKeyOutcome("err-first-0", false);
    mockClient_->setKeyOutcome("err-first-1", true);
    mockClient_->setKeyOutcome("err-first-2", true);

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(objEngine_->prepXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->postXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_IN_PROG);
    ASSERT_EQ(mockClient_->getPendingCount(), 3u);

    mockClient_->completeOne(0);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);

    mockClient_->completeOne(1);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);

    mockClient_->completeOne(2);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_ERR_BACKEND);
    // Repeated polls continue reporting the terminal error.
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_ERR_BACKEND);

    if (GetParam() == NIXL_READ) {
        EXPECT_EQ(buffers_[0], std::vector<char>(kBufSize, 'Z'));
        expectReadPattern(buffers_[1]);
        expectReadPattern(buffers_[2]);
    }

    EXPECT_EQ(objEngine_->releaseReqH(handle), NIXL_SUCCESS);
}

/** @brief Retain the error across out-of-order completion and wait for the last object. */
TEST_P(objErrorWaitFixture, OutOfOrderFailureWaitsForAllObjects) {
    addObjects({"ooo-0", "ooo-1", "ooo-2"});
    mockClient_->setKeyOutcome("ooo-0", true);
    mockClient_->setKeyOutcome("ooo-1", false);
    mockClient_->setKeyOutcome("ooo-2", false);

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(objEngine_->prepXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->postXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_IN_PROG);
    ASSERT_EQ(mockClient_->getPendingCount(), 3u);

    mockClient_->completeOne(1);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);

    mockClient_->completeOne(2);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);

    mockClient_->completeOne(0);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_ERR_BACKEND);

    EXPECT_EQ(objEngine_->releaseReqH(handle), NIXL_SUCCESS);
}

/** @brief Complete out of order without errors and return NIXL_SUCCESS only when all finish. */
TEST_P(objErrorWaitFixture, DelayedOutOfOrderSuccess) {
    addObjects({"ok-0", "ok-1", "ok-2"});
    mockClient_->setSimulateSuccess(true);

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(objEngine_->prepXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->postXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_IN_PROG);
    ASSERT_EQ(mockClient_->getPendingCount(), 3u);

    mockClient_->completeOne(2);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);

    mockClient_->completeOne(0);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);

    mockClient_->completeOne(1);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_SUCCESS);

    if (GetParam() == NIXL_READ) {
        for (const auto &buf : buffers_) {
            expectReadPattern(buf);
        }
    }

    EXPECT_EQ(objEngine_->releaseReqH(handle), NIXL_SUCCESS);
}

/** @brief Reposting a handle after a failed transfer resets the saved error state. */
TEST_P(objErrorWaitFixture, RepostAfterFailureResetsError) {
    addObjects({"repost-0", "repost-1"});
    mockClient_->setKeyOutcome("repost-0", false);
    mockClient_->setKeyOutcome("repost-1", true);

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(objEngine_->prepXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->postXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_IN_PROG);

    mockClient_->completeOne(0);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);
    mockClient_->completeOne(1);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_ERR_BACKEND);
    mockClient_->clearCallbacks();

    // Repost with all objects succeeding.
    mockClient_->setKeyOutcome("repost-0", true);
    mockClient_->setKeyOutcome("repost-1", true);
    ASSERT_EQ(objEngine_->postXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_IN_PROG);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);
    mockClient_->completeOne(0);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_IN_PROG);
    mockClient_->completeOne(1);
    EXPECT_EQ(objEngine_->checkXfer(handle), NIXL_SUCCESS);

    EXPECT_EQ(objEngine_->releaseReqH(handle), NIXL_SUCCESS);
}

/** @brief Keep returning NIXL_IN_PROG while a delayed background callback still uses buffers. */
TEST_P(objErrorWaitFixture, DelayedBackgroundCompletionDoesNotUseBufferAfterTerminalStatus) {
    addObjects({"bg-fail", "bg-slow"});
    mockClient_->setKeyOutcome("bg-fail", false);
    mockClient_->setKeyOutcome("bg-slow", true);

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(objEngine_->prepXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_EQ(objEngine_->postXfer(
                  GetParam(), localDescs_, remoteDescs_, initParams_.localAgent, handle, nullptr),
              NIXL_IN_PROG);
    ASSERT_EQ(mockClient_->getPendingCount(), 2u);

    auto slow_cb = mockClient_->takeCallback(1);
    ASSERT_TRUE(slow_cb);

    std::promise<void> release_slow;
    std::shared_future<void> release_future = release_slow.get_future().share();
    std::promise<void> slow_started;
    std::atomic<bool> slow_done{false};

    std::thread slow_worker(
        [slow_cb = std::move(slow_cb), release_future, &slow_started, &slow_done]() {
            slow_started.set_value();
            release_future.wait();
            slow_cb();
            slow_done.store(true, std::memory_order_release);
        });

    slow_started.get_future().wait();
    // First object fails while the second callback is still blocked on slow_worker.
    mockClient_->completeOne(0);
    nixl_status_t status = objEngine_->checkXfer(handle);
    EXPECT_EQ(status, NIXL_IN_PROG);

    release_slow.set_value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
        status = objEngine_->checkXfer(handle);
        if (status == NIXL_IN_PROG) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    slow_worker.join();
    EXPECT_TRUE(slow_done.load(std::memory_order_acquire));
    EXPECT_EQ(status, NIXL_ERR_BACKEND);

    if (GetParam() == NIXL_READ) {
        expectReadPattern(buffers_[1]);
    }

    EXPECT_EQ(objEngine_->releaseReqH(handle), NIXL_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(ObjErrorWaitTests,
                         objErrorWaitFixture,
                         testing::Values(NIXL_READ, NIXL_WRITE),
                         [](const testing::TestParamInfo<nixl_xfer_op_t> &info) {
                             return info.param == NIXL_READ ? "Read" : "Write";
                         });

} // namespace gtest::obj
