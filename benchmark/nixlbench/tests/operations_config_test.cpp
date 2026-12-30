/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/utils.h"

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <initializer_list>
#include <string>
#include <vector>

namespace {

int
loadConfig(std::initializer_list<const char *> flags) {
    std::vector<std::string> storage{"nixlbench", "--backend=UCX"};
    storage.insert(storage.end(), flags.begin(), flags.end());
    std::vector<char *> argv;
    for (auto &value : storage) {
        argv.push_back(value.data());
    }
    return xferBenchConfig::parseConfig(static_cast<int>(argv.size()), argv.data());
}

class OperationsConfigTest : public testing::Test {
private:
    gflags::FlagSaver flags_;
};

TEST_F(OperationsConfigTest, RejectsUnknownOperationsList) {
    EXPECT_EQ(loadConfig({"--operations=compress"}), -1);
    EXPECT_EQ(loadConfig({"--operations=xfer,decompress"}), -1);
}

TEST_F(OperationsConfigTest, RejectsQueryOperation) {
    EXPECT_EQ(loadConfig({"--operations=xfer", "--op_type=QUERY"}), -1);
}

TEST_F(OperationsConfigTest, RejectsDeviceApi) {
    EXPECT_EQ(loadConfig({"--operations=xfer", "--use_device_api=true"}), -1);
}

TEST_F(OperationsConfigTest, RejectsCompressionWithoutVramOnBothPeers) {
    EXPECT_EQ(loadConfig({"--operations=compress,xfer,decompress",
                          "--initiator_seg_type=DRAM",
                          "--target_seg_type=VRAM"}),
              -1);
    EXPECT_EQ(loadConfig({"--operations=compress,xfer,decompress",
                          "--initiator_seg_type=VRAM",
                          "--target_seg_type=DRAM"}),
              -1);
}

TEST_F(OperationsConfigTest, RejectsCompressionWithMoreThanOneDevicePerPeer) {
    EXPECT_EQ(loadConfig({"--operations=compress,xfer,decompress",
                          "--initiator_seg_type=VRAM",
                          "--target_seg_type=VRAM",
                          "--num_initiator_dev=2"}),
              -1);
}

TEST_F(OperationsConfigTest, PlainTransfersKeepPreparedListsWithoutTelemetry) {
    ASSERT_EQ(loadConfig({"--operations=xfer",
                          "--initiator_seg_type=DRAM",
                          "--target_seg_type=DRAM",
                          "--recreate_xfer=false"}),
              0);
    EXPECT_FALSE(xferBenchConfig::recreate_xfer);
    EXPECT_FALSE(xferBenchConfig::telemetry);
}

TEST_F(OperationsConfigTest, CompressedTransfersKeepPreparedListsWithTelemetry) {
    if (!HAVE_CUDA) {
        GTEST_SKIP() << "Compressed operations need a CUDA build";
    }
    ASSERT_EQ(loadConfig({"--operations=compress,xfer,decompress",
                          "--initiator_seg_type=VRAM",
                          "--target_seg_type=VRAM",
                          "--recreate_xfer=false"}),
              0);
    EXPECT_FALSE(xferBenchConfig::recreate_xfer);
    EXPECT_TRUE(xferBenchConfig::telemetry);
}

} // namespace
