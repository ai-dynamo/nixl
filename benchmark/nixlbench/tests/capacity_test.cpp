/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/utils.h"

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>

namespace {

class CapacityConfig : public xferBenchConfig {
public:
    using xferBenchConfig::loadParams;
};

int
load(std::initializer_list<std::pair<const char *, std::string>> overrides = {}) {
    gflags::FlagSaver flags;
    for (const auto &[name, value] : {std::pair{"config_file", ""},
                                      {"worker_type", "nixl"},
                                      {"backend", "UCX"},
                                      {"mode", "SG"},
                                      {"scheme", "manytoone"},
                                      {"runtime_type", "ASIO"},
                                      {"initiator_seg_type", "DRAM"},
                                      {"target_seg_type", "DRAM"},
                                      {"total_buffer_size", "33554432"},
                                      {"num_initiator_dev", "2"},
                                      {"num_target_dev", "1"},
                                      {"num_threads", "1"},
                                      {"num_iter", "16"},
                                      {"warmup_iter", "0"},
                                      {"pipeline_depth", "16"},
                                      {"large_blk_iter_ftr", "16"},
                                      {"start_block_size", "1048576"},
                                      {"max_block_size", "16777216"},
                                      {"start_batch_size", "1"},
                                      {"max_batch_size", "1"},
                                      {"use_device_api", "false"},
                                      {"use_hugepages", "false"}}) {
        if (gflags::SetCommandLineOption(name, value).empty()) {
            std::abort();
        }
    }
    for (const auto &[name, value] : overrides) {
        if (gflags::SetCommandLineOption(name, value.c_str()).empty()) {
            std::abort();
        }
    }
    return CapacityConfig::loadParams();
}

// Run configuration loading in a child so its static state cannot affect other tests.
TEST(CapacityTest, AcceptsMixedDepthSweepAtExactCapacity) {
    EXPECT_EXIT(std::_Exit(load() == 0 ? 0 : 1), ::testing::ExitedWithCode(0), "");
}

TEST(CapacityTest, RejectsBufferBelowExactCapacity) {
    EXPECT_EXIT(std::_Exit(load({{"total_buffer_size", "33554428"}}) != 0 ? 0 : 1),
                ::testing::ExitedWithCode(0),
                "SG manytoone requires.*block_size=1048576, descriptor_depth=16");
    // The same rejection must hold when the final block is reduced.
    EXPECT_EXIT(
        std::_Exit(
            load({{"total_buffer_size", "33554428"}, {"max_block_size", "2097152"}}) != 0 ? 0 : 1),
        ::testing::ExitedWithCode(0),
        "block_size=1048576, descriptor_depth=16");
}

} // namespace
