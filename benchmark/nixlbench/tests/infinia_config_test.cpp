/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 DataDirect Networks, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/utils.h"

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>

namespace {

// Run each configuration load in a child so NIXL's shared configuration and
// environment changes cannot leak between tests. No backend or transfers are created.
void
checkConfig(const char *benchmark_config, const char *cli_config, const char *expected) {
    gflags::SetCommandLineOption("worker_type", "nixl");
    gflags::SetCommandLineOption("backend", "INFINIA");
    gflags::SetCommandLineOption("config_file", benchmark_config);
    if (*cli_config) {
        gflags::SetCommandLineOption("infinia_config_file", cli_config);
    }
    setenv("NIXL_CONFIG_FILE", "/dev/null", 1);
    char program[] = "nixlbench";
    char *argv[] = {program, nullptr};
    const int result = xferBenchConfig::parseConfig(1, argv);
    const char *resolved = std::getenv("NIXL_CONFIG_FILE");
    const bool matches = result == 0 && xferBenchConfig::infinia_config_file == expected &&
        resolved != nullptr && std::string(resolved) == (*expected ? expected : "/dev/null");
    _exit(matches ? 0 : 1);
}

TEST(InfiniaConfigTest, LoadsCliPath) {
    ASSERT_EXIT(checkConfig("", "/dev/null", "/dev/null"), ::testing::ExitedWithCode(0), ".*");
}

TEST(InfiniaConfigTest, LeavesEnvironmentAloneWithoutPath) {
    ASSERT_EXIT(checkConfig("", "", ""), ::testing::ExitedWithCode(0), ".*");
}

class infiniaTomlConfigTest : public ::testing::Test {
protected:
    void
    SetUp() override {
        const int fd = mkstemp(config_path_);
        ASSERT_GE(fd, 0);
        close(fd);
        std::ofstream config(config_path_);
        config << "infinia_config_file = '/dev/null'\n";
        ASSERT_TRUE(config.good());
    }

    void
    TearDown() override {
        std::remove(config_path_);
    }

    char config_path_[64] = "/tmp/nixlbench-infinia-config-XXXXXX";
};

TEST_F(infiniaTomlConfigTest, LoadsBenchmarkTomlPath) {
    ASSERT_EXIT(checkConfig(config_path_, "", "/dev/null"), ::testing::ExitedWithCode(0), ".*");
}

TEST_F(infiniaTomlConfigTest, CliPathOverridesBenchmarkToml) {
    ASSERT_EXIT(checkConfig(config_path_, "/dev/../dev/null", "/dev/../dev/null"),
                ::testing::ExitedWithCode(0),
                ".*");
}

} // namespace
