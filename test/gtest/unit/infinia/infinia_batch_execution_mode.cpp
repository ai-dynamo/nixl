/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 DataDirect Networks, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "infinia_backend.h"

#include <gtest/gtest.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace nixl::config::internal {
// Safe in the isolated child process, before any configuration reads.
void
refreshConfigFileForUnitTest();
} // namespace nixl::config::internal

#ifdef HAVE_RED_ASYNC_2_6
namespace {
using batch_mode_t = red_async::rae_batch_execution_mode_t;
using mode_source_t = nixl::infinia::batchExecutionModeSource_t;

TEST(InfiniaBatchExecutionMode, PreservesDefaults) {
    EXPECT_EQ(INFINIA_DEFAULT_MAX_BATCH_SIZE, 64);
    EXPECT_EQ(INFINIA_DEFAULT_MAX_CONCURRENT_BATCHES, 4);
    EXPECT_EQ(INFINIA_DEFAULT_WORKER_THREADS, 0);
    EXPECT_TRUE(INFINIA_DEFAULT_AUTO_TUNE);
    EXPECT_EQ(INFINIA_DEFAULT_BATCH_EXECUTION_MODE, batch_mode_t::PER_OPERATION);
}

TEST(InfiniaBatchExecutionMode, UsesDefaultWithoutOverrides) {
    const auto result = nixl::infinia::resolveBatchExecutionMode(batch_mode_t::PER_OPERATION);

    EXPECT_TRUE(result.valid);
    EXPECT_EQ(result.mode, batch_mode_t::PER_OPERATION);
    EXPECT_EQ(result.source, mode_source_t::DEFAULT);
}

TEST(InfiniaBatchExecutionMode, AcceptsNormalizedModeNames) {
    for (const auto value : {"cache_batch", "CACHE-BATCH"}) {
        const auto result =
            nixl::infinia::resolveBatchExecutionMode(batch_mode_t::PER_OPERATION, {}, {}, value);
        EXPECT_TRUE(result.valid) << value;
        EXPECT_EQ(result.mode, batch_mode_t::CACHE_BATCH) << value;
        EXPECT_EQ(result.source, mode_source_t::REQUEST) << value;
    }
}

TEST(InfiniaBatchExecutionMode, RejectsInvalidValuesAtEveryLevel) {
    auto result = nixl::infinia::resolveBatchExecutionMode(batch_mode_t::PER_OPERATION, "invalid");
    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.source, mode_source_t::TOML);

    result = nixl::infinia::resolveBatchExecutionMode(
        batch_mode_t::PER_OPERATION, "cache_batch", "invalid");
    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.source, mode_source_t::BACKEND_PARAM);

    result = nixl::infinia::resolveBatchExecutionMode(
        batch_mode_t::PER_OPERATION, "cache_batch", "per_operation", "invalid");
    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.source, mode_source_t::REQUEST);
}

TEST(InfiniaBatchExecutionMode, AppliesDocumentedPrecedence) {
    auto result =
        nixl::infinia::resolveBatchExecutionMode(batch_mode_t::PER_OPERATION, "cache_batch");
    EXPECT_EQ(result.mode, batch_mode_t::CACHE_BATCH);
    EXPECT_EQ(result.source, mode_source_t::TOML);

    result = nixl::infinia::resolveBatchExecutionMode(
        batch_mode_t::PER_OPERATION, "cache_batch", "per_operation");
    EXPECT_EQ(result.mode, batch_mode_t::PER_OPERATION);
    EXPECT_EQ(result.source, mode_source_t::BACKEND_PARAM);

    result = nixl::infinia::resolveBatchExecutionMode(
        batch_mode_t::PER_OPERATION, "cache_batch", "per_operation", "cache_batch");
    EXPECT_EQ(result.mode, batch_mode_t::CACHE_BATCH);
    EXPECT_EQ(result.source, mode_source_t::REQUEST);
}

TEST(InfiniaBatchExecutionMode, IgnoresInvalidLowerPriorityValues) {
    auto result = nixl::infinia::resolveBatchExecutionMode(
        batch_mode_t::PER_OPERATION, "invalid", "cache_batch");
    EXPECT_TRUE(result.valid);
    EXPECT_EQ(result.mode, batch_mode_t::CACHE_BATCH);
    EXPECT_EQ(result.source, mode_source_t::BACKEND_PARAM);

    result = nixl::infinia::resolveBatchExecutionMode(
        batch_mode_t::CACHE_BATCH, "invalid", "invalid", "per_operation");
    EXPECT_TRUE(result.valid);
    EXPECT_EQ(result.mode, batch_mode_t::PER_OPERATION);
    EXPECT_EQ(result.source, mode_source_t::REQUEST);
}

TEST(InfiniaBatchExecutionMode, ReadFailuresBecomeCacheMisses) {
    EXPECT_EQ(nixl::infinia::transferFailureStatus(NIXL_READ), NIXL_ERR_NOT_FOUND);
}

TEST(InfiniaBatchExecutionMode, WriteFailuresDoNotFailInference) {
    EXPECT_EQ(nixl::infinia::transferFailureStatus(NIXL_WRITE), NIXL_SUCCESS);
}

class infiniaBatchExecutionModeConfig : public ::testing::Test {
protected:
    void
    SetUp() override {
        ::testing::FLAGS_gtest_death_test_style = "threadsafe";
        const int fd = mkstemp(config_path_);
        ASSERT_GE(fd, 0);
        close(fd);
        std::ofstream config(config_path_);
        config << "[infinia]\nbatch_execution_mode = 42\n";
        ASSERT_TRUE(config.good());
    }

    void
    TearDown() override {
        std::remove(config_path_);
    }

    char config_path_[64] = "/tmp/nixl-infinia-mode-config-XXXXXX";
};

// An invalid backend mode stops initialization before any SDK/network access.
// With an override, the malformed lower-priority TOML must never be converted.
void
checkModeConfig(const char *path, bool backend_override) {
    if (setenv("NIXL_CONFIG_FILE", path, 1) != 0 || unsetenv("infinia.batch_execution_mode") != 0) {
        _exit(2);
    }
    nixl::config::internal::refreshConfigFileForUnitTest();
    std::remove(path);
    nixl_b_params_t params;
    if (backend_override) {
        params["batch_execution_mode"] = "invalid";
    }
    nixlBackendInitParams init_params{};
    init_params.type = "INFINIA";
    init_params.customParams = &params;
    try {
        infinia_engine engine(&init_params);
        _exit(backend_override && engine.getInitErr() ? 0 : 1);
    }
    catch (const std::runtime_error &) {
        _exit(backend_override ? 1 : 0);
    }
}

TEST_F(infiniaBatchExecutionModeConfig, BackendOverrideSkipsMalformedToml) {
    ASSERT_EXIT(checkModeConfig(config_path_, true), ::testing::ExitedWithCode(0), ".*");
}

TEST_F(infiniaBatchExecutionModeConfig, RejectsMalformedTomlWithoutOverride) {
    ASSERT_EXIT(checkModeConfig(config_path_, false), ::testing::ExitedWithCode(0), ".*");
}
} // namespace

#endif // HAVE_RED_ASYNC_2_6
