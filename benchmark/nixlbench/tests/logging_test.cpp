/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

constexpr char info_text[] = "reregister_mem requires per-iteration request creation";
constexpr char error_text[] = "prepared_xfer is incompatible with reregister_mem";

class LoggingTest : public testing::Test {
protected:
    void
    SetUp() override {
        std::string pattern =
            (std::filesystem::temp_directory_path() / "nixlbench-log-XXXXXX").string();
        ASSERT_NE(mkdtemp(pattern.data()), nullptr);
        directory_ = pattern;
    }

    void
    TearDown() override {
        std::error_code error;
        std::filesystem::remove_all(directory_, error);
    }

    void
    runWithConflictingOptions(const std::string &environment) const {
        const char *binary = std::getenv("NIXLBENCH_BINARY");
        ASSERT_NE(binary, nullptr);
        const std::string command = "cd '" + directory_.string() + "' && env -u NIXL_LOG_LEVEL " +
            environment + " '" + binary +
            "' --backend=POSIX --reregister_mem --prepared_xfer >stdout.log 2>stderr.log";
        ASSERT_NE(std::system(command.c_str()), 0);
    }

    [[nodiscard]] bool
    hasText(const std::string &file, const std::string &text) const {
        std::ifstream stream(directory_ / file);
        const std::string contents{std::istreambuf_iterator<char>(stream), {}};
        return contents.find(text) != std::string::npos;
    }

private:
    std::filesystem::path directory_;
};

TEST_F(LoggingTest, RecordsGoToStderrAndNixlLogFile) {
    ASSERT_NO_FATAL_FAILURE(
        runWithConflictingOptions("NIXL_LOG_LEVEL=INFO NIXL_LOG_FILE=nixl.log"));
    for (const std::string text : {info_text, error_text}) {
        EXPECT_TRUE(hasText("stderr.log", text)) << text;
        EXPECT_TRUE(hasText("nixl.log", text)) << text;
        EXPECT_FALSE(hasText("stdout.log", text)) << text;
    }
}

TEST_F(LoggingTest, DefaultLevelHidesInfo) {
    ASSERT_NO_FATAL_FAILURE(runWithConflictingOptions(""));
    EXPECT_FALSE(hasText("stderr.log", info_text));
    EXPECT_TRUE(hasText("stderr.log", error_text));
}

} // namespace
