/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "utils/raw_cli.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

namespace nixlbench {
namespace {

    class TemporaryDirectory {
    public:
        TemporaryDirectory() {
            const auto base = std::filesystem::temp_directory_path() / "nixlbench-pr1-XXXXXX";
            std::string pattern = base.string();
            char *created = mkdtemp(pattern.data());
            if (created != nullptr) {
                path_ = created;
            }
        }

        ~TemporaryDirectory() {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
        }

        const std::filesystem::path &
        path() const {
            return path_;
        }

    private:
        std::filesystem::path path_;
    };

    std::string
    shellQuote(const std::string &value) {
        std::string quoted = "'";
        for (const char ch : value) {
            if (ch == '\'') {
                quoted += "'\\''";
            } else {
                quoted += ch;
            }
        }
        return quoted + "'";
    }

    int
    runCommand(const std::string &arguments, const std::filesystem::path &log) {
        const char *binary = std::getenv("NIXLBENCH_BINARY");
        if (binary == nullptr) {
            return -1;
        }
        const std::string command =
            shellQuote(binary) + " " + arguments + " >" + shellQuote(log.string()) + " 2>&1";
        const int status = std::system(command.c_str());
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

    std::string
    smallRawCommand(const std::filesystem::path &path, const std::string &operation) {
        return "raw posix --path " + shellQuote(path.string()) + " --operation " + operation +
            " --total-buffer-size 64KB --start-block-size 4KB --max-block-size 4KB "
            "--iterations 16 --warmup-iterations 0 --check-consistency";
    }

    std::string
    smallLegacyCommand(const std::filesystem::path &path) {
        return "--backend=POSIX --filepath=" + shellQuote(path.string()) +
            " --op_type=WRITE --total_buffer_size=65536 --start_block_size=4096 "
            "--max_block_size=4096 --num_iter=16 --warmup_iter=0 --check_consistency=true";
    }

    size_t
    regularFileCount(const std::filesystem::path &path) {
        return static_cast<size_t>(
            std::count_if(std::filesystem::directory_iterator(path),
                          std::filesystem::directory_iterator(),
                          [](const auto &entry) { return entry.is_regular_file(); }));
    }

    std::string
    readFile(const std::filesystem::path &path) {
        std::ifstream stream(path);
        return {(std::istreambuf_iterator<char>(stream)), {}};
    }

    TEST(PosixIntegrationTest, RawHelpSeparatesSharedAndPluginOptions) {
        TemporaryDirectory directory;
        ASSERT_FALSE(directory.path().empty());
        const auto raw_log = directory.path() / "raw-help.log";
        EXPECT_EQ(runCommand("raw --help", raw_log), 0);

        const auto raw_contents = readFile(raw_log);
        EXPECT_NE(raw_contents.find("Raw benchmark options"), std::string::npos);
        EXPECT_NE(raw_contents.find("FILE_SEG resource options"), std::string::npos);
        EXPECT_EQ(raw_contents.find("Plugin initialization parameters"), std::string::npos);

        const auto posix_log = directory.path() / "posix-help.log";
        EXPECT_EQ(runCommand("raw posix --help", posix_log), 0);

        const auto contents = readFile(posix_log);
        EXPECT_EQ(contents.find("FILE_SEG resource options"), std::string::npos);
        EXPECT_NE(contents.find("Plugin initialization parameters"), std::string::npos);
        EXPECT_NE(contents.find("--plugin-param"), std::string::npos);
        EXPECT_NE(contents.find("Advertised parameters and defaults:"), std::string::npos);
        EXPECT_NE(contents.find("ios_pool_size:"), std::string::npos);
        EXPECT_NE(contents.find("kernel_queue_size:"), std::string::npos);
        EXPECT_EQ(contents.find("KEY VALUE:{"), std::string::npos);
        EXPECT_EQ(contents.find("--io-pool-size"), std::string::npos);
    }

    TEST(PosixIntegrationTest, DryRunDoesNotCreateFiles) {
        TemporaryDirectory directory;
        ASSERT_FALSE(directory.path().empty());
        const auto log = directory.path() / "dry-run.log";
        EXPECT_EQ(runCommand(smallRawCommand(directory.path(), "write") + " --dry-run", log), 0);
        EXPECT_EQ(regularFileCount(directory.path()), 1U); // log only

        const auto contents = readFile(log);
        EXPECT_NE(contents.find("Dry run: no worker was created"), std::string::npos);
        EXPECT_NE(contents.find("benchmark options:"), std::string::npos);
        EXPECT_NE(contents.find("file-resource options:"), std::string::npos);
        EXPECT_NE(contents.find("plugin parameters:"), std::string::npos);
        EXPECT_EQ(contents.find("requested iterations:"), std::string::npos);
    }

    TEST(PosixIntegrationTest, DryRunShowsRequestedAndNormalizedIterations) {
        TemporaryDirectory directory;
        ASSERT_FALSE(directory.path().empty());
        const auto log = directory.path() / "normalized-dry-run.log";
        const std::string command = "raw posix --path " + shellQuote(directory.path().string()) +
            " --total-buffer-size 4MB --start-block-size 2MB --max-block-size 2MB "
            "--iterations 17 --warmup-iterations 1 --dry-run";
        EXPECT_EQ(runCommand(command, log), 0);
        EXPECT_EQ(regularFileCount(directory.path()), 1U); // log only

        const auto contents = readFile(log);
        EXPECT_NE(contents.find("requested iterations: 17 (warmup 1)"), std::string::npos);
        EXPECT_NE(contents.find("normalized iterations: 32 (warmup 16)"), std::string::npos);
        EXPECT_NE(contents.find("aligned for thread and large-block iteration distribution"),
                  std::string::npos);
    }

    TEST(PosixIntegrationTest, RawWriteReadAndPluginOverridePassConsistencyChecks) {
        TemporaryDirectory write_directory;
        TemporaryDirectory read_directory;
        const auto write_log = write_directory.path() / "write.log";
        ASSERT_EQ(runCommand(smallRawCommand(write_directory.path(), "write") +
                                 " --plugin-param ios_pool_size 4096",
                             write_log),
                  0);
        ASSERT_EQ(runCommand(smallRawCommand(read_directory.path(), "read"),
                             read_directory.path() / "read.log"),
                  0);
        EXPECT_GE(regularFileCount(write_directory.path()), 2U);
        EXPECT_GE(regularFileCount(read_directory.path()), 2U);

        const auto contents = readFile(write_log);
        EXPECT_NE(contents.find("ios_pool_size: 4096"), std::string::npos);
        EXPECT_NE(contents.find("POSIX backend with plugin parameters from raw CLI"),
                  std::string::npos);
    }

    TEST(PosixIntegrationTest, LegacyAndRawEquivalentWriteConfigurationsBothPass) {
        TemporaryDirectory legacy_directory;
        TemporaryDirectory raw_directory;
        const auto legacy_log = legacy_directory.path() / "legacy.log";
        const auto raw_log = raw_directory.path() / "raw.log";
        EXPECT_EQ(runCommand(smallLegacyCommand(legacy_directory.path()), legacy_log), 0);
        EXPECT_EQ(runCommand(smallRawCommand(raw_directory.path(), "write"), raw_log), 0);
        const auto legacy_contents = readFile(legacy_log);
        const auto raw_contents = readFile(raw_log);
        EXPECT_NE(legacy_contents.find("NIXLBench Configuration"), std::string::npos);
        EXPECT_NE(legacy_contents.find("POSIX backend with API type:"), std::string::npos);
        EXPECT_NE(raw_contents.find("Resolved NIXLBench plan"), std::string::npos);
        EXPECT_NE(raw_contents.find("POSIX backend with plugin parameters from raw CLI"),
                  std::string::npos);
        EXPECT_EQ(raw_contents.find("NIXLBench Configuration"), std::string::npos);
        EXPECT_EQ(raw_contents.find("POSIX API type (--posix_api_type"), std::string::npos);
        EXPECT_EQ(raw_contents.find("POSIX IO pool size (--posix_ios_pool_size"),
                  std::string::npos);
        EXPECT_EQ(raw_contents.find("POSIX kernel queue size (--posix_kernel_queue_size"),
                  std::string::npos);
    }

    TEST(PosixIntegrationTest, ShortPipelinesPassReadWriteConsistency) {
        struct Case {
            int depth;
            int iterations;
            int warmup;
        };

        for (const auto &test_case : {Case{3, 2, 0}, Case{4, 2, 3}, Case{4, 4, 2}, Case{3, 7, 2}}) {
            for (const std::string operation : {"READ", "WRITE"}) {
                for (const std::string lifecycle :
                     {"",
                      " --prepared_xfer=true --recreate_xfer=true",
                      " --reregister_mem=true --recreate_xfer=true"}) {
                    TemporaryDirectory directory;
                    const auto log = directory.path() / "pipeline.log";
                    const std::string command =
                        "--backend=POSIX --filepath=" + shellQuote(directory.path().string()) +
                        " --op_type=" + operation +
                        " --total_buffer_size=16384"
                        " --start_block_size=4096 --max_block_size=4096"
                        " --start_batch_size=1 --max_batch_size=1 --large_blk_iter_ftr=1"
                        " --check_consistency=true --pipeline_depth=" +
                        std::to_string(test_case.depth) +
                        " --num_iter=" + std::to_string(test_case.iterations) +
                        " --warmup_iter=" + std::to_string(test_case.warmup) + lifecycle;
                    ASSERT_EQ(runCommand(command, log), 0) << readFile(log);
                }
            }
        }
    }

    TEST(PosixIntegrationTest, CappedPipelinePreservesBatchSize) {
        TemporaryDirectory directory;
        const auto file = directory.path() / "pipeline.bin";
        const auto log = directory.path() / "pipeline.log";
        const std::string command = "--backend=POSIX --filenames=" + shellQuote(file.string()) +
            " --op_type=WRITE --total_buffer_size=16384"
            " --start_block_size=4096 --max_block_size=4096"
            " --start_batch_size=1 --max_batch_size=1 --large_blk_iter_ftr=1"
            " --pipeline_depth=4 --num_iter=2 --warmup_iter=0 --check_consistency=true";
        ASSERT_EQ(runCommand(command, log), 0) << readFile(log);
        const auto contents = readFile(file);
        ASSERT_EQ(contents.size(), 16384U);
        // Two batch-one requests write 8 KiB; capping must not double their batch size.
        EXPECT_EQ(contents.substr(0, 8192), std::string(8192, '\xbb'));
        EXPECT_EQ(contents.substr(8192), std::string(8192, '\xaa'));
    }

    TEST(PosixIntegrationTest, LargeBlocksWithShortWarmupPassConsistency) {
        for (const std::string operation : {"READ", "WRITE"}) {
            TemporaryDirectory directory;
            const auto log = directory.path() / "pipeline.log";
            const std::string command =
                "--backend=POSIX --filepath=" + shellQuote(directory.path().string()) +
                " --op_type=" + operation +
                " --total_buffer_size=12582912"
                " --start_block_size=2097152 --max_block_size=2097152"
                " --start_batch_size=1 --max_batch_size=1 --num_threads=2"
                " --pipeline_depth=3 --num_iter=96 --warmup_iter=64"
                " --prepared_xfer=true --check_consistency=true";
            ASSERT_EQ(runCommand(command, log), 0) << readFile(log);
        }
    }

    TEST(PosixIntegrationTest, PipelineWarningUsesDescriptorDepthAndOneThreadPerPhase) {
        struct Case {
            int iterations;
            int warmup;
            bool warns;
        };

        // Two workers: only unequal phases with more than one iteration should warn.
        for (const auto &test_case : {Case{4, 6, true},
                                      Case{6, 4, true},
                                      Case{6, 2, false},
                                      Case{4, 0, false},
                                      Case{6, 6, false}}) {
            TemporaryDirectory directory;
            const auto log = directory.path() / "pipeline-warning.log";
            const std::string command =
                "--backend=POSIX --filepath=" + shellQuote(directory.path().string()) +
                " --op_type=WRITE --total_buffer_size=32768"
                " --start_block_size=4096 --max_block_size=4096"
                " --start_batch_size=1 --max_batch_size=1 --num_threads=2"
                " --pipeline_depth=4 --large_blk_iter_ftr=1 --check_consistency=true"
                " --num_iter=" +
                std::to_string(test_case.iterations) +
                " --warmup_iter=" + std::to_string(test_case.warmup);
            ASSERT_EQ(runCommand(command, log), 0) << readFile(log);
            const auto contents = readFile(log);
            const auto warning = contents.find("Warning: capping descriptor_depth");
            if (test_case.warns) {
                ASSERT_NE(warning, std::string::npos) << contents;
                EXPECT_NE(contents.find("capping descriptor_depth from 3 to 2 (phase num_iter=2)"),
                          std::string::npos);
                EXPECT_EQ(contents.find("Warning: capping descriptor_depth", warning + 1),
                          std::string::npos);
            } else {
                EXPECT_EQ(warning, std::string::npos) << contents;
            }
            EXPECT_EQ(contents.find("Warning: pipeline_depth"), std::string::npos);
        }
    }

    TEST(PosixIntegrationTest, RejectsConflictingAdvertisedQueueSelectors) {
        std::string error;
        const auto metadata = discoverPluginMetadata("POSIX", error);
        ASSERT_TRUE(metadata) << error;

        std::vector<std::string> selectors;
        for (const char *key : {"use_aio", "use_uring", "use_posix_aio"}) {
            if (metadata->parameters.find(key) != metadata->parameters.end()) {
                selectors.emplace_back(key);
            }
        }
        if (selectors.size() < 2) {
            GTEST_SKIP() << "Fewer than two POSIX I/O queue selectors are available";
        }

        TemporaryDirectory directory;
        ASSERT_FALSE(directory.path().empty());
        const auto log = directory.path() / "conflicting-selectors.log";
        const std::string command = smallRawCommand(directory.path(), "write") +
            " --plugin-param " + selectors[0] + " true --plugin-param " + selectors[1] + " true";

        EXPECT_NE(runCommand(command, log), 0);
        EXPECT_EQ(regularFileCount(directory.path()), 1U);
        EXPECT_NE(readFile(log).find("mutually exclusive"), std::string::npos);
    }

    TEST(PosixIntegrationTest, FailuresRespectOwnershipAndLeaveNoBenchmarkFiles) {
        TemporaryDirectory invalid_directory;
        const auto invalid_log = invalid_directory.path() / "invalid.log";
        EXPECT_NE(
            runCommand(smallRawCommand(invalid_directory.path(), "write") + " --gds-batch-limit 4",
                       invalid_log),
            0);
        EXPECT_EQ(regularFileCount(invalid_directory.path()), 1U);

        TemporaryDirectory plugin_directory;
        const auto plugin_log = plugin_directory.path() / "plugin.log";
        EXPECT_NE(runCommand(smallRawCommand(plugin_directory.path(), "write") +
                                 " --plugin-param ios_pool_size not-a-number",
                             plugin_log),
                  0);
        EXPECT_EQ(regularFileCount(plugin_directory.path()), 1U);
        const auto plugin_contents = readFile(plugin_log);
        EXPECT_NE(plugin_contents.find("ios_pool_size: not-a-number"), std::string::npos);
        EXPECT_EQ(plugin_contents.find("invalid value for --ios_pool_size"), std::string::npos);

        TemporaryDirectory failure_directory;
        const auto failure_log = failure_directory.path() / "failure.log";
        const auto missing_file = failure_directory.path() / "missing" / "file";
        const std::string command = "raw posix --filenames " + shellQuote(missing_file.string()) +
            " --total-buffer-size 64KB --start-block-size 4KB --max-block-size 4KB "
            "--iterations 16 --warmup-iterations 0";
        EXPECT_NE(runCommand(command, failure_log), 0);
        EXPECT_FALSE(std::filesystem::exists(missing_file));
        EXPECT_EQ(regularFileCount(failure_directory.path()), 1U);
    }

    TEST(PosixIntegrationTest, ResultsDirGetsOneJsonLineForEachRow) {
        TemporaryDirectory directory;
        ASSERT_FALSE(directory.path().empty());
        const auto results = directory.path() / "results";
        ASSERT_TRUE(std::filesystem::create_directory(results));
        const auto log = directory.path() / "results.log";
        ASSERT_EQ(runCommand(smallLegacyCommand(directory.path()) +
                                 " --batch_repeat=2 --results_dir=" + shellQuote(results.string()),
                             log),
                  0)
            << readFile(log);
        EXPECT_EQ(regularFileCount(results), 1U);

        const auto contents = readFile(results / "stats-0.jsonl");
        EXPECT_EQ(std::count(contents.begin(), contents.end(), '\n'), 2) << contents;
        EXPECT_NE(contents.find(R"({"block_size_bytes":4096,"batch_size":1,"repeat":0,)"),
                  std::string::npos)
            << contents;
        EXPECT_NE(contents.find(R"({"block_size_bytes":4096,"batch_size":1,"repeat":1,)"),
                  std::string::npos)
            << contents;
        EXPECT_NE(readFile(log).find("Block Size (B)"), std::string::npos);
    }

    TEST(PosixIntegrationTest, ResultsDirThatCannotBeOpenedFailsBeforeTheTransfer) {
        TemporaryDirectory directory;
        ASSERT_FALSE(directory.path().empty());
        const auto log = directory.path() / "missing-results.log";
        const auto missing = directory.path() / "missing";
        EXPECT_NE(runCommand(smallLegacyCommand(directory.path()) +
                                 " --results_dir=" + shellQuote(missing.string()),
                             log),
                  0);
        EXPECT_EQ(regularFileCount(directory.path()), 1U); // log only
        EXPECT_NE(readFile(log).find("Failed to open the result file"), std::string::npos);
    }

} // namespace
} // namespace nixlbench
