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

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "common.h"
#include "common/backend.h"
#include "common/configuration.h"
#include "common/scoped_fd.h"
#include "file/file_path_mode.h"
#include "file/file_utils.h"
#include "nixl_descriptors.h"
#include "serdes/serdes.h"

namespace nixl::config::internal {

void
refreshConfigFileForUnitTest();

} // namespace nixl::config::internal

namespace gtest {
namespace cpu_suite {

    namespace {

        class tempDir {
        public:
            explicit tempDir(const std::string &prefix) {
                std::string tmpl =
                    (std::filesystem::temp_directory_path() / (prefix + "_XXXXXX")).string();
                std::vector<char> buf(tmpl.begin(), tmpl.end());
                buf.push_back('\0');
                char *created = ::mkdtemp(buf.data());
                if (created == nullptr) {
                    throw std::system_error(
                        errno, std::generic_category(), "mkdtemp failed for " + tmpl);
                }
                path_ = created;
            }

            ~tempDir() {
                if (!path_.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(path_, ec);
                }
            }

            tempDir(const tempDir &) = delete;
            tempDir &
            operator=(const tempDir &) = delete;

            [[nodiscard]] const std::filesystem::path &
            path() const noexcept {
                return path_;
            }

            [[nodiscard]] std::filesystem::path
            writeFile(const std::string &rel_name, std::string_view content) const {
                const std::filesystem::path file_path = path_ / rel_name;
                std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
                if (!ofs) {
                    throw std::runtime_error("Failed to create temp file: " + file_path.string());
                }
                ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
                if (!ofs) {
                    throw std::runtime_error("Failed to write temp file: " + file_path.string());
                }
                return file_path;
            }

        private:
            std::filesystem::path path_;
        };

        [[nodiscard]] bool
        isFdOpen(int fd) noexcept {
            errno = 0;
            return ::fcntl(fd, F_GETFD) != -1;
        }

        // Restores the global TOML config cache after ScopedEnv restores NIXL_CONFIG_FILE.
        // Declare before ScopedEnv so ScopedEnv destroys first.
        class configRefreshGuard {
        public:
            configRefreshGuard() = default;

            ~configRefreshGuard() {
                try {
                    nixl::config::internal::refreshConfigFileForUnitTest();
                }
                catch (...) {
                }
            }

            configRefreshGuard(const configRefreshGuard &) = delete;
            configRefreshGuard &
            operator=(const configRefreshGuard &) = delete;
        };

        [[nodiscard]] std::string
        makeSerDesField(std::string_view tag, size_t declared_len, std::string_view payload) {
            std::string wire = "nixlSerDes|";
            wire.append(tag);
            wire.append(reinterpret_cast<const char *>(&declared_len), sizeof(declared_len));
            wire.append(payload);
            wire.push_back('|');
            return wire;
        }

        struct sampleRecord {
            uint64_t id;
            int32_t delta;
            uint16_t flags;
            uint8_t pad[2];

            bool
            operator==(const sampleRecord &other) const noexcept {
                return id == other.id && delta == other.delta && flags == other.flags &&
                    pad[0] == other.pad[0] && pad[1] == other.pad[1];
            }
        };

    } // namespace

    // =========================================================================
    // 1. file_utils: parsePathMeta, FileFd, PathModeDevIdRegistry, queryFileInfo, scopedFd
    // =========================================================================

    TEST(fileUtilsCpuTest, ParsePathMetaValidModesFlagsAndSpecialPaths) {
        {
            const auto spec = nixl::parsePathMeta("ro:/var/cache/chunk.bin");
            ASSERT_TRUE(spec.has_value());
            EXPECT_EQ(spec->path, "/var/cache/chunk.bin");
            EXPECT_EQ(spec->flags, O_RDONLY);
            EXPECT_EQ(spec->mode, mode_t{0});
        }
        {
            const auto spec = nixl::parsePathMeta("rw:/var/cache/chunk.bin");
            ASSERT_TRUE(spec.has_value());
            EXPECT_EQ(spec->path, "/var/cache/chunk.bin");
            EXPECT_EQ(spec->flags, O_RDWR);
            EXPECT_EQ(spec->mode, mode_t{0});
        }
        {
            const auto spec = nixl::parsePathMeta("rw,direct,sync,noatime,create:/tmp/all.dat");
            ASSERT_TRUE(spec.has_value());
            EXPECT_EQ(spec->path, "/tmp/all.dat");
            EXPECT_EQ(spec->flags, O_RDWR | O_DIRECT | O_SYNC | O_NOATIME | O_CREAT);
            EXPECT_EQ(spec->mode, mode_t{0644});
        }
        {
            // Colons and spaces inside the path must be preserved after the first colon.
            const auto spec = nixl::parsePathMeta("ro,sync:/tmp/a:b:c/file with spaces.bin");
            ASSERT_TRUE(spec.has_value());
            EXPECT_EQ(spec->path, "/tmp/a:b:c/file with spaces.bin");
            EXPECT_EQ(spec->flags, O_RDONLY | O_SYNC);
            EXPECT_EQ(spec->mode, mode_t{0});
        }
        {
            // Duplicate flags and relative paths are accepted.
            const auto spec = nixl::parsePathMeta("ro,create,sync,sync:relative/sub:file.bin");
            ASSERT_TRUE(spec.has_value());
            EXPECT_EQ(spec->path, "relative/sub:file.bin");
            EXPECT_EQ(spec->flags, O_RDONLY | O_CREAT | O_SYNC);
            EXPECT_EQ(spec->mode, mode_t{0644});
        }
    }

    TEST(fileUtilsCpuTest, ParsePathMetaRejectsInvalidAndNonPathModeStrings) {
        const std::vector<std::string> invalid_inputs = {
            "",
            "/tmp/plain/path/without/colon",
            "ro",
            "rw",
            "ro:",
            "rw:",
            "rw,create:",
            ":/tmp/missing_access",
            "wo:/tmp/bad_access",
            "r:/tmp/bad_access",
            "RO:/tmp/uppercase_access",
            "RW:/tmp/uppercase_access",
            " ro:/tmp/leading_space",
            "ro :/tmp/trailing_space",
            "ro,:/tmp/empty_flag",
            "rw,,sync:/tmp/double_comma",
            "rw,sync,:/tmp/trailing_comma",
            "ro,unknown:/tmp/unknown_flag",
            "rw,DIRECT:/tmp/uppercase_flag",
            "rw, direct:/tmp/spaced_flag",
            "rw,create,invalid:/tmp/mixed_bad_flag",
        };

        for (const auto &input : invalid_inputs) {
            EXPECT_FALSE(nixl::parsePathMeta(input).has_value()) << "input=\"" << input << "\"";
        }
    }

    TEST(fileUtilsCpuTest, FileFdOwnershipFallbackCreateMoveAndErrorHandling) {
        tempDir dir("nixl_file_fd");
        const auto existing_path = dir.writeFile("existing.bin", "hello-nixl");

        // Default constructed FileFd holds -1 and empty path.
        {
            nixl::FileFd empty;
            EXPECT_EQ(empty.fd(), -1);
            EXPECT_TRUE(empty.path().empty());
        }

        // Fallback fd-mode borrows caller fd without closing it on destruction.
        {
            const int raw_fd = ::open(existing_path.c_str(), O_RDONLY);
            ASSERT_GE(raw_fd, 0);
            nixl::scopedFd cleanup(raw_fd);
            {
                nixl::FileFd borrowed(raw_fd, existing_path.string());
                EXPECT_EQ(borrowed.fd(), raw_fd);
                EXPECT_TRUE(borrowed.path().empty());

                nixl::FileFd moved(std::move(borrowed));
                EXPECT_EQ(borrowed.fd(), -1);
                EXPECT_EQ(moved.fd(), raw_fd);
            }
            EXPECT_TRUE(isFdOpen(raw_fd));
        }

        // Path-mode opens and owns the descriptor, closing it on destruction.
        int closed_fd = -1;
        {
            nixl::FileFd owned(999, "ro:" + existing_path.string());
            ASSERT_GE(owned.fd(), 0);
            EXPECT_NE(owned.fd(), 999);
            EXPECT_EQ(owned.path(), existing_path.string());
            closed_fd = owned.fd();
            EXPECT_TRUE(isFdOpen(closed_fd));

            std::array<char, 10> buf{};
            ASSERT_EQ(::read(owned.fd(), buf.data(), buf.size()), 10);
            EXPECT_EQ(std::string(buf.data(), buf.size()), "hello-nixl");
        }
        EXPECT_FALSE(isFdOpen(closed_fd));

        // Path-mode with create flag creates a new file on disk.
        const auto created_path = dir.path() / "created.bin";
        ASSERT_FALSE(std::filesystem::exists(created_path));
        int created_fd = -1;
        {
            nixl::FileFd created(-1, "rw,create:" + created_path.string());
            ASSERT_GE(created.fd(), 0);
            created_fd = created.fd();
            EXPECT_EQ(created.path(), created_path.string());
            const char msg[] = "abc";
            ASSERT_EQ(::write(created.fd(), msg, 3), 3);
        }
        EXPECT_FALSE(isFdOpen(created_fd));
        EXPECT_TRUE(std::filesystem::exists(created_path));
        EXPECT_EQ(std::filesystem::file_size(created_path), 3u);

        // Move assignment closes previously owned fd and self-move keeps fd alive.
        {
            nixl::FileFd first(-1, "ro:" + existing_path.string());
            nixl::FileFd second(-1, "ro:" + created_path.string());
            const int first_fd = first.fd();
            const int second_fd = second.fd();
            ASSERT_GE(first_fd, 0);
            ASSERT_GE(second_fd, 0);

            first = std::move(second);
            EXPECT_FALSE(isFdOpen(first_fd));
            EXPECT_EQ(first.fd(), second_fd);
            EXPECT_EQ(first.path(), created_path.string());
            EXPECT_EQ(second.fd(), -1);
            EXPECT_TRUE(isFdOpen(second_fd));

            // Self move-assignment must not close the held descriptor.
            nixl::FileFd &self_ref = first;
            first = std::move(self_ref);
            EXPECT_EQ(first.fd(), second_fd);
            EXPECT_TRUE(isFdOpen(second_fd));
        }

        // Opening a nonexistent file without create throws std::system_error with ENOENT.
        const auto missing_path = dir.path() / "does_not_exist.bin";
        try {
            nixl::FileFd missing(-1, "ro:" + missing_path.string());
            FAIL() << "Expected std::system_error for missing path-mode file";
        }
        catch (const std::system_error &err) {
            EXPECT_EQ(err.code().value(), ENOENT);
        }

        // nixlFilePathMD bundles FileFd + devId as private backend metadata.
        {
            nixlFilePathMD default_md;
            EXPECT_EQ(default_md.devId, 0u);
            EXPECT_EQ(default_md.file_fd.fd(), -1);

            nixlFilePathMD path_md(42, "ro:" + existing_path.string());
            EXPECT_EQ(path_md.devId, 42u);
            EXPECT_GE(path_md.file_fd.fd(), 0);
            EXPECT_EQ(path_md.file_fd.path(), existing_path.string());
        }
    }

    TEST(fileUtilsCpuTest, PathModeDevIdRegistryReservationsCommitMoveAndRelease) {
        nixl::PathModeDevIdRegistry reg;

        // Non-path-mode registrations are untracked and never conflict.
        {
            auto fd_res1 = reg.reserve(10, "");
            auto fd_res2 = reg.reserve(10, "/tmp/plain_path");
            EXPECT_TRUE(fd_res1.ok());
            EXPECT_TRUE(fd_res2.ok());
        }

        // Uncommitted path-mode reservation blocks duplicate devId and auto-releases on exit.
        {
            auto held = reg.reserve(10, "ro:/tmp/file_a");
            ASSERT_TRUE(held.ok());

            auto dup = reg.reserve(10, "rw:/tmp/file_b");
            EXPECT_FALSE(dup.ok());

            // Different devId succeeds independently.
            auto other = reg.reserve(11, "ro:/tmp/file_b");
            EXPECT_TRUE(other.ok());

            // Moving transfers hold responsibility to the destination.
            auto moved = std::move(held);
            EXPECT_TRUE(moved.ok());
            auto still_dup = reg.reserve(10, "ro:/tmp/file_c");
            EXPECT_FALSE(still_dup.ok());
        }

        // After scope exit, devId 10 is free again; commit() keeps it reserved past scope exit.
        {
            auto committed = reg.reserve(10, "rw:/tmp/file_a");
            ASSERT_TRUE(committed.ok());
            committed.commit();
        }
        EXPECT_FALSE(reg.reserve(10, "ro:/tmp/file_d").ok());

        // Explicit release frees committed devId; releasing an absent devId is a safe no-op.
        reg.release(10);
        reg.release(999);
        EXPECT_TRUE(reg.reserve(10, "ro:/tmp/file_d").ok());
    }

    TEST(fileUtilsCpuTest, QueryFileInfoRegularEmptyDirSymlinkAndInvalidInputs) {
        tempDir dir("nixl_query_info");
        const auto regular_path = dir.writeFile("data.bin", "0123456789abcdef");
        const auto empty_path = dir.writeFile("empty.bin", "");
        const auto sub_dir = dir.path() / "subdir";
        ASSERT_TRUE(std::filesystem::create_directory(sub_dir));

        const auto valid_symlink = dir.path() / "link_to_data.bin";
        std::filesystem::create_symlink(regular_path, valid_symlink);

        const auto broken_symlink = dir.path() / "broken_link.bin";
        std::filesystem::create_symlink(dir.path() / "nonexistent_target.bin", broken_symlink);

        const auto missing_path = dir.path() / "missing.bin";

        // Regular file matches stat size, mode, and mtime.
        struct ::stat st {};

        ASSERT_EQ(::stat(regular_path.c_str(), &st), 0);
        const auto reg_resp = nixl::queryFileInfo(regular_path.string());
        ASSERT_TRUE(reg_resp.has_value());
        EXPECT_EQ(reg_resp->at("size"), "16");
        EXPECT_EQ(reg_resp->at("mode"), std::to_string(st.st_mode));
        EXPECT_EQ(reg_resp->at("mtime"), std::to_string(st.st_mtime));
        EXPECT_TRUE(S_ISREG(std::stoul(reg_resp->at("mode"))));

        // Empty regular file reports size 0.
        const auto empty_resp = nixl::queryFileInfo(empty_path.string());
        ASSERT_TRUE(empty_resp.has_value());
        EXPECT_EQ(empty_resp->at("size"), "0");

        // Directory is stat-able and reports S_ISDIR mode.
        const auto dir_resp = nixl::queryFileInfo(sub_dir.string());
        ASSERT_TRUE(dir_resp.has_value());
        EXPECT_TRUE(S_ISDIR(std::stoul(dir_resp->at("mode"))));

        // Symlink to regular file follows target.
        const auto sym_resp = nixl::queryFileInfo(valid_symlink.string());
        ASSERT_TRUE(sym_resp.has_value());
        EXPECT_EQ(sym_resp->at("size"), "16");

        // Invalid / inaccessible paths return std::nullopt.
        EXPECT_FALSE(nixl::queryFileInfo("").has_value());
        EXPECT_FALSE(nixl::queryFileInfo(missing_path.string()).has_value());
        EXPECT_FALSE(nixl::queryFileInfo(broken_symlink.string()).has_value());
        EXPECT_FALSE(nixl::queryFileInfo(regular_path.string() + "/child").has_value());

        // queryFileInfoFromDescList handles empty and mixed descriptor lists in order.
        const nixl_reg_dlist_t empty_list(FILE_SEG);
        EXPECT_TRUE(nixl::queryFileInfoFromDescList(empty_list).empty());

        nixl_reg_dlist_t mixed(FILE_SEG);
        mixed.addDesc(nixlBlobDesc(0, 0, 0, regular_path.string()));
        mixed.addDesc(nixlBlobDesc(0, 0, 1, missing_path.string()));
        mixed.addDesc(nixlBlobDesc(0, 0, 2, sub_dir.string()));
        mixed.addDesc(nixlBlobDesc(0, 0, 3, broken_symlink.string()));
        mixed.addDesc(nixlBlobDesc(0, 0, 4, ""));
        mixed.addDesc(nixlBlobDesc(0, 0, 5, valid_symlink.string()));

        const auto results = nixl::queryFileInfoFromDescList(mixed);
        ASSERT_EQ(results.size(), 6u);
        ASSERT_TRUE(results[0].has_value());
        EXPECT_EQ(results[0]->at("size"), "16");
        EXPECT_FALSE(results[1].has_value());
        ASSERT_TRUE(results[2].has_value());
        EXPECT_TRUE(S_ISDIR(std::stoul(results[2]->at("mode"))));
        EXPECT_FALSE(results[3].has_value());
        EXPECT_FALSE(results[4].has_value());
        ASSERT_TRUE(results[5].has_value());
        EXPECT_EQ(results[5]->at("size"), "16");
    }

    TEST(fileUtilsCpuTest, ScopedFdLifecycleMoveResetAndExceptionSafety) {
        // Default and negative descriptors are invalid and safe to reset/destroy.
        {
            nixl::scopedFd empty;
            EXPECT_FALSE(empty.valid());
            EXPECT_EQ(empty.get(), -1);
            empty.reset();
            EXPECT_FALSE(empty.valid());

            nixl::scopedFd neg(-42);
            EXPECT_FALSE(neg.valid());
            EXPECT_EQ(neg.get(), -42);
        }

        // Valid descriptors close on reset() and destruction; moves transfer ownership cleanly.
        int fds[2] = {-1, -1};
        ASSERT_EQ(::pipe(fds), 0);
        const int read_fd = fds[0];
        const int write_fd = fds[1];

        {
            nixl::scopedFd r(read_fd);
            nixl::scopedFd w(write_fd);
            EXPECT_TRUE(r.valid());
            EXPECT_EQ(r.get(), read_fd);
            EXPECT_TRUE(isFdOpen(read_fd));
            EXPECT_TRUE(isFdOpen(write_fd));

            // Move construction invalidates source without closing fd.
            nixl::scopedFd r2(std::move(r));
            EXPECT_FALSE(r.valid());
            EXPECT_EQ(r.get(), -1);
            EXPECT_TRUE(r2.valid());
            EXPECT_EQ(r2.get(), read_fd);
            EXPECT_TRUE(isFdOpen(read_fd));

            // Move assignment closes previous target fd and takes source fd.
            r2 = std::move(w);
            EXPECT_FALSE(isFdOpen(read_fd));
            EXPECT_EQ(errno, EBADF);
            EXPECT_FALSE(w.valid());
            EXPECT_EQ(r2.get(), write_fd);
            EXPECT_TRUE(isFdOpen(write_fd));

            // Self-move assignment leaves the descriptor open.
            nixl::scopedFd &self_ref = r2;
            r2 = std::move(self_ref);
            EXPECT_TRUE(r2.valid());
            EXPECT_EQ(r2.get(), write_fd);
            EXPECT_TRUE(isFdOpen(write_fd));

            r2.reset();
            EXPECT_FALSE(r2.valid());
            EXPECT_EQ(r2.get(), -1);
            EXPECT_FALSE(isFdOpen(write_fd));
            // Idempotent second reset.
            r2.reset();
        }

        // Exception safety: member scopedFd closes when enclosing constructor throws.
        int unwind_fds[2] = {-1, -1};
        ASSERT_EQ(::pipe(unwind_fds), 0);
        nixl::scopedFd other_end(unwind_fds[1]);

        struct throwingHolder {
            explicit throwingHolder(int fd) : owned(fd) {
                throw std::runtime_error("ctor failure");
            }

            nixl::scopedFd owned;
        };

        EXPECT_THROW((void)throwingHolder(unwind_fds[0]), std::runtime_error);
        EXPECT_FALSE(isFdOpen(unwind_fds[0]));
        EXPECT_EQ(errno, EBADF);
    }

    // =========================================================================
    // 2. nixlSerDes: round-trips, binary NULs, malformed/truncated/corrupt inputs
    // =========================================================================

    TEST(serDesCpuTest, RoundTripsStringsScalarsStructsAndBinaryBuffers) {
        const std::string binary_str("\x00hello\x00|world|\xff\x00", 16);
        const std::array<uint8_t, 8> raw_bytes = {0x00, 0x7c, 0x00, 0xaa, 0x55, 0x00, 0xff, 0x01};
        const int64_t neg_scalar = -987654321012345LL;
        const double fp_scalar = 3.141592653589793;
        const sampleRecord rec{0x0123456789abcdefULL, -42, 0xbeef, {0x00, 0x7c}};

        nixlSerDes writer;
        ASSERT_EQ(writer.addStr("bin", binary_str), NIXL_SUCCESS);
        ASSERT_EQ(writer.addBuf("raw", raw_bytes.data(), static_cast<ssize_t>(raw_bytes.size())),
                  NIXL_SUCCESS);
        ASSERT_EQ(writer.addBuf("i64", &neg_scalar, sizeof(neg_scalar)), NIXL_SUCCESS);
        ASSERT_EQ(writer.addBuf("dbl", &fp_scalar, sizeof(fp_scalar)), NIXL_SUCCESS);
        ASSERT_EQ(writer.addBuf("rec", &rec, sizeof(rec)), NIXL_SUCCESS);
        ASSERT_EQ(writer.addStr("msg", ""), NIXL_SUCCESS);
        ASSERT_EQ(writer.addBuf("zero", nullptr, 0), NIXL_SUCCESS);

        const std::string exported = writer.exportStr();
        const std::string moved = std::move(writer).exportMoveStr();
        EXPECT_EQ(moved, exported);

        nixlSerDes reader;
        ASSERT_EQ(reader.importStr(moved), NIXL_SUCCESS);

        EXPECT_EQ(reader.peekBufLen("bin"), binary_str.size());
        EXPECT_EQ(reader.getStr("bin"), binary_str);

        ASSERT_EQ(reader.getBufLen("raw"), static_cast<ssize_t>(raw_bytes.size()));
        std::array<uint8_t, 8> raw_out{};
        ASSERT_EQ(reader.getBuf("raw", raw_out.data(), static_cast<ssize_t>(raw_out.size())),
                  NIXL_SUCCESS);
        EXPECT_EQ(raw_out, raw_bytes);

        int64_t neg_out = 0;
        ASSERT_EQ(reader.getBuf("i64", &neg_out, sizeof(neg_out)), NIXL_SUCCESS);
        EXPECT_EQ(neg_out, neg_scalar);

        double fp_out = 0.0;
        ASSERT_EQ(reader.getBuf("dbl", &fp_out, sizeof(fp_out)), NIXL_SUCCESS);
        EXPECT_DOUBLE_EQ(fp_out, fp_scalar);

        sampleRecord rec_out{};
        ASSERT_EQ(reader.getBuf("rec", &rec_out, sizeof(rec_out)), NIXL_SUCCESS);
        EXPECT_EQ(rec_out, rec);

        EXPECT_EQ(reader.peekBufLen("msg"), 0u);
        EXPECT_EQ(reader.getStr("msg"), "");

        EXPECT_EQ(reader.getBufLen("zero"), 0);
        EXPECT_EQ(reader.getBuf("zero", nullptr, 0), NIXL_SUCCESS);

        // Past end of stream: all reads fail cleanly.
        EXPECT_FALSE(reader.peekBufLen("extra").has_value());
        EXPECT_EQ(reader.getBufLen("extra"), -1);
        EXPECT_TRUE(reader.getStr("extra").empty());
        uint32_t unused = 0xdeadbeefU;
        EXPECT_EQ(reader.getBuf("extra", &unused, sizeof(unused)), NIXL_ERR_MISMATCH);
        EXPECT_EQ(unused, 0xdeadbeefU);
    }

    TEST(serDesCpuTest, BytesStringHelpersPreserveEmbeddedNuls) {
        const std::array<uint8_t, 6> src = {0x00, 0x01, 0x00, 0x7f, 0x80, 0xff};
        const std::string encoded =
            nixlSerDes::_bytesToString(src.data(), static_cast<ssize_t>(src.size()));
        ASSERT_EQ(encoded.size(), src.size());

        std::array<uint8_t, 6> dst{};
        nixlSerDes::_stringToBytes(dst.data(), encoded, static_cast<ssize_t>(dst.size()));
        EXPECT_EQ(dst, src);

        EXPECT_TRUE(nixlSerDes::_bytesToString(src.data(), 0).empty());
    }

    TEST(serDesCpuTest, ImportStrRejectsMalformedHeadersAndPreservesState) {
        nixlSerDes writer;
        ASSERT_EQ(writer.addStr("k", "val"), NIXL_SUCCESS);

        nixlSerDes reader;
        ASSERT_EQ(reader.importStr(writer.exportStr()), NIXL_SUCCESS);

        const std::vector<std::string> bad_headers = {
            "",
            "nixlSerDes",
            "nixlSerDes:",
            "nixlSerDe|",
            "NIXLSERDES|",
            "short",
            std::string("nixlSerDes\0", 11),
        };
        for (const auto &bad : bad_headers) {
            EXPECT_EQ(reader.importStr(bad), NIXL_ERR_MISMATCH);
        }

        // Failed importStr calls must not corrupt previously imported stream state.
        EXPECT_EQ(reader.getStr("k"), "val");

        // Importing an empty valid stream resets cursor to end of header.
        ASSERT_EQ(reader.importStr("nixlSerDes|"), NIXL_SUCCESS);
        EXPECT_FALSE(reader.peekBufLen("k").has_value());
        EXPECT_EQ(reader.getBufLen("k"), -1);
        EXPECT_TRUE(reader.getStr("k").empty());

        // Re-importing a fresh payload works cleanly on the same reader instance.
        ASSERT_EQ(reader.importStr(writer.exportStr()), NIXL_SUCCESS);
        EXPECT_EQ(reader.getStr("k"), "val");
    }

    TEST(serDesCpuTest, MalformedLengthsWrongTagsOutOfBoundsAndTruncationLeaveCursorIntact) {
        // Wrong tag and oversized tag do not advance cursor or modify output buffer.
        {
            nixlSerDes reader;
            ASSERT_EQ(reader.importStr(makeSerDesField("tagA", 4, "1234")), NIXL_SUCCESS);
            std::array<char, 4> sentinel = {'x', 'y', 'z', 'w'};
            EXPECT_EQ(reader.getBuf("tagB", sentinel.data(), 4), NIXL_ERR_MISMATCH);
            EXPECT_EQ(sentinel, (std::array<char, 4>{'x', 'y', 'z', 'w'}));
            EXPECT_EQ(reader.getBuf("very_long_nonmatching_tag", sentinel.data(), 4),
                      NIXL_ERR_MISMATCH);
            EXPECT_TRUE(reader.getStr("tagB").empty());
            EXPECT_EQ(reader.getStr("tagA"), "1234");
        }

        // Corrupted length prefixes (exceeding remaining bytes, SIZE_MAX, SSIZE_MAX+1).
        for (const size_t bad_len : {size_t{5},
                                     size_t{1024},
                                     static_cast<size_t>(std::numeric_limits<ssize_t>::max()),
                                     static_cast<size_t>(std::numeric_limits<ssize_t>::max()) + 1,
                                     std::numeric_limits<size_t>::max()}) {
            nixlSerDes reader;
            ASSERT_EQ(reader.importStr(makeSerDesField("f", bad_len, "abcd")), NIXL_SUCCESS);
            EXPECT_FALSE(reader.peekBufLen("f").has_value());
            EXPECT_EQ(reader.getBufLen("f"), -1);
            EXPECT_TRUE(reader.getStr("f").empty());
            std::array<char, 4> out{'a', 'b', 'c', 'd'};
            EXPECT_EQ(reader.getBuf("f", out.data(), 4), NIXL_ERR_MISMATCH);
            EXPECT_EQ(out, (std::array<char, 4>{'a', 'b', 'c', 'd'}));
        }

        // Out-of-bounds requested lengths (negative, too small, too large).
        for (const ssize_t req_len : {ssize_t{-1}, ssize_t{0}, ssize_t{3}, ssize_t{5}}) {
            nixlSerDes reader;
            ASSERT_EQ(reader.importStr(makeSerDesField("f", 4, "abcd")), NIXL_SUCCESS);
            std::array<char, 5> out{'!', '!', '!', '!', '!'};
            EXPECT_EQ(reader.getBuf("f", out.data(), req_len), NIXL_ERR_MISMATCH);
            EXPECT_EQ(out, (std::array<char, 5>{'!', '!', '!', '!', '!'}));
            EXPECT_EQ(reader.getStr("f"), "abcd");
        }

        // Every truncation point inside the second field fails safely after reading first field.
        nixlSerDes writer;
        ASSERT_EQ(writer.addStr("first", "ok"), NIXL_SUCCESS);
        const size_t after_first = writer.exportStr().size();
        ASSERT_EQ(writer.addStr("second", "payload"), NIXL_SUCCESS);
        const std::string full = writer.exportStr();

        for (size_t cut = after_first; cut < full.size(); ++cut) {
            nixlSerDes reader;
            ASSERT_EQ(reader.importStr(full.substr(0, cut)), NIXL_SUCCESS);
            EXPECT_EQ(reader.getStr("first"), "ok");
            EXPECT_FALSE(reader.peekBufLen("second").has_value()) << "cut=" << cut;
            EXPECT_EQ(reader.getBufLen("second"), -1) << "cut=" << cut;
            EXPECT_TRUE(reader.getStr("second").empty()) << "cut=" << cut;
        }

        // Corrupted trailing separator rejects field cleanly.
        std::string bad_sep = full;
        bad_sep.back() = ';';
        nixlSerDes reader;
        ASSERT_EQ(reader.importStr(bad_sep), NIXL_SUCCESS);
        EXPECT_EQ(reader.getStr("first"), "ok");
        EXPECT_FALSE(reader.peekBufLen("second").has_value());
        EXPECT_EQ(reader.getBufLen("second"), -1);
    }

    // =========================================================================
    // 3. nixl::config: env-var boolean, integer, whitespace, and TOML edge cases
    // =========================================================================

    TEST(configCpuTest, EnvBooleanAllTokensCaseInsensitivityAndInvalidStrings) {
        const std::string key = "NIXL_CPU_SUITE_BOOL_KEY";
        ScopedEnv env;
        env.unsetVar(key);

        // Unset key returns defaults / nullopt / NOT_FOUND.
        EXPECT_FALSE(nixl::config::checkExistence(key));
        EXPECT_FALSE(nixl::config::getValueOptional<bool>(key).has_value());
        EXPECT_TRUE(nixl::config::getValueDefaulted<bool>(key, true));
        EXPECT_FALSE(nixl::config::getValueDefaulted<bool>(key, false));
        bool out = true;
        EXPECT_EQ(nixl::config::getValueWithStatus(out, key), NIXL_ERR_NOT_FOUND);
        EXPECT_TRUE(out);

        // All documented positive tokens (case-insensitive).
        for (const char *token : {"1",
                                  "true",
                                  "TRUE",
                                  "TrUe",
                                  "yes",
                                  "YES",
                                  "y",
                                  "Y",
                                  "on",
                                  "ON",
                                  "enable",
                                  "EnAbLe"}) {
            env.addVar(key, token);
            EXPECT_TRUE(nixl::config::checkExistence(key));
            EXPECT_EQ(nixl::config::getValueOptional<bool>(key), true) << "token=" << token;
            EXPECT_TRUE(nixl::config::getValueDefaulted<bool>(key, false)) << "token=" << token;
            bool val = false;
            EXPECT_EQ(nixl::config::getValueWithStatus(val, key), NIXL_SUCCESS)
                << "token=" << token;
            EXPECT_TRUE(val) << "token=" << token;
            env.popVar();
        }

        // All documented negative tokens (case-insensitive).
        for (const char *token : {"0",
                                  "false",
                                  "FALSE",
                                  "FaLsE",
                                  "no",
                                  "NO",
                                  "n",
                                  "N",
                                  "off",
                                  "OFF",
                                  "disable",
                                  "DiSaBlE"}) {
            env.addVar(key, token);
            EXPECT_EQ(nixl::config::getValueOptional<bool>(key), false) << "token=" << token;
            EXPECT_FALSE(nixl::config::getValueDefaulted<bool>(key, true)) << "token=" << token;
            bool val = true;
            EXPECT_EQ(nixl::config::getValueWithStatus(val, key), NIXL_SUCCESS)
                << "token=" << token;
            EXPECT_FALSE(val) << "token=" << token;
            env.popVar();
        }

        // Invalid strings and leading/trailing whitespace are rejected without mutating out.
        for (const char *bad : {"",
                                " ",
                                " true",
                                "true ",
                                "\t1",
                                "0\n",
                                "2",
                                "-1",
                                "t",
                                "f",
                                "enabled",
                                "disabled",
                                "maybe"}) {
            env.addVar(key, bad);
            bool val = true;
            EXPECT_EQ(nixl::config::getValueWithStatus(val, key), NIXL_ERR_MISMATCH)
                << "bad=\"" << bad << "\"";
            EXPECT_TRUE(val);
            EXPECT_THROW((void)nixl::config::getValueOptional<bool>(key), std::runtime_error)
                << "bad=\"" << bad << "\"";
            EXPECT_THROW((void)nixl::config::getValueDefaulted<bool>(key, false),
                         std::runtime_error)
                << "bad=\"" << bad << "\"";
            env.popVar();
        }
    }

    TEST(configCpuTest, EnvIntegerOverflowUnderflowWhitespaceDurationAndNonEmptyString) {
        const std::string key = "NIXL_CPU_SUITE_INT_KEY";
        ScopedEnv env;
        env.unsetVar(key);

        // Signed 8-bit boundaries and overflow/underflow/whitespace/non-numeric.
        env.addVar(key, "-128");
        int8_t s8 = 0;
        EXPECT_EQ(nixl::config::getValueWithStatus(s8, key), NIXL_SUCCESS);
        EXPECT_EQ(s8, int8_t{-128});
        env.popVar();

        env.addVar(key, "127");
        EXPECT_EQ(nixl::config::getValueOptional<int8_t>(key), int8_t{127});
        env.popVar();

        for (const char *bad :
             {"-129", "128", " 10", "10 ", "\t5", "10\n", "12abc", "1.5", "0x10", "+1", ""}) {
            env.addVar(key, bad);
            int8_t val = 7;
            EXPECT_EQ(nixl::config::getValueWithStatus(val, key), NIXL_ERR_MISMATCH)
                << "bad=\"" << bad << "\"";
            EXPECT_EQ(val, int8_t{7});
            EXPECT_THROW((void)nixl::config::getValueDefaulted<int8_t>(key, 3), std::runtime_error)
                << "bad=\"" << bad << "\"";
            env.popVar();
        }

        // Unsigned 16-bit decimal & hex, plus overflow/underflow/whitespace.
        env.addVar(key, "0xFFFF");
        EXPECT_EQ(nixl::config::getValueDefaulted<uint16_t>(key, 0), uint16_t{65535});
        env.popVar();

        for (const char *bad :
             {"-1", "65536", "0x10000", "0x", " 0x1", "0x1 ", "0x1g", "999999999999999999999"}) {
            env.addVar(key, bad);
            uint16_t val = 9;
            EXPECT_EQ(nixl::config::getValueWithStatus(val, key), NIXL_ERR_MISMATCH)
                << "bad=\"" << bad << "\"";
            EXPECT_EQ(val, uint16_t{9});
            env.popVar();
        }

        // std::chrono::milliseconds conversion from env var.
        env.addVar(key, "250");
        EXPECT_EQ(nixl::config::getValueOptional<std::chrono::milliseconds>(key),
                  std::chrono::milliseconds(250));
        env.popVar();

        env.addVar(key, "-5");
        std::chrono::milliseconds ms(10);
        EXPECT_EQ(nixl::config::getValueWithStatus(ms, key), NIXL_ERR_MISMATCH);
        EXPECT_EQ(ms, std::chrono::milliseconds(10));
        env.popVar();

        // getNonEmptyString rejects missing and empty values, accepts non-empty strings.
        EXPECT_THROW((void)nixl::config::getNonEmptyString(key), std::runtime_error);
        env.addVar(key, "");
        EXPECT_TRUE(nixl::config::checkExistence(key));
        EXPECT_THROW((void)nixl::config::getNonEmptyString(key), std::runtime_error);
        env.popVar();

        env.addVar(key, "hello");
        EXPECT_EQ(nixl::config::getNonEmptyString(key), "hello");
        env.popVar();
    }

    TEST(configCpuTest, TomlParsingTypesErrorsAndEnvOverridePrecedence) {
        tempDir dir("nixl_toml_cfg");
        const auto valid_cfg = dir.writeFile("valid.cfg",
                                             "cpu_suite_flag = true\n"
                                             "cpu_suite_count = 1024\n"
                                             "cpu_suite_big = 300\n"
                                             "cpu_suite_neg = -5\n"
                                             "cpu_suite_path = \"/var/tmp/nixl\"\n"
                                             "cpu_suite_ms_int = 750\n"
                                             "cpu_suite_ms_time = 00:01:02.500\n"
                                             "cpu_suite_str_bool = \"true\"\n"
                                             "cpu_suite_override = \"from_toml\"\n"
                                             "cpu_suite_bad_env = 42\n"
                                             "cpu_suite_primary_toml = 77\n"
                                             "\n"
                                             "[cpu_suite_nested]\n"
                                             "enabled = false\n"
                                             "retries = 3\n");

        const auto malformed_cfg = dir.writeFile("broken.cfg", "broken_array = [1, 2\n");
        const auto missing_cfg = dir.path() / "missing.cfg";

        configRefreshGuard refresh_guard;
        ScopedEnv env;
        env.unsetVar("cpu_suite_flag");
        env.unsetVar("cpu_suite_count");
        env.unsetVar("cpu_suite_big");
        env.unsetVar("cpu_suite_neg");
        env.unsetVar("cpu_suite_path");
        env.unsetVar("cpu_suite_ms_int");
        env.unsetVar("cpu_suite_ms_time");
        env.unsetVar("cpu_suite_str_bool");
        env.unsetVar("cpu_suite_override");
        env.unsetVar("cpu_suite_bad_env");
        env.unsetVar("cpu_suite_primary_toml");
        env.unsetVar("cpu_suite_deprecated_env");
        env.unsetVar("cpu_suite_nested.enabled");
        env.unsetVar("cpu_suite_nested.retries");

        // Valid TOML loads all supported types including nested dotted keys and TOML time values.
        env.addVar("NIXL_CONFIG_FILE", valid_cfg.string());
        ASSERT_NO_THROW(nixl::config::internal::refreshConfigFileForUnitTest());

        EXPECT_TRUE(nixl::config::checkExistence("cpu_suite_flag"));
        EXPECT_EQ(nixl::config::getValueOptional<bool>("cpu_suite_flag"), true);
        EXPECT_EQ(nixl::config::getValueDefaulted<uint32_t>("cpu_suite_count", 0), 1024u);
        EXPECT_EQ(nixl::config::getValue<std::filesystem::path>("cpu_suite_path"),
                  std::filesystem::path("/var/tmp/nixl"));
        EXPECT_EQ(nixl::config::getValue<std::chrono::milliseconds>("cpu_suite_ms_int"),
                  std::chrono::milliseconds(750));
        EXPECT_EQ(nixl::config::getValue<std::chrono::milliseconds>("cpu_suite_ms_time"),
                  std::chrono::milliseconds(62500));
        EXPECT_EQ(nixl::config::getValueOptional<bool>("cpu_suite_nested.enabled"), false);
        EXPECT_EQ(nixl::config::getValueDefaulted<int>("cpu_suite_nested.retries", 0), 3);

        // TOML range and type mismatches return NIXL_ERR_MISMATCH and throw on getValueOptional.
        uint8_t u8 = 11;
        EXPECT_EQ(nixl::config::getValueWithStatus(u8, "cpu_suite_big"), NIXL_ERR_MISMATCH);
        EXPECT_EQ(u8, uint8_t{11});
        EXPECT_EQ(nixl::config::getValueWithStatus(u8, "cpu_suite_neg"), NIXL_ERR_MISMATCH);
        EXPECT_EQ(u8, uint8_t{11});

        bool bool_val = false;
        EXPECT_EQ(nixl::config::getValueWithStatus(bool_val, "cpu_suite_str_bool"),
                  NIXL_ERR_MISMATCH);
        EXPECT_THROW((void)nixl::config::getValueOptional<bool>("cpu_suite_str_bool"),
                     std::runtime_error);
        EXPECT_THROW((void)nixl::config::getValueOptional<std::string>("cpu_suite_flag"),
                     std::runtime_error);

        // Env var overrides TOML value; invalid env var does NOT fall back to TOML value.
        env.addVar("cpu_suite_override", "from_env");
        env.addVar("cpu_suite_bad_env", "not_a_number");
        EXPECT_EQ(nixl::config::getValueDefaulted<std::string>("cpu_suite_override", "fallback"),
                  "from_env");
        int parsed = 99;
        EXPECT_EQ(nixl::config::getValueWithStatus(parsed, "cpu_suite_bad_env"), NIXL_ERR_MISMATCH);
        EXPECT_EQ(parsed, 99);
        EXPECT_THROW((void)nixl::config::getValueDefaulted<int>("cpu_suite_bad_env", 5),
                     std::runtime_error);

        // Primary key in TOML takes precedence over deprecated env var.
        env.addVar("cpu_suite_deprecated_env", "123");
        EXPECT_EQ(nixl::config::getValueDefaulted<int>(
                      "cpu_suite_primary_toml", "cpu_suite_deprecated_env", 0),
                  77);

        // Missing TOML file throws std::runtime_error on load.
        env.addVar("NIXL_CONFIG_FILE", missing_cfg.string());
        EXPECT_THROW(nixl::config::internal::refreshConfigFileForUnitTest(), std::runtime_error);

        // Malformed TOML file throws std::runtime_error on load.
        env.addVar("NIXL_CONFIG_FILE", malformed_cfg.string());
        EXPECT_THROW(nixl::config::internal::refreshConfigFileForUnitTest(), std::runtime_error);
    }

} // namespace cpu_suite
} // namespace gtest
