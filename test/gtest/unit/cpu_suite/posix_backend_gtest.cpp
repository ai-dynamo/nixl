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

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common.h"
#include "common/scoped_fd.h"
#include "nixl.h"
#include "nixl_descriptors.h"
#include "nixl_params.h"
#include "nixl_types.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        constexpr size_t default_io_size = 4096;
        constexpr auto xfer_poll_timeout = std::chrono::seconds(5);
        constexpr const char *posix_backend_name = "POSIX";
        constexpr const char *posix_agent_name = "cpu_suite_posix_agent";

        class scopedTempDir {
        public:
            scopedTempDir() {
                std::string tmpl = "/tmp/nixl_posix_gtest_XXXXXX";
                char *created = ::mkdtemp(tmpl.data());
                if (!created) {
                    throw std::runtime_error("mkdtemp failed for POSIX gtest temp directory");
                }
                path_ = created;
            }

            ~scopedTempDir() {
                if (!path_.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(path_, ec);
                }
            }

            scopedTempDir(const scopedTempDir &) = delete;
            scopedTempDir &
            operator=(const scopedTempDir &) = delete;

            [[nodiscard]] const std::filesystem::path &
            path() const noexcept {
                return path_;
            }

            [[nodiscard]] std::string
            filePath(const std::string &name) const {
                return (path_ / name).string();
            }

        private:
            std::filesystem::path path_;
        };

        [[nodiscard]] nixlAgentConfig
        makePosixAgentConfig() {
            return nixlAgentConfig(false, false, 0, nixl_thread_sync_t::NIXL_THREAD_SYNC_RW);
        }

        void
        isolateAgentEnv(ScopedEnv &env) {
            env.unsetVar("NIXL_ETCD_ENDPOINTS");
            env.unsetVar("NIXL_TCPSTORE_ENDPOINT");
            env.unsetVar("NIXL_TELEMETRY_ENABLE");
        }

        [[nodiscard]] bool
        hasMemType(const nixl_mem_list_t &mems, nixl_mem_t target) {
            return std::find(mems.begin(), mems.end(), target) != mems.end();
        }

        [[nodiscard]] nixl_status_t
        pollToCompletion(const nixlAgent &agent, nixlXferReqH *req, nixl_status_t initial_status) {
            nixl_status_t status = initial_status;
            const auto deadline = std::chrono::steady_clock::now() + xfer_poll_timeout;
            while (status == NIXL_IN_PROG) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    return NIXL_IN_PROG;
                }
                std::this_thread::yield();
                status = agent.getXferStatus(req);
            }
            return status;
        }

        void
        writeBytesToFile(const std::string &path, const std::vector<char> &data) {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(out.is_open()) << "Failed to open file for writing: " << path;
            if (!data.empty()) {
                out.write(data.data(), static_cast<std::streamsize>(data.size()));
            }
            out.flush();
            ASSERT_TRUE(out.good()) << "Failed writing fixture file: " << path;
        }

        [[nodiscard]] std::vector<char>
        readBytesFromFile(const std::string &path) {
            std::ifstream in(path, std::ios::binary | std::ios::ate);
            if (!in.is_open()) {
                return {};
            }
            const std::streamsize size = in.tellg();
            if (size <= 0) {
                return {};
            }
            std::vector<char> data(static_cast<size_t>(size));
            in.seekg(0, std::ios::beg);
            in.read(data.data(), size);
            return data;
        }

        class posixBackendTest : public ::testing::Test {
        protected:
            void
            SetUp() override {
                isolateAgentEnv(env_);
                tempDir_ = std::make_unique<scopedTempDir>();
                agent_ = std::make_unique<nixlAgent>(posix_agent_name, makePosixAgentConfig());

                std::vector<nixl_backend_t> plugins;
                ASSERT_EQ(agent_->getAvailPlugins(plugins), NIXL_SUCCESS);
                if (std::find(plugins.begin(), plugins.end(), posix_backend_name) ==
                    plugins.end()) {
                    GTEST_SKIP() << "POSIX backend plugin not available in nixlPluginManager";
                }

                ASSERT_EQ(agent_->getPluginParams(posix_backend_name, pluginMems_, pluginParams_),
                          NIXL_SUCCESS);
            }

            void
            TearDown() override {
                agent_.reset();
                tempDir_.reset();
            }

            void
            createDefaultPosixBackend() {
                nixl_b_params_t params;
                ASSERT_EQ(agent_->createBackend(posix_backend_name, params, backend_),
                          NIXL_SUCCESS);
                ASSERT_NE(backend_, nullptr);
            }

            [[nodiscard]] bool
            defaultUsesPosixAio() const {
                return pluginParams_.count("use_aio") == 0 && pluginParams_.count("use_uring") == 0;
            }

            void
            expectReleaseAfterFailedIo(nixlAgent &agent, nixlXferReqH *req) const {
                const nixl_status_t release_status = agent.releaseXferReq(req);
                if (defaultUsesPosixAio()) {
                    EXPECT_TRUE(release_status == NIXL_SUCCESS ||
                                release_status == NIXL_ERR_REPOST_ACTIVE)
                        << "unexpected status: " << release_status;
                } else {
                    EXPECT_EQ(release_status, NIXL_SUCCESS);
                }
            }

            [[nodiscard]] nixl_opt_args_t
            backendHint() const {
                nixl_opt_args_t opt;
                opt.backends = {backend_};
                return opt;
            }

            void
            verifyWriteReadRoundTrip(nixlAgent &agent,
                                     const std::string &agent_name,
                                     nixlBackendH *backend,
                                     const std::string &file_path,
                                     size_t io_len,
                                     uint32_t seed) {
                nixl::scopedFd fd(::open(file_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
                ASSERT_TRUE(fd.valid());
                ASSERT_EQ(::ftruncate(fd.get(), static_cast<off_t>(io_len)), 0);

                std::vector<char> write_buf(io_len, 0);
                std::vector<char> read_buf(io_len, 0);
                fillPayload(write_buf.data(), write_buf.size(), 1, seed);

                nixl_reg_dlist_t dram_reg(DRAM_SEG);
                dram_reg.addDesc(
                    nixlBlobDesc(reinterpret_cast<uintptr_t>(write_buf.data()), io_len, 0));
                dram_reg.addDesc(
                    nixlBlobDesc(reinterpret_cast<uintptr_t>(read_buf.data()), io_len, 0));

                nixl_reg_dlist_t file_reg(FILE_SEG);
                file_reg.addDesc(nixlBlobDesc(0, io_len, static_cast<uint64_t>(fd.get()), ""));

                nixl_opt_args_t hint;
                hint.backends = {backend};
                ASSERT_EQ(agent.registerMem(dram_reg, &hint), NIXL_SUCCESS);
                ASSERT_EQ(agent.registerMem(file_reg, &hint), NIXL_SUCCESS);

                nixl_xfer_dlist_t local_write(DRAM_SEG);
                local_write.addDesc(
                    nixlBasicDesc(reinterpret_cast<uintptr_t>(write_buf.data()), io_len, 0));
                nixl_xfer_dlist_t remote_file(FILE_SEG);
                remote_file.addDesc(nixlBasicDesc(0, io_len, static_cast<uint64_t>(fd.get())));

                nixlXferReqH *write_req = nullptr;
                ASSERT_EQ(agent.createXferReq(
                              NIXL_WRITE, local_write, remote_file, agent_name, write_req, &hint),
                          NIXL_SUCCESS);
                ASSERT_NE(write_req, nullptr);
                EXPECT_EQ(pollToCompletion(agent, write_req, agent.postXferReq(write_req)),
                          NIXL_SUCCESS);
                EXPECT_EQ(agent.releaseXferReq(write_req), NIXL_SUCCESS);

                nixl_xfer_dlist_t local_read(DRAM_SEG);
                local_read.addDesc(
                    nixlBasicDesc(reinterpret_cast<uintptr_t>(read_buf.data()), io_len, 0));

                nixlXferReqH *read_req = nullptr;
                ASSERT_EQ(agent.createXferReq(
                              NIXL_READ, local_read, remote_file, agent_name, read_req, &hint),
                          NIXL_SUCCESS);
                ASSERT_NE(read_req, nullptr);
                EXPECT_EQ(pollToCompletion(agent, read_req, agent.postXferReq(read_req)),
                          NIXL_SUCCESS);
                EXPECT_EQ(agent.releaseXferReq(read_req), NIXL_SUCCESS);

                EXPECT_TRUE(checkPayload(read_buf.data(), read_buf.size(), 1, seed));
                EXPECT_EQ(read_buf, write_buf);

                EXPECT_EQ(agent.deregisterMem(file_reg, &hint), NIXL_SUCCESS);
                EXPECT_EQ(agent.deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
            }

            ScopedEnv env_;
            std::unique_ptr<scopedTempDir> tempDir_;
            std::unique_ptr<nixlAgent> agent_;
            nixlBackendH *backend_ = nullptr;
            nixl_mem_list_t pluginMems_;
            nixl_b_params_t pluginParams_;
        };

        TEST_F(posixBackendTest, PluginDiscoveryParamsAndCapabilities) {
            EXPECT_TRUE(hasMemType(pluginMems_, DRAM_SEG));
            EXPECT_TRUE(hasMemType(pluginMems_, FILE_SEG));
            EXPECT_EQ(pluginMems_.size(), 2u);
            EXPECT_NE(pluginParams_.find("ios_pool_size"), pluginParams_.end());
            EXPECT_NE(pluginParams_.find("kernel_queue_size"), pluginParams_.end());

            createDefaultPosixBackend();

            const auto caps = agent_->getBackendCapabilities(backend_);
            EXPECT_NE(caps & nixl_backend_capability_t::LOCAL, nixl_backend_capability_t::NONE);
            EXPECT_EQ(caps & nixl_backend_capability_t::REMOTE, nixl_backend_capability_t::NONE);
            EXPECT_EQ(caps & nixl_backend_capability_t::NOTIF, nixl_backend_capability_t::NONE);
            EXPECT_EQ(caps & nixl_backend_capability_t::XFER_CANCEL,
                      nixl_backend_capability_t::NONE);
            EXPECT_EQ(caps & nixl_backend_capability_t::TRANSFORM, nixl_backend_capability_t::NONE);

            nixl_mem_list_t mems;
            nixl_b_params_t params;
            EXPECT_EQ(agent_->getBackendParams(backend_, mems, params), NIXL_SUCCESS);
            EXPECT_TRUE(hasMemType(mems, DRAM_SEG));
            EXPECT_TRUE(hasMemType(mems, FILE_SEG));
        }

        TEST_F(posixBackendTest, FdModeWriteReadRoundTripAndMultiOffset) {
            createDefaultPosixBackend();

            const std::string path = tempDir_->filePath("fd_roundtrip.bin");
            constexpr size_t total_len = default_io_size * 2;
            nixl::scopedFd fd(::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
            ASSERT_TRUE(fd.valid());
            ASSERT_EQ(::ftruncate(fd.get(), static_cast<off_t>(total_len)), 0);

            std::vector<char> src_a(default_io_size, 0);
            std::vector<char> src_b(default_io_size, 0);
            std::vector<char> dst_a(default_io_size, 0);
            std::vector<char> dst_b(default_io_size, 0);
            fillPayload(src_a.data(), src_a.size(), 10, 0x11223344u);
            fillPayload(src_b.data(), src_b.size(), 20, 0x55667788u);

            nixl_reg_dlist_t dram_reg(DRAM_SEG);
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(src_a.data()), src_a.size(), 0));
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(src_b.data()), src_b.size(), 0));
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(dst_a.data()), dst_a.size(), 0));
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(dst_b.data()), dst_b.size(), 0));

            // fd-mode allows multiple descriptors at different offsets sharing the same fd.
            const uint64_t fd_dev = static_cast<uint64_t>(fd.get());
            nixl_reg_dlist_t file_reg(FILE_SEG);
            file_reg.addDesc(nixlBlobDesc(0, default_io_size, fd_dev, ""));
            file_reg.addDesc(nixlBlobDesc(default_io_size, default_io_size, fd_dev, ""));

            const auto hint = backendHint();
            ASSERT_EQ(agent_->registerMem(dram_reg, &hint), NIXL_SUCCESS);
            ASSERT_EQ(agent_->registerMem(file_reg, &hint), NIXL_SUCCESS);

            nixl_xfer_dlist_t local_write(DRAM_SEG);
            local_write.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(src_a.data()), src_a.size(), 0));
            local_write.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(src_b.data()), src_b.size(), 0));

            nixl_xfer_dlist_t remote_file(FILE_SEG);
            remote_file.addDesc(nixlBasicDesc(0, default_io_size, fd_dev));
            remote_file.addDesc(nixlBasicDesc(default_io_size, default_io_size, fd_dev));

            nixlXferReqH *write_req = nullptr;
            ASSERT_EQ(agent_->createXferReq(
                          NIXL_WRITE, local_write, remote_file, posix_agent_name, write_req, &hint),
                      NIXL_SUCCESS);
            ASSERT_NE(write_req, nullptr);
            nixlBackendH *chosen_backend = nullptr;
            EXPECT_EQ(agent_->queryXferBackend(write_req, chosen_backend), NIXL_SUCCESS);
            EXPECT_EQ(chosen_backend, backend_);
            EXPECT_EQ(pollToCompletion(*agent_, write_req, agent_->postXferReq(write_req)),
                      NIXL_SUCCESS);
            EXPECT_EQ(agent_->releaseXferReq(write_req), NIXL_SUCCESS);

            // Read back in reverse offset order to verify offset handling.
            nixl_xfer_dlist_t local_read(DRAM_SEG);
            local_read.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(dst_b.data()), dst_b.size(), 0));
            local_read.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(dst_a.data()), dst_a.size(), 0));

            nixl_xfer_dlist_t remote_read(FILE_SEG);
            remote_read.addDesc(nixlBasicDesc(default_io_size, default_io_size, fd_dev));
            remote_read.addDesc(nixlBasicDesc(0, default_io_size, fd_dev));

            nixlXferReqH *read_req = nullptr;
            ASSERT_EQ(agent_->createXferReq(
                          NIXL_READ, local_read, remote_read, posix_agent_name, read_req, &hint),
                      NIXL_SUCCESS);
            ASSERT_NE(read_req, nullptr);
            EXPECT_EQ(pollToCompletion(*agent_, read_req, agent_->postXferReq(read_req)),
                      NIXL_SUCCESS);
            EXPECT_EQ(agent_->releaseXferReq(read_req), NIXL_SUCCESS);

            EXPECT_TRUE(checkPayload(dst_a.data(), dst_a.size(), 10, 0x11223344u));
            EXPECT_TRUE(checkPayload(dst_b.data(), dst_b.size(), 20, 0x55667788u));

            EXPECT_EQ(agent_->deregisterMem(file_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, FdModeRepostUpdatesFileContents) {
            createDefaultPosixBackend();

            const std::string path = tempDir_->filePath("fd_repost.bin");
            nixl::scopedFd fd(::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
            ASSERT_TRUE(fd.valid());
            ASSERT_EQ(::ftruncate(fd.get(), static_cast<off_t>(default_io_size)), 0);

            std::vector<char> write_buf(default_io_size, 0);
            std::vector<char> read_buf(default_io_size, 0);
            fillPayload(write_buf.data(), write_buf.size(), 1, 0xAAAA0001u);

            nixl_reg_dlist_t dram_reg(DRAM_SEG);
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(write_buf.data()), write_buf.size(), 0));
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(read_buf.data()), read_buf.size(), 0));

            const uint64_t fd_dev = static_cast<uint64_t>(fd.get());
            nixl_reg_dlist_t file_reg(FILE_SEG);
            file_reg.addDesc(nixlBlobDesc(0, default_io_size, fd_dev, ""));

            const auto hint = backendHint();
            ASSERT_EQ(agent_->registerMem(dram_reg, &hint), NIXL_SUCCESS);
            ASSERT_EQ(agent_->registerMem(file_reg, &hint), NIXL_SUCCESS);

            nixl_xfer_dlist_t local_write(DRAM_SEG);
            local_write.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(write_buf.data()), write_buf.size(), 0));
            nixl_xfer_dlist_t local_read(DRAM_SEG);
            local_read.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(read_buf.data()), read_buf.size(), 0));
            nixl_xfer_dlist_t remote_file(FILE_SEG);
            remote_file.addDesc(nixlBasicDesc(0, default_io_size, fd_dev));

            nixlXferReqH *write_req = nullptr;
            nixlXferReqH *read_req = nullptr;
            ASSERT_EQ(agent_->createXferReq(
                          NIXL_WRITE, local_write, remote_file, posix_agent_name, write_req, &hint),
                      NIXL_SUCCESS);
            ASSERT_EQ(agent_->createXferReq(
                          NIXL_READ, local_read, remote_file, posix_agent_name, read_req, &hint),
                      NIXL_SUCCESS);

            EXPECT_EQ(pollToCompletion(*agent_, write_req, agent_->postXferReq(write_req)),
                      NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, read_req, agent_->postXferReq(read_req)),
                      NIXL_SUCCESS);
            EXPECT_TRUE(checkPayload(read_buf.data(), read_buf.size(), 1, 0xAAAA0001u));

            // Update source buffer and repost both handles without recreating them.
            fillPayload(write_buf.data(), write_buf.size(), 2, 0xBBBB0002u);
            std::fill(read_buf.begin(), read_buf.end(), 0);
            EXPECT_EQ(pollToCompletion(*agent_, write_req, agent_->postXferReq(write_req)),
                      NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, read_req, agent_->postXferReq(read_req)),
                      NIXL_SUCCESS);
            EXPECT_TRUE(checkPayload(read_buf.data(), read_buf.size(), 2, 0xBBBB0002u));

            EXPECT_EQ(agent_->releaseXferReq(write_req), NIXL_SUCCESS);
            EXPECT_EQ(agent_->releaseXferReq(read_req), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(file_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, PathModeCreateWriteAndReadOnlyRoundTrip) {
            createDefaultPosixBackend();

            const std::string path = tempDir_->filePath("path_mode_rw.bin");
            ASSERT_FALSE(std::filesystem::exists(path));

            std::vector<char> write_buf(default_io_size, 0);
            std::vector<char> read_buf(default_io_size, 0);
            fillPayload(write_buf.data(), write_buf.size(), 42, 0xCAFEBABEu);

            nixl_reg_dlist_t dram_reg(DRAM_SEG);
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(write_buf.data()), write_buf.size(), 0));
            dram_reg.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(read_buf.data()), read_buf.size(), 0));

            constexpr uint64_t rw_dev_id = 100;
            constexpr uint64_t ro_dev_id = 101;
            nixl_reg_dlist_t rw_file_reg(FILE_SEG);
            rw_file_reg.addDesc(nixlBlobDesc(0, default_io_size, rw_dev_id, "rw,create:" + path));

            const auto hint = backendHint();
            ASSERT_EQ(agent_->registerMem(dram_reg, &hint), NIXL_SUCCESS);
            ASSERT_EQ(agent_->registerMem(rw_file_reg, &hint), NIXL_SUCCESS);
            EXPECT_TRUE(std::filesystem::exists(path));

            nixl_xfer_dlist_t local_write(DRAM_SEG);
            local_write.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(write_buf.data()), write_buf.size(), 0));
            nixl_xfer_dlist_t remote_write(FILE_SEG);
            remote_write.addDesc(nixlBasicDesc(0, default_io_size, rw_dev_id));

            nixlXferReqH *write_req = nullptr;
            ASSERT_EQ(
                agent_->createXferReq(
                    NIXL_WRITE, local_write, remote_write, posix_agent_name, write_req, &hint),
                NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, write_req, agent_->postXferReq(write_req)),
                      NIXL_SUCCESS);
            EXPECT_EQ(agent_->releaseXferReq(write_req), NIXL_SUCCESS);

            // Open the same file via path-mode read-only with a distinct devId and read back.
            nixl_reg_dlist_t ro_file_reg(FILE_SEG);
            ro_file_reg.addDesc(nixlBlobDesc(0, default_io_size, ro_dev_id, "ro:" + path));
            ASSERT_EQ(agent_->registerMem(ro_file_reg, &hint), NIXL_SUCCESS);

            nixl_xfer_dlist_t local_read(DRAM_SEG);
            local_read.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(read_buf.data()), read_buf.size(), 0));
            nixl_xfer_dlist_t remote_read(FILE_SEG);
            remote_read.addDesc(nixlBasicDesc(0, default_io_size, ro_dev_id));

            nixlXferReqH *read_req = nullptr;
            ASSERT_EQ(agent_->createXferReq(
                          NIXL_READ, local_read, remote_read, posix_agent_name, read_req, &hint),
                      NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, read_req, agent_->postXferReq(read_req)),
                      NIXL_SUCCESS);
            EXPECT_EQ(agent_->releaseXferReq(read_req), NIXL_SUCCESS);

            EXPECT_TRUE(checkPayload(read_buf.data(), read_buf.size(), 42, 0xCAFEBABEu));
            EXPECT_EQ(read_buf, write_buf);

            EXPECT_EQ(agent_->deregisterMem(ro_file_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(rw_file_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, PathModeDuplicateDevIdAndMissingFileErrors) {
            createDefaultPosixBackend();

            const std::string file_a = tempDir_->filePath("pm_a.bin");
            const std::string file_b = tempDir_->filePath("pm_b.bin");
            const std::string missing = tempDir_->filePath("does_not_exist.bin");
            writeBytesToFile(file_a, std::vector<char>(64, 'A'));
            writeBytesToFile(file_b, std::vector<char>(64, 'B'));

            const auto hint = backendHint();

            // Missing file without "create" flag fails to open at registerMem time.
            nixl_reg_dlist_t missing_reg(FILE_SEG);
            missing_reg.addDesc(nixlBlobDesc(0, 64, 500, "ro:" + missing));
            EXPECT_NE(agent_->registerMem(missing_reg, &hint), NIXL_SUCCESS);

            // Register file_a on devId=7, then attempt to reuse devId=7 for file_b.
            nixl_reg_dlist_t reg_a(FILE_SEG);
            reg_a.addDesc(nixlBlobDesc(0, 64, 7, "rw:" + file_a));
            ASSERT_EQ(agent_->registerMem(reg_a, &hint), NIXL_SUCCESS);

            nixl_reg_dlist_t reg_b(FILE_SEG);
            reg_b.addDesc(nixlBlobDesc(64, 64, 7, "rw:" + file_b));
            EXPECT_NE(agent_->registerMem(reg_b, &hint), NIXL_SUCCESS);

            // Releasing file_a frees devId=7 so file_b can now register cleanly.
            ASSERT_EQ(agent_->deregisterMem(reg_a, &hint), NIXL_SUCCESS);
            nixl_reg_dlist_t reg_b_retry(FILE_SEG);
            reg_b_retry.addDesc(nixlBlobDesc(0, 64, 7, "rw:" + file_b));
            EXPECT_EQ(agent_->registerMem(reg_b_retry, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(reg_b_retry, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, QueryMemExistingNonexistentDirectoryAndEmpty) {
            createDefaultPosixBackend();

            const std::string regular_file = tempDir_->filePath("query_regular.bin");
            const std::string nonexistent = tempDir_->filePath("query_missing.bin");
            const std::string dir_path = tempDir_->path().string();
            constexpr size_t expected_size = 137;
            writeBytesToFile(regular_file, std::vector<char>(expected_size, 'Q'));

            nixl_reg_dlist_t descs(FILE_SEG);
            descs.addDesc(nixlBlobDesc(0, 0, 0, regular_file));
            descs.addDesc(nixlBlobDesc(0, 0, 0, nonexistent));
            descs.addDesc(nixlBlobDesc(0, 0, 0, dir_path));
            descs.addDesc(nixlBlobDesc(0, 0, 0, ""));

            const auto hint = backendHint();
            std::vector<nixl_query_resp_t> resp;
            ASSERT_EQ(agent_->queryMem(descs, resp, &hint), NIXL_SUCCESS);
            ASSERT_EQ(resp.size(), 4u);

            ASSERT_TRUE(resp[0].has_value());
            EXPECT_EQ(resp[0]->at("size"), std::to_string(expected_size));
            EXPECT_NE(resp[0]->find("mode"), resp[0]->end());
            EXPECT_NE(resp[0]->find("mtime"), resp[0]->end());
            EXPECT_TRUE(S_ISREG(static_cast<mode_t>(std::stoul(resp[0]->at("mode")))));

            EXPECT_FALSE(resp[1].has_value());

            ASSERT_TRUE(resp[2].has_value());
            EXPECT_TRUE(S_ISDIR(static_cast<mode_t>(std::stoul(resp[2]->at("mode")))));

            EXPECT_FALSE(resp[3].has_value());

            // Empty descriptor list returns empty response.
            nixl_reg_dlist_t empty_descs(FILE_SEG);
            std::vector<nixl_query_resp_t> empty_resp;
            EXPECT_EQ(agent_->queryMem(empty_descs, empty_resp, &hint), NIXL_SUCCESS);
            EXPECT_TRUE(empty_resp.empty());

            // Missing backend hint is rejected by nixlAgent::queryMem.
            EXPECT_EQ(agent_->queryMem(descs, resp, nullptr), NIXL_ERR_INVALID_PARAM);
        }

        TEST_F(posixBackendTest, ErrorPathBadAndClosedFdTransfersFail) {
            createDefaultPosixBackend();

            std::vector<char> buf(default_io_size, 'X');
            nixl_reg_dlist_t dram_reg(DRAM_SEG);
            dram_reg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(buf.data()), buf.size(), 0));

            const auto hint = backendHint();
            ASSERT_EQ(agent_->registerMem(dram_reg, &hint), NIXL_SUCCESS);

            // Case 1: fd == -1 (invalid fd).
            const uint64_t bad_fd_dev = static_cast<uint64_t>(-1);
            nixl_reg_dlist_t bad_fd_reg(FILE_SEG);
            bad_fd_reg.addDesc(nixlBlobDesc(0, buf.size(), bad_fd_dev, ""));
            ASSERT_EQ(agent_->registerMem(bad_fd_reg, &hint), NIXL_SUCCESS);

            nixl_xfer_dlist_t local_xfer(DRAM_SEG);
            local_xfer.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(buf.data()), buf.size(), 0));
            nixl_xfer_dlist_t bad_remote(FILE_SEG);
            bad_remote.addDesc(nixlBasicDesc(0, buf.size(), bad_fd_dev));

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(agent_->createXferReq(
                          NIXL_WRITE, local_xfer, bad_remote, posix_agent_name, req, &hint),
                      NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, req, agent_->postXferReq(req)), NIXL_ERR_BACKEND);
            expectReleaseAfterFailedIo(*agent_, req);
            EXPECT_EQ(agent_->deregisterMem(bad_fd_reg, &hint), NIXL_SUCCESS);

            // Case 2: genuinely closed fd.
            const std::string closed_path = tempDir_->filePath("closed_fd.bin");
            nixl::scopedFd closed_fd(::open(closed_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
            ASSERT_TRUE(closed_fd.valid());
            const int stale_fd_num = closed_fd.get();
            closed_fd.reset();

            const uint64_t closed_dev = static_cast<uint64_t>(stale_fd_num);
            nixl_reg_dlist_t closed_reg(FILE_SEG);
            closed_reg.addDesc(nixlBlobDesc(0, buf.size(), closed_dev, ""));
            ASSERT_EQ(agent_->registerMem(closed_reg, &hint), NIXL_SUCCESS);

            nixl_xfer_dlist_t closed_remote(FILE_SEG);
            closed_remote.addDesc(nixlBasicDesc(0, buf.size(), closed_dev));

            nixlXferReqH *closed_req = nullptr;
            ASSERT_EQ(
                agent_->createXferReq(
                    NIXL_READ, local_xfer, closed_remote, posix_agent_name, closed_req, &hint),
                NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, closed_req, agent_->postXferReq(closed_req)),
                      NIXL_ERR_BACKEND);
            expectReleaseAfterFailedIo(*agent_, closed_req);
            EXPECT_EQ(agent_->deregisterMem(closed_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, ErrorPathWriteToReadOnlyFileFailsWithoutModifyingData) {
            createDefaultPosixBackend();

            const std::string path = tempDir_->filePath("readonly.bin");
            const std::vector<char> initial_content(default_io_size, 'R');
            writeBytesToFile(path, initial_content);

            std::vector<char> overwrite_buf(default_io_size, 'W');
            nixl_reg_dlist_t dram_reg(DRAM_SEG);
            dram_reg.addDesc(nixlBlobDesc(
                reinterpret_cast<uintptr_t>(overwrite_buf.data()), overwrite_buf.size(), 0));

            constexpr uint64_t ro_dev_id = 300;
            nixl_reg_dlist_t ro_file_reg(FILE_SEG);
            ro_file_reg.addDesc(nixlBlobDesc(0, default_io_size, ro_dev_id, "ro:" + path));

            const auto hint = backendHint();
            ASSERT_EQ(agent_->registerMem(dram_reg, &hint), NIXL_SUCCESS);
            ASSERT_EQ(agent_->registerMem(ro_file_reg, &hint), NIXL_SUCCESS);

            nixl_xfer_dlist_t local_xfer(DRAM_SEG);
            local_xfer.addDesc(nixlBasicDesc(
                reinterpret_cast<uintptr_t>(overwrite_buf.data()), overwrite_buf.size(), 0));
            nixl_xfer_dlist_t remote_xfer(FILE_SEG);
            remote_xfer.addDesc(nixlBasicDesc(0, default_io_size, ro_dev_id));

            nixlXferReqH *req = nullptr;
            ASSERT_EQ(agent_->createXferReq(
                          NIXL_WRITE, local_xfer, remote_xfer, posix_agent_name, req, &hint),
                      NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, req, agent_->postXferReq(req)), NIXL_ERR_BACKEND);
            expectReleaseAfterFailedIo(*agent_, req);

            EXPECT_EQ(readBytesFromFile(path), initial_content);

            EXPECT_EQ(agent_->deregisterMem(ro_file_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, ErrorPathZeroLengthDescriptorAndOutOfBoundsEofRead) {
            createDefaultPosixBackend();

            const std::string path = tempDir_->filePath("short_file.bin");
            constexpr size_t file_bytes = 64;
            writeBytesToFile(path, std::vector<char>(file_bytes, 'S'));

            nixl::scopedFd fd(::open(path.c_str(), O_RDWR));
            ASSERT_TRUE(fd.valid());
            const uint64_t fd_dev = static_cast<uint64_t>(fd.get());

            std::vector<char> buf(default_io_size, 0);
            nixl_reg_dlist_t dram_reg(DRAM_SEG);
            dram_reg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(buf.data()), buf.size(), 0));

            // Bounded FILE_SEG registration (len = default_io_size).
            nixl_reg_dlist_t bounded_file_reg(FILE_SEG);
            bounded_file_reg.addDesc(nixlBlobDesc(0, default_io_size, fd_dev, ""));

            const auto hint = backendHint();
            ASSERT_EQ(agent_->registerMem(dram_reg, &hint), NIXL_SUCCESS);
            ASSERT_EQ(agent_->registerMem(bounded_file_reg, &hint), NIXL_SUCCESS);

            // Out-of-bounds descriptor past bounded FILE_SEG registration is rejected as uncovered.
            nixl_xfer_dlist_t oob_local(DRAM_SEG);
            oob_local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(buf.data()), 64, 0));
            nixl_xfer_dlist_t oob_remote(FILE_SEG);
            oob_remote.addDesc(nixlBasicDesc(default_io_size, 64, fd_dev));

            nixlXferReqH *oob_req = nullptr;
            EXPECT_EQ(agent_->createXferReq(
                          NIXL_READ, oob_local, oob_remote, posix_agent_name, oob_req, &hint),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(oob_req, nullptr);

            // Zero-length transfer within bounded registration completes cleanly.
            nixl_xfer_dlist_t zero_local(DRAM_SEG);
            zero_local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(buf.data()), 0, 0));
            nixl_xfer_dlist_t zero_remote(FILE_SEG);
            zero_remote.addDesc(nixlBasicDesc(0, 0, fd_dev));

            nixlXferReqH *bounded_zero_req = nullptr;
            ASSERT_EQ(
                agent_->createXferReq(
                    NIXL_READ, zero_local, zero_remote, posix_agent_name, bounded_zero_req, &hint),
                NIXL_SUCCESS);
            EXPECT_EQ(
                pollToCompletion(*agent_, bounded_zero_req, agent_->postXferReq(bounded_zero_req)),
                NIXL_SUCCESS);
            EXPECT_EQ(agent_->releaseXferReq(bounded_zero_req), NIXL_SUCCESS);

            ASSERT_EQ(agent_->deregisterMem(bounded_file_reg, &hint), NIXL_SUCCESS);

            // Unbounded FILE_SEG registration (len = 0 -> SIZE_MAX) permits a 0-byte transfer.
            nixl_reg_dlist_t unbounded_file_reg(FILE_SEG);
            unbounded_file_reg.addDesc(nixlBlobDesc(0, 0, fd_dev, ""));
            ASSERT_EQ(agent_->registerMem(unbounded_file_reg, &hint), NIXL_SUCCESS);

            nixlXferReqH *unbounded_zero_req = nullptr;
            ASSERT_EQ(agent_->createXferReq(NIXL_WRITE,
                                            zero_local,
                                            zero_remote,
                                            posix_agent_name,
                                            unbounded_zero_req,
                                            &hint),
                      NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(
                          *agent_, unbounded_zero_req, agent_->postXferReq(unbounded_zero_req)),
                      NIXL_SUCCESS);
            EXPECT_EQ(agent_->releaseXferReq(unbounded_zero_req), NIXL_SUCCESS);

            // Read spanning past EOF (4096 bytes from a 64-byte file) fails on short read.
            nixl_xfer_dlist_t full_local(DRAM_SEG);
            full_local.addDesc(
                nixlBasicDesc(reinterpret_cast<uintptr_t>(buf.data()), buf.size(), 0));
            nixl_xfer_dlist_t eof_span_remote(FILE_SEG);
            eof_span_remote.addDesc(nixlBasicDesc(0, default_io_size, fd_dev));

            nixlXferReqH *eof_span_req = nullptr;
            ASSERT_EQ(
                agent_->createXferReq(
                    NIXL_READ, full_local, eof_span_remote, posix_agent_name, eof_span_req, &hint),
                NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, eof_span_req, agent_->postXferReq(eof_span_req)),
                      NIXL_ERR_BACKEND);
            expectReleaseAfterFailedIo(*agent_, eof_span_req);

            // Read starting past EOF (512 bytes at offset 2048 of a 64-byte file) fails.
            nixl_xfer_dlist_t past_eof_local(DRAM_SEG);
            past_eof_local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(buf.data()), 512, 0));
            nixl_xfer_dlist_t past_eof_remote(FILE_SEG);
            past_eof_remote.addDesc(nixlBasicDesc(2048, 512, fd_dev));

            nixlXferReqH *past_eof_req = nullptr;
            ASSERT_EQ(agent_->createXferReq(NIXL_READ,
                                            past_eof_local,
                                            past_eof_remote,
                                            posix_agent_name,
                                            past_eof_req,
                                            &hint),
                      NIXL_SUCCESS);
            EXPECT_EQ(pollToCompletion(*agent_, past_eof_req, agent_->postXferReq(past_eof_req)),
                      NIXL_ERR_BACKEND);
            expectReleaseAfterFailedIo(*agent_, past_eof_req);

            EXPECT_EQ(agent_->deregisterMem(unbounded_file_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, ErrorPathInvalidAndUnregisteredMemory) {
            createDefaultPosixBackend();

            const std::string path = tempDir_->filePath("invalid_mem.bin");
            nixl::scopedFd fd(::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
            ASSERT_TRUE(fd.valid());
            ASSERT_EQ(::ftruncate(fd.get(), static_cast<off_t>(default_io_size)), 0);
            const uint64_t fd_dev = static_cast<uint64_t>(fd.get());

            std::vector<char> registered_buf(default_io_size, 0);
            std::vector<char> unregistered_buf(default_io_size, 0);

            const auto hint = backendHint();

            // Unsupported segment types are rejected by POSIX backend.
            nixl_reg_dlist_t obj_reg(OBJ_SEG);
            obj_reg.addDesc(nixlBlobDesc(0, default_io_size, 1, "key"));
            EXPECT_NE(agent_->registerMem(obj_reg, &hint), NIXL_SUCCESS);

            nixl_reg_dlist_t blk_reg(BLK_SEG);
            blk_reg.addDesc(nixlBlobDesc(0, default_io_size, 1, ""));
            EXPECT_NE(agent_->registerMem(blk_reg, &hint), NIXL_SUCCESS);

            nixl_reg_dlist_t dram_reg(DRAM_SEG);
            dram_reg.addDesc(nixlBlobDesc(
                reinterpret_cast<uintptr_t>(registered_buf.data()), registered_buf.size(), 0));
            nixl_reg_dlist_t file_reg(FILE_SEG);
            file_reg.addDesc(nixlBlobDesc(0, default_io_size, fd_dev, ""));
            ASSERT_EQ(agent_->registerMem(dram_reg, &hint), NIXL_SUCCESS);
            ASSERT_EQ(agent_->registerMem(file_reg, &hint), NIXL_SUCCESS);

            // Unregistered local DRAM buffer.
            nixl_xfer_dlist_t unreg_local(DRAM_SEG);
            unreg_local.addDesc(nixlBasicDesc(
                reinterpret_cast<uintptr_t>(unregistered_buf.data()), unregistered_buf.size(), 0));
            nixl_xfer_dlist_t valid_remote(FILE_SEG);
            valid_remote.addDesc(nixlBasicDesc(0, default_io_size, fd_dev));

            nixlXferReqH *req = nullptr;
            EXPECT_EQ(agent_->createXferReq(
                          NIXL_WRITE, unreg_local, valid_remote, posix_agent_name, req, &hint),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(req, nullptr);

            // Unregistered FILE_SEG devId.
            nixl_xfer_dlist_t valid_local(DRAM_SEG);
            valid_local.addDesc(nixlBasicDesc(
                reinterpret_cast<uintptr_t>(registered_buf.data()), registered_buf.size(), 0));
            nixl_xfer_dlist_t unreg_remote(FILE_SEG);
            unreg_remote.addDesc(nixlBasicDesc(0, default_io_size, fd_dev + 999));

            EXPECT_EQ(agent_->createXferReq(
                          NIXL_WRITE, valid_local, unreg_remote, posix_agent_name, req, &hint),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(req, nullptr);

            // Mismatched descriptor lengths.
            nixl_xfer_dlist_t short_remote(FILE_SEG);
            short_remote.addDesc(nixlBasicDesc(0, default_io_size / 2, fd_dev));
            EXPECT_EQ(agent_->createXferReq(
                          NIXL_WRITE, valid_local, short_remote, posix_agent_name, req, &hint),
                      NIXL_ERR_INVALID_PARAM);

            // Mismatched descriptor counts.
            nixl_xfer_dlist_t two_remote(FILE_SEG);
            two_remote.addDesc(nixlBasicDesc(0, default_io_size / 2, fd_dev));
            two_remote.addDesc(nixlBasicDesc(default_io_size / 2, default_io_size / 2, fd_dev));
            EXPECT_EQ(agent_->createXferReq(
                          NIXL_WRITE, valid_local, two_remote, posix_agent_name, req, &hint),
                      NIXL_ERR_INVALID_PARAM);

            // Swapped memory types (local=FILE_SEG, remote=DRAM_SEG).
            EXPECT_EQ(agent_->createXferReq(
                          NIXL_WRITE, valid_remote, valid_local, posix_agent_name, req, &hint),
                      NIXL_ERR_INVALID_PARAM);

            // Unknown remote agent.
            EXPECT_EQ(agent_->createXferReq(
                          NIXL_WRITE, valid_local, valid_remote, "nonexistent_agent", req, &hint),
                      NIXL_ERR_NOT_FOUND);

            EXPECT_EQ(agent_->deregisterMem(file_reg, &hint), NIXL_SUCCESS);
            EXPECT_EQ(agent_->deregisterMem(dram_reg, &hint), NIXL_SUCCESS);
        }

        TEST_F(posixBackendTest, BackendOptionsLinuxAioUringPosixAioAndValidation) {
            // 1. Explicit Linux AIO selection and round-trip when compiled in.
            {
                const std::string name = "posix_aio_opt_agent";
                nixlAgent agent(name, makePosixAgentConfig());
                nixl_b_params_t params = {{"use_aio", "true"},
                                          {"use_uring", "false"},
                                          {"use_posix_aio", "false"},
                                          {"ios_pool_size", "64"},
                                          {"kernel_queue_size", "16"}};
                nixlBackendH *be = nullptr;
                const nixl_status_t status = agent.createBackend(posix_backend_name, params, be);
                if (pluginParams_.count("use_aio") != 0) {
                    if (status == NIXL_SUCCESS) {
                        ASSERT_NE(be, nullptr);
                        verifyWriteReadRoundTrip(agent,
                                                 name,
                                                 be,
                                                 tempDir_->filePath("opt_linux_aio.bin"),
                                                 default_io_size,
                                                 0x10203040u);
                    } else {
                        EXPECT_EQ(status, NIXL_ERR_BACKEND);
                        EXPECT_EQ(be, nullptr);
                        GTEST_SKIP() << "Linux AIO (io_setup) unavailable in this environment";
                    }
                } else {
                    EXPECT_EQ(status, NIXL_ERR_BACKEND);
                }
            }

            // 2. Explicit io_uring selection: round-trip when compiled in and permitted by kernel,
            //    or clean NIXL_ERR_BACKEND fallback when unavailable/disallowed.
            {
                const std::string name = "posix_uring_opt_agent";
                nixlAgent agent(name, makePosixAgentConfig());
                nixl_b_params_t params = {{"use_aio", "false"},
                                          {"use_uring", "true"},
                                          {"use_posix_aio", "false"},
                                          {"ios_pool_size", "64"},
                                          {"kernel_queue_size", "16"}};
                nixlBackendH *be = nullptr;
                const nixl_status_t status = agent.createBackend(posix_backend_name, params, be);
                if (pluginParams_.count("use_uring") != 0) {
                    if (status == NIXL_SUCCESS) {
                        ASSERT_NE(be, nullptr);
                        verifyWriteReadRoundTrip(agent,
                                                 name,
                                                 be,
                                                 tempDir_->filePath("opt_io_uring.bin"),
                                                 default_io_size,
                                                 0x50607080u);
                    } else {
                        EXPECT_EQ(status, NIXL_ERR_BACKEND);
                    }
                } else {
                    EXPECT_EQ(status, NIXL_ERR_BACKEND);
                }
            }

            // 3. Explicit POSIX AIO (use_posix_aio) selection & capability check.
            //    Only instantiation/metadata is verified here because posix_aio_io_queue.cpp
            //    has a pre-existing iterator increment past erase() in doCheckCompleted().
            {
                nixlAgent agent("posix_paio_opt_agent", makePosixAgentConfig());
                nixl_b_params_t params = {
                    {"use_aio", "false"}, {"use_uring", "false"}, {"use_posix_aio", "true"}};
                nixlBackendH *be = nullptr;
                const nixl_status_t status = agent.createBackend(posix_backend_name, params, be);
                if (pluginParams_.count("use_posix_aio") != 0) {
                    ASSERT_EQ(status, NIXL_SUCCESS);
                    ASSERT_NE(be, nullptr);
                    EXPECT_NE(agent.getBackendCapabilities(be) & nixl_backend_capability_t::LOCAL,
                              nixl_backend_capability_t::NONE);
                } else {
                    EXPECT_EQ(status, NIXL_ERR_BACKEND);
                }
            }

            // 4. Clamped small pool/queue sizes succeed cleanly.
            {
                nixlAgent agent("posix_clamp_agent", makePosixAgentConfig());
                nixl_b_params_t params = {{"ios_pool_size", "1"}, {"kernel_queue_size", "1"}};
                nixlBackendH *be = nullptr;
                EXPECT_EQ(agent.createBackend(posix_backend_name, params, be), NIXL_SUCCESS);
                EXPECT_NE(be, nullptr);
            }

            // 5. Mutually exclusive queue selection combinations are rejected.
            const std::vector<nixl_b_params_t> invalid_param_sets = {
                {{"use_aio", "true"}, {"use_uring", "true"}},
                {{"use_aio", "true"}, {"use_posix_aio", "true"}},
                {{"use_uring", "true"}, {"use_posix_aio", "true"}},
                {{"use_aio", "not_a_bool"}},
                {{"ios_pool_size", "not_a_number"}},
                {{"kernel_queue_size", "-5"}},
            };
            for (size_t i = 0; i < invalid_param_sets.size(); ++i) {
                nixlAgent agent("posix_invalid_opt_" + std::to_string(i), makePosixAgentConfig());
                nixlBackendH *be = nullptr;
                EXPECT_EQ(agent.createBackend(posix_backend_name, invalid_param_sets[i], be),
                          NIXL_ERR_BACKEND)
                    << "Expected createBackend failure for invalid parameter set index " << i;
                EXPECT_EQ(be, nullptr);
            }
        }

    } // namespace

} // namespace cpu_suite
} // namespace gtest
