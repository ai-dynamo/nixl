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

// Behavior contract for the GDS family of backends ("GDS" and "GDS_MT").
//
// These tests are intentionally black-box: they assert behavior only through the
// public nixlAgent / plugin-manager API and never reference any backend-internal
// class. Vector round trips additionally observe API-dispatch debug logs.
// This keeps them valid regardless of how the plugins are implemented
// (separate plugin entry points backed by shared implementation, or another
// internal layout), so they remain valid while the implementation is
// consolidated.
//
// Anything that needs a working cuFile driver (i.e. real GDS hardware) skips
// gracefully via GTEST_SKIP when the backend cannot be created, mirroring how
// the rest of the storage tests gate on CUDA availability.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <absl/log/globals.h>

#include "common.h"
#include "nixl.h"
#include "nixl_descriptors.h"
#include "nixl_params.h"
#include "nixl_types.h"

namespace {

constexpr unsigned char kPattern = 0xAB;
constexpr auto kTransferTimeout = std::chrono::seconds(30);
constexpr auto kPollInterval = std::chrono::milliseconds(50);
constexpr size_t kVramAllocationSize = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kVramInteriorOffset = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kVramPayloadSize = 1ULL * 1024ULL * 1024ULL;
constexpr uint8_t kVramInitialValue = 0x5A;
constexpr uint8_t kVramClearedValue = 0xCD;

static_assert(kVramInteriorOffset + kVramPayloadSize < kVramAllocationSize);

// Enable only the GDS_MT dispatch diagnostics and restore the prior verbosity.
class ScopedVectorDispatchLogging {
public:
    ScopedVectorDispatchLogging() : previous_level_(absl::SetVLogLevel("gds_mt_engine", 1)) {}

    ~ScopedVectorDispatchLogging() {
        absl::SetVLogLevel("gds_mt_engine", previous_level_);
    }

    ScopedVectorDispatchLogging(const ScopedVectorDispatchLogging &) = delete;
    ScopedVectorDispatchLogging &
    operator=(const ScopedVectorDispatchLogging &) = delete;

private:
    const int previous_level_;
};

bool
hasMem(const nixl_mem_list_t &mems, nixl_mem_t m) {
    return std::find(mems.begin(), mems.end(), m) != mems.end();
}

std::string
makeSizedFile(const std::string &name, size_t size) {
    static std::atomic<unsigned long> sequence{0};
    const std::string unique_name = name + "." + std::to_string(getpid()) + "." +
        std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
    const std::string path = (std::filesystem::temp_directory_path() / unique_name).string();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (size > 0) {
        f.seekp(static_cast<std::streamoff>(size) - 1);
        f.put('\0');
    }
    return path;
}

// Drive one operation on the given lists, forcing the transfer onto `be`.
nixl_status_t
runTransfer(nixlAgent &agent,
            const std::string &self,
            nixlBackendH *be,
            nixl_xfer_op_t op,
            const nixl_xfer_dlist_t &mem,
            const nixl_xfer_dlist_t &file) {
    nixl_opt_args_t ep;
    ep.backends = {be};

    nixlXferReqH *req = nullptr;
    nixl_status_t status = agent.createXferReq(op, mem, file, self, req, &ep);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    status = agent.postXferReq(req);
    const auto deadline = std::chrono::steady_clock::now() + kTransferTimeout;
    while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(kPollInterval);
        status = agent.getXferStatus(req);
    }
    if (status == NIXL_IN_PROG) {
        status = NIXL_ERR_BACKEND;
    }

    const nixl_status_t release_status = agent.releaseXferReq(req);
    return (release_status == NIXL_SUCCESS) ? status : release_status;
}

// Round-trip a DRAM buffer through a path-mode file; returns true if the bytes
// survive write+read.
bool
dramRoundTrip(nixlAgent &agent, const std::string &self, nixlBackendH *be, size_t size) {
    const std::string path = makeSizedFile("nixl_gds_gtest_dram.bin", size);

    nixl_opt_args_t ep;
    ep.backends = {be};

    nixl_reg_dlist_t file_descs(FILE_SEG);
    nixlBlobDesc fdesc;
    fdesc.addr = 0;
    fdesc.len = size;
    fdesc.devId = 0;
    fdesc.metaInfo = "rw:" + path;
    file_descs.addDesc(fdesc);
    if (agent.registerMem(file_descs, &ep) != NIXL_SUCCESS) {
        std::filesystem::remove(path);
        return false;
    }

    void *buf = nullptr;
    if (posix_memalign(&buf, sysconf(_SC_PAGESIZE), size) != 0) {
        buf = nullptr;
    }

    bool ok = false;
    if (buf != nullptr) {
        nixl_reg_dlist_t mem_descs(DRAM_SEG);
        nixlBlobDesc mdesc;
        mdesc.addr = reinterpret_cast<uintptr_t>(buf);
        mdesc.len = size;
        mdesc.devId = 0;
        mem_descs.addDesc(mdesc);

        if (agent.registerMem(mem_descs, &ep) == NIXL_SUCCESS) {
            std::memset(buf, kPattern, size);
            nixl_xfer_dlist_t mx = mem_descs.trim();
            nixl_xfer_dlist_t fx = file_descs.trim();
            if (runTransfer(agent, self, be, NIXL_WRITE, mx, fx) == NIXL_SUCCESS) {
                std::memset(buf, 0, size);
                if (runTransfer(agent, self, be, NIXL_READ, mx, fx) == NIXL_SUCCESS) {
                    ok = true;
                    for (size_t i = 0; i < size; ++i) {
                        if (static_cast<unsigned char *>(buf)[i] != kPattern) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            agent.deregisterMem(mem_descs, &ep);
        }
        free(buf);
    }

    agent.deregisterMem(file_descs, &ep);
    std::filesystem::remove(path);
    return ok;
}

// Round-trip multiple DRAM buffers through contiguous regions of one fd. With
// vector_io=on this descriptor layout is eligible for one PIOV work item.
bool
dramVectorRoundTrip(nixlAgent &agent,
                    const std::string &self,
                    nixlBackendH *be,
                    size_t block_size,
                    size_t entry_count) {
    if (entry_count < 2 || block_size == 0) {
        return false;
    }

    const size_t total_size = block_size * entry_count;
    const std::string path = makeSizedFile("nixl_gds_gtest_vector.bin", total_size);
    const int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) {
        std::filesystem::remove(path);
        return false;
    }

    nixl_opt_args_t ep;
    ep.backends = {be};
    nixl_reg_dlist_t file_descs(FILE_SEG);
    nixl_reg_dlist_t mem_descs(DRAM_SEG);
    std::vector<void *> buffers(entry_count, nullptr);

    bool allocations_ok = true;
    for (size_t i = 0; i < entry_count; ++i) {
        if (posix_memalign(&buffers[i], sysconf(_SC_PAGESIZE), block_size) != 0) {
            allocations_ok = false;
            break;
        }
        std::memset(buffers[i], static_cast<unsigned char>(kPattern + i), block_size);

        nixlBlobDesc mdesc;
        mdesc.addr = reinterpret_cast<uintptr_t>(buffers[i]);
        mdesc.len = block_size;
        mdesc.devId = 0;
        mem_descs.addDesc(mdesc);

        nixlBlobDesc fdesc;
        fdesc.addr = i * block_size;
        fdesc.len = block_size;
        fdesc.devId = static_cast<uint64_t>(fd);
        file_descs.addDesc(fdesc);
    }

    bool file_registered = false;
    bool mem_registered = false;
    bool ok = false;
    if (allocations_ok) {
        file_registered = agent.registerMem(file_descs, &ep) == NIXL_SUCCESS;
        mem_registered = file_registered && agent.registerMem(mem_descs, &ep) == NIXL_SUCCESS;
    }

    if (mem_registered) {
        const ScopedVectorDispatchLogging dispatch_logging;
        const gtest::LogMessageCounter write_dispatch("GDS_MT: dispatching cuFileWritev");
        const gtest::LogMessageCounter read_dispatch("GDS_MT: dispatching cuFileReadv");
        nixl_xfer_dlist_t mx = mem_descs.trim();
        nixl_xfer_dlist_t fx = file_descs.trim();
        if (runTransfer(agent, self, be, NIXL_WRITE, mx, fx) == NIXL_SUCCESS) {
            EXPECT_EQ(write_dispatch.count(), 1u);
            for (void *buffer : buffers) {
                std::memset(buffer, 0, block_size);
            }
            if (runTransfer(agent, self, be, NIXL_READ, mx, fx) == NIXL_SUCCESS) {
                EXPECT_EQ(read_dispatch.count(), 1u);
                ok = true;
                for (size_t i = 0; i < entry_count && ok; ++i) {
                    const auto expected = static_cast<unsigned char>(kPattern + i);
                    const auto *begin = static_cast<unsigned char *>(buffers[i]);
                    ok = std::all_of(begin, begin + block_size, [expected](unsigned char byte) {
                        return byte == expected;
                    });
                }
            }
        }
    }

    if (mem_registered && agent.deregisterMem(mem_descs, &ep) != NIXL_SUCCESS) {
        ok = false;
    }
    if (file_registered && agent.deregisterMem(file_descs, &ep) != NIXL_SUCCESS) {
        ok = false;
    }
    for (void *buffer : buffers) {
        free(buffer);
    }
    ::close(fd);
    std::filesystem::remove(path);
    return ok;
}

// Try to create the backend; on failure, the caller should skip (no GDS hw).
nixl_status_t
tryCreate(nixlAgent &agent,
          const std::string &name,
          nixlBackendH *&be,
          const nixl_b_params_t &params = {}) {
    return agent.createBackend(name, params, be);
}

// Suppress only the expected unsupported-vector creation diagnostics. Other
// constructor failures must still be reported by LogProblemCounter.
nixl_status_t
tryCreateVector(nixlAgent &agent,
                const std::string &name,
                nixlBackendH *&be,
                const nixl_b_params_t &params) {
    const std::string creator =
        name == "GDS" ? "Failed to create GDS engine: " : "Failed to create engine: ";
    const gtest::LogIgnoreGuard unsupported_vector(
        "^" + creator + "GDS_MT: vector_io=on requires cuFile readv/writev support at build time$");
    const gtest::LogIgnoreGuard creation_failed("^createBackend: backend creation failed for '" +
                                                name + "'$");
    return tryCreate(agent, name, be, params);
}

class GdsBackend : public ::testing::TestWithParam<std::string> {};

// ---------------------------------------------------------------------------
// Group A: presence / identity. No cuFile driver (GPU) is required, but the
// plugin must actually have been built/discoverable; if it was not (no
// gds_path/CUDA/cuFile at build time), getPluginParams fails and we skip.
// ---------------------------------------------------------------------------

TEST_P(GdsBackend, AdvertisesDramVramFileMemTypes) {
    nixlAgentConfig cfg;
    nixlAgent agent("gds_presence_" + GetParam(), cfg);

    nixl_mem_list_t mems;
    nixl_b_params_t params;
    if (agent.getPluginParams(GetParam(), mems, params) != NIXL_SUCCESS) {
        GTEST_SKIP() << GetParam() << " plugin not available in this build";
    }

    EXPECT_TRUE(hasMem(mems, DRAM_SEG));
    EXPECT_TRUE(hasMem(mems, VRAM_SEG));
    EXPECT_TRUE(hasMem(mems, FILE_SEG));
}

TEST(GdsBatchOptions, AdvertisesBatchConfiguration) {
    nixlAgentConfig cfg;
    nixlAgent agent("gds_batch_options", cfg);

    nixl_mem_list_t mems;
    nixl_b_params_t params;
    if (agent.getPluginParams("GDS", mems, params) != NIXL_SUCCESS) {
        GTEST_SKIP() << "GDS plugin not available in this build";
    }

    EXPECT_EQ(params["mode"], "batch");
    EXPECT_EQ(params["batch_pool_size"], "16");
    EXPECT_EQ(params["batch_limit"], "128");
    EXPECT_EQ(params["max_request_size"], "16777216");
    EXPECT_EQ(params["thread_count"],
              std::to_string(std::max(1u, std::thread::hardware_concurrency() / 2)));
    EXPECT_EQ(params["vector_io"], "auto");
    EXPECT_EQ(params["vector_max_entries"], "32");
    EXPECT_EQ(params.find("submit_threads"), params.end());
    EXPECT_EQ(params.find("submit_cpus"), params.end());
}

TEST(GdsMtOptions, AdvertisesThreadCount) {
    nixlAgentConfig cfg;
    nixlAgent agent("gds_mt_options", cfg);

    nixl_mem_list_t mems;
    nixl_b_params_t params;
    if (agent.getPluginParams("GDS_MT", mems, params) != NIXL_SUCCESS) {
        GTEST_SKIP() << "GDS_MT plugin not available in this build";
    }

    const auto thread_count = params.find("thread_count");
    ASSERT_NE(thread_count, params.end());
    EXPECT_EQ(thread_count->second,
              std::to_string(std::max(1u, std::thread::hardware_concurrency() / 2)));
    EXPECT_EQ(params["vector_io"], "auto");
    EXPECT_EQ(params["vector_max_entries"], "32");
}

TEST(GdsMode, RejectsUnknownMode) {
    nixlAgentConfig cfg;
    nixlAgent agent("gds_invalid_mode", cfg);

    nixl_mem_list_t mems;
    nixl_b_params_t advertised_params;
    if (agent.getPluginParams("GDS", mems, advertised_params) != NIXL_SUCCESS) {
        GTEST_SKIP() << "GDS plugin not available in this build";
    }

    nixl_b_params_t params = {{"mode", "invalid"}};
    nixlBackendH *be = nullptr;
    const gtest::LogIgnoreGuard invalid_mode(
        "GDS: invalid mode 'invalid'; expected 'batch' or 'mt'");
    const gtest::LogIgnoreGuard creation_failed("createBackend: backend creation failed for 'GDS'");
    EXPECT_EQ(agent.createBackend("GDS", params, be), NIXL_ERR_BACKEND);
    EXPECT_EQ(be, nullptr);
}

// ---------------------------------------------------------------------------
// Group B: creation + round-trip (hardware-gated).
// ---------------------------------------------------------------------------

TEST_P(GdsBackend, CreateReportsRequestedType) {
    nixlAgentConfig cfg;
    nixlAgent agent("gds_create_" + GetParam(), cfg);

    nixlBackendH *be = nullptr;
    if (tryCreate(agent, GetParam(), be) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << GetParam() << " backend unavailable (no cuFile/GDS)";
    }

    nixl_mem_list_t mems;
    nixl_b_params_t params;
    ASSERT_EQ(agent.getBackendParams(be, mems, params), NIXL_SUCCESS);
    EXPECT_TRUE(hasMem(mems, FILE_SEG));
}

TEST_P(GdsBackend, DramFileRoundTrip) {
    nixlAgentConfig cfg;
    const std::string self = "gds_dram_rt_" + GetParam();
    nixlAgent agent(self, cfg);

    nixlBackendH *be = nullptr;
    if (tryCreate(agent, GetParam(), be) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << GetParam() << " backend unavailable (no cuFile/GDS)";
    }

    EXPECT_TRUE(dramRoundTrip(agent, self, be, 1 * 1024 * 1024));
}

TEST(GdsMode, ExplicitBatchRoundTrip) {
    nixlAgentConfig cfg;
    const std::string self = "gds_explicit_batch";
    nixlAgent agent(self, cfg);

    const nixl_b_params_t params = {{"mode", "batch"}};
    nixlBackendH *be = nullptr;
    if (tryCreate(agent, "GDS", be, params) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << "GDS backend unavailable (no cuFile/GDS)";
    }

    EXPECT_TRUE(dramRoundTrip(agent, self, be, 1 * 1024 * 1024));
}

TEST(GdsMode, MtRoundTripThroughGdsName) {
    nixlAgentConfig cfg;
    const std::string self = "gds_mt_mode";
    nixlAgent agent(self, cfg);

    const nixl_b_params_t params = {{"mode", "mt"}, {"thread_count", "1"}};
    nixlBackendH *be = nullptr;
    if (tryCreate(agent, "GDS", be, params) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << "GDS backend unavailable (no cuFile/GDS)";
    }

    EXPECT_TRUE(dramRoundTrip(agent, self, be, 1 * 1024 * 1024));
}

TEST_P(GdsBackend, VramInteriorPointerRoundTrip) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "An NVIDIA GPU is required for the VRAM interior-pointer test";
    }
    nixlAgentConfig cfg;
    const std::string self = "gds_vram_interior_" + GetParam();
    nixlAgent agent(self, cfg);

    nixl_b_params_t backend_params = {{"thread_count", "4"}};
    if (GetParam() == "GDS") {
        // BatchIO is outside this PR. Exercise the MT path when using the GDS
        // plugin name so this test covers the registered base/offset change.
        backend_params["mode"] = "mt";
    }

    nixlBackendH *be = nullptr;
    if (tryCreate(agent, GetParam(), be, backend_params) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << GetParam() << " backend unavailable (no cuFile/GDS)";
    }

    nixl_opt_args_t ep;
    ep.backends = {be};
    nixl_reg_dlist_t gpu_registration(VRAM_SEG);
    nixl_reg_dlist_t file_registration(FILE_SEG);

    struct Cleanup {
        nixlAgent &agent;
        nixl_opt_args_t &ep;
        nixl_reg_dlist_t &gpu_registration;
        nixl_reg_dlist_t &file_registration;
        bool gpu_registered = false;
        bool file_registered = false;
        void *gpu_buffer = nullptr;
        int file_fd = -1;
        std::filesystem::path file_path;

        ~Cleanup() {
            if (file_registered) {
                agent.deregisterMem(file_registration, &ep);
            }
            if (gpu_registered) {
                agent.deregisterMem(gpu_registration, &ep);
            }
            if (file_fd >= 0) {
                close(file_fd);
            }
            if (gpu_buffer != nullptr) {
                cudaFree(gpu_buffer);
            }
            if (!file_path.empty()) {
                std::error_code error;
                std::filesystem::remove(file_path, error);
            }
        }
    } cleanup{agent, ep, gpu_registration, file_registration};

    cleanup.file_path = makeSizedFile("nixl_gds_gtest_vram_interior.bin", kVramPayloadSize);
    cleanup.file_fd = open(cleanup.file_path.c_str(), O_RDWR);
    if (cleanup.file_fd < 0) {
        ADD_FAILURE() << "failed to open " << cleanup.file_path;
        return;
    }

    int device = -1;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&cleanup.gpu_buffer, kVramAllocationSize), cudaSuccess);

    std::vector<uint8_t> initial_contents(kVramAllocationSize, kVramInitialValue);
    std::vector<uint8_t> expected_contents(kVramAllocationSize, kVramClearedValue);
    for (size_t index = 0; index < kVramPayloadSize; ++index) {
        const uint8_t pattern_value = static_cast<uint8_t>((index * 17 + 3) & 0xff);
        initial_contents[kVramInteriorOffset + index] = pattern_value;
        expected_contents[kVramInteriorOffset + index] = pattern_value;
    }

    ASSERT_EQ(cudaMemcpy(cleanup.gpu_buffer,
                         initial_contents.data(),
                         initial_contents.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const nixlBlobDesc full_gpu_desc(reinterpret_cast<uintptr_t>(cleanup.gpu_buffer),
                                     kVramAllocationSize,
                                     static_cast<uint64_t>(device));
    gpu_registration.addDesc(full_gpu_desc);
    ASSERT_EQ(agent.registerMem(gpu_registration, &ep), NIXL_SUCCESS);
    cleanup.gpu_registered = true;

    const nixlBlobDesc file_desc(0, kVramPayloadSize, cleanup.file_fd);
    file_registration.addDesc(file_desc);
    ASSERT_EQ(agent.registerMem(file_registration, &ep), NIXL_SUCCESS);
    cleanup.file_registered = true;

    auto *interior_ptr = static_cast<uint8_t *>(cleanup.gpu_buffer) + kVramInteriorOffset;
    const nixlBlobDesc interior_gpu_desc(
        reinterpret_cast<uintptr_t>(interior_ptr), kVramPayloadSize, static_cast<uint64_t>(device));

    nixl_xfer_dlist_t write_gpu(VRAM_SEG);
    nixl_xfer_dlist_t write_file(FILE_SEG);
    write_gpu.addDesc(interior_gpu_desc);
    write_file.addDesc(file_desc);
    ASSERT_EQ(runTransfer(agent, self, be, NIXL_WRITE, write_gpu, write_file), NIXL_SUCCESS);
    ASSERT_EQ(fsync(cleanup.file_fd), 0);

    ASSERT_EQ(cudaMemset(cleanup.gpu_buffer, kVramClearedValue, kVramAllocationSize), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    nixl_xfer_dlist_t read_gpu(VRAM_SEG);
    nixl_xfer_dlist_t read_file(FILE_SEG);
    read_gpu.addDesc(interior_gpu_desc);
    read_file.addDesc(file_desc);
    ASSERT_EQ(runTransfer(agent, self, be, NIXL_READ, read_gpu, read_file), NIXL_SUCCESS);

    std::vector<uint8_t> actual_contents(kVramAllocationSize);
    ASSERT_EQ(cudaMemcpy(actual_contents.data(),
                         cleanup.gpu_buffer,
                         actual_contents.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_TRUE(std::all_of(actual_contents.begin(),
                            actual_contents.begin() + kVramInteriorOffset,
                            [](uint8_t value) { return value == kVramClearedValue; }));
    EXPECT_TRUE(std::equal(actual_contents.begin() + kVramInteriorOffset,
                           actual_contents.begin() + kVramInteriorOffset + kVramPayloadSize,
                           expected_contents.begin() + kVramInteriorOffset));
    EXPECT_TRUE(std::all_of(actual_contents.begin() + kVramInteriorOffset + kVramPayloadSize,
                            actual_contents.end(),
                            [](uint8_t value) { return value == kVramClearedValue; }));
}

// ---------------------------------------------------------------------------
// Group B.1: vector I/O round-trip (hardware-gated). These tests use multiple
// contiguous regions of one file handle so vector_io=on exercises PIOV.
// ---------------------------------------------------------------------------

TEST(GdsVectorIo, GdsMtCompatibilityRoundTrip) {
    nixlAgentConfig cfg;
    const std::string self = "gds_mt_vector_compat";
    nixlAgent agent(self, cfg);

    const nixl_b_params_t params = {
        {"thread_count", "1"}, {"vector_io", "on"}, {"vector_max_entries", "4"}};
    nixlBackendH *be = nullptr;
    if (tryCreateVector(agent, "GDS_MT", be, params) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << "GDS_MT vector backend unavailable (no cuFile readv/writev or GDS)";
    }

    EXPECT_TRUE(dramVectorRoundTrip(agent, self, be, 64 * 1024, 4));
}

TEST(GdsVectorIo, MtModeThroughGdsNameRoundTrip) {
    nixlAgentConfig cfg;
    const std::string self = "gds_mt_vector_primary";
    nixlAgent agent(self, cfg);

    const nixl_b_params_t params = {
        {"mode", "mt"}, {"thread_count", "1"}, {"vector_io", "on"}, {"vector_max_entries", "4"}};
    nixlBackendH *be = nullptr;
    if (tryCreateVector(agent, "GDS", be, params) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << "GDS mt vector backend unavailable (no cuFile readv/writev or GDS)";
    }

    EXPECT_TRUE(dramVectorRoundTrip(agent, self, be, 64 * 1024, 4));
}

// ---------------------------------------------------------------------------
// Group C: validation (hardware-gated - needs a created backend).
// ---------------------------------------------------------------------------

TEST_P(GdsBackend, RejectsMemToMemTransfer) {
    nixlAgentConfig cfg;
    const std::string self = "gds_mem2mem_" + GetParam();
    nixlAgent agent(self, cfg);

    nixlBackendH *be = nullptr;
    if (tryCreate(agent, GetParam(), be) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << GetParam() << " backend unavailable (no cuFile/GDS)";
    }

    constexpr size_t size = 4096;
    nixl_opt_args_t ep;
    ep.backends = {be};

    void *a = nullptr;
    void *b = nullptr;
    ASSERT_EQ(posix_memalign(&a, sysconf(_SC_PAGESIZE), size), 0);
    ASSERT_EQ(posix_memalign(&b, sysconf(_SC_PAGESIZE), size), 0);

    nixl_reg_dlist_t da(DRAM_SEG);
    nixl_reg_dlist_t db(DRAM_SEG);
    nixlBlobDesc ad;
    ad.addr = reinterpret_cast<uintptr_t>(a);
    ad.len = size;
    ad.devId = 0;
    da.addDesc(ad);
    nixlBlobDesc bd;
    bd.addr = reinterpret_cast<uintptr_t>(b);
    bd.len = size;
    bd.devId = 0;
    db.addDesc(bd);

    const bool da_registered = agent.registerMem(da, &ep) == NIXL_SUCCESS;
    const bool db_registered = da_registered && agent.registerMem(db, &ep) == NIXL_SUCCESS;
    if (da_registered && db_registered) {
        nixl_xfer_dlist_t ax = da.trim();
        nixl_xfer_dlist_t bx = db.trim();
        nixlXferReqH *req = nullptr;
        const gtest::LogIgnoreGuard validation_error(
            "GDS: backend only supports I/O between memory and files");
        const gtest::LogIgnoreGuard prepare_error("createXferReq: backend '" + GetParam() +
                                                  "' failed to prepare the transfer request");
        // Neither side is FILE_SEG: GDS must not accept this.
        EXPECT_NE(agent.createXferReq(NIXL_WRITE, ax, bx, self, req, &ep), NIXL_SUCCESS);
    }
    if (db_registered) {
        EXPECT_EQ(agent.deregisterMem(db, &ep), NIXL_SUCCESS);
    }
    if (da_registered) {
        EXPECT_EQ(agent.deregisterMem(da, &ep), NIXL_SUCCESS);
    }
    free(a);
    free(b);
}

// ---------------------------------------------------------------------------
// Group D: risk-targeting (hardware-gated). Registering the same fd twice and
// deregistering one registration must not break transfers through the other.
// The shared implementation fixes the old batch engine's by-value file-handle
// cache by using a refcounted handle cache.
// ---------------------------------------------------------------------------

TEST_P(GdsBackend, SharedFdPartialDeregisterStillTransfers) {
    nixlAgentConfig cfg;
    const std::string self = "gds_sharedfd_" + GetParam();
    nixlAgent agent(self, cfg);

    nixlBackendH *be = nullptr;
    if (tryCreate(agent, GetParam(), be) != NIXL_SUCCESS || be == nullptr) {
        GTEST_SKIP() << GetParam() << " backend unavailable (no cuFile/GDS)";
    }

    constexpr size_t blk = 64 * 1024;
    const std::string path = makeSizedFile("nixl_gds_gtest_sharedfd.bin", 2 * blk);
    const int fd = ::open(path.c_str(), O_RDWR);
    ASSERT_GE(fd, 0);

    nixl_opt_args_t ep;
    ep.backends = {be};

    // Two FILE_SEG registrations over the SAME fd (fd-mode: devId == fd), at
    // different file offsets, registered separately so the second hits the
    // backend's per-fd handle cache.
    auto fileDesc = [&](size_t offset) {
        nixl_reg_dlist_t d(FILE_SEG);
        nixlBlobDesc fdesc;
        fdesc.addr = offset; // file offset
        fdesc.len = blk;
        fdesc.devId = static_cast<uint64_t>(fd);
        d.addDesc(fdesc);
        return d;
    };

    nixl_reg_dlist_t file_a = fileDesc(0);
    nixl_reg_dlist_t file_b = fileDesc(blk);

    void *buf = nullptr;
    bool transferred = false;
    bool file_a_registered = agent.registerMem(file_a, &ep) == NIXL_SUCCESS;
    const bool file_b_registered =
        file_a_registered && agent.registerMem(file_b, &ep) == NIXL_SUCCESS;
    if (file_a_registered && file_b_registered &&
        posix_memalign(&buf, sysconf(_SC_PAGESIZE), blk) == 0) {

        nixl_reg_dlist_t mem(DRAM_SEG);
        nixlBlobDesc mdesc;
        mdesc.addr = reinterpret_cast<uintptr_t>(buf);
        mdesc.len = blk;
        mdesc.devId = 0;
        mem.addDesc(mdesc);

        if (agent.registerMem(mem, &ep) == NIXL_SUCCESS) {
            // Drop the first registration; the shared fd handle must stay valid
            // for the still-registered second registration.
            const nixl_status_t deregister_status = agent.deregisterMem(file_a, &ep);
            EXPECT_EQ(deregister_status, NIXL_SUCCESS);
            if (deregister_status == NIXL_SUCCESS) {
                file_a_registered = false;

                std::memset(buf, kPattern, blk);
                nixl_xfer_dlist_t mx = mem.trim();
                nixl_xfer_dlist_t fx = file_b.trim();
                if (runTransfer(agent, self, be, NIXL_WRITE, mx, fx) == NIXL_SUCCESS) {
                    std::memset(buf, 0, blk);
                    transferred = runTransfer(agent, self, be, NIXL_READ, mx, fx) == NIXL_SUCCESS &&
                        std::all_of(static_cast<unsigned char *>(buf),
                                    static_cast<unsigned char *>(buf) + blk,
                                    [](unsigned char byte) { return byte == kPattern; });
                }
            }

            EXPECT_EQ(agent.deregisterMem(mem, &ep), NIXL_SUCCESS);
        }
    }
    if (file_b_registered) {
        EXPECT_EQ(agent.deregisterMem(file_b, &ep), NIXL_SUCCESS);
    }
    if (file_a_registered) {
        EXPECT_EQ(agent.deregisterMem(file_a, &ep), NIXL_SUCCESS);
    }
    if (buf != nullptr) {
        free(buf);
    }
    ::close(fd);
    std::filesystem::remove(path);

    EXPECT_TRUE(transferred)
        << GetParam()
        << ": transfer via a shared fd failed after a sibling registration was dropped";
}

INSTANTIATE_TEST_SUITE_P(GdsFamily,
                         GdsBackend,
                         ::testing::Values(std::string("GDS"), std::string("GDS_MT")),
                         [](const ::testing::TestParamInfo<std::string> &info) {
                             return info.param;
                         });

// ---------------------------------------------------------------------------
// Group E: preserve the existing core contract that GDS and GDS_MT are
// mutually exclusive within one agent. Not parameterized - it exercises both
// names.
// ---------------------------------------------------------------------------

TEST(GdsBackendCombo, GdsThenGdsMtIsRejected) {
    nixlAgentConfig cfg;
    nixlAgent agent("gds_combo_gds_first", cfg);

    nixl_b_params_t params;
    nixlBackendH *first = nullptr;
    if (agent.createBackend("GDS", params, first) != NIXL_SUCCESS || first == nullptr) {
        GTEST_SKIP() << "GDS backend unavailable (no cuFile/GDS)";
    }

    nixlBackendH *second = nullptr;
    const gtest::LogIgnoreGuard illegal_combination(
        "createBackend: Plugin backend GDS_MT is in illegal combination with GDS");
    EXPECT_EQ(agent.createBackend("GDS_MT", params, second), NIXL_ERR_NOT_ALLOWED);
}

// Assert the reverse order too so the illegal-combination check stays
// symmetric.
TEST(GdsBackendCombo, GdsMtThenGdsIsRejected) {
    nixlAgentConfig cfg;
    nixlAgent agent("gds_combo_gdsmt_first", cfg);

    nixl_b_params_t params;
    nixlBackendH *first = nullptr;
    if (agent.createBackend("GDS_MT", params, first) != NIXL_SUCCESS || first == nullptr) {
        GTEST_SKIP() << "GDS_MT backend unavailable (no cuFile/GDS)";
    }

    nixlBackendH *second = nullptr;
    const gtest::LogIgnoreGuard illegal_combination(
        "createBackend: Plugin backend GDS is in illegal combination with GDS_MT");
    EXPECT_EQ(agent.createBackend("GDS", params, second), NIXL_ERR_NOT_ALLOWED);
}

} // namespace
