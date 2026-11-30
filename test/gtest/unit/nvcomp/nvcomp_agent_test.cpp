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

#include "nixl.h"
#include "nvcomp_cuda_test.h"
#include "nvcomp_frame_reader.h"
#include "nvcomp_stream_gate.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <nvcomp/ans.h>
#include <gtest/gtest.h>

extern char **environ;

namespace nixl::nvcomp::test {

cudaError_t
enqueueDelay(cudaStream_t stream, unsigned int ms);

namespace {
    constexpr size_t pair_bytes = (1U << 20) + 16;
    constexpr size_t guard_bytes = 256;
    constexpr size_t region_bytes = 2 * pair_bytes;
    constexpr uint8_t sentinel = 0xa5;
    constexpr char self[] = "nvcomp-unit";
    constexpr char codec_blob[] = "data_type=UCHAR\ncompression_algorithm=ANS\n";

    std::set<std::string>
    splitList(const std::string &text) {
        std::set<std::string> values;
        std::istringstream input(text);
        for (std::string value; std::getline(input, value, ',');) {
            values.insert(value);
        }
        return values;
    }

    const auto close_file = [](std::FILE *file) { std::fclose(file); };

    bool
    readFrame(std::FILE *input, std::span<uint8_t> wire) {
        const auto encoded = std::fread(wire.data(), 1, wire.size(), input);
        return encoded != 0 && std::fgetc(input) == EOF && !std::ferror(input);
    }

    std::vector<uint8_t>
    framePlainData(size_t bytes) {
        // Distinct values in each chunk catch misplaced or duplicated output.
        std::vector<uint8_t> plain(bytes);
        for (size_t i = 0; i < plain.size(); ++i) {
            plain[i] = static_cast<uint8_t>(i / 65536 + 7);
        }
        return plain;
    }

    class nvcompAgentTest : public testing::Test {
    protected:
        void
        SetUp() override {
            int count = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (cudaDeviceUnavailable(status, count)) {
                GTEST_SKIP() << "NVCOMP requires a CUDA device";
            }
            ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);
            int device = 0;
            ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
            device_ = static_cast<uint64_t>(device);
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);
            agent_ = std::make_unique<nixlAgent>(self, nixlAgentConfig{});
        }

        void
        TearDown() override {
            for (auto *request : requests_) {
                if (request) {
                    const auto status = waitFor(request, agent_->getXferStatus(request));
                    EXPECT_NE(status, NIXL_IN_PROG);
                    EXPECT_EQ(agent_->releaseXferReq(request), NIXL_SUCCESS);
                }
            }
            agent_.reset();
            for (auto *buffer : buffers_) {
                if (buffer) {
                    EXPECT_EQ(cudaFree(buffer), cudaSuccess);
                }
            }
            if (stream_) {
                EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
            }
        }

        std::string
        streamValue() const {
            return std::to_string(reinterpret_cast<uintptr_t>(stream_));
        }

        void
        createBackend() {
            createBackend(streamValue());
        }

        void
        createBackend(const std::string &stream_value) {
            ASSERT_EQ(agent_->createBackend("NVCOMP", {{"cuda_stream", stream_value}}, backend_),
                      NIXL_SUCCESS);
            hints_.backends = {backend_};
        }

        void
        checkConcurrentTransfers(const std::string &stream_value, cudaStream_t backend_stream);

        std::byte *
        buffer(size_t i) const {
            return buffers_.at(i) + guard_bytes;
        }

        nixlBlobDesc
        registration(size_t i) const {
            return nixlBlobDesc{reinterpret_cast<uintptr_t>(buffer(i)), regionBytes_, device_, {}};
        }

        void
        registerBuffers(const nixl_opt_args_t &opts) {
            nixl_reg_dlist_t regions(VRAM_SEG);
            for (size_t i = 0; i < buffers_.size(); ++i) {
                if (buffers_[i]) {
                    regions.addDesc(registration(i));
                }
            }
            ASSERT_EQ(agent_->registerMem(regions, &opts), NIXL_SUCCESS);
        }

        void
        fill(void *address, int value, size_t bytes) {
            ASSERT_EQ(cudaMemsetAsync(address, value, bytes, stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        }

        void
        allocateBuffers(size_t count, size_t bytes) {
            regionBytes_ = bytes;
            const size_t storage_bytes = bytes + 2 * guard_bytes;
            for (auto &storage : std::span{buffers_}.first(count)) {
                ASSERT_EQ(cudaMalloc(&storage, storage_bytes), cudaSuccess);
                ASSERT_NO_FATAL_FAILURE(fill(storage, sentinel, storage_bytes));
            }
        }

        void
        makeBuffers() {
            ASSERT_NO_FATAL_FAILURE(allocateBuffers(buffers_.size(), region_bytes));
            ASSERT_NO_FATAL_FAILURE(fill(buffer(0), 17, pair_bytes));
            ASSERT_NO_FATAL_FAILURE(fill(buffer(0) + pair_bytes, 23, pair_bytes));
            ASSERT_NO_FATAL_FAILURE(registerBuffers(hints_));
        }

        nixl_xfer_dlist_t
        descriptors(size_t buffer_index, size_t count = 1, size_t first = 0) const {
            nixl_xfer_dlist_t descs(VRAM_SEG);
            for (size_t i = 0; i < count; ++i) {
                descs.addDesc(nixlBasicDesc{
                    reinterpret_cast<uintptr_t>(buffer(buffer_index) + (first + i) * pair_bytes),
                    pair_bytes,
                    device_});
            }
            return descs;
        }

        nixl_status_t
        createRequest(nixl_xfer_op_t op,
                      const nixl_xfer_dlist_t &local,
                      const nixl_xfer_dlist_t &remote,
                      nixlXferReqH *&out,
                      const nixl_opt_args_t &opts) {
            const auto status = agent_->createXferReq(op, local, remote, self, out, &opts);
            if (status == NIXL_SUCCESS) {
                requests_.push_back(out);
            }
            return status;
        }

        void
        makeRequest(nixl_xfer_op_t op,
                    const nixl_xfer_dlist_t &local,
                    const nixl_xfer_dlist_t &remote,
                    nixlXferReqH *&out,
                    const nixl_opt_args_t &opts,
                    nixl_status_t expected = NIXL_SUCCESS) {
            nixlDlistH *local_list = nullptr;
            nixlDlistH *remote_list = nullptr;
            auto status = agent_->prepXferDlist(local, local_list);
            ASSERT_EQ(status, NIXL_SUCCESS);
            const auto release = [this](nixlDlistH *list) {
                EXPECT_EQ(agent_->releasedDlistH(list), NIXL_SUCCESS);
            };
            const std::unique_ptr<nixlDlistH, decltype(release)> local_guard(local_list, release);
            status = agent_->prepXferDlist(self, remote, remote_list);
            ASSERT_EQ(status, NIXL_SUCCESS);
            const std::unique_ptr<nixlDlistH, decltype(release)> remote_guard(remote_list, release);
            constexpr std::array indices{0, 1};
            const auto selected = std::span<const int>(indices).first(local.descCount());
            status =
                agent_->makeXferReq(op, *local_list, selected, *remote_list, selected, out, &opts);
            if (status == NIXL_SUCCESS) {
                requests_.push_back(out);
            }
            ASSERT_EQ(status, expected);
        }

        nixl_status_t
        waitFor(nixlXferReqH *request, nixl_status_t status) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
                status = agent_->getXferStatus(request);
                if (status == NIXL_IN_PROG) {
                    std::this_thread::yield();
                }
            }
            return status;
        }

        nixl_status_t
        waitForEvents(nixlXferReqH *request, nixl_xfer_entry_events_t &events) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            for (;;) {
                const auto status = agent_->getXferStatus(request, events);
                if ((status != NIXL_IN_PROG && status != NIXL_IN_PROG_WITH_ERR) ||
                    std::chrono::steady_clock::now() >= deadline) {
                    return status;
                }
                std::this_thread::yield();
            }
        }

        void
        release(nixlXferReqH *request) {
            ASSERT_EQ(agent_->releaseXferReq(request), NIXL_SUCCESS);
            std::erase(requests_, request);
        }

        void
        warmUp(nixl_xfer_op_t op, const nixl_opt_args_t &opts) {
            // The first nvCOMP launch can wait for earlier stream work.
            // Warm this direction before measuring steady-state post and poll.
            nixlXferReqH *request = nullptr;
            const auto local = descriptors(op == NIXL_WRITE ? 0 : 2);
            ASSERT_EQ(createRequest(op, local, descriptors(1), request, opts), NIXL_SUCCESS);
            ASSERT_EQ(waitFor(request, agent_->postXferReq(request)), NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(request));
            // Only the measured transfer should produce the frame or decoded bytes we check.
            ASSERT_NO_FATAL_FAILURE(fill(buffer(op == NIXL_WRITE ? 1 : 2), sentinel, pair_bytes));
        }

        void
        expectBytes(size_t index, size_t offset, size_t bytes, uint8_t expected) {
            std::vector<uint8_t> actual(bytes);
            ASSERT_EQ(cudaMemcpy(actual.data(),
                                 buffers_.at(index) + offset,
                                 actual.size(),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_TRUE(std::ranges::all_of(
                actual, [expected](uint8_t value) { return value == expected; }));
        }

        void
        expectGuards(size_t index) {
            expectBytes(index, 0, guard_bytes, sentinel);
            expectBytes(index, guard_bytes + regionBytes_, guard_bytes, sentinel);
        }

        void
        expectFrame(size_t offset) {
            std::array<uint8_t, 6> header{};
            ASSERT_EQ(cudaMemcpy(
                          header.data(), buffer(1) + offset, header.size(), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(header, (std::array<uint8_t, 6>{'N', 'X', 'N', 'V', 1, 0}));
        }

        size_t regionBytes_ = 0;
        uint64_t device_ = 0;
        cudaStream_t stream_ = nullptr;
        std::array<std::byte *, 4> buffers_{};
        std::unique_ptr<nixlAgent> agent_;
        nixlBackendH *backend_ = nullptr;
        nixl_opt_args_t hints_{};
        std::vector<nixlXferReqH *> requests_;
    };

    TEST_F(nvcompAgentTest, DiscoversPluginAndReportsParameterRequirements) {
        std::vector<nixl_backend_t> names;
        ASSERT_EQ(agent_->getAvailPlugins(names), NIXL_SUCCESS);
        EXPECT_NE(std::find(names.begin(), names.end(), "NVCOMP"), names.end());
        nixl_mem_list_t plugin_mems;
        nixl_b_params_t plugin_params;
        ASSERT_EQ(agent_->getPluginParams("NVCOMP", plugin_mems, plugin_params), NIXL_SUCCESS);
        EXPECT_EQ(plugin_mems, nixl_mem_list_t{VRAM_SEG});
        EXPECT_EQ(plugin_params.at("cuda_stream"), "");

        auto init = plugin_params;
        init.at("cuda_stream") = streamValue();
        init["supported_ops"] = "compress_lossy";
        ASSERT_EQ(agent_->createBackend("NVCOMP", init, backend_), NIXL_SUCCESS);

        nixl_mem_list_t mems;
        nixl_b_params_t params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, params), NIXL_SUCCESS);
        EXPECT_EQ(mems, plugin_mems);
        EXPECT_EQ(params.at("cuda_stream"), streamValue());

        struct dataType {
            const char *name;
            nvcompType_t type;
            size_t elementBytes;
        };

        constexpr std::array types{dataType{"CHAR", NVCOMP_TYPE_CHAR, 1},
                                   dataType{"UCHAR", NVCOMP_TYPE_UCHAR, 1},
                                   dataType{"FLOAT16", NVCOMP_TYPE_FLOAT16, 2},
                                   dataType{"FLOAT8_E4M3", NVCOMP_TYPE_FLOAT8_E4M3, 1},
                                   dataType{"FLOAT32", NVCOMP_TYPE_FLOAT32, 4}};
        const std::set<std::string> expected_types{
            "CHAR", "UCHAR", "FLOAT16", "FLOAT8_E4M3", "FLOAT32"};
        nvcompAlignmentRequirements_t decode{};
        ASSERT_EQ(nvcompBatchedANSDecompressGetRequiredAlignments(
                      nvcompBatchedANSDecompressDefaultOpts, &decode),
                  nvcompSuccess);

        struct byteRequirements {
            size_t alignment;
            size_t granularity;
        };

        std::array<byteRequirements, types.size()> requirements{};
        byteRequirements maxima{};
        for (size_t i = 0; i < types.size(); ++i) {
            const auto &type = types[i];
            SCOPED_TRACE(type.name);
            nvcompBatchedANSCompressOpts_t opts{};
            opts.type = nvcomp_rANS;
            opts.data_type = type.type;
            opts.states_per_lane = 1;
            opts.histogram_reduction_log2 = 4;
            nvcompAlignmentRequirements_t encode{};
            ASSERT_EQ(nvcompBatchedANSCompressGetRequiredAlignments(opts, &encode), nvcompSuccess);
            requirements[i] = {std::max({size_t{16}, encode.input, decode.output}),
                               std::max({type.elementBytes, encode.input, decode.output})};
            maxima.alignment = std::max(maxima.alignment, requirements[i].alignment);
            maxima.granularity = std::max(maxima.granularity, requirements[i].granularity);
        }

        const auto expect_requirement = [](const nixl_b_params_t &values,
                                           const std::string &key,
                                           const char *dtype,
                                           size_t exact,
                                           size_t scalar) {
            const auto entry = values.find(key + "." + dtype);
            EXPECT_EQ(entry != values.end(), exact != scalar) << key;
            const auto &effective = entry == values.end() ? values.at(key) : entry->second;
            EXPECT_EQ(effective, std::to_string(exact)) << key;
        };

        for (const auto *values : {&plugin_params, &params}) {
            EXPECT_FALSE(values->contains("data_type"));
            EXPECT_FALSE(values->contains("compression_algorithm"));
            EXPECT_FALSE(values->contains("max_encode_bytes"));
            EXPECT_EQ(splitList(values->at("supported_data_types")), expected_types);
            EXPECT_EQ(splitList(values->at("supported_compression_algorithms")),
                      std::set<std::string>{"ANS"});
            EXPECT_EQ(values->at("supported_ops"), "compress_lossless,decompress_lossless");
            ASSERT_TRUE(values->contains("alignment_bytes"));
            ASSERT_TRUE(values->contains("granularity_bytes"));
            EXPECT_EQ(values->at("alignment_bytes"), std::to_string(maxima.alignment));
            EXPECT_EQ(values->at("granularity_bytes"), std::to_string(maxima.granularity));
            for (size_t i = 0; i < types.size(); ++i) {
                const auto *name = types[i].name;
                SCOPED_TRACE(name);
                EXPECT_FALSE(values->contains(std::string("alignment.") + name));
                EXPECT_FALSE(values->contains(std::string("granularity.") + name));
                expect_requirement(
                    *values, "alignment_bytes", name, requirements[i].alignment, maxima.alignment);
                expect_requirement(*values,
                                   "granularity_bytes",
                                   name,
                                   requirements[i].granularity,
                                   maxima.granularity);
            }
        }
    }

    TEST_F(nvcompAgentTest, RejectsCodecInitParametersAndMalformedStream) {
        const auto per_thread = std::to_string(reinterpret_cast<uintptr_t>(cudaStreamPerThread));
        for (const auto &params : {nixl_b_params_t{{"data_type", "UCHAR"}},
                                   nixl_b_params_t{{"compression_algorithm", "ANS"}},
                                   nixl_b_params_t{{"cuda_stream", "+1"}},
                                   nixl_b_params_t{{"cuda_stream", "0x10"}},
                                   nixl_b_params_t{{"cuda_stream", "7x"}},
                                   nixl_b_params_t{{"cuda_stream", per_thread}}}) {
            nixlBackendH *backend = nullptr;
            EXPECT_EQ(agent_->createBackend("NVCOMP", params, backend), NIXL_ERR_BACKEND);
            EXPECT_EQ(backend, nullptr);
        }
        ASSERT_NO_FATAL_FAILURE(createBackend());
        nixl_reg_dlist_t host(DRAM_SEG);
        std::array<uint8_t, 32> bytes{};
        host.addDesc(nixlBlobDesc{reinterpret_cast<uintptr_t>(bytes.data()), bytes.size(), 0, {}});
        EXPECT_NE(agent_->registerMem(host, &hints_), NIXL_SUCCESS);
    }

    TEST_F(nvcompAgentTest, ReportsOwnedAndDefaultStreamValues) {
        nixl_mem_list_t plugin_mems;
        nixl_b_params_t defaults;
        ASSERT_EQ(agent_->getPluginParams("NVCOMP", plugin_mems, defaults), NIXL_SUCCESS);
        auto edited_capabilities = defaults;
        edited_capabilities.at("supported_data_types") = "CHAR";
        edited_capabilities.at("supported_compression_algorithms") = "unused";
        edited_capabilities.at("alignment_bytes") = "0";
        edited_capabilities.at("granularity_bytes") = "0";
        for (const auto &input : {nixl_b_params_t{},
                                  defaults,
                                  edited_capabilities,
                                  nixl_b_params_t{{"cuda_stream", "0"}}}) {
            agent_ = std::make_unique<nixlAgent>(self, nixlAgentConfig{});
            nixlBackendH *backend = nullptr;
            ASSERT_EQ(agent_->createBackend("NVCOMP", input, backend), NIXL_SUCCESS);
            nixl_mem_list_t mems;
            nixl_b_params_t params;
            ASSERT_EQ(agent_->getBackendParams(backend, mems, params), NIXL_SUCCESS);
            EXPECT_EQ(params.at("supported_data_types"), defaults.at("supported_data_types"));
            EXPECT_EQ(params.at("supported_compression_algorithms"),
                      defaults.at("supported_compression_algorithms"));
            EXPECT_EQ(params.at("alignment_bytes"), defaults.at("alignment_bytes"));
            EXPECT_EQ(params.at("granularity_bytes"), defaults.at("granularity_bytes"));
            if (input.contains("cuda_stream") && input.at("cuda_stream") == "0") {
                EXPECT_EQ(params.at("cuda_stream"), "0");
            } else {
                const auto value = std::stoull(params.at("cuda_stream"));
                ASSERT_NE(value, 0U);
                unsigned int flags = 0;
                ASSERT_EQ(
                    cudaStreamGetFlags(
                        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(value)), &flags),
                    cudaSuccess);
                EXPECT_EQ(flags, cudaStreamNonBlocking);
            }
        }
    }

    TEST_F(nvcompAgentTest, BindsTextOptionsAtPreparationAndReusesThem) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        auto opts = hints_;
        opts.customParam = codec_blob;
        nixlXferReqH *write = nullptr;
        ASSERT_EQ(createRequest(NIXL_WRITE, descriptors(0), descriptors(1), write, opts),
                  NIXL_SUCCESS);
        EXPECT_EQ(agent_->postXferReq(write, &opts), NIXL_ERR_INVALID_PARAM);
        expectBytes(1, guard_bytes, region_bytes, sentinel);

        ASSERT_EQ(waitFor(write, agent_->postXferReq(write)), NIXL_SUCCESS);
        expectFrame(0);
        ASSERT_NO_FATAL_FAILURE(fill(buffer(1), sentinel, region_bytes));
        EXPECT_EQ(agent_->postXferReq(write, &opts), NIXL_ERR_INVALID_PARAM);
        expectBytes(1, guard_bytes, region_bytes, sentinel);
        ASSERT_EQ(waitFor(write, agent_->postXferReq(write)), NIXL_SUCCESS);

        opts.customParam = "compression_algorithm=ANS\ndata_type=UCHAR";
        nixlXferReqH *read = nullptr;
        ASSERT_EQ(createRequest(NIXL_READ, descriptors(2), descriptors(1), read, opts),
                  NIXL_SUCCESS);
        ASSERT_EQ(waitFor(read, agent_->postXferReq(read)), NIXL_SUCCESS);
        expectBytes(2, guard_bytes, pair_bytes, 17);
        ASSERT_NO_FATAL_FAILURE(fill(buffer(2), sentinel, region_bytes));
        EXPECT_EQ(agent_->postXferReq(read, &opts), NIXL_ERR_INVALID_PARAM);
        expectBytes(2, guard_bytes, region_bytes, sentinel);
        ASSERT_EQ(waitFor(read, agent_->postXferReq(read)), NIXL_SUCCESS);
        expectBytes(2, guard_bytes, pair_bytes, 17);
        expectGuards(1);
        expectGuards(2);
    }

    TEST_F(nvcompAgentTest, RejectsMalformedCodecOptionsAndMisalignedOperandsAtPreparation) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        const char embedded[] = "data_type=UCHAR\0\ncompression_algorithm=ANS";
        const std::vector<std::string> invalid{
            "data_type=UCHAR,FLOAT16",
            "compression_algorithm=BITCOMP",
            "compression_algorithm=LZ4",
            "bogus=ANS",
            "data_type",
            "data_type=",
            "data_type=UCHAR=ANS",
            "\ndata_type=UCHAR",
            "data_type=uchar",
            "data_type=UCHAR\n\n",
            "data_type=UCHAR\r\n",
            "data_type= UCHAR",
            "data_type=UCHAR\ndata_type=UCHAR",
            "compression_algorithm=ANS\ncompression_algorithm=ANS",
            std::string(embedded, sizeof(embedded) - 1),
        };
        auto opts = hints_;
        for (const auto &blob : invalid) {
            SCOPED_TRACE(blob);
            opts.customParam = blob;
            nixlXferReqH *request = nullptr;
            EXPECT_EQ(createRequest(NIXL_WRITE, descriptors(0), descriptors(1), request, opts),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(request, nullptr);
        }
        for (const auto *valid : {"", "data_type=UCHAR", "compression_algorithm=ANS\n"}) {
            opts.customParam = valid;
            nixlXferReqH *request = nullptr;
            ASSERT_EQ(createRequest(NIXL_WRITE, descriptors(0), descriptors(1), request, opts),
                      NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(request));
        }
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            auto misaligned = descriptors(0);
            ++misaligned[0].addr;
            nixlXferReqH *request = nullptr;
            EXPECT_EQ(createRequest(op, misaligned, descriptors(1), request, hints_),
                      NIXL_ERR_INVALID_PARAM);
            auto short_local = descriptors(0);
            auto short_remote = descriptors(1);
            --short_local[0].len;
            --short_remote[0].len;
            EXPECT_EQ(createRequest(op, short_local, short_remote, request, hints_),
                      NIXL_ERR_INVALID_PARAM);
        }
        expectBytes(1, guard_bytes, region_bytes, sentinel);
        expectBytes(2, guard_bytes, region_bytes, sentinel);
    }

    TEST_F(nvcompAgentTest, RoundTripsDirectAndPreparedFrameBoundaries) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        for (const bool prepared : {false, true}) {
            for (const size_t pairs : {size_t{1}, size_t{2}}) {
                SCOPED_TRACE(testing::Message() << "prepared " << prepared << ", pairs " << pairs);
                auto opts = hints_;
                opts.customParam = codec_blob;
                opts.skipDescMerge = pairs > 1;
                nixlXferReqH *write = nullptr;
                nixlXferReqH *read = nullptr;
                const auto source = descriptors(0, pairs);
                const auto wire = descriptors(1, pairs);
                const auto dest = descriptors(2, pairs);
                ASSERT_NO_FATAL_FAILURE(fill(buffer(1), sentinel, region_bytes));
                ASSERT_NO_FATAL_FAILURE(fill(buffer(2), sentinel, region_bytes));
                if (prepared) {
                    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, source, wire, write, opts));
                    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, dest, wire, read, opts));
                } else {
                    ASSERT_EQ(createRequest(NIXL_WRITE, source, wire, write, opts), NIXL_SUCCESS);
                    ASSERT_EQ(createRequest(NIXL_READ, dest, wire, read, opts), NIXL_SUCCESS);
                }
                ASSERT_EQ(waitFor(write, agent_->postXferReq(write)), NIXL_SUCCESS);
                expectFrame(0);
                if (pairs == 2) {
                    expectFrame(pair_bytes);
                }
                ASSERT_EQ(waitFor(read, agent_->postXferReq(read)), NIXL_SUCCESS);
                expectBytes(2, guard_bytes, pair_bytes, 17);
                expectBytes(2, guard_bytes + pair_bytes, pair_bytes, pairs == 2 ? 23 : sentinel);

                if (pairs == 2) {
                    for (size_t i = 0; i < pairs; ++i) {
                        nixl_xfer_dlist_t one_wire(VRAM_SEG);
                        nixl_xfer_dlist_t one_dest(VRAM_SEG);
                        one_wire.addDesc(wire[i]);
                        one_dest.addDesc(dest[i]);
                        nixlXferReqH *single = nullptr;
                        ASSERT_EQ(createRequest(NIXL_READ, one_dest, one_wire, single, opts),
                                  NIXL_SUCCESS);
                        ASSERT_NO_FATAL_FAILURE(
                            fill(buffer(2) + i * pair_bytes, sentinel, pair_bytes));
                        ASSERT_EQ(waitFor(single, agent_->postXferReq(single)), NIXL_SUCCESS);
                        expectBytes(2, guard_bytes + i * pair_bytes, pair_bytes, i == 0 ? 17 : 23);
                        ASSERT_NO_FATAL_FAILURE(release(single));
                    }

                    ASSERT_NO_FATAL_FAILURE(fill(buffer(1), 0, 1));
                    ASSERT_NO_FATAL_FAILURE(fill(buffer(2), sentinel, region_bytes));
                    EXPECT_EQ(waitFor(read, agent_->postXferReq(read)), NIXL_ERR_BACKEND);
                    expectBytes(2, guard_bytes, pair_bytes, sentinel);
                    expectBytes(2, guard_bytes + pair_bytes, pair_bytes, 23);
                }
                expectGuards(1);
                expectGuards(2);
                ASSERT_NO_FATAL_FAILURE(release(read));
                ASSERT_NO_FATAL_FAILURE(release(write));
            }
        }
    }

    TEST_F(nvcompAgentTest, RefusesReadBeforeWritingAndAllowsRepost) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        nixlXferReqH *write = nullptr;
        ASSERT_EQ(createRequest(NIXL_WRITE, descriptors(0), descriptors(1), write, hints_),
                  NIXL_SUCCESS);
        ASSERT_EQ(waitFor(write, agent_->postXferReq(write)), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(release(write));

        // These prepared pairs own words until polled. Their short extents fail
        // after the asynchronous header reads, without launching decompression.
        nixl_xfer_dlist_t short_sources(VRAM_SEG);
        nixl_xfer_dlist_t short_outputs(VRAM_SEG);
        constexpr size_t header_bytes = 32;
        constexpr size_t word_count = 4096;
        for (size_t i = 0; i < word_count - 1; ++i) {
            short_sources.addDesc(
                nixlBasicDesc{reinterpret_cast<uintptr_t>(buffer(1)), header_bytes, device_});
            short_outputs.addDesc(nixlBasicDesc{
                reinterpret_cast<uintptr_t>(buffer(0) + i * header_bytes), header_bytes, device_});
        }
        nixlXferReqH *batch = nullptr;
        ASSERT_EQ(createRequest(NIXL_READ, short_outputs, short_sources, batch, hints_),
                  NIXL_SUCCESS);
        ASSERT_EQ(agent_->postXferReq(batch), NIXL_IN_PROG);

        auto accepted_dest = descriptors(2);
        auto refused_dest = descriptors(2);
        refused_dest[0].addr += pair_bytes;
        nixlXferReqH *accepted = nullptr;
        nixlXferReqH *refused = nullptr;
        ASSERT_EQ(createRequest(NIXL_READ, accepted_dest, descriptors(1), accepted, hints_),
                  NIXL_SUCCESS);
        auto refused_opts = hints_;
        refused_opts.trackFlags = NIXL_XFER_TRACK_ERRORS;
        ASSERT_EQ(createRequest(NIXL_READ, refused_dest, descriptors(1), refused, refused_opts),
                  NIXL_SUCCESS);
        ASSERT_EQ(agent_->postXferReq(accepted), NIXL_IN_PROG);
        EXPECT_EQ(agent_->postXferReq(refused), NIXL_ERR_NOT_ALLOWED);
        EXPECT_EQ(agent_->getXferStatus(refused), NIXL_ERR_NOT_ALLOWED);
        nixl_xfer_entry_events_t events;
        EXPECT_EQ(agent_->getXferStatus(refused, events), NIXL_ERR_NOT_ALLOWED);
        EXPECT_TRUE(events.empty());
        expectBytes(2, guard_bytes + pair_bytes, pair_bytes, sentinel);

        ASSERT_EQ(waitFor(accepted, NIXL_IN_PROG), NIXL_SUCCESS);
        ASSERT_EQ(waitFor(refused, agent_->postXferReq(refused)), NIXL_SUCCESS);
        expectBytes(2, guard_bytes, region_bytes, 17);
        EXPECT_EQ(waitFor(batch, NIXL_IN_PROG), NIXL_ERR_BACKEND);
    }

    TEST_F(nvcompAgentTest, CannotPrepareWithAnUnregisteredOperand) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        nixl_reg_dlist_t missing(VRAM_SEG);
        missing.addDesc(registration(1));
        ASSERT_EQ(agent_->deregisterMem(missing, &hints_), NIXL_SUCCESS);

        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            nixlXferReqH *request = nullptr;
            EXPECT_EQ(
                createRequest(
                    op, descriptors(op == NIXL_WRITE ? 0 : 2), descriptors(1), request, hints_),
                NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(request, nullptr);
        }
        expectBytes(1, guard_bytes, region_bytes, sentinel);
        expectBytes(2, guard_bytes, region_bytes, sentinel);
    }

    TEST_F(nvcompAgentTest, WriteFailureDoesNotBlockSiblingAndBatchCanRepost) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());

        // Force first-phase growth on the first descriptor only.
        std::vector<uint8_t> incompressible(pair_bytes);
        std::mt19937 random(8272);
        std::ranges::generate(incompressible, [&] { return static_cast<uint8_t>(random()); });
        ASSERT_EQ(cudaMemcpyAsync(buffer(0),
                                  incompressible.data(),
                                  incompressible.size(),
                                  cudaMemcpyHostToDevice,
                                  stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

        auto opts = hints_;
        opts.customParam = codec_blob;
        opts.skipDescMerge = true;
        constexpr nixl_xfer_track_flags_t successes = NIXL_XFER_TRACK_SUCCESSES;
        constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
        for (const auto flags : {successes, successes | errors}) {
            SCOPED_TRACE(flags);
            auto tracked = opts;
            tracked.trackFlags = flags;
            nixlXferReqH *declined = nullptr;
            ASSERT_EQ(createRequest(NIXL_WRITE, descriptors(0), descriptors(1), declined, tracked),
                      NIXL_SUCCESS);
            ASSERT_EQ(agent_->postXferReq(declined), NIXL_IN_PROG);
            nixl_xfer_entry_events_t events;
            ASSERT_EQ(waitForEvents(declined, events), NIXL_ERR_NOT_SUPPORTED);
            EXPECT_EQ(agent_->getXferStatus(declined, events), NIXL_ERR_NOT_SUPPORTED);
            ASSERT_EQ(events.size(), flags & errors ? 1u : 0u);
            if (flags & errors) {
                EXPECT_EQ(events.front().index, 0u);
                EXPECT_EQ(events.front().status, NIXL_ERR_NOT_SUPPORTED);
            }
            ASSERT_NO_FATAL_FAILURE(release(declined));
        }

        nixlXferReqH *batch = nullptr;
        ASSERT_NO_FATAL_FAILURE(
            makeRequest(NIXL_WRITE, descriptors(0, 2), descriptors(1, 2), batch, opts));
        ASSERT_EQ(agent_->postXferReq(batch), NIXL_IN_PROG);
        ASSERT_EQ(waitFor(batch, NIXL_IN_PROG), NIXL_ERR_NOT_SUPPORTED);

        nixlXferReqH *sibling = nullptr;
        ASSERT_EQ(
            createRequest(NIXL_READ, descriptors(2, 1, 1), descriptors(1, 1, 1), sibling, opts),
            NIXL_SUCCESS);
        ASSERT_EQ(waitFor(sibling, agent_->postXferReq(sibling)), NIXL_SUCCESS);
        expectBytes(2, guard_bytes, pair_bytes, sentinel);
        expectBytes(2, guard_bytes + pair_bytes, pair_bytes, 23);
        ASSERT_NO_FATAL_FAILURE(release(sibling));

        ASSERT_NO_FATAL_FAILURE(fill(buffer(0), 17, pair_bytes));
        ASSERT_NO_FATAL_FAILURE(fill(buffer(1), sentinel, region_bytes));
        ASSERT_EQ(waitFor(batch, agent_->postXferReq(batch)), NIXL_SUCCESS);
        nixlXferReqH *read = nullptr;
        ASSERT_NO_FATAL_FAILURE(
            makeRequest(NIXL_READ, descriptors(2, 2), descriptors(1, 2), read, opts));
        ASSERT_EQ(waitFor(read, agent_->postXferReq(read)), NIXL_SUCCESS);
        expectBytes(2, guard_bytes, pair_bytes, 17);
        expectBytes(2, guard_bytes + pair_bytes, pair_bytes, 23);
        expectGuards(1);
        expectGuards(2);
    }

    void
    nvcompAgentTest::checkConcurrentTransfers(const std::string &stream_value,
                                              cudaStream_t backend_stream) {
        nixlAgentConfig config{};
        config.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        agent_ = std::make_unique<nixlAgent>(self, config);
        ASSERT_NO_FATAL_FAILURE(createBackend(stream_value));
        ASSERT_NO_FATAL_FAILURE(makeBuffers());

        std::array<nixl_opt_args_t, 2> opts{hints_, hints_};
        opts[0].customParam = codec_blob;
        opts[1].customParam = "data_type=FLOAT16\n";
        std::array<nixlXferReqH *, 2> writes{};
        std::array<nixlXferReqH *, 2> reads{};
        for (size_t slot = 0; slot < opts.size(); ++slot) {
            const auto source = descriptors(0, 1, slot);
            const auto read_wire = descriptors(1, 1, slot);
            const auto decoded = descriptors(2, 1, slot);

            // Seed immutable inputs and warm each direction/type before gating.
            nixlXferReqH *seed = nullptr;
            ASSERT_EQ(createRequest(NIXL_WRITE, source, read_wire, seed, opts[slot]), NIXL_SUCCESS);
            ASSERT_EQ(waitFor(seed, agent_->postXferReq(seed)), NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(seed));
            ASSERT_EQ(createRequest(NIXL_READ, decoded, read_wire, seed, opts[slot]), NIXL_SUCCESS);
            ASSERT_EQ(waitFor(seed, agent_->postXferReq(seed)), NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(seed));

            ASSERT_EQ(createRequest(
                          NIXL_WRITE, source, descriptors(3, 1, slot), writes[slot], opts[slot]),
                      NIXL_SUCCESS);
            ASSERT_EQ(createRequest(NIXL_READ, decoded, read_wire, reads[slot], opts[slot]),
                      NIXL_SUCCESS);
        }
        // fill() synchronizes the nonblocking fixture stream before either worker posts.
        ASSERT_NO_FATAL_FAILURE(fill(buffer(2), sentinel, region_bytes));

        streamGate gate(backend_stream);
        ASSERT_EQ(gate.enqueue(), cudaSuccess);
        const auto post = [&](size_t slot) {
            EXPECT_EQ(cudaSetDevice(static_cast<int>(device_)), cudaSuccess);
            return std::array{agent_->postXferReq(writes[slot]),
                              agent_->postXferReq(reads[slot]),
                              agent_->getXferStatus(writes[slot]),
                              agent_->getXferStatus(reads[slot])};
        };
        auto first = std::async(std::launch::async, post, 0);
        auto second = std::async(std::launch::async, post, 1);
        const std::array pending{NIXL_IN_PROG, NIXL_IN_PROG, NIXL_IN_PROG, NIXL_IN_PROG};
        EXPECT_EQ(first.get(), pending);
        EXPECT_EQ(second.get(), pending);
        EXPECT_TRUE(gate.closed());
        gate.open();

        const auto progress = [&](size_t slot) {
            EXPECT_EQ(cudaSetDevice(static_cast<int>(device_)), cudaSuccess);
            return std::array{waitFor(writes[slot], NIXL_IN_PROG),
                              waitFor(reads[slot], NIXL_IN_PROG)};
        };
        auto finish_first = std::async(std::launch::async, progress, 0);
        auto finish_second = std::async(std::launch::async, progress, 1);
        const std::array complete{NIXL_SUCCESS, NIXL_SUCCESS};
        ASSERT_EQ(finish_first.get(), complete);
        ASSERT_EQ(finish_second.get(), complete);

        for (size_t slot = 0; slot < opts.size(); ++slot) {
            const auto value = slot == 0 ? 17 : 23;
            expectBytes(2, guard_bytes + slot * pair_bytes, pair_bytes, value);
            ASSERT_NO_FATAL_FAILURE(fill(buffer(2) + slot * pair_bytes, sentinel, pair_bytes));
            nixlXferReqH *request = nullptr;
            ASSERT_EQ(createRequest(NIXL_READ,
                                    descriptors(2, 1, slot),
                                    descriptors(3, 1, slot),
                                    request,
                                    opts[slot]),
                      NIXL_SUCCESS);
            ASSERT_EQ(waitFor(request, agent_->postXferReq(request)), NIXL_SUCCESS);
            expectBytes(2, guard_bytes + slot * pair_bytes, pair_bytes, value);
        }
        expectGuards(1);
        expectGuards(2);
        expectGuards(3);
    }

    TEST_F(nvcompAgentTest, OverlapsMixedTypeReadsAndWritesFromDifferentThreads) {
        ASSERT_NO_FATAL_FAILURE(checkConcurrentTransfers(streamValue(), stream_));
    }

    TEST_F(nvcompAgentTest, OverlapsMixedTypeTransfersOnDecimalZero) {
        ASSERT_NO_FATAL_FAILURE(checkConcurrentTransfers("0", cudaStreamLegacy));
    }

    TEST(NvcompFrameInput, AcceptsExactCapacityAndRejectsEmptyOrOversizedInput) {
        constexpr std::array<uint8_t, 4> encoded{1, 2, 3, 4};
        std::array<uint8_t, 3> wire{};
        for (const size_t bytes : {0U, 2U, 3U, 4U}) {
            SCOPED_TRACE(bytes);
            const std::unique_ptr<std::FILE, decltype(close_file)> input(std::tmpfile(),
                                                                         close_file);
            ASSERT_NE(input, nullptr);
            ASSERT_EQ(std::fwrite(encoded.data(), 1, bytes, input.get()), bytes);
            ASSERT_EQ(std::fseek(input.get(), 0, SEEK_SET), 0);
            const bool expected = bytes != 0 && bytes <= wire.size();
            EXPECT_EQ(readFrame(input.get(), wire), expected);
            if (expected) {
                EXPECT_TRUE(std::ranges::equal(std::span{encoded}.first(bytes),
                                               std::span{wire}.first(bytes)));
            }
        }
    }

    TEST_F(nvcompAgentTest, FreshProcessDecodesOnlyTheFrameAndCodecOptions) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        const auto plain = framePlainData(pair_bytes);
        ASSERT_EQ(
            cudaMemcpyAsync(buffer(0), plain.data(), plain.size(), cudaMemcpyHostToDevice, stream_),
            cudaSuccess);
        auto opts = hints_;
        opts.customParam = codec_blob;
        nixlXferReqH *write = nullptr;
        ASSERT_EQ(createRequest(NIXL_WRITE, descriptors(0), descriptors(1), write, opts),
                  NIXL_SUCCESS);
        ASSERT_EQ(waitFor(write, agent_->postXferReq(write)), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(release(write));

        std::vector<uint8_t> wire(plain.size());
        ASSERT_EQ(
            cudaMemcpyAsync(wire.data(), buffer(1), wire.size(), cudaMemcpyDeviceToHost, stream_),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        const auto first = readPhase(wire, 0, plain.size());
        ASSERT_TRUE(first);
        ASSERT_LT(first->plainBytes, plain.size());
        const size_t tail_start = (first->end + 15) / 16 * 16;
        const auto tail = readPhase(wire, tail_start, plain.size() - first->plainBytes);
        ASSERT_TRUE(tail);
        ASSERT_EQ(first->plainBytes + tail->plainBytes, plain.size());
        ASSERT_LT(tail->end, plain.size());

        const std::unique_ptr<std::FILE, decltype(close_file)> input(std::tmpfile(), close_file);
        ASSERT_NE(input, nullptr);
        ASSERT_EQ(std::fwrite(wire.data(), 1, tail->end, input.get()), tail->end);
        ASSERT_EQ(std::fflush(input.get()), 0);
        ASSERT_EQ(std::fseek(input.get(), 0, SEEK_SET), 0);

        posix_spawn_file_actions_t actions;
        ASSERT_EQ(posix_spawn_file_actions_init(&actions), 0);
        const auto destroy_actions = [](posix_spawn_file_actions_t *value) {
            posix_spawn_file_actions_destroy(value);
        };
        const std::unique_ptr<posix_spawn_file_actions_t, decltype(destroy_actions)> owned_actions(
            &actions, destroy_actions);
        ASSERT_EQ(posix_spawn_file_actions_adddup2(&actions, fileno(input.get()), STDIN_FILENO), 0);
        std::array args{std::string("nvcomp_agent_test"),
                        std::string("--consume-frame"),
                        std::to_string(plain.size()),
                        opts.customParam};
        std::array<char *, 5> argv{
            args[0].data(), args[1].data(), args[2].data(), args[3].data(), nullptr};
        std::vector<std::string> vars;
        for (char **entry = environ; *entry != nullptr; ++entry) {
            const std::string_view var(*entry);
            if (!var.starts_with("GTEST_") && !var.starts_with("XML_OUTPUT_FILE=") &&
                !var.starts_with("TEST_PREMATURE_EXIT_FILE=")) {
                vars.emplace_back(var);
            }
        }
        std::vector<char *> envp;
        for (auto &var : vars) {
            envp.push_back(var.data());
        }
        envp.push_back(nullptr);

        pid_t child{};
        ASSERT_EQ(
            posix_spawn(&child, "/proc/self/exe", &actions, nullptr, argv.data(), envp.data()), 0);
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(child, &status, 0);
        } while (waited == -1 && errno == EINTR);
        ASSERT_EQ(waited, child);
        ASSERT_TRUE(WIFEXITED(status));
        ASSERT_EQ(WEXITSTATUS(status), EXIT_SUCCESS);

        expectGuards(1);
    }

    TEST_F(nvcompAgentTest, ReportsEachEncodedPairWithoutTelemetry) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());

        auto opts = hints_;
        opts.customParam = codec_blob;
        opts.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
        const auto src = descriptors(0, 2);
        const auto dst = descriptors(1, 2);
        std::vector<uint8_t> plain(pair_bytes);
        std::vector<uint8_t> wire(region_bytes);
        for (const bool prepared : {false, true}) {
            SCOPED_TRACE(prepared);
            nixlXferReqH *write = nullptr;
            if (prepared) {
                ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, src, dst, write, opts));
            } else {
                ASSERT_EQ(createRequest(NIXL_WRITE, src, dst, write, opts), NIXL_SUCCESS);
            }

            size_t previous_second_size = 0;
            for (const unsigned int mask : {15u, 63u}) {
                SCOPED_TRACE(mask);
                std::mt19937 random(42);
                std::ranges::generate(plain, [&] { return static_cast<uint8_t>(random() & mask); });
                ASSERT_EQ(cudaMemcpyAsync(buffer(0) + pair_bytes,
                                          plain.data(),
                                          plain.size(),
                                          cudaMemcpyHostToDevice,
                                          stream_),
                          cudaSuccess);
                ASSERT_NO_FATAL_FAILURE(fill(buffer(1), sentinel, region_bytes));

                ASSERT_EQ(agent_->postXferReq(write), NIXL_IN_PROG);
                nixl_xfer_entry_events_t events;
                ASSERT_EQ(waitForEvents(write, events), NIXL_SUCCESS);
                ASSERT_EQ(events.size(), 2u);
                ASSERT_EQ(cudaMemcpy(wire.data(), buffer(1), wire.size(), cudaMemcpyDeviceToHost),
                          cudaSuccess);

                std::array<size_t, 2> sizes{};
                for (const auto &event : events) {
                    ASSERT_LT(event.index, sizes.size());
                    EXPECT_EQ(event.status, NIXL_SUCCESS);
                    EXPECT_EQ(sizes[event.index], 0u);
                    const auto *compression =
                        std::get_if<xferEntryEventDataCompression>(&event.data);
                    ASSERT_NE(compression, nullptr);
                    const auto frame =
                        std::span{wire}.subspan(event.index * pair_bytes, pair_bytes);
                    const auto first = readPhase(frame, 0, pair_bytes);
                    ASSERT_TRUE(first);
                    ASSERT_LT(first->plainBytes, pair_bytes);
                    const size_t tail_start = (first->end + 15) / 16 * 16;
                    const auto tail = readPhase(frame, tail_start, pair_bytes - first->plainBytes);
                    ASSERT_TRUE(tail);
                    ASSERT_EQ(first->plainBytes + tail->plainBytes, pair_bytes);
                    EXPECT_EQ(compression->compressedSize, tail->end);
                    EXPECT_LT(compression->compressedSize, pair_bytes);
                    sizes[event.index] = compression->compressedSize;
                }
                EXPECT_NE(sizes[0], sizes[1]);
                EXPECT_GT(sizes[1], previous_second_size);
                previous_second_size = sizes[1];
                nixl_xfer_telem_t telemetry{};
                EXPECT_EQ(agent_->getXferTelemetry(write, telemetry), NIXL_ERR_NO_TELEMETRY);
                EXPECT_EQ(agent_->getXferStatus(write, events), NIXL_SUCCESS);
                EXPECT_EQ(events.size(), 2u);
            }
            // Leave the last successful execution's results unread, then reject a repost.
            ASSERT_EQ(waitFor(write, agent_->postXferReq(write)), NIXL_SUCCESS);
            nixl_opt_args_t invalid_post;
            invalid_post.customParam = codec_blob;
            ASSERT_EQ(agent_->postXferReq(write, &invalid_post), NIXL_ERR_INVALID_PARAM);
            nixl_xfer_entry_events_t events;
            EXPECT_EQ(agent_->getXferStatus(write, events), NIXL_ERR_INVALID_PARAM);
            EXPECT_TRUE(events.empty());
            ASSERT_NO_FATAL_FAILURE(release(write));
        }
    }

    TEST_F(nvcompAgentTest, ReportsCorruptReadWhileSiblingIsPending) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());

        auto opts = hints_;
        opts.customParam = codec_blob;
        const auto wire = descriptors(1, 2);
        nixlXferReqH *write = nullptr;
        ASSERT_EQ(createRequest(NIXL_WRITE, descriptors(0, 2), wire, write, opts), NIXL_SUCCESS);
        ASSERT_EQ(waitFor(write, agent_->postXferReq(write)), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(release(write));
        ASSERT_NO_FATAL_FAILURE(fill(buffer(1), 0, 1));

        constexpr nixl_xfer_track_flags_t successes = NIXL_XFER_TRACK_SUCCESSES;
        constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
        for (const auto flags : {successes, errors, successes | errors}) {
            SCOPED_TRACE(flags);
            ASSERT_NO_FATAL_FAILURE(fill(buffer(2), sentinel, region_bytes));
            opts.trackFlags = flags;
            nixlXferReqH *read = nullptr;
            ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_READ, descriptors(2, 2), wire, read, opts));
            ASSERT_EQ(agent_->postXferReq(read), NIXL_IN_PROG);
            // Both header reads are ready. This poll retires the corrupt pair and starts
            // table validation for the valid pair, which still cannot be complete.
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            nixl_xfer_entry_events_t events{{7, NIXL_SUCCESS}};
            ASSERT_EQ(agent_->getXferStatus(read, events), NIXL_IN_PROG_WITH_ERR);
            ASSERT_EQ(events.size(), flags & errors ? 2u : 1u);
            EXPECT_EQ(events.front().index, 7u);
            EXPECT_EQ(events.front().status, NIXL_SUCCESS);
            if (flags & errors) {
                EXPECT_EQ(events.back().index, 0u);
                EXPECT_EQ(events.back().status, NIXL_ERR_BACKEND);
                EXPECT_TRUE(std::holds_alternative<std::monostate>(events.back().data));
            }

            events.clear();
            ASSERT_EQ(waitForEvents(read, events), NIXL_ERR_BACKEND);
            ASSERT_EQ(events.size(), flags & successes ? 1u : 0u);
            if (flags & successes) {
                EXPECT_EQ(events.front().index, 1u);
                EXPECT_EQ(events.front().status, NIXL_SUCCESS);
                EXPECT_TRUE(std::holds_alternative<std::monostate>(events.front().data));
            }
            EXPECT_EQ(agent_->getXferStatus(read, events), NIXL_ERR_BACKEND);
            EXPECT_EQ(events.size(), flags & successes ? 1u : 0u);

            ASSERT_NO_FATAL_FAILURE(release(read));
            expectBytes(2, guard_bytes, pair_bytes, sentinel);
            expectBytes(2, guard_bytes + pair_bytes, pair_bytes, 23);
        }
    }

    TEST_F(nvcompAgentTest, ReportsInlineDeclineOnFirstIndexedPoll) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        auto opts = hints_;
        opts.customParam = codec_blob;

        auto src = descriptors(0);
        auto dst = descriptors(1);
        src[0].len = dst[0].len = 16;
        constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
        constexpr nixl_xfer_track_flags_t successes = NIXL_XFER_TRACK_SUCCESSES;
        for (const auto flags : {errors, successes}) {
            SCOPED_TRACE(flags);
            opts.trackFlags = flags;
            nixlXferReqH *write = nullptr;
            ASSERT_EQ(createRequest(NIXL_WRITE, src, dst, write, opts), NIXL_SUCCESS);
            nixl_xfer_entry_events_t events;
            EXPECT_EQ(agent_->postXferReq(write),
                      flags == errors ? NIXL_IN_PROG : NIXL_ERR_NOT_SUPPORTED);
            EXPECT_EQ(agent_->getXferStatus(write, events), NIXL_ERR_NOT_SUPPORTED);
            EXPECT_EQ(agent_->getXferStatus(write, events), NIXL_ERR_NOT_SUPPORTED);
            ASSERT_EQ(events.size(), flags == errors ? 1u : 0u);
            if (flags == errors) {
                EXPECT_EQ(events.front().index, 0u);
                EXPECT_EQ(events.front().status, NIXL_ERR_NOT_SUPPORTED);
                EXPECT_TRUE(std::holds_alternative<std::monostate>(events.front().data));
            }
            expectBytes(1, guard_bytes, region_bytes, sentinel);
            ASSERT_NO_FATAL_FAILURE(release(write));
        }
    }

    TEST_F(nvcompAgentTest, ReportsInlineEncodeErrorWhileSiblingIsPending) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        auto opts = hints_;
        opts.customParam = codec_blob;
        opts.trackFlags = NIXL_XFER_TRACK_ERRORS | NIXL_XFER_TRACK_SUCCESSES;
        ASSERT_NO_FATAL_FAILURE(warmUp(NIXL_WRITE, opts));

        auto src = descriptors(0, 2);
        auto dst = descriptors(1, 2);
        src[0].len = dst[0].len = 16;
        nixlXferReqH *write = nullptr;
        ASSERT_EQ(createRequest(NIXL_WRITE, src, dst, write, opts), NIXL_SUCCESS);

        streamGate gate(stream_);
        ASSERT_EQ(gate.enqueue(), cudaSuccess);
        ASSERT_EQ(agent_->postXferReq(write), NIXL_IN_PROG);
        nixl_xfer_entry_events_t events;
        ASSERT_EQ(agent_->getXferStatus(write, events), NIXL_IN_PROG_WITH_ERR);
        ASSERT_TRUE(gate.closed());
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events.front().index, 0u);
        EXPECT_EQ(events.front().status, NIXL_ERR_NOT_SUPPORTED);
        EXPECT_TRUE(std::holds_alternative<std::monostate>(events.front().data));
        EXPECT_EQ(agent_->getXferStatus(write, events), NIXL_IN_PROG_WITH_ERR);
        EXPECT_EQ(events.size(), 1u);
        gate.open();

        ASSERT_EQ(waitForEvents(write, events), NIXL_ERR_NOT_SUPPORTED);
        ASSERT_EQ(events.size(), 2u);
        EXPECT_EQ(events.back().index, 1u);
        EXPECT_EQ(events.back().status, NIXL_SUCCESS);
        EXPECT_TRUE(std::holds_alternative<xferEntryEventDataCompression>(events.back().data));
        EXPECT_EQ(agent_->getXferStatus(write, events), NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(events.size(), 2u);
        ASSERT_NO_FATAL_FAILURE(release(write));
    }

    TEST_F(nvcompAgentTest, HeldBorrowedStreamKeepsBothDirectionsInProgress) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            ASSERT_NO_FATAL_FAILURE(warmUp(op, hints_));
            nixlXferReqH *request = nullptr;
            ASSERT_EQ(
                createRequest(
                    op, descriptors(op == NIXL_WRITE ? 0 : 2), descriptors(1), request, hints_),
                NIXL_SUCCESS);

            streamGate gate(stream_);
            ASSERT_EQ(gate.enqueue(), cudaSuccess);
            ASSERT_EQ(agent_->postXferReq(request), NIXL_IN_PROG);
            EXPECT_TRUE(gate.closed());
            EXPECT_EQ(agent_->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_TRUE(gate.closed());
            EXPECT_EQ(agent_->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            EXPECT_TRUE(gate.closed());
            gate.open();

            ASSERT_EQ(waitFor(request, NIXL_IN_PROG), NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(request));
        }

        expectBytes(2, guard_bytes, pair_bytes, 17);
        expectGuards(1);
        expectGuards(2);
        agent_.reset();
        unsigned int flags = 0;
        ASSERT_EQ(cudaStreamGetFlags(stream_, &flags), cudaSuccess);
        EXPECT_EQ(flags, cudaStreamNonBlocking);
        ASSERT_EQ(cudaMemsetAsync(buffer(2), 4, pair_bytes, stream_), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        expectBytes(2, guard_bytes, pair_bytes, 4);
    }

    TEST_F(nvcompAgentTest, PostAndPollReturnWhileKernelIsRunning) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        // Load the timer kernel before measuring either direction.
        ASSERT_EQ(enqueueDelay(stream_, 0), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        cudaEvent_t marker = nullptr;
        ASSERT_EQ(cudaEventCreateWithFlags(&marker, cudaEventDisableTiming), cudaSuccess);
        const auto destroy = [](auto *event) { EXPECT_EQ(cudaEventDestroy(event), cudaSuccess); };
        const std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(destroy)> owned(marker,
                                                                                           destroy);

        auto opts = hints_;
        opts.customParam = "data_type=FLOAT16\n";
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            ASSERT_NO_FATAL_FAILURE(warmUp(op, opts));
            nixlXferReqH *request = nullptr;
            ASSERT_EQ(createRequest(
                          op, descriptors(op == NIXL_WRITE ? 0 : 2), descriptors(1), request, opts),
                      NIXL_SUCCESS);
            ASSERT_EQ(enqueueDelay(stream_, 1400), cudaSuccess);
            ASSERT_EQ(cudaEventRecord(marker, stream_), cudaSuccess);
            ASSERT_EQ(cudaEventQuery(marker), cudaErrorNotReady);
            EXPECT_EQ(agent_->postXferReq(request), NIXL_IN_PROG);
            EXPECT_EQ(cudaEventQuery(marker), cudaErrorNotReady);
            EXPECT_EQ(agent_->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(cudaEventQuery(marker), cudaErrorNotReady);
            ASSERT_EQ(cudaEventSynchronize(marker), cudaSuccess);
            ASSERT_EQ(waitFor(request, agent_->getXferStatus(request)), NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(request));
        }
        expectBytes(2, guard_bytes, pair_bytes, 17);
        expectGuards(1);
        expectGuards(2);
    }

    TEST_F(nvcompAgentTest, ActiveTransferSurvivesDeregistrationWithBuffersKeptAlive) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        ASSERT_NO_FATAL_FAILURE(warmUp(NIXL_WRITE, hints_));
        nixlXferReqH *write = nullptr;
        ASSERT_EQ(createRequest(NIXL_WRITE, descriptors(0), descriptors(1), write, hints_),
                  NIXL_SUCCESS);

        streamGate gate(stream_);
        ASSERT_EQ(gate.enqueue(), cudaSuccess);
        ASSERT_EQ(agent_->postXferReq(write), NIXL_IN_PROG);
        nixl_reg_dlist_t source(VRAM_SEG);
        source.addDesc(registration(0));
        const auto deregistration_status = agent_->deregisterMem(source, &hints_);
        EXPECT_TRUE(gate.closed());
        gate.open();
        ASSERT_EQ(waitFor(write, NIXL_IN_PROG), NIXL_SUCCESS);
        if (deregistration_status != NIXL_SUCCESS) {
            ASSERT_EQ(agent_->deregisterMem(source, &hints_), NIXL_SUCCESS);
        }
        ASSERT_NO_FATAL_FAILURE(release(write));

        nixlXferReqH *read = nullptr;
        ASSERT_EQ(createRequest(NIXL_READ, descriptors(2), descriptors(1), read, hints_),
                  NIXL_SUCCESS);
        ASSERT_EQ(waitFor(read, agent_->postXferReq(read)), NIXL_SUCCESS);
        expectBytes(2, guard_bytes, pair_bytes, 17);
        expectGuards(1);
        expectGuards(2);
    }

    TEST_F(nvcompAgentTest, RejectsUnhintedRequestsWithOnlyNvcomp) {
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        const auto local = descriptors(0);
        const auto remote = descriptors(1);
        const nixl_opt_args_t unhinted{};
        nixlXferReqH *request = nullptr;
        EXPECT_EQ(createRequest(NIXL_WRITE, local, remote, request, unhinted), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(request, nullptr);
        ASSERT_NO_FATAL_FAILURE(
            makeRequest(NIXL_WRITE, local, remote, request, unhinted, NIXL_ERR_INVALID_PARAM));
        EXPECT_EQ(request, nullptr);
    }

    TEST_F(nvcompAgentTest, UnhintedRequestsSelectUcxAndExplicitHintsSelectNvcomp) {
        std::vector<nixl_backend_t> plugins;
        ASSERT_EQ(agent_->getAvailPlugins(plugins), NIXL_SUCCESS);
        if (std::find(plugins.begin(), plugins.end(), "UCX") == plugins.end()) {
            GTEST_SKIP() << "The routing test requires the UCX plugin";
        }
        ASSERT_NO_FATAL_FAILURE(createBackend());
        ASSERT_NO_FATAL_FAILURE(makeBuffers());
        nixlBackendH *ucx = nullptr;
        ASSERT_EQ(agent_->createBackend("UCX", {}, ucx), NIXL_SUCCESS);
        nixl_opt_args_t transport{};
        transport.backends = {ucx};
        ASSERT_NO_FATAL_FAILURE(registerBuffers(transport));

        const auto local = descriptors(0);
        const auto remote = descriptors(1);
        const nixl_opt_args_t unhinted{};
        for (const bool prepared : {false, true}) {
            SCOPED_TRACE(prepared);
            for (const bool encode : {false, true}) {
                SCOPED_TRACE(encode);
                ASSERT_NO_FATAL_FAILURE(fill(buffer(1), sentinel, pair_bytes));
                const auto &opts = encode ? hints_ : unhinted;
                nixlXferReqH *request = nullptr;
                if (prepared) {
                    ASSERT_NO_FATAL_FAILURE(makeRequest(NIXL_WRITE, local, remote, request, opts));
                } else {
                    ASSERT_EQ(createRequest(NIXL_WRITE, local, remote, request, opts),
                              NIXL_SUCCESS);
                }

                nixlBackendH *selected = nullptr;
                ASSERT_EQ(agent_->queryXferBackend(request, selected), NIXL_SUCCESS);
                EXPECT_EQ(selected, encode ? backend_ : ucx);
                ASSERT_EQ(waitFor(request, agent_->postXferReq(request)), NIXL_SUCCESS);
                if (encode) {
                    expectFrame(0);
                } else {
                    expectBytes(1, guard_bytes, pair_bytes, 17);
                }
                ASSERT_NO_FATAL_FAILURE(release(request));
            }
        }
    }

    class nvcompFrameConsumer : public nvcompAgentTest {
    public:
        nvcompFrameConsumer(size_t bytes, std::string codec_params)
            : bytes_(bytes),
              codecParams_(std::move(codec_params)) {}

    private:
        void
        TestBody() override {
            std::vector<uint8_t> wire(bytes_, sentinel);
            ASSERT_TRUE(readFrame(stdin, wire)) << "invalid encoded input length or read error";
            ASSERT_NO_FATAL_FAILURE(createBackend());
            ASSERT_NO_FATAL_FAILURE(allocateBuffers(2, bytes_));
            ASSERT_NO_FATAL_FAILURE(registerBuffers(hints_));
            ASSERT_EQ(cudaMemcpyAsync(
                          buffer(0), wire.data(), wire.size(), cudaMemcpyHostToDevice, stream_),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

            nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
            local.addDesc(registration(1));
            remote.addDesc(registration(0));
            auto opts = hints_;
            opts.customParam = codecParams_;
            nixlXferReqH *request = nullptr;
            ASSERT_EQ(createRequest(NIXL_READ, local, remote, request, opts), NIXL_SUCCESS);
            ASSERT_EQ(waitFor(request, agent_->postXferReq(request)), NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(request));

            std::vector<uint8_t> decoded(bytes_);
            ASSERT_EQ(cudaMemcpy(decoded.data(), buffer(1), decoded.size(), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(decoded, framePlainData(bytes_));
            expectGuards(1);
        }

        size_t bytes_;
        std::string codecParams_;
    };

    int
    runFrameConsumer(char *program, std::string_view capacity, std::string codec_params) {
        size_t bytes = 0;
        const auto [end, error] =
            std::from_chars(capacity.data(), capacity.data() + capacity.size(), bytes);
        if (error != std::errc{} || end != capacity.data() + capacity.size() || bytes == 0 ||
            bytes > std::numeric_limits<size_t>::max() - 2 * guard_bytes) {
            std::fputs("NVCOMP frame consumer: invalid plain length\n", stderr);
            return EXIT_FAILURE;
        }

        constexpr char suite[] = "nvcompFrameConsumer";
        constexpr char name[] = "DecodesFrame";
        testing::RegisterTest(
            suite, name, nullptr, nullptr, __FILE__, __LINE__, [bytes, codec_params] {
                return new nvcompFrameConsumer(bytes, codec_params);
            });
        // Clear the inherited output before GTest installs its report listener.
        testing::GTEST_FLAG(output).clear();
        testing::GTEST_FLAG(filter) = std::string(suite) + "." + name;
        testing::GTEST_FLAG(repeat) = 1;
        int argc = 1;
        std::array<char *, 2> argv{program, nullptr};
        testing::InitGoogleTest(&argc, argv.data());
        const int status = RUN_ALL_TESTS();
        if (status != 0) {
            return status;
        }
        if (testing::UnitTest::GetInstance()->successful_test_count() != 1) {
            std::fputs("NVCOMP frame consumer: test did not pass\n", stderr);
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

} // namespace
} // namespace nixl::nvcomp::test

int
main(int argc, char **argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--consume-frame") {
        if (argc != 4) {
            std::fputs("NVCOMP frame consumer: expected plain length and codec parameters\n",
                       stderr);
            return EXIT_FAILURE;
        }
        return nixl::nvcomp::test::runFrameConsumer(argv[0], argv[2], argv[3]);
    }
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
