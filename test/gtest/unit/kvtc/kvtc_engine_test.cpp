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

// The KVTC plugin through the public nixlAgent API, driven the way the operations runtime drives
// a codec: one loopback transfer per chunk, one descriptor pair of equal length, the plugin
// selected with opts.backends and the request parameters in opts.customParam. WRITE encodes a
// plain chunk into a packed slot; READ decodes a packed slot into a plain chunk.
//
// The kvtc_opt C API is the oracle: for every segment the test expects (a maximal run of rows in
// one plane of one block) it calls kvtc_compress itself on a copy of those rows, with the expected
// calibration and sequence position, and requires the plugin's packed bytes to equal the oracle
// blobs back to back.

#include "nixl.h"
#include "kvtc_test_calibration.h"
#include "../../common.h"

#ifdef HAVE_KVTC_GDS_OPERATIONS_TEST
#include "nixl_operations_agent.h"
#include "storage_header.h"
#include <endian.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

#include <cuda_runtime_api.h>
#include <kvtc_opt.h>
#include <gtest/gtest.h>

namespace nixl::kvtc::test {
namespace {

    constexpr char self[] = "kvtc-unit";
    constexpr char rank[] = "pp000_tp000";
    constexpr size_t block_rows = 8; // T
    constexpr size_t buffer_blocks = 6;
    constexpr uint32_t seq0 = 100;
    constexpr uint8_t sentinel = 0xa5;

    struct engineConfig {
        const char *name;
        uint32_t sinkTokens;
        bool keyPresent; // false: null key calibration (MLA), one plane per block
        size_t groupRows; // smallest divisor of T = 8 that is >= max(S, 1)
    };

    // Both calibrations carry the RoPE table, so positions are observable in K and V segments;
    // they differ in feature_mean, so using the wrong calibration changes the bytes.
    const std::vector<engineConfig> engine_configs{
        {"RopeNoSinks", 0, true, 1},
        {"RopeSinks3", 3, true, 4}, // S does not divide T
        {"NullKeySinks2", 2, false, 2},
    };

    void
    PrintTo(const engineConfig &config, std::ostream *os) {
        *os << config.name;
    }

    calibrationSpec
    keySpec(const engineConfig &config) {
        calibrationSpec spec;
        for (size_t f = 0; f < num_features; ++f) {
            // Zero mean on the rotated features 0-9 keeps the RoPE round trip exact.
            spec.mean[f] = f < 10 ? 0.0f : static_cast<float>(static_cast<int>(f % 5) - 2);
        }
        spec.sinkTokens = config.sinkTokens;
        spec.rope = true;
        spec.input = calibrationSpec::inputKind::mhaKey;
        return spec;
    }

    calibrationSpec
    valueSpec(const engineConfig &config) {
        calibrationSpec spec;
        for (size_t f = 0; f < num_features; ++f) {
            spec.mean[f] = f < 10 ? 0.0f : static_cast<float>(static_cast<int>((f * 3) % 7) - 3);
        }
        spec.sinkTokens = config.sinkTokens;
        spec.rope = true;
        spec.input = config.keyPresent ? calibrationSpec::inputKind::mhaValue :
                                         calibrationSpec::inputKind::mlaLatent;
        return spec;
    }

    bool
    cudaDeviceUnavailable(cudaError_t status, int count) {
        return status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
            (status == cudaSuccess && count == 0);
    }

    // A run of rows in one plane of one block, as the test expects the plugin to see it.
    struct expectedSegment {
        bool key;
        size_t firstRow; // absolute row index from the start of the buffer
        size_t rows;
        uint32_t seq;
        bool sinks;
    };

    struct configDeleter {
        void
        operator()(kvtc_config_t *config) const noexcept {
            kvtc_config_destroy(config);
        }
    };

    struct cublasDeleter {
        void
        operator()(kvtc_cublas_t *handle) const noexcept {
            kvtc_cublas_destroy(handle);
        }
    };

    class kvtcEngineFixture : public testing::Test {
    protected:
        virtual const engineConfig &
        config() const = 0;

        void
        SetUp() override {
            int count = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (cudaDeviceUnavailable(status, count)) {
                GTEST_SKIP() << "KVTC requires a CUDA device";
            }
            ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);

            planes_ = config().keyPresent ? 2 : 1;
            totalRows_ = buffer_blocks * planes_ * block_rows;
            regionBytes_ = totalRows_ * row_bytes;

            ASSERT_NO_FATAL_FAILURE(writeCalibrations());
            ASSERT_NO_FATAL_FAILURE(loadOracle());

            env_.addVar("NIXL_TELEMETRY_ENABLE", "y");
            env_.addVar("NIXL_TELEMETRY_EXPORTER", "NOP");
            nixlAgentConfig agent_config;
            agent_config.captureTelemetry = true;
            agent_ = std::make_unique<nixlAgent>(self, agent_config);
            ASSERT_EQ(agent_->createBackend("KVTC", backendParams(), backend_), NIXL_SUCCESS);
            hints_.backends = {backend_};

            ASSERT_NO_FATAL_FAILURE(makeBuffers());
        }

        void
        TearDown() override {
            if (agent_) {
                for (auto *request : requests_) {
                    waitFor(request);
                    EXPECT_EQ(agent_->releaseXferReq(request), NIXL_SUCCESS);
                }
                requests_.clear();
                agent_.reset();
            }
            for (auto *buffer : {plain_, packed_, decoded_}) {
                if (buffer) {
                    EXPECT_EQ(cudaFree(buffer), cudaSuccess);
                }
            }
            if (stream_) {
                EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            }
            keyConfig_.reset();
            valueConfig_.reset();
            cublas_.reset();
            if (stream_) {
                EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
            }
            if (!dir_.empty()) {
                std::error_code ignored;
                std::filesystem::remove_all(dir_, ignored);
            }
        }

        // ------------------------------------------------------------ setup helpers

        // Parameters of the fixture's backend; layoutParams() adds to them.
        nixl_b_params_t
        backendParams() const {
            nixl_b_params_t params{{"kvtc_config_path", configPath_.string()},
                                   {"rank_id", rank},
                                   {"cuda_device", "0"},
                                   {"block_size", std::to_string(block_rows)}};
            for (const auto &[key, value] : layoutParams()) {
                params.insert_or_assign(key, value);
            }
            return params;
        }

        virtual nixl_b_params_t
        layoutParams() const {
            return {{"kv_layout", "token_major"}};
        }

        // The bytes of plain_ for the token-major model `rows`: the rows themselves.
        virtual std::vector<uint16_t>
        deviceImage(const std::vector<uint16_t> &rows) const {
            return rows;
        }

        void
        writeCalibrations() {
            auto pattern =
                (std::filesystem::temp_directory_path() / "kvtc_engine_test_XXXXXX").string();
            ASSERT_NE(mkdtemp(pattern.data()), nullptr);
            dir_ = pattern;
            writeCalibration(dir_ / "key.tar", keySpec(config()));
            writeCalibration(dir_ / "value.tar", valueSpec(config()));
            configPath_ = dir_ / "kvtc_config.json";
            writeRankConfig(configPath_, config().keyPresent ? "key.tar" : "", "value.tar");
        }

        void
        loadOracle() {
            bool present = true;
            keyConfig_.reset(
                kvtc_config_create_from_json(configPath_.c_str(), rank, true, false, &present));
            ASSERT_EQ(present, config().keyPresent);
            ASSERT_EQ(keyConfig_ != nullptr, config().keyPresent);
            present = true;
            valueConfig_.reset(
                kvtc_config_create_from_json(configPath_.c_str(), rank, false, false, &present));
            ASSERT_TRUE(present);
            ASSERT_NE(valueConfig_, nullptr);
            ASSERT_EQ(kvtc_num_features(valueConfig_.get()), num_features);
            ASSERT_EQ(kvtc_sink_tokens(valueConfig_.get()), config().sinkTokens);
            ASSERT_EQ(kvtc_sum_pca_components(valueConfig_.get()), sum_pca);
            const auto no_sink_copy = [](const auto &source) {
                std::unique_ptr<kvtc_config_t, configDeleter> copy;
                if (source && kvtc_sink_tokens(source.get()) != 0) {
                    copy.reset(kvtc_config_shallow_copy(source.get()));
                    EXPECT_NE(copy, nullptr);
                    if (copy) {
                        EXPECT_EQ(kvtc_config_set_sink_tokens(copy.get(), 0), 0);
                    }
                }
                return copy;
            };
            keyNoSinkConfig_ = no_sink_copy(keyConfig_);
            valueNoSinkConfig_ = no_sink_copy(valueConfig_);
            cublas_.reset(kvtc_cublas_create());
            ASSERT_NE(cublas_, nullptr);
        }

        void
        makeBuffers() {
            for (auto **buffer : {&plain_, &packed_, &decoded_}) {
                void *ptr = nullptr;
                ASSERT_EQ(cudaMalloc(&ptr, regionBytes_), cudaSuccess);
                *buffer = static_cast<std::byte *>(ptr);
                ASSERT_EQ(cudaMemset(ptr, sentinel, regionBytes_), cudaSuccess);
            }
            nixl_reg_dlist_t regions(VRAM_SEG);
            for (auto *buffer : {plain_, packed_, decoded_}) {
                regions.addDesc(nixlBlobDesc{addr(buffer), regionBytes_, 0, {}});
            }
            ASSERT_EQ(agent_->registerMem(regions, &hints_), NIXL_SUCCESS);

            // Host model of the plain buffer: each row drawn for its plane's calibration.
            std::mt19937 random(1234);
            const auto key = keySpec(config());
            const auto value = valueSpec(config());
            host_.resize(totalRows_ * num_features);
            for (size_t r = 0; r < totalRows_; ++r) {
                const auto row = makeRow(isKeyRow(r) ? key : value, random);
                std::copy(row.begin(), row.end(), host_.begin() + r * num_features);
            }
            const auto image = deviceImage(host_);
            ASSERT_EQ(cudaMemcpy(plain_, image.data(), regionBytes_, cudaMemcpyHostToDevice),
                      cudaSuccess);
        }

        // ------------------------------------------------------------ layout model

        static uintptr_t
        addr(const std::byte *ptr) {
            return reinterpret_cast<uintptr_t>(ptr);
        }

        size_t
        groupBytes() const {
            return config().groupRows * row_bytes;
        }

        size_t
        blockBytes() const {
            return planes_ * block_rows * row_bytes;
        }

        bool
        isKeyRow(size_t row) const {
            return planes_ == 2 && row % (2 * block_rows) < block_rows;
        }

        // Rows [first, first + rows) from the buffer start, split at every plane boundary.
        // Position = batch_seq_offset + block * T + row within the plane.
        std::vector<expectedSegment>
        expectedSegments(size_t first, size_t rows, uint32_t seq) const {
            std::vector<expectedSegment> out;
            for (size_t r = first; r < first + rows; ++r) {
                const size_t in_plane = r % block_rows;
                if (out.empty() || in_plane == 0) {
                    const size_t block = r / (planes_ * block_rows);
                    out.push_back({isKeyRow(r),
                                   r,
                                   0,
                                   static_cast<uint32_t>(seq + block * block_rows + in_plane),
                                   config().sinkTokens != 0 &&
                                       seq + block * block_rows + in_plane == 0});
                }
                ++out.back().rows;
            }
            return out;
        }

        // ------------------------------------------------------------ oracle

        const kvtc_config_t *
        calibration(bool key, bool sinks = true) const {
            if (key) {
                return sinks || !keyNoSinkConfig_ ? keyConfig_.get() : keyNoSinkConfig_.get();
            }
            return sinks || !valueNoSinkConfig_ ? valueConfig_.get() :
                                                  valueNoSinkConfig_.get();
        }

        size_t
        blobBytes(bool key, size_t rows, bool sinks = true) const {
            return kvtc_compressed_size_in_bytes(calibration(key, sinks), rows);
        }

        std::vector<uint8_t>
        oracleCompress(bool key, size_t first_row, size_t rows, uint32_t seq) {
            const bool sinks = config().sinkTokens != 0 && seq == 0;
            const auto *selected = calibration(key, sinks);
            const size_t plain_bytes = rows * row_bytes;
            const size_t out_bytes = blobBytes(key, rows, sinks);
            void *input = nullptr;
            void *bounce = nullptr;
            void *output = nullptr;
            std::vector<uint8_t> blob(out_bytes);
            EXPECT_EQ(cudaMalloc(&input, plain_bytes), cudaSuccess);
            EXPECT_EQ(
                cudaMalloc(&bounce,
                           std::max<size_t>(
                               kvtc_compress_bounce_size_in_bytes(selected, rows), 1)),
                cudaSuccess);
            EXPECT_EQ(cudaMalloc(&output, out_bytes), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(input,
                                 host_.data() + first_row * num_features,
                                 plain_bytes,
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            EXPECT_EQ(
                kvtc_compress(selected, input, bounce, output, rows, seq, stream_, cublas_.get()),
                0);
            EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(blob.data(), output, out_bytes, cudaMemcpyDeviceToHost),
                      cudaSuccess);
            cudaFree(input);
            cudaFree(bounce);
            cudaFree(output);
            return blob;
        }

        std::vector<uint16_t>
        oracleDecompress(bool key, const std::vector<uint8_t> &blob, size_t rows, uint32_t seq) {
            const bool sinks = config().sinkTokens != 0 && seq == 0;
            const auto *selected = calibration(key, sinks);
            void *input = nullptr;
            void *bounce = nullptr;
            void *output = nullptr;
            std::vector<uint16_t> plain(rows * num_features);
            EXPECT_EQ(cudaMalloc(&input, blob.size()), cudaSuccess);
            EXPECT_EQ(
                cudaMalloc(&bounce,
                           std::max<size_t>(
                               kvtc_decompress_bounce_size_in_bytes(selected, rows), 1)),
                cudaSuccess);
            EXPECT_EQ(cudaMalloc(&output, rows * row_bytes), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(input, blob.data(), blob.size(), cudaMemcpyHostToDevice),
                      cudaSuccess);
            EXPECT_EQ(
                kvtc_decompress(selected, input, bounce, output, rows, seq, stream_, cublas_.get()),
                0);
            EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(plain.data(), output, rows * row_bytes, cudaMemcpyDeviceToHost),
                      cudaSuccess);
            cudaFree(input);
            cudaFree(bounce);
            cudaFree(output);
            return plain;
        }

        // Raw kvtc status of compressing `rows` rows (or decompressing a zero blob of that many
        // rows) at position `seq`.
        int
        oracleStatus(bool compress, bool key, size_t rows, uint32_t seq) {
            const size_t in_bytes = compress ? rows * row_bytes : blobBytes(key, rows);
            const size_t out_bytes = compress ? blobBytes(key, rows) : rows * row_bytes;
            void *input = nullptr;
            void *bounce = nullptr;
            void *output = nullptr;
            EXPECT_EQ(cudaMalloc(&input, in_bytes), cudaSuccess);
            const auto bounce_bytes = compress ?
                kvtc_compress_bounce_size_in_bytes(calibration(key), rows) :
                kvtc_decompress_bounce_size_in_bytes(calibration(key), rows);
            EXPECT_EQ(cudaMalloc(&bounce, std::max<size_t>(bounce_bytes, 1)), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&output, out_bytes), cudaSuccess);
            if (compress) {
                EXPECT_EQ(cudaMemcpy(input, host_.data(), in_bytes, cudaMemcpyHostToDevice),
                          cudaSuccess);
            } else {
                EXPECT_EQ(cudaMemset(input, 0, in_bytes), cudaSuccess);
            }
            const int rc = compress ?
                kvtc_compress(
                    calibration(key), input, bounce, output, rows, seq, stream_, cublas_.get()) :
                kvtc_decompress(
                    calibration(key), input, bounce, output, rows, seq, stream_, cublas_.get());
            EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            cudaGetLastError();
            cudaFree(input);
            cudaFree(bounce);
            cudaFree(output);
            return rc;
        }

        struct oracleChunk {
            size_t firstRow = 0;
            size_t rows = 0;
            std::vector<expectedSegment> segments;
            std::vector<uint8_t> packed; // oracle blobs back to back
            std::vector<uint16_t> decoded; // oracle decompression of those blobs, row order
        };

        // A chunk encoded with base_addr = the buffer start.
        oracleChunk
        oracle(size_t first_row, size_t rows, uint32_t seq) {
            oracleChunk out;
            out.firstRow = first_row;
            out.rows = rows;
            out.segments = expectedSegments(first_row, rows, seq);
            for (const auto &s : out.segments) {
                const auto blob = oracleCompress(s.key, s.firstRow, s.rows, s.seq);
                EXPECT_EQ(blob.size(), blobBytes(s.key, s.rows, s.sinks));
                out.packed.insert(out.packed.end(), blob.begin(), blob.end());
                const auto plain = oracleDecompress(s.key, blob, s.rows, s.seq);
                out.decoded.insert(out.decoded.end(), plain.begin(), plain.end());
            }
            return out;
        }

        // ------------------------------------------------------------ agent helpers

        // Exactly what the operations runtime sends (runtime/ops/src/utils/codec_options.cpp,
        // appendParameter / makeOptions): `key=value\n` per option in map order, so base_addr
        // precedes batch_seq_offset and the blob ends with a newline.
        std::string
        params(uint32_t seq, std::optional<uintptr_t> base) {
            std::string out;
            if (base) {
                out += "base_addr=" + std::to_string(*base) + "\n";
                out += "base_len=" + std::to_string(regionBytes_) + "\n";
            }
            out += "batch_seq_offset=" + std::to_string(seq) + "\n";
            return out;
        }

        // One descriptor pair: plain rows [firstRow, firstRow + rows) and the packed slot at the
        // same byte offset of the packed buffer.
        struct span {
            size_t firstRow;
            size_t rows;
        };

        // WRITE: plain -> packed (encode). READ: packed -> plain (decode). Descriptors are never
        // merged by the core (skipDescMerge), so every pair reaches the plugin as given.
        nixl_status_t
        createRequest(nixl_xfer_op_t op,
                      const std::vector<std::pair<uintptr_t, uintptr_t>> &pairs,
                      const std::vector<size_t> &lens,
                      const std::string &custom,
                      nixlXferReqH *&out) {
            nixl_xfer_dlist_t local(VRAM_SEG);
            nixl_xfer_dlist_t remote(VRAM_SEG);
            for (size_t i = 0; i < pairs.size(); ++i) {
                local.addDesc(nixlBasicDesc{pairs[i].first, lens[i], 0});
                remote.addDesc(nixlBasicDesc{pairs[i].second, lens[i], 0});
            }
            auto opts = hints_;
            opts.customParam = custom;
            opts.skipDescMerge = true;
            opts.trackFlags = NIXL_XFER_TRACK_SUCCESSES | NIXL_XFER_TRACK_ERRORS;
            out = nullptr;
            const auto status = agent_->createXferReq(op, local, remote, self, out, &opts);
            if (status == NIXL_SUCCESS) {
                requests_.push_back(out);
                descriptors_[out] = pairs.size();
            }
            return status;
        }

        nixl_status_t
        createRequest(nixl_xfer_op_t op,
                      uintptr_t plain,
                      uintptr_t packed,
                      size_t len,
                      const std::string &custom,
                      nixlXferReqH *&out) {
            return createRequest(op, {{plain, packed}}, {len}, custom, out);
        }

        nixl_status_t
        createSpans(nixl_xfer_op_t op,
                    const std::vector<span> &spans,
                    const std::string &custom,
                    nixlXferReqH *&out) {
            std::vector<std::pair<uintptr_t, uintptr_t>> pairs;
            std::vector<size_t> lens;
            for (const auto &s : spans) {
                const size_t offset = s.firstRow * row_bytes;
                pairs.emplace_back(addr(op == NIXL_WRITE ? plain_ : decoded_) + offset,
                                   addr(packed_) + offset);
                lens.push_back(s.rows * row_bytes);
            }
            return createRequest(op, pairs, lens, custom, out);
        }

        nixl_status_t
        waitFor(nixlXferReqH *request) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            auto status = agent_->getXferStatus(request);
            while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
                status = agent_->getXferStatus(request);
            }
            return status;
        }

        // Posts and waits; returns the final status, from post if post already failed.
        nixl_status_t
        run(nixlXferReqH *request) {
            const auto posted = agent_->postXferReq(request);
            if (posted != NIXL_IN_PROG) {
                return posted;
            }
            return waitFor(request);
        }

        void
        release(nixlXferReqH *request) {
            ASSERT_EQ(agent_->releaseXferReq(request), NIXL_SUCCESS);
            std::erase(requests_, request);
            descriptors_.erase(request);
        }

        // Resets the slots of `spans` to the sentinel, then creates and posts an encode of them
        // in one request without waiting.
        void
        startEncode(const std::vector<span> &spans, const std::string &custom, nixlXferReqH *&out) {
            for (const auto &s : spans) {
                ASSERT_EQ(
                    cudaMemset(packed_ + s.firstRow * row_bytes, sentinel, s.rows * row_bytes),
                    cudaSuccess);
            }
            ASSERT_EQ(createSpans(NIXL_WRITE, spans, custom, out), NIXL_SUCCESS) << custom;
            const auto posted = agent_->postXferReq(out);
            ASSERT_TRUE(posted == NIXL_SUCCESS || posted == NIXL_IN_PROG) << posted;
        }

        // The request's entry events after it finished: one success per descriptor, in index
        // order. Returns each descriptor's compressed size, or nothing for a decode.
        void
        readEvents(nixlXferReqH *request, size_t descriptors, std::vector<size_t> &sizes) {
            nixl_xfer_entry_events_t events;
            ASSERT_EQ(agent_->getXferStatus(request, events), NIXL_SUCCESS);
            ASSERT_EQ(events.size(), descriptors);
            sizes.clear();
            for (size_t i = 0; i < events.size(); ++i) {
                EXPECT_EQ(events[i].index, i);
                EXPECT_EQ(events[i].status, NIXL_SUCCESS);
                const auto *data = std::get_if<xferEntryEventDataCompression>(&events[i].data);
                if (data) {
                    sizes.push_back(data->compressedSize);
                }
            }
            // Events are reported once.
            nixl_xfer_entry_events_t again;
            EXPECT_EQ(agent_->getXferStatus(request, again), NIXL_SUCCESS);
            EXPECT_TRUE(again.empty());
        }

        // Waits for a posted encode, returns the compressed bytes of all its descriptors, from
        // their entry events, and releases it.
        void
        finishEncode(nixlXferReqH *request, size_t &wire) {
            ASSERT_EQ(waitFor(request), NIXL_SUCCESS);
            std::vector<size_t> sizes;
            ASSERT_NO_FATAL_FAILURE(readEvents(request, descriptors_.at(request), sizes));
            ASSERT_EQ(sizes.size(), descriptors_.at(request))
                << "every encoded descriptor has a size";
            wire = std::accumulate(sizes.begin(), sizes.end(), size_t{0});
            ASSERT_NO_FATAL_FAILURE(release(request));
        }

        void
        startDecode(const std::vector<span> &spans, const std::string &custom, nixlXferReqH *&out) {
            ASSERT_EQ(createSpans(NIXL_READ, spans, custom, out), NIXL_SUCCESS) << custom;
            const auto posted = agent_->postXferReq(out);
            ASSERT_TRUE(posted == NIXL_SUCCESS || posted == NIXL_IN_PROG) << posted;
        }

        void
        finishDecode(nixlXferReqH *request) {
            ASSERT_EQ(waitFor(request), NIXL_SUCCESS);
            std::vector<size_t> sizes;
            ASSERT_NO_FATAL_FAILURE(readEvents(request, descriptors_.at(request), sizes));
            EXPECT_TRUE(sizes.empty()) << "a decode reports no compressed size";
            ASSERT_NO_FATAL_FAILURE(release(request));
        }

        // Runs one encode to completion and returns its compressed size.
        void
        encode(size_t first_row, size_t rows, const std::string &custom, size_t &wire) {
            nixlXferReqH *request = nullptr;
            ASSERT_NO_FATAL_FAILURE(startEncode({{first_row, rows}}, custom, request));
            ASSERT_NO_FATAL_FAILURE(finishEncode(request, wire));
        }

        // Runs one decode of the packed slot at `first_row` into the decoded buffer.
        void
        decode(size_t first_row, size_t rows, const std::string &custom) {
            nixlXferReqH *request = nullptr;
            ASSERT_NO_FATAL_FAILURE(startDecode({{first_row, rows}}, custom, request));
            ASSERT_NO_FATAL_FAILURE(finishDecode(request));
        }

        // Creates a one-pair request that must be accepted, runs it and returns the final status.
        nixl_status_t
        runExpectingFailure(nixl_xfer_op_t op,
                            size_t first_row,
                            size_t rows,
                            const std::string &custom) {
            nixlXferReqH *request = nullptr;
            const auto created = createSpans(op, {{first_row, rows}}, custom, request);
            EXPECT_EQ(created, NIXL_SUCCESS) << "creation: " << custom;
            if (created != NIXL_SUCCESS) {
                return created;
            }
            const auto status = run(request);
            EXPECT_NE(waitFor(request), NIXL_IN_PROG);
            release(request);
            return status;
        }

        // Expects request creation to fail with `expected` in both directions.
        void
        expectRejected(uintptr_t offset,
                       size_t len,
                       const std::string &write_params,
                       const std::string &read_params,
                       nixl_status_t expected = NIXL_ERR_INVALID_PARAM) {
            nixlXferReqH *request = nullptr;
            EXPECT_EQ(createRequest(NIXL_WRITE,
                                    addr(plain_) + offset,
                                    addr(packed_) + offset,
                                    len,
                                    write_params,
                                    request),
                      expected)
                << "WRITE: " << write_params;
            EXPECT_EQ(createRequest(NIXL_READ,
                                    addr(decoded_) + offset,
                                    addr(packed_) + offset,
                                    len,
                                    read_params,
                                    request),
                      expected)
                << "READ: " << read_params;
        }

        // Expects request creation to succeed in both directions (no transfer is posted).
        void
        expectAccepted(uintptr_t offset,
                       size_t len,
                       const std::string &write_params,
                       const std::string &read_params) {
            nixlXferReqH *request = nullptr;
            EXPECT_EQ(createRequest(NIXL_WRITE,
                                    addr(plain_) + offset,
                                    addr(packed_) + offset,
                                    len,
                                    write_params,
                                    request),
                      NIXL_SUCCESS)
                << "WRITE: " << write_params;
            if (request) {
                release(request);
            }
            request = nullptr;
            EXPECT_EQ(createRequest(NIXL_READ,
                                    addr(decoded_) + offset,
                                    addr(packed_) + offset,
                                    len,
                                    read_params,
                                    request),
                      NIXL_SUCCESS)
                << "READ: " << read_params;
            if (request) {
                release(request);
            }
        }

        // ------------------------------------------------------------ comparisons

        template<typename T>
        std::vector<T>
        readDevice(const std::byte *ptr, size_t bytes) {
            std::vector<T> out(bytes / sizeof(T));
            EXPECT_EQ(cudaMemcpy(out.data(), ptr, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
            return out;
        }

        template<typename T>
        static void
        expectSameBytes(const std::vector<T> &actual,
                        const std::vector<T> &expected,
                        const char *what) {
            ASSERT_EQ(actual.size(), expected.size()) << what;
            const auto [a, e] = std::mismatch(actual.begin(), actual.end(), expected.begin());
            EXPECT_TRUE(a == actual.end()) << what << ": first difference at element "
                                           << (a - actual.begin()) << " of " << actual.size();
        }

        // FP8 rounding of sink rows bounds the error by 1/16 of the magnitude; all other rows of
        // this fixture reproduce exactly.
        static void
        expectClose(const std::vector<uint16_t> &actual,
                    const uint16_t *expected,
                    size_t count,
                    const char *what) {
            ASSERT_EQ(actual.size(), count) << what;
            size_t bad = 0;
            size_t first = count;
            for (size_t i = 0; i < count; ++i) {
                const float a = fromBf16(actual[i]);
                const float e = fromBf16(expected[i]);
                if (!(std::fabs(a - e) <= std::fabs(e) / 16 + 1e-6f)) {
                    first = std::min(first, i);
                    ++bad;
                }
            }
            EXPECT_EQ(bad, 0U) << what << ": first mismatch at row " << first / num_features
                               << " feature " << first % num_features << ": got "
                               << (first < count ? fromBf16(actual[first]) : 0.0f) << ", want "
                               << (first < count ? fromBf16(expected[first]) : 0.0f);
        }

        static size_t
        wireOf(const oracleChunk &expected) {
            return expected.packed.size();
        }

        // Checks that the chunk's slot holds the oracle blobs back to back and that the rest of
        // the slot still holds the sentinel.
        void
        expectSlotMatchesOracle(const oracleChunk &expected) {
            size_t blobs = 0;
            for (const auto &s : expected.segments) {
                blobs += blobBytes(s.key, s.rows, s.sinks);
            }
            EXPECT_EQ(expected.packed.size(), blobs);
            const auto slot = readDevice<uint8_t>(packed_ + expected.firstRow * row_bytes,
                                                  expected.rows * row_bytes);
            ASSERT_LE(expected.packed.size(), slot.size());
            const std::vector<uint8_t> head(slot.begin(), slot.begin() + expected.packed.size());
            expectSameBytes(head, expected.packed, "slot vs oracle blobs");
            EXPECT_TRUE(std::all_of(slot.begin() + expected.packed.size(),
                                    slot.end(),
                                    [](uint8_t v) { return v == sentinel; }))
                << "encode wrote past blobs";
        }

        // Checks one encoded chunk against the oracle: wire size and slot contents.
        void
        expectPackedMatchesOracle(const oracleChunk &expected, size_t first_row, size_t wire) {
            EXPECT_EQ(first_row, expected.firstRow);
            EXPECT_EQ(wire, wireOf(expected));
            expectSlotMatchesOracle(expected);
        }

        // Checks the decoded rows [first, first + rows) and, unless other decodes share the
        // buffer, that nothing outside them was written.
        void
        expectDecodedMatchesOracle(const oracleChunk &expected,
                                   size_t first_row,
                                   size_t rows,
                                   bool only_chunk = false) {
            const auto all = readDevice<uint16_t>(decoded_, regionBytes_);
            const std::vector<uint16_t> chunk(all.begin() + first_row * num_features,
                                              all.begin() + (first_row + rows) * num_features);
            expectSameBytes(chunk, expected.decoded, "decoded rows vs oracle kvtc_decompress");
            expectClose(chunk,
                        host_.data() + first_row * num_features,
                        chunk.size(),
                        "decoded rows vs original");
            if (only_chunk) {
                return;
            }
            const auto untouched = [](uint16_t v) { return v == 0xa5a5; };
            EXPECT_TRUE(std::all_of(all.begin(), all.begin() + first_row * num_features, untouched))
                << "decode wrote before its chunk";
            EXPECT_TRUE(
                std::all_of(all.begin() + (first_row + rows) * num_features, all.end(), untouched))
                << "decode wrote after its chunk";
        }

        // The source buffer must always equal the host model: encodes never modify it.
        void
        expectSourceUnchanged(const char *what) {
            expectSameBytes(readDevice<uint16_t>(plain_, regionBytes_), deviceImage(host_), what);
        }

        // The packed buffer outside [first_row, first_row + rows) still holds the sentinel.
        void
        expectPackedUntouchedOutside(size_t first_row, size_t rows) {
            const auto all = readDevice<uint8_t>(packed_, regionBytes_);
            const auto untouched = [](uint8_t v) { return v == sentinel; };
            EXPECT_TRUE(std::all_of(all.begin(), all.begin() + first_row * row_bytes, untouched))
                << "encode wrote before its slot";
            EXPECT_TRUE(
                std::all_of(all.begin() + (first_row + rows) * row_bytes, all.end(), untouched))
                << "encode wrote after its slot";
        }

        // Legacy (no base_addr) block `block`: every block is its own anchor at `seq`, and the
        // slot holds the blobs only.
        oracleChunk
        legacyOracle(size_t block, uint32_t seq) {
            return oracle(blockFirstRow(block),
                          planes_ * block_rows,
                          seq - static_cast<uint32_t>(block * block_rows));
        }

        size_t
        blockFirstRow(size_t block) const {
            return block * planes_ * block_rows;
        }

        size_t planes_ = 2;
        size_t totalRows_ = 0;
        size_t regionBytes_ = 0;
        std::filesystem::path dir_;
        std::filesystem::path configPath_;
        cudaStream_t stream_ = nullptr;
        std::unique_ptr<kvtc_config_t, configDeleter> keyConfig_;
        std::unique_ptr<kvtc_config_t, configDeleter> valueConfig_;
        std::unique_ptr<kvtc_config_t, configDeleter> keyNoSinkConfig_;
        std::unique_ptr<kvtc_config_t, configDeleter> valueNoSinkConfig_;
        std::unique_ptr<kvtc_cublas_t, cublasDeleter> cublas_;
        gtest::ScopedEnv env_;
        std::unique_ptr<nixlAgent> agent_;
        nixlBackendH *backend_ = nullptr;
        nixl_opt_args_t hints_{};
        std::vector<nixlXferReqH *> requests_;
        std::unordered_map<nixlXferReqH *, size_t> descriptors_; // per request, from creation
        std::byte *plain_ = nullptr; // source of encodes (A)
        std::byte *packed_ = nullptr; // packed slots, chunk i's slot at chunk i's offset (P)
        std::byte *decoded_ = nullptr; // destination of decodes (B)
        std::vector<uint16_t> host_; // contents of plain_
    };

    class kvtcEngineTest : public kvtcEngineFixture,
                           public testing::WithParamInterface<engineConfig> {
    protected:
        const engineConfig &
        config() const override {
            return GetParam();
        }
    };

    // ================================================================ backend parameters

    // Backend parameters other than granularity retain their block-level meaning.
    TEST_P(kvtcEngineTest, ReportsUnchangedBackendParams) {
        nixl_mem_list_t mems;
        nixl_b_params_t params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, params), NIXL_SUCCESS);
        EXPECT_EQ(mems, nixl_mem_list_t{VRAM_SEG});
        EXPECT_EQ(params.at("alignment_bytes"), "2");
        EXPECT_EQ(params.at("decoded_block_bytes"), std::to_string(blockBytes()));
        const size_t compressed =
            (planes_ == 2 ? blobBytes(true, block_rows) : 0) + blobBytes(false, block_rows);
        EXPECT_EQ(params.at("compressed_block_bytes"), std::to_string(compressed));
        EXPECT_EQ(params.at("supported_ops"), "compress_lossy,decompress_lossy");
        EXPECT_EQ(params.at("decode_batch_size"), "8");
    }

    // Granularity is one row group, g * 2N, instead of one block.
    TEST_P(kvtcEngineTest, AdvertisesOneRowGroupAsGranularity) {
        nixl_mem_list_t mems;
        nixl_b_params_t params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, params), NIXL_SUCCESS);
        EXPECT_EQ(params.at("granularity_bytes"), std::to_string(groupBytes()));
    }

    // Fixture sanity: the oracle's bytes depend on the position (RoPE) and, with two
    // planes, on the calibration, so a wrong position or plane in the plugin is visible.
    TEST_P(kvtcEngineTest, OracleSeesPositionsAndCalibrations) {
        const size_t rows = config().groupRows * 2;
        const auto at = [&](uint32_t seq) { return oracleCompress(false, 0, rows, seq); };
        const auto base = at(seq0);
        EXPECT_NE(base, at(seq0 + 1));
        EXPECT_NE(base, at(seq0 + block_rows));
        EXPECT_NE(base, at(seq0 + 4 * block_rows + 3));
        if (planes_ == 2) {
            EXPECT_NE(oracleCompress(true, 0, rows, seq0), oracleCompress(false, 0, rows, seq0));
        }
    }

    // Fixture sanity: decompressing the oracle's own blobs for every tested segmentation
    // reproduces the original data within the applied tolerance.
    TEST_P(kvtcEngineTest, OracleRoundTripIsWithinTolerance) {
        for (const size_t stride : {config().groupRows, 5 * config().groupRows, totalRows_}) {
            for (size_t first = 0; first < totalRows_; first += stride) {
                const size_t rows = std::min(stride, totalRows_ - first);
                SCOPED_TRACE(testing::Message() << "rows " << first << "+" << rows);
                const auto expected = oracle(first, rows, seq0);
                expectClose(expected.decoded,
                            host_.data() + first * num_features,
                            rows * num_features,
                            "oracle round trip vs original");
            }
        }
    }

    // ================================================================ legacy full-block contract

    // One block without base_addr is K blob then V blob at batch_seq_offset (only V for a null
    // key calibration); the wire size is compressed_block_bytes and decode restores the data.
    TEST_P(kvtcEngineTest, OneBlockWithoutBaseMatchesOracleAndRoundTrips) {
        const size_t block = 2;
        const size_t first = block * planes_ * block_rows;
        const size_t rows = planes_ * block_rows;
        // Without base_addr the block is its own anchor: positions restart at batch_seq_offset.
        auto expected = legacyOracle(block, seq0);
        ASSERT_EQ(expected.segments.size(), planes_);
        for (const auto &s : expected.segments) {
            EXPECT_EQ(s.seq, seq0);
        }
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, std::nullopt), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));
        nixl_mem_list_t mems;
        nixl_b_params_t backend_params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, backend_params), NIXL_SUCCESS);
        // compressed_block_bytes bounds a block: one away from position 0 has no sinks and can
        // be smaller.
        EXPECT_LE(wire, std::stoull(backend_params.at("compressed_block_bytes")));

        ASSERT_NO_FATAL_FAILURE(decode(first, rows, params(seq0, std::nullopt)));
        expectDecodedMatchesOracle(expected, first, rows);
    }

    // Encoding must not modify the caller's source buffer.
    TEST_P(kvtcEngineTest, EncodeLeavesTheSourceUnchanged) {
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(0, planes_ * block_rows, params(seq0, std::nullopt), wire));
        expectSameBytes(readDevice<uint16_t>(plain_, regionBytes_), host_, "source after encode");

        ASSERT_NO_FATAL_FAILURE(encode(0, totalRows_, params(seq0, addr(plain_)), wire));
        expectSameBytes(readDevice<uint16_t>(plain_, regionBytes_),
                        host_,
                        "source after an encode with base_addr");
    }

    // Without base_addr a chunk must be exactly one block.
    TEST_P(kvtcEngineTest, RejectsChunksThatAreNotOneBlockWithoutBase) {
        const auto p = params(seq0, std::nullopt);
        expectRejected(0, 2 * blockBytes(), p, p); // two blocks
        expectRejected(0, blockBytes() / 2, p, p); // half a block
        expectRejected(blockBytes(), groupBytes(), p, p); // one row group
    }

    // ================================================================ chunks with base_addr

    struct chunkCase {
        const char *name;
        // Returns {first row, row count} for T = 8, `planes` planes per block, row group `g`.
        std::pair<size_t, size_t> (*rows)(size_t planes, size_t g, size_t total_rows);
    };

    void
    PrintTo(const chunkCase &chunk, std::ostream *os) {
        *os << chunk.name;
    }

    const std::vector<chunkCase> chunk_cases{
        {"MultiBlock",
         [](size_t planes, size_t, size_t) {
             return std::pair<size_t, size_t>{planes * block_rows, 3 * planes * block_rows};
         }},
        {"InsideFirstPlane",
         [](size_t planes, size_t g, size_t) {
             const size_t rows = block_rows >= 3 * g ? block_rows - 2 * g : g;
             return std::pair<size_t, size_t>{planes * block_rows + g, rows};
         }},
        {"CrossingKeyValueBoundary", // the plane boundary; with one plane it is a block boundary
         [](size_t planes, size_t g, size_t) {
             return std::pair<size_t, size_t>{planes * block_rows + block_rows - g, 2 * g};
         }},
        {"CrossingBlockBoundary",
         [](size_t planes, size_t g, size_t) {
             return std::pair<size_t, size_t>{2 * planes * block_rows - g, g + block_rows + g};
         }},
        {"OneRowGroupTail",
         [](size_t, size_t g, size_t total) { return std::pair<size_t, size_t>{total - g, g}; }},
        {"LaterBlockMidPlane",
         [](size_t planes, size_t g, size_t) {
             return std::pair<size_t, size_t>{
                 4 * planes * block_rows + (planes - 1) * block_rows + g, g};
         }},
        {"WholeBuffer",
         [](size_t, size_t, size_t total) { return std::pair<size_t, size_t>{0, total}; }},
    };

    class kvtcChunkTest : public kvtcEngineFixture,
                          public testing::WithParamInterface<std::tuple<engineConfig, chunkCase>> {
    protected:
        const engineConfig &
        config() const override {
            return std::get<0>(GetParam());
        }
    };

    // With base_addr, the packed slot holds the oracle blob of every segment back to back.
    // Positions follow batch_seq_offset + block * T + row, and a decode anchored at the
    // destination buffer's own base_addr reproduces the oracle's decompression.
    TEST_P(kvtcChunkTest, EncodesSegmentsLikeTheOracleAndDecodes) {
        const auto [first, rows] =
            std::get<1>(GetParam()).rows(planes_, config().groupRows, totalRows_);
        ASSERT_LE(first + rows, totalRows_);
        ASSERT_EQ(first % config().groupRows, 0U);
        ASSERT_EQ(rows % config().groupRows, 0U);
        const auto expected = oracle(first, rows, seq0);

        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, addr(plain_)), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));
        EXPECT_LE(wire, rows * row_bytes);
        expectPackedUntouchedOutside(first, rows);

        ASSERT_NO_FATAL_FAILURE(decode(first, rows, params(seq0, addr(decoded_))));
        expectDecodedMatchesOracle(expected, first, rows);
        expectSourceUnchanged("source after encode and decode");
    }

    TEST_P(kvtcEngineTest, UsesSinksOnlyForAbsoluteSequenceZero) {
        if (config().sinkTokens == 0) {
            GTEST_SKIP() << "calibration has no sink rows";
        }
        const size_t rows = 2 * planes_ * block_rows;
        const auto expected = oracle(0, rows, 0);
        ASSERT_EQ(expected.segments.size(), 2 * planes_);
        for (size_t i = 0; i < expected.segments.size(); ++i) {
            EXPECT_EQ(expected.segments[i].sinks, i < planes_);
        }

        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(0, rows, params(0, addr(plain_)), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, 0, wire));
        ASSERT_NO_FATAL_FAILURE(decode(0, rows, params(0, addr(decoded_))));
        expectDecodedMatchesOracle(expected, 0, rows);
    }

    TEST_P(kvtcEngineTest, BatchDecodesFullBlocksIntoArbitraryDestinations) {
        std::vector<span> blocks;
        for (size_t block = 0; block < buffer_blocks; ++block) {
            const size_t first = block * planes_ * block_rows;
            blocks.push_back({first, planes_ * block_rows});
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(
                encode(first, planes_ * block_rows, params(0, addr(plain_)), wire));
        }
        std::ranges::rotate(blocks, blocks.begin() + 2);
        ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
        nixlXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(startDecode(blocks, params(0, addr(decoded_)), request));
        ASSERT_NO_FATAL_FAILURE(finishDecode(request));

        const auto decoded = readDevice<uint16_t>(decoded_, regionBytes_);
        const auto expected = oracle(0, totalRows_, 0);
        expectSameBytes(decoded, expected.decoded, "batched decode vs oracle");
        expectClose(decoded, host_.data(), host_.size(), "batched decode vs original");
    }

    TEST_P(kvtcEngineTest, MultiDescriptorPartialChunksUseFallback) {
        const size_t rows = config().groupRows;
        const std::vector<span> chunks{
            {rows, rows},
            {planes_ * block_rows + rows, rows},
        };
        for (const auto &chunk : chunks) {
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(
                encode(chunk.firstRow, chunk.rows, params(seq0, addr(plain_)), wire));
        }
        ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
        nixlXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(startDecode(chunks, params(seq0, addr(decoded_)), request));
        ASSERT_NO_FATAL_FAILURE(finishDecode(request));
        for (const auto &chunk : chunks) {
            expectDecodedMatchesOracle(
                oracle(chunk.firstRow, chunk.rows, seq0), chunk.firstRow, chunk.rows, true);
        }
    }

    // ================================================================ streaming a buffer

    // A buffer of several blocks is encoded as chunks of five row groups, cutting planes and
    // blocks at varying rows. Decoding in reverse order into another anchored buffer rebuilds it.
    TEST_P(kvtcEngineTest, StreamedChunksRebuildTheBuffer) {
        const size_t stride = 5 * config().groupRows;
        std::vector<std::pair<size_t, size_t>> chunks;
        for (size_t first = 0; first < totalRows_; first += stride) {
            chunks.emplace_back(first, std::min(stride, totalRows_ - first));
        }
        std::vector<uint16_t> expected_decoded;
        for (const auto &[first, rows] : chunks) {
            SCOPED_TRACE(testing::Message() << "encode rows " << first << "+" << rows);
            const auto expected = oracle(first, rows, seq0);
            expected_decoded.insert(
                expected_decoded.end(), expected.decoded.begin(), expected.decoded.end());
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, addr(plain_)), wire));
            ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));
        }
        for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
            SCOPED_TRACE(testing::Message() << "decode rows " << it->first << "+" << it->second);
            ASSERT_NO_FATAL_FAILURE(decode(it->first, it->second, params(seq0, addr(decoded_))));
        }
        const auto decoded = readDevice<uint16_t>(decoded_, regionBytes_);
        expectSameBytes(decoded, expected_decoded, "buffer vs oracle kvtc_decompress");
        expectClose(decoded, host_.data(), host_.size(), "buffer vs original");
    }

    // ================================================================ rejections with base_addr

    // Each rejection test first shows that a valid request of the same shape is accepted, then
    // that the faulty one returns NIXL_ERR_INVALID_PARAM at request creation.

    TEST_P(kvtcEngineTest, RejectsChunkBelowBase) {
        const auto ok = params(seq0, addr(plain_));
        expectAccepted(0, groupBytes(), ok, params(seq0, addr(decoded_)));
        expectRejected(0,
                       groupBytes(),
                       params(seq0, addr(plain_) + blockBytes()),
                       params(seq0, addr(decoded_) + blockBytes()));
        expectRejected(0,
                       groupBytes(),
                       params(seq0, addr(plain_) + groupBytes()),
                       params(seq0, addr(decoded_) + groupBytes()));
    }

    TEST_P(kvtcEngineTest, RejectsOffsetNotAMultipleOfTheRowGroup) {
        const auto write = params(seq0, addr(plain_));
        const auto read = params(seq0, addr(decoded_));
        expectAccepted(blockBytes() + groupBytes(), groupBytes(), write, read);
        // Half a row group: half a row when g = 1, whole rows otherwise. Still 2-byte aligned.
        expectRejected(blockBytes() + groupBytes() / 2, groupBytes(), write, read);
        // The same chunk is valid against a base that is misaligned by the same amount.
        expectAccepted(blockBytes() + groupBytes() / 2,
                       groupBytes(),
                       params(seq0, addr(plain_) + groupBytes() / 2),
                       params(seq0, addr(decoded_) + groupBytes() / 2));
    }

    TEST_P(kvtcEngineTest, RejectsLengthNotAMultipleOfTheRowGroup) {
        const auto write = params(seq0, addr(plain_));
        const auto read = params(seq0, addr(decoded_));
        expectAccepted(0, 2 * groupBytes(), write, read);
        expectRejected(0, groupBytes() + groupBytes() / 2, write, read);
        expectRejected(0, groupBytes() / 2, write, read);
    }

    // Malformed values, duplicated keys and unknown keys are caller errors.
    TEST_P(kvtcEngineTest, RejectsMalformedDuplicatedOrUnknownParams) {
        const auto base = std::to_string(addr(plain_));
        const auto len = groupBytes();
        const auto dbase = std::to_string(addr(decoded_));
        const auto extent = std::to_string(regionBytes_);
        const auto range = "base_addr=" + base + "\nbase_len=" + extent;
        const auto drange = "base_addr=" + dbase + "\nbase_len=" + extent;
        // The runtime's form (trailing newline, map order) ...
        expectAccepted(0, len, params(7, addr(plain_)), params(7, addr(decoded_)));
        expectAccepted(0, len, range + "\n", drange + "\n");
        // ... and the same without the trailing newline, in either order.
        expectAccepted(0,
                       len,
                       range + "\nbatch_seq_offset=7",
                       drange + "\nbatch_seq_offset=7");
        expectAccepted(0,
                       len,
                       "batch_seq_offset=7\n" + range,
                       "batch_seq_offset=7\n" + drange);
        expectAccepted(0, len, range, drange);
        // Hexadecimal with a 0x prefix, as the common parameter parser takes it.
        const auto hex = [](uintptr_t value) {
            std::ostringstream out;
            out << "0x" << std::hex << value;
            return out.str();
        };
        expectAccepted(0,
                       len,
                       "base_addr=" + hex(addr(plain_)) + "\nbase_len=" + extent +
                           "\nbatch_seq_offset=0x7",
                       "base_addr=" + hex(addr(decoded_)) + "\nbase_len=" + extent +
                           "\nbatch_seq_offset=0x7");

        const std::vector<std::string> bad{
            "base_addr=" + base, // base range must be complete
            "base_len=" + extent,
            "base_addr=" + base + "\nbase_len=0",
            "base_addr=" + base + "\nbase_len=" + std::to_string(regionBytes_ - 1),
            "base_addr=",
            "base_addr",
            "base_addr=abc",
            "base_addr=-" + base,
            "base_addr=" + base + "x",
            "base_addr= " + base,
            "base_addr=0x" + base, // the decimal digits read as hexadecimal: another address
            "base_addr=0x",
            "base_addr=0xg",
            "base_addr=18446744073709551616", // 2^64
            "base_addr=" + base + "\nbase_addr=" + base, // duplicated
            "batch_seq_offset=1\nbatch_seq_offset=1\nbase_addr=" + base,
            "batch_seq_offset=4294967296\nbase_addr=" + base, // 2^32
            "batch_seq_offset=-1\nbase_addr=" + base,
            "base=" + base, // unknown
            "base_addr=" + base + "\nblock=1", // unknown
            "Base_addr=" + base,
            "base_addr=" + base + "\n\nbatch_seq_offset=1\n", // empty line in the middle
        };
        for (const auto &p : bad) {
            SCOPED_TRACE(p);
            expectRejected(0, len, p, p);
        }
    }

    TEST_P(kvtcEngineTest, RejectsPositionOverflowingThirtyTwoBits) {
        constexpr auto max = std::numeric_limits<uint32_t>::max();
        const auto write = [&](uint32_t seq) { return params(seq, addr(plain_)); };
        const auto read = [&](uint32_t seq) { return params(seq, addr(decoded_)); };
        const uint32_t high = max - static_cast<uint32_t>(block_rows) + 1; // block 1 at 2^32
        // Block 0 is representable; only creation is checked, the RoPE table is not consulted.
        expectAccepted(0, groupBytes(), write(high), read(high));
        expectRejected(blockBytes(), groupBytes(), write(high), read(high));
        // A chunk whose later segment overflows: the last group of block 0, then block 1.
        expectRejected(blockBytes() - groupBytes(), 2 * groupBytes(), write(high), read(high));
        // Overflow from the row term inside block 0.
        expectRejected(groupBytes(), groupBytes(), write(max), read(max));
        // Every row's position must fit, not only the first: block 0 rows 0..2g-1 at
        // seq = UINT32_MAX - (g - 1) put rows g..2g-1 past UINT32_MAX; rows 0..g-1 end at it.
        const auto last_fits = max - static_cast<uint32_t>(config().groupRows - 1);
        expectAccepted(0, groupBytes(), write(last_fits), read(last_fits));
        expectRejected(0, 2 * groupBytes(), write(last_fits), read(last_fits));
    }

    // ================================================================ post-time errors (4.8)

    // First position past the fixture's RoPE table.
    constexpr uint32_t rope_end = static_cast<uint32_t>(rope_positions);

    // Premise of the post-time tests: kvtc rejects a call whose rows reach past the RoPE
    // table (an error the plugin cannot see in prepXfer) and accepts one that ends at its last
    // position, for compression and decompression, with both calibrations.
    TEST_P(kvtcEngineTest, OracleFailsPastTheRopeTable) {
        const size_t rows = config().groupRows;
        const auto last = static_cast<uint32_t>(rope_end - rows);
        std::vector<bool> keys{false};
        if (planes_ == 2) {
            keys.push_back(true);
        }
        for (const bool key : keys) {
            for (const bool compress : {true, false}) {
                SCOPED_TRACE(testing::Message() << (key ? "key" : "value") << " "
                                                << (compress ? "compress" : "decompress"));
                EXPECT_EQ(oracleStatus(compress, key, rows, last), 0);
                EXPECT_NE(oracleStatus(compress, key, rows, last + 1), 0);
                EXPECT_NE(oracleStatus(compress, key, rows, rope_end), 0);
            }
        }
    }

    // A one-block encode whose positions are past the RoPE table is accepted at
    // creation, fails with NIXL_ERR_BACKEND (post or poll, so the runtime falls back to raw),
    // leaves the source untouched, and the backend keeps working afterwards.
    TEST_P(kvtcEngineTest, LegacyEncodePastTheRopeTableFailsWithBackendErrorAndKeepsTheSource) {
        const size_t first = blockFirstRow(1);
        const size_t rows = planes_ * block_rows;
        EXPECT_EQ(runExpectingFailure(NIXL_WRITE, first, rows, params(rope_end, std::nullopt)),
                  NIXL_ERR_BACKEND);
        expectSourceUnchanged("source after a failed legacy encode");

        const auto expected = legacyOracle(1, seq0);
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, std::nullopt), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));
        ASSERT_NO_FATAL_FAILURE(decode(first, rows, params(seq0, std::nullopt)));
        expectDecodedMatchesOracle(expected, first, rows);
    }

    // With base_addr, a chunk whose first segment is inside the RoPE table and whose later
    // segment is past it fails with NIXL_ERR_BACKEND while leaving the whole source intact.
    TEST_P(kvtcEngineTest, EncodeWithALaterSegmentPastTheRopeTableFailsAndKeepsTheSource) {
        const size_t g = config().groupRows;
        const auto seq = static_cast<uint32_t>(rope_end - block_rows); // block 1 starts at the end
        const std::vector<span> chunks{
            {blockFirstRow(1) - g, 2 * g}, // last row group of block 0 + first of block 1
            {0, 2 * planes_ * block_rows}, // whole blocks 0 and 1
        };
        for (const auto &c : chunks) {
            SCOPED_TRACE(testing::Message() << "rows " << c.firstRow << "+" << c.rows);
            EXPECT_EQ(
                runExpectingFailure(NIXL_WRITE, c.firstRow, c.rows, params(seq, addr(plain_))),
                NIXL_ERR_BACKEND);
            expectSourceUnchanged("source after a failed encode with base_addr");
        }

        const auto expected = oracle(blockFirstRow(1) - g, 2 * g, seq0);
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(
            encode(blockFirstRow(1) - g, 2 * g, params(seq0, addr(plain_)), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, blockFirstRow(1) - g, wire));
        ASSERT_NO_FATAL_FAILURE(decode(blockFirstRow(1) - g, 2 * g, params(seq0, addr(decoded_))));
        expectDecodedMatchesOracle(expected, blockFirstRow(1) - g, 2 * g);
    }

    // A one-block decode past the RoPE table ends with NIXL_ERR_BACKEND (never
    // NIXL_ERR_NOT_ALLOWED or NIXL_ERR_NOT_POSTED); the backend keeps working.
    TEST_P(kvtcEngineTest, LegacyDecodePastTheRopeTableFails) {
        const size_t first = blockFirstRow(1);
        const size_t rows = planes_ * block_rows;
        const auto expected = legacyOracle(1, seq0);
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, std::nullopt), wire));

        EXPECT_EQ(runExpectingFailure(NIXL_READ, first, rows, params(rope_end, std::nullopt)),
                  NIXL_ERR_BACKEND);

        ASSERT_NO_FATAL_FAILURE(decode(first, rows, params(seq0, std::nullopt)));
        expectDecodedMatchesOracle(expected, first, rows);
    }

    // With base_addr, a later segment past the table also fails. An encode cannot produce such a
    // slot, so the test supplies zero blobs directly and kvtc_decompress fails.
    TEST_P(kvtcEngineTest, DecodeWithALaterSegmentPastTheRopeTableFails) {
        const size_t g = config().groupRows;
        const size_t first = blockFirstRow(1) - g;
        const auto seq = static_cast<uint32_t>(rope_end - block_rows);
        const std::vector<uint8_t> slot(2 * g * row_bytes, 0);
        ASSERT_EQ(
            cudaMemcpy(
                packed_ + first * row_bytes, slot.data(), slot.size(), cudaMemcpyHostToDevice),
            cudaSuccess);
        EXPECT_EQ(runExpectingFailure(NIXL_READ, first, 2 * g, params(seq, addr(decoded_))),
                  NIXL_ERR_BACKEND);

        const auto expected = oracle(first, 2 * g, seq0);
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(first, 2 * g, params(seq0, addr(plain_)), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));

        ASSERT_NO_FATAL_FAILURE(decode(first, 2 * g, params(seq0, addr(decoded_))));
        expectDecodedMatchesOracle(expected, first, 2 * g);
    }

    // ================================================================ requests in flight

    // Several one-block encodes are posted before any is waited on, each into its own
    // slot; then several decodes; then an encode and a decode in flight together.
    TEST_P(kvtcEngineTest, LegacyBlocksInFlightTogether) {
        const auto p = params(seq0, std::nullopt);
        const size_t rows = planes_ * block_rows;
        const std::vector<size_t> blocks{0, 1, 2, 3};
        std::vector<oracleChunk> expected;
        for (const auto b : blocks) {
            expected.push_back(legacyOracle(b, seq0));
        }
        std::vector<nixlXferReqH *> inflight(blocks.size());
        for (size_t i = 0; i < blocks.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(
                startEncode({{blockFirstRow(blocks[i]), rows}}, p, inflight[i]));
        }
        for (size_t i = 0; i < blocks.size(); ++i) {
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(finishEncode(inflight[i], wire));
            ASSERT_NO_FATAL_FAILURE(
                expectPackedMatchesOracle(expected[i], blockFirstRow(blocks[i]), wire));
        }
        for (size_t i = 0; i < blocks.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(
                startDecode({{blockFirstRow(blocks[i]), rows}}, p, inflight[i]));
        }
        for (size_t i = 0; i < blocks.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(finishDecode(inflight[i]));
            expectDecodedMatchesOracle(expected[i], blockFirstRow(blocks[i]), rows, true);
        }

        // An encode of block 4 and a decode of block 2 in flight together.
        ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
        const auto block4 = legacyOracle(4, seq0);
        nixlXferReqH *enc = nullptr;
        nixlXferReqH *dec = nullptr;
        ASSERT_NO_FATAL_FAILURE(startEncode({{blockFirstRow(4), rows}}, p, enc));
        ASSERT_NO_FATAL_FAILURE(startDecode({{blockFirstRow(2), rows}}, p, dec));
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(finishEncode(enc, wire));
        ASSERT_NO_FATAL_FAILURE(finishDecode(dec));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(block4, blockFirstRow(4), wire));
        expectDecodedMatchesOracle(expected[2], blockFirstRow(2), rows);
    }

    // The same with base_addr and chunks of three row groups, which cut planes and blocks.
    TEST_P(kvtcEngineTest, PartialPlaneChunksInFlightTogether) {
        const size_t stride = 3 * config().groupRows;
        std::vector<span> chunks;
        for (size_t first = 0; first < totalRows_; first += stride) {
            chunks.push_back({first, std::min(stride, totalRows_ - first)});
        }
        std::vector<oracleChunk> expected;
        std::vector<uint16_t> expected_decoded;
        for (const auto &c : chunks) {
            expected.push_back(oracle(c.firstRow, c.rows, seq0));
            expected_decoded.insert(expected_decoded.end(),
                                    expected.back().decoded.begin(),
                                    expected.back().decoded.end());
        }
        const auto enc_params = params(seq0, addr(plain_));
        const auto dec_params = params(seq0, addr(decoded_));
        std::vector<nixlXferReqH *> inflight(chunks.size());
        for (size_t i = 0; i < chunks.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(startEncode({chunks[i]}, enc_params, inflight[i]));
        }
        for (size_t i = 0; i < chunks.size(); ++i) {
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(finishEncode(inflight[i], wire));
            ASSERT_NO_FATAL_FAILURE(
                expectPackedMatchesOracle(expected[i], chunks[i].firstRow, wire));
        }
        expectSourceUnchanged("source after encodes in flight");
        for (size_t i = 0; i < chunks.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(startDecode({chunks[i]}, dec_params, inflight[i]));
        }
        for (size_t i = 0; i < chunks.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(finishDecode(inflight[i]));
        }
        const auto decoded = readDevice<uint16_t>(decoded_, regionBytes_);
        expectSameBytes(decoded, expected_decoded, "buffer vs oracle kvtc_decompress");

        // An encode of chunk 0 and a decode of chunk 1 in flight together.
        ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
        nixlXferReqH *enc = nullptr;
        nixlXferReqH *dec = nullptr;
        ASSERT_NO_FATAL_FAILURE(startEncode({chunks[0]}, enc_params, enc));
        ASSERT_NO_FATAL_FAILURE(startDecode({chunks[1]}, dec_params, dec));
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(finishEncode(enc, wire));
        ASSERT_NO_FATAL_FAILURE(finishDecode(dec));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected[0], chunks[0].firstRow, wire));
        expectDecodedMatchesOracle(expected[1], chunks[1].firstRow, chunks[1].rows);
        expectSourceUnchanged("source after an encode and a decode in flight");
    }

    // ================================================================ several descriptors

    // One request has three one-block descriptor pairs and no base_addr. Every
    // block is encoded at batch_seq_offset into its own slot, the wire size is
    // 3 x compressed_block_bytes, and one decode request restores all three.
    TEST_P(kvtcEngineTest, LegacyRequestWithSeveralBlocks) {
        const auto p = params(seq0, std::nullopt);
        const size_t rows = planes_ * block_rows;
        const std::vector<size_t> blocks{0, 2, 5};
        std::vector<span> spans;
        std::vector<oracleChunk> expected;
        for (const auto b : blocks) {
            spans.push_back({blockFirstRow(b), rows});
            expected.push_back(legacyOracle(b, seq0));
        }
        nixlXferReqH *request = nullptr;
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(startEncode(spans, p, request));
        ASSERT_NO_FATAL_FAILURE(finishEncode(request, wire));
        nixl_mem_list_t mems;
        nixl_b_params_t backend_params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, backend_params), NIXL_SUCCESS);
        size_t expected_wire = 0;
        for (size_t i = 0; i < blocks.size(); ++i) {
            SCOPED_TRACE(blocks[i]);
            // compressed_block_bytes bounds each block (see OneBlockWithoutBase...).
            EXPECT_LE(wireOf(expected[i]),
                      std::stoull(backend_params.at("compressed_block_bytes")));
            expected_wire += wireOf(expected[i]);
            expectSlotMatchesOracle(expected[i]);
        }
        EXPECT_EQ(wire, expected_wire);
        ASSERT_NO_FATAL_FAILURE(startDecode(spans, p, request));
        ASSERT_NO_FATAL_FAILURE(finishDecode(request));
        for (size_t i = 0; i < blocks.size(); ++i) {
            SCOPED_TRACE(blocks[i]);
            expectDecodedMatchesOracle(expected[i], spans[i].firstRow, rows, true);
        }
    }

    // One request with base_addr and three descriptor pairs of different shapes. Each slot holds
    // its segments' blobs, and one decode request restores all of them.
    TEST_P(kvtcEngineTest, RequestWithSeveralDescriptorsOfDifferentShapes) {
        const size_t g = config().groupRows;
        const std::vector<span> spans{
            {blockFirstRow(1) + block_rows - g, 2 * g}, // across the K/V (or block) boundary
            {blockFirstRow(3), 2 * planes_ * block_rows}, // blocks 3 and 4
            {totalRows_ - g, g}, // one-row-group tail
        };
        std::vector<oracleChunk> expected;
        size_t expected_wire = 0;
        for (const auto &s : spans) {
            expected.push_back(oracle(s.firstRow, s.rows, seq0));
            expected_wire += wireOf(expected.back());
        }
        nixlXferReqH *request = nullptr;
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(startEncode(spans, params(seq0, addr(plain_)), request));
        ASSERT_NO_FATAL_FAILURE(finishEncode(request, wire));
        EXPECT_EQ(wire, expected_wire);
        for (size_t i = 0; i < spans.size(); ++i) {
            SCOPED_TRACE(i);
            expectSlotMatchesOracle(expected[i]);
        }
        expectSourceUnchanged("source after a multi-descriptor encode");
        ASSERT_NO_FATAL_FAILURE(startDecode(spans, params(seq0, addr(decoded_)), request));
        ASSERT_NO_FATAL_FAILURE(finishDecode(request));
        for (size_t i = 0; i < spans.size(); ++i) {
            SCOPED_TRACE(i);
            expectDecodedMatchesOracle(expected[i], spans[i].firstRow, spans[i].rows, true);
        }
    }

    // A request with one valid descriptor and another misaligned to the row group fails as a
    // whole with NIXL_ERR_INVALID_PARAM in both directions.
    TEST_P(kvtcEngineTest, RejectsARequestWithOneMisalignedDescriptor) {
        const size_t len = groupBytes();
        const auto attempt = [&](nixl_xfer_op_t op, size_t second_offset) {
            auto *plain_side = op == NIXL_WRITE ? plain_ : decoded_;
            const std::vector<std::pair<uintptr_t, uintptr_t>> pairs{
                {addr(plain_side), addr(packed_)},
                {addr(plain_side) + second_offset, addr(packed_) + second_offset}};
            nixlXferReqH *request = nullptr;
            const auto status =
                createRequest(op, pairs, {len, len}, params(seq0, addr(plain_side)), request);
            if (request) {
                release(request);
            }
            return status;
        };
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op == NIXL_WRITE ? "WRITE" : "READ");
            EXPECT_EQ(attempt(op, 3 * blockBytes()), NIXL_SUCCESS);
            EXPECT_EQ(attempt(op, 3 * blockBytes() + len / 2), NIXL_ERR_INVALID_PARAM);
        }
    }

    // Legacy parameter forms work with and without the trailing newline, and with no parameters.
    TEST_P(kvtcEngineTest, AcceptsLegacyParameterForms) {
        const size_t len = blockBytes();
        for (const std::string p : {"batch_seq_offset=7\n", "batch_seq_offset=7", ""}) {
            SCOPED_TRACE(p);
            expectAccepted(blockBytes(), len, p, p);
        }
    }

    // Single-instance tests on the RopeSinks3 configuration.
    class kvtcSingleConfigTest : public kvtcEngineFixture {
    protected:
        const engineConfig &
        config() const override {
            return engine_configs[1];
        }

        struct peer {
            std::string name;
            std::unique_ptr<nixlAgent> agent;
            nixlBackendH *backend = nullptr;
        };

        // A second agent with its own KVTC backend for `json`.
        nixl_status_t
        makePeer(const std::string &name, const std::filesystem::path &json, peer &out) {
            out.name = name;
            out.agent = std::make_unique<nixlAgent>(name, nixlAgentConfig{});
            return out.agent->createBackend("KVTC",
                                            {{"kvtc_config_path", json.string()},
                                             {"rank_id", rank},
                                             {"cuda_device", "0"},
                                             {"block_size", std::to_string(block_rows)},
                                             {"kv_layout", "token_major"}},
                                            out.backend);
        }

        nixl_status_t
        registerPeer(peer &p) {
            nixl_opt_args_t opts;
            opts.backends = {p.backend};
            nixl_reg_dlist_t regions(VRAM_SEG);
            regions.addDesc(nixlBlobDesc{addr(packed_), regionBytes_, 0, {}});
            regions.addDesc(nixlBlobDesc{addr(decoded_), regionBytes_, 0, {}});
            return p.agent->registerMem(regions, &opts);
        }

        // Decodes the slot of `s` into decoded_ on the peer; returns the final status.
        nixl_status_t
        peerDecode(peer &p, const span &s, const std::string &custom) {
            const size_t offset = s.firstRow * row_bytes;
            nixl_xfer_dlist_t local(VRAM_SEG);
            nixl_xfer_dlist_t remote(VRAM_SEG);
            local.addDesc(nixlBasicDesc{addr(decoded_) + offset, s.rows * row_bytes, 0});
            remote.addDesc(nixlBasicDesc{addr(packed_) + offset, s.rows * row_bytes, 0});
            nixl_opt_args_t opts;
            opts.backends = {p.backend};
            opts.customParam = custom;
            nixlXferReqH *request = nullptr;
            auto status = p.agent->createXferReq(NIXL_READ, local, remote, p.name, request, &opts);
            if (status != NIXL_SUCCESS) {
                return status;
            }
            status = p.agent->postXferReq(request);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
                status = p.agent->getXferStatus(request);
            }
            EXPECT_EQ(p.agent->releaseXferReq(request), NIXL_SUCCESS);
            return status;
        }
    };

    // A chunk encoded by one backend decodes on another agent with the same calibration.
    TEST_F(kvtcSingleConfigTest, ChunkTravelsBetweenEquivalentBackends) {
        const span block{blockFirstRow(1), planes_ * block_rows};
        const auto expected = oracle(block.firstRow, block.rows, seq0);
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(
            encode(block.firstRow, block.rows, params(seq0, addr(plain_)), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, block.firstRow, wire));

        peer same;
        ASSERT_EQ(makePeer("kvtc-unit-same", configPath_, same), NIXL_SUCCESS);
        ASSERT_EQ(registerPeer(same), NIXL_SUCCESS);
        EXPECT_EQ(peerDecode(same, block, params(seq0, addr(decoded_))), NIXL_SUCCESS);
        expectDecodedMatchesOracle(expected, block.firstRow, block.rows);
    }

    // ================================================================ layer-major buffers

    // Token-major remains available as an explicit compatibility layout.
    TEST_P(kvtcEngineTest, ReportsExplicitTokenMajorLayout) {
        nixl_mem_list_t mems;
        nixl_b_params_t params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, params), NIXL_SUCCESS);
        EXPECT_EQ(params.at("kv_layout"), "token_major");
        EXPECT_FALSE(params.contains("num_layers"));
    }

    // With kv_layout=layer_major a block is [plane][layer][token][N / layers] instead of
    // [plane][token][N]. Descriptors and base_addr still index the
    // token-major view of the buffer, so the runtime cuts chunks as before; the plugin gathers a
    // chunk's rows from every layer before encoding and scatters them back after decoding. The
    // wire bytes are those of the same rows in a token-major buffer.
    constexpr size_t test_layers = 4; // N = 32: 8 features per layer

    class kvtcLayerMajorFixture : public kvtcEngineFixture {
    protected:
        nixl_b_params_t
        layoutParams() const override {
            return {};
        }

        std::vector<uint16_t>
        deviceImage(const std::vector<uint16_t> &rows) const override {
            return toLayerMajor(rows);
        }

        // Element (row, feature) of the token-major model at its place in the layer-major
        // buffer: block, plane, layer = feature / H, token, h = feature % H.
        size_t
        layerMajorIndex(size_t row, size_t feature) const {
            constexpr size_t h_count = num_features / test_layers;
            const size_t plane = row / block_rows; // counts planes of all blocks
            const size_t token = row % block_rows;
            const size_t layer = feature / h_count;
            return ((plane * test_layers + layer) * block_rows + token) * h_count +
                feature % h_count;
        }

        std::vector<uint16_t>
        toLayerMajor(const std::vector<uint16_t> &rows) const {
            std::vector<uint16_t> out(rows.size());
            for (size_t r = 0; r < rows.size() / num_features; ++r) {
                for (size_t f = 0; f < num_features; ++f) {
                    out[layerMajorIndex(r, f)] = rows[r * num_features + f];
                }
            }
            return out;
        }

        std::vector<uint16_t>
        toTokenMajor(const std::vector<uint16_t> &image) const {
            std::vector<uint16_t> out(image.size());
            for (size_t r = 0; r < image.size() / num_features; ++r) {
                for (size_t f = 0; f < num_features; ++f) {
                    out[r * num_features + f] = image[layerMajorIndex(r, f)];
                }
            }
            return out;
        }

        // decoded_ read back in the token-major view.
        std::vector<uint16_t>
        decodedRows() {
            return toTokenMajor(readDevice<uint16_t>(decoded_, regionBytes_));
        }

        // Rows [first, first + rows) of the decoded buffer match the oracle, and every other
        // element of the buffer still holds the sentinel.
        void
        expectDecodedRowsMatchOracle(const oracleChunk &expected, size_t first, size_t rows) {
            const auto all = decodedRows();
            const std::vector<uint16_t> chunk(all.begin() + first * num_features,
                                              all.begin() + (first + rows) * num_features);
            expectSameBytes(chunk, expected.decoded, "decoded rows vs oracle kvtc_decompress");
            expectClose(chunk, host_.data() + first * num_features, chunk.size(), "vs original");
            const auto untouched = [](uint16_t v) { return v == 0xa5a5; };
            EXPECT_TRUE(std::all_of(all.begin(), all.begin() + first * num_features, untouched))
                << "decode wrote rows before its chunk";
            EXPECT_TRUE(std::all_of(all.begin() + (first + rows) * num_features, all.end(), untouched))
                << "decode wrote rows after its chunk";
        }

        // A backend on a fresh agent with the fixture's parameters changed by `changes`; an empty
        // value removes the key.
        nixl_status_t
        createWith(const nixl_b_params_t &changes) {
            auto params = backendParams();
            for (const auto &[key, value] : changes) {
                if (value.empty()) {
                    params.erase(key);
                } else {
                    params.insert_or_assign(key, value);
                }
            }
            nixlAgent agent("kvtc-unit-layout", nixlAgentConfig{});
            nixlBackendH *backend = nullptr;
            return agent.createBackend("KVTC", params, backend);
        }
    };

    class kvtcLayerMajorTest : public kvtcLayerMajorFixture,
                               public testing::WithParamInterface<engineConfig> {
    protected:
        const engineConfig &
        config() const override {
            return GetParam();
        }
    };

    class kvtcLayerMajorChunkTest
        : public kvtcLayerMajorFixture,
          public testing::WithParamInterface<std::tuple<engineConfig, chunkCase>> {
    protected:
        const engineConfig &
        config() const override {
            return std::get<0>(GetParam());
        }
    };

    // Fixture sanity: the device image is a permutation that the test can undo.
    TEST_P(kvtcLayerMajorTest, FixtureImageIsAPermutationOfTheRows) {
        const auto image = readDevice<uint16_t>(plain_, regionBytes_);
        EXPECT_NE(image, host_);
        EXPECT_EQ(toTokenMajor(image), host_);
    }

    // The layout is reported; block sizes and granularity keep their token-major values.
    TEST_P(kvtcLayerMajorTest, ReportsTheLayoutAndUnchangedGeometry) {
        nixl_mem_list_t mems;
        nixl_b_params_t params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, params), NIXL_SUCCESS);
        EXPECT_EQ(params.at("kv_layout"), "layer_major");
        EXPECT_EQ(params.at("num_layers"), std::to_string(test_layers));
        EXPECT_EQ(params.at("decoded_block_bytes"), std::to_string(blockBytes()));
        EXPECT_EQ(params.at("granularity_bytes"), std::to_string(groupBytes()));
    }

    // The layer count comes from calibration metadata, not a backend parameter.
    TEST_P(kvtcLayerMajorTest, RejectsInvalidLayoutParams) {
        ASSERT_EQ(createWith({}), NIXL_SUCCESS);
        EXPECT_NE(createWith({{"kv_layout", "bogus"}}), NIXL_SUCCESS);
        EXPECT_EQ(createWith({{"kv_layout", "token_major"}}), NIXL_SUCCESS);
#ifdef HAVE_KVTC_CPU
        EXPECT_EQ(createWith({{"compressor", "cpu"}}), NIXL_SUCCESS);
#endif
    }

    // One block without base_addr: the same blobs as the token-major block, and decode restores
    // the layer-major block.
    TEST_P(kvtcLayerMajorTest, OneBlockWithoutBaseMatchesOracleAndRoundTrips) {
        const size_t first = blockFirstRow(2);
        const size_t rows = planes_ * block_rows;
        const auto expected = legacyOracle(2, seq0);
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, std::nullopt), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));
        ASSERT_NO_FATAL_FAILURE(decode(first, rows, params(seq0, std::nullopt)));
        expectDecodedRowsMatchOracle(expected, first, rows);
        expectSourceUnchanged("source after encode and decode");
    }

    // A chunk of the token-major view encodes like the oracle on those rows, and its decode
    // writes those rows of every layer and nothing else.
    TEST_P(kvtcLayerMajorChunkTest, EncodesLikeTheTokenMajorOracleAndDecodes) {
        const auto [first, rows] =
            std::get<1>(GetParam()).rows(planes_, config().groupRows, totalRows_);
        const auto expected = oracle(first, rows, seq0);

        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, addr(plain_)), wire));
        ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));
        expectPackedUntouchedOutside(first, rows);

        ASSERT_NO_FATAL_FAILURE(decode(first, rows, params(seq0, addr(decoded_))));
        expectDecodedRowsMatchOracle(expected, first, rows);
        expectSourceUnchanged("source after encode and decode");
    }

    // The buffer streamed as chunks of five row groups, as the operations runtime cuts it, and
    // decoded in reverse order, rebuilds the layer-major buffer.
    TEST_P(kvtcLayerMajorTest, StreamedChunksRebuildTheBuffer) {
        const size_t stride = 5 * config().groupRows;
        std::vector<std::pair<size_t, size_t>> chunks;
        for (size_t first = 0; first < totalRows_; first += stride) {
            chunks.emplace_back(first, std::min(stride, totalRows_ - first));
        }
        std::vector<uint16_t> expected_rows;
        for (const auto &[first, rows] : chunks) {
            SCOPED_TRACE(testing::Message() << "encode rows " << first << "+" << rows);
            const auto expected = oracle(first, rows, seq0);
            expected_rows.insert(expected_rows.end(), expected.decoded.begin(), expected.decoded.end());
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(encode(first, rows, params(seq0, addr(plain_)), wire));
            ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, first, wire));
        }
        for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
            SCOPED_TRACE(testing::Message() << "decode rows " << it->first << "+" << it->second);
            ASSERT_NO_FATAL_FAILURE(decode(it->first, it->second, params(seq0, addr(decoded_))));
        }
        expectSameBytes(readDevice<uint16_t>(decoded_, regionBytes_),
                        toLayerMajor(expected_rows),
                        "layer-major buffer vs oracle kvtc_decompress");
    }

    // Chunks of one block encoded and decoded by requests in flight together.
    TEST_P(kvtcLayerMajorTest, ChunksOfOneBlockInFlightTogether) {
        const size_t g = config().groupRows;
        const size_t first = blockFirstRow(1);
        const std::vector<span> spans{{first, g}, {first + g, planes_ * block_rows - g}};
        std::vector<nixlXferReqH *> requests(spans.size());
        for (size_t i = 0; i < spans.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(startEncode({spans[i]}, params(seq0, addr(plain_)), requests[i]));
        }
        oracleChunk whole; // the two chunks' oracle decodes, in row order
        for (size_t i = 0; i < spans.size(); ++i) {
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(finishEncode(requests[i], wire));
            const auto expected = oracle(spans[i].firstRow, spans[i].rows, seq0);
            ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, spans[i].firstRow, wire));
            whole.decoded.insert(whole.decoded.end(), expected.decoded.begin(), expected.decoded.end());
        }
        for (size_t i = 0; i < spans.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(startDecode({spans[i]}, params(seq0, addr(decoded_)), requests[i]));
        }
        for (auto *request : requests) {
            ASSERT_NO_FATAL_FAILURE(finishDecode(request));
        }
        expectDecodedRowsMatchOracle(whole, first, planes_ * block_rows);
    }

    TEST_P(kvtcLayerMajorTest, BatchDecodesFullBlocksAndScattersLayers) {
        std::vector<span> blocks;
        for (size_t block = 0; block < buffer_blocks; ++block) {
            const size_t first = blockFirstRow(block);
            blocks.push_back({first, planes_ * block_rows});
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(
                encode(first, planes_ * block_rows, params(0, addr(plain_)), wire));
        }
        std::ranges::reverse(blocks);
        ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
        nixlXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(startDecode(blocks, params(0, addr(decoded_)), request));
        ASSERT_NO_FATAL_FAILURE(finishDecode(request));
        expectSameBytes(readDevice<uint16_t>(decoded_, regionBytes_),
                        toLayerMajor(oracle(0, totalRows_, 0).decoded),
                        "batched layer-major decode vs oracle");
    }

    TEST_P(kvtcLayerMajorTest, DecodesFromTheDestinationItself) {
        const auto block_bytes = planes_ * block_rows * row_bytes;
        std::vector<size_t> wire_bytes(buffer_blocks);
        std::vector<uint16_t> decoded_rows;
        for (size_t block = 0; block < buffer_blocks; ++block) {
            const auto first = blockFirstRow(block);
            ASSERT_NO_FATAL_FAILURE(encode(first,
                                           planes_ * block_rows,
                                           params(17, addr(plain_)) + "storage_alignment=1",
                                           wire_bytes[block]));
            size_t expected_wire = 0;
            for (size_t plane = 0; plane < planes_; ++plane) {
                const bool key = planes_ == 2 && plane == 0;
                const auto blob = oracleCompress(key, first + plane * block_rows, block_rows, 0);
                expected_wire += blob.size();
                const auto rows = oracleDecompress(key, blob, block_rows, 0);
                decoded_rows.insert(decoded_rows.end(), rows.begin(), rows.end());
            }
            EXPECT_EQ(wire_bytes[block], expected_wire);
        }

        nixlXferReqH *request = nullptr;
        const auto base = params(29, addr(decoded_));
        EXPECT_EQ(createRequest(NIXL_READ,
                                addr(decoded_),
                                addr(decoded_),
                                block_bytes,
                                base + "in_place_wire_bytes=" + std::to_string(wire_bytes[0] + 1),
                                request),
                  NIXL_ERR_INVALID_PARAM);

        std::vector<std::vector<size_t>> batches{{0}, {4, 1, 5, 0}, {}};
        for (size_t block = buffer_blocks; block-- > 0;) {
            batches.back().push_back(block);
        }
        const auto decoded = toLayerMajor(decoded_rows);
        const size_t block_elements = block_bytes / sizeof(uint16_t);
        for (const auto &batch : batches) {
            ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
            std::vector<uint16_t> expected(decoded.size(), 0xa5a5);
            std::vector<std::pair<uintptr_t, uintptr_t>> pairs;
            std::vector<size_t> lengths;
            auto custom = base + "in_place_wire_bytes=";
            for (const size_t block : batch) {
                const auto offset = block * block_bytes;
                const auto output = addr(decoded_) + offset;
                ASSERT_EQ(cudaMemcpy(reinterpret_cast<void *>(output),
                                     reinterpret_cast<void *>(addr(packed_) + offset),
                                     wire_bytes[block],
                                     cudaMemcpyDeviceToDevice),
                          cudaSuccess);
                pairs.emplace_back(output, output);
                lengths.push_back(block_bytes);
                custom += std::to_string(wire_bytes[block]) + ",";
                const auto first = block * block_elements;
                std::copy_n(decoded.begin() + first, block_elements, expected.begin() + first);
            }
            custom.pop_back();
            ASSERT_EQ(createRequest(NIXL_READ, pairs, lengths, custom, request), NIXL_SUCCESS);
            ASSERT_EQ(run(request), NIXL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(release(request));
            expectSameBytes(readDevice<uint16_t>(decoded_, regionBytes_),
                            expected,
                            "aliased layer-major decode leaves the gaps intact");
        }

        // Direct KVTC requests may be aligned for BF16 but not for blocked decoder scratch.
        const auto unaligned = addr(decoded_) + sizeof(uint16_t);
        auto *output = reinterpret_cast<std::byte *>(unaligned);
        ASSERT_EQ(cudaMemcpy(output, packed_, wire_bytes[0], cudaMemcpyDeviceToDevice),
                  cudaSuccess);
        ASSERT_EQ(createRequest(NIXL_READ,
                                unaligned,
                                unaligned,
                                block_bytes,
                                "in_place_wire_bytes=" + std::to_string(wire_bytes[0]),
                                request),
                  NIXL_SUCCESS);
        ASSERT_EQ(run(request), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(release(request));
        expectSameBytes(readDevice<uint16_t>(output, block_bytes),
                        std::vector<uint16_t>(decoded.begin(), decoded.begin() + block_elements),
                        "aliased decode uses ordinary workspace for an unaligned destination");
    }

#ifdef HAVE_KVTC_GDS_OPERATIONS_TEST
    TEST_P(kvtcLayerMajorTest, WholeBlockStorageRoundTrip) {
        const auto *directory = std::getenv("NIXL_GDS_TEST_DIR");
        if (!directory) {
            GTEST_SKIP() << "Set NIXL_GDS_TEST_DIR to exercise the KVTC GDS_MT path";
        }
        struct temporaryFile {
            std::string path;
            int fd = -1;
            ~temporaryFile() {
                if (fd >= 0) {
                    close(fd);
                    unlink(path.c_str());
                }
            }
        } file{(std::filesystem::path(directory) / "nixl-kvtc-XXXXXX").string()};
        file.fd = mkostemp(file.path.data(), O_DIRECT);
        ASSERT_GE(file.fd, 0);

        constexpr size_t block = 4096; // V-only and K+V calibrations both support this extent.
        constexpr size_t bytes = 33 * block; // Multiple I/O groups and a partial decode tail.
        constexpr size_t pool_bytes = bytes + block;
        constexpr size_t stored_bytes = 4 * block + bytes;
        ASSERT_EQ(ftruncate(file.fd, stored_bytes), 0);

        void *allocation = nullptr;
        ASSERT_EQ(cudaMalloc(&allocation, pool_bytes + block - 1), cudaSuccess);
        const std::unique_ptr<void, decltype(&cudaFree)> memory(allocation, cudaFree);
        const auto base = (reinterpret_cast<uintptr_t>(memory.get()) + block - 1) & ~(block - 1);
        auto *source_pages = reinterpret_cast<std::byte *>(base + block);
        std::vector<uint16_t> source(bytes / sizeof(uint16_t));
        for (size_t i = 0; i < source.size(); ++i) {
            source[i] = host_[i % host_.size()];
        }
        ASSERT_EQ(cudaMemcpy(source_pages, source.data(), bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);

        nixlAgent agent("kvtc-gds-test", nixlAgentConfig{});
        nixlBackendH *transport = nullptr;
        const auto *type = std::getenv("NIXL_KVTC_GDS_BACKEND");
        const std::string backend = type ? type : "GDS_MT";
        const nixl_b_params_t transport_params =
            backend == "GDS_MT" ? nixl_b_params_t{{"thread_count", "2"}} : nixl_b_params_t{};
        ASSERT_EQ(agent.createBackend(backend, transport_params, transport), NIXL_SUCCESS);
        nixlBackendH *codec = nullptr;
        auto config = backendParams();
        config["block_size"] = std::to_string(block / (planes_ * row_bytes));
        config["decode_batch_size"] = "16";
        ASSERT_EQ(agent.createBackend("KVTC", config, codec), NIXL_SUCCESS);
        nixl_reg_dlist_t buffer(VRAM_SEG), disk(FILE_SEG);
        buffer.addDesc(nixlBlobDesc{base, pool_bytes, 0});
        disk.addDesc(nixlBlobDesc{0, stored_bytes, static_cast<uint64_t>(file.fd)});
        ASSERT_EQ(agent.registerMem(buffer), NIXL_SUCCESS);
        ASSERT_EQ(agent.registerMem(disk), NIXL_SUCCESS);
        nixlOperationsAgent ops({.agent = &agent, .backends = {{"KVTC", codec}}});
        nixl_xfer_dlist_t stored(FILE_SEG);
        stored.addDesc(disk[0]);

        auto transfer = [&](nixl_xfer_op_t operation, uintptr_t addr, nixl_status_t expected) {
            using namespace nixl::ops;
            nixl_xfer_dlist_t plain(VRAM_SEG);
            plain.addDesc({addr, bytes, 0});
            const op_xfer_t step{};
            const backendSpecificCfg cfg{
                codec,
                {{"base_addr", std::to_string(base)}, {"base_len", std::to_string(pool_bytes)}}};
            nixl_operations_opt_args_t options;
            options.ops = operation == NIXL_WRITE ?
                op_element_list_t{opElement{compression::op_compress_lossy_t{}, cfg}, step} :
                op_element_list_t{step, opElement{compression::op_decompress_lossy_t{}, cfg}};
            nixlOperationsXferReqH *request = nullptr;
            ASSERT_EQ(ops.createXferReq(operation, plain, stored, "kvtc-gds-test", request, &options),
                      NIXL_SUCCESS);
            auto status = ops.postXferReq(request);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
                status = ops.getXferStatus(request);
                std::this_thread::yield();
            }
            EXPECT_EQ(status, expected);
            EXPECT_EQ(ops.releaseXferReq(request), NIXL_SUCCESS);
        };
        ASSERT_NO_FATAL_FAILURE(transfer(NIXL_WRITE, base + block, NIXL_SUCCESS));
        expectSameBytes(readDevice<uint16_t>(source_pages, bytes),
                        source,
                        "WRITE preserves VRAM source");

        nixlOperations::storageHeader header;
        const int metadata_fd = open(file.path.c_str(), O_RDONLY);
        ASSERT_GE(metadata_fd, 0);
        const auto read_bytes = pread(metadata_fd, &header, sizeof(header), 0);
        std::vector<std::byte> image(bytes);
        bool valid_image = read_bytes == static_cast<ssize_t>(sizeof(header));
        size_t offset = nixlOperations::aligned_storage_header_bytes;
        for (size_t i = 0; i < bytes / block; ++i) {
            const auto wire = le32toh(header.chunks[i].wireBytesAndRaw);
            valid_image = valid_image && le32toh(header.chunks[i].plainBytes) == block &&
                wire > 0 && wire < block &&
                pread(metadata_fd, image.data() + i * block, wire, offset) ==
                    static_cast<ssize_t>(wire);
            offset += block;
        }
        close(metadata_fd);
        ASSERT_TRUE(valid_image) << "Writer must emit one compressed chunk per block";
        EXPECT_EQ(le16toh(header.version), nixlOperations::whole_block_storage_header_version);
        EXPECT_EQ(le16toh(header.headerBytes), nixlOperations::aligned_storage_header_bytes);
        EXPECT_EQ(header.chunks[bytes / block].plainBytes, 0);

        // Decode the actual file frames through the native, non-aliased codec for reference.
        void *native_buffer = nullptr;
        ASSERT_EQ(cudaMalloc(&native_buffer, bytes), cudaSuccess);
        const std::unique_ptr<void, decltype(&cudaFree)> native_memory(native_buffer, cudaFree);
        const auto native_addr = reinterpret_cast<uintptr_t>(native_memory.get());
        ASSERT_EQ(cudaMemcpy(native_buffer, image.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        nixl_reg_dlist_t native_registration(VRAM_SEG);
        native_registration.addDesc(nixlBlobDesc{native_addr, bytes, 0});
        nixl_opt_args_t native_options;
        native_options.backends = {codec};
        ASSERT_EQ(agent.registerMem(native_registration, &native_options), NIXL_SUCCESS);
        nixl_xfer_dlist_t targets(VRAM_SEG), inputs(VRAM_SEG);
        for (size_t i = 0; i < bytes; i += block) {
            targets.addDesc({base + block + i, block, 0});
            inputs.addDesc({native_addr + i, block, 0});
        }
        // No base range: each full-block descriptor starts at logical position zero.
        native_options.skipDescMerge = true;
        nixlXferReqH *native_read = nullptr;
        ASSERT_EQ(agent.createXferReq(NIXL_READ,
                                      targets,
                                      inputs,
                                      "kvtc-gds-test",
                                      native_read,
                                      &native_options),
                  NIXL_SUCCESS);
        ASSERT_EQ(agent.postXferReq(native_read), NIXL_IN_PROG);
        auto status = agent.getXferStatus(native_read);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            status = agent.getXferStatus(native_read);
        }
        ASSERT_EQ(status, NIXL_SUCCESS);
        ASSERT_EQ(agent.releaseXferReq(native_read), NIXL_SUCCESS);
        ASSERT_EQ(agent.deregisterMem(native_registration, &native_options), NIXL_SUCCESS);
        const auto reference = readDevice<uint16_t>(source_pages, bytes);
        auto *output = reinterpret_cast<std::byte *>(base);
        ASSERT_EQ(cudaMemset(output, sentinel, pool_bytes), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(transfer(NIXL_READ, base, NIXL_SUCCESS));
        expectSameBytes(readDevice<uint16_t>(output, bytes), reference, "relocated slot-free GDS read");
        expectSameBytes(readDevice<uint16_t>(output + bytes, block),
                        std::vector<uint16_t>(block / sizeof(uint16_t), 0xa5a5),
                        "relocated read leaves the neighboring page untouched");

        header.version = htole16(nixlOperations::storage_header_version);
        const int old_header_fd = open(file.path.c_str(), O_WRONLY);
        ASSERT_GE(old_header_fd, 0);
        const auto written = pwrite(old_header_fd, &header, sizeof(header), 0);
        close(old_header_fd);
        ASSERT_EQ(written, static_cast<ssize_t>(sizeof(header)));
        ASSERT_NO_FATAL_FAILURE(transfer(NIXL_READ, base, NIXL_ERR_INVALID_PARAM));
        EXPECT_EQ(agent.deregisterMem(disk), NIXL_SUCCESS);
        EXPECT_EQ(agent.deregisterMem(buffer), NIXL_SUCCESS);
    }
#endif

    std::string
    configName(const testing::TestParamInfo<engineConfig> &info) {
        return info.param.name;
    }

    std::string
    chunkName(const testing::TestParamInfo<std::tuple<engineConfig, chunkCase>> &info) {
        return std::string(std::get<0>(info.param).name) + "_" + std::get<1>(info.param).name;
    }

    INSTANTIATE_TEST_SUITE_P(kvtc, kvtcEngineTest, testing::ValuesIn(engine_configs), configName);
    INSTANTIATE_TEST_SUITE_P(kvtc,
                             kvtcChunkTest,
                             testing::Combine(testing::ValuesIn(engine_configs),
                                              testing::ValuesIn(chunk_cases)),
                             chunkName);
    INSTANTIATE_TEST_SUITE_P(kvtc, kvtcLayerMajorTest, testing::ValuesIn(engine_configs), configName);
    INSTANTIATE_TEST_SUITE_P(kvtc,
                             kvtcLayerMajorChunkTest,
                             testing::Combine(testing::ValuesIn(engine_configs),
                                              testing::ValuesIn(chunk_cases)),
                             chunkName);

} // namespace
} // namespace nixl::kvtc::test
