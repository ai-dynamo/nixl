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
// one plane of one block, kvtc_streaming_design.md section 4.4) it calls kvtc_compress itself on a
// copy of those rows, with the expected calibration and sequence position, and requires the
// plugin's packed bytes to equal the oracle blobs back to back.
//
// Each test says whether it is expected GREEN on today's plugin or RED until the streaming
// feature (row-group granularity, base_addr, segment walk, encode from a copy) exists.

#include "nixl.h"
#include "kvtc_test_calibration.h"
#include "../../common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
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
    constexpr size_t header_bytes = 32; // chunk header on the base_addr path (design 4.5)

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
            ASSERT_EQ(agent_->createBackend("KVTC",
                                            {{"kvtc_config_path", configPath_.string()},
                                             {"rank_id", rank},
                                             {"cuda_device", "0"},
                                             {"block_size", std::to_string(block_rows)}},
                                            backend_),
                      NIXL_SUCCESS);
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
            ASSERT_EQ(cudaMemcpy(plain_, host_.data(), regionBytes_, cudaMemcpyHostToDevice),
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
                                   static_cast<uint32_t>(seq + block * block_rows + in_plane)});
                }
                ++out.back().rows;
            }
            return out;
        }

        // ------------------------------------------------------------ oracle

        const kvtc_config_t *
        calibration(bool key) const {
            return key ? keyConfig_.get() : valueConfig_.get();
        }

        size_t
        blobBytes(bool key, size_t rows) const {
            return kvtc_compressed_size_in_bytes(calibration(key), rows);
        }

        std::vector<uint8_t>
        oracleCompress(bool key, size_t first_row, size_t rows, uint32_t seq) {
            const size_t plain_bytes = rows * row_bytes;
            const size_t out_bytes = blobBytes(key, rows);
            void *input = nullptr;
            void *bounce = nullptr;
            void *output = nullptr;
            std::vector<uint8_t> blob(out_bytes);
            EXPECT_EQ(cudaMalloc(&input, plain_bytes), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&bounce, rows * sum_pca * 2), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&output, out_bytes), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(input,
                                 host_.data() + first_row * num_features,
                                 plain_bytes,
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            EXPECT_EQ(
                kvtc_compress(
                    calibration(key), input, bounce, output, rows, seq, stream_, cublas_.get()),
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
            void *input = nullptr;
            void *bounce = nullptr;
            void *output = nullptr;
            std::vector<uint16_t> plain(rows * num_features);
            EXPECT_EQ(cudaMalloc(&input, blob.size()), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&bounce, rows * sum_pca * 2), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&output, rows * row_bytes), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(input, blob.data(), blob.size(), cudaMemcpyHostToDevice),
                      cudaSuccess);
            EXPECT_EQ(
                kvtc_decompress(
                    calibration(key), input, bounce, output, rows, seq, stream_, cublas_.get()),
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
            EXPECT_EQ(cudaMalloc(&bounce, rows * sum_pca * 2), cudaSuccess);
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

        // ------------------------------------------------------------ chunk header (4.5)

        // Compressed size of one call as fixed + rows * perRow, derived from the oracle's affine
        // size function the way the design specifies (from S+1 and S+2 rows).
        std::pair<uint64_t, uint64_t>
        planeSizes(bool key) const {
            const size_t s = config().sinkTokens;
            const uint64_t per_row = blobBytes(key, s + 2) - blobBytes(key, s + 1);
            return {blobBytes(key, s + 1) - (s + 1) * per_row, per_row};
        }

        // FNV-1a 64 over N, S, T, planes, value sizes and (two planes) key sizes, as u64 LE.
        uint64_t
        fingerprint() const {
            std::vector<uint64_t> values{num_features, config().sinkTokens, block_rows, planes_};
            const auto value = planeSizes(false);
            values.insert(values.end(), {value.first, value.second});
            if (planes_ == 2) {
                const auto key = planeSizes(true);
                values.insert(values.end(), {key.first, key.second});
            }
            uint64_t h = 14695981039346656037ULL;
            for (const auto v : values) {
                for (int i = 0; i < 8; ++i) {
                    h ^= (v >> (8 * i)) & 0xff;
                    h *= 1099511628211ULL;
                }
            }
            return h;
        }

        // The 32 header bytes expected for rows [first_row, first_row + rows) of a buffer
        // anchored at its start with batch_seq_offset `seq`.
        std::vector<uint8_t>
        expectedHeader(size_t first_row, size_t rows, uint32_t seq) const {
            std::vector<uint8_t> out;
            const auto put = [&out](uint64_t v, int bytes) {
                for (int i = 0; i < bytes; ++i) {
                    out.push_back(static_cast<uint8_t>(v >> (8 * i)));
                }
            };
            const size_t block = first_row / (planes_ * block_rows);
            const size_t in_block = first_row % (planes_ * block_rows);
            out.insert(out.end(), {'N', 'X', 'K', 'V'});
            put(1, 2); // version
            put(planes_, 2);
            put(fingerprint(), 8);
            put(seq + block * block_rows + in_block % block_rows, 4);
            put(in_block, 4); // plane * T + row
            put(rows * row_bytes, 8);
            EXPECT_EQ(out.size(), header_bytes);
            return out;
        }

        struct oracleChunk {
            size_t firstRow = 0;
            size_t rows = 0;
            std::vector<uint8_t> header; // empty without base_addr
            std::vector<expectedSegment> segments;
            std::vector<uint8_t> packed; // oracle blobs back to back
            std::vector<uint16_t> decoded; // oracle decompression of those blobs, row order
        };

        // A chunk encoded with base_addr = the buffer start: header, then the oracle blobs.
        oracleChunk
        oracle(size_t first_row, size_t rows, uint32_t seq) {
            oracleChunk out;
            out.firstRow = first_row;
            out.rows = rows;
            out.header = expectedHeader(first_row, rows, seq);
            out.segments = expectedSegments(first_row, rows, seq);
            for (const auto &s : out.segments) {
                const auto blob = oracleCompress(s.key, s.firstRow, s.rows, s.seq);
                EXPECT_EQ(blob.size(), blobBytes(s.key, s.rows));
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
        static std::string
        params(uint32_t seq, std::optional<uintptr_t> base) {
            std::string out;
            if (base) {
                out += "base_addr=" + std::to_string(*base) + "\n";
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
            out = nullptr;
            const auto status = agent_->createXferReq(op, local, remote, self, out, &opts);
            if (status == NIXL_SUCCESS) {
                requests_.push_back(out);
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

        // Waits for a posted encode, returns its telemetry wire size and releases it.
        void
        finishEncode(nixlXferReqH *request, size_t &wire) {
            ASSERT_EQ(waitFor(request), NIXL_SUCCESS);
            nixl_xfer_telem_t telemetry{};
            ASSERT_EQ(agent_->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
            wire = telemetry.totalBytes;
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
            ASSERT_NO_FATAL_FAILURE(release(request));
        }

        // Runs one encode to completion and returns the wire size reported by telemetry.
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

        // Header (with base_addr) plus the blobs.
        static size_t
        wireOf(const oracleChunk &expected) {
            return expected.header.size() + expected.packed.size();
        }

        // Checks that the chunk's slot holds the header (with base_addr) and the oracle blobs back
        // to back, and that the rest of the slot still holds the sentinel.
        void
        expectSlotMatchesOracle(const oracleChunk &expected) {
            size_t blobs = 0;
            for (const auto &s : expected.segments) {
                blobs += blobBytes(s.key, s.rows);
            }
            EXPECT_EQ(expected.packed.size(), blobs);
            auto want = expected.header;
            want.insert(want.end(), expected.packed.begin(), expected.packed.end());
            const auto slot = readDevice<uint8_t>(packed_ + expected.firstRow * row_bytes,
                                                  expected.rows * row_bytes);
            ASSERT_LE(want.size(), slot.size());
            const std::vector<uint8_t> head(slot.begin(), slot.begin() + want.size());
            if (!expected.header.empty()) {
                const std::vector<uint8_t> header(slot.begin(), slot.begin() + header_bytes);
                expectSameBytes(header, expected.header, "slot header vs expected header");
            }
            expectSameBytes(head, want, "slot vs header + oracle blobs");
            EXPECT_TRUE(std::all_of(slot.begin() + want.size(), slot.end(), [](uint8_t v) {
                return v == sentinel;
            })) << "encode wrote past header + blobs";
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
            expectSameBytes(readDevice<uint16_t>(plain_, regionBytes_), host_, what);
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
            auto out = oracle(blockFirstRow(block),
                              planes_ * block_rows,
                              seq - static_cast<uint32_t>(block * block_rows));
            out.header.clear();
            return out;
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
        std::unique_ptr<kvtc_cublas_t, cublasDeleter> cublas_;
        gtest::ScopedEnv env_;
        std::unique_ptr<nixlAgent> agent_;
        nixlBackendH *backend_ = nullptr;
        nixl_opt_args_t hints_{};
        std::vector<nixlXferReqH *> requests_;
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

    // GREEN today: everything except granularity_bytes is unchanged by the feature.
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
    }

    // RED until the feature: granularity is one row group, g * 2N, instead of one block.
    TEST_P(kvtcEngineTest, AdvertisesOneRowGroupAsGranularity) {
        nixl_mem_list_t mems;
        nixl_b_params_t params;
        ASSERT_EQ(agent_->getBackendParams(backend_, mems, params), NIXL_SUCCESS);
        EXPECT_EQ(params.at("granularity_bytes"), std::to_string(groupBytes()));
    }

    // GREEN: fixture sanity. The oracle's bytes depend on the position (RoPE) and, with two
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

    // GREEN: fixture sanity. Decompressing the oracle's own blobs, for every segmentation the
    // RED tests use, reproduces the original data within the tolerance those tests apply.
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

    // ================================================================ today's contract

    // GREEN today: one block without base_addr is K blob then V blob at batch_seq_offset (only V
    // for a null key calibration), the wire size is compressed_block_bytes, and decode restores
    // the data.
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
        EXPECT_EQ(std::to_string(wire), backend_params.at("compressed_block_bytes"));

        ASSERT_NO_FATAL_FAILURE(decode(first, rows, params(seq0, std::nullopt)));
        expectDecodedMatchesOracle(expected, first, rows);
    }

    // RED until the feature: encoding must not modify the caller's source buffer (today
    // kvtc_compress runs in place on it and leaves it mean-centred and RoPE-removed).
    TEST_P(kvtcEngineTest, EncodeLeavesTheSourceUnchanged) {
        size_t wire = 0;
        ASSERT_NO_FATAL_FAILURE(encode(0, planes_ * block_rows, params(seq0, std::nullopt), wire));
        expectSameBytes(readDevice<uint16_t>(plain_, regionBytes_), host_, "source after encode");

        ASSERT_NO_FATAL_FAILURE(encode(0, totalRows_, params(seq0, addr(plain_)), wire));
        expectSameBytes(readDevice<uint16_t>(plain_, regionBytes_),
                        host_,
                        "source after an encode with base_addr");
    }

    // GREEN today: without base_addr a chunk must be exactly one block.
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

    // RED until the feature (today base_addr is an unknown parameter and the chunk is not one
    // block, so request creation fails). With base_addr, the packed slot holds the oracle blob of
    // every segment back to back, positions follow batch_seq_offset + block * T + row (checked
    // through the RoPE calibrations), the wire size is their total, and a decode anchored at the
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

    // ================================================================ streaming a buffer

    // RED until the feature. A buffer of several blocks is encoded as a sequence of chunks of
    // five row groups (cutting planes and blocks at varying rows), each into its own slot; the
    // chunks are then decoded in reverse order into a second buffer anchored at that buffer's own
    // base_addr. The result matches the oracle's decompression of every expected segment and the
    // original data within tolerance.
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
    // that the faulty one returns NIXL_ERR_INVALID_PARAM at request creation, for encode and
    // decode. Today every request carrying base_addr already returns NIXL_ERR_INVALID_PARAM
    // because base_addr is an unknown key, so the rejections alone would pass for the wrong
    // reason; the accepted control makes each of these tests RED until the feature exists.

    // RED until the feature.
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

    // RED until the feature.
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

    // RED until the feature.
    TEST_P(kvtcEngineTest, RejectsLengthNotAMultipleOfTheRowGroup) {
        const auto write = params(seq0, addr(plain_));
        const auto read = params(seq0, addr(decoded_));
        expectAccepted(0, 2 * groupBytes(), write, read);
        expectRejected(0, groupBytes() + groupBytes() / 2, write, read);
        expectRejected(0, groupBytes() / 2, write, read);
    }

    // RED until the feature (the controls carry base_addr). Malformed values, duplicated keys and
    // unknown keys are caller errors.
    TEST_P(kvtcEngineTest, RejectsMalformedDuplicatedOrUnknownParams) {
        const auto base = std::to_string(addr(plain_));
        const auto len = groupBytes();
        const auto dbase = std::to_string(addr(decoded_));
        // The runtime's form (trailing newline, map order) ...
        expectAccepted(0, len, params(7, addr(plain_)), params(7, addr(decoded_)));
        expectAccepted(0, len, "base_addr=" + base + "\n", "base_addr=" + dbase + "\n");
        // ... and the same without the trailing newline, in either order.
        expectAccepted(0,
                       len,
                       "base_addr=" + base + "\nbatch_seq_offset=7",
                       "base_addr=" + dbase + "\nbatch_seq_offset=7");
        expectAccepted(0,
                       len,
                       "batch_seq_offset=7\nbase_addr=" + base,
                       "batch_seq_offset=7\nbase_addr=" + dbase);
        expectAccepted(0, len, "base_addr=" + base, "base_addr=" + dbase);
        // Hexadecimal with a 0x prefix, as the common parameter parser takes it.
        const auto hex = [](uintptr_t value) {
            std::ostringstream out;
            out << "0x" << std::hex << value;
            return out.str();
        };
        expectAccepted(0,
                       len,
                       "base_addr=" + hex(addr(plain_)) + "\nbatch_seq_offset=0x7",
                       "base_addr=" + hex(addr(decoded_)) + "\nbatch_seq_offset=0x7");

        const std::vector<std::string> bad{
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

    // RED until the feature.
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

    // GREEN: premise of the post-time tests. kvtc rejects a call whose rows reach past the RoPE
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

    // GREEN today: a one-block encode whose positions are past the RoPE table is accepted at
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

    // RED until the feature. With base_addr, a chunk whose first segment is inside the RoPE table
    // and whose later segment is past it: creation succeeds, the encode fails with
    // NIXL_ERR_BACKEND after the first segment was already compressed, and the whole source is
    // still intact (the property that makes the runtime's raw fallback safe). The backend then
    // keeps working.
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

    // GREEN today: a one-block decode past the RoPE table ends with NIXL_ERR_BACKEND (never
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

    // RED until the feature: the same with base_addr, the later segment past the table. An encode
    // cannot produce such a slot (it fails), so the test writes the header the decoder expects,
    // followed by zero blobs: the header check passes and kvtc_decompress fails.
    TEST_P(kvtcEngineTest, DecodeWithALaterSegmentPastTheRopeTableFails) {
        const size_t g = config().groupRows;
        const size_t first = blockFirstRow(1) - g;
        const auto seq = static_cast<uint32_t>(rope_end - block_rows);
        auto slot = expectedHeader(first, 2 * g, seq);
        slot.resize(2 * g * row_bytes, 0);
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

    // ================================================================ requests in flight (4.9)

    // GREEN today: several one-block encodes posted before any is waited on, each into its own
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

    // RED until the feature: the same with base_addr and chunks of three row groups, which cut
    // planes and blocks; the scratch copy must stay correct with many requests queued.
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

    // ================================================================ chunk header (4.5, 4.6)

    // RED until the feature. A decode whose expected header differs from the one in the slot ends
    // with NIXL_ERR_MISMATCH (from post or from a later poll), writes nothing to the destination,
    // and the backend then decodes the correct request.
    TEST_P(kvtcEngineTest, DecodeRejectsAMismatchedHeader) {
        const size_t g = config().groupRows;
        const span chunk{blockFirstRow(1) + g, 2 * g};
        const span other{blockFirstRow(3), 2 * g};
        const auto good = params(seq0, addr(decoded_));
        const auto expected = oracle(chunk.firstRow, chunk.rows, seq0);

        const auto expectMismatch = [&](const std::vector<span> &spans, const std::string &custom) {
            ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
            nixlXferReqH *request = nullptr;
            ASSERT_EQ(createSpans(NIXL_READ, spans, custom, request), NIXL_SUCCESS) << custom;
            EXPECT_EQ(run(request), NIXL_ERR_MISMATCH);
            EXPECT_NE(waitFor(request), NIXL_IN_PROG);
            ASSERT_NO_FATAL_FAILURE(release(request));
            const auto all = readDevice<uint8_t>(decoded_, regionBytes_);
            EXPECT_TRUE(std::all_of(all.begin(), all.end(), [](uint8_t v) {
                return v == sentinel;
            })) << "a rejected decode wrote to the destination";
        };
        const auto encodeChunk = [&] {
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(
                encode(chunk.firstRow, chunk.rows, params(seq0, addr(plain_)), wire));
            ASSERT_NO_FATAL_FAILURE(expectPackedMatchesOracle(expected, chunk.firstRow, wire));
        };
        const auto expectRecovered = [&] {
            ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(encodeChunk());
            ASSERT_NO_FATAL_FAILURE(decode(chunk.firstRow, chunk.rows, good));
            expectDecodedMatchesOracle(expected, chunk.firstRow, chunk.rows);
        };

        ASSERT_NO_FATAL_FAILURE(encodeChunk());
        {
            SCOPED_TRACE("(a) batch_seq_offset + 1");
            ASSERT_NO_FATAL_FAILURE(expectMismatch({chunk}, params(seq0 + 1, addr(decoded_))));
            ASSERT_NO_FATAL_FAILURE(expectRecovered());
        }
        {
            SCOPED_TRACE("(b) base_addr one block lower");
            ASSERT_NO_FATAL_FAILURE(
                expectMismatch({chunk}, params(seq0, addr(decoded_) - blockBytes())));
            ASSERT_NO_FATAL_FAILURE(expectRecovered());
        }
        if (planes_ == 2) {
            SCOPED_TRACE("(c) base_addr one plane lower");
            ASSERT_NO_FATAL_FAILURE(
                expectMismatch({chunk}, params(seq0, addr(decoded_) - block_rows * row_bytes)));
            ASSERT_NO_FATAL_FAILURE(expectRecovered());
        }
        {
            SCOPED_TRACE("(d) decode only the first of the two encoded row groups");
            ASSERT_NO_FATAL_FAILURE(expectMismatch({{chunk.firstRow, g}}, good));
            ASSERT_NO_FATAL_FAILURE(expectRecovered());
        }
        {
            SCOPED_TRACE("(e) slot overwritten with random bytes");
            std::mt19937 random(99);
            std::vector<uint8_t> junk(chunk.rows * row_bytes);
            std::ranges::generate(junk, [&random] { return static_cast<uint8_t>(random()); });
            ASSERT_EQ(cudaMemcpy(packed_ + chunk.firstRow * row_bytes,
                                 junk.data(),
                                 junk.size(),
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(expectMismatch({chunk}, good));
            ASSERT_NO_FATAL_FAILURE(expectRecovered());
        }
        {
            SCOPED_TRACE("(f) a whole block encoded without base_addr, decoded with it");
            const span block{blockFirstRow(1), planes_ * block_rows};
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(
                encode(block.firstRow, block.rows, params(seq0, std::nullopt), wire));
            ASSERT_NO_FATAL_FAILURE(expectMismatch({block}, good));
            ASSERT_NO_FATAL_FAILURE(expectRecovered());
        }
        {
            SCOPED_TRACE("(g) two descriptors, only the second slot corrupted");
            nixlXferReqH *request = nullptr;
            size_t wire = 0;
            ASSERT_NO_FATAL_FAILURE(
                startEncode({chunk, other}, params(seq0, addr(plain_)), request));
            ASSERT_NO_FATAL_FAILURE(finishEncode(request, wire));
            uint8_t byte = 0;
            auto *seq_byte = packed_ + other.firstRow * row_bytes + 16; // seqOffset, low byte
            ASSERT_EQ(cudaMemcpy(&byte, seq_byte, 1, cudaMemcpyDeviceToHost), cudaSuccess);
            byte ^= 1;
            ASSERT_EQ(cudaMemcpy(seq_byte, &byte, 1, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(expectMismatch({chunk, other}, good));
            ASSERT_NO_FATAL_FAILURE(expectRecovered());
        }
    }

    // ================================================================ several descriptors

    // GREEN today: one request with three one-block descriptor pairs and no base_addr. Every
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
        EXPECT_EQ(std::to_string(wire),
                  std::to_string(3 * std::stoull(backend_params.at("compressed_block_bytes"))));
        for (size_t i = 0; i < blocks.size(); ++i) {
            SCOPED_TRACE(blocks[i]);
            EXPECT_EQ(wireOf(expected[i]),
                      std::stoull(backend_params.at("compressed_block_bytes")));
            expectSlotMatchesOracle(expected[i]);
        }
        ASSERT_NO_FATAL_FAILURE(startDecode(spans, p, request));
        ASSERT_NO_FATAL_FAILURE(finishDecode(request));
        for (size_t i = 0; i < blocks.size(); ++i) {
            SCOPED_TRACE(blocks[i]);
            expectDecodedMatchesOracle(expected[i], spans[i].firstRow, rows, true);
        }
    }

    // RED until the feature: one request with base_addr and three descriptor pairs of different
    // shapes. Each slot holds its own header and then its own segments' blobs, the wire size is
    // the sum over the descriptors of 32 + blobs, and one decode request restores all of them.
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

    // RED until the feature (the accepted control carries base_addr): a request in which one
    // descriptor is valid and another is misaligned to the row group fails as a whole with
    // NIXL_ERR_INVALID_PARAM, in both directions.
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

    // GREEN today: the legacy parameter forms keep working, with and without the trailing
    // newline the runtime appends, and with no parameters at all.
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
                                             {"block_size", std::to_string(block_rows)}},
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

        // Writes key/value archives and a rank JSON named after `tag`; returns the JSON path.
        std::filesystem::path
        writeConfig(const std::string &tag,
                    const calibrationSpec &key,
                    const calibrationSpec &value) {
            writeCalibration(dir_ / ("key_" + tag + ".tar"), key);
            writeCalibration(dir_ / ("value_" + tag + ".tar"), value);
            const auto json = dir_ / (tag + ".json");
            writeRankConfig(json, "key_" + tag + ".tar", "value_" + tag + ".tar");
            return json;
        }
    };

    // RED until the feature. A chunk encoded by one backend decodes on another agent whose
    // backend has the same calibration, and is rejected with NIXL_ERR_MISMATCH, writing nothing,
    // by a backend whose calibration has another shape (no sinks instead of 3). A whole block is
    // valid in both geometries.
    TEST_F(kvtcSingleConfigTest, HeaderTravelsBetweenBackendsAndCatchesAnotherShape) {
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

        const auto &no_sinks = engine_configs[0];
        ASSERT_EQ(no_sinks.sinkTokens, 0U);
        peer other;
        ASSERT_EQ(makePeer("kvtc-unit-other",
                           writeConfig("nosinks", keySpec(no_sinks), valueSpec(no_sinks)),
                           other),
                  NIXL_SUCCESS);
        ASSERT_EQ(registerPeer(other), NIXL_SUCCESS);
        ASSERT_EQ(cudaMemset(decoded_, sentinel, regionBytes_), cudaSuccess);
        EXPECT_EQ(peerDecode(other, block, params(seq0, addr(decoded_))), NIXL_ERR_MISMATCH);
        const auto all = readDevice<uint8_t>(decoded_, regionBytes_);
        EXPECT_TRUE(std::all_of(all.begin(), all.end(), [](uint8_t v) { return v == sentinel; }))
            << "a rejected decode wrote to the destination";
    }

    // RED until the feature. Backend creation fails for a calibration that passes today's checks
    // but cannot hold the header plus one row group's blob in that row group (design 4.2):
    // 32 FP8 PCA columns, no sinks, g = 1, 32 + (32 + 4) > 64. The control with 28 columns is
    // exactly at the limit (32 + 28 + 4 = 64) and must be created, today and after the feature.
    TEST_F(kvtcSingleConfigTest, CreationRejectsACalibrationThatCannotHoldTheHeader) {
        struct row {
            const char *tag;
            uint32_t q;
            bool created;
        };

        for (const auto &r : {row{"q28", 28, true}, row{"q32", 32, false}}) {
            SCOPED_TRACE(r.tag);
            calibrationSpec spec; // zero mean, no sinks, no RoPE
            spec.proj0Pca = 16;
            spec.proj1Pca = r.q - 16;
            spec.fp8Cols = r.q;
            spec.int4Cols = 0;
            const auto json = writeConfig(r.tag, spec, spec);

            // Premise: kvtc loads it, a row compresses to q bytes, and today's check (compressed
            // block no larger than the plain block) passes.
            bool present = true;
            const std::unique_ptr<kvtc_config_t, configDeleter> cfg(
                kvtc_config_create_from_json(json.c_str(), rank, false, false, &present));
            ASSERT_NE(cfg, nullptr);
            EXPECT_EQ(kvtc_sink_tokens(cfg.get()), 0U);
            EXPECT_EQ(kvtc_compressed_size_in_bytes(cfg.get(), 1), r.q + 4);
            EXPECT_EQ(kvtc_compressed_size_in_bytes(cfg.get(), 2), 2 * r.q + 4);
            EXPECT_LE(2 * kvtc_compressed_size_in_bytes(cfg.get(), block_rows), blockBytes());

            peer p;
            const auto status = makePeer(std::string("kvtc-unit-") + r.tag, json, p);
            if (r.created) {
                EXPECT_EQ(status, NIXL_SUCCESS);
            } else {
                EXPECT_NE(status, NIXL_SUCCESS);
            }
        }
    }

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

} // namespace
} // namespace nixl::kvtc::test
