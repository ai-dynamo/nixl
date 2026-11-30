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

#include "nvcomp_codec.h"
#include "nvcomp_cuda_faults.h"
#include "nvcomp_cuda_test.h"
#include "nvcomp_frame_reader.h"
#include "nvcomp_stream_gate.h"
#include "nvcomp_test_data.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <random>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace nixl::nvcomp {

namespace {
    using test::cuda_faults;
    using test::cudaDeviceUnavailable;
    using test::streamGate;

    constexpr size_t plain_bytes = (1 << 20) + 16;
    constexpr size_t guard_bytes = 256;
    constexpr uint8_t sentinel = 0x9b;
    constexpr nvcompType_t test_type = NVCOMP_TYPE_UCHAR;

    template<typename Request>
    nixl_status_t
    waitFor(Request &request, nixl_status_t status) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            status = request.poll();
            if (status == NIXL_IN_PROG) {
                std::this_thread::yield();
            }
        }
        return status;
    }

    size_t
    readField(std::span<const uint8_t> bytes, size_t offset, size_t width = 8) {
        return test::readLe(bytes.subspan(offset, width));
    }

    void
    writeLe(std::vector<uint8_t> &bytes, size_t offset, size_t value, size_t width = 8) {
        for (size_t i = 0; i < width; ++i) {
            bytes.at(offset + i) = static_cast<uint8_t>(value >> (8 * i));
        }
    }

    class nvcompDecodeTest : public testing::Test {
    protected:
        void
        SetUp() override {
            int count = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (cudaDeviceUnavailable(status, count)) {
                GTEST_SKIP() << "NVCOMP requires a CUDA device";
            }
            ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(allocateBuffers(plain_bytes));
            ASSERT_NO_THROW(codec_ = std::make_unique<codec>(stream_, 2));
        }

        void
        TearDown() override {
            codec_.reset();
            for (auto *output : outputs_) {
                if (output) {
                    EXPECT_EQ(cudaFree(output), cudaSuccess);
                }
            }
            for (auto *wire : wires_) {
                if (wire) {
                    EXPECT_EQ(cudaFree(wire), cudaSuccess);
                }
            }
            if (source_) {
                EXPECT_EQ(cudaFree(source_), cudaSuccess);
            }
            if (stream_) {
                EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
            }
        }

        void
        allocateBuffers(size_t bytes) {
            ASSERT_EQ(cudaFree(source_), cudaSuccess);
            source_ = nullptr;
            ASSERT_EQ(cudaMalloc(&source_, bytes), cudaSuccess);
            for (auto &wire : wires_) {
                ASSERT_EQ(cudaFree(wire), cudaSuccess);
                wire = nullptr;
                ASSERT_EQ(cudaMalloc(&wire, bytes), cudaSuccess);
            }
            for (auto &output : outputs_) {
                ASSERT_EQ(cudaFree(output), cudaSuccess);
                output = nullptr;
                ASSERT_EQ(cudaMalloc(&output, bytes + 2 * guard_bytes), cudaSuccess);
                ASSERT_EQ(cudaMemsetAsync(output, sentinel, bytes + 2 * guard_bytes, stream_),
                          cudaSuccess);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            bufferBytes_ = bytes;
        }

        std::byte *
        output(size_t index) const {
            return outputs_.at(index) + guard_bytes;
        }

        decodePair
        pair(size_t wire, size_t dest, size_t bytes) const {
            return {wires_.at(wire), output(dest), bytes};
        }

        void
        upload(size_t wire, const std::vector<uint8_t> &data) {
            ASSERT_EQ(
                cudaMemcpyAsync(
                    wires_.at(wire), data.data(), data.size(), cudaMemcpyHostToDevice, stream_),
                cudaSuccess);
            // Complete the upload before the host data is released or a second
            // nonblocking stream consumes the encoding.
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        }

        void
        encode(const std::vector<uint8_t> &plain,
               std::vector<uint8_t> &wire,
               nvcompType_t type = test_type) {
            ASSERT_EQ(cudaMemcpyAsync(
                          source_, plain.data(), plain.size(), cudaMemcpyHostToDevice, stream_),
                      cudaSuccess);
            std::unique_ptr<encodeRequest> request;
            ASSERT_EQ(
                codec_->prepare(source_, plain.size(), wires_[0], plain.size(), type, request),
                NIXL_SUCCESS);
            ASSERT_EQ(waitFor(*request, request->post()), NIXL_SUCCESS);
            ASSERT_LT(request->encodedBytes(), plain.size());
            wire.assign(plain.size(), sentinel);
            ASSERT_EQ(cudaMemcpyAsync(wire.data(),
                                      wires_[0],
                                      request->encodedBytes(),
                                      cudaMemcpyDeviceToHost,
                                      stream_),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(upload(0, wire));
        }

        void
        resetOutput(size_t index) {
            ASSERT_EQ(cudaMemsetAsync(
                          outputs_.at(index), sentinel, bufferBytes_ + 2 * guard_bytes, stream_),
                      cudaSuccess);
        }

        void
        expectOutput(size_t index, std::span<const uint8_t> expected) {
            std::vector<uint8_t> data(bufferBytes_ + 2 * guard_bytes);
            ASSERT_EQ(
                cudaMemcpyAsync(
                    data.data(), outputs_.at(index), data.size(), cudaMemcpyDeviceToHost, stream_),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            const auto actual = std::span{data};
            EXPECT_TRUE(std::ranges::equal(actual.subspan(guard_bytes, expected.size()), expected));
            EXPECT_TRUE(std::ranges::all_of(actual.first(guard_bytes),
                                            [](auto value) { return value == sentinel; }));
            EXPECT_TRUE(std::ranges::all_of(actual.subspan(guard_bytes + expected.size()),
                                            [](auto value) { return value == sentinel; }));
        }

        void
        expectWire(size_t index, const std::vector<uint8_t> &expected) {
            std::vector<uint8_t> actual(expected.size());
            ASSERT_EQ(cudaMemcpyAsync(actual.data(),
                                      wires_.at(index),
                                      actual.size(),
                                      cudaMemcpyDeviceToHost,
                                      stream_),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            EXPECT_EQ(actual, expected);
        }

        void
        prepare(std::span<const decodePair> pairs, std::unique_ptr<decodeRequest> &request) {
            ASSERT_EQ(codec_->prepareDecode(pairs, test_type, request), NIXL_SUCCESS);
        }

        size_t bufferBytes_ = 0;
        cudaStream_t stream_ = nullptr;
        std::byte *source_ = nullptr;
        std::array<std::byte *, 2> wires_{};
        std::array<std::byte *, 4> outputs_{};
        std::unique_ptr<codec> codec_;
    };

    TEST_F(nvcompDecodeTest, RejectsUnsupportedTypeDuringPreparation) {
        std::unique_ptr<decodeRequest> request;
        EXPECT_EQ(
            codec_->prepareDecode(std::array{pair(0, 0, plain_bytes)}, NVCOMP_TYPE_INT, request),
            NIXL_ERR_INVALID_PARAM);
        EXPECT_FALSE(request);
    }

    TEST_F(nvcompDecodeTest, RoundTripsAllTypesWithPartialFinalChunk) {
        const std::vector<uint8_t> plain(plain_bytes, 0);
        constexpr std::array types{NVCOMP_TYPE_CHAR,
                                   NVCOMP_TYPE_UCHAR,
                                   NVCOMP_TYPE_FLOAT16,
                                   NVCOMP_TYPE_FLOAT8_E4M3,
                                   NVCOMP_TYPE_FLOAT32};
        for (const auto type : types) {
            SCOPED_TRACE(static_cast<int>(type));
            std::vector<uint8_t> wire;
            ASSERT_NO_FATAL_FAILURE(encode(plain, wire, type));
            ASSERT_NO_FATAL_FAILURE(resetOutput(0));
            std::unique_ptr<decodeRequest> request;
            ASSERT_EQ(codec_->prepareDecode(std::array{pair(0, 0, plain.size())}, type, request),
                      NIXL_SUCCESS);
            EXPECT_EQ(waitFor(*request, request->post()), NIXL_SUCCESS);
            expectOutput(0, plain);
            expectWire(0, wire);
        }
    }

    TEST_F(nvcompDecodeTest, RoundTripsMultiwavePackingAndSlotSize) {
        unsigned int resident_grid = 0;
        ASSERT_NO_FATAL_FAILURE(test::queryPackingGrid(stream_, resident_grid));
        const auto multiwave_bytes = test::multiwaveInputBytes(resident_grid);
        ASSERT_NO_FATAL_FAILURE(allocateBuffers(std::max(test::slot_bytes, multiwave_bytes)));

        const auto check = [&](size_t bytes) {
            SCOPED_TRACE(bytes);
            const auto plain = test::distinctChunkData(bytes);
            std::vector<uint8_t> wire;
            ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
            ASSERT_NO_FATAL_FAILURE(resetOutput(0));
            std::unique_ptr<decodeRequest> request;
            ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 0, bytes)}, request));
            ASSERT_EQ(waitFor(*request, request->post()), NIXL_SUCCESS);
            expectOutput(0, plain);
            expectWire(0, wire);
        };

        ASSERT_NO_FATAL_FAILURE(check(test::slot_bytes));
        if (multiwave_bytes > test::slot_bytes) {
            ASSERT_NO_FATAL_FAILURE(check(multiwave_bytes));
        }
    }

    TEST_F(nvcompDecodeTest, PaddedFramesShareInputAndKeepItUnchanged) {
        const std::vector<uint8_t> plain(plain_bytes, 7);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
        const auto first_phase = test::readPhase(wire, 0, plain.size());
        ASSERT_TRUE(first_phase);
        ASSERT_EQ(first_phase->action, 0U);
        const auto tail_start = (first_phase->end + 15) / 16 * 16;
        const auto tail = test::readPhase(wire, tail_start, plain.size() - first_phase->plainBytes);
        ASSERT_TRUE(tail);
        ASSERT_EQ(tail->action, 0U);

        std::unique_ptr<decodeRequest> first;
        std::unique_ptr<decodeRequest> second;
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 0, plain.size())}, first));
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 1, plain.size())}, second));
        ASSERT_EQ(first->post(), NIXL_IN_PROG);
        ASSERT_EQ(second->post(), NIXL_IN_PROG);
        EXPECT_EQ(waitFor(*second, NIXL_IN_PROG), NIXL_SUCCESS);
        EXPECT_EQ(waitFor(*first, NIXL_IN_PROG), NIXL_SUCCESS);
        EXPECT_EQ(first->poll(), NIXL_SUCCESS);
        expectOutput(0, plain);
        expectOutput(1, plain);
        expectWire(0, wire);
    }

    TEST_F(nvcompDecodeTest, IndependentStreamsShareOneEncoding) {
        std::vector<uint8_t> plain(plain_bytes, 19);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        const auto destroy_stream = [](std::remove_pointer_t<cudaStream_t> *ptr) {
            EXPECT_EQ(cudaStreamDestroy(ptr), cudaSuccess);
        };
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(destroy_stream)>
            borrowed(stream, destroy_stream);
        std::unique_ptr<codec> independent;
        ASSERT_NO_THROW(independent = std::make_unique<codec>(stream));
        std::unique_ptr<decodeRequest> first;
        std::unique_ptr<decodeRequest> second;
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 0, plain.size())}, first));
        ASSERT_EQ(
            independent->prepareDecode(std::array{pair(0, 1, plain.size())}, test_type, second),
            NIXL_SUCCESS);
        ASSERT_EQ(first->post(), NIXL_IN_PROG);
        ASSERT_EQ(second->post(), NIXL_IN_PROG);
        EXPECT_EQ(waitFor(*first, NIXL_IN_PROG), NIXL_SUCCESS);
        EXPECT_EQ(waitFor(*second, NIXL_IN_PROG), NIXL_SUCCESS);
        expectOutput(0, plain);
        expectOutput(1, plain);
        expectWire(0, wire);
    }

    TEST_F(nvcompDecodeTest, DecodesLiteralTail) {
        std::vector<uint8_t> plain(144 << 10);
        std::mt19937 random(8272);
        for (size_t i = 0; i < plain.size(); ++i) {
            plain[i] = static_cast<uint8_t>(random() & (i < 65536 ? 0x0f : 0xff));
        }
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
        const auto first = test::readPhase(wire, 0, plain.size());
        ASSERT_TRUE(first);
        ASSERT_EQ(first->action, 0U);
        const auto tail_start = (first->end + 15) / 16 * 16;
        const auto tail = test::readPhase(wire, tail_start, plain.size() - first->plainBytes);
        ASSERT_TRUE(tail);
        ASSERT_EQ(tail->action, 1U);

        std::unique_ptr<decodeRequest> request;
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 0, plain.size())}, request));
        EXPECT_EQ(waitFor(*request, request->post()), NIXL_SUCCESS);
        expectOutput(0, plain);
        expectWire(0, wire);
    }

    TEST_F(nvcompDecodeTest, ValidatesCompressedChunkSizeBound) {
        constexpr size_t limit = 96 << 10;
        auto *device_result = reinterpret_cast<unsigned int *>(output(0));
        for (const size_t bytes : {limit, limit + 1}) {
            SCOPED_TRACE(bytes);
            // A single chunk covers the entire payload starting at offset zero.
            const std::array table{size_t{0}, bytes};
            ASSERT_EQ(cudaMemcpyAsync(
                          wires_[0], table.data(), sizeof(table), cudaMemcpyHostToDevice, stream_),
                      cudaSuccess);
            ASSERT_EQ(validateChunkTables(wires_[0], 1, bytes, 16, device_result, stream_),
                      cudaSuccess);
            unsigned int result = 0;
            ASSERT_EQ(cudaMemcpyAsync(
                          &result, device_result, sizeof(result), cudaMemcpyDeviceToHost, stream_),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            EXPECT_EQ(result, bytes == limit ? 0U : 1U);
        }
    }

    TEST_F(nvcompDecodeTest, RejectsMalformedHeaderAndTables) {
        const std::vector<uint8_t> plain(plain_bytes, 7);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
        const auto first = test::readPhase(wire, 0, plain.size());
        ASSERT_TRUE(first);
        const auto tail_start = (first->end + 15) / 16 * 16;
        const auto tail = test::readPhase(wire, tail_start, plain.size() - first->plainBytes);
        ASSERT_TRUE(tail);
        const size_t chunks = readField(wire, 24);
        const size_t payload = readField(wire, 8);
        ASSERT_GT(chunks, 1U);

        struct corruption {
            std::string_view name;
            size_t offset;
            size_t value;
            size_t width = 8;
        };

        std::vector<corruption> cases{
            {"magic", 0, 0, 4},
            {"version", 4, 2, 2},
            {"tail magic", tail_start, 0, 4},
            {"tail version", tail_start + 4, 2, 2},
            {"unknown action", 6, 255, 2},
            {"zero plain progress", 16, 0},
            {"plain length", 16, plain.size() + 16},
            {"truncated payload", 8, plain.size()},
            {"chunk count", 24, chunks - 1},
            {"last chunk offset", 32 + 8 * (chunks - 1), payload},
            {"first chunk size", 32 + 8 * chunks, payload + 1},
        };
        nvcompAlignmentRequirements_t alignments{};
        ASSERT_EQ(nvcompBatchedANSDecompressGetRequiredAlignments(
                      nvcompBatchedANSDecompressDefaultOpts, &alignments),
                  nvcompSuccess);
        if (alignments.input > 1) {
            cases.push_back({"misaligned chunk", 32, 1});
        }

        std::unique_ptr<decodeRequest> request;
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(1, 0, plain.size())}, request));
        for (const auto &damage : cases) {
            SCOPED_TRACE(damage.name);
            auto bad = wire;
            writeLe(bad, damage.offset, damage.value, damage.width);
            ASSERT_NO_FATAL_FAILURE(upload(1, bad));
            ASSERT_NO_FATAL_FAILURE(resetOutput(0));
            EXPECT_EQ(waitFor(*request, request->post()), NIXL_ERR_BACKEND);
            if (damage.offset < tail_start) {
                expectOutput(0, {});
            } else {
                expectOutput(0, std::span{plain}.first(first->plainBytes));
            }
            expectWire(1, bad);
        }

        auto bad_copy = wire;
        writeLe(bad_copy, 6, 1, 2);
        writeLe(bad_copy, 24, 0);
        ASSERT_NO_FATAL_FAILURE(upload(1, bad_copy));
        ASSERT_NO_FATAL_FAILURE(resetOutput(0));
        EXPECT_EQ(waitFor(*request, request->post()), NIXL_ERR_BACKEND);
        expectOutput(0, {});

        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(1, 0, 16)}, request));
        EXPECT_EQ(waitFor(*request, request->post()), NIXL_ERR_BACKEND);
        expectOutput(0, {});
    }

    TEST_F(nvcompDecodeTest, RejectsNoncanonicalPackedTailAndPreservesSibling) {
        const auto plain = test::distinctChunkData(plain_bytes);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
        const auto first = test::readPhase(wire, 0, plain.size());
        ASSERT_TRUE(first);
        const auto tail_start = (first->end + 15) / 16 * 16;
        const auto tail = test::readPhase(wire, tail_start, plain.size() - first->plainBytes);
        ASSERT_TRUE(tail);
        ASSERT_EQ(tail->action, 0U);
        ASSERT_GE(tail->plainBytes, 2 * test::tested_chunk_bytes);

        const auto chunks = readField(wire, tail_start + 24);
        const auto offsets_start = tail_start + 32;
        const auto sizes_start = offsets_start + 8 * chunks;
        const auto payload_start = sizes_start + 8 * chunks;
        const auto payload_bytes = tail->end - payload_start;
        constexpr size_t gap_bytes = 16;
        ASSERT_LE(gap_bytes, wire.size() - tail->end);

        const auto with_gap = [&](size_t index) {
            auto damaged = wire;
            const size_t insertion = payload_start + readField(wire, offsets_start + 8 * index);
            std::copy_backward(damaged.begin() + insertion,
                               damaged.begin() + tail->end,
                               damaged.begin() + tail->end + gap_bytes);
            std::fill_n(damaged.begin() + insertion, gap_bytes, sentinel);
            for (size_t i = index; i < chunks; ++i) {
                const auto field = offsets_start + 8 * i;
                writeLe(damaged, field, readField(wire, field) + gap_bytes);
            }
            writeLe(damaged, tail_start + 8, payload_bytes + gap_bytes);
            return damaged;
        };

        auto aliased = wire;
        writeLe(aliased, offsets_start + 8, readField(wire, offsets_start));
        writeLe(aliased, sizes_start + 8, readField(wire, sizes_start));
        auto oversized = wire;
        writeLe(oversized, tail_start + 8, payload_bytes + gap_bytes);
        const std::array cases{
            std::pair{"adjacent duplicate chunk", std::move(aliased)},
            std::pair{"nonzero first offset", with_gap(0)},
            std::pair{"internal payload gap", with_gap(1)},
            std::pair{"oversized final extent", std::move(oversized)},
        };

        std::unique_ptr<decodeRequest> batch;
        ASSERT_NO_FATAL_FAILURE(
            prepare(std::array{pair(1, 0, plain.size()), pair(0, 1, plain.size())}, batch));
        for (const auto &[name, damaged] : cases) {
            SCOPED_TRACE(name);
            EXPECT_FALSE(test::readPhase(damaged, tail_start, tail->plainBytes));
            ASSERT_NO_FATAL_FAILURE(upload(1, damaged));
            ASSERT_NO_FATAL_FAILURE(resetOutput(0));
            ASSERT_NO_FATAL_FAILURE(resetOutput(1));
            ASSERT_EQ(waitFor(*batch, batch->post()), NIXL_ERR_BACKEND);
            EXPECT_EQ(batch->pairStatus(0), NIXL_ERR_BACKEND);
            EXPECT_EQ(batch->pairStatus(1), NIXL_SUCCESS);
            expectOutput(0, std::span{plain}.first(first->plainBytes));
            expectOutput(1, plain);
            expectWire(0, wire);
            expectWire(1, damaged);
        }
    }

    TEST_F(nvcompDecodeTest, DelayedVerificationSurvivesOtherWordReuse) {
        const std::vector<uint8_t> plain(plain_bytes, 7);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
        const size_t first_bytes = readField(wire, 16);
        const size_t smaller = first_bytes - 16;
        auto bad = wire;
        writeLe(bad, 16, smaller);
        ASSERT_NO_FATAL_FAILURE(upload(1, bad));

        // Each descriptor ends at the first phase's declared output size. The altered
        // descriptor keeps its chunk count but gives the last ANS chunk too little room.
        for (const bool delayed_failure : {false, true}) {
            SCOPED_TRACE(delayed_failure);
            const auto good_pair = pair(0, delayed_failure ? 1 : 0, first_bytes);
            const auto bad_pair = pair(1, delayed_failure ? 0 : 1, smaller);
            std::unique_ptr<decodeRequest> delayed;
            std::unique_ptr<decodeRequest> other;
            ASSERT_NO_FATAL_FAILURE(
                prepare(std::array{delayed_failure ? bad_pair : good_pair}, delayed));
            ASSERT_NO_FATAL_FAILURE(
                prepare(std::array{delayed_failure ? good_pair : bad_pair}, other));
            ASSERT_EQ(delayed->post(), NIXL_IN_PROG);
            // Complete the header, table validation, and GPU output in order. Leave the
            // last event unpolled while a second request repeatedly reuses the other word.
            for (int phase = 0; phase < 2; ++phase) {
                ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
                ASSERT_EQ(delayed->poll(), NIXL_IN_PROG);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            for (int i = 0; i < 4; ++i) {
                EXPECT_EQ(waitFor(*other, other->post()),
                          delayed_failure ? NIXL_SUCCESS : NIXL_ERR_BACKEND);
            }
            const auto expected = delayed_failure ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
            EXPECT_EQ(delayed->poll(), expected);
            EXPECT_EQ(delayed->pairStatus(0), expected);
            expectOutput(delayed_failure ? 1 : 0, std::span{plain}.first(first_bytes));
            std::array<uint8_t, guard_bytes> guard{};
            ASSERT_EQ(cudaMemcpy(guard.data(),
                                 output(delayed_failure ? 0 : 1) + smaller,
                                 guard.size(),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_TRUE(
                std::ranges::all_of(guard, [](uint8_t value) { return value == sentinel; }));
            // Valid decoded bytes from one iteration must not be mistaken for an overflow
            // past the failing descriptor's end in the next iteration.
            ASSERT_NO_FATAL_FAILURE(resetOutput(0));
            ASSERT_NO_FATAL_FAILURE(resetOutput(1));
        }
        expectWire(0, wire);
        expectWire(1, bad);
    }

    TEST_F(nvcompDecodeTest, QueryErrorsHoldWordUntilFencedAndBatchAdvances) {
        const auto plain = test::distinctChunkData(plain_bytes);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));

        std::unique_ptr<decodeRequest> batch;
        std::unique_ptr<decodeRequest> refused;
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 0, plain.size()),
                                                   pair(0, 1, plain.size()),
                                                   pair(0, 2, plain.size())},
                                        batch));
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 3, plain.size())}, refused));
        for (const bool lose_event : {false, true}) {
            SCOPED_TRACE(lose_event);
            for (size_t i = 0; i < outputs_.size(); ++i) {
                ASSERT_NO_FATAL_FAILURE(resetOutput(i));
            }
            streamGate gate(stream_);
            ASSERT_EQ(gate.enqueue(), cudaSuccess);
            cuda_faults.eventRecord = lose_event;
            ASSERT_EQ(batch->post(), NIXL_IN_PROG);
            EXPECT_FALSE(std::exchange(cuda_faults.eventRecord, false));

            cuda_faults.eventQuery = lose_event ? cudaSuccess : cudaErrorInvalidValue;
            cuda_faults.streamQuery = cudaErrorInvalidValue;
            EXPECT_EQ(batch->poll(), NIXL_IN_PROG);
            EXPECT_EQ(std::exchange(cuda_faults.eventQuery, cudaSuccess), cudaSuccess);
            EXPECT_EQ(std::exchange(cuda_faults.streamQuery, cudaSuccess), cudaSuccess);
            EXPECT_EQ(batch->pairStatus(0), NIXL_IN_PROG);
            EXPECT_EQ(batch->post(), NIXL_ERR_REPOST_ACTIVE);
            EXPECT_EQ(refused->post(), NIXL_ERR_NOT_ALLOWED);
            EXPECT_EQ(refused->poll(), NIXL_ERR_NOT_ALLOWED);
            EXPECT_TRUE(gate.closed());
            gate.open();

            ASSERT_EQ(waitFor(*batch, NIXL_IN_PROG), NIXL_ERR_BACKEND);
            EXPECT_EQ(batch->pairStatus(0), NIXL_ERR_BACKEND);
            EXPECT_EQ(batch->pairStatus(1), NIXL_SUCCESS);
            EXPECT_EQ(batch->pairStatus(2), NIXL_SUCCESS);
            expectOutput(0, {});
            expectOutput(1, plain);
            expectOutput(2, plain);
            expectOutput(3, {});
            ASSERT_EQ(waitFor(*refused, refused->post()), NIXL_SUCCESS);
            expectOutput(3, plain);
        }
        expectWire(0, wire);
    }

    TEST_F(nvcompDecodeTest, DeviceSelectionFailureRetiresUnstartedPairsAndDrainsStartedPairs) {
        const auto plain = test::distinctChunkData(plain_bytes);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));

        std::unique_ptr<decodeRequest> batch;
        std::unique_ptr<decodeRequest> refused;
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 0, plain.size()),
                                                   pair(0, 1, plain.size()),
                                                   pair(0, 2, plain.size())},
                                        batch));
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 3, plain.size())}, refused));
        streamGate gate(stream_);
        ASSERT_EQ(gate.enqueue(), cudaSuccess);
        ASSERT_EQ(batch->post(), NIXL_IN_PROG);
        const auto poll_without_device = [&] {
            cuda_faults.deviceSelection = cudaErrorInvalidDevice;
            const auto status = batch->poll();
            cuda_faults.deviceSelection = cudaSuccess;
            return status;
        };
        EXPECT_EQ(poll_without_device(), NIXL_IN_PROG);
        EXPECT_EQ(batch->pairStatus(0), NIXL_IN_PROG);
        EXPECT_EQ(batch->pairStatus(1), NIXL_IN_PROG);
        EXPECT_EQ(batch->pairStatus(2), NIXL_ERR_BACKEND);
        EXPECT_EQ(refused->post(), NIXL_ERR_NOT_ALLOWED);
        EXPECT_TRUE(gate.closed());
        gate.open();
        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

        ASSERT_EQ(poll_without_device(), NIXL_ERR_BACKEND);
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(batch->pairStatus(i), NIXL_ERR_BACKEND);
            expectOutput(i, {});
        }
        expectOutput(3, {});
        ASSERT_EQ(waitFor(*refused, refused->post()), NIXL_SUCCESS);
        ASSERT_EQ(waitFor(*batch, batch->post()), NIXL_SUCCESS);
        for (size_t i = 0; i < outputs_.size(); ++i) {
            expectOutput(i, plain);
        }
        expectWire(0, wire);
    }

    TEST_F(nvcompDecodeTest, AdvancesOversizedBatchAndRetriesRefusedHandle) {
        const std::vector<uint8_t> plain(plain_bytes, 23);
        std::vector<uint8_t> wire;
        ASSERT_NO_FATAL_FAILURE(encode(plain, wire));
        auto bad = wire;
        writeLe(bad, 4, 2, 2);
        ASSERT_NO_FATAL_FAILURE(upload(1, bad));

        std::unique_ptr<decodeRequest> batch;
        std::unique_ptr<decodeRequest> refused;
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(1, 0, plain.size()),
                                                   pair(0, 1, plain.size()),
                                                   pair(0, 2, plain.size())},
                                        batch));
        ASSERT_NO_FATAL_FAILURE(prepare(std::array{pair(0, 3, plain.size())}, refused));
        ASSERT_EQ(batch->post(), NIXL_IN_PROG);
        EXPECT_EQ(batch->post(), NIXL_ERR_REPOST_ACTIVE);
        ASSERT_EQ(refused->post(), NIXL_ERR_NOT_ALLOWED);
        EXPECT_EQ(refused->poll(), NIXL_ERR_NOT_ALLOWED);
        expectOutput(2, {});
        expectOutput(3, {});

        EXPECT_EQ(waitFor(*batch, NIXL_IN_PROG), NIXL_ERR_BACKEND);
        EXPECT_EQ(batch->pairStatus(0), NIXL_ERR_BACKEND);
        EXPECT_EQ(batch->pairStatus(1), NIXL_SUCCESS);
        EXPECT_EQ(batch->pairStatus(2), NIXL_SUCCESS);
        expectOutput(0, {});
        expectOutput(1, plain);
        expectOutput(2, plain);
        expectOutput(3, {});
        EXPECT_EQ(waitFor(*refused, refused->post()), NIXL_SUCCESS);
        expectOutput(3, plain);
        expectWire(0, wire);
        expectWire(1, bad);
    }

} // namespace

} // namespace nixl::nvcomp
