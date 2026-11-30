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

#include <algorithm>
#include <array>
#include <chrono>
#include <random>
#include <span>
#include <thread>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace {
unsigned int first_packing_grid = 0;
size_t host_free_calls = 0;
} // namespace

extern "C" cudaError_t
__real_cudaLaunchCooperativeKernel(const void *func,
                                   dim3 grid,
                                   dim3 block,
                                   void **args,
                                   size_t shared,
                                   cudaStream_t stream);

extern "C" cudaError_t
__wrap_cudaLaunchCooperativeKernel(const void *func,
                                   dim3 grid,
                                   dim3 block,
                                   void **args,
                                   size_t shared,
                                   cudaStream_t stream) {
    if (first_packing_grid == 0) {
        first_packing_grid = grid.x;
    }
    return __real_cudaLaunchCooperativeKernel(func, grid, block, args, shared, stream);
}

extern "C" cudaError_t
__real_cudaFreeHost(void *address);

extern "C" cudaError_t
__wrap_cudaFreeHost(void *address) {
    const auto status = __real_cudaFreeHost(address);
    host_free_calls += status == cudaSuccess;
    return status;
}

namespace nixl::nvcomp {

namespace {

    using test::cuda_faults;
    using test::readPhase;
    using test::cudaDeviceUnavailable;
    using test::streamGate;

    constexpr size_t small_bytes = 96 << 10;
    constexpr size_t buffer_bytes = (1 << 20) + 16;
    constexpr size_t guard_bytes = 256;
    constexpr uint8_t sentinel = 0xa5;

    class nvcompEncodeTest : public testing::Test {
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
            ASSERT_NO_FATAL_FAILURE(allocateBuffers(buffer_bytes));
            ASSERT_NO_THROW(codec_ = std::make_unique<encoder>(stream_));
        }

        void
        TearDown() override {
            codec_.reset();
            if (storage_) {
                EXPECT_EQ(cudaFree(storage_), cudaSuccess);
            }
            if (src_) {
                EXPECT_EQ(cudaFree(src_), cudaSuccess);
            }
            if (stream_) {
                EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
            }
        }

        void
        allocateBuffers(size_t bytes) {
            ASSERT_EQ(cudaFree(src_), cudaSuccess);
            src_ = nullptr;
            ASSERT_EQ(cudaFree(storage_), cudaSuccess);
            storage_ = nullptr;
            ASSERT_EQ(cudaMalloc(&src_, bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&storage_, bytes + 2 * guard_bytes), cudaSuccess);
            bufferBytes_ = bytes;
        }

        void
        upload(const std::vector<uint8_t> &plain) {
            ASSERT_EQ(
                cudaMemcpyAsync(src_, plain.data(), plain.size(), cudaMemcpyHostToDevice, stream_),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        }

        nixl_status_t
        prepare(size_t plain_bytes,
                size_t capacity,
                nvcompType_t type,
                std::unique_ptr<encodeRequest> &request) {
            return codec_->prepare(
                src_, plain_bytes, storage_ + guard_bytes, capacity, type, request);
        }

        void
        encode(size_t plain_bytes, size_t capacity, nvcompType_t type, nixl_status_t expected) {
            ASSERT_EQ(cudaMemsetAsync(storage_, sentinel, bufferBytes_ + 2 * guard_bytes, stream_),
                      cudaSuccess);
            std::unique_ptr<encodeRequest> request;
            ASSERT_EQ(prepare(plain_bytes, capacity, type, request), NIXL_SUCCESS);
            first_packing_grid = 0;
            const auto status = waitFor(*request, request->post());
            ASSERT_EQ(status, expected);
            EXPECT_EQ(request->poll(), status);
            encodedBytes_ = request->encodedBytes();
            if (expected != NIXL_SUCCESS) {
                EXPECT_EQ(encodedBytes_, 0U);
            }

            std::vector<uint8_t> actual(bufferBytes_ + 2 * guard_bytes);
            ASSERT_EQ(cudaMemcpyAsync(
                          actual.data(), storage_, actual.size(), cudaMemcpyDeviceToHost, stream_),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            expectSentinel(std::span{actual}.first(guard_bytes));
            expectSentinel(std::span{actual}.subspan(guard_bytes + capacity));
            wire_.assign(actual.begin() + guard_bytes, actual.begin() + guard_bytes + capacity);
        }

        nixl_status_t
        waitFor(encodeRequest &request, nixl_status_t status) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
                status = request.poll();
                if (status == NIXL_IN_PROG) {
                    std::this_thread::yield();
                }
            }
            return status;
        }

        void
        expectSource(const std::vector<uint8_t> &plain) {
            std::vector<uint8_t> actual(plain.size());
            ASSERT_EQ(cudaMemcpy(actual.data(), src_, actual.size(), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(actual, plain);
        }

        static void
        expectSentinel(std::span<const uint8_t> bytes) {
            EXPECT_TRUE(
                std::ranges::all_of(bytes, [](uint8_t value) { return value == sentinel; }));
        }

        cudaStream_t stream_ = nullptr;
        std::byte *src_ = nullptr;
        std::byte *storage_ = nullptr;
        std::unique_ptr<encoder> codec_;
        std::vector<uint8_t> wire_;
        size_t bufferBytes_ = 0;
        size_t encodedBytes_ = 0;
    };

    TEST(NvcompCudaTest, ClassifiesUnavailableDevice) {
        EXPECT_TRUE(cudaDeviceUnavailable(cudaErrorInsufficientDriver, 0));
        EXPECT_TRUE(cudaDeviceUnavailable(cudaErrorNoDevice, 0));
        EXPECT_TRUE(cudaDeviceUnavailable(cudaSuccess, 0));
        EXPECT_FALSE(cudaDeviceUnavailable(cudaSuccess, 1));
        EXPECT_FALSE(cudaDeviceUnavailable(cudaErrorMemoryAllocation, 0));
    }

    TEST_F(nvcompEncodeTest, SelectsTailByReservationAcrossTypes) {
        constexpr std::array types{
            NVCOMP_TYPE_CHAR,
            NVCOMP_TYPE_UCHAR,
            NVCOMP_TYPE_FLOAT16,
            NVCOMP_TYPE_FLOAT8_E4M3,
            NVCOMP_TYPE_FLOAT32,
        };
        for (const auto type : types) {
            SCOPED_TRACE(static_cast<int>(type));
            for (const size_t plain_bytes : {small_bytes, buffer_bytes}) {
                SCOPED_TRACE(plain_bytes);
                const std::vector<uint8_t> plain(plain_bytes, 0);
                ASSERT_NO_FATAL_FAILURE(upload(plain));
                ASSERT_NO_FATAL_FAILURE(encode(plain_bytes, plain_bytes, type, NIXL_SUCCESS));
                const auto first = readPhase(wire_, 0, plain_bytes);
                ASSERT_TRUE(first);
                EXPECT_EQ(first->action, 0U);
                const size_t tail_start = (first->end + 15) / 16 * 16;
                const auto tail = readPhase(wire_, tail_start, plain_bytes - first->plainBytes);
                ASSERT_TRUE(tail);
                if (plain_bytes == small_bytes) {
                    ASSERT_EQ(first->plainBytes, 65536U);
                    EXPECT_EQ(first_packing_grid, 1U);

                    // The 32 KiB tail reserves one full ANS output chunk. Query the bound
                    // independently because it can differ across types and nvCOMP versions.
                    nvcompBatchedANSCompressOpts_t options{};
                    options.type = nvcomp_rANS;
                    options.data_type = type;
                    options.states_per_lane = 1;
                    options.histogram_reduction_log2 = 4;
                    size_t max_chunk_bytes = 0;
                    ASSERT_EQ(nvcompBatchedANSCompressGetMaxOutputChunkSize(
                                  65536, options, &max_chunk_bytes),
                              nvcompSuccess);
                    const size_t stride = (std::max(size_t{65536}, max_chunk_bytes) + 15) / 16 * 16;
                    const size_t reservation = 32 + 16 + stride;
                    const size_t remaining = plain_bytes - tail_start;
                    const unsigned int expected_action = reservation <= remaining ? 0 : 1;
                    ASSERT_EQ(tail->action, expected_action)
                        << "ANS reservation " << reservation << ", remaining " << remaining;
                    if (expected_action == 1) {
                        EXPECT_TRUE(std::ranges::equal(
                            std::span{wire_}.subspan(tail_start + 32, tail->plainBytes),
                            std::span{plain}.subspan(first->plainBytes)));
                    }
                } else {
                    EXPECT_EQ(tail->action, 0U);
                }
                EXPECT_EQ(first->plainBytes + tail->plainBytes, plain_bytes);
                EXPECT_EQ(encodedBytes_, tail->end);
                EXPECT_LT(encodedBytes_, plain_bytes);
                expectSource(plain);
            }
        }
    }

    TEST_F(nvcompEncodeTest, ReusesIdlePinnedResultsWithThreeLiveEncodes) {
        constexpr size_t slot_bytes = 320 << 10;
        constexpr std::array sizes{small_bytes, 2 * small_bytes, 3 * small_bytes};
        static_assert(sizes.size() * slot_bytes <= buffer_bytes);
        ASSERT_NO_FATAL_FAILURE(upload(std::vector<uint8_t>(sizes.back(), 7)));

        const auto freed = host_free_calls;
        std::array<std::unique_ptr<encodeRequest>, sizes.size()> requests;
        auto *const output = storage_ + guard_bytes;
        for (size_t i = 0; i < requests.size(); ++i) {
            ASSERT_EQ(codec_->prepare(src_,
                                      sizes[i],
                                      output + i * slot_bytes,
                                      slot_bytes,
                                      NVCOMP_TYPE_UCHAR,
                                      requests[i]),
                      NIXL_SUCCESS);
            ASSERT_EQ(requests[i]->post(), NIXL_IN_PROG);
        }
        for (size_t i = 0; i < requests.size(); ++i) {
            ASSERT_EQ(waitFor(*requests[i], NIXL_IN_PROG), NIXL_SUCCESS);
            std::vector<uint8_t> wire(requests[i]->encodedBytes());
            ASSERT_EQ(
                cudaMemcpy(
                    wire.data(), output + i * slot_bytes, wire.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            const auto first = readPhase(wire, 0, sizes[i]);
            ASSERT_TRUE(first);
            const auto tail =
                readPhase(wire, (first->end + 15) / 16 * 16, sizes[i] - first->plainBytes);
            ASSERT_TRUE(tail);
            EXPECT_EQ(first->plainBytes + tail->plainBytes, sizes[i]);
            EXPECT_EQ(tail->end, wire.size());
        }
        for (auto &request : requests) {
            request.reset();
        }
        EXPECT_EQ(host_free_calls - freed, 1U);

        // Both remaining scalars can be checked out and returned without freeing another.
        ASSERT_EQ(prepare(small_bytes, slot_bytes, NVCOMP_TYPE_UCHAR, requests[0]), NIXL_SUCCESS);
        ASSERT_EQ(prepare(small_bytes, slot_bytes, NVCOMP_TYPE_UCHAR, requests[1]), NIXL_SUCCESS);
        requests[0].reset();
        requests[1].reset();
        EXPECT_EQ(host_free_calls - freed, 1U);

        codec_.reset();
        EXPECT_EQ(host_free_calls - freed, 3U);
    }

    TEST_F(nvcompEncodeTest, QueryErrorsDrainBeforeRepost) {
        const std::vector<uint8_t> plain(buffer_bytes, 7);
        ASSERT_NO_FATAL_FAILURE(upload(plain));
        // Warm the ANS launch before holding the stream for submission and polling.
        ASSERT_NO_FATAL_FAILURE(
            encode(plain.size(), plain.size(), NVCOMP_TYPE_UCHAR, NIXL_SUCCESS));

        for (const bool lose_event : {false, true}) {
            SCOPED_TRACE(lose_event);
            std::unique_ptr<encodeRequest> request;
            ASSERT_EQ(prepare(plain.size(), plain.size(), NVCOMP_TYPE_UCHAR, request),
                      NIXL_SUCCESS);
            streamGate gate(stream_);
            ASSERT_EQ(gate.enqueue(), cudaSuccess);
            cuda_faults.eventRecord = lose_event;
            ASSERT_EQ(request->post(), NIXL_IN_PROG);
            EXPECT_FALSE(std::exchange(cuda_faults.eventRecord, false));

            cuda_faults.eventQuery = lose_event ? cudaSuccess : cudaErrorInvalidValue;
            cuda_faults.streamQuery = cudaErrorInvalidValue;
            EXPECT_EQ(request->poll(), NIXL_IN_PROG);
            EXPECT_EQ(std::exchange(cuda_faults.eventQuery, cudaSuccess), cudaSuccess);
            EXPECT_EQ(std::exchange(cuda_faults.streamQuery, cudaSuccess), cudaSuccess);
            EXPECT_EQ(request->post(), NIXL_ERR_REPOST_ACTIVE);
            EXPECT_EQ(request->poll(), NIXL_IN_PROG);
            EXPECT_TRUE(gate.closed());
            gate.open();

            EXPECT_EQ(waitFor(*request, NIXL_IN_PROG), NIXL_ERR_BACKEND);
            EXPECT_EQ(request->encodedBytes(), 0U);
            ASSERT_EQ(waitFor(*request, request->post()), NIXL_SUCCESS);
            EXPECT_GT(request->encodedBytes(), 0U);
        }
        expectSource(plain);
    }

    TEST_F(nvcompEncodeTest, TeardownUsesEventAndFallsBackToStreamOnError) {
        const std::vector<uint8_t> plain(buffer_bytes, 7);
        ASSERT_NO_FATAL_FAILURE(upload(plain));
        for (const bool fail_event : {false, true}) {
            SCOPED_TRACE(fail_event);
            std::unique_ptr<encodeRequest> request;
            ASSERT_EQ(prepare(plain.size(), plain.size(), NVCOMP_TYPE_UCHAR, request),
                      NIXL_SUCCESS);
            ASSERT_EQ(request->post(), NIXL_IN_PROG);
            const auto before = cuda_faults.streamSyncCalls;
            cuda_faults.eventSync = fail_event;
            request.reset();
            EXPECT_FALSE(std::exchange(cuda_faults.eventSync, false));
            EXPECT_EQ(cuda_faults.streamSyncCalls - before, fail_event ? 1U : 0U);
            EXPECT_EQ(cudaStreamQuery(stream_), cudaSuccess);
        }
        const auto before = cuda_faults.streamSyncCalls;
        codec_.reset();
        EXPECT_EQ(cuda_faults.streamSyncCalls, before);
    }

    class nvcompEncodeDeathTest : public nvcompEncodeTest {};

    TEST_F(nvcompEncodeDeathTest, PollingFailsFastWhenNeitherFenceSucceeds) {
        testing::FLAGS_gtest_death_test_style = "threadsafe";
        const std::vector<uint8_t> plain(buffer_bytes, 7);
        ASSERT_NO_FATAL_FAILURE(upload(plain));
        std::unique_ptr<encodeRequest> request;
        ASSERT_EQ(prepare(plain.size(), plain.size(), NVCOMP_TYPE_UCHAR, request), NIXL_SUCCESS);
        ASSERT_EQ(request->post(), NIXL_IN_PROG);
        ASSERT_DEATH(
            {
                cuda_faults.eventQuery = cudaErrorInvalidValue;
                cuda_faults.streamQuery = cudaErrorIllegalAddress;
                request->poll();
            },
            "NVCOMP: cannot fence ANS work while polling on CUDA device.*stream query:");
        ASSERT_DEATH(
            {
                cuda_faults.eventQuery = cudaErrorIllegalAddress;
                cuda_faults.streamQuery = cudaErrorNotReady;
                request->poll();
            },
            "NVCOMP: cannot fence ANS work while polling on CUDA device.*completion event:");
        ASSERT_DEATH(
            {
                cuda_faults.eventQuery = cudaErrorInvalidValue;
                cuda_faults.deviceSelection = cudaErrorIllegalAddress;
                request->poll();
            },
            "NVCOMP: cannot fence ANS work while polling on CUDA device.*device selection:");
    }

    TEST_F(nvcompEncodeDeathTest, TeardownFailsFastWhenNeitherFenceSucceeds) {
        // A fresh process must initialize its own CUDA context.
        testing::FLAGS_gtest_death_test_style = "threadsafe";
        const std::vector<uint8_t> plain(buffer_bytes, 7);
        ASSERT_NO_FATAL_FAILURE(upload(plain));
        std::unique_ptr<encodeRequest> request;
        ASSERT_EQ(prepare(plain.size(), plain.size(), NVCOMP_TYPE_UCHAR, request), NIXL_SUCCESS);
        ASSERT_EQ(request->post(), NIXL_IN_PROG);
        ASSERT_DEATH(
            {
                cuda_faults.eventSync = true;
                cuda_faults.streamSync = true;
                request.reset();
            },
            "NVCOMP: cannot fence WRITE during teardown on CUDA device.*completion event:.*"
            "stream synchronization:");
    }

    TEST_F(nvcompEncodeTest, PacksAcrossCooperativeWaves) {
        constexpr size_t slot_bytes = 32U << 20;
        constexpr size_t input_chunk_bytes = 65536;
        nvcompBatchedANSCompressOpts_t options{};
        options.type = nvcomp_rANS;
        options.data_type = NVCOMP_TYPE_UCHAR;
        options.states_per_lane = 1;
        options.histogram_reduction_log2 = 4;
        size_t max_chunk_bytes = 0;
        ASSERT_EQ(nvcompBatchedANSCompressGetMaxOutputChunkSize(
                      input_chunk_bytes, options, &max_chunk_bytes),
                  nvcompSuccess);
        const size_t stride = (std::max(input_chunk_bytes, max_chunk_bytes) + 15) / 16 * 16;
        coalesceLaunch resident{};
        ASSERT_EQ(getCoalesceLaunch(stride, stream_, resident), cudaSuccess);

        // Each group of three plain chunks gives the first phase two chunks.
        const size_t multiwave_bytes = (resident.gridSize / 2 + 1) * 3 * input_chunk_bytes;
        ASSERT_NO_FATAL_FAILURE(allocateBuffers(std::max(slot_bytes, multiwave_bytes)));

        const auto check = [&](size_t bytes, bool require_multiwave) {
            SCOPED_TRACE(bytes);
            std::vector<uint8_t> plain(bytes);
            for (size_t i = 0; i < bytes; i += input_chunk_bytes) {
                const auto chunk = std::span{plain}.subspan(i, input_chunk_bytes);
                const size_t chunk_index = i / input_chunk_bytes;
                std::ranges::fill(chunk.first(input_chunk_bytes / 2),
                                  static_cast<uint8_t>(chunk_index));
                std::ranges::fill(chunk.last(input_chunk_bytes / 2),
                                  static_cast<uint8_t>(chunk_index >> 8));
            }
            ASSERT_NO_FATAL_FAILURE(upload(plain));
            ASSERT_NO_FATAL_FAILURE(encode(bytes, bytes, NVCOMP_TYPE_UCHAR, NIXL_SUCCESS));
            const auto first = readPhase(wire_, 0, bytes);
            ASSERT_TRUE(first);
            ASSERT_EQ(first->action, 0U);
            ASSERT_GT(first_packing_grid, 0U);
            const size_t chunks = first->plainBytes / input_chunk_bytes;
            EXPECT_EQ(first_packing_grid, std::min<size_t>(chunks, resident.gridSize));
            if (require_multiwave) {
                EXPECT_LT(first_packing_grid, chunks);
            }
            const bool slot_case = bytes == slot_bytes;
            RecordProperty(slot_case ? "slot_first_phase_chunks" : "multiwave_first_phase_chunks",
                           static_cast<int>(chunks));
            RecordProperty(slot_case ? "slot_first_phase_grid" : "multiwave_first_phase_grid",
                           static_cast<int>(first_packing_grid));

            const size_t tail_start = (first->end + 15) / 16 * 16;
            const auto tail = readPhase(wire_, tail_start, bytes - first->plainBytes);
            ASSERT_TRUE(tail);
            EXPECT_EQ(first->plainBytes + tail->plainBytes, bytes);
            EXPECT_EQ(encodedBytes_, tail->end);
            expectSource(plain);
        };

        ASSERT_NO_FATAL_FAILURE(check(slot_bytes, slot_bytes >= multiwave_bytes));
        if (multiwave_bytes > slot_bytes) {
            ASSERT_NO_FATAL_FAILURE(check(multiwave_bytes, true));
        }
    }

    TEST_F(nvcompEncodeTest, CopiesTailAtExactCapacity) {
        // A 64 KiB first phase leaves an 80 KiB tail that requires two ANS reservations.
        std::vector<uint8_t> plain(144 << 10);
        std::mt19937 random(8272);
        for (size_t i = 0; i < plain.size(); ++i) {
            // Four bits of entropy in the first phase leave room for the literal tail,
            // while the two-chunk reservation still exceeds the available space.
            plain[i] = static_cast<uint8_t>(random() & (i < 65536 ? 0x0f : 0xff));
        }
        ASSERT_NO_FATAL_FAILURE(upload(plain));
        ASSERT_NO_FATAL_FAILURE(
            encode(plain.size(), plain.size(), NVCOMP_TYPE_UCHAR, NIXL_SUCCESS));
        const auto first = readPhase(wire_, 0, plain.size());
        ASSERT_TRUE(first);
        EXPECT_EQ(first->action, 0U);
        ASSERT_EQ(first->plainBytes, 65536U);
        const size_t tail_start = (first->end + 15) / 16 * 16;
        const size_t exact_capacity = tail_start + 32 + plain.size() - first->plainBytes;
        const auto tail = readPhase(wire_, tail_start, plain.size() - first->plainBytes);
        ASSERT_TRUE(tail);
        EXPECT_EQ(tail->action, 1U);
        EXPECT_EQ(tail->end, exact_capacity);
        EXPECT_EQ(encodedBytes_, exact_capacity);

        ASSERT_NO_FATAL_FAILURE(
            encode(plain.size(), exact_capacity, NVCOMP_TYPE_UCHAR, NIXL_SUCCESS));
        EXPECT_EQ(encodedBytes_, exact_capacity);
        const auto exact_tail = readPhase(wire_, tail_start, plain.size() - first->plainBytes);
        ASSERT_TRUE(exact_tail);
        EXPECT_EQ(exact_tail->action, 1U);
        EXPECT_TRUE(std::ranges::equal(std::span{wire_}.subspan(tail_start + 32),
                                       std::span{plain}.subspan(first->plainBytes)));
        ASSERT_NO_FATAL_FAILURE(
            encode(plain.size(), exact_capacity - 1, NVCOMP_TYPE_UCHAR, NIXL_ERR_NOT_SUPPORTED));
        expectSource(plain);
    }

    TEST_F(nvcompEncodeTest, DeclinesEmptySplitAndInsufficientFirstReservationBeforeWriting) {
        const std::vector<uint8_t> plain(small_bytes, 0);
        ASSERT_NO_FATAL_FAILURE(upload(plain));
        ASSERT_NO_FATAL_FAILURE(encode(65536, 65536, NVCOMP_TYPE_FLOAT16, NIXL_ERR_NOT_SUPPORTED));
        expectSentinel(wire_);
        ASSERT_NO_FATAL_FAILURE(
            encode(small_bytes, 31, NVCOMP_TYPE_FLOAT16, NIXL_ERR_NOT_SUPPORTED));
        expectSentinel(wire_);
        expectSource(plain);
    }

    TEST_F(nvcompEncodeTest, DeclinesFirstPhaseGrowth) {
        std::vector<uint8_t> plain(buffer_bytes);
        std::mt19937 random(8272);
        for (auto &byte : plain) {
            byte = static_cast<uint8_t>(random());
        }
        ASSERT_NO_FATAL_FAILURE(upload(plain));
        ASSERT_NO_FATAL_FAILURE(
            encode(plain.size(), plain.size(), NVCOMP_TYPE_UCHAR, NIXL_ERR_NOT_SUPPORTED));
        const auto first = readPhase(wire_, 0, plain.size());
        ASSERT_TRUE(first);
        EXPECT_EQ(first->action, 0U);
        EXPECT_GT(first->end, first->plainBytes);
        expectSource(plain);
    }

    TEST_F(nvcompEncodeTest, RejectsInvalidTypeAndGeometryDuringPreparation) {
        auto *dst = storage_ + guard_bytes;
        std::unique_ptr<encodeRequest> request;
        auto prepare = [&](const std::byte *src, size_t bytes) {
            return codec_->prepare(src, bytes, dst, small_bytes, NVCOMP_TYPE_FLOAT16, request);
        };
        EXPECT_EQ(prepare(src_, max_plain_bytes + 1), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(prepare(src_, small_bytes - 1), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(prepare(src_ + 1, small_bytes), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(prepare(dst, small_bytes), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(codec_->prepare(src_, small_bytes, dst, small_bytes, NVCOMP_TYPE_INT, request),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_FALSE(request);
    }

} // namespace

} // namespace nixl::nvcomp
