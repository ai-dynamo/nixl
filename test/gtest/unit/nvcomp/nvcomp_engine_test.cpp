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

#include "nvcomp_backend.h"
#include "nvcomp_cuda_faults.h"
#include "nvcomp_cuda_test.h"
#include "nvcomp_stream_gate.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <gtest/gtest.h>

namespace nixl::nvcomp::test {
namespace {
    constexpr size_t plain_bytes = 1 << 20;
    constexpr size_t guard_bytes = 256;
    constexpr uint8_t sentinel = 0xa5;
    constexpr char self[] = "nvcomp-engine";

    class nvcompEngineTest : public testing::Test {
    protected:
        void
        SetUp() override {
            int count = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (cudaDeviceUnavailable(status, count)) {
                GTEST_SKIP() << "NVCOMP requires a CUDA device";
            }
            ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);
            ASSERT_EQ(cudaGetDevice(&device_), cudaSuccess);
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);
            for (auto &buffer : buffers_) {
                ASSERT_EQ(cudaMalloc(&buffer, plain_bytes + 2 * guard_bytes), cudaSuccess);
                ASSERT_EQ(cudaMemsetAsync(buffer, sentinel, plain_bytes + 2 * guard_bytes, stream_),
                          cudaSuccess);
            }
            ASSERT_EQ(cudaMemsetAsync(data(0), 7, plain_bytes, stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        }

        void
        TearDown() override {
            engine_.reset();
            if (stream_) {
                EXPECT_EQ(cudaSetDevice(device_), cudaSuccess);
            }
            for (auto *buffer : buffers_) {
                if (buffer) {
                    EXPECT_EQ(cudaFree(buffer), cudaSuccess);
                }
            }
            if (stream_) {
                EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
            }
        }

        std::byte *
        data(size_t index) const {
            return buffers_.at(index) + guard_bytes;
        }

        void
        createEngine() {
            nixl_b_params_t options{
                {"cuda_stream", std::to_string(reinterpret_cast<uintptr_t>(stream_))}};
            nixlBackendInitParams params{};
            params.type = "NVCOMP";
            params.localAgent = self;
            params.customParams = &options;
            ASSERT_NO_THROW(engine_ = std::make_unique<nixlNvcompEngine>(&params));
        }

        nixl_meta_dlist_t
        descriptors(size_t index) const {
            nixl_meta_dlist_t list(VRAM_SEG);
            list.addDesc(nixlMetaDesc{reinterpret_cast<uintptr_t>(data(index)),
                                      plain_bytes,
                                      static_cast<uint64_t>(device_),
                                      nullptr});
            return list;
        }

        void
        prepare(nixl_xfer_op_t op, nixlBackendReqH *&request) {
            const auto local = descriptors(op == NIXL_WRITE ? 0 : 2);
            ASSERT_EQ(engine_->prepXfer(op, local, descriptors(1), self, request, nullptr),
                      NIXL_SUCCESS);
        }

        nixl_status_t
        post(nixl_xfer_op_t op, nixlBackendReqH *&request) {
            return engine_->postXfer(
                op, descriptors(op == NIXL_WRITE ? 0 : 2), descriptors(1), self, request, nullptr);
        }

        nixl_status_t
        waitFor(nixlBackendReqH *request, nixl_status_t status) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
                status = engine_->checkXfer(request);
                if (status == NIXL_IN_PROG) {
                    std::this_thread::yield();
                }
            }
            return status;
        }

        void
        warmUp(nixl_xfer_op_t op) {
            // A first-use nvCOMP launch can wait inside CUDA. Exercise it before holding the
            // stream or injecting an error so the test observes how the engine drains work.
            nixlBackendReqH *request = nullptr;
            ASSERT_NO_FATAL_FAILURE(prepare(op, request));
            ASSERT_EQ(waitFor(request, post(op, request)), NIXL_SUCCESS);
            ASSERT_EQ(engine_->releaseReqH(request), NIXL_SUCCESS);
            // Restore the destination sentinel for the measured request.
            auto *destination = data(op == NIXL_WRITE ? 1 : 2);
            ASSERT_EQ(cudaMemsetAsync(destination, sentinel, plain_bytes, stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        }

        std::vector<uint8_t>
        snapshot(size_t index) const {
            std::vector<uint8_t> bytes(plain_bytes + 2 * guard_bytes);
            EXPECT_EQ(
                cudaMemcpy(bytes.data(), buffers_.at(index), bytes.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            return bytes;
        }

        void
        expectGuards(const std::vector<uint8_t> &bytes) const {
            const auto view = std::span{bytes};
            EXPECT_TRUE(std::ranges::all_of(view.first(guard_bytes),
                                            [](uint8_t value) { return value == sentinel; }));
            EXPECT_TRUE(std::ranges::all_of(view.last(guard_bytes),
                                            [](uint8_t value) { return value == sentinel; }));
        }

        int device_ = 0;
        cudaStream_t stream_ = nullptr;
        std::array<std::byte *, 3> buffers_{};
        std::unique_ptr<nixlNvcompEngine> engine_;
    };

    TEST_F(nvcompEngineTest, SubmissionAndQueryErrorsDrainWithoutBlockingPostOrPoll) {
        ASSERT_NO_FATAL_FAILURE(createEngine());
        for (const bool query_error : {false, true}) {
            SCOPED_TRACE(query_error);
            for (const auto op : {NIXL_WRITE, NIXL_READ}) {
                SCOPED_TRACE(op);
                ASSERT_NO_FATAL_FAILURE(warmUp(op));
                nixlBackendReqH *request = nullptr;
                ASSERT_NO_FATAL_FAILURE(prepare(op, request));
                streamGate gate(stream_);
                ASSERT_EQ(gate.enqueue(), cudaSuccess);

                cuda_faults.eventRecord = !query_error;
                const auto posted = post(op, request);
                EXPECT_FALSE(std::exchange(cuda_faults.eventRecord, false));
                ASSERT_EQ(posted, NIXL_IN_PROG);
                EXPECT_TRUE(gate.closed());
                const auto error = query_error ? cudaErrorInvalidValue : cudaSuccess;
                cuda_faults.eventQuery = error;
                cuda_faults.streamQuery = error;
                EXPECT_EQ(engine_->checkXfer(request), NIXL_IN_PROG);
                EXPECT_EQ(std::exchange(cuda_faults.eventQuery, cudaSuccess), cudaSuccess);
                EXPECT_EQ(std::exchange(cuda_faults.streamQuery, cudaSuccess), cudaSuccess);
                EXPECT_TRUE(gate.closed());
                EXPECT_EQ(engine_->releaseReqH(request), NIXL_ERR_NOT_ALLOWED);
                EXPECT_TRUE(gate.closed());
                gate.open();

                EXPECT_EQ(waitFor(request, NIXL_IN_PROG), NIXL_ERR_BACKEND);
                expectGuards(snapshot(op == NIXL_WRITE ? 1 : 2));
                if (op == NIXL_READ) {
                    EXPECT_TRUE(std::ranges::all_of(
                        snapshot(2), [](uint8_t value) { return value == sentinel; }));
                }
                ASSERT_EQ(waitFor(request, post(op, request)), NIXL_SUCCESS);
                ASSERT_EQ(engine_->releaseReqH(request), NIXL_SUCCESS);
            }
        }
        expectGuards(snapshot(2));
    }

    TEST_F(nvcompEngineTest, DestructionDrainsSubmittedWorkAndPreservesBorrowedStream) {
        // Warm the first NVCOMP launch before submitting work behind the stream gate.
        ASSERT_NO_FATAL_FAILURE(createEngine());
        ASSERT_NO_FATAL_FAILURE(warmUp(NIXL_WRITE));
        engine_.reset();

        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            ASSERT_EQ(cudaMemsetAsync(data(1), sentinel, plain_bytes, stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(createEngine());
            if (op == NIXL_READ) {
                nixlBackendReqH *seed = nullptr;
                ASSERT_NO_FATAL_FAILURE(prepare(NIXL_WRITE, seed));
                ASSERT_EQ(waitFor(seed, post(NIXL_WRITE, seed)), NIXL_SUCCESS);
                ASSERT_EQ(engine_->releaseReqH(seed), NIXL_SUCCESS);
            }
            nixlBackendReqH *request = nullptr;
            ASSERT_NO_FATAL_FAILURE(prepare(op, request));
            streamGate gate(stream_);
            ASSERT_EQ(gate.enqueue(), cudaSuccess);
            ASSERT_EQ(post(op, request), NIXL_IN_PROG);
            streamGate unrelated(stream_);
            ASSERT_EQ(unrelated.enqueue(), cudaSuccess);

            std::promise<void> entered;
            auto started = entered.get_future();
            auto destroyed = std::async(std::launch::async, [&] {
                cuda_faults.eventSyncEntered = &entered;
                engine_.reset();
                return cuda_faults.streamSyncCalls;
            });
            EXPECT_EQ(started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
            EXPECT_EQ(destroyed.wait_for(std::chrono::milliseconds(50)),
                      std::future_status::timeout);
            EXPECT_TRUE(gate.closed());
            gate.open();
            // cudaFree may synchronize internally. Count explicit backend CUDA calls
            // on the teardown thread while allowing unrelated GPU work to finish.
            unrelated.open();
            ASSERT_EQ(destroyed.wait_for(std::chrono::seconds(10)), std::future_status::ready);
            EXPECT_EQ(destroyed.get(), 0U);

            if (op == NIXL_READ) {
                EXPECT_TRUE(std::ranges::all_of(snapshot(2),
                                                [](uint8_t value) { return value == sentinel; }));
            }
            const auto bytes = snapshot(1);
            constexpr std::array<uint8_t, 4> magic{'N', 'X', 'N', 'V'};
            EXPECT_TRUE(
                std::ranges::equal(std::span{bytes}.subspan(guard_bytes, magic.size()), magic));
            expectGuards(bytes);
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            EXPECT_EQ(snapshot(1), bytes);
            unsigned int flags = 0;
            ASSERT_EQ(cudaStreamGetFlags(stream_, &flags), cudaSuccess);
            EXPECT_EQ(flags, cudaStreamNonBlocking);
        }
    }

    TEST_F(nvcompEngineTest, RepeatedConstructionReleasesDeviceMemory) {
        const auto *exclusive = std::getenv("NIXL_NVCOMP_TEST_EXCLUSIVE_GPU");
        if (!exclusive || std::string_view(exclusive) != "1") {
            GTEST_SKIP() << "Device-wide memory comparison requires an exclusive CUDA GPU";
        }

        // Warm the driver and nvCOMP before measuring the engine's device workspace.
        ASSERT_NO_FATAL_FAILURE(createEngine());
        ASSERT_NO_FATAL_FAILURE(warmUp(NIXL_WRITE));
        engine_.reset();

        size_t before_free = 0;
        size_t total = 0;
        ASSERT_EQ(cudaMemGetInfo(&before_free, &total), cudaSuccess);
        for (int iteration = 0; iteration < 4; ++iteration) {
            ASSERT_NO_FATAL_FAILURE(createEngine());
            engine_.reset();
        }
        size_t after_free = 0;
        ASSERT_EQ(cudaMemGetInfo(&after_free, &total), cudaSuccess);
        EXPECT_GE(after_free, before_free);
    }

    TEST_F(nvcompEngineTest, UsesStreamDeviceAndRestoresCallerDevice) {
        int count = 0;
        ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
        if (count < 2) {
            GTEST_SKIP() << "Cross-device placement requires two CUDA devices";
        }
        const auto source = snapshot(0);
        const auto other = (device_ + 1) % count;
        ASSERT_EQ(cudaSetDevice(other), cudaSuccess);
        const auto expect_caller_device = [other] {
            int current = -1;
            ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
            EXPECT_EQ(current, other);
        };

        ASSERT_NO_FATAL_FAILURE(createEngine());
        expect_caller_device();
        for (const auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            nixlBackendReqH *request = nullptr;
            ASSERT_NO_FATAL_FAILURE(prepare(op, request));
            const auto posted = post(op, request);
            expect_caller_device();
            const auto completed = waitFor(request, posted);
            expect_caller_device();
            ASSERT_EQ(completed, NIXL_SUCCESS);
            ASSERT_EQ(engine_->releaseReqH(request), NIXL_SUCCESS);
        }
        engine_.reset();
        expect_caller_device();

        ASSERT_EQ(cudaSetDevice(device_), cudaSuccess);
        const auto decoded = snapshot(2);
        const auto expected = std::span{source}.subspan(guard_bytes, plain_bytes);
        const auto actual = std::span{decoded}.subspan(guard_bytes, plain_bytes);
        EXPECT_TRUE(std::ranges::equal(actual, expected));
        const auto source_after = snapshot(0);
        EXPECT_EQ(source_after, source);
        expectGuards(source_after);
        expectGuards(snapshot(1));
        expectGuards(decoded);
    }

} // namespace
} // namespace nixl::nvcomp::test
