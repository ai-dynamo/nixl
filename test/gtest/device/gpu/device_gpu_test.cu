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

#include "device_gpu_agent.h"
#include "common.h"
#include "device_gpu_mem_buffer.h"
#include "common/hw_info.h"

#include <nixl.h>
#include <gpu/nixl_device.cuh>

#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <string>
#include <thread>

namespace {
constexpr uint64_t wait_timeout_ns{5ULL * 1000 * 1000 * 1000};
constexpr uint64_t test_value{0x1234567890ABCDEFULL};
constexpr size_t size{sizeof(test_value)};
constexpr size_t half_size{size / 2};
const std::string sender_agent_name{"sender"};
const std::string receiver_agent_name{"receiver"};
constexpr std::chrono::seconds data_arrival_timeout{5};

__device__ uint64_t
globalTimerNs() {
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}
} // namespace

namespace nixl::gpu {
__device__ void
waitPosted(nixl_status_t status, xferStatusH &xfer_status) {
    const uint64_t deadline = globalTimerNs() + wait_timeout_ns;
    while ((status == NIXL_IN_PROG) && (globalTimerNs() < deadline)) {
        status = getXferStatus(xfer_status);
    }
    assert(status == NIXL_SUCCESS);
}

__device__ void
waitPostedWithSystemFence(nixl_status_t status, xferStatusH &xfer_status) {
    waitPosted(status, xfer_status);
    __threadfence_system();
}

__global__ void
atomicAddKernel(void *counter_mvh) {
    memViewElem counter{counter_mvh, 0, 0};
    xferStatusH xfer_status;
    nixl_status_t status = atomicAdd(test_value, counter, 0, 0, &xfer_status);
    waitPostedWithSystemFence(status, xfer_status);
}

__device__ void
putAndComplete(const memViewElem &src,
               const memViewElem &dst,
               size_t bytes,
               unsigned channel_id,
               uint64_t put_flags) {
    xferStatusH xfer_status;
    auto status = put(src, dst, bytes, channel_id, put_flags, &xfer_status);
    assert(status == NIXL_IN_PROG);
    if (put_flags & flags::defer) {
        xferStatusH flush_status;
        status = flush(dst.mvh, channel_id, flush_status);
        waitPostedWithSystemFence(status, flush_status);
    } else {
        waitPostedWithSystemFence(status, xfer_status);
    }
}

__device__ void
putAndWait(const memViewElem &src, const memViewElem &dst, size_t size, unsigned channel_id = 0) {
    putAndComplete(src, dst, size, channel_id, 0);
}

__global__ void
putOffsetKernel(void *src_mvh, void *dst_mvh) {
    assert(threadIdx.x == 0);
    memViewElem src{src_mvh, 0, 0};
    memViewElem dst{dst_mvh, 0, 0};
    const nixl_status_t status = put(src, dst, half_size, 0, flags::defer);
    assert(status == NIXL_IN_PROG);

    src.offset = half_size;
    dst.offset = half_size;
    putAndWait(src, dst, half_size);
}

__global__ void
putChannelKernel(void *src_mvh, void *dst_mvh) {
    assert(threadIdx.x == 0);
    const memViewElem src{src_mvh, 0, 0};
    for (unsigned channel_id = 0; channel_id < 2; ++channel_id) {
        const memViewElem dst{dst_mvh, channel_id, 0};
        putAndWait(src, dst, size, channel_id);
    }
}

__global__ void
putFlushKernel(void *src_mvh,
               void *dst_mvh,
               size_t bytes,
               unsigned channel_id,
               uint64_t put_flags) {
    const memViewElem src{src_mvh, 0, 0};
    const memViewElem dst{dst_mvh, 0, 0};
    putAndComplete(src, dst, bytes, channel_id, put_flags);
}

// Posts a flush and waits for it, returning the final status (NIXL_IN_PROG on a timeout).
__device__ nixl_status_t
flushAndWait(void *remote_mvh, unsigned channel_id) {
    xferStatusH flush_status;
    nixl_status_t status = flush(remote_mvh, channel_id, flush_status);
    const uint64_t deadline = globalTimerNs() + wait_timeout_ns;
    while ((status == NIXL_IN_PROG) && (globalTimerNs() < deadline)) {
        status = getXferStatus(flush_status);
    }
    return status;
}

__global__ void
flushNothingKernel(void *dst_mvh, int *result) {
    *result = static_cast<int>(flushAndWait(dst_mvh, 0));
}

__global__ void
flushManyPutsKernel(void *src_mvh, void *dst_mvh, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const memViewElem src{src_mvh, 0, i * size};
        const memViewElem dst{dst_mvh, 0, i * size};
        const nixl_status_t put_status = put(src, dst, size, 0, 0); // no per-op wait
        assert(put_status == NIXL_IN_PROG);
        (void)put_status;
    }
    const nixl_status_t flush_status = flushAndWait(dst_mvh, 0);
    assert(flush_status == NIXL_SUCCESS);
    (void)flush_status;
}

__global__ void
flushOneChannelKernel(void *src_mvh, void *dst_mvh) {
    for (unsigned channel = 0; channel < 2; ++channel) {
        const memViewElem src{src_mvh, 0, 0};
        const memViewElem dst{dst_mvh, channel, 0};
        const nixl_status_t put_status = put(src, dst, size, channel, 0);
        assert(put_status == NIXL_IN_PROG);
        (void)put_status;
    }
    const nixl_status_t flush_status = flushAndWait(dst_mvh, 1); // channel 1 only
    assert(flush_status == NIXL_SUCCESS);
    (void)flush_status;
}

void
waitForData(const memBuffer &actual, const memBuffer &expected) {
    const auto deadline = std::chrono::steady_clock::now() + data_arrival_timeout;
    while (!(actual == expected) && (std::chrono::steady_clock::now() < deadline)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

class test : public testing::TestWithParam<bool> {
protected:
    void
    SetUp() override {
#ifndef HAVE_UCX_GPU_DEVICE_API
        if (!isProxy()) {
            GTEST_SKIP() << "UCX direct GPU API is unavailable";
        }
#endif
        if (::nixl::hwInfo::instance().numActiveIbPorts == 0) {
            GTEST_SKIP() << "No active IB port";
        }
        int count;
        if ((cudaGetDeviceCount(&count) != cudaSuccess) || (count < 1)) {
            GTEST_SKIP() << "No CUDA-capable GPU is available";
        }
        if (cudaSetDevice(0) != cudaSuccess) {
            FAIL() << "Failed to set CUDA device 0";
        }

        lig_ = std::make_unique<gtest::LogIgnoreGuard>(
            "IB device\\(s\\) were detected, but accelerated IB support was not found");

        senderAgent_ = std::make_unique<agent>(sender_agent_name, isProxy());
        receiverAgent_ = std::make_unique<agent>(receiver_agent_name, isProxy());
    }

    [[nodiscard]] void *
    prepRemoteMemView(const std::vector<memBuffer> &mbs) {
        receiverAgent_->registerMem(mbs);
        senderAgent_->loadRemoteMD(receiverAgent_->getLocalMD());
        return senderAgent_->prepRemoteMemView(mbs);
    }

    [[nodiscard]] void *
    prepLocalMemView(const std::vector<memBuffer> &mbs) {
        return senderAgent_->regAndPrepLocalMemView(mbs);
    }

    [[nodiscard]] bool
    isProxy() const {
        return GetParam();
    }

private:
    std::unique_ptr<gtest::LogIgnoreGuard> lig_;
    std::unique_ptr<agent> senderAgent_;
    std::unique_ptr<agent> receiverAgent_;
};

TEST_P(test, atomicAdd) {
    std::vector<memBuffer> counters;
    counters.emplace_back(std::move(memBuffer{size}));

    void *counter_mvh = prepRemoteMemView(counters);

    atomicAddKernel<<<1, 1>>>(counter_mvh);
    // Launch errors are reported only here, not by cudaDeviceSynchronize().
    const cudaError_t launch_status = cudaGetLastError();
    ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);

    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const memBuffer expected{size, &test_value};
    waitForData(counters[0], expected);
    EXPECT_EQ(counters[0], expected);
}

TEST_P(test, putOffset) {
    std::vector<memBuffer> src_mbs;
    src_mbs.emplace_back(std::move(memBuffer{size, &test_value}));
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(std::move(memBuffer{size}));

    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    putOffsetKernel<<<1, 1>>>(src_mvh, dst_mvh);
    // Launch errors are reported only here, not by cudaDeviceSynchronize().
    const cudaError_t launch_status = cudaGetLastError();
    ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);

    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    waitForData(dst_mbs[0], src_mbs[0]);
    EXPECT_EQ(src_mbs[0], dst_mbs[0]);
}

TEST_P(test, putChannel) {
    std::vector<memBuffer> src_mbs;
    src_mbs.emplace_back(std::move(memBuffer{size, &test_value}));
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(std::move(memBuffer{size}));
    dst_mbs.emplace_back(std::move(memBuffer{size}));

    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    putChannelKernel<<<1, 1>>>(src_mvh, dst_mvh);
    // Launch errors are reported only here, not by cudaDeviceSynchronize().
    const cudaError_t launch_status = cudaGetLastError();
    ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);

    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    waitForData(dst_mbs[0], src_mbs[0]);
    waitForData(dst_mbs[1], src_mbs[0]);
    EXPECT_EQ(src_mbs[0], dst_mbs[0]);
    EXPECT_EQ(src_mbs[0], dst_mbs[1]);
}

TEST_P(test, deferredPutFlush) {
    if (!isProxy()) {
        // Skip before submitting deferred work when the UCX headers lack flush support.
#if __has_include(<ucp/api/device/ucp_device_impl.h>)
        if constexpr (!impl::ucx::flush_supported<level_t::THREAD>) {
            GTEST_SKIP() << "UCX device flush API is unavailable";
        }
#else
        GTEST_SKIP() << "UCX direct GPU API is unavailable";
#endif
    }
    constexpr size_t bytes = 4 * 1024;
    const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value);
    std::vector<memBuffer> src_mbs;
    src_mbs.emplace_back(memBuffer{bytes, pattern.data()});
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(memBuffer{bytes});

    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);
    // Exercise a non-default channel and complete solely through flush.
    putFlushKernel<<<1, 1>>>(src_mvh, dst_mvh, bytes, 1, flags::defer);
    const cudaError_t launch_status = cudaGetLastError();
    ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(src_mbs[0], dst_mbs[0]);
}

// The flush tests below run only with the CPU proxy; otherwise they do nothing.
TEST_P(test, flushNothing) {
    if (!isProxy()) {
        return;
    }
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(memBuffer{size});
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    int *result = nullptr;
    ASSERT_EQ(cudaMallocManaged(&result, sizeof(int)), cudaSuccess);
    *result = -1;
    flushNothingKernel<<<1, 1>>>(dst_mvh, result);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(*result, static_cast<int>(NIXL_SUCCESS));
    cudaFree(result);
}

TEST_P(test, flushManyPuts) {
    if (!isProxy()) {
        return;
    }
    constexpr size_t count = 8;
    const std::vector<uint64_t> pattern(count, test_value);
    std::vector<memBuffer> src_mbs;
    src_mbs.emplace_back(memBuffer{count * size, pattern.data()});
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(memBuffer{count * size});

    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);
    flushManyPutsKernel<<<1, 1>>>(src_mvh, dst_mvh, count);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    // Checked at once, with no waitForData: flush has waited for every put.
    EXPECT_EQ(src_mbs[0], dst_mbs[0]);
}

TEST_P(test, flushOneChannel) {
    if (!isProxy()) {
        return;
    }
    std::vector<memBuffer> src_mbs;
    src_mbs.emplace_back(memBuffer{size, &test_value});
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(memBuffer{size});
    dst_mbs.emplace_back(memBuffer{size});

    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);
    flushOneChannelKernel<<<1, 1>>>(src_mvh, dst_mvh);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(src_mbs[0], dst_mbs[1]); // the flushed channel: already there
    waitForData(dst_mbs[0], src_mbs[0]); // the other channel is not flushed, so it may lag
    EXPECT_EQ(src_mbs[0], dst_mbs[0]);
}

// Flush against fake rings: the test plays the host proxy, so it needs no UCX or IB. This covers
// what the loopback tests cannot: several groups of rings, partial completion, a latched error and
// shutdown. All control words live in mapped host memory (unified addressing is assumed).
namespace {
    template<typename T>
    T *
    hostMapped(size_t count) {
        void *p = nullptr;
        EXPECT_EQ(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocMapped), cudaSuccess);
        std::memset(p, 0, count * sizeof(T));
        return static_cast<T *>(p);
    }

    // What the host proxy does when it retires ops up to `last` on one ring.
    void
    retire(nixlProxyCompletionSlot &slot, uint64_t &consumer, uint64_t last, nixl_status_t status) {
        slot.completion_status = status;
        if (status < 0) {
            __atomic_store_n(&slot.failed_idx, last, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&slot.completed_idx, last, __ATOMIC_RELEASE);
        __atomic_store_n(&consumer, last, __ATOMIC_RELEASE);
    }
} // namespace

__global__ void
flushFakeKernel(void *view, int *result) {
    xferStatusH flush_status;
    nixl_status_t status = impl::proxy::flush<level_t::THREAD>(view, 0, &flush_status);
    while (status == NIXL_IN_PROG) {
        status = impl::proxy::getXferStatus<level_t::THREAD>(flush_status);
    }
    *result = static_cast<int>(status);
}

class proxyFlushRings : public testing::Test {
protected:
    static constexpr uint32_t peers = 9; // three groups of three rings

    void
    SetUp() override {
        int count = 0;
        if ((cudaGetDeviceCount(&count) != cudaSuccess) || (count < 1)) {
            GTEST_SKIP() << "No CUDA-capable GPU is available";
        }
        if (cudaSetDevice(0) != cudaSuccess) {
            FAIL() << "Failed to set CUDA device 0";
        }
        producer_ = hostMapped<uint64_t>(peers);
        consumer_ = hostMapped<uint64_t>(peers);
        shutdown_ = hostMapped<uint64_t>(1);
        slots_ = hostMapped<nixlProxyCompletionSlot>(peers);
        work_rings_ = hostMapped<nixlProxyWorkRing>(peers);
        rings_ = hostMapped<nixlProxyRingDesc>(peers);
        ctx_ = hostMapped<nixlProxyDeviceContextData>(1);
        result_ = hostMapped<int>(1);
        for (uint32_t i = 0; i < peers; ++i) {
            work_rings_[i].producer_idx = &producer_[i];
            work_rings_[i].consumer_idx = &consumer_[i];
            rings_[i].work_ring = &work_rings_[i];
            rings_[i].completion_slot = &slots_[i];
        }
        ctx_->rings = rings_;
        ctx_->max_peers = peers;
        ctx_->num_channels = 1;
        ctx_->shutdown_word = shutdown_;

        view_ = reinterpret_cast<nixlProxyDeviceMemView *>(
            hostMapped<char>(nixlProxyDeviceMemViewBytes(0, peers)));
        view_->context = ctx_;
        view_->direct_ptr_count = 0;
        view_->peer_count = peers;
        auto *peer_ids = reinterpret_cast<uint32_t *>(view_ + 1);
        for (uint32_t i = 0; i < peers; ++i) {
            peer_ids[i] = i;
        }
        ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
    }

    void
    TearDown() override {
        if (stream_ != nullptr) {
            // Release a kernel that is still waiting before synchronizing.
            __atomic_store_n(shutdown_,
                             static_cast<uint64_t>(nixl_proxy_control_state_t::SHUTDOWN),
                             __ATOMIC_RELEASE);
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
    }

    void
    launch() {
        *result_ = -12345;
        flushFakeKernel<<<1, 1, 0, stream_>>>(view_, result_);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    }

    [[nodiscard]] bool
    kernelRunning() const {
        return cudaStreamQuery(stream_) == cudaErrorNotReady;
    }

    void
    finish() {
        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
    }

    uint64_t *producer_ = nullptr;
    uint64_t *consumer_ = nullptr;
    uint64_t *shutdown_ = nullptr;
    nixlProxyCompletionSlot *slots_ = nullptr;
    nixlProxyWorkRing *work_rings_ = nullptr;
    nixlProxyRingDesc *rings_ = nullptr;
    nixlProxyDeviceContextData *ctx_ = nullptr;
    nixlProxyDeviceMemView *view_ = nullptr;
    int *result_ = nullptr;
    cudaStream_t stream_ = nullptr;
};

TEST_F(proxyFlushRings, nothingPostedReturnsAtOnce) {
    launch();
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, noPeersCompletesAtOnce) {
    view_->peer_count = 0;
    launch();
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, waitsForEveryGroup) {
    for (uint32_t i = 0; i < peers; ++i) {
        producer_[i] = 5;
    }
    launch();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_TRUE(kernelRunning());
    // The first two groups complete, so the flush moves on to the third and still has to wait.
    for (uint32_t i = 0; i < peers - 1; ++i) {
        retire(slots_[i], consumer_[i], 5, NIXL_SUCCESS);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_TRUE(kernelRunning()); // the last ring is still pending
    retire(slots_[peers - 1], consumer_[peers - 1], 5, NIXL_SUCCESS);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, laterGroupWaitsEvenIfEarlierRingsAreIdle) {
    // Only a ring of the last group has work. The flush must still reach it, group by group.
    producer_[7] = 3;
    launch();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_TRUE(kernelRunning());
    retire(slots_[7], consumer_[7], 3, NIXL_SUCCESS);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, reportsLatchedError) {
    for (uint32_t i = 0; i < peers; ++i) {
        producer_[i] = 5;
    }
    for (uint32_t i = 0; i < peers; ++i) {
        const bool fails = (i == 6);
        retire(slots_[i], consumer_[i], fails ? 2 : 5, fails ? NIXL_ERR_BACKEND : NIXL_SUCCESS);
        // The host advances consumer_idx past failed ops as well.
        __atomic_store_n(&consumer_[i], uint64_t{5}, __ATOMIC_RELEASE);
    }
    launch();
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_ERR_BACKEND));
}

TEST_F(proxyFlushRings, shutdownEndsTheWait) {
    producer_[0] = 5;
    launch();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    __atomic_store_n(
        shutdown_, static_cast<uint64_t>(nixl_proxy_control_state_t::SHUTDOWN), __ATOMIC_RELEASE);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_ERR_BACKEND));
}

INSTANTIATE_TEST_SUITE_P(deviceGpu,
                         test,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool> &info) {
                             return info.param ? "PROXY" : "UCX";
                         });
} // namespace nixl::gpu
