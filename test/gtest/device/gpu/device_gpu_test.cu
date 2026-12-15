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

#include "device_gpu_agent.h"
#include "common.h"
#include "device_gpu_mem_buffer.h"
#include "common/hw_info.h"

#include <nixl.h>
#include <gpu/nixl_device.cuh>

#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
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
// Poll until the transfer finishes or times out, and return its final status. At WARP and BLOCK
// level every thread of the group must call this, since the poll is a group operation.
template<level_t level = level_t::THREAD>
__device__ nixl_status_t
pollUntilDone(nixl_status_t status, xferStatusH &xfer_status) {
    const uint64_t deadline = globalTimerNs() + wait_timeout_ns;
    while ((status == NIXL_IN_PROG) && (globalTimerNs() < deadline)) {
        status = getXferStatus<level>(xfer_status);
    }
    return status;
}

template<level_t level = level_t::THREAD>
__device__ void
waitPosted(nixl_status_t status, xferStatusH &xfer_status) {
    const nixl_status_t final_status = pollUntilDone<level>(status, xfer_status);
    assert(final_status == NIXL_SUCCESS);
    (void)final_status;
}

template<level_t level = level_t::THREAD>
__device__ void
waitPostedWithSystemFence(nixl_status_t status, xferStatusH &xfer_status) {
    waitPosted<level>(status, xfer_status);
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
        assert(status == NIXL_SUCCESS);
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

// Byte `i` of a buffer filled with repeats of test_value.
__device__ unsigned char
expectedByte(size_t i) {
    return static_cast<unsigned char>(test_value >> (8 * (i % sizeof(test_value))));
}

// Pull the remote source into the local destination in chunk-sized pieces, then have every thread
// of the group check a share of the destination. A WARP or BLOCK get must leave all of its threads
// able to read the data once the call has completed, not just the leader that polled for it.
template<level_t level>
__global__ void
getKernel(void *dst_mvh,
          void *src_mvh,
          size_t bytes,
          size_t chunk,
          unsigned channel_id,
          const volatile unsigned char *local_data,
          unsigned *mismatches,
          int *direct) {
    if (getPtr(src_mvh, 0) != nullptr) {
        // Mapped remote memory: get() copies directly and never reaches the proxy.
        *direct = 1;
        return;
    }
    // At WARP and BLOCK level the group polls one handle: the leader tags it with the execution
    // mode that every thread then reads, so it has to live in shared memory.
    __shared__ xferStatusH xfer_status;
    for (size_t off = 0; off < bytes; off += chunk) {
        const memViewElem dst{dst_mvh, 0, off};
        const memViewElem src{src_mvh, 0, off};
        const nixl_status_t status = get<level>(dst, src, chunk, channel_id, 0, &xfer_status);
        assert(status == NIXL_IN_PROG);
        waitPostedWithSystemFence<level>(status, xfer_status);
    }
    for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) {
        if (local_data[i] != expectedByte(i)) {
            ::atomicAdd(mismatches, 1u);
        }
    }
}

// A get whose source or destination range does not fit its descriptor must complete with
// NIXL_ERR_INVALID_PARAM, not move data or hang. The error shows up when the transfer is polled.
__global__ void
getOutOfRangeKernel(void *dst_mvh,
                    void *src_mvh,
                    size_t bytes,
                    size_t dst_offset,
                    size_t src_offset,
                    int *final_status,
                    int *direct) {
    if (getPtr(src_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    const memViewElem dst{dst_mvh, 0, dst_offset};
    const memViewElem src{src_mvh, 0, src_offset};
    xferStatusH xfer_status;
    const nixl_status_t status = get(dst, src, bytes, 0, 0, &xfer_status);
    *final_status =
        static_cast<int>((status == NIXL_IN_PROG) ? pollUntilDone(status, xfer_status) : status);
}

void
waitForData(const memBuffer &actual, const memBuffer &expected) {
    const auto deadline = std::chrono::steady_clock::now() + data_arrival_timeout;
    while (!(actual == expected) && (std::chrono::steady_clock::now() < deadline)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// One value in managed memory, for a kernel to report back to the host.
template<typename T> class managedValue {
public:
    explicit managedValue(T initial = T{}) {
        if (cudaMallocManaged(&ptr_, sizeof(T)) != cudaSuccess) {
            throw std::runtime_error("Failed to allocate managed memory");
        }
        *ptr_ = initial;
    }

    managedValue(const managedValue &) = delete;
    managedValue &
    operator=(const managedValue &) = delete;

    ~managedValue() {
        cudaFree(ptr_);
    }

    [[nodiscard]] T *
    get() const noexcept {
        return ptr_;
    }

private:
    T *ptr_ = nullptr;
};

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

    // Pull `bytes` from a remote buffer into a local one, `chunk` bytes per get, and check the data
    // both in the kernel, by every thread of the group, and on the host. The sender pulls from the
    // receiver's registered memory. A completed get means the data is already in the local buffer,
    // so nothing waits before the check. Call it last in a test: it may skip.
    template<level_t level>
    void
    runGetTest(size_t bytes, size_t chunk, unsigned channel_id, unsigned threads) {
        if (!isProxy()) {
            GTEST_SKIP() << "GET tests need the CPU proxy";
        }
        const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value);
        std::vector<memBuffer> remote_mbs;
        remote_mbs.emplace_back(memBuffer{bytes, pattern.data()});
        std::vector<memBuffer> local_mbs;
        local_mbs.emplace_back(memBuffer{bytes});

        void *dst_mvh = prepLocalMemView(local_mbs);
        void *src_mvh = prepRemoteMemView(remote_mbs);

        managedValue<unsigned> mismatches;
        managedValue<int> direct;
        getKernel<level>
            <<<1, threads>>>(dst_mvh,
                             src_mvh,
                             bytes,
                             chunk,
                             channel_id,
                             reinterpret_cast<const unsigned char *>(local_mbs[0].ptr()),
                             mismatches.get(),
                             direct.get());
        // Launch errors are reported only here, not by cudaDeviceSynchronize().
        const cudaError_t launch_status = cudaGetLastError();
        ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        if (*direct.get() != 0) {
            GTEST_SKIP() << "The remote memory is mapped, so get() never enters the proxy ring";
        }
        EXPECT_EQ(*mismatches.get(), 0u);
        EXPECT_EQ(local_mbs[0], remote_mbs[0]);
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

TEST_P(test, getOffset) {
    runGetTest<level_t::THREAD>(size, half_size, 0, 1);
}

TEST_P(test, getChannel) {
    // Non-default channel, single 4 KiB get.
    constexpr size_t bytes = 4 * 1024;
    runGetTest<level_t::THREAD>(bytes, bytes, 1, 1);
}

TEST_P(test, getWarp) {
    constexpr size_t bytes = 4 * 1024;
    runGetTest<level_t::WARP>(bytes, bytes / 4, 0, 32);
}

TEST_P(test, getBlock) {
    constexpr size_t bytes = 4 * 1024;
    runGetTest<level_t::BLOCK>(bytes, bytes / 4, 1, 128);
}

TEST_P(test, getOutOfRange) {
    if (!isProxy()) {
        GTEST_SKIP() << "GET tests need the CPU proxy";
    }
    std::vector<memBuffer> remote_mbs;
    remote_mbs.emplace_back(memBuffer{size, &test_value});
    std::vector<memBuffer> local_mbs;
    local_mbs.emplace_back(memBuffer{size});

    void *dst_mvh = prepLocalMemView(local_mbs);
    void *src_mvh = prepRemoteMemView(remote_mbs);

    // One byte range that starts at the end of the descriptor, on the remote side and then on the
    // local side.
    const std::vector<std::pair<size_t, size_t>> offsets{{0, size}, {size, 0}};
    for (const auto &[dst_offset, src_offset] : offsets) {
        managedValue<int> final_status{static_cast<int>(NIXL_IN_PROG)};
        managedValue<int> direct;
        getOutOfRangeKernel<<<1, 1>>>(
            dst_mvh, src_mvh, size, dst_offset, src_offset, final_status.get(), direct.get());
        const cudaError_t launch_status = cudaGetLastError();
        ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        if (*direct.get() != 0) {
            GTEST_SKIP() << "The remote memory is mapped, so get() never enters the proxy ring";
        }
        EXPECT_EQ(*final_status.get(), static_cast<int>(NIXL_ERR_INVALID_PARAM))
            << "dst_offset=" << dst_offset << " src_offset=" << src_offset;
    }
    // Nothing was copied.
    EXPECT_EQ(local_mbs[0], memBuffer{size});
}

TEST_P(test, deferredPutFlush) {
    if (isProxy()) {
        GTEST_SKIP() << "GPU flush is unsupported in proxy mode";
    }
    // Skip before submitting deferred work when the UCX headers lack flush support.
#if __has_include(<ucp/api/device/ucp_device_impl.h>)
    if constexpr (!impl::ucx::flush_supported<level_t::THREAD>) {
        GTEST_SKIP() << "UCX device flush API is unavailable";
    }
#else
    GTEST_SKIP() << "UCX direct GPU API is unavailable";
#endif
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

INSTANTIATE_TEST_SUITE_P(deviceGpu,
                         test,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool> &info) {
                             return info.param ? "PROXY" : "UCX";
                         });
} // namespace nixl::gpu
