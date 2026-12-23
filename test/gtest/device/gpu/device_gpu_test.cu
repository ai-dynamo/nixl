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
constexpr const char *proxy_only_message = "Flush tests need the CPU proxy";
constexpr const char *direct_put_message =
    "The remote memory is mapped, so put() never enters the proxy ring";

__device__ uint64_t
globalTimerNs() {
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}
} // namespace

namespace nixl::gpu {
// Whether the deadline has passed, decided once for the whole group. The poll below is a group
// operation, so no thread of a WARP or BLOCK may leave the loop while the others are still waiting
// at a barrier or shuffle inside getXferStatus.
template<level_t level>
__device__ bool
deadlinePassed(uint64_t deadline) {
    const bool expired = globalTimerNs() >= deadline;
    if constexpr (level == level_t::WARP) {
        return __shfl_sync(0xffffffffu, expired, 0);
    } else if constexpr (level == level_t::BLOCK) {
        __shared__ bool block_expired;
        __syncthreads(); // every thread has read the previous decision
        if (threadIdx.x == 0) {
            block_expired = expired;
        }
        __syncthreads();
        return block_expired;
    } else {
        return expired;
    }
}

// Poll until the transfer finishes or times out, and return its final status. At WARP and BLOCK
// level every thread of the group must call this, since the poll is a group operation.
template<level_t level = level_t::THREAD>
__device__ nixl_status_t
pollUntilDone(nixl_status_t status, xferStatusH &xfer_status) {
    const uint64_t deadline = globalTimerNs() + wait_timeout_ns;
    while ((status == NIXL_IN_PROG) && !deadlinePassed<level>(deadline)) {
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

// Byte `i` of a buffer filled with repeats of `value`.
__device__ unsigned char
expectedByte(uint64_t value, size_t i) {
    return static_cast<unsigned char>(value >> (8 * (i % sizeof(value))));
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
          unsigned channels,
          uint64_t value,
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
        // Spread the chunks over `channels` consecutive channels, starting at channel_id.
        const auto channel = channel_id + static_cast<unsigned>((off / chunk) % channels);
        const nixl_status_t status = get<level>(dst, src, chunk, channel, 0, &xfer_status);
        assert(status == NIXL_IN_PROG);
        waitPostedWithSystemFence<level>(status, xfer_status);
    }
    for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) {
        if (local_data[i] != expectedByte(value, i)) {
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
                    unsigned channel,
                    int *final_status,
                    int *direct) {
    if (getPtr(src_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    const memViewElem dst{dst_mvh, 0, dst_offset};
    const memViewElem src{src_mvh, 0, src_offset};
    xferStatusH xfer_status;
    const nixl_status_t status = get(dst, src, bytes, channel, 0, &xfer_status);
    *final_status =
        static_cast<int>((status == NIXL_IN_PROG) ? pollUntilDone(status, xfer_status) : status);
}

// Up to max_in_flight gets in flight at once, each with its own status, then wait for all.
constexpr unsigned max_in_flight = 64;

__global__ void
getManyKernel(void *dst_mvh,
              void *src_mvh,
              size_t chunk,
              unsigned count,
              unsigned channels,
              unsigned *failures,
              int *direct) {
    if (getPtr(src_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    xferStatusH xfer_status[max_in_flight];
    for (unsigned i = 0; i < count; ++i) {
        const memViewElem dst{dst_mvh, 0, i * chunk};
        const memViewElem src{src_mvh, 0, i * chunk};
        if (get(dst, src, chunk, i % channels, 0, &xfer_status[i]) != NIXL_IN_PROG) {
            ++*failures;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        if (pollUntilDone(NIXL_IN_PROG, xfer_status[i]) != NIXL_SUCCESS) {
            ++*failures;
        }
    }
    __threadfence_system();
}

// One get from each of `buffers` remote buffers into its own local buffer.
__global__ void
getBuffersKernel(void *dst_mvh,
                 void *src_mvh,
                 size_t bytes,
                 unsigned buffers,
                 unsigned *failures,
                 int *direct) {
    if (getPtr(src_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    for (unsigned i = 0; i < buffers; ++i) {
        const memViewElem dst{dst_mvh, i, 0};
        const memViewElem src{src_mvh, i, 0};
        xferStatusH xfer_status;
        const nixl_status_t status = get(dst, src, bytes, 0, 0, &xfer_status);
        if (status != NIXL_IN_PROG || pollUntilDone(status, xfer_status) != NIXL_SUCCESS) {
            ++*failures;
        }
    }
    __threadfence_system();
}

// Heavy traffic: every thread of every block gets chunk after chunk, waiting for each, so many
// gets are in flight at once on every channel.
__global__ void
getStressKernel(void *dst_mvh,
                void *src_mvh,
                size_t chunks,
                size_t chunk,
                unsigned channels,
                unsigned *failures,
                int *direct) {
    if (getPtr(src_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    const size_t threads = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < chunks;
         i += threads) {
        const memViewElem dst{dst_mvh, 0, i * chunk};
        const memViewElem src{src_mvh, 0, i * chunk};
        xferStatusH xfer_status;
        nixl_status_t status =
            get(dst, src, chunk, static_cast<unsigned>(i % channels), 0, &xfer_status);
        if (status == NIXL_IN_PROG) {
            status = pollUntilDone(status, xfer_status);
        }
        if (status != NIXL_SUCCESS) {
            ::atomicAdd(failures, 1u);
        }
        __threadfence_system();
    }
}

// Post a flush on `channel_id` and wait for it. At WARP and BLOCK level every thread of the group
// calls this, and the handle must be shared by the group.
template<level_t level = level_t::THREAD>
__device__ nixl_status_t
flushAndWait(const nixlMemViewH &remote, unsigned channel_id, xferStatusH &flush_status) {
    const nixl_status_t status = flush<level>(remote, channel_id, flush_status);
    const nixl_status_t final_status = pollUntilDone<level>(status, flush_status);
    __threadfence_system();
    return final_status;
}

// One thread posts `count` deferred puts of `chunk` bytes, chunk i on channel i % channels, with a
// flush of that channel after every `flush_every` puts (0: none), and then a flush of every
// channel. Only the flushes complete the puts.
__global__ void
flushPostKernel(void *src_mvh,
                void *dst_mvh,
                size_t chunk,
                unsigned count,
                unsigned channels,
                unsigned flush_every,
                unsigned *failures,
                int *direct) {
    if (getPtr(dst_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    xferStatusH flush_status;
    for (unsigned i = 0; i < count; ++i) {
        const memViewElem src{src_mvh, 0, i * chunk};
        const memViewElem dst{dst_mvh, 0, i * chunk};
        if (put(src, dst, chunk, i % channels, flags::defer) != NIXL_IN_PROG) {
            ++*failures;
        }
        if (flush_every != 0 && (i + 1) % flush_every == 0 &&
            flushAndWait(dst_mvh, i % channels, flush_status) != NIXL_SUCCESS) {
            ++*failures;
        }
    }
    for (unsigned c = 0; c < channels; ++c) {
        if (flushAndWait(dst_mvh, c, flush_status) != NIXL_SUCCESS) {
            ++*failures;
        }
    }
}

// Flush with nothing posted: it must succeed at once.
__global__ void
flushEmptyKernel(void *dst_mvh, unsigned *failures, int *direct) {
    if (getPtr(dst_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    xferStatusH flush_status;
    for (unsigned i = 0; i < 2; ++i) {
        if (flushAndWait(dst_mvh, 0, flush_status) != NIXL_SUCCESS) {
            ++*failures;
        }
    }
}

// One put to each of `buffers` remote buffers, then one flush.
__global__ void
flushBuffersKernel(void *src_mvh,
                   void *dst_mvh,
                   size_t bytes,
                   unsigned buffers,
                   unsigned *failures,
                   int *direct) {
    if (getPtr(dst_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    for (unsigned i = 0; i < buffers; ++i) {
        const memViewElem src{src_mvh, i, 0};
        const memViewElem dst{dst_mvh, i, 0};
        if (put(src, dst, bytes, 0, flags::defer) != NIXL_IN_PROG) {
            ++*failures;
        }
    }
    xferStatusH flush_status;
    if (flushAndWait(dst_mvh, 0, flush_status) != NIXL_SUCCESS) {
        ++*failures;
    }
}

// Puts on channels 0 and 1, but a flush of channel 1 only: what was put on channel 1 must have
// arrived when the flush completes.
__global__ void
flushChannelKernel(void *src_mvh, void *dst_mvh, size_t bytes, unsigned *failures, int *direct) {
    if (getPtr(dst_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    for (unsigned channel = 0; channel < 2; ++channel) {
        const memViewElem src{src_mvh, channel, 0};
        const memViewElem dst{dst_mvh, channel, 0};
        if (put(src, dst, bytes, channel, flags::defer) != NIXL_IN_PROG) {
            ++*failures;
        }
    }
    xferStatusH flush_status;
    if (flushAndWait(dst_mvh, 1, flush_status) != NIXL_SUCCESS) {
        ++*failures;
    }
    // Complete the put on channel 0 too, so that nothing is left running at the end.
    if (flushAndWait(dst_mvh, 0, flush_status) != NIXL_SUCCESS) {
        ++*failures;
    }
}

// Every thread of a block posts a put of one chunk, then the block flushes its channel together.
// The flush itself waits for all the threads, so the puts need no barrier before it.
__global__ void
flushBlockKernel(void *src_mvh,
                 void *dst_mvh,
                 size_t chunk,
                 unsigned channels,
                 unsigned *failures,
                 int *direct) {
    if (getPtr(dst_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    __shared__ xferStatusH flush_status;
    const size_t i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
    const memViewElem src{src_mvh, 0, i * chunk};
    const memViewElem dst{dst_mvh, 0, i * chunk};
    const unsigned channel = blockIdx.x % channels;
    if (put(src, dst, chunk, channel, flags::defer) != NIXL_IN_PROG) {
        ::atomicAdd(failures, 1u);
    }
    if (flushAndWait<level_t::BLOCK>(dst_mvh, channel, flush_status) != NIXL_SUCCESS) {
        ::atomicAdd(failures, 1u);
    }
}

// The same for the whole grid, which has to be launched cooperatively. The handle is shared by
// the grid, so it lives in global memory.
__device__ xferStatusH grid_flush_status;

__global__ void
flushGridKernel(void *src_mvh,
                void *dst_mvh,
                size_t chunk,
                unsigned channel_id,
                unsigned *failures,
                int *direct) {
    if (getPtr(dst_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    const size_t i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
    const memViewElem src{src_mvh, 0, i * chunk};
    const memViewElem dst{dst_mvh, 0, i * chunk};
    if (put(src, dst, chunk, channel_id, flags::defer) != NIXL_IN_PROG) {
        ::atomicAdd(failures, 1u);
    }
    if (flushAndWait<level_t::GRID>(dst_mvh, channel_id, grid_flush_status) != NIXL_SUCCESS) {
        ::atomicAdd(failures, 1u);
    }
}

// A failed put on its own channel: flushes of other channels, and of marks before the failure,
// still succeed, while a flush after it reports NIXL_ERR_INVALID_PARAM. results[]: 0 the flush
// after a valid put, 1 the failed put's own status, 2 the flush after it, 3 a flush after a later
// valid put on the same channel, 4 a flush of the good channel again.
__global__ void
flushFailedKernel(void *src_mvh,
                  void *dst_mvh,
                  size_t bytes,
                  unsigned good_channel,
                  unsigned bad_channel,
                  int *results,
                  int *direct) {
    if (getPtr(dst_mvh, 0) != nullptr) {
        *direct = 1;
        return;
    }
    xferStatusH flush_status;
    const memViewElem src0{src_mvh, 0, 0};
    const memViewElem dst0{dst_mvh, 0, 0};
    put(src0, dst0, bytes, good_channel, flags::defer);
    results[0] = flushAndWait(dst_mvh, good_channel, flush_status);

    // The destination offset is one past the end of the remote buffer.
    const memViewElem bad_dst{dst_mvh, 0, bytes};
    xferStatusH put_status;
    nixl_status_t put_result = put(src0, bad_dst, bytes, bad_channel, 0, &put_status);
    if (put_result == NIXL_IN_PROG) {
        put_result = pollUntilDone(put_result, put_status);
    }
    results[1] = put_result;
    results[2] = flushAndWait(dst_mvh, bad_channel, flush_status);

    put(src0, dst0, bytes, bad_channel, flags::defer);
    results[3] = flushAndWait(dst_mvh, bad_channel, flush_status);
    results[4] = flushAndWait(dst_mvh, good_channel, flush_status);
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
    runGetTest(size_t bytes,
               size_t chunk,
               unsigned channel_id,
               unsigned threads,
               unsigned channels = 1) {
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
                             channels,
                             test_value,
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

    // Check that the last kernel launched and has finished. Launch errors are reported only by
    // cudaGetLastError(), not by cudaDeviceSynchronize().
    [[nodiscard]] bool
    kernelDone() {
        const cudaError_t launch_status = cudaGetLastError();
        EXPECT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
        return launch_status == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }

    // `count` deferred puts of 256 bytes, chunk i on channel i % channels, with a flush of that
    // channel after every `flush_every` puts (0: none) and a final flush of every channel. Only
    // the flushes complete the puts, and the data is compared at once. Call it last in a test: it
    // may skip.
    void
    runFlushPostTest(unsigned channels, unsigned flush_every) {
        constexpr size_t chunk = 256;
        constexpr unsigned count = 64;
        constexpr size_t bytes = count * chunk;
        const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value);
        std::vector<memBuffer> src_mbs;
        src_mbs.emplace_back(memBuffer{bytes, pattern.data()});
        std::vector<memBuffer> dst_mbs;
        dst_mbs.emplace_back(memBuffer{bytes});
        void *src_mvh = prepLocalMemView(src_mbs);
        void *dst_mvh = prepRemoteMemView(dst_mbs);

        managedValue<unsigned> failures;
        managedValue<int> direct;
        flushPostKernel<<<1, 1>>>(
            src_mvh, dst_mvh, chunk, count, channels, flush_every, failures.get(), direct.get());
        ASSERT_TRUE(kernelDone());
        if (*direct.get() != 0) {
            GTEST_SKIP() << direct_put_message;
        }
        EXPECT_EQ(*failures.get(), 0u);
        waitForData(dst_mbs[0], src_mbs[0]);
        EXPECT_EQ(dst_mbs[0], src_mbs[0]);
    }

    // Every thread of every block posts a put of one chunk, then each block (or the whole grid)
    // flushes. Call it last in a test: it may skip.
    void
    runFlushGroupTest(unsigned blocks, unsigned threads, unsigned channels, bool cooperative) {
        constexpr size_t chunk = 256;
        const size_t bytes = static_cast<size_t>(blocks) * threads * chunk;
        const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value);
        std::vector<memBuffer> src_mbs;
        src_mbs.emplace_back(memBuffer{bytes, pattern.data()});
        std::vector<memBuffer> dst_mbs;
        dst_mbs.emplace_back(memBuffer{bytes});
        void *src_mvh = prepLocalMemView(src_mbs);
        void *dst_mvh = prepRemoteMemView(dst_mbs);

        managedValue<unsigned> failures;
        managedValue<int> direct;
        if (cooperative) {
            unsigned channel_id = 0;
            size_t chunk_arg = chunk;
            unsigned *failures_ptr = failures.get();
            int *direct_ptr = direct.get();
            void *args[] = {
                &src_mvh, &dst_mvh, &chunk_arg, &channel_id, &failures_ptr, &direct_ptr};
            ASSERT_EQ(cudaLaunchCooperativeKernel(
                          reinterpret_cast<void *>(flushGridKernel), blocks, threads, args),
                      cudaSuccess);
        } else {
            flushBlockKernel<<<blocks, threads>>>(
                src_mvh, dst_mvh, chunk, channels, failures.get(), direct.get());
        }
        ASSERT_TRUE(kernelDone());
        if (*direct.get() != 0) {
            GTEST_SKIP() << direct_put_message;
        }
        EXPECT_EQ(*failures.get(), 0u);
        waitForData(dst_mbs[0], src_mbs[0]);
        EXPECT_EQ(dst_mbs[0], src_mbs[0]);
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
    // local side. The first error latches its channel, so each case gets a channel of its own:
    // otherwise the second would report the first one's error whatever its own check does.
    const std::vector<std::pair<size_t, size_t>> offsets{{0, size}, {size, 0}};
    unsigned channel = 0;
    for (const auto &[dst_offset, src_offset] : offsets) {
        managedValue<int> final_status{static_cast<int>(NIXL_IN_PROG)};
        managedValue<int> direct;
        getOutOfRangeKernel<<<1, 1>>>(dst_mvh,
                                      src_mvh,
                                      size,
                                      dst_offset,
                                      src_offset,
                                      channel++,
                                      final_status.get(),
                                      direct.get());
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

// The same scenarios as the cross-node demo: many gets in flight, several buffers, several
// channels, repeated rounds over new data, and heavy traffic.
TEST_P(test, getMany) {
    if (!isProxy()) {
        GTEST_SKIP() << "GET tests need the CPU proxy";
    }
    constexpr size_t chunk = 256;
    constexpr size_t bytes = max_in_flight * chunk;
    const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value);
    std::vector<memBuffer> remote_mbs;
    remote_mbs.emplace_back(memBuffer{bytes, pattern.data()});
    std::vector<memBuffer> local_mbs;
    local_mbs.emplace_back(memBuffer{bytes});

    void *dst_mvh = prepLocalMemView(local_mbs);
    void *src_mvh = prepRemoteMemView(remote_mbs);

    managedValue<unsigned> failures;
    managedValue<int> direct;
    getManyKernel<<<1, 1>>>(
        dst_mvh, src_mvh, chunk, max_in_flight, 2, failures.get(), direct.get());
    const cudaError_t launch_status = cudaGetLastError();
    ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    if (*direct.get() != 0) {
        GTEST_SKIP() << "The remote memory is mapped, so get() never enters the proxy ring";
    }
    EXPECT_EQ(*failures.get(), 0u);
    EXPECT_EQ(local_mbs[0], remote_mbs[0]);
}

TEST_P(test, getBuffers) {
    if (!isProxy()) {
        GTEST_SKIP() << "GET tests need the CPU proxy";
    }
    constexpr unsigned buffers = 4;
    constexpr size_t bytes = 1024;
    std::vector<memBuffer> remote_mbs;
    std::vector<memBuffer> local_mbs;
    for (unsigned i = 0; i < buffers; ++i) {
        // A different pattern in each remote buffer, so a get from the wrong one is caught.
        const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value + i);
        remote_mbs.emplace_back(memBuffer{bytes, pattern.data()});
        local_mbs.emplace_back(memBuffer{bytes});
    }

    void *dst_mvh = prepLocalMemView(local_mbs);
    void *src_mvh = prepRemoteMemView(remote_mbs);

    managedValue<unsigned> failures;
    managedValue<int> direct;
    getBuffersKernel<<<1, 1>>>(dst_mvh, src_mvh, bytes, buffers, failures.get(), direct.get());
    const cudaError_t launch_status = cudaGetLastError();
    ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    if (*direct.get() != 0) {
        GTEST_SKIP() << "The remote memory is mapped, so get() never enters the proxy ring";
    }
    EXPECT_EQ(*failures.get(), 0u);
    for (unsigned i = 0; i < buffers; ++i) {
        EXPECT_EQ(local_mbs[i], remote_mbs[i]) << "buffer " << i;
    }
}

TEST_P(test, getChannels) {
    // Chunks spread over four channels.
    constexpr size_t bytes = 4 * 1024;
    runGetTest<level_t::THREAD>(bytes, bytes / 16, 0, 1, 4);
}

TEST_P(test, getRounds) {
    if (!isProxy()) {
        GTEST_SKIP() << "GET tests need the CPU proxy";
    }
    constexpr size_t bytes = 4 * 1024;
    constexpr unsigned rounds = 4;
    std::vector<memBuffer> remote_mbs;
    remote_mbs.emplace_back(memBuffer{bytes});
    std::vector<memBuffer> local_mbs;
    local_mbs.emplace_back(memBuffer{bytes});

    void *dst_mvh = prepLocalMemView(local_mbs);
    void *src_mvh = prepRemoteMemView(remote_mbs);

    for (unsigned round = 0; round < rounds; ++round) {
        // New data in the remote buffer and zeroed local memory: only a real get of the new data
        // can pass, never a stale or cached copy.
        const uint64_t value = test_value + round;
        const std::vector<uint64_t> pattern(bytes / sizeof(value), value);
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void *>(remote_mbs[0].ptr()),
                             pattern.data(),
                             bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(reinterpret_cast<void *>(local_mbs[0].ptr()), 0, bytes), cudaSuccess);

        managedValue<unsigned> mismatches;
        managedValue<int> direct;
        getKernel<level_t::THREAD>
            <<<1, 1>>>(dst_mvh,
                       src_mvh,
                       bytes,
                       bytes / 4,
                       0,
                       1,
                       value,
                       reinterpret_cast<const unsigned char *>(local_mbs[0].ptr()),
                       mismatches.get(),
                       direct.get());
        const cudaError_t launch_status = cudaGetLastError();
        ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (*direct.get() != 0) {
            GTEST_SKIP() << "The remote memory is mapped, so get() never enters the proxy ring";
        }
        EXPECT_EQ(*mismatches.get(), 0u) << "round " << round;
        EXPECT_EQ(local_mbs[0], remote_mbs[0]) << "round " << round;
    }
}

TEST_P(test, getStress) {
    if (!isProxy()) {
        GTEST_SKIP() << "GET tests need the CPU proxy";
    }
    constexpr size_t chunk = 4 * 1024;
    constexpr size_t chunks = 256;
    constexpr size_t bytes = chunks * chunk;
    constexpr unsigned blocks = 4;
    constexpr unsigned threads = 128;
    constexpr unsigned rounds = 2;
    const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value);
    std::vector<memBuffer> remote_mbs;
    remote_mbs.emplace_back(memBuffer{bytes, pattern.data()});
    std::vector<memBuffer> local_mbs;
    local_mbs.emplace_back(memBuffer{bytes});

    void *dst_mvh = prepLocalMemView(local_mbs);
    void *src_mvh = prepRemoteMemView(remote_mbs);

    for (unsigned round = 0; round < rounds; ++round) {
        ASSERT_EQ(cudaMemset(reinterpret_cast<void *>(local_mbs[0].ptr()), 0, bytes), cudaSuccess);
        managedValue<unsigned> failures;
        managedValue<int> direct;
        getStressKernel<<<blocks, threads>>>(
            dst_mvh, src_mvh, chunks, chunk, 4, failures.get(), direct.get());
        const cudaError_t launch_status = cudaGetLastError();
        ASSERT_EQ(launch_status, cudaSuccess) << cudaGetErrorString(launch_status);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (*direct.get() != 0) {
            GTEST_SKIP() << "The remote memory is mapped, so get() never enters the proxy ring";
        }
        EXPECT_EQ(*failures.get(), 0u) << "round " << round;
        EXPECT_EQ(local_mbs[0], remote_mbs[0]) << "round " << round;
    }
}

// Flush tests, the same scenarios as the cross-node demo. A flush that reports success means the
// host proxy has completed the puts, so the data is compared at once, with no waiting. Each test
// skips when the remote memory is directly mapped, because then the puts never enter the proxy
// rings and the flush has nothing to wait for.
TEST_P(test, flushEmpty) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(memBuffer{size});
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    managedValue<unsigned> failures;
    managedValue<int> direct;
    flushEmptyKernel<<<1, 1>>>(dst_mvh, failures.get(), direct.get());
    ASSERT_TRUE(kernelDone());
    if (*direct.get() != 0) {
        GTEST_SKIP() << direct_put_message;
    }
    EXPECT_EQ(*failures.get(), 0u);
    // Nothing was written.
    EXPECT_EQ(dst_mbs[0], memBuffer{size});
}

TEST_P(test, flushMany) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    runFlushPostTest(1, 0);
}

TEST_P(test, flushChannels) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    runFlushPostTest(4, 0);
}

TEST_P(test, flushMulti) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    // Several flushes in one kernel, with puts in between.
    runFlushPostTest(1, 8);
}

TEST_P(test, flushBlock) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    runFlushGroupTest(1, 64, 1, false);
}

TEST_P(test, flushGrid) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    int cooperative = 0;
    cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, 0);
    if (cooperative == 0) {
        GTEST_SKIP() << "Cooperative launch is unavailable";
    }
    runFlushGroupTest(2, 64, 1, true);
}

TEST_P(test, flushStress) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    // Heavy traffic: many blocks, each flushing its own channel while the others still post.
    runFlushGroupTest(16, 128, 4, false);
}

TEST_P(test, flushBuffers) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    constexpr unsigned buffers = 4;
    constexpr size_t bytes = 1024;
    std::vector<memBuffer> src_mbs;
    std::vector<memBuffer> dst_mbs;
    for (unsigned i = 0; i < buffers; ++i) {
        // A different pattern in each buffer, so a put to the wrong one is caught.
        const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value + i);
        src_mbs.emplace_back(memBuffer{bytes, pattern.data()});
        dst_mbs.emplace_back(memBuffer{bytes});
    }
    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    managedValue<unsigned> failures;
    managedValue<int> direct;
    flushBuffersKernel<<<1, 1>>>(src_mvh, dst_mvh, bytes, buffers, failures.get(), direct.get());
    ASSERT_TRUE(kernelDone());
    if (*direct.get() != 0) {
        GTEST_SKIP() << direct_put_message;
    }
    EXPECT_EQ(*failures.get(), 0u);
    for (unsigned i = 0; i < buffers; ++i) {
        waitForData(dst_mbs[i], src_mbs[i]);
        EXPECT_EQ(dst_mbs[i], src_mbs[i]) << "buffer " << i;
    }
}

TEST_P(test, flushChannel) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    constexpr size_t bytes = 4 * 1024;
    std::vector<memBuffer> src_mbs;
    std::vector<memBuffer> dst_mbs;
    for (unsigned i = 0; i < 2; ++i) {
        const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value + i);
        src_mbs.emplace_back(memBuffer{bytes, pattern.data()});
        dst_mbs.emplace_back(memBuffer{bytes});
    }
    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    managedValue<unsigned> failures;
    managedValue<int> direct;
    flushChannelKernel<<<1, 1>>>(src_mvh, dst_mvh, bytes, failures.get(), direct.get());
    ASSERT_TRUE(kernelDone());
    if (*direct.get() != 0) {
        GTEST_SKIP() << direct_put_message;
    }
    EXPECT_EQ(*failures.get(), 0u);
    waitForData(dst_mbs[0], src_mbs[0]);
    EXPECT_EQ(dst_mbs[0], src_mbs[0]);
    waitForData(dst_mbs[1], src_mbs[1]);
    EXPECT_EQ(dst_mbs[1], src_mbs[1]);
}

TEST_P(test, flushRounds) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    constexpr size_t chunk = 256;
    constexpr unsigned count = 16;
    constexpr size_t bytes = count * chunk;
    constexpr unsigned rounds = 4;
    std::vector<memBuffer> src_mbs;
    src_mbs.emplace_back(memBuffer{bytes});
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(memBuffer{bytes});
    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    for (unsigned round = 0; round < rounds; ++round) {
        // New data over the old, in the same destination: a flush that returned early would leave
        // the previous round's data there.
        const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value + round);
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void *>(src_mbs[0].ptr()),
                             pattern.data(),
                             bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        managedValue<unsigned> failures;
        managedValue<int> direct;
        flushPostKernel<<<1, 1>>>(
            src_mvh, dst_mvh, chunk, count, 2, 0, failures.get(), direct.get());
        ASSERT_TRUE(kernelDone());
        if (*direct.get() != 0) {
            GTEST_SKIP() << direct_put_message;
        }
        EXPECT_EQ(*failures.get(), 0u) << "round " << round;
        waitForData(dst_mbs[0], src_mbs[0]);
        EXPECT_EQ(dst_mbs[0], src_mbs[0]) << "round " << round;
    }
}

// The results of flushFailedKernel.
struct failedResults {
    int v[5];
};

TEST_P(test, flushFailedPut) {
    if (!isProxy()) {
        GTEST_SKIP() << proxy_only_message;
    }
    constexpr size_t bytes = 4 * 1024;
    constexpr unsigned good_channel = 0;
    // The failed put latches its channel, so it gets a channel of its own.
    constexpr unsigned bad_channel = 3;
    const std::vector<uint64_t> pattern(bytes / sizeof(test_value), test_value);
    std::vector<memBuffer> src_mbs;
    src_mbs.emplace_back(memBuffer{bytes, pattern.data()});
    std::vector<memBuffer> dst_mbs;
    dst_mbs.emplace_back(memBuffer{bytes});
    void *src_mvh = prepLocalMemView(src_mbs);
    void *dst_mvh = prepRemoteMemView(dst_mbs);

    managedValue<failedResults> results;
    managedValue<int> direct;
    flushFailedKernel<<<1, 1>>>(
        src_mvh, dst_mvh, bytes, good_channel, bad_channel, results.get()->v, direct.get());
    ASSERT_TRUE(kernelDone());
    if (*direct.get() != 0) {
        GTEST_SKIP() << direct_put_message;
    }
    const auto &r = results.get()->v;
    EXPECT_EQ(r[0], NIXL_SUCCESS) << "flush after a valid put";
    EXPECT_EQ(r[1], NIXL_ERR_INVALID_PARAM) << "the failed put";
    EXPECT_EQ(r[2], NIXL_ERR_INVALID_PARAM) << "flush after the failure";
    EXPECT_EQ(r[3], NIXL_ERR_INVALID_PARAM) << "flush after a later put on the failed channel";
    EXPECT_EQ(r[4], NIXL_SUCCESS) << "flush of the good channel";
    waitForData(dst_mbs[0], src_mbs[0]);
    EXPECT_EQ(dst_mbs[0], src_mbs[0]);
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
