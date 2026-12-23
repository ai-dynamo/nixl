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

#include <nixl.h>
#include <gpu/nixl_device.cuh>

#include <cuda/atomic>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace nixl::gpu {

// Flush against fake rings: the test plays the host proxy, so it needs no UCX or IB. This covers
// what the loopback tests cannot: several groups of rings, partial completion, a latched error and
// shutdown. All control words live in mapped host memory (unified addressing is assumed).
namespace {
    template<typename T>
    T *
    hostMapped(size_t count) {
        void *p = nullptr;
        if (cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocMapped) != cudaSuccess) {
            ADD_FAILURE() << "cudaHostAlloc failed";
            return nullptr;
        }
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

// `polls` counts the polls that found the flush still pending, so the host can tell that the
// kernel is running and has seen what the test did.
__global__ void
flushFakeKernel(void *view, int *result, uint32_t *polls) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> pending_polls(*polls);
    xferStatusH flush_status;
    nixl_status_t status = impl::proxy::flush<level_t::THREAD>(view, 0, &flush_status);
    while (status == NIXL_IN_PROG) {
        status = impl::proxy::getXferStatus<level_t::THREAD>(flush_status);
        if (status == NIXL_IN_PROG) {
            pending_polls.fetch_add(1, cuda::memory_order_release);
        }
    }
    *result = static_cast<int>(status);
}

class proxyFlushRings : public testing::Test {
protected:
    static constexpr uint32_t group = impl::proxy::detail::flush_group;
    static constexpr uint32_t peers = 2 * group + 1; // three groups: two full, then one ring

    void
    SetUp() override {
        int count = 0;
        if ((cudaGetDeviceCount(&count) != cudaSuccess) || (count < 1)) {
            GTEST_SKIP() << "No CUDA-capable GPU is available";
        }
        if (cudaSetDevice(0) != cudaSuccess) {
            FAIL() << "Failed to set CUDA device 0";
        }
        producer_ = mapped<uint64_t>(peers);
        consumer_ = mapped<uint64_t>(peers);
        shutdown_ = mapped<uint64_t>(1);
        slots_ = mapped<nixlProxyCompletionSlot>(peers);
        work_rings_ = mapped<nixlProxyWorkRing>(peers);
        rings_ = mapped<nixlProxyRingDesc>(peers);
        ctx_ = mapped<nixlProxyDeviceContextData>(1);
        result_ = mapped<int>(1);
        polls_ = mapped<uint32_t>(1);
        view_ = reinterpret_cast<nixlProxyDeviceMemView *>(
            mapped<char>(nixlProxyDeviceMemViewBytes(0, peers, peers)));
        // A failed allocation was reported by hostMapped(): stop before using a null pointer.
        ASSERT_TRUE(producer_ && consumer_ && shutdown_ && slots_ && work_rings_ && rings_ &&
                    ctx_ && result_ && polls_ && view_)
            << "cudaHostAlloc failed";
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

        view_->context = ctx_;
        view_->direct_ptr_count = 0;
        // By default every ring is one descriptor's peer, with no repeats.
        std::vector<uint32_t> all(peers);
        for (uint32_t i = 0; i < peers; ++i) {
            all[i] = i;
        }
        setPeers(all, all);
        ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
    }

    // Mapped host memory that TearDown() frees, whatever a test or SetUp() did before failing.
    template<typename T>
    T *
    mapped(size_t count) {
        T *p = hostMapped<T>(count);
        if (p != nullptr) {
            allocations_.push_back(p);
        }
        return p;
    }

    // What the host stores in a view: `entries` has one peer per descriptor (so it can repeat, and
    // a hole shows as peer 0), `distinct` is each usable descriptor's peer once.
    void
    setPeers(const std::vector<uint32_t> &entries, const std::vector<uint32_t> &distinct) {
        ASSERT_LE(entries.size(), peers);
        ASSERT_LE(distinct.size(), peers);
        view_->peer_count = entries.size();
        view_->unique_peer_count = distinct.size();
        auto *ids = reinterpret_cast<uint32_t *>(view_ + 1);
        std::copy(entries.begin(), entries.end(), ids);
        std::copy(distinct.begin(), distinct.end(), ids + entries.size());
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
        for (void *p : allocations_) {
            cudaFreeHost(p);
        }
        allocations_.clear();
    }

    void
    launch() {
        *result_ = -12345;
        *polls_ = 0;
        flushFakeKernel<<<1, 1, 0, stream_>>>(view_, result_, polls_);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    }

    [[nodiscard]] bool
    kernelRunning() const {
        return cudaStreamQuery(stream_) == cudaErrorNotReady;
    }

    // Wait until the kernel has polled the flush twice more and found it still pending: it has
    // started, and it has seen everything the test did before this call.
    void
    awaitPendingPolls() {
        auto polls = [this] { return __atomic_load_n(polls_, __ATOMIC_ACQUIRE); };
        const uint32_t target = polls() + 2;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (polls() < target && kernelRunning()) {
            if (std::chrono::steady_clock::now() > deadline) {
                ADD_FAILURE() << "the flush kernel did not poll within 10 seconds";
                return;
            }
            std::this_thread::yield();
        }
    }

    // The flush is posted, and it is still waiting.
    void
    expectPending() {
        awaitPendingPolls();
        EXPECT_TRUE(kernelRunning());
    }

    // Wait for the kernel, but not forever: a flush that waits on a ring the test never retires
    // would otherwise hang the whole run with no sign of which test it was.
    void
    finish() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (kernelRunning()) {
            if (std::chrono::steady_clock::now() > deadline) {
                // Release the kernel through the shutdown path, then fail this test.
                __atomic_store_n(shutdown_,
                                 static_cast<uint64_t>(nixl_proxy_control_state_t::SHUTDOWN),
                                 __ATOMIC_RELEASE);
                FAIL() << "flush did not complete within 10 seconds";
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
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
    uint32_t *polls_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::vector<void *> allocations_;
};

TEST_F(proxyFlushRings, nothingPostedReturnsAtOnce) {
    launch();
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, noPeersCompletesAtOnce) {
    setPeers({}, {});
    launch();
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, waitsForEveryGroup) {
    for (uint32_t i = 0; i < peers; ++i) {
        producer_[i] = 5;
    }
    launch();
    expectPending();
    // The first two groups complete, so the flush moves on to the third and still has to wait.
    for (uint32_t i = 0; i < peers - 1; ++i) {
        retire(slots_[i], consumer_[i], 5, NIXL_SUCCESS);
    }
    expectPending(); // the last ring is still pending
    retire(slots_[peers - 1], consumer_[peers - 1], 5, NIXL_SUCCESS);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, laterGroupWaitsEvenIfEarlierRingsAreIdle) {
    // Only the ring of the last group has work. The flush must still reach it, group by group.
    producer_[peers - 1] = 3;
    launch();
    expectPending();
    retire(slots_[peers - 1], consumer_[peers - 1], 3, NIXL_SUCCESS);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, reportsLatchedError) {
    for (uint32_t i = 0; i < peers; ++i) {
        producer_[i] = 5;
    }
    for (uint32_t i = 0; i < peers; ++i) {
        const bool fails = (i == group + 1); // a ring of the second group
        retire(slots_[i], consumer_[i], fails ? 2 : 5, fails ? NIXL_ERR_BACKEND : NIXL_SUCCESS);
        // The host advances consumer_idx past failed ops as well.
        __atomic_store_n(&consumer_[i], uint64_t{5}, __ATOMIC_RELEASE);
    }
    launch();
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_ERR_BACKEND));
}

TEST_F(proxyFlushRings, errorStillWaitsForLaterGroups) {
    for (uint32_t i = 0; i < peers; ++i) {
        producer_[i] = 5;
    }
    // Ring 0, in the first group, failed; every ring but the last, in the third group, is done.
    for (uint32_t i = 0; i < peers - 1; ++i) {
        const bool fails = (i == 0);
        retire(slots_[i], consumer_[i], fails ? 2 : 5, fails ? NIXL_ERR_BACKEND : NIXL_SUCCESS);
        __atomic_store_n(&consumer_[i], uint64_t{5}, __ATOMIC_RELEASE);
    }
    launch();
    // The error is known, but operations on the last ring were posted before the flush.
    expectPending();
    retire(slots_[peers - 1], consumer_[peers - 1], 5, NIXL_SUCCESS);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_ERR_BACKEND));
}

TEST_F(proxyFlushRings, repeatedPeersAreWaitedOnce) {
    // Six descriptors on two peers (A A A B B B): the flush covers exactly rings 0 and 1, and
    // ignores a ring the view does not use, even one with work that never retires.
    setPeers({0, 0, 0, 1, 1, 1}, {0, 1});
    producer_[0] = 4;
    producer_[1] = 7;
    producer_[2] = 9; // another view's peer: not part of this flush
    launch();
    expectPending();
    retire(slots_[0], consumer_[0], 4, NIXL_SUCCESS);
    expectPending(); // ring 1 is still pending
    retire(slots_[1], consumer_[1], 7, NIXL_SUCCESS);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, holeDoesNotWaitOnRingZero) {
    // A hole is stored as peer 0 but is not a distinct peer, so ring 0, which has work that never
    // retires, must not hold the flush back.
    setPeers({3, 3, 0}, {3});
    producer_[0] = 5;
    producer_[3] = 2;
    launch();
    expectPending();
    retire(slots_[3], consumer_[3], 2, NIXL_SUCCESS);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_SUCCESS));
}

TEST_F(proxyFlushRings, shutdownEndsTheWait) {
    producer_[0] = 5;
    launch();
    awaitPendingPolls();
    __atomic_store_n(
        shutdown_, static_cast<uint64_t>(nixl_proxy_control_state_t::SHUTDOWN), __ATOMIC_RELEASE);
    finish();
    EXPECT_EQ(*result_, static_cast<int>(NIXL_ERR_BACKEND));
}

} // namespace nixl::gpu
