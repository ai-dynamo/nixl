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

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "device/device_ops.h"
#include "device/proxy/proxy_channel.h"
#include "device/proxy/proxy_config.h"
#include "device/proxy/proxy_control_buffer.h"
#include "device/proxy/proxy_host_view.h"
#include "device/proxy/proxy_memview_manager.h"
#include "device/proxy/proxy_protocol.h"
#include "device/proxy/proxy_ring.h"
#include "device/proxy/proxy_runtime.h"
#include "device/proxy/proxy_submission.h"
#include "device/proxy/proxy_transport.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        // Pure-CPU deviceOps using 64-byte-aligned heap memory so cache-line-aligned
        // proxy structs (nixlProxyCommand, nixlProxyCompletionSlot) satisfy alignment
        // requirements without CUDA. Thread-safe for proxyWorker threads.
        class fakeDeviceOps final : public nixl::deviceOps {
        public:
            std::atomic<int> activeDevice{0};
            std::atomic<int> deviceAllocFailsAt{0};
            std::atomic<int> mappedAllocFailsAt{0};
            std::atomic<int> copyFailsAt{0};
            std::atomic<int> memsetFailsAt{0};
            std::atomic<bool> failGetActiveDevice{false};
            std::atomic<bool> failSynchronize{false};

            std::atomic<int> liveDeviceAllocs{0};
            std::atomic<int> liveMappedAllocs{0};

            nixl_status_t
            copy(void *dst,
                 const void *src,
                 size_t size,
                 copyDirection direction) noexcept override {
                if (dst == nullptr || src == nullptr || size == 0 ||
                    (direction != copyDirection::HostToDevice &&
                     direction != copyDirection::DeviceToHost)) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                const int call = copyCalls_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (copyFailsAt.load(std::memory_order_relaxed) == call) {
                    return NIXL_ERR_BACKEND;
                }
                std::memcpy(dst, src, size);
                return NIXL_SUCCESS;
            }

            nixl_status_t
            memsetDeviceMem(void *ptr, int value, size_t size) noexcept override {
                if (ptr == nullptr || size == 0) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                const int call = memsetCalls_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (memsetFailsAt.load(std::memory_order_relaxed) == call) {
                    return NIXL_ERR_BACKEND;
                }
                std::memset(ptr, value, size);
                return NIXL_SUCCESS;
            }

            nixl_status_t
            synchronize() noexcept override {
                return failSynchronize.load(std::memory_order_relaxed) ? NIXL_ERR_BACKEND :
                                                                         NIXL_SUCCESS;
            }

            nixl_status_t
            getActiveDevice(int &device_id) noexcept override {
                if (failGetActiveDevice.load(std::memory_order_relaxed)) {
                    return NIXL_ERR_BACKEND;
                }
                device_id = activeDevice.load(std::memory_order_relaxed);
                return NIXL_SUCCESS;
            }

            nixl_status_t
            setActiveDevice(int device_id) noexcept override {
                activeDevice.store(device_id, std::memory_order_relaxed);
                return NIXL_SUCCESS;
            }

        protected:
            nixl_status_t
            doAllocDeviceMem(void *&ptr, size_t size) noexcept override {
                const int call = deviceAllocCalls_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (deviceAllocFailsAt.load(std::memory_order_relaxed) == call) {
                    return NIXL_ERR_BACKEND;
                }
                void *mem = allocAligned(size);
                if (mem == nullptr) {
                    return NIXL_ERR_BACKEND;
                }
                liveDeviceAllocs.fetch_add(1, std::memory_order_relaxed);
                ptr = mem;
                return NIXL_SUCCESS;
            }

            void
            doFreeDeviceMem(void *ptr) noexcept override {
                if (ptr != nullptr) {
                    std::free(ptr);
                    liveDeviceAllocs.fetch_sub(1, std::memory_order_relaxed);
                }
            }

            nixl_status_t
            doAllocMappedHostMem(void *&host_ptr, void *&dev_ptr, size_t size) noexcept override {
                const int call = mappedAllocCalls_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (mappedAllocFailsAt.load(std::memory_order_relaxed) == call) {
                    return NIXL_ERR_BACKEND;
                }
                void *mem = allocAligned(size);
                if (mem == nullptr) {
                    return NIXL_ERR_BACKEND;
                }
                liveMappedAllocs.fetch_add(1, std::memory_order_relaxed);
                host_ptr = mem;
                dev_ptr = mem;
                return NIXL_SUCCESS;
            }

            void
            doFreeMappedHostMem(void *host_ptr) noexcept override {
                if (host_ptr != nullptr) {
                    std::free(host_ptr);
                    liveMappedAllocs.fetch_sub(1, std::memory_order_relaxed);
                }
            }

        private:
            static void *
            allocAligned(size_t size) noexcept {
                void *mem = nullptr;
                const size_t alloc_size = std::max<size_t>(size, 64);
                if (::posix_memalign(&mem, 64, alloc_size) != 0) {
                    return nullptr;
                }
                return mem;
            }

            std::atomic<int> deviceAllocCalls_{0};
            std::atomic<int> mappedAllocCalls_{0};
            std::atomic<int> copyCalls_{0};
            std::atomic<int> memsetCalls_{0};
        };

        // Shared inspection state for fakeProxyTransport so tests can observe calls
        // even after proxyRuntime takes ownership of the transport.
        struct fakeTransportState {
            std::mutex mutex;
            std::vector<nixl::proxyBackendSubmission> submissions;
            std::unordered_map<uint64_t, nixl_status_t> submitStatusByOp;
            std::unordered_map<uint64_t, nixl_status_t> completionStatusByToken;
            std::vector<std::pair<uint32_t, uint32_t>> quiescedRings;
            nixl_status_t defaultSubmitStatus = NIXL_SUCCESS;
            nixl_status_t resolveStatus = NIXL_SUCCESS;
            std::vector<void *> directPtrsToReturn;
            uint64_t nextToken = 1;
            std::atomic<size_t> progressCalls{0};
            std::atomic<bool> destroyed{false};
        };

        class fakeProxyTransport final : public nixl::proxyTransport {
        public:
            explicit fakeProxyTransport(std::shared_ptr<fakeTransportState> state)
                : state_(std::move(state)) {}

            ~fakeProxyTransport() override {
                state_->destroyed.store(true, std::memory_order_release);
            }

            nixl_status_t
            submit(const nixl::proxyBackendSubmission &submission,
                   nixl::proxyBackendRequest &request) override {
                const std::lock_guard lock(state_->mutex);
                state_->submissions.push_back(submission);

                nixl_status_t status = state_->defaultSubmitStatus;
                if (const auto it = state_->submitStatusByOp.find(submission.op_idx);
                    it != state_->submitStatusByOp.end()) {
                    status = it->second;
                }

                if (status == NIXL_IN_PROG) {
                    request.token = state_->nextToken++;
                    if (state_->completionStatusByToken.find(request.token) ==
                        state_->completionStatusByToken.end()) {
                        state_->completionStatusByToken[request.token] = NIXL_IN_PROG;
                    }
                } else {
                    request.token = 0;
                }
                return status;
            }

            nixl_status_t
            checkCompletion(uint32_t, uint32_t, const nixl::proxyBackendRequest &request) override {
                const std::lock_guard lock(state_->mutex);
                const auto it = state_->completionStatusByToken.find(request.token);
                if (it == state_->completionStatusByToken.end()) {
                    return NIXL_SUCCESS;
                }
                const nixl_status_t status = it->second;
                if (status != NIXL_IN_PROG) {
                    state_->completionStatusByToken.erase(it);
                }
                return status;
            }

            void
            progress(uint32_t, uint32_t) noexcept override {
                state_->progressCalls.fetch_add(1, std::memory_order_relaxed);
            }

            nixl_status_t
            quiesce(uint32_t channel, uint32_t peer) override {
                const std::lock_guard lock(state_->mutex);
                state_->quiescedRings.emplace_back(channel, peer);
                return NIXL_SUCCESS;
            }

            nixl_status_t
            resolveDirectPtrs(const nixl_remote_meta_dlist_t &,
                              std::vector<void *> &direct_ptrs) override {
                const std::lock_guard lock(state_->mutex);
                if (state_->resolveStatus != NIXL_SUCCESS) {
                    return state_->resolveStatus;
                }
                direct_ptrs = state_->directPtrsToReturn;
                return NIXL_SUCCESS;
            }

        private:
            std::shared_ptr<fakeTransportState> state_;
        };

        // Simulates a GPU producer publishing one command into a work ring.
        void
        publishCommand(nixlProxyWorkRing *work_ring, const nixlProxyCommand &cmd) {
            const uint64_t ticket =
                __atomic_fetch_add(work_ring->producer_idx, uint64_t{1}, __ATOMIC_ACQ_REL);
            const uint32_t slot = static_cast<uint32_t>(ticket % work_ring->depth);
            nixlProxyCommand copy = cmd;
            const uint64_t op_idx = copy.op_idx;
            copy.op_idx = 0;
            work_ring->commands[slot] = copy;
            __atomic_store_n(&work_ring->commands[slot].op_idx, op_idx, __ATOMIC_RELEASE);
        }

        // Waits deterministically without fixed sleeps for completed_idx to reach target.
        [[nodiscard]] bool
        waitForCompletedIdx(const nixlProxyCompletionSlot *slot, uint64_t target) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (__atomic_load_n(&slot->completed_idx, __ATOMIC_ACQUIRE) < target) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    return false;
                }
                std::this_thread::yield();
            }
            return true;
        }

        nixl::proxyHostView
        makeHostView(bool remote, std::vector<nixl::proxyHostView::storedDesc> descs) {
            nixl::proxyHostView view;
            view.remote = remote;
            view.descs = std::move(descs);
            return view;
        }

        uint64_t
        viewToken(const nixl::proxyHostView &view) noexcept {
            return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&view));
        }

    } // namespace

    // =========================================================================
    // 1. Protocol layout helpers & proxyControlBuffer
    // =========================================================================

    TEST(deviceProxyCpuTest, ProtocolHelpersComputeLayoutAndAccessors) {
        nixlProxyCommand put_cmd{};
        put_cmd.opcode = nixl_proxy_opcode_t::PUT;
        put_cmd.operand = 0x180;
        EXPECT_EQ(put_cmd.sourceOffset(), 0x180u);

        nixlProxyCommand add_cmd{};
        add_cmd.opcode = nixl_proxy_opcode_t::ATOMIC_ADD;
        add_cmd.operand = 42;
        EXPECT_EQ(add_cmd.atomicValue(), 42u);

        constexpr size_t ptr_count = 2;
        constexpr size_t peer_count = 3;
        const size_t total_bytes = nixlProxyDeviceMemViewBytes(ptr_count, peer_count);
        EXPECT_EQ(total_bytes,
                  sizeof(nixlProxyDeviceMemView) + ptr_count * sizeof(void *) +
                      peer_count * sizeof(uint32_t));

        std::vector<uint8_t> storage(total_bytes, 0);
        auto *view = reinterpret_cast<nixlProxyDeviceMemView *>(storage.data());
        view->direct_ptr_count = ptr_count;
        view->peer_count = peer_count;

        void *sentinel0 = reinterpret_cast<void *>(uintptr_t{0x1000});
        void *sentinel1 = reinterpret_cast<void *>(uintptr_t{0x2000});
        void **ptrs = nixlProxyDeviceMemViewDirectPtrs(view);
        ptrs[0] = sentinel0;
        ptrs[1] = sentinel1;

        auto *peers = reinterpret_cast<uint32_t *>(ptrs + ptr_count);
        peers[0] = 7;
        peers[1] = 2;
        peers[2] = 9;

        const nixlProxyDeviceMemView *cview = view;
        EXPECT_EQ(nixlProxyDeviceMemViewDirectPtrs(cview)[0], sentinel0);
        EXPECT_EQ(nixlProxyDeviceMemViewDirectPtrs(cview)[1], sentinel1);
        EXPECT_EQ(nixlProxyDeviceMemViewPeer(cview, 0), 7u);
        EXPECT_EQ(nixlProxyDeviceMemViewPeer(cview, 1), 2u);
        EXPECT_EQ(nixlProxyDeviceMemViewPeer(cview, 2), 9u);
    }

    TEST(deviceProxyCpuTest, ControlBufferCreatePublishBoundsAndErrorHandling) {
        fakeDeviceOps ops;

        // Overflow ring_count fails with NIXL_ERR_INVALID_PARAM without modifying out.
        std::unique_ptr<nixl::proxyControlBuffer> ctrl;
        EXPECT_EQ(nixl::proxyControlBuffer::create(
                      ops, std::numeric_limits<size_t>::max() / sizeof(uint64_t), ctrl),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(ctrl, nullptr);

        // Allocator failure leaves out untouched.
        ops.mappedAllocFailsAt.store(1);
        EXPECT_EQ(nixl::proxyControlBuffer::create(ops, 4, ctrl), NIXL_ERR_BACKEND);
        EXPECT_EQ(ctrl, nullptr);
        ops.mappedAllocFailsAt.store(0);

        // Valid creation zeroes all slots and publishes shutdown + per-ring consumer indices.
        ASSERT_EQ(nixl::proxyControlBuffer::create(ops, 3, ctrl), NIXL_SUCCESS);
        ASSERT_NE(ctrl, nullptr);

        for (size_t slot = 0; slot <= 3; ++slot) {
            ASSERT_NE(ctrl->devicePointer(slot), nullptr);
            EXPECT_EQ(*ctrl->devicePointer(slot), 0u);
        }
        EXPECT_EQ(ctrl->devicePointer(4), nullptr);

        ASSERT_EQ(ctrl->publishShutdown(nixl_proxy_control_state_t::SHUTDOWN), NIXL_SUCCESS);
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::shutdownSlot()),
                  static_cast<uint64_t>(nixl_proxy_control_state_t::SHUTDOWN));

        ASSERT_EQ(ctrl->publishShutdown(nixl_proxy_control_state_t::RUNNING), NIXL_SUCCESS);
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::shutdownSlot()),
                  static_cast<uint64_t>(nixl_proxy_control_state_t::RUNNING));

        ASSERT_EQ(ctrl->publishConsumerIdx(0, 11), NIXL_SUCCESS);
        ASSERT_EQ(ctrl->publishConsumerIdx(2, 99), NIXL_SUCCESS);
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(0)), 11u);
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(1)), 0u);
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(2)), 99u);

        // Out-of-range ring_index returns NIXL_ERR_INVALID_PARAM.
        EXPECT_EQ(ctrl->publishConsumerIdx(3, 5), NIXL_ERR_INVALID_PARAM);

        ctrl.reset();
        EXPECT_EQ(ops.liveMappedAllocs.load(), 0);
    }

    // =========================================================================
    // 2. proxyRing: enqueue/dequeue, full/empty, wraparound, errors, rearm, abandoned tickets
    // =========================================================================

    TEST(deviceProxyCpuTest, ProxyRingAllocationValidationAndCleanupOnFailure) {
        fakeDeviceOps ops;
        std::unique_ptr<nixl::proxyControlBuffer> ctrl;
        ASSERT_EQ(nixl::proxyControlBuffer::create(ops, 2, ctrl), NIXL_SUCCESS);

        // Unallocated ring defaults.
        nixl::proxyRing ring;
        EXPECT_FALSE(ring.allocated());
        EXPECT_TRUE(ring.drained());
        EXPECT_TRUE(ring.assertDrained());
        EXPECT_FALSE(ring.skipAbandonedTickets());
        EXPECT_EQ(ring.rearm(), NIXL_ERR_NOT_SUPPORTED);

        // Invalid parameters: zero depth or out-of-range ring index.
        EXPECT_EQ(ring.allocate(ops, 0, *ctrl, 0), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(ring.allocate(ops, 4, *ctrl, 2), NIXL_ERR_INVALID_PARAM);
        EXPECT_FALSE(ring.allocated());

        // Allocator failure during getActiveDevice, allocDeviceMem, synchronize, or copy
        // deallocates cleanly with zero leaked allocations.
        ops.failGetActiveDevice.store(true);
        EXPECT_EQ(ring.allocate(ops, 4, *ctrl, 0), NIXL_ERR_BACKEND);
        EXPECT_FALSE(ring.allocated());
        ops.failGetActiveDevice.store(false);

        fakeDeviceOps fail_ops;
        std::unique_ptr<nixl::proxyControlBuffer> ctrl2;
        ASSERT_EQ(nixl::proxyControlBuffer::create(fail_ops, 1, ctrl2), NIXL_SUCCESS);
        fail_ops.deviceAllocFailsAt.store(2);
        EXPECT_EQ(ring.allocate(fail_ops, 4, *ctrl2, 0), NIXL_ERR_BACKEND);
        EXPECT_FALSE(ring.allocated());
        EXPECT_EQ(fail_ops.liveDeviceAllocs.load(), 0);
        // Only ctrl2's single mapped allocation remains live.
        EXPECT_EQ(fail_ops.liveMappedAllocs.load(), 1);
    }

    TEST(deviceProxyCpuTest, ProxyRingEnqueueDequeueFullEmptyAndWraparound) {
        constexpr uint32_t depth = 4;
        fakeDeviceOps ops;
        std::unique_ptr<nixl::proxyControlBuffer> ctrl;
        ASSERT_EQ(nixl::proxyControlBuffer::create(ops, 1, ctrl), NIXL_SUCCESS);

        nixl::proxyRing ring;
        ASSERT_EQ(ring.allocate(ops, depth, *ctrl, 0), NIXL_SUCCESS);
        ASSERT_TRUE(ring.allocated());
        EXPECT_TRUE(ring.drained());
        EXPECT_TRUE(ring.assertDrained());
        EXPECT_EQ(ring.oldestInflight(), nullptr);

        uint32_t slot = 99;
        EXPECT_FALSE(ring.tryDequeue(slot).has_value());

        nixlProxyWorkRing *work_ring = ring.deviceView().work_ring;
        nixlProxyCompletionSlot *comp = ring.deviceView().completion_slot;
        ASSERT_NE(work_ring, nullptr);
        ASSERT_NE(comp, nullptr);
        EXPECT_EQ(work_ring->depth, depth);

        // Fill ring completely to depth without retiring; verify full boundary blocks dequeue.
        for (uint32_t i = 0; i < depth; ++i) {
            nixlProxyCommand cmd{};
            cmd.op_idx = i + 1;
            cmd.size = 64 * (i + 1);
            publishCommand(work_ring, cmd);
        }
        EXPECT_FALSE(ring.drained());

        for (uint32_t i = 0; i < depth; ++i) {
            const auto cmd = ring.tryDequeue(slot);
            ASSERT_TRUE(cmd.has_value());
            EXPECT_EQ(slot, i);
            EXPECT_EQ(cmd->op_idx, uint64_t{i + 1});
            EXPECT_EQ(cmd->size, uint64_t{64 * (i + 1)});
            // tryDequeue must clear op_idx in the slot so it is not re-read.
            EXPECT_EQ(work_ring->commands[slot].op_idx, 0u);

            nixl::proxyRequestState state{};
            state.op_idx = cmd->op_idx;
            state.backend_request.token = 100 + i;
            state.status = NIXL_IN_PROG;
            ring.recordInflight(slot, state);
        }

        // Ring is now full (submit_idx - consumer_idx == depth): tryDequeue must return nullopt.
        EXPECT_FALSE(ring.tryDequeue(slot).has_value());
        ASSERT_NE(ring.oldestInflight(), nullptr);
        EXPECT_EQ(ring.oldestInflight()->op_idx, 1u);

        // Retire all 4 in order and verify consumer index & completion slot updates.
        for (uint32_t i = 0; i < depth; ++i) {
            ASSERT_NE(ring.oldestInflight(), nullptr);
            EXPECT_EQ(ring.oldestInflight()->op_idx, uint64_t{i + 1});
            ring.retireOldest(NIXL_SUCCESS);
            EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(0)), uint64_t{i + 1});
            EXPECT_EQ(comp->completed_idx, uint64_t{i + 1});
            EXPECT_EQ(comp->failed_idx, 0u);
            EXPECT_EQ(comp->completion_status, NIXL_SUCCESS);
        }
        EXPECT_EQ(ring.oldestInflight(), nullptr);
        EXPECT_TRUE(ring.drained());
        EXPECT_TRUE(ring.assertDrained());

        // Exercise wraparound across 3 full ring cycles with interleaved enqueue/retire.
        constexpr uint64_t total_wrap_ops = depth * 3 + 3;
        for (uint64_t k = 0; k < total_wrap_ops; ++k) {
            const uint64_t op_idx = depth + k + 1;
            nixlProxyCommand cmd{};
            cmd.op_idx = op_idx;
            cmd.opcode = (k % 2 == 0) ? nixl_proxy_opcode_t::PUT : nixl_proxy_opcode_t::ATOMIC_ADD;
            cmd.operand = op_idx * 10;
            publishCommand(work_ring, cmd);

            const auto dequeued = ring.tryDequeue(slot);
            ASSERT_TRUE(dequeued.has_value());
            EXPECT_EQ(slot, static_cast<uint32_t>((depth + k) % depth));
            EXPECT_EQ(dequeued->op_idx, op_idx);
            EXPECT_EQ(dequeued->operand, op_idx * 10);

            ring.recordInflight(slot, nixl::proxyRequestState{op_idx, {op_idx}, NIXL_SUCCESS});
            ring.retireOldest(NIXL_SUCCESS);
            EXPECT_EQ(comp->completed_idx, op_idx);
            EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(0)), op_idx);
        }

        EXPECT_TRUE(ring.drained());
        EXPECT_TRUE(ring.assertDrained());

        ring.deallocate();
        EXPECT_FALSE(ring.allocated());
        ctrl.reset();
        EXPECT_EQ(ops.liveDeviceAllocs.load(), 0);
        EXPECT_EQ(ops.liveMappedAllocs.load(), 0);
    }

    TEST(deviceProxyCpuTest, ProxyRingErrorLatchingRearmAndAbandonedTickets) {
        constexpr uint32_t depth = 4;
        fakeDeviceOps ops;
        std::unique_ptr<nixl::proxyControlBuffer> ctrl;
        ASSERT_EQ(nixl::proxyControlBuffer::create(ops, 1, ctrl), NIXL_SUCCESS);

        nixl::proxyRing ring;
        ASSERT_EQ(ring.allocate(ops, depth, *ctrl, 0), NIXL_SUCCESS);
        nixlProxyWorkRing *work_ring = ring.deviceView().work_ring;
        nixlProxyCompletionSlot *comp = ring.deviceView().completion_slot;

        // Publish 3 ops: op 1 succeeds, op 2 fails with NIXL_ERR_BACKEND, op 3 fails differently.
        for (uint64_t op_idx = 1; op_idx <= 3; ++op_idx) {
            nixlProxyCommand cmd{};
            cmd.op_idx = op_idx;
            publishCommand(work_ring, cmd);
            uint32_t slot = 0;
            ASSERT_TRUE(ring.tryDequeue(slot).has_value());
            ring.recordInflight(slot, nixl::proxyRequestState{op_idx, {}, NIXL_IN_PROG});
        }

        ring.retireOldest(NIXL_SUCCESS);
        EXPECT_EQ(comp->completed_idx, 1u);
        EXPECT_EQ(comp->failed_idx, 0u);
        EXPECT_EQ(comp->completion_status, NIXL_SUCCESS);

        ring.retireOldest(NIXL_ERR_BACKEND);
        EXPECT_EQ(comp->completed_idx, 2u);
        EXPECT_EQ(comp->failed_idx, 2u);
        EXPECT_EQ(comp->completion_status, NIXL_ERR_BACKEND);

        // Subsequent retirements advance consumer_idx but preserve the latched first failure.
        ring.retireOldest(NIXL_ERR_CANCELED);
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(0)), 3u);
        EXPECT_EQ(comp->completed_idx, 2u);
        EXPECT_EQ(comp->failed_idx, 2u);
        EXPECT_EQ(comp->completion_status, NIXL_ERR_BACKEND);

        // rearm() resets indices, clears latched failure, and makes ring reusable.
        ASSERT_EQ(ring.rearm(), NIXL_SUCCESS);
        EXPECT_EQ(*work_ring->producer_idx, 0u);
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(0)), 0u);
        EXPECT_EQ(comp->completed_idx, 0u);
        EXPECT_EQ(comp->failed_idx, 0u);
        EXPECT_EQ(comp->completion_status, NIXL_IN_PROG);
        EXPECT_TRUE(ring.assertDrained());

        // Simulate abandoned producer tickets: GPU reserved ticket 0 (unpublished) and ticket 1
        // (published), plus ticket 2 (unpublished).
        __atomic_store_n(work_ring->producer_idx, uint64_t{3}, __ATOMIC_RELEASE);
        nixlProxyCommand late_cmd{};
        late_cmd.op_idx = 77;
        work_ring->commands[1] = late_cmd;

        // Ticket 0 is unpublished -> drained() is true, assertDrained() is false.
        EXPECT_TRUE(ring.drained());
        EXPECT_FALSE(ring.assertDrained());

        // First skipAbandonedTickets skips ticket 0 and stops at published ticket 1.
        EXPECT_TRUE(ring.skipAbandonedTickets());
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(0)), 1u);
        EXPECT_FALSE(ring.drained());
        EXPECT_FALSE(ring.skipAbandonedTickets());

        // Dequeue and retire published ticket 1.
        uint32_t slot = 0;
        const auto dequeued = ring.tryDequeue(slot);
        ASSERT_TRUE(dequeued.has_value());
        EXPECT_EQ(slot, 1u);
        EXPECT_EQ(dequeued->op_idx, 77u);
        ring.recordInflight(slot, nixl::proxyRequestState{77, {}, NIXL_SUCCESS});
        ring.retireOldest(NIXL_SUCCESS);
        EXPECT_EQ(comp->completed_idx, 77u);

        // Second skipAbandonedTickets skips trailing unpublished ticket 2.
        EXPECT_TRUE(ring.drained());
        EXPECT_FALSE(ring.assertDrained());
        EXPECT_TRUE(ring.skipAbandonedTickets());
        EXPECT_EQ(*ctrl->devicePointer(nixl::proxyControlBuffer::ringSlot(0)), 3u);
        EXPECT_TRUE(ring.assertDrained());
        EXPECT_FALSE(ring.skipAbandonedTickets());

        // rearm() failure propagates NIXL_ERR_BACKEND when synchronize fails.
        ops.failSynchronize.store(true);
        EXPECT_EQ(ring.rearm(), NIXL_ERR_BACKEND);
        ops.failSynchronize.store(false);
    }

    // =========================================================================
    // 3. resolveSubmission & proxyMemViewManager
    // =========================================================================

    TEST(deviceProxyCpuTest, ResolveSubmissionPutAtomicAddAndErrorPreservation) {
        nixlBackendMD local_md(true);
        nixlBackendMD remote_md(false);

        const auto local_view = makeHostView(/*remote=*/false,
                                             {
                                                 {nixlMetaDesc(0x1000, 256, 0, &local_md), true},
                                                 {nixlMetaDesc(0x2000, 128, 0, &local_md), false},
                                             });
        const auto remote_view = makeHostView(/*remote=*/true,
                                              {
                                                  {nixlMetaDesc(0x5000, 512, 1, &remote_md), true},
                                                  {nixlMetaDesc(0x6000, 4, 1, &remote_md), true},
                                                  {nixlMetaDesc(0x7000, 64, 1, nullptr), false},
                                              });

        // Valid PUT with offsets.
        nixlProxyCommand put_cmd{};
        put_cmd.op_idx = 10;
        put_cmd.opcode = nixl_proxy_opcode_t::PUT;
        put_cmd.operand = 32;
        put_cmd.dst_offset = 64;
        put_cmd.size = 128;
        put_cmd.src_view = viewToken(local_view);
        put_cmd.src_index = 0;
        put_cmd.dst_view = viewToken(remote_view);
        put_cmd.dst_index = 0;

        nixl::proxyBackendSubmission out{};
        ASSERT_EQ(nixl::resolveSubmission(put_cmd, 2, 3, out), NIXL_SUCCESS);
        EXPECT_EQ(out.op_idx, 10u);
        EXPECT_EQ(out.opcode, nixl_proxy_opcode_t::PUT);
        EXPECT_EQ(out.channel_id, 2u);
        EXPECT_EQ(out.peer_index, 3u);
        EXPECT_EQ(out.size, 128u);
        EXPECT_EQ(out.value, 0u);
        EXPECT_EQ(out.local.addr, uintptr_t{0x1020});
        EXPECT_EQ(out.local.len, 128u);
        EXPECT_EQ(out.local.metadataP, &local_md);
        EXPECT_EQ(out.remote.addr, uintptr_t{0x5040});
        EXPECT_EQ(out.remote.len, 128u);
        EXPECT_EQ(out.remote.metadataP, &remote_md);

        // Zero-length PUT at exact end of descriptor is accepted.
        nixlProxyCommand zero_put = put_cmd;
        zero_put.operand = 256;
        zero_put.dst_offset = 512;
        zero_put.size = 0;
        ASSERT_EQ(nixl::resolveSubmission(zero_put, 0, 0, out), NIXL_SUCCESS);
        EXPECT_EQ(out.size, 0u);

        // Valid ATOMIC_ADD ignores src_view and resolves 8-byte remote counter.
        nixlProxyCommand add_cmd{};
        add_cmd.op_idx = 20;
        add_cmd.opcode = nixl_proxy_opcode_t::ATOMIC_ADD;
        add_cmd.operand = 7;
        add_cmd.dst_offset = 16;
        add_cmd.size = 999; // Unused by ATOMIC_ADD.
        add_cmd.src_view = 0;
        add_cmd.dst_view = viewToken(remote_view);
        add_cmd.dst_index = 0;

        ASSERT_EQ(nixl::resolveSubmission(add_cmd, 1, 0, out), NIXL_SUCCESS);
        EXPECT_EQ(out.op_idx, 20u);
        EXPECT_EQ(out.opcode, nixl_proxy_opcode_t::ATOMIC_ADD);
        EXPECT_EQ(out.size, sizeof(uint64_t));
        EXPECT_EQ(out.value, 7u);
        EXPECT_EQ(out.remote.addr, uintptr_t{0x5010});
        EXPECT_EQ(out.remote.len, sizeof(uint64_t));

        // Error cases leave `out` unchanged.
        const nixl::proxyBackendSubmission sentinel = out;
        auto expectFail = [&](const nixlProxyCommand &bad_cmd, nixl_status_t expected) {
            nixl::proxyBackendSubmission target = sentinel;
            EXPECT_EQ(nixl::resolveSubmission(bad_cmd, 0, 0, target), expected);
            EXPECT_EQ(target.op_idx, sentinel.op_idx);
            EXPECT_EQ(target.remote.addr, sentinel.remote.addr);
        };

        // Unknown opcode.
        nixlProxyCommand bad_op = put_cmd;
        bad_op.opcode = static_cast<nixl_proxy_opcode_t>(99);
        expectFail(bad_op, NIXL_ERR_NOT_SUPPORTED);

        // Missing dst or src view token.
        nixlProxyCommand null_dst = put_cmd;
        null_dst.dst_view = 0;
        expectFail(null_dst, NIXL_ERR_NOT_FOUND);

        nixlProxyCommand null_src = put_cmd;
        null_src.src_view = 0;
        expectFail(null_src, NIXL_ERR_NOT_FOUND);

        // Swapped roles (local as dst, remote as src).
        nixlProxyCommand wrong_dst_role = put_cmd;
        wrong_dst_role.dst_view = viewToken(local_view);
        expectFail(wrong_dst_role, NIXL_ERR_INVALID_PARAM);

        nixlProxyCommand wrong_src_role = put_cmd;
        wrong_src_role.src_view = viewToken(remote_view);
        expectFail(wrong_src_role, NIXL_ERR_INVALID_PARAM);

        // Out-of-bounds indices.
        nixlProxyCommand bad_dst_idx = put_cmd;
        bad_dst_idx.dst_index = 3;
        expectFail(bad_dst_idx, NIXL_ERR_INVALID_PARAM);

        nixlProxyCommand bad_src_idx = put_cmd;
        bad_src_idx.src_index = 2;
        expectFail(bad_src_idx, NIXL_ERR_INVALID_PARAM);

        // Unusable (hole) descriptors.
        nixlProxyCommand hole_dst = put_cmd;
        hole_dst.dst_index = 2;
        hole_dst.dst_offset = 0;
        hole_dst.size = 8;
        expectFail(hole_dst, NIXL_ERR_INVALID_PARAM);

        nixlProxyCommand hole_src = put_cmd;
        hole_src.src_index = 1;
        hole_src.operand = 0;
        hole_src.size = 8;
        expectFail(hole_src, NIXL_ERR_INVALID_PARAM);

        // Range out of bounds & overflow.
        nixlProxyCommand oob_dst = put_cmd;
        oob_dst.dst_offset = 500;
        oob_dst.size = 32;
        expectFail(oob_dst, NIXL_ERR_INVALID_PARAM);

        nixlProxyCommand overflow_src = put_cmd;
        overflow_src.operand = std::numeric_limits<uint64_t>::max();
        overflow_src.size = 1;
        expectFail(overflow_src, NIXL_ERR_INVALID_PARAM);

        // ATOMIC_ADD requires 8 bytes; 4-byte descriptor must be rejected.
        nixlProxyCommand tiny_atomic = add_cmd;
        tiny_atomic.dst_index = 1;
        tiny_atomic.dst_offset = 0;
        expectFail(tiny_atomic, NIXL_ERR_INVALID_PARAM);
    }

    TEST(deviceProxyCpuTest, MemViewManagerPrepReleaseAndErrorPaths) {
        fakeDeviceOps ops;
        nixlProxyDeviceContextData dummy_ctx{};
        nixl::proxyMemViewManager mgr(ops, &dummy_ctx);

        nixlBackendMD md_local(true);
        nixlBackendMD md_remote(false);

        // Local VRAM view carries direct pointers for each descriptor.
        nixl_meta_dlist_t local_vram(VRAM_SEG);
        local_vram.addDesc(nixlMetaDesc(0x1000, 64, 0, &md_local));
        local_vram.addDesc(nixlMetaDesc(0x2000, 128, 0, &md_local));

        nixl::proxy_view_handle_t vram_handle = nullptr;
        ASSERT_EQ(mgr.prepLocal(local_vram, vram_handle), NIXL_SUCCESS);
        ASSERT_NE(vram_handle, nullptr);
        const auto *vram_dev = static_cast<const nixlProxyDeviceMemView *>(vram_handle);
        EXPECT_EQ(vram_dev->context, &dummy_ctx);
        EXPECT_EQ(vram_dev->direct_ptr_count, 2u);
        EXPECT_EQ(vram_dev->peer_count, 0u);
        EXPECT_EQ(nixlProxyDeviceMemViewDirectPtrs(vram_dev)[0],
                  reinterpret_cast<void *>(uintptr_t{0x1000}));
        EXPECT_EQ(nixlProxyDeviceMemViewDirectPtrs(vram_dev)[1],
                  reinterpret_cast<void *>(uintptr_t{0x2000}));

        // Local DRAM view has zero direct pointers.
        nixl_meta_dlist_t local_dram(DRAM_SEG);
        local_dram.addDesc(nixlMetaDesc(0x3000, 64, 0, &md_local));
        nixl::proxy_view_handle_t dram_handle = nullptr;
        ASSERT_EQ(mgr.prepLocal(local_dram, dram_handle), NIXL_SUCCESS);
        const auto *dram_dev = static_cast<const nixlProxyDeviceMemView *>(dram_handle);
        EXPECT_EQ(dram_dev->direct_ptr_count, 0u);
        EXPECT_EQ(dram_dev->peer_count, 0u);

        // Remote non-VRAM list is rejected.
        nixl_remote_meta_dlist_t remote_dram(DRAM_SEG);
        remote_dram.addDesc(nixlRemoteMetaDesc(0x4000, 64, 0, &md_remote, "peer0"));
        nixl::proxy_view_handle_t bad_remote = nullptr;
        EXPECT_EQ(mgr.prepRemote(remote_dram, {}, {0}, bad_remote), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(bad_remote, nullptr);

        // Remote VRAM list with one valid descriptor and one hole (metadataP == nullptr).
        nixl_remote_meta_dlist_t remote_vram(VRAM_SEG);
        remote_vram.addDesc(nixlRemoteMetaDesc(0x5000, 256, 0, &md_remote, "peer0"));
        remote_vram.addDesc(nixlRemoteMetaDesc(0x6000, 256, 0, nullptr, ""));
        nixl::proxy_view_handle_t remote_handle = nullptr;
        ASSERT_EQ(mgr.prepRemote(remote_vram,
                                 {reinterpret_cast<void *>(uintptr_t{0x9000}), nullptr},
                                 {1, 0},
                                 remote_handle),
                  NIXL_SUCCESS);
        const auto *rem_dev = static_cast<const nixlProxyDeviceMemView *>(remote_handle);
        EXPECT_EQ(rem_dev->direct_ptr_count, 2u);
        EXPECT_EQ(rem_dev->peer_count, 2u);
        EXPECT_EQ(nixlProxyDeviceMemViewPeer(rem_dev, 0), 1u);
        EXPECT_EQ(nixlProxyDeviceMemViewPeer(rem_dev, 1), 0u);

        // Verify token from device memview resolves valid desc and rejects hole desc.
        nixlProxyCommand cmd{};
        cmd.op_idx = 1;
        cmd.opcode = nixl_proxy_opcode_t::PUT;
        cmd.size = 32;
        cmd.src_view = vram_dev->host_view;
        cmd.src_index = 0;
        cmd.dst_view = rem_dev->host_view;
        cmd.dst_index = 0;
        nixl::proxyBackendSubmission resolved{};
        EXPECT_EQ(nixl::resolveSubmission(cmd, 0, 1, resolved), NIXL_SUCCESS);

        cmd.dst_index = 1; // Hole descriptor.
        EXPECT_EQ(nixl::resolveSubmission(cmd, 0, 1, resolved), NIXL_ERR_INVALID_PARAM);

        // Allocator failure returns NIXL_ERR_BACKEND.
        fakeDeviceOps fail_ops;
        fail_ops.deviceAllocFailsAt.store(1);
        nixl::proxyMemViewManager fail_mgr(fail_ops, &dummy_ctx);
        nixl::proxy_view_handle_t fail_handle = nullptr;
        EXPECT_EQ(fail_mgr.prepLocal(local_dram, fail_handle), NIXL_ERR_BACKEND);

        // Release valid handles; duplicate or unknown release returns NIXL_ERR_INVALID_PARAM.
        EXPECT_EQ(mgr.release(vram_handle), NIXL_SUCCESS);
        EXPECT_EQ(mgr.release(vram_handle), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(mgr.release(nullptr), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(mgr.release(dram_handle), NIXL_SUCCESS);
        EXPECT_EQ(mgr.release(remote_handle), NIXL_SUCCESS);
        EXPECT_EQ(ops.liveDeviceAllocs.load(), 0);
    }

    // =========================================================================
    // 4. proxyChannel: in-order completion, error/cancel states, peer slicing, quiesce
    // =========================================================================

    TEST(deviceProxyCpuTest, ProxyChannelRequestLifecycleInOrderCompletionAndErrorStates) {
        fakeDeviceOps ops;
        std::unique_ptr<nixl::proxyControlBuffer> ctrl;
        ASSERT_EQ(nixl::proxyControlBuffer::create(ops, 2, ctrl), NIXL_SUCCESS);

        nixl::proxyChannel channel(/*channel_id=*/0, /*max_peers=*/2);
        ASSERT_EQ(channel.allocate(ops, /*depth=*/4, *ctrl), NIXL_SUCCESS);

        auto state = std::make_shared<fakeTransportState>();
        state->defaultSubmitStatus = NIXL_IN_PROG;
        fakeProxyTransport transport(state);

        nixlBackendMD local_md(true);
        nixlBackendMD remote_md(false);
        const auto local_view =
            makeHostView(false, {{nixlMetaDesc(0x1000, 256, 0, &local_md), true}});
        const auto remote_view =
            makeHostView(true, {{nixlMetaDesc(0x5000, 256, 0, &remote_md), true}});

        auto makePut = [&](uint64_t op_idx, uint64_t size) {
            nixlProxyCommand cmd{};
            cmd.op_idx = op_idx;
            cmd.opcode = nixl_proxy_opcode_t::PUT;
            cmd.size = size;
            cmd.src_view = viewToken(local_view);
            cmd.dst_view = viewToken(remote_view);
            return cmd;
        };

        // Enqueue 3 ops on peer 0 and 1 op on peer 1.
        nixlProxyWorkRing *ring0 = channel.ring(0).deviceView().work_ring;
        nixlProxyCompletionSlot *comp0 = channel.ring(0).deviceView().completion_slot;
        nixlProxyWorkRing *ring1 = channel.ring(1).deviceView().work_ring;
        nixlProxyCompletionSlot *comp1 = channel.ring(1).deviceView().completion_slot;

        publishCommand(ring0, makePut(1, 32));
        publishCommand(ring0, makePut(2, 64));
        publishCommand(ring0, makePut(3, 16));
        publishCommand(ring1, makePut(10, 48));

        // Drive only peer 0 using peer slice {first=0, stride=2}: peer 1 must stay untouched.
        const nixl::proxyPeerSlice peer0_only{0, 2};
        const nixl::proxyPeerSlice peer1_only{1, 2};

        // Submit all 3 ops on peer 0 (one per submitReady call).
        for (int i = 0; i < 3; ++i) {
            channel.submitReady(transport, peer0_only);
        }
        channel.progress(transport, peer0_only);
        EXPECT_EQ(state->progressCalls.load(), 1u);
        {
            const std::lock_guard lock(state->mutex);
            ASSERT_EQ(state->submissions.size(), 3u);
            EXPECT_EQ(state->submissions[0].op_idx, 1u);
            EXPECT_EQ(state->submissions[1].op_idx, 2u);
            EXPECT_EQ(state->submissions[2].op_idx, 3u);
        }
        EXPECT_FALSE(channel.drained(peer0_only));
        EXPECT_FALSE(channel.drained(peer1_only));

        // Mark op 2 (token 2) complete BEFORE op 1 (token 1): neither may retire yet!
        {
            const std::lock_guard lock(state->mutex);
            state->completionStatusByToken[2] = NIXL_SUCCESS;
            state->completionStatusByToken[3] = NIXL_ERR_CANCELED;
        }
        channel.publishCompletions(transport, peer0_only);
        EXPECT_EQ(comp0->completed_idx, 0u);
        EXPECT_EQ(comp0->failed_idx, 0u);

        // Complete op 1 -> op 1 (SUCCESS), op 2 (SUCCESS), and op 3 (CANCELED) all retire in order!
        {
            const std::lock_guard lock(state->mutex);
            state->completionStatusByToken[1] = NIXL_SUCCESS;
        }
        channel.publishCompletions(transport, peer0_only);
        EXPECT_EQ(comp0->completed_idx, 3u);
        EXPECT_EQ(comp0->failed_idx, 3u);
        EXPECT_EQ(comp0->completion_status, NIXL_ERR_CANCELED);
        EXPECT_TRUE(channel.drained(peer0_only));

        // Peer 1 had an invalid command followed by valid command: resolveSubmission failure
        // skips transport.submit() and surfaces error on publishCompletions.
        nixlProxyCommand bad_cmd{};
        bad_cmd.op_idx = 11;
        bad_cmd.opcode = nixl_proxy_opcode_t::PUT;
        bad_cmd.size = 512; // Exceeds 256-byte view.
        bad_cmd.src_view = viewToken(local_view);
        bad_cmd.dst_view = viewToken(remote_view);
        publishCommand(ring1, bad_cmd);

        {
            const std::lock_guard lock(state->mutex);
            state->submitStatusByOp[10] = NIXL_ERR_BACKEND;
        }
        channel.submitReady(transport, peer1_only); // Op 10: transport submit error.
        channel.submitReady(transport, peer1_only); // Op 11: resolveSubmission error.
        {
            const std::lock_guard lock(state->mutex);
            // Op 11 must NOT have reached transport.submit().
            ASSERT_EQ(state->submissions.size(), 4u);
            EXPECT_EQ(state->submissions[3].op_idx, 10u);
        }
        channel.publishCompletions(transport, peer1_only);
        EXPECT_EQ(comp1->completed_idx, 10u);
        EXPECT_EQ(comp1->failed_idx, 10u);
        EXPECT_EQ(comp1->completion_status, NIXL_ERR_BACKEND);
        EXPECT_TRUE(channel.drained(peer1_only));

        // drainAndRearm quiesces each peer and resets completion slots.
        const nixl::proxyPeerSlice all_peers{0, 1};
        channel.drainAndRearm(transport, all_peers);
        EXPECT_EQ(comp0->completed_idx, 0u);
        EXPECT_EQ(comp0->failed_idx, 0u);
        EXPECT_EQ(comp1->completed_idx, 0u);
        EXPECT_EQ(comp1->failed_idx, 0u);
        {
            const std::lock_guard lock(state->mutex);
            EXPECT_EQ(state->quiescedRings,
                      (std::vector<std::pair<uint32_t, uint32_t>>{{0, 0}, {0, 1}}));
        }
    }

    // =========================================================================
    // 5. proxyRuntime: config validation, memviews, worker execution, shutdown
    // =========================================================================

    TEST(deviceProxyCpuTest, ProxyRuntimeCreateRejectsInvalidArguments) {
        fakeDeviceOps ops;

        nixl::proxyConfig valid_cfg{};
        valid_cfg.enabled = true;
        valid_cfg.channel_count = 1;
        valid_cfg.thread_count = 1;
        valid_cfg.max_peers = 2;
        valid_cfg.ring_depth = 4;

        // Null transport throws.
        EXPECT_THROW((void)nixl::proxyRuntime::create(nullptr, valid_cfg, ops), std::runtime_error);

        // Invalid config variants throw.
        auto expectConfigThrows = [&](nixl::proxyConfig cfg) {
            auto st = std::make_shared<fakeTransportState>();
            EXPECT_THROW((void)nixl::proxyRuntime::create(
                             std::make_unique<fakeProxyTransport>(st), cfg, ops),
                         std::runtime_error);
        };

        {
            auto cfg = valid_cfg;
            cfg.max_peers = 0;
            expectConfigThrows(cfg);
        }
        {
            auto cfg = valid_cfg;
            cfg.channel_count = 0;
            expectConfigThrows(cfg);
        }
        {
            auto cfg = valid_cfg;
            cfg.ring_depth = 0;
            expectConfigThrows(cfg);
        }
        {
            auto cfg = valid_cfg;
            cfg.ring_depth = 6; // Not a power of two.
            expectConfigThrows(cfg);
        }
        {
            auto cfg = valid_cfg;
            cfg.channel_count = 2;
            cfg.max_peers = 2;
            cfg.thread_count = 3; // Does not divide evenly.
            expectConfigThrows(cfg);
        }

        // Allocator failure during build() throws cleanly without leaking allocations.
        fakeDeviceOps fail_ops;
        fail_ops.mappedAllocFailsAt.store(1);
        auto st = std::make_shared<fakeTransportState>();
        EXPECT_THROW((void)nixl::proxyRuntime::create(
                         std::make_unique<fakeProxyTransport>(st), valid_cfg, fail_ops),
                     std::runtime_error);
        EXPECT_EQ(fail_ops.liveDeviceAllocs.load(), 0);
        EXPECT_EQ(fail_ops.liveMappedAllocs.load(), 0);
        EXPECT_TRUE(st->destroyed.load());
    }

    TEST(deviceProxyCpuTest, ProxyRuntimeEndToEndWorkerExecutionAndCleanShutdown) {
        fakeDeviceOps ops;
        auto state = std::make_shared<fakeTransportState>();
        state->defaultSubmitStatus = NIXL_SUCCESS;

        nixl::proxyConfig cfg{};
        cfg.enabled = true;
        cfg.channel_count = 2;
        cfg.thread_count = 2;
        cfg.max_peers = 2;
        cfg.ring_depth = 4;
        cfg.drain_timeout_ms = 500;

        {
            auto runtime =
                nixl::proxyRuntime::create(std::make_unique<fakeProxyTransport>(state), cfg, ops);
            ASSERT_NE(runtime, nullptr);

            const nixlProxyDeviceContextData *ctx = runtime->deviceContext();
            ASSERT_NE(ctx, nullptr);
            EXPECT_EQ(ctx->num_channels, 2u);
            EXPECT_EQ(ctx->max_peers, 2u);
            ASSERT_NE(ctx->shutdown_word, nullptr);
            EXPECT_EQ(__atomic_load_n(ctx->shutdown_word, __ATOMIC_ACQUIRE),
                      static_cast<uint64_t>(nixl_proxy_control_state_t::RUNNING));

            nixlBackendMD local_md(true);
            nixlBackendMD remote_md(false);

            // Null output handle rejected.
            nixl_meta_dlist_t local_dlist(VRAM_SEG);
            local_dlist.addDesc(nixlMetaDesc(0x1000, 256, 0, &local_md));
            EXPECT_EQ(runtime->prepMemView(local_dlist, nullptr), NIXL_ERR_INVALID_PARAM);

            nixl::proxy_view_handle_t local_handle = nullptr;
            ASSERT_EQ(runtime->prepMemView(local_dlist, &local_handle), NIXL_SUCCESS);
            ASSERT_NE(local_handle, nullptr);

            // Remote prepMemView: resolveDirectPtrs error and size mismatch are rejected.
            nixl_remote_meta_dlist_t remote_dlist(VRAM_SEG);
            remote_dlist.addDesc(nixlRemoteMetaDesc(0x5000, 256, 0, &remote_md, "peer_a"));
            remote_dlist.addDesc(nixlRemoteMetaDesc(0x6000, 256, 0, &remote_md, "peer_b"));
            remote_dlist.addDesc(nixlRemoteMetaDesc(0x7000, 256, 0, nullptr, ""));

            nixl::proxy_view_handle_t remote_handle = nullptr;
            EXPECT_EQ(runtime->prepMemView(remote_dlist, nullptr), NIXL_ERR_INVALID_PARAM);

            {
                const std::lock_guard lock(state->mutex);
                state->resolveStatus = NIXL_ERR_BACKEND;
            }
            EXPECT_EQ(runtime->prepMemView(remote_dlist, &remote_handle), NIXL_ERR_BACKEND);

            {
                const std::lock_guard lock(state->mutex);
                state->resolveStatus = NIXL_SUCCESS;
                state->directPtrsToReturn = {nullptr}; // Mismatched count (1 vs 3).
            }
            EXPECT_EQ(runtime->prepMemView(remote_dlist, &remote_handle), NIXL_ERR_INVALID_PARAM);

            {
                const std::lock_guard lock(state->mutex);
                state->directPtrsToReturn.clear(); // No direct access.
            }
            ASSERT_EQ(runtime->prepMemView(remote_dlist, &remote_handle), NIXL_SUCCESS);
            ASSERT_NE(remote_handle, nullptr);

            const auto *local_dev = static_cast<const nixlProxyDeviceMemView *>(local_handle);
            const auto *remote_dev = static_cast<const nixlProxyDeviceMemView *>(remote_handle);
            const uint32_t peer_a = nixlProxyDeviceMemViewPeer(remote_dev, 0);
            const uint32_t peer_b = nixlProxyDeviceMemViewPeer(remote_dev, 1);
            EXPECT_EQ(peer_a, 0u);
            EXPECT_EQ(peer_b, 1u);
            EXPECT_EQ(nixlProxyDeviceMemViewPeer(remote_dev, 2), 0u); // Hole gets peer 0.

            // Exceeding max_peers (2) with a 3rd remote agent returns NIXL_ERR_INVALID_PARAM.
            nixl_remote_meta_dlist_t overflow_peer(VRAM_SEG);
            overflow_peer.addDesc(nixlRemoteMetaDesc(0x8000, 64, 0, &remote_md, "peer_c"));
            nixl::proxy_view_handle_t overflow_handle = nullptr;
            EXPECT_EQ(runtime->prepMemView(overflow_peer, &overflow_handle),
                      NIXL_ERR_INVALID_PARAM);

            // Submit PUT on channel 0 / peer_a and ATOMIC_ADD on channel 1 / peer_b.
            const nixlProxyRingDesc &ring_ch0_pa = ctx->rings[0 * cfg.max_peers + peer_a];
            const nixlProxyRingDesc &ring_ch1_pb = ctx->rings[1 * cfg.max_peers + peer_b];

            nixlProxyCommand put_cmd{};
            put_cmd.op_idx = 1;
            put_cmd.opcode = nixl_proxy_opcode_t::PUT;
            put_cmd.operand = 16;
            put_cmd.dst_offset = 32;
            put_cmd.size = 64;
            put_cmd.src_view = local_dev->host_view;
            put_cmd.src_index = 0;
            put_cmd.dst_view = remote_dev->host_view;
            put_cmd.dst_index = 0;
            publishCommand(ring_ch0_pa.work_ring, put_cmd);

            nixlProxyCommand add_cmd{};
            add_cmd.op_idx = 2;
            add_cmd.opcode = nixl_proxy_opcode_t::ATOMIC_ADD;
            add_cmd.operand = 5;
            add_cmd.dst_offset = 8;
            add_cmd.dst_view = remote_dev->host_view;
            add_cmd.dst_index = 1;
            publishCommand(ring_ch1_pb.work_ring, add_cmd);

            ASSERT_TRUE(waitForCompletedIdx(ring_ch0_pa.completion_slot, 1));
            ASSERT_TRUE(waitForCompletedIdx(ring_ch1_pb.completion_slot, 2));
            EXPECT_EQ(ring_ch0_pa.completion_slot->completion_status, NIXL_SUCCESS);
            EXPECT_EQ(ring_ch1_pb.completion_slot->completion_status, NIXL_SUCCESS);

            // Release views (triggers drainChannels + rearm on all workers).
            runtime->releaseMemView(local_handle);
            runtime->releaseMemView(remote_handle);
            runtime->releaseMemView(nullptr); // Unknown handle logs warning safely.

            // Reserve one abandoned (unpublished) ticket before destructor to verify shutdown
            // skips abandoned tickets cleanly without hanging.
            __atomic_fetch_add(ring_ch0_pa.work_ring->producer_idx, uint64_t{1}, __ATOMIC_ACQ_REL);

            EXPECT_FALSE(state->destroyed.load(std::memory_order_acquire));
        }

        // After runtime destruction: transport destroyed, all rings quiesced, zero leaked memory.
        EXPECT_TRUE(state->destroyed.load(std::memory_order_acquire));
        EXPECT_EQ(ops.liveDeviceAllocs.load(), 0);
        EXPECT_EQ(ops.liveMappedAllocs.load(), 0);

        const std::lock_guard lock(state->mutex);
        ASSERT_EQ(state->submissions.size(), 2u);
        bool saw_put = false;
        bool saw_add = false;
        for (const auto &sub : state->submissions) {
            if (sub.opcode == nixl_proxy_opcode_t::PUT) {
                saw_put = true;
                EXPECT_EQ(sub.channel_id, 0u);
                EXPECT_EQ(sub.peer_index, 0u);
                EXPECT_EQ(sub.local.addr, uintptr_t{0x1010});
                EXPECT_EQ(sub.remote.addr, uintptr_t{0x5020});
                EXPECT_EQ(sub.size, 64u);
            } else if (sub.opcode == nixl_proxy_opcode_t::ATOMIC_ADD) {
                saw_add = true;
                EXPECT_EQ(sub.channel_id, 1u);
                EXPECT_EQ(sub.peer_index, 1u);
                EXPECT_EQ(sub.remote.addr, uintptr_t{0x6008});
                EXPECT_EQ(sub.size, sizeof(uint64_t));
                EXPECT_EQ(sub.value, 5u);
            }
        }
        EXPECT_TRUE(saw_put);
        EXPECT_TRUE(saw_add);
        // Each of the 4 rings (2 channels x 2 peers) was quiesced at least on shutdown.
        EXPECT_GE(state->quiescedRings.size(), 4u);
    }

} // namespace cpu_suite
} // namespace gtest
