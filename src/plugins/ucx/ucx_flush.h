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
#ifndef NIXL_SRC_PLUGINS_UCX_UCX_FLUSH_H
#define NIXL_SRC_PLUGINS_UCX_UCX_FLUSH_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

extern "C" {
#include <ucp/api/ucp.h>
}

#include "common/nixl_log.h"
#include "ucx_enums.h"

class nixlUcxBackendReqH;
class nixlUcxEp;
class nixlUcxFlushPool;

class alignas(64) nixlUcxFlush {
public:
    nixlUcxFlush() = default;

    nixlUcxFlush(const nixlUcxFlush &) = delete;
    nixlUcxFlush &
    operator=(const nixlUcxFlush &) = delete;

    void
    start() noexcept {
        unfinished_.store(submitting, std::memory_order_relaxed);
        state_.store(state_t::IN_FLIGHT, std::memory_order_release);
    }

    template<typename Post>
    [[nodiscard]] nixl_status_t
    post(const nixlUcxEp &ep, ucs_status_t *failure, Post &&post_flush) {
        ep_ = &ep;
        const ucs_status_ptr_t posted = post_flush(callback, this, request());
        if (UCS_PTR_IS_PTR(posted)) {
            NIXL_ASSERT(posted == request());
            return NIXL_IN_PROG;
        }
        const ucs_status_t status = UCS_PTR_STATUS(posted);
        if (status == UCS_ERR_NO_MEMORY) [[unlikely]] {
            defer();
            return NIXL_IN_PROG;
        }
        *failure = status;
        return nixl::ucx::ucsToNixlStatus(status);
    }

    void
    arm(std::size_t data, bool flush) noexcept;

    void
    abandon() noexcept {
        unfinished_.store(0, std::memory_order_relaxed);
        state_.store(state_t::IDLE, std::memory_order_release);
    }

    [[nodiscard]] bool
    inFlight() const noexcept {
        return state_.load(std::memory_order_acquire) != state_t::IDLE;
    }

    [[nodiscard]] std::size_t
    dataInFlight() const noexcept {
        return inFlight() ? (unfinished_.load(std::memory_order_relaxed) & (flushing - 1)) : 0;
    }

    void
    waitForSignal() const noexcept {
        while (state_.load(std::memory_order_acquire) == state_t::SIGNALING) {
            std::this_thread::yield();
        }
    }

    void
    markSignaling() noexcept {
        auto expected = state_t::COMPLETING;
        state_.compare_exchange_strong(expected, state_t::SIGNALING, std::memory_order_acq_rel);
    }

    [[nodiscard]] bool
    detach() noexcept;

    void
    release() noexcept;

    static void
    callback(void *, ucs_status_t status, void *user_data);

    static void
    dataCallback(void *request, ucs_status_t status, void *user_data);

private:
    friend class nixlUcxFlushPool;

    enum class state_t : std::uint8_t {
        IDLE,
        IN_FLIGHT,
        COMPLETING,
        SIGNALING,
        DETACHED,
        RETRYING,
    };

    static constexpr std::uint64_t flushing = std::uint64_t{1} << 32;
    static constexpr std::uint64_t submitting = std::uint64_t{1} << 62;

    [[nodiscard]] void *
    request() noexcept {
        return request_;
    }

    void
    defer() noexcept;

    void
    complete(ucs_status_t status) noexcept;

    void
    retry() noexcept;

    void
    noticeFailure(ucs_status_t status) noexcept;

    void
    finishOne(std::uint64_t share) noexcept;

    void
    finish() noexcept;

    nixlUcxFlushPool *pool_ = nullptr;
    std::byte *request_ = nullptr;
    nixlUcxFlush *next_ = nullptr;
    nixlUcxBackendReqH *owner_ = nullptr;
    const nixlUcxEp *ep_ = nullptr;
    std::mutex posting_;
    std::mutex noticing_;
    std::atomic<std::uint64_t> unfinished_ = 0;
    std::atomic<state_t> state_ = state_t::IDLE;
};

class nixlUcxFlushPool {
public:
    explicit nixlUcxFlushPool(std::size_t request_size) noexcept : requestSize_(request_size) {}

    nixlUcxFlushPool(const nixlUcxFlushPool &) = delete;
    nixlUcxFlushPool &
    operator=(const nixlUcxFlushPool &) = delete;

    [[nodiscard]] nixlUcxFlush *
    acquire(nixlUcxBackendReqH *owner);

    [[nodiscard]] bool
    deferred() const noexcept {
        return deferred_.load(std::memory_order_acquire) != nullptr;
    }

    void
    retryDeferred() noexcept;

    [[nodiscard]] std::size_t
    available() const;

private:
    friend class nixlUcxFlush;

    struct batch {
        std::unique_ptr<nixlUcxFlush[]> flushes;
        std::unique_ptr<std::byte[]> memory;
    };

    static constexpr std::size_t min_batch = 4;
    static constexpr std::size_t request_alignment = 64;

    void
    grow();

    void
    release(nixlUcxFlush *flush) noexcept;

    void
    defer(nixlUcxFlush *flush) noexcept;

    mutable std::mutex mutex_;
    std::vector<batch> batches_;
    std::size_t size_ = 0;
    std::vector<nixlUcxFlush *> free_;
    std::atomic<nixlUcxFlush *> deferred_ = nullptr;
    const std::size_t requestSize_;
};

#endif // NIXL_SRC_PLUGINS_UCX_UCX_FLUSH_H
