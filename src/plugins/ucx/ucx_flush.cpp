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
#include "ucx_flush.h"

#include <algorithm>

#include "ucx_backend_req.h"
#include "ucx_utils.h"

void
nixlUcxFlush::callback(void *, ucs_status_t status, void *user_data) {
    static_cast<nixlUcxFlush *>(user_data)->complete(status);
}

bool
nixlUcxFlush::detach() noexcept {
    auto current = state_.load(std::memory_order_acquire);
    while (true) {
        switch (current) {
        case state_t::IN_FLIGHT:
        case state_t::RETRYING:
            if (state_.compare_exchange_weak(
                    current, state_t::DETACHED, std::memory_order_acq_rel)) {
                const std::lock_guard posting(posting_);
                return false;
            }
            break;
        case state_t::COMPLETING:
        case state_t::SIGNALING:
            if (state_.compare_exchange_weak(
                    current, state_t::DETACHED, std::memory_order_acq_rel)) {
                while (state_.load(std::memory_order_acquire) != state_t::IDLE) {
                    std::this_thread::yield();
                }
                return true;
            }
            break;
        default:
            return true;
        }
    }
}

void
nixlUcxFlush::release() noexcept {
    pool_->release(this);
}

void
nixlUcxFlush::defer() noexcept {
    state_.store(state_t::RETRYING, std::memory_order_relaxed);
    pool_->defer(this);
}

void
nixlUcxFlush::complete(ucs_status_t status) noexcept {
    const state_t next = (status == UCS_ERR_NO_MEMORY) ? state_t::RETRYING : state_t::COMPLETING;
    auto expected = state_t::IN_FLIGHT;
    if (!state_.compare_exchange_strong(expected, next, std::memory_order_acq_rel)) {
        state_.store(state_t::IDLE, std::memory_order_relaxed);
        pool_->release(this);
        return;
    }
    if (next == state_t::RETRYING) {
        pool_->defer(this);
        return;
    }
    owner_->flushCompleted(status);
    state_.store(state_t::IDLE, std::memory_order_release);
}

void
nixlUcxFlush::retry() noexcept {
    const std::lock_guard posting(posting_);
    auto expected = state_t::RETRYING;
    if (!state_.compare_exchange_strong(expected, state_t::IN_FLIGHT, std::memory_order_acq_rel)) {
        state_.store(state_t::IDLE, std::memory_order_relaxed);
        pool_->release(this);
        return;
    }
    const ucs_status_ptr_t posted = ep_->flushNbx(callback, this, request());
    if (!UCS_PTR_IS_PTR(posted)) {
        complete(UCS_PTR_STATUS(posted));
    }
}

void
nixlUcxFlushPool::grow() {
    const std::size_t count = std::max(size_, min_batch);
    const std::size_t stride =
        (requestSize_ + request_alignment - 1) / request_alignment * request_alignment;
    free_.reserve(size_ + count);
    if (batches_.size() == batches_.capacity()) {
        batches_.reserve(std::max<std::size_t>(2 * batches_.capacity(), 8));
    }
    batch added{std::make_unique<nixlUcxFlush[]>(count),
                std::make_unique<std::byte[]>(count * stride + request_alignment)};
    std::byte *memory = added.memory.get();
    memory += (request_alignment - reinterpret_cast<std::uintptr_t>(memory) % request_alignment) %
        request_alignment;
    for (std::size_t i = 0; i < count; ++i) {
        nixlUcxFlush &flush = added.flushes[i];
        flush.pool_ = this;
        flush.request_ = memory + i * stride + requestSize_;
        free_.push_back(&flush);
    }
    batches_.push_back(std::move(added));
    size_ += count;
}

nixlUcxFlush *
nixlUcxFlushPool::acquire(nixlUcxBackendReqH *owner) {
    const std::lock_guard lock(mutex_);
    if (free_.empty()) {
        grow();
    }
    nixlUcxFlush *const flush = free_.back();
    free_.pop_back();
    flush->owner_ = owner;
    return flush;
}

void
nixlUcxFlushPool::release(nixlUcxFlush *flush) noexcept {
    const std::lock_guard lock(mutex_);
    NIXL_ASSERT(std::ranges::find(free_, flush) == free_.end());
    flush->owner_ = nullptr;
    free_.push_back(flush);
}

void
nixlUcxFlushPool::defer(nixlUcxFlush *flush) noexcept {
    nixlUcxFlush *head = deferred_.load(std::memory_order_relaxed);
    do {
        flush->next_ = head;
    } while (!deferred_.compare_exchange_weak(
        head, flush, std::memory_order_release, std::memory_order_relaxed));
}

void
nixlUcxFlushPool::retryDeferred() noexcept {
    nixlUcxFlush *flush = deferred_.exchange(nullptr, std::memory_order_acquire);
    while (flush != nullptr) {
        nixlUcxFlush *const next = flush->next_;
        flush->retry();
        flush = next;
    }
}

std::size_t
nixlUcxFlushPool::available() const {
    const std::lock_guard lock(mutex_);
    return free_.size();
}
