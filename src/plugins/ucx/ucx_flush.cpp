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
            if (state_.compare_exchange_weak(
                    current, state_t::DETACHED, std::memory_order_acq_rel)) {
                const std::lock_guard posting(posting_);
                return false;
            }
            break;
        case state_t::RETRYING:
            if (state_.compare_exchange_weak(
                    current, state_t::ABANDONED, std::memory_order_acq_rel)) {
                pool_->defer();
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
    state_.store(state_t::RETRYING, std::memory_order_release);
    pool_->defer();
}

void
nixlUcxFlush::complete(ucs_status_t status) noexcept {
    auto expected = state_t::IN_FLIGHT;
    if (!state_.compare_exchange_strong(expected, state_t::COMPLETING, std::memory_order_acq_rel)) {
        state_.store(state_t::IDLE, std::memory_order_relaxed);
        pool_->release(this);
        return;
    }
    if (status == UCS_ERR_NO_MEMORY) {
        expected = state_t::COMPLETING;
        if (state_.compare_exchange_strong(
                expected, state_t::RETRYING, std::memory_order_acq_rel)) {
            pool_->defer();
        } else {
            state_.store(state_t::IDLE, std::memory_order_release);
        }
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
        if ((expected == state_t::ABANDONED) &&
            state_.compare_exchange_strong(expected, state_t::IDLE, std::memory_order_acq_rel)) {
            pool_->release(this);
        }
        return;
    }
    const ucs_status_ptr_t posted = ep_->flushNbx(callback, this, request());
    if (UCS_PTR_IS_PTR(posted)) {
        return;
    }
    const ucs_status_t status = UCS_PTR_STATUS(posted);
    if (status == UCS_ERR_NO_MEMORY) {
        expected = state_t::IN_FLIGHT;
        if (state_.compare_exchange_strong(
                expected, state_t::RETRYING, std::memory_order_acq_rel)) {
            pool_->defer();
            return;
        }
        state_.store(state_t::IDLE, std::memory_order_relaxed);
        pool_->release(this);
        return;
    }
    complete(status);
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
        flush.next_ = head_.load(std::memory_order_relaxed);
        head_.store(&flush, std::memory_order_release);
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
nixlUcxFlushPool::retryDeferred() noexcept {
    const std::unique_lock pass(retryMutex_, std::try_to_lock);
    if (!pass.owns_lock()) {
        return;
    }
    retryPending_.exchange(false, std::memory_order_acquire);
    for (nixlUcxFlush *flush = head_.load(std::memory_order_acquire); flush != nullptr;
         flush = flush->next_) {
        const nixlUcxFlush::state_t current = flush->state_.load(std::memory_order_acquire);
        if ((current == nixlUcxFlush::state_t::RETRYING) ||
            (current == nixlUcxFlush::state_t::ABANDONED)) {
            flush->retry();
        }
    }
}

std::size_t
nixlUcxFlushPool::available() const {
    const std::lock_guard lock(mutex_);
    return free_.size();
}
