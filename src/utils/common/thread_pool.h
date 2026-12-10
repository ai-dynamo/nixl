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
#ifndef NIXL_SRC_UTILS_COMMON_THREAD_POOL_H
#define NIXL_SRC_UTILS_COMMON_THREAD_POOL_H

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "blocking_queue.h"
#include "nixl_log.h"

namespace nixl {

/**
 * @brief Threads that run queued tasks, started in the order they were queued
 *
 * Tasks must not throw. Tasks queued before destruction still run.
 */
class threadPool {
public:
    /**
     * @brief Largest pool per hardware thread
     */
    static constexpr size_t maxThreadsPerHwThread = 4;

    /**
     * @param name Pool name for the log, such as "libfabric post"
     * @param num_threads Number of threads, at least 1, capped at maxThreads()
     */
    threadPool(std::string_view name, size_t num_threads) {
        if (num_threads == 0) {
            throw std::invalid_argument(std::string(name) + " thread pool needs a thread");
        }
        if (num_threads > maxThreads()) {
            NIXL_WARN << "Capping " << name << " thread count from " << num_threads << " to "
                      << maxThreads();
            num_threads = maxThreads();
        }
        threads_.reserve(num_threads);
        try {
            for (size_t i = 0; i < num_threads; ++i) {
                threads_.emplace_back([this, token = stop_.get_token()] { worker(token); });
            }
        }
        catch (...) {
            // The destructor doesn't run; stop the threads that started so they join.
            stop_.request_stop();
            throw;
        }
    }

    threadPool(const threadPool &) = delete;
    threadPool &
    operator=(const threadPool &) = delete;

    ~threadPool() {
        stop_.request_stop();
        threads_.clear();
    }

    [[nodiscard]] static size_t
    maxThreads() {
        return static_cast<size_t>(std::max(1u, std::thread::hardware_concurrency())) *
            maxThreadsPerHwThread;
    }

    [[nodiscard]] size_t
    size() const noexcept {
        return threads_.size();
    }

    /**
     * @brief Queue a task
     * @return false if the pool is stopping, in which case the task never runs
     */
    [[nodiscard]] bool
    submit(std::function<void()> fn) {
        if (stop_.stop_requested()) {
            NIXL_WARN << "Ignoring a task submitted after the thread pool stopped";
            return false;
        }
        queue_.push(std::make_unique<task>(std::move(fn)).release());
        return true;
    }

private:
    struct task final : blockingQueue<task>::node {
        explicit task(std::function<void()> f) : fn(std::move(f)) {}

        std::function<void()> fn;
    };

    void
    worker(std::stop_token token) {
        // After a stop, pop() still returns the queued tasks, then nullptr.
        while (task *const queued = queue_.pop(token)) {
            const std::unique_ptr<task> owned(queued);
            owned->fn();
        }
    }

    std::stop_source stop_;
    blockingQueue<task> queue_;
    // Last, so that its threads join before the queue goes away.
    std::vector<std::jthread> threads_;
};

} // namespace nixl

#endif // NIXL_SRC_UTILS_COMMON_THREAD_POOL_H
