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
#ifndef NIXL_SRC_CORE_NIXL_MONITOR_IMPL_H
#define NIXL_SRC_CORE_NIXL_MONITOR_IMPL_H

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <deque>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
#include <sys/eventfd.h>

#include "nixl_monitor.h"
#include "common/scoped_fd.h"

class nixlNotifReqH;

class nixlCompletionMonitor::impl final : public nixlXferCallback {
public:
    explicit impl(const nixlAgent &agent)
        : agent_(agent),
          fd_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
        if (!fd_.valid()) {
            throw std::runtime_error("Failed to create monitor eventfd");
        }
    }

    ~impl() override;

    [[nodiscard]] static impl *
    get(nixlCompletionMonitor *monitor) noexcept {
        return monitor ? monitor->impl_.get() : nullptr;
    }

    [[nodiscard]] const nixlAgent &
    agent() const noexcept {
        return agent_;
    }

    [[nodiscard]] int
    fd() const noexcept {
        return fd_.get();
    }

    [[nodiscard]] size_t
    size() const noexcept {
        return handles_.size() + notifs_.size();
    }

    [[nodiscard]] bool
    contains(const nixlXferReqH *req) const noexcept {
        return std::ranges::find(handles_, req) != handles_.end();
    }

    using Deadline = std::chrono::steady_clock::time_point;

    [[nodiscard]] static Deadline
    makeDeadline(std::chrono::milliseconds timeout);

    [[nodiscard]] nixl_status_t
    waitUntil(std::vector<nixlXferCompletion> &completions, Deadline deadline, bool any);

    void
    attach(nixlXferReqH *req) {
        handles_.push_back(req);
    }

    void
    detach(nixlXferReqH *req) {
        std::erase(handles_, req);
    }

    void
    attach(std::shared_ptr<nixlNotifReqH> notif) {
        notifs_.push_back(std::move(notif));
    }

    void
    detach(const nixlNotifReqH *notif) {
        std::erase_if(notifs_, [notif](const auto &attached) { return attached.get() == notif; });
    }

    void
    completed(const nixlXferCompletion &) override {
        signal();
    }

private:
    void
    signal() const;

    const nixlAgent &agent_;
    const nixl::scopedFd fd_;
    std::vector<nixlXferReqH *> handles_;
    // Kept in the order of their sends, which is the order the waits return them in
    std::deque<std::shared_ptr<nixlNotifReqH>> notifs_;
};

#endif // NIXL_SRC_CORE_NIXL_MONITOR_IMPL_H
