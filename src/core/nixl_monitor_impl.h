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

#include <chrono>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/eventfd.h>

#include "nixl_monitor.h"
#include "backend/backend_aux.h"
#include "common/nixl_log.h"
#include "common/scoped_fd.h"

class nixlBackendEngine;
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

    nixl_status_t
    wait(std::vector<nixlXferCompletion> &completions, std::chrono::milliseconds timeout, bool any);

    void
    attach(nixlXferReqH *req) {
        handles_.push_back(req);
    }

    void
    detach(nixlXferReqH *req) {
        std::erase(handles_, req);
    }

    // Sends a notification with engine and attaches it, unless the send fails at once
    nixl_status_t
    genNotif(const nixlBackendEngine &engine,
             const std::string &remote_agent,
             const nixl_blob_t &msg);

    void
    completed(const nixlXferCompletion &) override {
        signal();
    }

    void
    signal() const {
        if (eventfd_write(fd(), 1) < 0) {
            NIXL_PERROR << "Failed to write to monitor eventfd";
        }
    }

private:
    const nixlAgent &agent_;
    const nixl::scopedFd fd_;
    std::vector<nixlXferReqH *> handles_;
    // Kept in the order of their sends, which is the order the waits return them in
    std::deque<std::shared_ptr<nixlNotifReqH>> notifs_;
};

// A notification sent by genNotif with a monitor.
// The monitor and the backend share it, so a send in progress can outlive the monitor.
class nixlNotifReqH final : public nixlBackendReqCallback {
public:
    explicit nixlNotifReqH(nixlCompletionMonitor::impl &monitor) : monitor_(&monitor) {}

    [[nodiscard]] nixl_status_t
    status() const {
        const std::lock_guard lock(mutex_);
        return status_;
    }

    // Keeps the handle alive for the backend until completed() reports the send
    void
    hold(std::shared_ptr<nixlNotifReqH> self) {
        const std::lock_guard lock(mutex_);
        self_ = std::move(self);
    }

    void
    completed(nixl_status_t status) override {
        // Released only after the lock, since it can be the last reference
        std::shared_ptr<nixlNotifReqH> self;
        const std::lock_guard lock(mutex_);
        self = std::move(self_);
        status_ = status;
        if (monitor_ != nullptr) {
            monitor_->signal();
        }
    }

    // Called by a monitor that goes away before the send completes
    void
    detach() {
        const std::lock_guard lock(mutex_);
        monitor_ = nullptr;
    }

private:
    mutable std::mutex mutex_;
    nixlCompletionMonitor::impl *monitor_;
    nixl_status_t status_ = NIXL_IN_PROG;
    std::shared_ptr<nixlNotifReqH> self_;
};

#endif // NIXL_SRC_CORE_NIXL_MONITOR_IMPL_H
