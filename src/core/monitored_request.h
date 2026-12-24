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
#ifndef NIXL_SRC_CORE_MONITORED_REQUEST_H
#define NIXL_SRC_CORE_MONITORED_REQUEST_H

#include <atomic>
#include <memory>
#include <mutex>
#include <utility>

#include "nixl_monitor.h"
#include "backend/backend_aux.h"

// Base of the requests a completion monitor reports: transfers and notifications.
// The backend reports the completion to it, and it wakes the waits of its monitor.
class nixlMonitoredReqH : public nixlBackendReqCallback {
public:
    // Attaches the request to monitor, or detaches it with null, and returns the previous one.
    // The lock makes a monitor that detaches its requests safe to destroy afterwards,
    // also against a completion running on a backend thread.
    nixlCompletionMonitor::impl *
    setMonitor(nixlCompletionMonitor::impl *monitor) {
        const std::lock_guard lock(mutex_);
        return std::exchange(monitor_, monitor);
    }

    void
    completed(nixl_status_t status) override;

private:
    std::mutex mutex_;
    nixlCompletionMonitor::impl *monitor_ = nullptr;
};

// A notification sent by genNotif with a monitor.
class nixlNotifReqH final : public nixlMonitoredReqH {
public:
    [[nodiscard]] nixl_status_t
    status() const noexcept {
        return status_.load();
    }

    // The backend calls completed() through a plain reference, which can outlive the monitor.
    // So the handle owns itself from the start of the send until completed() runs.
    void
    keepUntilCompleted(std::shared_ptr<nixlNotifReqH> self) noexcept {
        self_ = std::move(self);
    }

    void
    completed(nixl_status_t status) override {
        // Released when this returns, since it can be the last reference.
        const std::shared_ptr<nixlNotifReqH> self = std::move(self_);
        status_.store(status);
        nixlMonitoredReqH::completed(status);
    }

private:
    std::atomic<nixl_status_t> status_ = NIXL_IN_PROG;
    std::shared_ptr<nixlNotifReqH> self_;
};

#endif // NIXL_SRC_CORE_MONITORED_REQUEST_H
