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
#include "nixl_monitor_impl.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <memory>
#include <poll.h>
#include <sys/eventfd.h>

#include "nixl.h"
#include "monitored_request.h"
#include "transfer_request.h"
#include "common/nixl_log.h"

nixlCompletionMonitor::nixlCompletionMonitor(const nixlAgent &agent)
    : impl_(std::make_unique<impl>(agent)) {}

nixlCompletionMonitor::~nixlCompletionMonitor() = default;

int
nixlCompletionMonitor::fd() const noexcept {
    return impl_->fd();
}

size_t
nixlCompletionMonitor::size() const noexcept {
    return impl_->size();
}

nixl_status_t
nixlCompletionMonitor::waitAny(std::vector<nixlXferCompletion> &completions,
                               std::chrono::milliseconds timeout) {
    return impl_->wait(completions, timeout, true);
}

nixl_status_t
nixlCompletionMonitor::waitAll(std::vector<nixlXferCompletion> &completions,
                               std::chrono::milliseconds timeout) {
    return impl_->wait(completions, timeout, false);
}

nixlCompletionMonitor::impl::~impl() {
    for (nixlXferReqH *req : handles_) {
        req->setMonitor(nullptr);
    }
    for (const auto &notif : notifs_) {
        notif->setMonitor(nullptr);
    }
}

void
nixlMonitoredReqH::completed(nixl_status_t) {
    const std::lock_guard lock(mutex_);
    if (monitor_ != nullptr) {
        monitor_->signal();
    }
}

nixl_status_t
nixlCompletionMonitor::impl::wait(std::vector<nixlXferCompletion> &completions,
                                  std::chrono::milliseconds timeout,
                                  bool any) {
    constexpr std::chrono::milliseconds max_timeout(std::numeric_limits<int>::max());
    timeout = std::clamp(timeout, std::chrono::milliseconds::zero(), max_timeout);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::chrono::milliseconds remaining = std::chrono::milliseconds::zero();

    completions.clear();
    do {
        pollfd pfd = {fd(), POLLIN, 0};
        const int ret = poll(&pfd, 1, static_cast<int>(remaining.count()));
        if (ret < 0) {
            if (errno == EINTR) {
                return NIXL_IN_PROG;
            }
            NIXL_PERROR << "Failed to poll monitor eventfd";
            return NIXL_ERR_UNKNOWN;
        }

        if (ret > 0) {
            // Reset the eventfd before the scan: a completion signaled during the scan
            // keeps it readable, so the next poll returns at once
            eventfd_t value;
            (void)eventfd_read(fd(), &value);
        }

        std::erase_if(handles_, [&](nixlXferReqH *req) {
            const nixl_status_t status = agent_.getXferStatus(req);
            if (status == NIXL_IN_PROG) {
                return false;
            }
            req->setMonitor(nullptr);
            completions.push_back({req, status});
            return true;
        });

        // A notification still being sent holds back the ones sent after it
        while (!notifs_.empty()) {
            const nixl_status_t status = notifs_.front()->status();
            if (status == NIXL_IN_PROG) {
                break;
            }
            // Waits for a completion that is still signaling, so the monitor can go away next.
            notifs_.front()->setMonitor(nullptr);
            completions.push_back({nullptr, status});
            notifs_.pop_front();
        }

        if ((handles_.empty() && notifs_.empty()) || (any && !completions.empty())) {
            return NIXL_SUCCESS;
        }

        const auto now = std::chrono::steady_clock::now();
        remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - now);
    } while (remaining > std::chrono::milliseconds::zero());

    return NIXL_IN_PROG;
}
