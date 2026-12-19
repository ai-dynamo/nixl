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
/**
 * @file nixl_monitor.h
 * @brief Completion monitor for NIXL transfer requests
 */
#ifndef NIXL_SRC_API_CPP_NIXL_MONITOR_H
#define NIXL_SRC_API_CPP_NIXL_MONITOR_H

#include <chrono>
#include <cstddef>
#include <memory>
#include <vector>

#include "nixl_types.h"

class nixlAgent;

/**
 * @class nixlCompletionMonitor
 * @brief Waits for the completion of transfer requests without polling each of them.
 *        A request is attached to a monitor when it is posted with nixl_opt_args_t::monitor,
 *        and detached when a wait returns it, when it is posted again or when it is released.
 *        A monitor never releases a request.
 *
 *        A monitor must not be used concurrently: one thread posts, waits for and releases
 *        its requests. It must outlive the requests posted with it until they are released.
 *
 *        genNotif with nixl_opt_args_t::monitor attaches the notification it sends when it
 *        returns NIXL_SUCCESS, and a wait returns it as a completion whose req is null.
 *        Notifications are returned in the order genNotif sent them.
 *        NIXL_SUCCESS means the send completed locally, so the backend no longer holds the
 *        message and invalidateRemoteMD can no longer cancel it.
 *        It does not mean that the remote agent received the notification.
 *        An error means the send failed, for example NIXL_ERR_REMOTE_DISCONNECT when
 *        invalidateRemoteMD closed the connection first.
 *        A monitor may be destroyed while its notifications are still being sent.
 */
class nixlCompletionMonitor {
public:
    /**
     * @param  agent         Agent that posts the requests attached to this monitor
     */
    explicit nixlCompletionMonitor(const nixlAgent &agent);

    ~nixlCompletionMonitor();

    /**
     * @brief  Event file descriptor for poll, epoll or an event loop. It becomes readable
     *         when an attached request completes, and the waits reset it.
     */
    [[nodiscard]] int
    fd() const noexcept;

    /**
     * @brief  Number of attached requests and notifications, which no wait has returned yet
     */
    [[nodiscard]] size_t
    size() const noexcept;

    /**
     * @brief  Wait until at least one attached request completes, successfully or not
     *
     * @param  completions   [out] Cleared and then filled with the requests completed so far
     *                       and their final status. They are detached from the monitor
     * @param  timeout       Time limit: the default waits without a limit, and zero or less
     *                       returns what is available without blocking
     * @return nixl_status_t NIXL_SUCCESS if a request completed or no request is attached,
     *                       NIXL_IN_PROG if the time limit expired or a signal interrupted the
     *                       wait, or an error code
     */
    nixl_status_t
    waitAny(std::vector<nixlXferCompletion> &completions,
            std::chrono::milliseconds timeout = std::chrono::milliseconds::max());

    /**
     * @brief  Wait until all attached requests complete, successfully or not
     *
     * @param  completions   [out] Cleared and then filled with the completed requests and
     *                       their final status, also when NIXL_IN_PROG is returned. They are
     *                       detached from the monitor
     * @param  timeout       Time limit: the default waits without a limit, and zero or less
     *                       returns what is available without blocking
     * @return nixl_status_t NIXL_SUCCESS if no request remains attached, NIXL_IN_PROG if the
     *                       time limit expired or a signal interrupted the wait, or an error code
     */
    nixl_status_t
    waitAll(std::vector<nixlXferCompletion> &completions,
            std::chrono::milliseconds timeout = std::chrono::milliseconds::max());

private:
    friend class nixlAgent;
    friend class nixlXferReqH;
    friend class nixlMonitoredReqH;

    class impl;

    const std::unique_ptr<impl> impl_;
};

#endif // NIXL_SRC_API_CPP_NIXL_MONITOR_H
