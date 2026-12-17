/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXLBENCH_OPERATIONS_REQUEST_H
#define NIXLBENCH_OPERATIONS_REQUEST_H

#include "nixl_types.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace nixlbench {

[[noreturn]] inline void
abortOperationsCleanup(const char *reason) {
    std::cerr << "Cannot safely release operations request: " << reason << std::endl;
    std::_Exit(EXIT_FAILURE);
}

// Only terminal requests have a bounded release retry period.
inline constexpr auto operations_release_retry_period = std::chrono::seconds(1);

template<typename Agent, typename Request, typename Retry>
void
releaseTerminalOperationsRequest(Agent &agent, Request *&request, Retry retry) {
    const auto deadline = std::chrono::steady_clock::now() + operations_release_retry_period;
    for (;;) {
        const auto status = agent.releaseXferReq(request);
        if (status == NIXL_SUCCESS) {
            request = nullptr;
            return;
        }
        if (status != NIXL_ERR_REPOST_ACTIVE) {
            abortOperationsCleanup("request release failed");
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            abortOperationsCleanup(
                "terminal request release kept returning NIXL_ERR_REPOST_ACTIVE");
        }
        retry();
        std::this_thread::yield();
    }
}

template<typename Progress>
void
progressOutstandingOperationsRequest(const std::atomic<int> *interrupted, Progress progress) {
    if (interrupted && interrupted->load()) {
        abortOperationsCleanup("interrupted with an outstanding request");
    }
    if (progress() != NIXL_SUCCESS) {
        abortOperationsCleanup("notification progress failed with an outstanding request");
    }
}

// The caller can recycle prepared lists and buffers only after the request is released.
template<typename Agent, typename Request, typename Progress>
void
finishOperationsRequest(Agent &agent,
                        Request *&request,
                        const std::atomic<int> *interrupted,
                        std::atomic<bool> &stop_issuing,
                        Progress progress) {
    if (!request) {
        return;
    }
    while (agent.getXferStatus(request) == NIXL_IN_PROG) {
        progressOutstandingOperationsRequest(interrupted, progress);
        std::this_thread::yield();
    }
    releaseTerminalOperationsRequest(agent, request, [&] {
        stop_issuing.store(true);
        progressOutstandingOperationsRequest(interrupted, progress);
    });
}

} // namespace nixlbench

#endif
