/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <nixl.h>
#include "utils/transfer_cleanup.h"
#include <chrono>
#include <thread>

namespace nixlbench {

// Shared teardown policy for the worker and ownership tests. Keep handles on
// refusal; callers must retain their owners rather than free active DMA memory.
inline bool
releaseTransferHandles(nixlAgent &agent,
                       nixlXferReqH *&request,
                       nixlDlistH *&local,
                       nixlDlistH *&remote,
                       std::chrono::steady_clock::time_point deadline) {
    if (request) {
        if (!releaseTransferRequest(
                [&] {
                    const auto rc = agent.releaseXferReq(request);
                    if (rc == NIXL_SUCCESS) {
                        return TransferReleaseStatus::released;
                    }
                    return rc == NIXL_ERR_REPOST_ACTIVE ? TransferReleaseStatus::pending :
                                                          TransferReleaseStatus::error;
                },
                [&] {
                    agent.getXferStatus(request);
                    std::this_thread::yield();
                },
                [&] { return std::chrono::steady_clock::now() >= deadline; })) {
            return false;
        }
        request = nullptr;
    }
    for (auto *list : {&local, &remote}) {
        if (*list) {
            if (agent.releasedDlistH(*list) != NIXL_SUCCESS) {
                return false;
            }
            *list = nullptr;
        }
    }
    return true;
}

} // namespace nixlbench
