/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace nixlbench {

enum class TransferReleaseStatus { released, pending, error };

// A deferred release retains ownership. The caller must preserve it on failure.
template<typename Release, typename Progress, typename Expired>
bool
releaseTransferRequest(Release release, Progress progress, Expired expired) {
    for (;;) {
        switch (release()) {
        case TransferReleaseStatus::released:
            return true;
        case TransferReleaseStatus::error:
            return false;
        case TransferReleaseStatus::pending:
            if (expired()) {
                return false;
            }
            progress();
            break;
        }
    }
}

} // namespace nixlbench
