/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <vector>

namespace nixlbench {

enum class PipelineBatchStatus { pending, complete, error };
enum class PipelinePostStatus { posted, skipped, error };

struct BankPipelineWorkspace {
    std::vector<size_t> active;
    std::vector<bool> busy;

    BankPipelineWorkspace(size_t banks, size_t lanes) : active(lanes, banks), busy(banks, false) {}
};

inline bool
validBankPipeline(size_t banks, int depth, bool reuse_local) {
    return depth > 0 && static_cast<size_t>(depth) <= banks &&
        (!reuse_local || banks % static_cast<size_t>(depth) == 0);
}

// Schedule prepared requests without depending on backend, clock, or run budget.
// A skipped post leaves the lane idle. The caller owns request cleanup.
template<typename Post, typename Poll, typename Complete, typename BeforeSweep>
bool
runBankPipeline(BankPipelineWorkspace &workspace,
                size_t buffer_lanes,
                bool reuse_local,
                Post post,
                Poll poll,
                Complete complete,
                BeforeSweep before_sweep) {
    auto &active = workspace.active;
    auto &busy = workspace.busy;
    const size_t banks = busy.size();
    size_t inflight = 0;
    auto issue = [&](size_t lane, size_t bank) {
        switch (post(lane, bank)) {
        case PipelinePostStatus::error:
            return false;
        case PipelinePostStatus::skipped:
            return true;
        case PipelinePostStatus::posted:
            active[lane] = bank;
            busy[bank] = true;
            ++inflight;
            return true;
        }
        return false;
    };
    for (size_t lane = 0; lane < active.size(); ++lane) {
        if (!issue(lane, lane)) {
            return false;
        }
    }
    size_t next_bank = active.size() % banks;
    while (inflight != 0) {
        if (!before_sweep()) {
            return false;
        }
        for (size_t lane = 0; lane < active.size(); ++lane) {
            const size_t bank = active[lane];
            if (bank == banks) {
                continue;
            }
            const auto status = poll(bank);
            if (status == PipelineBatchStatus::pending) {
                continue;
            }
            if (status == PipelineBatchStatus::error) {
                return false;
            }
            complete(bank);
            busy[bank] = false;
            active[lane] = banks;
            --inflight;

            size_t next = next_bank;
            if (reuse_local) {
                // Use configured depth even when fewer lanes are active.
                next = (bank + buffer_lanes) % banks;
            } else {
                while (busy[next]) {
                    next = (next + 1) % banks;
                }
            }
            if (!issue(lane, next)) {
                return false;
            }
            if (active[lane] != banks) {
                next_bank = (next + 1) % banks;
            }
        }
    }
    return true;
}

} // namespace nixlbench
