/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "bank_pipeline.h"
#include <algorithm>

namespace nixlbench {

using MemosBatchStatus = PipelineBatchStatus;

template<typename Post, typename Poll, typename Cancelled>
bool
runMemosPipeline(size_t banks,
                 int pipeline_depth,
                 int iterations,
                 Post post,
                 Poll poll,
                 Cancelled cancelled,
                 bool reuse_local = false) {
    if (!validBankPipeline(banks, pipeline_depth, reuse_local) || iterations < 0) {
        return false;
    }
    if (iterations == 0) {
        return true;
    }
    const int depth = std::min(pipeline_depth, iterations);
    const int batches_per_lane = iterations / depth;
    const size_t extra_lanes = iterations % depth;
    BankPipelineWorkspace workspace(banks, depth);
    std::vector<int> lane_issued(depth, 0);
    int issued = 0;
    int completed = 0;
    return runBankPipeline(
               workspace,
               pipeline_depth,
               reuse_local,
               [&](size_t lane, size_t bank) {
                   // Reuse lanes get fixed budgets so prepopulation visits all banks.
                   const int lane_budget = batches_per_lane + (lane < extra_lanes);
                   if (reuse_local ? lane_issued[lane] == lane_budget : issued == iterations) {
                       return PipelinePostStatus::skipped;
                   }
                   if (cancelled() || !post(bank)) {
                       return PipelinePostStatus::error;
                   }
                   ++issued;
                   ++lane_issued[lane];
                   return PipelinePostStatus::posted;
               },
               poll,
               [&](size_t) { ++completed; },
               [&] { return !cancelled(); }) &&
        completed == iterations;
}

} // namespace nixlbench
