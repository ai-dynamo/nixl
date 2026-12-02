/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "worker/nixl/operations_request.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>

namespace {

struct testAgent {
    bool complete = false;
    bool refuse_release = false;
    int releases = 0;

    nixl_status_t
    getXferStatus(int *) const {
        return complete ? NIXL_SUCCESS : NIXL_IN_PROG;
    }

    nixl_status_t
    releaseXferReq(int *) {
        EXPECT_TRUE(complete);
        ++releases;
        return refuse_release || releases == 1 ? NIXL_ERR_REPOST_ACTIVE : NIXL_SUCCESS;
    }
};

TEST(OperationsRequestCleanup, HoldsRequestThroughRefusedRelease) {
    testAgent agent;
    int handle = 0;
    int *request = &handle;
    std::atomic<bool> stop_issuing{false};
    int progress_calls = 0;
    nixlbench::finishOperationsRequest(agent, request, nullptr, stop_issuing, [&] {
        EXPECT_EQ(request, &handle);
        EXPECT_EQ(agent.releases, progress_calls);
        EXPECT_EQ(stop_issuing.load(), progress_calls != 0);
        ++progress_calls;
        agent.complete = true;
        return NIXL_SUCCESS;
    });
    EXPECT_EQ(progress_calls, 2);
    EXPECT_EQ(agent.releases, 2);
    EXPECT_EQ(request, nullptr);
    EXPECT_TRUE(stop_issuing.load());
}

TEST(OperationsRequestCleanup, ExitsWithoutUnwindingWithAnInterruptedRequest) {
    testAgent agent;
    int handle = 0;
    int *request = &handle;
    const std::atomic<int> interrupted{1};
    std::atomic<bool> stop_issuing{true};
    EXPECT_EXIT(nixlbench::finishOperationsRequest(
                    agent, request, &interrupted, stop_issuing, [] { return NIXL_SUCCESS; }),
                testing::ExitedWithCode(EXIT_FAILURE),
                "interrupted with an outstanding request");
}

TEST(OperationsRequestCleanup, RetriesTerminalReleaseBeforeResubmission) {
    testAgent agent{.complete = true};
    int handle = 0;
    int *request = &handle;
    nixlbench::releaseTerminalOperationsRequest(agent, request, [&] {
        EXPECT_EQ(request, &handle);
        EXPECT_EQ(agent.releases, 1);
    });
    EXPECT_EQ(agent.releases, 2);
    EXPECT_EQ(request, nullptr);
}

TEST(OperationsRequestCleanup, ExitsOnPermanentReleaseRefusal) {
    testAgent agent{.complete = true, .refuse_release = true};
    int handle = 0;
    int *request = &handle;
    std::atomic<bool> stop_issuing{false};
    EXPECT_EXIT(nixlbench::releaseTerminalOperationsRequest(agent, request, [] {}),
                testing::ExitedWithCode(EXIT_FAILURE),
                "terminal request release kept returning NIXL_ERR_REPOST_ACTIVE");
    EXPECT_EXIT(nixlbench::finishOperationsRequest(
                    agent, request, nullptr, stop_issuing, [] { return NIXL_SUCCESS; }),
                testing::ExitedWithCode(EXIT_FAILURE),
                "terminal request release kept returning NIXL_ERR_REPOST_ACTIVE");
}

} // namespace
