/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/runtime.h"
#include "utils/utils.h"

#include <gtest/gtest.h>

#include <iostream>
#include <sstream>
#include <string>

namespace {

class FakeRT : public xferBenchRT {
public:
    FakeRT(int size, int rank) {
        setSize(size);
        setRank(rank);
    }

    int
    sendInt(int *, int) override {
        return 0;
    }

    int
    recvInt(int *, int) override {
        return 0;
    }

    int
    broadcastInt(int *, size_t, int) override {
        return 0;
    }

    int
    sendChar(char *, size_t, int) override {
        return 0;
    }

    int
    recvChar(char *, size_t, int) override {
        return 0;
    }

    int
    barrier(const std::string &, const bool) override {
        return 0;
    }

    int
    reduceSumDouble(double *local, double *global, int) override {
        *global = *local;
        return 0;
    }
};

// B/W printed by an initiator's printStats() for 1000 iterations of one 1 MB block in 1 s. Without
// any scaling that is 1 GB/s.
double
reportedBandwidth(const std::string &mode,
                  const std::string &scheme,
                  int devices,
                  int ranks,
                  std::string *report = nullptr) {
    const std::string saved_mode = xferBenchConfig::mode;
    const std::string saved_scheme = xferBenchConfig::scheme;
    const int saved_initiators = xferBenchConfig::num_initiator_dev;
    const int saved_iter = xferBenchConfig::num_iter;
    const int saved_threads = xferBenchConfig::num_threads;

    xferBenchConfig::mode = mode;
    xferBenchConfig::scheme = scheme;
    xferBenchConfig::num_initiator_dev = devices;
    xferBenchConfig::num_iter = 1000;
    xferBenchConfig::num_threads = 1;

    FakeRT rt(ranks, 0);
    xferBenchUtils::setRT(&rt);

    xferBenchStats stats;
    stats.total_duration.add(1e6);
    stats.prepare_duration.add(1);
    stats.post_duration.add(1);
    stats.transfer_duration.add(1);

    if (report) {
        stats.logical_bytes = 128;
        stats.payload_bytes = 32;
    }

    std::ostringstream output;
    std::streambuf *const saved_cout = std::cout.rdbuf(output.rdbuf());
    xferBenchUtils::printStats(false, 1000000, 1, stats);
    std::cout.rdbuf(saved_cout);
    if (report) {
        *report = output.str();
    }
    std::istringstream row(output.str());

    xferBenchUtils::setRT(nullptr);
    xferBenchConfig::mode = saved_mode;
    xferBenchConfig::scheme = saved_scheme;
    xferBenchConfig::num_initiator_dev = saved_initiators;
    xferBenchConfig::num_iter = saved_iter;
    xferBenchConfig::num_threads = saved_threads;

    size_t block_size = 0, batch_size = 0;
    double bandwidth = 0;
    row >> block_size >> batch_size >> bandwidth;
    return bandwidth;
}

// An MG manytoone initiator posts one descriptor per device per batch entry, like MG pairwise, so
// its single printed B/W must cover all of its devices.
TEST(PrintStatsTest, MgManyToOneReportsAllInitiatorDevices) {
    EXPECT_DOUBLE_EQ(reportedBandwidth("MG", "manytoone", 1, 2), 1.0);
    EXPECT_DOUBLE_EQ(reportedBandwidth("MG", "manytoone", 4, 2), 4.0);
    EXPECT_DOUBLE_EQ(reportedBandwidth("MG", "manytoone", 4, 2),
                     reportedBandwidth("MG", "pairwise", 4, 2));
}

TEST(PrintStatsTest, MgPairwiseReportsAllInitiatorDevices) {
    EXPECT_DOUBLE_EQ(reportedBandwidth("MG", "pairwise", 4, 2), 4.0);
}

// Multi-rank SG reports per rank and must not be scaled by num_initiator_dev (#1463).
TEST(PrintStatsTest, MultiRankSgPairwiseIsNotScaled) {
    EXPECT_DOUBLE_EQ(reportedBandwidth("SG", "pairwise", 2, 4), 1.0);
}

xferMetricStats
latencies(int n) {
    xferMetricStats stats;
    // Added in reverse so the percentile methods have to sort.
    for (int i = n; i >= 1; --i) {
        stats.add(i);
    }
    return stats;
}

// pXX is the sorted sample at index ceil(XX * n / 100) - 1 (nearest rank), as in kvbench.
TEST(XferMetricStatsTest, PercentilesUseNearestRank) {
    auto s10 = latencies(10);
    EXPECT_DOUBLE_EQ(s10.p90(), 9);
    EXPECT_DOUBLE_EQ(s10.p95(), 10);
    EXPECT_DOUBLE_EQ(s10.p99(), 10);

    auto s20 = latencies(20);
    EXPECT_DOUBLE_EQ(s20.p90(), 18);
    EXPECT_DOUBLE_EQ(s20.p95(), 19);
    EXPECT_DOUBLE_EQ(s20.p99(), 20);

    auto s100 = latencies(100);
    EXPECT_DOUBLE_EQ(s100.p90(), 90);
    EXPECT_DOUBLE_EQ(s100.p95(), 95);
    EXPECT_DOUBLE_EQ(s100.p99(), 99);

    auto s1000 = latencies(1000);
    EXPECT_DOUBLE_EQ(s1000.p99(), 990);
}

TEST(XferMetricStatsTest, PercentilesOfOneOrNoSamples) {
    auto one = latencies(1);
    EXPECT_DOUBLE_EQ(one.p90(), 1);
    EXPECT_DOUBLE_EQ(one.p99(), 1);

    xferMetricStats empty;
    EXPECT_DOUBLE_EQ(empty.p90(), 0);
    EXPECT_DOUBLE_EQ(empty.p99(), 0);
}

TEST(PrintStatsTest, LabelsMultiRankPayloadAsRankZero) {
    std::string output;
    EXPECT_DOUBLE_EQ(reportedBandwidth("SG", "pairwise", 2, 4, &output), 1.0);
    EXPECT_NE(output.find("Rank 0 timed payload bytes 32, logical bytes 128"), std::string::npos);

    EXPECT_DOUBLE_EQ(reportedBandwidth("SG", "pairwise", 1, 2, &output), 1.0);
    EXPECT_NE(output.find("\nTimed payload bytes 32, logical bytes 128"), std::string::npos);
    EXPECT_EQ(output.find("Rank 0"), std::string::npos);
}

TEST(PrintStatsTest, PayloadTotalsAggregateAndResetWithTimings) {
    xferBenchStats first, second;
    first.logical_bytes = 32;
    first.payload_bytes = 8;
    second.logical_bytes = 64;
    second.payload_bytes = 16;

    first.add(second);
    EXPECT_EQ(first.logical_bytes, 96u);
    EXPECT_EQ(first.payload_bytes, 24u);
    first.clear();
    EXPECT_EQ(first.logical_bytes, 0u);
    EXPECT_EQ(first.payload_bytes, 0u);
}

} // namespace
