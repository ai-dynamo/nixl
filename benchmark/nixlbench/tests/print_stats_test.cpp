/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/runtime.h"
#include "utils/utils.h"

#include <gtest/gtest.h>

#include <sstream>
#include <string>

namespace {

class FakeRT : public xferBenchRT {
public:
    struct InitArgs {
        int size;
        int rank;
        int reduce_status = 0;
    };

    explicit FakeRT(InitArgs args) : reduce_status_{args.reduce_status} {
        setSize(args.size);
        setRank(args.rank);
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
        *global = *local * (getSize() / 2);
        return reduce_status_;
    }

private:
    const int reduce_status_;
};

class ScopedConfig {
public:
    ScopedConfig(const std::string &mode, const std::string &scheme, int devices) {
        xferBenchConfig::mode = mode;
        xferBenchConfig::scheme = scheme;
        xferBenchConfig::num_initiator_dev = devices;
        xferBenchConfig::num_iter = 1000;
        xferBenchConfig::num_threads = 1;
    }

    ~ScopedConfig() {
        xferBenchConfig::mode = mode_;
        xferBenchConfig::scheme = scheme_;
        xferBenchConfig::num_initiator_dev = devices_;
        xferBenchConfig::num_iter = iter_;
        xferBenchConfig::num_threads = threads_;
    }

private:
    const std::string mode_{xferBenchConfig::mode};
    const std::string scheme_{xferBenchConfig::scheme};
    const int devices_{xferBenchConfig::num_initiator_dev};
    const int iter_{xferBenchConfig::num_iter};
    const int threads_{xferBenchConfig::num_threads};
};

xferBenchStats
makeRunStats(double seconds = 1) {
    xferBenchStats stats;
    stats.total_duration.add(seconds * 1e6);
    stats.prepare_duration.add(1);
    stats.post_duration.add(1);
    stats.transfer_duration.add(1);
    return stats;
}

// The row of an initiator for 1000 iterations of one 1 MB block.
std::string
writeRow(xferBenchStatsWriter::Format format,
         const std::string &mode,
         const std::string &scheme,
         int devices,
         int ranks,
         xferBenchStats stats = makeRunStats()) {
    ScopedConfig config{mode, scheme, devices};
    FakeRT rt{{.size = ranks, .rank = 0}};
    std::ostringstream output;
    xferBenchStatsWriter writer{rt, {{output, format}}};
    EXPECT_TRUE(writer.write(1000000, 1, std::move(stats)));
    return output.str();
}

// Without any scaling, the B/W is 1 GB/s.
double
getReportedBandwidth(const std::string &mode, const std::string &scheme, int devices, int ranks) {
    std::istringstream row{
        writeRow(xferBenchStatsWriter::Format::TABLE, mode, scheme, devices, ranks)};
    size_t block_size = 0, batch_size = 0;
    double bandwidth = 0;
    row >> block_size >> batch_size >> bandwidth;
    return bandwidth;
}

const std::string table_row = "1000000             "
                              "1              "
                              "1.000000       "
                              "1000.0         "
                              "1.0            "
                              "1.0            "
                              "1.0            "
                              "1.0            "
                              "1.0            "
                              "1.0            "
                              "\n";

const std::string json_line =
    R"({"block_size_bytes":1000000,"batch_size":1,"repeat":0,"bandwidth_gb_s":1,)"
    R"("avg_latency_us":1000,"avg_prepare_us":1,"p99_prepare_us":1,"avg_post_us":1,)"
    R"("p99_post_us":1,"avg_transfer_us":1,"p99_transfer_us":1})"
    "\n";

// An MG manytoone initiator posts one descriptor per device per batch entry, like MG pairwise, so
// its single printed B/W must cover all of its devices.
TEST(PrintStatsTest, MgManyToOneReportsAllInitiatorDevices) {
    EXPECT_DOUBLE_EQ(getReportedBandwidth("MG", "manytoone", 1, 2), 1.0);
    EXPECT_DOUBLE_EQ(getReportedBandwidth("MG", "manytoone", 4, 2), 4.0);
    EXPECT_DOUBLE_EQ(getReportedBandwidth("MG", "manytoone", 4, 2),
                     getReportedBandwidth("MG", "pairwise", 4, 2));
}

TEST(PrintStatsTest, MgPairwiseReportsAllInitiatorDevices) {
    EXPECT_DOUBLE_EQ(getReportedBandwidth("MG", "pairwise", 4, 2), 4.0);
}

// Multi-rank SG reports per rank and must not be scaled by num_initiator_dev (#1463).
TEST(PrintStatsTest, MultiRankSgPairwiseIsNotScaled) {
    EXPECT_DOUBLE_EQ(getReportedBandwidth("SG", "pairwise", 2, 4), 1.0);
}

TEST(PrintStatsTest, TableRow) {
    EXPECT_EQ(writeRow(xferBenchStatsWriter::Format::TABLE, "SG", "pairwise", 1, 2), table_row);
}

TEST(PrintStatsTest, JsonLine) {
    EXPECT_EQ(writeRow(xferBenchStatsWriter::Format::JSON_LINES, "SG", "pairwise", 1, 2),
              json_line);
}

TEST(PrintStatsTest, MoreThanTwoSgPairwiseRanksAddTheAggregateBandwidth) {
    const auto table = writeRow(xferBenchStatsWriter::Format::TABLE, "SG", "pairwise", 2, 8);
    EXPECT_NE(table.find("1.000000       4.000000                 2.000000            1000.0"),
              std::string::npos)
        << table;

    const auto json = writeRow(xferBenchStatsWriter::Format::JSON_LINES, "SG", "pairwise", 2, 8);
    EXPECT_NE(json.find(R"("aggregate_bandwidth_gb_s":4,"network_util_pct":2,"avg_latency_us":)"),
              std::string::npos)
        << json;
}

TEST(PrintStatsTest, JsonNumberHasFullPrecision) {
    const auto json =
        writeRow(xferBenchStatsWriter::Format::JSON_LINES, "SG", "pairwise", 1, 2, makeRunStats(3));
    EXPECT_NE(json.find(R"("bandwidth_gb_s":0.3333333333333333,)"), std::string::npos) << json;
}

TEST(PrintStatsTest, JsonNumberThatIsNotFiniteIsNull) {
    const auto json =
        writeRow(xferBenchStatsWriter::Format::JSON_LINES, "SG", "pairwise", 1, 2, makeRunStats(0));
    EXPECT_NE(json.find(R"("bandwidth_gb_s":null,)"), std::string::npos) << json;
}

TEST(PrintStatsTest, RepeatCountsRowsWithTheSameSizes) {
    ScopedConfig config{"SG", "pairwise", 1};
    FakeRT rt{{.size = 2, .rank = 0}};
    std::ostringstream output;
    xferBenchStatsWriter writer{rt, {{output, xferBenchStatsWriter::Format::JSON_LINES}}};
    ASSERT_TRUE(writer.write(4096, 1, makeRunStats()));
    ASSERT_TRUE(writer.write(4096, 1, makeRunStats()));
    ASSERT_TRUE(writer.write(4096, 2, makeRunStats()));
    ASSERT_TRUE(writer.write(8192, 2, makeRunStats()));

    const auto json = output.str();
    for (const char *row : {R"({"block_size_bytes":4096,"batch_size":1,"repeat":0,)",
                            R"({"block_size_bytes":4096,"batch_size":1,"repeat":1,)",
                            R"({"block_size_bytes":4096,"batch_size":2,"repeat":0,)",
                            R"({"block_size_bytes":8192,"batch_size":2,"repeat":0,)"}) {
        EXPECT_NE(json.find(row), std::string::npos) << row;
    }
}

TEST(PrintStatsTest, FailedSinkDoesNotStopTheOtherSinks) {
    ScopedConfig config{"SG", "pairwise", 1};
    FakeRT rt{{.size = 2, .rank = 0}};
    std::ostringstream failed;
    failed.setstate(std::ios::badbit);
    std::ostringstream table;
    xferBenchStatsWriter writer{rt,
                                {{failed, xferBenchStatsWriter::Format::JSON_LINES},
                                 {table, xferBenchStatsWriter::Format::TABLE}}};
    EXPECT_FALSE(writer.write(1000000, 1, makeRunStats()));
    EXPECT_EQ(table.str(), table_row);
}

TEST(PrintStatsTest, FailedReductionWritesNoRow) {
    ScopedConfig config{"SG", "pairwise", 2};
    FakeRT rt{{.size = 4, .rank = 0, .reduce_status = -1}};
    std::ostringstream table;
    std::ostringstream json;
    xferBenchStatsWriter writer{rt,
                                {{table, xferBenchStatsWriter::Format::TABLE},
                                 {json, xferBenchStatsWriter::Format::JSON_LINES}}};
    EXPECT_FALSE(writer.write(1000000, 1, makeRunStats()));
    EXPECT_EQ(table.str(), "");
    EXPECT_EQ(json.str(), "");
}

xferMetricStats
makeLatencies(int n) {
    xferMetricStats stats;
    // Added in reverse so the percentile methods have to sort.
    for (int i = n; i >= 1; --i) {
        stats.add(i);
    }
    return stats;
}

// pXX is the sorted sample at index ceil(XX * n / 100) - 1 (nearest rank), as in kvbench.
TEST(XferMetricStatsTest, PercentilesUseNearestRank) {
    auto s10 = makeLatencies(10);
    EXPECT_DOUBLE_EQ(s10.p90(), 9);
    EXPECT_DOUBLE_EQ(s10.p95(), 10);
    EXPECT_DOUBLE_EQ(s10.p99(), 10);

    auto s20 = makeLatencies(20);
    EXPECT_DOUBLE_EQ(s20.p90(), 18);
    EXPECT_DOUBLE_EQ(s20.p95(), 19);
    EXPECT_DOUBLE_EQ(s20.p99(), 20);

    auto s100 = makeLatencies(100);
    EXPECT_DOUBLE_EQ(s100.p90(), 90);
    EXPECT_DOUBLE_EQ(s100.p95(), 95);
    EXPECT_DOUBLE_EQ(s100.p99(), 99);

    auto s1000 = makeLatencies(1000);
    EXPECT_DOUBLE_EQ(s1000.p99(), 990);
}

TEST(XferMetricStatsTest, PercentilesOfOneOrNoSamples) {
    auto one = makeLatencies(1);
    EXPECT_DOUBLE_EQ(one.p90(), 1);
    EXPECT_DOUBLE_EQ(one.p99(), 1);

    xferMetricStats empty;
    EXPECT_DOUBLE_EQ(empty.p90(), 0);
    EXPECT_DOUBLE_EQ(empty.p99(), 0);
}

} // namespace
