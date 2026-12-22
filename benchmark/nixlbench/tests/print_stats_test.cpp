/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/runtime.h"
#include "utils/utils.h"

#include <gtest/gtest.h>

#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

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

class StatsConfig {
public:
    StatsConfig(const std::string &mode, const std::string &scheme, int devices)
        : saved_mode_{xferBenchConfig::mode},
          saved_scheme_{xferBenchConfig::scheme},
          saved_initiators_{xferBenchConfig::num_initiator_dev},
          saved_iter_{xferBenchConfig::num_iter},
          saved_threads_{xferBenchConfig::num_threads} {
        xferBenchConfig::mode = mode;
        xferBenchConfig::scheme = scheme;
        xferBenchConfig::num_initiator_dev = devices;
        xferBenchConfig::num_iter = 1000;
        xferBenchConfig::num_threads = 1;
    }

    ~StatsConfig() {
        xferBenchConfig::mode = saved_mode_;
        xferBenchConfig::scheme = saved_scheme_;
        xferBenchConfig::num_initiator_dev = saved_initiators_;
        xferBenchConfig::num_iter = saved_iter_;
        xferBenchConfig::num_threads = saved_threads_;
    }

private:
    const std::string saved_mode_;
    const std::string saved_scheme_;
    const int saved_initiators_;
    const int saved_iter_;
    const int saved_threads_;
};

xferBenchStats
oneSecondStats() {
    xferBenchStats stats;
    stats.total_duration.add(1e6);
    stats.prepare_duration.add(1);
    stats.post_duration.add(1);
    stats.transfer_duration.add(1);
    return stats;
}

std::string
writtenRow(xferBenchRT &rt, xferBenchStatsFormat format, size_t block_size, xferBenchStats stats) {
    std::ostringstream output;
    xferBenchStatsWriter writer{rt, {{output, format}}};
    EXPECT_TRUE(writer.write(block_size, 1, std::move(stats)));
    return output.str();
}

std::string
writtenTable(xferBenchRT &rt, size_t block_size) {
    return writtenRow(rt, xferBenchStatsFormat::TABLE, block_size, oneSecondStats());
}

std::vector<std::map<std::string, std::string>>
jsonLines(const std::string &text) {
    std::vector<std::map<std::string, std::string>> lines;
    std::istringstream input{text};
    std::string line;
    while (std::getline(input, line)) {
        if (line.size() < 2 || line.front() != '{' || line.back() != '}') {
            ADD_FAILURE() << "Not a JSON object: " << line;
            continue;
        }
        std::map<std::string, std::string> fields;
        std::istringstream body{line.substr(1, line.size() - 2)};
        std::string field;
        while (std::getline(body, field, ',')) {
            const size_t colon = field.find(':');
            if (colon == std::string::npos || colon < 2 || field.front() != '"' ||
                field[colon - 1] != '"') {
                ADD_FAILURE() << "Not a JSON field: " << field;
                continue;
            }
            fields[field.substr(1, colon - 2)] = field.substr(colon + 1);
        }
        lines.push_back(std::move(fields));
    }
    EXPECT_TRUE(text.empty() || text.back() == '\n');
    return lines;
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

const std::string aggregate_table_row = "1000000             "
                                        "1              "
                                        "1.000000       "
                                        "1.000000                 "
                                        "1.000000            "
                                        "1000.0         "
                                        "1.0            "
                                        "1.0            "
                                        "1.0            "
                                        "1.0            "
                                        "1.0            "
                                        "1.0            "
                                        "\n";

// B/W of 1 MB blocks. Without any scaling that is 1 GB/s.
double
reportedBandwidth(const std::string &mode, const std::string &scheme, int devices, int ranks) {
    StatsConfig config{mode, scheme, devices};
    FakeRT rt{ranks, 0};
    std::istringstream row{writtenTable(rt, 1000000)};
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

TEST(PrintStatsTest, TableRowText) {
    StatsConfig config{"SG", "pairwise", 1};
    FakeRT rt{2, 0};
    EXPECT_EQ(writtenTable(rt, 1000000), table_row);
}

TEST(PrintStatsTest, TableRowTextWithAggregateBandwidth) {
    StatsConfig config{"SG", "pairwise", 2};
    FakeRT rt{4, 0};
    EXPECT_EQ(writtenTable(rt, 1000000), aggregate_table_row);
}

TEST(PrintStatsTest, FailedSinkDoesNotStopTheOtherSinks) {
    StatsConfig config{"SG", "pairwise", 1};
    FakeRT rt{2, 0};
    std::ostringstream failed;
    failed.setstate(std::ios::badbit);
    std::ostringstream table;
    xferBenchStatsWriter writer{
        rt, {{failed, xferBenchStatsFormat::JSON_LINES}, {table, xferBenchStatsFormat::TABLE}}};
    EXPECT_FALSE(writer.write(1000000, 1, oneSecondStats()));
    EXPECT_EQ(table.str(), table_row);
}

// Each number must read back as the calculated value, without the precision limit of the table.
TEST(PrintStatsTest, JsonLineHasTheCalculatedMetrics) {
    StatsConfig config{"SG", "pairwise", 1};
    FakeRT rt{2, 0};
    xferBenchStats stats;
    stats.total_duration.add(3e6);
    for (const double sample : {0.1, 0.2, 0.7}) {
        stats.prepare_duration.add(sample);
        stats.post_duration.add(2 * sample);
        stats.transfer_duration.add(3 * sample);
    }
    xferBenchStats expected = stats;

    const auto lines = jsonLines(writtenRow(rt, xferBenchStatsFormat::JSON_LINES, 1000000, stats));
    ASSERT_EQ(lines.size(), 1U);
    const auto &fields = lines[0];
    std::vector<std::string> names;
    for (const auto &[name, value] : fields) {
        names.push_back(name);
    }
    EXPECT_EQ(names,
              (std::vector<std::string>{"avg_latency_us",
                                        "avg_post_us",
                                        "avg_prepare_us",
                                        "avg_transfer_us",
                                        "bandwidth_gb_s",
                                        "batch_size",
                                        "block_size_bytes",
                                        "p99_post_us",
                                        "p99_prepare_us",
                                        "p99_transfer_us",
                                        "repeat"}));
    EXPECT_EQ(fields.at("block_size_bytes"), "1000000");
    EXPECT_EQ(fields.at("batch_size"), "1");
    EXPECT_EQ(fields.at("repeat"), "0");
    EXPECT_EQ(std::stod(fields.at("bandwidth_gb_s")), 1.0 / 3); // 1 GB in 3 s
    EXPECT_EQ(std::stod(fields.at("avg_latency_us")), 3000.0);
    EXPECT_EQ(std::stod(fields.at("avg_prepare_us")), expected.prepare_duration.avg());
    EXPECT_EQ(std::stod(fields.at("p99_prepare_us")), expected.prepare_duration.p99());
    EXPECT_EQ(std::stod(fields.at("avg_post_us")), expected.post_duration.avg());
    EXPECT_EQ(std::stod(fields.at("p99_post_us")), expected.post_duration.p99());
    EXPECT_EQ(std::stod(fields.at("avg_transfer_us")), expected.transfer_duration.avg());
    EXPECT_EQ(std::stod(fields.at("p99_transfer_us")), expected.transfer_duration.p99());
}

TEST(PrintStatsTest, TableAndJsonLineHaveTheSameRow) {
    StatsConfig config{"SG", "pairwise", 2};
    FakeRT rt{4, 0};
    std::ostringstream table;
    std::ostringstream json_lines;
    xferBenchStatsWriter writer{
        rt, {{table, xferBenchStatsFormat::TABLE}, {json_lines, xferBenchStatsFormat::JSON_LINES}}};
    ASSERT_TRUE(writer.write(1000000, 1, oneSecondStats()));
    EXPECT_EQ(table.str(), aggregate_table_row);

    const auto lines = jsonLines(json_lines.str());
    ASSERT_EQ(lines.size(), 1U);
    const std::map<std::string, std::string> expected = {{"block_size_bytes", "1000000"},
                                                         {"batch_size", "1"},
                                                         {"repeat", "0"},
                                                         {"bandwidth_gb_s", "1"},
                                                         {"aggregate_bandwidth_gb_s", "1"},
                                                         {"avg_latency_us", "1000"},
                                                         {"avg_prepare_us", "1"},
                                                         {"p99_prepare_us", "1"},
                                                         {"avg_post_us", "1"},
                                                         {"p99_post_us", "1"},
                                                         {"avg_transfer_us", "1"},
                                                         {"p99_transfer_us", "1"}};
    EXPECT_EQ(lines[0], expected);
}

TEST(PrintStatsTest, RepeatCountsRowsWithTheSameSizes) {
    StatsConfig config{"SG", "pairwise", 1};
    FakeRT rt{2, 0};
    std::ostringstream json_lines;
    xferBenchStatsWriter writer{rt, {{json_lines, xferBenchStatsFormat::JSON_LINES}}};
    for (const auto &[block_size, batch_size] : std::vector<std::pair<size_t, size_t>>{
             {4096, 1}, {4096, 1}, {4096, 2}, {8192, 2}, {8192, 2}, {8192, 2}}) {
        ASSERT_TRUE(writer.write(block_size, batch_size, oneSecondStats()));
    }
    std::string repeats;
    for (const auto &fields : jsonLines(json_lines.str())) {
        repeats += fields.at("repeat");
    }
    EXPECT_EQ(repeats, "010012");
}

TEST(PrintStatsTest, JsonLineHasNullForAValueThatIsNotFinite) {
    StatsConfig config{"SG", "pairwise", 1};
    FakeRT rt{2, 0};
    // No duration samples: the duration is 0 and the bandwidth is infinite.
    const auto lines =
        jsonLines(writtenRow(rt, xferBenchStatsFormat::JSON_LINES, 1000000, xferBenchStats{}));
    ASSERT_EQ(lines.size(), 1U);
    EXPECT_EQ(lines[0].at("bandwidth_gb_s"), "null");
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

} // namespace
