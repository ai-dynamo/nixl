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

#include "scrape_util.h"

#include "common/hostname.h"
#include "doca_exporter.h"
#include "telemetry_event.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

#include <gtest/gtest.h>

using nixl::metrics_test::loopbackConnection;
using nixl::metrics_test::scrapeUntilValue;

namespace {

constexpr char docaPrometheusPortVar[] = "NIXL_TELEMETRY_DOCA_PROMETHEUS_PORT";
constexpr char docaPrometheusLocalVar[] = "NIXL_TELEMETRY_DOCA_PROMETHEUS_LOCAL";
constexpr char docaBackendsVar[] = "NIXL_TELEMETRY_DOCA_BACKENDS";
constexpr char docaIpcSocketsDirVar[] = "NIXL_TELEMETRY_DOCA_IPC_SOCKETS_DIR";
constexpr char docaSourceIdVar[] = "NIXL_TELEMETRY_DOCA_SOURCE_ID";
constexpr char docaSourceTagVar[] = "NIXL_TELEMETRY_DOCA_SOURCE_TAG";
constexpr char absentDtsSocketsDir[] = "/tmp/nixl_dts_absent_sockets";

} // namespace

class docaNixlExporterTest : public ::testing::Test {
protected:
    void
    SetUp() override {
        port_ = loopbackConnection::findFreePort();
        ASSERT_NE(port_, 0) << "failed to allocate a free TCP port";

        // The exporter reads these on construction (getBindAddress); bind to
        // loopback on the just-allocated port so the test is self-contained.
        ASSERT_EQ(::setenv(docaPrometheusLocalVar, "y", 1), 0);
        ASSERT_EQ(::setenv(docaPrometheusPortVar, std::to_string(port_).c_str(), 1), 0);
        ASSERT_EQ(::unsetenv(docaSourceIdVar), 0);
        ASSERT_EQ(::unsetenv(docaSourceTagVar), 0);
    }

    void
    TearDown() override {
        // Pair with SetUp so the fixture does not leak process-wide env state.
        ::unsetenv(docaPrometheusLocalVar);
        ::unsetenv(docaPrometheusPortVar);
        ::unsetenv(docaBackendsVar);
        ::unsetenv(docaIpcSocketsDirVar);
        ::unsetenv(docaSourceIdVar);
        ::unsetenv(docaSourceTagVar);
    }

    uint16_t port_ = 0;
};

// Drive the real NIXL DOCA exporter end-to-end and verify EVERY pushed value is
// accounted for at the DOCA Prometheus endpoint. The exported counter
// is cumulative (add_counter_increment), so the final total must equal the exact
// sum of all pushed deltas: any dropped or duplicated sample shifts that sum and
// fails the check. Deltas are deliberately distinct so the sum is sensitive to a
// single bad sample. One flush + one settle-and-scrape -- no per-iteration
// rescraping (the final total is the stable invariant; intermediate cumulative
// values aren't reliably observable through DOCA's async/coalescing flush).
TEST_F(docaNixlExporterTest, CounterAccumulatesAllPushedValues) {
    constexpr char agentName[] = "nixl_doca_exporter_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const std::string metric =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_TX_BYTES)
            .counterName;
    // The exporter tags every sample with the agent_name label, so look the
    // series up by name + that label rather than by name alone.
    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    constexpr std::array<uint64_t, 5> deltas{1000, 250, 4096, 1, 75000};
    uint64_t expected_total = 0;
    for (const uint64_t delta : deltas) {
        const nixlTelemetryEvent event(nixl_telemetry_event_type_t::AGENT_TX_BYTES, delta);
        ASSERT_EQ(exporter.exportEvent(event), NIXL_SUCCESS);
        expected_total += delta;
    }
    // A handful of samples never fill the DOCA metrics buffer, so the endpoint
    // would stay empty without an explicit flush.
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics = scrapeUntilValue(
        port_, metric, static_cast<double>(expected_total), std::chrono::seconds(12), labels);
    const std::optional<double> observed = metrics.latestValue(metric, labels);
    ASSERT_TRUE(observed.has_value())
        << metric << "{agent_name=" << agentName << "} not served at the endpoint after flush";
    EXPECT_EQ(*observed, static_cast<double>(expected_total))
        << "cumulative counter must equal the sum of all " << deltas.size() << " pushed deltas ("
        << expected_total << "); a drop or duplicate would miss this total";
}

// A gauge is absolute (add_gauge), unlike the cumulative counter above: the
// endpoint must reflect the LAST pushed value, not the sum. Push a sequence of
// distinct values and confirm only the final one is served -- if the exporter
// wrongly accumulated, the served value would be the sum and this would fail.
TEST_F(docaNixlExporterTest, GaugeReflectsLastPushedValue) {
    constexpr char agentName[] = "nixl_doca_exporter_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    // The memory gauge is served under its last-operation series name, which is
    // distinct from the AGENT_MEMORY_REGISTERED event string.
    const std::string metric = "agent_memory_registered_last_bytes";
    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    constexpr std::array<uint64_t, 4> values{4096, 65536, 1024, 8192};
    for (const uint64_t v : values) {
        const nixlTelemetryEvent event(nixl_telemetry_event_type_t::AGENT_MEMORY_REGISTERED, v);
        ASSERT_EQ(exporter.exportEvent(event), NIXL_SUCCESS);
    }
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const uint64_t expected = values.back();
    const auto metrics = scrapeUntilValue(
        port_, metric, static_cast<double>(expected), std::chrono::seconds(12), labels);
    const std::optional<double> observed = metrics.latestValue(metric, labels);
    ASSERT_TRUE(observed.has_value())
        << metric << "{agent_name=" << agentName << "} not served at the endpoint after flush";
    EXPECT_EQ(*observed, static_cast<double>(expected))
        << "a gauge must reflect the last pushed value (" << expected << "), not a sum";
}

// Two agents export the SAME metric name; the DOCA exporter tags each sample
// with its agent_name, producing two distinct series that differ only by label.
// A single scrape must keep them apart: a name + agent_name lookup returns that
// agent's value, while a name-only lookup is ambiguous. Both exporters share the
// process-wide DOCA context (one Prometheus endpoint), as in a real multi-agent
// process.
TEST_F(docaNixlExporterTest, DistinguishesSeriesByAgentLabel) {
    constexpr char agentAlpha[] = "agent_alpha";
    constexpr char agentBeta[] = "agent_beta";
    constexpr auto txBytes = nixl_telemetry_event_type_t::AGENT_TX_BYTES;

    nixlTelemetryDocaExporter exporterAlpha(nixlTelemetryExporterInitParams{agentAlpha, 4096});
    nixlTelemetryDocaExporter exporterBeta(nixlTelemetryExporterInitParams{agentBeta, 4096});

    ASSERT_EQ(exporterAlpha.exportEvent(nixlTelemetryEvent(txBytes, 700)), NIXL_SUCCESS);
    ASSERT_EQ(exporterBeta.exportEvent(nixlTelemetryEvent(txBytes, 4)), NIXL_SUCCESS);
    // Both exporters share the one process-wide DOCA context/source, so a single
    // flush on either drains both agents' buffered samples.
    ASSERT_EQ(exporterAlpha.flush(), NIXL_SUCCESS);

    const std::string metric = nixlEnumStrings::telemetryMetricDescriptor(txBytes).counterName;

    // Wait for alpha's series, then read both from that one parsed scrape.
    const auto metrics = scrapeUntilValue(
        port_, metric, 700.0, std::chrono::seconds(12), {{"agent_name", agentAlpha}});
    EXPECT_EQ(metrics.latestValue(metric, {{"agent_name", agentAlpha}}),
              std::optional<double>(700.0));
    EXPECT_EQ(metrics.latestValue(metric, {{"agent_name", agentBeta}}), std::optional<double>(4.0));
    // Same name, two label sets -> a name-only lookup is ambiguous and is
    // rejected with a throw (a too-loose query is a test mistake, not a miss).
    EXPECT_THROW((void)metrics.latestValue(metric), std::runtime_error)
        << metric << " is exported by two agents; a name-only lookup must be ambiguous";
}

// Both byte directions drive a cumulative counter (agent_{tx,rx}_bytes) AND a
// last-operation gauge (agent_{tx,rx}_last_bytes) from the same per-op value. TX
// and RX use distinct deltas so the assertions also prove the directions map to
// independent series (no cross-wiring): each counter reads the sum of its own
// deltas while each *_last gauge reads only that direction's final op.
TEST_F(docaNixlExporterTest, ByteEventsEmitCumulativeCountersAndLastGauges) {
    constexpr char agentName[] = "nixl_doca_last_gauge_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};
    const std::string txCounter =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_TX_BYTES)
            .counterName;
    const std::string rxCounter =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_RX_BYTES)
            .counterName;
    const std::string txLast = "agent_tx_last_bytes";
    const std::string rxLast = "agent_rx_last_bytes";

    constexpr std::array<uint64_t, 3> tx_deltas{10, 20, 35}; // sum 65, last 35
    for (const uint64_t delta : tx_deltas) {
        const nixlTelemetryEvent event(nixl_telemetry_event_type_t::AGENT_TX_BYTES, delta);
        ASSERT_EQ(exporter.exportEvent(event), NIXL_SUCCESS);
    }
    constexpr std::array<uint64_t, 2> rx_deltas{5, 15}; // sum 20, last 15
    for (const uint64_t delta : rx_deltas) {
        const nixlTelemetryEvent event(nixl_telemetry_event_type_t::AGENT_RX_BYTES, delta);
        ASSERT_EQ(exporter.exportEvent(event), NIXL_SUCCESS);
    }
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    // RX is pushed last and each event appends its gauge sample before its
    // counter sample, so the RX counter is the final sample; once agent_rx_bytes
    // reads its total (20) every earlier sample (all TX, plus the RX gauge) has
    // been served too -- read them all from that one settled scrape.
    const auto metrics = scrapeUntilValue(port_, rxCounter, 20.0, std::chrono::seconds(12), labels);

    EXPECT_EQ(metrics.latestValue(txCounter, labels), std::optional<double>(65.0))
        << "tx counter must sum every pushed delta (10+20+35)";
    EXPECT_EQ(metrics.latestValue(txLast, labels), std::optional<double>(35.0))
        << "tx last-op gauge must reflect only the final pushed value (35), not a sum";
    EXPECT_EQ(metrics.latestValue(rxCounter, labels), std::optional<double>(20.0))
        << "rx counter must sum every pushed delta (5+15)";
    EXPECT_EQ(metrics.latestValue(rxLast, labels), std::optional<double>(15.0))
        << "rx last-op gauge must reflect only the final pushed value (15), not a sum";
}

TEST_F(docaNixlExporterTest, ErrorCountersUseBoundedStatusLabel) {
    constexpr char agentName[] = "nixl_doca_error_counter_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_ERR_INVALID_PARAM, 1}),
              NIXL_SUCCESS);
    ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_ERR_INVALID_PARAM, 1}),
              NIXL_SUCCESS);
    ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_ERR_BACKEND, 1}),
              NIXL_SUCCESS);
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const std::string metric = "agent_errors_total";
    const nixl::metrics_test::labelSet invalidParamLabels{{"agent_name", agentName},
                                                          {"status", "invalid_param"}};
    const nixl::metrics_test::labelSet backendLabels{{"agent_name", agentName},
                                                     {"status", "backend"}};

    const auto metrics =
        scrapeUntilValue(port_, metric, 2.0, std::chrono::seconds(12), invalidParamLabels);
    EXPECT_EQ(metrics.latestValue(metric, invalidParamLabels), std::optional<double>(2.0))
        << "invalid_param errors must accumulate under a bounded status label";
    EXPECT_EQ(metrics.latestValue(metric, backendLabels), std::optional<double>(1.0))
        << "backend errors must use a distinct status label on the same metric";

    for (const auto &[id, samples] : metrics.series()) {
        (void)samples;
        EXPECT_NE(id.name.rfind("agent_err_", 0), 0)
            << "legacy per-type error counter must not be published: " << id.name;
    }
}

TEST_F(docaNixlExporterTest, ScrapeEmitsExactlyTheDescriptorSeries) {
    constexpr char agentName[] = "nixl_doca_parity_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    std::set<std::string> expected;
    for (const auto eventType : telemetry_metric_event_types) {
        const auto descriptor = nixlEnumStrings::telemetryMetricDescriptor(eventType);
        if (descriptor.counterName != nullptr) {
            expected.insert(descriptor.counterName);
        }
        if (descriptor.gaugeName != nullptr) {
            expected.insert(descriptor.gaugeName);
        }
        if (descriptor.histogramName != nullptr) {
            const std::string base = descriptor.histogramName;
            expected.insert(base + "_bucket");
            expected.insert(base + "_sum");
            expected.insert(base + "_count");
        }
        ASSERT_EQ(exporter.exportEvent(nixlTelemetryEvent(eventType, 7)), NIXL_SUCCESS);
    }
    expected.insert("agent_errors_total");
    ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_ERR_INVALID_PARAM, 1}),
              NIXL_SUCCESS);
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    // Anchor on a histogram series (flushed with everything else in one metrics
    // flush): once it is served, every other descriptor series is present too.
    const nixl::metrics_test::labelSet histogramLabels{{"agent_name", agentName}};
    const auto metrics = scrapeUntilValue(
        port_, "agent_xfer_time_us_count", 1.0, std::chrono::seconds(12), histogramLabels);

    std::set<std::string> actual;
    for (const auto &[id, samples] : metrics.series()) {
        (void)samples;
        const auto agent = id.labels.find("agent_name");
        if (agent != id.labels.end() && agent->second == agentName &&
            id.name.rfind("agent_", 0) == 0) {
            actual.insert(id.name);
        }
    }

    EXPECT_EQ(actual, expected) << "DOCA scrape must emit exactly the shared-descriptor series set";
}

// The synthetic AGENT_TELEMETRY_EVENTS_DROPPED event flows through the standard counter
// path (add_counter_increment), so the DOCA endpoint must expose it as the
// cumulative series agent_telemetry_events_dropped_total whose value equals the sum
// of the emitted per-flush drop deltas.
TEST_F(docaNixlExporterTest, DroppedEventsCounterAccumulates) {
    constexpr char agentName[] = "nixl_doca_dropped_events_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const std::string metric = nixlEnumStrings::telemetryMetricDescriptor(
                                   nixl_telemetry_event_type_t::AGENT_TELEMETRY_EVENTS_DROPPED)
                                   .counterName;
    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    constexpr std::array<uint64_t, 3> deltas{7, 4, 13};
    uint64_t expected_total = 0;
    for (const uint64_t delta : deltas) {
        const nixlTelemetryEvent event(nixl_telemetry_event_type_t::AGENT_TELEMETRY_EVENTS_DROPPED,
                                       delta);
        ASSERT_EQ(exporter.exportEvent(event), NIXL_SUCCESS);
        expected_total += delta;
    }
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics = scrapeUntilValue(
        port_, metric, static_cast<double>(expected_total), std::chrono::seconds(12), labels);
    const std::optional<double> observed = metrics.latestValue(metric, labels);
    ASSERT_TRUE(observed.has_value())
        << metric << "{agent_name=" << agentName << "} not served at the endpoint after flush";
    EXPECT_EQ(*observed, static_cast<double>(expected_total))
        << "dropped-events counter must equal the sum of all emitted deltas (7+4+13)";
}

TEST_F(docaNixlExporterTest, TracePhasesDroppedCounterAccumulates) {
    constexpr char agentName[] = "nixl_doca_trace_phases_dropped_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const std::string metric = nixlEnumStrings::telemetryMetricDescriptor(
                                   nixl_telemetry_event_type_t::AGENT_TRACE_PHASES_DROPPED)
                                   .counterName;
    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    constexpr uint64_t kDrops = 3;
    for (uint64_t i = 0; i < kDrops; ++i) {
        const nixlTelemetryEvent event(nixl_telemetry_event_type_t::AGENT_TRACE_PHASES_DROPPED, 1);
        ASSERT_EQ(exporter.exportEvent(event), NIXL_SUCCESS);
    }
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics = scrapeUntilValue(
        port_, metric, static_cast<double>(kDrops), std::chrono::seconds(12), labels);
    const std::optional<double> observed = metrics.latestValue(metric, labels);
    ASSERT_TRUE(observed.has_value())
        << metric << "{agent_name=" << agentName << "} not served at the endpoint after flush";
    EXPECT_EQ(*observed, static_cast<double>(kDrops));
}

// AGENT_XFER_TIME events drive the agent_xfer_time_us DOCA histogram. After
// flush (which snapshots the cached histogram into the export buffer before the
// general metrics flush transmits it), the endpoint must serve _count = number
// of observations, _sum = their total, and cumulative _bucket{le} counts. Values
// land in distinct default buckets so the per-bucket counts are unambiguous.
TEST_F(docaNixlExporterTest, XferTimeHistogramRecordsObservations) {
    constexpr char agentName[] = "nixl_doca_histogram_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    constexpr std::array<uint64_t, 4> values{5000, 30000, 200000, 700000}; // sum 935 us
    for (const uint64_t v : values) {
        ASSERT_EQ(exporter.exportEvent(
                      nixlTelemetryEvent(nixl_telemetry_event_type_t::AGENT_XFER_TIME, v)),
                  NIXL_SUCCESS);
    }
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics =
        scrapeUntilValue(port_, "agent_xfer_time_us_count", 4.0, std::chrono::seconds(12), labels);

    EXPECT_EQ(metrics.latestValue("agent_xfer_time_us_count", labels), std::optional<double>(4.0))
        << "histogram _count must equal the number of observations";
    EXPECT_EQ(metrics.latestValue("agent_xfer_time_us_sum", labels), std::optional<double>(935.0))
        << "histogram _sum must equal the sum of observations";

    // Build le(double) -> cumulative count from the bucket series for this agent
    // so the assertions do not depend on the exact `le` string formatting.
    std::map<double, double> buckets;
    for (const auto &[id, samples] : metrics.series()) {
        if (id.name != "agent_xfer_time_us_bucket") {
            continue;
        }
        const auto agent = id.labels.find("agent_name");
        const auto le = id.labels.find("le");
        if (agent == id.labels.end() || agent->second != agentName || le == id.labels.end() ||
            samples.empty()) {
            continue;
        }
        try {
            size_t pos = 0;
            const double boundary = std::stod(le->second, &pos);
            if (pos == le->second.size()) {
                buckets[boundary] = samples.back().value;
            }
        }
        catch (const std::exception &) {
        }
    }

    // 5<=10 (1); +30<=100 (2); +200<=250 (3); +700<=1000 (4).
    EXPECT_EQ(buckets[10.0], 1.0);
    EXPECT_EQ(buckets[100.0], 2.0);
    EXPECT_EQ(buckets[250.0], 3.0);
    EXPECT_EQ(buckets[1000.0], 4.0);
}

TEST_F(docaNixlExporterTest, DurationGaugeFractionalAndCounterCarriesSubUsRemainder) {
    constexpr char agent_name[] = "nixl_doca_subus_carry_test";
    const nixlTelemetryExporterInitParams params{agent_name, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const nixl::metrics_test::labelSet labels{{"agent_name", agent_name}};
    constexpr auto post_time = nixl_telemetry_event_type_t::AGENT_XFER_POST_TIME;

    // Phase 1: two 375 ns events (750 ns total) leave a 750 ns remainder; counter
    // stays 0 while gauge and histogram preserve exact fractional microseconds.
    ASSERT_EQ(exporter.exportEvent(nixlTelemetryEvent(post_time, 375)), NIXL_SUCCESS);
    ASSERT_EQ(exporter.exportEvent(nixlTelemetryEvent(post_time, 375)), NIXL_SUCCESS);
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto phase1 = scrapeUntilValue(
        port_, "agent_xfer_post_time_us_count", 2.0, std::chrono::seconds(12), labels);
    EXPECT_EQ(phase1.latestValue("agent_xfer_post_time_total", labels), std::optional<double>(0.0));
    EXPECT_EQ(phase1.latestValue("agent_xfer_post_time", labels), std::optional<double>(0.375));
    EXPECT_EQ(phase1.latestValue("agent_xfer_post_time_us_sum", labels),
              std::optional<double>(0.75));
    EXPECT_EQ(phase1.latestValue("agent_xfer_post_time_us_count", labels),
              std::optional<double>(2.0));

    // Phase 2: 1250 ns + carried 750 ns = 2000 ns -> counter advances to 2
    // (would be 1 if the remainder had been discarded across flush()).
    ASSERT_EQ(exporter.exportEvent(nixlTelemetryEvent(post_time, 1250)), NIXL_SUCCESS);
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto phase2 = scrapeUntilValue(
        port_, "agent_xfer_post_time_us_count", 3.0, std::chrono::seconds(12), labels);
    EXPECT_EQ(phase2.latestValue("agent_xfer_post_time_total", labels), std::optional<double>(2.0));
    EXPECT_EQ(phase2.latestValue("agent_xfer_post_time", labels), std::optional<double>(1.25));
    EXPECT_EQ(phase2.latestValue("agent_xfer_post_time_us_sum", labels),
              std::optional<double>(2.0));
    EXPECT_EQ(phase2.latestValue("agent_xfer_post_time_us_count", labels),
              std::optional<double>(3.0));
}

// IPC->DTS backend (NIX-1599 part 1): with NIXL_TELEMETRY_DOCA_BACKENDS=ipc and no
// DTS reachable at the sockets dir, the exporter must construct, accept events, and
// flush without throwing -- IPC failure degrades to a WARN, never a crash (the same
// graceful stance as the scrape-endpoint bind failure). End-to-end aggregation
// through a live DTS is deferred to NIX-1600.
TEST_F(docaNixlExporterTest, IpcBackendDegradesGracefullyWithoutDts) {
    ASSERT_EQ(::setenv(docaBackendsVar, "ipc", 1), 0);
    ASSERT_EQ(::setenv(docaIpcSocketsDirVar, absentDtsSocketsDir, 1), 0);

    constexpr char agentName[] = "nixl_doca_ipc_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};

    ASSERT_NO_THROW({
        nixlTelemetryDocaExporter exporter(params);
        EXPECT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, 1024}),
                  NIXL_SUCCESS);
        EXPECT_EQ(exporter.flush(), NIXL_SUCCESS);

        EXPECT_TRUE(loopbackConnection::httpGet(port_, "/metrics").empty())
            << "ipc-only backend must not serve a Prometheus scrape endpoint on port " << port_;
    });
}

// An unrecognized backend token is a hard error (a likely config typo) rather
// than silently degrading to a value the user did not intend.
TEST_F(docaNixlExporterTest, UnknownBackendIsRejected) {
    ASSERT_EQ(::setenv(docaBackendsVar, "scrape,bogus", 1), 0);

    const nixlTelemetryExporterInitParams params{"nixl_doca_bad_backend_test", 4096};
    EXPECT_THROW(nixlTelemetryDocaExporter exporter(params), std::runtime_error);
}

// Multiple backends can be enabled at once. With "scrape,ipc" and no DTS, the scrape
// endpoint must still serve metrics (the enabled scrape backend is independent of the
// failed ipc one, which only WARNs) -- proving backends compose rather than being a
// single mutually-exclusive choice.
TEST_F(docaNixlExporterTest, MultipleBackendsScrapeServesWhenIpcHasNoDts) {
    ASSERT_EQ(::setenv(docaBackendsVar, "scrape,ipc", 1), 0);
    ASSERT_EQ(::setenv(docaIpcSocketsDirVar, absentDtsSocketsDir, 1), 0);

    constexpr char agentName[] = "nixl_doca_multi_backend_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const std::string metric =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_TX_BYTES)
            .counterName;
    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, 909}),
              NIXL_SUCCESS);
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics = scrapeUntilValue(port_, metric, 909.0, std::chrono::seconds(12), labels);
    EXPECT_EQ(metrics.latestValue(metric, labels), std::optional<double>(909.0))
        << "scrape must still serve metrics when ipc is also enabled but has no DTS";
}

TEST_F(docaNixlExporterTest, SourceIdentityDefaultsToHostNameAndNixl) {
    const nixlTelemetryExporterInitParams params{"nixl_doca_source_default_test", 4096};
    nixlTelemetryDocaExporter exporter(params);

    EXPECT_EQ(exporter.sourceId(), nixl::getHostname().value_or("unknown"));
    EXPECT_EQ(exporter.sourceTag(), "nixl");
}

TEST_F(docaNixlExporterTest, SourceIdentityReadsEnvironment) {
    ASSERT_EQ(::setenv(docaSourceIdVar, "node-7.cluster_a-rank3", 1), 0);
    ASSERT_EQ(::setenv(docaSourceTagVar, "nixl_custom", 1), 0);

    constexpr char agentName[] = "nixl_doca_source_env_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    EXPECT_EQ(exporter.sourceId(), "node-7.cluster_a-rank3");
    EXPECT_EQ(exporter.sourceTag(), "nixl_custom");

    const std::string metric =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_TX_BYTES)
            .counterName;
    const nixl::metrics_test::labelSet labels{
        {"agent_name", agentName}, {"hostname", nixl::getHostname().value_or("unknown")}};

    ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, 321}),
              NIXL_SUCCESS);
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics = scrapeUntilValue(port_, metric, 321.0, std::chrono::seconds(12), labels);
    EXPECT_EQ(metrics.latestValue(metric, labels), std::optional<double>(321.0));
}

TEST_F(docaNixlExporterTest, SourceIdentityKeepsEmptyValues) {
    ASSERT_EQ(::setenv(docaSourceIdVar, "", 1), 0);
    ASSERT_EQ(::setenv(docaSourceTagVar, "", 1), 0);

    const nixlTelemetryExporterInitParams params{"nixl_doca_source_empty_test", 4096};
    nixlTelemetryDocaExporter exporter(params);

    EXPECT_EQ(exporter.sourceId(), "");
    EXPECT_EQ(exporter.sourceTag(), "");
}

TEST_F(docaNixlExporterTest, SourceIdentityRejectsSlash) {
    const nixlTelemetryExporterInitParams params{"nixl_doca_source_slash_test", 4096};

    ASSERT_EQ(::setenv(docaSourceIdVar, "rack1/node7", 1), 0);
    EXPECT_THROW(nixlTelemetryDocaExporter exporter(params), std::runtime_error);

    ASSERT_EQ(::unsetenv(docaSourceIdVar), 0);
    ASSERT_EQ(::setenv(docaSourceTagVar, "nixl/custom", 1), 0);
    EXPECT_THROW(nixlTelemetryDocaExporter exporter(params), std::runtime_error);
}

TEST_F(docaNixlExporterTest, SourceIdentityAcceptsLongId) {
    const std::string longId(253, 'n');
    ASSERT_EQ(::setenv(docaSourceIdVar, longId.c_str(), 1), 0);

    const nixlTelemetryExporterInitParams params{"nixl_doca_source_long_test", 4096};
    nixlTelemetryDocaExporter exporter(params);

    EXPECT_EQ(exporter.sourceId(), longId);
}

TEST_F(docaNixlExporterTest, SourceIdentityFirstAgentWins) {
    ASSERT_EQ(::setenv(docaSourceIdVar, "first_source", 1), 0);
    ASSERT_EQ(::setenv(docaSourceTagVar, "first_tag", 1), 0);
    nixlTelemetryDocaExporter first(
        nixlTelemetryExporterInitParams{"nixl_doca_source_first", 4096});

    ASSERT_EQ(::setenv(docaSourceIdVar, "second_source", 1), 0);
    ASSERT_EQ(::setenv(docaSourceTagVar, "second_tag", 1), 0);
    nixlTelemetryDocaExporter second(
        nixlTelemetryExporterInitParams{"nixl_doca_source_second", 4096});

    EXPECT_EQ(first.sourceId(), "first_source");
    EXPECT_EQ(first.sourceTag(), "first_tag");
    EXPECT_EQ(second.sourceId(), "first_source");
    EXPECT_EQ(second.sourceTag(), "first_tag");
}

// Opt-in end-to-end against a LIVE DTS (NIX-1599/NIX-1600). DISABLED_ so it never
// runs in normal CI; it needs a running DOCA Telemetry Service with IPC enabled and
// a Prometheus endpoint. Point it at the DTS ipc-sockets-dir and prometheus port,
// then run:
//   NIXL_DTS_IPC_SOCKETS_DIR=/dev/shm/nixl_dts/ipc_sockets NIXL_DTS_PROM_PORT=9100
//   doca_nixl_test --gtest_also_run_disabled_tests --gtest_filter='*IpcDeliversToLiveDts'
// Pushes over IPC, then scrapes the DTS endpoint and asserts our unified series
// surfaces there with the exact pushed total.
TEST_F(docaNixlExporterTest, DISABLED_IpcDeliversToLiveDts) {
    const char *const socketsDir = ::getenv("NIXL_DTS_IPC_SOCKETS_DIR");
    ASSERT_NE(socketsDir, nullptr)
        << "set NIXL_DTS_IPC_SOCKETS_DIR to the running DTS ipc-sockets-dir";
    const char *const portEnv = ::getenv("NIXL_DTS_PROM_PORT");
    const uint16_t promPort = portEnv ? static_cast<uint16_t>(std::stoi(portEnv)) : 9100;

    ASSERT_EQ(::setenv(docaBackendsVar, "ipc", 1), 0);
    ASSERT_EQ(::setenv(docaIpcSocketsDirVar, socketsDir, 1), 0);

    constexpr char agentName[] = "nixl_doca_ipc_e2e";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const std::string metric =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_TX_BYTES)
            .counterName;
    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    constexpr std::array<uint64_t, 3> deltas{1000, 2000, 4000};
    uint64_t expected_total = 0;
    for (const uint64_t delta : deltas) {
        ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, delta}),
                  NIXL_SUCCESS);
        expected_total += delta;
    }
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics = scrapeUntilValue(
        promPort, metric, static_cast<double>(expected_total), std::chrono::seconds(30), labels);
    EXPECT_EQ(metrics.latestValue(metric, labels), std::optional<double>(expected_total))
        << metric << "{agent_name=" << agentName << "} not served by DTS at :" << promPort
        << " -- IPC delivery or DTS Prometheus re-export failed";
}

// All samples exported inside one withBatch scope must carry a single shared
// timestamp, even when wall-clock time advances between events.
// The events are spaced apart by more than DOCA's millisecond exposition
// resolution, so per-event clock reads (the pre-batch behavior) would stamp them
// with different timestamps; a shared batch timestamp keeps them identical.
// Histogram series are timestamped at flush (not per observe), so they are
// excluded.
TEST_F(docaNixlExporterTest, BatchSharesOneTimestampAcrossEvents) {
    constexpr char agentName[] = "nixl_doca_batch_ts_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    constexpr std::array<nixl_telemetry_event_type_t, 4> types{
        nixl_telemetry_event_type_t::AGENT_TX_BYTES,
        nixl_telemetry_event_type_t::AGENT_RX_BYTES,
        nixl_telemetry_event_type_t::AGENT_MEMORY_REGISTERED,
        nixl_telemetry_event_type_t::AGENT_ERR_INVALID_PARAM,
    };
    exporter.withBatch([&] {
        for (const auto type : types) {
            EXPECT_EQ(exporter.exportEvent(nixlTelemetryEvent(type, 100)), NIXL_SUCCESS);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const nixl::metrics_test::labelSet errLabels{{"agent_name", agentName},
                                                 {"status", "invalid_param"}};
    const auto metrics =
        scrapeUntilValue(port_, "agent_errors_total", 100.0, std::chrono::seconds(12), errLabels);

    const auto endsWith = [](const std::string &s, const std::string &suffix) {
        return s.size() >= suffix.size() &&
            s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    };

    std::optional<uint64_t> shared;
    size_t counted = 0;
    for (const auto &[id, seriesSamples] : metrics.series()) {
        const auto agent = id.labels.find("agent_name");
        if (agent == id.labels.end() || agent->second != agentName || seriesSamples.empty()) {
            continue;
        }
        if (endsWith(id.name, "_bucket") || endsWith(id.name, "_sum") ||
            endsWith(id.name, "_count")) {
            continue;
        }
        const std::optional<uint64_t> ts = seriesSamples.back().timestamp;
        ASSERT_TRUE(ts.has_value()) << id.name << " must carry a timestamp in the exposition";
        if (!shared.has_value()) {
            shared = ts;
        }
        EXPECT_EQ(*ts, *shared) << id.name << " must share the single batch timestamp";
        ++counted;
    }
    EXPECT_GE(counted, 2u) << "expected several non-histogram series produced within the batch";
}

// Without a surrounding withBatch each exportEvent stamps its samples with a
// fresh clock read: two events spaced past DOCA's millisecond exposition
// resolution must land on distinct timestamps (the counterpart to the shared
// batch timestamp above), and their exposed values must be correct.
TEST_F(docaNixlExporterTest, StandaloneExportStampsEachEventFreshly) {
    constexpr char agentName[] = "nixl_doca_standalone_ts_test";
    const nixlTelemetryExporterInitParams params{agentName, 4096};
    nixlTelemetryDocaExporter exporter(params);

    const std::string txCounter =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_TX_BYTES)
            .counterName;
    const std::string rxCounter =
        nixlEnumStrings::telemetryMetricDescriptor(nixl_telemetry_event_type_t::AGENT_RX_BYTES)
            .counterName;
    const nixl::metrics_test::labelSet labels{{"agent_name", agentName}};

    ASSERT_EQ(
        exporter.exportEvent(nixlTelemetryEvent(nixl_telemetry_event_type_t::AGENT_TX_BYTES, 42)),
        NIXL_SUCCESS);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_EQ(
        exporter.exportEvent(nixlTelemetryEvent(nixl_telemetry_event_type_t::AGENT_RX_BYTES, 7)),
        NIXL_SUCCESS);
    ASSERT_EQ(exporter.flush(), NIXL_SUCCESS);

    const auto metrics = scrapeUntilValue(port_, rxCounter, 7.0, std::chrono::seconds(12), labels);
    EXPECT_EQ(metrics.latestValue(txCounter, labels), std::optional<double>(42.0));
    EXPECT_EQ(metrics.latestValue(rxCounter, labels), std::optional<double>(7.0));

    const auto seriesTimestamp = [&metrics](const std::string &name,
                                            const nixl::metrics_test::labelSet &where) {
        std::optional<uint64_t> ts;
        for (const auto &[id, seriesSamples] : metrics.series()) {
            if (id.name != name || seriesSamples.empty()) {
                continue;
            }
            const auto agent = id.labels.find("agent_name");
            if (agent != id.labels.end() && agent->second == where.at("agent_name")) {
                ts = seriesSamples.back().timestamp;
            }
        }
        return ts;
    };

    const std::optional<uint64_t> txTs = seriesTimestamp(txCounter, labels);
    const std::optional<uint64_t> rxTs = seriesTimestamp(rxCounter, labels);
    ASSERT_TRUE(txTs.has_value() && rxTs.has_value());
    EXPECT_NE(*txTs, *rxTs) << "standalone events spaced apart must get independent timestamps";
}

int
main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
