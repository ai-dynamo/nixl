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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <absl/log/globals.h>
#include <absl/log/log_entry.h>
#include <absl/log/log_sink.h>
#include <absl/log/log_sink_registry.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "buffer_exporter.h"
#include "common.h"
#include "common/cyclic_buffer.h"
#include "common/nixl_log.h"
#include "histogram_buckets.h"
#include "mocks/gmock_engine.h"
#include "nixl.h"
#include "nop_exporter.h"
#include "plugin_manager.h"
#include "telemetry.h"
#include "telemetry/telemetry_exporter.h"
#include "telemetry_event.h"

namespace gtest::cpu_suite {
namespace {

    namespace fs = std::filesystem;

    constexpr auto poll_timeout = std::chrono::seconds(5);
    constexpr uint64_t sentinel_value = 0xCAFEBABE12345678ULL;
    constexpr const char *telemetry_enable_var = "NIXL_TELEMETRY_ENABLE";

    /**
     * @brief RAII unique temporary directory created via mkdtemp() and recursively
     *        removed on destruction.
     */
    class scopedTempDir {
    public:
        explicit scopedTempDir(std::string_view prefix = "nixl_cpu_suite_telem_") {
            std::string tmpl =
                (fs::temp_directory_path() / (std::string(prefix) + "XXXXXX")).string();
            char *created = ::mkdtemp(tmpl.data());
            if (created == nullptr) {
                throw std::runtime_error("mkdtemp failed: " + nixl_strerror(errno));
            }
            path_ = created;
        }

        ~scopedTempDir() {
            std::error_code ec;
            fs::remove_all(path_, ec);
        }

        scopedTempDir(const scopedTempDir &) = delete;
        scopedTempDir &
        operator=(const scopedTempDir &) = delete;

        [[nodiscard]] const fs::path &
        path() const noexcept {
            return path_;
        }

    private:
        fs::path path_;
    };

    /**
     * @brief Base fixture that isolates tests from ambient metadata, telemetry,
     *        and tracing environment variables.
     */
    class isolatedTelemetryEnvTest : public testing::Test {
    protected:
        void
        SetUp() override {
            env_.unsetVar("NIXL_ETCD_ENDPOINTS");
            env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
            env_.unsetVar(telemetry_enable_var);
            env_.unsetVar(telemetryExporterVar);
            env_.unsetVar(telemetryDirVar);
            env_.unsetVar(TELEMETRY_ENABLED_METRICS_VAR);
            env_.unsetVar(TELEMETRY_BUFFER_SIZE_VAR);
            env_.unsetVar(TELEMETRY_RUN_INTERVAL_VAR);
            env_.unsetVar(nixl::telemetry::histogramBucketsUsVar);
            env_.addVar("NIXL_TRACE_BACKENDS", "");
        }

        ScopedEnv env_;
    };

    /**
     * @brief Poll a cyclic ring buffer using std::this_thread::yield() (zero fixed
     *        sleeps) until the specified sentinel event arrives or poll_timeout
     *        expires. Returns all events received strictly before the sentinel.
     */
    [[nodiscard]] bool
    collectEventsUntilSentinel(sharedRingBuffer<nixlTelemetryEvent> &reader,
                               nixl_telemetry_event_type_t sentinel_type,
                               uint64_t expected_sentinel_value,
                               std::vector<nixlTelemetryEvent> &out_events) {
        const auto deadline = std::chrono::steady_clock::now() + poll_timeout;
        nixlTelemetryEvent ev{};
        while (std::chrono::steady_clock::now() < deadline) {
            while (reader.pop(ev)) {
                if ((ev.eventType_ == sentinel_type) && (ev.value_ == expected_sentinel_value)) {
                    return true;
                }
                out_events.push_back(ev);
            }
            std::this_thread::yield();
        }
        return false;
    }

    /**
     * @brief Captures log records delivered through Abseil's LogSink registry.
     */
    class capturingLogSink final : public absl::LogSink {
    public:
        struct record {
            absl::LogSeverity severity;
            std::string message;
        };

        capturingLogSink() {
            absl::AddLogSink(this);
        }

        ~capturingLogSink() override {
            absl::RemoveLogSink(this);
        }

        capturingLogSink(const capturingLogSink &) = delete;
        capturingLogSink &
        operator=(const capturingLogSink &) = delete;

        void
        Send(const absl::LogEntry &entry) override {
            const std::lock_guard lock(mutex_);
            records_.push_back({entry.log_severity(), std::string(entry.text_message())});
        }

        [[nodiscard]] bool
        contains(std::string_view needle) const {
            const std::lock_guard lock(mutex_);
            for (const auto &rec : records_) {
                if (rec.message.find(needle) != std::string::npos) {
                    return true;
                }
            }
            return false;
        }

    private:
        mutable std::mutex mutex_;
        std::vector<record> records_;
    };

    /**
     * @brief RAII guard that saves and restores Abseil minimum log severity and
     *        global VLOG level without touching any global file log sink.
     */
    class logStateGuard {
    public:
        logStateGuard()
            : savedMinLevel_(absl::MinLogLevel()),
              savedVlogLevel_(absl::SetVLogLevel("*", 0)) {
            absl::SetVLogLevel("*", savedVlogLevel_);
        }

        ~logStateGuard() {
            absl::SetMinLogLevel(savedMinLevel_);
            absl::SetVLogLevel("*", savedVlogLevel_);
        }

        logStateGuard(const logStateGuard &) = delete;
        logStateGuard &
        operator=(const logStateGuard &) = delete;

    private:
        absl::LogSeverityAtLeast savedMinLevel_;
        int savedVlogLevel_;
    };

    /**
     * @brief Helper owning a mock backend engine and nixlAgent in safe teardown order.
     */
    class mockTelemetryAgent {
    public:
        mockTelemetryAgent(const std::string &name, const nixlAgentConfig &cfg)
            : agent_(std::make_unique<nixlAgent>(name, cfg)) {}

        ~mockTelemetryAgent() {
            agent_.reset();
        }

        mockTelemetryAgent(const mockTelemetryAgent &) = delete;
        mockTelemetryAgent &
        operator=(const mockTelemetryAgent &) = delete;

        [[nodiscard]] nixlAgent &
        agent() noexcept {
            return *agent_;
        }

        [[nodiscard]] nixl_status_t
        createMockBackend(nixlBackendH *&backend) {
            nixl_b_params_t params;
            engine_.SetToParams(params);
            return agent_->createBackend(GetMockBackendName(), params, backend);
        }

    private:
        testing::NiceMock<mocks::GMockBackendEngine> engine_;
        std::unique_ptr<nixlAgent> agent_;
    };

} // namespace

// -----------------------------------------------------------------------------
// 1. NOP Telemetry Exporter
// -----------------------------------------------------------------------------

class nopTelemetryExporterTest : public isolatedTelemetryEnvTest {};

TEST_F(nopTelemetryExporterTest, DirectExporterAcceptsAllEventTypesAndBatches) {
    const nixlTelemetryExporterInitParams params{"nop_direct_agent", 64};
    nixlTelemetryNopExporter exporter(params);

    EXPECT_EQ(exporter.getMaxEventsBuffered(), 64u);

    for (const auto type : telemetry_metric_event_types) {
        EXPECT_EQ(exporter.exportEvent({type, 42}), NIXL_SUCCESS);
    }
    for (const auto type : telemetry_error_event_types) {
        EXPECT_EQ(exporter.exportEvent({type, 1}), NIXL_SUCCESS);
    }

    bool batch_ran = false;
    exporter.withBatch([&] {
        batch_ran = true;
        EXPECT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, 1024}),
                  NIXL_SUCCESS);
    });
    EXPECT_TRUE(batch_ran);
}

TEST_F(nopTelemetryExporterTest, StaticPluginRegistrationAndCaseSensitivity) {
    auto &pm = nixlPluginManager::getInstance();
    const auto nop_handle = pm.loadTelemetryPlugin("NOP");
    ASSERT_NE(nop_handle, nullptr);
    EXPECT_STREQ(nop_handle->getName(), "nop");

    const nixlTelemetryExporterInitParams params{"nop_plugin_agent", 32};
    auto exporter = nop_handle->createExporter(params);
    ASSERT_NE(exporter, nullptr);
    EXPECT_EQ(exporter->exportEvent({nixl_telemetry_event_type_t::AGENT_RX_BYTES, 512}),
              NIXL_SUCCESS);

    // Static plugin keys are case-sensitive: "NOP" is registered, lowercase "nop" is not.
    const LogIgnoreGuard ignore_missing("Plugin file does not exist");
    env_.addVar(telemetryExporterVar, "nop");
    EXPECT_THROW((void)nixlTelemetry::create("case_sensitive_agent"), std::runtime_error);
}

TEST_F(nopTelemetryExporterTest, EnvNopExporterTakesPrecedenceOverDirAndWritesNoFiles) {
    const scopedTempDir temp_dir;
    env_.addVar(telemetryDirVar, temp_dir.path().string());
    env_.addVar(telemetryExporterVar, "NOP");

    {
        auto telemetry = nixlTelemetry::create("nop_env_agent");
        ASSERT_NE(telemetry, nullptr);

        telemetry->updateTxBytes(1024);
        telemetry->updateRxBytes(2048);
        telemetry->updateTxRequestsNum(1);
        telemetry->updateRxRequestsNum(1);
        telemetry->updateErrorCount(NIXL_ERR_BACKEND);
        telemetry->updateMemoryRegistered(4096);
        telemetry->updateMemoryDeregistered(4096);
        telemetry->updateTracePhasesDropped(2);
        telemetry->addXferStats(
            std::chrono::microseconds(25), true, 1024, std::chrono::microseconds(5));
    }

    EXPECT_TRUE(fs::is_empty(temp_dir.path()));
}

TEST_F(nopTelemetryExporterTest, AgentWithNopExporterSupportsGetXferTelemetryWithoutFiles) {
    const scopedTempDir temp_dir;
    env_.addVar(telemetry_enable_var, "y");
    env_.addVar(telemetryExporterVar, "NOP");
    env_.addVar(telemetryDirVar, temp_dir.path().string());

    mockTelemetryAgent ctx("nop_xfer_agent", nixlAgentConfig{});
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(ctx.createMockBackend(backend), NIXL_SUCCESS);
    ASSERT_NE(backend, nullptr);

    std::vector<char> buf(512, 'a');
    const nixlBasicDesc basic(reinterpret_cast<uintptr_t>(buf.data()), buf.size(), 0);
    nixl_reg_dlist_t reg_dlist(DRAM_SEG);
    reg_dlist.addDesc(nixlBlobDesc(basic, ""));
    nixl_xfer_dlist_t xfer_dlist(DRAM_SEG);
    xfer_dlist.addDesc(basic);

    nixl_opt_args_t opt_args;
    opt_args.backends.push_back(backend);
    ASSERT_EQ(ctx.agent().registerMem(reg_dlist, &opt_args), NIXL_SUCCESS);

    nixlXferReqH *req = nullptr;
    ASSERT_EQ(ctx.agent().createXferReq(
                  NIXL_WRITE, xfer_dlist, xfer_dlist, "nop_xfer_agent", req, &opt_args),
              NIXL_SUCCESS);
    ASSERT_EQ(ctx.agent().postXferReq(req), NIXL_SUCCESS);

    nixl_xfer_telem_t telem{};
    EXPECT_EQ(ctx.agent().getXferTelemetry(req, telem), NIXL_SUCCESS);
    EXPECT_EQ(telem.totalBytes, buf.size());

    ASSERT_EQ(ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
    ASSERT_EQ(ctx.agent().deregisterMem(reg_dlist, &opt_args), NIXL_SUCCESS);

    EXPECT_TRUE(fs::is_empty(temp_dir.path()));
}

TEST_F(nopTelemetryExporterTest, CaptureTelemetryConfigUsesNopFallbackAndRespectsEnvDisable) {
    // Unset NIXL_TELEMETRY_ENABLE + unset NIXL_TELEMETRY_DIR + captureTelemetry=true -> NOP active.
    {
        nixlAgentConfig cfg;
        cfg.captureTelemetry = true;
        mockTelemetryAgent ctx("capture_on_agent", cfg);
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(ctx.createMockBackend(backend), NIXL_SUCCESS);

        std::vector<char> buf(128, 'b');
        const nixlBasicDesc basic(reinterpret_cast<uintptr_t>(buf.data()), buf.size(), 0);
        nixl_reg_dlist_t reg_dlist(DRAM_SEG);
        reg_dlist.addDesc(nixlBlobDesc(basic, ""));
        nixl_xfer_dlist_t xfer_dlist(DRAM_SEG);
        xfer_dlist.addDesc(basic);

        nixl_opt_args_t opt_args;
        opt_args.backends.push_back(backend);
        ASSERT_EQ(ctx.agent().registerMem(reg_dlist, &opt_args), NIXL_SUCCESS);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(ctx.agent().createXferReq(
                      NIXL_WRITE, xfer_dlist, xfer_dlist, "capture_on_agent", req, &opt_args),
                  NIXL_SUCCESS);
        ASSERT_EQ(ctx.agent().postXferReq(req), NIXL_SUCCESS);

        nixl_xfer_telem_t telem{};
        EXPECT_EQ(ctx.agent().getXferTelemetry(req, telem), NIXL_SUCCESS);
        EXPECT_EQ(telem.totalBytes, buf.size());

        ASSERT_EQ(ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
        ASSERT_EQ(ctx.agent().deregisterMem(reg_dlist, &opt_args), NIXL_SUCCESS);
    }

    // Explicit NIXL_TELEMETRY_ENABLE=n overrides captureTelemetry=true.
    {
        const LogIgnoreGuard ignore_disabled("NIXL telemetry is disabled");
        const LogIgnoreGuard ignore_no_telem("cannot return values when telemetry is not enabled");
        const LogMessageCounter disabled_counter(
            "NIXL telemetry is disabled; ignoring telemetry requested through agent config");
        env_.addVar(telemetry_enable_var, "n");

        nixlAgentConfig cfg;
        cfg.captureTelemetry = true;
        mockTelemetryAgent ctx("capture_overridden_agent", cfg);
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(ctx.createMockBackend(backend), NIXL_SUCCESS);

        std::vector<char> buf(128, 'c');
        const nixlBasicDesc basic(reinterpret_cast<uintptr_t>(buf.data()), buf.size(), 0);
        nixl_reg_dlist_t reg_dlist(DRAM_SEG);
        reg_dlist.addDesc(nixlBlobDesc(basic, ""));
        nixl_xfer_dlist_t xfer_dlist(DRAM_SEG);
        xfer_dlist.addDesc(basic);

        nixl_opt_args_t opt_args;
        opt_args.backends.push_back(backend);
        ASSERT_EQ(ctx.agent().registerMem(reg_dlist, &opt_args), NIXL_SUCCESS);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            ctx.agent().createXferReq(
                NIXL_WRITE, xfer_dlist, xfer_dlist, "capture_overridden_agent", req, &opt_args),
            NIXL_SUCCESS);
        ASSERT_EQ(ctx.agent().postXferReq(req), NIXL_SUCCESS);

        nixl_xfer_telem_t telem{};
        EXPECT_EQ(ctx.agent().getXferTelemetry(req, telem), NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(disabled_counter.count(), 1u);

        ASSERT_EQ(ctx.agent().releaseXferReq(req), NIXL_SUCCESS);
        ASSERT_EQ(ctx.agent().deregisterMem(reg_dlist, &opt_args), NIXL_SUCCESS);
    }
}

// -----------------------------------------------------------------------------
// 2. NIXL_TELEMETRY_ENABLED_METRICS Glob Filtering
// -----------------------------------------------------------------------------

class telemetryMetricFilterTest : public isolatedTelemetryEnvTest {};

TEST_F(telemetryMetricFilterTest, ExactMultiMetricAllowlistFiltersUnlistedEvents) {
    const scopedTempDir temp_dir;
    env_.addVar(telemetryDirVar, temp_dir.path().string());
    env_.addVar(TELEMETRY_RUN_INTERVAL_VAR, "1");
    env_.addVar(TELEMETRY_ENABLED_METRICS_VAR,
                " agent_tx_bytes , agent_rx_requests_num , agent_memory_deregistered ");

    const std::string agent = "filter_exact";
    nixlTelemetry telemetry(agent, "BUFFER");
    sharedRingBuffer<nixlTelemetryEvent> reader(
        (temp_dir.path() / agent).string(), false, TELEMETRY_VERSION);

    telemetry.updateTxBytes(111); // allowed
    telemetry.updateRxBytes(222); // filtered
    telemetry.updateTxRequestsNum(3); // filtered
    telemetry.updateRxRequestsNum(4); // allowed
    telemetry.updateMemoryRegistered(555); // filtered
    telemetry.updateErrorCount(NIXL_ERR_BACKEND); // filtered
    telemetry.updateMemoryDeregistered(sentinel_value); // allowed sentinel

    std::vector<nixlTelemetryEvent> events;
    ASSERT_TRUE(collectEventsUntilSentinel(
        reader, nixl_telemetry_event_type_t::AGENT_MEMORY_DEREGISTERED, sentinel_value, events));

    ASSERT_EQ(events.size(), 2u);
    EXPECT_EQ(events[0].eventType_, nixl_telemetry_event_type_t::AGENT_TX_BYTES);
    EXPECT_EQ(events[0].value_, 111u);
    EXPECT_EQ(events[1].eventType_, nixl_telemetry_event_type_t::AGENT_RX_REQUESTS_NUM);
    EXPECT_EQ(events[1].value_, 4u);
}

TEST_F(telemetryMetricFilterTest, SubstringGlobXferFiltersAddXferStatsBatch) {
    const scopedTempDir temp_dir;
    env_.addVar(telemetryDirVar, temp_dir.path().string());
    env_.addVar(TELEMETRY_RUN_INTERVAL_VAR, "1");
    env_.addVar(TELEMETRY_ENABLED_METRICS_VAR, "*xfer*,agent_memory_deregistered");

    const std::string agent = "filter_xfer_glob";
    nixlTelemetry telemetry(agent, "BUFFER");
    sharedRingBuffer<nixlTelemetryEvent> reader(
        (temp_dir.path() / agent).string(), false, TELEMETRY_VERSION);

    // addXferStats emits up to 4 events: post_time, xfer_time, bytes, requests_num.
    // With *xfer*, only post_time and xfer_time enter the staging queue.
    telemetry.addXferStats(
        std::chrono::microseconds(120), true, 4096, std::chrono::microseconds(15));
    telemetry.addXferStats(
        std::chrono::microseconds(80), false, 2048, std::chrono::microseconds(9));
    telemetry.updateTxBytes(999); // filtered
    telemetry.updateRxBytes(888); // filtered
    telemetry.updateErrorCount(NIXL_ERR_NOT_FOUND); // filtered
    telemetry.updateMemoryDeregistered(sentinel_value); // allowed sentinel

    std::vector<nixlTelemetryEvent> events;
    ASSERT_TRUE(collectEventsUntilSentinel(
        reader, nixl_telemetry_event_type_t::AGENT_MEMORY_DEREGISTERED, sentinel_value, events));

    ASSERT_EQ(events.size(), 4u);
    EXPECT_EQ(events[0].eventType_, nixl_telemetry_event_type_t::AGENT_XFER_POST_TIME);
    EXPECT_EQ(events[0].value_, 15u);
    EXPECT_EQ(events[1].eventType_, nixl_telemetry_event_type_t::AGENT_XFER_TIME);
    EXPECT_EQ(events[1].value_, 120u);
    EXPECT_EQ(events[2].eventType_, nixl_telemetry_event_type_t::AGENT_XFER_POST_TIME);
    EXPECT_EQ(events[2].value_, 9u);
    EXPECT_EQ(events[3].eventType_, nixl_telemetry_event_type_t::AGENT_XFER_TIME);
    EXPECT_EQ(events[3].value_, 80u);
}

TEST_F(telemetryMetricFilterTest, WildcardQuestionMarkAndPrefixGlobsMatchExpectedMetrics) {
    const scopedTempDir temp_dir;
    env_.addVar(telemetryDirVar, temp_dir.path().string());
    env_.addVar(TELEMETRY_RUN_INTERVAL_VAR, "1");
    env_.addVar(TELEMETRY_ENABLED_METRICS_VAR, "agent_?x_bytes,agent_memory_*");

    const std::string agent = "filter_question_prefix";
    nixlTelemetry telemetry(agent, "BUFFER");
    sharedRingBuffer<nixlTelemetryEvent> reader(
        (temp_dir.path() / agent).string(), false, TELEMETRY_VERSION);

    telemetry.updateTxBytes(100); // matches agent_?x_bytes
    telemetry.updateRxBytes(200); // matches agent_?x_bytes
    telemetry.updateTxRequestsNum(1); // filtered
    telemetry.updateRxRequestsNum(2); // filtered
    telemetry.updateMemoryRegistered(4096); // matches agent_memory_*
    telemetry.updateErrorCount(NIXL_ERR_MISMATCH); // filtered
    telemetry.updateMemoryDeregistered(sentinel_value); // matches agent_memory_* (sentinel)

    std::vector<nixlTelemetryEvent> events;
    ASSERT_TRUE(collectEventsUntilSentinel(
        reader, nixl_telemetry_event_type_t::AGENT_MEMORY_DEREGISTERED, sentinel_value, events));

    ASSERT_EQ(events.size(), 3u);
    EXPECT_EQ(events[0].eventType_, nixl_telemetry_event_type_t::AGENT_TX_BYTES);
    EXPECT_EQ(events[0].value_, 100u);
    EXPECT_EQ(events[1].eventType_, nixl_telemetry_event_type_t::AGENT_RX_BYTES);
    EXPECT_EQ(events[1].value_, 200u);
    EXPECT_EQ(events[2].eventType_, nixl_telemetry_event_type_t::AGENT_MEMORY_REGISTERED);
    EXPECT_EQ(events[2].value_, 4096u);
}

TEST_F(telemetryMetricFilterTest, EmptyAndWhitespaceSpecsExportAllMetrics) {
    for (const char *spec : {"", "   ", " , ,  "}) {
        const scopedTempDir temp_dir;
        env_.addVar(telemetryDirVar, temp_dir.path().string());
        env_.addVar(TELEMETRY_RUN_INTERVAL_VAR, "1");
        env_.addVar(TELEMETRY_ENABLED_METRICS_VAR, spec);

        const std::string agent = "filter_empty_fallback";
        nixlTelemetry telemetry(agent, "BUFFER");
        sharedRingBuffer<nixlTelemetryEvent> reader(
            (temp_dir.path() / agent).string(), false, TELEMETRY_VERSION);

        telemetry.updateTxBytes(10);
        telemetry.updateRxBytes(20);
        telemetry.updateErrorCount(NIXL_ERR_CANCELED);
        telemetry.updateMemoryDeregistered(sentinel_value);

        std::vector<nixlTelemetryEvent> events;
        ASSERT_TRUE(collectEventsUntilSentinel(
            reader, nixl_telemetry_event_type_t::AGENT_MEMORY_DEREGISTERED, sentinel_value, events))
            << "spec='" << spec << "'";

        ASSERT_EQ(events.size(), 3u) << "spec='" << spec << "'";
        EXPECT_EQ(events[0].eventType_, nixl_telemetry_event_type_t::AGENT_TX_BYTES);
        EXPECT_EQ(events[1].eventType_, nixl_telemetry_event_type_t::AGENT_RX_BYTES);
        EXPECT_EQ(events[2].eventType_, nixl_telemetry_event_type_t::AGENT_ERR_CANCELED);

        env_.popVar();
        env_.popVar();
        env_.popVar();
    }
}

TEST_F(telemetryMetricFilterTest, MixedInvalidAndValidTokensWarnForInvalidAndExportValid) {
    const LogIgnoreGuard ignore_unmatched("no telemetry metric matches");
    const LogMessageCounter unmatched_counter("no telemetry metric matches");
    const scopedTempDir temp_dir;
    env_.addVar(telemetryDirVar, temp_dir.path().string());
    env_.addVar(TELEMETRY_RUN_INTERVAL_VAR, "1");
    env_.addVar(TELEMETRY_ENABLED_METRICS_VAR,
                "bogus_metric, agent_tx_bytes, unknown_prefix_*, agent_memory_deregistered");

    const std::string agent = "filter_mixed_invalid";
    nixlTelemetry telemetry(agent, "BUFFER");
    sharedRingBuffer<nixlTelemetryEvent> reader(
        (temp_dir.path() / agent).string(), false, TELEMETRY_VERSION);

    EXPECT_EQ(unmatched_counter.count(), 2u);

    telemetry.updateTxBytes(321); // allowed
    telemetry.updateRxBytes(654); // filtered
    telemetry.updateErrorCount(NIXL_ERR_NOT_ALLOWED); // filtered
    telemetry.updateMemoryDeregistered(sentinel_value); // allowed sentinel

    std::vector<nixlTelemetryEvent> events;
    ASSERT_TRUE(collectEventsUntilSentinel(
        reader, nixl_telemetry_event_type_t::AGENT_MEMORY_DEREGISTERED, sentinel_value, events));

    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].eventType_, nixl_telemetry_event_type_t::AGENT_TX_BYTES);
    EXPECT_EQ(events[0].value_, 321u);
}

TEST_F(telemetryMetricFilterTest, UnmatchedOnlyTokensWarnOncePerUniqueToken) {
    const LogIgnoreGuard ignore_unmatched("no telemetry metric matches");
    const LogMessageCounter unmatched_counter("no telemetry metric matches");
    env_.addVar(telemetryExporterVar, "NOP");
    env_.addVar(TELEMETRY_ENABLED_METRICS_VAR, "nope_one, nope_two, nope_one");

    auto telemetry = nixlTelemetry::create("filter_unmatched_only");
    ASSERT_NE(telemetry, nullptr);
    // splitStrippedSet deduplicates tokens, so two unique unmatched entries produce two warnings.
    EXPECT_EQ(unmatched_counter.count(), 2u);
}

// -----------------------------------------------------------------------------
// 3. Custom NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US Parsing & Resolution
// -----------------------------------------------------------------------------

class histogramBucketsExtraTest : public isolatedTelemetryEnvTest {};

TEST_F(histogramBucketsExtraTest, ParseValidListsIncludingSingleFractionalAndWhitespace) {
    EXPECT_EQ(nixl::telemetry::parseHistogramBucketsUs("42"), (std::vector<double>{42.0}));
    EXPECT_EQ(nixl::telemetry::parseHistogramBucketsUs("0.25, 1.5, 10, 100.75, 1e6"),
              (std::vector<double>{0.25, 1.5, 10.0, 100.75, 1000000.0}));
    EXPECT_EQ(nixl::telemetry::parseHistogramBucketsUs("  5 ,  15 ,  30  "),
              (std::vector<double>{5.0, 15.0, 30.0}));
}

TEST_F(histogramBucketsExtraTest, ParseRejectsDuplicatesUnsortedNonPositiveNonFiniteAndMalformed) {
    const std::array<const char *, 15> invalid_specs = {
        "",
        ",",
        "10,",
        ",10",
        "10,,20",
        "10,10,20", // duplicate
        "5,10,10", // trailing duplicate
        "20,10", // descending
        "1,5,3,10", // unsorted
        "0", // zero
        "-1,10", // negative
        "10,-20", // negative later
        "nan", // non-finite NaN
        "10,inf", // non-finite Inf
        "10us,20", // trailing non-numeric unit
    };

    for (const char *spec : invalid_specs) {
        EXPECT_TRUE(nixl::telemetry::parseHistogramBucketsUs(spec).empty())
            << "Expected empty result for spec='" << spec << "'";
    }
}

TEST_F(histogramBucketsExtraTest, DefaultBucketsAreStrictlyIncreasingAndPositive) {
    const auto &defaults = nixl::telemetry::defaultHistogramBucketsUs();
    ASSERT_FALSE(defaults.empty());
    EXPECT_GT(defaults.front(), 0.0);

    for (size_t i = 1; i < defaults.size(); ++i) {
        EXPECT_GT(defaults[i], defaults[i - 1]) << "at index " << i;
    }
}

TEST_F(histogramBucketsExtraTest, ResolveUsesDefaultsWhenUnsetOrEmptyAndThrowsOnInvalid) {
    // Unset -> defaults.
    EXPECT_EQ(nixl::telemetry::resolveHistogramBucketsUs(),
              nixl::telemetry::defaultHistogramBucketsUs());

    // Empty string -> defaults.
    env_.addVar(nixl::telemetry::histogramBucketsUsVar, "");
    EXPECT_EQ(nixl::telemetry::resolveHistogramBucketsUs(),
              nixl::telemetry::defaultHistogramBucketsUs());
    env_.popVar();

    // Valid custom override.
    env_.addVar(nixl::telemetry::histogramBucketsUsVar, "5, 50, 500, 5000");
    EXPECT_EQ(nixl::telemetry::resolveHistogramBucketsUs(),
              (std::vector<double>{5.0, 50.0, 500.0, 5000.0}));
    env_.popVar();

    // Invalid overrides must throw std::invalid_argument rather than silently falling back.
    for (const char *bad : {"10,10,20", "100,50", "-5,10", "10,inf", "abc", "10,,20"}) {
        env_.addVar(nixl::telemetry::histogramBucketsUsVar, bad);
        EXPECT_THROW((void)nixl::telemetry::resolveHistogramBucketsUs(), std::invalid_argument)
            << "Expected throw for bad='" << bad << "'";
        env_.popVar();
    }
}

// -----------------------------------------------------------------------------
// 4. Fast Deterministic Cyclic-Buffer Exporter / Reader (Zero Sleeps)
// -----------------------------------------------------------------------------

class cyclicBufferExporterTest : public isolatedTelemetryEnvTest {};

TEST_F(cyclicBufferExporterTest, ExportReadFieldsWraparoundFullBackpressureAndCleanup) {
    fs::path buffer_file;
    fs::path temp_dir_path;

    {
        const scopedTempDir temp_dir("nixl_cyclic_det_");
        temp_dir_path = temp_dir.path();
        env_.addVar(telemetryDirVar, temp_dir_path.string());

        constexpr size_t ring_capacity = 16; // usable SPSC slots = 15
        constexpr size_t usable_slots = ring_capacity - 1;
        const std::string agent = "det_ring_agent";
        buffer_file = temp_dir_path / agent;

        const nixlTelemetryExporterInitParams params{agent, ring_capacity};
        nixlTelemetryBufferExporter exporter(params);
        ASSERT_TRUE(fs::exists(buffer_file));

        sharedRingBuffer<nixlTelemetryEvent> reader(buffer_file.string(), false, TELEMETRY_VERSION);
        EXPECT_EQ(reader.version(), static_cast<uint32_t>(TELEMETRY_VERSION));
        EXPECT_EQ(reader.capacity(), ring_capacity);
        EXPECT_TRUE(reader.empty());
        EXPECT_FALSE(reader.full());
        EXPECT_EQ(reader.size(), 0u);

        // 1. Immediate round-trip of distinct event types and values (no sleep).
        const std::array<nixlTelemetryEvent, 6> sample_events = {{
            {nixl_telemetry_event_type_t::AGENT_TX_BYTES, 4096},
            {nixl_telemetry_event_type_t::AGENT_RX_BYTES, 8192},
            {nixl_telemetry_event_type_t::AGENT_XFER_POST_TIME, 12},
            {nixl_telemetry_event_type_t::AGENT_XFER_TIME, 250},
            {nixl_telemetry_event_type_t::AGENT_ERR_CANCELED, 1},
            {nixl_telemetry_event_type_t::AGENT_TRACE_PHASES_DROPPED, 3},
        }};

        for (const auto &ev : sample_events) {
            ASSERT_EQ(exporter.exportEvent(ev), NIXL_SUCCESS);
        }
        EXPECT_EQ(reader.size(), sample_events.size());
        EXPECT_FALSE(reader.empty());

        nixlTelemetryEvent out{};
        for (const auto &expected : sample_events) {
            ASSERT_TRUE(reader.pop(out));
            EXPECT_EQ(out.eventType_, expected.eventType_);
            EXPECT_EQ(out.value_, expected.value_);
        }
        EXPECT_TRUE(reader.empty());
        EXPECT_FALSE(reader.pop(out));

        // 2. Wraparound across >3 full laps of the 16-slot ring.
        uint64_t next_seq = 1;
        for (size_t round = 0; round < 8; ++round) {
            constexpr size_t batch_len = 7;
            for (size_t i = 0; i < batch_len; ++i) {
                const auto type = telemetry_metric_event_types[(next_seq + i) %
                                                               telemetry_metric_event_types.size()];
                ASSERT_EQ(exporter.exportEvent({type, next_seq + i}), NIXL_SUCCESS);
            }
            EXPECT_EQ(reader.size(), batch_len);

            for (size_t i = 0; i < batch_len; ++i) {
                const auto expected_type =
                    telemetry_metric_event_types[(next_seq + i) %
                                                 telemetry_metric_event_types.size()];
                ASSERT_TRUE(reader.pop(out));
                EXPECT_EQ(out.eventType_, expected_type);
                EXPECT_EQ(out.value_, next_seq + i);
            }
            next_seq += batch_len;
            EXPECT_TRUE(reader.empty());
        }

        // 3. Fill to usable capacity, verify backpressure returns NIXL_ERR_UNKNOWN,
        //    then pop and resume exporting cleanly.
        for (size_t i = 0; i < usable_slots; ++i) {
            ASSERT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, 1000 + i}),
                      NIXL_SUCCESS);
        }
        EXPECT_TRUE(reader.full());
        EXPECT_EQ(reader.size(), usable_slots);
        EXPECT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, 9999}),
                  NIXL_ERR_UNKNOWN);

        ASSERT_TRUE(reader.pop(out));
        EXPECT_EQ(out.value_, 1000u);
        EXPECT_FALSE(reader.full());

        EXPECT_EQ(exporter.exportEvent({nixl_telemetry_event_type_t::AGENT_TX_BYTES, 9999}),
                  NIXL_SUCCESS);
        EXPECT_TRUE(reader.full());

        for (size_t i = 1; i < usable_slots; ++i) {
            ASSERT_TRUE(reader.pop(out));
            EXPECT_EQ(out.value_, 1000 + i);
        }
        ASSERT_TRUE(reader.pop(out));
        EXPECT_EQ(out.value_, 9999u);
        EXPECT_TRUE(reader.empty());
    }

    // RAII temp dir destructor cleanly removed the buffer file and directory.
    EXPECT_FALSE(fs::exists(buffer_file));
    EXPECT_FALSE(fs::exists(temp_dir_path));
}

TEST_F(cyclicBufferExporterTest, RejectsNonPowerOfTwoCapacityAndVersionMismatch) {
    const scopedTempDir temp_dir("nixl_cyclic_err_");
    env_.addVar(telemetryDirVar, temp_dir.path().string());

    // Non-power-of-2 capacity throws std::invalid_argument.
    const nixlTelemetryExporterInitParams bad_params{"bad_cap_agent", 10};
    EXPECT_THROW({ nixlTelemetryBufferExporter bad_exporter(bad_params); }, std::invalid_argument);

    // Reader with mismatched TELEMETRY_VERSION throws std::runtime_error.
    const std::string agent = "ver_agent";
    const nixlTelemetryExporterInitParams valid_params{agent, 16};
    nixlTelemetryBufferExporter exporter(valid_params);
    const fs::path buffer_file = temp_dir.path() / agent;

    const LogIgnoreGuard ignore_version_err("Version mismatch");
    EXPECT_THROW(
        {
            sharedRingBuffer<nixlTelemetryEvent> bad_reader(
                buffer_file.string(), false, TELEMETRY_VERSION + 1);
        },
        std::runtime_error);
}

// -----------------------------------------------------------------------------
// 5. Logging Configuration & Filtering
// -----------------------------------------------------------------------------

class loggingConfigExtraTest : public testing::Test {
protected:
    logStateGuard logState_;
};

TEST_F(loggingConfigExtraTest, SeverityAndVlogLevelsGateLogRecords) {
    // Allow WARN/ERROR records intentionally emitted by this test without failing
    // LogProblemCounter if installed.
    const LogIgnoreGuard ignore_probe("cpu_suite_log_probe_");
    capturingLogSink sink;

    // ERROR level: only ERROR passes; WARN, INFO, DEBUG, TRACE are filtered out.
    absl::SetMinLogLevel(absl::LogSeverityAtLeast::kError);
    absl::SetVLogLevel("*", 0);
    NIXL_ERROR << "cpu_suite_log_probe_err_only_error";
    NIXL_WARN << "cpu_suite_log_probe_err_only_warn";
    NIXL_INFO << "cpu_suite_log_probe_err_only_info";
    NIXL_DEBUG << "cpu_suite_log_probe_err_only_debug";
    NIXL_TRACE << "cpu_suite_log_probe_err_only_trace";

    EXPECT_TRUE(sink.contains("cpu_suite_log_probe_err_only_error"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_err_only_warn"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_err_only_info"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_err_only_debug"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_err_only_trace"));

    // WARN level: WARN passes, INFO/DEBUG/TRACE stay filtered.
    absl::SetMinLogLevel(absl::LogSeverityAtLeast::kWarning);
    absl::SetVLogLevel("*", 0);
    NIXL_WARN << "cpu_suite_log_probe_warn_level_warn";
    NIXL_INFO << "cpu_suite_log_probe_warn_level_info";
    NIXL_DEBUG << "cpu_suite_log_probe_warn_level_debug";

    EXPECT_TRUE(sink.contains("cpu_suite_log_probe_warn_level_warn"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_warn_level_info"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_warn_level_debug"));

    // INFO level: INFO passes, DEBUG (VLOG 1) stays filtered.
    absl::SetMinLogLevel(absl::LogSeverityAtLeast::kInfo);
    absl::SetVLogLevel("*", 0);
    NIXL_INFO << "cpu_suite_log_probe_info_level_info";
    NIXL_DEBUG << "cpu_suite_log_probe_info_level_debug";

    EXPECT_TRUE(sink.contains("cpu_suite_log_probe_info_level_info"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_info_level_debug"));

    // DEBUG level (VLOG 1): DEBUG passes, TRACE (DVLOG 2) stays filtered.
    absl::SetMinLogLevel(absl::LogSeverityAtLeast::kInfo);
    absl::SetVLogLevel("*", 1);
    NIXL_DEBUG << "cpu_suite_log_probe_debug_level_debug";
    NIXL_TRACE << "cpu_suite_log_probe_debug_level_trace";

    EXPECT_TRUE(sink.contains("cpu_suite_log_probe_debug_level_debug"));
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_debug_level_trace"));

    // TRACE level (DVLOG 2): active in non-NDEBUG builds, compiled out when NDEBUG is set.
    absl::SetMinLogLevel(absl::LogSeverityAtLeast::kInfo);
    absl::SetVLogLevel("*", 2);
    NIXL_TRACE << "cpu_suite_log_probe_trace_level_trace";
#if defined(NDEBUG)
    EXPECT_FALSE(sink.contains("cpu_suite_log_probe_trace_level_trace"));
#else
    EXPECT_TRUE(sink.contains("cpu_suite_log_probe_trace_level_trace"));
#endif
}

TEST_F(loggingConfigExtraTest, NixlStrerrorFormatsStandardErrnoValues) {
    EXPECT_FALSE(nixl_strerror(ENOENT).empty());
    EXPECT_FALSE(nixl_strerror(EACCES).empty());
    EXPECT_FALSE(nixl_strerror(EINVAL).empty());
    EXPECT_NE(nixl_strerror(ENOENT), nixl_strerror(EINVAL));
}

} // namespace gtest::cpu_suite
