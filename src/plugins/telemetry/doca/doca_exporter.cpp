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
#include "doca_exporter.h"
#include "common/configuration.h"
#include "common/exception.h"
#include "common/hostname.h"
#include "common/nixl_log.h"
#include "common/str_util.h"
#include "histogram_buckets.h"

#include <doca_telemetry_exporter.h>
#include <doca_error.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {
const uint16_t docaPrometheusExporterDefaultPort = 9091;

// Number of distinct telemetry event types, used to size direct-indexed arrays
// keyed by nixl_telemetry_event_type_t.
constexpr size_t numTelemetryEventTypes =
    static_cast<size_t>(nixl_telemetry_event_type_t::AGENT_TELEMETRY_EVENTS_DROPPED) + 1;

// Per-histogram flush interval (ms) passed to add_base_histogram; the exporter
// also flushes explicitly at scrape time, so this only bounds staleness if an
// explicit flush is missed.
constexpr uint64_t histogramFlushIntervalMs = 1000;

const char docaPrometheusPortVar[] = "NIXL_TELEMETRY_DOCA_PROMETHEUS_PORT";
const char docaPrometheusLocalVar[] = "NIXL_TELEMETRY_DOCA_PROMETHEUS_LOCAL";
const char docaBackendsVar[] = "NIXL_TELEMETRY_DOCA_BACKENDS";
const char docaIpcSocketsDirVar[] = "NIXL_TELEMETRY_DOCA_IPC_SOCKETS_DIR";
const char docaSourceIdVar[] = "NIXL_TELEMETRY_DOCA_SOURCE_ID";
const char docaSourceTagVar[] = "NIXL_TELEMETRY_DOCA_SOURCE_TAG";
const char docaBackendScrape[] = "scrape";
const char docaBackendIpc[] = "ipc";
const char docaDefaultSourceTag[] = "nixl";

const std::string docaExporterLocalAddress = "http://127.0.0.1";
const std::string docaExporterPublicAddress = "http://0.0.0.0";

[[nodiscard]] std::string
getBindAddress() {
    const bool local = nixl::config::getValueDefaulted(docaPrometheusLocalVar, false);
    const uint16_t port =
        nixl::config::getValueDefaulted(docaPrometheusPortVar, docaPrometheusExporterDefaultPort);
    return (local ? docaExporterLocalAddress : docaExporterPublicAddress) + ":" +
        std::to_string(port);
}

struct DocaExporterConfig {
    bool scrape = false;
    bool ipc = false;
    std::string bind_address;
    std::string ipc_sockets_dir;
    std::string hostname;
    std::string source_id;
    std::string source_tag;
};

[[nodiscard]] std::string
getIpcSocketsDir() {
    return nixl::config::getValueDefaulted<std::string>(docaIpcSocketsDirVar, std::string());
}

[[nodiscard]] std::string
getSourceAttribute(const char *var, const std::string &fallback) {
    const std::string value = nixl::config::getValueDefaulted<std::string>(var, fallback);
    if (value.find('/') != std::string::npos) {
        nixl::throwRuntimeError(var, ": '", value, "' must not contain '/'");
    }
    return value;
}

[[nodiscard]] DocaExporterConfig
parseExporterConfig() {
    DocaExporterConfig config;
    const std::string spec =
        nixl::config::getValueDefaulted<std::string>(docaBackendsVar, docaBackendScrape);
    for (const std::string &token : nixl::str::splitStrippedSet(spec)) {
        if (token == docaBackendScrape) {
            config.scrape = true;
        } else if (token == docaBackendIpc) {
            config.ipc = true;
        } else {
            nixl::throwRuntimeError(docaBackendsVar,
                                    ": unknown backend '",
                                    token,
                                    "'; valid backends are '",
                                    docaBackendScrape,
                                    "', '",
                                    docaBackendIpc,
                                    "'");
        }
    }
    if (!config.scrape && !config.ipc) {
        config.scrape = true;
    }
    config.bind_address = getBindAddress();
    config.ipc_sockets_dir = getIpcSocketsDir();
    config.hostname = nixl::getHostname().value_or("unknown");
    config.source_id = getSourceAttribute(docaSourceIdVar, config.hostname);
    config.source_tag = getSourceAttribute(docaSourceTagVar, docaDefaultSourceTag);
    return config;
}

[[nodiscard]] uint64_t
docaTimestamp() noexcept {
    uint64_t ts = 0;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    doca_telemetry_exporter_get_timestamp(&ts);
#pragma GCC diagnostic pop
    return ts;
}

std::mutex g_ctx_mutex;
std::weak_ptr<DocaSharedContext> g_ctx_weak;
std::mutex g_metrics_mutex;
} // namespace

/**
 * @brief Process-wide shared DOCA context
 *
 * All agents in a process share one context. The exporter drives process-global
 * CollectX state -- the Prometheus endpoint via the PROMETHEUS_ENDPOINT env var
 * (one HTTP server) and a fixed schema name -- so independently-configured
 * per-agent contexts would collide; sharing one avoids that. The underlying CLX
 * Metrics API is not thread-safe, so all metric recording calls
 * (metrics_add_counter / metrics_add_gauge) are serialised by a dedicated mutex
 * (g_metrics_mutex).
 */
struct DocaSharedContext {
    doca_telemetry_exporter_schema *schema = nullptr;
    doca_telemetry_exporter_source *source = nullptr;
    doca_telemetry_exporter_label_set_id_t label_set_id = 0;
    doca_telemetry_exporter_label_set_id_t error_label_set_id = 0;
    bool source_started = false;
    bool metrics_context_created = false;
    const bool scrape_enabled;
    const bool ipc_enabled;
    const std::string source_id;
    const std::string source_tag;
    std::string backend_desc;

    // Base histograms are templates created once on the shared source; observing
    // against one with concrete label values yields a concrete histogram id. The
    // general metrics flush does not push histograms, so track those concrete ids
    // to flush them explicitly. Indexed directly by event type (small dense enum)
    // to avoid a hash lookup on the observe path.
    std::array<std::optional<doca_telemetry_exporter_base_histogram_id_t>, numTelemetryEventTypes>
        base_histograms{};
    std::unordered_set<doca_telemetry_exporter_histogram_id_t> histogram_ids;

    explicit DocaSharedContext(const DocaExporterConfig &config);
    ~DocaSharedContext();

    DocaSharedContext(const DocaSharedContext &) = delete;
    DocaSharedContext &
    operator=(const DocaSharedContext &) = delete;

private:
    void
    cleanup();
};

DocaSharedContext::DocaSharedContext(const DocaExporterConfig &config)
    : scrape_enabled(config.scrape),
      ipc_enabled(config.ipc),
      source_id(config.source_id),
      source_tag(config.source_tag) {
    const std::string &hostname = config.hostname;
    const std::string &bind_address = config.bind_address;
    const std::string &ipc_sockets_dir = config.ipc_sockets_dir;

    if (scrape_enabled) {
        backend_desc = "scrape on " + bind_address;
    }
    if (ipc_enabled) {
        backend_desc += (backend_desc.empty() ? "" : ", ") + std::string("ipc->DTS");
    }

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

    try {
        if (scrape_enabled) {
            // DOCA reads its HTTP bind address from this env var. setenv is not
            // thread-safe per POSIX, but the caller holds g_ctx_mutex and this runs
            // only once during first-agent init (before heavy threading).
            setenv("PROMETHEUS_ENDPOINT", bind_address.c_str(), 1);
        }

        doca_error_t result = doca_telemetry_exporter_schema_init("nixl_telemetry", &schema);
        if (result != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to initialize DOCA schema");
        }

        if (ipc_enabled) {
            doca_telemetry_exporter_schema_set_ipc_enabled(schema);
            if (!ipc_sockets_dir.empty()) {
                doca_telemetry_exporter_schema_set_ipc_sockets_dir(schema, ipc_sockets_dir.c_str());
            }
        }

        result = doca_telemetry_exporter_schema_start(schema);
        if (result != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to start DOCA schema");
        }

        result = doca_telemetry_exporter_source_create(schema, &source);
        if (result != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to create DOCA source");
        }

        doca_telemetry_exporter_source_set_id(source, source_id.c_str());
        doca_telemetry_exporter_source_set_tag(source, source_tag.c_str());

        result = doca_telemetry_exporter_source_start(source);
        if (result != DOCA_SUCCESS) {
            nixl::throwRuntimeError(
                "Failed to start DOCA source (id '", source_id, "', tag '", source_tag, "')");
        }
        source_started = true;

        if (ipc_enabled) {
            doca_telemetry_exporter_ipc_status_t ipc_status =
                DOCA_TELEMETRY_EXPORTER_IPC_STATUS_FAILED;
            const doca_error_t ipc_result =
                doca_telemetry_exporter_check_ipc_status(source, &ipc_status);
            if (ipc_result != DOCA_SUCCESS ||
                ipc_status != DOCA_TELEMETRY_EXPORTER_IPC_STATUS_CONNECTED) {
                NIXL_WARN << "DOCA telemetry IPC not connected to DTS (status " << ipc_status
                          << "); metrics will not be exported until DTS is reachable via "
                          << (ipc_sockets_dir.empty() ?
                                  std::string("the default DOCA sockets dir") :
                                  ipc_sockets_dir);
            }
        }

        result = doca_telemetry_exporter_metrics_create_context(source);
        if (result != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to create DOCA metrics context");
        }
        metrics_context_created = true;

        result = doca_telemetry_exporter_metrics_add_constant_label(
            source, "hostname", hostname.c_str());
        if (result != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to add DOCA constant label");
        }

        const char *label_names[] = {"agent_name"};
        result =
            doca_telemetry_exporter_metrics_add_label_names(source, label_names, 1, &label_set_id);
        if (result != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to create DOCA label set");
        }

        const char *error_label_names[] = {"agent_name", "status"};
        result = doca_telemetry_exporter_metrics_add_label_names(
            source, error_label_names, 2, &error_label_set_id);
        if (result != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to create DOCA error label set");
        }

        doca_telemetry_exporter_metrics_set_flush_interval_ms(source, 1000);

        const std::vector<double> histogram_buckets = nixl::telemetry::resolveHistogramBucketsUs();
        for (const auto event_type : telemetry_metric_event_types) {
            const auto descriptor = nixlEnumStrings::telemetryMetricDescriptor(event_type);
            if (descriptor.histogramName == nullptr) {
                continue;
            }
            doca_telemetry_exporter_base_histogram_id_t base_id = 0;
            result = doca_telemetry_exporter_metrics_add_base_histogram(source,
                                                                        descriptor.histogramName,
                                                                        histogram_buckets.data(),
                                                                        histogram_buckets.size(),
                                                                        label_set_id,
                                                                        histogramFlushIntervalMs,
                                                                        &base_id);
            if (result != DOCA_SUCCESS) {
                throw std::runtime_error("Failed to create DOCA base histogram");
            }
            base_histograms[static_cast<size_t>(event_type)] = base_id;
        }
    }
    catch (...) {
        cleanup();
        throw;
    }

#pragma GCC diagnostic pop
}

DocaSharedContext::~DocaSharedContext() {
    cleanup();
}

void
DocaSharedContext::cleanup() {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    if (source) {
        if (source_started) {
            doca_telemetry_exporter_source_flush(source);
        }
        if (metrics_context_created) {
            doca_telemetry_exporter_metrics_destroy_context(source);
        }
        doca_telemetry_exporter_source_destroy(source);
    }
    if (schema) {
        doca_telemetry_exporter_schema_destroy(schema);
    }
#pragma GCC diagnostic pop
}

nixlTelemetryDocaExporter::nixlTelemetryDocaExporter(
    const nixlTelemetryExporterInitParams &init_params)
    : nixlTelemetryExporter(init_params),
      agent_name_(init_params.agentName) {
    const DocaExporterConfig config = parseExporterConfig();

    const std::lock_guard lock(g_ctx_mutex);
    ctx_ = g_ctx_weak.lock();
    if (!ctx_) {
        ctx_ = std::make_shared<DocaSharedContext>(config);
        g_ctx_weak = ctx_;
        NIXL_INFO << "DOCA Telemetry exporter initialized (" << ctx_->backend_desc
                  << "; source id '" << ctx_->source_id << "', tag '" << ctx_->source_tag << "')";
    } else {
        if (config.scrape != ctx_->scrape_enabled || config.ipc != ctx_->ipc_enabled) {
            NIXL_WARN << "DOCA Telemetry exporter for agent '" << agent_name_
                      << "' requested different backends than the shared process-wide DOCA "
                         "context (already created as "
                      << ctx_->backend_desc
                      << "); NIXL uses one shared context per process, so the first agent's "
                         "backend selection is kept and this request is ignored";
        }
        if (config.source_id != ctx_->source_id || config.source_tag != ctx_->source_tag) {
            NIXL_WARN << "DOCA Telemetry exporter for agent '" << agent_name_
                      << "' requested source id '" << config.source_id << "' and tag '"
                      << config.source_tag
                      << "', but the shared process-wide DOCA context already uses source id '"
                      << ctx_->source_id << "' and tag '" << ctx_->source_tag
                      << "'; the first agent's values are kept";
        }
        NIXL_INFO << "DOCA Telemetry exporter for agent '" << agent_name_
                  << "' sharing existing context (" << ctx_->backend_desc << ")";
    }
}

nixlTelemetryDocaExporter::~nixlTelemetryDocaExporter() {
    const std::lock_guard lock(g_ctx_mutex);
    ctx_.reset();
}

const std::string &
nixlTelemetryDocaExporter::sourceId() const noexcept {
    return ctx_->source_id;
}

const std::string &
nixlTelemetryDocaExporter::sourceTag() const noexcept {
    return ctx_->source_tag;
}

uint64_t
nixlTelemetryDocaExporter::currentTimestamp() noexcept {
    return batchTimestamp_.has_value() ? *batchTimestamp_ : docaTimestamp();
}

void
nixlTelemetryDocaExporter::onBatchBegin() noexcept {
    batchTimestamp_ = docaTimestamp();
}

void
nixlTelemetryDocaExporter::onBatchEnd() noexcept {
    batchTimestamp_.reset();
}

doca_error_t
nixlTelemetryDocaExporter::appendCounterSample(const nixlTelemetryEvent &event,
                                               uint64_t timestamp,
                                               const char *counter_name,
                                               const char *label_values[]) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    // Counter events carry a per-operation delta; increment so the exported
    // counter is a monotonic cumulative total (add_counter would instead push
    // each delta as an absolute value, yielding a non-monotonic series).
    if (!nixlEnumStrings::telemetryEventIsDurationNs(event.eventType_)) {
        return doca_telemetry_exporter_metrics_add_counter_increment(
            ctx_->source, timestamp, counter_name, event.value_, ctx_->label_set_id, label_values);
    }

    // DOCA counter increments accept uint64_t only; carry the sub-microsecond
    // nanosecond remainder across events so sub-us durations accumulate without
    // long-term drift. Always emit (even when delta_us == 0) so the series is
    // registered on the first event, and commit the remainder only on success.
    uint64_t &remainder = durationRemainderNs_[static_cast<size_t>(event.eventType_)];
    const uint64_t rem_sum = remainder + (event.value_ % 1000);
    const uint64_t delta_us = (event.value_ / 1000) + (rem_sum / 1000);
    const uint64_t next_remainder = rem_sum % 1000;
    const doca_error_t result = doca_telemetry_exporter_metrics_add_counter_increment(
        ctx_->source, timestamp, counter_name, delta_us, ctx_->label_set_id, label_values);
    if (result == DOCA_SUCCESS) {
        remainder = next_remainder;
    }
    return result;
#pragma GCC diagnostic pop
}

doca_error_t
nixlTelemetryDocaExporter::appendErrorCounterSample(const nixlTelemetryEvent &event,
                                                    uint64_t timestamp,
                                                    const char *status) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const char *label_values[] = {agent_name_.c_str(), status};
    return doca_telemetry_exporter_metrics_add_counter_increment(ctx_->source,
                                                                 timestamp,
                                                                 telemetry_error_family_name,
                                                                 event.value_,
                                                                 ctx_->error_label_set_id,
                                                                 label_values);
#pragma GCC diagnostic pop
}

doca_error_t
nixlTelemetryDocaExporter::appendGaugeSample(const nixlTelemetryEvent &event,
                                             uint64_t timestamp,
                                             const char *metric_name,
                                             const char *label_values[]) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    return doca_telemetry_exporter_metrics_add_gauge(
        ctx_->source,
        timestamp,
        metric_name,
        nixlEnumStrings::telemetryEventToExportValue(event.eventType_, event.value_),
        ctx_->label_set_id,
        label_values);
#pragma GCC diagnostic pop
}

doca_error_t
nixlTelemetryDocaExporter::appendHistogramSample(const nixlTelemetryEvent &event,
                                                 const char *label_values[]) {
    const auto &base = ctx_->base_histograms[static_cast<size_t>(event.eventType_)];
    if (!base.has_value()) {
        return DOCA_SUCCESS;
    }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    doca_telemetry_exporter_histogram_id_t histogram_id = 0;
    const doca_error_t result = doca_telemetry_exporter_metrics_base_histogram_observe(
        ctx_->source,
        *base,
        label_values,
        nixlEnumStrings::telemetryEventToExportValue(event.eventType_, event.value_),
        &histogram_id);
    // The same (base, label_values) pair always yields the same concrete id, so
    // the set de-dups: flush() then flushes each concrete histogram exactly once.
    if (result == DOCA_SUCCESS) {
        ctx_->histogram_ids.insert(histogram_id);
    }
    return result;
#pragma GCC diagnostic pop
}

nixl_status_t
nixlTelemetryDocaExporter::exportEvent(const nixlTelemetryEvent &event) {
    try {
        const std::lock_guard lock(g_metrics_mutex);
        const char *label_values[] = {agent_name_.c_str()};
        const uint64_t ts = currentTimestamp();

        if (const char *const status =
                nixlEnumStrings::telemetryErrorStatusLabel(event.eventType_)) {
            const auto result = appendErrorCounterSample(event, ts, status);
            if (result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to add error counter: " << result;
                return NIXL_ERR_UNKNOWN;
            }
            return NIXL_SUCCESS;
        }

        const auto descriptor = nixlEnumStrings::telemetryMetricDescriptor(event.eventType_);

        // Idempotent gauge first, non-idempotent counter increment last.
        doca_error_t gauge_result = DOCA_SUCCESS;
        if (descriptor.gaugeName != nullptr) {
            gauge_result = appendGaugeSample(event, ts, descriptor.gaugeName, label_values);
            if (gauge_result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to add gauge: " << gauge_result;
            }
        }

        doca_error_t histogram_result = DOCA_SUCCESS;
        if (descriptor.histogramName != nullptr) {
            histogram_result = appendHistogramSample(event, label_values);
            if (histogram_result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to observe histogram: " << histogram_result;
            }
        }

        doca_error_t counter_result = DOCA_SUCCESS;
        if (descriptor.counterName != nullptr) {
            counter_result = appendCounterSample(event, ts, descriptor.counterName, label_values);
            if (counter_result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to add counter: " << counter_result;
            }
        }

        if (gauge_result != DOCA_SUCCESS || counter_result != DOCA_SUCCESS ||
            histogram_result != DOCA_SUCCESS) {
            return NIXL_ERR_UNKNOWN;
        }
        return NIXL_SUCCESS;
    }
    catch (const std::exception &e) {
        NIXL_ERROR << "Failed to export telemetry event: " << e.what();
        return NIXL_ERR_UNKNOWN;
    }
}

nixl_status_t
nixlTelemetryDocaExporter::flush() {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const std::lock_guard lock(g_metrics_mutex);

    // Observing only accumulates a histogram in the metrics-API cache; it must be
    // snapshotted into the export buffer via histogram_flush before the general
    // metrics flush transmits the buffer. Order matters: snapshot histograms
    // first, then flush everything (counters/gauges + histogram snapshots) out.
    // A single histogram failure must not skip the remaining snapshots or the
    // general flush, so aggregate the outcome and report it after both phases.
    bool histogram_flush_failed = false;
    for (const auto histogram_id : ctx_->histogram_ids) {
        const auto histogram_result = doca_telemetry_exporter_metrics_histogram_flush(
            ctx_->source, histogram_id, DOCA_TELEMETRY_EXPORTER_HISTOGRAM_TIMESTAMP_UPDATE, false);
        if (histogram_result != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to flush DOCA histogram: " << histogram_result;
            histogram_flush_failed = true;
        }
    }

    const auto result = doca_telemetry_exporter_metrics_flush(ctx_->source);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to flush DOCA metrics: " << result;
        return NIXL_ERR_UNKNOWN;
    }
    return histogram_flush_failed ? NIXL_ERR_UNKNOWN : NIXL_SUCCESS;
#pragma GCC diagnostic pop
}
