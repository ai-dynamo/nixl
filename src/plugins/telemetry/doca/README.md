<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NIXL DOCA Telemetry Exporter Plug-in

This telemetry exporter plug-in exports NIXL telemetry events via DOCA Telemetry Exporter, by exposing an HTTP endpoint that can be scraped by Prometheus servers.
More detailed information on NIXL telemetry [docs/telemetry.md](../../../../docs/telemetry.md).

## Dependencies

DOCA exporter requires the DOCA Telemetry Exporter library to be present on the system.
If the DOCA headers are not found at build time, this plug-in is automatically skipped.

## Configuration

To enable the DOCA plug-in, set the following environment variables:

```bash
export NIXL_TELEMETRY_ENABLE="y" # Enable NIXL telemetry
export NIXL_TELEMETRY_EXPORTER="doca" # Sets which plug-in to select in format libtelemetry_exporter_${NIXL_TELEMETRY_EXPORTER}.so
```

### Optional Configuration

You can restrict which metrics are exported with an allowlist (unset exports everything):

```bash
# Comma-separated glob allowlist matched against the base event names.
# A name selects every series for that event (counter, gauge, and the
# transfer-time histogram where applicable). Unmatched tokens are ignored
# with a warning; deactivated metrics are skipped before staging.
export NIXL_TELEMETRY_ENABLED_METRICS="agent_tx_bytes,agent_rx_bytes,agent_err_*"
```

You can configure the exposed prometheus port:

```bash
# Default port is 9091
export NIXL_TELEMETRY_DOCA_PROMETHEUS_PORT="<port_num>"
```

Default address is public, but you can configure to expose prometheus endpoint only on localhost:

```bash
export NIXL_TELEMETRY_DOCA_PROMETHEUS_LOCAL="y"
# May also use "yes" or "1"
```

When multiple agents run in the same process, the first agent to initialize creates the DOCA server and its port/address settings take effect. Subsequent agents share that endpoint and are distinguished by the `agent_name` label.

### Delivery backends (scrape and/or IPC to DTS)

The exporter can drive **one or more** delivery backends at once, selected by a comma-separated list. By default it serves its own Prometheus scrape endpoint (`scrape`); under multi-process runs this collides on the shared port, so it can instead (or additionally) push metrics over IPC to the DOCA Telemetry Service (DTS), which aggregates all NIXL processes behind a single endpoint (no per-process listening socket):

```bash
# Comma-separated set; default "scrape". Examples: "scrape", "ipc", "scrape,ipc".
export NIXL_TELEMETRY_DOCA_BACKENDS="ipc"
# Optional: directory of DTS IPC sockets (default: /opt/mellanox/doca/services/telemetry/ipc_sockets)
export NIXL_TELEMETRY_DOCA_IPC_SOCKETS_DIR="/path/to/ipc_sockets"
```

- `scrape` — opens the local Prometheus HTTP endpoint (uses the port/local vars above).
- `ipc` — pushes over IPC to DTS; no HTTP endpoint of its own. If DTS is not reachable the exporter logs a warning and continues (metrics are not exported until DTS is available) rather than failing.
- An unrecognized token is a hard error (surfaces a likely config typo rather than silently degrading); an unset or empty value defaults to `scrape`.

Other CollectX outputs (Remote Write, OTLP, Fluent Bit) are **DTS-side onward backends**, not exporter flags — reach them by enabling `ipc` and configuring DTS. Deploying DTS alongside NIXL is a separate operational step.

### Source identity

DOCA identifies the exporter's data source by a source id and a tag. The source id defaults to the host name and the tag to `nixl`:

```bash
export NIXL_TELEMETRY_DOCA_SOURCE_ID="<id>"
export NIXL_TELEMETRY_DOCA_SOURCE_TAG="<tag>"
```

- An unset variable uses the default, and a set value is used as is, including an empty one. A value containing `/` is rejected, because DOCA uses both values in data-file paths.
- Like the port and backends, they are read by the agent that creates the process's shared DOCA context, and every agent created while that context exists uses them.
- Neither value is added as a metric label; DTS receives them with the metrics pushed over `ipc`.
- When several NIXL processes on one host push to DTS, give each process a unique source id, for example `NIXL_TELEMETRY_DOCA_SOURCE_ID="$(hostname)-${LOCAL_RANK}"`.

You can alter where to look for plug-in .so files
NOTE: the same var is used for backend plug-ins search

```bash
export NIXL_PLUGIN_DIR="path/to/dir/with/.so/files"
```

### Metrics & Events

| Event Name | Counter | Gauge | Histogram |
| ---------- | ------- | ----- | --------- |
| `agent_memory_registered` | Yes | Yes | No |
| `agent_memory_deregistered` | Yes | Yes | No |
| `agent_tx_bytes` | Yes | Yes | No |
| `agent_rx_bytes` | Yes | Yes | No |
| `agent_tx_requests_num` | Yes | No | No |
| `agent_rx_requests_num` | Yes | No | No |
| `agent_xfer_time` | Yes | Yes | Yes |
| `agent_xfer_post_time` | Yes | Yes | Yes |
| `agent_trace_phases_dropped` | Yes | No | No |
| `agent_telemetry_events_dropped` | Yes | No | No |
| Error event types (`agent_err_*`) | Yes | No | No |

**Counter, Gauge, Histogram** - as implemented by the DOCA Telemetry Exporter

- **Counter**: Instance lifetime count of the related value. Summed over the separate events' values. Counter metrics have the `_total` suffix. The native Prometheus and DOCA exporters emit identical series (same names, types, labels) from one shared metric descriptor.
- Error events are exposed as one labeled counter: `agent_errors_total{status="..."}`. The `status` label is bounded by the fixed `AGENT_ERR_*` event set.
- `agent_telemetry_events_dropped_total` is the cumulative count of telemetry events dropped at the producer-side staging queue (when the queue is full and an event cannot be enqueued for export). It does not count BUFFER cyclic-ring loss. Emitted through the standard counter path (identical to `agent_tx_bytes`), not any DOCA-native "dropped metrics" feature.
- `agent_trace_phases_dropped_total` is the cumulative count of backend trace phases that could not be recorded because the trace backend failed, reported per flush outside the staging queue. It uses the same standard counter path.
- **Gauge**: Shows the value per the last event (transaction) and can grow or decrease as each event updates it. The byte events publish both a cumulative counter and a last-operation gauge: `agent_tx_bytes_total` / `agent_rx_bytes_total` carry the running total, while `agent_tx_last_bytes` / `agent_rx_last_bytes` (the `agent_<subject>_last_<unit>` convention) carry the byte size of the latest TX/RX request. The memory gauges follow the same convention -- `agent_memory_registered_last_bytes` / `agent_memory_deregistered_last_bytes` -- and report the byte size of the last (de)registration. The transfer-time events likewise publish both a cumulative `_total` counter and a last-operation gauge (`agent_xfer_time` / `agent_xfer_post_time`): gauges export fractional microseconds (`double`) from nanosecond events, while counters carry sub-microsecond nanosecond remainders across events into DOCA's `uint64_t` microsecond counter increments.
- **Histogram**: Counts the number of observations per pre-defined bins. Please see [Prometheus histograms documentation](https://prometheus.io/docs/practices/histograms/) for more details. The transfer-time events additionally publish latency-distribution histograms `agent_xfer_time_us` and `agent_xfer_post_time_us` (fractional microseconds from nanosecond measurements), exposed as the usual `_bucket{le="..."}` / `_sum` / `_count` series alongside the existing counter and gauge, at parity with the native Prometheus exporter. Bucket boundaries default to a microsecond range covering ~10us..~10s and can be overridden (including fractional sub-microsecond bounds; see below).

### Histogram buckets

The default bucket boundaries for the transfer-time histograms can be overridden with a comma-separated list of strictly-increasing positive microsecond upper bounds (shared with the native Prometheus exporter):

```bash
export NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US="10,100,1000,10000,100000"
```

An absent or empty value uses the built-in defaults. A non-empty but invalid value (non-numeric, non-positive, or not strictly increasing) is rejected and the exporter fails to initialize, rather than silently falling back to the defaults.

### Metric labels

Each telemetry metric is provided with the following labels:

- Hostname where the agent runs
- Agent name (as provided during initialization, may be deprecated in future versions)
- `status` (only on `agent_errors_total`): the error kind, bounded by the fixed `AGENT_ERR_*` event set
