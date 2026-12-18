# NIXL SSD Pooling telemetry UI

`compose.yaml` runs [`grafana/otel-lgtm`](https://github.com/grafana/docker-otel-lgtm) (pinned
tag): an OpenTelemetry Collector, Tempo (traces), Prometheus (metrics) and Grafana in one
container, with the NIXL SSD Pooling dashboard provisioned. The Agents export to it over OTLP; see
[docs/telemetry.md](../../docs/telemetry.md) for the variables, the metrics and the traces.

## Run it

On one host:

```sh
docker compose -f tools/telemetry/compose.yaml up -d
```

| Port | Use | Published on |
|---|---|---|
| 3000 | Grafana (admin/admin) | localhost only |
| 4318 | OTLP/HTTP, what `OTEL_EXPORTER_OTLP_ENDPOINT` points to | all interfaces |
| 4317 | OTLP/gRPC | all interfaces |

Open Grafana from your machine through a tunnel and go to the dashboard:

```sh
ssh -L 3000:localhost:3000 <collector-host>
http://localhost:3000/d/nixl_ssd_pooling
```

Metrics, traces and Grafana's database are kept in the `lgtm-data` volume;
`docker compose -f tools/telemetry/compose.yaml down -v` forgets them.

Run something with `OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector-host>:4318` (and a distinct
`OTEL_SERVICE_NAME` per process) to see it appear within a few seconds; metrics are exported
every 5 s. Trace the interesting runs only, or sample (docs/telemetry.md, "Overhead").

## Files

| File | Purpose |
|---|---|
| `compose.yaml` | the container, ports, data volume, dashboard mounts |
| `provisioning/nixl_ssd_pooling-dashboards.yaml` | Grafana file provider for `dashboards/` (mounted as `/otel-lgtm/grafana/conf/provisioning/dashboards/nixl.ssd_pooling.yaml`) |
| `dashboards/nixl.ssd_pooling.json` | the dashboard (uid `nixl_ssd_pooling`) |
| `import-dashboard.sh` | uploads the dashboard into a running Grafana that was not started by this compose file (`import-dashboard.sh [url] [user:password]`) |

## Dashboard

Variables: `host_name`, `nixl_ssd_pooling_agent` (multi-select, default all), `op` (the batch
operations of the heatmaps), `rate` (rate window) and `slow_ms` (threshold of the trace tables).
Rows: staging (occupancy across agents, exhaustion, waiters, acquire latency and timeouts; a collapsed row repeats the slots by state per Agent), NIXL requests (in
flight, posted/s and bytes/s per `nixl_agent`, request duration, stage durations), load and
store volume (local against remote, served per requester), latency (batch p50/p99, batches by
status, a heatmap per operation, metadata lookup and key announce latency), `Agent.stats()`
gauges and Tempo tables of slow `nixl.ssd_pooling.batch_load` traces, `staging_to_network` spans and
metadata lookups.

The dashboard JSON is provisioned read-only: change it in the file, not in the UI (a copy saved
from the UI can be exported with "Share > Export" and put here). Panels query the Prometheus
names that otel-lgtm derives from the instruments (`nixl_ssd_pooling_batch_duration_microseconds_bucket`,
`nixl_ssd_pooling_load_remote_bytes_total`, ...), so a new otel-lgtm tag may need a re-check; hence the
pinned tag.

## Other places

- Kubernetes: run the same image in a Pod and pass its OTLP address to the benchmark
  Pods through `OTEL_EXPORTER_OTLP_ENDPOINT`.
- Benchmarks: `benchmark/basic/run_two_host.sh`
  forwards `OTEL_*` and `NIXL_SSD_POOLING_TRACE_DETAIL` when you set them; never set them for reference
  performance runs.
