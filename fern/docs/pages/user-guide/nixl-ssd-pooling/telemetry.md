---
title: Telemetry
description: Export OpenTelemetry traces and metrics from NIXL SSD Pooling.
---

NIXL SSD Pooling exports traces and metrics over OTLP/HTTP (no TLS). Telemetry is off unless you set a collector endpoint. Python Agents use the same instrumentation. The wheels are built with telemetry. A source build needs the cargo feature `otel`. Without it, telemetry does nothing.

## Enable

Set these variables before the first Agent of the process is created:

| Variable | Default | Meaning |
|---|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset (off) | Collector, for example `http://localhost:4318`. `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` override it per signal. |
| `OTEL_SDK_DISABLED` | `false` | `true` turns telemetry off even with an endpoint. |
| `OTEL_SERVICE_NAME` | `nixl_ssd_pooling` | `service.name`. Give each process its own name. |
| `OTEL_RESOURCE_ATTRIBUTES` | | Extra resource attributes, `k=v,k=v`. |
| `OTEL_METRIC_EXPORT_INTERVAL` | `5000` | Metric export period in milliseconds. |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | `parentbased_always_on` | Also `always_on`, `always_off`, `traceidratio` and their `parentbased_` forms. |
| `NIXL_SSD_POOLING_TRACE_DETAIL` | `key` | How much to record: `batch`, `chunk`, `key` or `native`. Each level includes the previous ones. |

Telemetry starts with the first Agent of the process and is flushed when the last one is destroyed. The attribute `host.name` is always set.

## Traces

Every `batch_load`, `batch_store`, `batch_exists` and `batch_delete` call creates a root span `nixl.ssd_pooling.batch_load`, `nixl.ssd_pooling.batch_store`, `nixl.ssd_pooling.batch_exists` or `nixl.ssd_pooling.batch_delete`. It ends when the result is published. Attributes: `nixl.ssd_pooling.agent`, `handle`, `objects`, `bytes`, `status`.

Spans below the root, by detail level:

| Level | Spans |
|---|---|
| `batch` | `agent.queue_wait` (time the batch waited before it started), `metadata.lookup` (`provider`, `keys`, `found`), `key.announce` (`keys`) with one child per observer, `remote.load` / `remote.store`, `remote.owner`, `remote.request` (`owner`, `objects`, `bytes`, `status`), `rpc LOAD_BATCH` / `STORE_BATCH` / `EXISTS_BATCH`. Evictions have their own root `nixl.ssd_pooling.reclaim`. |
| `chunk` | `local.index_lookup`, `local.read`, `local.store`, `nixl.xfer` (one per NIXL request: `backend`, `op`, `bytes`, `status`, timing attributes), `staging.acquire`, `staging.copy`. |
| `key` | Per object `key.load` / `key.store` (`ns`, `key`, `bytes`, `source=local\|remote\|none`, `status`) with phase children such as `key.ssd_read`, `key.remote`, `key.staging_copy`. |
| `native` | No extra spans. Adds a histogram sample for every native NIXL call. |

Spans cost a few microseconds each. The `key` level records two spans per object. Use it for debugging, or sample.

## Trace context

`batch_load`, `batch_store` and `batch_exists` take an optional `traceparent` argument. It is a W3C trace context string (Python `str | None`). It parents the batch root span, so the batch joins your trace. An empty or invalid value starts a new trace. A Python Agent fills it from the current OpenTelemetry span when the `opentelemetry` package is importable and the argument is `None`.

A request to another Agent carries the trace context. One trace then spans the requester and the owner. The owner records `nixl.ssd_pooling.serve_load`, `nixl.ssd_pooling.serve_store`, `nixl.ssd_pooling.serve_exists`, `nixl.ssd_pooling.serve_delete` and `nixl.ssd_pooling.serve_disk_stats` spans, with staging and transfer children, in the requester's trace. The owner records them only when the incoming trace is sampled. Its own sampler is not consulted. Use different `OTEL_SERVICE_NAME` values to tell the processes apart.

## Metrics

All instruments carry the attribute `nixl.ssd_pooling.agent` (the Agent name), because one process can host several Agents. In Prometheus, dots become underscores, units add a suffix (`_microseconds`, `_bytes_total`, `_total`) and the attribute becomes the label `nixl_ssd_pooling_agent`.

| Instrument | Type | Other attributes |
|---|---|---|
| `nixl.ssd_pooling.batch.duration` | histogram (us) | `op=load\|store\|exists`, `status` |
| `nixl.ssd_pooling.load.local.bytes` / `.keys` | counter | |
| `nixl.ssd_pooling.load.remote.bytes` / `.objects` | counter | `owner` |
| `nixl.ssd_pooling.serve.load.bytes` / `.objects` | counter | `requester` |
| `nixl.ssd_pooling.store.local.bytes` / `.keys` | counter | |
| `nixl.ssd_pooling.store.remote.bytes` / `.keys` | counter | `owner` |
| `nixl.ssd_pooling.serve.store.bytes` / `.objects` | counter | `requester` |
| `nixl.ssd_pooling.staging.slots` | gauge | `state=free\|receive\|serve\|quarantined` |
| `nixl.ssd_pooling.staging.waiters` | gauge | `use=SERVE\|RECEIVE` |
| `nixl.ssd_pooling.staging.acquire.duration` | histogram (us) | `use`, `outcome=ok\|timeout` |
| `nixl.ssd_pooling.staging.exhausted` | counter | `use` |
| `nixl.ssd_pooling.staging.empty.duration` | counter (us) | Time the staging pool had no free slot |
| `nixl.ssd_pooling.metadata.lookup.duration` | histogram (us) | `provider` |
| `nixl.ssd_pooling.key.announce.duration` | histogram (us) | `observer` |
| `nixl.ssd_pooling.nixl.requests.inflight` / `.posted` | up-down counter / counter | `nixl_agent`, `backend`, `op` |
| `nixl.ssd_pooling.nixl.bytes` | counter | same |
| `nixl.ssd_pooling.nixl.request.duration` | histogram (us) | same |
| `nixl.ssd_pooling.stage.duration` / `.bytes` | histogram (us) / counter | `stage` |
| `nixl.ssd_pooling.agent.*` | gauge | One per field of `Agent.stats()` |

Volume counters count only objects that succeeded, by value length. A load counts as `local` when this Agent's disk delivered it, and as `remote` when a peer delivered it. The peer counts the same objects as `serve.load`. Stores work the same way with `store.remote` and `serve.store`.

Prometheus names look like `nixl_ssd_pooling_batch_duration_microseconds_bucket` and `nixl_ssd_pooling_load_remote_bytes_total`.

## Overhead

Metrics cost almost nothing. Tracing costs CPU in proportion to the detail level and the sampled share. These are rough development measurements (about 5% noise), not guarantees:

| Configuration | Local load, 64 KiB objects | Remote load, 1 MiB objects |
|---|---|---|
| `OTEL_TRACES_SAMPLER=always_off` (metrics only) | within noise | |
| `batch`, all traces | -3% | |
| `chunk`, all traces | -13% | -8% |
| `key`, all traces | -65% | -19% |
| `key`, 1% of traces | -6% | within noise |

Keep telemetry off for reference performance runs. To watch a load test, use `OTEL_TRACES_SAMPLER=parentbased_traceidratio` with `OTEL_TRACES_SAMPLER_ARG=0.01` to `0.1`. Metrics stay complete, and an unsampled batch creates no child spans. Use `batch` or `chunk` detail when you do not need per-key spans.

## Example

Start a collector such as `grafana/otel-lgtm` (Grafana, Tempo and Prometheus in one container). Then point the process at its OTLP/HTTP port:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://collector-host:4318 OTEL_SERVICE_NAME=nsp-owner python my_app.py
```

Find traces in Tempo with TraceQL:

| Question | Query |
|---|---|
| Slow loads | `{ name = "nixl.ssd_pooling.batch_load" && duration > 5ms }` |
| Loads that went to a peer | `{ name = "nixl.ssd_pooling.batch_load" } >> { name = "rpc LOAD_BATCH" }` |
| Slow metadata lookups | `{ name = "metadata.lookup" && duration > 5ms }` |
| Failed batches | `{ name =~ "nixl.ssd_pooling.batch_.*" && status = error }` |
| One Agent only | add `&& span.nixl.ssd_pooling.agent = "<name>"` |
