# Telemetry (OpenTelemetry)

NIXL SSD Pooling exports traces and metrics with the OpenTelemetry Rust SDK over
OTLP/HTTP (cargo feature `otel`). It is off unless an endpoint is configured, and then costs one atomic load per
instrumentation site. Python Agents use the same native instrumentation.

## Enable

Set before the first Agent of the process is created:

| Variable | Meaning |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` (or `_TRACES_ENDPOINT` / `_METRICS_ENDPOINT`) | Collector, e.g. `http://localhost:4318`. Telemetry is enabled iff one is set and `OTEL_SDK_DISABLED` is not `true`. |
| `OTEL_METRIC_EXPORT_INTERVAL` | Milliseconds, default 5000. |
| `OTEL_SERVICE_NAME` | Default `nixl_ssd_pooling`; it wins over `service.name` in `OTEL_RESOURCE_ATTRIBUTES`, which is honoured as well. `host.name` is always set. |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | Default `parentbased_always_on`; also `always_on`, `always_off`, `traceidratio` and their `parentbased_` forms. |
| `NIXL_SSD_POOLING_TRACE_DETAIL` | `batch`, `chunk`, `key` (default) or `native`: how much the instrumentation records; each level includes the previous ones (`batch` < `chunk` < `key` < `native`); another value is reported on stderr and means `key`. |

The SDK starts with the first Agent and is flushed and shut down when the last one is
destroyed. Metrics are tagged with `nixl.ssd_pooling.agent` (the Agent name), because one process
can host several Agents. Leave telemetry off for unprofiled performance control runs.

## Metrics

All instruments carry `nixl.ssd_pooling.agent` (the Agent name), and the resource has `service.name` and
`host.name`. In Prometheus the dots become underscores, the unit adds a suffix (`_microseconds`
for the histograms, `_bytes_total`/`_total` for counters) and `nixl.ssd_pooling.agent` is the label
`nixl_ssd_pooling_agent`.

| Instrument | Type | Attributes besides `nixl.ssd_pooling.agent` |
|---|---|---|
| `nixl.ssd_pooling.staging.slots` | gauge | `state=free\|receive\|serve\|quarantined` (they add up to the pool size) |
| `nixl.ssd_pooling.staging.waiters` | gauge | `use=SERVE\|RECEIVE`: acquires suspended for a slot |
| `nixl.ssd_pooling.staging.acquire.duration` | histogram (us) | `use`, `outcome=ok\|timeout` |
| `nixl.ssd_pooling.staging.exhausted` | counter | `use=SERVE\|RECEIVE`: acquires that found no slot for their use (pool empty, or a receive held back by the reserved serve slot) and had to wait |
| `nixl.ssd_pooling.staging.empty.duration` | counter (us) | total time the pool had no free slot; added when a slot is freed, so a running empty period shows up only when it ends |
| `nixl.ssd_pooling.load.local.bytes` / `.keys` | counter | |
| `nixl.ssd_pooling.load.remote.bytes` / `.objects` | counter | `owner` |
| `nixl.ssd_pooling.serve.load.bytes` / `.objects` | counter | `requester` |
| `nixl.ssd_pooling.store.local.bytes` / `.keys` | counter | |
| `nixl.ssd_pooling.store.remote.bytes` / `.keys` | counter | `owner` |
| `nixl.ssd_pooling.serve.store.bytes` / `.objects` | counter | `requester` |
| `nixl.ssd_pooling.batch.duration` | histogram (us), admission to published result | `op=load\|store\|exists`, `status` (`SUCCESS`, `NOT_FOUND`, `ERROR`) |
| `nixl.ssd_pooling.metadata.lookup.duration` | histogram (us) | `provider=etcd\|tcpstore\|callback` |
| `nixl.ssd_pooling.key.announce.duration` | histogram (us), one observer | `observer=etcd\|tcpstore\|client` |
| `nixl.ssd_pooling.agent.retained_handles`, `.in_progress_batches`, `.registered_regions`, `.staging_free_slots`, `.staging_quarantined_slots`, `.direct_quarantined_handles`, `.key_change_callback_errors`, `.outstanding_work` | gauge | the fields of `Agent.stats()` (`AgentStats`) |
| `nixl.ssd_pooling.nixl.requests.inflight` | up-down counter | `nixl_agent`, `backend`, `op` |
| `nixl.ssd_pooling.nixl.requests.posted` | counter | same |
| `nixl.ssd_pooling.nixl.bytes` | counter (By) | same |
| `nixl.ssd_pooling.nixl.request.duration` | histogram (us), post to terminal status | same |
| `nixl.ssd_pooling.nixl.call.duration` | histogram (us), only with `NIXL_SSD_POOLING_TRACE_DETAIL=native` | `call=create\|post\|status\|release`, `backend` |
| `nixl.ssd_pooling.stage.duration` | histogram (us) | `stage` |
| `nixl.ssd_pooling.stage.bytes` | counter (By) | `stage` |

The volume counters count only objects that succeeded, by the length of the value (not of the
staging footprint). A load counts as `local` when this Agent's disk delivered it and as
`remote` for the owner that delivered it; the owner counts the same objects as `serve.load`
for the requester. Stores are symmetric: `store.remote` on the requester, `serve.store` on the
owner. `staging.slots` is read from atomics (the `serve` slots are what is neither free,
received nor quarantined, so a sample can be one slot off while a lease changes hands). The
`nixl.ssd_pooling.agent.*` gauges are the fields of `Agent.stats()`; their callback runs on the
metric reader thread and skips a sample instead of waiting for the Agent's result lock, and it
is unregistered before the Agent shuts down.

Every NIXL request the Agent posts (`NixlAsyncAgent`) is counted. `nixl_agent` names the
NIXL wrapper: `g3`, `g3-lane-N` (execute threads), `ucx`, `ucx-group-N`. `backend` is `POSIX`
or `UCX`, `op` is `READ` or `WRITE`. `call.duration` times every native NIXL call of those
wrappers, so it is only recorded at the `native` detail. The `stage` attribute takes the values: `owner_slot_wait`, `owner_read_await`, `owner_write_await`,
`requester_owner_window_wait`, `ucx_metadata_prepare`, `ucx_payload_await`,
`disk_worker_queue`, `disk_payload_await`.

Histograms have no exemplars. Find the trace of a slow batch with TraceQL instead.

## Traces

Every `batch_load` / `batch_store` / `batch_exists` / `batch_delete` starts a root span `nixl.ssd_pooling.batch_load` /
`nixl.ssd_pooling.batch_store` / `nixl.ssd_pooling.batch_exists` / `nixl.ssd_pooling.batch_delete` at admission and ends it when the result is
published (attributes `nixl.ssd_pooling.agent`, `handle`, `objects`, `bytes`, `status`). The optional
`traceparent` argument of the three calls (Rust `&str`, Python `str | None`) is a W3C
trace context that parents it; empty or invalid means a new trace. Python Agents fill it from the
current OpenTelemetry span when the `opentelemetry` package is importable and the argument is
`None`. Spans of one batch below the root (`NIXL_SSD_POOLING_TRACE_DETAIL=batch` and up):

- `agent.queue_wait` (loads and stores): the time the start of the batch's task waited on the
  single Agent thread, from the hand-over on the caller thread to the first instruction of the
  task. A gap between the batch root and its first child is this wait, for example while another
  batch is posting its peer requests.
- `metadata.lookup` (`provider=etcd|tcpstore|callback`, `keys`, `found`): the key lookup of a
  load or exists.
- `key.announce` (`keys`, `repeated`) around the key-change report of a store, with one child
  per observer: `announce.etcd`, `announce.tcpstore`, `announce.client`. Evictions have their own
  root `nixl.ssd_pooling.reclaim` (`device`, `keys`) with a `key.announce` child.

From `NIXL_SSD_POOLING_TRACE_DETAIL=chunk`:

- `local.index_lookup` (`keys`, `located`) and `local.read` / `local.store` (`items`, `bytes`).
- `nixl.xfer`: one span per posted NIXL request, from before its creation to the release of
  the request, child of `local.read` / `local.store`. Attributes: `nixl_agent`, `backend`, `op`,
  `descriptors`, `bytes`, `status` (NIXL status name), `create_us`, `post_us`, `idle_us` (waiting for completion), `release_us`,
  `status_polls` (`getXferStatus` calls) and, for requests that ran on an execute lane,
  `queue_wait_us`. The native calls themselves stay histograms (`native` detail).

From `key` (default): per object `key.load` / `key.store` (`ns`, `key`, printable and cut to 64
bytes, else hex, `bytes`, `source=local|remote|none`, `status`). A local hit has a child
`key.ssd_read` / `key.ssd_write` that starts and ends with its `nixl.xfer` request and carries a
span link to it (several objects of one batch share a request). Remote objects get
`source=remote`; the requests that serve them are below.

Spans cost a few microseconds each on the Agent thread: `key` records two spans per object, so
use it for debugging or with a sampler (`OTEL_TRACES_SAMPLER=parentbased_traceidratio`, an
unsampled batch creates no child spans). Keep telemetry off for reference performance runs.

Tasks get the parent context passed explicitly; a task started without one (a unit test) creates
no spans.

## Distributed traces

A request to another Agent carries the context of its `rpc` span ([peer RPC](rpc.md)), so one
trace spans both processes. Give the processes different `OTEL_SERVICE_NAME`s (or
`OTEL_RESOURCE_ATTRIBUTES`) to tell them apart in the UI. Requester, below the batch root:

```text
remote.load (rounds)                      / remote.store (objects)
└─ remote.owner (owner, objects, bytes)
   └─ remote.request (owner, objects, bytes, status, retry_split)   one per peer request
      ├─ owner_window.wait · staging.acquire (use=RECEIVE, outcome) · staging.copy   (load, chunk)
      └─ rpc LOAD_BATCH / STORE_BATCH / EXISTS_BATCH (CLIENT)  ── context on the wire ──┐
owner process:                                                                          ▼
nixl.ssd_pooling.serve_load (SERVER: requester, objects)  / nixl.ssd_pooling.serve_store / nixl.ssd_pooling.serve_exists
(delete and disk-stats requests have their own server spans, `nixl.ssd_pooling.serve_delete` and
`nixl.ssd_pooling.serve_disk_stats`)
├─ local.index_lookup · staging.acquire (use=SERVE, outcome)                                 (chunk)
└─ group (index, objects, bytes) ── per ~pipeline_group_bytes
   ├─ ssd_to_staging ── nixl.xfer (g3 reads)
   └─ staging_to_network ── nixl.xfer (UCX write, nixl_agent=ucx|ucx-group-N); ucx.prepare if
                            the requester's metadata had to be imported
serve_store: staging.acquire · read_from_requester ── nixl.xfer (UCX read) ·
             store_from_slot ── local.store, key.announce
```

From `key` detail every object also has its own phases. On the requester: `key.remote` (`owner`,
`status`, a link to its `remote.request`) below `key.load` / `key.store`, covering the object's
request, with `key.staging_copy` below it. On the owner, each `LOAD_BATCH` / `STORE_BATCH` object
names the requester's key span, so the owner records spans in the requester's trace below that
`key.load` / `key.store` span (the requester's span id travels with the object): `key.ssd_to_staging`
and `key.staging_to_network` for a load, `key.network_to_staging` and `key.staging_to_ssd` for a
store. Like `key.ssd_read`, each starts and ends with the `nixl.xfer` request that moved its object
(the g3 or UCX request of its group) and links to it, so several objects of a group share one
timing.

`remote.*`, `rpc` and `serve_*` are recorded from `batch` detail, the rest from `chunk`. A
`nixl.ssd_pooling.serve_*` span exists only for a sampled incoming context, so a peer that does not
trace makes no root spans on the owner; the owner's sampler is not consulted.

## Quick start (otel-lgtm)

[`tools/telemetry`](../tools/telemetry/README.md) runs `grafana/otel-lgtm` (Grafana, Tempo,
Prometheus and an OpenTelemetry Collector in one container) with the NIXL SSD Pooling dashboard
provisioned. On the host that collects:

```sh
docker compose -f tools/telemetry/compose.yaml up -d
```

Point the Agents at it (the OTLP/HTTP port 4318; from another host use its name), and open
Grafana through an ssh tunnel:

```sh
OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector-host>:4318 OTEL_SERVICE_NAME=nixl_ssd_pooling-owner \
    ./target/release/examples/serve NAME PATH --etcd http://<etcd-host>:2379
ssh -L 3000:localhost:3000 <collector-host>   # then http://localhost:3000/d/nixl_ssd_pooling (Grafana default login admin/admin)
```

The dashboard is templated by host (`host_name`) and Agent (`nixl_ssd_pooling_agent`); its sections are
staging occupancy and waiters, NIXL requests per `nixl_agent`, load and store volume (local
against remote, served per requester), batch/lookup/announce latency with heatmaps, the
`Agent.stats()` gauges, and Tempo tables of slow traces. The Prometheus names are
`nixl_ssd_pooling_staging_slots`, `nixl_ssd_pooling_nixl_requests_posted_total`,
`nixl_ssd_pooling_batch_duration_microseconds_bucket`, `nixl_ssd_pooling_load_remote_bytes_total`, ...

TraceQL (Grafana > Explore > Tempo, query type TraceQL):

| Question | Query |
|---|---|
| One request's tree | open the trace id of a table row; or `{ trace:id = "<32 hex>" }` |
| Slow loads | `{ name = "nixl.ssd_pooling.batch_load" && duration > 5ms }` |
| Loads that went to a peer | `{ name = "nixl.ssd_pooling.batch_load" } >> { name = "rpc LOAD_BATCH" }` |
| Slow owner network writes | `{ name = "staging_to_network" && duration > 2ms }` |
| Slow metadata lookups | `{ name = "metadata.lookup" && duration > 5ms }` |
| One Agent only | add `&& span.nixl.ssd_pooling.agent = "<name>"` |
| Failed batches | `{ name =~ "nixl.ssd_pooling.batch_.*" && status = error }` |

A trace id you already have (a Python application span's, or `ssd_pooling.Agent`'s
`traceparent` argument) opens in the same view: batches started with a `traceparent` carry its trace id.

## Overhead

Tracing costs CPU on the Agent thread; metrics almost nothing. Throughput relative to
telemetry off, measured with `benchmark/basic/bench_load.py` on one host (short runs, roughly
5% noise, a development measurement and not a guarantee):

| Configuration | local load, 64 KiB objects, 2 disks | remote load, 1 MiB objects |
|---|---|---|
| metrics only (`OTEL_TRACES_SAMPLER=always_off`) | within noise | |
| `batch`, every trace sampled | -3% | |
| `chunk`, every trace sampled | -13% | -8% |
| `key`, every trace sampled | -65% | -19% |
| `key`, 1% of the traces | -6% | within noise |

Hence:

- Keep telemetry off (no `OTEL_EXPORTER_OTLP_ENDPOINT`) for reference performance runs and
  control runs. The benchmark orchestrators only forward `OTEL_*` and `NIXL_SSD_POOLING_TRACE_DETAIL`
  to the processes when you set them.
- For load tests that you want to watch, sample: `OTEL_TRACES_SAMPLER=parentbased_traceidratio`
  with `OTEL_TRACES_SAMPLER_ARG=0.01` to `0.1` keeps the metrics complete (they do not depend on
  sampling) and records a tenth or a hundredth of the traces. An unsampled batch creates no
  child spans.
- Use `NIXL_SSD_POOLING_TRACE_DETAIL=batch` (or `chunk`) when the per-key spans are not needed;
  `native` adds a histogram observation to every native NIXL call.

## Build

The cargo feature `otel` (`--features ssd_pooling/otel` at the workspace root, `--features otel`
for `-p ssd_pooling` / `-p ssd_pooling_py`; the wheels are built with it, see
`tools/add_ssd_pooling.py`). The OpenTelemetry crates (`opentelemetry`, `opentelemetry_sdk`,
`opentelemetry-otlp` with HTTP/protobuf over a blocking `reqwest` client, no TLS) come from
crates.io and are linked statically into `_native`, which gains no shared dependency. Without
the feature telemetry compiles to no-ops. Export is OTLP/HTTP without TLS (`http://` endpoints).

## Internals

`crates/ssd_pooling/src/telemetry` is the only API (see its
[README](../crates/ssd_pooling/src/telemetry/README.md)); only `sdk.rs` uses the OpenTelemetry crates:

- `Session`: ref-counted, held by every Agent; owns the SDK lifetime.
- `Context`: W3C trace context with `traceparent()` / `parse()`; it is also what travels on
  the peer wire.
- `Span`: movable and nullable, takes its parent `Context` explicitly (and optionally an
  earlier start time). The tasks of one Agent interleave on one thread, so there is no
  thread-local current span. `child_span()` starts a child only at the given detail level under
  a valid, sampled parent.
- counters, histograms and gauge registrations (`metrics.rs`): created once per name and
  process, null (free) while telemetry is off. The NIXL and stage metrics are in `metrics.rs`
  as well.

Tests read spans and metrics from in-memory exporters (`telemetry::testing`, with the feature
`otel-testing`).
