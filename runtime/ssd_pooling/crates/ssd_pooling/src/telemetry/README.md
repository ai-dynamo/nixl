# telemetry

OpenTelemetry traces and metrics for the agent. The module is a thin facade: spans, metric
instruments and the W3C trace `Context` that travels between peers. Without the cargo feature
`otel` every type is an inert no-op; with it, recording happens only while a `Session` is
alive and an OTLP endpoint is configured. While telemetry is off, an instrumentation site costs
one relaxed atomic load.

## Turning it on

Hold a `Session` for as long as telemetry should run. Sessions are reference counted per
process: the first one reads the `OTEL_*` environment and starts the exporters, the last one
dropped flushes and shuts them down.

```rust
let _session = telemetry::Session::new();
```

Telemetry is on when the crate is built with `otel`, `OTEL_SDK_DISABLED` is not `true`, and
`OTEL_EXPORTER_OTLP_ENDPOINT` (or the `_TRACES_` / `_METRICS_` variant) is set. The sampler
comes from `OTEL_TRACES_SAMPLER` / `OTEL_TRACES_SAMPLER_ARG`. `NIXL_SSD_POOLING_TRACE_DETAIL`
(`batch` | `chunk` | `key` | `native`, default `key`) selects how fine-grained the spans are;
each level includes the previous ones (`Detail`).

```rust
if telemetry::enabled() && telemetry::detail_at_least(Detail::Chunk) { /* ... */ }
```

## Spans

A `Span` ends when it is dropped. A default span (`Span::default()`) and any span started while
telemetry is off is null; every operation on it is a cheap no-op. Parents are passed
explicitly as a `Context` (there is no thread-local "current span"). A child is only created
when its parent context is valid and sampled, so an untraced request never starts a root.

```rust
let mut batch = Span::new("batch", &Context::default(), SpanKind::Internal,
                          vec![attr("keys", 3usize)], &[], start_timing());
let ctx = batch.context();               // hand to children and onto the wire

let mut chunk = telemetry::child_span(
    Detail::Chunk, "local.read", &ctx, || vec![attr("bytes", 4096u64)], start_timing());
chunk.finish("ok", false);               // sets `status`, ends the span

batch.set_int("done", 3);
batch.end();                             // or just drop it
```

The attribute closure given to `child_span`, `server_span`, `client_span` and `Span::set` runs
only when the span is really started. `server_span` / `client_span` build the two ends of a
peer request; the server side takes the remote `Context` parsed from the request's
`traceparent`:

```rust
let remote = Context::parse(header);      // Option<Context>; None if malformed
```

For the per-object `key.*` spans of a task, `KeySpans::start` creates one child per object
index and `get_mut(i)` / `context_of(i)` address them afterwards.

### Timestamps

`start_timing()` returns `Option<Instant>`: `Some` only when something will record it, so no
clock is read while telemetry is off. Pass that value as the `start` argument of spans and as
the start of metric samples. `Span::end_at(instant)` ends a span at an earlier clock reading.

## Metrics

Instruments are created once and are cheap to clone and call.

```rust
let hits = Counter::new("my.hits", "{hit}", "Cache hits");
let labels = Labels::new(&[attr("peer", "a")]);
hits.add(1, &labels);

let _gauge = GaugeRegistration::create("my.depth", "{item}", "Queue depth",
    move |o| o.observe(queue.len() as f64, &[]));   // None while telemetry is off
```

`Counter`, `UpDownCounter` and `Histogram` take pre-built `Labels`. A `GaugeRegistration`
callback runs on the metric reader thread and is removed when the registration is dropped;
drop it before the state it reads.

The agent's own instruments are grouped in `SsdPoolingMetrics` (batch durations, metadata lookups,
staging-pool waits, byte/object volumes via `VolumeTally`), `StageMetrics` (pipeline stages),
and `NixlXferMetrics` (per-transfer timing with `XferTraceInfo` describing the parent span and
key spans). Each is inert when telemetry is off, and `active()` tells whether it records.

```rust
let metrics = SsdPoolingMetrics::new("agent-0");
let mut timer = metrics.batch(BatchOp::Load);
// ... run the batch ...
timer.set_outcome("ok");   // a batch timer records only after an outcome is set
```

## Testing

With the cargo feature `otel-testing` (`otel` plus the SDK's in-memory exporters; never in a
release build), `telemetry::testing::MemorySink` routes the SDK to in-memory exporters.
Create it before the `Session`; then read back `spans()` (`FinishedSpan`) and `metric(name)`
(`MetricPoint`). The SDK and its environment are process-global, so tests that use a sink must
run one at a time.

## Rules to know

- Dropping the last `Session` shuts the SDK down and turns `enabled()` off.
- `NIXL_SSD_POOLING_TRACE_DETAIL` and the other variables are read when the first `Session` starts.
