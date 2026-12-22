# NIXL Tracing System

## Overview

The NIXL tracing system (`nixl::trace`) records **named, timed spans** around NIXL
operations and routes them to one or more tracing backends. A single set of call
sites inside NIXL fans out to **every active backend at runtime**, so adding a new
backend never changes the call sites.

Tracing **ships as separate, on-demand `.so` plugins** — loaded by `nixlPluginManager`
exactly like NIXL's data backends and telemetry exporters: the **tracing core**,
`libtrace_core.so`, and one plugin per backend. `libnixl` keeps only the call sites and
the glue that loads them, so the core and a backend's (often heavy) optional dependency
are `dlopen`'d only when tracing is actually requested.

The first backend is **NVTX** (NVIDIA Tools Extension), which makes NIXL operations
visible as ranges on an [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/)
timeline; it ships as `libtrace_backend_nvtx.so`. Additional backends (e.g. MLCommons
**Chakra** execution traces) are planned and plug into the same call sites.

Tracing is independent of the [telemetry](telemetry.md) system: telemetry collects
numeric metrics/events, while tracing records spans/markers for profiling and
execution-trace tools.

## Architecture

- **`nixl::trace::Tracer`** — a composite tracer **owned by each `nixlAgent`** (no
  singleton; injected into call sites). One `beginSpan()`, `beginContextSpan()`,
  `emitSpan()`, `emitContextSpan()` or `emitEvent()` call fans out to every active
  backend.
- **`nixl::trace::Span`** — a move-only handle returned by `beginSpan()` and
  `beginContextSpan()`. It forwards attributes to each backend span and
  **ends them all on destruction** (RAII), so a span covers the scope in which it is
  declared.
- **`emitSpan()` / `emitEvent()`** — record a span or a point event after the fact,
  with its times, trace identity, kind and typed attributes passed explicitly instead
  of taken from the clock and the active correlation scope. They are for records
  timed elsewhere or reported from another thread, such as the backend phases below.
  Times are `nixlTime` microseconds on `std::chrono::steady_clock`
  (`nixlTime::getUs()`), not a wall clock; a backend that needs wall-clock time
  converts at export. NVTX can draw only at the moment of the call, so it draws both
  as zero-length ranges there, and an emitted span carries its times as the
  `nixl.start_us` and `nixl.end_us` attributes.
- **`beginContextSpan()` / `emitContextSpan()`** — begin, or record after the fact, the
  span that a trace context identifies, rather than a span inside the active correlation
  scope's context as `beginSpan()` does; like `emitSpan()`, they take the trace identity,
  its context and request id, explicitly, and the span's parent is the context's
  `parentSpanId`, when set. Every other span and event names its context's span id as its
  parent.
- **`nixl::trace::Scope`** — an RAII guard the agent opens around a request's
  creation, each of its posts and its release, when that call's trace identity is
  sampled. It makes the identity current on the calling thread, so the spans opened
  meanwhile take it, and hands its context to every backend while it lasts, which makes
  it the active correlation scope.
- **`TraceBackend` / `SpanBackend`** — the backend interfaces. Each backend
  implementation provides them.
- **Backend plugins** — each backend is a `libtrace_backend_<name>.so` that exports
  `nixl_trace_plugin_init()` returning a `nixlTracePlugin` (a `create_backend`
  factory + api version). `nixl::trace::loadTracePlugin()` `dlopen`s them on demand by
  the `libtrace_backend_` prefix through `nixlPluginManager::loadPlugin()`, from the same
  plugin directories as data backends and telemetry exporters. The plugin contract lives
  in `src/core/tracing/api/trace_plugin.h`.
- **`Kind`** — the operation kind attached to a span or event. It selects an NVTX
  color and maps 1:1 onto the Chakra `NodeType` vocabulary:
  `Generic`, `Compute`, `MemoryR`, `MemoryW`, `CommSend`, `CommRecv`, `CommColl`,
  `Metadata`.

`nixl::trace` is an **internal NIXL core API**: none of its headers, under
`src/core/tracing/api/`, are installed. The agent's glue, which reads the environment and
loads the plugins, is compiled into `libnixl` from `src/core/tracing/core/`, and the
implementation is the tracing core plugin, built from `src/plugins/tracing/core/`. Core
code that traces includes `tracing/api/tracing.h`, which holds only the call-site macros, the
record vocabulary (`Record` and `Kind`, from `tracing/api/record.h`, which plugins
share), a request's trace state (`Traceable`, which also holds the tracer, and `CallScope`,
through which an API call hands it the tracer and the application's context), the helpers
that read a call's trace options and a request's trace info, `Scope`, and
the tracer from `makeAgentTracer()`, the `Tracer` interface of `tracing/api/tracer.h`,
whose `makeSink()` gives a backend its sink; what they expand into, `Span` included, is
under `tracing/api/detail/`. Data plugins include `tracing/api/phase_sink.h` (see
[Backend phases](#backend-phases)), and trace backends `tracing/api/trace_backend.h`,
the `TraceBackend` interface, and the plugin contract, `tracing/api/trace_plugin.h`. The
tracer itself (`tracing/core/trace.h`), the sink and the wire codec are seen only by
tracing and its tests. Only NIXL core instruments it today; because internal→public is a
non-breaking change, it can be promoted to a public header later if an external consumer
appears.

## Two gates: build/packaging and runtime

A backend is active only when its plugin is **both built (packaged) and requested at
runtime**.

### Build / packaging (which backend plugins are built)

| Meson option | Description | Default |
| ------------ | ----------- | ------- |
| `with_trace` | Build the tracing facade (defines `NIXL_TRACE_ENABLED`) | `true` |
| `trace_backends` | Comma-separated backend plugins to build, e.g. `nvtx` | `nvtx` |

- With `-Dwith_trace=false` no tracing is compiled: the facade's sources leave `libnixl` and
  `libnixl_build`, every hook the agent calls is an empty inline stub, a request holds no
  trace state and no backend gets a trace sink, so UCX records no phase. The API stays and does
  nothing: `getXferTraceInfo()` returns `NIXL_ERR_NOT_FOUND`, and a supplied
  `trace.context` is ignored, though a post given only one still keeps its notification.
  An agent asked to trace, by `NIXL_TRACE_BACKENDS` naming a backend or by running under
  Nsight Systems, logs one warning that nothing is traced. UCX notifications go out in the
  older format, and a peer's trace tags are skipped.
- The tracing core builds as `libtrace_core.so` under `src/plugins/tracing/core/`,
  installed alongside the other NIXL plugins; a package that ships tracing ships it too.
  An agent asked to trace without it logs one warning and traces nothing.
- Each requested backend builds a `libtrace_backend_<name>.so` under
  `src/plugins/tracing/<name>/`, installed alongside the other NIXL plugins. A
  backend with an unmet dependency (e.g. NVTX without the CUDA-toolkit `nvtx3`
  headers) is silently skipped so the build stays green.

### Runtime (which installed backends the caller activates)

Runtime selection is **environment-only**, via the `NIXL_TRACE_BACKENDS` variable.
There is intentionally **no** `nixlAgentConfig` field for it, so adding tracing does
not change the public config struct's size/layout (ABI safety).

| Source | Description |
| ------ | ----------- |
| `NIXL_TRACE_BACKENDS` env var | Comma-separated backends to activate, e.g. `NIXL_TRACE_BACKENDS=nvtx` (empty/unset = tracing off) |

```bash
# Activate the NVTX backend (affects every nixlAgent created afterwards):
export NIXL_TRACE_BACKENDS=nvtx
```

The variable is read when the agent is constructed, so set it before creating the
`nixlAgent`. The agent then loads the tracing core, `libtrace_core.so`, once per process,
and each requested name as `libtrace_backend_<name>.so`, both through
`nixlPluginManager`, and the core builds the agent's tracer over those backends. If the
requested set is empty (or the core or every requested plugin is missing, or none has
anything to record to, see "NVTX without a profiler"), the agent holds no tracer and
call sites take a cheap null-check branch — no `dlopen`, no allocation.

#### Auto-enable under Nsight Systems

When `NIXL_TRACE_BACKENDS` is **unset**, NIXL auto-enables the **NVTX** backend if it
detects that the process is running under Nsight Systems — so a profiled run produces a
timeline without anyone setting the variable by hand. Detection keys off
`NVTX_INJECTION64_PATH`, which `nsys` injects into the environment of the process it
profiles (it is **not** set merely because `nsys` is installed). Outside an `nsys` run
the agent stays inert (no plugin load, no NVTX domain).

Auto-enabling NVTX under nsys is **additive**: it never suppresses a backend you
requested explicitly. The only hard override is a set-but-empty value, which
forces tracing off. Selection when the agent is constructed:

| `NIXL_TRACE_BACKENDS` | Running under nsys | Active backends |
| --------------------- | ------------------ | --------------- |
| set, non-empty (e.g. `chakra`) | no | as listed (`chakra`) |
| set, non-empty (e.g. `chakra`) | yes | as listed **plus** `nvtx` (`chakra,nvtx`; deduplicated) |
| set but empty (`NIXL_TRACE_BACKENDS=`) | either | none (explicit "off" beats auto-enable) |
| unset | yes | `nvtx` |
| unset | no | none |

So `nsys profile ... ./app` needs no NIXL-specific flags to get an NVTX timeline
(and still records any other backend you asked for), while `NIXL_TRACE_BACKENDS=`
force-disables tracing even under a profiler.

#### NVTX without a profiler

NVTX records reach only a profiler attached to the process; with none, they go nowhere.
When the agent is constructed the NVTX backend checks whether NVTX created its domain,
which happens only under a profiler, and without one it is not activated. With no other
backend active, `NIXL_TRACE_BACKENDS=nvtx` then leaves the agent with no tracer: tracing
costs nothing at any sampling ratio, requests carry no trace identity (`getXferTraceInfo`
finds none) and notifications carry no trace tags. `NIXL_TRACE_NVTX_WITHOUT_PROFILER=1`
activates the backend anyway, so tests can exercise the traced paths without a profiler.

#### Sampling

| Source | Description |
| ------ | ----------- |
| `NIXL_TRACE_SAMPLE_RATIO` env var | Fraction of requests marked as sampled: `0` (off) or a number in `[2^-56, 1]`. Empty is an explicit off; when unset, the variable below decides |
| `OTEL_TRACES_SAMPLE_RATIO` env var | Fallback used only when the NIXL variable is unset; Dynamo's variable, read so a NIXL inside Dynamo inherits its ratio. When both are unset, every request is sampled, as in Dynamo |

The ratio applies to the trace contexts the agent generates, so it does nothing
on its own: with no backend active — no `NIXL_TRACE_BACKENDS`, no nsys — the
agent creates no contexts, and setting only the ratio produces nothing to see.
A request created under an application's trace context, or a post or notification given
one (see "Joining an application's trace"), takes that context's sampled flag instead, so the
ratio does not apply to it.

The decision is head-based: it is taken once, when the agent creates the trace
context for a request, and derives from that context's own trace id, so it is
stable per request and every peer inspecting the same context agrees with it.
A request is sampled when the random part of its trace id falls in the top
`ratio` of the range, which is the OpenTelemetry consistent-probability rule: a
later phase sampling at a lower ratio thins what NIXL kept instead of discarding
all of it. The sampled flag is also what decides whether a context crosses the
wire: UCX carries only sampled contexts to the remote agent.

Only a sampled request is recorded: its `nixl::xferReq` span, its creation, post and
release spans, its `nixl::xfer.complete` and `nixl::xfer.error` events and its backend
phases. An
unsampled request records nothing, except a post given a sampled context of its own
(see "Joining an application's trace"), so the requests a ratio below `1` skips cost
only their sampling decision and a few calls into the tracing core per post. Calls that
belong to no request, such as registration,
connections, metadata and notifications, are recorded whenever a backend is
active, except a notification given an unsampled context.

A value that is neither `0` nor a number in `[2^-56, 1]` makes agent
construction fail, whether or not tracing is otherwise enabled, rather than
silently sampling nothing. `2^-56` is OpenTelemetry's minimum probability and
means one trace in every value 56 bits can express; anything smaller and
nonzero cannot be represented, so it is rejected instead of quietly behaving
like `0`. The
same is not true of `OTEL_TRACES_SAMPLE_RATIO`, which NIXL does not own: a bad
value there is warned about and ignored. Note that in a `.nixl.cfg` file the
value must be quoted (`NIXL_TRACE_SAMPLE_RATIO = "0.25"`), since it is read as a
string.

## Instrumented operations

The following Agent operations emit spans or events (more will be added in later
backends/PRs):

| Span / event | Kind | Attributes |
| ------------- | ---- | ---------- |
| `nixl::registerMem` | `MemoryW` | `mem_type` |
| `nixl::deregisterMem` | `Generic` | `mem_type` |
| `nixl::makeXferReq` | `Generic` | `desc_count`, `nixl.xfer_request_id`, `nixl.xfer_execution` |
| `nixl::createXferReq` | `Generic` | `remote_agent`, `desc_count`, `nixl.xfer_request_id`, `nixl.xfer_execution` |
| `nixl::postXferReq.write` | `CommSend` | `remote_agent`, `bytes`, `nixl.xfer_request_id`, `nixl.xfer_execution`, `nixl.status` |
| `nixl::postXferReq.read` | `CommRecv` | `remote_agent`, `bytes`, `nixl.xfer_request_id`, `nixl.xfer_execution`, `nixl.status` |
| `nixl::xfer.complete` | `Metadata` (event) | `nixl.xfer_request_id`, `nixl.xfer_execution` |
| `nixl::xfer.error` | `Metadata` (event) | `nixl.xfer_request_id`, `nixl.xfer_execution`, `nixl.status`; `nixl.backend_status_code`, `nixl.backend_status_name` when the backend reports them |
| `nixl::releaseXferReq` | `Generic` | `nixl.xfer_request_id`, `nixl.xfer_execution`, `nixl.status` |
| `nixl::cancelXferReq` | `Generic` | `nixl.xfer_request_id`, `nixl.xfer_execution` |
| `nixl::xferReq` | `Generic` | `nixl.xfer_request_id`, `nixl.xfer_execution` |
| `nixl::makeConnection` | `Generic` | `remote_agent` |
| `nixl::genNotif` | `Metadata` | `remote_agent` |
| `nixl::getNotifs` | `Metadata` | - |
| `nixl::loadRemoteMD` | `Metadata` | - |
| `nixl::fetchRemoteMD` | `Metadata` | `remote_agent` |
| `nixl::prepMemView` | `MemoryR` | `mem_type`, `desc_count` |
| `nixl::releaseMemView` | `Generic` | - |

Each name and its kind come from `nixl::trace::Record` in `tracing/api/record.h`, the one
list of the agent's records and the backends' phases and spans. A call site names its
record, such as `NIXL_TRACE_SCOPE(span, tracer, nixl::trace::Record::RegisterMem)`, and
a request records its completion and errors itself, with
`traceable().trace(nixl::trace::Record::XferComplete)`. NVTX registers the names in the
list's order and finds a record's handle by its position. Attribute keys come from one
list too, the `nixl::trace::AttributeKey` enum in `tracing/api/attribute_key.h`;
`toStringView()` gives the name a backend records, such as `bytes` for `AttributeKey::Bytes`.

`nixl::getNotifs` is recorded only by a call that returns notifications, so polling an
empty queue records nothing; it is emitted when the call returns, with its start and end
times.

`nixl::makeXferReq` and `nixl::createXferReq` start once the call has built its
request, so a call refused before that, such as one with descriptor lists of different
lengths, records nothing; a call that fails later, in the backend's `prepXfer`, records
its span. Likewise `nixl::postXferReq.write` and `nixl::postXferReq.read` start once
the post has passed `postXferReq`'s checks, so a call they refuse, such as a repost
refused with `NIXL_ERR_REPOST_ACTIVE`, records nothing.

Spans cover the synchronous call only; the `nixl::xfer.complete` event is emitted
once per completed post, by the first call that sees the transfer complete:
`postXferReq` when the backend completes it at once, and otherwise `getXferStatus`,
a repost of the same request, or `releaseXferReq`. How a backend renders attributes is
backend-specific and documented with each backend (e.g. NVTX attaches attributes as
typed payloads on the range via `nvtxRangePopPayload`).

A post that fails records one `nixl::xfer.error` event instead, by the first call that
sees the failure: `postXferReq` when the backend fails it at once, and otherwise
`getXferStatus`, a repost of the same request, or `releaseXferReq`. Once its end is
seen, each post that took an execution number has exactly one of the two.
`nixl.status` is the native `nixl_status_t`: on a `postXferReq` span the call's return;
on `nixl::xfer.error` the failure; on `nixl::releaseXferReq` the call's return. When the
backend reports its own status for the failure (in its request handle's
`nixlBackendReqH::backendStatus`; UCX does, with the `ucs_status_t` and its
`ucs_status_string()`), `nixl::xfer.error` also carries it, as `nixl.backend_status_code` and
`nixl.backend_status_name`; the agent reads it only for a sampled post. Each
release attempt is a span of its own, inside the request's
context and carrying its latest post's execution number, so a release refused with
`NIXL_ERR_REPOST_ACTIVE` and its retry are two records.

A sampled request is itself a span, `nixl::xferReq`: the span its trace context
identifies, from the request's creation until it is freed by a `releaseXferReq` that
succeeds, or by a creation that fails after building it. It is emitted then, with its
latest post's execution number, and its creation, cancel and release spans are inside
its context.

For a sampled request, each `postXferReq` span is the span that its post's trace context
identifies (see "Backend phases"): a span id of its own, whose parent is the request's
span. The post's `nixl::xfer.complete` and backend phases and the receiver's
`nixl::notif.received` name it as their parent, even after it has ended, so every record
of the request descends from its `nixl::xferReq`. A post given an application's context
of its own is the exception (see "Joining an application's trace").

### Request id and execution number

While tracing is active, each sampled request gets a request id when `createXferReq` or
`makeXferReq` creates it, and an unsampled one with its first post given a sampled context
of its own: 63 random bits, fixed for the request's life and recorded as
`nixl.xfer_request_id`. Each post that passes `postXferReq`'s checks and reaches the
backend takes the request's next execution number, `nixl.xfer_execution`, starting at 1,
whether or not the backend then fails it; an unsampled request's posts take one only when
they are recorded. A post rejected before that takes none. A post's `nixl::xfer.complete`
carries the same pair as its span. Both are recorded as `int64_t` attributes; 63
bits keep every id positive. A receiver keeps any non-zero id it receives: a NIXL 1.6
sender draws from all 64 bits, so about half its ids read as negative attributes,
though its NVTX payloads still match. With no tracing backend active, a request has
neither. A drawn id is never 0: if the agent's random source fails while drawing it,
the request has neither an id nor a trace context and records nothing. If it fails while
drawing a post's or a notification's span id, that post or notification records nothing
and carries no context, rather than reuse its parent's span id. Both are
attributes, which UCX also carries to the receiver (see "Backend phases"), and the
request id is also the NVTX payload on both sides (see "Correlation").

Backend phases carry the pair too: the agent records the phases a backend reports for a
post under that post's identity (see "Backend phases"). UCX's sender phases carry it,
and so does the receiver's `nixl::notif.received`, which reads it from the notification,
so the records of both sides join on the pair.

An application reads a request's identity with `nixlAgent::getXferTraceInfo()` from
creation until `releaseXferReq`, for a request from `createXferReq` or `makeXferReq`,
but not while another thread posts or releases that request. It returns the request id,
the execution number of the latest post that took one (0 before any) and that post's
trace context as a W3C `traceparent`: the values that post's records carry. Before any
post the `traceparent` is the request's own; each post of a sampled request has one of
its own. A post refused by `postXferReq`'s checks changes none of the three. A request
without an id, such as one created while no tracing backend is active or an unsampled one,
returns `NIXL_ERR_NOT_FOUND`, and so does any request whose latest post was not recorded;
the getter never enables tracing.
From Python, `nixl_agent.get_xfer_trace_info(handle)` returns the same three as a
`nixlXferTraceInfo` (`requestId`, `execution`, `traceparent`), or `None` when the
request has no identity, its latest post was not recorded or the handle has been released.

From Rust, `XferRequest::get_trace_info()` returns `Ok(Some(XferTraceInfo))` with
`request_id`, `execution` and `traceparent`, or `Ok(None)` when the request has no
identity.

### Joining an application's trace

An application joins a request to its own trace by passing its span's trace context to
`createXferReq` or `makeXferReq` in `nixl_opt_args_t::trace.context`, either as a W3C
`traceparent` or as the 26-byte record UCX carries: byte 0 the version (1), byte 1 the
flags, bytes 2–17 the trace id and bytes 18–25 the span id. The request's span,
`nixl::xferReq`, then takes that trace id and flags, a span id of its own and the
application's span as its parent, so the request's records, and the receiver's, join
the application's trace. The context's sampled flag decides whether the request is
traced; `NIXL_TRACE_SAMPLE_RATIO` applies only to the contexts NIXL draws itself. A
value of neither form is ignored, so the request draws its own context, and the agent
logs the first such value at WARN. With no tracing backend active, the field is
ignored.

An application can also pass a context to `postXferReq`, for that post alone: its span
then takes that trace id and flags, a span id of its own and the supplied span as its
parent instead of the request's, and the supplied sampled flag decides whether the post
is traced, whether or not the request is. The receiver's records of that post join the
same trace. A later post without a context is under the request's span again.

`genNotif` takes a context too: its `nixl::genNotif` span then gets a span id of its own
under the supplied span, UCX carries that context as the notification's `tctx` tag
without `treq`, since a notification has no request, and the receiver's
`nixl::notif.received` names it as its parent. An unsampled context records and sends
nothing; without one, `genNotif` records its span as before, and the notification
carries no context.

From Python, `initialize_xfer`, `make_prepped_xfer`, `transfer` and `send_notif` take it
as the `traceparent` entry of their `trace` dict, the W3C headers as OpenTelemetry's
`inject()` writes them, ignoring any other entry; from Rust, `OptArgs::set_trace_context`
sets it for any of the four calls. A post whose options carry only a context or baggage
keeps the request's notification, as any options do that carry no notification of their
own; one they carry replaces it, for that post and every later one.

### An application's baggage

An application can pass its W3C `baggage`, the key/value pairs it propagates with its
trace, in `nixl_opt_args_t::trace.baggage` to the same four calls. NIXL records it
verbatim as the `nixl.baggage` attribute of the request's spans, of each post's
`nixl::postXferReq.write` or `.read` and of `nixl::genNotif`; a post without baggage of
its own takes the request's. UCX sends a post's or notification's baggage in a `tbag`
tag (see "Backend phases"), and the receiver records it on `nixl::notif.received`.
Only a sampled request, post or notification records or sends it, and `genNotif` only
under a sampled context of its own. NIXL accepts up to 8192 bytes of printable ASCII;
anything else is ignored, and the agent logs the first such value at WARN. From Python the
four calls take it as the `baggage` entry of their `trace` dict; from Rust,
`OptArgs::set_trace_baggage` sets it.

### Where a backend's trace state comes from

The agent hands each backend its trace sink once, as `nixlBackendInitParams::traceSink`
when `createBackend` constructs the engine, null while no tracer is active. Around the
calls that carry tracing it opens a `nixl::trace::Scope`, which makes the call's
identity current on that thread, and a backend reads it from its sink:

- The sink's `currentIdentity()` returns the identity of the call only while a
  sampled `prepXfer` or `postXfer`, a sampled request's `releaseXferReq` (its `checkXfer`
  and `releaseReqH`) or `cancelXferReq` (its `cancelXfer`), or a `genNotif` given a
  context, runs on the calling thread, so a backend that needs it later, at completion
  or on another thread, copies it during the call.
- Outside those calls, on any other thread, or during another agent's call, it returns
  null, as it does inside a `genNotif` without a context or an unsampled request's call,
  even one made during another call of its own agent. Reading it at the wrong time is not
  an error, so a mistake shows only as a call that is not traced.

### Backend phases

A backend reports the phases of a post through the post's request callback: the agent
passes it as `nixl_opt_b_args_t::callback` for every sampled post, as it does for a post
given a completion monitor, and the backend calls
`nixlBackendReqCallback::phaseChanged(phase, status)` as the post reaches each phase,
from any thread, before the post's `completed()`. The agent records each reported phase
under the post's identity through the backend's trace sink, so the backend keeps no trace
state for the post; a phase reported with a status other than `NIXL_SUCCESS` also carries
it as `nixl.status`. A backend can also record a phase of its own work through its
`nixlBackendTraceSink`, which it takes from `nixlBackendInitParams::traceSink` when
`createBackend` constructs it, as UCX does for `nixl::notif.received`. Core records
each phase as a point event through `emitEvent()`, at the time it is reported or the
plugin's timestamp, under the post's context or the one the plugin passed, so the event
keeps its time whichever thread reports it. The event carries `nixl.backend` (the
recording backend's type), `nixl.phase.timestamp_us` (the `nixlTime` reading),
`nixl.phase.label` when the plugin supplied one, and any plugin-supplied
attributes. A phase recorded for a request also carries the request's
`nixl.xfer_request_id`, which correlates it like the agent's own spans, and, when
it belongs to a post, that post's `nixl.xfer_execution`; either is left out when
the plugin passes 0. When every active tracing backend times its records itself,
as NVTX does, no clock is read for an agent event, a reported phase or a phase a plugin
records through `nixlBackendPostTrace::record()`: its timestamp is 0 and the event
carries no `nixl.phase.timestamp_us`. Spans keep their times. The phase
vocabulary is closed so that timelines stay comparable across backends,
and each phase has a fixed kind. A notification's two ends are `CommSend` and
`CommRecv`, so a backend that builds a graph can pair them; the other phases are
`Metadata`, since whether a wire phase sends or receives depends on the
operation:

| Name | Phase enumerator | Kind | Meaning |
| ---- | ---------------- | ---- | ------- |
| `nixl::submit` | `SUBMIT` | `Metadata` | the backend accepted the operation |
| `nixl::wire.submitted` | `WIRE_SUBMITTED` | `Metadata` | handed to the transport |
| `nixl::wire.completed` | `WIRE_COMPLETED` | `Metadata` | transport signalled completion, or a failure with its `nixl.status` |
| `nixl::notif.sent` | `NOTIF_SENT` | `CommSend` | notification posted to the wire |
| `nixl::notif.received` | `NOTIF_RECEIVED` | `CommRecv` | notification observed locally |
| `nixl::remote.observed` | `REMOTE_OBSERVED` | `Metadata` | the peer's side was observed |
| `nixl::phase` | `OTHER` | `Metadata` | generic escape hatch; the plugin's label becomes the event name |

A backend records an interval with `recordSpan`, from its own closed vocabulary,
`nixl_trace_span_t`, with the transfer's direction, a start and an end time on
the same clock, and the same context, request id, execution number and
attributes as a phase. Core records it as a span from the start to the end under
its record's name and kind: `nixl::wire.inflight.write` is `CommSend`,
`nixl::wire.inflight.read` is `CommRecv` and an unlabeled `nixl::span` is `Generic`,
while a span the plugin names with a label is `CommSend` for a write and `CommRecv`
for a read. It counts a span that fails to record in
`agent_trace_phases_dropped_total`, as it counts a phase. The span
carries a phase's attributes, except that its label is `nixl.span.label` and
there is no `nixl.phase.timestamp_us`: the start and end the plugin passes
become the span's start and end times (in NVTX, `nixl.start_us` and
`nixl.end_us`).

| Span | `nixl_trace_span_t` | Interval |
| ---- | ------------------- | -------- |
| `nixl::wire.inflight.write`, `nixl::wire.inflight.read` | `WIRE_INFLIGHT` | the transfer in flight, from `submit` to `wire.completed`, named for its direction |
| `nixl::span` | `OTHER` | escape hatch; the plugin's label becomes the span name |

The sink interface is internal (`src/core/tracing/api/phase_sink.h`, not an
installed header), and so is the phase vocabulary: the installed `backend_aux.h` only
declares `nixl_trace_phase_t` for `phaseChanged()`, so only in-tree plugins can report or
record phases. UCX reports `nixl::submit`, `nixl::wire.submitted`, `nixl::wire.completed`
and `nixl::notif.sent` and records `nixl::notif.received`, described below; libfabric's
phases come in later PRs.

Recording a phase never fails the transfer: if the trace backend throws, the
phase is dropped and the first drop per backend is logged. With telemetry
enabled, drops are also exported as `agent_trace_phases_dropped_total`, subject
to the same per-metric filter as every other metric (see
[telemetry](telemetry.md)).

A backend also sees the trace identity of the request it is executing, from its
sink's `currentIdentity()` while `prepXfer` and `postXfer` run, while a sampled
request's `releaseXferReq` calls `checkXfer` and `releaseReqH`, and while its
`cancelXferReq` calls `cancelXfer` (see "Where a
backend's trace state comes from"): the agent opens a `nixl::trace::Scope` around each
when the request or post is sampled, and the pointer is null outside one, as for an
unsampled one, in `prepMemView`, which has no request, or when an engine is called
directly. It is one internal
`nixl::trace::TraceIdentity` holding the trace `context`, the `requestId` and the
`execution` number. The context's trace id and flags are the same at prep and at every
post of that request, reposts included. For a sampled request each post also has a span
id of its own, whose parent is the span id prep saw. It is valid only for the call: a
plugin that needs the identity later, at completion or when building a notification,
copies the value onto its own request handle at each post. A carrier never encodes it
itself: `nixl::trace::addTraceTags()` appends a post's identity to a `nixlSerDes`
message as the tags described below, and `nixl::trace::recordNotifReceived()` reads a
peer's back and records `nixl::notif.received`.
`TraceIdentity` is internal like the sink, so only in-tree plugins can read it. Its
request id is the same at prep and at every post, its execution number is 0 at prep, and
both are 0, meaning none, when tracing is off.

A plugin that records phases keeps a `nixlBackendPostTrace`, built at each post from its
sink and the current identity, as `nixlBackendPostTrace{sink}`: it records only with a
sink and a sampled post, `record(phase)` stamps the phase with `nixlTime::getUs()`
itself when a backend needs the time, `recordAt(phase, timestamp)` records a time the
plugin took earlier, and `now()` reads the clock under the same condition.

UCX is the first such carrier. For a sampled request `addTraceTags()` appends the
26-byte record as a `tctx` tag after the notification's `name` and `msg`, then, when the
request has an id, a 16-byte `treq` tag: the request id and the post's execution
number, each 8 bytes little-endian, and, when the post or notification carries baggage,
a `tbag` tag with it. An older receiver stops reading after the tags it knows, so it is
unaffected; unsampled requests add nothing, and `genNotif`, for a sampled context the
application supplied, adds `tctx` and, with baggage, `tbag`, but no `treq`, since it has
no request (see "Joining an application's trace"). When the notification arrives at an
agent with tracing on, UCX records `nixl::notif.received`
under the sender's context, with `nixl.remote_agent` naming the sender, from `treq` the
sender's `nixl.xfer_request_id` and `nixl.xfer_execution`, and from `tbag` its
`nixl.baggage`; a missing or malformed `treq` costs the event only the pair, and a
`tbag` NIXL would not accept only the baggage. UCX records it inside the active-message
callback that receives the notification, so that it precedes the notification's
delivery through `getNotifs`; recording there allocates nothing. An agent with tracing off
skips the tags without reading them. The event's context thus holds the trace id and the
span id of the sender's span, the event's remote parent: its `nixl::postXferReq.write` or
`.read` for a transfer's notification, its `nixl::genNotif` for a `genNotif`'s. With an
intact `treq` the event also carries the same request id and execution number as the
sender's records of that post, so its correlation id is that span's; a `genNotif`'s event
has no request id.
Writes and reads without a notification give the receiver nothing to observe, so
they are traced on the sender only.

On the sender, UCX reports up to four phases for every post through its callback, and
the agent records them under that post's context when it is sampled: `nixl::submit` when
`postXfer` accepts the post, `nixl::wire.submitted` once its puts or gets are posted to
UCX, before the flush behind them, `nixl::wire.completed` when that flush and every put
or get of the post have completed, with the first failure among them, and
`nixl::notif.sent` when the notification is posted. If handing a validated post to UCX
fails at a put or a get, for example because the peer disconnected, only `nixl::submit`
is recorded. UCX reports `nixl::wire.completed` from the flush's completion callback, or,
when a put is still in flight then, as a failed rendezvous put is after its remote
completion, from the callback of a worker flush that waits for it, on the thread that
sees them complete: in `postXfer` if they complete at once, on the progress thread while
it runs (`useProgThread`), and otherwise in the first call that progresses UCX after
they complete, usually the application's status check, so without the progress thread
its stamp includes that call's delay.
A post split across the thread-pool engine's dedicated workers (at least
`split_batch_size` descriptors, and at least `num_threads`) reports each phase once:
`nixl::wire.submitted` once every part is posted, and `nixl::wire.completed` once every
part's data has completed, from the dedicated thread that sees the last of them. A
transfer that fails reports `nixl::wire.completed` with the failure as `nixl.status`,
unless handing it to UCX failed. The notification goes out once the transfer completes
without error: right after its `nixl::wire.completed`, and for a split post from its
first part's dedicated thread once the other parts are done; its `notif.sent` is
recorded when the notification is posted, once per notifying post, with that post's
execution number.
A post's phases are reported in this order, before the post can be seen to complete,
so they precede its `nixl::xfer.complete`; `nixl::wire.completed` marks the data's
completion only, so a post whose notification fails afterwards keeps it. With each
`nixl::wire.completed`, the agent records the span `nixl::wire.inflight.write` or
`.read`, by the post's direction, from that post's `nixl::submit` to its
`nixl::wire.completed`, at their times. A span's times are its payload, so when every
backend times its own records, as NVTX does, the agent still reads the clock at submit
and at completion for a post that records the span.

A backend that carries the context to its peer says so by passing the
`TRACE_CONTEXT` capability to the `nixlBackendEngine` constructor; it is not
set by default, and core reads it once, when the backend is created. Tracing
never fails a transfer over it. A sampled
request on a backend that supports remote transfers but not trace contexts runs
as usual, its trace just does not reach the remote agent, and core logs a
warning once per backend in each agent; backends without remote transfers are
not reported. Likewise, if drawing a request's identity fails, the request
records nothing, and if a later `postXferReq` call cannot draw its span id, that
post records nothing and carries no context; each agent logs its first such failure
as an error.

## Profiling with NVTX / Nsight Systems

NVTX is a lazy, online API: when no profiler is attached, ranges are near-zero-cost
no-op stubs. Run the process under `nsys` to capture the ranges into a `.nsys-rep`
you can open in the Nsight Systems GUI.

The NVTX backend plugin is **optional at build time**: it is built only when the CUDA
toolkit's header-only `nvtx3` headers are present, and is silently skipped otherwise
(there is no separate non-CUDA NVTX build). When it isn't built, requesting it at
runtime (`NIXL_TRACE_BACKENDS=nvtx`) just logs a warning and tracing stays off — the
rest of NIXL is unaffected.

```bash
# Build with tracing + the NVTX backend plugin (both on by default; the NVTX
# plugin is built when the CUDA-toolkit nvtx3 headers are found, else skipped)
meson setup build -Dbuildtype=debug -Dwith_trace=true -Dtrace_backends=nvtx
ninja -C build

# Profile a tracing-enabled run (here: the tracing gtest). Running under nsys
# auto-enables NVTX (see "Auto-enable under Nsight Systems"), so the explicit
# NIXL_TRACE_BACKENDS=nvtx below is optional — kept here to be explicit.
NIXL_TRACE_BACKENDS=nvtx nsys profile --trace=nvtx,cuda,osrt --force-overwrite true \
    --output /tmp/nixl_nvtx \
    ./build/test/gtest/gtest --tests_plugin_dirs=build/test/gtest/mocks \
    --gtest_filter='*Tracing*'

# Summarize from the CLI, or open /tmp/nixl_nvtx.nsys-rep in Nsight Systems:
nsys stats --report nvtx_sum --format csv /tmp/nixl_nvtx.nsys-rep | grep 'nixl::'
```

Each agent uses its **own NVTX domain named after the agent**, so ranges appear as
`<agent_name>:<span_name>`, e.g.:

```text
agent_0:nixl::postXferReq.write
agent_0:nixl::createXferReq
agent_0:nixl::registerMem
agent_1:nixl::registerMem
```

For GPU transfers the host-side NVTX ranges line up on the Nsight timeline with the
GPU activity Nsight captures via CUDA tracing (`--trace=cuda,nvtx`), i.e. a GPU-aware
view by correlation. In-kernel / device-side tracing is out of scope (NVTX cannot run
in `__device__` code).

## Running the tracing tests

The facade unit tests run against mock backends (no plugin needed); the real-agent
`TestTransferTracing` tests load the NVTX plugin and exercise live UCX transfers with
NVTX active:

```bash
ninja -C build test/gtest/unit/unit test/gtest/gtest test/gtest/ucx_trace_receiver \
    test/gtest/mocks/libtrace_backend_recorder.so test/gtest/mocks/libtrace_core.so
# facade unit suite (no backend plugin needed):
./build/test/gtest/unit/unit --gtest_filter='Tracing.*'
# real-agent NVTX suite (loads libtrace_backend_nvtx.so from the build tree):
./build/test/gtest/gtest --tests_plugin_dirs=build/test/gtest/mocks \
    --gtest_filter='*TestTransferTracing*'
# UCX tests: one trace id on two agents, and the sender's phases:
./build/test/gtest/gtest --tests_plugin_dirs=build/test/gtest/mocks \
    --gtest_filter='ucxTraceContextPropagation.*'
```

The two-process test starts its receiver agent as a separate executable,
`ucx_trace_receiver`, which is built and installed next to `gtest`, and checks the
spans both agents record against the sender's request. Eighteen single-process tests
in the same suite check the phases. Transfers to the agent itself, on the default and the
thread-pool engine, record `nixl::submit` and `nixl::wire.submitted` once per post and
`nixl::notif.sent` once per notifying post. A transfer split across the thread-pool
engine's dedicated workers also records one `nixl::wire.completed` and one
`nixl::wire.inflight.write` per post, before a late status check, and also when a release
is refused while the post is in flight; both its `nixl::wire.completed` and its
`nixl::notif.sent` precede the post's `nixl::xfer.complete`. Without the progress thread,
an unsplit one and one on the default engine record one of each per post, before the post's
`nixl::xfer.complete`; while it runs, both do too, the default engine's before a late
status check and also when a release is refused while the post is in flight. A transfer
to a second agent that only the test progresses cannot finish inside `postXfer`; the
sender's progress thread then sends its notification and records `notif.sent` without a
status check. A post that fails after it was handed to UCX, on the default and the
thread-pool engine, records `nixl::wire.completed` with its `nixl.status` and
`nixl::xfer.error` with UCX's native status, and a post refused because its peer
disconnected records only the latter. An unsampled request, or an agent with tracing off,
records none of them. An agent that sends itself two notifications records
`nixl::notif.received` for each, with that post's execution number, and a post with
baggage, on the default and the thread-pool engine, records it on both sides. The agents
trace through `recorder`, a test-only backend (`libtrace_backend_recorder.so` in
the mocks directory) that appends one line per finished or emitted span and per
emitted event to the file named by `NIXL_TEST_TRACE_FILE`; the tests set both
variables themselves. The tracing core reaches them as a copy of `libtrace_core.so`
in the same directory, while the facade unit tests link its code directly.

With `-Dwith_trace=false` none of these tests is built. `tracingCompiledOut.*` in `unit`
and `UcxTraceCompiledOut.*` in `gtest` check instead that the hooks are empty types; that
an agent given trace backends, a sampling ratio of 1 and a supplied context hands its
backend neither a sink nor an identity, reports no trace info and keeps a context-only
post's notification; that an agent warns once when asked to trace, and not when
`NIXL_TRACE_BACKENDS` is empty; and that UCX notifications stay readable both ways.

When `nsys` is available, a `tracing_nsys` CTest additionally profiles the real-agent
test and writes `build/test/gtest/artifacts/nixl_nvtx.nsys-rep` (skipped automatically
if profiling is not permitted in the environment).

## Correlation

In NIXL tracing, "correlation" can mean two different things:

- **Cross-rank / cross-agent** -- linking the sender's span to the receiver's span across
  processes. NVTX has **no** native cross-process linkage: each process is its own
  timeline that Nsight aligns best-effort by clock. What NIXL adds is the id: over UCX
  notifications the receiver's `nixl::notif.received` carries the sender's request id
  and trace context (see "Backend phases"), and NVTX draws the request id as the
  `uint64` payload on both agents, so the two ranges can be matched across timelines.
  Structured linking is a **Chakra** capability (one trace per rank,
  joined offline by `chakra_trace_link` from matching send/recv); it is planned, and not
  part of the NVTX backend.
- **Cross-thread within a process** -- attributing spans emitted on different threads
  (e.g. `postXferReq` on the caller thread vs. the completion polled on another) to the
  same request. Implemented via the backend-agnostic `pushContext()` / `popContext()`
  API: NIXL's `nixl::trace::Scope` around a request's creation, posts and release
  hands every backend the trace context of a sampled request, or of its post while it
  posts, with the request id, and
  passes the post's context and the request id to its `xfer.complete` event
  explicitly. A sampled post begins its span as the span that context identifies
  (`beginContextSpan()`), so a backend that records parents shows the completion as
  that span's child. The NVTX backend records the request id as the event's `uint64`
  payload -- so a post and its completion carry the same id on the timeline
  regardless of which thread emitted each. A record without a request id carries no
  payload, and a call whose context is unsampled or invalid pushes nothing.

## Planned work

- **Chakra backend** — serialize MLCommons Chakra execution traces (one ET per rank),
  recording span attributes and the dependencies between spans, which the span API gains
  with it.
- **Cross-rank correlation** — propagate a globally unique request id on the wire so
  sender and receiver spans can be linked across processes (distributed tracing; a
  separate NIXL-architecture effort). UCX carries it in notifications (see "Backend
  phases"); the libfabric, gpunetio, mooncake and uccl carriers come next.

- **Backend phase emission** — UCX reports `nixl::submit`, `nixl::wire.submitted`,
  `nixl::wire.completed` and `nixl::notif.sent` through its request callback and records
  `nixl::notif.received` through its sink, as described under "Backend phases"; the
  other backends report no phases yet.
