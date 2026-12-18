// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Instruments and the SsdPooling / NIXL metric groups.
//!
//! Instruments are created once per name and process (a registry in the SDK), so several
//! owners can build the same instrument. A handle created while telemetry is off is inert and
//! its calls are no-ops. Create instruments after the Agent's [`super::Session`].

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use super::{
    attr, child_span_plain, enabled, latency_buckets_us, micros_since, span_wanted, Attr, Context,
    Detail, Span, SpanKind, Timing,
};

/// The label of every metric and span that names its Agent.
pub(crate) const AGENT_KEY: &str = "nixl.ssd_pooling.agent";

/// Attributes of one metric data point, converted once and reused.
#[derive(Clone, Default)]
pub struct Labels {
    #[cfg(feature = "otel")]
    kv: Vec<opentelemetry::KeyValue>,
}

impl Labels {
    /// Convert `attrs`.
    pub fn new(attrs: &[Attr]) -> Labels {
        #[cfg(feature = "otel")]
        {
            Labels {
                kv: attrs.iter().map(super::sdk::key_value).collect(),
            }
        }
        #[cfg(not(feature = "otel"))]
        {
            let _ = attrs;
            Labels {}
        }
    }
}

/// Monotonic counter.
#[derive(Clone, Default)]
pub struct Counter {
    #[cfg(feature = "otel")]
    inner: Option<opentelemetry::metrics::Counter<u64>>,
}

impl Counter {
    /// The counter `name` (inert while telemetry is off).
    pub fn new(name: &str, unit: &str, description: &str) -> Counter {
        #[cfg(feature = "otel")]
        {
            Counter {
                inner: super::sdk::counter(name, unit, description),
            }
        }
        #[cfg(not(feature = "otel"))]
        {
            let _ = (name, unit, description);
            Counter {}
        }
    }

    /// Add `value`.
    #[inline]
    pub fn add(&self, value: u64, labels: &Labels) {
        #[cfg(feature = "otel")]
        if let Some(c) = &self.inner {
            c.add(value, &labels.kv);
        }
        #[cfg(not(feature = "otel"))]
        let _ = (value, labels);
    }
}

/// Up-down counter.
#[derive(Clone, Default)]
pub struct UpDownCounter {
    #[cfg(feature = "otel")]
    inner: Option<opentelemetry::metrics::UpDownCounter<i64>>,
}

impl UpDownCounter {
    /// The counter `name` (inert while telemetry is off).
    pub fn new(name: &str, unit: &str, description: &str) -> UpDownCounter {
        #[cfg(feature = "otel")]
        {
            UpDownCounter {
                inner: super::sdk::up_down(name, unit, description),
            }
        }
        #[cfg(not(feature = "otel"))]
        {
            let _ = (name, unit, description);
            UpDownCounter {}
        }
    }

    /// Add `value`.
    #[inline]
    pub fn add(&self, value: i64, labels: &Labels) {
        #[cfg(feature = "otel")]
        if let Some(c) = &self.inner {
            c.add(value, &labels.kv);
        }
        #[cfg(not(feature = "otel"))]
        let _ = (value, labels);
    }
}

/// Histogram.
#[derive(Clone, Default)]
pub struct Histogram {
    #[cfg(feature = "otel")]
    inner: Option<opentelemetry::metrics::Histogram<f64>>,
}

impl Histogram {
    /// The histogram `name` with the default microsecond buckets.
    pub fn new(name: &str, unit: &str, description: &str) -> Histogram {
        #[cfg(feature = "otel")]
        {
            Histogram {
                inner: super::sdk::histogram(name, unit, description, latency_buckets_us()),
            }
        }
        #[cfg(not(feature = "otel"))]
        {
            let _ = (name, unit, description, latency_buckets_us);
            Histogram {}
        }
    }

    /// Record `value`.
    #[inline]
    pub fn record(&self, value: f64, labels: &Labels) {
        #[cfg(feature = "otel")]
        if let Some(h) = &self.inner {
            h.record(value, &labels.kv);
        }
        #[cfg(not(feature = "otel"))]
        let _ = (value, labels);
    }
}

#[cfg(feature = "otel")]
pub use super::sdk::Observer;

/// Passed to a gauge callback; each `observe` reports one data point.
#[cfg(not(feature = "otel"))]
pub struct Observer(());

#[cfg(not(feature = "otel"))]
impl Observer {
    /// Report `value` with `attrs`.
    pub fn observe(&self, _value: f64, _attrs: &[Attr]) {}
}

/// An observable gauge callback; it is removed on drop, so drop it before the state it
/// reads. Callbacks run on the metric reader thread.
pub struct GaugeRegistration {
    #[cfg(feature = "otel")]
    slot: Arc<super::sdk::GaugeSlot>,
}

impl GaugeRegistration {
    /// `None` if telemetry is off.
    pub fn create(
        name: &str,
        unit: &str,
        description: &str,
        callback: impl Fn(&Observer) + Send + Sync + 'static,
    ) -> Option<GaugeRegistration> {
        #[cfg(feature = "otel")]
        {
            if !enabled() {
                return None;
            }
            super::sdk::gauge(name, unit, description, Box::new(callback))
                .map(|slot| GaugeRegistration { slot })
        }
        #[cfg(not(feature = "otel"))]
        {
            let _ = (name, unit, description, callback);
            None
        }
    }
}

impl Drop for GaugeRegistration {
    fn drop(&mut self) {
        #[cfg(feature = "otel")]
        self.slot.disable();
    }
}

// ---- agent-level metrics -----------------------------------------------------------------

/// Which batch operation a duration is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchOp {
    /// `batch_load`.
    Load,
    /// `batch_store`.
    Store,
    /// `batch_exists`.
    Exists,
    /// `batch_delete`.
    Delete,
}

impl BatchOp {
    fn name(self) -> &'static str {
        match self {
            BatchOp::Load => "load",
            BatchOp::Store => "store",
            BatchOp::Exists => "exists",
            BatchOp::Delete => "delete",
        }
    }
}

/// Where a counted object went: this Agent's disks, a peer's, or a peer request served here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Volume {
    /// `load.local.{bytes,keys}`.
    LoadLocal = 0,
    /// `load.remote.{bytes,objects}{owner}`.
    LoadRemote = 1,
    /// `serve.load.{bytes,objects}{requester}`.
    ServeLoad = 2,
    /// `store.local.{bytes,keys}`.
    StoreLocal = 3,
    /// `store.remote.{bytes,keys}{owner}`.
    StoreRemote = 4,
    /// `serve.store.{bytes,objects}{requester}`.
    ServeStore = 5,
}

struct VolumeSpec {
    bytes: &'static str,
    count: &'static str,
    peer: &'static str,
    description: &'static str,
}

const VOLUMES: [VolumeSpec; 6] = [
    VolumeSpec {
        bytes: "nixl.ssd_pooling.load.local.bytes",
        count: "nixl.ssd_pooling.load.local.keys",
        peer: "",
        description: "Keys loaded from local disks",
    },
    VolumeSpec {
        bytes: "nixl.ssd_pooling.load.remote.bytes",
        count: "nixl.ssd_pooling.load.remote.objects",
        peer: "owner",
        description: "Objects loaded from peers",
    },
    VolumeSpec {
        bytes: "nixl.ssd_pooling.serve.load.bytes",
        count: "nixl.ssd_pooling.serve.load.objects",
        peer: "requester",
        description: "Objects delivered to peers' loads",
    },
    VolumeSpec {
        bytes: "nixl.ssd_pooling.store.local.bytes",
        count: "nixl.ssd_pooling.store.local.keys",
        peer: "",
        description: "Keys stored on local disks",
    },
    VolumeSpec {
        bytes: "nixl.ssd_pooling.store.remote.bytes",
        count: "nixl.ssd_pooling.store.remote.keys",
        peer: "owner",
        description: "Keys stored on peers",
    },
    VolumeSpec {
        bytes: "nixl.ssd_pooling.serve.store.bytes",
        count: "nixl.ssd_pooling.serve.store.objects",
        peer: "requester",
        description: "Objects committed for peers' stores",
    },
];

/// Which side of the staging pool an acquire is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingUse {
    /// Owner side of a load / store.
    Serve,
    /// Requester side of a load.
    Receive,
}

impl StagingUse {
    fn name(self) -> &'static str {
        match self {
            StagingUse::Serve => "SERVE",
            StagingUse::Receive => "RECEIVE",
        }
    }
}

struct Instruments {
    agent: String,
    batch: Histogram,
    lookup: Histogram,
    announce: Histogram,
    staging: Histogram,
    exhausted: Counter,
    empty_us: Counter,
    bytes: [Counter; 6],
    counts: [Counter; 6],
}

fn agent_labels(agent: &str, more: &[Attr]) -> Labels {
    let mut v = vec![attr(AGENT_KEY, agent)];
    v.extend(more.iter().cloned());
    Labels::new(&v)
}

/// Agent-level metrics: batch latency, moved volume, metadata lookups, key announcements and
/// the wait for a staging slot. All carry the attribute `nixl.ssd_pooling.agent`. A default
/// constructed object, and one built while telemetry is off, records nothing.
#[derive(Clone, Default)]
pub struct SsdPoolingMetrics {
    state: Option<Arc<Instruments>>,
}

impl SsdPoolingMetrics {
    /// Metrics of the Agent `agent`.
    pub fn new(agent: &str) -> SsdPoolingMetrics {
        if !enabled() {
            return SsdPoolingMetrics::default();
        }
        let bytes = std::array::from_fn(|i| {
            Counter::new(VOLUMES[i].bytes, "By", "Value bytes of moved objects")
        });
        let counts = std::array::from_fn(|i| {
            Counter::new(VOLUMES[i].count, "{object}", VOLUMES[i].description)
        });
        SsdPoolingMetrics {
            state: Some(Arc::new(Instruments {
                agent: agent.to_owned(),
                batch: Histogram::new(
                    "nixl.ssd_pooling.batch.duration",
                    "us",
                    "Admission to published result of a load, store or exists batch",
                ),
                lookup: Histogram::new(
                    "nixl.ssd_pooling.metadata.lookup.duration",
                    "us",
                    "Duration of a remote key lookup by metadata provider",
                ),
                announce: Histogram::new(
                    "nixl.ssd_pooling.key.announce.duration",
                    "us",
                    "Duration of a key-change report to one observer",
                ),
                staging: Histogram::new(
                    "nixl.ssd_pooling.staging.acquire.duration",
                    "us",
                    "Wait for a staging slot, by use and outcome",
                ),
                exhausted: Counter::new(
                    "nixl.ssd_pooling.staging.exhausted",
                    "{acquire}",
                    "Acquires that found no staging slot for their use and waited",
                ),
                empty_us: Counter::new(
                    "nixl.ssd_pooling.staging.empty.duration",
                    "us",
                    "Total time the staging pool had no free slot, added when it ends",
                ),
                bytes,
                counts,
            })),
        }
    }

    /// True if the metrics record.
    #[inline]
    pub fn active(&self) -> bool {
        self.state.is_some()
    }

    /// The start time of a sample; empty (no clock read) while the metrics are inert.
    #[inline]
    pub fn start(&self) -> Timing {
        if self.state.is_some() {
            Some(Instant::now())
        } else {
            None
        }
    }

    fn timer(&self, kind: TimerKind, label: &str, needs_outcome: bool) -> SsdPoolingTimer {
        if self.state.is_none() {
            return SsdPoolingTimer::default();
        }
        SsdPoolingTimer {
            metrics: self.clone(),
            started: self.start(),
            kind,
            label: label.to_owned(),
            outcome: "",
            needs_outcome,
        }
    }

    /// `nixl.ssd_pooling.batch.duration{op,status}`: admission to published result. Records only
    /// if `set_outcome(status)` was called, so an abandoned batch leaves no sample.
    pub fn batch(&self, op: BatchOp) -> SsdPoolingTimer {
        self.timer(TimerKind::Batch, op.name(), true)
    }

    /// `nixl.ssd_pooling.metadata.lookup.duration{provider}`; records when the timer is dropped.
    pub fn metadata_lookup(&self, provider: &str) -> SsdPoolingTimer {
        self.timer(TimerKind::Lookup, provider, false)
    }

    /// `nixl.ssd_pooling.key.announce.duration{observer}`: one key-change observer.
    pub fn key_announce(&self, observer: &str) -> SsdPoolingTimer {
        self.timer(TimerKind::Announce, observer, false)
    }

    /// `nixl.ssd_pooling.staging.acquire.duration{use,outcome}`; records only after
    /// `set_outcome` ("ok" or "timeout"), so a cancelled wait leaves no sample.
    pub fn staging_acquire(&self, usage: StagingUse) -> SsdPoolingTimer {
        self.timer(TimerKind::Staging, usage.name(), true)
    }

    /// `nixl.ssd_pooling.staging.exhausted{use}`: an acquire found no slot for its use and waits.
    pub fn staging_exhausted(&self, usage: StagingUse) {
        if let Some(s) = &self.state {
            s.exhausted
                .add(1, &agent_labels(&s.agent, &[attr("use", usage.name())]));
        }
    }

    /// `nixl.ssd_pooling.staging.empty.duration`: the pool had no free slot since `since`.
    pub fn staging_empty_ended(&self, since: Timing) {
        if let (Some(s), Some(since)) = (&self.state, since) {
            s.empty_us
                .add(micros_since(since) as u64, &agent_labels(&s.agent, &[]));
        }
    }

    /// Successfully moved objects. `peer` (owner or requester) is ignored for the local kinds.
    pub fn count(&self, kind: Volume, peer: &str, bytes: u64, objects: u64) {
        let Some(s) = &self.state else { return };
        if objects == 0 {
            return;
        }
        let i = kind as usize;
        let more = if VOLUMES[i].peer.is_empty() {
            Vec::new()
        } else {
            vec![attr(VOLUMES[i].peer, peer)]
        };
        let labels = agent_labels(&s.agent, &more);
        s.bytes[i].add(bytes, &labels);
        s.counts[i].add(objects, &labels);
    }

    fn record(&self, kind: TimerKind, label: &str, outcome: &str, started: Instant) {
        let Some(s) = &self.state else { return };
        let micros = micros_since(started);
        let (hist, more) = match kind {
            TimerKind::Batch => (&s.batch, vec![attr("op", label), attr("status", outcome)]),
            TimerKind::Lookup => (&s.lookup, vec![attr("provider", label)]),
            TimerKind::Announce => (&s.announce, vec![attr("observer", label)]),
            TimerKind::Staging => (
                &s.staging,
                vec![attr("use", label), attr("outcome", outcome)],
            ),
        };
        hist.record(micros, &agent_labels(&s.agent, &more));
    }
}

#[derive(Clone, Copy, Default)]
enum TimerKind {
    #[default]
    Batch,
    Lookup,
    Announce,
    Staging,
}

/// The objects a task moved, summed by peer and counted once by `flush`: `local` for the
/// objects of this Agent's disks, `peer` (with the peer's name as attribute) for the others.
/// Inert, and `add_*` is a no-op, while the metrics are inert.
pub struct VolumeTally {
    metrics: SsdPoolingMetrics,
    local: Volume,
    peer: Volume,
    local_total: (u64, u64),
    peers: BTreeMap<String, (u64, u64)>,
}

impl VolumeTally {
    /// Tally for the kinds `local` and `peer`.
    pub fn new(metrics: &SsdPoolingMetrics, local: Volume, peer: Volume) -> VolumeTally {
        VolumeTally {
            metrics: metrics.clone(),
            local,
            peer,
            local_total: (0, 0),
            peers: BTreeMap::new(),
        }
    }

    /// True if the metrics record.
    pub fn active(&self) -> bool {
        self.metrics.active()
    }

    /// One local object of `bytes`.
    pub fn add_local(&mut self, bytes: u64) {
        if self.active() {
            self.local_total.0 += bytes;
            self.local_total.1 += 1;
        }
    }

    /// One object of `bytes` of the peer `peer`.
    pub fn add_peer(&mut self, peer: &str, bytes: u64) {
        if self.active() {
            let e = self.peers.entry(peer.to_owned()).or_default();
            e.0 += bytes;
            e.1 += 1;
        }
    }

    /// Count the sums (local first, then each peer by name); nothing for a kind that is zero.
    pub fn flush(&self) {
        self.metrics
            .count(self.local, "", self.local_total.0, self.local_total.1);
        for (peer, (bytes, objects)) in &self.peers {
            self.metrics.count(self.peer, peer, *bytes, *objects);
        }
    }
}

/// Sample of one [`SsdPoolingMetrics`] histogram, recorded when dropped or finished. Inert, with
/// no clock read, while the metrics are inert.
#[derive(Default)]
pub struct SsdPoolingTimer {
    metrics: SsdPoolingMetrics,
    started: Timing,
    kind: TimerKind,
    label: String,
    outcome: &'static str,
    needs_outcome: bool,
}

impl SsdPoolingTimer {
    /// The status / outcome label.
    pub fn set_outcome(&mut self, outcome: &'static str) {
        self.outcome = outcome;
        self.needs_outcome = false;
    }

    /// Records the sample now (if due); later calls and drop do nothing.
    pub fn finish(&mut self) {
        if let Some(started) = self.started.take() {
            if !self.needs_outcome {
                self.metrics
                    .record(self.kind, &self.label, self.outcome, started);
            }
        }
    }
}

impl Drop for SsdPoolingTimer {
    fn drop(&mut self) {
        self.finish();
    }
}

// ---- NIXL metrics ------------------------------------------------------------------------

/// Names a NIXL wrapper in metrics and spans.
#[derive(Debug, Clone, Default)]
pub struct NixlXferLabels {
    /// The `nixl.ssd_pooling.agent` value.
    pub agent: String,
    /// `g3`, `g3-lane-N`, `ucx`, `ucx-group-N`; empty: no metrics.
    pub label: String,
    /// `POSIX` or `UCX`.
    pub backend: String,
}

/// Where the spans of a NIXL request go.
#[derive(Debug, Clone, Default)]
pub struct XferTraceInfo {
    /// Parent of the `nixl.xfer` span, e.g. `local.read`.
    pub parent: Context,
    /// Per-key span contexts that share the request's timing.
    pub keys: Vec<Context>,
    /// Name of the per-key spans, e.g. `key.ssd_read`.
    pub key_span_name: &'static str,
    /// Time the request waited in an execute lane's queue, if known.
    pub queue_wait_us: Option<i64>,
}

impl XferTraceInfo {
    /// Info with only a parent.
    pub fn with_parent(parent: Context) -> XferTraceInfo {
        XferTraceInfo {
            parent,
            ..Default::default()
        }
    }
}

/// A phase of a NIXL request, for `XferTrace::lap`.
#[derive(Debug, Clone, Copy)]
pub enum Phase {
    /// `createXferReq`.
    Create = 0,
    /// `postXferReq`.
    Post = 1,
    /// Waiting for completion.
    Idle = 2,
    /// Release of the request.
    Release = 3,
}

/// The `nixl.xfer` span of one request, from before its creation to the release of the
/// request, and the per-key spans that share its timing.
pub(crate) struct XferTrace {
    span: Span,
    keys: Vec<Context>,
    key_span_name: &'static str,
    start: Instant,
    lap_start: Instant,
    micros: [i64; 4],
    polls: i64,
}

impl XferTrace {
    /// Add the time since the previous lap to `phase`.
    pub fn lap(&mut self, phase: Phase) {
        let now = Instant::now();
        self.micros[phase as usize] += (now - self.lap_start).as_micros() as i64;
        self.lap_start = now;
    }

    /// One `getXferStatus` call.
    pub fn count_poll(&mut self) {
        self.polls += 1;
    }

    fn finish(mut self, status: &str) {
        let finished = Instant::now();
        self.span.set_str("status", status);
        self.span
            .set_int("create_us", self.micros[Phase::Create as usize]);
        self.span
            .set_int("post_us", self.micros[Phase::Post as usize]);
        self.span
            .set_int("idle_us", self.micros[Phase::Idle as usize]);
        self.span
            .set_int("release_us", self.micros[Phase::Release as usize]);
        self.span.set_int("status_polls", self.polls);
        let links = [self.span.context()];
        for key in &self.keys {
            let mut child = Span::new(
                self.key_span_name,
                key,
                SpanKind::Internal,
                Vec::new(),
                &links,
                Some(self.start),
            );
            child.end_at(finished);
        }
        self.span.end_at(finished);
    }
}

/// One NIXL request being observed: counts it in the request metrics and records its span.
/// Finishes (inflight -1, duration, span) when [`XferScope::finish`] is called or on drop.
pub struct XferScope {
    owner: Option<NixlXferMetrics>,
    write: bool,
    started: Timing,
    trace: Option<Box<XferTrace>>,
}

impl XferScope {
    /// A scope that observes nothing.
    pub(crate) fn none() -> XferScope {
        XferScope {
            owner: None,
            write: false,
            started: None,
            trace: None,
        }
    }

    /// Add the time since the previous lap to `phase` (no-op unless traced).
    #[inline]
    pub fn lap(&mut self, phase: Phase) {
        if let Some(t) = &mut self.trace {
            t.lap(phase);
        }
    }

    /// One `getXferStatus` call.
    #[inline]
    pub fn count_poll(&mut self) {
        if let Some(t) = &mut self.trace {
            t.count_poll();
        }
    }

    /// End the observation with the NIXL status name.
    pub fn finish(&mut self, status: &str) {
        let Some(owner) = self.owner.take() else {
            return;
        };
        if let Some(mut t) = self.trace.take() {
            t.lap(Phase::Release);
            t.finish(status);
        }
        if let Some(started) = self.started {
            owner.finish(self.write, started);
        }
    }
}

impl Drop for XferScope {
    fn drop(&mut self) {
        self.finish("NIXL_ERR_BACKEND");
    }
}

struct XferInstruments {
    inflight: UpDownCounter,
    posted: Counter,
    bytes: Counter,
    duration: Histogram,
    attrs: [Labels; 2], // READ, WRITE
    labels: NixlXferLabels,
}

/// Metrics of the requests one NIXL wrapper posts.
#[derive(Clone, Default)]
pub struct NixlXferMetrics {
    state: Option<Arc<XferInstruments>>,
}

fn request_labels(l: &NixlXferLabels, op: &str) -> Labels {
    Labels::new(&[
        attr(AGENT_KEY, l.agent.as_str()),
        attr("nixl_agent", l.label.as_str()),
        attr("backend", l.backend.as_str()),
        attr("op", op),
    ])
}

impl NixlXferMetrics {
    /// Inert while telemetry is off or `labels.label` is empty.
    pub fn new(labels: &NixlXferLabels) -> NixlXferMetrics {
        if !enabled() || labels.label.is_empty() {
            return NixlXferMetrics::default();
        }
        NixlXferMetrics {
            state: Some(Arc::new(XferInstruments {
                inflight: UpDownCounter::new(
                    "nixl.ssd_pooling.nixl.requests.inflight",
                    "{request}",
                    "NIXL requests posted and not yet completed",
                ),
                posted: Counter::new(
                    "nixl.ssd_pooling.nixl.requests.posted",
                    "{request}",
                    "NIXL requests posted",
                ),
                bytes: Counter::new(
                    "nixl.ssd_pooling.nixl.bytes",
                    "By",
                    "Bytes of posted NIXL requests",
                ),
                duration: Histogram::new(
                    "nixl.ssd_pooling.nixl.request.duration",
                    "us",
                    "NIXL request time from post to terminal status",
                ),
                attrs: [
                    request_labels(labels, "READ"),
                    request_labels(labels, "WRITE"),
                ],
                labels: labels.clone(),
            })),
        }
    }

    /// True if requests are counted.
    pub fn active(&self) -> bool {
        self.state.is_some()
    }

    /// Start observing a request: counts it, and starts the `nixl.xfer` span if `info.parent`
    /// is sampled at `chunk` detail. `bytes` is evaluated only if something records.
    pub fn begin(
        &self,
        write: bool,
        bytes: impl FnOnce() -> u64,
        descriptors: usize,
        info: &XferTraceInfo,
    ) -> XferScope {
        let Some(s) = &self.state else {
            return XferScope::none();
        };
        let total = bytes();
        let now = Instant::now();
        let trace = span_wanted(Detail::Chunk, &info.parent).then(|| {
            let mut span = child_span_plain(Detail::Chunk, "nixl.xfer", &info.parent, Some(now));
            span.set_str(AGENT_KEY, &s.labels.agent);
            span.set_str("nixl_agent", &s.labels.label);
            span.set_str("backend", &s.labels.backend);
            span.set_str("op", if write { "WRITE" } else { "READ" });
            span.set_int("descriptors", descriptors as i64);
            span.set_int("bytes", total as i64);
            if let Some(q) = info.queue_wait_us {
                span.set_int("queue_wait_us", q);
            }
            Box::new(XferTrace {
                span,
                keys: info.keys.clone(),
                key_span_name: info.key_span_name,
                start: now,
                lap_start: now,
                micros: [0; 4],
                polls: 0,
            })
        });
        let attrs = &s.attrs[usize::from(write)];
        s.inflight.add(1, attrs);
        s.posted.add(1, attrs);
        s.bytes.add(total, attrs);
        XferScope {
            owner: Some(self.clone()),
            write,
            started: Some(now),
            trace,
        }
    }

    fn finish(&self, write: bool, started: Instant) {
        if let Some(s) = &self.state {
            let attrs = &s.attrs[usize::from(write)];
            s.inflight.add(-1, attrs);
            s.duration.record(micros_since(started), attrs);
        }
    }
}

/// A native NIXL call timed by [`NativeCallMetrics`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum NativeCall {
    /// `createXferReq`.
    Create = 0,
    /// `postXferReq`.
    Post = 1,
    /// `getXferStatus`.
    Status = 2,
    /// `releaseXferReq`.
    Release = 3,
}

const CALL_NAMES: [&str; 4] = ["create", "post", "status", "release"];

struct CallInstruments {
    duration: Histogram,
    attrs: [Labels; 4],
}

/// `nixl.ssd_pooling.nixl.call.duration`: only with `NIXL_SSD_POOLING_TRACE_DETAIL=native`.
#[derive(Clone, Default)]
pub(crate) struct NativeCallMetrics {
    state: Option<Arc<CallInstruments>>,
}

/// RAII timer of one native call.
pub(crate) struct NativeCallTimer {
    owner: Option<(Arc<CallInstruments>, NativeCall, Instant)>,
}

impl Drop for NativeCallTimer {
    fn drop(&mut self) {
        if let Some((o, call, started)) = self.owner.take() {
            o.duration
                .record(micros_since(started), &o.attrs[call as usize]);
        }
    }
}

impl NativeCallMetrics {
    /// Inert below `native` detail or without a backend label.
    pub fn new(labels: &NixlXferLabels) -> NativeCallMetrics {
        if !super::detail_at_least(Detail::Native) || labels.backend.is_empty() {
            return NativeCallMetrics::default();
        }
        let attrs = std::array::from_fn(|i| {
            Labels::new(&[
                attr(AGENT_KEY, labels.agent.as_str()),
                attr("call", CALL_NAMES[i]),
                attr("backend", labels.backend.as_str()),
            ])
        });
        NativeCallMetrics {
            state: Some(Arc::new(CallInstruments {
                duration: Histogram::new(
                    "nixl.ssd_pooling.nixl.call.duration",
                    "us",
                    "Duration of native NIXL create/post/status/release calls",
                ),
                attrs,
            })),
        }
    }

    /// Time one call until the timer is dropped.
    #[inline]
    pub fn time(&self, call: NativeCall) -> NativeCallTimer {
        NativeCallTimer {
            owner: self
                .state
                .as_ref()
                .map(|s| (s.clone(), call, Instant::now())),
        }
    }
}

/// A pipeline stage (the names of the old diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Owner waits for a staging slot.
    OwnerSlot = 0,
    /// Owner awaits the SSD read.
    OwnerRead = 1,
    /// Owner awaits the network write.
    OwnerWrite = 2,
    /// Requester waits for the owner window.
    OwnerWindow = 3,
    /// UCX metadata import.
    UcxPrepare = 4,
    /// UCX payload await.
    UcxPayload = 5,
    /// Disk execute-lane queue wait.
    DiskQueue = 6,
    /// Disk payload await.
    DiskPayload = 7,
}

const STAGE_NAMES: [&str; 8] = [
    "owner_slot_wait",
    "owner_read_await",
    "owner_write_await",
    "requester_owner_window_wait",
    "ucx_metadata_prepare",
    "ucx_payload_await",
    "disk_worker_queue",
    "disk_payload_await",
];

struct StageInstruments {
    duration: Histogram,
    bytes: Counter,
    attrs: [Labels; 8],
}

/// `nixl.ssd_pooling.stage.duration` / `.bytes`.
#[derive(Clone, Default)]
pub struct StageMetrics {
    state: Option<Arc<StageInstruments>>,
}

impl StageMetrics {
    /// Stage metrics of the Agent `agent`.
    pub fn new(agent: &str) -> StageMetrics {
        if !enabled() {
            return StageMetrics::default();
        }
        let attrs = std::array::from_fn(|i| {
            Labels::new(&[attr(AGENT_KEY, agent), attr("stage", STAGE_NAMES[i])])
        });
        StageMetrics {
            state: Some(Arc::new(StageInstruments {
                duration: Histogram::new(
                    "nixl.ssd_pooling.stage.duration",
                    "us",
                    "Duration of a pipeline stage",
                ),
                bytes: Counter::new(
                    "nixl.ssd_pooling.stage.bytes",
                    "By",
                    "Bytes handled by a pipeline stage",
                ),
                attrs,
            })),
        }
    }

    /// Now, if the metrics record.
    #[inline]
    pub fn start(&self) -> Timing {
        if self.state.is_some() {
            Some(Instant::now())
        } else {
            None
        }
    }

    /// Record the stage since `started` (no-op if empty).
    pub fn record(&self, stage: Stage, started: Timing, bytes: u64) {
        if let (Some(s), Some(started)) = (&self.state, started) {
            let attrs = &s.attrs[stage as usize];
            s.duration.record(micros_since(started), attrs);
            if bytes != 0 {
                s.bytes.add(bytes, attrs);
            }
        }
    }

    /// Time a stage until the scope is dropped.
    pub fn scope(&self, stage: Stage, bytes: u64) -> StageScope {
        StageScope {
            metrics: self.clone(),
            stage,
            bytes,
            started: self.start(),
        }
    }
}

/// RAII sample of one stage.
pub struct StageScope {
    metrics: StageMetrics,
    stage: Stage,
    bytes: u64,
    started: Timing,
}

impl StageScope {
    /// Set the byte count recorded with the sample.
    #[doc(hidden)] // test support
    pub fn set_bytes(&mut self, bytes: u64) {
        self.bytes = bytes;
    }

    /// Record now; later calls and drop do nothing.
    pub fn finish(&mut self) {
        self.metrics
            .record(self.stage, self.started.take(), self.bytes);
    }
}

impl Drop for StageScope {
    fn drop(&mut self) {
        self.finish();
    }
}

impl std::fmt::Debug for SsdPoolingMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SsdPoolingMetrics(active={})", self.state.is_some())
    }
}

impl std::fmt::Debug for StageMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StageMetrics(active={})", self.state.is_some())
    }
}

impl std::fmt::Debug for NixlXferMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NixlXferMetrics(active={})", self.state.is_some())
    }
}

impl std::fmt::Debug for NativeCallMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NativeCallMetrics(active={})", self.state.is_some())
    }
}
