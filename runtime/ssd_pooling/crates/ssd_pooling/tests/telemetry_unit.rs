// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The telemetry facade against the in-memory exporters (feature `otel`).
#![cfg(feature = "otel-testing")]

use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use ssd_pooling::telemetry::testing::{FinishedSpan, MemorySink};
use ssd_pooling::telemetry::{
    self, attr, child_span, child_span_plain, client_span, enabled, key_label, server_span,
    start_timing, BatchOp, Context, Counter, Detail, GaugeRegistration, Histogram, KeySpans,
    Labels, NixlXferLabels, NixlXferMetrics, Session, Span, SpanKind, SsdPoolingMetrics, Stage,
    StageMetrics, StagingUse, Volume, VolumeTally, XferTraceInfo,
};

/// The SDK and the environment are process-global: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

struct Env {
    sink: MemorySink,
    _session: Session,
    _guard: MutexGuard<'static, ()>,
}

const VARS: [&str; 8] = [
    "OTEL_SDK_DISABLED",
    "OTEL_TRACES_SAMPLER",
    "OTEL_TRACES_SAMPLER_ARG",
    "OTEL_SERVICE_NAME",
    "OTEL_RESOURCE_ATTRIBUTES",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "NIXL_SSD_POOLING_TRACE_DETAIL",
    "OTEL_METRIC_EXPORT_INTERVAL",
];

fn clean() {
    for v in VARS {
        std::env::remove_var(v);
    }
}

impl Env {
    fn new(vars: &[(&str, &str)]) -> Env {
        let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        clean();
        for (k, v) in vars {
            std::env::set_var(k, v);
        }
        let sink = MemorySink::new();
        Env {
            sink,
            _session: Session::new(),
            _guard: guard,
        }
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        clean();
    }
}

const PARENT: Context = Context {
    trace_id: [0xa; 16],
    span_id: [0xb; 8],
    flags: 1,
};

fn by_name<'a>(spans: &'a [FinishedSpan], name: &str) -> &'a FinishedSpan {
    spans
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("no span {name}"))
}

fn value(sink: &MemorySink, name: &str, want: &[(&str, &str)]) -> f64 {
    sink.metric(name)
        .iter()
        .filter(|p| {
            want.iter()
                .all(|(k, v)| p.attributes.get(*k).map(String::as_str) == Some(*v))
        })
        .map(|p| p.value)
        .sum()
}

#[test]
fn disabled_path_is_inert() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    clean();
    let _session = Session::new(); // No endpoint: telemetry stays off.
    assert!(!enabled());
    assert!(start_timing().is_none());
    let mut span = Span::new("x", &PARENT, SpanKind::Internal, vec![], &[], None);
    assert!(!span.is_some());
    span.set("k", || panic!("a null span evaluates nothing"));
    assert!(!span.context().valid());
    let child = child_span(
        Detail::Batch,
        "c",
        &PARENT,
        || panic!("not evaluated"),
        None,
    );
    assert!(!child.is_some());
    assert!(!server_span("s", &PARENT, || panic!("not evaluated")).is_some());
    let metrics = SsdPoolingMetrics::new("a");
    assert!(!metrics.active());
    assert!(metrics.start().is_none());
    let mut timer = metrics.batch(BatchOp::Load);
    timer.set_outcome("SUCCESS");
    timer.finish();
    assert!(!NixlXferMetrics::new(&NixlXferLabels {
        agent: "a".into(),
        label: "g3".into(),
        backend: "POSIX".into(),
    })
    .active());
    assert!(GaugeRegistration::create("g", "u", "d", |_| {}).is_none());
    let mut tally = VolumeTally::new(&metrics, Volume::LoadLocal, Volume::LoadRemote);
    tally.add_local(10);
    tally.flush();
    // Instruments built while off are inert.
    Counter::new("c", "u", "d").add(1, &Labels::new(&[attr("a", 1usize)]));
    Histogram::new("h", "u", "d").record(1.0, &Labels::default());
    let mut keys = KeySpans::default();
    keys.start("k", 3, |_| PARENT, |_| panic!("not evaluated"), &[], None);
    assert!(keys.is_empty());
}

#[test]
fn sdk_disabled_emits_nothing() {
    let env = Env::new(&[("OTEL_SDK_DISABLED", "true")]);
    assert!(!enabled());
    Span::new(
        "x",
        &Context::default(),
        SpanKind::Internal,
        vec![],
        &[],
        None,
    );
    assert!(env.sink.spans().is_empty());
}

#[test]
fn spans_inherit_explicit_parents_and_keep_times() {
    let env = Env::new(&[]);
    assert!(enabled());
    let start = start_timing().expect("clock while enabled");
    std::thread::sleep(Duration::from_millis(2));
    let mut root = Span::new(
        "root",
        &PARENT,
        SpanKind::Internal,
        vec![attr("n", 7usize), attr("s", "text"), attr("b", true)],
        &[],
        Some(start),
    );
    let ctx = root.context();
    assert!(ctx.valid() && ctx.sampled());
    assert_eq!(ctx.trace_id, PARENT.trace_id);
    let mut child = child_span(Detail::Batch, "child", &ctx, Vec::new, None);
    child.set_int("late", 1);
    let end = std::time::Instant::now();
    child.end();
    root.end_at(end);
    // Children need a valid, sampled parent: an invalid or unsampled one gives nothing.
    assert!(!child_span_plain(Detail::Batch, "orphan", &Context::default(), None).is_some());
    let unsampled = Context { flags: 0, ..PARENT };
    assert!(!child_span_plain(Detail::Batch, "unsampled", &unsampled, None).is_some());
    // A server span needs a sampled remote parent; a client span likewise.
    assert!(!server_span("s", &unsampled, Vec::new).is_some());
    assert!(!client_span("c", &Context::default(), Vec::new).is_some());
    let mut server = server_span("srv", &ctx, || vec![attr("requester", "r")]);
    server.end();
    let spans = env.sink.spans();
    let root = by_name(&spans, "root");
    assert_eq!(root.parent_span_id, hex(&PARENT.span_id));
    assert_eq!(root.attributes["n"], "7");
    assert_eq!(root.attributes["b"], "true");
    assert!(
        root.end_ns - root.start_ns >= 2_000_000,
        "kept the early start"
    );
    let child = by_name(&spans, "child");
    assert_eq!(child.parent_span_id, root.span_id);
    assert_eq!(child.attributes["late"], "1");
    assert_eq!(by_name(&spans, "srv").kind, "Server");
    assert!(!spans
        .iter()
        .any(|s| s.name == "orphan" || s.name == "unsampled"));
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn span_finish_sets_status_and_ends_once() {
    let env = Env::new(&[]);
    let mut s = Span::new(
        "batch",
        &Context::default(),
        SpanKind::Internal,
        vec![],
        &[],
        None,
    );
    s.add_event("quarantined");
    s.finish("ERROR", true);
    s.finish("SUCCESS", false); // Ended: nothing more.
    s.set_int("after", 1);
    let spans = env.sink.spans();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].attributes["status"], "ERROR");
    assert!(spans[0].error);
    assert_eq!(spans[0].events, vec!["quarantined".to_string()]);
    assert!(!spans[0].attributes.contains_key("after"));
    assert!(
        spans[0].parent_span_id.is_empty(),
        "an invalid parent starts a root"
    );
}

#[test]
fn key_spans_follow_their_parents_and_stay_empty_without_one() {
    let env = Env::new(&[]);
    let mut none = KeySpans::default();
    none.start("key.x", 2, |_| Context::default(), |_| vec![], &[], None);
    assert!(none.is_empty());
    let mut keys = KeySpans::default();
    keys.start(
        "key.x",
        2,
        |_| PARENT,
        |i| vec![attr("i", i)],
        &[],
        start_timing(),
    );
    assert_eq!(keys.len(), 2);
    assert!(keys.context_of(1).valid());
    assert!(!keys.context_of(2).valid());
    keys.set_bool("retry_split", true);
    for i in 0..2 {
        keys.get_mut(i).unwrap().finish("SUCCESS", false);
    }
    let spans = env.sink.spans();
    assert_eq!(spans.iter().filter(|s| s.name == "key.x").count(), 2);
    assert!(spans.iter().all(|s| s.attributes["retry_split"] == "true"));
}

#[test]
fn detail_levels_limit_spans() {
    for (level, chunk, key) in [
        ("batch", false, false),
        ("chunk", true, false),
        ("key", true, true),
        ("native", true, true),
    ] {
        let _env = Env::new(&[("NIXL_SSD_POOLING_TRACE_DETAIL", level)]);
        assert!(telemetry::detail_at_least(Detail::Batch));
        assert_eq!(telemetry::detail_at_least(Detail::Chunk), chunk, "{level}");
        assert_eq!(telemetry::detail_at_least(Detail::Key), key, "{level}");
        assert_eq!(
            telemetry::detail_at_least(Detail::Native),
            level == "native"
        );
    }
    // An unknown value is reported and means key.
    let _env = Env::new(&[("NIXL_SSD_POOLING_TRACE_DETAIL", "bogus")]);
    assert!(telemetry::detail_at_least(Detail::Key));
    assert!(!telemetry::detail_at_least(Detail::Native));
}

#[test]
fn sampler_from_environment() {
    {
        let env = Env::new(&[("OTEL_TRACES_SAMPLER", "always_off")]);
        let mut s = Span::new(
            "off",
            &Context::default(),
            SpanKind::Internal,
            vec![],
            &[],
            None,
        );
        assert!(!s.context().sampled());
        s.end();
        assert!(env.sink.spans().is_empty());
        // Metrics do not depend on sampling.
        Counter::new("sampler.test", "By", "d").add(3, &Labels::default());
        assert_eq!(value(&env.sink, "sampler.test", &[]), 3.0);
    }
    {
        // parentbased: the sampled flag of the parent wins over the ratio.
        let env = Env::new(&[
            ("OTEL_TRACES_SAMPLER", "parentbased_traceidratio"),
            ("OTEL_TRACES_SAMPLER_ARG", "0"),
        ]);
        let mut s = Span::new("child", &PARENT, SpanKind::Internal, vec![], &[], None);
        assert!(s.context().sampled());
        s.end();
        let mut root = Span::new(
            "root",
            &Context::default(),
            SpanKind::Internal,
            vec![],
            &[],
            None,
        );
        assert!(!root.context().sampled());
        root.end();
        let spans = env.sink.spans();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].name, "child");
    }
    {
        let _env = Env::new(&[("OTEL_TRACES_SAMPLER", "always_on")]);
        let s = Span::new(
            "root",
            &Context::default(),
            SpanKind::Internal,
            vec![],
            &[],
            None,
        );
        assert!(s.context().sampled());
    }
}

#[test]
fn sessions_share_one_sdk_until_the_last_ends() {
    let env = Env::new(&[]);
    let second = Session::new();
    drop(second);
    assert!(enabled(), "the first session keeps the SDK alive");
    drop(env);
    assert!(!enabled());
}

#[test]
fn instruments_reach_the_reader() {
    let env = Env::new(&[]);
    let labels = Labels::new(&[attr("k", "v")]);
    let c1 = Counter::new("test.counter", "By", "d");
    let c2 = Counter::new("test.counter", "By", "d"); // Same instrument.
    c1.add(2, &labels);
    c2.add(3, &labels);
    telemetry::UpDownCounter::new("test.updown", "{r}", "d").add(-4, &labels);
    let h = Histogram::new("test.hist", "us", "d");
    h.record(10.0, &labels);
    h.record(30.0, &labels);
    let gauge = GaugeRegistration::create("test.gauge", "{g}", "d", |o| {
        o.observe(42.0, &[attr("g", "x")]);
    })
    .expect("gauge");
    assert_eq!(value(&env.sink, "test.counter", &[("k", "v")]), 5.0);
    assert_eq!(value(&env.sink, "test.updown", &[]), -4.0);
    let hist = env.sink.metric("test.hist");
    assert_eq!((hist[0].count, hist[0].value), (2, 40.0));
    assert_eq!(value(&env.sink, "test.gauge", &[("g", "x")]), 42.0);
    drop(gauge); // Unregistered: the callback no longer runs.
}

#[test]
fn ssd_pooling_timers_record_on_scope_exit_and_need_their_outcome() {
    let env = Env::new(&[]);
    let m = SsdPoolingMetrics::new("agent-1");
    assert!(m.active());
    {
        let _lookup = m.metadata_lookup("etcd");
        let mut batch = m.batch(BatchOp::Store);
        batch.set_outcome("SUCCESS");
    }
    {
        // No outcome: an abandoned batch leaves no sample.
        let _abandoned = m.batch(BatchOp::Load);
    }
    m.key_announce("client").finish();
    let batch = env.sink.metric("nixl.ssd_pooling.batch.duration");
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].attributes["op"], "store");
    assert_eq!(batch[0].attributes["status"], "SUCCESS");
    assert_eq!(batch[0].attributes["nixl.ssd_pooling.agent"], "agent-1");
    assert_eq!(
        batch_count(&env, "nixl.ssd_pooling.metadata.lookup.duration"),
        1.0
    );
    assert_eq!(
        batch_count(&env, "nixl.ssd_pooling.key.announce.duration"),
        1.0
    );
}

fn batch_count(env: &Env, name: &str) -> f64 {
    env.sink
        .metric(name)
        .iter()
        .map(|p| p.count as f64)
        .sum::<f64>()
}

#[test]
fn volume_tally_sums_by_peer_and_counts_once() {
    let env = Env::new(&[]);
    let m = SsdPoolingMetrics::new("a");
    let mut t = VolumeTally::new(&m, Volume::LoadLocal, Volume::LoadRemote);
    assert!(t.active());
    t.add_local(100);
    t.add_local(50);
    t.add_peer("p1", 10);
    t.add_peer("p1", 20);
    t.add_peer("p2", 5);
    t.flush();
    VolumeTally::new(&m, Volume::StoreLocal, Volume::StoreRemote).flush(); // Zero: nothing.
    let s = &env.sink;
    assert_eq!(value(s, "nixl.ssd_pooling.load.local.bytes", &[]), 150.0);
    assert_eq!(value(s, "nixl.ssd_pooling.load.local.keys", &[]), 2.0);
    assert_eq!(
        value(s, "nixl.ssd_pooling.load.remote.bytes", &[("owner", "p1")]),
        30.0
    );
    assert_eq!(
        value(
            s,
            "nixl.ssd_pooling.load.remote.objects",
            &[("owner", "p1")]
        ),
        2.0
    );
    assert_eq!(
        value(s, "nixl.ssd_pooling.load.remote.bytes", &[("owner", "p2")]),
        5.0
    );
    assert!(s.metric("nixl.ssd_pooling.store.local.bytes").is_empty());
}

#[test]
fn staging_metrics_are_per_use() {
    let env = Env::new(&[]);
    let m = SsdPoolingMetrics::new("a");
    let mut ok = m.staging_acquire(StagingUse::Serve);
    ok.set_outcome("ok");
    ok.finish();
    let mut late = m.staging_acquire(StagingUse::Receive);
    late.set_outcome("timeout");
    late.finish();
    drop(m.staging_acquire(StagingUse::Receive)); // Cancelled wait: no sample.
    m.staging_exhausted(StagingUse::Receive);
    m.staging_exhausted(StagingUse::Receive);
    m.staging_exhausted(StagingUse::Serve);
    let since = m.start();
    std::thread::sleep(Duration::from_millis(3));
    m.staging_empty_ended(since);
    m.staging_empty_ended(None); // Nothing started: nothing counted.
    let s = &env.sink;
    let acquire = s.metric("nixl.ssd_pooling.staging.acquire.duration");
    assert_eq!(acquire.len(), 2);
    assert!(acquire
        .iter()
        .any(|p| p.attributes["use"] == "SERVE" && p.attributes["outcome"] == "ok"));
    assert!(acquire
        .iter()
        .any(|p| p.attributes["use"] == "RECEIVE" && p.attributes["outcome"] == "timeout"));
    assert_eq!(
        value(
            s,
            "nixl.ssd_pooling.staging.exhausted",
            &[("use", "RECEIVE")]
        ),
        2.0
    );
    assert_eq!(
        value(s, "nixl.ssd_pooling.staging.exhausted", &[("use", "SERVE")]),
        1.0
    );
    assert!(value(s, "nixl.ssd_pooling.staging.empty.duration", &[]) >= 3000.0);
}

#[test]
fn stage_scope_records_when_dropped_early() {
    let env = Env::new(&[]);
    let stages = StageMetrics::new("a");
    {
        let mut scope = stages.scope(Stage::DiskPayload, 4096);
        scope.set_bytes(8192);
    } // Dropped without finish(), as when the transfer fails.
    stages.record(Stage::OwnerSlot, stages.start(), 0);
    stages.record(Stage::OwnerRead, None, 0); // Not started: no sample.
    let s = &env.sink;
    assert_eq!(
        value(
            s,
            "nixl.ssd_pooling.stage.bytes",
            &[("stage", "disk_payload_await")]
        ),
        8192.0
    );
    assert_eq!(batch_count(&env, "nixl.ssd_pooling.stage.duration"), 2.0);
    assert_eq!(
        value(
            s,
            "nixl.ssd_pooling.stage.duration",
            &[("stage", "owner_read_await")]
        ),
        0.0
    );
}

#[test]
fn nixl_requests_are_counted_and_traced() {
    let env = Env::new(&[("NIXL_SSD_POOLING_TRACE_DETAIL", "key")]);
    let xfers = NixlXferMetrics::new(&NixlXferLabels {
        agent: "agent".into(),
        label: "g3".into(),
        backend: "POSIX".into(),
    });
    assert!(xfers.active());
    let mut parent = Span::new("local.read", &PARENT, SpanKind::Internal, vec![], &[], None);
    let key = Span::new(
        "key.load",
        &parent.context(),
        SpanKind::Internal,
        vec![],
        &[],
        None,
    );
    let mut info = XferTraceInfo::with_parent(parent.context());
    info.keys.push(key.context());
    info.key_span_name = "key.ssd_read";
    info.queue_wait_us = Some(12);
    let mut scope = xfers.begin(false, || 4096, 2, &info);
    assert_eq!(
        value(
            &env.sink,
            "nixl.ssd_pooling.nixl.requests.inflight",
            &[("op", "READ")]
        ),
        1.0
    );
    scope.lap(telemetry::Phase::Create);
    scope.count_poll();
    scope.count_poll();
    scope.finish("NIXL_SUCCESS");
    scope.finish("NIXL_ERR_BACKEND"); // Once.
    let parent_span = hex(&parent.context().span_id);
    parent.end();
    drop(key);
    let s = &env.sink;
    let labels = [("nixl_agent", "g3"), ("backend", "POSIX"), ("op", "READ")];
    assert_eq!(
        value(s, "nixl.ssd_pooling.nixl.requests.inflight", &labels),
        0.0
    );
    assert_eq!(
        value(s, "nixl.ssd_pooling.nixl.requests.posted", &labels),
        1.0
    );
    assert_eq!(value(s, "nixl.ssd_pooling.nixl.bytes", &labels), 4096.0);
    assert_eq!(
        batch_count(&env, "nixl.ssd_pooling.nixl.request.duration"),
        1.0
    );
    let spans = s.spans();
    let x = by_name(&spans, "nixl.xfer");
    assert_eq!(x.attributes["status"], "NIXL_SUCCESS");
    assert_eq!(x.attributes["descriptors"], "2");
    assert_eq!(x.attributes["bytes"], "4096");
    assert_eq!(x.attributes["status_polls"], "2");
    assert_eq!(x.attributes["queue_wait_us"], "12");
    assert_eq!(x.parent_span_id, parent_span);
    let k = by_name(&spans, "key.ssd_read");
    assert_eq!(k.links, vec![x.span_id.clone()]);
    assert_eq!((k.start_ns, k.end_ns), (x.start_ns, x.end_ns));
    // A wrapper without a label is not observed.
    assert!(!NixlXferMetrics::new(&NixlXferLabels {
        agent: "agent".into(),
        label: String::new(),
        backend: "POSIX".into(),
    })
    .active());
}

#[test]
fn key_labels_are_printable_or_hex() {
    assert_eq!(key_label(b"plain key"), "plain key");
    assert_eq!(key_label(&[0x00, 0x7f, b'a']), "007f61");
    assert_eq!(key_label(&[b'x'; 200]).len(), 64);
}
