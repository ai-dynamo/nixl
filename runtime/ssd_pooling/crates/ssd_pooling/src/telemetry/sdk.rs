// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The OpenTelemetry SDK behind the facade (feature `otel`).
//!
//! The SDK is created on a scratch thread: the blocking `reqwest` client of the OTLP/HTTP
//! exporter must not be built or dropped inside a tokio runtime, and an Agent may be created
//! or closed from one. Its batch processor and metric reader run on their own threads.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime};

use opentelemetry::metrics::{Counter, Histogram, Meter, MeterProvider, UpDownCounter};
use opentelemetry::trace::{
    Link, Span as _, SpanContext, SpanId, SpanKind as OKind, Status, TraceContextExt, TraceFlags,
    TraceId, TraceState, Tracer as _, TracerProvider as _,
};
use opentelemetry::{Context as OContext, KeyValue};
use opentelemetry_otlp::{Protocol, WithExportConfig};
use opentelemetry_sdk::metrics::{MeterProviderBuilder, PeriodicReader, SdkMeterProvider};
use opentelemetry_sdk::resource::Resource;
use opentelemetry_sdk::trace::{Sampler, SdkTracer, SdkTracerProvider, TracerProviderBuilder};

use super::{Attr, Attrs, Context, Detail, SpanKind, Timing, Value};

const SCOPE: &str = "nixl_ssd_pooling";

/// The SDK and its registry of instruments, alive from the first to the last session.
pub(super) struct Sdk {
    tracer_provider: SdkTracerProvider,
    meter_provider: SdkMeterProvider,
    tracer: SdkTracer,
    meter: Meter,
    instruments: Mutex<HashMap<String, Instrument>>,
}

#[derive(Clone)]
enum Instrument {
    Counter(Counter<u64>),
    UpDown(UpDownCounter<i64>),
    Histogram(Histogram<f64>),
    Gauge(Arc<GaugeSlots>),
}

/// The SDK of this process, if telemetry is on.
static CURRENT: RwLock<Option<Arc<Sdk>>> = RwLock::new(None);

fn current() -> Option<Arc<Sdk>> {
    CURRENT.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// In-memory exporters of the tests; set before the first session of the process.
#[cfg(feature = "otel-testing")]
pub(super) static OVERRIDE: Mutex<Option<super::testing::Sink>> = Mutex::new(None);

fn env_text(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Telemetry is on if `OTEL_SDK_DISABLED` is not "true" and an OTLP endpoint is set.
pub(super) fn wanted() -> bool {
    env_text("OTEL_SDK_DISABLED").as_deref() != Some("true")
        && (env_text("OTEL_EXPORTER_OTLP_ENDPOINT").is_some()
            || env_text("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT").is_some()
            || env_text("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT").is_some()
            || sink_installed())
}

#[cfg(feature = "otel-testing")]
fn sink_installed() -> bool {
    OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

#[cfg(not(feature = "otel-testing"))]
fn sink_installed() -> bool {
    false
}

/// `NIXL_SSD_POOLING_TRACE_DETAIL`: batch|chunk|key|native, default key.
pub(super) fn parse_detail() -> Detail {
    let text = env_text("NIXL_SSD_POOLING_TRACE_DETAIL").unwrap_or_else(|| "key".into());
    match text.as_str() {
        "batch" => Detail::Batch,
        "chunk" => Detail::Chunk,
        "key" => Detail::Key,
        "native" => Detail::Native,
        _ => {
            tracing::warn!("NIXL_SSD_POOLING_TRACE_DETAIL={text} is not batch|chunk|key|native");
            Detail::Key
        }
    }
}

/// `OTEL_TRACES_SAMPLER` (default parentbased_always_on) and `OTEL_TRACES_SAMPLER_ARG`.
fn make_sampler() -> Sampler {
    let name = env_text("OTEL_TRACES_SAMPLER").unwrap_or_else(|| "parentbased_always_on".into());
    let (parent_based, kind) = match name.strip_prefix("parentbased_") {
        Some(k) => (true, k),
        None => (false, name.as_str()),
    };
    let root = match kind {
        "always_off" => Sampler::AlwaysOff,
        "traceidratio" => Sampler::TraceIdRatioBased(
            env_text("OTEL_TRACES_SAMPLER_ARG")
                .and_then(|a| a.parse().ok())
                .unwrap_or(1.0),
        ),
        other => {
            if other != "always_on" {
                tracing::warn!("unsupported OTEL_TRACES_SAMPLER={name}, using always_on");
            }
            Sampler::AlwaysOn
        }
    };
    if parent_based {
        Sampler::ParentBased(Box::new(root))
    } else {
        root
    }
}

/// `service.name` (default nixl_ssd_pooling) and `host.name`, overridden by
/// `OTEL_RESOURCE_ATTRIBUTES` and `OTEL_SERVICE_NAME`.
fn make_resource() -> Resource {
    let mut attrs: BTreeMap<String, String> = BTreeMap::new();
    attrs.insert("service.name".into(), "nixl_ssd_pooling".into());
    let mut host = [0u8; 256];
    // SAFETY: the buffer is valid for 255 bytes and gethostname NUL-terminates within it.
    if unsafe { libc::gethostname(host.as_mut_ptr().cast(), host.len() - 1) } == 0 {
        let end = host.iter().position(|&b| b == 0).unwrap_or(0);
        attrs.insert(
            "host.name".into(),
            String::from_utf8_lossy(&host[..end]).into_owned(),
        );
    }
    if let Some(list) = env_text("OTEL_RESOURCE_ATTRIBUTES") {
        for pair in list.split(',') {
            if let Some((k, v)) = pair.split_once('=') {
                if !k.trim().is_empty() {
                    attrs.insert(k.trim().into(), v.trim().into());
                }
            }
        }
    }
    if let Some(service) = env_text("OTEL_SERVICE_NAME") {
        attrs.insert("service.name".into(), service);
    }
    Resource::builder_empty()
        .with_attributes(attrs.into_iter().map(|(k, v)| KeyValue::new(k, v)))
        .build()
}

fn create_sdk() -> Result<Arc<Sdk>, String> {
    let resource = make_resource();
    let tp = SdkTracerProvider::builder()
        .with_resource(resource.clone())
        .with_sampler(make_sampler());
    let mp = SdkMeterProvider::builder().with_resource(resource);
    // A sink never exports on its own (tests): the test support flushes it when it reads.
    #[cfg(feature = "otel-testing")]
    if let Some(sink) = OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        let reader = PeriodicReader::builder(sink.metrics)
            .with_interval(Duration::from_millis(3_600_000))
            .build();
        return Ok(assemble(
            tp.with_simple_exporter(sink.spans),
            mp.with_reader(reader),
        ));
    }
    let interval_ms = env_text("OTEL_METRIC_EXPORT_INTERVAL")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(5000)
        .max(2);
    let timeout = Duration::from_millis((interval_ms - 1).min(10_000));
    let interval = Duration::from_millis(interval_ms);
    let spans = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_protocol(Protocol::HttpBinary)
        .build()
        .map_err(|e| e.to_string())?;
    let metrics = opentelemetry_otlp::MetricExporter::builder()
        .with_http()
        .with_protocol(Protocol::HttpBinary)
        .with_timeout(timeout)
        .build()
        .map_err(|e| e.to_string())?;
    let reader = PeriodicReader::builder(metrics)
        .with_interval(interval)
        .build();
    Ok(assemble(
        tp.with_batch_exporter(spans),
        mp.with_reader(reader),
    ))
}

fn assemble(tp: TracerProviderBuilder, mp: MeterProviderBuilder) -> Arc<Sdk> {
    let tracer_provider = tp.build();
    let meter_provider = mp.build();
    let tracer = tracer_provider.tracer(SCOPE);
    let meter = meter_provider.meter(SCOPE);
    Arc::new(Sdk {
        tracer_provider,
        meter_provider,
        tracer,
        meter,
        instruments: Mutex::new(HashMap::new()),
    })
}

/// Run `f` on a fresh thread without a tokio context and wait for it.
fn off_runtime<T: Send>(f: impl FnOnce() -> T + Send) -> Option<T> {
    std::thread::scope(|s| s.spawn(f).join().ok())
}

/// Create the SDK from the environment and publish it; false if setup failed.
pub(super) fn start() -> bool {
    match off_runtime(create_sdk) {
        Some(Ok(sdk)) => {
            *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = Some(sdk);
            true
        }
        Some(Err(e)) => {
            tracing::error!("telemetry disabled, SDK setup failed: {e}");
            false
        }
        None => {
            tracing::error!("telemetry disabled, SDK setup panicked");
            false
        }
    }
}

/// Flush and shut the SDK down (the last session).
pub(super) fn stop() {
    let dying = CURRENT.write().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(sdk) = dying {
        off_runtime(move || {
            warn_failed("flush traces", sdk.tracer_provider.force_flush());
            warn_failed("flush metrics", sdk.meter_provider.force_flush());
            warn_failed(
                "shut down the trace exporter",
                sdk.tracer_provider.shutdown(),
            );
            warn_failed(
                "shut down the metric exporter",
                sdk.meter_provider.shutdown(),
            );
        });
    }
}

/// Log a failed flush or shutdown of the SDK (the data of the last interval may be lost).
fn warn_failed<E: std::fmt::Display>(what: &str, result: Result<(), E>) {
    if let Err(e) = result {
        tracing::warn!("telemetry: failed to {what}: {e}");
    }
}

/// Export everything recorded so far now.
#[cfg(feature = "otel-testing")]
pub(super) fn flush() {
    if let Some(sdk) = current() {
        warn_failed("flush traces", sdk.tracer_provider.force_flush());
        warn_failed("flush metrics", sdk.meter_provider.force_flush());
    }
}

/// Converts steady-clock times to wall-clock span times against one anchor pair, so that
/// equal instants give equal timestamps (spans that share a request's timing match exactly).
fn to_system(t: Instant) -> SystemTime {
    static ANCHOR: std::sync::OnceLock<(Instant, SystemTime)> = std::sync::OnceLock::new();
    let (mono, wall) = *ANCHOR.get_or_init(|| (Instant::now(), SystemTime::now()));
    if t >= mono {
        wall + (t - mono)
    } else {
        wall.checked_sub(mono - t).unwrap_or(SystemTime::UNIX_EPOCH)
    }
}

fn to_span_context(c: &Context) -> SpanContext {
    SpanContext::new(
        TraceId::from_bytes(c.trace_id),
        SpanId::from_bytes(c.span_id),
        TraceFlags::new(c.flags),
        true,
        TraceState::default(),
    )
}

pub(super) fn key_value(a: &Attr) -> KeyValue {
    match &a.value {
        Value::Bool(v) => KeyValue::new(a.key, *v),
        Value::Int(v) => KeyValue::new(a.key, *v),
        Value::Double(v) => KeyValue::new(a.key, *v),
        Value::Str(v) => KeyValue::new(a.key, v.clone()),
    }
}

/// A live SDK span.
pub(crate) struct SpanState {
    span: opentelemetry_sdk::trace::Span,
}

impl SpanState {
    pub(super) fn start(
        name: &str,
        parent: &Context,
        kind: SpanKind,
        attrs: Attrs,
        links: &[Context],
        start: Timing,
    ) -> Option<SpanState> {
        // None if telemetry was switched off between the caller's check and here.
        let sdk = current()?;
        let parent_cx = if parent.valid() {
            OContext::new().with_remote_span_context(to_span_context(parent))
        } else {
            OContext::new()
        };
        let mut builder = sdk
            .tracer
            .span_builder(name.to_owned())
            .with_kind(match kind {
                SpanKind::Internal => OKind::Internal,
                SpanKind::Server => OKind::Server,
                SpanKind::Client => OKind::Client,
            });
        builder = builder.with_attributes(attrs.iter().map(key_value));
        let links: Vec<Link> = links
            .iter()
            .filter(|l| l.valid())
            .map(|l| Link::with_context(to_span_context(l)))
            .collect();
        if !links.is_empty() {
            builder = builder.with_links(links);
        }
        if let Some(t) = start {
            builder = builder.with_start_time(to_system(t));
        }
        Some(SpanState {
            span: sdk.tracer.build_with_context(builder, &parent_cx),
        })
    }

    pub(super) fn set(&mut self, key: &'static str, value: Value) {
        self.span.set_attribute(key_value(&Attr { key, value }));
    }

    pub(super) fn event(&mut self, name: &'static str) {
        self.span.add_event(name, Vec::new());
    }

    pub(super) fn error(&mut self, description: &str) {
        self.span.set_status(Status::error(description.to_owned()));
    }

    pub(super) fn context(&self) -> Context {
        let sc = self.span.span_context();
        if !sc.is_valid() {
            return Context::default();
        }
        Context {
            trace_id: sc.trace_id().to_bytes(),
            span_id: sc.span_id().to_bytes(),
            flags: sc.trace_flags().to_u8(),
        }
    }

    pub(super) fn end(mut self, at: Option<Instant>) {
        match at {
            Some(t) => self.span.end_with_timestamp(to_system(t)),
            None => self.span.end(),
        }
    }
}

// ---- instruments -------------------------------------------------------------------------

fn registered(name: &str, make: impl FnOnce(&Sdk) -> Instrument) -> Option<Instrument> {
    let sdk = current()?;
    let mut map = sdk.instruments.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(found) = map.get(name) {
        return Some(found.clone());
    }
    let inst = make(&sdk);
    map.insert(name.to_owned(), inst.clone());
    Some(inst)
}

pub(super) fn counter(name: &str, unit: &str, desc: &str) -> Option<Counter<u64>> {
    match registered(name, |s| {
        Instrument::Counter(
            s.meter
                .u64_counter(name.to_owned())
                .with_unit(unit.to_owned())
                .with_description(desc.to_owned())
                .build(),
        )
    })? {
        Instrument::Counter(c) => Some(c),
        _ => None,
    }
}

pub(super) fn up_down(name: &str, unit: &str, desc: &str) -> Option<UpDownCounter<i64>> {
    match registered(name, |s| {
        Instrument::UpDown(
            s.meter
                .i64_up_down_counter(name.to_owned())
                .with_unit(unit.to_owned())
                .with_description(desc.to_owned())
                .build(),
        )
    })? {
        Instrument::UpDown(c) => Some(c),
        _ => None,
    }
}

pub(super) fn histogram(
    name: &str,
    unit: &str,
    desc: &str,
    boundaries: Vec<f64>,
) -> Option<Histogram<f64>> {
    match registered(name, |s| {
        Instrument::Histogram(
            s.meter
                .f64_histogram(name.to_owned())
                .with_unit(unit.to_owned())
                .with_description(desc.to_owned())
                .with_boundaries(boundaries)
                .build(),
        )
    })? {
        Instrument::Histogram(c) => Some(c),
        _ => None,
    }
}

/// Callbacks of the Agents registered on one gauge name.
#[derive(Default)]
pub(super) struct GaugeSlots {
    slots: Mutex<Vec<Weak<GaugeSlot>>>,
}

type GaugeFn = Box<dyn Fn(&Observer<'_>) + Send + Sync>;

/// One Agent's callback; removed on drop.
pub(crate) struct GaugeSlot {
    callback: Mutex<Option<GaugeFn>>,
}

/// Passed to a gauge callback; each `observe` reports one data point.
pub struct Observer<'a> {
    inner: &'a dyn opentelemetry::metrics::AsyncInstrument<f64>,
}

impl Observer<'_> {
    /// Report `value` with `attrs`.
    pub fn observe(&self, value: f64, attrs: &[Attr]) {
        let kv: Vec<KeyValue> = attrs.iter().map(key_value).collect();
        self.inner.observe(value, &kv);
    }
}

pub(super) fn gauge(
    name: &str,
    unit: &str,
    desc: &str,
    callback: GaugeFn,
) -> Option<Arc<GaugeSlot>> {
    let Instrument::Gauge(slots) = registered(name, |s| {
        let slots = Arc::new(GaugeSlots::default());
        let shared = slots.clone();
        let _gauge = s
            .meter
            .f64_observable_gauge(name.to_owned())
            .with_unit(unit.to_owned())
            .with_description(desc.to_owned())
            .with_callback(move |observer| {
                let out = Observer { inner: observer };
                let live: Vec<Arc<GaugeSlot>> = {
                    let mut list = shared.slots.lock().unwrap_or_else(|e| e.into_inner());
                    list.retain(|w| w.strong_count() > 0);
                    list.iter().filter_map(Weak::upgrade).collect()
                };
                for slot in live {
                    if let Some(cb) = slot
                        .callback
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                    {
                        cb(&out);
                    }
                }
            })
            .build();
        Instrument::Gauge(slots)
    })?
    else {
        return None;
    };
    let slot = Arc::new(GaugeSlot {
        callback: Mutex::new(Some(callback)),
    });
    slots
        .slots
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(&slot));
    Some(slot)
}

impl Drop for GaugeSlot {
    fn drop(&mut self) {
        *self.callback.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

impl GaugeSlot {
    /// Stop the callback now (before the state it reads goes away).
    pub(super) fn disable(&self) {
        *self.callback.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static ENV: Mutex<()> = Mutex::new(());

    fn service(r: &Resource) -> String {
        r.get(&opentelemetry::Key::new("service.name"))
            .map(|v| v.as_str().into_owned())
            .unwrap_or_default()
    }

    #[test]
    fn service_name_follows_the_standard_environment() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        for v in ["OTEL_SERVICE_NAME", "OTEL_RESOURCE_ATTRIBUTES"] {
            std::env::remove_var(v);
        }
        let r = make_resource();
        assert_eq!(service(&r), "nixl_ssd_pooling");
        assert!(r.get(&opentelemetry::Key::new("host.name")).is_some());
        // service.name in OTEL_RESOURCE_ATTRIBUTES is honoured, other attributes are added.
        std::env::set_var(
            "OTEL_RESOURCE_ATTRIBUTES",
            "service.name=from-attrs, team=io",
        );
        let r = make_resource();
        assert_eq!(service(&r), "from-attrs");
        assert_eq!(
            r.get(&opentelemetry::Key::new("team"))
                .map(|v| v.as_str().into_owned()),
            Some("io".into())
        );
        // OTEL_SERVICE_NAME wins.
        std::env::set_var("OTEL_SERVICE_NAME", "from-name");
        assert_eq!(service(&make_resource()), "from-name");
        for v in ["OTEL_SERVICE_NAME", "OTEL_RESOURCE_ATTRIBUTES"] {
            std::env::remove_var(v);
        }
    }

    #[test]
    fn sampler_names() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        std::env::remove_var("OTEL_TRACES_SAMPLER");
        assert!(matches!(make_sampler(), Sampler::ParentBased(_)));
        std::env::set_var("OTEL_TRACES_SAMPLER", "traceidratio");
        std::env::set_var("OTEL_TRACES_SAMPLER_ARG", "0.25");
        assert!(matches!(make_sampler(), Sampler::TraceIdRatioBased(r) if r == 0.25));
        std::env::set_var("OTEL_TRACES_SAMPLER", "always_off");
        assert!(matches!(make_sampler(), Sampler::AlwaysOff));
        std::env::remove_var("OTEL_TRACES_SAMPLER");
        std::env::remove_var("OTEL_TRACES_SAMPLER_ARG");
    }
}
