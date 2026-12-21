// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! In-memory exporters for tests (feature `otel`).
//!
//! A [`MemorySink`] routes the SDK of sessions that start while it lives to memory; create
//! it before the first session of the process (the SDK of a running session is not
//! replaced) and drop it after the last. Reads flush first.
#![doc(hidden)]

use std::collections::BTreeMap;

use opentelemetry::Value as OValue;
use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData};
use opentelemetry_sdk::metrics::InMemoryMetricExporter;
use opentelemetry_sdk::trace::{InMemorySpanExporter, SpanData};

use super::sdk::OVERRIDE;

/// The exporters the SDK uses while a [`MemorySink`] lives.
#[derive(Clone)]
pub struct Sink {
    pub(super) spans: InMemorySpanExporter,
    pub(super) metrics: InMemoryMetricExporter,
}

/// One data point of a metric: a sum or gauge value, or a histogram's sum and count.
#[derive(Debug, Clone, Default)]
pub struct MetricPoint {
    /// Attributes as text.
    pub attributes: BTreeMap<String, String>,
    /// Sum / gauge value or histogram sum.
    pub value: f64,
    /// Histogram count (0 otherwise).
    pub count: u64,
}

/// A finished span.
#[derive(Debug, Clone, Default)]
pub struct FinishedSpan {
    /// Span name.
    pub name: String,
    /// Trace id, hex.
    pub trace_id: String,
    /// Span id, hex.
    pub span_id: String,
    /// Parent span id, hex; empty for a root.
    pub parent_span_id: String,
    /// Attribute values as text.
    pub attributes: BTreeMap<String, String>,
    /// Span ids of the linked spans.
    pub links: Vec<String>,
    /// Event names.
    pub events: Vec<String>,
    /// Nanoseconds since the Unix epoch.
    pub start_ns: i128,
    /// Nanoseconds since the Unix epoch.
    pub end_ns: i128,
    /// The status is ERROR.
    pub error: bool,
    /// Span kind.
    pub kind: String,
    /// Resource attributes of the SDK.
    pub resource: BTreeMap<String, String>,
}

/// Routes the SDK to memory while it lives.
pub struct MemorySink {
    sink: Sink,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn text(v: &OValue) -> String {
    v.as_str().into_owned()
}

fn ns(t: std::time::SystemTime) -> i128 {
    match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(_) => 0,
    }
}

impl MemorySink {
    /// Install the sink for sessions that start from now on.
    pub fn new() -> MemorySink {
        let sink = Sink {
            spans: InMemorySpanExporter::default(),
            metrics: InMemoryMetricExporter::default(),
        };
        *OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = Some(sink.clone());
        MemorySink { sink }
    }

    /// The latest cumulative points of the metric `name`.
    #[doc(hidden)] // test support
    pub fn metric(&self, name: &str) -> Vec<MetricPoint> {
        super::force_flush();
        let all = self.sink.metrics.get_finished_metrics().unwrap_or_default();
        for rm in all.iter().rev() {
            for sm in rm.scope_metrics() {
                if let Some(m) = sm.metrics().find(|m| m.name() == name) {
                    return points(m.data());
                }
            }
        }
        Vec::new()
    }

    /// All spans finished so far.
    #[doc(hidden)] // test support
    pub fn spans(&self) -> Vec<FinishedSpan> {
        super::force_flush();
        let spans = self.sink.spans.get_finished_spans().unwrap_or_default();
        spans.iter().map(finished).collect()
    }

    /// Forget the spans recorded so far.
    #[doc(hidden)] // test support
    pub fn reset_spans(&self) {
        self.sink.spans.reset();
    }
}

impl Default for MemorySink {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for MemorySink {
    fn drop(&mut self) {
        *OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

fn finished(s: &SpanData) -> FinishedSpan {
    let parent = if s.parent_span_id == opentelemetry::trace::SpanId::INVALID {
        String::new()
    } else {
        hex(&s.parent_span_id.to_bytes())
    };
    FinishedSpan {
        name: s.name.to_string(),
        trace_id: hex(&s.span_context.trace_id().to_bytes()),
        span_id: hex(&s.span_context.span_id().to_bytes()),
        parent_span_id: parent,
        attributes: s
            .attributes
            .iter()
            .map(|kv| (kv.key.to_string(), text(&kv.value)))
            .collect(),
        links: s
            .links
            .iter()
            .map(|l| hex(&l.span_context.span_id().to_bytes()))
            .collect(),
        events: s.events.iter().map(|e| e.name.to_string()).collect(),
        start_ns: ns(s.start_time),
        end_ns: ns(s.end_time),
        error: matches!(s.status, opentelemetry::trace::Status::Error { .. }),
        kind: format!("{:?}", s.span_kind),
        resource: BTreeMap::new(),
    }
}

fn attrs<'a>(it: impl Iterator<Item = &'a opentelemetry::KeyValue>) -> BTreeMap<String, String> {
    it.map(|kv| (kv.key.to_string(), text(&kv.value))).collect()
}

fn points(data: &AggregatedMetrics) -> Vec<MetricPoint> {
    fn from<T: Copy + Into<f64>>(d: &MetricData<T>) -> Vec<MetricPoint> {
        match d {
            MetricData::Gauge(g) => g
                .data_points()
                .map(|p| MetricPoint {
                    attributes: attrs(p.attributes()),
                    value: p.value().into(),
                    count: 0,
                })
                .collect(),
            MetricData::Sum(s) => s
                .data_points()
                .map(|p| MetricPoint {
                    attributes: attrs(p.attributes()),
                    value: p.value().into(),
                    count: 0,
                })
                .collect(),
            MetricData::Histogram(h) => h
                .data_points()
                .map(|p| MetricPoint {
                    attributes: attrs(p.attributes()),
                    value: p.sum().into(),
                    count: p.count(),
                })
                .collect(),
            MetricData::ExponentialHistogram(_) => Vec::new(),
        }
    }
    match data {
        AggregatedMetrics::F64(d) => from(d),
        AggregatedMetrics::U64(d) => {
            // u64 has no lossless Into<f64>; convert the points by hand.
            match d {
                MetricData::Sum(s) => s
                    .data_points()
                    .map(|p| MetricPoint {
                        attributes: attrs(p.attributes()),
                        value: p.value() as f64,
                        count: 0,
                    })
                    .collect(),
                MetricData::Gauge(g) => g
                    .data_points()
                    .map(|p| MetricPoint {
                        attributes: attrs(p.attributes()),
                        value: p.value() as f64,
                        count: 0,
                    })
                    .collect(),
                _ => Vec::new(),
            }
        }
        AggregatedMetrics::I64(d) => match d {
            MetricData::Sum(s) => s
                .data_points()
                .map(|p| MetricPoint {
                    attributes: attrs(p.attributes()),
                    value: p.value() as f64,
                    count: 0,
                })
                .collect(),
            MetricData::Gauge(g) => g
                .data_points()
                .map(|p| MetricPoint {
                    attributes: attrs(p.attributes()),
                    value: p.value() as f64,
                    count: 0,
                })
                .collect(),
            _ => Vec::new(),
        },
    }
}
