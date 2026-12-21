// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Internal telemetry facade.
//!
//! Everything here is a no-op without the cargo feature `otel` and costs one
//! relaxed atomic load per instrumentation site while no OTLP endpoint is configured. Spans
//! take their parent explicitly: the tasks of one agent interleave on one thread, so there is
//! no thread-local "current span".
//!
//! The rule for every timestamp: read the clock iff a recorder will
//! use the value, i.e. an active metric object or a span. The decision lives in the helpers
//! that produce a `Timing`, never at a call site; an empty timing costs no clock read.

use std::sync::atomic::{AtomicI32, Ordering};
use std::time::Instant;

mod metrics;
#[cfg(feature = "otel")]
mod sdk;
mod session;
#[cfg(feature = "otel-testing")]
pub mod testing;

pub use metrics::*;
#[cfg(feature = "otel-testing")]
pub(crate) use session::force_flush;
pub use session::Session;

/// `NIXL_SSD_POOLING_TRACE_DETAIL`; each level includes the previous ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Detail {
    /// Batch and request level spans.
    Batch = 0,
    /// Plus per-chunk spans (`nixl.xfer`, `local.read`, ...).
    Chunk = 1,
    /// Plus per-object `key.*` spans (default).
    Key = 2,
    /// Plus a histogram observation per native NIXL call.
    Native = 3,
}

/// -1 while telemetry is off, else the [`Detail`] value. Written by the session only.
pub(crate) static LEVEL: AtomicI32 = AtomicI32::new(-1);

/// True while a session is active and an exporter is configured.
#[inline]
pub fn enabled() -> bool {
    cfg!(feature = "otel") && LEVEL.load(Ordering::Relaxed) >= 0
}

/// True if telemetry is on and `NIXL_SSD_POOLING_TRACE_DETAIL` is at least `wanted`.
#[inline]
pub fn detail_at_least(wanted: Detail) -> bool {
    cfg!(feature = "otel") && LEVEL.load(Ordering::Relaxed) >= wanted as i32
}

/// A start time that exists only if something will record it.
pub(crate) type Timing = Option<Instant>;

/// Now if telemetry is on (a span or metric may use it), else empty without a clock read.
#[inline]
pub fn start_timing() -> Timing {
    if enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

/// Microseconds from `started` to now.
pub(crate) fn micros_since(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e6
}

/// W3C trace context: what a span passes to its children and what travels on the peer wire.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Context {
    /// Trace id.
    pub trace_id: [u8; 16],
    /// Span id.
    pub span_id: [u8; 8],
    /// W3C trace-flags; bit 0 is "sampled".
    pub flags: u8,
}

const HEX: &[u8; 16] = b"0123456789abcdef";

fn push_hex(out: &mut String, bytes: &[u8]) {
    for b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 15)] as char);
    }
}

/// Lower-case hex only, as W3C requires.
fn parse_hex(text: &[u8], out: &mut [u8]) -> bool {
    let nibble = |c: u8| HEX.iter().position(|&h| h == c);
    for (i, byte) in out.iter_mut().enumerate() {
        match (nibble(text[2 * i]), nibble(text[2 * i + 1])) {
            (Some(h), Some(l)) => *byte = (h << 4 | l) as u8,
            _ => return false,
        }
    }
    true
}

impl Context {
    /// Valid if neither id is all zero.
    pub fn valid(&self) -> bool {
        self.trace_id != [0; 16] && self.span_id != [0; 8]
    }

    /// The "sampled" trace flag.
    pub fn sampled(&self) -> bool {
        self.flags & 1 != 0
    }

    /// `00-<32 hex trace id>-<16 hex span id>-<2 hex flags>`.
    #[cfg(test)]
    pub(crate) fn traceparent(&self) -> String {
        let mut s = String::with_capacity(55);
        s.push_str("00-");
        push_hex(&mut s, &self.trace_id);
        s.push('-');
        push_hex(&mut s, &self.span_id);
        s.push('-');
        push_hex(&mut s, &[self.flags]);
        s
    }

    /// Parse a version-00 traceparent; `None` if malformed or with a zero id.
    pub fn parse(header: &str) -> Option<Context> {
        let h = header.as_bytes();
        // "00-" + 32 + "-" + 16 + "-" + 2; a later version may append fields, which we ignore.
        if h.len() < 55 || &h[..3] != b"00-" || h[35] != b'-' || h[52] != b'-' {
            return None;
        }
        if h.len() > 55 && h[55] != b'-' {
            return None;
        }
        let mut c = Context::default();
        let mut flags = [0u8; 1];
        if !parse_hex(&h[3..35], &mut c.trace_id)
            || !parse_hex(&h[36..52], &mut c.span_id)
            || !parse_hex(&h[53..55], &mut flags)
        {
            return None;
        }
        c.flags = flags[0];
        c.valid().then_some(c)
    }
}

/// True if a span at `minimum` detail below `parent` would be started: lets a caller skip
/// computing the attributes of a span that would be null.
#[inline]
pub(crate) fn span_wanted(minimum: Detail, parent: &Context) -> bool {
    detail_at_least(minimum) && parent.valid() && parent.sampled()
}

/// Context of the requester's `key.*` span of one object of a peer request: the trace of the
/// request with the object's `parent_span` id. Invalid below `key` detail, for an untraced
/// request or an object without a span id.
pub(crate) fn remote_key_context(trace: &Context, parent_span: [u8; 8]) -> Context {
    let key = Context {
        span_id: parent_span,
        ..*trace
    };
    if detail_at_least(Detail::Key) && trace.valid() && trace.sampled() && key.valid() {
        key
    } else {
        Context::default()
    }
}

/// Attribute value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Boolean.
    Bool(bool),
    /// Integer.
    Int(i64),
    /// Float.
    Double(f64),
    /// Text.
    Str(String),
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v)
    }
}
impl From<usize> for Value {
    fn from(v: usize) -> Self {
        Value::Int(v as i64)
    }
}
impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Value::Int(v as i64)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Double(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Str(v.to_owned())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::Str(v)
    }
}

/// One attribute; `key` is a literal.
#[derive(Debug, Clone, PartialEq)]
pub struct Attr {
    /// Attribute key.
    pub key: &'static str,
    /// Attribute value.
    pub value: Value,
}

/// Build an [`Attr`].
pub fn attr(key: &'static str, value: impl Into<Value>) -> Attr {
    Attr {
        key,
        value: value.into(),
    }
}

/// A list of attributes.
pub(crate) type Attrs = Vec<Attr>;

/// Span kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanKind {
    /// Internal.
    Internal,
    /// Server (the parent is remote).
    Server,
    /// Client.
    Client,
}

/// A movable, nullable span that ends when it is dropped. A default span, and any span
/// started while telemetry is off, is null: every member is then one branch without
/// allocation. An invalid `parent` starts a new root.
#[derive(Default)]
pub struct Span {
    state: Option<Box<SpanState>>,
}

#[cfg(feature = "otel")]
type SpanState = sdk::SpanState;
#[cfg(not(feature = "otel"))]
enum SpanState {}

impl Span {
    /// A null span.
    pub(crate) const fn none() -> Span {
        Span { state: None }
    }

    /// Start a span now (or at `start`, an earlier time) unless telemetry is off.
    pub fn new(
        name: &str,
        parent: &Context,
        kind: SpanKind,
        attrs: Attrs,
        links: &[Context],
        start: Timing,
    ) -> Span {
        if !enabled() {
            return Span::none();
        }
        #[cfg(feature = "otel")]
        {
            Span {
                state: sdk::SpanState::start(name, parent, kind, attrs, links, start).map(Box::new),
            }
        }
        #[cfg(not(feature = "otel"))]
        {
            let _ = (name, parent, kind, attrs, links, start);
            Span::none()
        }
    }

    /// True for a live span.
    #[inline]
    pub fn is_some(&self) -> bool {
        self.state.is_some()
    }

    /// Set an attribute; `make` is not called for a null span.
    #[inline]
    pub fn set(&mut self, key: &'static str, make: impl FnOnce() -> Value) {
        if let Some(_s) = &mut self.state {
            #[cfg(feature = "otel")]
            _s.set(key, make());
            #[cfg(not(feature = "otel"))]
            let _ = (key, make);
        }
    }

    /// Set an integer attribute.
    #[inline]
    pub fn set_int(&mut self, key: &'static str, value: i64) {
        self.set(key, || Value::Int(value));
    }

    /// Set a text attribute.
    #[inline]
    pub(crate) fn set_str(&mut self, key: &'static str, value: &str) {
        self.set(key, || Value::Str(value.to_owned()));
    }

    /// Set a boolean attribute.
    #[inline]
    pub fn set_bool(&mut self, key: &'static str, value: bool) {
        self.set(key, || Value::Bool(value));
    }

    /// Record an event.
    #[inline]
    pub fn add_event(&mut self, name: &'static str) {
        if let Some(_s) = &mut self.state {
            #[cfg(feature = "otel")]
            _s.event(name);
            #[cfg(not(feature = "otel"))]
            let _ = name;
        }
    }

    /// Mark the span as failed with a description.
    #[inline]
    pub(crate) fn set_error(&mut self, description: &str) {
        if let Some(_s) = &mut self.state {
            #[cfg(feature = "otel")]
            _s.error(description);
            #[cfg(not(feature = "otel"))]
            let _ = description;
        }
    }

    /// Set the `status` attribute, mark the span as failed if `error`, and end it; the usual
    /// last step of a span.
    pub fn finish(&mut self, status: &str, error: bool) {
        if self.state.is_some() {
            self.set_str("status", status);
            if error {
                self.set_error("");
            }
            self.end();
        }
    }

    /// Context for children and the wire; invalid for a null or ended span.
    pub fn context(&self) -> Context {
        match &self.state {
            #[cfg(feature = "otel")]
            Some(s) => s.context(),
            _ => Context::default(),
        }
    }

    /// End the span now; later calls and drop do nothing.
    pub fn end(&mut self) {
        if let Some(_s) = self.state.take() {
            #[cfg(feature = "otel")]
            _s.end(None);
        }
    }

    /// End the span at `finish`, a time taken earlier from the clock.
    pub fn end_at(&mut self, finish: Instant) {
        if let Some(_s) = self.state.take() {
            #[cfg(feature = "otel")]
            _s.end(Some(finish));
            #[cfg(not(feature = "otel"))]
            let _ = finish;
        }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        self.end();
    }
}

/// A child of `parent`; null unless telemetry is on at `minimum` detail or above and `parent`
/// is a valid, sampled context, so that a task without a traced batch never starts a root of
/// its own and an unsampled batch costs its children nothing. `attrs` is evaluated only if the
/// span is started.
#[inline]
pub fn child_span(
    minimum: Detail,
    name: &str,
    parent: &Context,
    attrs: impl FnOnce() -> Attrs,
    start: Timing,
) -> Span {
    if !span_wanted(minimum, parent) {
        return Span::none();
    }
    Span::new(name, parent, SpanKind::Internal, attrs(), &[], start)
}

/// A child without attributes.
#[inline]
pub fn child_span_plain(minimum: Detail, name: &str, parent: &Context, start: Timing) -> Span {
    child_span(minimum, name, parent, Vec::new, start)
}

/// The SERVER span of a request handled for a remote `parent` (the peer's `rpc` span); null
/// unless that parent is valid and sampled, so an untraced peer never makes a root here.
pub fn server_span(name: &str, parent: &Context, attrs: impl FnOnce() -> Attrs) -> Span {
    if !span_wanted(Detail::Batch, parent) {
        return Span::none();
    }
    Span::new(name, parent, SpanKind::Server, attrs(), &[], None)
}

/// The CLIENT span of an outgoing request below `parent`; null like [`child_span`].
pub fn client_span(name: &str, parent: &Context, attrs: impl FnOnce() -> Attrs) -> Span {
    if !span_wanted(Detail::Batch, parent) {
        return Span::none();
    }
    Span::new(name, parent, SpanKind::Client, attrs(), &[], None)
}

/// The per-object `key.*` spans of one task or request, kept by object index. Empty (nothing
/// allocated) unless telemetry is on at the `key` detail and the first object's parent is
/// sampled.
#[derive(Default)]
pub struct KeySpans {
    spans: Vec<Span>,
}

impl KeySpans {
    /// One span `name` per object `0..count`: a child of `parent_of(i)` with the attributes
    /// `attrs_of(i)` returns, linked to `links`, started at `start`.
    pub fn start(
        &mut self,
        name: &str,
        count: usize,
        parent_of: impl Fn(usize) -> Context,
        attrs_of: impl Fn(usize) -> Attrs,
        links: &[Context],
        start: Timing,
    ) {
        if count == 0 || !span_wanted(Detail::Key, &parent_of(0)) {
            return;
        }
        self.spans.reserve(count);
        for i in 0..count {
            let parent = parent_of(i);
            self.spans.push(if span_wanted(Detail::Key, &parent) {
                Span::new(name, &parent, SpanKind::Internal, attrs_of(i), links, start)
            } else {
                Span::none()
            });
        }
    }

    /// Number of spans (0 when inactive).
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// True when there are no spans.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// The span of object `index`, if any.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut Span> {
        self.spans.get_mut(index)
    }

    /// The context of object `index`'s span; invalid if there is none.
    pub fn context_of(&self, index: usize) -> Context {
        self.spans.get(index).map(Span::context).unwrap_or_default()
    }

    /// `set_bool` on every span.
    pub fn set_bool(&mut self, key: &'static str, value: bool) {
        for s in &mut self.spans {
            s.set_bool(key, value);
        }
    }
}

/// Sum of `length(element)` over `elements`, as a span attribute value.
pub(crate) fn sum_bytes<T>(
    elements: impl IntoIterator<Item = T>,
    length: impl Fn(T) -> u64,
) -> i64 {
    elements.into_iter().map(|e| length(e) as i64).sum()
}

/// The `key.announce` span of a report of `keys` changes below `parent`; `repeated` is
/// evaluated only if the span is started.
pub(crate) fn announce_span(
    parent: &Context,
    keys: usize,
    repeated: impl FnOnce() -> usize,
) -> Span {
    child_span(
        Detail::Batch,
        "key.announce",
        parent,
        || vec![attr("keys", keys), attr("repeated", repeated())],
        None,
    )
}

/// The `local.index_lookup` span of a locate of `keys` keys; its "located" attribute is for
/// the caller to set lazily.
pub(crate) fn index_lookup_span(parent: &Context, keys: usize) -> Span {
    child_span(
        Detail::Chunk,
        "local.index_lookup",
        parent,
        || vec![attr("keys", keys)],
        None,
    )
}

/// The `metadata.lookup` span of a remote key lookup of `keys` keys by `provider`.
pub(crate) fn metadata_lookup_span(parent: &Context, provider: &str, keys: usize) -> Span {
    child_span(
        Detail::Batch,
        "metadata.lookup",
        parent,
        || vec![attr("provider", provider), attr("keys", keys)],
        None,
    )
}

/// A `remote.owner` or `remote.request` span (`name`) of the objects `indices` of one owner;
/// `length(index)` is the length of one, summed only if the span is started.
pub(crate) fn owner_span(
    name: &str,
    parent: &Context,
    owner: &str,
    indices: &[usize],
    length: impl Fn(usize) -> u64,
    start: Timing,
) -> Span {
    child_span(
        Detail::Batch,
        name,
        parent,
        || {
            vec![
                attr("owner", owner),
                attr("objects", indices.len()),
                attr("bytes", sum_bytes(indices.iter().copied(), length)),
            ]
        },
        start,
    )
}

/// A key as an attribute value: printable text truncated to 64 bytes, else hex of those
/// bytes.
pub fn key_label(key: &[u8]) -> String {
    let key = &key[..key.len().min(64)];
    if key.iter().all(|&c| c >= 0x20 && c != 0x7f) {
        return String::from_utf8_lossy(key).into_owned();
    }
    let mut hex = String::with_capacity(key.len() * 2);
    push_hex(&mut hex, key);
    hex
}

/// Default histogram bucket boundaries, in microseconds.
pub(crate) fn latency_buckets_us() -> Vec<f64> {
    vec![
        10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0, 50000.0,
        100000.0, 250000.0, 500000.0, 1000000.0, 2500000.0, 10000000.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traceparent_roundtrip() {
        let c = Context {
            trace_id: [1; 16],
            span_id: [2; 8],
            flags: 1,
        };
        let t = c.traceparent();
        assert_eq!(t, "00-01010101010101010101010101010101-0202020202020202-01");
        assert_eq!(Context::parse(&t), Some(c));
        assert!(c.sampled() && c.valid());
    }

    #[test]
    fn traceparent_rejects() {
        for bad in [
            "",
            "00-01010101010101010101010101010101-0202020202020202",
            "01-01010101010101010101010101010101-0202020202020202-01",
            "00-00000000000000000000000000000000-0202020202020202-01",
            "00-01010101010101010101010101010101-0000000000000000-01",
            "00-0101010101010101010101010101010A-0202020202020202-01",
            "00-01010101010101010101010101010101-0202020202020202-01x",
            "00_01010101010101010101010101010101-0202020202020202-01",
        ] {
            assert_eq!(Context::parse(bad), None, "{bad}");
        }
        // A future version may append fields.
        assert!(
            Context::parse("00-01010101010101010101010101010101-0202020202020202-00-xx").is_some()
        );
    }

    #[test]
    fn key_labels() {
        assert_eq!(key_label(b"hello"), "hello");
        assert_eq!(key_label(&[0, 1, 0xff]), "0001ff");
        assert_eq!(key_label(&[b'a'; 100]).len(), 64);
    }

    #[test]
    fn inactive_is_free() {
        assert!(!enabled() || cfg!(feature = "otel"));
        let mut s = Span::none();
        s.set("k", || panic!("not evaluated for a null span"));
        assert!(!s.context().valid());
        assert!(start_timing().is_none() || enabled());
    }
}
