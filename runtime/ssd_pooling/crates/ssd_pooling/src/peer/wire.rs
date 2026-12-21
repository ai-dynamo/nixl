// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Binary codec of the peer control messages.
//!
//! Layout (all integers little endian, text = u16 length + bytes):
//!
//! ```text
//! u8  0xB1 magic | u16 version | u8 opcode | u64 request id | text sender | text instance
//! HELLO        : text target
//! HELLO_REPLY  : u8 hello status
//! PING / PONG  : -
//! LOAD_BATCH / STORE_BATCH : text target | trace | u32 timeout_ms (0xFFFFFFFF none) | u16 count
//!                            count x { text namespace, text key, u64 address, u64 length,
//!                                      u64 parent span id }
//! EXISTS_BATCH / DELETE_BATCH : text target | trace | u16 count | count x { text namespace, text key }
//! DISK_STATS   : text target | trace
//! DISK_STATS_REPLY : u8 status | u64 sampled_at_ms | u16 count | count x { u64 device id,
//!                text disk uuid, text generation, u8 disk status (0 ok, 1 failed), u64 unit bytes, u64 capacity,
//!                u64 used, u64 reserved, u64 free, u64 pending reclaim, u64 live records }
//! trace        : u8 flags (1 present, 2 sampled) | 16 trace id | 8 span id (zeros if absent)
//! *_REPLY      : u8 status | u16 count | count x u8 status
//! ```
//!
//! The trace block and the per-object parent span id (the requester's `key.*` span) carry the
//! OpenTelemetry context.
//!
//! Encoding appends into a caller-owned reusable `Vec<u8>` (cleared first). Decoding borrows
//! from the input: the whole message is validated up front, batches are then iterated lazily
//! without allocation. Decoding never panics.
use crate::peer::protocol::{
    DiskReport, PeerStatus, RemoteLoadObject, RemoteLoadRequest, MAX_DISK_TEXT, MAX_REPORT_DISKS,
};
use crate::peer::protocol::{RemoteStoreObject, RemoteStoreRequest};
use crate::telemetry::Context;
use crate::types::{DiskCapacity, DiskStatus, ObjectIdentity};
use std::time::Duration;
use thiserror::Error;

/// First byte of every message.
pub(super) const MAGIC: u8 = 0xB1;
/// Protocol version spoken by this implementation.
pub(super) const PROTOCOL_VERSION: u16 = crate::types::PEER_PROTOCOL_VERSION;
/// Timeout field value meaning "no timeout".
pub(super) const NO_TIMEOUT: u32 = 0xFFFF_FFFF;
const TRACE_PRESENT: u8 = 1;
const TRACE_SAMPLED: u8 = 2;
/// Smallest encoded batch object: two empty texts, address and length.
const MIN_OBJECT_BYTES: usize = 2 + 2 + 8 + 8 + 8;
/// Smallest encoded exists identity: two empty texts.
const MIN_IDENTITY_BYTES: usize = 4;
/// Smallest encoded disk of a DISK_STATS_REPLY: id, two empty texts, status, seven counters.
const MIN_DISK_BYTES: usize = 8 + 2 + 2 + 1 + 7 * 8;

/// Message type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    /// Handshake request.
    Hello = 1,
    /// Handshake answer.
    HelloReply = 2,
    /// Liveness probe.
    Ping = 3,
    /// Liveness answer.
    Pong = 4,
    /// Load request.
    LoadBatch = 5,
    /// Load answer.
    LoadReply = 6,
    /// Presence request.
    ExistsBatch = 7,
    /// Presence answer.
    ExistsReply = 8,
    /// Store request.
    StoreBatch = 9,
    /// Store answer.
    StoreReply = 10,
    /// Delete request (same body as the presence request).
    DeleteBatch = 11,
    /// Delete answer.
    DeleteReply = 12,
    /// Disk space request.
    DiskStats = 13,
    /// Disk space answer.
    DiskStatsReply = 14,
}

impl Opcode {
    /// Opcode of the answer to this request; `None` for the answers themselves.
    pub fn reply(self) -> Option<Opcode> {
        match self {
            Opcode::Hello => Some(Opcode::HelloReply),
            Opcode::Ping => Some(Opcode::Pong),
            Opcode::LoadBatch => Some(Opcode::LoadReply),
            Opcode::ExistsBatch => Some(Opcode::ExistsReply),
            Opcode::StoreBatch => Some(Opcode::StoreReply),
            Opcode::DeleteBatch => Some(Opcode::DeleteReply),
            Opcode::DiskStats => Some(Opcode::DiskStatsReply),
            Opcode::HelloReply
            | Opcode::Pong
            | Opcode::LoadReply
            | Opcode::ExistsReply
            | Opcode::StoreReply
            | Opcode::DeleteReply
            | Opcode::DiskStatsReply => None,
        }
    }

    /// Whether this is an answer of the session itself (HELLO_REPLY, PONG), as opposed to
    /// the answer of a request served by the layers above. Only the latter are watched.
    pub(super) fn is_session_reply(self) -> bool {
        matches!(self, Opcode::HelloReply | Opcode::Pong)
    }

    /// Decode an opcode byte.
    pub(super) fn from_u8(v: u8) -> Option<Opcode> {
        Some(match v {
            1 => Opcode::Hello,
            2 => Opcode::HelloReply,
            3 => Opcode::Ping,
            4 => Opcode::Pong,
            5 => Opcode::LoadBatch,
            6 => Opcode::LoadReply,
            7 => Opcode::ExistsBatch,
            8 => Opcode::ExistsReply,
            9 => Opcode::StoreBatch,
            10 => Opcode::StoreReply,
            11 => Opcode::DeleteBatch,
            12 => Opcode::DeleteReply,
            13 => Opcode::DiskStats,
            14 => Opcode::DiskStatsReply,
            _ => return None,
        })
    }
}

/// Status carried by HELLO_REPLY.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HelloStatus {
    /// Accepted.
    Ok = 0,
    /// The receiver is not the expected peer.
    WrongName = 1,
    /// Protocol versions differ.
    VersionMismatch = 2,
}

impl HelloStatus {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Ok),
            1 => Some(Self::WrongName),
            2 => Some(Self::VersionMismatch),
            _ => None,
        }
    }
}

/// Message header. On encode the `code` field is ignored (each encode function sets its own).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header<'a> {
    /// Protocol version.
    pub version: u16,
    /// Opcode.
    pub code: Opcode,
    /// Request id (replies echo it).
    pub id: u64,
    /// Sender agent name.
    pub sender: &'a str,
    /// Sender incarnation id.
    pub instance: &'a str,
}

/// Encoding failure.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum WireError {
    /// A text field exceeds 65535 bytes.
    #[error("NIXL peer message field too long")]
    FieldTooLong,
    /// More than 65535 objects/results.
    #[error("NIXL peer message has too many entries")]
    TooManyEntries,
    /// The opcode does not match the encode function.
    #[error("unexpected opcode for this message kind")]
    BadOpcode,
}

/// A borrowed batch object (load/store request).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectRef<'a> {
    /// Namespace.
    pub(super) namespace: &'a str,
    /// Key bytes.
    pub(super) key: &'a [u8],
    /// Requester buffer address.
    pub(super) address: u64,
    /// Value length.
    pub(super) length: u64,
    /// Span id of the requester's `key.*` span of this object (zeros: none).
    pub(super) parent_span: [u8; 8],
}

/// Validated, lazily iterated LOAD_BATCH / STORE_BATCH body.
#[derive(Clone, Copy, Debug)]
pub struct BatchView<'a> {
    /// Receiver incarnation id the sender addressed.
    pub(super) target: &'a str,
    /// Owner budget; `None` without timeout.
    pub(super) timeout: Option<Duration>,
    /// Trace context of the requester's `rpc` span; invalid if the requester does not trace.
    pub(super) trace: Context,
    count: usize,
    raw: &'a [u8],
}

impl<'a> BatchView<'a> {
    /// Number of objects.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.count
    }
    /// Whether there are no objects.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Iterate the objects (no allocation).
    pub(super) fn iter(&self) -> BatchIter<'a> {
        BatchIter {
            r: Reader { b: self.raw },
            left: self.count,
        }
    }
    /// Copy into an owned load request with `requester` = `sender`.
    pub(super) fn to_load_request(self, sender: &str) -> RemoteLoadRequest {
        RemoteLoadRequest {
            requester: sender.to_owned(),
            objects: self
                .iter()
                .map(|o| RemoteLoadObject {
                    identity: (o.namespace.to_owned(), o.key.to_vec()),
                    address: o.address,
                    length: o.length,
                    parent_span: o.parent_span,
                })
                .collect(),
            timeout: self.timeout,
            trace: self.trace,
            received: Some(tokio::time::Instant::now()),
        }
    }
    /// Copy into an owned store request with `requester` = `sender`.
    pub(super) fn to_store_request(self, sender: &str) -> RemoteStoreRequest {
        RemoteStoreRequest {
            requester: sender.to_owned(),
            objects: self
                .iter()
                .map(|o| RemoteStoreObject {
                    identity: (o.namespace.to_owned(), o.key.to_vec()),
                    address: o.address,
                    length: o.length,
                    parent_span: o.parent_span,
                })
                .collect(),
            timeout: self.timeout,
            trace: self.trace,
            received: Some(tokio::time::Instant::now()),
        }
    }
}

/// Iterator over a [`BatchView`].
pub(super) struct BatchIter<'a> {
    r: Reader<'a>,
    left: usize,
}

impl<'a> Iterator for BatchIter<'a> {
    type Item = ObjectRef<'a>;
    fn next(&mut self) -> Option<ObjectRef<'a>> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        self.r.object()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for BatchIter<'_> {}

/// Validated, lazily iterated EXISTS_BATCH / DELETE_BATCH body.
#[derive(Clone, Copy, Debug)]
pub struct ExistsView<'a> {
    /// Receiver incarnation id the sender addressed.
    pub(super) target: &'a str,
    /// Trace context of the requester's `rpc` span; invalid if the requester does not trace.
    pub(super) trace: Context,
    count: usize,
    raw: &'a [u8],
}

impl<'a> ExistsView<'a> {
    /// Number of identities.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.count
    }
    /// Iterate `(namespace, key)` pairs (no allocation).
    pub(super) fn iter(&self) -> ExistsIter<'a> {
        ExistsIter {
            r: Reader { b: self.raw },
            left: self.count,
        }
    }
    /// Copy into owned identities.
    pub(super) fn to_identities(self) -> Vec<ObjectIdentity> {
        self.iter()
            .map(|(n, k)| (n.to_owned(), k.to_vec()))
            .collect()
    }
}

/// Iterator over an [`ExistsView`].
pub(super) struct ExistsIter<'a> {
    r: Reader<'a>,
    left: usize,
}

impl<'a> Iterator for ExistsIter<'a> {
    type Item = (&'a str, &'a [u8]);
    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let ns = self.r.str()?;
        let key = self.r.text()?;
        Some((ns, key))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for ExistsIter<'_> {}

/// Validated DISK_STATS body.
#[derive(Clone, Copy, Debug)]
pub struct DiskStatsView<'a> {
    /// Receiver incarnation id the sender addressed.
    pub(super) target: &'a str,
    /// Trace context of the requester's `rpc` span; invalid if the requester does not trace.
    pub(super) trace: Context,
}

/// Validated DISK_STATS_REPLY body.
#[derive(Clone, Copy, Debug)]
pub struct DiskReplyView<'a> {
    /// Whole-request status.
    pub status: PeerStatus,
    sampled_at_ms: u64,
    count: usize,
    raw: &'a [u8],
}

impl DiskReplyView<'_> {
    /// Copy into an owned report (empty unless the status is success).
    pub(super) fn to_report(self) -> DiskReport {
        let mut r = Reader { b: self.raw };
        DiskReport {
            sampled_at_ms: self.sampled_at_ms,
            disks: (0..self.count).filter_map(|_| r.disk()).collect(),
        }
    }
}

/// Validated reply body: whole-request status + per-object statuses.
#[derive(Clone, Copy, Debug)]
pub struct ReplyView<'a> {
    /// Whole-request status.
    pub status: PeerStatus,
    raw: &'a [u8],
}

impl<'a> ReplyView<'a> {
    /// Number of per-object results.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.raw.len()
    }
    /// Result `i` (validated at decode, so `Some` for `i < len()`).
    #[cfg(test)]
    pub(super) fn get(&self, i: usize) -> Option<PeerStatus> {
        self.raw.get(i).and_then(|&c| PeerStatus::from_code(c))
    }
    /// Iterate the per-object results.
    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = PeerStatus> + 'a {
        self.raw
            .iter()
            .map(|&c| PeerStatus::from_code(c).unwrap_or(PeerStatus::IoError))
    }
    /// Copy into an owned reply.
    pub(super) fn to_reply(self) -> RawReply {
        RawReply {
            status: self.status,
            results: self.iter().collect(),
            disks: None,
        }
    }
}

/// An owned reply body, whatever the request kind: [`super::rpc_client`] turns it into the
/// load, store or exists result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RawReply {
    /// Whole-request status.
    pub(super) status: PeerStatus,
    /// Per-object results.
    pub(super) results: Vec<PeerStatus>,
    /// The disks of a DISK_STATS_REPLY; `None` for every other reply.
    pub(super) disks: Option<DiskReport>,
}

impl Default for RawReply {
    /// The placeholder for messages without a reply body (`IO_ERROR`, no results).
    fn default() -> Self {
        Self {
            status: PeerStatus::IoError,
            results: Vec::new(),
            disks: None,
        }
    }
}

/// Decoded message body.
#[derive(Clone, Copy, Debug)]
pub enum Body<'a> {
    /// The header is of another protocol version: the body was not decoded.
    Undecoded,
    /// HELLO.
    Hello {
        /// Expected name of the receiver.
        target: &'a str,
    },
    /// HELLO_REPLY.
    HelloReply(HelloStatus),
    /// PING.
    Ping,
    /// PONG.
    Pong,
    /// LOAD_BATCH.
    LoadBatch(BatchView<'a>),
    /// STORE_BATCH.
    StoreBatch(BatchView<'a>),
    /// EXISTS_BATCH.
    ExistsBatch(ExistsView<'a>),
    /// DELETE_BATCH.
    DeleteBatch(ExistsView<'a>),
    /// LOAD_REPLY.
    LoadReply(ReplyView<'a>),
    /// EXISTS_REPLY.
    ExistsReply(ReplyView<'a>),
    /// STORE_REPLY.
    StoreReply(ReplyView<'a>),
    /// DELETE_REPLY.
    DeleteReply(ReplyView<'a>),
    /// DISK_STATS.
    DiskStats(DiskStatsView<'a>),
    /// DISK_STATS_REPLY.
    DiskStatsReply(DiskReplyView<'a>),
}

impl<'a> Body<'a> {
    /// The receiver incarnation a batch request is addressed to; `None` for other messages.
    pub fn request_target(&self) -> Option<&'a str> {
        match self {
            Body::LoadBatch(v) | Body::StoreBatch(v) => Some(v.target),
            Body::ExistsBatch(v) | Body::DeleteBatch(v) => Some(v.target),
            Body::DiskStats(v) => Some(v.target),
            _ => None,
        }
    }

    /// Whether this is a LOAD/STORE/EXISTS/DELETE/DISK_STATS request.
    pub fn is_request(&self) -> bool {
        self.request_target().is_some()
    }

    /// The answer of a LOAD/STORE/EXISTS/DELETE request; `None` for any other message.
    pub fn reply_view(&self) -> Option<ReplyView<'a>> {
        match self {
            Body::LoadReply(v)
            | Body::ExistsReply(v)
            | Body::StoreReply(v)
            | Body::DeleteReply(v) => Some(*v),
            _ => None,
        }
    }

    /// The answer of a LOAD/STORE/EXISTS/DISK_STATS request as an owned reply; `None` for
    /// any other message.
    pub(super) fn raw_reply(&self) -> Option<RawReply> {
        match self {
            Body::LoadReply(v)
            | Body::ExistsReply(v)
            | Body::StoreReply(v)
            | Body::DeleteReply(v) => Some(v.to_reply()),
            Body::DiskStatsReply(v) => Some(RawReply {
                status: v.status,
                results: Vec::new(),
                disks: (v.status == PeerStatus::Success).then(|| v.to_report()),
            }),
            _ => None,
        }
    }
}

/// A decoded message borrowing from the input buffer.
#[derive(Clone, Copy, Debug)]
pub struct Decoded<'a> {
    /// Header.
    pub head: Header<'a>,
    /// Body.
    pub body: Body<'a>,
}

// ---------------------------------------------------------------------------------------------
// Reader

#[derive(Clone, Copy, Debug)]
struct Reader<'a> {
    b: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.b.len() < n {
            return None;
        }
        let (head, rest) = self.b.split_at(n);
        self.b = rest;
        Some(head)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|s| s[0])
    }
    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|s| u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let s = self.take(4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Option<u64> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Some(u64::from_le_bytes(a))
    }
    fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        let s = self.take(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Some(a)
    }
    /// A trace block; `None` if its flags or ids are inconsistent.
    fn trace(&mut self) -> Option<Context> {
        let flags = self.u8()?;
        let ctx = Context {
            trace_id: self.bytes::<16>()?,
            span_id: self.bytes::<8>()?,
            flags: u8::from(flags & TRACE_SAMPLED != 0),
        };
        let consistent = flags <= (TRACE_PRESENT | TRACE_SAMPLED)
            && (flags & TRACE_PRESENT != 0) == ctx.valid()
            && !(flags & TRACE_SAMPLED != 0 && flags & TRACE_PRESENT == 0);
        consistent.then_some(ctx)
    }
    fn text(&mut self) -> Option<&'a [u8]> {
        let n = self.u16()? as usize;
        self.take(n)
    }
    fn str(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.text()?).ok()
    }
    /// A disk text of at most `MAX_DISK_TEXT` bytes.
    fn disk_text(&mut self) -> Option<String> {
        let t = self.text()?;
        if t.len() > MAX_DISK_TEXT {
            return None;
        }
        std::str::from_utf8(t).ok().map(str::to_owned)
    }
    fn disk(&mut self) -> Option<DiskCapacity> {
        Some(DiskCapacity {
            device_id: self.u64()?,
            disk_uuid: self.disk_text()?,
            generation: self.disk_text()?,
            status: DiskStatus::from_code(self.u8()?)?,
            unit_bytes: self.u64()?,
            capacity_bytes: self.u64()?,
            used_bytes: self.u64()?,
            reserved_bytes: self.u64()?,
            free_bytes: self.u64()?,
            pending_reclaim_bytes: self.u64()?,
            live_records: self.u64()?,
        })
    }
    fn object(&mut self) -> Option<ObjectRef<'a>> {
        Some(ObjectRef {
            namespace: self.str()?,
            key: self.text()?,
            address: self.u64()?,
            length: self.u64()?,
            parent_span: self.bytes::<8>()?,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Encoding

/// The 25-byte trace block; zeros for an invalid context.
fn put_trace(out: &mut Vec<u8>, trace: &Context) {
    if trace.valid() {
        out.push(TRACE_PRESENT | if trace.sampled() { TRACE_SAMPLED } else { 0 });
        out.extend_from_slice(&trace.trace_id);
        out.extend_from_slice(&trace.span_id);
    } else {
        out.extend_from_slice(&[0u8; 25]);
    }
}

fn put_text(out: &mut Vec<u8>, text: &[u8]) -> Result<(), WireError> {
    let n = u16::try_from(text.len()).map_err(|_| WireError::FieldTooLong)?;
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(text);
    Ok(())
}

fn put_count(out: &mut Vec<u8>, n: usize) -> Result<(), WireError> {
    let n = u16::try_from(n).map_err(|_| WireError::TooManyEntries)?;
    out.extend_from_slice(&n.to_le_bytes());
    Ok(())
}

fn put_header(out: &mut Vec<u8>, head: &Header<'_>, code: Opcode) -> Result<(), WireError> {
    out.clear();
    out.push(MAGIC);
    out.extend_from_slice(&head.version.to_le_bytes());
    out.push(code as u8);
    out.extend_from_slice(&head.id.to_le_bytes());
    put_text(out, head.sender.as_bytes())?;
    put_text(out, head.instance.as_bytes())
}

fn finish(out: &mut Vec<u8>, r: Result<(), WireError>) -> Result<(), WireError> {
    if r.is_err() {
        out.clear();
    }
    r
}

/// Encode HELLO into `out` (cleared first).
pub fn encode_hello(out: &mut Vec<u8>, head: &Header<'_>, target: &str) -> Result<(), WireError> {
    let r = put_header(out, head, Opcode::Hello).and_then(|_| put_text(out, target.as_bytes()));
    finish(out, r)
}

/// Encode HELLO_REPLY into `out` (cleared first).
pub fn encode_hello_reply(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    status: HelloStatus,
) -> Result<(), WireError> {
    let r = put_header(out, head, Opcode::HelloReply).map(|_| out.push(status as u8));
    finish(out, r)
}

/// Encode PING into `out` (cleared first).
pub fn encode_ping(out: &mut Vec<u8>, head: &Header<'_>) -> Result<(), WireError> {
    let r = put_header(out, head, Opcode::Ping);
    finish(out, r)
}

/// Encode PONG into `out` (cleared first).
pub(super) fn encode_pong(out: &mut Vec<u8>, head: &Header<'_>) -> Result<(), WireError> {
    let r = put_header(out, head, Opcode::Pong);
    finish(out, r)
}

fn encode_batch<'a, I>(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    code: Opcode,
    target: &str,
    trace: &Context,
    timeout: Option<Duration>,
    objects: I,
) -> Result<(), WireError>
where
    I: ExactSizeIterator<Item = ObjectRef<'a>>,
{
    let r = (|| {
        put_header(out, head, code)?;
        put_text(out, target.as_bytes())?;
        put_trace(out, trace);
        let t = match timeout {
            // 0xFFFFFFFF is reserved for "none": clamp longer budgets.
            Some(d) => {
                u32::try_from(d.as_millis()).map_or(NO_TIMEOUT - 1, |v| v.min(NO_TIMEOUT - 1))
            }
            None => NO_TIMEOUT,
        };
        out.extend_from_slice(&t.to_le_bytes());
        put_count(out, objects.len())?;
        for o in objects {
            put_text(out, o.namespace.as_bytes())?;
            put_text(out, o.key)?;
            out.extend_from_slice(&o.address.to_le_bytes());
            out.extend_from_slice(&o.length.to_le_bytes());
            out.extend_from_slice(&o.parent_span);
        }
        Ok(())
    })();
    finish(out, r)
}

/// Encode LOAD_BATCH into `out` (cleared first).
pub fn encode_load_batch<'a, I>(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    target: &str,
    trace: &Context,
    timeout: Option<Duration>,
    objects: I,
) -> Result<(), WireError>
where
    I: ExactSizeIterator<Item = ObjectRef<'a>>,
{
    encode_batch(
        out,
        head,
        Opcode::LoadBatch,
        target,
        trace,
        timeout,
        objects,
    )
}

/// Encode STORE_BATCH into `out` (cleared first).
pub(super) fn encode_store_batch<'a, I>(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    target: &str,
    trace: &Context,
    timeout: Option<Duration>,
    objects: I,
) -> Result<(), WireError>
where
    I: ExactSizeIterator<Item = ObjectRef<'a>>,
{
    encode_batch(
        out,
        head,
        Opcode::StoreBatch,
        target,
        trace,
        timeout,
        objects,
    )
}

/// Encode an owned [`RemoteLoadRequest`] as LOAD_BATCH (`request.requester` is not sent); the
/// wire carries `trace` (the `rpc` span), not the request's own.
pub(super) fn encode_load_request(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    target: &str,
    request: &RemoteLoadRequest,
    trace: &Context,
) -> Result<(), WireError> {
    let it = request.objects.iter().map(|o| ObjectRef {
        namespace: &o.identity.0,
        key: &o.identity.1,
        address: o.address,
        length: o.length,
        parent_span: o.parent_span,
    });
    encode_load_batch(out, head, target, trace, request.timeout, it)
}

/// Encode an owned [`RemoteStoreRequest`] as STORE_BATCH (`request.requester` is not sent); the
/// wire carries `trace`, not the request's own.
pub(super) fn encode_store_request(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    target: &str,
    request: &RemoteStoreRequest,
    trace: &Context,
) -> Result<(), WireError> {
    let it = request.objects.iter().map(|o| ObjectRef {
        namespace: &o.identity.0,
        key: &o.identity.1,
        address: o.address,
        length: o.length,
        parent_span: o.parent_span,
    });
    encode_store_batch(out, head, target, trace, request.timeout, it)
}

/// Encode EXISTS_BATCH into `out` (cleared first).
pub fn encode_exists_batch<'a, I>(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    target: &str,
    trace: &Context,
    identities: I,
) -> Result<(), WireError>
where
    I: ExactSizeIterator<Item = (&'a str, &'a [u8])>,
{
    encode_identity_batch(out, head, Opcode::ExistsBatch, target, trace, identities)
}

/// Encode DELETE_BATCH into `out` (cleared first); the body is that of EXISTS_BATCH.
pub fn encode_delete_batch<'a, I>(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    target: &str,
    trace: &Context,
    identities: I,
) -> Result<(), WireError>
where
    I: ExactSizeIterator<Item = (&'a str, &'a [u8])>,
{
    encode_identity_batch(out, head, Opcode::DeleteBatch, target, trace, identities)
}

fn encode_identity_batch<'a, I>(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    code: Opcode,
    target: &str,
    trace: &Context,
    identities: I,
) -> Result<(), WireError>
where
    I: ExactSizeIterator<Item = (&'a str, &'a [u8])>,
{
    let r = (|| {
        put_header(out, head, code)?;
        put_text(out, target.as_bytes())?;
        put_trace(out, trace);
        put_count(out, identities.len())?;
        for (ns, key) in identities {
            put_text(out, ns.as_bytes())?;
            put_text(out, key)?;
        }
        Ok(())
    })();
    finish(out, r)
}

/// Encode DISK_STATS into `out` (cleared first).
pub fn encode_disk_stats(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    target: &str,
    trace: &Context,
) -> Result<(), WireError> {
    let r = (|| {
        put_header(out, head, Opcode::DiskStats)?;
        put_text(out, target.as_bytes())?;
        put_trace(out, trace);
        Ok(())
    })();
    finish(out, r)
}

/// Encode a successful DISK_STATS_REPLY into `out` (cleared first).
pub(super) fn encode_disk_stats_reply(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    report: &DiskReport,
) -> Result<(), WireError> {
    let r = (|| {
        put_header(out, head, Opcode::DiskStatsReply)?;
        out.push(PeerStatus::Success.code());
        out.extend_from_slice(&report.sampled_at_ms.to_le_bytes());
        if report.disks.len() > MAX_REPORT_DISKS {
            return Err(WireError::TooManyEntries);
        }
        put_count(out, report.disks.len())?;
        for d in &report.disks {
            if d.disk_uuid.len() > MAX_DISK_TEXT || d.generation.len() > MAX_DISK_TEXT {
                return Err(WireError::FieldTooLong);
            }
            out.extend_from_slice(&d.device_id.to_le_bytes());
            put_text(out, d.disk_uuid.as_bytes())?;
            put_text(out, d.generation.as_bytes())?;
            out.push(d.status.code());
            for v in [
                d.unit_bytes,
                d.capacity_bytes,
                d.used_bytes,
                d.reserved_bytes,
                d.free_bytes,
                d.pending_reclaim_bytes,
                d.live_records,
            ] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(())
    })();
    finish(out, r)
}

/// Encode a LOAD_REPLY, EXISTS_REPLY, STORE_REPLY or DELETE_REPLY (`code`) into `out` (cleared first). A
/// DISK_STATS_REPLY (`code`) carries the status and no disks; `results` must be empty.
pub(super) fn encode_reply(
    out: &mut Vec<u8>,
    head: &Header<'_>,
    code: Opcode,
    status: PeerStatus,
    results: &[PeerStatus],
) -> Result<(), WireError> {
    if !matches!(
        code,
        Opcode::LoadReply
            | Opcode::ExistsReply
            | Opcode::StoreReply
            | Opcode::DeleteReply
            | Opcode::DiskStatsReply
    ) {
        out.clear();
        return Err(WireError::BadOpcode);
    }
    let r = (|| {
        put_header(out, head, code)?;
        let status = wire_status(code, false, status);
        out.push(status.code());
        if code == Opcode::DiskStatsReply {
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        put_count(out, results.len())?;
        out.extend(
            results
                .iter()
                .map(|&s| wire_status(code, status == PeerStatus::Success, s).code()),
        );
        Ok(())
    })();
    finish(out, r)
}

// ---------------------------------------------------------------------------------------------
// Decoding

fn decode_batch<'a>(r: &mut Reader<'a>) -> Option<BatchView<'a>> {
    let target = r.str()?;
    let trace = r.trace()?;
    let t = r.u32()?;
    let timeout = (t != NO_TIMEOUT).then(|| Duration::from_millis(u64::from(t)));
    let count = r.u16()? as usize;
    if count > r.b.len() / MIN_OBJECT_BYTES {
        return None;
    }
    let raw = r.b;
    let mut probe = *r;
    for _ in 0..count {
        probe.object()?;
    }
    // Only the validated prefix belongs to the batch; trailing bytes fail the final check.
    let used = raw.len() - probe.b.len();
    *r = probe;
    Some(BatchView {
        target,
        timeout,
        trace,
        count,
        raw: &raw[..used],
    })
}

fn decode_exists<'a>(r: &mut Reader<'a>) -> Option<ExistsView<'a>> {
    let target = r.str()?;
    let trace = r.trace()?;
    let count = r.u16()? as usize;
    if count > r.b.len() / MIN_IDENTITY_BYTES {
        return None;
    }
    let raw = r.b;
    let mut probe = *r;
    for _ in 0..count {
        probe.str()?;
        probe.text()?;
    }
    let used = raw.len() - probe.b.len();
    *r = probe;
    Some(ExistsView {
        target,
        trace,
        count,
        raw: &raw[..used],
    })
}

fn decode_disk_stats<'a>(r: &mut Reader<'a>) -> Option<DiskStatsView<'a>> {
    Some(DiskStatsView {
        target: r.str()?,
        trace: r.trace()?,
    })
}

fn decode_disk_reply<'a>(r: &mut Reader<'a>) -> Option<DiskReplyView<'a>> {
    let status = PeerStatus::from_code(r.u8()?)?;
    let sampled_at_ms = r.u64()?;
    let count = r.u16()? as usize;
    if count > MAX_REPORT_DISKS || count > r.b.len() / MIN_DISK_BYTES {
        return None;
    }
    let raw = r.b;
    let mut probe = *r;
    for _ in 0..count {
        probe.disk()?;
    }
    let used = raw.len() - probe.b.len();
    *r = probe;
    Some(DiskReplyView {
        status,
        sampled_at_ms,
        count,
        raw: &raw[..used],
    })
}

fn decode_reply<'a>(r: &mut Reader<'a>) -> Option<ReplyView<'a>> {
    let status = PeerStatus::from_code(r.u8()?)?;
    let count = r.u16()? as usize;
    let raw = r.take(count)?;
    if raw.iter().any(|&c| PeerStatus::from_code(c).is_none()) {
        return None;
    }
    Some(ReplyView { status, raw })
}

// Capacity diagnoses are valid only as STORE_REPLY item statuses; elsewhere they are sent as
// IoError.
fn wire_status(code: Opcode, item: bool, status: PeerStatus) -> PeerStatus {
    if matches!(
        status,
        PeerStatus::FragmentationFull | PeerStatus::CapacityFull
    ) && !(code == Opcode::StoreReply && item)
    {
        PeerStatus::IoError
    } else {
        status
    }
}

fn valid_reply_statuses(code: Opcode, reply: &ReplyView<'_>) -> bool {
    wire_status(code, false, reply.status) == reply.status
        && reply.iter().all(|s| wire_status(code, true, s) == s)
}

/// Decode one message. Returns `None` for any malformed input (bad magic/opcode, truncation,
/// trailing bytes, invalid status, non-UTF-8 names, inconsistent counts).
///
/// HELLO and HELLO_REPLY bodies are decoded even when the version differs from
/// `expected_version`; other opcodes of a different version yield [`Body::Undecoded`].
pub fn decode(bytes: &[u8], expected_version: u16) -> Option<Decoded<'_>> {
    let mut r = Reader { b: bytes };
    if r.u8()? != MAGIC {
        return None;
    }
    let version = r.u16()?;
    let code = Opcode::from_u8(r.u8()?)?;
    let id = r.u64()?;
    let sender = r.str()?;
    let instance = r.str()?;
    let head = Header {
        version,
        code,
        id,
        sender,
        instance,
    };
    let frozen = matches!(code, Opcode::Hello | Opcode::HelloReply);
    if !frozen && version != expected_version {
        return Some(Decoded {
            head,
            body: Body::Undecoded,
        });
    }
    let body = match code {
        Opcode::Hello => Body::Hello { target: r.str()? },
        Opcode::HelloReply => Body::HelloReply(HelloStatus::from_u8(r.u8()?)?),
        Opcode::Ping => Body::Ping,
        Opcode::Pong => Body::Pong,
        Opcode::LoadBatch => Body::LoadBatch(decode_batch(&mut r)?),
        Opcode::StoreBatch => Body::StoreBatch(decode_batch(&mut r)?),
        Opcode::ExistsBatch => Body::ExistsBatch(decode_exists(&mut r)?),
        Opcode::DeleteBatch => Body::DeleteBatch(decode_exists(&mut r)?),
        Opcode::LoadReply | Opcode::ExistsReply | Opcode::StoreReply | Opcode::DeleteReply => {
            let reply = decode_reply(&mut r)?;
            if !valid_reply_statuses(code, &reply)
                || (reply.status != PeerStatus::Success
                    && reply.iter().any(|s| {
                        matches!(s, PeerStatus::FragmentationFull | PeerStatus::CapacityFull)
                    }))
            {
                return None;
            }
            match code {
                Opcode::LoadReply => Body::LoadReply(reply),
                Opcode::ExistsReply => Body::ExistsReply(reply),
                Opcode::StoreReply => Body::StoreReply(reply),
                Opcode::DeleteReply => Body::DeleteReply(reply),
                _ => unreachable!(),
            }
        }
        Opcode::DiskStats => Body::DiskStats(decode_disk_stats(&mut r)?),
        Opcode::DiskStatsReply => {
            let reply = decode_disk_reply(&mut r)?;
            if wire_status(code, false, reply.status) != reply.status {
                return None;
            }
            Body::DiskStatsReply(reply)
        }
    };
    if !r.b.is_empty() {
        return None;
    }
    Some(Decoded { head, body })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_name_their_reply() {
        let pairs = [
            (Opcode::Hello, Opcode::HelloReply),
            (Opcode::Ping, Opcode::Pong),
            (Opcode::LoadBatch, Opcode::LoadReply),
            (Opcode::ExistsBatch, Opcode::ExistsReply),
            (Opcode::StoreBatch, Opcode::StoreReply),
            (Opcode::DeleteBatch, Opcode::DeleteReply),
            (Opcode::DiskStats, Opcode::DiskStatsReply),
        ];
        for (request, reply) in pairs {
            assert_eq!(request.reply(), Some(reply));
            assert_eq!(reply.reply(), None);
        }
    }
    use PeerStatus as P;

    fn head(code: Opcode) -> Header<'static> {
        Header {
            version: PROTOCOL_VERSION,
            code,
            id: 0x0102_0304_0506_0708,
            sender: "agent-a",
            instance: "instance-1",
        }
    }

    fn objects() -> Vec<(String, Vec<u8>, u64, u64)> {
        vec![
            ("ns".into(), b"key-1".to_vec(), 0x7f00_1234_5678, 4096),
            ("other".into(), vec![b'k', 0, 0xff], 0x1000, 1 << 40),
        ]
    }

    fn refs(o: &[(String, Vec<u8>, u64, u64)]) -> impl ExactSizeIterator<Item = ObjectRef<'_>> {
        o.iter().map(|(n, k, a, l)| ObjectRef {
            namespace: n,
            key: k,
            address: *a,
            length: *l,
            parent_span: [0; 8],
        })
    }

    fn all_messages() -> Vec<Vec<u8>> {
        let mut v = Vec::new();
        let mut b = Vec::new();
        encode_hello(&mut b, &head(Opcode::Hello), "agent-b").unwrap();
        v.push(b.clone());
        encode_hello_reply(&mut b, &head(Opcode::HelloReply), HelloStatus::WrongName).unwrap();
        v.push(b.clone());
        encode_ping(&mut b, &head(Opcode::Ping)).unwrap();
        v.push(b.clone());
        encode_pong(&mut b, &head(Opcode::Pong)).unwrap();
        v.push(b.clone());
        let o = objects();
        encode_load_batch(
            &mut b,
            &head(Opcode::LoadBatch),
            "instance-2",
            &Context::default(),
            Some(Duration::from_millis(10_000)),
            refs(&o),
        )
        .unwrap();
        v.push(b.clone());
        encode_store_batch(
            &mut b,
            &head(Opcode::StoreBatch),
            "instance-2",
            &Context::default(),
            None,
            refs(&o),
        )
        .unwrap();
        v.push(b.clone());
        let ids = [("ns", &b"key-1"[..]), ("other", &[b'k', 0, 0xff][..])];
        encode_exists_batch(
            &mut b,
            &head(Opcode::ExistsBatch),
            "instance-2",
            &Context::default(),
            ids.into_iter(),
        )
        .unwrap();
        v.push(b.clone());
        encode_delete_batch(
            &mut b,
            &head(Opcode::DeleteBatch),
            "instance-2",
            &Context::default(),
            ids.into_iter(),
        )
        .unwrap();
        v.push(b.clone());
        for code in [
            Opcode::LoadReply,
            Opcode::ExistsReply,
            Opcode::StoreReply,
            Opcode::DeleteReply,
        ] {
            encode_reply(
                &mut b,
                &head(code),
                code,
                P::Success,
                &[P::Success, P::NotFound],
            )
            .unwrap();
            v.push(b.clone());
        }
        encode_disk_stats(
            &mut b,
            &head(Opcode::DiskStats),
            "instance-2",
            &Context::default(),
        )
        .unwrap();
        v.push(b.clone());
        encode_disk_stats_reply(&mut b, &head(Opcode::DiskStatsReply), &disk_report()).unwrap();
        v.push(b.clone());
        v
    }

    fn disk(id: u64, uuid: &str) -> DiskCapacity {
        DiskCapacity {
            device_id: id,
            disk_uuid: uuid.into(),
            generation: "1".into(),
            status: DiskStatus::Ok,
            unit_bytes: 4096,
            capacity_bytes: 1 << 40,
            used_bytes: 8192,
            reserved_bytes: 4096,
            free_bytes: (1 << 40) - 12288,
            pending_reclaim_bytes: 0,
            live_records: 2,
        }
    }

    fn disk_report() -> DiskReport {
        let mut failed = disk(u64::MAX, "0b8e6a0e-5c3e-4b1a-9d49-6b9c2d1f7a11");
        failed.status = DiskStatus::Failed;
        failed.capacity_bytes = 0;
        failed.used_bytes = 0;
        failed.reserved_bytes = 0;
        failed.free_bytes = 0;
        failed.live_records = 0;
        DiskReport {
            sampled_at_ms: 1_700_000_000_123,
            disks: vec![disk(1, "0b8e6a0e-5c3e-4b1a-9d49-6b9c2d1f7a10"), failed],
        }
    }

    #[test]
    fn store_space_statuses_are_valid_only_as_store_reply_items() {
        for status in [P::FragmentationFull, P::CapacityFull] {
            let mut bytes = Vec::new();
            let h = head(Opcode::StoreReply);
            encode_reply(
                &mut bytes,
                &h,
                Opcode::StoreReply,
                P::Success,
                &[P::Success, status],
            )
            .unwrap();
            let Body::StoreReply(reply) = decode(&bytes, PROTOCOL_VERSION).unwrap().body else {
                panic!("store reply")
            };
            assert_eq!(reply.iter().collect::<Vec<_>>(), vec![P::Success, status]);
            let last = bytes.len() - 1;
            bytes[last] = 255;
            assert!(decode(&bytes, PROTOCOL_VERSION).is_none());
            for code in [Opcode::LoadReply, Opcode::ExistsReply, Opcode::DeleteReply] {
                encode_reply(&mut bytes, &h, code, P::Success, &[P::Success]).unwrap();
                let last = bytes.len() - 1;
                bytes[last] = status.code();
                assert!(decode(&bytes, PROTOCOL_VERSION).is_none());
            }
            for code in [
                Opcode::StoreReply,
                Opcode::LoadReply,
                Opcode::ExistsReply,
                Opcode::DeleteReply,
                Opcode::DiskStatsReply,
            ] {
                encode_reply(&mut bytes, &h, code, P::Success, &[]).unwrap();
                let offset = if code == Opcode::DiskStatsReply {
                    11
                } else {
                    3
                };
                let index = bytes.len() - offset;
                bytes[index] = status.code();
                assert!(decode(&bytes, PROTOCOL_VERSION).is_none());
            }
            encode_reply(
                &mut bytes,
                &h,
                Opcode::StoreReply,
                P::IoError,
                &[P::Success],
            )
            .unwrap();
            let last = bytes.len() - 1;
            bytes[last] = status.code();
            assert!(decode(&bytes, PROTOCOL_VERSION).is_none());
        }
    }

    #[test]
    fn header_and_bodies_round_trip() {
        for bytes in all_messages() {
            let d = decode(&bytes, PROTOCOL_VERSION).expect("decodes");
            assert!(!matches!(d.body, Body::Undecoded));
            assert_eq!(d.head.version, PROTOCOL_VERSION);
            assert_eq!(d.head.id, 0x0102_0304_0506_0708);
            assert_eq!(d.head.sender, "agent-a");
            assert_eq!(d.head.instance, "instance-1");
            match (d.head.code, d.body) {
                (Opcode::Hello, Body::Hello { target }) => assert_eq!(target, "agent-b"),
                (Opcode::HelloReply, Body::HelloReply(s)) => assert_eq!(s, HelloStatus::WrongName),
                (Opcode::Ping, Body::Ping) | (Opcode::Pong, Body::Pong) => {}
                (Opcode::LoadBatch, Body::LoadBatch(_))
                | (Opcode::StoreBatch, Body::StoreBatch(_))
                | (Opcode::ExistsBatch, Body::ExistsBatch(_))
                | (Opcode::DeleteBatch, Body::DeleteBatch(_))
                | (Opcode::DeleteReply, Body::DeleteReply(_))
                | (Opcode::LoadReply, Body::LoadReply(_))
                | (Opcode::ExistsReply, Body::ExistsReply(_))
                | (Opcode::StoreReply, Body::StoreReply(_))
                | (Opcode::DiskStats, Body::DiskStats(_))
                | (Opcode::DiskStatsReply, Body::DiskStatsReply(_)) => {}
                other => panic!("mismatch {other:?}"),
            }
        }
    }

    #[test]
    fn opcode_and_body_predicates_cover_every_message() {
        let messages = all_messages();
        assert_eq!(messages.len(), 14);
        for bytes in messages {
            let d = decode(&bytes, PROTOCOL_VERSION).unwrap();
            let code = d.head.code;
            let session = matches!(code, Opcode::HelloReply | Opcode::Pong);
            let request = matches!(
                code,
                Opcode::LoadBatch
                    | Opcode::StoreBatch
                    | Opcode::ExistsBatch
                    | Opcode::DeleteBatch
                    | Opcode::DiskStats
            );
            let service_reply = matches!(
                code,
                Opcode::LoadReply | Opcode::ExistsReply | Opcode::StoreReply | Opcode::DeleteReply
            );
            assert_eq!(code.is_session_reply(), session, "{code:?}");
            assert_eq!(d.body.is_request(), request, "{code:?}");
            assert_eq!(d.body.request_target().is_some(), request, "{code:?}");
            assert_eq!(d.body.reply_view().is_some(), service_reply, "{code:?}");
            assert_eq!(
                d.body.raw_reply().is_some(),
                service_reply || code == Opcode::DiskStatsReply,
                "{code:?}"
            );
            if let Some(v) = d.body.reply_view() {
                assert_eq!(v.to_reply().status, P::Success);
                assert_eq!(v.to_reply().results, vec![P::Success, P::NotFound]);
            }
        }
        assert!(!Body::Undecoded.is_request());
        assert!(Body::Undecoded.reply_view().is_none());
    }

    #[test]
    fn disk_stats_request_keeps_target_and_trace() {
        let mut b = Vec::new();
        encode_disk_stats(
            &mut b,
            &head(Opcode::DiskStats),
            "instance-2",
            &Context::default(),
        )
        .unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        assert_eq!(d.body.request_target(), Some("instance-2"));
        assert!(matches!(d.body, Body::DiskStats(_)));
        // Another protocol version is not decoded; trailing bytes are malformed.
        assert!(matches!(
            decode(&b, PROTOCOL_VERSION + 1).unwrap().body,
            Body::Undecoded
        ));
        b.push(0);
        assert!(decode(&b, PROTOCOL_VERSION).is_none());
    }

    #[test]
    fn disk_report_round_trips_with_every_field() {
        let report = disk_report();
        let mut b = Vec::new();
        encode_disk_stats_reply(&mut b, &head(Opcode::DiskStatsReply), &report).unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        let Body::DiskStatsReply(v) = d.body else {
            panic!("not a disk reply");
        };
        assert_eq!(v.status, P::Success);
        assert_eq!(v.to_report(), report);
        let raw = d.body.raw_reply().unwrap();
        assert_eq!(raw.status, P::Success);
        assert_eq!(raw.disks, Some(report));
        // An empty report (an agent without disks) is a success too.
        encode_disk_stats_reply(
            &mut b,
            &head(Opcode::DiskStatsReply),
            &DiskReport::default(),
        )
        .unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        assert_eq!(
            d.body.raw_reply().unwrap().disks,
            Some(DiskReport::default())
        );
    }

    #[test]
    fn refused_disk_stats_carries_the_status_and_no_disks() {
        for status in [P::NotReady, P::Busy, P::IoError] {
            let mut b = Vec::new();
            encode_reply(
                &mut b,
                &head(Opcode::DiskStatsReply),
                Opcode::DiskStatsReply,
                status,
                &[],
            )
            .unwrap();
            let raw = decode(&b, PROTOCOL_VERSION)
                .unwrap()
                .body
                .raw_reply()
                .unwrap();
            assert_eq!(raw.status, status);
            assert_eq!(raw.disks, None);
        }
    }

    #[test]
    fn malformed_disk_replies_are_rejected() {
        let mut b = Vec::new();
        encode_disk_stats_reply(&mut b, &head(Opcode::DiskStatsReply), &disk_report()).unwrap();
        // Every strict prefix is truncated, trailing bytes are rejected.
        for n in 0..b.len() {
            assert!(decode(&b[..n], PROTOCOL_VERSION).is_none(), "prefix {n}");
        }
        let mut longer = b.clone();
        longer.push(0);
        assert!(decode(&longer, PROTOCOL_VERSION).is_none());
        // The count is bigger than the bytes that follow.
        let mut lying = Vec::new();
        encode_disk_stats_reply(
            &mut lying,
            &head(Opcode::DiskStatsReply),
            &DiskReport::default(),
        )
        .unwrap();
        let n = lying.len();
        lying[n - 2..].copy_from_slice(&5u16.to_le_bytes());
        assert!(decode(&lying, PROTOCOL_VERSION).is_none());
        // An unknown disk status code (2 was `unavailable`; it is gone).
        let mut one = Vec::new();
        let report = DiskReport {
            sampled_at_ms: 0,
            disks: vec![disk(1, "")],
        };
        encode_disk_stats_reply(&mut one, &head(Opcode::DiskStatsReply), &report).unwrap();
        let status_at = one.len() - 7 * 8 - 1;
        one[status_at] = 9;
        assert!(decode(&one, PROTOCOL_VERSION).is_none());
    }

    #[test]
    fn disk_report_bounds_the_count_and_the_texts() {
        let head = head(Opcode::DiskStatsReply);
        let many = |n: usize| DiskReport {
            sampled_at_ms: 0,
            disks: (0..n as u64).map(|i| disk(i, "u")).collect(),
        };
        // The encoder refuses more than MAX_REPORT_DISKS disks.
        let mut b = Vec::new();
        assert!(encode_disk_stats_reply(&mut b, &head, &many(MAX_REPORT_DISKS)).is_ok());
        let d = decode(&b, PROTOCOL_VERSION).expect("the limit is accepted");
        assert_eq!(
            d.body.raw_reply().unwrap().disks.unwrap().disks.len(),
            MAX_REPORT_DISKS
        );
        assert!(matches!(
            encode_disk_stats_reply(&mut b, &head, &many(MAX_REPORT_DISKS + 1)),
            Err(WireError::TooManyEntries)
        ));
        // The decoder refuses a count above it, even if the bytes are there.
        let mut over = Vec::new();
        encode_disk_stats_reply(&mut over, &head, &many(MAX_REPORT_DISKS)).unwrap();
        let mut extra = Vec::new();
        encode_disk_stats_reply(&mut extra, &head, &many(1)).unwrap();
        let one_disk = &extra[extra.len() - MIN_DISK_BYTES - 1..];
        over.extend_from_slice(one_disk);
        let count_at = over.len() - one_disk.len() - MAX_REPORT_DISKS * (MIN_DISK_BYTES + 1) - 2;
        over[count_at..count_at + 2]
            .copy_from_slice(&((MAX_REPORT_DISKS + 1) as u16).to_le_bytes());
        assert!(decode(&over, PROTOCOL_VERSION).is_none());
        // Texts: at most MAX_DISK_TEXT bytes, in the encoder and in the decoder.
        let text = |n: usize| "a".repeat(n);
        let one = |uuid: String, generation: String| {
            let mut d = disk(1, &uuid);
            d.generation = generation;
            DiskReport {
                sampled_at_ms: 0,
                disks: vec![d],
            }
        };
        let mut b = Vec::new();
        let max = text(MAX_DISK_TEXT);
        assert!(encode_disk_stats_reply(&mut b, &head, &one(max.clone(), max.clone())).is_ok());
        assert!(decode(&b, PROTOCOL_VERSION).is_some());
        let long = text(MAX_DISK_TEXT + 1);
        let mut c = Vec::new();
        assert!(encode_disk_stats_reply(&mut c, &head, &one(long.clone(), "1".into())).is_err());
        assert!(encode_disk_stats_reply(&mut c, &head, &one("u".into(), long.clone())).is_err());
        // A peer that sends them anyway is malformed: grow the uuid of a valid message by hand.
        let mut e = Vec::new();
        encode_disk_stats_reply(&mut e, &head, &one("u".into(), "1".into())).unwrap();
        let at = e.len() - 7 * 8 - 1 - 3 - 3; // the uuid text (u16 length + 1 byte), generation, status
        assert_eq!(&e[at..at + 3], &[1, 0, b'u']);
        let mut grown = e[..at].to_vec();
        grown.extend_from_slice(&((MAX_DISK_TEXT + 1) as u16).to_le_bytes());
        grown.extend_from_slice(long.as_bytes());
        grown.extend_from_slice(&e[at + 3..]);
        assert!(decode(&grown, PROTOCOL_VERSION).is_none());
    }

    #[test]
    fn failed_disk_status_round_trips() {
        let mut b = Vec::new();
        encode_disk_stats_reply(&mut b, &head(Opcode::DiskStatsReply), &disk_report()).unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        let disks = d.body.raw_reply().unwrap().disks.unwrap().disks;
        assert_eq!(disks[0].status, DiskStatus::Ok);
        assert_eq!(disks[1].status, DiskStatus::Failed);
        assert_eq!(disks[1].free_bytes, 0);
        assert_eq!(disks[1].disk_uuid, "0b8e6a0e-5c3e-4b1a-9d49-6b9c2d1f7a11");
    }

    #[test]
    fn load_request_keeps_every_field() {
        let o = objects();
        let mut b = Vec::new();
        encode_load_batch(
            &mut b,
            &head(Opcode::LoadBatch),
            "instance-2",
            &Context::default(),
            Some(Duration::from_millis(10_000)),
            refs(&o),
        )
        .unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        let Body::LoadBatch(batch) = d.body else {
            panic!()
        };
        assert_eq!(batch.target, "instance-2");
        assert_eq!(batch.timeout, Some(Duration::from_millis(10_000)));
        assert_eq!(batch.len(), 2);
        let got: Vec<_> = batch.iter().collect();
        assert_eq!(got[0].namespace, "ns");
        assert_eq!(got[0].key, b"key-1");
        assert_eq!(got[0].address, 0x7f00_1234_5678);
        assert_eq!(got[0].length, 4096);
        // Keys are bytes: NUL and high bytes survive.
        assert_eq!(got[1].key, &[b'k', 0, 0xff]);
        assert_eq!(got[1].length, 1 << 40);
        let req = batch.to_load_request(d.head.sender);
        assert_eq!(req.requester, "agent-a");
        assert_eq!(
            req.objects[1].identity,
            ("other".to_string(), vec![b'k', 0, 0xff])
        );

        // Owned round trip via encode_load_request.
        let mut b2 = Vec::new();
        encode_load_request(
            &mut b2,
            &head(Opcode::LoadBatch),
            "instance-2",
            &req,
            &Context::default(),
        )
        .unwrap();
        assert_eq!(b, b2);

        let sreq = batch.to_store_request("x");
        let mut b3 = Vec::new();
        encode_store_request(
            &mut b3,
            &head(Opcode::StoreBatch),
            "instance-2",
            &sreq,
            &Context::default(),
        )
        .unwrap();
        let d3 = decode(&b3, PROTOCOL_VERSION).unwrap();
        assert!(matches!(d3.body, Body::StoreBatch(v) if v.len() == 2));
    }

    #[test]
    fn no_timeout_and_clamping() {
        let mut b = Vec::new();
        encode_load_batch(
            &mut b,
            &head(Opcode::LoadBatch),
            "t",
            &Context::default(),
            None,
            refs(&[]),
        )
        .unwrap();
        let Body::LoadBatch(v) = decode(&b, PROTOCOL_VERSION).unwrap().body else {
            panic!()
        };
        assert_eq!(v.timeout, None);
        assert!(v.is_empty());
        encode_load_batch(
            &mut b,
            &head(Opcode::LoadBatch),
            "t",
            &Context::default(),
            Some(Duration::from_secs(1 << 40)),
            refs(&[]),
        )
        .unwrap();
        let Body::LoadBatch(v) = decode(&b, PROTOCOL_VERSION).unwrap().body else {
            panic!()
        };
        assert_eq!(v.timeout, Some(Duration::from_millis(0xFFFF_FFFE)));
    }

    #[test]
    fn delete_keeps_identities_and_is_not_an_exists() {
        let mut b = Vec::new();
        let ids = [("ns", &b"a"[..]), ("", &b"\xff"[..])];
        encode_delete_batch(
            &mut b,
            &head(Opcode::DeleteBatch),
            "i",
            &Context::default(),
            ids.into_iter(),
        )
        .unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        assert_eq!(d.head.code, Opcode::DeleteBatch);
        let Body::DeleteBatch(v) = d.body else {
            panic!("a delete decodes as a delete")
        };
        assert_eq!(v.target, "i");
        assert_eq!(
            v.to_identities(),
            vec![
                ("ns".to_string(), b"a".to_vec()),
                (String::new(), vec![0xff])
            ]
        );
    }

    #[test]
    fn exists_keeps_identities() {
        let mut b = Vec::new();
        let ids = [("ns", &b"a"[..]), ("", &b"\xff"[..])];
        encode_exists_batch(
            &mut b,
            &head(Opcode::ExistsBatch),
            "i",
            &Context::default(),
            ids.into_iter(),
        )
        .unwrap();
        let Body::ExistsBatch(v) = decode(&b, PROTOCOL_VERSION).unwrap().body else {
            panic!()
        };
        assert_eq!(v.target, "i");
        assert_eq!(
            v.to_identities(),
            vec![
                ("ns".to_string(), b"a".to_vec()),
                (String::new(), vec![0xff])
            ]
        );
    }

    #[test]
    fn reply_keeps_statuses() {
        let mut b = Vec::new();
        let results = [P::Success, P::NotFound, P::Canceled, P::Busy];
        encode_reply(
            &mut b,
            &head(Opcode::LoadReply),
            Opcode::LoadReply,
            P::StagingNoSpace,
            &results,
        )
        .unwrap();
        let Body::LoadReply(v) = decode(&b, PROTOCOL_VERSION).unwrap().body else {
            panic!()
        };
        assert_eq!(v.status, P::StagingNoSpace);
        assert_eq!(v.len(), 4);
        assert_eq!(v.iter().collect::<Vec<_>>(), results);
        assert_eq!(v.get(2), Some(P::Canceled));
        assert_eq!(v.get(4), None);
        assert_eq!(v.to_reply().results, results);
        assert_eq!(
            encode_reply(&mut b, &head(Opcode::Ping), Opcode::Ping, P::Success, &[]),
            Err(WireError::BadOpcode)
        );
        assert!(b.is_empty());
    }

    #[test]
    fn every_truncation_and_trailing_byte_is_rejected() {
        for bytes in all_messages() {
            for cut in 0..bytes.len() {
                assert!(
                    decode(&bytes[..cut], PROTOCOL_VERSION).is_none(),
                    "prefix {cut}/{} decoded",
                    bytes.len()
                );
            }
            let mut extra = bytes.clone();
            extra.push(0);
            assert!(decode(&extra, PROTOCOL_VERSION).is_none());
        }
    }

    #[test]
    fn malformed_header_is_rejected() {
        let mut b = Vec::new();
        encode_ping(&mut b, &head(Opcode::Ping)).unwrap();
        assert!(decode(&b, PROTOCOL_VERSION).is_some());
        let mut bad = b.clone();
        bad[0] = 0;
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        for code in [0u8, 11, 255] {
            let mut bad = b.clone();
            bad[3] = code;
            assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        }
        assert!(decode(&[], PROTOCOL_VERSION).is_none());
        // Non-UTF-8 sender.
        let mut bad = b.clone();
        let pos = 1 + 2 + 1 + 8 + 2;
        bad[pos] = 0xff;
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
    }

    #[test]
    fn malformed_bodies_are_rejected() {
        let mut b = Vec::new();
        // Reply with an out-of-range overall status / result status.
        encode_reply(
            &mut b,
            &head(Opcode::LoadReply),
            Opcode::LoadReply,
            P::Success,
            &[P::Success],
        )
        .unwrap();
        let n = b.len();
        let mut bad = b.clone();
        bad[n - 4] = 11;
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        let mut bad = b.clone();
        bad[n - 1] = 11;
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        // Reply count larger than the remaining bytes.
        let mut bad = b.clone();
        bad[n - 3] = 2;
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        // Hello status out of range.
        encode_hello_reply(&mut b, &head(Opcode::HelloReply), HelloStatus::Ok).unwrap();
        let n = b.len();
        b[n - 1] = 3;
        assert!(decode(&b, PROTOCOL_VERSION).is_none());
        // Batch claiming far more objects than bytes.
        let o = objects();
        encode_load_batch(
            &mut b,
            &head(Opcode::LoadBatch),
            "",
            &Context::default(),
            None,
            refs(&o),
        )
        .unwrap();
        let count_pos = 1 + 2 + 1 + 8 + (2 + 7) + (2 + 10) + (2) + 25 + 4;
        assert_eq!(b[count_pos], 2);
        b[count_pos] = 0xff;
        b[count_pos + 1] = 0xff;
        assert!(decode(&b, PROTOCOL_VERSION).is_none());
        // Count smaller than the objects present: trailing bytes.
        b[count_pos] = 1;
        b[count_pos + 1] = 0;
        assert!(decode(&b, PROTOCOL_VERSION).is_none());
    }

    #[test]
    fn trace_context_and_parent_spans_round_trip() {
        let trace = Context {
            trace_id: [7; 16],
            span_id: [9; 8],
            flags: 1,
        };
        let o = objects();
        let mut spans = Vec::new();
        let it = o.iter().enumerate().map(|(i, (n, k, a, l))| {
            spans.push([i as u8 + 1; 8]);
            ObjectRef {
                namespace: n,
                key: k,
                address: *a,
                length: *l,
                parent_span: [i as u8 + 1; 8],
            }
        });
        let mut b = Vec::new();
        encode_load_batch(&mut b, &head(Opcode::LoadBatch), "t", &trace, None, it).unwrap();
        let Some(Decoded {
            body: Body::LoadBatch(v),
            ..
        }) = decode(&b, PROTOCOL_VERSION)
        else {
            panic!("load batch");
        };
        assert_eq!(v.trace, trace);
        let got: Vec<[u8; 8]> = v.iter().map(|o| o.parent_span).collect();
        assert_eq!(got, spans);
        let req = v.to_load_request("r");
        assert_eq!(req.trace, trace);
        assert_eq!(req.objects[1].parent_span, [2; 8]);
        // An unsampled but valid context keeps its flag; an invalid one is sent as zeros.
        let unsampled = Context { flags: 0, ..trace };
        encode_exists_batch(
            &mut b,
            &head(Opcode::ExistsBatch),
            "t",
            &unsampled,
            std::iter::empty(),
        )
        .unwrap();
        let Some(Decoded {
            body: Body::ExistsBatch(v),
            ..
        }) = decode(&b, PROTOCOL_VERSION)
        else {
            panic!("exists batch");
        };
        assert_eq!(v.trace, unsampled);
        encode_exists_batch(
            &mut b,
            &head(Opcode::ExistsBatch),
            "t",
            &Context::default(),
            std::iter::empty(),
        )
        .unwrap();
        let Some(Decoded {
            body: Body::ExistsBatch(v),
            ..
        }) = decode(&b, PROTOCOL_VERSION)
        else {
            panic!("exists batch");
        };
        assert!(!v.trace.valid());
        // The trace block follows the target: flags | trace id | span id.
        let at = 1 + 2 + 1 + 8 + (2 + 7) + (2 + 10) + (2 + 1);
        let mut bad = b.clone();
        bad[at] = 1; // "present" with zero ids
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        let mut bad = b.clone();
        bad[at] = 2; // "sampled" without "present"
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        let mut bad = b.clone();
        bad[at] = 4; // unknown flag
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
        let mut bad = b.clone();
        bad[at + 1] = 1; // valid ids without "present"
        bad[at + 17] = 1;
        assert!(decode(&bad, PROTOCOL_VERSION).is_none());
    }

    #[test]
    fn other_versions_decode_only_the_header_and_hello() {
        let mut b = Vec::new();
        let mut h = head(Opcode::LoadBatch);
        h.version = 7;
        let o = objects();
        encode_load_batch(&mut b, &h, "t", &Context::default(), None, refs(&o)).unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        assert!(matches!(d.body, Body::Undecoded));
        assert_eq!(d.head.version, 7);
        assert!(matches!(d.body, Body::Undecoded));
        // Garbage body in an unknown version is not examined.
        b.truncate(b.len() - 5);
        assert!(decode(&b, PROTOCOL_VERSION).is_some());

        h.code = Opcode::Hello;
        encode_hello(&mut b, &h, "agent-b").unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        assert!(!matches!(d.body, Body::Undecoded));
        assert!(matches!(d.body, Body::Hello { target: "agent-b" }));
        encode_hello_reply(&mut b, &h, HelloStatus::VersionMismatch).unwrap();
        let d = decode(&b, PROTOCOL_VERSION).unwrap();
        assert!(matches!(
            d.body,
            Body::HelloReply(HelloStatus::VersionMismatch)
        ));
    }

    #[test]
    fn overlong_fields_fail_to_encode() {
        let long = "x".repeat(65_536);
        let mut b = vec![1, 2, 3];
        let mut h = head(Opcode::Hello);
        h.sender = &long;
        assert_eq!(encode_hello(&mut b, &h, "t"), Err(WireError::FieldTooLong));
        assert!(b.is_empty());
        assert_eq!(
            encode_hello(&mut b, &head(Opcode::Hello), &long),
            Err(WireError::FieldTooLong)
        );
        let ok = "x".repeat(65_535);
        assert!(encode_hello(&mut b, &head(Opcode::Hello), &ok).is_ok());
        let many = vec![P::Success; 65_536];
        assert_eq!(
            encode_reply(
                &mut b,
                &head(Opcode::LoadReply),
                Opcode::LoadReply,
                P::Success,
                &many
            ),
            Err(WireError::TooManyEntries)
        );
    }

    #[test]
    fn buffer_is_reused_without_growth() {
        let mut b = Vec::new();
        let o = objects();
        encode_load_batch(
            &mut b,
            &head(Opcode::LoadBatch),
            "t",
            &Context::default(),
            None,
            refs(&o),
        )
        .unwrap();
        let cap = b.capacity();
        let ptr = b.as_ptr();
        for _ in 0..10 {
            encode_load_batch(
                &mut b,
                &head(Opcode::LoadBatch),
                "t",
                &Context::default(),
                None,
                refs(&o),
            )
            .unwrap();
        }
        assert_eq!(b.capacity(), cap);
        assert_eq!(b.as_ptr(), ptr);
    }

    /// xorshift64 for deterministic fuzzing.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn exercise(bytes: &[u8]) {
        for v in [PROTOCOL_VERSION, 0, 99] {
            if let Some(d) = decode(bytes, v) {
                match d.body {
                    Body::LoadBatch(b) | Body::StoreBatch(b) => {
                        assert_eq!(b.iter().count(), b.len());
                        let _ = b.to_load_request(d.head.sender);
                    }
                    Body::ExistsBatch(e) => assert_eq!(e.iter().count(), e.len()),
                    Body::LoadReply(r) | Body::ExistsReply(r) | Body::StoreReply(r) => {
                        assert_eq!(r.iter().count(), r.len());
                        assert!((0..r.len()).all(|i| r.get(i).is_some()));
                    }
                    Body::DiskStatsReply(r) => assert!(r.to_report().disks.len() <= 64),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn garbage_and_mutated_input_never_panics() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let msgs = all_messages();
        for _ in 0..20_000 {
            let len = (rng.next() % 96) as usize;
            let mut junk: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            if !junk.is_empty() && rng.next().is_multiple_of(2) {
                junk[0] = MAGIC;
            }
            exercise(&junk);
        }
        for m in &msgs {
            for _ in 0..3_000 {
                let mut x = m.clone();
                for _ in 0..(1 + rng.next() % 3) {
                    let i = (rng.next() as usize) % x.len();
                    x[i] = rng.next() as u8;
                }
                if rng.next().is_multiple_of(4) {
                    x.truncate((rng.next() as usize) % (x.len() + 1));
                }
                exercise(&x);
            }
        }
    }
}
