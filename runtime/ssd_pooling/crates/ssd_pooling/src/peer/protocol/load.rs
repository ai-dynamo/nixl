// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Peer load (LOAD_BATCH) values.
use crate::telemetry::Context;
use crate::types::ObjectIdentity;
use std::time::Duration;

/// Wire requests and replies encode their object count as a `u16`.
/// Requesters split larger public batches before encoding.
pub(crate) const MAX_WIRE_BATCH_OBJECTS: usize = u16::MAX as usize;
/// Largest accepted load timeout.
pub(crate) const MAX_LOAD_TIMEOUT: Duration = Duration::from_millis(2_147_483_647);

/// The share (one third) of a requester's remaining time it offers the owner. The rest covers
/// transport, owner queueing and draining so the reply normally arrives before the requester
/// gives up. Millisecond granularity.
pub(crate) fn owner_budget(remaining: Duration) -> Duration {
    Duration::from_millis(remaining.as_millis() as u64 / 3)
}

/// Owner deadline of a request: `received` (now if unknown) plus the smaller of the request's
/// budget and the owner's own budget; `None` without any budget. Counting from the receipt
/// keeps every wait before the first transfer inside the requester's budget.
pub(crate) fn owner_deadline(
    received: Option<tokio::time::Instant>,
    request: Option<Duration>,
    own: Option<Duration>,
) -> Option<tokio::time::Instant> {
    let budget = match (request, own) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    };
    budget.map(|b| received.unwrap_or_else(tokio::time::Instant::now) + b)
}

/// Statuses of the peer API; numeric values are the wire codes 0..=10.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PeerStatus {
    /// Success.
    Success = 0,
    /// Key not found.
    NotFound = 1,
    /// Peer not ready.
    NotReady = 2,
    /// Peer busy.
    Busy = 3,
    /// The request cannot fit in staging memory.
    StagingNoSpace = 4,
    /// Invalid input.
    InvalidInput = 5,
    /// I/O error.
    IoError = 6,
    /// Timed out.
    Timeout = 7,
    /// Canceled.
    Canceled = 8,
    /// Store could not find a contiguous extent.
    FragmentationFull = 9,
    /// Store has insufficient free capacity.
    CapacityFull = 10,
}

impl PeerStatus {
    /// All statuses in numeric order.
    pub(crate) const ALL: [PeerStatus; 11] = [
        PeerStatus::Success,
        PeerStatus::NotFound,
        PeerStatus::NotReady,
        PeerStatus::Busy,
        PeerStatus::StagingNoSpace,
        PeerStatus::InvalidInput,
        PeerStatus::IoError,
        PeerStatus::Timeout,
        PeerStatus::Canceled,
        PeerStatus::FragmentationFull,
        PeerStatus::CapacityFull,
    ];

    /// Wire code (0..=10).
    pub(crate) fn code(self) -> u8 {
        self as u8
    }

    /// Decode a wire code; `None` above 10.
    pub(crate) fn from_code(code: u8) -> Option<PeerStatus> {
        Self::ALL.get(code as usize).copied()
    }

    /// Text name (`success`, `not_found`, ...).
    pub(crate) fn text(self) -> &'static str {
        match self {
            PeerStatus::Success => "success",
            PeerStatus::NotFound => "not_found",
            PeerStatus::NotReady => "not_ready",
            PeerStatus::Busy => "busy",
            PeerStatus::StagingNoSpace => "no_space",
            PeerStatus::InvalidInput => "invalid_input",
            PeerStatus::IoError => "io_error",
            PeerStatus::Timeout => "timeout",
            PeerStatus::Canceled => "canceled",
            PeerStatus::FragmentationFull => "fragmentation_full",
            PeerStatus::CapacityFull => "capacity_full",
        }
    }
}

/// One object of a peer load: the owner writes its whole value to the destination.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RemoteLoadObject {
    /// Object identity.
    pub identity: ObjectIdentity,
    /// Requester DRAM registered with the requester's UCX transport.
    pub address: u64,
    /// Exactly the value length.
    pub length: u64,
    /// Span id of the requester's `key.load` span of this object (zeros: none); the owner's
    /// per-key spans are its children.
    pub parent_span: [u8; 8],
}

/// A peer load request as the owner receives it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemoteLoadRequest {
    /// Requesting agent name.
    pub requester: String,
    /// Objects (nonempty and within the wire count when valid).
    pub objects: Vec<RemoteLoadObject>,
    /// The owner's budget offered by the requester; `None` without timeout.
    pub timeout: Option<Duration>,
    /// Trace context of the request: on the requester the caller's span, on the wire the
    /// `rpc` span of the requester (invalid: not traced).
    pub trace: Context,
    /// When the owner decoded the request (`None`: unknown, the deadline then starts when
    /// serving starts). The owner deadline is measured from here, not from the start of
    /// serving, so waits before the first transfer cannot extend the requester's budget.
    pub received: Option<tokio::time::Instant>,
}

/// The owner's answer: a whole-request status and, on success, one per object.
///
/// Invariant: an owner replies a non-`Success` whole-request status only if it has not
/// written into the requester's memory yet (the requester then releases its staging slot at
/// once). Once a write was issued, failures must be reported per object under `Success`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteLoadReply {
    /// Whole-request status.
    pub status: PeerStatus,
    /// Per-object results.
    pub results: Vec<PeerStatus>,
}

impl Default for RemoteLoadReply {
    fn default() -> Self {
        Self {
            status: PeerStatus::IoError,
            results: Vec::new(),
        }
    }
}

/// How a peer request ended for the requester.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivery {
    /// Never handed to a connection; the owner cannot act on it.
    NotSent,
    /// Sent without a reply: the owner may still access the buffers.
    Uncertain,
    /// The owner replied, so it no longer accesses the buffers.
    Replied,
}

/// A peer load as the requester sees it; `reply` is meaningful once `Replied`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteLoadOutcome {
    /// Delivery state.
    pub delivery: Delivery,
    /// The reply.
    pub reply: RemoteLoadReply,
}

impl Default for RemoteLoadOutcome {
    fn default() -> Self {
        Self {
            delivery: Delivery::NotSent,
            reply: RemoteLoadReply::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_deadline_counts_from_receipt_with_the_smaller_budget() {
        use tokio::time::Instant;
        let t0 = Instant::now();
        let s = Duration::from_secs;
        assert_eq!(
            owner_deadline(Some(t0), Some(s(6)), Some(s(2))),
            Some(t0 + s(2))
        );
        assert_eq!(
            owner_deadline(Some(t0), Some(s(1)), Some(s(2))),
            Some(t0 + s(1))
        );
        assert_eq!(owner_deadline(Some(t0), None, Some(s(2))), Some(t0 + s(2)));
        assert_eq!(owner_deadline(Some(t0), Some(s(3)), None), Some(t0 + s(3)));
        assert_eq!(owner_deadline(Some(t0), None, None), None);
        // Unknown receipt: counted from now.
        let d = owner_deadline(None, Some(s(5)), None).unwrap();
        assert!(d >= Instant::now() + s(4));
    }

    #[test]
    fn budget_is_a_third() {
        assert_eq!(
            owner_budget(Duration::from_millis(30_000)),
            Duration::from_millis(10_000)
        );
        assert_eq!(owner_budget(Duration::from_millis(2)), Duration::ZERO);
        assert_eq!(
            owner_budget(Duration::from_millis(100)),
            Duration::from_millis(33)
        );
    }

    #[test]
    fn status_codes_and_text_round_trip() {
        for (i, s) in PeerStatus::ALL.iter().enumerate() {
            assert_eq!(s.code() as usize, i);
            assert_eq!(PeerStatus::from_code(i as u8), Some(*s));
        }
        assert_eq!(PeerStatus::from_code(11), None);
        assert_eq!(PeerStatus::Canceled.text(), "canceled");
    }

    #[test]
    fn constants() {
        assert_eq!(MAX_WIRE_BATCH_OBJECTS, u16::MAX as usize);
        assert_eq!(RemoteLoadReply::default().status, PeerStatus::IoError);
        assert_eq!(RemoteLoadOutcome::default().delivery, Delivery::NotSent);
    }
}
