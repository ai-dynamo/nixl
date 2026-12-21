// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Peer store (STORE_BATCH) values.
//! Statuses, delivery and the owner budget are shared with [`super::load`].
use super::load::{Delivery, PeerStatus};
use crate::telemetry::Context;
use crate::types::ObjectIdentity;
use std::time::Duration;

/// Default store timeout: the limit of one peer store request.
pub(crate) const DEFAULT_STORE_TIMEOUT: Duration = Duration::from_millis(300_000);
/// Largest accepted store timeout.
pub(crate) const MAX_STORE_TIMEOUT: Duration = Duration::from_millis(2_147_483_647);

/// One object of a peer store: the owner reads its whole value from the source.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RemoteStoreObject {
    /// Object identity.
    pub identity: ObjectIdentity,
    /// Requester DRAM registered with the requester's UCX transport.
    pub address: u64,
    /// Exactly the value length.
    pub length: u64,
    /// Span id of the requester's `key.store` span of this object (zeros: none).
    pub parent_span: [u8; 8],
}

/// A peer store request as the owner receives it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemoteStoreRequest {
    /// Requesting agent name.
    pub requester: String,
    /// Objects.
    pub objects: Vec<RemoteStoreObject>,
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

/// The owner's answer. An object reported success is committed on the owner's disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteStoreReply {
    /// Whole-request status.
    pub status: PeerStatus,
    /// Per-object results.
    pub results: Vec<PeerStatus>,
}

impl Default for RemoteStoreReply {
    fn default() -> Self {
        Self {
            status: PeerStatus::IoError,
            results: Vec::new(),
        }
    }
}

/// A peer store as the requester sees it; `reply` is meaningful once `Replied`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteStoreOutcome {
    /// Delivery state.
    pub delivery: Delivery,
    /// The reply.
    pub reply: RemoteStoreReply,
}

impl Default for RemoteStoreOutcome {
    fn default() -> Self {
        Self {
            delivery: Delivery::NotSent,
            reply: RemoteStoreReply::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        assert_eq!(DEFAULT_STORE_TIMEOUT.as_millis(), 300_000);
        assert_eq!(MAX_STORE_TIMEOUT.as_millis(), 2_147_483_647);
        let o = RemoteStoreOutcome::default();
        assert_eq!(o.delivery, Delivery::NotSent);
        assert_eq!(o.reply.status, PeerStatus::IoError);
        assert!(RemoteStoreRequest::default().timeout.is_none());
    }
}
