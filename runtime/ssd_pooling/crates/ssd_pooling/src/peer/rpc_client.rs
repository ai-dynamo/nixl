// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed peer RPCs with delivery semantics.
//!
//! A load or store that was *not sent* can be retried or failed at once; one with *no reply*
//! (`Uncertain`) may still be acted upon by the owner, so the caller must keep the
//! destination (load) or source (store) memory reserved.

use std::time::Duration;

use tokio::time::Instant;

use super::control::{Control, RequestError};
use super::wire::{self, Header, Opcode, RawReply, WireError};
use crate::peer::protocol::{
    Delivery, DiskReport, PeerStatus, RemoteLoadOutcome, RemoteLoadReply, RemoteLoadRequest,
    MAX_WIRE_BATCH_OBJECTS,
};
use crate::peer::protocol::{RemoteStoreOutcome, RemoteStoreReply, RemoteStoreRequest};
use crate::telemetry::{self, attr, Attrs, Context, Span};
use crate::types::{ObjectIdentity, QueryStatus};

/// Reply timeout of exists requests.
const DEFAULT_PEER_REQUEST_TIMEOUT: Duration = Duration::from_millis(2000);
/// Reply timeout of delete requests: the owner answers after its metadata update (ETCD
/// round trips), so it is longer than that of a presence check.
const DEFAULT_DELETE_TIMEOUT: Duration = Duration::from_secs(30);

/// Why a DISK_STATS request produced no report.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum DiskStatsError {
    /// The request was not sent or got no reply.
    #[error("{0}")]
    Request(#[from] RequestError),
    /// The owner answered with a status other than success (`NOT_READY`: another
    /// incarnation, `BUSY`, `IO_ERROR`).
    #[error("refused by the peer: {0}")]
    Refused(String),
}

/// Client for the peer RPCs of one agent. Cheap to clone; `!Send`.
#[derive(Clone)]
pub struct PeerRpcClient {
    control: Control,
}

impl PeerRpcClient {
    /// Wrap a started [`Control`].
    pub fn new(control: Control) -> Self {
        Self { control }
    }

    /// The underlying control channel.
    pub fn control(&self) -> &Control {
        &self.control
    }

    /// Ask `peer` which identities it has (2 s reply timeout); one status per identity.
    /// The request carries the context of its `rpc EXISTS_BATCH` client span below `trace`.
    pub async fn exists(
        &self,
        peer: &str,
        identities: &[ObjectIdentity],
        trace: &Context,
    ) -> Result<Vec<QueryStatus>, RequestError> {
        self.exists_with_timeout(peer, identities, trace, Some(DEFAULT_PEER_REQUEST_TIMEOUT))
            .await
    }

    /// [`Self::exists`] with an explicit reply timeout (`None`: no limit) for the whole call.
    /// More identities than the wire count allows are split into chunks that share one
    /// deadline. Anything but a well-formed success is `Error` for every identity of its chunk.
    pub async fn exists_with_timeout(
        &self,
        peer: &str,
        identities: &[ObjectIdentity],
        trace: &Context,
        timeout: Option<Duration>,
    ) -> Result<Vec<QueryStatus>, RequestError> {
        let deadline = timeout.and_then(deadline_after);
        let mut results = Vec::with_capacity(identities.len());
        for chunk in identities.chunks(MAX_WIRE_BATCH_OBJECTS) {
            let remaining = deadline.map(|end| end.saturating_duration_since(Instant::now()));
            results.extend(self.exists_chunk(peer, chunk, trace, remaining).await?);
        }
        Ok(results)
    }

    /// Query a single wire-sized chunk within the caller's remaining time.
    async fn exists_chunk(
        &self,
        peer: &str,
        identities: &[ObjectIdentity],
        trace: &Context,
        timeout: Option<Duration>,
    ) -> Result<Vec<QueryStatus>, RequestError> {
        let rpc = telemetry::client_span("rpc EXISTS_BATCH", trace, || {
            rpc_attributes(peer, identities.len())
        });
        let wire_trace = if rpc.is_some() { rpc.context() } else { *trace };
        let r = self
            .call_batch(
                peer,
                Opcode::ExistsReply,
                timeout,
                identities.len(),
                |out, head, target| {
                    wire::encode_exists_batch(
                        out,
                        head,
                        target,
                        &wire_trace,
                        identities.iter().map(|(n, k)| (n.as_str(), k.as_slice())),
                    )
                },
            )
            .await?;
        if r.status == PeerStatus::Success {
            Ok(r.results
                .iter()
                .map(|s| match s {
                    PeerStatus::Success => QueryStatus::Success,
                    PeerStatus::NotFound => QueryStatus::NotFound,
                    _ => QueryStatus::Error,
                })
                .collect())
        } else {
            Ok(vec![QueryStatus::Error; identities.len()])
        }
    }

    /// Ask `peer` to delete `identities` (30 s reply timeout); one status per identity:
    /// `Success` deleted, `NotFound` the peer did not hold it, `Error` anything else. The reply
    /// arrives after the peer stopped serving the keys and updated the metadata. A request
    /// that was not sent or got no reply is the `RequestError`: the peer may or may not have
    /// deleted (a delete is idempotent, so the caller may repeat it).
    pub async fn delete(
        &self,
        peer: &str,
        identities: &[ObjectIdentity],
        trace: &Context,
    ) -> Result<Vec<QueryStatus>, RequestError> {
        self.delete_with_timeout(peer, identities, trace, Some(DEFAULT_DELETE_TIMEOUT))
            .await
    }

    /// [`Self::delete`] with an explicit reply timeout (`None`: no limit) for the whole call;
    /// chunking and failure mapping as for [`Self::exists_with_timeout`].
    async fn delete_with_timeout(
        &self,
        peer: &str,
        identities: &[ObjectIdentity],
        trace: &Context,
        timeout: Option<Duration>,
    ) -> Result<Vec<QueryStatus>, RequestError> {
        let deadline = timeout.and_then(deadline_after);
        let mut results = Vec::with_capacity(identities.len());
        for chunk in identities.chunks(MAX_WIRE_BATCH_OBJECTS) {
            let remaining = deadline.map(|end| end.saturating_duration_since(Instant::now()));
            results.extend(self.delete_chunk(peer, chunk, trace, remaining).await?);
        }
        Ok(results)
    }

    async fn delete_chunk(
        &self,
        peer: &str,
        identities: &[ObjectIdentity],
        trace: &Context,
        timeout: Option<Duration>,
    ) -> Result<Vec<QueryStatus>, RequestError> {
        let rpc = telemetry::client_span("rpc DELETE_BATCH", trace, || {
            rpc_attributes(peer, identities.len())
        });
        let wire_trace = if rpc.is_some() { rpc.context() } else { *trace };
        let r = self
            .call_batch(
                peer,
                Opcode::DeleteReply,
                timeout,
                identities.len(),
                |out, head, target| {
                    wire::encode_delete_batch(
                        out,
                        head,
                        target,
                        &wire_trace,
                        identities.iter().map(|(n, k)| (n.as_str(), k.as_slice())),
                    )
                },
            )
            .await?;
        if r.status == PeerStatus::Success {
            Ok(r.results
                .iter()
                .map(|s| match s {
                    PeerStatus::Success => QueryStatus::Success,
                    PeerStatus::NotFound => QueryStatus::NotFound,
                    _ => QueryStatus::Error,
                })
                .collect())
        } else {
            Ok(vec![QueryStatus::Error; identities.len()])
        }
    }

    /// Ask `peer` for the space accounting of its disks; `timeout` bounds the wait for the
    /// reply (`None`: no limit). Returns the report and the incarnation that answered (the
    /// one the request addressed; an answer of another incarnation is never matched).
    pub async fn disk_stats(
        &self,
        peer: &str,
        trace: &Context,
        timeout: Option<Duration>,
    ) -> Result<(DiskReport, String), DiskStatsError> {
        let rpc = telemetry::client_span("rpc DISK_STATS", trace, || vec![attr("peer", peer)]);
        let wire_trace = if rpc.is_some() { rpc.context() } else { *trace };
        let (r, instance) = self
            .control
            .call_from(
                peer,
                Opcode::DiskStatsReply,
                timeout,
                |out, head, target| wire::encode_disk_stats(out, head, target, &wire_trace),
            )
            .await?;
        match (r.status, r.disks) {
            (PeerStatus::Success, Some(report)) => Ok((report, instance)),
            (status, _) => Err(DiskStatsError::Refused(status.text().to_owned())),
        }
    }

    /// LOAD_BATCH; `reply_timeout` bounds the wait for the reply. A non-success reply drops
    /// its per-object results, a success with a wrong result count becomes `IO_ERROR`.
    pub async fn remote_load(
        &self,
        peer: &str,
        request: &RemoteLoadRequest,
        reply_timeout: Option<Duration>,
    ) -> RemoteLoadOutcome {
        let mut rpc = telemetry::client_span("rpc LOAD_BATCH", &request.trace, || {
            rpc_attributes(peer, request.objects.len())
        });
        // The wire carries the rpc span, not the caller's; no copy of the request.
        let wire_trace = if rpc.is_some() {
            rpc.context()
        } else {
            request.trace
        };
        let r = self
            .call_batch(
                peer,
                Opcode::LoadReply,
                reply_timeout,
                request.objects.len(),
                |out, head, target| {
                    wire::encode_load_request(out, head, target, request, &wire_trace)
                },
            )
            .await;
        match r {
            Err(RequestError::NotSent(e)) => {
                tracing::warn!(peer, "peer load not sent: {e}");
                finish_rpc(&mut rpc, "not_sent", PeerStatus::IoError);
                RemoteLoadOutcome::default()
            }
            Err(RequestError::NoReply(e)) => {
                tracing::warn!(peer, "peer load has no reply: {e}");
                finish_rpc(&mut rpc, "no_reply", PeerStatus::IoError);
                RemoteLoadOutcome {
                    delivery: Delivery::Uncertain,
                    reply: RemoteLoadReply::default(),
                }
            }
            Ok(reply) => {
                finish_rpc(&mut rpc, "replied", reply.status);
                RemoteLoadOutcome {
                    delivery: Delivery::Replied,
                    reply: RemoteLoadReply {
                        status: reply.status,
                        results: reply.results,
                    },
                }
            }
        }
    }

    /// STORE_BATCH; same delivery semantics as [`Self::remote_load`].
    pub async fn remote_store(
        &self,
        peer: &str,
        request: &RemoteStoreRequest,
        reply_timeout: Option<Duration>,
    ) -> RemoteStoreOutcome {
        let mut rpc = telemetry::client_span("rpc STORE_BATCH", &request.trace, || {
            rpc_attributes(peer, request.objects.len())
        });
        let wire_trace = if rpc.is_some() {
            rpc.context()
        } else {
            request.trace
        };
        let r = self
            .call_batch(
                peer,
                Opcode::StoreReply,
                reply_timeout,
                request.objects.len(),
                |out, head, target| {
                    wire::encode_store_request(out, head, target, request, &wire_trace)
                },
            )
            .await;
        match r {
            Err(RequestError::NotSent(e)) => {
                tracing::warn!(peer, "peer store not sent: {e}");
                finish_rpc(&mut rpc, "not_sent", PeerStatus::IoError);
                RemoteStoreOutcome::default()
            }
            Err(RequestError::NoReply(e)) => {
                tracing::warn!(peer, "peer store has no reply: {e}");
                finish_rpc(&mut rpc, "no_reply", PeerStatus::IoError);
                RemoteStoreOutcome {
                    delivery: Delivery::Uncertain,
                    reply: RemoteStoreReply::default(),
                }
            }
            Ok(reply) => {
                finish_rpc(&mut rpc, "replied", reply.status);
                RemoteStoreOutcome {
                    delivery: Delivery::Replied,
                    reply: RemoteStoreReply {
                        status: reply.status,
                        results: reply.results,
                    },
                }
            }
        }
    }

    /// One batch request through the session layer, with the reply checked once for all
    /// kinds: a non-success reply carries no per-object results, a success with other than
    /// `objects` results becomes `IO_ERROR`.
    async fn call_batch<F>(
        &self,
        peer: &str,
        reply: Opcode,
        timeout: Option<Duration>,
        objects: usize,
        encode: F,
    ) -> Result<RawReply, RequestError>
    where
        F: FnOnce(&mut Vec<u8>, &Header<'_>, &str) -> Result<(), WireError>,
    {
        let mut r = self.control.call(peer, reply, timeout, encode).await?;
        if r.status != PeerStatus::Success {
            r.results.clear();
        } else if r.results.len() != objects {
            r = RawReply::default();
        }
        Ok(r)
    }
}

/// The instant `limit` from now; `None` if it is not representable (no deadline).
fn deadline_after(limit: Duration) -> Option<Instant> {
    Instant::now().checked_add(limit)
}

fn rpc_attributes(peer: &str, objects: usize) -> Attrs {
    vec![attr("peer", peer), attr("objects", objects)]
}

/// Mark an `rpc` span with how the request ended.
fn finish_rpc(rpc: &mut Span, outcome: &str, status: PeerStatus) {
    rpc.set_str("outcome", outcome);
    rpc.set_str("status", status.text());
    if outcome != "replied" {
        rpc.set_error(outcome);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_timeout_too_large_to_represent_is_no_deadline() {
        assert_eq!(deadline_after(Duration::MAX), None);
        let now = Instant::now();
        let d = deadline_after(Duration::from_secs(5)).unwrap();
        assert!(d > now && d <= Instant::now() + Duration::from_secs(5));
    }
}
