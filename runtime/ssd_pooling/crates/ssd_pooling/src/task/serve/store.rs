// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Owner side of a peer store (`STORE_BATCH`).
//!
//! The owner READs the values from the requester's registered memory into one `SERVE` staging
//! slot (one UCX request), zeroes the 4096-byte padding and hands them to the local store path
//! through a [`LocalStoreSink`], which also announces the keys and fires the owner's callback.

use std::rc::Rc;
use std::time::Duration;
use tokio::time::Instant;

use super::common::{has_duplicates, key_of, Served};
use super::sink::{LocalStoreSink, StagedStoreBatch, StagedStoreItem};

use crate::g3::types::RegistrationToken;
use crate::peer::protocol::{owner_budget, owner_deadline, PeerStatus};
use crate::peer::protocol::{RemoteStoreReply, RemoteStoreRequest};
use crate::staging::pool::{padded, StagingPool};
use crate::telemetry::{self, attr, child_span, Context, Detail, SsdPoolingMetrics, XferTraceInfo};
use crate::telemetry::{StagingUse, Volume};
use crate::transport::{RemoteRead, RemoteTransfer, TransferDirectory};

/// Configuration of the owner side of stores.
#[derive(Clone, Debug)]
pub struct RemoteStoreServerConfig {
    /// The agent's own store timeout; the owner budget is `min(request.timeout, timeout / 3)`.
    pub store_timeout: Option<Duration>,
    /// Token of the staging pool registered with the local G3.
    pub staging_registration: RegistrationToken,
    /// NUMA node passed on to the sink.
    pub numa_node: Option<i32>,
    /// Agent-level metrics (volume of served requests).
    pub metrics: SsdPoolingMetrics,
}

impl Default for RemoteStoreServerConfig {
    /// The defaults of `AgentConfig`: 300 s store timeout, no staging registration, no NUMA
    /// node, metrics off.
    fn default() -> Self {
        Self {
            store_timeout: Some(Duration::from_millis(300_000)),
            staging_registration: RegistrationToken::default(),
            numa_node: None,
            metrics: SsdPoolingMetrics::default(),
        }
    }
}

/// Owner-side store server. Cheap to clone.
#[derive(Clone)]
pub struct RemoteStoreServer(Rc<Inner>);

struct Inner {
    staging: StagingPool,
    transfer: RemoteTransfer,
    directory: Rc<dyn TransferDirectory>,
    sink: Rc<dyn LocalStoreSink>,
    config: RemoteStoreServerConfig,
}

fn reply(status: PeerStatus) -> RemoteStoreReply {
    RemoteStoreReply {
        status,
        results: Vec::new(),
    }
}

impl RemoteStoreServer {
    /// Build the server.
    pub fn new(
        staging: StagingPool,
        transfer: RemoteTransfer,
        directory: Rc<dyn TransferDirectory>,
        sink: Rc<dyn LocalStoreSink>,
        config: RemoteStoreServerConfig,
    ) -> Self {
        Self(Rc::new(Inner {
            staging,
            transfer,
            directory,
            sink,
            config,
        }))
    }

    /// The owner's own budget (`store_timeout / 3`), if any.
    #[doc(hidden)] // test support
    pub fn own_budget(&self) -> Option<Duration> {
        self.0.config.store_timeout.map(owner_budget)
    }

    /// Serve one validated `STORE_BATCH` below its `nixl.ssd_pooling.serve_store` SERVER span and
    /// count the stored volume.
    pub async fn serve(&self, req: RemoteStoreRequest) -> RemoteStoreReply {
        let served = Served::new(
            &self.0.config.metrics,
            Volume::ServeStore,
            &req.requester,
            req.objects.iter().map(|o| o.length),
        );
        let serve = telemetry::server_span("nixl.ssd_pooling.serve_store", &req.trace, || {
            vec![
                attr("requester", req.requester.as_str()),
                attr("objects", req.objects.len()),
            ]
        });
        let reply = self.serve_traced(req, serve.context()).await;
        drop(serve);
        served.count(reply.status, &reply.results);
        reply
    }

    async fn serve_traced(&self, req: RemoteStoreRequest, trace: Context) -> RemoteStoreReply {
        let inner = &*self.0;
        let n = req.objects.len();
        let slot_bytes = inner.staging.slot_bytes();
        if n == 0 || has_duplicates(req.objects.iter().map(|o| &o.identity)) {
            return reply(PeerStatus::InvalidInput);
        }
        let mut offsets = Vec::with_capacity(n);
        let mut total = 0u64;
        for o in &req.objects {
            offsets.push(total);
            total = total.saturating_add(padded(o.length));
        }
        if total > slot_bytes {
            return reply(PeerStatus::StagingNoSpace);
        }
        let all = |st: PeerStatus| RemoteStoreReply {
            status: PeerStatus::Success,
            results: vec![st; n],
        };
        let mut keys = Vec::with_capacity(n);
        for o in &req.objects {
            match key_of(&o.identity) {
                Some(k) => keys.push(k),
                None => return reply(PeerStatus::InvalidInput),
            }
        }
        // The owner deadline counts from the receipt of the request, not from now.
        let deadline = owner_deadline(
            req.received,
            req.timeout,
            inner.config.store_timeout.map(owner_budget),
        );
        let Some(metadata) = inner.directory.peer_metadata(&req.requester) else {
            return all(PeerStatus::IoError);
        };
        // Expired before any transfer: nothing was posted, nothing is committed.
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return all(PeerStatus::Timeout);
        }
        let mut acquire = child_span(
            Detail::Chunk,
            "staging.acquire",
            &trace,
            || vec![attr("use", "SERVE")],
            None,
        );
        let acquired = inner.staging.acquire(StagingUse::Serve, deadline).await;
        acquire.set_str("outcome", if acquired.is_ok() { "ok" } else { "timeout" });
        acquire.end();
        let slot = match acquired {
            Ok(s) => s,
            Err(_) => return all(PeerStatus::Timeout),
        };
        let base = slot.data() as usize;
        let reads: Vec<RemoteRead> = req
            .objects
            .iter()
            .zip(&offsets)
            .map(|(o, &off)| RemoteRead {
                source: o.address,
                destination: (base + off as usize) as u64,
                length: o.length,
            })
            .collect();
        let read_span = child_span(
            Detail::Chunk,
            "read_from_requester",
            &trace,
            || vec![attr("items", n)],
            None,
        );
        // Each object's requester span gets a `key.network_to_staging` with the UCX request's
        // timing.
        let mut info = XferTraceInfo::with_parent(read_span.context());
        info.key_span_name = "key.network_to_staging";
        for o in &req.objects {
            let key = telemetry::remote_key_context(&req.trace, o.parent_span);
            if key.valid() {
                info.keys.push(key);
            }
        }
        let read_ok = inner
            .transfer
            .read_pinned(
                &req.requester,
                &metadata,
                &reads,
                slot.keepalive(),
                deadline.map(tokio::time::Instant::into_std),
                info,
            )
            .await;
        drop(read_span);
        if !read_ok {
            return all(if deadline.is_some_and(|d| Instant::now() >= d) {
                PeerStatus::Timeout
            } else {
                PeerStatus::IoError
            });
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return all(PeerStatus::Timeout);
        }
        let store_span = child_span(
            Detail::Chunk,
            "store_from_slot",
            &trace,
            || vec![attr("items", n)],
            None,
        );
        let mut items = Vec::with_capacity(n);
        for ((o, &off), key) in req.objects.iter().zip(&offsets).zip(keys) {
            let start = base + off as usize;
            let pad = (padded(o.length) - o.length) as usize;
            // SAFETY: `[start + length, start + padded)` lies inside the leased slot (the
            // total padded length was checked) and nothing else touches it now that the
            // read finished.
            unsafe { std::ptr::write_bytes((start + o.length as usize) as *mut u8, 0, pad) };
            items.push(StagedStoreItem {
                identity: key,
                address: start,
                length: o.length,
                key_trace: telemetry::remote_key_context(&req.trace, o.parent_span),
            });
        }
        let slot_guard = super::common::NativeSlotGuard::new(&slot);
        let results = inner
            .sink
            .store_from_staging(StagedStoreBatch {
                items,
                registration: inner.config.staging_registration,
                numa_node: inner.config.numa_node,
                trace: store_span.context(),
            })
            .await;
        slot_guard.settle();
        drop(store_span);
        drop(slot);
        let results = if results.len() == n {
            results
                .into_iter()
                .map(|s| match s {
                    PeerStatus::Success
                    | PeerStatus::StagingNoSpace
                    | PeerStatus::FragmentationFull
                    | PeerStatus::CapacityFull => s,
                    _ => PeerStatus::IoError,
                })
                .collect()
        } else {
            vec![PeerStatus::IoError; n]
        };
        RemoteStoreReply {
            status: PeerStatus::Success,
            results,
        }
    }
}
