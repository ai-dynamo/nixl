// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Requester side of remote loads.
//!
//! [`RemoteLoader::load`] works in rounds: each round sends every unresolved item to its next
//! candidate owner. The items of one owner are packed into `LOAD_BATCH` chunks (within the wire
//! count limit, padded lengths fitting a staging slot); up to
//! `requests_inflight` chunks per owner are in flight over *all* concurrent loads
//! ([`OwnerWindows`]). With `direct_receive` the owner writes straight into the caller buffers,
//! otherwise into a `RECEIVE` staging slot that is copied to the caller buffers after the reply.
//!
//! Delivery semantics ([`Delivery`]): `NotSent` fails the chunk at once (the next round tries
//! the next candidate); `Uncertain` with a staging slot quarantines the slot; `Uncertain` with
//! direct receive makes the items [`RemoteStatus::Quarantined`]: the owner may still write the
//! caller buffers, so the agent must keep them reserved (those items are not retried).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

use super::api::{RemoteLoad, RemoteLoadItem, RemoteLoadResult, RemoteStatus};
use crate::peer::protocol::{
    owner_budget, Delivery, PeerStatus, RemoteLoadObject, RemoteLoadRequest, MAX_WIRE_BATCH_OBJECTS,
};
use crate::peer::rpc_client::PeerRpcClient;
use crate::placement::owner_window::OwnerWindows;
use crate::staging::pool::{padded, Slot, StagingPool};
use crate::telemetry::StagingUse;
use crate::telemetry::{
    self, attr, child_span, child_span_plain, Context, Detail, KeySpans, Span, Stage, StageMetrics,
    Timing,
};
use futures_core::future::LocalBoxFuture;
use futures_util::future::join_all;

/// Requests in flight per owner across all loads.
pub(crate) const REQUESTS_INFLIGHT: usize = 32;

/// Configuration of the requester side of loads.
#[derive(Clone, Debug)]
pub struct RemoteLoaderConfig {
    /// This agent's name (sent as `requester`).
    pub self_name: String,
    /// Requests in flight per owner for this loader's [`OwnerWindows`] users.
    pub requests_inflight: usize,
    /// Owners write into the caller buffers instead of a staging slot.
    pub direct_receive: bool,
    /// Bound of one peer request (slot wait included); `None` is unbounded.
    pub load_timeout: Option<Duration>,
    /// Pipeline stage metrics (`requester_owner_window_wait`).
    pub stages: StageMetrics,
}

impl Default for RemoteLoaderConfig {
    /// An unnamed agent with the defaults of `AgentConfig` (30 s load timeout, staged
    /// receive) and 32 requests in flight per owner.
    fn default() -> Self {
        Self {
            self_name: String::new(),
            requests_inflight: REQUESTS_INFLIGHT,
            direct_receive: false,
            load_timeout: Some(Duration::from_millis(30_000)),
            stages: StageMetrics::default(),
        }
    }
}

/// Per-round scratch shared by the owner futures.
struct Round {
    status: Vec<PeerStatus>,
    quarantined: Vec<bool>,
}

struct Inner {
    config: RemoteLoaderConfig,
    rpc: PeerRpcClient,
    staging: StagingPool,
    windows: OwnerWindows,
}

/// Requester-side remote load engine. Cheap to clone; agent thread only.
#[derive(Clone)]
pub struct RemoteLoader(Rc<Inner>);

impl RemoteLoader {
    /// `windows` is shared by every loader of the agent (limit = `requests_inflight`).
    pub fn new(
        config: RemoteLoaderConfig,
        rpc: PeerRpcClient,
        staging: StagingPool,
        windows: OwnerWindows,
    ) -> Self {
        let mut config = config;
        config.requests_inflight = config.requests_inflight.max(1);
        Self(Rc::new(Inner {
            config,
            rpc,
            staging,
            windows,
        }))
    }

    /// Fetch all `items` from their candidate owners; one result per item in order.
    ///
    /// The caller buffers must stay valid and untouched until this future completes, and —
    /// for every [`RemoteStatus::Quarantined`] item — for the rest of the agent's life
    /// (or until the owner is known to be gone).
    pub async fn load(&self, items: Vec<RemoteLoadItem>, trace: &Context) -> Vec<RemoteLoadResult> {
        let mut load_span = child_span_plain(Detail::Batch, "remote.load", trace, None);
        let load_ctx = load_span.context();
        let mut rounds = 0i64;
        let n = items.len();
        let me = self.0.config.self_name.as_str();
        let mut next = vec![0usize; n];
        let mut owner: Vec<Option<Arc<str>>> = vec![None; n];
        let mut quarantined = vec![false; n];
        let mut unverified = vec![false; n];
        loop {
            let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for i in 0..n {
                if owner[i].is_some() || quarantined[i] {
                    continue;
                }
                let cands = &items[i].candidates;
                while let Some(c) = cands.get(next[i]) {
                    next[i] += 1;
                    if c != me {
                        groups.entry(c.as_str()).or_default().push(i);
                        break;
                    }
                }
            }
            if groups.is_empty() {
                break;
            }
            rounds += 1;
            let round = RefCell::new(Round {
                status: vec![PeerStatus::IoError; n],
                quarantined: vec![false; n],
            });
            let futs: Vec<Pin<Box<dyn Future<Output = ()> + '_>>> = groups
                .iter()
                .map(|(o, idx)| {
                    Box::pin(self.load_from_owner(o, idx, &items, &round, &load_ctx))
                        as Pin<Box<dyn Future<Output = ()> + '_>>
                })
                .collect();
            join_all(futs).await;
            let round = round.into_inner();
            for (o, idx) in &groups {
                let mut rc: Option<Arc<str>> = None;
                for &i in idx {
                    if round.quarantined[i] {
                        quarantined[i] = true;
                    }
                    match round.status[i] {
                        PeerStatus::Success => {
                            owner[i] = Some(rc.get_or_insert_with(|| Arc::from(*o)).clone())
                        }
                        PeerStatus::NotFound => {}
                        _ => unverified[i] = true,
                    }
                }
            }
        }
        load_span.set_int("rounds", rounds);
        drop(load_span);
        (0..n)
            .map(|i| {
                if let Some(o) = owner[i].take() {
                    RemoteLoadResult {
                        status: RemoteStatus::Success,
                        owner: Some(o),
                    }
                } else {
                    let status = if quarantined[i] {
                        RemoteStatus::Quarantined
                    } else if unverified[i] {
                        RemoteStatus::Error
                    } else {
                        RemoteStatus::NotFound
                    };
                    RemoteLoadResult {
                        status,
                        owner: None,
                    }
                }
            })
            .collect()
    }

    /// Greedy chunks (contiguous ranges of `idx`): a new chunk starts at the object limit or
    /// when the padded length no longer fits the slot.
    fn chunks(&self, items: &[RemoteLoadItem], idx: &[usize]) -> Vec<std::ops::Range<usize>> {
        let slot = self.0.staging.slot_bytes();
        let limit = MAX_WIRE_BATCH_OBJECTS;
        let mut out = Vec::new();
        let (mut start, mut used) = (0usize, 0u64);
        for (k, &i) in idx.iter().enumerate() {
            let p = padded(items[i].length);
            if k > start && (k - start >= limit || p > slot.saturating_sub(used)) {
                out.push(start..k);
                start = k;
                used = 0;
            }
            used = used.saturating_add(p);
        }
        if start < idx.len() {
            out.push(start..idx.len());
        }
        out
    }

    async fn load_from_owner(
        &self,
        owner: &str,
        idx: &[usize],
        items: &[RemoteLoadItem],
        round: &RefCell<Round>,
        load_ctx: &Context,
    ) {
        let owner_span = telemetry::owner_span(
            "remote.owner",
            load_ctx,
            owner,
            idx,
            |i| items[i].length,
            None,
        );
        let owner_ctx = owner_span.context();
        let chunks = self.chunks(items, idx);
        let cursor = Cell::new(0usize);
        let workers = chunks.len().min(self.0.config.requests_inflight);
        let worker = || async {
            loop {
                // Each request has its own deadline, which starts when the request does,
                // after the owner's shared window has let it go.
                let window_start = telemetry::start_timing();
                let permit = self.0.windows.acquire(owner).await;
                self.0
                    .config
                    .stages
                    .record(Stage::OwnerWindow, window_start, 0);
                let c = cursor.get();
                if c >= chunks.len() {
                    break;
                }
                cursor.set(c + 1);
                let chunk = &idx[chunks[c].clone()];
                if permit.is_err() {
                    self.set_all(round, chunk, PeerStatus::Canceled);
                    continue;
                }
                self.send_chunk(owner, chunk, items, round, &owner_ctx, window_start)
                    .await;
                drop(permit);
            }
        };
        let futs: Vec<Pin<Box<dyn Future<Output = ()> + '_>>> = (0..workers)
            .map(|_| Box::pin(worker()) as Pin<Box<dyn Future<Output = ()> + '_>>)
            .collect();
        join_all(futs).await;
    }

    fn set_all(&self, round: &RefCell<Round>, idx: &[usize], st: PeerStatus) {
        let mut r = round.borrow_mut();
        for &i in idx {
            r.status[i] = st;
        }
    }

    /// Send one chunk; a `StagingNoSpace` answer re-sends the halves one after the other.
    async fn send_chunk(
        &self,
        owner: &str,
        idx: &[usize],
        items: &[RemoteLoadItem],
        round: &RefCell<Round>,
        owner_ctx: &Context,
        window_start: Timing,
    ) {
        let mut stack = vec![idx];
        let mut window_start = window_start;
        while let Some(part) = stack.pop() {
            if self
                .send_once(owner, part, items, round, owner_ctx, window_start.take())
                .await
            {
                let (a, b) = part.split_at(part.len() / 2);
                stack.push(b);
                stack.push(a);
            }
        }
    }

    /// One request with its `remote.request` span and the per-key `key.remote` spans.
    /// Returns true if the owner said `StagingNoSpace` and `idx` has more than one item.
    async fn send_once(
        &self,
        owner: &str,
        idx: &[usize],
        items: &[RemoteLoadItem],
        round: &RefCell<Round>,
        owner_ctx: &Context,
        window_start: Timing,
    ) -> bool {
        let mut request = telemetry::owner_span(
            "remote.request",
            owner_ctx,
            owner,
            idx,
            |i| items[i].length,
            window_start,
        );
        if window_start.is_some() {
            child_span_plain(
                Detail::Chunk,
                "owner_window.wait",
                &request.context(),
                window_start,
            )
            .end();
        }
        // The request is the object's `key.remote` span's link; the spans are children of the
        // object's `key.load` span and share one start.
        let link = [request.context()];
        let start = window_start.or_else(telemetry::start_timing);
        let mut key_spans = KeySpans::default();
        key_spans.start(
            "key.remote",
            idx.len(),
            |k| items[idx[k]].key_trace,
            |_| vec![attr("owner", owner)],
            &link,
            start,
        );
        let split = self
            .send_inner(owner, idx, items, round, &mut request, &mut key_spans)
            .await;
        if split {
            request.set_bool("retry_split", true);
            key_spans.set_bool("retry_split", true);
        }
        let mut status = PeerStatus::Success;
        for (k, &i) in idx.iter().enumerate() {
            let outcome = if split {
                PeerStatus::StagingNoSpace
            } else {
                round.borrow().status[i]
            };
            if let Some(span) = key_spans.get_mut(k) {
                span.finish(outcome.text(), false);
            }
            if outcome != PeerStatus::Success {
                status = outcome;
            }
        }
        request.finish(
            status.text(),
            !split && status != PeerStatus::Success && status != PeerStatus::NotFound,
        );
        split
    }

    async fn send_inner(
        &self,
        owner: &str,
        idx: &[usize],
        items: &[RemoteLoadItem],
        round: &RefCell<Round>,
        request_span: &mut Span,
        key_spans: &mut KeySpans,
    ) -> bool {
        let s = &self.0.config;
        let deadline = s.load_timeout.map(|t| Instant::now() + t);
        let staged = !s.direct_receive;
        let mut slot: Option<Slot> = None;
        let mut objects = Vec::with_capacity(idx.len());
        if staged {
            let total: u64 = idx
                .iter()
                .fold(0u64, |t, &i| t.saturating_add(padded(items[i].length)));
            if total > self.0.staging.slot_bytes() {
                self.set_all(round, idx, PeerStatus::StagingNoSpace);
                return false;
            }
            let mut acquire = child_span(
                Detail::Chunk,
                "staging.acquire",
                &request_span.context(),
                || vec![attr("use", "RECEIVE")],
                None,
            );
            match self.0.staging.acquire(StagingUse::Receive, deadline).await {
                Ok(sl) => {
                    acquire.set_str("outcome", "ok");
                    slot = Some(sl)
                }
                Err(_) => {
                    acquire.set_str("outcome", "timeout");
                    self.set_all(round, idx, PeerStatus::Timeout);
                    return false;
                }
            }
        }
        let mut off = 0u64;
        for &i in idx {
            let it = &items[i];
            let address = match &slot {
                Some(sl) => {
                    let a = sl.data() as u64 + off;
                    off = off.saturating_add(padded(it.length));
                    a
                }
                None => it.address as u64,
            };
            objects.push(RemoteLoadObject {
                identity: it.identity.clone(),
                address,
                length: it.length,
                parent_span: it.key_trace.span_id,
            });
        }
        let remaining = deadline.map(|d| d.saturating_duration_since(Instant::now()));
        let request = RemoteLoadRequest {
            requester: s.self_name.clone(),
            objects,
            timeout: remaining.map(owner_budget),
            trace: request_span.context(),
            received: None,
        };
        let outcome = self.0.rpc.remote_load(owner, &request, remaining).await;
        match outcome.delivery {
            Delivery::NotSent => self.set_all(round, idx, PeerStatus::IoError),
            Delivery::Uncertain => {
                if let Some(sl) = slot.as_mut() {
                    sl.quarantine();
                } else {
                    let mut r = round.borrow_mut();
                    for &i in idx {
                        r.quarantined[i] = true;
                    }
                }
                self.set_all(round, idx, PeerStatus::IoError);
            }
            Delivery::Replied => {
                let reply = outcome.reply;
                if reply.status == PeerStatus::StagingNoSpace && idx.len() > 1 {
                    return true;
                }
                if reply.status != PeerStatus::Success || reply.results.len() != idx.len() {
                    self.set_all(round, idx, PeerStatus::IoError);
                    return false;
                }
                let mut r = round.borrow_mut();
                let mut off = 0usize;
                let _copy = slot.as_ref().map(|_| {
                    child_span_plain(Detail::Chunk, "staging.copy", &request_span.context(), None)
                });
                for (k, &i) in idx.iter().enumerate() {
                    let st = reply.results[k];
                    r.status[i] = st;
                    let len = items[i].length as usize;
                    if let (Some(sl), PeerStatus::Success) = (&slot, st) {
                        let _phase = child_span_plain(
                            Detail::Key,
                            "key.staging_copy",
                            &key_spans.context_of(k),
                            None,
                        );
                        // SAFETY: the slot lease is held, `off + len` lies inside it (the
                        // chunk's padded total was checked), and the item's buffer is a
                        // caller-owned region of `length` bytes that cannot overlap the pool.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                sl.data().add(off),
                                items[i].address as *mut u8,
                                len,
                            )
                        };
                    }
                    off += padded(items[i].length) as usize;
                }
            }
        }
        false
    }
}

impl RemoteLoad for RemoteLoader {
    fn load(
        &self,
        items: Vec<RemoteLoadItem>,
        trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteLoadResult>> {
        let trace = *trace;
        Box::pin(async move { RemoteLoader::load(self, items, &trace).await })
    }
}
