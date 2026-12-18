// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Requester side of remote stores.
//!
//! Items are grouped per owner (owners concurrent); the chunks of one owner are sent one after
//! the other. The owner READs the values straight from the caller buffers (registered with UCX),
//! so the requester needs neither a staging slot nor an owner window. A request without reply
//! is `Error`, but the owner may still read the sources until the request deadline, so
//! [`RemoteStorer::store`] returns such an item only once that deadline has passed (see
//! `uncertain_hold_until`); only then may the caller reuse the sources.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

use super::api::{RemoteStatus, RemoteStore, RemoteStoreItem, RemoteStoreResult};
use crate::peer::protocol::DEFAULT_STORE_TIMEOUT;
use crate::peer::protocol::{owner_budget, Delivery, PeerStatus, MAX_WIRE_BATCH_OBJECTS};
use crate::peer::protocol::{RemoteStoreObject, RemoteStoreRequest};
use crate::peer::rpc_client::PeerRpcClient;
use crate::staging::pool::padded;
use crate::telemetry::{self, attr, child_span, Context, Detail, KeySpans};
use futures_core::future::LocalBoxFuture;
use futures_util::future::join_all;

/// Configuration of the requester side of stores.
#[derive(Clone, Debug)]
pub struct RemoteStorerConfig {
    /// This agent's name.
    pub self_name: String,
    /// Staging slot size of this agent (chunks are packed to fit an owner slot of this size).
    pub slot_bytes: u64,
    /// Bound of one request (the owner gets a third); `None` is unbounded.
    pub store_timeout: Option<Duration>,
}

impl Default for RemoteStorerConfig {
    /// An unnamed agent with the defaults of `AgentConfig` (32 MiB slots, 300 s store
    /// timeout).
    fn default() -> Self {
        Self {
            self_name: String::new(),
            slot_bytes: 33_554_432,
            store_timeout: Some(DEFAULT_STORE_TIMEOUT),
        }
    }
}

/// When the caller may reuse the sources of a request that got no reply.
///
/// The owner READs the values from the caller buffers and commits only what it read within
/// its budget, which ends before `started + timeout` (it is a third of the requester's
/// time). A request without a reply (timeout, peer gone, closing owner that still drains
/// its tasks) may therefore still be read until that deadline: handing the buffers back
/// earlier lets the owner commit whatever the next user of the buffer wrote. An unbounded
/// store timeout is held for [`DEFAULT_STORE_TIMEOUT`].
fn uncertain_hold_until(started: Instant, timeout: Option<Duration>) -> Instant {
    started + timeout.unwrap_or(DEFAULT_STORE_TIMEOUT)
}

/// Requester-side remote store engine. Cheap to clone; agent thread only.
#[derive(Clone)]
pub struct RemoteStorer(Rc<Inner>);

struct Inner {
    config: RemoteStorerConfig,
    rpc: PeerRpcClient,
}

impl RemoteStorer {
    /// Build the storer.
    pub fn new(config: RemoteStorerConfig, rpc: PeerRpcClient) -> Self {
        Self(Rc::new(Inner { config, rpc }))
    }

    /// Store all `items` on their owners; one result per item in order.
    pub async fn store(
        &self,
        items: Vec<RemoteStoreItem>,
        parent: &Context,
    ) -> Vec<RemoteStoreResult> {
        let n = items.len();
        let store_span = child_span(
            Detail::Batch,
            "remote.store",
            parent,
            || vec![attr("objects", n)],
            None,
        );
        let trace = store_span.context();
        let mut groups: std::collections::BTreeMap<&str, Vec<usize>> = Default::default();
        for (i, it) in items.iter().enumerate() {
            groups.entry(it.owner.as_str()).or_default().push(i);
        }
        let status = std::cell::RefCell::new(vec![PeerStatus::IoError; n]);
        let futs: Vec<Pin<Box<dyn Future<Output = ()> + '_>>> = groups
            .iter()
            .map(|(o, idx)| {
                Box::pin(self.store_owner(o, idx, &items, &status, &trace))
                    as Pin<Box<dyn Future<Output = ()> + '_>>
            })
            .collect();
        join_all(futs).await;
        let status = status.into_inner();
        let mut owners: std::collections::HashMap<&str, Arc<str>> = Default::default();
        items
            .iter()
            .zip(status)
            .map(|(it, st)| {
                if st == PeerStatus::Success {
                    let o = owners
                        .entry(it.owner.as_str())
                        .or_insert_with(|| Arc::from(it.owner.as_str()))
                        .clone();
                    RemoteStoreResult {
                        status: RemoteStatus::Success,
                        owner: Some(o),
                    }
                } else {
                    RemoteStoreResult {
                        status: match st {
                            PeerStatus::FragmentationFull => RemoteStatus::FragmentationFull,
                            PeerStatus::CapacityFull => RemoteStatus::CapacityFull,
                            _ => RemoteStatus::Error,
                        },
                        owner: None,
                    }
                }
            })
            .collect()
    }

    async fn store_owner(
        &self,
        owner: &str,
        idx: &[usize],
        items: &[RemoteStoreItem],
        status: &std::cell::RefCell<Vec<PeerStatus>>,
        run_trace: &Context,
    ) {
        let s = &self.0.config;
        let owner_span = telemetry::owner_span(
            "remote.owner",
            run_trace,
            owner,
            idx,
            |i| items[i].length,
            None,
        );
        let owner_trace = owner_span.context();
        let mut stack: Vec<&[usize]> = Vec::new();
        // The latest time at which an owner may still read the sources of a lost request.
        let mut hold: Option<Instant> = None;
        // Greedy chunks, pushed so that they are popped in order.
        let mut chunks = Vec::new();
        let (mut start, mut used) = (0usize, 0u64);
        for (k, &i) in idx.iter().enumerate() {
            let p = padded(items[i].length);
            if k > start
                && (k - start >= MAX_WIRE_BATCH_OBJECTS || p > s.slot_bytes.saturating_sub(used))
            {
                chunks.push(&idx[start..k]);
                start = k;
                used = 0;
            }
            used = used.saturating_add(p);
        }
        if start < idx.len() {
            chunks.push(&idx[start..]);
        }
        stack.extend(chunks.into_iter().rev());
        while let Some(part) = stack.pop() {
            let mut span = telemetry::owner_span(
                "remote.request",
                &owner_trace,
                owner,
                part,
                |i| items[i].length,
                None,
            );
            let request = RemoteStoreRequest {
                requester: s.self_name.clone(),
                objects: part
                    .iter()
                    .map(|&i| RemoteStoreObject {
                        identity: items[i].identity.clone(),
                        address: items[i].address as u64,
                        length: items[i].length,
                        parent_span: items[i].key_trace.span_id,
                    })
                    .collect(),
                timeout: s.store_timeout.map(owner_budget),
                trace: span.context(),
                received: None,
            };
            let link = [span.context()];
            let mut key_spans = KeySpans::default();
            key_spans.start(
                "key.remote",
                part.len(),
                |k| items[part[k]].key_trace,
                |_| vec![attr("owner", owner)],
                &link,
                None,
            );
            let started = Instant::now();
            let outcome = self
                .0
                .rpc
                .remote_store(owner, &request, s.store_timeout)
                .await;
            let replied = outcome.delivery == Delivery::Replied;
            for k in 0..key_spans.len() {
                let text = match outcome.reply.results.get(k) {
                    Some(r) if replied => r.text(),
                    _ => "no_reply",
                };
                if let Some(sp) = key_spans.get_mut(k) {
                    let failed = !replied
                        || outcome.reply.status != PeerStatus::Success
                        || outcome
                            .reply
                            .results
                            .get(k)
                            .is_none_or(|s| *s != PeerStatus::Success);
                    sp.finish(text, failed);
                }
            }
            span.set_str(
                "status",
                if replied {
                    outcome.reply.status.text()
                } else {
                    "no_reply"
                },
            );
            if !replied {
                span.set_error("no_reply");
            } else if outcome.reply.status == PeerStatus::StagingNoSpace && part.len() > 1 {
                span.set_bool("retry_split", true);
            }
            drop(span);
            let mut st = status.borrow_mut();
            let set = |st: &mut Vec<PeerStatus>, v: PeerStatus| {
                for &i in part {
                    st[i] = v;
                }
            };
            if outcome.delivery != Delivery::Replied {
                set(&mut st, PeerStatus::IoError);
                if outcome.delivery == Delivery::Uncertain {
                    let until = uncertain_hold_until(started, s.store_timeout);
                    hold = Some(hold.map_or(until, |h| h.max(until)));
                }
                continue;
            }
            let reply = outcome.reply;
            if reply.status == PeerStatus::StagingNoSpace && part.len() > 1 {
                let (a, b) = part.split_at(part.len() / 2);
                stack.push(b);
                stack.push(a);
            } else if reply.status != PeerStatus::Success || reply.results.len() != part.len() {
                set(&mut st, PeerStatus::IoError);
            } else {
                for (k, &i) in part.iter().enumerate() {
                    st[i] = reply.results[k];
                }
            }
        }
        if let Some(until) = hold {
            tokio::time::sleep_until(until).await;
        }
    }
}

impl RemoteStore for RemoteStorer {
    fn store(
        &self,
        items: Vec<RemoteStoreItem>,
        trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteStoreResult>> {
        let trace = *trace;
        Box::pin(async move { RemoteStorer::store(self, items, &trace).await })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lost_request_holds_sources_until_the_deadline() {
        let started = Instant::now();
        let until = uncertain_hold_until(started, Some(Duration::from_secs(6)));
        assert_eq!(until - started, Duration::from_secs(6));
        // The owner's budget (a third) ends well before the hold.
        assert!(started + owner_budget(Duration::from_secs(6)) < until);
        assert_eq!(
            uncertain_hold_until(started, None) - started,
            DEFAULT_STORE_TIMEOUT
        );
    }
}
