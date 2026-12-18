// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! One `batch_load`: local locate + read, remote loads for the rest.

use std::cell::RefCell;
use std::rc::Rc;

use super::lookup::lookup_owners;
use super::requester::api::{RemoteLoad, RemoteLoadItem, RemoteLoadResult, RemoteStatus};
use super::store::status_name;
use crate::directory::RemoteKeyLookup;
use crate::g3::local_g3::Transfer;
use crate::g3::types::{DeviceId, RegistrationToken, Status};
use crate::placement::key_span::key_span_attributes;
use crate::placement::keys::g3_key;
use crate::placement::location_hints::{hints_remote, selects_local};
use crate::telemetry::{
    self, attr, child_span, Context, Detail, KeySpans, SsdPoolingMetrics, Volume, VolumeTally,
};
use crate::tracked_g3::TrackedLocalG3;
use crate::types::{LocationHints, ObjectDescriptor, ObjectIdentity, PresenceResult, QueryStatus};

/// One object to load with the local-store registration of its buffer's region.
#[derive(Debug, Clone)]
pub struct LoadItem {
    /// The object; `buffer` must be set.
    pub object: ObjectDescriptor,
    /// Registration of the region containing the buffer.
    pub registration: RegistrationToken,
}

/// Result of a [`LoadTask`].
#[derive(Debug, Clone)]
pub struct LoadOutcome {
    /// One result per request in order.
    pub results: Vec<PresenceResult>,
    /// A peer or local native request may still write a caller buffer: quarantine the batch.
    pub unsettled: bool,
}

/// Other agents in order, without duplicates.
fn other_owners(owners: &[String], me: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for o in owners {
        if o != me && !out.contains(o) {
            out.push(o.clone());
        }
    }
    out
}

/// Runs one `batch_load`. Agent thread only.
pub struct LoadTask {
    storage: Option<TrackedLocalG3>,
    self_name: String,
    lookup: Option<Rc<dyn RemoteKeyLookup>>,
    remote: Rc<dyn RemoteLoad>,
    items: Vec<LoadItem>,
    identities: Vec<ObjectIdentity>,
    results: RefCell<Vec<PresenceResult>>,
    failed: RefCell<Vec<bool>>,
    trace: Context,
    metrics: SsdPoolingMetrics,
    /// The `key.load` span of each object, at the `key` detail.
    key_spans: KeySpans,
}

impl LoadTask {
    /// Task for `items`.
    pub fn new(
        storage: Option<TrackedLocalG3>,
        self_name: impl Into<String>,
        lookup: Option<Rc<dyn RemoteKeyLookup>>,
        remote: Rc<dyn RemoteLoad>,
        items: Vec<LoadItem>,
    ) -> Self {
        let identities: Vec<_> = items.iter().map(|r| r.object.identity()).collect();
        let n = items.len();
        Self {
            storage,
            self_name: self_name.into(),
            lookup,
            remote,
            items,
            identities,
            results: RefCell::new(vec![
                PresenceResult {
                    status: QueryStatus::NotFound,
                    owner: None
                };
                n
            ]),
            failed: RefCell::new(vec![false; n]),
            trace: Context::default(),
            metrics: SsdPoolingMetrics::default(),
            key_spans: KeySpans::default(),
        }
    }

    /// Parent context of the spans and the metrics sink; without it (a unit test) the task
    /// creates no spans.
    #[must_use]
    pub(crate) fn with_telemetry(mut self, trace: Context, metrics: SsdPoolingMetrics) -> Self {
        self.trace = trace;
        self.metrics = metrics;
        self
    }

    fn remote_eligible(&self, index: usize) -> bool {
        let hints = &self.items[index].object.location_hints;
        if hints.is_empty() {
            self.lookup.is_some()
        } else {
            hints_remote(hints, &self.self_name)
        }
    }

    /// Run the load.
    pub async fn exec(mut self) -> LoadOutcome {
        let n = self.items.len();
        let trace = self.trace;
        let mut key_spans = KeySpans::default();
        key_spans.start(
            "key.load",
            n,
            |_| trace,
            |i| key_span_attributes(&self.items[i].object),
            &[],
            None,
        );
        self.key_spans = key_spans;
        // An item without a buffer is an error, not an empty value: it is not read or fetched.
        let usable: Vec<bool> = self
            .items
            .iter()
            .map(|it| it.object.buffer.is_some())
            .collect();
        for (f, &ok) in self.failed.get_mut().iter_mut().zip(&usable) {
            *f |= !ok;
        }
        let local: Vec<usize> = (0..n)
            .filter(|&i| usable[i])
            .filter(|&i| selects_local(&self.items[i].object.location_hints, &self.self_name))
            .collect();
        let mut found = Vec::new();
        let mut devices = Vec::new();
        let mut reading = vec![false; n];
        if let Some(storage) = &self.storage {
            if !local.is_empty() {
                let keys: Vec<_> = local.iter().map(|&i| g3_key(&self.identities[i])).collect();
                let mut lookup = telemetry::index_lookup_span(&self.trace, keys.len());
                let located = storage.locate(&keys);
                lookup.set("located", || {
                    telemetry::Value::Int(located.iter().filter(|d| !d.is_empty()).count() as i64)
                });
                drop(lookup);
                for (k, &i) in local.iter().enumerate() {
                    if let Some(&device) = located.get(k).and_then(|d| d.first()) {
                        found.push(i);
                        devices.push(device);
                        reading[i] = true;
                    }
                }
            }
        }
        let remote: Vec<usize> = (0..n)
            .filter(|&i| usable[i] && !reading[i] && self.remote_eligible(i))
            .collect();
        if self.lookup.is_none() {
            let unlocated = (0..n)
                .filter(|&i| usable[i] && !reading[i])
                .filter(|&i| self.items[i].object.location_hints.is_empty())
                .count();
            if unlocated > 0 {
                // NOT_FOUND, not an error: without a key lookup only the local disks are asked.
                tracing::debug!(
                    unlocated,
                    "objects without location hints are not on the local disks and no key_lookup_method is configured; peers are not asked"
                );
            }
        }
        let mut unsettled = match (found.is_empty(), remote.is_empty()) {
            (false, false) => {
                let ((), remote) =
                    tokio::join!(self.read_local(&found, &devices), self.load_remote(remote));
                remote
            }
            (false, true) => {
                self.read_local(&found, &devices).await;
                false
            }
            (true, false) => self.load_remote(remote).await,
            (true, true) => false,
        };
        let fallback: Vec<usize> = found
            .iter()
            .copied()
            .filter(|&i| {
                self.results.borrow()[i].status != QueryStatus::Success && self.remote_eligible(i)
            })
            .collect();
        if !fallback.is_empty() {
            unsettled = self.load_remote(fallback).await || unsettled;
        }
        let failed = self.failed.take();
        let mut results = self.results.take();
        for (r, f) in results.iter_mut().zip(failed) {
            if r.status != QueryStatus::Success && f {
                *r = PresenceResult::default();
            }
        }
        self.end_key_spans(&results);
        self.count_loaded(&results);
        LoadOutcome { results, unsettled }
    }

    fn end_key_spans(&mut self, results: &[PresenceResult]) {
        for (i, r) in results.iter().enumerate().take(self.key_spans.len()) {
            let delivered = r.status == QueryStatus::Success;
            let source = if !delivered {
                "none"
            } else if r.owner.as_deref() == Some(self.self_name.as_str()) {
                "local"
            } else {
                "remote"
            };
            if let Some(span) = self.key_spans.get_mut(i) {
                span.set_str("source", source);
                span.finish(status_name(r.status), r.status == QueryStatus::Error);
            }
        }
    }

    /// Delivered objects only, by the length of the value (the buffer is exactly that long).
    fn count_loaded(&self, results: &[PresenceResult]) {
        let mut tally = VolumeTally::new(&self.metrics, Volume::LoadLocal, Volume::LoadRemote);
        if !tally.active() {
            return;
        }
        for (i, r) in results.iter().enumerate() {
            if r.status != QueryStatus::Success {
                continue;
            }
            let length = self.items[i].object.buffer.map_or(0, |b| b.length);
            match r.owner.as_deref() {
                Some(owner) if owner != self.self_name => tally.add_peer(owner, length),
                _ => tally.add_local(length),
            }
        }
        tally.flush();
    }

    async fn read_local(&self, indices: &[usize], devices: &[DeviceId]) {
        let Some(storage) = &self.storage else {
            return;
        };
        let read = child_span(
            Detail::Chunk,
            "local.read",
            &self.trace,
            || {
                vec![
                    attr("items", indices.len()),
                    attr(
                        "bytes",
                        telemetry::sum_bytes(indices.iter().copied(), |i| {
                            self.items[i].object.buffer.map_or(0, |b| b.length)
                        }),
                    ),
                ]
            },
            None,
        );
        let read_ctx = read.context();
        let transfers: Vec<Transfer> = indices
            .iter()
            .zip(devices)
            .map(|(&i, &device)| {
                let r = &self.items[i];
                // Items without a buffer were left out in `exec`.
                let b = r.object.buffer.unwrap_or_default();
                Transfer {
                    identity: g3_key(&self.identities[i]),
                    device_id: device,
                    registration: r.registration,
                    address: b.address as usize,
                    logical_bytes: b.length,
                    trace: read_ctx,
                    key_trace: self.key_spans.context_of(i),
                    key_span: "",
                }
            })
            .collect();
        let loaded = storage.load(transfers).await;
        drop(read);
        // A read succeeds only if the batch is Success (every item Success) and answers every
        // item; otherwise every item of it fails (a remote owner may still deliver).
        let valid = loaded.status == Status::Success && loaded.items.len() == indices.len();
        if !valid {
            tracing::warn!(
                "local read failed: batch status {:?}, {} results for {} items",
                loaded.status,
                loaded.items.len(),
                indices.len()
            );
        }
        let mut results = self.results.borrow_mut();
        let mut failed = self.failed.borrow_mut();
        for &i in indices {
            if valid {
                results[i] = PresenceResult {
                    status: QueryStatus::Success,
                    owner: Some(self.self_name.clone()),
                };
            } else {
                failed[i] = true;
            }
        }
    }

    /// Returns whether a peer may still write a buffer.
    async fn load_remote(&self, pending: Vec<usize>) -> bool {
        let candidates = self.remote_candidates(&pending).await;
        let mut items = Vec::new();
        let mut positions = Vec::new();
        for (k, cands) in candidates.into_iter().enumerate() {
            if cands.is_empty() {
                continue; // No other owner holds it, or the lookup failed (already recorded).
            }
            let i = pending[k];
            // Items without a buffer were left out in `exec`.
            let b = self.items[i].object.buffer.unwrap_or_default();
            items.push(RemoteLoadItem {
                identity: self.identities[i].clone(),
                address: b.address as usize,
                length: b.length,
                candidates: cands,
                key_trace: self.key_spans.context_of(i),
            });
            positions.push(i);
        }
        if items.is_empty() {
            return false;
        }
        let outcome: Vec<RemoteLoadResult> = self.remote.load(items, &self.trace).await;
        let mut unsettled = false;
        let mut results = self.results.borrow_mut();
        let mut failed = self.failed.borrow_mut();
        for (&i, r) in positions.iter().zip(outcome) {
            match r.status {
                RemoteStatus::Success => {
                    results[i] = PresenceResult {
                        status: QueryStatus::Success,
                        owner: r.owner.map(|o| o.to_string()),
                    }
                }
                RemoteStatus::Error
                | RemoteStatus::FragmentationFull
                | RemoteStatus::CapacityFull => failed[i] = true,
                RemoteStatus::Quarantined => {
                    failed[i] = true;
                    unsettled = true;
                }
                RemoteStatus::NotFound => {}
            }
        }
        unsettled
    }

    async fn remote_candidates(&self, pending: &[usize]) -> Vec<Vec<String>> {
        let unhinted: Vec<ObjectIdentity> = pending
            .iter()
            .filter(|&&i| self.items[i].object.location_hints.is_empty())
            .map(|&i| self.identities[i].clone())
            .collect();
        let mut owners = LocationHints::new();
        let mut lookup_failed = false;
        if !unhinted.is_empty() {
            tokio::task::yield_now().await;
            match &self.lookup {
                Some(lookup) => {
                    match lookup_owners(
                        &self.trace,
                        &self.metrics,
                        lookup.as_ref(),
                        unhinted,
                        false,
                    )
                    .await
                    {
                        Ok(o) => owners = o,
                        Err(e) => {
                            tracing::warn!("key lookup failed: {e}");
                            lookup_failed = true;
                        }
                    }
                }
                // Not reached: without a lookup an unhinted item is not remote-eligible.
                None => lookup_failed = true,
            }
        }
        pending
            .iter()
            .map(|&i| {
                let hints = &self.items[i].object.location_hints;
                if !hints.is_empty() {
                    return other_owners(hints, &self.self_name);
                }
                if lookup_failed {
                    self.failed.borrow_mut()[i] = true;
                    return Vec::new();
                }
                owners
                    .get(&self.identities[i])
                    .map_or_else(Vec::new, |o| other_owners(o, &self.self_name))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures_core::future::LocalBoxFuture;

    use super::*;
    use crate::types::BufferDescriptor;

    fn names(n: &[&str]) -> Vec<String> {
        n.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn other_owners_drops_this_agent_and_duplicates_in_order() {
        assert_eq!(
            other_owners(&names(&["b", "me", "a", "b", "a"]), "me"),
            names(&["b", "a"])
        );
        assert!(other_owners(&names(&["me"]), "me").is_empty());
    }

    /// Delivers everything from its first candidate except the key `bad`; records the items.
    #[derive(Default)]
    struct ScriptedLoad {
        seen: RefCell<Vec<RemoteLoadItem>>,
    }

    impl RemoteLoad for ScriptedLoad {
        fn load(
            &self,
            items: Vec<RemoteLoadItem>,
            _trace: &Context,
        ) -> LocalBoxFuture<'_, Vec<RemoteLoadResult>> {
            Box::pin(async move {
                let results = items
                    .iter()
                    .map(|it| {
                        if it.identity.1 == b"bad" {
                            RemoteLoadResult {
                                status: RemoteStatus::NotFound,
                                owner: None,
                            }
                        } else {
                            RemoteLoadResult {
                                status: RemoteStatus::Success,
                                owner: Some(Arc::from(it.candidates[0].as_str())),
                            }
                        }
                    })
                    .collect();
                self.seen.borrow_mut().extend(items);
                results
            })
        }
    }

    fn item(key: &str, hints: &[&str], buffer: bool) -> LoadItem {
        LoadItem {
            object: ObjectDescriptor {
                key: key.as_bytes().to_vec(),
                namespace: "ns".to_owned(),
                buffer: buffer.then_some(BufferDescriptor {
                    address: 4096,
                    length: 100,
                    device_id: 0,
                    numa_node: None,
                }),
                location_hints: names(hints),
            },
            registration: RegistrationToken::default(),
        }
    }

    fn run(remote: &Rc<ScriptedLoad>, items: Vec<LoadItem>) -> LoadOutcome {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let task = LoadTask::new(None, "me", None, remote.clone(), items);
        rt.block_on(task.exec())
    }

    fn delivered(owner: &str) -> PresenceResult {
        PresenceResult {
            status: QueryStatus::Success,
            owner: Some(owner.to_owned()),
        }
    }

    fn missing() -> PresenceResult {
        PresenceResult {
            status: QueryStatus::NotFound,
            owner: None,
        }
    }

    #[test]
    fn hinted_items_go_to_the_other_owners_in_order() {
        let remote = Rc::new(ScriptedLoad::default());
        let out = run(
            &remote,
            vec![
                item("a", &["me", "p1", "p2"], true),
                item("bad", &["p1"], true),
                item("c", &["me"], true), // local only, but there are no disks
                item("d", &[], true),     // no hints and no lookup: nothing to ask
            ],
        );
        assert_eq!(
            out.results,
            vec![delivered("p1"), missing(), missing(), missing()]
        );
        assert!(!out.unsettled);
        let seen = remote.seen.borrow();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].candidates, names(&["p1", "p2"]));
    }

    #[test]
    fn an_item_without_a_buffer_is_an_error_and_not_fetched() {
        let remote = Rc::new(ScriptedLoad::default());
        let out = run(
            &remote,
            vec![item("a", &["p1"], false), item("b", &["p1"], true)],
        );
        assert_eq!(
            out.results,
            vec![PresenceResult::default(), delivered("p1")]
        );
        let seen = remote.seen.borrow();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].identity.1, b"b".to_vec());
    }
}
