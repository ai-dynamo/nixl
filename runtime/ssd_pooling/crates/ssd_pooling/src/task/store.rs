// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! One `batch_store`: split into local and remote parts by the node selector.

use std::rc::Rc;

use super::local_storer::{LocalStorer, StoreItem};
use super::requester::api::{RemoteStatus, RemoteStore, RemoteStoreItem, RemoteStoreResult};
use crate::placement::key_span::key_span_attributes;
use crate::placement::node_selector::NodeSelector;
use crate::telemetry::{Context, KeySpans, SsdPoolingMetrics, Volume, VolumeTally};
use crate::types::{PresenceResult, QueryStatus};

/// Presence result of a remote item. A store never yields `NotFound`; the arm only keeps the
/// mapping total.
fn presence_of(r: RemoteStoreResult) -> PresenceResult {
    match r.status {
        RemoteStatus::Success => PresenceResult {
            status: QueryStatus::Success,
            owner: r.owner.map(|o| o.to_string()),
        },
        RemoteStatus::NotFound => PresenceResult {
            status: QueryStatus::NotFound,
            owner: None,
        },
        RemoteStatus::Error | RemoteStatus::Quarantined => PresenceResult::default(),
        RemoteStatus::FragmentationFull => PresenceResult {
            status: QueryStatus::FragmentationFull,
            owner: None,
        },
        RemoteStatus::CapacityFull => PresenceResult {
            status: QueryStatus::CapacityFull,
            owner: None,
        },
    }
}

/// Count the stored objects that succeeded, by the length of the value.
pub(super) fn status_name(status: QueryStatus) -> &'static str {
    match status {
        QueryStatus::Success => "SUCCESS",
        QueryStatus::NotFound => "NOT_FOUND",
        QueryStatus::Error => "ERROR",
        QueryStatus::FragmentationFull => "FRAGMENTATION_FULL",
        QueryStatus::CapacityFull => "CAPACITY_FULL",
    }
}

fn count_stored(
    metrics: &SsdPoolingMetrics,
    results: &[PresenceResult],
    local: &[bool],
    lengths: &[u64],
) {
    let mut tally = VolumeTally::new(metrics, Volume::StoreLocal, Volume::StoreRemote);
    for (i, r) in results.iter().enumerate() {
        if !tally.active() {
            return;
        }
        if r.status != QueryStatus::Success {
            continue;
        }
        if local[i] {
            tally.add_local(lengths[i]);
        } else {
            tally.add_peer(r.owner.as_deref().unwrap_or(""), lengths[i]);
        }
    }
    tally.flush();
}

/// `StoreTask` — one `batch_store`: split into local and remote parts by the node selector.
/// Agent thread only.
pub struct StoreTask {
    local: Rc<LocalStorer>,
    selector: Rc<dyn NodeSelector>,
    remote: Rc<dyn RemoteStore>,
    requests: Vec<StoreItem>,
    trace: Context,
    metrics: SsdPoolingMetrics,
}

impl StoreTask {
    /// Task for `requests`.
    pub fn new(
        local: Rc<LocalStorer>,
        selector: Rc<dyn NodeSelector>,
        remote: Rc<dyn RemoteStore>,
        requests: Vec<StoreItem>,
    ) -> Self {
        Self {
            local,
            selector,
            remote,
            requests,
            trace: Context::default(),
            metrics: SsdPoolingMetrics::default(),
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

    /// Run; one result per request in order.
    pub async fn exec(self) -> Vec<PresenceResult> {
        let n = self.requests.len();
        let trace = self.trace;
        let mut key_spans = KeySpans::default();
        key_spans.start(
            "key.store",
            n,
            |_| trace,
            |i| key_span_attributes(&self.requests[i].object),
            &[],
            None,
        );
        // Only for the key spans and the volume counters; nothing is built while both are off.
        let observed = self.metrics.active() || !key_spans.is_empty();
        let mut is_local = if observed { vec![false; n] } else { Vec::new() };
        let mut lengths: Vec<u64> = Vec::new();
        let mut results = vec![PresenceResult::default(); n];
        let mut local_positions = Vec::new();
        let mut remote_positions = Vec::new();
        let mut local = Vec::new();
        let mut remote = Vec::new();
        for (i, mut req) in self.requests.into_iter().enumerate() {
            let buffer = req.object.buffer;
            if observed {
                lengths.push(buffer.map_or(0, |b| b.length));
            }
            // No source buffer: an error (the default result), nothing is sent.
            let Some(b) = buffer else { continue };
            match self.selector.select(&req.object.location_hints) {
                None => {
                    local_positions.push(i);
                    req.trace = trace;
                    if observed {
                        is_local[i] = true;
                        req.key_trace = key_spans.context_of(i);
                    }
                    local.push(req);
                }
                Some(owner) => {
                    remote_positions.push(i);
                    remote.push(RemoteStoreItem {
                        identity: req.object.identity(),
                        address: b.address as usize,
                        length: b.length,
                        owner,
                        key_trace: key_spans.context_of(i),
                    });
                }
            }
        }
        let store_local = async {
            if local.is_empty() {
                Vec::new()
            } else {
                self.local.store(local).await
            }
        };
        let store_remote = async {
            if remote.is_empty() {
                Vec::new()
            } else {
                self.remote.store(remote, &trace).await
            }
        };
        let (l, r) = tokio::join!(store_local, store_remote);
        for (pos, res) in local_positions.into_iter().zip(l) {
            results[pos] = res;
        }
        for (pos, res) in remote_positions.into_iter().zip(r) {
            results[pos] = presence_of(res);
        }
        if observed {
            for i in 0..key_spans.len() {
                let status = results[i].status;
                if let Some(span) = key_spans.get_mut(i) {
                    span.set_str("source", if is_local[i] { "local" } else { "remote" });
                    span.finish(
                        status_name(status),
                        matches!(
                            status,
                            QueryStatus::Error
                                | QueryStatus::FragmentationFull
                                | QueryStatus::CapacityFull
                        ),
                    );
                }
            }
            count_stored(&self.metrics, &results, &is_local, &lengths);
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use futures_core::future::LocalBoxFuture;

    use super::*;
    use crate::placement::store_placement::StorePlacement;
    use crate::tracked_g3::make_disk_reclaimer;
    use crate::types::{BufferDescriptor, EvictionConfig, ObjectDescriptor};

    /// A hint other than this agent selects that agent; no hint stores locally.
    struct FirstHint;

    impl NodeSelector for FirstHint {
        fn select(&self, hints: &[String]) -> Option<String> {
            hints.first().filter(|h| *h != "me").cloned()
        }
    }

    /// Stores everything on its owner except the key `bad`; records the items it was given.
    #[derive(Default)]
    struct ScriptedStore {
        seen: RefCell<Vec<RemoteStoreItem>>,
    }

    impl RemoteStore for ScriptedStore {
        fn store(
            &self,
            items: Vec<RemoteStoreItem>,
            _trace: &Context,
        ) -> LocalBoxFuture<'_, Vec<RemoteStoreResult>> {
            Box::pin(async move {
                let results = items
                    .iter()
                    .map(|it| {
                        if it.identity.1 == b"bad" {
                            RemoteStoreResult {
                                status: RemoteStatus::Error,
                                owner: None,
                            }
                        } else {
                            RemoteStoreResult {
                                status: RemoteStatus::Success,
                                owner: Some(Arc::from(it.owner.as_str())),
                            }
                        }
                    })
                    .collect();
                self.seen.borrow_mut().extend(items);
                results
            })
        }
    }

    fn item(key: &str, hint: Option<&str>, buffer: bool) -> StoreItem {
        StoreItem {
            object: ObjectDescriptor {
                key: key.as_bytes().to_vec(),
                namespace: "ns".to_owned(),
                buffer: buffer.then_some(BufferDescriptor {
                    address: 4096,
                    length: 100,
                    device_id: 0,
                    numa_node: None,
                }),
                location_hints: hint.map(str::to_owned).into_iter().collect(),
            },
            ..Default::default()
        }
    }

    /// A storer without disks: every local store fails.
    fn diskless_storer() -> Rc<LocalStorer> {
        let reclaimer = make_disk_reclaimer(None, Vec::new(), EvictionConfig::default(), None);
        Rc::new(LocalStorer::new(
            None,
            "me",
            StorePlacement::new(Vec::new()),
            reclaimer,
            None,
        ))
    }

    fn run(remote: &Rc<ScriptedStore>, items: Vec<StoreItem>) -> Vec<PresenceResult> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let task = StoreTask::new(diskless_storer(), Rc::new(FirstHint), remote.clone(), items);
        rt.block_on(task.exec())
    }

    fn succeeded(owner: &str) -> PresenceResult {
        PresenceResult {
            status: QueryStatus::Success,
            owner: Some(owner.to_owned()),
        }
    }

    #[test]
    fn routes_by_the_selector_and_keeps_the_order() {
        let remote = Rc::new(ScriptedStore::default());
        let got = run(
            &remote,
            vec![
                item("a", Some("peer1"), true),
                item("b", None, true), // local, but the storer has no disks
                item("c", Some("peer2"), true),
                item("bad", Some("peer1"), true),
            ],
        );
        assert_eq!(
            got,
            vec![
                succeeded("peer1"),
                PresenceResult::default(),
                succeeded("peer2"),
                PresenceResult::default(),
            ]
        );
        let seen = remote.seen.borrow();
        let sent: Vec<_> = seen
            .iter()
            .map(|i| (i.identity.1.clone(), i.owner.as_str()))
            .collect();
        assert_eq!(
            sent,
            vec![
                (b"a".to_vec(), "peer1"),
                (b"c".to_vec(), "peer2"),
                (b"bad".to_vec(), "peer1")
            ]
        );
    }

    #[test]
    fn an_item_without_a_buffer_is_an_error_and_not_sent() {
        let remote = Rc::new(ScriptedStore::default());
        let got = run(
            &remote,
            vec![
                item("a", Some("peer1"), false),
                item("b", Some("peer1"), true),
            ],
        );
        assert_eq!(got, vec![PresenceResult::default(), succeeded("peer1")]);
        let seen = remote.seen.borrow();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].identity.1, b"b".to_vec());
    }

    #[test]
    fn remote_results_map_to_presence() {
        let ok = RemoteStoreResult {
            status: RemoteStatus::Success,
            owner: Some(Arc::from("peer")),
        };
        assert_eq!(presence_of(ok), succeeded("peer"));
        for status in [RemoteStatus::Error, RemoteStatus::Quarantined] {
            let r = RemoteStoreResult {
                status,
                owner: None,
            };
            assert_eq!(presence_of(r), PresenceResult::default());
        }
    }
}
