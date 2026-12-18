// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Presence check of a batch: local disks, the key lookup, hinted peers.

use std::collections::BTreeMap;
use std::rc::Rc;

use super::exists_local::exists_local;
use super::lookup::lookup_owners;
use crate::directory::RemoteKeyLookup;
use crate::peer::control::RequestError;
use crate::peer::rpc_client::PeerRpcClient;
use crate::placement::location_hints::{contains, hints_remote, selects_local};
use crate::telemetry::{self, Context, SsdPoolingMetrics};
use crate::tracked_g3::TrackedLocalG3;
use crate::types::{ObjectDescriptor, ObjectIdentity, PresenceResult, QueryStatus};
use futures_util::future::join_all;

type ExistsReply = Result<Vec<QueryStatus>, RequestError>;

fn not_found() -> PresenceResult {
    PresenceResult {
        status: QueryStatus::NotFound,
        owner: None,
    }
}

fn resolve_from_lookup(hints: &[String], owners: &[String], me: &str) -> PresenceResult {
    if hints.is_empty() {
        return match owners.first() {
            None => not_found(),
            Some(first) => PresenceResult {
                status: QueryStatus::Success,
                owner: Some(if contains(owners, me) { me } else { first }.to_owned()),
            },
        };
    }
    for hint in hints {
        if hint != me && contains(owners, hint) {
            return PresenceResult {
                status: QueryStatus::Success,
                owner: Some(hint.clone()),
            };
        }
    }
    not_found()
}

/// One `batch_exists`. Agent thread only.
pub(crate) struct ExistsTask {
    storage: Option<TrackedLocalG3>,
    my_name: String,
    rpc: PeerRpcClient,
    lookup: Option<Rc<dyn RemoteKeyLookup>>,
    objects: Vec<ObjectDescriptor>,
    results: Vec<(ObjectIdentity, PresenceResult)>,
    trace: Context,
    metrics: SsdPoolingMetrics,
}

impl ExistsTask {
    /// Task for `objects`.
    pub(crate) fn new(
        storage: Option<TrackedLocalG3>,
        my_name: impl Into<String>,
        rpc: PeerRpcClient,
        lookup: Option<Rc<dyn RemoteKeyLookup>>,
        objects: Vec<ObjectDescriptor>,
    ) -> Self {
        Self {
            storage,
            my_name: my_name.into(),
            rpc,
            lookup,
            objects,
            results: Vec::new(),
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

    /// Run the check; one result per object in order. Never completes inline.
    pub(crate) async fn exec(mut self) -> Vec<(ObjectIdentity, PresenceResult)> {
        tokio::task::yield_now().await;
        let pending = self.check_local();
        if !pending.is_empty() {
            if self.lookup.is_some() {
                self.resolve_with_lookup(&pending).await;
            } else {
                self.check_hinted_peers(&pending).await;
            }
        }
        self.results
    }

    fn check_local(&mut self) -> Vec<usize> {
        let mut local = Vec::new();
        let mut local_indices = Vec::new();
        let mut remote = Vec::new();
        for object in &self.objects {
            let identity = object.identity();
            let hints = &object.location_hints;
            if selects_local(hints, &self.my_name) {
                local_indices.push(self.results.len());
                local.push(identity.clone());
            }
            remote.push(hints.is_empty() || hints_remote(hints, &self.my_name));
            self.results.push((identity, not_found()));
        }
        let mut lookup_span = telemetry::index_lookup_span(&self.trace, local.len());
        let statuses = exists_local(self.storage.as_ref(), &local);
        lookup_span.set("located", || {
            telemetry::Value::Int(
                statuses
                    .iter()
                    .filter(|&&s| s == QueryStatus::Success)
                    .count() as i64,
            )
        });
        for (i, s) in local_indices.iter().zip(statuses) {
            if s == QueryStatus::Success {
                self.results[*i].1 = PresenceResult {
                    status: QueryStatus::Success,
                    owner: Some(self.my_name.clone()),
                };
            }
        }
        (0..self.results.len())
            .filter(|&i| remote[i] && self.results[i].1.status != QueryStatus::Success)
            .collect()
    }

    async fn resolve_with_lookup(&mut self, pending: &[usize]) {
        let Some(lookup) = self.lookup.clone() else {
            return;
        };
        let ids: Vec<ObjectIdentity> = pending.iter().map(|&i| self.results[i].0.clone()).collect();
        let owners =
            match lookup_owners(&self.trace, &self.metrics, lookup.as_ref(), ids, false).await {
                Ok(o) => o,
                Err(e) => {
                    tracing::warn!("key lookup failed: {e}");
                    for &i in pending {
                        self.results[i].1 = PresenceResult::default();
                    }
                    return;
                }
            };
        let none: Vec<String> = Vec::new();
        for &i in pending {
            let found = owners.get(&self.results[i].0).unwrap_or(&none);
            self.results[i].1 =
                resolve_from_lookup(&self.objects[i].location_hints, found, &self.my_name);
        }
    }

    async fn check_hinted_peers(&mut self, pending: &[usize]) {
        let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for &i in pending {
            for hint in &self.objects[i].location_hints {
                if *hint == self.my_name {
                    continue; // The local check already answered this hint.
                }
                let g = groups.entry(hint.as_str()).or_default();
                if g.last() != Some(&i) {
                    g.push(i);
                }
            }
        }
        if groups.is_empty() {
            return;
        }
        let rpc = &self.rpc;
        let trace = self.trace;
        let results = &self.results;
        let checks: Vec<_> = groups
            .iter()
            .map(|(peer, indices)| {
                let ids: Vec<ObjectIdentity> =
                    indices.iter().map(|&i| results[i].0.clone()).collect();
                let peer = *peer;
                Box::pin(async move { rpc.exists(peer, &ids, &trace).await })
                    as std::pin::Pin<Box<dyn std::future::Future<Output = ExistsReply> + '_>>
            })
            .collect();
        let replies = join_all(checks).await;
        let mut answers: BTreeMap<(&str, usize), QueryStatus> = BTreeMap::new();
        for ((peer, indices), reply) in groups.iter().zip(&replies) {
            let valid = reply.as_ref().ok().filter(|r| r.len() == indices.len());
            for (k, &i) in indices.iter().enumerate() {
                answers.insert((peer, i), valid.map_or(QueryStatus::Error, |r| r[k]));
            }
        }
        let mut updates = Vec::new();
        for &i in pending {
            let mut unverified = false;
            let mut result = None;
            for hint in &self.objects[i].location_hints {
                let Some(&answer) = answers.get(&(hint.as_str(), i)) else {
                    continue; // This agent's own hint was answered locally.
                };
                if answer == QueryStatus::Success {
                    result = Some(PresenceResult {
                        status: QueryStatus::Success,
                        owner: Some(hint.clone()),
                    });
                    break;
                }
                unverified = unverified || answer != QueryStatus::NotFound;
            }
            if result.is_none() && unverified {
                result = Some(PresenceResult::default());
            }
            if let Some(r) = result {
                updates.push((i, r));
            }
        }
        for (i, r) in updates {
            self.results[i].1 = r;
        }
    }
}
