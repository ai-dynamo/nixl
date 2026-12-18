// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Delete of a batch: find the owners, ask each to delete, complete after their answers.

use std::collections::BTreeMap;
use std::rc::Rc;

use futures_util::future::join_all;

use super::local_deleter::LocalDeleter;
use super::lookup::lookup_owners;
use crate::directory::RemoteKeyLookup;
use crate::peer::control::RequestError;
use crate::peer::rpc_client::PeerRpcClient;
use crate::placement::location_hints::selects_local;
use crate::telemetry::{Context, SsdPoolingMetrics};
use crate::types::{ObjectDescriptor, ObjectIdentity, PresenceResult, QueryStatus};

type DeleteReply = Result<Vec<QueryStatus>, RequestError>;

/// One `batch_delete`. Agent thread only.
///
/// Owners of a key: its location hints if there are any, else the owners the key lookup (metadata
/// provider) returns plus this agent's own disks. The lookup is the provider's non-stale read, so
/// an owner whose announcement completed earlier is not missed. This agent deletes on its own disks
/// directly; every other owner gets a `DELETE_BATCH` and answers after it stopped serving the key
/// and updated the metadata. The result of a key is `Success` if an owner deleted it and none
/// failed, `NotFound` if no owner held it, and `Error` if an owner failed or could not be reached
/// or the owners could not be determined: the key may still be served.
pub(crate) struct DeleteTask {
    deleter: Rc<LocalDeleter>,
    my_name: String,
    rpc: PeerRpcClient,
    lookup: Option<Rc<dyn RemoteKeyLookup>>,
    objects: Vec<ObjectDescriptor>,
    trace: Context,
    metrics: SsdPoolingMetrics,
}

/// What is known about the owners of one key.
#[derive(Default)]
struct Plan {
    /// Delete on the local disks.
    local: bool,
    /// Remote owners to ask.
    peers: Vec<String>,
    /// The owners could not be determined: the result is an error whatever the owners say.
    unresolved: bool,
}

impl DeleteTask {
    /// Task for `objects` (buffers are ignored).
    pub(crate) fn new(
        deleter: Rc<LocalDeleter>,
        my_name: impl Into<String>,
        rpc: PeerRpcClient,
        lookup: Option<Rc<dyn RemoteKeyLookup>>,
        objects: Vec<ObjectDescriptor>,
    ) -> Self {
        Self {
            deleter,
            my_name: my_name.into(),
            rpc,
            lookup,
            objects,
            trace: Context::default(),
            metrics: SsdPoolingMetrics::default(),
        }
    }

    /// Parent context of the spans and the metrics sink.
    #[must_use]
    pub(crate) fn with_telemetry(mut self, trace: Context, metrics: SsdPoolingMetrics) -> Self {
        self.trace = trace;
        self.metrics = metrics;
        self
    }

    /// Run the delete; one result per object in order (`owner` is never set). Never completes
    /// inline.
    pub(crate) async fn exec(self) -> Vec<(ObjectIdentity, PresenceResult)> {
        tokio::task::yield_now().await;
        let ids: Vec<ObjectIdentity> = self.objects.iter().map(|o| o.identity()).collect();
        let plans = self.plan(&ids).await;
        let mut local: Vec<usize> = Vec::new();
        let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, plan) in plans.iter().enumerate() {
            if plan.local {
                local.push(i);
            }
            for peer in &plan.peers {
                groups.entry(peer.as_str()).or_default().push(i);
            }
        }
        let local_ids: Vec<ObjectIdentity> = local.iter().map(|&i| ids[i].clone()).collect();
        let (rpc, trace) = (&self.rpc, &self.trace);
        let asks: Vec<_> = groups
            .iter()
            .map(|(peer, indices)| {
                let peer_ids: Vec<ObjectIdentity> =
                    indices.iter().map(|&i| ids[i].clone()).collect();
                let peer = *peer;
                Box::pin(async move { rpc.delete(peer, &peer_ids, trace).await })
                    as std::pin::Pin<Box<dyn std::future::Future<Output = DeleteReply> + '_>>
            })
            .collect();
        let (local_statuses, replies) = futures_util::future::join(
            self.deleter.delete(&local_ids, &self.trace),
            join_all(asks),
        )
        .await;
        // Per key: what each owner answered.
        let mut answers: Vec<Vec<QueryStatus>> = vec![Vec::new(); ids.len()];
        for (&i, s) in local.iter().zip(local_statuses) {
            answers[i].push(s);
        }
        for ((peer, indices), reply) in groups.iter().zip(&replies) {
            let valid = reply.as_ref().ok().filter(|r| r.len() == indices.len());
            if let Err(e) = reply {
                tracing::warn!(peer, "peer delete failed: {e}");
            }
            for (k, &i) in indices.iter().enumerate() {
                answers[i].push(valid.map_or(QueryStatus::Error, |r| r[k]));
            }
        }
        ids.into_iter()
            .zip(plans.iter().zip(answers))
            .map(|(id, (plan, a))| (id, fold(plan, &a)))
            .collect()
    }

    /// Owners per object.
    async fn plan(&self, ids: &[ObjectIdentity]) -> Vec<Plan> {
        let mut plans: Vec<Plan> = Vec::with_capacity(ids.len());
        let mut unhinted: Vec<usize> = Vec::new();
        for (i, o) in self.objects.iter().enumerate() {
            let hints = &o.location_hints;
            let mut peers: Vec<String> = Vec::new();
            for h in hints.iter().filter(|h| **h != self.my_name) {
                if !peers.contains(h) {
                    peers.push(h.clone());
                }
            }
            if hints.is_empty() {
                unhinted.push(i);
            }
            plans.push(Plan {
                local: selects_local(hints, &self.my_name),
                peers,
                unresolved: false,
            });
        }
        let Some(lookup) = self.lookup.clone().filter(|_| !unhinted.is_empty()) else {
            return plans;
        };
        let asked: Vec<ObjectIdentity> = unhinted.iter().map(|&i| ids[i].clone()).collect();
        match lookup_owners(&self.trace, &self.metrics, lookup.as_ref(), asked, true).await {
            Ok(found) => {
                for &i in &unhinted {
                    for owner in found.get(&ids[i]).into_iter().flatten() {
                        if *owner != self.my_name && !plans[i].peers.contains(owner) {
                            plans[i].peers.push(owner.clone());
                        }
                    }
                }
            }
            Err(e) => {
                tracing::warn!("key lookup failed: {e}");
                for &i in &unhinted {
                    plans[i].unresolved = true;
                }
            }
        }
        plans
    }
}

/// The result of a key from the answers of its owners.
fn fold(plan: &Plan, answers: &[QueryStatus]) -> PresenceResult {
    let status = if plan.unresolved || answers.contains(&QueryStatus::Error) {
        QueryStatus::Error
    } else if answers.contains(&QueryStatus::Success) {
        QueryStatus::Success
    } else {
        QueryStatus::NotFound
    };
    PresenceResult {
        status,
        owner: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use QueryStatus::{Error, NotFound, Success};

    fn plan(unresolved: bool) -> Plan {
        Plan {
            unresolved,
            ..Default::default()
        }
    }

    #[test]
    fn a_key_is_deleted_if_an_owner_deleted_it_and_none_failed() {
        assert_eq!(fold(&plan(false), &[Success, NotFound]).status, Success);
        assert_eq!(fold(&plan(false), &[NotFound, NotFound]).status, NotFound);
        assert_eq!(fold(&plan(false), &[]).status, NotFound);
        assert_eq!(fold(&plan(false), &[Success, Error]).status, Error);
    }

    #[test]
    fn unresolved_owners_are_an_error_even_if_the_local_delete_worked() {
        assert_eq!(fold(&plan(true), &[Success]).status, Error);
        assert_eq!(fold(&plan(true), &[]).status, Error);
        assert!(fold(&plan(false), &[Success]).owner.is_none());
    }
}
