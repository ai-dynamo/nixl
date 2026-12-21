// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `SsdPoolingAgent::disk_capacity` on the agent thread: the local disks are read directly, the
//! peers are asked in parallel with DISK_STATS over the control channel.
//!
//! It needs no metadata provider: the peers are those of the pool (`add_peer`, etcd or
//! tcpstore), each reports its own disks.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::time::Duration;

use futures_util::future::join_all;
use tokio::time::Instant;

use super::core::AgentCore;
use crate::error::{Error, Result};
use crate::peer::rpc_client::PeerRpcClient;
use crate::telemetry::Context;
use crate::types::{unix_ms_now, DiskCapacityEntry, PeerDisks};

/// What the local agent is called and which incarnation it runs.
pub(super) struct Identity {
    pub(super) name: String,
    pub(super) incarnation: String,
}

/// The reason a peer is reported unreachable.
fn unreachable(reason: impl Into<String>) -> DiskCapacityEntry {
    DiskCapacityEntry::Unreachable {
        reason: reason.into(),
    }
}

/// An answer of a peer with the moment it arrived.
struct Answer {
    disks: PeerDisks,
    received: Instant,
}

/// Ask one connected peer; the error is the reason for `Unreachable`.
async fn ask(
    rpc: &PeerRpcClient,
    peer: &str,
    timeout: Duration,
) -> std::result::Result<Answer, String> {
    let (report, incarnation) = rpc
        .disk_stats(peer, &Context::default(), Some(timeout))
        .await
        .map_err(|e| e.to_string())?;
    Ok(Answer {
        received: Instant::now(),
        disks: PeerDisks {
            agent: peer.to_owned(),
            incarnation,
            sampled_at_ms: report.sampled_at_ms,
            received_at_ms: unix_ms_now(),
            age_ms: 0,
            disks: report.disks,
        },
    })
}

/// The local entry: no RPC, so its age is 0.
fn local_entry(core: &AgentCore, me: &Identity) -> DiskCapacityEntry {
    let report = core.factory.disk_report();
    DiskCapacityEntry::Disks(PeerDisks {
        agent: me.name.clone(),
        incarnation: me.incarnation.clone(),
        sampled_at_ms: report.sampled_at_ms,
        received_at_ms: unix_ms_now(),
        age_ms: 0,
        disks: report.disks,
    })
}

/// The agents to report on: `peers`, or the local agent and every peer of the pool.
fn wanted(
    peers: Option<Vec<String>>,
    me: &Identity,
    known: &BTreeMap<String, crate::types::PeerInfo>,
) -> BTreeSet<String> {
    match peers {
        Some(p) => p.into_iter().collect(),
        None => known
            .keys()
            .cloned()
            .chain(std::iter::once(me.name.clone()))
            .collect(),
    }
}

/// See `SsdPoolingAgent::disk_capacity`.
pub(super) async fn disk_capacity(
    core: Rc<AgentCore>,
    me: Identity,
    peers: Option<Vec<String>>,
    timeout: Duration,
) -> Result<BTreeMap<String, DiskCapacityEntry>> {
    let known = core.pool.get_peers().map_err(Error::from)?;
    let mut out = BTreeMap::new();
    let mut asked = Vec::new();
    for name in wanted(peers, &me, &known) {
        if name == me.name {
            out.insert(name, local_entry(&core, &me));
        } else if !known.contains_key(&name) {
            out.insert(name, unreachable("unknown peer"));
        } else {
            // Nothing is sent to a peer without a usable session: its state says why.
            match core.control.state_of(&name) {
                "connected" => asked.push(name),
                state => {
                    out.insert(name, unreachable(format!("peer is {state}")));
                }
            }
        }
    }
    let rpc = PeerRpcClient::new(core.control.clone());
    let answers = join_all(asked.iter().map(|n| ask(&rpc, n, timeout))).await;
    let returned = Instant::now();
    for (name, answer) in asked.into_iter().zip(answers) {
        let entry = match answer {
            Ok(mut a) => {
                a.disks.age_ms =
                    u64::try_from(returned.saturating_duration_since(a.received).as_millis())
                        .unwrap_or(u64::MAX);
                DiskCapacityEntry::Disks(a.disks)
            }
            Err(reason) => unreachable(reason),
        };
        out.insert(name, entry);
    }
    Ok(out)
}
