// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! UCX data and control transport: one context, or grouped contexts (explicit `ucx.groups` or
//! one context per NIC, see `routing`). See `README.md` for the layering and the file map.
//!
//! One [`RemoteTransfer`] owns one NIXL agent named `<name>@<incarnation>` with a UCX backend,
//! registered with the reactor of the agent thread ([`crate::nixl_rt`]). It provides
//!
//! * DRAM registration and the local metadata export,
//! * per-peer import of remote metadata (re-imported when the announced blob changes, after
//!   the transfers using the old one finished),
//! * [`RemoteTransfer::write`] / [`RemoteTransfer::read`]: one NIXL request per call, adjacent
//!   descriptors that are contiguous on both sides are merged,
//! * the control channel: [`RemoteTransfer::send_control`] and the notification handler.
//!
//! Everything runs on the agent thread (`!Send`).

mod envelope;
mod imports;
mod registry;
mod routing;

#[doc(hidden)] // test support
pub use envelope::{decode_composite_metadata, is_composite};
#[doc(hidden)] // test support
pub use routing::UcxContextGroup;

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use nixl_sys::{
    Agent, AgentConfig as NixlAgentConfig, MemType, NixlError, RegistrationHandle, ThreadSync,
    XferDescList, XferOp,
};
use rustc_hash::FxHashMap;

use crate::nixl_rt::{AgentRuntime, Keepalive, NixlAsyncAgent, NixlAsyncAgentConfig, Notif};
use crate::telemetry::{
    self, child_span_plain, Detail, NixlXferLabels, Span, Stage, StageMetrics, XferTraceInfo,
};
use crate::types::{TransferMetadata, UcxConfig};
use imports::{PeerComposite, PeerImport};

/// Backend name carried in the metadata of every context.
pub(crate) const UCX_BACKEND: &str = "UCX";

/// Keep peer buffers pinned while UCX sub-requests wind down after an error.
const UCX_ERROR_GRACE: Duration = Duration::from_secs(30);

/// NIXL 1.5 progress thread: with a zero delay it never sleeps and spins at 100% CPU; a
/// non-zero delay waits on the UCP event fd.
const PROGRESS_THREAD_DELAY_US: u64 = 100;

/// Source of the transfer metadata of peers (implemented by the peer pool).
pub trait TransferDirectory {
    /// Current transfer metadata of `peer`, if it is known.
    fn peer_metadata(&self, peer: &str) -> Option<TransferMetadata>;
}

/// Callback receiving the peer name.
pub type DisconnectHook = Rc<dyn Fn(&str)>;

/// Errors of the transport.
#[derive(Debug, thiserror::Error)]
pub enum TransferError {
    /// A NIXL call failed.
    #[error("nixl: {0}")]
    Nixl(#[from] NixlError),
    /// The runtime bridge failed.
    #[error("runtime: {0}")]
    Rt(#[from] crate::nixl_rt::Error),
    /// Invalid argument (overlapping / duplicate registration, ...).
    #[error("{0}")]
    Invalid(String),
    /// A configuration error with its original kind (invalid argument ->
    /// `ValueError`, runtime error -> `RuntimeError`): the agent reports it unchanged.
    #[error("{0}")]
    Config(crate::error::Error),
}

/// Construction parameters.
#[derive(Debug, Clone)]
pub struct TransferConfig {
    /// Public agent name.
    pub name: String,
    /// Incarnation id; the NIXL agent is named `<name>@<incarnation>`.
    pub incarnation: String,
    /// Per-agent UCX policy: grouped contexts, byte balancing, progress threads and their
    /// affinity (`AgentConfig::ucx`).
    pub ucx: UcxConfig,
    /// Transfer status poll interval (`net_poll_interval`; zero: every reactor turn).
    pub poll_interval: Duration,
}

/// One owner -> requester write: `source` is local, `destination` in the peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteWrite {
    /// Local source address.
    pub source: u64,
    /// Address in the peer's registered memory.
    pub destination: u64,
    /// Bytes.
    pub length: u64,
}

/// One read from the peer: `source` is in the peer, `destination` local.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteRead {
    /// Address in the peer's registered memory.
    pub source: u64,
    /// Local destination address.
    pub destination: u64,
    /// Bytes.
    pub length: u64,
}

/// Result of [`RemoteTransfer::send_control`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlSend {
    /// The notification was handed to the transport.
    Sent,
    /// It could not be sent (no/refused metadata, deadline, other backend, error).
    Failed,
    /// The transport reports a broken connection to the peer.
    Disconnected,
}

/// Merge neighbours that are contiguous in memory on both sides; zero lengths are dropped.
/// Input and output are `(local, remote, length)`. Returns `None` on address overflow.
fn coalesce(items: impl Iterator<Item = (u64, u64, u64)>) -> Option<Vec<(u64, u64, u64)>> {
    let mut out: Vec<(u64, u64, u64)> = Vec::new();
    for (l, r, n) in items {
        if n == 0 {
            continue;
        }
        l.checked_add(n)?;
        r.checked_add(n)?;
        if let Some(last) = out.last_mut() {
            if last.0 + last.2 == l && last.1 + last.2 == r && last.2.checked_add(n).is_some() {
                last.2 += n;
                continue;
            }
        }
        out.push((l, r, n));
    }
    Some(out)
}

struct Inner {
    ep: NixlAsyncAgent,
    agent_name: String,
    regs: RefCell<BTreeMap<u64, (u64, RegistrationHandle)>>,
    peers: RefCell<FxHashMap<String, Rc<PeerImport>>>,
    on_disconnect: RefCell<Option<DisconnectHook>>,
    stages: StageMetrics,
    /// Imported composite metadata of peers (leaf and composite alike).
    peer_composites: RefCell<FxHashMap<String, PeerComposite>>,
    /// Set for a transport of several grouped contexts.
    composite: Option<Composite>,
}

/// The state of a transport of grouped contexts.
struct Composite {
    children: Vec<RemoteTransfer>,
    /// NUMA node of each context.
    nodes: Vec<i32>,
    /// One context per NIC, dispatched by the fewest cumulative useful bytes (not NUMA).
    per_nic: bool,
    /// Transfers and useful bytes dispatched to each context.
    calls: RefCell<Vec<u64>>,
    bytes: RefCell<Vec<u64>>,
    /// Registrations of the composite (every context has the same).
    regs: RefCell<BTreeMap<u64, u64>>,
    /// Ranges whose retirement from some context failed; retried before new registrations.
    orphans: RefCell<BTreeMap<u64, u64>>,
    /// A retirement failed: no transfer or metadata export until consistency returns.
    failed: Cell<bool>,
    metadata: RefCell<Option<TransferMetadata>>,
    /// Shared with the contexts' disconnect hooks.
    on_disconnect: Rc<RefCell<Option<DisconnectHook>>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Retire every registration on every context (logging
        // failures), retry the orphans, then the totals (`Composite::drop`) and the contexts.
        if let Some(c) = &self.composite {
            let regs: Vec<(u64, u64)> = c.regs.borrow().iter().map(|(a, l)| (*a, *l)).collect();
            for (address, length) in regs {
                if !RemoteTransfer::retire_range(c, address, length) {
                    tracing::error!("composite UCX registration retirement failed");
                }
            }
            if !RemoteTransfer::cleanup_orphans(c) {
                tracing::error!("composite UCX orphan retirement failed");
            }
        }
    }
}

impl Drop for Composite {
    fn drop(&mut self) {
        // The registrations are retired by `RemoteTransfer::retire_all` (order: retire,
        // orphan cleanup, totals); the contexts are destroyed after the totals.
        let (calls, bytes) = (self.calls.borrow(), self.bytes.borrow());
        for i in 0..self.children.len() {
            tracing::info!(
                "NIXL_SSD_POOLING_UCX_GROUP_TOTAL index={i} node={} calls={} bytes={}",
                self.nodes[i],
                calls[i],
                bytes[i]
            );
        }
    }
}

/// UCX transport of one agent. Cheap to clone; `!Send`.
#[derive(Clone)]
pub struct RemoteTransfer(Rc<Inner>);

impl RemoteTransfer {
    /// Create the transport and register its NIXL agent(s) with the reactor of `rt`: one UCX
    /// context, or - with `cfg.ucx` grouping on - one context per explicit group (1-64
    /// `ucx.groups`) or one context per NIC (per-NIC scheduling: the 1-64 RDMA `device:1`
    /// selectors of `UCX_NET_DEVICES`, else every discovered accessible RDMA port-1 device).
    /// One NIC or none uses a single context.
    pub fn new(rt: &AgentRuntime, cfg: &TransferConfig) -> Result<Self, TransferError> {
        let invalid = TransferError::Config;
        crate::types::validate_ucx(&cfg.ucx).map_err(invalid)?;
        // Explicit per-agent groups take precedence. Otherwise grouped mode uses per-NIC
        // contexts from an explicit RDMA NIC list or discovery; grouped=false or no eligible
        // NIC selects one context.
        let (groups, explicit_contexts, per_nic) = if cfg.ucx.grouped && cfg.ucx.groups.is_empty() {
            let explicit = routing::configured_nic_contexts().map_err(invalid)?;
            let named = !explicit.is_empty();
            let groups = if named {
                explicit
            } else {
                routing::discovered_nic_contexts().map_err(invalid)?
            };
            let per_nic = !groups.is_empty();
            (groups, named, per_nic)
        } else {
            let groups = routing::context_groups(&cfg.ucx).map_err(invalid)?;
            let explicit = !groups.is_empty();
            (groups, explicit, false)
        };
        if groups.len() <= 1 {
            let devices = groups.first().map_or("", |g| g.devices.as_str());
            return Self::leaf(rt, cfg, devices, &cfg.name, "ucx", cfg.ucx.progress_threads);
        }
        match Self::build_groups(rt, cfg, &groups, per_nic) {
            Ok(t) => Ok(t),
            // Discovery can see a host device unavailable to this UCX build/container. Nothing
            // is registered or published yet: keep the single-context transport in automatic
            // mode (explicit groups and an explicit NIC list are authoritative).
            // Only runtime errors fall back.
            Err(e) if !explicit_contexts && !matches!(e, TransferError::Config(_)) => {
                // The failed contexts are gone (workers, progress threads) before the single
                // one is built.
                rt.reap_nixl_agents();
                tracing::warn!(
                    "NIXL_SSD_POOLING_UCX automatic per-NIC contexts unavailable: {e}; using one context"
                );
                Self::leaf(rt, cfg, "", &cfg.name, "ucx", cfg.ucx.progress_threads)
            }
            Err(e) => Err(e),
        }
    }

    /// A transport of one context per entry of `groups`, like the grouped transport built by
    /// [`Self::new`] but with the groups given (an empty `devices` leaves the device choice
    /// to NIXL). Test seam for hosts without the RDMA devices.
    #[doc(hidden)]
    pub fn new_with_groups(
        rt: &AgentRuntime,
        cfg: &TransferConfig,
        groups: &[routing::UcxContextGroup],
        per_nic: bool,
    ) -> Result<Self, TransferError> {
        Self::build_groups(rt, cfg, groups, per_nic)
    }

    /// Per context: its NUMA node, the transfers dispatched to it and their useful bytes
    /// (empty for a single-context transport).
    #[doc(hidden)]
    pub fn group_stats(&self) -> Vec<(i32, u64, u64)> {
        self.0.composite.as_ref().map_or_else(Vec::new, |c| {
            let (calls, bytes) = (c.calls.borrow(), c.bytes.borrow());
            (0..c.children.len())
                .map(|i| (c.nodes[i], calls[i], bytes[i]))
                .collect()
        })
    }

    /// The NIXL agent of context `index` of a grouped transport. Test seam.
    #[doc(hidden)]
    pub fn group_nixl_agent(&self, index: usize) -> Option<NixlAsyncAgent> {
        let c = self.0.composite.as_ref()?;
        c.children.get(index).map(|ch| ch.0.ep.clone())
    }

    /// One UCX context on `devices` (`""`: NIXL's choice), named `name` for NIXL and `label`
    /// in the metrics.
    fn leaf(
        rt: &AgentRuntime,
        cfg: &TransferConfig,
        devices: &str,
        name: &str,
        label: &str,
        progress_thread: bool,
    ) -> Result<Self, TransferError> {
        let agent_name = format!("{name}@{}", cfg.incarnation);
        // RW synchronization covers the progress thread and the executor using the agent.
        let ncfg = NixlAgentConfig {
            enable_prog_thread: progress_thread,
            thread_sync: ThreadSync::Rw,
            num_workers: 1,
            pthr_delay_us: PROGRESS_THREAD_DELAY_US,
            ..Default::default()
        };
        close_endpoints_gracefully();
        let agent = Agent::new_configured(&agent_name, &ncfg)?;
        let (_mems, mut params) = agent.get_plugin_params(UCX_BACKEND)?;
        if !devices.is_empty() {
            params.set("device_list", devices)?;
        }
        agent.create_backend(UCX_BACKEND, &params)?;
        let ep = rt.add_nixl_agent_with_error_grace(
            agent,
            NixlAsyncAgentConfig {
                poll_interval: cfg.poll_interval,
                xfer_labels: NixlXferLabels {
                    agent: cfg.name.clone(),
                    label: label.into(),
                    backend: "UCX".into(),
                },
            },
            UCX_ERROR_GRACE,
        );
        Ok(Self(Rc::new(Inner {
            ep,
            agent_name,
            regs: RefCell::new(BTreeMap::new()),
            peers: RefCell::new(FxHashMap::default()),
            on_disconnect: RefCell::new(None),
            stages: StageMetrics::new(&cfg.name),
            peer_composites: RefCell::new(FxHashMap::default()),
            composite: None,
        })))
    }

    /// Export the local metadata (covers everything registered so far).
    pub fn local_metadata(&self) -> Result<TransferMetadata, TransferError> {
        if let Some(c) = &self.0.composite {
            return self.composite_metadata(c);
        }
        Ok(TransferMetadata {
            backend: UCX_BACKEND.into(),
            blob: self.0.ep.agent().get_local_md()?,
        })
    }

    /// Callback invoked (with the peer name) when a transfer to a peer failed in the transport.
    pub(crate) fn set_on_disconnect(&self, f: Option<DisconnectHook>) {
        if let Some(c) = &self.0.composite {
            *c.on_disconnect.borrow_mut() = f; // The contexts' hooks forward to it.
            return;
        }
        *self.0.on_disconnect.borrow_mut() = f;
    }

    /// Install (or with `None` remove) the control notification handler; notifications are
    /// polled by the reactor while one is installed.
    pub fn set_control_handler(&self, h: Option<Box<dyn FnMut(Notif)>>) {
        if let Some(c) = &self.0.composite {
            // Context zero keeps the public agent's canonical NIXL identity, so the wire
            // protocol can authenticate it. The other contexts only need their UCX worker
            // progressed, which the reactor does while a handler is installed.
            for (i, child) in c.children.iter().enumerate() {
                if i == 0 {
                    child.set_control_handler(None);
                } else {
                    child.set_control_handler(
                        h.as_ref()
                            .map(|_| Box::new(|_: Notif| {}) as Box<dyn FnMut(Notif)>),
                    );
                }
            }
            c.children[0].set_control_handler(h);
            return;
        }
        match h {
            Some(h) => self.0.ep.set_notification_handler(h),
            None => self.0.ep.disable_notifications(),
        }
    }

    /// Drop the imported metadata of `peer`. While transfers use it (`active > 0`) it is only
    /// marked stale: the next `Self::prepare` re-imports after the last user ended;
    /// invalidating under a posted request tears the endpoint down under it.
    pub fn forget_peer(&self, peer: &str) {
        if let Some(c) = &self.0.composite {
            self.0.peer_composites.borrow_mut().remove(peer);
            for child in &c.children {
                child.forget_peer(peer);
            }
            return;
        }
        self.forget_leaf(peer);
    }

    /// One transfer: on a transport of grouped contexts, dispatched to the context chosen by
    /// the byte balance (or the source memory's NUMA node) with the matching metadata of the
    /// peer's context.
    #[allow(clippy::too_many_arguments)]
    async fn xfer(
        &self,
        op: XferOp,
        peer: &str,
        md: &TransferMetadata,
        first_local: Option<u64>,
        pairs: Option<Vec<(u64, u64, u64)>>,
        keep: Keepalive,
        deadline: Option<Instant>,
        info: &XferTraceInfo,
    ) -> bool {
        // The backend check comes first, then (grouped) the
        // consistency check and the empty request, which succeeds without importing metadata.
        if md.backend != UCX_BACKEND {
            tracing::warn!("peer {peer} uses transport {}, not UCX", md.backend);
            return false;
        }
        let Some(pairs) = pairs else { return false };
        let selected;
        let (target, md): (&RemoteTransfer, &TransferMetadata) = if let Some(c) = &self.0.composite
        {
            if c.failed.get() || !Self::composite_consistent(c) {
                return false;
            }
            // `first_local`: the first address of the request as given (zero lengths included).
            let Some(first_local) = first_local else {
                return true;
            };
            let index = if envelope::is_composite(&md.blob) {
                self.child_for_address(c, first_local)
            } else {
                0
            };
            selected = match self.metadata_for_child(peer, md, index) {
                Ok(m) => m,
                Err(e) => {
                    tracing::warn!("composite UCX dispatch failed: {e}");
                    return false;
                }
            };
            c.calls.borrow_mut()[index] += 1;
            c.bytes.borrow_mut()[index] += pairs.iter().map(|p| p.2).sum::<u64>();
            (&c.children[index], &*selected)
        } else {
            selected = match self.metadata_for_child(peer, md, 0) {
                Ok(m) => m,
                Err(e) => {
                    tracing::warn!("composite UCX metadata rejected: {e}");
                    return false;
                }
            };
            (self, &*selected)
        };
        target
            .xfer_leaf(op, peer, md, pairs, keep, deadline, info)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn xfer_leaf(
        &self,
        op: XferOp,
        peer: &str,
        md: &TransferMetadata,
        pairs: Vec<(u64, u64, u64)>,
        keep: Keepalive,
        deadline: Option<Instant>,
        info: &XferTraceInfo,
    ) -> bool {
        let mut prepare_stage = self.0.stages.scope(Stage::UcxPrepare, 0);
        let mut prepared = if telemetry::span_wanted(Detail::Chunk, &info.parent)
            && self
                .0
                .peers
                .borrow()
                .get(peer)
                .is_none_or(|i| i.blob != md.blob)
        {
            child_span_plain(Detail::Chunk, "ucx.prepare", &info.parent, None)
        } else {
            Span::none()
        };
        let prep = self.prepare(peer, md, deadline).await;
        prepared.end();
        prepare_stage.finish();
        let Some(prep) = prep else {
            return false;
        };
        if pairs.is_empty() {
            // Nothing to move (an empty request, or only zero lengths): the metadata import
            // above is all there is to do.
            return true;
        }
        // An expired request posts nothing: the caller's buffers may have been reused.
        if deadline
            .is_some_and(|d| tokio::time::Instant::now() >= tokio::time::Instant::from_std(d))
        {
            return false;
        }
        let payload_bytes: u64 = pairs.iter().map(|p| p.2).sum();
        let mut payload = self.0.stages.scope(Stage::UcxPayload, payload_bytes);
        let lists = (|| -> Result<_, NixlError> {
            let mut local = XferDescList::new(MemType::Dram)?;
            let mut remote = XferDescList::new(MemType::Dram)?;
            for &(l, r, n) in &pairs {
                local.add_desc(l as usize, n as usize, 0);
                remote.add_desc(r as usize, n as usize, 0);
            }
            Ok((local, remote))
        })();
        let (local, remote) = match lists {
            Ok(lists) => lists,
            Err(e) => {
                tracing::warn!(peer, error = ?e, "creating the transfer request failed");
                return false;
            }
        };
        // `prep` moves into the keepalive below; the request is created from this name first.
        let imp = prep.imp.clone();
        // The deadline bounds metadata import. Await the posted request's status separately.
        // On error the runtime keeps the transfer's buffers pinned during the UCX grace period.
        let res = self
            .0
            .ep
            .transfer_observed(
                op,
                &local,
                &remote,
                &imp.agent,
                keep.guard(prep),
                payload_bytes,
                info,
            )
            .await;
        if let Err(crate::nixl_rt::Error::CreateXfer(e)) = &res {
            tracing::warn!(peer, error = ?e, "creating the transfer request failed");
            return false; // nothing was posted: the payload stage is not finished
        }
        payload.finish();
        match res {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(peer, error = ?e, "transfer failed");
                let cb = self.0.on_disconnect.borrow().clone();
                if let (Some(cb), crate::nixl_rt::Error::Nixl(_)) = (cb, &e) {
                    cb(peer);
                }
                false
            }
        }
    }

    /// Write local memory into the registered memory of `peer`. True once every byte
    /// arrived; false on a backend mismatch, metadata import failure or failed transfer. No
    /// transfer is in flight on return.
    pub async fn write(&self, peer: &str, md: &TransferMetadata, writes: &[RemoteWrite]) -> bool {
        self.write_pinned(
            peer,
            md,
            writes,
            Keepalive::new(()),
            None,
            XferTraceInfo::default(),
        )
        .await
    }

    /// [`Self::write`] with `keep` owning the source memory: it is dropped only once the
    /// request ended, even if the returned future is dropped first. `deadline` bounds only
    /// the wait for the peer metadata import; a posted request is always awaited. `info`
    /// says where the `nixl.xfer` span and the per-key spans of the request go.
    pub(crate) async fn write_pinned(
        &self,
        peer: &str,
        md: &TransferMetadata,
        writes: &[RemoteWrite],
        keep: Keepalive,
        deadline: Option<Instant>,
        info: XferTraceInfo,
    ) -> bool {
        let first = writes.first().map(|w| w.source);
        let pairs = coalesce(writes.iter().map(|w| (w.source, w.destination, w.length)));
        self.xfer(XferOp::Write, peer, md, first, pairs, keep, deadline, &info)
            .await
    }

    /// Read registered memory of `peer` into local memory (counterpart of [`Self::write`]).
    pub async fn read(&self, peer: &str, md: &TransferMetadata, reads: &[RemoteRead]) -> bool {
        self.read_pinned(
            peer,
            md,
            reads,
            Keepalive::new(()),
            None,
            XferTraceInfo::default(),
        )
        .await
    }

    /// [`Self::read`] with `keep` owning the destination memory (see [`Self::write_pinned`]).
    pub(crate) async fn read_pinned(
        &self,
        peer: &str,
        md: &TransferMetadata,
        reads: &[RemoteRead],
        keep: Keepalive,
        deadline: Option<Instant>,
        info: XferTraceInfo,
    ) -> bool {
        let first = reads.first().map(|r| r.destination);
        let pairs = coalesce(reads.iter().map(|r| (r.destination, r.source, r.length)));
        self.xfer(XferOp::Read, peer, md, first, pairs, keep, deadline, &info)
            .await
    }

    /// Send a control notification to `peer`; waits for a pending metadata re-import until
    /// `deadline`.
    pub async fn send_control(
        &self,
        peer: &str,
        md: &TransferMetadata,
        bytes: &[u8],
        deadline: Option<Instant>,
    ) -> ControlSend {
        let (target, md): (&RemoteTransfer, Cow<'_, TransferMetadata>) =
            if let Some(c) = &self.0.composite {
                if c.failed.get() || !Self::composite_consistent(c) {
                    return ControlSend::Failed;
                }
                match self.metadata_for_child(peer, md, 0) {
                    Ok(m) => (&c.children[0], m),
                    Err(e) => {
                        tracing::warn!("composite UCX control metadata rejected: {e}");
                        return ControlSend::Failed;
                    }
                }
            } else {
                match self.metadata_for_child(peer, md, 0) {
                    Ok(m) => (self, m),
                    Err(e) => {
                        tracing::warn!("composite UCX control metadata rejected: {e}");
                        return ControlSend::Failed;
                    }
                }
            };
        let md = &*md;
        let Some(prep) = target.prepare(peer, md, deadline).await else {
            return ControlSend::Failed;
        };
        match target.0.ep.send_notif(&prep.imp.agent, bytes) {
            Ok(()) => ControlSend::Sent,
            Err(crate::nixl_rt::Error::Nixl(NixlError::BackendError)) => ControlSend::Disconnected,
            Err(_) => ControlSend::Failed,
        }
    }
}

/// NIXL closes the UCX endpoint of an invalidated remote forcibly and does not tell the remote
/// side (NIXL_PLUGIN_UCX_FORCE_CLOSE, default on): the peer's endpoint to us stays connected to the
/// closed one and drops everything it sends. This transport drops and recreates the connection to
/// peers that are still alive (a peer declared gone, new metadata), so it asks NIXL for a graceful
/// close unless the application chose otherwise. The variable is read when an endpoint is
/// created: set it before the first agent of the process, as the NIXL threads of an agent read the
/// environment too.
fn close_endpoints_gracefully() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("NIXL_PLUGIN_UCX_FORCE_CLOSE").is_none() {
            std::env::set_var("NIXL_PLUGIN_UCX_FORCE_CLOSE", "0");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_merges_contiguous_on_both_sides() {
        let v = coalesce(
            [
                (100, 1000, 10),
                (110, 1010, 5),
                (115, 2000, 5),
                (120, 2005, 1),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(v, vec![(100, 1000, 15), (115, 2000, 6)]);
    }

    #[test]
    fn coalesce_keeps_one_sided_gaps_and_drops_empty() {
        let v = coalesce([(0, 0, 4), (4, 8, 4), (0, 0, 0), (8, 12, 4)].into_iter()).unwrap();
        assert_eq!(v, vec![(0, 0, 4), (4, 8, 8)]);
    }

    #[test]
    fn coalesce_rejects_overflow() {
        assert!(coalesce([(u64::MAX - 1, 0, 8)].into_iter()).is_none());
        assert!(coalesce([(0, u64::MAX, 1)].into_iter()).is_none());
    }
}
