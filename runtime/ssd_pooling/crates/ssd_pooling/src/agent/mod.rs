// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `SsdPoolingAgent`: public facade.
//!
//! Every method takes `&self` and may be called from any thread. State lives on the agent
//! thread ([`crate::nixl_rt::AgentThread`]) in an `core::AgentCore`; calls hop there with
//! `run_on_agent_thread`. `poll` / `get_results` / `cancel` / `release` only read the shared
//! operation table (no hop).

mod admission;
mod capacity;
mod core;
mod gauges;
mod operations;
mod regions;

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use self::admission::{asks_peers, AdmissionConfig, Admitter, LoadOutcome};
use self::core::{current_core, AgentCore, Shared};
use self::operations::{ObjectResults, Operation, OperationTable};
use self::regions::{validate_registration, RegionTable};
use crate::error::{Error, Result};
use crate::events::notifier::ClientKeyChangeNotifier;
use crate::g3::types::CloseMode as G3CloseMode;
use crate::nixl_rt::{self, AgentRuntime, AgentThread, AgentThreadConfig};
use crate::staging::pool::StagingGauges;
use crate::task::load::LoadItem;
use crate::task::local_storer::StoreItem;
use crate::telemetry;
use crate::telemetry::{BatchOp, Context, GaugeRegistration, Session, SsdPoolingMetrics};
use crate::types::{
    AgentConfig, AgentStats, BatchResult, BufferDescriptor, CloseMode, DiskCapacityEntry,
    LocalAgentInfo, ObjectDescriptor, ObjectIdentity, ObjectResult, PeerEndpoint, PeerInfo,
    TerminalStatus, TransferHandle, TransferMetadata, TransferStatus,
};
use crate::types::{PresenceResult, QueryStatus};

/// Caller-owned grant for a size-sealed shared index region.
/// The constructor consumes the descriptor and closes it on success or failure.
pub struct IndexRegionDescriptor {
    /// Owned Linux memfd, sealed against shrinking and growing.
    pub fd: std::os::fd::OwnedFd,
    /// Page-aligned byte offset in the memfd.
    pub offset: u64,
    /// Page-aligned mapping length in bytes.
    pub length: u64,
    /// Expected group and ordered opened-device assignment.
    pub assignment: crate::g3::region_layout::RegionAssignment,
}

/// Return the page-aligned size of a fresh live index region for the ordered
/// post-v2 device unit counts. Zero, unsupported geometry, and overflow are errors.
pub fn live_index_region_bytes(data_units: &[u64]) -> Result<usize> {
    crate::g3::live_region::LiveRegionLayout::required_bytes(data_units)
        .ok_or_else(|| Error::invalid("invalid live index region geometry"))
}

/// The SsdPooling agent. `Send + Sync`.
pub struct SsdPoolingAgent {
    config: AgentConfig,
    name: String,
    incarnation: String,
    thread: AgentThread,
    admitter: Arc<Admitter>,
    snapshot: Arc<Mutex<Option<TransferMetadata>>>,
    notifier: Option<Arc<ClientKeyChangeNotifier>>,
    has_lookup: bool,
    mapped_region: bool,
    closing: AtomicBool,
    close_failed: Arc<AtomicBool>,
    done: Arc<(Mutex<bool>, Condvar)>,
    staging_gauges: Arc<StagingGauges>,
    metrics: SsdPoolingMetrics,
    /// Observable gauges; dropped (callbacks stopped) before the session.
    gauges: Mutex<Vec<GaugeRegistration>>,
    /// Declared last: telemetry outlives every instrument and span of this agent. Released by
    /// `close()`: the last agent flushes and shuts the SDK down.
    session: Mutex<Option<Session>>,
}

/// Random UUID v4 string (incarnation id).
fn uuid_v4() -> Result<String> {
    Ok(crate::g3::format::uuid_to_string(
        &crate::g3::format::new_uuid()?,
    ))
}

fn closed_err() -> Error {
    Error::runtime("Agent is closed")
}

fn map_rt(e: nixl_rt::Error) -> Error {
    match e {
        nixl_rt::Error::Closed => closed_err(),
        e => e.into(),
    }
}

fn validate_endpoint(e: &PeerEndpoint) -> Result<()> {
    if e.transfer.backend.is_empty() || e.transfer.blob.is_empty() {
        return Err(Error::invalid("peer endpoint requires transfer metadata"));
    }
    Ok(())
}

fn object_results(ids: Vec<ObjectIdentity>, results: Vec<PresenceResult>) -> ObjectResults {
    ids.into_iter()
        .zip(results)
        .map(|(id, p)| {
            let status = match p.status {
                QueryStatus::Success => TerminalStatus::Success,
                QueryStatus::NotFound => TerminalStatus::NotFound,
                QueryStatus::Error => TerminalStatus::Error,
                QueryStatus::FragmentationFull => TerminalStatus::FragmentationFull,
                QueryStatus::CapacityFull => TerminalStatus::CapacityFull,
            };
            (
                id,
                ObjectResult {
                    status,
                    owner: p.owner,
                },
            )
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Kind {
    Load,
    Store,
    Exists,
    Delete,
}

/// Fences borrowed buffers if a load/store task exits before proving native completion.
struct PublishGuard {
    admitter: Arc<Admitter>,
    op: Arc<Operation>,
    kind: Kind,
    armed: bool,
}

impl Drop for PublishGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let err = || Error::runtime("task failed");
        match self.kind {
            Kind::Load | Kind::Store => self.op.quarantine(
                self.op
                    .identities()
                    .into_iter()
                    .map(|identity| (identity, ObjectResult::default()))
                    .collect(),
            ),
            Kind::Exists => self.admitter.publish_exists(&self.op, Err(err())),
            Kind::Delete => self.admitter.publish_delete(&self.op, Err(err())),
        }
    }
}

/// Marks the shutdown done when dropped.
struct DoneGuard(Arc<(Mutex<bool>, Condvar)>);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        *self.0 .0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.0 .1.notify_all();
    }
}

/// Record `agent.queue_wait`: the wait of a task start behind other work of the single Agent
/// thread, from the hand-over on the caller thread (`queued`, taken after the batch root
/// started) to the start of the task. Nothing without a timing.
fn record_queue_wait(trace: &Context, queued: telemetry::Timing) {
    if queued.is_some() {
        telemetry::child_span_plain(telemetry::Detail::Batch, "agent.queue_wait", trace, queued)
            .end();
    }
}

async fn run_load(
    admitter: Arc<Admitter>,
    op: Arc<Operation>,
    items: Vec<LoadItem>,
    queued: telemetry::Timing,
) {
    let trace = op.trace_context();
    record_queue_wait(&trace, queued);
    let ids: Vec<ObjectIdentity> = items.iter().map(|r| r.object.identity()).collect();
    let mut guard = PublishGuard {
        admitter: admitter.clone(),
        op: op.clone(),
        kind: Kind::Load,
        armed: true,
    };
    let outcome = match current_core() {
        Some(core) => {
            let o = core.factory.load(items, trace).await;
            Ok(LoadOutcome {
                results: object_results(ids, o.results),
                unsettled: o.unsettled,
            })
        }
        None => Err(closed_err()),
    };
    guard.armed = false;
    admitter.publish_load(&op, outcome);
}

async fn run_store(
    admitter: Arc<Admitter>,
    op: Arc<Operation>,
    items: Vec<StoreItem>,
    queued: telemetry::Timing,
) {
    let trace = op.trace_context();
    record_queue_wait(&trace, queued);
    let ids: Vec<ObjectIdentity> = items.iter().map(|r| r.object.identity()).collect();
    let mut guard = PublishGuard {
        admitter: admitter.clone(),
        op: op.clone(),
        kind: Kind::Store,
        armed: true,
    };
    let outcome = match current_core() {
        Some(core) => Ok(object_results(ids, core.factory.store(items, trace).await)),
        None => Err(closed_err()),
    };
    guard.armed = false;
    admitter.publish_store(&op, outcome);
}

async fn run_exists(admitter: Arc<Admitter>, op: Arc<Operation>, objects: Vec<ObjectDescriptor>) {
    let trace = op.trace_context();
    let mut guard = PublishGuard {
        admitter: admitter.clone(),
        op: op.clone(),
        kind: Kind::Exists,
        armed: true,
    };
    let outcome = match current_core() {
        Some(core) => {
            let r = core.factory.exists(objects, trace).await;
            let (ids, presence): (Vec<_>, Vec<_>) = r.into_iter().unzip();
            Ok(object_results(ids, presence))
        }
        None => Err(closed_err()),
    };
    guard.armed = false;
    admitter.publish_exists(&op, outcome);
}

async fn run_delete(admitter: Arc<Admitter>, op: Arc<Operation>, objects: Vec<ObjectDescriptor>) {
    let trace = op.trace_context();
    let mut guard = PublishGuard {
        admitter: admitter.clone(),
        op: op.clone(),
        kind: Kind::Delete,
        armed: true,
    };
    let outcome = match current_core() {
        Some(core) => {
            let r = core.factory.delete(objects, trace).await;
            let (ids, presence): (Vec<_>, Vec<_>) = r.into_iter().unzip();
            Ok(object_results(ids, presence))
        }
        None => Err(closed_err()),
    };
    guard.armed = false;
    admitter.publish_delete(&op, outcome);
}

impl SsdPoolingAgent {
    /// Wait for the Agent thread to inspect local membership without RPC or disk I/O.
    /// Returns `Some(true)` for a readable mapping and `Some(false)` if absent
    /// on every usable device. `None` denotes a reservation, removal, or an
    /// unavailable index. Failed devices are skipped. Invalid identities
    /// and closing/closed Agents return errors.
    ///
    /// A subsequent load may miss after eviction.
    pub fn local_contains(&self, namespace: &str, key: &[u8]) -> Result<Option<bool>> {
        if namespace.len() > 256 || !crate::types::valid_identity(namespace, key) {
            return Err(Error::invalid("invalid object identity"));
        }
        if self.closing.load(Ordering::Acquire) {
            return Err(closed_err());
        }
        let key = crate::g3::types::Key::new(
            namespace,
            std::str::from_utf8(key).expect("validated ASCII"),
        );
        let result = self.hop(move |core| match &core.g3 {
            Some(store) => Ok(store.local_contains(&key)),
            None => Ok(Some(false)),
        });
        if self.closing.load(Ordering::Acquire) {
            return Err(closed_err());
        }
        result
    }

    /// Validate `config`, build everything (UCX transport, staging, local disks, peer
    /// control, peer discovery, key lookup) on a new agent thread.
    ///
    /// Peer discovery (`peer_discovery_method`: how peers and their transfer metadata are
    /// learned) and key lookup (`key_lookup_method`: which owners hold a key without a location
    /// hint) are configured independently. An etcd key lookup needs etcd
    /// discovery on the same hosts; TCPStore discovery needs the TCPStore lookup. With etcd
    /// discovery and no key lookup the agent joins the membership only: it publishes no key
    /// locations, loads and exists queries of objects without location hints see the local
    /// disks only, and a remote object is read by naming its owner in `location_hints`;
    /// unhinted stores follow the placement policy over the discovered peers. See
    /// `docs/discovery_key_lookup.md`.
    pub fn new(config: AgentConfig) -> Result<Self> {
        Self::new_inner(config, None)
    }

    /// Construct with a shared region for an existing-v2 assignment.
    /// Dirty or unusable mutable metadata is reconstructed from disk authority.
    /// `DISCARD` close is rejected. Normal operation does not add an SSD flush per commit.
    ///
    /// # Safety
    /// The caller must hold the assignment's exclusive G3 fence and provide a size-sealed memfd.
    /// No other process may access it during the Agent lifetime. Keep the fence until close
    /// succeeds and all readers have retired; retain it on failure. Every intervening writer must
    /// maintain the same region or invalidate and retire it before disk-only mutation or reuse.
    pub unsafe fn new_with_index_region(
        config: AgentConfig,
        region: IndexRegionDescriptor,
    ) -> Result<Self> {
        Self::new_inner(config, Some(region))
    }

    fn new_inner(config: AgentConfig, region: Option<IndexRegionDescriptor>) -> Result<Self> {
        config.validate()?;
        let mapped_region = region.is_some();
        if mapped_region
            && (config.disks.is_empty()
                || !config.require_existing_v2
                || config.clean_start
                || config.ephemeral_index)
        {
            return Err(Error::invalid(
                "shared region requires nonempty existing-v2 disks",
            ));
        }
        let session = Session::new();
        let metrics = SsdPoolingMetrics::new(&config.name);
        let thread = AgentThread::start(AgentThreadConfig {
            spin_tail: config.loop_spin_tail,
            idle_poll: config.net_control_idle_poll,
            thread_name: format!(
                "ssd_pooling-{}",
                config.name.chars().take(8).collect::<String>()
            ),
        })?;
        let info = LocalAgentInfo {
            name: config.name.clone(),
            incarnation: uuid_v4()?,
            transfer: None,
        };
        let regions = Arc::new(RegionTable::new());
        let ops = Arc::new(OperationTable::new(config.max_inflight));
        let admitter = Arc::new(Admitter::new(
            AdmissionConfig {
                direct_io: config.disks.iter().any(|d| d.device.direct_io),
            },
            regions.clone(),
            ops,
            thread.busy().clone(),
        ));
        let notifier = config
            .key_change_callback
            .clone()
            .map(|cb| {
                ClientKeyChangeNotifier::new(
                    config.name.clone(),
                    config
                        .disks
                        .iter()
                        .map(|d| (d.device.device_id, d.numa_node))
                        .collect(),
                    config.numa_node,
                    cb,
                )
                .map(Arc::new)
            })
            .transpose()?;
        let snapshot = Arc::new(Mutex::new(None));
        let staging_gauges = Arc::new(StagingGauges::default());
        staging_gauges
            .free
            .store(config.staging_slots as u64, Ordering::Relaxed);
        let close_failed = Arc::new(AtomicBool::new(false));
        let shared = Shared {
            close_failed: close_failed.clone(),
            admitter: admitter.clone(),
            regions,
            thread: thread.clone(),
            snapshot: snapshot.clone(),
            notifier: notifier.clone(),
            staging_gauges: staging_gauges.clone(),
            metrics: metrics.clone(),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let (cfg, info2) = (config.clone(), info.clone());
        thread.submit(move |rt: &AgentRuntime| {
            let rt2 = rt.clone();
            rt.spawn_tracked(async move {
                let _ = tx.send(core::build(rt2, cfg, info2, shared, region).await);
            });
        })?;
        let built = rx
            .recv()
            .map_err(|_| Error::runtime("agent thread failed to start"))
            .and_then(|r| r);
        if let Err(e) = built {
            thread.shutdown();
            if let Some(n) = &notifier {
                n.close();
            }
            return Err(e);
        }
        if let Some(n) = &notifier {
            n.open(); // The constructor is complete: events may be delivered.
        }
        let has_lookup = config.effective_methods().lookup.is_some();
        let gauges = gauges::register(gauges::GaugeSources {
            name: info.name.clone(),
            slots: config.staging_slots as u64,
            staging: staging_gauges.clone(),
            admitter: admitter.clone(),
            notifier: notifier.clone(),
        });
        Ok(Self {
            name: info.name,
            incarnation: info.incarnation,
            staging_gauges,
            config,
            thread,
            admitter,
            snapshot,
            notifier,
            has_lookup,
            mapped_region,
            closing: AtomicBool::new(false),
            close_failed,
            done: Arc::new((Mutex::new(false), Condvar::new())),
            metrics,
            gauges: Mutex::new(gauges),
            session: Mutex::new(Some(session)),
        })
    }

    /// Run `f` on the agent thread with the agent's core.
    fn hop<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Rc<AgentCore>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        match self
            .thread
            .run_on_agent_thread(move |_| match current_core() {
                Some(c) => f(&c),
                None => Err(closed_err()),
            }) {
            Ok(r) => r,
            Err(e) => Err(map_rt(e)),
        }
    }

    /// Queue `fut` on the agent thread.
    fn spawn<F>(&self, make: impl FnOnce() -> F + Send + 'static) -> Result<()>
    where
        F: std::future::Future<Output = ()> + 'static,
    {
        self.thread
            .submit(move |rt: &AgentRuntime| {
                rt.spawn_tracked(make());
            })
            .map_err(map_rt)
    }

    /// Register memory regions, exactly once; may be empty.
    pub fn register_memory(&self, regions: &[BufferDescriptor]) -> Result<()> {
        let requests = validate_registration(regions, self.config.numa_node)?;
        self.hop(move |c| c.register_memory(&requests))
    }

    /// Start the root span of an admitted batch. A malformed
    /// `traceparent` starts a new trace.
    fn start_trace(
        &self,
        adm: &admission::Admission,
        op: BatchOp,
        traceparent: &str,
        objects: &[ObjectDescriptor],
    ) {
        adm.op.start_trace(
            &self.metrics,
            op,
            &self.name,
            adm.handle,
            traceparent,
            objects,
        );
    }

    /// Admit a nonempty batch store with no fixed object-count limit.
    ///
    /// After eligible disk fallback and configured eviction attempts, per-object
    /// results report `FragmentationFull` when an eligible disk has enough free
    /// allocation units in total but no contiguous extent for the value rounded up
    /// to that disk's unit size. `CapacityFull` means insufficient capacity on all
    /// eligible disks; `Error` covers I/O and other failures. Failure owners are
    /// `None`. Either space failure makes the batch and poll status `Error`.
    /// A remote `Error` may mean the owner committed.
    ///
    /// A buffer is not limited by `staging_slot_bytes`: local disk I/O moves the bytes
    /// between the caller's registered buffer and the disk and holds no staging slot. The
    /// size of an object is limited only by the disk's data area (and, for a store, its free
    /// contiguous space). Remote stores and loads copy
    /// through staging slots: an object longer than one slot is `Error` there.
    pub fn batch_store(
        &self,
        objects: &[ObjectDescriptor],
        traceparent: &str,
    ) -> Result<TransferHandle> {
        let adm = self.admitter.admit_store(objects)?;
        self.start_trace(&adm, BatchOp::Store, traceparent, objects);
        let items: Vec<StoreItem> = objects
            .iter()
            .zip(&adm.covering)
            .map(|(o, c)| StoreItem {
                object: o.clone(),
                registration: c.token,
                numa_node: c.numa_node,
                trace: Context::default(),
                key_trace: Context::default(),
                key_span: "",
            })
            .collect();
        let (admitter, op) = (self.admitter.clone(), adm.op.clone());
        let queued = telemetry::start_timing();
        if let Err(e) = self.spawn(move || run_store(admitter, op, items, queued)) {
            self.admitter.abandon(&adm);
            return Err(e);
        }
        Ok(adm.handle)
    }

    /// Admit a nonempty batch load with no fixed object-count limit.
    ///
    /// Missing objects report `NotFound`; I/O and other failures report `Error`.
    ///
    /// A buffer is not limited by `staging_slot_bytes`: local disk I/O moves the bytes
    /// between the caller's registered buffer and the disk and holds no staging slot. The
    /// size of an object is limited only by the disk's data area (and, for a store, its free
    /// contiguous space). Remote stores and loads copy
    /// through staging slots: an object longer than one slot is `Error` there.
    pub fn batch_load(
        &self,
        objects: &[ObjectDescriptor],
        traceparent: &str,
    ) -> Result<TransferHandle> {
        let adm = self.admitter.admit_load(objects)?;
        self.start_trace(&adm, BatchOp::Load, traceparent, objects);
        let items: Vec<LoadItem> = objects
            .iter()
            .zip(&adm.covering)
            .map(|(o, c)| LoadItem {
                object: o.clone(),
                registration: c.token,
            })
            .collect();
        let (admitter, op) = (self.admitter.clone(), adm.op.clone());
        let queued = telemetry::start_timing();
        if let Err(e) = self.spawn(move || run_load(admitter, op, items, queued)) {
            self.admitter.abandon(&adm);
            return Err(e);
        }
        Ok(adm.handle)
    }

    /// Admit a batch exists query with no fixed object-count limit (may be empty).
    pub fn batch_exists(
        &self,
        objects: &[ObjectDescriptor],
        traceparent: &str,
    ) -> Result<TransferHandle> {
        let asks = asks_peers(objects, &self.name, self.has_lookup);
        let adm = self.admitter.admit_exists(objects, asks)?;
        self.start_trace(&adm, BatchOp::Exists, traceparent, objects);
        if objects.is_empty() {
            return Ok(adm.handle);
        }
        let (admitter, op, objects) = (self.admitter.clone(), adm.op.clone(), objects.to_vec());
        if let Err(e) = self.spawn(move || run_exists(admitter, op, objects)) {
            self.admitter.abandon(&adm);
            return Err(e);
        }
        Ok(adm.handle)
    }

    /// Admit a batch delete (may be empty); `buffer`s are ignored.
    ///
    /// Owners of a key: its `location_hints` if any, else the owners the metadata provider
    /// returns plus this agent's own disks (without a provider: only this agent). Every owner
    /// stops serving the key at once, removes itself from the key's location set in the
    /// metadata and then acknowledges; the batch ends after the answers. Per object:
    /// `SUCCESS` an owner deleted it and none failed, `NOT_FOUND` no owner held it (so a repeated
    /// delete is `NOT_FOUND`), `ERROR` an owner failed or was unreachable or the owners could
    /// not be determined: the key may still be served and the call may be repeated. Owners
    /// announce `REMOVED` to their key-change callback.
    ///
    /// Keys are stable identifiers of their values: a deleted key may be stored again only with
    /// the same value. A deleted key can reappear when an agent that was offline restarts from
    /// a checkpoint that still held it. `cancel` does not stop a delete.
    pub fn batch_delete(
        &self,
        objects: &[ObjectDescriptor],
        traceparent: &str,
    ) -> Result<TransferHandle> {
        let adm = self.admitter.admit_delete(objects)?;
        self.start_trace(&adm, BatchOp::Delete, traceparent, objects);
        if objects.is_empty() {
            return Ok(adm.handle);
        }
        let (admitter, op, objects) = (self.admitter.clone(), adm.op.clone(), objects.to_vec());
        if let Err(e) = self.spawn(move || run_delete(admitter, op, objects)) {
            self.admitter.abandon(&adm);
            return Err(e);
        }
        Ok(adm.handle)
    }

    /// Status of a batch (no agent-thread round trip).
    pub fn poll(&self, handle: TransferHandle) -> Result<TransferStatus> {
        self.admitter.operations().poll(handle)
    }

    /// Per-object results of a terminal batch.
    pub fn get_results(&self, handle: TransferHandle) -> Result<BatchResult> {
        self.admitter.operations().get_results(handle)
    }

    /// Cancel a batch (only exists consults the flag).
    pub fn cancel(&self, handle: TransferHandle) -> Result<()> {
        self.admitter.operations().cancel(handle)
    }

    /// Release a terminal handle.
    pub fn release(&self, handle: TransferHandle) -> Result<()> {
        self.admitter.operations().release(handle)
    }

    /// Add a peer.
    pub fn add_peer(&self, owner: &str, endpoint: PeerEndpoint) -> Result<()> {
        validate_endpoint(&endpoint)?;
        let owner = owner.to_owned();
        self.hop(move |c| c.pool.add_peer(&owner, endpoint).map_err(Error::from))
    }

    /// Replace a peer's endpoint.
    pub fn update_peer(&self, owner: &str, endpoint: PeerEndpoint) -> Result<()> {
        validate_endpoint(&endpoint)?;
        let owner = owner.to_owned();
        self.hop(move |c| c.pool.update_peer(&owner, endpoint).map_err(Error::from))
    }

    /// Remove a peer; an unknown owner is harmless.
    pub fn remove_peer(&self, owner: &str) -> Result<()> {
        let owner = owner.to_owned();
        self.hop(move |c| c.pool.remove_peer(&owner).map_err(Error::from))
    }

    /// Current peers with their connection state.
    pub fn get_peers(&self) -> Result<BTreeMap<String, PeerInfo>> {
        self.hop(|c| c.pool.get_peers().map_err(Error::from))
    }

    /// Space accounting of the disks of this agent and of its peers.
    ///
    /// `peers` names the agents to report on (`None`: this agent and every peer of the pool,
    /// see `get_peers`); `timeout` bounds the wait for each peer's answer, the peers are
    /// asked in parallel. This agent answers from its own allocator without a request. A
    /// peer that is not `connected`, unknown to the pool, or does not answer in time is
    /// `Unreachable` with a reason: its capacity is unknown, not free. A reply of another
    /// incarnation than the one the request addressed is never accepted (the peer restarted). A
    /// busy peer refuses (`Unreachable("refused by the peer: busy")`). A peer that does not
    /// implement the request ignores it, so `"timed out"` can also mean that: there is no
    /// capability check.
    ///
    /// Works without a metadata provider (peers added with `add_peer`). The numbers are an
    /// advisory snapshot per agent, not consistent across disks or peers: see
    /// [`crate::types::DiskCapacity`] for the semantics. Errors if the agent is closed;
    /// must not be called from the agent thread (a callback).
    pub fn disk_capacity(
        &self,
        peers: Option<&[String]>,
        timeout: Duration,
    ) -> Result<BTreeMap<String, DiskCapacityEntry>> {
        if self.thread.is_agent_thread() {
            return Err(Error::runtime(
                "disk_capacity must not be called from the agent thread",
            ));
        }
        let me = capacity::Identity {
            name: self.name.clone(),
            incarnation: self.incarnation.clone(),
        };
        let peers = peers.map(<[String]>::to_vec);
        let (tx, rx) = std::sync::mpsc::channel();
        self.spawn(move || async move {
            let result = match current_core() {
                Some(core) => capacity::disk_capacity(core, me, peers, timeout).await,
                None => Err(closed_err()),
            };
            let _ = tx.send(result);
        })?;
        // The sender is dropped without a value if the agent shuts down meanwhile.
        rx.recv().map_err(|_| closed_err())?
    }

    /// Local identity including the transfer metadata once memory was registered.
    pub fn info(&self) -> LocalAgentInfo {
        LocalAgentInfo {
            name: self.name.clone(),
            incarnation: self.incarnation.clone(),
            transfer: self
                .snapshot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        }
    }

    /// Persist the current local index on every local device and wait for completion.
    ///
    /// Each device captures its own snapshot. Stores still in progress may be absent.
    /// An agent with no local disks succeeds immediately. Returns an error if any device
    /// fails to checkpoint (every device does with ephemeral_index), the agent is closing or
    /// closed, or the call is made from the agent thread (a callback).
    pub fn checkpoint(&self) -> Result<()> {
        if self.thread.is_agent_thread() {
            return Err(Error::runtime(
                "checkpoint must not be called from the agent thread",
            ));
        }
        if self.closing.load(Ordering::Acquire) {
            return Err(closed_err());
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.spawn(move || async move {
            let result = match current_core() {
                Some(core) => match &core.g3 {
                    Some(g3) => g3.checkpoint().await,
                    None => Ok(()),
                },
                None => Err(closed_err()),
            };
            let _ = tx.send(result);
        })?;
        rx.recv().map_err(|_| closed_err())?
    }

    /// Close the agent: `"CLEAN"` or `"DISCARD"`. Idempotent; waits for the drain and joins
    /// the agent thread, except when called from the agent thread itself (a callback), where
    /// it only initiates the shutdown.
    /// A close failure returns an error. If shutdown cannot drain or retire native resources,
    /// keep affected buffers valid until process exit.
    pub fn close(&self, mode: &str) -> Result<()> {
        let mode = match CloseMode::parse(mode)? {
            CloseMode::Clean => G3CloseMode::Clean,
            CloseMode::Discard => G3CloseMode::Discard,
        };
        if self.mapped_region && mode == G3CloseMode::Discard {
            return Err(Error::invalid(
                "DISCARD is not supported with a shared index region",
            ));
        }
        let on_agent = self.thread.is_agent_thread();
        if !self.closing.swap(true, Ordering::AcqRel) {
            self.admitter.close();
            let guard = DoneGuard(self.done.clone());
            // If the command is never run, dropping it marks the shutdown done.
            let _ = self.thread.submit(move |rt: &AgentRuntime| {
                rt.spawn_local(async move {
                    let _guard = guard;
                    if let Some(core) = current_core() {
                        core.stop(mode).await;
                    }
                });
            });
        }
        if on_agent {
            return Ok(()); // A handler must never wait for the drain or join its own thread.
        }
        {
            let (lock, cv) = &*self.done;
            let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
            }
        }
        self.thread.shutdown();
        if let Some(n) = &self.notifier {
            n.close(); // Delivers queued events; joins the worker.
        }
        // Stop the gauge callbacks, then let go of telemetry (the last agent of the process
        // exports what is left and shuts the SDK down).
        self.gauges
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        drop(
            self.session
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(),
        );
        if self.close_failed.load(Ordering::Acquire) {
            return Err(Error::runtime("Agent close failed. If native resources could not be retired, preserve affected buffers until process exit."));
        }
        Ok(())
    }

    /// Statistics snapshot (8 gauges).
    pub fn stats(&self) -> AgentStats {
        gauges::agent_stats(
            &self.admitter,
            &self.staging_gauges,
            self.notifier.as_deref(),
        )
    }
}

impl Drop for SsdPoolingAgent {
    fn drop(&mut self) {
        let _ = self.close("CLEAN");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> AgentConfig {
        AgentConfig {
            name: "t".into(),
            ..Default::default()
        }
    }

    #[test]
    fn send_sync() {
        fn is<T: Send + Sync>() {}
        is::<SsdPoolingAgent>();
    }

    #[test]
    fn local_membership_waits_for_agent_loop() {
        let agent = Arc::new(SsdPoolingAgent::new(cfg()).unwrap());
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        agent
            .thread
            .submit(move |_| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
            .unwrap();
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .unwrap();
        let lookup = agent.clone();
        let (lookup_tx, lookup_rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            lookup_tx
                .send(lookup.local_contains("ns", b"missing"))
                .unwrap();
        });
        let paused = lookup_rx.recv_timeout(std::time::Duration::from_millis(100));
        release_tx.send(()).unwrap();
        reader.join().unwrap();
        assert!(matches!(
            paused,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        assert_eq!(lookup_rx.try_recv().unwrap().unwrap(), Some(false));
        agent.close("CLEAN").unwrap();
        assert!(agent.local_contains("ns", b"missing").is_err());
    }

    #[test]
    fn mapped_membership_waits_for_agent_loop() {
        use crate::g3::region_layout::{self, RegionAssignment, RegionDevice};
        use crate::types::{DeviceConfig, DiskConfig};
        use std::io::Read;
        use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};

        let path = std::env::temp_dir().join(format!(
            "ssd-pool-mapped-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut config = cfg();
        config.disks = vec![DiskConfig {
            device: DeviceConfig {
                device_id: 1,
                path: path.to_string_lossy().into_owned(),
                allow_creation: true,
                capacity_bytes: 1 << 20,
                unit_bytes: 4096,
                ..Default::default()
            },
            ..Default::default()
        }];
        let provision = SsdPoolingAgent::new(config.clone()).unwrap();
        provision.close("CLEAN").unwrap();
        drop(provision);
        config.disks[0].device.allow_creation = false;
        config.require_existing_v2 = true;
        let mut file = std::fs::File::open(&path).unwrap();
        let mut header = [0u8; 4096];
        file.read_exact(&mut header).unwrap();
        let read_u64 = |offset| u64::from_le_bytes(header[offset..offset + 8].try_into().unwrap());
        let assignment = RegionAssignment {
            group: b"pause".to_vec(),
            namespace: b"ns".to_vec(),
            compatibility_digest: [7; 32],
            devices: vec![RegionDevice {
                identity: region_layout::device_identity(file.as_fd()).unwrap(),
                incarnation: header[16..32].try_into().unwrap(),
                capacity_bytes: read_u64(40),
                unit_bytes: read_u64(48),
                min_object_bytes: read_u64(56),
                max_key_bytes: u32::from_le_bytes(header[72..76].try_into().unwrap()),
                data_units: read_u64(88),
                snapshot_region_bytes: read_u64(96),
                data_offset: read_u64(104),
            }],
        };
        let length =
            u64::try_from(live_index_region_bytes(&[assignment.devices[0].data_units]).unwrap())
                .unwrap();
        // SAFETY: name and flags are valid and request a new memfd.
        let raw = unsafe {
            libc::memfd_create(
                c"mapped-agent-loop".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(raw >= 0);
        // SAFETY: raw is a newly created descriptor owned by this test.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: fd is open and length is a small representable fixture size.
        let sized = unsafe { libc::ftruncate(fd.as_raw_fd(), length.try_into().unwrap()) };
        assert_eq!(sized, 0);
        // SAFETY: these seals are valid for the newly created memfd.
        let sealed = unsafe {
            libc::fcntl(
                fd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            )
        };
        assert_eq!(sealed, 0);
        // SAFETY: this test has exclusive ownership of the empty v2 disk and fresh memfd.
        let agent = Arc::new(
            unsafe {
                SsdPoolingAgent::new_with_index_region(
                    config,
                    IndexRegionDescriptor {
                        fd,
                        offset: 0,
                        length,
                        assignment,
                    },
                )
            }
            .unwrap(),
        );
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        agent
            .thread
            .submit(move |_| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
            .unwrap();
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .unwrap();
        let lookup = agent.clone();
        let (lookup_tx, lookup_rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            lookup_tx
                .send(lookup.local_contains("ns", b"missing"))
                .unwrap();
        });
        let paused = lookup_rx.recv_timeout(std::time::Duration::from_millis(100));
        release_tx.send(()).unwrap();
        reader.join().unwrap();
        assert!(matches!(
            paused,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        assert_eq!(lookup_rx.try_recv().unwrap().unwrap(), Some(false));
        agent.close("CLEAN").unwrap();
        assert!(agent.local_contains("ns", b"missing").is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn agent_thread_can_initiate_close() {
        let agent = Arc::new(SsdPoolingAgent::new(cfg()).unwrap());
        let worker = agent.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        agent
            .thread
            .submit(move |_| {
                worker.close("CLEAN").unwrap();
                tx.send(()).unwrap();
            })
            .unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let (lock, cv) = &*agent.done;
        let done = lock.lock().unwrap();
        let (done, timeout) = cv
            .wait_timeout_while(done, std::time::Duration::from_secs(5), |done| !*done)
            .unwrap();
        assert!(!timeout.timed_out() && *done);
        drop(done);
        agent.close("CLEAN").unwrap();
        assert!(agent.local_contains("ns", b"key").is_err());
    }

    #[test]
    fn lifecycle() {
        let a = SsdPoolingAgent::new(cfg()).unwrap();
        assert_eq!(a.info().name, "t");
        assert_eq!(a.info().incarnation.len(), 36);
        assert!(a.close("BAD").is_err());
        a.close("CLEAN").unwrap();
        a.close("DISCARD").unwrap();
        assert!(SsdPoolingAgent::new(AgentConfig::default()).is_err());
    }
    #[test]
    fn abnormal_buffer_task_exit_does_not_publish_terminal_ownership() {
        let admitter = Arc::new(Admitter::new(
            AdmissionConfig { direct_io: false },
            Arc::new(RegionTable::new()),
            Arc::new(OperationTable::new(8)),
            crate::nixl_rt::BusyCounter::default(),
        ));
        for kind in [Kind::Load, Kind::Store] {
            let op = Arc::new(Operation::new(matches!(kind, Kind::Store), None));
            op.init_objects([("ns".to_owned(), b"key".to_vec())]);
            drop(PublishGuard {
                admitter: admitter.clone(),
                op: op.clone(),
                kind,
                armed: true,
            });
            assert_eq!(op.status(), TransferStatus::InProg);
        }
    }

    #[test]
    fn close_reports_unretired_native_ownership() {
        let agent = SsdPoolingAgent::new(cfg()).unwrap();
        agent.close_failed.store(true, Ordering::Release);
        assert!(agent
            .close("CLEAN")
            .unwrap_err()
            .to_string()
            .contains("preserve affected buffers"));
        assert!(agent.close("CLEAN").is_err());
    }
}
