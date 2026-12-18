// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The on-thread state of an agent.
//!
//! An [`AgentCore`] is built on the agent thread by [`build`] and kept in a thread-local
//! ([`current_core`]); the facade hops there with `AgentThread::run_on_agent_thread` / `submit`.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use futures_core::future::LocalBoxFuture;

use super::admission::Admitter;
use super::regions::{Region, RegionBackend, RegionTable};
use crate::directory::{PeerDirectory, PeerDirectoryError, RemoteKeyLookup};
use crate::error::{Error, Result};
use crate::etcd::{EtcdClient, EtcdConfig, EtcdDisk};
use crate::events::fanout::{FanoutObserver, KeyChangeFanout};
use crate::events::notifier::ClientKeyChangeNotifier;
use crate::events::{KeyChange, KeyChangeObserver, KeyChanges};
use crate::g3::local_g3::{LocalG3, LocalStorage};
use crate::g3::types::{self as g3t, LocalG3Config, RegistrationStatus, RegistrationToken};
use crate::nixl_rt::{AgentRuntime, AgentThread};
use crate::peer::control::{Control, ControlConfig};
use crate::peer::dispatcher::{PeerRequestDispatcher, PeerRequestHandler};
use crate::peer::pool::PeerPool;
use crate::peer::rpc_client::PeerRpcClient;
use crate::placement::keys::identity_of;
use crate::placement::node_selector::ConnectedPeers;
use crate::placement::store_placement::StoreDisk;
use crate::staging::pool::{StagingGauges, StagingPool};
use crate::task::factory::{RemoteDeps, TaskFactory, TaskFactoryConfig};
use crate::tcpstore::{TcpStoreClient, TcpStoreDisk};
use crate::telemetry::SsdPoolingMetrics;
use crate::transport::{RemoteTransfer, TransferConfig, TransferDirectory, TransferError};
use crate::types::{
    AgentConfig, IoBackend, KeyChangeKind, KeyLookupMethod, LocalAgentInfo, LocationHints,
    MetadataLookup, ObjectIdentity, PeerDiscoveryMethod, PeerEndpoint, TransferMetadata,
    PEER_PROTOCOL_VERSION,
};

/// Recovered keys are reported in batches of this many.
const REPLAY_BATCH: usize = 256;

thread_local! {
    static CORE: RefCell<Option<Rc<AgentCore>>> = const { RefCell::new(None) };
}

/// The core of the agent living on the calling thread, if any.
pub(super) fn current_core() -> Option<Rc<AgentCore>> {
    CORE.with(|c| c.borrow().clone())
}

fn drop_core() {
    let core = CORE.with(|c| c.borrow_mut().take());
    drop(core);
}

/// State shared between the facade and the agent thread.
pub(super) struct Shared {
    pub(super) close_failed: Arc<std::sync::atomic::AtomicBool>,
    pub(super) admitter: Arc<Admitter>,
    pub(super) regions: Arc<RegionTable>,
    pub(super) thread: AgentThread,
    pub(super) snapshot: Arc<Mutex<Option<TransferMetadata>>>,
    pub(super) notifier: Option<Arc<ClientKeyChangeNotifier>>,
    pub(super) staging_gauges: Arc<StagingGauges>,
    pub(super) metrics: SsdPoolingMetrics,
}

/// Adapter: the pool as the directory driven by etcd discovery.
struct PoolDirectory(Rc<PeerPool>);

impl PeerDirectory for PoolDirectory {
    fn add_peer(
        &self,
        owner: &str,
        endpoint: PeerEndpoint,
    ) -> std::result::Result<(), PeerDirectoryError> {
        use crate::peer::pool::PoolError;
        self.0.add_peer(owner, endpoint).map_err(|e| match e {
            PoolError::AlreadyExists => PeerDirectoryError::AlreadyExists(owner.to_owned()),
            e => PeerDirectoryError::Invalid(e.to_string()),
        })
    }

    fn update_peer(
        &self,
        owner: &str,
        endpoint: PeerEndpoint,
    ) -> std::result::Result<(), PeerDirectoryError> {
        self.0
            .update_peer(owner, endpoint)
            .map_err(|e| PeerDirectoryError::Invalid(e.to_string()))
    }

    fn remove_peer(&self, owner: &str) {
        let _ = self.0.remove_peer(owner);
    }
}

/// Adapter: connected peers of the control channel for round-robin placement.
struct ControlPeers(Control);

impl ConnectedPeers for ControlPeers {
    fn connected_peers(&self) -> Vec<String> {
        self.0.connected_peers()
    }
}

/// Adapter: the client notifier as an on-thread observer.
struct NotifierObserver(Arc<ClientKeyChangeNotifier>);

impl KeyChangeObserver for NotifierObserver {
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, Result<()>> {
        self.0.enqueue(&changes);
        Box::pin(async { Ok(()) })
    }
}

/// Key lookup through the user callable: runs inline on the agent
/// thread after yielding once.
struct CallbackKeyLookup(MetadataLookup);

impl RemoteKeyLookup for CallbackKeyLookup {
    fn find_remote(&self, ids: Vec<ObjectIdentity>) -> LocalBoxFuture<'_, Result<LocationHints>> {
        Box::pin(async move {
            tokio::task::yield_now().await;
            let hints = (self.0)(&ids)?;
            let requested: std::collections::HashSet<&ObjectIdentity> = ids.iter().collect();
            for (identity, owners) in &hints {
                if !requested.contains(identity) {
                    return Err(Error::runtime("invalid metadata lookup identity"));
                }
                if owners.iter().any(|o| o.is_empty() || o.len() > 1024) {
                    return Err(Error::runtime("invalid metadata lookup owner"));
                }
            }
            Ok(hints)
        })
    }

    fn provider(&self) -> &str {
        "callback"
    }
}

/// Everything an agent owns on its thread.
pub(super) struct AgentCore {
    pub(super) g3: Option<Rc<LocalG3>>,
    pub(super) transfer: RemoteTransfer,
    pub(super) pool: Rc<PeerPool>,
    pub(super) control: Control,
    /// Kept only so that the pool (and its registrations) lives as long as the agent.
    _staging: StagingPool,
    pub(super) etcd: Option<Rc<EtcdClient>>,
    pub(super) tcpstore: Option<Rc<TcpStoreClient>>,
    pub(super) factory: Rc<TaskFactory>,
    dispatcher: Rc<PeerRequestDispatcher>,
    shared: Shared,
    memory_registered: Cell<bool>,
    serving: Cell<bool>,
    control_started: Cell<bool>,
    /// Upper bound for waiting on in-flight tasks at close.
    drain_limit: std::time::Duration,
}

/// Longest wait for in-flight tasks: every task is bounded by the load/store timeouts.
fn drain_limit_of(cfg: &crate::types::AgentConfig) -> std::time::Duration {
    use std::time::Duration;
    let load = cfg.load_timeout.unwrap_or(Duration::from_secs(30));
    let store = cfg.store_timeout.unwrap_or(Duration::from_secs(300));
    load.max(store) + Duration::from_secs(5)
}

/// Bytes of the disk's data area: the longest object it could ever hold (0 for an invalid
/// configuration, which fails to open anyway).
fn data_area_bytes(d: &crate::types::DeviceConfig) -> u64 {
    crate::g3::format::calculate_snapshot_geometry(&g3_device(d))
        .and_then(|g| g.data_units.checked_mul(g.unit_bytes))
        .unwrap_or(0)
}

fn g3_device(d: &crate::types::DeviceConfig) -> g3t::DeviceConfig {
    g3t::DeviceConfig {
        device_id: d.device_id,
        path: d.path.clone(),
        allow_creation: d.allow_creation,
        capacity_bytes: d.capacity_bytes,
        unit_bytes: d.unit_bytes,
        min_object_bytes: d.min_object_bytes,
        max_key_bytes: d.max_key_bytes,
        direct_io: d.direct_io,
    }
}

async fn retire_failed_shared_start(store: &Rc<LocalG3>) -> Result<()> {
    let closed = store.close_for_shutdown(g3t::CloseMode::Clean).await;
    if closed.status != g3t::CloseStatus::Success || !closed.resources_retired {
        // Preserve the mapping, native registrations and any outstanding I/O together.
        std::mem::forget(store.clone());
        return Err(Error::runtime("Agent construction failed and local resources could not be retired; retain the G3 fence until process exit"));
    }
    Ok(())
}

/// Build the core on the agent thread and install it as [`current_core`].
pub(super) async fn build(
    rt: AgentRuntime,
    cfg: AgentConfig,
    info: LocalAgentInfo,
    shared: Shared,
    region: Option<super::IndexRegionDescriptor>,
) -> Result<()> {
    let busy = rt.busy().clone();
    // Staging memory, registered with UCX right away.
    let staging = StagingPool::new(
        cfg.staging_slots,
        cfg.staging_slot_bytes,
        &cfg.staging_device_numa_nodes,
    )
    .map_err(|e| Error::runtime(e.to_string()))?;
    let transfer = RemoteTransfer::new(
        &rt,
        &TransferConfig {
            name: info.name.clone(),
            incarnation: info.incarnation.clone(),
            ucx: cfg.ucx.clone(),
            poll_interval: cfg.net_poll_interval,
        },
    )
    .map_err(|e| match e {
        // Configuration errors keep their kind and message (`invalid_argument` ->
        // ValueError); the transport's runtime errors get no prefix either.
        TransferError::Config(e) => e,
        e => Error::runtime(e.to_string()),
    })?;
    staging.attach_gauges(shared.staging_gauges.clone());
    staging.attach_metrics(shared.metrics.clone());
    transfer
        .register_memory(staging.base() as usize, staging.total_bytes() as usize)
        .map_err(|_| Error::runtime("staging registration with UCX failed"))?;
    // Local disks.
    let shared_requested = region.is_some();
    let mut g3 = None;
    if !cfg.disks.is_empty() {
        let g3_config = LocalG3Config {
            backend: match cfg.disk_io {
                IoBackend::Aio => g3t::IoBackend::Aio,
                IoBackend::Uring => g3t::IoBackend::Uring,
            },
            execute_threads: cfg.execute_threads,
            polling_interval: cfg.disk_poll_interval,
            snapshot_interval: cfg.disk_snapshot_interval,
            snapshot_memory_bytes: cfg.disk_snapshot_memory_bytes,
            clean_start: cfg.clean_start,
            ephemeral_index: cfg.ephemeral_index,
            require_existing_v2: cfg.require_existing_v2,
            require_new_media: cfg.require_new_media,
            telemetry_agent: info.name.clone(),
            ..Default::default()
        };
        let prepared = match region {
            Some(descriptor) => {
                // SAFETY: the public constructor requires exclusive fenced access.
                let mapping = unsafe {
                    crate::g3::region_mapping::RegionMapping::map(
                        descriptor.fd,
                        descriptor.offset,
                        descriptor.length,
                    )
                }
                .map_err(|e| Error::invalid(format!("invalid shared region: {e}")))?;
                Some((mapping, descriptor.assignment))
            }
            None => None,
        };
        let store = Rc::new(LocalG3::new(rt.clone(), g3_config));
        let devices = cfg.disks.iter().map(|d| g3_device(&d.device)).collect();
        let shared = prepared.is_some();
        let status = if let Some((mapping, assignment)) = prepared {
            // SAFETY: the caller retains the exclusive assignment fence.
            unsafe { store.init_with_region(devices, mapping, assignment).await }
        } else {
            store.init(devices).await
        };
        if status != g3t::InitStatus::Success {
            if shared {
                retire_failed_shared_start(&store).await?;
            }
            return Err(Error::runtime(format!(
                "local storage initialization failed: {status:?}"
            )));
        }
        g3 = Some(store);
    }
    let cleanup_g3 = if shared_requested { g3.clone() } else { None };
    let result: Result<()> = async {
        let pool = PeerPool::new(info.name.clone());
        let control = Control::new(
            &rt,
            transfer.clone(),
            pool.clone(),
            info.name.clone(),
            info.incarnation.clone(),
            ControlConfig {
                ping_after: cfg.ping_after,
                ping_timeout: cfg.ping_timeout,
                version: PEER_PROTOCOL_VERSION,
            },
        );
        let rpc = PeerRpcClient::new(control.clone());
        // Peer discovery and key lookup are separate choices (validated by `AgentConfig::validate`).
        let methods = cfg.effective_methods();
        let mut etcd: Option<Rc<EtcdClient>> = None;
        let mut tcpstore: Option<Rc<TcpStoreClient>> = None;
        let mut lookup: Option<Rc<dyn RemoteKeyLookup>> = None;
        match &methods.discovery {
            Some(PeerDiscoveryMethod::Etcd { hosts }) => {
                let mut etcd_cfg = EtcdConfig::new(hosts.clone());
                // Only an etcd key lookup keeps the catalog; otherwise membership only.
                etcd_cfg.key_catalog = matches!(methods.lookup, Some(KeyLookupMethod::Etcd { .. }));
                etcd = Some(EtcdClient::new(
                    etcd_cfg,
                    &info,
                    Rc::new(PoolDirectory(pool.clone())),
                )?);
            }
            Some(PeerDiscoveryMethod::TcpStore {
                host,
                port,
                namespace,
            }) => {
                // TCPStore discovery and catalog are one client; validation requires a TCPStore lookup.
                tcpstore = Some(TcpStoreClient::new(
                    host,
                    *port,
                    namespace,
                    &info,
                    Rc::new(PoolDirectory(pool.clone())),
                )?);
            }
            None => {}
        }
        match &methods.lookup {
            Some(KeyLookupMethod::Etcd { .. }) => lookup = etcd.clone().map(|c| c as Rc<_>),
            Some(KeyLookupMethod::TcpStore { .. }) => lookup = tcpstore.clone().map(|c| c as Rc<_>),
            Some(KeyLookupMethod::Callback(f)) => {
                lookup = Some(Rc::new(CallbackKeyLookup(f.clone())));
            }
            None => {}
        }
        // Key-change observers: etcd, then the client notifier.
        let mut observers: Vec<FanoutObserver> = Vec::new();
        if let Some(e) = etcd.as_ref().filter(|e| e.key_catalog()) {
            observers.push(FanoutObserver {
                observer: e.clone(),
                span_name: "announce.etcd",
                metric_name: "etcd",
            });
        }
        if let Some(t) = &tcpstore {
            observers.push(FanoutObserver {
                observer: t.clone(),
                span_name: "announce.tcpstore",
                metric_name: "tcpstore",
            });
        }
        if let Some(n) = &shared.notifier {
            observers.push(FanoutObserver {
                observer: Rc::new(NotifierObserver(n.clone())),
                span_name: "announce.client",
                metric_name: "client",
            });
        }
        let observer: Option<Rc<dyn KeyChangeObserver>> = (!observers.is_empty())
            .then(|| Rc::new(KeyChangeFanout::named(observers, shared.metrics.clone())) as Rc<_>);
        let disks: Vec<StoreDisk> = cfg
            .disks
            .iter()
            .map(|d| StoreDisk {
                device_id: d.device.device_id,
                unit_bytes: d.device.unit_bytes,
                min_object_bytes: d.device.min_object_bytes,
                data_bytes: data_area_bytes(&d.device),
                max_key_bytes: d.device.max_key_bytes,
                numa_node: d.numa_node,
            })
            .collect();
        // The staging pool is registered with the local store so that it can read and write it.
        let mut staging_registration = g3t::RegistrationToken::default();
        if let Some(store) = &g3 {
            let r = store.register_memory(staging.base() as usize, staging.total_bytes());
            if r.status != RegistrationStatus::Success {
                return Err(Error::runtime(
                    "staging registration with local storage failed",
                ));
            }
            staging_registration = r.token;
        }
        let directory: Rc<dyn TransferDirectory> = pool.clone();
        let factory = Rc::new(TaskFactory::new(
            TaskFactoryConfig {
                self_name: info.name.clone(),
                agent: cfg.clone(),
                metrics: shared.metrics.clone(),
                disks: disks.clone(),
                staging_registration,
            },
            g3.clone(),
            rpc,
            lookup,
            observer,
            Rc::new(ControlPeers(control.clone())),
            RemoteDeps {
                staging: staging.clone(),
                transfer: transfer.clone(),
                directory,
            },
        ));
        let handler: Rc<dyn PeerRequestHandler> = factory.clone();
        let dispatcher = Rc::new(PeerRequestDispatcher::new(handler, busy));
        let replaying = cfg.replay_existing_keys;
        shared.admitter.set_replaying(replaying);
        let core = Rc::new(AgentCore {
            g3,
            transfer,
            pool,
            control,
            _staging: staging,
            etcd,
            tcpstore,
            factory,
            dispatcher,
            shared,
            memory_registered: Cell::new(false),
            serving: Cell::new(false),
            control_started: Cell::new(false),
            drain_limit: drain_limit_of(&cfg),
        });
        // Recovered keys are the first to be evicted.
        core.factory.seed_eviction();
        if !replaying {
            core.start_serving();
        }
        if let Some(e) = &core.etcd {
            if e.key_catalog() {
                e.set_disks(core.catalog_disks(&disks));
            }
            e.start();
        }
        if let Some(t) = &core.tcpstore {
            t.set_disks(core.tcpstore_disks(&disks));
            t.start();
        }
        if replaying {
            let c = core.clone();
            rt.spawn_local(async move { c.replay_keys().await });
        }
        CORE.with(|c| *c.borrow_mut() = Some(core));
        Ok(())
    }
    .await;
    if result.is_err() {
        if let Some(store) = cleanup_g3 {
            retire_failed_shared_start(&store).await?;
        }
    }
    result
}

impl AgentCore {
    fn catalog_disks(&self, disks: &[StoreDisk]) -> Vec<EtcdDisk> {
        let Some(g3) = &self.g3 else {
            return Vec::new();
        };
        let ids: Vec<_> = disks.iter().map(|d| d.device_id).collect();
        g3.identities(&ids)
            .into_iter()
            .zip(disks)
            .filter(|(i, _)| i.status == g3t::Status::Success)
            .map(|(i, d)| EtcdDisk {
                device_id: d.device_id,
                uuid: i.uuid,
                generation: i.generation,
                numa_node: d.numa_node,
            })
            .collect()
    }

    fn tcpstore_disks(&self, disks: &[StoreDisk]) -> Vec<TcpStoreDisk> {
        self.catalog_disks(disks)
            .into_iter()
            .map(|d| TcpStoreDisk {
                device_id: d.device_id,
                uuid: d.uuid,
                generation: d.generation,
                numa_node: d.numa_node,
            })
            .collect()
    }

    /// Mark the agent ready to serve peers (after replay) and start the control channel.
    fn start_serving(&self) {
        self.serving.set(true);
        self.start_control();
    }

    fn start_control(&self) {
        if self.control_started.get() || !self.serving.get() || !self.memory_registered.get() {
            return;
        }
        self.control_started.set(true);
        self.control.start(self.dispatcher.clone());
    }

    /// Report the keys found on the disks at startup.
    async fn replay_keys(self: Rc<Self>) {
        let located = self.g3.as_ref().map(|g| g.list_keys()).unwrap_or_default();
        let mut publisher: Option<Rc<dyn KeyChangeObserver>> = match (&self.etcd, &self.tcpstore) {
            (Some(e), _) if e.key_catalog() => Some(e.clone()),
            (None, Some(t)) => Some(t.clone()),
            _ => None,
        };
        for chunk in located.chunks(REPLAY_BATCH) {
            let changes: Vec<KeyChange> = chunk
                .iter()
                .map(|l| KeyChange {
                    kind: KeyChangeKind::Stored,
                    identity: identity_of(&l.identity),
                    device_id: l.device_id,
                    repeated: false,
                })
                .collect();
            if let Some(n) = &self.shared.notifier {
                n.enqueue(&changes);
            }
            if let Some(p) = &publisher {
                if let Err(e) = p.on_key_changes(KeyChanges::from(changes)).await {
                    tracing::warn!("Metadata replay of existing keys stopped: {e}");
                    publisher = None;
                }
            }
        }
        match &self.shared.notifier {
            Some(n) => {
                let thread = self.shared.thread.clone();
                n.when_delivered(move || {
                    let _ = thread.submit(|_| {
                        if let Some(c) = current_core() {
                            c.finish_replay();
                        }
                    });
                });
            }
            None => self.finish_replay(),
        }
    }

    fn finish_replay(&self) {
        self.shared.admitter.set_replaying(false);
        self.start_serving();
    }

    /// Register the regions (all or none); runs on the agent thread.
    pub(super) fn register_memory(&self, requests: &[super::regions::RegionItem]) -> Result<()> {
        let mut backend = CoreBackend { core: self };
        self.shared
            .regions
            .register_all(requests, &mut backend, || {
                let md = self
                    .transfer
                    .local_metadata()
                    .map_err(|e| Error::runtime(format!("UCX metadata export failed: {e}")))?;
                if let Some(e) = &self.etcd {
                    e.publish_transfer(md.clone());
                }
                if let Some(t) = &self.tcpstore {
                    t.publish_transfer(md.clone());
                }
                *self
                    .shared
                    .snapshot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some(md);
                Ok(())
            })?;
        self.memory_registered.set(true);
        self.start_control();
        Ok(())
    }

    /// Orderly shutdown: offline publication, control, peers,
    /// tasks, local storage.
    pub(super) async fn stop(self: Rc<Self>, mode: g3t::CloseMode) {
        let mut retain_ownership = false;
        if let Some(e) = &self.etcd {
            if let Err(err) = e.close().await {
                tracing::warn!("etcd close failed: {err}");
            }
        }
        if let Some(t) = &self.tcpstore {
            if let Err(err) = t.close().await {
                tracing::warn!("tcpstore close failed: {err}");
            }
        }
        self.control.stop();
        self.pool.close();
        self.factory.close();
        // Keep the runtime alive until every outstanding handler finished: user
        // batches, served peer requests (staging slots, UCX writes) and background work.
        if let Some(rt) = AgentRuntime::current() {
            let limit = self.drain_limit;
            if !rt.drain_tracked(limit).await {
                retain_ownership = true;
                self.shared
                    .close_failed
                    .store(true, std::sync::atomic::Ordering::Release);
                tracing::warn!(
                    "close: {} task(s) still running after {limit:?}; retaining native ownership",
                    rt.tracked_len()
                );
            }
        }
        if let Some(g3) = self.g3.as_ref().filter(|_| !retain_ownership) {
            let r = g3.close_for_shutdown(mode).await;
            if r.status != g3t::CloseStatus::Success {
                self.shared
                    .close_failed
                    .store(true, std::sync::atomic::Ordering::Release);
                tracing::error!("local storage close failed");
            }
            if !r.resources_retired {
                retain_ownership = true;
                self.shared
                    .close_failed
                    .store(true, std::sync::atomic::Ordering::Release);
                tracing::error!("local storage resources were not retired and are leaked");
            }
        }
        if retain_ownership {
            // Keep staging backing memory, registrations and caller-region reservations
            // alive together when a backend cannot prove that native access has ended.
            std::mem::forget(self.clone());
        }
        // Staging numbers stay readable for stats() after close.
        drop(self);
        drop_core();
    }
}

/// Region registration against the local store and UCX.
struct CoreBackend<'a> {
    core: &'a AgentCore,
}

impl RegionBackend for CoreBackend<'_> {
    fn register(&mut self, address: u64, length: u64) -> Result<RegistrationToken> {
        let mut token = RegistrationToken::default();
        if let Some(g3) = &self.core.g3 {
            let r = g3.register_memory(address as usize, length);
            match r.status {
                RegistrationStatus::Success => token = r.token,
                RegistrationStatus::InvalidArgument => {
                    return Err(Error::invalid("local storage rejected the memory region"))
                }
                _ => return Err(Error::runtime("local storage memory registration failed")),
            }
        }
        if self
            .core
            .transfer
            .register_memory(address as usize, length as usize)
            .is_err()
        {
            if token.id != 0 {
                if let Some(g3) = &self.core.g3 {
                    g3.deregister_memory(token);
                }
            }
            return Err(Error::runtime("UCX memory registration failed"));
        }
        Ok(token)
    }

    fn deregister(&mut self, address: u64, length: u64, region: &Region) -> Result<()> {
        if !self
            .core
            .transfer
            .deregister_memory(address as usize, length as usize)
        {
            return Err(Error::runtime("UCX memory deregistration failed"));
        }
        if let Some(g3) = &self.core.g3 {
            if region.token.id != 0 && g3.deregister_memory(region.token) != g3t::Status::Success {
                let _ = self
                    .core
                    .transfer
                    .register_memory(address as usize, length as usize);
                return Err(Error::runtime("local storage memory deregistration failed"));
            }
        }
        Ok(())
    }
}
