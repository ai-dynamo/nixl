// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Composition root of the tasks.

use std::cell::RefCell;
use std::rc::Rc;

use super::delete::DeleteTask;
use super::exists::ExistsTask;
use super::exists_local::exists_local;
use super::load::{LoadItem, LoadOutcome, LoadTask};
use super::local_deleter::LocalDeleter;
use super::local_storer::{LocalStorer, StoreItem};
use super::requester::api::{RemoteLoad, RemoteStore};
use super::requester::loader::{RemoteLoader, RemoteLoaderConfig, REQUESTS_INFLIGHT};
use super::requester::storer::{RemoteStorer, RemoteStorerConfig};
use super::serve::load::{RemoteLoadServer, RemoteLoadServerConfig, TouchHook};
use super::serve::store::{RemoteStoreServer, RemoteStoreServerConfig};
use super::store::StoreTask;
use crate::directory::RemoteKeyLookup;
use crate::events::KeyChangeObserver;
use crate::g3::local_g3::{LocalG3, LocalStorage};
use crate::g3::types::{DeviceId, DeviceIdentity, DeviceStats, Key, RegistrationToken, Status};
use crate::peer::dispatcher::{HandlerResult, LocalFut, PeerRequestHandler};
use crate::peer::protocol::{DiskReport, PeerStatus, RemoteLoadReply, RemoteLoadRequest};
use crate::peer::protocol::{RemoteStoreReply, RemoteStoreRequest};
use crate::peer::rpc_client::PeerRpcClient;
use crate::placement::node_selector::{make_node_selector, random_seed};
use crate::placement::node_selector::{ConnectedPeers, NodeSelector};
use crate::placement::owner_window::OwnerWindows;
use crate::placement::store_placement::{StoreDisk, StorePlacement};
use crate::placement::store_reclaimer::{make_store_reclaimer, KeyLocation as OrderLocation};
use crate::staging::pool::StagingPool;
use crate::telemetry::{Context, SsdPoolingMetrics, StageMetrics};
use crate::tracked_g3::{make_disk_reclaimer, DiskReclaimer, SharedOrder, TrackedLocalG3};
use crate::transport::{RemoteTransfer, TransferDirectory};
use crate::types::{unix_ms_now, AgentConfig, DiskCapacity, DiskStatus, ObjectDescriptor};
use crate::types::{ObjectIdentity, PresenceResult, QueryStatus};

/// Configuration of the task factory.
#[derive(Clone)]
pub(crate) struct TaskFactoryConfig {
    /// This agent's name.
    pub(crate) self_name: String,
    /// The agent configuration: eviction, placement, timeouts and the staging layout.
    pub(crate) agent: AgentConfig,
    /// Agent-level metrics (volume of served requests, metadata lookups, ...).
    pub(crate) metrics: SsdPoolingMetrics,
    /// The local disks stores are placed on.
    pub(crate) disks: Vec<StoreDisk>,
    /// Token of the staging pool registered with the local G3 (needed to serve loads and
    /// stores; the default is none).
    pub(crate) staging_registration: RegistrationToken,
}

/// The agent's transfer machinery the remote half is built over.
pub(crate) struct RemoteDeps {
    /// The one staging pool.
    pub(crate) staging: StagingPool,
    /// UCX transfers to and from peers.
    pub(crate) transfer: RemoteTransfer,
    /// Transfer metadata of the peers.
    pub(crate) directory: Rc<dyn TransferDirectory>,
}

/// Creates and runs the tasks of one agent. Agent thread only.
pub(crate) struct TaskFactory {
    config: TaskFactoryConfig,
    raw: Option<Rc<LocalG3>>,
    order: SharedOrder,
    tracked: Option<TrackedLocalG3>,
    rpc: PeerRpcClient,
    lookup: Option<Rc<dyn RemoteKeyLookup>>,
    reclaimer: Rc<dyn DiskReclaimer>,
    local_storer: Rc<LocalStorer>,
    local_deleter: Rc<LocalDeleter>,
    selector: Rc<dyn NodeSelector>,
    windows: OwnerWindows,
    load: Rc<dyn RemoteLoad>,
    store: Rc<dyn RemoteStore>,
    serve_load: Option<RemoteLoadServer>,
    serve_store: RemoteStoreServer,
}

impl TaskFactory {
    /// Build the factory over `storage` (none without disks) with the local disks
    /// `config.disks`, and the requester engines and owner servers over `remote`. Owner
    /// loads need local disks; without them the load server answers `NOT_READY`. `observer`
    /// hears about stored / removed keys; `peers` feeds round-robin placement.
    pub(crate) fn new(
        config: TaskFactoryConfig,
        storage: Option<Rc<LocalG3>>,
        rpc: PeerRpcClient,
        lookup: Option<Rc<dyn RemoteKeyLookup>>,
        observer: Option<Rc<dyn KeyChangeObserver>>,
        peers: Rc<dyn ConnectedPeers>,
        remote: RemoteDeps,
    ) -> Self {
        let agent = &config.agent;
        let name = &config.self_name;
        let mapped_order = if agent.eviction.policy == crate::types::EvictionPolicy::Lru {
            storage.as_ref().and_then(|raw| raw.live_eviction_order())
        } else {
            None
        };
        let order: SharedOrder = Rc::new(RefCell::new(
            mapped_order.unwrap_or_else(|| make_store_reclaimer(agent.eviction.policy)),
        ));
        let tracked = storage
            .clone()
            .map(|s| TrackedLocalG3::new(s, order.clone()));
        let disk_ids: Vec<DeviceId> = config.disks.iter().map(|d| d.device_id).collect();
        let reclaimer =
            make_disk_reclaimer(tracked.clone(), disk_ids, agent.eviction, observer.clone());
        let local_storer = Rc::new(LocalStorer::new(
            tracked.clone(),
            name.clone(),
            StorePlacement::new(config.disks.clone()),
            reclaimer.clone(),
            observer.clone(),
        ));
        let local_deleter = Rc::new(LocalDeleter::new(tracked.clone(), observer));
        let selector: Rc<dyn NodeSelector> = Rc::from(make_node_selector(
            agent.placement,
            name.clone(),
            peers,
            random_seed(),
        ));
        let windows = OwnerWindows::new(REQUESTS_INFLIGHT);
        let (staging, transfer, directory) = (remote.staging, remote.transfer, remote.directory);
        let serve_store = RemoteStoreServer::new(
            staging.clone(),
            transfer.clone(),
            directory.clone(),
            local_storer.clone(),
            RemoteStoreServerConfig {
                store_timeout: agent.store_timeout,
                staging_registration: config.staging_registration,
                numa_node: agent.numa_node,
                metrics: config.metrics.clone(),
            },
        );
        let serve_load = storage.as_ref().map(|raw| {
            let touch: Option<TouchHook> = tracked
                .clone()
                .map(|t| Rc::new(move |keys: &[Key]| t.touch(keys)) as TouchHook);
            RemoteLoadServer::new(
                raw.clone(),
                staging.clone(),
                transfer,
                directory,
                RemoteLoadServerConfig {
                    load_timeout: agent.load_timeout,
                    pipeline_group_bytes: agent.pipeline_group_bytes,
                    staging_registration: config.staging_registration,
                    stages: StageMetrics::new(name),
                    metrics: config.metrics.clone(),
                },
                touch,
            )
        });
        let load = Rc::new(RemoteLoader::new(
            RemoteLoaderConfig {
                self_name: name.clone(),
                requests_inflight: REQUESTS_INFLIGHT,
                direct_receive: agent.direct_receive,
                load_timeout: agent.load_timeout,
                stages: StageMetrics::new(name),
            },
            rpc.clone(),
            staging,
            windows.clone(),
        ));
        let store = Rc::new(RemoteStorer::new(
            RemoteStorerConfig {
                self_name: name.clone(),
                slot_bytes: agent.staging_slot_bytes,
                store_timeout: agent.store_timeout,
            },
            rpc.clone(),
        ));
        Self {
            config,
            raw: storage,
            order,
            tracked,
            rpc,
            lookup,
            reclaimer,
            local_storer,
            local_deleter,
            selector,
            windows,
            load,
            store,
            serve_load,
            serve_store,
        }
    }

    /// Track the keys found on the disks at startup; they are evicted first.
    pub(crate) fn seed_eviction(&self) {
        let Some(raw) = &self.raw else {
            return;
        };
        let mut order = self.order.borrow_mut();
        if order.enabled() && !raw.has_live_region() {
            let located: Vec<OrderLocation> = raw
                .list_keys()
                .iter()
                .map(|l| OrderLocation {
                    identity: crate::placement::keys::order_id(&l.identity),
                    device_id: l.device_id,
                })
                .collect();
            order.seed(&located);
        }
    }

    /// Stop evicting and abort waiters of the owner windows.
    pub(crate) fn close(&self) {
        self.reclaimer.close();
        self.windows.close();
    }

    /// `batch_exists` task.
    pub(crate) async fn exists(
        &self,
        objects: Vec<ObjectDescriptor>,
        trace: Context,
    ) -> Vec<(ObjectIdentity, PresenceResult)> {
        ExistsTask::new(
            self.tracked.clone(),
            self.config.self_name.clone(),
            self.rpc.clone(),
            self.lookup.clone(),
            objects,
        )
        .with_telemetry(trace, self.config.metrics.clone())
        .exec()
        .await
    }

    /// `batch_delete` task: one result per object, `owner` unset.
    pub(crate) async fn delete(
        &self,
        objects: Vec<ObjectDescriptor>,
        trace: Context,
    ) -> Vec<(ObjectIdentity, PresenceResult)> {
        DeleteTask::new(
            self.local_deleter.clone(),
            self.config.self_name.clone(),
            self.rpc.clone(),
            self.lookup.clone(),
            objects,
        )
        .with_telemetry(trace, self.config.metrics.clone())
        .exec()
        .await
    }

    /// `batch_store` task.
    pub(crate) async fn store(&self, items: Vec<StoreItem>, trace: Context) -> Vec<PresenceResult> {
        StoreTask::new(
            self.local_storer.clone(),
            self.selector.clone(),
            self.store.clone(),
            items,
        )
        .with_telemetry(trace, self.config.metrics.clone())
        .exec()
        .await
    }

    /// `batch_load` task.
    pub(crate) async fn load(&self, items: Vec<LoadItem>, trace: Context) -> LoadOutcome {
        LoadTask::new(
            self.tracked.clone(),
            self.config.self_name.clone(),
            self.lookup.clone(),
            self.load.clone(),
            items,
        )
        .with_telemetry(trace, self.config.metrics.clone())
        .exec()
        .await
    }

    /// Presence of identities on the local disks.
    pub(crate) fn exists_local(&self, ids: &[ObjectIdentity]) -> Vec<QueryStatus> {
        exists_local(self.tracked.as_ref(), ids)
    }

    /// The space accounting of the local disks in configuration order, as of now.
    pub(crate) fn disk_report(&self) -> DiskReport {
        let ids: Vec<DeviceId> = self.config.disks.iter().map(|d| d.device_id).collect();
        let disks = match &self.tracked {
            Some(t) => disk_capacities(&t.stats(&ids), &t.identities(&ids)),
            None => Vec::new(),
        };
        DiskReport {
            sampled_at_ms: unix_ms_now(),
            disks,
        }
    }

    /// Owner side of LOAD_BATCH.
    pub(crate) async fn serve_remote_load(&self, request: RemoteLoadRequest) -> RemoteLoadReply {
        match &self.serve_load {
            Some(server) => server.serve(request).await,
            None => RemoteLoadReply {
                status: PeerStatus::NotReady,
                results: Vec::new(),
            },
        }
    }

    /// Owner side of STORE_BATCH.
    pub(crate) async fn serve_remote_store(&self, request: RemoteStoreRequest) -> RemoteStoreReply {
        self.serve_store.serve(request).await
    }
}

/// Join the allocator counters and the identities of the same devices (same order).
fn disk_capacities(stats: &[DeviceStats], identities: &[DeviceIdentity]) -> Vec<DiskCapacity> {
    stats
        .iter()
        .zip(identities)
        .filter_map(|(s, i)| {
            // A device the owner does not know (or does not serve now) has no entry.
            if i.status != Status::Success {
                return None;
            }
            let status = match s.status {
                Status::Success => DiskStatus::Ok,
                Status::IoError => DiskStatus::Failed,
                _ => return None,
            };
            // A failed disk keeps its identity; its numbers are 0 ("unusable", not "full").
            let ok = status == DiskStatus::Ok;
            let n = |v: u64| if ok { v } else { 0 };
            Some(DiskCapacity {
                device_id: s.device_id,
                disk_uuid: i.uuid.clone(),
                generation: i.generation.clone(),
                status,
                unit_bytes: s.unit_bytes,
                capacity_bytes: n(s.data_bytes),
                used_bytes: n(s.allocated_bytes),
                reserved_bytes: n(s.reserved_bytes),
                free_bytes: n(s.free_bytes),
                pending_reclaim_bytes: 0, // a removal frees its extents at once
                live_records: n(s.live_records),
            })
        })
        .collect()
}

impl PeerRequestHandler for TaskFactory {
    fn serve_delete(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        Box::pin(async move { Ok(self.local_deleter.delete(&ids, &Context::default()).await) })
    }

    fn serve_disk_stats(&self) -> LocalFut<'_, HandlerResult<DiskReport>> {
        Box::pin(async move { Ok(self.disk_report()) })
    }

    fn serve_exists(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        Box::pin(async move { Ok(self.exists_local(&ids)) })
    }

    fn serve_load(
        &self,
        request: RemoteLoadRequest,
    ) -> LocalFut<'_, HandlerResult<RemoteLoadReply>> {
        Box::pin(async move { Ok(self.serve_remote_load(request).await) })
    }

    fn serve_store(
        &self,
        request: RemoteStoreRequest,
    ) -> LocalFut<'_, HandlerResult<RemoteStoreReply>> {
        Box::pin(async move { Ok(self.serve_remote_store(request).await) })
    }
}

#[cfg(test)]
mod disk_capacity_tests {
    use super::*;

    fn stats(id: DeviceId, status: Status) -> DeviceStats {
        DeviceStats {
            device_id: id,
            status,
            unit_bytes: 4096,
            data_bytes: 1 << 20,
            free_bytes: 1 << 19,
            reserved_bytes: 4096,
            allocated_bytes: (1 << 19) - 4096,
            live_records: 3,
        }
    }

    fn identity(id: DeviceId, status: Status) -> DeviceIdentity {
        DeviceIdentity {
            device_id: id,
            status,
            uuid: "0b8e6a0e-5c3e-4b1a-9d49-6b9c2d1f7a10".into(),
            generation: "1".into(),
        }
    }

    #[test]
    fn failed_disk_keeps_its_identity_and_zeroes_the_numbers() {
        let s = [stats(1, Status::Success), stats(2, Status::IoError)];
        let i = [identity(1, Status::Success), identity(2, Status::Success)];
        let d = disk_capacities(&s, &i);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].status, DiskStatus::Ok);
        assert_eq!(d[0].free_bytes, 1 << 19);
        assert_eq!(d[0].live_records, 3);
        let f = &d[1];
        assert_eq!(f.status, DiskStatus::Failed);
        assert_eq!((f.device_id, f.generation.as_str()), (2, "1"));
        assert_eq!(f.disk_uuid, "0b8e6a0e-5c3e-4b1a-9d49-6b9c2d1f7a10");
        assert_eq!(
            [
                f.capacity_bytes,
                f.used_bytes,
                f.reserved_bytes,
                f.free_bytes,
                f.live_records
            ],
            [0; 5]
        );
    }

    #[test]
    fn devices_unknown_to_the_owner_have_no_entry() {
        let s = [stats(1, Status::NotFound), stats(2, Status::Success)];
        let i = [identity(1, Status::NotFound), identity(2, Status::Success)];
        let d = disk_capacities(&s, &i);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].device_id, 2);
    }
}
