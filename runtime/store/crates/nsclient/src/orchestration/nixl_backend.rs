// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The NIXL implementation of the transfer backend.
//!
//! The backend turns a read or write plan into a NIXL transfer between a local
//! region and a remote segment. It loads a remote peer's metadata the first
//! time a transfer needs it. All its calls run on the transfer engine's
//! thread.

use std::collections::{HashMap, HashSet};

use nixl_store_types::internal::{MemoryType, PoolEpoch, RegionId, SegmentRef, TransferError};
use nixl_sys::{
    Agent, MemType, NixlDescriptor, NixlError, XferDescList, XferOp, XferRequest, XferStatus,
};
use tracing::{debug, warn};

use super::{RemoteTransfer, ResolvedPeer, TransferBackend, TransferPlan, TransferResult};
use crate::{NixlAgent, Region};

/// How the backend addresses one local region.
#[derive(Clone, Copy, Debug)]
struct LocalTarget {
    region_id: RegionId,
    pool_epoch: PoolEpoch,
    base_address: u64,
    length: u64,
    device_id: u64,
}

/// One transfer, resolved to the addresses NIXL needs.
#[derive(Debug, Eq, PartialEq)]
struct Endpoints<'a> {
    local_address: usize,
    local_device: u64,
    remote_address: usize,
    remote_device: u64,
    length: usize,
    remote_agent: &'a str,
}

impl LocalTarget {
    /// Resolves one transfer between a local range and a remote slot.
    ///
    /// Returns `BackendFailure` when the local range does not belong to this
    /// region and epoch or ends past it, the two lengths differ, the remote
    /// segment is not CPU memory, or an address range does not fit.
    fn resolve<'a>(&self, transfer: &'a RemoteTransfer) -> Result<Endpoints<'a>, TransferError> {
        let RemoteTransfer {
            local,
            slot: remote,
            peer,
        } = transfer;
        let descriptor = peer.metadata().remote_descriptor();
        let valid = local.region_id() == self.region_id
            && local.pool_epoch() == self.pool_epoch
            && local.length() == remote.length()
            && local
                .offset()
                .checked_add(local.length())
                .is_some_and(|end| end <= self.length)
            && peer.segment() == remote.segment_ref()
            && peer.pool_epoch() == remote.pool_epoch()
            && descriptor.memory_type() == MemoryType::CpuDram;
        if !valid {
            return Err(TransferError::BackendFailure);
        }
        let address = |base: u64, offset: u64, length: u64| {
            base.checked_add(offset)
                .filter(|start| start.checked_add(length).is_some())
                .and_then(|start| usize::try_from(start).ok())
                .ok_or(TransferError::BackendFailure)
        };
        let length = local.length();
        Ok(Endpoints {
            local_address: address(self.base_address, local.offset(), length)?,
            local_device: self.device_id,
            remote_address: address(descriptor.base_address(), remote.offset(), length)?,
            remote_device: descriptor.device_id(),
            length: usize::try_from(length).map_err(|_| TransferError::BackendFailure)?,
            remote_agent: descriptor.remote_agent(),
        })
    }
}

/// Resolves `transfer` against the local region it names.
///
/// Returns `BackendFailure` for a region that is not in `locals`, as for any
/// other range that does not belong to a known region.
fn resolve_local<'a>(
    locals: &HashMap<RegionId, LocalTarget>,
    transfer: &'a RemoteTransfer,
) -> Result<Endpoints<'a>, TransferError> {
    locals
        .get(&transfer.local.region_id())
        .ok_or(TransferError::BackendFailure)?
        .resolve(transfer)
}

/// A NIXL transfer that was started.
pub struct NixlRequest {
    request: XferRequest,
    /// Whether posting already completed the transfer.
    finished: bool,
}

/// The transfer backend that runs on a NIXL agent.
///
/// Create it on the thread that builds the transfer engine's backend. The agent
/// and the local memory must outlive it: stop the engine before shutting the
/// client core down.
pub struct NixlTransferBackend {
    agent: Agent,
    /// The name of `agent`.
    local_name: String,
    /// The registered local regions, by ID.
    locals: HashMap<RegionId, LocalTarget>,
    /// The remote agent of every segment incarnation whose metadata is loaded.
    loaded: HashMap<(SegmentRef, PoolEpoch), String>,
    /// The remote agents whose connection metadata is loaded.
    connected: HashSet<String>,
    /// Remote agents fenced after an uncertain write.
    fenced: HashSet<String>,
    /// The local and remote descriptor lists, reused by every transfer.
    local_descs: XferDescList<'static>,
    remote_descs: XferDescList<'static>,
}

impl NixlTransferBackend {
    /// Creates a backend that transfers between `regions` and remote segments
    /// through `agent`.
    ///
    /// Every region must be registered with `agent`. Local ranges in plans
    /// must name one of the regions and its pool epoch. Returns an error if
    /// NIXL cannot create the descriptor lists.
    pub fn new<'a, D: NixlDescriptor + 'a>(
        agent: &NixlAgent,
        regions: impl IntoIterator<Item = &'a Region<D>>,
    ) -> Result<Self, TransferError> {
        Self::starter(agent, regions)()
    }

    /// Returns a function that creates the backend as [`Self::new`] does.
    ///
    /// The backend cannot move between threads, but the function can: pass it
    /// to the transfer engine, which calls it on its own thread.
    pub fn starter<'a, D: NixlDescriptor + 'a>(
        agent: &NixlAgent,
        regions: impl IntoIterator<Item = &'a Region<D>>,
    ) -> impl FnOnce() -> Result<Self, TransferError> + Send + 'static {
        let local_name = agent.name();
        let agent = agent.inner().clone();
        let locals = regions
            .into_iter()
            .map(|region| {
                let target = LocalTarget {
                    region_id: region.config().id(),
                    pool_epoch: region.pool_epoch(),
                    base_address: region.base_address(),
                    length: region.config().length(),
                    device_id: region.memory().device_id(),
                };
                (target.region_id, target)
            })
            .collect::<HashMap<_, _>>();
        move || {
            Ok(Self {
                agent,
                local_name,
                locals,
                loaded: HashMap::new(),
                connected: HashSet::new(),
                fenced: HashSet::new(),
                local_descs: new_descriptors()?,
                remote_descs: new_descriptors()?,
            })
        }
    }

    /// Loads the metadata a transfer to `peer` needs, unless it is loaded.
    ///
    /// The connection metadata of a remote agent is loaded once. The segment's
    /// own metadata is loaded once per pool epoch.
    fn ensure_loaded(&mut self, peer: &ResolvedPeer) -> Result<(), TransferError> {
        let key = (peer.segment(), peer.pool_epoch());
        if self.loaded.contains_key(&key) {
            return Ok(());
        }
        let metadata = peer.metadata();
        let expected = metadata.remote_descriptor().remote_agent();
        if self.fenced.contains(expected) {
            return Err(TransferError::PeerFenced);
        }
        // NIXL knows its own memory, and refuses to load its own metadata.
        if expected == self.local_name {
            return Ok(());
        }
        if !self.connected.contains(expected) {
            self.load(metadata.connection_metadata(), expected)?;
            self.connected.insert(expected.to_owned());
            debug!(agent = expected, "connected to remote NIXL agent");
        }
        self.load(metadata.transport_metadata(), expected)?;
        self.loaded.insert(key, expected.to_owned());
        Ok(())
    }

    /// Loads one metadata blob and checks that it belongs to `expected`.
    fn load(&self, bytes: &[u8], expected: &str) -> Result<(), TransferError> {
        match self.agent.load_remote_md(bytes) {
            Ok(name) if name == expected => Ok(()),
            Ok(name) => {
                warn!(expected, name, "remote metadata names another agent");
                Err(TransferError::BackendFailure)
            }
            Err(error) => Err(map_error("load remote metadata", &error)),
        }
    }

    /// Creates and posts the NIXL transfer for resolved `endpoints`.
    fn start(
        &mut self,
        operation: XferOp,
        endpoints: &Endpoints,
    ) -> Result<NixlRequest, TransferError> {
        // NIXL copies the descriptors into the request, so the lists can be
        // reused as soon as it is created.
        self.local_descs.clear();
        self.local_descs.add_desc(
            endpoints.local_address,
            endpoints.length,
            endpoints.local_device,
        );
        self.remote_descs.clear();
        self.remote_descs.add_desc(
            endpoints.remote_address,
            endpoints.length,
            endpoints.remote_device,
        );
        let request = self
            .agent
            .create_xfer_req(
                operation,
                &self.local_descs,
                &self.remote_descs,
                endpoints.remote_agent,
                None,
            )
            .map_err(|error| map_error("create transfer", &error))?;
        let in_progress = self
            .agent
            .post_xfer_req(&request, None)
            .map_err(|error| map_error("post transfer", &error))?;
        Ok(NixlRequest {
            request,
            finished: !in_progress,
        })
    }
}

impl TransferBackend for NixlTransferBackend {
    type Request = NixlRequest;

    fn submit(&mut self, plan: &TransferPlan) -> Result<NixlRequest, TransferError> {
        let (operation, transfer) = match plan {
            TransferPlan::Read(transfer) => (XferOp::Read, transfer),
            TransferPlan::Write(transfer) => (XferOp::Write, transfer),
        };
        let endpoints = resolve_local(&self.locals, transfer)?;
        self.ensure_loaded(&transfer.peer)?;
        self.start(operation, &endpoints)
    }

    fn poll(&mut self, request: &mut NixlRequest) -> Option<TransferResult> {
        if request.finished {
            return Some(Ok(()));
        }
        match self.agent.get_xfer_status(&request.request) {
            Ok(XferStatus::Success) => Some(Ok(())),
            Ok(XferStatus::InProgress) => None,
            Err(error) => Some(Err(map_error("poll transfer", &error))),
        }
    }

    fn abandon(&mut self, request: NixlRequest) {
        // Releasing the request and fencing the endpoint do not prove that
        // outstanding accesses ended. Its buffers must remain quarantined.
        debug!("abandoning a transfer past its deadline");
        drop(request);
    }

    fn fence(&mut self, peer: &ResolvedPeer) -> Result<(), TransferError> {
        let agent = peer.metadata().remote_descriptor().remote_agent();
        // Mark first, so a failed disconnect still prevents reconnecting this
        // backend to an endpoint with an uncertain write.
        if self.fenced.insert(agent.to_owned()) {
            debug!(agent, "remote NIXL agent fenced");
        }
        self.loaded.retain(|_, loaded_agent| loaded_agent != agent);
        // Only an agent whose metadata this backend loaded is known to NIXL:
        // nixl-sys refuses an unknown name with `InvalidParam`, also after an
        // earlier fence dropped it.
        if !self.connected.remove(agent) {
            return Ok(());
        }
        // Dropping the remote metadata stops this backend from starting more
        // transfers to the peer. It is not known to cancel writes already
        // posted, which may still land, so callers must not reuse the buffers
        // of an uncertain write.
        match self.agent.invalidate_remote_md(agent) {
            // NIXL itself no longer knows the endpoint: nothing is left to cut off.
            Ok(()) | Err(NixlError::NotFound) => Ok(()),
            Err(error) => Err(map_error("fence remote endpoint", &error)),
        }
    }
}

/// Creates an empty descriptor list for CPU memory.
fn new_descriptors() -> Result<XferDescList<'static>, TransferError> {
    XferDescList::new(MemType::Dram).map_err(|error| map_error("create descriptors", &error))
}

/// Maps a NIXL error to the transfer error the operations understand.
///
/// "Not found" means NIXL no longer knows the remote agent or its memory, and
/// "remote disconnect" means the connection to it failed. The other errors
/// give no reason, so they are all a backend failure.
fn map_error(action: &str, error: &NixlError) -> TransferError {
    warn!(action, ?error, "NIXL call failed");
    match error {
        NixlError::NotFound | NixlError::RemoteDisconnect => TransferError::RemoteDisconnected,
        _ => TransferError::BackendFailure,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orchestration::test_support::{remote_slot, resolved_peer};
    use nixl_store_types::internal::{IpcBufferRef, SlotBufferRef};

    const BASE: u64 = 0x10_0000;

    fn staging() -> LocalTarget {
        LocalTarget {
            region_id: RegionId::new(1),
            pool_epoch: PoolEpoch::INITIAL,
            base_address: BASE,
            length: 1024,
            device_id: 0,
        }
    }

    fn range(offset: u64, length: u64) -> IpcBufferRef {
        IpcBufferRef::new(RegionId::new(1), offset, length, PoolEpoch::INITIAL)
    }

    /// Checks that endpoint resolution fails.
    fn assert_invalid(target: LocalTarget, local: IpcBufferRef, slot: SlotBufferRef) {
        let transfer = RemoteTransfer {
            local,
            slot,
            peer: resolved_peer(slot),
        };
        assert_eq!(
            target.resolve(&transfer),
            Err(TransferError::BackendFailure)
        );
    }

    #[test]
    fn endpoint_resolution_validates_addresses_and_errors() {
        let slot = remote_slot(10);
        let transfer = RemoteTransfer {
            local: range(64, 10),
            slot,
            peer: resolved_peer(slot),
        };
        let endpoints = staging().resolve(&transfer).unwrap();
        assert_eq!(
            endpoints,
            Endpoints {
                local_address: 0x10_0040,
                local_device: 0,
                // The test segment is registered at 0x1000 and the slot is at its start.
                remote_address: 0x1000,
                remote_device: 0,
                length: 10,
                remote_agent: "peer",
            }
        );

        // A second region resolves against its own base; an unknown one fails.
        let locals = HashMap::from([
            (RegionId::new(1), staging()),
            (
                RegionId::new(7),
                LocalTarget {
                    region_id: RegionId::new(7),
                    base_address: 0x9000,
                    ..staging()
                },
            ),
        ]);
        let slot = remote_slot(10);
        let in_region = |id: u64, offset| RemoteTransfer {
            local: IpcBufferRef::new(RegionId::new(id), offset, 10, PoolEpoch::INITIAL),
            slot,
            peer: resolved_peer(slot),
        };
        assert_eq!(
            resolve_local(&locals, &in_region(7, 16))
                .unwrap()
                .local_address,
            0x9010
        );
        assert_eq!(
            resolve_local(&locals, &in_region(1, 16))
                .unwrap()
                .local_address,
            0x10_0010
        );
        assert_eq!(
            resolve_local(&locals, &in_region(8, 0)),
            Err(TransferError::BackendFailure)
        );

        for local in [
            IpcBufferRef::new(RegionId::new(2), 0, 10, PoolEpoch::INITIAL),
            IpcBufferRef::new(RegionId::new(1), 0, 10, PoolEpoch::new(2)),
            range(0, 9),
            // Ends past the staging region.
            range(1020, 10),
        ] {
            assert_invalid(staging(), local, slot);
        }
        let mut target = staging();
        target.base_address = u64::MAX;
        assert_invalid(target, range(1, 10), slot);
        // The range itself would wrap around the address space.
        let mut target = staging();
        target.base_address = u64::MAX - 5;
        assert_invalid(target, range(0, 10), slot);

        assert_eq!(
            map_error("test", &NixlError::NotFound),
            TransferError::RemoteDisconnected
        );
        assert_eq!(
            map_error("test", &NixlError::RemoteDisconnect),
            TransferError::RemoteDisconnected
        );
        assert_eq!(
            map_error("test", &NixlError::BackendError),
            TransferError::BackendFailure
        );
    }
}
