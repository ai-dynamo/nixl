// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, CapacityReport, CapacityReportSeq, Heartbeat,
    MemoryType, NixlRemoteDescriptor, PeerId, PoolEpoch, RegionId, RegisterRequest, RejoinRequest,
    SegmentId, SegmentInfo, SegmentRef, StableSegmentMetadata,
};

use crate::placement::{PlacementCandidate, PlacementScope};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Membership {
    Registering,
    Active,
    Draining,
    Drained,
    Removed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Liveness {
    Live,
    Reconnecting { deadline: Instant },
    DeclaredDead,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SegmentMembership {
    Registering,
    Active,
    Draining,
    Drained,
}

struct ConnectionDetails {
    transport_metadata: Arc<[u8]>,
}

/// Stable registration fields.
struct SegmentRegistration {
    region_id: RegionId,
    pool_epoch: PoolEpoch,
    remote_descriptor: NixlRemoteDescriptor,
    allocation_authority: AllocationAuthority,
    allocation_constraints: AllocationConstraints,
    total_capacity: u64,
    transport_metadata: Arc<[u8]>,
}

enum SegmentCapacityState {
    NsClient {
        /// The reported total slot count of each slot size.
        by_slot_size: HashMap<u64, u64>,
        /// Advisory `(free, total)` bytes: the free bytes of all reported
        /// size classes and the segment's capacity.
        advisory_capacity: (u64, u64),
        largest_allocatable_extent: Option<u64>,
        last_report_seq: CapacityReportSeq,
    },
    ManagerOwned,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub(crate) enum CatalogError {
    #[error("duplicate segment")]
    DuplicateSegment,
    #[error("invalid capacity report")]
    InvalidCapacityReport,
    #[error("size-class layout changed")]
    ChangedClassLayout,
    #[error("invalid pool epoch")]
    InvalidPoolEpoch,
    #[error("invalid allocation constraints")]
    InvalidAllocationConstraints,
    #[error("segment total capacity cannot satisfy its minimum object size")]
    InvalidTotalCapacity,
    #[error("invalid NIXL remote descriptor")]
    InvalidRemoteDescriptor,
    #[error("peer ID space exhausted")]
    PeerIdExhausted,
    #[error("unknown peer")]
    UnknownPeer,
    #[error("unknown segment")]
    UnknownSegment,
    #[error("segment is unavailable")]
    SegmentUnavailable,
    #[error("segment allocation authority does not permit local allocation")]
    InvalidAllocationAuthority,
    #[error("object length violates segment allocation constraints")]
    InvalidObjectLength,
    #[error("peer or segment is not fully drained")]
    SegmentNotDrained,
    #[error("invalid membership transition")]
    InvalidMembershipTransition,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SegmentEpochRequirement {
    segment_id: SegmentId,
    minimum_next_epoch: PoolEpoch,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum IncarnationStatus {
    Current,
    ReRegistrationRequired {
        minimum_next_epochs: Vec<SegmentEpochRequirement>,
    },
    NewRegistrationRequired,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReportDisposition {
    Applied,
    IgnoredStale,
}

/// Segment membership layered over the latest registration snapshot.
pub(crate) struct CatalogSegmentEntry {
    membership: SegmentMembership,
    registration: SegmentRegistration,
    capacity: SegmentCapacityState,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CatalogSegmentMetadata {
    segment_ref: SegmentRef,
    region_id: RegionId,
    pool_epoch: PoolEpoch,
    memory_type: MemoryType,
    allocation_authority: AllocationAuthority,
    allocation_constraints: AllocationConstraints,
    total_capacity: u64,
    transport_metadata: Arc<[u8]>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CatalogPeerMetadata {
    peer_id: PeerId,
    transport_metadata: Arc<[u8]>,
}

struct PeerCatalogEntry {
    membership: Membership,
    liveness: Liveness,
    connection: ConnectionDetails,
    segments: HashMap<SegmentId, CatalogSegmentEntry>,
}

/// Registry of registered participants, liveness, connections, and segment metadata.
pub(crate) struct ClientCatalog {
    // Lock order: peer mutex before registry write lock or global candidate lock.
    // TODO: Consider a per-peer RwLock if profiling shows same-peer admissions contend.
    peers: RwLock<HashMap<PeerId, Arc<Mutex<PeerCatalogEntry>>>>,
    /// Active Manager-owned segments of available peers with their total
    /// capacity, sorted by peer and segment ID. Updated under the owning
    /// peer's mutex in the same step that changes its availability.
    global_candidates: RwLock<Vec<(PlacementCandidate, u64)>>,
    next_peer_id: AtomicU64,
}

impl SegmentEpochRequirement {
    pub(crate) const fn segment_id(&self) -> SegmentId {
        self.segment_id
    }

    pub(crate) const fn minimum_next_epoch(&self) -> PoolEpoch {
        self.minimum_next_epoch
    }
}

impl CatalogSegmentMetadata {
    pub(crate) const fn segment_ref(&self) -> SegmentRef {
        self.segment_ref
    }

    pub(crate) const fn region_id(&self) -> RegionId {
        self.region_id
    }

    pub(crate) const fn pool_epoch(&self) -> PoolEpoch {
        self.pool_epoch
    }

    pub(crate) const fn memory_type(&self) -> MemoryType {
        self.memory_type
    }

    pub(crate) const fn allocation_authority(&self) -> AllocationAuthority {
        self.allocation_authority
    }

    pub(crate) const fn allocation_constraints(&self) -> AllocationConstraints {
        self.allocation_constraints
    }

    pub(crate) const fn total_capacity(&self) -> u64 {
        self.total_capacity
    }

    pub(crate) fn transport_metadata(&self) -> &[u8] {
        &self.transport_metadata
    }
}

impl CatalogPeerMetadata {
    pub(crate) const fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    pub(crate) fn transport_metadata(&self) -> &[u8] {
        &self.transport_metadata
    }
}

impl ClientCatalog {
    pub(crate) fn new() -> Self {
        Self {
            peers: RwLock::new(HashMap::new()),
            global_candidates: RwLock::new(Vec::new()),
            next_peer_id: AtomicU64::new(1),
        }
    }

    /// Validates and provisionally stores one peer and its advertised segments.
    pub(crate) fn register(&self, request: &RegisterRequest) -> Result<PeerId, CatalogError> {
        let segments = build_segment_entries(request.segments(), |info| {
            if info.pool_epoch() != PoolEpoch::INITIAL {
                return Err(CatalogError::InvalidPoolEpoch);
            }
            Ok(())
        })?;

        let peer_id = PeerId::new(
            self.next_peer_id
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .map_err(|_| CatalogError::PeerIdExhausted)?,
        );
        self.peers.write().unwrap().insert(
            peer_id,
            Arc::new(Mutex::new(PeerCatalogEntry {
                membership: Membership::Registering,
                liveness: Liveness::Live,
                connection: ConnectionDetails {
                    transport_metadata: Arc::from(request.transport_metadata()),
                },
                segments,
            })),
        );
        Ok(peer_id)
    }

    /// Makes a provisionally registered peer available for later catalog flows.
    pub(crate) fn activate_peer(&self, peer_id: PeerId) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();
        if peer.membership != Membership::Registering
            || peer
                .segments
                .values()
                .any(|segment| segment.membership != SegmentMembership::Active)
        {
            return Err(CatalogError::InvalidMembershipTransition);
        }
        peer.membership = Membership::Active;
        let mut candidates = self.global_candidates.write().unwrap();
        candidates.extend(
            peer.segments
                .iter()
                .filter(|(_, segment)| {
                    segment.registration.allocation_authority == AllocationAuthority::Manager
                })
                .map(|(&segment_id, segment)| segment.global_candidate(peer_id, segment_id)),
        );
        candidates.sort_unstable_by_key(|(candidate, _)| {
            let segment_ref = candidate.segment_ref();
            (segment_ref.peer_id().get(), segment_ref.segment_id().get())
        });
        Ok(())
    }

    /// Activates one registered segment after its external setup succeeds.
    pub(crate) fn activate_segment(
        &self,
        peer_id: PeerId,
        segment_id: SegmentId,
    ) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();
        if peer.membership != Membership::Registering {
            return Err(CatalogError::InvalidMembershipTransition);
        }
        let segment = peer
            .segments
            .get_mut(&segment_id)
            .ok_or(CatalogError::UnknownSegment)?;
        if segment.membership != SegmentMembership::Registering {
            return Err(CatalogError::InvalidMembershipTransition);
        }
        segment.membership = SegmentMembership::Active;
        Ok(())
    }

    /// Removes a provisional peer when coordinated registration setup fails.
    ///
    /// Returns the IDs of the segments the peer registered, so their external
    /// setup can be undone.
    pub(crate) fn abort_registration(
        &self,
        peer_id: PeerId,
    ) -> Result<Vec<SegmentId>, CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();
        if peer.membership != Membership::Registering {
            return Err(CatalogError::InvalidMembershipTransition);
        }
        peer.membership = Membership::Removed;
        let segment_ids = peer.segments.keys().copied().collect();
        self.peers.write().unwrap().remove(&peer_id);
        Ok(segment_ids)
    }

    pub(crate) fn rejoin(
        &self,
        _request: &RejoinRequest,
    ) -> Result<IncarnationStatus, CatalogError> {
        unimplemented!()
    }

    pub(crate) fn heartbeat(&self, _heartbeat: &Heartbeat) -> IncarnationStatus {
        unimplemented!()
    }

    pub(crate) fn mark_reconnecting(
        &self,
        _peer_id: PeerId,
        _deadline: Instant,
    ) -> Result<(), CatalogError> {
        unimplemented!()
    }

    pub(crate) fn declare_dead(&self, _peer_id: PeerId) -> Result<(), CatalogError> {
        unimplemented!()
    }

    /// Fences an active peer from new work before coordinated resource cleanup.
    pub(crate) fn begin_draining(&self, peer_id: PeerId) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();
        if peer.membership != Membership::Active {
            return Err(CatalogError::InvalidMembershipTransition);
        }

        peer.membership = Membership::Draining;
        for segment in peer.segments.values_mut() {
            if segment.membership == SegmentMembership::Active {
                segment.membership = SegmentMembership::Draining;
            }
        }
        self.global_candidates
            .write()
            .unwrap()
            .retain(|(candidate, _)| candidate.segment_ref().peer_id() != peer_id);
        Ok(())
    }

    /// Fences one active segment without changing the peer lifecycle.
    pub(crate) fn begin_segment_draining(
        &self,
        peer_id: PeerId,
        segment_id: SegmentId,
    ) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();
        if peer.membership != Membership::Active {
            return Err(CatalogError::InvalidMembershipTransition);
        }
        let segment = peer
            .segments
            .get_mut(&segment_id)
            .ok_or(CatalogError::UnknownSegment)?;
        if segment.membership != SegmentMembership::Active {
            return Err(CatalogError::InvalidMembershipTransition);
        }
        let is_manager_owned =
            segment.registration.allocation_authority == AllocationAuthority::Manager;
        segment.membership = SegmentMembership::Draining;
        if is_manager_owned {
            let segment_ref = SegmentRef::new(peer_id, segment_id);
            self.global_candidates
                .write()
                .unwrap()
                .retain(|(candidate, _)| candidate.segment_ref() != segment_ref);
        }
        Ok(())
    }

    /// Records that external slot and allocator state for a peer is fully drained.
    pub(crate) fn confirm_drained(&self, peer_id: PeerId) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();
        if peer.membership != Membership::Draining
            || peer.segments.values().any(|segment| {
                !matches!(
                    segment.membership,
                    SegmentMembership::Draining | SegmentMembership::Drained
                )
            })
        {
            return Err(CatalogError::SegmentNotDrained);
        }
        peer.membership = Membership::Drained;
        for segment in peer.segments.values_mut() {
            segment.membership = SegmentMembership::Drained;
        }
        Ok(())
    }

    /// Records that external slot and allocator state for one segment is drained.
    pub(crate) fn confirm_segment_drained(
        &self,
        peer_id: PeerId,
        segment_id: SegmentId,
    ) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();
        if !matches!(peer.membership, Membership::Active | Membership::Draining) {
            return Err(CatalogError::InvalidMembershipTransition);
        }
        let segment = peer
            .segments
            .get_mut(&segment_id)
            .ok_or(CatalogError::UnknownSegment)?;
        if segment.membership != SegmentMembership::Draining {
            return Err(CatalogError::SegmentNotDrained);
        }
        segment.membership = SegmentMembership::Drained;
        Ok(())
    }

    /// Removes a drained peer after all of its segments have been removed.
    pub(crate) fn remove_peer(&self, peer_id: PeerId) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();

        match peer.membership {
            Membership::Drained => {}
            Membership::Draining => return Err(CatalogError::SegmentNotDrained),
            _ => return Err(CatalogError::InvalidMembershipTransition),
        }

        if !peer.segments.is_empty() {
            return Err(CatalogError::SegmentNotDrained);
        }

        peer.membership = Membership::Removed;
        self.peers.write().unwrap().remove(&peer_id);
        Ok(())
    }

    /// Removes a segment after external drain completion has been confirmed.
    pub(crate) fn remove_segment(
        &self,
        peer_id: PeerId,
        segment_id: SegmentId,
    ) -> Result<(), CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let mut peer = peer.lock().unwrap();

        let segment = peer
            .segments
            .get(&segment_id)
            .ok_or(CatalogError::UnknownSegment)?;
        match segment.membership {
            SegmentMembership::Drained => {}
            SegmentMembership::Draining => return Err(CatalogError::SegmentNotDrained),
            _ => return Err(CatalogError::InvalidMembershipTransition),
        }

        peer.segments.remove(&segment_id);
        Ok(())
    }

    /// Reports a segment's current registration regardless of its lifecycle state.
    /// Data-path callers must use [`Self::with_active_segment`] so the epoch is
    /// fenced.
    pub(crate) fn segment_metadata(
        &self,
        segment_ref: SegmentRef,
    ) -> Result<CatalogSegmentMetadata, CatalogError> {
        let peer = self.peer_entry(segment_ref.peer_id())?;
        let peer = peer.lock().unwrap();
        let segment = peer
            .segments
            .get(&segment_ref.segment_id())
            .ok_or(CatalogError::UnknownSegment)?;
        Ok(segment.metadata(segment_ref))
    }

    /// Returns copies of a segment's registered NIXL descriptor and transport
    /// metadata, and of its peer's connection metadata, with the pool epoch
    /// they are valid for, regardless of the segment's lifecycle state.
    pub(crate) fn stable_metadata(
        &self,
        segment_ref: SegmentRef,
    ) -> Result<StableSegmentMetadata, CatalogError> {
        let peer = self.peer_entry(segment_ref.peer_id())?;
        let (pool_epoch, remote_descriptor, transport_metadata, connection_metadata) = {
            let peer = peer.lock().unwrap();
            let segment = peer
                .segments
                .get(&segment_ref.segment_id())
                .ok_or(CatalogError::UnknownSegment)?;
            (
                segment.registration.pool_epoch,
                segment.registration.remote_descriptor.clone(),
                Arc::clone(&segment.registration.transport_metadata),
                Arc::clone(&peer.connection.transport_metadata),
            )
        };
        Ok(StableSegmentMetadata::new(
            pool_epoch,
            remote_descriptor,
            transport_metadata.to_vec(),
            connection_metadata.to_vec(),
        ))
    }

    /// Reports a peer's connection details regardless of its lifecycle state.
    pub(crate) fn peer_metadata(
        &self,
        peer_id: PeerId,
    ) -> Result<CatalogPeerMetadata, CatalogError> {
        let peer = self.peer_entry(peer_id)?;
        let peer = peer.lock().unwrap();
        Ok(CatalogPeerMetadata {
            peer_id,
            transport_metadata: Arc::clone(&peer.connection.transport_metadata),
        })
    }

    /// Runs synchronous admission work while the segment lifecycle is stable.
    ///
    /// The callback must not perform I/O, wait for external acknowledgements,
    /// or re-enter the catalog.
    pub(crate) fn with_active_segment<T, E>(
        &self,
        segment_ref: SegmentRef,
        expected_epoch: PoolEpoch,
        admit: impl FnOnce(&CatalogSegmentEntry) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<CatalogError>,
    {
        let peer = self.peer_entry(segment_ref.peer_id())?;
        let peer = peer.lock().unwrap();
        let segment = peer
            .segments
            .get(&segment_ref.segment_id())
            .ok_or(CatalogError::UnknownSegment)?;
        if !peer.is_available() || segment.membership != SegmentMembership::Active {
            return Err(CatalogError::SegmentUnavailable.into());
        }
        if segment.registration.pool_epoch != expected_epoch {
            return Err(CatalogError::InvalidPoolEpoch.into());
        }

        admit(segment)
    }

    /// Validates local admission and runs it while the selected segment is stable.
    pub(crate) fn with_validated_local_allocation<T, E>(
        &self,
        segment_ref: SegmentRef,
        expected_epoch: PoolEpoch,
        value_length: u64,
        admit: impl FnOnce(&CatalogSegmentMetadata) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<CatalogError>,
    {
        self.with_active_segment(segment_ref, expected_epoch, |segment| {
            validate_admission(segment, AllocationAuthority::NsClient, value_length)?;
            admit(&segment.metadata(segment_ref))
        })
    }

    /// Validates a selected Global candidate and admits it while its segment is stable.
    pub(crate) fn with_validated_global_placement<T, E>(
        &self,
        candidate: PlacementCandidate,
        value_length: u64,
        admit: impl FnOnce(&CatalogSegmentEntry) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<CatalogError>,
    {
        self.with_active_segment(candidate.segment_ref(), candidate.pool_epoch(), |segment| {
            validate_admission(segment, AllocationAuthority::Manager, value_length)?;
            admit(segment)
        })
    }

    /// Applies a newer advisory capacity report for one active Local segment.
    pub(crate) fn apply_capacity_report(
        &self,
        segment_ref: SegmentRef,
        expected_epoch: PoolEpoch,
        report: &CapacityReport,
    ) -> Result<ReportDisposition, CatalogError> {
        let peer = self.peer_entry(segment_ref.peer_id())?;
        let mut peer = peer.lock().unwrap();
        if !peer.is_available() {
            return Err(CatalogError::SegmentUnavailable);
        }
        let segment = peer
            .segments
            .get_mut(&segment_ref.segment_id())
            .ok_or(CatalogError::UnknownSegment)?;
        if segment.membership != SegmentMembership::Active {
            return Err(CatalogError::SegmentUnavailable);
        }
        if segment.registration.pool_epoch != expected_epoch {
            return Err(CatalogError::InvalidPoolEpoch);
        }
        segment.apply_capacity_report(report)
    }

    pub(crate) fn local_placement_candidates(
        &self,
        requester: PeerId,
        memory_type: Option<MemoryType>,
        value_length: u64,
    ) -> Vec<PlacementCandidate> {
        let Ok(peer) = self.peer_entry(requester) else {
            return Vec::new();
        };
        peer.lock().unwrap().placement_candidates(
            requester,
            memory_type,
            value_length,
            AllocationAuthority::NsClient,
            PlacementScope::RequesterLocal,
        )
    }

    pub(crate) fn eligible_global_segments(
        &self,
        memory_type: Option<MemoryType>,
        value_length: u64,
    ) -> Vec<PlacementCandidate> {
        self.global_placement_candidates(memory_type, value_length)
    }

    fn peer_entry(&self, peer_id: PeerId) -> Result<Arc<Mutex<PeerCatalogEntry>>, CatalogError> {
        self.peers
            .read()
            .unwrap()
            .get(&peer_id)
            .cloned()
            .ok_or(CatalogError::UnknownPeer)
    }

    fn global_placement_candidates(
        &self,
        memory_type: Option<MemoryType>,
        value_length: u64,
    ) -> Vec<PlacementCandidate> {
        let all = self.global_candidates.read().unwrap();
        let mut candidates = Vec::with_capacity(all.len());
        candidates.extend(
            all.iter()
                .filter(|(candidate, total_capacity)| {
                    memory_type.is_none_or(|required| candidate.memory_type() == required)
                        && admits_length(
                            candidate.allocation_constraints(),
                            *total_capacity,
                            value_length,
                        )
                })
                .map(|(candidate, _)| *candidate),
        );
        candidates
    }
}

impl From<&SegmentInfo> for SegmentRegistration {
    /// Copies the immutable registration fields from a validated wire record.
    fn from(info: &SegmentInfo) -> Self {
        Self {
            region_id: info.region_id(),
            pool_epoch: info.pool_epoch(),
            remote_descriptor: info.remote_descriptor().clone(),
            allocation_authority: info.allocation_authority(),
            allocation_constraints: info.allocation_constraints(),
            total_capacity: info.total_capacity_bytes(),
            transport_metadata: Arc::from(info.transport_metadata()),
        }
    }
}

impl TryFrom<&SegmentInfo> for CatalogSegmentEntry {
    type Error = CatalogError;

    /// Validates and normalizes one advertised segment into catalog state.
    fn try_from(info: &SegmentInfo) -> Result<Self, Self::Error> {
        if !info.allocation_constraints().is_valid() {
            return Err(CatalogError::InvalidAllocationConstraints);
        }
        let descriptor = info.remote_descriptor();
        if descriptor.remote_agent().is_empty()
            || descriptor
                .base_address()
                .checked_add(info.total_capacity_bytes())
                .is_none()
        {
            return Err(CatalogError::InvalidRemoteDescriptor);
        }
        if !admits_length(
            info.allocation_constraints(),
            info.total_capacity_bytes(),
            info.allocation_constraints().minimum_object_size_bytes(),
        ) {
            return Err(CatalogError::InvalidTotalCapacity);
        }
        Ok(Self {
            membership: SegmentMembership::Registering,
            registration: SegmentRegistration::from(info),
            capacity: SegmentCapacityState::try_from(info)?,
        })
    }
}

impl PeerCatalogEntry {
    fn is_available(&self) -> bool {
        self.membership == Membership::Active && self.liveness == Liveness::Live
    }

    fn placement_candidates(
        &self,
        peer_id: PeerId,
        memory_type: Option<MemoryType>,
        value_length: u64,
        authority: AllocationAuthority,
        scope: PlacementScope,
    ) -> Vec<PlacementCandidate> {
        if !self.is_available() {
            return Vec::new();
        }
        let mut candidates: Vec<_> = self
            .segments
            .iter()
            .filter_map(|(&segment_id, segment)| {
                if segment.membership != SegmentMembership::Active
                    || segment.registration.allocation_authority != authority
                    || memory_type.is_some_and(|required| {
                        segment.registration.remote_descriptor.memory_type() != required
                    })
                    || !admits_length(
                        segment.registration.allocation_constraints,
                        segment.registration.total_capacity,
                        value_length,
                    )
                {
                    return None;
                }
                Some(segment.placement_candidate(
                    peer_id,
                    segment_id,
                    scope,
                    segment.capacity.advisory_capacity(),
                ))
            })
            .collect();
        candidates.sort_by_key(|candidate| candidate.segment_ref().segment_id().get());
        candidates
    }
}

impl CatalogSegmentEntry {
    fn apply_capacity_report(
        &mut self,
        report: &CapacityReport,
    ) -> Result<ReportDisposition, CatalogError> {
        self.capacity
            .apply_report(report, self.registration.total_capacity)
    }

    fn metadata(&self, segment_ref: SegmentRef) -> CatalogSegmentMetadata {
        CatalogSegmentMetadata {
            segment_ref,
            region_id: self.registration.region_id,
            pool_epoch: self.registration.pool_epoch,
            memory_type: self.registration.remote_descriptor.memory_type(),
            allocation_authority: self.registration.allocation_authority,
            allocation_constraints: self.registration.allocation_constraints,
            total_capacity: self.registration.total_capacity,
            transport_metadata: Arc::clone(&self.registration.transport_metadata),
        }
    }

    /// Returns the Global candidate entry of this segment and its total capacity.
    fn global_candidate(
        &self,
        peer_id: PeerId,
        segment_id: SegmentId,
    ) -> (PlacementCandidate, u64) {
        (
            self.placement_candidate(
                peer_id,
                segment_id,
                PlacementScope::Global,
                self.capacity.advisory_capacity(),
            ),
            self.registration.total_capacity,
        )
    }

    fn placement_candidate(
        &self,
        peer_id: PeerId,
        segment_id: SegmentId,
        scope: PlacementScope,
        advisory_capacity: Option<(u64, u64)>,
    ) -> PlacementCandidate {
        PlacementCandidate::new(
            SegmentRef::new(peer_id, segment_id),
            self.registration.pool_epoch,
            self.registration.remote_descriptor.memory_type(),
            self.registration.allocation_constraints,
            scope,
            advisory_capacity,
        )
    }
}

impl TryFrom<&SegmentInfo> for SegmentCapacityState {
    type Error = CatalogError;

    fn try_from(info: &SegmentInfo) -> Result<Self, Self::Error> {
        match info.capacity_report() {
            Some(report) => Self::from_report(report, info.total_capacity_bytes()),
            None => Ok(Self::ManagerOwned),
        }
    }
}

impl SegmentCapacityState {
    fn from_report(report: &CapacityReport, segment_capacity: u64) -> Result<Self, CatalogError> {
        if report.report_seq().is_zero() || report.by_size_class().is_empty() {
            return Err(CatalogError::InvalidCapacityReport);
        }

        let mut by_slot_size = HashMap::with_capacity(report.by_size_class().len());
        let mut free_bytes = 0_u64;
        let mut largest_allocatable_extent = None;
        for class in report.by_size_class() {
            let class_total = class
                .slot_size_bytes()
                .checked_mul(class.total_count())
                .ok_or(CatalogError::InvalidCapacityReport)?;
            let class_free = class
                .slot_size_bytes()
                .checked_mul(class.free_count())
                .ok_or(CatalogError::InvalidCapacityReport)?;
            // Size classes may cover the same bytes, so each class is bounded
            // by the segment on its own rather than summed.
            if class.slot_size_bytes() == 0
                || class.total_count() == 0
                || class.free_count() > class.total_count()
                || class.free_capacity_bytes() != class_free
                || class_total > segment_capacity
                || by_slot_size
                    .insert(class.slot_size_bytes(), class.total_count())
                    .is_some()
            {
                return Err(CatalogError::InvalidCapacityReport);
            }
            free_bytes = free_bytes
                .checked_add(class_free)
                .ok_or(CatalogError::InvalidCapacityReport)?;
            if class.free_count() > 0 {
                largest_allocatable_extent = Some(
                    largest_allocatable_extent
                        .unwrap_or(0)
                        .max(class.slot_size_bytes()),
                );
            }
        }
        // Free slots are disjoint, so together they fit the segment.
        if free_bytes > segment_capacity
            || report.largest_allocatable_extent_bytes() != largest_allocatable_extent
        {
            return Err(CatalogError::InvalidCapacityReport);
        }

        Ok(Self::NsClient {
            by_slot_size,
            advisory_capacity: (free_bytes, segment_capacity),
            largest_allocatable_extent,
            last_report_seq: report.report_seq(),
        })
    }

    fn apply_report(
        &mut self,
        report: &CapacityReport,
        segment_capacity: u64,
    ) -> Result<ReportDisposition, CatalogError> {
        let Self::NsClient {
            by_slot_size,
            last_report_seq,
            ..
        } = self
        else {
            return Err(CatalogError::InvalidAllocationAuthority);
        };
        if report.report_seq().is_zero() {
            return Err(CatalogError::InvalidCapacityReport);
        }
        if report.report_seq() <= *last_report_seq {
            return Ok(ReportDisposition::IgnoredStale);
        }

        let next = Self::from_report(report, segment_capacity)?;
        let Self::NsClient {
            by_slot_size: next_by_slot_size,
            ..
        } = &next
        else {
            unreachable!()
        };
        if by_slot_size.len() != next_by_slot_size.len()
            || by_slot_size.iter().any(|(slot_size, current)| {
                next_by_slot_size
                    .get(slot_size)
                    .is_none_or(|&next| next != *current)
            })
        {
            return Err(CatalogError::ChangedClassLayout);
        }
        *self = next;
        Ok(ReportDisposition::Applied)
    }

    fn advisory_capacity(&self) -> Option<(u64, u64)> {
        match self {
            Self::NsClient {
                advisory_capacity, ..
            } => Some(*advisory_capacity),
            Self::ManagerOwned => None,
        }
    }
}

fn admits_length(
    constraints: AllocationConstraints,
    total_capacity: u64,
    value_length: u64,
) -> bool {
    rounded_length(constraints, total_capacity, value_length).is_some()
}

fn rounded_length(
    constraints: AllocationConstraints,
    total_capacity: u64,
    value_length: u64,
) -> Option<u64> {
    if value_length < constraints.minimum_object_size_bytes()
        || value_length > constraints.maximum_object_size_bytes()
    {
        return None;
    }
    let alignment = constraints.alignment_bytes();
    let rounded_length = (value_length + (alignment - 1)) & !(alignment - 1);
    (rounded_length <= total_capacity).then_some(rounded_length)
}

fn validate_admission(
    segment: &CatalogSegmentEntry,
    authority: AllocationAuthority,
    value_length: u64,
) -> Result<(), CatalogError> {
    let registration = &segment.registration;
    if registration.allocation_authority != authority {
        return Err(CatalogError::InvalidAllocationAuthority);
    }
    if !admits_length(
        registration.allocation_constraints,
        registration.total_capacity,
        value_length,
    ) {
        return Err(CatalogError::InvalidObjectLength);
    }
    Ok(())
}

fn build_segment_entries(
    infos: &[SegmentInfo],
    mut validate: impl FnMut(&SegmentInfo) -> Result<(), CatalogError>,
) -> Result<HashMap<SegmentId, CatalogSegmentEntry>, CatalogError> {
    let mut segments = HashMap::with_capacity(infos.len());
    for info in infos {
        let Entry::Vacant(entry) = segments.entry(info.segment_id()) else {
            return Err(CatalogError::DuplicateSegment);
        };
        validate(info)?;
        entry.insert(CatalogSegmentEntry::try_from(info)?);
    }
    Ok(segments)
}

#[cfg(test)]
mod placement_tests;
#[cfg(test)]
mod registration_tests;
#[cfg(test)]
mod test_support;
