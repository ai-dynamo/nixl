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

use std::collections::hash_map::{DefaultHasher, Entry, OccupiedEntry};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use nixl_store_types::internal::{
    AcquireSeqNum, AllocationAuthority, DrainWithInvalidate, FenceOwner, InstallReadFence,
    LocalPublish, ObjectId, PeerId, PoolEpoch, ReadFenceKind, ReleaseAuthorization, RequestSeq,
    RpcSessionId, SegmentId, SegmentRef, SlotBufferRef, SlotGeneration, SlotId, SlotIndex, SlotRef,
};
use thiserror::Error;
use tracing::{debug, trace};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct MutationId {
    peer_id: PeerId,
    session_id: RpcSessionId,
    request_seq: RequestSeq,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RequestKind {
    Put,
    Upsert,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResolvedMode {
    Put,
    Update,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PlacementStage {
    AwaitingPlacement,
    AwaitingAllocation {
        segment_ref: SegmentRef,
    },
    Writing {
        segment_ref: SegmentRef,
        slot_ref: SlotRef,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UpdateFenceState {
    NotRequired,
    InstallQueued,
    Acknowledged,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PendingMutation {
    id: MutationId,
    request_kind: RequestKind,
    resolved_mode: ResolvedMode,
    base_version: Option<SlotRef>,
    stage: PlacementStage,
    update_fence: UpdateFenceState,
    value_length: u64,
}

#[derive(Clone, Copy)]
struct UpdateSwap {
    old_slot_ref: SlotRef,
    new_slot_ref: SlotRef,
    reserved_segment: SegmentRef,
    value_length: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ManagerSlotState {
    Free,
    Writing,
    Readable,
    Draining,
    Retired,
}

pub(crate) struct OpaqueMetadata<const CAPACITY: usize> {
    bytes: [u8; CAPACITY],
    length: usize,
}

pub(crate) struct ObjectBinding<const METADATA_CAPACITY: usize> {
    slot_ref: SlotRef,
    value_length: u64,
    opaque_metadata: Option<OpaqueMetadata<METADATA_CAPACITY>>,
    // Set while a clear waits for the owner to acknowledge its read fence.
    // The binding stays visible until that ack arrives, so this is what tells
    // a second clear the key is already spoken for.
    clearing: bool,
}

pub(crate) struct SlotEntry {
    object_id: Option<ObjectId>,
    slot_generation: SlotGeneration,
    segment_id: SegmentId,
    offset: u64,
    capacity: u64,
    state: ManagerSlotState,
    quarantined: bool,
    global_ref_count: u64,
    last_access: u64,
}

pub(crate) struct ObjectShard<const METADATA_CAPACITY: usize> {
    objects: HashMap<ObjectId, ObjectBinding<METADATA_CAPACITY>>,
    pending_mutations: HashMap<ObjectId, PendingMutation>,
    cancelled_writes: HashMap<SlotRef, (ObjectId, MutationId)>,
    retained_counts: HashMap<ObjectId, usize>,
}

pub(crate) struct PeerIndexes {
    /// Set before either index is drained. A detached `PeerId` must never be
    /// reactivated or assigned another `PeerIndexes`.
    detached: AtomicBool,
    active_readers: Mutex<HashMap<AcquireSeqNum, SlotRef>>,
    bindings: Mutex<HashSet<ObjectId>>,
}

/// SSOT for every allocated slot, key hashing, and key-to-slot mapping.
pub(crate) struct SlotTable<const METADATA_CAPACITY: usize> {
    object_shards: Vec<Mutex<ObjectShard<METADATA_CAPACITY>>>,
    slot_shards: Vec<Mutex<HashMap<SlotId, SlotEntry>>>,
    peer_shards: Vec<Mutex<HashMap<PeerId, Arc<PeerIndexes>>>>,
    retained_generation_limit: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ResolvedSlot {
    segment_ref: SegmentRef,
    pool_epoch: PoolEpoch,
    slot_index: SlotIndex,
    slot_generation: SlotGeneration,
    offset: u64,
    capacity: u64,
}

#[derive(Clone, Debug)]
pub(crate) enum CommitOutcome {
    Committed {
        slot_ref: SlotRef,
        value_length: u64,
    },
    UpdateCommitted {
        slot_ref: SlotRef,
        value_length: u64,
    },
    FencePending,
    Cancelled {
        releasable_slot: SlotRef,
    },
    BaseVersionMismatch {
        releasable_slot: SlotRef,
        resolve_old_fence: Option<UpdateFenceResolution>,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum CommitAction {
    LocalPublish(LocalPublish),
    UpdateVisibility {
        publish: Option<LocalPublish>,
        drain: DrainWithInvalidate,
        old_release_ready: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct UpsertAdmission {
    pub(crate) resolved_mode: ResolvedMode,
    pub(crate) base_version: Option<SlotRef>,
    pub(crate) fence_required: bool,
    pub(crate) replayed: bool,
    pub(crate) buffer: Option<SlotBufferRef>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct UpdateFenceResolution {
    pub(crate) object_id: ObjectId,
    pub(crate) slot_ref: SlotRef,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BindingClearOutcome {
    BindingInvalidated {
        slot_ref: SlotRef,
        release_ready: bool,
    },
    FenceRequired {
        slot_ref: SlotRef,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ClearOutcome {
    ReservationCancelled {
        slot_ref: Option<SlotRef>,
        release_ready: bool,
    },
    UpdateAborted {
        slot_ref: Option<SlotRef>,
        release_ready: bool,
        resolve_old_fence: Option<UpdateFenceResolution>,
    },
    BindingInvalidated {
        slot_ref: SlotRef,
        release_ready: bool,
    },
    /// The key is marked clearing; its binding may be removed only once the
    /// owner acknowledges the read fence.
    FenceRequired { slot_ref: SlotRef },
    /// A pre-swap update was cancelled and its still-visible base binding was
    /// independently invalidated or fenced by the same clear.
    UpdateCancelled {
        slot_ref: Option<SlotRef>,
        binding: BindingClearOutcome,
    },
}

impl From<BindingClearOutcome> for ClearOutcome {
    fn from(outcome: BindingClearOutcome) -> Self {
        match outcome {
            BindingClearOutcome::BindingInvalidated {
                slot_ref,
                release_ready,
            } => Self::BindingInvalidated {
                slot_ref,
                release_ready,
            },
            BindingClearOutcome::FenceRequired { slot_ref } => Self::FenceRequired { slot_ref },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GlobalReleaseOutcome {
    Released {
        slot_ref: SlotRef,
        segment_id: SegmentId,
        next_generation: SlotGeneration,
    },
    Retired {
        slot_ref: SlotRef,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PeerCleanup {
    pub(crate) cancelled_puts: Vec<ObjectId>,
    pub(crate) lost_bindings: Vec<LostBinding>,
    pub(crate) release_ready: Vec<SlotRef>,
    pub(crate) failures: Vec<CleanupFailure>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct LostBinding {
    pub(crate) object_id: ObjectId,
    pub(crate) slot_ref: SlotRef,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CleanupFailure {
    pub(crate) target: CleanupTarget,
    pub(crate) error: SlotTableError,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CleanupTarget {
    Reader {
        acquire_seq: AcquireSeqNum,
        slot_ref: SlotRef,
    },
    Binding {
        object_id: ObjectId,
    },
    Put {
        object_id: ObjectId,
    },
}

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub(crate) enum SlotTableError {
    #[error("shard count must be greater than zero")]
    InvalidShardCount,
    #[error("peer is not registered")]
    UnknownPeer,
    #[error("peer has been detached")]
    PeerDetached,
    #[error("object key is already bound or reserved")]
    KeyAlreadyBound,
    #[error("another mutation already owns this object key")]
    MutationContention,
    #[error("per-key retained-generation limit reached")]
    RetainedGenerationLimit,
    #[error("retained-generation limit must be greater than zero")]
    InvalidRetainedGenerationLimit,
    #[error("PUT reservation was not found")]
    PutNotFound,
    #[error("mutation identity does not match the pending mutation")]
    MutationIdMismatch,
    #[error("mutation resolved to a different operation")]
    InvalidMutationMode,
    #[error("update base version no longer matches")]
    BaseVersionMismatch,
    #[error("PUT reservation already has a slot")]
    SlotAlreadyAssigned,
    #[error("slot is unavailable")]
    SlotUnavailable,
    #[error("slot reference is stale")]
    StaleReference,
    #[error("slot does not belong to the reserved segment")]
    SegmentMismatch,
    #[error("slot layout is invalid")]
    InvalidSlotLayout,
    #[error("value does not fit in the slot")]
    ValueTooLarge,
    #[error("metadata exceeds the configured capacity")]
    MetadataTooLarge,
    #[error("object is not readable")]
    NotReadable,
    #[error("destination buffer is smaller than the required {required_length} bytes")]
    BufferTooSmall { required_length: u64 },
    #[error("object is already clearing")]
    AlreadyClearing,
    #[error("no read fence is installed for this binding")]
    FenceNotHeld,
    #[error("acquisition sequence is already in use")]
    AcquireSequenceConflict,
    #[error("counter is exhausted")]
    CounterExhausted,
    #[error("failed to quarantine the Global allocation")]
    QuarantineFailed,
}

impl MutationId {
    pub(crate) const fn new(
        peer_id: PeerId,
        session_id: RpcSessionId,
        request_seq: RequestSeq,
    ) -> Self {
        Self {
            peer_id,
            session_id,
            request_seq,
        }
    }

    pub(crate) const fn peer_id(self) -> PeerId {
        self.peer_id
    }

    pub(crate) const fn session_id(self) -> RpcSessionId {
        self.session_id
    }

    pub(crate) const fn request_seq(self) -> RequestSeq {
        self.request_seq
    }
}

impl UpsertAdmission {
    fn from_pending(
        pending: PendingMutation,
        replayed: bool,
        buffer: Option<SlotBufferRef>,
    ) -> Self {
        Self {
            resolved_mode: pending.resolved_mode,
            base_version: pending.base_version,
            fence_required: pending.update_fence != UpdateFenceState::NotRequired,
            replayed,
            buffer,
        }
    }
}

impl ResolvedSlot {
    pub(crate) const fn new(
        segment_ref: SegmentRef,
        pool_epoch: PoolEpoch,
        slot_index: SlotIndex,
        slot_generation: SlotGeneration,
        offset: u64,
        capacity: u64,
    ) -> Self {
        Self {
            segment_ref,
            pool_epoch,
            slot_index,
            slot_generation,
            offset,
            capacity,
        }
    }

    pub(crate) const fn slot_ref(self) -> SlotRef {
        SlotRef::new(
            SlotId::new(self.segment_ref.peer_id(), self.slot_index),
            self.pool_epoch,
            self.slot_generation,
        )
    }

    pub(crate) const fn buffer_ref(self, value_length: u64) -> SlotBufferRef {
        SlotBufferRef::new(
            self.slot_ref(),
            self.segment_ref.segment_id(),
            self.offset,
            value_length,
        )
    }
}

impl<const CAPACITY: usize> OpaqueMetadata<CAPACITY> {
    fn try_new(bytes: &[u8]) -> Result<Self, SlotTableError> {
        if bytes.len() > CAPACITY {
            return Err(SlotTableError::MetadataTooLarge);
        }
        let mut stored = [0; CAPACITY];
        stored[..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            bytes: stored,
            length: bytes.len(),
        })
    }
}

impl<const METADATA_CAPACITY: usize> SlotTable<METADATA_CAPACITY> {
    /// Creates the independently locked object, slot, and peer shards.
    /// Called once while constructing the Manager.
    pub(crate) fn new(
        object_shards: usize,
        slot_shards: usize,
        peer_shards: usize,
        retained_generation_limit: usize,
    ) -> Result<Self, SlotTableError> {
        if object_shards == 0 || slot_shards == 0 || peer_shards == 0 {
            return Err(SlotTableError::InvalidShardCount);
        }
        if retained_generation_limit == 0 {
            return Err(SlotTableError::InvalidRetainedGenerationLimit);
        }

        Ok(Self {
            object_shards: (0..object_shards)
                .map(|_| {
                    Mutex::new(ObjectShard {
                        objects: HashMap::new(),
                        pending_mutations: HashMap::new(),
                        cancelled_writes: HashMap::new(),
                        retained_counts: HashMap::new(),
                    })
                })
                .collect(),
            slot_shards: (0..slot_shards)
                .map(|_| Mutex::new(HashMap::new()))
                .collect(),
            peer_shards: (0..peer_shards)
                .map(|_| Mutex::new(HashMap::new()))
                .collect(),
            retained_generation_limit,
        })
    }

    /// Creates lifecycle indexes for a newly registered peer.
    /// Called before that peer is allowed to issue or host operations.
    pub(crate) fn register_peer(&self, peer_id: PeerId) -> Result<(), SlotTableError> {
        let mut shard = self.peer_shards[self.peer_shard_index(peer_id)]
            .lock()
            .unwrap();
        if let Some(indexes) = shard.get(&peer_id) {
            return Self::check_live(indexes);
        }

        shard.insert(
            peer_id,
            Arc::new(PeerIndexes {
                detached: AtomicBool::new(false),
                active_readers: Mutex::new(HashMap::new()),
                bindings: Mutex::new(HashSet::new()),
            }),
        );
        Ok(())
    }

    /// Removes peer indexes created by an incomplete registration.
    /// Used by transactional Manager-registration rollback.
    pub(crate) fn abort_registration(&self, peer_id: PeerId) -> Result<(), SlotTableError> {
        let mut shard = self.peer_shards[self.peer_shard_index(peer_id)]
            .lock()
            .unwrap();
        let indexes = shard.get(&peer_id).ok_or(SlotTableError::UnknownPeer)?;
        // The service removes only provisional catalog peers before this call;
        // no operation can have acquired their indexes.
        if !indexes.active_readers.lock().unwrap().is_empty()
            || !indexes.bindings.lock().unwrap().is_empty()
        {
            return Err(SlotTableError::SlotUnavailable);
        }
        shard.remove(&peer_id);
        Ok(())
    }

    /// Reserves an object key for one PUT owner without publishing it.
    /// Called after placement succeeds during `StartPut`.
    pub(crate) fn begin_put(
        &self,
        object_id: ObjectId,
        owner: MutationId,
        segment_ref: SegmentRef,
        value_length: u64,
    ) -> Result<(), SlotTableError> {
        self.admit_put(object_id, owner, segment_ref, value_length, None)
            .map(|_| ())
    }

    /// Atomically admits a Local PUT and records its concrete
    /// occupancy so CLEAR can always identify the allocation to release.
    pub(crate) fn begin_put_with_slot(
        &self,
        object_id: ObjectId,
        owner: MutationId,
        slot: ResolvedSlot,
        value_length: u64,
    ) -> Result<SlotRef, SlotTableError> {
        self.validate_resolved_slot(slot)?;
        self.admit_put(object_id, owner, slot.segment_ref, value_length, Some(slot))?
            .ok_or(SlotTableError::SlotUnavailable)
    }

    /// Admits an upsert and fixes its Put-or-Update branch for this mutation
    /// identity. Placement is attached separately so candidate retries cannot
    /// cause the branch to be re-evaluated.
    pub(crate) fn begin_upsert(
        &self,
        object_id: ObjectId,
        id: MutationId,
        value_length: u64,
        fence_callback: impl FnOnce(InstallReadFence),
    ) -> Result<UpsertAdmission, SlotTableError> {
        let writer_indexes = self.peer_indexes(id.peer_id)?;
        let mut objects = self.object_shards[self.object_shard_index(&object_id)]
            .lock()
            .unwrap();
        Self::check_live(&writer_indexes)?;

        if let Some(pending) = objects.pending_mutations.get(&object_id).copied() {
            if pending.id == id && pending.request_kind == RequestKind::Upsert {
                if pending.value_length != value_length {
                    return Err(SlotTableError::MutationIdMismatch);
                }
                let buffer = self.pending_buffer(pending)?;
                return Ok(UpsertAdmission::from_pending(pending, true, buffer));
            }
            return Err(SlotTableError::MutationContention);
        }

        let (resolved_mode, base_version, update_fence) =
            if let Some(binding) = objects.objects.get(&object_id) {
                if binding.clearing {
                    return Err(SlotTableError::MutationContention);
                }
                let slot_ref = binding.slot_ref;
                let slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                    .lock()
                    .unwrap();
                let entry = Self::validated_entry(&slots, slot_ref)?;
                if entry.state != ManagerSlotState::Readable
                    || entry.object_id.as_ref() != Some(&object_id)
                {
                    return Err(SlotTableError::NotReadable);
                }
                let fence = match entry.segment_id.allocation_authority() {
                    AllocationAuthority::NsClient => UpdateFenceState::InstallQueued,
                    AllocationAuthority::Manager => UpdateFenceState::NotRequired,
                };
                (ResolvedMode::Update, Some(slot_ref), fence)
            } else {
                (ResolvedMode::Put, None, UpdateFenceState::NotRequired)
            };

        self.reserve_retained(&mut objects, &object_id)?;
        let pending = PendingMutation {
            id,
            request_kind: RequestKind::Upsert,
            resolved_mode,
            base_version,
            stage: PlacementStage::AwaitingPlacement,
            update_fence,
            value_length,
        };
        objects.pending_mutations.insert(object_id.clone(), pending);
        if pending.update_fence == UpdateFenceState::InstallQueued {
            fence_callback(InstallReadFence::new(
                FenceOwner::new(id.peer_id, id.session_id, id.request_seq),
                object_id,
                pending
                    .base_version
                    .expect("Local Update always has a base version"),
                ReadFenceKind::Hold,
            ));
        }
        Ok(UpsertAdmission::from_pending(pending, false, None))
    }

    /// Records that the owner of an old Local binding has installed the exact
    /// read fence required by an Update admission.
    pub(crate) fn acknowledge_update_read_fence(
        &self,
        object_id: &ObjectId,
        id: MutationId,
        base_version: SlotRef,
    ) -> Result<(), SlotTableError> {
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        let pending = Self::pending_mutation_mut(&mut objects, object_id, id)?;
        if pending.resolved_mode != ResolvedMode::Update
            || pending.base_version != Some(base_version)
        {
            return Err(SlotTableError::BaseVersionMismatch);
        }
        match pending.update_fence {
            UpdateFenceState::InstallQueued | UpdateFenceState::Acknowledged => {
                pending.update_fence = UpdateFenceState::Acknowledged;
                Ok(())
            }
            UpdateFenceState::NotRequired => Err(SlotTableError::FenceNotHeld),
        }
    }

    /// Associates resolved slot with an existing writing PUT. Shared by global
    /// allocation and manager-authorized local fallback, so admission derives
    /// the allocation authority from the selected segment.
    pub(crate) fn install_writing_slot(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        slot: ResolvedSlot,
    ) -> Result<SlotRef, SlotTableError> {
        self.validate_resolved_slot(slot)?;
        let writer_indexes = self.peer_indexes(owner.peer_id)?;
        let segment_indexes = self.peer_indexes(slot.segment_ref.peer_id())?;
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        Self::check_live(&writer_indexes)?;
        Self::check_live(&segment_indexes)?;
        let reserved_segment = {
            let pending = Self::pending_mutation(&objects, object_id, owner)?;
            match pending.stage {
                PlacementStage::AwaitingPlacement
                    if pending.request_kind == RequestKind::Upsert =>
                {
                    slot.segment_ref
                }
                PlacementStage::AwaitingAllocation { segment_ref } => segment_ref,
                PlacementStage::Writing { .. } => {
                    return Err(SlotTableError::SlotAlreadyAssigned);
                }
                PlacementStage::AwaitingPlacement => {
                    return Err(SlotTableError::SlotUnavailable);
                }
            }
        };
        if reserved_segment != slot.segment_ref {
            return Err(SlotTableError::SegmentMismatch);
        }

        let slot_ref = self.activate_resolved_slot(object_id, slot)?;
        let pending = Self::pending_mutation_mut(&mut objects, object_id, owner)?;
        pending.stage = PlacementStage::Writing {
            segment_ref: slot.segment_ref,
            slot_ref,
        };
        Ok(slot_ref)
    }

    /// Commits the fixed Put-or-Update mode recorded at admission.
    pub(crate) fn commit_mutation(
        &self,
        object_id: &ObjectId,
        id: MutationId,
        slot_ref: SlotRef,
        base_version: Option<SlotRef>,
        metadata: Option<&[u8]>,
        action_callback: impl FnOnce(CommitAction),
    ) -> Result<CommitOutcome, SlotTableError> {
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        if self.acknowledge_cancelled_write(&mut objects, object_id, id, slot_ref)? {
            return Ok(CommitOutcome::Cancelled {
                releasable_slot: slot_ref,
            });
        }
        let resolved_mode = Self::pending_mutation(&objects, object_id, id)?.resolved_mode;
        match (resolved_mode, base_version) {
            (ResolvedMode::Put, None) => {
                self.commit_put_locked(&mut objects, object_id, id, slot_ref, metadata, |publish| {
                    action_callback(CommitAction::LocalPublish(publish));
                })
            }
            (ResolvedMode::Update, Some(base_version)) => self.commit_update_locked(
                &mut objects,
                object_id,
                id,
                slot_ref,
                base_version,
                metadata,
                action_callback,
            ),
            _ => Err(SlotTableError::InvalidMutationMode),
        }
    }

    /// Publishes a validated PUT and enqueues publication under the object lock.
    /// Called only after the connector copy or remote transfer succeeds.
    /// The publish_callback is invoked only for an NSClient-allocated slot.
    fn commit_put_locked(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        owner: MutationId,
        slot_ref: SlotRef,
        metadata: Option<&[u8]>,
        publish_callback: impl FnOnce(LocalPublish),
    ) -> Result<CommitOutcome, SlotTableError> {
        let pending = Self::pending_mutation(objects, object_id, owner)?;
        if pending.resolved_mode != ResolvedMode::Put {
            return Err(SlotTableError::InvalidMutationMode);
        }
        let writer_indexes = self.peer_indexes(owner.peer_id)?;
        let slot_owner_indexes = self.peer_indexes(slot_ref.slot_id().peer_id())?;
        let reserved_segment_id = match pending.stage {
            PlacementStage::Writing {
                segment_ref,
                slot_ref: assigned,
            } if assigned == slot_ref => segment_ref.segment_id(),
            PlacementStage::Writing { .. } => return Err(SlotTableError::StaleReference),
            _ => return Err(SlotTableError::SlotUnavailable),
        };
        let value_length = pending.value_length;
        Self::check_live(&writer_indexes)?;

        let opaque_metadata = metadata.map(OpaqueMetadata::try_new).transpose()?;
        // Only the object shard stays held across the callback.
        let allocation_authority = {
            let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                .lock()
                .unwrap();
            let entry = Self::validated_entry_mut(&mut slots, slot_ref)?;
            if entry.state != ManagerSlotState::Writing
                || entry.object_id.as_ref() != Some(object_id)
                || entry.segment_id != reserved_segment_id
                || entry.global_ref_count != 1
            {
                return Err(SlotTableError::SlotUnavailable);
            }
            if value_length > entry.capacity {
                return Err(SlotTableError::ValueTooLarge);
            }
            let allocation_authority = entry.segment_id.allocation_authority();

            let mut bindings = slot_owner_indexes.bindings.lock().unwrap();
            Self::check_live(&slot_owner_indexes)?;
            entry.state = ManagerSlotState::Readable;
            entry.global_ref_count = 0;
            objects.pending_mutations.remove(object_id);
            objects.objects.insert(
                object_id.clone(),
                ObjectBinding {
                    slot_ref,
                    value_length,
                    opaque_metadata,
                    clearing: false,
                },
            );
            bindings.insert(object_id.clone());
            allocation_authority
        };
        if allocation_authority == AllocationAuthority::NsClient {
            publish_callback(LocalPublish::new(object_id.clone(), slot_ref, value_length));
        }
        Ok(CommitOutcome::Committed {
            slot_ref,
            value_length,
        })
    }

    /// Atomically replaces a readable base generation with a prepared hidden
    /// generation. The returned actions are dispatched after this method
    /// releases slot and peer locks.
    #[allow(clippy::too_many_arguments)]
    fn commit_update_locked(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        id: MutationId,
        new_slot_ref: SlotRef,
        base_version: SlotRef,
        metadata: Option<&[u8]>,
        action_callback: impl FnOnce(CommitAction),
    ) -> Result<CommitOutcome, SlotTableError> {
        let pending = Self::pending_mutation(objects, object_id, id)?;
        if pending.resolved_mode != ResolvedMode::Update {
            return Err(SlotTableError::InvalidMutationMode);
        }
        let (reserved_segment, assigned_slot) = match pending.stage {
            PlacementStage::Writing {
                segment_ref,
                slot_ref,
            } => (segment_ref, slot_ref),
            _ => return Err(SlotTableError::SlotUnavailable),
        };
        if assigned_slot != new_slot_ref {
            return Err(SlotTableError::StaleReference);
        }

        if pending.base_version != Some(base_version) {
            return self.reject_update_base(objects, object_id, pending, new_slot_ref);
        }
        if pending.update_fence == UpdateFenceState::InstallQueued {
            return Ok(CommitOutcome::FencePending);
        }
        let value_length = pending.value_length;

        let binding_matches = objects
            .objects
            .get(object_id)
            .is_some_and(|binding| binding.slot_ref == base_version && !binding.clearing);
        if !binding_matches {
            return self.reject_update_base(objects, object_id, pending, new_slot_ref);
        }

        let opaque_metadata = metadata.map(OpaqueMetadata::try_new).transpose()?;
        let writer_indexes = self.peer_indexes(id.peer_id)?;
        let old_owner_indexes = self.peer_indexes(base_version.slot_id().peer_id())?;
        let new_owner_indexes = self.peer_indexes(new_slot_ref.slot_id().peer_id())?;
        Self::check_live(&writer_indexes)?;

        let swap = UpdateSwap {
            old_slot_ref: base_version,
            new_slot_ref,
            reserved_segment,
            value_length,
        };
        let (old_release_ready, new_authority) = self.swap_update_slots(
            object_id,
            swap,
            &old_owner_indexes,
            &new_owner_indexes,
            || {
                objects.objects.insert(
                    object_id.clone(),
                    ObjectBinding {
                        slot_ref: new_slot_ref,
                        value_length,
                        opaque_metadata,
                        clearing: false,
                    },
                );
            },
        )?;

        let publish = (new_authority == AllocationAuthority::NsClient)
            .then(|| LocalPublish::new(object_id.clone(), new_slot_ref, value_length));
        let drain = DrainWithInvalidate::new(object_id.clone(), base_version);
        let outcome = CommitOutcome::UpdateCommitted {
            slot_ref: new_slot_ref,
            value_length,
        };
        action_callback(CommitAction::UpdateVisibility {
            publish,
            drain,
            old_release_ready,
        });
        objects.pending_mutations.remove(object_id);
        Ok(outcome)
    }

    /// Cancels an unpublished PUT and reports whether its slot can be released.
    /// Used for explicit abort, connector loss, and CLEAR racing a writer.
    pub(crate) fn abort_put(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        slot_ref: Option<SlotRef>,
    ) -> Result<ClearOutcome, SlotTableError> {
        self.abort_put_inner(object_id, owner, slot_ref, false)
    }

    /// Cancels a mutation whose abort needs no read fence resolved: a Put, or
    /// an Update of a Global value. Rejects an Update of a Local value before
    /// changing its state.
    pub(crate) fn abort_unfenced_put(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        slot_ref: Option<SlotRef>,
    ) -> Result<ClearOutcome, SlotTableError> {
        self.abort_put_inner(object_id, owner, slot_ref, true)
    }

    fn abort_put_inner(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        slot_ref: Option<SlotRef>,
        reject_fence: bool,
    ) -> Result<ClearOutcome, SlotTableError> {
        trace!(?object_id, ?owner, ?slot_ref, "aborting PUT");
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        // A write cancelled by Clear has no fence left to resolve: Clear owns
        // the base binding's fence.
        if let Some(slot_ref) = slot_ref
            && self.acknowledge_cancelled_write(&mut objects, object_id, owner, slot_ref)?
        {
            return Ok(ClearOutcome::ReservationCancelled {
                slot_ref: Some(slot_ref),
                release_ready: true,
            });
        }
        let pending = Self::pending_mutation(&objects, object_id, owner)?;
        let assigned_slot = Self::writing_slot(pending);
        if assigned_slot != slot_ref {
            return Err(SlotTableError::StaleReference);
        }
        if reject_fence && pending.update_fence != UpdateFenceState::NotRequired {
            // TODO: Resolve the old read fence of an aborted Local Update.
            return Err(SlotTableError::InvalidMutationMode);
        }
        let release_ready = match assigned_slot {
            Some(slot_ref) => {
                let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                    .lock()
                    .unwrap();
                Self::cancel_writer(&mut slots, slot_ref)?;
                true
            }
            None => {
                Self::release_pending_retained(&mut objects, object_id)?;
                false
            }
        };
        let outcome = if pending.resolved_mode == ResolvedMode::Update {
            ClearOutcome::UpdateAborted {
                slot_ref: assigned_slot,
                release_ready,
                resolve_old_fence: Self::update_fence_resolution(object_id, pending),
            }
        } else {
            ClearOutcome::ReservationCancelled {
                slot_ref: assigned_slot,
                release_ready,
            }
        };
        objects.pending_mutations.remove(object_id);
        debug!(
            ?object_id,
            ?owner,
            slot_ref = ?assigned_slot,
            release_ready,
            "aborted pending mutation"
        );
        Ok(outcome)
    }

    /// Returns segment and object identity for catalog and object-shard lookup.
    /// The subsequent operation must revalidate the slot under both shard locks.
    pub(crate) fn slot_identity(
        &self,
        slot_ref: SlotRef,
    ) -> Result<(SegmentRef, ObjectId), SlotTableError> {
        let slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        let entry = Self::validated_entry(&slots, slot_ref)?;
        let object_id = entry
            .object_id
            .as_ref()
            .cloned()
            .ok_or(SlotTableError::SlotUnavailable)?;
        let segment_ref = SegmentRef::new(slot_ref.slot_id().peer_id(), entry.segment_id);
        Ok((segment_ref, object_id))
    }

    /// Quarantines an exact Global destination owned by the reporting writer.
    /// The callback runs under the object and slot locks. The writer keeps its
    /// guard until AbortPut or acknowledgement of a Clear cancellation.
    /// Returns true only when this report creates the quarantine.
    pub(crate) fn write_failed(
        &self,
        object_id: &ObjectId,
        writer_peer: PeerId,
        writer_session: RpcSessionId,
        slot_ref: SlotRef,
        quarantine: impl FnOnce(SegmentRef) -> Result<(), SlotTableError>,
    ) -> Result<bool, SlotTableError> {
        let objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        let owner = objects
            .cancelled_writes
            .get(&slot_ref)
            .filter(|(cancelled_object, _)| cancelled_object == object_id)
            .map(|(_, owner)| *owner)
            .or_else(|| {
                objects
                    .pending_mutations
                    .get(object_id)
                    .filter(|pending| Self::writing_slot(**pending) == Some(slot_ref))
                    .map(|pending| pending.id)
            })
            .ok_or(SlotTableError::StaleReference)?;
        if owner.peer_id != writer_peer || owner.session_id != writer_session {
            return Err(SlotTableError::MutationIdMismatch);
        }
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        let entry = Self::validated_entry_mut(&mut slots, slot_ref)?;
        if entry.object_id.as_ref() != Some(object_id)
            || entry.segment_id.allocation_authority() != AllocationAuthority::Manager
            || !matches!(
                entry.state,
                ManagerSlotState::Writing | ManagerSlotState::Draining
            )
            || entry.global_ref_count != 1
        {
            return Err(SlotTableError::SlotUnavailable);
        }
        if entry.quarantined {
            return Ok(false);
        }
        // No cancellation can release this occupancy between validation
        // and quarantine. Even a callback failure must prevent its reuse.
        entry.quarantined = true;
        entry.state = ManagerSlotState::Draining;
        quarantine(SegmentRef::new(
            slot_ref.slot_id().peer_id(),
            entry.segment_id,
        ))?;
        Ok(true)
    }

    /// Resolves a readable object and records one generation-fenced reader.
    /// Rejects insufficient destination capacity before adding a reader.
    /// Called by `StartGet` before returning acquired slot to an NSClient.
    pub(crate) fn acquire(
        &self,
        object_id: &ObjectId,
        reader_peer: PeerId,
        acquire_seq: AcquireSeqNum,
        destination_capacity: u64,
    ) -> Result<SlotBufferRef, SlotTableError> {
        let peer_indexes = self.peer_indexes(reader_peer)?;
        let objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        let binding = objects
            .objects
            .get(object_id)
            .ok_or(SlotTableError::NotReadable)?;
        let mut slots = self.slot_shards[self.slot_shard_index(binding.slot_ref.slot_id())]
            .lock()
            .unwrap();
        let entry = Self::validated_entry_mut(&mut slots, binding.slot_ref)?;
        if entry.state != ManagerSlotState::Readable {
            return Err(SlotTableError::NotReadable);
        }
        let mut readers = peer_indexes.active_readers.lock().unwrap();
        Self::check_live(&peer_indexes)?;
        let existing = readers.get(&acquire_seq).copied();
        if let Some(existing) = existing
            && existing != binding.slot_ref
        {
            return Err(SlotTableError::AcquireSequenceConflict);
        }
        if binding.value_length > destination_capacity {
            return Err(SlotTableError::BufferTooSmall {
                required_length: binding.value_length,
            });
        }
        if existing.is_none() {
            entry.global_ref_count = entry
                .global_ref_count
                .checked_add(1)
                .ok_or(SlotTableError::CounterExhausted)?;
            readers.insert(acquire_seq, binding.slot_ref);
        }
        Ok(SlotBufferRef::new(
            binding.slot_ref,
            entry.segment_id,
            entry.offset,
            binding.value_length,
        ))
    }

    /// Removes a reader acquisition and decrements the slot's global count.
    /// Returns the slot when a draining slot has become releasable.
    pub(crate) fn complete(
        &self,
        reader_peer: PeerId,
        acquire_seq: AcquireSeqNum,
    ) -> Result<Option<SlotRef>, SlotTableError> {
        let peer_indexes = self.peer_indexes(reader_peer)?;
        let slot_ref = {
            let readers = peer_indexes.active_readers.lock().unwrap();
            readers.get(&acquire_seq).copied()
        };
        let Some(slot_ref) = slot_ref else {
            return Ok(None);
        };
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        let mut readers = peer_indexes.active_readers.lock().unwrap();
        match readers.get(&acquire_seq) {
            None => return Ok(None),
            Some(current) if *current != slot_ref => {
                return Err(SlotTableError::AcquireSequenceConflict);
            }
            Some(_) => {}
        }
        let entry = Self::validated_entry_mut(&mut slots, slot_ref)?;
        if entry.global_ref_count == 0 {
            return Err(SlotTableError::SlotUnavailable);
        }
        entry.global_ref_count -= 1;
        readers.remove(&acquire_seq);
        Ok(
            (entry.state == ManagerSlotState::Draining && entry.global_ref_count == 0)
                .then_some(slot_ref),
        )
    }

    /// Returns the value length of a visible (`Readable`) object.
    ///
    /// This takes no `PeerId` and performs no peer-liveness
    /// check (`UnknownPeer` / `PeerDetached`).
    pub(crate) fn size_query(&self, object_id: &ObjectId) -> Result<u64, SlotTableError> {
        let objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        let binding = objects
            .objects
            .get(object_id)
            .ok_or(SlotTableError::NotReadable)?;
        let slots = self.slot_shards[self.slot_shard_index(binding.slot_ref.slot_id())]
            .lock()
            .unwrap();
        let entry = Self::validated_entry(&slots, binding.slot_ref)?;
        if entry.state != ManagerSlotState::Readable {
            return Err(SlotTableError::NotReadable);
        }
        Ok(binding.value_length)
    }

    /// Invalidates a binding or PUT and enqueues exact-slot invalidation.
    /// The Local owner conditionally removes only that exact binding.
    pub(crate) fn clear(
        &self,
        object_id: &ObjectId,
        invalidation_callback: impl FnOnce(DrainWithInvalidate),
    ) -> Result<ClearOutcome, SlotTableError> {
        trace!(?object_id, "clearing object");
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        if let Some(pending) = objects.pending_mutations.get(object_id).copied() {
            let cancelled_slot = self.cancel_pending_mutation(&mut objects, object_id, pending)?;
            return match pending.resolved_mode {
                ResolvedMode::Put => {
                    Self::retain_cancelled_write(&mut objects, object_id, pending, cancelled_slot);
                    debug!(
                        ?object_id,
                        mutation_id = ?pending.id,
                        slot_ref = ?cancelled_slot,
                        "CLEAR cancelled an ongoing PUT"
                    );
                    Ok(ClearOutcome::ReservationCancelled {
                        slot_ref: cancelled_slot,
                        release_ready: false,
                    })
                }
                ResolvedMode::Update => {
                    // TODO: Maybe we can optimize this by checking if a fence
                    // is already installed, and if so just invalidate the binding.
                    let binding = match self.clear_visible_binding(
                        &mut objects,
                        object_id,
                        invalidation_callback,
                    ) {
                        Ok(binding) => binding,
                        Err(error) => {
                            self.rollback_pending_cancellation(
                                &mut objects,
                                object_id,
                                cancelled_slot,
                            )?;
                            return Err(error);
                        }
                    };
                    Self::retain_cancelled_write(&mut objects, object_id, pending, cancelled_slot);
                    Ok(ClearOutcome::UpdateCancelled {
                        slot_ref: cancelled_slot,
                        binding,
                    })
                }
            };
        }

        self.clear_visible_binding(&mut objects, object_id, invalidation_callback)
            .map(Into::into)
    }

    fn clear_visible_binding(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        invalidation_callback: impl FnOnce(DrainWithInvalidate),
    ) -> Result<BindingClearOutcome, SlotTableError> {
        let binding = Self::readable_binding(objects, object_id)?;
        let slot_ref = binding.slot_ref;
        let allocation_authority = {
            let slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                .lock()
                .unwrap();
            let entry = Self::validated_entry(&slots, slot_ref)?;
            if entry.state != ManagerSlotState::Readable {
                return Err(SlotTableError::NotReadable);
            }
            entry.segment_id.allocation_authority()
        };
        if allocation_authority == AllocationAuthority::Manager {
            // A Global segment carries no local key index anywhere, so no
            // local resolution of this key exists to fence.
            return self.invalidate_binding(objects, object_id, slot_ref, invalidation_callback);
        }
        if binding.clearing {
            return Err(SlotTableError::AlreadyClearing);
        }
        Self::readable_binding_mut(objects, object_id)?.clearing = true;
        debug!(
            ?object_id,
            ?slot_ref,
            "CLEAR claimed the key; fence required"
        );
        Ok(BindingClearOutcome::FenceRequired { slot_ref })
    }

    /// Removes a binding whose owner has acknowledged its read fence. Clear
    /// linearizes here, with local resolution already falling through.
    pub(crate) fn remove_fenced_binding(
        &self,
        object_id: &ObjectId,
        slot_ref: SlotRef,
        invalidation_callback: impl FnOnce(DrainWithInvalidate),
    ) -> Result<ClearOutcome, SlotTableError> {
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        match objects.objects.get(object_id) {
            Some(binding) if binding.clearing => {
                if binding.slot_ref != slot_ref {
                    return Err(SlotTableError::StaleReference);
                }
            }
            _ => return Err(SlotTableError::FenceNotHeld),
        }
        self.invalidate_binding(&mut objects, object_id, slot_ref, invalidation_callback)
            .map(Into::into)
    }

    /// TODO(resiliency): a GET acquisition replayed after CLEAR resolves to
    /// `NotReadable`; separating replays from new readers needs a
    /// requester-keyed active-reader index.
    fn readable_binding<'a>(
        objects: &'a ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
    ) -> Result<&'a ObjectBinding<METADATA_CAPACITY>, SlotTableError> {
        objects
            .objects
            .get(object_id)
            .ok_or(SlotTableError::NotReadable)
    }

    fn readable_binding_mut<'a>(
        objects: &'a mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
    ) -> Result<&'a mut ObjectBinding<METADATA_CAPACITY>, SlotTableError> {
        objects
            .objects
            .get_mut(object_id)
            .ok_or(SlotTableError::NotReadable)
    }

    fn invalidate_binding(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        slot_ref: SlotRef,
        invalidation_callback: impl FnOnce(DrainWithInvalidate),
    ) -> Result<BindingClearOutcome, SlotTableError> {
        let peer_indexes = self.peer_indexes(slot_ref.slot_id().peer_id())?;
        // Only the object shard stays held across the callback.
        let release_ready = {
            let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                .lock()
                .unwrap();
            let entry = Self::validated_entry_mut(&mut slots, slot_ref)?;
            if entry.state != ManagerSlotState::Readable {
                return Err(SlotTableError::NotReadable);
            }
            let mut bindings = peer_indexes.bindings.lock().unwrap();
            Self::check_live(&peer_indexes)?;
            objects.objects.remove(object_id);
            bindings.remove(object_id);
            entry.state = ManagerSlotState::Draining;
            entry.global_ref_count == 0
        };
        invalidation_callback(DrainWithInvalidate::new(object_id.clone(), slot_ref));
        let outcome = BindingClearOutcome::BindingInvalidated {
            slot_ref,
            release_ready,
        };
        trace!(
            ?object_id,
            ?slot_ref,
            release_ready,
            "CLEAR invalidated the binding"
        );
        Ok(outcome)
    }

    /// Removes a Global occupancy after its references drain. Quarantined
    /// memory stays allocated; reusable memory advances to its next generation.
    /// The caller validates Manager allocation authority through the catalog.
    pub(crate) fn finalize_global_release(
        &self,
        slot_ref: SlotRef,
    ) -> Result<GlobalReleaseOutcome, SlotTableError> {
        trace!(?slot_ref, "finalizing Global slot release");
        let object_id = self.slot_object_id(slot_ref)?;
        let mut objects = self.object_shards[self.object_shard_index(&object_id)]
            .lock()
            .unwrap();
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        let entry = Self::prepare_slot_release(&mut objects, &object_id, &mut slots, slot_ref)?;

        let segment_id = entry.segment_id;
        entry.object_id = None;
        let outcome = match entry.slot_generation.checked_next() {
            Some(next_generation) if !entry.quarantined => {
                entry.slot_generation = next_generation;
                entry.state = ManagerSlotState::Free;
                GlobalReleaseOutcome::Released {
                    slot_ref,
                    segment_id,
                    next_generation,
                }
            }
            _ => {
                // TODO: Reclaim quarantined memory only after proving native
                // transfers can no longer access it.
                entry.state = ManagerSlotState::Retired;
                GlobalReleaseOutcome::Retired { slot_ref }
            }
        };
        trace!(
            ?object_id,
            ?slot_ref,
            ?outcome,
            "finalized Global slot release"
        );
        Ok(outcome)
    }

    /// Frees Manager bookkeeping and authorizes the owner to free a local slot.
    /// The caller validates NSClient allocation authority through the catalog;
    /// NSClient advances generation only when physical release completes.
    pub(crate) fn authorize_local_release(
        &self,
        slot_ref: SlotRef,
    ) -> Result<ReleaseAuthorization, SlotTableError> {
        trace!(?slot_ref, "authorizing Local slot release");
        let object_id = self.slot_object_id(slot_ref)?;
        let mut objects = self.object_shards[self.object_shard_index(&object_id)]
            .lock()
            .unwrap();
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        let entry = Self::prepare_slot_release(&mut objects, &object_id, &mut slots, slot_ref)?;

        // Retained as Free at the pre-release generation so the admission
        // gate can still reject a replay of this allocation.
        entry.object_id = None;
        entry.state = ManagerSlotState::Free;
        debug!(?object_id, ?slot_ref, "authorized Local slot release");
        Ok(ReleaseAuthorization::new(slot_ref))
    }

    /// Returns the generation for a catalog-validated Global Segment slot.
    pub(crate) fn current_global_generation(
        &self,
        slot_id: SlotId,
    ) -> Result<SlotGeneration, SlotTableError> {
        let slots = self.slot_shards[self.slot_shard_index(slot_id)]
            .lock()
            .unwrap();
        match slots.get(&slot_id) {
            None => Ok(SlotGeneration::INITIAL),
            Some(entry) if entry.state == ManagerSlotState::Free => Ok(entry.slot_generation),
            Some(_) => Err(SlotTableError::SlotUnavailable),
        }
    }

    /// Fences a departed peer and reconciles its readers, bindings, and PUTs.
    /// Used by retryable dead-peer cleanup in the resiliency path.
    pub(crate) fn detach_peer(&self, _peer_id: PeerId) -> Result<PeerCleanup, SlotTableError> {
        unimplemented!()
    }

    fn admit_put(
        &self,
        object_id: ObjectId,
        owner: MutationId,
        segment_ref: SegmentRef,
        value_length: u64,
        slot: Option<ResolvedSlot>,
    ) -> Result<Option<SlotRef>, SlotTableError> {
        let writer_indexes = self.peer_indexes(owner.peer_id)?;
        let segment_indexes = self.peer_indexes(segment_ref.peer_id())?;
        let mut objects = self.object_shards[self.object_shard_index(&object_id)]
            .lock()
            .unwrap();
        Self::check_live(&writer_indexes)?;
        Self::check_live(&segment_indexes)?;
        if objects.objects.contains_key(&object_id)
            || objects.pending_mutations.contains_key(&object_id)
        {
            return Err(SlotTableError::KeyAlreadyBound);
        }

        self.reserve_retained(&mut objects, &object_id)?;
        let (slot_ref, stage) = if let Some(slot) = slot {
            match self.activate_resolved_slot(&object_id, slot) {
                Ok(slot_ref) => (
                    Some(slot_ref),
                    PlacementStage::Writing {
                        segment_ref,
                        slot_ref,
                    },
                ),
                Err(error) => {
                    Self::release_pending_retained(&mut objects, &object_id)?;
                    return Err(error);
                }
            }
        } else {
            (None, PlacementStage::AwaitingAllocation { segment_ref })
        };
        objects.pending_mutations.insert(
            object_id,
            PendingMutation {
                id: owner,
                request_kind: RequestKind::Put,
                resolved_mode: ResolvedMode::Put,
                base_version: None,
                stage,
                update_fence: UpdateFenceState::NotRequired,
                value_length,
            },
        );
        Ok(slot_ref)
    }

    fn activate_resolved_slot(
        &self,
        object_id: &ObjectId,
        slot: ResolvedSlot,
    ) -> Result<SlotRef, SlotTableError> {
        let slot_ref = slot.slot_ref();
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        Self::activate_slot(&mut slots, object_id, slot)?;
        Ok(slot_ref)
    }

    fn validate_resolved_slot(&self, slot: ResolvedSlot) -> Result<(), SlotTableError> {
        if slot.capacity == 0 || slot.offset.checked_add(slot.capacity).is_none() {
            return Err(SlotTableError::InvalidSlotLayout);
        }
        Ok(())
    }

    fn activate_slot(
        slots: &mut HashMap<SlotId, SlotEntry>,
        object_id: &ObjectId,
        slot: ResolvedSlot,
    ) -> Result<(), SlotTableError> {
        let slot_ref = slot.slot_ref();
        match slots.get_mut(&slot_ref.slot_id()) {
            None => {
                slots.insert(
                    slot_ref.slot_id(),
                    SlotEntry {
                        object_id: Some(object_id.clone()),
                        slot_generation: slot.slot_generation,
                        segment_id: slot.segment_ref.segment_id(),
                        offset: slot.offset,
                        capacity: slot.capacity,
                        state: ManagerSlotState::Writing,
                        quarantined: false,
                        global_ref_count: 1,
                        last_access: 0,
                    },
                );
                Ok(())
            }
            Some(entry) if entry.state == ManagerSlotState::Free => {
                // The Manager advances the generation on release; the
                // NSClient only at physical free, so a local reuse arrives
                // ahead of the retained value rather than equal to it.
                let valid_generation = match slot.segment_ref.segment_id().allocation_authority() {
                    AllocationAuthority::NsClient => slot.slot_generation > entry.slot_generation,
                    AllocationAuthority::Manager => slot.slot_generation == entry.slot_generation,
                };
                if !valid_generation {
                    return Err(SlotTableError::StaleReference);
                }
                if !Self::matches_slot_layout(entry, slot) {
                    return Err(SlotTableError::InvalidSlotLayout);
                }
                entry.object_id = Some(object_id.clone());
                entry.slot_generation = slot.slot_generation;
                entry.state = ManagerSlotState::Writing;
                entry.global_ref_count = 1;
                Ok(())
            }
            Some(entry) if entry.slot_generation != slot.slot_generation => {
                Err(SlotTableError::StaleReference)
            }
            Some(_) => Err(SlotTableError::SlotUnavailable),
        }
    }

    fn validated_entry_mut(
        slots: &mut HashMap<SlotId, SlotEntry>,
        slot_ref: SlotRef,
    ) -> Result<&mut SlotEntry, SlotTableError> {
        let entry = slots
            .get_mut(&slot_ref.slot_id())
            .ok_or(SlotTableError::StaleReference)?;
        if entry.slot_generation != slot_ref.slot_generation() {
            return Err(SlotTableError::StaleReference);
        }
        Ok(entry)
    }

    /// Validates release and consumes one retained generation before freeing the slot.
    fn prepare_slot_release<'a>(
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        slots: &'a mut HashMap<SlotId, SlotEntry>,
        slot_ref: SlotRef,
    ) -> Result<&'a mut SlotEntry, SlotTableError> {
        let entry = Self::validated_entry_mut(slots, slot_ref)?;
        if entry.state != ManagerSlotState::Draining || entry.global_ref_count != 0 {
            return Err(SlotTableError::SlotUnavailable);
        }
        let Entry::Occupied(count) = objects.retained_counts.entry(object_id.clone()) else {
            return Err(SlotTableError::StaleReference);
        };
        Self::release_retained_entry(count)?;
        Ok(entry)
    }

    fn matches_slot_layout(entry: &SlotEntry, slot: ResolvedSlot) -> bool {
        entry.segment_id == slot.segment_ref.segment_id()
            && entry.offset == slot.offset
            && entry.capacity == slot.capacity
    }

    fn slot_object_id(&self, slot_ref: SlotRef) -> Result<ObjectId, SlotTableError> {
        self.slot_identity(slot_ref).map(|(_, object_id)| object_id)
    }

    fn pending_mutation(
        objects: &ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        id: MutationId,
    ) -> Result<PendingMutation, SlotTableError> {
        let pending = objects
            .pending_mutations
            .get(object_id)
            .copied()
            .ok_or(SlotTableError::PutNotFound)?;
        if pending.id != id {
            return Err(SlotTableError::MutationIdMismatch);
        }
        Ok(pending)
    }

    fn pending_mutation_mut<'a>(
        objects: &'a mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        id: MutationId,
    ) -> Result<&'a mut PendingMutation, SlotTableError> {
        let pending = objects
            .pending_mutations
            .get_mut(object_id)
            .ok_or(SlotTableError::PutNotFound)?;
        if pending.id != id {
            return Err(SlotTableError::MutationIdMismatch);
        }
        Ok(pending)
    }

    fn writing_slot(pending: PendingMutation) -> Option<SlotRef> {
        match pending.stage {
            PlacementStage::Writing { slot_ref, .. } => Some(slot_ref),
            _ => None,
        }
    }

    fn pending_buffer(
        &self,
        pending: PendingMutation,
    ) -> Result<Option<SlotBufferRef>, SlotTableError> {
        let Some(slot_ref) = Self::writing_slot(pending) else {
            return Ok(None);
        };
        let slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        let entry = Self::validated_entry(&slots, slot_ref)?;
        Ok(Some(SlotBufferRef::new(
            slot_ref,
            entry.segment_id,
            entry.offset,
            pending.value_length,
        )))
    }

    fn update_fence_resolution(
        object_id: &ObjectId,
        pending: PendingMutation,
    ) -> Option<UpdateFenceResolution> {
        (pending.resolved_mode == ResolvedMode::Update
            && pending.update_fence != UpdateFenceState::NotRequired)
            .then(|| UpdateFenceResolution {
                object_id: object_id.clone(),
                slot_ref: pending
                    .base_version
                    .expect("Update mutation always has a base version"),
            })
    }

    fn consume_writer(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        slot_ref: SlotRef,
    ) -> Result<(), SlotTableError> {
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        Self::cancel_writer(&mut slots, slot_ref)?;
        objects.pending_mutations.remove(object_id);
        Ok(())
    }

    fn acknowledge_cancelled_write(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        id: MutationId,
        slot_ref: SlotRef,
    ) -> Result<bool, SlotTableError> {
        let matches = objects.cancelled_writes.get(&slot_ref).is_some_and(
            |(cancelled_object, cancelled_id)| cancelled_object == object_id && *cancelled_id == id,
        );
        if !matches {
            return Ok(false);
        }
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        Self::cancel_writer(&mut slots, slot_ref)?;
        objects.cancelled_writes.remove(&slot_ref);
        Ok(true)
    }

    fn reject_update_base(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        pending: PendingMutation,
        new_slot_ref: SlotRef,
    ) -> Result<CommitOutcome, SlotTableError> {
        let resolve_old_fence = Self::update_fence_resolution(object_id, pending);
        self.consume_writer(objects, object_id, new_slot_ref)?;
        Ok(CommitOutcome::BaseVersionMismatch {
            releasable_slot: new_slot_ref,
            resolve_old_fence,
        })
    }

    fn cancel_pending_mutation(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        pending: PendingMutation,
    ) -> Result<Option<SlotRef>, SlotTableError> {
        let slot_ref = Self::writing_slot(pending);
        if let Some(slot_ref) = slot_ref {
            let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                .lock()
                .unwrap();
            Self::mark_writer_draining(&mut slots, slot_ref)?;
        } else {
            Self::release_pending_retained(objects, object_id)?;
        }

        // An installed writer retains its guard until the exact mutation
        // acknowledges cancellation through commit or abort.
        Ok(slot_ref)
    }

    fn retain_cancelled_write(
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        pending: PendingMutation,
        slot_ref: Option<SlotRef>,
    ) {
        if let Some(slot_ref) = slot_ref {
            objects
                .cancelled_writes
                .insert(slot_ref, (object_id.clone(), pending.id));
        }
        objects.pending_mutations.remove(object_id);
    }

    fn rollback_pending_cancellation(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        slot_ref: Option<SlotRef>,
    ) -> Result<(), SlotTableError> {
        if let Some(slot_ref) = slot_ref {
            let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                .lock()
                .unwrap();
            let entry = Self::validated_entry_mut(&mut slots, slot_ref)?;
            if entry.state != ManagerSlotState::Draining || entry.global_ref_count != 1 {
                return Err(SlotTableError::SlotUnavailable);
            }
            if !entry.quarantined {
                entry.state = ManagerSlotState::Writing;
            }
        } else {
            self.reserve_retained(objects, object_id)?;
        }
        Ok(())
    }

    /// Swaps the visible generation under the caller's object lock. Both slot
    /// shards are locked in shard order, and nothing is mutated unless every
    /// check passes.
    fn swap_update_slots(
        &self,
        object_id: &ObjectId,
        swap: UpdateSwap,
        old_owner_indexes: &Arc<PeerIndexes>,
        new_owner_indexes: &Arc<PeerIndexes>,
        publish_binding: impl FnOnce(),
    ) -> Result<(bool, AllocationAuthority), SlotTableError> {
        let (old_id, new_id) = (swap.old_slot_ref.slot_id(), swap.new_slot_ref.slot_id());
        if old_id == new_id {
            return Err(SlotTableError::SlotUnavailable);
        }
        let (old_shard, new_shard) = (self.slot_shard_index(old_id), self.slot_shard_index(new_id));
        let mut low = self.slot_shards[old_shard.min(new_shard)].lock().unwrap();
        let mut high = (old_shard != new_shard)
            .then(|| self.slot_shards[old_shard.max(new_shard)].lock().unwrap());
        let (old_entry, new_entry) = match high.as_deref_mut() {
            None => {
                let [old, new] = low.get_disjoint_mut([&old_id, &new_id]);
                (old, new)
            }
            Some(high) if old_shard < new_shard => (low.get_mut(&old_id), high.get_mut(&new_id)),
            Some(high) => (high.get_mut(&old_id), low.get_mut(&new_id)),
        };
        let (old_entry, new_entry) =
            Self::validate_update_entries(object_id, swap, old_entry, new_entry)?;

        let old_release_ready = old_entry.global_ref_count == 0;
        let new_authority = new_entry.segment_id.allocation_authority();
        self.with_peer_binding_swap(
            old_id.peer_id(),
            old_owner_indexes,
            new_id.peer_id(),
            new_owner_indexes,
            object_id,
            || {
                new_entry.state = ManagerSlotState::Readable;
                new_entry.global_ref_count = 0;
                old_entry.state = ManagerSlotState::Draining;
                publish_binding();
            },
        )?;
        Ok((old_release_ready, new_authority))
    }

    /// Checks the base and hidden entries of an Update swap. The check order is
    /// part of the error contract: old generation, old state, new generation,
    /// then new state.
    fn validate_update_entries<'a>(
        object_id: &ObjectId,
        swap: UpdateSwap,
        old_entry: Option<&'a mut SlotEntry>,
        new_entry: Option<&'a mut SlotEntry>,
    ) -> Result<(&'a mut SlotEntry, &'a mut SlotEntry), SlotTableError> {
        let old_entry = Self::generation_checked(old_entry, swap.old_slot_ref)?;
        if old_entry.state != ManagerSlotState::Readable
            || old_entry.object_id.as_ref() != Some(object_id)
        {
            return Err(SlotTableError::BaseVersionMismatch);
        }
        let new_entry = Self::generation_checked(new_entry, swap.new_slot_ref)?;
        if new_entry.state != ManagerSlotState::Writing
            || new_entry.object_id.as_ref() != Some(object_id)
            || new_entry.segment_id != swap.reserved_segment.segment_id()
            || new_entry.global_ref_count != 1
        {
            return Err(SlotTableError::SlotUnavailable);
        }
        if swap.value_length > new_entry.capacity {
            return Err(SlotTableError::ValueTooLarge);
        }
        Ok((old_entry, new_entry))
    }

    fn generation_checked(
        entry: Option<&mut SlotEntry>,
        slot_ref: SlotRef,
    ) -> Result<&mut SlotEntry, SlotTableError> {
        entry
            .filter(|entry| entry.slot_generation == slot_ref.slot_generation())
            .ok_or(SlotTableError::StaleReference)
    }

    fn with_peer_binding_swap<T>(
        &self,
        old_peer: PeerId,
        old_indexes: &Arc<PeerIndexes>,
        new_peer: PeerId,
        new_indexes: &Arc<PeerIndexes>,
        object_id: &ObjectId,
        swap: impl FnOnce() -> T,
    ) -> Result<T, SlotTableError> {
        if old_peer == new_peer {
            let bindings = old_indexes.bindings.lock().unwrap();
            Self::check_live(old_indexes)?;
            if !bindings.contains(object_id) {
                return Err(SlotTableError::SlotUnavailable);
            }
            return Ok(swap());
        }

        let (first_indexes, second_indexes, old_is_first) = if old_peer.get() < new_peer.get() {
            (old_indexes, new_indexes, true)
        } else {
            (new_indexes, old_indexes, false)
        };
        let mut first_bindings = first_indexes.bindings.lock().unwrap();
        let mut second_bindings = second_indexes.bindings.lock().unwrap();
        let (old_bindings, new_bindings) = if old_is_first {
            (&mut *first_bindings, &mut *second_bindings)
        } else {
            (&mut *second_bindings, &mut *first_bindings)
        };
        Self::check_live(old_indexes)?;
        Self::check_live(new_indexes)?;
        if !old_bindings.contains(object_id) || new_bindings.contains(object_id) {
            return Err(SlotTableError::SlotUnavailable);
        }
        let result = swap();
        old_bindings.remove(object_id);
        new_bindings.insert(object_id.clone());
        Ok(result)
    }

    fn mark_writer_draining(
        slots: &mut HashMap<SlotId, SlotEntry>,
        slot_ref: SlotRef,
    ) -> Result<(), SlotTableError> {
        let entry = Self::validated_entry_mut(slots, slot_ref)?;
        match (entry.state, entry.global_ref_count) {
            (ManagerSlotState::Writing, 1) => {
                entry.state = ManagerSlotState::Draining;
                Ok(())
            }
            (ManagerSlotState::Draining, 0 | 1) => Ok(()),
            _ => Err(SlotTableError::SlotUnavailable),
        }
    }

    fn cancel_writer(
        slots: &mut HashMap<SlotId, SlotEntry>,
        slot_ref: SlotRef,
    ) -> Result<(), SlotTableError> {
        let entry = Self::validated_entry_mut(slots, slot_ref)?;
        match (entry.state, entry.global_ref_count) {
            (ManagerSlotState::Writing | ManagerSlotState::Draining, 1) => {
                entry.state = ManagerSlotState::Draining;
                entry.global_ref_count = 0;
                Ok(())
            }
            (ManagerSlotState::Draining, 0) => Ok(()),
            _ => Err(SlotTableError::SlotUnavailable),
        }
    }

    fn validated_entry(
        slots: &HashMap<SlotId, SlotEntry>,
        slot_ref: SlotRef,
    ) -> Result<&SlotEntry, SlotTableError> {
        let entry = slots
            .get(&slot_ref.slot_id())
            .ok_or(SlotTableError::StaleReference)?;
        if entry.slot_generation != slot_ref.slot_generation() {
            return Err(SlotTableError::StaleReference);
        }
        Ok(entry)
    }

    fn peer_indexes(&self, peer_id: PeerId) -> Result<Arc<PeerIndexes>, SlotTableError> {
        self.peer_shards[self.peer_shard_index(peer_id)]
            .lock()
            .unwrap()
            .get(&peer_id)
            .cloned()
            .ok_or(SlotTableError::UnknownPeer)
    }

    fn check_live(indexes: &PeerIndexes) -> Result<(), SlotTableError> {
        if indexes.detached.load(Ordering::Acquire) {
            Err(SlotTableError::PeerDetached)
        } else {
            Ok(())
        }
    }

    /// Reserves a retained generation for an object.
    fn reserve_retained(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
    ) -> Result<(), SlotTableError> {
        let count = objects.retained_counts.get(object_id).copied().unwrap_or(0);
        if count >= self.retained_generation_limit {
            return Err(SlotTableError::RetainedGenerationLimit);
        }
        objects.retained_counts.insert(object_id.clone(), count + 1);
        Ok(())
    }

    /// Releases one admitted generation from a key's retention count, removing
    /// the counter once no generations remain.
    fn release_pending_retained(
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
    ) -> Result<(), SlotTableError> {
        let Entry::Occupied(count) = objects.retained_counts.entry(object_id.clone()) else {
            return Err(SlotTableError::SlotUnavailable);
        };
        Self::release_retained_entry(count)
    }

    fn release_retained_entry(
        mut entry: OccupiedEntry<'_, ObjectId, usize>,
    ) -> Result<(), SlotTableError> {
        let count = entry.get_mut();
        if *count == 0 {
            return Err(SlotTableError::SlotUnavailable);
        }
        *count -= 1;
        if *count == 0 {
            entry.remove();
        }
        Ok(())
    }

    fn object_shard_index(&self, object_id: &ObjectId) -> usize {
        Self::hash_shard_index(object_id, self.object_shards.len())
    }

    fn slot_shard_index(&self, slot_id: SlotId) -> usize {
        Self::hash_shard_index(&slot_id, self.slot_shards.len())
    }

    fn hash_shard_index<T: Hash>(value: &T, shard_count: usize) -> usize {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish() as usize % shard_count
    }

    fn peer_shard_index(&self, peer_id: PeerId) -> usize {
        peer_id.get() as usize % self.peer_shards.len()
    }
}

#[cfg(test)]
mod tests;
