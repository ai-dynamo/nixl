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

use nixl_store_allocator::GlobalReservation;
use nixl_store_types::internal::{
    AcquireSeqNum, AllocationAuthority, FenceOwner, FenceResolution, InstallReadFence,
    LocalPublish, ObjectId, PeerId, PoolEpoch, ReadFenceKind, ReleaseAuthorization, RequestSeq,
    ResolveReadFence, RpcSessionId, SegmentRef, SlotBufferRef, SlotId, SlotRef,
};
use thiserror::Error;
use tracing::{debug, error, trace};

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

/// Lifecycle of the single active read fence on a published Local binding.
///
/// Only one fence is ever active per `SlotRef`. `Clear` cancelling a pending
/// Local `Update` takes over its fence rather than installing a second one.
/// `RestoreOld` is emitted under the object-shard lock as soon as the fence is
/// cleared, so any subsequent `InstallReadFence` on the same key is ordered
/// behind it on the per-peer FIFO.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BindingFence {
    /// `InstallReadFence(Hold)` emitted for `mutation`; awaiting
    /// `ReadFenceInstalled`. When `restore_on_install` is true, the Update
    /// aborted or mismatched before install ack, so `ReadFenceInstalled` emits
    /// `RestoreOld` and clears the fence.
    InstallingUpdate {
        mutation: MutationId,
        restore_on_install: bool,
    },
    /// `ReadFenceInstalled` received for an Update's `Hold` fence; ready for
    /// Commit.
    InstalledUpdate { mutation: MutationId },
    /// `InstallReadFence` emitted for a Clear, or taken over from an
    /// in-flight Update (`owner` retains the original `FenceOwner`). `kind` is
    /// what the owner was told to do with its entry: a Clear's own fence
    /// removes it, while a taken-over Update fence holds it for a later
    /// `ResolveReadFence(RemoveOld)`. A Clear's fence never enters an
    /// installed state: its ack removes the binding.
    InstallingClear {
        owner: FenceOwner,
        kind: ReadFenceKind,
    },
}

/// Why a slotted pending mutation was moved into `cancelled_writes`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CancelledReason {
    /// Cancelled by an incoming Clear.
    Clear,
    /// Cancelled because the Update's old Local read fence failed to install.
    FenceFailed,
}

/// Result of acknowledging `ReadFenceInstalled` in `SlotTable`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReadFenceAck {
    /// Update's old Local fence is installed and ready for Commit.
    Update {
        mutation: MutationId,
        commit_parked: bool,
    },
    /// Clear's fence is installed and the binding is removed; the slot drains,
    /// and `release_ready` reports that no reader holds it.
    Cleared { release_ready: bool },
    /// Clear's fence is installed but the binding could not be removed, for
    /// example because its owner was detached. The fence is cleared.
    ClearFailed(SlotTableError),
    /// Aborted or mismatched Update's fence finished installing; `RestoreOld`
    /// was emitted under the shard lock and the fence is now cleared.
    Restored,
}

/// Work `acknowledge_read_fence` hands to its caller under the object-shard lock.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ReadFenceAction {
    /// Send this `RestoreOld` to the owner of an aborted Update's old slot.
    Restore(ResolveReadFence),
    /// A Clear removed the binding: start draining `slot_ref`. `resolve_owner`
    /// is the fence to end with `RemoveOld` when the owner still holds its
    /// entry (an Update fence the Clear took over), otherwise `None`.
    Drain {
        slot_ref: SlotRef,
        resolve_owner: Option<FenceOwner>,
    },
    /// A Clear could not remove the binding: answer its requester with an error.
    FailClear,
}

/// Work `SlotTable::clear` hands to its caller under the object-shard lock.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ClearAction {
    /// A published binding was removed: start draining `slot_ref`. `resolve_owner`
    /// is set when Clear took over an already-installed Update fence; `None` for
    /// a Global binding.
    Drain {
        slot_ref: SlotRef,
        authority: AllocationAuthority,
        resolve_owner: Option<FenceOwner>,
    },
    /// Clear claimed a fresh Local read fence: record the waiting requester
    /// and emit this `InstallReadFence(Remove)` under lock.
    InstallFence(InstallReadFence),
    /// Clear took over an in-flight Update read fence on `slot_ref`: record
    /// the waiting requester under lock without emitting a second fence.
    TakeOverFence { slot_ref: SlotRef },
}

/// Result of processing a rejected `InstallReadFence` in `SlotTable`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FailedReadFence {
    /// Clear's fence failed; `on_clear_failed` ran under the object-shard lock.
    Clear,
    /// An already-aborted or mismatched Update's fence failed; nothing left to do.
    AbortedUpdate,
    /// A live Update's fence failed; the pending mutation was cancelled and any
    /// slotted write waits in `cancelled_writes` for Commit or AbortPut.
    LiveUpdate {
        mutation: MutationId,
        commit_parked: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PendingMutation {
    id: MutationId,
    request_kind: RequestKind,
    resolved_mode: ResolvedMode,
    base_version: Option<SlotRef>,
    stage: PlacementStage,
    update_fence_required: bool,
    commit_parked: bool,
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
    /// Active read fence for a Local binding, if any.
    fence: Option<BindingFence>,
}

impl<const METADATA_CAPACITY: usize> ObjectBinding<METADATA_CAPACITY> {
    fn is_clearing(&self) -> bool {
        matches!(self.fence, Some(BindingFence::InstallingClear { .. }))
    }
}

pub(crate) struct SlotEntry {
    object_id: Option<ObjectId>,
    backing: SlotBacking,
    pool_epoch: PoolEpoch,
    offset: u64,
    capacity: u64,
    state: ManagerSlotState,
    quarantined: bool,
    global_ref_count: u64,
    last_access: u64,
}

enum SlotBacking {
    Global(Box<GlobalReservation>),
    Local,
}

impl SlotBacking {
    const fn authority(&self) -> AllocationAuthority {
        match self {
            Self::Global(_) => AllocationAuthority::Manager,
            Self::Local => AllocationAuthority::NsClient,
        }
    }
}

type SlotShard = HashMap<SlotId, SlotEntry>;

struct CancelledWrite {
    object_id: ObjectId,
    mutation_id: MutationId,
    reason: CancelledReason,
    commit_parked: bool,
}

pub(crate) struct ObjectShard<const METADATA_CAPACITY: usize> {
    objects: HashMap<ObjectId, ObjectBinding<METADATA_CAPACITY>>,
    pending_mutations: HashMap<ObjectId, PendingMutation>,
    cancelled_writes: HashMap<SlotRef, CancelledWrite>,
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
    slot_shards: Vec<Mutex<SlotShard>>,
    peer_shards: Vec<Mutex<HashMap<PeerId, Arc<PeerIndexes>>>>,
    retained_generation_limit: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ResolvedSlot {
    slot_ref: SlotRef,
    offset: u64,
    capacity: u64,
}

/// Whether a `commit_mutation` call came directly from a client or from
/// resuming a parked Update `Commit` after its read fence resolved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CommitSource {
    /// A `Commit` request received from the client.
    Request,
    /// A parked `Commit` resumed after its read fence installed, failed, or
    /// was cancelled by `Clear`.
    Parked,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
    /// The Update's old Local read fence failed before Commit; the hidden slot
    /// is releasable and Commit should be rejected.
    FenceFailed {
        releasable_slot: SlotRef,
    },
    BaseVersionMismatch {
        releasable_slot: SlotRef,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CommitAction {
    LocalPublish(LocalPublish),
    UpdateVisibility {
        publish: Option<LocalPublish>,
        old_slot_ref: SlotRef,
        old_authority: AllocationAuthority,
        old_fence_owner: Option<FenceOwner>,
        old_release_ready: bool,
    },
    RestoreOldFence(ResolveReadFence),
    /// The Update's old Local read fence is still installing; caller parks the
    /// Commit under the object-shard lock before any fence ack or Clear runs.
    FencePending,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct UpsertAdmission {
    pub(crate) resolved_mode: ResolvedMode,
    pub(crate) base_version: Option<SlotRef>,
    pub(crate) fence_required: bool,
    pub(crate) replayed: bool,
    pub(crate) buffer: Option<SlotBufferRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BindingClearOutcome {
    BindingInvalidated {
        slot_ref: SlotRef,
        release_ready: bool,
        /// Set when Clear took over an already-installed Update fence and
        /// invalidated the binding immediately; caller resolves with `RemoveOld`.
        resolve_fence_owner: Option<FenceOwner>,
    },
    FenceRequired {
        slot_ref: SlotRef,
    },
    /// Clear took over an in-flight Update read fence; no second
    /// `InstallReadFence` should be sent.
    FenceTakenOver {
        slot_ref: SlotRef,
        fence_owner: FenceOwner,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ClearOutcome {
    ReservationCancelled {
        slot_ref: Option<SlotRef>,
        release_ready: bool,
    },
    UpdateAborted {
        slot_ref: Option<SlotRef>,
        release_ready: bool,
    },
    BindingInvalidated {
        slot_ref: SlotRef,
        release_ready: bool,
        resolve_fence_owner: Option<FenceOwner>,
    },
    /// The key is marked clearing; its binding may be removed only once the
    /// owner acknowledges the read fence.
    FenceRequired { slot_ref: SlotRef },
    /// Clear took over an in-flight Update read fence on the Local binding.
    FenceTakenOver {
        slot_ref: SlotRef,
        fence_owner: FenceOwner,
    },
    /// A pre-swap update was cancelled and its still-visible base binding was
    /// independently invalidated or fenced by the same clear.
    UpdateCancelled {
        mutation: MutationId,
        commit_parked: bool,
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
                resolve_fence_owner,
            } => Self::BindingInvalidated {
                slot_ref,
                release_ready,
                resolve_fence_owner,
            },
            BindingClearOutcome::FenceRequired { slot_ref } => Self::FenceRequired { slot_ref },
            BindingClearOutcome::FenceTakenOver {
                slot_ref,
                fence_owner,
            } => Self::FenceTakenOver {
                slot_ref,
                fence_owner,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GlobalReleaseOutcome {
    Released { slot_ref: SlotRef },
    Retired { slot_ref: SlotRef },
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

    pub(crate) const fn fence_owner(self) -> FenceOwner {
        FenceOwner::new(self.peer_id, self.session_id, self.request_seq)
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
            fence_required: pending.update_fence_required,
            replayed,
            buffer,
        }
    }
}

impl ResolvedSlot {
    const fn from_global_reservation(reservation: &GlobalReservation) -> Self {
        Self::new(
            SlotRef::new(
                reservation.segment_ref(),
                reservation.pool_epoch(),
                reservation.serial(),
            ),
            reservation.offset(),
            reservation.capacity(),
        )
    }

    pub(crate) const fn new(slot_ref: SlotRef, offset: u64, capacity: u64) -> Self {
        Self {
            slot_ref,
            offset,
            capacity,
        }
    }

    pub(crate) const fn slot_ref(self) -> SlotRef {
        self.slot_ref
    }

    pub(crate) const fn segment_ref(self) -> SegmentRef {
        self.slot_ref.segment_ref()
    }

    pub(crate) const fn buffer_ref(self, value_length: u64) -> SlotBufferRef {
        SlotBufferRef::new(self.slot_ref(), self.offset, value_length)
    }

    fn require_local(self) -> Result<(), SlotTableError> {
        if self.segment_ref().segment_id().allocation_authority() != AllocationAuthority::NsClient {
            return Err(SlotTableError::SlotUnavailable);
        }
        Ok(())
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
                .map(|_| Mutex::new(SlotShard::default()))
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
        slot.require_local()?;
        self.validate_resolved_slot(slot)?;
        self.admit_put(
            object_id,
            owner,
            slot.segment_ref(),
            value_length,
            Some(slot),
        )?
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

        let (resolved_mode, base_version, update_fence_required) =
            if let Some(binding) = objects.objects.get(&object_id) {
                if binding.fence.is_some() {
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
                let needs_fence = entry.backing.authority() == AllocationAuthority::NsClient;
                (ResolvedMode::Update, Some(slot_ref), needs_fence)
            } else {
                (ResolvedMode::Put, None, false)
            };

        self.reserve_retained(&mut objects, &object_id)?;
        let pending = PendingMutation {
            id,
            request_kind: RequestKind::Upsert,
            resolved_mode,
            base_version,
            stage: PlacementStage::AwaitingPlacement,
            update_fence_required,
            commit_parked: false,
            value_length,
        };
        objects.pending_mutations.insert(object_id.clone(), pending);
        if update_fence_required {
            let fence_owner = id.fence_owner();
            let slot_ref = base_version.expect("Local Update always has a base version");
            objects
                .objects
                .get_mut(&object_id)
                .expect("checked Local binding exists")
                .fence = Some(BindingFence::InstallingUpdate {
                mutation: id,
                restore_on_install: false,
            });
            fence_callback(InstallReadFence::new(
                fence_owner,
                object_id,
                slot_ref,
                ReadFenceKind::Hold,
            ));
        }
        Ok(UpsertAdmission::from_pending(pending, false, None))
    }

    /// Processes `ReadFenceInstalled` for either an Update or a Clear fence,
    /// invoking `action_callback` at most once under the object-shard lock.
    ///
    /// An Update's fence becomes `Installed`, ready for Commit. If the Update
    /// aborted or mismatched while `InstallReadFence` was in flight
    /// (`restore_on_install`), the fence is cleared instead and the callback
    /// gets `RestoreOld`, so no later `InstallReadFence` on the key can
    /// overtake it. A Clear's fence removes the binding at once and the
    /// callback starts its drain; if the removal fails, the fence is cleared
    /// and the callback fails the Clear.
    pub(crate) fn acknowledge_read_fence(
        &self,
        object_id: &ObjectId,
        owner: FenceOwner,
        slot_ref: SlotRef,
        action_callback: impl FnOnce(ReadFenceAction),
    ) -> Result<ReadFenceAck, SlotTableError> {
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        let binding = objects
            .objects
            .get_mut(object_id)
            .ok_or(SlotTableError::FenceNotHeld)?;
        if binding.slot_ref != slot_ref {
            return Err(SlotTableError::StaleReference);
        }
        match binding.fence {
            Some(BindingFence::InstallingUpdate {
                mutation,
                restore_on_install,
            }) if mutation.fence_owner() == owner => {
                if restore_on_install {
                    binding.fence = None;
                    action_callback(ReadFenceAction::Restore(ResolveReadFence::new(
                        owner,
                        object_id.clone(),
                        slot_ref,
                        FenceResolution::RestoreOld,
                    )));
                    return Ok(ReadFenceAck::Restored);
                }
                binding.fence = Some(BindingFence::InstalledUpdate { mutation });
                let commit_parked = objects
                    .pending_mutations
                    .get(object_id)
                    .is_some_and(|pending| pending.id == mutation && pending.commit_parked);
                Ok(ReadFenceAck::Update {
                    mutation,
                    commit_parked,
                })
            }
            // A repeated acknowledgement of an installed Update fence changes nothing.
            Some(BindingFence::InstalledUpdate { mutation }) if mutation.fence_owner() == owner => {
                Ok(ReadFenceAck::Update {
                    mutation,
                    commit_parked: false,
                })
            }
            Some(BindingFence::InstallingClear {
                owner: active,
                kind,
            }) if active == owner => {
                let mut action_callback = Some(action_callback);
                let resolve_owner = (kind == ReadFenceKind::Hold).then_some(owner);
                let removed = self.invalidate_binding(
                    &mut objects,
                    object_id,
                    slot_ref,
                    resolve_owner,
                    |slot_ref, _authority, resolve_owner| {
                        if let Some(callback) = action_callback.take() {
                            callback(ReadFenceAction::Drain {
                                slot_ref,
                                resolve_owner,
                            });
                        }
                    },
                );
                match removed {
                    Ok(BindingClearOutcome::BindingInvalidated { release_ready, .. }) => {
                        Ok(ReadFenceAck::Cleared { release_ready })
                    }
                    Ok(outcome) => unreachable!("invalidate_binding returned {outcome:?}"),
                    // Removal changed nothing, so the key stays bound and usable.
                    Err(error) => {
                        Self::readable_binding_mut(&mut objects, object_id)?.fence = None;
                        if let Some(callback) = action_callback.take() {
                            callback(ReadFenceAction::FailClear);
                        }
                        Ok(ReadFenceAck::ClearFailed(error))
                    }
                }
            }
            _ => Err(SlotTableError::FenceNotHeld),
        }
    }

    /// Processes a rejected `InstallReadFence`, clearing the binding's active
    /// fence without emitting `RestoreOld`. For a Clear fence, invokes
    /// `on_clear_failed` while holding the object-shard lock so no subsequent
    /// Clear on the same `SlotRef` can race `ClearHandler::fence_failed`.
    pub(crate) fn fail_read_fence(
        &self,
        object_id: &ObjectId,
        owner: FenceOwner,
        slot_ref: SlotRef,
        on_clear_failed: impl FnOnce(),
    ) -> Result<FailedReadFence, SlotTableError> {
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        let binding = objects
            .objects
            .get_mut(object_id)
            .ok_or(SlotTableError::FenceNotHeld)?;
        if binding.slot_ref != slot_ref {
            return Err(SlotTableError::StaleReference);
        }
        match binding.fence {
            Some(BindingFence::InstallingClear { owner: active, .. }) if active == owner => {
                binding.fence = None;
                on_clear_failed();
                Ok(FailedReadFence::Clear)
            }
            Some(BindingFence::InstallingUpdate {
                mutation,
                restore_on_install: true,
            }) if mutation.fence_owner() == owner => {
                binding.fence = None;
                Ok(FailedReadFence::AbortedUpdate)
            }
            Some(BindingFence::InstallingUpdate {
                mutation: id,
                restore_on_install: false,
            }) if id.fence_owner() == owner => {
                let pending = objects
                    .pending_mutations
                    .get(object_id)
                    .copied()
                    .filter(|pending| pending.id == id);
                let result = match pending {
                    Some(pending) => {
                        let cancelled_slot =
                            self.cancel_pending_mutation(&mut objects, object_id, pending)?;
                        Self::retain_cancelled_write(
                            &mut objects,
                            object_id,
                            pending,
                            cancelled_slot,
                            CancelledReason::FenceFailed,
                        );
                        FailedReadFence::LiveUpdate {
                            mutation: id,
                            commit_parked: pending.commit_parked,
                        }
                    }
                    None => FailedReadFence::AbortedUpdate,
                };
                if let Some(binding) = objects.objects.get_mut(object_id) {
                    binding.fence = None;
                }
                Ok(result)
            }
            _ => Err(SlotTableError::FenceNotHeld),
        }
    }

    /// Installs the NSClient's slot for a manager-authorized Local fallback.
    pub(crate) fn install_local_writing_slot(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        slot: ResolvedSlot,
    ) -> Result<SlotRef, SlotTableError> {
        slot.require_local()?;
        self.install_writing_slot_inner(object_id, owner, slot, &mut None)
    }

    /// Installs a Global reservation under its segment and allocation serial.
    /// A rejected installation returns the untouched reservation to its caller.
    pub(crate) fn install_global_reservation(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        reservation: GlobalReservation,
    ) -> Result<ResolvedSlot, (SlotTableError, GlobalReservation)> {
        let slot = ResolvedSlot::from_global_reservation(&reservation);
        if slot.segment_ref().segment_id().allocation_authority() != AllocationAuthority::Manager {
            return Err((SlotTableError::SlotUnavailable, reservation));
        }
        let mut reservation = Some(reservation);
        self.install_writing_slot_inner(object_id, owner, slot, &mut reservation)
            .map(|_| slot)
            .map_err(|error| {
                (
                    error,
                    reservation.expect("a rejected installation preserves its reservation"),
                )
            })
    }

    fn install_writing_slot_inner(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        slot: ResolvedSlot,
        reservation: &mut Option<GlobalReservation>,
    ) -> Result<SlotRef, SlotTableError> {
        self.validate_resolved_slot(slot)?;
        let writer_indexes = self.peer_indexes(owner.peer_id())?;
        let segment_indexes = self.peer_indexes(slot.segment_ref().peer_id())?;
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        Self::check_live(&writer_indexes)?;
        Self::check_live(&segment_indexes)?;
        let pending = Self::pending_mutation_mut(&mut objects, object_id, owner)?;
        let reserved_segment = match pending.stage {
            PlacementStage::AwaitingPlacement if pending.request_kind == RequestKind::Upsert => {
                slot.segment_ref()
            }
            PlacementStage::AwaitingAllocation { segment_ref } => segment_ref,
            PlacementStage::Writing { .. } => return Err(SlotTableError::SlotAlreadyAssigned),
            PlacementStage::AwaitingPlacement => return Err(SlotTableError::SlotUnavailable),
        };
        if reserved_segment != slot.segment_ref() {
            return Err(SlotTableError::SegmentMismatch);
        }

        let slot_ref = self.activate_resolved_slot(object_id, slot, reservation)?;
        pending.stage = PlacementStage::Writing {
            segment_ref: reserved_segment,
            slot_ref,
        };
        Ok(slot_ref)
    }

    /// Commits the fixed Put-or-Update mode recorded at admission.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_mutation(
        &self,
        object_id: &ObjectId,
        id: MutationId,
        slot_ref: SlotRef,
        base_version: Option<SlotRef>,
        metadata: Option<&[u8]>,
        source: CommitSource,
        action_callback: impl FnOnce(CommitAction),
    ) -> Result<CommitOutcome, SlotTableError> {
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        if let Some(reason) =
            self.acknowledge_cancelled_write(&mut objects, object_id, id, slot_ref, source)?
        {
            return Ok(match reason {
                CancelledReason::Clear => CommitOutcome::Cancelled {
                    releasable_slot: slot_ref,
                },
                CancelledReason::FenceFailed => CommitOutcome::FenceFailed {
                    releasable_slot: slot_ref,
                },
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
                source,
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
        let reserved_segment = match pending.stage {
            PlacementStage::Writing {
                segment_ref,
                slot_ref: assigned,
            } if assigned == slot_ref => segment_ref,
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
                || slot_ref.segment_ref() != reserved_segment
                || entry.global_ref_count != 1
            {
                return Err(SlotTableError::SlotUnavailable);
            }
            if value_length > entry.capacity {
                return Err(SlotTableError::ValueTooLarge);
            }
            let allocation_authority = entry.backing.authority();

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
                    fence: None,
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
        source: CommitSource,
        action_callback: impl FnOnce(CommitAction),
    ) -> Result<CommitOutcome, SlotTableError> {
        let pending = objects
            .pending_mutations
            .get_mut(object_id)
            .ok_or(SlotTableError::PutNotFound)?;
        if pending.id != id {
            return Err(SlotTableError::MutationIdMismatch);
        }
        if pending.resolved_mode != ResolvedMode::Update {
            return Err(SlotTableError::InvalidMutationMode);
        }
        if pending.commit_parked && source == CommitSource::Request {
            return Err(SlotTableError::MutationContention);
        }
        let PlacementStage::Writing {
            segment_ref: reserved_segment,
            slot_ref: assigned_slot,
        } = pending.stage
        else {
            return Err(SlotTableError::SlotUnavailable);
        };
        if assigned_slot != new_slot_ref {
            return Err(SlotTableError::StaleReference);
        }
        if source == CommitSource::Parked {
            // Clear before running the swap so a swap failure (e.g. a
            // quarantined slot) leaves the mutation abortable by the client.
            pending.commit_parked = false;
        }

        if pending.base_version != Some(base_version) {
            let pending = *pending;
            return self.reject_update_base(
                objects,
                object_id,
                pending,
                new_slot_ref,
                action_callback,
            );
        }
        let value_length = pending.value_length;

        let binding_matches = objects
            .objects
            .get(object_id)
            .is_some_and(|binding| binding.slot_ref == base_version && !binding.is_clearing());
        if !binding_matches {
            let pending = *pending;
            return self.reject_update_base(
                objects,
                object_id,
                pending,
                new_slot_ref,
                action_callback,
            );
        }
        let opaque_metadata = metadata.map(OpaqueMetadata::try_new).transpose()?;
        let old_fence_owner = if pending.update_fence_required {
            match objects.objects.get(object_id).and_then(|b| b.fence) {
                Some(BindingFence::InstallingUpdate {
                    mutation,
                    restore_on_install: false,
                }) if mutation == id => {
                    pending.commit_parked = true;
                    action_callback(CommitAction::FencePending);
                    return Ok(CommitOutcome::FencePending);
                }
                Some(BindingFence::InstalledUpdate { mutation }) if mutation == id => {
                    Some(mutation.fence_owner())
                }
                _ => return Err(SlotTableError::FenceNotHeld),
            }
        } else {
            None
        };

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
        let (old_release_ready, old_authority, new_authority) = self.swap_update_slots(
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
                        fence: None,
                    },
                );
            },
        )?;

        let publish = (new_authority == AllocationAuthority::NsClient)
            .then(|| LocalPublish::new(object_id.clone(), new_slot_ref, value_length));
        let outcome = CommitOutcome::UpdateCommitted {
            slot_ref: new_slot_ref,
            value_length,
        };
        action_callback(CommitAction::UpdateVisibility {
            publish,
            old_slot_ref: base_version,
            old_authority,
            old_fence_owner,
            old_release_ready,
        });
        objects.pending_mutations.remove(object_id);
        Ok(outcome)
    }

    /// Cancels an unpublished PUT or Update and reports whether its slot can be
    /// released. If the Update's read fence is installed, clears the fence and
    /// invokes `restore_callback` while still holding the object-shard lock.
    pub(crate) fn abort_put(
        &self,
        object_id: &ObjectId,
        owner: MutationId,
        slot_ref: Option<SlotRef>,
        restore_callback: impl FnOnce(ResolveReadFence),
    ) -> Result<ClearOutcome, SlotTableError> {
        trace!(?object_id, ?owner, ?slot_ref, "aborting PUT");
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        // A write cancelled by Clear has no fence left to resolve: Clear owns
        // the base binding's fence.
        if let Some(slot_ref) = slot_ref
            && self
                .acknowledge_cancelled_write(
                    &mut objects,
                    object_id,
                    owner,
                    slot_ref,
                    CommitSource::Request,
                )?
                .is_some()
        {
            return Ok(ClearOutcome::ReservationCancelled {
                slot_ref: Some(slot_ref),
                release_ready: true,
            });
        }
        let pending = Self::pending_mutation(&objects, object_id, owner)?;
        if pending.commit_parked {
            return Err(SlotTableError::SlotUnavailable);
        }
        let assigned_slot = Self::writing_slot(pending);
        if assigned_slot != slot_ref {
            return Err(SlotTableError::StaleReference);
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
            Self::release_update_fence(&mut objects, object_id, pending, restore_callback);
            ClearOutcome::UpdateAborted {
                slot_ref: assigned_slot,
                release_ready,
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
        Ok((slot_ref.segment_ref(), object_id))
    }

    /// Quarantines an exact Global destination owned by the reporting writer.
    /// The retained reservation keeps the bytes unavailable for reuse. The
    /// writer keeps its guard until AbortPut or Clear cancellation is acknowledged.
    /// Returns true only when this report creates the quarantine.
    pub(crate) fn write_failed(
        &self,
        object_id: &ObjectId,
        writer_peer: PeerId,
        writer_session: RpcSessionId,
        slot_ref: SlotRef,
    ) -> Result<bool, SlotTableError> {
        let objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        let owner = objects
            .cancelled_writes
            .get(&slot_ref)
            .filter(|entry| &entry.object_id == object_id)
            .map(|entry| entry.mutation_id)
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
            || entry.backing.authority() != AllocationAuthority::Manager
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
        entry.quarantined = true;
        entry.state = ManagerSlotState::Draining;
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

    /// Invalidates a binding or PUT and invokes `action_callback` at most once
    /// under the object-shard lock to start draining, emit `InstallReadFence`,
    /// or register a waiting requester on a taken-over Update fence.
    pub(crate) fn clear(
        &self,
        object_id: &ObjectId,
        clear_owner: FenceOwner,
        action_callback: impl FnOnce(ClearAction),
    ) -> Result<ClearOutcome, SlotTableError> {
        trace!(?object_id, "clearing object");
        let mut objects = self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap();
        if let Some(pending) = objects.pending_mutations.get(object_id).copied() {
            let cancelled_slot = self.cancel_pending_mutation(&mut objects, object_id, pending)?;
            return match pending.resolved_mode {
                ResolvedMode::Put => {
                    Self::retain_cancelled_write(
                        &mut objects,
                        object_id,
                        pending,
                        cancelled_slot,
                        CancelledReason::Clear,
                    );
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
                    let binding = match self.clear_visible_binding(
                        &mut objects,
                        object_id,
                        clear_owner,
                        action_callback,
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
                    Self::retain_cancelled_write(
                        &mut objects,
                        object_id,
                        pending,
                        cancelled_slot,
                        CancelledReason::Clear,
                    );
                    Ok(ClearOutcome::UpdateCancelled {
                        mutation: pending.id,
                        commit_parked: pending.commit_parked,
                        slot_ref: cancelled_slot,
                        binding,
                    })
                }
            };
        }

        self.clear_visible_binding(&mut objects, object_id, clear_owner, action_callback)
            .map(Into::into)
    }

    fn clear_visible_binding(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        clear_owner: FenceOwner,
        action_callback: impl FnOnce(ClearAction),
    ) -> Result<BindingClearOutcome, SlotTableError> {
        let binding = Self::readable_binding(objects, object_id)?;
        let slot_ref = binding.slot_ref;
        let active_fence = binding.fence;
        let allocation_authority = {
            let slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
                .lock()
                .unwrap();
            let entry = Self::validated_entry(&slots, slot_ref)?;
            if entry.state != ManagerSlotState::Readable {
                return Err(SlotTableError::NotReadable);
            }
            entry.backing.authority()
        };
        if allocation_authority == AllocationAuthority::Manager {
            // A Global segment carries no local key index anywhere, so no
            // local resolution of this key exists to fence.
            return self.invalidate_binding(
                objects,
                object_id,
                slot_ref,
                None,
                |slot_ref, authority, resolve_owner| {
                    action_callback(ClearAction::Drain {
                        slot_ref,
                        authority,
                        resolve_owner,
                    });
                },
            );
        }
        match active_fence {
            None => {
                Self::readable_binding_mut(objects, object_id)?.fence =
                    Some(BindingFence::InstallingClear {
                        owner: clear_owner,
                        kind: ReadFenceKind::Remove,
                    });
                action_callback(ClearAction::InstallFence(InstallReadFence::new(
                    clear_owner,
                    object_id.clone(),
                    slot_ref,
                    ReadFenceKind::Remove,
                )));
                debug!(
                    ?object_id,
                    ?slot_ref,
                    "CLEAR claimed the key; fence required"
                );
                Ok(BindingClearOutcome::FenceRequired { slot_ref })
            }
            // Take over an in-flight Update fence (either actively cancelled
            // above or an aborted Update waiting to restore) without sending a
            // second InstallReadFence.
            Some(BindingFence::InstallingUpdate { mutation, .. }) => {
                let owner = mutation.fence_owner();
                Self::readable_binding_mut(objects, object_id)?.fence =
                    Some(BindingFence::InstallingClear {
                        owner,
                        kind: ReadFenceKind::Hold,
                    });
                action_callback(ClearAction::TakeOverFence { slot_ref });
                debug!(
                    ?object_id,
                    ?slot_ref,
                    ?owner,
                    "CLEAR took over in-flight Update fence"
                );
                Ok(BindingClearOutcome::FenceTakenOver {
                    slot_ref,
                    fence_owner: owner,
                })
            }
            // Take over an already-installed Update fence and invalidate the
            // binding immediately, resolving the Update's fence with RemoveOld.
            Some(BindingFence::InstalledUpdate { mutation }) => self.invalidate_binding(
                objects,
                object_id,
                slot_ref,
                Some(mutation.fence_owner()),
                |slot_ref, authority, resolve_owner| {
                    action_callback(ClearAction::Drain {
                        slot_ref,
                        authority,
                        resolve_owner,
                    });
                },
            ),
            Some(BindingFence::InstallingClear { .. }) => Err(SlotTableError::AlreadyClearing),
        }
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
        resolve_fence_owner: Option<FenceOwner>,
        invalidation_callback: impl FnOnce(SlotRef, AllocationAuthority, Option<FenceOwner>),
    ) -> Result<BindingClearOutcome, SlotTableError> {
        let peer_indexes = self.peer_indexes(slot_ref.slot_id().peer_id())?;
        // Only the object shard stays held across the callback.
        let (release_ready, authority) = {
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
            (entry.global_ref_count == 0, entry.backing.authority())
        };
        invalidation_callback(slot_ref, authority, resolve_fence_owner);
        let outcome = BindingClearOutcome::BindingInvalidated {
            slot_ref,
            release_ready,
            resolve_fence_owner,
        };
        trace!(
            ?object_id,
            ?slot_ref,
            release_ready,
            "CLEAR invalidated the binding"
        );
        Ok(outcome)
    }

    /// Invalidates a drained Global occupancy before freeing its bytes.
    /// The object shard serializes the retention refund with physical release.
    /// The release callback takes allocator locks with only the object shard
    /// held. Allocation drops its allocator locks before entering the slot table.
    pub(crate) fn finalize_global_release<E: From<SlotTableError>>(
        &self,
        slot_ref: SlotRef,
        release: impl FnOnce(GlobalReservation) -> Result<(), E>,
    ) -> Result<GlobalReleaseOutcome, E> {
        let (segment_ref, object_id) = self.slot_identity(slot_ref)?;
        if segment_ref.segment_id().allocation_authority() != AllocationAuthority::Manager {
            return Err(SlotTableError::SlotUnavailable.into());
        }
        let mut objects = self.object_shards[self.object_shard_index(&object_id)]
            .lock()
            .unwrap();
        let slot_id = slot_ref.slot_id();
        let mut slots = self.slot_shards[self.slot_shard_index(slot_id)]
            .lock()
            .unwrap();
        let Entry::Occupied(mut record) = slots.entry(slot_id) else {
            return Err(SlotTableError::StaleReference.into());
        };
        let entry = record.get_mut();
        if !Self::matches_reference(entry, slot_ref) {
            return Err(SlotTableError::StaleReference.into());
        }
        if !matches!(entry.backing, SlotBacking::Global(_)) {
            error!(?slot_ref, "Global slot has Local backing");
            return Err(SlotTableError::SlotUnavailable.into());
        }
        Self::check_ready_for_release(entry)?;
        let count = Self::retention_for_release(&mut objects, object_id)?;
        if entry.quarantined {
            entry.object_id = None;
            entry.state = ManagerSlotState::Retired;
            Self::release_retained_entry(count)?;
            return Ok(GlobalReleaseOutcome::Retired { slot_ref });
        }

        let SlotBacking::Global(reservation) = record.remove().backing else {
            unreachable!("Global backing was checked under the slot shard lock");
        };
        drop(slots);
        let result = release(*reservation);
        Self::release_retained_entry(count)?;
        result?;
        Ok(GlobalReleaseOutcome::Released { slot_ref })
    }

    /// Frees Manager bookkeeping and authorizes the owner to free a local slot.
    /// The owner returns the private allocation once its local readers drain.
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
        let Entry::Occupied(record) = slots.entry(slot_ref.slot_id()) else {
            return Err(SlotTableError::StaleReference);
        };
        let entry = record.get();
        if !Self::matches_reference(entry, slot_ref) {
            return Err(SlotTableError::StaleReference);
        }
        Self::check_ready_for_release(entry)?;
        if entry.backing.authority() != AllocationAuthority::NsClient {
            return Err(SlotTableError::SlotUnavailable);
        }
        Self::release_retained_entry(Self::retention_for_release(&mut objects, object_id)?)?;

        record.remove();
        debug!(?slot_ref, "authorized Local slot release");
        Ok(ReleaseAuthorization::new(slot_ref))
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
            match self.activate_resolved_slot(&object_id, slot, &mut None) {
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
                update_fence_required: false,
                commit_parked: false,
                value_length,
            },
        );
        Ok(slot_ref)
    }

    fn activate_resolved_slot(
        &self,
        object_id: &ObjectId,
        slot: ResolvedSlot,
        reservation: &mut Option<GlobalReservation>,
    ) -> Result<SlotRef, SlotTableError> {
        let slot_ref = slot.slot_ref();
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        Self::activate_slot(&mut slots, object_id, slot, reservation)?;
        Ok(slot_ref)
    }

    fn validate_resolved_slot(&self, slot: ResolvedSlot) -> Result<(), SlotTableError> {
        if slot.capacity == 0 || slot.offset.checked_add(slot.capacity).is_none() {
            return Err(SlotTableError::InvalidSlotLayout);
        }
        Ok(())
    }

    fn activate_slot(
        slots: &mut SlotShard,
        object_id: &ObjectId,
        slot: ResolvedSlot,
        reservation: &mut Option<GlobalReservation>,
    ) -> Result<(), SlotTableError> {
        let slot_ref = slot.slot_ref();
        let authority = slot.segment_ref().segment_id().allocation_authority();
        let Entry::Vacant(entry) = slots.entry(slot_ref.slot_id()) else {
            return Err(SlotTableError::SlotUnavailable);
        };
        // authorize_local_release removes drained Local records, including
        // those released by AbortPut. Keeping no tombstones bounds the table
        // by live records. A vacant (segment, serial) key passes this check
        // even if a new request proposes a previously retired serial.
        //
        // The NSClient transport sends each request once per session, with
        // no retransmission and a fresh session on reconnect. After a
        // successful AbortPut, release_unpublished consumes the LocalSlot.
        // New reservations get increasing serials within the segment epoch,
        // so the shipped NSClient never re-proposes a retired serial.
        //
        // A buggy or hostile NSClient can re-propose a retired serial in a
        // new request and alias a reused range. The Manager trusts the
        // owner's allocator to keep live reservations disjoint. A follow-up
        // could add a bounded stale-serial guard.
        let backing = match authority {
            AllocationAuthority::Manager => SlotBacking::Global(Box::new(
                reservation.take().ok_or(SlotTableError::SlotUnavailable)?,
            )),
            AllocationAuthority::NsClient => SlotBacking::Local,
        };
        entry.insert(SlotEntry {
            object_id: Some(object_id.clone()),
            backing,
            pool_epoch: slot_ref.pool_epoch(),
            offset: slot.offset,
            capacity: slot.capacity,
            state: ManagerSlotState::Writing,
            quarantined: false,
            global_ref_count: 1,
            last_access: 0,
        });
        Ok(())
    }

    fn matches_reference(entry: &SlotEntry, slot_ref: SlotRef) -> bool {
        entry.pool_epoch == slot_ref.pool_epoch()
    }

    fn validated_entry_mut(
        slots: &mut SlotShard,
        slot_ref: SlotRef,
    ) -> Result<&mut SlotEntry, SlotTableError> {
        Self::reference_checked(slots.get_mut(&slot_ref.slot_id()), slot_ref)
    }

    fn check_ready_for_release(entry: &SlotEntry) -> Result<(), SlotTableError> {
        if entry.state != ManagerSlotState::Draining || entry.global_ref_count != 0 {
            return Err(SlotTableError::SlotUnavailable);
        }
        Ok(())
    }

    fn retention_for_release(
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: ObjectId,
    ) -> Result<OccupiedEntry<'_, ObjectId, usize>, SlotTableError> {
        match objects.retained_counts.entry(object_id) {
            Entry::Occupied(count) if *count.get() > 0 => Ok(count),
            Entry::Occupied(_) => Err(SlotTableError::SlotUnavailable),
            Entry::Vacant(_) => Err(SlotTableError::StaleReference),
        }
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
            entry.offset,
            pending.value_length,
        )))
    }

    /// Releases an Update's read fence on abort or base mismatch.
    ///
    /// If `InstallReadFence` is still in flight, marks `restore_on_install` so
    /// `acknowledge_read_fence` emits `RestoreOld` once installed. If already
    /// `Installed`, clears the fence and invokes `restore_callback` under the
    /// object-shard lock.
    fn release_update_fence(
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        pending: PendingMutation,
        restore_callback: impl FnOnce(ResolveReadFence),
    ) {
        if pending.resolved_mode != ResolvedMode::Update || !pending.update_fence_required {
            return;
        }
        let slot_ref = pending
            .base_version
            .expect("Update mutation always has a base version");
        let Some(binding) = objects.objects.get_mut(object_id) else {
            return;
        };
        if binding.slot_ref != slot_ref {
            return;
        }
        match &mut binding.fence {
            Some(BindingFence::InstallingUpdate {
                mutation,
                restore_on_install,
            }) if *mutation == pending.id => {
                *restore_on_install = true;
            }
            Some(BindingFence::InstalledUpdate { mutation }) if *mutation == pending.id => {
                let owner = mutation.fence_owner();
                binding.fence = None;
                restore_callback(ResolveReadFence::new(
                    owner,
                    object_id.clone(),
                    slot_ref,
                    FenceResolution::RestoreOld,
                ));
            }
            _ => {}
        }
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
        source: CommitSource,
    ) -> Result<Option<CancelledReason>, SlotTableError> {
        let Some(entry) = objects
            .cancelled_writes
            .get(&slot_ref)
            .filter(|entry| entry.object_id == *object_id && entry.mutation_id == id)
        else {
            return Ok(None);
        };
        if entry.commit_parked && source == CommitSource::Request {
            return Err(SlotTableError::MutationContention);
        }
        let reason = entry.reason;
        let mut slots = self.slot_shards[self.slot_shard_index(slot_ref.slot_id())]
            .lock()
            .unwrap();
        Self::cancel_writer(&mut slots, slot_ref)?;
        objects.cancelled_writes.remove(&slot_ref);
        Ok(Some(reason))
    }

    fn reject_update_base(
        &self,
        objects: &mut ObjectShard<METADATA_CAPACITY>,
        object_id: &ObjectId,
        pending: PendingMutation,
        new_slot_ref: SlotRef,
        action_callback: impl FnOnce(CommitAction),
    ) -> Result<CommitOutcome, SlotTableError> {
        self.consume_writer(objects, object_id, new_slot_ref)?;
        Self::release_update_fence(objects, object_id, pending, |request| {
            action_callback(CommitAction::RestoreOldFence(request));
        });
        Ok(CommitOutcome::BaseVersionMismatch {
            releasable_slot: new_slot_ref,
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
        reason: CancelledReason,
    ) {
        if let Some(slot_ref) = slot_ref {
            objects.cancelled_writes.insert(
                slot_ref,
                CancelledWrite {
                    object_id: object_id.clone(),
                    mutation_id: pending.id,
                    reason,
                    commit_parked: pending.commit_parked,
                },
            );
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
    ) -> Result<(bool, AllocationAuthority, AllocationAuthority), SlotTableError> {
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
        let old_authority = old_entry.backing.authority();
        let new_authority = new_entry.backing.authority();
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
        Ok((old_release_ready, old_authority, new_authority))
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
        let old_entry = Self::reference_checked(old_entry, swap.old_slot_ref)?;
        if old_entry.state != ManagerSlotState::Readable
            || old_entry.object_id.as_ref() != Some(object_id)
        {
            return Err(SlotTableError::BaseVersionMismatch);
        }
        let new_entry = Self::reference_checked(new_entry, swap.new_slot_ref)?;
        if new_entry.state != ManagerSlotState::Writing
            || new_entry.object_id.as_ref() != Some(object_id)
            || swap.new_slot_ref.segment_ref() != swap.reserved_segment
            || new_entry.global_ref_count != 1
        {
            return Err(SlotTableError::SlotUnavailable);
        }
        if swap.value_length > new_entry.capacity {
            return Err(SlotTableError::ValueTooLarge);
        }
        Ok((old_entry, new_entry))
    }

    fn reference_checked(
        entry: Option<&mut SlotEntry>,
        slot_ref: SlotRef,
    ) -> Result<&mut SlotEntry, SlotTableError> {
        entry
            .filter(|entry| Self::matches_reference(entry, slot_ref))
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
        slots: &mut SlotShard,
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

    fn cancel_writer(slots: &mut SlotShard, slot_ref: SlotRef) -> Result<(), SlotTableError> {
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

    fn validated_entry(slots: &SlotShard, slot_ref: SlotRef) -> Result<&SlotEntry, SlotTableError> {
        let entry = slots
            .get(&slot_ref.slot_id())
            .ok_or(SlotTableError::StaleReference)?;
        if !Self::matches_reference(entry, slot_ref) {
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

    #[cfg(test)]
    pub(crate) fn retained_count(&self, object_id: &ObjectId) -> Option<usize> {
        self.object_shards[self.object_shard_index(object_id)]
            .lock()
            .unwrap()
            .retained_counts
            .get(object_id)
            .copied()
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
