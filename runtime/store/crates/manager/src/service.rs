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
use std::sync::Mutex;

use nixl_store_allocator::{
    AllocatorError, BuddyArena, BuddyLayout, GlobalAllocator, GlobalReservation,
    GlobalSegmentAllocator, SlotArena, SlotClass, SlotClassLayout,
};
use nixl_store_types::internal::{
    AbortPutError, AbortPutRequest, AbortPutResponse, AcquireSeqNum, AllocationAuthority,
    ClearRequest, ClearResponse, ClearRpcError, CommitError, CommitRequest, CommitResponse,
    CompletionNotif, IdentifierLimits, InstallReadFence, LocalSlotProposal, ObjectId, PeerId,
    Placement, PutRequestKind, ReadFenceInstalled, ReadFenceResolved, RegisterError,
    RegisterRequest, RegisterResponse, RpcSessionId, SegmentInfo, SegmentRef, SizeClassId,
    SizeQueryRequest, SizeQueryResponse, SizeQueryRpcError, SlotIndex, SlotRef,
    StableMetadataQueryRequest, StableMetadataQueryResponse, StableMetadataQueryRpcError,
    StartGetError, StartGetRequest, StartGetResponse, StartPutError, StartPutRequest,
    StartPutResponse, WriteFailed,
};
use nixl_store_types::manager_rpc::PROTOCOL_VERSION;
use thiserror::Error;
use tracing::{debug, error, trace, warn};

use crate::catalog::{CatalogError, ClientCatalog};
use crate::clear_handler::{ClearHandler, DrainKind, DrainStarted, ReadyRelease};
use crate::outbound::ManagerOutbound;
use crate::placement::{PlacementCandidate, PlacementPolicy};
use crate::rpc::{ActivationError, ClientMessageHandler, RequestContext};
use crate::slot_table::{
    BindingClearOutcome, ClearAction, ClearOutcome, CommitAction, CommitOutcome, CommitSource,
    FailedReadFence, MutationId, ReadFenceAck, ReadFenceAction, ResolvedMode, ResolvedSlot,
    SlotTable, SlotTableError,
};

const DEFAULT_METADATA_CAPACITY: usize = 128;

/// Manager business settings, separate from TCP transport configuration.
#[derive(Clone, Copy, Debug)]
pub struct ManagerConfig {
    /// Number of object-table shards. Must be nonzero.
    pub object_shards: usize,
    /// Number of slot-table shards. Must be nonzero.
    pub slot_shards: usize,
    /// Number of peer-index shards. Must be nonzero.
    pub peer_shards: usize,
    /// Maximum pending, current, and draining generations per key. Must be nonzero.
    pub retained_generation_limit: usize,
    /// Maximum total Global slots across all segments of one peer, counting every
    /// possible buddy block. Buddy bookkeeping costs about 2 bits per slot, size
    /// classes 8 bytes. Zero allows no Global slots.
    pub max_global_slots_per_peer: u64,
    /// How Manager-owned segments are divided into slots.
    pub global_slot_layout: GlobalSlotLayout,
    /// Ordering of eligible Global placement candidates.
    pub placement_policy: PlacementPolicy,
    /// Maximum key and namespace lengths accepted by business request decoding.
    pub identifier_limits: IdentifierLimits,
}

impl Default for ManagerConfig {
    fn default() -> Self {
        Self {
            object_shards: 16,
            slot_shards: 16,
            peer_shards: 16,
            retained_generation_limit: 2,
            max_global_slots_per_peer: 1 << 20,
            global_slot_layout: GlobalSlotLayout::Buddy,
            placement_policy: PlacementPolicy::LocalFirst,
            identifier_limits: IdentifierLimits::new(4096, 1024),
        }
    }
}

/// How a Manager-owned segment is divided into power-of-two slots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GlobalSlotLayout {
    /// Size classes with an equal share of the segment each.
    SizeClasses,
    /// Buddy blocks, split and merged as values are stored and released.
    Buddy,
}

/// Validated Update `Commit` requests waiting for their old Local read fence
/// to install. Its mutex is a leaf lock ordered behind `SlotTable`'s object
/// shards (`object_shard -> ParkedCommits`).
#[derive(Default)]
struct ParkedCommits {
    entries: Mutex<HashMap<MutationId, (RequestContext, CommitRequest)>>,
}

impl ParkedCommits {
    /// Records a parked Update `Commit` under `SlotTable`'s object-shard lock.
    fn insert(&self, mutation: MutationId, context: RequestContext, request: CommitRequest) {
        let previous = self
            .entries
            .lock()
            .unwrap()
            .insert(mutation, (context, request));
        debug_assert!(previous.is_none(), "a mutation has one parked commit");
    }

    /// Removes and returns the parked Update `Commit` for `mutation`, if any.
    fn take(&self, mutation: MutationId) -> Option<(RequestContext, CommitRequest)> {
        self.entries.lock().unwrap().remove(&mutation)
    }
}

/// Control-plane entry: coordinates Catalog, Slot Table, Clear Handler, and allocators.
pub(crate) struct ManagerService<const METADATA_CAPACITY: usize> {
    catalog: ClientCatalog,
    slot_table: SlotTable<METADATA_CAPACITY>,
    clear_handler: ClearHandler,
    parked_commits: ParkedCommits,
    allocator: GlobalAllocator,
    failed_global_releases: Mutex<FailedGlobalReleases>,
    placement: PlacementPolicy,
    max_global_slots_per_peer: u64,
    global_slot_layout: GlobalSlotLayout,
}

/// Handles for unavailable capacity whose physical release failed. Drop the
/// mutex guard before entering the slot table or the allocator.
#[derive(Default)]
struct FailedGlobalReleases {
    reservations: Vec<GlobalReservation>,
    capacity_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub(crate) enum ManagerError {
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    SlotTable(#[from] SlotTableError),
    #[error(transparent)]
    Allocator(#[from] AllocatorError),
    #[error("no eligible global segment has capacity")]
    InsufficientCapacity,
    #[error("a coordinated rollback failed")]
    RollbackFailed,
    #[error("a Manager-owned segment is too small for a slot of its largest size class")]
    SegmentTooSmall,
    #[error("too many Global slots for one peer (limit {limit})")]
    TooManyGlobalSlots { limit: u64 },
    #[error("a Local slot proposal does not name a slot in one of the writer's segments")]
    InvalidLocalProposal,
}

impl<const METADATA_CAPACITY: usize> ManagerService<METADATA_CAPACITY> {
    /// Protects an uncertain Global write before acknowledging it. AbortPut
    /// cancels the mutation separately; it cannot reclaim quarantined memory.
    pub(crate) fn handle_write_failed(
        &self,
        context: RequestContext,
        request: WriteFailed,
    ) -> Result<(), ManagerError> {
        let slot_ref = request.slot_ref();
        let (segment_ref, object_id) = self.slot_table.slot_identity(slot_ref)?;
        let newly_quarantined =
            self.catalog
                .with_active_segment(segment_ref, slot_ref.pool_epoch(), |_| {
                    self.slot_table
                        .write_failed(
                            &object_id,
                            context.peer_id(),
                            context.session_id(),
                            slot_ref,
                        )
                        .map_err(ManagerError::from)
                })?;
        if newly_quarantined {
            error!(
                peer_id = context.peer_id().get(),
                rpc_session = context.session_id().get(),
                request_seq = context.request_seq().get(),
                ?slot_ref,
                ?segment_ref,
                write_failure = ?request.reason(),
                "failed Global write quarantined; capacity remains unavailable"
            );
        } else {
            debug!(
                ?object_id,
                ?slot_ref,
                ?segment_ref,
                write_failure = ?request.reason(),
                "Global write was already quarantined"
            );
        }
        Ok(())
    }

    pub(crate) fn new(
        catalog: ClientCatalog,
        slot_table: SlotTable<METADATA_CAPACITY>,
        allocator: GlobalAllocator,
        placement: PlacementPolicy,
        max_global_slots_per_peer: u64,
        global_slot_layout: GlobalSlotLayout,
    ) -> Self {
        Self {
            catalog,
            slot_table,
            clear_handler: ClearHandler::default(),
            parked_commits: ParkedCommits::default(),
            allocator,
            failed_global_releases: Mutex::default(),
            placement,
            max_global_slots_per_peer,
            global_slot_layout,
        }
    }

    #[cfg(test)]
    /// Exposes the SlotTable for unit tests provisioning Local bindings directly.
    pub(crate) fn slot_table(&self) -> &SlotTable<METADATA_CAPACITY> {
        &self.slot_table
    }
}

impl ManagerService<DEFAULT_METADATA_CAPACITY> {
    pub(crate) fn from_config(config: ManagerConfig) -> Result<Self, SlotTableError> {
        Ok(Self::new(
            ClientCatalog::new(),
            SlotTable::new(
                config.object_shards,
                config.slot_shards,
                config.peer_shards,
                config.retained_generation_limit,
            )?,
            GlobalAllocator::new(),
            config.placement_policy,
            config.max_global_slots_per_peer,
            config.global_slot_layout,
        ))
    }
}

impl<const METADATA_CAPACITY: usize> ClientMessageHandler for ManagerService<METADATA_CAPACITY> {
    fn handle_start_put(
        &self,
        context: RequestContext,
        request: StartPutRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> StartPutResponse {
        trace!(
            object_id = ?request.object_id(),
            value_length = request.value_length(),
            request_kind = ?request.request_kind(),
            "handling StartPut"
        );
        if request.request_kind() == PutRequestKind::Upsert {
            let response = self.start_upsert(context, &request, emit);
            trace!(
                object_id = ?request.object_id(),
                ?response,
                "StartPut Upsert answered"
            );
            return response;
        }
        if request.value_length() == 0 {
            debug!(
                object_id = ?request.object_id(),
                "StartPut rejected an invalid value size"
            );
            return StartPutResponse::Rejected {
                error: StartPutError::InvalidValueSize,
            };
        }
        let mutation_id = MutationId::new(
            context.peer_id(),
            context.session_id(),
            context.request_seq(),
        );
        if let Some(proposal) = request.local_proposal() {
            let admitted =
                self.with_local_proposal(context.peer_id(), &request, proposal, |slot| {
                    self.slot_table.begin_put_with_slot(
                        request.object_id().clone(),
                        mutation_id,
                        slot,
                        request.value_length(),
                    )
                });
            match admitted.map_err(Self::start_put_error) {
                Ok(_) => {
                    trace!(
                        object_id = ?request.object_id(),
                        "StartPut accepted Local proposal"
                    );
                    return StartPutResponse::Put {
                        placement: Placement::LocalAccepted {
                            buffer: proposal.buffer(),
                        },
                    };
                }
                // A Global placement would be refused for the same key.
                Err(
                    error @ (StartPutError::KeyAlreadyBound
                    | StartPutError::MutationContention
                    | StartPutError::RetainedGenerationLimit),
                ) => return StartPutResponse::Rejected { error },
                Err(error) => debug!(
                    object_id = ?request.object_id(),
                    ?error,
                    "StartPut refused Local proposal; placing it Global"
                ),
            }
        }
        let candidates = self
            .catalog
            .eligible_global_segments(None, request.value_length());
        if candidates.is_empty() {
            debug!(
                object_id = ?request.object_id(),
                "StartPut found no eligible Global segment"
            );
            return StartPutResponse::Rejected {
                error: StartPutError::NoEligibleSegment,
            };
        }
        let candidates = self
            .placement
            .order_global_candidates(context.peer_id(), candidates);
        match self.place_on_candidates(
            request.object_id(),
            request.value_length(),
            candidates,
            |candidate| {
                self.reserve_global_slot(
                    request.object_id(),
                    mutation_id,
                    candidate,
                    request.value_length(),
                )
            },
        ) {
            Ok(slot) => {
                trace!(
                    object_id = ?request.object_id(),
                    slot_ref = ?slot.slot_ref(),
                    "StartPut reserved a Global slot"
                );
                StartPutResponse::Put {
                    placement: Placement::Global {
                        buffer: slot.buffer_ref(request.value_length()),
                    },
                }
            }
            Err(error) => {
                debug!(
                    object_id = ?request.object_id(),
                    %error,
                    "StartPut rejected"
                );
                StartPutResponse::Rejected {
                    error: Self::start_put_error(error),
                }
            }
        }
    }

    fn handle_commit(
        &self,
        context: RequestContext,
        request: CommitRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        self.commit(context, request, CommitSource::Request, emit);
    }

    fn handle_abort_put(
        &self,
        context: RequestContext,
        request: AbortPutRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> AbortPutResponse {
        trace!(
            object_id = ?request.object_id(),
            slot_ref = ?request.slot_ref(),
            mutation_request_seq = request.mutation_request_seq().get(),
            "handling AbortPut"
        );
        let mutation_id = MutationId::new(
            context.peer_id(),
            context.session_id(),
            request.mutation_request_seq(),
        );
        let outcome = self.slot_table.abort_put(
            request.object_id(),
            mutation_id,
            request.slot_ref(),
            |request| emit(ManagerOutbound::ResolveReadFence(request)),
        );
        let (slot_ref, release_ready) = match outcome {
            Ok(
                ClearOutcome::ReservationCancelled {
                    slot_ref,
                    release_ready,
                }
                | ClearOutcome::UpdateAborted {
                    slot_ref,
                    release_ready,
                },
            ) => (slot_ref, release_ready),
            Ok(_) => unreachable!("abort_put returns only ReservationCancelled or UpdateAborted"),
            Err(error) => {
                let rejection = Self::abort_put_error(error);
                if rejection == AbortPutError::Internal {
                    error!(
                        peer_id = context.peer_id().get(),
                        rpc_session = context.session_id().get(),
                        request_seq = context.request_seq().get(),
                        object_id = ?request.object_id(),
                        slot_ref = ?request.slot_ref(),
                        mutation_request_seq = request.mutation_request_seq().get(),
                        %error,
                        "AbortPut could not cancel the mutation"
                    );
                } else {
                    debug!(
                        object_id = ?request.object_id(),
                        slot_ref = ?request.slot_ref(),
                        mutation_request_seq = request.mutation_request_seq().get(),
                        %error,
                        "AbortPut rejected"
                    );
                }
                return AbortPutResponse::Rejected { error: rejection };
            }
        };
        if let Some(slot_ref) = slot_ref.filter(|_| release_ready)
            && let Err(error) = self.release_writer_slot(slot_ref)
        {
            error!(
                peer_id = context.peer_id().get(),
                rpc_session = context.session_id().get(),
                request_seq = context.request_seq().get(),
                ?slot_ref,
                %error,
                "AbortPut could not release its slot"
            );
            // TODO: Track cleanup progress in bounded Manager-owned recovery
            // records and retry failed release coordination. Cancellation has
            // already completed: a repeated AbortPut may return NotFound without
            // releasing stranded capacity. Internal must not claim it was freed.
            return AbortPutResponse::Rejected {
                error: AbortPutError::Internal,
            };
        }
        debug!(
            object_id = ?request.object_id(),
            slot_ref = ?request.slot_ref(),
            mutation_request_seq = request.mutation_request_seq().get(),
            "AbortPut cancelled the mutation"
        );
        AbortPutResponse::Aborted
    }

    fn handle_start_get(
        &self,
        context: RequestContext,
        request: StartGetRequest,
    ) -> StartGetResponse {
        trace!(
            object_id = ?request.object_id(),
            acquire_seq_num = request.acquire_seq_num().get(),
            destination_capacity = request.destination_capacity(),
            "handling StartGet"
        );
        match self.slot_table.acquire(
            request.object_id(),
            context.peer_id(),
            request.acquire_seq_num(),
            request.destination_capacity(),
        ) {
            Ok(buffer) => {
                trace!(
                    object_id = ?request.object_id(),
                    slot_ref = ?buffer.slot_ref(),
                    "StartGet acquired object"
                );
                StartGetResponse::Acquired { buffer }
            }
            Err(error) => {
                trace!(
                    object_id = ?request.object_id(),
                    %error,
                    "StartGet rejected"
                );
                match error {
                    SlotTableError::BufferTooSmall { required_length } => {
                        StartGetResponse::BufferTooSmall { required_length }
                    }
                    _ => StartGetResponse::Rejected {
                        error: Self::start_get_error(error),
                    },
                }
            }
        }
    }

    fn handle_size_query(
        &self,
        _context: RequestContext,
        request: SizeQueryRequest,
    ) -> SizeQueryResponse {
        trace!(
            object_id = ?request.object_id(),
            "handling SizeQuery"
        );
        match self.slot_table.size_query(request.object_id()) {
            Ok(value_length) => {
                trace!(
                    object_id = ?request.object_id(),
                    value_length,
                    "SizeQuery resolved object"
                );
                SizeQueryResponse::Size { value_length }
            }
            Err(error) => {
                debug!(
                    object_id = ?request.object_id(),
                    %error,
                    "SizeQuery rejected"
                );
                SizeQueryResponse::Rejected {
                    error: Self::size_query_error(error),
                }
            }
        }
    }

    fn handle_stable_metadata_query(
        &self,
        _context: RequestContext,
        request: StableMetadataQueryRequest,
    ) -> StableMetadataQueryResponse {
        trace!(
            segment_ref = ?request.segment_ref(),
            "handling StableMetadataQuery"
        );
        match self.catalog.stable_metadata(request.segment_ref()) {
            Ok(metadata) => {
                trace!(
                    segment_ref = ?request.segment_ref(),
                    pool_epoch = metadata.pool_epoch().get(),
                    "StableMetadataQuery resolved segment"
                );
                StableMetadataQueryResponse::Metadata(metadata)
            }
            Err(error) => {
                debug!(
                    segment_ref = ?request.segment_ref(),
                    %error,
                    "StableMetadataQuery rejected"
                );
                StableMetadataQueryResponse::Rejected {
                    error: Self::stable_metadata_query_error(error),
                }
            }
        }
    }

    fn handle_completion(
        &self,
        notification: CompletionNotif,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        trace!(
            completion_count = notification.completions().len(),
            "handling GET completions"
        );
        for completion in notification.completions() {
            trace!(
                peer_id = completion.peer_id().get(),
                acquire_seq_num = completion.acquire_seq_num().get(),
                "completing GET"
            );
            let releasable = match self
                .slot_table
                .complete(completion.peer_id(), completion.acquire_seq_num())
            {
                Ok(releasable) => releasable,
                Err(error) => {
                    Self::report_dropped_completion(
                        completion.peer_id(),
                        completion.acquire_seq_num(),
                        error,
                    );
                    continue;
                }
            };
            if let Some(slot_ref) = releasable {
                debug!(
                    peer_id = completion.peer_id().get(),
                    acquire_seq_num = completion.acquire_seq_num().get(),
                    ?slot_ref,
                    "GET completion made draining slot releasable"
                );
                self.release_drained_slot(slot_ref, emit);
            }
        }
    }

    fn handle_clear(
        &self,
        context: RequestContext,
        request: ClearRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        self.clear(request.object_id(), context, emit);
    }

    fn handle_read_fence_installed(
        &self,
        _from_peer: PeerId,
        installed: ReadFenceInstalled,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        let object_id = installed.object_id();
        let slot_ref = installed.slot_ref();
        let mut drained = None;
        let ack = self.slot_table.acknowledge_read_fence(
            object_id,
            installed.fence_owner(),
            slot_ref,
            |action| match action {
                ReadFenceAction::Restore(request) => {
                    emit(ManagerOutbound::ResolveReadFence(request));
                }
                ReadFenceAction::Drain {
                    slot_ref,
                    resolve_owner,
                } => {
                    let kind = match resolve_owner {
                        None => DrainKind::LocalAlreadyRemoved,
                        Some(owner) => DrainKind::LocalRemove {
                            owner,
                            takeover_requester: None,
                        },
                    };
                    drained = self.clear_handler.begin_drain(
                        DrainStarted {
                            object_id,
                            slot_ref,
                            kind,
                        },
                        emit,
                    );
                }
                ReadFenceAction::FailClear => {
                    self.clear_handler
                        .fence_failed(slot_ref, ClearRpcError::Internal, emit);
                }
            },
        );
        match ack {
            Ok(ReadFenceAck::Cleared { release_ready }) => {
                self.finish_drain(slot_ref, drained, release_ready, emit);
            }
            Ok(ReadFenceAck::ClearFailed(error)) => {
                warn!(?object_id, ?slot_ref, %error, "fenced Local binding was not removed");
            }
            Ok(ReadFenceAck::Update {
                mutation,
                commit_parked,
            }) => {
                if commit_parked {
                    self.resume_parked_commit(mutation, emit);
                }
            }
            Ok(ReadFenceAck::Restored) => {}
            Err(error) => {
                debug!(
                    object_id = ?installed.object_id(),
                    fence_owner = ?installed.fence_owner(),
                    %error,
                    "ReadFenceInstalled did not match an active SlotTable fence"
                );
            }
        }
    }

    fn handle_read_fence_install_failed(
        &self,
        _from_peer: PeerId,
        fence: &InstallReadFence,
        error: ClearRpcError,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        match self.slot_table.fail_read_fence(
            fence.object_id(),
            fence.fence_owner(),
            fence.slot_ref(),
            || {
                self.clear_handler
                    .fence_failed(fence.slot_ref(), error, emit);
            },
        ) {
            Ok(FailedReadFence::Clear | FailedReadFence::AbortedUpdate) => {}
            Ok(FailedReadFence::LiveUpdate {
                mutation,
                commit_parked,
            }) => {
                debug!(
                    object_id = ?fence.object_id(),
                    fence_owner = ?fence.fence_owner(),
                    "live Update cancelled after read-fence install failed"
                );
                if commit_parked {
                    self.resume_parked_commit(mutation, emit);
                }
            }
            Err(slot_error) => {
                debug!(
                    object_id = ?fence.object_id(),
                    fence_owner = ?fence.fence_owner(),
                    %slot_error,
                    "failed InstallReadFence did not match an active SlotTable fence"
                );
            }
        }
    }

    fn handle_read_fence_resolved(
        &self,
        from_peer: PeerId,
        resolved: ReadFenceResolved,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        self.clear_handler
            .fence_resolved(from_peer, resolved.fence_owner(), emit);
    }

    fn handle_register(&self, session: RpcSessionId, request: RegisterRequest) -> RegisterResponse {
        trace!(
            rpc_session = session.get(),
            segment_count = request.segments().len(),
            "handling Register"
        );
        if request.protocol_version() != PROTOCOL_VERSION {
            warn!(
                rpc_session = session.get(),
                protocol_version = request.protocol_version().get(),
                supported_protocol_version = PROTOCOL_VERSION.get(),
                "registration rejected for an unsupported protocol version"
            );
            return RegisterResponse::Rejected {
                error: RegisterError::UnsupportedProtocolVersion,
            };
        }
        match self.register(&request) {
            Ok(peer_id) => {
                debug!(
                    rpc_session = session.get(),
                    peer_id = peer_id.get(),
                    segment_count = request.segments().len(),
                    "peer registered provisionally"
                );
                RegisterResponse::Registered { peer_id, session }
            }
            Err(error) => {
                error!(rpc_session = session.get(), %error, "provisional registration failed");
                RegisterResponse::Rejected {
                    error: RegisterError::RegistrationFailed,
                }
            }
        }
    }

    fn activate_peer(&self, peer_id: PeerId) -> Result<(), ActivationError> {
        // Business logs the activation, with its RPC session.
        self.catalog
            .activate_peer(peer_id)
            .map_err(|error| match error {
                CatalogError::UnknownPeer => ActivationError::UnknownPeer,
                CatalogError::InvalidMembershipTransition => ActivationError::NotAwaitingActivation,
                _ => ActivationError::Rejected,
            })
    }

    fn abort_registration(&self, peer_id: PeerId) {
        self.rollback_registration(peer_id);
    }
}

#[cfg(test)]
impl<const METADATA_CAPACITY: usize> ManagerService<METADATA_CAPACITY> {
    fn handle_start_put(
        &self,
        context: RequestContext,
        request: StartPutRequest,
    ) -> StartPutResponse {
        ClientMessageHandler::handle_start_put(self, context, request, &mut |_| {})
    }

    fn handle_commit(&self, context: RequestContext, request: CommitRequest) -> CommitResponse {
        let mut response = None;
        ClientMessageHandler::handle_commit(self, context, request, &mut |action| {
            if let ManagerOutbound::CommitResponse { response: r, .. } = action {
                response = Some(r);
            }
        });
        response.expect("synchronous commit must emit a response")
    }

    fn handle_abort_put(
        &self,
        context: RequestContext,
        request: AbortPutRequest,
    ) -> AbortPutResponse {
        ClientMessageHandler::handle_abort_put(self, context, request, &mut |_| {})
    }

    fn handle_completion(&self, notification: CompletionNotif) -> Vec<ManagerOutbound> {
        let mut actions = Vec::new();
        ClientMessageHandler::handle_completion(self, notification, &mut |a| actions.push(a));
        actions
    }

    fn handle_clear(&self, context: RequestContext, request: ClearRequest) -> Vec<ManagerOutbound> {
        let mut actions = Vec::new();
        ClientMessageHandler::handle_clear(self, context, request, &mut |a| actions.push(a));
        actions
    }
}

impl<const METADATA_CAPACITY: usize> ManagerService<METADATA_CAPACITY> {
    /// Admits a peer provisionally: sets up its slot-table indexes, builds the
    /// allocators of its Manager-owned segments, and activates all segments.
    /// The peer stays out of placement until `activate_peer`.
    fn register(&self, request: &RegisterRequest) -> Result<PeerId, ManagerError> {
        // The catalog validates the request, including Local capacity reports
        // and the allocation constraints the size classes are built from.
        let peer_id = self.catalog.register(request)?;
        let set_up = || -> Result<(), ManagerError> {
            self.slot_table.register_peer(peer_id)?;
            let mut slots_used = 0;
            for segment in request
                .segments()
                .iter()
                .filter(|segment| segment.allocation_authority() == AllocationAuthority::Manager)
            {
                let limit = self.max_global_slots_per_peer;
                let (allocator, total) = match self.global_slot_layout {
                    GlobalSlotLayout::SizeClasses => global_slot_arena(segment, slots_used, limit)
                        .map(|(arena, total)| {
                            (
                                GlobalSegmentAllocator::new(arena, segment.pool_epoch()),
                                total,
                            )
                        })?,
                    GlobalSlotLayout::Buddy => {
                        buddy_slot_arena(segment, slots_used, limit).map(|(arena, total)| {
                            (
                                GlobalSegmentAllocator::new(arena, segment.pool_epoch()),
                                total,
                            )
                        })?
                    }
                };
                slots_used = total;
                self.allocator
                    .register_segment(SegmentRef::new(peer_id, segment.segment_id()), allocator)?;
            }
            for segment in request.segments() {
                self.catalog
                    .activate_segment(peer_id, segment.segment_id())?;
            }
            Ok(())
        };
        if let Err(error) = set_up() {
            self.rollback_registration(peer_id);
            return Err(error);
        }
        Ok(peer_id)
    }

    /// Discards a provisional peer. The catalog goes first, so nothing can
    /// target the peer while its allocators and slot-table indexes are removed.
    /// A peer that is no longer provisional is left untouched.
    fn rollback_registration(&self, peer_id: PeerId) {
        let segment_ids = match self.catalog.abort_registration(peer_id) {
            Ok(segment_ids) => segment_ids,
            Err(error) => {
                warn!(peer_id = peer_id.get(), %error, "registration could not be rolled back");
                return;
            }
        };
        // A failed registration may not have reached every step, so missing
        // state is expected here.
        let mut all_segments_removed = true;
        for segment_id in segment_ids {
            if segment_id.allocation_authority() == AllocationAuthority::Manager {
                let segment_ref = SegmentRef::new(peer_id, segment_id);
                match self.allocator.unregister_segment(segment_ref) {
                    Ok(()) | Err(AllocatorError::InvalidSegment) => {}
                    Err(error) => {
                        all_segments_removed = false;
                        warn!(?segment_ref, %error, "Global allocator could not be removed");
                    }
                }
            }
        }
        if all_segments_removed {
            self.allocator.forget_retired_peer(peer_id);
        }
        if let Err(error) = self.slot_table.abort_registration(peer_id) {
            warn!(peer_id = peer_id.get(), %error, "peer indexes could not be removed");
        }
        debug!(peer_id = peer_id.get(), "registration rolled back");
    }

    /// Admits an Upsert, then resolves its placement.
    fn start_upsert(
        &self,
        context: RequestContext,
        request: &StartPutRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> StartPutResponse {
        if request.value_length() == 0 {
            return StartPutResponse::Rejected {
                error: StartPutError::InvalidValueSize,
            };
        }
        let mutation_id = MutationId::new(
            context.peer_id(),
            context.session_id(),
            context.request_seq(),
        );
        let admission = match self.slot_table.begin_upsert(
            request.object_id().clone(),
            mutation_id,
            request.value_length(),
            |fence| emit(ManagerOutbound::InstallReadFence(fence)),
        ) {
            Ok(admission) => admission,
            Err(error) => {
                return StartPutResponse::Rejected {
                    error: Self::start_put_error(error.into()),
                };
            }
        };
        if admission.replayed {
            error!(
                peer_id = context.peer_id().get(),
                rpc_session = context.session_id().get(),
                request_seq = context.request_seq().get(),
                object_id = ?request.object_id(),
                "a repeated StartPut reached the handler"
            );
            return StartPutResponse::Rejected {
                error: StartPutError::Internal,
            };
        }
        let mut reject = |error| StartPutResponse::Rejected {
            error: match self.rollback_upsert_start(request.object_id(), mutation_id, emit) {
                Ok(()) => error,
                Err(_) => StartPutError::Internal,
            },
        };
        // A refused proposal leaves the admission waiting for a Global slot.
        if let Some(proposal) = request.local_proposal() {
            match self.with_local_proposal(context.peer_id(), request, proposal, |slot| {
                self.slot_table
                    .install_local_writing_slot(request.object_id(), mutation_id, slot)
            }) {
                Ok(_) => {
                    return Self::upsert_response(
                        Placement::LocalAccepted {
                            buffer: proposal.buffer(),
                        },
                        admission.resolved_mode,
                        admission.base_version,
                    );
                }
                // A concurrent Clear or read-fence failure already removed our
                // admission, so Global placement cannot succeed either.
                Err(
                    error @ ManagerError::SlotTable(
                        SlotTableError::PutNotFound | SlotTableError::MutationIdMismatch,
                    ),
                ) => {
                    debug!(
                        object_id = ?request.object_id(),
                        ?error,
                        "Upsert admission ended before Local placement"
                    );
                    return StartPutResponse::Rejected {
                        error: Self::start_put_error(error),
                    };
                }
                Err(error) => debug!(
                    object_id = ?request.object_id(),
                    ?error,
                    "Upsert refused Local proposal; placing it Global"
                ),
            }
        }

        let candidates = self.placement.order_global_candidates(
            context.peer_id(),
            self.catalog
                .eligible_global_segments(None, request.value_length()),
        );
        if candidates.is_empty() {
            return reject(StartPutError::NoEligibleSegment);
        }
        // A failed attempt frees only its allocation, so the admission stays
        // valid for the next candidate.
        let placed = self.place_on_candidates(
            request.object_id(),
            request.value_length(),
            candidates,
            |candidate| {
                self.allocate_and_install(
                    request.object_id(),
                    mutation_id,
                    candidate,
                    request.value_length(),
                    |allocation| {
                        allocation.map_or(Ok(()), |reservation| {
                            self.release_global_reservation(reservation)
                                .map_err(|_| ManagerError::RollbackFailed)
                        })
                    },
                )
            },
        );
        match placed {
            Ok(slot) => Self::upsert_response(
                Placement::Global {
                    buffer: slot.buffer_ref(request.value_length()),
                },
                admission.resolved_mode,
                admission.base_version,
            ),
            Err(error) => reject(Self::start_put_error(error)),
        }
    }

    /// Checks a writer's Local slot proposal against the writer's registered
    /// segment and runs `admit` on the slot it names, while the catalog keeps
    /// the segment registered. The checks are that the slot belongs to the
    /// writer, its segment is active at the proposed pool epoch and admits
    /// the value, and the slot is aligned and inside the segment. SlotTable
    /// checks the generation.
    fn with_local_proposal<T>(
        &self,
        writer: PeerId,
        request: &StartPutRequest,
        proposal: LocalSlotProposal,
        admit: impl FnOnce(ResolvedSlot) -> Result<T, SlotTableError>,
    ) -> Result<T, ManagerError> {
        let buffer = proposal.buffer();
        let slot_ref = buffer.slot_ref();
        if slot_ref.slot_id().peer_id() != writer {
            return Err(ManagerError::InvalidLocalProposal);
        }
        let segment_ref = slot_ref.segment_ref();
        self.catalog.with_validated_local_allocation(
            segment_ref,
            slot_ref.pool_epoch(),
            request.value_length(),
            |segment| {
                // TODO: Check the exact offset and capacity of the slot index
                // once Local segments have a fixed buddy layout.
                let alignment = segment.allocation_constraints().alignment_bytes();
                let inside = buffer
                    .offset()
                    .checked_add(buffer.length())
                    .is_some_and(|end| end <= segment.total_capacity());
                if !inside || !buffer.offset().is_multiple_of(alignment) {
                    return Err(ManagerError::InvalidLocalProposal);
                }
                let slot = ResolvedSlot::new(slot_ref, buffer.offset(), buffer.length());
                admit(slot).map_err(ManagerError::from)
            },
        )
    }

    /// Builds the response for the Put or Update branch chosen at admission.
    fn upsert_response(
        placement: Placement,
        resolved_mode: ResolvedMode,
        base_version: Option<SlotRef>,
    ) -> StartPutResponse {
        match (resolved_mode, base_version) {
            (ResolvedMode::Put, None) => StartPutResponse::Put { placement },
            (ResolvedMode::Update, Some(base_version)) => StartPutResponse::Update {
                placement,
                base_version,
            },
            _ => unreachable!("Upsert admission mode and base version must agree"),
        }
    }

    /// Removes a failed slotless Upsert admission idempotently.
    fn rollback_upsert_start(
        &self,
        object_id: &ObjectId,
        mutation_id: MutationId,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> Result<(), ManagerError> {
        let outcome = self
            .slot_table
            .abort_put(object_id, mutation_id, None, |request| {
                emit(ManagerOutbound::ResolveReadFence(request))
            });
        match outcome {
            Ok(ClearOutcome::ReservationCancelled { slot_ref: None, .. })
            | Ok(ClearOutcome::UpdateAborted { slot_ref: None, .. })
            | Err(SlotTableError::PutNotFound | SlotTableError::MutationIdMismatch) => Ok(()),
            outcome => {
                warn!(
                    ?object_id,
                    ?mutation_id,
                    ?outcome,
                    "coordinated Upsert rollback failed"
                );
                Err(ManagerError::RollbackFailed)
            }
        }
    }

    fn clear(
        &self,
        object_id: &ObjectId,
        context: RequestContext,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        let mut drained = None;
        let outcome = self
            .slot_table
            .clear(object_id, context.into(), |action| match action {
                ClearAction::Drain {
                    slot_ref,
                    authority,
                    resolve_owner,
                } => {
                    let kind = match resolve_owner {
                        None => {
                            debug_assert_eq!(authority, AllocationAuthority::Manager);
                            DrainKind::Global
                        }
                        Some(owner) => DrainKind::LocalRemove {
                            owner,
                            takeover_requester: Some(context),
                        },
                    };
                    drained = self.clear_handler.begin_drain(
                        DrainStarted {
                            object_id,
                            slot_ref,
                            kind,
                        },
                        emit,
                    );
                }
                ClearAction::InstallFence(fence) => {
                    self.clear_handler
                        .begin_fence(fence.slot_ref(), context, Some(fence), emit);
                }
                ClearAction::TakeOverFence { slot_ref } => {
                    self.clear_handler
                        .begin_fence(slot_ref, context, None, emit);
                }
            });
        let outcome = match outcome {
            Ok(outcome) => {
                trace!(?object_id, ?outcome, "CLEAR completed");
                outcome
            }
            Err(error) => {
                debug!(
                    ?object_id,
                    %error,
                    "CLEAR rejected"
                );
                emit(ManagerOutbound::ClearResponse {
                    context,
                    response: ClearResponse::Rejected {
                        error: Self::clear_error(error),
                    },
                });
                return;
            }
        };
        let completed_now = match outcome {
            ClearOutcome::ReservationCancelled { .. } | ClearOutcome::UpdateAborted { .. } => true,
            ClearOutcome::BindingInvalidated {
                resolve_fence_owner,
                ..
            }
            | ClearOutcome::UpdateCancelled {
                binding:
                    BindingClearOutcome::BindingInvalidated {
                        resolve_fence_owner,
                        ..
                    },
                ..
            } => resolve_fence_owner.is_none(),
            // Local clears waiting on a fence install or resolution are
            // answered by ClearHandler when the fence finishes.
            ClearOutcome::FenceRequired { .. }
            | ClearOutcome::FenceTakenOver { .. }
            | ClearOutcome::UpdateCancelled {
                binding:
                    BindingClearOutcome::FenceRequired { .. }
                    | BindingClearOutcome::FenceTakenOver { .. },
                ..
            } => false,
        };
        if completed_now {
            emit(ManagerOutbound::ClearResponse {
                context,
                response: ClearResponse::Completed,
            });
        }

        if let ClearOutcome::UpdateCancelled {
            mutation,
            commit_parked: true,
            ..
        } = outcome
        {
            self.resume_parked_commit(mutation, emit);
        }

        // Release any already-drained slot after invalidation has been emitted.
        // Release failures never withhold an earned response.
        if let Some((slot_ref, release_ready)) = Self::invalidated_binding(&outcome) {
            self.finish_drain(slot_ref, drained, release_ready, emit);
        }
    }

    /// Executes a client (`CommitSource::Request`) or resumed
    /// (`CommitSource::Parked`) `Commit` against `SlotTable` and dispatches its
    /// outbound work.
    fn commit(
        &self,
        context: RequestContext,
        request: CommitRequest,
        source: CommitSource,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        trace!(
            object_id = ?request.object_id(),
            slot_ref = ?request.slot_ref(),
            base_version = ?request.base_version(),
            ?source,
            "handling Commit"
        );
        let mutation_id = MutationId::new(
            context.peer_id(),
            context.session_id(),
            request.mutation_request_seq(),
        );
        let mut emitted_response = false;
        let mut update_drain: Option<(SlotRef, Option<ReadyRelease>, bool)> = None;
        let outcome = self.slot_table.commit_mutation(
            request.object_id(),
            mutation_id,
            request.slot_ref(),
            request.base_version(),
            None,
            source,
            |event| match event {
                CommitAction::LocalPublish(publish) => {
                    emit(ManagerOutbound::CommitResponse {
                        context,
                        response: CommitResponse::Committed {
                            publish: Some(publish),
                        },
                    });
                    emitted_response = true;
                }
                CommitAction::UpdateVisibility {
                    publish,
                    old_slot_ref,
                    old_authority,
                    old_fence_owner,
                    old_release_ready,
                } => {
                    let new_local_slot = publish.as_ref().map(|p| p.slot_ref());
                    emit(ManagerOutbound::CommitResponse {
                        context,
                        response: CommitResponse::Committed { publish },
                    });
                    let kind = match old_fence_owner {
                        None => {
                            debug_assert_eq!(old_authority, AllocationAuthority::Manager);
                            DrainKind::Global
                        }
                        Some(owner) => match new_local_slot {
                            Some(new_slot)
                                if new_slot.slot_id().peer_id()
                                    == old_slot_ref.slot_id().peer_id() =>
                            {
                                DrainKind::LocalReplace { owner, new_slot }
                            }
                            _ => DrainKind::LocalRemove {
                                owner,
                                takeover_requester: None,
                            },
                        },
                    };
                    let ready = self.clear_handler.begin_drain(
                        DrainStarted {
                            object_id: request.object_id(),
                            slot_ref: old_slot_ref,
                            kind,
                        },
                        emit,
                    );
                    update_drain = Some((old_slot_ref, ready, old_release_ready));
                    emitted_response = true;
                }
                CommitAction::RestoreOldFence(resolve) => {
                    emit(ManagerOutbound::ResolveReadFence(resolve));
                }
                CommitAction::FencePending => {
                    // Waiting ends when the fence reply arrives, a Clear
                    // cancels the Update, or the owner disconnects and is
                    // declared failed.
                    self.parked_commits
                        .insert(mutation_id, context, request.clone());
                }
            },
        );
        match outcome {
            Ok(CommitOutcome::Committed { slot_ref, .. }) => {
                trace!(
                    object_id = ?request.object_id(),
                    ?slot_ref,
                    local = emitted_response,
                    "Commit published object"
                );
                if !emitted_response {
                    emit(ManagerOutbound::CommitResponse {
                        context,
                        response: CommitResponse::Committed { publish: None },
                    });
                }
            }
            Ok(CommitOutcome::UpdateCommitted { slot_ref, .. }) => {
                let Some((old_slot_ref, ready, old_release_ready)) = update_drain else {
                    unreachable!("Update commit must enqueue visibility work");
                };
                self.finish_drain(old_slot_ref, ready, old_release_ready, emit);
                debug!(
                    object_id = ?request.object_id(),
                    ?slot_ref,
                    ?old_slot_ref,
                    "Commit published Update"
                );
            }
            Ok(CommitOutcome::FencePending) => {
                trace!(
                    object_id = ?request.object_id(),
                    slot_ref = ?request.slot_ref(),
                    "Commit parked awaiting Local read fence"
                );
            }
            Ok(CommitOutcome::Cancelled { releasable_slot }) => {
                self.finish_uncommitted_slot(
                    context,
                    releasable_slot,
                    CommitResponse::Cancelled,
                    "cancelled Commit could not release its slot",
                    emit,
                );
                debug!(?releasable_slot, "Commit acknowledged cancellation");
            }
            Ok(CommitOutcome::FenceFailed { releasable_slot }) => {
                self.finish_uncommitted_slot(
                    context,
                    releasable_slot,
                    CommitResponse::Rejected {
                        error: CommitError::Internal,
                    },
                    "fence-failed Commit could not release its slot",
                    emit,
                );
                debug!(?releasable_slot, "Commit rejected after read-fence failure");
            }
            Ok(CommitOutcome::BaseVersionMismatch { releasable_slot }) => {
                self.finish_uncommitted_slot(
                    context,
                    releasable_slot,
                    CommitResponse::Rejected {
                        error: CommitError::BaseVersionMismatch,
                    },
                    "rejected Upsert could not release its new slot",
                    emit,
                );
                trace!(?releasable_slot, "Commit rejected a base version mismatch");
            }
            Err(error) => {
                debug!(
                    object_id = ?request.object_id(),
                    slot_ref = ?request.slot_ref(),
                    %error,
                    "Commit rejected"
                );
                emit(ManagerOutbound::CommitResponse {
                    context,
                    response: CommitResponse::Rejected {
                        error: Self::commit_error(error),
                    },
                });
            }
        }
    }

    /// Resumes a parked Update `Commit` after its read fence installed, failed,
    /// or was cancelled by `Clear`.
    fn resume_parked_commit(&self, mutation: MutationId, emit: &mut dyn FnMut(ManagerOutbound)) {
        if let Some((context, request)) = self.parked_commits.take(mutation) {
            self.commit(context, request, CommitSource::Parked, emit);
        }
    }

    /// Releases an uncommitted writer slot before emitting its `CommitResponse`
    /// so a Local writer cannot reuse the slot ahead of Manager bookkeeping.
    fn finish_uncommitted_slot(
        &self,
        context: RequestContext,
        slot_ref: SlotRef,
        response: CommitResponse,
        failure_message: &'static str,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        if let Err(error) = self.release_writer_slot(slot_ref) {
            error!(
                peer_id = context.peer_id().get(),
                rpc_session = context.session_id().get(),
                request_seq = context.request_seq().get(),
                ?slot_ref,
                %error,
                "{failure_message}"
            );
        }
        emit(ManagerOutbound::CommitResponse { context, response });
    }

    /// Returns the removed slot and immediate drain status when `outcome`
    /// invalidated a published binding.
    fn invalidated_binding(outcome: &ClearOutcome) -> Option<(SlotRef, bool)> {
        match outcome {
            ClearOutcome::BindingInvalidated {
                slot_ref,
                release_ready,
                ..
            }
            | ClearOutcome::UpdateCancelled {
                binding:
                    BindingClearOutcome::BindingInvalidated {
                        slot_ref,
                        release_ready,
                        ..
                    },
                ..
            } => Some((*slot_ref, *release_ready)),
            _ => None,
        }
    }

    /// Releases a binding whose readers already drained — either before
    /// `begin_drain` ran (`drained`) or with zero readers at invalidation
    /// (`release_ready`).
    fn finish_drain(
        &self,
        slot_ref: SlotRef,
        drained: Option<ReadyRelease>,
        release_ready: bool,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        if let Some(release) = drained {
            self.release_action(release, emit);
        } else if release_ready {
            self.release_drained_slot(slot_ref, emit);
        }
    }

    /// Releases a draining slot once the Clear Handler reports its Manager
    /// references gone.
    fn release_drained_slot(&self, slot_ref: SlotRef, emit: &mut dyn FnMut(ManagerOutbound)) {
        if let Some(release) = self.clear_handler.manager_references_drained(slot_ref) {
            self.release_action(release, emit);
        }
    }

    /// Releases a drained slot: a Global slot returns to its allocator, and a
    /// Local slot emits `AuthorizeLocalRelease` for its owner. Logs a failure
    /// rather than withholding outbound work already earned by the clear.
    fn release_action(&self, release: ReadyRelease, emit: &mut dyn FnMut(ManagerOutbound)) {
        match release.authority {
            AllocationAuthority::Manager => {
                if let Err(error) = self.finish_global_release(release.slot_ref) {
                    error!(
                        slot_ref = ?release.slot_ref,
                        authority = ?release.authority,
                        %error,
                        "a drained slot could not be released"
                    );
                }
            }
            AllocationAuthority::NsClient => {
                match self.slot_table.authorize_local_release(release.slot_ref) {
                    Ok(authorization) => {
                        emit(ManagerOutbound::AuthorizeLocalRelease(authorization))
                    }
                    Err(error) => error!(
                        slot_ref = ?release.slot_ref,
                        authority = ?release.authority,
                        %error,
                        "a drained slot could not be released"
                    ),
                }
            }
        }
    }

    /// Releases the slot of a write that ended without publishing: aborted,
    /// cancelled by Clear, or rejected at commit. A Local writer frees its own
    /// slot on the answer it receives, so the Manager only drops its
    /// bookkeeping and authorizes nothing.
    fn release_writer_slot(&self, slot_ref: SlotRef) -> Result<(), ManagerError> {
        match slot_ref.segment_ref().segment_id().allocation_authority() {
            AllocationAuthority::Manager => self.finish_global_release(slot_ref),
            AllocationAuthority::NsClient => {
                self.slot_table.authorize_local_release(slot_ref)?;
                Ok(())
            }
        }
    }

    fn finish_global_release(&self, slot_ref: SlotRef) -> Result<(), ManagerError> {
        self.slot_table
            .finalize_global_release(slot_ref, |reservation| {
                self.release_global_reservation(reservation)
                    .map_err(ManagerError::from)
            })?;
        Ok(())
    }

    fn release_global_reservation(
        &self,
        reservation: GlobalReservation,
    ) -> Result<(), AllocatorError> {
        self.allocator
            .release_reservation(reservation)
            .map_err(|(error, reservation)| {
                let segment_ref = reservation.segment_ref();
                let pool_epoch = reservation.pool_epoch();
                let serial = reservation.serial();
                let capacity_bytes = reservation.capacity();
                // The allocator has dropped its locks before we park the handle.
                let (held_reservations, held_capacity_bytes) = {
                    let mut failed = self.failed_global_releases.lock().unwrap();
                    failed.reservations.push(reservation);
                    failed.capacity_bytes = failed.capacity_bytes.saturating_add(capacity_bytes);
                    (failed.reservations.len(), failed.capacity_bytes)
                };
                warn!(
                    ?segment_ref,
                    ?pool_epoch,
                    ?serial,
                    capacity_bytes,
                    held_reservations,
                    held_capacity_bytes,
                    %error,
                    "Global allocator release failed; the held reservation blocks segment unregistration"
                );
                error
            })
    }

    /// Tries the candidates in order and returns the first slot `attempt`
    /// places. A candidate that became unavailable or full is skipped, any
    /// other outcome is final.
    fn place_on_candidates(
        &self,
        object_id: &ObjectId,
        value_length: u64,
        candidates: Vec<PlacementCandidate>,
        mut attempt: impl FnMut(PlacementCandidate) -> Result<ResolvedSlot, ManagerError>,
    ) -> Result<ResolvedSlot, ManagerError> {
        for candidate in candidates {
            trace!(
                ?object_id,
                ?candidate,
                value_length,
                "trying PUT placement candidate"
            );
            match self
                .catalog
                .with_validated_global_placement(candidate, value_length, |_| attempt(candidate))
            {
                Ok(slot) => return Ok(slot),
                Err(ManagerError::Allocator(AllocatorError::SerialExhausted)) => continue,
                Err(ManagerError::Allocator(AllocatorError::InsufficientCapacity))
                | Err(ManagerError::Catalog(CatalogError::SegmentUnavailable)) => {
                    debug!(
                        ?object_id,
                        ?candidate,
                        "PUT placement candidate became unavailable"
                    );
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        Err(ManagerError::InsufficientCapacity)
    }

    fn start_put_error(error: ManagerError) -> StartPutError {
        match error {
            ManagerError::SlotTable(SlotTableError::KeyAlreadyBound) => {
                StartPutError::KeyAlreadyBound
            }
            ManagerError::SlotTable(SlotTableError::MutationContention) => {
                StartPutError::MutationContention
            }
            ManagerError::SlotTable(SlotTableError::RetainedGenerationLimit) => {
                StartPutError::RetainedGenerationLimit
            }
            ManagerError::SlotTable(SlotTableError::ValueTooLarge)
            | ManagerError::Catalog(CatalogError::InvalidObjectLength)
            | ManagerError::Allocator(
                AllocatorError::InvalidSize | AllocatorError::ValueTooLarge,
            ) => StartPutError::InvalidValueSize,
            ManagerError::InsufficientCapacity
            | ManagerError::Allocator(AllocatorError::InsufficientCapacity) => {
                StartPutError::InsufficientCapacity
            }
            _ => StartPutError::Internal,
        }
    }

    fn commit_error(error: SlotTableError) -> CommitError {
        match error {
            SlotTableError::PutNotFound
            | SlotTableError::MutationIdMismatch
            | SlotTableError::SlotUnavailable
            | SlotTableError::StaleReference => CommitError::StaleReference,
            SlotTableError::BaseVersionMismatch => CommitError::BaseVersionMismatch,
            _ => CommitError::Internal,
        }
    }

    fn abort_put_error(error: SlotTableError) -> AbortPutError {
        match error {
            SlotTableError::PutNotFound
            | SlotTableError::MutationIdMismatch
            | SlotTableError::StaleReference => AbortPutError::NotFound,
            SlotTableError::UnknownPeer | SlotTableError::PeerDetached => {
                AbortPutError::SessionExpired
            }
            _ => AbortPutError::Internal,
        }
    }

    fn start_get_error(error: SlotTableError) -> StartGetError {
        match error {
            SlotTableError::NotReadable => StartGetError::MissingKey,
            SlotTableError::StaleReference => StartGetError::StaleReference,
            _ => StartGetError::Internal,
        }
    }

    /// A departed reader's references are reconciled by dead-peer cleanup, so
    /// dropping its record is expected. Every other failure means the Manager
    /// held a record it could not act on, leaving a reference outstanding.
    fn report_dropped_completion(
        peer_id: PeerId,
        acquire_seq_num: AcquireSeqNum,
        error: SlotTableError,
    ) {
        match error {
            SlotTableError::UnknownPeer | SlotTableError::PeerDetached => warn!(
                peer_id = peer_id.get(),
                acquire_seq_num = acquire_seq_num.get(),
                %error,
                "dropped a GET completion for a departed reader"
            ),
            _ => error!(
                peer_id = peer_id.get(),
                acquire_seq_num = acquire_seq_num.get(),
                %error,
                "dropped an unusable GET completion, which may strand a reference"
            ),
        }
    }

    /// `UnknownPeer` and `PeerDetached` reach here only for the slot owner, so
    /// they are not the requester's session expiring and fall through to
    /// `Internal`.
    fn clear_error(error: SlotTableError) -> ClearRpcError {
        match error {
            SlotTableError::NotReadable => ClearRpcError::MissingKey,
            _ => ClearRpcError::Internal,
        }
    }

    fn size_query_error(error: SlotTableError) -> SizeQueryRpcError {
        match error {
            SlotTableError::NotReadable => SizeQueryRpcError::MissingKey,
            _ => SizeQueryRpcError::Internal,
        }
    }

    fn stable_metadata_query_error(error: CatalogError) -> StableMetadataQueryRpcError {
        match error {
            CatalogError::UnknownPeer | CatalogError::UnknownSegment => {
                StableMetadataQueryRpcError::UnknownSegment
            }
            _ => StableMetadataQueryRpcError::Internal,
        }
    }

    fn reserve_global_slot(
        &self,
        object_id: &ObjectId,
        mutation_id: MutationId,
        candidate: crate::placement::PlacementCandidate,
        value_length: u64,
    ) -> Result<ResolvedSlot, ManagerError> {
        self.slot_table.begin_put(
            object_id.clone(),
            mutation_id,
            candidate.segment_ref(),
            value_length,
        )?;
        self.allocate_and_install(
            object_id,
            mutation_id,
            candidate,
            value_length,
            |allocation| self.rollback_reservation(object_id, mutation_id, allocation),
        )
    }

    /// Allocates one Global slot and installs it as the writer of the
    /// object's pending mutation. On failure, `rollback` is called with the
    /// allocation made so far, if any, and must undo it before the error is
    /// returned; a failed rollback replaces the original error.
    fn allocate_and_install(
        &self,
        object_id: &ObjectId,
        mutation_id: MutationId,
        candidate: PlacementCandidate,
        value_length: u64,
        rollback: impl FnOnce(Option<GlobalReservation>) -> Result<(), ManagerError>,
    ) -> Result<ResolvedSlot, ManagerError> {
        let reservation = match self
            .allocator
            .reserve(candidate.segment_ref(), value_length)
        {
            Ok(reservation) => reservation,
            Err(error) => {
                rollback(None)?;
                return Err(error.into());
            }
        };
        if reservation.pool_epoch() != candidate.pool_epoch() {
            rollback(Some(reservation))?;
            return Err(CatalogError::InvalidPoolEpoch.into());
        }

        match self
            .slot_table
            .install_global_reservation(object_id, mutation_id, reservation)
        {
            Ok(slot) => Ok(slot),
            Err((error, reservation)) => {
                rollback(Some(reservation))?;
                Err(error.into())
            }
        }
    }

    fn rollback_reservation(
        &self,
        object_id: &ObjectId,
        mutation_id: MutationId,
        reservation: Option<GlobalReservation>,
    ) -> Result<(), ManagerError> {
        let allocation_result = reservation
            .map(|reservation| self.release_global_reservation(reservation))
            .transpose();
        let slot_result = self
            .slot_table
            .abort_put(object_id, mutation_id, None, |_| {
                unreachable!("Put reservation never installs a read fence")
            });
        let slot_rolled_back = matches!(slot_result, Ok(_) | Err(SlotTableError::PutNotFound));
        if allocation_result.is_err() || !slot_rolled_back {
            warn!(
                peer_id = mutation_id.peer_id().get(),
                rpc_session = mutation_id.session_id().get(),
                request_seq = mutation_id.request_seq().get(),
                ?object_id,
                ?allocation_result,
                ?slot_result,
                "coordinated PUT rollback failed"
            );
            return Err(ManagerError::RollbackFailed);
        }
        debug!(?object_id, ?mutation_id, "rolled back PUT reservation");
        Ok(())
    }
}

/// Builds a Global fixed-size arena with segment-private indices. Returns
/// the running peer total for the registration budget.
///
/// Slot sizes are the powers of two from the smallest that holds the minimum
/// object to the smallest that holds the maximum one, and each size class gets
/// an equal share of the capacity. When a share cannot hold one slot of the
/// largest size, the smallest classes are left out. The slot limit includes
/// earlier segments of the same peer.
fn global_slot_arena(
    segment: &SegmentInfo,
    slots_used: u64,
    max_global_slots_per_peer: u64,
) -> Result<(SlotArena, u64), ManagerError> {
    let capacity = segment.total_capacity_bytes();
    let (mut smallest, largest) = slot_size_range(segment)?;
    let mut class_count = largest.ilog2() - smallest.ilog2() + 1;
    while capacity / u64::from(class_count) < largest {
        if class_count == 1 {
            return Err(ManagerError::SegmentTooSmall);
        }
        smallest *= 2;
        class_count -= 1;
    }
    // A multiple of the largest slot size, so every class starts aligned to
    // its own slot size.
    let share = (capacity / u64::from(class_count)) & !(largest - 1);
    let mut total = slots_used;
    let mut classes = Vec::with_capacity(class_count as usize);
    for class in 0..class_count {
        let slot_size = smallest << class;
        let slot_count = share / slot_size;
        let end = checked_slot_total(total, slot_count, max_global_slots_per_peer)?;
        // Each slot needs one usize in the class's free list.
        let free_list_bytes = slot_count.checked_mul(std::mem::size_of::<usize>() as u64);
        if free_list_bytes.is_none_or(|bytes| bytes > isize::MAX as u64) {
            return Err(AllocatorError::InvalidLayout.into());
        }
        let layout = SlotClassLayout::try_new(
            SlotIndex::new(total - slots_used),
            slot_count,
            slot_size,
            u64::from(class) * share,
            slot_size,
            capacity,
        )?;
        classes.push(SlotClass::new(SizeClassId::new(class + 1), layout));
        total = end;
    }
    Ok((SlotArena::try_new(segment.region_id(), classes)?, total))
}

/// Builds a Global buddy arena with segment-private indices and returns the
/// running peer total for the registration budget.
fn buddy_slot_arena(
    segment: &SegmentInfo,
    slots_used: u64,
    max_global_slots_per_peer: u64,
) -> Result<(BuddyArena, u64), ManagerError> {
    let (smallest, largest) = slot_size_range(segment)?;
    if segment.total_capacity_bytes() < largest {
        return Err(ManagerError::SegmentTooSmall);
    }
    let layout = BuddyLayout::try_new(segment.total_capacity_bytes(), smallest, largest)?;
    let end = checked_slot_total(slots_used, layout.slot_count(), max_global_slots_per_peer)?;
    let arena = BuddyArena::try_new(segment.region_id(), SlotIndex::new(0), layout)?;
    Ok((arena, end))
}

/// Returns the smallest and largest power-of-two slot sizes of a segment.
fn slot_size_range(segment: &SegmentInfo) -> Result<(u64, u64), ManagerError> {
    let constraints = segment.allocation_constraints();
    let alignment = constraints.alignment_bytes();
    let (Some(smallest), Some(largest)) = (
        constraints
            .minimum_object_size_bytes()
            .max(alignment)
            .checked_next_power_of_two(),
        constraints
            .maximum_object_size_bytes()
            .max(alignment)
            .checked_next_power_of_two(),
    ) else {
        return Err(AllocatorError::InvalidLayout.into());
    };
    Ok((smallest, largest))
}

fn checked_slot_total(used: u64, slots: u64, limit: u64) -> Result<u64, ManagerError> {
    used.checked_add(slots)
        .filter(|&total| total <= limit)
        .ok_or(ManagerError::TooManyGlobalSlots { limit })
}

#[cfg(test)]
mod tests;
