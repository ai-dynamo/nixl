// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Manager TCP transport and synchronous business-handler contracts.

use nixl_store_types::internal::{
    AbortPutRequest, AbortPutResponse, ClearRequest, ClearRpcError, CommitRequest, CompletionNotif,
    FenceOwner, InstallReadFence, PeerId, ReadFenceInstalled, ReadFenceResolved, RegisterRequest,
    RegisterResponse as DomainRegisterResponse, RequestSeq, RpcSessionId, SizeQueryRequest,
    SizeQueryResponse, StableMetadataQueryRequest, StableMetadataQueryResponse, StartGetRequest,
    StartGetResponse, StartPutRequest, StartPutResponse,
};

use crate::outbound::ManagerOutbound;

pub mod tcp;

/// Why a provisionally admitted peer could not become active.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ActivationError {
    #[error("peer is unknown")]
    UnknownPeer,
    #[error("peer is not awaiting activation")]
    NotAwaitingActivation,
    #[error("peer could not be activated")]
    Rejected,
}

/// Peer, session, and sequence identifying one incoming RPC request.
/// Each request has its own sequence. A Commit or AbortPut request names
/// the original StartPut separately through `mutation_request_seq`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RequestContext {
    peer_id: PeerId,
    session_id: RpcSessionId,
    request_seq: RequestSeq,
}

impl RequestContext {
    /// Creates a request context for `(peer_id, session_id, request_seq)`.
    pub const fn new(peer_id: PeerId, session_id: RpcSessionId, request_seq: RequestSeq) -> Self {
        Self {
            peer_id,
            session_id,
            request_seq,
        }
    }

    /// Returns the authenticated peer that sent the request.
    pub const fn peer_id(self) -> PeerId {
        self.peer_id
    }

    /// Returns the RPC session on which the request arrived.
    pub const fn session_id(self) -> RpcSessionId {
        self.session_id
    }

    /// Returns the request sequence number on `session_id`.
    pub const fn request_seq(self) -> RequestSeq {
        self.request_seq
    }
}

impl From<RequestContext> for FenceOwner {
    fn from(context: RequestContext) -> Self {
        Self::new(context.peer_id, context.session_id, context.request_seq)
    }
}

/// Synchronous business handlers for the TCP queue adapter.
///
/// Handlers that produce Local outbound work emit [`ManagerOutbound`] events
/// through `emit` while still holding their `SlotTable` / `ClearHandler` locks
/// so downstream delivery preserves linearization order.
///
/// `emit` must be non-blocking and must not re-enter `ClientMessageHandler` or
/// acquire `SlotTable`, `ClearHandler`, or transport locks; doing so can
/// deadlock or invert lock ordering.
pub(crate) trait ClientMessageHandler: Send + Sync + 'static {
    /// Places a Put or Upsert, emitting any `InstallReadFence` under the shard lock.
    fn handle_start_put(
        &self,
        context: RequestContext,
        request: StartPutRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> StartPutResponse;

    /// Commits a mutation, emitting `CommitResponse` (immediately or later after
    /// a fence completes) followed by any drain / release work in causal order.
    fn handle_commit(
        &self,
        context: RequestContext,
        request: CommitRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    );

    /// Cancels the mutation named by the request's original StartPut sequence.
    /// The context sequence identifies this AbortPut request and its response.
    fn handle_abort_put(
        &self,
        context: RequestContext,
        request: AbortPutRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> AbortPutResponse;

    /// Resolves a readable object and records a reader reference.
    fn handle_start_get(
        &self,
        context: RequestContext,
        request: StartGetRequest,
    ) -> StartGetResponse;

    /// Reports the value length of a visible object without acquiring a
    /// reference. The result is a hint: the key may be cleared or replaced
    /// before a later GET, which validates against the length it acquires.
    /// The requester's liveness is deliberately not checked (unlike
    /// `handle_start_get`), since nothing is recorded for the peer.
    fn handle_size_query(
        &self,
        context: RequestContext,
        request: SizeQueryRequest,
    ) -> SizeQueryResponse;

    /// Reports the NIXL descriptor and transport metadata a peer registered for
    /// one of its segments, together with the segment's current pool epoch.
    /// Readers use them to reach a slot returned by `StartPut` or `StartGet`,
    /// and query again when the slot's epoch differs. Nothing is recorded for
    /// the requester.
    fn handle_stable_metadata_query(
        &self,
        context: RequestContext,
        request: StableMetadataQueryRequest,
    ) -> StableMetadataQueryResponse;

    /// Completions are reported in coalesced batches, so an invalid or stale
    /// record is logged and dropped without discarding valid records or
    /// outbound work already earned by the batch.
    fn handle_completion(
        &self,
        notification: CompletionNotif,
        emit: &mut dyn FnMut(ManagerOutbound),
    );

    /// Clears a key or pending mutation, emitting `ClearResponse` or `InstallReadFence`.
    fn handle_clear(
        &self,
        context: RequestContext,
        request: ClearRequest,
        emit: &mut dyn FnMut(ManagerOutbound),
    );

    /// Processes a slot owner's acknowledgement that a read fence is installed.
    #[allow(dead_code)]
    fn handle_read_fence_installed(
        &self,
        _from_peer: PeerId,
        _installed: ReadFenceInstalled,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
    }

    /// Handles failure to install a read fence on the slot owner.
    #[allow(dead_code)]
    fn handle_read_fence_install_failed(
        &self,
        _from_peer: PeerId,
        _fence: &InstallReadFence,
        _error: ClearRpcError,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
    }

    /// Processes a slot owner's acknowledgement that a read fence is resolved.
    #[allow(dead_code)]
    fn handle_read_fence_resolved(
        &self,
        _from_peer: PeerId,
        _resolved: ReadFenceResolved,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
    }

    /// Provisionally registers a peer and its segments before TCP activation.
    fn handle_register(
        &self,
        session: RpcSessionId,
        request: RegisterRequest,
    ) -> DomainRegisterResponse;

    /// Completes provisional admission after the TCP transport publishes the
    /// live binding and reports its Registered lifecycle event.
    fn activate_peer(&self, peer_id: PeerId) -> Result<(), ActivationError>;

    /// Discards a peer that never reached [`Self::activate_peer`].
    fn abort_registration(&self, peer_id: PeerId);
}
