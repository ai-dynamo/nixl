// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Manager TCP transport and synchronous business-handler contracts.

use nixl_store_types::internal::{
    AbortPutRequest, AbortPutResponse, ClearRequest, CommitRequest, CommitResponse,
    CompletionNotif, PeerId, RegisterRequest, RegisterResponse as DomainRegisterResponse,
    RequestSeq, RpcSessionId, SizeQueryRequest, SizeQueryResponse, StableMetadataQueryRequest,
    StableMetadataQueryResponse, StartGetRequest, StartGetResponse, StartPutRequest,
    StartPutResponse,
};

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
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestContext {
    peer_id: PeerId,
    session_id: RpcSessionId,
    request_seq: RequestSeq,
}

impl RequestContext {
    pub const fn new(peer_id: PeerId, session_id: RpcSessionId, request_seq: RequestSeq) -> Self {
        Self {
            peer_id,
            session_id,
            request_seq,
        }
    }

    pub const fn peer_id(self) -> PeerId {
        self.peer_id
    }

    pub const fn session_id(self) -> RpcSessionId {
        self.session_id
    }

    pub const fn request_seq(self) -> RequestSeq {
        self.request_seq
    }
}

/// Synchronous business handlers for the future TCP queue adapter.
///
/// The transport delivers wire messages through queues. The adapter must convert
/// them to domain types, invoke these handlers, and route returned actions.
/// Registration is provisional until the TCP binding is usable; activation and
/// rollback remain part of business integration.
pub trait ClientMessageHandler: Send + Sync + 'static {
    type Outbound;

    fn handle_start_put(
        &self,
        context: RequestContext,
        request: StartPutRequest,
    ) -> StartPutResponse;

    fn handle_commit(&self, context: RequestContext, request: CommitRequest) -> CommitResponse;

    /// Cancels the mutation named by the request's original StartPut sequence.
    /// The context sequence identifies this AbortPut request and its response.
    fn handle_abort_put(
        &self,
        context: RequestContext,
        request: AbortPutRequest,
    ) -> AbortPutResponse;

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
    fn handle_completion(&self, notification: CompletionNotif) -> Vec<Self::Outbound>;

    /// Every clear answers its requester, rejections included.
    fn handle_clear(&self, context: RequestContext, request: ClearRequest) -> Vec<Self::Outbound>;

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
