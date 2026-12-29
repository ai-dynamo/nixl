// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Business adapter for the Manager connection. Operations reserve reusable RPC
//! credits before admission. Responses return credit before reaching the shard.
//! TODO: Recovery is deliberately disabled: losing a registered connection stops
//! this adapter. Restart the deployment; do not re-register its live memory pools.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

use nixl_store_types::api::IdentifierLimits;
use nixl_store_types::internal::{
    AbortPutError, AbortPutRequest, AbortPutResponse, AcquireSeqNum, AllocationAuthority,
    CommitResponse, CompletionKind, CompletionRecord, FenceResolution, LocalSlotProposal, ObjectId,
    PeerId, Placement, ReadFenceInstalled, ReadFenceResolved, RequestSeq, RpcSessionId,
    SlotBufferRef, SlotRef, StartPutResponse, WriteFailed,
};
use nixl_store_types::manager_rpc::{self as convert, wire};
use prost::Message as _;
use tokio::sync::watch;

use crate::LocalSlots;
use crate::orchestration::{
    CompletionCredit, EnqueueError, InstallFenceResponder, ManagerPort, ManagerReplyRoute,
    ManagerRequest, ManagerReservation, ManagerResponse, PendingCompletion, ResolveFenceResponder,
    Router,
};
use crate::rpc::{self, CompletionSubmission, RequestCredit, Rpc, RpcClient, RpcConfig, RpcError};

type Credits = Mutex<Vec<RequestCredit>>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ManagerBinding {
    pub peer_id: PeerId,
    pub session_id: RpcSessionId,
}

#[derive(Debug, thiserror::Error)]
pub enum ManagerConnectionError {
    #[error(transparent)]
    Config(#[from] rpc::RpcConfigError),
    #[error(transparent)]
    Rpc(#[from] rpc::RpcLifecycleError),
    #[error("Manager adapter stopped: {0}")]
    Stopped(String),
    #[error("Manager session router is already attached")]
    RouterAlreadyAttached,
}

#[derive(Debug)]
enum PendingKind {
    StartPut {
        object_id: ObjectId,
        /// The Local slot proposed with the request, if any.
        proposal: Option<SlotBufferRef>,
    },
    Commit {
        object_id: ObjectId,
        slot_ref: SlotRef,
        is_local: bool,
        expected_local_value_length: Option<u64>,
    },
    AbortPut,
    StartGet {
        acquire_seq_num: AcquireSeqNum,
    },
    Metadata,
    Clear,
    SizeQuery,
    WriteFailed,
    /// Holds the cleanup credits for all GETs in the frame until acknowledgement.
    Completion {
        _credit: CompletionCredit,
        appended: Vec<AppendedCompletion>,
    },
    CleanupAbort,
    CleanupCompletion,
}

/// Each appended record keeps its own reserved credit and its original owner.
#[derive(Debug)]
struct AppendedCompletion {
    owner: Weak<Credits>,
    rpc_credit: RequestCredit,
    _credit: CompletionCredit,
}

enum SubmissionPayload {
    Request(wire::message::Payload),
    Completion(wire::CompletionRecord),
}

#[derive(Debug)]
struct Pending {
    owner: Weak<Credits>,
    reply_to: Option<ManagerReplyRoute>,
    kind: PendingKind,
}

#[derive(Debug, Default)]
struct State {
    binding: Option<ManagerBinding>,
    max_send_frame_bytes: usize,
    router: Option<Arc<Router>>,
    local_slots: Option<Arc<LocalSlots>>,
    // Bounded by the RPC instance's request-credit budget.
    pending: HashMap<(RpcSessionId, RequestSeq), Pending>,
    last_completion: Option<RequestSeq>,
    failure: Option<String>,
    stopping: bool,
}

#[derive(Debug)]
struct Shared {
    rpc: RpcClient,
    limits: IdentifierLimits,
    operation_frame_bounds: OperationFrameBounds,
    max_frame_bytes: usize,
    state: Mutex<State>,
    ready: Condvar,
    registered: watch::Sender<Option<ManagerBinding>>,
    failure: watch::Sender<Option<String>>,
}

impl rpc::InboundHandler for Shared {
    fn request(&self, message: rpc::IncomingMessage) {
        let state = self.lock();
        if state.stopping || state.failure.is_some() {
            drop(state);
            return;
        }
        let Some(binding) = state.binding else {
            drop(state);
            self.fail("incoming Manager request session mismatch");
            return;
        };
        if binding.session_id != incoming_request_id(&message).session_id() {
            drop(state);
            self.fail("incoming Manager request session mismatch");
            return;
        }
        let (Some(router), Some(local_slots)) = (&state.router, &state.local_slots) else {
            drop(state);
            reject_unattached(message);
            return;
        };
        match message {
            rpc::IncomingMessage::ReleaseAuthorization(req) => {
                let local_slots = Arc::clone(local_slots);
                drop(state);
                match convert::release_authorization_from_wire(req.payload, self.limits) {
                    Ok(auth) => {
                        local_slots.authorize_release(auth.slot_ref());
                        let _ = req.responder.respond(wire::GenericResponse {
                            code: wire::GenericResponseCode::Success as i32,
                            reason: String::new(),
                        });
                    }
                    Err(error) => {
                        self.fail(format!(
                            "invalid ReleaseAuthorization from Manager: {error}"
                        ));
                    }
                }
            }
            rpc::IncomingMessage::InstallReadFence(req) => {
                let router = Arc::clone(router);
                drop(state);
                match convert::install_read_fence_from_wire(req.payload, self.limits) {
                    Ok(fence) => {
                        router.install_read_fence(
                            binding.session_id,
                            fence,
                            Box::new(InstallFenceReply(req.responder)),
                        );
                    }
                    Err(error) => {
                        self.fail(format!("invalid InstallReadFence from Manager: {error}"));
                    }
                }
            }
            rpc::IncomingMessage::ResolveReadFence(req) => {
                let router = Arc::clone(router);
                drop(state);
                match convert::resolve_read_fence_from_wire(req.payload, self.limits) {
                    Ok(resolve) => {
                        if let FenceResolution::ReplaceWith(new_slot) = resolve.resolution()
                            && new_slot.slot_id().peer_id() != binding.peer_id
                        {
                            self.fail(
                                "invalid ResolveReadFence from Manager: replacement slot is not a Local slot of this peer",
                            );
                            return;
                        }
                        router.resolve_read_fence(
                            binding.session_id,
                            resolve,
                            Box::new(ResolveFenceReply(req.responder)),
                        );
                    }
                    Err(error) => {
                        self.fail(format!("invalid ResolveReadFence from Manager: {error}"));
                    }
                }
            }
        }
    }

    fn response(&self, response: rpc::IncomingResponse) {
        receive_response(self, response);
    }

    fn stopped(&self) {
        self.fail("Manager RPC worker stopped");
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("Manager adapter state poisoned")
    }

    fn fail(&self, reason: impl Into<String>) {
        let reason = reason.into();
        let (binding, router) = {
            // Worker-stop notification can run while a handler panic unwinds.
            // Recover this guard only to mark the adapter terminal.
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.stopping || state.failure.is_some() {
                return;
            }
            state.failure = Some(reason.clone());
            state.pending.clear();
            (state.binding, state.router.clone())
        };
        tracing::error!(
            peer_id = binding.map(|binding| binding.peer_id.get()),
            rpc_session = binding.map(|binding| binding.session_id.get()),
            %reason,
            "Manager connection failed; restart the deployment"
        );
        if let (Some(binding), Some(router)) = (binding, router) {
            // End business waits for replies that this connection can no longer
            // deliver. This does not authorize reclaiming old memory or peers.
            router.manager_session_changed(binding.session_id);
        }
        self.failure.send_replace(Some(reason));
        self.ready.notify_all();
        if let Some(binding) = binding {
            // Wakes I/O even when socket writes are blocked. RPC's stop policy
            // closes both incoming queues instead of starting a new session.
            let _ = self.rpc.disconnect(binding.session_id);
        }
    }

    fn check(state: &State, session: RpcSessionId) -> Result<(), EnqueueError> {
        if state.stopping || state.failure.is_some() {
            return Err(EnqueueError::Unavailable);
        }
        let binding = state.binding.ok_or(EnqueueError::Unavailable)?;
        if binding.session_id != session {
            return Err(EnqueueError::SessionMismatch);
        }
        Ok(())
    }

    fn submit(
        &self,
        session: RpcSessionId,
        credits: &Arc<Credits>,
        payload: SubmissionPayload,
        kind: PendingKind,
        reply_to: Option<&ManagerReplyRoute>,
    ) -> Result<RequestSeq, EnqueueError> {
        // The inbound handler takes this same lock after RPC validation. Record
        // the reply route and credit owner before it can look up the request.
        let mut state = self.lock();
        Self::check(&state, session)?;
        if state.router.is_none() {
            return Err(EnqueueError::InvalidRequest);
        }
        let credit = credits
            .lock()
            .expect("Manager reservation poisoned")
            .pop()
            .ok_or(EnqueueError::QueueFull)?;
        let result = match payload {
            SubmissionPayload::Request(payload) => {
                self.send(credit, payload).map(CompletionSubmission::Queued)
            }
            SubmissionPayload::Completion(record) => {
                self.rpc
                    .queue_completion_record(credit, record, state.last_completion)
            }
        };
        match result {
            Ok(CompletionSubmission::Queued(sequence)) => {
                state.last_completion =
                    matches!(kind, PendingKind::Completion { .. }).then_some(sequence);
                let old = state.pending.insert(
                    (session, sequence),
                    Pending {
                        owner: Arc::downgrade(credits),
                        reply_to: reply_to.cloned(),
                        kind,
                    },
                );
                debug_assert!(old.is_none());
                Ok(sequence)
            }
            Ok(CompletionSubmission::Appended { sequence, credit }) => {
                let PendingKind::Completion { _credit, .. } = kind else {
                    unreachable!("only a completion record can be appended");
                };
                let Some(Pending {
                    kind: PendingKind::Completion { appended, .. },
                    ..
                }) = state.pending.get_mut(&(session, sequence))
                else {
                    unreachable!("the queued completion has a pending entry");
                };
                appended.push(AppendedCompletion {
                    owner: Arc::downgrade(credits),
                    rpc_credit: credit,
                    _credit,
                });
                Ok(sequence)
            }
            Err(error) => {
                credits
                    .lock()
                    .expect("Manager reservation poisoned")
                    .push(error.credit);
                let error = match error.error {
                    RpcError::StaleSession { .. } => EnqueueError::SessionMismatch,
                    RpcError::NotConnected | RpcError::Stopped => EnqueueError::Unavailable,
                    _ => EnqueueError::InvalidRequest,
                };
                drop(state);
                self.fail(format!("reserved Manager request was rejected: {error}"));
                Err(error)
            }
        }
    }

    fn send(
        &self,
        credit: RequestCredit,
        payload: wire::message::Payload,
    ) -> Result<RequestSeq, rpc::SubmitError> {
        match payload {
            wire::message::Payload::StartPutRequest(request) => self.rpc.start_put(credit, request),
            wire::message::Payload::CommitRequest(request) => self.rpc.commit(credit, request),
            wire::message::Payload::AbortPutRequest(request) => self.rpc.abort_put(credit, request),
            wire::message::Payload::StartGetRequest(request) => self.rpc.start_get(credit, request),
            wire::message::Payload::StableMetadataQueryRequest(request) => {
                self.rpc.stable_metadata_query(credit, request)
            }
            wire::message::Payload::ClearRequest(request) => self.rpc.clear(credit, request),
            wire::message::Payload::SizeQueryRequest(request) => {
                self.rpc.size_query(credit, request)
            }
            wire::message::Payload::WriteFailed(request) => self.rpc.write_failed(credit, request),
            wire::message::Payload::Completion(request) => self.rpc.completion(credit, request),
            _ => unreachable!("adapter constructs only supported requests"),
        }
    }

    fn cleanup(&self, credit: RequestCredit, payload: wire::message::Payload, kind: PendingKind) {
        let mut state = self.lock();
        let session = credit.session_id();
        if Self::check(&state, session).is_err() {
            return;
        }
        match self.send(credit, payload) {
            Ok(sequence) => {
                let old = state.pending.insert(
                    (session, sequence),
                    Pending {
                        owner: Weak::new(),
                        reply_to: None,
                        kind,
                    },
                );
                debug_assert!(old.is_none());
            }
            Err(error) => {
                drop(state);
                self.fail(format!(
                    "late Manager response cleanup failed: {}",
                    error.error
                ));
            }
        }
    }
}

#[derive(Debug)]
struct OperationFrameBounds {
    put: usize,
    get: usize,
    get_follow_up: usize,
    clear: usize,
    size_query: usize,
}

impl OperationFrameBounds {
    fn new(limits: IdentifierLimits) -> Self {
        // In a 32-bit RPC frame, each of the two identifier fields needs at
        // most five bytes for its tag and five for its length. The existing
        // ObjectId and request payload length prefixes can each grow from one
        // byte to at most five.
        // See cached_operation_frame_bounds_cover_exact_sizes.
        const MAX_IDENTIFIER_OVERHEAD: usize = 2 * (5 + 5) + 2 * (5 - 1);
        let identifier_bytes = limits
            .maximum_key_length()
            .saturating_add(limits.maximum_namespace_length())
            .saturating_add(MAX_IDENTIFIER_OVERHEAD);
        let get_follow_up = get_follow_up_frame_size();
        // A saturated bound exceeds any negotiated limit, which must also
        // leave room for the four-byte TCP frame header.
        let bound = |kind| {
            operation_frame_size(wire::ObjectId::default(), kind, get_follow_up)
                .saturating_add(identifier_bytes)
        };
        Self {
            put: bound(CompletionKind::Upsert),
            get: bound(CompletionKind::Get),
            get_follow_up,
            clear: bound(CompletionKind::Clear),
            size_query: bound(CompletionKind::SizeQuery),
        }
    }

    fn for_kind(&self, kind: CompletionKind) -> usize {
        match kind {
            CompletionKind::Put | CompletionKind::Upsert => self.put,
            CompletionKind::Get => self.get,
            CompletionKind::Clear => self.clear,
            CompletionKind::SizeQuery => self.size_query,
        }
    }
}

fn full_width_frame_size(payload: wire::message::Payload) -> usize {
    wire::Message {
        session_id: u64::MAX,
        sequence: u64::MAX,
        payload: Some(payload),
    }
    .encoded_len()
}

fn get_follow_up_frame_size() -> usize {
    use wire::message::Payload as P;
    let metadata = full_width_frame_size(P::StableMetadataQueryRequest(
        wire::StableMetadataQueryRequest {
            peer_id: u64::MAX,
            segment_id: Some(wire::SegmentId {
                id: u64::MAX,
                allocation_authority: wire::AllocationAuthority::Manager as i32,
            }),
        },
    ));
    let completion = full_width_frame_size(P::Completion(wire::CompletionNotif {
        completions: vec![wire::CompletionRecord {
            peer_id: u64::MAX,
            acquire_seq_num: u64::MAX,
        }],
    }));
    metadata.max(completion)
}

fn operation_frame_size(
    object_id: wire::ObjectId,
    kind: CompletionKind,
    get_follow_up: usize,
) -> usize {
    use wire::message::Payload as P;
    // This bounds the largest request of the kind's flow, with every
    // number at full width to allow for sequence growth.
    let object_id = Some(object_id);
    match kind {
        // An Update Commit with two full slot references, or a StartPut
        // with a full Local proposal. A PUT's other requests are smaller.
        // The full-width Commit is currently the larger of the two; the
        // `max` keeps the bound correct if the proposal grows.
        CompletionKind::Put | CompletionKind::Upsert => {
            let slot = wire::SlotRef {
                peer_id: u64::MAX,
                pool_epoch: u64::MAX,
                segment_id: Some(wire::SegmentId {
                    id: (1 << 63) - 1,
                    allocation_authority: wire::AllocationAuthority::Nsclient as i32,
                }),
                allocation_serial: u64::MAX,
            };
            let commit = full_width_frame_size(P::CommitRequest(wire::CommitRequest {
                object_id: object_id.clone(),
                slot_ref: Some(slot),
                mutation_request_seq: u64::MAX,
                base_version: Some(slot),
            }));
            let start = full_width_frame_size(P::StartPutRequest(wire::StartPutRequest {
                object_id,
                value_length: u64::MAX,
                capacity_report: None,
                request_kind: wire::PutRequestKind::Upsert as i32,
                local_proposal: Some(Box::new(wire::SlotBufferRef {
                    slot_ref: Some(slot),
                    offset: u64::MAX,
                    length: u64::MAX,
                })),
            }));
            commit.max(start)
        }
        CompletionKind::Get => {
            let start = full_width_frame_size(P::StartGetRequest(wire::StartGetRequest {
                object_id,
                acquire_seq_num: u64::MAX,
                destination_capacity: u64::MAX,
            }));
            start.max(get_follow_up)
        }
        CompletionKind::Clear => {
            full_width_frame_size(P::ClearRequest(wire::ClearRequest { object_id }))
        }
        CompletionKind::SizeQuery => {
            full_width_frame_size(P::SizeQueryRequest(wire::SizeQueryRequest { object_id }))
        }
    }
}

/// Owns the unused part of one operation's reservation. Pending exchanges hold
/// weak references, so dropping the business owner releases unused credits at
/// once; submitted requests keep their own credit until response or shutdown.
#[derive(Debug)]
struct Reservation {
    shared: Arc<Shared>,
    session: RpcSessionId,
    credits: Arc<Credits>,
    local_put_value_length: Mutex<Option<u64>>,
}

impl ManagerReservation for Reservation {
    fn session_id(&self) -> RpcSessionId {
        self.session
    }

    fn validate_operation(
        &self,
        object: &ObjectId,
        kind: CompletionKind,
    ) -> Result<(), EnqueueError> {
        let maximum = {
            let state = self.shared.lock();
            Shared::check(&state, self.session)?;
            state.max_send_frame_bytes
        };
        let limits = self.shared.limits;
        let bounds = &self.shared.operation_frame_bounds;
        if bounds.for_kind(kind) <= maximum
            && object.key().as_bytes().len() <= limits.maximum_key_length()
            && object.namespace().as_bytes().len() <= limits.maximum_namespace_length()
        {
            return Ok(());
        }
        let size = operation_frame_size(
            convert::object_id_to_wire(object),
            kind,
            bounds.get_follow_up,
        );
        if size > maximum {
            return Err(EnqueueError::MessageTooLarge { size, maximum });
        }
        Ok(())
    }

    fn request(
        &self,
        request: ManagerRequest,
        reply_to: &ManagerReplyRoute,
    ) -> Result<RequestSeq, EnqueueError> {
        use wire::message::Payload as P;
        let (payload, kind) = match request {
            ManagerRequest::StartPut(request) => {
                if request.local_proposal().is_some() {
                    *self
                        .local_put_value_length
                        .lock()
                        .expect("Manager reservation poisoned") = Some(request.value_length());
                }
                (
                    P::StartPutRequest(convert::start_put_request_to_wire(&request)),
                    PendingKind::StartPut {
                        object_id: request.object_id().clone(),
                        proposal: request.local_proposal().map(LocalSlotProposal::buffer),
                    },
                )
            }
            ManagerRequest::Commit(request) => {
                let is_local = request
                    .slot_ref()
                    .segment_ref()
                    .segment_id()
                    .allocation_authority()
                    == AllocationAuthority::NsClient;
                let expected_local_value_length = if is_local {
                    *self
                        .local_put_value_length
                        .lock()
                        .expect("Manager reservation poisoned")
                } else {
                    None
                };
                (
                    P::CommitRequest(convert::commit_request_to_wire(&request)),
                    PendingKind::Commit {
                        object_id: request.object_id().clone(),
                        slot_ref: request.slot_ref(),
                        is_local,
                        expected_local_value_length,
                    },
                )
            }
            ManagerRequest::AbortPut(request) => (
                P::AbortPutRequest(convert::abort_put_request_to_wire(&request)),
                PendingKind::AbortPut,
            ),
            ManagerRequest::StartGet(request) => (
                P::StartGetRequest(convert::start_get_request_to_wire(&request)),
                PendingKind::StartGet {
                    acquire_seq_num: request.acquire_seq_num(),
                },
            ),
            ManagerRequest::StableMetadataQuery(request) => (
                P::StableMetadataQueryRequest(convert::stable_metadata_query_request_to_wire(
                    &request,
                )),
                PendingKind::Metadata,
            ),
            ManagerRequest::Clear(request) => (
                P::ClearRequest(convert::clear_request_to_wire(&request)),
                PendingKind::Clear,
            ),
            ManagerRequest::SizeQuery(request) => (
                P::SizeQueryRequest(convert::size_query_request_to_wire(&request)),
                PendingKind::SizeQuery,
            ),
        };
        self.shared.submit(
            self.session,
            &self.credits,
            SubmissionPayload::Request(payload),
            kind,
            Some(reply_to),
        )
    }

    fn write_failed(&self, failure: WriteFailed) -> Result<(), EnqueueError> {
        self.shared
            .submit(
                self.session,
                &self.credits,
                SubmissionPayload::Request(wire::message::Payload::WriteFailed(
                    convert::write_failed_to_wire(&failure),
                )),
                PendingKind::WriteFailed,
                None,
            )
            .map(|_| ())
    }

    fn completion(&self, completion: PendingCompletion) -> Result<(), EnqueueError> {
        let PendingCompletion { record, credit } = completion;
        self.shared
            .submit(
                self.session,
                &self.credits,
                SubmissionPayload::Completion(wire::CompletionRecord {
                    peer_id: record.peer_id().get(),
                    acquire_seq_num: record.acquire_seq_num().get(),
                }),
                PendingKind::Completion {
                    _credit: credit,
                    appended: Vec::new(),
                },
                None,
            )
            .map(|_| ())
    }
}

#[derive(Debug)]
struct Port {
    shared: Arc<Shared>,
}

impl ManagerPort for Port {
    fn reserve_credits(
        &self,
        session: RpcSessionId,
        count: usize,
    ) -> Result<Arc<dyn ManagerReservation>, EnqueueError> {
        let state = self.shared.lock();
        Shared::check(&state, session)?;
        let credits =
            self.shared
                .rpc
                .reserve_credits(session, count)
                .map_err(|error| match error {
                    RpcError::Overloaded => EnqueueError::QueueFull,
                    RpcError::StaleSession { .. } => EnqueueError::SessionMismatch,
                    RpcError::NotConnected | RpcError::Stopped => EnqueueError::Unavailable,
                    _ => EnqueueError::InvalidRequest,
                })?;
        Ok(Arc::new(Reservation {
            shared: self.shared.clone(),
            session,
            credits: Arc::new(Mutex::new(credits)),
            local_put_value_length: Mutex::new(None),
        }))
    }
}

/// The initial business connection. Attach the orchestrator's Router before
/// admitting operations so it can notify shards of a lost session. Keep this
/// connection alive until operations and cleanup have drained, then stop NIXL
/// and deregister memory.
#[derive(Debug)]
pub struct ManagerConnection {
    rpc: Rpc,
    shared: Arc<Shared>,
}

impl ManagerConnection {
    pub fn start(
        mut config: RpcConfig,
        registration: wire::RegisterRequest,
        limits: IdentifierLimits,
    ) -> Result<Self, ManagerConnectionError> {
        config.reconnect_after_registration = false;
        let max_frame_bytes = config.max_frame_bytes;
        let mut rpc = Rpc::new(config)?;
        let (failure, _) = watch::channel(None);
        let shared = Arc::new(Shared {
            rpc: rpc.client(),
            limits,
            operation_frame_bounds: OperationFrameBounds::new(limits),
            max_frame_bytes,
            state: Mutex::new(State::default()),
            ready: Condvar::new(),
            registered: watch::channel(None).0,
            failure,
        });
        rpc.start_with_handler(registration, Some(shared.clone()))?;
        Ok(Self { rpc, shared })
    }

    pub fn client(&self) -> Arc<dyn ManagerPort> {
        Arc::new(Port {
            shared: self.shared.clone(),
        })
    }

    /// Waits for initial registration. Initial handshake failures may retry;
    /// loss after successful registration permanently stops this connection.
    pub fn wait_registered(&self) -> Result<ManagerBinding, ManagerConnectionError> {
        let mut state = self.shared.lock();
        loop {
            if let Some(reason) = &state.failure {
                return Err(ManagerConnectionError::Stopped(reason.clone()));
            }
            if state.stopping {
                return Err(ManagerConnectionError::Stopped("shutdown requested".into()));
            }
            if let Some(binding) = state.binding {
                return Ok(binding);
            }
            state = self
                .shared
                .ready
                .wait(state)
                .expect("Manager adapter state poisoned");
        }
    }

    /// Waits for initial registration like [`Self::wait_registered`], without
    /// blocking the async runtime. Returns an error after failure or shutdown.
    pub async fn registered(&self) -> Result<ManagerBinding, ManagerConnectionError> {
        {
            let state = self.shared.lock();
            if let Some(reason) = &state.failure {
                return Err(ManagerConnectionError::Stopped(reason.clone()));
            }
            if state.stopping {
                return Err(ManagerConnectionError::Stopped("shutdown requested".into()));
            }
        }
        let mut registered = self.shared.registered.subscribe();
        let mut failure = self.failure();
        tokio::select! {
            biased;
            reason = failure.wait_for(Option::is_some) => Err(ManagerConnectionError::Stopped(
                reason.map_or_else(|_| "Manager failure observer closed".into(), |reason| {
                    reason.clone().unwrap_or_default()
                }),
            )),
            binding = registered.wait_for(Option::is_some) => match binding {
                Ok(binding) => Ok((*binding).expect("waited for a binding")),
                Err(_) => Err(ManagerConnectionError::Stopped(
                    "Manager registration observer closed".into(),
                )),
            },
        }
    }

    pub fn attach_router(
        &self,
        router: Arc<Router>,
        local_slots: Arc<LocalSlots>,
    ) -> Result<(), ManagerConnectionError> {
        let mut state = self.shared.lock();
        if state.stopping || state.failure.is_some() {
            return Err(ManagerConnectionError::Stopped(
                state
                    .failure
                    .clone()
                    .unwrap_or_else(|| "shutdown requested".into()),
            ));
        }
        if state.router.is_some() || state.local_slots.is_some() {
            return Err(ManagerConnectionError::RouterAlreadyAttached);
        }
        state.router = Some(router);
        state.local_slots = Some(local_slots);
        tracing::debug!("business router attached");
        Ok(())
    }

    /// A permanent failure requires stopping the integrated services and a
    /// coordinated deployment restart. It is not a request to reuse old pools.
    pub fn failure(&self) -> watch::Receiver<Option<String>> {
        self.shared.failure.subscribe()
    }

    pub fn shutdown(&mut self) -> Result<(), ManagerConnectionError> {
        let stopping = {
            let mut state = self.shared.lock();
            let pending = (!state.stopping).then(|| state.pending.len());
            state.stopping = true;
            state.pending.clear();
            pending
        };
        if let Some(pending) = stopping {
            tracing::debug!(pending, "Manager connection stopping");
        }
        self.shared.ready.notify_all();
        self.rpc.shutdown()?;
        Ok(())
    }
}

impl Drop for ManagerConnection {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            tracing::error!(%error, "Manager connection shutdown failed");
        }
    }
}

#[derive(Debug)]
struct InstallFenceReply(rpc::Responder<wire::ReadFenceInstalled>);

impl InstallFenceResponder for InstallFenceReply {
    fn respond(self: Box<Self>, response: ReadFenceInstalled) {
        let _ = self
            .0
            .respond(convert::read_fence_installed_to_wire(&response));
    }

    fn reject(self: Box<Self>, reason: &str) {
        let _ = self.0.reject(wire::GenericResponse {
            code: wire::GenericResponseCode::Failure as i32,
            reason: reason.into(),
        });
    }
}

#[derive(Debug)]
struct ResolveFenceReply(rpc::Responder<wire::ReadFenceResolved>);

impl ResolveFenceResponder for ResolveFenceReply {
    fn respond(self: Box<Self>, response: ReadFenceResolved) {
        let _ = self
            .0
            .respond(convert::read_fence_resolved_to_wire(&response));
    }
}

fn incoming_request_id(message: &rpc::IncomingMessage) -> rpc::RequestId {
    match message {
        rpc::IncomingMessage::InstallReadFence(request) => request.request_id,
        rpc::IncomingMessage::ResolveReadFence(request) => request.request_id,
        rpc::IncomingMessage::ReleaseAuthorization(request) => request.request_id,
    }
}

fn reject_unattached(request: rpc::IncomingMessage) {
    let failure = wire::GenericResponse {
        code: wire::GenericResponseCode::Failure as i32,
        reason: "NSClient orchestration is not attached".into(),
    };
    let result = match request {
        rpc::IncomingMessage::InstallReadFence(request) => request.responder.reject(failure),
        rpc::IncomingMessage::ResolveReadFence(request) => request.responder.reject(failure),
        rpc::IncomingMessage::ReleaseAuthorization(request) => request.responder.reject(failure),
    };
    tracing::debug!(
        ?result,
        "rejected Manager request before orchestration attach"
    );
}

fn return_credit(owner: &Weak<Credits>, credit: RequestCredit) {
    if let Some(owner) = owner.upgrade() {
        owner
            .lock()
            .expect("Manager reservation poisoned")
            .push(credit);
    }
}

fn receive_response(shared: &Shared, response: rpc::IncomingResponse) {
    let Some(credit) = response.credit else {
        let Some(wire::message::Payload::RegisterResponse(response)) = response.message.payload
        else {
            shared.fail("creditless response was not registration");
            return;
        };
        let Some(wire::register_response::Outcome::Registered(registered)) = response.outcome
        else {
            shared.fail("business registration notification was not Registered");
            return;
        };
        let mut state = shared.lock();
        if state.binding.is_some() {
            drop(state);
            shared.fail("session replacement is not implemented by the business adapter");
            return;
        }
        if state.failure.is_none() && !state.stopping {
            state.max_send_frame_bytes = shared
                .max_frame_bytes
                .min(response.max_frame_bytes as usize);
            let binding = ManagerBinding {
                peer_id: PeerId::new(registered.peer_id),
                session_id: RpcSessionId::new(registered.session_id),
            };
            state.binding = Some(binding);
            drop(state);
            tracing::debug!(
                peer_id = binding.peer_id.get(),
                rpc_session = binding.session_id.get(),
                "Manager session bound"
            );
            shared.ready.notify_all();
            shared.registered.send_replace(Some(binding));
        }
        return;
    };
    let session = credit.session_id();
    let sequence = RequestSeq::new(response.message.sequence);
    let pending = {
        let mut state = shared.lock();
        if state.stopping || state.failure.is_some() {
            return;
        }
        state.pending.remove(&(session, sequence))
    };
    let Some(pending) = pending else {
        shared.fail("received a response with no adapter request context");
        return;
    };
    let Some(payload) = response.message.payload else {
        shared.fail("Manager response has no payload");
        return;
    };
    if let wire::message::Payload::GenericResponse(reply) = &payload {
        if reply.code == wire::GenericResponseCode::Success as i32
            && matches!(
                pending.kind,
                PendingKind::WriteFailed
                    | PendingKind::Completion { .. }
                    | PendingKind::CleanupCompletion
            )
        {
            return_credit(&pending.owner, credit);
            if let PendingKind::Completion { appended, .. } = pending.kind {
                for member in appended {
                    return_credit(&member.owner, member.rpc_credit);
                }
            }
            return;
        }
        // TODO: Define per-operation generic-error outcomes and side effects.
        // An error is not proof that an acquisition or mutation did not occur.
        shared.fail(format!(
            "Manager generic response {}: {}",
            reply.code, reply.reason
        ));
        return;
    }
    if matches!(pending.kind, PendingKind::CleanupAbort) {
        match payload {
            wire::message::Payload::AbortPutResponse(reply) => {
                match convert::abort_put_response_from_wire(reply, shared.limits) {
                    Ok(
                        AbortPutResponse::Aborted
                        | AbortPutResponse::Rejected {
                            error: AbortPutError::NotFound,
                        },
                    ) => {}
                    other => {
                        shared.fail(format!("late mutation cleanup did not complete: {other:?}"))
                    }
                }
            }
            _ => shared.fail("unexpected response to late mutation cleanup"),
        }
        return;
    }
    let response = match decode_response(payload, shared.limits) {
        Ok(response) => response,
        Err(error) => {
            shared.fail(format!("invalid Manager business response: {error}"));
            return;
        }
    };
    // An accepted Local proposal must echo the one sent with the request.
    // Checked before delivery and late cleanup.
    if let ManagerResponse::StartPut(
        StartPutResponse::Put {
            placement: Placement::LocalAccepted { buffer },
        }
        | StartPutResponse::Update {
            placement: Placement::LocalAccepted { buffer },
            ..
        },
    ) = &response
    {
        match &pending.kind {
            PendingKind::StartPut {
                proposal: Some(proposal),
                ..
            } if proposal == buffer => {}
            PendingKind::StartPut {
                proposal: Some(_), ..
            } => {
                shared.fail("Manager accepted a Local proposal that differs from the one sent");
                return;
            }
            _ => {
                shared.fail("Manager accepted a Local proposal that was never sent");
                return;
            }
        }
    }
    if let ManagerResponse::Commit(CommitResponse::Committed { publish }) = &response {
        match &pending.kind {
            PendingKind::Commit {
                object_id,
                slot_ref,
                is_local: true,
                expected_local_value_length,
            } => match publish {
                Some(publish)
                    if publish.object_id() == object_id
                        && publish.slot_ref() == *slot_ref
                        && expected_local_value_length
                            .is_none_or(|len| publish.value_length() == len) => {}
                _ => {
                    shared.fail("CommitResponse LocalPublish contradicts the committed Local PUT");
                    return;
                }
            },
            PendingKind::Commit {
                is_local: false, ..
            } => {
                if publish.is_some() {
                    shared.fail("CommitResponse carried LocalPublish for a Global commit");
                    return;
                }
            }
            _ => {
                shared.fail("CommitResponse arrived for a non-commit request");
                return;
            }
        }
    }
    // PUT/GET retain their reservation until placement/acquisition is consumed,
    // including after connector teardown. The shard keeps it through cleanup dispatch.
    // TODO: Earlier retirement must carry cleanup ownership with the response;
    // checking this weak reference once would not protect that handoff.
    if let Some(owner) = pending.owner.upgrade() {
        owner
            .lock()
            .expect("Manager reservation poisoned")
            .push(credit);
        // Only the business owner should retain idle quota after delivery.
        drop(owner);
        if let Some(reply_to) = pending.reply_to {
            tracing::trace!(
                rpc_session = session.get(),
                request_seq = sequence.get(),
                "Manager response routed"
            );
            reply_to.send(session, sequence, response);
        } else {
            shared.fail("received a business response for a request without a reply route");
        }
        return;
    }
    // The operation owner disappeared. Keep its returned credit and request
    // context long enough to release any resources created by the late reply.
    match (pending.kind, response) {
        (PendingKind::StartPut { object_id, .. }, ManagerResponse::StartPut(reply)) => {
            let placement = match reply {
                StartPutResponse::Put { placement }
                | StartPutResponse::Update { placement, .. } => placement,
                StartPutResponse::Rejected { .. } => return,
            };
            let request = match placement {
                // An accepted proposal matches the one sent (checked above);
                // its slot is cancelled like a Global one.
                Placement::Global { buffer } | Placement::LocalAccepted { buffer } => {
                    AbortPutRequest::Allocated {
                        object_id,
                        slot_ref: buffer.slot_ref(),
                        mutation_request_seq: sequence,
                    }
                }
                Placement::Local { .. } => AbortPutRequest::Reserved {
                    object_id,
                    mutation_request_seq: sequence,
                },
            };
            shared.cleanup(
                credit,
                wire::message::Payload::AbortPutRequest(convert::abort_put_request_to_wire(
                    &request,
                )),
                PendingKind::CleanupAbort,
            );
        }
        (
            PendingKind::StartGet { acquire_seq_num },
            ManagerResponse::StartGet(nixl_store_types::internal::StartGetResponse::Acquired {
                ..
            }),
        ) => {
            let peer_id = shared.lock().binding.expect("registered response").peer_id;
            let record = CompletionRecord::new(peer_id, acquire_seq_num);
            shared.cleanup(
                credit,
                wire::message::Payload::Completion(convert::completion_notif_to_wire(&[record])),
                PendingKind::CleanupCompletion,
            );
        }
        _ => {}
    }
}

fn decode_response(
    payload: wire::message::Payload,
    limits: IdentifierLimits,
) -> Result<ManagerResponse, convert::WireToDomainError> {
    use wire::message::Payload as P;
    Ok(match payload {
        P::StartPutResponse(reply) => {
            ManagerResponse::StartPut(convert::start_put_response_from_wire(reply, limits)?)
        }
        P::CommitResponse(reply) => {
            ManagerResponse::Commit(convert::commit_response_from_wire(reply, limits)?)
        }
        P::AbortPutResponse(reply) => {
            ManagerResponse::AbortPut(convert::abort_put_response_from_wire(reply, limits)?)
        }
        P::StartGetResponse(reply) => {
            ManagerResponse::StartGet(convert::start_get_response_from_wire(reply, limits)?)
        }
        P::StableMetadataQueryResponse(reply) => ManagerResponse::StableMetadataQuery(
            convert::stable_metadata_query_response_from_wire(reply, limits)?,
        ),
        P::ClearResponse(reply) => {
            ManagerResponse::Clear(convert::clear_response_from_wire(reply)?)
        }
        P::SizeQueryResponse(reply) => {
            ManagerResponse::SizeQuery(convert::size_query_response_from_wire(reply, limits)?)
        }
        _ => {
            return Err(convert::WireToDomainError::UnexpectedField {
                field: "manager.response",
            });
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{
        CompletionKind, IdentifierLimits, OperationFrameBounds, operation_frame_size, wire,
    };

    #[test]
    fn cached_operation_frame_bounds_cover_exact_sizes() {
        let lengths = [0, 1, 126, 127, 128, 129, 16_382, 16_383, 16_384, 16_385];
        let kinds = [
            CompletionKind::Put,
            CompletionKind::Upsert,
            CompletionKind::Get,
            CompletionKind::Clear,
            CompletionKind::SizeQuery,
        ];
        for key_len in lengths {
            for namespace_len in lengths {
                let bounds =
                    OperationFrameBounds::new(IdentifierLimits::new(key_len, namespace_len));
                let object_id = wire::ObjectId {
                    key: vec![0; key_len],
                    namespace: vec![0; namespace_len],
                };
                for kind in kinds {
                    let exact = operation_frame_size(object_id.clone(), kind, bounds.get_follow_up);
                    let bound = bounds.for_kind(kind);
                    assert!(
                        exact <= bound,
                        "{kind:?} with key length {key_len} and namespace length {namespace_len}: \
                         exact size {exact} exceeds cached bound {bound}"
                    );
                }
            }
        }
    }
}
