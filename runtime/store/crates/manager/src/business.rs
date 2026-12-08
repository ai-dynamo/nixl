// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapter between TCP queues and ManagerService.
//! Each incoming request queue has one worker. All outgoing client replies and
//! Manager-initiated requests (`InstallReadFence`, `ResolveReadFence`,
//! `ReleaseAuthorization`) flow through an unbounded business MPSC into the
//! single outbound/response thread, which also consumes peer replies from
//! `ResponseQueue` without a mutex on outbound state. Losing a registered
//! connection stops the whole service until restarted; no peer memory is
//! reclaimed.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use nixl_store_types::internal::{
    ClearRpcError, IdentifierLimits, InstallReadFence, PeerId, RegisterResponse,
    ReleaseAuthorization, RequestSeq, ResolveReadFence, RpcSessionId,
};
use nixl_store_types::manager_rpc::{self as convert, wire};
use tokio::sync::{mpsc, watch};
use tracing::{debug, debug_span, error, info, trace, warn};

use crate::outbound::ManagerOutbound;
use crate::rpc::tcp::{
    IncomingMessage, IncomingQueue, IncomingRequest, IncomingResponse, RegistrationRequest,
    RequestCredit, RequestId, Responder, ResponseQueue, Rpc, RpcClient, RpcConfig, RpcError,
};
use crate::rpc::{ClientMessageHandler, RequestContext};
use crate::service::{ManagerError, ManagerService};
use crate::slot_table::SlotTableError;

pub use crate::placement::PlacementPolicy;
pub use crate::service::{GlobalSlotLayout, ManagerConfig};

/// Running Manager business workers and their TCP transport.
pub struct Manager {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    address: SocketAddr,
}

struct Shared {
    service: ManagerService<128>,
    identifier_limits: IdentifierLimits,
    rpc: Mutex<Rpc>,
    provisional: Mutex<HashMap<RpcSessionId, PeerId>>,
    outbound_tx: mpsc::UnboundedSender<OutboundEvent>,
    stopping: AtomicBool,
    failure: watch::Sender<Option<String>>,
}

impl Manager {
    /// Starts TCP, one business worker per incoming request queue, and the
    /// outbound/response actor thread. Invalid business settings return
    /// `InvalidInput` before the listener is bound.
    pub fn start(rpc_config: RpcConfig, business_config: ManagerConfig) -> io::Result<Self> {
        let service = ManagerService::from_config(business_config)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        let mut rpc = Rpc::new(rpc_config).map_err(io::Error::other)?;
        let requests = rpc.take_incoming_requests().expect("new Manager queues");
        let responses = rpc.incoming_responses();
        let rpc_client = rpc.client();
        let address = rpc.start().map_err(io::Error::other)?;
        let (outbound_tx, outbound_rx) = mpsc::unbounded_channel();
        let (failure, _) = watch::channel(None);
        let shared = Arc::new(Shared {
            service,
            identifier_limits: business_config.identifier_limits,
            rpc: Mutex::new(rpc),
            provisional: Mutex::new(HashMap::new()),
            outbound_tx,
            stopping: AtomicBool::new(false),
            failure,
        });
        let mut manager = Self {
            shared,
            workers: Vec::new(),
            address,
        };
        for (index, queue) in requests.into_iter().enumerate() {
            let shared = manager.shared.clone();
            let worker = thread::Builder::new()
                .name(format!("nixl-store-manager-business-{index}"))
                .spawn(move || run_requests(queue, &shared))?;
            manager.workers.push(worker);
        }
        let shared = manager.shared.clone();
        let actor = OutboundActor::new(rpc_client);
        manager.workers.push(
            thread::Builder::new()
                .name("nixl-store-manager-responses".into())
                .spawn(move || run_outbound(shared, actor, outbound_rx, responses))?,
        );
        info!(listen_addr = %address, "business service started");
        Ok(manager)
    }

    /// Returns the socket address the Manager listener is bound to.
    pub fn local_addr(&self) -> SocketAddr {
        self.address
    }

    /// Reports the first runtime failure. Intentional shutdown leaves None.
    pub fn failure(&self) -> watch::Receiver<Option<String>> {
        self.shared.failure.subscribe()
    }

    /// Stops TCP and joins business workers. It does not reclaim client memory.
    pub fn shutdown(&mut self) -> io::Result<()> {
        let running = !self.workers.is_empty();
        if running {
            info!(listen_addr = %self.address, "business service stopping");
        }
        self.shared.stopping.store(true, Ordering::Release);
        // Stop TCP before signaling OutboundActor so dropping parked/queued
        // Responders never emits spurious DROPPED wire frames.
        let stopped = self
            .shared
            .rpc
            .lock()
            .unwrap()
            .shutdown()
            .map_err(io::Error::other);
        let _ = self.shared.outbound_tx.send(OutboundEvent::Shutdown);
        let mut panicked = false;
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                error!("business worker panicked");
                panicked = true;
            }
        }
        let provisional = std::mem::take(&mut *self.shared.provisional.lock().unwrap());
        for peer_id in provisional.into_values() {
            self.shared.service.abort_registration(peer_id);
        }
        stopped?;
        if panicked {
            return Err(io::Error::other("Manager business worker panicked"));
        }
        if running {
            info!(listen_addr = %self.address, "business service stopped");
        }
        Ok(())
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            error!(%error, "business shutdown failed");
        }
    }
}

impl Shared {
    /// Records the first fatal error, signals shutdown, and closes TCP.
    fn fail(&self, reason: String, request_id: Option<RequestId>) {
        if self.stopping.swap(true, Ordering::AcqRel) {
            return;
        }
        let peer_id = request_id.map(|id| id.peer_id().get());
        let rpc_session = request_id.map(|id| id.session_id().get());
        let request_seq = request_id.map(|id| id.request_seq().get());
        error!(
            peer_id,
            rpc_session,
            request_seq,
            %reason,
            "business service failed and stopped; restart the deployment"
        );
        self.failure.send_replace(Some(reason));
        // TODO: Session recovery and safe dead-peer cleanup replace this
        // temporary stop policy. Never make old allocations reusable here.
        if let Err(error) = self.rpc.lock().unwrap().shutdown() {
            error!(
                peer_id,
                rpc_session,
                request_seq,
                %error,
                "RPC shutdown after a business failure failed"
            );
        }
        // Signal OutboundActor only after TCP is stopped so dropping parked
        // responders does not queue DROPPED wire frames.
        let _ = self.outbound_tx.send(OutboundEvent::Shutdown);
    }

    /// Sends an event to the single outbound/response actor.
    fn send_outbound(&self, event: OutboundEvent) -> Result<(), String> {
        self.outbound_tx
            .send(event)
            .map_err(|_| "Manager outbound actor stopped".to_owned())
    }

    /// Runs `f` with a sink that forwards every `ManagerOutbound` action to
    /// `outbound_tx`, returning the first channel send error if any occurred.
    fn emit_actions<R>(
        &self,
        f: impl FnOnce(&mut dyn FnMut(ManagerOutbound)) -> R,
    ) -> Result<R, String> {
        let mut send_err = Ok(());
        let value = f(&mut |action| {
            if send_err.is_ok() {
                send_err = self.send_outbound(OutboundEvent::Action(action));
            }
        });
        send_err.map(|()| value)
    }

    /// Decodes a wire request, runs `handle`, encodes its response, and queues
    /// the typed reply on `outbound_tx`.
    fn dispatch<WireReq, WireResp, DomainReq, DomainResp, Err>(
        &self,
        request: IncomingRequest<WireReq, WireResp>,
        decode: impl FnOnce(WireReq) -> Result<DomainReq, Err>,
        handle: impl FnOnce(RequestContext, DomainReq) -> DomainResp,
        encode: impl FnOnce(DomainResp) -> WireResp,
        wrap: impl FnOnce(Responder<WireResp>, Result<WireResp, wire::GenericResponse>) -> PendingReply,
    ) -> Result<(), String>
    where
        Err: std::fmt::Display,
    {
        let reply = match decode(request.payload) {
            Ok(domain) => Ok(encode(handle(request.request_id, domain))),
            Err(error) => Err(failure_response(error)),
        };
        self.send_outbound(OutboundEvent::Reply(wrap(request.responder, reply)))
    }

    /// Handles provisional peer registration on the TCP handshake path.
    fn registration(&self, request: RegistrationRequest) -> Result<(), String> {
        let session = request.session_id;
        let domain = match nixl_store_types::internal::RegisterRequest::try_from(request.payload) {
            Ok(domain) => domain,
            Err(error) => {
                warn!(rpc_session = session.get(), %error, "invalid registration rejected");
                if let Err(error) = request.responder.reject(wire::RegisterRejected {
                    code: wire::RegisterRejectionCode::RegistrationFailed as i32,
                    reason: error.to_string(),
                }) {
                    debug!(rpc_session = session.get(), %error, "invalid registration ended before rejection");
                }
                return Ok(());
            }
        };
        match self.service.handle_register(session, domain) {
            RegisterResponse::Registered { peer_id, .. } => {
                self.provisional.lock().unwrap().insert(session, peer_id);
                if let Err(error) = request.responder.accept(peer_id) {
                    self.provisional.lock().unwrap().remove(&session);
                    self.service.abort_registration(peer_id);
                    // The handshake can expire while business handles Register.
                    debug!(rpc_session = session.get(), %error, "registration ended before acceptance");
                }
                Ok(())
            }
            response => {
                let response = convert::register_response_to_wire(response);
                let Some(wire::register_response::Outcome::Rejected(rejected)) = response.outcome
                else {
                    return Err("TODO: pool re-registration is unsupported".into());
                };
                if let Err(error) = request.responder.reject(rejected) {
                    debug!(rpc_session = session.get(), %error, "registration ended before rejection");
                }
                Ok(())
            }
        }
    }

    /// Dispatches one incoming transport message from a request worker.
    fn handle(&self, message: IncomingMessage) -> Result<(), String> {
        match message {
            IncomingMessage::Register(request) => self.registration(request),
            IncomingMessage::Registered(peer) => {
                let provisional = self.provisional.lock().unwrap().remove(&peer.session_id);
                if provisional != Some(peer.peer_id) {
                    return Err("Registered has no matching provisional peer".into());
                }
                if let Err(error) =
                    self.send_outbound(OutboundEvent::RegisterPeer(peer.peer_id, peer.session_id))
                {
                    self.service.abort_registration(peer.peer_id);
                    return Err(error);
                }
                if let Err(error) = self.service.activate_peer(peer.peer_id) {
                    let _ = self
                        .outbound_tx
                        .send(OutboundEvent::UnregisterPeer(peer.peer_id, peer.session_id));
                    self.service.abort_registration(peer.peer_id);
                    return Err(format!("catalog activation failed: {error}"));
                }
                info!(
                    peer_id = peer.peer_id.get(),
                    rpc_session = peer.session_id.get(),
                    "peer activated"
                );
                Ok(())
            }
            IncomingMessage::Disconnected(connection) => {
                let provisional = self
                    .provisional
                    .lock()
                    .unwrap()
                    .remove(&connection.session_id);
                if let Some(peer) = provisional {
                    debug!(peer_id = peer.get(), rpc_session = connection.session_id.get(),
                        reason = %connection.reason, "provisional peer disconnected");
                    self.service.abort_registration(peer);
                }
                if let Some(peer_id) = connection.peer_id {
                    let _ = self.outbound_tx.send(OutboundEvent::UnregisterPeer(
                        peer_id,
                        connection.session_id,
                    ));
                    return Err(format!(
                        "registered peer {:?} disconnected: {}",
                        connection.peer_id, connection.reason
                    ));
                }
                Ok(())
            }
            IncomingMessage::StartPut(request) => self.start_put(request),
            IncomingMessage::Commit(request) => self.commit(request),
            IncomingMessage::AbortPut(request) => self.abort_put(request),
            IncomingMessage::StartGet(request) => self.dispatch(
                request,
                |payload| convert::start_get_request_from_wire(payload, self.identifier_limits),
                |ctx, domain| self.service.handle_start_get(ctx, domain),
                convert::start_get_response_to_wire,
                PendingReply::StartGet,
            ),
            IncomingMessage::SizeQuery(request) => self.dispatch(
                request,
                |payload| convert::size_query_request_from_wire(payload, self.identifier_limits),
                |ctx, domain| self.service.handle_size_query(ctx, domain),
                convert::size_query_response_to_wire,
                PendingReply::SizeQuery,
            ),
            IncomingMessage::StableMetadataQuery(request) => self.dispatch(
                request,
                convert::stable_metadata_query_request_from_wire,
                |ctx, domain| self.service.handle_stable_metadata_query(ctx, domain),
                convert::stable_metadata_query_response_to_wire,
                PendingReply::StableMetadataQuery,
            ),
            IncomingMessage::Clear(request) => self.clear(request),
            IncomingMessage::Completion(request) => {
                let sender = request.request_id.peer_id().get();
                if request
                    .payload
                    .completions
                    .iter()
                    .any(|record| record.peer_id != sender)
                {
                    return self.send_outbound(OutboundEvent::Reply(PendingReply::Generic(
                        request.responder,
                        Err(failure_response("completion peer does not match sender")),
                    )));
                }
                match convert::completion_notif_from_wire(request.payload) {
                    Ok(domain) => {
                        self.emit_actions(|emit| self.service.handle_completion(domain, emit))?;
                        self.send_outbound(OutboundEvent::Reply(PendingReply::Generic(
                            request.responder,
                            Ok(success_response()),
                        )))
                    }
                    Err(error) => self.send_outbound(OutboundEvent::Reply(PendingReply::Generic(
                        request.responder,
                        Err(failure_response(error)),
                    ))),
                }
            }
            IncomingMessage::WriteFailed(request) => {
                let context = request.request_id;
                let domain = match convert::write_failed_from_wire(request.payload) {
                    Ok(domain) => domain,
                    Err(error) => {
                        return self.send_outbound(OutboundEvent::Reply(PendingReply::Generic(
                            request.responder,
                            Err(failure_response(error)),
                        )));
                    }
                };
                match self.service.handle_write_failed(context, domain) {
                    Ok(()) => self.send_outbound(OutboundEvent::Reply(PendingReply::Generic(
                        request.responder,
                        Ok(success_response()),
                    ))),
                    // The slot stays protected, but the allocator and slot
                    // table disagree. Stop service rather than acknowledge.
                    Err(error @ ManagerError::SlotTable(SlotTableError::QuarantineFailed)) => {
                        Err(error.to_string())
                    }
                    Err(error) => self.send_outbound(OutboundEvent::Reply(PendingReply::Generic(
                        request.responder,
                        Err(failure_response(error)),
                    ))),
                }
            }
        }
    }

    /// Handles `StartPut`, emitting any `InstallReadFence` inside `SlotTable`
    /// locks before queuing `StartPutResponse`.
    fn start_put(
        &self,
        request: IncomingRequest<wire::StartPutRequest, wire::StartPutResponse>,
    ) -> Result<(), String> {
        let context = request.request_id;
        let domain =
            match convert::start_put_request_from_wire(request.payload, self.identifier_limits) {
                Ok(domain) => domain,
                Err(error) => {
                    return self.send_outbound(OutboundEvent::Reply(PendingReply::StartPut(
                        request.responder,
                        Err(failure_response(error)),
                    )));
                }
            };
        let response =
            self.emit_actions(|emit| self.service.handle_start_put(context, domain, emit))?;
        self.send_outbound(OutboundEvent::Reply(PendingReply::StartPut(
            request.responder,
            Ok(convert::start_put_response_to_wire(response)),
        )))
    }

    /// Handles `Commit`, parking the responder before `Service` emits
    /// `CommitResponse` (immediately or later after a fence completes).
    fn commit(
        &self,
        request: IncomingRequest<wire::CommitRequest, wire::CommitResponse>,
    ) -> Result<(), String> {
        let context = request.request_id;
        let domain =
            match convert::commit_request_from_wire(request.payload, self.identifier_limits) {
                Ok(domain) => domain,
                Err(error) => {
                    return self.send_outbound(OutboundEvent::Reply(PendingReply::Commit(
                        request.responder,
                        Err(failure_response(error)),
                    )));
                }
            };
        self.send_outbound(OutboundEvent::ParkCommit(context, request.responder))?;
        self.emit_actions(|emit| self.service.handle_commit(context, domain, emit))
    }

    /// Handles `AbortPut`, emitting any fence resolution before queuing the reply.
    fn abort_put(
        &self,
        request: IncomingRequest<wire::AbortPutRequest, wire::AbortPutResponse>,
    ) -> Result<(), String> {
        let context = request.request_id;
        let domain =
            match convert::abort_put_request_from_wire(request.payload, self.identifier_limits) {
                Ok(domain) => domain,
                Err(error) => {
                    return self.send_outbound(OutboundEvent::Reply(PendingReply::AbortPut(
                        request.responder,
                        Err(failure_response(error)),
                    )));
                }
            };
        let response =
            self.emit_actions(|emit| self.service.handle_abort_put(context, domain, emit))?;
        self.send_outbound(OutboundEvent::Reply(PendingReply::AbortPut(
            request.responder,
            Ok(convert::abort_put_response_to_wire(response)),
        )))
    }

    /// Handles `Clear`, parking the responder before `Service` mutates state
    /// so `FenceTakenOver` and concurrent `ReadFenceInstalled` replies always
    /// find it.
    fn clear(
        &self,
        request: IncomingRequest<wire::ClearRequest, wire::ClearResponse>,
    ) -> Result<(), String> {
        let context = request.request_id;
        let domain = match convert::clear_request_from_wire(request.payload, self.identifier_limits)
        {
            Ok(domain) => domain,
            Err(error) => {
                return self.send_outbound(OutboundEvent::Reply(PendingReply::Clear(
                    request.responder,
                    Err(failure_response(error)),
                )));
            }
        };
        self.send_outbound(OutboundEvent::ParkClear(context, request.responder))?;
        self.emit_actions(|emit| self.service.handle_clear(context, domain, emit))
    }
}

/// Builds the per-request tracing span for request workers and rejection logs.
fn request_span(id: RequestId) -> tracing::Span {
    debug_span!(
        target: "nixl_store_manager::request",
        "manager_request",
        peer_id = id.peer_id().get(),
        rpc_session = id.session_id().get(),
        request_seq = id.request_seq().get()
    )
}

/// Runs one client-request worker until shutdown or a fatal error.
fn run_requests(mut requests: IncomingQueue, shared: &Shared) {
    let _exit = WorkerExit(shared);
    while let Some(message) = requests.blocking_recv() {
        if shared.stopping.load(Ordering::Acquire) {
            return;
        }
        let request_id = message.request_id();
        let _request_span = request_id.map(|id| {
            let span = request_span(id).entered();
            trace!(
                peer_id = id.peer_id().get(),
                rpc_session = id.session_id().get(),
                request_seq = id.request_seq().get(),
                "Manager request dequeued"
            );
            span
        });
        if let Err(reason) = shared.handle(message) {
            shared.fail(reason, request_id);
            return;
        }
    }
    if !shared.stopping.load(Ordering::Acquire) {
        shared.fail("Manager request queue closed unexpectedly".into(), None);
    }
}

/// Runs the single outbound/response actor loop on `nixl-store-manager-responses`.
fn run_outbound(
    shared: Arc<Shared>,
    mut actor: OutboundActor,
    mut events: mpsc::UnboundedReceiver<OutboundEvent>,
    responses: ResponseQueue,
) {
    let _exit = WorkerExit(&shared);
    let runtime = match tokio::runtime::Builder::new_current_thread().build() {
        Ok(runtime) => runtime,
        Err(error) => {
            shared.fail(format!("Manager outbound runtime failed: {error}"), None);
            return;
        }
    };
    runtime.block_on(async {
        loop {
            tokio::select! {
                event = events.recv() => {
                    let Some(event) = event else {
                        return;
                    };
                    if matches!(event, OutboundEvent::Shutdown) {
                        return;
                    }
                    if let Err((reason, request_id)) = actor.handle_event(event) {
                        shared.fail(reason, request_id);
                        return;
                    }
                }
                response = responses.recv() => {
                    let Some(response) = response else {
                        if !shared.stopping.load(Ordering::Acquire) {
                            shared.fail("Manager response queue closed unexpectedly".into(), None);
                        }
                        return;
                    };
                    let response_id = RequestId::new(
                        response.peer_id,
                        response.credit.session_id(),
                        RequestSeq::new(response.message.sequence),
                    );
                    let mut emit = |action| {
                        let _ = shared.outbound_tx.send(OutboundEvent::Action(action));
                    };
                    if let Err(reason) = actor.handle_response(
                        response,
                        &shared.service,
                        shared.identifier_limits,
                        &mut emit,
                    ) {
                        shared.fail(reason, Some(response_id));
                        return;
                    }
                }
            }
        }
    });
}

struct WorkerExit<'a>(&'a Shared);

impl Drop for WorkerExit<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail("Manager business worker panicked".into(), None);
        }
    }
}

/// Builds a wire `GenericResponse::Success`.
fn success_response() -> wire::GenericResponse {
    wire::GenericResponse {
        code: wire::GenericResponseCode::Success as i32,
        reason: String::new(),
    }
}

/// Builds a wire `GenericResponse::Failure` carrying `reason`.
fn failure_response(reason: impl std::fmt::Display) -> wire::GenericResponse {
    wire::GenericResponse {
        code: wire::GenericResponseCode::Failure as i32,
        reason: reason.to_string(),
    }
}

/// Sends a typed reply or generic rejection on `responder`.
fn finish_reply<T>(
    responder: Responder<T>,
    reply: Result<T, wire::GenericResponse>,
) -> Result<(), (String, RequestId)> {
    let context = responder.request_id();
    match reply {
        Ok(response) => responder
            .respond(response)
            .map_err(|error| (error.to_string(), context)),
        Err(generic) => {
            let _span = request_span(context).entered();
            let reason = generic.reason.clone();
            let result = responder.reject(generic);
            error!(
                peer_id = context.peer_id().get(),
                rpc_session = context.session_id().get(),
                request_seq = context.request_seq().get(),
                %reason,
                rejection_queued = result.is_ok(),
                rejection_queue_error = result.as_ref().err().map(tracing::field::display),
                "business request rejected"
            );
            result.map_err(|error| (error.to_string(), context))
        }
    }
}

/// Typed client reply sent through the outbound MPSC without heap allocation.
enum PendingReply {
    StartPut(
        Responder<wire::StartPutResponse>,
        Result<wire::StartPutResponse, wire::GenericResponse>,
    ),
    Commit(
        Responder<wire::CommitResponse>,
        Result<wire::CommitResponse, wire::GenericResponse>,
    ),
    AbortPut(
        Responder<wire::AbortPutResponse>,
        Result<wire::AbortPutResponse, wire::GenericResponse>,
    ),
    StartGet(
        Responder<wire::StartGetResponse>,
        Result<wire::StartGetResponse, wire::GenericResponse>,
    ),
    SizeQuery(
        Responder<wire::SizeQueryResponse>,
        Result<wire::SizeQueryResponse, wire::GenericResponse>,
    ),
    StableMetadataQuery(
        Responder<wire::StableMetadataQueryResponse>,
        Result<wire::StableMetadataQueryResponse, wire::GenericResponse>,
    ),
    Clear(
        Responder<wire::ClearResponse>,
        Result<wire::ClearResponse, wire::GenericResponse>,
    ),
    Generic(
        Responder<wire::GenericResponse>,
        Result<wire::GenericResponse, wire::GenericResponse>,
    ),
}

impl PendingReply {
    /// Queues the reply or rejection on its TCP responder.
    fn send(self) -> Result<(), (String, RequestId)> {
        match self {
            Self::StartPut(r, reply) => finish_reply(r, reply),
            Self::Commit(r, reply) => finish_reply(r, reply),
            Self::AbortPut(r, reply) => finish_reply(r, reply),
            Self::StartGet(r, reply) => finish_reply(r, reply),
            Self::SizeQuery(r, reply) => finish_reply(r, reply),
            Self::StableMetadataQuery(r, reply) => finish_reply(r, reply),
            Self::Clear(r, reply) => finish_reply(r, reply),
            Self::Generic(r, reply) => finish_reply(r, reply),
        }
    }
}

/// Events produced by request workers (and `Service` callbacks) for the single
/// outbound/response actor.
enum OutboundEvent {
    RegisterPeer(PeerId, RpcSessionId),
    UnregisterPeer(PeerId, RpcSessionId),
    Reply(PendingReply),
    ParkClear(RequestContext, Responder<wire::ClearResponse>),
    ParkCommit(RequestContext, Responder<wire::CommitResponse>),
    Action(ManagerOutbound),
    Shutdown,
}

#[derive(Debug)]
enum OutboundRequest {
    InstallReadFence(InstallReadFence),
    ResolveReadFence(ResolveReadFence),
    ReleaseAuthorization(ReleaseAuthorization),
}

/// Single-threaded owner of outbound client replies, parked responders,
/// in-flight Manager-initiated request correlation, and wire-credit fallback
/// queues. Fence lifecycle state lives in `SlotTable`, so this actor only
/// enforces causal FIFO ordering and RPC wire credits.
struct OutboundActor {
    rpc: RpcClient,
    peers: HashMap<PeerId, RpcSessionId>,
    in_flight: HashMap<(PeerId, RpcSessionId, RequestSeq), OutboundRequest>,
    /// Per-peer FIFO fallback queues drained round-robin as replies free credits.
    peer_queues: HashMap<PeerId, VecDeque<OutboundRequest>>,
    pending_peers: VecDeque<PeerId>,
    pending_clears: HashMap<RequestContext, Responder<wire::ClearResponse>>,
    pending_commits: HashMap<RequestContext, Responder<wire::CommitResponse>>,
}

impl OutboundActor {
    /// Creates an empty outbound actor backed by `rpc`.
    fn new(rpc: RpcClient) -> Self {
        Self {
            rpc,
            peers: HashMap::new(),
            in_flight: HashMap::new(),
            peer_queues: HashMap::new(),
            pending_peers: VecDeque::new(),
            pending_clears: HashMap::new(),
            pending_commits: HashMap::new(),
        }
    }

    /// Processes one event from the business MPSC in causal arrival order.
    fn handle_event(&mut self, event: OutboundEvent) -> Result<(), (String, Option<RequestId>)> {
        match event {
            OutboundEvent::RegisterPeer(peer_id, session_id) => {
                self.peers.insert(peer_id, session_id);
                Ok(())
            }
            OutboundEvent::UnregisterPeer(peer_id, session_id) => {
                if self.peers.get(&peer_id) == Some(&session_id) {
                    self.peers.remove(&peer_id);
                }
                Ok(())
            }
            OutboundEvent::Reply(reply) => reply.send().map_err(|(err, id)| (err, Some(id))),
            OutboundEvent::ParkClear(context, responder) => {
                if self.pending_clears.insert(context, responder).is_some() {
                    return Err((
                        format!("duplicate parked Clear responder {context:?}"),
                        Some(context),
                    ));
                }
                Ok(())
            }
            OutboundEvent::ParkCommit(context, responder) => {
                if self.pending_commits.insert(context, responder).is_some() {
                    return Err((
                        format!("duplicate parked Commit responder {context:?}"),
                        Some(context),
                    ));
                }
                Ok(())
            }
            OutboundEvent::Action(action) => self.handle_action(action),
            OutboundEvent::Shutdown => Ok(()),
        }
    }

    /// Routes one `ManagerOutbound` action emitted inside `SlotTable` / `ClearHandler` locks.
    fn handle_action(
        &mut self,
        action: ManagerOutbound,
    ) -> Result<(), (String, Option<RequestId>)> {
        match action {
            ManagerOutbound::ClearResponse { context, response } => {
                let responder = self.pending_clears.remove(&context).ok_or_else(|| {
                    (
                        format!("missing parked Clear responder {context:?}"),
                        Some(context),
                    )
                })?;
                responder
                    .respond(convert::clear_response_to_wire(response))
                    .map_err(|e| (e.to_string(), Some(context)))
            }
            ManagerOutbound::CommitResponse { context, response } => {
                let responder = self.pending_commits.remove(&context).ok_or_else(|| {
                    (
                        format!("missing parked Commit responder {context:?}"),
                        Some(context),
                    )
                })?;
                responder
                    .respond(convert::commit_response_to_wire(response))
                    .map_err(|e| (e.to_string(), Some(context)))
            }
            ManagerOutbound::InstallReadFence(fence) => {
                let peer_id = fence.slot_ref().slot_id().peer_id();
                self.enqueue_or_send(peer_id, OutboundRequest::InstallReadFence(fence))
                    .map_err(|err| (err, None))
            }
            ManagerOutbound::ResolveReadFence(request) => {
                let peer_id = request.slot_ref().slot_id().peer_id();
                self.enqueue_or_send(peer_id, OutboundRequest::ResolveReadFence(request))
                    .map_err(|err| (err, None))
            }
            ManagerOutbound::AuthorizeLocalRelease(auth) => {
                let peer_id = auth.slot_ref().slot_id().peer_id();
                self.enqueue_or_send(peer_id, OutboundRequest::ReleaseAuthorization(auth))
                    .map_err(|err| (err, None))
            }
        }
    }

    /// Correlates a peer reply with its in-flight request, returns the wire
    /// credit, flushes queued work, and notifies `service`.
    fn handle_response(
        &mut self,
        response: IncomingResponse,
        service: &dyn ClientMessageHandler,
        identifier_limits: IdentifierLimits,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> Result<(), String> {
        let peer_id = response.peer_id;
        let session = response.credit.session_id();
        let seq = RequestSeq::new(response.message.sequence);
        let sent = self
            .in_flight
            .remove(&(peer_id, session, seq))
            .ok_or_else(|| {
                format!("response for unknown outbound request ({peer_id:?}, {session:?}, {seq:?})")
            })?;
        let credit = response.credit;
        let payload = response
            .message
            .payload
            .ok_or_else(|| format!("response from {peer_id:?} has no payload"))?;
        match (sent, payload) {
            (
                OutboundRequest::InstallReadFence(sent),
                wire::message::Payload::ReadFenceInstalled(reply),
            ) => {
                let installed =
                    convert::read_fence_installed_from_wire(reply, identifier_limits)
                        .map_err(|e| format!("invalid ReadFenceInstalled from {peer_id:?}: {e}"))?;
                if installed.fence_owner() != sent.fence_owner()
                    || installed.object_id() != sent.object_id()
                    || installed.slot_ref() != sent.slot_ref()
                {
                    return Err(format!("mismatched ReadFenceInstalled from {peer_id:?}"));
                }
                drop(credit);
                self.flush()?;
                service.handle_read_fence_installed(peer_id, installed, emit);
                Ok(())
            }
            (
                OutboundRequest::InstallReadFence(sent),
                wire::message::Payload::GenericResponse(reply),
            ) if reply.code != wire::GenericResponseCode::Success as i32 => {
                warn!(?peer_id, code = reply.code, reason = %reply.reason, "InstallReadFence failed");
                drop(credit);
                self.flush()?;
                service.handle_read_fence_install_failed(
                    peer_id,
                    &sent,
                    ClearRpcError::Internal,
                    emit,
                );
                Ok(())
            }
            (
                OutboundRequest::ResolveReadFence(sent),
                wire::message::Payload::ReadFenceResolved(reply),
            ) => {
                let resolved = convert::read_fence_resolved_from_wire(reply, identifier_limits)
                    .map_err(|e| format!("invalid ReadFenceResolved from {peer_id:?}: {e}"))?;
                if resolved.fence_owner() != sent.fence_owner()
                    || resolved.object_id() != sent.object_id()
                {
                    return Err(format!("mismatched ReadFenceResolved from {peer_id:?}"));
                }
                drop(credit);
                self.flush()?;
                service.handle_read_fence_resolved(peer_id, resolved, emit);
                Ok(())
            }
            (
                OutboundRequest::ReleaseAuthorization(sent),
                wire::message::Payload::GenericResponse(reply),
            ) if reply.code == wire::GenericResponseCode::Success as i32 => {
                trace!(?peer_id, slot_ref = ?sent.slot_ref(), "ReleaseAuthorization acknowledged");
                drop(credit);
                self.flush()
            }
            (sent, payload) => Err(format!(
                "outbound {sent:?} to {peer_id:?} failed with {payload:?}"
            )),
        }
    }

    /// Sends `request` immediately when `peer_id`'s queue is empty and a wire
    /// credit is free; otherwise appends it to `peer_id`'s FIFO fallback queue.
    fn enqueue_or_send(&mut self, peer_id: PeerId, request: OutboundRequest) -> Result<(), String> {
        if !self.peers.contains_key(&peer_id) {
            return Err(format!("outbound request targets unconnected {peer_id:?}"));
        }
        if self
            .peer_queues
            .get(&peer_id)
            .is_none_or(VecDeque::is_empty)
            && let Some(credit) = self.reserve_one_credit(peer_id)?
        {
            return self.submit(peer_id, credit, request);
        }
        let queue = self.peer_queues.entry(peer_id).or_default();
        if queue.is_empty() {
            self.pending_peers.push_back(peer_id);
        }
        queue.push_back(request);
        Ok(())
    }

    /// Drains at most one queued outbound request round-robin across peers in
    /// per-peer FIFO order, matching the single wire credit freed by one reply.
    fn flush(&mut self) -> Result<(), String> {
        let mut remaining = self.pending_peers.len();
        while remaining > 0 {
            let peer_id = self.pending_peers.pop_front().unwrap();
            let sent = if let Some(credit) = self.reserve_one_credit(peer_id)? {
                let req = self
                    .peer_queues
                    .get_mut(&peer_id)
                    .unwrap()
                    .pop_front()
                    .unwrap();
                self.submit(peer_id, credit, req)?;
                true
            } else {
                false
            };
            if self
                .peer_queues
                .get(&peer_id)
                .is_some_and(|q| !q.is_empty())
            {
                self.pending_peers.push_back(peer_id);
            } else {
                self.peer_queues.remove(&peer_id);
            }
            if sent {
                break;
            }
            remaining -= 1;
        }
        Ok(())
    }

    /// Reserves one RPC wire credit for `peer_id`, returning `Ok(None)` when exhausted.
    fn reserve_one_credit(&self, peer_id: PeerId) -> Result<Option<RequestCredit>, String> {
        let Some(&session) = self.peers.get(&peer_id) else {
            return Err(format!("outbound request targets unconnected {peer_id:?}"));
        };
        match self.rpc.reserve_credits(peer_id, session, 1) {
            Ok(mut credits) => Ok(Some(credits.pop().expect("reserved one credit"))),
            Err(RpcError::Overloaded) => Ok(None),
            Err(e) => Err(format!(
                "outbound credit reservation failed for {peer_id:?}: {e}"
            )),
        }
    }

    /// Submits `request` to `rpc` and records `(peer, session, seq)` in `in_flight`.
    fn submit(
        &mut self,
        peer_id: PeerId,
        credit: RequestCredit,
        request: OutboundRequest,
    ) -> Result<(), String> {
        let session = credit.session_id();
        let submitted = match &request {
            OutboundRequest::InstallReadFence(fence) => self
                .rpc
                .install_read_fence(credit, convert::install_read_fence_to_wire(fence)),
            OutboundRequest::ResolveReadFence(resolve) => self
                .rpc
                .resolve_read_fence(credit, convert::resolve_read_fence_to_wire(resolve)),
            OutboundRequest::ReleaseAuthorization(auth) => self
                .rpc
                .release_authorization(credit, convert::release_authorization_to_wire(auth)),
        };
        let sequence = submitted.map_err(|failed| {
            format!("outbound submit failed for {peer_id:?}: {}", failed.error)
        })?;
        self.in_flight.insert((peer_id, session, sequence), request);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
