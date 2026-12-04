// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Manager TCP RPC, independent of the Manager business handlers.
//!
//! One thread runs a listener task and one task per accepted connection. Business
//! logic receives requests and lifecycle events through configurable single-consumer
//! queues, and responses through one shared queue. RegisterRequest.client_id selects
//! a fixed request queue by hash. Per-client requests keep wire order.
//! Responses may follow completion order. Connection reads, writes and encoding
//! run on the RPC thread; start() binds the listener before starting that thread.
//!
//! One mutex protects queues and peer bindings. A separate credit ledger reserves
//! global and per-peer capacity before request submission. Each owned credit moves
//! with its request through the outgoing queue and in-flight map, then accompanies
//! the response back to business logic. It can be reused or dropped to return
//! capacity. Responses may bypass requests blocked by the in-flight limit,
//! between complete frames. A bounded in-flight table checks response sequence and
//! kind before transferring the credit to a response. Invalid replies close the
//! connection. Business logic owns request/response correlation.
//! Registration caps outgoing in-flight requests at the peer's advertised
//! incoming-request capacity, without changing the configured ceiling.
//! Each side advertises its receive frame limit. Outgoing messages, including
//! RegisterResponse, use the smaller local and peer limit. Reads retain the
//! configured local limit; the initial RegisterRequest is checked against it.
//! Each outgoing queue is bounded by the per-peer request-credit budget plus
//! the incoming request window. Reserved requests and replies within that window
//! therefore always have space, including under TCP write backpressure.
//!
//! Each request queue can hold max_connections clients, each with its fixed
//! incoming request window and two lifecycle slots. This derives the queue's
//! capacity; storage grows on demand. A client slot remains occupied until its
//! Disconnected event is dequeued, so reconnect churn cannot accumulate events
//! beyond the bound. All clients may hash to the same queue.
//! The client allocation covers Register or Registered and the eventual
//! Disconnected event, so requests cannot consume their lifecycle space.
//! Connections that never reach business logic produce no lifecycle events.
//! Acceptance pauses at the connection limit. Incoming queue overflow closes
//! only the affected connection. An outgoing queue overflow indicates a bug or
//! a peer exceeding its window; it logs and closes that connection.
//! Encoding and socket I/O hold no mutex.
//!
//! Registration is queued to business logic; tests can accept it without a real
//! catalog. Registered is written before the binding becomes usable and its
//! Registered event is queued. Disconnect invalidates responders, discards queued
//! requests for that connection, and releases its outstanding request credits.
//! Completed incoming responses remain available, including after shutdown.
//! Responders retain logical session identity. TCP tasks carry a separate local
//! attachment identity, checked before I/O dispatch and cleanup.
//!
//! TODO: Complete registration policy and Local business workflows outside the
//! transport. Define per-request generic-failure semantics with business logic.
//! TODO: Session rejoin/resume, replay, heartbeat messages and request/liveness
//! timeouts are deferred. Each connection has a fresh session; nothing is replayed.
//! Framing, protocol rules, and low-level TCP helpers are shared with NSClient.

use std::io;
use std::net::{SocketAddr, TcpListener};
use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};

use nixl_store_rpc::{CreditPermit, normalize_read_ahead_bytes, normalize_send_batch_bytes};
use nixl_store_types::internal::{PeerId, RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};
use prost::Message as _;
use tokio::sync::oneshot;

mod config;
mod queues;
mod transport;

pub use super::RequestContext as RequestId;
pub use config::{RpcConfig, RpcConfigError};
#[cfg(feature = "send-queue-diagnostics")]
pub use nixl_store_rpc::SendQueueDiagnostics;
pub use nixl_store_rpc::{
    Endpoint, FrameError, FrameReader, MessageKind, OutgoingFrame, ProtocolError, ReadProgress,
    RequestKind, TcpKeepaliveConfig, WriteProgress, validate_message,
};
use queues::{ConnectionId, Session, Shared};

/// Registered destination. Credits bind outgoing requests to this peer and session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Peer {
    pub peer_id: PeerId,
    pub session_id: RpcSessionId,
    pub remote_addr: SocketAddr,
}

#[derive(Debug)]
pub struct Disconnected {
    /// None if the connection did not complete registration.
    pub peer_id: Option<PeerId>,
    pub session_id: RpcSessionId,
    pub remote_addr: SocketAddr,
    pub reason: String,
}

/// Registration has a proposed session but no peer identity until accepted.
#[derive(Debug)]
pub struct RegistrationRequest {
    pub session_id: RpcSessionId,
    pub remote_addr: SocketAddr,
    pub payload: wire::RegisterRequest,
    pub responder: RegistrationResponder,
}

#[derive(Debug)]
pub(super) struct RegistrationDecision {
    pub peer_id: Option<PeerId>,
    pub response: wire::Message,
}

/// One-use registration reply. Acceptance assigns a peer, not catalog membership.
#[derive(Debug)]
pub struct RegistrationResponder {
    shared: Weak<Shared>,
    connection: ConnectionId,
    max_send_frame_bytes: usize,
    reply: Option<oneshot::Sender<RegistrationDecision>>,
}

impl RegistrationResponder {
    pub fn is_valid(&self) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.registration_is_current(self.connection))
    }

    /// Accepts a nonzero peer ID. Binding activation is reported by Registered.
    pub fn accept(mut self, peer_id: PeerId) -> Result<(), RpcError> {
        if peer_id.get() == 0 {
            self.reply.take();
            tracing::error!(
                rpc_session = self.connection.session_id.get(),
                "registration needs a nonzero peer ID"
            );
            return Err(RpcError::InvalidPeerId);
        }
        self.decide(
            Some(peer_id),
            wire::register_response::Outcome::Registered(wire::Registered {
                peer_id: peer_id.get(),
                session_id: self.connection.session_id.get(),
            }),
        )
    }

    /// Requests rejection; RPC closes the connection after writing the reply.
    pub fn reject(mut self, rejected: wire::RegisterRejected) -> Result<(), RpcError> {
        self.decide(None, wire::register_response::Outcome::Rejected(rejected))
    }

    fn decide(
        &mut self,
        peer_id: Option<PeerId>,
        outcome: wire::register_response::Outcome,
    ) -> Result<(), RpcError> {
        let reply = self.reply.take().expect("one-use registration responder");
        let shared = self.shared.upgrade().ok_or(RpcError::Stopped)?;
        shared.check_registration(self.connection)?;
        let response = wire::Message {
            session_id: 0,
            sequence: 0,
            payload: Some(wire::message::Payload::RegisterResponse(
                wire::RegisterResponse {
                    protocol_version: u32::from(PROTOCOL_VERSION.get()),
                    incoming_request_queue_capacity: shared.config.per_peer_request_queue_capacity
                        as u64,
                    max_frame_bytes: shared.config.max_frame_bytes as u32,
                    outcome: Some(outcome),
                },
            )),
        };
        let size = response.encoded_len();
        if size > self.max_send_frame_bytes {
            tracing::error!(
                rpc_session = self.connection.session_id.get(),
                size_bytes = size,
                max_frame_bytes = self.max_send_frame_bytes,
                "registration response exceeds the frame limit"
            );
            return Err(RpcError::MessageTooLarge {
                size,
                maximum: self.max_send_frame_bytes,
            });
        }
        reply
            .send(RegistrationDecision { peer_id, response })
            .map_err(|_| RpcError::NotConnected)
    }
}

impl Drop for RegistrationResponder {
    fn drop(&mut self) {
        if self.reply.is_some() && self.is_valid() {
            tracing::error!(
                rpc_session = self.connection.session_id.get(),
                "registration dropped without a response"
            );
        }
    }
}

#[derive(Debug)]
pub struct IncomingRequest<T, R> {
    pub request_id: RequestId,
    pub payload: T,
    pub responder: Responder<R>,
}

/// One queue carries registration, connection lifecycle, and normal requests.
#[derive(Debug)]
pub enum IncomingMessage {
    Register(RegistrationRequest),
    Registered(Peer),
    Disconnected(Disconnected),
    StartPut(IncomingRequest<wire::StartPutRequest, wire::StartPutResponse>),
    Commit(IncomingRequest<wire::CommitRequest, wire::CommitResponse>),
    AbortPut(IncomingRequest<wire::AbortPutRequest, wire::AbortPutResponse>),
    StartGet(IncomingRequest<wire::StartGetRequest, wire::StartGetResponse>),
    Clear(IncomingRequest<wire::ClearRequest, wire::ClearResponse>),
    SizeQuery(IncomingRequest<wire::SizeQueryRequest, wire::SizeQueryResponse>),
    StableMetadataQuery(
        IncomingRequest<wire::StableMetadataQueryRequest, wire::StableMetadataQueryResponse>,
    ),
    Completion(IncomingRequest<wire::CompletionNotif, wire::GenericResponse>),
    WriteFailed(IncomingRequest<wire::WriteFailed, wire::GenericResponse>),
}

impl IncomingMessage {
    /// The identity of a client request; `None` for connection events.
    pub fn request_id(&self) -> Option<RequestId> {
        Some(match self {
            Self::StartPut(request) => request.request_id,
            Self::Commit(request) => request.request_id,
            Self::AbortPut(request) => request.request_id,
            Self::StartGet(request) => request.request_id,
            Self::Clear(request) => request.request_id,
            Self::SizeQuery(request) => request.request_id,
            Self::StableMetadataQuery(request) => request.request_id,
            Self::Completion(request) => request.request_id,
            Self::WriteFailed(request) => request.request_id,
            Self::Register(_) | Self::Registered(_) | Self::Disconnected(_) => return None,
        })
    }
}

/// A single consumer preserves per-client dispatch order. This handle is not Clone.
#[derive(Debug)]
pub struct IncomingQueue {
    shared: Arc<Shared>,
    index: usize,
}

impl IncomingQueue {
    /// Dequeues without waiting; reports Disconnected after shutdown.
    pub fn try_recv(&mut self) -> Result<IncomingMessage, TryRecvError> {
        self.shared.receive_request(self.index, false)
    }

    /// Waits for the next event, or returns None after shutdown.
    pub fn blocking_recv(&mut self) -> Option<IncomingMessage> {
        self.shared.receive_request(self.index, true).ok()
    }
}

#[derive(Debug)]
pub struct IncomingResponse {
    pub peer_id: PeerId,
    pub message: wire::Message,
    /// Reuse for another request to this session, or drop to release capacity.
    pub credit: RequestCredit,
}

/// One reserved request/response slot, bound to this RPC instance, peer, and session.
/// The token is returned with a response or a failed submission. Dropping it
/// releases the reservation, including after disconnect or shutdown.
#[derive(Debug)]
pub struct RequestCredit {
    session: Arc<Session>,
    peer_id: PeerId,
    permit: CreditPermit,
}

impl RequestCredit {
    pub fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    pub fn session_id(&self) -> RpcSessionId {
        self.session.id
    }
}

/// A failed submission returns its credit for reuse or drop.
#[derive(Debug, thiserror::Error)]
#[error("{error}")]
pub struct SubmitError {
    #[source]
    pub error: RpcError,
    pub credit: RequestCredit,
}

/// Completed responses may be drained after disconnect and explicit shutdown.
#[derive(Clone, Debug)]
pub struct ResponseQueue {
    shared: Arc<Shared>,
}

impl ResponseQueue {
    /// Dequeues without waiting. The response retains its credit until reused or dropped.
    pub fn try_recv(&self) -> Result<IncomingResponse, TryRecvError> {
        self.shared.receive_response(false)
    }

    /// Waits for a response; after shutdown, drains completed replies before None.
    pub fn blocking_recv(&self) -> Option<IncomingResponse> {
        self.shared.receive_response(true).ok()
    }

    /// Waits asynchronously for a response; after shutdown, drains completed replies before None.
    pub async fn recv(&self) -> Option<IncomingResponse> {
        loop {
            let notified = self.shared.response_notified();
            match self.try_recv() {
                Ok(response) => return Some(response),
                Err(TryRecvError::Disconnected) => return None,
                Err(TryRecvError::Empty) => notified.await,
            }
        }
    }
}

#[derive(Debug)]
pub struct Responder<T> {
    shared: Weak<Shared>,
    session: Arc<Session>,
    request_id: RequestId,
    kind: RequestKind,
    wrap: fn(T) -> wire::message::Payload,
    used: bool,
}

impl<T> Responder<T> {
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    pub fn is_valid(&self) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.is_current(self.request_id.peer_id(), &self.session))
    }

    pub fn respond(mut self, response: T) -> Result<(), RpcError> {
        self.used = true;
        self.submit((self.wrap)(response))
    }

    pub fn reject(mut self, response: wire::GenericResponse) -> Result<(), RpcError> {
        self.used = true;
        self.submit(wire::message::Payload::GenericResponse(response))
    }

    fn submit(&self, payload: wire::message::Payload) -> Result<(), RpcError> {
        let shared = self.shared.upgrade().ok_or(RpcError::Stopped)?;
        let result = shared.respond(self.request_id, &self.session, self.kind, payload);
        if result.is_ok() {
            self.trace_queued();
        }
        if let Err(
            error @ (RpcError::MessageTooLarge { .. } | RpcError::UnexpectedResponse { .. }),
        ) = &result
        {
            let fallback = wire::message::Payload::GenericResponse(wire::GenericResponse {
                code: wire::GenericResponseCode::Failure as i32,
                reason: String::new(),
            });
            let fallback_result =
                shared.respond(self.request_id, &self.session, self.kind, fallback);
            tracing::error!(
                peer_id = self.request_id.peer_id().get(),
                rpc_session = self.request_id.session_id().get(),
                request_seq = self.request_id.request_seq().get(),
                %error,
                fallback_queued = fallback_result.is_ok(),
                fallback_queue_error = fallback_result.as_ref().err().map(tracing::field::display),
                "invalid business response"
            );
            if fallback_result.is_ok() {
                self.trace_queued();
            } else {
                shared.request_disconnect(&self.session);
            }
        }
        result
    }

    fn trace_queued(&self) {
        tracing::trace!(
            rpc_session = self.request_id.session_id().get(),
            request_seq = self.request_id.request_seq().get(),
            "Manager response queued"
        );
    }
}

impl<T> Drop for Responder<T> {
    fn drop(&mut self) {
        if self.used {
            return;
        }
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let dropped = wire::message::Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Dropped as i32,
            reason: String::new(),
        });
        match shared.respond(self.request_id, &self.session, self.kind, dropped) {
            Ok(()) => {
                tracing::error!(
                    peer_id = self.request_id.peer_id().get(),
                    rpc_session = self.request_id.session_id().get(),
                    request_seq = self.request_id.request_seq().get(),
                    "DROPPED response queued for an unanswered business request"
                )
            }
            Err(RpcError::Stopped | RpcError::NotConnected | RpcError::StaleSession { .. }) => {}
            Err(error) => {
                tracing::error!(
                    peer_id = self.request_id.peer_id().get(),
                    rpc_session = self.request_id.session_id().get(),
                    request_seq = self.request_id.request_seq().get(),
                    %error,
                    "DROPPED response for an unanswered business request could not be queued; closing connection"
                );
                shared.request_disconnect(&self.session);
            }
        }
    }
}

/// Cloneable producer. Success means queued locally; the response arrives separately.
#[derive(Clone, Debug)]
pub struct RpcClient {
    shared: Arc<Shared>,
}

impl RpcClient {
    /// Reserves all requested credits, or returns an error without reserving any.
    /// Zero returns an empty batch after validating the peer/session binding.
    pub fn reserve_credits(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        count: usize,
    ) -> Result<Vec<RequestCredit>, RpcError> {
        self.shared.reserve_credits(peer, session, count)
    }

    /// Requests closure of this peer's expected session without stopping other peers.
    /// The binding is checked atomically; a stale request cannot close its replacement.
    pub fn disconnect(&self, peer: PeerId, session: RpcSessionId) -> Result<(), RpcError> {
        self.shared.disconnect_peer(peer, session)
    }

    pub fn install_read_fence(
        &self,
        credit: RequestCredit,
        request: wire::InstallReadFence,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::InstallReadFence(request))
    }
    pub fn resolve_read_fence(
        &self,
        credit: RequestCredit,
        request: wire::ResolveReadFence,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::ResolveReadFence(request))
    }
    pub fn release_authorization(
        &self,
        credit: RequestCredit,
        request: wire::ReleaseAuthorization,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared.submit(
            credit,
            wire::message::Payload::ReleaseAuthorization(request),
        )
    }
}

/// Owns the TCP listener and RPC thread. Construction performs no socket I/O.
#[derive(Debug)]
pub struct Rpc {
    shared: Arc<Shared>,
    incoming: Option<Vec<IncomingQueue>>,
    local_addr: Option<SocketAddr>,
    shutdown: Option<oneshot::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl Rpc {
    pub fn new(mut config: RpcConfig) -> Result<Self, RpcConfigError> {
        if let Err(error) = config.validate() {
            tracing::error!(%error, "RPC configuration rejected");
            return Err(error);
        }
        config.read_ahead_bytes = normalize_read_ahead_bytes(config.read_ahead_bytes)?;
        config.send_batch_bytes = normalize_send_batch_bytes(config.send_batch_bytes)?;
        let shared = Arc::new(Shared::new(config));
        Ok(Self {
            incoming: Some(
                (0..shared.config.incoming_request_queue_count)
                    .map(|index| IncomingQueue {
                        shared: shared.clone(),
                        index,
                    })
                    .collect(),
            ),
            shared,
            local_addr: None,
            shutdown: None,
            worker: None,
        })
    }

    pub fn config(&self) -> &RpcConfig {
        &self.shared.config
    }

    pub fn client(&self) -> RpcClient {
        RpcClient {
            shared: self.shared.clone(),
        }
    }

    /// Returns each request queue once, in index order. Each needs one consumer.
    pub fn take_incoming_requests(&mut self) -> Option<Vec<IncomingQueue>> {
        self.incoming.take()
    }

    pub fn incoming_responses(&self) -> ResponseQueue {
        ResponseQueue {
            shared: self.shared.clone(),
        }
    }

    /// Returns cumulative send queue counts across this RPC's connections.
    #[cfg(feature = "send-queue-diagnostics")]
    pub fn send_queue_diagnostics(&self) -> SendQueueDiagnostics {
        self.shared.send_queue_diagnostics()
    }

    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.local_addr
    }

    /// Waits for the bound listener to be registered on the RPC thread.
    /// Port zero returns its bound address.
    ///
    /// If listener or worker setup fails, you can retry with the same RPC and
    /// queue handles. To abandon startup, call [`Self::shutdown`] or drop the
    /// RPC to close the queues and wake blocked receivers.
    pub fn start(&mut self) -> Result<SocketAddr, RpcLifecycleError> {
        let result = self.start_inner();
        if let Err(error) = &result {
            tracing::error!(listen_addr = %self.config().listen_addr, %error, "RPC startup failed");
        }
        result
    }

    fn start_inner(&mut self) -> Result<SocketAddr, RpcLifecycleError> {
        if self.worker.is_some() || self.shared.is_closed() {
            return Err(RpcLifecycleError::AlreadyStarted);
        }
        let listener =
            TcpListener::bind(self.config().listen_addr).map_err(RpcLifecycleError::Io)?;
        listener
            .set_nonblocking(true)
            .map_err(RpcLifecycleError::Io)?;
        let address = listener.local_addr().map_err(RpcLifecycleError::Io)?;
        let (startup_tx, startup_rx) = mpsc::sync_channel(1);
        let (shutdown, stopped) = oneshot::channel();
        let shared = self.shared.clone();
        let dispatcher = tracing::dispatcher::get_default(Clone::clone);
        let worker = thread::Builder::new()
            .name("nixl-store-manager-rpc".to_owned())
            .spawn(move || {
                tracing::dispatcher::with_default(&dispatcher, || {
                    let prepared = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .and_then(|runtime| {
                            let listener = {
                                let _entered = runtime.enter();
                                tokio::net::TcpListener::from_std(listener)?
                            };
                            Ok((runtime, listener))
                        });
                    let (runtime, listener) = match prepared {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            let _ = startup_tx.send(Err(error));
                            return;
                        }
                    };
                    if startup_tx.send(Ok(())).is_err() {
                        return;
                    }
                    let _guard = transport::StoppedGuard(shared.clone());
                    tracing::info!(listen_addr = %address, "RPC listener started");
                    runtime.block_on(transport::serve(listener, shared, stopped));
                });
            })
            .map_err(RpcLifecycleError::Io)?;
        if let Err(error) = startup_rx
            .recv()
            .map_err(|_| RpcLifecycleError::ThreadPanicked)
            .and_then(|result| result.map_err(RpcLifecycleError::Io))
        {
            let _ = worker.join();
            return Err(error);
        }
        self.local_addr = Some(address);
        self.shutdown = Some(shutdown);
        self.worker = Some(worker);
        Ok(address)
    }

    /// Stops I/O and joins the RPC thread. Completed replies remain drainable;
    /// queued requests and outgoing messages are discarded.
    pub fn shutdown(&mut self) -> Result<(), RpcLifecycleError> {
        if !self.shared.is_closed() {
            tracing::info!(listen_addr = %self.local_addr.unwrap_or(self.config().listen_addr),
                "RPC shutdown requested");
        }
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        let result = self
            .worker
            .take()
            .map(|worker| worker.join())
            .unwrap_or(Ok(()));
        self.shared.close();
        result.map_err(|_| {
            tracing::error!("RPC thread panicked");
            RpcLifecycleError::ThreadPanicked
        })
    }
}

impl Drop for Rpc {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RpcLifecycleError {
    #[error("this Manager RPC instance has already started or stopped")]
    AlreadyStarted,
    #[error("Manager RPC startup failed: {0}")]
    Io(#[source] io::Error),
    #[error("Manager RPC worker thread panicked")]
    ThreadPanicked,
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RpcError {
    #[error("request credit belongs to another RPC instance")]
    InvalidCredit,
    #[error("RPC admission capacity is exhausted")]
    Overloaded,
    #[error("peer has no active connection")]
    NotConnected,
    #[error("RPC module is stopped")]
    Stopped,
    #[error("stale RPC session {actual:?}; current session is {expected:?}")]
    StaleSession {
        expected: RpcSessionId,
        actual: RpcSessionId,
    },
    #[error("peer ID must be nonzero")]
    InvalidPeerId,
    #[error("RPC response does not match {expected:?}")]
    UnexpectedResponse { expected: RequestKind },
    #[error("RPC payload length {size} exceeds send limit {maximum}")]
    MessageTooLarge { size: usize, maximum: usize },
}
