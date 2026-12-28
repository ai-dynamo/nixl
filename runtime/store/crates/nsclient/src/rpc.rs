// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NSClient RPC over a TCP connection managed by one dedicated thread.
//! Framing, protocol rules, and TCP helpers come from `nixl-store-rpc`.
//!
//! The integrated Manager adapter receives inbound messages directly on the socket
//! worker after transport locks are released. In standalone mode,
//! business threads submit requests through [`RpcClient`] and consume the shared
//! [`IncomingQueue`] and [`ResponseQueue`]. Both queues support multiple consumers.
//! Request submission returns a sequence; responses copy that sequence and may
//! arrive in any order. A bounded sequence/kind map validates replies to fully
//! written requests before moving their credit to the response. Unknown, duplicate, or
//! wrong-kind replies log an error and close the connection. Business logic owns
//! response correlation. Incoming requests have a one-use [`Responder`]. Dropping
//! an unused responder sends a generic DROPPED response if its session is current.
//!
//! Business logic reserves credits before submitting requests. Each credit moves
//! through the outgoing queue, send batch, and in-flight map. The response
//! returns the credit to business logic through the response queue or inline
//! handler. It can be reused for another request in the same session;
//! dropping it returns capacity. Held credits count against response and request
//! storage budgets. Registration notifications carry no credit.
//!
//! One mutex protects queues, sessions, and flow counters. A separate shared
//! credit-pool mutex allows credits to be dropped safely during queue cleanup.
//! Registration caps the configured in-flight limit at the peer's request-queue
//! capacity. This limit applies to requests fully written to the socket. Send
//! frame size is capped by the peer's advertised receive limit and the local
//! configured limit. The receive limit remains local. Outgoing messages keep FIFO
//! order except that replies may pass requests blocked by the in-flight limit.
//! Replies to peer requests use no local request credits. The outgoing
//! queue is bounded by the local credit budget plus the advertised request window,
//! so reserved requests and peer replies have room independently.
//!
//! Submission allocates request sequences under the queue mutex.
//! The RPC thread encodes queued messages into a bounded send batch and keeps
//! its unwritten bytes across partial writes. Registration, retry delays, and
//! heartbeat log events also run on the RPC thread.
//! client_id is generated once at construction from time, PID, and configured
//! suffix or hostname. Every registration reuses it for Manager queue assignment.
//!
//! TODO: Session resume/rejoin and replay belong to part 3. Reconnect must
//! grant a new session. Registration discards unfinished old work and invalidates
//! old responders, while completed operation responses remain drainable. This is
//! currently the only business-visible report that old operations were lost.
//! Valid old-session submissions may queue during reconnect and will be purged.
//!
//! An unexpected outgoing overflow logs and reconnects. Incoming queue overflow
//! also logs and reconnects. There is no request retransmission or duplicate
//! suppression. Socket writes and reads
//! remain independent under backpressure. Queue operations never do socket I/O.
//! TODO: Part 3 will define heartbeat messages and request/liveness timeouts.
//! The current heartbeat timer only logs; connect/register timeouts are implemented.

use std::collections::{HashMap, VecDeque, hash_map::Entry};
use std::io;
use std::net::SocketAddr;
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use nixl_store_rpc::{
    ConfigError, ConnectionLimits, CreditPermit, CreditPool, DEFAULT_READ_AHEAD_BYTES,
    DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_BYTES, DEFAULT_SEND_BATCH_FRAMES,
    OutgoingBatch, TcpOptions, derived_outgoing_queue_capacity, effective_frame_limit,
    effective_in_flight_limit, normalize_read_ahead_bytes, normalize_send_batch_bytes,
    read_ahead_capacity, receive_frame, send_batch_capacity, send_frame, take_send_batch,
    validate_duration, validate_frame_limit, validate_nonzero,
};
pub use nixl_store_rpc::{
    Endpoint, FrameError, FrameReader, MessageKind, OutgoingFrame, ProtocolError, ReadProgress,
    RequestKind, TcpKeepaliveConfig, WriteProgress, validate_message,
};
use nixl_store_types::internal::{PeerId, RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};
use prost::Message as _;
use socket2::SockRef;
use tokio::net::{TcpSocket, TcpStream};
use tokio::sync::{Notify, oneshot, watch};
use tokio::time;

/// All RPC configuration is fixed at construction. Queue capacities count messages;
/// max_frame_bytes bounds the encoded protobuf size, excluding the length prefix.
#[derive(Clone, Debug)]
pub struct RpcConfig {
    pub manager_addr: SocketAddr,
    /// Final component of client_id. None uses the system hostname.
    pub client_id_suffix: Option<String>,
    pub connect_timeout: Duration,
    pub register_timeout: Duration,
    pub reconnect_delay: Duration,
    /// Retry initial registration normally, but stop after a registered
    /// connection fails when false. Business integration uses this until
    /// peer cleanup and session recovery are implemented.
    pub reconnect_after_registration: bool,
    pub heartbeat_interval: Duration,
    /// Receive limit and local send ceiling, advertised during registration.
    /// Frame sizes exclude the four-byte prefix.
    pub max_frame_bytes: usize,
    /// Read-ahead capacity in bytes after registration.
    pub read_ahead_bytes: usize,
    /// Reusable send batch capacity in bytes after registration, including frame prefixes.
    pub send_batch_bytes: usize,
    /// Maximum number of frames to stage in one send batch.
    pub send_batch_frames: usize,
    /// Maximum number of inbound frames handled per receive turn before the
    /// worker polls other work.
    pub receive_batch_frames: usize,
    /// Incoming request cap, advertised to Manager during registration.
    pub incoming_request_queue_capacity: usize,
    /// Operation response credit/queue capacity. One additional slot holds the
    /// latest registration notification, so it cannot displace completed results.
    pub incoming_response_queue_capacity: usize,
    /// Configured ceiling for requests fully written and awaiting replies.
    /// Registration can lower it to Manager's advertised incoming capacity.
    pub max_in_flight_requests: usize,
    pub tcp_nodelay: bool,
    /// None disables TCP keepalive.
    pub tcp_keepalive: Option<TcpKeepaliveConfig>,
    /// Requested OS buffer sizes; the OS may adjust the actual sizes.
    pub send_buffer_bytes: Option<usize>,
    pub recv_buffer_bytes: Option<usize>,
}

impl RpcConfig {
    pub fn new(manager_addr: SocketAddr) -> Self {
        Self {
            manager_addr,
            client_id_suffix: None,
            connect_timeout: Duration::from_secs(5),
            register_timeout: Duration::from_secs(5),
            reconnect_delay: Duration::from_secs(1),
            reconnect_after_registration: true,
            heartbeat_interval: Duration::from_secs(5),
            max_frame_bytes: 4 * 1024 * 1024,
            read_ahead_bytes: DEFAULT_READ_AHEAD_BYTES,
            send_batch_bytes: DEFAULT_SEND_BATCH_BYTES,
            send_batch_frames: DEFAULT_SEND_BATCH_FRAMES,
            receive_batch_frames: DEFAULT_RECEIVE_BATCH_FRAMES,
            incoming_request_queue_capacity: 256,
            incoming_response_queue_capacity: 256,
            max_in_flight_requests: 256,
            tcp_nodelay: true,
            tcp_keepalive: None,
            send_buffer_bytes: None,
            recv_buffer_bytes: None,
        }
    }

    /// Space for every local request credit and every reply owed within the
    /// advertised request window. Storage grows on demand.
    pub fn outgoing_queue_capacity(&self) -> Result<usize, RpcConfigError> {
        derived_outgoing_queue_capacity(
            self.incoming_response_queue_capacity,
            self.incoming_request_queue_capacity,
        )
        .map_err(Into::into)
    }

    fn tcp_options(&self) -> TcpOptions {
        TcpOptions {
            tcp_nodelay: self.tcp_nodelay,
            tcp_keepalive: self.tcp_keepalive.clone(),
            send_buffer_bytes: self.send_buffer_bytes,
            recv_buffer_bytes: self.recv_buffer_bytes,
        }
    }

    /// Validates without allocating queue contents or contacting the Manager.
    pub fn validate(&self) -> Result<(), RpcConfigError> {
        if self.manager_addr.ip().is_unspecified() {
            return Err(RpcConfigError::UnspecifiedManagerAddress);
        }
        if self.manager_addr.port() == 0 {
            return Err(RpcConfigError::ZeroManagerPort);
        }
        for (field, value) in [
            ("connect_timeout", self.connect_timeout),
            ("register_timeout", self.register_timeout),
            ("reconnect_delay", self.reconnect_delay),
            ("heartbeat_interval", self.heartbeat_interval),
        ] {
            validate_duration(field, value)?;
        }
        for (field, value) in [
            ("max_frame_bytes", self.max_frame_bytes),
            ("send_batch_frames", self.send_batch_frames),
            ("receive_batch_frames", self.receive_batch_frames),
            (
                "incoming_request_queue_capacity",
                self.incoming_request_queue_capacity,
            ),
            (
                "incoming_response_queue_capacity",
                self.incoming_response_queue_capacity,
            ),
            ("max_in_flight_requests", self.max_in_flight_requests),
        ] {
            validate_nonzero(field, value)?;
        }
        self.outgoing_queue_capacity()?;
        self.tcp_options().validate()?;
        validate_frame_limit(self.max_frame_bytes)?;
        read_ahead_capacity(self.read_ahead_bytes)?;
        send_batch_capacity(self.send_batch_bytes)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RpcConfigError {
    #[error("Manager IP address must not be unspecified")]
    UnspecifiedManagerAddress,
    #[error("Manager TCP port must be nonzero")]
    ZeroManagerPort,
    #[error("RPC option `{field}` must be nonzero")]
    Zero { field: &'static str },
    #[error("derived outgoing queue capacity exceeds usize")]
    OutgoingQueueCapacityOutOfRange,
    #[error("RPC duration `{field}` cannot be represented as a timer deadline")]
    DurationOutOfRange { field: &'static str },
    #[error("RPC keepalive duration `{field}` must be whole nonzero u32 seconds")]
    InvalidKeepaliveDuration { field: &'static str },
    #[error("RPC socket buffer `{field}` must fit u32")]
    SocketBufferOutOfRange { field: &'static str },
    #[error("maximum frame length must fit u32 and the framed buffer must fit usize")]
    FrameLengthOutOfRange,
    #[error("RPC read-ahead capacity exceeds isize::MAX")]
    ReadAheadCapacityOutOfRange,
    #[error("RPC send batch capacity exceeds isize::MAX")]
    SendBatchCapacityOutOfRange,
}

impl From<ConfigError> for RpcConfigError {
    fn from(error: ConfigError) -> Self {
        match error {
            ConfigError::Zero { field } => Self::Zero { field },
            ConfigError::DurationOutOfRange { field } => Self::DurationOutOfRange { field },
            ConfigError::InvalidKeepaliveDuration { field } => {
                Self::InvalidKeepaliveDuration { field }
            }
            ConfigError::SocketBufferOutOfRange { field } => Self::SocketBufferOutOfRange { field },
            ConfigError::FrameLengthOutOfRange => Self::FrameLengthOutOfRange,
            ConfigError::ReadAheadCapacityOutOfRange => Self::ReadAheadCapacityOutOfRange,
            ConfigError::SendBatchCapacityOutOfRange => Self::SendBatchCapacityOutOfRange,
            ConfigError::OutgoingQueueCapacityOutOfRange => Self::OutgoingQueueCapacityOutOfRange,
        }
    }
}

/// Latest connection state, not a history of every transition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConnectionState {
    NotStarted,
    Connecting,
    Registering,
    Active {
        peer_id: PeerId,
        session_id: RpcSessionId,
    },
    Retrying,
    Stopped,
}

/// Observes the latest state without exposing watch-channel borrow guards.
/// Intermediate transitions can be skipped if the observer is slow.
#[derive(Clone, Debug)]
pub struct ConnectionObserver {
    receiver: watch::Receiver<ConnectionState>,
}

impl ConnectionObserver {
    pub fn current(&self) -> ConnectionState {
        *self.receiver.borrow()
    }

    /// Waits for a state update and returns a copy of the latest value.
    /// Returns [`RpcError::Stopped`] once the RPC object and its channel are gone.
    pub async fn changed(&mut self) -> Result<ConnectionState, RpcError> {
        self.receiver
            .changed()
            .await
            .map_err(|_| RpcError::Stopped)?;
        Ok(*self.receiver.borrow_and_update())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RpcLifecycleError {
    #[error("this RPC instance has already been started")]
    AlreadyStarted,
    #[error("registration protocol version {actual} differs from supported version {expected}")]
    RegistrationVersion { actual: u32, expected: u32 },
    #[error("registration payload length {size} exceeds configured maximum {maximum}")]
    RegistrationTooLarge { size: usize, maximum: usize },
    #[error("could not construct RPC runtime: {0}")]
    Runtime(#[source] io::Error),
    #[error("could not spawn RPC thread: {0}")]
    ThreadSpawn(#[source] io::Error),
    #[error("RPC thread panicked")]
    ThreadPanicked,
}

/// One registered session. Old responders retain this identity but cannot submit
/// into a replacement session, even when business threads race registration.
#[derive(Debug)]
struct Session {
    id: RpcSessionId,
}

#[derive(Debug)]
struct OutgoingMessage {
    message: wire::Message,
    payload_bytes: usize,
    credit: Option<RequestCredit>,
}

/// Limits the work in one GET completion request.
const MAX_COMPLETION_RECORDS: usize = 32;

impl OutgoingMessage {
    fn append_completion(&mut self, record: wire::CompletionRecord, maximum: usize) -> bool {
        let Some(wire::message::Payload::Completion(batch)) = &mut self.message.payload else {
            unreachable!("only a queued GET completion can accept another record");
        };
        if batch.completions.len() == MAX_COMPLETION_RECORDS {
            return false;
        }
        batch.completions.push(record);
        let size = self.message.encoded_len();
        if size > maximum {
            let Some(wire::message::Payload::Completion(batch)) = &mut self.message.payload else {
                unreachable!();
            };
            batch.completions.pop();
            return false;
        }
        self.payload_bytes = size;
        true
    }
}

pub(crate) enum CompletionSubmission {
    Queued(RequestSeq),
    Appended {
        sequence: RequestSeq,
        credit: RequestCredit,
    },
}

#[derive(Debug)]
struct SentRequest {
    kind: RequestKind,
    credit: RequestCredit,
}

/// One reserved request/response slot for this RPC instance and session.
/// Dropping an unused credit returns its capacity to the shared pool.
#[derive(Debug)]
pub struct RequestCredit {
    session: Arc<Session>,
    permit: CreditPermit,
}

impl RequestCredit {
    pub fn session_id(&self) -> RpcSessionId {
        self.session.id
    }
}

/// A failed submission returns its credit for retry or release.
#[derive(Debug, thiserror::Error)]
#[error("{error}")]
pub struct SubmitError {
    #[source]
    pub error: RpcError,
    pub credit: RequestCredit,
}

/// A received response and the credit reserved for it. Registration notifications
/// have no credit; every operation response carries one.
#[derive(Debug)]
pub struct IncomingResponse {
    pub message: wire::Message,
    pub credit: Option<RequestCredit>,
}

/// Integrated endpoint callbacks run serially on the socket worker without
/// transport locks. They may enqueue replies or cleanup, but must never wait
/// for network progress on this connection. Enabled TRACE events write on the
/// socket worker too. Disable TRACE when measuring latency and throughput.
pub(crate) trait InboundHandler: Send + Sync {
    fn request(&self, message: IncomingMessage);
    fn response(&self, response: IncomingResponse);
    fn stopped(&self);
}

#[derive(Clone, Copy, Debug)]
enum DisconnectReason {
    BusinessLogic,
    UnsendableResponse,
    OutgoingOverflow,
}

#[derive(Debug, Default)]
struct QueueState {
    session: Option<Arc<Session>>,
    // Both are retained with the old session during reconnect and replaced by
    // install_session on activation.
    next_sequence: u64,
    max_send_frame_bytes: usize,
    incoming_requests: VecDeque<IncomingMessage>,
    incoming_responses: VecDeque<IncomingResponse>,
    outgoing: VecDeque<OutgoingMessage>,
    in_flight_requests: HashMap<u64, SentRequest>,
    // Ordinary responses only; RegisterResponse has one separate bounded slot.
    // Inline responses carry their credit directly and never increment this count.
    queued_responses: usize,
    inline_delivery: bool,
    disconnect_reason: Option<DisconnectReason>,
    closed: bool,
}

impl QueueState {
    /// Makes `session` current. Its request sequences start at one; zero is
    /// reserved for registration.
    fn install_session(&mut self, session: Arc<Session>, max_send_frame_bytes: usize) {
        self.session = Some(session);
        self.next_sequence = 1;
        self.max_send_frame_bytes = max_send_frame_bytes;
    }

    fn pop_response(&mut self) -> Option<IncomingResponse> {
        let response = self.incoming_responses.pop_front()?;
        if response.credit.is_some() {
            self.queued_responses -= 1;
        }
        Some(response)
    }

    fn check_disconnect(&self) -> Result<(), ConnectionError> {
        match self.disconnect_reason {
            Some(DisconnectReason::BusinessLogic) => Err(ConnectionError::DisconnectRequested),
            Some(DisconnectReason::UnsendableResponse) => Err(ConnectionError::State(
                "business response could not be sent".to_owned(),
            )),
            Some(DisconnectReason::OutgoingOverflow) => Err(ConnectionError::State(
                "outgoing queue capacity exceeded".to_owned(),
            )),
            None => Ok(()),
        }
    }
}

fn is_registration_response(message: &wire::Message) -> bool {
    matches!(
        message.payload,
        Some(wire::message::Payload::RegisterResponse(_))
    )
}

#[derive(Debug)]
struct Shared {
    config: RpcConfig,
    outgoing_queue_capacity: usize,
    credit_pool: Arc<CreditPool>,
    state: Mutex<QueueState>,
    request_ready: Condvar,
    response_ready: Condvar,
    wake: Notify,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().expect("RPC queue state poisoned")
    }

    fn check_session(state: &QueueState, actual: RpcSessionId) -> Result<&Arc<Session>, RpcError> {
        if state.closed {
            return Err(RpcError::Stopped);
        }
        let session = state.session.as_ref().ok_or(RpcError::NotConnected)?;
        if actual != session.id {
            tracing::debug!(
                rpc_session = actual.get(),
                current_rpc_session = session.id.get(),
                "stale-session submission discarded"
            );
            return Err(RpcError::StaleSession {
                expected: session.id,
                actual,
            });
        }
        if state.disconnect_reason.is_some() {
            return Err(RpcError::NotConnected);
        }
        Ok(session)
    }

    fn check_size(message: &wire::Message, maximum: usize) -> Result<usize, RpcError> {
        let size = message.encoded_len();
        if size > maximum {
            return Err(RpcError::MessageTooLarge { size, maximum });
        }
        Ok(size)
    }

    fn reserve_credits(
        &self,
        session_id: RpcSessionId,
        count: usize,
    ) -> Result<Vec<RequestCredit>, RpcError> {
        let state = self.lock();
        let session = Self::check_session(&state, session_id)?;
        let Some(credits) = self
            .credit_pool
            .reserve_with(0, count, |permit| RequestCredit {
                session: session.clone(),
                permit,
            })
        else {
            drop(state);
            tracing::debug!(
                rpc_session = session_id.get(),
                count,
                reserved = self.credit_pool.used(),
                response_capacity = self.config.incoming_response_queue_capacity,
                outgoing_capacity = self.outgoing_queue_capacity,
                "credit reservation capacity exhausted"
            );
            return Err(RpcError::Overloaded);
        };
        Ok(credits)
    }

    fn check_credit(&self, state: &QueueState, credit: &RequestCredit) -> Result<(), RpcError> {
        if !credit.permit.belongs_to(&self.credit_pool) {
            return Err(RpcError::InvalidCredit);
        }
        let session = Self::check_session(state, credit.session_id())?;
        if !Arc::ptr_eq(session, &credit.session) {
            return Err(RpcError::StaleSession {
                expected: session.id,
                actual: credit.session_id(),
            });
        }
        Ok(())
    }

    fn submit(
        &self,
        credit: RequestCredit,
        payload: wire::message::Payload,
    ) -> Result<RequestSeq, SubmitError> {
        self.submit_locked(self.lock(), credit, payload)
    }

    fn submit_locked(
        &self,
        mut state: MutexGuard<'_, QueueState>,
        credit: RequestCredit,
        payload: wire::message::Payload,
    ) -> Result<RequestSeq, SubmitError> {
        let session_id = credit.session_id();
        let prepare = || -> Result<(wire::Message, usize), RpcError> {
            self.check_credit(&state, &credit)?;
            // A valid credit and compliant peer cannot exhaust the derived bound.
            if state.outgoing.len() >= self.outgoing_queue_capacity {
                state.disconnect_reason = Some(DisconnectReason::OutgoingOverflow);
                tracing::error!(
                    rpc_session = session_id.get(),
                    outgoing = state.outgoing.len(),
                    outgoing_capacity = self.outgoing_queue_capacity,
                    "outgoing queue overflowed despite a reserved credit; reconnecting"
                );
                self.wake.notify_one();
                return Err(RpcError::NotConnected);
            }
            let sequence = state.next_sequence;
            state.next_sequence = sequence.wrapping_add(1);
            let message = wire::Message {
                session_id: session_id.get(),
                sequence,
                payload: Some(payload),
            };
            let payload_bytes = Self::check_size(&message, state.max_send_frame_bytes)?;
            Ok((message, payload_bytes))
        };
        let (message, payload_bytes) = match prepare() {
            Ok(prepared) => prepared,
            Err(error) => {
                drop(state);
                if matches!(
                    error,
                    RpcError::MessageTooLarge { .. } | RpcError::InvalidCredit
                ) {
                    tracing::error!(rpc_session = session_id.get(), %error, "outgoing request rejected");
                }
                return Err(SubmitError { error, credit });
            }
        };
        let sequence = RequestSeq::new(message.sequence);
        let rpc_session = message.session_id;
        state.outgoing.push_back(OutgoingMessage {
            message,
            payload_bytes,
            credit: Some(credit),
        });
        drop(state);
        tracing::trace!(
            rpc_session,
            request_seq = sequence.get(),
            "Manager request queued"
        );
        self.wake.notify_one();
        Ok(sequence)
    }

    fn respond(
        &self,
        session: &Arc<Session>,
        id: RequestId,
        kind: RequestKind,
        payload: wire::message::Payload,
    ) -> Result<(), RpcError> {
        let mut state = self.lock();
        let current = Self::check_session(&state, session.id)?;
        if !Arc::ptr_eq(current, session) {
            return Err(RpcError::StaleSession {
                expected: current.id,
                actual: session.id,
            });
        }
        if !kind.accepts_response(&payload) {
            return Err(RpcError::UnexpectedResponse { expected: kind });
        }
        let message = wire::Message {
            session_id: id.session_id().get(),
            sequence: id.sequence().get(),
            payload: Some(payload),
        };
        let payload_bytes = Self::check_size(&message, state.max_send_frame_bytes)?;
        if state.outgoing.len() >= self.outgoing_queue_capacity {
            state.disconnect_reason = Some(DisconnectReason::OutgoingOverflow);
            drop(state);
            tracing::error!(
                rpc_session = id.session_id().get(),
                request_seq = id.sequence().get(),
                "outgoing response queue overflowed; reconnecting"
            );
            self.wake.notify_one();
            return Err(RpcError::NotConnected);
        }
        state.outgoing.push_back(OutgoingMessage {
            message,
            payload_bytes,
            credit: None,
        });
        drop(state);
        self.wake.notify_one();
        Ok(())
    }

    fn request<T, R>(
        self: &Arc<Self>,
        session: &Arc<Session>,
        request_id: RequestId,
        kind: RequestKind,
        payload: T,
        wrap: fn(R) -> wire::message::Payload,
    ) -> IncomingRequest<T, R> {
        IncomingRequest {
            request_id,
            payload,
            responder: Responder {
                request_id,
                kind,
                session: session.clone(),
                shared: Arc::downgrade(self),
                wrap,
                used: false,
            },
        }
    }

    fn close(&self) {
        let old_requests = {
            let mut state = self.lock();
            state.closed = true;
            state.session = None;
            state.outgoing.clear();
            state.in_flight_requests.clear();
            std::mem::take(&mut state.incoming_requests)
        };
        // Drop responders outside the lock, after invalidating the session.
        drop(old_requests);
        self.request_ready.notify_all();
        self.response_ready.notify_all();
        self.wake.notify_one();
    }

    fn disconnect(&self, session_id: RpcSessionId) -> Result<(), RpcError> {
        let mut state = self.lock();
        Self::check_session(&state, session_id)?;
        state.disconnect_reason = Some(DisconnectReason::BusinessLogic);
        drop(state);
        self.wake.notify_one();
        Ok(())
    }

    fn request_disconnect(&self, session: &Arc<Session>) {
        let mut state = self.lock();
        if !state.closed
            && state
                .session
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, session))
        {
            state
                .disconnect_reason
                .get_or_insert(DisconnectReason::UnsendableResponse);
            drop(state);
            self.wake.notify_one();
        }
    }
}

/// Cloneable reservation and submission interface. A credit names the session;
/// the returned sequence identifies the eventual response within that session.
#[derive(Clone, Debug)]
pub struct RpcClient {
    shared: Arc<Shared>,
}

impl RpcClient {
    /// Reserves all requested credits or returns an error without reserving any.
    /// Credits remain charged while held by business logic, including after dequeue.
    pub fn reserve_credits(
        &self,
        session: RpcSessionId,
        count: usize,
    ) -> Result<Vec<RequestCredit>, RpcError> {
        self.shared.reserve_credits(session, count)
    }

    /// Requests closure of the connection for the expected session. Reconnect
    /// follows the normal retry policy; a stale session cannot close a new one.
    pub fn disconnect(&self, session: RpcSessionId) -> Result<(), RpcError> {
        self.shared.disconnect(session)
    }

    pub fn start_put(
        &self,
        credit: RequestCredit,
        request: wire::StartPutRequest,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::StartPutRequest(request))
    }
    pub fn commit(
        &self,
        credit: RequestCredit,
        request: wire::CommitRequest,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::CommitRequest(request))
    }
    pub fn abort_put(
        &self,
        credit: RequestCredit,
        request: wire::AbortPutRequest,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::AbortPutRequest(request))
    }
    pub fn start_get(
        &self,
        credit: RequestCredit,
        request: wire::StartGetRequest,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::StartGetRequest(request))
    }
    pub fn clear(
        &self,
        credit: RequestCredit,
        request: wire::ClearRequest,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::ClearRequest(request))
    }
    pub fn size_query(
        &self,
        credit: RequestCredit,
        request: wire::SizeQueryRequest,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::SizeQueryRequest(request))
    }
    pub fn stable_metadata_query(
        &self,
        credit: RequestCredit,
        request: wire::StableMetadataQueryRequest,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared.submit(
            credit,
            wire::message::Payload::StableMetadataQueryRequest(request),
        )
    }
    pub fn completion(
        &self,
        credit: RequestCredit,
        request: wire::CompletionNotif,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::Completion(request))
    }
    /// Append to the previous GET completion only while it is still the last
    /// queued frame. Its original enqueue already woke the worker.
    pub(crate) fn queue_completion_record(
        &self,
        credit: RequestCredit,
        record: wire::CompletionRecord,
        previous: Option<RequestSeq>,
    ) -> Result<CompletionSubmission, SubmitError> {
        let mut state = self.shared.lock();
        let maximum = state.max_send_frame_bytes;
        if let Some(sequence) = previous
            && self.shared.check_credit(&state, &credit).is_ok()
            && let Some(message) = state.outgoing.back_mut()
            && message.credit.is_some()
            && message.message.sequence == sequence.get()
            && message.append_completion(record, maximum)
        {
            return Ok(CompletionSubmission::Appended { sequence, credit });
        }

        let request = wire::CompletionNotif {
            completions: vec![record],
        };
        self.shared
            .submit_locked(state, credit, wire::message::Payload::Completion(request))
            .map(CompletionSubmission::Queued)
    }

    pub fn write_failed(
        &self,
        credit: RequestCredit,
        request: wire::WriteFailed,
    ) -> Result<RequestSeq, SubmitError> {
        self.shared
            .submit(credit, wire::message::Payload::WriteFailed(request))
    }
}

/// Requests dequeued by business threads. Responders are consumed by respond()
/// or reject(); a dropped unused responder generates GenericResponse::DROPPED.
#[derive(Debug)]
pub struct IncomingRequest<T, R> {
    pub request_id: RequestId,
    pub payload: T,
    pub responder: Responder<R>,
}

#[derive(Debug)]
pub enum IncomingMessage {
    InstallReadFence(IncomingRequest<wire::InstallReadFence, wire::ReadFenceInstalled>),
    ResolveReadFence(IncomingRequest<wire::ResolveReadFence, wire::ReadFenceResolved>),
    ReleaseAuthorization(IncomingRequest<wire::ReleaseAuthorization, wire::GenericResponse>),
}

/// Cloneable multi-consumer incoming request queue.
#[derive(Clone, Debug)]
pub struct IncomingQueue {
    shared: Arc<Shared>,
}

impl IncomingQueue {
    pub fn try_recv(&self) -> Result<IncomingMessage, TryRecvError> {
        let mut state = self.shared.lock();
        if let Some(message) = state.incoming_requests.pop_front() {
            return Ok(message);
        }
        Err(if state.closed || state.inline_delivery {
            TryRecvError::Disconnected
        } else {
            TryRecvError::Empty
        })
    }

    /// Blocks a plain business thread. Returns None after shutdown or selection of inline delivery.
    pub fn blocking_recv(&self) -> Option<IncomingMessage> {
        let mut state = self.shared.lock();
        loop {
            if let Some(message) = state.incoming_requests.pop_front() {
                return Some(message);
            }
            if state.closed || state.inline_delivery {
                return None;
            }
            state = self
                .shared
                .request_ready
                .wait(state)
                .expect("RPC queue state poisoned");
        }
    }
}

/// Cloneable multi-consumer response queue containing validated replies and credits.
/// RegisterResponse uses envelope session/sequence zero; its body grants the new
/// session. Completed operation responses remain drainable across session
/// replacement and shutdown. At most one registration notification is retained.
#[derive(Clone, Debug)]
pub struct ResponseQueue {
    shared: Arc<Shared>,
}

impl ResponseQueue {
    pub fn try_recv(&self) -> Result<IncomingResponse, TryRecvError> {
        let mut state = self.shared.lock();
        if let Some(message) = state.pop_response() {
            return Ok(message);
        }
        Err(if state.closed || state.inline_delivery {
            TryRecvError::Disconnected
        } else {
            TryRecvError::Empty
        })
    }

    pub fn blocking_recv(&self) -> Option<IncomingResponse> {
        let mut state = self.shared.lock();
        loop {
            if let Some(message) = state.pop_response() {
                return Some(message);
            }
            if state.closed || state.inline_delivery {
                return None;
            }
            state = self
                .shared
                .response_ready
                .wait(state)
                .expect("RPC queue state poisoned");
        }
    }
}

/// A one-use response handle. Sending an oversized or invalid response returns
/// an error and queues GenericResponse::FAILURE instead. Old-session responses
/// are discarded; dropping stale handles does not send DROPPED on the new session.
/// A full outgoing queue requests connection closure and returns NotConnected.
#[derive(Debug)]
pub struct Responder<T> {
    request_id: RequestId,
    kind: RequestKind,
    session: Arc<Session>,
    shared: Weak<Shared>,
    wrap: fn(T) -> wire::message::Payload,
    used: bool,
}

impl<T> Responder<T> {
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    pub fn is_valid(&self) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let state = shared.lock();
        !state.closed
            && state.disconnect_reason.is_none()
            && state
                .session
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &self.session))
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
        let result = shared.respond(&self.session, self.request_id, self.kind, payload);
        if let Err(
            error @ (RpcError::MessageTooLarge { .. } | RpcError::UnexpectedResponse { .. }),
        ) = &result
        {
            let failure = wire::GenericResponse {
                code: wire::GenericResponseCode::Failure as i32,
                reason: String::new(),
            };
            let fallback_result = shared.respond(
                &self.session,
                self.request_id,
                self.kind,
                wire::message::Payload::GenericResponse(failure),
            );
            tracing::error!(
                rpc_session = self.request_id.session_id().get(),
                request_seq = self.request_id.sequence().get(),
                %error,
                fallback_queued = fallback_result.is_ok(),
                fallback_queue_error = fallback_result.as_ref().err().map(tracing::field::display),
                "invalid business response"
            );
            if fallback_result.is_err() {
                // Even the fallback can exceed a very small frame limit.
                // Recovery must not depend on a response that cannot be sent.
                shared.request_disconnect(&self.session);
            }
        }
        result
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
        // The session check is inside respond(), synchronized with queue purging.
        let response = wire::GenericResponse {
            code: wire::GenericResponseCode::Dropped as i32,
            reason: String::new(),
        };
        match shared.respond(
            &self.session,
            self.request_id,
            self.kind,
            wire::message::Payload::GenericResponse(response),
        ) {
            Ok(()) => {
                tracing::error!(
                    rpc_session = self.request_id.session_id().get(),
                    request_seq = self.request_id.sequence().get(),
                    "DROPPED response queued for an unanswered business request"
                )
            }
            Err(RpcError::Stopped | RpcError::NotConnected | RpcError::StaleSession { .. }) => {}
            Err(error) => {
                tracing::error!(
                    rpc_session = self.request_id.session_id().get(),
                    request_seq = self.request_id.sequence().get(),
                    %error,
                    "DROPPED response for an unanswered business request could not be queued; reconnecting"
                );
                shared.request_disconnect(&self.session);
            }
        }
    }
}

/// Owns the worker thread. Construction is local; start() supplies the immutable
/// registration snapshot. Shutdown cancels I/O and joins the thread.
#[derive(Debug)]
pub struct Rpc {
    shared: Arc<Shared>,
    client_id: String,
    state: watch::Sender<ConnectionState>,
    shutdown: Option<oneshot::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl Rpc {
    pub fn new(mut config: RpcConfig) -> Result<Self, RpcConfigError> {
        if let Err(error) = config.validate() {
            tracing::error!(manager_addr = %config.manager_addr, %error, "RPC configuration rejected");
            return Err(error);
        }
        config.read_ahead_bytes = normalize_read_ahead_bytes(config.read_ahead_bytes)?;
        config.send_batch_bytes = normalize_send_batch_bytes(config.send_batch_bytes)?;
        let client_id = crate::new_instance_id(config.client_id_suffix.as_deref());
        let (state, _) = watch::channel(ConnectionState::NotStarted);
        let outgoing_queue_capacity = config
            .outgoing_queue_capacity()
            .expect("validated NSClient RPC outgoing queue capacity");
        Ok(Self {
            shared: Arc::new(Shared {
                credit_pool: CreditPool::new(
                    config.incoming_response_queue_capacity,
                    config.incoming_response_queue_capacity,
                ),
                config,
                outgoing_queue_capacity,
                state: Mutex::new(QueueState::default()),
                request_ready: Condvar::new(),
                response_ready: Condvar::new(),
                wake: Notify::new(),
            }),
            client_id,
            state,
            shutdown: None,
            worker: None,
        })
    }
    pub fn config(&self) -> &RpcConfig {
        &self.shared.config
    }
    /// Temporary queue-affinity identity, fixed at construction and reused on reconnect.
    pub fn client_id(&self) -> &str {
        &self.client_id
    }
    pub fn client(&self) -> RpcClient {
        RpcClient {
            shared: self.shared.clone(),
        }
    }
    /// Queue handles report disconnection when the worker uses inline delivery.
    pub fn incoming_requests(&self) -> IncomingQueue {
        IncomingQueue {
            shared: self.shared.clone(),
        }
    }
    /// Queue handles report disconnection when the worker uses inline delivery.
    pub fn incoming_responses(&self) -> ResponseQueue {
        ResponseQueue {
            shared: self.shared.clone(),
        }
    }
    pub fn connection_state(&self) -> ConnectionState {
        *self.state.borrow()
    }
    pub fn subscribe_connection_state(&self) -> ConnectionObserver {
        ConnectionObserver {
            receiver: self.state.subscribe(),
        }
    }

    pub fn start(&mut self, registration: wire::RegisterRequest) -> Result<(), RpcLifecycleError> {
        self.start_with_handler(registration, None)
    }

    pub(crate) fn start_with_handler(
        &mut self,
        mut registration: wire::RegisterRequest,
        handler: Option<Arc<dyn InboundHandler>>,
    ) -> Result<(), RpcLifecycleError> {
        if self.worker.is_some() || self.connection_state() != ConnectionState::NotStarted {
            tracing::error!(manager_addr = %self.config().manager_addr, state = ?self.connection_state(), "RPC instance cannot be started again");
            return Err(RpcLifecycleError::AlreadyStarted);
        }
        let expected = u32::from(PROTOCOL_VERSION.get());
        if registration.protocol_version != expected {
            tracing::error!(
                manager_addr = %self.config().manager_addr,
                protocol_version = registration.protocol_version,
                supported_protocol_version = expected,
                "registration protocol version rejected"
            );
            return Err(RpcLifecycleError::RegistrationVersion {
                actual: registration.protocol_version,
                expected,
            });
        }
        registration.incoming_request_queue_capacity =
            self.config().incoming_request_queue_capacity as u64;
        registration.max_frame_bytes = self.config().max_frame_bytes as u32;
        registration.client_id = self.client_id.clone();
        let registration = wire::Message {
            session_id: 0,
            sequence: 0,
            payload: Some(wire::message::Payload::RegisterRequest(registration)),
        };
        let size = registration.encoded_len();
        if size > self.config().max_frame_bytes {
            tracing::error!(
                manager_addr = %self.config().manager_addr,
                size_bytes = size,
                max_frame_bytes = self.config().max_frame_bytes,
                "registration exceeds the frame limit"
            );
            return Err(RpcLifecycleError::RegistrationTooLarge {
                size,
                maximum: self.config().max_frame_bytes,
            });
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| {
                tracing::error!(manager_addr = %self.config().manager_addr, %error, "RPC runtime creation failed");
                RpcLifecycleError::Runtime(error)
            })?;
        let shared = self.shared.clone();
        let state = self.state.clone();
        let dispatcher = tracing::dispatcher::get_default(Clone::clone);
        let (shutdown, mut stopped) = oneshot::channel();
        if handler.is_some() {
            // Handles may already be waiting if obtained before start.
            shared.lock().inline_delivery = true;
            shared.request_ready.notify_all();
            shared.response_ready.notify_all();
        }
        let worker = thread::Builder::new()
            .name("nixl-store-rpc".to_owned())
            .spawn(move || {
                tracing::dispatcher::with_default(&dispatcher, || {
                    let guard = StoppedState {
                        handler,
                        shared: shared.clone(),
                        state: state.clone(),
                    };
                    tracing::info!(manager_addr = %shared.config.manager_addr, "RPC worker started");
                    runtime.block_on(async {
                        tokio::select! {
                            biased;
                            _ = &mut stopped => {}
                            _ = run_connections(&shared, &state, &registration, guard.handler.as_deref()) => {}
                        }
                    })
                });
            })
            .map_err(|error| {
                tracing::error!(manager_addr = %self.config().manager_addr, %error, "RPC worker thread creation failed");
                self.shared.close();
                self.state.send_replace(ConnectionState::Stopped);
                RpcLifecycleError::ThreadSpawn(error)
            })?;
        self.shutdown = Some(shutdown);
        self.worker = Some(worker);
        Ok(())
    }

    pub fn shutdown(&mut self) -> Result<(), RpcLifecycleError> {
        let stopping = self.connection_state() != ConnectionState::Stopped;
        if stopping {
            tracing::info!(manager_addr = %self.config().manager_addr, state = ?self.connection_state(), "RPC shutdown requested");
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
        self.state.send_replace(ConnectionState::Stopped);
        result.map_err(|_| {
            tracing::error!(manager_addr = %self.config().manager_addr, "RPC worker thread panicked");
            RpcLifecycleError::ThreadPanicked
        })?;
        if stopping {
            tracing::info!(manager_addr = %self.config().manager_addr, "RPC stopped");
        }
        Ok(())
    }
}

impl Drop for Rpc {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

struct StoppedState {
    handler: Option<Arc<dyn InboundHandler>>,
    shared: Arc<Shared>,
    state: watch::Sender<ConnectionState>,
}
impl Drop for StoppedState {
    fn drop(&mut self) {
        self.shared.close();
        self.state.send_replace(ConnectionState::Stopped);
        if let Some(handler) = &self.handler {
            handler.stopped();
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum ConnectionError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Frame(#[from] FrameError),
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error("{0} timed out")]
    Timeout(&'static str),
    #[error("disconnected by business logic")]
    DisconnectRequested,
    #[error("{0}")]
    State(String),
}

async fn run_connections(
    shared: &Arc<Shared>,
    state: &watch::Sender<ConnectionState>,
    registration: &wire::Message,
    handler: Option<&dyn InboundHandler>,
) {
    loop {
        let result = run_connection(shared, state, registration, handler).await;
        let stop = !shared.config.reconnect_after_registration && shared.lock().session.is_some();
        match result {
            Err(ConnectionError::DisconnectRequested) => {
                tracing::info!(manager_addr = %shared.config.manager_addr,
                    "connection closed by business logic");
            }
            Err(error) => {
                let phase = *state.borrow();
                tracing::error!(manager_addr = %shared.config.manager_addr, ?phase, %error, retry = !stop, "connection failed");
            }
            Ok(()) => {}
        }
        if stop {
            tracing::error!(manager_addr = %shared.config.manager_addr,
                "registered connection ended; recovery is disabled");
            break;
        }
        state.send_replace(ConnectionState::Retrying);
        tracing::debug!(manager_addr = %shared.config.manager_addr, delay = ?shared.config.reconnect_delay, "reconnect scheduled");
        time::sleep(shared.config.reconnect_delay).await;
    }
}

async fn run_connection(
    shared: &Arc<Shared>,
    state: &watch::Sender<ConnectionState>,
    registration: &wire::Message,
    handler: Option<&dyn InboundHandler>,
) -> Result<(), ConnectionError> {
    let config = &shared.config;
    state.send_replace(ConnectionState::Connecting);
    tracing::debug!(manager_addr = %config.manager_addr, timeout = ?config.connect_timeout, "connecting to Manager");
    let socket = if config.manager_addr.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    let tcp_options = config.tcp_options();
    tcp_options.apply_buffers(&SockRef::from(&socket))?;
    let stream = time::timeout(config.connect_timeout, socket.connect(config.manager_addr))
        .await
        .map_err(|_| ConnectionError::Timeout("TCP connect"))??;
    tracing::info!(
        manager_addr = %config.manager_addr,
        local_addr = stream.local_addr().ok().map(tracing::field::display),
        "connected to Manager"
    );
    tcp_options.apply_stream_options(&stream)?;
    state.send_replace(ConnectionState::Registering);
    tracing::debug!(manager_addr = %config.manager_addr, timeout = ?config.register_timeout, "registering with Manager");
    let mut reader = FrameReader::new(config.max_frame_bytes).map_err(FrameError::InvalidLimit)?;
    let (response, registered, limits) = time::timeout(
        config.register_timeout,
        register(&stream, &mut reader, registration, config),
    )
    .await
    .map_err(|_| ConnectionError::Timeout("registration"))??;
    reader
        .enable_read_ahead(config.read_ahead_bytes)
        .map_err(FrameError::InvalidLimit)?;
    let session = activate(
        shared,
        response,
        &registered,
        limits.max_send_frame_bytes,
        handler,
    )?;
    state.send_replace(ConnectionState::Active {
        peer_id: PeerId::new(registered.peer_id),
        session_id: session.id,
    });
    tracing::info!(manager_addr = %config.manager_addr, peer_id = registered.peer_id, rpc_session = session.id.get(), "registration completed");
    active_connection(&stream, &mut reader, shared, session, limits, handler).await
}

fn activate(
    shared: &Arc<Shared>,
    response: wire::Message,
    registered: &wire::Registered,
    max_send_frame_bytes: usize,
    handler: Option<&dyn InboundHandler>,
) -> Result<Arc<Session>, ConnectionError> {
    let session = Arc::new(Session {
        id: RpcSessionId::new(registered.session_id),
    });
    let (old_requests, previous_session, counts, inline_registration) = {
        let mut state = shared.lock();
        if state
            .session
            .as_ref()
            .is_some_and(|old| old.id == session.id)
        {
            // TODO: Resume/rejoin will define how existing session work continues.
            return Err(ConnectionError::State(
                "same-session reconnect is not implemented".to_owned(),
            ));
        }
        let counts = (
            state.incoming_requests.len(),
            state.outgoing.len(),
            state.in_flight_requests.len(),
        );
        let previous_session = state.session.as_ref().map(|old| old.id);
        state.install_session(session.clone(), max_send_frame_bytes);
        let old_requests = std::mem::take(&mut state.incoming_requests);
        // Replace only obsolete registration notifications. Completed operation
        // responses keep their queue order and continue to consume response credit.
        state
            .incoming_responses
            .retain(|response| !is_registration_response(&response.message));
        state.outgoing.clear();
        state.in_flight_requests.clear();
        state.disconnect_reason = None;
        let registration = IncomingResponse {
            message: response,
            credit: None,
        };
        let inline = if let Some(handler) = handler {
            Some((handler, registration))
        } else {
            state.incoming_responses.push_back(registration);
            None
        };
        (old_requests, previous_session, counts, inline)
    };
    // Dropping queued old requests must not enqueue DROPPED on the new session.
    drop(old_requests);
    if counts != (0, 0, 0) {
        tracing::error!(
            previous_rpc_session = previous_session.map(RpcSessionId::get),
            rpc_session = session.id.get(),
            requests = counts.0,
            outgoing = counts.1,
            in_flight_requests = counts.2,
            "new session discarded unfinished work"
        );
    }
    if let Some((handler, response)) = inline_registration {
        handler.response(response);
    } else {
        shared.response_ready.notify_all();
    }
    Ok(session)
}

async fn register(
    stream: &TcpStream,
    reader: &mut FrameReader,
    registration: &wire::Message,
    config: &RpcConfig,
) -> Result<(wire::Message, wire::Registered, ConnectionLimits), ConnectionError> {
    // The peer's receive limit is unknown until it replies. The first request
    // uses our configured limit and must also fit the Manager's receive limit.
    let mut frame = OutgoingFrame::encode(registration, config.max_frame_bytes)?;
    send_frame(stream, &mut frame).await?;
    let message = receive_frame(stream, reader).await?;
    if validate_message(&message, Endpoint::Manager)? != MessageKind::RegisterResponse {
        return Err(ConnectionError::State(
            "expected RegisterResponse".to_owned(),
        ));
    }
    let Some(wire::message::Payload::RegisterResponse(response)) = &message.payload else {
        unreachable!()
    };
    if response.protocol_version != u32::from(PROTOCOL_VERSION.get()) {
        return Err(ConnectionError::State(format!(
            "unsupported Manager protocol version {}; supported version is {}",
            response.protocol_version,
            PROTOCOL_VERSION.get(),
        )));
    }
    match &response.outcome {
        Some(wire::register_response::Outcome::Registered(registered))
            if registered.peer_id != 0 && registered.session_id != 0 =>
        {
            let peer_capacity = response.incoming_request_queue_capacity;
            let effective =
                effective_in_flight_limit(config.max_in_flight_requests, peer_capacity)?;
            let max_send_frame_bytes =
                effective_frame_limit(config.max_frame_bytes, response.max_frame_bytes)?;
            if peer_capacity != config.max_in_flight_requests as u64 {
                tracing::warn!(manager_addr = %config.manager_addr, rpc_session = registered.session_id,
                    configured = config.max_in_flight_requests, peer_capacity, effective,
                    "in-flight limits differ; using the minimum");
            }
            if response.max_frame_bytes as usize != config.max_frame_bytes {
                tracing::warn!(manager_addr = %config.manager_addr, rpc_session = registered.session_id,
                    local_receive_limit_bytes = config.max_frame_bytes,
                    peer_receive_limit_bytes = response.max_frame_bytes,
                    effective_send_limit_bytes = max_send_frame_bytes,
                    "frame limits differ; using the minimum for sends");
            }
            let registered = *registered;
            Ok((
                message,
                registered,
                ConnectionLimits {
                    max_in_flight_requests: effective,
                    max_send_frame_bytes,
                },
            ))
        }
        Some(wire::register_response::Outcome::Registered(_)) => Err(ConnectionError::State(
            "Registered must contain a nonzero peer and session ID".to_owned(),
        )),
        Some(wire::register_response::Outcome::Rejected(rejected)) => {
            Err(ConnectionError::State(format!(
                "registration rejected (code {}): {}",
                rejected.code, rejected.reason
            )))
        }
        Some(wire::register_response::Outcome::ReRegisterPool(_)) => {
            // TODO: Obtain new pool metadata and implement re-registration later.
            Err(ConnectionError::State(
                "pool re-registration is not implemented".to_owned(),
            ))
        }
        None => Err(ConnectionError::State(
            "RegisterResponse has no outcome".to_owned(),
        )),
    }
}

async fn active_connection(
    stream: &TcpStream,
    reader: &mut FrameReader,
    shared: &Arc<Shared>,
    session: Arc<Session>,
    limits: ConnectionLimits,
    handler: Option<&dyn InboundHandler>,
) -> Result<(), ConnectionError> {
    let config = &shared.config;
    let start = time::Instant::now()
        .checked_add(config.heartbeat_interval)
        .ok_or_else(|| ConnectionError::State("heartbeat deadline out of range".to_owned()))?;
    let mut heartbeat = time::interval_at(start, config.heartbeat_interval);
    heartbeat.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    let mut writing = OutgoingBatch::new(config.send_batch_bytes, config.send_batch_frames);
    let mut queued = Vec::new();
    let mut written_requests = Vec::new();
    loop {
        tokio::task::consume_budget().await;
        let can_write = {
            let state = shared.lock();
            state.check_disconnect()?;
            !writing.is_empty()
                || state.outgoing.iter().any(|message| {
                    message.credit.is_none()
                        || state.in_flight_requests.len() < limits.max_in_flight_requests
                })
        };
        tokio::select! {
            message = receive_frame(stream, reader) => {
                receive_turn(message, reader, shared, &session, handler)?;
            }
            ready = stream.writable(), if can_write => {
                ready?;
                {
                    let mut state = shared.lock();
                    state.check_disconnect()?;
                    if writing.is_empty() {
                        let available_requests = limits.max_in_flight_requests - state.in_flight_requests.len();
                        take_send_batch(
                            &mut state.outgoing,
                            &mut queued,
                            available_requests,
                            writing.budget(),
                            |message| (message.payload_bytes, message.credit.is_some()),
                        );
                    }
                }
                for outgoing in queued.drain(..) {
                    let request = if let Some(credit) = outgoing.credit {
                        let MessageKind::Request(kind) = validate_message(&outgoing.message, Endpoint::NsClient)? else {
                            unreachable!("outgoing request has a request payload");
                        };
                        Some((outgoing.message.sequence, SentRequest { kind, credit }))
                    } else {
                        None
                    };
                    writing.append_sized(&outgoing.message, outgoing.payload_bytes, limits.max_send_frame_bytes, request)?;
                }
                writing.write_once(|bytes| stream.try_write(bytes))?;
                for (sequence, request) in std::iter::from_fn(|| writing.pop_completed()).flatten() {
                    tracing::trace!(rpc_session = session.id.get(), request_seq = sequence, "Manager request written");
                    written_requests.push((sequence, request));
                }
                if !written_requests.is_empty() {
                    let mut state = shared.lock();
                    for (sequence, request) in written_requests.drain(..) {
                        let previous = state.in_flight_requests.insert(sequence, request);
                        debug_assert!(previous.is_none());
                    }
                    debug_assert!(state.in_flight_requests.len() <= limits.max_in_flight_requests);
                }
            }
            _ = shared.wake.notified() => {},
            _ = heartbeat.tick() => tracing::debug!(session_id = ?session.id, "TODO: heartbeat message is not defined"),
        }
    }
}

/// Delivers the first frame and a bounded number of complete buffered frames.
fn receive_turn(
    first: Result<wire::Message, FrameError>,
    reader: &mut FrameReader,
    shared: &Arc<Shared>,
    session: &Arc<Session>,
    handler: Option<&dyn InboundHandler>,
) -> Result<(), ConnectionError> {
    let received = (|| {
        let mut message = first?;
        let limit = shared.config.receive_batch_frames;
        for count in 1..=limit {
            let kind = validate_message(&message, Endpoint::Manager)?;
            if message.session_id != session.id.get() {
                return Err(ConnectionError::State(
                    "message session differs from active session".to_owned(),
                ));
            }
            match kind {
                MessageKind::Request(kind) => {
                    receive_request(shared, session, message, kind, handler)?
                }
                MessageKind::Response(_) | MessageKind::GenericResponse => {
                    receive_response(shared, message, handler)?
                }
                _ => {
                    return Err(ConnectionError::State(
                        "unexpected registration in active session".to_owned(),
                    ));
                }
            }
            if count == limit {
                break;
            }
            let Some(buffered) = reader.next_buffered()? else {
                break;
            };
            message = buffered;
        }
        Ok(())
    })();
    if received.is_err() {
        // An inline handler can request a disconnect before the next frame is decoded.
        shared.lock().check_disconnect()?;
    }
    received
}

fn receive_response(
    shared: &Shared,
    message: wire::Message,
    handler: Option<&dyn InboundHandler>,
) -> Result<(), ConnectionError> {
    let mut state = shared.lock();
    state.check_disconnect()?;
    if state.queued_responses >= shared.config.incoming_response_queue_capacity {
        return Err(ConnectionError::State(
            "incoming response queue overflow".to_owned(),
        ));
    }
    let Entry::Occupied(entry) = state.in_flight_requests.entry(message.sequence) else {
        return Err(ConnectionError::State(format!(
            "response sequence {} has no in-flight request",
            message.sequence
        )));
    };
    let kind = entry.get().kind;
    if !message
        .payload
        .as_ref()
        .is_some_and(|payload| kind.accepts_response(payload))
    {
        return Err(ConnectionError::State(format!(
            "response sequence {} does not match its {:?} request",
            message.sequence, kind,
        )));
    }
    let sent = entry.remove();
    let (rpc_session, request_seq) = (message.session_id, message.sequence);
    let response = IncomingResponse {
        message,
        credit: Some(sent.credit),
    };
    if let Some(handler) = handler {
        drop(state);
        tracing::trace!(rpc_session, request_seq, "Manager response read");
        handler.response(response);
    } else {
        state.queued_responses += 1;
        state.incoming_responses.push_back(response);
        drop(state);
        tracing::trace!(rpc_session, request_seq, "Manager response read");
        shared.response_ready.notify_one();
    }
    Ok(())
}

fn receive_request(
    shared: &Arc<Shared>,
    session: &Arc<Session>,
    message: wire::Message,
    kind: RequestKind,
    handler: Option<&dyn InboundHandler>,
) -> Result<(), ConnectionError> {
    let id = RequestId::try_new(session.id, RequestSeq::new(message.sequence))?;
    let payload = message.payload.expect("validated request payload");
    let mut state = shared.lock();
    state.check_disconnect()?;
    if state.incoming_requests.len() >= shared.config.incoming_request_queue_capacity {
        return Err(ConnectionError::State(
            "incoming request queue overflow".to_owned(),
        ));
    }
    let incoming = match payload {
        wire::message::Payload::InstallReadFence(payload) => {
            IncomingMessage::InstallReadFence(shared.request(
                session,
                id,
                kind,
                payload,
                wire::message::Payload::ReadFenceInstalled,
            ))
        }
        wire::message::Payload::ResolveReadFence(payload) => {
            IncomingMessage::ResolveReadFence(shared.request(
                session,
                id,
                kind,
                payload,
                wire::message::Payload::ReadFenceResolved,
            ))
        }
        wire::message::Payload::ReleaseAuthorization(payload) => {
            IncomingMessage::ReleaseAuthorization(shared.request(
                session,
                id,
                kind,
                payload,
                wire::message::Payload::GenericResponse,
            ))
        }
        _ => {
            return Err(ConnectionError::State(
                "unsupported Manager request".to_owned(),
            ));
        }
    };
    if let Some(handler) = handler {
        drop(state);
        handler.request(incoming);
    } else {
        state.incoming_requests.push_back(incoming);
        drop(state);
        shared.request_ready.notify_one();
    }
    Ok(())
}

/// Identity of a session request, scoped to its originating endpoint.
/// Registration is excluded because it uses sequence zero.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RequestId {
    session_id: RpcSessionId,
    sequence: RequestSeq,
}

impl RequestId {
    pub fn try_new(session_id: RpcSessionId, sequence: RequestSeq) -> Result<Self, ProtocolError> {
        if session_id.get() == 0 {
            return Err(ProtocolError::ZeroSessionId);
        }
        if sequence.get() == 0 {
            return Err(ProtocolError::ZeroSequence);
        }
        Ok(Self {
            session_id,
            sequence,
        })
    }

    pub const fn session_id(self) -> RpcSessionId {
        self.session_id
    }

    pub const fn sequence(self) -> RequestSeq {
        self.sequence
    }
}

/// Local request-submission and response errors. Accepted requests complete
/// through the response queue; session replacement abandons old operations.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RpcError {
    #[error("request credit belongs to another RPC instance")]
    InvalidCredit,
    #[error("RPC request admission capacity is exhausted")]
    Overloaded,
    #[error("RPC module has no registered session")]
    NotConnected,
    #[error("RPC module is stopped")]
    Stopped,
    #[error("stale RPC session {actual:?}; current session is {expected:?}")]
    StaleSession {
        expected: RpcSessionId,
        actual: RpcSessionId,
    },
    #[error("RPC response does not match the {expected:?} request")]
    UnexpectedResponse { expected: RequestKind },
    #[error("RPC payload length {size} exceeds send limit {maximum}")]
    MessageTooLarge { size: usize, maximum: usize },
}

#[cfg(test)]
#[path = "../tests/common/rpc_admission.rs"]
mod admission_tests;
