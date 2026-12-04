// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque, hash_map::Entry};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::net::SocketAddr;
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

#[cfg(not(feature = "send-queue-diagnostics"))]
use nixl_store_rpc::take_send_batch;
use nixl_store_rpc::{ConnectionLimits, CreditPool, MessageKind, SendBudget};
#[cfg(feature = "send-queue-diagnostics")]
use nixl_store_rpc::{SendQueueDiagnostics, take_send_batch_with_diagnostics as take_send_batch};
use nixl_store_types::internal::{PeerId, RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;
use tokio::sync::{Notify, oneshot};

use super::config::LIFECYCLE_SLOTS_PER_CLIENT;
use super::transport::ConnectionError;
use super::{
    Disconnected, IncomingMessage, IncomingRequest, IncomingResponse, Peer, RegistrationDecision,
    RegistrationRequest, RegistrationResponder, RequestCredit, RequestId, RequestKind, Responder,
    RpcConfig, RpcError, SubmitError,
};

#[derive(Debug)]
pub(super) struct OutgoingMessage {
    pub message: wire::Message,
    pub credit: Option<RequestCredit>,
    /// Encoded length of `message`, measured when queued and reused by the send batch.
    pub payload_bytes: usize,
}

#[derive(Debug)]
struct SentRequest {
    kind: RequestKind,
    credit: RequestCredit,
}

/// Logical session identity, independent of its current TCP attachment.
#[derive(Debug)]
pub(super) struct Session {
    pub id: RpcSessionId,
}

/// Local attachment identity. Cleanup from an old socket cannot affect a newer one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ConnectionId {
    pub session_id: RpcSessionId,
    generation: u64,
}

#[derive(Clone, Copy, Debug)]
enum DisconnectReason {
    Business,
    UnsendableResponse,
    OutgoingOverflow,
}

#[derive(Debug)]
struct Connection {
    id: ConnectionId,
    session: Arc<Session>,
    peer_id: Option<PeerId>,
    remote_addr: SocketAddr,
    // Assigned only after RegisterRequest reaches business logic.
    queue_index: Option<usize>,
    // Outgoing limits negotiated for this TCP connection.
    limits: ConnectionLimits,
    incoming_requests: usize,
    // Includes requests staged for writing until their last byte is sent.
    queued_requests: usize,
    // Fully written requests awaiting a matching response, bounded by the effective limit.
    in_flight_requests: HashMap<u64, SentRequest>,
    // Each connection currently starts a fresh session.
    next_sequence: u64,
    outgoing: VecDeque<OutgoingMessage>,
    wake: Arc<Notify>,
    disconnect_reason: Option<DisconnectReason>,
}

#[derive(Debug, Default)]
struct State {
    next_session: u64,
    next_connection: u64,
    connections: HashMap<RpcSessionId, Connection>,
    peers: HashMap<PeerId, RpcSessionId>,
    incoming_requests: Vec<RequestQueue>,
    incoming_responses: VecDeque<IncomingResponse>,
    #[cfg(feature = "send-queue-diagnostics")]
    send_queue_diagnostics: SendQueueDiagnostics,
    // Consumers blocked on response_ready. std's Condvar notification always
    // makes a futex syscall, so frame delivery notifies only when one waits.
    response_waiters: usize,
    closed: bool,
}

#[derive(Debug, Default)]
struct RequestQueue {
    messages: VecDeque<IncomingMessage>,
    // Forwarded registrations, including disconnected clients until their
    // Disconnected event is dequeued. Each owns a full window and lifecycle space.
    client_slots: usize,
    // The consumer blocked on this queue's request_ready, if any.
    waiters: usize,
}

#[derive(Debug)]
pub(super) struct Shared {
    pub config: RpcConfig,
    request_queue_capacity: usize,
    outgoing_queue_capacity: usize,
    credits: Arc<CreditPool>,
    state: Mutex<State>,
    request_ready: Vec<Condvar>,
    response_ready: Condvar,
    response_notify: Notify,
}

struct RemovedConnection {
    peer_id: Option<PeerId>,
    session_id: RpcSessionId,
    remote_addr: SocketAddr,
    reason: String,
    discarded: Vec<IncomingMessage>,
    wake: Arc<Notify>,
    queued_requests: usize,
    in_flight_requests: usize,
    queue_index: Option<usize>,
}

impl Shared {
    pub fn new(config: RpcConfig) -> Self {
        let request_queue_capacity = config
            .incoming_request_queue_capacity()
            .expect("validated Manager RPC request queue capacity");
        let outgoing_queue_capacity = config
            .outgoing_queue_capacity()
            .expect("validated Manager RPC outgoing queue capacity");
        let incoming_requests = (0..config.incoming_request_queue_count)
            .map(|_| RequestQueue::default())
            .collect();
        let request_ready = (0..config.incoming_request_queue_count)
            .map(|_| Condvar::new())
            .collect();
        let credits = CreditPool::new(
            config.incoming_response_queue_capacity,
            config.per_peer_response_queue_capacity,
        );
        Self {
            config,
            request_queue_capacity,
            outgoing_queue_capacity,
            credits,
            state: Mutex::new(State {
                next_session: 1,
                next_connection: 1,
                incoming_requests,
                ..State::default()
            }),
            request_ready,
            response_ready: Condvar::new(),
            response_notify: Notify::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("Manager RPC queue state poisoned")
    }

    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    fn request_slot_available(&self, queue: &RequestQueue) -> bool {
        queue.messages.len() < self.request_queue_capacity
    }

    pub fn add_connection(
        &self,
        remote_addr: SocketAddr,
    ) -> Result<(ConnectionId, Arc<Notify>), ConnectionError> {
        let mut state = self.lock();
        if state.closed || state.connections.len() >= self.config.max_connections {
            return Err(ConnectionError::State(
                "connection admission capacity exhausted".to_owned(),
            ));
        }
        let session = RpcSessionId::new(state.next_session);
        state.next_session = state
            .next_session
            .checked_add(1)
            .ok_or_else(|| ConnectionError::State("RPC session ID space exhausted".to_owned()))?;
        let generation = state.next_connection;
        state.next_connection = state.next_connection.checked_add(1).ok_or_else(|| {
            ConnectionError::State("RPC connection ID space exhausted".to_owned())
        })?;
        let id = ConnectionId {
            session_id: session,
            generation,
        };
        let wake = Arc::new(Notify::new());
        state.connections.insert(
            session,
            Connection {
                id,
                session: Arc::new(Session { id: session }),
                peer_id: None,
                remote_addr,
                queue_index: None,
                limits: ConnectionLimits {
                    max_in_flight_requests: 0,
                    max_send_frame_bytes: self.config.max_frame_bytes,
                },
                incoming_requests: 0,
                queued_requests: 0,
                in_flight_requests: HashMap::new(),
                next_sequence: 1,
                outgoing: VecDeque::new(),
                wake: wake.clone(),
                disconnect_reason: None,
            },
        );
        Ok((id, wake))
    }

    pub fn registration_is_current(&self, id: ConnectionId) -> bool {
        self.check_registration(id).is_ok()
    }

    pub fn check_registration(&self, id: ConnectionId) -> Result<(), RpcError> {
        let state = self.lock();
        if state.closed {
            return Err(RpcError::Stopped);
        }
        match state.connections.get(&id.session_id) {
            Some(connection) if connection.id == id && connection.peer_id.is_none() => Ok(()),
            _ => Err(RpcError::NotConnected),
        }
    }

    pub fn enqueue_registration(
        self: &Arc<Self>,
        id: ConnectionId,
        payload: wire::RegisterRequest,
        limits: ConnectionLimits,
        reply: oneshot::Sender<RegistrationDecision>,
    ) -> Result<(), ConnectionError> {
        let mut state = self.lock();
        let remote_addr = Self::connection(&state, id)?.remote_addr;
        let session = id.session_id;
        let mut hash = DefaultHasher::new();
        payload.client_id.hash(&mut hash);
        let index = (hash.finish() % self.config.incoming_request_queue_count as u64) as usize;
        let queue = &mut state.incoming_requests[index];
        if queue.client_slots >= self.config.max_connections {
            return Err(ConnectionError::State(
                "incoming request queue client slots exhausted during registration".to_owned(),
            ));
        }
        if queue
            .messages
            .len()
            .saturating_add(LIFECYCLE_SLOTS_PER_CLIENT)
            > self.request_queue_capacity
        {
            return Err(ConnectionError::State(
                "incoming request queue overflow during registration".to_owned(),
            ));
        }
        queue.client_slots += 1;
        queue
            .messages
            .push_back(IncomingMessage::Register(RegistrationRequest {
                session_id: session,
                remote_addr,
                payload,
                responder: RegistrationResponder {
                    shared: Arc::downgrade(self),
                    connection: id,
                    max_send_frame_bytes: limits.max_send_frame_bytes,
                    reply: Some(reply),
                },
            }));
        let connection = state
            .connections
            .get_mut(&session)
            .expect("validated connection");
        connection.queue_index = Some(index);
        connection.limits = limits;
        drop(state);
        self.request_ready[index].notify_one();
        Ok(())
    }

    pub fn activate(&self, id: ConnectionId, peer_id: PeerId) -> Result<Peer, ConnectionError> {
        let (peer, removed, index) = {
            let mut state = self.lock();
            let connection = Self::connection(&state, id)?;
            let remote_addr = connection.remote_addr;
            let index = connection
                .queue_index
                .expect("registration assigned a queue");
            let session = id.session_id;
            debug_assert!(connection.peer_id.is_none());
            let removed = state
                .peers
                .get(&peer_id)
                .copied()
                .filter(|old| *old != session)
                .and_then(|old| {
                    self.remove_connection(&mut state, old, "replaced by a new session".to_owned())
                });
            let connection = state
                .connections
                .get_mut(&session)
                .expect("validated new connection");
            connection.peer_id = Some(peer_id);
            state.peers.insert(peer_id, session);
            let peer = Peer {
                peer_id,
                session_id: session,
                remote_addr,
            };
            let queue = &mut state.incoming_requests[index];
            debug_assert!(self.request_slot_available(queue));
            queue.messages.push_back(IncomingMessage::Registered(peer));
            (peer, removed, index)
        };
        if let Some(removed) = removed {
            self.finish_removal(removed);
        }
        self.request_ready[index].notify_one();
        Ok(peer)
    }

    fn current(
        state: &State,
        peer: PeerId,
        session: RpcSessionId,
    ) -> Result<&Connection, RpcError> {
        if state.closed {
            return Err(RpcError::Stopped);
        }
        let expected = state
            .peers
            .get(&peer)
            .copied()
            .ok_or(RpcError::NotConnected)?;
        if expected != session {
            return Err(RpcError::StaleSession {
                expected,
                actual: session,
            });
        }
        let connection = state
            .connections
            .get(&session)
            .ok_or(RpcError::NotConnected)?;
        if connection.disconnect_reason.is_some() {
            return Err(RpcError::NotConnected);
        }
        Ok(connection)
    }

    fn current_session<'a>(
        state: &'a State,
        peer: PeerId,
        session: &Arc<Session>,
    ) -> Result<&'a Connection, RpcError> {
        let connection = Self::current(state, peer, session.id)?;
        if !Arc::ptr_eq(&connection.session, session) {
            return Err(RpcError::StaleSession {
                expected: connection.session.id,
                actual: session.id,
            });
        }
        Ok(connection)
    }

    pub fn is_current(&self, peer: PeerId, session: &Arc<Session>) -> bool {
        Self::current_session(&self.lock(), peer, session).is_ok()
    }

    pub fn reserve_credits(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        count: usize,
    ) -> Result<Vec<RequestCredit>, RpcError> {
        let state = self.lock();
        let connection = Self::current(&state, peer, session)?;
        let Some(credits) = self
            .credits
            .reserve_with(peer.get(), count, |permit| RequestCredit {
                session: connection.session.clone(),
                peer_id: peer,
                permit,
            })
        else {
            drop(state);
            tracing::debug!(
                peer_id = peer.get(),
                rpc_session = session.get(),
                count,
                reserved = self.credits.used(),
                peer_reserved = self.credits.used_by(peer.get()),
                response_capacity = self.config.incoming_response_queue_capacity,
                peer_capacity = self.config.per_peer_response_queue_capacity,
                "credit reservation capacity exhausted"
            );
            return Err(RpcError::Overloaded);
        };
        Ok(credits)
    }

    pub fn submit(
        &self,
        credit: RequestCredit,
        payload: wire::message::Payload,
    ) -> Result<RequestSeq, SubmitError> {
        let mut state = self.lock();
        let result = (|| {
            if !credit.permit.belongs_to(&self.credits) {
                return Err(RpcError::InvalidCredit);
            }
            let connection = Self::current_session(&state, credit.peer_id, &credit.session)?;
            let maximum = connection.limits.max_send_frame_bytes;
            // A credit guarantees room alongside replies within the peer's window.
            if connection.outgoing.len() >= self.outgoing_queue_capacity {
                tracing::error!(
                    peer_id = credit.peer_id.get(),
                    rpc_session = credit.session.id.get(),
                    outgoing = connection.outgoing.len(),
                    outgoing_capacity = self.outgoing_queue_capacity,
                    "outgoing queue overflowed despite a reserved credit; closing connection"
                );
                let connection = state
                    .connections
                    .get_mut(&credit.session.id)
                    .expect("validated connection");
                connection.disconnect_reason = Some(DisconnectReason::OutgoingOverflow);
                connection.wake.notify_one();
                return Err(RpcError::NotConnected);
            }
            let connection = state
                .connections
                .get_mut(&credit.session.id)
                .expect("validated connection");
            let sequence = connection.next_sequence;
            connection.next_sequence = sequence.wrapping_add(1);
            let message = wire::Message {
                session_id: credit.session.id.get(),
                sequence,
                payload: Some(payload),
            };
            let payload_bytes = Self::check_size(&message, maximum)?;
            Ok((sequence, message, payload_bytes))
        })();
        let (sequence, message, payload_bytes) = match result {
            Ok(accepted) => accepted,
            Err(error) => {
                drop(state);
                if !matches!(
                    error,
                    RpcError::StaleSession { .. } | RpcError::NotConnected | RpcError::Stopped
                ) {
                    tracing::error!(peer_id = credit.peer_id.get(), rpc_session = credit.session.id.get(), %error,
                        "outgoing request rejected");
                }
                return Err(SubmitError { error, credit });
            }
        };
        let connection = state
            .connections
            .get_mut(&credit.session.id)
            .expect("validated connection");
        connection.queued_requests += 1;
        connection.outgoing.push_back(OutgoingMessage {
            message,
            credit: Some(credit),
            payload_bytes,
        });
        let wake = connection.wake.clone();
        drop(state);
        wake.notify_one();
        Ok(RequestSeq::new(sequence))
    }

    fn check_size(message: &wire::Message, maximum: usize) -> Result<usize, RpcError> {
        let size = message.encoded_len();
        if size > maximum {
            return Err(RpcError::MessageTooLarge { size, maximum });
        }
        Ok(size)
    }

    pub fn respond(
        &self,
        id: RequestId,
        session: &Arc<Session>,
        kind: RequestKind,
        payload: wire::message::Payload,
    ) -> Result<(), RpcError> {
        let mut state = self.lock();
        let connection = Self::current_session(&state, id.peer_id(), session)?;
        if !kind.accepts_response(&payload) {
            return Err(RpcError::UnexpectedResponse { expected: kind });
        }
        let message = wire::Message {
            session_id: id.session_id().get(),
            sequence: id.request_seq().get(),
            payload: Some(payload),
        };
        let payload_bytes = Self::check_size(&message, connection.limits.max_send_frame_bytes)?;
        if connection.outgoing.len() >= self.outgoing_queue_capacity {
            let connection = state
                .connections
                .get_mut(&id.session_id())
                .expect("validated connection");
            connection.disconnect_reason = Some(DisconnectReason::OutgoingOverflow);
            let wake = connection.wake.clone();
            drop(state);
            tracing::error!(
                peer_id = id.peer_id().get(),
                rpc_session = id.session_id().get(),
                request_seq = id.request_seq().get(),
                "outgoing response queue overflowed; closing connection"
            );
            wake.notify_one();
            return Err(RpcError::NotConnected);
        }
        let connection = state
            .connections
            .get_mut(&id.session_id())
            .expect("validated connection");
        connection.outgoing.push_back(OutgoingMessage {
            message,
            credit: None,
            payload_bytes,
        });
        let wake = connection.wake.clone();
        drop(state);
        wake.notify_one();
        Ok(())
    }

    /// Business logic can close one binding without affecting a replacement session.
    pub fn disconnect_peer(&self, peer: PeerId, session: RpcSessionId) -> Result<(), RpcError> {
        let mut state = self.lock();
        Self::current(&state, peer, session)?;
        let connection = state
            .connections
            .get_mut(&session)
            .expect("validated connection");
        connection.disconnect_reason = Some(DisconnectReason::Business);
        let wake = connection.wake.clone();
        drop(state);
        wake.notify_one();
        Ok(())
    }

    pub fn request_disconnect(&self, session: &Arc<Session>) {
        let mut state = self.lock();
        if let Some(connection) = state.connections.get_mut(&session.id)
            && Arc::ptr_eq(&connection.session, session)
        {
            connection
                .disconnect_reason
                .get_or_insert(DisconnectReason::UnsendableResponse);
            let wake = connection.wake.clone();
            drop(state);
            wake.notify_one();
        }
    }

    fn connection(state: &State, id: ConnectionId) -> Result<&Connection, ConnectionError> {
        state
            .connections
            .get(&id.session_id)
            .filter(|connection| connection.id == id)
            .ok_or(ConnectionError::Inactive)
    }

    fn connection_mut(
        connections: &mut HashMap<RpcSessionId, Connection>,
        id: ConnectionId,
    ) -> Result<&mut Connection, ConnectionError> {
        connections
            .get_mut(&id.session_id)
            .filter(|connection| connection.id == id)
            .ok_or(ConnectionError::Inactive)
    }

    fn check_connection_active(connection: &Connection) -> Result<(), ConnectionError> {
        match connection.disconnect_reason {
            Some(DisconnectReason::Business) => Err(ConnectionError::BusinessDisconnect),
            Some(DisconnectReason::UnsendableResponse) => Err(ConnectionError::State(
                "business response could not be sent".to_owned(),
            )),
            Some(DisconnectReason::OutgoingOverflow) => Err(ConnectionError::State(
                "outgoing queue capacity exceeded".to_owned(),
            )),
            None => Ok(()),
        }
    }

    pub fn check_active(&self, id: ConnectionId) -> Result<(), ConnectionError> {
        Self::check_connection_active(Self::connection(&self.lock(), id)?)
    }

    #[cfg(feature = "send-queue-diagnostics")]
    pub fn send_queue_diagnostics(&self) -> SendQueueDiagnostics {
        self.lock().send_queue_diagnostics
    }

    /// Call only with an empty writer, after recording fully written requests
    /// as in flight. This ensures `queued_requests` counts only requests in
    /// `outgoing`, so matching the queue length means no replies are queued.
    pub fn take_outgoing_batch(
        &self,
        id: ConnectionId,
        budget: SendBudget,
        batch: &mut Vec<OutgoingMessage>,
    ) -> Result<(), ConnectionError> {
        let mut state = self.lock();
        let State {
            connections,
            #[cfg(feature = "send-queue-diagnostics")]
            send_queue_diagnostics,
            ..
        } = &mut *state;
        let connection = Self::connection_mut(connections, id)?;
        Self::check_connection_active(connection)?;
        if connection.in_flight_requests.len() == connection.limits.max_in_flight_requests
            && connection.outgoing.len() == connection.queued_requests
        {
            assert!(batch.is_empty(), "the previous send batch must be drained");
            return Ok(());
        }
        let available_requests =
            connection.limits.max_in_flight_requests - connection.in_flight_requests.len();
        take_send_batch(
            &mut connection.outgoing,
            batch,
            available_requests,
            budget,
            |message| (message.payload_bytes, message.credit.is_some()),
            #[cfg(feature = "send-queue-diagnostics")]
            connection.queued_requests,
            #[cfg(feature = "send-queue-diagnostics")]
            send_queue_diagnostics,
        );
        Ok(())
    }

    pub fn requests_written(
        &self,
        id: ConnectionId,
        mut requests: impl Iterator<Item = (u64, RequestKind, RequestCredit)>,
    ) -> Result<(), ConnectionError> {
        let Some(first) = requests.next() else {
            return Ok(());
        };
        let mut state = self.lock();
        let connection = Self::connection_mut(&mut state.connections, id)?;
        for (sequence, kind, credit) in std::iter::once(first).chain(requests) {
            connection.queued_requests -= 1;
            let previous = connection
                .in_flight_requests
                .insert(sequence, SentRequest { kind, credit });
            debug_assert!(previous.is_none());
        }
        debug_assert!(
            connection.in_flight_requests.len() <= connection.limits.max_in_flight_requests
        );
        Ok(())
    }

    /// Returns a notification future that wakes when a response arrives or the queue closes.
    pub fn response_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.response_notify.notified()
    }

    pub fn receive_response(&self, blocking: bool) -> Result<IncomingResponse, TryRecvError> {
        let mut state = self.lock();
        loop {
            if let Some(response) = state.incoming_responses.pop_front() {
                return Ok(response);
            }
            if state.closed {
                return Err(TryRecvError::Disconnected);
            }
            if !blocking {
                return Err(TryRecvError::Empty);
            }
            state.response_waiters += 1;
            state = self
                .response_ready
                .wait(state)
                .expect("Manager RPC queue state poisoned");
            state.response_waiters -= 1;
        }
    }

    pub fn receive_request(
        &self,
        index: usize,
        blocking: bool,
    ) -> Result<IncomingMessage, TryRecvError> {
        let mut state = self.lock();
        loop {
            if let Some(message) = state.incoming_requests[index].messages.pop_front() {
                if matches!(&message, IncomingMessage::Disconnected(_)) {
                    debug_assert!(state.incoming_requests[index].client_slots > 0);
                    state.incoming_requests[index].client_slots -= 1;
                } else if let Some(id) = message.request_id()
                    && let Some(connection) = state.connections.get_mut(&id.session_id())
                {
                    connection.incoming_requests -= 1;
                }
                return Ok(message);
            }
            if state.closed {
                return Err(TryRecvError::Disconnected);
            }
            if !blocking {
                return Err(TryRecvError::Empty);
            }
            state.incoming_requests[index].waiters += 1;
            state = self.request_ready[index]
                .wait(state)
                .expect("Manager RPC queue state poisoned");
            state.incoming_requests[index].waiters -= 1;
        }
    }

    /// Delivers the frames read in one wake, in wire order, under one lock.
    /// Each affected consumer is woken once, and only if it is waiting.
    /// Frames before a failing one remain queued; the error closes the
    /// connection, which discards its queued requests.
    pub fn enqueue_incoming(
        self: &Arc<Self>,
        connection_id: ConnectionId,
        messages: &mut Vec<(wire::Message, MessageKind)>,
    ) -> Result<(), ConnectionError> {
        if messages.is_empty() {
            return Ok(());
        }
        let mut state = self.lock();
        let messages = messages.drain(..);
        let State {
            connections,
            incoming_requests,
            incoming_responses,
            ..
        } = &mut *state;
        let connection = Self::connection_mut(connections, connection_id)?;
        Self::check_connection_active(connection)?;

        let mut request_queue = None;
        let mut responses = 0;
        let deliver = || {
            for (message, kind) in messages {
                match kind {
                    MessageKind::Request(kind) => {
                        request_queue = Some(self.enqueue_request(
                            connection,
                            incoming_requests,
                            message,
                            kind,
                        )?);
                    }
                    MessageKind::Response(_) | MessageKind::GenericResponse => {
                        self.enqueue_response(connection, incoming_responses, message)?;
                        responses += 1;
                    }
                    _ => {
                        return Err(ConnectionError::State(
                            "unexpected registration in active session".to_owned(),
                        ));
                    }
                }
            }
            Ok(())
        };
        let result = deliver();
        let request_waiting =
            request_queue.filter(|&index| state.incoming_requests[index].waiters != 0);
        let response_waiters = if responses == 0 {
            0
        } else {
            state.response_waiters
        };
        drop(state);
        if let Some(index) = request_waiting {
            // A request queue has a single consumer.
            self.request_ready[index].notify_one();
        }
        // Wake one waiting response consumer per response. Each notify_one
        // wakes a consumer that is still blocked, and one that finds the
        // queue empty waits again. notify_all is a single syscall when every
        // waiting consumer gets a response.
        match response_waiters {
            0 => {}
            1 => self.response_ready.notify_one(),
            waiters if waiters <= responses => self.response_ready.notify_all(),
            _ => (0..responses).for_each(|_| self.response_ready.notify_one()),
        }
        if responses != 0 {
            self.response_notify.notify_waiters();
        }
        result
    }

    /// The caller must have checked that `connection` is active.
    fn enqueue_response(
        &self,
        connection: &mut Connection,
        incoming_responses: &mut VecDeque<IncomingResponse>,
        message: wire::Message,
    ) -> Result<(), ConnectionError> {
        if incoming_responses.len() >= self.config.incoming_response_queue_capacity {
            return Err(ConnectionError::State(
                "incoming response queue overflow".to_owned(),
            ));
        }
        let Entry::Occupied(entry) = connection.in_flight_requests.entry(message.sequence) else {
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
                "unexpected response for in-flight {:?} request {}",
                kind, message.sequence
            )));
        }
        let sent = entry.remove();
        let peer_id = connection.peer_id.expect("registered connection");
        incoming_responses.push_back(IncomingResponse {
            peer_id,
            message,
            credit: sent.credit,
        });
        Ok(())
    }

    /// Returns the index of the request queue that received the message.
    /// The caller must have checked that `connection` is active.
    fn enqueue_request(
        self: &Arc<Self>,
        connection: &mut Connection,
        incoming_requests: &mut [RequestQueue],
        message: wire::Message,
        kind: RequestKind,
    ) -> Result<usize, ConnectionError> {
        let session = &connection.session;
        let peer_id = connection.peer_id.expect("registered connection");
        let index = connection
            .queue_index
            .expect("registered connection has a queue");
        let queue = &mut incoming_requests[index];
        if connection.incoming_requests >= self.config.per_peer_request_queue_capacity
            || !self.request_slot_available(queue)
        {
            return Err(ConnectionError::State(
                "incoming request queue overflow".to_owned(),
            ));
        }
        let id = RequestId::new(peer_id, session.id, RequestSeq::new(message.sequence));
        let incoming = match message.payload.expect("validated request") {
            wire::message::Payload::StartPutRequest(payload) => {
                IncomingMessage::StartPut(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::StartPutResponse,
                ))
            }
            wire::message::Payload::CommitRequest(payload) => {
                IncomingMessage::Commit(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::CommitResponse,
                ))
            }
            wire::message::Payload::AbortPutRequest(payload) => {
                IncomingMessage::AbortPut(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::AbortPutResponse,
                ))
            }
            wire::message::Payload::StartGetRequest(payload) => {
                IncomingMessage::StartGet(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::StartGetResponse,
                ))
            }
            wire::message::Payload::ClearRequest(payload) => IncomingMessage::Clear(self.request(
                session,
                id,
                kind,
                payload,
                wire::message::Payload::ClearResponse,
            )),
            wire::message::Payload::SizeQueryRequest(payload) => {
                IncomingMessage::SizeQuery(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::SizeQueryResponse,
                ))
            }
            wire::message::Payload::StableMetadataQueryRequest(payload) => {
                IncomingMessage::StableMetadataQuery(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::StableMetadataQueryResponse,
                ))
            }
            wire::message::Payload::Completion(payload) => {
                IncomingMessage::Completion(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::GenericResponse,
                ))
            }
            wire::message::Payload::WriteFailed(payload) => {
                IncomingMessage::WriteFailed(self.request(
                    session,
                    id,
                    kind,
                    payload,
                    wire::message::Payload::GenericResponse,
                ))
            }
            _ => {
                return Err(ConnectionError::State(
                    "unsupported NSClient request".to_owned(),
                ));
            }
        };
        connection.incoming_requests += 1;
        queue.messages.push_back(incoming);
        Ok(index)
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
                shared: Arc::downgrade(self),
                session: session.clone(),
                request_id,
                kind,
                wrap,
                used: false,
            },
        }
    }

    fn remove_connection(
        &self,
        state: &mut State,
        session: RpcSessionId,
        reason: String,
    ) -> Option<RemovedConnection> {
        let connection = state.connections.remove(&session)?;
        if let Some(peer) = connection.peer_id
            && state.peers.get(&peer) == Some(&session)
        {
            state.peers.remove(&peer);
        }
        // Responders can lock Shared in Drop. Retain ownership until after unlock.
        let mut discarded = Vec::new();
        if let Some(index) = connection.queue_index {
            let queue = &mut state.incoming_requests[index];
            let mut kept = VecDeque::new();
            while let Some(message) = queue.messages.pop_front() {
                let stale = message
                    .request_id()
                    .is_some_and(|id| id.session_id() == session)
                    || matches!(&message, IncomingMessage::Register(request) if request.session_id == session);
                if stale {
                    discarded.push(message);
                } else {
                    kept.push_back(message);
                }
            }
            queue.messages = kept;
            // The client allocation keeps lifecycle space until this event is dequeued.
            debug_assert!(self.request_slot_available(queue));
            queue
                .messages
                .push_back(IncomingMessage::Disconnected(Disconnected {
                    peer_id: connection.peer_id,
                    session_id: session,
                    remote_addr: connection.remote_addr,
                    reason: reason.clone(),
                }));
        }
        Some(RemovedConnection {
            peer_id: connection.peer_id,
            session_id: session,
            remote_addr: connection.remote_addr,
            reason,
            discarded,
            wake: connection.wake,
            queued_requests: connection.queued_requests,
            in_flight_requests: connection.in_flight_requests.len(),
            queue_index: connection.queue_index,
        })
    }

    fn finish_removal(&self, removed: RemovedConnection) {
        log_connection_closed(
            removed.peer_id,
            removed.session_id,
            removed.remote_addr,
            &removed.reason,
        );
        if removed.queued_requests != 0
            || removed.in_flight_requests != 0
            || !removed.discarded.is_empty()
        {
            tracing::error!(
                peer_id = removed.peer_id.map(PeerId::get),
                rpc_session = removed.session_id.get(),
                queued_requests = removed.queued_requests,
                in_flight_requests = removed.in_flight_requests,
                incoming = removed.discarded.len(),
                "unfinished work discarded at connection close"
            );
        }
        removed.wake.notify_one();
        drop(removed.discarded);
        if let Some(index) = removed.queue_index {
            self.request_ready[index].notify_one();
        }
    }

    pub fn disconnect(&self, id: ConnectionId, reason: String) {
        let removed = {
            let mut state = self.lock();
            if Self::connection(&state, id).is_err() {
                return;
            }
            self.remove_connection(&mut state, id.session_id, reason)
        };
        if let Some(removed) = removed {
            self.finish_removal(removed);
        }
    }

    pub fn close(&self) {
        let (requests, connections) = {
            let mut state = self.lock();
            if state.closed {
                return;
            }
            state.closed = true;
            state.peers.clear();
            let requests: Vec<_> = state
                .incoming_requests
                .iter_mut()
                .map(|queue| {
                    queue.client_slots = 0;
                    std::mem::take(&mut queue.messages)
                })
                .collect();
            (requests, std::mem::take(&mut state.connections))
        };
        for (session, connection) in &connections {
            log_connection_closed(
                connection.peer_id,
                *session,
                connection.remote_addr,
                "RPC stopped",
            );
            connection.wake.notify_one();
        }
        drop(requests);
        drop(connections);
        for ready in &self.request_ready {
            ready.notify_all();
        }
        self.response_ready.notify_all();
        self.response_notify.notify_waiters();
    }
}

fn log_connection_closed(
    peer_id: Option<PeerId>,
    session_id: RpcSessionId,
    remote_addr: SocketAddr,
    reason: &str,
) {
    tracing::info!(peer_id = peer_id.map(PeerId::get), rpc_session = session_id.get(),
        remote_addr = %remote_addr, reason, "connection closed");
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn one_response_batch_wakes_both_waiting_consumers() {
        let (mut sequences, unserved) = deliver_one_response_batch(2, 2);
        sequences.sort_unstable();
        assert_eq!(sequences, [1, 2]);
        assert!(unserved.is_empty());
    }

    #[test]
    fn response_batch_wakes_one_waiting_consumer_per_response() {
        let (mut sequences, unserved) = deliver_one_response_batch(3, 2);
        sequences.sort_unstable();
        assert_eq!(sequences, [1, 2]);
        // The consumer without a response is released only by close().
        assert_eq!(unserved, [Err(TryRecvError::Disconnected)]);
    }

    /// Blocks `waiters` consumers on the empty response queue, then delivers
    /// `responses` responses in one batch. Returns the sequences received
    /// before close() and what the remaining consumers received after it.
    fn deliver_one_response_batch(
        waiters: usize,
        responses: usize,
    ) -> (Vec<u64>, Vec<Result<u64, TryRecvError>>) {
        let address = "127.0.0.1:0".parse().unwrap();
        let shared = Arc::new(Shared::new(RpcConfig::new(address)));
        let (id, _) = shared.add_connection(address).unwrap();
        let peer = PeerId::new(11);
        {
            let mut state = shared.lock();
            let connection = Shared::connection_mut(&mut state.connections, id).unwrap();
            connection.peer_id = Some(peer);
            connection.limits.max_in_flight_requests = responses;
            state.peers.insert(peer, id.session_id);
        }

        // Install already-written requests, each with its own response credit.
        let kind = RequestKind::InstallReadFence;
        let credits = shared
            .reserve_credits(peer, id.session_id, responses)
            .unwrap();
        let mut batch = Vec::new();
        {
            let mut state = shared.lock();
            let connection = Shared::connection_mut(&mut state.connections, id).unwrap();
            for (sequence, credit) in (1..).zip(credits) {
                connection
                    .in_flight_requests
                    .insert(sequence, SentRequest { kind, credit });
                batch.push((
                    wire::Message {
                        session_id: id.session_id.get(),
                        sequence,
                        payload: Some(wire::message::Payload::ReadFenceInstalled(
                            wire::ReadFenceInstalled::default(),
                        )),
                    },
                    MessageKind::Response(kind),
                ));
            }
        }

        let (sender, receiver) = mpsc::channel();
        let consumers: Vec<_> = (0..waiters)
            .map(|_| {
                let shared = Arc::clone(&shared);
                let sender = sender.clone();
                thread::spawn(move || {
                    let sequence = shared
                        .receive_response(true)
                        .map(|response| response.message.sequence);
                    let _ = sender.send(sequence);
                })
            })
            .collect();
        let result = (|| -> Result<Vec<u64>, String> {
            let deadline = Instant::now() + Duration::from_secs(5);
            // The counter and Condvar use the same mutex. Observing every
            // waiter ensures each has entered its wait on an empty queue.
            while shared.lock().response_waiters != waiters {
                if Instant::now() >= deadline {
                    return Err("consumers did not enter the response wait".to_owned());
                }
                thread::yield_now();
            }
            shared
                .enqueue_incoming(id, &mut batch)
                .map_err(|error| error.to_string())?;
            (0..responses)
                .map(|_| {
                    receiver
                        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                        .map_err(|error| error.to_string())?
                        .map_err(|error| error.to_string())
                })
                .collect()
        })();

        // A missed notification must fail the test without leaving a waiter behind.
        shared.close();
        for consumer in consumers {
            consumer.join().unwrap();
        }
        let sequences = result.expect("each response reaches a waiting consumer");
        (sequences, receiver.try_iter().collect())
    }

    #[test]
    fn async_response_recv_wakes_and_drains_on_close() {
        let address = "127.0.0.1:0".parse().unwrap();
        let shared = Arc::new(Shared::new(RpcConfig::new(address)));
        let (id, _) = shared.add_connection(address).unwrap();
        let peer = PeerId::new(12);
        {
            let mut state = shared.lock();
            let connection = Shared::connection_mut(&mut state.connections, id).unwrap();
            connection.peer_id = Some(peer);
            connection.limits.max_in_flight_requests = 2;
            state.peers.insert(peer, id.session_id);
        }
        let kind = RequestKind::InstallReadFence;
        let credits = shared.reserve_credits(peer, id.session_id, 2).unwrap();
        let mut batch = Vec::new();
        {
            let mut state = shared.lock();
            let connection = Shared::connection_mut(&mut state.connections, id).unwrap();
            for (sequence, credit) in (1..).zip(credits) {
                connection
                    .in_flight_requests
                    .insert(sequence, SentRequest { kind, credit });
                batch.push((
                    wire::Message {
                        session_id: id.session_id.get(),
                        sequence,
                        payload: Some(wire::message::Payload::ReadFenceInstalled(
                            wire::ReadFenceInstalled::default(),
                        )),
                    },
                    MessageKind::Response(kind),
                ));
            }
        }
        let mut second = batch.split_off(1);
        let queue = super::super::ResponseQueue {
            shared: Arc::clone(&shared),
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut recv = Box::pin(queue.recv());
            tokio::select! {
                _ = &mut recv => panic!("recv returned before enqueue"),
                _ = tokio::task::yield_now() => {}
            }
            shared.enqueue_incoming(id, &mut batch).unwrap();
            assert_eq!(recv.await.unwrap().message.sequence, 1);

            shared.enqueue_incoming(id, &mut second).unwrap();
            shared.close();
            assert_eq!(queue.recv().await.unwrap().message.sequence, 2);
            assert!(queue.recv().await.is_none());
        });
    }
}
