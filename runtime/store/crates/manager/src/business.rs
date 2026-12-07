// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Global-storage adapter between TCP queues and ManagerService.
//! Each request queue has one worker. Losing a registered connection stops the
//! whole service until the deployment is restarted; no peer memory is reclaimed.

use std::collections::HashMap;
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use nixl_store_types::internal::{IdentifierLimits, PeerId, RegisterResponse, RpcSessionId};
use nixl_store_types::manager_rpc::{self as convert, wire};
use tokio::sync::watch;
use tracing::{debug, debug_span, error, info, trace, warn};

use crate::outbound::ManagerOutbound;
use crate::rpc::ClientMessageHandler;
use crate::rpc::tcp::{
    IncomingMessage, IncomingQueue, IncomingRequest, RegistrationRequest, RequestId, Rpc, RpcConfig,
};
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
    stopping: AtomicBool,
    failure: watch::Sender<Option<String>>,
}

impl Manager {
    /// Starts TCP and one business worker per incoming request queue.
    /// Invalid business settings return InvalidInput before the listener is bound.
    pub fn start(rpc_config: RpcConfig, business_config: ManagerConfig) -> io::Result<Self> {
        let service = ManagerService::from_config(business_config)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        let mut rpc = Rpc::new(rpc_config).map_err(io::Error::other)?;
        let requests = rpc.take_incoming_requests().expect("new Manager queues");
        let responses = rpc.incoming_responses();
        let address = rpc.start().map_err(io::Error::other)?;
        let (failure, _) = watch::channel(None);
        let shared = Arc::new(Shared {
            service,
            identifier_limits: business_config.identifier_limits,
            rpc: Mutex::new(rpc),
            provisional: Mutex::new(HashMap::new()),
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
        manager.workers.push(
            thread::Builder::new()
                .name("nixl-store-manager-responses".into())
                .spawn(move || {
                    let _exit = WorkerExit(&shared);
                    while let Some(response) = responses.blocking_recv() {
                        if shared.stopping.load(Ordering::Acquire) {
                            break;
                        }
                        // TODO: Local workflows will consume outbound responses.
                        shared.fail(
                            format!(
                                "unexpected business response from peer {:?}",
                                response.peer_id
                            ),
                            None,
                        );
                    }
                })?,
        );
        info!(listen_addr = %address, "business service started");
        Ok(manager)
    }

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
        let stopped = self
            .shared
            .rpc
            .lock()
            .unwrap()
            .shutdown()
            .map_err(io::Error::other);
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
    }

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

    fn handle(&self, message: IncomingMessage) -> Result<(), String> {
        match message {
            IncomingMessage::Register(request) => self.registration(request),
            IncomingMessage::Registered(peer) => {
                let provisional = self.provisional.lock().unwrap().remove(&peer.session_id);
                if provisional != Some(peer.peer_id) {
                    return Err("Registered has no matching provisional peer".into());
                }
                if let Err(error) = self.service.activate_peer(peer.peer_id) {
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
                if connection.peer_id.is_some() {
                    return Err(format!(
                        "registered peer {:?} disconnected: {}",
                        connection.peer_id, connection.reason
                    ));
                }
                Ok(())
            }
            IncomingMessage::StartPut(request) => {
                let context = request.request_id;
                let mut actions = Vec::new();
                dispatch(
                    request,
                    |payload| convert::start_put_request_from_wire(payload, self.identifier_limits),
                    |domain| {
                        convert::start_put_response_to_wire(self.service.handle_start_put(
                            context,
                            domain,
                            &mut |a| actions.push(a),
                        ))
                    },
                )?;
                if !actions.is_empty() {
                    return Err("TODO: Local outbound workflows are unsupported".into());
                }
                Ok(())
            }
            IncomingMessage::Commit(request) => {
                let context = request.request_id;
                let mut answer = None;
                let mut extra = false;
                match convert::commit_request_from_wire(request.payload, self.identifier_limits) {
                    Ok(domain) => {
                        self.service
                            .handle_commit(context, domain, &mut |action| match action {
                                ManagerOutbound::CommitResponse {
                                    context: c,
                                    response,
                                } if c == context => answer = Some(response),
                                _ => extra = true,
                            });
                        if extra {
                            return Err("TODO: Local outbound workflows are unsupported".into());
                        }
                        let answer = answer.ok_or("Commit produced no response")?;
                        request
                            .responder
                            .respond(convert::commit_response_to_wire(answer))
                            .map_err(|error| error.to_string())
                    }
                    Err(error) => reject(request.responder, error),
                }
            }
            IncomingMessage::AbortPut(request) => {
                let context = request.request_id;
                let mut actions = Vec::new();
                dispatch(
                    request,
                    |payload| convert::abort_put_request_from_wire(payload, self.identifier_limits),
                    |domain| {
                        convert::abort_put_response_to_wire(self.service.handle_abort_put(
                            context,
                            domain,
                            &mut |a| actions.push(a),
                        ))
                    },
                )?;
                if !actions.is_empty() {
                    return Err("TODO: Local outbound workflows are unsupported".into());
                }
                Ok(())
            }
            IncomingMessage::StartGet(request) => {
                let context = request.request_id;
                dispatch(
                    request,
                    |payload| convert::start_get_request_from_wire(payload, self.identifier_limits),
                    |domain| {
                        convert::start_get_response_to_wire(
                            self.service.handle_start_get(context, domain),
                        )
                    },
                )
            }
            IncomingMessage::SizeQuery(request) => {
                let context = request.request_id;
                dispatch(
                    request,
                    |payload| {
                        convert::size_query_request_from_wire(payload, self.identifier_limits)
                    },
                    |domain| {
                        convert::size_query_response_to_wire(
                            self.service.handle_size_query(context, domain),
                        )
                    },
                )
            }
            IncomingMessage::StableMetadataQuery(request) => {
                let context = request.request_id;
                dispatch(
                    request,
                    convert::stable_metadata_query_request_from_wire,
                    |domain| {
                        convert::stable_metadata_query_response_to_wire(
                            self.service.handle_stable_metadata_query(context, domain),
                        )
                    },
                )
            }
            IncomingMessage::Clear(request) => {
                let context = request.request_id;
                match convert::clear_request_from_wire(request.payload, self.identifier_limits) {
                    Ok(domain) => {
                        let mut answer = None;
                        let mut extra = false;
                        self.service
                            .handle_clear(context, domain, &mut |action| match action {
                                ManagerOutbound::ClearResponse {
                                    context: c,
                                    response,
                                } if c == context => answer = Some(response),
                                _ => extra = true,
                            });
                        if extra {
                            return Err("TODO: Local outbound workflows are unsupported".into());
                        }
                        let answer = answer.ok_or("Clear produced no response")?;
                        request
                            .responder
                            .respond(convert::clear_response_to_wire(answer))
                            .map_err(|error| error.to_string())
                    }
                    Err(error) => reject(request.responder, error),
                }
            }
            IncomingMessage::Completion(request) => {
                let sender = request.request_id.peer_id().get();
                if request
                    .payload
                    .completions
                    .iter()
                    .any(|record| record.peer_id != sender)
                {
                    return reject(request.responder, "completion peer does not match sender");
                }
                match convert::completion_notif_from_wire(request.payload) {
                    Ok(domain) => {
                        let mut extra = false;
                        self.service
                            .handle_completion(domain, &mut |_| extra = true);
                        if extra {
                            return Err("TODO: Local completion actions are unsupported".into());
                        }
                        acknowledge(request.responder)
                    }
                    Err(error) => reject(request.responder, error),
                }
            }
            IncomingMessage::WriteFailed(request) => {
                let context = request.request_id;
                let domain = match convert::write_failed_from_wire(request.payload) {
                    Ok(domain) => domain,
                    Err(error) => return reject(request.responder, error),
                };
                match self.service.handle_write_failed(context, domain) {
                    Ok(()) => acknowledge(request.responder),
                    // The slot stays protected, but the allocator and slot
                    // table disagree. Stop service rather than acknowledge.
                    Err(error @ ManagerError::SlotTable(SlotTableError::QuarantineFailed)) => {
                        Err(error.to_string())
                    }
                    Err(error) => reject(request.responder, error),
                }
            }
        }
    }
}

fn run_requests(mut requests: IncomingQueue, shared: &Shared) {
    let _exit = WorkerExit(shared);
    while let Some(message) = requests.blocking_recv() {
        if shared.stopping.load(Ordering::Acquire) {
            return;
        }
        let request_id = message.request_id();
        let _request_span = request_id.map(|id| {
            let span = debug_span!(
                target: "nixl_store_manager::request",
                "manager_request",
                peer_id = id.peer_id().get(),
                rpc_session = id.session_id().get(),
                request_seq = id.request_seq().get()
            )
            .entered();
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

struct WorkerExit<'a>(&'a Shared);

impl Drop for WorkerExit<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail("Manager business worker panicked".into(), None);
        }
    }
}

fn dispatch<T, R, D>(
    request: IncomingRequest<T, R>,
    convert: impl FnOnce(T) -> Result<D, convert::WireToDomainError>,
    handle: impl FnOnce(D) -> R,
) -> Result<(), String> {
    match convert(request.payload) {
        Ok(domain) => {
            let response = handle(domain);
            request
                .responder
                .respond(response)
                .map_err(|error| error.to_string())
        }
        Err(error) => reject(request.responder, error),
    }
}

fn acknowledge(responder: crate::rpc::tcp::Responder<wire::GenericResponse>) -> Result<(), String> {
    responder
        .respond(wire::GenericResponse {
            code: wire::GenericResponseCode::Success as i32,
            reason: String::new(),
        })
        .map_err(|error| error.to_string())
}

fn reject<R>(
    responder: crate::rpc::tcp::Responder<R>,
    reason: impl std::fmt::Display,
) -> Result<(), String> {
    let context = responder.request_id();
    let result = responder.reject(wire::GenericResponse {
        code: wire::GenericResponseCode::Failure as i32,
        reason: reason.to_string(),
    });
    error!(
        peer_id = context.peer_id().get(),
        rpc_session = context.session_id().get(),
        request_seq = context.request_seq().get(),
        %reason,
        rejection_queued = result.is_ok(),
        rejection_queue_error = result.as_ref().err().map(tracing::field::display),
        "business request rejected"
    );
    result.map_err(|error| error.to_string())
}
