// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io;
use std::net::TcpListener;
use std::sync::Arc;

use nixl_store_rpc::{
    ConnectionLimits, DEFAULT_SEND_BATCH_FRAMES, OutgoingBatch, effective_frame_limit,
    effective_in_flight_limit, receive_frame, send_frame,
};
use nixl_store_types::internal::RpcSessionId;
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};
use socket2::SockRef;
use tokio::net::TcpStream;
use tokio::sync::{Notify, oneshot};
use tokio::task::JoinSet;
use tokio::time;

use super::queues::{ConnectionId, Shared};
use super::{
    Endpoint, FrameError, FrameReader, MessageKind, OutgoingFrame, Peer, ProtocolError,
    validate_message,
};

pub(super) struct StoppedGuard(pub Arc<Shared>);

impl Drop for StoppedGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

struct ConnectionGuard {
    shared: Arc<Shared>,
    connection: ConnectionId,
    reason: String,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.shared
            .disconnect(self.connection, std::mem::take(&mut self.reason));
    }
}

#[derive(Debug, thiserror::Error)]
pub(super) enum ConnectionError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Frame(#[from] FrameError),
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error("registration timed out")]
    RegistrationTimeout,
    #[error("connection is no longer active")]
    Inactive,
    #[error("disconnected by business logic")]
    BusinessDisconnect,
    #[error("{0}")]
    State(String),
}

pub(super) async fn serve(
    listener: TcpListener,
    shared: Arc<Shared>,
    mut stopped: oneshot::Receiver<()>,
) {
    let listener = match tokio::net::TcpListener::from_std(listener) {
        Ok(listener) => listener,
        Err(error) => {
            tracing::error!(%error, "RPC listener setup failed");
            return;
        }
    };
    let mut tasks = JoinSet::new();
    loop {
        tokio::task::consume_budget().await;
        let accepting = tasks.len() < shared.config.max_connections;
        tokio::select! {
            biased;
            _ = &mut stopped => break,
            joined = tasks.join_next(), if !tasks.is_empty() => {
                if let Some(Err(error)) = joined {
                    tracing::error!(%error, "connection task failed");
                }
            }
            accepted = listener.accept(), if accepting => {
                match accepted {
                    Ok((stream, address)) => match shared.add_connection(address) {
                        Ok((id, wake)) => {
                            tracing::info!(remote_addr = %address, rpc_session = id.session_id.get(), "connection accepted");
                            tasks.spawn(connection(stream, shared.clone(), id, wake));
                        }
                        Err(error) => tracing::error!(remote_addr = %address, %error, "connection admission failed"),
                    },
                    Err(error) => {
                        tracing::error!(%error, "accept failed; retrying");
                        tokio::select! {
                            biased;
                            _ = &mut stopped => break,
                            _ = time::sleep(shared.config.accept_retry_delay) => {},
                        }
                    }
                }
            }
        }
    }
    drop(listener);
    shared.close();
    tasks.abort_all();
    while let Some(joined) = tasks.join_next().await {
        if let Err(error) = joined
            && !error.is_cancelled()
        {
            tracing::error!(%error, "connection task failed during shutdown");
        }
    }
    tracing::info!("RPC stopped");
}

async fn connection(stream: TcpStream, shared: Arc<Shared>, id: ConnectionId, wake: Arc<Notify>) {
    let mut guard = ConnectionGuard {
        shared: shared.clone(),
        connection: id,
        reason: "connection task cancelled".to_owned(),
    };
    let result = run_connection(&stream, &shared, id, &wake).await;
    match result {
        Err(ConnectionError::Inactive) => {}
        Err(ConnectionError::BusinessDisconnect) => {
            guard.reason = ConnectionError::BusinessDisconnect.to_string();
        }
        Err(error) => {
            tracing::error!(rpc_session = id.session_id.get(), %error, "connection ended");
            guard.reason = error.to_string();
        }
        Ok(()) => guard.reason = "registration rejected".to_owned(),
    }
}

async fn run_connection(
    stream: &TcpStream,
    shared: &Arc<Shared>,
    id: ConnectionId,
    wake: &Notify,
) -> Result<(), ConnectionError> {
    let config = &shared.config;
    let options = config.tcp_options();
    options.apply_buffers(&SockRef::from(stream))?;
    options.apply_stream_options(stream)?;
    let mut reader = FrameReader::new(config.max_frame_bytes).map_err(FrameError::InvalidLimit)?;
    let peer = time::timeout(
        config.register_timeout,
        register(stream, &mut reader, shared, id),
    )
    .await
    .map_err(|_| ConnectionError::RegistrationTimeout)??;
    let Some((peer, limits)) = peer else {
        return Ok(());
    };
    tracing::info!(
        peer_id = peer.peer_id.get(),
        rpc_session = id.session_id.get(),
        "registration completed"
    );
    active_connection(stream, &mut reader, shared, id, peer, limits, wake).await
}

async fn register(
    stream: &TcpStream,
    reader: &mut FrameReader,
    shared: &Arc<Shared>,
    id: ConnectionId,
) -> Result<Option<(Peer, ConnectionLimits)>, ConnectionError> {
    let message = receive_frame(stream, reader).await?;
    if validate_message(&message, Endpoint::NsClient)? != MessageKind::RegisterRequest {
        return Err(ConnectionError::State(
            "RegisterRequest must be the first message".to_owned(),
        ));
    }
    let Some(wire::message::Payload::RegisterRequest(request)) = message.payload else {
        unreachable!()
    };
    if request.client_id.is_empty() {
        return Err(ProtocolError::EmptyClientId.into());
    }
    if request.protocol_version != u32::from(PROTOCOL_VERSION.get()) {
        return Err(ConnectionError::State(format!(
            "unsupported NSClient protocol version {}; supported {}",
            request.protocol_version,
            PROTOCOL_VERSION.get(),
        )));
    }
    let configured = shared.config.max_in_flight_requests;
    let peer_capacity = request.incoming_request_queue_capacity;
    let effective = effective_in_flight_limit(configured, peer_capacity)?;
    let max_send_frame_bytes =
        effective_frame_limit(shared.config.max_frame_bytes, request.max_frame_bytes)?;
    if usize::try_from(request.max_frame_bytes).ok() != Some(shared.config.max_frame_bytes) {
        tracing::warn!(
            rpc_session = id.session_id.get(),
            local_receive_limit_bytes = shared.config.max_frame_bytes,
            peer_receive_limit_bytes = request.max_frame_bytes,
            effective_send_limit_bytes = max_send_frame_bytes,
            "frame limits differ; using the minimum for sends"
        );
    }
    let limits = ConnectionLimits {
        max_in_flight_requests: effective,
        max_send_frame_bytes,
    };
    if peer_capacity != configured as u64 {
        tracing::warn!(
            rpc_session = id.session_id.get(),
            configured,
            peer_capacity,
            effective,
            "in-flight limits differ; using the minimum"
        );
    }
    // Domain admission is deliberately outside the transport. The consumer can
    // provisionally register a real peer or accept a fake peer in transport tests.
    let (reply, mut outcome) = oneshot::channel();
    shared.enqueue_registration(id, request, limits, reply)?;
    let decision = loop {
        tokio::select! {
            decision = &mut outcome => break decision.map_err(|_| ConnectionError::State("registration ended without a response".to_owned()))?,
            ready = stream.readable() => {
                ready?;
                let mut byte = [0];
                match stream.try_read(&mut byte) {
                    Ok(0) => return Err(FrameError::Closed.into()),
                    Ok(_) => return Err(ConnectionError::State("message received before registration completed".to_owned())),
                    Err(error) if matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted) => {},
                    Err(error) => return Err(error.into()),
                }
            }
        }
    };
    shared
        .check_registration(id)
        .map_err(|error| ConnectionError::State(error.to_string()))?;
    if let Some(wire::message::Payload::RegisterResponse(response)) = &decision.response.payload
        && let Some(wire::register_response::Outcome::Rejected(rejected)) = &response.outcome
    {
        // Business logs the decision and its cause; this only records the reply.
        tracing::debug!(rpc_session = id.session_id.get(), code = rejected.code, reason = %rejected.reason,
            "registration rejected by business; sending the rejection");
    }
    let mut frame = OutgoingFrame::encode(&decision.response, limits.max_send_frame_bytes)?;
    if decision.peer_id.is_some() {
        reader
            .enable_read_ahead(shared.config.read_ahead_bytes)
            .map_err(FrameError::InvalidLimit)?;
    }
    send_frame(stream, &mut frame).await?;
    decision
        .peer_id
        .map(|peer| shared.activate(id, peer).map(|peer| (peer, limits)))
        .transpose()
}

async fn active_connection(
    stream: &TcpStream,
    reader: &mut FrameReader,
    shared: &Arc<Shared>,
    id: ConnectionId,
    peer: Peer,
    limits: ConnectionLimits,
    wake: &Notify,
) -> Result<(), ConnectionError> {
    let config = &shared.config;
    let first = time::Instant::now()
        .checked_add(config.heartbeat_interval)
        .ok_or_else(|| ConnectionError::State("heartbeat deadline out of range".to_owned()))?;
    let mut heartbeat = time::interval_at(first, config.heartbeat_interval);
    heartbeat.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    let mut writing = OutgoingBatch::new(config.send_batch_bytes, config.send_batch_frames);
    let mut outgoing_batch =
        Vec::with_capacity(config.send_batch_frames.min(DEFAULT_SEND_BATCH_FRAMES));
    let mut incoming = Vec::new();
    loop {
        tokio::task::consume_budget().await;
        if writing.is_empty() {
            shared.take_outgoing_batch(id, writing.budget(), &mut outgoing_batch)?;
            for outgoing in outgoing_batch.drain(..) {
                let request = if let Some(credit) = outgoing.credit {
                    let MessageKind::Request(kind) =
                        validate_message(&outgoing.message, Endpoint::Manager)?
                    else {
                        unreachable!("outgoing request has a request payload");
                    };
                    Some((outgoing.message.sequence, kind, credit))
                } else {
                    tracing::trace!(
                        rpc_session = outgoing.message.session_id,
                        request_seq = outgoing.message.sequence,
                        "Manager response writing"
                    );
                    None
                };
                writing.append_sized(
                    &outgoing.message,
                    outgoing.payload_bytes,
                    limits.max_send_frame_bytes,
                    request,
                )?;
            }
        } else {
            // A disconnect must also interrupt a batch waiting for socket capacity.
            shared.check_active(id)?;
        }
        tokio::select! {
            message = receive_frame(stream, reader) => {
                let collected = collect_incoming(
                    message,
                    reader,
                    peer.session_id,
                    config.receive_batch_frames,
                    &mut incoming,
                );
                // Queue valid frames before handling a later frame error.
                // Delivery checks that business logic has not closed the connection.
                if !incoming.is_empty() {
                    shared.enqueue_incoming(id, &mut incoming)?;
                }
                if let Err(error) = collected {
                    // A disconnect by business logic outranks the read failure.
                    shared.check_active(id)?;
                    return Err(error);
                }
            }
            ready = stream.writable(), if !writing.is_empty() => {
                ready?;
                // A replacement can invalidate the binding while this task waits.
                shared.check_active(id)?;
                writing.write_once(|bytes| stream.try_write(bytes))?;
                // Register fully written requests before the read branch can
                // match their replies. Partial frames still hold their credits.
                shared.requests_written(id, std::iter::from_fn(|| writing.pop_completed()).flatten())?;
            }
            _ = wake.notified() => {},
            _ = heartbeat.tick() => tracing::debug!(peer_id = ?peer.peer_id, session_id = peer.session_id.get(), "TODO: heartbeat message is not defined"),
        }
    }
}

/// Collects the first frame and complete buffered frames, up to `limit` in all.
/// If a frame is invalid, the valid frames before it stay in `incoming`.
fn collect_incoming(
    first: Result<wire::Message, FrameError>,
    reader: &mut FrameReader,
    session: RpcSessionId,
    limit: usize,
    incoming: &mut Vec<(wire::Message, MessageKind)>,
) -> Result<(), ConnectionError> {
    debug_assert!(incoming.is_empty());
    debug_assert!(limit != 0, "validated receive_batch_frames");
    let mut message = first?;
    loop {
        let kind = validate_message(&message, Endpoint::NsClient)?;
        if message.session_id != session.get() {
            return Err(ConnectionError::State(
                "message session differs from active session".to_owned(),
            ));
        }
        if let MessageKind::Request(_) = kind {
            tracing::trace!(
                rpc_session = message.session_id,
                request_seq = message.sequence,
                "Manager request read"
            );
        }
        incoming.push((message, kind));
        if incoming.len() >= limit {
            return Ok(());
        }
        let Some(buffered) = reader.next_buffered()? else {
            return Ok(());
        };
        message = buffered;
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read as _, Write as _};

    use nixl_store_rpc::{DEFAULT_RECEIVE_BATCH_FRAMES, ReadProgress};

    use super::*;

    #[test]
    fn receive_batch_leaves_complete_frames_for_the_next_turn() {
        for limit in [1, 3, DEFAULT_RECEIVE_BATCH_FRAMES] {
            receive_batch_stops_at(limit);
        }
    }

    fn receive_batch_stops_at(limit: usize) {
        let session = RpcSessionId::new(17);
        let last = limit as u64 + 1;
        let mut bytes = Vec::new();
        for sequence in 1..=last {
            let mut frame = OutgoingFrame::encode(
                &wire::Message {
                    session_id: session.get(),
                    sequence,
                    payload: Some(wire::message::Payload::ClearRequest(
                        wire::ClearRequest::default(),
                    )),
                },
                64,
            )
            .unwrap();
            frame.write_with(|chunk| bytes.write(chunk)).unwrap();
        }

        let mut reader = FrameReader::new(64).unwrap();
        reader.enable_read_ahead(4096).unwrap();
        let mut input = bytes.as_slice();
        let ReadProgress::Message(first) = reader.read_with(|buffer| input.read(buffer)).unwrap()
        else {
            panic!("expected the first frame");
        };
        assert!(input.is_empty());

        let mut incoming = Vec::new();
        collect_incoming(Ok(first), &mut reader, session, limit, &mut incoming).unwrap();
        assert_eq!(incoming.len(), limit);
        assert!(
            incoming
                .iter()
                .map(|(message, _)| message.sequence)
                .eq(1..last)
        );
        assert_eq!(reader.next_buffered().unwrap().unwrap().sequence, last);
        assert!(reader.next_buffered().unwrap().is_none());
    }
}
