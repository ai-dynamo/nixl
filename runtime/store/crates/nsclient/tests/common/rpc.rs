// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use nixl_store_nsclient::rpc::{
    ConnectionObserver, ConnectionState, IncomingMessage, IncomingQueue, ResponseQueue, Rpc,
    RpcClient, RpcConfig, RpcError,
};
use nixl_store_types::internal::{PeerId, RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};
use prost::Message as _;
use tokio::runtime::{Builder, Runtime};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

pub const TEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Standard-library sockets and explicit protobuf framing keep this peer
/// independent of the RPC implementation. Tokio supplies deadlines for waits.
pub struct Manager {
    pub runtime: Runtime,
    pub listener: tokio::net::TcpListener,
}

impl Manager {
    pub fn new() -> Self {
        Self::with_listener(TcpListener::bind("127.0.0.1:0").unwrap())
    }

    pub fn with_listener(listener: TcpListener) -> Self {
        listener.set_nonblocking(true).unwrap();
        let runtime = Builder::new_current_thread().enable_all().build().unwrap();
        let listener = {
            let _entered = runtime.enter();
            tokio::net::TcpListener::from_std(listener).unwrap()
        };
        Self { runtime, listener }
    }

    pub fn config(&self) -> RpcConfig {
        RpcConfig {
            connect_timeout: Duration::from_secs(2),
            register_timeout: Duration::from_secs(2),
            reconnect_delay: Duration::from_millis(10),
            heartbeat_interval: Duration::from_secs(30),
            ..RpcConfig::new(self.listener.local_addr().unwrap())
        }
    }

    pub fn accept(&self) -> TcpStream {
        let (stream, _) = self.runtime.block_on(async {
            tokio::time::timeout(TEST_TIMEOUT, self.listener.accept())
                .await
                .expect("RPC did not connect before test deadline")
                .unwrap()
        });
        let stream = stream.into_std().unwrap();
        stream.set_nonblocking(false).unwrap();
        stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(TEST_TIMEOUT)).unwrap();
        stream
    }

    pub fn accept_registration(&self) -> TcpStream {
        let mut stream = self.accept();
        expect_registration(&mut stream, &registration());
        stream
    }

    pub fn wait_for(&self, states: &mut ConnectionObserver, expected: ConnectionState) {
        self.runtime.block_on(async {
            tokio::time::timeout(TEST_TIMEOUT, async {
                while states.current() != expected {
                    states.changed().await.expect("RPC state channel closed");
                }
            })
            .await
            .unwrap_or_else(|_| panic!("expected {expected:?}, got {:?}", states.current()));
        });
    }

    pub fn finish_registration(&self, rpc: &Rpc, stream: &mut TcpStream, session: u64) {
        self.finish_registration_with_capacity(rpc, stream, session, 256);
    }

    pub fn finish_registration_with_capacity(
        &self,
        rpc: &Rpc,
        stream: &mut TcpStream,
        session: u64,
        capacity: u64,
    ) {
        self.finish_registration_with_limits(
            rpc,
            stream,
            session,
            capacity,
            rpc.config().max_frame_bytes as u32,
        );
    }

    pub fn finish_registration_with_limits(
        &self,
        rpc: &Rpc,
        stream: &mut TcpStream,
        session: u64,
        capacity: u64,
        max_frame_bytes: u32,
    ) {
        let mut states = rpc.subscribe_connection_state();
        let response = registered_with_limits(11, session, capacity, max_frame_bytes);
        send(stream, &response);
        self.wait_for(&mut states, active(11, session));
        assert_eq!(self.response(&rpc.incoming_responses()), response);
    }

    pub fn register(&self, rpc: &Rpc, session: u64) -> TcpStream {
        let mut stream = self.accept_registration();
        self.finish_registration(rpc, &mut stream, session);
        stream
    }

    pub fn start(&self, config: RpcConfig) -> (Rpc, TcpStream) {
        self.start_with_capacity(config, 256)
    }

    pub fn start_with_capacity(&self, config: RpcConfig, capacity: u64) -> (Rpc, TcpStream) {
        let mut rpc = Rpc::new(config).unwrap();
        rpc.start(registration()).unwrap();
        let mut stream = self.accept_registration();
        self.finish_registration_with_capacity(&rpc, &mut stream, 17, capacity);
        (rpc, stream)
    }

    pub fn start_incoming(&self, config: RpcConfig) -> (Rpc, IncomingQueue, TcpStream) {
        let mut rpc = Rpc::new(config).unwrap();
        let incoming = rpc.incoming_requests();
        rpc.start(registration()).unwrap();
        let stream = self.register(&rpc, 17);
        (rpc, incoming, stream)
    }

    pub fn next(&self, incoming: &IncomingQueue) -> IncomingMessage {
        queue_result(|| incoming.try_recv())
    }

    pub fn response(&self, incoming: &ResponseQueue) -> wire::Message {
        queue_result(|| incoming.try_recv()).message
    }

    pub fn next_response(&self, incoming: &ResponseQueue) -> wire::Message {
        self.response(incoming)
    }

    /// Receiving this response proves that earlier Manager frames were dispatched.
    pub fn barrier(&self, rpc: &Rpc, stream: &mut TcpStream) {
        let state = rpc.connection_state();
        let ConnectionState::Active { session_id, .. } = state else {
            panic!("barrier needs an active connection, got {state:?}");
        };
        let sequence =
            submit_clear(&rpc.client(), session_id, wire::ClearRequest::default()).unwrap();
        let request = receive(stream);
        assert_eq!(request.sequence, sequence.get());
        assert!(matches!(
            request.payload,
            Some(wire::message::Payload::ClearRequest(_))
        ));
        let response = wire::Message {
            session_id: request.session_id,
            sequence: request.sequence,
            payload: Some(wire::message::Payload::ClearResponse(
                wire::ClearResponse::default(),
            )),
        };
        send(stream, &response);
        assert_eq!(self.response(&rpc.incoming_responses()), response);
    }
}

pub fn registration() -> wire::RegisterRequest {
    wire::RegisterRequest {
        protocol_version: u32::from(PROTOCOL_VERSION.get()),
        ..Default::default()
    }
}

pub fn registration_outcome(outcome: wire::register_response::Outcome) -> wire::Message {
    wire::Message {
        session_id: 0,
        sequence: 0,
        payload: Some(wire::message::Payload::RegisterResponse(
            wire::RegisterResponse {
                protocol_version: u32::from(PROTOCOL_VERSION.get()),
                incoming_request_queue_capacity: 256,
                max_frame_bytes: 4 * 1024 * 1024,
                outcome: Some(outcome),
            },
        )),
    }
}

pub fn registered(peer_id: u64, session_id: u64) -> wire::Message {
    registration_outcome(wire::register_response::Outcome::Registered(
        wire::Registered {
            peer_id,
            session_id,
        },
    ))
}

pub fn registered_with_capacity(peer_id: u64, session_id: u64, capacity: u64) -> wire::Message {
    let mut message = registered(peer_id, session_id);
    let Some(wire::message::Payload::RegisterResponse(response)) = &mut message.payload else {
        unreachable!()
    };
    response.incoming_request_queue_capacity = capacity;
    message
}

pub fn registered_with_limits(
    peer_id: u64,
    session_id: u64,
    capacity: u64,
    max_frame_bytes: u32,
) -> wire::Message {
    let mut message = registered_with_capacity(peer_id, session_id, capacity);
    let Some(wire::message::Payload::RegisterResponse(response)) = &mut message.payload else {
        unreachable!()
    };
    response.max_frame_bytes = max_frame_bytes;
    message
}

pub fn registration_response(session: u64) -> wire::Message {
    registered(11, session)
}

pub fn active(peer_id: u64, session_id: u64) -> ConnectionState {
    ConnectionState::Active {
        peer_id: PeerId::new(peer_id),
        session_id: RpcSessionId::new(session_id),
    }
}

pub fn frame(message: &wire::Message) -> Vec<u8> {
    let mut bytes = Vec::new();
    append_frame(message, &mut bytes);
    bytes
}

pub fn append_frame(message: &wire::Message, bytes: &mut Vec<u8>) {
    bytes.extend(u32::try_from(message.encoded_len()).unwrap().to_be_bytes());
    message.encode(bytes).unwrap();
}

pub fn send(stream: &mut TcpStream, message: &wire::Message) {
    stream.write_all(&frame(message)).unwrap();
}

/// Returns the larger actual buffer size; the OS may adjust the requested size.
pub fn set_small_socket_buffers(stream: &TcpStream, bytes: usize) -> usize {
    let socket = socket2::SockRef::from(stream);
    socket.set_send_buffer_size(bytes).unwrap();
    socket.set_recv_buffer_size(bytes).unwrap();
    socket
        .send_buffer_size()
        .unwrap()
        .max(socket.recv_buffer_size().unwrap())
}

pub fn receive(stream: &mut TcpStream) -> wire::Message {
    let mut prefix = [0; 4];
    stream.read_exact(&mut prefix).unwrap();
    let length = u32::from_be_bytes(prefix) as usize;
    assert!(
        length <= 32 * 1024 * 1024,
        "unexpected test frame length {length}"
    );
    let mut payload = vec![0; length];
    stream.read_exact(&mut payload).unwrap();
    wire::Message::decode(payload.as_slice()).unwrap()
}

pub fn expect_registration(
    stream: &mut TcpStream,
    expected: &wire::RegisterRequest,
) -> wire::RegisterRequest {
    let message = receive(stream);
    assert_eq!((message.session_id, message.sequence), (0, 0));
    let Some(wire::message::Payload::RegisterRequest(request)) = message.payload else {
        panic!("expected RegisterRequest");
    };
    assert_ne!(request.incoming_request_queue_capacity, 0);
    assert_ne!(request.max_frame_bytes, 0);
    assert!(!request.client_id.is_empty());
    // Capacity and identity belong to transport, not the business snapshot.
    let expected = wire::RegisterRequest {
        incoming_request_queue_capacity: request.incoming_request_queue_capacity,
        max_frame_bytes: request.max_frame_bytes,
        client_id: request.client_id.clone(),
        ..expected.clone()
    };
    assert_eq!(request, expected);
    request
}

pub fn expect_closed(stream: &mut TcpStream) {
    let mut byte = [0];
    match stream.read(&mut byte) {
        Ok(0) => {}
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted
            ) => {}
        other => panic!("expected RPC to close its socket, got {other:?}"),
    }
}

/// Keep queue tests bounded without leaving blocked helper threads behind.
pub fn queue_result<T>(mut receive: impl FnMut() -> Result<T, mpsc::TryRecvError>) -> T {
    let deadline = Instant::now() + TEST_TIMEOUT;
    loop {
        match receive() {
            Ok(message) => return message,
            Err(mpsc::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "queue receive exceeded test deadline"
                );
                thread::sleep(Duration::from_millis(1));
            }
            Err(mpsc::TryRecvError::Disconnected) => panic!("queue closed prematurely"),
        }
    }
}

pub struct HeartbeatLog {
    pub occurred: Instant,
    pub thread_name: Option<String>,
}

pub struct HeartbeatSubscriber(pub mpsc::SyncSender<HeartbeatLog>);

#[derive(Default)]
struct MessageVisitor(String);

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

impl Subscriber for HeartbeatSubscriber {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut message = MessageVisitor::default();
        event.record(&mut message);
        if message.0.contains("TODO: heartbeat message is not defined") {
            let _ = self.0.try_send(HeartbeatLog {
                occurred: Instant::now(),
                thread_name: std::thread::current().name().map(str::to_owned),
            });
        }
    }

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

// Existing transport tests reserve one credit per call; ownership tests reserve
// batches and pass/reuse credits directly.
macro_rules! submissions {
    ($(($helper:ident, $method:ident, $request:ty)),+ $(,)?) => {$(
        pub fn $helper(
            client: &RpcClient,
            session: RpcSessionId,
            request: $request,
        ) -> Result<RequestSeq, RpcError> {
            let credit = client.reserve_credits(session, 1)?.pop().unwrap();
            client.$method(credit, request).map_err(|error| error.error)
        }
    )+};
}
submissions!(
    (submit_start_put, start_put, wire::StartPutRequest),
    (submit_commit, commit, wire::CommitRequest),
    (submit_abort_put, abort_put, wire::AbortPutRequest),
    (submit_start_get, start_get, wire::StartGetRequest),
    (submit_clear, clear, wire::ClearRequest),
    (submit_size_query, size_query, wire::SizeQueryRequest),
    (
        submit_stable_metadata_query,
        stable_metadata_query,
        wire::StableMetadataQueryRequest
    ),
    (submit_completion, completion, wire::CompletionNotif),
    (submit_write_failed, write_failed, wire::WriteFailed),
);
