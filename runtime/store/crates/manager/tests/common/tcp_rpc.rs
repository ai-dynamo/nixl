// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::mpsc::TryRecvError;
use std::thread;
use std::time::{Duration, Instant};

use nixl_store_manager::rpc::tcp::{
    IncomingMessage, IncomingQueue, IncomingResponse, Peer, ResponseQueue, Rpc, RpcClient,
    RpcConfig, RpcError,
};
use nixl_store_types::internal::{PeerId, RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};
use prost::Message as _;

pub const TEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Single-request convenience for scenarios that do not retain or reuse credits.
pub trait SubmitRequest {
    fn submit_install_read_fence(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        request: wire::InstallReadFence,
    ) -> Result<RequestSeq, RpcError>;
    fn submit_resolve_read_fence(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        request: wire::ResolveReadFence,
    ) -> Result<RequestSeq, RpcError>;
    fn submit_release_authorization(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        request: wire::ReleaseAuthorization,
    ) -> Result<RequestSeq, RpcError>;
}

impl SubmitRequest for RpcClient {
    fn submit_install_read_fence(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        request: wire::InstallReadFence,
    ) -> Result<RequestSeq, RpcError> {
        let credit = self.reserve_credits(peer, session, 1)?.pop().unwrap();
        self.install_read_fence(credit, request)
            .map_err(|failed| failed.error)
    }

    fn submit_resolve_read_fence(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        request: wire::ResolveReadFence,
    ) -> Result<RequestSeq, RpcError> {
        let credit = self.reserve_credits(peer, session, 1)?.pop().unwrap();
        self.resolve_read_fence(credit, request)
            .map_err(|failed| failed.error)
    }

    fn submit_release_authorization(
        &self,
        peer: PeerId,
        session: RpcSessionId,
        request: wire::ReleaseAuthorization,
    ) -> Result<RequestSeq, RpcError> {
        let credit = self.reserve_credits(peer, session, 1)?.pop().unwrap();
        self.release_authorization(credit, request)
            .map_err(|failed| failed.error)
    }
}

pub fn config() -> RpcConfig {
    RpcConfig {
        register_timeout: Duration::from_secs(2),
        accept_retry_delay: Duration::from_millis(10),
        heartbeat_interval: Duration::from_secs(30),
        max_connections: 16,
        incoming_response_queue_capacity: 128,
        per_peer_request_queue_capacity: 32,
        per_peer_response_queue_capacity: 32,
        max_in_flight_requests: 32,
        ..RpcConfig::new("127.0.0.1:0".parse().unwrap())
    }
}

pub struct Harness {
    pub rpc: Rpc,
    pub incoming: IncomingQueue,
    pub addr: SocketAddr,
}

impl Harness {
    pub fn new(config: RpcConfig) -> Self {
        let mut rpc = Rpc::new(config).unwrap();
        let incoming = rpc.take_incoming_requests().unwrap().remove(0);
        let addr = rpc.start().unwrap();
        assert_eq!(rpc.local_addr(), Some(addr));
        Self {
            rpc,
            incoming,
            addr,
        }
    }

    pub fn start() -> Self {
        Self::new(config())
    }

    pub fn register(&mut self, peer_id: u64) -> (Client, Peer) {
        self.register_with_capacity(peer_id, 32)
    }

    pub fn register_with_capacity(&mut self, peer_id: u64, capacity: u64) -> (Client, Peer) {
        self.register_with_limits(peer_id, capacity, self.rpc.config().max_frame_bytes as u32)
    }

    pub fn register_with_limits(
        &mut self,
        peer_id: u64,
        capacity: u64,
        max_frame_bytes: u32,
    ) -> (Client, Peer) {
        let mut client = Client::connect(self.addr);
        let mut message = registration();
        let Some(wire::message::Payload::RegisterRequest(payload)) = &mut message.payload else {
            unreachable!()
        };
        payload.incoming_request_queue_capacity = capacity;
        payload.max_frame_bytes = max_frame_bytes;
        client.send(&message);
        let IncomingMessage::Register(request) = next(&mut self.incoming) else {
            panic!("expected registration request");
        };
        let session_id = request.session_id;
        let remote_addr = request.remote_addr;
        assert_eq!(
            request.payload.protocol_version,
            u32::from(PROTOCOL_VERSION.get())
        );
        request.responder.accept(PeerId::new(peer_id)).unwrap();
        let response = client.receive();
        let Some(wire::message::Payload::RegisterResponse(payload)) = &response.payload else {
            panic!("expected RegisterResponse");
        };
        assert_eq!(
            payload.incoming_request_queue_capacity,
            self.rpc.config().per_peer_request_queue_capacity as u64
        );
        assert_eq!(
            payload.max_frame_bytes,
            self.rpc.config().max_frame_bytes as u32
        );
        expect_registered(&response, peer_id, session_id.get());
        let IncomingMessage::Registered(peer) = next(&mut self.incoming) else {
            panic!("expected registration completion");
        };
        assert_eq!(peer.peer_id, PeerId::new(peer_id));
        assert_eq!(peer.session_id, session_id);
        assert_eq!(peer.remote_addr, remote_addr);
        (client, peer)
    }
}

pub struct Client {
    pub stream: TcpStream,
}

impl Client {
    pub fn connect(addr: SocketAddr) -> Self {
        let stream = TcpStream::connect_timeout(&addr, TEST_TIMEOUT).unwrap();
        stream.set_nodelay(true).unwrap();
        stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(TEST_TIMEOUT)).unwrap();
        Self { stream }
    }

    pub fn send(&mut self, message: &wire::Message) {
        send(&mut self.stream, message);
    }

    pub fn receive(&mut self) -> wire::Message {
        receive(&mut self.stream)
    }
}

pub fn registration() -> wire::Message {
    wire::Message {
        session_id: 0,
        sequence: 0,
        payload: Some(wire::message::Payload::RegisterRequest(
            wire::RegisterRequest {
                protocol_version: u32::from(PROTOCOL_VERSION.get()),
                incoming_request_queue_capacity: 32,
                // The independent test peer accepts large-transfer fixtures.
                max_frame_bytes: 8 * 1024 * 1024,
                client_id: "1,1,t".to_owned(),
                ..Default::default()
            },
        )),
    }
}

pub fn expect_registered(message: &wire::Message, peer_id: u64, session_id: u64) {
    assert_eq!((message.session_id, message.sequence), (0, 0));
    let Some(wire::message::Payload::RegisterResponse(response)) = &message.payload else {
        panic!("expected RegisterResponse, got {message:?}");
    };
    assert_eq!(response.protocol_version, u32::from(PROTOCOL_VERSION.get()));
    let Some(wire::register_response::Outcome::Registered(registered)) = &response.outcome else {
        panic!("expected Registered, got {response:?}");
    };
    assert_eq!(registered.peer_id, peer_id);
    assert_eq!(registered.session_id, session_id);
    assert_ne!(session_id, 0);
}

pub fn send(stream: &mut TcpStream, message: &wire::Message) {
    let bytes = message.encode_to_vec();
    let length = u32::try_from(bytes.len()).unwrap().to_be_bytes();
    stream.write_all(&length).unwrap();
    stream.write_all(&bytes).unwrap();
}

pub fn receive(stream: &mut TcpStream) -> wire::Message {
    let mut prefix = [0; 4];
    stream.read_exact(&mut prefix).unwrap();
    let length = u32::from_be_bytes(prefix) as usize;
    assert!(
        length <= 64 * 1024 * 1024,
        "unexpected test frame length {length}"
    );
    let mut bytes = vec![0; length];
    stream.read_exact(&mut bytes).unwrap();
    wire::Message::decode(bytes.as_slice()).unwrap()
}

pub fn expect_closed(stream: &mut TcpStream) {
    stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
    match stream.read(&mut [0]) {
        Ok(0) => {}
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted
            ) => {}
        other => panic!("expected closed connection, got {other:?}"),
    }
}

pub fn next(incoming: &mut IncomingQueue) -> IncomingMessage {
    wait_result(|| incoming.try_recv())
}

pub fn next_response(incoming: &ResponseQueue) -> IncomingResponse {
    wait_result(|| incoming.try_recv())
}

pub fn wait_result<T>(mut receive: impl FnMut() -> Result<T, TryRecvError>) -> T {
    let deadline = Instant::now() + TEST_TIMEOUT;
    loop {
        match receive() {
            Ok(message) => return message,
            Err(TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "RPC business queue did not receive before deadline"
                );
                thread::sleep(Duration::from_millis(1));
            }
            Err(TryRecvError::Disconnected) => panic!("RPC queue closed prematurely"),
        }
    }
}
