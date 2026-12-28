// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use common::{
    HeartbeatSubscriber, Manager, TEST_TIMEOUT, append_frame, receive, registration, send,
};
use nixl_store_nsclient::rpc::{IncomingMessage, IncomingQueue, Rpc, RpcConfig};
use nixl_store_types::internal::RpcSessionId;
use nixl_store_types::manager_rpc::wire;

/// Exercise both directions with bounded batches so the peer obeys flow control.
struct Traffic {
    running: Arc<AtomicBool>,
    socket: TcpStream,
    peer: Option<JoinHandle<()>>,
    business: Option<JoinHandle<()>>,
}

impl Traffic {
    fn new(mut stream: TcpStream, incoming: IncomingQueue) -> Self {
        let socket = stream.try_clone().unwrap();
        let running = Arc::new(AtomicBool::new(true));
        let peer_running = running.clone();
        let (started, received) = mpsc::sync_channel(1);
        let business = thread::spawn(move || {
            let mut first = true;
            while let Some(request) = incoming.blocking_recv() {
                let IncomingMessage::ReleaseAuthorization(request) = request else {
                    panic!("expected ReleaseAuthorization");
                };
                if request
                    .responder
                    .respond(wire::GenericResponse {
                        code: wire::GenericResponseCode::Success as i32,
                        reason: String::new(),
                    })
                    .is_err()
                {
                    break;
                }
                if first {
                    let _ = started.send(());
                    first = false;
                }
            }
        });
        let peer = thread::spawn(move || {
            let mut request = wire::Message {
                session_id: 17,
                sequence: 1,
                payload: Some(wire::message::Payload::ReleaseAuthorization(
                    wire::ReleaseAuthorization::default(),
                )),
            };
            while peer_running.load(Ordering::Relaxed) {
                let mut bytes = Vec::new();
                for _ in 0..64 {
                    append_frame(&request, &mut bytes);
                    request.sequence += 1;
                }
                if stream.write_all(&bytes).is_err() {
                    break;
                }
                for _ in 0..64 {
                    let mut prefix = [0; 4];
                    if stream.read_exact(&mut prefix).is_err() {
                        return;
                    }
                    let mut payload = vec![0; u32::from_be_bytes(prefix) as usize];
                    if stream.read_exact(&mut payload).is_err() {
                        return;
                    }
                }
            }
        });
        received
            .recv_timeout(TEST_TIMEOUT)
            .expect("business traffic did not start");
        Self {
            running,
            socket,
            peer: Some(peer),
            business: Some(business),
        }
    }

    fn stop_peer(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        let _ = self.socket.shutdown(Shutdown::Both);
        if let Some(peer) = self.peer.take() {
            peer.join().unwrap();
        }
    }

    fn join_business(&mut self) {
        if let Some(business) = self.business.take() {
            business.join().unwrap();
        }
    }
}

impl Drop for Traffic {
    fn drop(&mut self) {
        self.stop_peer();
        // The RPC owner closes the business queue when it is shut down.
    }
}

#[test]
fn sustained_bidirectional_traffic_does_not_stall_shutdown() {
    let manager = Manager::new();
    let (mut rpc, incoming, stream) = manager.start_incoming(manager.config());
    let mut traffic = Traffic::new(stream, incoming);
    let (finished, received) = mpsc::sync_channel(1);
    let shutdown = thread::spawn(move || {
        let _ = finished.send(rpc.shutdown());
    });
    let result = received.recv_timeout(Duration::from_secs(1));
    traffic.stop_peer();
    if result.is_err() {
        received
            .recv_timeout(TEST_TIMEOUT)
            .expect("shutdown did not finish after peer stopped")
            .unwrap();
    }
    shutdown.join().unwrap();
    traffic.join_business();
    result.expect("traffic delayed shutdown").unwrap();
}

#[test]
fn sustained_bidirectional_traffic_does_not_stall_heartbeat_timers() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        heartbeat_interval: Duration::from_millis(50),
        ..manager.config()
    })
    .unwrap();
    let incoming = rpc.incoming_requests();
    let (logs, received) = mpsc::sync_channel(16);
    tracing::subscriber::with_default(HeartbeatSubscriber(logs), || {
        rpc.start(registration()).unwrap();
    });
    let stream = manager.register(&rpc, 17);
    let mut traffic = Traffic::new(stream, incoming);
    while received.try_recv().is_ok() {}
    let first = received.recv_timeout(Duration::from_secs(1));
    let second = received.recv_timeout(Duration::from_secs(1));
    traffic.stop_peer();
    rpc.shutdown().unwrap();
    traffic.join_business();
    first.expect("traffic prevented a heartbeat tick");
    second.expect("heartbeat timer did not advance under traffic");
}

#[test]
fn an_interrupted_response_is_discarded_before_a_new_session() {
    let manager = Manager::new();
    let config = RpcConfig {
        max_frame_bytes: 32 * 1024 * 1024,
        ..manager.config()
    };
    let (mut rpc, incoming, mut stream) = manager.start_incoming(config);
    send(
        &mut stream,
        &wire::Message {
            session_id: 17,
            sequence: 91,
            payload: Some(wire::message::Payload::InstallReadFence(
                wire::InstallReadFence::default(),
            )),
        },
    );
    let IncomingMessage::InstallReadFence(request) = manager.next(&incoming) else {
        panic!("expected InstallReadFence");
    };
    request
        .responder
        .respond(wire::ReadFenceInstalled {
            object_id: Some(wire::ObjectId {
                namespace: Vec::new(),
                key: vec![7; 16 * 1024 * 1024],
            }),
            ..Default::default()
        })
        .unwrap();
    let mut prefix = [0; 4];
    stream.read_exact(&mut prefix).unwrap();
    assert!(u32::from_be_bytes(prefix) > 16 * 1024 * 1024);
    stream.read_exact(&mut [0]).unwrap();
    drop(stream);

    let mut stream = manager.register(&rpc, 18);
    let sequence = common::submit_completion(
        &rpc.client(),
        RpcSessionId::new(18),
        wire::CompletionNotif::default(),
    )
    .unwrap();
    let request = receive(&mut stream);
    assert_eq!((request.session_id, request.sequence), (18, 1));
    assert_eq!(sequence.get(), request.sequence);
    assert!(matches!(
        request.payload,
        Some(wire::message::Payload::Completion(_))
    ));
    rpc.shutdown().unwrap();
}
