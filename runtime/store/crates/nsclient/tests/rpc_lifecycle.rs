// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::io::{self, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Barrier, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use common::{
    HeartbeatSubscriber, Manager, TEST_TIMEOUT, active, expect_closed, expect_registration,
    registered, registered_with_capacity, registered_with_limits, send,
};
use nixl_store_nsclient::rpc::{
    ConnectionState, Rpc, RpcConfig, RpcLifecycleError, TcpKeepaliveConfig,
};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};

fn registration() -> wire::RegisterRequest {
    wire::RegisterRequest {
        protocol_version: u32::from(PROTOCOL_VERSION.get()),
        segments: vec![wire::SegmentInfo {
            segment_id: 23,
            pool_epoch: 7,
            transport_metadata: vec![1, 2, 3],
            ..Default::default()
        }],
        transport_metadata: vec![8, 9, 10],
        ..Default::default()
    }
}

#[test]
fn registration_applies_configured_capacity_and_preserves_the_business_snapshot() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        incoming_request_queue_capacity: 7,
        ..manager.config()
    })
    .unwrap();
    let client_id = rpc.client_id().to_owned();
    let mut states = rpc.subscribe_connection_state();
    assert_eq!(rpc.connection_state(), ConnectionState::NotStarted);

    let snapshot = wire::RegisterRequest {
        incoming_request_queue_capacity: 999,
        max_frame_bytes: 999,
        client_id: "supplied identity is overwritten".to_owned(),
        ..registration()
    };
    rpc.start(snapshot.clone()).unwrap();
    assert_eq!(rpc.client_id(), client_id);
    let mut stream = manager.accept();
    assert_eq!(
        common::receive(&mut stream),
        wire::Message {
            session_id: 0,
            sequence: 0,
            payload: Some(wire::message::Payload::RegisterRequest(
                wire::RegisterRequest {
                    incoming_request_queue_capacity: 7,
                    max_frame_bytes: rpc.config().max_frame_bytes as u32,
                    client_id,
                    ..snapshot
                }
            )),
        }
    );
    manager.wait_for(&mut states, ConnectionState::Registering);
    send(&mut stream, &registered(11, 17));
    manager.wait_for(&mut states, active(11, 17));
    assert_eq!(rpc.connection_state(), active(11, 17));
    assert_eq!(
        manager.response(&rpc.incoming_responses()),
        registered(11, 17)
    );

    rpc.shutdown().unwrap();
    assert_eq!(rpc.connection_state(), ConnectionState::Stopped);
    expect_closed(&mut stream);
    rpc.shutdown().unwrap();
}

#[test]
fn a_started_rpc_cannot_start_twice_or_restart_after_shutdown() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(manager.config()).unwrap();
    rpc.start(registration()).unwrap();
    assert!(matches!(
        rpc.start(registration()),
        Err(RpcLifecycleError::AlreadyStarted)
    ));
    rpc.shutdown().unwrap();
    assert!(matches!(
        rpc.start(registration()),
        Err(RpcLifecycleError::AlreadyStarted)
    ));
}

#[test]
fn invalid_local_registration_does_not_start_the_worker() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(manager.config()).unwrap();
    let mut invalid = registration();
    invalid.protocol_version = 1;
    assert!(matches!(
        rpc.start(invalid),
        Err(RpcLifecycleError::RegistrationVersion {
            actual: 1,
            expected,
        }) if expected == u32::from(PROTOCOL_VERSION.get())
    ));
    assert_eq!(rpc.connection_state(), ConnectionState::NotStarted);

    // A local validation failure leaves the object usable for a valid start.
    rpc.start(registration()).unwrap();
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    rpc.shutdown().unwrap();

    let mut rpc = Rpc::new(RpcConfig {
        max_frame_bytes: 32,
        ..manager.config()
    })
    .unwrap();
    let oversized = wire::RegisterRequest {
        transport_metadata: vec![0; 64],
        ..registration()
    };
    assert!(matches!(
        rpc.start(oversized),
        Err(RpcLifecycleError::RegistrationTooLarge { size, maximum: 32 }) if size > 32
    ));
    assert_eq!(rpc.connection_state(), ConnectionState::NotStarted);
}

#[test]
fn ipv6_connection_completes_registration() {
    let listener = match TcpListener::bind("[::1]:0") {
        Ok(listener) => listener,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::AddrNotAvailable | io::ErrorKind::Unsupported
            ) =>
        {
            eprintln!("IPv6 loopback is unavailable: {error}");
            return;
        }
        Err(error) => panic!("could not bind IPv6 loopback listener: {error}"),
    };
    let manager = Manager::with_listener(listener);
    let (mut rpc, mut stream) = manager.start(manager.config());
    assert!(rpc.config().manager_addr.is_ipv6());
    assert!(stream.local_addr().unwrap().is_ipv6());
    assert!(stream.peer_addr().unwrap().is_ipv6());
    assert_eq!(rpc.connection_state(), active(11, 17));
    manager.barrier(&rpc, &mut stream);
    rpc.shutdown().unwrap();
    expect_closed(&mut stream);
}

#[test]
fn rejected_reregister_and_invalid_registration_responses_close_and_retry() {
    let valid = registered(11, 17);
    let mut cases = Vec::new();
    for (name, session_id, sequence) in [
        ("nonzero envelope session", 17, 0),
        ("nonzero envelope sequence", 0, 1),
    ] {
        cases.push((
            name,
            wire::Message {
                session_id,
                sequence,
                ..valid.clone()
            },
        ));
    }
    for (name, protocol_version, outcome) in [
        (
            "unsupported version",
            99,
            Some(wire::register_response::Outcome::Registered(
                wire::Registered {
                    peer_id: 11,
                    session_id: 17,
                },
            )),
        ),
        ("missing outcome", 1, None),
        (
            "zero peer ID",
            1,
            Some(wire::register_response::Outcome::Registered(
                wire::Registered {
                    peer_id: 0,
                    session_id: 17,
                },
            )),
        ),
        (
            "zero session ID",
            1,
            Some(wire::register_response::Outcome::Registered(
                wire::Registered {
                    peer_id: 11,
                    session_id: 0,
                },
            )),
        ),
        (
            "registration rejected",
            1,
            Some(wire::register_response::Outcome::Rejected(
                wire::RegisterRejected {
                    code: wire::RegisterRejectionCode::RegistrationFailed as i32,
                    reason: "retry later".to_owned(),
                },
            )),
        ),
        (
            "pool re-registration requested",
            1,
            Some(wire::register_response::Outcome::ReRegisterPool(
                wire::ReRegisterPool::default(),
            )),
        ),
    ] {
        cases.push((
            name,
            wire::Message {
                payload: Some(wire::message::Payload::RegisterResponse(
                    wire::RegisterResponse {
                        protocol_version,
                        incoming_request_queue_capacity: 256,
                        max_frame_bytes: 4 * 1024 * 1024,
                        outcome,
                    },
                )),
                ..valid.clone()
            },
        ));
    }
    cases.push((
        "zero incoming request capacity",
        registered_with_capacity(11, 17, 0),
    ));
    cases.push((
        "zero receive frame limit",
        registered_with_limits(11, 17, 256, 0),
    ));
    cases.push(("missing payload", wire::Message::default()));
    cases.push((
        "unexpected payload",
        wire::Message {
            session_id: 17,
            sequence: 1,
            payload: Some(wire::message::Payload::StartPutResponse(
                wire::StartPutResponse::default(),
            )),
        },
    ));

    for (name, response) in cases {
        let manager = Manager::new();
        let mut rpc = Rpc::new(manager.config()).unwrap();
        let mut states = rpc.subscribe_connection_state();
        rpc.start(registration()).unwrap();
        let mut rejected_stream = manager.accept();
        expect_registration(&mut rejected_stream, &registration());
        send(&mut rejected_stream, &response);
        expect_closed(&mut rejected_stream);

        let mut replacement = manager.accept();
        expect_registration(&mut replacement, &registration());
        send(&mut replacement, &valid);
        manager.wait_for(&mut states, active(11, 17));
        assert_eq!(rpc.connection_state(), active(11, 17), "{name}");
        let responses = rpc.incoming_responses();
        assert_eq!(manager.response(&responses), valid, "{name}");
        assert_eq!(
            responses.try_recv().map(|response| response.message),
            Err(mpsc::TryRecvError::Empty),
            "{name}"
        );
        rpc.shutdown().unwrap();
    }
}

#[test]
fn malformed_or_oversized_registration_frames_close_and_retry() {
    for bytes in [vec![0, 0, 0, 1, 0], u32::MAX.to_be_bytes().to_vec()] {
        let manager = Manager::new();
        let mut rpc = Rpc::new(manager.config()).unwrap();
        rpc.start(registration()).unwrap();
        let mut stream = manager.accept();
        expect_registration(&mut stream, &registration());
        stream.write_all(&bytes).unwrap();
        expect_closed(&mut stream);
        let mut replacement = manager.accept();
        expect_registration(&mut replacement, &registration());
        rpc.shutdown().unwrap();
    }
}

#[test]
fn registration_timeout_closes_the_connection_and_retries() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        register_timeout: Duration::from_millis(200),
        ..manager.config()
    })
    .unwrap();
    rpc.start(registration()).unwrap();
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    // Deliberately leave the handshake unanswered; a timeout, not server EOF,
    // must cause the client to disconnect and establish another connection.
    expect_closed(&mut stream);
    let mut replacement = manager.accept();
    expect_registration(&mut replacement, &registration());
    rpc.shutdown().unwrap();
}

#[test]
fn eof_reconnects_with_the_same_registration_and_new_sessions() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(manager.config()).unwrap();
    let client_id = rpc.client_id().to_owned();
    let mut states = rpc.subscribe_connection_state();
    rpc.start(registration()).unwrap();
    for (peer_id, session_id) in [(11, 17), (13, 19), (13, 23)] {
        let mut stream = manager.accept();
        let request = expect_registration(&mut stream, &registration());
        assert_eq!(request.client_id, client_id);
        manager.wait_for(&mut states, ConnectionState::Registering);
        send(&mut stream, &registered(peer_id, session_id));
        manager.wait_for(&mut states, active(peer_id, session_id));
        assert_eq!(
            manager.response(&rpc.incoming_responses()),
            registered(peer_id, session_id)
        );
        // Dropping the Manager socket ends this TCP connection while preserving
        // the Rpc object and its supplied registration snapshot.
        drop(stream);
    }
    rpc.shutdown().unwrap();
}

#[test]
fn active_protocol_errors_close_and_retry() {
    let notification = wire::Message {
        session_id: 17,
        sequence: 1,
        payload: Some(wire::message::Payload::ReleaseAuthorization(
            wire::ReleaseAuthorization::default(),
        )),
    };
    for message in [
        wire::Message {
            session_id: 19,
            ..notification.clone()
        },
        wire::Message {
            sequence: 0,
            ..notification.clone()
        },
        wire::Message {
            payload: Some(wire::message::Payload::StartGetRequest(
                wire::StartGetRequest::default(),
            )),
            ..notification.clone()
        },
        // Registration is only valid during the handshake, even with a valid
        // registration envelope and an otherwise successful outcome.
        registered(11, 17),
    ] {
        let manager = Manager::new();
        let mut rpc = Rpc::new(manager.config()).unwrap();
        let mut states = rpc.subscribe_connection_state();
        rpc.start(registration()).unwrap();
        let mut stream = manager.accept();
        expect_registration(&mut stream, &registration());
        send(&mut stream, &registered(11, 17));
        manager.wait_for(&mut states, active(11, 17));
        send(&mut stream, &message);
        expect_closed(&mut stream);
        let mut replacement = manager.accept();
        expect_registration(&mut replacement, &registration());
        rpc.shutdown().unwrap();
    }
}

#[test]
fn shutdown_interrupts_an_unanswered_handshake_and_publishes_stopped() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        register_timeout: Duration::from_secs(30),
        ..manager.config()
    })
    .unwrap();
    let mut states = rpc.subscribe_connection_state();
    rpc.start(registration()).unwrap();
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    manager.wait_for(&mut states, ConnectionState::Registering);

    let before = Instant::now();
    rpc.shutdown().unwrap();
    assert!(before.elapsed() < Duration::from_secs(2));
    manager.wait_for(&mut states, ConnectionState::Stopped);
    expect_closed(&mut stream);
}

#[test]
fn shutdown_interrupts_a_long_reconnect_delay() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        reconnect_delay: Duration::from_secs(30),
        ..manager.config()
    })
    .unwrap();
    let mut states = rpc.subscribe_connection_state();
    rpc.start(registration()).unwrap();
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    drop(stream);
    manager.wait_for(&mut states, ConnectionState::Retrying);

    let before = Instant::now();
    rpc.shutdown().unwrap();
    assert!(before.elapsed() < Duration::from_secs(2));
    assert_eq!(rpc.connection_state(), ConnectionState::Stopped);
}

#[test]
fn connection_refusal_retries_and_recovers_when_the_manager_starts_listening() {
    let mut manager = Manager::new();
    // Reserve a TCP address without listening, so it refuses connections and
    // cannot be taken by another test between refusal and server startup.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let mut rpc = Rpc::new(RpcConfig {
        manager_addr: socket.local_addr().unwrap(),
        reconnect_delay: Duration::from_millis(200),
        ..manager.config()
    })
    .unwrap();
    let mut states = rpc.subscribe_connection_state();
    rpc.start(registration()).unwrap();
    manager.wait_for(&mut states, ConnectionState::Retrying);

    manager.listener = {
        let _entered = manager.runtime.enter();
        socket.listen(16).unwrap()
    };
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    send(&mut stream, &registered(11, 17));
    manager.wait_for(&mut states, active(11, 17));
    rpc.shutdown().unwrap();
    expect_closed(&mut stream);
}

#[test]
fn dropping_the_rpc_stops_the_worker_and_closes_an_active_socket() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(manager.config()).unwrap();
    let mut states = rpc.subscribe_connection_state();
    rpc.start(registration()).unwrap();
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    send(&mut stream, &registered(11, 17));
    manager.wait_for(&mut states, active(11, 17));

    drop(rpc);
    manager.wait_for(&mut states, ConnectionState::Stopped);
    expect_closed(&mut stream);
}

#[test]
fn heartbeat_timer_logs_on_the_rpc_thread_without_sending_wire_messages() {
    let manager = Manager::new();
    let interval = Duration::from_millis(200);
    let mut rpc = Rpc::new(RpcConfig {
        heartbeat_interval: interval,
        ..manager.config()
    })
    .unwrap();
    let mut states = rpc.subscribe_connection_state();
    let (logs, received) = mpsc::sync_channel(16);
    // The scoped dispatcher must follow the worker even after start returns.
    tracing::subscriber::with_default(HeartbeatSubscriber(logs), || {
        rpc.start(registration()).unwrap();
    });
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    let registered_at = Instant::now();
    send(&mut stream, &registered(11, 17));
    manager.wait_for(&mut states, active(11, 17));

    let first = received.recv_timeout(TEST_TIMEOUT).unwrap();
    let second = received.recv_timeout(TEST_TIMEOUT).unwrap();
    // Generous slack distinguishes a delayed first tick from Tokio's default
    // immediately-ready initial interval tick without tight timing assertions.
    assert!(first.occurred.duration_since(registered_at) >= interval / 2);
    // Missed ticks are skipped; scheduler delays can bring two observed ticks
    // close together, so receiving the second event is the recurrence check.
    assert_eq!(first.thread_name.as_deref(), Some("nixl-store-rpc"));
    assert_eq!(second.thread_name.as_deref(), Some("nixl-store-rpc"));

    stream
        .set_read_timeout(Some(Duration::from_millis(50)))
        .unwrap();
    let mut byte = [0];
    match stream.read(&mut byte) {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) => {}
        other => panic!("heartbeat stand-in unexpectedly sent bytes: {other:?}"),
    }
    rpc.shutdown().unwrap();
}

#[test]
fn same_session_registration_is_not_forwarded_or_used_until_resume_is_implemented() {
    let manager = Manager::new();
    let (mut rpc, stream) = manager.start(manager.config());
    drop(stream);
    let mut replacement = manager.accept_registration();
    send(&mut replacement, &registered(11, 17));
    expect_closed(&mut replacement);
    assert_eq!(
        rpc.incoming_responses()
            .try_recv()
            .map(|response| response.message),
        Err(mpsc::TryRecvError::Empty)
    );
    let mut fresh = manager.accept_registration();
    manager.finish_registration(&rpc, &mut fresh, 19);
    assert_eq!(rpc.connection_state(), active(11, 19));
    rpc.shutdown().unwrap();
}

#[test]
fn registration_timeout_also_bounds_a_stalled_handshake_write() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        register_timeout: Duration::from_millis(200),
        max_frame_bytes: 32 * 1024 * 1024,
        send_buffer_bytes: Some(1024),
        ..manager.config()
    })
    .unwrap();
    rpc.start(wire::RegisterRequest {
        transport_metadata: vec![0; 16 * 1024 * 1024],
        ..registration()
    })
    .unwrap();
    let mut blocked = manager.accept();
    let mut byte = [0];
    assert_eq!(blocked.peek(&mut byte).unwrap(), 1);
    // Leave the large registration unread. A deadline that starts only after
    // write completion would never establish this replacement connection.
    let _replacement = manager.accept();
    rpc.shutdown().unwrap();
    io::copy(&mut blocked, &mut io::sink()).unwrap();
}

#[test]
fn shutdown_before_start_closes_both_queues_and_prevents_later_start() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(manager.config()).unwrap();
    let requests = rpc.incoming_requests();
    let responses = rpc.incoming_responses();
    let barrier = Arc::new(Barrier::new(5));
    let (sender, receiver) = mpsc::channel();
    let mut consumers = Vec::new();
    for _ in 0..2 {
        let queue = requests.clone();
        let barrier = barrier.clone();
        let sender = sender.clone();
        consumers.push(thread::spawn(move || {
            barrier.wait();
            sender.send(queue.blocking_recv().is_none()).unwrap();
        }));
    }
    for _ in 0..2 {
        let queue = responses.clone();
        let barrier = barrier.clone();
        let sender = sender.clone();
        consumers.push(thread::spawn(move || {
            barrier.wait();
            sender.send(queue.blocking_recv().is_none()).unwrap();
        }));
    }
    barrier.wait();
    rpc.shutdown().unwrap();
    for _ in 0..4 {
        assert!(receiver.recv_timeout(TEST_TIMEOUT).unwrap());
    }
    for consumer in consumers {
        consumer.join().unwrap();
    }
    assert!(matches!(
        requests.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
    assert_eq!(
        responses.try_recv().map(|response| response.message),
        Err(mpsc::TryRecvError::Disconnected)
    );
    assert_eq!(rpc.connection_state(), ConnectionState::Stopped);
    assert!(matches!(
        rpc.start(registration()),
        Err(RpcLifecycleError::AlreadyStarted)
    ));
    rpc.shutdown().unwrap();
}

#[test]
fn configured_keepalive_nodelay_and_socket_buffers_allow_registration_and_requests() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        tcp_nodelay: false,
        tcp_keepalive: Some(TcpKeepaliveConfig {
            idle: Duration::from_secs(60),
            interval: Duration::from_secs(15),
            retries: 3,
        }),
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(64 * 1024),
        ..manager.config()
    });
    manager.barrier(&rpc, &mut stream);
    assert_eq!(rpc.connection_state(), active(11, 17));
    rpc.shutdown().unwrap();
}
