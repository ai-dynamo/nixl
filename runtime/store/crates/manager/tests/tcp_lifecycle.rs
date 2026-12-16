// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/tcp_rpc.rs"]
mod common;

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use common::SubmitRequest;
use common::{
    Client, Harness, TEST_TIMEOUT, config, expect_closed, expect_registered, next, registration,
};
use nixl_store_manager::rpc::tcp::{IncomingMessage, Rpc, RpcConfig, RpcError, RpcLifecycleError};
use nixl_store_types::internal::PeerId;
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;
use socket2::SockRef;

#[test]
fn ipv6_listener_accepts_and_registers_a_tcp_client() {
    let mut rpc = Rpc::new(RpcConfig {
        listen_addr: "[::1]:0".parse().unwrap(),
        ..config()
    })
    .unwrap();
    let incoming = rpc.take_incoming_requests().unwrap().remove(0);
    let addr = match rpc.start() {
        Ok(addr) => addr,
        Err(RpcLifecycleError::Io(error))
            if matches!(
                error.kind(),
                io::ErrorKind::AddrNotAvailable | io::ErrorKind::Unsupported
            ) =>
        {
            eprintln!("IPv6 loopback is unavailable; skipping registration test: {error}");
            return;
        }
        Err(error) => panic!("IPv6 Manager listener failed: {error}"),
    };
    assert!(addr.is_ipv6());
    let mut manager = Harness {
        rpc,
        incoming,
        addr,
    };
    let (mut client, peer) = manager.register(11);
    assert!(client.stream.peer_addr().unwrap().is_ipv6());
    assert!(peer.remote_addr.is_ipv6());
    manager.rpc.shutdown().unwrap();
    expect_closed(&mut client.stream);
}

#[test]
fn start_binds_before_returning_and_each_rpc_can_only_start_once() {
    let mut harness = Harness::start();
    assert_ne!(harness.addr.port(), 0);
    assert!(harness.rpc.take_incoming_requests().is_none());
    assert!(matches!(
        harness.rpc.start(),
        Err(RpcLifecycleError::AlreadyStarted)
    ));
    let (mut client, _) = harness.register(11);
    harness.rpc.shutdown().unwrap();
    expect_closed(&mut client.stream);
    assert!(matches!(
        harness.rpc.start(),
        Err(RpcLifecycleError::AlreadyStarted)
    ));
    harness.rpc.shutdown().unwrap();
}

#[test]
fn shutdown_before_start_closes_queues_and_prevents_starting() {
    let mut rpc = Rpc::new(config()).unwrap();
    let mut incoming = rpc.take_incoming_requests().unwrap().remove(0);
    let responses = rpc.incoming_responses();
    assert_eq!(rpc.local_addr(), None);
    rpc.shutdown().unwrap();
    assert!(incoming.blocking_recv().is_none());
    assert!(responses.blocking_recv().is_none());
    assert!(rpc.start().is_err());
}

#[test]
fn bind_failure_is_reported_without_publishing_a_listener() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut rpc = Rpc::new(RpcConfig {
        listen_addr: listener.local_addr().unwrap(),
        ..config()
    })
    .unwrap();
    assert!(rpc.start().is_err());
    assert_eq!(rpc.local_addr(), None);
    rpc.shutdown().unwrap();
}

#[test]
fn registration_is_forwarded_before_the_wire_reply_and_preserves_its_snapshot() {
    let mut harness = Harness::start();
    let mut client = Client::connect(harness.addr);
    let mut message = registration();
    let Some(wire::message::Payload::RegisterRequest(payload)) = &mut message.payload else {
        unreachable!()
    };
    payload.transport_metadata = vec![7, 9, 11];
    client.send(&message);
    let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
        panic!("expected registration");
    };
    assert_eq!(request.remote_addr, client.stream.local_addr().unwrap());
    assert_eq!(request.payload.transport_metadata, vec![7, 9, 11]);
    assert_ne!(request.session_id.get(), 0);
    assert!(request.responder.is_valid());
    client
        .stream
        .set_read_timeout(Some(Duration::from_millis(50)))
        .unwrap();
    assert!(matches!(
        client.stream.read(&mut [0]),
        Err(error) if matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
    ));
    client.stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
    let session_id = request.session_id;
    request.responder.accept(PeerId::new(23)).unwrap();
    expect_registered(&client.receive(), 23, session_id.get());
    let IncomingMessage::Registered(peer) = next(&mut harness.incoming) else {
        panic!("expected registration completion");
    };
    assert_eq!(peer.peer_id, PeerId::new(23));
    assert_eq!(peer.session_id, session_id);
}

#[test]
fn registration_advertises_the_per_peer_incoming_request_capacity() {
    let mut harness = Harness::new(RpcConfig {
        per_peer_request_queue_capacity: 9,
        max_in_flight_requests: 2,
        ..config()
    });
    // The helper checks the advertised value against the configured per-peer cap.
    let (_client, _) = harness.register(11);
}

#[test]
fn dequeued_registration_keeps_room_for_its_registered_event() {
    let mut harness = Harness::new(RpcConfig {
        max_connections: 2,
        per_peer_request_queue_capacity: 1,
        register_timeout: TEST_TIMEOUT * 2,
        ..config()
    });
    let mut first = Client::connect(harness.addr);
    first.send(&registration());
    let IncomingMessage::Register(pending) = next(&mut harness.incoming) else {
        panic!("expected first registration");
    };

    // Both clients have a backed window and lifecycle slots. A held business
    // decision must not keep another client from registering.
    let mut second = Client::connect(harness.addr);
    second.send(&registration());
    let IncomingMessage::Register(other) = next(&mut harness.incoming) else {
        panic!("expected second registration");
    };

    let session = pending.session_id;
    pending.responder.accept(PeerId::new(41)).unwrap();
    expect_registered(&first.receive(), 41, session.get());
    let other_session = other.session_id;
    other.responder.accept(PeerId::new(42)).unwrap();
    expect_registered(&second.receive(), 42, other_session.get());

    // Leave both Registered events queued while each client fills its window.
    first.send(&wire::Message {
        session_id: session.get(),
        sequence: 71,
        payload: Some(wire::message::Payload::ClearRequest(
            wire::ClearRequest::default(),
        )),
    });
    second.send(&wire::Message {
        session_id: other_session.get(),
        sequence: 72,
        payload: Some(wire::message::Payload::ClearRequest(
            wire::ClearRequest::default(),
        )),
    });
    let mut registered = HashSet::new();
    let mut requests = HashSet::new();
    for _ in 0..4 {
        match next(&mut harness.incoming) {
            IncomingMessage::Registered(peer) => {
                registered.insert(peer.session_id);
            }
            IncomingMessage::Clear(request) => {
                requests.insert(request.request_id.session_id());
                request
                    .responder
                    .respond(wire::ClearResponse::default())
                    .unwrap();
            }
            other => panic!("unexpected lifecycle event: {other:?}"),
        }
    }
    assert_eq!(registered, HashSet::from([session, other_session]));
    assert_eq!(requests, registered);
    assert_eq!(first.receive().sequence, 71);
    assert_eq!(second.receive().sequence, 72);
    harness.rpc.shutdown().unwrap();
    expect_closed(&mut first.stream);
    expect_closed(&mut second.stream);
}

#[test]
fn failed_registration_returns_its_client_slot_after_disconnect_dequeue() {
    for outcome in ["rejected", "abandoned", "eof", "timeout"] {
        let mut harness = Harness::new(RpcConfig {
            max_connections: 1,
            per_peer_request_queue_capacity: 1,
            register_timeout: if outcome == "timeout" {
                Duration::from_millis(500)
            } else {
                TEST_TIMEOUT * 2
            },
            ..config()
        });
        let mut client = Client::connect(harness.addr);
        client.send(&registration());
        let IncomingMessage::Register(pending) = next(&mut harness.incoming) else {
            panic!("expected registration for {outcome}");
        };
        let session = pending.session_id;
        let mut pending = Some(pending);
        match outcome {
            "rejected" => {
                pending
                    .take()
                    .unwrap()
                    .responder
                    .reject(wire::RegisterRejected {
                        code: wire::RegisterRejectionCode::RegistrationFailed as i32,
                        reason: "test rejection".to_owned(),
                    })
                    .unwrap();
                assert!(matches!(
                    client.receive().payload,
                    Some(wire::message::Payload::RegisterResponse(_))
                ));
            }
            "abandoned" => drop(pending.take()),
            "eof" => client.stream.shutdown(std::net::Shutdown::Write).unwrap(),
            "timeout" => {}
            _ => unreachable!(),
        }
        expect_closed(&mut client.stream);
        // The closed connection's queue slot remains charged until its
        // Disconnected event reaches business logic.
        let mut refused = Client::connect(harness.addr);
        refused.send(&registration());
        expect_closed(&mut refused.stream);
        let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
            panic!("expected {outcome} registration disconnect");
        };
        assert_eq!(disconnected.session_id, session);
        assert_eq!(disconnected.peer_id, None);
        if let Some(pending) = pending {
            assert!(!pending.responder.is_valid());
        }

        assert!(matches!(
            harness.incoming.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        // Draining Disconnected returns the only client slot.
        let (_retry, _) = harness.register(43);
        harness.rpc.shutdown().unwrap();
    }
}

#[test]
fn extra_bytes_sent_with_register_request_close_pending_registration() {
    let mut harness = Harness::start();
    let mut client = Client::connect(harness.addr);
    let payload = registration().encode_to_vec();
    let mut bytes = Vec::from(u32::try_from(payload.len()).unwrap().to_be_bytes());
    bytes.extend_from_slice(&payload);
    bytes.push(0);
    client.stream.write_all(&bytes).unwrap();

    // Wait for the disconnect to purge the queued Register event.
    expect_closed(&mut client.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
        panic!("expected early-data disconnect");
    };
    assert_eq!(disconnected.peer_id, None);
    assert_eq!(
        disconnected.reason,
        "message received before registration completed"
    );
}

#[test]
fn zero_peer_request_capacity_closes_before_business_registration() {
    let mut harness = Harness::start();
    let mut client = Client::connect(harness.addr);
    let mut message = registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.incoming_request_queue_capacity = 0;
    client.send(&message);
    expect_closed(&mut client.stream);
    assert!(matches!(
        harness.incoming.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    let (_healthy, _) = harness.register(11);
}

#[test]
fn many_clients_can_wait_for_registration_without_blocking_the_listener() {
    let mut harness = Harness::start();
    let mut clients: Vec<_> = (0..8).map(|_| Client::connect(harness.addr)).collect();
    for (index, client) in clients.iter_mut().enumerate() {
        let mut message = registration();
        let Some(wire::message::Payload::RegisterRequest(payload)) = &mut message.payload else {
            unreachable!()
        };
        payload.transport_metadata = vec![index as u8];
        client.send(&message);
    }
    let mut sessions = HashSet::new();
    let mut requests = Vec::new();
    for _ in 0..clients.len() {
        let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
            panic!("expected a waiting registration");
        };
        assert!(sessions.insert(request.session_id));
        requests.push(request);
    }
    for request in requests {
        let index = usize::from(request.payload.transport_metadata[0]);
        let session_id = request.session_id;
        request
            .responder
            .accept(PeerId::new(100 + index as u64))
            .unwrap();
        expect_registered(
            &clients[index].receive(),
            100 + index as u64,
            session_id.get(),
        );
    }
    let mut registered = HashSet::new();
    for _ in 0..clients.len() {
        let IncomingMessage::Registered(peer) = next(&mut harness.incoming) else {
            panic!("expected registration completion");
        };
        assert!(registered.insert(peer.peer_id));
        assert!(sessions.contains(&peer.session_id));
    }
}

#[test]
fn rejected_registration_forwards_its_reason_and_closes_only_that_connection() {
    let mut harness = Harness::start();
    let mut client = Client::connect(harness.addr);
    client.send(&registration());
    let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
        panic!("expected registration");
    };
    let session_id = request.session_id;
    request
        .responder
        .reject(wire::RegisterRejected {
            code: wire::RegisterRejectionCode::RegistrationFailed as i32,
            reason: "test admission rejected".to_owned(),
        })
        .unwrap();
    let message = client.receive();
    assert_eq!((message.session_id, message.sequence), (0, 0));
    let Some(wire::message::Payload::RegisterResponse(response)) = message.payload else {
        panic!("expected registration rejection");
    };
    let Some(wire::register_response::Outcome::Rejected(rejected)) = response.outcome else {
        panic!("expected rejected outcome");
    };
    assert_eq!(rejected.reason, "test admission rejected");
    assert_eq!(
        rejected.code,
        wire::RegisterRejectionCode::RegistrationFailed as i32
    );
    expect_closed(&mut client.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
        panic!("expected disconnect");
    };
    assert_eq!(disconnected.session_id, session_id);
    assert_eq!(disconnected.peer_id, None);
    let (_healthy, _) = harness.register(24);
}

#[test]
fn oversized_registration_rejection_fails_locally_and_releases_connection_capacity() {
    let mut harness = Harness::new(RpcConfig {
        max_frame_bytes: 128,
        max_connections: 1,
        ..config()
    });
    let mut client = Client::connect(harness.addr);
    client.send(&registration());
    let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
        panic!("expected registration");
    };
    let old_session = request.session_id;
    assert!(matches!(
        request.responder.reject(wire::RegisterRejected {
            code: wire::RegisterRejectionCode::RegistrationFailed as i32,
            reason: "x".repeat(1024),
        }),
        Err(RpcError::MessageTooLarge { size, maximum: 128 }) if size > 128
    ));
    expect_closed(&mut client.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
        panic!("expected failed registration disconnect");
    };
    assert_eq!(disconnected.peer_id, None);
    assert_eq!(disconnected.session_id, old_session);
    assert!(matches!(
        harness.rpc.client().submit_install_read_fence(
            PeerId::new(35),
            old_session,
            wire::InstallReadFence::default(),
        ),
        Err(RpcError::NotConnected)
    ));
    let (_healthy, peer) = harness.register(35);
    assert_ne!(peer.session_id, old_session);
}

#[test]
fn invalid_first_messages_never_reach_business_registration() {
    let mut invalid = Vec::new();
    for (session_id, sequence) in [(1, 0), (0, 1), (1, 1)] {
        invalid.push(wire::Message {
            session_id,
            sequence,
            ..registration()
        });
    }
    invalid.push(wire::Message {
        session_id: 17,
        sequence: 1,
        payload: Some(wire::message::Payload::ClearRequest(
            wire::ClearRequest::default(),
        )),
    });
    invalid.push(wire::Message {
        payload: Some(wire::message::Payload::RegisterRequest(
            wire::RegisterRequest {
                protocol_version: 999,
                ..Default::default()
            },
        )),
        ..registration()
    });
    invalid.push(wire::Message::default());
    let mut missing_client_id = registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut missing_client_id.payload
    else {
        unreachable!()
    };
    request.client_id.clear();
    invalid.push(missing_client_id);
    for message in invalid {
        let mut harness = Harness::start();
        let mut client = Client::connect(harness.addr);
        client.send(&message);
        expect_rejected_or_closed(&mut client);
        assert!(matches!(
            harness.incoming.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        let (_healthy, _) = harness.register(25);
    }
}

#[test]
fn malformed_and_oversized_frames_do_not_stop_the_listener() {
    for bytes in [u32::MAX.to_be_bytes().to_vec(), vec![0, 0, 0, 1, 0xff]] {
        let mut harness = Harness::new(RpcConfig {
            max_frame_bytes: 1024,
            ..config()
        });
        let mut client = Client::connect(harness.addr);
        client.stream.write_all(&bytes).unwrap();
        expect_closed(&mut client.stream);
        assert!(matches!(
            harness.incoming.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        let (_healthy, _) = harness.register(26);
    }
}

#[test]
fn registration_timeout_covers_an_idle_socket_and_invalidates_a_held_responder() {
    for send_request in [false, true] {
        let mut harness = Harness::new(RpcConfig {
            register_timeout: Duration::from_millis(500),
            ..config()
        });
        let mut client = Client::connect(harness.addr);
        let pending = if send_request {
            client.send(&registration());
            let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
                panic!("expected registration");
            };
            Some(request)
        } else {
            None
        };
        expect_closed(&mut client.stream);
        if let Some(pending) = pending {
            let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
                panic!("expected timeout disconnect after business registration");
            };
            assert_eq!(disconnected.peer_id, None);
            assert_eq!(pending.session_id, disconnected.session_id);
            assert!(!pending.responder.is_valid());
            assert!(pending.responder.accept(PeerId::new(27)).is_err());
        } else {
            assert!(matches!(
                harness.incoming.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ));
        }
    }
}

#[test]
fn dropping_an_unused_registration_responder_closes_the_connection() {
    let mut harness = Harness::start();
    let mut client = Client::connect(harness.addr);
    client.send(&registration());
    let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
        panic!("expected registration");
    };
    drop(request);
    expect_closed(&mut client.stream);
    assert!(matches!(
        next(&mut harness.incoming),
        IncomingMessage::Disconnected(_)
    ));
}

#[test]
fn registration_cannot_assign_a_zero_peer_id() {
    let mut harness = Harness::start();
    let mut client = Client::connect(harness.addr);
    client.send(&registration());
    let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
        panic!("expected registration");
    };
    assert_eq!(
        request.responder.accept(PeerId::new(0)),
        Err(RpcError::InvalidPeerId)
    );
    expect_closed(&mut client.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
        panic!("expected failed registration disconnect");
    };
    assert_eq!(disconnected.peer_id, None);
}

#[test]
fn registration_timeout_also_bounds_a_stalled_response_write() {
    let mut harness = Harness::new(RpcConfig {
        register_timeout: Duration::from_millis(500),
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(4096),
        ..config()
    });
    let mut client = Client::connect(harness.addr);
    SockRef::from(&client.stream)
        .set_recv_buffer_size(4096)
        .unwrap();
    client.send(&registration());
    let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
        panic!("expected registration");
    };
    request
        .responder
        .reject(wire::RegisterRejected {
            code: wire::RegisterRejectionCode::RegistrationFailed as i32,
            reason: "x".repeat(4 * 1024 * 1024),
        })
        .unwrap();
    // Keep the client from reading until the whole-handshake deadline expires.
    let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
        panic!("expected registration write timeout");
    };
    assert_eq!(disconnected.peer_id, None);
    assert!(
        disconnected.reason.contains("timed out"),
        "{}",
        disconnected.reason
    );
    let mut partial = Vec::new();
    match client.stream.read_to_end(&mut partial) {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::ConnectionReset => {}
        other => panic!("could not drain interrupted registration: {other:?}"),
    }
    assert!(partial.len() >= 4);
    let advertised = u32::from_be_bytes(partial[..4].try_into().unwrap()) as usize;
    assert!(advertised > 4 * 1024 * 1024);
    assert!(
        partial.len() < advertised + 4,
        "stalled frame unexpectedly completed"
    );
}

#[test]
fn connection_limit_includes_clients_still_waiting_for_registration() {
    let mut harness = Harness::new(RpcConfig {
        max_connections: 1,
        ..config()
    });
    let mut first = Client::connect(harness.addr);
    first.send(&registration());
    let IncomingMessage::Register(first_request) = next(&mut harness.incoming) else {
        panic!("expected first registration");
    };
    let mut second = Client::connect(harness.addr);
    let mut invalid = registration();
    invalid.session_id = 1;
    second.send(&invalid);
    // If accepted before the limit is released, this invalid envelope would
    // close immediately. While the first handshake occupies the limit it waits.
    second
        .stream
        .set_read_timeout(Some(Duration::from_millis(100)))
        .unwrap();
    assert!(matches!(
        second.stream.read(&mut [0]),
        Err(error) if matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
    ));
    second.stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
    let deadline = Instant::now() + Duration::from_millis(100);
    while Instant::now() < deadline {
        assert!(matches!(
            harness.incoming.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        thread::sleep(Duration::from_millis(1));
    }
    drop(first);
    assert!(matches!(
        next(&mut harness.incoming),
        IncomingMessage::Disconnected(_)
    ));
    assert!(!first_request.responder.is_valid());
    expect_closed(&mut second.stream);
    assert!(matches!(
        harness.incoming.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    let (_healthy, _) = harness.register(28);
}

#[test]
fn reconnect_replaces_the_binding_and_rejects_stale_submissions() {
    let mut harness = Harness::start();
    let (mut old_client, old_peer) = harness.register(29);
    let mut new_client = Client::connect(harness.addr);
    new_client.send(&registration());
    let IncomingMessage::Register(request) = next(&mut harness.incoming) else {
        panic!("expected replacement registration");
    };
    let session = request.session_id;
    assert_ne!(session, old_peer.session_id);
    request.responder.accept(old_peer.peer_id).unwrap();
    expect_registered(&new_client.receive(), 29, session.get());
    let mut saw_registered = false;
    let mut saw_disconnected = false;
    for _ in 0..2 {
        match next(&mut harness.incoming) {
            IncomingMessage::Registered(peer) => {
                assert_eq!(peer.session_id, session);
                saw_registered = true;
            }
            IncomingMessage::Disconnected(disconnected) => {
                assert_eq!(disconnected.session_id, old_peer.session_id);
                saw_disconnected = true;
            }
            other => panic!("unexpected replacement event: {other:?}"),
        }
    }
    assert!(saw_registered && saw_disconnected);
    expect_closed(&mut old_client.stream);
    let client = harness.rpc.client();
    assert!(matches!(
        client.disconnect(old_peer.peer_id, old_peer.session_id),
        Err(RpcError::StaleSession { .. })
    ));
    assert!(matches!(
        client.submit_install_read_fence(
            old_peer.peer_id,
            old_peer.session_id,
            wire::InstallReadFence::default()
        ),
        Err(RpcError::StaleSession { .. })
    ));
    let sequence = client
        .submit_install_read_fence(old_peer.peer_id, session, wire::InstallReadFence::default())
        .unwrap();
    let request = new_client.receive();
    assert_eq!(request.session_id, session.get());
    assert_eq!(request.sequence, sequence.get());
}

#[test]
fn eof_reports_the_exact_peer_and_session_without_stopping_other_clients() {
    let mut harness = Harness::start();
    let (first, peer) = harness.register(30);
    let (_second, _) = harness.register(31);
    drop(first);
    let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
        panic!("expected disconnect");
    };
    assert_eq!(disconnected.peer_id, Some(peer.peer_id));
    assert_eq!(disconnected.session_id, peer.session_id);
    assert_eq!(disconnected.remote_addr, peer.remote_addr);
    assert!(!disconnected.reason.is_empty());
    let (_third, _) = harness.register(32);
}

#[test]
fn shutdown_closes_sockets_and_wakes_both_blocking_consumers() {
    let mut harness = Harness::start();
    let (mut client, _) = harness.register(33);
    let Harness {
        mut rpc,
        mut incoming,
        ..
    } = harness;
    let responses = rpc.incoming_responses();
    let (request_done, request_received) = mpsc::channel();
    let request_consumer = thread::spawn(move || {
        request_done
            .send(incoming.blocking_recv().is_none())
            .unwrap();
    });
    let (response_done, response_received) = mpsc::channel();
    let response_consumer = thread::spawn(move || {
        response_done
            .send(responses.blocking_recv().is_none())
            .unwrap();
    });
    rpc.shutdown().unwrap();
    assert!(request_received.recv_timeout(TEST_TIMEOUT).unwrap());
    assert!(response_received.recv_timeout(TEST_TIMEOUT).unwrap());
    request_consumer.join().unwrap();
    response_consumer.join().unwrap();
    expect_closed(&mut client.stream);
}

fn expect_rejected_or_closed(client: &mut Client) {
    let mut prefix = [0; 4];
    match client.stream.read_exact(&mut prefix) {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
            ) =>
        {
            return;
        }
        result => result.unwrap(),
    }
    let size = u32::from_be_bytes(prefix) as usize;
    assert!(size < 1024 * 1024);
    let mut bytes = vec![0; size];
    client.stream.read_exact(&mut bytes).unwrap();
    let message = wire::Message::decode(bytes.as_slice()).unwrap();
    let Some(wire::message::Payload::RegisterResponse(response)) = message.payload else {
        panic!("unexpected first response");
    };
    assert!(matches!(
        response.outcome,
        Some(wire::register_response::Outcome::Rejected(_))
    ));
    expect_closed(&mut client.stream);
}

#[test]
fn business_disconnect_closes_only_the_expected_peer_and_invalidates_responders() {
    let mut harness = Harness::start();
    let (mut first, first_peer) = harness.register(41);
    let (mut other, other_peer) = harness.register(42);
    first.send(&wire::Message {
        session_id: first_peer.session_id.get(),
        sequence: 7,
        payload: Some(wire::message::Payload::ClearRequest(
            wire::ClearRequest::default(),
        )),
    });
    let IncomingMessage::Clear(held) = next(&mut harness.incoming) else {
        panic!("expected held request");
    };
    let client = harness.rpc.client();
    client
        .disconnect(first_peer.peer_id, first_peer.session_id)
        .unwrap();
    assert!(!held.responder.is_valid());
    assert_eq!(
        held.responder.respond(wire::ClearResponse::default()),
        Err(RpcError::NotConnected)
    );
    expect_closed(&mut first.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut harness.incoming) else {
        panic!("expected requested disconnect");
    };
    assert_eq!(disconnected.peer_id, Some(first_peer.peer_id));
    assert_eq!(disconnected.session_id, first_peer.session_id);
    assert_eq!(disconnected.reason, "disconnected by business logic");

    other.send(&wire::Message {
        session_id: other_peer.session_id.get(),
        sequence: 8,
        payload: Some(wire::message::Payload::ClearRequest(
            wire::ClearRequest::default(),
        )),
    });
    let IncomingMessage::Clear(request) = next(&mut harness.incoming) else {
        panic!("expected unaffected peer request");
    };
    request
        .responder
        .respond(wire::ClearResponse::default())
        .unwrap();
    let response = other.receive();
    assert_eq!(
        (response.session_id, response.sequence),
        (other_peer.session_id.get(), 8)
    );
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::ClearResponse(_))
    ));
    harness.rpc.shutdown().unwrap();
}
