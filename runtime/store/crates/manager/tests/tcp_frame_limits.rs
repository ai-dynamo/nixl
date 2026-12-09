// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/tcp_rpc.rs"]
mod common;

use std::sync::mpsc::TryRecvError;

use common::{Client, Harness, config, expect_closed, next, next_response, registration};
use nixl_store_manager::rpc::tcp::{IncomingMessage, RpcConfig, RpcError};
use nixl_store_types::internal::PeerId;
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;

fn fence(bytes: usize) -> wire::InstallReadFence {
    wire::InstallReadFence {
        object_id: Some(wire::ObjectId {
            namespace: Vec::new(),
            key: vec![7; bytes],
        }),
        ..Default::default()
    }
}

fn with_receive_limit(maximum: u32) -> wire::Message {
    let mut message = registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.max_frame_bytes = maximum;
    message
}

#[test]
fn request_admission_uses_the_smaller_frame_limit_and_returns_rejected_credit() {
    for (local, remote) in [(512, 128), (128, 512), (128, 128)] {
        let mut manager = Harness::new(RpcConfig {
            max_frame_bytes: local,
            incoming_response_queue_capacity: 1,
            per_peer_response_queue_capacity: 1,
            ..config()
        });
        let (mut client, peer) = manager.register_with_limits(11, 32, remote);
        let rpc = manager.rpc.client();
        let credit = rpc
            .reserve_credits(peer.peer_id, peer.session_id, 1)
            .unwrap()
            .pop()
            .unwrap();
        let failed = rpc.install_read_fence(credit, fence(256)).unwrap_err();
        assert!(
            matches!(failed.error, RpcError::MessageTooLarge { size, maximum: 128 } if size > 128)
        );
        assert!(matches!(
            rpc.reserve_credits(peer.peer_id, peer.session_id, 1),
            Err(RpcError::Overloaded)
        ));

        let payload = fence(64);
        let sequence = rpc
            .install_read_fence(failed.credit, payload.clone())
            .unwrap();
        let sent = client.receive();
        assert!(sent.encoded_len() <= 128);
        assert_eq!(sent.sequence, sequence.get());
        assert_eq!(
            sent.payload,
            Some(wire::message::Payload::InstallReadFence(payload))
        );
        let response = wire::Message {
            session_id: peer.session_id.get(),
            sequence: sequence.get(),
            payload: Some(wire::message::Payload::ReadFenceInstalled(
                wire::ReadFenceInstalled::default(),
            )),
        };
        client.send(&response);
        assert_eq!(
            next_response(&manager.rpc.incoming_responses()).message,
            response
        );
        assert_eq!(manager.rpc.config().max_frame_bytes, local);
        manager.rpc.shutdown().unwrap();
    }
}

#[test]
fn the_peer_receive_limit_does_not_shrink_our_reads_and_oversized_replies_fall_back() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 1024,
        ..config()
    });
    let (mut client, peer) = manager.register_with_limits(11, 32, 128);
    let object = wire::ObjectId {
        namespace: Vec::new(),
        key: vec![3; 256],
    };
    let request = wire::Message {
        session_id: peer.session_id.get(),
        sequence: 91,
        payload: Some(wire::message::Payload::ClearRequest(wire::ClearRequest {
            object_id: Some(object.clone()),
        })),
    };
    assert!(request.encoded_len() > 128 && request.encoded_len() < 1024);
    client.send(&request);
    let IncomingMessage::Clear(incoming) = next(&mut manager.incoming) else {
        panic!("expected the request within our configured receive limit");
    };
    assert_eq!(incoming.payload.object_id, Some(object.clone()));
    let result = incoming.responder.respond(wire::ClearResponse {
        outcome: Some(wire::clear_response::Outcome::InvalidateLocally(
            wire::InvalidateLocally {
                object_id: Some(object),
                slot_ref: Some(wire::SlotRef::default()),
            },
        )),
    });
    assert!(matches!(result, Err(RpcError::MessageTooLarge { size, maximum: 128 }) if size > 128));
    let fallback = client.receive();
    assert!(fallback.encoded_len() <= 128);
    assert_eq!(
        (fallback.session_id, fallback.sequence),
        (peer.session_id.get(), 91)
    );
    let Some(wire::message::Payload::GenericResponse(failure)) = fallback.payload else {
        panic!("expected the existing generic failure fallback");
    };
    assert_eq!(failure.code, wire::GenericResponseCode::Failure as i32);
    client.send(&wire::Message {
        sequence: 92,
        ..request
    });
    let IncomingMessage::Clear(incoming) = next(&mut manager.incoming) else {
        panic!("fallback must leave the connection usable");
    };
    incoming
        .responder
        .respond(wire::ClearResponse::default())
        .unwrap();
    assert_eq!(client.receive().sequence, 92);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn registration_acceptance_and_rejection_advertise_local_receive_capacity() {
    for accept in [true, false] {
        let mut manager = Harness::new(RpcConfig {
            max_frame_bytes: 1024,
            ..config()
        });
        let mut client = Client::connect(manager.addr);
        client.send(&with_receive_limit(64));
        let IncomingMessage::Register(request) = next(&mut manager.incoming) else {
            panic!("expected registration");
        };
        assert_eq!(request.payload.max_frame_bytes, 64);
        if accept {
            request.responder.accept(PeerId::new(11)).unwrap();
        } else {
            request
                .responder
                .reject(wire::RegisterRejected {
                    code: wire::RegisterRejectionCode::RegistrationFailed as i32,
                    reason: "rejected".to_owned(),
                })
                .unwrap();
        }
        let response = client.receive();
        assert!(response.encoded_len() <= 64);
        let Some(wire::message::Payload::RegisterResponse(response)) = response.payload else {
            panic!("expected registration response");
        };
        assert_eq!(response.max_frame_bytes, 1024);
        assert_eq!(
            response.incoming_request_queue_capacity,
            manager.rpc.config().per_peer_request_queue_capacity as u64
        );
        if accept {
            assert!(matches!(
                next(&mut manager.incoming),
                IncomingMessage::Registered(_)
            ));
        } else {
            expect_closed(&mut client.stream);
            assert!(matches!(
                next(&mut manager.incoming),
                IncomingMessage::Disconnected(_)
            ));
        }
        manager.rpc.shutdown().unwrap();
    }
}

#[test]
fn oversized_registration_rejection_obeys_the_peer_limit_before_sending() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 1024,
        ..config()
    });
    let mut client = Client::connect(manager.addr);
    client.send(&with_receive_limit(64));
    let IncomingMessage::Register(request) = next(&mut manager.incoming) else {
        panic!("expected registration");
    };
    assert!(matches!(request.responder.reject(wire::RegisterRejected {
        code: wire::RegisterRejectionCode::RegistrationFailed as i32,
        reason: "x".repeat(128),
    }), Err(RpcError::MessageTooLarge { size, maximum: 64 }) if size > 64));
    expect_closed(&mut client.stream);
    assert!(matches!(
        next(&mut manager.incoming),
        IncomingMessage::Disconnected(_)
    ));
    let (_healthy, _) = manager.register(12);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn a_zero_advertised_frame_limit_closes_before_business_registration() {
    let mut manager = Harness::start();
    let mut client = Client::connect(manager.addr);
    client.send(&with_receive_limit(0));
    expect_closed(&mut client.stream);
    assert!(matches!(
        manager.incoming.try_recv(),
        Err(TryRecvError::Empty)
    ));
    let (_healthy, _) = manager.register(12);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn the_initial_registration_is_bounded_by_the_configured_receive_limit() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 128,
        ..config()
    });
    let mut client = Client::connect(manager.addr);
    let mut message = with_receive_limit(8 * 1024 * 1024);
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.transport_metadata = vec![5; 256];
    assert!(message.encoded_len() > 128);
    client.send(&message);
    expect_closed(&mut client.stream);
    assert!(matches!(
        manager.incoming.try_recv(),
        Err(TryRecvError::Empty)
    ));
    let (_healthy, _) = manager.register(12);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn replacing_a_connection_recalculates_its_send_limit() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 1024,
        ..config()
    });
    let (old, before) = manager.register_with_limits(11, 32, 128);
    let rpc = manager.rpc.client();
    let credit = rpc
        .reserve_credits(before.peer_id, before.session_id, 1)
        .unwrap()
        .pop()
        .unwrap();
    let failed = rpc.install_read_fence(credit, fence(256)).unwrap_err();
    assert!(matches!(
        failed.error,
        RpcError::MessageTooLarge { maximum: 128, .. }
    ));
    drop(failed.credit);
    drop(old);
    assert!(matches!(
        next(&mut manager.incoming),
        IncomingMessage::Disconnected(_)
    ));

    let (mut fresh, after) = manager.register_with_limits(11, 32, 512);
    assert_ne!(after.session_id, before.session_id);
    let credit = rpc
        .reserve_credits(after.peer_id, after.session_id, 1)
        .unwrap()
        .pop()
        .unwrap();
    let payload = fence(256);
    let sequence = rpc.install_read_fence(credit, payload.clone()).unwrap();
    let sent = fresh.receive();
    assert_eq!(sent.sequence, sequence.get());
    assert_eq!(
        sent.payload,
        Some(wire::message::Payload::InstallReadFence(payload))
    );
    manager.rpc.shutdown().unwrap();
}
