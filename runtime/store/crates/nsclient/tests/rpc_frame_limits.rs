// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::io::Write;
use std::net::TcpStream;

use common::{Manager, expect_closed, receive, registration, send};
use nixl_store_nsclient::rpc::{IncomingMessage, Rpc, RpcConfig, RpcError};
use nixl_store_types::internal::RpcSessionId;
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;

fn start(local_limit: usize, peer_limit: u32) -> (Manager, Rpc, TcpStream) {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        max_frame_bytes: local_limit,
        incoming_response_queue_capacity: 2,
        ..manager.config()
    })
    .unwrap();
    rpc.start(registration()).unwrap();
    let mut stream = manager.accept_registration();
    manager.finish_registration_with_limits(&rpc, &mut stream, 17, 256, peer_limit);
    (manager, rpc, stream)
}

fn clear(key_bytes: usize) -> wire::ClearRequest {
    wire::ClearRequest {
        object_id: Some(wire::ObjectId {
            namespace: b"frame-limit".to_vec(),
            key: vec![7; key_bytes],
        }),
    }
}

/// Answers `request`. A typed Clear answer has no variable-size field, so a
/// nonzero `reason_bytes` sends a generic failure of about that size instead.
fn reply(request: &wire::Message, reason_bytes: usize) -> wire::Message {
    let payload = if reason_bytes == 0 {
        wire::message::Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(
                wire::ClearCompleted {},
            )),
        })
    } else {
        wire::message::Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Failure as i32,
            reason: "x".repeat(reason_bytes),
        })
    };
    wire::Message {
        session_id: request.session_id,
        sequence: request.sequence,
        payload: Some(payload),
    }
}

#[test]
fn send_limit_is_the_minimum_and_rejection_preserves_the_credit() {
    for (local, peer) in [(512, 256), (256, 512), (256, 256)] {
        let (manager, mut rpc, mut stream) = start(local, peer);
        let client = rpc.client();
        let session = RpcSessionId::new(17);
        let mut credits = client.reserve_credits(session, 2).unwrap();
        let rejected = client
            .clear(credits.pop().unwrap(), clear(300))
            .unwrap_err();
        assert!(matches!(
            rejected.error,
            RpcError::MessageTooLarge { maximum: 256, .. }
        ));
        assert!(matches!(
            client.reserve_credits(session, 1),
            Err(RpcError::Overloaded)
        ));

        let sequence = client.clear(rejected.credit, clear(32)).unwrap();
        let request = receive(&mut stream);
        assert_eq!(request.sequence, sequence.get());
        assert!(request.encoded_len() <= 256);
        let response = reply(&request, 0);
        send(&mut stream, &response);
        assert_eq!(manager.response(&rpc.incoming_responses()), response);
        drop(credits);
        rpc.shutdown().unwrap();
    }
}

#[test]
fn oversized_response_uses_peer_limit_and_sends_a_fitting_failure() {
    let (manager, mut rpc, mut stream) = start(1024, 128);
    let incoming = rpc.incoming_requests();
    for sequence in [1, 2] {
        send(
            &mut stream,
            &wire::Message {
                session_id: 17,
                sequence,
                payload: Some(wire::message::Payload::InstallReadFence(
                    wire::InstallReadFence::default(),
                )),
            },
        );
        let IncomingMessage::InstallReadFence(request) = manager.next(&incoming) else {
            panic!("expected InstallReadFence");
        };
        let response = if sequence == 1 {
            wire::ReadFenceInstalled {
                object_id: clear(256).object_id,
                ..Default::default()
            }
        } else {
            wire::ReadFenceInstalled::default()
        };
        let result = request.responder.respond(response);
        if sequence == 1 {
            assert!(matches!(
                result,
                Err(RpcError::MessageTooLarge { maximum: 128, .. })
            ));
        } else {
            result.unwrap();
        }
        let response = receive(&mut stream);
        assert_eq!(response.sequence, sequence);
        assert!(response.encoded_len() <= 128);
        if sequence == 1 {
            assert!(matches!(
                response.payload,
                Some(wire::message::Payload::GenericResponse(wire::GenericResponse { code, .. }))
                    if code == wire::GenericResponseCode::Failure as i32
            ));
        } else {
            assert!(matches!(
                response.payload,
                Some(wire::message::Payload::ReadFenceInstalled(_))
            ));
        }
    }
    rpc.shutdown().unwrap();
}

#[test]
fn peer_receive_limit_does_not_reduce_the_local_receive_limit() {
    let (manager, mut rpc, mut stream) = start(1024, 128);
    common::submit_clear(&rpc.client(), RpcSessionId::new(17), clear(0)).unwrap();
    let request = receive(&mut stream);
    let response = reply(&request, 256);
    assert!(response.encoded_len() > 128);
    assert!(response.encoded_len() <= 1024);
    send(&mut stream, &response);
    assert_eq!(manager.response(&rpc.incoming_responses()), response);
    rpc.shutdown().unwrap();
}

#[test]
fn local_receive_limit_still_rejects_an_oversized_frame_header() {
    let (manager, mut rpc, mut stream) = start(256, 1024);
    common::submit_clear(&rpc.client(), RpcSessionId::new(17), clear(0)).unwrap();
    receive(&mut stream);
    stream.write_all(&257u32.to_be_bytes()).unwrap();
    expect_closed(&mut stream);
    assert!(rpc.incoming_responses().try_recv().is_err());

    let mut stream = manager.register(&rpc, 18);
    common::submit_clear(&rpc.client(), RpcSessionId::new(18), clear(0)).unwrap();
    let request = receive(&mut stream);
    send(&mut stream, &reply(&request, 0));
    manager.response(&rpc.incoming_responses());
    rpc.shutdown().unwrap();
}

#[test]
fn fresh_registration_replaces_the_previous_send_limit() {
    let (manager, mut rpc, stream) = start(1024, 256);
    let client = rpc.client();
    let credit = client
        .reserve_credits(RpcSessionId::new(17), 1)
        .unwrap()
        .pop()
        .unwrap();
    let rejected = client.clear(credit, clear(512)).unwrap_err();
    assert!(matches!(
        rejected.error,
        RpcError::MessageTooLarge { maximum: 256, .. }
    ));
    drop(stream);

    let mut stream = manager.accept_registration();
    manager.finish_registration_with_limits(&rpc, &mut stream, 18, 256, 768);
    let rejected = client.clear(rejected.credit, clear(512)).unwrap_err();
    assert!(matches!(rejected.error, RpcError::StaleSession { .. }));
    drop(rejected);
    common::submit_clear(&client, RpcSessionId::new(18), clear(512)).unwrap();
    let request = receive(&mut stream);
    assert!(request.encoded_len() > 256);
    assert!(request.encoded_len() <= 768);
    send(&mut stream, &reply(&request, 0));
    manager.response(&rpc.incoming_responses());
    drop(stream);

    let mut stream = manager.accept_registration();
    manager.finish_registration_with_limits(&rpc, &mut stream, 19, 256, 128);
    let credit = client
        .reserve_credits(RpcSessionId::new(19), 1)
        .unwrap()
        .pop()
        .unwrap();
    let rejected = client.clear(credit, clear(256)).unwrap_err();
    assert!(matches!(
        rejected.error,
        RpcError::MessageTooLarge { maximum: 128, .. }
    ));
    common::submit_clear(&client, RpcSessionId::new(19), clear(0)).unwrap();
    receive(&mut stream);
    rpc.shutdown().unwrap();
}
