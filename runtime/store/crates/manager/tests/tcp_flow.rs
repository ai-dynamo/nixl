// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/tcp_rpc.rs"]
mod common;

use std::collections::HashMap;
use std::io::{self, Read};
use std::net::TcpStream;
use std::sync::mpsc::TryRecvError;
use std::thread;
use std::time::Duration;

use common::SubmitRequest;
use common::{
    Client, Harness, TEST_TIMEOUT, config, expect_closed, expect_registered, next, next_response,
    registration,
};
use nixl_store_manager::rpc::tcp::{
    IncomingMessage, IncomingRequest, RequestId, RpcConfig, RpcError,
};
use nixl_store_types::internal::{PeerId, RpcSessionId};
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;

fn object(key: &[u8]) -> wire::ObjectId {
    wire::ObjectId {
        namespace: b"manager-tcp-flow".to_vec(),
        key: key.to_vec(),
    }
}

fn envelope(
    session: RpcSessionId,
    sequence: u64,
    payload: wire::message::Payload,
) -> wire::Message {
    wire::Message {
        session_id: session.get(),
        sequence,
        payload: Some(payload),
    }
}

fn clear(session: RpcSessionId, sequence: u64) -> wire::Message {
    envelope(
        session,
        sequence,
        wire::message::Payload::ClearRequest(wire::ClearRequest {
            object_id: Some(object(&sequence.to_be_bytes())),
        }),
    )
}

fn take_clear(
    message: IncomingMessage,
) -> IncomingRequest<wire::ClearRequest, wire::ClearResponse> {
    let IncomingMessage::Clear(request) = message else {
        panic!("expected Clear request, got {message:?}");
    };
    request
}

fn completed() -> wire::ClearResponse {
    wire::ClearResponse {
        outcome: Some(wire::clear_response::Outcome::Completed(
            wire::ClearCompleted {},
        )),
    }
}

fn generic(code: wire::GenericResponseCode) -> wire::GenericResponse {
    wire::GenericResponse {
        code: code as i32,
        reason: String::new(),
    }
}

fn request_payload(message: &IncomingMessage) -> wire::message::Payload {
    use wire::message::Payload;
    match message {
        IncomingMessage::StartPut(request) => Payload::StartPutRequest(request.payload.clone()),
        IncomingMessage::Commit(request) => Payload::CommitRequest(request.payload.clone()),
        IncomingMessage::AbortPut(request) => Payload::AbortPutRequest(request.payload.clone()),
        IncomingMessage::StartGet(request) => Payload::StartGetRequest(request.payload.clone()),
        IncomingMessage::Clear(request) => Payload::ClearRequest(request.payload.clone()),
        IncomingMessage::SizeQuery(request) => Payload::SizeQueryRequest(request.payload.clone()),
        IncomingMessage::StableMetadataQuery(request) => {
            Payload::StableMetadataQueryRequest(request.payload)
        }
        IncomingMessage::Completion(request) => Payload::Completion(request.payload.clone()),
        IncomingMessage::WriteFailed(request) => Payload::WriteFailed(request.payload),
        other => panic!("expected a business request, got {other:?}"),
    }
}

fn request_id(message: &IncomingMessage) -> RequestId {
    match message {
        IncomingMessage::StartPut(request) => request.request_id,
        IncomingMessage::Commit(request) => request.request_id,
        IncomingMessage::AbortPut(request) => request.request_id,
        IncomingMessage::StartGet(request) => request.request_id,
        IncomingMessage::Clear(request) => request.request_id,
        IncomingMessage::SizeQuery(request) => request.request_id,
        IncomingMessage::StableMetadataQuery(request) => request.request_id,
        IncomingMessage::Completion(request) => request.request_id,
        IncomingMessage::WriteFailed(request) => request.request_id,
        other => panic!("expected a business request, got {other:?}"),
    }
}

fn answer_default(message: IncomingMessage) -> wire::message::Payload {
    use wire::message::Payload;
    match message {
        IncomingMessage::StartPut(request) => {
            let response = wire::StartPutResponse::default();
            request.responder.respond(response).unwrap();
            Payload::StartPutResponse(response)
        }
        IncomingMessage::Commit(request) => {
            let response = wire::CommitResponse::default();
            request.responder.respond(response.clone()).unwrap();
            Payload::CommitResponse(response)
        }
        IncomingMessage::AbortPut(request) => {
            let response = wire::AbortPutResponse::default();
            request.responder.respond(response).unwrap();
            Payload::AbortPutResponse(response)
        }
        IncomingMessage::StartGet(request) => {
            let response = wire::StartGetResponse::default();
            request.responder.respond(response).unwrap();
            Payload::StartGetResponse(response)
        }
        IncomingMessage::Clear(request) => {
            let response = completed();
            request.responder.respond(response.clone()).unwrap();
            Payload::ClearResponse(response)
        }
        IncomingMessage::SizeQuery(request) => {
            let response = wire::SizeQueryResponse::default();
            request.responder.respond(response).unwrap();
            Payload::SizeQueryResponse(response)
        }
        IncomingMessage::StableMetadataQuery(request) => {
            let response = wire::StableMetadataQueryResponse::default();
            request.responder.respond(response.clone()).unwrap();
            Payload::StableMetadataQueryResponse(response)
        }
        IncomingMessage::Completion(request) => {
            let response = generic(wire::GenericResponseCode::Success);
            request.responder.respond(response.clone()).unwrap();
            Payload::GenericResponse(response)
        }
        IncomingMessage::WriteFailed(request) => {
            let response = generic(wire::GenericResponseCode::Success);
            request.responder.respond(response.clone()).unwrap();
            Payload::GenericResponse(response)
        }
        other => panic!("expected a business request, got {other:?}"),
    }
}

fn installed(request: &wire::Message) -> wire::Message {
    envelope(
        RpcSessionId::new(request.session_id),
        request.sequence,
        wire::message::Payload::ReadFenceInstalled(wire::ReadFenceInstalled::default()),
    )
}

fn expect_no_frame(stream: &mut TcpStream) {
    stream
        .set_read_timeout(Some(Duration::from_millis(75)))
        .unwrap();
    match stream.read(&mut [0]) {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) => {}
        other => panic!("expected no outgoing frame, got {other:?}"),
    }
    stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
}

fn small_buffers(stream: &TcpStream) -> usize {
    let socket = socket2::SockRef::from(stream);
    socket.set_send_buffer_size(64 * 1024).unwrap();
    socket.set_recv_buffer_size(64 * 1024).unwrap();
    socket
        .send_buffer_size()
        .unwrap()
        .max(socket.recv_buffer_size().unwrap())
}

#[test]
fn all_nine_incoming_requests_preserve_payloads_identity_and_wire_order() {
    use wire::message::Payload;
    let mut manager = Harness::start();
    let (mut client, peer) = manager.register(11);
    let payloads = vec![
        Payload::StartPutRequest(wire::StartPutRequest {
            object_id: Some(object(b"put")),
            value_length: 97,
            ..Default::default()
        }),
        Payload::CommitRequest(wire::CommitRequest {
            object_id: Some(object(b"commit")),
            mutation_request_seq: 91,
            ..Default::default()
        }),
        Payload::AbortPutRequest(wire::AbortPutRequest {
            object_id: Some(object(b"abort")),
            mutation_request_seq: 92,
            ..Default::default()
        }),
        Payload::StartGetRequest(wire::StartGetRequest {
            object_id: Some(object(b"get")),
            acquire_seq_num: 42,
            destination_capacity: 4096,
        }),
        Payload::ClearRequest(wire::ClearRequest {
            object_id: Some(object(b"clear")),
        }),
        Payload::SizeQueryRequest(wire::SizeQueryRequest {
            object_id: Some(object(b"size")),
        }),
        Payload::StableMetadataQueryRequest(wire::StableMetadataQueryRequest {
            peer_id: 41,
            segment_id: None,
        }),
        Payload::Completion(wire::CompletionNotif {
            completions: vec![wire::CompletionRecord {
                peer_id: 17,
                acquire_seq_num: 49,
            }],
        }),
        Payload::WriteFailed(wire::WriteFailed {
            slot_ref: Some(wire::SlotRef {
                peer_id: 11,
                slot_index: 19,
                pool_epoch: 1,
                slot_generation: 2,
            }),
            reason: wire::WriteFailureReason::BackendFailure as i32,
        }),
    ];
    let sequences = [91, 3, 74, 2, 51, 8, 49, 7, 1];
    let mut messages = Vec::new();
    for (sequence, payload) in sequences.into_iter().zip(payloads) {
        let message = envelope(peer.session_id, sequence, payload);
        client.send(&message);
        messages.push(message);
    }
    let mut requests = Vec::new();
    for expected in &messages {
        let incoming = next(&mut manager.incoming);
        let id = request_id(&incoming);
        assert_eq!(id.peer_id(), peer.peer_id);
        assert_eq!(id.session_id(), peer.session_id);
        assert_eq!(id.request_seq().get(), expected.sequence);
        assert_eq!(Some(request_payload(&incoming)), expected.payload);
        requests.push(incoming);
    }
    // The business worker receives wire order; its eventual responses may finish
    // in a different order without changing their routing or request identity.
    for (incoming, original) in requests.into_iter().zip(messages).rev() {
        let expected = answer_default(incoming);
        assert_eq!(
            client.receive(),
            envelope(peer.session_id, original.sequence, expected)
        );
    }
    manager.rpc.shutdown().unwrap();
}

#[test]
fn one_business_queue_keeps_each_clients_requests_in_wire_order() {
    let mut manager = Harness::start();
    let mut clients = Vec::new();
    for id in 11..14 {
        clients.push(manager.register(id));
    }
    let sequences = [17, 4, 83, 1, 71, 9, 99, 3];
    thread::scope(|scope| {
        for (client, peer) in &mut clients {
            scope.spawn(move || {
                for sequence in sequences {
                    client.send(&clear(peer.session_id, sequence));
                }
            });
        }
    });
    let mut observed: HashMap<PeerId, Vec<u64>> = HashMap::new();
    for _ in 0..clients.len() * sequences.len() {
        let request = take_clear(next(&mut manager.incoming));
        observed
            .entry(request.request_id.peer_id())
            .or_default()
            .push(request.request_id.request_seq().get());
        request.responder.respond(completed()).unwrap();
    }
    for (client, peer) in &mut clients {
        assert_eq!(observed[&peer.peer_id], sequences);
        for sequence in sequences {
            assert_eq!(client.receive().sequence, sequence);
        }
    }
    manager.rpc.shutdown().unwrap();
}

#[test]
fn manager_requests_have_per_peer_sequences_and_raw_completion_order_responses() {
    use wire::message::Payload;
    let mut manager = Harness::start();
    let (mut first, a) = manager.register(11);
    let (mut second, b) = manager.register(12);
    let rpc = manager.rpc.client();
    let one = rpc
        .submit_install_read_fence(a.peer_id, a.session_id, wire::InstallReadFence::default())
        .unwrap();
    let two = rpc
        .submit_resolve_read_fence(a.peer_id, a.session_id, wire::ResolveReadFence::default())
        .unwrap();
    let three = rpc
        .submit_release_authorization(
            a.peer_id,
            a.session_id,
            wire::ReleaseAuthorization::default(),
        )
        .unwrap();
    let other = rpc
        .submit_install_read_fence(b.peer_id, b.session_id, wire::InstallReadFence::default())
        .unwrap();
    assert_eq!(
        (one.get(), two.get(), three.get(), other.get()),
        (1, 2, 3, 1)
    );
    let a_requests = [first.receive(), first.receive(), first.receive()];
    let b_request = second.receive();
    assert!(matches!(
        a_requests[0].payload,
        Some(Payload::InstallReadFence(_))
    ));
    assert!(matches!(
        a_requests[1].payload,
        Some(Payload::ResolveReadFence(_))
    ));
    assert!(matches!(
        a_requests[2].payload,
        Some(Payload::ReleaseAuthorization(_))
    ));
    for (request, payload) in a_requests.iter().rev().zip([
        Payload::GenericResponse(generic(wire::GenericResponseCode::Success)),
        Payload::ReadFenceResolved(wire::ReadFenceResolved::default()),
        Payload::ReadFenceInstalled(wire::ReadFenceInstalled::default()),
    ]) {
        first.send(&envelope(a.session_id, request.sequence, payload));
    }
    second.send(&installed(&b_request));
    let responses = manager.rpc.incoming_responses();
    let mut a_sequences = Vec::new();
    let mut b_sequences = Vec::new();
    for _ in 0..4 {
        let response = next_response(&responses);
        if response.peer_id == a.peer_id {
            assert_eq!(response.message.session_id, a.session_id.get());
            a_sequences.push(response.message.sequence);
        } else {
            assert_eq!(response.peer_id, b.peer_id);
            assert_eq!(response.message.session_id, b.session_id.get());
            b_sequences.push(response.message.sequence);
        }
    }
    assert_eq!(a_sequences, [3, 2, 1]);
    assert_eq!(b_sequences, [1]);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn reservation_holds_shared_and_per_peer_capacity_until_credit_drop() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 3,
        per_peer_response_queue_capacity: 1,
        ..config()
    });
    let (mut a, pa) = manager.register(11);
    let (mut b, pb) = manager.register(12);
    let (mut c, pc) = manager.register(13);
    let (_d, pd) = manager.register(14);
    let rpc = manager.rpc.client();
    rpc.submit_install_read_fence(pa.peer_id, pa.session_id, wire::InstallReadFence::default())
        .unwrap();
    assert_eq!(
        rpc.submit_install_read_fence(pa.peer_id, pa.session_id, wire::InstallReadFence::default()),
        Err(RpcError::Overloaded)
    );
    rpc.submit_install_read_fence(pb.peer_id, pb.session_id, wire::InstallReadFence::default())
        .unwrap();
    rpc.submit_install_read_fence(pc.peer_id, pc.session_id, wire::InstallReadFence::default())
        .unwrap();
    let qa = a.receive();
    let qb = b.receive();
    let qc = c.receive();
    a.send(&installed(&qa));
    b.send(&installed(&qb));
    c.send(&installed(&qc));
    // TCP order makes this incoming request a barrier for A's earlier response.
    a.send(&clear(pa.session_id, 700));
    let barrier = take_clear(next(&mut manager.incoming));
    barrier.responder.respond(completed()).unwrap();
    a.receive();
    assert_eq!(
        rpc.submit_install_read_fence(pd.peer_id, pd.session_id, wire::InstallReadFence::default()),
        Err(RpcError::Overloaded)
    );
    let responses = manager.rpc.incoming_responses();
    next_response(&responses);
    assert!(
        rpc.submit_install_read_fence(pd.peer_id, pd.session_id, wire::InstallReadFence::default())
            .is_ok()
    );
    manager.rpc.shutdown().unwrap();
}

#[test]
fn responses_bypass_requests_blocked_by_the_effective_in_flight_limit() {
    for (configured, peer_capacity) in [(1, 32), (8, 1)] {
        let mut manager = Harness::new(RpcConfig {
            max_in_flight_requests: configured,
            ..config()
        });
        let (mut client, peer) = manager.register_with_capacity(11, peer_capacity);
        let rpc = manager.rpc.client();
        let first = rpc
            .submit_install_read_fence(
                peer.peer_id,
                peer.session_id,
                wire::InstallReadFence::default(),
            )
            .unwrap();
        let second = rpc
            .submit_install_read_fence(
                peer.peer_id,
                peer.session_id,
                wire::InstallReadFence::default(),
            )
            .unwrap();
        let original = client.receive();
        assert_eq!(original.sequence, first.get());
        expect_no_frame(&mut client.stream);
        client.send(&clear(peer.session_id, 501));
        let request = take_clear(next(&mut manager.incoming));
        request.responder.respond(completed()).unwrap();
        assert_eq!(
            client.receive(),
            envelope(
                peer.session_id,
                501,
                wire::message::Payload::ClearResponse(completed())
            )
        );
        expect_no_frame(&mut client.stream);
        client.send(&installed(&original));
        let later = client.receive();
        assert_eq!(later.sequence, second.get());
        client.send(&installed(&later));
        let responses = manager.rpc.incoming_responses();
        assert_eq!(next_response(&responses).message.sequence, first.get());
        assert_eq!(next_response(&responses).message.sequence, second.get());
        manager.rpc.shutdown().unwrap();
    }
}

#[test]
fn peer_capacity_is_renegotiated_for_each_connection() {
    let mut manager = Harness::new(RpcConfig {
        max_in_flight_requests: 3,
        ..config()
    });
    let rpc = manager.rpc.client();
    let mut previous_session = None;
    for capacity in [1, 3] {
        let (mut client, peer) = manager.register_with_capacity(11, capacity);
        assert_ne!(Some(peer.session_id), previous_session);
        for _ in 0..3 {
            rpc.submit_install_read_fence(
                peer.peer_id,
                peer.session_id,
                wire::InstallReadFence::default(),
            )
            .unwrap();
        }
        for sequence in 1..=capacity {
            assert_eq!(client.receive().sequence, sequence);
        }
        expect_no_frame(&mut client.stream);
        assert_eq!(manager.rpc.config().max_in_flight_requests, 3);
        drop(client);
        let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
            panic!("expected disconnect before re-registering");
        };
        assert_eq!(disconnected.session_id, peer.session_id);
        previous_session = Some(peer.session_id);
    }
    manager.rpc.shutdown().unwrap();
}

#[test]
fn per_peer_credits_limit_admission_without_leaking_global_capacity() {
    let mut manager = Harness::new(RpcConfig {
        max_in_flight_requests: 1,
        incoming_response_queue_capacity: 3,
        per_peer_response_queue_capacity: 2,
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    let (mut other, other_peer) = manager.register(12);
    let rpc = manager.rpc.client();
    let first = rpc
        .submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    let sent = client.receive();
    assert_eq!(sent.sequence, first.get());
    let second = rpc
        .submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    assert_eq!(
        rpc.submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default()
        ),
        Err(RpcError::Overloaded)
    );
    expect_no_frame(&mut client.stream);
    client.send(&installed(&sent));
    let queued = client.receive();
    assert_eq!(queued.sequence, second.get());
    client.send(&installed(&queued));
    client.send(&clear(peer.session_id, 503));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(client.receive().sequence, 503);
    // Both completed responses still hold their credits. The failed submission
    // must not have taken the remaining global slot away from the other peer.
    let third = rpc
        .submit_install_read_fence(
            other_peer.peer_id,
            other_peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    assert_eq!(other.receive().sequence, third.get());
    let responses = manager.rpc.incoming_responses();
    assert_eq!(next_response(&responses).message.sequence, first.get());
    assert_eq!(next_response(&responses).message.sequence, second.get());
    manager.rpc.shutdown().unwrap();
}

#[test]
fn a_peer_exceeding_its_window_cannot_overrun_the_outgoing_response_queue() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 1,
        per_peer_response_queue_capacity: 1,
        per_peer_request_queue_capacity: 1,
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(64 * 1024),
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    let (mut healthy, other_peer) = manager.register(12);
    let buffers = small_buffers(&client.stream);
    client.send(&clear(peer.session_id, 601));
    let first = take_clear(next(&mut manager.incoming));
    let response = wire::ClearResponse {
        outcome: Some(wire::clear_response::Outcome::InvalidateLocally(
            wire::InvalidateLocally {
                object_id: Some(object(&vec![0x71; 4 * 1024 * 1024])),
                slot_ref: Some(wire::SlotRef::default()),
            },
        )),
    };
    assert!(response.encoded_len() > buffers);
    first.responder.respond(response).unwrap();
    let mut prefix = [0; 4];
    client.stream.read_exact(&mut prefix).unwrap();
    assert!(u32::from_be_bytes(prefix) as usize > 4 * 1024 * 1024);
    // This client ignores its advertised window of one request. The active
    // frame cannot finish, so two queued replies fill the defensive C + W bound.
    for sequence in [602, 603] {
        client.send(&clear(peer.session_id, sequence));
        take_clear(next(&mut manager.incoming))
            .responder
            .respond(completed())
            .unwrap();
    }
    client.send(&clear(peer.session_id, 604));
    let overflow = take_clear(next(&mut manager.incoming));
    assert_eq!(
        overflow.responder.respond(completed()),
        Err(RpcError::NotConnected)
    );
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected overflowing connection to be disconnected");
    };
    assert_eq!(disconnected.peer_id, Some(peer.peer_id));
    assert_eq!(disconnected.session_id, peer.session_id);
    healthy.send(&clear(other_peer.session_id, 605));
    let request = take_clear(next(&mut manager.incoming));
    assert_eq!(request.request_id.peer_id(), other_peer.peer_id);
    request.responder.respond(completed()).unwrap();
    assert_eq!(healthy.receive().sequence, 605);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn abandoned_responders_send_dropped_without_closing_the_connection() {
    let mut manager = Harness::start();
    let (mut client, peer) = manager.register(11);
    client.send(&clear(peer.session_id, 15));
    let request = take_clear(next(&mut manager.incoming));
    assert!(request.responder.is_valid());
    assert_eq!(request.responder.request_id(), request.request_id);
    drop(request);
    assert_eq!(
        client.receive(),
        envelope(
            peer.session_id,
            15,
            wire::message::Payload::GenericResponse(generic(wire::GenericResponseCode::Dropped))
        )
    );
    client.send(&clear(peer.session_id, 16));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(client.receive().sequence, 16);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn oversized_business_response_sends_generic_failure_and_returns_a_local_error() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 128,
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    client.send(&envelope(
        peer.session_id,
        27,
        wire::message::Payload::StableMetadataQueryRequest(
            wire::StableMetadataQueryRequest::default(),
        ),
    ));
    let IncomingMessage::StableMetadataQuery(request) = next(&mut manager.incoming) else {
        panic!("expected metadata query");
    };
    let response = wire::StableMetadataQueryResponse {
        outcome: Some(wire::stable_metadata_query_response::Outcome::Metadata(
            wire::StableSegmentMetadata {
                transport_metadata: vec![7; 1024],
                ..Default::default()
            },
        )),
    };
    assert!(matches!(
        request.responder.respond(response),
        Err(RpcError::MessageTooLarge { .. })
    ));
    assert_eq!(
        client.receive(),
        envelope(
            peer.session_id,
            27,
            wire::message::Payload::GenericResponse(generic(wire::GenericResponseCode::Failure))
        )
    );
    client.send(&clear(peer.session_id, 28));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(client.receive().sequence, 28);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn an_oversized_outgoing_request_does_not_consume_response_credit() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 128,
        incoming_response_queue_capacity: 1,
        per_peer_response_queue_capacity: 1,
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    let rpc = manager.rpc.client();
    assert!(matches!(
        rpc.submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence {
                object_id: Some(object(&vec![7; 1024])),
                ..Default::default()
            }
        ),
        Err(RpcError::MessageTooLarge { .. })
    ));
    let accepted = rpc
        .submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    let request = client.receive();
    assert_eq!(request.sequence, accepted.get());
    assert_eq!(
        request.payload,
        Some(wire::message::Payload::InstallReadFence(
            wire::InstallReadFence::default()
        ))
    );
    client.send(&installed(&request));
    let responses = manager.rpc.incoming_responses();
    assert_eq!(next_response(&responses).message, installed(&request));
    manager.rpc.shutdown().unwrap();
}

#[test]
fn generic_rejection_preserves_unknown_codes_and_explanatory_text() {
    let mut manager = Harness::start();
    let (mut client, peer) = manager.register(11);
    client.send(&clear(peer.session_id, 31));
    let request = take_clear(next(&mut manager.incoming));
    let rejection = wire::GenericResponse {
        code: 2_000_000_000,
        reason: "business decision preserved verbatim".to_owned(),
    };
    request.responder.reject(rejection.clone()).unwrap();
    assert_eq!(
        client.receive(),
        envelope(
            peer.session_id,
            31,
            wire::message::Payload::GenericResponse(rejection)
        )
    );
    manager.rpc.shutdown().unwrap();
}

#[test]
fn an_unencodable_fallback_closes_only_the_affected_connection() {
    let minimal = envelope(
        RpcSessionId::new(1),
        u64::MAX,
        wire::message::Payload::ClearRequest(wire::ClearRequest::default()),
    );
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: minimal.encoded_len(),
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    assert_eq!(peer.session_id, RpcSessionId::new(1));
    client.send(&minimal);
    drop(take_clear(next(&mut manager.incoming)));
    expect_closed(&mut client.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected unencodable-fallback disconnect");
    };
    assert_eq!(disconnected.peer_id, Some(peer.peer_id));
    let (mut healthy, fresh) = manager.register(12);
    healthy.send(&envelope(
        fresh.session_id,
        1,
        wire::message::Payload::ClearRequest(wire::ClearRequest::default()),
    ));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(healthy.receive().sequence, 1);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn old_session_submissions_and_responders_cannot_reach_a_replacement_connection() {
    let mut manager = Harness::start();
    let (mut old, before) = manager.register(11);
    old.send(&clear(before.session_id, 41));
    old.send(&clear(before.session_id, 42));
    let first = take_clear(next(&mut manager.incoming));
    let second = take_clear(next(&mut manager.incoming));
    drop(old);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected disconnect");
    };
    assert_eq!(disconnected.session_id, before.session_id);
    let (mut new, after) = manager.register(11);
    assert_ne!(after.session_id, before.session_id);
    assert!(!first.responder.is_valid());
    assert!(!second.responder.is_valid());
    assert!(matches!(
        first.responder.respond(completed()),
        Err(RpcError::StaleSession { .. } | RpcError::NotConnected)
    ));
    drop(second);
    let rpc = manager.rpc.client();
    assert_eq!(
        rpc.submit_install_read_fence(
            before.peer_id,
            before.session_id,
            wire::InstallReadFence::default()
        ),
        Err(RpcError::StaleSession {
            expected: after.session_id,
            actual: before.session_id
        })
    );
    assert_eq!(
        rpc.submit_install_read_fence(
            PeerId::new(999),
            after.session_id,
            wire::InstallReadFence::default()
        ),
        Err(RpcError::NotConnected)
    );
    expect_no_frame(&mut new.stream);
    new.send(&clear(after.session_id, 43));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(new.receive().sequence, 43);
    manager.rpc.shutdown().unwrap();
    assert_eq!(
        rpc.submit_install_read_fence(
            after.peer_id,
            after.session_id,
            wire::InstallReadFence::default()
        ),
        Err(RpcError::Stopped)
    );
}

#[test]
fn disconnect_releases_unanswered_credit_but_keeps_completed_responses_drainable() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 2,
        per_peer_response_queue_capacity: 2,
        ..config()
    });
    let (mut a, pa) = manager.register(11);
    let rpc = manager.rpc.client();
    rpc.submit_install_read_fence(pa.peer_id, pa.session_id, wire::InstallReadFence::default())
        .unwrap();
    rpc.submit_install_read_fence(pa.peer_id, pa.session_id, wire::InstallReadFence::default())
        .unwrap();
    let first = a.receive();
    a.receive();
    a.send(&installed(&first));
    a.send(&clear(pa.session_id, 71));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    a.receive();
    drop(a);
    assert!(matches!(
        next(&mut manager.incoming),
        IncomingMessage::Disconnected(_)
    ));
    // The old completed reply keeps one peer credit. Its unanswered request
    // releases the other credit, including when the same PeerId reconnects.
    let (mut resumed, same_peer) = manager.register(pa.peer_id.get());
    rpc.submit_install_read_fence(
        same_peer.peer_id,
        same_peer.session_id,
        wire::InstallReadFence::default(),
    )
    .unwrap();
    resumed.receive();
    rpc.disconnect(same_peer.peer_id, same_peer.session_id)
        .unwrap();
    assert!(matches!(
        next(&mut manager.incoming),
        IncomingMessage::Disconnected(_)
    ));
    let (mut b, pb) = manager.register(12);
    rpc.submit_install_read_fence(pb.peer_id, pb.session_id, wire::InstallReadFence::default())
        .unwrap();
    assert_eq!(
        rpc.submit_install_read_fence(pb.peer_id, pb.session_id, wire::InstallReadFence::default()),
        Err(RpcError::Overloaded)
    );
    let responses = manager.rpc.incoming_responses();
    let completed = next_response(&responses);
    assert_eq!(completed.peer_id, pa.peer_id);
    assert_eq!(completed.message, installed(&first));
    assert!(matches!(
        rpc.reserve_credits(pb.peer_id, pb.session_id, 1),
        Err(RpcError::Overloaded)
    ));
    drop(completed);
    rpc.submit_install_read_fence(pb.peer_id, pb.session_id, wire::InstallReadFence::default())
        .unwrap();
    assert_eq!(b.receive().sequence, 1);
    assert_eq!(b.receive().sequence, 2);
    manager.rpc.shutdown().unwrap();
    assert!(matches!(
        responses.try_recv(),
        Err(TryRecvError::Disconnected)
    ));
}

#[test]
fn undrained_responses_keep_their_peer_credit_across_replacement_and_reconnect() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 3,
        per_peer_response_queue_capacity: 1,
        ..config()
    });
    let (mut old, before) = manager.register(11);
    let rpc = manager.rpc.client();
    rpc.submit_install_read_fence(
        before.peer_id,
        before.session_id,
        wire::InstallReadFence::default(),
    )
    .unwrap();
    let request = old.receive();
    let old_response = installed(&request);
    old.send(&old_response);
    // A later request/reply is a barrier: the fence response is already queued.
    old.send(&clear(before.session_id, 71));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(old.receive().sequence, 71);

    let mut replacement = Client::connect(manager.addr);
    replacement.send(&registration());
    let IncomingMessage::Register(pending) = next(&mut manager.incoming) else {
        panic!("expected replacement registration");
    };
    let session = pending.session_id;
    pending.responder.accept(before.peer_id).unwrap();
    expect_registered(&replacement.receive(), before.peer_id.get(), session.get());
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected old binding to be disconnected");
    };
    assert_eq!(disconnected.session_id, before.session_id);
    let IncomingMessage::Registered(after) = next(&mut manager.incoming) else {
        panic!("expected replacement binding");
    };
    assert_eq!(after.peer_id, before.peer_id);
    assert_eq!(after.session_id, session);
    expect_closed(&mut old.stream);
    assert_eq!(
        rpc.submit_install_read_fence(
            after.peer_id,
            after.session_id,
            wire::InstallReadFence::default(),
        ),
        Err(RpcError::Overloaded)
    );

    // Old R still consumes this peer's one credit, but leaves global capacity
    // available to an unrelated peer.
    let (mut other, healthy) = manager.register(12);
    rpc.submit_install_read_fence(
        healthy.peer_id,
        healthy.session_id,
        wire::InstallReadFence::default(),
    )
    .unwrap();
    assert_eq!(other.receive().session_id, healthy.session_id.get());

    drop(replacement);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected replacement EOF");
    };
    assert_eq!(disconnected.session_id, after.session_id);
    let (mut reconnected, fresh) = manager.register(before.peer_id.get());
    assert_eq!(
        rpc.submit_install_read_fence(
            fresh.peer_id,
            fresh.session_id,
            wire::InstallReadFence::default(),
        ),
        Err(RpcError::Overloaded)
    );

    let responses = manager.rpc.incoming_responses();
    let received = next_response(&responses);
    assert_eq!(received.peer_id, before.peer_id);
    assert_eq!(received.message, old_response);
    assert!(matches!(
        rpc.reserve_credits(fresh.peer_id, fresh.session_id, 1),
        Err(RpcError::Overloaded)
    ));
    drop(received);
    let sequence = rpc
        .submit_install_read_fence(
            fresh.peer_id,
            fresh.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    let request = reconnected.receive();
    assert_eq!(request.sequence, sequence.get());
    assert_eq!(request.session_id, fresh.session_id.get());
    let fresh_response = installed(&request);
    reconnected.send(&fresh_response);
    reconnected.send(&clear(fresh.session_id, 72));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(reconnected.receive().sequence, 72);

    // Shutdown releases the healthy peer's unanswered request, while the fresh
    // completed response remains charged until its credit is dropped.
    manager.rpc.shutdown().unwrap();
    let received = responses.try_recv().unwrap();
    assert_eq!(received.peer_id, fresh.peer_id);
    assert_eq!(received.message, fresh_response);
    assert!(matches!(
        responses.try_recv(),
        Err(TryRecvError::Disconnected)
    ));
}

#[test]
fn completed_responses_remain_drainable_after_explicit_shutdown() {
    let mut manager = Harness::start();
    let (mut client, peer) = manager.register(11);
    let responses = manager.rpc.incoming_responses();
    manager
        .rpc
        .client()
        .submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    let request = client.receive();
    let response = installed(&request);
    client.send(&response);
    // Dispatching this later frame proves the response is already queued.
    client.send(&clear(peer.session_id, 71));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(client.receive().sequence, 71);

    manager.rpc.shutdown().unwrap();
    expect_closed(&mut client.stream);
    let received = responses.try_recv().unwrap();
    assert_eq!(received.peer_id, peer.peer_id);
    assert_eq!(received.message, response);
    assert!(matches!(
        responses.try_recv(),
        Err(TryRecvError::Disconnected)
    ));
}

#[test]
fn request_queue_overflow_closes_only_the_offending_client() {
    let mut manager = Harness::new(RpcConfig {
        per_peer_request_queue_capacity: 1,
        ..config()
    });
    let (mut a, pa) = manager.register(11);
    let (mut b, pb) = manager.register(12);
    a.send(&clear(pa.session_id, 81));
    a.send(&clear(pa.session_id, 82));
    expect_closed(&mut a.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected offending peer's disconnect");
    };
    assert_eq!(disconnected.peer_id, Some(pa.peer_id));
    b.send(&clear(pb.session_id, 83));
    let request = take_clear(next(&mut manager.incoming));
    assert_eq!(request.request_id.peer_id(), pb.peer_id);
    request.responder.respond(completed()).unwrap();
    assert_eq!(b.receive().sequence, 83);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn request_queue_overflow_preserves_the_reserved_disconnect_notification() {
    let mut manager = Harness::new(RpcConfig {
        max_connections: 1,
        per_peer_request_queue_capacity: 1,
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    client.send(&clear(peer.session_id, 85));
    client.send(&clear(peer.session_id, 86));
    expect_closed(&mut client.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("overflow must leave room for the disconnect notification");
    };
    assert_eq!(disconnected.peer_id, Some(peer.peer_id));
    // Draining the event returns the client slot for another registration.
    let (mut replacement, after) = manager.register(12);
    replacement.send(&clear(after.session_id, 87));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(replacement.receive().sequence, 87);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn a_response_without_an_in_flight_request_closes_only_that_connection() {
    let mut manager = Harness::start();
    let (mut offender, before) = manager.register(11);
    let (mut healthy, peer) = manager.register(12);
    offender.send(&envelope(
        before.session_id,
        97,
        wire::message::Payload::GenericResponse(generic(wire::GenericResponseCode::Failure)),
    ));
    expect_closed(&mut offender.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected protocol error disconnect");
    };
    assert_eq!(disconnected.peer_id, Some(before.peer_id));
    healthy.send(&clear(peer.session_id, 98));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(healthy.receive().sequence, 98);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn invalid_replies_cannot_consume_another_requests_credit_or_reach_business_logic() {
    use wire::message::Payload;

    for invalid in [
        "unknown sequence",
        "duplicate",
        "wrong kind",
        "generic success",
    ] {
        let mut manager = Harness::new(RpcConfig {
            incoming_response_queue_capacity: 2,
            per_peer_response_queue_capacity: 2,
            ..config()
        });
        let (mut offender, before) = manager.register(11);
        let (mut healthy, peer) = manager.register(12);
        let rpc = manager.rpc.client();
        for _ in 0..2 {
            rpc.submit_install_read_fence(
                before.peer_id,
                before.session_id,
                wire::InstallReadFence::default(),
            )
            .unwrap();
        }
        let first = offender.receive();
        let second = offender.receive();
        let valid = installed(&first);
        offender.send(&valid);
        let invalid_reply = match invalid {
            "unknown sequence" => installed(&envelope(
                before.session_id,
                second.sequence + 100,
                Payload::InstallReadFence(wire::InstallReadFence::default()),
            )),
            "duplicate" => valid.clone(),
            "wrong kind" => envelope(
                before.session_id,
                second.sequence,
                Payload::ReadFenceResolved(wire::ReadFenceResolved::default()),
            ),
            "generic success" => envelope(
                before.session_id,
                second.sequence,
                Payload::GenericResponse(generic(wire::GenericResponseCode::Success)),
            ),
            _ => unreachable!(),
        };
        offender.send(&invalid_reply);
        expect_closed(&mut offender.stream);
        let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
            panic!("expected protocol error disconnect for {invalid}");
        };
        assert_eq!(disconnected.peer_id, Some(before.peer_id));

        // A completed reply survives the disconnect. The rejected reply must not
        // enter the queue, and unanswered credit must be released for other peers.
        let responses = manager.rpc.incoming_responses();
        rpc.submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
        let healthy_request = healthy.receive();
        healthy.send(&installed(&healthy_request));
        assert_eq!(next_response(&responses).message, valid, "{invalid}");
        let healthy_response = next_response(&responses);
        assert_eq!(healthy_response.peer_id, peer.peer_id, "{invalid}");
        assert_eq!(
            healthy_response.message,
            installed(&healthy_request),
            "{invalid}"
        );
        assert!(
            matches!(responses.try_recv(), Err(TryRecvError::Empty)),
            "{invalid}"
        );
        manager.rpc.shutdown().unwrap();
    }
}

#[test]
fn a_reply_to_a_request_still_waiting_for_in_flight_capacity_is_rejected() {
    let mut manager = Harness::new(RpcConfig {
        max_in_flight_requests: 1,
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    let rpc = manager.rpc.client();
    rpc.submit_install_read_fence(
        peer.peer_id,
        peer.session_id,
        wire::InstallReadFence::default(),
    )
    .unwrap();
    client.receive();
    let unsent = rpc
        .submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    expect_no_frame(&mut client.stream);
    client.send(&envelope(
        peer.session_id,
        unsent.get(),
        wire::message::Payload::ReadFenceInstalled(wire::ReadFenceInstalled::default()),
    ));
    expect_closed(&mut client.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected protocol error disconnect");
    };
    assert_eq!(disconnected.peer_id, Some(peer.peer_id));
    assert!(matches!(
        manager.rpc.incoming_responses().try_recv(),
        Err(TryRecvError::Empty)
    ));
    manager.rpc.shutdown().unwrap();
}

#[test]
fn matching_generic_errors_and_acknowledgments_release_response_credit() {
    use wire::message::Payload;

    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 1,
        per_peer_response_queue_capacity: 1,
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    let rpc = manager.rpc.client();
    let responses = manager.rpc.incoming_responses();
    for code in [
        wire::GenericResponseCode::Failure as i32,
        wire::GenericResponseCode::Overloaded as i32,
        wire::GenericResponseCode::Dropped as i32,
        2_000_000_000,
        wire::GenericResponseCode::Success as i32,
    ] {
        if code == wire::GenericResponseCode::Success as i32 {
            rpc.submit_release_authorization(
                peer.peer_id,
                peer.session_id,
                wire::ReleaseAuthorization::default(),
            )
            .unwrap();
        } else {
            rpc.submit_install_read_fence(
                peer.peer_id,
                peer.session_id,
                wire::InstallReadFence::default(),
            )
            .unwrap();
        }
        let request = client.receive();
        let response = envelope(
            peer.session_id,
            request.sequence,
            Payload::GenericResponse(wire::GenericResponse {
                code,
                reason: "preserved response".to_owned(),
            }),
        );
        client.send(&response);
        let received = next_response(&responses);
        assert_eq!(received.peer_id, peer.peer_id);
        assert_eq!(received.message, response);
    }
    manager.rpc.shutdown().unwrap();
}

#[test]
fn four_megabyte_request_and_response_exceed_socket_buffers_and_remain_framed() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(64 * 1024),
        ..config()
    });
    let (mut client, peer) = manager.register(11);
    let buffers = small_buffers(&client.stream);
    let identity = object(&vec![0x5a; 4 * 1024 * 1024]);
    let request = envelope(
        peer.session_id,
        91,
        wire::message::Payload::ClearRequest(wire::ClearRequest {
            object_id: Some(identity.clone()),
        }),
    );
    assert!(request.encoded_len() > buffers);
    client.send(&request);
    let incoming = take_clear(next(&mut manager.incoming));
    assert_eq!(incoming.payload.object_id, Some(identity.clone()));
    let response = wire::ClearResponse {
        outcome: Some(wire::clear_response::Outcome::InvalidateLocally(
            wire::InvalidateLocally {
                object_id: Some(identity),
                slot_ref: Some(wire::SlotRef {
                    peer_id: peer.peer_id.get(),
                    slot_index: 9,
                    pool_epoch: 1,
                    slot_generation: 1,
                }),
            },
        )),
    };
    assert!(response.encoded_len() > buffers);
    incoming.responder.respond(response.clone()).unwrap();
    assert_eq!(
        client.receive(),
        envelope(
            peer.session_id,
            91,
            wire::message::Payload::ClearResponse(response)
        )
    );
    client.send(&clear(peer.session_id, 92));
    take_clear(next(&mut manager.incoming))
        .responder
        .respond(completed())
        .unwrap();
    assert_eq!(client.receive().sequence, 92);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn a_blocked_large_write_does_not_stop_reads_or_another_client() {
    let mut manager = Harness::new(RpcConfig {
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(64 * 1024),
        ..config()
    });
    let (mut a, pa) = manager.register(11);
    let (mut b, pb) = manager.register(12);
    small_buffers(&a.stream);
    let large = wire::InstallReadFence {
        object_id: Some(object(&vec![0x61; 4 * 1024 * 1024])),
        ..Default::default()
    };
    let sequence = manager
        .rpc
        .client()
        .submit_install_read_fence(pa.peer_id, pa.session_id, large.clone())
        .unwrap();
    let mut prefix = [0; 4];
    a.stream.read_exact(&mut prefix).unwrap();
    let size = u32::from_be_bytes(prefix) as usize;
    assert!(size > 4 * 1024 * 1024);
    // A keeps the large outgoing frame blocked. Its own inbound request and
    // another client's full round trip must still progress.
    a.send(&clear(pa.session_id, 101));
    b.send(&clear(pb.session_id, 102));
    let mut saw_a = false;
    let mut saw_b = false;
    for _ in 0..2 {
        let request = take_clear(next(&mut manager.incoming));
        if request.request_id.peer_id() == pa.peer_id {
            saw_a = true;
        } else {
            assert_eq!(request.request_id.peer_id(), pb.peer_id);
            saw_b = true;
        }
        request.responder.respond(completed()).unwrap();
    }
    assert!(saw_a && saw_b);
    assert_eq!(b.receive().sequence, 102);
    let mut bytes = vec![0; size];
    a.stream.read_exact(&mut bytes).unwrap();
    assert_eq!(
        wire::Message::decode(bytes.as_slice()).unwrap(),
        envelope(
            pa.session_id,
            sequence.get(),
            wire::message::Payload::InstallReadFence(large)
        )
    );
    assert_eq!(a.receive().sequence, 101);
    manager.rpc.shutdown().unwrap();
}
