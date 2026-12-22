// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::io::Read;
use std::sync::mpsc::{self, TryRecvError};
use std::thread;

use common::{Manager, TEST_TIMEOUT, expect_closed, receive, send};
use nixl_store_nsclient::rpc::{IncomingMessage, IncomingRequest, RpcConfig, RpcError};
use nixl_store_types::internal::RpcSessionId;
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;

fn install(session: u64, sequence: u64) -> wire::Message {
    wire::Message {
        session_id: session,
        sequence,
        payload: Some(wire::message::Payload::InstallReadFence(
            wire::InstallReadFence {
                fence_owner: Some(wire::FenceOwner {
                    peer_id: 31,
                    session_id: 41,
                    request_seq: sequence,
                }),
                object_id: Some(wire::ObjectId {
                    namespace: b"incoming-test".to_vec(),
                    key: sequence.to_be_bytes().to_vec(),
                }),
                old_slot_ref: Some(wire::SlotRef {
                    peer_id: 11,
                    allocation_serial: sequence,
                    pool_epoch: 7,
                    segment_id: Some(wire::SegmentId {
                        id: 1,
                        allocation_authority: wire::AllocationAuthority::Nsclient as i32,
                    }),
                }),
                kind: wire::ReadFenceKind::Remove as i32,
            },
        )),
    }
}

fn take_install(
    message: IncomingMessage,
) -> IncomingRequest<wire::InstallReadFence, wire::ReadFenceInstalled> {
    match message {
        IncomingMessage::InstallReadFence(request) => request,
        _ => panic!("expected InstallReadFence"),
    }
}

fn installed(payload: &wire::InstallReadFence) -> wire::ReadFenceInstalled {
    wire::ReadFenceInstalled {
        fence_owner: payload.fence_owner,
        object_id: payload.object_id.clone(),
        old_slot_ref: payload.old_slot_ref,
    }
}

fn assert_installed(message: &wire::Message, request: &wire::Message) {
    assert_eq!(message.session_id, request.session_id);
    assert_eq!(message.sequence, request.sequence);
    let Some(wire::message::Payload::InstallReadFence(payload)) = &request.payload else {
        panic!("test request has wrong payload");
    };
    assert_eq!(
        message.payload,
        Some(wire::message::Payload::ReadFenceInstalled(installed(
            payload
        )))
    );
}

#[test]
fn all_manager_request_types_have_business_controlled_responses() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    let first = install(17, 91);
    send(&mut stream, &first);
    let request = take_install(manager.next(&incoming));
    assert_eq!(request.request_id.session_id().get(), 17);
    assert_eq!(request.request_id.sequence().get(), 91);
    assert_eq!(request.responder.request_id(), request.request_id);
    assert!(request.responder.is_valid());
    request
        .responder
        .respond(installed(&request.payload))
        .unwrap();
    assert_installed(&receive(&mut stream), &first);
    let Some(wire::message::Payload::InstallReadFence(fenced)) = &first.payload else {
        panic!("test request has wrong payload");
    };

    let resolve = wire::ResolveReadFence {
        fence_owner: Some(wire::FenceOwner {
            peer_id: 31,
            session_id: 41,
            request_seq: 91,
        }),
        object_id: Some(wire::ObjectId {
            namespace: b"incoming-test".to_vec(),
            key: b"resolved".to_vec(),
        }),
        old_slot_ref: fenced.old_slot_ref.map(Box::new),
        resolution: Some(wire::resolve_read_fence::Resolution::RemoveOld(
            wire::RemoveOldBinding {},
        )),
    };
    send(
        &mut stream,
        &wire::Message {
            session_id: 17,
            sequence: 23,
            payload: Some(wire::message::Payload::ResolveReadFence(resolve.clone())),
        },
    );
    let IncomingMessage::ResolveReadFence(request) = manager.next(&incoming) else {
        panic!("expected ResolveReadFence");
    };
    assert_eq!(request.payload, resolve);
    request
        .responder
        .respond(wire::ReadFenceResolved {
            fence_owner: resolve.fence_owner,
            object_id: resolve.object_id.clone(),
        })
        .unwrap();
    let response = receive(&mut stream);
    assert_eq!((response.session_id, response.sequence), (17, 23));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::ReadFenceResolved(_))
    ));

    let release = wire::ReleaseAuthorization {
        slot_ref: Some(wire::SlotRef {
            peer_id: 11,
            allocation_serial: 9,
            ..Default::default()
        }),
    };
    send(
        &mut stream,
        &wire::Message {
            session_id: 17,
            sequence: 5,
            payload: Some(wire::message::Payload::ReleaseAuthorization(release)),
        },
    );
    let IncomingMessage::ReleaseAuthorization(request) = manager.next(&incoming) else {
        panic!("expected ReleaseAuthorization");
    };
    assert_eq!(request.payload, release);
    request
        .responder
        .respond(wire::GenericResponse {
            code: wire::GenericResponseCode::Success as i32,
            reason: String::new(),
        })
        .unwrap();
    let response = receive(&mut stream);
    assert_eq!(response.sequence, 5);
    assert!(
        matches!(response.payload, Some(wire::message::Payload::GenericResponse(response))
        if response.code == wire::GenericResponseCode::Success as i32)
    );
    rpc.shutdown().unwrap();
}

#[test]
fn independent_requests_and_responses_interleave_without_sharing_a_sequence_counter() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    let session = RpcSessionId::new(17);
    let first_sequence =
        common::submit_clear(&rpc.client(), session, wire::ClearRequest::default()).unwrap();
    let outgoing = receive(&mut stream);
    assert_eq!(outgoing.sequence, first_sequence.get());
    let first = install(17, 91);
    send(&mut stream, &first);
    let request = take_install(manager.next(&incoming));
    request
        .responder
        .respond(installed(&request.payload))
        .unwrap();
    assert_installed(&receive(&mut stream), &first);
    send(
        &mut stream,
        &wire::Message {
            session_id: 17,
            sequence: outgoing.sequence,
            payload: Some(wire::message::Payload::ClearResponse(
                wire::ClearResponse::default(),
            )),
        },
    );
    let response = manager.next_response(&rpc.incoming_responses());
    assert_eq!(response.sequence, outgoing.sequence);
    let second_sequence =
        common::submit_completion(&rpc.client(), session, wire::CompletionNotif::default())
            .unwrap();
    let completion = receive(&mut stream);
    assert_eq!(second_sequence.get(), first_sequence.get() + 1);
    assert_eq!(completion.sequence, second_sequence.get());
    rpc.shutdown().unwrap();
}

#[test]
fn responses_follow_business_completion_order() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    for sequence in [11, 12] {
        send(&mut stream, &install(17, sequence));
    }
    let first = take_install(manager.next(&incoming));
    let second = take_install(manager.next(&incoming));
    second
        .responder
        .respond(installed(&second.payload))
        .unwrap();
    first.responder.respond(installed(&first.payload)).unwrap();
    assert_installed(&receive(&mut stream), &install(17, 12));
    assert_installed(&receive(&mut stream), &install(17, 11));
    rpc.shutdown().unwrap();
}

#[test]
fn repeated_requests_are_forwarded_without_duplicate_tracking() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    let message = install(17, 1);
    send(&mut stream, &message);
    send(&mut stream, &message);
    let first = take_install(manager.next(&incoming));
    let second = take_install(manager.next(&incoming));
    assert_eq!(first.request_id, second.request_id);
    first.responder.respond(installed(&first.payload)).unwrap();
    second
        .responder
        .respond(installed(&second.payload))
        .unwrap();
    assert_installed(&receive(&mut stream), &message);
    assert_installed(&receive(&mut stream), &message);
    rpc.shutdown().unwrap();
}

#[test]
fn abandoning_a_responder_sends_dropped_and_keeps_the_connection_usable() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    send(&mut stream, &install(17, 1));
    drop(manager.next(&incoming));
    let dropped = receive(&mut stream);
    assert_eq!((dropped.session_id, dropped.sequence), (17, 1));
    assert!(
        matches!(dropped.payload, Some(wire::message::Payload::GenericResponse(response))
        if response.code == wire::GenericResponseCode::Dropped as i32)
    );
    send(&mut stream, &install(17, 2));
    let request = take_install(manager.next(&incoming));
    request
        .responder
        .respond(installed(&request.payload))
        .unwrap();
    assert_installed(&receive(&mut stream), &install(17, 2));
    rpc.shutdown().unwrap();
}

#[test]
fn full_incoming_request_queue_closes_the_connection() {
    let manager = Manager::new();
    let config = RpcConfig {
        incoming_request_queue_capacity: 1,
        ..manager.config()
    };
    let (mut rpc, incoming, mut stream) = manager.start_incoming(config);
    send(&mut stream, &install(17, 1));
    send(&mut stream, &install(17, 2));
    expect_closed(&mut stream);
    let mut stream = manager.register(&rpc, 18);
    assert!(matches!(incoming.try_recv(), Err(TryRecvError::Empty)));
    send(&mut stream, &install(18, 3));
    let request = take_install(manager.next(&incoming));
    request
        .responder
        .respond(installed(&request.payload))
        .unwrap();
    assert_installed(&receive(&mut stream), &install(18, 3));
    rpc.shutdown().unwrap();
}

#[test]
fn incoming_queue_capacity_counts_only_requests_waiting_for_business_logic() {
    let manager = Manager::new();
    let config = RpcConfig {
        incoming_request_queue_capacity: 1,
        ..manager.config()
    };
    let (mut rpc, incoming, mut stream) = manager.start_incoming(config);
    send(&mut stream, &install(17, 1));
    let first = take_install(manager.next(&incoming));
    send(&mut stream, &install(17, 2));
    let second = take_install(manager.next(&incoming));
    second
        .responder
        .respond(installed(&second.payload))
        .unwrap();
    first.responder.respond(installed(&first.payload)).unwrap();
    assert_installed(&receive(&mut stream), &install(17, 2));
    assert_installed(&receive(&mut stream), &install(17, 1));
    rpc.shutdown().unwrap();
}

#[test]
fn explicit_generic_rejection_preserves_reason_and_unknown_code() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    send(&mut stream, &install(17, 1));
    let request = take_install(manager.next(&incoming));
    let rejection = wire::GenericResponse {
        code: 713,
        reason: "business logic rejected this fence".to_owned(),
    };
    request.responder.reject(rejection.clone()).unwrap();
    let response = receive(&mut stream);
    assert_eq!(response.sequence, 1);
    assert_eq!(
        response.payload,
        Some(wire::message::Payload::GenericResponse(rejection))
    );
    rpc.shutdown().unwrap();
}

#[test]
fn oversized_response_returns_local_error_and_sends_generic_failure() {
    let manager = Manager::new();
    let config = RpcConfig {
        max_frame_bytes: 256,
        ..manager.config()
    };
    let (mut rpc, incoming, mut stream) = manager.start_incoming(config);
    send(&mut stream, &install(17, 1));
    let first = take_install(manager.next(&incoming));
    let mut oversized = installed(&first.payload);
    oversized.object_id.as_mut().unwrap().key = vec![7; 512];
    assert!(matches!(
        first.responder.respond(oversized),
        Err(RpcError::MessageTooLarge { maximum: 256, .. })
    ));
    let failure = receive(&mut stream);
    assert_eq!(failure.sequence, 1);
    assert!(
        matches!(failure.payload, Some(wire::message::Payload::GenericResponse(response))
        if response.code == wire::GenericResponseCode::Failure as i32)
    );
    send(&mut stream, &install(17, 2));
    let second = take_install(manager.next(&incoming));
    second
        .responder
        .respond(installed(&second.payload))
        .unwrap();
    assert_installed(&receive(&mut stream), &install(17, 2));
    rpc.shutdown().unwrap();
}

#[test]
fn cloned_incoming_queue_supports_multiple_blocking_business_consumers() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    let (sender, received) = mpsc::channel();
    let workers: Vec<_> = (0..4)
        .map(|_| {
            let incoming = incoming.clone();
            let sender = sender.clone();
            thread::spawn(move || {
                let request = take_install(incoming.blocking_recv().expect("request queue closed"));
                let sequence = request.request_id.sequence().get();
                let result = request.responder.respond(installed(&request.payload));
                sender.send((sequence, result)).unwrap();
            })
        })
        .collect();
    for sequence in 1..=4 {
        send(&mut stream, &install(17, sequence));
    }
    let mut sequences = Vec::new();
    for _ in 0..4 {
        let (sequence, result) = received.recv_timeout(TEST_TIMEOUT).unwrap();
        result.unwrap();
        sequences.push(sequence);
    }
    sequences.sort_unstable();
    assert_eq!(sequences, vec![1, 2, 3, 4]);
    let mut replies: Vec<_> = (0..4).map(|_| receive(&mut stream).sequence).collect();
    replies.sort_unstable();
    assert_eq!(replies, sequences);
    for worker in workers {
        worker.join().unwrap();
    }
    rpc.shutdown().unwrap();
    assert_eq!(incoming.try_recv().unwrap_err(), TryRecvError::Disconnected);
}

#[test]
fn peer_replies_fit_while_all_local_credits_are_used_and_writes_are_blocked() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start_with_capacity(
        RpcConfig {
            max_frame_bytes: 8 * 1024 * 1024,
            send_buffer_bytes: Some(4096),
            incoming_response_queue_capacity: 2,
            incoming_request_queue_capacity: 2,
            max_in_flight_requests: 1,
            ..manager.config()
        },
        1,
    );
    assert_eq!(rpc.config().outgoing_queue_capacity().unwrap(), 4);
    let incoming = rpc.incoming_requests();
    common::set_small_socket_buffers(&stream, 4096);
    let client = rpc.client();
    let mut credits = client.reserve_credits(RpcSessionId::new(17), 2).unwrap();
    let first_sequence = client
        .clear(
            credits.pop().unwrap(),
            wire::ClearRequest {
                object_id: Some(wire::ObjectId {
                    namespace: Vec::new(),
                    key: vec![7; 4 * 1024 * 1024],
                }),
            },
        )
        .unwrap();
    let second_sequence = client
        .clear(credits.pop().unwrap(), wire::ClearRequest::default())
        .unwrap();
    // Leave the large request partly written while incoming requests still flow.
    assert_eq!(stream.peek(&mut [0]).unwrap(), 1);
    send(&mut stream, &install(17, 91));
    send(&mut stream, &install(17, 92));
    let first = take_install(manager.next(&incoming));
    let second = take_install(manager.next(&incoming));
    first.responder.respond(installed(&first.payload)).unwrap();
    second
        .responder
        .respond(installed(&second.payload))
        .unwrap();
    assert_eq!(
        client
            .reserve_credits(RpcSessionId::new(17), 1)
            .unwrap_err(),
        RpcError::Overloaded
    );

    let first = receive(&mut stream);
    assert_eq!(first.sequence, first_sequence.get());
    assert!(first.encoded_len() > 4 * 1024 * 1024);
    // Replies bypass the second local request, which is blocked by the
    // in-flight limit until the first request receives its response.
    assert_installed(&receive(&mut stream), &install(17, 91));
    assert_installed(&receive(&mut stream), &install(17, 92));
    let response = |sequence| wire::Message {
        session_id: 17,
        sequence,
        payload: Some(wire::message::Payload::ClearResponse(
            wire::ClearResponse::default(),
        )),
    };
    send(&mut stream, &response(first_sequence.get()));
    let second = receive(&mut stream);
    assert_eq!(second.sequence, second_sequence.get());
    send(&mut stream, &response(second_sequence.get()));
    let responses = rpc.incoming_responses();
    for sequence in [first_sequence, second_sequence] {
        assert_eq!(manager.response(&responses), response(sequence.get()));
    }
    assert_eq!(
        client
            .reserve_credits(RpcSessionId::new(17), 2)
            .unwrap()
            .len(),
        2
    );
    rpc.shutdown().unwrap();
}

#[test]
fn shutdown_invalidates_responders_and_wakes_blocking_consumers() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    send(&mut stream, &install(17, 1));
    let request = take_install(manager.next(&incoming));
    let waiting_queue = incoming.clone();
    let (sender, received) = mpsc::sync_channel(1);
    let waiter = thread::spawn(move || {
        sender
            .send(waiting_queue.blocking_recv().is_none())
            .unwrap();
    });
    rpc.shutdown().unwrap();
    assert!(!request.responder.is_valid());
    assert_eq!(
        request.responder.respond(installed(&request.payload)),
        Err(RpcError::Stopped)
    );
    assert!(received.recv_timeout(TEST_TIMEOUT).unwrap());
    waiter.join().unwrap();
    assert_eq!(incoming.try_recv().unwrap_err(), TryRecvError::Disconnected);
}

#[test]
fn request_and_response_larger_than_socket_buffers_preserve_full_payloads() {
    const PAYLOAD_BYTES: usize = 4 * 1024 * 1024;
    const SOCKET_BYTES: usize = 64 * 1024;
    let manager = Manager::new();
    let config = RpcConfig {
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(SOCKET_BYTES),
        recv_buffer_bytes: Some(SOCKET_BYTES),
        ..manager.config()
    };
    let (mut rpc, incoming, mut stream) = manager.start_incoming(config);
    let socket_buffer_bytes = common::set_small_socket_buffers(&stream, SOCKET_BYTES);
    let mut message = install(17, 71);
    let Some(wire::message::Payload::InstallReadFence(payload)) = message.payload.as_mut() else {
        unreachable!();
    };
    payload.object_id.as_mut().unwrap().key = (0..PAYLOAD_BYTES)
        .map(|index| ((index % 251) ^ ((index / 251) % 256)) as u8)
        .collect();
    assert!(message.encoded_len() > PAYLOAD_BYTES);
    assert!(message.encoded_len() > socket_buffer_bytes);
    send(&mut stream, &message);
    let request = take_install(manager.next(&incoming));
    assert_eq!(request.request_id.session_id().get(), message.session_id);
    assert_eq!(request.request_id.sequence().get(), message.sequence);
    assert_eq!(
        Some(wire::message::Payload::InstallReadFence(
            request.payload.clone()
        )),
        message.payload,
    );
    request
        .responder
        .respond(installed(&request.payload))
        .unwrap();
    let response = receive(&mut stream);
    assert!(response.encoded_len() > PAYLOAD_BYTES);
    assert!(response.encoded_len() > socket_buffer_bytes);
    assert_installed(&response, &message);

    // The next frame must start at the exact boundary after the large payload.
    let small = install(17, 72);
    send(&mut stream, &small);
    let request = take_install(manager.next(&incoming));
    assert_eq!(
        Some(wire::message::Payload::InstallReadFence(
            request.payload.clone()
        )),
        small.payload,
    );
    request
        .responder
        .respond(installed(&request.payload))
        .unwrap();
    assert_installed(&receive(&mut stream), &small);
    rpc.shutdown().unwrap();
}

#[test]
fn partial_frame_finishes_before_fifo_messages_with_available_request_credit() {
    let manager = Manager::new();
    let config = RpcConfig {
        max_frame_bytes: 32 * 1024 * 1024,
        incoming_response_queue_capacity: 3,
        max_in_flight_requests: 3,
        ..manager.config()
    };
    let (mut rpc, incoming, mut stream) = manager.start_incoming(config);
    let session = RpcSessionId::new(17);
    let client = rpc.client();
    let first_sequence = common::submit_clear(
        &client,
        session,
        wire::ClearRequest {
            object_id: Some(wire::ObjectId {
                namespace: Vec::new(),
                key: vec![5; 16 * 1024 * 1024],
            }),
        },
    )
    .unwrap();
    let mut prefix = [0; 4];
    stream.read_exact(&mut prefix).unwrap();
    let length = u32::from_be_bytes(prefix) as usize;
    assert!(length > 16 * 1024 * 1024);
    let mut payload = vec![0; length];
    stream.read_exact(&mut payload[..1]).unwrap();

    let second_sequence =
        common::submit_clear(&client, session, wire::ClearRequest::default()).unwrap();
    send(&mut stream, &install(17, 91));
    let request = take_install(manager.next(&incoming));
    request
        .responder
        .respond(installed(&request.payload))
        .unwrap();
    let third_sequence =
        common::submit_clear(&client, session, wire::ClearRequest::default()).unwrap();
    // Reading remains active while the current frame cannot finish writing.
    send(&mut stream, &install(17, 92));
    let later = take_install(manager.next(&incoming));
    stream.read_exact(&mut payload[1..]).unwrap();
    let first = wire::Message::decode(payload.as_slice()).unwrap();
    assert_eq!(first.sequence, first_sequence.get());
    // Available request credit preserves FIFO between requests and responses.
    let second = receive(&mut stream);
    assert_installed(&receive(&mut stream), &install(17, 91));
    let third = receive(&mut stream);
    later.responder.respond(installed(&later.payload)).unwrap();
    assert_installed(&receive(&mut stream), &install(17, 92));

    let responses = rpc.incoming_responses();
    for (request, sequence) in [(third, third_sequence), (second, second_sequence)] {
        assert_eq!(request.session_id, session.get());
        assert_eq!(request.sequence, sequence.get());
        assert!(matches!(
            request.payload,
            Some(wire::message::Payload::ClearRequest(_))
        ));
        let expected = wire::Message {
            session_id: request.session_id,
            sequence: request.sequence,
            payload: Some(wire::message::Payload::ClearResponse(
                wire::ClearResponse::default(),
            )),
        };
        send(&mut stream, &expected);
        let response = common::queue_result(|| responses.try_recv());
        assert_eq!(response.message, expected);
        let credit = response.credit.expect("batched request credit");
        assert_eq!(credit.session_id(), session);
        let follow_up = client.clear(credit, wire::ClearRequest::default()).unwrap();
        assert_eq!(receive(&mut stream).sequence, follow_up.get());
    }
    rpc.shutdown().unwrap();
}
