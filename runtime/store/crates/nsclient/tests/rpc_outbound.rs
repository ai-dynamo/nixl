// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::collections::{HashMap, HashSet};
use std::io::{self, Read};
use std::sync::{Arc, Barrier, mpsc};
use std::thread;
use std::time::Duration;

use common::{
    Manager, TEST_TIMEOUT, expect_registration, receive, registration, send,
    set_small_socket_buffers,
};
use nixl_store_nsclient::rpc::{IncomingMessage, Rpc, RpcClient, RpcConfig, RpcError};
use nixl_store_types::internal::RpcSessionId;
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;

fn session() -> RpcSessionId {
    RpcSessionId::new(17)
}

fn object(key: &[u8]) -> wire::ObjectId {
    wire::ObjectId {
        namespace: b"test".to_vec(),
        key: key.to_vec(),
    }
}

fn clear(key: &[u8]) -> wire::ClearRequest {
    wire::ClearRequest {
        object_id: Some(object(key)),
    }
}

fn clear_response() -> wire::message::Payload {
    wire::message::Payload::ClearResponse(wire::ClearResponse {
        outcome: Some(wire::clear_response::Outcome::Completed(
            wire::ClearCompleted {},
        )),
    })
}

fn reply(request: &wire::Message, payload: wire::message::Payload) -> wire::Message {
    wire::Message {
        session_id: request.session_id,
        sequence: request.sequence,
        payload: Some(payload),
    }
}

fn expect_no_frame(stream: &mut std::net::TcpStream) {
    stream
        .set_read_timeout(Some(Duration::from_millis(75)))
        .unwrap();
    let mut byte = [0];
    match stream.read(&mut byte) {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) => {}
        other => panic!("expected no frame, got {other:?}"),
    }
    stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
}

#[test]
fn all_nine_request_methods_pipeline_and_deliver_raw_correlated_responses() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(manager.config());
    let client = rpc.client();
    let put = wire::StartPutRequest {
        object_id: Some(object(b"put")),
        value_length: 123,
        request_kind: wire::PutRequestKind::Put as i32,
        ..Default::default()
    };
    let commit = wire::CommitRequest {
        object_id: Some(object(b"commit")),
        mutation_request_seq: 42,
        ..Default::default()
    };
    let abort = wire::AbortPutRequest {
        object_id: Some(object(b"abort")),
        mutation_request_seq: 43,
        ..Default::default()
    };
    let get = wire::StartGetRequest {
        object_id: Some(object(b"get")),
        acquire_seq_num: 91,
        destination_capacity: 123,
    };
    let size = wire::SizeQueryRequest {
        object_id: Some(object(b"size")),
    };
    let metadata = wire::StableMetadataQueryRequest {
        peer_id: 11,
        segment_id: Some(wire::SegmentId {
            id: 8,
            allocation_authority: wire::AllocationAuthority::Nsclient as i32,
        }),
    };
    let clear_request = clear(b"clear");
    let completion = wire::CompletionNotif::default();
    let failed = wire::WriteFailed::default();
    let sequences = [
        common::submit_start_put(&client, session(), put.clone()).unwrap(),
        common::submit_commit(&client, session(), commit.clone()).unwrap(),
        common::submit_abort_put(&client, session(), abort.clone()).unwrap(),
        common::submit_start_get(&client, session(), get.clone()).unwrap(),
        common::submit_clear(&client, session(), clear_request.clone()).unwrap(),
        common::submit_size_query(&client, session(), size.clone()).unwrap(),
        common::submit_stable_metadata_query(&client, session(), metadata).unwrap(),
        common::submit_completion(&client, session(), completion.clone()).unwrap(),
        common::submit_write_failed(&client, session(), failed).unwrap(),
    ];
    let expected = [
        wire::message::Payload::StartPutRequest(put),
        wire::message::Payload::CommitRequest(commit),
        wire::message::Payload::AbortPutRequest(abort),
        wire::message::Payload::StartGetRequest(get),
        wire::message::Payload::ClearRequest(clear_request),
        wire::message::Payload::SizeQueryRequest(size),
        wire::message::Payload::StableMetadataQueryRequest(metadata),
        wire::message::Payload::Completion(completion),
        wire::message::Payload::WriteFailed(failed),
    ];
    let requests: Vec<_> = expected
        .into_iter()
        .zip(sequences)
        .enumerate()
        .map(|(index, (payload, sequence))| {
            let message = receive(&mut stream);
            assert_eq!(sequence.get(), index as u64 + 1);
            assert_eq!(message.session_id, 17);
            assert_eq!(message.sequence, sequence.get());
            assert_eq!(message.payload, Some(payload));
            message
        })
        .collect();
    let success = wire::GenericResponse {
        code: wire::GenericResponseCode::Success as i32,
        reason: "processed".to_owned(),
    };
    let payloads = [
        wire::message::Payload::StartPutResponse(wire::StartPutResponse::default()),
        wire::message::Payload::CommitResponse(wire::CommitResponse::default()),
        wire::message::Payload::AbortPutResponse(wire::AbortPutResponse::default()),
        wire::message::Payload::StartGetResponse(wire::StartGetResponse::default()),
        clear_response(),
        wire::message::Payload::SizeQueryResponse(wire::SizeQueryResponse::default()),
        wire::message::Payload::StableMetadataQueryResponse(
            wire::StableMetadataQueryResponse::default(),
        ),
        wire::message::Payload::GenericResponse(success.clone()),
        wire::message::Payload::GenericResponse(success),
    ];
    // Completion order is independent of submission order. The business logic
    // correlates the raw envelopes using the returned sequence and session.
    let responses: Vec<_> = requests
        .iter()
        .zip(payloads)
        .map(|(request, payload)| reply(request, payload))
        .rev()
        .collect();
    for response in &responses {
        send(&mut stream, response);
    }
    let incoming = rpc.incoming_responses();
    for response in responses {
        assert_eq!(manager.response(&incoming), response);
    }
    rpc.shutdown().unwrap();
}

#[test]
fn request_and_response_larger_than_socket_buffers_arrive_intact() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(64 * 1024),
        ..manager.config()
    });
    let buffer_bytes = set_small_socket_buffers(&stream, 64 * 1024);
    let key: Vec<_> = (0..4 * 1024 * 1024).map(|i| (i % 251) as u8).collect();
    let request = clear(&key);
    let sequence = common::submit_clear(&rpc.client(), session(), request.clone()).unwrap();
    let expected_request = wire::Message {
        session_id: session().get(),
        sequence: sequence.get(),
        payload: Some(wire::message::Payload::ClearRequest(request)),
    };
    assert!(expected_request.encoded_len() > buffer_bytes);
    assert_eq!(receive(&mut stream), expected_request);

    let response = reply(
        &expected_request,
        wire::message::Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::InvalidateLocally(
                wire::InvalidateLocally {
                    object_id: Some(object(&key)),
                    slot_ref: Some(wire::SlotRef::default()),
                },
            )),
        }),
    );
    assert!(response.encoded_len() > buffer_bytes);
    send(&mut stream, &response);
    assert_eq!(manager.response(&rpc.incoming_responses()), response);

    // The next frame must remain distinct after the large frame in each direction.
    manager.barrier(&rpc, &mut stream);
    rpc.shutdown().unwrap();
}

#[test]
fn cloned_clients_allocate_unique_sequences_and_safely_share_credit() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RpcClient>();
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 4,
        max_in_flight_requests: 4,
        ..manager.config()
    });
    let barrier = Arc::new(Barrier::new(17));
    let threads: Vec<_> = (0..16u8)
        .map(|key| {
            let client = rpc.client();
            let barrier = barrier.clone();
            thread::spawn(move || {
                barrier.wait();
                (key, common::submit_clear(&client, session(), clear(&[key])))
            })
        })
        .collect();
    barrier.wait();
    let mut accepted = HashMap::new();
    for handle in threads {
        let (key, result) = handle.join().unwrap();
        match result {
            Ok(sequence) => {
                assert!(accepted.insert(key, sequence.get()).is_none());
            }
            Err(error) => assert_eq!(error, RpcError::Overloaded),
        }
    }
    assert_eq!(accepted.len(), 4);
    assert_eq!(accepted.values().collect::<HashSet<_>>().len(), 4);
    for _ in 0..4 {
        let request = receive(&mut stream);
        let Some(wire::message::Payload::ClearRequest(payload)) = &request.payload else {
            panic!("expected ClearRequest");
        };
        let key = payload.object_id.as_ref().unwrap().key[0];
        assert_eq!(accepted[&key], request.sequence);
        send(&mut stream, &reply(&request, clear_response()));
    }
    let responses = rpc.incoming_responses();
    for _ in 0..4 {
        manager.response(&responses);
    }
    let sequence = common::submit_clear(&rpc.client(), session(), clear(b"reused")).unwrap();
    assert_eq!(receive(&mut stream).sequence, sequence.get());
    rpc.shutdown().unwrap();
}

#[test]
fn response_credit_covers_in_flight_requests_and_uncollected_responses() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 2,
        max_in_flight_requests: 2,
        ..manager.config()
    });
    let client = rpc.client();
    common::submit_clear(&client, session(), clear(b"first")).unwrap();
    common::submit_clear(&client, session(), clear(b"second")).unwrap();
    let first = receive(&mut stream);
    let second = receive(&mut stream);
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"full")),
        Err(RpcError::Overloaded)
    );
    send(&mut stream, &reply(&first, clear_response()));
    // Receiving a response must not release credit before business logic
    // removes that response from its queue.
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"still-full")),
        Err(RpcError::Overloaded)
    );
    assert_eq!(
        manager.response(&rpc.incoming_responses()),
        reply(&first, clear_response())
    );
    let third = common::submit_clear(&client, session(), clear(b"third")).unwrap();
    assert_eq!(receive(&mut stream).sequence, third.get());
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"full-again")),
        Err(RpcError::Overloaded)
    );
    send(&mut stream, &reply(&second, clear_response()));
    manager.response(&rpc.incoming_responses());
    rpc.shutdown().unwrap();
}

#[test]
fn outgoing_capacity_covers_all_reserved_requests_and_peer_replies() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 3,
        incoming_request_queue_capacity: 2,
        ..manager.config()
    });
    assert_eq!(rpc.config().outgoing_queue_capacity().unwrap(), 5);
    let client = rpc.client();
    let credits = client.reserve_credits(session(), 3).unwrap();
    assert_eq!(
        client.reserve_credits(session(), 1).unwrap_err(),
        RpcError::Overloaded
    );
    for credit in credits {
        client.clear(credit, clear(b"reserved")).unwrap();
    }
    let requests: Vec<_> = (0..3).map(|_| receive(&mut stream)).collect();
    let incoming = rpc.incoming_requests();
    for sequence in [91, 92] {
        send(
            &mut stream,
            &wire::Message {
                session_id: session().get(),
                sequence,
                payload: Some(wire::message::Payload::InstallReadFence(
                    wire::InstallReadFence::default(),
                )),
            },
        );
        let IncomingMessage::InstallReadFence(request) = manager.next(&incoming) else {
            panic!("expected peer request");
        };
        request
            .responder
            .respond(wire::ReadFenceInstalled::default())
            .unwrap();
    }
    for sequence in [91, 92] {
        assert_eq!(receive(&mut stream).sequence, sequence);
    }
    for request in requests {
        send(&mut stream, &reply(&request, clear_response()));
        assert_eq!(
            manager.response(&rpc.incoming_responses()),
            reply(&request, clear_response())
        );
    }
    assert_eq!(client.reserve_credits(session(), 3).unwrap().len(), 3);
    rpc.shutdown().unwrap();
}

#[test]
fn in_flight_limit_gates_transmission_without_limiting_admission_to_that_number() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 3,
        max_in_flight_requests: 1,
        ..manager.config()
    });
    let client = rpc.client();
    let sequences: Vec<_> = (0..3)
        .map(|n| common::submit_clear(&client, session(), clear(&[n])).unwrap())
        .collect();
    let first = receive(&mut stream);
    assert_eq!(first.sequence, sequences[0].get());
    expect_no_frame(&mut stream);
    send(&mut stream, &reply(&first, clear_response()));
    let second = receive(&mut stream);
    assert_eq!(second.sequence, sequences[1].get());
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"credit-full")),
        Err(RpcError::Overloaded)
    );
    expect_no_frame(&mut stream);
    send(&mut stream, &reply(&second, clear_response()));
    let third = receive(&mut stream);
    assert_eq!(third.sequence, sequences[2].get());
    send(&mut stream, &reply(&third, clear_response()));
    let responses = rpc.incoming_responses();
    for sequence in sequences {
        assert_eq!(manager.response(&responses).sequence, sequence.get());
    }
    rpc.shutdown().unwrap();
}

#[test]
fn outgoing_requests_use_the_minimum_of_configured_limit_and_peer_capacity() {
    for (configured, peer_capacity) in [(3, 1), (1, 3)] {
        let manager = Manager::new();
        let (mut rpc, mut stream) = manager.start_with_capacity(
            RpcConfig {
                max_in_flight_requests: configured,
                ..manager.config()
            },
            peer_capacity,
        );
        assert_eq!(rpc.config().max_in_flight_requests, configured);
        let client = rpc.client();
        let first_sequence = common::submit_clear(&client, session(), clear(b"first")).unwrap();
        let second_sequence = common::submit_clear(&client, session(), clear(b"second")).unwrap();
        let first = receive(&mut stream);
        assert_eq!(first.sequence, first_sequence.get());
        expect_no_frame(&mut stream);
        send(&mut stream, &reply(&first, clear_response()));
        let second = receive(&mut stream);
        assert_eq!(second.sequence, second_sequence.get());
        send(&mut stream, &reply(&second, clear_response()));
        let responses = rpc.incoming_responses();
        assert_eq!(
            manager.response(&responses),
            reply(&first, clear_response())
        );
        assert_eq!(
            manager.response(&responses),
            reply(&second, clear_response())
        );
        rpc.shutdown().unwrap();
    }
}

#[test]
fn a_new_session_recomputes_the_effective_in_flight_limit() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start_with_capacity(
        RpcConfig {
            max_in_flight_requests: 2,
            ..manager.config()
        },
        1,
    );
    let client = rpc.client();
    common::submit_clear(&client, session(), clear(b"old-first")).unwrap();
    common::submit_clear(&client, session(), clear(b"old-second")).unwrap();
    assert_eq!(receive(&mut stream).sequence, 1);
    expect_no_frame(&mut stream);
    drop(stream);

    let mut stream = manager.accept_registration();
    manager.finish_registration_with_capacity(&rpc, &mut stream, 18, 3);
    assert_eq!(rpc.config().max_in_flight_requests, 2);
    let session = RpcSessionId::new(18);
    for key in [
        b"first".as_slice(),
        b"second".as_slice(),
        b"third".as_slice(),
    ] {
        common::submit_clear(&client, session, clear(key)).unwrap();
    }
    let first = receive(&mut stream);
    let second = receive(&mut stream);
    assert_eq!((first.session_id, first.sequence), (18, 1));
    assert_eq!((second.session_id, second.sequence), (18, 2));
    expect_no_frame(&mut stream);
    send(&mut stream, &reply(&first, clear_response()));
    let third = receive(&mut stream);
    assert_eq!((third.session_id, third.sequence), (18, 3));
    send(&mut stream, &reply(&second, clear_response()));
    send(&mut stream, &reply(&third, clear_response()));
    let responses = rpc.incoming_responses();
    for request in [first, second, third] {
        assert_eq!(
            manager.response(&responses),
            reply(&request, clear_response())
        );
    }
    rpc.shutdown().unwrap();
}

#[test]
fn responses_bypass_requests_blocked_by_the_in_flight_limit_without_releasing_request_credit() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start_with_capacity(
        RpcConfig {
            incoming_response_queue_capacity: 3,
            max_in_flight_requests: 3,
            ..manager.config()
        },
        1,
    );
    let client = rpc.client();
    let first_sequence = common::submit_clear(&client, session(), clear(b"first")).unwrap();
    let first = receive(&mut stream);
    assert_eq!(first.sequence, first_sequence.get());
    let second_sequence = common::submit_clear(&client, session(), clear(b"second")).unwrap();
    let third_sequence = common::submit_clear(&client, session(), clear(b"third")).unwrap();
    let requests = rpc.incoming_requests();
    let mut expected_responses = Vec::new();
    for sequence in [91u64, 92] {
        let request = wire::InstallReadFence {
            object_id: Some(object(&sequence.to_be_bytes())),
            ..Default::default()
        };
        send(
            &mut stream,
            &wire::Message {
                session_id: 17,
                sequence,
                payload: Some(wire::message::Payload::InstallReadFence(request)),
            },
        );
        let IncomingMessage::InstallReadFence(request) = manager.next(&requests) else {
            panic!("expected InstallReadFence");
        };
        let response = wire::ReadFenceInstalled {
            fence_owner: request.payload.fence_owner,
            object_id: request.payload.object_id,
            old_slot_ref: request.payload.old_slot_ref,
        };
        expected_responses.push(wire::Message {
            session_id: 17,
            sequence,
            payload: Some(wire::message::Payload::ReadFenceInstalled(response.clone())),
        });
        request.responder.respond(response).unwrap();
    }
    // Replies must pass both queued requests, in business completion order,
    // without waiting for a response to our first outgoing request.
    for response in expected_responses {
        assert_eq!(receive(&mut stream), response);
    }
    expect_no_frame(&mut stream);
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"still-full")),
        Err(RpcError::Overloaded)
    );

    send(&mut stream, &reply(&first, clear_response()));
    let second = receive(&mut stream);
    assert_eq!(second.sequence, second_sequence.get());
    assert_eq!(
        second.payload,
        Some(wire::message::Payload::ClearRequest(clear(b"second")))
    );
    expect_no_frame(&mut stream);
    send(&mut stream, &reply(&second, clear_response()));
    let third = receive(&mut stream);
    assert_eq!(third.sequence, third_sequence.get());
    assert_eq!(
        third.payload,
        Some(wire::message::Payload::ClearRequest(clear(b"third")))
    );
    send(&mut stream, &reply(&third, clear_response()));
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"results-not-collected")),
        Err(RpcError::Overloaded)
    );
    let responses = rpc.incoming_responses();
    for request in [first, second, third] {
        assert_eq!(
            manager.response(&responses),
            reply(&request, clear_response())
        );
    }
    let fourth_sequence = common::submit_clear(&client, session(), clear(b"fourth")).unwrap();
    assert_eq!(fourth_sequence.get(), third_sequence.get() + 1);
    let fourth = receive(&mut stream);
    assert_eq!(fourth.sequence, fourth_sequence.get());
    send(&mut stream, &reply(&fourth, clear_response()));
    assert_eq!(
        manager.response(&responses),
        reply(&fourth, clear_response())
    );
    rpc.shutdown().unwrap();
}

#[test]
fn requests_with_generic_responses_hold_credit_until_collected() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 1,
        max_in_flight_requests: 1,
        ..manager.config()
    });
    let client = rpc.client();
    common::submit_completion(&client, session(), wire::CompletionNotif::default()).unwrap();
    let request = receive(&mut stream);
    assert_eq!(
        common::submit_write_failed(&client, session(), wire::WriteFailed::default()),
        Err(RpcError::Overloaded)
    );
    let response = reply(
        &request,
        wire::message::Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Success as i32,
            reason: String::new(),
        }),
    );
    send(&mut stream, &response);
    assert_eq!(manager.response(&rpc.incoming_responses()), response);
    let sequence =
        common::submit_write_failed(&client, session(), wire::WriteFailed::default()).unwrap();
    assert_eq!(receive(&mut stream).sequence, sequence.get());
    rpc.shutdown().unwrap();
}

#[test]
fn generic_responses_preserve_codes_reason_and_the_original_request_identity() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(manager.config());
    let client = rpc.client();
    let codes = [
        wire::GenericResponseCode::Failure as i32,
        wire::GenericResponseCode::Dropped as i32,
        999,
    ];
    for _ in codes {
        common::submit_clear(&client, session(), clear(b"generic")).unwrap();
    }
    let requests: Vec<_> = (0..codes.len()).map(|_| receive(&mut stream)).collect();
    for (request, code) in requests.iter().zip(codes) {
        let response = reply(
            request,
            wire::message::Payload::GenericResponse(wire::GenericResponse {
                code,
                reason: format!("reason {code}"),
            }),
        );
        send(&mut stream, &response);
        assert_eq!(manager.response(&rpc.incoming_responses()), response);
    }
    rpc.shutdown().unwrap();
}

#[test]
fn stale_session_submission_is_rejected_without_consuming_capacity() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 1,
        ..manager.config()
    });
    let client = rpc.client();
    assert_eq!(
        common::submit_clear(&client, RpcSessionId::new(18), clear(b"stale")),
        Err(RpcError::StaleSession {
            expected: session(),
            actual: RpcSessionId::new(18)
        })
    );
    let sequence = common::submit_clear(&client, session(), clear(b"current")).unwrap();
    assert_eq!(receive(&mut stream).sequence, sequence.get());
    rpc.shutdown().unwrap();
}

#[test]
fn local_admission_rejects_unregistered_stopped_and_oversized_submissions() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        max_frame_bytes: 128,
        incoming_response_queue_capacity: 1,
        ..manager.config()
    })
    .unwrap();
    let client = rpc.client();
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"before-start")),
        Err(RpcError::NotConnected)
    );
    rpc.start(registration()).unwrap();
    let mut stream = manager.accept();
    expect_registration(&mut stream, &registration());
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"before-registration")),
        Err(RpcError::NotConnected)
    );
    drop(stream);
    let mut stream = manager.register(&rpc, 17);
    assert!(matches!(
        common::submit_clear(&client, session(), clear(&[0; 128])),
        Err(RpcError::MessageTooLarge { maximum: 128, .. })
    ));
    let sequence = common::submit_clear(&client, session(), clear(b"fits")).unwrap();
    assert_eq!(receive(&mut stream).sequence, sequence.get());
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"full")),
        Err(RpcError::Overloaded)
    );
    rpc.shutdown().unwrap();
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"stopped")),
        Err(RpcError::Stopped)
    );
    assert_eq!(
        common::submit_completion(&client, session(), wire::CompletionNotif::default()),
        Err(RpcError::Stopped)
    );
}

#[test]
fn cloned_response_consumers_can_block_on_different_business_threads() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(manager.config());
    let queue = rpc.incoming_responses();
    let (sender, receiver) = mpsc::channel();
    let consumers: Vec<_> = (0..2)
        .map(|_| {
            let queue = queue.clone();
            let sender = sender.clone();
            thread::spawn(move || sender.send(queue.blocking_recv().unwrap().message).unwrap())
        })
        .collect();
    let client = rpc.client();
    let sequences: HashSet<_> = (0..2)
        .map(|n| {
            common::submit_clear(&client, session(), clear(&[n]))
                .unwrap()
                .get()
        })
        .collect();
    for _ in 0..2 {
        let request = receive(&mut stream);
        send(&mut stream, &reply(&request, clear_response()));
    }
    let received: HashSet<_> = (0..2)
        .map(|_| receiver.recv_timeout(TEST_TIMEOUT).unwrap().sequence)
        .collect();
    assert_eq!(received, sequences);
    for consumer in consumers {
        consumer.join().unwrap();
    }
    rpc.shutdown().unwrap();
}

#[test]
fn shutdown_wakes_a_blocked_response_consumer_and_stops_cloned_clients() {
    let manager = Manager::new();
    let (mut rpc, _stream) = manager.start(manager.config());
    let queue = rpc.incoming_responses();
    let client = rpc.client();
    let (sender, receiver) = mpsc::sync_channel(1);
    let consumer = thread::spawn(move || sender.send(queue.blocking_recv()).unwrap());
    rpc.shutdown().unwrap();
    assert!(receiver.recv_timeout(TEST_TIMEOUT).unwrap().is_none());
    consumer.join().unwrap();
    assert_eq!(
        common::submit_clear(&client, session(), clear(b"stopped")),
        Err(RpcError::Stopped)
    );
}

#[test]
fn tcp_write_backpressure_does_not_block_incoming_responses_or_shutdown() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        max_frame_bytes: 32 * 1024 * 1024,
        send_buffer_bytes: Some(1024),
        ..manager.config()
    });
    let client = rpc.client();
    let small =
        common::submit_clear(&client, session(), clear(b"answer-during-partial-write")).unwrap();
    let small_request = receive(&mut stream);
    assert_eq!(small_request.sequence, small.get());
    common::submit_clear(&client, session(), clear(&vec![0; 16 * 1024 * 1024])).unwrap();
    let mut byte = [0];
    assert_eq!(
        stream.peek(&mut byte).unwrap(),
        1,
        "large frame never started"
    );
    let response = reply(&small_request, clear_response());
    send(&mut stream, &response);
    assert_eq!(manager.response(&rpc.incoming_responses()), response);
    let (sender, receiver) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let _ = sender.send(rpc.shutdown());
    });
    receiver
        .recv_timeout(TEST_TIMEOUT)
        .expect("shutdown stalled on blocked TCP writer")
        .unwrap();
}

#[test]
fn credit_reservation_is_atomic_and_unused_credits_return_on_drop() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<nixl_store_nsclient::rpc::RequestCredit>();
    let manager = Manager::new();
    let (mut rpc, _stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 3,
        ..manager.config()
    });
    let client = rpc.client();
    let mut credits = client.reserve_credits(session(), 2).unwrap();
    assert_eq!(
        client.reserve_credits(session(), 2).unwrap_err(),
        RpcError::Overloaded
    );
    assert_eq!(
        client.reserve_credits(session(), usize::MAX).unwrap_err(),
        RpcError::Overloaded
    );
    assert!(client.reserve_credits(session(), 0).unwrap().is_empty());
    // The failed two-credit reservation did not consume the remaining slot.
    let third = client.reserve_credits(session(), 1).unwrap();
    assert_eq!(
        client.reserve_credits(session(), 1).unwrap_err(),
        RpcError::Overloaded
    );
    drop(credits.pop());
    assert_eq!(client.reserve_credits(session(), 1).unwrap().len(), 1);
    drop(credits);
    drop(third);
    assert_eq!(client.reserve_credits(session(), 3).unwrap().len(), 3);
    rpc.shutdown().unwrap();
}

#[test]
fn dequeued_response_keeps_its_credit_and_can_submit_the_next_request() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 2,
        ..manager.config()
    });
    let client = rpc.client();
    let mut credits = client.reserve_credits(session(), 2).unwrap();
    let spare = credits.pop().unwrap();
    let sequence = client
        .clear(credits.pop().unwrap(), clear(b"first"))
        .unwrap();
    let first = receive(&mut stream);
    assert_eq!(first.sequence, sequence.get());
    send(&mut stream, &reply(&first, clear_response()));
    let responses = rpc.incoming_responses();
    let mut response = common::queue_result(|| responses.try_recv());
    assert_eq!(response.message, reply(&first, clear_response()));
    assert_eq!(
        client.reserve_credits(session(), 1).unwrap_err(),
        RpcError::Overloaded
    );
    let returned = response
        .credit
        .take()
        .expect("operation response owns its credit");
    assert_eq!(returned.session_id(), session());
    drop(response);
    let next = client.clear(returned, clear(b"next")).unwrap();
    let second = receive(&mut stream);
    assert_eq!(second.sequence, next.get());
    send(&mut stream, &reply(&second, clear_response()));
    let response = common::queue_result(|| responses.try_recv());
    assert_eq!(
        client.reserve_credits(session(), 1).unwrap_err(),
        RpcError::Overloaded
    );
    drop(response);
    assert_eq!(client.reserve_credits(session(), 1).unwrap().len(), 1);
    drop(spare);
    assert_eq!(client.reserve_credits(session(), 2).unwrap().len(), 2);
    rpc.shutdown().unwrap();
}

#[test]
fn invalid_owner_and_oversized_submission_return_the_original_credit() {
    let first_manager = Manager::new();
    let (mut first_rpc, mut first_stream) = first_manager.start(RpcConfig {
        incoming_response_queue_capacity: 1,
        max_frame_bytes: 256,
        ..first_manager.config()
    });
    let second_manager = Manager::new();
    let (mut second_rpc, _second_stream) = second_manager.start(second_manager.config());
    let first = first_rpc.client();
    let second = second_rpc.client();
    let credit = first.reserve_credits(session(), 1).unwrap().pop().unwrap();
    let rejected = second.clear(credit, clear(b"foreign")).unwrap_err();
    assert_eq!(rejected.error, RpcError::InvalidCredit);
    assert_eq!(
        first.reserve_credits(session(), 1).unwrap_err(),
        RpcError::Overloaded
    );
    let rejected = first.clear(rejected.credit, clear(&[7; 512])).unwrap_err();
    assert!(matches!(
        rejected.error,
        RpcError::MessageTooLarge { maximum: 256, .. }
    ));
    assert_eq!(rejected.credit.session_id(), session());
    assert_eq!(
        first.reserve_credits(session(), 1).unwrap_err(),
        RpcError::Overloaded
    );
    let sequence = first.clear(rejected.credit, clear(b"fits")).unwrap();
    assert_eq!(receive(&mut first_stream).sequence, sequence.get());
    first_rpc.shutdown().unwrap();
    second_rpc.shutdown().unwrap();
}

#[test]
fn held_old_session_credit_is_stale_and_charged_until_dropped() {
    let manager = Manager::new();
    let (mut rpc, stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 1,
        ..manager.config()
    });
    let client = rpc.client();
    let credit = client.reserve_credits(session(), 1).unwrap().pop().unwrap();
    drop(stream);
    let mut stream = manager.register(&rpc, 18);
    let current = RpcSessionId::new(18);
    assert_eq!(
        client.reserve_credits(current, 1).unwrap_err(),
        RpcError::Overloaded
    );
    let stale = client.clear(credit, clear(b"stale")).unwrap_err();
    assert_eq!(
        stale.error,
        RpcError::StaleSession {
            expected: current,
            actual: session()
        }
    );
    assert_eq!(stale.credit.session_id(), session());
    drop(stale.credit);
    let credit = client.reserve_credits(current, 1).unwrap().pop().unwrap();
    let sequence = client.clear(credit, clear(b"fresh")).unwrap();
    assert_eq!(sequence.get(), 1);
    assert_eq!(receive(&mut stream).sequence, 1);
    rpc.shutdown().unwrap();
}

#[test]
fn shutdown_preserves_response_credit_and_returns_unused_submission_credit() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(RpcConfig {
        incoming_response_queue_capacity: 2,
        ..manager.config()
    });
    let client = rpc.client();
    let mut credits = client.reserve_credits(session(), 2).unwrap();
    let unused = credits.pop().unwrap();
    client
        .clear(credits.pop().unwrap(), clear(b"completed"))
        .unwrap();
    let request = receive(&mut stream);
    send(&mut stream, &reply(&request, clear_response()));
    // A peer request behind the reply proves it reached the response queue.
    send(
        &mut stream,
        &wire::Message {
            session_id: 17,
            sequence: 77,
            payload: Some(wire::message::Payload::ReleaseAuthorization(
                wire::ReleaseAuthorization::default(),
            )),
        },
    );
    let IncomingMessage::ReleaseAuthorization(peer_request) =
        manager.next(&rpc.incoming_requests())
    else {
        panic!("expected request following the response");
    };
    rpc.shutdown().unwrap();
    drop(peer_request);
    let response = rpc.incoming_responses().blocking_recv().unwrap();
    assert_eq!(response.message, reply(&request, clear_response()));
    assert_eq!(response.credit.as_ref().unwrap().session_id(), session());
    let stopped = client.clear(unused, clear(b"stopped")).unwrap_err();
    assert_eq!(stopped.error, RpcError::Stopped);
    assert_eq!(stopped.credit.session_id(), session());
    drop(stopped.credit);
    drop(response);
    assert!(rpc.incoming_responses().blocking_recv().is_none());
}
