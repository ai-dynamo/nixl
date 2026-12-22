// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::io::Read;
use std::sync::mpsc::TryRecvError;

use common::{Manager, active, expect_closed, receive, registration, registration_response, send};
use nixl_store_nsclient::rpc::{IncomingMessage, Rpc, RpcConfig, RpcError};
use nixl_store_types::internal::RpcSessionId;
use nixl_store_types::manager_rpc::wire;

fn clear(key: &[u8]) -> wire::ClearRequest {
    wire::ClearRequest {
        object_id: Some(wire::ObjectId {
            namespace: b"disconnect-test".to_vec(),
            key: key.to_vec(),
        }),
    }
}

fn reply(request: &wire::Message) -> wire::Message {
    wire::Message {
        session_id: request.session_id,
        sequence: request.sequence,
        payload: Some(wire::message::Payload::ClearResponse(
            wire::ClearResponse::default(),
        )),
    }
}

fn install(session: u64, sequence: u64) -> wire::Message {
    wire::Message {
        session_id: session,
        sequence,
        payload: Some(wire::message::Payload::InstallReadFence(
            wire::InstallReadFence::default(),
        )),
    }
}

#[test]
fn a_response_without_an_in_flight_request_closes_and_reconnects() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(manager.config());
    let responses = rpc.incoming_responses();
    let unsolicited = wire::Message {
        session_id: 17,
        sequence: 91,
        payload: Some(wire::message::Payload::ClearResponse(
            wire::ClearResponse::default(),
        )),
    };
    send(&mut stream, &unsolicited);
    expect_closed(&mut stream);
    let mut stream = manager.accept_registration();
    assert_eq!(
        responses.try_recv().map(|response| response.message),
        Err(TryRecvError::Empty)
    );
    manager.finish_registration(&rpc, &mut stream, 18);
    assert_eq!(
        responses.try_recv().map(|response| response.message),
        Err(TryRecvError::Empty)
    );

    let sequence =
        common::submit_clear(&rpc.client(), RpcSessionId::new(18), clear(b"fresh")).unwrap();
    let request = receive(&mut stream);
    assert_eq!((request.session_id, request.sequence), (18, sequence.get()));
    assert_eq!(sequence.get(), 1);
    send(&mut stream, &reply(&request));
    assert_eq!(manager.next_response(&responses), reply(&request));
    rpc.shutdown().unwrap();
}

#[test]
fn invalid_responses_close_without_displacing_completed_responses() {
    for invalid in ["unknown", "duplicate", "wrong kind", "generic success"] {
        let manager = Manager::new();
        let (mut rpc, mut stream) = manager.start(RpcConfig {
            incoming_response_queue_capacity: 3,
            max_in_flight_requests: 3,
            ..manager.config()
        });
        let client = rpc.client();
        let responses = rpc.incoming_responses();
        for key in [b"first", b"other", b"third"] {
            common::submit_clear(&client, RpcSessionId::new(17), clear(key)).unwrap();
        }
        let first = receive(&mut stream);
        let second = receive(&mut stream);
        let _third = receive(&mut stream);
        let completed = reply(&first);
        send(&mut stream, &completed);

        let mut bad = reply(&second);
        match invalid {
            "unknown" => bad.sequence = 999,
            "duplicate" => bad.sequence = first.sequence,
            "wrong kind" => {
                bad.payload = Some(wire::message::Payload::SizeQueryResponse(
                    wire::SizeQueryResponse::default(),
                ));
            }
            "generic success" => {
                bad.payload = Some(wire::message::Payload::GenericResponse(
                    wire::GenericResponse {
                        code: wire::GenericResponseCode::Success as i32,
                        reason: String::new(),
                    },
                ));
            }
            _ => unreachable!(),
        }
        send(&mut stream, &bad);
        expect_closed(&mut stream);
        assert_eq!(manager.next_response(&responses), completed, "{invalid}");
        assert_eq!(
            responses.try_recv().map(|response| response.message),
            Err(TryRecvError::Empty),
            "{invalid}"
        );

        // Fresh registration discards the old outstanding identities and credit.
        let mut stream = manager.register(&rpc, 18);
        for index in 1..=3 {
            let sequence =
                common::submit_clear(&client, RpcSessionId::new(18), clear(b"fresh")).unwrap();
            assert_eq!(sequence.get(), index);
        }
        let fresh: Vec<_> = (0..3).map(|_| receive(&mut stream)).collect();
        for request in fresh.iter().rev() {
            send(&mut stream, &reply(request));
        }
        for request in fresh.iter().rev() {
            assert_eq!(manager.next_response(&responses), reply(request));
        }
        rpc.shutdown().unwrap();
    }
}

#[test]
fn dropping_a_stale_responder_does_not_send_dropped_on_the_new_session() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    send(&mut stream, &install(17, 91));
    let IncomingMessage::InstallReadFence(held) = manager.next(&incoming) else {
        panic!("expected InstallReadFence");
    };
    drop(stream);
    let mut stream = manager.register(&rpc, 18);
    assert!(!held.responder.is_valid());
    drop(held);

    let sequence =
        common::submit_clear(&rpc.client(), RpcSessionId::new(18), clear(b"fresh")).unwrap();
    // A mistaken DROPPED would precede this request in the outgoing FIFO.
    let request = receive(&mut stream);
    assert_eq!((request.session_id, request.sequence), (18, sequence.get()));
    assert_eq!(
        request.payload,
        Some(wire::message::Payload::ClearRequest(clear(b"fresh")))
    );
    send(&mut stream, &reply(&request));
    assert_eq!(
        manager.next_response(&rpc.incoming_responses()),
        reply(&request)
    );
    rpc.shutdown().unwrap();
}

#[test]
fn completed_responses_remain_drainable_after_explicit_shutdown() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    common::submit_clear(&rpc.client(), RpcSessionId::new(17), clear(b"completed")).unwrap();
    let request = receive(&mut stream);
    send(&mut stream, &reply(&request));
    // Dispatch of the next frame proves the preceding response is queued.
    send(&mut stream, &install(17, 91));
    let held = manager.next(&incoming);
    let responses = rpc.incoming_responses();
    rpc.shutdown().unwrap();
    expect_closed(&mut stream);
    assert_eq!(
        responses
            .try_recv()
            .map(|response| response.message)
            .unwrap(),
        reply(&request)
    );
    assert_eq!(
        responses.try_recv().map(|response| response.message),
        Err(TryRecvError::Disconnected)
    );
    drop(held);
}

#[test]
fn reconnect_announces_new_session_without_replaying_or_producing_local_results() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(manager.config());
    let responses = rpc.incoming_responses();
    let client = rpc.client();
    common::submit_clear(&client, RpcSessionId::new(17), clear(b"unanswered")).unwrap();
    assert_eq!(receive(&mut stream).sequence, 1);
    drop(stream);
    let mut stream = manager.accept_registration();
    assert!(matches!(
        responses.try_recv().map(|response| response.message),
        Err(TryRecvError::Empty)
    ));
    // Business logic learns connection loss through the next Registered result.
    // Until then, bounded work using its last session may still be admitted.
    let offline = common::submit_clear(&client, RpcSessionId::new(17), clear(b"offline")).unwrap();
    assert_eq!(offline.get(), 2);
    manager.finish_registration(&rpc, &mut stream, 18);
    assert!(matches!(
        responses.try_recv().map(|response| response.message),
        Err(TryRecvError::Empty)
    ));
    assert_eq!(
        common::submit_clear(&client, RpcSessionId::new(17), clear(b"stale")),
        Err(RpcError::StaleSession {
            expected: RpcSessionId::new(18),
            actual: RpcSessionId::new(17)
        })
    );

    let sequence = common::submit_clear(&client, RpcSessionId::new(18), clear(b"fresh")).unwrap();
    let fresh = receive(&mut stream);
    assert_eq!((fresh.session_id, fresh.sequence), (18, 1));
    assert_eq!(sequence.get(), fresh.sequence);
    assert_eq!(
        fresh.payload,
        Some(wire::message::Payload::ClearRequest(clear(b"fresh")))
    );
    send(&mut stream, &reply(&fresh));
    assert_eq!(manager.next_response(&responses), reply(&fresh));
    rpc.shutdown().unwrap();
}

#[test]
fn reconnect_does_not_replay_a_local_start_put() {
    let manager = Manager::new();
    let (mut rpc, mut stream) = manager.start(manager.config());
    let client = rpc.client();
    let submit = |session, allocation_serial| {
        let credit = client
            .reserve_credits(RpcSessionId::new(session), 1)
            .unwrap()
            .pop()
            .unwrap();
        client
            .start_put(
                credit,
                wire::StartPutRequest {
                    object_id: clear(b"local-replay").object_id,
                    request_kind: wire::PutRequestKind::Put as i32,
                    value_length: 32,
                    local_proposal: Some(Box::new(wire::SlotBufferRef {
                        slot_ref: Some(wire::SlotRef {
                            peer_id: 11,
                            pool_epoch: 1,
                            allocation_serial,
                            segment_id: Some(wire::SegmentId {
                                id: 1,
                                allocation_authority: wire::AllocationAuthority::Nsclient as i32,
                            }),
                        }),
                        offset: 0,
                        length: 64,
                    })),
                    ..Default::default()
                },
            )
            .unwrap()
    };
    assert_eq!(submit(17, 41).get(), 1);
    assert_eq!(submit(17, 42).get(), 2);
    let receive_proposal = |stream: &mut std::net::TcpStream| {
        let request = receive(stream);
        let Some(wire::message::Payload::StartPutRequest(put)) = request.payload else {
            panic!("expected a Local StartPut");
        };
        (
            request.session_id,
            request.sequence,
            put.local_proposal
                .unwrap()
                .slot_ref
                .unwrap()
                .allocation_serial,
        )
    };
    assert_eq!(receive_proposal(&mut stream), (17, 1, 41));
    assert_eq!(receive_proposal(&mut stream), (17, 2, 42));

    // Both admissions were sent but went unanswered. No old serial may be
    // submitted to the replacement session ahead of the fresh request.
    drop(stream);
    let mut stream = manager.accept_registration();
    manager.finish_registration(&rpc, &mut stream, 18);
    assert_eq!(submit(18, 43).get(), 1);
    assert_eq!(receive_proposal(&mut stream), (18, 1, 43));
    rpc.shutdown().unwrap();
}

#[test]
fn a_partial_request_is_discarded_instead_of_restarted_on_the_next_connection() {
    let manager = Manager::new();
    let config = RpcConfig {
        max_frame_bytes: 32 * 1024 * 1024,
        incoming_response_queue_capacity: 1,
        ..manager.config()
    };
    let (mut rpc, mut stream) = manager.start(config);
    let client = rpc.client();
    common::submit_clear(
        &client,
        RpcSessionId::new(17),
        clear(&vec![7; 16 * 1024 * 1024]),
    )
    .unwrap();
    let mut prefix = [0; 4];
    stream.read_exact(&mut prefix).unwrap();
    assert!(u32::from_be_bytes(prefix) > 16 * 1024 * 1024);
    stream.read_exact(&mut [0]).unwrap();
    drop(stream);

    let mut stream = manager.register(&rpc, 18);
    common::submit_clear(&client, RpcSessionId::new(18), clear(b"fresh")).unwrap();
    let fresh = receive(&mut stream);
    assert_eq!((fresh.session_id, fresh.sequence), (18, 1));
    assert_eq!(
        fresh.payload,
        Some(wire::message::Payload::ClearRequest(clear(b"fresh")))
    );
    send(&mut stream, &reply(&fresh));
    assert_eq!(
        manager.next_response(&rpc.incoming_responses()),
        reply(&fresh)
    );
    rpc.shutdown().unwrap();
}

#[test]
fn new_session_invalidates_held_responders_and_purges_queued_requests_without_dropped_replies() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    send(&mut stream, &install(17, 1));
    let IncomingMessage::InstallReadFence(held) = manager.next(&incoming) else {
        panic!("expected InstallReadFence");
    };
    send(&mut stream, &install(17, 2));
    manager.barrier(&rpc, &mut stream);
    drop(stream);
    let mut stream = manager.register(&rpc, 18);
    assert!(!held.responder.is_valid());
    assert_eq!(
        held.responder.respond(wire::ReadFenceInstalled::default()),
        Err(RpcError::StaleSession {
            expected: RpcSessionId::new(18),
            actual: RpcSessionId::new(17)
        })
    );
    assert!(matches!(incoming.try_recv(), Err(TryRecvError::Empty)));

    send(&mut stream, &install(18, 3));
    let IncomingMessage::InstallReadFence(fresh) = manager.next(&incoming) else {
        panic!("expected fresh InstallReadFence");
    };
    fresh
        .responder
        .respond(wire::ReadFenceInstalled::default())
        .unwrap();
    let response = receive(&mut stream);
    assert_eq!((response.session_id, response.sequence), (18, 3));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::ReadFenceInstalled(_))
    ));
    rpc.shutdown().unwrap();
}

#[test]
fn new_registration_preserves_completed_results_and_their_credit() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(RpcConfig {
        incoming_response_queue_capacity: 1,
        ..manager.config()
    });
    let client = rpc.client();
    common::submit_clear(&client, RpcSessionId::new(17), clear(b"completed")).unwrap();
    let request = receive(&mut stream);
    send(&mut stream, &reply(&request));
    // Dispatching the later request proves the completed response is queued.
    send(&mut stream, &install(17, 91));
    let held = manager.next(&incoming);
    drop(stream);

    let mut states = rpc.subscribe_connection_state();
    let mut stream = manager.accept_registration();
    send(&mut stream, &registration_response(18));
    manager.wait_for(&mut states, active(11, 18));
    // Registration has its own slot; the old operation still owns the only credit.
    assert_eq!(
        common::submit_clear(&client, RpcSessionId::new(18), clear(b"full")),
        Err(RpcError::Overloaded)
    );
    let responses = rpc.incoming_responses();
    assert_eq!(
        responses
            .try_recv()
            .map(|response| response.message)
            .unwrap(),
        reply(&request)
    );
    let sequence = common::submit_clear(&client, RpcSessionId::new(18), clear(b"fresh")).unwrap();
    assert_eq!(
        responses
            .try_recv()
            .map(|response| response.message)
            .unwrap(),
        registration_response(18)
    );
    let fresh = receive(&mut stream);
    assert_eq!((fresh.session_id, fresh.sequence), (18, sequence.get()));
    send(&mut stream, &reply(&fresh));
    assert_eq!(manager.next_response(&responses), reply(&fresh));
    drop(held);
    rpc.shutdown().unwrap();
}

#[test]
fn only_the_latest_uncollected_registration_notification_is_retained() {
    let manager = Manager::new();
    let mut rpc = Rpc::new(RpcConfig {
        incoming_response_queue_capacity: 1,
        ..manager.config()
    })
    .unwrap();
    let mut states = rpc.subscribe_connection_state();
    rpc.start(registration()).unwrap();
    for session in 17..=20 {
        let mut stream = manager.accept_registration();
        send(&mut stream, &registration_response(session));
        manager.wait_for(&mut states, active(11, session));
        // Leave each notification uncollected while replacing its TCP connection.
        drop(stream);
    }
    let responses = rpc.incoming_responses();
    assert_eq!(
        responses
            .try_recv()
            .map(|response| response.message)
            .unwrap(),
        registration_response(20)
    );
    assert_eq!(
        responses.try_recv().map(|response| response.message),
        Err(TryRecvError::Empty)
    );
    rpc.shutdown().unwrap();
}

#[test]
fn business_disconnect_is_session_checked_and_reconnects() {
    let manager = Manager::new();
    let (mut rpc, incoming, mut stream) = manager.start_incoming(manager.config());
    let client = rpc.client();
    assert_eq!(
        client.disconnect(RpcSessionId::new(99)),
        Err(RpcError::StaleSession {
            expected: RpcSessionId::new(17),
            actual: RpcSessionId::new(99),
        })
    );
    manager.barrier(&rpc, &mut stream);
    send(&mut stream, &install(17, 91));
    let IncomingMessage::InstallReadFence(held) = manager.next(&incoming) else {
        panic!("expected InstallReadFence");
    };
    client.disconnect(RpcSessionId::new(17)).unwrap();
    assert!(!held.responder.is_valid());
    assert_eq!(
        held.responder.respond(wire::ReadFenceInstalled::default()),
        Err(RpcError::NotConnected)
    );
    expect_closed(&mut stream);

    let mut stream = manager.register(&rpc, 18);
    assert_eq!(
        client.disconnect(RpcSessionId::new(17)),
        Err(RpcError::StaleSession {
            expected: RpcSessionId::new(18),
            actual: RpcSessionId::new(17),
        })
    );
    manager.barrier(&rpc, &mut stream);
    rpc.shutdown().unwrap();
    assert_eq!(
        client.disconnect(RpcSessionId::new(18)),
        Err(RpcError::Stopped)
    );
}

#[test]
fn same_session_reconnect_is_rejected_until_a_new_session_is_registered() {
    let manager = Manager::new();
    let (mut rpc, stream) = manager.start(manager.config());
    drop(stream);
    let mut stream = manager.accept_registration();
    send(&mut stream, &registration_response(17));
    expect_closed(&mut stream);
    assert!(matches!(
        rpc.incoming_responses()
            .try_recv()
            .map(|response| response.message),
        Err(TryRecvError::Empty)
    ));
    let mut stream = manager.register(&rpc, 18);
    common::submit_clear(&rpc.client(), RpcSessionId::new(18), clear(b"fresh")).unwrap();
    assert_eq!(receive(&mut stream).session_id, 18);
    rpc.shutdown().unwrap();
}

#[test]
fn reconnect_releases_old_flow_control_capacity() {
    let manager = Manager::new();
    let config = RpcConfig {
        incoming_response_queue_capacity: 1,
        max_in_flight_requests: 1,
        ..manager.config()
    };
    let (mut rpc, mut stream) = manager.start(config);
    let client = rpc.client();
    common::submit_clear(&client, RpcSessionId::new(17), clear(b"unanswered")).unwrap();
    receive(&mut stream);
    assert!(matches!(
        common::submit_clear(&client, RpcSessionId::new(17), clear(b"overloaded")),
        Err(RpcError::Overloaded)
    ));
    drop(stream);
    let mut stream = manager.register(&rpc, 18);
    common::submit_clear(&client, RpcSessionId::new(18), clear(b"fresh")).unwrap();
    let fresh = receive(&mut stream);
    assert_eq!((fresh.session_id, fresh.sequence), (18, 1));
    rpc.shutdown().unwrap();
}
