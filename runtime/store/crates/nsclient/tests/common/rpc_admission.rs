// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn queued_completions_split_at_record_and_frame_limits() {
    let record = wire::CompletionRecord {
        peer_id: 11,
        acquire_seq_num: 1,
    };
    let session_id = RpcSessionId::new(17);
    let exact = wire::Message {
        session_id: session_id.get(),
        sequence: 1,
        payload: Some(wire::message::Payload::Completion(wire::CompletionNotif {
            completions: vec![record; 2],
        })),
    }
    .encoded_len();
    for (maximum, expected_records) in [(exact, 2), (4096, MAX_COMPLETION_RECORDS)] {
        let rpc = Rpc::new(RpcConfig::new("127.0.0.1:50333".parse().unwrap())).unwrap();
        rpc.shared
            .lock()
            .install_session(Arc::new(Session { id: session_id }), maximum);
        let client = rpc.client();
        let mut previous = None;
        for (index, credit) in client
            .reserve_credits(session_id, expected_records + 1)
            .unwrap()
            .into_iter()
            .enumerate()
        {
            let item = wire::CompletionRecord {
                acquire_seq_num: index as u64 + 1,
                ..record
            };
            let submitted = client
                .queue_completion_record(credit, item, previous)
                .unwrap();
            if index == 0 || index == expected_records {
                let CompletionSubmission::Queued(sequence) = submitted else {
                    panic!("expected a new frame at record {index}");
                };
                previous = Some(sequence);
            } else {
                assert!(matches!(
                    submitted,
                    CompletionSubmission::Appended { sequence, .. } if Some(sequence) == previous
                ));
            }
        }
        let state = rpc.shared.lock();
        assert_eq!(state.outgoing.len(), 2);
        for (frame, length) in state.outgoing.iter().zip([expected_records, 1]) {
            assert_eq!(frame.payload_bytes, frame.message.encoded_len());
            assert!(frame.payload_bytes <= maximum);
            let Some(wire::message::Payload::Completion(batch)) = frame.message.payload.as_ref()
            else {
                panic!("expected a completion request");
            };
            assert_eq!(batch.completions.len(), length);
        }
    }
}

#[test]
fn an_unencodable_fallback_response_requests_disconnect() {
    // Such a small frame limit cannot fit registration's client_id. Exercise
    // the responder fallback directly, without starting a TCP connection.
    for abandoned in [true, false] {
        let rpc = Rpc::new(RpcConfig {
            max_frame_bytes: 16,
            ..RpcConfig::new("127.0.0.1:50333".parse().unwrap())
        })
        .unwrap();
        let session = Arc::new(Session {
            id: RpcSessionId::new(17),
        });
        rpc.shared
            .lock()
            .install_session(session.clone(), rpc.config().max_frame_bytes);
        let message = wire::Message {
            session_id: session.id.get(),
            sequence: u64::MAX,
            payload: Some(wire::message::Payload::InstallReadFence(
                wire::InstallReadFence::default(),
            )),
        };
        assert_eq!(message.encoded_len(), 16);
        receive_request(
            &rpc.shared,
            &session,
            message,
            RequestKind::InstallReadFence,
            None,
        )
        .unwrap();
        let IncomingMessage::InstallReadFence(request) =
            rpc.incoming_requests().try_recv().unwrap()
        else {
            panic!("expected read-fence request");
        };
        if abandoned {
            drop(request);
        } else {
            assert!(matches!(
                request.responder.respond(wire::ReadFenceInstalled {
                    object_id: Some(wire::ObjectId {
                        namespace: Vec::new(),
                        key: vec![7; 64],
                    }),
                    ..Default::default()
                }),
                Err(RpcError::MessageTooLarge { maximum: 16, .. })
            ));
        }
        let state = rpc.shared.lock();
        assert!(matches!(
            state.disconnect_reason,
            Some(DisconnectReason::UnsendableResponse)
        ));
        assert!(state.outgoing.is_empty());
    }
}

#[test]
fn disconnect_prevents_admission_of_already_received_requests_and_responses() {
    let rpc = Rpc::new(RpcConfig::new("127.0.0.1:50333".parse().unwrap())).unwrap();
    let session = Arc::new(Session {
        id: RpcSessionId::new(17),
    });
    {
        let mut state = rpc.shared.lock();
        state.install_session(session.clone(), rpc.config().max_frame_bytes);
        state
            .in_flight_requests
            .insert(1, sent(&rpc, &session, RequestKind::Clear));
        state.disconnect_reason = Some(DisconnectReason::BusinessLogic);
    }

    // The frame can be complete before business logic requests a disconnect.
    // Queue admission must check closing state under the same mutex as enqueue.
    let request = wire::Message {
        session_id: session.id.get(),
        sequence: 91,
        payload: Some(wire::message::Payload::InstallReadFence(
            wire::InstallReadFence::default(),
        )),
    };
    assert!(matches!(
        receive_request(
            &rpc.shared,
            &session,
            request,
            RequestKind::InstallReadFence,
            None,
        ),
        Err(ConnectionError::DisconnectRequested)
    ));
    let response = wire::Message {
        session_id: session.id.get(),
        sequence: 1,
        payload: Some(wire::message::Payload::ClearResponse(
            wire::ClearResponse::default(),
        )),
    };
    assert!(matches!(
        receive_response(&rpc.shared, response, None),
        Err(ConnectionError::DisconnectRequested)
    ));

    let state = rpc.shared.lock();
    assert!(state.incoming_requests.is_empty());
    assert!(state.incoming_responses.is_empty());
    assert!(state.outgoing.is_empty());
    assert_eq!(state.in_flight_requests.len(), 1);
    assert_eq!(state.queued_responses, 0);
}

#[test]
fn inline_disconnect_takes_precedence_over_an_invalid_buffered_frame() {
    use std::io::Read as _;

    struct Handler {
        client: RpcClient,
        disconnect: bool,
    }

    impl InboundHandler for Handler {
        fn request(&self, message: IncomingMessage) {
            let IncomingMessage::InstallReadFence(request) = message else {
                panic!("expected read-fence request");
            };
            if self.disconnect {
                self.client
                    .disconnect(request.request_id.session_id())
                    .unwrap();
            } else {
                request
                    .responder
                    .respond(wire::ReadFenceInstalled::default())
                    .unwrap();
            }
        }

        fn response(&self, _: IncomingResponse) {
            unreachable!()
        }

        fn stopped(&self) {}
    }

    let session = Arc::new(Session {
        id: RpcSessionId::new(17),
    });
    let request = wire::Message {
        session_id: session.id.get(),
        sequence: 91,
        payload: Some(wire::message::Payload::InstallReadFence(
            wire::InstallReadFence::default(),
        )),
    };
    let length = u32::try_from(request.encoded_len()).unwrap();
    let mut bytes = length.to_be_bytes().to_vec();
    request.encode(&mut bytes).unwrap();
    // The second frame contains a truncated protobuf varint.
    bytes.extend_from_slice(&[0, 0, 0, 1, 0x80]);

    for disconnect in [false, true] {
        let rpc = Rpc::new(RpcConfig {
            receive_batch_frames: 2,
            ..RpcConfig::new("127.0.0.1:50333".parse().unwrap())
        })
        .unwrap();
        let config = rpc.config();
        rpc.shared
            .lock()
            .install_session(session.clone(), config.max_frame_bytes);
        let handler = Handler {
            client: rpc.client(),
            disconnect,
        };
        let mut reader = FrameReader::new(config.max_frame_bytes).unwrap();
        reader.enable_read_ahead(config.read_ahead_bytes).unwrap();
        let mut input = bytes.as_slice();
        let ReadProgress::Message(first) = reader.read_with(|buffer| input.read(buffer)).unwrap()
        else {
            panic!("expected the first frame");
        };
        assert!(input.is_empty());

        let result = receive_turn(
            Ok(first),
            &mut reader,
            &rpc.shared,
            &session,
            Some(&handler),
        );
        if disconnect {
            assert!(matches!(result, Err(ConnectionError::DisconnectRequested)));
        } else {
            assert!(matches!(
                result,
                Err(ConnectionError::Frame(FrameError::Decode(_)))
            ));
        }
    }
}

#[test]
fn invalid_response_does_not_consume_in_flight_credit() {
    let rpc = Rpc::new(RpcConfig::new("127.0.0.1:50333".parse().unwrap())).unwrap();
    let session = Arc::new(Session {
        id: RpcSessionId::new(17),
    });
    {
        let mut state = rpc.shared.lock();
        state
            .in_flight_requests
            .insert(1, sent(&rpc, &session, RequestKind::Clear));
        state
            .in_flight_requests
            .insert(2, sent(&rpc, &session, RequestKind::SizeQuery));
    }
    for (sequence, payload) in [
        (
            91,
            wire::message::Payload::ClearResponse(wire::ClearResponse::default()),
        ),
        (
            2,
            wire::message::Payload::ClearResponse(wire::ClearResponse::default()),
        ),
        (
            1,
            wire::message::Payload::GenericResponse(wire::GenericResponse {
                code: wire::GenericResponseCode::Success as i32,
                reason: String::new(),
            }),
        ),
    ] {
        assert!(matches!(
            receive_response(
                &rpc.shared,
                wire::Message {
                    session_id: 17,
                    sequence,
                    payload: Some(payload),
                },
                None,
            ),
            Err(ConnectionError::State(_))
        ));
        let state = rpc.shared.lock();
        assert_eq!(state.in_flight_requests.len(), 2);
        assert_eq!(
            state.in_flight_requests.get(&1).map(|sent| sent.kind),
            Some(RequestKind::Clear)
        );
        assert_eq!(
            state.in_flight_requests.get(&2).map(|sent| sent.kind),
            Some(RequestKind::SizeQuery)
        );
        assert_eq!(state.queued_responses, 0);
        assert!(state.incoming_responses.is_empty());
    }
}

fn sent(rpc: &Rpc, session: &Arc<Session>, kind: RequestKind) -> SentRequest {
    let credit = rpc
        .shared
        .credit_pool
        .reserve_with(0, 1, |permit| RequestCredit {
            session: session.clone(),
            permit,
        })
        .unwrap()
        .pop()
        .unwrap();
    SentRequest { kind, credit }
}

#[test]
fn unexpected_outgoing_overflow_closes_and_returns_the_reserved_credit() {
    let mut rpc = Rpc::new(RpcConfig {
        incoming_response_queue_capacity: 1,
        incoming_request_queue_capacity: 1,
        ..RpcConfig::new("127.0.0.1:50333".parse().unwrap())
    })
    .unwrap();
    let session = Arc::new(Session {
        id: RpcSessionId::new(17),
    });
    rpc.shared
        .lock()
        .install_session(session.clone(), rpc.config().max_frame_bytes);
    let client = rpc.client();
    let credit = client
        .reserve_credits(session.id, 1)
        .unwrap()
        .pop()
        .unwrap();
    // Two peer replies exceed the advertised one-request window. Inject the
    // invalid state to check the defensive bound independently of admission.
    for sequence in [91, 92] {
        let message = wire::Message {
            session_id: 17,
            sequence,
            payload: Some(wire::message::Payload::ReadFenceInstalled(
                wire::ReadFenceInstalled::default(),
            )),
        };
        rpc.shared.lock().outgoing.push_back(OutgoingMessage {
            payload_bytes: message.encoded_len(),
            message,
            credit: None,
        });
    }
    let rejected = client
        .clear(credit, wire::ClearRequest::default())
        .unwrap_err();
    assert_eq!(rejected.error, RpcError::NotConnected);
    assert_eq!(rpc.shared.credit_pool.used(), 1);
    {
        let state = rpc.shared.lock();
        assert_eq!(state.outgoing.len(), 2);
        assert!(matches!(
            state.disconnect_reason,
            Some(DisconnectReason::OutgoingOverflow)
        ));
    }
    rpc.shutdown().unwrap();
    assert_eq!(rpc.shared.credit_pool.used(), 1);
    drop(rejected.credit);
    assert_eq!(rpc.shared.credit_pool.used(), 0);
}

#[test]
fn all_reserved_requests_and_peer_replies_fit_in_either_admission_order() {
    for replies_first in [false, true] {
        let mut rpc = Rpc::new(RpcConfig {
            incoming_response_queue_capacity: 3,
            incoming_request_queue_capacity: 2,
            ..RpcConfig::new("127.0.0.1:50333".parse().unwrap())
        })
        .unwrap();
        let session = Arc::new(Session {
            id: RpcSessionId::new(17),
        });
        rpc.shared
            .lock()
            .install_session(session.clone(), rpc.config().max_frame_bytes);
        let client = rpc.client();
        let credits = client.reserve_credits(session.id, 3).unwrap();
        let queue_replies = || {
            for sequence in [91, 92] {
                let id = RequestId::try_new(session.id, RequestSeq::new(sequence)).unwrap();
                rpc.shared
                    .respond(
                        &session,
                        id,
                        RequestKind::InstallReadFence,
                        wire::message::Payload::ReadFenceInstalled(
                            wire::ReadFenceInstalled::default(),
                        ),
                    )
                    .unwrap();
            }
        };
        if replies_first {
            queue_replies();
        }
        for credit in credits {
            client.clear(credit, wire::ClearRequest::default()).unwrap();
        }
        if !replies_first {
            queue_replies();
        }
        assert_eq!(rpc.shared.lock().outgoing.len(), 5);
        assert!(rpc.shared.lock().disconnect_reason.is_none());
        assert_eq!(rpc.shared.credit_pool.used(), 3);
        assert_eq!(
            client.reserve_credits(session.id, 1).unwrap_err(),
            RpcError::Overloaded
        );
        rpc.shutdown().unwrap();
        assert_eq!(rpc.shared.credit_pool.used(), 0);
    }
}

#[test]
fn inline_start_disconnects_existing_and_new_queue_receivers() {
    struct Handler;
    impl InboundHandler for Handler {
        fn request(&self, _: IncomingMessage) {
            unreachable!()
        }
        fn response(&self, _: IncomingResponse) {
            unreachable!()
        }
        fn stopped(&self) {}
    }

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut rpc = Rpc::new(RpcConfig::new(listener.local_addr().unwrap())).unwrap();
    let requests = rpc.incoming_requests();
    let responses = rpc.incoming_responses();
    let (done, completed) = std::sync::mpsc::channel();
    let request_done = done.clone();
    let request_waiter =
        thread::spawn(move || request_done.send(requests.blocking_recv().is_none()));
    let response_waiter = thread::spawn(move || done.send(responses.blocking_recv().is_none()));

    rpc.start_with_handler(
        wire::RegisterRequest {
            protocol_version: u32::from(PROTOCOL_VERSION.get()),
            ..Default::default()
        },
        Some(Arc::new(Handler)),
    )
    .unwrap();
    for _ in 0..2 {
        assert!(
            completed
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
        );
    }
    assert!(matches!(
        rpc.incoming_requests().try_recv(),
        Err(TryRecvError::Disconnected)
    ));
    assert!(matches!(
        rpc.incoming_responses().try_recv(),
        Err(TryRecvError::Disconnected)
    ));
    request_waiter.join().unwrap().unwrap();
    response_waiter.join().unwrap().unwrap();
    rpc.shutdown().unwrap();
}
