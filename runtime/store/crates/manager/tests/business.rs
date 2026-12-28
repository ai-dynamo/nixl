// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/tcp_rpc.rs"]
mod common;

use std::io;
use std::net::{TcpListener, TcpStream};

use common::{TEST_TIMEOUT, expect_closed, receive, registration, send};
use nixl_store_manager::business::{Manager, ManagerConfig, PlacementPolicy};
use nixl_store_manager::rpc::tcp::RpcConfig;
use nixl_store_types::internal::IdentifierLimits;
use nixl_store_types::manager_rpc::wire;

fn start() -> Manager {
    start_with_config(ManagerConfig::default())
}

fn start_with_config(config: ManagerConfig) -> Manager {
    Manager::start(
        RpcConfig {
            incoming_request_queue_count: 3,
            ..RpcConfig::new("127.0.0.1:0".parse().unwrap())
        },
        config,
    )
    .unwrap()
}

fn global_registration() -> wire::Message {
    let mut message = registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.segments = vec![wire::SegmentInfo {
        segment_id: 1,
        region_id: 2,
        pool_epoch: 1,
        memory_type: wire::MemoryType::CpuDram as i32,
        allocation_authority: wire::AllocationAuthority::Manager as i32,
        allocation_constraints: Some(wire::AllocationConstraints {
            minimum_object_size_bytes: 1,
            maximum_object_size_bytes: 64,
            // One 64-byte slot.
            alignment_bytes: 64,
        }),
        total_capacity_bytes: 64,
        transport_metadata: vec![2, 3],
        base_address: 0x1000,
        device_id: 0,
        remote_agent: "business-test".into(),
        capacity_report: None,
    }];
    message
}

struct Peer {
    stream: TcpStream,
    binding: wire::Registered,
    next: u64,
}

impl Peer {
    fn register(manager: &Manager, message: wire::Message) -> Self {
        let mut stream = connect(manager);
        send(&mut stream, &message);
        let response = receive(&mut stream);
        let Some(wire::message::Payload::RegisterResponse(response)) = response.payload else {
            panic!("expected RegisterResponse");
        };
        let Some(wire::register_response::Outcome::Registered(binding)) = response.outcome else {
            panic!("expected registration success");
        };
        Self {
            stream,
            binding,
            next: 1,
        }
    }

    fn request(&mut self, payload: wire::message::Payload) -> wire::Message {
        let sequence = self.send_request(payload);
        let response = self.receive();
        assert_eq!(response.session_id, self.binding.session_id);
        assert_eq!(response.sequence, sequence);
        response
    }

    fn send_request(&mut self, payload: wire::message::Payload) -> u64 {
        let sequence = self.next;
        self.next += 1;
        send(
            &mut self.stream,
            &wire::Message {
                session_id: self.binding.session_id,
                sequence,
                payload: Some(payload),
            },
        );
        sequence
    }

    fn send_response(&mut self, sequence: u64, payload: wire::message::Payload) {
        send(
            &mut self.stream,
            &wire::Message {
                session_id: self.binding.session_id,
                sequence,
                payload: Some(payload),
            },
        );
    }

    fn receive(&mut self) -> wire::Message {
        receive(&mut self.stream)
    }
}

fn connect(manager: &Manager) -> TcpStream {
    let stream = TcpStream::connect_timeout(&manager.local_addr(), TEST_TIMEOUT).unwrap();
    stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
    stream.set_write_timeout(Some(TEST_TIMEOUT)).unwrap();
    stream
}

fn object(key: &[u8]) -> Option<wire::ObjectId> {
    Some(wire::ObjectId {
        namespace: b"business".to_vec(),
        key: key.to_vec(),
    })
}

fn start_put(key: &[u8]) -> wire::message::Payload {
    wire::message::Payload::StartPutRequest(wire::StartPutRequest {
        object_id: object(key),
        value_length: 16,
        request_kind: wire::PutRequestKind::Put as i32,
        ..Default::default()
    })
}

fn placement(response: wire::Message) -> wire::SlotRef {
    placement_buffer(response).slot_ref.unwrap()
}

fn placement_buffer(response: wire::Message) -> wire::SlotBufferRef {
    let Some(wire::message::Payload::StartPutResponse(response)) = response.payload else {
        panic!("expected StartPutResponse");
    };
    let Some(wire::start_put_response::Outcome::Put(put)) = response.outcome else {
        panic!("expected Put placement");
    };
    let Some(wire::put_placement::Placement::GlobalBuffer(buffer)) = put.placement else {
        panic!("expected Global buffer");
    };
    buffer
}

fn put_and_commit(peer: &mut Peer, key: &[u8], length: u64) -> wire::SlotBufferRef {
    let mutation = peer.next;
    let buffer = placement_buffer(peer.request(wire::message::Payload::StartPutRequest(
        wire::StartPutRequest {
            object_id: object(key),
            value_length: length,
            request_kind: wire::PutRequestKind::Put as i32,
            ..Default::default()
        },
    )));
    let response = peer.request(wire::message::Payload::CommitRequest(wire::CommitRequest {
        object_id: object(key),
        slot_ref: buffer.slot_ref,
        mutation_request_seq: mutation,
        base_version: None,
    }));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::CommitResponse(
            wire::CommitResponse {
                outcome: Some(wire::commit_response::Outcome::Committed(wire::Committed {
                    publish: None,
                })),
            }
        ))
    ));
    buffer
}

fn clear(peer: &mut Peer, key: &[u8]) {
    let response = peer.request(wire::message::Payload::ClearRequest(wire::ClearRequest {
        object_id: object(key),
    }));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(_)),
        }))
    ));
}

fn failure(manager: &Manager) -> String {
    let mut failure = manager.failure();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            tokio::time::timeout(TEST_TIMEOUT, failure.wait_for(|reason| reason.is_some()))
                .await
                .expect("Manager did not report failure")
                .unwrap()
                .clone()
                .unwrap()
        })
}

#[test]
fn invalid_business_limits_are_rejected_before_binding() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    for config in [
        ManagerConfig {
            object_shards: 0,
            ..ManagerConfig::default()
        },
        ManagerConfig {
            slot_shards: 0,
            ..ManagerConfig::default()
        },
        ManagerConfig {
            peer_shards: 0,
            ..ManagerConfig::default()
        },
        ManagerConfig {
            retained_generation_limit: 0,
            ..ManagerConfig::default()
        },
    ] {
        // An attempted bind would instead fail with AddrInUse.
        let Err(error) = Manager::start(RpcConfig::new(address), config) else {
            panic!("invalid business configuration was accepted");
        };
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
}

#[test]
fn configured_global_slot_limit_applies_per_peer_and_rejection_keeps_manager_running() {
    let mut manager = start_with_config(ManagerConfig {
        max_global_slots_per_peer: 1,
        ..ManagerConfig::default()
    });
    let mut stream = connect(&manager);
    let mut message = global_registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.segments[0].total_capacity_bytes = 128;
    send(&mut stream, &message);
    let response = receive(&mut stream);
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::RegisterResponse(wire::RegisterResponse {
            outcome: Some(wire::register_response::Outcome::Rejected(wire::RegisterRejected {
                code,
                ..
            })),
            ..
        })) if code == wire::RegisterRejectionCode::RegistrationFailed as i32
    ));
    expect_closed(&mut stream);
    assert!(manager.failure().borrow().is_none());

    // Both peers can advertise a one-slot segment: the budget is per peer.
    let first = Peer::register(&manager, global_registration());
    let second = Peer::register(&manager, global_registration());
    assert_ne!(first.binding.peer_id, second.binding.peer_id);
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn configured_identifier_limits_apply_to_requests_through_tcp() {
    // Exercise both small and large configured key limits.
    for maximum in [3, 5000] {
        let mut manager = start_with_config(ManagerConfig {
            identifier_limits: IdentifierLimits::new(maximum, 8),
            ..ManagerConfig::default()
        });
        let mut peer = Peer::register(&manager, global_registration());
        let oversized = vec![b'x'; maximum + 1];
        for payload in [
            start_put(&oversized),
            wire::message::Payload::SizeQueryRequest(wire::SizeQueryRequest {
                object_id: object(&oversized),
            }),
            wire::message::Payload::SizeQueryRequest(wire::SizeQueryRequest {
                object_id: Some(wire::ObjectId {
                    namespace: vec![b'n'; 9],
                    key: b"k".to_vec(),
                }),
            }),
        ] {
            assert!(matches!(
                peer.request(payload).payload,
                Some(wire::message::Payload::GenericResponse(wire::GenericResponse {
                    code,
                    ..
                })) if code == wire::GenericResponseCode::Failure as i32
            ));
        }

        let key = vec![b'k'; maximum];
        let mutation = peer.next;
        let slot = placement(peer.request(start_put(&key)));
        let response = peer.request(wire::message::Payload::CommitRequest(wire::CommitRequest {
            object_id: object(&key),
            slot_ref: Some(slot),
            mutation_request_seq: mutation,
            base_version: None,
        }));
        assert!(matches!(
            response.payload,
            Some(wire::message::Payload::CommitResponse(
                wire::CommitResponse {
                    outcome: Some(wire::commit_response::Outcome::Committed(_)),
                }
            ))
        ));
        let response = peer.request(wire::message::Payload::SizeQueryRequest(
            wire::SizeQueryRequest {
                object_id: object(&key),
            },
        ));
        assert!(matches!(
            response.payload,
            Some(wire::message::Payload::SizeQueryResponse(
                wire::SizeQueryResponse {
                    outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                        value_length: 16,
                    })),
                }
            ))
        ));
        assert!(manager.failure().borrow().is_none());
        manager.shutdown().unwrap();
    }
}

#[test]
fn configured_retention_limit_controls_upsert_admission() {
    for limit in [1, 2] {
        let mut manager = start_with_config(ManagerConfig {
            object_shards: 1,
            slot_shards: 1,
            peer_shards: 1,
            retained_generation_limit: limit,
            placement_policy: PlacementPolicy::LocalityBased,
            ..ManagerConfig::default()
        });
        let mut registration = global_registration();
        let Some(wire::message::Payload::RegisterRequest(request)) = &mut registration.payload
        else {
            unreachable!()
        };
        request.segments[0].total_capacity_bytes = 128;
        let mut peer = Peer::register(&manager, registration);
        let slot = placement(peer.request(start_put(b"value")));
        let response = peer.request(wire::message::Payload::CommitRequest(wire::CommitRequest {
            object_id: object(b"value"),
            slot_ref: Some(slot),
            mutation_request_seq: 1,
            base_version: None,
        }));
        assert!(matches!(
            response.payload,
            Some(wire::message::Payload::CommitResponse(
                wire::CommitResponse {
                    outcome: Some(wire::commit_response::Outcome::Committed(_)),
                }
            ))
        ));
        let response = peer.request(wire::message::Payload::StartPutRequest(
            wire::StartPutRequest {
                object_id: object(b"value"),
                value_length: 16,
                request_kind: wire::PutRequestKind::Upsert as i32,
                ..Default::default()
            },
        ));
        let Some(wire::message::Payload::StartPutResponse(response)) = response.payload else {
            panic!("expected StartPutResponse");
        };
        if limit == 1 {
            assert!(matches!(
                response.outcome,
                Some(wire::start_put_response::Outcome::Rejected(rejected))
                    if rejected.code == wire::StartPutRejectionCode::RetainedGenerationLimit as i32
            ));
        } else {
            let Some(wire::start_put_response::Outcome::Update(update)) = response.outcome else {
                panic!("expected Update placement");
            };
            assert_eq!(update.base_version, Some(slot));
        }
        assert!(manager.failure().borrow().is_none());
        manager.shutdown().unwrap();
    }
}

#[test]
fn global_handlers_commit_acquire_clear_complete_and_abort_through_tcp() {
    let mut manager = start();
    let mut peer = Peer::register(&manager, global_registration());
    let slot = placement(peer.request(start_put(b"value")));
    let response = peer.request(wire::message::Payload::CommitRequest(wire::CommitRequest {
        object_id: object(b"value"),
        slot_ref: Some(slot),
        mutation_request_seq: 1,
        base_version: None,
    }));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::CommitResponse(
            wire::CommitResponse {
                outcome: Some(wire::commit_response::Outcome::Committed(_)),
            }
        ))
    ));
    let response = peer.request(wire::message::Payload::StartGetRequest(
        wire::StartGetRequest {
            object_id: object(b"value"),
            acquire_seq_num: 7,
            destination_capacity: 16,
        },
    ));
    let Some(wire::message::Payload::StartGetResponse(wire::StartGetResponse {
        outcome: Some(wire::start_get_response::Outcome::Acquired(buffer)),
    })) = response.payload
    else {
        panic!("expected acquired value");
    };
    assert_eq!(buffer.slot_ref, Some(slot));
    assert_eq!(buffer.length, 16);
    let response = peer.request(wire::message::Payload::ClearRequest(wire::ClearRequest {
        object_id: object(b"value"),
    }));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(_)),
        }))
    ));
    // Clear hides the key but cannot recycle its sole slot while the reader lives.
    let response = peer.request(start_put(b"next"));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::StartPutResponse(
            wire::StartPutResponse {
                outcome: Some(wire::start_put_response::Outcome::Rejected(_)),
            }
        ))
    ));
    let response = peer.request(wire::message::Payload::Completion(wire::CompletionNotif {
        completions: vec![wire::CompletionRecord {
            peer_id: peer.binding.peer_id,
            acquire_seq_num: 7,
        }],
    }));
    assert!(
        matches!(response.payload, Some(wire::message::Payload::GenericResponse(wire::GenericResponse {
        code,
        ..
    })) if code == wire::GenericResponseCode::Success as i32)
    );
    let mutation = peer.next;
    let slot = placement(peer.request(start_put(b"next")));
    let response = peer.request(wire::message::Payload::AbortPutRequest(
        wire::AbortPutRequest {
            object_id: object(b"next"),
            slot_ref: Some(slot),
            mutation_request_seq: mutation,
        },
    ));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::AbortPutResponse(
            wire::AbortPutResponse {
                outcome: Some(wire::abort_put_response::Outcome::Aborted(_)),
            }
        ))
    ));
    placement(peer.request(start_put(b"after-abort")));
    manager.shutdown().unwrap();
    assert!(manager.failure().borrow().is_none());
}

#[test]
fn undersized_gets_do_not_need_completion_before_clear_releases_the_slot() {
    let mut manager = start();
    let mut peer = Peer::register(&manager, global_registration());
    let slot = placement(peer.request(start_put(b"value")));
    let response = peer.request(wire::message::Payload::CommitRequest(wire::CommitRequest {
        object_id: object(b"value"),
        slot_ref: Some(slot),
        mutation_request_seq: 1,
        base_version: None,
    }));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::CommitResponse(
            wire::CommitResponse {
                outcome: Some(wire::commit_response::Outcome::Committed(_)),
            }
        ))
    ));
    for destination_capacity in [0, 15] {
        let response = peer.request(wire::message::Payload::StartGetRequest(
            wire::StartGetRequest {
                object_id: object(b"value"),
                acquire_seq_num: 7,
                destination_capacity,
            },
        ));
        assert!(matches!(
            response.payload,
            Some(wire::message::Payload::StartGetResponse(
                wire::StartGetResponse {
                    outcome: Some(wire::start_get_response::Outcome::BufferTooSmall(16)),
                }
            ))
        ));
    }
    let response = peer.request(wire::message::Payload::ClearRequest(wire::ClearRequest {
        object_id: object(b"value"),
    }));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(_)),
        }))
    ));
    // No Completion was sent: rejection left the only physical slot reusable.
    placement(peer.request(start_put(b"next")));
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn registered_disconnect_stops_other_clients_and_the_listener() {
    let mut manager = start();
    let first = Peer::register(&manager, global_registration());
    let mut second = Peer::register(&manager, registration());
    drop(first);
    assert!(failure(&manager).contains("disconnected"));
    expect_closed(&mut second.stream);
    manager.shutdown().unwrap();
    assert!(TcpStream::connect(manager.local_addr()).is_err());
}

#[test]
fn invalid_registration_is_rejected_without_stopping_business() {
    let mut manager = start();
    let mut stream = connect(&manager);
    let mut invalid = global_registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut invalid.payload else {
        unreachable!()
    };
    request.segments[0]
        .allocation_constraints
        .as_mut()
        .unwrap()
        .alignment_bytes = 0;
    send(&mut stream, &invalid);
    let response = receive(&mut stream);
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::RegisterResponse(
            wire::RegisterResponse {
                outcome: Some(wire::register_response::Outcome::Rejected(_)),
                ..
            }
        ))
    ));
    expect_closed(&mut stream);
    let mut peer = Peer::register(&manager, global_registration());
    placement(peer.request(start_put(b"valid")));
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn invalid_business_requests_and_foreign_completions_are_rejected_before_processing() {
    let mut manager = start();
    let mut peer = Peer::register(&manager, registration());
    for payload in [
        wire::message::Payload::StartPutRequest(wire::StartPutRequest::default()),
        wire::message::Payload::Completion(wire::CompletionNotif {
            completions: vec![wire::CompletionRecord {
                peer_id: peer.binding.peer_id + 1,
                acquire_seq_num: 9,
            }],
        }),
    ] {
        let response = peer.request(payload);
        assert!(
            matches!(response.payload, Some(wire::message::Payload::GenericResponse(wire::GenericResponse {
            code,
            ..
        })) if code == wire::GenericResponseCode::Failure as i32)
        );
    }
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn failed_wire_acceptance_rolls_back_provisional_domain_registration() {
    let mut manager = start();
    let mut abandoned = connect(&manager);
    let mut message = global_registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    // Domain setup succeeds, but even Registered cannot fit the peer's limit.
    request.max_frame_bytes = 1;
    send(&mut abandoned, &message);
    expect_closed(&mut abandoned);
    let mut peer = Peer::register(&manager, global_registration());
    assert_eq!(peer.binding.peer_id, 2);
    let response = peer.request(wire::message::Payload::StableMetadataQueryRequest(
        wire::StableMetadataQueryRequest {
            peer_id: 1,
            segment_id: Some(wire::SegmentId {
                id: 1,
                allocation_authority: wire::AllocationAuthority::Manager as i32,
            }),
        },
    ));
    assert!(matches!(response.payload,
        Some(wire::message::Payload::StableMetadataQueryResponse(wire::StableMetadataQueryResponse {
            outcome: Some(wire::stable_metadata_query_response::Outcome::Rejected(rejected)),
        })) if rejected.code == wire::StableMetadataQueryRejectionCode::UnknownSegment as i32));
    placement(peer.request(start_put(b"live")));
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn manager_rejects_v1_registration_before_admitting_a_peer() {
    let mut manager = start();
    let mut old_peer = connect(&manager);
    let mut message = global_registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.protocol_version = 1;
    send(&mut old_peer, &message);
    // The transport rejects version mismatches before sending to the
    // business registration queue.
    expect_closed(&mut old_peer);
    let v2 = Peer::register(&manager, global_registration());
    assert_eq!(v2.binding.peer_id, 1);
    manager.shutdown().unwrap();
}

#[test]
fn an_unsendable_invalid_registration_rejection_does_not_stop_the_service() {
    let mut manager = start();
    let mut invalid = connect(&manager);
    let mut message = global_registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    // TCP/protocol validation succeeds; domain conversion and the rejection's
    // send-size check both fail before any peer becomes registered.
    request.segments[0].allocation_constraints = None;
    request.max_frame_bytes = 1;
    send(&mut invalid, &message);
    expect_closed(&mut invalid);
    assert!(manager.failure().borrow().is_none());

    let mut peer = Peer::register(&manager, global_registration());
    placement(peer.request(start_put(b"after-invalid-handshake")));
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn remote_write_failure_quarantines_before_abort_without_stopping_other_clients() {
    let mut manager = start();
    let mut owner = Peer::register(&manager, global_registration());
    // Complete activation before another client uses this peer's segment.
    owner.request(wire::message::Payload::SizeQueryRequest(
        wire::SizeQueryRequest {
            object_id: object(b"uncertain"),
        },
    ));
    let mut peer = Peer::register(&manager, registration());
    let slot = placement(peer.request(start_put(b"uncertain")));
    assert_eq!(slot.peer_id, owner.binding.peer_id);
    assert_ne!(slot.peer_id, peer.binding.peer_id);

    // Owning the destination memory does not authorize reporting its writer's failure.
    let response = owner.request(wire::message::Payload::WriteFailed(wire::WriteFailed {
        slot_ref: Some(slot),
        reason: wire::WriteFailureReason::CompletionLost as i32,
    }));
    assert!(matches!(response.payload,
        Some(wire::message::Payload::GenericResponse(wire::GenericResponse { code, .. }))
            if code == wire::GenericResponseCode::Failure as i32));

    let failure_notice = wire::Message {
        session_id: peer.binding.session_id,
        sequence: 2,
        payload: Some(wire::message::Payload::WriteFailed(wire::WriteFailed {
            slot_ref: Some(slot),
            reason: wire::WriteFailureReason::CompletionLost as i32,
        })),
    };
    // AbortPut may already be queued when the failure is handled.
    let abort = wire::Message {
        session_id: peer.binding.session_id,
        sequence: 3,
        payload: Some(wire::message::Payload::AbortPutRequest(
            wire::AbortPutRequest {
                object_id: object(b"uncertain"),
                slot_ref: Some(slot),
                mutation_request_seq: 1,
            },
        )),
    };
    use prost::Message as _;
    use std::io::Write as _;
    let mut bytes = Vec::new();
    for message in [failure_notice, abort] {
        let payload = message.encode_to_vec();
        bytes.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&payload);
    }
    peer.stream.write_all(&bytes).unwrap();
    let response = receive(&mut peer.stream);
    assert_eq!(
        (response.session_id, response.sequence),
        (peer.binding.session_id, 2)
    );
    assert!(matches!(response.payload,
        Some(wire::message::Payload::GenericResponse(wire::GenericResponse { code, .. }))
            if code == wire::GenericResponseCode::Success as i32));
    let response = receive(&mut peer.stream);
    assert_eq!(
        (response.session_id, response.sequence),
        (peer.binding.session_id, 3)
    );
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::AbortPutResponse(
            wire::AbortPutResponse {
                outcome: Some(wire::abort_put_response::Outcome::Aborted(_)),
            }
        ))
    ));

    // The mutation is gone, but its sole physical slot remains unavailable.
    // Another client's round trip also verifies that the service kept running.
    let response = owner.request(start_put(b"uncertain"));
    assert!(matches!(response.payload,
        Some(wire::message::Payload::StartPutResponse(wire::StartPutResponse {
            outcome: Some(wire::start_put_response::Outcome::Rejected(wire::StartPutRejected { code })),
        })) if code == wire::StartPutRejectionCode::InsufficientCapacity as i32));
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn invalid_write_failures_do_not_quarantine_the_pending_slot() {
    let mut manager = start();
    let mut peer = Peer::register(&manager, global_registration());
    let mutation = peer.next;
    let slot = placement(peer.request(start_put(b"valid-writer")));
    for (reference, reason) in [
        (
            Some(wire::SlotRef {
                pool_epoch: slot.pool_epoch + 1,
                ..slot
            }),
            wire::WriteFailureReason::BackendFailure as i32,
        ),
        (
            Some(wire::SlotRef {
                allocation_serial: slot.allocation_serial + 1,
                ..slot
            }),
            wire::WriteFailureReason::BackendFailure as i32,
        ),
        (Some(slot), wire::WriteFailureReason::Unspecified as i32),
        (None, wire::WriteFailureReason::BackendFailure as i32),
    ] {
        let response = peer.request(wire::message::Payload::WriteFailed(wire::WriteFailed {
            slot_ref: reference,
            reason,
        }));
        assert!(matches!(response.payload,
            Some(wire::message::Payload::GenericResponse(wire::GenericResponse { code, .. }))
                if code == wire::GenericResponseCode::Failure as i32));
    }
    let response = peer.request(wire::message::Payload::AbortPutRequest(
        wire::AbortPutRequest {
            object_id: object(b"valid-writer"),
            slot_ref: Some(slot),
            mutation_request_seq: mutation,
        },
    ));
    assert!(matches!(
        response.payload,
        Some(wire::message::Payload::AbortPutResponse(
            wire::AbortPutResponse {
                outcome: Some(wire::abort_put_response::Outcome::Aborted(_)),
            }
        ))
    ));
    let next = placement(peer.request(start_put(b"after-invalid-failures")));
    assert_eq!(
        (next.peer_id, next.segment_id),
        (slot.peer_id, slot.segment_id)
    );
    assert_eq!(next.allocation_serial, slot.allocation_serial + 1);
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn registered_global_layouts_support_remote_put_get_clear_and_reuse_through_tcp() {
    let mut manager = start_with_config(ManagerConfig {
        placement_policy: PlacementPolicy::LocalityBased,
        max_global_slots_per_peer: 24,
        ..ManagerConfig::default()
    });
    let mut message = global_registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.client_id = "tcp-layout-owner".into();
    request.transport_metadata = vec![7, 8];
    let mut segment = request.segments.pop().unwrap();
    segment.total_capacity_bytes = 1024;
    segment.allocation_constraints = Some(wire::AllocationConstraints {
        minimum_object_size_bytes: 100,
        maximum_object_size_bytes: 200,
        alignment_bytes: 64,
    });
    request.segments = [2, 1]
        .into_iter()
        .map(|id| wire::SegmentInfo {
            segment_id: id,
            region_id: 100 + id,
            base_address: id * 0x1000,
            transport_metadata: vec![id as u8],
            ..segment.clone()
        })
        .collect();
    let mut owner = Peer::register(&manager, message);
    // This round trip follows Registered on the owner's queue, so its domain
    // activation is complete before another connection uses the segments.
    for id in [1, 2] {
        let response = owner.request(wire::message::Payload::StableMetadataQueryRequest(
            wire::StableMetadataQueryRequest {
                peer_id: owner.binding.peer_id,
                segment_id: Some(wire::SegmentId {
                    id,
                    allocation_authority: wire::AllocationAuthority::Manager as i32,
                }),
            },
        ));
        let Some(wire::message::Payload::StableMetadataQueryResponse(
            wire::StableMetadataQueryResponse {
                outcome: Some(wire::stable_metadata_query_response::Outcome::Metadata(metadata)),
            },
        )) = response.payload
        else {
            panic!("registered segment metadata must be available");
        };
        assert_eq!(metadata.pool_epoch, 1);
        assert_eq!(metadata.base_address, id * 0x1000);
        assert_eq!(metadata.transport_metadata, vec![id as u8]);
        assert_eq!(metadata.connection_metadata, vec![7, 8]);
    }
    let mut message = registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.client_id = "tcp-layout-requester".into();
    let mut requester = Peer::register(&manager, message);
    assert_ne!(requester.binding.peer_id, owner.binding.peer_id);
    assert_ne!(requester.binding.session_id, owner.binding.session_id);

    let mut values = Vec::new();
    // Each segment has four 256-byte blocks and can split them into 128-byte
    // halves. Allocation serials start at one independently in each segment.
    for (index, (segment_id, offset, length)) in [
        (1, 0, 100),
        (1, 128, 100),
        (1, 256, 100),
        (1, 384, 100),
        (1, 512, 200),
        (1, 768, 200),
        (2, 0, 100),
        (2, 128, 100),
        (2, 256, 100),
        (2, 384, 100),
        (2, 512, 200),
        (2, 768, 200),
    ]
    .into_iter()
    .enumerate()
    {
        let key = format!("layout-{index}").into_bytes();
        let buffer = put_and_commit(&mut requester, &key, length);
        let slot = buffer.slot_ref.unwrap();
        assert_eq!(slot.peer_id, owner.binding.peer_id);
        assert_eq!(slot.allocation_serial, (index % 6 + 1) as u64);
        assert_eq!(slot.pool_epoch, 1);
        assert_eq!(
            slot.segment_id,
            Some(wire::SegmentId {
                id: segment_id,
                allocation_authority: wire::AllocationAuthority::Manager as i32,
            })
        );
        assert_eq!(buffer.offset, offset);
        assert_eq!(buffer.length, length);
        let acquisition = 1000 + index as u64;
        let response = requester.request(wire::message::Payload::StartGetRequest(
            wire::StartGetRequest {
                object_id: object(&key),
                acquire_seq_num: acquisition,
                destination_capacity: length,
            },
        ));
        assert_eq!(
            response.payload,
            Some(wire::message::Payload::StartGetResponse(
                wire::StartGetResponse {
                    outcome: Some(wire::start_get_response::Outcome::Acquired(buffer)),
                },
            ))
        );
        clear(&mut requester, &key);
        values.push((buffer, acquisition));
    }
    // Every key is cleared, but every slot still has a reader.
    let reuse_indices = [6, 4];
    for index in reuse_indices {
        let length = values[index].0.length;
        let key = format!("reused-{index}").into_bytes();
        let response = requester.request(wire::message::Payload::StartPutRequest(
            wire::StartPutRequest {
                object_id: object(&key),
                value_length: length,
                request_kind: wire::PutRequestKind::Put as i32,
                ..Default::default()
            },
        ));
        assert!(matches!(response.payload,
            Some(wire::message::Payload::StartPutResponse(wire::StartPutResponse {
                outcome: Some(wire::start_put_response::Outcome::Rejected(rejected)),
            })) if rejected.code == wire::StartPutRejectionCode::InsufficientCapacity as i32));
    }
    let complete = |peer: &mut Peer, acquisition| {
        let response = peer.request(wire::message::Payload::Completion(wire::CompletionNotif {
            completions: vec![wire::CompletionRecord {
                peer_id: peer.binding.peer_id,
                acquire_seq_num: acquisition,
            }],
        }));
        assert!(matches!(response.payload,
            Some(wire::message::Payload::GenericResponse(wire::GenericResponse { code, .. }))
                if code == wire::GenericResponseCode::Success as i32));
    };
    // Free exactly one fitting slot at a time, so reuse does not depend on the
    // allocator's free-list order. Exercise a different class in each segment.
    for index in reuse_indices {
        let (old, acquisition) = &values[index];
        complete(&mut requester, *acquisition);
        let key = format!("reused-{index}").into_bytes();
        let buffer = put_and_commit(&mut requester, &key, old.length);
        let slot = buffer.slot_ref.unwrap();
        let old_slot = old.slot_ref.unwrap();
        assert_eq!(slot.peer_id, old_slot.peer_id);
        assert!(slot.allocation_serial > old_slot.allocation_serial);
        assert_eq!(slot.pool_epoch, old_slot.pool_epoch);
        assert_eq!(slot.segment_id, old_slot.segment_id);
        assert_eq!(buffer.offset, old.offset);
        assert_eq!(buffer.length, old.length);
        clear(&mut requester, &key);
    }
    for (index, (_, acquisition)) in values.iter().enumerate() {
        if !reuse_indices.contains(&index) {
            complete(&mut requester, *acquisition);
        }
    }
    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

fn local_and_global_registration() -> wire::Message {
    let mut message = global_registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.segments.push(wire::SegmentInfo {
        segment_id: 2,
        region_id: 10,
        pool_epoch: 1,
        memory_type: wire::MemoryType::CpuDram as i32,
        allocation_authority: wire::AllocationAuthority::Nsclient as i32,
        allocation_constraints: Some(wire::AllocationConstraints {
            minimum_object_size_bytes: 1,
            maximum_object_size_bytes: 64,
            alignment_bytes: 64,
        }),
        total_capacity_bytes: 256,
        transport_metadata: vec![4, 5],
        base_address: 0x2000,
        device_id: 0,
        remote_agent: "local-test".into(),
        capacity_report: Some(wire::CapacityReport {
            report_seq: 1,
            by_size_class: vec![wire::SizeClassCapacity {
                slot_size_bytes: 64,
                total_count: 4,
                free_count: 4,
                free_capacity_bytes: 256,
            }],
            largest_allocatable_extent_bytes: Some(64),
        }),
    });
    message
}

fn local_proposal(peer_id: u64, slot_ordinal: u32) -> wire::SlotBufferRef {
    local_proposal_with_gen(peer_id, slot_ordinal, 1)
}

fn local_proposal_with_gen(
    peer_id: u64,
    slot_ordinal: u32,
    slot_generation: u64,
) -> wire::SlotBufferRef {
    wire::SlotBufferRef {
        slot_ref: Some(wire::SlotRef {
            peer_id,
            pool_epoch: 1,
            segment_id: Some(wire::SegmentId {
                id: 2,
                allocation_authority: wire::AllocationAuthority::Nsclient as i32,
            }),
            allocation_serial: u64::from(slot_ordinal) + slot_generation,
        }),
        offset: u64::from(slot_ordinal) * 64,
        length: 64,
    }
}

#[test]
fn local_registration_supports_put_get_update_fence_pending_and_clear_through_tcp() {
    use wire::message::Payload;
    let mut manager = start();
    let mut owner = Peer::register(&manager, local_and_global_registration());
    let mut reader = Peer::register(&manager, registration());

    // 1. Local Put + Commit returns LocalPublish.
    let first = local_proposal(owner.binding.peer_id, 0);
    let first_slot = first.slot_ref.unwrap();
    let put_seq = owner.next;
    assert!(matches!(
        owner.request(Payload::StartPutRequest(wire::StartPutRequest {
            object_id: object(b"local-key"),
            value_length: 16,
            request_kind: wire::PutRequestKind::Put as i32,
            local_proposal: Some(Box::new(first)),
            capacity_report: None,
        })).payload,
        Some(Payload::StartPutResponse(wire::StartPutResponse {
            outcome: Some(wire::start_put_response::Outcome::Put(wire::PutPlacement {
                placement: Some(wire::put_placement::Placement::LocalAccepted(buf)),
            })),
        })) if buf == first
    ));
    assert!(matches!(
        owner.request(Payload::CommitRequest(wire::CommitRequest {
            object_id: object(b"local-key"),
            slot_ref: Some(first_slot),
            mutation_request_seq: put_seq,
            base_version: None,
        })).payload,
        Some(Payload::CommitResponse(wire::CommitResponse {
            outcome: Some(wire::commit_response::Outcome::Committed(wire::Committed {
                publish: Some(wire::LocalPublish { slot_ref, value_length: 16, .. }),
            })),
        })) if slot_ref == Some(first_slot)
    ));

    // 2. Remote peer acquires the Local slot and holds an active lease.
    assert!(matches!(
        reader.request(Payload::StartGetRequest(wire::StartGetRequest {
            object_id: object(b"local-key"),
            acquire_seq_num: 1,
            destination_capacity: 16,
        })).payload,
        Some(Payload::StartGetResponse(wire::StartGetResponse {
            outcome: Some(wire::start_get_response::Outcome::Acquired(buf)),
        })) if buf.slot_ref == Some(first_slot) && buf.length == 16
    ));

    // 3. Local->Local Upsert emits InstallReadFence(Hold); park Commit before
    //    acknowledging ReadFenceInstalled to exercise FencePending end-to-end.
    let second = local_proposal(owner.binding.peer_id, 1);
    let second_slot = second.slot_ref.unwrap();
    let upsert_seq = owner.send_request(Payload::StartPutRequest(wire::StartPutRequest {
        object_id: object(b"local-key"),
        value_length: 24,
        request_kind: wire::PutRequestKind::Upsert as i32,
        local_proposal: Some(Box::new(second)),
        capacity_report: None,
    }));
    let (fence_seq, install_fence, start_put_resp) = match (owner.receive(), owner.receive()) {
        (
            wire::Message {
                sequence,
                payload: Some(Payload::InstallReadFence(f)),
                ..
            },
            wire::Message {
                sequence: rseq,
                payload: Some(Payload::StartPutResponse(resp)),
                ..
            },
        )
        | (
            wire::Message {
                sequence: rseq,
                payload: Some(Payload::StartPutResponse(resp)),
                ..
            },
            wire::Message {
                sequence,
                payload: Some(Payload::InstallReadFence(f)),
                ..
            },
        ) if rseq == upsert_seq => (sequence, f, resp),
        other => panic!("expected InstallReadFence and StartPutResponse, got {other:?}"),
    };
    let Some(wire::start_put_response::Outcome::Update(wire::UpdatePlacement {
        base_version,
        placement: Some(wire::update_placement::Placement::LocalAccepted(accepted_buf)),
    })) = start_put_resp.outcome
    else {
        panic!("expected Update with LocalAccepted, got {start_put_resp:?}");
    };
    assert_eq!(base_version, Some(first_slot));
    assert_eq!(accepted_buf, second);
    assert_eq!(install_fence.old_slot_ref, Some(first_slot));
    assert_eq!(install_fence.kind, wire::ReadFenceKind::Hold as i32);

    let commit_seq = owner.send_request(Payload::CommitRequest(wire::CommitRequest {
        object_id: object(b"local-key"),
        slot_ref: accepted_buf.slot_ref,
        mutation_request_seq: upsert_seq,
        base_version,
    }));
    // Round-trip SizeQuery so Commit is processed and parked before the ack.
    assert!(matches!(
        owner
            .request(Payload::SizeQueryRequest(wire::SizeQueryRequest {
                object_id: object(b"local-key"),
            }))
            .payload,
        Some(Payload::SizeQueryResponse(wire::SizeQueryResponse {
            outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                value_length: 16,
            })),
        }))
    ));

    owner.send_response(
        fence_seq,
        Payload::ReadFenceInstalled(wire::ReadFenceInstalled {
            fence_owner: install_fence.fence_owner,
            object_id: install_fence.object_id,
            old_slot_ref: Some(first_slot),
        }),
    );
    let commit_msg = owner.receive();
    assert_eq!(commit_msg.sequence, commit_seq);
    assert!(matches!(
        commit_msg.payload,
        Some(Payload::CommitResponse(wire::CommitResponse {
            outcome: Some(wire::commit_response::Outcome::Committed(wire::Committed {
                publish: Some(wire::LocalPublish { slot_ref, value_length: 24, .. }),
            })),
        })) if slot_ref == Some(second_slot)
    ));
    let resolve_msg = owner.receive();
    let Some(Payload::ResolveReadFence(resolve)) = resolve_msg.payload else {
        panic!("expected ResolveReadFence");
    };
    assert_eq!(
        resolve.resolution,
        Some(wire::resolve_read_fence::Resolution::ReplaceWith(
            second_slot
        ))
    );
    owner.send_response(
        resolve_msg.sequence,
        Payload::ReadFenceResolved(wire::ReadFenceResolved {
            fence_owner: resolve.fence_owner,
            object_id: resolve.object_id,
        }),
    );

    // 4. Reader Completion authorizes releasing `first_slot`.
    let _ = reader.request(Payload::Completion(wire::CompletionNotif {
        completions: vec![wire::CompletionRecord {
            peer_id: reader.binding.peer_id,
            acquire_seq_num: 1,
        }],
    }));
    let release_msg = owner.receive();
    assert!(matches!(
        release_msg.payload,
        Some(Payload::ReleaseAuthorization(wire::ReleaseAuthorization { slot_ref }))
            if slot_ref == Some(first_slot)
    ));
    owner.send_response(
        release_msg.sequence,
        Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Success as i32,
            reason: String::new(),
        }),
    );

    // 5. Clear removes `second_slot` via InstallReadFence(Remove) and releases it.
    let clear_seq = reader.send_request(Payload::ClearRequest(wire::ClearRequest {
        object_id: object(b"local-key"),
    }));
    let clear_fence_msg = owner.receive();
    let Some(Payload::InstallReadFence(clear_fence)) = clear_fence_msg.payload else {
        panic!("expected InstallReadFence(Remove)");
    };
    assert_eq!(clear_fence.kind, wire::ReadFenceKind::Remove as i32);
    owner.send_response(
        clear_fence_msg.sequence,
        Payload::ReadFenceInstalled(wire::ReadFenceInstalled {
            fence_owner: clear_fence.fence_owner,
            object_id: clear_fence.object_id,
            old_slot_ref: Some(second_slot),
        }),
    );
    let clear_resp = reader.receive();
    assert_eq!(clear_resp.sequence, clear_seq);
    assert!(matches!(
        clear_resp.payload,
        Some(Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(_)),
        }))
    ));
    let release2_msg = owner.receive();
    assert!(matches!(
        release2_msg.payload,
        Some(Payload::ReleaseAuthorization(wire::ReleaseAuthorization { slot_ref }))
            if slot_ref == Some(second_slot)
    ));
    owner.send_response(
        release2_msg.sequence,
        Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Success as i32,
            reason: String::new(),
        }),
    );

    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}

#[test]
fn cross_peer_fence_rejection_rejects_parked_commit_preserves_old_and_reuses_slot() {
    use wire::message::Payload;
    let mut manager = start();
    let mut owner = Peer::register(&manager, local_and_global_registration());
    let mut writer = Peer::register(&manager, local_and_global_registration());

    // 1. Owner publishes a Local binding on slot 0.
    let old = local_proposal(owner.binding.peer_id, 0);
    let old_slot = old.slot_ref.unwrap();
    let put_seq = owner.next;
    assert!(matches!(
        owner
            .request(Payload::StartPutRequest(wire::StartPutRequest {
                object_id: object(b"cross-peer-key"),
                value_length: 16,
                request_kind: wire::PutRequestKind::Put as i32,
                local_proposal: Some(Box::new(old)),
                capacity_report: None,
            }))
            .payload,
        Some(Payload::StartPutResponse(wire::StartPutResponse {
            outcome: Some(wire::start_put_response::Outcome::Put(wire::PutPlacement {
                placement: Some(wire::put_placement::Placement::LocalAccepted(buf)),
            })),
        })) if buf == old
    ));
    assert!(matches!(
        owner
            .request(Payload::CommitRequest(wire::CommitRequest {
                object_id: object(b"cross-peer-key"),
                slot_ref: Some(old_slot),
                mutation_request_seq: put_seq,
                base_version: None,
            }))
            .payload,
        Some(Payload::CommitResponse(wire::CommitResponse {
            outcome: Some(wire::commit_response::Outcome::Committed(wire::Committed {
                publish: Some(wire::LocalPublish { slot_ref, value_length: 16, .. }),
            })),
        })) if slot_ref == Some(old_slot)
    ));

    // 2. Writer starts an Upsert with its own Local slot and parks its Commit
    //    before owner responds to InstallReadFence(Hold).
    let candidate = local_proposal_with_gen(writer.binding.peer_id, 0, 1);
    let upsert_seq = writer.next;
    let start_resp = writer.request(Payload::StartPutRequest(wire::StartPutRequest {
        object_id: object(b"cross-peer-key"),
        value_length: 24,
        request_kind: wire::PutRequestKind::Upsert as i32,
        local_proposal: Some(Box::new(candidate)),
        capacity_report: None,
    }));
    let Some(Payload::StartPutResponse(wire::StartPutResponse {
        outcome:
            Some(wire::start_put_response::Outcome::Update(wire::UpdatePlacement {
                base_version,
                placement: Some(wire::update_placement::Placement::LocalAccepted(accepted_buf)),
            })),
    })) = start_resp.payload
    else {
        panic!("expected Update with LocalAccepted, got {start_resp:?}");
    };
    assert_eq!(base_version, Some(old_slot));
    assert_eq!(accepted_buf, candidate);

    let fence_msg = owner.receive();
    let Some(Payload::InstallReadFence(install_fence)) = fence_msg.payload else {
        panic!("expected InstallReadFence(Hold), got {fence_msg:?}");
    };
    assert_eq!(install_fence.old_slot_ref, Some(old_slot));
    assert_eq!(install_fence.kind, wire::ReadFenceKind::Hold as i32);

    let commit_seq = writer.send_request(Payload::CommitRequest(wire::CommitRequest {
        object_id: object(b"cross-peer-key"),
        slot_ref: accepted_buf.slot_ref,
        mutation_request_seq: upsert_seq,
        base_version,
    }));
    // Round-trip SizeQuery so Commit is parked before owner rejects the fence.
    assert!(matches!(
        writer
            .request(Payload::SizeQueryRequest(wire::SizeQueryRequest {
                object_id: object(b"cross-peer-key"),
            }))
            .payload,
        Some(Payload::SizeQueryResponse(wire::SizeQueryResponse {
            outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                value_length: 16,
            })),
        }))
    ));

    // 3. Owner rejects InstallReadFence with GenericResponse(Failure).
    owner.send_response(
        fence_msg.sequence,
        Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Failure as i32,
            reason: "fence rejected".into(),
        }),
    );

    // Exactly one rejection reaches writer with the original Commit sequence.
    let commit_resp = writer.receive();
    assert_eq!(commit_resp.sequence, commit_seq);
    assert!(matches!(
        commit_resp.payload,
        Some(Payload::CommitResponse(wire::CommitResponse {
            outcome: Some(wire::commit_response::Outcome::Rejected(wire::CommitRejected { code })),
        })) if code == wire::CommitRejectionCode::Internal as i32
    ));

    // 4. GET still returns the old slot (and confirms no duplicate Commit reply
    //    was queued on writer's stream).
    assert!(matches!(
        writer
            .request(Payload::StartGetRequest(wire::StartGetRequest {
                object_id: object(b"cross-peer-key"),
                acquire_seq_num: 1,
                destination_capacity: 16,
            }))
            .payload,
        Some(Payload::StartGetResponse(wire::StartGetResponse {
            outcome: Some(wire::start_get_response::Outcome::Acquired(buf)),
        })) if buf.slot_ref == Some(old_slot) && buf.length == 16
    ));
    let _ = writer.request(Payload::Completion(wire::CompletionNotif {
        completions: vec![wire::CompletionRecord {
            peer_id: writer.binding.peer_id,
            acquire_seq_num: 1,
        }],
    }));

    // 5. A retry reuses writer's unpublished Local slot at its next generation.
    let retry = local_proposal_with_gen(writer.binding.peer_id, 0, 2);
    let retry_slot = retry.slot_ref.unwrap();
    let retry_seq = writer.next;
    let retry_resp = writer.request(Payload::StartPutRequest(wire::StartPutRequest {
        object_id: object(b"cross-peer-key"),
        value_length: 24,
        request_kind: wire::PutRequestKind::Upsert as i32,
        local_proposal: Some(Box::new(retry)),
        capacity_report: None,
    }));
    let Some(Payload::StartPutResponse(wire::StartPutResponse {
        outcome:
            Some(wire::start_put_response::Outcome::Update(wire::UpdatePlacement {
                base_version: retry_base,
                placement: Some(wire::update_placement::Placement::LocalAccepted(retry_buf)),
            })),
    })) = retry_resp.payload
    else {
        panic!("expected retry Update with LocalAccepted, got {retry_resp:?}");
    };
    assert_eq!(retry_base, Some(old_slot));
    assert_eq!(retry_buf, retry);

    let retry_fence_msg = owner.receive();
    let Some(Payload::InstallReadFence(retry_fence)) = retry_fence_msg.payload else {
        panic!("expected retry InstallReadFence(Hold), got {retry_fence_msg:?}");
    };
    owner.send_response(
        retry_fence_msg.sequence,
        Payload::ReadFenceInstalled(wire::ReadFenceInstalled {
            fence_owner: retry_fence.fence_owner,
            object_id: retry_fence.object_id,
            old_slot_ref: Some(old_slot),
        }),
    );
    assert!(matches!(
        writer
            .request(Payload::CommitRequest(wire::CommitRequest {
                object_id: object(b"cross-peer-key"),
                slot_ref: retry_buf.slot_ref,
                mutation_request_seq: retry_seq,
                base_version: retry_base,
            }))
            .payload,
        Some(Payload::CommitResponse(wire::CommitResponse {
            outcome: Some(wire::commit_response::Outcome::Committed(wire::Committed {
                publish: Some(wire::LocalPublish { slot_ref, value_length: 24, .. }),
            })),
        })) if slot_ref == Some(retry_slot)
    ));

    assert!(manager.failure().borrow().is_none());
    manager.shutdown().unwrap();
}
