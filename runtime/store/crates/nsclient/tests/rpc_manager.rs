// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::mpsc::TryRecvError;
use std::time::Duration;

use common::{TEST_TIMEOUT, queue_result, registered_with_capacity, registration};
use nixl_store_manager::rpc::tcp as manager;
use nixl_store_nsclient::rpc as nsclient;
use nixl_store_types::internal::PeerId;
use nixl_store_types::manager_rpc::wire;

fn accept_registration(
    requests: &mut manager::IncomingQueue,
    client: &nsclient::Rpc,
    manager_config: &manager::RpcConfig,
) -> manager::Peer {
    let manager::IncomingMessage::Register(request) = queue_result(|| requests.try_recv()) else {
        panic!("expected Manager registration request");
    };
    let mut expected_request = registration();
    expected_request.incoming_request_queue_capacity =
        client.config().incoming_request_queue_capacity as u64;
    expected_request.max_frame_bytes = client.config().max_frame_bytes as u32;
    expected_request.client_id = client.client_id().to_owned();
    assert_eq!(request.payload, expected_request);
    let candidate = request.session_id;
    let peer_id = PeerId::new(11);
    request.responder.accept(peer_id).unwrap();
    let manager::IncomingMessage::Registered(peer) = queue_result(|| requests.try_recv()) else {
        panic!("expected Manager registration completion");
    };
    assert_eq!(peer.peer_id, peer_id);
    assert_eq!(peer.session_id, candidate);
    let responses = client.incoming_responses();
    let response = queue_result(|| responses.try_recv());
    assert!(response.credit.is_none());
    let mut expected_response = registered_with_capacity(
        peer_id.get(),
        candidate.get(),
        manager_config.per_peer_request_queue_capacity as u64,
    );
    let Some(wire::message::Payload::RegisterResponse(payload)) = &mut expected_response.payload
    else {
        unreachable!()
    };
    payload.max_frame_bytes = manager_config.max_frame_bytes as u32;
    assert_eq!(response.message, expected_response);
    peer
}

fn clear(key: &[u8]) -> wire::ClearRequest {
    wire::ClearRequest {
        object_id: Some(wire::ObjectId {
            namespace: b"rpc-interoperability".to_vec(),
            key: key.to_vec(),
        }),
    }
}

fn exchange_requests(
    manager: &manager::Rpc,
    manager_requests: &mut manager::IncomingQueue,
    client: &nsclient::Rpc,
    peer: manager::Peer,
) {
    let client_rpc = client.client();
    let manager_rpc = manager.client();
    let mut client_credits = client_rpc.reserve_credits(peer.session_id, 1).unwrap();
    let mut manager_credits = manager_rpc
        .reserve_credits(peer.peer_id, peer.session_id, 1)
        .unwrap();
    for expected_sequence in 1..=2 {
        let clear = clear(b"bidirectional");
        let client_sequence = client_rpc
            .clear(client_credits.pop().unwrap(), clear.clone())
            .unwrap();
        let fence = wire::InstallReadFence {
            fence_owner: Some(wire::FenceOwner {
                peer_id: peer.peer_id.get(),
                session_id: peer.session_id.get(),
                request_seq: client_sequence.get(),
            }),
            object_id: clear.object_id.clone(),
            old_slot_ref: Some(wire::SlotRef {
                peer_id: peer.peer_id.get(),
                allocation_serial: 7,
                pool_epoch: 1,
                segment_id: Some(wire::SegmentId {
                    id: 1,
                    allocation_authority: wire::AllocationAuthority::Nsclient as i32,
                }),
            }),
            kind: wire::ReadFenceKind::Remove as i32,
        };
        let manager_sequence = manager_rpc
            .install_read_fence(manager_credits.pop().unwrap(), fence.clone())
            .unwrap();
        // The two directions allocate independently, and each new session starts at one.
        assert_eq!(client_sequence.get(), expected_sequence);
        assert_eq!(manager_sequence.get(), expected_sequence);

        let manager::IncomingMessage::Clear(request) = queue_result(|| manager_requests.try_recv())
        else {
            panic!("expected Manager Clear request");
        };
        assert_eq!(request.payload, clear);
        assert_eq!(request.request_id.peer_id(), peer.peer_id);
        assert_eq!(request.request_id.session_id(), peer.session_id);
        assert_eq!(request.request_id.request_seq(), client_sequence);

        let client_requests = client.incoming_requests();
        let nsclient::IncomingMessage::InstallReadFence(incoming_fence) =
            queue_result(|| client_requests.try_recv())
        else {
            panic!("expected NSClient InstallReadFence request");
        };
        assert_eq!(incoming_fence.payload, fence);
        assert_eq!(incoming_fence.request_id.session_id(), peer.session_id);
        assert_eq!(incoming_fence.request_id.sequence(), manager_sequence);
        let installed = wire::ReadFenceInstalled {
            fence_owner: fence.fence_owner,
            object_id: fence.object_id,
            old_slot_ref: fence.old_slot_ref,
        };
        incoming_fence.responder.respond(installed.clone()).unwrap();
        let completed = wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(
                wire::ClearCompleted {},
            )),
        };
        request.responder.respond(completed).unwrap();

        let responses = manager.incoming_responses();
        let response = queue_result(|| responses.try_recv());
        assert_eq!(response.peer_id, peer.peer_id);
        assert_eq!(
            response.message,
            wire::Message {
                session_id: peer.session_id.get(),
                sequence: manager_sequence.get(),
                payload: Some(wire::message::Payload::ReadFenceInstalled(installed)),
            }
        );
        manager_credits.push(response.credit);
        let responses = client.incoming_responses();
        let response = queue_result(|| responses.try_recv());
        assert_eq!(
            response.message,
            wire::Message {
                session_id: peer.session_id.get(),
                sequence: client_sequence.get(),
                payload: Some(wire::message::Payload::ClearResponse(completed)),
            }
        );
        client_credits.push(response.credit.unwrap());
    }
}

#[test]
fn real_endpoints_exchange_bidirectional_requests_and_reconnect_without_replay() {
    let mut manager = manager::Rpc::new(manager::RpcConfig {
        incoming_request_queue_count: 3,
        per_peer_request_queue_capacity: 4,
        max_in_flight_requests: 3,
        register_timeout: Duration::from_secs(2),
        ..manager::RpcConfig::new("127.0.0.1:0".parse().unwrap())
    })
    .unwrap();
    let mut manager_queues = manager.take_incoming_requests().unwrap();
    let address = manager.start().unwrap();
    let mut client = nsclient::Rpc::new(nsclient::RpcConfig {
        connect_timeout: Duration::from_secs(2),
        register_timeout: Duration::from_secs(2),
        reconnect_delay: Duration::from_millis(10),
        incoming_request_queue_capacity: 1,
        max_in_flight_requests: 8,
        ..nsclient::RpcConfig::new(address)
    })
    .unwrap();
    let mut hash = DefaultHasher::new();
    client.client_id().hash(&mut hash);
    let queue_index = (hash.finish() % manager_queues.len() as u64) as usize;
    let mut manager_requests = manager_queues.remove(queue_index);
    client.start(registration()).unwrap();
    let client_responses = client.incoming_responses();
    let before = accept_registration(&mut manager_requests, &client, manager.config());
    exchange_requests(&manager, &mut manager_requests, &client, before);

    // Hold work in both directions, including a request waiting for the
    // in-flight limit. Business disconnect does not depend on message progress.
    let manager_client = manager.client();
    let mut manager_credits = manager_client
        .reserve_credits(before.peer_id, before.session_id, 2)
        .unwrap();
    manager_client
        .install_read_fence(
            manager_credits.pop().unwrap(),
            wire::InstallReadFence::default(),
        )
        .unwrap();
    let client_requests = client.incoming_requests();
    let nsclient::IncomingMessage::InstallReadFence(held) =
        queue_result(|| client_requests.try_recv())
    else {
        panic!("expected held NSClient request");
    };
    manager_client
        .install_read_fence(
            manager_credits.pop().unwrap(),
            wire::InstallReadFence::default(),
        )
        .unwrap();
    let client_rpc = client.client();
    let credit = client_rpc
        .reserve_credits(before.session_id, 1)
        .unwrap()
        .pop()
        .unwrap();
    client_rpc.clear(credit, clear(b"unanswered")).unwrap();
    let manager::IncomingMessage::Clear(unanswered) = queue_result(|| manager_requests.try_recv())
    else {
        panic!("expected Manager Clear request");
    };
    let mut states = client.subscribe_connection_state();
    manager_client
        .disconnect(before.peer_id, before.session_id)
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        tokio::time::timeout(TEST_TIMEOUT, async {
            while states.current() != nsclient::ConnectionState::Registering {
                states.changed().await.unwrap();
            }
        })
        .await
        .expect("NSClient did not reconnect after Manager disconnect");
    });
    let manager::IncomingMessage::Disconnected(disconnected) =
        queue_result(|| manager_requests.try_recv())
    else {
        panic!("expected Manager disconnect requested by business logic");
    };
    assert_eq!(disconnected.peer_id, Some(before.peer_id));
    assert_eq!(disconnected.session_id, before.session_id);
    assert!(
        disconnected
            .reason
            .contains("disconnected by business logic")
    );
    let after = accept_registration(&mut manager_requests, &client, manager.config());
    assert_eq!(after.peer_id, before.peer_id);
    assert_ne!(after.session_id, before.session_id);
    assert!(matches!(
        client_responses.try_recv(),
        Err(TryRecvError::Empty)
    ));
    assert!(!held.responder.is_valid());
    assert!(!unanswered.responder.is_valid());
    drop(held);
    drop(unanswered);
    assert_eq!(manager.config().max_in_flight_requests, 3);
    assert_eq!(client.config().max_in_flight_requests, 8);
    exchange_requests(&manager, &mut manager_requests, &client, after);

    client.shutdown().unwrap();
    manager.shutdown().unwrap();
}

#[test]
fn different_receive_limits_cap_both_senders_and_preserve_failed_submission_credits() {
    for (manager_max, client_max) in [(1024, 256), (256, 1024)] {
        let mut manager = manager::Rpc::new(manager::RpcConfig {
            max_connections: 1,
            max_frame_bytes: manager_max,
            incoming_response_queue_capacity: 1,
            per_peer_request_queue_capacity: 1,
            per_peer_response_queue_capacity: 1,
            max_in_flight_requests: 1,
            register_timeout: Duration::from_secs(2),
            ..manager::RpcConfig::new("127.0.0.1:0".parse().unwrap())
        })
        .unwrap();
        let mut requests = manager.take_incoming_requests().unwrap().remove(0);
        let address = manager.start().unwrap();
        let mut client = nsclient::Rpc::new(nsclient::RpcConfig {
            client_id_suffix: Some("frame-negotiation".to_owned()),
            max_frame_bytes: client_max,
            incoming_request_queue_capacity: 1,
            incoming_response_queue_capacity: 1,
            max_in_flight_requests: 1,
            connect_timeout: Duration::from_secs(2),
            register_timeout: Duration::from_secs(2),
            ..nsclient::RpcConfig::new(address)
        })
        .unwrap();
        client.start(registration()).unwrap();
        let peer = accept_registration(&mut requests, &client, manager.config());
        assert_eq!(manager.config().outgoing_queue_capacity().unwrap(), 2);
        assert_eq!(client.config().outgoing_queue_capacity().unwrap(), 2);
        let client_rpc = client.client();
        let manager_rpc = manager.client();
        let client_credit = client_rpc
            .reserve_credits(peer.session_id, 1)
            .unwrap()
            .pop()
            .unwrap();
        let manager_credit = manager_rpc
            .reserve_credits(peer.peer_id, peer.session_id, 1)
            .unwrap()
            .pop()
            .unwrap();
        let oversized = clear(&vec![0x5a; 512]);
        let client_error = client_rpc
            .clear(client_credit, oversized.clone())
            .unwrap_err();
        assert!(matches!(
            client_error.error,
            nsclient::RpcError::MessageTooLarge { maximum: 256, .. }
        ));
        let manager_error = manager_rpc
            .install_read_fence(
                manager_credit,
                wire::InstallReadFence {
                    object_id: oversized.object_id,
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(matches!(
            manager_error.error,
            manager::RpcError::MessageTooLarge { maximum: 256, .. }
        ));

        // Both peers can reuse the returned credits at full reservation capacity.
        let client_sequence = client_rpc
            .clear(client_error.credit, clear(b"small"))
            .unwrap();
        let manager_sequence = manager_rpc
            .install_read_fence(manager_error.credit, wire::InstallReadFence::default())
            .unwrap();
        assert!(matches!(
            client_rpc.reserve_credits(peer.session_id, 1),
            Err(nsclient::RpcError::Overloaded)
        ));
        assert!(matches!(
            manager_rpc.reserve_credits(peer.peer_id, peer.session_id, 1),
            Err(manager::RpcError::Overloaded)
        ));
        let manager::IncomingMessage::Clear(request) = queue_result(|| requests.try_recv()) else {
            panic!("expected small Clear request");
        };
        request
            .responder
            .respond(wire::ClearResponse::default())
            .unwrap();
        let incoming = client.incoming_requests();
        let nsclient::IncomingMessage::InstallReadFence(request) =
            queue_result(|| incoming.try_recv())
        else {
            panic!("expected small InstallReadFence request");
        };
        request
            .responder
            .respond(wire::ReadFenceInstalled::default())
            .unwrap();
        let responses = manager.incoming_responses();
        let response = queue_result(|| responses.try_recv());
        assert_eq!(response.message.sequence, manager_sequence.get());
        assert_eq!(response.credit.peer_id(), peer.peer_id);
        let responses = client.incoming_responses();
        let response = queue_result(|| responses.try_recv());
        assert_eq!(response.message.sequence, client_sequence.get());
        assert_eq!(response.credit.unwrap().session_id(), peer.session_id);
        client.shutdown().unwrap();
        manager.shutdown().unwrap();
    }
}
