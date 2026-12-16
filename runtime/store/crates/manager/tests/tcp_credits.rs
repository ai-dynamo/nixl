// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/tcp_rpc.rs"]
mod common;

use common::{Harness, config, next, next_response};
use nixl_store_manager::rpc::tcp::{IncomingMessage, Rpc, RpcConfig, RpcError};
use nixl_store_types::manager_rpc::wire;
use socket2::SockRef;

fn installed(request: &wire::Message) -> wire::Message {
    wire::Message {
        session_id: request.session_id,
        sequence: request.sequence,
        payload: Some(wire::message::Payload::ReadFenceInstalled(
            wire::ReadFenceInstalled::default(),
        )),
    }
}

fn assert_overloaded<T: std::fmt::Debug>(result: Result<T, RpcError>) {
    assert!(matches!(result, Err(RpcError::Overloaded)), "{result:?}");
}

#[test]
fn batches_reserve_atomically_and_drop_returns_global_and_peer_capacity() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 4,
        per_peer_response_queue_capacity: 3,
        ..config()
    });
    let (_a, a) = manager.register(11);
    let (_b, b) = manager.register(12);
    let rpc = manager.rpc.client();
    assert!(
        rpc.reserve_credits(a.peer_id, a.session_id, 0)
            .unwrap()
            .is_empty()
    );
    assert_overloaded(rpc.reserve_credits(a.peer_id, a.session_id, 4));
    assert_overloaded(rpc.reserve_credits(a.peer_id, a.session_id, usize::MAX));
    let mut first = rpc.reserve_credits(a.peer_id, a.session_id, 2).unwrap();
    let mut second = rpc.reserve_credits(b.peer_id, b.session_id, 2).unwrap();
    assert_eq!(first[0].peer_id(), a.peer_id);
    assert_eq!(first[0].session_id(), a.session_id);
    assert_overloaded(rpc.reserve_credits(a.peer_id, a.session_id, 1));
    drop(first.pop());
    // The failed batch did not consume either peer's remaining capacity.
    second.extend(rpc.reserve_credits(b.peer_id, b.session_id, 1).unwrap());
    assert_overloaded(rpc.reserve_credits(b.peer_id, b.session_id, 1));
    drop(first);
    assert_overloaded(rpc.reserve_credits(b.peer_id, b.session_id, 1));
    drop(second);
    assert_eq!(
        rpc.reserve_credits(a.peer_id, a.session_id, 3)
            .unwrap()
            .len(),
        3
    );
    manager.rpc.shutdown().unwrap();
}

#[test]
fn a_response_returns_its_credit_for_sequential_reuse_without_new_admission() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 1,
        per_peer_response_queue_capacity: 1,
        ..config()
    });
    let (mut peer, binding) = manager.register(11);
    let rpc = manager.rpc.client();
    let responses = manager.rpc.incoming_responses();
    let credit = rpc
        .reserve_credits(binding.peer_id, binding.session_id, 1)
        .unwrap()
        .pop()
        .unwrap();
    assert_overloaded(rpc.reserve_credits(binding.peer_id, binding.session_id, 1));
    let first = rpc
        .install_read_fence(credit, wire::InstallReadFence::default())
        .unwrap();
    let request = peer.receive();
    assert_eq!(request.sequence, first.get());
    peer.send(&installed(&request));
    let response = next_response(&responses);
    assert_eq!(response.message, installed(&request));
    assert_overloaded(rpc.reserve_credits(binding.peer_id, binding.session_id, 1));
    let second = rpc
        .install_read_fence(response.credit, wire::InstallReadFence::default())
        .unwrap();
    assert_eq!(second.get(), first.get() + 1);
    let request = peer.receive();
    peer.send(&installed(&request));
    let response = next_response(&responses);
    assert_overloaded(rpc.reserve_credits(binding.peer_id, binding.session_id, 1));
    // Keeping the message does not keep a credit after an explicit credit drop.
    drop(response.credit);
    assert_eq!(response.message.sequence, second.get());
    drop(
        rpc.reserve_credits(binding.peer_id, binding.session_id, 1)
            .unwrap(),
    );
    manager.rpc.shutdown().unwrap();
}

#[test]
fn failed_submissions_return_the_credit_including_wrong_owner_and_oversized_payload() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 1,
        per_peer_response_queue_capacity: 1,
        max_frame_bytes: 128,
        ..config()
    });
    let (mut peer, binding) = manager.register(11);
    let rpc = manager.rpc.client();
    let credit = rpc
        .reserve_credits(binding.peer_id, binding.session_id, 1)
        .unwrap()
        .pop()
        .unwrap();
    let foreign = Rpc::new(config()).unwrap();
    let failed = foreign
        .client()
        .install_read_fence(credit, wire::InstallReadFence::default())
        .unwrap_err();
    assert_eq!(failed.error, RpcError::InvalidCredit);
    assert_overloaded(rpc.reserve_credits(binding.peer_id, binding.session_id, 1));
    let failed = rpc
        .install_read_fence(
            failed.credit,
            wire::InstallReadFence {
                object_id: Some(wire::ObjectId {
                    namespace: Vec::new(),
                    key: vec![7; 1024],
                }),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(matches!(failed.error, RpcError::MessageTooLarge { .. }));
    assert_overloaded(rpc.reserve_credits(binding.peer_id, binding.session_id, 1));
    rpc.install_read_fence(failed.credit, wire::InstallReadFence::default())
        .unwrap();
    let request = peer.receive();
    peer.send(&installed(&request));
    let response = next_response(&manager.rpc.incoming_responses());
    manager.rpc.shutdown().unwrap();
    let failed = rpc
        .install_read_fence(response.credit, wire::InstallReadFence::default())
        .unwrap_err();
    assert_eq!(failed.error, RpcError::Stopped);
    drop(failed.credit);
}

#[test]
fn old_session_credits_remain_charged_until_dropped_and_cannot_target_a_new_session() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 2,
        per_peer_response_queue_capacity: 2,
        ..config()
    });
    let (mut peer, before) = manager.register(11);
    let rpc = manager.rpc.client();
    let mut credits = rpc
        .reserve_credits(before.peer_id, before.session_id, 2)
        .unwrap();
    let unused = credits.pop().unwrap();
    rpc.install_read_fence(credits.pop().unwrap(), wire::InstallReadFence::default())
        .unwrap();
    let request = peer.receive();
    peer.send(&installed(&request));
    let response = next_response(&manager.rpc.incoming_responses());
    rpc.disconnect(before.peer_id, before.session_id).unwrap();
    let failed = rpc
        .install_read_fence(unused, wire::InstallReadFence::default())
        .unwrap_err();
    assert_eq!(failed.error, RpcError::NotConnected);
    let unused = failed.credit;
    assert!(matches!(
        next(&mut manager.incoming),
        IncomingMessage::Disconnected(_)
    ));
    let (_fresh, after) = manager.register(11);
    assert_overloaded(rpc.reserve_credits(after.peer_id, after.session_id, 1));
    let failed = rpc
        .install_read_fence(unused, wire::InstallReadFence::default())
        .unwrap_err();
    assert_eq!(
        failed.error,
        RpcError::StaleSession {
            expected: after.session_id,
            actual: before.session_id
        }
    );
    drop(failed.credit);
    let fresh_credit = rpc
        .reserve_credits(after.peer_id, after.session_id, 1)
        .unwrap();
    assert_overloaded(rpc.reserve_credits(after.peer_id, after.session_id, 1));
    let failed = rpc
        .install_read_fence(response.credit, wire::InstallReadFence::default())
        .unwrap_err();
    assert!(matches!(failed.error, RpcError::StaleSession { .. }));
    drop(failed.credit);
    drop(fresh_credit);
    assert_eq!(
        rpc.reserve_credits(after.peer_id, after.session_id, 2)
            .unwrap()
            .len(),
        2
    );
    manager.rpc.shutdown().unwrap();
}

#[test]
fn disconnect_cancels_a_backpressured_partial_request_and_releases_its_credit() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 1,
        per_peer_response_queue_capacity: 1,
        max_in_flight_requests: 1,
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(64 * 1024),
        ..config()
    });
    let (blocked, before) = manager.register(11);
    let (mut healthy, other) = manager.register(12);
    SockRef::from(&blocked.stream)
        .set_recv_buffer_size(64 * 1024)
        .unwrap();
    let rpc = manager.rpc.client();
    let credit = rpc
        .reserve_credits(before.peer_id, before.session_id, 1)
        .unwrap()
        .pop()
        .unwrap();
    rpc.install_read_fence(
        credit,
        wire::InstallReadFence {
            object_id: Some(wire::ObjectId {
                namespace: Vec::new(),
                key: vec![7; 4 * 1024 * 1024],
            }),
            ..Default::default()
        },
    )
    .unwrap();
    // The large frame has started, but cannot fit in the socket buffers. Peek
    // leaves it undrained, with the sole credit held by the partial write.
    assert_eq!(blocked.stream.peek(&mut [0]).unwrap(), 1);
    assert_overloaded(rpc.reserve_credits(other.peer_id, other.session_id, 1));
    rpc.disconnect(before.peer_id, before.session_id).unwrap();
    // The bounded wait must finish without the blocked peer reading or closing.
    // Its deadline is shorter than the heartbeat interval, so closure needs the
    // disconnect wakeup rather than waiting for a timer.
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
        panic!("expected disconnected partial write");
    };
    assert_eq!(disconnected.peer_id, Some(before.peer_id));
    assert_eq!(disconnected.session_id, before.session_id);
    assert_eq!(disconnected.reason, "disconnected by business logic");

    // Dropping the send batch returns global quota while the old peer's socket
    // is still held open and undrained. Another peer can immediately use it.
    let credit = rpc
        .reserve_credits(other.peer_id, other.session_id, 1)
        .unwrap()
        .pop()
        .unwrap();
    let sequence = rpc
        .install_read_fence(credit, wire::InstallReadFence::default())
        .unwrap();
    let request = healthy.receive();
    assert_eq!(request.sequence, sequence.get());
    healthy.send(&installed(&request));
    let response = next_response(&manager.rpc.incoming_responses());
    assert_eq!(response.peer_id, other.peer_id);
    assert_eq!(response.message, installed(&request));
    drop(response);
    drop(blocked);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn reserved_requests_and_a_full_peer_window_fit_during_tcp_backpressure() {
    let mut manager = Harness::new(RpcConfig {
        incoming_response_queue_capacity: 2,
        per_peer_response_queue_capacity: 2,
        per_peer_request_queue_capacity: 2,
        max_in_flight_requests: 1,
        max_frame_bytes: 8 * 1024 * 1024,
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(64 * 1024),
        ..config()
    });
    assert_eq!(manager.rpc.config().outgoing_queue_capacity().unwrap(), 4);
    let (mut peer, binding) = manager.register_with_capacity(11, 1);
    SockRef::from(&peer.stream)
        .set_recv_buffer_size(64 * 1024)
        .unwrap();
    let rpc = manager.rpc.client();
    let mut credits = rpc
        .reserve_credits(binding.peer_id, binding.session_id, 2)
        .unwrap();
    let first = rpc
        .install_read_fence(
            credits.pop().unwrap(),
            wire::InstallReadFence {
                object_id: Some(wire::ObjectId {
                    namespace: Vec::new(),
                    key: vec![7; 4 * 1024 * 1024],
                }),
                ..Default::default()
            },
        )
        .unwrap();
    // Observing the prefix without consuming it leaves the large write blocked.
    assert_eq!(peer.stream.peek(&mut [0]).unwrap(), 1);
    let second = rpc
        .install_read_fence(credits.pop().unwrap(), wire::InstallReadFence::default())
        .unwrap();
    // Both locally reserved requests and every reply in the peer's full window
    // must fit while the first write is blocked.
    for sequence in [101, 102] {
        peer.send(&wire::Message {
            session_id: binding.session_id.get(),
            sequence,
            payload: Some(wire::message::Payload::ClearRequest(
                wire::ClearRequest::default(),
            )),
        });
        let IncomingMessage::Clear(request) = next(&mut manager.incoming) else {
            panic!("expected Clear");
        };
        request
            .responder
            .respond(wire::ClearResponse::default())
            .unwrap();
    }
    assert_overloaded(rpc.reserve_credits(binding.peer_id, binding.session_id, 1));
    let large = peer.receive();
    assert_eq!(large.sequence, first.get());
    // The second local request is blocked by the in-flight limit. Replies bypass
    // it without waiting for the peer's acknowledgement of the large request.
    assert_eq!(peer.receive().sequence, 101);
    assert_eq!(peer.receive().sequence, 102);
    peer.send(&installed(&large));
    let queued = peer.receive();
    assert_eq!(queued.sequence, second.get());
    peer.send(&installed(&queued));
    let responses = manager.rpc.incoming_responses();
    let first_response = next_response(&responses);
    let second_response = next_response(&responses);
    assert_eq!(first_response.message.sequence, first.get());
    assert_eq!(second_response.message.sequence, second.get());
    assert_overloaded(rpc.reserve_credits(binding.peer_id, binding.session_id, 1));
    drop(first_response);
    drop(second_response);
    assert_eq!(
        rpc.reserve_credits(binding.peer_id, binding.session_id, 2)
            .unwrap()
            .len(),
        2
    );
    manager.rpc.shutdown().unwrap();
}
