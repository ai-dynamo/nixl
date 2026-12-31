// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frames that arrive together are delivered from one wake of the RPC thread.

#[path = "common/tcp_rpc.rs"]
mod common;

use std::io::Write as _;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use common::{Harness, SubmitRequest, TEST_TIMEOUT, expect_closed, next, next_response};
use nixl_store_manager::rpc::tcp::IncomingMessage;
use nixl_store_types::internal::RpcSessionId;
use nixl_store_types::manager_rpc::wire;
use prost::Message as _;

/// Gives consumer threads time to block before frames arrive, so tests
/// exercise wakeups. Tests pass without it but check less.
const SETTLE: Duration = Duration::from_millis(50);

/// Encodes all messages for a single socket write.
fn frames<'a>(messages: impl IntoIterator<Item = &'a wire::Message>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for message in messages {
        let length = u32::try_from(message.encoded_len()).unwrap();
        bytes.extend_from_slice(&length.to_be_bytes());
        message.encode(&mut bytes).unwrap();
    }
    bytes
}

fn clear(session: RpcSessionId, sequence: u64) -> wire::Message {
    wire::Message {
        session_id: session.get(),
        sequence,
        payload: Some(wire::message::Payload::ClearRequest(
            wire::ClearRequest::default(),
        )),
    }
}

fn installed(request: &wire::Message) -> wire::Message {
    wire::Message {
        session_id: request.session_id,
        sequence: request.sequence,
        payload: Some(wire::message::Payload::ReadFenceInstalled(
            wire::ReadFenceInstalled::default(),
        )),
    }
}

#[test]
fn requests_written_together_reach_a_blocked_consumer_in_wire_order() {
    const COUNT: u64 = 16;
    let mut manager = Harness::start();
    let (mut client, peer) = manager.register(11);
    let Harness {
        mut rpc,
        mut incoming,
        ..
    } = manager;
    let (sender, received) = mpsc::channel();
    let consumer = thread::spawn(move || {
        while let Some(message) = incoming.blocking_recv() {
            if sender.send(message).is_err() {
                break;
            }
        }
    });
    thread::sleep(SETTLE);
    let requests: Vec<_> = (1..=COUNT)
        .map(|sequence| clear(peer.session_id, sequence))
        .collect();
    client.stream.write_all(&frames(&requests)).unwrap();

    for sequence in 1..=COUNT {
        let message = received.recv_timeout(TEST_TIMEOUT).unwrap();
        let IncomingMessage::Clear(request) = message else {
            panic!("expected Clear request, got {message:?}");
        };
        assert_eq!(request.request_id.request_seq().get(), sequence);
        request
            .responder
            .respond(wire::ClearResponse {
                outcome: Some(wire::clear_response::Outcome::Completed(
                    wire::ClearCompleted {},
                )),
            })
            .unwrap();
    }
    for sequence in 1..=COUNT {
        assert_eq!(client.receive().sequence, sequence);
    }
    rpc.shutdown().unwrap();
    consumer.join().unwrap();
}

#[test]
fn responses_written_together_wake_every_blocked_response_consumer() {
    const COUNT: usize = 8;
    let mut manager = Harness::start();
    let (mut client, peer) = manager.register(11);
    let rpc = manager.rpc.client();
    for _ in 0..COUNT {
        rpc.submit_install_read_fence(
            peer.peer_id,
            peer.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    }
    let requests: Vec<_> = (0..COUNT).map(|_| client.receive()).collect();

    // Each consumer stops after half of the responses, so a single wakeup
    // for the whole batch would leave the other consumer asleep.
    let responses = manager.rpc.incoming_responses();
    let (sender, received) = mpsc::channel();
    let consumers: Vec<_> = (0..2)
        .map(|_| {
            let responses = responses.clone();
            let sender = sender.clone();
            thread::spawn(move || {
                for _ in 0..COUNT / 2 {
                    let sequence = responses
                        .blocking_recv()
                        .map(|response| response.message.sequence);
                    if sender.send(sequence).is_err() {
                        break;
                    }
                }
            })
        })
        .collect();
    thread::sleep(SETTLE);
    let replies: Vec<_> = requests.iter().map(installed).collect();
    client.stream.write_all(&frames(&replies)).unwrap();

    let mut sequences: Vec<_> = (0..COUNT)
        .map(|_| {
            received
                .recv_timeout(TEST_TIMEOUT)
                .unwrap()
                .expect("response before shutdown")
        })
        .collect();
    sequences.sort_unstable();
    let expected: Vec<_> = requests.iter().map(|request| request.sequence).collect();
    assert_eq!(sequences, expected);
    for consumer in consumers {
        consumer.join().unwrap();
    }
    manager.rpc.shutdown().unwrap();
}

#[test]
fn responses_before_an_invalid_frame_in_the_same_read_are_delivered() {
    let invalid: [fn(&wire::Message) -> wire::Message; 2] = [
        // Fails delivery: no request has this sequence.
        |request| wire::Message {
            sequence: request.sequence + 100,
            ..installed(request)
        },
        // Fails validation before delivery: wrong session.
        |request| wire::Message {
            session_id: request.session_id + 1,
            ..installed(request)
        },
    ];
    for invalid in invalid {
        let mut manager = Harness::start();
        let (mut client, peer) = manager.register(11);
        let rpc = manager.rpc.client();
        for _ in 0..2 {
            rpc.submit_install_read_fence(
                peer.peer_id,
                peer.session_id,
                wire::InstallReadFence::default(),
            )
            .unwrap();
        }
        let requests = [client.receive(), client.receive()];
        let replies = [
            installed(&requests[0]),
            installed(&requests[1]),
            invalid(&requests[1]),
        ];
        client.stream.write_all(&frames(&replies)).unwrap();

        let responses = manager.rpc.incoming_responses();
        for request in &requests {
            assert_eq!(next_response(&responses).message.sequence, request.sequence);
        }
        expect_closed(&mut client.stream);
        let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming) else {
            panic!("expected the connection to close");
        };
        assert_eq!(disconnected.session_id, peer.session_id);
        manager.rpc.shutdown().unwrap();
    }
}
