// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/tcp_rpc.rs"]
mod common;

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::net::SocketAddr;
use std::sync::mpsc;
use std::thread;

use common::SubmitRequest;
use common::{
    Client, TEST_TIMEOUT, config, expect_closed, expect_registered, next, next_response,
    registration, wait_result,
};
use nixl_store_manager::rpc::tcp::{
    IncomingMessage, IncomingQueue, Peer, Rpc, RpcConfig, RpcError,
};
use nixl_store_types::internal::{PeerId, RpcSessionId};
use nixl_store_types::manager_rpc::wire;

struct Queues {
    rpc: Rpc,
    incoming: Vec<IncomingQueue>,
    address: SocketAddr,
}

impl Queues {
    fn new(count: usize, max_clients: usize, window: usize) -> Self {
        let mut rpc = Rpc::new(RpcConfig {
            incoming_request_queue_count: count,
            max_connections: max_clients,
            per_peer_request_queue_capacity: window,
            ..config()
        })
        .unwrap();
        let incoming = rpc.take_incoming_requests().unwrap();
        assert_eq!(incoming.len(), count);
        assert!(rpc.take_incoming_requests().is_none());
        let address = rpc.start().unwrap();
        Self {
            rpc,
            incoming,
            address,
        }
    }

    fn register(&mut self, client_id: &str, peer_id: u64) -> (Client, Peer) {
        let mut client = Client::connect(self.address);
        client.send(&register(client_id));
        let index = queue_index(client_id, self.incoming.len());
        let IncomingMessage::Register(request) = next(&mut self.incoming[index]) else {
            panic!("registration did not reach its assigned queue");
        };
        assert_eq!(request.payload.client_id, client_id);
        let session_id = request.session_id;
        request.responder.accept(PeerId::new(peer_id)).unwrap();
        expect_registered(&client.receive(), peer_id, session_id.get());
        let IncomingMessage::Registered(peer) = next(&mut self.incoming[index]) else {
            panic!("registration completion changed queues");
        };
        assert_eq!(peer.peer_id, PeerId::new(peer_id));
        assert_eq!(peer.session_id, session_id);
        (client, peer)
    }

    fn assert_other_queues_empty(&mut self, index: usize) {
        for (other, queue) in self.incoming.iter_mut().enumerate() {
            if other != index {
                assert!(matches!(queue.try_recv(), Err(mpsc::TryRecvError::Empty)));
            }
        }
    }
}

fn queue_index(client_id: &str, count: usize) -> usize {
    let mut hash = DefaultHasher::new();
    client_id.hash(&mut hash);
    (hash.finish() % count as u64) as usize
}

fn client_for_queue(index: usize, count: usize) -> String {
    (0..)
        .map(|id| format!("1000000000,{id},queue-test"))
        .find(|client_id| queue_index(client_id, count) == index)
        .unwrap()
}

fn register(client_id: &str) -> wire::Message {
    let mut message = registration();
    let Some(wire::message::Payload::RegisterRequest(request)) = &mut message.payload else {
        unreachable!()
    };
    request.client_id = client_id.to_owned();
    message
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

fn reply_to_clear(message: IncomingMessage, peer: Peer, sequence: u64) {
    let IncomingMessage::Clear(request) = message else {
        panic!("expected a Clear request on the client's assigned queue");
    };
    assert_eq!(request.request_id.peer_id(), peer.peer_id);
    assert_eq!(request.request_id.session_id(), peer.session_id);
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

/// Fill every client's window on one queue while all Registered events remain
/// queued. A response on the independent response queue proves each burst was read.
fn fill_all_client_windows() -> (Queues, Vec<Client>, Vec<Peer>, usize) {
    let mut manager = Queues::new(3, 4, 3);
    let index = 2;
    let client_id = client_for_queue(index, manager.incoming.len());
    let mut clients: Vec<_> = (0..4).map(|_| Client::connect(manager.address)).collect();
    for client in &mut clients {
        client.send(&register(&client_id));
    }
    let mut pending = Vec::new();
    for _ in 0..clients.len() {
        let IncomingMessage::Register(request) = next(&mut manager.incoming[index]) else {
            panic!("expected registration before any business decision");
        };
        let client_index = clients
            .iter()
            .position(|client| client.stream.local_addr().unwrap() == request.remote_addr)
            .unwrap();
        pending.push((client_index, request));
    }
    let mut peers = vec![None; clients.len()];
    for (client_index, request) in pending {
        let peer = Peer {
            peer_id: PeerId::new(100 + client_index as u64),
            session_id: request.session_id,
            remote_addr: request.remote_addr,
        };
        request.responder.accept(peer.peer_id).unwrap();
        expect_registered(
            &clients[client_index].receive(),
            peer.peer_id.get(),
            peer.session_id.get(),
        );
        peers[client_index] = Some(peer);
    }
    let peers: Vec<_> = peers.into_iter().map(Option::unwrap).collect();
    let rpc = manager.rpc.client();
    let responses = manager.rpc.incoming_responses();
    for (client, peer) in clients.iter_mut().zip(&peers) {
        // Wire success can precede publishing the usable binding.
        let sequence = wait_result(|| {
            match rpc.submit_install_read_fence(
                peer.peer_id,
                peer.session_id,
                wire::InstallReadFence::default(),
            ) {
                Ok(sequence) => Ok(sequence),
                Err(RpcError::NotConnected) => Err(mpsc::TryRecvError::Empty),
                Err(error) => panic!("unexpected Manager request admission error: {error}"),
            }
        });
        assert_eq!(client.receive().sequence, sequence.get());
        for sequence in 1..=3 {
            client.send(&clear(peer.session_id, sequence));
        }
        let barrier = wire::Message {
            session_id: peer.session_id.get(),
            sequence: sequence.get(),
            payload: Some(wire::message::Payload::ReadFenceInstalled(
                wire::ReadFenceInstalled::default(),
            )),
        };
        client.send(&barrier);
        let response = next_response(&responses);
        assert_eq!(response.peer_id, peer.peer_id);
        assert_eq!(response.message, barrier);
    }
    assert_eq!(
        manager
            .rpc
            .config()
            .incoming_request_queue_capacity()
            .unwrap(),
        4 * (3 + 2)
    );
    manager.assert_other_queues_empty(index);
    (manager, clients, peers, index)
}

#[test]
fn all_clients_can_fill_one_queue_without_draining_registered_events() {
    let (mut manager, mut clients, peers, index) = fill_all_client_windows();
    let mut registered = HashSet::new();
    let mut requests = HashSet::new();
    for _ in 0..peers.len() * (3 + 1) {
        match next(&mut manager.incoming[index]) {
            IncomingMessage::Registered(peer) => {
                registered.insert(peer.peer_id);
            }
            IncomingMessage::Clear(request) => {
                let id = request.request_id;
                assert!(registered.contains(&id.peer_id()));
                let peer = peers
                    .iter()
                    .find(|peer| peer.peer_id == id.peer_id())
                    .unwrap();
                assert_eq!(id.session_id(), peer.session_id);
                assert!((1..=3).contains(&id.request_seq().get()));
                assert!(requests.insert((id.peer_id(), id.request_seq())));
                request
                    .responder
                    .respond(wire::ClearResponse::default())
                    .unwrap();
            }
            other => panic!("a legal full-window burst produced {other:?}"),
        }
    }
    assert_eq!(registered.len(), peers.len());
    assert_eq!(requests.len(), peers.len() * 3);
    for client in &mut clients {
        for sequence in 1..=3 {
            assert_eq!(client.receive().sequence, sequence);
        }
    }
    drop(clients);
    for _ in &peers {
        assert!(matches!(
            next(&mut manager.incoming[index]),
            IncomingMessage::Disconnected(_)
        ));
    }
    manager.rpc.shutdown().unwrap();
}

#[test]
fn disconnects_fit_after_all_windows_fill_and_return_slots_only_when_dequeued() {
    let (mut manager, clients, peers, index) = fill_all_client_windows();
    drop(clients);
    let rpc = manager.rpc.client();
    for peer in &peers {
        wait_result(
            || match rpc.reserve_credits(peer.peer_id, peer.session_id, 0) {
                Err(RpcError::NotConnected) => Ok(()),
                Ok(_) => Err(mpsc::TryRecvError::Empty),
                Err(error) => panic!("unexpected disconnect result: {error}"),
            },
        );
    }
    let client_id = client_for_queue(index, manager.incoming.len());
    let mut refused = Client::connect(manager.address);
    refused.send(&register(&client_id));
    expect_closed(&mut refused.stream);

    let mut registered = HashSet::new();
    let mut disconnected = HashSet::new();
    for _ in 0..peers.len() * 2 {
        match next(&mut manager.incoming[index]) {
            IncomingMessage::Registered(peer) => {
                registered.insert(peer.peer_id);
            }
            IncomingMessage::Disconnected(event) => {
                let peer = event.peer_id.unwrap();
                assert!(registered.contains(&peer));
                assert!(disconnected.insert(peer));
            }
            other => panic!("disconnect failed to purge pending request: {other:?}"),
        }
    }
    assert_eq!(disconnected, registered);
    assert_eq!(disconnected.len(), peers.len());
    assert!(matches!(
        manager.incoming[index].try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    let (_retry, _) = manager.register(&client_id, 150);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn each_client_keeps_its_queue_for_registration_requests_and_reconnects() {
    let mut manager = Queues::new(4, 16, 2);
    for index in 0..manager.incoming.len() {
        let client_id = client_for_queue(index, manager.incoming.len());
        let (mut client, peer) = manager.register(&client_id, 100 + index as u64);
        client.send(&clear(peer.session_id, 21));
        client.send(&clear(peer.session_id, 22));
        for sequence in [21, 22] {
            reply_to_clear(next(&mut manager.incoming[index]), peer, sequence);
            assert_eq!(client.receive().sequence, sequence);
        }
        manager.assert_other_queues_empty(index);
        drop(client);
        let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming[index]) else {
            panic!("disconnect changed queues");
        };
        assert_eq!(disconnected.peer_id, Some(peer.peer_id));
        assert_eq!(disconnected.session_id, peer.session_id);

        // Affinity follows client_id, even when registration assigns a new peer/session.
        let (mut reconnected, after) = manager.register(&client_id, 200 + index as u64);
        assert_ne!(after.peer_id, peer.peer_id);
        assert_ne!(after.session_id, peer.session_id);
        reconnected.send(&clear(after.session_id, 31));
        reply_to_clear(next(&mut manager.incoming[index]), after, 31);
        assert_eq!(reconnected.receive().sequence, 31);
        manager.assert_other_queues_empty(index);
        drop(reconnected);
        assert!(matches!(
            next(&mut manager.incoming[index]),
            IncomingMessage::Disconnected(_)
        ));
    }
    manager.rpc.shutdown().unwrap();
}

#[test]
fn undrained_disconnects_refuse_registration_only_on_their_assigned_queue() {
    let mut manager = Queues::new(2, 2, 1);
    let first_id = client_for_queue(0, 2);
    let other_id = client_for_queue(1, 2);
    let (mut first, peer) = manager.register(&first_id, 51);
    let (mut second, second_peer) = manager.register(&first_id, 52);
    // Each peer exceeds its fixed window. Both disconnect events remain queued,
    // retaining the two client slots after their TCP connections have closed.
    first.send(&clear(peer.session_id, 1));
    first.send(&clear(peer.session_id, 2));
    second.send(&clear(second_peer.session_id, 1));
    second.send(&clear(second_peer.session_id, 2));
    expect_closed(&mut first.stream);
    expect_closed(&mut second.stream);

    let mut rejected = Client::connect(manager.address);
    rejected.send(&register(&first_id));
    expect_closed(&mut rejected.stream);

    // The other queue has independent client slots despite the queued history.
    let (mut other, other_peer) = manager.register(&other_id, 53);
    other.send(&clear(other_peer.session_id, 9));
    reply_to_clear(next(&mut manager.incoming[1]), other_peer, 9);
    assert_eq!(other.receive().sequence, 9);

    let disconnected: HashSet<_> = (0..2)
        .map(|_| {
            let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming[0]) else {
                panic!("the overflowing connection lost its disconnect notification");
            };
            disconnected.peer_id.unwrap()
        })
        .collect();
    assert_eq!(
        disconnected,
        HashSet::from([peer.peer_id, second_peer.peer_id])
    );
    assert!(matches!(
        manager.incoming[0].try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));

    // The rejected registration never entered business logic and added no event.
    // Draining the original disconnect lets the same client retry normally.
    let (mut retry, _) = manager.register(&first_id, 54);
    manager.rpc.shutdown().unwrap();
    expect_closed(&mut retry.stream);
    expect_closed(&mut other.stream);
}

#[test]
fn replacing_a_peer_on_another_queue_cleans_only_the_old_connection() {
    let mut manager = Queues::new(2, 2, 2);
    let old_id = client_for_queue(0, 2);
    let new_id = client_for_queue(1, 2);
    let (mut old, before) = manager.register(&old_id, 51);
    old.send(&clear(before.session_id, 1));
    let IncomingMessage::Clear(held) = next(&mut manager.incoming[0]) else {
        panic!("expected the old connection's first request");
    };

    let sequence = manager
        .rpc
        .client()
        .submit_install_read_fence(
            before.peer_id,
            before.session_id,
            wire::InstallReadFence::default(),
        )
        .unwrap();
    let fence = old.receive();
    assert_eq!(fence.sequence, sequence.get());
    old.send(&clear(before.session_id, 2));
    let responses = manager.rpc.incoming_responses();
    let fence_response = wire::Message {
        session_id: before.session_id.get(),
        sequence: fence.sequence,
        payload: Some(wire::message::Payload::ReadFenceInstalled(
            wire::ReadFenceInstalled::default(),
        )),
    };
    old.send(&fence_response);
    // Receiving this later frame proves the second Clear is queued before replacement.
    assert_eq!(next_response(&responses).message, fence_response);

    let (mut new, after) = manager.register(&new_id, before.peer_id.get());
    assert_eq!(after.peer_id, before.peer_id);
    assert_ne!(after.session_id, before.session_id);
    expect_closed(&mut old.stream);
    let IncomingMessage::Disconnected(disconnected) = next(&mut manager.incoming[0]) else {
        panic!("replacement did not purge the old connection's queued request");
    };
    assert_eq!(disconnected.peer_id, Some(before.peer_id));
    assert_eq!(disconnected.session_id, before.session_id);
    assert!(!held.responder.is_valid());
    assert!(matches!(
        held.responder.respond(wire::ClearResponse::default()),
        Err(RpcError::StaleSession { .. } | RpcError::NotConnected)
    ));
    assert!(matches!(
        manager.incoming[0].try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));

    // Old-socket cleanup and a stale reply must leave the replacement usable.
    new.send(&clear(after.session_id, 3));
    reply_to_clear(next(&mut manager.incoming[1]), after, 3);
    assert_eq!(new.receive().sequence, 3);

    // Dequeuing the old disconnect returns its queue's client slot.
    let (mut another, peer) = manager.register(&old_id, 52);
    another.send(&clear(peer.session_id, 4));
    reply_to_clear(next(&mut manager.incoming[0]), peer, 4);
    assert_eq!(another.receive().sequence, 4);
    manager.rpc.shutdown().unwrap();
}

#[test]
fn shutdown_wakes_blocking_consumers_on_every_request_queue() {
    let mut manager = Queues::new(3, 2, 1);
    let (ready, ready_received) = mpsc::channel();
    let (done, done_received) = mpsc::channel();
    let consumers: Vec<_> = manager
        .incoming
        .drain(..)
        .map(|mut queue| {
            let ready = ready.clone();
            let done = done.clone();
            thread::spawn(move || {
                ready.send(()).unwrap();
                done.send(queue.blocking_recv().is_none()).unwrap();
            })
        })
        .collect();
    for _ in &consumers {
        ready_received.recv_timeout(TEST_TIMEOUT).unwrap();
    }
    manager.rpc.shutdown().unwrap();
    for _ in &consumers {
        assert!(done_received.recv_timeout(TEST_TIMEOUT).unwrap());
    }
    for consumer in consumers {
        consumer.join().unwrap();
    }
}
