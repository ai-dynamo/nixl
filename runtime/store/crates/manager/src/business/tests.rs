// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Mutex as StdMutex;
use std::sync::mpsc::TryRecvError;
use std::thread;
use std::time::{Duration, Instant};

use nixl_store_rpc::{FrameReader, OutgoingFrame, ReadProgress};
use nixl_store_types::api::{IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationSerial, ClearResponse, CommitResponse, FenceOwner,
    FenceResolution, InstallReadFence, ObjectId, PeerId, PoolEpoch, ReadFenceInstalled,
    ReadFenceKind, ReadFenceResolved, ReleaseAuthorization, RequestSeq, ResolveReadFence,
    RpcSessionId, SegmentId, SegmentRef, SlotRef,
};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};
use wire::GenericResponseCode as Code;
use wire::message::Payload;

use super::*;
use crate::outbound::ManagerOutbound as Out;
use crate::rpc::tcp::IncomingQueue;
use crate::slot_table::{CommitSource, MutationId, ResolvedSlot};

const TIMEOUT: Duration = Duration::from_secs(5);
const LIMITS: IdentifierLimits = IdentifierLimits::new(256, 256);

fn domain_obj(key: &[u8]) -> ObjectId {
    ObjectId::new(
        Namespace::try_new(b"ns", LIMITS).unwrap(),
        Key::try_new(key, LIMITS).unwrap(),
    )
}

fn wire_obj(key: &[u8]) -> wire::ObjectId {
    wire::ObjectId {
        namespace: b"ns".to_vec(),
        key: key.to_vec(),
    }
}

fn owner_id(seq: u64) -> FenceOwner {
    FenceOwner::new(PeerId::new(10), RpcSessionId::new(10), RequestSeq::new(seq))
}

fn local_slot(peer_id: PeerId, idx: u64) -> SlotRef {
    SlotRef::new(
        SegmentRef::new(
            peer_id,
            SegmentId::try_new(1, AllocationAuthority::NsClient).unwrap(),
        ),
        PoolEpoch::INITIAL,
        AllocationSerial::new(idx + 1),
    )
}

struct FakePeer {
    stream: TcpStream,
    reader: FrameReader,
    peer_id: PeerId,
    session_id: RpcSessionId,
    next_seq: u64,
}

impl FakePeer {
    fn connect(addr: SocketAddr, client_id: &str) -> Self {
        let stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(TIMEOUT)).unwrap();
        let mut peer = Self {
            stream,
            reader: FrameReader::new(1024 * 1024).unwrap(),
            peer_id: PeerId::new(0),
            session_id: RpcSessionId::new(0),
            next_seq: 1,
        };
        peer.send_raw(wire::Message {
            session_id: 0,
            sequence: 0,
            payload: Some(Payload::RegisterRequest(wire::RegisterRequest {
                protocol_version: u32::from(PROTOCOL_VERSION.get()),
                client_id: client_id.to_owned(),
                incoming_request_queue_capacity: 64,
                max_frame_bytes: 1024 * 1024,
                ..Default::default()
            })),
        });
        peer
    }

    fn finish_register(&mut self) {
        let msg = self.recv();
        let Some(Payload::RegisterResponse(resp)) = msg.payload else {
            panic!("expected RegisterResponse, got {:?}", msg.payload);
        };
        let Some(wire::register_response::Outcome::Registered(reg)) = resp.outcome else {
            panic!("expected Registered, got {:?}", resp.outcome);
        };
        self.peer_id = PeerId::new(reg.peer_id);
        self.session_id = RpcSessionId::new(reg.session_id);
    }

    fn send_raw(&mut self, msg: wire::Message) {
        let mut frame = OutgoingFrame::encode(&msg, 1024 * 1024).unwrap();
        while !frame.is_complete() {
            frame.write_with(|bytes| self.stream.write(bytes)).unwrap();
        }
    }

    fn send(&mut self, seq: u64, payload: Payload) {
        self.send_raw(wire::Message {
            session_id: self.session_id.get(),
            sequence: seq,
            payload: Some(payload),
        });
    }

    fn send_req(&mut self, payload: Payload) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.send(seq, payload);
        seq
    }

    fn recv(&mut self) -> wire::Message {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            match self
                .reader
                .read_with(|bytes| self.stream.read(bytes))
                .unwrap()
            {
                ReadProgress::Message(msg) => return msg,
                ReadProgress::WouldBlock => {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for wire frame"
                    );
                }
                ReadProgress::Closed => panic!("peer stream closed unexpectedly"),
            }
        }
    }

    fn recv_install(&mut self) -> (u64, wire::InstallReadFence) {
        let msg = self.recv();
        let Some(Payload::InstallReadFence(f)) = msg.payload else {
            panic!("expected InstallReadFence, got {:?}", msg.payload);
        };
        (msg.sequence, f)
    }

    fn reply_installed(&mut self, seq: u64, f: wire::InstallReadFence) {
        self.send(
            seq,
            Payload::ReadFenceInstalled(wire::ReadFenceInstalled {
                fence_owner: f.fence_owner,
                object_id: f.object_id,
                old_slot_ref: f.old_slot_ref,
            }),
        );
    }

    fn recv_resolve_and_reply(&mut self) -> wire::ResolveReadFence {
        let msg = self.recv();
        let Some(Payload::ResolveReadFence(r)) = msg.payload else {
            panic!("expected ResolveReadFence, got {:?}", msg.payload);
        };
        self.send(
            msg.sequence,
            Payload::ReadFenceResolved(wire::ReadFenceResolved {
                fence_owner: r.fence_owner,
                object_id: r.object_id.clone(),
            }),
        );
        r
    }

    fn ack(&mut self, seq: u64, code: Code) {
        self.send(
            seq,
            Payload::GenericResponse(wire::GenericResponse {
                code: code as i32,
                reason: String::new(),
            }),
        );
    }

    /// Round-trips an empty `Completion` through `OutboundActor` as a FIFO barrier.
    fn sync_actor(&mut self) {
        let barrier = self.send_req(Payload::Completion(wire::CompletionNotif::default()));
        let response = self.recv();
        assert_eq!(response.sequence, barrier);
        assert_eq!(
            response.payload,
            Some(Payload::GenericResponse(success_response()))
        );
    }
}

#[derive(Default)]
struct RecordingService {
    events: StdMutex<Vec<&'static str>>,
}

impl ClientMessageHandler for RecordingService {
    fn handle_start_put(
        &self,
        _context: RequestContext,
        _request: nixl_store_types::internal::StartPutRequest,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) -> nixl_store_types::internal::StartPutResponse {
        unreachable!()
    }

    fn handle_commit(
        &self,
        _context: RequestContext,
        _request: nixl_store_types::internal::CommitRequest,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        unreachable!()
    }

    fn handle_abort_put(
        &self,
        _context: RequestContext,
        _request: nixl_store_types::internal::AbortPutRequest,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) -> nixl_store_types::internal::AbortPutResponse {
        unreachable!()
    }

    fn handle_start_get(
        &self,
        _context: RequestContext,
        _request: nixl_store_types::internal::StartGetRequest,
    ) -> nixl_store_types::internal::StartGetResponse {
        unreachable!()
    }

    fn handle_size_query(
        &self,
        _context: RequestContext,
        _request: nixl_store_types::internal::SizeQueryRequest,
    ) -> nixl_store_types::internal::SizeQueryResponse {
        unreachable!()
    }

    fn handle_stable_metadata_query(
        &self,
        _context: RequestContext,
        _request: nixl_store_types::internal::StableMetadataQueryRequest,
    ) -> nixl_store_types::internal::StableMetadataQueryResponse {
        unreachable!()
    }

    fn handle_completion(
        &self,
        _notification: nixl_store_types::internal::CompletionNotif,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        unreachable!()
    }

    fn handle_clear(
        &self,
        _context: RequestContext,
        _request: nixl_store_types::internal::ClearRequest,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        unreachable!()
    }

    fn handle_read_fence_installed(
        &self,
        _from_peer: PeerId,
        _installed: ReadFenceInstalled,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        self.events.lock().unwrap().push("installed");
    }

    fn handle_read_fence_install_failed(
        &self,
        _from_peer: PeerId,
        _fence: &InstallReadFence,
        _error: ClearRpcError,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        self.events.lock().unwrap().push("install_failed");
    }

    fn handle_read_fence_resolved(
        &self,
        _from_peer: PeerId,
        _resolved: ReadFenceResolved,
        _emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        self.events.lock().unwrap().push("resolved");
    }

    fn handle_register(
        &self,
        _session: RpcSessionId,
        _request: nixl_store_types::internal::RegisterRequest,
    ) -> RegisterResponse {
        unreachable!()
    }

    fn activate_peer(&self, _peer_id: PeerId) -> Result<(), crate::rpc::ActivationError> {
        unreachable!()
    }

    fn abort_registration(&self, _peer_id: PeerId) {
        unreachable!()
    }
}

struct ActorHarness {
    rpc: Rpc,
    addr: SocketAddr,
    reqs: IncomingQueue,
    resps: ResponseQueue,
    actor: OutboundActor,
    service: RecordingService,
}

/// Polls a non-blocking queue receiver until an item arrives or `TIMEOUT` elapses.
fn recv_with_deadline<T>(
    mut try_recv: impl FnMut() -> Result<T, TryRecvError>,
    expected: &str,
) -> T {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match try_recv() {
            Ok(item) => return item,
            Err(TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for {expected}"
                );
                thread::sleep(Duration::from_millis(1));
            }
            Err(TryRecvError::Disconnected) => {
                panic!("queue closed while waiting for {expected}");
            }
        }
    }
}

impl ActorHarness {
    fn new(wire_credits: usize) -> Self {
        let mut cfg = RpcConfig::new("127.0.0.1:0".parse().unwrap());
        cfg.incoming_response_queue_capacity = wire_credits;
        cfg.per_peer_response_queue_capacity = wire_credits;
        let mut rpc = Rpc::new(cfg).unwrap();
        let reqs = rpc.take_incoming_requests().unwrap().pop().unwrap();
        let resps = rpc.incoming_responses();
        let client = rpc.client();
        let addr = rpc.start().unwrap();
        Self {
            rpc,
            addr,
            reqs,
            resps,
            actor: OutboundActor::new(client),
            service: RecordingService::default(),
        }
    }

    fn recv_req(&mut self, expected: &str) -> IncomingMessage {
        recv_with_deadline(|| self.reqs.try_recv(), expected)
    }

    fn peer(&mut self, id: u64) -> FakePeer {
        let mut p = FakePeer::connect(self.addr, &format!("p{id}"));
        let IncomingMessage::Register(reg) = self.recv_req("Register") else {
            panic!("expected Register");
        };
        reg.responder.accept(PeerId::new(id)).unwrap();
        let IncomingMessage::Registered(active) = self.recv_req("Registered") else {
            panic!("expected Registered");
        };
        self.actor
            .handle_event(OutboundEvent::RegisterPeer(
                active.peer_id,
                active.session_id,
            ))
            .unwrap();
        p.finish_register();
        p
    }

    fn drive_one_response(&mut self) {
        let resp = recv_with_deadline(|| self.resps.try_recv(), "ResponseQueue reply");
        self.actor
            .handle_response(resp, &self.service, LIMITS, &mut |_| {})
            .unwrap();
    }

    fn install(&mut self, seq: u64, key: &[u8], slot: SlotRef) {
        self.actor
            .handle_action(Out::InstallReadFence(InstallReadFence::new(
                owner_id(seq),
                domain_obj(key),
                slot,
                ReadFenceKind::Hold,
            )))
            .unwrap();
    }

    fn resolve(&mut self, peer_id: PeerId, seq: u64, key: &[u8], res: FenceResolution) {
        self.actor
            .handle_action(Out::ResolveReadFence(ResolveReadFence::new(
                owner_id(seq),
                domain_obj(key),
                local_slot(peer_id, seq),
                res,
            )))
            .unwrap();
    }

    fn release(&mut self, slot: SlotRef) {
        self.actor
            .handle_action(Out::AuthorizeLocalRelease(ReleaseAuthorization::new(slot)))
            .unwrap();
    }

    fn complete_install(&mut self, peer: &mut FakePeer, seq: u64) {
        let (wire_seq, f) = peer.recv_install();
        assert_eq!(f.fence_owner.as_ref().unwrap().request_seq, seq);
        peer.reply_installed(wire_seq, f);
        self.drive_one_response();
    }

    fn complete_resolve(&mut self, peer: &mut FakePeer, seq: u64) {
        let r = peer.recv_resolve_and_reply();
        assert_eq!(r.fence_owner.as_ref().unwrap().request_seq, seq);
        self.drive_one_response();
    }

    fn complete_release(&mut self, peer: &mut FakePeer) {
        let msg = peer.recv();
        assert!(matches!(
            msg.payload,
            Some(Payload::ReleaseAuthorization(_))
        ));
        peer.ack(msg.sequence, Code::Success);
        self.drive_one_response();
    }

    fn shutdown_assert_idle(mut self) {
        assert!(self.actor.in_flight.is_empty());
        assert!(self.actor.peer_queues.is_empty());
        assert!(self.actor.pending_peers.is_empty());
        assert!(self.actor.pending_clears.is_empty());
        assert!(self.actor.pending_commits.is_empty());
        self.rpc.shutdown().unwrap();
    }
}

#[test]
fn actor_routes_sync_and_deferred_clear_and_commit_replies_in_order() {
    let mut h = ActorHarness::new(16);
    let mut peer = h.peer(1);
    let slot = local_slot(peer.peer_id, 1);

    // 1. Unregistered peer rejects outbound actions until re-registered.
    h.actor
        .handle_event(OutboundEvent::UnregisterPeer(peer.peer_id, peer.session_id))
        .unwrap();
    assert!(
        h.actor
            .handle_action(Out::InstallReadFence(InstallReadFence::new(
                owner_id(1),
                domain_obj(b"u"),
                slot,
                ReadFenceKind::Hold,
            )))
            .is_err()
    );
    h.actor
        .handle_event(OutboundEvent::RegisterPeer(peer.peer_id, peer.session_id))
        .unwrap();

    // 2. The actor queues a synchronous typed reply.
    let get_seq = peer.send_req(Payload::StartGetRequest(wire::StartGetRequest {
        object_id: Some(wire_obj(b"s")),
        ..Default::default()
    }));
    let IncomingMessage::StartGet(get_req) = h.recv_req("StartGet") else {
        panic!("expected StartGet");
    };
    let rejected = wire::StartGetRejectionCode::MissingKey as i32;
    h.actor
        .handle_event(OutboundEvent::Reply(PendingReply::StartGet(
            get_req.responder,
            Ok(wire::StartGetResponse {
                outcome: Some(wire::start_get_response::Outcome::Rejected(rejected)),
            }),
        )))
        .unwrap();
    let msg = peer.recv();
    assert_eq!(msg.sequence, get_seq);
    assert_eq!(
        msg.payload,
        Some(Payload::StartGetResponse(wire::StartGetResponse {
            outcome: Some(wire::start_get_response::Outcome::Rejected(rejected)),
        }))
    );

    // 3. Parked Clear delivers its answer before follow-up ReleaseAuthorization.
    let clear_seq = peer.send_req(Payload::ClearRequest(wire::ClearRequest {
        object_id: Some(wire_obj(b"k1")),
    }));
    let IncomingMessage::Clear(clear_req) = h.recv_req("Clear") else {
        panic!("expected Clear");
    };
    let clear_ctx = clear_req.request_id;
    h.actor
        .handle_event(OutboundEvent::ParkClear(clear_ctx, clear_req.responder))
        .unwrap();
    h.actor
        .handle_action(Out::ClearResponse {
            context: clear_ctx,
            response: ClearResponse::Completed,
        })
        .unwrap();
    h.release(slot);
    let clear_reply = peer.recv();
    assert_eq!(clear_reply.sequence, clear_seq);
    assert!(matches!(
        clear_reply.payload,
        Some(Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(_)),
        }))
    ));
    h.complete_release(&mut peer);

    // 4. Parked Commit delivers CommitResponse before follow-up ResolveReadFence + ReleaseAuthorization.
    let slot2 = local_slot(peer.peer_id, 2);
    let commit_seq = peer.send_req(Payload::CommitRequest(wire::CommitRequest {
        object_id: Some(wire_obj(b"k2")),
        slot_ref: Some(convert::slot_ref_to_wire(slot2)),
        mutation_request_seq: 99,
        base_version: None,
    }));
    let IncomingMessage::Commit(commit_req) = h.recv_req("Commit") else {
        panic!("expected Commit");
    };
    let commit_ctx = commit_req.request_id;
    h.actor
        .handle_event(OutboundEvent::ParkCommit(commit_ctx, commit_req.responder))
        .unwrap();
    h.actor
        .handle_action(Out::CommitResponse {
            context: commit_ctx,
            response: CommitResponse::Committed { publish: None },
        })
        .unwrap();
    h.resolve(peer.peer_id, 20, b"k2", FenceResolution::RemoveOld);
    h.release(slot2);

    let commit_reply = peer.recv();
    assert_eq!(commit_reply.sequence, commit_seq);
    assert!(matches!(
        commit_reply.payload,
        Some(Payload::CommitResponse(_))
    ));
    h.complete_resolve(&mut peer, 20);
    h.complete_release(&mut peer);
    assert_eq!(h.service.events.lock().unwrap().as_slice(), &["resolved"]);
    h.shutdown_assert_idle();
}

#[test]
fn actor_dispatches_one_wire_credit_at_a_time_and_flushes_round_robin() {
    let mut h = ActorHarness::new(1);
    let mut peer_a = h.peer(1);
    let mut peer_b = h.peer(2);
    let [slot_a1, slot_a2, slot_a3] = [1, 2, 3].map(|i| local_slot(peer_a.peer_id, i));
    let [slot_b1, slot_b2] = [1, 2].map(|i| local_slot(peer_b.peer_id, i));

    // Only 1 wire credit: a1 sends immediately; a2, b1, a3, b2 wait in per-peer FIFO queues.
    h.install(1, b"a1", slot_a1);
    h.install(2, b"a2", slot_a2);
    h.install(3, b"b1", slot_b1);
    h.install(4, b"a3", slot_a3);
    h.install(5, b"b2", slot_b2);

    // Replies return the credit and flush round-robin: a2 -> b1 -> a3 -> b2.
    h.complete_install(&mut peer_a, 1);
    // Reject a2 to verify install_failed still returns the credit and advances to b1.
    let (seq2, f2) = peer_a.recv_install();
    assert_eq!(f2.fence_owner.as_ref().unwrap().request_seq, 2);
    peer_a.ack(seq2, Code::Failure);
    h.drive_one_response();

    h.complete_install(&mut peer_b, 3);
    h.complete_install(&mut peer_a, 4);
    h.complete_install(&mut peer_b, 5);

    // Resolve and drain a1 over the single credit.
    h.resolve(peer_a.peer_id, 1, b"a1", FenceResolution::RemoveOld);
    h.release(slot_a1);
    h.complete_resolve(&mut peer_a, 1);
    h.complete_release(&mut peer_a);

    assert_eq!(
        h.service.events.lock().unwrap().as_slice(),
        &[
            "installed",
            "install_failed",
            "installed",
            "installed",
            "installed",
            "resolved",
        ]
    );
    h.shutdown_assert_idle();
}

#[test]
fn query_replies_overtake_a_held_actor_reply() {
    let mut harness = ActorHarness::new(1);
    let mut peer = harness.peer(1);
    let ActorHarness {
        rpc,
        mut reqs,
        mut actor,
        ..
    } = harness;
    // Drive the actor manually so its reply stays pending until both queries reply.
    let (outbound_tx, mut outbound_rx) = mpsc::unbounded_channel();
    let config = ManagerConfig::default();
    let shared = Shared::new(
        ManagerService::from_config(config).unwrap(),
        config.identifier_limits,
        rpc,
        outbound_tx,
    );
    let completion_seq = peer.send_req(Payload::Completion(wire::CompletionNotif::default()));
    let size_seq = peer.send_req(Payload::SizeQueryRequest(wire::SizeQueryRequest {
        object_id: Some(wire_obj(b"missing")),
    }));
    let metadata_seq = peer.send_req(Payload::StableMetadataQueryRequest(
        wire::StableMetadataQueryRequest {
            peer_id: peer.peer_id.get(),
            segment_id: Some(wire::SegmentId {
                id: 1,
                allocation_authority: wire::AllocationAuthority::Manager as i32,
            }),
        },
    ));

    for name in ["Completion", "SizeQuery", "StableMetadataQuery"] {
        let request = recv_with_deadline(|| reqs.try_recv(), name);
        shared.handle(request).unwrap();
    }
    let held_reply = outbound_rx
        .try_recv()
        .expect("completion reply must go through the actor");
    assert!(matches!(
        outbound_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    let size = peer.recv();
    assert_eq!(size.sequence, size_seq);
    assert!(matches!(size.payload,
        Some(Payload::SizeQueryResponse(wire::SizeQueryResponse {
            outcome: Some(wire::size_query_response::Outcome::Rejected(rejected)),
        })) if rejected.code == wire::SizeQueryRejectionCode::MissingKey as i32));
    let metadata = peer.recv();
    assert_eq!(metadata.sequence, metadata_seq);
    assert!(matches!(metadata.payload,
        Some(Payload::StableMetadataQueryResponse(wire::StableMetadataQueryResponse {
            outcome: Some(wire::stable_metadata_query_response::Outcome::Rejected(rejected)),
        })) if rejected.code == wire::StableMetadataQueryRejectionCode::UnknownSegment as i32));
    actor.handle_event(held_reply).unwrap();
    let completion = peer.recv();
    assert_eq!(completion.sequence, completion_seq);
    assert_eq!(
        completion.payload,
        Some(Payload::GenericResponse(success_response()))
    );
}

#[test]
fn manager_end_to_end_mpsc_outbound_single_credit_and_fatal_mismatch() {
    let mut rpc_cfg = RpcConfig::new("127.0.0.1:0".parse().unwrap());
    rpc_cfg.incoming_response_queue_capacity = 1;
    rpc_cfg.per_peer_response_queue_capacity = 1;
    let mut manager = Manager::start(rpc_cfg, ManagerConfig::default()).unwrap();
    let failure = manager.failure();

    let mut owner = FakePeer::connect(manager.local_addr(), "owner");
    owner.finish_register();
    // A round trip through the actor proves it has processed RegisterPeer.
    owner.sync_actor();

    let slot = local_slot(owner.peer_id, 1);
    let key = domain_obj(b"k");

    // 1. Failed InstallReadFence is routed to service and returns the credit without stopping Manager.
    manager
        .shared
        .send_outbound(OutboundEvent::Action(Out::InstallReadFence(
            InstallReadFence::new(owner_id(1), key.clone(), slot, ReadFenceKind::Hold),
        )))
        .unwrap();
    let (seq1, _) = owner.recv_install();
    owner.ack(seq1, Code::Failure);

    // 2. Full fence + RemoveOld + ReleaseAuthorization round-trip over 1 wire credit.
    manager
        .shared
        .send_outbound(OutboundEvent::Action(Out::InstallReadFence(
            InstallReadFence::new(owner_id(2), key.clone(), slot, ReadFenceKind::Hold),
        )))
        .unwrap();
    let (seq2, inst2) = owner.recv_install();
    owner.reply_installed(seq2, inst2);

    manager
        .shared
        .send_outbound(OutboundEvent::Action(Out::ResolveReadFence(
            ResolveReadFence::new(owner_id(2), key.clone(), slot, FenceResolution::RemoveOld),
        )))
        .unwrap();
    manager
        .shared
        .send_outbound(OutboundEvent::Action(Out::AuthorizeLocalRelease(
            ReleaseAuthorization::new(slot),
        )))
        .unwrap();
    assert_eq!(
        owner
            .recv_resolve_and_reply()
            .fence_owner
            .unwrap()
            .request_seq,
        2
    );
    let rel = owner.recv();
    assert!(matches!(
        rel.payload,
        Some(Payload::ReleaseAuthorization(_))
    ));
    owner.ack(rel.sequence, Code::Success);
    assert!(failure.borrow().is_none());

    // 3. Mismatched ReadFenceInstalled stops Manager with a fatal error.
    let slot2 = local_slot(owner.peer_id, 2);
    manager
        .shared
        .send_outbound(OutboundEvent::Action(Out::InstallReadFence(
            InstallReadFence::new(owner_id(3), key, slot2, ReadFenceKind::Hold),
        )))
        .unwrap();
    let (seq3, mut inst3) = owner.recv_install();
    inst3.fence_owner.as_mut().unwrap().request_seq = 999;
    owner.reply_installed(seq3, inst3);
    let deadline = Instant::now() + TIMEOUT;
    while failure.borrow().is_none() {
        assert!(Instant::now() < deadline, "mismatched reply did not fail");
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        failure
            .borrow()
            .as_deref()
            .unwrap()
            .contains("mismatched ReadFenceInstalled")
    );
    manager.shutdown().unwrap();
}

#[test]
fn local_clear_waits_for_read_fence_and_handles_rejection_and_completion() {
    let mut manager = Manager::start(
        RpcConfig::new("127.0.0.1:0".parse().unwrap()),
        ManagerConfig::default(),
    )
    .unwrap();
    let failure = manager.failure();

    let mut owner = FakePeer::connect(manager.local_addr(), "owner");
    owner.finish_register();
    let mut requester = FakePeer::connect(manager.local_addr(), "requester");
    requester.finish_register();

    // Sync both peers through OutboundActor so RegisterPeer has been processed
    // and SlotTable has activated both peers before provisioning a Local slot.
    owner.sync_actor();
    requester.sync_actor();

    // Provision a published Local binding hosted by `owner`.
    const KEY: &[u8] = b"local-clear-key";
    let key = domain_obj(KEY);
    let resolved = ResolvedSlot::new(
        SlotRef::new(
            SegmentRef::new(
                owner.peer_id,
                SegmentId::try_new(1, AllocationAuthority::NsClient).unwrap(),
            ),
            PoolEpoch::INITIAL,
            AllocationSerial::new(1),
        ),
        0,
        64,
    );
    let put_id = MutationId::new(owner.peer_id, owner.session_id, RequestSeq::new(1));
    let slot_ref = manager
        .shared
        .service
        .slot_table()
        .begin_put_with_slot(key.clone(), put_id, resolved, 16)
        .unwrap();
    manager
        .shared
        .service
        .slot_table()
        .commit_mutation(
            &key,
            put_id,
            slot_ref,
            None,
            None,
            CommitSource::Request,
            |_| {},
        )
        .unwrap();

    // 1. Clear stays pending while owner withholds InstallReadFence, and a
    //    rejected fence returns a typed ClearResponse::Rejected.
    let clear1_seq = requester.send_req(Payload::ClearRequest(wire::ClearRequest {
        object_id: Some(wire_obj(KEY)),
    }));
    let (fence1_seq, fence1) = owner.recv_install();
    assert_eq!(fence1.kind, wire::ReadFenceKind::Remove as i32);
    assert_eq!(
        fence1.old_slot_ref,
        Some(convert::slot_ref_to_wire(slot_ref))
    );

    // An actor-routed Completion proves Clear is still parked, and SizeQuery
    // confirms the binding is still live while owner withholds InstallReadFence.
    requester.sync_actor();
    let sq1_seq = requester.send_req(Payload::SizeQueryRequest(wire::SizeQueryRequest {
        object_id: Some(wire_obj(KEY)),
    }));
    let sq1 = requester.recv();
    assert_eq!(sq1.sequence, sq1_seq);
    assert!(matches!(
        sq1.payload,
        Some(Payload::SizeQueryResponse(wire::SizeQueryResponse {
            outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                value_length: 16,
            })),
        }))
    ));

    owner.ack(fence1_seq, Code::Failure);
    let clear1_resp = requester.recv();
    assert_eq!(clear1_resp.sequence, clear1_seq);
    assert!(matches!(
        clear1_resp.payload,
        Some(Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Rejected(wire::ClearRejected {
                code,
            })),
        })) if code == wire::ClearRejectionCode::Internal as i32
    ));

    // 2. A retry stays pending until ReadFenceInstalled, then answers
    //    ClearResponse::Completed and authorizes releasing the Local slot.
    let clear2_seq = requester.send_req(Payload::ClearRequest(wire::ClearRequest {
        object_id: Some(wire_obj(KEY)),
    }));
    let (fence2_seq, fence2) = owner.recv_install();
    assert_eq!(fence2.kind, wire::ReadFenceKind::Remove as i32);

    requester.sync_actor();
    let sq2_seq = requester.send_req(Payload::SizeQueryRequest(wire::SizeQueryRequest {
        object_id: Some(wire_obj(KEY)),
    }));
    let sq2 = requester.recv();
    assert_eq!(sq2.sequence, sq2_seq);
    assert!(matches!(
        sq2.payload,
        Some(Payload::SizeQueryResponse(wire::SizeQueryResponse {
            outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                value_length: 16,
            })),
        }))
    ));

    owner.reply_installed(fence2_seq, fence2);
    let clear2_resp = requester.recv();
    assert_eq!(clear2_resp.sequence, clear2_seq);
    assert!(matches!(
        clear2_resp.payload,
        Some(Payload::ClearResponse(wire::ClearResponse {
            outcome: Some(wire::clear_response::Outcome::Completed(_)),
        }))
    ));

    let rel = owner.recv();
    assert!(matches!(
        rel.payload,
        Some(Payload::ReleaseAuthorization(wire::ReleaseAuthorization { slot_ref: Some(s) }))
            if s == convert::slot_ref_to_wire(slot_ref)
    ));
    owner.ack(rel.sequence, Code::Success);

    // The binding is now gone.
    let sq3_seq = requester.send_req(Payload::SizeQueryRequest(wire::SizeQueryRequest {
        object_id: Some(wire_obj(KEY)),
    }));
    let sq3 = requester.recv();
    assert_eq!(sq3.sequence, sq3_seq);
    assert!(matches!(
        sq3.payload,
        Some(Payload::SizeQueryResponse(wire::SizeQueryResponse {
            outcome: Some(wire::size_query_response::Outcome::Rejected(
                wire::SizeQueryRejected { code },
            )),
        })) if code == wire::SizeQueryRejectionCode::MissingKey as i32
    ));

    assert!(failure.borrow().is_none());
    manager.shutdown().unwrap();
}
