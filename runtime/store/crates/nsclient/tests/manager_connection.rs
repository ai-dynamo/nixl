// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::net::TcpStream;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::mpsc::TryRecvError;
use std::time::Duration;

use common::{
    Manager, TEST_TIMEOUT, expect_closed, queue_result, receive, registered, registration, send,
};
use nixl_store_nsclient::manager_connection::{ManagerConnection, ManagerConnectionError};
use nixl_store_nsclient::orchestration::{
    EnqueueError, ManagerPort, ManagerRequest, ManagerReservation, ManagerResponse, Router,
    ShardMessage,
};
use nixl_store_types::api::{IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{
    AbortPutResponse, AcquireSeqNum, AllocationAuthority, ObjectId, PeerId, Placement, PoolEpoch,
    RequestSeq, RpcSessionId, SegmentId, SlotBufferRef, SlotGeneration, SlotId, SlotIndex, SlotRef,
    StartGetRequest, StartGetResponse, StartPutError, StartPutRequest, StartPutResponse,
    WriteFailed, WriteFailureReason,
};
use nixl_store_types::manager_rpc::{self as convert, wire};
use tokio::sync::mpsc::UnboundedReceiver;

const LIMITS: IdentifierLimits = IdentifierLimits::new(4096, 1024);
const SESSION: RpcSessionId = RpcSessionId::new(17);

struct Fixture {
    peer: Manager,
    connection: ManagerConnection,
    stream: TcpStream,
    router: Arc<Router>,
    mailboxes: Vec<UnboundedReceiver<ShardMessage>>,
}

impl Fixture {
    fn new(capacity: usize) -> Self {
        Self::with_shards(capacity, NonZeroUsize::MIN)
    }

    fn with_shards(capacity: usize, shard_count: NonZeroUsize) -> Self {
        let peer = Manager::new();
        let mut config = peer.config();
        config.incoming_response_queue_capacity = capacity;
        let connection = ManagerConnection::start(config, registration(), LIMITS).unwrap();
        let mut stream = peer.accept_registration();
        send(&mut stream, &registered(11, SESSION.get()));
        let binding = connection.wait_registered().unwrap();
        assert_eq!(binding.peer_id, PeerId::new(11));
        assert_eq!(binding.session_id, SESSION);
        let (router, mailboxes) = Router::new(shard_count);
        connection.attach_router(router.clone()).unwrap();
        Self {
            peer,
            connection,
            stream,
            router,
            mailboxes,
        }
    }

    fn response(&mut self, shard: usize, sequence: RequestSeq) -> ManagerResponse {
        let message = self.peer.runtime.block_on(async {
            tokio::time::timeout(TEST_TIMEOUT, self.mailboxes[shard].recv())
                .await
                .unwrap()
                .unwrap()
        });
        let ShardMessage::ManagerResponse {
            session,
            request_seq,
            response,
        } = message
        else {
            panic!("expected business response");
        };
        assert_eq!(session, SESSION);
        assert_eq!(request_seq, sequence);
        response
    }
}

fn object() -> ObjectId {
    ObjectId::new(
        Namespace::try_new(b"adapter", LIMITS).unwrap(),
        Key::try_new(b"key", LIMITS).unwrap(),
    )
}

fn put() -> ManagerRequest {
    ManagerRequest::StartPut(StartPutRequest::new(object(), 10, None))
}

fn buffer() -> SlotBufferRef {
    SlotBufferRef::new(
        SlotRef::new(
            SlotId::new(PeerId::new(11), SlotIndex::new(7)),
            PoolEpoch::INITIAL,
            SlotGeneration::INITIAL,
        ),
        SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
        0,
        64,
    )
}

fn reply(request: &wire::Message, payload: wire::message::Payload) -> wire::Message {
    wire::Message {
        session_id: request.session_id,
        sequence: request.sequence,
        payload: Some(payload),
    }
}

fn success(request: &wire::Message) -> wire::Message {
    reply(
        request,
        wire::message::Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Success as i32,
            reason: String::new(),
        }),
    )
}

fn put_rejection(request: &wire::Message, error: StartPutError) -> wire::Message {
    reply(
        request,
        wire::message::Payload::StartPutResponse(convert::start_put_response_to_wire(
            StartPutResponse::Rejected { error },
        )),
    )
}

fn wait_credit(port: &dyn ManagerPort) -> Arc<dyn ManagerReservation> {
    queue_result(|| match port.reserve_credits(SESSION, 1) {
        Ok(credit) => Ok(credit),
        Err(EnqueueError::QueueFull) => Err(TryRecvError::Empty),
        other => panic!("unexpected reservation: {other:?}"),
    })
}

#[test]
fn registration_waits_stop_after_shutdown_before_registration() {
    let peer = Manager::new();
    let mut connection = ManagerConnection::start(peer.config(), registration(), LIMITS).unwrap();
    let _stream = peer.accept_registration();
    connection.shutdown().unwrap();

    assert!(matches!(
        connection.wait_registered(),
        Err(ManagerConnectionError::Stopped(_))
    ));
    let result = peer.runtime.block_on(async {
        tokio::time::timeout(TEST_TIMEOUT, connection.registered())
            .await
            .expect("async registration wait did not stop after shutdown")
    });
    assert!(matches!(result, Err(ManagerConnectionError::Stopped(_))));
}

#[test]
fn registration_waits_stop_after_shutdown_after_registration() {
    let mut fixture = Fixture::new(1);
    fixture.connection.shutdown().unwrap();

    assert!(matches!(
        fixture.connection.wait_registered(),
        Err(ManagerConnectionError::Stopped(_))
    ));
    let result = fixture.peer.runtime.block_on(async {
        tokio::time::timeout(TEST_TIMEOUT, fixture.connection.registered())
            .await
            .expect("async registration wait did not stop after shutdown")
    });
    assert!(matches!(result, Err(ManagerConnectionError::Stopped(_))));
}

#[test]
fn inline_manager_request_can_enqueue_its_rejection() {
    let mut fixture = Fixture::new(1);
    let request = wire::Message {
        session_id: SESSION.get(),
        sequence: 27,
        payload: Some(wire::message::Payload::ReleaseAuthorization(
            wire::ReleaseAuthorization {
                slot_ref: Some(wire::SlotRef {
                    peer_id: 11,
                    slot_index: 9,
                    ..Default::default()
                }),
            },
        )),
    };
    send(&mut fixture.stream, &request);
    let response = receive(&mut fixture.stream);
    assert_eq!(
        (response.session_id, response.sequence),
        (SESSION.get(), 27)
    );
    assert!(
        matches!(response.payload, Some(wire::message::Payload::GenericResponse(reply))
        if reply.code == wire::GenericResponseCode::Failure as i32)
    );
    assert!(fixture.connection.failure().borrow().is_none());
}

#[test]
fn response_returns_credit_before_business_delivery_and_sequential_reuse() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let reply_to = fixture.router.manager_reply_route(0);
    assert_eq!(
        port.reserve_credits(SESSION, 1).unwrap_err(),
        EnqueueError::QueueFull
    );
    for _ in 0..2 {
        let sequence = reservation.request(put(), &reply_to).unwrap();
        let request = receive(&mut fixture.stream);
        assert_eq!(request.sequence, sequence.get());
        send(
            &mut fixture.stream,
            &put_rejection(&request, StartPutError::Internal),
        );
        assert!(matches!(
            fixture.response(0, sequence),
            ManagerResponse::StartPut(StartPutResponse::Rejected {
                error: StartPutError::Internal
            })
        ));
        assert_eq!(
            port.reserve_credits(SESSION, 1).unwrap_err(),
            EnqueueError::QueueFull
        );
    }
    drop(reservation);
    drop(wait_credit(port.as_ref()));
    fixture.connection.shutdown().unwrap();
    assert!(fixture.connection.failure().borrow().is_none());
}

#[test]
fn out_of_order_responses_reach_their_request_shards() {
    let mut fixture = Fixture::with_shards(2, NonZeroUsize::new(2).unwrap());
    let port = fixture.connection.client();
    let first = port.reserve_credits(SESSION, 1).unwrap();
    let second = port.reserve_credits(SESSION, 1).unwrap();
    let first_sequence = first
        .request(put(), &fixture.router.manager_reply_route(0))
        .unwrap();
    let second_sequence = second
        .request(put(), &fixture.router.manager_reply_route(1))
        .unwrap();
    let first_request = receive(&mut fixture.stream);
    let second_request = receive(&mut fixture.stream);
    assert_eq!(first_request.sequence, first_sequence.get());
    assert_eq!(second_request.sequence, second_sequence.get());

    send(
        &mut fixture.stream,
        &put_rejection(&second_request, StartPutError::MutationContention),
    );
    assert!(matches!(
        fixture.response(1, second_sequence),
        ManagerResponse::StartPut(StartPutResponse::Rejected {
            error: StartPutError::MutationContention
        })
    ));
    assert!(fixture.mailboxes[0].is_empty());

    send(
        &mut fixture.stream,
        &put_rejection(&first_request, StartPutError::KeyAlreadyBound),
    );
    assert!(matches!(
        fixture.response(0, first_sequence),
        ManagerResponse::StartPut(StartPutResponse::Rejected {
            error: StartPutError::KeyAlreadyBound
        })
    ));
    assert!(fixture.mailboxes[1].is_empty());
    assert!(fixture.connection.failure().borrow().is_none());
    fixture.connection.shutdown().unwrap();
}

#[test]
fn late_placement_is_aborted_with_the_original_credit_and_mutation_sequence() {
    for placement in [
        Placement::Global { buffer: buffer() },
        Placement::Local {
            segment_id: SegmentId::try_new(1, AllocationAuthority::NsClient).unwrap(),
        },
    ] {
        let mut fixture = Fixture::new(1);
        let port = fixture.connection.client();
        let reservation = port.reserve_credits(SESSION, 1).unwrap();
        let sequence = reservation
            .request(put(), &fixture.router.manager_reply_route(0))
            .unwrap();
        let request = receive(&mut fixture.stream);
        drop(reservation);
        assert_eq!(
            port.reserve_credits(SESSION, 1).unwrap_err(),
            EnqueueError::QueueFull
        );
        let expected_slot = match &placement {
            Placement::Global { buffer } => Some(convert::slot_ref_to_wire(buffer.slot_ref())),
            Placement::Local { .. } => None,
            Placement::LocalAccepted { .. } => unreachable!("not among the placements tested"),
        };
        let response = convert::start_put_response_to_wire(StartPutResponse::Put { placement });
        send(
            &mut fixture.stream,
            &reply(&request, wire::message::Payload::StartPutResponse(response)),
        );
        let cleanup = receive(&mut fixture.stream);
        let Some(wire::message::Payload::AbortPutRequest(abort)) = &cleanup.payload else {
            panic!("late placement must be aborted");
        };
        assert_eq!(cleanup.session_id, SESSION.get());
        assert_ne!(cleanup.sequence, request.sequence);
        assert_eq!(abort.object_id, Some(convert::object_id_to_wire(&object())));
        assert_eq!(abort.mutation_request_seq, sequence.get());
        assert_eq!(abort.slot_ref, expected_slot);
        assert_eq!(
            port.reserve_credits(SESSION, 1).unwrap_err(),
            EnqueueError::QueueFull
        );
        send(
            &mut fixture.stream,
            &reply(
                &cleanup,
                wire::message::Payload::AbortPutResponse(convert::abort_put_response_to_wire(
                    AbortPutResponse::Aborted,
                )),
            ),
        );
        drop(wait_credit(port.as_ref()));
        assert!(matches!(
            fixture.mailboxes[0].try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        assert!(fixture.connection.failure().borrow().is_none());
        fixture.connection.shutdown().unwrap();
    }
}

#[test]
fn late_acquisition_is_completed_and_holds_credit_until_acknowledged() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    reservation
        .request(
            ManagerRequest::StartGet(StartGetRequest::new(object(), AcquireSeqNum::new(77), 64)),
            &fixture.router.manager_reply_route(0),
        )
        .unwrap();
    let request = receive(&mut fixture.stream);
    drop(reservation);
    let response =
        convert::start_get_response_to_wire(StartGetResponse::Acquired { buffer: buffer() });
    send(
        &mut fixture.stream,
        &reply(&request, wire::message::Payload::StartGetResponse(response)),
    );
    let cleanup = receive(&mut fixture.stream);
    let Some(wire::message::Payload::Completion(completion)) = &cleanup.payload else {
        panic!("late acquisition must be completed");
    };
    assert_eq!(completion.completions.len(), 1);
    assert_eq!(completion.completions[0].peer_id, 11);
    assert_eq!(completion.completions[0].acquire_seq_num, 77);
    assert_eq!(
        port.reserve_credits(SESSION, 1).unwrap_err(),
        EnqueueError::QueueFull
    );
    send(&mut fixture.stream, &success(&cleanup));
    drop(wait_credit(port.as_ref()));
    fixture.connection.shutdown().unwrap();
}

#[test]
fn write_failed_acknowledgement_outlives_the_operation_reservation() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    reservation
        .write_failed(WriteFailed::new(
            buffer().slot_ref(),
            WriteFailureReason::RemoteDisconnected,
        ))
        .unwrap();
    let report = receive(&mut fixture.stream);
    drop(reservation);
    assert_eq!(
        port.reserve_credits(SESSION, 1).unwrap_err(),
        EnqueueError::QueueFull
    );
    send(&mut fixture.stream, &success(&report));
    drop(wait_credit(port.as_ref()));
    fixture.connection.shutdown().unwrap();
}

#[test]
fn registered_connection_loss_stops_admission_without_reconnecting() {
    let Fixture {
        peer,
        mut connection,
        stream,
        ..
    } = Fixture::new(1);
    let port = connection.client();
    let mut failure = connection.failure();
    drop(stream);
    peer.runtime.block_on(async {
        tokio::time::timeout(TEST_TIMEOUT, failure.wait_for(|reason| reason.is_some()))
            .await
            .unwrap()
            .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(100), peer.listener.accept())
                .await
                .is_err()
        );
    });
    assert_eq!(
        port.reserve_credits(SESSION, 1).unwrap_err(),
        EnqueueError::Unavailable
    );
    connection.shutdown().unwrap();
}

#[test]
fn initial_registration_rejection_can_retry_before_first_binding() {
    let peer = Manager::new();
    let mut connection = ManagerConnection::start(peer.config(), registration(), LIMITS).unwrap();
    let mut stream = peer.accept_registration();
    send(
        &mut stream,
        &common::registration_outcome(wire::register_response::Outcome::Rejected(
            wire::RegisterRejected {
                code: wire::RegisterRejectionCode::RegistrationFailed as i32,
                reason: "not ready".into(),
            },
        )),
    );
    expect_closed(&mut stream);
    let mut stream = peer.accept_registration();
    send(&mut stream, &registered(11, SESSION.get()));
    assert_eq!(connection.wait_registered().unwrap().session_id, SESSION);
    assert!(connection.failure().borrow().is_none());
    connection.shutdown().unwrap();
}

fn local_accepted() -> wire::message::Payload {
    let buffer = SlotBufferRef::new(
        buffer().slot_ref(),
        SegmentId::try_new(1, AllocationAuthority::NsClient).unwrap(),
        0,
        64,
    );
    wire::message::Payload::StartPutResponse(convert::start_put_response_to_wire(
        StartPutResponse::Put {
            placement: Placement::LocalAccepted { buffer },
        },
    ))
}

fn wait_failure(fixture: &Fixture, failure: &mut tokio::sync::watch::Receiver<Option<String>>) {
    fixture.peer.runtime.block_on(async {
        tokio::time::timeout(TEST_TIMEOUT, failure.wait_for(|reason| reason.is_some()))
            .await
            .unwrap()
            .unwrap();
    });
}

#[test]
fn unsolicited_local_accepted_is_a_protocol_fault() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let reply_to = fixture.router.manager_reply_route(0);
    reservation.request(put(), &reply_to).unwrap();
    let request = receive(&mut fixture.stream);
    let mut failure = fixture.connection.failure();
    send(&mut fixture.stream, &reply(&request, local_accepted()));
    wait_failure(&fixture, &mut failure);
    assert_eq!(
        failure.borrow().as_deref(),
        Some("Manager accepted a Local proposal that was never sent")
    );
    assert_eq!(
        reservation.request(put(), &reply_to).unwrap_err(),
        EnqueueError::Unavailable
    );
    expect_closed(&mut fixture.stream);
    fixture.connection.shutdown().unwrap();
}

#[test]
fn late_local_accepted_is_a_protocol_fault() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    reservation
        .request(put(), &fixture.router.manager_reply_route(0))
        .unwrap();
    let request = receive(&mut fixture.stream);
    drop(reservation);
    let mut failure = fixture.connection.failure();
    send(&mut fixture.stream, &reply(&request, local_accepted()));
    wait_failure(&fixture, &mut failure);
    assert_eq!(
        failure.borrow().as_deref(),
        Some("Manager accepted a Local proposal that was never sent")
    );
    // No AbortPut cleanup is sent: the connection closes instead.
    expect_closed(&mut fixture.stream);
    fixture.connection.shutdown().unwrap();
}

#[test]
fn generic_error_stops_the_adapter_without_claiming_no_business_effects() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let reply_to = fixture.router.manager_reply_route(0);
    reservation.request(put(), &reply_to).unwrap();
    let request = receive(&mut fixture.stream);
    let mut failure = fixture.connection.failure();
    send(
        &mut fixture.stream,
        &reply(
            &request,
            wire::message::Payload::GenericResponse(wire::GenericResponse {
                code: wire::GenericResponseCode::Failure as i32,
                reason: "handler outcome unknown".into(),
            }),
        ),
    );
    fixture.peer.runtime.block_on(async {
        tokio::time::timeout(TEST_TIMEOUT, failure.wait_for(|reason| reason.is_some()))
            .await
            .unwrap()
            .unwrap();
    });
    assert_eq!(
        reservation.request(put(), &reply_to).unwrap_err(),
        EnqueueError::Unavailable
    );
    expect_closed(&mut fixture.stream);
    fixture.connection.shutdown().unwrap();
}
