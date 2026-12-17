// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/rpc.rs"]
mod common;

use std::net::{Shutdown, TcpStream};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::mpsc::TryRecvError;
use std::time::Duration;

use common::{
    Manager, TEST_TIMEOUT, expect_closed, queue_result, receive, registered,
    registered_with_limits, registration, send,
};
use nixl_store_allocator::{BuddyArena, BuddyLayout, LocalSegmentAllocator};
use nixl_store_nsclient::LocalSlots;
use nixl_store_nsclient::manager_connection::{ManagerConnection, ManagerConnectionError};
use nixl_store_nsclient::orchestration::{
    Admission, EnqueueError, ManagerPort, ManagerRequest, ManagerReservation, ManagerResponse,
    OrchestrationConfig, PendingCompletion, Router, ShardMessage,
};
use nixl_store_types::api::{IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{
    AbortPutResponse, AcquireSeqNum, AllocationAuthority, AllocationConstraints, AllocationSerial,
    CommitRequest, CommitResponse, CompletionKind, CompletionRecord, FenceOwner, FenceResolution,
    InstallReadFence, IpcSessionId, LocalPublish, LocalSlotProposal, ObjectId, PeerId, Placement,
    PoolEpoch, ReadFenceKind, RegionId, ReleaseAuthorization, RequestSeq, ResolveReadFence,
    RpcSessionId, SegmentId, SegmentRef, SlotBufferRef, SlotIndex, SlotRef, StartGetRequest,
    StartGetResponse, StartPutError, StartPutRequest, StartPutResponse, WriteFailed,
    WriteFailureReason,
};
use nixl_store_types::manager_rpc::{self as convert, wire};
use prost::Message as _;
use tokio::sync::mpsc::UnboundedReceiver;

const LIMITS: IdentifierLimits = IdentifierLimits::new(4096, 1024);
const SESSION: RpcSessionId = RpcSessionId::new(17);

struct Fixture {
    peer: Manager,
    connection: ManagerConnection,
    stream: TcpStream,
    router: Arc<Router>,
    local_slots: Arc<LocalSlots>,
    mailboxes: Vec<UnboundedReceiver<ShardMessage>>,
}

impl Fixture {
    fn new(capacity: usize) -> Self {
        Self::with_shards(capacity, NonZeroUsize::MIN)
    }

    fn with_local_slots(capacity: usize, local_slots: Arc<LocalSlots>) -> Self {
        Self::with_options(
            capacity,
            LIMITS,
            4 * 1024 * 1024,
            NonZeroUsize::MIN,
            local_slots,
            256,
        )
    }

    fn with_frame_limit(capacity: usize, limits: IdentifierLimits, max_frame_bytes: u32) -> Self {
        Self::with_options(
            capacity,
            limits,
            max_frame_bytes,
            NonZeroUsize::MIN,
            Arc::new(LocalSlots::default()),
            256,
        )
    }

    fn with_shards(capacity: usize, shard_count: NonZeroUsize) -> Self {
        Self::with_options(
            capacity,
            LIMITS,
            4 * 1024 * 1024,
            shard_count,
            Arc::new(LocalSlots::default()),
            256,
        )
    }

    fn with_options(
        capacity: usize,
        limits: IdentifierLimits,
        max_frame_bytes: u32,
        shard_count: NonZeroUsize,
        local_slots: Arc<LocalSlots>,
        manager_request_capacity: u64,
    ) -> Self {
        let peer = Manager::new();
        let mut config = peer.config();
        config.incoming_response_queue_capacity = capacity;
        let connection = ManagerConnection::start(config, registration(), limits).unwrap();
        let mut stream = peer.accept_registration();
        send(
            &mut stream,
            &registered_with_limits(11, SESSION.get(), manager_request_capacity, max_frame_bytes),
        );
        let binding = connection.wait_registered().unwrap();
        assert_eq!(binding.peer_id, PeerId::new(11));
        assert_eq!(binding.session_id, SESSION);
        let (router, mailboxes) = Router::new(shard_count);
        connection
            .attach_router(router.clone(), Arc::clone(&local_slots))
            .unwrap();
        Self {
            peer,
            connection,
            stream,
            router,
            local_slots,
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
            SegmentRef::new(
                PeerId::new(11),
                SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
            ),
            PoolEpoch::INITIAL,
            AllocationSerial::new(1),
        ),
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

fn size_query_frame_size(object: &ObjectId) -> usize {
    wire::Message {
        session_id: u64::MAX,
        sequence: u64::MAX,
        payload: Some(wire::message::Payload::SizeQueryRequest(
            wire::SizeQueryRequest {
                object_id: Some(convert::object_id_to_wire(object)),
            },
        )),
    }
    .encoded_len()
}

#[test]
fn operation_preflight_respects_the_exact_frame_limit_per_kind() {
    // Use maximum-length identifiers on either side of a Protobuf varint boundary.
    let limits = IdentifierLimits::new(127, 128);
    let object = ObjectId::new(
        Namespace::try_new(&[b'n'; 128], limits).unwrap(),
        Key::try_new(&[b'k'; 127], limits).unwrap(),
    );
    let size = size_query_frame_size(&object);
    let one_byte_under = size - 1;
    for (maximum, expected) in [
        (size, Ok(())),
        (
            one_byte_under,
            Err(EnqueueError::MessageTooLarge {
                size,
                maximum: one_byte_under,
            }),
        ),
    ] {
        let fixture = Fixture::with_frame_limit(2, limits, u32::try_from(maximum).unwrap());
        let reservation = fixture
            .connection
            .client()
            .reserve_credits(SESSION, 2)
            .unwrap();
        assert_eq!(
            reservation.validate_operation(&object, CompletionKind::SizeQuery),
            expected,
            "frame limit {maximum}",
        );
        assert!(matches!(
            reservation.validate_operation(&object, CompletionKind::Put),
            Err(EnqueueError::MessageTooLarge { size: put_size, maximum: limit })
                if limit == maximum && put_size > size
        ));
    }
}

#[test]
fn operation_preflight_sizes_identifiers_outside_the_cached_bound() {
    const MAX_FRAME_BYTES: u32 = 256;
    let fixture = Fixture::with_frame_limit(1, IdentifierLimits::new(32, 16), MAX_FRAME_BYTES);
    let reservation = fixture
        .connection
        .client()
        .reserve_credits(SESSION, 1)
        .unwrap();
    // Callers can construct identifiers using different limits from the adapter.
    for (key_len, namespace_len) in [(32, 16), (33, 17), (240, 1), (1, 240)] {
        let object = ObjectId::new(
            Namespace::try_new(&vec![b'n'; namespace_len], LIMITS).unwrap(),
            Key::try_new(&vec![b'k'; key_len], LIMITS).unwrap(),
        );
        let size = size_query_frame_size(&object);
        let maximum = MAX_FRAME_BYTES as usize;
        let expected = if size <= maximum {
            Ok(())
        } else {
            Err(EnqueueError::MessageTooLarge { size, maximum })
        };
        assert_eq!(
            reservation.validate_operation(&object, CompletionKind::SizeQuery),
            expected,
            "key length {key_len}, namespace length {namespace_len}",
        );
    }
}

#[test]
fn operation_preflight_uses_exact_sizing_with_large_configured_identifier_limits() {
    const MAX_FRAME_BYTES: u32 = 256;
    let limits = IdentifierLimits::new(usize::MAX, usize::MAX);
    let fixture = Fixture::with_frame_limit(1, limits, MAX_FRAME_BYTES);
    let reservation = fixture
        .connection
        .client()
        .reserve_credits(SESSION, 1)
        .unwrap();
    assert_eq!(
        reservation.validate_operation(&object(), CompletionKind::Get),
        Ok(())
    );

    let maximum = MAX_FRAME_BYTES as usize;
    let large_object = ObjectId::new(
        Namespace::try_new(b"adapter", LIMITS).unwrap(),
        Key::try_new(&[b'k'; MAX_FRAME_BYTES as usize], LIMITS).unwrap(),
    );
    let size = size_query_frame_size(&large_object);
    assert!(size > maximum);
    assert_eq!(
        reservation.validate_operation(&large_object, CompletionKind::SizeQuery),
        Err(EnqueueError::MessageTooLarge { size, maximum }),
    );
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
    let peer = Manager::new();
    let mut config = peer.config();
    config.incoming_response_queue_capacity = 1;
    let mut connection = ManagerConnection::start(config, registration(), LIMITS).unwrap();
    let mut stream = peer.accept_registration();
    send(&mut stream, &registered(11, SESSION.get()));
    assert_eq!(connection.wait_registered().unwrap().session_id, SESSION);

    let fence = InstallReadFence::new(
        FenceOwner::new(PeerId::new(11), SESSION, RequestSeq::new(3)),
        object(),
        proposal().slot_ref(),
        ReadFenceKind::Hold,
    );
    let request = wire::Message {
        session_id: SESSION.get(),
        sequence: 27,
        payload: Some(wire::message::Payload::InstallReadFence(
            convert::install_read_fence_to_wire(&fence),
        )),
    };
    send(&mut stream, &request);
    let response = receive(&mut stream);
    assert_eq!(
        (response.session_id, response.sequence),
        (SESSION.get(), 27)
    );
    assert_eq!(
        response.payload,
        Some(wire::message::Payload::GenericResponse(
            wire::GenericResponse {
                code: wire::GenericResponseCode::Failure as i32,
                reason: "NSClient orchestration is not attached".into(),
            }
        ))
    );
    assert!(connection.failure().borrow().is_none());
    connection.shutdown().unwrap();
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

fn pending_completion(admission: &Admission, acquire_seq: u64) -> PendingCompletion {
    let (_, credit) = admission.admit_get(IpcSessionId::new(1)).unwrap();
    PendingCompletion {
        record: CompletionRecord::new(PeerId::new(11), AcquireSeqNum::new(acquire_seq)),
        credit,
    }
}

fn assert_completion_records(message: &wire::Message, sequences: &[u64]) {
    let Some(wire::message::Payload::Completion(completion)) = &message.payload else {
        panic!("expected GET completion");
    };
    let expected = sequences
        .iter()
        .map(|&acquire_seq_num| wire::CompletionRecord {
            peer_id: 11,
            acquire_seq_num,
        })
        .collect::<Vec<_>>();
    assert_eq!(completion.completions, expected);
}

#[test]
fn queued_get_completions_share_one_ack_and_keep_their_credits() {
    let mut fixture = Fixture::with_options(
        3,
        LIMITS,
        4 * 1024 * 1024,
        NonZeroUsize::MIN,
        Arc::new(LocalSlots::default()),
        1,
    );
    let port = fixture.connection.client();
    let admission = Admission::new(&OrchestrationConfig::default());
    admission.open_session(IpcSessionId::new(1)).unwrap();
    let route = fixture.router.manager_reply_route(0);

    // Keep the sole wire slot occupied until both completions are queued.
    let blocker = port.reserve_credits(SESSION, 1).unwrap();
    let sequence = blocker.request(put(), &route).unwrap();
    let request = receive(&mut fixture.stream);
    assert_eq!(request.sequence, sequence.get());

    let retired = port.reserve_credits(SESSION, 1).unwrap();
    let live = port.reserve_credits(SESSION, 1).unwrap();
    retired
        .completion(pending_completion(&admission, 77))
        .unwrap();
    live.completion(pending_completion(&admission, 78)).unwrap();
    drop(retired);

    send(
        &mut fixture.stream,
        &put_rejection(&request, StartPutError::Internal),
    );
    fixture.response(0, sequence);
    let completion = receive(&mut fixture.stream);
    assert_completion_records(&completion, &[77, 78]);
    assert_eq!(admission.completion_credits_in_use(), 2);
    assert_eq!(
        port.reserve_credits(SESSION, 1).unwrap_err(),
        EnqueueError::QueueFull
    );

    send(&mut fixture.stream, &success(&completion));
    // The retired reservation's credit returns to the pool. The live
    // reservation must get its own credit back for another submission.
    let _returned = wait_credit(port.as_ref());
    queue_result(|| {
        if admission.completion_credits_in_use() == 0 {
            Ok(())
        } else {
            Err(TryRecvError::Empty)
        }
    });
    let sequence = live.request(put(), &route).unwrap();
    let request = receive(&mut fixture.stream);
    assert_eq!(request.sequence, sequence.get());
    send(
        &mut fixture.stream,
        &put_rejection(&request, StartPutError::Internal),
    );
    fixture.response(0, sequence);
    fixture.connection.shutdown().unwrap();
    assert!(fixture.connection.failure().borrow().is_none());
}

#[test]
fn disconnect_before_coalesced_completion_ack_releases_completion_credits() {
    let mut fixture = Fixture::with_options(
        3,
        LIMITS,
        4 * 1024 * 1024,
        NonZeroUsize::MIN,
        Arc::new(LocalSlots::default()),
        1,
    );
    let port = fixture.connection.client();
    let admission = Admission::new(&OrchestrationConfig::default());
    admission.open_session(IpcSessionId::new(1)).unwrap();

    // Hold the only in-flight slot so both completions join the same frame.
    let blocker = port.reserve_credits(SESSION, 1).unwrap();
    let sequence = blocker
        .request(put(), &fixture.router.manager_reply_route(0))
        .unwrap();
    let request = receive(&mut fixture.stream);
    assert_eq!(request.sequence, sequence.get());

    let reservation = port.reserve_credits(SESSION, 2).unwrap();
    for acquire_seq in [77, 78] {
        reservation
            .completion(pending_completion(&admission, acquire_seq))
            .unwrap();
    }
    send(
        &mut fixture.stream,
        &put_rejection(&request, StartPutError::Internal),
    );
    fixture.response(0, sequence);

    assert_completion_records(&receive(&mut fixture.stream), &[77, 78]);
    assert_eq!(admission.completion_credits_in_use(), 2);

    let mut failure = fixture.connection.failure();
    fixture.stream.shutdown(Shutdown::Both).unwrap();
    wait_failure(&fixture, &mut failure);
    assert_eq!(admission.completion_credits_in_use(), 0);
    assert_eq!(
        port.reserve_credits(SESSION, 1).unwrap_err(),
        EnqueueError::Unavailable
    );
    fixture.connection.shutdown().unwrap();
}

#[test]
fn one_get_completion_is_sent_without_other_traffic() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let admission = Admission::new(&OrchestrationConfig::default());
    admission.open_session(IpcSessionId::new(1)).unwrap();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();

    reservation
        .completion(pending_completion(&admission, 77))
        .unwrap();
    drop(reservation);
    let completion = receive(&mut fixture.stream);
    assert_completion_records(&completion, &[77]);
    assert_eq!(admission.completion_credits_in_use(), 1);
    send(&mut fixture.stream, &success(&completion));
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
    accepted(proposal())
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

fn proposal() -> SlotBufferRef {
    SlotBufferRef::new(
        SlotRef::new(
            SegmentRef::new(
                PeerId::new(11),
                SegmentId::try_new(1, AllocationAuthority::NsClient).unwrap(),
            ),
            PoolEpoch::INITIAL,
            AllocationSerial::new(4),
        ),
        128,
        64,
    )
}

fn proposed_put() -> ManagerRequest {
    let proposal = LocalSlotProposal::new(proposal()).unwrap();
    ManagerRequest::StartPut(
        StartPutRequest::new(object(), 10, None)
            .with_local_proposal(proposal)
            .unwrap(),
    )
}

fn accepted(buffer: SlotBufferRef) -> wire::message::Payload {
    wire::message::Payload::StartPutResponse(convert::start_put_response_to_wire(
        StartPutResponse::Put {
            placement: Placement::LocalAccepted { buffer },
        },
    ))
}

#[test]
fn matching_local_accepted_is_delivered() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let reply_to = fixture.router.manager_reply_route(0);
    let sequence = reservation.request(proposed_put(), &reply_to).unwrap();
    let request = receive(&mut fixture.stream);
    let Some(wire::message::Payload::StartPutRequest(wire_put)) = request.payload.clone() else {
        panic!("expected StartPutRequest");
    };
    let decoded = convert::start_put_request_from_wire(wire_put, LIMITS).unwrap();
    let wire_proposal = decoded
        .local_proposal()
        .expect("StartPutRequest must carry local_proposal on the wire")
        .buffer();
    assert_eq!(wire_proposal, proposal());
    send(
        &mut fixture.stream,
        &reply(&request, accepted(wire_proposal)),
    );
    let ManagerResponse::StartPut(StartPutResponse::Put {
        placement: Placement::LocalAccepted { buffer },
    }) = fixture.response(0, sequence)
    else {
        panic!("expected the accepted proposal");
    };
    assert_eq!(buffer, proposal());
    assert!(fixture.connection.failure().borrow().is_none());
    drop(reservation);
    fixture.connection.shutdown().unwrap();
}

#[test]
fn mismatched_local_accepted_is_a_protocol_fault() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let reply_to = fixture.router.manager_reply_route(0);
    reservation.request(proposed_put(), &reply_to).unwrap();
    let request = receive(&mut fixture.stream);
    let sent = proposal();
    let differing = SlotBufferRef::new(sent.slot_ref(), sent.offset() + 64, sent.length());
    let mut failure = fixture.connection.failure();
    send(&mut fixture.stream, &reply(&request, accepted(differing)));
    wait_failure(&fixture, &mut failure);
    assert_eq!(
        failure.borrow().as_deref(),
        Some("Manager accepted a Local proposal that differs from the one sent")
    );
    assert_eq!(
        reservation.request(put(), &reply_to).unwrap_err(),
        EnqueueError::Unavailable
    );
    expect_closed(&mut fixture.stream);
    fixture.connection.shutdown().unwrap();
}

#[test]
fn late_matching_echo_is_cancelled() {
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let sequence = reservation
        .request(proposed_put(), &fixture.router.manager_reply_route(0))
        .unwrap();
    let request = receive(&mut fixture.stream);
    drop(reservation);
    send(&mut fixture.stream, &reply(&request, accepted(proposal())));
    let cleanup = receive(&mut fixture.stream);
    let Some(wire::message::Payload::AbortPutRequest(abort)) = &cleanup.payload else {
        panic!("a late accepted proposal must be aborted");
    };
    assert_eq!(cleanup.session_id, SESSION.get());
    assert_ne!(cleanup.sequence, request.sequence);
    assert_eq!(abort.object_id, Some(convert::object_id_to_wire(&object())));
    assert_eq!(abort.mutation_request_seq, sequence.get());
    assert_eq!(
        abort.slot_ref,
        Some(convert::slot_ref_to_wire(proposal().slot_ref()))
    );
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

/// The encoded size of a full-width `StartPut` carrying a full-width Local
/// proposal for `object()`.
fn full_width_proposal_request() -> usize {
    let full = u64::MAX;
    wire::Message {
        session_id: full,
        sequence: full,
        payload: Some(wire::message::Payload::StartPutRequest(
            wire::StartPutRequest {
                object_id: Some(convert::object_id_to_wire(&object())),
                value_length: full,
                capacity_report: None,
                request_kind: wire::PutRequestKind::Upsert as i32,
                local_proposal: Some(Box::new(wire::SlotBufferRef {
                    slot_ref: Some(wire::SlotRef {
                        peer_id: full,
                        allocation_serial: full,
                        pool_epoch: full,
                        segment_id: Some(wire::SegmentId {
                            id: (1 << 63) - 1,
                            allocation_authority: wire::AllocationAuthority::Nsclient as i32,
                        }),
                    }),
                    offset: full,
                    length: full,
                })),
            },
        )),
    }
    .encoded_len()
}

#[test]
fn put_validation_bound_covers_a_full_width_local_proposal() {
    let size = full_width_proposal_request();
    let limit = u32::try_from(size - 1).unwrap();
    let mut fixture = Fixture::with_frame_limit(1, LIMITS, limit);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    for kind in [CompletionKind::Put, CompletionKind::Upsert] {
        assert!(matches!(
            reservation.validate_operation(&object(), kind),
            Err(EnqueueError::MessageTooLarge { size: bound, maximum })
                if maximum == size - 1 && bound >= size
        ));
    }
    drop(reservation);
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

fn local_slots_fixture() -> Arc<LocalSlots> {
    let segment = SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap();
    let layout = BuddyLayout::try_new(128, 64, 128).unwrap();

    let arena = BuddyArena::try_new(RegionId::new(3), SlotIndex::new(0), layout).unwrap();
    Arc::new(LocalSlots::new(vec![(
        LocalSegmentAllocator::new(segment, arena),
        PoolEpoch::new(5),
        AllocationConstraints::new(1, 128, 64),
    )]))
}

#[test]
fn release_authorization_reclaims_bound_slot_and_replies_success() {
    let mut fixture = Fixture::with_local_slots(1, local_slots_fixture());
    let slot = fixture.local_slots.propose(PeerId::new(11), 16).unwrap();
    let slot_ref = slot.slot_ref();
    fixture.local_slots.bind(slot);
    assert_eq!(fixture.local_slots.counts()[0].1.bound, 1);
    assert_eq!(fixture.local_slots.counts()[0].1.allocated_bytes, 64);

    let request = wire::Message {
        session_id: SESSION.get(),
        sequence: 41,
        payload: Some(wire::message::Payload::ReleaseAuthorization(
            convert::release_authorization_to_wire(&ReleaseAuthorization::new(slot_ref)),
        )),
    };
    send(&mut fixture.stream, &request);
    let response = receive(&mut fixture.stream);
    assert_eq!(
        (response.session_id, response.sequence),
        (SESSION.get(), 41)
    );
    assert_eq!(
        response.payload,
        Some(wire::message::Payload::GenericResponse(
            wire::GenericResponse {
                code: wire::GenericResponseCode::Success as i32,
                reason: String::new(),
            }
        ))
    );
    assert_eq!(fixture.local_slots.counts()[0].1.bound, 0);
    assert_eq!(fixture.local_slots.counts()[0].1.allocated_bytes, 0);
    assert!(fixture.connection.failure().borrow().is_none());
    fixture.connection.shutdown().unwrap();
}

#[test]
fn stale_release_authorization_replies_success() {
    let mut fixture = Fixture::with_local_slots(1, local_slots_fixture());
    let slot = fixture.local_slots.propose(PeerId::new(11), 16).unwrap();
    let freed_ref = slot.slot_ref();
    fixture.local_slots.release_unpublished(slot);
    let unknown_ref = proposal().slot_ref();

    for (sequence, slot_ref) in [(51, freed_ref), (52, unknown_ref)] {
        let request = wire::Message {
            session_id: SESSION.get(),
            sequence,
            payload: Some(wire::message::Payload::ReleaseAuthorization(
                convert::release_authorization_to_wire(&ReleaseAuthorization::new(slot_ref)),
            )),
        };
        send(&mut fixture.stream, &request);
        let response = receive(&mut fixture.stream);
        assert_eq!(
            (response.session_id, response.sequence),
            (SESSION.get(), sequence)
        );
        assert_eq!(
            response.payload,
            Some(wire::message::Payload::GenericResponse(
                wire::GenericResponse {
                    code: wire::GenericResponseCode::Success as i32,
                    reason: String::new(),
                }
            ))
        );
    }

    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let sequence = reservation
        .request(put(), &fixture.router.manager_reply_route(0))
        .unwrap();
    let outbound = receive(&mut fixture.stream);
    send(
        &mut fixture.stream,
        &put_rejection(&outbound, StartPutError::Internal),
    );
    assert!(matches!(
        fixture.response(0, sequence),
        ManagerResponse::StartPut(StartPutResponse::Rejected {
            error: StartPutError::Internal
        })
    ));
    assert!(fixture.connection.failure().borrow().is_none());
    drop(reservation);
    fixture.connection.shutdown().unwrap();
}

#[test]
fn malformed_incoming_manager_request_fails_connection() {
    let mut bad_install = convert::install_read_fence_to_wire(&InstallReadFence::new(
        FenceOwner::new(PeerId::new(11), SESSION, RequestSeq::new(3)),
        object(),
        proposal().slot_ref(),
        ReadFenceKind::Hold,
    ));
    bad_install.object_id = None;

    let bad_resolve = wire::ResolveReadFence {
        fence_owner: bad_install.fence_owner,
        object_id: None,
        old_slot_ref: bad_install.old_slot_ref.map(Box::new),
        resolution: Some(wire::resolve_read_fence::Resolution::RemoveOld(
            wire::RemoveOldBinding {},
        )),
    };
    let bad_release = wire::ReleaseAuthorization { slot_ref: None };

    for (expected, payload) in [
        (
            "invalid InstallReadFence",
            wire::message::Payload::InstallReadFence(bad_install),
        ),
        (
            "invalid ResolveReadFence",
            wire::message::Payload::ResolveReadFence(bad_resolve),
        ),
        (
            "invalid ReleaseAuthorization",
            wire::message::Payload::ReleaseAuthorization(bad_release),
        ),
    ] {
        let mut fixture = Fixture::new(1);
        let mut failure = fixture.connection.failure();
        let request = wire::Message {
            session_id: SESSION.get(),
            sequence: 61,
            payload: Some(payload),
        };
        send(&mut fixture.stream, &request);
        wait_failure(&fixture, &mut failure);
        assert!(
            failure
                .borrow()
                .as_deref()
                .is_some_and(|reason| reason.contains(expected)),
            "expected {expected:?}, got {:?}",
            *failure.borrow()
        );
        expect_closed(&mut fixture.stream);
        fixture.connection.shutdown().unwrap();
    }
}

#[test]
fn resolve_read_fence_replace_with_for_other_peer_is_a_protocol_fault() {
    let foreign_old = SlotRef::new(
        SegmentRef::new(PeerId::new(99), proposal().segment_id()),
        PoolEpoch::new(5),
        AllocationSerial::new(1),
    );
    let foreign_new = SlotRef::new(
        SegmentRef::new(PeerId::new(99), proposal().segment_id()),
        PoolEpoch::new(5),
        AllocationSerial::new(2),
    );
    let resolve = ResolveReadFence::new(
        FenceOwner::new(PeerId::new(31), RpcSessionId::new(5), RequestSeq::new(9)),
        object(),
        foreign_old,
        FenceResolution::ReplaceWith(foreign_new),
    );

    let mut fixture = Fixture::new(1);
    let mut failure = fixture.connection.failure();
    let request = wire::Message {
        session_id: SESSION.get(),
        sequence: 62,
        payload: Some(wire::message::Payload::ResolveReadFence(
            convert::resolve_read_fence_to_wire(&resolve),
        )),
    };
    send(&mut fixture.stream, &request);
    wait_failure(&fixture, &mut failure);
    assert!(
        failure
            .borrow()
            .as_deref()
            .is_some_and(|reason| reason.contains("ResolveReadFence")),
        "unexpected failure reason: {:?}",
        *failure.borrow()
    );
    assert!(matches!(
        fixture.mailboxes[0].try_recv(),
        Ok(ShardMessage::ManagerSessionChanged { .. })
    ));
    assert!(matches!(
        fixture.mailboxes[0].try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Empty)
    ));
    expect_closed(&mut fixture.stream);
    fixture.connection.shutdown().unwrap();
}

#[test]
fn contradictory_commit_response_is_a_protocol_fault() {
    let other_object = ObjectId::new(
        Namespace::try_new(b"tenant", LIMITS).unwrap(),
        Key::try_new(b"other", LIMITS).unwrap(),
    );
    let other_local_slot = SlotRef::new(
        SegmentRef::new(PeerId::new(11), proposal().segment_id()),
        PoolEpoch::INITIAL,
        AllocationSerial::new(5),
    );

    for bad_local_publish in [
        None,
        Some(LocalPublish::new(other_object, proposal().slot_ref(), 10)),
        Some(LocalPublish::new(object(), other_local_slot, 10)),
        Some(LocalPublish::new(object(), proposal().slot_ref(), 11)),
    ] {
        let mut fixture = Fixture::new(1);
        let port = fixture.connection.client();
        let reservation = port.reserve_credits(SESSION, 1).unwrap();
        let reply_to = fixture.router.manager_reply_route(0);

        let start_seq = reservation.request(proposed_put(), &reply_to).unwrap();
        let start_msg = receive(&mut fixture.stream);
        send(
            &mut fixture.stream,
            &reply(&start_msg, accepted(proposal())),
        );
        let _ = fixture.response(0, start_seq);

        reservation
            .request(
                ManagerRequest::Commit(CommitRequest::new_put(
                    object(),
                    proposal().slot_ref(),
                    start_seq,
                )),
                &reply_to,
            )
            .unwrap();
        let commit_msg = receive(&mut fixture.stream);
        let mut failure = fixture.connection.failure();
        send(
            &mut fixture.stream,
            &reply(
                &commit_msg,
                wire::message::Payload::CommitResponse(convert::commit_response_to_wire(
                    CommitResponse::Committed {
                        publish: bad_local_publish,
                    },
                )),
            ),
        );
        wait_failure(&fixture, &mut failure);
        assert!(
            failure
                .borrow()
                .as_deref()
                .is_some_and(|reason| reason.contains("CommitResponse")),
            "unexpected failure reason: {:?}",
            *failure.borrow()
        );
        assert!(matches!(
            fixture.mailboxes[0].try_recv(),
            Ok(ShardMessage::ManagerSessionChanged { .. })
        ));
        assert!(matches!(
            fixture.mailboxes[0].try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        expect_closed(&mut fixture.stream);
        fixture.connection.shutdown().unwrap();
    }

    // Global commit carrying LocalPublish is also a protocol fault.
    let mut fixture = Fixture::new(1);
    let port = fixture.connection.client();
    let reservation = port.reserve_credits(SESSION, 1).unwrap();
    let reply_to = fixture.router.manager_reply_route(0);
    let start_seq = reservation.request(put(), &reply_to).unwrap();
    let start_msg = receive(&mut fixture.stream);
    send(
        &mut fixture.stream,
        &reply(
            &start_msg,
            wire::message::Payload::StartPutResponse(convert::start_put_response_to_wire(
                StartPutResponse::Put {
                    placement: Placement::Global { buffer: buffer() },
                },
            )),
        ),
    );
    let _ = fixture.response(0, start_seq);

    reservation
        .request(
            ManagerRequest::Commit(CommitRequest::new_put(
                object(),
                buffer().slot_ref(),
                start_seq,
            )),
            &reply_to,
        )
        .unwrap();
    let commit_msg = receive(&mut fixture.stream);
    let mut failure = fixture.connection.failure();
    send(
        &mut fixture.stream,
        &reply(
            &commit_msg,
            wire::message::Payload::CommitResponse(convert::commit_response_to_wire(
                CommitResponse::Committed {
                    publish: Some(LocalPublish::new(object(), proposal().slot_ref(), 64)),
                },
            )),
        ),
    );
    wait_failure(&fixture, &mut failure);
    assert!(
        failure
            .borrow()
            .as_deref()
            .is_some_and(|reason| reason.contains("CommitResponse")),
        "unexpected failure reason: {:?}",
        *failure.borrow()
    );
    expect_closed(&mut fixture.stream);
    fixture.connection.shutdown().unwrap();
}
