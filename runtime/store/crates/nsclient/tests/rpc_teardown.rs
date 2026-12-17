// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Connector teardown through the real adapter, router, shards, and TCP transport.

#[path = "common/rpc.rs"]
mod common;

use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use common::{Manager, TEST_TIMEOUT, registered, registration, send};
use nixl_store_allocator::{LocalAllocator, SlotArena, SlotClass, SlotClassLayout};
use nixl_store_nsclient::manager_connection::ManagerConnection;
use nixl_store_nsclient::orchestration::{
    AcquireSeqGenerator, ConnectorPort, ConnectorReply, EnqueueError, ManagerPort,
    ManagerReservation, OperationRef, OrchestrationConfig, Orchestrator, Outcome,
    PeerMetadataCache, ResolvedPeer, SharedServices, StagingPool, TransferBackend, TransferPlan,
    TransferResult,
};
use nixl_store_rpc::{FrameReader, OutgoingFrame, receive_frame, send_frame};
use nixl_store_types::api::{CopySpec, IdentifierLimits, Key, MemoryType, Namespace};
use nixl_store_types::internal::{
    AbortPutResponse, AllocationAuthority, AllocationSerial, GetIpcRequest, IpcOperationId,
    IpcSessionId, MemoryType as RpcMemoryType, NixlRemoteDescriptor, ObjectId, PeerId, Placement,
    PoolEpoch, PutIpcRequest, PutRequestKind, RegionId, RpcSessionId, SegmentId, SegmentRef,
    SizeClassId, SlotBufferRef, SlotIndex, SlotRef, StableMetadataQueryResponse,
    StableSegmentMetadata, StartGetResponse, StartPutResponse, TransferError,
};
use nixl_store_types::manager_rpc::{self as convert, wire};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

const LIMITS: IdentifierLimits = IdentifierLimits::new(64, 64);
const SESSION: RpcSessionId = RpcSessionId::new(17);
const CONNECTOR_SESSION: IpcSessionId = IpcSessionId::new(5);
const MAX_FRAME_BYTES: usize = 4096;

#[derive(Debug)]
struct Connector(mpsc::UnboundedSender<(OperationRef, ConnectorReply)>);

impl ConnectorPort for Connector {
    fn reply(&self, operation: OperationRef, reply: ConnectorReply) {
        self.0.send((operation, reply)).unwrap();
    }
}

struct NoTransfers(Arc<AtomicUsize>);

impl TransferBackend for NoTransfers {
    type Request = ();

    fn submit(&mut self, _: &TransferPlan) -> Result<Self::Request, TransferError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Err(TransferError::PeerFenced)
    }

    fn poll(&mut self, _: &mut Self::Request) -> Option<TransferResult> {
        unreachable!("no transfer is posted")
    }

    fn abandon(&mut self, _: Self::Request) {
        unreachable!("no transfer is posted")
    }

    fn fence(&mut self, _: &ResolvedPeer) -> Result<(), TransferError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Err(TransferError::PeerFenced)
    }
}

fn connect() -> (Manager, ManagerConnection, std::net::TcpStream) {
    let peer = Manager::new();
    let mut config = peer.config();
    config.incoming_response_queue_capacity = 2;
    config.max_in_flight_requests = 2;
    let connection = ManagerConnection::start(config, registration(), LIMITS).unwrap();
    let mut stream = peer.accept_registration();
    send(&mut stream, &registered(11, SESSION.get()));
    let binding = peer.runtime.block_on(async {
        tokio::time::timeout(TEST_TIMEOUT, connection.registered())
            .await
            .expect("adapter did not finish registration")
            .unwrap()
    });
    assert_eq!(binding.session_id, SESSION);
    (peer, connection, stream)
}

fn object() -> ObjectId {
    ObjectId::new(
        Namespace::try_new(b"teardown", LIMITS).unwrap(),
        Key::try_new(b"value", LIMITS).unwrap(),
    )
}

fn buffer(serial: u64) -> SlotBufferRef {
    SlotBufferRef::new(
        SlotRef::new(
            SegmentRef::new(
                PeerId::new(29),
                SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
            ),
            PoolEpoch::INITIAL,
            AllocationSerial::new(serial),
        ),
        0,
        16,
    )
}

fn staging() -> StagingPool {
    let layout = SlotClassLayout::try_new(SlotIndex::new(0), 1, 64, 0, 64, 64).unwrap();
    let arena = SlotArena::try_new(
        RegionId::new(1),
        vec![SlotClass::new(SizeClassId::new(1), layout)],
    )
    .unwrap();
    StagingPool::new(
        Arc::new(LocalAllocator::staging_only(arena)),
        PoolEpoch::INITIAL,
        64,
    )
}

struct Harness {
    orchestrator: Option<Orchestrator>,
    port: Arc<dyn ManagerPort>,
    stream: TcpStream,
    reader: FrameReader,
    replies: mpsc::UnboundedReceiver<(OperationRef, ConnectorReply)>,
    transfer_calls: Arc<AtomicUsize>,
}

impl Harness {
    fn new(connection: &ManagerConnection, stream: std::net::TcpStream) -> Self {
        stream.set_nonblocking(true).unwrap();
        let stream = TcpStream::from_std(stream).unwrap();
        let port = connection.client();
        let transfer_calls = Arc::new(AtomicUsize::new(0));
        let backend = NoTransfers(transfer_calls.clone());
        let (connector, replies) = mpsc::unbounded_channel();
        // Acquisition IDs and request sequences are independent identities.
        let acquire_seq = AcquireSeqGenerator::new();
        acquire_seq.next().unwrap();
        let orchestrator = Orchestrator::start(
            &OrchestrationConfig {
                shard_count: NonZeroUsize::new(1).unwrap(),
                ..OrchestrationConfig::default()
            },
            SharedServices {
                staging: staging(),
                local_slots: Arc::default(),
                peers: PeerMetadataCache::new(4),
                peer_id: PeerId::new(11),
                acquire_seq,
            },
            Arc::new(Connector(connector)),
            port.clone(),
            SESSION,
            move || Ok(backend),
        )
        .unwrap();
        connection
            .attach_router(
                orchestrator.router(),
                Arc::clone(orchestrator.local_slots()),
            )
            .unwrap();
        orchestrator
            .open_session(CONNECTOR_SESSION, object().namespace().clone(), LIMITS)
            .unwrap();
        Self {
            orchestrator: Some(orchestrator),
            port,
            stream,
            reader: FrameReader::new(MAX_FRAME_BYTES).unwrap(),
            replies,
            transfer_calls,
        }
    }

    fn orchestrator(&self) -> &Orchestrator {
        self.orchestrator.as_ref().unwrap()
    }

    fn operation(&self) -> OperationRef {
        OperationRef::new(CONNECTOR_SESSION, IpcOperationId::new(1))
    }

    fn get(&self) {
        self.orchestrator()
            .get(
                CONNECTOR_SESSION,
                self.operation().operation_id(),
                GetIpcRequest::new(object(), 64, CopySpec::Auto),
                MemoryType::CpuDram,
            )
            .unwrap();
    }

    fn put(&self, kind: PutRequestKind) {
        self.orchestrator()
            .put(
                CONNECTOR_SESSION,
                self.operation().operation_id(),
                PutIpcRequest::new(object(), 16, CopySpec::Auto),
                kind,
                MemoryType::CpuDram,
            )
            .unwrap();
    }

    async fn next(&mut self) -> wire::Message {
        let message =
            tokio::time::timeout(TEST_TIMEOUT, receive_frame(&self.stream, &mut self.reader))
                .await
                .unwrap()
                .unwrap();
        assert_eq!(message.session_id, SESSION.get());
        message
    }

    async fn answer(&self, request: &wire::Message, payload: wire::message::Payload) {
        let response = wire::Message {
            session_id: request.session_id,
            sequence: request.sequence,
            payload: Some(payload),
        };
        let mut frame = OutgoingFrame::encode(&response, MAX_FRAME_BYTES).unwrap();
        tokio::time::timeout(TEST_TIMEOUT, send_frame(&self.stream, &mut frame))
            .await
            .unwrap()
            .unwrap();
    }

    async fn acquired(&self, request: &wire::Message) {
        self.answer(
            request,
            wire::message::Payload::StartGetResponse(convert::start_get_response_to_wire(
                StartGetResponse::Acquired { buffer: buffer(7) },
            )),
        )
        .await;
    }

    async fn ack(&self, request: &wire::Message) {
        self.answer(
            request,
            wire::message::Payload::GenericResponse(wire::GenericResponse {
                code: wire::GenericResponseCode::Success as i32,
                reason: String::new(),
            }),
        )
        .await;
    }

    async fn metadata(&self, request: &wire::Message) {
        let metadata = StableSegmentMetadata::new(
            PoolEpoch::INITIAL,
            NixlRemoteDescriptor::new(0x1000, 0, RpcMemoryType::CpuDram, "remote".into()),
            vec![1],
            vec![2],
        );
        self.answer(
            request,
            wire::message::Payload::StableMetadataQueryResponse(
                convert::stable_metadata_query_response_to_wire(
                    StableMetadataQueryResponse::Metadata(metadata),
                ),
            ),
        )
        .await;
    }

    async fn teardown(&mut self) {
        self.orchestrator().close_session(CONNECTOR_SESSION);
        let (operation, reply) = tokio::time::timeout(TEST_TIMEOUT, self.replies.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(operation, self.operation());
        assert_eq!(reply, ConnectorReply::Completed(Outcome::Aborted));
    }

    fn assert_credit_held(&self, count: usize) {
        assert_eq!(
            self.port.reserve_credits(SESSION, count).unwrap_err(),
            EnqueueError::QueueFull
        );
    }

    async fn credits(&self, count: usize) -> Arc<dyn ManagerReservation> {
        tokio::time::timeout(TEST_TIMEOUT, async {
            loop {
                match self.port.reserve_credits(SESSION, count) {
                    Ok(credits) => return credits,
                    Err(EnqueueError::QueueFull) => tokio::task::yield_now().await,
                    Err(error) => panic!("unexpected reservation failure: {error:?}"),
                }
            }
        })
        .await
        .expect("credits were not returned")
    }

    fn assert_no_effects(&mut self) {
        assert!(self.replies.try_recv().is_err());
        assert_eq!(self.transfer_calls.load(Ordering::Relaxed), 0);
    }
}

async fn assert_shutdown_waits(future: impl Future) {
    // Poll through shutdown's final thread cleanup as well as its admission wait.
    assert!(
        tokio::time::timeout(Duration::from_millis(50), future)
            .await
            .is_err()
    );
}

/// Shuts the connection down while the fake Manager's stream is still open, so
/// the test never causes a disconnect. Shutdown stops the RPC worker without
/// recording a failure, so any failure seen here happened during the test.
fn shut_down_without_failure(connection: &mut ManagerConnection, stream: TcpStream) {
    connection.shutdown().unwrap();
    assert_eq!(*connection.failure().borrow(), None);
    drop(stream);
}

fn assert_completion(request: &wire::Message, acquire_sequence: u64) {
    let Some(wire::message::Payload::Completion(completion)) = &request.payload else {
        panic!("expected Completion, got {request:?}");
    };
    assert_eq!(completion.completions.len(), 1);
    assert_eq!(completion.completions[0].peer_id, 11);
    assert_eq!(completion.completions[0].acquire_seq_num, acquire_sequence);
}

#[test]
fn teardown_waits_for_get_acquisition_and_completion_acknowledgement() {
    let (peer, mut connection, stream) = connect();
    let stream = peer.runtime.block_on(async {
        let mut test = Harness::new(&connection, stream);
        test.get();
        let request = test.next().await;
        let Some(wire::message::Payload::StartGetRequest(get)) = &request.payload else {
            panic!("expected StartGet");
        };
        assert_eq!(get.object_id, Some(convert::object_id_to_wire(&object())));
        assert_eq!(get.destination_capacity, 64);
        assert_ne!(get.acquire_seq_num, request.sequence);
        test.teardown().await;
        test.assert_credit_held(1);
        test.acquired(&request).await;
        let completion = test.next().await;
        assert_completion(&completion, get.acquire_seq_num);
        drop(test.credits(1).await);
        test.assert_credit_held(2);

        let shutdown = test.orchestrator.take().unwrap().shutdown();
        tokio::pin!(shutdown);
        assert_shutdown_waits(shutdown.as_mut()).await;
        test.ack(&completion).await;
        tokio::time::timeout(TEST_TIMEOUT, shutdown).await.unwrap();
        drop(test.credits(2).await);
        test.assert_no_effects();
        test.stream
    });
    shut_down_without_failure(&mut connection, stream);
}

#[test]
fn teardown_during_metadata_keeps_exchange_and_completion_credits_independent() {
    for metadata_first in [true, false] {
        let (peer, mut connection, stream) = connect();
        let stream = peer.runtime.block_on(async {
            let mut test = Harness::new(&connection, stream);
            test.get();
            let request = test.next().await;
            let Some(wire::message::Payload::StartGetRequest(get)) = &request.payload else {
                panic!("expected StartGet");
            };
            assert_ne!(get.acquire_seq_num, request.sequence);
            test.acquired(&request).await;
            let metadata = test.next().await;
            let Some(wire::message::Payload::StableMetadataQueryRequest(query)) = &metadata.payload
            else {
                panic!("expected metadata query");
            };
            assert_eq!(
                query.peer_id,
                buffer(7).slot_ref().slot_id().peer_id().get()
            );
            assert_eq!(
                query.segment_id.as_ref().unwrap().id,
                buffer(7).segment_id().get()
            );
            test.teardown().await;
            let completion = test.next().await;
            assert_completion(&completion, get.acquire_seq_num);
            test.assert_credit_held(1);

            let shutdown = test.orchestrator.take().unwrap().shutdown();
            tokio::pin!(shutdown);
            assert_shutdown_waits(shutdown.as_mut()).await;
            if metadata_first {
                test.metadata(&metadata).await;
                drop(test.credits(1).await);
                test.assert_credit_held(2);
                assert_shutdown_waits(shutdown.as_mut()).await;
                test.ack(&completion).await;
                tokio::time::timeout(TEST_TIMEOUT, shutdown).await.unwrap();
            } else {
                test.ack(&completion).await;
                tokio::time::timeout(TEST_TIMEOUT, shutdown).await.unwrap();
                drop(test.credits(1).await);
                test.assert_credit_held(2);
                test.metadata(&metadata).await;
            }
            drop(test.credits(2).await);
            test.assert_no_effects();
            test.stream
        });
        shut_down_without_failure(&mut connection, stream);
    }
}

#[test]
fn teardown_waits_for_put_or_update_placement_and_abort_response() {
    for kind in [PutRequestKind::Put, PutRequestKind::Upsert] {
        let (peer, mut connection, stream) = connect();
        let stream = peer.runtime.block_on(async {
            let mut test = Harness::new(&connection, stream);
            test.put(kind);
            let request = test.next().await;
            let Some(wire::message::Payload::StartPutRequest(put)) = &request.payload else {
                panic!("expected StartPut");
            };
            assert_eq!(put.object_id, Some(convert::object_id_to_wire(&object())));
            assert_eq!(put.value_length, 16);
            assert_eq!(
                put.request_kind,
                match kind {
                    PutRequestKind::Put => wire::PutRequestKind::Put,
                    PutRequestKind::Upsert => wire::PutRequestKind::Upsert,
                } as i32
            );
            test.teardown().await;
            test.assert_credit_held(1);
            let response = match kind {
                PutRequestKind::Put => StartPutResponse::Put {
                    placement: Placement::Global { buffer: buffer(7) },
                },
                PutRequestKind::Upsert => StartPutResponse::Update {
                    placement: Placement::Global { buffer: buffer(7) },
                    base_version: buffer(3).slot_ref(),
                },
            };
            test.answer(
                &request,
                wire::message::Payload::StartPutResponse(convert::start_put_response_to_wire(
                    response,
                )),
            )
            .await;
            let cleanup = test.next().await;
            let Some(wire::message::Payload::AbortPutRequest(abort)) = &cleanup.payload else {
                panic!("expected AbortPut, got {cleanup:?}");
            };
            assert_eq!(abort.object_id, put.object_id);
            assert_eq!(
                abort.slot_ref,
                Some(convert::slot_ref_to_wire(buffer(7).slot_ref()))
            );
            assert_eq!(abort.mutation_request_seq, request.sequence);
            assert_ne!(cleanup.sequence, request.sequence);
            test.assert_credit_held(1);

            let shutdown = test.orchestrator.take().unwrap().shutdown();
            tokio::pin!(shutdown);
            assert_shutdown_waits(shutdown.as_mut()).await;
            test.answer(
                &cleanup,
                wire::message::Payload::AbortPutResponse(convert::abort_put_response_to_wire(
                    AbortPutResponse::Aborted,
                )),
            )
            .await;
            tokio::time::timeout(TEST_TIMEOUT, shutdown).await.unwrap();
            drop(test.credits(2).await);
            test.assert_no_effects();
            test.stream
        });
        shut_down_without_failure(&mut connection, stream);
    }
}
