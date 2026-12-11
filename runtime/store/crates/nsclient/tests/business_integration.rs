// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real business adapters and TCP transport, with deterministic transfer completion.

#[path = "common/rpc.rs"]
mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use prost::Message as _;

use nixl_store_allocator::{AllocatorError, LocalAllocator, SlotArena, SlotClass, SlotClassLayout};
use nixl_store_manager::business::{Manager, ManagerConfig};
use nixl_store_manager::rpc::tcp as manager_rpc;
use nixl_store_nsclient::manager_connection::ManagerConnection;
use nixl_store_nsclient::orchestration::{
    AcquireSeqGenerator, ConnectorPort, ConnectorReply, CopyOutcome, EnqueueError, OperationRef,
    OrchestrationConfig, Orchestrator, Outcome, PeerMetadataCache, RequestRefusal, ResolvedPeer,
    SharedServices, StagingPool, SubmitError, TransferBackend, TransferPlan, TransferResult,
};
use nixl_store_nsclient::rpc::RpcConfig;
use nixl_store_types::api::{CopySpec, IdentifierLimits, Key, MemoryType, Namespace};
use nixl_store_types::internal::{
    ClearRpcError, GetIpcRequest, IpcOperationId, IpcSessionId, ObjectId, PoolEpoch, PutIpcRequest,
    PutRequestKind, RegionId, SizeClassId, SizeQueryRpcError, SlotIndex, StartPutError,
    TransferError,
};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};
use tokio::sync::mpsc;

const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const LIMITS: IdentifierLimits = IdentifierLimits::new(64, 64);

fn registration() -> wire::RegisterRequest {
    wire::RegisterRequest {
        protocol_version: u32::from(PROTOCOL_VERSION.get()),
        segments: vec![wire::SegmentInfo {
            segment_id: 1,
            region_id: 2,
            pool_epoch: 1,
            memory_type: wire::MemoryType::CpuDram as i32,
            allocation_authority: wire::AllocationAuthority::Manager as i32,
            allocation_constraints: Some(wire::AllocationConstraints {
                minimum_object_size_bytes: 1,
                maximum_object_size_bytes: 64,
                // 64-byte slots only.
                alignment_bytes: 64,
            }),
            total_capacity_bytes: 256,
            transport_metadata: vec![2, 3],
            base_address: 0x1000,
            device_id: 0,
            remote_agent: "adapter-integration-test".into(),
            capacity_report: None,
        }],
        transport_metadata: vec![4, 5],
        ..Default::default()
    }
}

fn start_manager() -> Manager {
    Manager::start(
        manager_rpc::RpcConfig {
            incoming_request_queue_count: 3,
            per_peer_request_queue_capacity: 2,
            register_timeout: TEST_TIMEOUT,
            ..manager_rpc::RpcConfig::new("127.0.0.1:0".parse().unwrap())
        },
        ManagerConfig::default(),
    )
    .unwrap()
}

fn connect(manager: &Manager) -> ManagerConnection {
    connect_with_registration(manager, registration())
}

fn connect_with_registration(
    manager: &Manager,
    registration: wire::RegisterRequest,
) -> ManagerConnection {
    ManagerConnection::start(
        RpcConfig {
            incoming_response_queue_capacity: 2,
            max_in_flight_requests: 2,
            connect_timeout: TEST_TIMEOUT,
            register_timeout: TEST_TIMEOUT,
            ..RpcConfig::new(manager.local_addr())
        },
        registration,
        LIMITS,
    )
    .unwrap()
}

fn staging() -> StagingPool {
    let layout = SlotClassLayout::try_new(SlotIndex::new(0), 2, 64, 0, 64, 128).unwrap();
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

#[derive(Debug)]
struct Connector(mpsc::UnboundedSender<(OperationRef, ConnectorReply)>);

impl ConnectorPort for Connector {
    fn reply(&self, operation: OperationRef, reply: ConnectorReply) {
        self.0.send((operation, reply)).unwrap();
    }
}

struct Transfers(Arc<Mutex<Vec<TransferPlan>>>);

impl TransferBackend for Transfers {
    type Request = ();

    fn submit(&mut self, plan: &TransferPlan) -> Result<Self::Request, TransferError> {
        self.0.lock().unwrap().push(plan.clone());
        Ok(())
    }

    fn poll(&mut self, _: &mut Self::Request) -> Option<TransferResult> {
        Some(Ok(()))
    }

    fn abandon(&mut self, _: Self::Request) {
        panic!("test transfer unexpectedly passed its deadline");
    }

    fn fence(&mut self, _: &ResolvedPeer) -> Result<(), TransferError> {
        panic!("successful test transfers need no fence");
    }
}

#[test]
fn global_puts_reuse_operation_credits_through_real_business_adapters() {
    let mut manager = start_manager();
    let mut connection = connect(&manager);
    let binding = connection.wait_registered().unwrap();
    let port = connection.client();
    let transfers = Arc::new(Mutex::new(Vec::new()));
    let recorded = transfers.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        assert_eq!(connection.registered().await.unwrap(), binding);
        let orchestrator = Orchestrator::start(
            &OrchestrationConfig::default(),
            SharedServices {
                staging: staging(),
                local_slots: Arc::default(),
                // No seed: the first PUT must get metadata through RPC.
                peers: PeerMetadataCache::new(4),
                peer_id: binding.peer_id,
                acquire_seq: AcquireSeqGenerator::new(),
            },
            Arc::new(Connector(connector)),
            port.clone(),
            binding.session_id,
            move || Ok(Transfers(recorded)),
        )
        .unwrap();
        connection.attach_router(orchestrator.router()).unwrap();
        let session = IpcSessionId::new(1);
        let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
        orchestrator
            .open_session(session, namespace.clone(), LIMITS)
            .unwrap();

        let mut first_slot = None;
        for id in 1..=3 {
            let operation_id = IpcOperationId::new(id);
            let operation = OperationRef::new(session, operation_id);
            let key_id = if id == 3 { 1u64 } else { id };
            let object = ObjectId::new(
                namespace.clone(),
                Key::try_new(&key_id.to_be_bytes(), LIMITS).unwrap(),
            );
            orchestrator
                .put(
                    session,
                    operation_id,
                    PutIpcRequest::new(object, 16, CopySpec::Auto),
                    if id == 3 {
                        PutRequestKind::Upsert
                    } else {
                        PutRequestKind::Put
                    },
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .expect("PUT did not publish staging")
                .unwrap();
            assert_eq!(owner, operation);
            assert!(matches!(reply, ConnectorReply::ToStore(_)));
            assert!(matches!(
                port.reserve_credits(binding.session_id, 1),
                Err(EnqueueError::QueueFull)
            ));
            orchestrator.copy_done(operation, CopyOutcome::Success);
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .expect("PUT did not finish")
                .unwrap();
            assert_eq!(owner, operation);
            let ConnectorReply::Completed(Outcome::Stored(buffer)) = reply else {
                panic!("expected committed PUT, got {reply:?}");
            };
            assert_eq!(buffer.slot_ref().slot_id().peer_id(), binding.peer_id);
            assert_eq!(buffer.length(), 16);
            if id == 1 {
                first_slot = Some(buffer.slot_ref());
            }
            if id == 3 {
                // Updating the first key succeeds only when Commit echoes its
                // captured base version; it writes a distinct occupancy.
                assert_ne!(buffer.slot_ref(), first_slot.unwrap());
            }
            // Two credits cover placement, metadata lookup, and Commit through
            // reuse, and both return when the operation retires.
            drop(port.reserve_credits(binding.session_id, 2).unwrap());
        }
        orchestrator.close_session(session);
        orchestrator.shutdown().await;
    });
    let plans = transfers.lock().unwrap();
    assert_eq!(plans.len(), 3);
    for plan in plans.iter() {
        let TransferPlan::Write(plan) = plan else {
            panic!("expected PUT write");
        };
        assert_eq!(plan.peer.metadata().transport_metadata(), &[2, 3]);
        assert_eq!(plan.peer.metadata().connection_metadata(), &[4, 5]);
        assert_eq!(plan.local.length(), 16);
    }
    drop(plans);
    assert!(connection.failure().borrow().is_none());
    assert!(manager.failure().borrow().is_none());
    connection.shutdown().unwrap();
    manager.shutdown().unwrap();
}

#[test]
fn failed_put_quarantines_memory_and_reuses_credits_without_losing_manager() {
    struct FailingWrite(Arc<Mutex<bool>>);

    impl TransferBackend for FailingWrite {
        type Request = ();

        fn submit(&mut self, plan: &TransferPlan) -> Result<(), TransferError> {
            assert!(matches!(plan, TransferPlan::Write(_)));
            Ok(())
        }

        fn poll(&mut self, _: &mut ()) -> Option<TransferResult> {
            Some(Err(TransferError::BackendFailure))
        }

        fn abandon(&mut self, _: ()) {
            panic!("test transfer unexpectedly passed its deadline");
        }

        fn fence(&mut self, _: &ResolvedPeer) -> Result<(), TransferError> {
            let mut fenced = self.0.lock().unwrap();
            assert!(!*fenced);
            *fenced = true;
            Ok(())
        }
    }

    let mut manager = start_manager();
    let mut snapshot = registration();
    snapshot.segments[0].total_capacity_bytes = 64;
    let mut connection = connect_with_registration(&manager, snapshot);
    let binding = connection.wait_registered().unwrap();
    let port = connection.client();
    let staging_layout = SlotClassLayout::try_new(SlotIndex::new(0), 1, 64, 0, 64, 64).unwrap();
    let staging_allocator = Arc::new(LocalAllocator::staging_only(
        SlotArena::try_new(
            RegionId::new(1),
            vec![SlotClass::new(SizeClassId::new(1), staging_layout)],
        )
        .unwrap(),
    ));
    let fenced = Arc::new(Mutex::new(false));
    let fence_record = fenced.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig::default(),
                SharedServices {
                    staging: StagingPool::new(staging_allocator.clone(), PoolEpoch::INITIAL, 64),
                    local_slots: Arc::default(),
                    peers: PeerMetadataCache::new(4),
                    peer_id: binding.peer_id,
                    acquire_seq: AcquireSeqGenerator::new(),
                },
                Arc::new(Connector(connector)),
                port.clone(),
                binding.session_id,
                move || Ok(FailingWrite(fence_record)),
            )
            .unwrap();
            connection.attach_router(orchestrator.router()).unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"failed-write", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(namespace, Key::try_new(b"value", LIMITS).unwrap());
            let operation = OperationRef::new(session, IpcOperationId::new(1));
            orchestrator
                .put(
                    session,
                    operation.operation_id(),
                    PutIpcRequest::new(object.clone(), 16, CopySpec::Auto),
                    PutRequestKind::Put,
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, operation);
            assert!(matches!(reply, ConnectorReply::ToStore(_)));
            orchestrator.copy_done(operation, CopyOutcome::Success);
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, operation);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::TransferFailed(TransferError::BackendFailure))
            );

            // The caller sees failure before fencing and Manager cleanup finish.
            let credits = tokio::time::timeout(TEST_TIMEOUT, async {
                loop {
                    match port.reserve_credits(binding.session_id, 2) {
                        Ok(credits) => break credits,
                        Err(EnqueueError::QueueFull) => {
                            tokio::time::sleep(Duration::from_millis(1)).await;
                        }
                        Err(error) => panic!("Manager connection failed during cleanup: {error:?}"),
                    }
                }
            })
            .await
            .expect("WriteFailed and AbortPut did not return both credits");
            drop(credits);
            assert!(*fenced.lock().unwrap());
            assert!(matches!(
                staging_allocator.allocate_staging(16),
                Err(AllocatorError::InsufficientCapacity)
            ));

            let query = OperationRef::new(session, IpcOperationId::new(2));
            orchestrator
                .size_query(session, query.operation_id(), object.clone())
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, query);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::SizeQueryRejected(
                    SizeQueryRpcError::MissingKey
                ))
            );

            // AbortPut canceled admission, but the sole destination slot stays quarantined.
            let retry = OperationRef::new(session, IpcOperationId::new(3));
            orchestrator
                .put(
                    session,
                    retry.operation_id(),
                    PutIpcRequest::new(object, 16, CopySpec::Auto),
                    PutRequestKind::Put,
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, retry);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::PutRejected(
                    StartPutError::InsufficientCapacity
                ))
            );
            orchestrator.close_session(session);
            orchestrator.shutdown().await;
        });
    assert!(connection.failure().borrow().is_none());
    assert!(manager.failure().borrow().is_none());
    connection.shutdown().unwrap();
    manager.shutdown().unwrap();
}

async fn put_value(
    orchestrator: &Orchestrator,
    replies: &mut mpsc::UnboundedReceiver<(OperationRef, ConnectorReply)>,
    operation: OperationRef,
    object: &ObjectId,
) {
    orchestrator
        .put(
            operation.session_id(),
            operation.operation_id(),
            PutIpcRequest::new(object.clone(), 16, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap();
    let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(owner, operation);
    assert!(matches!(reply, ConnectorReply::ToStore(_)));
    orchestrator.copy_done(operation, CopyOutcome::Success);
    let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(owner, operation);
    assert!(matches!(
        reply,
        ConnectorReply::Completed(Outcome::Stored(_))
    ));
}

#[test]
fn clear_and_size_query_reuse_credits_and_global_capacity() {
    let mut manager = start_manager();
    let mut snapshot = registration();
    snapshot.segments[0].total_capacity_bytes = 64;
    let mut connection = connect_with_registration(&manager, snapshot);
    let binding = connection.wait_registered().unwrap();
    let port = connection.client();
    let transfers = Arc::new(Mutex::new(Vec::new()));
    let recorded = transfers.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig::default(),
                SharedServices {
                    staging: staging(),
                    local_slots: Arc::default(),
                    peers: PeerMetadataCache::new(4),
                    peer_id: binding.peer_id,
                    acquire_seq: AcquireSeqGenerator::new(),
                },
                Arc::new(Connector(connector)),
                port.clone(),
                binding.session_id,
                move || Ok(Transfers(recorded)),
            )
            .unwrap();
            connection.attach_router(orchestrator.router()).unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"clear-size-query", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(namespace, Key::try_new(b"value", LIMITS).unwrap());

            put_value(
                &orchestrator,
                &mut replies,
                OperationRef::new(session, IpcOperationId::new(1)),
                &object,
            )
            .await;

            // Leave one credit for each query or clear, including its response.
            let held_credit = port.reserve_credits(binding.session_id, 1).unwrap();
            for (id, query_outcome, clear_outcome) in [
                (2, Outcome::Size(16), Outcome::Cleared),
                (
                    4,
                    Outcome::SizeQueryRejected(SizeQueryRpcError::MissingKey),
                    Outcome::ClearRejected(ClearRpcError::MissingKey),
                ),
            ] {
                let query = OperationRef::new(session, IpcOperationId::new(id));
                orchestrator
                    .size_query(session, query.operation_id(), object.clone())
                    .unwrap();
                let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(owner, query);
                assert_eq!(reply, ConnectorReply::Completed(query_outcome));
                drop(port.reserve_credits(binding.session_id, 1).unwrap());

                let clear = OperationRef::new(session, IpcOperationId::new(id + 1));
                orchestrator
                    .clear(session, clear.operation_id(), object.clone())
                    .unwrap();
                let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(owner, clear);
                assert_eq!(reply, ConnectorReply::Completed(clear_outcome));
                drop(port.reserve_credits(binding.session_id, 1).unwrap());
            }
            assert_eq!(transfers.lock().unwrap().len(), 1);
            drop(held_credit);

            // The cleared value occupied the only Global slot. This PUT also
            // needs both RPC credits, so it proves both resources were returned.
            put_value(
                &orchestrator,
                &mut replies,
                OperationRef::new(session, IpcOperationId::new(6)),
                &object,
            )
            .await;
            drop(port.reserve_credits(binding.session_id, 2).unwrap());
            orchestrator.close_session(session);
            orchestrator.shutdown().await;
        });
    let plans = transfers.lock().unwrap();
    assert_eq!(plans.len(), 2);
    assert!(
        plans
            .iter()
            .all(|plan| matches!(plan, TransferPlan::Write(_)))
    );
    drop(plans);
    assert!(connection.failure().borrow().is_none());
    assert!(manager.failure().borrow().is_none());
    connection.shutdown().unwrap();
    manager.shutdown().unwrap();
}

#[test]
fn undersized_get_reports_required_length_without_retaining_a_reader() {
    let mut manager = start_manager();
    let mut snapshot = registration();
    snapshot.segments[0].total_capacity_bytes = 64;
    let mut connection = connect_with_registration(&manager, snapshot);
    let binding = connection.wait_registered().unwrap();
    let port = connection.client();
    let transfers = Arc::new(Mutex::new(Vec::new()));
    let recorded = transfers.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig::default(),
                SharedServices {
                    staging: staging(),
                    local_slots: Arc::default(),
                    peers: PeerMetadataCache::new(4),
                    peer_id: binding.peer_id,
                    acquire_seq: AcquireSeqGenerator::new(),
                },
                Arc::new(Connector(connector)),
                port.clone(),
                binding.session_id,
                move || Ok(Transfers(recorded)),
            )
            .unwrap();
            connection.attach_router(orchestrator.router()).unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"get-capacity", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(namespace, Key::try_new(b"value", LIMITS).unwrap());

            put_value(
                &orchestrator,
                &mut replies,
                OperationRef::new(session, IpcOperationId::new(1)),
                &object,
            )
            .await;
            drop(port.reserve_credits(binding.session_id, 2).unwrap());

            for (id, capacity) in [(2, 1), (3, 15)] {
                let operation = OperationRef::new(session, IpcOperationId::new(id));
                orchestrator
                    .get(
                        session,
                        operation.operation_id(),
                        GetIpcRequest::new(object.clone(), capacity, CopySpec::Auto),
                        MemoryType::CpuDram,
                    )
                    .unwrap();
                let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(owner, operation);
                assert!(matches!(
                    reply,
                    ConnectorReply::Completed(Outcome::BufferTooSmall(16))
                ));
                assert_eq!(transfers.lock().unwrap().len(), 1);
                drop(port.reserve_credits(binding.session_id, 2).unwrap());
            }

            let clear = OperationRef::new(session, IpcOperationId::new(4));
            orchestrator
                .clear(session, clear.operation_id(), object.clone())
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, clear);
            assert!(matches!(reply, ConnectorReply::Completed(Outcome::Cleared)));

            // A leaked GET reference would keep the sole slot draining after CLEAR.
            put_value(
                &orchestrator,
                &mut replies,
                OperationRef::new(session, IpcOperationId::new(5)),
                &object,
            )
            .await;
            drop(port.reserve_credits(binding.session_id, 2).unwrap());
            orchestrator.close_session(session);
            orchestrator.shutdown().await;
        });
    assert_eq!(transfers.lock().unwrap().len(), 2);
    assert!(connection.failure().borrow().is_none());
    assert!(manager.failure().borrow().is_none());
    connection.shutdown().unwrap();
    manager.shutdown().unwrap();
}

#[test]
fn negotiated_frame_limit_refuses_oversized_operations_before_admission() {
    let mut manager = Manager::start(
        manager_rpc::RpcConfig {
            max_frame_bytes: 256,
            per_peer_request_queue_capacity: 2,
            register_timeout: TEST_TIMEOUT,
            ..manager_rpc::RpcConfig::new("127.0.0.1:0".parse().unwrap())
        },
        ManagerConfig::default(),
    )
    .unwrap();
    let limits = IdentifierLimits::new(512, 64);
    let mut snapshot = registration();
    // One physical slot makes an accidental oversized-operation admission
    // observable: the later small PUT would then have nowhere to go.
    snapshot.segments[0].total_capacity_bytes = 64;
    let mut connection = ManagerConnection::start(
        RpcConfig {
            client_id_suffix: Some("frame-preflight".into()),
            incoming_response_queue_capacity: 2,
            max_frame_bytes: 4096,
            connect_timeout: TEST_TIMEOUT,
            register_timeout: TEST_TIMEOUT,
            ..RpcConfig::new(manager.local_addr())
        },
        snapshot,
        limits,
    )
    .unwrap();
    let binding = connection.wait_registered().unwrap();
    let port = connection.client();
    let transfers = Arc::new(Mutex::new(Vec::new()));
    let recorded = transfers.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let config = OrchestrationConfig {
            process_admission_limit: 1,
            session_admission_limit: 1,
            get_completion_credits: 2,
            ..OrchestrationConfig::default()
        };
        let orchestrator = Orchestrator::start(
            &config,
            SharedServices {
                staging: staging(),
                local_slots: Arc::default(),
                peers: PeerMetadataCache::new(4),
                peer_id: binding.peer_id,
                acquire_seq: AcquireSeqGenerator::new(),
            },
            Arc::new(Connector(connector)),
            port.clone(),
            binding.session_id,
            move || Ok(Transfers(recorded)),
        ).unwrap();
        connection.attach_router(orchestrator.router()).unwrap();
        let session = IpcSessionId::new(1);
        let namespace = Namespace::try_new(b"frame", limits).unwrap();
        orchestrator.open_session(session, namespace.clone(), limits).unwrap();
        let oversized = ObjectId::new(namespace.clone(), Key::try_new(&[b'k'; 128], limits).unwrap());
        let initial = wire::Message {
            session_id: binding.session_id.get(),
            sequence: 1,
            payload: Some(wire::message::Payload::StartPutRequest(
                nixl_store_types::manager_rpc::start_put_request_to_wire(
                    &nixl_store_types::internal::StartPutRequest::new(oversized.clone(), 16, None),
                ),
            )),
        };
        // StartPut alone fits; admission must also leave room for the larger
        // Commit/Abort exchanges and identifier growth later in the operation.
        assert!(initial.encoded_len() <= 256);
        assert!(matches!(
            orchestrator.put(
                session,
                IpcOperationId::new(1),
                PutIpcRequest::new(oversized.clone(), 16, CopySpec::Auto),
                PutRequestKind::Put,
                MemoryType::CpuDram,
            ),
            Err(SubmitError::Refused(RequestRefusal::ManagerMessageTooLarge { size, maximum: 256 })) if size > 256
        ));
        assert!(replies.try_recv().is_err());
        assert!(transfers.lock().unwrap().is_empty());
        let get_size = |key_length, destination_capacity| wire::Message {
            session_id: u64::MAX,
            sequence: u64::MAX,
            payload: Some(wire::message::Payload::StartGetRequest(wire::StartGetRequest {
                object_id: Some(wire::ObjectId {
                    namespace: b"frame".to_vec(),
                    key: vec![b'g'; key_length],
                }),
                acquire_seq_num: u64::MAX,
                destination_capacity,
            })),
        }.encoded_len();
        // The added capacity must be included in admission's full-width bound.
        let key_length = (1..=512).find(|&length|
            get_size(length, 0) <= 256 && get_size(length, u64::MAX) > 256
        ).unwrap();
        let oversized_get = ObjectId::new(
            namespace.clone(), Key::try_new(&vec![b'g'; key_length], limits).unwrap(),
        );
        assert!(matches!(
            orchestrator.get(
                session,
                IpcOperationId::new(5),
                GetIpcRequest::new(oversized_get, 1, CopySpec::Auto),
                MemoryType::CpuDram,
            ),
            Err(SubmitError::Refused(RequestRefusal::ManagerMessageTooLarge { size, maximum: 256 })) if size > 256
        ));
        assert!(replies.try_recv().is_err());
        drop(port.reserve_credits(binding.session_id, 2).unwrap());
        // A size query or clear of the same key sends only the key, so it fits.
        orchestrator.size_query(session, IpcOperationId::new(3), oversized.clone()).unwrap();
        let (_, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv()).await.unwrap().unwrap();
        assert!(matches!(
            reply,
            ConnectorReply::Completed(Outcome::SizeQueryRejected(SizeQueryRpcError::MissingKey))
        ));
        orchestrator.clear(session, IpcOperationId::new(4), oversized).unwrap();
        let (_, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv()).await.unwrap().unwrap();
        assert!(matches!(
            reply,
            ConnectorReply::Completed(Outcome::ClearRejected(ClearRpcError::MissingKey))
        ));
        // Rejection releases all transport quota, and did not consume the one
        // local operation permit or the Manager's one allocation slot.
        drop(port.reserve_credits(binding.session_id, 2).unwrap());
        let operation = OperationRef::new(session, IpcOperationId::new(2));
        let small = ObjectId::new(namespace, Key::try_new(b"small", limits).unwrap());
        orchestrator.put(
            session,
            operation.operation_id(),
            PutIpcRequest::new(small, 16, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        ).unwrap();
        let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv()).await.unwrap().unwrap();
        assert_eq!(owner, operation);
        assert!(matches!(reply, ConnectorReply::ToStore(_)));
        orchestrator.copy_done(operation, CopyOutcome::Success);
        let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv()).await.unwrap().unwrap();
        assert_eq!(owner, operation);
        assert!(matches!(reply, ConnectorReply::Completed(Outcome::Stored(_))));
        assert_eq!(transfers.lock().unwrap().len(), 1);
        drop(port.reserve_credits(binding.session_id, 2).unwrap());
        orchestrator.close_session(session);
        orchestrator.shutdown().await;
    });
    assert!(connection.failure().borrow().is_none());
    assert!(manager.failure().borrow().is_none());
    connection.shutdown().unwrap();
    manager.shutdown().unwrap();
}

#[test]
fn one_registered_client_disconnect_stops_the_manager_and_the_other_client() {
    let mut manager = start_manager();
    let mut first = connect(&manager);
    let mut second = connect(&manager);
    first.wait_registered().unwrap();
    let binding = second.wait_registered().unwrap();
    let mut manager_failure = manager.failure();
    let mut second_failure = second.failure();
    first.shutdown().unwrap();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            tokio::time::timeout(
                TEST_TIMEOUT,
                manager_failure.wait_for(|reason| reason.is_some()),
            )
            .await
            .expect("Manager did not stop after established-client loss")
            .unwrap();
            tokio::time::timeout(
                TEST_TIMEOUT,
                second_failure.wait_for(|reason| reason.is_some()),
            )
            .await
            .expect("other NSClient did not stop after Manager loss")
            .unwrap();
        });
    assert!(matches!(
        second.client().reserve_credits(binding.session_id, 1),
        Err(EnqueueError::Unavailable)
    ));
    second.shutdown().unwrap();
    manager.shutdown().unwrap();
}

#[test]
fn disconnect_ends_an_admitted_operation_waiting_for_a_manager_reply() {
    let peer = common::Manager::new();
    let mut connection =
        ManagerConnection::start(peer.config(), common::registration(), LIMITS).unwrap();
    let mut stream = peer.accept_registration();
    common::send(&mut stream, &common::registered(11, 17));
    let binding = connection.wait_registered().unwrap();
    let mut failure = connection.failure();
    let transfers = Arc::new(Mutex::new(Vec::new()));
    let recorded = transfers.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig::default(),
                SharedServices {
                    staging: staging(),
                    local_slots: Arc::default(),
                    peers: PeerMetadataCache::new(4),
                    peer_id: binding.peer_id,
                    acquire_seq: AcquireSeqGenerator::new(),
                },
                Arc::new(Connector(connector)),
                connection.client(),
                binding.session_id,
                move || Ok(Transfers(recorded)),
            )
            .unwrap();
            connection.attach_router(orchestrator.router()).unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let operation_id = IpcOperationId::new(1);
            let operation = OperationRef::new(session, operation_id);
            let object = ObjectId::new(namespace, Key::try_new(b"waiting", LIMITS).unwrap());
            orchestrator
                .put(
                    session,
                    operation_id,
                    PutIpcRequest::new(object, 16, CopySpec::Auto),
                    PutRequestKind::Put,
                    MemoryType::CpuDram,
                )
                .unwrap();
            // Keep the shard runtime running while the independent peer waits
            // for the request. Drop TCP without replying or publishing staging.
            tokio::task::spawn_blocking(move || {
                let request = common::receive(&mut stream);
                assert!(matches!(
                    request.payload,
                    Some(wire::message::Payload::StartPutRequest(_))
                ));
                drop(stream);
            })
            .await
            .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .expect("session loss did not end the operation")
                .unwrap();
            assert_eq!(owner, operation);
            assert!(matches!(
                reply,
                ConnectorReply::Completed(Outcome::ManagerSessionLost)
            ));
            tokio::time::timeout(TEST_TIMEOUT, failure.wait_for(|reason| reason.is_some()))
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(
                connection.client().reserve_credits(binding.session_id, 1),
                Err(EnqueueError::Unavailable)
            ));
            tokio::time::timeout(TEST_TIMEOUT, orchestrator.shutdown())
                .await
                .expect("shutdown waited for a reply after connection loss");
        });
    assert!(transfers.lock().unwrap().is_empty());
    connection.shutdown().unwrap();
}

#[test]
fn local_proposal_accepted_and_committed_over_wire_binds_slot_and_reports_value_length() {
    use nixl_store_allocator::{BuddyArena, BuddyLayout, LocalSegmentAllocator};
    use nixl_store_nsclient::{LocalSlots, SlotCounts};
    use nixl_store_types::internal::{
        AllocationAuthority, AllocationConstraints, CommitResponse, LocalPublish, Placement,
        SegmentId, StartPutResponse,
    };
    use nixl_store_types::manager_rpc as convert;

    let peer = common::Manager::new();
    let mut connection =
        ManagerConnection::start(peer.config(), common::registration(), LIMITS).unwrap();
    let mut stream = peer.accept_registration();
    common::send(&mut stream, &common::registered(11, 17));
    let binding = connection.wait_registered().unwrap();
    let transfers = Arc::new(Mutex::new(Vec::new()));
    let recorded = transfers.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();

    let local_region = RegionId::new(3);
    let local_segment = SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap();
    let layout = BuddyLayout::try_new(128, 64, 128).unwrap();
    let arena = BuddyArena::try_new(local_region, SlotIndex::FIRST_LOCAL, layout).unwrap();
    let local_slots = Arc::new(LocalSlots::new(vec![(
        LocalSegmentAllocator::new(local_segment, arena),
        PoolEpoch::new(5),
        AllocationConstraints::new(1, 128, 64),
    )]));
    let slots_for_orchestrator = Arc::clone(&local_slots);

    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let config = OrchestrationConfig {
                local_proposals: true,
                ..OrchestrationConfig::default()
            };
            let orchestrator = Orchestrator::start(
                &config,
                SharedServices {
                    staging: staging(),
                    local_slots: slots_for_orchestrator,
                    peers: PeerMetadataCache::new(4),
                    peer_id: binding.peer_id,
                    acquire_seq: AcquireSeqGenerator::new(),
                },
                Arc::new(Connector(connector)),
                connection.client(),
                binding.session_id,
                move || Ok(Transfers(recorded)),
            )
            .unwrap();
            connection.attach_router(orchestrator.router()).unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let operation_id = IpcOperationId::new(1);
            let operation = OperationRef::new(session, operation_id);
            let object = ObjectId::new(namespace, Key::try_new(b"local-commit", LIMITS).unwrap());
            orchestrator
                .put(
                    session,
                    operation_id,
                    PutIpcRequest::new(object.clone(), 10, CopySpec::Auto),
                    PutRequestKind::Put,
                    MemoryType::CpuDram,
                )
                .unwrap();

            // The Local slot is published with value length 10 before the Manager answers.
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, operation);
            let ConnectorReply::ToStore(range) = reply else {
                panic!("expected ToStore, got {reply:?}");
            };
            assert_eq!(range.region_id(), local_region);
            assert_eq!(range.length(), 10);
            orchestrator.copy_done(operation, CopyOutcome::Success);

            let object_for_peer = object.clone();
            tokio::task::spawn_blocking(move || {
                let start_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::StartPutRequest(wire_put)) =
                    start_msg.payload.clone()
                else {
                    panic!("expected StartPutRequest");
                };
                let start = convert::start_put_request_from_wire(wire_put, LIMITS).unwrap();
                assert_eq!(start.value_length(), 10);
                let proposal = start
                    .local_proposal()
                    .expect("wire StartPutRequest must carry local_proposal")
                    .buffer();
                assert_eq!(proposal.segment_id(), local_segment);
                assert_eq!(proposal.length(), 64);

                let accepted = wire::Message {
                    session_id: start_msg.session_id,
                    sequence: start_msg.sequence,
                    payload: Some(wire::message::Payload::StartPutResponse(
                        convert::start_put_response_to_wire(StartPutResponse::Put {
                            placement: Placement::LocalAccepted { buffer: proposal },
                        }),
                    )),
                };
                common::send(&mut stream, &accepted);

                let commit_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::CommitRequest(wire_commit)) =
                    commit_msg.payload.clone()
                else {
                    panic!("expected CommitRequest");
                };
                let commit = convert::commit_request_from_wire(wire_commit, LIMITS).unwrap();
                assert_eq!(commit.slot_ref(), proposal.slot_ref());

                let committed = wire::Message {
                    session_id: commit_msg.session_id,
                    sequence: commit_msg.sequence,
                    payload: Some(wire::message::Payload::CommitResponse(
                        convert::commit_response_to_wire(CommitResponse::Committed {
                            publish: Some(LocalPublish::new(
                                object_for_peer,
                                proposal.slot_ref(),
                                10,
                            )),
                        }),
                    )),
                };
                common::send(&mut stream, &committed);
            })
            .await
            .unwrap();

            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, operation);
            let ConnectorReply::Completed(Outcome::Stored(stored)) = reply else {
                panic!("expected Stored, got {reply:?}");
            };
            assert_eq!(stored.segment_id(), local_segment);
            assert_eq!(stored.length(), 10);

            tokio::time::timeout(TEST_TIMEOUT, orchestrator.shutdown())
                .await
                .unwrap();
        });

    assert!(transfers.lock().unwrap().is_empty());
    assert_eq!(
        local_slots.counts(),
        vec![(
            local_segment,
            SlotCounts {
                proposed: 0,
                bound: 1,
                orphaned: 0,
                quarantined: 0,
                allocated_bytes: 64,
            },
        )]
    );
    connection.shutdown().unwrap();
}
