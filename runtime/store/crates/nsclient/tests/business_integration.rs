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
        connection
            .attach_router(
                orchestrator.router(),
                Arc::clone(orchestrator.local_slots()),
            )
            .unwrap();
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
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
        connection.attach_router(orchestrator.router(), Arc::clone(orchestrator.local_slots())).unwrap();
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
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
    let arena = BuddyArena::try_new(local_region, SlotIndex::new(0), layout).unwrap();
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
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

mod local_fence_wire_helpers {
    use std::net::TcpStream;
    use std::sync::Arc;

    use nixl_store_allocator::{BuddyArena, BuddyLayout, LocalSegmentAllocator};
    use nixl_store_nsclient::LocalSlots;
    use nixl_store_nsclient::orchestration::{
        ConnectorReply, CopyOutcome, OperationRef, Orchestrator, Outcome,
    };
    use nixl_store_types::api::{CopySpec, MemoryType};
    use nixl_store_types::internal::{
        AllocationAuthority, AllocationConstraints, CommitResponse, IpcOperationId, IpcSessionId,
        LocalPublish, ObjectId, Placement, PoolEpoch, PutIpcRequest, PutRequestKind, RegionId,
        RpcSessionId, SegmentId, SlotIndex, SlotRef, StartPutResponse,
    };
    use nixl_store_types::manager_rpc::{self as convert, wire};
    use tokio::sync::mpsc;

    use super::{LIMITS, TEST_TIMEOUT, common};

    pub(super) fn local_slots() -> (SegmentId, Arc<LocalSlots>) {
        let segment = SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap();
        let layout = BuddyLayout::try_new(128, 64, 128).unwrap();

        let arena = BuddyArena::try_new(RegionId::new(3), SlotIndex::new(0), layout).unwrap();
        let slots = Arc::new(LocalSlots::new(vec![(
            LocalSegmentAllocator::new(segment, arena),
            PoolEpoch::new(5),
            AllocationConstraints::new(1, 128, 64),
        )]));
        (segment, slots)
    }

    pub(super) async fn commit_local_put(
        orchestrator: &Orchestrator,
        replies: &mut mpsc::UnboundedReceiver<(OperationRef, ConnectorReply)>,
        mut stream: TcpStream,
        session: IpcSessionId,
        operation_id: IpcOperationId,
        object: &ObjectId,
        kind: PutRequestKind,
    ) -> (TcpStream, SlotRef) {
        let operation = OperationRef::new(session, operation_id);
        orchestrator
            .put(
                session,
                operation_id,
                PutIpcRequest::new(object.clone(), 10, CopySpec::Auto),
                kind,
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

        let object_for_peer = object.clone();
        let (stream, slot_ref) = tokio::task::spawn_blocking(move || {
            let start_msg = common::receive(&mut stream);
            let Some(wire::message::Payload::StartPutRequest(wire_put)) = start_msg.payload.clone()
            else {
                panic!("expected StartPutRequest, got {start_msg:?}");
            };
            let start = convert::start_put_request_from_wire(wire_put, LIMITS).unwrap();
            let proposal = start
                .local_proposal()
                .expect("wire StartPutRequest must carry local_proposal")
                .buffer();
            common::send(
                &mut stream,
                &wire::Message {
                    session_id: start_msg.session_id,
                    sequence: start_msg.sequence,
                    payload: Some(wire::message::Payload::StartPutResponse(
                        convert::start_put_response_to_wire(StartPutResponse::Put {
                            placement: Placement::LocalAccepted { buffer: proposal },
                        }),
                    )),
                },
            );

            let commit_msg = common::receive(&mut stream);
            let Some(wire::message::Payload::CommitRequest(wire_commit)) =
                commit_msg.payload.clone()
            else {
                panic!("expected CommitRequest, got {commit_msg:?}");
            };
            let commit = convert::commit_request_from_wire(wire_commit, LIMITS).unwrap();
            assert_eq!(commit.slot_ref(), proposal.slot_ref());
            common::send(
                &mut stream,
                &wire::Message {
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
                },
            );
            (stream, proposal.slot_ref())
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
        assert_eq!(stored.slot_ref(), slot_ref);
        (stream, slot_ref)
    }

    pub(super) async fn manager_call(
        mut stream: TcpStream,
        rpc_session: RpcSessionId,
        sequence: u64,
        payload: wire::message::Payload,
    ) -> (TcpStream, wire::message::Payload) {
        tokio::task::spawn_blocking(move || {
            common::send(
                &mut stream,
                &wire::Message {
                    session_id: rpc_session.get(),
                    sequence,
                    payload: Some(payload),
                },
            );
            let reply = common::receive(&mut stream);
            assert_eq!(
                (reply.session_id, reply.sequence),
                (rpc_session.get(), sequence)
            );
            let payload = reply
                .payload
                .expect("Manager request reply must have a payload");
            (stream, payload)
        })
        .await
        .unwrap()
    }
}

#[test]
fn wire_local_put_fence_and_release_reclaim_slot() {
    use local_fence_wire_helpers::{commit_local_put, local_slots, manager_call};
    use nixl_store_nsclient::SlotCounts;
    use nixl_store_types::internal::{
        FenceOwner, FenceResolution, InstallReadFence, PeerId, ReadFenceInstalled, ReadFenceKind,
        ReadFenceResolved, ReleaseAuthorization, RequestSeq, ResolveReadFence, RpcSessionId,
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
    let (local_segment, local_slots) = local_slots();
    let slots_for_orchestrator = Arc::clone(&local_slots);

    let stream = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig {
                    local_proposals: true,
                    ..OrchestrationConfig::default()
                },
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(namespace, Key::try_new(b"fenced-key", LIMITS).unwrap());

            let (next_stream, s1) = commit_local_put(
                &orchestrator,
                &mut replies,
                stream,
                session,
                IpcOperationId::new(1),
                &object,
                PutRequestKind::Put,
            )
            .await;
            stream = next_stream;
            assert_eq!(local_slots.counts()[0].1.bound, 1);

            let owner = FenceOwner::new(PeerId::new(29), RpcSessionId::new(3), RequestSeq::new(1));
            let other_owner =
                FenceOwner::new(PeerId::new(30), RpcSessionId::new(4), RequestSeq::new(2));

            let (next_stream, reply) = manager_call(
                stream,
                binding.session_id,
                101,
                wire::message::Payload::InstallReadFence(convert::install_read_fence_to_wire(
                    &InstallReadFence::new(owner, object.clone(), s1, ReadFenceKind::Hold),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceInstalled(installed) = reply else {
                panic!("expected ReadFenceInstalled, got {reply:?}");
            };
            assert_eq!(
                convert::read_fence_installed_from_wire(installed, LIMITS).unwrap(),
                ReadFenceInstalled::new(owner, object.clone(), s1)
            );

            let (next_stream, reply) = manager_call(
                stream,
                binding.session_id,
                102,
                wire::message::Payload::InstallReadFence(convert::install_read_fence_to_wire(
                    &InstallReadFence::new(other_owner, object.clone(), s1, ReadFenceKind::Hold),
                )),
            )
            .await;
            stream = next_stream;
            assert!(matches!(
                reply,
                wire::message::Payload::GenericResponse(wire::GenericResponse { code, .. })
                    if code == wire::GenericResponseCode::Failure as i32
            ));

            let (next_stream, reply) = manager_call(
                stream,
                binding.session_id,
                103,
                wire::message::Payload::ResolveReadFence(convert::resolve_read_fence_to_wire(
                    &ResolveReadFence::new(owner, object.clone(), s1, FenceResolution::RemoveOld),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceResolved(resolved) = reply else {
                panic!("expected ReadFenceResolved, got {reply:?}");
            };
            assert_eq!(
                convert::read_fence_resolved_from_wire(resolved, LIMITS).unwrap(),
                ReadFenceResolved::new(owner, object)
            );

            let (next_stream, reply) = manager_call(
                stream,
                binding.session_id,
                104,
                wire::message::Payload::ReleaseAuthorization(
                    convert::release_authorization_to_wire(&ReleaseAuthorization::new(s1)),
                ),
            )
            .await;
            assert_eq!(
                reply,
                wire::message::Payload::GenericResponse(wire::GenericResponse {
                    code: wire::GenericResponseCode::Success as i32,
                    reason: String::new(),
                })
            );

            orchestrator.close_session(session);
            tokio::time::timeout(TEST_TIMEOUT, orchestrator.shutdown())
                .await
                .unwrap();
            next_stream
        });

    assert!(transfers.lock().unwrap().is_empty());
    assert_eq!(
        local_slots.counts(),
        vec![(
            local_segment,
            SlotCounts {
                proposed: 0,
                bound: 0,
                orphaned: 0,
                quarantined: 0,
                allocated_bytes: 0,
            },
        )]
    );
    assert!(connection.failure().borrow().is_none());
    connection.shutdown().unwrap();
    drop(stream);
}

#[test]
fn overtaken_resolve_read_fence_preserves_newer_publication() {
    use local_fence_wire_helpers::{commit_local_put, local_slots, manager_call};
    use nixl_store_types::internal::{
        FenceOwner, FenceResolution, InstallReadFence, PeerId, ReadFenceInstalled, ReadFenceKind,
        ReadFenceResolved, RequestSeq, ResolveReadFence, RpcSessionId,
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
    let (_local_segment, local_slots) = local_slots();

    let stream = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig {
                    local_proposals: true,
                    ..OrchestrationConfig::default()
                },
                SharedServices {
                    staging: staging(),
                    local_slots,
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(namespace, Key::try_new(b"overtaken-key", LIMITS).unwrap());

            let (next_stream, s1) = commit_local_put(
                &orchestrator,
                &mut replies,
                stream,
                session,
                IpcOperationId::new(1),
                &object,
                PutRequestKind::Put,
            )
            .await;
            stream = next_stream;

            let owner = FenceOwner::new(PeerId::new(29), RpcSessionId::new(3), RequestSeq::new(1));
            let (next_stream, reply) = manager_call(
                stream,
                binding.session_id,
                201,
                wire::message::Payload::InstallReadFence(convert::install_read_fence_to_wire(
                    &InstallReadFence::new(owner, object.clone(), s1, ReadFenceKind::Hold),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceInstalled(installed) = reply else {
                panic!("expected ReadFenceInstalled, got {reply:?}");
            };
            assert_eq!(
                convert::read_fence_installed_from_wire(installed, LIMITS).unwrap(),
                ReadFenceInstalled::new(owner, object.clone(), s1)
            );

            let (next_stream, s2) = commit_local_put(
                &orchestrator,
                &mut replies,
                stream,
                session,
                IpcOperationId::new(2),
                &object,
                PutRequestKind::Upsert,
            )
            .await;
            stream = next_stream;
            assert_ne!(s2, s1);

            let (next_stream, reply) = manager_call(
                stream,
                binding.session_id,
                202,
                wire::message::Payload::ResolveReadFence(convert::resolve_read_fence_to_wire(
                    &ResolveReadFence::new(owner, object.clone(), s1, FenceResolution::RemoveOld),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceResolved(resolved) = reply else {
                panic!("expected ReadFenceResolved, got {reply:?}");
            };
            assert_eq!(
                convert::read_fence_resolved_from_wire(resolved, LIMITS).unwrap(),
                ReadFenceResolved::new(owner, object.clone())
            );

            let owner2 = FenceOwner::new(PeerId::new(31), RpcSessionId::new(5), RequestSeq::new(9));
            let (next_stream, reply) = manager_call(
                stream,
                binding.session_id,
                203,
                wire::message::Payload::InstallReadFence(convert::install_read_fence_to_wire(
                    &InstallReadFence::new(owner2, object.clone(), s2, ReadFenceKind::Remove),
                )),
            )
            .await;
            let wire::message::Payload::ReadFenceInstalled(installed2) = reply else {
                panic!("expected ReadFenceInstalled for s2, got {reply:?}");
            };
            assert_eq!(
                convert::read_fence_installed_from_wire(installed2, LIMITS).unwrap(),
                ReadFenceInstalled::new(owner2, object, s2)
            );

            orchestrator.close_session(session);
            tokio::time::timeout(TEST_TIMEOUT, orchestrator.shutdown())
                .await
                .unwrap();
            next_stream
        });

    assert!(transfers.lock().unwrap().is_empty());
    assert!(connection.failure().borrow().is_none());
    connection.shutdown().unwrap();
    drop(stream);
}

#[test]
fn wire_contradictory_local_commit_fails_connection_and_orphans_slot() {
    use local_fence_wire_helpers::local_slots;
    use nixl_store_types::internal::{CommitResponse, LocalPublish, Placement, StartPutResponse};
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
    let (segment, local_slots) = local_slots();
    let mut failure = connection.failure();

    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig {
                    local_proposals: true,
                    ..OrchestrationConfig::default()
                },
                SharedServices {
                    staging: staging(),
                    local_slots: Arc::clone(&local_slots),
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();

            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(
                namespace,
                Key::try_new(b"contradictory-commit", LIMITS).unwrap(),
            );

            let operation = OperationRef::new(session, IpcOperationId::new(1));
            orchestrator
                .put(
                    session,
                    IpcOperationId::new(1),
                    PutIpcRequest::new(object.clone(), 10, CopySpec::Auto),
                    PutRequestKind::Put,
                    MemoryType::CpuDram,
                )
                .unwrap();

            let (_, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(reply, ConnectorReply::ToStore(_)));

            let (stream, proposal) = tokio::task::spawn_blocking(move || {
                let start_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::StartPutRequest(wire_put)) =
                    start_msg.payload.clone()
                else {
                    panic!("expected StartPutRequest");
                };
                let start_put = convert::start_put_request_from_wire(wire_put, LIMITS).unwrap();
                let proposal = start_put.local_proposal().unwrap().buffer();
                common::send(
                    &mut stream,
                    &wire::Message {
                        session_id: start_msg.session_id,
                        sequence: start_msg.sequence,
                        payload: Some(wire::message::Payload::StartPutResponse(
                            convert::start_put_response_to_wire(StartPutResponse::Put {
                                placement: Placement::LocalAccepted { buffer: proposal },
                            }),
                        )),
                    },
                );
                (stream, proposal)
            })
            .await
            .unwrap();
            assert_eq!(proposal.segment_id(), segment);

            orchestrator.copy_done(operation, CopyOutcome::Success);

            let stream = tokio::task::spawn_blocking(move || {
                let mut stream = stream;
                let commit_msg = common::receive(&mut stream);
                // Contradictory value_length (11 instead of 10).
                common::send(
                    &mut stream,
                    &wire::Message {
                        session_id: commit_msg.session_id,
                        sequence: commit_msg.sequence,
                        payload: Some(wire::message::Payload::CommitResponse(
                            convert::commit_response_to_wire(CommitResponse::Committed {
                                publish: Some(LocalPublish::new(object, proposal.slot_ref(), 11)),
                            }),
                        )),
                    },
                );
                stream
            })
            .await
            .unwrap();

            tokio::time::timeout(TEST_TIMEOUT, failure.wait_for(|reason| reason.is_some()))
                .await
                .unwrap()
                .unwrap();

            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, operation);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::ManagerSessionLost)
            );

            let counts = local_slots.counts()[0].1;
            assert_eq!((counts.proposed, counts.bound, counts.orphaned), (0, 0, 1));

            orchestrator.close_session(session);
            tokio::time::timeout(TEST_TIMEOUT, orchestrator.shutdown())
                .await
                .unwrap();
            drop(stream);
        });

    assert!(transfers.lock().unwrap().is_empty());
    connection.shutdown().unwrap();
}

#[test]
fn wire_same_owner_local_update_replaces_binding_and_reclaims_old_slot() {
    use local_fence_wire_helpers::{commit_local_put, local_slots, manager_call};
    use nixl_store_types::internal::{
        CommitResponse, FenceOwner, FenceResolution, InstallReadFence, LocalPublish, Placement,
        ReadFenceInstalled, ReadFenceKind, ReadFenceResolved, ReleaseAuthorization, RequestSeq,
        ResolveReadFence, SlotBufferRef, StartPutResponse,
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
    let (_segment, local_slots) = local_slots();

    let stream = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig {
                    local_proposals: true,
                    ..OrchestrationConfig::default()
                },
                SharedServices {
                    staging: staging(),
                    local_slots: Arc::clone(&local_slots),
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();

            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(
                namespace,
                Key::try_new(b"same-owner-update", LIMITS).unwrap(),
            );

            // 1. Initial PUT binds s1 (64 B of the 128 B arena).
            let (stream, s1) = commit_local_put(
                &orchestrator,
                &mut replies,
                stream,
                session,
                IpcOperationId::new(1),
                &object,
                PutRequestKind::Put,
            )
            .await;

            // 2. Same-client Upsert proposes s2 (the remaining 64 B). Manager fences s1
            // under this StartPutRequest's real FenceOwner, then answers Update(s2, base=s1).
            const REPLACEMENT_LEN: u64 = 10;
            let op2 = OperationRef::new(session, IpcOperationId::new(2));
            orchestrator
                .put(
                    session,
                    IpcOperationId::new(2),
                    PutIpcRequest::new(object.clone(), REPLACEMENT_LEN, CopySpec::Auto),
                    PutRequestKind::Upsert,
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner_op, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner_op, op2);
            let ConnectorReply::ToStore(s2_put_range) = reply else {
                panic!("expected ToStore for Upsert, got {reply:?}");
            };
            assert_eq!(
                (
                    s2_put_range.region_id(),
                    s2_put_range.pool_epoch(),
                    s2_put_range.offset(),
                    s2_put_range.length(),
                ),
                (RegionId::new(3), PoolEpoch::new(5), 64, REPLACEMENT_LEN)
            );

            let (mut stream, start_msg, s2_buf) = tokio::task::spawn_blocking(move || {
                let mut stream = stream;
                let start_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::StartPutRequest(wire_put)) =
                    start_msg.payload.clone()
                else {
                    panic!("expected StartPutRequest");
                };
                let start_put = convert::start_put_request_from_wire(wire_put, LIMITS).unwrap();
                let proposal = start_put.local_proposal().unwrap().buffer();
                (stream, start_msg, proposal)
            })
            .await
            .unwrap();
            let s2 = s2_buf.slot_ref();
            assert_ne!(s2, s1);

            let owner = FenceOwner::new(
                binding.peer_id,
                binding.session_id,
                RequestSeq::new(start_msg.sequence),
            );
            let (next_stream, fence_reply) = manager_call(
                stream,
                binding.session_id,
                301,
                wire::message::Payload::InstallReadFence(convert::install_read_fence_to_wire(
                    &InstallReadFence::new(owner, object.clone(), s1, ReadFenceKind::Hold),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceInstalled(installed) = fence_reply else {
                panic!("expected ReadFenceInstalled, got {fence_reply:?}");
            };
            assert_eq!(
                convert::read_fence_installed_from_wire(installed, LIMITS).unwrap(),
                ReadFenceInstalled::new(owner, object.clone(), s1)
            );

            // Answer StartPut with Update(LocalAccepted(s2), base_version = s1).
            stream = tokio::task::spawn_blocking(move || {
                common::send(
                    &mut stream,
                    &wire::Message {
                        session_id: start_msg.session_id,
                        sequence: start_msg.sequence,
                        payload: Some(wire::message::Payload::StartPutResponse(
                            convert::start_put_response_to_wire(StartPutResponse::Update {
                                placement: Placement::LocalAccepted { buffer: s2_buf },
                                base_version: s1,
                            }),
                        )),
                    },
                );
                stream
            })
            .await
            .unwrap();

            orchestrator.copy_done(op2, CopyOutcome::Success);

            let object_for_commit = object.clone();
            stream = tokio::task::spawn_blocking(move || {
                let commit_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::CommitRequest(wire_commit)) =
                    commit_msg.payload.clone()
                else {
                    panic!("expected CommitRequest");
                };
                let commit = convert::commit_request_from_wire(wire_commit, LIMITS).unwrap();
                assert_eq!(commit.slot_ref(), s2);
                assert_eq!(commit.base_version(), Some(s1));
                common::send(
                    &mut stream,
                    &wire::Message {
                        session_id: commit_msg.session_id,
                        sequence: commit_msg.sequence,
                        payload: Some(wire::message::Payload::CommitResponse(
                            convert::commit_response_to_wire(CommitResponse::Committed {
                                publish: Some(LocalPublish::new(object_for_commit, s2, 10)),
                            }),
                        )),
                    },
                );
                stream
            })
            .await
            .unwrap();

            let (done_op, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(done_op, op2);
            let expected_stored = SlotBufferRef::new(s2, s2_buf.offset(), 10);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::Stored(expected_stored))
            );

            // 3. Manager resolves the fence with ReplaceWith(s2) and authorizes s1 release.
            let (next_stream, resolve_reply) = manager_call(
                stream,
                binding.session_id,
                302,
                wire::message::Payload::ResolveReadFence(convert::resolve_read_fence_to_wire(
                    &ResolveReadFence::new(
                        owner,
                        object.clone(),
                        s1,
                        FenceResolution::ReplaceWith(s2),
                    ),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceResolved(resolved) = resolve_reply else {
                panic!("expected ReadFenceResolved, got {resolve_reply:?}");
            };
            assert_eq!(
                convert::read_fence_resolved_from_wire(resolved, LIMITS).unwrap(),
                ReadFenceResolved::new(owner, object.clone())
            );

            let (next_stream, rel1_reply) = manager_call(
                stream,
                binding.session_id,
                303,
                wire::message::Payload::ReleaseAuthorization(
                    convert::release_authorization_to_wire(&ReleaseAuthorization::new(s1)),
                ),
            )
            .await;
            stream = next_stream;
            assert_eq!(
                rel1_reply,
                wire::message::Payload::GenericResponse(wire::GenericResponse {
                    code: wire::GenericResponseCode::Success as i32,
                    reason: String::new(),
                })
            );

            let counts = local_slots.counts()[0].1;
            assert_eq!(
                (counts.bound, counts.allocated_bytes),
                (1, 64),
                "s1 must be reclaimed while s2 stays bound"
            );

            // 4. Replacement GET hits CopyingLocal(s2) directly with zero Manager frames.
            let get_op = OperationRef::new(session, IpcOperationId::new(3));
            orchestrator
                .get(
                    session,
                    get_op.operation_id(),
                    GetIpcRequest::new(object.clone(), 64, CopySpec::Auto),
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner_op, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .expect("replacement GET did not publish FromStore")
                .unwrap();
            assert_eq!(owner_op, get_op);
            let ConnectorReply::FromStore(get_range) = reply else {
                panic!("expected FromStore from s2, got {reply:?}");
            };
            assert_eq!(get_range, s2_put_range);
            orchestrator.copy_done(get_op, CopyOutcome::Success);
            let (owner_op, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner_op, get_op);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::Read(REPLACEMENT_LEN))
            );

            // 5. Fence and reclaim s2 cleanly.
            let owner2 = FenceOwner::new(
                binding.peer_id,
                binding.session_id,
                RequestSeq::new(start_msg.sequence + 100),
            );
            let (next_stream, fence2_reply) = manager_call(
                stream,
                binding.session_id,
                304,
                wire::message::Payload::InstallReadFence(convert::install_read_fence_to_wire(
                    &InstallReadFence::new(owner2, object.clone(), s2, ReadFenceKind::Remove),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceInstalled(installed2) = fence2_reply else {
                panic!("expected ReadFenceInstalled for s2, got {fence2_reply:?}");
            };
            assert_eq!(
                convert::read_fence_installed_from_wire(installed2, LIMITS).unwrap(),
                ReadFenceInstalled::new(owner2, object, s2)
            );

            let (next_stream, rel2_reply) = manager_call(
                stream,
                binding.session_id,
                305,
                wire::message::Payload::ReleaseAuthorization(
                    convert::release_authorization_to_wire(&ReleaseAuthorization::new(s2)),
                ),
            )
            .await;
            assert_eq!(
                rel2_reply,
                wire::message::Payload::GenericResponse(wire::GenericResponse {
                    code: wire::GenericResponseCode::Success as i32,
                    reason: String::new(),
                })
            );
            let counts = local_slots.counts()[0].1;
            assert_eq!((counts.bound, counts.allocated_bytes), (0, 0));

            orchestrator.close_session(session);
            tokio::time::timeout(TEST_TIMEOUT, orchestrator.shutdown())
                .await
                .unwrap();
            next_stream
        });

    assert!(transfers.lock().unwrap().is_empty());
    assert!(connection.failure().borrow().is_none());
    connection.shutdown().unwrap();
    drop(stream);
}

#[test]
fn local_get_skips_manager_socket_and_drains_across_clear_fence() {
    use local_fence_wire_helpers::{local_slots, manager_call};
    use nixl_store_nsclient::SlotCounts;
    use nixl_store_types::internal::{
        ClearResponse, CommitResponse, FenceOwner, InstallReadFence, LocalPublish, PeerId,
        Placement, ReadFenceInstalled, ReadFenceKind, ReleaseAuthorization, RequestSeq,
        RpcSessionId, StartPutResponse,
    };
    use nixl_store_types::manager_rpc as convert;

    const PAYLOAD_LEN: u64 = 10;

    let peer = common::Manager::new();
    let mut connection =
        ManagerConnection::start(peer.config(), common::registration(), LIMITS).unwrap();
    let mut stream = peer.accept_registration();
    common::send(&mut stream, &common::registered(11, 17));
    let binding = connection.wait_registered().unwrap();
    let transfers = Arc::new(Mutex::new(Vec::new()));
    let recorded = transfers.clone();
    let (connector, mut replies) = mpsc::unbounded_channel();
    let (local_segment, local_slots) = local_slots();
    let slots_for_orchestrator = Arc::clone(&local_slots);

    let stream = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let orchestrator = Orchestrator::start(
                &OrchestrationConfig {
                    local_proposals: true,
                    ..OrchestrationConfig::default()
                },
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
            connection
                .attach_router(
                    orchestrator.router(),
                    Arc::clone(orchestrator.local_slots()),
                )
                .unwrap();
            let session = IpcSessionId::new(1);
            let namespace = Namespace::try_new(b"adapter-integration", LIMITS).unwrap();
            orchestrator
                .open_session(session, namespace.clone(), LIMITS)
                .unwrap();
            let object = ObjectId::new(namespace, Key::try_new(b"local-get-key", LIMITS).unwrap());

            // 1. Write a Local PUT slot and commit with LocalPublish.
            let put_op = OperationRef::new(session, IpcOperationId::new(1));
            orchestrator
                .put(
                    session,
                    put_op.operation_id(),
                    PutIpcRequest::new(object.clone(), PAYLOAD_LEN, CopySpec::Auto),
                    PutRequestKind::Put,
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, put_op);
            let ConnectorReply::ToStore(put_range) = reply else {
                panic!("expected ToStore, got {reply:?}");
            };
            assert_eq!(put_range.region_id(), RegionId::new(3));
            assert_eq!(put_range.pool_epoch(), PoolEpoch::new(5));
            assert_eq!(put_range.length(), PAYLOAD_LEN);
            orchestrator.copy_done(put_op, CopyOutcome::Success);

            let object_for_put = object.clone();
            let (mut stream, s1) = tokio::task::spawn_blocking(move || {
                let start_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::StartPutRequest(wire_put)) =
                    start_msg.payload.clone()
                else {
                    panic!("expected StartPutRequest, got {start_msg:?}");
                };
                let start = convert::start_put_request_from_wire(wire_put, LIMITS).unwrap();
                let proposal = start
                    .local_proposal()
                    .expect("wire StartPutRequest must carry local_proposal")
                    .buffer();
                common::send(
                    &mut stream,
                    &wire::Message {
                        session_id: start_msg.session_id,
                        sequence: start_msg.sequence,
                        payload: Some(wire::message::Payload::StartPutResponse(
                            convert::start_put_response_to_wire(StartPutResponse::Put {
                                placement: Placement::LocalAccepted { buffer: proposal },
                            }),
                        )),
                    },
                );

                let commit_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::CommitRequest(wire_commit)) =
                    commit_msg.payload.clone()
                else {
                    panic!("expected CommitRequest, got {commit_msg:?}");
                };
                let commit = convert::commit_request_from_wire(wire_commit, LIMITS).unwrap();
                assert_eq!(commit.slot_ref(), proposal.slot_ref());
                common::send(
                    &mut stream,
                    &wire::Message {
                        session_id: commit_msg.session_id,
                        sequence: commit_msg.sequence,
                        payload: Some(wire::message::Payload::CommitResponse(
                            convert::commit_response_to_wire(CommitResponse::Committed {
                                publish: Some(LocalPublish::new(
                                    object_for_put,
                                    proposal.slot_ref(),
                                    PAYLOAD_LEN,
                                )),
                            }),
                        )),
                    },
                );
                (stream, proposal.slot_ref())
            })
            .await
            .unwrap();

            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, put_op);
            let ConnectorReply::Completed(Outcome::Stored(stored)) = reply else {
                panic!("expected Stored, got {reply:?}");
            };
            assert_eq!(stored.slot_ref(), s1);

            // 2. First GET hits CopyingLocal directly without any Manager frame.
            let get1_op = OperationRef::new(session, IpcOperationId::new(2));
            orchestrator
                .get(
                    session,
                    get1_op.operation_id(),
                    GetIpcRequest::new(object.clone(), 64, CopySpec::Auto),
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .expect("local GET did not publish FromStore")
                .unwrap();
            assert_eq!(owner, get1_op);
            let ConnectorReply::FromStore(get1_range) = reply else {
                panic!("expected FromStore, got {reply:?}");
            };
            assert_eq!(get1_range, put_range);
            assert_eq!(get1_range.offset(), stored.offset());
            orchestrator.copy_done(get1_op, CopyOutcome::Success);
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, get1_op);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::Read(PAYLOAD_LEN))
            );

            // 3. Start a second GET and hold CopyDone while Clear fences and authorizes release.
            let get2_op = OperationRef::new(session, IpcOperationId::new(3));
            orchestrator
                .get(
                    session,
                    get2_op.operation_id(),
                    GetIpcRequest::new(object.clone(), 64, CopySpec::Auto),
                    MemoryType::CpuDram,
                )
                .unwrap();
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .expect("second local GET did not publish FromStore")
                .unwrap();
            assert_eq!(owner, get2_op);
            let ConnectorReply::FromStore(get2_range) = reply else {
                panic!("expected FromStore, got {reply:?}");
            };
            assert_eq!(get2_range, get1_range);

            let clear_op = OperationRef::new(session, IpcOperationId::new(4));
            orchestrator
                .clear(session, clear_op.operation_id(), object.clone())
                .unwrap();

            let fence_owner =
                FenceOwner::new(PeerId::new(29), RpcSessionId::new(3), RequestSeq::new(1));
            let object_for_clear = object.clone();
            let (next_stream, clear_msg) = tokio::task::spawn_blocking(move || {
                // Zero StartGet frames crossed the wire: the next frame after Commit is Clear.
                let clear_msg = common::receive(&mut stream);
                let Some(wire::message::Payload::ClearRequest(wire_clear)) =
                    clear_msg.payload.clone()
                else {
                    panic!(
                        "expected ClearRequest with zero StartGet frames before it, got {clear_msg:?}"
                    );
                };
                assert_eq!(
                    convert::clear_request_from_wire(wire_clear, LIMITS)
                        .unwrap()
                        .object_id(),
                    &object_for_clear
                );
                (stream, clear_msg)
            })
            .await
            .unwrap();
            stream = next_stream;

            let (next_stream, fence_reply) = manager_call(
                stream,
                binding.session_id,
                301,
                wire::message::Payload::InstallReadFence(convert::install_read_fence_to_wire(
                    &InstallReadFence::new(
                        fence_owner,
                        object.clone(),
                        s1,
                        ReadFenceKind::Remove,
                    ),
                )),
            )
            .await;
            stream = next_stream;
            let wire::message::Payload::ReadFenceInstalled(installed) = fence_reply else {
                panic!("expected ReadFenceInstalled, got {fence_reply:?}");
            };
            assert_eq!(
                convert::read_fence_installed_from_wire(installed, LIMITS).unwrap(),
                ReadFenceInstalled::new(fence_owner, object.clone(), s1)
            );

            let (next_stream, release_reply) = manager_call(
                stream,
                binding.session_id,
                302,
                wire::message::Payload::ReleaseAuthorization(
                    convert::release_authorization_to_wire(&ReleaseAuthorization::new(s1)),
                ),
            )
            .await;
            stream = next_stream;
            assert_eq!(
                release_reply,
                wire::message::Payload::GenericResponse(wire::GenericResponse {
                    code: wire::GenericResponseCode::Success as i32,
                    reason: String::new(),
                })
            );

            stream = tokio::task::spawn_blocking(move || {
                common::send(
                    &mut stream,
                    &wire::Message {
                        session_id: clear_msg.session_id,
                        sequence: clear_msg.sequence,
                        payload: Some(wire::message::Payload::ClearResponse(
                            convert::clear_response_to_wire(ClearResponse::Completed),
                        )),
                    },
                );
                stream
            })
            .await
            .unwrap();

            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, clear_op);
            assert_eq!(reply, ConnectorReply::Completed(Outcome::Cleared));

            // Slot stays allocated while the pinned local reader copies.
            assert!(local_slots.counts()[0].1.allocated_bytes > 0);

            // Finishing the reader's copy reports Read and reclaims the slot.
            orchestrator.copy_done(get2_op, CopyOutcome::Success);
            let (owner, reply) = tokio::time::timeout(TEST_TIMEOUT, replies.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owner, get2_op);
            assert_eq!(
                reply,
                ConnectorReply::Completed(Outcome::Read(PAYLOAD_LEN))
            );
            assert_eq!(local_slots.counts()[0].1.allocated_bytes, 0);

            orchestrator.close_session(session);
            tokio::time::timeout(TEST_TIMEOUT, orchestrator.shutdown())
                .await
                .unwrap();
            stream
        });

    assert!(transfers.lock().unwrap().is_empty());
    assert_eq!(
        local_slots.counts(),
        vec![(local_segment, SlotCounts::default())]
    );
    stream.set_nonblocking(true).unwrap();
    assert_eq!(
        std::io::Read::read(&mut &stream, &mut [0u8; 1])
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::WouldBlock,
        "no Manager frames should remain unread on the socket"
    );
    assert!(connection.failure().borrow().is_none());
    connection.shutdown().unwrap();
    drop(stream);
}
