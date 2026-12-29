// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests of the orchestrator with recording ports and a backend
//! that finishes every transfer at once.

use std::time::Duration;

use nixl_store_types::api::{CopySpec, IdentifierLimits, MemoryType, Namespace};
use nixl_store_types::internal::{
    AbortPutResponse, AllocationSerial, ClearResponse, CommitResponse, CompletionKind, ObjectId,
    PutRequestKind, RequestSeq, SizeQueryResponse, SlotBufferRef, SlotRef, StartGetResponse,
    StartPutResponse, TransferError,
};
use tokio::sync::mpsc::UnboundedReceiver;

use super::*;
use crate::orchestration::test_support::{
    LOCAL_PEER, MANAGER_SESSION, Recorder, SESSION, Sent, object_id, operation, placed_answer,
    remote_slot, seed_peer, staging_is_free, staging_pool,
};
use crate::orchestration::{
    AcquireSeqGenerator, ConnectorReply, ManagerRequest, ManagerResponse, Outcome,
    PeerMetadataCache, ResolvedPeer, StagingPool, TransferPlan,
};

/// A backend whose transfers finish on the first poll.
struct InstantBackend;
const LIMITS: IdentifierLimits = IdentifierLimits::new(64, 64);

impl TransferBackend for InstantBackend {
    type Request = ();

    fn submit(&mut self, _plan: &TransferPlan) -> Result<(), TransferError> {
        Ok(())
    }

    fn poll(&mut self, _request: &mut ()) -> Option<Result<(), TransferError>> {
        Some(Ok(()))
    }

    fn abandon(&mut self, _request: ()) {}

    fn fence(&mut self, _peer: &ResolvedPeer) -> Result<(), TransferError> {
        Ok(())
    }
}

/// The first posted transfer disconnects; later submissions see a fenced peer.
#[derive(Default)]
struct DisconnectingBackend {
    fenced: bool,
}

impl TransferBackend for DisconnectingBackend {
    type Request = ();

    fn submit(&mut self, _plan: &TransferPlan) -> Result<(), TransferError> {
        if self.fenced {
            Err(TransferError::PeerFenced)
        } else {
            Ok(())
        }
    }

    fn poll(&mut self, _request: &mut ()) -> Option<Result<(), TransferError>> {
        Some(Err(TransferError::RemoteDisconnected))
    }

    fn abandon(&mut self, _request: ()) {}

    fn fence(&mut self, _peer: &ResolvedPeer) -> Result<(), TransferError> {
        self.fenced = true;
        Ok(())
    }
}

/// Starts an orchestrator with one open session, and a cached remote peer.
fn start() -> (Orchestrator, UnboundedReceiver<Sent>, Arc<Recorder>) {
    start_with_backend(|| InstantBackend)
}

fn start_with_backend<B: TransferBackend, F: FnOnce() -> B + Send + 'static>(
    backend: F,
) -> (Orchestrator, UnboundedReceiver<Sent>, Arc<Recorder>) {
    start_configured(&OrchestrationConfig::default(), backend)
}

fn start_configured<B: TransferBackend, F: FnOnce() -> B + Send + 'static>(
    config: &OrchestrationConfig,
    backend: F,
) -> (Orchestrator, UnboundedReceiver<Sent>, Arc<Recorder>) {
    let services = SharedServices {
        staging: staging_pool(2),
        local_slots: Arc::default(),
        peers: PeerMetadataCache::new(16),
        acquire_seq: AcquireSeqGenerator::new(),
        peer_id: LOCAL_PEER,
    };
    seed_peer(&services.peers, remote_slot(10));
    let (recorder, receiver) = Recorder::new();
    let orchestrator = Orchestrator::start(
        config,
        services,
        Arc::clone(&recorder) as Arc<dyn ConnectorPort>,
        Arc::clone(&recorder) as Arc<dyn ManagerPort>,
        MANAGER_SESSION,
        move || Ok(backend()),
    )
    .unwrap();
    orchestrator
        .open_session(SESSION, Namespace::try_new(b"ns", LIMITS).unwrap(), LIMITS)
        .unwrap();
    (orchestrator, receiver, recorder)
}

async fn next(receiver: &mut UnboundedReceiver<Sent>) -> Sent {
    tokio::time::timeout(Duration::from_secs(2), receiver.recv())
        .await
        .expect("the orchestration should send something")
        .expect("the ports are still alive")
}

/// Waits until a GET has queued after its placement and peer lookup finish.
async fn wait_for_staging_waiter(staging: &StagingPool) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while staging.waiting() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a GET must queue for staging");
}

fn get(orchestrator: &Orchestrator, id: u64) -> Result<(), SubmitError> {
    orchestrator.get(
        SESSION,
        IpcOperationId::new(id),
        GetIpcRequest::new(object_id(b"k"), 100, CopySpec::Auto),
        MemoryType::CpuDram,
    )
}

/// Drives a GET up to the point where the connector holds the buffer.
async fn get_until_published(
    orchestrator: &Orchestrator,
    recorder: &Recorder,
    receiver: &mut UnboundedReceiver<Sent>,
) {
    get(orchestrator, 1).unwrap();
    let Sent::Manager(ManagerRequest::StartGet(_)) = next(receiver).await else {
        panic!("a GET starts with a Manager request");
    };
    recorder.manager_response(
        MANAGER_SESSION,
        RequestSeq::new(1),
        ManagerResponse::StartGet(StartGetResponse::Acquired {
            buffer: remote_slot(10),
        }),
    );
    assert!(matches!(
        next(receiver).await,
        Sent::Reply(_, ConnectorReply::FromStore(_))
    ));
}

#[tokio::test]
async fn max_sessions_is_the_configured_limit() {
    let config = OrchestrationConfig {
        max_sessions: 3,
        ..OrchestrationConfig::default()
    };
    let (orchestrator, _receiver, _recorder) = start_configured(&config, || InstantBackend);

    assert_eq!(orchestrator.max_sessions(), 3);
}

#[tokio::test]
async fn shutdown_finishes_when_nothing_is_live() {
    let (orchestrator, _receiver, _recorder) = start();

    tokio::time::timeout(Duration::from_secs(2), orchestrator.shutdown())
        .await
        .expect("shutdown should finish once nothing is live");
}

#[tokio::test]
async fn dropping_the_orchestrator_stops_its_shards() {
    let (orchestrator, _receiver, _recorder) = start();
    let router = Arc::clone(&orchestrator.router);
    drop(orchestrator);

    // The aborted shards drop the environment, which stops the transfer engine.
    tokio::time::timeout(Duration::from_secs(2), async {
        while Arc::strong_count(&router) > 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the shards and the transfer engine should let go of the router");
}

#[tokio::test]
async fn a_new_manager_session_ends_waiting_operations_and_is_used_from_then_on() {
    let (orchestrator, mut receiver, recorder) = start();
    get(&orchestrator, 1).unwrap();
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::StartGet(_))
    ));

    let new_session = RpcSessionId::new(MANAGER_SESSION.get() + 1);
    orchestrator.manager_session_changed(new_session);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::ManagerSessionLost))
    ));

    get(&orchestrator, 2).unwrap();
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::StartGet(_))
    ));
    assert_eq!(recorder.manager_sessions(), [MANAGER_SESSION, new_session]);
}

#[tokio::test]
async fn a_put_runs_end_to_end() {
    let (orchestrator, mut receiver, recorder) = start();
    let request = PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto);
    let id = IpcOperationId::new(1);
    orchestrator
        .put(
            SESSION,
            id,
            request,
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap();
    let Sent::Manager(ManagerRequest::StartPut(_)) = next(&mut receiver).await else {
        panic!("a PUT starts with a Manager request");
    };
    // Repeating the current session must not invalidate its operations.
    orchestrator.manager_session_changed(MANAGER_SESSION);
    let placed = placed_answer(remote_slot(10));
    recorder.manager_response(MANAGER_SESSION, RequestSeq::new(1), placed);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(_, ConnectorReply::ToStore(_))
    ));

    // The instant backend finishes the write, so the commit follows the copy.
    orchestrator.copy_done(operation(1), CopyOutcome::Success);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::Commit(_))
    ));
    let committed = ManagerResponse::Commit(CommitResponse::Committed { publish: None });
    recorder.manager_response(MANAGER_SESSION, RequestSeq::new(2), committed);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::Stored(_)))
    ));
}

#[tokio::test]
async fn session_close_cannot_overtake_an_operation_being_submitted() {
    let (orchestrator, mut receiver, recorder) = start();

    std::thread::scope(|scope| {
        let closing = orchestrator
            .with_session(SESSION, IpcOperationId::new(1), |_| {
                let closing = scope.spawn(|| orchestrator.close_session(SESSION));
                let request = PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto);
                let operation = operation(1);
                let permit = orchestrator.admission.admit_put(SESSION).unwrap();
                let reservation = orchestrator
                    .reserve_manager_capacity(request.object_id(), CompletionKind::Put)?;
                let shard = orchestrator.router.shard_for(request.object_id());
                orchestrator.router.start(
                    operation,
                    shard,
                    ShardMessage::StartPut {
                        operation,
                        request,
                        kind: PutRequestKind::Put,
                        permit,
                        reservation,
                    },
                )?;
                assert!(
                    !closing.is_finished(),
                    "session close must wait until routing finishes"
                );
                Ok(closing)
            })
            .unwrap();
        closing.join().unwrap();
    });

    let mut started = false;
    let mut aborted = false;
    while !started || !aborted {
        match next(&mut receiver).await {
            Sent::Manager(ManagerRequest::StartPut(_)) => started = true,
            Sent::Reply(_, ConnectorReply::Completed(Outcome::Aborted)) => aborted = true,
            other => panic!("unexpected orchestration output: {other:?}"),
        }
    }
    recorder.manager_response(
        MANAGER_SESSION,
        RequestSeq::new(1),
        ManagerResponse::StartPut(StartPutResponse::Rejected {
            error: nixl_store_types::internal::StartPutError::SessionExpired,
        }),
    );
    tokio::time::timeout(Duration::from_secs(2), orchestrator.shutdown())
        .await
        .expect("the rejected late request should let shutdown finish");
}

#[tokio::test(flavor = "current_thread")]
async fn a_put_survives_superseded_manager_session_notifications() {
    let (orchestrator, mut receiver, recorder) = start();
    let current_session = RpcSessionId::new(7);
    orchestrator.manager_session_changed(RpcSessionId::new(6));
    orchestrator.manager_session_changed(current_session);
    orchestrator
        .put(
            SESSION,
            IpcOperationId::new(1),
            PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap();

    // Queue delayed notifications after the start. Its reservation already
    // captures session 7, so neither older-session notification may cancel it.
    orchestrator.router.manager_session_changed(MANAGER_SESSION);
    orchestrator
        .router
        .manager_session_changed(RpcSessionId::new(6));

    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::StartPut(_))
    ));
    assert_eq!(recorder.manager_sessions(), vec![current_session]);

    let slot = remote_slot(10);
    recorder.manager_response(current_session, RequestSeq::new(1), placed_answer(slot));
    let reply = next(&mut receiver).await;
    assert!(
        matches!(reply, Sent::Reply(_, ConnectorReply::ToStore(_))),
        "a PUT admitted under the current Manager session must survive older \
         notifications and accept its placement; got {reply:?}"
    );

    orchestrator.copy_done(operation(1), CopyOutcome::Success);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::Commit(_))
    ));
    assert_eq!(recorder.manager_sessions(), vec![current_session; 2]);
    recorder.manager_response(
        current_session,
        RequestSeq::new(2),
        ManagerResponse::Commit(CommitResponse::Committed { publish: None }),
    );
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(op, ConnectorReply::Completed(Outcome::Stored(stored)))
            if op == operation(1) && stored == slot
    ));
    tokio::time::timeout(Duration::from_secs(2), orchestrator.shutdown())
        .await
        .expect("the completed PUT should let shutdown finish");
}

#[tokio::test]
async fn a_put_rejected_before_posting_releases_its_staging() {
    let (orchestrator, mut receiver, recorder) = start_with_backend(DisconnectingBackend::default);

    for id in 1..=2 {
        let op = operation(id);
        orchestrator
            .put(
                SESSION,
                IpcOperationId::new(id),
                PutIpcRequest::new(object_id(&[id as u8]), 10, CopySpec::Auto),
                PutRequestKind::Put,
                MemoryType::CpuDram,
            )
            .unwrap();
        assert!(matches!(
            next(&mut receiver).await,
            Sent::Manager(ManagerRequest::StartPut(_))
        ));

        // Distinct destinations on the same cached peer. Only the first write
        // is posted, so only its source buffer needs quarantine.
        let base = remote_slot(10);
        let slot = SlotBufferRef::new(
            SlotRef::new(
                base.slot_ref().segment_ref(),
                base.pool_epoch(),
                AllocationSerial::new(id),
            ),
            id * 64,
            10,
        );
        let request_seq = 2 * id - 1;
        recorder.manager_response(
            MANAGER_SESSION,
            RequestSeq::new(request_seq),
            placed_answer(slot),
        );
        assert!(matches!(
            next(&mut receiver).await,
            Sent::Reply(operation, ConnectorReply::ToStore(_)) if operation == op
        ));

        // No connector access remains when either backend submission is tried.
        orchestrator.copy_done(op, CopyOutcome::Success);
        let mut completed = false;
        let mut aborted = false;
        let mut write_failures = 0;
        while !completed || !aborted {
            match next(&mut receiver).await {
                Sent::Reply(operation, ConnectorReply::Completed(outcome)) => {
                    assert_eq!(operation, op);
                    assert_eq!(
                        outcome,
                        Outcome::TransferFailed(if id == 1 {
                            TransferError::RemoteDisconnected
                        } else {
                            TransferError::PeerFenced
                        })
                    );
                    completed = true;
                }
                Sent::Manager(ManagerRequest::AbortPut(_)) => {
                    recorder.manager_response(
                        MANAGER_SESSION,
                        RequestSeq::new(request_seq + 1),
                        ManagerResponse::AbortPut(AbortPutResponse::Aborted),
                    );
                    aborted = true;
                }
                Sent::WriteFailed(failure) => {
                    assert_eq!(failure.slot_ref(), slot.slot_ref());
                    write_failures += 1;
                }
                other => panic!("unexpected output for PUT {id}: {other:?}"),
            }
        }

        assert_eq!(write_failures, usize::from(id == 1));
        assert_eq!(
            orchestrator.env.services.staging.quarantined(),
            1,
            "after PUT {id}, only the posted write may retain staging; \
             a pre-post rejection after CopyDone must release its fresh buffer"
        );
        assert!(
            staging_is_free(&orchestrator.env.services.staging),
            "the second staging slot must remain reusable"
        );
    }

    tokio::time::timeout(Duration::from_secs(2), orchestrator.shutdown())
        .await
        .expect("both failed PUTs should retire after AbortPut replies");
}

#[tokio::test]
async fn shutdown_waits_for_the_live_operation_and_the_queued_completion() {
    let (orchestrator, mut receiver, recorder) = start();
    get_until_published(&orchestrator, &recorder, &mut receiver).await;
    let router = Arc::clone(&orchestrator.router);

    let shutdown = tokio::spawn(orchestrator.shutdown());
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!shutdown.is_finished(), "an operation is still live");

    router
        .send(operation(1), Event::CopyDone(CopyOutcome::Success))
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    // The Manager layer holds the completion. Shutdown waits until its
    // delivery is resolved, which drops its credit.
    assert!(!shutdown.is_finished(), "a completion is not accepted yet");
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::Read(_)))
    ));
    assert_eq!(recorder.accept_completions(), 1);
    tokio::time::timeout(Duration::from_secs(2), shutdown)
        .await
        .expect("shutdown should finish")
        .unwrap();
}

#[tokio::test]
async fn exhausted_manager_credits_refuse_new_work_but_not_live_work() {
    let (orchestrator, mut receiver, recorder) = start();
    get_until_published(&orchestrator, &recorder, &mut receiver).await;

    recorder.set_reservation_exhausted(true);
    assert_eq!(
        get(&orchestrator, 2),
        Err(SubmitError::NotAdmitted(AdmissionError::Busy))
    );
    assert_eq!(orchestrator.admission.active_operations(), 1);

    // The live GET still ends, and its completion is still queued.
    orchestrator.copy_done(operation(1), CopyOutcome::Success);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::Read(_)))
    ));
    assert_eq!(recorder.accept_completions(), 1);

    recorder.set_reservation_exhausted(false);
    get(&orchestrator, 3).unwrap();
}

#[tokio::test]
async fn an_invalid_request_is_refused_and_admits_nothing() {
    let (orchestrator, _receiver, _recorder) = start();
    let foreign = Namespace::try_new(b"other", LIMITS).unwrap();
    let key = nixl_store_types::api::Key::try_new(b"k", LIMITS).unwrap();
    let result = orchestrator.get(
        SESSION,
        IpcOperationId::new(1),
        GetIpcRequest::new(
            nixl_store_types::internal::ObjectId::new(foreign, key),
            100,
            CopySpec::Auto,
        ),
        MemoryType::CpuDram,
    );
    assert_eq!(
        result,
        Err(SubmitError::Refused(RequestRefusal::NamespaceMismatch))
    );
    assert_eq!(orchestrator.admission.active_operations(), 0);
}

#[tokio::test]
async fn a_clear_and_a_size_query_run_end_to_end() {
    let (orchestrator, mut receiver, recorder) = start();
    orchestrator
        .clear(SESSION, IpcOperationId::new(1), object_id(b"k"))
        .unwrap();
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::Clear(_))
    ));
    let cleared = ManagerResponse::Clear(ClearResponse::Completed);
    recorder.manager_response(MANAGER_SESSION, RequestSeq::new(1), cleared);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::Cleared))
    ));

    orchestrator
        .size_query(SESSION, IpcOperationId::new(2), object_id(b"k"))
        .unwrap();
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::SizeQuery(_))
    ));
    let size = ManagerResponse::SizeQuery(SizeQueryResponse::Size { value_length: 7 });
    recorder.manager_response(MANAGER_SESSION, RequestSeq::new(2), size);
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::Size(7)))
    ));

    let foreign = ObjectId::new(
        Namespace::try_new(b"other", LIMITS).unwrap(),
        nixl_store_types::api::Key::try_new(b"k", LIMITS).unwrap(),
    );
    assert_eq!(
        orchestrator.size_query(SESSION, IpcOperationId::new(3), foreign),
        Err(SubmitError::Refused(RequestRefusal::NamespaceMismatch))
    );
    tokio::time::timeout(Duration::from_secs(2), orchestrator.shutdown())
        .await
        .expect("both requests should have ended");
}

#[tokio::test]
async fn an_unknown_or_closed_session_is_not_admitted() {
    let (orchestrator, _receiver, _recorder) = start();
    orchestrator.close_session(SESSION);
    assert_eq!(
        get(&orchestrator, 1),
        Err(SubmitError::NotAdmitted(AdmissionError::UnknownSession))
    );
}

#[tokio::test]
async fn rpc_capacity_exhaustion_refuses_a_new_put_or_get_and_admits_nothing() {
    let (orchestrator, mut receiver, recorder) = start();
    recorder.set_reservation_exhausted(true);
    let put = orchestrator.put(
        SESSION,
        IpcOperationId::new(1),
        PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
        PutRequestKind::Put,
        MemoryType::CpuDram,
    );
    assert_eq!(put, Err(SubmitError::NotAdmitted(AdmissionError::Busy)));
    assert_eq!(
        get(&orchestrator, 2),
        Err(SubmitError::NotAdmitted(AdmissionError::Busy))
    );
    assert_eq!(orchestrator.admission.active_operations(), 0);
    assert!(
        receiver.try_recv().is_err(),
        "Busy must have no peer effect"
    );
    assert!(recorder.manager_sessions().is_empty());

    recorder.set_reservation_exhausted(false);
    assert_eq!(get(&orchestrator, 2), Ok(()));
}

#[tokio::test]
async fn local_slots_reach_the_orchestrator() {
    let local_slots = Arc::new(crate::orchestration::test_support::local_slots());
    let (recorder, _receiver) = Recorder::new();
    let orchestrator = Orchestrator::start(
        &OrchestrationConfig::default(),
        SharedServices {
            staging: staging_pool(1),
            local_slots: Arc::clone(&local_slots),
            peers: PeerMetadataCache::new(1),
            acquire_seq: AcquireSeqGenerator::new(),
            peer_id: LOCAL_PEER,
        },
        Arc::clone(&recorder) as Arc<dyn ConnectorPort>,
        recorder,
        MANAGER_SESSION,
        || Ok(InstantBackend),
    )
    .unwrap();
    assert!(Arc::ptr_eq(&local_slots, orchestrator.local_slots()));
}

#[tokio::test]
async fn orchestration_config_local_proposals_controls_proposals() {
    for enabled in [false, true] {
        let local_slots = Arc::new(crate::orchestration::test_support::local_slots());
        let (recorder, mut sent) = Recorder::new();
        let config = OrchestrationConfig {
            local_proposals: enabled,
            ..OrchestrationConfig::default()
        };
        let orchestrator = Orchestrator::start(
            &config,
            SharedServices {
                staging: staging_pool(2),
                local_slots: Arc::clone(&local_slots),
                peers: PeerMetadataCache::new(16),
                acquire_seq: AcquireSeqGenerator::new(),
                peer_id: LOCAL_PEER,
            },
            Arc::clone(&recorder) as Arc<dyn ConnectorPort>,
            recorder,
            MANAGER_SESSION,
            || Ok(InstantBackend),
        )
        .unwrap();
        orchestrator
            .open_session(SESSION, Namespace::try_new(b"ns", LIMITS).unwrap(), LIMITS)
            .unwrap();
        orchestrator
            .put(
                SESSION,
                IpcOperationId::new(1),
                PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
                PutRequestKind::Put,
                MemoryType::CpuDram,
            )
            .unwrap();

        let Sent::Manager(ManagerRequest::StartPut(request)) = next(&mut sent).await else {
            panic!("expected StartPut");
        };
        assert_eq!(request.local_proposal().is_some(), enabled);
    }
}

#[tokio::test]
async fn local_proposals_without_local_segments_is_rejected() {
    let (recorder, _sent) = Recorder::new();
    let config = OrchestrationConfig {
        local_proposals: true,
        ..OrchestrationConfig::default()
    };
    let result = Orchestrator::start(
        &config,
        SharedServices {
            staging: staging_pool(2),
            local_slots: Arc::default(),
            peers: PeerMetadataCache::new(16),
            acquire_seq: AcquireSeqGenerator::new(),
            peer_id: LOCAL_PEER,
        },
        Arc::clone(&recorder) as Arc<dyn ConnectorPort>,
        recorder,
        MANAGER_SESSION,
        || Ok(InstantBackend),
    );
    assert!(matches!(result, Err(StartError::InvalidConfig(_))));
}

#[tokio::test]
async fn unsent_proposed_put_frees_local_slot_without_publishing_buffer() {
    let local_slots = Arc::new(crate::orchestration::test_support::local_slots());
    let (recorder, mut sent) = Recorder::new();
    let config = OrchestrationConfig {
        local_proposals: true,
        ..OrchestrationConfig::default()
    };
    let orchestrator = Orchestrator::start(
        &config,
        SharedServices {
            staging: staging_pool(2),
            local_slots: Arc::clone(&local_slots),
            peers: PeerMetadataCache::new(16),
            acquire_seq: AcquireSeqGenerator::new(),
            peer_id: LOCAL_PEER,
        },
        Arc::clone(&recorder) as Arc<dyn ConnectorPort>,
        Arc::clone(&recorder) as Arc<dyn ManagerPort>,
        MANAGER_SESSION,
        || Ok(InstantBackend),
    )
    .unwrap();
    orchestrator
        .open_session(SESSION, Namespace::try_new(b"ns", LIMITS).unwrap(), LIMITS)
        .unwrap();

    // Admission reserves under the current session, then the RPC session
    // changes before the shard enqueues StartPut.
    recorder.refuse_manager_messages(Some(crate::orchestration::EnqueueError::SessionMismatch));
    orchestrator
        .put(
            SESSION,
            IpcOperationId::new(1),
            PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap();
    orchestrator.manager_session_changed(RpcSessionId::new(MANAGER_SESSION.get() + 1));

    let reply = next(&mut sent).await;
    assert!(
        matches!(
            reply,
            Sent::Reply(op, ConnectorReply::Completed(Outcome::ManagerSessionLost))
                if op == operation(1)
        ),
        "{reply:?}"
    );
    assert_eq!(recorder.reserved_credits(), 0);
    assert_eq!(local_slots.counts()[0].1, crate::SlotCounts::default());
}

#[tokio::test]
async fn an_invalid_config_does_not_start() {
    let config = OrchestrationConfig {
        session_admission_limit: 0,
        ..OrchestrationConfig::default()
    };
    let (recorder, _receiver) = Recorder::new();
    let result = Orchestrator::start(
        &config,
        SharedServices {
            staging: staging_pool(1),
            local_slots: Arc::default(),
            peers: PeerMetadataCache::new(1),
            acquire_seq: AcquireSeqGenerator::new(),
            peer_id: LOCAL_PEER,
        },
        Arc::clone(&recorder) as Arc<dyn ConnectorPort>,
        recorder,
        MANAGER_SESSION,
        || Ok(InstantBackend),
    );
    assert!(matches!(result.unwrap_err(), StartError::InvalidConfig(_)));
}

#[tokio::test]
async fn rpc_reservation_exhaustion_refuses_before_local_admission() {
    let (orchestrator, mut sent, recorder) = start();
    recorder.set_reservation_capacity(manager_credits(CompletionKind::Put) - 1);
    let error = orchestrator
        .put(
            SESSION,
            IpcOperationId::new(1),
            PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap_err();
    assert_eq!(error, SubmitError::NotAdmitted(AdmissionError::Busy));
    assert_eq!(orchestrator.admission.active_operations(), 0);
    assert_eq!(recorder.reserved_credits(), 0);
    assert!(sent.try_recv().is_err());
    orchestrator.shutdown().await;
}

#[tokio::test]
async fn local_admission_failure_returns_the_rpc_reservation() {
    let config = OrchestrationConfig {
        session_admission_limit: 1,
        ..OrchestrationConfig::default()
    };
    let (orchestrator, mut sent, recorder) = start_configured(&config, || InstantBackend);
    // The session's one slot is taken.
    let permit = orchestrator.admission.admit_put(SESSION).unwrap();
    recorder.set_reservation_capacity(manager_credits(CompletionKind::Put));
    let error = orchestrator
        .put(
            SESSION,
            IpcOperationId::new(1),
            PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap_err();
    assert_eq!(error, SubmitError::NotAdmitted(AdmissionError::Busy));
    assert_eq!(orchestrator.admission.active_operations(), 1);
    assert_eq!(recorder.reserved_credits(), 0);
    assert!(sent.try_recv().is_err());
    drop(permit);
    orchestrator.shutdown().await;
}

#[tokio::test]
async fn an_operation_keeps_its_reservation_until_retirement() {
    let (orchestrator, mut sent, recorder) = start();
    recorder.set_reservation_capacity(manager_credits(CompletionKind::Put));
    orchestrator
        .put(
            SESSION,
            IpcOperationId::new(1),
            PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap();
    assert!(matches!(
        next(&mut sent).await,
        Sent::Manager(ManagerRequest::StartPut(_))
    ));
    assert_eq!(
        recorder.reserved_credits(),
        manager_credits(CompletionKind::Put)
    );
    let error = orchestrator
        .put(
            SESSION,
            IpcOperationId::new(2),
            PutIpcRequest::new(object_id(b"other"), 10, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
        .unwrap_err();
    assert_eq!(error, SubmitError::NotAdmitted(AdmissionError::Busy));
    assert_eq!(orchestrator.admission.active_operations(), 1);

    recorder.manager_response(
        MANAGER_SESSION,
        RequestSeq::new(1),
        placed_answer(remote_slot(10)),
    );
    assert!(matches!(
        next(&mut sent).await,
        Sent::Reply(_, ConnectorReply::ToStore(_))
    ));
    orchestrator.copy_done(operation(1), CopyOutcome::Success);
    assert!(matches!(
        next(&mut sent).await,
        Sent::Manager(ManagerRequest::Commit(_))
    ));
    assert_eq!(
        recorder.reserved_credits(),
        manager_credits(CompletionKind::Put)
    );
    recorder.manager_response(
        MANAGER_SESSION,
        RequestSeq::new(2),
        ManagerResponse::Commit(CommitResponse::Committed { publish: None }),
    );
    assert!(matches!(
        next(&mut sent).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::Stored(_)))
    ));
    assert_eq!(recorder.reserved_credits(), 0);
    assert_eq!(orchestrator.admission.active_operations(), 0);
    orchestrator.shutdown().await;
}

#[tokio::test]
async fn duplicate_operation_routing_returns_only_the_failed_submissions_reservation() {
    let (orchestrator, mut sent, recorder) = start();
    let put = || {
        orchestrator.put(
            SESSION,
            IpcOperationId::new(1),
            PutIpcRequest::new(object_id(b"k"), 10, CopySpec::Auto),
            PutRequestKind::Put,
            MemoryType::CpuDram,
        )
    };
    put().unwrap();
    assert!(matches!(
        next(&mut sent).await,
        Sent::Manager(ManagerRequest::StartPut(_))
    ));
    assert_eq!(
        put().unwrap_err(),
        SubmitError::Route(RouteError::DuplicateOperation)
    );
    assert_eq!(orchestrator.admission.active_operations(), 1);
    assert_eq!(
        recorder.reserved_credits(),
        manager_credits(CompletionKind::Put)
    );
    recorder.manager_response(
        MANAGER_SESSION,
        RequestSeq::new(1),
        ManagerResponse::StartPut(StartPutResponse::Rejected {
            error: nixl_store_types::internal::StartPutError::Internal,
        }),
    );
    assert!(matches!(
        next(&mut sent).await,
        Sent::Reply(_, ConnectorReply::Completed(Outcome::PutRejected(_)))
    ));
    assert_eq!(recorder.reserved_credits(), 0);
    orchestrator.shutdown().await;
}

#[tokio::test]
async fn late_copy_completion_preserves_the_waiters_reused_staging_grant() {
    let (orchestrator, mut receiver, recorder) = start();
    let staging = &orchestrator.env.services.staging;
    let spare = staging.acquire(operation(99), 10).unwrap().unwrap();
    let answer = |sequence| {
        recorder.manager_response(
            MANAGER_SESSION,
            RequestSeq::new(sequence),
            ManagerResponse::StartGet(StartGetResponse::Acquired {
                buffer: remote_slot(10),
            }),
        );
    };

    get(&orchestrator, 1).unwrap();
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::StartGet(_))
    ));
    answer(1);
    let Sent::Reply(op, ConnectorReply::FromStore(first)) = next(&mut receiver).await else {
        panic!("the first GET must hold the staging grant");
    };
    assert_eq!(op, operation(1));

    get(&orchestrator, 2).unwrap();
    assert!(matches!(
        next(&mut receiver).await,
        Sent::Manager(ManagerRequest::StartGet(_))
    ));
    answer(2);
    wait_for_staging_waiter(staging).await;
    assert_eq!(staging.waiting(), 1);

    orchestrator.copy_done(operation(1), CopyOutcome::Success);
    assert!(matches!(next(&mut receiver).await,
        Sent::Reply(op, ConnectorReply::Completed(Outcome::Read(_))) if op == operation(1)));
    assert!(matches!(next(&mut receiver).await,
        Sent::Reply(op, ConnectorReply::FromStore(range)) if op == operation(2) && range == first));

    // Both GETs route to the same shard, so the second GET's grant is
    // published after the first GET's terminal step has finished.
    assert!(
        orchestrator
            .router
            .send(operation(1), Event::CopyDone(CopyOutcome::Success))
            .is_err()
    );
    assert_eq!(staging.capacity().allocated_slots(), 2);
    assert!(staging.acquire(operation(3), 10).unwrap().is_none());
    assert!(staging.cancel(operation(3)).is_empty());

    orchestrator.copy_done(operation(2), CopyOutcome::Success);
    assert!(matches!(next(&mut receiver).await,
        Sent::Reply(op, ConnectorReply::Completed(Outcome::Read(_))) if op == operation(2)));
    assert!(staging.release(spare).is_empty());
    assert_eq!(staging.capacity().allocated_slots(), 0);
    assert_eq!(recorder.accept_completions(), 2);
    orchestrator.shutdown().await;
}
