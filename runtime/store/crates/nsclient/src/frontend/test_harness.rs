// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The in-process NSClient and connector that the frontend tests share: a
//! real orchestrator with a backend that finishes at once, and a connector
//! that speaks the session protocol and the completion records.

use std::sync::Arc;
use std::time::{Duration, Instant};

use nixl_store_ipc::attach::{ConnectorAttachment, MappedRegion};
use nixl_store_ipc::completion::{
    Assigned, AssignedPoll, ConnectorRecords, CopyDone, DonePoll, Ready,
};
use nixl_store_ipc::session::{
    ConnectorChannel, ConnectorMessage, CopyArgs, Flushed, Received, Request, RequestItem,
    Requests, WireCopy, WireDevice,
};
use nixl_store_types::api::IdentifierLimits;
use nixl_store_types::internal::{
    CompletionResult, IpcOperationId, IpcRegionInfo, IpcRegionKind, PoolEpoch, RecordIndex,
    RegionId, RequestSeq, TransferError,
};
use tokio::sync::mpsc::UnboundedReceiver;

use super::{READ_BUDGET, SessionReplies};
use crate::orchestration::test_support::{
    LOCAL_PEER, LOCAL_REGION, MANAGER_SESSION, Recorder, Sent, local_slots, placed_answer,
    remote_slot, seed_peer, staging_is_free, staging_pool,
};
use crate::orchestration::{
    AcquireSeqGenerator, ConnectorPort, ManagerPort, ManagerRequest, ManagerResponse,
    OrchestrationConfig, Orchestrator, PeerMetadataCache, ResolvedPeer, SharedServices,
    TransferBackend, TransferPlan,
};

pub(super) const LIMITS: IdentifierLimits = IdentifierLimits::new(64, 64);
pub(super) const CAPACITY: u32 = 4;
/// The staging region of `staging_pool`.
pub(super) const STAGING: IpcRegionInfo = IpcRegionInfo::new(
    RegionId::new(1),
    IpcRegionKind::Staging,
    4096,
    PoolEpoch::INITIAL,
);
/// The Local segment region of `local_slots`.
pub(super) const LOCAL: IpcRegionInfo =
    IpcRegionInfo::new(LOCAL_REGION, IpcRegionKind::Local, 128, PoolEpoch::new(12));
/// How long a test waits for the task, the orchestrator or the connector.
pub(super) const PATIENCE: Duration = Duration::from_secs(2);

/// A backend whose transfers finish on the first poll.
pub(super) struct InstantBackend;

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

/// NSClient: the orchestrator with `SessionReplies` as its connector port, and
/// the Manager requests it sends.
pub(super) struct NsClient {
    pub(super) orchestrator: Arc<Orchestrator>,
    pub(super) replies: Arc<SessionReplies>,
    pub(super) manager: UnboundedReceiver<Sent>,
    recorder: Arc<Recorder>,
}

impl NsClient {
    pub(super) fn start() -> Self {
        Self::start_with(OrchestrationConfig::default())
    }

    pub(super) fn start_with(config: OrchestrationConfig) -> Self {
        let local = if config.local_proposals {
            Arc::new(local_slots())
        } else {
            Arc::default()
        };
        let services = SharedServices {
            staging: staging_pool(2),
            local_slots: local,
            peers: PeerMetadataCache::new(16),
            peer_id: LOCAL_PEER,
            acquire_seq: AcquireSeqGenerator::new(),
        };
        seed_peer(&services.peers, remote_slot(10));
        let replies = Arc::new(SessionReplies::default());
        let (recorder, manager) = Recorder::new();
        let orchestrator = Orchestrator::start(
            &config,
            services,
            Arc::clone(&replies) as Arc<dyn ConnectorPort>,
            recorder.clone() as Arc<dyn ManagerPort>,
            MANAGER_SESSION,
            || Ok(InstantBackend),
        )
        .unwrap();
        Self {
            orchestrator: Arc::new(orchestrator),
            replies,
            manager,
            recorder,
        }
    }

    pub(super) async fn manager_request(&mut self) -> ManagerRequest {
        let sent = tokio::time::timeout(PATIENCE, self.manager.recv())
            .await
            .expect("the orchestrator should ask the Manager")
            .expect("the Manager port is alive");
        match sent {
            Sent::Manager(request) => request,
            other => panic!("expected a Manager request, got {other:?}"),
        }
    }

    pub(super) fn answer(&self, request_seq: u64, response: ManagerResponse) {
        self.recorder
            .manager_response(MANAGER_SESSION, RequestSeq::new(request_seq), response);
    }

    /// Answers the PUT's StartPut, request `request_seq`, with a placement.
    pub(super) async fn place(&mut self, request_seq: u64) {
        let request = self.manager_request().await;
        assert!(
            matches!(request, ManagerRequest::StartPut(_)),
            "{request:?}"
        );
        self.answer(request_seq, placed_answer(remote_slot(10)));
    }

    pub(super) fn staging_is_free(&self) -> bool {
        staging_is_free(self.orchestrator.staging())
    }
}

pub(super) fn args(length: u64) -> CopyArgs {
    CopyArgs {
        length,
        copy: WireCopy::Auto,
        device: WireDevice::CpuDram,
    }
}

pub(super) fn put() -> Request {
    Request::Put(args(10))
}

/// The connector: its end of the socket, its records and its mappings. Its
/// liveness lock lasts until it and every token it handed out are dropped.
pub(super) struct Connector {
    pub(super) channel: Option<ConnectorChannel>,
    pub(super) records: ConnectorRecords,
    _regions: Vec<MappedRegion>,
}

impl Connector {
    pub(super) fn new(attachment: ConnectorAttachment) -> Self {
        Self {
            channel: Some(ConnectorChannel::new(attachment.stream).unwrap()),
            records: attachment.records,
            _regions: attachment.regions,
        }
    }

    /// Publishes Assigned for `request` on record `index`, for the key "k".
    pub(super) fn dispatch(&mut self, index: u32, request: Request) -> (RequestItem, Assigned) {
        let mut item = RequestItem {
            operation: IpcOperationId::new(0),
            record: RecordIndex::new(index),
            key: b"k".to_vec(),
            request,
        };
        let prepared = self
            .records
            .prepare(RecordIndex::new(index), item.kind())
            .unwrap();
        let (assigned, _cancel) = self.records.dispatch(prepared).unwrap();
        item.operation = assigned.assignment().operation;
        (item, assigned)
    }

    pub(super) fn send(&mut self, message: &ConnectorMessage) {
        let channel = self.channel.as_mut().expect("the socket is open");
        channel.send(message).unwrap();
        assert_eq!(channel.flush().unwrap(), Flushed::Empty);
    }

    pub(super) fn request(&mut self, items: Vec<RequestItem>) {
        self.send(&ConnectorMessage::Requests(Requests { items }));
    }

    /// Sends Detach and closes the socket.
    pub(super) fn detach(&mut self) {
        self.send(&ConnectorMessage::Detach);
        self.hang_up();
    }

    /// Closes the socket; the records stay mapped.
    pub(super) fn hang_up(&mut self) {
        self.channel = None;
    }

    /// Waits until NSClient has shut its end of the socket down. NSClient
    /// sends no final message.
    pub(super) async fn sees_eof(&mut self) {
        let channel = self.channel.as_mut().expect("the socket is open");
        let deadline = Instant::now() + PATIENCE;
        let eof = Received::Eof { after_final: false };
        while channel.read(&mut Vec::new(), READ_BUDGET).unwrap() != eof {
            assert!(Instant::now() < deadline, "NSClient kept the socket open");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// Polls `assigned` until NSClient publishes a buffer or a terminal.
    pub(super) async fn settle(&mut self, mut assigned: Assigned) -> AssignedPoll {
        let deadline = Instant::now() + PATIENCE;
        loop {
            match self.records.poll_assigned(assigned).unwrap() {
                AssignedPoll::Waiting(waiting) => assigned = waiting,
                settled => return settled,
            }
            assert!(
                Instant::now() < deadline,
                "NSClient left the record Assigned"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    pub(super) async fn buffer(&mut self, assigned: Assigned) -> Ready {
        match self.settle(assigned).await {
            AssignedPoll::Ready(ready) => ready,
            other => panic!("expected a published buffer, got {other:?}"),
        }
    }

    pub(super) async fn result_without_copy(&mut self, assigned: Assigned) -> CompletionResult {
        match self.settle(assigned).await {
            AssignedPoll::Completed(end) => {
                let result = end.result();
                self.records.retire(end).unwrap();
                result
            }
            other => panic!("expected a terminal, got {other:?}"),
        }
    }

    /// Copies into the published buffer and publishes CopyDone.
    pub(super) fn copy(&mut self, ready: Ready) -> CopyDone {
        self.copy_in(ready, STAGING)
    }

    /// Copies into the published buffer in `region` and publishes CopyDone.
    pub(super) fn copy_in(&mut self, ready: Ready, region: IpcRegionInfo) -> CopyDone {
        let (pending, work) = self
            .records
            .queue_copy(ready, region, region.length())
            .unwrap();
        // SAFETY: the test accesses no data buffer.
        let report = unsafe { work.try_start().unwrap().finish(Ok(())) };
        self.records.finish_copy(pending, report).unwrap()
    }

    pub(super) async fn result_after_copy(&mut self, mut done: CopyDone) -> CompletionResult {
        let deadline = Instant::now() + PATIENCE;
        loop {
            match self.records.poll_done(done).unwrap() {
                DonePoll::Waiting(waiting) => done = waiting,
                DonePoll::Completed(end) => {
                    let result = end.result();
                    self.records.retire(end).unwrap();
                    return result;
                }
            }
            assert!(
                Instant::now() < deadline,
                "NSClient did not finish the record"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
}
