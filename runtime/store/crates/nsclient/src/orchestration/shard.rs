// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A key shard: the owner of the live operations of its keys.
//!
//! A shard takes one mailbox message at a time and handles it as one
//! synchronous step. A step never awaits and never performs I/O: the effects
//! it produces are pushed to the [`OutputChannels`] and the [`Router`] right
//! after the step, and every push is non-blocking.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use nixl_store_types::internal::{RequestSeq, RpcSessionId, WriteFailed};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::task::JoinHandle;
use tracing::{Span, debug, debug_span, error, trace, warn};

use super::{
    ClearOperation, ConnectorReply, Effect, EnqueueError, Event, GetOperation, ManagerReplyRoute,
    ManagerRequest, ManagerReservation, ManagerResponse, OperationRef, OrchestrationConfig,
    Outcome, OutputChannels, PutOperation, Router, ShardMessage, SharedServices,
    SizeQueryOperation, StepContext,
};

/// Test-only interception of the otherwise process-fatal capacity violation.
#[cfg(test)]
trait FatalHandler: std::fmt::Debug + Send + Sync {
    fn capacity_violation(&self, session: RpcSessionId, operation: OperationRef);
}

/// Everything the shards share: the services their steps call and the channels
/// their effects go to.
#[derive(Debug)]
pub struct ShardEnv {
    /// The services a step may call.
    pub services: SharedServices,
    /// Where the effects of steps are sent.
    pub outputs: OutputChannels,
    /// The RPC session that new operations send Manager messages under, as a
    /// raw id.
    manager_session: AtomicU64,
    #[cfg(test)]
    fatal_handler: Option<Arc<dyn FatalHandler>>,
}

impl ShardEnv {
    /// Creates the environment; new operations send Manager messages under
    /// `manager_session`.
    pub fn new(
        services: SharedServices,
        outputs: OutputChannels,
        manager_session: RpcSessionId,
    ) -> Self {
        Self {
            services,
            outputs,
            manager_session: AtomicU64::new(manager_session.get()),
            #[cfg(test)]
            fatal_handler: None,
        }
    }

    /// Returns the RPC session that new operations send Manager messages under.
    pub(super) fn manager_session(&self) -> RpcSessionId {
        RpcSessionId::new(self.manager_session.load(Ordering::Acquire))
    }

    /// Replaces the RPC session used by new operations and returns the previous
    /// session, whose operations must be told it ended.
    pub fn set_manager_session(&self, session: RpcSessionId) -> RpcSessionId {
        RpcSessionId::new(self.manager_session.swap(session.get(), Ordering::AcqRel))
    }

    /// Stops the entire process without unwinding shard tasks. A Tokio task
    /// panic would only stop one shard while its siblings kept running.
    fn capacity_violation(&self, session: RpcSessionId, operation: OperationRef) {
        #[cfg(test)]
        if let Some(handler) = &self.fatal_handler {
            handler.capacity_violation(session, operation);
            return;
        }
        // A buffered tracing writer may not flush before abort. Write directly
        // to stderr as well, and never let an I/O error prevent termination.
        let _ = writeln!(
            std::io::stderr().lock(),
            "fatal: ManagerPort returned QueueFull after local admission: \
             operation={operation:?}, rpc_session={session:?}; aborting NSClient"
        );
        std::process::abort();
    }
}

type ResponseCheck = fn(&ManagerResponse) -> bool;

/// Returns the response check for a Manager request.
fn response_check(request: &ManagerRequest) -> ResponseCheck {
    match request {
        ManagerRequest::StartPut(_) => |r| matches!(r, ManagerResponse::StartPut(_)),
        ManagerRequest::Commit(_) => |r| matches!(r, ManagerResponse::Commit(_)),
        ManagerRequest::AbortPut(_) => |r| matches!(r, ManagerResponse::AbortPut(_)),
        ManagerRequest::StartGet(_) => |r| matches!(r, ManagerResponse::StartGet(_)),
        ManagerRequest::StableMetadataQuery(_) => {
            |r| matches!(r, ManagerResponse::StableMetadataQuery(_))
        }
        ManagerRequest::Clear(_) => |r| matches!(r, ManagerResponse::Clear(_)),
        ManagerRequest::SizeQuery(_) => |r| matches!(r, ManagerResponse::SizeQuery(_)),
    }
}

/// A live operation of any kind.
#[derive(Debug)]
enum Operation {
    Put(PutOperation),
    Get(GetOperation),
    Clear(ClearOperation),
    SizeQuery(SizeQueryOperation),
}

impl Operation {
    /// Returns the kind of the operation, for logs.
    const fn kind(&self) -> &'static str {
        match self {
            Self::Put(_) => "PUT",
            Self::Get(_) => "GET",
            Self::Clear(_) => "clear",
            Self::SizeQuery(_) => "size query",
        }
    }

    /// Steps the operation with one event.
    fn step(&mut self, event: Event, ctx: &mut StepContext<'_>) -> bool {
        match self {
            Self::Put(put) => put.step(event, ctx),
            Self::Get(get) => get.step(event, ctx),
            Self::Clear(clear) => clear.step(event, ctx),
            Self::SizeQuery(query) => query.step(event, ctx),
        }
    }

    /// Releases resources allocated at start when the initial Manager request
    /// was never queued.
    fn cancel_unsent(self, ctx: &mut StepContext<'_>) {
        if let Self::Put(put) = self {
            put.cancel_unsent(ctx);
        }
    }
}

/// A live operation with the shard's bookkeeping for it.
#[derive(Debug)]
struct OperationEntry {
    /// The operation context re-entered for each synchronous step.
    span: Span,
    /// The Manager RPC session the operation started under. Every Manager
    /// message of the operation is sent under it.
    session: RpcSessionId,
    reservation: Arc<dyn ManagerReservation>,
    state: Operation,
    /// The Manager requests the operation has outstanding.
    pending_requests: Vec<RequestSeq>,
    /// The running staging-wait deadline, while the operation waits for staging.
    deadline: Option<JoinHandle<()>>,
}

/// One key shard.
#[derive(Debug)]
pub struct Shard {
    index: usize,
    /// Each live operation.
    operations: HashMap<OperationRef, OperationEntry>,
    /// Operation expected to receive each Manager response, by the RPC
    /// session and sequence of its request.
    manager_requests: HashMap<(RpcSessionId, RequestSeq), (OperationRef, ResponseCheck)>,
    manager_reply_route: ManagerReplyRoute,
    /// The effects of the step being handled. Every step pushes to this one
    /// buffer, and it is empty between steps.
    effects: Vec<Effect>,
    env: Arc<ShardEnv>,
    router: Arc<Router>,
    staging_wait_deadline: Duration,
    local_proposals: bool,
}

impl Shard {
    /// Creates shard number `index`, which handles the mailbox the router
    /// created for that index.
    pub fn new(
        index: usize,
        env: Arc<ShardEnv>,
        router: Arc<Router>,
        config: &OrchestrationConfig,
    ) -> Self {
        Self {
            index,
            operations: HashMap::new(),
            manager_requests: HashMap::new(),
            manager_reply_route: router.manager_reply_route(index),
            effects: Vec::new(),
            env,
            router,
            staging_wait_deadline: config.staging_wait_deadline,
            local_proposals: config.local_proposals,
        }
    }

    /// Handles mailbox messages one at a time until the mailbox closes or the
    /// task is aborted.
    pub async fn run(mut self, mut mailbox: UnboundedReceiver<ShardMessage>) {
        while let Some(message) = mailbox.recv().await {
            self.handle(message);
        }
    }

    /// Handles one mailbox message as one synchronous step.
    ///
    /// It must run inside a Tokio runtime, because a waiting operation starts
    /// a deadline timer.
    pub fn handle(&mut self, message: ShardMessage) {
        match message {
            ShardMessage::StartPut {
                operation,
                request,
                kind,
                permit,
                reservation,
            } => self.start(operation, reservation, |ctx| {
                PutOperation::start(operation, &request, kind, permit, ctx).map(Operation::Put)
            }),
            ShardMessage::StartGet {
                operation,
                request,
                permit,
                reservation,
                credit,
            } => self.start(operation, reservation, |ctx| {
                GetOperation::start(operation, &request, permit, credit, ctx).map(Operation::Get)
            }),
            ShardMessage::StartClear {
                operation,
                request,
                permit,
                reservation,
            } => self.start(operation, reservation, |ctx| {
                let clear = ClearOperation::start(operation, request, permit, ctx);
                Ok(Operation::Clear(clear))
            }),
            ShardMessage::StartSizeQuery {
                operation,
                request,
                permit,
                reservation,
            } => self.start(operation, reservation, |ctx| {
                let query = SizeQueryOperation::start(operation, request, permit, ctx);
                Ok(Operation::SizeQuery(query))
            }),
            ShardMessage::ManagerResponse {
                session,
                request_seq,
                response,
            } => self.handle_manager_response(session, request_seq, response),
            ShardMessage::SessionTeardown { session } => {
                let ended: Vec<_> = self
                    .operations
                    .keys()
                    .filter(|operation| operation.session_id() == session)
                    .copied()
                    .collect();
                for operation in ended {
                    self.handle_event(operation, Event::SessionTeardown);
                }
            }
            ShardMessage::ManagerSessionChanged { old_session } => {
                // A delayed notification must not end operations that already
                // started under a later session.
                let lost: Vec<_> = self
                    .operations
                    .iter()
                    .filter(|(_, entry)| entry.session == old_session)
                    .map(|(operation, _)| *operation)
                    .collect();
                for operation in lost {
                    self.handle_event(operation, Event::ManagerSessionLost);
                }
            }
            ShardMessage::Event { operation, event } => self.handle_event(operation, event),
        }
    }

    /// Starts an operation under the current Manager session.
    ///
    /// `start` returns the live operation, or the outcome it ended with at once.
    /// Such an operation released its admission slot and created no Manager
    /// state, so its route is retired before its result is sent.
    fn start(
        &mut self,
        operation: OperationRef,
        reservation: Arc<dyn ManagerReservation>,
        start: impl FnOnce(&mut StepContext) -> Result<Operation, Outcome>,
    ) {
        let span = debug_span!(
            target: "nixl_store_nsclient::operation",
            parent: None,
            "nsclient_operation",
            ipc_session = operation.session_id().get(),
            operation = operation.operation_id().get(),
        );
        let _entered = span.clone().entered();
        let session = reservation.session_id();
        let mut effects = std::mem::take(&mut self.effects);
        let mut ctx = StepContext::new(
            operation,
            &self.env.services,
            self.local_proposals,
            &mut effects,
        );
        match start(&mut ctx) {
            Ok(state) => {
                let Effect::Manager(request) = effects.remove(0) else {
                    unreachable!("every started operation begins with a Manager request");
                };
                let accepts = response_check(&request);
                match reservation.request(request, &self.manager_reply_route) {
                    Ok(request_seq) => {
                        trace!(kind = state.kind(), shard = self.index, "operation started");
                        trace!(
                            rpc_session = session.get(),
                            request_seq = request_seq.get(),
                            "Manager request sent"
                        );
                        self.operations.insert(
                            operation,
                            OperationEntry {
                                span,
                                session,
                                reservation: Arc::clone(&reservation),
                                state,
                                pending_requests: vec![request_seq],
                                deadline: None,
                            },
                        );
                        self.track_manager_request(session, operation, request_seq, accepts);
                    }
                    Err(EnqueueError::SessionMismatch | EnqueueError::Unavailable) => {
                        effects.clear();
                        state.cancel_unsent(&mut StepContext::new(
                            operation,
                            &self.env.services,
                            self.local_proposals,
                            &mut effects,
                        ));
                        drop(reservation);
                        self.router.forget(operation);
                        warn!(
                            ipc_session = operation.session_id().get(),
                            operation = operation.operation_id().get(),
                            rpc_session = session.get(),
                            "the Manager RPC session is no longer current"
                        );
                        effects.push(Effect::Reply(ConnectorReply::Completed(
                            Outcome::ManagerSessionLost,
                        )));
                        self.reply_only(operation, &mut effects);
                        self.effects = effects;
                        return;
                    }
                    Err(error) => {
                        effects.clear();
                        self.handle_enqueue_error(session, operation, error);
                        self.effects = effects;
                        return;
                    }
                }
            }
            Err(outcome) => {
                drop(reservation);
                self.router.forget(operation);
                ctx.reply(ConnectorReply::Completed(outcome));
                self.reply_only(operation, &mut effects);
                self.effects = effects;
                return;
            }
        }
        self.dispatch(operation, session, reservation.as_ref(), &mut effects);
        self.effects = effects;
    }

    fn reply_only(&self, operation: OperationRef, effects: &mut Vec<Effect>) {
        for effect in effects.drain(..) {
            let Effect::Reply(reply) = effect else {
                unreachable!("an unstarted operation emits only its terminal reply");
            };
            if let ConnectorReply::Completed(outcome) = &reply {
                trace!(?outcome, "operation completed");
            }
            self.env.outputs.connector.reply(operation, reply);
        }
    }

    /// Passes a Manager response to the operation that waits for it, unless no
    /// outstanding request matches it.
    fn handle_manager_response(
        &mut self,
        session: RpcSessionId,
        request_seq: RequestSeq,
        response: ManagerResponse,
    ) {
        if session != self.env.manager_session() {
            debug!(
                rpc_session = session.get(),
                request_seq = request_seq.get(),
                "Manager response from a previous session; dropped"
            );
            return;
        }
        // The answer to a request of a retired operation is expected.
        let Entry::Occupied(slot) = self.manager_requests.entry((session, request_seq)) else {
            debug!(
                rpc_session = session.get(),
                request_seq = request_seq.get(),
                "Manager response for no outstanding request; dropped"
            );
            return;
        };
        let &(operation, accepts) = slot.get();
        let parent = || {
            self.operations
                .get(&operation)
                .and_then(|entry| entry.span.id())
        };
        trace!(
            parent: parent(),
            rpc_session = session.get(),
            request_seq = request_seq.get(),
            "Manager response received"
        );
        if !accepts(&response) {
            warn!(
                parent: parent(),
                ipc_session = operation.session_id().get(),
                operation = operation.operation_id().get(),
                rpc_session = session.get(),
                request_seq = request_seq.get(),
                "mismatched Manager response; dropped"
            );
            return;
        }
        slot.remove();
        if let Some(entry) = self.operations.get_mut(&operation) {
            entry.pending_requests.retain(|&seq| seq != request_seq);
        }
        self.handle_event(operation, Event::ManagerResponse(request_seq, response));
    }

    /// Steps the operation an event is for, and retires it when it is done.
    fn handle_event(&mut self, operation: OperationRef, event: Event) {
        if matches!(event, Event::ManagerSessionLost) {
            // Answers to the operation's outstanding requests will not come.
            self.forget_requests(operation);
        }
        let Some(entry) = self.operations.get_mut(&operation) else {
            self.handle_stray_event(operation, event);
            return;
        };
        let _entered = entry.span.clone().entered();
        let session = entry.session;
        // Retain capacity through retirement and dispatch of the step's cleanup.
        let reservation = Arc::clone(&entry.reservation);
        let mut effects = std::mem::take(&mut self.effects);
        let retired = entry.state.step(
            event,
            &mut StepContext::new(
                operation,
                &self.env.services,
                self.local_proposals,
                &mut effects,
            ),
        );
        if retired {
            self.retire(operation);
        }
        self.dispatch(operation, session, reservation.as_ref(), &mut effects);
        self.effects = effects;
    }

    /// Stops waiting for the answers to the Manager requests of `operation`.
    fn forget_requests(&mut self, operation: OperationRef) {
        if let Some(entry) = self.operations.get_mut(&operation) {
            for request_seq in entry.pending_requests.drain(..) {
                self.manager_requests.remove(&(entry.session, request_seq));
            }
        }
    }

    /// Removes all shard-local bookkeeping for a retired operation.
    fn retire(&mut self, operation: OperationRef) {
        self.forget_requests(operation);
        if let Some(entry) = self.operations.remove(&operation)
            && let Some(deadline) = entry.deadline
        {
            deadline.abort();
        }
        self.router.forget(operation);
    }

    /// Handles an event for an operation this shard no longer has.
    ///
    /// A "staging available" wake-up must not be lost: the operation cannot use
    /// the freed staging, so it goes to the next waiter. Anything else is
    /// dropped.
    fn handle_stray_event(&mut self, operation: OperationRef, event: Event) {
        match event {
            Event::StagingAvailable => {
                let woken = self.env.services.staging.cancel(operation);
                self.route_wakes(woken);
            }
            event => debug!(
                ipc_session = operation.session_id().get(),
                operation = operation.operation_id().get(),
                ?event,
                "event for a retired operation; dropped"
            ),
        }
    }

    /// Carries out the effects of one step of `operation`, which started under
    /// the Manager `session`.
    fn dispatch(
        &mut self,
        operation: OperationRef,
        session: RpcSessionId,
        reservation: &dyn ManagerReservation,
        effects: &mut Vec<Effect>,
    ) {
        for effect in effects.drain(..) {
            match effect {
                Effect::Reply(reply) => {
                    if let ConnectorReply::Completed(outcome) = &reply {
                        trace!(?outcome, "operation completed");
                    }
                    self.env.outputs.connector.reply(operation, reply)
                }
                Effect::Manager(request) => {
                    self.send_manager_request(session, operation, reservation, request)
                }
                Effect::WriteFailed(failure) => {
                    self.send_write_failed(session, operation, reservation, failure)
                }
                Effect::GetCompletion(completion) => {
                    if let Err(error) = reservation.completion(completion) {
                        self.handle_enqueue_error(session, operation, error);
                    }
                }
                Effect::Transfer(plan) => self.env.outputs.transfers.submit(operation, plan),
                Effect::Fence(peer) => self.env.outputs.transfers.fence(operation, peer),
                Effect::WaitForStaging => self.start_deadline(operation),
                Effect::Wake(next) => self.route_wake(next),
            }
        }
    }

    /// Sends and records one response-correlated Manager request under `session`.
    fn send_manager_request(
        &mut self,
        session: RpcSessionId,
        operation: OperationRef,
        reservation: &dyn ManagerReservation,
        request: ManagerRequest,
    ) {
        let accepts = response_check(&request);
        match reservation.request(request, &self.manager_reply_route) {
            Ok(request_seq) => {
                trace!(
                    rpc_session = session.get(),
                    request_seq = request_seq.get(),
                    "Manager request sent"
                );
                // A retired operation takes no answer, so nothing is recorded for it.
                let Some(entry) = self.operations.get_mut(&operation) else {
                    return;
                };
                entry.pending_requests.push(request_seq);
                self.track_manager_request(session, operation, request_seq, accepts);
            }
            Err(error) => self.handle_enqueue_error(session, operation, error),
        }
    }

    fn track_manager_request(
        &mut self,
        session: RpcSessionId,
        operation: OperationRef,
        request_seq: RequestSeq,
        accepts: ResponseCheck,
    ) {
        if self
            .manager_requests
            .insert((session, request_seq), (operation, accepts))
            .is_some()
        {
            warn!(
                ipc_session = operation.session_id().get(),
                operation = operation.operation_id().get(),
                rpc_session = session.get(),
                request_seq = request_seq.get(),
                "the Manager port reused an outstanding request sequence"
            );
        }
    }

    /// Tells the Manager, under `session`, that a write failed.
    fn send_write_failed(
        &self,
        session: RpcSessionId,
        operation: OperationRef,
        reservation: &dyn ManagerReservation,
        failure: WriteFailed,
    ) {
        if let Err(error) = reservation.write_failed(failure) {
            self.handle_enqueue_error(session, operation, error);
        }
    }

    /// Distinguishes an obsolete session from a broken admitted-work guarantee.
    fn handle_enqueue_error(
        &self,
        session: RpcSessionId,
        operation: OperationRef,
        error: EnqueueError,
    ) {
        match error {
            EnqueueError::SessionMismatch | EnqueueError::Unavailable => {
                warn!(
                    ipc_session = operation.session_id().get(),
                    operation = operation.operation_id().get(),
                    rpc_session = session.get(),
                    "the Manager RPC session is no longer current"
                );
                let _ = self.router.send(operation, Event::ManagerSessionLost);
            }
            EnqueueError::QueueFull
            | EnqueueError::InvalidRequest
            | EnqueueError::MessageTooLarge { .. } => {
                error!(
                    ipc_session = operation.session_id().get(),
                    operation = operation.operation_id().get(),
                    rpc_session = session.get(),
                    %error,
                    "Manager port violated its capacity guarantee for admitted work"
                );
                // Tokio catches task panics, so panic! would leave the other
                // shards running. Abort the process instead, without unwinding
                // operation state or claiming the Manager reclaimed anything.
                // Admission already reserved the operation's capacity.
                // Refusing valid admitted work is a business-adapter bug.
                self.env.capacity_violation(session, operation);
            }
        }
    }

    /// Delivers a wake-up to the shard that owns `operation`.
    ///
    /// A "staging available" wake-up for an operation that is gone goes on to
    /// the waiters that can use its slot, until each slot is taken or no
    /// waiter is left.
    fn route_wake(&mut self, operation: OperationRef) {
        if self
            .router
            .send(operation, Event::StagingAvailable)
            .is_err()
        {
            self.route_wakes(self.env.services.staging.cancel(operation));
        }
    }

    /// Delivers wake-ups in order.
    fn route_wakes(&mut self, operations: Vec<OperationRef>) {
        let mut queue = VecDeque::from(operations);
        while let Some(operation) = queue.pop_front() {
            if self
                .router
                .send(operation, Event::StagingAvailable)
                .is_err()
            {
                queue.extend(self.env.services.staging.cancel(operation));
            }
        }
    }

    /// Starts the staging-wait deadline of `operation`, if it is live.
    fn start_deadline(&mut self, operation: OperationRef) {
        let Some(entry) = self.operations.get_mut(&operation) else {
            return;
        };
        let router = Arc::clone(&self.router);
        let delay = self.staging_wait_deadline;
        let timer = tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            // The operation may have retired; its event is then dropped.
            let _ = router.send(operation, Event::StagingDeadline);
        });
        if let Some(previous) = entry.deadline.replace(timer) {
            previous.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, OnceLock};

    use nixl_store_types::api::CopySpec;
    use nixl_store_types::internal::{
        AbortPutRequest, AcquireSeqNum, CommitRequest, CommitResponse, GetIpcRequest,
        PutIpcRequest, PutRequestKind, SegmentRef, StableMetadataQueryRequest,
        StableMetadataQueryResponse, StableMetadataQueryRpcError, StartGetRequest,
        StartGetResponse, StartPutError, StartPutRequest, StartPutResponse, WriteFailureReason,
    };
    use tokio::sync::mpsc::UnboundedReceiver;

    use super::*;
    use crate::orchestration::test_support::{
        LOCAL_PEER, LOCAL_REGION, MANAGER_SESSION, Recorder, SESSION, SLOT_CAPACITY, Sent,
        block_staging, copied, local_slots, object_id, operation, placed, placed_answer,
        remote_slot, staging_is_free, staging_pool, start_put,
    };
    use crate::orchestration::{
        AcquireSeqGenerator, Admission, ConnectorPort, EnqueueError, ManagerPort, Outcome,
        PeerMetadataCache, TransferPort, lock,
    };

    const SEQ: RequestSeq = RequestSeq::new(1);

    #[derive(Debug, Default)]
    struct RecordingFatalHandler {
        calls: Mutex<Vec<(RpcSessionId, OperationRef)>>,
    }

    impl FatalHandler for RecordingFatalHandler {
        fn capacity_violation(&self, session: RpcSessionId, operation: OperationRef) {
            lock(&self.calls).push((session, operation));
        }
    }

    /// An answer to a metadata query.
    fn metadata_answer() -> ManagerResponse {
        ManagerResponse::StableMetadataQuery(StableMetadataQueryResponse::Rejected {
            error: StableMetadataQueryRpcError::Internal,
        })
    }

    /// One shard wired to a router and a recorder.
    struct Harness {
        shard: Shard,
        env: Arc<ShardEnv>,
        recorder: Arc<Recorder>,
        router: Arc<Router>,
        mailbox: UnboundedReceiver<ShardMessage>,
        sent: UnboundedReceiver<Sent>,
        admission: Admission,
    }

    impl Harness {
        fn new(staging_slots: u64) -> Self {
            Self::with_fatal_handler(staging_slots, None)
        }

        fn with_fatal_handler(
            staging_slots: u64,
            fatal_handler: Option<Arc<dyn FatalHandler>>,
        ) -> Self {
            Self::configured(
                staging_slots,
                &OrchestrationConfig::default(),
                fatal_handler,
                false,
            )
        }

        fn with_config(staging_slots: u64, config: &OrchestrationConfig) -> Self {
            Self::configured(staging_slots, config, None, false)
        }

        /// A harness whose PUTs propose slots of the Local segment of
        /// [`local_slots`].
        fn with_local_proposals(staging_slots: u64) -> Self {
            let config = OrchestrationConfig {
                local_proposals: true,
                ..OrchestrationConfig::default()
            };
            Self::configured(staging_slots, &config, None, true)
        }

        fn configured(
            staging_slots: u64,
            config: &OrchestrationConfig,
            fatal_handler: Option<Arc<dyn FatalHandler>>,
            has_local_slots: bool,
        ) -> Self {
            let (router, mut mailboxes) = Router::new(std::num::NonZeroUsize::MIN);
            let (recorder, sent) = Recorder::new();
            let mut env = ShardEnv::new(
                SharedServices {
                    staging: staging_pool(staging_slots),
                    local_slots: if has_local_slots {
                        Arc::new(local_slots())
                    } else {
                        Arc::default()
                    },
                    peers: PeerMetadataCache::new(16),
                    acquire_seq: AcquireSeqGenerator::new(),
                    peer_id: LOCAL_PEER,
                },
                OutputChannels {
                    connector: Arc::clone(&recorder) as Arc<dyn ConnectorPort>,
                    manager: Arc::clone(&recorder) as Arc<dyn ManagerPort>,
                    transfers: Arc::clone(&recorder) as Arc<dyn TransferPort>,
                },
                MANAGER_SESSION,
            );
            env.fatal_handler = fatal_handler;
            let env = Arc::new(env);
            let admission = Admission::new(config);
            admission.open_session(SESSION).unwrap();
            Self {
                shard: Shard::new(0, Arc::clone(&env), Arc::clone(&router), config),
                env,
                recorder,
                router,
                mailbox: mailboxes.remove(0),
                sent,
                admission,
            }
        }

        /// Handles every message waiting in the mailbox, including those that
        /// handling produces, and returns what was sent.
        fn pump(&mut self) -> Vec<Sent> {
            while let Ok(message) = self.mailbox.try_recv() {
                self.shard.handle(message);
            }
            std::iter::from_fn(|| self.sent.try_recv().ok()).collect()
        }

        fn put(&mut self, id: u64, key: &[u8]) {
            start_put(
                &self.router,
                &self.admission,
                operation(id),
                key,
                self.reservation(self.env.manager_session()),
            )
            .unwrap();
        }

        fn reservation(&self, session: RpcSessionId) -> Arc<dyn ManagerReservation> {
            self.recorder.reserve_credits(session, 2).unwrap()
        }

        fn get(&mut self, id: u64, key: &[u8]) {
            let (permit, credit) = self.admission.admit_get(SESSION).unwrap();
            let request = GetIpcRequest::new(object_id(key), 100, CopySpec::Auto);
            let shard = self.router.shard_for(request.object_id());
            let message = ShardMessage::StartGet {
                operation: operation(id),
                request,
                permit,
                reservation: self.reservation(self.env.manager_session()),
                credit,
            };
            self.router.start(operation(id), shard, message).unwrap();
        }

        fn reply(&self, session: RpcSessionId, seq: RequestSeq, response: ManagerResponse) {
            self.shard.manager_reply_route.send(session, seq, response);
        }

        fn send(&self, id: u64, event: Event) {
            self.router.send(operation(id), event).unwrap();
        }
    }

    /// Whether the effects ended the operation as lost, and nothing else.
    fn ended_as_lost(sent: &[Sent]) -> bool {
        matches!(
            sent,
            [Sent::Reply(
                _,
                ConnectorReply::Completed(Outcome::ManagerSessionLost)
            )]
        )
    }

    /// Whether the shard published a buffer to the connector.
    fn published(sent: &[Sent]) -> bool {
        sent.iter()
            .any(|sent| matches!(sent, Sent::Reply(_, ConnectorReply::ToStore(_))))
    }

    /// Runs `f` under a log-capturing subscriber and returns what it logged.
    ///
    /// Keep an inactive dispatcher registered so `tracing` combines the
    /// interests of both dispatchers. With only the capture dispatcher, a
    /// parallel test can cache a call site as disabled. The inactive dispatcher
    /// uses an `OFF` filter so it does not raise the process-wide max level.
    fn capture_logs(filter: &str, f: impl FnOnce()) -> String {
        static INACTIVE_DISPATCH: OnceLock<tracing::Dispatch> = OnceLock::new();
        INACTIVE_DISPATCH.get_or_init(|| {
            let subscriber = tracing_subscriber::fmt()
                .with_max_level(tracing::level_filters::LevelFilter::OFF)
                .finish();
            tracing::Dispatch::new(subscriber)
        });
        let output = tempfile::NamedTempFile::new().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .without_time()
            .with_writer(output.reopen().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, f);
        std::fs::read_to_string(output.path()).unwrap()
    }

    #[test]
    fn routed_responses_reenter_their_operation_span() {
        let operation_ids = [11, 22];
        let filter = concat!(
            "nixl_store_nsclient::operation=debug,",
            "nixl_store_nsclient::orchestration::shard=trace,",
            "nixl_store_nsclient::orchestration::put=trace",
        );
        let logs = capture_logs(filter, || {
            let mut harness = Harness::new(1);
            harness.put(operation_ids[0], b"first");
            harness.put(operation_ids[1], b"second");
            harness.pump();

            let response = ManagerResponse::StartPut(StartPutResponse::Rejected {
                error: StartPutError::Internal,
            });
            // Reverse the response order to verify each step uses its own span.
            for seq in [RequestSeq::new(2), SEQ] {
                harness.reply(MANAGER_SESSION, seq, response.clone());
            }
            harness.pump();

            // A response already in the mailbox can outlive its operation.
            harness.reply(MANAGER_SESSION, SEQ, response);
            harness.pump();
        });

        for (message, sequences) in [
            ("operation started", [1, 2]),
            ("Manager request sent", [1, 2]),
            ("Manager response received", [2, 1]),
            ("PUT state transition", [2, 1]),
            ("operation completed", [2, 1]),
        ] {
            let lines: Vec<_> = logs.lines().filter(|line| line.contains(message)).collect();
            assert_eq!(lines.len(), 2, "{logs}");
            for (line, sequence) in lines.into_iter().zip(sequences) {
                let operation = operation_ids[sequence - 1];
                let span = format!(
                    "nsclient_operation{{ipc_session={} operation={operation}}}",
                    SESSION.get()
                );
                assert!(line.contains(&span), "{line}");
                assert_eq!(line.matches("nsclient_operation{").count(), 1, "{line}");
                if matches!(
                    message,
                    "Manager request sent" | "Manager response received"
                ) {
                    let rpc = format!(
                        "rpc_session={} request_seq={sequence}",
                        MANAGER_SESSION.get()
                    );
                    assert!(line.contains(&rpc), "{line}");
                }
            }
        }
        let stray = logs
            .lines()
            .find(|line| line.contains("Manager response for no outstanding request"))
            .unwrap();
        assert!(!stray.contains("nsclient_operation{"), "{stray}");
    }

    #[test]
    fn mismatched_response_warning_keeps_correlation_without_the_operation_span() {
        let operation_id = 11;
        let logs = capture_logs("info", || {
            let mut harness = Harness::new(1);
            harness.put(operation_id, b"first");
            harness.pump();

            harness.reply(MANAGER_SESSION, SEQ, metadata_answer());
            assert!(harness.pump().is_empty());
        });

        let warning = logs
            .lines()
            .find(|line| line.contains("mismatched Manager response; dropped"))
            .unwrap_or_else(|| panic!("missing mismatched response warning: {logs}"));
        assert!(!warning.contains("nsclient_operation{"), "{warning}");
        assert!(
            warning.contains(&format!(
                "ipc_session={} operation={operation_id} rpc_session={} request_seq={}",
                SESSION.get(),
                MANAGER_SESSION.get(),
                SEQ.get(),
            )),
            "{warning}"
        );
    }

    #[tokio::test]
    async fn put_start_checks_staging_capacity_before_contacting_the_manager() {
        for kind in [PutRequestKind::Put, PutRequestKind::Upsert] {
            let mut harness = Harness::new(1);
            // Reuse the same operation identity after each immediate rejection.
            for length in [SLOT_CAPACITY + 1, u64::MAX, SLOT_CAPACITY] {
                let operation = operation(1);
                let request = PutIpcRequest::new(object_id(b"k"), length, CopySpec::Auto);
                let shard = harness.router.shard_for(request.object_id());
                let permit = harness.admission.admit_put(SESSION).unwrap();
                harness
                    .router
                    .start(
                        operation,
                        shard,
                        ShardMessage::StartPut {
                            operation,
                            request,
                            kind,
                            permit,
                            reservation: harness.reservation(MANAGER_SESSION),
                        },
                    )
                    .unwrap();
                assert_eq!(harness.admission.active_operations(), 1);

                let sent = harness.pump();
                if length > SLOT_CAPACITY {
                    assert!(matches!(
                        &sent[..],
                        [Sent::Reply(op, ConnectorReply::Completed(Outcome::ValueTooLarge))]
                            if *op == operation
                    ));
                    assert_eq!(harness.admission.active_operations(), 0);
                    assert!(harness.shard.operations.is_empty());
                    assert!(harness.shard.manager_requests.is_empty());
                    assert!(harness.recorder.manager_sessions().is_empty());
                    assert_eq!(harness.env.services.staging.waiting(), 0);
                    assert!(staging_is_free(&harness.env.services.staging));
                } else {
                    assert!(matches!(
                        &sent[..],
                        [Sent::Manager(ManagerRequest::StartPut(request))]
                            if request.value_length() == SLOT_CAPACITY
                                && request.request_kind() == kind
                    ));
                    harness.reply(MANAGER_SESSION, SEQ, placed_answer(remote_slot(length)));
                    assert!(published(&harness.pump()));
                    assert_eq!(harness.admission.active_operations(), 1);
                }
            }
        }
    }

    /// A Manager request that any operation may send.
    fn metadata_query() -> ManagerRequest {
        let slot = remote_slot(10);
        ManagerRequest::StableMetadataQuery(StableMetadataQueryRequest::new(SegmentRef::new(
            slot.slot_ref().slot_id().peer_id(),
            slot.segment_id(),
        )))
    }

    #[test]
    fn a_session_mismatch_reports_session_loss_without_recording_a_request() {
        let mut harness = Harness::new(1);
        harness.put(7, b"k");
        // Keep the admitted start alive without processing it so the router
        // knows the destination without sending StartPut yet.
        let _start = harness.mailbox.try_recv().unwrap();
        harness
            .recorder
            .refuse_manager_messages(Some(EnqueueError::SessionMismatch));

        harness.shard.send_manager_request(
            MANAGER_SESSION,
            operation(7),
            harness.reservation(MANAGER_SESSION).as_ref(),
            metadata_query(),
        );

        assert!(matches!(
            harness.mailbox.try_recv(),
            Ok(ShardMessage::Event {
                operation: op,
                event: Event::ManagerSessionLost,
            }) if op == operation(7)
        ));
        assert!(harness.mailbox.try_recv().is_err());
        assert!(harness.shard.manager_requests.is_empty());
        assert!(harness.recorder.manager_sessions().is_empty());
        assert!(harness.sent.try_recv().is_err());
    }

    #[test]
    fn queue_full_for_any_admitted_request_calls_fatal_handler_without_session_loss() {
        let slot = remote_slot(10);
        let requests = [
            ManagerRequest::StartPut(StartPutRequest::new(object_id(b"k"), 10, None)),
            ManagerRequest::StartGet(StartGetRequest::new(
                object_id(b"k"),
                AcquireSeqNum::new(1),
                10,
            )),
            ManagerRequest::Commit(CommitRequest::new_put(
                object_id(b"k"),
                slot.slot_ref(),
                SEQ,
            )),
            ManagerRequest::AbortPut(AbortPutRequest::Allocated {
                object_id: object_id(b"k"),
                slot_ref: slot.slot_ref(),
                mutation_request_seq: SEQ,
            }),
            metadata_query(),
        ];

        for request in requests {
            let fatal = Arc::new(RecordingFatalHandler::default());
            let mut harness = Harness::with_fatal_handler(1, Some(fatal.clone()));
            harness.put(7, b"k");
            let _start = harness.mailbox.try_recv().unwrap();
            harness
                .recorder
                .refuse_manager_messages(Some(EnqueueError::QueueFull));

            harness.shard.send_manager_request(
                MANAGER_SESSION,
                operation(7),
                harness.reservation(MANAGER_SESSION).as_ref(),
                request,
            );

            assert_eq!(*lock(&fatal.calls), [(MANAGER_SESSION, operation(7))]);
            assert!(harness.mailbox.try_recv().is_err(), "no session-loss event");
            assert!(harness.shard.manager_requests.is_empty());
            assert!(harness.recorder.manager_sessions().is_empty());
            assert!(
                harness.sent.try_recv().is_err(),
                "no cleanup or success reply"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn queue_full_aborts_the_process_from_a_tokio_task() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::Command;

        const CHILD: &str = "NIXL_STORE_MR63_ABORT_TEST_CHILD";
        const TEST: &str =
            "orchestration::shard::tests::queue_full_aborts_the_process_from_a_tokio_task";

        if std::env::var_os(CHILD).is_some() {
            let mut harness = Harness::new(1); // Default production abort handler.
            harness.put(7, b"k");
            harness
                .recorder
                .refuse_manager_messages(Some(EnqueueError::QueueFull));
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async move {
                    tokio::spawn(async move {
                        harness.shard.send_manager_request(
                            MANAGER_SESSION,
                            operation(7),
                            harness.reservation(MANAGER_SESSION).as_ref(),
                            metadata_query(),
                        );
                    })
                    .await
                    .expect("a task panic is not a process-wide fail-stop");
                });
            panic!("the production fatal handler returned instead of aborting");
        }

        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert_eq!(
            output.status.signal(),
            Some(6), // SIGABRT: a caught Tokio panic would instead exit normally/101.
            "expected process abort, got {:?}\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("fatal: ManagerPort returned QueueFull after local admission"),
            "the abort reason must be written without a tracing subscriber: {}",
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    fn write_failed_uses_the_same_enqueue_error_classification() {
        for error in [EnqueueError::SessionMismatch, EnqueueError::QueueFull] {
            let fatal = Arc::new(RecordingFatalHandler::default());
            let mut harness = Harness::with_fatal_handler(1, Some(fatal.clone()));
            harness.put(7, b"k");
            let _start = harness.mailbox.try_recv().unwrap();
            harness.recorder.refuse_manager_messages(Some(error));
            let failure = WriteFailed::new(
                remote_slot(10).slot_ref(),
                WriteFailureReason::CompletionLost,
            );

            harness.shard.send_write_failed(
                MANAGER_SESSION,
                operation(7),
                harness.reservation(MANAGER_SESSION).as_ref(),
                failure,
            );

            match error {
                EnqueueError::SessionMismatch => {
                    assert!(lock(&fatal.calls).is_empty());
                    assert!(matches!(
                        harness.mailbox.try_recv(),
                        Ok(ShardMessage::Event {
                            operation: op,
                            event: Event::ManagerSessionLost,
                        }) if op == operation(7)
                    ));
                }
                EnqueueError::QueueFull => {
                    assert_eq!(*lock(&fatal.calls), [(MANAGER_SESSION, operation(7))])
                }
                _ => unreachable!("only the two injected errors are tested"),
            }
            assert!(harness.mailbox.try_recv().is_err());
            assert!(harness.shard.manager_requests.is_empty());
            assert!(harness.sent.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn a_manager_request_is_sent_under_the_given_session() {
        let mut harness = Harness::new(1);
        let session = RpcSessionId::new(MANAGER_SESSION.get() + 1);
        harness.shard.send_manager_request(
            session,
            operation(7),
            harness.reservation(session).as_ref(),
            metadata_query(),
        );
        assert_eq!(harness.recorder.manager_sessions(), [session]);
        // The operation is not live, so its answer has nowhere to go.
        assert!(harness.shard.manager_requests.is_empty());
    }

    #[tokio::test]
    async fn a_reply_queued_during_submission_is_processed_after_the_request_is_recorded() {
        let mut harness = Harness::new(1);
        harness
            .recorder
            .reply_to_next_request_inline(ManagerResponse::StartPut(StartPutResponse::Rejected {
                error: StartPutError::Internal,
            }));

        harness
            .recorder
            .refuse_manager_messages(Some(EnqueueError::SessionMismatch));
        harness.put(1, b"k");
        assert!(ended_as_lost(&harness.pump()));
        assert!(harness.shard.manager_requests.is_empty());

        harness.recorder.refuse_manager_messages(None);
        harness.put(2, b"k");
        let start = harness.mailbox.try_recv().unwrap();
        harness.shard.handle(start);
        assert!(
            harness
                .shard
                .manager_requests
                .contains_key(&(MANAGER_SESSION, SEQ))
        );

        // The reply was already queued before request() returned. The shard
        // now processes it using the correlation recorded by the start step.
        assert!(matches!(
            harness.pump().as_slice(),
            [
                Sent::Manager(ManagerRequest::StartPut(_)),
                Sent::Reply(op, ConnectorReply::Completed(Outcome::PutRejected(
                    StartPutError::Internal
                ))),
            ] if *op == operation(2)
        ));
        assert!(harness.shard.manager_requests.is_empty());
    }

    #[tokio::test]
    async fn a_manager_session_change_ends_only_operations_of_older_sessions() {
        let mut harness = Harness::new(1);
        harness.put(1, b"k");
        harness.pump();
        // The second PUT reserves under the replacement session below.
        let new_session = RpcSessionId::new(MANAGER_SESSION.get() + 1);
        let old_session = harness.env.set_manager_session(new_session);
        harness.recorder.restart_request_sequence();
        harness.put(2, b"k");
        // An old reply can already be in the mailbox before the loss notice.
        // Both operations use sequence 1.
        harness.reply(MANAGER_SESSION, SEQ, placed_answer(remote_slot(10)));
        harness.router.manager_session_changed(old_session);

        let sent = harness.pump();
        assert!(matches!(
            &sent[..],
            [
                Sent::Manager(ManagerRequest::StartPut(_)),
                Sent::Reply(op, ConnectorReply::Completed(Outcome::ManagerSessionLost)),
            ] if *op == operation(1)
        ));
        assert_eq!(harness.recorder.manager_sessions()[1], new_session);
        assert!(harness.shard.operations.contains_key(&operation(2)));
        assert!(!harness.shard.operations.contains_key(&operation(1)));
        assert!(
            !harness
                .shard
                .manager_requests
                .contains_key(&(MANAGER_SESSION, SEQ))
        );
        assert_eq!(
            harness
                .shard
                .manager_requests
                .get(&(new_session, SEQ))
                .map(|(op, _)| *op),
            Some(operation(2)),
        );

        // Old-session cleanup must leave the new session's request routable.
        harness.reply(new_session, SEQ, placed_answer(remote_slot(10)));
        let sent = harness.pump();
        assert!(sent.iter().any(|sent| matches!(
            sent,
            Sent::Reply(op, ConnectorReply::ToStore(_)) if *op == operation(2)
        )));
    }

    #[tokio::test]
    async fn an_operation_keeps_the_session_it_started_under() {
        let mut harness = Harness::new(1);
        harness.get(1, b"k");
        harness.pump();

        // The session changes before the operation sends its next request.
        let new_session = RpcSessionId::new(MANAGER_SESSION.get() + 1);
        harness.env.set_manager_session(new_session);
        harness.send(
            1,
            Event::ManagerResponse(
                RequestSeq::new(1),
                ManagerResponse::StartGet(StartGetResponse::Acquired {
                    buffer: remote_slot(10),
                }),
            ),
        );
        harness.pump();
        assert_eq!(
            harness.recorder.manager_sessions(),
            [MANAGER_SESSION, MANAGER_SESSION]
        );

        // An operation that starts later uses the new session.
        harness.get(2, b"j");
        harness.pump();
        assert_eq!(harness.recorder.manager_sessions()[2], new_session);
    }

    #[tokio::test]
    async fn a_refused_manager_request_ends_the_operation_as_lost() {
        let mut harness = Harness::new(1);
        harness
            .recorder
            .refuse_manager_messages(Some(EnqueueError::SessionMismatch));
        harness.get(1, b"k");
        assert!(ended_as_lost(&harness.pump()));
        assert!(harness.shard.manager_requests.is_empty());
        assert!(harness.shard.operations.is_empty());
    }

    #[tokio::test]
    async fn unsent_start_put_frees_local_slot_without_publishing_buffer() {
        for error in [EnqueueError::SessionMismatch, EnqueueError::Unavailable] {
            let mut harness = Harness::with_local_proposals(1);
            harness.recorder.refuse_manager_messages(Some(error));
            harness.put(1, b"k");

            let sent = harness.pump();
            assert!(ended_as_lost(&sent), "{sent:?}");
            assert!(harness.shard.operations.is_empty());
            assert!(harness.shard.manager_requests.is_empty());
            let [(_, counts)] = harness.env.services.local_slots.counts()[..] else {
                panic!("one Local segment");
            };
            assert_eq!(counts, crate::SlotCounts::default());
        }
    }

    #[tokio::test]
    async fn lost_session_after_start_put_waits_for_copy_and_orphans_slot() {
        let mut harness = Harness::with_local_proposals(1);
        harness.put(1, b"k");

        let sent = harness.pump();
        assert!(
            matches!(
                &sent[..],
                [
                    Sent::Manager(ManagerRequest::StartPut(_)),
                    Sent::Reply(_, ConnectorReply::ToStore(range)),
                ] if range.region_id() == LOCAL_REGION
            ),
            "{sent:?}"
        );
        assert_eq!(harness.shard.operations.len(), 1);

        harness.router.manager_session_changed(MANAGER_SESSION);
        assert!(harness.pump().is_empty());

        // StartPut was queued, so the Manager may have seen the proposal: orphan it.
        harness.send(1, copied());
        assert!(ended_as_lost(&harness.pump()));
        assert!(harness.shard.operations.is_empty());
        let [(_, counts)] = harness.env.services.local_slots.counts()[..] else {
            panic!("one Local segment");
        };
        assert_eq!((counts.proposed, counts.orphaned), (0, 1));
    }

    #[tokio::test]
    async fn a_lost_manager_session_forgets_the_outstanding_requests() {
        let mut harness = Harness::new(1);
        harness.get(1, b"k");
        harness.pump();
        assert_eq!(harness.shard.manager_requests.len(), 1);

        harness.router.manager_session_changed(MANAGER_SESSION);
        assert!(ended_as_lost(&harness.pump()));
        assert!(harness.shard.manager_requests.is_empty());
        assert!(harness.shard.operations.is_empty());
    }

    #[tokio::test]
    async fn a_wake_for_a_retired_operation_goes_to_the_next_waiter() {
        let mut harness = Harness::new(1);
        let staging = &harness.env.services.staging;
        let blocker = block_staging(staging);
        // Operations 40 and 41 wait in the queue but have no live operation.
        staging.acquire(operation(40), 10).unwrap();
        staging.acquire(operation(41), 10).unwrap();
        assert_eq!(staging.release(blocker), [operation(40)]);

        harness.shard.route_wake(operation(40));
        assert!(staging_is_free(&harness.env.services.staging));
        assert!(harness.pump().is_empty());
    }

    #[tokio::test]
    async fn the_staging_deadline_ends_a_wait() {
        let config = OrchestrationConfig {
            transfer_deadline: Duration::from_millis(5),
            staging_wait_deadline: Duration::from_millis(20),
            ..OrchestrationConfig::default()
        };
        config.validate().unwrap();
        let mut harness = Harness::with_config(1, &config);
        let _blocker = block_staging(&harness.env.services.staging);
        harness.put(1, b"k");
        harness.pump();
        harness.send(1, placed(remote_slot(10)));
        harness.pump();

        tokio::time::sleep(Duration::from_millis(100)).await;
        let sent = harness.pump();
        assert!(sent.iter().any(|sent| matches!(
            sent,
            Sent::Reply(_, ConnectorReply::Completed(Outcome::StagingExhausted))
        )));
        assert!(
            sent.iter()
                .any(|sent| matches!(sent, Sent::Manager(ManagerRequest::AbortPut(_))))
        );
    }

    #[tokio::test]
    async fn a_manager_response_must_match_the_outstanding_request() {
        let mut harness = Harness::new(1);
        harness.put(1, b"k");
        harness.pump();

        // The wrong session, sequence and kind of answer are all dropped.
        let answer = placed_answer(remote_slot(10));
        harness.reply(
            RpcSessionId::new(MANAGER_SESSION.get() + 1),
            SEQ,
            answer.clone(),
        );
        assert!(!published(&harness.pump()));
        harness.reply(MANAGER_SESSION, RequestSeq::new(99), answer.clone());
        assert!(!published(&harness.pump()));
        harness.reply(
            MANAGER_SESSION,
            RequestSeq::new(1),
            ManagerResponse::Commit(CommitResponse::Cancelled),
        );
        assert!(!published(&harness.pump()));

        harness.reply(MANAGER_SESSION, SEQ, answer);
        assert!(published(&harness.pump()));
    }
}
