// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session core: the state machine of one session's operations, without
//! I/O. See `docs/nsclient-ipc-frontend.md`, section "Operation flow".

use std::collections::HashMap;
use std::os::fd::BorrowedFd;
use std::sync::Arc;

use nixl_store_ipc::completion::{
    Accepted, CompletionError, CopyPoll, PeerRecords, PollError, PublicationError, Quarantined,
    Taken, TransitionError, WaitingCopy,
};
use nixl_store_ipc::session::{ChannelError, Requests};
use nixl_store_types::api::{IdentifierLimits, MemoryType, Namespace};
use nixl_store_types::internal::{
    BufferDirection, BufferGrant, EarlyTerminal, GetIpcRequest, IpcBufferRef, IpcOperationId,
    IpcSessionId, ObjectId, PutIpcRequest, PutRequestKind, RecordIndex,
};

use super::READY_BUDGET;
use super::mapping::{Submission, copy_outcome, early, refusal, store, submission};
use crate::orchestration::{
    ConnectorReply, CopyOutcome, OperationRef, Orchestrator, Outcome, SubmitError,
};

/// What the session core needs of the orchestrator.
pub(crate) trait SessionPort {
    fn put(
        &self,
        operation: IpcOperationId,
        request: PutIpcRequest,
        kind: PutRequestKind,
        device: MemoryType,
    ) -> Result<(), SubmitError>;
    fn get(
        &self,
        operation: IpcOperationId,
        request: GetIpcRequest,
        device: MemoryType,
    ) -> Result<(), SubmitError>;
    fn size_query(&self, operation: IpcOperationId, object: ObjectId) -> Result<(), SubmitError>;
    fn clear(&self, operation: IpcOperationId, object: ObjectId) -> Result<(), SubmitError>;
    fn copy_done(&self, operation: IpcOperationId, outcome: CopyOutcome);
    fn close(&self);
}

/// The orchestrator, seen from one session.
pub(crate) struct OrchestratorSession {
    pub(crate) orchestrator: Arc<Orchestrator>,
    pub(crate) session: IpcSessionId,
}

impl SessionPort for OrchestratorSession {
    fn put(
        &self,
        operation: IpcOperationId,
        request: PutIpcRequest,
        kind: PutRequestKind,
        device: MemoryType,
    ) -> Result<(), SubmitError> {
        self.orchestrator
            .put(self.session, operation, request, kind, device)
    }

    fn get(
        &self,
        operation: IpcOperationId,
        request: GetIpcRequest,
        device: MemoryType,
    ) -> Result<(), SubmitError> {
        self.orchestrator
            .get(self.session, operation, request, device)
    }

    fn size_query(&self, operation: IpcOperationId, object: ObjectId) -> Result<(), SubmitError> {
        self.orchestrator
            .size_query(self.session, operation, object)
    }

    fn clear(&self, operation: IpcOperationId, object: ObjectId) -> Result<(), SubmitError> {
        self.orchestrator.clear(self.session, operation, object)
    }

    fn copy_done(&self, operation: IpcOperationId, outcome: CopyOutcome) {
        self.orchestrator
            .copy_done(OperationRef::new(self.session, operation), outcome);
    }

    fn close(&self) {
        self.orchestrator.close_session(self.session);
    }
}

/// A protocol fault: the session ends.
#[derive(Debug, thiserror::Error)]
pub(crate) enum SessionFault {
    #[error("session channel failed: {0}")]
    Channel(#[from] ChannelError),
    #[error("completion record step failed: {0}")]
    Record(CompletionError),
    #[error("polling the completion records failed: {0}")]
    Poll(CompletionError),
    #[error("the orchestrator already holds operation ID {}", .0.get())]
    DuplicateOperation(IpcOperationId),
    #[error(
        "operation ID {} does not follow the session's last operation ID {}",
        .operation.get(),
        .last.get()
    )]
    OperationOrder {
        operation: IpcOperationId,
        last: IpcOperationId,
    },
    #[error("Detach with {0} operations outstanding")]
    DetachWithWork(usize),
}

/// One operation the orchestrator has not finished.
#[derive(Debug)]
struct Operation {
    index: RecordIndex,
    phase: Phase,
}

/// Where an operation's record is, with the token NSClient holds for it.
#[derive(Debug)]
enum Phase {
    Accepted(Accepted),
    Copying(WaitingCopy),
    /// The connector ended its copy. Holds `Succeeded` or `NotSucceeded` only.
    Copied(CopyPoll),
    /// The buffer was never published, and the orchestrator was told that the
    /// copy did not start: the socket had ended, the records were closed, or
    /// publication failed before it wrote anything.
    Withheld(Accepted),
    /// The connector exited while it could copy; the record is not touched again.
    Abandoned,
    /// The connector broke the protocol on this record while it may still
    /// copy: the buffer stays pinned until the connector exits.
    Quarantined(
        #[allow(dead_code, reason = "kept, unused, until the connector exits")]
        Quarantined<WaitingCopy>,
    ),
}

impl Phase {
    /// Whether the connector may still access the operation's buffer.
    fn is_pinned(&self) -> bool {
        matches!(self, Phase::Copying(_) | Phase::Quarantined(_))
    }
}

/// The operations of one session and the NSClient role of its records.
///
/// Known limitation: the record calls run on the session task's Tokio
/// worker, and the eventfds they ring and reset share their open file
/// description, and so `O_NONBLOCK`, with the connector. A connector that
/// clears `O_NONBLOCK` and fills the counter of the eventfd that wakes it
/// blocks the next ring (`publish_buffer`, `complete`, `release` and the
/// others) until it reads the counter. A connector that also reads
/// NSClient's own eventfd can block the reset in `take_ready` the same way.
/// Either needs deliberate misuse, and blocks one worker per session. See
/// the open questions of `docs/nsclient-ipc-frontend.md`.
pub(crate) struct SessionCore<P: SessionPort> {
    port: P,
    peer: PeerRecords,
    session: IpcSessionId,
    namespace: Namespace,
    limits: IdentifierLimits,
    operations: HashMap<IpcOperationId, Operation>,
    /// Record index to the operation that holds it.
    records: HashMap<RecordIndex, IpcOperationId>,
    /// The operation ID of the last item received, 0 before the first. The
    /// connector sends items in increasing ID order.
    last_operation: u64,
    /// Indices taken from the records, kept to reuse its allocation.
    ready: Vec<RecordIndex>,
    /// The session was closed with the orchestrator: by Detach, a socket end
    /// or a fault.
    ended: bool,
    /// The records role is closed: the core makes no record call.
    records_closed: bool,
    /// The number of operations whose phase is pinned.
    pinned: usize,
}

impl<P: SessionPort> SessionCore<P> {
    pub(crate) fn new(
        port: P,
        records: PeerRecords,
        session: IpcSessionId,
        namespace: Namespace,
        limits: IdentifierLimits,
    ) -> Self {
        Self {
            port,
            peer: records,
            session,
            namespace,
            limits,
            operations: HashMap::new(),
            records: HashMap::new(),
            last_operation: 0,
            ready: Vec::new(),
            ended: false,
            records_closed: false,
            pinned: 0,
        }
    }

    /// Accepts and submits each item of `requests`, in order. The session
    /// channel has checked the message already. A fault stops at its item; the
    /// items before it stay submitted. Once the records are closed, the items
    /// are dropped: the session already had its fault.
    pub(crate) fn requests(&mut self, requests: Requests) -> Result<(), SessionFault> {
        if self.records_closed {
            return Ok(());
        }
        for item in requests.items {
            let operation = item.operation;
            // Checked before the record. IDs arrive in increasing order, so an
            // ID at or below the last one repeats an earlier item, whether
            // that item is live, finished or was refused.
            if operation.get() <= self.last_operation {
                return Err(SessionFault::OperationOrder {
                    operation,
                    last: IpcOperationId::new(self.last_operation),
                });
            }
            self.last_operation = operation.get();
            tracing::trace!(
                ipc_session = self.session.get(),
                operation = operation.get(),
                "IPC request received"
            );
            let kind = item.kind();
            let accepted = self
                .peer
                .accept(item.assignment(self.session), kind)
                .map_err(SessionFault::Record)?;
            let submitted = match submission(&self.namespace, self.limits, &item.key, item.request)
            {
                Submission::Put {
                    request,
                    kind,
                    device,
                } => self.port.put(operation, request, kind, device),
                Submission::Get { request, device } => self.port.get(operation, request, device),
                Submission::SizeQuery(object) => self.port.size_query(operation, object),
                Submission::Clear(object) => self.port.clear(operation, object),
                Submission::Refuse(terminal) => {
                    self.complete_without_buffer(operation, accepted, terminal)?;
                    continue;
                }
            };
            match submitted.map_err(refusal) {
                Ok(()) => self.insert(operation, accepted),
                Err(Some(terminal)) => {
                    self.complete_without_buffer(operation, accepted, terminal)?;
                }
                // The orchestrator holds this ID already. The record stays
                // unfinished: the session ends.
                Err(None) => {
                    drop(accepted);
                    return Err(SessionFault::DuplicateOperation(operation));
                }
            }
        }
        Ok(())
    }

    /// Applies the orchestrator's reply for `operation`. A reply for an
    /// operation the core does not hold is moot and ignored, except that a
    /// buffer offered for it is returned as never copied, so that its staging
    /// is released.
    ///
    /// Panics on a reply the operation's phase does not allow.
    pub(crate) fn reply(
        &mut self,
        operation: IpcOperationId,
        reply: ConnectorReply,
    ) -> Result<(), SessionFault> {
        let Some(entry) = self.operations.remove(&operation) else {
            if matches!(
                reply,
                ConnectorReply::ToStore(_) | ConnectorReply::FromStore(_)
            ) {
                tracing::warn!(
                    ipc_session = self.session.get(),
                    operation = operation.get(),
                    "the orchestrator offered a buffer for an operation the session does not hold",
                );
                self.port.copy_done(operation, CopyOutcome::NotStarted);
            }
            return Ok(());
        };
        match reply {
            ConnectorReply::ToStore(buffer) => {
                self.publish(operation, entry, buffer, BufferDirection::ToStore)
            }
            ConnectorReply::FromStore(buffer) => {
                self.publish(operation, entry, buffer, BufferDirection::FromStore)
            }
            ConnectorReply::Completed(outcome) => self.finish(operation, entry, outcome),
        }
    }

    /// Takes up to `READY_BUDGET` ready records and passes each ended copy to
    /// the orchestrator. A record of an operation that is not copying is
    /// ignored. On `Taken::More`, call again before waiting on
    /// `notification_fd`.
    ///
    /// Every fault closes the records, as `close_records` does. Once they are
    /// closed, returns `Taken::Drained(0)` without a record call; do not wait
    /// on `notification_fd` then.
    pub(crate) fn drain_ready(&mut self) -> Result<Taken, SessionFault> {
        if self.records_closed {
            return Ok(Taken::Drained(0));
        }
        let taken = match self.peer.take_ready(&mut self.ready, READY_BUDGET) {
            Ok(taken) => taken,
            // Nothing was claimed and the role stays open: take again.
            Err(CompletionError::Io(rustix::io::Errno::INTR)) => return Ok(Taken::More(0)),
            // Any other error also closes the role in `PeerRecords`.
            Err(error) => {
                self.records_closed = true;
                return Err(SessionFault::Poll(error));
            }
        };
        let mut ready = std::mem::take(&mut self.ready);
        let polled = ready.drain(..).try_for_each(|index| self.poll_copy(index));
        self.ready = ready;
        polled.map(|()| taken)
    }

    pub(crate) fn notification_fd(&self) -> BorrowedFd<'_> {
        self.peer.notification_fd()
    }

    /// Applies the connector's Detach: closes the session if no operation
    /// remains, else a fault.
    pub(crate) fn detach(&mut self) -> Result<(), SessionFault> {
        if !self.operations.is_empty() {
            return Err(SessionFault::DetachWithWork(self.operations.len()));
        }
        self.end();
        Ok(())
    }

    /// The socket ended, or the session had a fault: closes the session.
    /// Later buffers are withheld; published buffers stay pinned.
    pub(crate) fn socket_ended(&mut self) {
        self.end();
    }

    /// Stops all record access after a fault: a later buffer is withheld, a
    /// `Completed` reply only forgets its operation, and pinned buffers wait
    /// for `connector_gone`. `drain_ready` does this itself on a fault.
    pub(crate) fn close_records(&mut self) {
        self.records_closed = true;
    }

    /// Whether the records are closed: the core makes no record call, and
    /// waiting on `notification_fd` is pointless.
    pub(crate) fn records_are_closed(&self) -> bool {
        self.records_closed
    }

    /// The connector exited: no published buffer is accessed any more. Tells
    /// the orchestrator for each pinned buffer.
    pub(crate) fn connector_gone(&mut self) {
        for (&operation, entry) in &mut self.operations {
            if entry.phase.is_pinned() {
                entry.phase = Phase::Abandoned;
                self.port.copy_done(operation, CopyOutcome::ConnectorExited);
            }
        }
        self.pinned = 0;
    }

    /// Whether a published buffer is pinned: the connector may still access
    /// it.
    pub(crate) fn has_pinned(&self) -> bool {
        debug_assert_eq!(
            self.pinned,
            self.operations
                .values()
                .filter(|entry| entry.phase.is_pinned())
                .count(),
            "the pinned count matches the phases",
        );
        self.pinned > 0
    }

    /// Whether the session was closed with the orchestrator.
    pub(crate) fn has_ended(&self) -> bool {
        self.ended
    }

    /// Whether the session ended and every operation was finished.
    pub(crate) fn is_finished(&self) -> bool {
        self.ended && self.operations.is_empty()
    }

    fn end(&mut self) {
        if !self.ended {
            self.ended = true;
            self.port.close();
        }
    }

    fn insert(&mut self, operation: IpcOperationId, accepted: Accepted) {
        let index = accepted.assignment().index;
        self.records.insert(index, operation);
        let phase = Phase::Accepted(accepted);
        self.operations
            .insert(operation, Operation { index, phase });
    }

    fn publish(
        &mut self,
        operation: IpcOperationId,
        entry: Operation,
        reference: IpcBufferRef,
        direction: BufferDirection,
    ) -> Result<(), SessionFault> {
        let Operation { index, phase } = entry;
        let accepted = match phase {
            Phase::Accepted(accepted) => accepted,
            phase => panic!(
                "the orchestrator offered a buffer for operation {} in phase {phase:?}",
                operation.get()
            ),
        };
        if self.ended || self.records_closed {
            // The connector cannot ask for the buffer any more.
            self.port.copy_done(operation, CopyOutcome::NotStarted);
            let phase = Phase::Withheld(accepted);
            self.operations
                .insert(operation, Operation { index, phase });
            return Ok(());
        }
        let grant = BufferGrant {
            reference,
            direction,
        };
        let (phase, fault) = match self.peer.publish_buffer(accepted, grant) {
            Ok(waiting) => {
                tracing::trace!(
                    ipc_session = self.session.get(),
                    operation = operation.get(),
                    "IPC buffer published"
                );
                (Phase::Copying(waiting), None)
            }
            // The connector can read the grant: the buffer stays pinned.
            Err(PublicationError::After { error, published }) => {
                (Phase::Copying(published), Some(error))
            }
            Err(PublicationError::Before(TransitionError { error, input })) => {
                check_contract(operation, &error);
                // Nothing was published: the connector cannot access the buffer.
                self.port.copy_done(operation, CopyOutcome::NotStarted);
                (Phase::Withheld(input), Some(error))
            }
        };
        if phase.is_pinned() {
            self.pinned += 1;
        }
        self.operations
            .insert(operation, Operation { index, phase });
        fault.map_or(Ok(()), |error| Err(SessionFault::Record(error)))
    }

    /// Ends `entry`'s record with the orchestrator's last reply.
    fn finish(
        &mut self,
        operation: IpcOperationId,
        entry: Operation,
        outcome: Outcome,
    ) -> Result<(), SessionFault> {
        self.records.remove(&entry.index);
        // Closed records and an abandoned operation publish nothing.
        let publishes = !self.records_closed && !matches!(entry.phase, Phase::Abandoned);
        self.finish_record(operation, entry.phase, outcome)?;
        if publishes {
            tracing::trace!(
                ipc_session = self.session.get(),
                operation = operation.get(),
                "IPC terminal published"
            );
        }
        Ok(())
    }

    /// Publishes the terminal of `operation`'s record, in `phase`.
    fn finish_record(
        &mut self,
        operation: IpcOperationId,
        phase: Phase,
        outcome: Outcome,
    ) -> Result<(), SessionFault> {
        match phase {
            Phase::Copying(_) | Phase::Quarantined(_) => panic!(
                "the orchestrator completed operation {} with {outcome:?} \
                 while the connector may still copy",
                operation.get()
            ),
            // The records are closed: the operation is only forgotten.
            _ if self.records_closed => Ok(()),
            Phase::Accepted(accepted) | Phase::Withheld(accepted) => {
                self.complete_without_buffer(operation, accepted, early(outcome))
            }
            Phase::Copied(CopyPoll::Succeeded(copied)) => self
                .peer
                .complete(copied, store(outcome))
                .map_err(|error| terminal_fault(operation, error)),
            // The connector's copy outcome stands, whatever the outcome.
            Phase::Copied(CopyPoll::NotSucceeded(copied)) => self
                .peer
                .release(copied)
                .map_err(|error| terminal_fault(operation, error)),
            Phase::Abandoned => Ok(()),
            Phase::Copied(CopyPoll::Waiting(_)) => unreachable!("Copied holds an ended copy"),
        }
    }

    fn complete_without_buffer(
        &mut self,
        operation: IpcOperationId,
        accepted: Accepted,
        terminal: EarlyTerminal,
    ) -> Result<(), SessionFault> {
        self.peer
            .complete_without_buffer(accepted, terminal)
            .map_err(|error| terminal_fault(operation, error))
    }

    /// Polls the copy of the operation that holds record `index`, if it is
    /// copying, and reports an ended copy to the orchestrator.
    fn poll_copy(&mut self, index: RecordIndex) -> Result<(), SessionFault> {
        let Some(&operation) = self.records.get(&index) else {
            return Ok(());
        };
        let entry = self
            .operations
            .get_mut(&operation)
            .expect("every held record names a live operation");
        let waiting = match std::mem::replace(&mut entry.phase, Phase::Abandoned) {
            Phase::Copying(waiting) => waiting,
            other => {
                entry.phase = other;
                return Ok(());
            }
        };
        let polled = self.peer.poll_copy(waiting);
        if let Ok(CopyPoll::Succeeded(_) | CopyPoll::NotSucceeded(_)) = &polled {
            tracing::trace!(
                ipc_session = self.session.get(),
                operation = operation.get(),
                succeeded = matches!(polled, Ok(CopyPoll::Succeeded(_))),
                "IPC copy done"
            );
        }
        let (phase, fault) = match polled {
            Ok(CopyPoll::Waiting(waiting)) => (Phase::Copying(waiting), None),
            Ok(CopyPoll::Succeeded(copied)) => {
                self.port.copy_done(operation, CopyOutcome::Success);
                (Phase::Copied(CopyPoll::Succeeded(copied)), None)
            }
            Ok(CopyPoll::NotSucceeded(copied)) => {
                self.port
                    .copy_done(operation, copy_outcome(copied.outcome()));
                (Phase::Copied(CopyPoll::NotSucceeded(copied)), None)
            }
            Err(PollError::Local(TransitionError { error, input })) => {
                (Phase::Copying(input), Some(error))
            }
            // The violation also closed the role in `PeerRecords`.
            Err(PollError::PeerViolation { error, token }) => {
                (Phase::Quarantined(token), Some(error))
            }
        };
        if !phase.is_pinned() {
            self.pinned -= 1;
        }
        entry.phase = phase;
        let Some(error) = fault else { return Ok(()) };
        self.records_closed = true;
        Err(SessionFault::Poll(error))
    }
}

/// The fault of a terminal that could not be published.
///
/// Panics if the records refused the terminal itself: the orchestrator's
/// outcome does not fit the operation.
fn terminal_fault<I>(operation: IpcOperationId, error: PublicationError<I, ()>) -> SessionFault {
    let error = match error {
        PublicationError::Before(TransitionError { error, .. })
        | PublicationError::After { error, .. } => error,
    };
    check_contract(operation, &error);
    SessionFault::Record(error)
}

/// Panics on a record error caused by what the orchestrator supplied: the
/// buffer, or the terminal its outcome maps to. Any other error comes from the
/// shared record state or the notification, and is a fault.
fn check_contract(operation: IpcOperationId, error: &CompletionError) {
    if matches!(
        error,
        CompletionError::Grant(_)
            | CompletionError::TerminalNotAllowed
            | CompletionError::GetLengthMismatch { .. }
            | CompletionError::Encoding
    ) {
        panic!(
            "the orchestrator's reply for operation {} breaks the record contract: {error}",
            operation.get()
        );
    }
}

#[cfg(test)]
#[path = "core_tests.rs"]
mod tests;
