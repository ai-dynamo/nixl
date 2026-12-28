// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::layout::Direction;
use super::{handles::*, notify, record::*, *};
use nixl_store_types::internal::*;
use std::{
    collections::VecDeque,
    os::fd::{AsFd, BorrowedFd},
    sync::{Arc, atomic::Ordering},
};

/// One serialized NSClient role. Completed is its final shared-record access.
/// Every record access takes `&mut self`, so the borrow checker serializes the role.
pub struct PeerRecords {
    map: Arc<CompletionMapping>,
    pending: VecDeque<u32>,
    active: Vec<Option<Active>>,
    closed: bool,
}
impl PeerRecords {
    pub(super) fn new(map: Arc<CompletionMapping>) -> Self {
        let n = map.capacity() as usize;
        Self {
            map,
            pending: VecDeque::with_capacity(n),
            active: vec![None; n],
            closed: false,
        }
    }
    /// The mapping behind this role: its fds and capacity, no record access.
    pub fn mapping(&self) -> &CompletionMapping {
        &self.map
    }
    /// Drain older claims first; otherwise reset wakeups and claim fresh bitmap work.
    /// Appends at most `budget` indices to `ready`. Find each index's waiting
    /// token in an `Outstanding` slab and poll it.
    /// Any error except `Io(EINTR)` closes this role, as a
    /// PollError::PeerViolation does: the bitmap is peer-published, and a failed
    /// claim may already have dropped indices. The caller must start attachment
    /// teardown. EINTR leaves the role open: nothing was claimed, so retry.
    ///
    /// Sleep on `notification_fd()` only after `Taken::Drained`. On
    /// `Taken::More`, call again first: indices claimed past `budget` stay in a
    /// private queue and do not make the eventfd readable, so sleeping would
    /// stall them until an unrelated publication arrives. Before the first
    /// call, `has_pending_ready()` answers the same question.
    /// `ConnectorRecords::take_ready` shows a complete loop.
    pub fn take_ready(
        &mut self,
        ready: &mut Vec<RecordIndex>,
        budget: usize,
    ) -> Result<Taken, CompletionError> {
        if self.closed {
            return Err(CompletionError::AttachmentClosed);
        }
        self.map
            .take(Direction::ToPeer, &mut self.pending, ready, budget)
            .inspect_err(|error| self.closed |= notify::closes_reader(error))
    }
    pub fn has_pending_ready(&self) -> bool {
        !self.pending.is_empty()
    }
    pub fn notification_fd(&self) -> BorrowedFd<'_> {
        self.map.events[Direction::ToPeer].as_fd()
    }
    fn validate(&self, core: &Core, phase: LocalPhase) -> Result<usize, CompletionError> {
        validate(&self.map, &self.active, self.closed, core, phase)
    }
    pub fn accept(
        &mut self,
        assignment: Assignment,
        kind: CompletionKind,
    ) -> Result<Accepted, CompletionError> {
        if self.closed {
            return Err(CompletionError::AttachmentClosed);
        }
        let r = self.map.record(assignment.index)?;
        let i = assignment.index.get() as usize;
        // The state word alone identifies the request: an out-of-range ID could
        // alias another word once shifted, and stale IDs never match it.
        let operation = assignment.operation.get();
        if assignment.session != self.map.session
            || operation == 0
            || operation > Assignment::MAX_OPERATION
        {
            return Err(CompletionError::AssignmentMismatch);
        }
        if self.active[i].is_some() {
            return Err(CompletionError::RecordInUse);
        }
        if r.state.load(Ordering::Acquire) != word(assignment, ASSIGNED) {
            return Err(CompletionError::AssignmentMismatch);
        }
        self.active[i] = Some(Active {
            assignment,
            kind,
            phase: LocalPhase::Accepted,
        });
        Ok(Accepted {
            core: Box::new(Core {
                map: Arc::clone(&self.map),
                assignment,
                kind,
            }),
        })
    }
    pub fn publish_buffer(
        &mut self,
        input: Accepted,
        grant: BufferGrant,
    ) -> Result<WaitingCopy, PublicationError<Accepted, WaitingCopy>> {
        let (input, i) = checked(input, |input| {
            let i = self.validate(&input.core, LocalPhase::Accepted)?;
            require(
                self.map.record(input.core.assignment.index)?,
                input.core.assignment,
                ASSIGNED,
            )?;
            let expected = match input.core.kind {
                CompletionKind::Put | CompletionKind::Upsert => BufferDirection::ToStore,
                CompletionKind::Get => BufferDirection::FromStore,
                _ => return Err(CompletionError::Transition),
            };
            if grant.direction != expected {
                return Err(CompletionError::Grant(BufferGrantError::Direction));
            }
            grant.validate_shape()?;
            Ok(i)
        })?;
        let r = self
            .map
            .record(input.core.assignment.index)
            .expect("validated index");
        // SAFETY: sole owner of Assigned. Grant is written once and stays
        // immutable until connector retirement, including after terminal output.
        unsafe {
            r.buffer.get().write(encode_buffer(grant));
        }
        self.active[i].as_mut().unwrap().phase = LocalPhase::WaitingCopy;
        r.state
            .store(word(input.core.assignment, BUFFER_READY), Ordering::Release);
        self.map.notify_published(
            Direction::ToConnector,
            input.core.assignment.index,
            WaitingCopy {
                core: input.core,
                grant,
            },
        )
    }
    /// End an operation that never reached a copy phase. EarlyTerminal cannot
    /// state a copy result.
    pub fn complete_without_buffer(
        &mut self,
        input: Accepted,
        terminal: EarlyTerminal,
    ) -> Result<(), PublicationError<Accepted, ()>> {
        let (input, (i, bytes)) = checked(input, |input| {
            let i = self.validate(&input.core, LocalPhase::Accepted)?;
            require(
                self.map.record(input.core.assignment.index)?,
                input.core.assignment,
                ASSIGNED,
            )?;
            let peer = PeerTerminal::Result(terminal.result(input.core.kind));
            Ok((i, Self::encode(input.core.kind, None, peer)?))
        })?;
        self.publish_terminal(*input.core, bytes, i)
    }
    /// Local misuse returns the token. Any fault in connector-published state
    /// closes this role and quarantines the token; see PollError.
    pub fn poll_copy(&mut self, input: WaitingCopy) -> Result<CopyPoll, PollError<WaitingCopy>> {
        let (input, i) = checked(input, |input| {
            self.validate(&input.core, LocalPhase::WaitingCopy)
        })
        .map_err(PollError::Local)?;
        observed(&mut self.closed, input, |input| {
            let r = self
                .map
                .record(input.core.assignment.index)
                .expect("validated index");
            let phase = match phase(r, input.core.assignment) {
                Ok(phase) => phase,
                Err(error) => return Err((error, input)),
            };
            let outcome = match phase {
                BUFFER_READY => return Ok(CopyPoll::Waiting(input)),
                // SAFETY: matching CopyDone acquired; outcome is immutable.
                COPY_DONE => match decode_copy(unsafe { *r.copy.get() }) {
                    Ok(outcome) => outcome,
                    Err(error) => return Err((error, input)),
                },
                _ => return Err((CompletionError::Transition, input)),
            };
            self.active[i].as_mut().unwrap().phase = LocalPhase::PeerCopyDone;
            Ok(if outcome == CopyOutcome::Success {
                CopyPoll::Succeeded(CopySucceeded {
                    core: input.core,
                    grant: input.grant,
                })
            } else {
                CopyPoll::NotSucceeded(CopyNotSucceeded {
                    core: input.core,
                    grant: input.grant,
                    outcome,
                })
            })
        })
    }
    /// Report the store side after a successful copy.
    pub fn complete(
        &mut self,
        input: CopySucceeded,
        terminal: StoreTerminal,
    ) -> Result<(), PublicationError<CopySucceeded, ()>> {
        let (input, (i, bytes)) = checked(input, |input| {
            let i = self.after_copy(&input.core)?;
            let result = terminal.result(input.core.kind);
            if result.status == CompletionStatus::Success && result.kind == CompletionKind::Get {
                check_get_length(result, input.grant)?;
            }
            let peer = PeerTerminal::Result(result);
            Ok((
                i,
                Self::encode(input.core.kind, Some(CopyOutcome::Success), peer)?,
            ))
        })?;
        self.publish_terminal(*input.core, bytes, i)
    }
    /// End a failed or unstarted copy. The connector reports its own outcome.
    pub fn release(
        &mut self,
        input: CopyNotSucceeded,
    ) -> Result<(), PublicationError<CopyNotSucceeded, ()>> {
        self.end_not_succeeded(input, PeerTerminal::Released)
    }
    /// End an unstarted copy whose operation was safely aborted. Refused after a
    /// failed copy: Cancelled would hide a partly written GET destination.
    pub fn cancel_unstarted(
        &mut self,
        input: CopyNotSucceeded,
    ) -> Result<(), PublicationError<CopyNotSucceeded, ()>> {
        let cancelled = EarlyTerminal::Cancelled.result(input.core.kind);
        self.end_not_succeeded(input, PeerTerminal::Result(cancelled))
    }
    fn end_not_succeeded(
        &mut self,
        input: CopyNotSucceeded,
        peer: PeerTerminal,
    ) -> Result<(), PublicationError<CopyNotSucceeded, ()>> {
        let (input, (i, bytes)) = checked(input, |input| {
            let i = self.after_copy(&input.core)?;
            Ok((i, Self::encode(input.core.kind, Some(input.outcome), peer)?))
        })?;
        self.publish_terminal(*input.core, bytes, i)
    }
    fn after_copy(&self, core: &Core) -> Result<usize, CompletionError> {
        let i = self.validate(core, LocalPhase::PeerCopyDone)?;
        require(
            self.map.record(core.assignment.index)?,
            core.assignment,
            COPY_DONE,
        )?;
        Ok(i)
    }
    /// Applies the shared terminal rule before publishing, so a faulty NSClient
    /// fails at the source. The connector enforces the same rule independently.
    fn encode(
        kind: CompletionKind,
        copy: Option<CopyOutcome>,
        peer: PeerTerminal,
    ) -> Result<[u8; 64], CompletionError> {
        combine_terminal(kind, copy, peer).map_err(|_| CompletionError::TerminalNotAllowed)?;
        encode_peer_terminal(kind, peer)
    }
    /// Publishes Completed, then notifies the connector. Completed is the final
    /// record access, so a notification failure returns no token.
    fn publish_terminal<I>(
        &mut self,
        core: Core,
        bytes: [u8; 64],
        i: usize,
    ) -> Result<(), PublicationError<I, ()>> {
        let r = self
            .map
            .record(core.assignment.index)
            .expect("validated index");
        // SAFETY: sole current owner; every validation precedes this write.
        // Connector reads only after acquiring the following Completed state.
        unsafe {
            r.terminal.get().write(bytes);
        }
        self.active[i] = None;
        // Final shared access. Any later resource cleanup uses private snapshots.
        r.state
            .store(word(core.assignment, COMPLETED), Ordering::Release);
        self.map
            .notify_published(Direction::ToConnector, core.assignment.index, ())
    }
}
