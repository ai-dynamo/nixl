// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::layout::Direction;
use super::{copy, handles::*, notify, record::*, *};
use nixl_store_types::internal::*;
use std::{
    collections::VecDeque,
    os::fd::{AsFd, BorrowedFd},
    sync::{Arc, atomic::Ordering},
};

/// One serialized connector role, with many independently tracked record tokens.
/// Dropped tokens do not return credit. Workers hold only private copy permits.
/// Every record access takes `&mut self`, so the borrow checker serializes the role.
pub struct ConnectorRecords {
    map: Arc<CompletionMapping>,
    gates: Arc<copy::CopyGates>,
    pending: VecDeque<u32>,
    active: Vec<Option<Active>>,
    last_operation: u64,
    admission_closed: bool,
    closed: bool,
    cleanup: bool,
}
impl ConnectorRecords {
    pub(super) fn new(map: Arc<CompletionMapping>) -> Self {
        let n = map.capacity() as usize;
        Self {
            map,
            gates: copy::CopyGates::new(n),
            pending: VecDeque::with_capacity(n),
            active: vec![None; n],
            last_operation: 0,
            admission_closed: false,
            closed: false,
            cleanup: false,
        }
    }
    /// Permanently stop new work and allow direct cleanup of tracked tokens.
    ///
    /// Use this only for failure teardown of the whole attachment. The caller
    /// stops admission and closes the socket first, preserves valid Completed
    /// results, and selects failure for remaining operations. Do not drive them
    /// to normal completion or wait for new grants or peer terminal results.
    ///
    /// Polls, ended-copy reports and retirement still check the token's mapping,
    /// assignment, phase and acquired shared state. A corrupt token remains
    /// quarantined; other tracked tokens remain available only for cleanup.
    /// Bitmap reads, prepare, dispatch and queue_copy stay disabled.
    ///
    /// This does not exclude already queued copies. Use each CopyCancel gate
    /// separately, and wait for every started copy's actual ended-access report.
    /// Old copy reports can still write shared state. Retiring a valid completed
    /// record only clears local tracking. A successful old copy report does not
    /// replace an operation failure selected by the caller.
    /// Cleanup never authorizes reuse of the failed attachment.
    pub fn begin_cleanup(&mut self) {
        self.closed = true;
        self.cleanup = true;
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
    ///
    /// A connector wakeup loop:
    /// ```no_run
    /// use nixl_store_ipc::completion::*;
    /// use std::os::fd::BorrowedFd;
    /// fn serve(
    ///     c: &mut ConnectorRecords,
    ///     waiting: &mut Outstanding<ConnectorWaiting>,
    ///     wait_readable: impl Fn(BorrowedFd<'_>),
    /// ) -> Result<(), CompletionError> {
    ///     let (mut ready, mut now) = (Vec::new(), Vec::new());
    ///     let mut sleep = !c.has_pending_ready();
    ///     loop {
    ///         if sleep {
    ///             wait_readable(c.notification_fd());
    ///         }
    ///         sleep = matches!(c.take_ready(&mut ready, 64)?, Taken::Drained(_));
    ///         now.extend(ready.drain(..).filter_map(|index| waiting.take(index)));
    ///         while let Some(token) = now.pop() {
    ///             match c.poll(token) {
    ///                 // park returns the token if its wakeup came first: poll again.
    ///                 Ok(ConnectorPoll::Waiting(token)) => {
    ///                     now.extend(waiting.park(token).expect("one token per index"))
    ///                 }
    ///                 Ok(ConnectorPoll::Ready(_ready)) => { /* queue_copy, park CopyDone */ }
    ///                 Ok(ConnectorPoll::Completed(end)) => c.retire(end).expect("retire"),
    ///                 Err(_) => return Ok(()), // start attachment teardown
    ///             }
    ///         }
    ///     }
    /// }
    /// ```
    pub fn take_ready(
        &mut self,
        ready: &mut Vec<RecordIndex>,
        budget: usize,
    ) -> Result<Taken, CompletionError> {
        if self.closed {
            return Err(CompletionError::AttachmentClosed);
        }
        self.map
            .take(Direction::ToConnector, &mut self.pending, ready, budget)
            .inspect_err(|error| self.closed |= notify::closes_reader(error))
    }
    pub fn has_pending_ready(&self) -> bool {
        !self.pending.is_empty()
    }
    pub fn notification_fd(&self) -> BorrowedFd<'_> {
        self.map.events[Direction::ToConnector].as_fd()
    }
    fn validate(&self, core: &Core, phase: LocalPhase) -> Result<usize, CompletionError> {
        validate(&self.map, &self.active, self.closed, core, phase)
    }
    fn validate_tracked(&self, core: &Core, phase: LocalPhase) -> Result<usize, CompletionError> {
        validate(
            &self.map,
            &self.active,
            self.closed && !self.cleanup,
            core,
            phase,
        )
    }
    /// Reserve locally and mint the next operation ID; the request carries
    /// `assignment()`. Dispatch must publish Assigned before the first socket send.
    /// `PeerOutOfTurn` means the peer wrote a record the connector owns; it
    /// closes the role, and the caller must start attachment teardown.
    pub fn prepare(
        &mut self,
        index: RecordIndex,
        kind: CompletionKind,
    ) -> Result<Prepared, CompletionError> {
        if self.closed {
            return Err(CompletionError::AttachmentClosed);
        }
        if self.admission_closed {
            return Err(CompletionError::Exhausted);
        }
        let r = self.map.record(index)?;
        let i = index.get() as usize;
        if self.active[i].is_some() {
            return Err(CompletionError::RecordInUse);
        }
        if self.last_operation >= Assignment::MAX_OPERATION {
            self.admission_closed = true;
            return Err(CompletionError::Exhausted);
        }
        let operation = self.last_operation + 1;
        // No local token holds this index, and the connector's own last write
        // before retire left it Completed. Any other word came from the peer.
        if !free_state(r.state.load(Ordering::Acquire), operation) {
            self.closed = true;
            return Err(CompletionError::PeerOutOfTurn);
        }
        let assignment = Assignment {
            session: self.map.session,
            operation: IpcOperationId::new(operation),
            index,
        };
        let cancel = is_copy(kind).then(|| copy::arm(&self.gates, assignment));
        // SAFETY: initial storage or quiescent retirement; the new identity is
        // not published yet, and NSClient reads the outcome only after CopyDone.
        unsafe {
            r.copy.get().write([0; 8]);
        }
        self.last_operation = operation;
        self.active[i] = Some(Active {
            assignment,
            kind,
            phase: LocalPhase::Prepared,
        });
        Ok(Prepared {
            core: Box::new(Core {
                map: Arc::clone(&self.map),
                assignment,
                kind,
            }),
            cancel,
        })
    }
    /// Return an unpublished reservation. Counters are never rolled back.
    pub fn abandon(&mut self, input: Prepared) -> Result<(), TransitionError<Prepared>> {
        let (input, i) = checked(input, |input| {
            self.validate(&input.core, LocalPhase::Prepared)
        })?;
        self.active[i] = None;
        drop(input);
        Ok(())
    }
    /// Pass the turn to NSClient, then send the identity through the socket.
    /// Failed or partial sends cannot be abandoned after this step.
    /// `PeerOutOfTurn` means the peer wrote this unpublished record; it closes
    /// the role, and the caller must start attachment teardown.
    pub fn dispatch(
        &mut self,
        input: Prepared,
    ) -> Result<(Assigned, Option<CopyCancel>), TransitionError<Prepared>> {
        let (input, i) = checked(input, |input| {
            let i = self.validate(&input.core, LocalPhase::Prepared)?;
            let r = self.map.record(input.core.assignment.index)?;
            // Prepared is unpublished: only the peer can have changed the word.
            if !free_state(
                r.state.load(Ordering::Acquire),
                input.core.assignment.operation.get(),
            ) {
                return Err(CompletionError::PeerOutOfTurn);
            }
            Ok(i)
        })
        .inspect_err(|e| {
            if matches!(e.error, CompletionError::PeerOutOfTurn) {
                self.closed = true;
            }
        })?;
        let r = self
            .map
            .record(input.core.assignment.index)
            .expect("validated index");
        self.active[i].as_mut().unwrap().phase = LocalPhase::Assigned;
        r.state
            .store(word(input.core.assignment, ASSIGNED), Ordering::Release);
        Ok((Assigned { core: input.core }, input.cancel))
    }
    /// Polls either waiting token; use it with an `Outstanding<ConnectorWaiting>`.
    pub fn poll(
        &mut self,
        input: ConnectorWaiting,
    ) -> Result<ConnectorPoll, PollError<ConnectorWaiting>> {
        Ok(match input {
            ConnectorWaiting::Assigned(input) => {
                match self.poll_assigned(input).map_err(|e| e.map(Into::into))? {
                    AssignedPoll::Waiting(input) => ConnectorPoll::Waiting(input.into()),
                    AssignedPoll::Ready(ready) => ConnectorPoll::Ready(ready),
                    AssignedPoll::Completed(end) => ConnectorPoll::Completed(end),
                }
            }
            ConnectorWaiting::CopyDone(input) => {
                match self.poll_done(input).map_err(|e| e.map(Into::into))? {
                    DonePoll::Waiting(input) => ConnectorPoll::Waiting(input.into()),
                    DonePoll::Completed(end) => ConnectorPoll::Completed(end),
                }
            }
        })
    }
    /// Local misuse returns the token. Any fault in peer-published state closes
    /// this role and quarantines the token; see PollError.
    pub fn poll_assigned(&mut self, input: Assigned) -> Result<AssignedPoll, PollError<Assigned>> {
        let (input, i) = checked(input, |input| {
            self.validate_tracked(&input.core, LocalPhase::Assigned)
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
            Ok(match phase {
                ASSIGNED => AssignedPoll::Waiting(input),
                BUFFER_READY if is_copy(input.core.kind) => {
                    // SAFETY: acquired matching BufferReady. Grant stays immutable
                    // until explicit retirement. Copy bytes before validating them.
                    let buffer = unsafe { *r.buffer.get() };
                    self.active[i].as_mut().unwrap().phase = LocalPhase::Ready;
                    AssignedPoll::Ready(Ready {
                        core: input.core,
                        buffer,
                    })
                }
                COMPLETED => match Self::terminal(r, &input.core, None) {
                    Ok(result) => {
                        self.active[i].as_mut().unwrap().phase = LocalPhase::Completed;
                        AssignedPoll::Completed(Completed {
                            core: input.core,
                            result,
                        })
                    }
                    Err(error) => return Err((error, input)),
                },
                _ => return Err((CompletionError::Transition, input)),
            })
        })
    }
    /// Validate before queueing. The caller also retains the data mapping and
    /// buffer holds, and waits for local region readiness before starting work.
    pub fn queue_copy(
        &mut self,
        input: Ready,
        region: IpcRegionInfo,
        application_capacity: u64,
    ) -> Result<(CopyPending, CopyWork), TransitionError<Ready>> {
        let (input, (i, grant, work)) = checked(input, |input| {
            let i = self.validate(&input.core, LocalPhase::Ready)?;
            require(
                self.map.record(input.core.assignment.index)?,
                input.core.assignment,
                BUFFER_READY,
            )?;
            let grant = input.grant()?;
            grant.validate(input.core.kind, region)?;
            if grant.reference.length() > application_capacity {
                return Err(CompletionError::ApplicationBufferTooSmall {
                    required: grant.reference.length(),
                    available: application_capacity,
                });
            }
            // Ready exists only for copy kinds (poll_assigned).
            Ok((i, grant, copy::work(&self.gates, input.core.assignment)))
        })
        .inspect_err(|e| {
            // The caller then ends the copy NotStarted, which the application
            // cannot tell from a cancellation. Keep NSClient's fault visible.
            if matches!(
                e.error,
                CompletionError::Encoding
                    | CompletionError::Grant(_)
                    | CompletionError::ApplicationBufferTooSmall { .. }
            ) {
                tracing::warn!(
                    assignment = ?e.input.core.assignment,
                    error = %e.error,
                    "rejected the buffer grant published by NSClient; the copy will not start",
                );
            }
        })?;
        self.active[i].as_mut().unwrap().phase = LocalPhase::CopyPending;
        Ok((
            CopyPending {
                core: input.core,
                grant,
            },
            work,
        ))
    }
    /// Return a safely correlated turn without accessing an invalid or unused grant.
    pub fn finish_unstarted(
        &mut self,
        input: Ready,
        report: CopyReport,
    ) -> Result<CopyDone, PublicationError<(Ready, CopyReport), CopyDone>> {
        let ((input, report), i) = checked((input, report), |(input, report)| {
            let i = self.validate_tracked(&input.core, LocalPhase::Ready)?;
            require(
                self.map.record(input.core.assignment.index)?,
                input.core.assignment,
                BUFFER_READY,
            )?;
            self.check_report(&input.core, report)?;
            if report.outcome() != CopyOutcome::NotStarted {
                return Err(CompletionError::Transition);
            }
            Ok(i)
        })?;
        let done = self.publish_done(input.core, None, report.outcome(), i);
        self.map
            .notify_published(Direction::ToPeer, done.assignment().index, done)
    }
    pub fn finish_copy(
        &mut self,
        input: CopyPending,
        report: CopyReport,
    ) -> Result<CopyDone, PublicationError<(CopyPending, CopyReport), CopyDone>> {
        let ((input, report), i) = checked((input, report), |(input, report)| {
            let i = self.validate_tracked(&input.core, LocalPhase::CopyPending)?;
            require(
                self.map.record(input.core.assignment.index)?,
                input.core.assignment,
                BUFFER_READY,
            )?;
            self.check_report(&input.core, report)?;
            Ok(i)
        })?;
        let done = self.publish_done(input.core, Some(input.grant), report.outcome(), i);
        self.map
            .notify_published(Direction::ToPeer, done.assignment().index, done)
    }
    fn check_report(&self, core: &Core, report: &CopyReport) -> Result<(), CompletionError> {
        if is_copy(core.kind) && report.matches(&self.gates, core.assignment) {
            Ok(())
        } else {
            Err(CompletionError::AssignmentMismatch)
        }
    }
    fn publish_done(
        &mut self,
        core: Box<Core>,
        grant: Option<BufferGrant>,
        outcome: CopyOutcome,
        i: usize,
    ) -> CopyDone {
        let r = self
            .map
            .record(core.assignment.index)
            .expect("validated index");
        // SAFETY: serialized owner of BufferReady; matching ended-access proof
        // checked before this write. The peer reads only after CopyDone acquire.
        unsafe {
            r.copy.get().write(encode_copy(outcome));
        }
        self.active[i].as_mut().unwrap().phase = LocalPhase::CopyDone;
        r.state
            .store(word(core.assignment, COPY_DONE), Ordering::Release);
        CopyDone {
            core,
            grant,
            outcome,
        }
    }
    /// Same error contract as poll_assigned.
    pub fn poll_done(&mut self, input: CopyDone) -> Result<DonePoll, PollError<CopyDone>> {
        let (input, i) = checked(input, |input| {
            self.validate_tracked(&input.core, LocalPhase::CopyDone)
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
            Ok(match phase {
                COPY_DONE => DonePoll::Waiting(input),
                COMPLETED => {
                    let copy = Some((input.outcome, input.grant));
                    match Self::terminal(r, &input.core, copy) {
                        Ok(result) => {
                            self.active[i].as_mut().unwrap().phase = LocalPhase::Completed;
                            DonePoll::Completed(Completed {
                                core: input.core,
                                result,
                            })
                        }
                        Err(error) => return Err((error, input)),
                    }
                }
                _ => return Err((CompletionError::Transition, input)),
            })
        })
    }
    fn terminal(
        r: &SharedRecord,
        core: &Core,
        copy: Option<(CopyOutcome, Option<BufferGrant>)>,
    ) -> Result<CompletionResult, CompletionError> {
        // SAFETY: caller acquired matching Completed; peer ended all record access.
        let (kind, peer) = decode_peer_terminal(unsafe { *r.terminal.get() })?;
        if kind != core.kind {
            return Err(CompletionError::Encoding);
        }
        // Only the connector knows what its copy did; it enforces the rule even
        // if NSClient skipped its own check. Any error here is a peer violation.
        let (outcome, grant) = copy.unzip();
        let result = combine_terminal(core.kind, outcome, peer)
            .map_err(|_| CompletionError::TerminalNotAllowed)?;
        if result.status == CompletionStatus::Success && core.kind == CompletionKind::Get {
            check_get_length(result, grant.flatten().ok_or(CompletionError::Transition)?)?;
        }
        Ok(result)
    }
    pub fn retire(&mut self, input: Completed) -> Result<(), TransitionError<Completed>> {
        let (_input, i) = checked(input, |input| {
            let i = self.validate_tracked(&input.core, LocalPhase::Completed)?;
            require(
                self.map.record(input.core.assignment.index)?,
                input.core.assignment,
                COMPLETED,
            )?;
            Ok(i)
        })?;
        // NSClient ended access before Completed. No borrowed record data or
        // old worker can remain; local report and result are owned snapshots.
        self.active[i] = None;
        Ok(())
    }
}
fn is_copy(kind: CompletionKind) -> bool {
    matches!(
        kind,
        CompletionKind::Put | CompletionKind::Upsert | CompletionKind::Get
    )
}
fn free_state(value: u64, new_operation: u64) -> bool {
    value == 0 || (value & 7 == COMPLETED && value >> 3 > 0 && value >> 3 < new_operation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::completion::layout::Layout;
    use std::os::fd::AsFd;

    /// Maps one attachment file once per role, as the two endpoints would.
    fn roles(capacity: u32) -> (ConnectorRecords, PeerRecords) {
        // SAFETY: each test serializes each role or is the sole wire-fixture writer.
        unsafe {
            let p = CompletionMapping::create(IpcSessionId::new(1), capacity).unwrap();
            let fd = rustix::io::dup(p.mapping().as_fd()).unwrap();
            let events = p
                .mapping()
                .eventfds()
                .map(|fd| rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap());
            let c = CompletionMapping::map_received(fd, events, IpcSessionId::new(1), capacity)
                .unwrap();
            (c, p)
        }
    }
    fn complete_clear(c: &mut ConnectorRecords, p: &mut PeerRecords, prepared: Prepared) {
        let (assigned, _) = c.dispatch(prepared).unwrap();
        let accepted = p
            .accept(assigned.assignment(), CompletionKind::Clear)
            .unwrap();
        p.complete_without_buffer(accepted, EarlyTerminal::Success(CompletionMetadata::None))
            .unwrap();
        let end = match c.poll_assigned(assigned).unwrap() {
            AssignedPoll::Completed(end) => end,
            other => panic!("{other:?}"),
        };
        c.retire(end).unwrap();
    }

    #[test]
    fn cleanup_preserves_unhinted_results_after_record_or_bitmap_faults() {
        for bitmap_fault in [false, true] {
            let (mut c, mut p) = roles(4);
            let mut assigned = (0..3)
                .map(|index| {
                    let prepared = c
                        .prepare(RecordIndex::new(index), CompletionKind::Clear)
                        .unwrap();
                    c.dispatch(prepared).unwrap().0
                })
                .collect::<Vec<_>>();
            let unsent = c
                .prepare(RecordIndex::new(3), CompletionKind::Clear)
                .unwrap();
            let good = assigned.remove(0);
            let accepted = p.accept(good.assignment(), CompletionKind::Clear).unwrap();
            p.complete_without_buffer(accepted, EarlyTerminal::Success(CompletionMetadata::None))
                .unwrap();
            // Consume the hint without inspecting the terminal: cleanup must scan tokens.
            let _ = c.take_ready(&mut Vec::new(), 4).unwrap();
            let bad = assigned.remove(0);
            let other_bad = assigned.remove(0);
            for identity in [bad.assignment(), other_bad.assignment()] {
                c.map
                    .record(identity.index)
                    .unwrap()
                    .state
                    .store(word(identity, 7), Ordering::Release);
            }
            if bitmap_fault {
                let area = c.map.layout.areas[Direction::ToConnector];
                // SAFETY: aligned bitmap words in the fixture's mapped layout;
                // no concurrent accesses. Bit 4 lies outside this four-record table.
                unsafe {
                    let base = c.map.memory.as_ptr();
                    (&*base
                        .add(area.records)
                        .cast::<std::sync::atomic::AtomicU64>())
                        .store(1 << 4, Ordering::Release);
                    (&*base
                        .add(area.summary)
                        .cast::<std::sync::atomic::AtomicU64>())
                        .store(1, Ordering::Release);
                }
                assert!(matches!(
                    c.take_ready(&mut Vec::new(), 4),
                    Err(CompletionError::Encoding)
                ));
                drop(bad);
            } else {
                assert!(matches!(
                    c.poll_assigned(bad),
                    Err(PollError::PeerViolation { .. })
                ));
            }
            c.begin_cleanup();
            assert!(matches!(
                c.poll_assigned(other_bad),
                Err(PollError::PeerViolation { .. })
            ));
            let AssignedPoll::Completed(end) = c.poll_assigned(good).unwrap() else {
                panic!("valid terminal was hidden by another record's fault");
            };
            assert_eq!(end.result().status, CompletionStatus::Success);
            c.retire(end).unwrap();
            assert!(matches!(
                c.prepare(RecordIndex::new(0), CompletionKind::Clear),
                Err(CompletionError::AttachmentClosed)
            ));
            assert!(matches!(
                c.dispatch(unsent).unwrap_err().error,
                CompletionError::AttachmentClosed
            ));
            assert!(matches!(
                c.take_ready(&mut Vec::new(), 4),
                Err(CompletionError::AttachmentClosed)
            ));
        }
    }

    #[test]
    fn cleanup_reports_ended_and_excluded_copies_without_starting_new_work() {
        let (mut c, mut p) = roles(5);
        let region = IpcRegionInfo::new(
            RegionId::new(1),
            IpcRegionKind::Local,
            100,
            PoolEpoch::new(1),
        );
        let grant = BufferGrant {
            reference: IpcBufferRef::new(RegionId::new(1), 0, 7, PoolEpoch::new(1)),
            direction: BufferDirection::FromStore,
        };
        let mut copies = Vec::new();
        for index in 0..3 {
            let prepared = c
                .prepare(RecordIndex::new(index), CompletionKind::Get)
                .unwrap();
            let (a, cancel) = c.dispatch(prepared).unwrap();
            let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
            let waiting = p.publish_buffer(accepted, grant).unwrap();
            let AssignedPoll::Ready(ready) = c.poll_assigned(a).unwrap() else {
                panic!("grant");
            };
            copies.push((ready, cancel.unwrap(), waiting));
        }
        let (ready0, cancel0, peer0) = copies.remove(0);
        let (pending0, work0) = c.queue_copy(ready0, region, 7).unwrap();
        let started = work0.try_start().unwrap();
        let (ready1, cancel1, peer1) = copies.remove(0);
        let (pending1, work1) = c.queue_copy(ready1, region, 7).unwrap();
        let (ready2, cancel2, peer2) = copies.remove(0);
        let unsent = c
            .prepare(RecordIndex::new(3), CompletionKind::Clear)
            .unwrap();
        let bad = c
            .prepare(RecordIndex::new(4), CompletionKind::Clear)
            .unwrap();
        let (bad, _) = c.dispatch(bad).unwrap();
        c.map
            .record(bad.assignment().index)
            .unwrap()
            .state
            .store(word(bad.assignment(), 7), Ordering::Release);
        assert!(matches!(
            c.poll_assigned(bad),
            Err(PollError::PeerViolation { .. })
        ));
        c.begin_cleanup();
        assert!(matches!(cancel0.exclude(), Err(ExcludeError::Started)));
        let report1 = cancel1.exclude().unwrap();
        assert!(work1.try_start().is_none());
        // A report for another assignment must still be rejected, even in cleanup.
        let PublicationError::Before(error) = c.finish_copy(pending0, report1).unwrap_err() else {
            panic!("not published");
        };
        assert!(matches!(error.error, CompletionError::AssignmentMismatch));
        let (pending0, report1) = error.input;
        // SAFETY: this role-level test performs no data accesses; start has ended.
        let report0 = unsafe { started.finish(Ok(())) };
        let done0 = c.finish_copy(pending0, report0).unwrap();
        let done1 = c.finish_copy(pending1, report1).unwrap();
        let error = c.queue_copy(ready2, region, 7).unwrap_err();
        assert!(matches!(error.error, CompletionError::AttachmentClosed));
        let done2 = c
            .finish_unstarted(error.input, cancel2.exclude().unwrap())
            .unwrap();
        let CopyPoll::Succeeded(success) = p.poll_copy(peer0).unwrap() else {
            panic!("actual success");
        };
        p.complete(
            success,
            StoreTerminal::Success(CompletionMetadata::Length(7)),
        )
        .unwrap();
        for peer in [peer1, peer2] {
            let CopyPoll::NotSucceeded(excluded) = p.poll_copy(peer).unwrap() else {
                panic!("actual NotStarted");
            };
            p.release(excluded).unwrap();
        }
        for done in [done0, done1, done2] {
            let DonePoll::Completed(end) = c.poll_done(done).unwrap() else {
                panic!("terminal");
            };
            c.retire(end).unwrap();
        }
        assert!(matches!(
            c.dispatch(unsent).unwrap_err().error,
            CompletionError::AttachmentClosed
        ));
        assert!(matches!(
            c.prepare(RecordIndex::new(0), CompletionKind::Get),
            Err(CompletionError::AttachmentClosed)
        ));
    }

    #[test]
    fn counter_exhaustion_never_wraps() {
        let (mut c, mut p) = roles(1);
        c.last_operation = Assignment::MAX_OPERATION - 1;
        let prepared = c
            .prepare(RecordIndex::new(0), CompletionKind::Clear)
            .unwrap();
        let last = prepared.assignment();
        assert_eq!(last.operation.get(), Assignment::MAX_OPERATION);
        complete_clear(&mut c, &mut p, prepared);
        assert!(matches!(
            c.prepare(RecordIndex::new(0), CompletionKind::Clear),
            Err(CompletionError::Exhausted)
        ));
        // An ID above the tag range would alias another state word once shifted.
        for operation in [0, Assignment::MAX_OPERATION + 1] {
            let forged = Assignment {
                operation: IpcOperationId::new(operation),
                ..last
            };
            assert!(matches!(
                p.accept(forged, CompletionKind::Clear),
                Err(CompletionError::AssignmentMismatch)
            ));
        }
    }
    #[test]
    fn exhaustion_closes_admission_for_every_index() {
        let (mut c, mut p) = roles(4);
        let active = c
            .prepare(RecordIndex::new(1), CompletionKind::Clear)
            .unwrap();
        let unsent = c.prepare(RecordIndex::new(2), CompletionKind::Get).unwrap();
        c.last_operation = Assignment::MAX_OPERATION;
        for index in [0, 3] {
            assert!(matches!(
                c.prepare(RecordIndex::new(index), CompletionKind::Clear),
                Err(CompletionError::Exhausted)
            ));
        }
        c.abandon(unsent).unwrap();
        complete_clear(&mut c, &mut p, active);
    }
    #[test]
    fn bitmap_geometry_is_checked_at_word_and_summary_boundaries() {
        for (n, record_words, summary_words, length) in [
            (1, 1, 1, 448),
            (64, 1, 1, 8512),
            (65, 2, 1, 8640),
            (4096, 64, 1, 525504),
            (4097, 65, 2, 525760),
        ] {
            let layout = Layout::new(n).unwrap();
            assert_eq!(
                (layout.record_words, layout.summary_words, layout.length),
                (record_words, summary_words, length)
            );
            for area in layout.areas.0 {
                assert_eq!(area.records % 64, 0);
                assert_eq!(area.summary % 64, 0);
            }
        }
    }
    #[test]
    fn malformed_grants_preserve_the_not_started_path() {
        let good = BufferGrant {
            reference: IpcBufferRef::new(RegionId::new(1), 0, 17, PoolEpoch::new(1)),
            direction: BufferDirection::FromStore,
        };
        for invalid in 0..5 {
            let (mut c, _p) = roles(1);
            let map = Arc::clone(&c.map);
            let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Get).unwrap();
            let (a, cancel) = c.dispatch(prepared).unwrap();
            let identity = a.assignment();
            let mut buffer = encode_buffer(good);
            match invalid {
                0 => buffer[16..24].fill(0),
                1 => {
                    buffer[8..16].fill(255);
                }
                2 => buffer[32] = 1,
                3 => buffer[32] = 255,
                4 => buffer[36] = 1,
                _ => unreachable!(),
            }
            let r = map.record(identity.index).unwrap();
            // SAFETY: this test is the sole NSClient writer, before BufferReady.
            unsafe {
                r.buffer.get().write(buffer);
            }
            r.state
                .store(word(identity, BUFFER_READY), Ordering::Release);
            let ready = match c.poll_assigned(a).unwrap() {
                AssignedPoll::Ready(r) => r,
                other => panic!("{other:?}"),
            };
            let context = IpcRegionInfo::new(
                RegionId::new(1),
                IpcRegionKind::Local,
                100,
                PoolEpoch::new(1),
            );
            let error = c.queue_copy(ready, context, 17).unwrap_err();
            let done = c
                .finish_unstarted(error.input, cancel.unwrap().exclude().unwrap())
                .unwrap();
            assert_eq!(r.state.load(Ordering::Acquire), word(identity, COPY_DONE));
            assert_eq!(
                // SAFETY: the copy outcome was published before COPY_DONE, which was
                // just observed, and this test holds the only writer role.
                decode_copy(unsafe { *r.copy.get() }).unwrap(),
                CopyOutcome::NotStarted
            );
            assert_eq!(done.assignment(), identity);
        }
    }
    #[test]
    fn invalid_published_phases_quarantine_and_close_the_role() {
        for phase in [0, 5, 6, 7] {
            let (mut c, _p) = roles(1);
            let map = Arc::clone(&c.map);
            let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Get).unwrap();
            let (a, _) = c.dispatch(prepared).unwrap();
            let identity = a.assignment();
            // Sole peer-side wire fixture; no concurrent record accesses.
            map.record(identity.index)
                .unwrap()
                .state
                .store(word(identity, phase), Ordering::Release);
            let PollError::PeerViolation { error, token } = c.poll_assigned(a).unwrap_err() else {
                panic!("a published fault must not be retryable");
            };
            assert!(matches!(error, CompletionError::Transition));
            assert_eq!(token.assignment(), identity);
            assert!(matches!(
                c.prepare(RecordIndex::new(0), CompletionKind::Get),
                Err(CompletionError::AttachmentClosed)
            ));
        }
    }
    #[test]
    fn invalid_copy_outcome_quarantines_and_closes_the_peer() {
        let (mut c, mut p) = roles(2);
        let map = Arc::clone(&c.map);
        let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Get).unwrap();
        let (a, _) = c.dispatch(prepared).unwrap();
        let identity = a.assignment();
        let accepted = p.accept(identity, CompletionKind::Get).unwrap();
        let grant = BufferGrant {
            reference: IpcBufferRef::new(RegionId::new(1), 0, 17, PoolEpoch::new(1)),
            direction: BufferDirection::FromStore,
        };
        let waiting = p.publish_buffer(accepted, grant).unwrap();
        let r = map.record(identity.index).unwrap();
        // Sole connector-side wire fixture: an unknown copy code, then CopyDone.
        // SAFETY: the fixture owns the BufferReady turn; no worker exists.
        unsafe {
            r.copy.get().write([9, 0, 0, 0, 0, 0, 0, 0]);
        }
        r.state.store(word(identity, COPY_DONE), Ordering::Release);
        let PollError::PeerViolation { error, token } = p.poll_copy(waiting).unwrap_err() else {
            panic!("a published fault must not be retryable");
        };
        assert!(matches!(error, CompletionError::Encoding));
        assert_eq!(token.assignment(), identity);
        let next = c
            .prepare(RecordIndex::new(1), CompletionKind::Clear)
            .unwrap();
        let (next, _) = c.dispatch(next).unwrap();
        assert!(matches!(
            p.accept(next.assignment(), CompletionKind::Clear),
            Err(CompletionError::AttachmentClosed)
        ));
    }
    #[test]
    fn terminal_contradicting_the_copy_outcome_is_a_peer_violation() {
        // Raw NSClient fixtures: each terminal is valid on the wire, but not
        // after what the connector did.
        let raw = |status| {
            encode_terminal(CompletionResult {
                kind: CompletionKind::Get,
                status,
                metadata: CompletionMetadata::None,
            })
            .unwrap()
        };
        // Early terminal claiming a copy failure.
        let (mut c, _p) = roles(1);
        let map = Arc::clone(&c.map);
        let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Get).unwrap();
        let (a, _) = c.dispatch(prepared).unwrap();
        let identity = a.assignment();
        let r = map.record(identity.index).unwrap();
        // SAFETY: sole NSClient fixture owning the Assigned turn.
        unsafe {
            r.terminal.get().write(raw(CompletionStatus::CopyFailed(
                CopyDetail::CallbackFailed,
            )));
        }
        r.state.store(word(identity, COMPLETED), Ordering::Release);
        let PollError::PeerViolation { error, token } = c.poll_assigned(a).unwrap_err() else {
            panic!("a contradicting terminal must not be retryable");
        };
        assert!(matches!(error, CompletionError::TerminalNotAllowed));
        assert_eq!(token.assignment(), identity);

        // The copy succeeded, but NSClient reports NotStarted.
        let (mut c, mut p) = roles(1);
        let map = Arc::clone(&c.map);
        let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Get).unwrap();
        let (a, _) = c.dispatch(prepared).unwrap();
        let identity = a.assignment();
        let accepted = p.accept(identity, CompletionKind::Get).unwrap();
        let grant = BufferGrant {
            reference: IpcBufferRef::new(RegionId::new(1), 0, 17, PoolEpoch::new(1)),
            direction: BufferDirection::FromStore,
        };
        let waiting = p.publish_buffer(accepted, grant).unwrap();
        let ready = match c.poll_assigned(a).unwrap() {
            AssignedPoll::Ready(ready) => ready,
            other => panic!("{other:?}"),
        };
        let region = IpcRegionInfo::new(
            RegionId::new(1),
            IpcRegionKind::Local,
            17,
            PoolEpoch::new(1),
        );
        let (pending, work) = c.queue_copy(ready, region, 17).unwrap();
        // SAFETY: test has no actual data access.
        let report = unsafe { work.try_start().unwrap().finish(Ok(())) };
        let done = c.finish_copy(pending, report).unwrap();
        let CopyPoll::Succeeded(copied) = p.poll_copy(waiting).unwrap() else {
            panic!("the copy succeeded");
        };
        // The fixture takes over the sole peer writer after acquired CopyDone.
        drop(copied);
        let r = map.record(identity.index).unwrap();
        // SAFETY: sole NSClient terminal write, before its final release.
        unsafe {
            r.terminal.get().write(raw(CompletionStatus::NotStarted));
        }
        r.state.store(word(identity, COMPLETED), Ordering::Release);
        let PollError::PeerViolation { error, .. } = c.poll_done(done).unwrap_err() else {
            panic!("a contradicting terminal must not be retryable");
        };
        assert!(matches!(error, CompletionError::TerminalNotAllowed));
        assert!(matches!(
            c.prepare(RecordIndex::new(0), CompletionKind::Get),
            Err(CompletionError::AttachmentClosed)
        ));
    }
    #[test]
    fn peer_writes_to_an_unpublished_record_close_the_role() {
        // Before prepare: a stray word on a record no token holds.
        let (mut c, _p) = roles(2);
        let stray = Assignment {
            session: IpcSessionId::new(1),
            operation: IpcOperationId::new(1),
            index: RecordIndex::new(0),
        };
        // Sole peer-side wire fixture; no concurrent record accesses.
        c.map
            .record(stray.index)
            .unwrap()
            .state
            .store(word(stray, BUFFER_READY), Ordering::Release);
        assert!(matches!(
            c.prepare(stray.index, CompletionKind::Clear),
            Err(CompletionError::PeerOutOfTurn)
        ));
        assert!(matches!(
            c.prepare(RecordIndex::new(1), CompletionKind::Clear),
            Err(CompletionError::AttachmentClosed)
        ));

        // Between prepare and dispatch: the peer completes an unpublished record.
        let (mut c, _p) = roles(1);
        let prepared = c
            .prepare(RecordIndex::new(0), CompletionKind::Clear)
            .unwrap();
        let identity = prepared.assignment();
        c.map
            .record(identity.index)
            .unwrap()
            .state
            .store(word(identity, COMPLETED), Ordering::Release);
        let error = c.dispatch(prepared).unwrap_err();
        assert!(matches!(error.error, CompletionError::PeerOutOfTurn));
        assert_eq!(error.input.assignment(), identity);
        assert!(matches!(
            c.prepare(RecordIndex::new(0), CompletionKind::Clear),
            Err(CompletionError::AttachmentClosed)
        ));
    }
    #[test]
    fn local_misuse_returns_the_token_and_keeps_the_role_open() {
        let (mut c, _p) = roles(1);
        let (mut wrong, _other) = roles(1);
        let prepared = c
            .prepare(RecordIndex::new(0), CompletionKind::Clear)
            .unwrap();
        let (a, _) = c.dispatch(prepared).unwrap();
        let identity = a.assignment();
        let PollError::Local(error) = wrong.poll_assigned(a).unwrap_err() else {
            panic!("a token from another mapping is local misuse");
        };
        assert!(matches!(error.error, CompletionError::AssignmentMismatch));
        assert_eq!(error.input.assignment(), identity);
        // Neither role closed: the token still polls on its own endpoint.
        assert!(matches!(
            c.poll_assigned(error.input),
            Ok(AssignedPoll::Waiting(_))
        ));
        assert!(
            wrong
                .prepare(RecordIndex::new(0), CompletionKind::Clear)
                .is_ok()
        );
    }
    #[test]
    fn connector_checks_terminal_kind_copy_and_get_length() {
        for fault in 0..3 {
            let (mut c, mut p) = roles(1);
            let map = Arc::clone(&c.map);
            let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Get).unwrap();
            let (a, cancel) = c.dispatch(prepared).unwrap();
            let identity = a.assignment();
            let accepted = p.accept(identity, CompletionKind::Get).unwrap();
            let grant = BufferGrant {
                reference: IpcBufferRef::new(RegionId::new(1), 0, 17, PoolEpoch::new(1)),
                direction: BufferDirection::FromStore,
            };
            let waiting = p.publish_buffer(accepted, grant).unwrap();
            let ready = match c.poll_assigned(a).unwrap() {
                AssignedPoll::Ready(r) => r,
                other => panic!("{other:?}"),
            };
            let done = if fault == 1 {
                c.finish_unstarted(ready, cancel.unwrap().exclude().unwrap())
                    .unwrap()
            } else {
                let (pending, work) = c
                    .queue_copy(
                        ready,
                        IpcRegionInfo::new(
                            RegionId::new(1),
                            IpcRegionKind::Local,
                            17,
                            PoolEpoch::new(1),
                        ),
                        17,
                    )
                    .unwrap();
                // SAFETY: test has no actual data access.
                let report = unsafe { work.try_start().unwrap().finish(Ok(())) };
                c.finish_copy(pending, report).unwrap()
            };
            let peer_copy = match p.poll_copy(waiting).unwrap() {
                done @ (CopyPoll::Succeeded(_) | CopyPoll::NotSucceeded(_)) => done,
                other => panic!("{other:?}"),
            };
            // The fixture takes over the sole peer writer after acquired CopyDone.
            drop(peer_copy);
            let terminal = CompletionResult {
                kind: if fault == 0 {
                    CompletionKind::SizeQuery
                } else {
                    CompletionKind::Get
                },
                status: CompletionStatus::Success,
                metadata: CompletionMetadata::Length(if fault == 2 { 18 } else { 17 }),
            };
            let r = map.record(identity.index).unwrap();
            // SAFETY: sole NSClient terminal write, before its final release.
            unsafe {
                r.terminal.get().write(encode_terminal(terminal).unwrap());
            }
            r.state.store(word(identity, COMPLETED), Ordering::Release);
            let PollError::PeerViolation { token, .. } = c.poll_done(done).unwrap_err() else {
                panic!("a published fault must not be retryable");
            };
            assert_eq!(token.assignment(), identity);
            assert!(matches!(
                c.prepare(identity.index, CompletionKind::Get),
                Err(CompletionError::AttachmentClosed)
            ));
        }
    }
}
