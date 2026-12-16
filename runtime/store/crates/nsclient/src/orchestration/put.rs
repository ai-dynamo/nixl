// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The PUT and upsert state machine.
//!
//! A PUT asks the Manager where to place the value, publishes a staging buffer
//! to the connector, writes the staged value into the placed slot after the
//! connector's copy, and commits. Each state owns exactly the resources valid
//! in it, and a transition either passes a resource on or releases it.
//!
//! With Local proposals on and a Local slot free, a PUT instead proposes a
//! Local slot with its `StartPut` and publishes that slot to the connector at
//! once, so the copy overlaps the Manager's answer. No terminal reply may
//! precede the copy report; once the copy ends, a failed copy or a closed
//! session reports its terminal result at once while keeping the slot
//! `Proposed` until the Manager answers or its session is lost. An accepted
//! slot is committed without a remote write; a Global
//! placement leaves `Proposed` at once and writes from the Local slot as from
//! staging; a rejection frees the slot. The slot-less Local grant is not
//! supported: it is cancelled. An accepted slot is held until the Manager's
//! answer settles it: bound on `Committed`, freed on `Cancelled`, `Aborted`
//! or `NotFound`, and orphaned when its state at the Manager is unknown.

use std::mem;

use nixl_store_types::internal::{
    AbortPutError, AbortPutRequest, AbortPutResponse, CommitRequest, CommitResponse, IpcBufferRef,
    LocalSlotProposal, ObjectId, Placement, PutIpcRequest, PutRequestKind, RequestSeq,
    SlotBufferRef, SlotRef, StartPutError, StartPutRequest, StartPutResponse, WriteFailed,
    WriteFailureReason,
};
use tracing::{debug, error, trace, warn};

use super::{
    ConnectorReply, CopyOutcome, Event, ManagerRequest, ManagerResponse, OperationPermit,
    OperationRef, Outcome, RemoteTransfer, ResolvedPeer, StagingBuffer, StepContext, TransferPlan,
};
use crate::LocalSlot;

/// The slot the Manager placed the value in, and what its admission fixed.
#[derive(Debug)]
struct Placed {
    buffer: SlotBufferRef,
    /// The version an update replaces; `None` when the key is new.
    base_version: Option<SlotRef>,
    /// The sequence of the `StartPut` that admitted the write.
    request_seq: RequestSeq,
}

/// The buffer the connector copies the value into and the remote write reads
/// it from.
#[derive(Debug)]
enum Source {
    Staging(StagingBuffer),
    /// A Local slot the Manager refused, which serves as the source of the
    /// write to the placed slot.
    Local(LocalSlot),
}

impl Source {
    /// Returns the bytes the connector writes.
    const fn range(&self) -> IpcBufferRef {
        match self {
            Self::Staging(staging) => staging.range(),
            Self::Local(slot) => slot.range(),
        }
    }
}

/// Returns a source nothing can still access: staging is released, a Local
/// slot freed.
fn release_source(ctx: &mut StepContext, source: Source) {
    match source {
        Source::Staging(staging) => ctx.release_staging(staging),
        Source::Local(slot) => ctx.local_slots().release_unpublished(slot),
    }
}

/// Keeps `source` allocated for good. It was the source of a failed NIXL
/// write to the remote slot, and NSClient cannot tell whether NIXL has
/// stopped reading it.
fn quarantine_source(ctx: &StepContext, source: Source) {
    match source {
        Source::Staging(staging) => ctx.staging().quarantine(staging),
        Source::Local(slot) => ctx.local_slots().quarantine(slot),
    }
}

/// Looks up the metadata of the segment `placed` names, querying the
/// Manager when it is not cached.
fn find_peer(ctx: &mut StepContext, placed: &Placed) -> PeerState {
    ctx.find_peer(placed.buffer)
        .map_or(PeerState::Pending, PeerState::Ready)
}

/// Known, pending, or failed metadata of the placed segment.
#[derive(Debug)]
enum PeerState {
    Pending,
    Ready(ResolvedPeer),
    Failed(Outcome),
}

/// What a `StartPutResponse` means for this operation before checking
/// session teardown or Manager loss.
#[derive(Debug)]
enum StartDecision {
    /// Rejected at admission; no Manager reservation or allocation exists.
    Rejected(Outcome),
    /// A slot-less Local grant (`Placement::Local`), which is not supported:
    /// requires a `Reserved` abort of `request_seq`.
    UnsupportedGrant { request_seq: RequestSeq },
    /// Plain `Put` received `Update`: the Manager allocated `placed`, which
    /// must be cancelled as `KeyAlreadyBound`. `accepted` tells whether
    /// `placed` is the proposed Local slot.
    InvalidUpdate { placed: Placed, accepted: bool },
    /// Usable `Placement::Global`.
    Global(Placed),
    /// Usable `Placement::LocalAccepted`.
    LocalAccepted(Placed),
}

/// The connector's copy into a published Local slot.
#[derive(Debug)]
enum CopyState {
    Running,
    Done(CopyOutcome),
}

/// Where a PUT is, with what it holds in that state.
#[derive(Debug)]
enum PutState {
    /// Waits for the `StartPut` answer.
    Admitting,
    /// Proposed `slot` and published it; waits for both the `StartPut`
    /// answer and the connector's copy.
    Proposed {
        slot: LocalSlot,
        answer: Option<StartDecision>,
        copy: CopyState,
    },
    /// Waits in the staging queue.
    AwaitingStaging { placed: Placed },
    /// The source is published; waits for the connector's copy.
    Copying {
        placed: Placed,
        source: Source,
        peer: PeerState,
    },
    /// The copy ended; waits for the peer metadata.
    ResolvingPeer { placed: Placed, source: Source },
    /// Waits for the remote write from the source.
    Writing {
        placed: Placed,
        source: Source,
        peer: ResolvedPeer,
    },
    /// Waits for the transfer engine to cut off the failed endpoint.
    Fencing {
        placed: Placed,
        source: Source,
        reason: WriteFailureReason,
    },
    /// Waits for the `Commit` answer. `slot` is the Local slot the Manager
    /// accepted as the placement, if any.
    Committing {
        placed: Placed,
        slot: Option<LocalSlot>,
    },
    /// Waits for the `AbortPut` answer, holding the accepted Local slot, if
    /// any, until the answer settles it.
    Aborting { slot: Option<LocalSlot> },
    /// Owns nothing and expects nothing.
    Retired,
}

impl PutState {
    /// Returns the name of the state, for logs.
    const fn name(&self) -> &'static str {
        match self {
            Self::Admitting => "Admitting",
            Self::Proposed { .. } => "Proposed",
            Self::AwaitingStaging { .. } => "AwaitingStaging",
            Self::Copying { .. } => "Copying",
            Self::ResolvingPeer { .. } => "ResolvingPeer",
            Self::Writing { .. } => "Writing",
            Self::Fencing { .. } => "Fencing",
            Self::Committing { .. } => "Committing",
            Self::Aborting { .. } => "Aborting",
            Self::Retired => "Retired",
        }
    }
}

/// One PUT or upsert, from admission to retirement.
#[derive(Debug)]
pub struct PutOperation {
    operation: OperationRef,
    object_id: ObjectId,
    value_length: u64,
    kind: PutRequestKind,
    /// Whether the connector has been sent its one `Completed` reply.
    completed: bool,
    /// Whether the session ended, after which a copy report leads to no write.
    closed: bool,
    /// Whether the Manager session was lost, after which nothing more is sent
    /// to the Manager and no answer is awaited.
    manager_lost: bool,
    state: PutState,
    /// The operation's admission slot, returned when the operation is dropped.
    _permit: OperationPermit,
}

impl PutOperation {
    /// Starts a PUT or upsert by asking the Manager to admit and place it.
    ///
    /// `permit` comes from admission. Values above the largest staging slot
    /// return `ValueTooLarge` without contacting the Manager. When a Local
    /// slot can be proposed, the request carries it and the slot is published
    /// to the connector at once.
    pub fn start(
        operation: OperationRef,
        request: &PutIpcRequest,
        kind: PutRequestKind,
        permit: OperationPermit,
        ctx: &mut StepContext,
    ) -> Result<Self, Outcome> {
        // A PUT with no Local slot (the switch is off, or every Local segment
        // is full) uses staging, so a value must fit staging.
        if request.value_length() > ctx.staging().maximum_length() {
            return Err(Outcome::ValueTooLarge);
        }
        let object_id = request.object_id().clone();
        let mut start = match kind {
            PutRequestKind::Put => {
                StartPutRequest::new(object_id.clone(), request.value_length(), None)
            }
            PutRequestKind::Upsert => {
                StartPutRequest::new_upsert(object_id.clone(), request.value_length(), None)
            }
        };
        let slot = ctx.propose_local(request.value_length());
        if let Some(slot) = &slot {
            // `LocalSlots` hands out only NsClient-authority slots at or
            // with a capacity at least as large as the value.
            let proposal = LocalSlotProposal::new(slot.proposal())
                .expect("LocalSlots hands out only valid Local slot proposals");
            start = start
                .with_local_proposal(proposal)
                .expect("a proposed Local slot holds the whole value");
        }
        ctx.send_to_manager(ManagerRequest::StartPut(start));
        let state = match slot {
            Some(slot) => {
                ctx.reply(ConnectorReply::ToStore(slot.range()));
                PutState::Proposed {
                    slot,
                    answer: None,
                    copy: CopyState::Running,
                }
            }
            None => PutState::Admitting,
        };
        Ok(Self {
            operation,
            object_id,
            value_length: request.value_length(),
            kind,
            completed: false,
            closed: false,
            manager_lost: false,
            state,
            _permit: permit,
        })
    }

    /// Releases any Local slot allocated at start when `StartPut` was never
    /// queued and no buffer was published to the connector.
    pub(super) fn cancel_unsent(self, ctx: &mut StepContext) {
        if let PutState::Proposed { slot, .. } = self.state {
            ctx.local_slots().release_unpublished(slot);
        }
    }

    /// Moves the PUT forward by one event.
    ///
    /// An event the current state does not expect is logged and ignored.
    /// Returns whether the operation retired.
    pub fn step(&mut self, event: Event, ctx: &mut StepContext) -> bool {
        let state = mem::replace(&mut self.state, PutState::Retired);
        let from = state.name();
        self.state = self.transition(state, event, ctx);
        trace!(from, to = self.state.name(), "PUT state transition");
        matches!(self.state, PutState::Retired)
    }

    /// Returns the state that `event` leads to from `state`.
    fn transition(&mut self, state: PutState, event: Event, ctx: &mut StepContext) -> PutState {
        let operation = self.operation;
        match (state, event) {
            (
                PutState::Admitting,
                Event::ManagerResponse(request_seq, ManagerResponse::StartPut(response)),
            ) => self.on_start_put_response(ctx, request_seq, response),
            (
                PutState::Proposed {
                    slot,
                    answer: None,
                    copy,
                },
                Event::ManagerResponse(request_seq, ManagerResponse::StartPut(response)),
            ) => self.on_proposal_answer(ctx, slot, copy, request_seq, response),
            (
                PutState::Proposed {
                    slot,
                    answer,
                    copy: CopyState::Running,
                },
                Event::CopyDone(outcome),
            ) => self.settle_proposal(ctx, slot, answer, CopyState::Done(outcome)),
            (PutState::AwaitingStaging { placed }, Event::StagingAvailable) => {
                match ctx.retry_staging() {
                    Some(staging) => self.publish(ctx, placed, Source::Staging(staging)),
                    None => PutState::AwaitingStaging { placed },
                }
            }
            (PutState::AwaitingStaging { placed }, Event::StagingDeadline) => {
                ctx.cancel_staging_wait();
                self.begin_abort(ctx, &placed, Outcome::StagingExhausted, None)
            }
            (
                PutState::Copying {
                    placed,
                    source,
                    peer: PeerState::Pending,
                },
                Event::ManagerResponse(_, ManagerResponse::StableMetadataQuery(response)),
            ) => {
                let answer = ctx.peers().on_answer(
                    placed.buffer.segment_ref(),
                    placed.buffer.pool_epoch(),
                    response,
                );
                PutState::Copying {
                    placed,
                    source,
                    peer: answer.map_or_else(PeerState::Failed, PeerState::Ready),
                }
            }
            (
                PutState::Copying {
                    placed,
                    source,
                    peer,
                },
                Event::CopyDone(outcome),
            ) => self.on_copy_done(ctx, placed, source, peer, outcome),
            (
                PutState::ResolvingPeer { placed, source },
                Event::ManagerResponse(_, ManagerResponse::StableMetadataQuery(response)),
            ) => match ctx.peers().on_answer(
                placed.buffer.segment_ref(),
                placed.buffer.pool_epoch(),
                response,
            ) {
                Ok(peer) => self.start_write(ctx, placed, source, peer),
                Err(failure) => {
                    release_source(ctx, source);
                    self.begin_abort(ctx, &placed, failure, None)
                }
            },
            (
                PutState::Writing {
                    placed,
                    source,
                    peer,
                },
                Event::TransferResult(result),
            ) => {
                match result {
                    Ok(()) if self.manager_lost => {
                        release_source(ctx, source);
                        self.finish(ctx, Outcome::ManagerSessionLost);
                        PutState::Retired
                    }
                    Ok(()) if self.closed => {
                        release_source(ctx, source);
                        self.begin_abort(ctx, &placed, Outcome::Aborted, None)
                    }
                    Ok(()) => {
                        release_source(ctx, source);
                        self.commit(ctx, placed, None)
                    }
                    Err(reason) => {
                        let Ok(write_failure) = WriteFailureReason::try_from(reason) else {
                            // PeerFenced proves no write was posted. The
                            // connector's copy ended before submission.
                            release_source(ctx, source);
                            return self.begin_abort(
                                ctx,
                                &placed,
                                Outcome::TransferFailed(reason),
                                None,
                            );
                        };
                        self.finish(ctx, Outcome::TransferFailed(reason));
                        // Keep the source pinned while blocking new transfers;
                        // fencing cannot prove the abandoned write stopped.
                        ctx.fence(peer);
                        PutState::Fencing {
                            placed,
                            source,
                            reason: write_failure,
                        }
                    }
                }
            }
            (
                PutState::Fencing {
                    placed,
                    source,
                    reason,
                },
                Event::FenceResult(_),
            ) => {
                // Even a successful fence only blocks new transfers. The
                // abandoned write may still read this source buffer.
                // A future fence that proves all outstanding accesses ended
                // can release the source instead of quarantining it.
                warn!(
                    ipc_session = self.operation.session_id().get(),
                    operation = self.operation.operation_id().get(),
                    range = ?source.range(),
                    write_failure = ?reason,
                    "PUT write failed and may still read its source; quarantining it"
                );
                quarantine_source(ctx, source);
                if !self.manager_lost {
                    ctx.write_failed(WriteFailed::new(placed.buffer.slot_ref(), reason));
                }
                self.begin_abort(ctx, &placed, Outcome::TransferFailed(reason.into()), None)
            }
            (
                PutState::Committing { placed, slot },
                Event::ManagerResponse(_, ManagerResponse::Commit(response)),
            ) => {
                let outcome = match response {
                    CommitResponse::Committed { publish } => match slot {
                        // The accepted proposal covers the whole slot; the
                        // connector is told the value's bytes, as for a Global
                        // placement.
                        Some(slot) => {
                            let slot_ref = slot.slot_ref();
                            let buffer = slot.proposal();
                            let valid = publish.as_ref().is_some_and(|publish| {
                                publish.object_id() == &self.object_id
                                    && publish.slot_ref() == slot_ref
                                    && publish.value_length() == self.value_length
                            });
                            let Some(publish) = publish.filter(|_| valid) else {
                                error!(
                                    ipc_session = operation.session_id().get(),
                                    operation = operation.operation_id().get(),
                                    expected_slot_ref = ?slot_ref,
                                    expected_value_length = self.value_length,
                                    "Local PUT CommitResponse lacked a matching LocalPublish"
                                );
                                return self.on_manager_lost(
                                    ctx,
                                    PutState::Committing {
                                        placed,
                                        slot: Some(slot),
                                    },
                                );
                            };
                            ctx.local_slots().bind(slot);
                            ctx.publish_local(publish);
                            Outcome::Stored(SlotBufferRef::new(
                                slot_ref,
                                buffer.offset(),
                                self.value_length,
                            ))
                        }
                        None => {
                            if let Some(publish) = publish {
                                error!(
                                    ipc_session = operation.session_id().get(),
                                    operation = operation.operation_id().get(),
                                    ?publish,
                                    "Global PUT CommitResponse carried unexpected LocalPublish"
                                );
                                return self.on_manager_lost(
                                    ctx,
                                    PutState::Committing { placed, slot: None },
                                );
                            }
                            Outcome::Stored(placed.buffer)
                        }
                    },
                    CommitResponse::Cancelled => {
                        if let Some(slot) = slot {
                            ctx.local_slots().release_unpublished(slot);
                        }
                        Outcome::Cancelled
                    }
                    // The Manager may keep the admission after refusing the
                    // commit, which would block every later write of the key.
                    CommitResponse::Rejected { error } => {
                        return self.begin_abort(
                            ctx,
                            &placed,
                            Outcome::CommitRejected(error),
                            slot,
                        );
                    }
                };
                self.finish(ctx, outcome);
                PutState::Retired
            }
            (
                PutState::Aborting { slot },
                Event::ManagerResponse(request_seq, ManagerResponse::AbortPut(response)),
            ) => {
                match response {
                    AbortPutResponse::Aborted => {
                        if let Some(slot) = slot {
                            ctx.local_slots().release_unpublished(slot);
                        }
                    }
                    AbortPutResponse::Rejected {
                        error: AbortPutError::NotFound,
                    } => {
                        debug!(
                            request_seq = request_seq.get(),
                            "AbortPut found no matching mutation or placement"
                        );
                        // The Manager holds no mutation that could bind the
                        // slot.
                        if let Some(slot) = slot {
                            ctx.local_slots().release_unpublished(slot);
                        }
                    }
                    AbortPutResponse::Rejected {
                        error: AbortPutError::SessionExpired,
                    } => {
                        warn!(
                            ipc_session = operation.session_id().get(),
                            operation = operation.operation_id().get(),
                            request_seq = request_seq.get(),
                            "AbortPut rejected an expired Manager session"
                        );
                        return self.on_manager_lost(ctx, PutState::Aborting { slot });
                    }
                    AbortPutResponse::Rejected {
                        error: AbortPutError::Internal,
                    } => {
                        error!(
                            ipc_session = operation.session_id().get(),
                            operation = operation.operation_id().get(),
                            request_seq = request_seq.get(),
                            "AbortPut failed; Manager cleanup remains unresolved"
                        );
                        // TODO: Manager-owned recovery must retain and retry
                        // unfinished cleanup. Retiring local tracking does not
                        // prove cancellation or physical reclamation succeeded.
                        // The Manager may still bind the slot.
                        if let Some(slot) = slot {
                            ctx.local_slots().orphan(slot);
                        }
                    }
                }
                // begin_abort already reported the terminal result. Do not
                // replace it or blindly resend an abort after partial cleanup.
                PutState::Retired
            }
            // The answer to a metadata query that the PUT no longer waits for.
            (state, Event::ManagerResponse(_, ManagerResponse::StableMetadataQuery(_))) => state,
            (state, Event::SessionTeardown) => self.on_teardown(ctx, state),
            (state, Event::ManagerSessionLost) => self.on_manager_lost(ctx, state),
            // The deadline of a wait that already ended.
            (state, Event::StagingDeadline) => state,
            (state, Event::StagingAvailable) => {
                // This operation cannot use the freed staging, so offer it on.
                ctx.cancel_staging_wait();
                state
            }
            (state, event) => {
                warn!(
                    ipc_session = operation.session_id().get(),
                    operation = operation.operation_id().get(),
                    ?event,
                    "unexpected event for a PUT; ignored"
                );
                state
            }
        }
    }

    /// Classifies `response` against this operation's kind.
    fn classify_start_put(
        &self,
        request_seq: RequestSeq,
        response: &StartPutResponse,
    ) -> StartDecision {
        let (placement, base_version) = match response {
            StartPutResponse::Rejected { error } => {
                return StartDecision::Rejected(Outcome::PutRejected(self.rejection(*error)));
            }
            StartPutResponse::Put { placement } => (placement, None),
            StartPutResponse::Update {
                placement,
                base_version,
            } => (placement, Some(*base_version)),
        };
        let (buffer, accepted) = match *placement {
            Placement::Local { .. } => return StartDecision::UnsupportedGrant { request_seq },
            Placement::LocalAccepted { buffer } => (buffer, true),
            Placement::Global { buffer } => (buffer, false),
        };
        let placed = Placed {
            buffer,
            base_version,
            request_seq,
        };
        if base_version.is_some() && self.kind == PutRequestKind::Put {
            return StartDecision::InvalidUpdate { placed, accepted };
        }
        if accepted {
            StartDecision::LocalAccepted(placed)
        } else {
            StartDecision::Global(placed)
        }
    }

    /// Cancels an unsupported slot-less Local grant and ends with `outcome`.
    fn abort_reserved_grant(
        &mut self,
        ctx: &mut StepContext,
        request_seq: RequestSeq,
        outcome: Outcome,
    ) -> PutState {
        let request = AbortPutRequest::Reserved {
            object_id: self.object_id.clone(),
            mutation_request_seq: request_seq,
        };
        ctx.send_to_manager(ManagerRequest::AbortPut(request));
        self.finish(ctx, outcome);
        PutState::Aborting { slot: None }
    }

    /// Handles the Manager's admission answer.
    fn on_start_put_response(
        &mut self,
        ctx: &mut StepContext,
        request_seq: RequestSeq,
        response: StartPutResponse,
    ) -> PutState {
        let placed = match self.classify_start_put(request_seq, &response) {
            StartDecision::Rejected(outcome) => {
                self.finish(ctx, outcome);
                return PutState::Retired;
            }
            StartDecision::UnsupportedGrant { request_seq } => {
                // TODO: handle Local placements (a Local segment granted
                // without a slot); NSClient does not support them yet.
                return self.abort_reserved_grant(
                    ctx,
                    request_seq,
                    Outcome::PutRejected(StartPutError::Internal),
                );
            }
            StartDecision::LocalAccepted(placed)
            | StartDecision::InvalidUpdate {
                placed,
                accepted: true,
            } => {
                // This PUT proposed no Local slot, and the Manager connection
                // fails before delivering an acceptance of a proposal never
                // sent. If one gets here regardless, cancel its slot.
                return self.begin_abort(
                    ctx,
                    &placed,
                    Outcome::PutRejected(StartPutError::Internal),
                    None,
                );
            }
            StartDecision::InvalidUpdate {
                placed,
                accepted: false,
            } => {
                return self.begin_abort(
                    ctx,
                    &placed,
                    Outcome::PutRejected(StartPutError::KeyAlreadyBound),
                    None,
                );
            }
            StartDecision::Global(placed) => placed,
        };
        if self.completed {
            // The session ended while the Manager was answering.
            return self.begin_abort(ctx, &placed, Outcome::Aborted, None);
        }
        match ctx.acquire_staging(self.value_length) {
            Ok(Some(staging)) => self.publish(ctx, placed, Source::Staging(staging)),
            Ok(None) => PutState::AwaitingStaging { placed },
            Err(outcome) => self.begin_abort(ctx, &placed, outcome, None),
        }
    }

    /// Handles the Manager's answer to a `StartPut` that proposed `slot`.
    ///
    /// A Global placement that can be used leaves `Proposed` at once and
    /// writes from the slot. Any other answer is buffered until the copy ends.
    fn on_proposal_answer(
        &mut self,
        ctx: &mut StepContext,
        slot: LocalSlot,
        copy: CopyState,
        request_seq: RequestSeq,
        response: StartPutResponse,
    ) -> PutState {
        if self.manager_lost {
            // The shard drops the answers of a lost session, so this does
            // not happen. The answer is ignored: the slot is orphaned when
            // the copy ends, as for an answer that never came.
            warn!(
                operation = ?self.operation,
                "StartPut answer after the Manager session was lost; ignored"
            );
            return PutState::Proposed {
                slot,
                answer: None,
                copy,
            };
        }
        let decision = self.classify_start_put(request_seq, &response);
        if let StartDecision::Global(placed) = decision {
            // Refused: the slot becomes the source of the remote write. It
            // is already published, so it is not published again.
            let source = Source::Local(slot);
            return match copy {
                CopyState::Running => {
                    let peer = find_peer(ctx, &placed);
                    PutState::Copying {
                        placed,
                        source,
                        peer,
                    }
                }
                CopyState::Done(outcome) => {
                    // A failed copy or a closed session leads to no write,
                    // which needs no metadata.
                    let peer = if outcome.failure().is_none() && !self.closed {
                        find_peer(ctx, &placed)
                    } else {
                        PeerState::Pending
                    };
                    self.on_copy_done(ctx, placed, source, peer, outcome)
                }
            };
        }
        self.settle_proposal(ctx, slot, Some(decision), copy)
    }

    /// Settles a proposed slot once the copy has ended and the answer is
    /// known, or the Manager session is lost. A failed copy or a closed
    /// session finishes the connector reply as soon as the copy ends, while
    /// keeping the slot `Proposed` until the Manager answers or its session
    /// is lost.
    fn settle_proposal(
        &mut self,
        ctx: &mut StepContext,
        slot: LocalSlot,
        answer: Option<StartDecision>,
        copy: CopyState,
    ) -> PutState {
        let CopyState::Done(copy) = copy else {
            return PutState::Proposed { slot, answer, copy };
        };
        let failed_or_closed = copy
            .failure()
            .or_else(|| self.closed.then_some(Outcome::Aborted));
        if let Some(outcome) = failed_or_closed {
            self.finish(ctx, outcome);
        }
        if !self.manager_lost && answer.is_none() {
            return PutState::Proposed {
                slot,
                answer: None,
                copy: CopyState::Done(copy),
            };
        }
        let Some(decision) = answer else {
            ctx.local_slots().orphan(slot);
            self.finish(ctx, Outcome::ManagerSessionLost);
            return PutState::Retired;
        };
        match decision {
            StartDecision::Rejected(outcome) => {
                ctx.local_slots().release_unpublished(slot);
                self.finish(ctx, outcome);
                PutState::Retired
            }
            StartDecision::UnsupportedGrant { request_seq } => {
                // TODO: handle slot-less Local grants; NSClient does not
                // support them yet.
                ctx.local_slots().release_unpublished(slot);
                if self.manager_lost {
                    self.finish(ctx, Outcome::ManagerSessionLost);
                    PutState::Retired
                } else {
                    self.abort_reserved_grant(
                        ctx,
                        request_seq,
                        Outcome::PutRejected(StartPutError::Internal),
                    )
                }
            }
            StartDecision::InvalidUpdate { placed, accepted } => {
                let accepted = if accepted {
                    Some(slot)
                } else {
                    ctx.local_slots().release_unpublished(slot);
                    None
                };
                self.begin_abort(
                    ctx,
                    &placed,
                    Outcome::PutRejected(StartPutError::KeyAlreadyBound),
                    accepted,
                )
            }
            StartDecision::LocalAccepted(placed) => {
                let end = failed_or_closed
                    .or_else(|| self.manager_lost.then_some(Outcome::ManagerSessionLost));
                match end {
                    Some(outcome) => self.begin_abort(ctx, &placed, outcome, Some(slot)),
                    None => self.commit(ctx, placed, Some(slot)),
                }
            }
            StartDecision::Global(_) => {
                unreachable!("a Global placement leaves Proposed immediately")
            }
        }
    }

    /// Publishes the source to the connector and looks up the placed
    /// segment's metadata while the connector copies.
    fn publish(&mut self, ctx: &mut StepContext, placed: Placed, source: Source) -> PutState {
        ctx.reply(ConnectorReply::ToStore(source.range()));
        let peer = find_peer(ctx, &placed);
        PutState::Copying {
            placed,
            source,
            peer,
        }
    }

    /// Handles the connector's copy report.
    ///
    /// A successful copy leads to a write only while the session and the
    /// Manager session are open.
    fn on_copy_done(
        &mut self,
        ctx: &mut StepContext,
        placed: Placed,
        source: Source,
        peer: PeerState,
        outcome: CopyOutcome,
    ) -> PutState {
        let end = outcome
            .failure()
            .or_else(|| self.closed.then_some(Outcome::Aborted))
            .or_else(|| self.manager_lost.then_some(Outcome::ManagerSessionLost));
        if let Some(outcome) = end {
            release_source(ctx, source);
            return self.begin_abort(ctx, &placed, outcome, None);
        }
        match peer {
            PeerState::Ready(peer) => self.start_write(ctx, placed, source, peer),
            PeerState::Pending => PutState::ResolvingPeer { placed, source },
            PeerState::Failed(failure) => {
                release_source(ctx, source);
                self.begin_abort(ctx, &placed, failure, None)
            }
        }
    }

    /// Submits the remote write of the copied value.
    fn start_write(
        &mut self,
        ctx: &mut StepContext,
        placed: Placed,
        source: Source,
        peer: ResolvedPeer,
    ) -> PutState {
        let plan = RemoteTransfer {
            local: source.range(),
            slot: placed.buffer,
            peer: peer.clone(),
        };
        ctx.submit_transfer(TransferPlan::Write(plan));
        PutState::Writing {
            placed,
            source,
            peer,
        }
    }

    /// Asks the Manager to commit the written value. `slot` is the Local slot
    /// the Manager accepted as the placement, if any.
    fn commit(
        &mut self,
        ctx: &mut StepContext,
        placed: Placed,
        slot: Option<LocalSlot>,
    ) -> PutState {
        let object_id = self.object_id.clone();
        let slot_ref = placed.buffer.slot_ref();
        let request = match self.kind {
            PutRequestKind::Put => CommitRequest::new_put(object_id, slot_ref, placed.request_seq),
            PutRequestKind::Upsert => CommitRequest::new_upsert(
                object_id,
                slot_ref,
                placed.request_seq,
                placed.base_version,
            ),
        };
        ctx.send_to_manager(ManagerRequest::Commit(request));
        PutState::Committing { placed, slot }
    }

    /// Handles the end of the operation's session.
    ///
    /// A published buffer stays pinned until the connector reports its copy;
    /// a proposed Local slot also waits for the `StartPut` answer, which then
    /// decides its cleanup. A submitted write is awaited; on success its
    /// placement is aborted instead of committed. A commit already sent is
    /// allowed to finish.
    fn on_teardown(&mut self, ctx: &mut StepContext, state: PutState) -> PutState {
        self.closed = true;
        match state {
            PutState::Admitting => {
                self.finish(ctx, Outcome::Aborted);
                // Wait for the placement answer so it can still be cancelled.
                PutState::Admitting
            }
            PutState::Proposed { slot, answer, copy } => {
                self.settle_proposal(ctx, slot, answer, copy)
            }
            PutState::AwaitingStaging { placed } => {
                ctx.cancel_staging_wait();
                self.begin_abort(ctx, &placed, Outcome::Aborted, None)
            }
            PutState::ResolvingPeer { placed, source } => {
                // The copy ended and no write was submitted: give up the put.
                release_source(ctx, source);
                self.begin_abort(ctx, &placed, Outcome::Aborted, None)
            }
            other => other,
        }
    }

    /// Handles the loss of the Manager session.
    ///
    /// Nothing more is sent to the Manager. The initial integration stops the
    /// deployment and retains old allocations for restart. A published buffer
    /// stays pinned until the connector reports its
    /// copy, and a write under way finishes first, because a transfer cannot
    /// be cancelled; both then end without a commit. A Local slot awaiting a
    /// `Commit` or `AbortPut` answer is orphaned: the Manager may still hold
    /// its binding. So is a proposed slot whose `StartPut` answer is pending
    /// or accepted, once its copy ends; a proposed slot the Manager rejected
    /// or did not accept is freed then.
    fn on_manager_lost(&mut self, ctx: &mut StepContext, state: PutState) -> PutState {
        self.manager_lost = true;
        match state {
            // The slot stays published until the copy report, which then
            // settles it.
            PutState::Proposed { slot, answer, copy } => {
                return self.settle_proposal(ctx, slot, answer, copy);
            }
            PutState::Copying { .. }
            | PutState::Writing { .. }
            | PutState::Fencing { .. }
            | PutState::Retired => return state,
            PutState::AwaitingStaging { .. } => {
                ctx.cancel_staging_wait();
            }
            PutState::ResolvingPeer { placed: _, source } => {
                release_source(ctx, source);
            }
            // No answer to the outstanding request will come.
            PutState::Admitting => {}
            PutState::Committing { placed: _, slot } | PutState::Aborting { slot } => {
                if let Some(slot) = slot {
                    ctx.local_slots().orphan(slot);
                }
            }
        }
        self.finish(ctx, Outcome::ManagerSessionLost);
        PutState::Retired
    }

    /// Cancels the placement at the Manager and reports `outcome`.
    ///
    /// `slot` is the Local slot the Manager accepted as the placement, if
    /// any; it is held until the `AbortPut` answer, or orphaned if the
    /// Manager session is already lost.
    fn begin_abort(
        &mut self,
        ctx: &mut StepContext,
        placed: &Placed,
        outcome: Outcome,
        slot: Option<LocalSlot>,
    ) -> PutState {
        if self.manager_lost {
            // The deployment stops; no automatic reclamation is assumed.
            if let Some(slot) = slot {
                ctx.local_slots().orphan(slot);
            }
            self.finish(ctx, outcome);
            return PutState::Retired;
        }
        let request = AbortPutRequest::Allocated {
            object_id: self.object_id.clone(),
            slot_ref: placed.buffer.slot_ref(),
            mutation_request_seq: placed.request_seq,
        };
        ctx.send_to_manager(ManagerRequest::AbortPut(request));
        self.finish(ctx, outcome);
        PutState::Aborting { slot }
    }

    /// The Manager's rejection as the connector gets it. An upsert replaces a
    /// bound key, so `KeyAlreadyBound` for it breaks the Manager's contract,
    /// and the connector's records do not allow that detail for an upsert: it
    /// becomes `Internal`.
    fn rejection(&self, error: StartPutError) -> StartPutError {
        if error == StartPutError::KeyAlreadyBound && self.kind == PutRequestKind::Upsert {
            warn!(
                ipc_session = self.operation.session_id().get(),
                operation = self.operation.operation_id().get(),
                "the Manager rejected an upsert as KeyAlreadyBound; reported as Internal"
            );
            return StartPutError::Internal;
        }
        error
    }

    /// Sends the connector its one terminal result.
    fn finish(&mut self, ctx: &mut StepContext, outcome: Outcome) {
        if !self.completed {
            self.completed = true;
            ctx.reply(ConnectorReply::Completed(outcome));
        }
    }
}

#[cfg(test)]
mod tests {
    use nixl_store_types::api::CopySpec;
    use nixl_store_types::internal::{
        AllocationAuthority, CommitError, CopyError, LocalPublish, SegmentId,
        StableMetadataQueryRpcError, TransferError,
    };

    use super::*;
    use crate::SlotCounts;
    use crate::orchestration::test_support::{
        LOCAL_PEER, LOCAL_REGION, Rig, SESSION, Services, assert_completed, block_staging,
        completed, copied, count, manager_event, metadata_event, object_id, operation, placed,
        refused_metadata_event, remote_slot, staging_is_free, transferred,
    };
    use crate::orchestration::{Effect, Outcome};

    /// Starts a PUT of `length` bytes.
    fn rig(kind: PutRequestKind, length: u64) -> Rig<PutOperation> {
        rig_on(Services::new(1), kind, length)
    }

    /// Starts a PUT of `length` bytes on `services`.
    fn rig_on(services: Services, kind: PutRequestKind, length: u64) -> Rig<PutOperation> {
        let permit = services.admission.admit_put(SESSION).unwrap();
        let request = PutIpcRequest::new(object_id(b"key"), length, CopySpec::Auto);
        Rig::new(operation(1), services, PutOperation::step, |ctx| {
            let put = PutOperation::start(operation(1), &request, kind, permit, ctx)
                .expect("the test value fits staging");
            (put, false)
        })
    }

    /// A PUT of 10 bytes with `slot`'s peer cached and its staging published.
    fn published(slot: SlotBufferRef) -> Rig<PutOperation> {
        let mut rig = rig(PutRequestKind::Put, 10);
        rig.services.seed_peer(slot);
        rig.step(placed(slot));
        rig
    }

    fn update(slot: SlotBufferRef, base: SlotRef) -> Event {
        manager_event(ManagerResponse::StartPut(StartPutResponse::Update {
            placement: Placement::Global { buffer: slot },
            base_version: base,
        }))
    }

    fn rejected(error: StartPutError) -> Event {
        manager_event(ManagerResponse::StartPut(StartPutResponse::Rejected {
            error,
        }))
    }

    fn commit_answer(response: CommitResponse) -> Event {
        manager_event(ManagerResponse::Commit(response))
    }

    fn abort_answer() -> Event {
        manager_event(ManagerResponse::AbortPut(AbortPutResponse::Aborted))
    }

    fn is_abort_put(effect: &Effect) -> bool {
        matches!(effect, Effect::Manager(ManagerRequest::AbortPut(_)))
    }

    fn manager_requests(effects: &[Effect]) -> Vec<&ManagerRequest> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Manager(request) => Some(request),
                _ => None,
            })
            .collect()
    }

    /// Checks that the effects end the PUT as `outcome` and cancel its placement.
    fn assert_cancelled(effects: &[Effect], outcome: Outcome) {
        assert_completed(effects, outcome);
        assert_eq!(count(effects, is_abort_put), 1);
    }

    #[test]
    fn unpublished_puts_end_on_session_teardown() {
        let mut admitting = rig(PutRequestKind::Put, 10);
        let effects = admitting.active(Event::SessionTeardown);
        assert_completed(&effects, Outcome::Aborted);

        // The Manager still places the value: the placement is cancelled.
        let effects = admitting.step(placed(remote_slot(10)));
        assert!(completed(&effects).is_empty());
        assert_eq!(count(&effects, is_abort_put), 1);
        admitting.step(abort_answer());
        assert!(admitting.retired);

        let mut refused = rig(PutRequestKind::Put, 10);
        refused.step(Event::SessionTeardown);
        let effects = refused.retired(rejected(StartPutError::NoEligibleSegment));
        assert!(effects.is_empty());

        let mut waiting = rig(PutRequestKind::Put, 10);
        let _blocker = block_staging(&waiting.services.staging);
        waiting.step(placed(remote_slot(10)));
        assert_eq!(waiting.services.staging.waiting(), 1);

        let effects = waiting.active(Event::SessionTeardown);
        assert_cancelled(&effects, Outcome::Aborted);
        assert_eq!(waiting.services.staging.waiting(), 0);
    }

    #[test]
    fn session_teardown_respects_the_put_phase() {
        let mut copying = published(remote_slot(10));
        assert!(copying.step(Event::SessionTeardown).is_empty());
        assert!(!staging_is_free(&copying.services.staging));

        // The copy succeeded, but the session is gone: no write, no commit.
        let effects = copying.step(copied());
        assert_cancelled(&effects, Outcome::Aborted);
        assert_eq!(count(&effects, |e| matches!(e, Effect::Transfer(..))), 0);
        assert!(staging_is_free(&copying.services.staging));

        let mut resolving = rig(PutRequestKind::Put, 10);
        resolving.steps([placed(remote_slot(10)), copied()]);

        let effects = resolving.active(Event::SessionTeardown);
        assert_cancelled(&effects, Outcome::Aborted);
        assert!(staging_is_free(&resolving.services.staging));

        for kind in [PutRequestKind::Put, PutRequestKind::Upsert] {
            let slot = remote_slot(10);
            let mut writing = rig(kind, 10);
            writing.services.seed_peer(slot);
            let admission = match kind {
                PutRequestKind::Put => placed(slot),
                PutRequestKind::Upsert => update(slot, remote_slot(20).slot_ref()),
            };
            writing.steps([admission, copied()]);
            assert!(writing.active(Event::SessionTeardown).is_empty());
            assert!(!staging_is_free(&writing.services.staging));

            let effects = writing.active(transferred());
            assert_cancelled(&effects, Outcome::Aborted);
            assert!(matches!(
                manager_requests(&effects)[..],
                [ManagerRequest::AbortPut(AbortPutRequest::Allocated { slot_ref, .. })]
                    if *slot_ref == slot.slot_ref()
            ));
            assert!(staging_is_free(&writing.services.staging));
            assert!(writing.retired(abort_answer()).is_empty());
        }

        // Once Commit was sent, teardown cannot undo a publication that may
        // already have happened. Keep waiting for the actual answer.
        let slot = remote_slot(10);
        let mut committing = published(slot);
        committing.steps([copied(), transferred()]);
        assert!(committing.active(Event::SessionTeardown).is_empty());
        let effects =
            committing.retired(commit_answer(CommitResponse::Committed { publish: None }));
        assert_completed(&effects, Outcome::Stored(slot));
    }

    /// Checks that the effects end the PUT as lost and send nothing to the Manager.
    fn assert_lost(effects: &[Effect]) {
        assert_completed(effects, Outcome::ManagerSessionLost);
        assert!(manager_requests(effects).is_empty());
        assert_eq!(count(effects, |e| matches!(e, Effect::WriteFailed(_))), 0);
    }

    #[test]
    fn manager_loss_takes_precedence_over_connector_teardown_during_write() {
        for events in [
            [Event::SessionTeardown, Event::ManagerSessionLost],
            [Event::ManagerSessionLost, Event::SessionTeardown],
        ] {
            let mut writing = published(remote_slot(10));
            writing.step(copied());
            for event in events {
                assert!(writing.active(event).is_empty());
            }
            assert!(!staging_is_free(&writing.services.staging));

            let effects = writing.retired(transferred());
            assert_lost(&effects);
            assert!(staging_is_free(&writing.services.staging));
        }
    }

    #[test]
    fn a_lost_manager_session_ends_a_put_that_waits_for_the_manager() {
        let slot = remote_slot(10);
        let mut admitting = rig(PutRequestKind::Put, 10);
        assert_lost(&admitting.retired(Event::ManagerSessionLost));

        let mut waiting = rig(PutRequestKind::Put, 10);
        let _blocker = block_staging(&waiting.services.staging);
        waiting.step(placed(slot));
        assert_lost(&waiting.retired(Event::ManagerSessionLost));
        assert_eq!(waiting.services.staging.waiting(), 0);

        let mut resolving = rig(PutRequestKind::Put, 10);
        resolving.steps([placed(slot), copied()]);
        assert_lost(&resolving.retired(Event::ManagerSessionLost));
        assert!(staging_is_free(&resolving.services.staging));

        let mut committing = published(slot);
        committing.steps([copied(), transferred()]);
        assert_lost(&committing.retired(Event::ManagerSessionLost));

        // The placement is not cancelled: the Manager cleans up by itself.
        let mut aborting = published(slot);
        aborting.step(Event::CopyDone(CopyOutcome::NotStarted));
        let effects = aborting.retired(Event::ManagerSessionLost);
        assert!(effects.is_empty());

        // A copy that fails after the loss cancels nothing either.
        let mut failed = published(slot);
        failed.step(Event::ManagerSessionLost);
        let effects = failed.retired(Event::CopyDone(CopyOutcome::NotStarted));
        assert_completed(&effects, Outcome::CopyNotStarted);
        assert!(manager_requests(&effects).is_empty());
        assert!(staging_is_free(&failed.services.staging));
    }

    #[test]
    fn a_lost_manager_session_lets_the_copy_and_the_write_finish() {
        let mut copying = published(remote_slot(10));
        assert!(copying.step(Event::ManagerSessionLost).is_empty());
        assert!(!staging_is_free(&copying.services.staging));
        let effects = copying.retired(copied());
        assert_lost(&effects);
        assert_eq!(count(&effects, |e| matches!(e, Effect::Transfer(..))), 0);
        assert!(staging_is_free(&copying.services.staging));

        let mut writing = published(remote_slot(10));
        writing.step(copied());
        assert!(writing.step(Event::ManagerSessionLost).is_empty());
        assert!(!staging_is_free(&writing.services.staging));
        assert_lost(&writing.retired(transferred()));
        assert!(staging_is_free(&writing.services.staging));

        // A failed write still fences the endpoint and quarantines staging,
        // then ends without telling the Manager.
        let mut failed = published(remote_slot(10));
        failed.step(copied());
        failed.step(Event::ManagerSessionLost);
        let error = TransferError::CompletionLost;
        let effects = failed.step(Event::TransferResult(Err(error)));
        assert!(matches!(effects.last(), Some(Effect::Fence(..))));
        assert!(!staging_is_free(&failed.services.staging));
        let effects = failed.retired(Event::FenceResult(Ok(())));
        assert!(manager_requests(&effects).is_empty());
        assert_eq!(count(&effects, |e| matches!(e, Effect::WriteFailed(_))), 0);
        assert_eq!(failed.services.staging.quarantined(), 1);
        assert!(!staging_is_free(&failed.services.staging));
    }

    #[test]
    fn a_put_is_copied_written_committed_and_stored() {
        let slot = remote_slot(10);
        let mut rig = rig(PutRequestKind::Put, 10);
        rig.services.seed_peer(slot);
        assert!(matches!(
            manager_requests(&rig.started)[..],
            [ManagerRequest::StartPut(request)] if request.request_kind() == PutRequestKind::Put
        ));

        // Placed: staging is published for the connector's copy.
        let effects = rig.step(placed(slot));
        let [Effect::Reply(ConnectorReply::ToStore(range))] = &effects[..] else {
            panic!("expected a publish, got {effects:?}");
        };
        assert_eq!(range.length(), 10);

        // Copied: the staged value is written to the placed slot.
        let effects = rig.step(copied());
        let [Effect::Transfer(TransferPlan::Write(write))] = &effects[..] else {
            panic!("expected a write, got {effects:?}");
        };
        assert_eq!(write.local, *range);
        assert_eq!(write.slot, slot);

        // Written: staging returns and the Manager is asked to commit.
        let effects = rig.step(transferred());
        let [ManagerRequest::Commit(commit)] = manager_requests(&effects)[..] else {
            panic!("expected a commit, got {effects:?}");
        };
        assert_eq!(commit.slot_ref(), slot.slot_ref());
        assert_eq!(commit.mutation_request_seq(), RequestSeq::new(5));
        assert_eq!(commit.base_version(), None);
        assert!(staging_is_free(&rig.services.staging));

        let effects = rig.retired(commit_answer(CommitResponse::Committed { publish: None }));
        assert_completed(&effects, Outcome::Stored(slot));
    }

    #[test]
    fn an_upsert_commits_with_the_base_version_of_its_admission() {
        let slot = remote_slot(10);
        let base = remote_slot(20).slot_ref();
        let mut rig = rig(PutRequestKind::Upsert, 10);
        rig.services.seed_peer(slot);
        assert!(matches!(
            manager_requests(&rig.started)[..],
            [ManagerRequest::StartPut(request)] if request.request_kind() == PutRequestKind::Upsert
        ));

        let effects = rig.steps([update(slot, base), copied(), transferred()]);
        let [ManagerRequest::Commit(commit)] = manager_requests(&effects)[..] else {
            panic!("expected a commit, got {effects:?}");
        };
        assert_eq!(commit.base_version(), Some(base));
    }

    #[test]
    fn a_placement_that_cannot_be_used_is_cancelled() {
        let segment_id = remote_slot(1).segment_id();
        let local = Placement::Local { segment_id };
        let local = manager_event(ManagerResponse::StartPut(StartPutResponse::Put {
            placement: local,
        }));
        let accepted = manager_event(ManagerResponse::StartPut(StartPutResponse::Put {
            placement: Placement::LocalAccepted {
                buffer: remote_slot(10),
            },
        }));
        let update = update(remote_slot(10), remote_slot(20).slot_ref());
        let slot = Some(remote_slot(10).slot_ref());
        // The slot an Allocated abort must name; None means a Reserved abort.
        for (event, outcome, aborted) in [
            (
                update,
                Outcome::PutRejected(StartPutError::KeyAlreadyBound),
                slot,
            ),
            (local, Outcome::PutRejected(StartPutError::Internal), None),
            (
                accepted,
                Outcome::PutRejected(StartPutError::Internal),
                slot,
            ),
        ] {
            let mut rig = rig(PutRequestKind::Put, 10);
            let effects = rig.step(event);
            assert_cancelled(&effects, outcome);
            let [ManagerRequest::AbortPut(abort)] = manager_requests(&effects)[..] else {
                panic!("expected one AbortPut, got {effects:?}");
            };
            match (abort, aborted) {
                (AbortPutRequest::Allocated { slot_ref, .. }, Some(slot)) => {
                    assert_eq!(*slot_ref, slot);
                }
                (AbortPutRequest::Reserved { .. }, None) => {}
                (abort, aborted) => panic!("abort {abort:?}, expected slot {aborted:?}"),
            }
            rig.step(abort_answer());
            assert!(rig.retired);
        }
    }

    #[test]
    fn a_rejected_put_ends_without_any_cleanup() {
        let mut rig = rig(PutRequestKind::Put, 10);
        let effects = rig.retired(rejected(StartPutError::InsufficientCapacity));
        assert_completed(
            &effects,
            Outcome::PutRejected(StartPutError::InsufficientCapacity),
        );
        assert_eq!(count(&effects, is_abort_put), 0);
    }

    #[test]
    fn an_upsert_rejected_as_key_already_bound_ends_as_internal() {
        // An upsert replaces a bound key, so the Manager breaks its contract
        // with this rejection; the connector's records do not allow it.
        let mut upsert = rig(PutRequestKind::Upsert, 10);
        let effects = upsert.retired(rejected(StartPutError::KeyAlreadyBound));
        assert_completed(&effects, Outcome::PutRejected(StartPutError::Internal));

        let mut put = rig(PutRequestKind::Put, 10);
        let effects = put.retired(rejected(StartPutError::KeyAlreadyBound));
        assert_completed(
            &effects,
            Outcome::PutRejected(StartPutError::KeyAlreadyBound),
        );
    }

    #[test]
    fn a_put_waits_for_staging_until_it_is_woken_or_the_deadline_passes() {
        let slot = remote_slot(10);
        let mut woken = rig(PutRequestKind::Put, 10);
        woken.services.seed_peer(slot);
        let blocker = block_staging(&woken.services.staging);
        let effects = woken.step(placed(slot));
        assert!(matches!(&effects[..], [Effect::WaitForStaging]));

        woken
            .services
            .run(operation(1), |ctx| ctx.release_staging(blocker));
        let effects = woken.step(Event::StagingAvailable);
        assert!(matches!(
            &effects[..],
            [Effect::Reply(ConnectorReply::ToStore(_))]
        ));

        let mut rig = rig(PutRequestKind::Put, 10);
        let _blocker = block_staging(&rig.services.staging);
        rig.step(placed(remote_slot(10)));
        let effects = rig.step(Event::StagingDeadline);
        assert_cancelled(&effects, Outcome::StagingExhausted);
    }

    #[test]
    fn peer_metadata_resolution_controls_the_write() {
        let slot = remote_slot(10);
        let mut resolved = rig(PutRequestKind::Put, 10);
        let effects = resolved.step(placed(slot));
        assert!(matches!(
            manager_requests(&effects)[..],
            [ManagerRequest::StableMetadataQuery(_)]
        ));
        assert!(resolved.step(copied()).is_empty());

        let effects = resolved.step(metadata_event(slot));
        assert!(matches!(
            &effects[..],
            [Effect::Transfer(TransferPlan::Write(_))]
        ));

        let mut rig = rig(PutRequestKind::Put, 10);
        rig.step(placed(remote_slot(10)));
        assert!(rig.step(refused_metadata_event()).is_empty());

        let effects = rig.step(copied());
        let unknown = StableMetadataQueryRpcError::UnknownSegment;
        assert_cancelled(&effects, Outcome::PeerMetadataUnavailable(unknown));
        assert!(staging_is_free(&rig.services.staging));
    }

    #[test]
    fn failed_copy_or_write_cleans_up_safely() {
        let mut copy_failed = published(remote_slot(10));
        let failed = CopyError::CallbackFailed;
        let effects = copy_failed.step(Event::CopyDone(CopyOutcome::Failed(failed)));
        assert_cancelled(&effects, Outcome::CopyFailed(failed));
        assert!(staging_is_free(&copy_failed.services.staging));
        copy_failed.step(abort_answer());
        assert!(copy_failed.retired);

        let slot = remote_slot(10);
        let mut fenced = published(slot);
        fenced.step(copied());

        let error = TransferError::CompletionLost;
        let effects = fenced.step(Event::TransferResult(Err(error)));
        assert_completed(&effects, Outcome::TransferFailed(error));
        assert!(matches!(effects.last(), Some(Effect::Fence(..))));
        assert!(!staging_is_free(&fenced.services.staging));

        let effects = fenced.step(Event::FenceResult(Ok(())));
        assert_eq!(fenced.services.staging.quarantined(), 1);
        assert!(!staging_is_free(&fenced.services.staging));
        assert!(matches!(
            &effects[0],
            Effect::WriteFailed(failure)
                if failure.slot_ref() == slot.slot_ref()
                    && failure.reason() == WriteFailureReason::CompletionLost
        ));
        assert_eq!(count(&effects, is_abort_put), 1);
        assert!(completed(&effects).is_empty());
        fenced.step(abort_answer());
        assert!(fenced.retired);
        assert!(!staging_is_free(&fenced.services.staging));

        let mut fence_failed = published(remote_slot(10));
        fence_failed.step(copied());
        let error = TransferError::CompletionLost;
        fence_failed.step(Event::TransferResult(Err(error)));

        let effects = fence_failed.step(Event::FenceResult(Err(TransferError::BackendFailure)));
        assert_eq!(fence_failed.services.staging.quarantined(), 1);
        assert!(!staging_is_free(&fence_failed.services.staging));
        assert!(matches!(
            &effects[0],
            Effect::WriteFailed(failure) if failure.reason() == WriteFailureReason::CompletionLost
        ));
        assert_eq!(count(&effects, is_abort_put), 1);
    }

    #[test]
    fn abort_responses_retire_local_tracking_without_replacing_the_terminal_result() {
        for (response, manager_lost) in [
            (AbortPutResponse::Aborted, false),
            (
                AbortPutResponse::Rejected {
                    error: AbortPutError::NotFound,
                },
                false,
            ),
            (
                AbortPutResponse::Rejected {
                    error: AbortPutError::SessionExpired,
                },
                true,
            ),
            (
                AbortPutResponse::Rejected {
                    error: AbortPutError::Internal,
                },
                false,
            ),
        ] {
            let mut rig = published(remote_slot(10));
            let effects = rig.active(Event::CopyDone(CopyOutcome::NotStarted));
            assert_cancelled(&effects, Outcome::CopyNotStarted);

            let effects = rig.retired(manager_event(ManagerResponse::AbortPut(response)));
            assert!(effects.is_empty(), "no second reply or automatic retry");
            assert_eq!(rig.op.manager_lost, manager_lost);
            assert!(rig.op.completed);
            // The shard drops retired operations; the unit rig does not.
            drop(rig.op);
            assert_eq!(rig.services.admission.active_operations(), 0);
        }
    }

    #[test]
    fn a_cancelled_commit_ends_the_put_and_a_rejected_one_cancels_the_placement() {
        let mut cancelled = published(remote_slot(10));
        cancelled.steps([copied(), transferred()]);
        let effects = cancelled.retired(commit_answer(CommitResponse::Cancelled));
        assert_completed(&effects, Outcome::Cancelled);

        let stale = CommitError::StaleReference;
        let mut rejected = published(remote_slot(10));
        rejected.steps([copied(), transferred()]);
        let effects = rejected.step(commit_answer(CommitResponse::Rejected { error: stale }));
        assert_cancelled(&effects, Outcome::CommitRejected(stale));
        rejected.step(abort_answer());
        assert!(rejected.retired);
    }

    // A PUT that proposes a Local slot.

    /// Starts a 10-byte PUT or upsert with Local proposals on; the Local
    /// segment has two 64-byte slots.
    fn local_rig(kind: PutRequestKind) -> Rig<PutOperation> {
        rig_on(Services::with_local(1, true), kind, 10)
    }

    /// The slot the PUT proposed, as sent in its `StartPut`.
    fn proposal(rig: &Rig<PutOperation>) -> SlotBufferRef {
        match manager_requests(&rig.started)[..] {
            [ManagerRequest::StartPut(request)] => request
                .local_proposal()
                .expect("the PUT proposed a Local slot")
                .buffer(),
            ref requests => panic!("expected one StartPut, got {requests:?}"),
        }
    }

    /// The buffer the PUT published to the connector at its start.
    fn published_range(rig: &Rig<PutOperation>) -> IpcBufferRef {
        let ranges: Vec<_> = rig
            .started
            .iter()
            .filter_map(|effect| match effect {
                Effect::Reply(ConnectorReply::ToStore(range)) => Some(*range),
                _ => None,
            })
            .collect();
        let [range] = ranges[..] else {
            panic!("expected one publish at the start, got {:?}", rig.started);
        };
        range
    }

    /// The Manager's acceptance of the proposed `buffer`.
    fn accepted(buffer: SlotBufferRef) -> Event {
        manager_event(ManagerResponse::StartPut(StartPutResponse::Put {
            placement: Placement::LocalAccepted { buffer },
        }))
    }

    /// The Manager's acceptance of the proposed `buffer` for a key bound at
    /// `base`.
    fn accepted_update(buffer: SlotBufferRef, base: SlotRef) -> Event {
        manager_event(ManagerResponse::StartPut(StartPutResponse::Update {
            placement: Placement::LocalAccepted { buffer },
            base_version: base,
        }))
    }

    /// The Manager's slot-less Local grant.
    fn grant() -> Event {
        let segment_id = SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap();
        manager_event(ManagerResponse::StartPut(StartPutResponse::Put {
            placement: Placement::Local { segment_id },
        }))
    }

    fn abort_rejected(error: AbortPutError) -> Event {
        manager_event(ManagerResponse::AbortPut(AbortPutResponse::Rejected {
            error,
        }))
    }

    fn failed_copy() -> Event {
        Event::CopyDone(CopyOutcome::Failed(CopyError::CallbackFailed))
    }

    /// The Local segment's slots: `proposed`, `bound` and `orphaned`.
    fn slots(rig: &Rig<PutOperation>) -> (u64, u64, u64) {
        let counts = rig.services.local_counts();
        (counts.proposed, counts.bound, counts.orphaned)
    }

    /// Checks that the Local segment holds no slot at all.
    fn assert_local_free(rig: &Rig<PutOperation>) {
        assert_eq!(rig.services.local_counts(), SlotCounts::default());
    }

    /// Checks that the effects cancel the placement of `slot_ref` with an
    /// `Allocated` abort and end the PUT as `outcome`.
    fn assert_allocated_abort(effects: &[Effect], slot_ref: SlotRef, outcome: Outcome) {
        assert_completed(effects, outcome);
        assert!(
            matches!(
                manager_requests(effects)[..],
                [ManagerRequest::AbortPut(AbortPutRequest::Allocated { slot_ref: aborted, .. })]
                    if *aborted == slot_ref
            ),
            "expected an Allocated abort of {slot_ref:?}, got {effects:?}"
        );
    }

    /// Checks that the effects ask for a commit of `slot_ref` admitted by
    /// the `StartPut` with sequence 5, and nothing else.
    fn assert_commit(effects: &[Effect], slot_ref: SlotRef) {
        let [Effect::Manager(ManagerRequest::Commit(commit))] = effects else {
            panic!("expected a commit, got {effects:?}");
        };
        assert_eq!(commit.slot_ref(), slot_ref);
        assert_eq!(commit.mutation_request_seq(), RequestSeq::new(5));
    }

    #[test]
    fn switch_off_is_todays_path() {
        let mut rig = rig_on(Services::with_local(1, false), PutRequestKind::Put, 10);
        assert!(matches!(
            manager_requests(&rig.started)[..],
            [ManagerRequest::StartPut(request)] if request.local_proposal().is_none()
        ));
        assert_eq!(
            rig.started.len(),
            1,
            "nothing is published before placement"
        );

        let effects = rig.step(placed(remote_slot(10)));
        assert!(matches!(
            &effects[..],
            [Effect::Reply(ConnectorReply::ToStore(range)), ..] if range.region_id() != LOCAL_REGION
        ));
        assert_local_free(&rig);
    }

    #[test]
    fn local_full_falls_back_to_staging() {
        let services = Services::with_local(1, true);
        let _whole = services.local_slots.propose(LOCAL_PEER, 128).unwrap();
        let mut rig = rig_on(services, PutRequestKind::Put, 10);
        assert!(matches!(
            manager_requests(&rig.started)[..],
            [ManagerRequest::StartPut(request)] if request.local_proposal().is_none()
        ));
        assert_eq!(rig.started.len(), 1);

        let effects = rig.step(placed(remote_slot(10)));
        assert!(matches!(
            &effects[..],
            [Effect::Reply(ConnectorReply::ToStore(range)), ..] if range.region_id() != LOCAL_REGION
        ));
        assert!(!staging_is_free(&rig.services.staging));
        assert_eq!(slots(&rig), (1, 0, 0), "only the blocking slot");
    }

    #[test]
    fn proposal_is_sent_and_published_at_once() {
        let rig = local_rig(PutRequestKind::Put);
        let proposal = proposal(&rig);
        let range = published_range(&rig);
        assert!(matches!(
            &rig.started[..],
            [
                Effect::Manager(ManagerRequest::StartPut(_)),
                Effect::Reply(ConnectorReply::ToStore(_)),
            ]
        ));
        assert_eq!(range.region_id(), LOCAL_REGION);
        assert_eq!(range.length(), 10);
        assert_eq!(range.offset(), proposal.offset());
        // The proposal covers the whole 64-byte block.
        assert_eq!(proposal.length(), 64);
        assert_eq!(
            proposal.segment_id().allocation_authority(),
            AllocationAuthority::NsClient
        );
        assert_eq!(proposal.slot_ref().slot_id().peer_id(), LOCAL_PEER);
        assert_eq!(proposal.slot_ref().allocation_serial().get(), 1);
        assert_eq!(slots(&rig), (1, 0, 0));
        assert!(staging_is_free(&rig.services.staging));
    }

    /// Finishes a refused PUT whose copy and placement both arrived: the
    /// value is written from the Local slot, which is free once written.
    fn finish_refused(rig: &mut Rig<PutOperation>, effects: &[Effect], slot: SlotBufferRef) {
        let range = published_range(rig);
        let [Effect::Transfer(TransferPlan::Write(write))] = effects else {
            panic!("expected a write, got {effects:?}");
        };
        assert_eq!(write.local, range);
        assert_eq!(write.slot, slot);
        assert_eq!(slots(rig), (1, 0, 0), "the write reads the slot");

        let effects = rig.step(transferred());
        assert_commit(&effects, slot.slot_ref());
        assert_local_free(rig);
        let effects = rig.retired(commit_answer(CommitResponse::Committed { publish: None }));
        assert_completed(&effects, Outcome::Stored(slot));
        assert_local_free(rig);
    }

    #[test]
    fn refused_before_copy_writes_from_the_slot() {
        let slot = remote_slot(10);
        let mut rig = local_rig(PutRequestKind::Put);
        rig.services.seed_peer(slot);
        // Leaving Proposed publishes nothing new: the slot is already out.
        assert!(rig.active(placed(slot)).is_empty());
        assert_eq!(slots(&rig), (1, 0, 0));
        let effects = rig.active(copied());
        finish_refused(&mut rig, &effects, slot);
    }

    #[test]
    fn refused_after_copy_writes_from_the_slot() {
        let slot = remote_slot(10);
        let mut rig = local_rig(PutRequestKind::Put);
        assert!(rig.active(copied()).is_empty());
        // The placed segment's metadata is looked up after the refusal.
        let effects = rig.active(placed(slot));
        assert!(matches!(
            manager_requests(&effects)[..],
            [ManagerRequest::StableMetadataQuery(_)]
        ));
        assert!(completed(&effects).is_empty());
        let effects = rig.active(metadata_event(slot));
        finish_refused(&mut rig, &effects, slot);
    }

    #[test]
    fn rejected_frees_only_after_copy() {
        let rejection = StartPutError::InsufficientCapacity;
        let mut answer_first = local_rig(PutRequestKind::Put);
        assert!(answer_first.active(rejected(rejection)).is_empty());
        assert_eq!(slots(&answer_first), (1, 0, 0));
        let effects = answer_first.retired(copied());
        assert_completed(&effects, Outcome::PutRejected(rejection));
        assert!(manager_requests(&effects).is_empty());
        assert_local_free(&answer_first);

        let mut copy_first = local_rig(PutRequestKind::Put);
        assert!(copy_first.active(copied()).is_empty());
        assert_eq!(slots(&copy_first), (1, 0, 0));
        let effects = copy_first.retired(rejected(rejection));
        assert_completed(&effects, Outcome::PutRejected(rejection));
        assert!(manager_requests(&effects).is_empty());
        assert_local_free(&copy_first);

        // An upsert's KeyAlreadyBound breaks the Manager's contract.
        let mut upsert = local_rig(PutRequestKind::Upsert);
        upsert.step(rejected(StartPutError::KeyAlreadyBound));
        let effects = upsert.retired(copied());
        assert_completed(&effects, Outcome::PutRejected(StartPutError::Internal));
        assert_local_free(&upsert);
    }

    #[test]
    fn grant_aborts_reserved_after_copy() {
        for copy_first in [false, true] {
            let mut rig = local_rig(PutRequestKind::Put);
            let events = if copy_first {
                [copied(), grant()]
            } else {
                [grant(), copied()]
            };
            let [first, second] = events;
            assert!(rig.active(first).is_empty());
            assert_eq!(slots(&rig), (1, 0, 0));

            let effects = rig.active(second);
            assert_completed(&effects, Outcome::PutRejected(StartPutError::Internal));
            assert!(matches!(
                manager_requests(&effects)[..],
                [ManagerRequest::AbortPut(AbortPutRequest::Reserved { mutation_request_seq, .. })]
                    if *mutation_request_seq == RequestSeq::new(5)
            ));
            assert_local_free(&rig);
            assert!(rig.retired(abort_answer()).is_empty());
        }
    }

    #[test]
    fn refused_put_with_base_version_cancels_after_copy() {
        let slot = remote_slot(10);
        let base = remote_slot(20).slot_ref();
        let mut rig = local_rig(PutRequestKind::Put);
        assert!(rig.active(update(slot, base)).is_empty());
        assert_eq!(slots(&rig), (1, 0, 0));

        let effects = rig.active(copied());
        assert_allocated_abort(
            &effects,
            slot.slot_ref(),
            Outcome::PutRejected(StartPutError::KeyAlreadyBound),
        );
        assert_local_free(&rig);
        assert!(rig.retired(abort_answer()).is_empty());
    }

    #[test]
    fn failed_copy_with_refusal_aborts_and_frees() {
        let slot = remote_slot(10);
        for copy_first in [false, true] {
            let mut rig = local_rig(PutRequestKind::Put);
            rig.services.seed_peer(slot);
            if copy_first {
                let effects = rig.active(failed_copy());
                assert_completed(&effects, Outcome::CopyFailed(CopyError::CallbackFailed));
                let effects = rig.active(placed(slot));
                assert_eq!(effects.len(), 1, "{effects:?}");
                assert!(matches!(
                    manager_requests(&effects)[..],
                    [ManagerRequest::AbortPut(AbortPutRequest::Allocated { slot_ref, .. })]
                        if *slot_ref == slot.slot_ref()
                ));
            } else {
                assert!(rig.active(placed(slot)).is_empty());
                let effects = rig.active(failed_copy());
                assert_allocated_abort(
                    &effects,
                    slot.slot_ref(),
                    Outcome::CopyFailed(CopyError::CallbackFailed),
                );
            }
            assert_local_free(&rig);
            assert!(rig.retired(abort_answer()).is_empty());
        }
    }

    #[test]
    fn refused_write_failure_quarantines_the_slot() {
        let slot = remote_slot(10);
        let mut rig = local_rig(PutRequestKind::Put);
        rig.services.seed_peer(slot);
        rig.steps([placed(slot), copied()]);

        let error = TransferError::CompletionLost;
        let effects = rig.active(Event::TransferResult(Err(error)));
        assert_completed(&effects, Outcome::TransferFailed(error));
        assert!(matches!(effects.last(), Some(Effect::Fence(..))));

        let effects = rig.active(Event::FenceResult(Ok(())));
        assert!(matches!(&effects[0], Effect::WriteFailed(_)));
        assert_eq!(count(&effects, is_abort_put), 1);
        assert_eq!(slots(&rig), (0, 0, 0));
        assert_eq!(rig.services.local_counts().quarantined, 1);
        rig.retired(abort_answer());
        assert_eq!(slots(&rig), (0, 0, 0));
        assert_eq!(rig.services.local_counts().quarantined, 1);
    }

    #[test]
    fn accepted_commits_and_binds() {
        for copy_first in [false, true] {
            let mut rig = local_rig(PutRequestKind::Put);
            let proposal = proposal(&rig);
            let effects = if copy_first {
                assert!(rig.active(copied()).is_empty());
                rig.active(accepted(proposal))
            } else {
                assert!(rig.active(accepted(proposal)).is_empty());
                rig.active(copied())
            };
            // No remote write: the value is already in the slot.
            assert_commit(&effects, proposal.slot_ref());
            assert_eq!(slots(&rig), (1, 0, 0));

            let effects = rig.retired(commit_answer(CommitResponse::Committed {
                publish: Some(LocalPublish::new(
                    object_id(b"key"),
                    proposal.slot_ref(),
                    10,
                )),
            }));
            let stored = SlotBufferRef::new(proposal.slot_ref(), proposal.offset(), 10);
            assert_completed(&effects, Outcome::Stored(stored));
            assert_eq!(slots(&rig), (0, 1, 0));
        }

        // An upsert commits over its base version.
        let base = remote_slot(20).slot_ref();
        let mut upsert = local_rig(PutRequestKind::Upsert);
        let proposal = proposal(&upsert);
        upsert.step(accepted_update(proposal, base));
        let effects = upsert.active(copied());
        let [ManagerRequest::Commit(commit)] = manager_requests(&effects)[..] else {
            panic!("expected a commit, got {effects:?}");
        };
        assert_eq!(commit.base_version(), Some(base));
        upsert.retired(commit_answer(CommitResponse::Committed {
            publish: Some(LocalPublish::new(
                object_id(b"key"),
                proposal.slot_ref(),
                10,
            )),
        }));
        assert_eq!(slots(&upsert), (0, 1, 0));
    }

    #[test]
    fn accepted_cancelled_frees() {
        let mut rig = local_rig(PutRequestKind::Put);
        let proposal = proposal(&rig);
        rig.steps([accepted(proposal), copied()]);
        let effects = rig.retired(commit_answer(CommitResponse::Cancelled));
        assert_completed(&effects, Outcome::Cancelled);
        assert_local_free(&rig);
    }

    #[test]
    fn accepted_commit_rejected_aborts_then_frees() {
        let stale = CommitError::StaleReference;
        let mut rig = local_rig(PutRequestKind::Put);
        let proposal = proposal(&rig);
        rig.steps([accepted(proposal), copied()]);
        let effects = rig.active(commit_answer(CommitResponse::Rejected { error: stale }));
        assert_allocated_abort(
            &effects,
            proposal.slot_ref(),
            Outcome::CommitRejected(stale),
        );
        assert_eq!(slots(&rig), (1, 0, 0), "held until the abort's answer");
        assert!(rig.retired(abort_answer()).is_empty());
        assert_local_free(&rig);
    }

    #[test]
    fn accepted_failed_copy_aborts_allocated() {
        for copy_first in [false, true] {
            let mut rig = local_rig(PutRequestKind::Put);
            let proposal = proposal(&rig);
            if copy_first {
                let effects = rig.active(failed_copy());
                assert_completed(&effects, Outcome::CopyFailed(CopyError::CallbackFailed));
                let effects = rig.active(accepted(proposal));
                assert_eq!(effects.len(), 1, "{effects:?}");
                assert!(matches!(
                    manager_requests(&effects)[..],
                    [ManagerRequest::AbortPut(AbortPutRequest::Allocated { slot_ref, .. })]
                        if *slot_ref == proposal.slot_ref()
                ));
            } else {
                assert!(rig.active(accepted(proposal)).is_empty());
                let effects = rig.active(failed_copy());
                assert_allocated_abort(
                    &effects,
                    proposal.slot_ref(),
                    Outcome::CopyFailed(CopyError::CallbackFailed),
                );
            }
            assert_eq!(slots(&rig), (1, 0, 0));
            rig.retired(abort_answer());
            assert_local_free(&rig);
        }
    }

    #[test]
    fn accepted_put_with_base_version_aborts_with_the_slot() {
        let base = remote_slot(20).slot_ref();
        let mut rig = local_rig(PutRequestKind::Put);
        let proposal = proposal(&rig);
        assert!(rig.active(accepted_update(proposal, base)).is_empty());
        let effects = rig.active(copied());
        assert_allocated_abort(
            &effects,
            proposal.slot_ref(),
            Outcome::PutRejected(StartPutError::KeyAlreadyBound),
        );
        assert_eq!(slots(&rig), (1, 0, 0), "the Manager may still hold it");
        rig.retired(abort_answer());
        assert_local_free(&rig);
    }

    /// A PUT whose accepted slot is held in `Aborting`.
    fn aborting_with_slot() -> Rig<PutOperation> {
        let mut rig = local_rig(PutRequestKind::Put);
        let proposal = proposal(&rig);
        rig.steps([accepted(proposal), failed_copy()]);
        assert_eq!(slots(&rig), (1, 0, 0));
        rig
    }

    #[test]
    fn aborting_not_found_frees() {
        let mut rig = aborting_with_slot();
        assert!(
            rig.retired(abort_rejected(AbortPutError::NotFound))
                .is_empty()
        );
        assert_local_free(&rig);
    }

    #[test]
    fn aborting_internal_orphans() {
        let mut rig = aborting_with_slot();
        assert!(
            rig.retired(abort_rejected(AbortPutError::Internal))
                .is_empty()
        );
        assert_eq!(slots(&rig), (0, 0, 1));
    }

    #[test]
    fn aborting_session_expired_orphans() {
        let mut rig = aborting_with_slot();
        let effects = rig.retired(abort_rejected(AbortPutError::SessionExpired));
        assert!(effects.is_empty(), "the result was already sent");
        assert_eq!(slots(&rig), (0, 0, 1));
    }

    #[test]
    fn manager_lost_while_committing_orphans() {
        let mut rig = local_rig(PutRequestKind::Put);
        let proposal = proposal(&rig);
        rig.steps([accepted(proposal), copied()]);
        assert_lost(&rig.retired(Event::ManagerSessionLost));
        assert_eq!(slots(&rig), (0, 0, 1));

        let mut aborting = aborting_with_slot();
        assert!(aborting.retired(Event::ManagerSessionLost).is_empty());
        assert_eq!(slots(&aborting), (0, 0, 1));
    }

    #[test]
    fn teardown_while_proposed_waits_for_copy() {
        // Once both teardown and copy_done have arrived, the connector reply is
        // sent at once while a pending StartPut answer is still awaited.
        for copy_first in [false, true] {
            let mut accepted_late = local_rig(PutRequestKind::Put);
            let proposal = proposal(&accepted_late);
            if copy_first {
                assert!(accepted_late.active(copied()).is_empty());
                assert_completed(
                    &accepted_late.active(Event::SessionTeardown),
                    Outcome::Aborted,
                );
            } else {
                assert!(accepted_late.active(Event::SessionTeardown).is_empty());
                assert_completed(&accepted_late.active(copied()), Outcome::Aborted);
            }
            assert_eq!(slots(&accepted_late), (1, 0, 0));
            let effects = accepted_late.active(accepted(proposal));
            assert_eq!(effects.len(), 1, "{effects:?}");
            assert!(matches!(
                manager_requests(&effects)[..],
                [ManagerRequest::AbortPut(AbortPutRequest::Allocated { slot_ref, .. })]
                    if *slot_ref == proposal.slot_ref()
            ));
            assert_eq!(slots(&accepted_late), (1, 0, 0));
            accepted_late.retired(abort_answer());
            assert_local_free(&accepted_late);
        }

        // Rejections, grants and invalid updates on a torn-down session report
        // Aborted once the copy ends and clean up the slot/reservation.
        let rejection = StartPutError::NoEligibleSegment;
        let mut rejected_slot = local_rig(PutRequestKind::Put);
        rejected_slot.step(Event::SessionTeardown);
        assert!(rejected_slot.active(rejected(rejection)).is_empty());
        assert_eq!(slots(&rejected_slot), (1, 0, 0));
        let effects = rejected_slot.retired(copied());
        assert_completed(&effects, Outcome::Aborted);
        assert_local_free(&rejected_slot);

        let slot = remote_slot(10);
        let base = remote_slot(20).slot_ref();
        let mut invalid_update = local_rig(PutRequestKind::Put);
        invalid_update.step(Event::SessionTeardown);
        assert!(invalid_update.active(update(slot, base)).is_empty());
        let effects = invalid_update.active(copied());
        assert_allocated_abort(&effects, slot.slot_ref(), Outcome::Aborted);
        assert_local_free(&invalid_update);
        invalid_update.retired(abort_answer());

        // A refused placement takes today's teardown path with the Local
        // source: no write, the slot freed at the copy report.
        let mut refused = local_rig(PutRequestKind::Put);
        refused.services.seed_peer(slot);
        refused.step(Event::SessionTeardown);
        assert!(refused.active(placed(slot)).is_empty());
        assert_eq!(slots(&refused), (1, 0, 0));
        let effects = refused.active(copied());
        assert_allocated_abort(&effects, slot.slot_ref(), Outcome::Aborted);
        assert_eq!(count(&effects, |e| matches!(e, Effect::Transfer(..))), 0);
        assert_local_free(&refused);
    }

    #[test]
    fn failed_copy_wins_over_start_put_refusals() {
        let rejection = StartPutError::NoEligibleSegment;
        for copy in [
            (
                Event::CopyDone(CopyOutcome::NotStarted),
                Outcome::CopyNotStarted,
            ),
            (
                Event::CopyDone(CopyOutcome::ConnectorExited),
                Outcome::Aborted,
            ),
            (
                failed_copy(),
                Outcome::CopyFailed(CopyError::CallbackFailed),
            ),
        ] {
            let mut rejected_failed = local_rig(PutRequestKind::Put);
            rejected_failed.step(rejected(rejection));
            let effects = rejected_failed.retired(copy.0);
            assert_completed(&effects, copy.1);
            assert_local_free(&rejected_failed);
        }
        let mut grant_failed = local_rig(PutRequestKind::Put);
        grant_failed.step(grant());
        let effects = grant_failed.active(failed_copy());
        assert_completed(&effects, Outcome::CopyFailed(CopyError::CallbackFailed));
        assert_local_free(&grant_failed);
        grant_failed.retired(abort_answer());

        let slot = remote_slot(10);
        let base = remote_slot(20).slot_ref();
        for accepted in [false, true] {
            let mut invalid_failed = local_rig(PutRequestKind::Put);
            let answer = if accepted {
                accepted_update(proposal(&invalid_failed), base)
            } else {
                update(slot, base)
            };
            invalid_failed.step(answer);
            let effects = invalid_failed.active(failed_copy());
            assert_completed(&effects, Outcome::CopyFailed(CopyError::CallbackFailed));
            if accepted {
                assert_eq!(slots(&invalid_failed), (1, 0, 0));
                invalid_failed.retired(abort_answer());
            }
            assert_local_free(&invalid_failed);
        }
    }

    #[test]
    fn teardown_after_acceptance_aborts_after_copy() {
        let mut rig = local_rig(PutRequestKind::Put);
        let proposal = proposal(&rig);
        assert!(rig.active(accepted(proposal)).is_empty());
        assert!(rig.active(Event::SessionTeardown).is_empty());
        assert_eq!(slots(&rig), (1, 0, 0));

        let effects = rig.active(copied());
        assert_allocated_abort(&effects, proposal.slot_ref(), Outcome::Aborted);
        assert_eq!(slots(&rig), (1, 0, 0));
        rig.retired(abort_answer());
        assert_local_free(&rig);
    }

    #[test]
    fn manager_lost_while_proposed_pending_orphans_after_copy() {
        for (copy, expected) in [
            (copied(), Outcome::ManagerSessionLost),
            (
                Event::CopyDone(CopyOutcome::NotStarted),
                Outcome::CopyNotStarted,
            ),
            (
                failed_copy(),
                Outcome::CopyFailed(CopyError::CallbackFailed),
            ),
        ] {
            let mut rig = local_rig(PutRequestKind::Put);
            assert!(rig.active(Event::ManagerSessionLost).is_empty());
            assert_eq!(slots(&rig), (1, 0, 0));
            assert_completed(&rig.retired(copy), expected);
            assert_eq!(slots(&rig), (0, 0, 1));
        }

        // The copy ended first: a good copy waits for the loss, while an
        // unstarted copy finishes its reply at once and the loss orphans.
        let mut copy_first = local_rig(PutRequestKind::Put);
        assert!(copy_first.active(copied()).is_empty());
        assert_completed(
            &copy_first.retired(Event::ManagerSessionLost),
            Outcome::ManagerSessionLost,
        );
        assert_eq!(slots(&copy_first), (0, 0, 1));

        let mut unstarted_first = local_rig(PutRequestKind::Put);
        assert_completed(
            &unstarted_first.active(Event::CopyDone(CopyOutcome::NotStarted)),
            Outcome::CopyNotStarted,
        );
        assert!(
            unstarted_first
                .retired(Event::ManagerSessionLost)
                .is_empty()
        );
        assert_eq!(slots(&unstarted_first), (0, 0, 1));

        // Session teardown plus a successful copy reports Aborted, in either order.
        for loss_first in [true, false] {
            let mut rig = local_rig(PutRequestKind::Put);
            assert!(rig.active(Event::SessionTeardown).is_empty());
            if loss_first {
                assert!(rig.active(Event::ManagerSessionLost).is_empty());
                assert_completed(&rig.retired(copied()), Outcome::Aborted);
            } else {
                assert_completed(&rig.active(copied()), Outcome::Aborted);
                assert!(rig.retired(Event::ManagerSessionLost).is_empty());
            }
            assert_eq!(slots(&rig), (0, 0, 1));
        }

        // An accepted slot, and one accepted for a bound key, may still be
        // bound by the Manager.
        let base = remote_slot(20).slot_ref();
        for bound_key in [false, true] {
            for (copy, expected) in [
                (
                    copied(),
                    if bound_key {
                        Outcome::PutRejected(StartPutError::KeyAlreadyBound)
                    } else {
                        Outcome::ManagerSessionLost
                    },
                ),
                (
                    Event::CopyDone(CopyOutcome::NotStarted),
                    Outcome::CopyNotStarted,
                ),
            ] {
                let mut rig = local_rig(PutRequestKind::Put);
                let proposal = proposal(&rig);
                rig.step(if bound_key {
                    accepted_update(proposal, base)
                } else {
                    accepted(proposal)
                });
                assert!(rig.active(Event::ManagerSessionLost).is_empty());
                assert_completed(&rig.retired(copy), expected);
                assert_eq!(slots(&rig), (0, 0, 1));
            }
        }
    }

    #[test]
    fn an_answer_after_manager_loss_is_ignored() {
        // The shard drops such answers; the PUT treats one as never come.
        let mut rig = local_rig(PutRequestKind::Put);
        assert!(rig.active(Event::ManagerSessionLost).is_empty());
        let rejection = StartPutError::InsufficientCapacity;
        assert!(rig.active(rejected(rejection)).is_empty());
        assert_lost(&rig.retired(copied()));
        assert_eq!(slots(&rig), (0, 0, 1));
    }

    #[test]
    fn manager_lost_after_rejection_frees() {
        let rejection = StartPutError::InsufficientCapacity;
        let slot = remote_slot(10);
        let base = remote_slot(20).slot_ref();
        for (answer, outcome) in [
            (rejected(rejection), Outcome::PutRejected(rejection)),
            (grant(), Outcome::ManagerSessionLost),
            (
                update(slot, base),
                Outcome::PutRejected(StartPutError::KeyAlreadyBound),
            ),
            (placed(slot), Outcome::ManagerSessionLost),
        ] {
            let mut rig = local_rig(PutRequestKind::Put);
            rig.services.seed_peer(slot);
            assert!(rig.active(answer).is_empty());
            assert!(rig.active(Event::ManagerSessionLost).is_empty());
            assert_eq!(slots(&rig), (1, 0, 0));
            let effects = rig.retired(copied());
            assert_completed(&effects, outcome);
            assert!(manager_requests(&effects).is_empty());
            assert_local_free(&rig);
        }
    }

    #[test]
    fn committed_local_put_emits_publish_local() {
        for kind in [PutRequestKind::Put, PutRequestKind::Upsert] {
            let mut rig = local_rig(kind);
            let proposal = proposal(&rig);
            let admission = match kind {
                PutRequestKind::Put => accepted(proposal),
                PutRequestKind::Upsert => accepted_update(proposal, remote_slot(20).slot_ref()),
            };
            rig.steps([admission, copied()]);

            let publish = LocalPublish::new(object_id(b"key"), proposal.slot_ref(), 10);
            let effects = rig.retired(commit_answer(CommitResponse::Committed {
                publish: Some(publish.clone()),
            }));
            let stored = SlotBufferRef::new(proposal.slot_ref(), proposal.offset(), 10);
            assert!(
                matches!(
                    &effects[..],
                    [
                        Effect::PublishLocal(emitted),
                        Effect::Reply(ConnectorReply::Completed(Outcome::Stored(reported))),
                    ] if *emitted == publish && *reported == stored
                ),
                "expected PublishLocal before Completed(Stored), got {effects:?}"
            );
            assert_eq!(slots(&rig), (0, 1, 0));
        }
    }

    #[test]
    fn contradictory_commit_response_orphans_local_slot_and_fails_session() {
        // (a) Accepted Local PUT with absent LocalPublish or mismatched
        // SlotRef, ObjectId, or value_length orphans the uncertain slot and
        // reports ManagerSessionLost without emitting PublishLocal or Stored.
        let bad_publications: [fn(SlotRef) -> Option<LocalPublish>; 4] = [
            |_| None,
            |_| {
                Some(LocalPublish::new(
                    object_id(b"key"),
                    remote_slot(10).slot_ref(),
                    10,
                ))
            },
            |slot_ref| Some(LocalPublish::new(object_id(b"other"), slot_ref, 10)),
            |slot_ref| Some(LocalPublish::new(object_id(b"key"), slot_ref, 11)),
        ];
        for bad_publish in bad_publications {
            let mut rig = local_rig(PutRequestKind::Put);
            let proposal = proposal(&rig);
            rig.steps([accepted(proposal), copied()]);

            let effects = rig.retired(commit_answer(CommitResponse::Committed {
                publish: bad_publish(proposal.slot_ref()),
            }));
            assert!(
                matches!(
                    &effects[..],
                    [Effect::Reply(ConnectorReply::Completed(
                        Outcome::ManagerSessionLost
                    ))]
                ),
                "expected only Completed(ManagerSessionLost), got {effects:?}"
            );
            assert_eq!(slots(&rig), (0, 0, 1));
        }

        // (b) Global PUT receiving Some(publish) reports ManagerSessionLost
        // instead of Stored.
        let slot = remote_slot(10);
        let mut global = published(slot);
        global.steps([copied(), transferred()]);
        let effects = global.retired(commit_answer(CommitResponse::Committed {
            publish: Some(LocalPublish::new(object_id(b"key"), slot.slot_ref(), 10)),
        }));
        assert!(
            matches!(
                &effects[..],
                [Effect::Reply(ConnectorReply::Completed(
                    Outcome::ManagerSessionLost
                ))]
            ),
            "expected only Completed(ManagerSessionLost), got {effects:?}"
        );
    }
}
