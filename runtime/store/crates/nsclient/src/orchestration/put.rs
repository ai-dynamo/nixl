// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The PUT and upsert state machine.
//!
//! A PUT asks the Manager where to place the value, publishes a staging buffer
//! to the connector, writes the staged value into the placed slot after the
//! connector's copy, and commits. Each state owns exactly the resources valid
//! in it, and a transition either passes a resource on or releases it.
//!
//! Only Global placements are handled: a Local placement needs a local segment,
//! which this NSClient does not host yet.

use std::mem;

use nixl_store_types::internal::{
    AbortPutError, AbortPutRequest, AbortPutResponse, CommitRequest, CommitResponse, ObjectId,
    Placement, PutIpcRequest, PutRequestKind, RequestSeq, SlotBufferRef, SlotRef, StartPutError,
    StartPutRequest, StartPutResponse, WriteFailed, WriteFailureReason,
};
use tracing::{debug, error, trace, warn};

use super::{
    ConnectorReply, CopyOutcome, Event, ManagerRequest, ManagerResponse, OperationPermit,
    OperationRef, Outcome, RemoteTransfer, ResolvedPeer, StagingBuffer, StepContext, TransferPlan,
};

/// The slot the Manager placed the value in, and what its admission fixed.
#[derive(Debug)]
struct Placed {
    buffer: SlotBufferRef,
    /// The version an update replaces; `None` when the key is new.
    base_version: Option<SlotRef>,
    /// The sequence of the `StartPut` that admitted the write.
    request_seq: RequestSeq,
}

/// Known, pending, or failed metadata of the placed segment.
#[derive(Debug)]
enum PeerState {
    Pending,
    Ready(ResolvedPeer),
    Failed(Outcome),
}

/// Where a PUT is, with what it holds in that state.
#[derive(Debug)]
enum PutState {
    /// Waits for the `StartPut` answer.
    Admitting,
    /// Waits in the staging queue.
    AwaitingStaging { placed: Placed },
    /// Staging is published; waits for the connector's copy.
    CopyingStaging {
        placed: Placed,
        staging: StagingBuffer,
        peer: PeerState,
    },
    /// The copy ended; waits for the peer metadata.
    ResolvingPeer {
        placed: Placed,
        staging: StagingBuffer,
    },
    /// Waits for the remote write from staging.
    Writing {
        placed: Placed,
        staging: StagingBuffer,
        peer: ResolvedPeer,
    },
    /// Waits for the transfer engine to cut off the failed endpoint.
    Fencing {
        placed: Placed,
        staging: StagingBuffer,
        reason: WriteFailureReason,
    },
    /// Waits for the `Commit` answer.
    Committing { placed: Placed },
    /// Waits for the `AbortPut` answer.
    Aborting,
    /// Owns nothing and expects nothing.
    Retired,
}

impl PutState {
    /// Returns the name of the state, for logs.
    const fn name(&self) -> &'static str {
        match self {
            Self::Admitting => "Admitting",
            Self::AwaitingStaging { .. } => "AwaitingStaging",
            Self::CopyingStaging { .. } => "CopyingStaging",
            Self::ResolvingPeer { .. } => "ResolvingPeer",
            Self::Writing { .. } => "Writing",
            Self::Fencing { .. } => "Fencing",
            Self::Committing { .. } => "Committing",
            Self::Aborting => "Aborting",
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
    /// return `ValueTooLarge` without contacting the Manager.
    pub fn start(
        operation: OperationRef,
        request: &PutIpcRequest,
        kind: PutRequestKind,
        permit: OperationPermit,
        ctx: &mut StepContext,
    ) -> Result<Self, Outcome> {
        // All supported placements use staging. Revisit this check when the
        // direct-to-local-slot path is implemented.
        if request.value_length() > ctx.staging().maximum_length() {
            return Err(Outcome::ValueTooLarge);
        }
        let object_id = request.object_id().clone();
        let start = match kind {
            PutRequestKind::Put => {
                StartPutRequest::new(object_id.clone(), request.value_length(), None)
            }
            PutRequestKind::Upsert => {
                StartPutRequest::new_upsert(object_id.clone(), request.value_length(), None)
            }
        };
        ctx.send_to_manager(ManagerRequest::StartPut(start));
        Ok(Self {
            operation,
            object_id,
            value_length: request.value_length(),
            kind,
            completed: false,
            closed: false,
            manager_lost: false,
            state: PutState::Admitting,
            _permit: permit,
        })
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
            (PutState::AwaitingStaging { placed }, Event::StagingAvailable) => {
                match ctx.retry_staging() {
                    Some(staging) => self.publish(ctx, placed, staging),
                    None => PutState::AwaitingStaging { placed },
                }
            }
            (PutState::AwaitingStaging { placed }, Event::StagingDeadline) => {
                ctx.cancel_staging_wait();
                self.begin_abort(ctx, &placed, Outcome::StagingExhausted)
            }
            (
                PutState::CopyingStaging {
                    placed,
                    staging,
                    peer: PeerState::Pending,
                },
                Event::ManagerResponse(_, ManagerResponse::StableMetadataQuery(response)),
            ) => {
                let answer = ctx.peers().on_answer(
                    placed.buffer.segment_ref(),
                    placed.buffer.pool_epoch(),
                    response,
                );
                PutState::CopyingStaging {
                    placed,
                    staging,
                    peer: answer.map_or_else(PeerState::Failed, PeerState::Ready),
                }
            }
            (
                PutState::CopyingStaging {
                    placed,
                    staging,
                    peer,
                },
                Event::CopyDone(outcome),
            ) => self.on_copy_done(ctx, placed, staging, peer, outcome),
            (
                PutState::ResolvingPeer { placed, staging },
                Event::ManagerResponse(_, ManagerResponse::StableMetadataQuery(response)),
            ) => match ctx.peers().on_answer(
                placed.buffer.segment_ref(),
                placed.buffer.pool_epoch(),
                response,
            ) {
                Ok(peer) => self.start_write(ctx, placed, staging, peer),
                Err(failure) => {
                    ctx.release_staging(staging);
                    self.begin_abort(ctx, &placed, failure)
                }
            },
            (
                PutState::Writing {
                    placed,
                    staging,
                    peer,
                },
                Event::TransferResult(result),
            ) => {
                match result {
                    Ok(()) if self.manager_lost => {
                        ctx.release_staging(staging);
                        self.finish(ctx, Outcome::ManagerSessionLost);
                        PutState::Retired
                    }
                    Ok(()) if self.closed => {
                        ctx.release_staging(staging);
                        self.begin_abort(ctx, &placed, Outcome::Aborted)
                    }
                    Ok(()) => {
                        ctx.release_staging(staging);
                        self.commit(ctx, placed)
                    }
                    Err(reason) => {
                        let Ok(write_failure) = WriteFailureReason::try_from(reason) else {
                            // PeerFenced proves no write was posted. The
                            // connector's copy ended before submission.
                            ctx.release_staging(staging);
                            return self.begin_abort(ctx, &placed, Outcome::TransferFailed(reason));
                        };
                        self.finish(ctx, Outcome::TransferFailed(reason));
                        // Keep staging pinned while blocking new transfers;
                        // fencing cannot prove the abandoned write stopped.
                        ctx.fence(peer);
                        PutState::Fencing {
                            placed,
                            staging,
                            reason: write_failure,
                        }
                    }
                }
            }
            (
                PutState::Fencing {
                    placed,
                    staging,
                    reason,
                },
                Event::FenceResult(_),
            ) => {
                // Even a successful fence only blocks new transfers. The
                // abandoned write may still read this source buffer.
                // A future fence that proves all outstanding accesses ended
                // can release staging instead of quarantining it.
                warn!(
                    ipc_session = self.operation.session_id().get(),
                    operation = self.operation.operation_id().get(),
                    range = ?staging.range(),
                    write_failure = ?reason,
                    "PUT write failed and may still read its staging; quarantining it"
                );
                ctx.staging().quarantine(staging);
                if !self.manager_lost {
                    ctx.write_failed(WriteFailed::new(placed.buffer.slot_ref(), reason));
                }
                self.begin_abort(ctx, &placed, Outcome::TransferFailed(reason.into()))
            }
            (
                PutState::Committing { placed },
                Event::ManagerResponse(_, ManagerResponse::Commit(response)),
            ) => {
                let outcome = match response {
                    CommitResponse::Committed { .. } => Outcome::Stored(placed.buffer),
                    CommitResponse::Cancelled => Outcome::Cancelled,
                    // The Manager may keep the admission after refusing the
                    // commit, which would block every later write of the key.
                    CommitResponse::Rejected { error } => {
                        return self.begin_abort(ctx, &placed, Outcome::CommitRejected(error));
                    }
                };
                self.finish(ctx, outcome);
                PutState::Retired
            }
            (
                PutState::Aborting,
                Event::ManagerResponse(request_seq, ManagerResponse::AbortPut(response)),
            ) => {
                match response {
                    AbortPutResponse::Aborted => {}
                    AbortPutResponse::Rejected {
                        error: AbortPutError::NotFound,
                    } => debug!(
                        request_seq = request_seq.get(),
                        "AbortPut found no matching mutation or placement"
                    ),
                    AbortPutResponse::Rejected {
                        error: AbortPutError::SessionExpired,
                    } => {
                        warn!(
                            ipc_session = operation.session_id().get(),
                            operation = operation.operation_id().get(),
                            request_seq = request_seq.get(),
                            "AbortPut rejected an expired Manager session"
                        );
                        return self.on_manager_lost(ctx, PutState::Aborting);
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

    /// Handles the Manager's admission answer.
    fn on_start_put_response(
        &mut self,
        ctx: &mut StepContext,
        request_seq: RequestSeq,
        response: StartPutResponse,
    ) -> PutState {
        let (placement, base_version) = match response {
            StartPutResponse::Rejected { error } => {
                let error = self.rejection(error);
                self.finish(ctx, Outcome::PutRejected(error));
                return PutState::Retired;
            }
            StartPutResponse::Put { placement } => (placement, None),
            StartPutResponse::Update {
                placement,
                base_version,
            } => (placement, Some(base_version)),
        };
        let buffer = match placement {
            Placement::Global { buffer } => buffer,
            Placement::Local { .. } => {
                // TODO: handle Local placements (a Local segment granted
                // without a slot); NSClient does not support them yet.
                let request = AbortPutRequest::Reserved {
                    object_id: self.object_id.clone(),
                    mutation_request_seq: request_seq,
                };
                ctx.send_to_manager(ManagerRequest::AbortPut(request));
                self.finish(ctx, Outcome::PutRejected(StartPutError::Internal));
                return PutState::Aborting;
            }
            Placement::LocalAccepted { buffer } => {
                // NSClient sends no Local proposal yet, and the Manager
                // connection fails before delivering an accepted one. If one
                // gets here regardless, cancel its slot.
                let placed = Placed {
                    buffer,
                    base_version,
                    request_seq,
                };
                return self.begin_abort(
                    ctx,
                    &placed,
                    Outcome::PutRejected(StartPutError::Internal),
                );
            }
        };
        let placed = Placed {
            buffer,
            base_version,
            request_seq,
        };
        if self.completed {
            // The session ended while the Manager was answering.
            return self.begin_abort(ctx, &placed, Outcome::Aborted);
        }
        if base_version.is_some() && self.kind == PutRequestKind::Put {
            return self.begin_abort(
                ctx,
                &placed,
                Outcome::PutRejected(StartPutError::KeyAlreadyBound),
            );
        }
        match ctx.acquire_staging(self.value_length) {
            Ok(Some(staging)) => self.publish(ctx, placed, staging),
            Ok(None) => PutState::AwaitingStaging { placed },
            Err(outcome) => self.begin_abort(ctx, &placed, outcome),
        }
    }

    /// Publishes staging to the connector and looks up the placed segment's
    /// metadata while the connector copies.
    fn publish(
        &mut self,
        ctx: &mut StepContext,
        placed: Placed,
        staging: StagingBuffer,
    ) -> PutState {
        ctx.reply(ConnectorReply::ToStore(staging.range()));
        let peer = ctx
            .find_peer(placed.buffer)
            .map_or(PeerState::Pending, PeerState::Ready);
        PutState::CopyingStaging {
            placed,
            staging,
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
        staging: StagingBuffer,
        peer: PeerState,
        outcome: CopyOutcome,
    ) -> PutState {
        let end = outcome
            .failure()
            .or_else(|| self.closed.then_some(Outcome::Aborted))
            .or_else(|| self.manager_lost.then_some(Outcome::ManagerSessionLost));
        if let Some(outcome) = end {
            ctx.release_staging(staging);
            return self.begin_abort(ctx, &placed, outcome);
        }
        match peer {
            PeerState::Ready(peer) => self.start_write(ctx, placed, staging, peer),
            PeerState::Pending => PutState::ResolvingPeer { placed, staging },
            PeerState::Failed(failure) => {
                ctx.release_staging(staging);
                self.begin_abort(ctx, &placed, failure)
            }
        }
    }

    /// Submits the remote write of the staged value.
    fn start_write(
        &mut self,
        ctx: &mut StepContext,
        placed: Placed,
        staging: StagingBuffer,
        peer: ResolvedPeer,
    ) -> PutState {
        let plan = RemoteTransfer {
            staging: staging.range(),
            slot: placed.buffer,
            peer: peer.clone(),
        };
        ctx.submit_transfer(TransferPlan::Write(plan));
        PutState::Writing {
            placed,
            staging,
            peer,
        }
    }

    /// Asks the Manager to commit the written value.
    fn commit(&mut self, ctx: &mut StepContext, placed: Placed) -> PutState {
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
        PutState::Committing { placed }
    }

    /// Handles the end of the operation's session.
    ///
    /// A published buffer stays pinned until the connector reports its copy.
    /// A submitted write is awaited; on success its placement is aborted instead
    /// of committed. A commit already sent is allowed to finish.
    fn on_teardown(&mut self, ctx: &mut StepContext, state: PutState) -> PutState {
        self.closed = true;
        match state {
            PutState::Admitting => {
                self.finish(ctx, Outcome::Aborted);
                // Wait for the placement answer so it can still be cancelled.
                PutState::Admitting
            }
            PutState::AwaitingStaging { placed } => {
                ctx.cancel_staging_wait();
                self.begin_abort(ctx, &placed, Outcome::Aborted)
            }
            PutState::ResolvingPeer { placed, staging } => {
                // The copy ended and no write was submitted: give up the put.
                ctx.release_staging(staging);
                self.begin_abort(ctx, &placed, Outcome::Aborted)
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
    /// be cancelled; both then end without a commit.
    fn on_manager_lost(&mut self, ctx: &mut StepContext, state: PutState) -> PutState {
        self.manager_lost = true;
        match state {
            PutState::CopyingStaging { .. }
            | PutState::Writing { .. }
            | PutState::Fencing { .. }
            | PutState::Retired => return state,
            PutState::AwaitingStaging { .. } => {
                ctx.cancel_staging_wait();
            }
            PutState::ResolvingPeer { staging, .. } => {
                ctx.release_staging(staging);
            }
            // No answer to the outstanding request will come.
            PutState::Admitting | PutState::Committing { .. } | PutState::Aborting => {}
        }
        self.finish(ctx, Outcome::ManagerSessionLost);
        PutState::Retired
    }

    /// Cancels the placement at the Manager and reports `outcome`.
    fn begin_abort(
        &mut self,
        ctx: &mut StepContext,
        placed: &Placed,
        outcome: Outcome,
    ) -> PutState {
        if self.manager_lost {
            // The deployment stops; no automatic reclamation is assumed.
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
        PutState::Aborting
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
        CommitError, CopyError, StableMetadataQueryRpcError, TransferError,
    };

    use super::*;
    use crate::orchestration::test_support::{
        Rig, SESSION, Services, assert_completed, block_staging, completed, copied, count,
        manager_event, metadata_event, object_id, operation, placed, refused_metadata_event,
        remote_slot, staging_is_free, transferred,
    };
    use crate::orchestration::{Effect, Outcome};

    /// Starts a PUT of `length` bytes.
    fn rig(kind: PutRequestKind, length: u64) -> Rig<PutOperation> {
        let services = Services::new(1);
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
        assert_eq!(write.staging, *range);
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
}
