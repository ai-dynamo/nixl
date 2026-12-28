// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The GET state machine.
//!
//! When the shard holds an unfenced Local binding whose slot can be pinned, a
//! GET publishes the Local slot directly to the connector without contacting
//! the Manager or taking staging. Otherwise it asks the Manager where the
//! value is, reads it from the remote slot into local staging, and publishes
//! the staging buffer to the connector for its copy. Each state owns exactly
//! the resources valid in it, and a transition either passes a resource on or
//! releases it.

use std::mem;

use nixl_store_types::internal::{
    AcquireSeqNum, CompletionRecord, GetIpcRequest, SlotBufferRef, SlotRef, StartGetError,
    StartGetRequest, StartGetResponse, TransferError,
};
use tracing::{trace, warn};

use super::{
    CompletionCredit, ConnectorReply, Event, ManagerRequest, ManagerResponse, OperationPermit,
    OperationRef, Outcome, PendingCompletion, RemoteTransfer, ResolvedPeer, StagingBuffer,
    StepContext, TransferPlan,
};
use crate::{LocalAcquire, LocalPin};

/// What a GET holds from the moment the Manager acquired the value: the
/// acquisition to release by queueing it as a GET completion, and the slot to read.
#[derive(Debug)]
struct AcquiredSlot {
    acquisition: PendingCompletion,
    source: SlotBufferRef,
}

/// Where a GET is, with what it holds in that state.
#[derive(Debug)]
enum GetState {
    /// Waits for the `StartGet` answer.
    Acquiring {
        acquire_seq: AcquireSeqNum,
        credit: CompletionCredit,
    },
    /// Waits for the metadata of the source's segment.
    ResolvingPeer { acquired: AcquiredSlot },
    /// Waits in the staging queue.
    AwaitingStaging {
        acquired: AcquiredSlot,
        peer: ResolvedPeer,
    },
    /// Waits for the remote read into staging.
    Reading {
        acquisition: PendingCompletion,
        staging: StagingBuffer,
    },
    /// Waits for the connector to copy out of staging.
    CopyingStaging { staging: StagingBuffer },
    /// Waits for the connector to copy out of a pinned Local slot.
    CopyingLocal { pin: LocalPin },
    /// Owns nothing and expects nothing.
    Retired,
}

impl GetState {
    /// Returns the name of the state, for logs.
    const fn name(&self) -> &'static str {
        match self {
            Self::Acquiring { .. } => "Acquiring",
            Self::ResolvingPeer { .. } => "ResolvingPeer",
            Self::AwaitingStaging { .. } => "AwaitingStaging",
            Self::Reading { .. } => "Reading",
            Self::CopyingStaging { .. } => "CopyingStaging",
            Self::CopyingLocal { .. } => "CopyingLocal",
            Self::Retired => "Retired",
        }
    }
}

/// One GET, from admission to retirement.
#[derive(Debug)]
pub struct GetOperation {
    operation: OperationRef,
    capacity: u64,
    /// Whether the connector has been sent its one `Completed` reply.
    completed: bool,
    state: GetState,
    /// The operation's admission slot, returned when the operation is dropped.
    _permit: OperationPermit,
}

impl GetOperation {
    /// Starts a GET, serving a pinned Local slot directly when `local_slot`
    /// hits in [`LocalSlots`](crate::LocalSlots) and otherwise asking the
    /// Manager to acquire the value.
    ///
    /// `permit` and `credit` come from admission. A Local hit returns `credit`
    /// at once without consuming an acquisition number or contacting the
    /// Manager; a Local capacity mismatch returns `BufferTooSmall` without
    /// pinning. On the Manager path, returns `GetRejected` with `Internal`,
    /// without contacting the Manager, once no acquisition number is left.
    pub fn start(
        operation: OperationRef,
        request: &GetIpcRequest,
        local_slot: Option<SlotRef>,
        permit: OperationPermit,
        credit: CompletionCredit,
        ctx: &mut StepContext,
    ) -> Result<Self, Outcome> {
        if let Some(slot_ref) = local_slot {
            match ctx
                .local_slots()
                .acquire_local(slot_ref, request.buffer_capacity())
            {
                LocalAcquire::Pinned(pin) => {
                    drop(credit);
                    ctx.reply(ConnectorReply::FromStore(pin.range()));
                    return Ok(Self {
                        operation,
                        capacity: request.buffer_capacity(),
                        completed: false,
                        state: GetState::CopyingLocal { pin },
                        _permit: permit,
                    });
                }
                LocalAcquire::BufferTooSmall { required_length } => {
                    return Err(Outcome::BufferTooSmall(required_length));
                }
                LocalAcquire::Miss => {}
            }
        }
        let acquire_seq = ctx
            .next_acquire_seq()
            .ok_or(Outcome::GetRejected(StartGetError::Internal))?;
        let start = StartGetRequest::new(
            request.object_id().clone(),
            acquire_seq,
            request.buffer_capacity(),
        );
        ctx.send_to_manager(ManagerRequest::StartGet(start));
        Ok(Self {
            operation,
            capacity: request.buffer_capacity(),
            completed: false,
            state: GetState::Acquiring {
                acquire_seq,
                credit,
            },
            _permit: permit,
        })
    }

    /// Moves the GET forward by one event.
    ///
    /// An event the current state does not expect is logged and ignored.
    /// Returns whether the operation retired.
    pub fn step(&mut self, event: Event, ctx: &mut StepContext) -> bool {
        let state = mem::replace(&mut self.state, GetState::Retired);
        let from = state.name();
        self.state = self.transition(state, event, ctx);
        trace!(from, to = self.state.name(), "GET state transition");
        matches!(self.state, GetState::Retired)
    }

    /// Returns the state that `event` leads to from `state`.
    fn transition(&mut self, state: GetState, event: Event, ctx: &mut StepContext) -> GetState {
        let operation = self.operation;
        match (state, event) {
            (
                GetState::Acquiring {
                    acquire_seq,
                    credit,
                },
                Event::ManagerResponse(_, ManagerResponse::StartGet(response)),
            ) => match response {
                StartGetResponse::Rejected { error } => {
                    // Nothing was acquired, so there is no reference to release.
                    drop(credit);
                    self.finish(ctx, Outcome::GetRejected(error));
                    GetState::Retired
                }
                StartGetResponse::BufferTooSmall { required_length } => {
                    drop(credit);
                    self.finish(ctx, Outcome::BufferTooSmall(required_length));
                    GetState::Retired
                }
                StartGetResponse::Acquired { buffer } => {
                    let record = CompletionRecord::new(ctx.peer_id(), acquire_seq);
                    let acquired = AcquiredSlot {
                        acquisition: PendingCompletion { record, credit },
                        source: buffer,
                    };
                    if self.completed {
                        // The session ended while the Manager was answering.
                        ctx.queue_get_completion(acquired.acquisition);
                        return GetState::Retired;
                    }
                    self.on_acquired(ctx, acquired)
                }
            },
            (
                GetState::ResolvingPeer { acquired },
                Event::ManagerResponse(_, ManagerResponse::StableMetadataQuery(response)),
            ) => match ctx.peers().on_answer(
                acquired.source.segment_ref(),
                acquired.source.pool_epoch(),
                response,
            ) {
                Ok(peer) => self.acquire_staging(ctx, acquired, peer),
                Err(outcome) => self.fail(ctx, acquired, outcome),
            },
            (GetState::AwaitingStaging { acquired, peer }, Event::StagingAvailable) => {
                match ctx.retry_staging() {
                    Some(staging) => self.start_read(ctx, acquired, peer, staging),
                    None => GetState::AwaitingStaging { acquired, peer },
                }
            }
            (
                GetState::Reading {
                    acquisition,
                    staging,
                },
                Event::TransferResult(result),
            ) => {
                // The remote slot is no longer needed once the read ended.
                ctx.queue_get_completion(acquisition);
                match result {
                    Ok(()) if self.completed => {
                        // The session ended while reading: nothing is published.
                        ctx.release_staging(staging);
                        GetState::Retired
                    }
                    Ok(()) => {
                        ctx.reply(ConnectorReply::FromStore(staging.range()));
                        GetState::CopyingStaging { staging }
                    }
                    Err(error) => {
                        self.release_failed_read(ctx, staging, error);
                        self.finish(ctx, Outcome::TransferFailed(error));
                        GetState::Retired
                    }
                }
            }
            (GetState::CopyingStaging { staging }, Event::CopyDone(outcome)) => {
                // Staging goes back before the connector hears the result.
                let value_length = staging.range().length();
                ctx.release_staging(staging);
                self.finish(
                    ctx,
                    outcome.failure().unwrap_or(Outcome::Read(value_length)),
                );
                GetState::Retired
            }
            (GetState::CopyingLocal { pin }, Event::CopyDone(outcome)) => {
                let value_length = pin.range().length();
                ctx.local_slots().release_local(pin);
                self.finish(
                    ctx,
                    outcome.failure().unwrap_or(Outcome::Read(value_length)),
                );
                GetState::Retired
            }
            (GetState::AwaitingStaging { acquired, .. }, Event::StagingDeadline) => {
                ctx.cancel_staging_wait();
                self.fail(ctx, acquired, Outcome::StagingExhausted)
            }
            (state, Event::SessionTeardown) => {
                // A published buffer stays pinned until the connector reports.
                self.end_unpublished(ctx, state, Outcome::Aborted)
            }
            (GetState::Acquiring { .. }, Event::ManagerSessionLost) => {
                // Nothing was acquired, and no answer will come.
                self.finish(ctx, Outcome::ManagerSessionLost);
                GetState::Retired
            }
            (state, Event::ManagerSessionLost) => {
                // A read ends when its transfer result arrives, and a copy
                // under way finishes normally.
                self.end_unpublished(ctx, state, Outcome::ManagerSessionLost)
            }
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
                    "unexpected event for a GET; ignored"
                );
                state
            }
        }
    }

    /// Checks the acquired value against the caller and the staging, then
    /// looks up the peer that holds it.
    fn on_acquired(&mut self, ctx: &mut StepContext, acquired: AcquiredSlot) -> GetState {
        let value_length = acquired.source.length();
        // Defend against an Acquired reply that exceeds the requested capacity.
        if value_length > self.capacity {
            return self.fail(ctx, acquired, Outcome::BufferTooSmall(value_length));
        }
        if value_length > ctx.staging().maximum_length() {
            return self.fail(ctx, acquired, Outcome::ValueTooLarge);
        }
        match ctx.find_peer(acquired.source) {
            Some(peer) => self.acquire_staging(ctx, acquired, peer),
            None => GetState::ResolvingPeer { acquired },
        }
    }

    /// Takes staging for the read, or joins the staging queue.
    fn acquire_staging(
        &mut self,
        ctx: &mut StepContext,
        acquired: AcquiredSlot,
        peer: ResolvedPeer,
    ) -> GetState {
        match ctx.acquire_staging(acquired.source.length()) {
            Ok(Some(staging)) => self.start_read(ctx, acquired, peer, staging),
            Ok(None) => GetState::AwaitingStaging { acquired, peer },
            Err(outcome) => self.fail(ctx, acquired, outcome),
        }
    }

    /// Submits the remote read into `staging`.
    fn start_read(
        &mut self,
        ctx: &mut StepContext,
        acquired: AcquiredSlot,
        peer: ResolvedPeer,
        staging: StagingBuffer,
    ) -> GetState {
        let AcquiredSlot {
            acquisition,
            source,
        } = acquired;
        let plan = RemoteTransfer {
            local: staging.range(),
            slot: source,
            peer,
        };
        ctx.submit_transfer(TransferPlan::Read(plan));
        GetState::Reading {
            acquisition,
            staging,
        }
    }

    /// Ends the GET with `outcome` while no buffer is published to the
    /// connector.
    ///
    /// A GET still acquiring or reading is terminal now and retires when the
    /// answer or the transfer result arrives. A published buffer is left as it
    /// is, since only the connector's copy report can end it.
    fn end_unpublished(
        &mut self,
        ctx: &mut StepContext,
        state: GetState,
        outcome: Outcome,
    ) -> GetState {
        match state {
            GetState::Acquiring { .. } | GetState::Reading { .. } => {
                self.finish(ctx, outcome);
                state
            }
            GetState::ResolvingPeer { acquired } => self.fail(ctx, acquired, outcome),
            GetState::AwaitingStaging { acquired, .. } => {
                ctx.cancel_staging_wait();
                self.fail(ctx, acquired, outcome)
            }
            published => published,
        }
    }

    /// Ends the GET after acquisition: releases the reference and reports `outcome`.
    fn fail(
        &mut self,
        ctx: &mut StepContext,
        acquired: AcquiredSlot,
        outcome: Outcome,
    ) -> GetState {
        ctx.queue_get_completion(acquired.acquisition);
        self.finish(ctx, outcome);
        GetState::Retired
    }

    /// Gives back the staging of a failed read.
    ///
    /// Only a read refused before it was posted is known not to write the
    /// buffer. Any other failed read may still write it, so it is quarantined.
    fn release_failed_read(
        &self,
        ctx: &mut StepContext,
        staging: StagingBuffer,
        error: TransferError,
    ) {
        if error == TransferError::PeerFenced {
            ctx.release_staging(staging);
        } else {
            warn!(
                ipc_session = self.operation.session_id().get(),
                operation = self.operation.operation_id().get(),
                range = ?staging.range(),
                %error,
                "GET read failed and may still write its staging; quarantining it"
            );
            ctx.staging().quarantine(staging);
        }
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
    use nixl_store_types::internal::{CopyError, IpcBufferRef, StableMetadataQueryRpcError};

    use super::*;
    use crate::orchestration::test_support::{
        LOCAL_PEER, LOCAL_REGION, Rig, SESSION, SLOT_CAPACITY, Services, assert_completed,
        block_staging, completed, completion_count, copied, count, manager_event, metadata_event,
        object_id, operation, refused_metadata_event, remote_slot, staging_is_free, transferred,
    };
    use crate::orchestration::{CopyOutcome, Effect};

    /// Starts a GET with the given destination capacity.
    fn rig(capacity: u64) -> Rig<GetOperation> {
        let services = Services::new(1);
        let (permit, credit) = services.admission.admit_get(SESSION).unwrap();
        let request = GetIpcRequest::new(object_id(b"key"), capacity, CopySpec::Auto);
        Rig::new(operation(1), services, GetOperation::step, |ctx| {
            let get = GetOperation::start(operation(1), &request, None, permit, credit, ctx)
                .expect("an acquisition number is left");
            (get, false)
        })
    }

    /// A GET of a 10-byte value with its peer cached, up to the remote read.
    fn reading(slot: SlotBufferRef) -> Rig<GetOperation> {
        let mut rig = rig(100);
        rig.services.seed_peer(slot);
        rig.step(acquired(slot));
        rig
    }

    /// A GET whose read finished, so staging is published to the connector.
    fn published(slot: SlotBufferRef) -> Rig<GetOperation> {
        let mut rig = reading(slot);
        rig.step(transferred());
        rig
    }

    fn acquired(slot: SlotBufferRef) -> Event {
        manager_event(ManagerResponse::StartGet(StartGetResponse::Acquired {
            buffer: slot,
        }))
    }

    fn is_read(effects: &[Effect]) -> bool {
        matches!(effects, [Effect::Transfer(TransferPlan::Read(_))])
    }

    #[test]
    fn a_get_reads_into_staging_and_publishes_it() {
        let slot = remote_slot(40);
        let mut rig = rig(40);
        rig.services.seed_peer(slot);
        assert!(matches!(
            &rig.started[0],
            Effect::Manager(ManagerRequest::StartGet(request))
                if request.acquire_seq_num() == AcquireSeqNum::new(1)
                    && request.destination_capacity() == 40
        ));
        assert!(rig.active(Event::StagingDeadline).is_empty());

        // Acquired with a cached peer: the read is submitted at once.
        let effects = rig.active(acquired(slot));
        let [Effect::Transfer(TransferPlan::Read(read))] = &effects[..] else {
            panic!("expected one read, got {effects:?}");
        };
        assert_eq!(read.slot, slot);
        assert_eq!(read.local.length(), 40);

        // The read ends: the reference is released and staging is published.
        let effects = rig.step(transferred());
        let [
            Effect::GetCompletion(PendingCompletion { record, .. }),
            Effect::Reply(reply),
        ] = &effects[..]
        else {
            panic!("expected a completion and a publish, got {effects:?}");
        };
        assert_eq!(record.peer_id(), LOCAL_PEER);
        assert_eq!(record.acquire_seq_num(), AcquireSeqNum::new(1));
        assert_eq!(*reply, ConnectorReply::FromStore(read.local));

        // The connector's copy ends the GET and returns staging.
        let effects = rig.retired(copied());
        assert_completed(&effects, Outcome::Read(40));
        assert_eq!(rig.services.admission.active_operations(), 1);
        let services = rig.services;
        drop(rig.op);
        assert_eq!(services.admission.active_operations(), 0);
        assert!(staging_is_free(&services.staging));
    }

    #[test]
    fn a_rejected_get_ends_without_a_reference() {
        let mut rig = rig(100);
        let rejected = StartGetResponse::Rejected {
            error: StartGetError::MissingKey,
        };
        let effects = rig.retired(manager_event(ManagerResponse::StartGet(rejected)));
        assert_completed(&effects, Outcome::GetRejected(StartGetError::MissingKey));
        assert_eq!(completion_count(&effects), 0);
    }

    #[test]
    fn a_small_destination_ends_without_a_read_or_completion() {
        for capacity in [0, 39] {
            let mut rig = rig(capacity);
            assert!(matches!(
                &rig.started[..],
                [Effect::Manager(ManagerRequest::StartGet(request))]
                    if request.destination_capacity() == capacity
            ));
            let response = StartGetResponse::BufferTooSmall {
                required_length: 40,
            };
            let effects = rig.retired(manager_event(ManagerResponse::StartGet(response)));
            assert_completed(&effects, Outcome::BufferTooSmall(40));
            assert_eq!(effects.len(), 1);
            assert_eq!(rig.services.admission.completion_credits_in_use(), 0);
            assert!(staging_is_free(&rig.services.staging));
        }
    }

    #[test]
    fn a_small_destination_answer_after_teardown_sends_no_second_result() {
        let mut rig = rig(30);
        assert_completed(&rig.active(Event::SessionTeardown), Outcome::Aborted);
        let response = StartGetResponse::BufferTooSmall {
            required_length: 40,
        };
        assert!(
            rig.retired(manager_event(ManagerResponse::StartGet(response)))
                .is_empty()
        );
        assert_eq!(rig.services.admission.completion_credits_in_use(), 0);
    }

    #[test]
    fn an_acquired_value_that_does_not_fit_releases_the_reference() {
        for (capacity, length, outcome) in [
            (30, 40, Outcome::BufferTooSmall(40)),
            (1000, SLOT_CAPACITY + 1, Outcome::ValueTooLarge),
        ] {
            let mut rig = rig(capacity);
            let effects = rig.retired(acquired(remote_slot(length)));
            assert_completed(&effects, outcome);
            assert_eq!(completion_count(&effects), 1);
        }
    }

    #[test]
    fn an_unknown_peer_is_queried_and_the_answer_starts_the_read() {
        let slot = remote_slot(10);
        let mut rig = rig(100);
        let effects = rig.step(acquired(slot));
        assert!(matches!(
            &effects[..],
            [Effect::Manager(ManagerRequest::StableMetadataQuery(_))]
        ));
        assert!(is_read(&rig.step(metadata_event(slot))));
    }

    #[test]
    fn a_failed_peer_lookup_ends_the_get() {
        let mut rig = rig(100);
        rig.step(acquired(remote_slot(10)));
        let effects = rig.retired(refused_metadata_event());
        let unknown = StableMetadataQueryRpcError::UnknownSegment;
        assert_completed(&effects, Outcome::PeerMetadataUnavailable(unknown));
        assert_eq!(completion_count(&effects), 1);
    }

    #[test]
    fn staging_wait_wakes_or_expires() {
        let slot = remote_slot(10);
        let mut woken = rig(100);
        woken.services.seed_peer(slot);
        let blocker = block_staging(&woken.services.staging);
        let effects = woken.step(acquired(slot));
        assert!(matches!(&effects[..], [Effect::WaitForStaging]));

        let (_, effects) = woken
            .services
            .run(operation(1), |ctx| ctx.release_staging(blocker));
        assert!(matches!(&effects[..], [Effect::Wake(op)] if *op == operation(1)));
        assert!(is_read(&woken.step(Event::StagingAvailable)));

        let mut expired = rig(100);
        expired.services.seed_peer(slot);
        let _blocker = block_staging(&expired.services.staging);
        expired.step(acquired(slot));
        let effects = expired.retired(Event::StagingDeadline);
        assert_completed(&effects, Outcome::StagingExhausted);
        assert_eq!(completion_count(&effects), 1);
        assert_eq!(expired.services.staging.waiting(), 0);
    }

    #[test]
    fn failed_transfer_or_copy_releases_safely() {
        for (error, quarantined) in [
            (TransferError::PeerFenced, 0),
            (TransferError::RemoteDisconnected, 1),
            (TransferError::BackendFailure, 1),
            (TransferError::CompletionLost, 1),
        ] {
            let mut rig = reading(remote_slot(10));
            let effects = rig.retired(Event::TransferResult(Err(error)));
            assert_completed(&effects, Outcome::TransferFailed(error));
            assert_eq!(completion_count(&effects), 1);
            assert_eq!(rig.services.staging.quarantined(), quarantined);
        }

        let mut rig = published(remote_slot(10));
        let failed = CopyError::CallbackFailed;
        let effects = rig.retired(Event::CopyDone(CopyOutcome::Failed(failed)));
        assert_completed(&effects, Outcome::CopyFailed(failed));
        assert!(staging_is_free(&rig.services.staging));
    }

    #[test]
    fn teardown_while_acquiring_ends_at_once_and_releases_the_late_answer() {
        let mut rig = rig(100);
        let effects = rig.active(Event::SessionTeardown);
        assert_completed(&effects, Outcome::Aborted);

        // The Manager still answers: its reference is released, with no second result.
        let effects = rig.retired(acquired(remote_slot(10)));
        assert!(completed(&effects).is_empty());
        assert_eq!(completion_count(&effects), 1);
    }

    #[test]
    fn teardown_during_a_wait_releases_its_resources() {
        let mut resolving = rig(100);
        resolving.step(acquired(remote_slot(10)));
        let effects = resolving.retired(Event::SessionTeardown);
        assert_completed(&effects, Outcome::Aborted);
        assert_eq!(completion_count(&effects), 1);

        let slot = remote_slot(10);
        let mut waiting = rig(100);
        waiting.services.seed_peer(slot);
        let _blocker = block_staging(&waiting.services.staging);
        waiting.step(acquired(slot));
        assert_eq!(waiting.services.staging.waiting(), 1);

        let effects = waiting.retired(Event::SessionTeardown);
        assert_completed(&effects, Outcome::Aborted);
        assert_eq!(waiting.services.staging.waiting(), 0);
    }

    #[test]
    fn a_lost_manager_session_ends_a_get_at_once() {
        let outcome = Outcome::ManagerSessionLost;

        // Nothing was acquired and no answer will come.
        let mut acquiring = rig(100);
        assert_completed(&acquiring.retired(Event::ManagerSessionLost), outcome);

        let slot = remote_slot(10);
        let mut resolving = rig(100);
        resolving.step(acquired(slot));
        let effects = resolving.retired(Event::ManagerSessionLost);
        assert_completed(&effects, outcome);
        assert_eq!(completion_count(&effects), 1);

        let mut waiting = rig(100);
        waiting.services.seed_peer(slot);
        let _blocker = block_staging(&waiting.services.staging);
        waiting.step(acquired(slot));
        let effects = waiting.retired(Event::ManagerSessionLost);
        assert_completed(&effects, outcome);
        assert_eq!(waiting.services.staging.waiting(), 0);
    }

    #[test]
    fn a_lost_manager_session_lets_a_read_finish_and_discards_its_data() {
        let mut rig = reading(remote_slot(10));
        assert_completed(
            &rig.active(Event::ManagerSessionLost),
            Outcome::ManagerSessionLost,
        );
        let effects = rig.retired(transferred());
        assert!(completed(&effects).is_empty());
        assert_eq!(count(&effects, |e| matches!(e, Effect::Reply(..))), 0);
        assert!(staging_is_free(&rig.services.staging));
    }

    #[test]
    fn a_read_that_ends_after_teardown_publishes_nothing() {
        let mut rig = reading(remote_slot(10));
        assert_completed(&rig.step(Event::SessionTeardown), Outcome::Aborted);

        let effects = rig.retired(transferred());
        assert!(completed(&effects).is_empty());
        assert_eq!(count(&effects, |e| matches!(e, Effect::Reply(..))), 0);
        assert_eq!(completion_count(&effects), 1);
        assert!(staging_is_free(&rig.services.staging));
    }

    #[test]
    fn a_published_buffer_stays_pinned_until_the_copy_report() {
        let mut rig = published(remote_slot(10));
        assert!(rig.step(Event::SessionTeardown).is_empty());
        assert!(!rig.retired);

        let effects = rig.retired(Event::CopyDone(CopyOutcome::NotStarted));
        assert_completed(&effects, Outcome::CopyNotStarted);

        // A lost Manager session does not stop a copy under way either.
        let mut rig = published(remote_slot(10));
        assert!(rig.step(Event::ManagerSessionLost).is_empty());
        assert!(!rig.retired);
        assert_completed(&rig.retired(copied()), Outcome::Read(10));
    }

    fn bind_local_slot(services: &Services, length: u64) -> (SlotRef, IpcBufferRef) {
        let slot = services.local_slots.propose(LOCAL_PEER, length).unwrap();
        let (slot_ref, range) = (slot.slot_ref(), slot.range());
        services.local_slots.bind(slot);
        (slot_ref, range)
    }

    fn local_rig(services: Services, slot_ref: SlotRef, capacity: u64) -> Rig<GetOperation> {
        let (permit, credit) = services.admission.admit_get(SESSION).unwrap();
        let request = GetIpcRequest::new(object_id(b"key"), capacity, CopySpec::Auto);
        Rig::new(operation(1), services, GetOperation::step, |ctx| {
            let get =
                GetOperation::start(operation(1), &request, Some(slot_ref), permit, credit, ctx)
                    .expect("local GET starts");
            (get, false)
        })
    }

    #[test]
    fn copying_local_publishes_slot_without_manager_or_staging_and_releases_on_copy_done() {
        let services = Services::with_local(1, true);
        let (slot_ref, slot_range) = bind_local_slot(&services, 40);
        assert_eq!(slot_range.region_id(), LOCAL_REGION);
        assert_eq!(slot_range.length(), 40);

        let mut rig = local_rig(services, slot_ref, 40);
        assert!(!rig.retired);
        assert!(matches!(
            &rig.started[..],
            [Effect::Reply(ConnectorReply::FromStore(range))] if *range == slot_range
        ));
        assert_eq!(rig.services.acquire_seq.next(), Some(AcquireSeqNum::new(1)));
        assert_eq!(rig.services.admission.completion_credits_in_use(), 0);
        assert!(staging_is_free(&rig.services.staging));
        assert_eq!(rig.services.admission.active_operations(), 1);

        rig.services.local_slots.authorize_release(slot_ref);
        assert_eq!(rig.services.local_counts().allocated_bytes, 64);

        let effects = rig.retired(Event::CopyDone(CopyOutcome::Success));
        assert_completed(&effects, Outcome::Read(40));
        assert_eq!(effects.len(), 1);
        assert_eq!(rig.services.local_counts().allocated_bytes, 0);
        let services = rig.services;
        drop(rig.op);
        assert_eq!(services.admission.active_operations(), 0);

        for (copy, expected) in [
            (
                CopyOutcome::Failed(CopyError::CallbackFailed),
                Outcome::CopyFailed(CopyError::CallbackFailed),
            ),
            (CopyOutcome::NotStarted, Outcome::CopyNotStarted),
            (CopyOutcome::ConnectorExited, Outcome::Aborted),
        ] {
            let services = Services::with_local(1, true);
            let (slot_ref, _) = bind_local_slot(&services, 40);
            let mut rig = local_rig(services, slot_ref, 40);
            rig.services.local_slots.authorize_release(slot_ref);
            assert_eq!(rig.services.local_counts().allocated_bytes, 64);

            let effects = rig.retired(Event::CopyDone(copy));
            assert_completed(&effects, expected);
            assert_eq!(effects.len(), 1);
            assert_eq!(rig.services.local_counts().allocated_bytes, 0);
        }
    }

    #[test]
    fn copying_local_buffer_too_small_returns_required_length_without_pinning() {
        let services = Services::with_local(1, true);
        let (slot_ref, _) = bind_local_slot(&services, 40);
        let (permit, credit) = services.admission.admit_get(SESSION).unwrap();
        let request = GetIpcRequest::new(object_id(b"key"), 39, CopySpec::Auto);

        let (result, effects) = services.run(operation(1), |ctx| {
            GetOperation::start(operation(1), &request, Some(slot_ref), permit, credit, ctx)
        });
        assert_eq!(result.unwrap_err(), Outcome::BufferTooSmall(40));
        assert!(effects.is_empty());
        assert_eq!(services.admission.active_operations(), 0);
        assert_eq!(services.admission.completion_credits_in_use(), 0);
        assert_eq!(services.acquire_seq.next(), Some(AcquireSeqNum::new(1)));

        services.local_slots.authorize_release(slot_ref);
        assert_eq!(services.local_counts().allocated_bytes, 0);
    }

    #[test]
    fn copying_local_falls_back_to_start_get_on_miss() {
        let services = Services::with_local(1, true);
        let (released_ref, _) = bind_local_slot(&services, 40);
        services.local_slots.authorize_release(released_ref);

        let rig = local_rig(services, released_ref, 40);
        assert!(matches!(
            &rig.started[..],
            [Effect::Manager(ManagerRequest::StartGet(request))]
                if request.acquire_seq_num() == AcquireSeqNum::new(1)
                    && request.destination_capacity() == 40
        ));
        assert_eq!(rig.services.admission.completion_credits_in_use(), 1);

        let services = Services::with_local(1, true);
        let (bound_ref, _) = bind_local_slot(&services, 40);
        let wrong_generation = SlotRef::new(
            bound_ref.segment_ref(),
            bound_ref.pool_epoch(),
            bound_ref.allocation_serial().checked_next().unwrap(),
        );
        let rig = local_rig(services, wrong_generation, 40);
        assert!(matches!(
            &rig.started[..],
            [Effect::Manager(ManagerRequest::StartGet(_))]
        ));
    }

    #[test]
    fn copying_local_ignores_teardown_and_manager_loss_until_copy_done() {
        let services = Services::with_local(1, true);
        let (slot_ref, _) = bind_local_slot(&services, 40);
        let mut rig = local_rig(services, slot_ref, 40);
        rig.services.local_slots.authorize_release(slot_ref);

        assert!(rig.active(Event::SessionTeardown).is_empty());
        assert_eq!(rig.services.local_counts().allocated_bytes, 64);
        let effects = rig.retired(Event::CopyDone(CopyOutcome::ConnectorExited));
        assert_completed(&effects, Outcome::Aborted);
        assert_eq!(rig.services.local_counts().allocated_bytes, 0);

        let services = Services::with_local(1, true);
        let (slot_ref, _) = bind_local_slot(&services, 40);
        let mut rig = local_rig(services, slot_ref, 40);
        rig.services.local_slots.authorize_release(slot_ref);

        assert!(rig.active(Event::ManagerSessionLost).is_empty());
        assert_eq!(rig.services.local_counts().allocated_bytes, 64);
        let effects = rig.retired(Event::CopyDone(CopyOutcome::Success));
        assert_completed(&effects, Outcome::Read(40));
        assert_eq!(rig.services.local_counts().allocated_bytes, 0);
    }
}
