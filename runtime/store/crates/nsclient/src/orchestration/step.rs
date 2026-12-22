// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The inputs and outputs of one synchronous state-machine step.
//!
//! A shard feeds an operation one [`Event`] at a time. The step may make short
//! calls to the shared services in its [`StepContext`], and records what must
//! happen next as [`Effect`]s. A step never awaits and never performs I/O; the
//! shard carries out the effects after the step returns.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nixl_store_types::internal::{
    AcquireSeqNum, LocalPublish, PeerId, RequestSeq, SlotBufferRef, StableMetadataQueryRequest,
    TransferError, WriteFailed,
};

use super::{
    ConnectorReply, CopyOutcome, ManagerRequest, ManagerResponse, OperationRef, Outcome,
    PeerMetadataCache, PendingCompletion, ResolvedPeer, StagingBuffer, StagingError, StagingPool,
    TransferPlan,
};
use crate::{LocalSlot, LocalSlots};

/// The result of a transfer, as the transfer engine reports it.
pub type TransferResult = Result<(), TransferError>;

/// Something that happens to an operation.
#[derive(Debug)]
pub enum Event {
    /// The connector reported its copy.
    CopyDone(CopyOutcome),
    /// The Manager answered the request with sequence `request_seq`.
    ManagerResponse(RequestSeq, ManagerResponse),
    /// Staging was freed for this operation.
    StagingAvailable,
    /// The staging-wait deadline passed.
    StagingDeadline,
    /// The transfer engine finished the operation's transfer.
    TransferResult(TransferResult),
    /// The transfer engine finished fencing a peer's endpoint.
    FenceResult(Result<(), TransferError>),
    /// The operation's session ended.
    SessionTeardown,
    /// The Manager RPC session ended or a message named an obsolete session.
    /// No answer to an outstanding Manager request will follow.
    /// Queue saturation alone is not session loss.
    ManagerSessionLost,
}

/// Something a step asks the shard to carry out.
///
/// An effect concerns the operation whose step produced it, unless it names
/// another one.
#[derive(Debug)]
pub enum Effect {
    /// Send a message to the operation's connector.
    Reply(ConnectorReply),
    /// Send a request to the Manager. Its answer comes back as an event.
    Manager(ManagerRequest),
    /// Tell the Manager that a write into a slot failed. No business answer
    /// follows; the Manager communication layer handles the RPC acknowledgement.
    WriteFailed(WriteFailed),
    /// Hand the release of a Manager read reference to the Manager layer. The
    /// credit returns once the record's delivery is resolved.
    GetCompletion(PendingCompletion),
    /// Submit work to the transfer engine. Its result comes back as an event.
    Transfer(TransferPlan),
    /// Cut off all transfers to a peer's endpoint. Its result comes back as an
    /// event.
    Fence(ResolvedPeer),
    /// Start the staging-wait deadline of the operation, which now waits for
    /// staging. When it passes, the shard sends the operation a
    /// [`Event::StagingDeadline`].
    WaitForStaging,
    /// Wake another operation waiting for staging through its shard.
    Wake(OperationRef),
    /// Record a committed Local key binding in this shard's Local index.
    PublishLocal(LocalPublish),
}

/// Peer-wide source of GET acquisition numbers.
///
/// The Manager deduplicates completions by `(peer, acquisition number)`, so a
/// number must never repeat on this peer. All shards share one generator.
#[derive(Debug)]
pub struct AcquireSeqGenerator {
    next: AtomicU64,
}

impl AcquireSeqGenerator {
    /// Creates a generator whose first number is 1.
    pub const fn new() -> Self {
        Self {
            next: AtomicU64::new(1),
        }
    }

    /// Returns a fresh number, or `None` once all numbers are used.
    pub fn next(&self) -> Option<AcquireSeqNum> {
        self.next
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .ok()
            .map(AcquireSeqNum::new)
    }
}

impl Default for AcquireSeqGenerator {
    fn default() -> Self {
        Self::new()
    }
}

/// The services all shards share. Each is a leaf: a call takes at most one
/// short lock.
#[derive(Debug)]
pub struct SharedServices {
    /// The staging pool and its wait queue.
    pub staging: StagingPool,
    /// The Local segments' slot bookkeeping, shared with the core.
    pub local_slots: Arc<LocalSlots>,
    /// The cache of remote segment metadata.
    pub peers: PeerMetadataCache,
    /// The source of GET acquisition numbers.
    pub acquire_seq: AcquireSeqGenerator,
    /// This NSClient's Manager-assigned identity.
    pub peer_id: PeerId,
}

/// The services a step of one operation may call, and where it pushes its
/// effects.
///
/// Each service call takes at most one short lock and never waits for I/O.
#[derive(Debug)]
pub struct StepContext<'a> {
    /// The operation being stepped.
    operation: OperationRef,
    services: &'a SharedServices,
    local_proposals: bool,
    effects: &'a mut Vec<Effect>,
}

impl<'a> StepContext<'a> {
    /// Creates a context for a step of `operation` over `services` that pushes
    /// effects to `effects`.
    ///
    /// The shard passes the same buffer to every step, so that a step that
    /// has effects does not allocate.
    pub const fn new(
        operation: OperationRef,
        services: &'a SharedServices,
        local_proposals: bool,
        effects: &'a mut Vec<Effect>,
    ) -> Self {
        Self {
            operation,
            services,
            local_proposals,
            effects,
        }
    }

    /// Returns the staging pool and its wait queue.
    pub const fn staging(&self) -> &'a StagingPool {
        &self.services.staging
    }

    /// Returns the Local segments' slot bookkeeping.
    pub fn local_slots(&self) -> &'a LocalSlots {
        &self.services.local_slots
    }

    /// Allocates a Local slot for a value of `value_length` bytes, to propose
    /// to the Manager. Returns `None` when Local proposals are off or no Local
    /// segment fits the value.
    pub fn propose_local(&self, value_length: u64) -> Option<LocalSlot> {
        if !self.local_proposals {
            return None;
        }
        self.local_slots().propose(self.peer_id(), value_length)
    }

    /// Returns the cache of remote segment metadata.
    pub const fn peers(&self) -> &'a PeerMetadataCache {
        &self.services.peers
    }

    /// Returns this NSClient's Manager-assigned identity.
    pub const fn peer_id(&self) -> PeerId {
        self.services.peer_id
    }

    /// Returns a fresh GET acquisition number, or `None` once all are used.
    pub fn next_acquire_seq(&self) -> Option<AcquireSeqNum> {
        self.services.acquire_seq.next()
    }

    /// Queues a message for the operation's connector.
    pub fn reply(&mut self, reply: ConnectorReply) {
        self.effects.push(Effect::Reply(reply));
    }

    /// Queues recording `publish` in this shard's Local key index.
    pub fn publish_local(&mut self, publish: LocalPublish) {
        self.effects.push(Effect::PublishLocal(publish));
    }

    /// Queues a Manager request of the operation.
    pub fn send_to_manager(&mut self, request: ManagerRequest) {
        self.effects.push(Effect::Manager(request));
    }

    /// Queues the Manager's notice that a write failed.
    pub fn write_failed(&mut self, failure: WriteFailed) {
        self.effects.push(Effect::WriteFailed(failure));
    }

    /// Queues the hand-over of a Manager read reference's release.
    pub fn queue_get_completion(&mut self, completion: PendingCompletion) {
        self.effects.push(Effect::GetCompletion(completion));
    }

    /// Queues work of the operation for the transfer engine.
    pub fn submit_transfer(&mut self, plan: TransferPlan) {
        self.effects.push(Effect::Transfer(plan));
    }

    /// Queues a fence of `peer`'s endpoint on behalf of the operation.
    pub fn fence(&mut self, peer: ResolvedPeer) {
        self.effects.push(Effect::Fence(peer));
    }

    /// Queues the start of the operation's staging-wait deadline.
    pub fn wait_for_staging(&mut self) {
        self.effects.push(Effect::WaitForStaging);
    }

    /// Takes staging of `length` bytes for the operation, or queues it.
    ///
    /// Returns the buffer, or `None` after joining the staging queue and
    /// starting the wait deadline. Returns the operation's result when staging
    /// can never be granted: [`Outcome::ValueTooLarge`] for a value above the
    /// largest slot, otherwise [`Outcome::StagingExhausted`].
    pub fn acquire_staging(&mut self, length: u64) -> Result<Option<StagingBuffer>, Outcome> {
        match self.staging().acquire(self.operation, length) {
            Ok(Some(buffer)) => Ok(Some(buffer)),
            Ok(None) => {
                self.wait_for_staging();
                Ok(None)
            }
            Err(StagingError::ValueTooLarge) => Err(Outcome::ValueTooLarge),
            Err(_) => Err(Outcome::StagingExhausted),
        }
    }

    /// Lets the operation take staging after it was woken.
    ///
    /// Returns the buffer, or `None` when the operation stays in the queue.
    pub fn retry_staging(&mut self) -> Option<StagingBuffer> {
        self.staging().retry(self.operation)
    }

    /// Returns the metadata of the segment that holds `slot`.
    ///
    /// When it is not cached, queues a query to the Manager and returns
    /// `None`; the answer arrives as an event.
    pub fn find_peer(&mut self, slot: SlotBufferRef) -> Option<ResolvedPeer> {
        let peer = self.peers().lookup(slot.segment_ref(), slot.pool_epoch());
        if peer.is_none() {
            let query = StableMetadataQueryRequest::new(slot.segment_ref());
            self.send_to_manager(ManagerRequest::StableMetadataQuery(query));
        }
        peer
    }

    /// Returns a staging buffer nothing can still access, and wakes the
    /// operations that can use it.
    pub fn release_staging(&mut self, buffer: StagingBuffer) {
        let woken = self.staging().release(buffer);
        self.effects.extend(woken.into_iter().map(Effect::Wake));
    }

    /// Removes the operation from the staging queue, and wakes the operations
    /// that can use a slot this one had been woken for but will not take.
    pub fn cancel_staging_wait(&mut self) {
        let woken = self.staging().cancel(self.operation);
        self.effects.extend(woken.into_iter().map(Effect::Wake));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquisition_numbers_start_at_one_and_never_repeat() {
        let generator = AcquireSeqGenerator::new();
        assert_eq!(generator.next(), Some(AcquireSeqNum::new(1)));
        assert_eq!(generator.next(), Some(AcquireSeqNum::new(2)));
    }

    #[test]
    fn acquisition_numbers_run_out_instead_of_wrapping() {
        let generator = AcquireSeqGenerator {
            next: AtomicU64::new(u64::MAX),
        };
        assert_eq!(generator.next(), None);
        assert_eq!(generator.next(), None);
    }
}
