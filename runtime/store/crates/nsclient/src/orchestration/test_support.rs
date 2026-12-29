// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for the state-machine tests.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use nixl_store_allocator::{
    BuddyArena, BuddyLayout, LocalAllocator, LocalSegmentAllocator, SlotArena, SlotClass,
    SlotClassLayout,
};
use nixl_store_types::api::{CopySpec, IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, AllocationSerial, IpcOperationId, IpcSessionId,
    MemoryType, NixlRemoteDescriptor, ObjectId, PeerId, Placement, PoolEpoch, PutIpcRequest,
    PutRequestKind, RegionId, RequestSeq, RpcSessionId, SegmentId, SegmentRef, SizeClassId,
    SlotBufferRef, SlotIndex, SlotRef, StableMetadataQueryResponse, StableMetadataQueryRpcError,
    StableSegmentMetadata, StartPutResponse, WriteFailed,
};

use super::{
    AcquireSeqGenerator, Admission, ConnectorPort, ConnectorReply, CopyOutcome, Effect,
    EnqueueError, Event, ManagerPort, ManagerReplyRoute, ManagerRequest, ManagerReservation,
    ManagerResponse, OperationRef, OrchestrationConfig, Outcome, PeerMetadataCache,
    PendingCompletion, ResolvedPeer, RouteError, Router, ShardMessage, SharedServices,
    StagingBuffer, StagingPool, StepContext, TransferPlan, TransferPort, TransferResultRoute, lock,
};
use crate::{LocalSlots, SlotCounts};

/// The session every test operation belongs to.
pub const SESSION: IpcSessionId = IpcSessionId::new(1);
/// The identity of the NSClient under test.
pub const LOCAL_PEER: PeerId = PeerId::new(7);
/// The capacity of each staging slot.
pub const SLOT_CAPACITY: u64 = 64;

/// The shared services of one test NSClient, and its admission.
pub struct Services {
    shared: SharedServices,
    local_proposals: bool,
    pub admission: Admission,
}

impl std::ops::Deref for Services {
    type Target = SharedServices;

    fn deref(&self) -> &SharedServices {
        &self.shared
    }
}

impl Services {
    /// Creates services with `staging_slots` staging slots of [`SLOT_CAPACITY`] bytes.
    pub fn new(staging_slots: u64) -> Self {
        let admission = Admission::new(&OrchestrationConfig::default());
        admission.open_session(SESSION).unwrap();
        let shared = SharedServices {
            staging: staging_pool(staging_slots),
            local_slots: Arc::default(),
            peers: PeerMetadataCache::new(16),
            acquire_seq: AcquireSeqGenerator::new(),
            peer_id: LOCAL_PEER,
        };
        Self {
            shared,
            local_proposals: false,
            admission,
        }
    }

    /// Creates services with `staging_slots` staging slots and the Local
    /// segment of [`local_slots`], which PUTs propose from when
    /// `local_proposals` is on.
    pub fn with_local(staging_slots: u64, local_proposals: bool) -> Self {
        let mut services = Self::new(staging_slots);
        services.shared.local_slots = Arc::new(local_slots());
        services.local_proposals = local_proposals;
        services
    }

    /// Returns the counts of the Local segment of [`Services::with_local`].
    pub fn local_counts(&self) -> SlotCounts {
        let [(_, counts)] = self.local_slots.counts()[..] else {
            panic!("the services hold one Local segment");
        };
        counts
    }

    /// Runs `step` for `operation` and returns its result and effects.
    pub fn run<R>(
        &self,
        operation: OperationRef,
        step: impl FnOnce(&mut StepContext) -> R,
    ) -> (R, Vec<Effect>) {
        let mut effects = Vec::new();
        let result = step(&mut StepContext::new(
            operation,
            &self.shared,
            self.local_proposals,
            &mut effects,
        ));
        (result, effects)
    }

    /// Caches metadata for the segment that holds `slot`, as if looked up before.
    pub fn seed_peer(&self, slot: SlotBufferRef) {
        seed_peer(&self.peers, slot);
    }
}

/// One operation under test, with the services its steps use.
pub struct Rig<O> {
    operation: OperationRef,
    pub services: Services,
    pub op: O,
    /// Whether the operation retired after its last step.
    pub retired: bool,
    /// The effects of the start.
    pub started: Vec<Effect>,
    stepper: fn(&mut O, Event, &mut StepContext) -> bool,
}

impl<O> Rig<O> {
    /// Starts an operation with `start`, which returns it and its progress.
    pub fn new(
        operation: OperationRef,
        services: Services,
        stepper: fn(&mut O, Event, &mut StepContext) -> bool,
        start: impl FnOnce(&mut StepContext) -> (O, bool),
    ) -> Self {
        let ((op, retired), started) = services.run(operation, start);
        Self {
            operation,
            services,
            op,
            retired,
            started,
            stepper,
        }
    }

    /// Steps the operation with `event` and returns the effects.
    pub fn step(&mut self, event: Event) -> Vec<Effect> {
        let (retired, effects) = self.services.run(self.operation, |ctx| {
            (self.stepper)(&mut self.op, event, ctx)
        });
        self.retired = retired;
        effects
    }

    /// Steps once and checks that the operation stays active.
    pub fn active(&mut self, event: Event) -> Vec<Effect> {
        let effects = self.step(event);
        assert!(!self.retired);
        effects
    }

    /// Steps once and checks that the operation retires.
    pub fn retired(&mut self, event: Event) -> Vec<Effect> {
        let effects = self.step(event);
        assert!(self.retired);
        effects
    }

    /// Steps the operation with each event and returns the last effects.
    pub fn steps(&mut self, events: impl IntoIterator<Item = Event>) -> Vec<Effect> {
        events
            .into_iter()
            .map(|event| self.step(event))
            .last()
            .unwrap_or_default()
    }
}

/// The connector's report of a successful copy.
pub const fn copied() -> Event {
    Event::CopyDone(CopyOutcome::Success)
}

/// The transfer engine's report of a finished transfer.
pub const fn transferred() -> Event {
    Event::TransferResult(Ok(()))
}

/// Wraps a Manager answer as an event.
pub fn manager_event(response: ManagerResponse) -> Event {
    Event::ManagerResponse(RequestSeq::new(5), response)
}

/// The Manager's answer placing a PUT's value in `slot`.
pub fn placed_answer(slot: SlotBufferRef) -> ManagerResponse {
    ManagerResponse::StartPut(StartPutResponse::Put {
        placement: Placement::Global { buffer: slot },
    })
}

/// The Manager's answer placing a PUT's value in `slot`, as an event.
pub fn placed(slot: SlotBufferRef) -> Event {
    manager_event(placed_answer(slot))
}

/// Starts a PUT of 10 bytes under `operation` through `router`, admitted by `admission`.
pub fn start_put(
    router: &Router,
    admission: &Admission,
    operation: OperationRef,
    key: &[u8],
    reservation: Arc<dyn ManagerReservation>,
) -> Result<(), RouteError> {
    let message = ShardMessage::StartPut {
        operation,
        request: PutIpcRequest::new(object_id(key), 10, CopySpec::Auto),
        kind: PutRequestKind::Put,
        permit: admission.admit_put(operation.session_id()).unwrap(),
        reservation,
    };
    router.start(operation, router.shard_for(&object_id(key)), message)
}

/// What the orchestration sent out, in order.
#[derive(Debug)]
#[allow(dead_code)]
pub enum Sent {
    Reply(OperationRef, ConnectorReply),
    Manager(ManagerRequest),
    WriteFailed(WriteFailed),
    Transfer(OperationRef, TransferPlan),
    Fence(OperationRef, ResolvedPeer),
}

/// The RPC session that tests send Manager messages under.
pub const MANAGER_SESSION: RpcSessionId = RpcSessionId::new(5);

#[derive(Debug, Default)]
struct RecordedReplies {
    routes: HashMap<(RpcSessionId, RequestSeq), ManagerReplyRoute>,
    inline: Option<ManagerResponse>,
}

/// All three output ports in one: every call becomes a [`Sent`] on a channel.
///
/// It also keeps the RPC session of every Manager message, and can refuse
/// Manager messages.
#[derive(Clone, Debug)]
pub struct Recorder {
    sender: UnboundedSender<Sent>,
    replies: Arc<Mutex<RecordedReplies>>,
    next_seq: Arc<AtomicU64>,
    reservation_exhausted: Arc<AtomicBool>,
    sessions: Arc<Mutex<Vec<RpcSessionId>>>,
    refusal: Arc<Mutex<Option<EnqueueError>>>,
    reserved: Arc<AtomicUsize>,
    reservation_capacity: Arc<AtomicUsize>,
    /// The GET completions taken and not yet accepted, holding their credits.
    completions: Arc<Mutex<Vec<PendingCompletion>>>,
}

impl Recorder {
    /// Creates a recorder and the receiver of what it records.
    pub fn new() -> (Arc<Self>, UnboundedReceiver<Sent>) {
        let (sender, receiver) = unbounded_channel();
        (
            Arc::new(Self {
                sender,
                replies: Arc::default(),
                next_seq: Arc::new(AtomicU64::new(1)),
                reservation_exhausted: Arc::new(AtomicBool::new(false)),
                sessions: Arc::new(Mutex::new(Vec::new())),
                refusal: Arc::new(Mutex::new(None)),
                reserved: Arc::new(AtomicUsize::new(0)),
                reservation_capacity: Arc::new(AtomicUsize::new(usize::MAX)),
                completions: Arc::new(Mutex::new(Vec::new())),
            }),
            receiver,
        )
    }

    /// Makes new RPC reservations unavailable, without refusing admitted requests.
    pub fn set_reservation_exhausted(&self, reservation_exhausted: bool) {
        self.reservation_exhausted
            .store(reservation_exhausted, Ordering::Relaxed);
    }

    /// Limits the credits all fake reservations may hold together.
    pub fn set_reservation_capacity(&self, count: usize) {
        self.reservation_capacity.store(count, Ordering::Relaxed);
    }

    pub fn reserved_credits(&self) -> usize {
        self.reserved.load(Ordering::Relaxed)
    }

    /// Makes the Manager port refuse every message with `error`, or accept again.
    pub fn refuse_manager_messages(&self, error: Option<EnqueueError>) {
        *lock(&self.refusal) = error;
    }

    /// Answers a recorded request through the route it supplied.
    pub fn manager_response(
        &self,
        session: RpcSessionId,
        request_seq: RequestSeq,
        response: ManagerResponse,
    ) {
        let reply_to = lock(&self.replies)
            .routes
            .remove(&(session, request_seq))
            .expect("an accepted Manager request");
        reply_to.send(session, request_seq, response);
    }

    /// Queues a reply from inside the next accepted request's submission.
    pub fn reply_to_next_request_inline(&self, response: ManagerResponse) {
        lock(&self.replies).inline = Some(response);
    }

    /// Restarts request numbering when a test switches RPC sessions.
    pub fn restart_request_sequence(&self) {
        self.next_seq.store(1, Ordering::Relaxed);
    }

    /// Resolves the delivery of the GET completions the recorder holds, which
    /// returns their credits, and returns how many there were.
    pub fn accept_completions(&self) -> usize {
        lock(&self.completions).drain(..).count()
    }

    /// Returns the RPC session of every accepted Manager message, in order.
    pub fn manager_sessions(&self) -> Vec<RpcSessionId> {
        lock(&self.sessions).clone()
    }

    fn record(&self, sent: Sent) {
        let _ = self.sender.send(sent);
    }

    /// Accepts a Manager message sent under `session`, or returns the refusal.
    fn accept(&self, session: RpcSessionId) -> Result<(), EnqueueError> {
        if let Some(error) = *lock(&self.refusal) {
            return Err(error);
        }
        lock(&self.sessions).push(session);
        Ok(())
    }
}

impl ConnectorPort for Recorder {
    fn reply(&self, operation: OperationRef, reply: ConnectorReply) {
        self.record(Sent::Reply(operation, reply));
    }
}

#[derive(Debug)]
struct RecordingReservation {
    recorder: Recorder,
    session: RpcSessionId,
    count: usize,
}

impl Drop for RecordingReservation {
    fn drop(&mut self) {
        self.recorder
            .reserved
            .fetch_sub(self.count, Ordering::Relaxed);
    }
}

impl ManagerPort for Recorder {
    fn reserve_credits(
        &self,
        session: RpcSessionId,
        count: usize,
    ) -> Result<Arc<dyn ManagerReservation>, EnqueueError> {
        if self.reservation_exhausted.load(Ordering::Relaxed) {
            return Err(EnqueueError::QueueFull);
        }
        let maximum = self.reservation_capacity.load(Ordering::Relaxed);
        self.reserved
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(count).filter(|&next| next <= maximum)
            })
            .map_err(|_| EnqueueError::QueueFull)?;
        Ok(Arc::new(RecordingReservation {
            recorder: self.clone(),
            session,
            count,
        }))
    }
}

impl ManagerReservation for RecordingReservation {
    fn session_id(&self) -> RpcSessionId {
        self.session
    }

    fn request(
        &self,
        request: ManagerRequest,
        reply_to: &ManagerReplyRoute,
    ) -> Result<RequestSeq, EnqueueError> {
        let (request_seq, inline) = {
            let mut replies = lock(&self.recorder.replies);
            self.recorder.accept(self.session)?;
            let request_seq =
                RequestSeq::new(self.recorder.next_seq.fetch_add(1, Ordering::Relaxed));
            let inline = replies.inline.take();
            if inline.is_none() {
                replies
                    .routes
                    .insert((self.session, request_seq), reply_to.clone());
            }
            (request_seq, inline)
        };
        if let Some(response) = inline {
            reply_to.send(self.session, request_seq, response);
        }
        self.recorder.record(Sent::Manager(request));
        Ok(request_seq)
    }

    fn write_failed(&self, failure: WriteFailed) -> Result<(), EnqueueError> {
        self.recorder.accept(self.session)?;
        self.recorder.record(Sent::WriteFailed(failure));
        Ok(())
    }

    fn completion(&self, completion: PendingCompletion) -> Result<(), EnqueueError> {
        self.recorder.accept(self.session)?;
        lock(&self.recorder.completions).push(completion);
        Ok(())
    }
}

/// A stand-alone reservation for routing/transfer tests that never inspect port output.
pub fn test_reservation(session: RpcSessionId) -> Arc<dyn ManagerReservation> {
    Recorder::new().0.reserve_credits(session, 2).unwrap()
}

impl TransferPort for Recorder {
    fn submit(&self, route: TransferResultRoute, plan: TransferPlan) {
        self.record(Sent::Transfer(route.operation, plan));
    }

    fn fence(&self, route: TransferResultRoute, peer: ResolvedPeer) {
        self.record(Sent::Fence(route.operation, peer));
    }
}

/// Creates a staging pool of `slots` slots of [`SLOT_CAPACITY`] bytes.
pub fn staging_pool(slots: u64) -> StagingPool {
    let layout =
        SlotClassLayout::try_new(SlotIndex::new(0), slots, SLOT_CAPACITY, 0, 64, 1 << 20).unwrap();
    let arena = SlotArena::try_new(
        RegionId::new(1),
        vec![SlotClass::new(SizeClassId::new(1), layout)],
    )
    .unwrap();
    StagingPool::new(
        Arc::new(LocalAllocator::staging_only(arena)),
        PoolEpoch::INITIAL,
        SLOT_CAPACITY,
    )
}

/// The region of the Local segment of [`local_slots`].
pub const LOCAL_REGION: RegionId = RegionId::new(2);

/// One Local segment (ID 10, region [`LOCAL_REGION`]) of 128 bytes in
/// blocks of 64 and 128 bytes, numbered from `SlotIndex::new(0)`.
pub fn local_slots() -> LocalSlots {
    let layout = BuddyLayout::try_new(128, 64, 128).unwrap();

    let arena = BuddyArena::try_new(LOCAL_REGION, SlotIndex::new(0), layout).unwrap();
    let segment_id = SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap();
    LocalSlots::new(vec![(
        LocalSegmentAllocator::new(segment_id, arena),
        PoolEpoch::new(12),
        AllocationConstraints::new(1, 128, 64),
    )])
}

/// Caches metadata for the segment that holds `slot` in `peers`.
pub fn seed_peer(peers: &PeerMetadataCache, slot: SlotBufferRef) {
    let segment = SegmentRef::new(slot.slot_ref().slot_id().peer_id(), slot.segment_id());
    let descriptor = NixlRemoteDescriptor::new(0x1000, 0, MemoryType::CpuDram, "peer".into());
    peers.seed(
        segment,
        StableSegmentMetadata::new(slot.slot_ref().pool_epoch(), descriptor, vec![1], vec![2]),
    );
}

/// The Manager's answer to a metadata query for the segment that holds `slot`.
pub fn metadata_event(slot: SlotBufferRef) -> Event {
    let descriptor = NixlRemoteDescriptor::new(0x1000, 0, MemoryType::CpuDram, "peer".into());
    let metadata =
        StableSegmentMetadata::new(slot.slot_ref().pool_epoch(), descriptor, vec![1], vec![2]);
    query_event(StableMetadataQueryResponse::Metadata(metadata))
}

/// The Manager's refusal of a metadata query.
pub fn refused_metadata_event() -> Event {
    query_event(StableMetadataQueryResponse::Rejected {
        error: StableMetadataQueryRpcError::UnknownSegment,
    })
}

/// Wraps a metadata query answer as an event.
fn query_event(response: StableMetadataQueryResponse) -> Event {
    manager_event(ManagerResponse::StableMetadataQuery(response))
}

/// Returns resolved metadata for the segment that holds `slot`.
pub fn resolved_peer(slot: SlotBufferRef) -> ResolvedPeer {
    let peers = PeerMetadataCache::new(1);
    seed_peer(&peers, slot);
    peers.lookup(slot.segment_ref(), slot.pool_epoch()).unwrap()
}

/// Counts the effects that satisfy `is`.
pub fn count(effects: &[Effect], is: impl Fn(&Effect) -> bool) -> usize {
    effects.iter().filter(|effect| is(effect)).count()
}

/// Counts the GET completions the effects queue for the Manager layer.
pub fn completion_count(effects: &[Effect]) -> usize {
    count(effects, |effect| {
        matches!(effect, Effect::GetCompletion { .. })
    })
}

/// Checks that the effects send the connector exactly this one result.
pub fn assert_completed(effects: &[Effect], outcome: Outcome) {
    assert_eq!(completed(effects), vec![outcome]);
}

/// Returns the results the effects send to the connector, in order.
pub fn completed(effects: &[Effect]) -> Vec<Outcome> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(ConnectorReply::Completed(outcome)) => Some(*outcome),
            _ => None,
        })
        .collect()
}

/// Takes the pool's only free slot, so the next request has to wait.
pub fn block_staging(staging: &StagingPool) -> StagingBuffer {
    staging.acquire(operation(50), 10).unwrap().unwrap()
}

/// Whether the pool has a free slot, leaving the pool as it was.
pub fn staging_is_free(staging: &StagingPool) -> bool {
    match staging.acquire(operation(99), 10).unwrap() {
        Some(buffer) => {
            staging.release(buffer);
            true
        }
        None => {
            staging.cancel(operation(99));
            false
        }
    }
}

/// Names operation `id` of the test session.
pub fn operation(id: u64) -> OperationRef {
    OperationRef::new(SESSION, IpcOperationId::new(id))
}

/// Builds an object id from short test names.
pub fn object_id(key: &[u8]) -> ObjectId {
    let limits = IdentifierLimits::new(64, 64);
    ObjectId::new(
        Namespace::try_new(b"ns", limits).unwrap(),
        Key::try_new(key, limits).unwrap(),
    )
}

/// Describes a Manager-placed slot of `length` bytes on a remote peer.
pub fn remote_slot(length: u64) -> SlotBufferRef {
    let slot_ref = SlotRef::new(
        SegmentRef::new(
            PeerId::new(9),
            SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
        ),
        PoolEpoch::INITIAL,
        AllocationSerial::new(1),
    );
    SlotBufferRef::new(slot_ref, 0, length)
}
