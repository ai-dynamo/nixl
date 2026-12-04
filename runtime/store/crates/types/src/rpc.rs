// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Internal NSClient-to-Manager RPC records.
//!
//! Wire encoding is not specified here.

use crate::ids::{
    AcquireSeqNum, CapacityReportSeq, ObjectId, PeerId, PoolEpoch, RegionId, RequestSeq,
    ResponseAckSeq, RpcSessionId, SegmentId, SegmentRef, SlotIndex, SlotRef,
};
use crate::ipc::TransferError;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum MemoryType {
    CpuDram,
}

/// NIXL identity and address of one remotely accessible registered region.
///
/// The address and device identify the registered memory range. The remote
/// agent name identifies the metadata previously loaded into the initiating
/// NIXL agent.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct NixlRemoteDescriptor {
    // Crate-visible so that wire conversion can move them out by name.
    pub(crate) base_address: u64,
    pub(crate) device_id: u64,
    pub(crate) memory_type: MemoryType,
    pub(crate) remote_agent: String,
}

/// Version of the NSClient-to-Manager RPC protocol.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ProtocolVersion(u16);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegisterError {
    UnsupportedProtocolVersion,
    SessionExpired,
    RegistrationFailed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StartPutError {
    KeyAlreadyBound,
    MutationContention,
    RetainedGenerationLimit,
    InvalidValueSize,
    NoEligibleSegment,
    InsufficientCapacity,
    SessionExpired,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Selects whether write admission may only insert or may also replace a key.
pub enum PutRequestKind {
    Put,
    Upsert,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommitError {
    StaleReference,
    BaseVersionMismatch,
    SessionExpired,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbortPutError {
    NotFound,
    SessionExpired,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StartGetError {
    MissingKey,
    StaleReference,
    SessionExpired,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClearRpcError {
    MissingKey,
    SessionExpired,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SizeQueryRpcError {
    MissingKey,
    SessionExpired,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StableMetadataQueryRpcError {
    UnknownSegment,
    SessionExpired,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteFailureReason {
    RemoteDisconnected,
    BackendFailure,
    CompletionLost,
}

/// Domain envelope for one request in an RPC session.
/// Each request has its own sequence. Commit and AbortPut requests identify
/// the original StartPut separately through `mutation_request_seq`.
/// The acknowledgement field is reserved for future replay support; the current
/// NSClient transport uses protobuf envelopes directly.
#[derive(Clone, Debug)]
pub struct RpcRequestEnvelope<T> {
    session_id: RpcSessionId,
    request_seq: RequestSeq,
    cumulative_response_ack_seq: ResponseAckSeq,
    payload: T,
}

/// Domain response carrying the session and sequence of the request it answers.
#[derive(Clone, Debug)]
pub struct RpcResponseEnvelope<T> {
    session_id: RpcSessionId,
    request_seq: RequestSeq,
    payload: T,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationAuthority {
    NsClient,
    Manager,
}

#[derive(Debug)]
pub enum SegmentCapacity {
    NsClient(CapacityReport),
    Manager,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllocationConstraints {
    minimum_object_size_bytes: u64,
    maximum_object_size_bytes: u64,
    alignment_bytes: u64,
}

#[derive(Debug)]
pub struct SegmentInfo {
    segment_id: SegmentId,
    region_id: RegionId,
    pool_epoch: PoolEpoch,
    remote_descriptor: NixlRemoteDescriptor,
    capacity: SegmentCapacity,
    allocation_constraints: AllocationConstraints,
    total_capacity_bytes: u64,
    transport_metadata: Vec<u8>,
}

/// Slot-backed buffer used as a NIXL transfer endpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotBufferRef {
    slot_ref: SlotRef,
    segment_id: SegmentId,
    offset: u64,
    length: u64,
}

#[derive(Debug)]
pub struct RegisterRequest {
    protocol_version: ProtocolVersion,
    segments: Vec<SegmentInfo>,
    transport_metadata: Vec<u8>,
}

#[derive(Debug)]
pub struct RejoinRequest {
    protocol_version: ProtocolVersion,
    peer_id: PeerId,
    segments: Vec<SegmentInfo>,
    transport_metadata: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MinimumNextEpoch {
    segment_id: SegmentId,
    minimum_next_epoch: PoolEpoch,
}

#[derive(Clone, Debug)]
pub enum RegisterResponse {
    Registered {
        peer_id: PeerId,
        session: RpcSessionId,
    },
    ReRegisterPool {
        minimum_next_epochs: Vec<MinimumNextEpoch>,
    },
    Rejected {
        error: RegisterError,
    },
}

#[derive(Clone, Debug)]
pub struct SizeClassCapacity {
    slot_size_bytes: u64,
    total_count: u64,
    free_count: u64,
    free_capacity_bytes: u64,
}

#[derive(Debug)]
pub struct CapacityReport {
    report_seq: CapacityReportSeq,
    by_size_class: Vec<SizeClassCapacity>,
    largest_allocatable_extent_bytes: Option<u64>,
}

/// Requests write admission for either Put or Upsert semantics.
#[derive(Debug)]
pub struct StartPutRequest {
    object_id: ObjectId,
    value_length: u64,
    request_kind: PutRequestKind,
    /// Piggybacked Local Segment capacity (OD-008).
    capacity_report: Option<CapacityReport>,
    /// A slot of the requester's own Local segment proposed for the value.
    local_proposal: Option<LocalSlotProposal>,
}

/// A slot that a writer allocated in one of its own Local segments and
/// proposes to the Manager for a value: the wire form of delegated Local
/// allocation.
///
/// The Manager either accepts it, echoing it as [`Placement::LocalAccepted`],
/// or answers with a Global placement. Construction checks only what the
/// buffer itself shows; the Manager checks the owner, segment, bounds and
/// generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocalSlotProposal {
    buffer: SlotBufferRef,
}

/// Why a buffer cannot be a Local slot proposal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InvalidLocalProposal {
    /// The segment is not allocated by the NSClient.
    NotNsClientSegment,
    /// The slot index lies in the Manager's half of the peer's index space.
    BelowFirstLocal,
    /// `offset + length` does not fit in `u64`.
    RangeOverflow,
    /// The slot is shorter than the value.
    ShorterThanValue,
}

#[derive(Clone, Debug, Eq, PartialEq)]
/// Destination selected by the Manager for a write.
pub enum Placement {
    /// A Local segment of the requester's, in which the requester allocates
    /// the slot. Not sent by the current Manager.
    Local {
        segment_id: SegmentId,
    },
    Global {
        buffer: SlotBufferRef,
    },
    /// The requester's Local slot proposal, echoed exactly: the Manager
    /// accepted it.
    LocalAccepted {
        buffer: SlotBufferRef,
    },
}

/// Reports the fixed write branch and selected placement, or a rejection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StartPutResponse {
    /// The mutation will publish a previously absent key.
    Put { placement: Placement },
    /// The mutation will replace the exact visible base version.
    Update {
        placement: Placement,
        base_version: SlotRef,
    },
    /// Admission or placement failed.
    Rejected { error: StartPutError },
}

/// Commits the slot installed for a previously admitted mutation.
#[derive(Clone, Debug)]
pub struct CommitRequest {
    object_id: ObjectId,
    slot_ref: SlotRef,
    mutation_request_seq: RequestSeq,
    base_version: Option<SlotRef>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalPublish {
    object_id: ObjectId,
    slot_ref: SlotRef,
    value_length: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CommitResponse {
    Committed { publish: Option<LocalPublish> },
    Cancelled,
    Rejected { error: CommitError },
}

/// Cancels an unpublished Put or Upsert using its original StartPut sequence.
/// Reserved requires no assigned slot; Allocated requires the exact placement.
#[derive(Clone, Debug)]
pub enum AbortPutRequest {
    Reserved {
        object_id: ObjectId,
        mutation_request_seq: RequestSeq,
    },
    Allocated {
        object_id: ObjectId,
        slot_ref: SlotRef,
        mutation_request_seq: RequestSeq,
    },
}

#[derive(Clone, Debug)]
pub enum AbortPutResponse {
    Aborted,
    Rejected { error: AbortPutError },
}

#[derive(Clone, Debug)]
pub struct StartGetRequest {
    object_id: ObjectId,
    acquire_seq_num: AcquireSeqNum,
    destination_capacity: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StartGetResponse {
    Acquired { buffer: SlotBufferRef },
    Rejected { error: StartGetError },
    BufferTooSmall { required_length: u64 },
}

#[derive(Clone, Copy, Debug)]
pub struct CompletionRecord {
    peer_id: PeerId,
    acquire_seq_num: AcquireSeqNum,
}

#[derive(Debug)]
pub struct CompletionNotif {
    completions: Vec<CompletionRecord>,
}

#[derive(Clone, Debug)]
pub struct ClearRequest {
    object_id: ObjectId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClearResponse {
    Completed,
    InvalidateLocally {
        object_id: ObjectId,
        slot_ref: SlotRef,
    },
    Rejected {
        error: ClearRpcError,
    },
}

/// Manager to slot owner: stop local reads of a published Local binding, so
/// local resolution of the key falls through to the Manager. Sent and
/// acknowledged before the binding changes, so no reader can resolve the key
/// locally after the change is visible.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstallReadFence {
    fence_owner: FenceOwner,
    object_id: ObjectId,
    /// The Local binding being fenced (`old_slot_ref` on the wire).
    slot_ref: SlotRef,
    kind: ReadFenceKind,
}

/// What the slot owner does with its entry for the key when it installs a fence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadFenceKind {
    /// Keep the entry, but stop local reads of it until a `ResolveReadFence`
    /// says how the fence ends. An Update uses this, since it may abort.
    Hold,
    /// Remove the entry if it still names the fenced slot. A Clear uses this,
    /// and no `ResolveReadFence` follows.
    Remove,
}

/// Slot owner to Manager: the read fence is installed and no further local
/// resolution of the key can succeed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadFenceInstalled {
    fence_owner: FenceOwner,
    object_id: ObjectId,
    slot_ref: SlotRef,
}

/// The client request that owns a read fence: the Clear or Update that made
/// the Manager install it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FenceOwner {
    peer_id: PeerId,
    session_id: RpcSessionId,
    request_seq: RequestSeq,
}

/// How the slot owner resolves an installed read fence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FenceResolution {
    /// The operation aborted before the swap: restore the old Local binding.
    RestoreOld,
    /// A clear removed the binding, or the key moved away: leave it absent.
    RemoveOld,
    /// A same-owner update replaced the binding with this slot.
    ReplaceWith(SlotRef),
}

/// Manager to slot owner: resolve a previously installed read fence. The
/// resolution applies only while the owner's entry for the key still names
/// `slot_ref`; otherwise the owner only lifts the fence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolveReadFence {
    fence_owner: FenceOwner,
    object_id: ObjectId,
    /// The fenced Local binding (`old_slot_ref` on the wire).
    slot_ref: SlotRef,
    resolution: FenceResolution,
}

/// Slot owner to Manager: the identified read fence has been resolved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadFenceResolved {
    fence_owner: FenceOwner,
    object_id: ObjectId,
}

#[derive(Clone, Debug)]
pub struct SizeQueryRequest {
    object_id: ObjectId,
}

/// Non-mutating lookup of a visible object's value length. The answer is not
/// atomic with a later GET, which validates against the length it acquires.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SizeQueryResponse {
    Size { value_length: u64 },
    Rejected { error: SizeQueryRpcError },
}

/// Lookup of the transfer metadata that a peer registered for one of its
/// segments and that stays fixed for the segment's pool epoch.
#[derive(Clone, Copy, Debug)]
pub struct StableMetadataQueryRequest {
    segment_ref: SegmentRef,
}

/// Transfer metadata fixed for one segment registration incarnation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StableSegmentMetadata {
    // Crate-visible so that wire conversion can move them out by name.
    pub(crate) pool_epoch: PoolEpoch,
    pub(crate) remote_descriptor: NixlRemoteDescriptor,
    pub(crate) transport_metadata: Vec<u8>,
    pub(crate) connection_metadata: Vec<u8>,
}

/// Non-mutating answer to a [`StableMetadataQueryRequest`].
///
/// The metadata is valid only for `pool_epoch`. A transfer against a slot
/// from another epoch must query again.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StableMetadataQueryResponse {
    Metadata(StableSegmentMetadata),
    Rejected { error: StableMetadataQueryRpcError },
}

/// Manager to slot owner: drop the owner's local index entry for the key if
/// it still names `slot_ref`. The proto has no message for it yet.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DrainWithInvalidate {
    object_id: ObjectId,
    slot_ref: SlotRef,
}

/// Slot owner to Manager: acknowledges a [`DrainWithInvalidate`]. The proto
/// has no message for it yet.
#[derive(Clone, Debug)]
pub struct InvalidateProcessed {
    object_id: ObjectId,
    slot_ref: SlotRef,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReleaseAuthorization {
    slot_ref: SlotRef,
}

#[derive(Clone, Debug)]
pub struct WriteFailed {
    slot_ref: SlotRef,
    reason: WriteFailureReason,
}

#[derive(Debug)]
pub struct Heartbeat {
    peer_id: PeerId,
    pool_epochs: Vec<(SegmentId, PoolEpoch)>,
}

#[derive(Clone, Debug)]
pub enum HeartbeatResponse {
    Alive,
    ReRegisterRequired,
}

impl ProtocolVersion {
    pub const fn new(value: u16) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u16 {
        self.0
    }
}

impl MinimumNextEpoch {
    pub const fn new(segment_id: SegmentId, minimum_next_epoch: PoolEpoch) -> Self {
        Self {
            segment_id,
            minimum_next_epoch,
        }
    }

    pub const fn segment_id(self) -> SegmentId {
        self.segment_id
    }

    pub const fn minimum_next_epoch(self) -> PoolEpoch {
        self.minimum_next_epoch
    }
}

impl AllocationConstraints {
    /// Stores constraints without validation. Admission uses [`Self::is_valid`].
    pub const fn new(
        minimum_object_size_bytes: u64,
        maximum_object_size_bytes: u64,
        alignment_bytes: u64,
    ) -> Self {
        Self {
            minimum_object_size_bytes,
            maximum_object_size_bytes,
            alignment_bytes,
        }
    }

    /// Checks object-size bounds and alignment for overflow-safe rounding.
    pub const fn is_valid(self) -> bool {
        self.minimum_object_size_bytes != 0
            && self.maximum_object_size_bytes >= self.minimum_object_size_bytes
            && self.alignment_bytes.is_power_of_two()
            && self
                .maximum_object_size_bytes
                .checked_add(self.alignment_bytes - 1)
                .is_some()
    }

    pub const fn minimum_object_size_bytes(self) -> u64 {
        self.minimum_object_size_bytes
    }

    pub const fn maximum_object_size_bytes(self) -> u64 {
        self.maximum_object_size_bytes
    }

    pub const fn alignment_bytes(self) -> u64 {
        self.alignment_bytes
    }
}

impl SizeClassCapacity {
    pub const fn new(
        slot_size_bytes: u64,
        total_count: u64,
        free_count: u64,
        free_capacity_bytes: u64,
    ) -> Self {
        Self {
            slot_size_bytes,
            total_count,
            free_count,
            free_capacity_bytes,
        }
    }

    pub const fn slot_size_bytes(&self) -> u64 {
        self.slot_size_bytes
    }

    pub const fn total_count(&self) -> u64 {
        self.total_count
    }

    pub const fn free_count(&self) -> u64 {
        self.free_count
    }

    pub const fn free_capacity_bytes(&self) -> u64 {
        self.free_capacity_bytes
    }
}

impl CapacityReport {
    pub fn new(
        report_seq: CapacityReportSeq,
        by_size_class: Vec<SizeClassCapacity>,
        largest_allocatable_extent_bytes: Option<u64>,
    ) -> Self {
        Self {
            report_seq,
            by_size_class,
            largest_allocatable_extent_bytes,
        }
    }

    pub const fn report_seq(&self) -> CapacityReportSeq {
        self.report_seq
    }

    pub fn by_size_class(&self) -> &[SizeClassCapacity] {
        &self.by_size_class
    }

    pub const fn largest_allocatable_extent_bytes(&self) -> Option<u64> {
        self.largest_allocatable_extent_bytes
    }
}

impl StartPutRequest {
    /// Creates admission for a Put that must not replace an existing binding.
    pub fn new(
        object_id: ObjectId,
        value_length: u64,
        capacity_report: Option<CapacityReport>,
    ) -> Self {
        Self {
            object_id,
            value_length,
            request_kind: PutRequestKind::Put,
            capacity_report,
            local_proposal: None,
        }
    }

    /// Creates admission for an Upsert, preserving any Local capacity report
    /// piggybacked by the requester.
    pub fn new_upsert(
        object_id: ObjectId,
        value_length: u64,
        capacity_report: Option<CapacityReport>,
    ) -> Self {
        Self {
            object_id,
            value_length,
            request_kind: PutRequestKind::Upsert,
            capacity_report,
            local_proposal: None,
        }
    }

    pub fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn value_length(&self) -> u64 {
        self.value_length
    }

    /// Returns whether this admission requests Put or Upsert semantics.
    pub const fn request_kind(&self) -> PutRequestKind {
        self.request_kind
    }

    pub const fn capacity_report(&self) -> Option<&CapacityReport> {
        self.capacity_report.as_ref()
    }

    /// Attaches a Local slot proposal, which must hold the whole value.
    pub fn with_local_proposal(
        mut self,
        proposal: LocalSlotProposal,
    ) -> Result<Self, InvalidLocalProposal> {
        if proposal.buffer.length() < self.value_length {
            return Err(InvalidLocalProposal::ShorterThanValue);
        }
        self.local_proposal = Some(proposal);
        Ok(self)
    }

    /// Returns the proposed Local slot, if the requester proposed one.
    pub const fn local_proposal(&self) -> Option<LocalSlotProposal> {
        self.local_proposal
    }
}

impl LocalSlotProposal {
    /// Checks that `buffer` names a slot of an NSClient-allocated segment, in
    /// the Local half of the index space, with a representable range.
    pub const fn new(buffer: SlotBufferRef) -> Result<Self, InvalidLocalProposal> {
        if !matches!(
            buffer.segment_id().allocation_authority(),
            AllocationAuthority::NsClient
        ) {
            return Err(InvalidLocalProposal::NotNsClientSegment);
        }
        if buffer.slot_ref().slot_id().slot_index().get() < SlotIndex::FIRST_LOCAL.get() {
            return Err(InvalidLocalProposal::BelowFirstLocal);
        }
        if buffer.offset().checked_add(buffer.length()).is_none() {
            return Err(InvalidLocalProposal::RangeOverflow);
        }
        Ok(Self { buffer })
    }

    pub const fn buffer(self) -> SlotBufferRef {
        self.buffer
    }
}

impl CommitRequest {
    /// Creates a Put commit correlated with the request that admitted it.
    pub const fn new_put(
        object_id: ObjectId,
        slot_ref: SlotRef,
        mutation_request_seq: RequestSeq,
    ) -> Self {
        Self {
            object_id,
            slot_ref,
            mutation_request_seq,
            base_version: None,
        }
    }

    /// Creates an Upsert commit with the fixed base version for Update mode.
    /// `base_version` is absent when the Upsert resolved to Put mode.
    pub const fn new_upsert(
        object_id: ObjectId,
        slot_ref: SlotRef,
        mutation_request_seq: RequestSeq,
        base_version: Option<SlotRef>,
    ) -> Self {
        Self {
            object_id,
            slot_ref,
            mutation_request_seq,
            base_version,
        }
    }

    pub fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }

    /// Returns the request sequence of the StartPut that owns this mutation.
    pub const fn mutation_request_seq(&self) -> RequestSeq {
        self.mutation_request_seq
    }

    /// Returns the fixed Update base, or `None` for Put-mode commits.
    pub const fn base_version(&self) -> Option<SlotRef> {
        self.base_version
    }
}

impl AbortPutRequest {
    pub fn object_id(&self) -> &ObjectId {
        match self {
            Self::Reserved { object_id, .. } | Self::Allocated { object_id, .. } => object_id,
        }
    }

    /// The installed placement, or None if the mutation has no allocated slot.
    pub const fn slot_ref(&self) -> Option<SlotRef> {
        match self {
            Self::Reserved { .. } => None,
            Self::Allocated { slot_ref, .. } => Some(*slot_ref),
        }
    }

    /// Returns the sequence of the StartPut that owns this mutation.
    pub const fn mutation_request_seq(&self) -> RequestSeq {
        match self {
            Self::Reserved {
                mutation_request_seq,
                ..
            }
            | Self::Allocated {
                mutation_request_seq,
                ..
            } => *mutation_request_seq,
        }
    }
}

impl StartGetRequest {
    pub const fn new(
        object_id: ObjectId,
        acquire_seq_num: AcquireSeqNum,
        destination_capacity: u64,
    ) -> Self {
        Self {
            object_id,
            acquire_seq_num,
            destination_capacity,
        }
    }

    pub fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn acquire_seq_num(&self) -> AcquireSeqNum {
        self.acquire_seq_num
    }

    pub const fn destination_capacity(&self) -> u64 {
        self.destination_capacity
    }
}

impl StableMetadataQueryRequest {
    /// Creates a query for the stable metadata of the segment `segment_ref` names.
    pub const fn new(segment_ref: SegmentRef) -> Self {
        Self { segment_ref }
    }

    /// Returns the queried peer and segment.
    pub const fn segment_ref(&self) -> SegmentRef {
        self.segment_ref
    }
}

impl StableSegmentMetadata {
    /// Creates metadata valid for one segment registration epoch.
    ///
    /// `transport_metadata` is the segment's own NIXL metadata, and
    /// `connection_metadata` is the owning peer's agent-wide NIXL metadata.
    pub fn new(
        pool_epoch: PoolEpoch,
        remote_descriptor: NixlRemoteDescriptor,
        transport_metadata: Vec<u8>,
        connection_metadata: Vec<u8>,
    ) -> Self {
        Self {
            pool_epoch,
            remote_descriptor,
            transport_metadata,
            connection_metadata,
        }
    }

    /// Returns the registration epoch that fences this metadata.
    pub const fn pool_epoch(&self) -> PoolEpoch {
        self.pool_epoch
    }

    /// Returns the NIXL descriptor for the registered segment.
    pub const fn remote_descriptor(&self) -> &NixlRemoteDescriptor {
        &self.remote_descriptor
    }

    /// Returns the opaque NIXL metadata for the registered segment.
    ///
    /// It describes only the segment's memory. A client must load
    /// [`Self::connection_metadata`] first to be able to use it.
    pub fn transport_metadata(&self) -> &[u8] {
        &self.transport_metadata
    }

    /// Returns the owning peer's opaque agent-wide NIXL metadata.
    ///
    /// It holds the connection information a client needs before it can load
    /// [`Self::transport_metadata`] and transfer to the segment.
    pub fn connection_metadata(&self) -> &[u8] {
        &self.connection_metadata
    }
}

impl SizeQueryRequest {
    pub const fn new(object_id: ObjectId) -> Self {
        Self { object_id }
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }
}

impl CompletionRecord {
    pub const fn new(peer_id: PeerId, acquire_seq_num: AcquireSeqNum) -> Self {
        Self {
            peer_id,
            acquire_seq_num,
        }
    }

    pub const fn peer_id(self) -> PeerId {
        self.peer_id
    }

    pub const fn acquire_seq_num(self) -> AcquireSeqNum {
        self.acquire_seq_num
    }
}

impl WriteFailed {
    /// Reports that a write into `slot_ref` failed for `reason`.
    pub const fn new(slot_ref: SlotRef, reason: WriteFailureReason) -> Self {
        Self { slot_ref, reason }
    }

    /// Returns the slot that was written.
    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }

    /// Returns how the write failed.
    pub const fn reason(&self) -> WriteFailureReason {
        self.reason
    }
}

impl TryFrom<TransferError> for WriteFailureReason {
    type Error = TransferError;

    /// A pre-post fenced-peer rejection is not a failed remote write.
    fn try_from(error: TransferError) -> Result<Self, Self::Error> {
        Ok(match error {
            TransferError::RemoteDisconnected => Self::RemoteDisconnected,
            TransferError::BackendFailure => Self::BackendFailure,
            TransferError::CompletionLost => Self::CompletionLost,
            TransferError::PeerFenced => return Err(error),
        })
    }
}

impl From<WriteFailureReason> for TransferError {
    fn from(reason: WriteFailureReason) -> Self {
        match reason {
            WriteFailureReason::RemoteDisconnected => Self::RemoteDisconnected,
            WriteFailureReason::BackendFailure => Self::BackendFailure,
            WriteFailureReason::CompletionLost => Self::CompletionLost,
        }
    }
}

impl CompletionNotif {
    pub fn new(completions: Vec<CompletionRecord>) -> Self {
        Self { completions }
    }

    pub fn completions(&self) -> &[CompletionRecord] {
        &self.completions
    }
}

impl ClearRequest {
    pub const fn new(object_id: ObjectId) -> Self {
        Self { object_id }
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }
}

impl NixlRemoteDescriptor {
    /// Creates the remote descriptor for one registered region.
    pub fn new(
        base_address: u64,
        device_id: u64,
        memory_type: MemoryType,
        remote_agent: String,
    ) -> Self {
        Self {
            base_address,
            device_id,
            memory_type,
            remote_agent,
        }
    }

    /// Returns the remote base address of the registered region.
    pub const fn base_address(&self) -> u64 {
        self.base_address
    }

    /// Returns the NIXL device identifier used by the registered region.
    pub const fn device_id(&self) -> u64 {
        self.device_id
    }

    /// Returns the NIXL memory type of the registered region.
    pub const fn memory_type(&self) -> MemoryType {
        self.memory_type
    }

    /// Returns the NIXL name of the agent that registered the region.
    pub fn remote_agent(&self) -> &str {
        &self.remote_agent
    }
}

impl SegmentInfo {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        segment_id: SegmentId,
        region_id: RegionId,
        pool_epoch: PoolEpoch,
        remote_descriptor: NixlRemoteDescriptor,
        capacity: SegmentCapacity,
        allocation_constraints: AllocationConstraints,
        total_capacity_bytes: u64,
        transport_metadata: Vec<u8>,
    ) -> Self {
        let capacity_authority = match &capacity {
            SegmentCapacity::NsClient(_) => AllocationAuthority::NsClient,
            SegmentCapacity::Manager => AllocationAuthority::Manager,
        };
        debug_assert_eq!(
            segment_id.allocation_authority(),
            capacity_authority,
            "segment ID authority must match segment capacity authority"
        );
        Self {
            segment_id,
            region_id,
            pool_epoch,
            remote_descriptor,
            capacity,
            allocation_constraints,
            total_capacity_bytes,
            transport_metadata,
        }
    }

    pub const fn segment_id(&self) -> SegmentId {
        self.segment_id
    }

    pub const fn region_id(&self) -> RegionId {
        self.region_id
    }

    pub const fn pool_epoch(&self) -> PoolEpoch {
        self.pool_epoch
    }

    pub const fn memory_type(&self) -> MemoryType {
        self.remote_descriptor.memory_type()
    }

    /// Returns the NIXL descriptor peers use to reach this segment remotely.
    pub const fn remote_descriptor(&self) -> &NixlRemoteDescriptor {
        &self.remote_descriptor
    }

    pub const fn allocation_authority(&self) -> AllocationAuthority {
        self.segment_id.allocation_authority()
    }

    pub const fn allocation_constraints(&self) -> AllocationConstraints {
        self.allocation_constraints
    }

    pub const fn total_capacity_bytes(&self) -> u64 {
        self.total_capacity_bytes
    }

    pub const fn capacity_report(&self) -> Option<&CapacityReport> {
        match &self.capacity {
            SegmentCapacity::NsClient(report) => Some(report),
            SegmentCapacity::Manager => None,
        }
    }

    pub fn transport_metadata(&self) -> &[u8] {
        &self.transport_metadata
    }
}

impl RegisterRequest {
    pub fn new(
        protocol_version: ProtocolVersion,
        segments: Vec<SegmentInfo>,
        transport_metadata: Vec<u8>,
    ) -> Self {
        Self {
            protocol_version,
            segments,
            transport_metadata,
        }
    }

    pub const fn protocol_version(&self) -> ProtocolVersion {
        self.protocol_version
    }

    pub fn segments(&self) -> &[SegmentInfo] {
        &self.segments
    }

    pub fn transport_metadata(&self) -> &[u8] {
        &self.transport_metadata
    }
}

impl RejoinRequest {
    pub fn new(
        protocol_version: ProtocolVersion,
        peer_id: PeerId,
        segments: Vec<SegmentInfo>,
        transport_metadata: Vec<u8>,
    ) -> Self {
        Self {
            protocol_version,
            peer_id,
            segments,
            transport_metadata,
        }
    }

    pub const fn protocol_version(&self) -> ProtocolVersion {
        self.protocol_version
    }

    pub const fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    pub fn segments(&self) -> &[SegmentInfo] {
        &self.segments
    }

    pub fn transport_metadata(&self) -> &[u8] {
        &self.transport_metadata
    }
}

impl SlotBufferRef {
    pub const fn new(slot_ref: SlotRef, segment_id: SegmentId, offset: u64, length: u64) -> Self {
        Self {
            slot_ref,
            segment_id,
            offset,
            length,
        }
    }

    pub const fn slot_ref(self) -> SlotRef {
        self.slot_ref
    }

    pub const fn segment_id(self) -> SegmentId {
        self.segment_id
    }

    /// Returns the peer and segment that hold the buffer.
    pub const fn segment_ref(self) -> SegmentRef {
        SegmentRef::new(self.slot_ref.slot_id().peer_id(), self.segment_id)
    }

    /// Returns the pool epoch the buffer was placed under.
    pub const fn pool_epoch(self) -> PoolEpoch {
        self.slot_ref.pool_epoch()
    }

    pub const fn offset(self) -> u64 {
        self.offset
    }

    pub const fn length(self) -> u64 {
        self.length
    }
}

impl LocalPublish {
    pub const fn new(object_id: ObjectId, slot_ref: SlotRef, value_length: u64) -> Self {
        Self {
            object_id,
            slot_ref,
            value_length,
        }
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn value_length(&self) -> u64 {
        self.value_length
    }
}

impl DrainWithInvalidate {
    pub const fn new(object_id: ObjectId, slot_ref: SlotRef) -> Self {
        Self {
            object_id,
            slot_ref,
        }
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }
}

impl ReleaseAuthorization {
    pub const fn new(slot_ref: SlotRef) -> Self {
        Self { slot_ref }
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }
}

impl Heartbeat {
    pub fn new(peer_id: PeerId, pool_epochs: Vec<(SegmentId, PoolEpoch)>) -> Self {
        Self {
            peer_id,
            pool_epochs,
        }
    }

    pub const fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    pub fn pool_epochs(&self) -> &[(SegmentId, PoolEpoch)] {
        &self.pool_epochs
    }
}

impl InstallReadFence {
    pub const fn new(
        fence_owner: FenceOwner,
        object_id: ObjectId,
        slot_ref: SlotRef,
        kind: ReadFenceKind,
    ) -> Self {
        Self {
            fence_owner,
            object_id,
            slot_ref,
            kind,
        }
    }

    pub const fn fence_owner(&self) -> FenceOwner {
        self.fence_owner
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }

    pub const fn kind(&self) -> ReadFenceKind {
        self.kind
    }
}

impl ReadFenceInstalled {
    pub const fn new(fence_owner: FenceOwner, object_id: ObjectId, slot_ref: SlotRef) -> Self {
        Self {
            fence_owner,
            object_id,
            slot_ref,
        }
    }

    pub const fn fence_owner(&self) -> FenceOwner {
        self.fence_owner
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }
}

impl FenceOwner {
    pub const fn new(peer_id: PeerId, session_id: RpcSessionId, request_seq: RequestSeq) -> Self {
        Self {
            peer_id,
            session_id,
            request_seq,
        }
    }

    pub const fn peer_id(self) -> PeerId {
        self.peer_id
    }

    pub const fn session_id(self) -> RpcSessionId {
        self.session_id
    }

    pub const fn request_seq(self) -> RequestSeq {
        self.request_seq
    }
}

impl ResolveReadFence {
    pub const fn new(
        fence_owner: FenceOwner,
        object_id: ObjectId,
        slot_ref: SlotRef,
        resolution: FenceResolution,
    ) -> Self {
        Self {
            fence_owner,
            object_id,
            slot_ref,
            resolution,
        }
    }

    pub const fn fence_owner(&self) -> FenceOwner {
        self.fence_owner
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.slot_ref
    }

    pub const fn resolution(&self) -> FenceResolution {
        self.resolution
    }
}

impl ReadFenceResolved {
    pub const fn new(fence_owner: FenceOwner, object_id: ObjectId) -> Self {
        Self {
            fence_owner,
            object_id,
        }
    }

    pub const fn fence_owner(&self) -> FenceOwner {
        self.fence_owner
    }

    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }
}

#[cfg(test)]
mod tests {
    use super::AllocationConstraints;

    #[test]
    fn allocation_constraints_validate_size_alignment_and_rounding_boundaries() {
        for (minimum, maximum, alignment, valid) in [
            (1, 64, 8, true),
            (0, 64, 8, false),
            (64, 1, 8, false),
            (1, 64, 0, false),
            (1, 64, 3, false),
            (u64::MAX, u64::MAX, 1, true),
            (1, u64::MAX, 2, false),
            (1, u64::MAX - 7, 8, true),
            (1, u64::MAX - 6, 8, false),
            (1, 1 << 63, 1 << 63, true),
            (1, (1 << 63) + 1, 1 << 63, false),
        ] {
            let constraints = AllocationConstraints::new(minimum, maximum, alignment);
            assert_eq!(constraints.is_valid(), valid, "{constraints:?}");
        }
    }
}
