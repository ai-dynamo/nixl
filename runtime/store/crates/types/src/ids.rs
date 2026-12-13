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

use std::{fmt, sync::Arc};

use crate::rpc::AllocationAuthority;

/// Opaque key bytes with an explicit length.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Key(Arc<[u8]>);

/// Structurally separate from [`Key`]. Caller-managed.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Namespace(Arc<[u8]>);

/// Store configuration shared by every API and protocol validation boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdentifierLimits {
    maximum_key_length: usize,
    maximum_namespace_length: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdentifierTooLong {
    length: usize,
    maximum: usize,
}

/// Authoritative object identity: `(namespace, key)`.
#[derive(Clone, Eq, PartialEq, Hash)]
pub struct ObjectId {
    namespace: Namespace,
    key: Key,
}

/// Cluster-unique participant identity, minted by the Manager at registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PeerId(u64);

/// Allocator-assigned index, unique within a peer (disjoint across that peer's segments).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SlotIndex(u64);

/// Global physical slot identity: `(peer_id, slot_index)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SlotId {
    peer_id: PeerId,
    slot_index: SlotIndex,
}

/// Registered-memory incarnation of a segment. Monotonic; never reused.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct PoolEpoch(u64);

/// Occupancy counter of a slot. Advances on physical free.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct SlotGeneration(u64);

/// Pinned occupancy: `(SlotId, pool_epoch, slot_generation)`. Never reused.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SlotRef {
    slot_id: SlotId,
    pool_epoch: PoolEpoch,
    slot_generation: SlotGeneration,
}

/// Generation-fenced reference to a slot in the NSClient local segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LocalSlotRef {
    slot_index: SlotIndex,
    pool_epoch: PoolEpoch,
    slot_generation: SlotGeneration,
}

/// Stable identifier for one configured size class.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SizeClassId(u32);

/// Per-client monotonic counter identifying a GET acquisition.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AcquireSeqNum(u64);

/// Identity of one NSClient-to-Manager RPC session.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RpcSessionId(u64);

/// Request identity allocated by one endpoint within an RPC session.
/// Allocation is monotonic; wire order may differ. Responses copy the request's
/// sequence without advancing the responding endpoint's counter.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct RequestSeq(u64);

/// Highest contiguous response sequence acknowledged by the requester.
/// Reserved for future replay support; the current transport sends no such ack.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct ResponseAckSeq(u64);

/// IPC attachment of an NSConnector to an NSClient.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct IpcSessionId(u64);

/// Session-local ID linking an IPC copy phase to its store operation.
/// Serialized as its `u64`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct IpcOperationId(u64);

/// NSClient-local identity for one live staging allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct StagingAllocationId(u64);

/// Registered region within a node's pool slab.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RegionId(u64);

/// Segment identity on a peer (local segment or global segment).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SegmentId(u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SegmentIdError {
    #[error("segment ID exceeds the 63-bit range")]
    OutOfRange,
}

/// Cluster-wide segment identity: `(peer_id, segment_id)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SegmentRef {
    peer_id: PeerId,
    segment_id: SegmentId,
}

/// Monotonic sequence of a capacity report from one segment owner.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct CapacityReportSeq(u64);

/// Highest Manager allocation claim reflected in a capacity report.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct ManagerClaimSeq(u64);

impl IdentifierLimits {
    pub const fn new(maximum_key_length: usize, maximum_namespace_length: usize) -> Self {
        Self {
            maximum_key_length,
            maximum_namespace_length,
        }
    }

    pub const fn maximum_key_length(self) -> usize {
        self.maximum_key_length
    }

    pub const fn maximum_namespace_length(self) -> usize {
        self.maximum_namespace_length
    }
}

impl Key {
    pub fn try_new(bytes: &[u8], limits: IdentifierLimits) -> Result<Self, IdentifierTooLong> {
        validate_identifier_length(bytes.len(), limits.maximum_key_length)?;
        Ok(Self(Arc::from(bytes)))
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Namespace {
    pub fn try_new(bytes: &[u8], limits: IdentifierLimits) -> Result<Self, IdentifierTooLong> {
        validate_identifier_length(bytes.len(), limits.maximum_namespace_length)?;
        Ok(Self(Arc::from(bytes)))
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl IdentifierTooLong {
    pub const fn length(self) -> usize {
        self.length
    }

    pub const fn maximum(self) -> usize {
        self.maximum
    }
}

impl ObjectId {
    pub const fn new(namespace: Namespace, key: Key) -> Self {
        Self { namespace, key }
    }

    pub const fn namespace(&self) -> &Namespace {
        &self.namespace
    }

    pub const fn key(&self) -> &Key {
        &self.key
    }
}

impl fmt::Debug for ObjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let namespace = self.namespace.as_bytes();
        let key = self.key.as_bytes();
        f.debug_struct("ObjectId")
            .field("namespace_len", &namespace.len())
            .field("namespace", &fmt::from_fn(|f| fmt_preview(f, namespace)))
            .field("key_len", &key.len())
            .field("key", &fmt::from_fn(|f| fmt_preview(f, key)))
            .finish()
    }
}

fn fmt_preview(f: &mut fmt::Formatter<'_>, bytes: &[u8]) -> fmt::Result {
    const EDGE_BYTES: usize = 8;
    if bytes.len() <= 2 * EDGE_BYTES {
        return write!(f, "\"{}\"", bytes.escape_ascii());
    }

    write!(
        f,
        "\"{}\"...\"{}\"",
        bytes[..EDGE_BYTES].escape_ascii(),
        bytes[bytes.len() - EDGE_BYTES..].escape_ascii(),
    )
}

fn validate_identifier_length(length: usize, maximum: usize) -> Result<(), IdentifierTooLong> {
    if length > maximum {
        return Err(IdentifierTooLong { length, maximum });
    }
    Ok(())
}

macro_rules! impl_u64_id {
    ($($type:ty),+ $(,)?) => {
        $(
            impl $type {
                pub const fn new(value: u64) -> Self {
                    Self(value)
                }

                pub const fn get(self) -> u64 {
                    self.0
                }
            }
        )+
    };
}

impl_u64_id!(
    PeerId,
    SlotIndex,
    AcquireSeqNum,
    RpcSessionId,
    RequestSeq,
    IpcSessionId,
    IpcOperationId,
    StagingAllocationId,
    RegionId,
);

impl SlotIndex {
    /// The first slot index of NSClient-owned segments. The Manager numbers the
    /// slots of a peer's Manager-owned segments below it, so the two never
    /// collide.
    pub const FIRST_LOCAL: Self = Self(1 << 63);
}

impl SegmentId {
    const AUTHORITY_BIT: u64 = 1 << 63;

    pub const fn try_new(id: u64, authority: AllocationAuthority) -> Result<Self, SegmentIdError> {
        if id >= Self::AUTHORITY_BIT {
            return Err(SegmentIdError::OutOfRange);
        }
        let tag = match authority {
            AllocationAuthority::NsClient => 0,
            AllocationAuthority::Manager => Self::AUTHORITY_BIT,
        };
        Ok(Self(id | tag))
    }

    /// Returns the caller-visible segment ID without its internal authority tag.
    pub const fn get(self) -> u64 {
        self.0 & !Self::AUTHORITY_BIT
    }

    pub const fn allocation_authority(self) -> AllocationAuthority {
        if self.0 & Self::AUTHORITY_BIT == 0 {
            AllocationAuthority::NsClient
        } else {
            AllocationAuthority::Manager
        }
    }
}

impl SizeClassId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl PoolEpoch {
    pub const INITIAL: Self = Self(1);

    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    pub const fn checked_next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(value) => Some(Self(value)),
            None => None,
        }
    }
}

impl SlotGeneration {
    pub const INITIAL: Self = Self(1);

    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    pub const fn checked_next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(value) => Some(Self(value)),
            None => None,
        }
    }
}

impl SlotId {
    pub const fn new(peer_id: PeerId, slot_index: SlotIndex) -> Self {
        Self {
            peer_id,
            slot_index,
        }
    }

    pub const fn peer_id(self) -> PeerId {
        self.peer_id
    }

    pub const fn slot_index(self) -> SlotIndex {
        self.slot_index
    }
}

impl SlotRef {
    pub const fn new(
        slot_id: SlotId,
        pool_epoch: PoolEpoch,
        slot_generation: SlotGeneration,
    ) -> Self {
        Self {
            slot_id,
            pool_epoch,
            slot_generation,
        }
    }

    pub const fn slot_id(self) -> SlotId {
        self.slot_id
    }

    pub const fn pool_epoch(self) -> PoolEpoch {
        self.pool_epoch
    }

    pub const fn slot_generation(self) -> SlotGeneration {
        self.slot_generation
    }
}

impl LocalSlotRef {
    pub const fn new(
        slot_index: SlotIndex,
        pool_epoch: PoolEpoch,
        slot_generation: SlotGeneration,
    ) -> Self {
        Self {
            slot_index,
            pool_epoch,
            slot_generation,
        }
    }

    pub const fn slot_index(self) -> SlotIndex {
        self.slot_index
    }

    pub const fn pool_epoch(self) -> PoolEpoch {
        self.pool_epoch
    }

    pub const fn slot_generation(self) -> SlotGeneration {
        self.slot_generation
    }
}

impl SegmentRef {
    pub const fn new(peer_id: PeerId, segment_id: SegmentId) -> Self {
        Self {
            peer_id,
            segment_id,
        }
    }

    pub const fn peer_id(self) -> PeerId {
        self.peer_id
    }

    pub const fn segment_id(self) -> SegmentId {
        self.segment_id
    }
}

impl CapacityReportSeq {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }
}

impl ManagerClaimSeq {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    pub const fn next(self) -> Self {
        assert!(self.0 != u64::MAX);
        Self(self.0 + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_id_debug_escapes_short_identifiers() {
        let limits = IdentifierLimits::new(16, 16);
        let object = ObjectId::new(
            Namespace::try_new(b"namespace-name\n\"", limits).unwrap(),
            Key::try_new(b"v\0\xff\\", limits).unwrap(),
        );

        assert_eq!(
            format!("{object:?}"),
            r#"ObjectId { namespace_len: 16, namespace: "namespace-name\n\"", key_len: 4, key: "v\x00\xff\\" }"#,
        );
    }

    #[test]
    fn object_id_debug_bounds_both_identifier_previews() {
        let namespace = [b"ns-start".as_slice(), &[b'n'; 1024], b"ns-end!!"].concat();
        let key = [b"key-head".as_slice(), &[b'k'; 2048], b"key-tail"].concat();
        let limits = IdentifierLimits::new(key.len(), namespace.len());
        let object = ObjectId::new(
            Namespace::try_new(&namespace, limits).unwrap(),
            Key::try_new(&key, limits).unwrap(),
        );

        assert_eq!(
            format!("{object:?}"),
            r#"ObjectId { namespace_len: 1040, namespace: "ns-start"..."ns-end!!", key_len: 2064, key: "key-head"..."key-tail" }"#,
        );
    }

    #[test]
    fn segment_id_encodes_allocation_authority() {
        let local = SegmentId::try_new(7, AllocationAuthority::NsClient).unwrap();
        let global = SegmentId::try_new(7, AllocationAuthority::Manager).unwrap();

        assert_eq!(local.get(), 7);
        assert_eq!(global.get(), 7);
        assert_eq!(local.allocation_authority(), AllocationAuthority::NsClient);
        assert_eq!(global.allocation_authority(), AllocationAuthority::Manager);
        assert_ne!(local, global);
    }

    #[test]
    fn segment_id_rejects_values_that_overlap_the_authority_bit() {
        assert!(SegmentId::try_new((1 << 63) - 1, AllocationAuthority::Manager).is_ok());
        let error = SegmentId::try_new(1 << 63, AllocationAuthority::NsClient).unwrap_err();
        assert_eq!(error, SegmentIdError::OutOfRange);
        assert!(SegmentId::try_new(u64::MAX, AllocationAuthority::Manager).is_err());
    }
}
