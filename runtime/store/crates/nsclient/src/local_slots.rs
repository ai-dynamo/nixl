// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner state of NSClient's Local slots.
//!
//! [`LocalSlots`] owns each Local segment's allocator alongside one record per
//! slot that has been handed out, keyed by its AllocationSerial and holding a
//! physical slot index and a state (PROPOSED, BOUND, ORPHANED or
//! QUARANTINED). One mutex per segment guards the allocator, serial counter,
//! and slot records, so every reservation and lifecycle change is atomic.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use anodized::spec;
use nixl_store_allocator::{LocalSegmentAllocator, SlotAllocation};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, AllocationSerial, IpcBufferRef, PeerId, PoolEpoch,
    RegionId, SegmentId, SegmentRef, SlotBufferRef, SlotIndex, SlotRef,
};
use tracing::{debug, warn};

/// Every Local slot of NSClient, by segment. The default has no Local
/// segment, for a node that has none.
#[derive(Debug, Default)]
pub struct LocalSlots {
    /// In ascending segment-ID order.
    segments: Vec<Segment>,
}

#[derive(Debug)]
struct Segment {
    id: SegmentId,
    pool_epoch: PoolEpoch,
    constraints: AllocationConstraints,
    state: Mutex<SegmentState>,
}

/// One segment's allocator and slot records, guarded together.
#[derive(Debug)]
struct SegmentState {
    allocator: LocalSegmentAllocator,
    last_serial: AllocationSerial,
    slots: HashMap<AllocationSerial, SlotRecord>,
}

#[derive(Debug)]
struct SlotRecord {
    index: SlotIndex,
    state: SlotState,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum SlotState {
    /// Allocated for a PUT whose outcome is not settled.
    Proposed,
    /// Committed by the Manager; holds a value.
    Bound {
        peer: PeerId,
        range: IpcBufferRef,
        local_ref_count: u64,
        release_authorized: bool,
    },
    /// Allocated while the Manager's view of it is unknown.
    Orphaned { peer: PeerId },
    /// Allocated for good: was the source of a failed NIXL write that may
    /// still read it.
    Quarantined,
}

/// Move-only handle to one PROPOSED Local slot.
///
/// Only [`LocalSlots::propose`] makes one, and each operation that settles
/// the slot consumes it. Dropping it leaves the slot PROPOSED.
#[derive(Debug)]
pub struct LocalSlot {
    region_id: RegionId,
    /// Covers the whole allocated slot.
    proposal: SlotBufferRef,
    value_length: u64,
}

/// Move-only handle to one local reader reference on a BOUND Local slot.
///
/// Only [`LocalSlots::acquire_local`] makes one, and
/// [`LocalSlots::release_local`] consumes it. Dropping it leaves the slot
/// pinned so an aborted task never frees memory a connector may still read.
#[derive(Debug)]
pub struct LocalPin {
    segment_id: SegmentId,
    serial: AllocationSerial,
    range: IpcBufferRef,
}

/// Outcome of trying to pin a BOUND Local slot for a local reader.
#[derive(Debug)]
pub enum LocalAcquire {
    Pinned(LocalPin),
    BufferTooSmall { required_length: u64 },
    Miss,
}

/// Slots of one segment per state, for the stop log.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SlotCounts {
    pub proposed: u64,
    pub bound: u64,
    pub orphaned: u64,
    pub quarantined: u64,
    /// Bytes of the allocated slots. Buddy blocks of different sizes
    /// overlap, so this is the measure of use, not a count of free slots.
    pub allocated_bytes: u64,
}

impl LocalSlots {
    /// Owns the allocators of distinct Local segments for their registered epochs.
    pub fn new(segments: Vec<(LocalSegmentAllocator, PoolEpoch, AllocationConstraints)>) -> Self {
        let mut segments: Vec<_> = segments
            .into_iter()
            .map(|(allocator, pool_epoch, constraints)| Segment {
                id: allocator.segment_id(),
                pool_epoch,
                constraints,
                state: Mutex::new(SegmentState {
                    allocator,
                    last_serial: AllocationSerial::UNISSUED,
                    slots: HashMap::new(),
                }),
            })
            .collect();
        segments.sort_unstable_by_key(|segment| segment.id.get());
        Self { segments }
    }

    /// Allocates a slot for a value of `value_length` bytes in the first
    /// segment, in segment-ID order, whose object-size limits admit the value
    /// and that has a free block, and marks it PROPOSED. `peer` is the peer ID
    /// the Manager gave this NSClient. Returns `None` when no segment fits.
    #[must_use]
    pub fn propose(&self, peer: PeerId, value_length: u64) -> Option<LocalSlot> {
        self.segments.iter().find_map(|segment| {
            if value_length < segment.constraints.minimum_object_size_bytes()
                || value_length > segment.constraints.maximum_object_size_bytes()
            {
                return None;
            }
            let (allocation, serial) = segment.state.lock().unwrap().propose(value_length)?;
            let slot_ref = SlotRef::new(
                SegmentRef::new(peer, segment.id),
                segment.pool_epoch,
                serial,
            );
            Some(LocalSlot {
                region_id: allocation.region_id(),
                proposal: SlotBufferRef::new(slot_ref, allocation.offset(), allocation.capacity()),
                value_length,
            })
        })
    }

    /// Releases an unpublished reservation and discards its serial record.
    pub fn release_unpublished(&self, slot: LocalSlot) {
        let serial = slot.slot_ref().allocation_serial();
        self.lock(slot.segment_id()).free(serial);
    }

    /// PROPOSED → BOUND, once the Manager has committed the slot.
    pub fn bind(&self, slot: LocalSlot) {
        let serial = slot.slot_ref().allocation_serial();
        let peer = slot.slot_ref().slot_id().peer_id();
        let range = slot.range();
        self.lock(slot.segment_id()).settle(
            serial,
            SlotState::Bound {
                peer,
                range,
                local_ref_count: 0,
                release_authorized: false,
            },
        );
    }

    /// PROPOSED → ORPHANED, when the Manager's view of the slot is unknown.
    pub fn orphan(&self, slot: LocalSlot) {
        let serial = slot.slot_ref().allocation_serial();
        let peer = slot.slot_ref().slot_id().peer_id();
        self.lock(slot.segment_id())
            .settle(serial, SlotState::Orphaned { peer });
    }

    /// PROPOSED → QUARANTINED: keeps the slot allocated for good. For the
    /// source of a failed NIXL write to a remote slot: NSClient cannot tell
    /// whether NIXL has stopped reading the slot.
    pub fn quarantine(&self, slot: LocalSlot) {
        let serial = slot.slot_ref().allocation_serial();
        self.lock(slot.segment_id())
            .settle(serial, SlotState::Quarantined);
    }

    /// Pins `slot_ref` for a local reader whose destination buffer holds up to
    /// `destination_capacity` bytes.
    #[must_use]
    pub fn acquire_local(&self, slot_ref: SlotRef, destination_capacity: u64) -> LocalAcquire {
        let Some(mut state) = self.lock_by_slot_ref(slot_ref) else {
            return LocalAcquire::Miss;
        };
        state.acquire_local(slot_ref, destination_capacity)
    }

    /// Releases one reader pin. The last pin frees the slot once the Manager
    /// has authorized release.
    pub fn release_local(&self, pin: LocalPin) {
        self.lock(pin.segment_id).release_local(pin.serial);
    }

    /// Records the Manager's `ReleaseAuthorization` for `slot_ref`, freeing
    /// the slot immediately when no local reader holds it. Stale, duplicate,
    /// or unmatched authorizations are ignored.
    pub fn authorize_release(&self, slot_ref: SlotRef) {
        let Some(mut state) = self.lock_by_slot_ref(slot_ref) else {
            debug!(
                ?slot_ref,
                "ignoring ReleaseAuthorization for unknown or unmatched Local slot"
            );
            return;
        };
        state.authorize_release(slot_ref);
    }

    /// Returns each segment's counts, in segment-ID order.
    pub fn counts(&self) -> Vec<(SegmentId, SlotCounts)> {
        self.segments
            .iter()
            .map(|segment| (segment.id, segment.state.lock().unwrap().counts()))
            .collect()
    }

    fn lock_by_slot_ref(&self, slot_ref: SlotRef) -> Option<MutexGuard<'_, SegmentState>> {
        let id = slot_ref.segment_ref().segment_id();
        if id.allocation_authority() != AllocationAuthority::NsClient {
            return None;
        }
        let position = self
            .segments
            .binary_search_by_key(&id.get(), |segment| segment.id.get())
            .ok()?;
        let segment = &self.segments[position];
        if segment.pool_epoch != slot_ref.pool_epoch() {
            return None;
        }
        Some(segment.state.lock().unwrap())
    }

    fn segment(&self, id: SegmentId) -> &Segment {
        let position = self
            .segments
            .binary_search_by_key(&id.get(), |segment| segment.id.get())
            .unwrap_or_else(|_| {
                panic!("a Local handle names Local segment {id:?}, which is not held")
            });
        &self.segments[position]
    }

    fn lock(&self, id: SegmentId) -> MutexGuard<'_, SegmentState> {
        self.segment(id).state.lock().unwrap()
    }
}

impl LocalSlot {
    pub const fn segment_id(&self) -> SegmentId {
        self.proposal.segment_id()
    }

    pub const fn slot_ref(&self) -> SlotRef {
        self.proposal.slot_ref()
    }

    /// The bytes the connector writes: the slot's region and offset, the
    /// value's length and the segment's pool epoch.
    pub const fn range(&self) -> IpcBufferRef {
        IpcBufferRef::new(
            self.region_id,
            self.proposal.offset(),
            self.value_length,
            self.proposal.pool_epoch(),
        )
    }

    /// The slot as proposed to the Manager: its reference, segment, offset
    /// and capacity. The Manager accounts for the full reserved capacity.
    pub const fn proposal(&self) -> SlotBufferRef {
        self.proposal
    }
}

impl LocalPin {
    /// The committed value's byte range in its Local region.
    pub const fn range(&self) -> IpcBufferRef {
        self.range
    }
}

impl SegmentState {
    fn is_proposed(&self, serial: AllocationSerial) -> bool {
        self.slots
            .get(&serial)
            .is_some_and(|record| record.state == SlotState::Proposed)
    }

    fn is_pinned_bound(&self, serial: AllocationSerial) -> bool {
        self.slots.get(&serial).is_some_and(|record| {
            matches!(
                record.state,
                SlotState::Bound {
                    local_ref_count: 1..,
                    ..
                }
            )
        })
    }

    fn allocation_held(&self, serial: AllocationSerial) -> bool {
        self.slots
            .get(&serial)
            .is_some_and(|record| self.allocator.is_allocated(record.index) == Ok(true))
    }

    #[spec(ensures: |ret| ret.as_ref().is_none_or(|(_, serial)| {
        self.is_proposed(*serial) && self.allocation_held(*serial)
    }))]
    fn propose(&mut self, value_length: u64) -> Option<(SlotAllocation, AllocationSerial)> {
        let serial = self.last_serial.checked_next()?;
        let allocation = self.allocator.allocate(value_length).ok()?;
        self.last_serial = serial;
        if serial.get() == u64::MAX {
            warn!(
                segment_id = self.allocator.segment_id().get(),
                "Local allocation serials exhausted for this segment epoch"
            );
        }
        let prior = self.slots.insert(
            serial,
            SlotRecord {
                index: allocation.slot_index(),
                state: SlotState::Proposed,
            },
        );
        debug_assert!(prior.is_none());
        Some((allocation, serial))
    }

    fn free_allocated(&mut self, serial: AllocationSerial) {
        let index = self.slots[&serial].index;
        let segment_id = self.allocator.segment_id();
        self.allocator.release(index).unwrap_or_else(|error| {
            panic!("Local segment {segment_id:?} could not release allocation {serial:?}: {error}")
        });
        self.slots.remove(&serial);
    }

    #[spec(requires: self.is_proposed(serial), ensures: !self.slots.contains_key(&serial))]
    fn free(&mut self, serial: AllocationSerial) {
        self.free_allocated(serial);
    }

    #[spec(requires: self.is_proposed(serial), ensures: self.allocation_held(serial))]
    fn settle(&mut self, serial: AllocationSerial, state: SlotState) {
        self.slots
            .get_mut(&serial)
            .expect("a PROPOSED slot has a record")
            .state = state;
    }

    fn acquire_local(&mut self, slot: SlotRef, destination_capacity: u64) -> LocalAcquire {
        let serial = slot.allocation_serial();
        let Some(record) = self.slots.get_mut(&serial) else {
            return LocalAcquire::Miss;
        };
        let SlotState::Bound {
            peer,
            range,
            local_ref_count,
            release_authorized,
        } = &mut record.state
        else {
            return LocalAcquire::Miss;
        };
        if *peer != slot.segment_ref().peer_id() || *release_authorized {
            return LocalAcquire::Miss;
        }
        if range.length() > destination_capacity {
            return LocalAcquire::BufferTooSmall {
                required_length: range.length(),
            };
        }
        let Some(next_refs) = local_ref_count.checked_add(1) else {
            return LocalAcquire::Miss;
        };
        *local_ref_count = next_refs;
        LocalAcquire::Pinned(LocalPin {
            segment_id: slot.segment_ref().segment_id(),
            serial,
            range: *range,
        })
    }

    #[spec(requires: self.is_pinned_bound(serial))]
    fn release_local(&mut self, serial: AllocationSerial) {
        let record = self
            .slots
            .get_mut(&serial)
            .expect("a pinned BOUND slot has a record");
        let SlotState::Bound {
            local_ref_count,
            release_authorized,
            ..
        } = &mut record.state
        else {
            unreachable!("a pinned slot is BOUND");
        };
        *local_ref_count = local_ref_count
            .checked_sub(1)
            .expect("a pinned BOUND slot has local_ref_count > 0");
        if *local_ref_count == 0 && *release_authorized {
            self.free_allocated(serial);
        }
    }

    fn authorize_release(&mut self, slot: SlotRef) {
        let serial = slot.allocation_serial();
        let expected_peer = slot.segment_ref().peer_id();
        let Some(record) = self.slots.get_mut(&serial) else {
            debug!(
                ?slot,
                "ignoring ReleaseAuthorization for an unknown Local reservation"
            );
            return;
        };
        match &mut record.state {
            SlotState::Bound {
                peer,
                local_ref_count,
                release_authorized,
                ..
            } if *peer == expected_peer => {
                *release_authorized = true;
                if *local_ref_count == 0 {
                    self.free_allocated(serial);
                }
            }
            SlotState::Orphaned { peer } if *peer == expected_peer => self.free_allocated(serial),
            _ => debug!(
                ?slot,
                "ignoring ReleaseAuthorization for an unmatched Local reservation"
            ),
        }
    }

    fn counts(&self) -> SlotCounts {
        let allocated_bytes = self.allocator.capacity_snapshot().rounded_allocated_bytes();
        let mut counts = SlotCounts {
            allocated_bytes,
            ..SlotCounts::default()
        };
        for record in self.slots.values() {
            match record.state {
                SlotState::Proposed => counts.proposed += 1,
                SlotState::Bound { .. } => counts.bound += 1,
                SlotState::Orphaned { .. } => counts.orphaned += 1,
                SlotState::Quarantined => counts.quarantined += 1,
            }
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use nixl_store_allocator::{
        BuddyArena, BuddyLayout, LocalSegmentAllocator, SlotArena, SlotClass, SlotClassLayout,
    };
    use nixl_store_types::internal::{
        AllocationAuthority, IpcBufferRef, LocalSlotProposal, PeerId, PoolEpoch, RegionId,
        SegmentId, SizeClassId, SlotIndex, SlotRef,
    };

    use super::*;

    const PEER: PeerId = PeerId::new(7);

    fn segment_id(id: u64) -> SegmentId {
        SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap()
    }

    fn local_index(ordinal: u64) -> SlotIndex {
        SlotIndex::new(ordinal)
    }

    /// The allocator of a segment of 128 bytes in blocks of 64 and 128
    /// bytes, numbered from `first`: `first` is the 128-byte block, the next
    /// two its halves.
    fn arena(region: u64, first: SlotIndex) -> BuddyArena {
        let layout = BuddyLayout::try_new(128, 64, 128).unwrap();
        BuddyArena::try_new(RegionId::new(region), first, layout).unwrap()
    }

    /// Segment `id` with slots from Local index `first_slot`.
    fn segment(
        id: u64,
        region: u64,
        first_slot: u64,
    ) -> (LocalSegmentAllocator, PoolEpoch, AllocationConstraints) {
        let first = local_index(first_slot);
        (
            LocalSegmentAllocator::new(segment_id(id), arena(region, first)),
            PoolEpoch::new(region + 10),
            AllocationConstraints::new(1, 128, 64),
        )
    }

    /// Segments 10 (region 2, Local slots 0..3) and 20 (region 3, Local
    /// slots 3..6), given out of order.
    fn two_segments() -> LocalSlots {
        LocalSlots::new(vec![segment(20, 3, 3), segment(10, 2, 0)])
    }

    fn counts_of(slots: &LocalSlots, id: u64) -> SlotCounts {
        slots
            .counts()
            .into_iter()
            .find(|(segment, _)| *segment == segment_id(id))
            .map(|(_, counts)| counts)
            .unwrap()
    }

    fn physical_index(slots: &LocalSlots, slot: SlotRef) -> SlotIndex {
        slots.lock(slot.segment_ref().segment_id()).slots[&slot.allocation_serial()].index
    }

    fn assert_whole_segments_consistent(slots: &LocalSlots) {
        for segment in &slots.segments {
            let state = segment.state.lock().unwrap();
            let mut indexes = std::collections::HashSet::new();
            for (&serial, record) in &state.slots {
                assert!(state.allocation_held(serial));
                assert!(indexes.insert(record.index));
            }
            assert_eq!(
                indexes.len() as u64,
                state.allocator.capacity_snapshot().allocated_slots()
            );
        }
    }

    #[test]
    fn local_slots_are_shared_between_threads() {
        fn shareable<T: Send + Sync>() {}
        fn sendable<T: Send>() {}
        shareable::<LocalSlots>();
        sendable::<LocalSlot>();
        sendable::<LocalPin>();
    }

    #[test]
    fn propose_checks_segment_object_size_constraints() {
        let slots = LocalSlots::new(vec![
            (
                LocalSegmentAllocator::new(segment_id(10), arena(2, local_index(0))),
                PoolEpoch::new(12),
                AllocationConstraints::new(64, 96, 64),
            ),
            segment(20, 3, 3),
        ]);

        let below = slots.propose(PEER, 32).unwrap();
        assert_eq!(below.segment_id(), segment_id(20));
        slots.release_unpublished(below);

        let above = slots.propose(PEER, 100).unwrap();
        assert_eq!(above.segment_id(), segment_id(20));
        slots.release_unpublished(above);

        let within = slots.propose(PEER, 80).unwrap();
        assert_eq!(within.segment_id(), segment_id(10));
        assert_eq!(within.range().length(), 80);
        assert_eq!(within.proposal().length(), 128);
        slots.release_unpublished(within);
    }

    #[test]
    fn propose_takes_the_first_fitting_segment() {
        let slots = two_segments();
        let first = slots.propose(PEER, 64).unwrap();
        let second = slots.propose(PEER, 64).unwrap();
        let third = slots.propose(PEER, 64).unwrap();

        assert_eq!(first.segment_id(), segment_id(10));
        assert_eq!(second.segment_id(), segment_id(10));
        assert_eq!(third.segment_id(), segment_id(20));
        for slot in [&first, &second, &third] {
            assert_eq!(slot.range().length(), 64);
            assert_eq!(slot.proposal().length(), 64);
            assert_eq!(slot.proposal().slot_ref(), slot.slot_ref());
            assert_eq!(slot.proposal().segment_id(), slot.segment_id());
            assert_eq!(slot.proposal().offset(), slot.range().offset());
            assert_eq!(slot.slot_ref().slot_id().peer_id(), PEER);
            assert_eq!(slot.slot_ref().pool_epoch(), slot.range().pool_epoch());
        }
        assert_eq!(
            first.range(),
            IpcBufferRef::new(RegionId::new(2), 0, 64, PoolEpoch::new(12))
        );
        assert_eq!(
            second.range(),
            IpcBufferRef::new(RegionId::new(2), 64, 64, PoolEpoch::new(12))
        );
        assert_eq!(
            third.range(),
            IpcBufferRef::new(RegionId::new(3), 0, 64, PoolEpoch::new(13))
        );
        assert_eq!(first.slot_ref().allocation_serial().get(), 1);
        assert_eq!(second.slot_ref().allocation_serial().get(), 2);
        assert_eq!(third.slot_ref().allocation_serial().get(), 1);
        assert_ne!(first.slot_ref().slot_id(), third.slot_ref().slot_id());
        assert_eq!(physical_index(&slots, first.slot_ref()), local_index(1));
        assert_eq!(physical_index(&slots, third.slot_ref()), local_index(4));
    }

    #[test]
    fn range_carries_the_value_length_and_proposal_the_capacity() {
        let slots = two_segments();
        let slot = slots.propose(PEER, 1).unwrap();
        assert_eq!(slot.range().length(), 1);
        assert_eq!(slot.proposal().length(), 64);
        assert_eq!(counts_of(&slots, 10).allocated_bytes, 64);
    }

    #[test]
    fn a_reused_slot_is_proposed_with_the_same_layout() {
        let slots = two_segments();
        let small = slots.propose(PEER, 1).unwrap();
        let (index, first) = (physical_index(&slots, small.slot_ref()), small.proposal());
        slots.release_unpublished(small);
        let full = slots.propose(PEER, 64).unwrap();
        assert_eq!(physical_index(&slots, full.slot_ref()), index);
        assert_eq!(
            (
                full.segment_id(),
                full.proposal().offset(),
                full.proposal().length()
            ),
            (first.segment_id(), first.offset(), first.length())
        );
        assert_eq!(full.range().length(), 64);
    }

    #[test]
    fn propose_returns_none_when_full() {
        let slots = two_segments();
        let held: Vec<_> = (0..4).map(|_| slots.propose(PEER, 64).unwrap()).collect();
        assert!(slots.propose(PEER, 64).is_none());
        assert!(slots.propose(PEER, 1).is_none());
        assert_eq!(held.len(), 4);
        assert_eq!(counts_of(&slots, 10).proposed, 2);
        assert_eq!(counts_of(&slots, 20).proposed, 2);
    }

    #[test]
    fn propose_returns_none_when_too_large() {
        let slots = two_segments();
        assert!(slots.propose(PEER, 129).is_none());
        assert!(slots.propose(PEER, 0).is_none());
        for (_, counts) in slots.counts() {
            assert_eq!(counts, SlotCounts::default());
        }
    }

    #[test]
    fn release_unpublished_issues_a_new_serial() {
        let slots = two_segments();
        let slot = slots.propose(PEER, 64).unwrap();
        let index = physical_index(&slots, slot.slot_ref());
        slots.release_unpublished(slot);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());

        let again = slots.propose(PEER, 64).unwrap();
        assert_eq!(physical_index(&slots, again.slot_ref()), index);
        assert_eq!(
            Some(again.slot_ref().allocation_serial()),
            AllocationSerial::new(1).checked_next()
        );
        assert_eq!(again.proposal().slot_ref(), again.slot_ref());
        slots.release_unpublished(again);
        assert_eq!(counts_of(&slots, 10).allocated_bytes, 0);
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn size_class_slots_follow_the_same_states() {
        // Two 64-byte slots from the first Local index.
        let class = SlotClassLayout::try_new(SlotIndex::new(0), 2, 64, 0, 64, 128).unwrap();
        let arena = SlotArena::try_new(
            RegionId::new(2),
            vec![SlotClass::new(SizeClassId::new(1), class)],
        )
        .unwrap();
        let slots = LocalSlots::new(vec![(
            LocalSegmentAllocator::new(segment_id(10), arena),
            PoolEpoch::new(12),
            AllocationConstraints::new(1, 64, 64),
        )]);

        let freed = slots.propose(PEER, 10).unwrap();
        let bound = slots.propose(PEER, 64).unwrap();
        assert!(slots.propose(PEER, 1).is_none());
        let index = physical_index(&slots, freed.slot_ref());
        slots.release_unpublished(freed);
        slots.bind(bound);

        let again = slots.propose(PEER, 64).unwrap();
        assert_eq!(physical_index(&slots, again.slot_ref()), index);
        assert_eq!(
            Some(again.slot_ref().allocation_serial()),
            Some(AllocationSerial::new(3))
        );
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                proposed: 1,
                bound: 1,
                orphaned: 0,
                quarantined: 0,
                allocated_bytes: 128,
            }
        );
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn serial_exhaustion_leaves_the_last_allocation_releasable() {
        let slots = LocalSlots::new(vec![segment(10, 2, 0)]);
        slots.lock(segment_id(10)).last_serial = AllocationSerial::new(u64::MAX - 1);
        let slot = slots.propose(PEER, 64).unwrap();
        let slot_ref = slot.slot_ref();
        assert_eq!(slot_ref.allocation_serial().get(), u64::MAX);
        slots.bind(slot);
        slots.authorize_release(slot_ref);
        assert!(slots.propose(PEER, 64).is_none());
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn bind_orphan_quarantine_are_counted() {
        let slots = two_segments();
        let bound = slots.propose(PEER, 64).unwrap();
        let orphaned = slots.propose(PEER, 64).unwrap();
        let quarantined = slots.propose(PEER, 64).unwrap();
        slots.bind(bound);
        slots.orphan(orphaned);
        slots.quarantine(quarantined);

        assert_eq!(
            slots.counts(),
            vec![
                (
                    segment_id(10),
                    SlotCounts {
                        proposed: 0,
                        bound: 1,
                        orphaned: 1,
                        quarantined: 0,
                        allocated_bytes: 128,
                    }
                ),
                (
                    segment_id(20),
                    SlotCounts {
                        proposed: 0,
                        bound: 0,
                        orphaned: 0,
                        quarantined: 1,
                        allocated_bytes: 64,
                    }
                ),
            ]
        );
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn dropped_handle_stays_proposed() {
        let slots = two_segments();
        {
            let _slot = slots.propose(PEER, 64).unwrap();
        }
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                proposed: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn every_proposed_slot_is_a_valid_local_proposal() {
        let slots = two_segments();
        let held: Vec<_> = std::iter::from_fn(|| slots.propose(PEER, 64)).collect();
        assert_eq!(held.len(), 4);
        for slot in &held {
            assert!(LocalSlotProposal::new(slot.proposal()).is_ok());
        }
    }

    #[test]
    fn default_has_no_segments() {
        let slots = LocalSlots::default();
        assert!(slots.propose(PEER, 1).is_none());
        assert!(slots.counts().is_empty());
    }

    #[test]
    fn concurrent_propose_and_release_never_share_a_slot() {
        let slots = Arc::new(two_segments());
        let live = Arc::new(Mutex::new(
            Vec::<(SegmentId, SlotIndex, IpcBufferRef)>::new(),
        ));
        let threads: Vec<_> = (0..8)
            .map(|thread| {
                let (slots, live) = (Arc::clone(&slots), Arc::clone(&live));
                thread::spawn(move || {
                    for round in 0..1000 {
                        let length = if (thread + round) % 3 == 0 { 128 } else { 64 };
                        let Some(slot) = slots.propose(PEER, length) else {
                            continue;
                        };
                        let index = physical_index(&slots, slot.slot_ref());
                        let range = slot.range();
                        {
                            let mut live = live.lock().unwrap();
                            for (segment, other_index, other) in live.iter() {
                                assert!(
                                    (*segment, *other_index) != (slot.segment_id(), index),
                                    "two live handles share a slot"
                                );
                                let overlap = other.region_id() == range.region_id()
                                    && other.offset() < range.offset() + range.length()
                                    && range.offset() < other.offset() + other.length();
                                assert!(!overlap, "two live handles share bytes");
                            }
                            live.push((slot.segment_id(), index, range));
                        }
                        thread::yield_now();
                        live.lock().unwrap().retain(|(segment, other, _)| {
                            (*segment, *other) != (slot.segment_id(), index)
                        });
                        slots.release_unpublished(slot);
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        for (_, counts) in slots.counts() {
            assert_eq!(counts, SlotCounts::default());
        }
        assert_whole_segments_consistent(&slots);
        assert!(live.lock().unwrap().is_empty());
    }

    /// Also fails when spec checks are off (no `--cfg anodized_panic`).
    #[test]
    #[should_panic(expected = "precondition failed")]
    fn release_unpublished_twice_breaks_the_contract() {
        let slots = two_segments();
        let slot = slots.propose(PEER, 64).unwrap();
        // A second handle to the same slot, which no caller outside tests
        // can make.
        let twin = LocalSlot {
            region_id: slot.region_id,
            proposal: slot.proposal,
            value_length: slot.value_length,
        };
        slots.release_unpublished(slot);
        slots.release_unpublished(twin);
    }

    #[test]
    fn authorize_release_frees_bound_and_orphaned_and_issues_new_serials() {
        let slots = two_segments();
        let bound = slots.propose(PEER, 64).unwrap();
        let orphaned = slots.propose(PEER, 64).unwrap();
        let (bound_ref, orphaned_ref) = (bound.slot_ref(), orphaned.slot_ref());
        let (bound_index, orphaned_index) = (
            physical_index(&slots, bound_ref),
            physical_index(&slots, orphaned_ref),
        );
        slots.bind(bound);
        slots.orphan(orphaned);

        slots.authorize_release(bound_ref);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                orphaned: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );

        slots.authorize_release(orphaned_ref);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());

        let reused_first = slots.propose(PEER, 64).unwrap();
        let reused_second = slots.propose(PEER, 64).unwrap();
        assert_eq!(physical_index(&slots, reused_first.slot_ref()), bound_index);
        assert_eq!(
            physical_index(&slots, reused_second.slot_ref()),
            orphaned_index
        );
        assert_eq!(reused_first.slot_ref().allocation_serial().get(), 3);
        assert_eq!(reused_second.slot_ref().allocation_serial().get(), 4);

        slots.release_unpublished(reused_first);
        slots.release_unpublished(reused_second);
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn authorize_release_waits_for_last_local_reader() {
        let slots = two_segments();

        // Order 1: authorize_release arrives while two local readers hold pins.
        let slot = slots.propose(PEER, 64).unwrap();
        let (slot_ref, expected_range) = (slot.slot_ref(), slot.range());
        let index = physical_index(&slots, slot_ref);
        slots.bind(slot);

        let LocalAcquire::Pinned(pin1) = slots.acquire_local(slot_ref, 64) else {
            panic!("expected Pinned");
        };
        let LocalAcquire::Pinned(pin2) = slots.acquire_local(slot_ref, 64) else {
            panic!("expected Pinned");
        };
        assert_eq!(pin1.range(), expected_range);
        assert_eq!(pin2.range(), expected_range);

        slots.authorize_release(slot_ref);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                bound: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );

        slots.release_local(pin1);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                bound: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );

        slots.release_local(pin2);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());

        // Order 2: reader releases before authorize_release arrives.
        let slot2 = slots.propose(PEER, 64).unwrap();
        let gen1 = AllocationSerial::new(1).checked_next().unwrap();
        assert_eq!(physical_index(&slots, slot2.slot_ref()), index);
        assert_eq!(slot2.slot_ref().allocation_serial(), gen1);
        let slot_ref2 = slot2.slot_ref();
        slots.bind(slot2);

        let LocalAcquire::Pinned(pin) = slots.acquire_local(slot_ref2, 64) else {
            panic!("expected Pinned");
        };
        slots.release_local(pin);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                bound: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );

        slots.authorize_release(slot_ref2);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());

        let slot3 = slots.propose(PEER, 64).unwrap();
        assert_eq!(physical_index(&slots, slot3.slot_ref()), index);
        assert_eq!(
            slot3.slot_ref().allocation_serial(),
            gen1.checked_next().unwrap()
        );
        slots.release_unpublished(slot3);
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn acquire_local_checks_capacity_without_pinning() {
        // Both segments share PoolEpoch::INITIAL, as at startup, so looking up
        // a slot in segment 20 selects segment 20 by its segment ID.
        let slots = LocalSlots::new(vec![
            (
                LocalSegmentAllocator::new(segment_id(10), arena(2, local_index(0))),
                PoolEpoch::INITIAL,
                AllocationConstraints::new(1, 128, 64),
            ),
            (
                LocalSegmentAllocator::new(segment_id(20), arena(3, local_index(3))),
                PoolEpoch::INITIAL,
                AllocationConstraints::new(1, 128, 64),
            ),
        ]);

        let slot = slots.propose(PEER, 40).unwrap();
        let slot_ref = slot.slot_ref();
        slots.bind(slot);

        assert!(matches!(
            slots.acquire_local(slot_ref, 39),
            LocalAcquire::BufferTooSmall {
                required_length: 40
            }
        ));
        slots.authorize_release(slot_ref);
        assert_eq!(counts_of(&slots, 10).allocated_bytes, 0);

        let filler = slots.propose(PEER, 128).unwrap();
        assert_eq!(filler.segment_id(), segment_id(10));
        let slot2 = slots.propose(PEER, 40).unwrap();
        assert_eq!(slot2.segment_id(), segment_id(20));
        let slot_ref2 = slot2.slot_ref();
        slots.bind(slot2);

        let LocalAcquire::Pinned(pin) = slots.acquire_local(slot_ref2, 40) else {
            panic!("expected Pinned at exact capacity");
        };
        assert_eq!(pin.range().length(), 40);
        assert_eq!(pin.range().region_id(), RegionId::new(3));

        slots.release_local(pin);
        slots.authorize_release(slot_ref2);
        slots.release_unpublished(filler);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());
        assert_eq!(counts_of(&slots, 20), SlotCounts::default());
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn slot_ref_lookup_does_not_lock_other_segments() {
        use std::sync::{Barrier, mpsc};
        use std::time::Duration;

        let slots = Arc::new(LocalSlots::new(vec![
            (
                LocalSegmentAllocator::new(segment_id(10), arena(2, local_index(0))),
                PoolEpoch::INITIAL,
                AllocationConstraints::new(1, 128, 64),
            ),
            (
                LocalSegmentAllocator::new(segment_id(20), arena(3, local_index(3))),
                PoolEpoch::INITIAL,
                AllocationConstraints::new(1, 128, 64),
            ),
        ]));

        let filler = slots.propose(PEER, 128).unwrap();
        assert_eq!(filler.segment_id(), segment_id(10));
        let slot2 = slots.propose(PEER, 64).unwrap();
        assert_eq!(slot2.segment_id(), segment_id(20));
        let slot_ref2 = slot2.slot_ref();
        slots.bind(slot2);

        let held_seg10 = slots.segment(segment_id(10)).state.lock().unwrap();
        let started = Arc::new(Barrier::new(2));
        let worker_started = Arc::clone(&started);
        let (tx, rx) = mpsc::channel();
        let worker_slots = Arc::clone(&slots);
        let worker = thread::spawn(move || {
            worker_started.wait();
            let LocalAcquire::Pinned(pin) = worker_slots.acquire_local(slot_ref2, 64) else {
                panic!("expected Pinned on segment 20");
            };
            worker_slots.release_local(pin);
            worker_slots.authorize_release(slot_ref2);
            tx.send(()).unwrap();
        });

        started.wait();
        let finished_while_seg10_locked = rx.recv_timeout(Duration::from_secs(5));
        drop(held_seg10);
        worker.join().unwrap();
        assert!(
            finished_while_seg10_locked.is_ok(),
            "acquire_local / authorize_release on segment 20 blocked on segment 10's mutex"
        );

        slots.release_unpublished(filler);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());
        assert_eq!(counts_of(&slots, 20), SlotCounts::default());
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn acquire_local_misses_once_release_is_authorized_or_mismatched() {
        let slots = two_segments();
        let bound = slots.propose(PEER, 64).unwrap();
        let bound_ref = bound.slot_ref();
        let epoch = bound_ref.pool_epoch();
        let serial = bound_ref.allocation_serial();
        slots.bind(bound);

        // Wrong PeerId, wrong PoolEpoch, wrong AllocationSerial (even with tiny capacity).
        let wrong_peer = SlotRef::new(
            SegmentRef::new(PeerId::new(99), segment_id(10)),
            epoch,
            serial,
        );
        assert!(matches!(
            slots.acquire_local(wrong_peer, 64),
            LocalAcquire::Miss
        ));
        assert!(matches!(
            slots.acquire_local(wrong_peer, 0),
            LocalAcquire::Miss
        ));

        let wrong_epoch_other_segment =
            SlotRef::new(bound_ref.segment_ref(), PoolEpoch::new(13), serial);
        let wrong_epoch_unknown = SlotRef::new(bound_ref.segment_ref(), PoolEpoch::new(99), serial);
        assert!(matches!(
            slots.acquire_local(wrong_epoch_other_segment, 64),
            LocalAcquire::Miss
        ));
        assert!(matches!(
            slots.acquire_local(wrong_epoch_unknown, 64),
            LocalAcquire::Miss
        ));

        let wrong_serial = SlotRef::new(
            bound_ref.segment_ref(),
            epoch,
            serial.checked_next().unwrap(),
        );
        assert!(matches!(
            slots.acquire_local(wrong_serial, 64),
            LocalAcquire::Miss
        ));

        let wrong_segment = SlotRef::new(SegmentRef::new(PEER, segment_id(20)), epoch, serial);
        assert!(matches!(
            slots.acquire_local(wrong_segment, 64),
            LocalAcquire::Miss
        ));
        slots.authorize_release(wrong_segment);

        // Once release_authorized is set while one pin holds the slot, new acquires miss.
        let LocalAcquire::Pinned(pin) = slots.acquire_local(bound_ref, 64) else {
            panic!("expected Pinned");
        };
        slots.authorize_release(bound_ref);
        assert!(matches!(
            slots.acquire_local(bound_ref, 64),
            LocalAcquire::Miss
        ));
        assert!(matches!(
            slots.acquire_local(bound_ref, 0),
            LocalAcquire::Miss
        ));
        slots.release_local(pin);
        assert!(matches!(
            slots.acquire_local(bound_ref, 64),
            LocalAcquire::Miss
        ));

        // Proposed, Orphaned, Quarantined, and unknown SlotIndex all return Miss.
        let proposed = slots.propose(PEER, 64).unwrap();
        assert!(matches!(
            slots.acquire_local(proposed.slot_ref(), 64),
            LocalAcquire::Miss
        ));

        let orphaned = slots.propose(PEER, 64).unwrap();
        let orphaned_ref = orphaned.slot_ref();
        slots.orphan(orphaned);
        assert!(matches!(
            slots.acquire_local(orphaned_ref, 64),
            LocalAcquire::Miss
        ));

        let quarantined = slots.propose(PEER, 64).unwrap();
        let quarantined_ref = quarantined.slot_ref();
        slots.quarantine(quarantined);
        assert!(matches!(
            slots.acquire_local(quarantined_ref, 64),
            LocalAcquire::Miss
        ));

        let unallocated_valid = SlotRef::new(
            SegmentRef::new(PEER, segment_id(20)),
            PoolEpoch::new(13),
            AllocationSerial::new(5),
        );
        let unknown_index = SlotRef::new(
            SegmentRef::new(PEER, segment_id(10)),
            PoolEpoch::new(12),
            AllocationSerial::new(99),
        );
        assert!(matches!(
            slots.acquire_local(unallocated_valid, 64),
            LocalAcquire::Miss
        ));
        assert!(matches!(
            slots.acquire_local(unknown_index, 64),
            LocalAcquire::Miss
        ));

        slots.release_unpublished(proposed);
        slots.authorize_release(orphaned_ref);
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn authorize_release_ignores_unmatched_slots() {
        let slots = two_segments();

        // Duplicate authorize_release while pinned stays Bound until release_local.
        let slot = slots.propose(PEER, 64).unwrap();
        let old_ref = slot.slot_ref();
        let index = physical_index(&slots, old_ref);
        slots.bind(slot);

        let LocalAcquire::Pinned(pin) = slots.acquire_local(old_ref, 64) else {
            panic!("expected Pinned");
        };
        slots.authorize_release(old_ref);
        slots.authorize_release(old_ref);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                bound: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );
        slots.release_local(pin);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());

        // Post-free authorize_release with old generation does not touch a newly proposed slot.
        let reused = slots.propose(PEER, 64).unwrap();
        assert_eq!(physical_index(&slots, reused.slot_ref()), index);
        assert_eq!(
            Some(reused.slot_ref().allocation_serial()),
            AllocationSerial::new(1).checked_next()
        );
        slots.authorize_release(old_ref);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                proposed: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );

        // Wrong peer or epoch on a Bound slot, and Proposed / Quarantined / unknown index, are no-ops.
        let reused_ref = reused.slot_ref();
        slots.bind(reused);
        slots.authorize_release(old_ref);
        slots.authorize_release(SlotRef::new(
            SegmentRef::new(PeerId::new(99), segment_id(10)),
            reused_ref.pool_epoch(),
            reused_ref.allocation_serial(),
        ));
        slots.authorize_release(SlotRef::new(
            reused_ref.segment_ref(),
            PoolEpoch::new(13),
            reused_ref.allocation_serial(),
        ));
        slots.authorize_release(SlotRef::new(
            SegmentRef::new(PEER, segment_id(10)),
            PoolEpoch::new(12),
            AllocationSerial::new(99),
        ));
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                bound: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );

        let proposed = slots.propose(PEER, 64).unwrap();
        let proposed_ref = proposed.slot_ref();
        let quarantined = slots.propose(PEER, 64).unwrap();
        let quarantined_ref = quarantined.slot_ref();
        slots.quarantine(quarantined);

        slots.authorize_release(proposed_ref);
        slots.authorize_release(quarantined_ref);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                proposed: 1,
                bound: 1,
                allocated_bytes: 128,
                ..SlotCounts::default()
            }
        );
        assert_eq!(
            counts_of(&slots, 20),
            SlotCounts {
                quarantined: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );

        slots.release_unpublished(proposed);
        slots.authorize_release(reused_ref);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());

        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn dropped_local_pin_keeps_slot_allocated() {
        let slots = two_segments();
        let slot = slots.propose(PEER, 64).unwrap();
        let slot_ref = slot.slot_ref();
        slots.bind(slot);

        {
            let LocalAcquire::Pinned(_pin) = slots.acquire_local(slot_ref, 64) else {
                panic!("expected Pinned");
            };
        }
        slots.authorize_release(slot_ref);

        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                bound: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );
        assert!(matches!(
            slots.acquire_local(slot_ref, 64),
            LocalAcquire::Miss
        ));
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn concurrent_readers_and_release_authorization_never_free_early() {
        fn words_for(memory: &[[AtomicU64; 16]; 2], range: IpcBufferRef) -> &[AtomicU64] {
            let region = match range.region_id().get() {
                2 => 0,
                3 => 1,
                other => panic!("unexpected region {other}"),
            };
            let start = (range.offset() / 8) as usize;
            let end = ((range.offset() + range.length()) / 8) as usize;
            &memory[region][start..end]
        }

        let slots = Arc::new(two_segments());
        let memory: Arc<[[AtomicU64; 16]; 2]> = Arc::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| AtomicU64::new(0))
        }));
        let published = Arc::new(Mutex::new(Vec::<(SlotRef, u64)>::new()));
        let next_sentinel = Arc::new(AtomicU64::new(1));
        let pinned_reads = Arc::new(AtomicU64::new(0));

        let threads: Vec<_> = (0..8)
            .map(|thread| {
                let slots = Arc::clone(&slots);
                let memory = Arc::clone(&memory);
                let published = Arc::clone(&published);
                let next_sentinel = Arc::clone(&next_sentinel);
                let pinned_reads = Arc::clone(&pinned_reads);
                thread::spawn(move || {
                    for round in 0..300 {
                        let candidates = published.lock().unwrap().clone();
                        for (slot_ref, expected) in candidates {
                            match slots.acquire_local(slot_ref, 128) {
                                LocalAcquire::Pinned(pin) => {
                                    for word in words_for(&memory, pin.range()) {
                                        assert_eq!(word.load(Ordering::Acquire), expected);
                                    }
                                    let second = slots.acquire_local(slot_ref, 128);
                                    if let LocalAcquire::Pinned(ref pin2) = second {
                                        assert_eq!(pin2.range(), pin.range());
                                    }
                                    thread::yield_now();
                                    for word in words_for(&memory, pin.range()) {
                                        assert_eq!(
                                            word.load(Ordering::Acquire),
                                            expected,
                                            "slot freed and overwritten while LocalPin held"
                                        );
                                    }
                                    if let LocalAcquire::Pinned(pin2) = second {
                                        slots.release_local(pin2);
                                    }
                                    slots.release_local(pin);
                                    pinned_reads.fetch_add(1, Ordering::Relaxed);
                                }
                                LocalAcquire::Miss => {}
                                LocalAcquire::BufferTooSmall { required_length } => {
                                    panic!("unexpected BufferTooSmall({required_length})");
                                }
                            }
                        }

                        let to_release = {
                            let mut guard = published.lock().unwrap();
                            if guard.len() >= 2 {
                                Some(guard.remove(0).0)
                            } else {
                                None
                            }
                        };
                        if let Some(old_ref) = to_release {
                            slots.authorize_release(old_ref);
                            if round % 2 == 1 {
                                thread::yield_now();
                                slots.authorize_release(old_ref);
                            }
                        }

                        let length = if (thread + round) % 3 == 0 { 128 } else { 64 };
                        if let Some(slot) = slots.propose(PEER, length) {
                            let sentinel = next_sentinel.fetch_add(1, Ordering::Relaxed);
                            for word in words_for(&memory, slot.range()) {
                                word.store(sentinel, Ordering::Release);
                            }
                            let slot_ref = slot.slot_ref();
                            slots.bind(slot);
                            let owner_pin = if round % 2 == 0 {
                                let LocalAcquire::Pinned(pin) = slots.acquire_local(slot_ref, 128)
                                else {
                                    panic!("freshly bound slot must pin");
                                };
                                Some(pin)
                            } else {
                                None
                            };
                            published.lock().unwrap().push((slot_ref, sentinel));
                            if let Some(pin) = owner_pin {
                                thread::yield_now();
                                for word in words_for(&memory, pin.range()) {
                                    assert_eq!(word.load(Ordering::Acquire), sentinel);
                                }
                                slots.release_local(pin);
                                pinned_reads.fetch_add(1, Ordering::Relaxed);
                            }
                        } else {
                            let old_ref = published.lock().unwrap().pop().map(|(r, _)| r);
                            if let Some(old_ref) = old_ref {
                                slots.authorize_release(old_ref);
                            }
                        }
                    }
                })
            })
            .collect();

        for thread in threads {
            thread.join().unwrap();
        }
        let remaining: Vec<_> = published.lock().unwrap().drain(..).collect();
        for (slot_ref, _) in remaining {
            slots.authorize_release(slot_ref);
        }

        assert!(next_sentinel.load(Ordering::Relaxed) > 1);
        assert!(pinned_reads.load(Ordering::Relaxed) > 0);
        for (_, counts) in slots.counts() {
            assert_eq!(counts, SlotCounts::default());
        }
        assert_whole_segments_consistent(&slots);
    }

    /// Also fails when spec checks are off (no `--cfg anodized_panic`).
    #[test]
    #[should_panic(expected = "precondition failed")]
    fn release_local_twice_breaks_the_contract() {
        let slots = two_segments();
        let slot = slots.propose(PEER, 64).unwrap();
        let slot_ref = slot.slot_ref();
        slots.bind(slot);
        let LocalAcquire::Pinned(pin) = slots.acquire_local(slot_ref, 64) else {
            panic!("expected Pinned");
        };
        // A second pin to the same reader reference, which no caller outside
        // tests can make.
        let twin = LocalPin {
            segment_id: pin.segment_id,
            serial: pin.serial,
            range: pin.range,
        };
        slots.release_local(pin);
        slots.release_local(twin);
    }
}
