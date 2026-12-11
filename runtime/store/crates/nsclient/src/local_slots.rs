// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner state of NSClient's Local slots.
//!
//! [`LocalSlots`] owns each Local segment's allocator alongside one record per
//! slot that has been handed out: a state (FREE, PROPOSED, BOUND, ORPHANED or
//! QUARANTINED) and a generation. One mutex per segment guards both the
//! allocator and the slot records, so every state change and its allocation
//! change are atomic.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use anodized::spec;
use nixl_store_allocator::{LocalSegmentAllocator, SlotAllocation};
use nixl_store_types::internal::{
    AllocationConstraints, IpcBufferRef, PeerId, PoolEpoch, RegionId, SegmentId, SlotBufferRef,
    SlotGeneration, SlotId, SlotIndex, SlotRef,
};
use tracing::warn;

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
    /// An index always names the same block or slot, so a record stays here
    /// when its slot is freed and keeps its generation for the next use. An
    /// index without a record is FREE at `SlotGeneration::INITIAL`.
    slots: HashMap<SlotIndex, SlotRecord>,
}

#[derive(Debug)]
struct SlotRecord {
    state: SlotState,
    generation: SlotGeneration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SlotState {
    /// Not allocated.
    Free,
    /// Allocated for a PUT whose outcome is not settled.
    Proposed,
    /// Committed by the Manager; holds a value.
    Bound,
    /// Allocated, but the Manager's view of it is unknown.
    Orphaned,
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
    /// Takes ownership of the Local segment allocators, each paired with the
    /// pool epoch of its region and the segment's allocation constraints.
    ///
    /// Every slot handed out is a valid Local slot proposal as long as the
    /// segments are distinct NSClient-authority segments in distinct regions
    /// that number their slots from `SlotIndex::FIRST_LOCAL` without
    /// overlapping (a `SlotRef` names no segment). This does not check that:
    /// `NsClientConfig` guarantees it for Core.
    pub fn new(segments: Vec<(LocalSegmentAllocator, PoolEpoch, AllocationConstraints)>) -> Self {
        let mut segments: Vec<_> = segments
            .into_iter()
            .map(|(allocator, pool_epoch, constraints)| Segment {
                id: allocator.segment_id(),
                pool_epoch,
                constraints,
                state: Mutex::new(SegmentState {
                    allocator,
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
            let (allocation, generation) = segment.state.lock().unwrap().propose(value_length)?;
            let slot_id = SlotId::new(peer, allocation.slot_index());
            let slot_ref = SlotRef::new(slot_id, segment.pool_epoch, generation);
            Some(LocalSlot {
                region_id: allocation.region_id(),
                proposal: SlotBufferRef::new(
                    slot_ref,
                    segment.id,
                    allocation.offset(),
                    allocation.capacity(),
                ),
                value_length,
            })
        })
    }

    /// PROPOSED → FREE: releases the allocation of a slot that was never
    /// published and advances the slot's generation. A slot whose generation
    /// cannot advance stays allocated as ORPHANED.
    pub fn release_unpublished(&self, slot: LocalSlot) {
        let (index, generation) = slot.key();
        self.lock(slot.segment_id()).free(index, generation);
    }

    /// PROPOSED → BOUND, once the Manager has committed the slot.
    pub fn bind(&self, slot: LocalSlot) {
        let (index, generation) = slot.key();
        self.lock(slot.segment_id())
            .settle(index, generation, SlotState::Bound);
    }

    /// PROPOSED → ORPHANED, when the Manager's view of the slot is unknown.
    pub fn orphan(&self, slot: LocalSlot) {
        let (index, generation) = slot.key();
        self.lock(slot.segment_id())
            .settle(index, generation, SlotState::Orphaned);
    }

    /// PROPOSED → QUARANTINED: keeps the slot allocated for good. For the
    /// source of a failed NIXL write to a remote slot: NSClient cannot tell
    /// whether NIXL has stopped reading the slot.
    pub fn quarantine(&self, slot: LocalSlot) {
        let (index, generation) = slot.key();
        self.lock(slot.segment_id())
            .settle(index, generation, SlotState::Quarantined);
    }

    /// Returns each segment's counts, in segment-ID order.
    pub fn counts(&self) -> Vec<(SegmentId, SlotCounts)> {
        self.segments
            .iter()
            .map(|segment| (segment.id, segment.state.lock().unwrap().counts()))
            .collect()
    }

    fn segment(&self, id: SegmentId) -> &Segment {
        let position = self
            .segments
            .binary_search_by_key(&id.get(), |segment| segment.id.get())
            .unwrap_or_else(|_| {
                panic!("a LocalSlot names Local segment {id:?}, which is not held")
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
    /// and capacity. The Manager accounts for the whole slot and expects the
    /// same layout whenever the slot index is proposed again.
    pub const fn proposal(&self) -> SlotBufferRef {
        self.proposal
    }

    const fn key(&self) -> (SlotIndex, SlotGeneration) {
        let slot_ref = self.proposal.slot_ref();
        (slot_ref.slot_id().slot_index(), slot_ref.slot_generation())
    }
}

impl SegmentState {
    /// The state and generation of `index`.
    fn record(&self, index: SlotIndex) -> (SlotState, SlotGeneration) {
        self.slots
            .get(&index)
            .map_or((SlotState::Free, SlotGeneration::INITIAL), |record| {
                (record.state, record.generation)
            })
    }

    fn is_proposed(&self, index: SlotIndex, generation: SlotGeneration) -> bool {
        self.record(index) == (SlotState::Proposed, generation)
    }

    /// Whether the record of `index` is non-FREE exactly when the allocator
    /// holds `index`.
    fn slot_consistent(&self, index: SlotIndex) -> bool {
        let held = self.allocator.is_allocated(index) == Ok(true);
        (self.record(index).0 != SlotState::Free) == held
    }

    /// Allocates a slot for `value_length` bytes and marks it PROPOSED.
    /// Returns its allocation and generation, or `None` when the allocator
    /// has no fitting slot or refuses the length.
    #[spec(ensures: |ret| ret.as_ref().is_none_or(|(allocation, generation)| {
        let index = allocation.slot_index();
        self.is_proposed(index, *generation) && self.slot_consistent(index)
    }))]
    fn propose(&mut self, value_length: u64) -> Option<(SlotAllocation, SlotGeneration)> {
        let segment_id = self.allocator.segment_id();
        let allocation = self.allocator.allocate(value_length).ok()?;
        let index = allocation.slot_index();
        let record = self.slots.entry(index).or_insert(SlotRecord {
            state: SlotState::Free,
            generation: SlotGeneration::INITIAL,
        });
        assert_eq!(
            record.state,
            SlotState::Free,
            "Local segment {segment_id:?} handed out slot {index:?}, whose record is not FREE",
        );
        record.state = SlotState::Proposed;
        Some((allocation, record.generation))
    }

    #[spec(
        requires: self.is_proposed(index, generation),
        captures: before = self.record(index).1,
        ensures: [
            self.slot_consistent(index),
            self.record(index).1 >= before,
        ],
    )]
    fn free(&mut self, index: SlotIndex, generation: SlotGeneration) {
        let segment_id = self.allocator.segment_id();
        let record = self
            .slots
            .get_mut(&index)
            .expect("a PROPOSED slot has a record");
        let Some(next) = record.generation.checked_next() else {
            record.state = SlotState::Orphaned;
            warn!(
                segment_id = segment_id.get(),
                slot_index = index.get(),
                "Local slot generation cannot advance; slot kept as orphaned"
            );
            return;
        };
        self.allocator.release(index).unwrap_or_else(|error| {
            panic!("Local segment {segment_id:?} could not release slot {index:?}: {error}")
        });
        record.state = SlotState::Free;
        record.generation = next;
    }

    /// PROPOSED → `state`, which keeps the slot allocated.
    #[spec(
        requires: self.is_proposed(index, generation),
        ensures: self.slot_consistent(index),
    )]
    fn settle(&mut self, index: SlotIndex, generation: SlotGeneration, state: SlotState) {
        self.slots
            .get_mut(&index)
            .expect("a PROPOSED slot has a record")
            .state = state;
    }

    fn counts(&self) -> SlotCounts {
        let allocated_bytes = self.allocator.capacity_snapshot().rounded_allocated_bytes();
        let mut counts = SlotCounts {
            allocated_bytes,
            ..SlotCounts::default()
        };
        for record in self.slots.values() {
            match record.state {
                SlotState::Free => {}
                SlotState::Proposed => counts.proposed += 1,
                SlotState::Bound => counts.bound += 1,
                SlotState::Orphaned => counts.orphaned += 1,
                SlotState::Quarantined => counts.quarantined += 1,
            }
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::thread;

    use nixl_store_allocator::{
        BuddyArena, BuddyLayout, LocalSegmentAllocator, SlotArena, SlotClass, SlotClassLayout,
    };
    use nixl_store_types::internal::{
        AllocationAuthority, IpcBufferRef, LocalSlotProposal, PeerId, PoolEpoch, RegionId,
        SegmentId, SizeClassId, SlotGeneration, SlotIndex, SlotRef,
    };

    use super::*;

    const PEER: PeerId = PeerId::new(7);

    fn segment_id(id: u64) -> SegmentId {
        SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap()
    }

    /// The Local slot index `ordinal` places above `SlotIndex::FIRST_LOCAL`.
    fn local_index(ordinal: u64) -> SlotIndex {
        SlotIndex::new(SlotIndex::FIRST_LOCAL.get() + ordinal)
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
        (
            LocalSegmentAllocator::new(segment_id(id), arena(region, local_index(first_slot))),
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

    /// Checks every slot of every segment: a record is non-FREE exactly
    /// when the allocator holds its index, and the allocator holds no index
    /// without a non-FREE record.
    fn assert_whole_segments_consistent(slots: &LocalSlots) {
        for segment in &slots.segments {
            let state = segment.state.lock().unwrap();
            for &index in state.slots.keys() {
                assert!(
                    state.slot_consistent(index),
                    "slot {index:?} is inconsistent"
                );
            }
            let held = state
                .slots
                .values()
                .filter(|record| record.state != SlotState::Free)
                .count() as u64;
            let snapshot = state.allocator.capacity_snapshot();
            assert_eq!(held, snapshot.allocated_slots());
        }
    }

    /// Sets the generation of the record of `index`, which must exist.
    fn set_generation(
        slots: &LocalSlots,
        segment: SegmentId,
        index: SlotIndex,
        generation: SlotGeneration,
    ) {
        let mut state = slots.segment(segment).state.lock().unwrap();
        state.slots.get_mut(&index).unwrap().generation = generation;
    }

    #[test]
    fn local_slots_are_shared_between_threads() {
        fn shareable<T: Send + Sync>() {}
        fn sendable<T: Send>() {}
        shareable::<LocalSlots>();
        sendable::<LocalSlot>();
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
            assert_eq!(slot.slot_ref().slot_generation(), SlotGeneration::INITIAL);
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
        assert_eq!(first.slot_ref().slot_id().slot_index(), local_index(1));
        assert_eq!(third.slot_ref().slot_id().slot_index(), local_index(4));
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
        let (index, first) = (small.slot_ref().slot_id().slot_index(), small.proposal());
        slots.release_unpublished(small);
        let full = slots.propose(PEER, 64).unwrap();
        assert_eq!(full.slot_ref().slot_id().slot_index(), index);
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
    fn release_unpublished_advances_the_generation() {
        let slots = two_segments();
        let slot = slots.propose(PEER, 64).unwrap();
        let index = slot.slot_ref().slot_id().slot_index();
        slots.release_unpublished(slot);
        assert_eq!(counts_of(&slots, 10), SlotCounts::default());

        let again = slots.propose(PEER, 64).unwrap();
        assert_eq!(again.slot_ref().slot_id().slot_index(), index);
        assert_eq!(
            Some(again.slot_ref().slot_generation()),
            SlotGeneration::INITIAL.checked_next()
        );
        assert_eq!(again.proposal().slot_ref(), again.slot_ref());
        slots.release_unpublished(again);
        assert_eq!(counts_of(&slots, 10).allocated_bytes, 0);
        assert_whole_segments_consistent(&slots);
    }

    #[test]
    fn size_class_slots_follow_the_same_states() {
        // Two 64-byte slots from the first Local index.
        let class = SlotClassLayout::try_new(SlotIndex::FIRST_LOCAL, 2, 64, 0, 64, 128).unwrap();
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
        let index = freed.slot_ref().slot_id().slot_index();
        slots.release_unpublished(freed);
        slots.bind(bound);

        let again = slots.propose(PEER, 64).unwrap();
        assert_eq!(again.slot_ref().slot_id().slot_index(), index);
        assert_eq!(
            Some(again.slot_ref().slot_generation()),
            SlotGeneration::INITIAL.checked_next()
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
    fn generation_overflow_orphans_the_slot() {
        let slots = two_segments();
        let slot = slots.propose(PEER, 64).unwrap();
        let index = slot.slot_ref().slot_id().slot_index();
        let last = SlotGeneration::new(u64::MAX);
        set_generation(&slots, segment_id(10), index, last);
        let slot = LocalSlot {
            proposal: SlotBufferRef::new(
                SlotRef::new(
                    slot.slot_ref().slot_id(),
                    slot.slot_ref().pool_epoch(),
                    last,
                ),
                slot.segment_id(),
                slot.proposal().offset(),
                slot.proposal().length(),
            ),
            ..slot
        };
        slots.release_unpublished(slot);
        assert_eq!(
            counts_of(&slots, 10),
            SlotCounts {
                orphaned: 1,
                allocated_bytes: 64,
                ..SlotCounts::default()
            }
        );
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
                        let index = slot.slot_ref().slot_id().slot_index();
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
}
