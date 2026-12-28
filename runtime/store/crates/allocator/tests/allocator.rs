// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::sync::Arc;

use nixl_store_allocator::{
    AllocatorError, BuddyArena, BuddyLayout, CapacitySnapshot, GlobalAllocator, GlobalReservation,
    GlobalSegmentAllocator, LocalAllocator, LocalSegmentAllocator, SegmentAllocator,
    SlotAllocation, SlotArena, SlotClass, SlotClassLayout, validate_slot_class_layouts,
};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationSerial, PeerId, PoolEpoch, RegionId, SegmentId, SegmentRef,
    SizeClassId, SlotIndex,
};

fn segment_id(id: u64) -> SegmentId {
    SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap()
}

fn layout(first: u64, count: u64, capacity: u64, offset: u64, stride: u64) -> SlotClassLayout {
    SlotClassLayout::try_new(
        SlotIndex::new(first),
        count,
        capacity,
        offset,
        stride,
        u64::MAX,
    )
    .unwrap()
}

fn class(id: u32, first: u64, count: u64, capacity: u64, offset: u64, stride: u64) -> SlotClass {
    SlotClass::new(
        SizeClassId::new(id),
        layout(first, count, capacity, offset, stride),
    )
}

fn local_segment(id: u64, slots: SlotArena) -> LocalSegmentAllocator {
    LocalSegmentAllocator::new(segment_id(id), slots)
}

fn make_arena(region_id: u64, classes: Vec<SlotClass>) -> SlotArena {
    SlotArena::try_new(RegionId::new(region_id), classes).unwrap()
}

#[test]
fn layout_resolves_index_to_strided_offset() {
    let layout = layout(10, 3, 64, 128, 80);

    assert_eq!(layout.slot_offset(SlotIndex::new(10)), Ok(128));
    assert_eq!(layout.slot_offset(SlotIndex::new(12)), Ok(288));
    assert_eq!(
        layout.slot_offset(SlotIndex::new(13)),
        Err(AllocatorError::InvalidSlot)
    );
}

#[test]
fn layout_rejects_invalid_geometry() {
    for (count, capacity, stride) in [(0, 64, 64), (1, 0, 1), (1, 64, 32)] {
        assert_eq!(
            SlotClassLayout::try_new(SlotIndex::new(0), count, capacity, 0, stride, 1024,),
            Err(AllocatorError::InvalidLayout)
        );
    }
    assert_eq!(
        SlotClassLayout::try_new(SlotIndex::new(u64::MAX), 2, 1, 0, 1, 2),
        Err(AllocatorError::InvalidLayout)
    );
    assert_eq!(
        SlotClassLayout::try_new(SlotIndex::new(0), 2, 64, 0, 64, 127),
        Err(AllocatorError::InvalidLayout)
    );
}

#[test]
fn class_set_validator_accepts_a_large_single_descriptor_without_allocating_an_arena() {
    let class = (
        SizeClassId::new(1),
        SlotClassLayout::try_new(SlotIndex::new(0), usize::MAX as u64, 1, 0, 1, u64::MAX).unwrap(),
    );

    assert_eq!(validate_slot_class_layouts(&[class]), Ok(()));
}

#[test]
fn class_set_validator_handles_a_singleton_at_the_maximum_slot_index() {
    let classes = [
        (SizeClassId::new(1), layout(0, 1, 1, 0, 1)),
        (
            SizeClassId::new(2),
            SlotClassLayout::try_new(SlotIndex::new(u64::MAX), 1, 1, 1, 1, 2).unwrap(),
        ),
    ];

    assert_eq!(validate_slot_class_layouts(&classes), Ok(()));
}

#[test]
fn arena_rejects_invalid_class_sets() {
    assert!(matches!(
        SlotArena::try_new(RegionId::new(1), vec![]),
        Err(AllocatorError::InvalidLayout)
    ));
    for classes in [
        vec![class(1, 0, 1, 64, 0, 64), class(1, 1, 1, 64, 64, 64)],
        vec![class(1, 0, 1, 64, 0, 64), class(2, 0, 1, 64, 64, 64)],
        vec![class(1, 0, 1, 64, 0, 64), class(2, 1, 1, 64, 32, 64)],
    ] {
        assert!(matches!(
            SlotArena::try_new(RegionId::new(1), classes),
            Err(AllocatorError::InvalidLayout)
        ));
    }
}

#[test]
fn fencing_counters_never_wrap() {
    assert_eq!(PoolEpoch::new(u64::MAX).checked_next(), None);
    assert_eq!(AllocationSerial::new(u64::MAX).checked_next(), None);
    assert_eq!(PoolEpoch::INITIAL.checked_next(), Some(PoolEpoch::new(2)));
    assert_eq!(
        AllocationSerial::new(1).checked_next(),
        Some(AllocationSerial::new(2))
    );
}

#[test]
fn local_allocator_uses_smallest_fitting_class() {
    let local = make_arena(
        7,
        vec![class(2, 2, 1, 128, 128, 128), class(1, 0, 2, 64, 0, 64)],
    );
    assert_eq!(local.total_slots(), 3);
    assert_eq!(local.free_slots(), 3);
    assert_eq!(local.largest_allocatable_extent(), Some(128));
    let staging = make_arena(8, vec![class(3, 3, 1, 64, 0, 64)]);
    let allocator = LocalAllocator::new(vec![local_segment(1, local)], staging).unwrap();

    let allocation = allocator.allocate_local(segment_id(1), 60).unwrap();
    assert_eq!(allocation.size_class_id(), SizeClassId::new(1));
    assert_eq!(allocation.capacity(), 64);
    let snapshot = allocator.local_capacity_snapshot(segment_id(1)).unwrap();
    assert_eq!(snapshot.total_slots(), 3);
    assert_eq!(snapshot.free_slots(), 2);
    assert_eq!(snapshot.allocated_slots(), 1);
    assert_eq!(snapshot.rounded_allocated_bytes(), 64);
    assert_eq!(snapshot.largest_allocatable_extent(), Some(128));
    assert_eq!(snapshot.by_size_class()[0].allocated_slots(), 1);

    allocator.release_local(allocation).unwrap();
}

#[test]
fn local_allocator_reports_exhaustion_and_value_too_large() {
    let local = make_arena(1, vec![class(1, 0, 1, 64, 0, 64)]);
    let staging = make_arena(2, vec![class(2, 1, 1, 64, 0, 64)]);
    let allocator = LocalAllocator::new(vec![local_segment(1, local)], staging).unwrap();

    allocator.allocate_local(segment_id(1), 64).unwrap();
    assert_eq!(
        allocator
            .local_capacity_snapshot(segment_id(1))
            .unwrap()
            .largest_allocatable_extent(),
        None
    );
    assert_eq!(
        allocator.allocate_local(segment_id(1), 64),
        Err(AllocatorError::InsufficientCapacity)
    );
    assert_eq!(
        allocator.allocate_local(segment_id(1), 65),
        Err(AllocatorError::ValueTooLarge)
    );
    assert_eq!(
        allocator.allocate_local(segment_id(1), 0),
        Err(AllocatorError::InvalidSize)
    );
}

#[test]
fn staging_handles_release_the_exact_slot() {
    let staging = make_arena(9, vec![class(1, 0, 2, 256, 1024, 256)]);
    let allocator = LocalAllocator::staging_only(staging);

    let first = allocator.allocate_staging(200).unwrap();
    let first_index = first.slot_index();
    let second = allocator.allocate_staging(200).unwrap();
    assert_ne!(first.offset(), second.offset());
    assert_eq!(first.region_id(), RegionId::new(9));
    allocator.release_staging(first).unwrap();
    let reused = allocator.allocate_staging(200).unwrap();
    assert_eq!(reused.slot_index(), first_index);
}

#[test]
fn staging_capacity_counts_free_slots_per_class() {
    let staging = make_arena(
        9,
        vec![class(1, 0, 2, 256, 0, 256), class(2, 2, 1, 1024, 512, 1024)],
    );
    let allocator = LocalAllocator::staging_only(staging);

    let held = allocator.allocate_staging(200).unwrap();
    let snapshot = allocator.staging_capacity_snapshot();
    assert_eq!((snapshot.total_slots(), snapshot.free_slots()), (3, 2));
    let classes: Vec<_> = snapshot
        .by_size_class()
        .iter()
        .map(|class| {
            (
                class.slot_capacity(),
                class.total_slots(),
                class.free_slots(),
            )
        })
        .collect();
    assert_eq!(classes, [(256, 2, 1), (1024, 1, 1)]);

    allocator.release_staging(held).unwrap();
    assert_eq!(allocator.staging_capacity_snapshot().free_slots(), 3);
}

#[test]
fn pure_consumer_rejects_local_allocation() {
    let staging = make_arena(9, vec![class(1, 0, 1, 64, 0, 64)]);
    let allocator = LocalAllocator::staging_only(staging);

    assert_eq!(
        allocator.allocate_local(segment_id(1), 1),
        Err(AllocatorError::UnknownLocalSegment(segment_id(1)))
    );
}

/// Two Local segments, on regions 2 and 3 with disjoint slot indices, and
/// staging on region 1.
fn two_local_segments() -> LocalAllocator {
    let staging = make_arena(1, vec![class(1, 0, 2, 64, 0, 64)]);
    let first = make_arena(2, vec![class(1, 100, 2, 64, 0, 64)]);
    let second = make_arena(3, vec![class(1, 200, 3, 64, 0, 64)]);
    LocalAllocator::new(
        vec![local_segment(10, first), local_segment(20, second)],
        staging,
    )
    .unwrap()
}

fn snapshots(allocator: &LocalAllocator) -> Vec<CapacitySnapshot> {
    [10, 20]
        .into_iter()
        .map(|id| allocator.local_capacity_snapshot(segment_id(id)).unwrap())
        .collect()
}

#[test]
fn local_segments_and_staging_are_independent() {
    let allocator = two_local_segments();
    let before = snapshots(&allocator);

    let allocation = allocator.allocate_local(segment_id(10), 1).unwrap();
    assert_eq!(allocation.region_id(), RegionId::new(2));
    let after = snapshots(&allocator);
    assert_eq!(after[0].free_slots(), before[0].free_slots() - 1);
    assert_eq!(after[1], before[1]);
    let staging = allocator.allocate_staging(1).unwrap();
    assert_eq!(staging.region_id(), RegionId::new(1));
    allocator.release_staging(staging).unwrap();

    allocator.release_local(allocation).unwrap();
    assert_eq!(snapshots(&allocator), before);
}

#[test]
fn local_allocation_never_falls_back_to_another_segment() {
    let allocator = two_local_segments();
    let _held = [
        allocator.allocate_local(segment_id(10), 1).unwrap(),
        allocator.allocate_local(segment_id(10), 1).unwrap(),
    ];
    assert_eq!(
        allocator.allocate_local(segment_id(10), 1),
        Err(AllocatorError::InsufficientCapacity)
    );
    assert_eq!(
        allocator
            .allocate_local(segment_id(20), 1)
            .unwrap()
            .region_id(),
        RegionId::new(3)
    );
}

#[test]
fn unknown_local_segment_changes_nothing() {
    let allocator = two_local_segments();
    let before = snapshots(&allocator);
    let manager_segment = SegmentId::try_new(10, AllocationAuthority::Manager).unwrap();
    for id in [segment_id(1), segment_id(30), manager_segment] {
        assert_eq!(
            allocator.allocate_local(id, 1),
            Err(AllocatorError::UnknownLocalSegment(id))
        );
        assert_eq!(
            allocator.local_capacity_snapshot(id),
            Err(AllocatorError::UnknownLocalSegment(id))
        );
    }
    assert_eq!(snapshots(&allocator), before);
}

#[test]
fn release_local_returns_each_allocation_to_its_segment() {
    let allocator = two_local_segments();
    let before = snapshots(&allocator);
    let first = allocator.allocate_local(segment_id(10), 1).unwrap();
    let second = allocator.allocate_local(segment_id(20), 1).unwrap();

    allocator.release_local(second).unwrap();
    let after = snapshots(&allocator);
    assert_eq!(after[0].free_slots(), before[0].free_slots() - 1);
    assert_eq!(after[1], before[1]);
    allocator.release_local(first).unwrap();
    assert_eq!(snapshots(&allocator), before);
}

#[test]
fn release_local_rejects_an_allocation_of_no_local_segment() {
    let allocator = two_local_segments();
    let before = snapshots(&allocator);
    let staging = allocator.allocate_staging(1).unwrap();

    assert_eq!(
        allocator.release_local(staging),
        Err(AllocatorError::InvalidSlot)
    );
    assert_eq!(snapshots(&allocator), before);
}

#[test]
fn local_segment_ids_are_ascending() {
    let staging = make_arena(1, vec![class(1, 0, 1, 64, 0, 64)]);
    let arena = |region| make_arena(region, vec![class(1, 100, 1, 64, 0, 64)]);
    let allocator = LocalAllocator::new(
        vec![
            local_segment(30, arena(2)),
            local_segment(10, arena(3)),
            local_segment(20, arena(4)),
        ],
        staging,
    )
    .unwrap();

    assert_eq!(
        allocator.local_segment_ids().collect::<Vec<_>>(),
        [segment_id(10), segment_id(20), segment_id(30)]
    );
}

#[test]
fn local_segment_allocates_and_releases_directly() {
    let mut segment = local_segment(10, make_arena(2, vec![class(1, 100, 2, 64, 0, 64)]));
    let allocation = segment.allocate(1).unwrap();
    let index = allocation.slot_index();
    assert_eq!(segment.is_allocated(index), Ok(true));
    segment.release(index).unwrap();
    assert_eq!(segment.is_allocated(index), Ok(false));
}

#[test]
fn local_allocator_rejects_conflicting_segments() {
    let staging = || make_arena(1, vec![class(1, 0, 1, 64, 0, 64)]);
    let arena = |region| make_arena(region, vec![class(1, 100, 1, 64, 0, 64)]);

    assert_eq!(
        LocalAllocator::new(
            vec![local_segment(10, arena(2)), local_segment(10, arena(3))],
            staging()
        )
        .unwrap_err(),
        AllocatorError::DuplicateLocalSegment(segment_id(10))
    );
    assert_eq!(
        LocalAllocator::new(
            vec![local_segment(10, arena(2)), local_segment(20, arena(2))],
            staging()
        )
        .unwrap_err(),
        AllocatorError::LocalRegionConflict(RegionId::new(2))
    );
    assert_eq!(
        LocalAllocator::new(vec![local_segment(10, arena(1))], staging()).unwrap_err(),
        AllocatorError::LocalRegionConflict(RegionId::new(1))
    );
    let empty: Vec<LocalSegmentAllocator> = Vec::new();
    assert!(LocalAllocator::new(empty, staging()).is_ok());
}

#[test]
fn concurrent_local_allocation_never_double_hands_out() {
    let allocator = Arc::new(two_local_segments());
    let held = Arc::new(std::sync::Mutex::new(HashSet::new()));
    let threads: Vec<_> = (0..8)
        .map(|thread| {
            let allocator = Arc::clone(&allocator);
            let held = Arc::clone(&held);
            std::thread::spawn(move || {
                let segment = segment_id(if thread % 2 == 0 { 10 } else { 20 });
                for _ in 0..10_000 {
                    let Ok(allocation) = allocator.allocate_local(segment, 1) else {
                        continue;
                    };
                    let key = (allocation.region_id(), allocation.slot_index());
                    assert!(held.lock().unwrap().insert(key), "{key:?} handed out twice");
                    assert!(held.lock().unwrap().remove(&key));
                    allocator.release_local(allocation).unwrap();
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }

    for snapshot in snapshots(&allocator) {
        assert_eq!(snapshot.free_slots(), snapshot.total_slots());
    }
}

#[test]
fn global_release_reuses_physical_slot() {
    let segment_ref = SegmentRef::new(PeerId::new(3), segment_id(8));
    let arena = make_arena(2, vec![class(1, 0, 1, 64, 0, 64)]);
    let allocator = GlobalAllocator::new();
    allocator
        .register_segment(
            segment_ref,
            GlobalSegmentAllocator::new(arena, PoolEpoch::INITIAL),
        )
        .unwrap();

    let first = allocator.reserve(segment_ref, 32).unwrap();
    let range = (first.offset(), first.capacity());
    allocator.release_reservation(first).unwrap();

    let second = allocator.reserve(segment_ref, 32).unwrap();
    assert_eq!((second.offset(), second.capacity()), range);
}

#[test]
fn global_registry_rejects_duplicates_and_unknown_segments() {
    let segment_ref = SegmentRef::new(PeerId::new(1), segment_id(3));
    let allocator = GlobalAllocator::new();
    let arena = make_arena(1, vec![class(1, 0, 1, 64, 0, 64)]);
    allocator
        .register_segment(
            segment_ref,
            GlobalSegmentAllocator::new(arena, PoolEpoch::INITIAL),
        )
        .unwrap();

    let duplicate_arena = make_arena(2, vec![class(1, 10, 1, 64, 0, 64)]);
    assert_eq!(
        allocator.register_segment(
            segment_ref,
            GlobalSegmentAllocator::new(duplicate_arena, PoolEpoch::INITIAL),
        ),
        Err(AllocatorError::InvalidSegment)
    );
    let allocation = allocator.reserve(segment_ref, 1).unwrap();
    assert_eq!(allocation.region_id(), RegionId::new(1));
    assert!(matches!(
        allocator.reserve(SegmentRef::new(PeerId::new(1), segment_id(99)), 1),
        Err(AllocatorError::InvalidSegment)
    ));
    let snapshot = allocator.capacity_snapshot(segment_ref).unwrap();
    assert_eq!(snapshot.allocated_slots(), 1);
    allocator.release_reservation(allocation).unwrap();
    allocator.unregister_segment(segment_ref).unwrap();
    assert!(matches!(
        allocator.reserve(segment_ref, 1),
        Err(AllocatorError::InvalidSegment)
    ));
}

#[test]
fn concurrent_allocations_return_unique_slots() {
    let segment_ref = SegmentRef::new(PeerId::new(7), segment_id(7));
    let arena = make_arena(7, vec![class(1, 0, 16, 64, 0, 64)]);
    let allocator = Arc::new(GlobalAllocator::new());
    allocator
        .register_segment(
            segment_ref,
            GlobalSegmentAllocator::new(arena, PoolEpoch::INITIAL),
        )
        .unwrap();

    let threads: Vec<_> = (0..16)
        .map(|_| {
            let allocator = Arc::clone(&allocator);
            std::thread::spawn(move || allocator.reserve(segment_ref, 1).unwrap().offset())
        })
        .collect();
    let allocated: HashSet<_> = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect();

    assert_eq!(allocated.len(), 16);
}

#[test]
fn segment_allocator_trait_allocates_releases_and_reports() {
    let mut arena = make_arena(
        2,
        vec![class(1, 0, 2, 64, 0, 64), class(2, 2, 2, 128, 128, 128)],
    );
    let before = SegmentAllocator::capacity_snapshot(&arena);

    let allocation = SegmentAllocator::allocate(&mut arena, 60).unwrap();
    let index = allocation.slot_index();
    assert_eq!(allocation.capacity(), 64);
    assert_eq!(arena.is_allocated(index), Ok(true));
    assert_eq!(
        SegmentAllocator::capacity_snapshot(&arena).free_slots(),
        before.free_slots() - 1
    );

    SegmentAllocator::release(&mut arena, index).unwrap();
    assert_eq!(arena.is_allocated(index), Ok(false));
    assert_eq!(SegmentAllocator::capacity_snapshot(&arena), before);
}

#[test]
fn segment_allocator_rejects_releasing_a_free_slot() {
    let mut arena = make_arena(2, vec![class(1, 0, 2, 64, 0, 64)]);
    let index = SegmentAllocator::allocate(&mut arena, 1)
        .unwrap()
        .slot_index();
    SegmentAllocator::release(&mut arena, index).unwrap();
    let before = SegmentAllocator::capacity_snapshot(&arena);

    assert!(SegmentAllocator::release(&mut arena, index).is_err());
    assert_eq!(SegmentAllocator::capacity_snapshot(&arena), before);
}

#[test]
fn segment_allocator_rejects_foreign_index() {
    let mut arena = make_arena(2, vec![class(1, 0, 2, 64, 0, 64)]);
    assert_eq!(
        arena.is_allocated(SlotIndex::new(99)),
        Err(AllocatorError::InvalidSlot)
    );
    assert_eq!(
        SegmentAllocator::release(&mut arena, SlotIndex::new(99)),
        Err(AllocatorError::InvalidSlot)
    );
}

/// A `SlotArena` that counts allocations, to show `GlobalAllocator` works
/// with any `SegmentAllocator`.
#[derive(Debug)]
struct CountingArena {
    slots: SlotArena,
    allocations: Arc<std::sync::atomic::AtomicUsize>,
}

impl SegmentAllocator for CountingArena {
    fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
        self.allocations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        SegmentAllocator::allocate(&mut self.slots, size)
    }

    fn release(&mut self, slot: SlotIndex) -> Result<(), AllocatorError> {
        SegmentAllocator::release(&mut self.slots, slot)
    }

    fn region_id(&self) -> RegionId {
        SegmentAllocator::region_id(&self.slots)
    }

    fn is_allocated(&self, slot: SlotIndex) -> Result<bool, AllocatorError> {
        self.slots.is_allocated(slot)
    }

    fn capacity_snapshot(&self) -> CapacitySnapshot {
        SegmentAllocator::capacity_snapshot(&self.slots)
    }
}

#[test]
fn global_allocator_accepts_any_segment_allocator() {
    let segment_ref = SegmentRef::new(PeerId::new(3), segment_id(8));
    let allocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let allocator = GlobalAllocator::new();
    allocator
        .register_segment(
            segment_ref,
            GlobalSegmentAllocator::new(
                CountingArena {
                    slots: make_arena(2, vec![class(1, 0, 1, 64, 0, 64)]),
                    allocations: Arc::clone(&allocations),
                },
                PoolEpoch::INITIAL,
            ),
        )
        .unwrap();

    let allocation = allocator.reserve(segment_ref, 32).unwrap();
    assert_eq!(allocations.load(std::sync::atomic::Ordering::Relaxed), 1);
    allocator.release_reservation(allocation).unwrap();
    assert_eq!(
        allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .free_slots(),
        1
    );
}

#[test]
fn local_segment_takes_its_region_from_its_allocator() {
    let local = make_arena(7, vec![class(1, 0, 1, 64, 0, 64)]);
    let segment = LocalSegmentAllocator::new(segment_id(1), local);
    assert_eq!(segment.region_id(), RegionId::new(7));

    let staging = make_arena(2, vec![class(2, 1, 1, 64, 0, 64)]);
    let allocator = LocalAllocator::new(vec![segment], staging).unwrap();
    let allocation = allocator.allocate_local(segment_id(1), 1).unwrap();
    assert_eq!(allocation.region_id(), RegionId::new(7));
    allocator.release_local(allocation).unwrap();
    assert_eq!(
        allocator
            .local_capacity_snapshot(segment_id(1))
            .unwrap()
            .free_slots(),
        1
    );
}

#[test]
fn global_allocator_mixes_segment_allocators() {
    let plain = SegmentRef::new(PeerId::new(3), segment_id(8));
    let counted = SegmentRef::new(PeerId::new(3), segment_id(9));
    let allocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let allocator = GlobalAllocator::new();
    allocator
        .register_segment(
            plain,
            GlobalSegmentAllocator::new(
                make_arena(2, vec![class(1, 0, 1, 64, 0, 64)]),
                PoolEpoch::INITIAL,
            ),
        )
        .unwrap();
    allocator
        .register_segment(
            counted,
            GlobalSegmentAllocator::new(
                CountingArena {
                    slots: make_arena(3, vec![class(1, 0, 1, 64, 0, 64)]),
                    allocations: Arc::clone(&allocations),
                },
                PoolEpoch::INITIAL,
            ),
        )
        .unwrap();

    let first = allocator.reserve(plain, 32).unwrap();
    assert_eq!(allocations.load(std::sync::atomic::Ordering::Relaxed), 0);
    let second = allocator.reserve(counted, 32).unwrap();
    assert_eq!(allocations.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(first.region_id(), RegionId::new(2));
    assert_eq!(second.region_id(), RegionId::new(3));
}

#[test]
fn local_allocator_mixes_segment_allocators() {
    let allocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let plain = LocalSegmentAllocator::new(
        segment_id(1),
        make_arena(1, vec![class(1, 0, 1, 64, 0, 64)]),
    );
    let counted = LocalSegmentAllocator::new(
        segment_id(2),
        CountingArena {
            slots: make_arena(3, vec![class(1, 1, 1, 64, 0, 64)]),
            allocations: Arc::clone(&allocations),
        },
    );
    let staging = make_arena(2, vec![class(2, 2, 1, 64, 0, 64)]);
    let allocator = LocalAllocator::new(vec![plain, counted], staging).unwrap();

    let first = allocator.allocate_local(segment_id(1), 1).unwrap();
    let second = allocator.allocate_local(segment_id(2), 1).unwrap();
    assert_eq!(allocations.load(std::sync::atomic::Ordering::Relaxed), 1);
    allocator.release_local(second).unwrap();
    allocator.release_local(first).unwrap();
}

fn buddy_arena(region_id: u64, first: u64, capacity: u64, min: u64, max: u64) -> BuddyArena {
    BuddyArena::try_new(
        RegionId::new(region_id),
        SlotIndex::new(first),
        BuddyLayout::try_new(capacity, min, max).unwrap(),
    )
    .unwrap()
}

/// Registers `arena` as the only segment of a new Global allocator.
fn buddy_allocator(segment_ref: SegmentRef, arena: BuddyArena) -> GlobalAllocator {
    let allocator = GlobalAllocator::new();
    allocator
        .register_segment(
            segment_ref,
            GlobalSegmentAllocator::new(arena, PoolEpoch::INITIAL),
        )
        .unwrap();
    allocator
}

#[test]
fn buddy_slot_indices_name_fixed_aligned_blocks_by_size_and_position() {
    // 744 bytes: two 256-byte roots, a 128-byte and a 64-byte root.
    let arena = buddy_arena(1, 100, 744, 64, 256);
    let location = |index| arena.offset_and_capacity(SlotIndex::new(index));
    // Two 256-byte blocks, then five 128-byte and eleven 64-byte blocks.
    for (index, offset, capacity) in [
        (100, 0, 256),
        (101, 256, 256),
        (102, 0, 128),
        (103, 128, 128),
        (106, 512, 128),
        (107, 0, 64),
        (110, 192, 64),
        (116, 576, 64),
        (117, 640, 64),
    ] {
        assert_eq!(location(index), Ok((offset, capacity)), "slot {index}");
    }
    assert_eq!(location(99), Err(AllocatorError::InvalidSlot));
    assert_eq!(location(118), Err(AllocatorError::InvalidSlot));
}

#[test]
fn buddy_layout_rejects_invalid_geometry() {
    for (capacity, min, max) in [
        (256, 48, 256),
        (256, 64, 192),
        (256, 512, 256),
        (128, 64, 256),
        (u64::MAX, 1, 1 << 62),
    ] {
        assert_eq!(
            BuddyLayout::try_new(capacity, min, max),
            Err(AllocatorError::InvalidLayout),
            "{capacity} {min} {max}"
        );
    }
    let layout = BuddyLayout::try_new(256, 64, 256).unwrap();
    assert_eq!(layout.slot_count(), 7);
    assert!(matches!(
        BuddyArena::try_new(RegionId::new(1), SlotIndex::new(u64::MAX - 3), layout),
        Err(AllocatorError::InvalidLayout)
    ));
    // Allocated flags for 2^62 blocks cannot be allocated.
    let layout = BuddyLayout::try_new(1 << 62, 1, 1).unwrap();
    assert!(matches!(
        BuddyArena::try_new(RegionId::new(1), SlotIndex::new(0), layout),
        Err(AllocatorError::InvalidLayout)
    ));
}

#[test]
fn buddy_allocation_splits_the_smallest_fitting_block_and_release_merges() {
    let mut arena = buddy_arena(1, 100, 744, 64, 256);
    let allocate = |arena: &mut BuddyArena, size| {
        arena
            .allocate(size)
            .map(|allocation| (allocation.slot_index().get(), allocation.offset()))
    };

    // The 64-byte root goes first, then the halves of the 128-byte root, and
    // only then a 256-byte root is split.
    assert_eq!(allocate(&mut arena, 60), Ok((117, 640)));
    assert_eq!(allocate(&mut arena, 60), Ok((115, 512)));
    assert_eq!(allocate(&mut arena, 60), Ok((116, 576)));
    assert_eq!(allocate(&mut arena, 60), Ok((107, 0)));
    assert_eq!(allocate(&mut arena, 200), Ok((101, 256)));
    assert_eq!(
        allocate(&mut arena, 200),
        Err(AllocatorError::InsufficientCapacity)
    );
    assert_eq!(
        allocate(&mut arena, 257),
        Err(AllocatorError::ValueTooLarge)
    );
    assert_eq!(allocate(&mut arena, 0), Err(AllocatorError::InvalidSize));

    // A split block is not allocated, so it cannot be released.
    assert_eq!(
        arena.release(SlotIndex::new(100)),
        Err(AllocatorError::InvalidSlot)
    );
    // Freeing slot 107 merges its whole root back, which has its own index.
    arena.release(SlotIndex::new(107)).unwrap();
    assert_eq!(
        arena.release(SlotIndex::new(107)),
        Err(AllocatorError::InvalidSlot)
    );
    assert_eq!(allocate(&mut arena, 200), Ok((100, 0)));
}

#[test]
fn releasing_every_small_block_restores_the_largest_blocks() {
    // 500 bytes with blocks of 1 to 64 bytes: seven 64-byte roots, then
    // 32-, 16- and 4-byte roots.
    let segment_ref = SegmentRef::new(PeerId::new(1), segment_id(1));
    let allocator = buddy_allocator(segment_ref, buddy_arena(1, 0, 500, 1, 64));
    let mut small: Vec<_> = (0..500)
        .map(|_| Some(allocator.reserve(segment_ref, 1).unwrap()))
        .collect();
    assert!(matches!(
        allocator.reserve(segment_ref, 1),
        Err(AllocatorError::InsufficientCapacity)
    ));
    // Release in a scattered order.
    for i in 0..500 {
        allocator
            .release_reservation(small[i * 7 % 500].take().unwrap())
            .unwrap();
    }

    let snapshot = allocator.capacity_snapshot(segment_ref).unwrap();
    assert_eq!(snapshot.allocated_slots(), 0);
    assert_eq!(snapshot.largest_allocatable_extent(), Some(64));
    let free: Vec<_> = snapshot
        .by_size_class()
        .iter()
        .map(|class| (class.slot_capacity(), class.free_slots()))
        .filter(|(_, free)| *free != 0)
        .collect();
    assert_eq!(free, vec![(4, 1), (16, 1), (32, 1), (64, 7)]);
}

#[test]
fn allocation_takes_the_lowest_free_block_across_bitmap_words() {
    // 8,192 one-byte blocks span three bitmap layers.
    let mut arena = buddy_arena(1, 0, 1 << 13, 1, 1);
    for _ in 0..1 << 13 {
        arena.allocate(1).unwrap();
    }
    for index in [8191, 4096, 4095, 64, 63, 0] {
        arena.release(SlotIndex::new(index)).unwrap();
    }

    let allocated: Vec<_> = (0..6)
        .map(|_| arena.allocate(1).unwrap().slot_index().get())
        .collect();
    assert_eq!(allocated, vec![0, 63, 64, 4095, 4096, 8191]);
    assert_eq!(arena.allocate(1), Err(AllocatorError::InsufficientCapacity));
}

#[test]
fn held_reservation_keeps_its_parent_split_until_released() {
    let segment_ref = SegmentRef::new(PeerId::new(1), segment_id(1));
    let allocator = buddy_allocator(segment_ref, buddy_arena(1, 0, 128, 64, 128));

    let held = allocator.reserve(segment_ref, 64).unwrap();
    let buddy = allocator.reserve(segment_ref, 64).unwrap();
    allocator.release_reservation(buddy).unwrap();
    assert!(matches!(
        allocator.reserve(segment_ref, 128),
        Err(AllocatorError::InsufficientCapacity)
    ));

    allocator.release_reservation(held).unwrap();
    assert_eq!(allocator.reserve(segment_ref, 128).unwrap().offset(), 0);
}

#[test]
fn buddy_staging_and_local_segments_release_by_region() {
    // A 128-byte root and a 64-byte root for Local segment 1, and two 64-byte
    // staging buffers.
    let local = LocalSegmentAllocator::new(segment_id(1), buddy_arena(7, 10, 192, 64, 128));
    let allocator = LocalAllocator::new(vec![local], buddy_arena(8, 0, 128, 64, 64)).unwrap();

    let slot = allocator.allocate_local(segment_id(1), 60).unwrap();
    assert_eq!((slot.region_id(), slot.offset()), (RegionId::new(7), 128));
    let staging = allocator.allocate_staging(60).unwrap();
    assert_eq!(staging.region_id(), RegionId::new(8));
    // Staging rejects an allocation of another region.
    assert_eq!(
        allocator.release_staging(slot),
        Err(AllocatorError::InvalidSlot)
    );
    allocator.release_staging(staging).unwrap();
}

#[test]
fn random_buddy_traffic_never_overlaps_and_merges_back() {
    // 1000 bytes with blocks of 8 to 128 bytes: seven 128-byte roots, then
    // 64-, 32- and 8-byte roots.
    let segment_ref = SegmentRef::new(PeerId::new(1), segment_id(1));
    let allocator = buddy_allocator(segment_ref, buddy_arena(1, 0, 1000, 8, 128));
    let initial = allocator.capacity_snapshot(segment_ref).unwrap();
    let mut held: Vec<GlobalReservation> = Vec::new();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    for _ in 0..20_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if !state.is_multiple_of(3) && !held.is_empty() {
            let index = (state >> 8) as usize % held.len();
            let allocation = held.swap_remove(index);
            allocator.release_reservation(allocation).unwrap();
        } else if let Ok(allocation) = allocator.reserve(segment_ref, 1 + (state >> 20) % 128) {
            let end = allocation.offset() + allocation.capacity();
            assert!(end <= 1000);
            assert!(held.iter().all(|other| end <= other.offset()
                || other.offset() + other.capacity() <= allocation.offset()));
            held.push(allocation);
        }
    }
    for allocation in held {
        allocator.release_reservation(allocation).unwrap();
    }
    assert_eq!(allocator.capacity_snapshot(segment_ref).unwrap(), initial);
}

#[test]
fn largest_free_staging_extent_tracks_allocations_splits_and_merges() {
    let buddy = LocalAllocator::staging_only(buddy_arena(1, 0, 256, 64, 256));
    assert_eq!(buddy.largest_free_staging_extent(), Some(256));
    let first = buddy.allocate_staging(64).unwrap();
    assert_eq!(buddy.largest_free_staging_extent(), Some(128));
    let second = buddy.allocate_staging(128).unwrap();
    assert_eq!(buddy.largest_free_staging_extent(), Some(64));
    let third = buddy.allocate_staging(64).unwrap();
    assert_eq!(buddy.largest_free_staging_extent(), None);
    buddy.release_staging(first).unwrap();
    assert_eq!(buddy.largest_free_staging_extent(), Some(64));
    buddy.release_staging(third).unwrap();
    assert_eq!(buddy.largest_free_staging_extent(), Some(128));
    buddy.release_staging(second).unwrap();
    assert_eq!(buddy.largest_free_staging_extent(), Some(256));

    let size_classes = LocalAllocator::staging_only(make_arena(
        1,
        vec![class(1, 0, 1, 64, 0, 64), class(2, 1, 1, 256, 64, 256)],
    ));
    assert_eq!(size_classes.largest_free_staging_extent(), Some(256));
    let large = size_classes.allocate_staging(200).unwrap();
    assert_eq!(size_classes.largest_free_staging_extent(), Some(64));
    let small = size_classes.allocate_staging(10).unwrap();
    assert_eq!(size_classes.largest_free_staging_extent(), None);
    size_classes.release_staging(small).unwrap();
    assert_eq!(size_classes.largest_free_staging_extent(), Some(64));
    size_classes.release_staging(large).unwrap();
    assert_eq!(size_classes.largest_free_staging_extent(), Some(256));
}

#[test]
fn global_reservations_consume_serials_even_when_abandoned() {
    fn check(arena: impl SegmentAllocator + 'static) {
        let allocator = GlobalAllocator::new();
        let segment = SegmentRef::new(
            PeerId::new(1),
            SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
        );
        let epoch = PoolEpoch::INITIAL;
        let region = arena.region_id();
        allocator
            .register_segment(segment, GlobalSegmentAllocator::new(arena, epoch))
            .unwrap();

        let first = allocator.reserve(segment, 32).unwrap();
        let offset = first.offset();
        assert_eq!(first.serial().get(), 1);
        assert_eq!(first.segment_ref(), segment);
        assert_eq!(first.pool_epoch(), epoch);
        assert_eq!(first.region_id(), region);
        assert_eq!(first.capacity(), 64);
        let second = allocator.reserve(segment, 32).unwrap();
        assert!(offset.abs_diff(second.offset()) >= first.capacity());
        assert!(matches!(
            allocator.reserve(segment, 32),
            Err(AllocatorError::InsufficientCapacity)
        ));

        // The first reservation can be abandoned without publishing. Its
        // bytes are reused, and the serial has advanced.
        allocator.release_reservation(first).unwrap();
        let reused = allocator.reserve(segment, 32).unwrap();
        assert_eq!(reused.offset(), offset);
        assert_eq!(reused.serial().get(), 3);
        allocator.release_reservation(reused).unwrap();
        allocator.release_reservation(second).unwrap();
        assert_eq!(
            allocator
                .capacity_snapshot(segment)
                .unwrap()
                .allocated_slots(),
            0
        );
    }

    check(make_arena(1, vec![class(1, 0, 2, 64, 0, 64)]));
    check(buddy_arena(1, 0, 128, 64, 64));
}

#[test]
fn segment_removal_requires_reservations_to_be_released() {
    let allocator = GlobalAllocator::new();
    let segment = SegmentRef::new(
        PeerId::new(1),
        SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
    );
    let epoch = PoolEpoch::new(2);
    let new_allocator = |epoch| {
        let arena = make_arena(1, vec![class(1, 0, 1, 64, 0, 64)]);
        GlobalSegmentAllocator::new(arena, epoch)
    };
    allocator
        .register_segment(segment, new_allocator(epoch))
        .unwrap();

    let held = allocator.reserve(segment, 32).unwrap();
    let offset = held.offset();
    let serial = held.serial();
    assert_eq!(
        allocator.unregister_segment(segment),
        Err(AllocatorError::SegmentBusy)
    );
    assert!(matches!(
        allocator.reserve(segment, 32),
        Err(AllocatorError::InsufficientCapacity)
    ));
    allocator.release_reservation(held).unwrap();
    allocator.unregister_segment(segment).unwrap();

    for stale_epoch in [PoolEpoch::INITIAL, epoch] {
        assert_eq!(
            allocator.register_segment(segment, new_allocator(stale_epoch)),
            Err(AllocatorError::StaleReference)
        );
    }

    let newer_epoch = epoch.checked_next().unwrap();
    allocator
        .register_segment(segment, new_allocator(newer_epoch))
        .unwrap();
    let replacement = allocator.reserve(segment, 32).unwrap();
    assert_eq!(replacement.pool_epoch(), newer_epoch);
    assert_eq!(replacement.offset(), offset);
    assert_eq!(replacement.serial(), serial);
    allocator.release_reservation(replacement).unwrap();
}
