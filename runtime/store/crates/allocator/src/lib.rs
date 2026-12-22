// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared immutable slot layouts and mutable size-class free lists.

#![forbid(unsafe_code)]

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, RwLock};

use bitvec::vec::BitVec;
use nixl_store_types::internal::{
    AllocationSerial, PeerId, PoolEpoch, RegionId, SegmentId, SegmentRef, SizeClassId, SlotIndex,
};
use thiserror::Error;
use tracing::{info, instrument, trace, warn};

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum AllocatorError {
    #[error("allocation size must be greater than zero")]
    InvalidSize,
    #[error("allocation is too large for the maximum size class")]
    ValueTooLarge,
    #[error("no fitting slot is currently available")]
    InsufficientCapacity,
    #[error("invalid allocator layout")]
    InvalidLayout,
    #[error("no Local segment {0:?}")]
    UnknownLocalSegment(SegmentId),
    #[error("Local segment {0:?} is configured twice")]
    DuplicateLocalSegment(SegmentId),
    #[error("region {0:?} is used by another Local segment or by staging")]
    LocalRegionConflict(RegionId),
    #[error("invalid segment")]
    InvalidSegment,
    #[error("segment still has allocated slots")]
    SegmentBusy,
    #[error("invalid slot")]
    InvalidSlot,
    #[error("slot reference is stale or belongs to another peer")]
    StaleReference,
    #[error("allocation serials are exhausted for this segment epoch")]
    SerialExhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotClassLayout {
    first_slot_index: SlotIndex,
    slot_count: u64,
    slot_capacity: u64,
    offset_within_region: u64,
    stride: u64,
}

impl SlotClassLayout {
    pub fn try_new(
        first_slot_index: SlotIndex,
        slot_count: u64,
        slot_capacity: u64,
        offset_within_region: u64,
        stride: u64,
        region_length: u64,
    ) -> Result<Self, AllocatorError> {
        if slot_count == 0
            || slot_capacity == 0
            || stride < slot_capacity
            || usize::try_from(slot_count).is_err()
        {
            return Err(AllocatorError::InvalidLayout);
        }

        let last_ordinal = slot_count - 1;
        if first_slot_index.get().checked_add(last_ordinal).is_none() {
            return Err(AllocatorError::InvalidLayout);
        }
        let byte_end = last_ordinal
            .checked_mul(stride)
            .and_then(|distance| offset_within_region.checked_add(distance))
            .and_then(|last_offset| last_offset.checked_add(slot_capacity))
            .ok_or(AllocatorError::InvalidLayout)?;
        if byte_end > region_length {
            return Err(AllocatorError::InvalidLayout);
        }

        Ok(Self {
            first_slot_index,
            slot_count,
            slot_capacity,
            offset_within_region,
            stride,
        })
    }

    pub const fn first_slot_index(&self) -> SlotIndex {
        self.first_slot_index
    }

    pub const fn slot_count(&self) -> u64 {
        self.slot_count
    }

    pub const fn slot_capacity(&self) -> u64 {
        self.slot_capacity
    }

    pub const fn offset_within_region(&self) -> u64 {
        self.offset_within_region
    }

    pub const fn stride(&self) -> u64 {
        self.stride
    }

    fn ordinal(&self, index: SlotIndex) -> Option<usize> {
        let ordinal = index
            .get()
            .checked_sub(self.first_slot_index.get())
            .filter(|ordinal| *ordinal < self.slot_count)?;
        usize::try_from(ordinal).ok()
    }

    fn resolve_ordinal(&self, ordinal: usize) -> Option<(SlotIndex, u64)> {
        let ordinal = u64::try_from(ordinal).ok()?;
        if ordinal >= self.slot_count {
            return None;
        }
        let index = self.first_slot_index.get().checked_add(ordinal)?;
        let offset = ordinal
            .checked_mul(self.stride)?
            .checked_add(self.offset_within_region)?;
        Some((SlotIndex::new(index), offset))
    }

    pub fn slot_offset(&self, index: SlotIndex) -> Result<u64, AllocatorError> {
        let ordinal = self.ordinal(index).ok_or(AllocatorError::InvalidSlot)?;
        self.resolve_ordinal(ordinal)
            .map(|(_, offset)| offset)
            .ok_or(AllocatorError::InvalidSlot)
    }

    fn last_slot_index(&self) -> u64 {
        self.first_slot_index.get() + (self.slot_count - 1)
    }

    fn byte_end(&self) -> u64 {
        self.offset_within_region + (self.slot_count - 1) * self.stride + self.slot_capacity
    }
}

#[derive(Debug)]
pub struct SlotClass {
    size_class_id: SizeClassId,
    layout: SlotClassLayout,
    free_ordinals: Vec<usize>,
    allocated: BitVec,
}

impl SlotClass {
    pub fn new(size_class_id: SizeClassId, layout: SlotClassLayout) -> Self {
        let slot_count = usize::try_from(layout.slot_count)
            .expect("layout admission validated slot_count fits usize");
        let free_ordinals = (0..slot_count).rev().collect();

        Self {
            size_class_id,
            layout,
            free_ordinals,
            allocated: BitVec::repeat(false, slot_count),
        }
    }

    pub const fn size_class_id(&self) -> SizeClassId {
        self.size_class_id
    }

    pub const fn layout(&self) -> &SlotClassLayout {
        &self.layout
    }

    pub const fn total_slots(&self) -> u64 {
        self.layout.slot_count
    }

    pub fn free_slots(&self) -> u64 {
        self.free_ordinals.len() as u64
    }

    pub fn allocated_slots(&self) -> u64 {
        self.total_slots() - self.free_slots()
    }

    pub fn rounded_allocated_bytes(&self) -> u64 {
        self.allocated_slots() * self.layout.slot_capacity
    }

    fn allocate(&mut self) -> Option<(SlotIndex, u64)> {
        let ordinal = self.free_ordinals.pop()?;
        assert!(!self.allocated[ordinal]);
        let resolved = self
            .layout
            .resolve_ordinal(ordinal)
            .expect("free ordinal belongs to its class");
        self.allocated.set(ordinal, true);
        Some(resolved)
    }

    fn is_free(&self, index: SlotIndex) -> Result<bool, AllocatorError> {
        let ordinal = self
            .layout
            .ordinal(index)
            .ok_or(AllocatorError::InvalidSlot)?;
        Ok(!self.allocated[ordinal])
    }

    fn release(&mut self, index: SlotIndex) -> Result<(), AllocatorError> {
        let ordinal = self
            .layout
            .ordinal(index)
            .ok_or(AllocatorError::InvalidSlot)?;
        if !self.allocated[ordinal] {
            return Err(AllocatorError::InvalidSlot);
        }
        self.allocated.set(ordinal, false);
        self.free_ordinals.push(ordinal);
        Ok(())
    }
}

#[derive(Debug)]
pub struct SlotArena {
    region_id: RegionId,
    size_classes: Vec<SlotClass>,
    classes_by_slot_index: Vec<usize>,
}

impl SlotArena {
    pub fn try_new(
        region_id: RegionId,
        mut size_classes: Vec<SlotClass>,
    ) -> Result<Self, AllocatorError> {
        let layouts: Vec<_> = size_classes
            .iter()
            .map(|class| (class.size_class_id, class.layout))
            .collect();
        validate_slot_class_layouts(&layouts)?;

        size_classes
            .sort_unstable_by_key(|class| (class.layout.slot_capacity, class.size_class_id.get()));
        let mut classes_by_slot_index: Vec<_> = (0..size_classes.len()).collect();
        classes_by_slot_index
            .sort_unstable_by_key(|index| size_classes[*index].layout.first_slot_index.get());

        Ok(Self {
            region_id,
            size_classes,
            classes_by_slot_index,
        })
    }

    pub const fn region_id(&self) -> RegionId {
        self.region_id
    }

    fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
        if size == 0 {
            return Err(AllocatorError::InvalidSize);
        }
        let first_fitting = self
            .size_classes
            .partition_point(|class| class.layout.slot_capacity < size);
        if first_fitting == self.size_classes.len() {
            return Err(AllocatorError::ValueTooLarge);
        }

        let class_index = (first_fitting..self.size_classes.len())
            .find(|index| !self.size_classes[*index].free_ordinals.is_empty())
            .ok_or(AllocatorError::InsufficientCapacity)?;
        let class = &mut self.size_classes[class_index];
        let (slot_index, offset) = class
            .allocate()
            .expect("selected size class was asserted non-empty");

        Ok(SlotAllocation {
            size_class_id: class.size_class_id,
            slot_index,
            region_id: self.region_id,
            offset,
            capacity: class.layout.slot_capacity,
        })
    }

    fn release(&mut self, index: SlotIndex) -> Result<(), AllocatorError> {
        let class_index = self
            .class_index_for(index)
            .ok_or(AllocatorError::InvalidSlot)?;
        self.size_classes[class_index].release(index)
    }

    pub fn offset_and_capacity(&self, index: SlotIndex) -> Result<(u64, u64), AllocatorError> {
        let class = &self.size_classes[self
            .class_index_for(index)
            .ok_or(AllocatorError::InvalidSlot)?];
        Ok((class.layout.slot_offset(index)?, class.layout.slot_capacity))
    }

    pub fn total_slots(&self) -> u64 {
        self.size_classes.iter().map(SlotClass::total_slots).sum()
    }

    pub fn free_slots(&self) -> u64 {
        self.size_classes.iter().map(SlotClass::free_slots).sum()
    }

    pub fn allocated_slots(&self) -> u64 {
        self.size_classes
            .iter()
            .map(SlotClass::allocated_slots)
            .sum()
    }

    pub fn rounded_allocated_bytes(&self) -> u64 {
        self.size_classes
            .iter()
            .map(SlotClass::rounded_allocated_bytes)
            .sum()
    }

    pub fn capacity_snapshot(&self) -> CapacitySnapshot {
        let mut by_size_class = Vec::with_capacity(self.size_classes.len());
        let mut total_slots = 0;
        let mut free_slots = 0;
        let mut allocated_slots = 0;
        let mut rounded_allocated_bytes = 0;
        let mut largest_allocatable_extent = None;

        for class in &self.size_classes {
            let class_total_slots = class.total_slots();
            let class_free_slots = class.free_slots();
            let class_allocated_slots = class_total_slots - class_free_slots;
            let class_rounded_allocated_bytes = class_allocated_slots * class.layout.slot_capacity;

            total_slots += class_total_slots;
            free_slots += class_free_slots;
            allocated_slots += class_allocated_slots;
            rounded_allocated_bytes += class_rounded_allocated_bytes;
            if class_free_slots != 0 {
                largest_allocatable_extent = Some(class.layout.slot_capacity);
            }
            by_size_class.push(SizeClassCapacitySnapshot {
                size_class_id: class.size_class_id,
                slot_capacity: class.layout.slot_capacity,
                total_slots: class_total_slots,
                free_slots: class_free_slots,
                allocated_slots: class_allocated_slots,
                rounded_allocated_bytes: class_rounded_allocated_bytes,
            });
        }

        CapacitySnapshot {
            by_size_class,
            total_slots,
            free_slots,
            allocated_slots,
            rounded_allocated_bytes,
            largest_allocatable_extent,
        }
    }

    pub fn largest_allocatable_extent(&self) -> Option<u64> {
        self.size_classes
            .iter()
            .rev()
            .find(|class| !class.free_ordinals.is_empty())
            .map(|class| class.layout.slot_capacity)
    }

    pub fn class(&self, size_class_id: SizeClassId) -> Option<&SlotClass> {
        self.size_classes
            .iter()
            .find(|class| class.size_class_id == size_class_id)
    }

    fn is_free(&self, index: SlotIndex) -> Result<bool, AllocatorError> {
        let class_index = self
            .class_index_for(index)
            .ok_or(AllocatorError::InvalidSlot)?;
        self.size_classes[class_index].is_free(index)
    }

    fn class_index_for(&self, index: SlotIndex) -> Option<usize> {
        let position = self.classes_by_slot_index.partition_point(|class_index| {
            self.size_classes[*class_index]
                .layout
                .first_slot_index
                .get()
                <= index.get()
        });
        let class_index = *self.classes_by_slot_index.get(position.checked_sub(1)?)?;
        self.size_classes[class_index]
            .layout
            .ordinal(index)
            .map(|_| class_index)
    }
}

/// Validates a complete, nonallocating set of immutable slot class layouts.
pub fn validate_slot_class_layouts(
    classes: &[(SizeClassId, SlotClassLayout)],
) -> Result<(), AllocatorError> {
    if classes.is_empty() {
        return Err(AllocatorError::InvalidLayout);
    }

    let mut class_ids = HashSet::with_capacity(classes.len());
    if classes.iter().any(|(id, _)| !class_ids.insert(*id)) {
        return Err(AllocatorError::InvalidLayout);
    }
    for left in 0..classes.len() {
        for right in left + 1..classes.len() {
            let a = &classes[left].1;
            let b = &classes[right].1;
            if index_ranges_overlap(a, b) || byte_extents_overlap(a, b) {
                return Err(AllocatorError::InvalidLayout);
            }
        }
    }
    Ok(())
}

fn index_ranges_overlap(a: &SlotClassLayout, b: &SlotClassLayout) -> bool {
    a.first_slot_index.get() <= b.last_slot_index()
        && b.first_slot_index.get() <= a.last_slot_index()
}

/// Physical allocation within one segment's region.
///
/// The Manager (for Global segments) and NSClient (for Local segments) reach
/// a segment's allocator only through this interface, so the implementation
/// can be replaced in one place. Each segment holds its allocator as a
/// `Box<dyn SegmentAllocator>`, so segments of one node or Manager may use
/// different implementations. Callers hold one lock per segment around
/// each call; implementations do no locking of their own. Slots are named by
/// [`SlotIndex`]; an implementation may hand out extents of any length, and
/// maps each live index to its offset and length.
pub trait SegmentAllocator: Send + fmt::Debug {
    /// Allocates at least `size` bytes, choosing the smallest fitting space.
    ///
    /// Returns [`AllocatorError::ValueTooLarge`] when the allocator's layout or
    /// limits could never satisfy `size`, even when empty. Returns
    /// [`AllocatorError::InsufficientCapacity`] when `size` is supported but
    /// the currently available space cannot fit it.
    fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError>;

    /// Frees the allocated slot `slot`.
    ///
    /// Returns `AllocatorError::InvalidSlot` for an index this allocator
    /// does not hold, and an error for a slot that is already free. The
    /// caller is responsible for freeing each allocation once: a stale index
    /// frees whatever occupies the slot now.
    fn release(&mut self, slot: SlotIndex) -> Result<(), AllocatorError>;

    /// Returns the region whose memory this allocator hands out. Every
    /// [`SlotAllocation`] it returns names this region.
    fn region_id(&self) -> RegionId;

    /// Reports whether `slot` is currently allocated.
    fn is_allocated(&self, slot: SlotIndex) -> Result<bool, AllocatorError>;

    /// Returns the segment's current capacity.
    fn capacity_snapshot(&self) -> CapacitySnapshot;

    /// Returns the number of live allocations.
    fn allocated_slots(&self) -> u64 {
        self.capacity_snapshot().allocated_slots()
    }

    /// Returns the largest free slot capacity, or `None` when no slot is free.
    fn largest_allocatable_extent(&self) -> Option<u64> {
        self.capacity_snapshot().largest_allocatable_extent()
    }
}

impl SegmentAllocator for SlotArena {
    fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
        SlotArena::allocate(self, size)
    }

    fn release(&mut self, slot: SlotIndex) -> Result<(), AllocatorError> {
        SlotArena::release(self, slot)
    }

    fn region_id(&self) -> RegionId {
        SlotArena::region_id(self)
    }

    fn is_allocated(&self, slot: SlotIndex) -> Result<bool, AllocatorError> {
        self.is_free(slot).map(|free| !free)
    }

    fn capacity_snapshot(&self) -> CapacitySnapshot {
        SlotArena::capacity_snapshot(self)
    }

    fn allocated_slots(&self) -> u64 {
        SlotArena::allocated_slots(self)
    }

    fn largest_allocatable_extent(&self) -> Option<u64> {
        self.size_classes
            .iter()
            .rev()
            .find(|class| class.free_slots() != 0)
            .map(|class| class.layout.slot_capacity)
    }
}

fn byte_extents_overlap(a: &SlotClassLayout, b: &SlotClassLayout) -> bool {
    a.offset_within_region < b.byte_end() && b.offset_within_region < a.byte_end()
}

#[derive(Debug, Eq, PartialEq)]
pub struct SlotAllocation {
    size_class_id: SizeClassId,
    slot_index: SlotIndex,
    region_id: RegionId,
    offset: u64,
    capacity: u64,
}

impl SlotAllocation {
    pub const fn size_class_id(&self) -> SizeClassId {
        self.size_class_id
    }

    pub const fn slot_index(&self) -> SlotIndex {
        self.slot_index
    }

    pub const fn region_id(&self) -> RegionId {
        self.region_id
    }

    pub const fn offset(&self) -> u64 {
        self.offset
    }

    pub const fn capacity(&self) -> u64 {
        self.capacity
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SizeClassCapacitySnapshot {
    size_class_id: SizeClassId,
    slot_capacity: u64,
    total_slots: u64,
    free_slots: u64,
    allocated_slots: u64,
    rounded_allocated_bytes: u64,
}

impl SizeClassCapacitySnapshot {
    pub const fn size_class_id(&self) -> SizeClassId {
        self.size_class_id
    }

    pub const fn slot_capacity(&self) -> u64 {
        self.slot_capacity
    }

    pub const fn total_slots(&self) -> u64 {
        self.total_slots
    }

    pub const fn free_slots(&self) -> u64 {
        self.free_slots
    }

    pub const fn allocated_slots(&self) -> u64 {
        self.allocated_slots
    }

    pub const fn rounded_allocated_bytes(&self) -> u64 {
        self.rounded_allocated_bytes
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapacitySnapshot {
    by_size_class: Vec<SizeClassCapacitySnapshot>,
    total_slots: u64,
    free_slots: u64,
    allocated_slots: u64,
    rounded_allocated_bytes: u64,
    largest_allocatable_extent: Option<u64>,
}

impl CapacitySnapshot {
    pub fn by_size_class(&self) -> &[SizeClassCapacitySnapshot] {
        &self.by_size_class
    }

    pub const fn total_slots(&self) -> u64 {
        self.total_slots
    }

    pub const fn free_slots(&self) -> u64 {
        self.free_slots
    }

    pub const fn allocated_slots(&self) -> u64 {
        self.allocated_slots
    }

    pub const fn rounded_allocated_bytes(&self) -> u64 {
        self.rounded_allocated_bytes
    }

    pub const fn largest_allocatable_extent(&self) -> Option<u64> {
        self.largest_allocatable_extent
    }
}

/// Immutable geometry of a buddy-allocated region.
///
/// The region is cut into roots: whole blocks of the largest size, then at
/// most one block of each smaller size. Every block the region can be split
/// into has a fixed ordinal, larger sizes first, then by offset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuddyLayout {
    min_block_size: u64,
    /// Blocks of each level; level `l` blocks hold `min_block_size << l` bytes.
    block_counts: Vec<u64>,
    /// Ordinal of the first block of each level.
    first_ordinals: Vec<u64>,
    slot_count: u64,
}

impl BuddyLayout {
    /// Describes `capacity` bytes split into blocks of `min_block_size` up to
    /// `max_block_size` bytes. Returns `InvalidLayout` when a size is not a
    /// power of two, the minimum is above the maximum, the region cannot hold
    /// one largest block, or the slot count overflows.
    pub fn try_new(
        capacity: u64,
        min_block_size: u64,
        max_block_size: u64,
    ) -> Result<Self, AllocatorError> {
        if !min_block_size.is_power_of_two()
            || !max_block_size.is_power_of_two()
            || min_block_size > max_block_size
            || capacity < max_block_size
        {
            return Err(AllocatorError::InvalidLayout);
        }
        let max_level = (max_block_size.ilog2() - min_block_size.ilog2()) as usize;
        let block_counts: Vec<_> = (0..=max_level)
            .map(|level| capacity / (min_block_size << level))
            .collect();
        let mut first_ordinals = vec![0; max_level + 1];
        let mut slot_count = 0_u64;
        for level in (0..=max_level).rev() {
            first_ordinals[level] = slot_count;
            slot_count = slot_count
                .checked_add(block_counts[level])
                .ok_or(AllocatorError::InvalidLayout)?;
        }
        Ok(Self {
            min_block_size,
            block_counts,
            first_ordinals,
            slot_count,
        })
    }

    /// Returns the number of blocks, which is the number of slot indices.
    pub const fn slot_count(&self) -> u64 {
        self.slot_count
    }

    /// Returns the smallest block size.
    pub const fn min_block_size(&self) -> u64 {
        self.min_block_size
    }

    /// Returns the largest block size, which bounds every allocation.
    pub fn max_block_size(&self) -> u64 {
        self.block_size(self.max_level())
    }

    fn max_level(&self) -> u32 {
        (self.block_counts.len() - 1) as u32
    }

    fn block_size(&self, level: u32) -> u64 {
        self.min_block_size << level
    }

    /// Returns the level and position of the block at `ordinal`.
    fn block(&self, ordinal: u64) -> Option<(u32, u64)> {
        let level = self
            .first_ordinals
            .partition_point(|&first| first > ordinal);
        let position = ordinal - self.first_ordinals.get(level)?;
        (position < self.block_counts[level]).then_some((level as u32, position))
    }
}

/// Buddy allocator of one segment or staging region.
///
/// A request splits the lowest smallest free block that fits down to the
/// needed size; a release merges a block with its free buddy. Slot indices
/// follow [`BuddyLayout`], so an index always names the same block.
#[derive(Debug)]
pub struct BuddyArena {
    region_id: RegionId,
    first_slot_index: SlotIndex,
    layout: BuddyLayout,
    /// Free blocks of each level.
    free: Vec<FreeBlocks>,
    /// Bit `l` is set when level `l` has a free block.
    nonempty_levels: u64,
    /// Allocated blocks, by ordinal.
    allocated: BitVec<u64>,
    allocated_per_level: Vec<u64>,
}

impl BuddyArena {
    /// Creates an arena with every root free and slots numbered from
    /// `first_slot_index`. Returns `InvalidLayout` when the slot indices
    /// overflow or the bookkeeping cannot be allocated.
    pub fn try_new(
        region_id: RegionId,
        first_slot_index: SlotIndex,
        layout: BuddyLayout,
    ) -> Result<Self, AllocatorError> {
        first_slot_index
            .get()
            .checked_add(layout.slot_count)
            .ok_or(AllocatorError::InvalidLayout)?;
        let max_level = layout.max_level() as usize;
        let mut free = Vec::with_capacity(max_level + 1);
        for (level, &blocks) in layout.block_counts.iter().enumerate() {
            let mut level_free = FreeBlocks::try_new(blocks, level == max_level)?;
            // Below the largest size, an odd count ends with a root.
            if level < max_level && !blocks.is_multiple_of(2) {
                level_free.insert(blocks - 1);
            }
            free.push(level_free);
        }
        let nonempty_levels = free
            .iter()
            .enumerate()
            .filter(|(_, level_free)| level_free.count != 0)
            .fold(0, |mask, (level, _)| mask | 1 << level);
        Ok(Self {
            region_id,
            first_slot_index,
            free,
            nonempty_levels,
            allocated: BitVec::from_vec(zeroed_words(layout.slot_count)?),
            allocated_per_level: vec![0; max_level + 1],
            layout,
        })
    }

    /// Returns the offset and capacity of the block at `index`.
    pub fn offset_and_capacity(&self, index: SlotIndex) -> Result<(u64, u64), AllocatorError> {
        let (_, level, position) = self.locate(index)?;
        let capacity = self.layout.block_size(level);
        Ok((position * capacity, capacity))
    }

    /// Returns the ordinal, level and position of the block at `index`.
    fn locate(&self, index: SlotIndex) -> Result<(u64, u32, u64), AllocatorError> {
        let ordinal = index
            .get()
            .checked_sub(self.first_slot_index.get())
            .ok_or(AllocatorError::InvalidSlot)?;
        let (level, position) = self
            .layout
            .block(ordinal)
            .ok_or(AllocatorError::InvalidSlot)?;
        Ok((ordinal, level, position))
    }

    /// Clears the non-empty bit of `level` once it has no free block.
    fn update_nonempty(&mut self, level: u32) {
        if self.free[level as usize].count == 0 {
            self.nonempty_levels &= !(1 << level);
        }
    }
}

/// The free blocks of one buddy level, as one bit per position. Each layer
/// above has one bit per word of the layer below, set while that word is
/// non-zero, up to a single word, so every operation touches one word per
/// layer.
#[derive(Debug)]
struct FreeBlocks {
    /// Bit layers, from one bit per position to the single top word.
    layers: Vec<Vec<u64>>,
    count: u64,
}

impl FreeBlocks {
    /// Creates the set over `blocks` positions, all free or none.
    fn try_new(blocks: u64, all_free: bool) -> Result<Self, AllocatorError> {
        let mut layers = Vec::new();
        let mut bits = blocks;
        loop {
            let mut layer = zeroed_words(bits)?;
            if all_free {
                fill_bits(&mut layer, bits);
            }
            layers.push(layer);
            if bits <= 64 {
                break;
            }
            bits = bits.div_ceil(64);
        }
        Ok(Self {
            layers,
            count: if all_free { blocks } else { 0 },
        })
    }

    fn insert(&mut self, position: u64) {
        let mut index = position as usize;
        for layer in &mut self.layers {
            let word = &mut layer[index / 64];
            let was_empty = *word == 0;
            *word |= 1 << (index % 64);
            if !was_empty {
                break;
            }
            index /= 64;
        }
        self.count += 1;
    }

    /// Removes `position` and returns whether it was free.
    fn remove(&mut self, position: u64) -> bool {
        let mut index = position as usize;
        let bit = 1 << (index % 64);
        let Some(word) = self.layers[0]
            .get_mut(index / 64)
            .filter(|word| **word & bit != 0)
        else {
            return false;
        };
        *word &= !bit;
        let mut emptied = *word == 0;
        for layer in &mut self.layers[1..] {
            if !emptied {
                break;
            }
            index /= 64;
            let word = &mut layer[index / 64];
            *word &= !(1 << (index % 64));
            emptied = *word == 0;
        }
        self.count -= 1;
        true
    }

    /// Removes and returns the lowest free position.
    fn pop_first(&mut self) -> Option<u64> {
        let mut index = 0;
        for layer in self.layers.iter().rev() {
            let bits = layer.get(index).copied().filter(|&bits| bits != 0)?;
            index = index * 64 + bits.trailing_zeros() as usize;
        }
        self.remove(index as u64);
        Some(index as u64)
    }
}

/// Allocates zeroed words for `bits` bits, failing instead of aborting.
fn zeroed_words(bits: u64) -> Result<Vec<u64>, AllocatorError> {
    let len = usize::try_from(bits.div_ceil(64)).map_err(|_| AllocatorError::InvalidLayout)?;
    let mut words = Vec::new();
    words
        .try_reserve_exact(len)
        .map_err(|_| AllocatorError::InvalidLayout)?;
    words.resize(len, 0);
    Ok(words)
}

/// Sets the first `bits` bits of `words`.
fn fill_bits(words: &mut [u64], bits: u64) {
    words.fill(u64::MAX);
    if let Some(last) = words.last_mut().filter(|_| !bits.is_multiple_of(64)) {
        *last = (1 << (bits % 64)) - 1;
    }
}

impl SegmentAllocator for BuddyArena {
    fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
        if size == 0 {
            return Err(AllocatorError::InvalidSize);
        }
        if size > self.layout.max_block_size() {
            return Err(AllocatorError::ValueTooLarge);
        }
        let min_shift = self.layout.min_block_size.ilog2();
        let level = size
            .max(self.layout.min_block_size)
            .next_power_of_two()
            .ilog2()
            - min_shift;
        let fitting = self.nonempty_levels >> level;
        if fitting == 0 {
            return Err(AllocatorError::InsufficientCapacity);
        }
        let mut found = level + fitting.trailing_zeros();
        let mut position = self.free[found as usize]
            .pop_first()
            .expect("the level was marked non-empty");
        self.update_nonempty(found);
        // Split down to the requested size, freeing each upper half.
        while found > level {
            found -= 1;
            position *= 2;
            self.free[found as usize].insert(position + 1);
            self.nonempty_levels |= 1 << found;
        }
        let ordinal = self.layout.first_ordinals[level as usize] + position;
        self.allocated.set(ordinal as usize, true);
        self.allocated_per_level[level as usize] += 1;
        let capacity = self.layout.block_size(level);
        Ok(SlotAllocation {
            size_class_id: SizeClassId::new(level + 1),
            slot_index: SlotIndex::new(self.first_slot_index.get() + ordinal),
            region_id: self.region_id,
            offset: position * capacity,
            capacity,
        })
    }

    fn release(&mut self, slot: SlotIndex) -> Result<(), AllocatorError> {
        let (ordinal, mut level, mut position) = self.locate(slot)?;
        if !self.allocated[ordinal as usize] {
            return Err(AllocatorError::InvalidSlot);
        }
        self.allocated.set(ordinal as usize, false);
        self.allocated_per_level[level as usize] -= 1;
        // Merge with the buddy while it is free. A root's buddy position is
        // past its level, so it is never free.
        while level < self.layout.max_level() && self.free[level as usize].remove(position ^ 1) {
            self.update_nonempty(level);
            position /= 2;
            level += 1;
        }
        self.free[level as usize].insert(position);
        self.nonempty_levels |= 1 << level;
        Ok(())
    }

    fn region_id(&self) -> RegionId {
        self.region_id
    }

    fn is_allocated(&self, slot: SlotIndex) -> Result<bool, AllocatorError> {
        let (ordinal, _, _) = self.locate(slot)?;
        Ok(self.allocated[ordinal as usize])
    }

    /// Returns one row per block size, smallest first. Blocks of different
    /// sizes overlap, so a row's total counts every block of that size.
    fn capacity_snapshot(&self) -> CapacitySnapshot {
        let layout = &self.layout;
        let rows: Vec<_> = (0..=layout.max_level())
            .map(|level| {
                let slot_capacity = layout.block_size(level);
                let allocated_slots = self.allocated_per_level[level as usize];
                SizeClassCapacitySnapshot {
                    size_class_id: SizeClassId::new(level + 1),
                    slot_capacity,
                    total_slots: layout.block_counts[level as usize],
                    free_slots: self.free[level as usize].count,
                    allocated_slots,
                    rounded_allocated_bytes: allocated_slots * slot_capacity,
                }
            })
            .collect();
        CapacitySnapshot {
            total_slots: layout.slot_count,
            free_slots: rows.iter().map(|row| row.free_slots).sum(),
            allocated_slots: rows.iter().map(|row| row.allocated_slots).sum(),
            rounded_allocated_bytes: rows.iter().map(|row| row.rounded_allocated_bytes).sum(),
            largest_allocatable_extent: rows
                .iter()
                .rev()
                .find(|row| row.free_slots != 0)
                .map(|row| row.slot_capacity),
            by_size_class: rows,
        }
    }

    fn allocated_slots(&self) -> u64 {
        self.allocated_per_level.iter().sum()
    }

    fn largest_allocatable_extent(&self) -> Option<u64> {
        if self.nonempty_levels == 0 {
            return None;
        }
        let highest_level = u64::BITS - 1 - self.nonempty_levels.leading_zeros();
        Some(self.layout.block_size(highest_level))
    }
}

#[derive(Debug)]
pub enum SegmentAllocatorState {
    Active,
    Retired,
}

/// One Global reservation, including the private token needed to release it.
#[derive(Debug)]
#[must_use]
pub struct GlobalReservation {
    segment_ref: SegmentRef,
    pool_epoch: PoolEpoch,
    serial: AllocationSerial,
    allocation: SlotAllocation,
}

impl GlobalReservation {
    pub const fn segment_ref(&self) -> SegmentRef {
        self.segment_ref
    }

    pub const fn pool_epoch(&self) -> PoolEpoch {
        self.pool_epoch
    }

    pub const fn serial(&self) -> AllocationSerial {
        self.serial
    }

    pub const fn region_id(&self) -> RegionId {
        self.allocation.region_id()
    }

    pub const fn offset(&self) -> u64 {
        self.allocation.offset()
    }

    pub const fn capacity(&self) -> u64 {
        self.allocation.capacity()
    }
}

/// One Global segment's physical allocator and live reservations.
#[derive(Debug)]
pub struct GlobalSegmentAllocator {
    state: SegmentAllocatorState,
    slots: Box<dyn SegmentAllocator>,
    pool_epoch: PoolEpoch,
    last_serial: AllocationSerial,
    reservations: HashMap<SlotIndex, AllocationSerial>,
}

impl GlobalSegmentAllocator {
    pub fn new(slots: impl SegmentAllocator + 'static, pool_epoch: PoolEpoch) -> Self {
        Self {
            state: SegmentAllocatorState::Active,
            slots: Box::new(slots),
            pool_epoch,
            last_serial: AllocationSerial::UNISSUED,
            reservations: HashMap::new(),
        }
    }

    fn reserve(
        &mut self,
        segment_ref: SegmentRef,
        size: u64,
    ) -> Result<GlobalReservation, AllocatorError> {
        if matches!(self.state, SegmentAllocatorState::Retired) {
            return Err(AllocatorError::InvalidSegment);
        }
        let serial = self
            .last_serial
            .checked_next()
            .ok_or(AllocatorError::SerialExhausted)?;
        let allocation = self.slots.allocate(size)?;
        self.last_serial = serial;
        // Warn on the transition so later placement attempts cannot repeat it.
        if serial.get() == u64::MAX {
            warn!(
                ?segment_ref,
                pool_epoch = self.pool_epoch.get(),
                "Global allocation serials exhausted for this segment epoch"
            );
        }
        self.reservations.insert(allocation.slot_index(), serial);
        Ok(GlobalReservation {
            segment_ref,
            pool_epoch: self.pool_epoch,
            serial,
            allocation,
        })
    }

    fn release_reservation(
        &mut self,
        reservation: &GlobalReservation,
    ) -> Result<(), AllocatorError> {
        if self.pool_epoch != reservation.pool_epoch {
            return Err(AllocatorError::StaleReference);
        }

        let index = reservation.allocation.slot_index();
        let Entry::Occupied(entry) = self.reservations.entry(index) else {
            return Err(AllocatorError::StaleReference);
        };
        if *entry.get() != reservation.serial {
            return Err(AllocatorError::StaleReference);
        }

        self.slots.release(index)?;
        entry.remove();
        Ok(())
    }

    fn capacity_snapshot(&self) -> CapacitySnapshot {
        self.slots.capacity_snapshot()
    }
}

/// Manager-owned physical allocation over global segments.
#[derive(Debug)]
pub struct GlobalAllocator {
    segments: RwLock<SegmentRegistry>,
}

#[derive(Debug, Default)]
struct SegmentRegistry {
    active: HashMap<SegmentRef, Arc<Mutex<GlobalSegmentAllocator>>>,
    retired_epochs: HashMap<SegmentRef, PoolEpoch>,
}

impl GlobalAllocator {
    pub fn new() -> Self {
        Self {
            segments: RwLock::new(SegmentRegistry::default()),
        }
    }

    /// Registers a segment. A previously retired segment must use a newer epoch.
    #[instrument(
        level = "debug",
        skip(self, allocator),
        fields(
            peer_id = segment_ref.peer_id().get(),
            segment_id = segment_ref.segment_id().get()
        ),
        err(level = "debug")
    )]
    pub fn register_segment(
        &self,
        segment_ref: SegmentRef,
        allocator: GlobalSegmentAllocator,
    ) -> Result<(), AllocatorError> {
        let mut segments = self.segments.write().unwrap();
        if segments.active.contains_key(&segment_ref) {
            return Err(AllocatorError::InvalidSegment);
        }
        if segments
            .retired_epochs
            .get(&segment_ref)
            .is_some_and(|epoch| allocator.pool_epoch <= *epoch)
        {
            return Err(AllocatorError::StaleReference);
        }
        segments
            .active
            .insert(segment_ref, Arc::new(Mutex::new(allocator)));
        segments.retired_epochs.remove(&segment_ref);
        drop(segments);
        info!(
            peer_id = segment_ref.peer_id().get(),
            segment_id = segment_ref.segment_id().get(),
            "global segment registered"
        );
        Ok(())
    }

    /// Removes a segment after all reservations are freed.
    /// A busy segment stays registered and may continue serving operations.
    #[instrument(
        level = "debug",
        skip(self),
        fields(
            peer_id = segment_ref.peer_id().get(),
            segment_id = segment_ref.segment_id().get()
        ),
        err(level = "debug")
    )]
    pub fn unregister_segment(&self, segment_ref: SegmentRef) -> Result<(), AllocatorError> {
        let mut segments = self.segments.write().unwrap();
        let Entry::Occupied(entry) = segments.active.entry(segment_ref) else {
            return Err(AllocatorError::InvalidSegment);
        };
        let retired_epoch = {
            let mut allocator = entry.get().lock().unwrap();
            if !allocator.reservations.is_empty() || allocator.slots.allocated_slots() != 0 {
                return Err(AllocatorError::SegmentBusy);
            }
            // An allocation that already found this entry will see it retired.
            allocator.state = SegmentAllocatorState::Retired;
            allocator.pool_epoch
        };
        entry.remove();
        // A descriptor can outlive the reservation and the allocator.
        segments.retired_epochs.insert(segment_ref, retired_epoch);
        drop(segments);
        info!(
            peer_id = segment_ref.peer_id().get(),
            segment_id = segment_ref.segment_id().get(),
            "global segment unregistered"
        );
        Ok(())
    }

    /// Discards a permanently retired peer's epoch history.
    /// Call after unregistering its segments, once the catalog guarantees
    /// that the peer ID will never be used for another registration.
    pub fn forget_retired_peer(&self, peer_id: PeerId) {
        self.segments
            .write()
            .unwrap()
            .retired_epochs
            .retain(|segment_ref, _| segment_ref.peer_id() != peer_id);
    }

    /// Reserves a range and issues its identity under the segment lock.
    #[instrument(
        level = "debug",
        skip_all,
        fields(
            peer_id = segment_ref.peer_id().get(),
            segment_id = segment_ref.segment_id().get(),
            requested_bytes = size
        ),
        err(level = "debug")
    )]
    pub fn reserve(
        &self,
        segment_ref: SegmentRef,
        size: u64,
    ) -> Result<GlobalReservation, AllocatorError> {
        let reservation = self
            .segment_allocator(segment_ref)?
            .lock()
            .unwrap()
            .reserve(segment_ref, size)?;
        trace!(
            peer_id = segment_ref.peer_id().get(),
            segment_id = segment_ref.segment_id().get(),
            pool_epoch = reservation.pool_epoch().get(),
            serial = reservation.serial().get(),
            offset = reservation.offset(),
            capacity = reservation.capacity(),
            "global slot allocated"
        );
        Ok(reservation)
    }

    /// Consumes the exact reservation. An error returns the handle alongside
    /// the cause. A handle rejected as stale cannot be used again.
    #[instrument(
        level = "debug",
        skip_all,
        fields(
            peer_id = reservation.segment_ref().peer_id().get(),
            segment_id = reservation.segment_ref().segment_id().get(),
            pool_epoch = reservation.pool_epoch().get(),
            serial = reservation.serial().get()
        )
    )]
    pub fn release_reservation(
        &self,
        reservation: GlobalReservation,
    ) -> Result<(), (AllocatorError, GlobalReservation)> {
        let result = self
            .segment_allocator(reservation.segment_ref)
            .and_then(|allocator| allocator.lock().unwrap().release_reservation(&reservation));
        if let Err(error) = result {
            return Err((error, reservation));
        }
        trace!(
            peer_id = reservation.segment_ref().peer_id().get(),
            segment_id = reservation.segment_ref().segment_id().get(),
            pool_epoch = reservation.pool_epoch().get(),
            serial = reservation.serial().get(),
            offset = reservation.offset(),
            capacity = reservation.capacity(),
            "global slot released"
        );
        Ok(())
    }

    #[instrument(level = "debug", skip(self), fields(
        peer_id = segment_ref.peer_id().get(),
        segment_id = segment_ref.segment_id().get()
    ), err(level = "debug"))]
    pub fn capacity_snapshot(
        &self,
        segment_ref: SegmentRef,
    ) -> Result<CapacitySnapshot, AllocatorError> {
        Ok(self
            .segment_allocator(segment_ref)?
            .lock()
            .unwrap()
            .capacity_snapshot())
    }

    fn segment_allocator(
        &self,
        segment_ref: SegmentRef,
    ) -> Result<Arc<Mutex<GlobalSegmentAllocator>>, AllocatorError> {
        self.segments
            .read()
            .unwrap()
            .active
            .get(&segment_ref)
            .cloned()
            .ok_or(AllocatorError::InvalidSegment)
    }
}

impl Default for GlobalAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// One Local segment's allocator.
#[derive(Debug)]
pub struct LocalSegmentAllocator {
    segment_id: SegmentId,
    slots: Box<dyn SegmentAllocator>,
}

impl LocalSegmentAllocator {
    /// Wraps the allocator of the Local segment `segment_id`. The segment's
    /// region is the allocator's own.
    pub fn new(segment_id: SegmentId, slots: impl SegmentAllocator + 'static) -> Self {
        Self {
            segment_id,
            slots: Box::new(slots),
        }
    }

    pub const fn segment_id(&self) -> SegmentId {
        self.segment_id
    }

    pub fn region_id(&self) -> RegionId {
        self.slots.region_id()
    }

    /// Reports whether `slot` is currently allocated.
    pub fn is_allocated(&self, slot: SlotIndex) -> Result<bool, AllocatorError> {
        self.slots.is_allocated(slot)
    }

    /// Allocates at least `size` bytes in this segment.
    #[instrument(
        level = "debug",
        skip(self),
        fields(segment_id = self.segment_id.get(), requested_bytes = size),
        err(level = "debug")
    )]
    pub fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
        let allocation = self.slots.allocate(size)?;
        debug_assert_eq!(
            allocation.region_id(),
            self.slots.region_id(),
            "a SegmentAllocator returned an allocation of another region"
        );
        Ok(allocation)
    }

    /// Returns `slot` to this segment.
    #[instrument(
        level = "debug",
        skip(self),
        fields(segment_id = self.segment_id.get(), slot_index = slot.get()),
        err
    )]
    pub fn release(&mut self, slot: SlotIndex) -> Result<(), AllocatorError> {
        self.slots.release(slot)
    }

    /// Returns this segment's current capacity snapshot.
    pub fn capacity_snapshot(&self) -> CapacitySnapshot {
        self.slots.capacity_snapshot()
    }
}

/// Allocation for NSClient's Local segments and staging.
///
/// The set of Local segments is fixed at construction. Each segment, and
/// staging, has its own lock, held for one call at a time.
#[derive(Debug)]
pub struct LocalAllocator {
    segments: HashMap<SegmentId, Mutex<LocalSegmentAllocator>>,
    segments_by_region: HashMap<RegionId, SegmentId>,
    /// The keys of `segments`, in ascending order.
    segment_ids: Vec<SegmentId>,
    staging: Mutex<Box<dyn SegmentAllocator>>,
}

impl LocalAllocator {
    /// Builds the allocator of a node with staging and no Local segments,
    /// such as one that only reads from others.
    pub fn staging_only(staging: impl SegmentAllocator + 'static) -> Self {
        Self::new(Vec::new(), staging).expect("no Local segment can conflict")
    }

    /// Builds the allocator over `local_segments` and `staging`.
    ///
    /// An empty list is valid: a node that only reads from others has no
    /// Local segments. Returns `AllocatorError::DuplicateLocalSegment` for a
    /// segment ID given twice, and `AllocatorError::LocalRegionConflict` for
    /// a region used by two segments or by a segment and staging.
    pub fn new(
        local_segments: Vec<LocalSegmentAllocator>,
        staging: impl SegmentAllocator + 'static,
    ) -> Result<Self, AllocatorError> {
        let mut segments = HashMap::new();
        let mut segments_by_region = HashMap::new();
        for segment in local_segments {
            let (segment_id, region_id) = (segment.segment_id, segment.region_id());
            if region_id == staging.region_id()
                || segments_by_region.insert(region_id, segment_id).is_some()
            {
                return Err(AllocatorError::LocalRegionConflict(region_id));
            }
            if segments.insert(segment_id, Mutex::new(segment)).is_some() {
                return Err(AllocatorError::DuplicateLocalSegment(segment_id));
            }
        }
        let mut segment_ids = segments.keys().copied().collect::<Vec<_>>();
        segment_ids.sort_unstable_by_key(|id| id.get());
        Ok(Self {
            segments,
            segments_by_region,
            segment_ids,
            staging: Mutex::new(Box::new(staging)),
        })
    }

    #[instrument(
        level = "debug",
        skip(self),
        fields(requested_bytes = size),
        err(level = "debug")
    )]
    pub fn allocate_staging(&self, size: u64) -> Result<SlotAllocation, AllocatorError> {
        self.staging.lock().unwrap().allocate(size)
    }

    #[instrument(
        level = "debug",
        skip(self, allocation),
        fields(
            region_id = allocation.region_id().get(),
            slot_index = allocation.slot_index().get()
        ),
        err
    )]
    pub fn release_staging(&self, allocation: SlotAllocation) -> Result<(), AllocatorError> {
        let mut staging = self.staging.lock().unwrap();
        if allocation.region_id() != staging.region_id() {
            return Err(AllocatorError::InvalidSlot);
        }
        staging.release(allocation.slot_index())
    }

    /// Allocates at least `size` bytes in Local segment `segment`, never in
    /// another one.
    pub fn allocate_local(
        &self,
        segment: SegmentId,
        size: u64,
    ) -> Result<SlotAllocation, AllocatorError> {
        self.segment(segment)?.lock().unwrap().allocate(size)
    }

    /// Returns a Local allocation to the segment that owns its region.
    /// Returns `AllocatorError::InvalidSlot` when no Local segment owns it;
    /// the allocation is then lost.
    pub fn release_local(&self, allocation: SlotAllocation) -> Result<(), AllocatorError> {
        let segment = self
            .segments_by_region
            .get(&allocation.region_id())
            .ok_or(AllocatorError::InvalidSlot)?;
        self.segment(*segment)?
            .lock()
            .unwrap()
            .release(allocation.slot_index())
    }

    /// The staging arena's slots per size class: total, free and allocated.
    pub fn staging_capacity_snapshot(&self) -> CapacitySnapshot {
        self.staging.lock().unwrap().capacity_snapshot()
    }

    /// Returns the capacity of the largest free staging slot, or `None` when
    /// no staging slot is free.
    pub fn largest_free_staging_extent(&self) -> Option<u64> {
        self.staging.lock().unwrap().largest_allocatable_extent()
    }

    #[instrument(
        level = "debug",
        skip(self),
        fields(segment_id = segment.get()),
        err(level = "debug")
    )]
    pub fn local_capacity_snapshot(
        &self,
        segment: SegmentId,
    ) -> Result<CapacitySnapshot, AllocatorError> {
        Ok(self.segment(segment)?.lock().unwrap().capacity_snapshot())
    }

    /// Returns the Local segments' IDs, in ascending order.
    pub fn local_segment_ids(&self) -> impl Iterator<Item = SegmentId> + '_ {
        self.segment_ids.iter().copied()
    }

    fn segment(&self, segment: SegmentId) -> Result<&Mutex<LocalSegmentAllocator>, AllocatorError> {
        self.segments
            .get(&segment)
            .ok_or(AllocatorError::UnknownLocalSegment(segment))
    }
}

#[cfg(test)]
mod serial_tests {
    use super::*;
    use nixl_store_types::internal::AllocationAuthority;

    #[test]
    fn exhausted_serials_never_wrap_or_reserve_free_capacity() {
        let layout = BuddyLayout::try_new(64, 64, 64).unwrap();
        let arena = BuddyArena::try_new(RegionId::new(1), SlotIndex::new(0), layout).unwrap();
        let segment = SegmentRef::new(
            PeerId::new(1),
            SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
        );
        let mut allocator = GlobalSegmentAllocator::new(arena, PoolEpoch::INITIAL);
        allocator.last_serial = AllocationSerial::new(u64::MAX - 1);

        let last = allocator.reserve(segment, 64).unwrap();
        assert_eq!(last.serial().get(), u64::MAX);
        allocator.release_reservation(&last).unwrap();
        assert!(matches!(
            allocator.reserve(segment, 64),
            Err(AllocatorError::SerialExhausted)
        ));
        assert_eq!(allocator.capacity_snapshot().allocated_slots(), 0);
        assert!(allocator.reservations.is_empty());
    }

    #[test]
    fn permanent_peer_retirement_discards_only_that_peers_epochs() {
        let allocator = GlobalAllocator::new();
        let retired_peer = PeerId::new(1);
        let reusable_peer = PeerId::new(2);
        let new_allocator = || {
            let layout = BuddyLayout::try_new(64, 64, 64).unwrap();
            let arena = BuddyArena::try_new(RegionId::new(1), SlotIndex::new(0), layout).unwrap();
            GlobalSegmentAllocator::new(arena, PoolEpoch::INITIAL)
        };
        let segment = |peer, id| {
            SegmentRef::new(
                peer,
                SegmentId::try_new(id, AllocationAuthority::Manager).unwrap(),
            )
        };
        let reusable_segment = segment(reusable_peer, 1);
        for segment_ref in [
            segment(retired_peer, 1),
            segment(retired_peer, 2),
            reusable_segment,
        ] {
            allocator
                .register_segment(segment_ref, new_allocator())
                .unwrap();
            allocator.unregister_segment(segment_ref).unwrap();
        }

        allocator.forget_retired_peer(retired_peer);

        let epochs = &allocator.segments.read().unwrap().retired_epochs;
        assert_eq!(
            epochs,
            &HashMap::from([(reusable_segment, PoolEpoch::INITIAL)])
        );
    }
}

#[cfg(test)]
mod arena_tests {
    use super::*;

    #[test]
    fn allocated_slots_matches_the_snapshot_across_allocations_and_releases() {
        fn check(mut arena: impl SegmentAllocator) {
            let assert_count = |arena: &dyn SegmentAllocator, expected| {
                assert_eq!(arena.allocated_slots(), expected);
                assert_eq!(
                    arena.allocated_slots(),
                    arena.capacity_snapshot().allocated_slots()
                );
            };

            assert_count(&arena, 0);
            let whole = arena.allocate(256).unwrap();
            assert_count(&arena, 1);
            arena.release(whole.slot_index()).unwrap();
            assert_count(&arena, 0);

            // The small allocations split the buddy root across multiple levels.
            let small = arena.allocate(64).unwrap();
            let sibling = arena.allocate(64).unwrap();
            assert_count(&arena, 2);
            let half = arena.allocate(128).unwrap();
            assert_count(&arena, 3);
            for (allocation, remaining) in [(sibling, 2), (half, 1), (small, 0)] {
                arena.release(allocation.slot_index()).unwrap();
                assert_count(&arena, remaining);
            }

            // In the buddy arena the released blocks have merged back into a root.
            let whole = arena.allocate(256).unwrap();
            assert_count(&arena, 1);
            arena.release(whole.slot_index()).unwrap();
            assert_count(&arena, 0);
        }

        let region = RegionId::new(1);
        let class = |id, index, count, size, offset| {
            let layout =
                SlotClassLayout::try_new(SlotIndex::new(index), count, size, offset, size, 512)
                    .unwrap();
            SlotClass::new(SizeClassId::new(id), layout)
        };
        let classes = vec![
            class(1, 0, 2, 64, 0),
            class(2, 2, 1, 128, 128),
            class(3, 3, 1, 256, 256),
        ];
        check(SlotArena::try_new(region, classes).unwrap());

        let layout = BuddyLayout::try_new(256, 64, 256).unwrap();
        check(BuddyArena::try_new(region, SlotIndex::new(0), layout).unwrap());
    }
}
