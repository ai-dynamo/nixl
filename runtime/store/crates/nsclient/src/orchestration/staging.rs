// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Staging buffers and the FIFO queue of operations waiting for one.
//!
//! An operation that needs staging when none is free waits in the queue
//! instead of failing. Allocation, queuing, release and waking all happen
//! under the pool's one lock, so a release can never slip between a failed
//! allocation and the waiter joining the queue.
//!
//! A released slot goes back to the allocator, where it can merge with free
//! neighbours. The pool then reserves a buffer for every queued waiter that
//! fits, in queue order, and each takes its buffer when woken. So a free slot
//! never has a fitting waiter, and a wake-up never races with other callers
//! for its slot.
//!
//! Because smaller waiters (and new smaller requests when a small block is
//! free) are served without waiting for larger ones ahead of them, a steady
//! stream of small requests can starve a large waiter until its staging-wait
//! deadline expires.
//!
//! The pool never sends anything. A release returns the operations to wake,
//! and the step that released tells their shards.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use nixl_store_allocator::{AllocatorError, CapacitySnapshot, LocalAllocator, SlotAllocation};
use nixl_store_types::internal::{IpcBufferRef, PoolEpoch};
use thiserror::Error;
use tracing::{debug, warn};

use super::{OperationRef, lock};
use crate::NsClientRuntime;

/// Why staging can never be granted for a request.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum StagingError {
    /// The value is larger than the largest staging slot, so waiting is pointless.
    #[error("the value is larger than any staging slot")]
    ValueTooLarge,
    /// The requested length is zero.
    #[error("the requested length is zero")]
    EmptyValue,
    /// The allocator failed for a reason that waiting cannot fix.
    #[error("the staging allocator failed")]
    Allocator,
}

/// One live staging allocation.
///
/// The buffer has no copy and no clone: whoever holds it owns it, and must hand
/// it back with [`StagingPool::release`] or [`StagingPool::quarantine`].
#[derive(Debug)]
pub struct StagingBuffer {
    allocation: SlotAllocation,
    range: IpcBufferRef,
}

impl StagingBuffer {
    /// Returns the part of the staging slot that holds the value.
    pub const fn range(&self) -> IpcBufferRef {
        self.range
    }
}

/// One operation waiting for staging.
#[derive(Debug)]
struct Waiter {
    operation: OperationRef,
    length: u64,
    /// The slot reserved for this waiter, once a release has woken it.
    granted: Option<StagingBuffer>,
}

/// The number of waiters the queue has room for before it grows.
const INITIAL_WAITER_CAPACITY: usize = 64;

#[derive(Debug)]
struct Inner {
    waiters: VecDeque<Waiter>,
    quarantined: Vec<StagingBuffer>,
}

/// The staging slots of this NSClient and the queue of operations waiting for them.
#[derive(Debug)]
pub struct StagingPool {
    allocator: Arc<LocalAllocator>,
    pool_epoch: PoolEpoch,
    maximum_length: u64,
    inner: Mutex<Inner>,
}

impl StagingPool {
    /// Creates a pool over the staging slots of `allocator`, which live in a
    /// region registered at `pool_epoch`.
    ///
    /// `maximum_length` must be the capacity of the largest staging slot.
    pub fn new(allocator: Arc<LocalAllocator>, pool_epoch: PoolEpoch, maximum_length: u64) -> Self {
        Self {
            allocator,
            pool_epoch,
            maximum_length,
            inner: Mutex::new(Inner {
                waiters: VecDeque::with_capacity(INITIAL_WAITER_CAPACITY),
                quarantined: Vec::new(),
            }),
        }
    }

    /// Creates the pool over the staging region of `core`.
    ///
    /// Use this once at startup. It shares the core's allocator, so no other
    /// part of the client may hand out staging slots. The largest value that
    /// can be staged is the largest configured staging slot.
    pub fn for_core(core: &NsClientRuntime) -> Self {
        Self::new(
            Arc::clone(core.allocator()),
            core.staging().pool_epoch(),
            core.config().staging_layout().max_slot_size(),
        )
    }

    /// Gives `operation` a staging buffer of `length` bytes, or queues it.
    ///
    /// Use this once per operation. Free slots have no fitting waiter, so a
    /// request that finds one may take it. Returns an error when `length` is
    /// zero or larger than any staging slot; otherwise returns the buffer or
    /// `None` after queueing.
    pub fn acquire(
        &self,
        operation: OperationRef,
        length: u64,
    ) -> Result<Option<StagingBuffer>, StagingError> {
        let mut inner = lock(&self.inner);
        if let Some(allocation) = self.allocate(length)? {
            return Ok(Some(self.buffer(allocation, length)));
        }
        inner.waiters.push_back(Waiter {
            operation,
            length,
            granted: None,
        });
        Ok(None)
    }

    /// Takes the slot granted to a woken waiter.
    ///
    /// Use this when the waiter's shard receives its wake-up. Returns the
    /// buffer, or `None` when `operation` has no granted slot.
    pub fn retry(&self, operation: OperationRef) -> Option<StagingBuffer> {
        let mut inner = lock(&self.inner);
        let position = inner
            .waiters
            .iter()
            .position(|waiter| waiter.operation == operation);
        let granted = position.and_then(|index| {
            let buffer = inner.waiters[index].granted.take()?;
            inner.waiters.remove(index);
            Some(buffer)
        });
        drop(inner);
        if granted.is_none() {
            warn!(
                ipc_session = operation.session_id().get(),
                operation = operation.operation_id().get(),
                "woken for staging but nothing was granted"
            );
        }
        granted
    }

    /// Returns a buffer nothing can still access, and says whom to wake.
    ///
    /// The freed space goes to the queued operations that now fit, which are
    /// the result. The caller must send each of them a wake-up.
    pub fn release(&self, buffer: StagingBuffer) -> Vec<OperationRef> {
        self.hand_over(&mut lock(&self.inner), buffer)
    }

    /// Removes `operation` from the queue and says whom to wake instead.
    ///
    /// Use this when a waiter ends its wait, or when its wake-up arrives and it
    /// no longer waits. A slot granted to the waiter goes to the waiters that
    /// now fit, which the caller must wake.
    pub fn cancel(&self, operation: OperationRef) -> Vec<OperationRef> {
        let mut inner = lock(&self.inner);
        let granted = inner
            .waiters
            .iter()
            .position(|waiter| waiter.operation == operation)
            .and_then(|index| inner.waiters.remove(index)?.granted);
        granted.map_or_else(Vec::new, |buffer| self.hand_over(&mut inner, buffer))
    }

    /// Withdraws a buffer that a transfer might still access.
    ///
    /// The slot stays allocated for the life of the process, because nothing
    /// proves it is safe to reuse. The operation that quarantines a buffer
    /// logs why, at WARN.
    pub fn quarantine(&self, buffer: StagingBuffer) {
        debug!(range = ?buffer.range, "staging buffer quarantined");
        lock(&self.inner).quarantined.push(buffer);
    }

    /// Returns the largest value that can ever be staged.
    ///
    /// A value above this never waits for staging.
    pub const fn maximum_length(&self) -> u64 {
        self.maximum_length
    }

    /// Returns the staging slots per size class: total, free and allocated.
    /// A held or quarantined slot is not free.
    pub fn capacity(&self) -> CapacitySnapshot {
        self.allocator.staging_capacity_snapshot()
    }

    /// Returns the number of quarantined buffers.
    pub fn quarantined(&self) -> usize {
        lock(&self.inner).quarantined.len()
    }

    /// Returns the number of operations waiting for staging.
    pub fn waiting(&self) -> usize {
        lock(&self.inner).waiters.len()
    }

    /// Allocates a slot, or returns `None` when none that fits is free.
    fn allocate(&self, length: u64) -> Result<Option<SlotAllocation>, StagingError> {
        match self.allocator.allocate_staging(length) {
            Ok(allocation) => Ok(Some(allocation)),
            Err(AllocatorError::InsufficientCapacity) => Ok(None),
            Err(AllocatorError::ValueTooLarge) => Err(StagingError::ValueTooLarge),
            Err(AllocatorError::InvalidSize) => Err(StagingError::EmptyValue),
            Err(_) => Err(StagingError::Allocator),
        }
    }

    /// Wraps an allocation made for a value of `length` bytes.
    fn buffer(&self, allocation: SlotAllocation, length: u64) -> StagingBuffer {
        let range = IpcBufferRef::new(
            allocation.region_id(),
            allocation.offset(),
            length,
            self.pool_epoch,
        );
        StagingBuffer { allocation, range }
    }

    /// Frees the slot of `buffer` and reserves a buffer for every waiter
    /// without one that now fits, in queue order. Returns those waiters.
    fn hand_over(&self, inner: &mut Inner, buffer: StagingBuffer) -> Vec<OperationRef> {
        self.release_allocation(buffer.allocation);
        if inner.waiters.is_empty() {
            return Vec::new();
        }
        let Some(mut largest_free) = self.allocator.largest_free_staging_extent() else {
            return Vec::new();
        };
        let mut woken = Vec::new();
        for waiter in inner.waiters.iter_mut() {
            if waiter.granted.is_some() || waiter.length > largest_free {
                continue;
            }
            if let Ok(allocation) = self.allocator.allocate_staging(waiter.length) {
                waiter.granted = Some(self.buffer(allocation, waiter.length));
                woken.push(waiter.operation);
            }
            match self.allocator.largest_free_staging_extent() {
                Some(extent) => largest_free = extent,
                None => break,
            }
        }
        woken
    }

    /// Frees a slot in the allocator.
    fn release_allocation(&self, allocation: SlotAllocation) {
        if let Err(error) = self.allocator.release_staging(allocation) {
            warn!(%error, "staging slot release failed; the slot is lost");
        }
    }
}

#[cfg(test)]
mod tests {
    use nixl_store_allocator::{BuddyArena, BuddyLayout, SlotArena, SlotClass, SlotClassLayout};
    use nixl_store_types::internal::{
        IpcOperationId, IpcSessionId, RegionId, SizeClassId, SlotIndex,
    };

    use super::*;

    fn operation(id: u64) -> OperationRef {
        OperationRef::new(IpcSessionId::new(1), IpcOperationId::new(id))
    }

    /// A pool with `small` slots of 64 bytes and `large` slots of 256 bytes.
    fn pool(small: u64, large: u64) -> StagingPool {
        let region = RegionId::new(1);
        let length = 1 << 20;
        let class = |id, first, count, capacity, offset| {
            SlotClass::new(
                SizeClassId::new(id),
                SlotClassLayout::try_new(
                    SlotIndex::new(first),
                    count,
                    capacity,
                    offset,
                    capacity,
                    length,
                )
                .unwrap(),
            )
        };
        let mut classes = Vec::new();
        if small > 0 {
            classes.push(class(1, 0, small, 64, 0));
        }
        if large > 0 {
            classes.push(class(2, small, large, 256, 4096));
        }
        let arena = SlotArena::try_new(region, classes).unwrap();
        let maximum = if large > 0 { 256 } else { 64 };
        StagingPool::new(
            Arc::new(LocalAllocator::staging_only(arena)),
            PoolEpoch::INITIAL,
            maximum,
        )
    }

    /// Returns a full one-slot pool with the requested waiters queued.
    fn queued(waiters: impl IntoIterator<Item = u64>) -> (StagingPool, StagingBuffer) {
        let pool = pool(1, 0);
        let held = pool.acquire(operation(1), 10).unwrap().unwrap();
        for id in waiters {
            assert!(pool.acquire(operation(id), 10).unwrap().is_none());
        }
        (pool, held)
    }

    #[test]
    fn allocation_validates_size_and_returns_the_requested_range() {
        let grants = pool(1, 0);
        assert_eq!(grants.maximum_length(), 64);
        let buffer = grants.acquire(operation(1), 40).unwrap().unwrap();
        assert_eq!(buffer.range().length(), 40);
        assert_eq!(buffer.range().region_id(), RegionId::new(1));
        assert_eq!(buffer.range().pool_epoch(), PoolEpoch::INITIAL);

        let invalid = pool(1, 0);
        assert_eq!(
            invalid.acquire(operation(1), 65).unwrap_err(),
            StagingError::ValueTooLarge
        );
        assert_eq!(
            invalid.acquire(operation(1), 0).unwrap_err(),
            StagingError::EmptyValue
        );
        assert_eq!(invalid.waiting(), 0);

        let quarantined = pool(1, 0);
        let buffer = quarantined.acquire(operation(1), 10).unwrap().unwrap();
        quarantined.quarantine(buffer);
        assert_eq!(quarantined.quarantined(), 1);
        assert!(quarantined.acquire(operation(2), 10).unwrap().is_none());
        // A quarantined slot is not free.
        assert_eq!(quarantined.capacity().free_slots(), 0);
    }

    #[test]
    fn capacity_counts_held_and_released_slots() {
        let staging = pool(2, 1);
        assert_eq!(staging.capacity().free_slots(), 3);
        let held = staging.acquire(operation(1), 10).unwrap().unwrap();
        assert_eq!(staging.capacity().free_slots(), 2);
        staging.release(held);
        assert_eq!(staging.capacity().free_slots(), 3);
    }

    #[test]
    fn release_wakes_the_first_fitting_waiter() {
        let (fifo, held) = queued(2..=3);

        assert_eq!(fifo.release(held), [operation(2)]);
        assert!(fifo.retry(operation(2)).is_some());
        assert_eq!(fifo.waiting(), 1);

        let pool = pool(1, 1);
        let small = pool.acquire(operation(1), 10).unwrap().unwrap();
        let large = pool.acquire(operation(2), 200).unwrap().unwrap();
        // The large waiter queues first, the small one second.
        pool.acquire(operation(3), 200).unwrap();
        pool.acquire(operation(4), 10).unwrap();

        // A freed small slot skips the large waiter.
        assert_eq!(pool.release(small), [operation(4)]);
        assert_eq!(pool.release(large), [operation(3)]);
    }

    #[test]
    fn waiters_keep_order_through_retry_and_cancellation() {
        let (pool, held) = queued(2..=3);

        // Nothing is granted yet, so a retry finds nothing.
        assert!(pool.retry(operation(2)).is_none());
        assert_eq!(pool.release(held), [operation(2)]);

        let (pool, held) = queued([2]);
        assert_eq!(pool.release(held), [operation(2)]);

        // The slot is granted to the woken waiter, so a newcomer queues.
        assert!(pool.acquire(operation(3), 10).unwrap().is_none());
        assert!(pool.retry(operation(2)).is_some());

        let (pool, held) = queued(2..=3);
        assert_eq!(pool.release(held), [operation(2)]);

        assert_eq!(pool.cancel(operation(2)), [operation(3)]);
        assert!(pool.retry(operation(3)).is_some());

        let (pool, _held) = queued(2..=3);

        assert!(pool.cancel(operation(2)).is_empty());
        assert!(pool.cancel(operation(2)).is_empty());
        assert_eq!(pool.waiting(), 1);
        assert!(pool.retry(operation(2)).is_none());
    }

    #[test]
    fn a_woken_waiter_gets_the_slot_it_was_woken_for() {
        let pool = pool(1, 1);
        let small = pool.acquire(operation(1), 10).unwrap().unwrap();
        let large = pool.acquire(operation(2), 200).unwrap().unwrap();
        pool.acquire(operation(3), 10).unwrap();
        pool.acquire(operation(4), 200).unwrap();

        // The small waiter is first and fits the large slot, so it gets that one.
        assert_eq!(pool.release(large), [operation(3)]);
        // No waiter fits the small slot, which becomes free.
        assert!(pool.release(small).is_empty());
        let granted = pool.retry(operation(3)).unwrap();
        // The large waiter is not left without a wake-up.
        assert_eq!(pool.release(granted), [operation(4)]);
        assert!(pool.retry(operation(4)).is_some());
    }

    #[test]
    fn a_newcomer_takes_spare_slots_beside_a_woken_waiter() {
        let pool = pool(2, 0);
        let first = pool.acquire(operation(1), 10).unwrap().unwrap();
        let second = pool.acquire(operation(2), 10).unwrap().unwrap();
        pool.acquire(operation(3), 10).unwrap();

        assert_eq!(pool.release(first), [operation(3)]);
        assert!(pool.release(second).is_empty());
        assert!(pool.acquire(operation(4), 10).unwrap().is_some());
        assert!(pool.retry(operation(3)).is_some());
    }

    #[test]
    fn a_cancelled_grant_frees_the_slot_when_no_waiter_fits() {
        let (pool, held) = queued([2]);
        assert_eq!(pool.release(held), [operation(2)]);
        assert!(pool.cancel(operation(2)).is_empty());
        assert_eq!(pool.waiting(), 0);
        assert!(pool.acquire(operation(3), 10).unwrap().is_some());
    }

    /// A pool of buddy buffers of `min` to `max` bytes over `length` bytes.
    fn buddy_pool(length: u64, min: u64, max: u64) -> StagingPool {
        let layout = BuddyLayout::try_new(length, min, max).unwrap();
        let arena = BuddyArena::try_new(RegionId::new(1), SlotIndex::new(0), layout).unwrap();
        StagingPool::new(
            Arc::new(LocalAllocator::staging_only(arena)),
            PoolEpoch::INITIAL,
            max,
        )
    }

    #[test]
    fn a_release_that_merges_free_buffers_wakes_the_waiter_that_now_fits() {
        // One 128-byte root split into two 64-byte buffers.
        let pool = buddy_pool(128, 64, 128);
        let first = pool.acquire(operation(1), 10).unwrap().unwrap();
        let second = pool.acquire(operation(2), 10).unwrap().unwrap();
        assert!(pool.acquire(operation(3), 100).unwrap().is_none());

        // Neither half fits the waiter, but the merged root does.
        assert!(pool.release(first).is_empty());
        assert_eq!(pool.release(second), [operation(3)]);
        let granted = pool.retry(operation(3)).unwrap();
        assert_eq!(granted.range().length(), 100);
        assert_eq!(pool.waiting(), 0);
    }

    #[test]
    fn coalesced_extent_handoff_wakes_both_fitting_waiters() {
        use nixl_store_allocator::SegmentAllocator;

        const KIB: u64 = 1024;
        const MAX_EXTENT: u64 = 128 * KIB;

        // The fixed layout models a 32 KiB block at a 48 KiB offset.
        // After its release a buddy arena splits and merges the whole extent.
        #[derive(Debug)]
        struct CoalescingArena {
            slots: Box<dyn SegmentAllocator>,
            coalesced: Option<Box<dyn SegmentAllocator>>,
        }

        impl SegmentAllocator for CoalescingArena {
            fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
                if size > MAX_EXTENT {
                    return Err(AllocatorError::ValueTooLarge);
                }
                match self.slots.allocate(size) {
                    // The fixed layout only models the fragmented state.
                    Err(AllocatorError::ValueTooLarge) if self.coalesced.is_some() => {
                        Err(AllocatorError::InsufficientCapacity)
                    }
                    result => result,
                }
            }

            fn release(&mut self, slot: SlotIndex) -> Result<(), AllocatorError> {
                self.slots.release(slot)?;
                if let Some(coalesced) = self.coalesced.take() {
                    self.slots = coalesced;
                }
                Ok(())
            }

            fn region_id(&self) -> RegionId {
                self.slots.region_id()
            }

            fn is_allocated(&self, slot: SlotIndex) -> Result<bool, AllocatorError> {
                self.slots.is_allocated(slot)
            }

            fn capacity_snapshot(&self) -> CapacitySnapshot {
                self.slots.capacity_snapshot()
            }

            fn largest_allocatable_extent(&self) -> Option<u64> {
                self.slots.largest_allocatable_extent()
            }
        }

        let class = |id, index, count, size, offset| {
            let layout = SlotClassLayout::try_new(
                SlotIndex::new(index),
                count,
                size * KIB,
                offset * KIB,
                size * KIB,
                MAX_EXTENT,
            )
            .unwrap();
            SlotClass::new(SizeClassId::new(id), layout)
        };
        let region = RegionId::new(1);
        let slots = SlotArena::try_new(
            region,
            vec![
                class(1, 0, 1, 32, 48),
                class(2, 1, 1, 48, 0),
                class(3, 2, 1, 48, 80),
            ],
        )
        .unwrap();
        let layout = BuddyLayout::try_new(MAX_EXTENT, 64 * KIB, MAX_EXTENT).unwrap();
        let coalesced = BuddyArena::try_new(region, SlotIndex::new(0), layout).unwrap();
        let pool = StagingPool::new(
            Arc::new(LocalAllocator::staging_only(CoalescingArena {
                slots: Box::new(slots),
                coalesced: Some(Box::new(coalesced)),
            })),
            PoolEpoch::INITIAL,
            MAX_EXTENT,
        );
        let middle = pool.acquire(operation(1), 32 * KIB).unwrap().unwrap();
        assert_eq!(middle.range().offset(), 48 * KIB);
        assert_eq!(pool.capacity().largest_allocatable_extent(), Some(48 * KIB));
        assert_eq!(
            pool.acquire(operation(6), MAX_EXTENT + 1).unwrap_err(),
            StagingError::ValueTooLarge
        );
        assert_eq!(pool.waiting(), 0);

        for (id, length) in [(2, 64), (3, 96), (4, 64), (5, 96)] {
            assert!(pool.acquire(operation(id), length * KIB).unwrap().is_none());
        }

        assert_eq!(pool.release(middle), [operation(2), operation(4)]);
        let left = pool.retry(operation(2)).unwrap();
        let right = pool.retry(operation(4)).unwrap();
        assert_eq!(left.range().length(), 64 * KIB);
        assert_eq!(right.range().length(), 64 * KIB);
        assert_eq!(left.range().offset(), 0);
        assert_eq!(right.range().offset(), 64 * KIB);
        assert_eq!(
            lock(&pool.inner)
                .waiters
                .iter()
                .map(|waiter| waiter.operation)
                .collect::<Vec<_>>(),
            [operation(3), operation(5)]
        );
        assert!(pool.release(left).is_empty());
        assert_eq!(pool.release(right), [operation(3)]);
        let first_large = pool.retry(operation(3)).unwrap();
        assert_eq!(first_large.range().length(), 96 * KIB);
        assert_eq!(pool.waiting(), 1);

        assert_eq!(pool.release(first_large), [operation(5)]);
        let second_large = pool.retry(operation(5)).unwrap();
        assert_eq!(second_large.range().length(), 96 * KIB);
        assert!(pool.release(second_large).is_empty());
        assert_eq!(pool.capacity().allocated_slots(), 0);
        assert_eq!(pool.waiting(), 0);
    }

    #[test]
    fn a_released_large_buffer_is_split_among_small_waiters() {
        let pool = buddy_pool(256, 64, 256);
        let large = pool.acquire(operation(1), 200).unwrap().unwrap();
        for id in 2..=6 {
            assert!(pool.acquire(operation(id), 10).unwrap().is_none());
        }

        // Four 64-byte buffers fit in the freed 256 bytes; the fifth waits.
        let woken = pool.release(large);
        assert_eq!(woken, (2..=5).map(operation).collect::<Vec<_>>());
        assert_eq!(pool.waiting(), 5);
        for operation in woken {
            assert!(pool.retry(operation).is_some());
        }
        assert_eq!(pool.waiting(), 1);
    }

    #[test]
    fn release_skips_unfitting_waiters_and_stops_when_staging_is_full() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use nixl_store_allocator::SegmentAllocator;

        #[derive(Debug)]
        struct CountingArena {
            inner: BuddyArena,
            allocates: Arc<AtomicUsize>,
        }

        impl SegmentAllocator for CountingArena {
            fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
                self.allocates.fetch_add(1, Ordering::Relaxed);
                self.inner.allocate(size)
            }

            fn release(&mut self, slot: SlotIndex) -> Result<(), AllocatorError> {
                self.inner.release(slot)
            }

            fn region_id(&self) -> RegionId {
                self.inner.region_id()
            }

            fn is_allocated(&self, slot: SlotIndex) -> Result<bool, AllocatorError> {
                self.inner.is_allocated(slot)
            }

            fn capacity_snapshot(&self) -> CapacitySnapshot {
                self.inner.capacity_snapshot()
            }

            fn largest_allocatable_extent(&self) -> Option<u64> {
                self.inner.largest_allocatable_extent()
            }
        }

        let allocates = Arc::new(AtomicUsize::new(0));
        let layout = BuddyLayout::try_new(128, 16, 128).unwrap();
        let arena = CountingArena {
            inner: BuddyArena::try_new(RegionId::new(1), SlotIndex::new(0), layout).unwrap(),
            allocates: Arc::clone(&allocates),
        };
        let pool = StagingPool::new(
            Arc::new(LocalAllocator::staging_only(arena)),
            PoolEpoch::INITIAL,
            128,
        );

        let first = pool.acquire(operation(1), 64).unwrap().unwrap();
        let second = pool.acquire(operation(2), 64).unwrap().unwrap();
        // Queue a 128-byte waiter (too big for a 64-byte half) followed by
        // several 64-byte waiters (above min_buffer = 16).
        assert!(pool.acquire(operation(3), 128).unwrap().is_none());
        for id in 4..=8 {
            assert!(pool.acquire(operation(id), 64).unwrap().is_none());
        }
        allocates.store(0, Ordering::Relaxed);

        // Releasing 64 bytes skips the 128-byte waiter without calling
        // allocate, grants operation 4, and stops immediately once no slot is
        // free — never attempting allocate for operations 5..=8.
        assert_eq!(pool.release(first), [operation(4)]);
        assert_eq!(allocates.load(Ordering::Relaxed), 1);

        // Releasing the other 64 bytes wakes operation 5 (not 3, because
        // operation 4 holds the first half) in one allocate call.
        allocates.store(0, Ordering::Relaxed);
        assert_eq!(pool.release(second), [operation(5)]);
        assert_eq!(allocates.load(Ordering::Relaxed), 1);
    }
}
