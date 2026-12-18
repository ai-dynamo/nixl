// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! First-fit extent allocator with reservation accounting and neighbour coalescing.
//!
//! Single-threaded (owned by the Agent thread).

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;

use super::types::Status;

/// A contiguous interval of units relative to the data region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
pub struct Extent {
    pub first_unit: u64,
    pub unit_count: u64,
}

impl Extent {
    /// Construct an extent.
    pub(crate) const fn new(first_unit: u64, unit_count: u64) -> Self {
        Self {
            first_unit,
            unit_count,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Claim {
    count: u64,
    reserved: bool,
}

/// First-fit (lowest address) allocator.
///
/// `free` must be ordered (first-fit scan ascending, neighbour lookup);
/// `claims` is only ever probed by exact start unit so it is a hash map
/// (sorted on demand in `valid`).
#[derive(Debug, Default)]
pub struct ExtentAllocator {
    free: BTreeMap<u64, u64>,
    claims: FxHashMap<u64, Claim>,
    total_units: u64,
    reserved_units: u64,
    allocated_units: u64,
}

impl ExtentAllocator {
    /// Empty allocator with zero units.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Replace state with `total_units` free units minus `occupied` (counted as
    /// allocated). On failure (out of bounds / overlap / empty extent) `self` is
    /// unchanged.
    pub(crate) fn rebuild(&mut self, total_units: u64, occupied: &[Extent]) -> bool {
        let mut candidate = ExtentAllocator {
            total_units,
            ..Default::default()
        };
        if total_units != 0 {
            candidate.free.insert(0, total_units);
        }
        for r in occupied {
            if !candidate.occupy(*r, false) {
                return false;
            }
        }
        *self = candidate;
        true
    }

    /// Add one recovered allocation directly to the final allocator. Rejects empty,
    /// overlapping and out-of-range extents without changing the allocator on failure.
    pub(super) fn recover_extent(&mut self, region: Extent) -> bool {
        self.occupy(region, false)
    }

    fn occupy(&mut self, region: Extent, reserved: bool) -> bool {
        if region.unit_count == 0
            || region.first_unit > self.total_units
            || region.unit_count > self.total_units - region.first_unit
        {
            return false;
        }
        let Some((&first, &count)) = self.free.range(..=region.first_unit).next_back() else {
            return false;
        };
        let offset = region.first_unit - first;
        if offset > count || region.unit_count > count - offset {
            return false;
        }
        self.claims.insert(
            region.first_unit,
            Claim {
                count: region.unit_count,
                reserved,
            },
        );
        self.free.remove(&first);
        if region.first_unit > first {
            self.free.insert(first, offset);
        }
        let end = region.first_unit + region.unit_count;
        if end < first + count {
            self.free.insert(end, first + count - end);
        }
        if reserved {
            self.reserved_units += region.unit_count;
        } else {
            self.allocated_units += region.unit_count;
        }
        true
    }

    /// Whether one contiguous allocation fits the currently allocatable free intervals.
    pub(crate) fn can_allocate(&self, unit_count: u64) -> bool {
        unit_count == 0 || self.free.values().any(|&count| count >= unit_count)
    }

    /// Whether one contiguous allocation would fit after the given releases.
    /// `releases` must be ordered by first unit and contain only this operation's
    /// distinct, valid allocated extents, whose readers have drained. This read-only
    /// projection does not make quarantine available to concurrent stores.
    pub(crate) fn can_allocate_after_releasing(
        &self,
        unit_count: u64,
        releases: impl Iterator<Item = Extent>,
    ) -> bool {
        if unit_count == 0 {
            return true;
        }
        let mut free = self
            .free
            .iter()
            .map(|(&first, &count)| Extent::new(first, count))
            .peekable();
        let mut releases = releases.peekable();
        let mut run_start = 0;
        let mut run_end = 0;
        loop {
            let extent = match (free.peek(), releases.peek()) {
                (Some(a), Some(b)) if a.first_unit <= b.first_unit => free.next(),
                (Some(_), Some(_)) | (None, Some(_)) => releases.next(),
                (Some(_), None) => free.next(),
                (None, None) => return false,
            }
            .expect("nonempty iterator selected");
            let Some(end) = extent.first_unit.checked_add(extent.unit_count) else {
                return false;
            };
            if extent.first_unit > run_end {
                run_start = extent.first_unit;
            }
            run_end = run_end.max(end);
            if run_end - run_start >= unit_count {
                return true;
            }
        }
    }

    /// Reserve `unit_count` units at the front of the lowest-addressed free
    /// interval that is large enough. `InvalidArgument` for 0, `FragmentationFull` when
    /// free units suffice in total, otherwise `DiskFull`.
    pub(crate) fn reserve(&mut self, unit_count: u64) -> Result<Extent, Status> {
        if unit_count == 0 {
            return Err(Status::InvalidArgument);
        }
        let found = self
            .free
            .iter()
            .find(|(_, &count)| count >= unit_count)
            .map(|(&first, _)| first);
        match found {
            Some(first) => {
                let region = Extent::new(first, unit_count);
                let ok = self.occupy(region, true);
                debug_assert!(ok);
                Ok(region)
            }
            None if self.free.values().copied().sum::<u64>() >= unit_count => {
                Err(Status::FragmentationFull)
            }
            None => Err(Status::DiskFull),
        }
    }

    /// Turn a reservation into an allocation.
    pub(crate) fn commit(&mut self, region: Extent) -> bool {
        match self.claims.get_mut(&region.first_unit) {
            Some(c) if c.count == region.unit_count && c.reserved => {
                c.reserved = false;
                self.reserved_units -= region.unit_count;
                self.allocated_units += region.unit_count;
                true
            }
            _ => false,
        }
    }

    /// Return a reserved or allocated extent, merging with free neighbours.
    pub(crate) fn release(&mut self, region: Extent) -> bool {
        match self.claims.get(&region.first_unit) {
            Some(c) if c.count == region.unit_count => {
                if c.reserved {
                    self.reserved_units -= region.unit_count;
                } else {
                    self.allocated_units -= region.unit_count;
                }
            }
            _ => return false,
        }
        self.claims.remove(&region.first_unit);
        let mut first = region.first_unit;
        let mut count = region.unit_count;
        if let Some((&bf, &bc)) = self.free.range(..first).next_back() {
            if bf + bc == first {
                first = bf;
                count += bc;
                self.free.remove(&bf);
            }
        }
        if let Some(&ac) = self.free.get(&(first + count)) {
            self.free.remove(&(first + count));
            count += ac;
        }
        self.free.insert(first, count);
        true
    }

    /// Units neither reserved nor allocated.
    pub(crate) fn free_units(&self) -> u64 {
        self.total_units - self.reserved_units - self.allocated_units
    }

    /// Reserved (not yet committed) units.
    pub(crate) fn reserved_units(&self) -> u64 {
        self.reserved_units
    }

    /// Committed units.
    pub(crate) fn allocated_units(&self) -> u64 {
        self.allocated_units
    }

    /// Full interval/accounting validation (tests, debug).
    #[cfg(test)]
    pub(crate) fn valid(&self) -> bool {
        let mut intervals: BTreeMap<u64, u64> = self.free.clone();
        let (mut reserved, mut allocated, mut free) = (0u64, 0u64, 0u64);
        let mut prev_end = 0u64;
        let mut prev_free = false;
        for (&first, &count) in &self.free {
            if count == 0
                || first > self.total_units
                || count > self.total_units - first
                || (prev_free && first == prev_end)
            {
                return false;
            }
            prev_end = first + count;
            prev_free = true;
            free += count;
        }
        for (&first, c) in &self.claims {
            if c.count == 0 || intervals.insert(first, c.count).is_some() {
                return false;
            }
            if c.reserved {
                reserved += c.count;
            } else {
                allocated += c.count;
            }
        }
        let mut end = 0u64;
        for (&first, &count) in &intervals {
            if first != end || count > self.total_units - end {
                return false;
            }
            end += count;
        }
        end == self.total_units
            && reserved == self.reserved_units
            && allocated == self.allocated_units
            && free == self.free_units()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_fit_lowest_address_front_of_interval() {
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(10, &[]));
        let x = a.reserve(3).unwrap();
        let y = a.reserve(2).unwrap();
        assert_eq!((x.first_unit, y.first_unit), (0, 3));
        assert!(a.commit(x) && a.commit(y));
        assert_eq!(
            (a.reserved_units(), a.allocated_units(), a.free_units()),
            (0, 5, 5)
        );
        assert!(a.release(x));
        // hole of 3 at 0, tail 5 at 5: a 4-unit request skips the hole.
        assert_eq!(a.reserve(4).unwrap().first_unit, 5);
        // a 2-unit request takes the front of the hole.
        assert_eq!(a.reserve(2).unwrap().first_unit, 0);
        assert!(a.valid());
    }

    #[test]
    fn zero_and_full() {
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(2, &[]));
        assert_eq!(a.reserve(0), Err(Status::InvalidArgument));
        assert_eq!(a.reserve(3), Err(Status::DiskFull));
        a.reserve(2).unwrap();
        assert_eq!(a.reserve(1), Err(Status::DiskFull));
        let mut z = ExtentAllocator::new();
        assert!(z.rebuild(0, &[]));
        assert_eq!(z.reserve(1), Err(Status::DiskFull));
        assert!(z.valid());
    }

    #[test]
    fn rolled_back_sibling_reservation_restores_contiguous_fit() {
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(12, &[]));
        let claims: Vec<_> = (0..12).map(|_| a.reserve(1).unwrap()).collect();
        for claim in &claims {
            assert!(a.commit(*claim));
        }
        for i in [0, 1, 2, 3, 5, 6, 7] {
            assert!(a.release(claims[i]));
        }
        let sibling = a.reserve(1).unwrap();
        assert_eq!(a.reserve(4), Err(Status::FragmentationFull));
        assert!(a.release(sibling));
        let large = a.reserve(4).unwrap();
        assert_eq!(large.first_unit, 0);
        assert_eq!(a.reserve(1).unwrap().first_unit, 5);
        assert!(a.valid());
    }

    #[test]
    fn fragmentation_and_coalescing() {
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(6, &[]));
        let mut claims = vec![];
        for _ in 0..6 {
            let r = a.reserve(1).unwrap();
            assert!(a.commit(r));
            claims.push(r);
        }
        for i in [0, 2, 4] {
            assert!(a.release(claims[i]));
        }
        assert_eq!(a.reserve(2), Err(Status::FragmentationFull));
        assert_eq!(a.reserve(4), Err(Status::DiskFull));
        assert_eq!(a.free_units(), 3);
        assert!(a.release(claims[1]) && a.valid());
        let l = a.reserve(3).unwrap();
        assert_eq!(l.first_unit, 0);
        assert!(a.valid());
        let before = a.free_units();
        assert!(!a.rebuild(6, &[Extent::new(0, 2), Extent::new(1, 2)]));
        assert_eq!(a.free_units(), before);
        assert!(a.valid());
    }

    #[test]
    fn rebuild_with_occupied() {
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(10, &[Extent::new(2, 2), Extent::new(7, 1)]));
        assert_eq!((a.allocated_units(), a.free_units()), (3, 7));
        assert!(a.valid());
        assert_eq!(a.reserve(3).unwrap().first_unit, 4);
        assert_eq!(a.reserve(2).unwrap().first_unit, 0);
        assert!(!a.rebuild(4, &[Extent::new(3, 2)]), "out of bounds");
        assert!(!a.rebuild(4, &[Extent::new(0, 0)]), "empty extent");
        assert!(!a.rebuild(4, &[Extent::new(u64::MAX, 2)]), "overflow");
        assert!(a.valid());
    }

    #[test]
    fn release_commit_validation() {
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(4, &[]));
        let r = a.reserve(2).unwrap();
        assert!(!a.commit(Extent::new(r.first_unit, 1)), "wrong size");
        assert!(!a.release(Extent::new(r.first_unit, 1)));
        assert!(!a.commit(Extent::new(3, 1)), "unknown");
        assert!(a.commit(r));
        assert!(!a.commit(r), "double commit");
        assert!(a.release(r));
        assert!(!a.release(r), "double release");
        assert_eq!(a.free_units(), 4);
        assert!(a.valid());
    }

    #[test]
    fn release_merges_both_neighbours_reserved_path() {
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(3, &[]));
        let r: Vec<_> = (0..3).map(|_| a.reserve(1).unwrap()).collect();
        assert_eq!(a.reserved_units(), 3);
        a.release(r[0]);
        a.release(r[2]);
        a.release(r[1]);
        assert_eq!(a.reserve(3).unwrap(), Extent::new(0, 3));
    }

    #[test]
    fn randomized_against_model() {
        // xorshift, fixed seed
        let mut s = 0x0004_733a_110c_u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut a = ExtentAllocator::new();
        assert!(a.rebuild(64, &[]));
        let mut live: Vec<(Extent, bool)> = vec![];
        let mut model = [false; 64];
        for _ in 0..5000 {
            match rnd() % 3 {
                0 => {
                    let n = rnd() % 8 + 1;
                    let expect = (0..=64 - n as usize)
                        .find(|&i| model[i..i + n as usize].iter().all(|&b| !b));
                    match a.reserve(n) {
                        Ok(e) => {
                            assert_eq!(Some(e.first_unit as usize), expect);
                            model[e.first_unit as usize..(e.first_unit + n) as usize].fill(true);
                            live.push((e, true));
                        }
                        Err(st) => {
                            assert_eq!(
                                st,
                                if a.free_units() >= n {
                                    Status::FragmentationFull
                                } else {
                                    Status::DiskFull
                                }
                            );
                            assert!(expect.is_none());
                        }
                    }
                }
                1 if !live.is_empty() => {
                    let i = (rnd() % live.len() as u64) as usize;
                    if live[i].1 {
                        assert!(a.commit(live[i].0));
                        live[i].1 = false;
                    }
                }
                _ if !live.is_empty() => {
                    let i = (rnd() % live.len() as u64) as usize;
                    let (e, _) = live.swap_remove(i);
                    assert!(a.release(e));
                    model[e.first_unit as usize..(e.first_unit + e.unit_count) as usize]
                        .fill(false);
                }
                _ => {}
            }
            assert!(a.valid());
        }
    }
    #[test]
    fn projected_release_distinguishes_fragmentation_and_operation_ownership() {
        let mut allocator = ExtentAllocator::new();
        assert!(allocator.rebuild(10, &[Extent::new(2, 2), Extent::new(6, 2)]));
        assert!(!allocator.can_allocate(3));
        assert!(!allocator.can_allocate_after_releasing(3, std::iter::empty()));
        assert!(allocator.can_allocate_after_releasing(6, [Extent::new(2, 2)].into_iter()));
        assert!(!allocator.can_allocate_after_releasing(7, [Extent::new(2, 2)].into_iter()));
        assert!(allocator
            .can_allocate_after_releasing(10, [Extent::new(2, 2), Extent::new(6, 2)].into_iter()));
        assert_eq!(allocator.free_units(), 6);
        assert!(!allocator.can_allocate(3));
        assert!(allocator.can_allocate(0));
        assert!(allocator.can_allocate_after_releasing(0, std::iter::empty()));
        assert!(allocator.release(Extent::new(2, 2)));
        let reserved = allocator.reserve(5).unwrap();
        assert!(!allocator.can_allocate_after_releasing(6, [Extent::new(6, 2)].into_iter()));
        assert!(allocator.release(reserved));
    }
}
