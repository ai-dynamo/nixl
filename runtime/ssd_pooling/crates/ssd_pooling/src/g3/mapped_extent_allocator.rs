// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Offset-based first-fit allocation for a fenced shared G3 assignment.

use super::extent_allocator::Extent;
use super::types::Status;

const MAGIC: &[u8; 8] = b"G3ALLOC1";
const HEADER_BYTES: usize = 64;
const NODE_BYTES: usize = 32;
const CLAIM_BYTES: usize = 16;

/// Recoverable allocator bytes, borrowed exclusively by the current owner.
/// Mutations must be covered by the assignment's shared publication transaction.
pub struct MappedExtentAllocator<'a> {
    bytes: &'a mut [u8],
    layout: Layout,
}

#[derive(Clone, Copy)]
struct Layout {
    units: u64,
    leaves: u64,
    claims: usize,
    bytes: usize,
}

impl Layout {
    fn new(units: u64) -> Option<Self> {
        if units == 0 {
            return None;
        }
        let leaves = units.checked_next_power_of_two()?;
        let nodes = usize::try_from(leaves.checked_mul(2)?.checked_sub(1)?).ok()?;
        let claims = HEADER_BYTES.checked_add(nodes.checked_mul(NODE_BYTES)?)?;
        let bytes = claims.checked_add(usize::try_from(units).ok()?.checked_mul(CLAIM_BYTES)?)?;
        Some(Self {
            units,
            leaves,
            claims,
            bytes,
        })
    }

    fn node(self, index: u64) -> usize {
        HEADER_BYTES + (index as usize - 1) * NODE_BYTES
    }

    fn claim(self, first: u64) -> usize {
        self.claims + first as usize * CLAIM_BYTES
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Runs {
    prefix: u64,
    suffix: u64,
    largest: u64,
}

impl Runs {
    fn uniform(len: u64, free: bool) -> Self {
        let count = if free { len } else { 0 };
        Self {
            prefix: count,
            suffix: count,
            largest: count,
        }
    }

    fn join(left: Self, left_len: u64, right: Self, right_len: u64) -> Self {
        let prefix = if left.prefix == left_len {
            left_len + right.prefix
        } else {
            left.prefix
        };
        let suffix = if right.suffix == right_len {
            right_len + left.suffix
        } else {
            right.suffix
        };
        Self {
            prefix,
            suffix,
            largest: left
                .largest
                .max(right.largest)
                .max(left.suffix + right.prefix),
        }
    }

    fn uniform_state(self, len: u64) -> Option<bool> {
        if self.largest == 0 {
            Some(false)
        } else if self.largest == len {
            Some(true)
        } else {
            None
        }
    }

    fn valid(self, len: u64) -> bool {
        self.largest <= len
            && self.prefix <= self.largest
            && self.suffix <= self.largest
            && self
                .uniform_state(len)
                .is_none_or(|free| self == Self::uniform(len, free))
    }
}

#[derive(Clone, Copy)]
struct Span {
    node: u64,
    first: u64,
    len: u64,
}

impl Span {
    fn split(self) -> (Self, Self) {
        let len = self.len / 2;
        (
            Self {
                node: self.node * 2,
                first: self.first,
                len,
            },
            Self {
                node: self.node * 2 + 1,
                first: self.first + len,
                len,
            },
        )
    }

    fn end(self) -> u64 {
        self.first + self.len
    }
}

#[derive(Clone, Copy)]
struct Range {
    start: u64,
    end: u64,
}

impl Range {
    fn intersects(self, span: Span) -> bool {
        self.start < span.end() && self.end > span.first
    }

    fn covers(self, span: Span) -> bool {
        self.start <= span.first && span.end() <= self.end
    }
}

fn word(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("eight-byte word"),
    )
}

fn put(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn checksum(index: u64, bytes: &[u8]) -> u64 {
    let crc = crc32c::crc32c(&index.to_le_bytes());
    u64::from(crc32c::crc32c_append(crc, bytes))
}

impl<'a> MappedExtentAllocator<'a> {
    /// Required per-device space, including persistent exact-allocation claims.
    pub fn required_bytes(units: u64) -> Option<usize> {
        Some(Layout::new(units)?.bytes)
    }

    /// Initialize an empty allocator. Initialization may clear an obsolete image.
    pub fn initialize(bytes: &'a mut [u8], units: u64) -> Option<Self> {
        let layout = Layout::new(units)?;
        let bytes = bytes.get_mut(..layout.bytes)?;
        bytes.fill(0);
        bytes[..8].copy_from_slice(MAGIC);
        put(bytes, 8, units);
        let mut this = Self { bytes, layout };
        this.write_counts(0, 0);
        this.write_node(1, Runs::uniform(layout.leaves, true));
        if units < layout.leaves {
            let changes = this.plan_update(
                Range {
                    start: units,
                    end: layout.leaves,
                },
                false,
            )?;
            this.apply(changes);
        }
        Some(this)
    }

    /// Attach using checked geometry, header accounting and the tree root.
    /// Each additional tree node and claim is checked when it is accessed.
    pub fn attach(bytes: &'a mut [u8], units: u64) -> Option<Self> {
        let layout = Layout::new(units)?;
        let bytes = bytes.get_mut(..layout.bytes)?;
        if &bytes[..8] != MAGIC
            || word(bytes, 8) != units
            || word(bytes, 32) != checksum(0, &bytes[..32])
            || word(bytes, 16).checked_add(word(bytes, 24))? > units
        {
            return None;
        }
        let this = Self { bytes, layout };
        let runs = this.read_node(this.root())?;
        if runs.largest > this.free_units() || (runs.largest == 0) != (this.free_units() == 0) {
            return None;
        }
        Some(this)
    }

    fn root(&self) -> Span {
        Span {
            node: 1,
            first: 0,
            len: self.layout.leaves,
        }
    }

    fn write_counts(&mut self, reserved: u64, allocated: u64) {
        put(self.bytes, 16, reserved);
        put(self.bytes, 24, allocated);
        let crc = checksum(0, &self.bytes[..32]);
        put(self.bytes, 32, crc);
    }

    fn read_node(&self, span: Span) -> Option<Runs> {
        let offset = self.layout.node(span.node);
        let record = &self.bytes[offset..offset + NODE_BYTES];
        let runs = Runs {
            prefix: word(record, 0),
            suffix: word(record, 8),
            largest: word(record, 16),
        };
        (word(record, 24) == checksum(span.node, &record[..24]) && runs.valid(span.len))
            .then_some(runs)
    }

    fn write_node(&mut self, node: u64, runs: Runs) {
        let offset = self.layout.node(node);
        let record = &mut self.bytes[offset..offset + NODE_BYTES];
        put(record, 0, runs.prefix);
        put(record, 8, runs.suffix);
        put(record, 16, runs.largest);
        put(record, 24, checksum(node, &record[..24]));
    }

    fn read_children(&self, span: Span, runs: Runs) -> Option<(Runs, Runs)> {
        let (left, right) = span.split();
        if let Some(free) = runs.uniform_state(span.len) {
            return Some((
                Runs::uniform(left.len, free),
                Runs::uniform(right.len, free),
            ));
        }
        let a = self.read_node(left)?;
        let b = self.read_node(right)?;
        (Runs::join(a, left.len, b, right.len) == runs).then_some((a, b))
    }

    fn first_fit(&self, span: Span, runs: Runs, count: u64) -> Option<u64> {
        if runs.largest == span.len {
            return Some(span.first);
        }
        let (left, right) = span.split();
        let (a, b) = self.read_children(span, runs)?;
        if a.largest >= count {
            self.first_fit(left, a, count)
        } else if a.suffix + b.prefix >= count {
            Some(right.first - a.suffix)
        } else if b.largest >= count {
            self.first_fit(right, b, count)
        } else {
            None
        }
    }

    fn range_runs(&self, span: Span, runs: Runs, query: Range) -> Option<(Runs, u64)> {
        if query.covers(span) {
            return Some((runs, span.len));
        }
        let len = query.end.min(span.end()) - query.start.max(span.first);
        if let Some(free) = runs.uniform_state(span.len) {
            return Some((Runs::uniform(len, free), len));
        }
        let (left, right) = span.split();
        let (a, b) = self.read_children(span, runs)?;
        if !query.intersects(left) {
            return self.range_runs(right, b, query);
        }
        if !query.intersects(right) {
            return self.range_runs(left, a, query);
        }
        let (a, left_len) = self.range_runs(left, a, query)?;
        let (b, right_len) = self.range_runs(right, b, query)?;
        Some((Runs::join(a, left_len, b, right_len), len))
    }

    fn query(&self, start: u64, end: u64) -> Option<Runs> {
        if start == end {
            return Some(Runs::default());
        }
        let root = self.root();
        self.range_runs(root, self.read_node(root)?, Range { start, end })
            .map(|(runs, _)| runs)
    }

    fn plan_update(&self, range: Range, free: bool) -> Option<Vec<(u64, Runs)>> {
        let root = self.root();
        let mut changes = Vec::new();
        self.plan_node(root, self.read_node(root)?, range, free, &mut changes)?;
        Some(changes)
    }

    fn plan_node(
        &self,
        span: Span,
        runs: Runs,
        range: Range,
        free: bool,
        changes: &mut Vec<(u64, Runs)>,
    ) -> Option<Runs> {
        let next = if range.covers(span) {
            Runs::uniform(span.len, free)
        } else {
            let (left, right) = span.split();
            let (a, b) = self.read_children(span, runs)?;
            let a = self.plan_child(left, a, range, free, changes)?;
            let b = self.plan_child(right, b, range, free, changes)?;
            Runs::join(a, left.len, b, right.len)
        };
        changes.push((span.node, next));
        Some(next)
    }

    fn plan_child(
        &self,
        span: Span,
        runs: Runs,
        range: Range,
        free: bool,
        changes: &mut Vec<(u64, Runs)>,
    ) -> Option<Runs> {
        if range.intersects(span) {
            self.plan_node(span, runs, range, free, changes)
        } else {
            // A uniform ancestor may have implicit children. Materialize a sibling
            // before publishing a mixed ancestor that makes it accessible.
            changes.push((span.node, runs));
            Some(runs)
        }
    }

    fn apply(&mut self, changes: Vec<(u64, Runs)>) {
        for (node, runs) in changes {
            self.write_node(node, runs);
        }
    }

    fn range(&self, region: Extent) -> Option<Range> {
        let end = region.first_unit.checked_add(region.unit_count)?;
        (region.unit_count > 0 && end <= self.layout.units).then_some(Range {
            start: region.first_unit,
            end,
        })
    }

    fn claim(&self, first: u64) -> Option<u64> {
        let offset = self.layout.claim(first);
        let record = &self.bytes[offset..offset + CLAIM_BYTES];
        let value = word(record, 0);
        let crc = word(record, 8);
        if value == 0 {
            return (crc == 0).then_some(0);
        }
        (crc == checksum(first, &record[..8])).then_some(value)
    }

    fn write_claim(&mut self, first: u64, value: u64) {
        let offset = self.layout.claim(first);
        let record = &mut self.bytes[offset..offset + CLAIM_BYTES];
        put(record, 0, value);
        let crc = if value == 0 {
            0
        } else {
            checksum(first, &record[..8])
        };
        put(record, 8, crc);
    }

    fn occupy(&mut self, region: Extent, reserved: bool) -> bool {
        let Some(range) = self.range(region) else {
            return false;
        };
        if region.unit_count > self.free_units()
            || self.claim(range.start) != Some(0)
            || self.query(range.start, range.end).map(|runs| runs.largest)
                != Some(region.unit_count)
        {
            return false;
        }
        let Some(changes) = self.plan_update(range, false) else {
            return false;
        };
        self.apply(changes);
        self.write_claim(range.start, (region.unit_count << 1) | u64::from(reserved));
        if reserved {
            self.write_counts(
                self.reserved_units() + region.unit_count,
                self.allocated_units(),
            );
        } else {
            self.write_counts(
                self.reserved_units(),
                self.allocated_units() + region.unit_count,
            );
        }
        true
    }

    /// Validate the exact extent claim referenced by a recovered protection record.
    pub fn matches_claim(&self, extent: Extent, reserved: bool) -> bool {
        self.range(extent).is_some_and(|range| {
            self.claim(range.start) == Some((extent.unit_count << 1) | u64::from(reserved))
                && self
                    .query(range.start, range.end)
                    .is_some_and(|runs| runs.largest == 0)
        })
    }

    /// Add an allocated extent during validated disk fallback.
    pub fn recover_extent(&mut self, region: Extent) -> bool {
        self.occupy(region, false)
    }

    /// Record an exact claim while a freshly initialized image is unpublished.
    /// Overlap between different starts is checked by `finish_bulk_recovery`.
    pub(super) fn bulk_recover_claim(&mut self, region: Extent) -> bool {
        let Some(range) = self.range(region) else {
            return false;
        };
        if self.claim(range.start) != Some(0) {
            return false;
        }
        self.write_claim(range.start, region.unit_count << 1);
        true
    }

    /// Validate the claims and build the final tree once before publishing it.
    /// `last_start` is the greatest successfully inserted start, if any.
    pub(super) fn finish_bulk_recovery(&mut self, last_start: Option<u64>) -> bool {
        let started = std::time::Instant::now();
        let mut ranges: Vec<Range> = Vec::new();
        let mut allocated = 0u64;
        if let Some(last) = last_start {
            if last >= self.layout.units {
                return false;
            }
            for first in 0..=last {
                let Some(claim) = self.claim(first) else {
                    return false;
                };
                if claim == 0 {
                    continue;
                }
                if claim & 1 != 0 {
                    return false;
                }
                let count = claim >> 1;
                let Some(range) = self.range(Extent::new(first, count)) else {
                    return false;
                };
                let Some(total) = allocated.checked_add(count) else {
                    return false;
                };
                allocated = total;
                if let Some(previous) = ranges.last_mut() {
                    if range.start < previous.end {
                        return false;
                    }
                    if range.start == previous.end {
                        previous.end = range.end;
                        continue;
                    }
                }
                ranges.push(range);
            }
        }
        if allocated > self.layout.units {
            return false;
        }
        if self.layout.units < self.layout.leaves {
            if let Some(last) = ranges.last_mut() {
                if last.end == self.layout.units {
                    last.end = self.layout.leaves;
                } else {
                    ranges.push(Range {
                        start: self.layout.units,
                        end: self.layout.leaves,
                    });
                }
            } else {
                ranges.push(Range {
                    start: self.layout.units,
                    end: self.layout.leaves,
                });
            }
        }
        let mut nodes = 0u64;
        self.build_bulk_node(self.root(), &ranges, &mut 0, &mut nodes);
        self.write_counts(0, allocated);
        tracing::debug!(
            nodes,
            allocated,
            finalize_us = started.elapsed().as_micros() as u64,
            "g3: finalized bulk recovered extent allocator"
        );
        true
    }

    fn build_bulk_node(
        &mut self,
        span: Span,
        ranges: &[Range],
        cursor: &mut usize,
        nodes: &mut u64,
    ) -> Runs {
        while *cursor < ranges.len() && ranges[*cursor].end <= span.first {
            *cursor += 1;
        }
        let remaining = &ranges[*cursor..];
        let runs = if remaining
            .first()
            .is_none_or(|range| range.start >= span.end())
        {
            Runs::uniform(span.len, true)
        } else if remaining[0].covers(span) {
            Runs::uniform(span.len, false)
        } else {
            let (left, right) = span.split();
            let a = self.build_bulk_node(left, ranges, cursor, nodes);
            let b = self.build_bulk_node(right, ranges, cursor, nodes);
            Runs::join(a, left.len, b, right.len)
        };
        self.write_node(span.node, runs);
        *nodes += 1;
        runs
    }

    /// Allocate from the lowest address whose free interval fits.
    pub fn reserve(&mut self, count: u64) -> Result<Extent, Status> {
        if count == 0 {
            return Err(Status::InvalidArgument);
        }
        let root = self.root();
        let runs = self.read_node(root).ok_or(Status::IoError)?;
        if runs.largest < count {
            return Err(if self.free_units() >= count {
                Status::FragmentationFull
            } else {
                Status::DiskFull
            });
        }
        let first = self.first_fit(root, runs, count).ok_or(Status::IoError)?;
        let region = Extent::new(first, count);
        self.occupy(region, true)
            .then_some(region)
            .ok_or(Status::IoError)
    }

    /// Turn an exact reservation into a committed allocation.
    pub fn commit(&mut self, region: Extent) -> bool {
        let Some(range) = self.range(region) else {
            return false;
        };
        let claim = region.unit_count << 1;
        if self.claim(range.start) != Some(claim | 1) || self.reserved_units() < region.unit_count {
            return false;
        }
        self.write_claim(range.start, claim);
        self.write_counts(
            self.reserved_units() - region.unit_count,
            self.allocated_units() + region.unit_count,
        );
        true
    }

    /// Release an exact reservation or allocation, coalescing free neighbours.
    pub fn release(&mut self, region: Extent) -> bool {
        let Some(range) = self.range(region) else {
            return false;
        };
        let Some(claim) = self.claim(range.start) else {
            return false;
        };
        if (claim >> 1) != region.unit_count
            || self.query(range.start, range.end).map(|runs| runs.largest) != Some(0)
        {
            return false;
        }
        let (reserved, allocated) = (self.reserved_units(), self.allocated_units());
        let counts = if claim & 1 == 1 {
            reserved
                .checked_sub(region.unit_count)
                .map(|value| (value, allocated))
        } else {
            allocated
                .checked_sub(region.unit_count)
                .map(|value| (reserved, value))
        };
        let Some((reserved, allocated)) = counts else {
            return false;
        };
        let Some(changes) = self.plan_update(range, true) else {
            return false;
        };
        self.apply(changes);
        self.write_claim(range.start, 0);
        self.write_counts(reserved, allocated);
        true
    }

    /// Return whether a contiguous free interval fits.
    pub fn can_allocate(&self, count: u64) -> bool {
        count == 0
            || self
                .read_node(self.root())
                .is_some_and(|runs| runs.largest >= count)
    }

    /// Project contiguous capacity after an ordered set of exact allocations is released.
    pub fn can_allocate_after_releasing(
        &self,
        count: u64,
        releases: impl Iterator<Item = Extent>,
    ) -> bool {
        if self.can_allocate(count) {
            return true;
        }
        let (mut start, mut end) = (0, 0);
        let mut previous_claim_end = 0;
        for extent in releases {
            let Some(range) = self.range(extent) else {
                return false;
            };
            if range.start < previous_claim_end
                || self.claim(range.start) != Some(extent.unit_count << 1)
            {
                return false;
            }
            previous_claim_end = range.end;
            let Some(before) = self.query(0, range.start) else {
                return false;
            };
            let Some(after) = self.query(range.end, self.layout.units) else {
                return false;
            };
            let left = range.start - before.suffix;
            if left > end {
                start = left;
            }
            end = range.end + after.prefix;
            if end - start >= count {
                return true;
            }
        }
        false
    }

    /// Total free units, including fragmented capacity.
    pub fn free_units(&self) -> u64 {
        self.layout.units - self.reserved_units() - self.allocated_units()
    }

    /// Units reserved by writes awaiting commit.
    pub fn reserved_units(&self) -> u64 {
        word(self.bytes, 16)
    }

    /// Units committed to live or protected extents.
    pub fn allocated_units(&self) -> u64 {
        word(self.bytes, 24)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g3::extent_allocator::ExtentAllocator;

    #[test]
    fn mapped_first_fit_matches_existing_allocator_after_relocation() {
        let units = 51;
        let mut bytes = vec![0; MappedExtentAllocator::required_bytes(units).unwrap()];
        MappedExtentAllocator::initialize(&mut bytes, units).unwrap();
        let mut reference = ExtentAllocator::new();
        assert!(reference.rebuild(units, &[]));
        let mut claims = Vec::new();
        let mut random = 12u64;
        for iteration in 0..1600 {
            if iteration % 73 == 0 {
                let relocated = bytes.clone();
                assert_ne!(relocated.as_ptr(), bytes.as_ptr());
                bytes = relocated;
            }
            let mut mapped = MappedExtentAllocator::attach(&mut bytes, units).unwrap();
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let width = (random >> 32) % 13;
            if claims.is_empty() || random % 4 < 2 {
                let result = mapped.reserve(width);
                assert_eq!(result, reference.reserve(width));
                if let Ok(extent) = result {
                    claims.push((extent, false));
                }
            } else {
                let index = (random >> 32) as usize % claims.len();
                let (extent, committed) = claims[index];
                if random % 4 == 2 {
                    assert_eq!(mapped.commit(extent), !committed);
                    assert_eq!(reference.commit(extent), !committed);
                    claims[index].1 = true;
                } else {
                    assert!(mapped.release(extent));
                    assert!(reference.release(extent));
                    claims.swap_remove(index);
                }
            }
            assert_eq!(mapped.free_units(), reference.free_units());
            assert_eq!(mapped.reserved_units(), reference.reserved_units());
            assert_eq!(mapped.allocated_units(), reference.allocated_units());
            assert_eq!(mapped.can_allocate(width), reference.can_allocate(width));
            let mut projection: Vec<_> = claims
                .iter()
                .filter_map(|&(extent, committed)| {
                    (committed && extent.first_unit % 2 == 0).then_some(extent)
                })
                .collect();
            projection.sort_unstable();
            assert_eq!(
                mapped.can_allocate_after_releasing(width, projection.iter().copied()),
                reference.can_allocate_after_releasing(width, projection.iter().copied()),
                "projected contiguous fit on operation {iteration}",
            );
        }
    }

    #[test]
    fn bulk_recovery_matches_incremental_and_rejects_overlaps() {
        for (units, extents) in [
            (13, vec![]),
            (
                13,
                vec![Extent::new(10, 3), Extent::new(1, 2), Extent::new(3, 3)],
            ),
            (
                64,
                vec![Extent::new(63, 1), Extent::new(0, 1), Extent::new(31, 2)],
            ),
            (17, vec![Extent::new(0, 17)]),
        ] {
            let size = MappedExtentAllocator::required_bytes(units).unwrap();
            let mut bulk_bytes = vec![0; size];
            let mut normal_bytes = vec![0; size];
            let mut bulk = MappedExtentAllocator::initialize(&mut bulk_bytes, units).unwrap();
            let mut normal = MappedExtentAllocator::initialize(&mut normal_bytes, units).unwrap();
            let mut last = None;
            for &extent in &extents {
                assert!(bulk.bulk_recover_claim(extent));
                assert!(normal.recover_extent(extent));
                last = Some(last.map_or(extent.first_unit, |n: u64| n.max(extent.first_unit)));
            }
            assert!(bulk.finish_bulk_recovery(last));
            let mut bulk = MappedExtentAllocator::attach(&mut bulk_bytes, units).unwrap();
            assert_eq!(bulk.allocated_units(), normal.allocated_units());
            for width in 1..=units {
                assert_eq!(bulk.can_allocate(width), normal.can_allocate(width));
            }
            for extent in extents {
                assert!(bulk.matches_claim(extent, false));
                assert!(bulk.release(extent));
                assert!(normal.release(extent));
                assert_eq!(
                    bulk.reserve(extent.unit_count),
                    normal.reserve(extent.unit_count)
                );
            }
        }
        let mut bytes = vec![0; MappedExtentAllocator::required_bytes(13).unwrap()];
        let mut bulk = MappedExtentAllocator::initialize(&mut bytes, 13).unwrap();
        assert!(bulk.bulk_recover_claim(Extent::new(5, 3)));
        assert!(!bulk.bulk_recover_claim(Extent::new(5, 1)));
        assert!(!bulk.bulk_recover_claim(Extent::new(12, 2)));
        assert!(bulk.bulk_recover_claim(Extent::new(3, 3)));
        assert!(!bulk.finish_bulk_recovery(Some(5)));
    }

    #[test]
    fn mapped_allocator_rejects_bad_claim_and_root_checksums() {
        let units = 7;
        let mut bytes = vec![0; MappedExtentAllocator::required_bytes(units).unwrap()];
        let claimed = Extent::new(1, 3);
        let mut mapped = MappedExtentAllocator::initialize(&mut bytes, units).unwrap();
        assert!(mapped.recover_extent(claimed));
        assert!(!mapped.recover_extent(Extent::new(2, 1)));
        assert!(!mapped.release(Extent::new(claimed.first_unit, claimed.unit_count - 1)));
        let claim_offset = mapped.layout.claim(claimed.first_unit);
        bytes[claim_offset + 8] ^= 1;
        let mut mapped = MappedExtentAllocator::attach(&mut bytes, units).unwrap();
        assert!(!mapped.release(claimed));
        assert_eq!(mapped.allocated_units(), 3);
        assert_eq!(mapped.free_units(), 4);
        bytes[HEADER_BYTES + 24] ^= 1;
        assert!(MappedExtentAllocator::attach(&mut bytes, units).is_none());
    }
}
