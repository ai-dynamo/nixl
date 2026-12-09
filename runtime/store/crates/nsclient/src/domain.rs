// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_ipc::PageSize;
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, RegionId, SegmentId, SlotIndex,
};

use crate::CoreError;

/// Controls whether registration continues when individual segments fail.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SegmentRegistrationFailurePolicy {
    #[default]
    ContinueWithoutFailedSegments,
    FailStartup,
}

/// The identity, length and page size of one standalone memory allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegionConfig {
    id: RegionId,
    length: u64,
    page_size: PageSize,
}

impl RegionConfig {
    /// Configures a region of standard pages.
    pub fn try_new(id: RegionId, length: u64) -> Result<Self, CoreError> {
        Self::try_with_page_size(id, length, PageSize::Standard)
    }

    /// Configures a region of `page_size` pages. A huge-page region's length
    /// must be a multiple of its page size.
    pub fn try_with_page_size(
        id: RegionId,
        length: u64,
        page_size: PageSize,
    ) -> Result<Self, CoreError> {
        if length == 0 {
            return Err(CoreError::InvalidRegion(id));
        }
        if let Some(huge_page) = page_size.huge_page_bytes()
            && !length.is_multiple_of(huge_page)
        {
            return Err(CoreError::UnalignedHugePageRegion(id, length, huge_page));
        }

        Ok(Self {
            id,
            length,
            page_size,
        })
    }

    pub const fn id(self) -> RegionId {
        self.id
    }

    pub const fn length(self) -> u64 {
        self.length
    }

    pub const fn page_size(self) -> PageSize {
        self.page_size
    }
}

/// The configuration of a Manager-visible or NSClient-managed allocation segment.
///
/// This constructor validates segment-local wire constraints. Complete
/// configuration admission validates capacity and Local slot layouts against the
/// segment's region.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentConfig {
    id: SegmentId,
    region: RegionConfig,
    allocation_constraints: AllocationConstraints,
    total_capacity_bytes: u64,
}

impl SegmentConfig {
    pub fn try_new(
        id: SegmentId,
        region: RegionConfig,
        allocation_constraints: AllocationConstraints,
        total_capacity_bytes: u64,
    ) -> Result<Self, CoreError> {
        if id.get() == 0 {
            return Err(CoreError::InvalidSegmentId);
        }

        if !allocation_constraints.is_valid() {
            return Err(CoreError::InvalidAllocationConstraints(id));
        }

        Ok(Self {
            id,
            region,
            allocation_constraints,
            total_capacity_bytes,
        })
    }

    pub const fn id(self) -> SegmentId {
        self.id
    }

    pub const fn region_id(self) -> RegionId {
        self.region.id()
    }

    pub const fn region(self) -> RegionConfig {
        self.region
    }

    /// Returns the allocation authority encoded in the segment ID.
    pub const fn allocation_authority(self) -> AllocationAuthority {
        self.id.allocation_authority()
    }

    pub const fn allocation_constraints(self) -> AllocationConstraints {
        self.allocation_constraints
    }

    pub const fn total_capacity_bytes(self) -> u64 {
        self.total_capacity_bytes
    }
}

/// A nonempty inclusive interval of peer-local slot indexes.
///
/// This constructor validates the interval itself. `ClientSlotLayout`
/// construction checks the ranges assigned to a peer's Local segments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotIndexRange {
    first: SlotIndex,
    count: u64,
}

impl SlotIndexRange {
    pub fn try_new(first: SlotIndex, count: u64) -> Result<Self, CoreError> {
        if count == 0 || first.get().checked_add(count - 1).is_none() {
            return Err(CoreError::InvalidSlotRange);
        }

        Ok(Self { first, count })
    }

    pub const fn first(self) -> SlotIndex {
        self.first
    }

    pub const fn count(self) -> u64 {
        self.count
    }

    pub fn last(self) -> SlotIndex {
        SlotIndex::new(
            self.first
                .get()
                .checked_add(self.count - 1)
                .expect("SlotIndexRange is validated at construction"),
        )
    }

    pub fn contains(self, slot_index: SlotIndex) -> bool {
        self.first.get() <= slot_index.get() && slot_index.get() <= self.last().get()
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.first.get() <= other.last().get() && other.first.get() <= self.last().get()
    }
}
