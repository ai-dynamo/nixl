// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_types::internal::{RegionId, SegmentId};
use nixl_sys::NixlError;

/// Errors returned when immutable NSClient domain records cannot be constructed.
#[derive(Debug, thiserror::Error, Eq, PartialEq)]
pub enum CoreError {
    #[error("region {0:?} has an invalid range")]
    InvalidRegion(RegionId),
    #[error("region {0:?} length {1} is not a multiple of its {2}-byte huge page")]
    UnalignedHugePageRegion(RegionId, u64, u64),
    #[error("segment ID must be nonzero")]
    InvalidSegmentId,
    #[error("segment {0:?} has invalid allocation constraints")]
    InvalidAllocationConstraints(SegmentId),
    #[error("slot index range is invalid")]
    InvalidSlotRange,
    #[error("total standalone memory length overflows u64")]
    TotalMemoryOverflow,
    #[error("duplicate segment {0:?}")]
    DuplicateSegment(SegmentId),
    #[error("segment {0:?} uses the staging region")]
    SegmentUsesStagingRegion(SegmentId),
    #[error("multiple segments use region {0:?}")]
    DuplicateSegmentRegion(RegionId),
    #[error("segment {0:?} capacity exceeds region {1:?}")]
    SegmentCapacityExceedsRegion(SegmentId, RegionId),
    #[error("segment {0:?} capacity is below its minimum object size rounded to its alignment")]
    CapacityBelowMinimumObject(SegmentId),
    #[error("segment {0:?} capacity cannot hold one slot of its largest size")]
    CapacityBelowMaximumObject(SegmentId),
    #[error("region {0:?} has a slot class too large for local allocator bookkeeping")]
    LocalClassTooLarge(RegionId),
    #[error("duplicate or zero segment layout {0:?}")]
    DuplicateOrZeroSegmentLayout(SegmentId),
    #[error("Global segment {0:?} must not have an NSClient slot layout")]
    GlobalSegmentLayout(SegmentId),
    #[error("Local slot range for segment {0:?} starts below SlotIndex::FIRST_LOCAL")]
    LocalSlotRangeTooLow(SegmentId),
    #[error("client slot layout is missing Local segment {0:?}")]
    MissingSegmentLayout(SegmentId),
    #[error("client slot layout has unknown segment {0:?}")]
    UnknownSegmentLayout(SegmentId),
    #[error("segment slot ranges overlap")]
    OverlappingSlotRanges,
    #[error("region {0:?} has invalid slot class geometry")]
    InvalidClassGeometry(RegionId),
    #[error("region {0:?} has two slot classes with the same slot capacity")]
    DuplicateClassCapacity(RegionId),
    #[error("segment {0:?} has a class outside its assigned slot range")]
    ClassOutsideAssignedRange(SegmentId),
    #[error("segment {0:?} packed slot capacity exceeds its total capacity")]
    PackedCapacityExceedsSegment(SegmentId),
    #[error("segment {0:?} has a class offset or stride not aligned to its alignment")]
    MisalignedClass(SegmentId),
    #[error("segment {0:?} has a slot below its minimum object size rounded to its alignment")]
    ClassBelowMinimumObject(SegmentId),
    #[error("segment {0:?} has no slot for its maximum object size rounded to its alignment")]
    LargestClassBelowMaximumObject(SegmentId),
    #[error("staging region {0:?} has invalid buffer sizes")]
    InvalidStagingBuffers(RegionId),
    #[error("region {0:?} allocator bookkeeping cannot be allocated")]
    AllocatorBookkeeping(RegionId),
    #[error("Local segments need more slot indices than exist above SlotIndex::FIRST_LOCAL")]
    LocalSlotIndicesExhausted,
    #[error("region {0:?} length {1} does not fit this process's address space")]
    RegionTooLarge(RegionId, u64),
    #[error("descriptor for region {region_id:?} has length {actual}, expected {expected}")]
    RegionDescriptorSizeMismatch {
        region_id: RegionId,
        expected: u64,
        actual: usize,
    },
    #[error("segment {0:?} is NSClient-authority; Local capacity reports are not defined yet")]
    LocalSegmentNotAdvertised(SegmentId),
    #[error("NIXL registration failed for segment {segment_id:?}: {error}")]
    SegmentRegistration {
        segment_id: SegmentId,
        error: String,
    },
    #[error("global segment {0:?} must use Manager allocation authority")]
    GlobalSegmentRequiresManagerAuthority(SegmentId),
    #[error("global segment {0:?} uses an unsupported NIXL memory type")]
    UnsupportedGlobalSegmentMemoryType(SegmentId),
    #[error("segment {0:?} was given a region registered for a different region configuration")]
    SegmentRegionMismatch(SegmentId),
    #[error("the NIXL runtime library is unavailable")]
    NixlUnavailable,
    #[error("memory mapping system call failed: {0}")]
    Memory(rustix::io::Errno),
    #[error("NIXL operation failed: {0}")]
    Nixl(String),
}

impl From<NixlError> for CoreError {
    fn from(error: NixlError) -> Self {
        Self::Nixl(error.to_string())
    }
}

impl From<rustix::io::Errno> for CoreError {
    fn from(error: rustix::io::Errno) -> Self {
        Self::Memory(error)
    }
}
