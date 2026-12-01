// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use nixl_store_allocator::{SlotClassLayout, validate_slot_class_layouts};
use nixl_store_types::internal::{AllocationAuthority, SegmentId, SizeClassId};

use crate::{
    ClientSlotLayout, CoreError, RegionConfig, SegmentConfig, SegmentRegistrationFailurePolicy,
};

/// Immutable configuration for standalone staging and segment allocations.
#[derive(Clone, Debug)]
pub struct NsClientConfig {
    staging_region: RegionConfig,
    staging_classes: Vec<(SizeClassId, SlotClassLayout)>,
    segments: HashMap<SegmentId, SegmentConfig>,
    client_slot_layout: ClientSlotLayout,
    segment_registration_failure_policy: SegmentRegistrationFailurePolicy,
    total_memory_bytes: u64,
}

impl NsClientConfig {
    /// Validates immutable staging, segment, and Local slot-layout input.
    ///
    /// The Manager builds Global layouts. Every Local segment needs a layout;
    /// supplied layouts must name configured Local segments. This creates no
    /// region memory, allocator, or registration state.
    pub fn try_new(
        staging_region: RegionConfig,
        staging_classes: Vec<(SizeClassId, SlotClassLayout)>,
        input_segments: Vec<SegmentConfig>,
        client_slot_layout: ClientSlotLayout,
    ) -> Result<Self, CoreError> {
        let mut segments = HashMap::with_capacity(input_segments.len());
        let mut region_ids = HashSet::with_capacity(input_segments.len() + 1);
        region_ids.insert(staging_region.id());
        let mut total_memory_bytes = staging_region.length();

        for segment in input_segments {
            if segments.insert(segment.id(), segment).is_some() {
                return Err(CoreError::DuplicateSegment(segment.id()));
            }
            if segment.region_id() == staging_region.id() {
                return Err(CoreError::SegmentUsesStagingRegion(segment.id()));
            }
            if !region_ids.insert(segment.region_id()) {
                return Err(CoreError::DuplicateSegmentRegion(segment.region_id()));
            }
            if segment.total_capacity_bytes() > segment.region().length() {
                return Err(CoreError::SegmentCapacityExceedsRegion(
                    segment.id(),
                    segment.region_id(),
                ));
            }
            // The Manager rejects a segment that cannot hold even its
            // smallest object once rounded to the alignment.
            if segment.total_capacity_bytes() < rounded_minimum_object(&segment) {
                return Err(CoreError::CapacityBelowMinimumObject(segment.id()));
            }
            // The Manager also rejects a segment that cannot hold one slot of
            // its largest object; this catches a maximum above the capacity.
            if segment.total_capacity_bytes() < rounded_maximum_object(&segment) {
                return Err(CoreError::CapacityBelowMaximumObject(segment.id()));
            }
            if segment.allocation_authority() == AllocationAuthority::NsClient
                && client_slot_layout.segment(segment.id()).is_none()
            {
                return Err(CoreError::MissingSegmentLayout(segment.id()));
            }
            total_memory_bytes = total_memory_bytes
                .checked_add(segment.region().length())
                .ok_or(CoreError::TotalMemoryOverflow)?;
        }

        validate_classes(staging_region, &staging_classes)?;
        validate_local_bookkeeping(staging_region, &staging_classes)?;
        for layout in client_slot_layout.segments() {
            let segment = segments
                .get(&layout.segment_id())
                .ok_or(CoreError::UnknownSegmentLayout(layout.segment_id()))?;
            let region = segment.region();
            validate_classes(region, layout.classes())?;
            validate_class_constraints(segment, layout.classes())?;
            validate_local_bookkeeping(region, layout.classes())?;

            let mut packed_capacity = 0_u64;
            for (_, class) in layout.classes() {
                if !layout.range().contains(class.first_slot_index())
                    || !layout
                        .range()
                        .contains(nixl_store_types::internal::SlotIndex::new(
                            class
                                .first_slot_index()
                                .get()
                                .checked_add(class.slot_count() - 1)
                                .expect("slot class layout was validated at construction"),
                        ))
                {
                    return Err(CoreError::ClassOutsideAssignedRange(segment.id()));
                }
                packed_capacity = packed_capacity
                    .checked_add(
                        class
                            .slot_count()
                            .checked_mul(class.slot_capacity())
                            .ok_or(CoreError::PackedCapacityExceedsSegment(segment.id()))?,
                    )
                    .ok_or(CoreError::PackedCapacityExceedsSegment(segment.id()))?;
            }
            if packed_capacity > segment.total_capacity_bytes() {
                return Err(CoreError::PackedCapacityExceedsSegment(segment.id()));
            }
        }

        Ok(Self {
            staging_region,
            staging_classes,
            segments,
            client_slot_layout,
            segment_registration_failure_policy: SegmentRegistrationFailurePolicy::default(),
            total_memory_bytes,
        })
    }

    pub fn staging_region(&self) -> &RegionConfig {
        &self.staging_region
    }
    pub fn staging_classes(&self) -> &[(SizeClassId, SlotClassLayout)] {
        &self.staging_classes
    }
    pub fn segments(&self) -> impl Iterator<Item = &SegmentConfig> {
        self.segments.values()
    }
    pub fn segment(&self, id: SegmentId) -> Option<&SegmentConfig> {
        self.segments.get(&id)
    }
    pub const fn client_slot_layout(&self) -> &ClientSlotLayout {
        &self.client_slot_layout
    }
    pub const fn segment_registration_failure_policy(&self) -> SegmentRegistrationFailurePolicy {
        self.segment_registration_failure_policy
    }
    pub const fn total_memory_bytes(&self) -> u64 {
        self.total_memory_bytes
    }
    pub fn with_segment_registration_failure_policy(
        mut self,
        policy: SegmentRegistrationFailurePolicy,
    ) -> Self {
        self.segment_registration_failure_policy = policy;
        self
    }
}

/// The segment's minimum object size rounded up to its alignment.
fn rounded_minimum_object(segment: &SegmentConfig) -> u64 {
    let constraints = segment.allocation_constraints();
    round_up_to_alignment(
        constraints.minimum_object_size_bytes(),
        constraints.alignment_bytes(),
    )
}

/// The segment's maximum object size rounded up to its alignment.
fn rounded_maximum_object(segment: &SegmentConfig) -> u64 {
    let constraints = segment.allocation_constraints();
    round_up_to_alignment(
        constraints.maximum_object_size_bytes(),
        constraints.alignment_bytes(),
    )
}

/// Rounds an object size of an admitted segment up to its alignment.
///
/// `SegmentConfig` admission guarantees a power-of-two alignment and a
/// representable `maximum + alignment - 1`, which bounds the rounded minimum
/// too.
fn round_up_to_alignment(bytes: u64, alignment: u64) -> u64 {
    let mask = alignment - 1;
    bytes
        .checked_add(mask)
        .expect("admitted constraints keep rounding representable")
        & !mask
}

/// Rejects slot classes that the segment's allocation constraints make unusable.
///
/// The Manager rounds every admitted object length up to the alignment, so
/// class offsets and strides must be aligned, every slot must hold the rounded
/// minimum object, and the largest slot must hold the rounded maximum object.
/// Alignment is relative to the start of the segment's region.
fn validate_class_constraints(
    segment: &SegmentConfig,
    classes: &[(SizeClassId, SlotClassLayout)],
) -> Result<(), CoreError> {
    let alignment = segment.allocation_constraints().alignment_bytes();
    let minimum = rounded_minimum_object(segment);
    let mut largest = 0;
    for (_, class) in classes {
        if class.offset_within_region() % alignment != 0 || class.stride() % alignment != 0 {
            return Err(CoreError::MisalignedClass(segment.id()));
        }
        if class.slot_capacity() < minimum {
            return Err(CoreError::ClassBelowMinimumObject(segment.id()));
        }
        largest = largest.max(class.slot_capacity());
    }
    if largest < rounded_maximum_object(segment) {
        return Err(CoreError::LargestClassBelowMaximumObject(segment.id()));
    }
    Ok(())
}

/// Rejects a class whose local allocator bookkeeping cannot be represented.
///
/// A local arena keeps one `usize` free-list entry per slot. Class geometry
/// only guarantees that the slot count fits `usize`; the list's byte size must
/// also fit the largest possible allocation. This bounds representability,
/// not available memory.
fn validate_local_bookkeeping(
    region: RegionConfig,
    classes: &[(SizeClassId, SlotClassLayout)],
) -> Result<(), CoreError> {
    let limit = isize::MAX as u64;
    for (_, layout) in classes {
        let bytes = layout
            .slot_count()
            .checked_mul(std::mem::size_of::<usize>() as u64);
        if bytes.is_none_or(|bytes| bytes > limit) {
            return Err(CoreError::LocalClassTooLarge(region.id()));
        }
    }
    Ok(())
}

fn validate_classes(
    region: RegionConfig,
    classes: &[(SizeClassId, SlotClassLayout)],
) -> Result<(), CoreError> {
    for (_, layout) in classes {
        SlotClassLayout::try_new(
            layout.first_slot_index(),
            layout.slot_count(),
            layout.slot_capacity(),
            layout.offset_within_region(),
            layout.stride(),
            region.length(),
        )
        .map_err(|_| CoreError::InvalidClassGeometry(region.id()))?;
    }
    validate_slot_class_layouts(classes)
        .map_err(|_| CoreError::InvalidClassGeometry(region.id()))?;
    // A size class is identified by its slot size: allocation rounds up to
    // the smallest class that fits, and the Manager accepts one capacity
    // report row per slot size.
    let mut capacities = HashSet::with_capacity(classes.len());
    if classes
        .iter()
        .any(|(_, layout)| !capacities.insert(layout.slot_capacity()))
    {
        return Err(CoreError::DuplicateClassCapacity(region.id()));
    }
    Ok(())
}
