// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use nixl_store_allocator::SlotClassLayout;
use nixl_store_types::internal::{AllocationAuthority, SegmentId, SizeClassId};

use crate::CoreError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentSlotLayout {
    segment_id: SegmentId,
    classes: Vec<(SizeClassId, SlotClassLayout)>,
}

impl SegmentSlotLayout {
    /// Describes one Local segment before configuration validation.
    ///
    /// `ClientSlotLayout::try_new` checks the segment authority and uniqueness.
    /// `NsClientConfig::try_new` checks class geometry and segment bounds.
    pub fn new(segment_id: SegmentId, classes: Vec<(SizeClassId, SlotClassLayout)>) -> Self {
        Self {
            segment_id,
            classes,
        }
    }

    pub const fn segment_id(&self) -> SegmentId {
        self.segment_id
    }
    pub fn classes(&self) -> &[(SizeClassId, SlotClassLayout)] {
        &self.classes
    }
}

/// Caller-supplied layouts for Local segments. The Manager builds Global layouts.
#[derive(Clone, Debug, Default)]
pub struct ClientSlotLayout {
    segments: HashMap<SegmentId, SegmentSlotLayout>,
}

impl ClientSlotLayout {
    /// Validates that Local segment IDs are nonzero and unique. Empty input
    /// is valid. Configuration admission checks coverage and class geometry.
    pub fn try_new(layouts: Vec<SegmentSlotLayout>) -> Result<Self, CoreError> {
        let mut segments: HashMap<SegmentId, SegmentSlotLayout> =
            HashMap::with_capacity(layouts.len());
        for layout in layouts {
            if layout.segment_id().get() == 0 || segments.contains_key(&layout.segment_id()) {
                return Err(CoreError::DuplicateOrZeroSegmentLayout(layout.segment_id()));
            }
            if layout.segment_id().allocation_authority() != AllocationAuthority::NsClient {
                return Err(CoreError::GlobalSegmentLayout(layout.segment_id()));
            }
            segments.insert(layout.segment_id(), layout);
        }
        Ok(Self { segments })
    }

    pub fn segment(&self, id: SegmentId) -> Option<&SegmentSlotLayout> {
        self.segments.get(&id)
    }
    pub fn segments(&self) -> impl Iterator<Item = &SegmentSlotLayout> {
        self.segments.values()
    }
}
