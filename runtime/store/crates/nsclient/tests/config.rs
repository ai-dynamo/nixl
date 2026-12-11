// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;

use nixl_store_allocator::SlotClassLayout;
use nixl_store_nsclient::{
    AllocatorConfig, ClientSlotLayout, CoreError, NsClientConfig, RegionConfig, SegmentConfig,
    SegmentSlotLayout, SlotGeometry, SlotIndexRange,
};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, RegionId, SegmentId, SizeClassId, SlotIndex,
};

#[test]
fn client_layout_rejects_overlapping_assigned_ranges_even_with_disjoint_classes() {
    let classes = |first| {
        vec![(
            (SizeClassId::new(1)),
            SlotClassLayout::try_new(SlotIndex::new(first), 1, 64, 0, 64, 64).unwrap(),
        )]
    };
    let a = SegmentSlotLayout::new(
        segment_id(10, AllocationAuthority::NsClient),
        SlotIndexRange::try_new(SlotIndex::new(local_index(10)), 8).unwrap(),
        classes(local_index(10)),
    );
    let b = SegmentSlotLayout::new(
        segment_id(20, AllocationAuthority::NsClient),
        SlotIndexRange::try_new(SlotIndex::new(local_index(17)), 8).unwrap(),
        classes(local_index(24)),
    );

    assert_eq!(
        ClientSlotLayout::try_new(vec![a, b]).unwrap_err(),
        CoreError::OverlappingSlotRanges
    );
}

#[test]
fn complete_mixed_authority_configuration_is_admitted() {
    let config = common::mixed_config();

    assert_eq!(config.segments().count(), 2);
    assert_eq!(config.staging_region().id().get(), 1);
    assert_eq!(config.total_memory_bytes(), 4096);
    assert_eq!(local_count(&config), 1);
    assert!(
        config
            .local_layout(segment_id(20, AllocationAuthority::Manager))
            .is_none()
    );
    assert_eq!(
        config
            .segment(segment_id(20, AllocationAuthority::Manager))
            .unwrap()
            .region()
            .length(),
        2048
    );
}

#[test]
fn multiple_local_segments_are_admitted() {
    let config = common::multiple_local_config();

    assert_eq!(config.segments().count(), 2);
    assert_eq!(local_count(&config), 2);
    assert_eq!(config.total_memory_bytes(), 384);
}

/// Returns how many segments of `config` have a Local slot layout.
fn local_count(config: &NsClientConfig) -> usize {
    config
        .segments()
        .filter(|segment| config.local_layout(segment.id()).is_some())
        .count()
}

/// Returns the size classes of staging.
fn staging_classes(config: &NsClientConfig) -> &[(SizeClassId, SlotClassLayout)] {
    match config.staging_layout() {
        SlotGeometry::SizeClasses(classes) => classes,
        SlotGeometry::Buddy { .. } => panic!("staging uses size classes"),
    }
}

fn class(
    first: u64,
    count: u64,
    capacity: u64,
    offset: u64,
    stride: u64,
    length: u64,
) -> SlotClassLayout {
    SlotClassLayout::try_new(
        SlotIndex::new(first),
        count,
        capacity,
        offset,
        stride,
        length,
    )
    .unwrap()
}

/// A segment with neutral object constraints: a one-byte minimum and maximum at
/// one-byte alignment, which every slot satisfies, so tests that use it are
/// not shaped by object sizes.
fn segment(
    id: u64,
    region: RegionConfig,
    authority: AllocationAuthority,
    capacity: u64,
) -> SegmentConfig {
    SegmentConfig::try_new(
        segment_id(id, authority),
        region,
        AllocationConstraints::new(1, 1, 1),
        capacity,
    )
    .unwrap()
}

fn local_index(offset: u64) -> u64 {
    SlotIndex::FIRST_LOCAL.get() + offset
}

fn segment_id(id: u64, authority: AllocationAuthority) -> SegmentId {
    SegmentId::try_new(id, authority).unwrap()
}

fn layout(
    id: SegmentId,
    first: u64,
    count: u64,
    classes: Vec<(SizeClassId, SlotClassLayout)>,
) -> SegmentSlotLayout {
    SegmentSlotLayout::new(
        id,
        SlotIndexRange::try_new(SlotIndex::new(first), count).unwrap(),
        classes,
    )
}

#[test]
fn admission_rejects_total_memory_overflow() {
    let data = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    let client_layout = || {
        ClientSlotLayout::try_new(vec![layout(
            segment_id(10, AllocationAuthority::NsClient),
            local_index(10),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 64),
            )],
        )])
        .unwrap()
    };
    let config = |staging_length| {
        common::size_class_config(
            RegionConfig::try_new(RegionId::new(1), staging_length).unwrap(),
            vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, staging_length))],
            vec![segment(10, data, AllocationAuthority::NsClient, 64)],
            client_layout(),
        )
    };

    assert_eq!(
        config(u64::MAX - 63).unwrap_err(),
        CoreError::TotalMemoryOverflow
    );
    assert_eq!(
        config(u64::MAX - 64).unwrap().total_memory_bytes(),
        u64::MAX
    );
}

#[test]
fn admission_rejects_layout_coverage_geometry_and_capacity_defects() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    let staging_classes = vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))];
    let data_segment = segment(10, data, AllocationAuthority::NsClient, 64);
    let valid = ClientSlotLayout::try_new(vec![layout(
        segment_id(10, AllocationAuthority::NsClient),
        local_index(10),
        1,
        vec![(
            SizeClassId::new(1),
            class(local_index(10), 1, 64, 0, 64, 64),
        )],
    )])
    .unwrap();

    assert_eq!(
        common::size_class_config(
            staging,
            staging_classes.clone(),
            vec![data_segment],
            ClientSlotLayout::default()
        )
        .unwrap_err(),
        CoreError::MissingSegmentLayout(segment_id(10, AllocationAuthority::NsClient))
    );
    let escaping = ClientSlotLayout::try_new(vec![layout(
        segment_id(10, AllocationAuthority::NsClient),
        local_index(10),
        1,
        vec![(
            SizeClassId::new(1),
            class(local_index(11), 1, 64, 0, 64, 64),
        )],
    )])
    .unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            staging_classes.clone(),
            vec![data_segment],
            escaping
        )
        .unwrap_err(),
        CoreError::ClassOutsideAssignedRange(segment_id(10, AllocationAuthority::NsClient))
    );
    let fake_region_geometry = ClientSlotLayout::try_new(vec![layout(
        segment_id(10, AllocationAuthority::NsClient),
        local_index(10),
        1,
        vec![(
            SizeClassId::new(1),
            class(local_index(10), 1, 64, 64, 64, 128),
        )],
    )])
    .unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            staging_classes.clone(),
            vec![data_segment],
            fake_region_geometry
        )
        .unwrap_err(),
        CoreError::InvalidClassGeometry(RegionId::new(2))
    );
    let oversized = segment(10, data, AllocationAuthority::NsClient, 65);
    assert_eq!(
        common::size_class_config(staging, staging_classes, vec![oversized], valid).unwrap_err(),
        CoreError::SegmentCapacityExceedsRegion(
            segment_id(10, AllocationAuthority::NsClient),
            RegionId::new(2)
        )
    );
}

#[test]
fn local_layout_does_not_match_a_global_segment_with_the_same_numeric_id() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    let classes = vec![(
        SizeClassId::new(1),
        class(local_index(10), 1, 64, 0, 64, 64),
    )];
    assert_eq!(
        common::size_class_config(
            staging,
            vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))],
            vec![segment(10, data, AllocationAuthority::Manager, 64)],
            ClientSlotLayout::try_new(vec![layout(
                segment_id(10, AllocationAuthority::NsClient),
                local_index(10),
                1,
                classes,
            )])
            .unwrap(),
        )
        .unwrap_err(),
        CoreError::UnknownSegmentLayout(segment_id(10, AllocationAuthority::NsClient))
    );
}

#[test]
fn complete_configuration_rejects_a_zero_capacity_global_segment_without_a_layout() {
    let staging = RegionConfig::try_new(RegionId::new(1), 1).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 1).unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            vec![(SizeClassId::new(1), class(0, 1, 1, 0, 1, 1))],
            vec![segment(10, data, AllocationAuthority::Manager, 0)],
            ClientSlotLayout::default(),
        )
        .unwrap_err(),
        CoreError::CapacityBelowMinimumObject(segment_id(10, AllocationAuthority::Manager))
    );
}

#[test]
fn capacity_must_hold_the_rounded_minimum_object_for_both_authorities() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 128).unwrap();
    // A one-byte minimum aligned to 64 bytes needs at least 64 bytes.
    let constraints = AllocationConstraints::new(1, 64, 64);
    for authority in [AllocationAuthority::NsClient, AllocationAuthority::Manager] {
        for (capacity, admitted) in [(63, false), (64, true)] {
            let segment =
                SegmentConfig::try_new(segment_id(10, authority), data, constraints, capacity)
                    .unwrap();
            // The 64-byte slot holds the rounded minimum and maximum object,
            // and the capacity minimum is checked before packing.
            let client_layout = if authority == AllocationAuthority::NsClient {
                ClientSlotLayout::try_new(vec![layout(
                    segment_id(10, authority),
                    local_index(10),
                    1,
                    vec![(
                        SizeClassId::new(1),
                        class(local_index(10), 1, 64, 0, 64, 128),
                    )],
                )])
                .unwrap()
            } else {
                ClientSlotLayout::default()
            };
            let result = common::size_class_config(
                staging,
                vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))],
                vec![segment],
                client_layout,
            );
            if admitted {
                assert!(result.is_ok(), "{authority:?} rejected capacity {capacity}");
            } else {
                assert_eq!(
                    result.unwrap_err(),
                    CoreError::CapacityBelowMinimumObject(segment_id(10, authority)),
                    "{authority:?} admitted capacity {capacity}"
                );
            }
        }
    }
}

#[test]
fn capacity_must_hold_the_rounded_maximum_object() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 128).unwrap();
    // A 100-byte maximum aligned to 16 bytes needs at least 112 bytes in a
    // Local segment; a Global one needs a 128-byte slot for the Manager.
    let constraints = AllocationConstraints::new(1, 100, 16);
    let id = segment_id(10, AllocationAuthority::NsClient);
    let first = local_index(0);
    let client_layout = ClientSlotLayout::try_new(vec![SegmentSlotLayout::new(
        id,
        SlotIndexRange::try_new(SlotIndex::new(first), 1).unwrap(),
        vec![(SizeClassId::new(1), class(first, 1, 112, 0, 112, 128))],
    )])
    .unwrap();
    for (capacity, admitted) in [(111, false), (112, true)] {
        let result = common::size_class_config(
            staging,
            vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))],
            vec![SegmentConfig::try_new(id, data, constraints, capacity).unwrap()],
            client_layout.clone(),
        );
        if admitted {
            assert!(result.is_ok(), "rejected capacity {capacity}");
        } else {
            assert_eq!(
                result.unwrap_err(),
                CoreError::CapacityBelowMaximumObject(id),
                "admitted capacity {capacity}"
            );
        }
    }
}

/// Admits one segment whose constraints round objects to 16 bytes: a one-byte
/// minimum rounds to 16 and a 100-byte maximum rounds to 112.
fn constrained_config(
    classes: Vec<(SizeClassId, SlotClassLayout)>,
) -> Result<NsClientConfig, CoreError> {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 512).unwrap();
    let segment = SegmentConfig::try_new(
        segment_id(10, AllocationAuthority::NsClient),
        data,
        AllocationConstraints::new(1, 100, 16),
        512,
    )
    .unwrap();
    common::size_class_config(
        staging,
        vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))],
        vec![segment],
        ClientSlotLayout::try_new(vec![layout(
            segment_id(10, AllocationAuthority::NsClient),
            local_index(10),
            2,
            classes,
        )])
        .unwrap(),
    )
}

/// A 16-byte class and a 112-byte class, each a single slot.
fn constrained_classes(
    small_capacity: u64,
    large_offset: u64,
    large_capacity: u64,
    large_stride: u64,
) -> Vec<(SizeClassId, SlotClassLayout)> {
    vec![
        (
            SizeClassId::new(1),
            class(local_index(10), 1, small_capacity, 0, 16, 512),
        ),
        (
            SizeClassId::new(2),
            class(
                local_index(11),
                1,
                large_capacity,
                large_offset,
                large_stride,
                512,
            ),
        ),
    ]
}

#[test]
fn local_classes_must_match_segment_allocation_constraints() {
    let segment = segment_id(10, AllocationAuthority::NsClient);
    let rejection = |classes| constrained_config(classes).unwrap_err();
    assert!(constrained_config(constrained_classes(16, 16, 112, 112)).is_ok());
    assert_eq!(
        rejection(constrained_classes(16, 24, 112, 112)),
        CoreError::MisalignedClass(segment),
    );
    assert!(constrained_config(constrained_classes(16, 32, 112, 112)).is_ok());
    assert_eq!(
        rejection(constrained_classes(16, 16, 112, 120)),
        CoreError::MisalignedClass(segment),
    );
    assert!(constrained_config(constrained_classes(16, 16, 112, 128)).is_ok());
    assert_eq!(
        rejection(constrained_classes(15, 16, 112, 112)),
        CoreError::ClassBelowMinimumObject(segment),
    );
    assert_eq!(
        rejection(constrained_classes(16, 16, 111, 112)),
        CoreError::LargestClassBelowMaximumObject(segment),
    );
}

#[test]
fn classes_with_the_same_slot_capacity_are_rejected() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    let same_capacity = |first| {
        vec![
            (SizeClassId::new(1), class(first, 1, 16, 0, 16, 64)),
            (SizeClassId::new(2), class(first + 1, 1, 16, 16, 16, 64)),
        ]
    };
    let distinct_capacity = |first| {
        vec![
            (SizeClassId::new(1), class(first, 1, 16, 0, 16, 64)),
            (SizeClassId::new(2), class(first + 1, 1, 32, 16, 32, 64)),
        ]
    };
    let config = |staging_classes, segment_classes| {
        common::size_class_config(
            staging,
            staging_classes,
            vec![segment(10, data, AllocationAuthority::NsClient, 64)],
            ClientSlotLayout::try_new(vec![layout(
                segment_id(10, AllocationAuthority::NsClient),
                local_index(10),
                2,
                segment_classes,
            )])
            .unwrap(),
        )
    };
    assert_eq!(
        config(same_capacity(0), distinct_capacity(local_index(10))).unwrap_err(),
        CoreError::DuplicateClassCapacity(RegionId::new(1)),
    );
    assert_eq!(
        config(distinct_capacity(0), same_capacity(local_index(10))).unwrap_err(),
        CoreError::DuplicateClassCapacity(RegionId::new(2)),
    );
    assert!(config(distinct_capacity(0), distinct_capacity(local_index(10))).is_ok());
}

/// Slot count whose free list of `usize` entries exceeds `isize::MAX` bytes.
const UNREPRESENTABLE_SLOTS: u64 = (isize::MAX as u64) / (std::mem::size_of::<usize>() as u64) + 1;

/// A configuration with one huge one-byte class in staging or in a segment.
fn huge_class_config(
    staging_count: u64,
    segment_count: u64,
    authority: AllocationAuthority,
) -> Result<NsClientConfig, CoreError> {
    let region_length = 1_u64 << 61;
    let staging = RegionConfig::try_new(RegionId::new(1), region_length).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), region_length).unwrap();
    let client_layout = if authority == AllocationAuthority::NsClient {
        ClientSlotLayout::try_new(vec![layout(
            segment_id(10, authority),
            local_index(10),
            segment_count,
            vec![(
                SizeClassId::new(1),
                class(local_index(10), segment_count, 1, 0, 1, region_length),
            )],
        )])
        .unwrap()
    } else {
        ClientSlotLayout::default()
    };
    common::size_class_config(
        staging,
        vec![(
            SizeClassId::new(1),
            class(0, staging_count, 1, 0, 1, region_length),
        )],
        vec![segment(10, data, authority, segment_count)],
        client_layout,
    )
}

#[test]
fn local_classes_must_have_representable_allocator_bookkeeping() {
    let limit = UNREPRESENTABLE_SLOTS - 1;
    assert_eq!(
        huge_class_config(UNREPRESENTABLE_SLOTS, 1, AllocationAuthority::NsClient).unwrap_err(),
        CoreError::LocalClassTooLarge(RegionId::new(1))
    );
    assert_eq!(
        huge_class_config(1, UNREPRESENTABLE_SLOTS, AllocationAuthority::NsClient).unwrap_err(),
        CoreError::LocalClassTooLarge(RegionId::new(2))
    );
    assert!(huge_class_config(limit, 1, AllocationAuthority::NsClient).is_ok());
    assert!(huge_class_config(1, limit, AllocationAuthority::NsClient).is_ok());
    // Global capacity needs no local layout or free list.
    assert!(huge_class_config(1, UNREPRESENTABLE_SLOTS, AllocationAuthority::Manager).is_ok());
}

#[test]
fn client_layout_rejects_zero_and_duplicate_segment_ids() {
    let range = SlotIndexRange::try_new(SlotIndex::FIRST_LOCAL, 1).unwrap();
    let classes = vec![(
        SizeClassId::new(1),
        class(SlotIndex::FIRST_LOCAL.get(), 1, 1, 0, 1, 1),
    )];
    assert_eq!(
        ClientSlotLayout::try_new(vec![SegmentSlotLayout::new(
            segment_id(0, AllocationAuthority::NsClient),
            range,
            classes
        )])
        .unwrap_err(),
        CoreError::DuplicateOrZeroSegmentLayout(segment_id(0, AllocationAuthority::NsClient))
    );
    let duplicate = |first| {
        SegmentSlotLayout::new(
            segment_id(10, AllocationAuthority::NsClient),
            SlotIndexRange::try_new(SlotIndex::new(first), 1).unwrap(),
            vec![(SizeClassId::new(1), class(first, 1, 1, 0, 1, 1))],
        )
    };
    assert_eq!(
        ClientSlotLayout::try_new(vec![duplicate(local_index(1)), duplicate(local_index(2))])
            .unwrap_err(),
        CoreError::DuplicateOrZeroSegmentLayout(segment_id(10, AllocationAuthority::NsClient)),
    );
}

#[test]
fn admission_rejects_segment_identity_and_layout_coverage_defects() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    let classes = vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))];
    let valid_layout = || {
        ClientSlotLayout::try_new(vec![layout(
            segment_id(10, AllocationAuthority::NsClient),
            local_index(10),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 64),
            )],
        )])
        .unwrap()
    };
    let valid_segment = segment(10, data, AllocationAuthority::NsClient, 64);

    assert_eq!(
        common::size_class_config(
            staging,
            classes.clone(),
            vec![valid_segment, valid_segment],
            valid_layout(),
        )
        .unwrap_err(),
        CoreError::DuplicateSegment(segment_id(10, AllocationAuthority::NsClient)),
    );
    assert_eq!(
        common::size_class_config(
            staging,
            classes.clone(),
            vec![segment(10, staging, AllocationAuthority::NsClient, 64)],
            valid_layout(),
        )
        .unwrap_err(),
        CoreError::SegmentUsesStagingRegion(segment_id(10, AllocationAuthority::NsClient)),
    );
    let shared_region_layouts = ClientSlotLayout::try_new(vec![
        layout(
            segment_id(10, AllocationAuthority::NsClient),
            local_index(10),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 64),
            )],
        ),
        layout(
            segment_id(11, AllocationAuthority::NsClient),
            local_index(11),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(11), 1, 64, 0, 64, 64),
            )],
        ),
    ])
    .unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            classes.clone(),
            vec![
                valid_segment,
                segment(11, data, AllocationAuthority::NsClient, 64),
            ],
            shared_region_layouts,
        )
        .unwrap_err(),
        CoreError::DuplicateSegmentRegion(RegionId::new(2)),
    );
    let unknown_layout = ClientSlotLayout::try_new(vec![
        layout(
            segment_id(10, AllocationAuthority::NsClient),
            local_index(10),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 64),
            )],
        ),
        layout(
            segment_id(99, AllocationAuthority::NsClient),
            local_index(20),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(20), 1, 64, 0, 64, 64),
            )],
        ),
    ])
    .unwrap();
    assert_eq!(
        common::size_class_config(staging, classes, vec![valid_segment], unknown_layout,)
            .unwrap_err(),
        CoreError::UnknownSegmentLayout(segment_id(99, AllocationAuthority::NsClient)),
    );
}

#[test]
fn admission_rejects_invalid_local_class_sets_and_packed_capacity() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 128).unwrap();
    let staging_classes = vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))];
    let packed = ClientSlotLayout::try_new(vec![layout(
        segment_id(10, AllocationAuthority::NsClient),
        local_index(10),
        2,
        vec![(
            SizeClassId::new(1),
            class(local_index(10), 2, 64, 0, 64, 128),
        )],
    )])
    .unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            staging_classes.clone(),
            vec![segment(10, data, AllocationAuthority::NsClient, 100)],
            packed
        )
        .unwrap_err(),
        CoreError::PackedCapacityExceedsSegment(segment_id(10, AllocationAuthority::NsClient)),
    );
    let duplicate_ids = ClientSlotLayout::try_new(vec![layout(
        segment_id(10, AllocationAuthority::NsClient),
        local_index(10),
        2,
        vec![
            (
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 128),
            ),
            (
                SizeClassId::new(1),
                class(local_index(11), 1, 64, 64, 64, 128),
            ),
        ],
    )])
    .unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            staging_classes,
            vec![segment(10, data, AllocationAuthority::NsClient, 128)],
            duplicate_ids
        )
        .unwrap_err(),
        CoreError::InvalidClassGeometry(RegionId::new(2)),
    );
}

#[test]
fn local_padding_requires_the_full_strided_extent() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let staging_classes = vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))];
    for (length, admitted) in [(192, true), (191, false)] {
        let data = RegionConfig::try_new(RegionId::new(2), length).unwrap();
        let client_layout = ClientSlotLayout::try_new(vec![layout(
            segment_id(10, AllocationAuthority::NsClient),
            local_index(10),
            2,
            vec![(
                SizeClassId::new(1),
                class(local_index(10), 2, 64, 0, 128, 192),
            )],
        )])
        .unwrap();
        let config = common::size_class_config(
            staging,
            staging_classes.clone(),
            vec![segment(10, data, AllocationAuthority::NsClient, 128)],
            client_layout,
        );
        if admitted {
            assert!(config.is_ok());
        } else {
            assert_eq!(
                config.unwrap_err(),
                CoreError::InvalidClassGeometry(RegionId::new(2))
            );
        }
    }
}

#[test]
fn staging_geometry_uses_the_admitted_region_length() {
    let staging = RegionConfig::try_new(RegionId::new(1), 191).unwrap();
    let oversized_staging_layout = vec![(SizeClassId::new(1), class(0, 2, 64, 0, 128, 192))];

    assert_eq!(
        common::size_class_config(
            staging,
            oversized_staging_layout,
            vec![],
            ClientSlotLayout::default(),
        )
        .unwrap_err(),
        CoreError::InvalidClassGeometry(RegionId::new(1)),
    );
}

#[test]
fn segment_ranges_with_staging_index_overlap_are_admitted() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let first = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    let second = RegionConfig::try_new(RegionId::new(3), 64).unwrap();
    let client_layout = ClientSlotLayout::try_new(vec![
        layout(
            segment_id(10, AllocationAuthority::NsClient),
            local_index(10),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 64),
            )],
        ),
        layout(
            segment_id(20, AllocationAuthority::NsClient),
            local_index(11),
            1,
            vec![(
                SizeClassId::new(1),
                class(local_index(11), 1, 64, 0, 64, 64),
            )],
        ),
    ])
    .unwrap();
    let config = common::size_class_config(
        staging,
        vec![(
            SizeClassId::new(1),
            class(local_index(10), 1, 64, 0, 64, 64),
        )],
        vec![
            segment(10, first, AllocationAuthority::NsClient, 64),
            segment(20, second, AllocationAuthority::NsClient, 64),
        ],
        client_layout,
    )
    .unwrap();

    assert_eq!(config.segments().count(), 2);
    assert_eq!(
        staging_classes(&config)[0].1.first_slot_index().get(),
        local_index(10)
    );
}

#[test]
fn staging_only_config_accepts_region_zero_and_both_registration_policies() {
    let staging = RegionConfig::try_new(RegionId::new(0), 64).unwrap();
    let classes = vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))];
    let default_config = common::size_class_config(
        staging,
        classes.clone(),
        vec![],
        ClientSlotLayout::default(),
    )
    .unwrap();
    assert_eq!(
        default_config.segment_registration_failure_policy(),
        nixl_store_nsclient::SegmentRegistrationFailurePolicy::ContinueWithoutFailedSegments,
    );
    assert_eq!(default_config.staging_region().id(), RegionId::new(0));
    assert_eq!(default_config.staging_region().length(), 64);

    let fail_startup =
        common::size_class_config(staging, classes, vec![], ClientSlotLayout::default())
            .unwrap()
            .with_segment_registration_failure_policy(
                nixl_store_nsclient::SegmentRegistrationFailurePolicy::FailStartup,
            );
    assert_eq!(
        fail_startup.segment_registration_failure_policy(),
        nixl_store_nsclient::SegmentRegistrationFailurePolicy::FailStartup,
    );
}

#[test]
fn admission_rejects_overlapping_class_index_and_byte_extents() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 128).unwrap();
    let staging_classes = vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))];
    let invalid = |classes| {
        common::size_class_config(
            staging,
            staging_classes.clone(),
            vec![segment(10, data, AllocationAuthority::NsClient, 128)],
            ClientSlotLayout::try_new(vec![layout(
                segment_id(10, AllocationAuthority::NsClient),
                local_index(10),
                2,
                classes,
            )])
            .unwrap(),
        )
        .unwrap_err()
    };

    assert_eq!(
        invalid(vec![
            (
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 128)
            ),
            (
                SizeClassId::new(2),
                class(local_index(10), 1, 64, 64, 64, 128)
            ),
        ]),
        CoreError::InvalidClassGeometry(RegionId::new(2)),
    );
    assert_eq!(
        invalid(vec![
            (
                SizeClassId::new(1),
                class(local_index(10), 1, 64, 0, 64, 128)
            ),
            (
                SizeClassId::new(2),
                class(local_index(11), 1, 64, 32, 64, 128)
            ),
        ]),
        CoreError::InvalidClassGeometry(RegionId::new(2)),
    );
}

#[test]
fn local_layouts_cover_the_high_half_of_the_slot_index_space() {
    let staging = RegionConfig::try_new(RegionId::new(1), 1).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 1).unwrap();
    let id = segment_id(10, AllocationAuthority::NsClient);
    let classes = |first| vec![(SizeClassId::new(1), class(first, 1, 1, 0, 1, 1))];
    assert_eq!(
        ClientSlotLayout::try_new(vec![layout(
            id,
            SlotIndex::FIRST_LOCAL.get() - 1,
            1,
            classes(SlotIndex::FIRST_LOCAL.get() - 1)
        )])
        .unwrap_err(),
        CoreError::LocalSlotRangeTooLow(id),
    );
    // Even a range extending into the Local half cannot start in the Global half.
    assert_eq!(
        ClientSlotLayout::try_new(vec![layout(
            id,
            SlotIndex::FIRST_LOCAL.get() - 1,
            2,
            classes(SlotIndex::FIRST_LOCAL.get())
        )])
        .unwrap_err(),
        CoreError::LocalSlotRangeTooLow(id),
    );
    for first in [SlotIndex::FIRST_LOCAL.get(), u64::MAX] {
        let client_layout =
            ClientSlotLayout::try_new(vec![layout(id, first, 1, classes(first))]).unwrap();
        assert!(
            common::size_class_config(
                staging,
                vec![(SizeClassId::new(1), class(0, 1, 1, 0, 1, 1))],
                vec![segment(10, data, AllocationAuthority::NsClient, 1)],
                client_layout
            )
            .is_ok()
        );
    }
}

#[test]
fn admission_rejects_empty_staging_and_local_class_sets() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    assert_eq!(
        common::size_class_config(staging, vec![], vec![], ClientSlotLayout::default())
            .unwrap_err(),
        CoreError::InvalidClassGeometry(RegionId::new(1)),
    );
    let client_layout = ClientSlotLayout::try_new(vec![layout(
        segment_id(10, AllocationAuthority::NsClient),
        local_index(10),
        1,
        vec![],
    )])
    .unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))],
            vec![segment(10, data, AllocationAuthority::NsClient, 64)],
            client_layout
        )
        .unwrap_err(),
        CoreError::InvalidClassGeometry(RegionId::new(2)),
    );
}

#[test]
fn global_configuration_needs_no_nsclient_slot_layout() {
    let config = common::global_only_config();
    assert_eq!(config.segments().count(), 1);
    assert_eq!(local_count(&config), 0);
    assert_eq!(config.total_memory_bytes(), 3072);
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 64).unwrap();
    assert_eq!(
        common::size_class_config(
            staging,
            vec![(SizeClassId::new(1), class(0, 1, 64, 0, 64, 64))],
            vec![segment(10, data, AllocationAuthority::Manager, 65)],
            ClientSlotLayout::default()
        )
        .unwrap_err(),
        CoreError::SegmentCapacityExceedsRegion(
            segment_id(10, AllocationAuthority::Manager),
            RegionId::new(2)
        ),
    );
}

#[test]
fn client_layout_rejects_global_segment_layouts() {
    let id = segment_id(10, AllocationAuthority::Manager);
    assert_eq!(
        ClientSlotLayout::try_new(vec![layout(
            id,
            SlotIndex::FIRST_LOCAL.get(),
            1,
            vec![(
                SizeClassId::new(1),
                class(SlotIndex::FIRST_LOCAL.get(), 1, 64, 0, 64, 64)
            )]
        )])
        .unwrap_err(),
        CoreError::GlobalSegmentLayout(id),
    );
}

// Buddy allocator.

#[test]
fn local_segments_are_numbered_from_first_local_in_segment_id_order() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let first = RegionConfig::try_new(RegionId::new(2), 128).unwrap();
    let second = RegionConfig::try_new(RegionId::new(3), 192).unwrap();
    let config = NsClientConfig::try_new(
        staging,
        AllocatorConfig::Buddy {
            staging_buffers: 64..=64,
        },
        vec![
            segment(20, second, AllocationAuthority::NsClient, 192),
            segment(10, first, AllocationAuthority::NsClient, 128),
        ],
    )
    .unwrap();

    let first_slot = |id| match config.local_layout(segment_id(id, AllocationAuthority::NsClient)) {
        Some(SlotGeometry::Buddy {
            first_slot_index, ..
        }) => *first_slot_index,
        geometry => panic!("not a buddy Local segment: {geometry:?}"),
    };
    // Segment 10 has 128 one-byte blocks.
    assert_eq!(first_slot(10), SlotIndex::FIRST_LOCAL);
    assert_eq!(first_slot(20), SlotIndex::new(local_index(128)));
}

#[test]
fn capacity_must_hold_one_slot_of_the_largest_size() {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let data = RegionConfig::try_new(RegionId::new(2), 512).unwrap();
    // A 100-byte maximum aligned to 16 bytes is stored in a 128-byte slot.
    let constraints = AllocationConstraints::new(1, 100, 16);
    for authority in [AllocationAuthority::NsClient, AllocationAuthority::Manager] {
        let id = segment_id(10, authority);
        for (capacity, admitted) in [(127, false), (128, true)] {
            let result = NsClientConfig::try_new(
                staging,
                AllocatorConfig::Buddy {
                    staging_buffers: 64..=64,
                },
                vec![SegmentConfig::try_new(id, data, constraints, capacity).unwrap()],
            );
            if admitted {
                assert!(result.is_ok(), "rejected capacity {capacity}");
            } else {
                assert_eq!(
                    result.unwrap_err(),
                    CoreError::CapacityBelowMaximumObject(id),
                    "admitted capacity {capacity}"
                );
            }
        }
    }
    // Four 128-byte blocks, each splittable down to 16 bytes: 4 * 15 blocks.
    let local = segment_id(10, AllocationAuthority::NsClient);
    let segment = SegmentConfig::try_new(local, data, constraints, 512).unwrap();
    let config = NsClientConfig::try_new(
        staging,
        AllocatorConfig::Buddy {
            staging_buffers: 64..=64,
        },
        vec![segment],
    )
    .unwrap();
    assert_eq!(config.local_layout(local).unwrap().slot_count(), 60);
}
