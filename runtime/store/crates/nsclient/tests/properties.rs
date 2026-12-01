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
use proptest::prelude::*;

const LOCAL_FIRST: u64 = SlotIndex::FIRST_LOCAL.get();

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

fn segment_id(id: u64, authority: AllocationAuthority) -> SegmentId {
    SegmentId::try_new(id, authority).unwrap()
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

fn complete_config(
    staging_count: u64,
    local_count: u64,
    local_class_count: u64,
    manager_count: u64,
    slot_capacity: u64,
) -> NsClientConfig {
    let staging_length = staging_count * slot_capacity;
    // Local class k (from 0) has slots of (k + 1) * slot_capacity bytes, so
    // every local class has a distinct slot size.
    let local_length =
        local_count * slot_capacity * local_class_count * (local_class_count + 1) / 2;
    let manager_length = manager_count * slot_capacity;
    let staging = RegionConfig::try_new(RegionId::new(1), staging_length).unwrap();
    let local = RegionConfig::try_new(RegionId::new(2), local_length).unwrap();
    let manager = RegionConfig::try_new(RegionId::new(3), manager_length).unwrap();
    let local_classes = (0..local_class_count)
        .map(|class_number| {
            (
                SizeClassId::new(u32::try_from(class_number + 1).unwrap()),
                class(
                    LOCAL_FIRST + class_number * local_count,
                    local_count,
                    (class_number + 1) * slot_capacity,
                    local_count * slot_capacity * class_number * (class_number + 1) / 2,
                    (class_number + 1) * slot_capacity,
                    local_length,
                ),
            )
        })
        .collect();
    common::size_class_config(
        staging,
        vec![(
            SizeClassId::new(1),
            class(
                10,
                staging_count,
                slot_capacity,
                0,
                slot_capacity,
                staging_length,
            ),
        )],
        vec![
            segment(10, local, AllocationAuthority::NsClient, local_length),
            segment(20, manager, AllocationAuthority::Manager, manager_length),
        ],
        ClientSlotLayout::try_new(vec![SegmentSlotLayout::new(
            segment_id(10, AllocationAuthority::NsClient),
            SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST), local_count * local_class_count)
                .unwrap(),
            local_classes,
        )])
        .unwrap(),
    )
    .unwrap()
}

proptest! {
    #[test]
    fn region_admission_is_exactly_nonzero(length in any::<u64>()) {
        prop_assert_eq!(RegionConfig::try_new(RegionId::new(1), length).is_ok(), length != 0);
    }

    #[test]
    fn complete_segments_fit_their_regions_and_total_memory_is_their_sum(
        staging_count in 1_u64..=16,
        local_count in 1_u64..=16,
        local_class_count in 1_u64..=4,
        manager_count in 1_u64..=16,
        capacity in 1_u64..=64,
    ) {
        let config = complete_config(staging_count, local_count, local_class_count, manager_count, capacity);
        let mut total = config.staging_region().length();
        for segment in config.segments() {
            prop_assert!(segment.total_capacity_bytes() <= segment.region().length());
            total += segment.region().length();
        }
        prop_assert_eq!(config.total_memory_bytes(), total);
    }

    #[test]
    fn complete_class_geometry_follows_literal_inputs(
        staging_count in 1_u64..=16,
        local_count in 1_u64..=16,
        local_class_count in 1_u64..=4,
        manager_count in 1_u64..=16,
        capacity in 1_u64..=64,
    ) {
        let config = complete_config(staging_count, local_count, local_class_count, manager_count, capacity);
        for segment in config.segments() {
            let Some(SlotGeometry::SizeClasses(classes)) = config.local_layout(segment.id())
            else {
                continue;
            };
            let region = segment.region();
            for (_, class) in classes {
                let byte_end = u128::from(class.offset_within_region())
                    + u128::from(class.slot_count() - 1) * u128::from(class.stride())
                    + u128::from(class.slot_capacity());
                prop_assert!(byte_end <= u128::from(region.length()));
            }
        }
    }

    #[test]
    fn mutating_complete_assigned_ranges_to_overlap_is_rejected_even_with_disjoint_classes(
        count in 1_u64..=16,
        gap in 1_u64..=16,
    ) {
        let second_first = LOCAL_FIRST + 2 * count + gap;
        let initial_local = SegmentSlotLayout::new(
            segment_id(10, AllocationAuthority::NsClient), SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST), count).unwrap(),
            vec![(SizeClassId::new(1), class(LOCAL_FIRST, count, 1, 0, 1, count))],
        );
        let second = SegmentSlotLayout::new(
            segment_id(20, AllocationAuthority::NsClient), SlotIndexRange::try_new(SlotIndex::new(second_first), count).unwrap(),
            vec![(SizeClassId::new(1), class(second_first, count, 1, 0, 1, count))],
        );
        prop_assert!(!initial_local.range().overlaps(second.range()));
        prop_assert!(ClientSlotLayout::try_new(vec![initial_local.clone(), second.clone()]).is_ok());
        let first = SegmentSlotLayout::new(
            initial_local.segment_id(),
            SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST), 2 * count + gap + count).unwrap(),
            initial_local.classes().to_vec(),
        );
        prop_assert!(first.range().overlaps(second.range()));
        prop_assert!(matches!(
            ClientSlotLayout::try_new(vec![first, second]),
            Err(CoreError::OverlappingSlotRanges)
        ));
    }

    #[test]
    fn padding_beyond_actual_region_is_rejected(count in 2_u64..=16, stride in 2_u64..=32) {
        let packed = count;
        let actual_length = packed;
        let staging = RegionConfig::try_new(RegionId::new(1), 1).unwrap();
        let data = RegionConfig::try_new(RegionId::new(2), actual_length).unwrap();
        let padded = class(LOCAL_FIRST, count, 1, 0, stride, (count - 1) * stride + 1);
        let config = common::size_class_config(
            staging,
            vec![(SizeClassId::new(1), class(0, 1, 1, 0, 1, 1))],
            vec![segment(10, data, AllocationAuthority::NsClient, actual_length)],
            ClientSlotLayout::try_new(vec![SegmentSlotLayout::new(
                segment_id(10, AllocationAuthority::NsClient), SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST), count).unwrap(),
                vec![(SizeClassId::new(1), padded)],
            )]).unwrap(),
        );
        prop_assert!(matches!(
            config,
            Err(CoreError::InvalidClassGeometry(region_id)) if region_id == RegionId::new(2)
        ));
    }

    #[test]
    fn classes_are_admitted_exactly_when_they_match_the_allocation_constraints(
        alignment_shift in 0_u32..=6,
        minimum in 1_u64..=200,
        maximum_extra in 0_u64..=200,
        // Capacities are drawn around the rounded bounds so both sides of each
        // bound are exercised; skews are mostly zero so aligned layouts are common.
        capacity_deltas in (-2_i64..=64, -2_i64..=2),
        counts in (1_u64..=2, 1_u64..=2),
        paddings in (0_u64..=2, 0_u64..=2),
        small_offset_units in 0_u64..=4,
        skews in proptest::array::uniform4(prop_oneof![4 => Just(0_u64), 1 => 1_u64..=63]),
    ) {
        let alignment = 1_u64 << alignment_shift;
        let maximum = minimum + maximum_extra;
        let round = |bytes: u64| bytes.div_ceil(alignment) * alignment;
        let near = |bound: u64, delta: i64| bound.saturating_add_signed(delta).max(1);
        let small_capacity = near(round(minimum), capacity_deltas.0);
        let large_capacity = near(round(maximum), capacity_deltas.1);
        let [small_offset_skew, small_stride_skew, large_offset_skew, large_stride_skew] = skews;
        let small_stride = round(small_capacity) + paddings.0 * alignment + small_stride_skew;
        let large_stride = round(large_capacity) + paddings.1 * alignment + large_stride_skew;
        let small_offset = small_offset_units * alignment + small_offset_skew;
        let small_end = small_offset + (counts.0 - 1) * small_stride + small_capacity;
        let large_offset = round(small_end) + large_offset_skew;
        let region_length = 8192;
        let classes = vec![
            (SizeClassId::new(1), class(LOCAL_FIRST, counts.0, small_capacity, small_offset, small_stride, region_length)),
            (SizeClassId::new(2), class(LOCAL_FIRST + 2, counts.1, large_capacity, large_offset, large_stride, region_length)),
        ];
        let staging = RegionConfig::try_new(RegionId::new(1), 1).unwrap();
        let data = RegionConfig::try_new(RegionId::new(2), region_length).unwrap();
        let config = common::size_class_config(
            staging,
            vec![(SizeClassId::new(1), class(0, 1, 1, 0, 1, 1))],
            vec![SegmentConfig::try_new(
                segment_id(10, AllocationAuthority::NsClient), data,
                AllocationConstraints::new(minimum, maximum, alignment), region_length).unwrap()],
            ClientSlotLayout::try_new(vec![SegmentSlotLayout::new(
                segment_id(10, AllocationAuthority::NsClient), SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST), 4).unwrap(),
                classes,
            )]).unwrap(),
        );
        let aligned = [small_offset, small_stride, large_offset, large_stride]
            .iter()
            .all(|value| value % alignment == 0);
        let expected = aligned
            && small_capacity != large_capacity
            && small_capacity.min(large_capacity) >= round(minimum)
            && small_capacity.max(large_capacity) >= round(maximum);
        prop_assert_eq!(config.is_ok(), expected, "{:?}", config.err());
    }
}

#[test]
fn staging_indices_are_not_peer_identity_and_maximum_index_is_admitted() {
    let staging = RegionConfig::try_new(RegionId::new(1), 1).unwrap();
    let manager = RegionConfig::try_new(RegionId::new(2), 1).unwrap();
    let config = common::size_class_config(
        staging,
        vec![(SizeClassId::new(1), class(u64::MAX, 1, 1, 0, 1, 1))],
        vec![segment(10, manager, AllocationAuthority::Manager, 1)],
        ClientSlotLayout::default(),
    );
    assert!(config.is_ok(), "{:?}", config.err());
}

// Buddy allocator.
proptest! {
    #[test]
    fn local_segments_get_a_slot_for_every_block_that_fits(
        alignment_shift in 0_u32..=6,
        minimum in 1_u64..=200,
        maximum_extra in 0_u64..=200,
        capacity in 1_u64..=8192,
    ) {
        let alignment = 1_u64 << alignment_shift;
        let maximum = minimum + maximum_extra;
        let slot_size = |bytes: u64| bytes.max(alignment).next_power_of_two();
        let (smallest, largest) = (slot_size(minimum), slot_size(maximum));
        // Every block of each size that fits is a slot.
        let blocks: u64 = (smallest.ilog2()..=largest.ilog2()).map(|shift| capacity >> shift).sum();
        let id = segment_id(10, AllocationAuthority::NsClient);
        let data = RegionConfig::try_new(RegionId::new(2), 8192).unwrap();
        let segment = SegmentConfig::try_new(id, data, AllocationConstraints::new(minimum, maximum, alignment), capacity).unwrap();
        let config = NsClientConfig::try_new(RegionConfig::try_new(RegionId::new(1), 1).unwrap(), AllocatorConfig::Buddy {
 staging_buffers: 1..=1 }, vec![segment]);
        let expected = if capacity < minimum.div_ceil(alignment) * alignment {
            Err(CoreError::CapacityBelowMinimumObject(id))
        } else if capacity < largest {
            Err(CoreError::CapacityBelowMaximumObject(id))
        } else {
            Ok(blocks)
        };
        prop_assert_eq!(config.map(|config| config.local_layout(id).unwrap().slot_count()), expected);
    }
}
