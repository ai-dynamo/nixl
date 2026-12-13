// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_nsclient::{CoreError, PageSize, RegionConfig, SegmentConfig, SlotIndexRange};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, RegionId, SegmentId, SlotIndex,
};

#[test]
fn region_rejects_zero_length() {
    assert!(RegionConfig::try_new(RegionId::new(1), 0).is_err());
    assert_eq!(
        RegionConfig::try_new(RegionId::new(1), u64::MAX)
            .unwrap()
            .length(),
        u64::MAX
    );
}

#[test]
fn a_huge_page_region_must_be_a_multiple_of_its_page_size() {
    const MIB: u64 = 1 << 20;
    let id = RegionId::new(1);

    let region = RegionConfig::try_with_page_size(id, 4 * MIB, PageSize::Huge2MiB).unwrap();
    assert_eq!(region.page_size(), PageSize::Huge2MiB);
    assert_eq!(
        RegionConfig::try_new(id, 4096).unwrap().page_size(),
        PageSize::Standard
    );
    assert_eq!(
        RegionConfig::try_with_page_size(id, 3 * MIB, PageSize::Huge2MiB),
        Err(CoreError::UnalignedHugePageRegion(id, 3 * MIB, 2 * MIB))
    );
    assert_eq!(
        RegionConfig::try_with_page_size(id, 512 * MIB, PageSize::Huge1GiB),
        Err(CoreError::UnalignedHugePageRegion(
            id,
            512 * MIB,
            1024 * MIB
        ))
    );
}

#[test]
fn segment_rejects_zero_id() {
    let constraints = AllocationConstraints::new(1, 64, 8);

    assert!(
        SegmentConfig::try_new(
            SegmentId::try_new(0, AllocationAuthority::NsClient).unwrap(),
            RegionConfig::try_new(RegionId::new(2), 1024).unwrap(),
            constraints,
            1024,
        )
        .is_err()
    );
}

#[test]
fn segment_authority_comes_from_its_id() {
    for authority in [AllocationAuthority::NsClient, AllocationAuthority::Manager] {
        let segment = SegmentConfig::try_new(
            SegmentId::try_new(10, authority).unwrap(),
            RegionConfig::try_new(RegionId::new(2), 1024).unwrap(),
            AllocationConstraints::new(1, 64, 8),
            1024,
        )
        .unwrap();
        assert_eq!(segment.allocation_authority(), authority);
    }
}

#[test]
fn segment_rejects_invalid_constraints_for_both_authorities() {
    for authority in [AllocationAuthority::NsClient, AllocationAuthority::Manager] {
        for constraints in [
            AllocationConstraints::new(0, 64, 8),
            AllocationConstraints::new(64, 1, 8),
            AllocationConstraints::new(1, 64, 0),
            AllocationConstraints::new(1, 64, 3),
            AllocationConstraints::new(1, u64::MAX, 2),
        ] {
            assert!(
                SegmentConfig::try_new(
                    SegmentId::try_new(10, authority).unwrap(),
                    RegionConfig::try_new(RegionId::new(2), 1024).unwrap(),
                    constraints,
                    1024,
                )
                .is_err()
            );
        }
    }
}

#[test]
fn segment_accepts_alignment_rounding_boundaries() {
    let rounding_boundary = SegmentConfig::try_new(
        SegmentId::try_new(10, AllocationAuthority::Manager).unwrap(),
        RegionConfig::try_new(RegionId::new(2), 1024).unwrap(),
        AllocationConstraints::new(1, u64::MAX - 7, 8),
        1024,
    );
    let maximum_alignment = SegmentConfig::try_new(
        SegmentId::try_new(11, AllocationAuthority::Manager).unwrap(),
        RegionConfig::try_new(RegionId::new(2), 1024).unwrap(),
        AllocationConstraints::new(1, 1 << 63, 1 << 63),
        1024,
    );

    assert!(rounding_boundary.is_ok());
    assert!(maximum_alignment.is_ok());
}

#[test]
fn standalone_segment_accepts_zero_capacity_for_both_authorities() {
    for authority in [AllocationAuthority::NsClient, AllocationAuthority::Manager] {
        assert!(
            SegmentConfig::try_new(
                SegmentId::try_new(10, authority).unwrap(),
                RegionConfig::try_new(RegionId::new(2), 1024).unwrap(),
                AllocationConstraints::new(1, 1, 1),
                0,
            )
            .is_ok()
        );
    }
}

#[test]
fn slot_ranges_use_checked_inclusive_ends() {
    assert!(SlotIndexRange::try_new(SlotIndex::new(0), 0).is_err());
    assert!(SlotIndexRange::try_new(SlotIndex::new(u64::MAX), 2).is_err());

    let last = SlotIndexRange::try_new(SlotIndex::new(u64::MAX), 1).unwrap();
    assert!(last.contains(SlotIndex::new(u64::MAX)));
    assert!(!last.contains(SlotIndex::new(u64::MAX - 1)));

    let left = SlotIndexRange::try_new(SlotIndex::new(10), 2).unwrap();
    let adjacent = SlotIndexRange::try_new(SlotIndex::new(12), 2).unwrap();
    let overlap = SlotIndexRange::try_new(SlotIndex::new(11), 2).unwrap();
    assert!(!left.overlaps(adjacent));
    assert!(left.overlaps(overlap));
}
