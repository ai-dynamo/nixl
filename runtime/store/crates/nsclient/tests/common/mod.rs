// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use nixl_store_allocator::SlotClassLayout;
use nixl_store_nsclient::{
    AllocatorConfig, ClientSlotLayout, CoreError, NsClientConfig, PageSize, RegionConfig,
    SegmentConfig, SegmentSlotLayout, SlotIndexRange,
};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, RegionId, SegmentId, SizeClassId, SlotIndex,
};

const LOCAL_FIRST: u64 = SlotIndex::FIRST_LOCAL.get();

/// Admits a configuration that lays out staging and the Local segments as
/// size classes.
pub fn size_class_config(
    staging: RegionConfig,
    staging_classes: Vec<(SizeClassId, SlotClassLayout)>,
    segments: Vec<SegmentConfig>,
    client_slot_layout: ClientSlotLayout,
) -> Result<NsClientConfig, CoreError> {
    NsClientConfig::try_new(
        staging,
        AllocatorConfig::SizeClasses {
            staging_classes,
            client_slot_layout,
        },
        segments,
    )
}

pub fn mixed_config() -> NsClientConfig {
    mixed_config_with_local_region(RegionConfig::try_new(RegionId::new(2), 1024).unwrap())
}

/// `mixed_config()` with its Local segment (10) on 2 MiB huge pages: its
/// memory cannot be created on a host with no 2 MiB hugetlb pages.
pub fn mixed_config_with_huge_local() -> NsClientConfig {
    mixed_config_with_local_region(
        RegionConfig::try_with_page_size(RegionId::new(2), 2 << 20, PageSize::Huge2MiB).unwrap(),
    )
}

/// `mixed_config()` plus a Local segment 30 on 2 MiB huge pages, registered
/// last: when its memory cannot be created, Local 10 and Global 20 are
/// already registered.
pub fn mixed_config_with_huge_last_local() -> NsClientConfig {
    let base = mixed_config();
    let huge = segment(
        30,
        RegionConfig::try_with_page_size(RegionId::new(4), 2 << 20, PageSize::Huge2MiB).unwrap(),
        AllocationAuthority::NsClient,
        1024,
    );
    let mut layouts = vec![mixed_local_layout()];
    layouts.push(SegmentSlotLayout::new(
        huge.id(),
        SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST + 8), 1).unwrap(),
        vec![(
            SizeClassId::new(1),
            layout(LOCAL_FIRST + 8, 1, 1024, 0, 1024, 2 << 20),
        )],
    ));
    let mut segments = base.segments().copied().collect::<Vec<_>>();
    segments.push(huge);
    size_class_config(
        *base.staging_region(),
        mixed_staging_classes(),
        segments,
        ClientSlotLayout::try_new(layouts).unwrap(),
    )
    .unwrap()
}

fn mixed_staging_classes() -> Vec<(SizeClassId, SlotClassLayout)> {
    vec![(SizeClassId::new(1), layout(0, 8, 128, 0, 128, 1024))]
}

/// The slot layout of Local segment 10 of `mixed_config()`.
fn mixed_local_layout() -> SegmentSlotLayout {
    SegmentSlotLayout::new(
        SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap(),
        SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST), 8).unwrap(),
        vec![
            (
                SizeClassId::new(1),
                layout(LOCAL_FIRST, 4, 128, 0, 128, 1024),
            ),
            (
                SizeClassId::new(2),
                layout(LOCAL_FIRST + 4, 4, 64, 512, 64, 1024),
            ),
        ],
    )
}

fn mixed_config_with_local_region(local: RegionConfig) -> NsClientConfig {
    let staging = RegionConfig::try_new(RegionId::new(1), 1024).unwrap();
    let global = RegionConfig::try_new(RegionId::new(3), 2048).unwrap();
    let local_segment = SegmentConfig::try_new(
        SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap(),
        local,
        AllocationConstraints::new(1, 128, 1),
        1024,
    )
    .unwrap();
    let global_segment = SegmentConfig::try_new(
        SegmentId::try_new(20, AllocationAuthority::Manager).unwrap(),
        global,
        AllocationConstraints::new(1, 256, 1),
        2048,
    )
    .unwrap();
    size_class_config(
        staging,
        mixed_staging_classes(),
        vec![local_segment, global_segment],
        ClientSlotLayout::try_new(vec![mixed_local_layout()]).unwrap(),
    )
    .unwrap()
}

pub fn global_only_config() -> NsClientConfig {
    let staging = RegionConfig::try_new(RegionId::new(1), 1024).unwrap();
    let global = RegionConfig::try_new(RegionId::new(2), 2048).unwrap();
    let global_segment = SegmentConfig::try_new(
        SegmentId::try_new(20, AllocationAuthority::Manager).unwrap(),
        global,
        AllocationConstraints::new(1, 256, 1),
        2048,
    )
    .unwrap();
    let staging_classes = vec![(
        SizeClassId::new(1),
        SlotClassLayout::try_new(SlotIndex::new(0), 8, 128, 0, 128, 1024).unwrap(),
    )];
    size_class_config(
        staging,
        staging_classes,
        vec![global_segment],
        ClientSlotLayout::default(),
    )
    .unwrap()
}

pub fn multiple_local_config() -> NsClientConfig {
    let staging = RegionConfig::try_new(RegionId::new(1), 64).unwrap();
    let first = RegionConfig::try_new(RegionId::new(2), 128).unwrap();
    let second = RegionConfig::try_new(RegionId::new(3), 192).unwrap();
    let first_segment = segment(10, first, AllocationAuthority::NsClient, 128);
    let second_segment = segment(20, second, AllocationAuthority::NsClient, 192);
    let first_classes = vec![(
        (SizeClassId::new(1)),
        layout(LOCAL_FIRST, 2, 64, 0, 64, 128),
    )];
    let second_classes = vec![(
        (SizeClassId::new(1)),
        layout(LOCAL_FIRST + 2, 3, 64, 0, 64, 192),
    )];
    size_class_config(
        staging,
        vec![((SizeClassId::new(1)), layout(0, 1, 64, 0, 64, 64))],
        vec![first_segment, second_segment],
        ClientSlotLayout::try_new(vec![
            SegmentSlotLayout::new(
                SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap(),
                SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST), 2).unwrap(),
                first_classes,
            ),
            SegmentSlotLayout::new(
                SegmentId::try_new(20, AllocationAuthority::NsClient).unwrap(),
                SlotIndexRange::try_new(SlotIndex::new(LOCAL_FIRST + 2), 3).unwrap(),
                second_classes,
            ),
        ])
        .unwrap(),
    )
    .unwrap()
}

fn layout(
    first: u64,
    count: u64,
    capacity: u64,
    offset: u64,
    stride: u64,
    region_length: u64,
) -> SlotClassLayout {
    SlotClassLayout::try_new(
        SlotIndex::new(first),
        count,
        capacity,
        offset,
        stride,
        region_length,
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
        SegmentId::try_new(id, authority).unwrap(),
        region,
        AllocationConstraints::new(1, 1, 1),
        capacity,
    )
    .unwrap()
}

/// Set to make a NIXL test fail, instead of skipping, when NIXL did not load.
pub const REQUIRE_NIXL: &str = "NIXL_STORE_REQUIRE_NIXL";

/// Whether the NIXL library loaded, so a test can use real NIXL. Panics when
/// it did not and [`REQUIRE_NIXL`] is set.
pub fn nixl_available() -> bool {
    if !nixl_sys::is_stub() {
        return true;
    }
    assert!(
        std::env::var_os(REQUIRE_NIXL).is_none(),
        "{REQUIRE_NIXL} is set, but libnixl_capi.so did not load"
    );
    false
}
