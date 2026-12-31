// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;

use nixl_store_nsclient::frontend::OfferedRegions;
use nixl_store_nsclient::orchestration::{OperationRef, StagingPool};
use nixl_store_nsclient::{
    AllocatorConfig, CoreError, NsClientConfig, NsClientRuntime, PageSize, RegionConfig,
    SegmentConfig, SegmentRegistrationFailurePolicy, SharedMemory,
};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, IpcOperationId, IpcRegionKind, IpcSessionId,
    PeerId, RegionId, SegmentId,
};
use nixl_sys::MemoryRegion;

#[test]
fn global_startup_builds_standalone_registrations_and_manager_snapshot_when_available() {
    let config = common::global_only_config();
    if !common::nixl_available() {
        assert!(matches!(
            NsClientRuntime::start(config, "nixl-unavailable"),
            Err(CoreError::NixlUnavailable)
        ));
        return;
    }

    let core = NsClientRuntime::start(config, "global-startup").unwrap();
    assert_eq!(core.config().total_memory_bytes(), 3072);
    assert_eq!(core.registration_count(), 2);
    assert_eq!(core.staging().memory().size(), 1024);
    let pool = StagingPool::for_core(&core);
    assert_eq!(pool.maximum_length(), 128);
    assert_eq!(core.global_segments().count(), 1);
    let request = core.manager_registration().unwrap();
    assert_eq!(request.segments().len(), 1);
    let info = &request.segments()[0];
    assert!(info.capacity_report().is_none());
    assert_eq!(info.remote_descriptor().remote_agent(), "global-startup");
    assert_ne!(info.remote_descriptor().base_address(), 0);
    core.shutdown().unwrap();
}

#[test]
fn offered_staging_matches_the_staging_pool() {
    if !common::nixl_available() {
        return;
    }

    let core = NsClientRuntime::start(common::global_only_config(), "offered-staging").unwrap();
    let offered = OfferedRegions::for_core(&core).unwrap();
    let [(info, memfd)] = offered.regions() else {
        panic!("expected exactly the staging region");
    };
    assert_eq!(info.kind(), IpcRegionKind::Staging);
    assert_eq!(info.length(), memfd.length());
    assert_eq!(info.length(), core.staging().memory().size() as u64);

    let pool = StagingPool::for_core(&core);
    let operation = OperationRef::new(IpcSessionId::new(1), IpcOperationId::new(1));
    let buffer = pool.acquire(operation, 10).unwrap().unwrap();
    let range = buffer.range();
    assert_eq!(range.region_id(), info.region_id());
    assert_eq!(range.pool_epoch(), info.pool_epoch());
    assert!(range.offset() + range.length() <= info.length());
    pool.release(buffer);
    core.shutdown().unwrap();
}

#[test]
fn offered_regions_include_local_segments() {
    if !common::nixl_available() {
        return;
    }

    let core = NsClientRuntime::start(common::mixed_config(), "offered-local").unwrap();
    let offered = OfferedRegions::for_core(&core).unwrap();
    let [(staging, _), (local, memfd)] = offered.regions() else {
        panic!("expected the staging region and one Local region");
    };
    assert_eq!(staging.kind(), IpcRegionKind::Staging);
    assert_eq!(local.kind(), IpcRegionKind::Local);
    assert_eq!(
        local.region_id(),
        core.local_segment(local_id(10))
            .unwrap()
            .region()
            .config()
            .id()
    );
    assert_eq!(local.length(), 1024);
    assert_eq!(memfd.length(), 1024);
    core.shutdown().unwrap();
}

fn local_id(id: u64) -> SegmentId {
    SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap()
}

fn global_id(id: u64) -> SegmentId {
    SegmentId::try_new(id, AllocationAuthority::Manager).unwrap()
}

fn inode(fd: impl std::os::fd::AsFd) -> u64 {
    rustix::fs::fstat(fd).unwrap().st_ino
}

#[test]
fn mixed_startup_registers_local_global_and_staging() {
    if !common::nixl_available() {
        return;
    }

    let core = NsClientRuntime::start(common::mixed_config(), "mixed-startup").unwrap();
    assert_eq!(core.registration_count(), 3);
    assert_eq!(core.local_segments().count(), 1);
    assert_eq!(core.global_segments().count(), 1);
    let local = core.local_segment(local_id(10)).unwrap();
    assert_ne!(
        inode(local.region().memory().memfd()),
        inode(core.staging().memory().memfd())
    );

    let slots = core.local_slots();
    let before = slots.counts();
    let slot = slots.propose(PeerId::new(1), 60).unwrap();
    assert_eq!(slot.range().region_id(), local.region().config().id());
    assert!(slot.range().offset() + slot.range().length() <= 1024);
    slots.release_unpublished(slot);
    assert_eq!(slots.counts(), before);
    core.shutdown().unwrap();
}

#[test]
fn multiple_local_segments_allocate_independently() {
    if !common::nixl_available() {
        return;
    }

    let core = NsClientRuntime::start(common::multiple_local_config(), "multiple-local").unwrap();
    let slots = core.local_slots();
    let ids = slots.counts().iter().map(|(id, _)| *id).collect::<Vec<_>>();
    assert_eq!(ids, [local_id(10), local_id(20)]);
    let mut held = Vec::new();
    while let Some(slot) = slots.propose(PeerId::new(1), 1) {
        held.push(slot);
    }
    // Every Local segment's slots were handed out, each within its own region.
    for id in [10, 20] {
        let region = core
            .local_segment(local_id(id))
            .unwrap()
            .region()
            .config()
            .id();
        assert!(held.iter().any(|slot| slot.range().region_id() == region));
    }
    for slot in held {
        slots.release_unpublished(slot);
    }
    core.shutdown().unwrap();
}

#[test]
fn manager_registration_leaves_out_local_segments() {
    if !common::nixl_available() {
        return;
    }

    let core = NsClientRuntime::start(common::mixed_config(), "local-not-advertised").unwrap();
    assert_eq!(core.local_segments().count(), 1);
    let request = core.manager_registration().unwrap();
    assert_eq!(request.segments().len(), 1);
    assert_eq!(request.segments()[0].segment_id(), global_id(20));
    core.shutdown().unwrap();
}

/// Whether this host has 2 MiB hugetlb pages, so the huge-page Local
/// segment of `mixed_config_with_huge_local` would not fail.
fn huge_pages_available() -> bool {
    SharedMemory::create_with_page_size(c"probe", 2 << 20, PageSize::Huge2MiB).is_ok()
}

#[test]
fn failed_local_segment_is_left_out_and_not_advertised() {
    let config = common::mixed_config_with_huge_local().with_segment_registration_failure_policy(
        SegmentRegistrationFailurePolicy::ContinueWithoutFailedSegments,
    );
    if !common::nixl_available() || huge_pages_available() {
        return;
    }

    let core = NsClientRuntime::start(config, "failed-local").unwrap();
    assert_eq!(core.local_segments().count(), 0);
    assert_eq!(core.registration_count(), 2);
    assert_eq!(core.registration_failures().len(), 1);
    assert_eq!(core.registration_failures()[0].segment_id(), local_id(10));
    assert!(core.local_slots().counts().is_empty());
    let request = core.manager_registration().unwrap();
    assert_eq!(request.segments().len(), 1);
    assert_eq!(request.segments()[0].segment_id(), global_id(20));
    core.shutdown().unwrap();
}

#[test]
fn fail_startup_on_a_local_segment_fails_startup() {
    // Local 10 and Global 20 register before Local 30 fails, so startup
    // deregisters both before failing.
    let config = common::mixed_config_with_huge_last_local()
        .with_segment_registration_failure_policy(SegmentRegistrationFailurePolicy::FailStartup);
    if !common::nixl_available() || huge_pages_available() {
        return;
    }

    assert!(matches!(
        NsClientRuntime::start(config, "fail-local"),
        Err(CoreError::SegmentRegistration { segment_id, .. }) if segment_id == local_id(30)
    ));
}

#[test]
fn failed_large_buddy_local_segment_is_skipped_before_arena_bookkeeping() {
    if !common::nixl_available() {
        return;
    }

    // 1 PiB of 1 GiB huge pages with 1-byte minimum blocks would fail arena
    // bookkeeping if built before backing memory creation; under
    // ContinueWithoutFailedSegments startup skips the segment instead.
    let huge_length = 1_u64 << 50;
    let staging = RegionConfig::try_new(RegionId::new(1), 1024).unwrap();
    let local = SegmentConfig::try_new(
        local_id(10),
        RegionConfig::try_with_page_size(RegionId::new(2), huge_length, PageSize::Huge1GiB)
            .unwrap(),
        AllocationConstraints::new(1, 1 << 30, 1),
        huge_length,
    )
    .unwrap();
    let global = SegmentConfig::try_new(
        global_id(20),
        RegionConfig::try_new(RegionId::new(3), 2048).unwrap(),
        AllocationConstraints::new(1, 256, 1),
        2048,
    )
    .unwrap();
    let config = NsClientConfig::try_new(
        staging,
        AllocatorConfig::Buddy {
            staging_buffers: 64..=128,
        },
        vec![local, global],
    )
    .unwrap()
    .with_segment_registration_failure_policy(
        SegmentRegistrationFailurePolicy::ContinueWithoutFailedSegments,
    );

    let core = NsClientRuntime::start(config, "skip-huge-buddy-local").unwrap();
    assert_eq!(core.local_segments().count(), 0);
    assert_eq!(core.registration_failures().len(), 1);
    assert_eq!(core.registration_failures()[0].segment_id(), local_id(10));
    assert!(core.local_slots().counts().is_empty());
    core.shutdown().unwrap();
}
