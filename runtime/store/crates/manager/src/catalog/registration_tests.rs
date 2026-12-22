// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::sync::Arc;

use super::test_support::*;
use super::*;
use nixl_store_types::internal::{SegmentCapacity, SizeClassCapacity};

// Verifies registration normalizes stable metadata and advisory Local capacity.
#[test]
fn registration_normalizes_local_metadata() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog.register(&local_registration()).unwrap();
    let peer = catalog.peer_entry(peer_id).unwrap();
    let peer = peer.lock().unwrap();
    let entry = &peer.segments[&tagged_segment_id(10, AllocationAuthority::NsClient)];

    assert_eq!(peer_id, PeerId::new(1));
    assert_eq!(peer.membership, Membership::Registering);
    assert_eq!(peer.liveness, Liveness::Live);
    assert_eq!(peer.connection.transport_metadata.as_ref(), &[9, 8, 7]);
    assert_eq!(entry.membership, SegmentMembership::Registering);
    assert_eq!(entry.registration.region_id, RegionId::new(110));
    assert_eq!(entry.registration.pool_epoch, PoolEpoch::INITIAL);
    assert_eq!(
        &entry.registration.remote_descriptor,
        &NixlRemoteDescriptor::new(0, 10, MemoryType::CpuDram, REMOTE_AGENT.to_owned())
    );
    assert_eq!(
        entry.registration.allocation_authority,
        AllocationAuthority::NsClient
    );
    assert_eq!(
        entry.registration.allocation_constraints,
        AllocationConstraints::new(1, 4096, 64)
    );
    assert_eq!(entry.registration.total_capacity, 4096);
    assert_eq!(entry.registration.transport_metadata.as_ref(), &[10]);
    let SegmentCapacityState::NsClient {
        by_slot_size,
        advisory_capacity,
        largest_allocatable_extent,
        last_report_seq,
    } = &entry.capacity
    else {
        panic!();
    };
    assert_eq!(*last_report_seq, CapacityReportSeq::new(1));
    assert_eq!(*largest_allocatable_extent, Some(1024));
    assert_eq!((by_slot_size[&256], by_slot_size[&1024]), (8, 2));
    // Five free 256-byte slots and one free 1024-byte slot.
    assert_eq!(*advisory_capacity, (5 * 256 + 1024, 4096));
}

// Verifies size classes whose totals sum to more than the segment are
// accepted, and that free bytes are the sum of the free slots.
#[test]
fn size_classes_may_total_more_than_the_segment() {
    let catalog = ClientCatalog::new();
    let overlapping = report(
        1,
        vec![class(1024, 4, 1), class(512, 8, 2), class(256, 16, 0)],
        Some(1024),
    );
    let peer_id = catalog
        .register(&registration(vec![segment_with_total(
            10,
            AllocationAuthority::NsClient,
            overlapping,
            PoolEpoch::INITIAL,
            AllocationConstraints::new(1, 4096, 64),
            4096,
        )]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[10]);

    let candidates = catalog.local_placement_candidates(peer_id, None, 128);
    assert_eq!(candidates[0].advisory_capacity(), Some((2048, 4096)));
}

// Verifies unusable remote transfer descriptors are rejected at registration.
#[test]
fn registration_rejects_invalid_remote_descriptor() {
    let advertised = |base_address, remote_agent: &str| {
        SegmentInfo::new(
            tagged_segment_id(10, AllocationAuthority::NsClient),
            RegionId::new(110),
            PoolEpoch::INITIAL,
            NixlRemoteDescriptor::new(
                base_address,
                10,
                MemoryType::CpuDram,
                remote_agent.to_owned(),
            ),
            SegmentCapacity::NsClient(valid_report()),
            AllocationConstraints::new(1, 4096, 64),
            4096,
            vec![10],
        )
    };
    assert_eq!(
        ClientCatalog::new().register(&registration(vec![advertised(0x1000, "")])),
        Err(CatalogError::InvalidRemoteDescriptor)
    );
    assert_eq!(
        ClientCatalog::new().register(&registration(vec![advertised(u64::MAX, REMOTE_AGENT)])),
        Err(CatalogError::InvalidRemoteDescriptor)
    );
}

// Verifies new registration accepts only the initial pool epoch.
#[test]
fn registration_requires_initial_pool_epochs() {
    for pool_epoch in [PoolEpoch::new(0), PoolEpoch::new(2), PoolEpoch::new(7)] {
        let request = registration(vec![segment_with(
            10,
            AllocationAuthority::NsClient,
            valid_report(),
            pool_epoch,
            AllocationConstraints::new(1, 4096, 64),
        )]);
        assert_eq!(
            ClientCatalog::new().register(&request),
            Err(CatalogError::InvalidPoolEpoch)
        );
    }
}

// Verifies duplicate segment IDs are rejected.
#[test]
fn registration_rejects_duplicate_segments() {
    let duplicate_segments = registration(vec![
        segment(10, AllocationAuthority::NsClient, valid_report()),
        segment(10, AllocationAuthority::NsClient, valid_report()),
    ]);
    assert_eq!(
        ClientCatalog::new().register(&duplicate_segments),
        Err(CatalogError::DuplicateSegment)
    );
}

// Verifies malformed ranges, alignments, and overflowing round-up are rejected.
#[test]
fn registration_rejects_invalid_allocation_constraints() {
    let invalid = [
        AllocationConstraints::new(0, 4096, 64),
        AllocationConstraints::new(4096, 1, 64),
        AllocationConstraints::new(1, 4096, 0),
        AllocationConstraints::new(1, 4096, 3),
        AllocationConstraints::new(1, u64::MAX, 64),
    ];
    for constraints in invalid {
        let request = registration(vec![segment_with(
            10,
            AllocationAuthority::NsClient,
            valid_report(),
            PoolEpoch::INITIAL,
            constraints,
        )]);
        assert_eq!(
            ClientCatalog::new().register(&request),
            Err(CatalogError::InvalidAllocationConstraints)
        );
    }
}

// Verifies malformed advisory capacity reports are rejected during registration.
#[test]
fn registration_rejects_invalid_local_capacity_reports() {
    let half = u64::MAX / 2;
    let malformed = [
        (report(0, vec![class(256, 4, 4)], Some(256)), 4096),
        (report(1, vec![], None), 4096),
        (
            report(1, vec![SizeClassCapacity::new(0, 1, 1, 0)], Some(0)),
            4096,
        ),
        (
            report(1, vec![SizeClassCapacity::new(256, 0, 0, 0)], None),
            4096,
        ),
        (report(1, vec![class(256, 4, 5)], Some(256)), 4096),
        (
            report(1, vec![SizeClassCapacity::new(256, 4, 3, 1)], Some(256)),
            4096,
        ),
        (
            report(1, vec![class(256, 4, 4), class(256, 4, 4)], Some(256)),
            4096,
        ),
        (report(1, vec![class(256, 4, 4)], None), 4096),
        (
            report(1, vec![SizeClassCapacity::new(u64::MAX, 2, 0, 0)], None),
            u64::MAX,
        ),
        (
            report(
                1,
                vec![
                    SizeClassCapacity::new(half + 1, 1, 1, half + 1),
                    SizeClassCapacity::new(half + 2, 1, 1, half + 2),
                ],
                Some(half + 2),
            ),
            u64::MAX,
        ),
        // One size class larger than the segment.
        (report(1, vec![class(256, 4, 4)], Some(256)), 512),
        // Each size class fits the segment, but their free slots together do not.
        (
            report(1, vec![class(1024, 4, 4), class(512, 8, 8)], Some(1024)),
            4096,
        ),
    ];
    for (report, total_capacity) in malformed {
        assert_eq!(
            ClientCatalog::new().register(&registration(vec![segment_with_total(
                10,
                AllocationAuthority::NsClient,
                report,
                PoolEpoch::INITIAL,
                AllocationConstraints::new(1, 4096, 64),
                total_capacity,
            )])),
            Err(CatalogError::InvalidCapacityReport)
        );
    }
}

// Verifies Manager-owned segment allocation authority is retained as metadata.
#[test]
fn manager_owned_registration_retains_allocation_authority() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![segment(
            10,
            AllocationAuthority::Manager,
            report(0, vec![class(256, 4, 4)], Some(256)),
        )]))
        .unwrap();
    let peer = catalog.peer_entry(peer_id).unwrap();
    assert_eq!(
        peer.lock().unwrap().segments[&tagged_segment_id(10, AllocationAuthority::Manager)]
            .registration
            .allocation_authority,
        AllocationAuthority::Manager
    );
}

// Verifies activation and registration abort enforce the membership state machine.
#[test]
fn registration_activation_and_abort_enforce_membership() {
    let catalog = ClientCatalog::new();
    let activated = catalog.register(&local_registration()).unwrap();
    assert_eq!(
        catalog.activate_peer(activated),
        Err(CatalogError::InvalidMembershipTransition)
    );
    catalog
        .activate_segment(
            activated,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog.activate_peer(activated).unwrap();
    assert_eq!(
        catalog.activate_peer(activated),
        Err(CatalogError::InvalidMembershipTransition)
    );
    assert_eq!(
        catalog.activate_segment(
            activated,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        ),
        Err(CatalogError::InvalidMembershipTransition)
    );
    assert_eq!(
        catalog.abort_registration(activated),
        Err(CatalogError::InvalidMembershipTransition)
    );
    assert_eq!(
        catalog
            .peer_entry(activated)
            .unwrap()
            .lock()
            .unwrap()
            .membership,
        Membership::Active
    );

    let aborted = catalog.register(&local_registration()).unwrap();
    catalog.abort_registration(aborted).unwrap();
    assert!(matches!(
        catalog.peer_entry(aborted),
        Err(CatalogError::UnknownPeer)
    ));
}

// Verifies concurrent registrations receive distinct, nonzero peer IDs.
#[test]
fn concurrent_registrations_receive_unique_peer_ids() {
    let catalog = Arc::new(ClientCatalog::new());
    let workers: Vec<_> = (0..8)
        .map(|_| {
            let catalog = Arc::clone(&catalog);
            std::thread::spawn(move || catalog.register(&local_registration()).unwrap())
        })
        .collect();
    let peer_ids: HashSet<_> = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .collect();

    assert_eq!(peer_ids.len(), 8);
    assert!(peer_ids.iter().all(|peer_id| peer_id.get() != 0));
}

// Verifies aborted and removed peer IDs are never issued again.
#[test]
fn peer_ids_are_not_reused_after_removal() {
    let catalog = ClientCatalog::new();

    let aborted = catalog.register(&local_registration()).unwrap();
    catalog.abort_registration(aborted).unwrap();

    let removed = catalog.register(&local_registration()).unwrap();
    activate_registration(&catalog, removed, &[10]);
    catalog
        .begin_segment_draining(
            removed,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog
        .confirm_segment_drained(
            removed,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog
        .remove_segment(
            removed,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog.begin_draining(removed).unwrap();
    catalog.confirm_drained(removed).unwrap();
    catalog.remove_peer(removed).unwrap();

    let next = catalog.register(&local_registration()).unwrap();
    assert_eq!(aborted, PeerId::new(1));
    assert_eq!(removed, PeerId::new(2));
    assert_eq!(next, PeerId::new(3));
}

// Verifies peer-ID exhaustion returns a typed error without inserting a peer.
#[test]
fn peer_id_exhaustion_returns_an_error() {
    let catalog = ClientCatalog::new();
    catalog.next_peer_id.store(u64::MAX, Ordering::Relaxed);

    assert_eq!(
        catalog.register(&local_registration()),
        Err(CatalogError::PeerIdExhausted)
    );
    assert!(catalog.peers.read().unwrap().is_empty());
}

// Verifies segments can drain independently before peer-wide draining and removal.
#[test]
fn deregistration_orders_draining_segment_and_peer_removal() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![
            segment(10, AllocationAuthority::NsClient, valid_report()),
            segment(
                20,
                AllocationAuthority::Manager,
                report(0, vec![class(256, 4, 4)], Some(256)),
            ),
        ]))
        .unwrap();

    activate_registration(&catalog, peer_id, &[10, 20]);
    assert!(matches!(
        catalog.remove_segment(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        ),
        Err(CatalogError::InvalidMembershipTransition)
    ));
    catalog
        .begin_segment_draining(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    {
        let peer = catalog.peer_entry(peer_id).unwrap();
        let peer = peer.lock().unwrap();
        assert_eq!(peer.membership, Membership::Active);
        assert_eq!(
            peer.segments[&tagged_segment_id(10, AllocationAuthority::NsClient)].membership,
            SegmentMembership::Draining
        );
        assert_eq!(
            peer.segments[&tagged_segment_id(20, AllocationAuthority::Manager)].membership,
            SegmentMembership::Active
        );
    }
    assert_eq!(
        catalog.begin_segment_draining(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        ),
        Err(CatalogError::InvalidMembershipTransition)
    );
    assert!(matches!(
        catalog.remove_segment(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        ),
        Err(CatalogError::SegmentNotDrained)
    ));
    catalog
        .confirm_segment_drained(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog
        .remove_segment(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();

    catalog.begin_draining(peer_id).unwrap();
    assert_eq!(
        catalog.begin_draining(peer_id),
        Err(CatalogError::InvalidMembershipTransition)
    );
    assert_eq!(
        catalog.remove_peer(peer_id),
        Err(CatalogError::SegmentNotDrained)
    );
    assert!(matches!(
        catalog.remove_segment(
            peer_id,
            tagged_segment_id(99, AllocationAuthority::NsClient),
        ),
        Err(CatalogError::UnknownSegment)
    ));

    catalog.confirm_drained(peer_id).unwrap();
    catalog
        .remove_segment(peer_id, tagged_segment_id(20, AllocationAuthority::Manager))
        .unwrap();
    catalog.remove_peer(peer_id).unwrap();
    assert!(matches!(
        catalog.peer_entry(peer_id),
        Err(CatalogError::UnknownPeer)
    ));
}

// Verifies peer draining can take over a segment drain already in progress.
#[test]
fn peer_draining_takes_over_an_in_progress_segment_drain() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![
            segment(10, AllocationAuthority::NsClient, valid_report()),
            segment(
                20,
                AllocationAuthority::Manager,
                report(0, vec![class(256, 4, 4)], Some(256)),
            ),
        ]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[10, 20]);

    catalog
        .begin_segment_draining(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog.begin_draining(peer_id).unwrap();
    {
        let peer = catalog.peer_entry(peer_id).unwrap();
        let peer = peer.lock().unwrap();
        assert_eq!(peer.membership, Membership::Draining);
        assert_eq!(
            peer.segments[&tagged_segment_id(10, AllocationAuthority::NsClient)].membership,
            SegmentMembership::Draining
        );
        assert_eq!(
            peer.segments[&tagged_segment_id(20, AllocationAuthority::Manager)].membership,
            SegmentMembership::Draining
        );
    }
    catalog
        .confirm_segment_drained(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    {
        let peer = catalog.peer_entry(peer_id).unwrap();
        let peer = peer.lock().unwrap();
        assert_eq!(peer.membership, Membership::Draining);
        assert_eq!(
            peer.segments[&tagged_segment_id(10, AllocationAuthority::NsClient)].membership,
            SegmentMembership::Drained
        );
        assert_eq!(
            peer.segments[&tagged_segment_id(20, AllocationAuthority::Manager)].membership,
            SegmentMembership::Draining
        );
    }

    catalog.confirm_drained(peer_id).unwrap();
    catalog
        .remove_segment(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog
        .remove_segment(peer_id, tagged_segment_id(20, AllocationAuthority::Manager))
        .unwrap();
    catalog.remove_peer(peer_id).unwrap();
}

// Catalog removal is gated by membership; it owns no Local capacity claims.
#[test]
fn deregistration_does_not_depend_on_local_capacity_claims() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog.register(&local_registration()).unwrap();
    activate_registration(&catalog, peer_id, &[10]);

    catalog
        .begin_segment_draining(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog
        .confirm_segment_drained(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog
        .remove_segment(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    catalog.begin_draining(peer_id).unwrap();
    catalog.confirm_drained(peer_id).unwrap();
    catalog.remove_peer(peer_id).unwrap();
}
