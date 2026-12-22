// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::test_support::*;
use super::*;

#[derive(Debug, Eq, PartialEq)]
enum AdmissionError {
    Catalog(CatalogError),
    AllocatorUnavailable,
}

impl From<CatalogError> for AdmissionError {
    fn from(error: CatalogError) -> Self {
        Self::Catalog(error)
    }
}

#[test]
fn metadata_and_placement_queries_are_owned_and_lifecycle_fenced() {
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

    let peer = catalog.peer_metadata(peer_id).unwrap();
    assert_eq!(peer.peer_id(), peer_id);
    assert_eq!(peer.transport_metadata(), &[9, 8, 7]);

    let segment = catalog
        .segment_metadata(SegmentRef::new(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        ))
        .unwrap();
    assert_eq!(
        segment.segment_ref(),
        SegmentRef::new(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
    );
    assert_eq!(segment.region_id(), RegionId::new(110));
    assert_eq!(segment.pool_epoch(), PoolEpoch::INITIAL);
    assert_eq!(segment.memory_type(), MemoryType::CpuDram);
    assert_eq!(
        segment.allocation_authority(),
        AllocationAuthority::NsClient
    );
    assert_eq!(
        segment.allocation_constraints(),
        AllocationConstraints::new(1, 4096, 64)
    );
    assert_eq!(segment.total_capacity(), 4096);
    assert_eq!(segment.transport_metadata(), &[10]);
    assert_eq!(
        catalog.stable_metadata(segment.segment_ref()),
        Ok(StableSegmentMetadata::new(
            PoolEpoch::INITIAL,
            NixlRemoteDescriptor::new(0, 10, MemoryType::CpuDram, REMOTE_AGENT.to_owned()),
            vec![10],
            vec![9, 8, 7],
        ))
    );

    let local = catalog.local_placement_candidates(peer_id, None, 128);
    assert_eq!(local.len(), 1);
    assert_eq!(local[0].segment_ref(), segment.segment_ref());
    assert_eq!(local[0].scope(), PlacementScope::RequesterLocal);
    assert_eq!(local[0].pool_epoch(), PoolEpoch::INITIAL);
    assert_eq!(local[0].memory_type(), MemoryType::CpuDram);
    assert_eq!(
        local[0].allocation_constraints(),
        AllocationConstraints::new(1, 4096, 64)
    );
    assert_eq!(local[0].advisory_capacity(), Some((2304, 4096)));

    let global = catalog.eligible_global_segments(None, 128);
    assert_eq!(global.len(), 1);
    assert_eq!(
        global[0].segment_ref(),
        SegmentRef::new(peer_id, tagged_segment_id(20, AllocationAuthority::Manager),)
    );
    assert_eq!(global[0].scope(), PlacementScope::Global);

    catalog
        .begin_segment_draining(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    assert!(
        catalog
            .local_placement_candidates(peer_id, None, 128)
            .is_empty()
    );
    // Metadata stays readable once the segment is fenced.
    assert_eq!(
        catalog
            .segment_metadata(SegmentRef::new(
                peer_id,
                tagged_segment_id(10, AllocationAuthority::NsClient),
            ))
            .unwrap()
            .pool_epoch(),
        PoolEpoch::INITIAL
    );
}

// Verifies sequenced reports update policy capacity inputs without gating placement.
#[test]
fn newer_capacity_reports_update_free_ratio_inputs_without_gating_placement() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog.register(&local_registration()).unwrap();
    activate_registration(&catalog, peer_id, &[10]);

    let initial = catalog.local_placement_candidates(peer_id, None, 128);
    assert_eq!(initial[0].advisory_capacity(), Some((2304, 4096)));

    let exhausted = report(2, vec![class(1024, 2, 0), class(256, 8, 0)], None);
    let segment_ref = SegmentRef::new(
        peer_id,
        tagged_segment_id(10, AllocationAuthority::NsClient),
    );
    assert_eq!(
        catalog.apply_capacity_report(segment_ref, PoolEpoch::new(2), &exhausted),
        Err(CatalogError::InvalidPoolEpoch)
    );
    assert_eq!(
        catalog.local_placement_candidates(peer_id, None, 128)[0].advisory_capacity(),
        Some((2304, 4096))
    );
    assert_eq!(
        catalog.apply_capacity_report(segment_ref, PoolEpoch::INITIAL, &exhausted),
        Ok(ReportDisposition::Applied)
    );
    // A reported-full segment stays eligible; the report only informs policy.
    let candidates = catalog.local_placement_candidates(peer_id, None, 128);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].segment_ref(), segment_ref);
    assert_eq!(candidates[0].advisory_capacity(), Some((0, 4096)));
    assert!(
        catalog
            .with_validated_local_allocation(segment_ref, PoolEpoch::INITIAL, 128, ok)
            .is_ok()
    );

    assert_eq!(
        catalog.apply_capacity_report(segment_ref, PoolEpoch::INITIAL, &valid_report()),
        Ok(ReportDisposition::IgnoredStale)
    );
    let changed_layout = report(3, vec![class(512, 8, 8)], Some(512));
    assert_eq!(
        catalog.apply_capacity_report(segment_ref, PoolEpoch::INITIAL, &changed_layout),
        Err(CatalogError::ChangedClassLayout)
    );
}

#[test]
fn local_allocation_validation_checks_segment_authority_epoch_length_and_lifecycle() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![
            segment(10, AllocationAuthority::NsClient, valid_report()),
            segment(20, AllocationAuthority::Manager, valid_report()),
        ]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[10, 20]);

    assert!(
        catalog
            .with_validated_local_allocation(
                SegmentRef::new(
                    peer_id,
                    tagged_segment_id(10, AllocationAuthority::NsClient),
                ),
                PoolEpoch::INITIAL,
                128,
                ok,
            )
            .is_ok()
    );
    for (segment_ref, epoch, length, expected) in [
        (
            SegmentRef::new(
                PeerId::new(999),
                tagged_segment_id(10, AllocationAuthority::NsClient),
            ),
            PoolEpoch::INITIAL,
            128,
            CatalogError::UnknownPeer,
        ),
        (
            SegmentRef::new(
                peer_id,
                tagged_segment_id(10, AllocationAuthority::NsClient),
            ),
            PoolEpoch::new(2),
            128,
            CatalogError::InvalidPoolEpoch,
        ),
        (
            SegmentRef::new(
                peer_id,
                tagged_segment_id(10, AllocationAuthority::NsClient),
            ),
            PoolEpoch::INITIAL,
            0,
            CatalogError::InvalidObjectLength,
        ),
        (
            SegmentRef::new(peer_id, tagged_segment_id(20, AllocationAuthority::Manager)),
            PoolEpoch::INITIAL,
            128,
            CatalogError::InvalidAllocationAuthority,
        ),
    ] {
        assert!(matches!(
            catalog.with_validated_local_allocation(segment_ref, epoch, length, ok),
            Err(error) if error == expected
        ));
    }

    catalog
        .begin_segment_draining(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    assert!(matches!(
        catalog.with_validated_local_allocation(
            SegmentRef::new(
                peer_id,
                tagged_segment_id(10, AllocationAuthority::NsClient),
            ),
            PoolEpoch::INITIAL,
            128,
            ok,
        ),
        Err(CatalogError::SegmentUnavailable)
    ));
}

// TODO: Add a same-epoch cross-segment SlotRef rejection test once
// registration represents authoritative slot-index ranges. The catalog API
// currently receives only a trusted SegmentRef and cannot construct that case.

// Verifies rounding a valid maximum length does not overflow in an intermediate sum.
#[test]
fn local_allocation_accepts_the_largest_nonoverflowing_rounded_length() {
    let catalog = ClientCatalog::new();
    let maximum = u64::MAX - 63;
    let peer_id = catalog
        .register(&registration(vec![segment_with_total(
            10,
            AllocationAuthority::NsClient,
            valid_report(),
            PoolEpoch::INITIAL,
            AllocationConstraints::new(1, maximum, 64),
            u64::MAX,
        )]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[10]);

    assert!(
        catalog
            .with_validated_local_allocation(
                SegmentRef::new(
                    peer_id,
                    tagged_segment_id(10, AllocationAuthority::NsClient),
                ),
                PoolEpoch::INITIAL,
                maximum,
                ok,
            )
            .is_ok()
    );
}

#[test]
fn a_matching_requested_memory_type_does_not_exclude_candidates() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![
            segment(10, AllocationAuthority::NsClient, valid_report()),
            segment(20, AllocationAuthority::Manager, valid_report()),
        ]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[10, 20]);

    assert_eq!(
        catalog.local_placement_candidates(peer_id, Some(MemoryType::CpuDram), 128),
        catalog.local_placement_candidates(peer_id, None, 128)
    );
    assert_eq!(
        catalog.eligible_global_segments(Some(MemoryType::CpuDram), 128),
        catalog.eligible_global_segments(None, 128)
    );
}

#[test]
fn local_placement_does_not_wait_for_unrelated_peers() {
    let catalog = Arc::new(ClientCatalog::new());
    let requester = catalog.register(&local_registration()).unwrap();
    let unrelated = catalog.register(&local_registration()).unwrap();
    activate_registration(&catalog, requester, &[10]);
    activate_registration(&catalog, unrelated, &[10]);

    let unrelated_peer = catalog.peer_entry(unrelated).unwrap();
    let unrelated_guard = unrelated_peer.lock().unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let (result_tx, result_rx) = mpsc::channel();
    let query_catalog = Arc::clone(&catalog);
    let query = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        result_tx
            .send(query_catalog.local_placement_candidates(requester, None, 128))
            .unwrap();
    });
    started_rx.recv().unwrap();

    let result = result_rx.recv_timeout(Duration::from_secs(1));
    drop(unrelated_guard);
    query.join().unwrap();

    let candidates = result.expect("local placement waited for an unrelated peer lock");
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].segment_ref().peer_id(), requester);
}

#[test]
fn global_placement_does_not_wait_for_peer_locks() {
    let catalog = Arc::new(ClientCatalog::new());
    let peer_id = catalog
        .register(&registration(vec![segment(
            20,
            AllocationAuthority::Manager,
            valid_report(),
        )]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[20]);

    let peer = catalog.peer_entry(peer_id).unwrap();
    let guard = peer.lock().unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let (result_tx, result_rx) = mpsc::channel();
    let query_catalog = Arc::clone(&catalog);
    let query = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        result_tx
            .send(query_catalog.eligible_global_segments(None, 128))
            .unwrap();
    });
    started_rx.recv().unwrap();

    let result = result_rx.recv_timeout(Duration::from_secs(1));
    drop(guard);
    query.join().unwrap();

    let candidates = result.expect("global placement waited for a peer lock");
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].segment_ref().peer_id(), peer_id);
}

#[test]
fn local_segment_drain_does_not_wait_for_global_candidates() {
    let catalog = Arc::new(ClientCatalog::new());
    let peer_id = catalog.register(&local_registration()).unwrap();
    activate_registration(&catalog, peer_id, &[10]);

    let candidates = catalog.global_candidates.read().unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let (result_tx, result_rx) = mpsc::channel();
    let drain_catalog = Arc::clone(&catalog);
    let drain = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        result_tx
            .send(drain_catalog.begin_segment_draining(
                peer_id,
                tagged_segment_id(10, AllocationAuthority::NsClient),
            ))
            .unwrap();
    });
    started_rx.recv().unwrap();

    let result = result_rx.recv_timeout(Duration::from_secs(1));
    drop(candidates);
    drain.join().unwrap();

    result
        .expect("Local segment drain waited for the Global candidate lock")
        .unwrap();
}

// Verifies Global candidates follow peer and segment availability and come
// sorted by peer and segment, whatever the activation order.
#[test]
fn global_candidates_follow_lifecycle_in_peer_and_segment_order() {
    let catalog = ClientCatalog::new();
    let global = |ids: &[u64]| {
        registration(
            ids.iter()
                .map(|&id| segment(id, AllocationAuthority::Manager, valid_report()))
                .collect(),
        )
    };
    let first = catalog.register(&global(&[30, 20])).unwrap();
    let second = catalog.register(&global(&[40])).unwrap();
    let refs = |catalog: &ClientCatalog| -> Vec<_> {
        catalog
            .eligible_global_segments(None, 128)
            .iter()
            .map(|candidate| {
                let segment_ref = candidate.segment_ref();
                (segment_ref.peer_id(), segment_ref.segment_id().get())
            })
            .collect()
    };

    // A registering peer is no candidate.
    activate_registration(&catalog, second, &[40]);
    assert_eq!(refs(&catalog), vec![(second, 40)]);
    activate_registration(&catalog, first, &[30, 20]);
    assert_eq!(refs(&catalog), vec![(first, 20), (first, 30), (second, 40)]);
    // The length filter still applies.
    assert!(catalog.eligible_global_segments(None, 8192).is_empty());

    catalog
        .begin_segment_draining(first, tagged_segment_id(30, AllocationAuthority::Manager))
        .unwrap();
    assert_eq!(refs(&catalog), vec![(first, 20), (second, 40)]);
    catalog.begin_draining(second).unwrap();
    assert_eq!(refs(&catalog), vec![(first, 20)]);
}

#[test]
fn global_placement_admission_is_authority_and_length_checked() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![
            segment(10, AllocationAuthority::NsClient, valid_report()),
            segment(20, AllocationAuthority::Manager, valid_report()),
        ]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[10, 20]);

    let global = catalog.eligible_global_segments(None, 128);
    assert!(
        catalog
            .with_validated_global_placement(global[0], 128, admitted)
            .is_ok()
    );
    assert_eq!(
        catalog.with_validated_global_placement(global[0], 0, admitted),
        Err(CatalogError::InvalidObjectLength)
    );

    let local = catalog.local_placement_candidates(peer_id, None, 128);
    assert_eq!(
        catalog.with_validated_global_placement(local[0], 128, admitted),
        Err(CatalogError::InvalidAllocationAuthority)
    );
}

// Verifies a selected Global candidate is revalidated after segment draining starts.
#[test]
fn stale_global_candidate_is_rejected_without_running_its_callback() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![segment(
            20,
            AllocationAuthority::Manager,
            valid_report(),
        )]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[20]);
    let candidate = catalog.eligible_global_segments(None, 128)[0];

    catalog
        .begin_segment_draining(peer_id, tagged_segment_id(20, AllocationAuthority::Manager))
        .unwrap();
    let callback_ran = std::cell::Cell::new(false);
    assert_eq!(
        catalog.with_validated_global_placement(candidate, 128, |_| {
            callback_ran.set(true);
            Ok::<_, CatalogError>(())
        }),
        Err(CatalogError::SegmentUnavailable)
    );
    assert!(!callback_ran.get());
}

// Verifies callback errors propagate unchanged and release the catalog guard.
#[test]
fn admission_callback_errors_leave_the_catalog_usable() {
    let catalog = ClientCatalog::new();
    let peer_id = catalog
        .register(&registration(vec![segment(
            20,
            AllocationAuthority::Manager,
            valid_report(),
        )]))
        .unwrap();
    activate_registration(&catalog, peer_id, &[20]);
    let candidate = catalog.eligible_global_segments(None, 128)[0];

    assert_eq!(
        catalog.with_validated_global_placement(candidate, 128, |_| {
            Err::<(), _>(AdmissionError::AllocatorUnavailable)
        }),
        Err(AdmissionError::AllocatorUnavailable)
    );
    assert!(
        catalog
            .with_validated_global_placement(candidate, 128, |_| { Ok::<_, AdmissionError>(()) })
            .is_ok()
    );
    catalog
        .begin_segment_draining(peer_id, tagged_segment_id(20, AllocationAuthority::Manager))
        .unwrap();
}

#[test]
fn guarded_admission_completes_before_segment_draining_begins() {
    let catalog = Arc::new(ClientCatalog::new());
    let peer_id = catalog.register(&local_registration()).unwrap();
    activate_registration(&catalog, peer_id, &[10]);
    let segment_ref = SegmentRef::new(
        peer_id,
        tagged_segment_id(10, AllocationAuthority::NsClient),
    );
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let admission_catalog = Arc::clone(&catalog);
    let admission = std::thread::spawn(move || {
        admission_catalog
            .with_active_segment(segment_ref, PoolEpoch::INITIAL, |_| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                Ok::<_, CatalogError>(())
            })
            .unwrap();
    });
    entered_rx.recv().unwrap();

    let peer = catalog.peer_entry(peer_id).unwrap();
    assert!(matches!(
        peer.try_lock(),
        Err(std::sync::TryLockError::WouldBlock)
    ));

    release_tx.send(()).unwrap();
    admission.join().unwrap();
    catalog
        .begin_segment_draining(
            peer_id,
            tagged_segment_id(10, AllocationAuthority::NsClient),
        )
        .unwrap();
    assert!(matches!(
        catalog.with_active_segment(segment_ref, PoolEpoch::INITIAL, admitted),
        Err(CatalogError::SegmentUnavailable)
    ));
}
