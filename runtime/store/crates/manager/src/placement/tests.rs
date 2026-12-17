// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_types::internal::{AllocationAuthority, SegmentId};

use super::*;

const REQUESTER: u64 = 2;

fn candidate(peer: u64, advisory_capacity: Option<(u64, u64)>) -> PlacementCandidate {
    PlacementCandidate::new(
        SegmentRef::new(
            PeerId::new(peer),
            SegmentId::try_new(peer, AllocationAuthority::Manager).unwrap(),
        ),
        PoolEpoch::INITIAL,
        MemoryType::CpuDram,
        AllocationConstraints::new(1, 1024, 8),
        PlacementScope::Global,
        advisory_capacity,
    )
}

fn peers(candidates: &[PlacementCandidate]) -> Vec<u64> {
    candidates
        .iter()
        .map(|candidate| candidate.segment_ref().peer_id().get())
        .collect()
}

fn order(policy: PlacementPolicy, candidates: Vec<PlacementCandidate>) -> Vec<u64> {
    peers(&policy.order_global_candidates(PeerId::new(REQUESTER), candidates))
}

// LocalFirst prefers requester-hosted Global capacity and randomizes the
// remaining fallback candidates without dropping any.
#[test]
fn local_first_prefers_requester_hosted_global_capacity() {
    let given: Vec<_> = [3, REQUESTER, 1, REQUESTER, 5, 4]
        .into_iter()
        .map(|peer| candidate(peer, None))
        .collect();
    let got = order(PlacementPolicy::LocalFirst, given);
    assert_eq!(got[..2], [REQUESTER, REQUESTER]);
    let mut all = got;
    all.sort_unstable();
    assert_eq!(all, [1, REQUESTER, REQUESTER, 3, 4, 5]);
}

// Verifies FreeRatio ranks by free fraction rather than absolute free bytes,
// and treats a candidate without an advisory report as fully occupied.
#[test]
fn free_ratio_ranks_by_fraction_not_absolute_bytes() {
    let given = vec![
        candidate(1, Some((100, 1_000))),
        candidate(3, None),
        candidate(4, Some((10, 20))),
        candidate(5, Some((300, 10_000))),
    ];
    assert_eq!(order(PlacementPolicy::FreeRatio, given), vec![4, 1, 5, 3]);
}

// Verifies the FreeRatio comparison does not overflow at the top of the u64
// range, where a naive product in u64 would wrap.
#[test]
fn free_ratio_compares_saturated_byte_counts_without_overflow() {
    let given = vec![
        candidate(1, Some((u64::MAX / 4, u64::MAX))),
        candidate(3, Some((u64::MAX / 2, u64::MAX))),
    ];
    assert_eq!(order(PlacementPolicy::FreeRatio, given), vec![3, 1]);
}

// Verifies Random returns a permutation of the candidates, dropping and
// duplicating none, and tolerates an empty list.
#[test]
fn random_permutes_candidates_without_losing_any() {
    let given: Vec<_> = (1..=8).map(|peer| candidate(peer, None)).collect();
    let mut got = order(PlacementPolicy::Random, given);
    got.sort_unstable();
    assert_eq!(got, (1..=8).collect::<Vec<u64>>());
    assert!(
        PlacementPolicy::Random
            .order_global_candidates(PeerId::new(REQUESTER), Vec::new())
            .is_empty()
    );
}

// Verifies LocalityBased brings the requester's own segments to the front and
// keeps the relative order within each group.
#[test]
fn locality_based_prefers_the_requesters_own_segments() {
    let given = vec![
        candidate(3, None),
        candidate(REQUESTER, None),
        candidate(1, None),
        candidate(REQUESTER, None),
    ];
    assert_eq!(
        order(PlacementPolicy::LocalityBased, given),
        vec![REQUESTER, REQUESTER, 3, 1]
    );
}
