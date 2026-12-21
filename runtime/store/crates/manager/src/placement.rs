// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use nixl_store_types::internal::{
    AllocationConstraints, MemoryType, PeerId, PoolEpoch, SegmentRef,
};
use rand::seq::SliceRandom;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PlacementScope {
    RequesterLocal,
    Global,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PlacementCandidate {
    segment_ref: SegmentRef,
    pool_epoch: PoolEpoch,
    memory_type: MemoryType,
    allocation_constraints: AllocationConstraints,
    scope: PlacementScope,
    advisory_capacity: Option<(u64, u64)>,
}

impl PlacementCandidate {
    pub(crate) const fn new(
        segment_ref: SegmentRef,
        pool_epoch: PoolEpoch,
        memory_type: MemoryType,
        allocation_constraints: AllocationConstraints,
        scope: PlacementScope,
        advisory_capacity: Option<(u64, u64)>,
    ) -> Self {
        Self {
            segment_ref,
            pool_epoch,
            memory_type,
            allocation_constraints,
            scope,
            advisory_capacity,
        }
    }

    pub(crate) const fn segment_ref(self) -> SegmentRef {
        self.segment_ref
    }

    pub(crate) const fn pool_epoch(self) -> PoolEpoch {
        self.pool_epoch
    }

    pub(crate) const fn memory_type(self) -> MemoryType {
        self.memory_type
    }

    pub(crate) const fn allocation_constraints(self) -> AllocationConstraints {
        self.allocation_constraints
    }

    pub(crate) const fn scope(self) -> PlacementScope {
        self.scope
    }

    /// Returns advisory `(free, total)` bytes for NSClient-owned capacity.
    pub(crate) const fn advisory_capacity(self) -> Option<(u64, u64)> {
        self.advisory_capacity
    }
}

/// Ordering of eligible Global placement candidates.
#[derive(Clone, Copy, Debug)]
pub enum PlacementPolicy {
    /// Prefer requester-hosted segments; randomize within each tier.
    LocalFirst,
    /// Prefer higher advisory free ratios. Global candidates currently provide none.
    FreeRatio,
    /// Randomize all candidates.
    Random,
    /// Prefer requester-hosted segments without randomizing within each tier.
    LocalityBased,
}

impl PlacementPolicy {
    /// Ranks catalog-filtered Global candidates, most preferred first.
    /// Ordering never removes one, so ManagerService may fall through the
    /// whole list when earlier candidates fail to allocate. The catalog yields
    /// candidates sorted by peer and segment, so policies that keep relative
    /// order are deterministic.
    pub(crate) fn order_global_candidates(
        self,
        requester: PeerId,
        mut candidates: Vec<PlacementCandidate>,
    ) -> Vec<PlacementCandidate> {
        debug_assert!(
            candidates
                .iter()
                .all(|candidate| candidate.scope() == PlacementScope::Global),
            "Global placement cannot rank requester-local eligibility"
        );

        match self {
            // Prefer requester-hosted Global segments, then randomize within
            // that tier and the remote fallback tier.
            Self::LocalFirst => {
                let mut local = 0;
                for index in 0..candidates.len() {
                    if candidates[index].segment_ref().peer_id() == requester {
                        candidates.swap(local, index);
                        local += 1;
                    }
                }
                let (local, remote) = candidates.split_at_mut(local);
                let rng = &mut rand::thread_rng();
                local.shuffle(rng);
                remote.shuffle(rng);
            }
            Self::FreeRatio => candidates.sort_by(|left, right| {
                let ratio = |candidate: &PlacementCandidate| {
                    candidate.advisory_capacity().unwrap_or((0, 1))
                };
                let (left_free, left_total) = ratio(left);
                let (right_free, right_total) = ratio(right);
                // Cross-multiplied in u128 so the comparison needs no division
                // and cannot overflow for u64 byte counts.
                (right_free as u128 * left_total as u128)
                    .cmp(&(left_free as u128 * right_total as u128))
            }),
            Self::Random => candidates.shuffle(&mut rand::thread_rng()),
            Self::LocalityBased => {
                candidates.sort_by_key(|candidate| candidate.segment_ref().peer_id() != requester);
            }
        }
        candidates
    }
}

#[cfg(test)]
mod tests;
