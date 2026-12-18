// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Owner-side staging layout of a peer load/store: slot offsets and pipeline groups, with
//! optional per-disk NUMA slabs.
//!
//! Without a NUMA map the located objects are packed linearly at 4096-aligned offsets. With a
//! map every object lives in the slab of its disk at an alignment of `bit_ceil(padded)` (below
//! 2 MiB) or 2 MiB, its footprint rounded up to that alignment, so small values never straddle
//! a hugepage. Groups never cross slabs.

use crate::g3::types::DeviceId;
use crate::staging::pool::{padded, StagingNumaLayout};

/// Hugepage size used as the alignment of large objects.
pub(crate) const HUGE_BYTES: u64 = 2 << 20;

/// Offsets (relative to the slot start) and pipeline groups of the located objects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagingPlan {
    /// Slot offset of each object, in input order.
    pub(crate) offsets: Vec<u64>,
    /// Pipeline groups: indices into the input, in increasing order within a group.
    pub(crate) groups: Vec<Vec<usize>>,
}

/// Alignment of an object inside its slab.
pub(crate) fn slab_alignment(length: u64) -> u64 {
    if length < HUGE_BYTES {
        padded(length)
            .max(1)
            .checked_next_power_of_two()
            .unwrap_or(1 << 63)
    } else {
        HUGE_BYTES
    }
}

/// Bytes an object reserves in its slab: its padded length rounded up to [`slab_alignment`].
pub(crate) fn slab_footprint(length: u64) -> u64 {
    padded(length)
        .checked_next_multiple_of(slab_alignment(length))
        .unwrap_or(u64::MAX)
}

/// Place each `(device, length)` in its disk's slab. `None` when a slab overflows (the owner
/// answers `StagingNoSpace` before any I/O). Offsets are relative to the slot start.
pub(crate) fn assign_disk_slab_offsets(
    layout: &StagingNumaLayout,
    objects: &[(DeviceId, u64)],
) -> Option<Vec<u64>> {
    let mut cursors = vec![0u64; layout.nodes.len().max(1)];
    let mut offsets = Vec::with_capacity(objects.len());
    for &(device, length) in objects {
        let slab = layout.device_slabs.get(&device).copied().unwrap_or(0);
        let cursor = cursors.get_mut(slab)?;
        let start = cursor.next_multiple_of(slab_alignment(length));
        let end = start.checked_add(slab_footprint(length))?;
        if end > layout.slab_bytes {
            return None;
        }
        *cursor = end;
        offsets.push(slab as u64 * layout.slab_bytes + start);
    }
    Some(offsets)
}

/// Offsets and pipeline groups for `objects` in a slot of `slot_bytes`. A group is closed once
/// its cumulative padded length reaches `group_bytes` (the last object may exceed it).
/// `None` if the objects do not fit.
pub(crate) fn plan_staging(
    layout: &StagingNumaLayout,
    slot_bytes: u64,
    group_bytes: u64,
    objects: &[(DeviceId, u64)],
) -> Option<StagingPlan> {
    let group_bytes = group_bytes.max(1);
    let (offsets, slabs): (Vec<u64>, Vec<usize>) = if layout.enabled() {
        let offsets = assign_disk_slab_offsets(layout, objects)?;
        let slabs = objects
            .iter()
            .map(|(d, _)| layout.device_slabs.get(d).copied().unwrap_or(0))
            .collect();
        (offsets, slabs)
    } else {
        let mut offsets = Vec::with_capacity(objects.len());
        let mut cursor = 0u64;
        for &(_, length) in objects {
            offsets.push(cursor);
            cursor = cursor.checked_add(padded(length))?;
        }
        if cursor > slot_bytes {
            return None;
        }
        (offsets, vec![0; objects.len()])
    };
    let slab_count = if layout.enabled() {
        layout.nodes.len()
    } else {
        1
    };
    let mut groups = Vec::new();
    for slab in 0..slab_count {
        let mut current = Vec::new();
        let mut bytes = 0u64;
        for (i, &(_, length)) in objects.iter().enumerate() {
            if slabs[i] != slab {
                continue;
            }
            current.push(i);
            bytes = bytes.saturating_add(padded(length));
            if bytes >= group_bytes {
                groups.push(std::mem::take(&mut current));
                bytes = 0;
            }
        }
        if !current.is_empty() {
            groups.push(current);
        }
    }
    Some(StagingPlan { offsets, groups })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn numa(slab_bytes: u64) -> StagingNumaLayout {
        let mut m = BTreeMap::new();
        m.insert(1u64, 0i32);
        m.insert(2u64, 1i32);
        StagingNumaLayout::new(slab_bytes * 2, &m).unwrap()
    }

    #[test]
    fn alignment_classes() {
        assert_eq!(slab_alignment(1), 4096);
        assert_eq!(slab_alignment(512_000), 512 << 10);
        assert_eq!(slab_footprint(512_000), 512 << 10);
        assert_eq!(slab_footprint(5 << 20), 6 << 20);
        assert_eq!(slab_alignment(2 << 20), HUGE_BYTES);
    }

    #[test]
    fn linear_plan_groups() {
        let l = StagingNumaLayout::default();
        let objs: Vec<(u64, u64)> = (0..5).map(|_| (1, 5000)).collect();
        let p = plan_staging(&l, 1 << 20, 16384, &objs).unwrap();
        assert_eq!(p.offsets, vec![0, 8192, 16384, 24576, 32768]);
        assert_eq!(p.groups, vec![vec![0, 1], vec![2, 3], vec![4]]);
        assert!(plan_staging(&l, 30000, 16384, &objs).is_none());
    }

    #[test]
    fn numa_slabs_and_overflow() {
        let l = numa(4 << 20);
        let objs = vec![(1, 512_000), (2, 512_000), (1, 5 << 20)];
        // 5 MiB takes 6 MiB, which does not fit a 4 MiB slab.
        assert!(plan_staging(&l, 8 << 20, 1 << 20, &objs).is_none());
        let objs = vec![(1, 512_000), (2, 512_000), (1, 100_000)];
        let p = plan_staging(&l, 8 << 20, 1 << 30, &objs).unwrap();
        assert_eq!(p.offsets, vec![0, 4 << 20, 512 << 10]);
        // One group per slab.
        assert_eq!(p.groups, vec![vec![0, 2], vec![1]]);
    }

    #[test]
    fn huge_peer_lengths_do_not_overflow() {
        let l = numa(4 << 20);
        for len in [u64::MAX, u64::MAX - 4095, 1 << 63] {
            assert!(slab_footprint(len) >= 1 << 63);
            assert!(plan_staging(&l, 8 << 20, 1 << 20, &[(1, len)]).is_none());
            let lin = StagingNumaLayout::default();
            assert!(plan_staging(&lin, 1 << 20, 4096, &[(1, len)]).is_none());
        }
    }
}
