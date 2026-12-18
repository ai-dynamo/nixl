// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! NUMA-preferring round-robin disk order for stores.
use std::collections::HashMap;

/// One disk eligible for placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreDisk {
    /// Device id.
    pub device_id: u64,
    /// Allocation unit in bytes.
    pub unit_bytes: u64,
    /// Minimum logical object length.
    pub min_object_bytes: u64,
    /// Size of the data area: the longest object the disk could ever hold.
    pub data_bytes: u64,
    /// Maximum key length.
    pub max_key_bytes: u32,
    /// NUMA node of the disk, if known.
    pub numa_node: Option<i32>,
}

/// Round-robin disk order, preferring disks on the caller's NUMA node.
pub struct StorePlacement {
    disks: Vec<StoreDisk>,
    next: HashMap<Option<i32>, usize>,
}

fn append_rotated(order: &mut Vec<u64>, disks: &[u64], first: usize) {
    if disks.is_empty() {
        return;
    }
    let start = first % disks.len();
    order.extend(disks[start..].iter().chain(&disks[..start]));
}

impl StorePlacement {
    /// Placement over `disks`.
    pub fn new(disks: Vec<StoreDisk>) -> Self {
        Self {
            disks,
            next: HashMap::new(),
        }
    }

    /// Candidate device order for a store from `numa_node`: disks on that node first (rotated
    /// round robin), then the rest (rotated by the same position). Without a hint, or without
    /// a disk on the hinted node, every disk is in one rotation with a shared counter.
    pub fn candidates(&mut self, numa_node: Option<i32>) -> Vec<u64> {
        let mut preferred = Vec::new();
        let mut fallback = Vec::new();
        for d in &self.disks {
            if numa_node.is_some() && d.numa_node == numa_node {
                preferred.push(d.device_id);
            } else {
                fallback.push(d.device_id);
            }
        }
        let mut order = Vec::with_capacity(self.disks.len());
        if preferred.is_empty() {
            let c = self.next.entry(None).or_insert(0);
            let pos = *c;
            *c = c.wrapping_add(1);
            append_rotated(&mut order, &fallback, pos);
            return order;
        }
        let c = self.next.entry(numa_node).or_insert(0);
        let pos = *c;
        *c = c.wrapping_add(1);
        append_rotated(&mut order, &preferred, pos);
        append_rotated(&mut order, &fallback, pos);
        order
    }

    /// Look up a disk by device id.
    pub fn find(&self, device_id: u64) -> Option<&StoreDisk> {
        self.disks.iter().find(|d| d.device_id == device_id)
    }

    /// All disks.
    pub fn disks(&self) -> &[StoreDisk] {
        &self.disks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disk(id: u64, numa: Option<i32>) -> StoreDisk {
        StoreDisk {
            device_id: id,
            unit_bytes: 4096,
            min_object_bytes: 1,
            data_bytes: u64::MAX,
            max_key_bytes: 256,
            numa_node: numa,
        }
    }

    #[test]
    fn unhinted_rotates_all_disks() {
        let mut p = StorePlacement::new(vec![disk(1, None), disk(2, None), disk(3, None)]);
        assert_eq!(p.candidates(None), vec![1, 2, 3]);
        assert_eq!(p.candidates(None), vec![2, 3, 1]);
        assert_eq!(p.candidates(None), vec![3, 1, 2]);
        assert_eq!(p.candidates(None), vec![1, 2, 3]);
    }

    #[test]
    fn numa_hint_prefers_local_disks_then_the_rest() {
        let mut p = StorePlacement::new(vec![
            disk(1, Some(0)),
            disk(2, Some(1)),
            disk(3, Some(0)),
            disk(4, Some(1)),
        ]);
        assert_eq!(p.candidates(Some(0)), vec![1, 3, 2, 4]);
        assert_eq!(p.candidates(Some(0)), vec![3, 1, 4, 2]);
        // Counters are per node.
        assert_eq!(p.candidates(Some(1)), vec![2, 4, 1, 3]);
    }

    #[test]
    fn hint_without_matching_disk_uses_the_unhinted_counter() {
        let mut p = StorePlacement::new(vec![disk(1, Some(0)), disk(2, Some(0))]);
        assert_eq!(p.candidates(Some(7)), vec![1, 2]);
        assert_eq!(p.candidates(None), vec![2, 1]);
        assert_eq!(p.candidates(Some(7)), vec![1, 2]);
    }

    #[test]
    fn find_and_empty() {
        let p = StorePlacement::new(vec![disk(5, None)]);
        assert_eq!(p.find(5).unwrap().unit_bytes, 4096);
        assert!(p.find(6).is_none());
        assert_eq!(p.disks().len(), 1);
        let mut e = StorePlacement::new(vec![]);
        assert!(e.candidates(Some(0)).is_empty());
        assert!(e.candidates(None).is_empty());
    }
}
