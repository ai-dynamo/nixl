// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Process-local bounded deltas for a snapshot of a mapped record arena.
//!
//! The live record slots remain in shared memory. A capture records only the
//! original contents of slots changed after its cutoff; replay starts at slot 0.

use std::collections::BTreeMap;

use super::format::FileRecord;

/// One point-in-time arena view. No existing record is copied at creation.
#[derive(Debug)]
pub(super) struct MappedCapture {
    high_water: usize,
    limit: usize,
    original: BTreeMap<usize, Option<FileRecord>>,
}

impl MappedCapture {
    /// Create a capture over slots below the immutable high-water mark.
    pub(super) fn new(high_water: usize, retention_bytes: usize) -> Self {
        Self {
            high_water,
            limit: retention_bytes / 1024,
            original: BTreeMap::new(),
        }
    }

    /// Reserve a delta before mutating a slot. Repeat mutations preserve its
    /// first pre-cutoff contents, including a slot that was free at cutoff.
    pub(super) fn preserve(&mut self, slot: usize, previous: Option<FileRecord>) -> bool {
        if slot >= self.high_water || self.original.contains_key(&slot) {
            return true;
        }
        if self.original.len() >= self.limit {
            return false;
        }
        self.original.insert(slot, previous);
        true
    }

    /// Resolve one capture slot using its original value when it changed.
    pub(super) fn slot<E>(
        &self,
        slot: usize,
        read_current: impl FnOnce(usize) -> Result<Option<FileRecord>, E>,
    ) -> Result<Option<FileRecord>, E> {
        if let Some(original) = self.original.get(&slot) {
            return Ok(original.clone());
        }
        read_current(slot)
    }

    /// Conservatively reserve space for a batch of changed pre-cutoff slots.
    pub(super) fn can_preserve(&self, count: usize) -> bool {
        self.high_water == 0
            || self
                .original
                .len()
                .checked_add(count)
                .is_some_and(|n| n <= self.limit)
    }

    /// Release at most `limit` deltas after the capture is no longer replayable.
    /// Keep the capture alive and call again until this returns zero.
    pub(super) fn prune(&mut self, limit: usize) -> usize {
        let mut removed = 0;
        while removed < limit && self.original.pop_first().is_some() {
            removed += 1;
        }
        removed
    }

    /// Exclusive arena cursor bound captured without scanning records.
    pub(super) fn high_water(&self) -> usize {
        self.high_water
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g3::types::Key;

    #[test]
    fn preserves_original_through_reuse_and_replay() {
        let a = FileRecord {
            allocation_id: 1,
            identity: Key::new("ns", "a"),
            ..Default::default()
        };
        let b = FileRecord {
            allocation_id: 2,
            identity: Key::new("ns", "b"),
            ..Default::default()
        };
        let mut capture = MappedCapture::new(3, 2048);
        assert!(capture.can_preserve(2));
        assert!(!capture.can_preserve(3));
        assert!(capture.preserve(1, Some(a.clone())));
        assert!(capture.preserve(1, None));
        assert!(capture.preserve(2, None));
        assert!(!capture.preserve(0, Some(b.clone())));
        assert!(capture.preserve(3, None));
        for _ in 0..2 {
            assert_eq!(
                capture.slot(1, |_| Ok::<_, ()>(Some(b.clone()))),
                Ok(Some(a.clone()))
            );
            assert_eq!(capture.slot(2, |_| Ok::<_, ()>(Some(b.clone()))), Ok(None));
            assert_eq!(
                capture.slot(0, |_| Ok::<_, ()>(Some(b.clone()))),
                Ok(Some(b.clone()))
            );
        }
        assert_eq!(capture.high_water(), 3);
        assert_eq!(capture.prune(1), 1);
        assert_eq!(capture.prune(1), 1);
        assert_eq!(capture.prune(1), 0);
    }
}
