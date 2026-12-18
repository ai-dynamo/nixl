// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Helpers shared by the two owner-side servers: wire identity checks and the served-volume
//! accounting.

use rustc_hash::FxHashSet;

use crate::g3::types::Key;
use crate::peer::protocol::PeerStatus;
use crate::telemetry::{SsdPoolingMetrics, Volume, VolumeTally};

/// `true` if an identity appears twice.
pub(super) fn has_duplicates<'a>(ids: impl Iterator<Item = &'a (String, Vec<u8>)>) -> bool {
    let mut seen = FxHashSet::default();
    for (ns, key) in ids {
        if !seen.insert((ns.as_str(), key.as_slice())) {
            return true;
        }
    }
    false
}

/// Convert a wire identity to a G3 key; `None` if the key is not valid UTF-8.
pub(super) fn key_of(id: &(String, Vec<u8>)) -> Option<Key> {
    std::str::from_utf8(&id.1)
        .ok()
        .map(|k| Key::new(id.0.as_str(), k))
}

/// The served-volume accounting of one peer request: the object lengths and the requester,
/// kept from the request until the reply tells which objects are done.
pub(super) struct Served<'a> {
    metrics: &'a SsdPoolingMetrics,
    kind: Volume,
    requester: String,
    lengths: Vec<u64>,
}

impl<'a> Served<'a> {
    pub(super) fn new(
        metrics: &'a SsdPoolingMetrics,
        kind: Volume,
        requester: &str,
        lengths: impl Iterator<Item = u64>,
    ) -> Self {
        Self {
            metrics,
            kind,
            requester: requester.to_owned(),
            lengths: lengths.filter(|_| metrics.active()).collect(),
        }
    }

    /// Count the objects the reply reports as done, by their length.
    pub(super) fn count(self, status: PeerStatus, results: &[PeerStatus]) {
        let mut tally = VolumeTally::new(self.metrics, self.kind, self.kind);
        if !tally.active() {
            return;
        }
        for (r, &len) in results.iter().zip(&self.lengths) {
            if status == PeerStatus::Success && *r == PeerStatus::Success {
                tally.add_peer(&self.requester, len);
            }
        }
        tally.flush();
    }
}

/// Fences a staging slot if its native disk operation is abandoned.
pub(super) struct NativeSlotGuard {
    pin: crate::staging::pool::SlotPin,
    settled: bool,
}

impl NativeSlotGuard {
    pub fn new(slot: &crate::staging::pool::Slot) -> Self {
        Self {
            pin: slot.pin(),
            settled: false,
        }
    }

    /// Only known native completion permits this slot to return to the pool.
    pub fn settle(mut self) {
        self.settled = true;
    }
}

impl Drop for NativeSlotGuard {
    fn drop(&mut self) {
        if !self.settled {
            self.pin.quarantine();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(ns: &str, key: &[u8]) -> (String, Vec<u8>) {
        (ns.to_owned(), key.to_vec())
    }

    #[test]
    fn duplicates_compare_namespace_and_key() {
        let ids = [id("a", b"k"), id("b", b"k"), id("a", b"j")];
        assert!(!has_duplicates(ids.iter()));
        let ids = [id("a", b"k"), id("b", b"k"), id("a", b"k")];
        assert!(has_duplicates(ids.iter()));
        assert!(!has_duplicates([].iter()));
    }

    #[test]
    fn key_of_rejects_invalid_utf8() {
        assert_eq!(key_of(&id("ns", b"key")), Some(Key::new("ns", "key")));
        assert_eq!(key_of(&id("ns", &[0xff, 0xfe])), None);
    }
}

#[cfg(test)]
mod native_slot_tests {
    use super::*;
    use crate::staging::pool::StagingPool;
    use crate::telemetry::StagingUse;

    #[test]
    fn cancelled_disk_work_quarantines_staging_slot() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(async {
            let pool =
                StagingPool::build(3, 4096, &std::collections::BTreeMap::new(), false).unwrap();
            let cancelled = pool.acquire(StagingUse::Serve, None).await.unwrap();
            let guard = NativeSlotGuard::new(&cancelled);
            drop(guard);
            drop(cancelled);
            assert_eq!(pool.quarantined_slots(), 1);
            let complete = pool.acquire(StagingUse::Serve, None).await.unwrap();
            NativeSlotGuard::new(&complete).settle();
            drop(complete);
            assert_eq!(pool.quarantined_slots(), 1);
            assert_eq!(pool.free_slots(), 2);
        });
    }
}
