// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! On-demand and background eviction of least recently used keys.

use std::cell::Cell;
use std::collections::HashSet;
use std::rc::{Rc, Weak};

use futures_core::future::LocalBoxFuture;

use super::store::TrackedLocalG3;
use crate::events::{KeyChange, KeyChangeObserver, KeyChanges};
use crate::g3::local_g3::ReclamationBatch;
use crate::g3::types::{DeviceId, DeviceStats, Key, Removal, Status};
use crate::placement::keys::{identity_of, key_of_order_id, order_id};
use crate::telemetry;
use crate::types::{EvictionConfig, EvictionPolicy, KeyChangeKind};

/// Keys removed from the local store in one batch (at most).
const EVICT_BATCH: usize = 32;

/// Outcome of [`DiskReclaimer::reclaim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimStatus {
    /// The applicable free-space and contiguous-extent targets were met.
    Reclaimed,
    /// Not enough could be freed.
    NotPossible,
    /// The device or reclamation operation failed.
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvictOutcome {
    Progress,
    Exhausted,
    Failed,
}

/// Frees disk space by evicting keys.
pub trait DiskReclaimer {
    /// Evict least recently used keys of `device_id` (never `protected_keys`) until `bytes`
    /// are free and the low watermark is reached.
    fn reclaim(
        &self,
        device_id: DeviceId,
        bytes: u64,
        protected_keys: HashSet<Key>,
    ) -> LocalBoxFuture<'_, ReclaimStatus>;
    /// Make `total_bytes` free, capped at the usable disk capacity, while ensuring
    /// a contiguous extent of `largest_bytes`. Implementations without batch
    /// support retain the single-object behavior.
    fn reclaim_batch(
        &self,
        device_id: DeviceId,
        _total_bytes: u64,
        largest_bytes: u64,
        protected_keys: HashSet<Key>,
    ) -> LocalBoxFuture<'_, ReclaimStatus> {
        self.reclaim(device_id, largest_bytes, protected_keys)
    }
    /// A store succeeded: start background eviction if a disk is above its high watermark.
    fn kick(&self);
    /// Stop evicting.
    fn close(&self);
}

/// Never evicts.
#[derive(Default)]
pub(crate) struct NoDiskReclaimer;

impl DiskReclaimer for NoDiskReclaimer {
    fn reclaim(&self, _: DeviceId, _: u64, _: HashSet<Key>) -> LocalBoxFuture<'_, ReclaimStatus> {
        Box::pin(async { ReclaimStatus::NotPossible })
    }
    fn kick(&self) {}
    fn close(&self) {}
}

fn low_watermark_free(stats: &DeviceStats, low: f64) -> u64 {
    let kept = (low * stats.data_bytes as f64) as u64;
    stats.data_bytes - kept.min(stats.data_bytes)
}

fn above_high_watermark(stats: &DeviceStats, high: f64) -> bool {
    let used = stats.data_bytes - stats.free_bytes.min(stats.data_bytes);
    stats.data_bytes != 0 && used as f64 > high * stats.data_bytes as f64
}

/// LRU eviction over a [`TrackedLocalG3`].
pub(crate) struct LruDiskReclaimer {
    me: Weak<LruDiskReclaimer>,
    storage: TrackedLocalG3,
    disks: Vec<DeviceId>,
    cfg: EvictionConfig,
    observer: Option<Rc<dyn KeyChangeObserver>>,
    running: Cell<bool>,
    again: Cell<bool>,
    closed: Cell<bool>,
}

impl LruDiskReclaimer {
    /// Reclaimer for `disks` of `storage`; evictions are announced to `observer`.
    pub fn new(
        storage: TrackedLocalG3,
        disks: Vec<DeviceId>,
        cfg: EvictionConfig,
        observer: Option<Rc<dyn KeyChangeObserver>>,
    ) -> Rc<Self> {
        Rc::new_cyclic(|me| Self {
            me: me.clone(),
            storage,
            disks,
            cfg,
            observer,
            running: Cell::new(false),
            again: Cell::new(false),
            closed: Cell::new(false),
        })
    }

    fn disk_stats(&self, device_id: DeviceId) -> Option<DeviceStats> {
        let mut s = self.storage.stats(&[device_id]);
        (s.len() == 1 && s[0].status == Status::Success).then(|| s.remove(0))
    }

    async fn reclaim_impl(
        &self,
        device_id: DeviceId,
        total_bytes: u64,
        bytes: u64,
        protected: HashSet<Key>,
    ) -> ReclaimStatus {
        if self.closed.get() {
            return ReclaimStatus::NotPossible;
        }
        let Some(stats) = self.disk_stats(device_id) else {
            return ReclaimStatus::Failed;
        };
        if bytes > stats.data_bytes {
            return ReclaimStatus::NotPossible;
        }
        let target = total_bytes
            .min(stats.data_bytes)
            .max(low_watermark_free(&stats, self.cfg.low_watermark));
        if (stats.free_bytes < target || !self.storage.can_allocate(device_id, bytes))
            && !self.storage.relieve_pressure(device_id).await
        {
            return ReclaimStatus::Failed;
        }
        let Some(batch) = self.storage.begin_reclamation(device_id) else {
            return ReclaimStatus::Failed;
        };
        let mut skip: HashSet<Vec<u8>> = protected.iter().map(order_id).collect();
        let mut evicted = 0usize;
        let mut previous_free = 0u64;
        let mut last_batch = 0usize;
        let mut bytes_per_key = 0u64;
        let mut failed = false;
        while let Some(stats) = self.disk_stats(device_id) {
            if bytes > stats.data_bytes {
                break; // No eviction can make room for this object.
            }
            let target = total_bytes
                .min(stats.data_bytes)
                .max(low_watermark_free(&stats, self.cfg.low_watermark));
            let projected_free = batch.projected_free_bytes();
            if projected_free >= target && batch.can_allocate(bytes) {
                break;
            }
            if last_batch > 0 && projected_free > previous_free {
                bytes_per_key = (projected_free - previous_free) / last_batch as u64;
            }
            let missing = target.saturating_sub(projected_free);
            let limit = if bytes_per_key == 0 {
                1
            } else {
                (missing.div_ceil(bytes_per_key) as usize).clamp(1, EVICT_BATCH)
            };
            previous_free = projected_free;
            let before = evicted;
            match self
                .evict_batch(&batch, device_id, &mut skip, &mut evicted, limit)
                .await
            {
                EvictOutcome::Progress => {}
                EvictOutcome::Exhausted => break,
                EvictOutcome::Failed => {
                    failed = true;
                    break;
                }
            }
            if self.closed.get() {
                failed = true;
                break;
            }
            last_batch = evicted - before;
        }
        // Finalize even after partial progress, exhausted victims or close. Projected
        // quarantine is never reported as actual free space when publication fails.
        if !batch.finish().await || failed {
            return ReclaimStatus::Failed;
        }
        match self.disk_stats(device_id) {
            Some(s)
                if s.free_bytes >= total_bytes.min(s.data_bytes)
                    && self.storage.can_allocate(device_id, bytes) =>
            {
                ReclaimStatus::Reclaimed
            }
            Some(_) => ReclaimStatus::NotPossible,
            None => ReclaimStatus::Failed,
        }
    }

    async fn evict_batch(
        &self,
        batch: &ReclamationBatch,
        device_id: DeviceId,
        skip: &mut HashSet<Vec<u8>>,
        evicted: &mut usize,
        limit: usize,
    ) -> EvictOutcome {
        let candidates: Vec<Key> = self
            .storage
            .order()
            .borrow_mut()
            .victims(device_id, limit, skip)
            .iter()
            .filter_map(|v| key_of_order_id(v))
            .collect();
        if candidates.is_empty() {
            return EvictOutcome::Exhausted;
        }
        // A key whose store, delete or other eviction is in flight is not evicted now; the
        // lock is held until the REMOVED report is done, so a store of the key that comes
        // later reports after it.
        let (_locks, locked) = self.storage.try_lock_keys(&candidates);
        let mut victims = Vec::with_capacity(candidates.len());
        for (k, free) in candidates.into_iter().zip(locked) {
            if free {
                victims.push(k);
            } else {
                skip.insert(order_id(&k));
            }
        }
        if victims.is_empty() {
            return EvictOutcome::Progress; // Everything was busy; try other keys.
        }
        let removals = victims
            .iter()
            .map(|k| Removal {
                identity: k.clone(),
                device_id,
            })
            .collect();
        let result = self.storage.remove_in_reclamation(batch, removals).await;
        if result.status != Status::Success || result.items.len() != victims.len() {
            return EvictOutcome::Failed;
        }
        let mut removed = Vec::new();
        let mut failed = false;
        for (k, s) in victims.iter().zip(&result.items) {
            match s {
                Status::Success => removed.push(k.clone()),
                Status::NotFound | Status::Busy => {
                    skip.insert(order_id(k));
                }
                _ => {
                    failed = true;
                }
            }
        }
        *evicted += removed.len();
        self.notify_removed(device_id, &removed).await;
        if failed {
            EvictOutcome::Failed
        } else {
            EvictOutcome::Progress
        }
    }

    async fn notify_removed(&self, device_id: DeviceId, removed: &[Key]) {
        let Some(observer) = &self.observer else {
            return;
        };
        if removed.is_empty() {
            return;
        }
        let changes: Vec<KeyChange> = removed
            .iter()
            .map(|k| KeyChange {
                kind: KeyChangeKind::Removed,
                identity: identity_of(k),
                device_id,
                repeated: false,
            })
            .collect();
        // Evictions belong to no batch: their own trace.
        let reclaim = telemetry::Span::new(
            "nixl.ssd_pooling.reclaim",
            &telemetry::Context::default(),
            telemetry::SpanKind::Internal,
            vec![
                telemetry::attr("device", device_id as i64),
                telemetry::attr("keys", changes.len()),
            ],
            &[],
            None,
        );
        let mut trace = telemetry::announce_span(&reclaim.context(), changes.len(), || 0);
        if let Err(e) = observer
            .on_key_changes_traced(KeyChanges::from(changes), &trace.context())
            .await
        {
            tracing::warn!("key removal handling failed: {e}");
            trace.set_error(&e.to_string());
        }
    }

    async fn background_pass(self: Rc<Self>) {
        loop {
            self.again.set(false);
            for &device in &self.disks {
                if self.closed.get() {
                    break;
                }
                if self
                    .disk_stats(device)
                    .is_some_and(|s| above_high_watermark(&s, self.cfg.high_watermark))
                {
                    self.reclaim_impl(device, 0, 0, HashSet::new()).await;
                }
            }
            if !self.again.get() || self.closed.get() {
                break;
            }
        }
        self.running.set(false);
    }
}

impl DiskReclaimer for LruDiskReclaimer {
    fn reclaim(
        &self,
        device_id: DeviceId,
        bytes: u64,
        protected_keys: HashSet<Key>,
    ) -> LocalBoxFuture<'_, ReclaimStatus> {
        Box::pin(self.reclaim_impl(device_id, bytes, bytes, protected_keys))
    }

    fn reclaim_batch(
        &self,
        device_id: DeviceId,
        total_bytes: u64,
        largest_bytes: u64,
        protected_keys: HashSet<Key>,
    ) -> LocalBoxFuture<'_, ReclaimStatus> {
        Box::pin(self.reclaim_impl(device_id, total_bytes, largest_bytes, protected_keys))
    }

    fn kick(&self) {
        if self.closed.get() || self.cfg.low_watermark >= 1.0 {
            return; // A low watermark of 1 means no background reclaiming.
        }
        if self.running.get() {
            self.again.set(true);
            return;
        }
        let Some(me) = self.me.upgrade() else {
            return;
        };
        self.running.set(true);
        match crate::nixl_rt::AgentRuntime::current() {
            Some(rt) => {
                rt.spawn_tracked(me.background_pass());
            }
            None => {
                tokio::task::spawn_local(me.background_pass());
            }
        }
    }

    fn close(&self) {
        self.closed.set(true);
    }
}

/// The reclaimer for the eviction `cfg` (none without a policy or disks).
pub fn make_disk_reclaimer(
    storage: Option<TrackedLocalG3>,
    disks: Vec<DeviceId>,
    cfg: EvictionConfig,
    observer: Option<Rc<dyn KeyChangeObserver>>,
) -> Rc<dyn DiskReclaimer> {
    match storage {
        Some(s) if !disks.is_empty() && cfg.policy == EvictionPolicy::Lru => {
            LruDiskReclaimer::new(s, disks, cfg, observer)
        }
        _ => Rc::new(NoDiskReclaimer),
    }
}
