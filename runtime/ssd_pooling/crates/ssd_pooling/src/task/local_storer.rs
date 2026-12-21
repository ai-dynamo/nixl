// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Stores values on the local disks: placement, free-space accounting, eviction on demand,
//! retries and key announcements.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use crate::events::{KeyChange, KeyChangeObserver, KeyChanges};
use crate::g3::local_g3::Transfer;
use crate::g3::types::{DeviceId, Key, RegistrationToken, Removal, Status};
use crate::placement::keys::g3_key;
use crate::placement::store_placement::StorePlacement;
use crate::telemetry::{self, attr, child_span, Context, Detail};
use crate::tracked_g3::{DiskReclaimer, ReclaimStatus, TrackedLocalG3};
use crate::types::{KeyChangeKind, ObjectDescriptor, PresenceResult, QueryStatus};

/// One value to store; `object.buffer` must be set.
#[derive(Debug, Clone, Default)]
pub struct StoreItem {
    /// The object with its source buffer.
    pub object: ObjectDescriptor,
    /// Local-store registration of the region holding the buffer.
    pub registration: RegistrationToken,
    /// NUMA node of that region (stores prefer disks of this node).
    pub numa_node: Option<i32>,
    /// Parent of the `local.store` span (invalid: no spans).
    pub trace: Context,
    /// The object's `key.store` span; its `key.ssd_write` child shares the request's timing.
    pub key_trace: Context,
    /// Name of that per-key span; empty: `key.ssd_write`.
    pub key_span: &'static str,
}

#[derive(Default)]
struct Progress {
    identity: Key,
    candidates: Vec<DeviceId>,
    next: usize,
    existing: bool,
    reserved: u64,
    done: bool,
    excluded: HashSet<DeviceId>,
    fragmented: HashSet<DeviceId>,
    other_failure: bool,
    isolated_retry: HashSet<DeviceId>,
}

struct Run {
    items: Vec<StoreItem>,
    progress: Vec<Progress>,
    results: Vec<PresenceResult>,
    free: HashMap<DeviceId, u64>,
    failed: HashSet<DeviceId>,
    reclaims: HashMap<DeviceId, u32>,
    /// The `local.store` span of the whole store.
    span: telemetry::Span,
}

/// Evictions per disk and `store` call before the disk is given up.
const MAX_RECLAIMS: u32 = 3;

/// `LocalStorer` — stores batches on the local disks. Agent thread only.
pub struct LocalStorer {
    storage: Option<TrackedLocalG3>,
    self_name: String,
    placement: RefCell<StorePlacement>,
    observer: Option<Rc<dyn KeyChangeObserver>>,
    reclaimer: Rc<dyn DiskReclaimer>,
}

impl LocalStorer {
    /// Storer over `storage` (without storage or disks every store fails).
    pub fn new(
        storage: Option<TrackedLocalG3>,
        self_name: impl Into<String>,
        placement: StorePlacement,
        reclaimer: Rc<dyn DiskReclaimer>,
        observer: Option<Rc<dyn KeyChangeObserver>>,
    ) -> Self {
        Self {
            storage,
            self_name: self_name.into(),
            placement: RefCell::new(placement),
            observer,
            reclaimer,
        }
    }

    /// Whether there is anything to store on.
    fn available(&self) -> bool {
        self.storage.is_some() && !self.placement.borrow().disks().is_empty()
    }

    /// Store `items`; one result per item in order (SUCCESS carries this agent's name).
    pub async fn store(&self, items: Vec<StoreItem>) -> Vec<PresenceResult> {
        let mut run = Run {
            progress: items
                .iter()
                .map(|i| Progress {
                    identity: g3_key(&i.object.identity()),
                    ..Default::default()
                })
                .collect(),
            results: vec![PresenceResult::default(); items.len()],
            items,
            free: HashMap::new(),
            failed: HashSet::new(),
            reclaims: HashMap::new(),
            span: telemetry::Span::none(),
        };
        // An item without a source buffer is an error, not an empty value.
        for (p, item) in run.progress.iter_mut().zip(&run.items) {
            p.done = item.object.buffer.is_none();
        }
        if !self.available() || run.items.is_empty() {
            return run.results; // Without disks every object is ERROR.
        }
        // Until its announcement is done, no other task changes these keys on the disks: a
        // store of a key that an eviction or a delete is removing waits for that report, and the
        // report of this store comes after the removal it followed.
        let identities = run.progress.iter().map(|p| p.identity.clone()).collect();
        let _locks = match &self.storage {
            Some(s) => s.lock_keys(identities).await,
            None => return run.results,
        };
        self.prepare(&mut run);
        self.read_free_space(&mut run);
        let items = &run.items;
        run.span = child_span(
            Detail::Chunk,
            "local.store",
            &items[0].trace,
            || {
                vec![
                    attr("items", items.len()),
                    attr(
                        "bytes",
                        telemetry::sum_bytes(items.iter(), |i| {
                            i.object.buffer.map_or(0, |b| b.length)
                        }),
                    ),
                ]
            },
            None,
        );
        loop {
            self.make_room(&mut run).await;
            let round = self.assign_round(&mut run);
            if round.is_empty() || !self.store_round(&mut run, &round).await {
                break;
            }
            if run
                .progress
                .iter()
                .any(|p| !p.done && !p.fragmented.is_empty())
            {
                self.recheck_space(&mut run, true);
            }
        }
        run.span.end();
        self.notify_stored(&mut run).await;
        if run.results.iter().any(|r| r.status == QueryStatus::Success) {
            self.reclaimer.kick(); // The stores may have filled a disk above its high watermark.
        }
        run.results
    }

    async fn notify_stored(&self, run: &mut Run) {
        let Some(observer) = &self.observer else {
            return;
        };
        let mut changes = Vec::new();
        let mut indices = Vec::new();
        for (i, p) in run.progress.iter().enumerate() {
            if run.results[i].status == QueryStatus::Success {
                changes.push(KeyChange {
                    kind: KeyChangeKind::Stored,
                    identity: run.items[i].object.identity(),
                    device_id: p.candidates[p.next],
                    repeated: p.existing,
                });
                indices.push(i);
            }
        }
        if changes.is_empty() {
            return;
        }
        let repeated = changes.iter().filter(|c| c.repeated).count();
        let mut span = telemetry::announce_span(&run.items[0].trace, changes.len(), || repeated);
        let announced = observer
            .on_key_changes_traced(KeyChanges::from(changes), &span.context())
            .await;
        if let Err(e) = announced {
            tracing::warn!("key change handling failed: {e}");
            span.set_error(&e.to_string());
            for &i in &indices {
                self.finish(run, i, QueryStatus::Error);
            }
            self.undo_stores(run, &indices, observer).await;
        }
    }

    /// A store whose announcement failed is `ERROR`: take the values this call wrote off the
    /// disk, so that no value stays that the metadata does not know (a delete without hints
    /// could not find it). A key that was readable before the call keeps its value. The
    /// announcement may have reached the metadata or the callback although it reported a
    /// failure, so each removed key is announced `REMOVED` (best effort, logged).
    async fn undo_stores(
        &self,
        run: &Run,
        indices: &[usize],
        observer: &Rc<dyn KeyChangeObserver>,
    ) {
        let Some(storage) = &self.storage else {
            return;
        };
        let fresh: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| !run.progress[i].existing)
            .collect();
        if fresh.is_empty() {
            return;
        }
        let removals = fresh
            .iter()
            .map(|&i| {
                let p = &run.progress[i];
                Removal {
                    identity: p.identity.clone(),
                    device_id: p.candidates[p.next],
                }
            })
            .collect();
        let result = storage.remove(removals).await;
        if result.status != Status::Success || result.items.len() != fresh.len() {
            tracing::warn!(
                "undoing stores after a failed announcement: {:?}",
                result.status
            );
            return;
        }
        let mut changes = Vec::new();
        for (&i, s) in fresh.iter().zip(&result.items) {
            if *s == Status::Success {
                changes.push(KeyChange {
                    kind: KeyChangeKind::Removed,
                    identity: run.items[i].object.identity(),
                    device_id: run.progress[i].candidates[run.progress[i].next],
                    repeated: false,
                });
            } else {
                tracing::warn!("a stored value could not be taken back: {s:?}");
            }
        }
        if changes.is_empty() {
            return;
        }
        if let Err(e) = observer.on_key_changes(KeyChanges::from(changes)).await {
            tracing::warn!("key removal handling failed: {e}");
        }
    }

    fn prepare(&self, run: &mut Run) {
        let Some(storage) = &self.storage else {
            return;
        };
        let keys: Vec<Key> = run.progress.iter().map(|p| p.identity.clone()).collect();
        // locate() reports readable healthy disks; G3 re-checks the index when storing.
        let mut lookup = telemetry::index_lookup_span(&run.items[0].trace, keys.len());
        let located = storage.locate(&keys);
        lookup.set("located", || {
            telemetry::Value::Int(located.iter().filter(|d| !d.is_empty()).count() as i64)
        });
        drop(lookup);
        let mut placement = self.placement.borrow_mut();
        for (i, p) in run.progress.iter_mut().enumerate() {
            match located.get(i).and_then(|d| d.first()) {
                Some(&device) => {
                    p.existing = true;
                    p.candidates = vec![device];
                }
                None => {
                    let length = run.items[i].object.buffer.map_or(0, |b| b.length);
                    p.candidates = placement
                        .candidates(run.items[i].numa_node)
                        .into_iter()
                        .filter(|&id| {
                            placement.find(id).is_some_and(|d| {
                                length >= d.min_object_bytes
                                    && length <= d.data_bytes
                                    && run.items[i].object.key.len() <= d.max_key_bytes as usize
                            })
                        })
                        .collect();
                }
            }
        }
    }

    fn read_free_space(&self, run: &mut Run) {
        let Some(storage) = &self.storage else {
            return;
        };
        let ids: Vec<DeviceId> = self
            .placement
            .borrow()
            .disks()
            .iter()
            .map(|d| d.device_id)
            .collect();
        run.failed.extend(ids.iter().copied());
        for s in storage.stats(&ids) {
            if s.status == Status::Success {
                run.free.insert(s.device_id, s.free_bytes);
                run.failed.remove(&s.device_id);
            } else {
                run.failed.insert(s.device_id);
            }
        }
    }

    fn allocation_bytes(&self, run: &Run, index: usize, device: DeviceId) -> u64 {
        let length = run.items[index].object.buffer.map_or(0, |b| b.length);
        let unit = self
            .placement
            .borrow()
            .find(device)
            .map_or(1, |d| d.unit_bytes.max(1));
        length.div_ceil(unit) * unit
    }

    fn fits_somewhere(&self, run: &Run, index: usize) -> bool {
        let p = &run.progress[index];
        p.candidates[p.next.min(p.candidates.len())..]
            .iter()
            .any(|&device| {
                !p.excluded.contains(&device)
                    && !run.failed.contains(&device)
                    && run
                        .free
                        .get(&device)
                        .is_some_and(|&f| f >= self.allocation_bytes(run, index, device))
            })
    }

    fn reclaim_candidate(run: &Run, index: usize) -> Option<usize> {
        run.progress[index]
            .candidates
            .iter()
            .position(|c| !run.failed.contains(c))
    }

    fn refresh_free_space(&self, run: &mut Run, device: DeviceId, reopen: bool) -> bool {
        let Some(storage) = &self.storage else {
            return false;
        };
        let stats = storage.stats(&[device]);
        if stats.len() != 1 || stats[0].status != Status::Success {
            run.failed.insert(device);
            return false;
        }
        let old = run.free.get(&device).copied().unwrap_or(0);
        let freed = stats[0].free_bytes > old;
        run.free.insert(device, stats[0].free_bytes);
        if freed || reopen {
            for p in &mut run.progress {
                p.excluded.remove(&device);
                p.fragmented.remove(&device);
            } // Evictions may have made a previously full extent available.
        }
        freed || reopen
    }

    async fn make_room(&self, run: &mut Run) {
        // Bytes missing per disk, and the items that wait for room there.
        let mut needed: BTreeMap<DeviceId, (u64, u64)> = BTreeMap::new();
        let mut waiting: BTreeMap<DeviceId, Vec<usize>> = BTreeMap::new();
        for i in 0..run.progress.len() {
            let p = &run.progress[i];
            if p.done || p.existing || self.fits_somewhere(run, i) {
                continue;
            }
            if let Some(target) = Self::reclaim_candidate(run, i) {
                let device = p.candidates[target];
                let bytes = self.allocation_bytes(run, i, device);
                needed
                    .entry(device)
                    .and_modify(|(total, largest)| {
                        *total = total.saturating_add(bytes);
                        *largest = (*largest).max(bytes);
                    })
                    .or_insert((bytes, bytes));
                waiting.entry(device).or_default().push(i);
            }
        }
        if needed.is_empty() {
            return;
        }
        // Never evict what this call stores or reads.
        let protected: HashSet<Key> = run.progress.iter().map(|p| p.identity.clone()).collect();
        for (device, (total, largest)) in needed {
            let n = run.reclaims.entry(device).or_default();
            *n += 1;
            if *n > MAX_RECLAIMS {
                continue;
            }
            // The total is a free-space target, not a single allocation.
            let status = self
                .reclaimer
                .reclaim_batch(device, total, largest, protected.clone())
                .await;
            if status == ReclaimStatus::Failed {
                run.failed.insert(device);
                continue;
            }
            if !self.refresh_free_space(run, device, status == ReclaimStatus::Reclaimed) {
                continue; // Nothing was freed.
            }
            for &index in &waiting[&device] {
                let p = &mut run.progress[index];
                p.next = p
                    .candidates
                    .iter()
                    .position(|&c| c == device)
                    .unwrap_or(p.candidates.len());
            }
        }
    }

    fn assign_round(&self, run: &mut Run) -> Vec<usize> {
        let mut round = Vec::new();
        let mut isolated = HashSet::new();
        let order = if run
            .progress
            .iter()
            .any(|p| !p.done && !p.isolated_retry.is_empty())
        {
            let mut order: Vec<usize> = (0..run.progress.len()).collect();
            order.sort_by_key(|&i| run.progress[i].isolated_retry.is_empty());
            Some(order)
        } else {
            None
        };
        for position in 0..run.progress.len() {
            let i = order.as_ref().map_or(position, |indices| indices[position]);
            if run.progress[i].done {
                continue;
            }
            while run.progress[i].next < run.progress[i].candidates.len() {
                let p = &run.progress[i];
                let device = p.candidates[p.next];
                let bytes = if p.existing {
                    0
                } else {
                    self.allocation_bytes(run, i, device)
                };
                let free = run.free.get(&device).copied().unwrap_or(0);
                if isolated.contains(&device) {
                    run.progress[i].next += 1;
                    continue;
                }
                if !p.excluded.contains(&device) && !run.failed.contains(&device) && free >= bytes {
                    run.free.insert(device, free - bytes);
                    run.progress[i].reserved = bytes;
                    break;
                }
                run.progress[i].next += 1; // Failed or too full for this object: next disk.
            }
            if run.progress[i].next == run.progress[i].candidates.len() {
                // A sibling's provisional reservation can roll back; reconsider after its round.
                run.progress[i].next = 0;
                continue;
            }
            let p = &run.progress[i];
            let device = p.candidates[p.next];
            if p.isolated_retry.contains(&device) {
                if round.iter().any(|&j| {
                    let other: &Progress = &run.progress[j];
                    other.candidates[other.next] == device
                }) {
                    *run.free.entry(device).or_default() += run.progress[i].reserved;
                    run.progress[i].reserved = 0;
                    run.progress[i].next = 0;
                    continue;
                }
                isolated.insert(device);
            }
            round.push(i);
        }
        if round.is_empty() && self.recheck_space(run, false) {
            return self.assign_round(run);
        }
        if round.is_empty() {
            for i in 0..run.progress.len() {
                let p = &run.progress[i];
                if p.done {
                    continue;
                }
                let status = if p.other_failure
                    || p.candidates.is_empty()
                    || p.candidates.iter().any(|d| run.failed.contains(d))
                {
                    QueryStatus::Error
                } else if p.candidates.iter().any(|d| p.fragmented.contains(d)) {
                    QueryStatus::FragmentationFull
                } else {
                    QueryStatus::CapacityFull
                };
                self.finish(run, i, status);
            }
        }
        round
    }

    // Recheck after all provisional reservations and reclamation have settled. A failed
    // batch can have observed fragmentation caused solely by a sibling's reservation.
    fn recheck_space(&self, run: &mut Run, excluded_only: bool) -> bool {
        let Some(storage) = &self.storage else {
            return false;
        };
        let mut retry = false;
        for i in 0..run.progress.len() {
            if run.progress[i].done {
                continue;
            }
            let candidates = run.progress[i].candidates.clone();
            run.progress[i].fragmented.clear();
            for device in candidates {
                if excluded_only && !run.progress[i].excluded.contains(&device) {
                    continue;
                }
                if run.failed.contains(&device) {
                    continue;
                }
                let stats = storage.stats(&[device]);
                if stats.len() != 1 || stats[0].status != Status::Success {
                    run.failed.insert(device);
                    continue;
                }
                let bytes = self.allocation_bytes(run, i, device);
                run.free.insert(device, stats[0].free_bytes);
                if stats[0].free_bytes < bytes {
                    continue;
                }
                if storage.can_allocate(device, bytes) {
                    if run.progress[i].isolated_retry.insert(device) {
                        run.progress[i].excluded.remove(&device);
                        run.progress[i].next = 0;
                        retry = true;
                    } else {
                        run.progress[i].other_failure = true;
                    }
                } else {
                    run.progress[i].fragmented.insert(device);
                }
            }
        }
        retry
    }

    async fn store_round(&self, run: &mut Run, indices: &[usize]) -> bool {
        let Some(storage) = &self.storage else {
            return false;
        };
        let transfers: Vec<Transfer> = indices
            .iter()
            .map(|&i| {
                let item = &run.items[i];
                let p = &run.progress[i];
                // Items without a buffer are done (`store`) and never in a round.
                let buffer = item.object.buffer.unwrap_or_default();
                Transfer {
                    identity: p.identity.clone(),
                    device_id: p.candidates[p.next],
                    registration: item.registration,
                    address: buffer.address as usize,
                    logical_bytes: buffer.length,
                    trace: run.span.context(),
                    key_trace: item.key_trace,
                    key_span: item.key_span,
                }
            })
            .collect();
        let stored = storage.store(transfers).await;
        if stored.items.len() != indices.len() {
            // Structural rejection or a closing store: no item of the round was stored.
            for &i in indices {
                self.finish(run, i, QueryStatus::Error);
            }
            return false;
        }
        let mut progress = false;
        for (k, &i) in indices.iter().enumerate() {
            progress = self.apply_item(run, i, stored.items[k]) || progress;
        }
        if !progress {
            // Cancelled without a failing item, e.g. a cancellation: retrying cannot help.
            for &i in indices {
                self.finish(run, i, QueryStatus::Error);
            }
            return false;
        }
        true
    }

    fn apply_item(&self, run: &mut Run, index: usize, status: Status) -> bool {
        let p = &run.progress[index];
        let device = p.candidates[p.next];
        if status != Status::Success {
            *run.free.entry(device).or_default() += p.reserved; // Rolled back.
        }
        run.progress[index].reserved = 0;
        match status {
            Status::Success => {
                self.finish(run, index, QueryStatus::Success);
                return true;
            }
            Status::Cancelled => return false, // Another item failed the batch: retry here.
            Status::Busy => {
                self.finish(run, index, QueryStatus::Error); // Another writer holds the identity.
                return true;
            }
            Status::IoError => {
                run.failed.insert(device); // Eviction cannot help a failing disk.
                run.progress[index].excluded.insert(device);
            }
            Status::FragmentationFull => {
                run.progress[index].fragmented.insert(device);
                run.progress[index].excluded.insert(device);
            }
            Status::DiskFull => {
                run.progress[index].excluded.insert(device);
            }
            _ => {
                run.progress[index].other_failure = true;
                run.progress[index].excluded.insert(device);
            }
        }
        if run.progress[index].existing {
            self.finish(run, index, QueryStatus::Error); // Only the holding disk may store it.
        } else {
            run.progress[index].next += 1;
        }
        true
    }

    fn finish(&self, run: &mut Run, index: usize, status: QueryStatus) {
        run.progress[index].done = true;
        run.results[index] = PresenceResult {
            status,
            owner: (status == QueryStatus::Success).then(|| self.self_name.clone()),
        };
    }
}
