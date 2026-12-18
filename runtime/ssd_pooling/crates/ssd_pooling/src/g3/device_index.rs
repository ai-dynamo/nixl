// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-device key index: entry states, reader leases, generations, snapshots.
//!
//! Physical allocation belongs to the caller; the
//! index only maps identities to records.
//!
//! Lookups and mutations run on the owning Agent thread.
//! Removal suspends while data reader leases drain.
//!
//! # Data-structure choice
//! One `FxHashMap<Key, Entry>` serves expected constant-time lookup on the hot
//! store/load path, and a counter tracks the
//! number of READABLE entries. [`DeviceIndex::records_sorted`] exposes the readable
//! entries in bytewise (namespace, key) order. Snapshots traverse a separate stable-ID
//! tree in bounded chunks; mapping versions protect a cutoff across removals.
//! Reads never touch snapshot state.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Included};
use std::rc::Rc;

use rustc_hash::FxHashMap;
use tokio::sync::Notify;

use super::extent_allocator::{Extent, ExtentAllocator};
use super::format::FileRecord;
#[cfg(test)]
use super::format::{decode_record, encode_record, FileHeader, RECORD_BYTES};
use super::types::{valid_key_default, Key, Status};

/// Entry version token; readers additionally carry a unique lease id.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EntryToken {
    pub identity: Key,
    pub allocation_id: u64,
    pub generation: u64,
    pub reader_id: u64,
}

/// Result of an index operation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EntryResult {
    pub status: Status,
    pub token: EntryToken,
    pub record: FileRecord,
    pub already_readable: bool,
}

impl EntryResult {
    fn failed(status: Status) -> Self {
        Self {
            status,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryState {
    Reserved,
    Readable,
    Removing,
}

#[derive(Debug)]
struct Entry {
    record: FileRecord,
    generation: u64,
    state: EntryState,
    /// Active read-lease ids (few per key; linear scan beats a set).
    readers: Vec<u64>,
    /// Set by `remove` when it must wait for readers.
    removal_wait: Option<Rc<Notify>>,
}

#[derive(Debug)]
struct Inner {
    entries: FxHashMap<Key, Entry>,
}

#[derive(Debug)]
struct Metadata {
    readable: usize,
    next_allocation_id: u64,
    next_generation: u64,
    next_reader_id: u64,
    mutation_sequence: u64,
    versions: BTreeMap<u64, SnapshotVersion>,
    retired_versions: BTreeSet<u64>,
    capture: Option<u64>,
    retention_bytes: usize,
    mapped_capture: Option<Rc<RefCell<super::mapped_capture::MappedCapture>>>,
    retired_mapped_captures: Vec<Rc<RefCell<super::mapped_capture::MappedCapture>>>,
}

/// A committed mapping version, retained while a capture can still publish it.
#[derive(Debug)]
struct SnapshotVersion {
    record: FileRecord,
    birth: u64,
    death: Option<u64>,
}

/// Maximum charged memory per retained version, including bounded keys and tree nodes.
const RETAINED_VERSION_BYTES: usize = 1024;
/// Maximum tree entries examined or removed in one Agent turn.
const CAPTURE_TURN_RECORDS: usize = 256;

/// Owned consistent snapshot view; dropping it ends publication eligibility.
pub(super) struct SnapshotCapture {
    inner: Rc<RefCell<Metadata>>,
    cutoff: u64,
    last_allocation_id: u64,
    record_count: u64,
    mapped: Option<(
        Rc<super::live_region::LiveRegion>,
        usize,
        Rc<RefCell<super::mapped_capture::MappedCapture>>,
    )>,
}

/// Bounded capture progress; resume from `next` even when no records were visible.
#[derive(Debug)]
pub(super) struct CaptureChunk {
    pub records: Vec<FileRecord>,
    pub next: u64,
    pub done: bool,
    pub failed: bool,
}

impl SnapshotCapture {
    /// Mutation cutoff represented by this view.
    pub fn cutoff(&self) -> u64 {
        self.cutoff
    }

    /// Number of committed records in this cutoff, unchanged by later mutations.
    pub fn record_count(&self) -> u64 {
        self.record_count
    }

    /// Visit at most 256 stable IDs, excluding stores published after the cutoff.
    /// Restart at zero to replay the identical view after compression expansion.
    pub fn capture_chunk(&self, after_id: u64, limit: usize) -> CaptureChunk {
        if let Some((region, ordinal, capture)) = &self.mapped {
            let capture = capture.borrow();
            let start = usize::try_from(after_id)
                .unwrap_or(usize::MAX)
                .min(capture.high_water());
            let end = start
                .saturating_add(limit.clamp(1, CAPTURE_TURN_RECORDS))
                .min(capture.high_water());
            let result = region.inspect(|image| {
                let table = image.key_table(*ordinal)?;
                let mut records = Vec::new();
                for slot in start..end {
                    let record = capture.slot(slot, |slot| {
                        match table.record_at(slot).map_err(|_| Status::IoError)? {
                            Some((owner, record)) if owner == *ordinal => Ok(Some(record)),
                            None => Ok(None),
                            _ => Err(Status::IoError),
                        }
                    })?;
                    if let Some(record) = record {
                        records.push(record);
                    }
                }
                Ok(records)
            });
            return match result {
                Ok(records) => CaptureChunk {
                    records,
                    next: end as u64,
                    done: end == capture.high_water(),
                    failed: false,
                },
                Err(_) => {
                    let _ = region.transact(|_| Err::<(), _>(Status::IoError));
                    CaptureChunk {
                        records: Vec::new(),
                        next: after_id,
                        done: true,
                        failed: true,
                    }
                }
            };
        }
        let inner = self.inner.borrow();
        if after_id >= self.last_allocation_id {
            return CaptureChunk {
                records: Vec::new(),
                next: after_id,
                done: true,
                failed: false,
            };
        }
        let mut iter = inner
            .versions
            .range((Excluded(after_id), Included(self.last_allocation_id)));
        let mut records = Vec::new();
        let mut next = after_id;
        for _ in 0..limit.clamp(1, CAPTURE_TURN_RECORDS) {
            let Some((&id, version)) = iter.next() else {
                return CaptureChunk {
                    records,
                    next,
                    done: true,
                    failed: false,
                };
            };
            next = id;
            if version.birth <= self.cutoff && version.death.is_none_or(|death| death > self.cutoff)
            {
                records.push(version.record.clone());
            }
        }
        CaptureChunk {
            records,
            next,
            done: iter.next().is_none(),
            failed: false,
        }
    }
}

impl Drop for SnapshotCapture {
    fn drop(&mut self) {
        // Cleanup is explicitly incremental: cancellation must not drop a whole map
        // in one Agent turn or discard records while a replay is still publishable.
        let mut meta = self.inner.borrow_mut();
        meta.capture = None;
        if let Some(capture) = meta.mapped_capture.take() {
            meta.retired_mapped_captures.push(capture);
        }
    }
}

/// Private recovery builder; records remain inaccessible until full image validation.
#[derive(Debug)]
pub(super) struct SnapshotReconstruction {
    index: DeviceIndex,
    allocator: ExtentAllocator,
}

impl SnapshotReconstruction {
    /// Start an empty bounded-output reconstruction for the validated device geometry.
    pub fn new(data_units: u64) -> Self {
        let mut allocator = ExtentAllocator::new();
        assert!(allocator.rebuild(data_units, &[]));
        Self {
            index: DeviceIndex::new(),
            allocator,
        }
    }

    /// Add an already decoded record, rejecting duplicate identities/IDs and overlaps.
    pub fn push_record(&mut self, record: FileRecord) -> bool {
        if record.allocation_id == 0
            || record.unit_count == 0
            || record.logical_bytes == 0
            || !valid_key_default(&record.identity)
        {
            return false;
        }
        let mut inner = self.index.inner.borrow_mut();
        let mut meta = self.index.metadata.borrow_mut();
        if inner.entries.contains_key(&record.identity)
            || meta.versions.contains_key(&record.allocation_id)
        {
            return false;
        }
        let Some(next_generation) = meta.next_generation.checked_add(1) else {
            return false;
        };
        if !self
            .allocator
            .recover_extent(Extent::new(record.first_unit, record.unit_count))
        {
            return false;
        }
        let generation = meta.next_generation;
        meta.next_generation = next_generation;
        if meta.next_allocation_id != 0 && record.allocation_id >= meta.next_allocation_id {
            meta.next_allocation_id = record.allocation_id.checked_add(1).unwrap_or(0);
        }
        inner.entries.insert(
            record.identity.clone(),
            Entry {
                record: record.clone(),
                generation,
                state: EntryState::Readable,
                readers: Vec::new(),
                removal_wait: None,
            },
        );
        meta.versions.insert(
            record.allocation_id,
            SnapshotVersion {
                record,
                birth: 0,
                death: None,
            },
        );
        meta.readable += 1;
        true
    }

    /// Publish only after the caller has validated complete image lengths and integrity.
    pub fn finish(self, cutoff: u64) -> (DeviceIndex, ExtentAllocator) {
        self.index.metadata.borrow_mut().mutation_sequence = cutoff;
        (self.index, self.allocator)
    }
}

/// The per-device index.
pub struct DeviceIndex {
    inner: RefCell<Inner>,
    metadata: Rc<RefCell<Metadata>>,
    live: Option<(Rc<super::live_region::LiveRegion>, usize)>,
}

impl std::fmt::Debug for DeviceIndex {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeviceIndex")
            .field("mapped", &self.live.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for DeviceIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceIndex {
    /// Empty index; allocation ids, generations and reader ids start at 1.
    pub fn new() -> Self {
        Self {
            inner: RefCell::new(Inner {
                entries: FxHashMap::default(),
            }),
            metadata: Rc::new(RefCell::new(Metadata {
                readable: 0,
                next_allocation_id: 1,
                next_generation: 1,
                next_reader_id: 1,
                mutation_sequence: 0,
                versions: BTreeMap::new(),
                retired_versions: BTreeSet::new(),
                capture: None,
                retention_bytes: 4 << 20,
                mapped_capture: None,
                retired_mapped_captures: Vec::new(),
            })),
            live: None,
        }
    }

    /// Attach persistent mapped index state without walking its records.
    pub(super) fn attach_live(
        region: Rc<super::live_region::LiveRegion>,
        ordinal: usize,
    ) -> Result<Self, Status> {
        let progress = region.read(|image| image.progress(ordinal))?;
        let mut index = Self::new();
        {
            let mut meta = index.metadata.borrow_mut();
            meta.readable = usize::try_from(progress.readable).map_err(|_| Status::IoError)?;
            meta.next_allocation_id = progress.next_allocation_id;
            meta.next_generation = progress.next_generation;
            meta.mutation_sequence = progress.mutation_sequence;
        }
        index.live = Some((region, ordinal));
        Ok(index)
    }

    fn live_record(&self, identity: &Key) -> Result<Option<FileRecord>, Status> {
        let Some((region, ordinal)) = &self.live else {
            return Ok(None);
        };
        let result = region.inspect(|image| {
            image
                .key_table(*ordinal)?
                .get(*ordinal, identity)
                .map_err(|_| Status::IoError)
        });
        if result.is_err() {
            // A malformed live index must never remain eligible for takeover.
            let _ = region.transact(|_| Err::<(), _>(Status::IoError));
        }
        result
    }

    /// Configure only the retention share remaining after coordinator buffers.
    pub(super) fn configure_snapshot_retention(&self, bytes: usize) {
        self.metadata.borrow_mut().retention_bytes = bytes;
    }

    /// Current committed mapping mutation sequence; reads and reservations do not change it.
    pub(super) fn mutation_sequence(&self) -> u64 {
        self.metadata.borrow().mutation_sequence
    }

    /// Check sequence capacity for an entire successful batch before publishing any item.
    /// The caller must not yield between this check and completing the batch.
    pub(super) fn can_publish_mutations(&self, count: usize) -> bool {
        let meta = self.metadata.borrow();
        u64::try_from(count)
            .ok()
            .and_then(|count| meta.mutation_sequence.checked_add(count))
            .is_some()
            && meta
                .mapped_capture
                .as_ref()
                .is_none_or(|capture| capture.borrow().can_preserve(count))
    }

    /// Begin the device's sole publishable view in constant work.
    pub(super) fn start_capture(&self) -> Option<SnapshotCapture> {
        let high_water = if let Some((region, ordinal)) = &self.live {
            Some(
                region
                    .inspect(|image| Ok(image.key_table(*ordinal)?.record_high_water()))
                    .ok()?,
            )
        } else {
            None
        };
        let mut meta = self.metadata.borrow_mut();
        if meta.capture.is_some() {
            return None;
        }
        let cutoff = meta.mutation_sequence;
        meta.capture = Some(cutoff);
        let mapped = self
            .live
            .as_ref()
            .zip(high_water)
            .map(|((region, ordinal), high_water)| {
                let capture = Rc::new(RefCell::new(super::mapped_capture::MappedCapture::new(
                    high_water,
                    meta.retention_bytes,
                )));
                meta.mapped_capture = Some(capture.clone());
                (region.clone(), *ordinal, capture)
            });
        Some(SnapshotCapture {
            inner: self.metadata.clone(),
            cutoff,
            record_count: meta.readable as u64,
            last_allocation_id: meta.versions.last_key_value().map_or(0, |(&id, _)| id),
            mapped,
        })
    }

    /// Whether a readable removal must wait for the current view's retention budget.
    pub(super) fn capture_blocks_removal(&self, identity: &Key) -> bool {
        if self.live.is_some() {
            return self
                .metadata
                .borrow()
                .mapped_capture
                .as_ref()
                .is_some_and(|capture| !capture.borrow().can_preserve(1));
        }
        let inner = self.inner.borrow();
        let meta = self.metadata.borrow();
        let Some(cutoff) = meta.capture else {
            return false;
        };
        let Some(entry) = inner.entries.get(identity) else {
            return false;
        };
        entry.state == EntryState::Readable
            && meta
                .versions
                .get(&entry.record.allocation_id)
                .is_some_and(|version| version.birth <= cutoff)
            && meta.retired_versions.len() >= meta.retention_bytes / RETAINED_VERSION_BYTES
    }

    /// Reclaim at most 256 obsolete index versions after the capture guard retires.
    /// Returns the number removed; call again after yielding when this equals the limit.
    pub(super) fn prune_snapshot_versions(&self, limit: usize) -> usize {
        let mut meta = self.metadata.borrow_mut();
        if meta.capture.is_some() {
            return 0;
        }
        let mut removed = 0;
        let limit = limit.min(CAPTURE_TURN_RECORDS);
        while removed < limit && !meta.retired_mapped_captures.is_empty() {
            let count = meta.retired_mapped_captures[0]
                .borrow_mut()
                .prune(limit - removed);
            removed += count;
            if count == 0 {
                meta.retired_mapped_captures.remove(0);
            }
        }
        while removed < limit {
            let Some(id) = meta.retired_versions.pop_first() else {
                break;
            };
            meta.versions.remove(&id);
            removed += 1;
        }
        removed
    }

    /// Validate a full record region against its validated header and replace
    /// the mappings with the readable records it holds. `false` leaves the
    /// index unchanged. The caller rebuilds its allocator separately.
    #[cfg(test)]
    pub fn reconstruct(&self, records: &[u8], header: &FileHeader) -> bool {
        if records.len() as u64 != header.geometry.records_bytes {
            return false;
        }
        let live = header.live_records as usize;
        let mut decoded: Vec<FileRecord> = Vec::with_capacity(live);
        let mut ids = rustc_hash::FxHashSet::default();
        let mut identities = rustc_hash::FxHashSet::default();
        let mut extents = std::collections::BTreeMap::new();
        for i in 0..live {
            let Some(chunk) = records.get(i * RECORD_BYTES..(i + 1) * RECORD_BYTES) else {
                return false;
            };
            let bytes: &[u8; RECORD_BYTES] =
                chunk.try_into().expect("slice length is RECORD_BYTES");
            let Ok(record) = decode_record(bytes, header) else {
                return false;
            };
            if !ids.insert(record.allocation_id)
                || !identities.insert(record.identity.clone())
                || extents
                    .insert(record.first_unit, record.unit_count)
                    .is_some()
            {
                return false;
            }
            decoded.push(record);
        }
        let mut previous_end = 0u64;
        for (&first, &count) in &extents {
            if first < previous_end {
                return false;
            }
            previous_end = first + count;
        }
        if records[live * RECORD_BYTES..].iter().any(|&b| b != 0) {
            return false;
        }
        let mut g = self.inner.borrow_mut();
        let mut meta = self.metadata.borrow_mut();
        if meta.capture.is_some() {
            return false;
        }
        let mut generation = meta.next_generation;
        let mut largest_id = 0u64;
        let mut entries = FxHashMap::with_capacity_and_hasher(decoded.len(), Default::default());
        let readable = decoded.len();
        for record in decoded {
            largest_id = largest_id.max(record.allocation_id);
            entries.insert(
                record.identity.clone(),
                Entry {
                    record,
                    generation,
                    state: EntryState::Readable,
                    readers: Vec::new(),
                    removal_wait: None,
                },
            );
            generation += 1;
        }
        meta.versions = entries
            .values()
            .map(|entry| {
                (
                    entry.record.allocation_id,
                    SnapshotVersion {
                        record: entry.record.clone(),
                        birth: 0,
                        death: None,
                    },
                )
            })
            .collect();
        meta.retired_versions.clear();
        meta.mutation_sequence = 0;
        g.entries = entries;
        meta.readable = readable;
        meta.next_generation = generation;
        // An exhausted id space (0) makes later stores fail with IoError.
        meta.next_allocation_id = if largest_id == u64::MAX {
            0
        } else {
            largest_id + 1
        };
        true
    }

    /// Serialize readable records (ordered by namespace, key) into `records`:
    /// zeroes the whole buffer, writes the records, sets `header.live_records`.
    /// `false` (buffer too small / invalid record) leaves `header` unchanged;
    /// the caller must discard `records`.
    #[cfg(test)]
    pub fn serialize(&self, records: &mut [u8], header: &mut FileHeader) -> bool {
        let g = self.inner.borrow();
        let meta = self.metadata.borrow();
        if meta.readable > records.len() / RECORD_BYTES {
            return false;
        }
        records.fill(0);
        let mut sorted: Vec<&FileRecord> = g
            .entries
            .values()
            .filter(|e| e.state == EntryState::Readable)
            .map(|e| &e.record)
            .collect();
        sorted.sort_unstable_by(|a, b| a.identity.cmp(&b.identity));
        let mut buf = [0u8; RECORD_BYTES];
        for (i, record) in sorted.iter().enumerate() {
            if encode_record(record, header, &mut buf).is_err() {
                return false;
            }
            records[i * RECORD_BYTES..(i + 1) * RECORD_BYTES].copy_from_slice(&buf);
        }
        header.live_records = sorted.len() as u64;
        true
    }

    /// Reserve an identity before the caller allocates space.
    ///
    /// New: `Success` with a pending token and a zero-extent record. Readable
    /// with equal length: `Success` + `already_readable`; different length:
    /// `InvalidArgument`. Pending/removing: `Busy`. Invalid key or zero length:
    /// `InvalidArgument`. Exhausted allocation ids: `IoError`.
    pub fn reserve_store(&self, identity: &Key, logical_bytes: u64) -> EntryResult {
        if !valid_key_default(identity) || logical_bytes == 0 {
            return EntryResult::failed(Status::InvalidArgument);
        }
        let mut g = self.inner.borrow_mut();
        let mut meta = self.metadata.borrow_mut();
        if let Some(e) = g.entries.get(identity) {
            if e.state != EntryState::Readable {
                return EntryResult::failed(Status::Busy);
            }
            return EntryResult {
                status: if logical_bytes == e.record.logical_bytes {
                    Status::Success
                } else {
                    Status::InvalidArgument
                },
                token: EntryToken::default(),
                record: e.record.clone(),
                already_readable: true,
            };
        }
        if self.live.is_some() {
            match self.live_record(identity) {
                Ok(Some(record)) => {
                    return EntryResult {
                        status: if logical_bytes == record.logical_bytes {
                            Status::Success
                        } else {
                            Status::InvalidArgument
                        },
                        token: EntryToken::default(),
                        record,
                        already_readable: true,
                    }
                }
                Ok(None) => {}
                Err(status) => return EntryResult::failed(status),
            }
        }
        if meta.next_allocation_id == 0 || meta.next_generation == 0 {
            return EntryResult::failed(Status::IoError);
        }
        let allocation_id = meta.next_allocation_id;
        meta.next_allocation_id = meta.next_allocation_id.checked_add(1).unwrap_or(0);
        let record = FileRecord {
            allocation_id,
            first_unit: 0,
            unit_count: 0,
            logical_bytes,
            identity: identity.clone(),
        };
        let generation = meta.next_generation;
        meta.next_generation = meta.next_generation.checked_add(1).unwrap_or(0);
        g.entries.insert(
            identity.clone(),
            Entry {
                record: record.clone(),
                generation,
                state: EntryState::Reserved,
                readers: Vec::new(),
                removal_wait: None,
            },
        );
        EntryResult {
            status: Status::Success,
            token: EntryToken {
                identity: identity.clone(),
                allocation_id,
                generation,
                reader_id: 0,
            },
            record,
            already_readable: false,
        }
    }

    /// Publish the chosen record on `Success`, or abort the pending mapping on
    /// any other outcome. Stale/non-pending tokens or inconsistent records
    /// return `InvalidArgument` without mutation; accepted calls return `outcome`.
    pub fn complete_store(
        &self,
        token: &EntryToken,
        record: &FileRecord,
        outcome: Status,
    ) -> Status {
        let mut g = self.inner.borrow_mut();
        let mut meta = self.metadata.borrow_mut();
        if outcome == Status::Success && meta.mutation_sequence == u64::MAX {
            return Status::IoError;
        }
        let Some(e) = g.entries.get_mut(&token.identity) else {
            return Status::InvalidArgument;
        };
        if e.generation != token.generation
            || e.record.allocation_id != token.allocation_id
            || e.state != EntryState::Reserved
        {
            return Status::InvalidArgument;
        }
        if outcome == Status::Success {
            if record.allocation_id != token.allocation_id
                || record.identity != token.identity
                || record.logical_bytes != e.record.logical_bytes
                || record.unit_count == 0
            {
                return Status::InvalidArgument;
            }
            e.record = record.clone();
            e.state = EntryState::Readable;
            meta.readable += 1;
            meta.mutation_sequence += 1;
            let birth = meta.mutation_sequence;
            meta.versions.insert(
                record.allocation_id,
                SnapshotVersion {
                    record: record.clone(),
                    birth,
                    death: None,
                },
            );
        } else {
            g.entries.remove(&token.identity);
        }
        outcome
    }

    /// Finish one mapped reservation inside the caller's group transaction.
    pub(super) fn complete_live_store(
        &self,
        image: &mut super::live_region::LiveRegionImage,
        token: &EntryToken,
        record: &FileRecord,
        outcome: Status,
    ) -> Result<(), Status> {
        let (_, ordinal) = self.live.as_ref().ok_or(Status::IoError)?;
        let mut inner = self.inner.borrow_mut();
        let mut meta = self.metadata.borrow_mut();
        let entry = inner
            .entries
            .get(&token.identity)
            .ok_or(Status::InvalidArgument)?;
        if entry.generation != token.generation
            || entry.record.allocation_id != token.allocation_id
            || entry.state != EntryState::Reserved
        {
            return Err(Status::InvalidArgument);
        }
        if outcome == Status::Success {
            if record.allocation_id != token.allocation_id
                || record.identity != token.identity
                || record.logical_bytes != entry.record.logical_bytes
                || record.unit_count == 0
            {
                return Err(Status::InvalidArgument);
            }
            let sequence = meta
                .mutation_sequence
                .checked_add(1)
                .ok_or(Status::IoError)?;
            let slot = image
                .key_table(*ordinal)?
                .next_insert_slot()
                .map_err(|_| Status::IoError)?;
            if meta
                .mapped_capture
                .as_ref()
                .is_some_and(|capture| !capture.borrow_mut().preserve(slot, None))
            {
                return Err(Status::Busy);
            }
            let actual = image
                .key_table(*ordinal)?
                .insert(*ordinal, record)
                .map_err(|_| Status::IoError)?;
            if actual != slot {
                return Err(Status::IoError);
            }
            meta.readable = meta.readable.checked_add(1).ok_or(Status::IoError)?;
            meta.mutation_sequence = sequence;
        }
        let mut progress = image.progress(*ordinal)?;
        progress.next_allocation_id = meta.next_allocation_id;
        progress.next_generation = meta.next_generation;
        progress.mutation_sequence = meta.mutation_sequence;
        progress.readable = u64::try_from(meta.readable).map_err(|_| Status::IoError)?;
        image.set_progress(*ordinal, progress)?;
        inner.entries.remove(&token.identity);
        Ok(())
    }

    /// Pin a readable exact-length value and return its record and lease token.
    /// Missing/non-readable: `NotFound`; length mismatch: `InvalidArgument`.
    pub(crate) fn begin_read(&self, identity: &Key, logical_bytes: u64) -> EntryResult {
        if self
            .live
            .as_ref()
            .is_some_and(|(region, _)| region.read(|_| Ok(())).is_err())
        {
            return EntryResult::failed(Status::IoError);
        }
        let mut g = self.inner.borrow_mut();
        let mut meta = self.metadata.borrow_mut();
        let reader = meta.next_reader_id;
        if self.live.is_some() && !g.entries.contains_key(identity) {
            match self.live_record(identity) {
                Ok(Some(record)) => {
                    if record.logical_bytes != logical_bytes {
                        return EntryResult::failed(Status::InvalidArgument);
                    }
                    let generation = record.allocation_id;
                    g.entries.insert(
                        identity.clone(),
                        Entry {
                            record,
                            generation,
                            state: EntryState::Readable,
                            readers: Vec::new(),
                            removal_wait: None,
                        },
                    );
                }
                Ok(None) => return EntryResult::failed(Status::NotFound),
                Err(status) => return EntryResult::failed(status),
            }
        }
        let Some(e) = g.entries.get_mut(identity) else {
            return EntryResult::failed(Status::NotFound);
        };
        if e.state != EntryState::Readable {
            return EntryResult::failed(Status::NotFound);
        }
        if e.record.logical_bytes != logical_bytes {
            return EntryResult::failed(Status::InvalidArgument);
        }
        e.readers.push(reader);
        let result = EntryResult {
            status: Status::Success,
            token: EntryToken {
                identity: identity.clone(),
                allocation_id: e.record.allocation_id,
                generation: e.generation,
                reader_id: reader,
            },
            record: e.record.clone(),
            already_readable: false,
        };
        meta.next_reader_id += 1;
        result
    }

    /// Release one reader lease; wakes a waiting `remove` when the last reader
    /// leaves. `false` = stale/duplicate token, nothing changed.
    pub(crate) fn release_read(&self, token: &EntryToken) -> bool {
        let mut g = self.inner.borrow_mut();
        let Some(e) = g.entries.get_mut(&token.identity) else {
            return false;
        };
        if e.generation != token.generation || e.record.allocation_id != token.allocation_id {
            return false;
        }
        let Some(pos) = e.readers.iter().position(|&r| r == token.reader_id) else {
            return false;
        };
        e.readers.swap_remove(pos);
        if e.readers.is_empty() {
            if let Some(n) = &e.removal_wait {
                n.notify_one();
            }
            if self.live.is_some() && e.state == EntryState::Readable {
                g.entries.remove(&token.identity);
            }
        }
        true
    }

    /// Hide a mapped record and protect its extent atomically before waiting for readers.
    pub(super) async fn remove_live(&self, identity: &Key) -> (EntryResult, u64) {
        use super::region_layout::{RegionProtection, RegionProtectionKind};
        let Some((region, ordinal)) = &self.live else {
            return (EntryResult::failed(Status::IoError), 0);
        };
        let (wait, cutoff) =
            {
                let mut inner = self.inner.borrow_mut();
                let mut meta = self.metadata.borrow_mut();
                if inner
                    .entries
                    .get(identity)
                    .is_some_and(|e| e.state != EntryState::Readable)
                {
                    return (EntryResult::failed(Status::Busy), 0);
                }
                let found = region.inspect(|image| {
                    image
                        .key_table(*ordinal)?
                        .get_with_slot(*ordinal, identity)
                        .map_err(|_| Status::IoError)
                });
                let (slot, record) = match found {
                    Ok(Some(found)) => found,
                    Ok(None) => return (EntryResult::failed(Status::NotFound), 0),
                    Err(status) => return (EntryResult::failed(status), 0),
                };
                let Some(cutoff) = meta.mutation_sequence.checked_add(1) else {
                    return (EntryResult::failed(Status::IoError), 0);
                };
                if meta.mapped_capture.as_ref().is_some_and(|capture| {
                    !capture.borrow_mut().preserve(slot, Some(record.clone()))
                }) {
                    return (EntryResult::failed(Status::Busy), 0);
                }
                let protection = RegionProtection {
                    device_ordinal: *ordinal,
                    first_unit: record.first_unit,
                    unit_count: record.unit_count,
                    cutoff,
                    kind: RegionProtectionKind::Retired,
                    authority_mask: 3,
                };
                let result = region.transact(|image| {
                    let removed = image
                        .key_table(*ordinal)?
                        .remove_with_slot(*ordinal, identity)
                        .map_err(|_| Status::IoError)?;
                    if removed != Some((slot, record.clone())) {
                        return Err(Status::IoError);
                    }
                    image.append_protection(protection)?;
                    let mut progress = image.progress(*ordinal)?;
                    progress.mutation_sequence = cutoff;
                    progress.readable = progress.readable.checked_sub(1).ok_or(Status::IoError)?;
                    image.set_progress(*ordinal, progress)
                });
                if result.is_err() {
                    return (EntryResult::failed(Status::IoError), 0);
                }
                meta.mutation_sequence = cutoff;
                meta.readable -= 1;
                let entry = inner
                    .entries
                    .entry(identity.clone())
                    .or_insert_with(|| Entry {
                        generation: record.allocation_id,
                        record,
                        state: EntryState::Readable,
                        readers: Vec::new(),
                        removal_wait: None,
                    });
                let wait = if entry.readers.is_empty() {
                    None
                } else {
                    let notify = Rc::new(Notify::new());
                    entry.removal_wait = Some(notify.clone());
                    Some(notify)
                };
                entry.state = EntryState::Removing;
                (wait, cutoff)
            };
        if let Some(notify) = wait {
            loop {
                let drained = self
                    .inner
                    .borrow()
                    .entries
                    .get(identity)
                    .is_none_or(|entry| entry.readers.is_empty());
                if drained {
                    break;
                }
                notify.notified().await;
            }
        }
        let result = match self.inner.borrow_mut().entries.remove(identity) {
            Some(entry) => EntryResult {
                status: Status::Success,
                token: EntryToken {
                    identity: identity.clone(),
                    allocation_id: entry.record.allocation_id,
                    generation: entry.generation,
                    reader_id: 0,
                },
                record: entry.record,
                already_readable: false,
            },
            None => EntryResult::failed(Status::IoError),
        };
        (result, cutoff)
    }

    /// Hide a readable key (it leaves `records`/`locate` immediately), wait until
    /// every reader lease is released, then erase it and return its record for
    /// the caller to free. `NotFound` if missing, `Busy` if pending/removing.
    ///
    /// Not cancel-safe once started: dropping the future while readers are
    /// outstanding leaves the entry in the removing state.
    pub(crate) async fn remove(&self, identity: &Key) -> EntryResult {
        self.remove_with_hide(identity, |_, _| true).await
    }

    /// Invoke `publish_hide` before changing local membership.
    /// Failure leaves the native mapping and sequence untouched; successful
    /// publication must not yield or fail before the local transition completes.
    pub(crate) async fn remove_with_hide(
        &self,
        identity: &Key,
        publish_hide: impl FnOnce(&FileRecord, u64) -> bool,
    ) -> EntryResult {
        let wait = {
            let mut g = self.inner.borrow_mut();
            let mut meta = self.metadata.borrow_mut();
            let Some(e) = g.entries.get(identity) else {
                return EntryResult::failed(Status::NotFound);
            };
            if e.state != EntryState::Readable {
                return EntryResult::failed(Status::Busy);
            }
            if meta.mutation_sequence == u64::MAX {
                return EntryResult::failed(Status::IoError);
            }
            let id = e.record.allocation_id;
            let retain = meta.capture.is_some_and(|cutoff| {
                meta.versions
                    .get(&id)
                    .is_some_and(|version| version.birth <= cutoff)
            });
            if retain
                && meta.retired_versions.len() >= meta.retention_bytes / RETAINED_VERSION_BYTES
            {
                return EntryResult::failed(Status::Busy);
            }
            let death = meta.mutation_sequence + 1;
            if !publish_hide(&e.record, death) {
                return EntryResult::failed(Status::IoError);
            }
            meta.mutation_sequence = death;
            if retain {
                meta.versions.get_mut(&id).expect("readable version").death = Some(death);
                meta.retired_versions.insert(id);
            } else {
                meta.versions.remove(&id);
            }
            let e = g.entries.get_mut(identity).expect("entry checked above");
            let wait = if e.readers.is_empty() {
                None
            } else {
                let n = Rc::new(Notify::new());
                e.removal_wait = Some(n.clone());
                Some(n)
            };
            e.state = EntryState::Removing;
            meta.readable -= 1;
            wait
        };
        if let Some(n) = wait {
            loop {
                let drained = self
                    .inner
                    .borrow()
                    .entries
                    .get(identity)
                    .is_none_or(|e| e.readers.is_empty());
                if drained {
                    break;
                }
                // A permit stored by `notify_one` between the check and here is kept.
                n.notified().await;
            }
        }
        match self.inner.borrow_mut().entries.remove(identity) {
            Some(e) => EntryResult {
                status: Status::Success,
                token: EntryToken {
                    identity: identity.clone(),
                    allocation_id: e.record.allocation_id,
                    generation: e.generation,
                    reader_id: 0,
                },
                record: e.record,
                already_readable: false,
            },
            None => EntryResult::failed(Status::NotFound),
        }
    }

    /// Number of readable records.
    pub(crate) fn readable_len(&self) -> usize {
        self.metadata.borrow().readable
    }

    /// The readable record for `identity`, if any.
    #[cfg(test)]
    pub(crate) fn record(&self, identity: &Key) -> Option<FileRecord> {
        self.inner
            .borrow()
            .entries
            .get(identity)
            .filter(|e| e.state == EntryState::Readable)
            .map(|e| e.record.clone())
    }

    /// Return local presence, with uncertainty during reservation or removal.
    pub(super) fn membership(&self, identity: &Key) -> Option<bool> {
        let state = self
            .inner
            .borrow()
            .entries
            .get(identity)
            .map(|entry| entry.state);
        if matches!(state, Some(EntryState::Reserved | EntryState::Removing)) {
            return None;
        }
        match &self.live {
            Some((region, ordinal)) => region.contains(*ordinal, identity),
            None => Some(state == Some(EntryState::Readable)),
        }
    }

    /// Whether `identity` is readable (no clone; the `locate` hot path).
    pub(crate) fn is_readable(&self, identity: &Key) -> bool {
        if self.live.is_some() {
            if self
                .live
                .as_ref()
                .is_some_and(|(region, _)| region.read(|_| Ok(())).is_err())
            {
                return false;
            }
            let guard = self.inner.borrow();
            if let Some(entry) = guard.entries.get(identity) {
                return entry.state == EntryState::Readable;
            }
            return self.live_record(identity).ok().flatten().is_some();
        }
        self.inner
            .borrow()
            .entries
            .get(identity)
            .is_some_and(|e| e.state == EntryState::Readable)
    }

    /// Visit every readable record in unspecified order.
    pub(crate) fn for_each_readable(&self, mut f: impl FnMut(&FileRecord)) {
        if let Some((region, ordinal)) = &self.live {
            let records = region.inspect(|image| {
                let table = image.key_table(*ordinal)?;
                let mut records = Vec::new();
                for slot in 0..table.record_high_water() {
                    match table.record_at(slot).map_err(|_| Status::IoError)? {
                        Some((owner, record)) if owner == *ordinal => records.push(record),
                        None => {}
                        _ => return Err(Status::IoError),
                    }
                }
                Ok(records)
            });
            match records {
                Ok(records) => {
                    for record in &records {
                        f(record);
                    }
                }
                Err(_) => {
                    let _ = region.transact(|_| Err::<(), _>(Status::IoError));
                }
            }
            return;
        }
        for e in self.inner.borrow().entries.values() {
            if e.state == EntryState::Readable {
                f(&e.record);
            }
        }
    }

    /// Readable records ordered by (namespace, key) bytewise.
    pub fn records_sorted(&self) -> Vec<FileRecord> {
        let mut v = Vec::with_capacity(self.readable_len());
        self.for_each_readable(|r| v.push(r.clone()));
        v.sort_unstable_by(|a, b| a.identity.cmp(&b.identity));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::super::extent_allocator::{Extent, ExtentAllocator};
    use super::super::format::calculate_geometry;
    use super::super::types::DeviceConfig;
    use super::*;

    #[test]
    fn membership_tracks_reservation_and_publication() {
        let mut d = dev();
        let key = k("a");
        assert_eq!(d.index.membership(&key), Some(false));
        let op = reserve(&mut d, "a", UNIT);
        assert_eq!(d.index.membership(&key), None);
        assert_eq!(complete(&mut d, &op, Status::Success), Status::Success);
        assert_eq!(d.index.membership(&key), Some(true));
        assert_eq!(remove_now(&rt(), &mut d, &key), Status::Success);
        assert_eq!(d.index.membership(&key), Some(false));
    }

    const UNIT: u64 = 65536;

    struct Dev {
        index: Rc<DeviceIndex>,
        alloc: ExtentAllocator,
        header: FileHeader,
    }

    fn dev() -> Dev {
        let c = DeviceConfig {
            capacity_bytes: 1048576,
            ..Default::default()
        };
        let header = FileHeader {
            geometry: calculate_geometry(&c).unwrap(),
            ..Default::default()
        };
        let mut alloc = ExtentAllocator::new();
        assert!(alloc.rebuild(header.geometry.data_units, &[]));
        Dev {
            index: Rc::new(DeviceIndex::new()),
            alloc,
            header,
        }
    }

    fn k(name: &str) -> Key {
        Key::new("kv", name)
    }

    fn reserve(d: &mut Dev, name: &str, bytes: u64) -> EntryResult {
        let mut r = d.index.reserve_store(&k(name), bytes);
        if r.status != Status::Success || r.already_readable {
            return r;
        }
        match d.alloc.reserve(bytes.div_ceil(UNIT)) {
            Ok(e) => {
                r.record.first_unit = e.first_unit;
                r.record.unit_count = e.unit_count;
            }
            Err(st) => {
                assert_eq!(d.index.complete_store(&r.token, &r.record, st), st);
                r.status = st;
            }
        }
        r
    }

    fn complete(d: &mut Dev, op: &EntryResult, outcome: Status) -> Status {
        let e = Extent::new(op.record.first_unit, op.record.unit_count);
        if outcome == Status::Success {
            assert!(d.alloc.commit(e));
        } else {
            assert!(d.alloc.release(e));
        }
        d.index.complete_store(&op.token, &op.record, outcome)
    }

    fn rebuild(d: &mut Dev) -> bool {
        let occ: Vec<_> = d
            .index
            .records_sorted()
            .iter()
            .map(|r| Extent::new(r.first_unit, r.unit_count))
            .collect();
        d.alloc.rebuild(d.header.geometry.data_units, &occ)
    }

    fn accounting(d: &Dev) {
        assert!(d.alloc.valid());
        assert_eq!(
            d.alloc.free_units() + d.alloc.reserved_units() + d.alloc.allocated_units(),
            d.header.geometry.data_units
        );
        let readable: u64 = d.index.records_sorted().iter().map(|r| r.unit_count).sum();
        assert_eq!(readable, d.alloc.allocated_units());
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
    }

    fn remove_now(rt: &tokio::runtime::Runtime, d: &mut Dev, id: &Key) -> Status {
        let r = rt.block_on(d.index.remove(id));
        if r.status == Status::Success {
            assert!(d
                .alloc
                .release(Extent::new(r.record.first_unit, r.record.unit_count)));
        }
        r.status
    }

    #[test]
    fn capture_preserves_cutoff_during_removal_recreation_and_replay() {
        let mut d = dev();
        let old = reserve(&mut d, "same", 1);
        assert_eq!(complete(&mut d, &old, Status::Success), Status::Success);
        let pending = reserve(&mut d, "pending", 1);
        let cutoff = d.index.mutation_sequence();
        let capture = d.index.start_capture().unwrap();
        assert_eq!(capture.cutoff(), cutoff);
        assert_eq!(capture.record_count(), 1);
        assert!(d.index.start_capture().is_none());
        assert_eq!(complete(&mut d, &pending, Status::Success), Status::Success);
        let removed = rt().block_on(d.index.remove(&old.token.identity));
        assert_eq!(removed.status, Status::Success);
        let new = reserve(&mut d, "same", 1);
        assert_eq!(complete(&mut d, &new, Status::Success), Status::Success);
        let first = capture.capture_chunk(0, 256);
        assert!(first.done);
        assert_eq!(first.records, vec![old.record.clone()]);
        assert_eq!(capture.record_count(), 1);
        assert_eq!(capture.capture_chunk(0, 256).records, first.records);
        assert_eq!(d.index.prune_snapshot_versions(256), 0);
        drop(capture);
        assert_eq!(d.index.prune_snapshot_versions(256), 1);
        let capture = d.index.start_capture().unwrap();
        let mut records = capture.capture_chunk(0, 256).records;
        records.sort_by_key(|record| record.allocation_id);
        assert_eq!(records, vec![pending.record, new.record]);
    }

    #[test]
    fn capture_retention_backpressure_and_cancelled_view_release() {
        let mut d = dev();
        d.index.configure_snapshot_retention(RETAINED_VERSION_BYTES);
        let first = reserve(&mut d, "first", 1);
        let second = reserve(&mut d, "second", 1);
        assert_eq!(complete(&mut d, &first, Status::Success), Status::Success);
        assert_eq!(complete(&mut d, &second, Status::Success), Status::Success);
        let capture = d.index.start_capture().unwrap();
        assert_eq!(
            rt().block_on(d.index.remove(&first.token.identity)).status,
            Status::Success
        );
        let cutoff = d.index.mutation_sequence();
        assert!(d.index.capture_blocks_removal(&second.token.identity));
        assert!(!d.index.capture_blocks_removal(&k("absent")));
        assert_eq!(
            rt().block_on(d.index.remove(&second.token.identity)).status,
            Status::Busy
        );
        assert_eq!(d.index.mutation_sequence(), cutoff);
        assert!(d.index.is_readable(&second.token.identity));
        drop(capture);
        assert_eq!(d.index.prune_snapshot_versions(1), 1);
        assert_eq!(
            rt().block_on(d.index.remove(&second.token.identity)).status,
            Status::Success
        );
    }

    #[test]
    fn capture_bounds_scanning_and_excludes_failed_stores() {
        let index = DeviceIndex::new();
        for id in 0..600 {
            let op = index.reserve_store(&k(&id.to_string()), 1);
            let mut record = op.record.clone();
            record.first_unit = id;
            record.unit_count = 1;
            assert_eq!(
                index.complete_store(&op.token, &record, Status::Success),
                Status::Success
            );
        }
        let capture = index.start_capture().unwrap();
        let chunk = capture.capture_chunk(0, usize::MAX);
        assert_eq!(chunk.records.len(), 256);
        assert_eq!(chunk.next, 256);
        assert!(!chunk.done);
        drop(capture);
        let before = index.mutation_sequence();
        let failed = index.reserve_store(&k("failed"), 1);
        assert_eq!(
            index.complete_store(&failed.token, &failed.record, Status::Cancelled),
            Status::Cancelled
        );
        let duplicate = index.reserve_store(&k("0"), 1);
        assert!(duplicate.already_readable);
        assert_eq!(index.mutation_sequence(), before);
    }

    #[test]
    fn capture_does_not_chase_continuous_post_cutoff_stores() {
        let index = DeviceIndex::new();
        let capture = index.start_capture().unwrap();
        for id in 0..600 {
            let op = index.reserve_store(&k(&id.to_string()), 1);
            let mut record = op.record.clone();
            record.first_unit = id;
            record.unit_count = 1;
            assert_eq!(
                index.complete_store(&op.token, &record, Status::Success),
                Status::Success
            );
        }
        assert!(capture.capture_chunk(0, 256).done);
        assert!(capture.capture_chunk(0, 256).records.is_empty());
    }

    #[test]
    fn sequence_and_generation_exhaustion_fail_without_publication() {
        let index = DeviceIndex::new();
        let op = index.reserve_store(&k("last"), 1);
        let mut record = op.record.clone();
        record.unit_count = 1;
        index.metadata.borrow_mut().mutation_sequence = u64::MAX - 1;
        assert!(index.can_publish_mutations(1));
        assert!(!index.can_publish_mutations(2));
        assert_eq!(
            index.complete_store(&op.token, &record, Status::Success),
            Status::Success
        );
        assert_eq!(
            rt().block_on(index.remove(&op.token.identity)).status,
            Status::IoError
        );
        index.metadata.borrow_mut().next_generation = u64::MAX;
        let final_generation = index.reserve_store(&k("final-generation"), 1);
        assert_eq!(final_generation.status, Status::Success);
        assert_eq!(
            index.reserve_store(&k("overflow"), 1).status,
            Status::IoError
        );
        assert_eq!(
            index.complete_store(
                &final_generation.token,
                &final_generation.record,
                Status::Cancelled
            ),
            Status::Cancelled
        );
    }

    #[test]
    fn removal_hides_from_new_capture_before_reader_drain() {
        let mut d = dev();
        let op = reserve(&mut d, "reader", 1);
        assert_eq!(complete(&mut d, &op, Status::Success), Status::Success);
        let reader = d.index.begin_read(&op.token.identity, 1);
        let old_view = d.index.start_capture().unwrap();
        let mut remove = Box::pin(d.index.remove(&op.token.identity));
        let waker = futures::task::noop_waker();
        let mut context = std::task::Context::from_waker(&waker);
        assert!(std::future::Future::poll(remove.as_mut(), &mut context).is_pending());
        assert_eq!(old_view.capture_chunk(0, 256).records, vec![op.record]);
        drop(old_view);
        let new_view = d.index.start_capture().unwrap();
        assert!(new_view.capture_chunk(0, 256).records.is_empty());
        assert!(d.index.release_read(&reader.token));
        assert!(std::future::Future::poll(remove.as_mut(), &mut context).is_ready());
    }

    #[test]
    fn incremental_reconstruction_rejects_duplicates_overlaps_and_bounds() {
        let mut builder = SnapshotReconstruction::new(20);
        let first = rec(9, 4, 2, UNIT + 1, "first");
        assert!(builder.push_record(first.clone()));
        assert!(!builder.push_record(rec(9, 8, 1, 1, "duplicate-id")));
        assert!(!builder.push_record(rec(10, 8, 1, 1, "first")));
        assert!(!builder.push_record(rec(10, 3, 2, 1, "overlap-before")));
        assert!(!builder.push_record(rec(10, 5, 2, 1, "overlap-after")));
        assert!(!builder.push_record(rec(10, 20, 1, 1, "outside")));
        assert!(!builder.push_record(rec(10, u64::MAX, 2, 1, "overflow")));
        assert!(builder.push_record(rec(10, 6, 1, 1, "adjacent")));
        let (index, mut allocator) = builder.finish(123);
        assert_eq!(index.mutation_sequence(), 123);
        assert_eq!(index.readable_len(), 2);
        assert_eq!(index.record(&first.identity), Some(first));
        assert_eq!(index.reserve_store(&k("next"), 1).token.allocation_id, 11);
        assert!(allocator.valid());
        assert_eq!(allocator.allocated_units(), 3);
        assert_eq!(allocator.free_units(), 17);
        assert!(allocator.release(Extent::new(4, 2)));
        assert_eq!(allocator.free_units(), 19);
    }

    #[test]
    fn boundaries_and_full() {
        let mut d = dev();
        let one = reserve(&mut d, "one-byte", 1);
        let unit = reserve(&mut d, "one-unit", UNIT);
        let multi = reserve(&mut d, "multi-unit", UNIT + 1);
        assert_eq!(
            (
                one.record.unit_count,
                unit.record.unit_count,
                multi.record.unit_count
            ),
            (1, 1, 2)
        );
        assert_eq!(
            (
                d.alloc.reserved_units(),
                d.alloc.allocated_units(),
                d.alloc.free_units()
            ),
            (4, 0, 11)
        );
        assert_eq!(d.index.readable_len(), 0);
        assert_eq!(
            d.index.begin_read(&one.token.identity, 1).status,
            Status::NotFound
        );
        for op in [&one, &unit, &multi] {
            assert_eq!(complete(&mut d, op, Status::Success), Status::Success);
        }
        assert_eq!(
            (d.alloc.reserved_units(), d.alloc.allocated_units()),
            (0, 4)
        );
        accounting(&d);
        let rt = rt();
        for op in [&one, &unit, &multi] {
            assert_eq!(remove_now(&rt, &mut d, &op.token.identity), Status::Success);
        }
        assert_eq!(d.alloc.free_units(), 15);
        let all = reserve(&mut d, "all", 15 * UNIT);
        assert_eq!(all.status, Status::Success);
        assert_eq!(d.alloc.free_units(), 0);
        let full = reserve(&mut d, "full", 1);
        assert_eq!(full.status, Status::DiskFull);
        assert_eq!(d.alloc.reserved_units(), 15);
        assert_eq!(d.index.readable_len(), 0);
        assert_eq!(complete(&mut d, &all, Status::IoError), Status::IoError);
        accounting(&d);
    }

    fn region_with(d: &Dev, live: &[FileRecord]) -> (Vec<u8>, FileHeader) {
        let mut h = d.header;
        h.live_records = live.len() as u64;
        let mut bytes = vec![0u8; h.geometry.records_bytes as usize];
        for (i, r) in live.iter().enumerate() {
            let mut b = [0u8; RECORD_BYTES];
            encode_record(r, &h, &mut b).unwrap();
            bytes[i * RECORD_BYTES..(i + 1) * RECORD_BYTES].copy_from_slice(&b);
        }
        (bytes, h)
    }

    fn rec(id: u64, first: u64, units: u64, bytes: u64, name: &str) -> FileRecord {
        FileRecord {
            allocation_id: id,
            first_unit: first,
            unit_count: units,
            logical_bytes: bytes,
            identity: k(name),
        }
    }

    #[test]
    fn clean_reconstruction() {
        let mut d = dev();
        let live = [
            rec(9, 0, 1, 1, "loaded-one"),
            rec(27, 2, 2, UNIT + 1, "loaded-two"),
        ];
        let (bytes, h) = region_with(&d, &live);
        assert!(d.index.reconstruct(&bytes, &h) && rebuild(&mut d));
        let gap = reserve(&mut d, "gap", 1);
        assert_eq!(gap.status, Status::Success);
        assert_eq!(gap.record.first_unit, 1);
        assert!(gap.token.allocation_id > 27);
        assert_eq!(
            (
                d.alloc.allocated_units(),
                d.alloc.reserved_units(),
                d.alloc.free_units()
            ),
            (3, 1, 11)
        );
        assert_eq!(complete(&mut d, &gap, Status::Success), Status::Success);
        accounting(&d);
    }

    #[test]
    fn reconstruction_state_and_rejection() {
        let mut d = dev();
        let recovered = rec(u64::MAX, 3, 1, 1, "last-id");
        let (mut bytes, h) = region_with(&d, std::slice::from_ref(&recovered));
        assert!(d.index.reconstruct(&bytes, &h));
        let read = d.index.begin_read(&recovered.identity, 1);
        assert_eq!(read.status, Status::Success);
        assert_eq!(read.record, recovered);
        assert_ne!(read.token.generation, 0);
        assert_eq!(d.alloc.allocated_units(), 0);
        assert_eq!(
            d.index.reserve_store(&k("exhausted"), 1).status,
            Status::IoError
        );
        *bytes.last_mut().unwrap() = 1;
        assert!(!d.index.reconstruct(&bytes, &h));
        assert_eq!(d.index.record(&recovered.identity), Some(recovered.clone()));
        assert!(d.index.release_read(&read.token));
        assert!(rebuild(&mut d));
        assert_eq!(d.alloc.allocated_units(), 1);
    }

    #[test]
    fn reconstruction_rejects_bad_images() {
        let d = dev();
        let ok = [rec(1, 0, 1, 1, "a"), rec(2, 1, 1, 1, "b")];
        let cases: Vec<Vec<FileRecord>> = vec![
            vec![rec(1, 0, 1, 1, "a"), rec(1, 1, 1, 1, "b")], // dup id
            vec![rec(1, 0, 1, 1, "a"), rec(2, 1, 1, 1, "a")], // dup identity
            vec![rec(1, 0, 1, 1, "a"), rec(2, 0, 1, 1, "b")], // dup first unit
            vec![rec(1, 0, 2, UNIT + 1, "a"), rec(2, 1, 1, 1, "b")], // overlap
        ];
        let (b, h) = region_with(&d, &ok);
        assert!(DeviceIndex::new().reconstruct(&b, &h));
        for c in cases {
            let (b, h) = region_with(&d, &c);
            assert!(!DeviceIndex::new().reconstruct(&b, &h));
        }
        // wrong region length
        let (b, h) = region_with(&d, &ok);
        assert!(!DeviceIndex::new().reconstruct(&b[..b.len() - 1], &h));
        // corrupted record
        let (mut b, h) = region_with(&d, &ok);
        b[70] ^= 1;
        assert!(!DeviceIndex::new().reconstruct(&b, &h));
    }

    #[test]
    fn serialization_state() {
        let mut d = dev();
        let mut snap = d.header;
        snap.flags = 1;
        snap.live_records = u64::MAX;
        let size = snap.geometry.records_bytes as usize;
        let mut guarded = vec![0xa5u8; size + 2];
        {
            let records = &mut guarded[1..1 + size];
            let restored = DeviceIndex::new();
            assert!(d.index.serialize(records, &mut snap));
            assert_eq!(snap.live_records, 0);
            assert!(restored.reconstruct(records, &snap));
            assert_eq!(restored.readable_len(), 0);
            assert!(records.iter().all(|&b| b == 0));
        }
        assert!(d.index.serialize(&mut [], &mut snap) && snap.live_records == 0);

        let one = reserve(&mut d, "a\0b", 1);
        let multi = reserve(&mut d, "multi", UNIT + 1);
        assert_eq!(complete(&mut d, &one, Status::Success), Status::Success);
        assert_eq!(complete(&mut d, &multi, Status::Success), Status::Success);
        let pending = reserve(&mut d, "pending", 1);
        let expected = d.index.records_sorted();
        assert_eq!(expected.len(), 2);
        let mut expected_header = snap;
        expected_header.live_records = 2;
        let reader = d.index.begin_read(&one.token.identity, 1);
        assert_eq!(reader.status, Status::Success);
        guarded.fill(0xa5);
        let restored = DeviceIndex::new();
        {
            let records = &mut guarded[1..1 + size];
            assert!(d.index.serialize(records, &mut snap));
            assert_eq!(snap, expected_header);
            assert!(restored.reconstruct(records, &snap));
            assert_eq!(restored.records_sorted(), expected);
        }
        assert_eq!((guarded[0], guarded[size + 1]), (0xa5, 0xa5));
        let records = guarded[1..1 + size].to_vec();

        // Exact-fit smaller buffer matches the prefix.
        let enc = expected.len() * RECORD_BYTES;
        let mut compact = vec![0xa5u8; enc + 2];
        assert!(d.index.serialize(&mut compact[1..1 + enc], &mut snap));
        assert_eq!(compact[1..1 + enc], records[..enc]);
        assert_eq!((compact[0], compact[enc + 1]), (0xa5, 0xa5));
        // Larger buffers are zero padded.
        let mut larger = vec![0xa5u8; size + 1];
        assert!(d.index.serialize(&mut larger, &mut snap));
        assert_eq!(*larger.last().unwrap(), 0);
        assert_eq!(larger[..size], records[..]);

        // Too small: header untouched.
        let mut inv = snap;
        inv.live_records = 0;
        let before = inv;
        let mut small = vec![0u8; enc - 1];
        assert!(!d.index.serialize(&mut small, &mut inv));
        assert!(!d.index.serialize(&mut [], &mut inv));
        assert_eq!(inv, before);
        // Invalid record for header (minimum object too large): header untouched.
        inv.min_object_bytes = UNIT + 1;
        let before = inv;
        let mut buf = records.clone();
        assert!(!d.index.serialize(&mut buf, &mut inv));
        assert_eq!(inv, before);
        assert_eq!(d.index.records_sorted(), expected);
        assert!(d.index.release_read(&reader.token));
        assert_eq!(
            d.index.reserve_store(&pending.token.identity, 1).status,
            Status::Busy
        );
        assert_eq!(
            complete(&mut d, &pending, Status::Cancelled),
            Status::Cancelled
        );
        accounting(&d);
    }

    #[test]
    fn serialization_order_is_bytewise_namespace_then_key() {
        let mut d = dev();
        for (ns, key) in [("kv", "b"), ("a", "z"), ("kv", "a"), ("kv", "B"), ("", "q")] {
            let r = d.index.reserve_store(&Key::new(ns, key), 1);
            let a = d.alloc.reserve(1).unwrap();
            let mut rr = r.record.clone();
            rr.first_unit = a.first_unit;
            rr.unit_count = 1;
            assert!(d.alloc.commit(a));
            assert_eq!(
                d.index.complete_store(&r.token, &rr, Status::Success),
                Status::Success
            );
        }
        let mut h = d.header;
        let mut buf = vec![0u8; h.geometry.records_bytes as usize];
        assert!(d.index.serialize(&mut buf, &mut h));
        let names: Vec<(String, String)> = (0..5)
            .map(|i| {
                let b: [u8; RECORD_BYTES] = buf[i * RECORD_BYTES..(i + 1) * RECORD_BYTES]
                    .try_into()
                    .unwrap();
                let r = decode_record(&b, &h).unwrap();
                (r.identity.namespace, r.identity.key_bytes)
            })
            .collect();
        let want: Vec<(String, String)> =
            [("", "q"), ("a", "z"), ("kv", "B"), ("kv", "a"), ("kv", "b")]
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect();
        assert_eq!(names, want);
    }

    #[test]
    fn header_free_reservations() {
        let index = DeviceIndex::new();
        assert_eq!(
            index.reserve_store(&k(""), 1).status,
            Status::InvalidArgument
        );
        assert_eq!(
            index.reserve_store(&k(&"a".repeat(257)), 1).status,
            Status::InvalidArgument
        );
        assert_eq!(
            index.reserve_store(&k("zero"), 0).status,
            Status::InvalidArgument
        );
        assert_eq!(index.readable_len(), 0);
        let id = k(&"a".repeat(256));
        let pending = index.reserve_store(&id, u64::MAX);
        assert_eq!(pending.status, Status::Success);
        assert_eq!(pending.token.allocation_id, 1);
        assert_eq!(pending.record.logical_bytes, u64::MAX);
        assert_eq!(pending.record.unit_count, 0);
        assert_eq!(index.reserve_store(&id, 1).status, Status::Busy);
        assert_eq!(
            index.complete_store(&pending.token, &pending.record, Status::DiskFull),
            Status::DiskFull
        );
        let retry = index.reserve_store(&id, 1);
        assert_eq!(retry.status, Status::Success);
        assert_ne!(retry.token.generation, pending.token.generation);
        assert_eq!(
            index.complete_store(&pending.token, &pending.record, Status::Success),
            Status::InvalidArgument
        );
        assert_eq!(
            index.complete_store(&retry.token, &retry.record, Status::Cancelled),
            Status::Cancelled
        );
        assert_eq!(index.readable_len(), 0);
    }

    #[test]
    fn index_does_not_allocate() {
        let d = dev();
        let before = d.alloc.free_units();
        let pending = d.index.reserve_store(&k("mapping-only"), 1);
        assert_eq!(
            (
                pending.record.unit_count,
                d.alloc.free_units(),
                d.alloc.reserved_units()
            ),
            (0, before, 0)
        );
        let mut chosen = pending.record.clone();
        chosen.first_unit = 7;
        chosen.unit_count = 1;
        let mut mismatched = chosen.clone();
        mismatched.allocation_id += 1;
        assert_eq!(
            d.index
                .complete_store(&pending.token, &mismatched, Status::Success),
            Status::InvalidArgument
        );
        assert_eq!(d.index.readable_len(), 0);
        assert_eq!(
            d.index
                .complete_store(&pending.token, &chosen, Status::Success),
            Status::Success
        );
        assert_eq!(d.alloc.free_units(), before);
        let r = rt().block_on(d.index.remove(&chosen.identity));
        assert_eq!(
            (r.status, r.record.clone()),
            (Status::Success, chosen.clone())
        );
        let retry = d.index.reserve_store(&chosen.identity, 1);
        assert_eq!(retry.status, Status::Success);
        assert_ne!(retry.token.generation, pending.token.generation);
        assert_eq!(
            d.index
                .complete_store(&pending.token, &chosen, Status::Success),
            Status::InvalidArgument
        );
        assert_eq!(
            d.index
                .complete_store(&retry.token, &retry.record, Status::DiskFull),
            Status::DiskFull
        );
        assert_eq!(d.index.readable_len(), 0);
    }

    #[test]
    fn manual_write_completions() {
        let mut d = dev();
        let paused = reserve(&mut d, "paused", UNIT + 1);
        assert_eq!(paused.status, Status::Success);
        assert_eq!(reserve(&mut d, "paused", UNIT + 1).status, Status::Busy);
        assert_eq!(d.alloc.reserved_units(), 2);
        let unrelated = reserve(&mut d, "unrelated", 1);
        assert_eq!(
            complete(&mut d, &unrelated, Status::Success),
            Status::Success
        );
        assert_eq!(d.alloc.reserved_units(), 2);
        assert!(!d.index.is_readable(&paused.token.identity));
        assert_eq!(complete(&mut d, &paused, Status::IoError), Status::IoError);
        assert_eq!(d.alloc.reserved_units(), 0);
        assert_eq!(
            d.index
                .complete_store(&paused.token, &paused.record, Status::Success),
            Status::InvalidArgument
        );
        let before = d.alloc.free_units();
        let existing = reserve(&mut d, "unrelated", 1);
        let mismatch = reserve(&mut d, "unrelated", 2);
        assert!(existing.status == Status::Success && existing.already_readable);
        assert_eq!(mismatch.status, Status::InvalidArgument);
        assert_eq!(d.alloc.free_units(), before);
        assert_eq!(
            d.index
                .complete_store(&unrelated.token, &unrelated.record, Status::IoError),
            Status::InvalidArgument
        );
        assert_eq!(d.index.readable_len(), 1);
        accounting(&d);
    }

    #[test]
    fn read_remove_reuse_waits_for_readers() {
        let mut d = dev();
        let old = reserve(&mut d, "reuse", 1);
        assert_eq!(complete(&mut d, &old, Status::Success), Status::Success);
        let id = old.token.identity.clone();
        let r1 = d.index.begin_read(&id, 1);
        let r2 = d.index.begin_read(&id, 1);
        assert!(r1.status == Status::Success && r2.status == Status::Success);
        assert_ne!(r1.token.reader_id, r2.token.reader_id);
        assert_eq!(d.index.begin_read(&id, 2).status, Status::InvalidArgument);

        let rt = rt();
        let local = tokio::task::LocalSet::new();
        let idx = d.index.clone();
        let idc = id.clone();
        let handle = local.spawn_local(async move { idx.remove(&idc).await });
        // Drive the task until it parks on the readers.
        local.block_on(&rt, async { tokio::task::yield_now().await });
        assert!(!handle.is_finished());
        assert_eq!(d.index.readable_len(), 0);
        assert_eq!(d.alloc.allocated_units(), 1);
        assert_eq!(d.index.begin_read(&id, 1).status, Status::NotFound);
        assert_eq!(reserve(&mut d, "reuse", 1).status, Status::Busy);
        let unrelated = reserve(&mut d, "remaining", 14 * UNIT);
        assert_eq!(unrelated.status, Status::Success);
        assert_eq!(unrelated.record.first_unit, 1);
        assert_eq!(
            reserve(&mut d, "full-during-read", 1).status,
            Status::DiskFull
        );
        assert!(d.index.release_read(&r1.token));
        assert!(!d.index.release_read(&r1.token), "duplicate release");
        local.block_on(&rt, async { tokio::task::yield_now().await });
        assert!(!handle.is_finished(), "still waits for last reader");
        assert!(d.index.release_read(&r2.token));
        let removed = local.block_on(&rt, async { handle.await.unwrap() });
        assert_eq!(removed.status, Status::Success);
        assert_eq!(d.alloc.allocated_units(), 1, "index never frees the extent");
        assert!(d.alloc.release(Extent::new(
            removed.record.first_unit,
            removed.record.unit_count
        )));
        let replacement = reserve(&mut d, "reuse", 1);
        assert_eq!(replacement.status, Status::Success);
        assert_eq!(replacement.record.first_unit, old.record.first_unit);
        assert_ne!(replacement.token.allocation_id, old.token.allocation_id);
        assert_ne!(replacement.token.generation, old.token.generation);
        assert_eq!(
            d.index
                .complete_store(&old.token, &old.record, Status::IoError),
            Status::InvalidArgument
        );
        assert_eq!(d.alloc.reserved_units(), 15);
        assert_eq!(
            complete(&mut d, &replacement, Status::Success),
            Status::Success
        );
        let rr = d.index.begin_read(&replacement.token.identity, 1);
        assert!(!d.index.release_read(&r2.token), "stale lease");
        assert!(d.index.release_read(&rr.token));
        assert_eq!(d.alloc.reserved_units(), 14);
        assert_eq!(
            complete(&mut d, &unrelated, Status::Cancelled),
            Status::Cancelled
        );
        accounting(&d);
    }

    #[test]
    fn remove_status_codes() {
        let mut d = dev();
        let rt = rt();
        assert_eq!(
            rt.block_on(d.index.remove(&k("missing"))).status,
            Status::NotFound
        );
        let p = reserve(&mut d, "pending", 1);
        assert_eq!(
            rt.block_on(d.index.remove(&k("pending"))).status,
            Status::Busy
        );
        assert_eq!(complete(&mut d, &p, Status::Success), Status::Success);
        assert_eq!(remove_now(&rt, &mut d, &k("pending")), Status::Success);
        assert_eq!(remove_now(&rt, &mut d, &k("pending")), Status::NotFound);
    }

    #[test]
    fn randomized_transitions() {
        struct Tracked {
            op: EntryResult,
            readable: bool,
        }
        let mut d = dev();
        let mut s = 0x0004_733a_110c_u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let rt = rt();
        let mut live: Vec<Tracked> = vec![];
        let mut counter = 0u64;
        for _ in 0..10000 {
            if live.is_empty() || rnd() % 3 == 0 {
                let op = reserve(&mut d, &counter.to_string(), 1 + rnd() % (4 * UNIT));
                counter += 1;
                if op.status == Status::Success {
                    live.push(Tracked {
                        op,
                        readable: false,
                    });
                } else {
                    assert!(matches!(
                        op.status,
                        Status::DiskFull | Status::FragmentationFull
                    ));
                }
            } else {
                let i = (rnd() % live.len() as u64) as usize;
                if !live[i].readable && rnd() % 2 == 1 {
                    let op = live[i].op.clone();
                    assert_eq!(complete(&mut d, &op, Status::Success), Status::Success);
                    live[i].readable = true;
                } else {
                    let t = live.remove(i);
                    if t.readable {
                        assert_eq!(
                            remove_now(&rt, &mut d, &t.op.token.identity),
                            Status::Success
                        );
                    } else {
                        assert_eq!(complete(&mut d, &t.op, Status::IoError), Status::IoError);
                    }
                }
            }
            accounting(&d);
            let (mut reserved, mut allocated, mut readable) = (0, 0, 0);
            for t in &live {
                if t.readable {
                    allocated += t.op.record.unit_count;
                    readable += 1;
                } else {
                    reserved += t.op.record.unit_count;
                }
            }
            assert_eq!(reserved, d.alloc.reserved_units());
            assert_eq!(allocated, d.alloc.allocated_units());
            assert_eq!(readable, d.index.readable_len());
        }
    }
}
