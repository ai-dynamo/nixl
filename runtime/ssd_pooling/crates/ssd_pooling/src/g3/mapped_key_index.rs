// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Relocatable fixed-capacity key table for a fenced shared index region.
//!
//! The caller serializes access and brackets mutations in the region's dirty
//! transaction. Attaching checks only the table header; it never walks keys.

use super::format::FileRecord;
use super::region_layout::{
    decode_mapping_slot_validated, encode_mapping_slot_validated, RegionAssignment,
    RegionMappingSlot,
};
use super::types::Key;

const HEADER: usize = 64;
const BUCKET: usize = 24;
const RECORD: usize = 8 + std::mem::size_of::<RegionMappingSlot>();
const MAGIC: &[u8; 8] = b"G3HASH01";

/// A malformed table, exhausted table, or duplicate key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MappedKeyError {
    Damaged,
    Full,
    Duplicate,
}

/// Result of a bounded cross-thread membership probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MappedMembership {
    Present,
    Absent,
    Unknown,
}

/// Mutable view of an offset-independent shared table.
pub(crate) struct MappedKeyIndex<'a> {
    bytes: &'a mut [u8],
    assignment: &'a RegionAssignment,
    buckets: usize,
}

impl<'a> MappedKeyIndex<'a> {
    /// Space for a maximum number of live mappings at no more than 50% load.
    pub(crate) fn required_bytes(max_entries: u64) -> Option<usize> {
        let buckets = usize::try_from(max_entries.checked_mul(2)?).ok()?;
        HEADER
            .checked_add(buckets.checked_mul(BUCKET)?)?
            .checked_add(usize::try_from(max_entries).ok()?.checked_mul(RECORD)?)
    }

    /// Initialize an exclusively owned, already zero-filled table.
    pub(crate) fn initialize(bytes: &mut [u8], max_entries: u64) -> Result<(), MappedKeyError> {
        let required = Self::required_bytes(max_entries).ok_or(MappedKeyError::Damaged)?;
        if max_entries == 0 || bytes.len() != required {
            return Err(MappedKeyError::Damaged);
        }
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..16].copy_from_slice(&max_entries.to_le_bytes());
        Self::write_header_crc(bytes);
        Ok(())
    }

    /// Attach in constant work after the group header, assignment and clean word are validated.
    pub(crate) fn attach(
        bytes: &'a mut [u8],
        assignment: &'a RegionAssignment,
    ) -> Result<Self, MappedKeyError> {
        if bytes.len() < HEADER
            || &bytes[..8] != MAGIC
            || bytes[48..HEADER].iter().any(|&b| b != 0)
            || u32::from_le_bytes(bytes[40..44].try_into().unwrap()) != crc32c::crc32c(&bytes[..40])
            || bytes[44..48].iter().any(|&b| b != 0)
        {
            return Err(MappedKeyError::Damaged);
        }
        let max = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let high = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let free = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        if max == 0
            || count > high
            || high > max
            || free > high
            || Self::required_bytes(max) != Some(bytes.len())
        {
            return Err(MappedKeyError::Damaged);
        }
        Ok(Self {
            bytes,
            assignment,
            buckets: usize::try_from(max * 2).map_err(|_| MappedKeyError::Damaged)?,
        })
    }

    fn write_header_crc(bytes: &mut [u8]) {
        let crc = crc32c::crc32c(&bytes[..40]);
        bytes[40..44].copy_from_slice(&crc.to_le_bytes());
    }

    fn state(&self, bucket: usize) -> Result<u64, MappedKeyError> {
        let start = HEADER + bucket * BUCKET;
        let bytes = &self.bytes[start..start + BUCKET];
        let hash = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        if hash == 0 {
            if bytes.iter().any(|&b| b != 0) {
                return Err(MappedKeyError::Damaged);
            }
        } else if bytes[20..24].iter().any(|&b| b != 0)
            || u32::from_le_bytes(bytes[16..20].try_into().unwrap()) != crc32c::crc32c(&bytes[..16])
        {
            return Err(MappedKeyError::Damaged);
        }
        Ok(hash)
    }

    fn record_offset(&self, record: usize) -> Result<usize, MappedKeyError> {
        if record >= self.buckets / 2 {
            return Err(MappedKeyError::Damaged);
        }
        Ok(HEADER + self.buckets * BUCKET + record * RECORD)
    }

    fn bucket_record(&self, bucket: usize) -> Result<usize, MappedKeyError> {
        let start = HEADER + bucket * BUCKET + 8;
        let encoded = u64::from_le_bytes(self.bytes[start..start + 8].try_into().unwrap());
        if encoded == 0 || encoded > self.record_high_water() as u64 {
            return Err(MappedKeyError::Damaged);
        }
        usize::try_from(encoded - 1).map_err(|_| MappedKeyError::Damaged)
    }

    fn record(&self, record: usize) -> Result<(usize, FileRecord), MappedKeyError> {
        let start = self.record_offset(record)?;
        if self.bytes[start..start + 8] != u64::MAX.to_le_bytes() {
            return Err(MappedKeyError::Damaged);
        }
        let slot: &RegionMappingSlot = self.bytes[start + 8..start + RECORD].try_into().unwrap();
        decode_mapping_slot_validated(self.assignment, slot)
            .map_err(|_| MappedKeyError::Damaged)?
            .ok_or(MappedKeyError::Damaged)
    }

    fn hash(device: usize, key: &Key) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        for byte in (device as u64)
            .to_le_bytes()
            .into_iter()
            .chain(key.namespace.bytes())
            .chain([0xff])
            .chain(key.key_bytes.bytes())
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
        if hash == 0 {
            1
        } else {
            hash
        }
    }

    fn find(
        &self,
        device: usize,
        key: &Key,
    ) -> Result<(Option<usize>, Option<usize>), MappedKeyError> {
        let hash = Self::hash(device, key);
        let start = (hash % self.buckets as u64) as usize;
        for offset in 0..self.buckets {
            let bucket = (start + offset) % self.buckets;
            let stored = self.state(bucket)?;
            if stored == 0 {
                return Ok((None, Some(bucket)));
            }
            if stored == hash {
                let (owner, record) = self.record(self.bucket_record(bucket)?)?;
                if owner == device && record.identity == *key {
                    return Ok((Some(bucket), None));
                }
            }
        }
        Err(MappedKeyError::Damaged)
    }

    /// Read-only bounded lookup on the owning Agent thread.
    /// Exhausting the budget is unknown, never a false miss.
    pub(crate) fn membership(
        bytes: &[u8],
        assignment: &RegionAssignment,
        device: usize,
        key: &Key,
        max_probes: usize,
    ) -> Result<MappedMembership, MappedKeyError> {
        if bytes.len() < HEADER
            || &bytes[..8] != MAGIC
            || bytes[44..HEADER].iter().any(|&b| b != 0)
            || u32::from_le_bytes(bytes[40..44].try_into().unwrap()) != crc32c::crc32c(&bytes[..40])
        {
            return Err(MappedKeyError::Damaged);
        }
        let max = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let high = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let free = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        if max == 0
            || count > high
            || high > max
            || free > high
            || Self::required_bytes(max) != Some(bytes.len())
        {
            return Err(MappedKeyError::Damaged);
        }
        let buckets = usize::try_from(max * 2).map_err(|_| MappedKeyError::Damaged)?;
        let hash = Self::hash(device, key);
        let start = (hash % buckets as u64) as usize;
        for offset in 0..max_probes.min(buckets) {
            let bucket = (start + offset) % buckets;
            let offset = HEADER + bucket * BUCKET;
            let data = &bytes[offset..offset + BUCKET];
            let stored = u64::from_le_bytes(data[..8].try_into().unwrap());
            if stored == 0 {
                if data.iter().any(|&b| b != 0) {
                    return Err(MappedKeyError::Damaged);
                }
                return Ok(MappedMembership::Absent);
            }
            if data[20..24].iter().any(|&b| b != 0)
                || u32::from_le_bytes(data[16..20].try_into().unwrap())
                    != crc32c::crc32c(&data[..16])
            {
                return Err(MappedKeyError::Damaged);
            }
            if stored == hash {
                let id = u64::from_le_bytes(data[8..16].try_into().unwrap());
                if id == 0 || id > high {
                    return Err(MappedKeyError::Damaged);
                }
                let offset = HEADER + buckets * BUCKET + (id as usize - 1) * RECORD;
                if bytes[offset..offset + 8] != u64::MAX.to_le_bytes() {
                    return Err(MappedKeyError::Damaged);
                }
                let slot: &RegionMappingSlot =
                    bytes[offset + 8..offset + RECORD].try_into().unwrap();
                let (owner, record) = decode_mapping_slot_validated(assignment, slot)
                    .map_err(|_| MappedKeyError::Damaged)?
                    .ok_or(MappedKeyError::Damaged)?;
                if owner == device && record.identity == *key {
                    return Ok(MappedMembership::Present);
                }
            }
        }
        if max_probes >= buckets {
            Err(MappedKeyError::Damaged)
        } else {
            Ok(MappedMembership::Unknown)
        }
    }

    /// Find a committed mapping without building a process-local index.
    pub(crate) fn get(
        &self,
        device: usize,
        key: &Key,
    ) -> Result<Option<FileRecord>, MappedKeyError> {
        self.find(device, key)?
            .0
            .map(|bucket| {
                self.bucket_record(bucket)
                    .and_then(|slot| self.record(slot))
                    .map(|(_, record)| record)
            })
            .transpose()
    }

    /// Predict the arena slot for an insertion, before reserving capture retention.
    pub(crate) fn next_insert_slot(&self) -> Result<usize, MappedKeyError> {
        let max = u64::from_le_bytes(self.bytes[8..16].try_into().unwrap());
        let count = u64::from_le_bytes(self.bytes[16..24].try_into().unwrap());
        if count == max {
            return Err(MappedKeyError::Full);
        }
        let high = u64::from_le_bytes(self.bytes[24..32].try_into().unwrap());
        let free = u64::from_le_bytes(self.bytes[32..40].try_into().unwrap());
        let slot = if free == 0 { high } else { free - 1 };
        let slot = usize::try_from(slot).map_err(|_| MappedKeyError::Damaged)?;
        self.record_offset(slot)?;
        Ok(slot)
    }

    /// Find a record and its stable arena slot for capture retention.
    pub(crate) fn get_with_slot(
        &self,
        device: usize,
        key: &Key,
    ) -> Result<Option<(usize, FileRecord)>, MappedKeyError> {
        let Some(bucket) = self.find(device, key)?.0 else {
            return Ok(None);
        };
        let slot = self.bucket_record(bucket)?;
        let (_, record) = self.record(slot)?;
        Ok(Some((slot, record)))
    }

    /// Insert a validated record. Capacity and duplicate checks precede mutation.
    pub(crate) fn insert(
        &mut self,
        device: usize,
        record: &FileRecord,
    ) -> Result<usize, MappedKeyError> {
        let encoded = encode_mapping_slot_validated(self.assignment, device, record)
            .map_err(|_| MappedKeyError::Damaged)?;
        let (found, vacant) = self.find(device, &record.identity)?;
        if found.is_some() {
            return Err(MappedKeyError::Duplicate);
        }
        let count = u64::from_le_bytes(self.bytes[16..24].try_into().unwrap());
        let max = u64::from_le_bytes(self.bytes[8..16].try_into().unwrap());
        if count == max {
            return Err(MappedKeyError::Full);
        }
        let bucket = vacant.ok_or(MappedKeyError::Full)?;
        let high = u64::from_le_bytes(self.bytes[24..32].try_into().unwrap());
        let free = u64::from_le_bytes(self.bytes[32..40].try_into().unwrap());
        let record_id = if free != 0 {
            let id = usize::try_from(free - 1).map_err(|_| MappedKeyError::Damaged)?;
            let offset = self.record_offset(id)?;
            let next = u64::from_le_bytes(self.bytes[offset..offset + 8].try_into().unwrap());
            if next > high
                || next == free
                || self.bytes[offset + 8..offset + RECORD]
                    .iter()
                    .any(|&b| b != 0)
            {
                return Err(MappedKeyError::Damaged);
            }
            self.bytes[32..40].copy_from_slice(&next.to_le_bytes());
            id
        } else {
            if high >= max {
                return Err(MappedKeyError::Damaged);
            }
            self.bytes[24..32].copy_from_slice(&(high + 1).to_le_bytes());
            usize::try_from(high).map_err(|_| MappedKeyError::Damaged)?
        };
        let record_offset = self.record_offset(record_id)?;
        self.bytes[record_offset..record_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        self.bytes[record_offset + 8..record_offset + RECORD].copy_from_slice(&encoded);
        let start = HEADER + bucket * BUCKET;
        self.bytes[start..start + 8]
            .copy_from_slice(&Self::hash(device, &record.identity).to_le_bytes());
        self.bytes[start + 8..start + 16].copy_from_slice(&(record_id as u64 + 1).to_le_bytes());
        let crc = crc32c::crc32c(&self.bytes[start..start + 16]);
        self.bytes[start + 16..start + 20].copy_from_slice(&crc.to_le_bytes());
        self.bytes[16..24].copy_from_slice(&(count + 1).to_le_bytes());
        Self::write_header_crc(self.bytes);
        Ok(record_id)
    }

    /// Remove one mapping and compact its probe chain.
    #[cfg(test)]
    pub(crate) fn remove(
        &mut self,
        device: usize,
        key: &Key,
    ) -> Result<Option<FileRecord>, MappedKeyError> {
        Ok(self
            .remove_with_slot(device, key)?
            .map(|(_, record)| record))
    }

    /// Remove a mapping and return its stable arena slot for capture deltas.
    pub(crate) fn remove_with_slot(
        &mut self,
        device: usize,
        key: &Key,
    ) -> Result<Option<(usize, FileRecord)>, MappedKeyError> {
        let Some(bucket) = self.find(device, key)?.0 else {
            return Ok(None);
        };
        let record_id = self.bucket_record(bucket)?;
        let (_, record) = self.record(record_id)?;
        let count = u64::from_le_bytes(self.bytes[16..24].try_into().unwrap());
        let next = count.checked_sub(1).ok_or(MappedKeyError::Damaged)?;
        // Backshift entries whose probe path crosses the hole. This avoids
        // permanent tombstones and preserves lookup termination after churn.
        let mut hole = bucket;
        let mut cursor = (hole + 1) % self.buckets;
        for _ in 0..self.buckets {
            if self.state(cursor)? == 0 {
                break;
            }
            let home = (self.state(cursor)? % self.buckets as u64) as usize;
            let distance = |from: usize, to: usize| (to + self.buckets - from) % self.buckets;
            if distance(home, hole) < distance(home, cursor) {
                let from = HEADER + cursor * BUCKET;
                let to = HEADER + hole * BUCKET;
                self.bytes.copy_within(from..from + BUCKET, to);
                hole = cursor;
            }
            cursor = (cursor + 1) % self.buckets;
            if cursor == bucket {
                return Err(MappedKeyError::Damaged);
            }
        }
        let start = HEADER + hole * BUCKET;
        self.bytes[start..start + BUCKET].fill(0);
        let offset = self.record_offset(record_id)?;
        let free = u64::from_le_bytes(self.bytes[32..40].try_into().unwrap());
        self.bytes[offset..offset + 8].copy_from_slice(&free.to_le_bytes());
        self.bytes[offset + 8..offset + RECORD].fill(0);
        self.bytes[32..40].copy_from_slice(&(record_id as u64 + 1).to_le_bytes());
        self.bytes[16..24].copy_from_slice(&next.to_le_bytes());
        Self::write_header_crc(self.bytes);
        Ok(Some((record_id, record)))
    }

    /// Visit a stable record slot for bounded snapshot capture.
    pub(crate) fn record_at(
        &self,
        slot: usize,
    ) -> Result<Option<(usize, FileRecord)>, MappedKeyError> {
        let offset = self.record_offset(slot)?;
        let state = u64::from_le_bytes(self.bytes[offset..offset + 8].try_into().unwrap());
        if state == u64::MAX {
            self.record(slot).map(Some)
        } else {
            let high = self.record_high_water();
            if slot >= high
                || state > high as u64
                || state == slot as u64 + 1
                || self.bytes[offset + 8..offset + RECORD]
                    .iter()
                    .any(|&b| b != 0)
            {
                return Err(MappedKeyError::Damaged);
            }
            Ok(None)
        }
    }

    /// Exclusive high-water mark for a capture cursor.
    pub(crate) fn record_high_water(&self) -> usize {
        u64::from_le_bytes(self.bytes[24..32].try_into().unwrap()) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g3::region_layout::RegionDevice;

    fn assignment() -> RegionAssignment {
        RegionAssignment {
            group: b"group".to_vec(),
            namespace: b"ns".to_vec(),
            compatibility_digest: [3; 32],
            devices: vec![RegionDevice {
                identity: [1; 32],
                incarnation: [2; 16],
                capacity_bytes: 23 * 1024 * 1024,
                unit_bytes: 1024 * 1024,
                min_object_bytes: 1,
                max_key_bytes: 256,
                data_units: 22,
                data_offset: 1024 * 1024,
                snapshot_region_bytes: 20480,
            }],
        }
    }

    fn record(n: u64) -> FileRecord {
        FileRecord {
            allocation_id: n + 1,
            first_unit: n % 22,
            unit_count: 1,
            logical_bytes: 16,
            identity: Key::new("ns", format!("key-{n}")),
        }
    }

    #[test]
    fn attaches_without_rebuilding_and_survives_churn() {
        let assignment = assignment();
        let mut bytes = vec![0; MappedKeyIndex::required_bytes(16).unwrap()];
        MappedKeyIndex::initialize(&mut bytes, 16).unwrap();
        {
            let mut index = MappedKeyIndex::attach(&mut bytes, &assignment).unwrap();
            for n in 0..16 {
                let slot = index.next_insert_slot().unwrap();
                assert_eq!(index.insert(0, &record(n)).unwrap(), slot);
                assert_eq!(
                    index.get_with_slot(0, &record(n).identity).unwrap(),
                    Some((slot, record(n)))
                );
            }
            assert_eq!(index.insert(0, &record(16)), Err(MappedKeyError::Full));
            for n in 0..500 {
                let old = record(n);
                assert_eq!(index.remove(0, &old.identity).unwrap(), Some(old));
                index.insert(0, &record(n + 16)).unwrap();
                for live in n + 1..=n + 16 {
                    let expected = record(live);
                    assert_eq!(index.get(0, &expected.identity).unwrap(), Some(expected));
                }
            }
        }
        assert_eq!(
            MappedKeyIndex::membership(&bytes, &assignment, 0, &record(500).identity, 32),
            Ok(MappedMembership::Present)
        );
        assert_eq!(
            MappedKeyIndex::membership(&bytes, &assignment, 0, &record(600).identity, 0),
            Ok(MappedMembership::Unknown)
        );
        let index = MappedKeyIndex::attach(&mut bytes, &assignment).unwrap();
        assert_eq!(index.record_high_water(), 16);
        for slot in 0..index.record_high_water() {
            assert!(index.record_at(slot).unwrap().is_some());
        }
        for n in 500..516 {
            let expected = record(n);
            assert_eq!(index.get(0, &expected.identity).unwrap(), Some(expected));
        }
        let mut relocated = index.bytes.to_vec();
        let relocated = MappedKeyIndex::attach(&mut relocated, &assignment).unwrap();
        assert_eq!(
            relocated.get(0, &record(500).identity).unwrap(),
            Some(record(500))
        );
    }

    #[test]
    fn corrupted_bucket_is_reported() {
        let assignment = assignment();
        let mut bytes = vec![0; MappedKeyIndex::required_bytes(4).unwrap()];
        MappedKeyIndex::initialize(&mut bytes, 4).unwrap();
        let value = record(1);
        MappedKeyIndex::attach(&mut bytes, &assignment)
            .unwrap()
            .insert(0, &value)
            .unwrap();
        let bucket = (MappedKeyIndex::hash(0, &value.identity) % 8) as usize;
        bytes[HEADER + bucket * BUCKET + 8] ^= 1;
        let index = MappedKeyIndex::attach(&mut bytes, &assignment).unwrap();
        assert_eq!(index.get(0, &value.identity), Err(MappedKeyError::Damaged));
    }
}
