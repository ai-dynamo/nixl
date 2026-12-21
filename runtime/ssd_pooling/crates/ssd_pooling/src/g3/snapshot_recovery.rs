// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Streaming validation of an authoritative snapshot before exposing its index.

use super::device_index::{DeviceIndex, SnapshotReconstruction};
use super::extent_allocator::ExtentAllocator;
use super::format::{decode_record, DeviceGeometry, FileHeader, FileRecord, RECORD_BYTES};
use super::local_g3::{AlignedBuf, LocalG3};
use super::snapshot_codec::SnapshotDecoder;
use super::snapshot_format::{Authority, DeviceHeader, SnapshotHeader};
use super::types::DeviceConfig;

const ALIGN: usize = 4096;
const READ_BYTES: usize = 1024 * 1024;

/// Validate the selected encoded image without decoding its records.
pub(super) async fn validate_encoded_snapshot(
    store: &LocalG3,
    fd: i32,
    device: DeviceHeader,
    authority: Authority,
) -> Option<u64> {
    let started = std::time::Instant::now();
    let region_offset =
        3 * ALIGN as u64 + u64::from(authority.region) * device.geometry.region_bytes;
    let header_buf = AlignedBuf::new(ALIGN)?;
    if !store
        .metadata_io(fd, &header_buf, region_offset, false)
        .await
    {
        return None;
    }
    let bytes: &[u8; ALIGN] = header_buf.as_slice().try_into().ok()?;
    let header = SnapshotHeader::decode(bytes, device.geometry)?;
    let crc = u32::from_le_bytes(bytes[88..92].try_into().ok()?);
    if header.incarnation != device.incarnation
        || header.generation != authority.generation
        || crc != authority.snapshot_crc
    {
        return None;
    }
    let mut offset = 0u64;
    let mut encoded_crc = 0u32;
    while offset < header.encoded_len {
        let useful = (header.encoded_len - offset).min(READ_BYTES as u64) as usize;
        let aligned = useful.div_ceil(ALIGN) * ALIGN;
        let buf = AlignedBuf::new(aligned)?;
        if !store
            .metadata_io(fd, &buf, region_offset + ALIGN as u64 + offset, false)
            .await
        {
            return None;
        }
        if buf.as_slice()[useful..].iter().any(|&byte| byte != 0) {
            return None;
        }
        encoded_crc = crc32c::crc32c_append(encoded_crc, &buf.as_slice()[..useful]);
        offset += useful as u64;
        tokio::task::yield_now().await;
    }
    let valid = encoded_crc == header.encoded_crc;
    tracing::debug!(
        encoded_bytes = header.encoded_len,
        verify_us = started.elapsed().as_micros() as u64,
        valid,
        "g3: checked encoded SSD snapshot integrity"
    );
    valid.then_some(header.cutoff)
}

/// Recover a selected snapshot, without ever trying a lower authority on error.
pub(super) async fn recover_snapshot(
    store: &LocalG3,
    fd: i32,
    config: &DeviceConfig,
    device: DeviceHeader,
    authority: Authority,
) -> Option<(DeviceIndex, ExtentAllocator)> {
    let mut builder = SnapshotReconstruction::new(device.geometry.units);
    let cutoff = recover_snapshot_into(store, fd, config, device, authority, |records| {
        records.drain(..).all(|record| builder.push_record(record))
    })
    .await?;
    Some(builder.finish(cutoff))
}

/// Decode and validate into a sink which remains unpublished until this returns.
pub(super) async fn recover_snapshot_into(
    store: &LocalG3,
    fd: i32,
    config: &DeviceConfig,
    device: DeviceHeader,
    authority: Authority,
    mut sink: impl FnMut(&mut Vec<FileRecord>) -> bool,
) -> Option<u64> {
    let region_offset =
        3 * ALIGN as u64 + u64::from(authority.region) * device.geometry.region_bytes;
    let header_buf = AlignedBuf::new(ALIGN)?;
    if !store
        .metadata_io(fd, &header_buf, region_offset, false)
        .await
    {
        return None;
    }
    let header_bytes: &[u8; ALIGN] = header_buf.as_slice().try_into().ok()?;
    let header = SnapshotHeader::decode(header_bytes, device.geometry)?;
    let header_crc = u32::from_le_bytes(header_bytes[88..92].try_into().ok()?);
    if header.incarnation != device.incarnation
        || header.generation != authority.generation
        || header_crc != authority.snapshot_crc
    {
        return None;
    }
    let record_header = FileHeader {
        uuid: device.incarnation,
        geometry: DeviceGeometry {
            capacity_bytes: config.capacity_bytes,
            unit_bytes: config.unit_bytes,
            record_capacity: device.geometry.units,
            records_bytes: device.geometry.region_bytes - ALIGN as u64,
            data_offset: device.geometry.data_offset,
            data_units: device.geometry.units,
        },
        min_object_bytes: config.min_object_bytes,
        max_key_bytes: config.max_key_bytes,
        ..Default::default()
    };
    let mut reader = RecordReader::new(&record_header, header, &mut sink);
    let mut decoder = if header.codec == 1 {
        Some(SnapshotDecoder::new(header.decoded_len).ok()?)
    } else {
        None
    };
    let mut offset = 0u64;
    let mut encoded_crc = 0u32;
    while offset < header.encoded_len {
        let remaining = header.encoded_len - offset;
        let useful = remaining.min(READ_BYTES as u64) as usize;
        let aligned = useful.div_ceil(ALIGN) * ALIGN;
        let buf = AlignedBuf::new(aligned)?;
        if !store
            .metadata_io(fd, &buf, region_offset + ALIGN as u64 + offset, false)
            .await
        {
            return None;
        }
        let data = &buf.as_slice()[..useful];
        if buf.as_slice()[useful..].iter().any(|&byte| byte != 0) {
            return None;
        }
        encoded_crc = crc32c::crc32c_append(encoded_crc, data);
        if decoder.is_some() {
            let mut encoded = data;
            while !encoded.is_empty() {
                let mut codec = decoder.take()?;
                let input = encoded[..encoded.len().min(128 * 1024)].to_vec();
                let (returned, consumed, output) = tokio::task::spawn_blocking(move || {
                    let (consumed, output) = codec.step(&input)?;
                    Ok::<_, std::io::Error>((codec, consumed, output))
                })
                .await
                .ok()?
                .ok()?;
                decoder = Some(returned);
                if consumed == 0 && output.is_empty() {
                    return None;
                }
                if !reader.push(&output) {
                    return None;
                }
                encoded = &encoded[consumed..];
                tokio::task::yield_now().await;
            }
        } else {
            for chunk in data.chunks(128 * 1024) {
                if !reader.push(chunk) {
                    return None;
                }
                tokio::task::yield_now().await;
            }
        }
        offset += useful as u64;
        tokio::task::yield_now().await;
    }
    if let Some(mut codec) = decoder {
        while !codec.is_finished() {
            let (returned, output) = tokio::task::spawn_blocking(move || {
                let (_, output) = codec.step(&[])?;
                Ok::<_, std::io::Error>((codec, output))
            })
            .await
            .ok()?
            .ok()?;
            codec = returned;
            if output.is_empty() && !codec.is_finished() {
                return None;
            }
            if !reader.push(&output) {
                return None;
            }
            tokio::task::yield_now().await;
        }
        codec.finish().ok()?;
    }
    if encoded_crc != header.encoded_crc {
        return None;
    }
    reader.finish()
}

struct RecordReader<'a, F> {
    header: &'a FileHeader,
    snapshot: SnapshotHeader,
    sink: F,
    records: Vec<FileRecord>,
    partial: Vec<u8>,
    count: u64,
    bytes: u64,
    crc: u32,
}

impl<'a, F: FnMut(&mut Vec<FileRecord>) -> bool> RecordReader<'a, F> {
    fn new(header: &'a FileHeader, snapshot: SnapshotHeader, sink: F) -> Self {
        Self {
            header,
            snapshot,
            sink,
            records: Vec::new(),
            partial: Vec::with_capacity(RECORD_BYTES),
            count: 0,
            bytes: 0,
            crc: 0,
        }
    }

    fn push(&mut self, mut data: &[u8]) -> bool {
        let Some(bytes) = self.bytes.checked_add(data.len() as u64) else {
            return false;
        };
        if bytes > self.snapshot.decoded_len {
            return false;
        }
        self.bytes = bytes;
        self.crc = crc32c::crc32c_append(self.crc, data);
        while !data.is_empty() {
            let take = (RECORD_BYTES - self.partial.len()).min(data.len());
            self.partial.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.partial.len() == RECORD_BYTES {
                let Ok(bytes) = self.partial.as_slice().try_into() else {
                    return false;
                };
                let Ok(record) = decode_record(bytes, self.header) else {
                    return false;
                };
                self.records.push(record);
                self.count += 1;
                self.partial.clear();
            }
        }
        self.records.is_empty() || (self.sink)(&mut self.records)
    }

    fn finish(self) -> Option<u64> {
        (self.partial.is_empty()
            && self.bytes == self.snapshot.decoded_len
            && self.count == self.snapshot.records
            && self.crc == self.snapshot.decoded_crc)
            .then_some(self.snapshot.cutoff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g3::format::{encode_record, FileRecord};
    use crate::g3::types::Key;

    #[test]
    fn record_reader_rejects_duplicate_and_corrupt_records() {
        let header = FileHeader {
            geometry: DeviceGeometry {
                unit_bytes: 4096,
                data_units: 2,
                ..Default::default()
            },
            min_object_bytes: 1,
            max_key_bytes: 256,
            ..Default::default()
        };
        let record = FileRecord {
            allocation_id: 1,
            first_unit: 0,
            unit_count: 1,
            logical_bytes: 20,
            identity: Key::new("ns", "key"),
        };
        let mut bytes = [0; RECORD_BYTES];
        encode_record(&record, &header, &mut bytes).unwrap();
        let snapshot = SnapshotHeader {
            incarnation: [1; 16],
            generation: 1,
            cutoff: 2,
            records: 1,
            codec: 0,
            encoded_len: RECORD_BYTES as u64,
            decoded_len: RECORD_BYTES as u64,
            encoded_crc: crc32c::crc32c(&bytes),
            decoded_crc: crc32c::crc32c(&bytes),
        };
        let mut builder = SnapshotReconstruction::new(header.geometry.data_units);
        let mut reader = RecordReader::new(&header, snapshot, |records: &mut Vec<FileRecord>| {
            records.drain(..).all(|r| builder.push_record(r))
        });
        assert!(reader.push(&bytes[..100]));
        assert!(reader.push(&bytes[100..]));
        let cutoff = reader.finish().unwrap();
        let (index, allocator) = builder.finish(cutoff);
        assert_eq!(index.readable_len(), 1);
        assert!(allocator.valid());
        assert_eq!(allocator.allocated_units(), 1);
        assert_eq!(allocator.free_units(), 1);
        // A failed destination must abort recovery even for a valid record.
        assert!(!RecordReader::new(&header, snapshot, |_| false).push(&bytes));
        let mut corrupt = bytes;
        corrupt[60] ^= 1;
        assert!(!RecordReader::new(&header, snapshot, |_| true).push(&corrupt));
        let duplicate = SnapshotHeader {
            records: 2,
            decoded_len: 2 * RECORD_BYTES as u64,
            ..snapshot
        };
        let mut builder = SnapshotReconstruction::new(header.geometry.data_units);
        let mut reader = RecordReader::new(&header, duplicate, |records: &mut Vec<FileRecord>| {
            records.drain(..).all(|r| builder.push_record(r))
        });
        assert!(reader.push(&bytes));
        assert!(!reader.push(&bytes));
    }
}
