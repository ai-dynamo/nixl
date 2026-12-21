// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! G3 on-disk record format and device geometry. The device header, the authority blocks and
//! the snapshots are specified in `docs/g3_disk_format.md` and implemented in
//! `snapshot_format.rs`.
//!
//! Everything is little-endian; structs are never dumped.

use super::types::{valid_key, DeviceConfig, Key};

/// Header size in bytes.
pub const HEADER_BYTES: usize = 4096;
/// Record size in bytes.
pub(crate) const RECORD_BYTES: usize = 576;
/// Maximum namespace length.
pub(crate) const MAX_NAMESPACE_BYTES: u32 = 256;
/// Offset of the record region.
pub(crate) const RECORDS_OFFSET: u64 = 4096;

/// Header buffer.
pub type HeaderBuffer = [u8; HEADER_BYTES];
/// Record buffer.
pub(crate) type RecordBuffer = [u8; RECORD_BYTES];

/// Why encoding/decoding failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FormatError {
    /// Record failed structural validation.
    #[error("invalid g3 record: {0}")]
    Record(&'static str),
}

/// A decoded live allocation record.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FileRecord {
    pub allocation_id: u64,
    pub first_unit: u64,
    pub unit_count: u64,
    pub logical_bytes: u64,
    pub identity: Key,
}

/// Computed geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceGeometry {
    pub capacity_bytes: u64,
    pub unit_bytes: u64,
    pub record_capacity: u64,
    pub records_bytes: u64,
    pub data_offset: u64,
    pub data_units: u64,
}

/// The header fields the record codec validates against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileHeader {
    pub uuid: [u8; 16],
    pub flags: u64,
    pub geometry: DeviceGeometry,
    pub min_object_bytes: u64,
    pub max_key_bytes: u32,
    pub live_records: u64,
    pub snapshot_generation: u64,
}

impl Default for FileHeader {
    fn default() -> Self {
        Self {
            uuid: [0; 16],
            flags: 0,
            geometry: DeviceGeometry::default(),
            min_object_bytes: 1,
            max_key_bytes: 256,
            live_records: 0,
            snapshot_generation: 0,
        }
    }
}

/// `a + b`, `None` on overflow.
pub(crate) fn checked_add(a: u64, b: u64) -> Option<u64> {
    a.checked_add(b)
}

/// `a * b`, `None` on overflow.
pub(crate) fn checked_multiply(a: u64, b: u64) -> Option<u64> {
    a.checked_mul(b)
}

/// Round `value` up to a multiple of `alignment`; `None` if `alignment == 0` or on overflow.
pub(crate) fn checked_align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 {
        return None;
    }
    let rem = value % alignment;
    value.checked_add(if rem == 0 { 0 } else { alignment - rem })
}

fn put_le(bytes: &mut [u8], offset: usize, value: u64, width: usize) {
    bytes[offset..offset + width].copy_from_slice(&value.to_le_bytes()[..width]);
}

fn get_le(bytes: &[u8], offset: usize, width: usize) -> u64 {
    let mut b = [0u8; 8];
    b[..width].copy_from_slice(&bytes[offset..offset + width]);
    u64::from_le_bytes(b)
}

fn geometry_for_units(config: &DeviceConfig, units: u64) -> Option<DeviceGeometry> {
    let records_size = checked_align_up(
        checked_multiply(units, RECORD_BYTES as u64)?,
        HEADER_BYTES as u64,
    )?;
    let records_end = checked_add(RECORDS_OFFSET, records_size)?;
    let data_offset = checked_align_up(records_end, config.unit_bytes)?;
    let data_size = checked_multiply(units, config.unit_bytes)?;
    let data_end = checked_add(data_offset, data_size)?;
    if data_end > config.capacity_bytes {
        return None;
    }
    Some(DeviceGeometry {
        capacity_bytes: config.capacity_bytes,
        unit_bytes: config.unit_bytes,
        record_capacity: units,
        records_bytes: records_size,
        data_offset,
        data_units: units,
    })
}

/// Largest positive `U` found by checked binary search; validates the object
/// minimum and key limit. `None` = invalid configuration.
pub fn calculate_geometry(config: &DeviceConfig) -> Option<DeviceGeometry> {
    if config.unit_bytes == 0
        || !config.unit_bytes.is_multiple_of(HEADER_BYTES as u64)
        || config.max_key_bytes == 0
        || config.max_key_bytes > 256
        || config.min_object_bytes == 0
    {
        return None;
    }
    let mut low = 0u64;
    let mut high = config.capacity_bytes / config.unit_bytes;
    while low < high {
        let middle = low + (high - low) / 2 + (high - low) % 2;
        if geometry_for_units(config, middle).is_some() {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    if low == 0 {
        return None;
    }
    geometry_for_units(config, low)
}

/// Compute the current snapshot geometry for test fixtures.
#[doc(hidden)] // test support
pub fn calculate_snapshot_geometry(config: &DeviceConfig) -> Option<DeviceGeometry> {
    let geometry = super::snapshot_format::geometry(config)?;
    Some(DeviceGeometry {
        capacity_bytes: config.capacity_bytes,
        unit_bytes: config.unit_bytes,
        record_capacity: geometry.units,
        records_bytes: geometry.region_bytes - HEADER_BYTES as u64,
        data_offset: geometry.data_offset,
        data_units: geometry.units,
    })
}

/// Standard CRC32C (Castagnoli), init/final complement.
pub(crate) fn crc32c(bytes: &[u8]) -> u32 {
    ::crc32c::crc32c(bytes)
}

/// Encode a record (576 bytes) after full validation against `header`.
pub(crate) fn encode_record(
    record: &FileRecord,
    header: &FileHeader,
    out: &mut RecordBuffer,
) -> Result<(), FormatError> {
    let bad = FormatError::Record;
    if record.allocation_id == 0 {
        return Err(bad("allocation id 0"));
    }
    if !valid_key(&record.identity, header.max_key_bytes) {
        return Err(bad("invalid key"));
    }
    if record.logical_bytes < header.min_object_bytes {
        return Err(bad("logical bytes out of range"));
    }
    let unit = header.geometry.unit_bytes;
    let rounded = checked_align_up(record.logical_bytes, unit).ok_or(bad("rounding"))?;
    if record.unit_count != rounded / unit {
        return Err(bad("unit count"));
    }
    let end = checked_add(record.first_unit, record.unit_count).ok_or(bad("extent overflow"))?;
    if end > header.geometry.data_units {
        return Err(bad("extent beyond data region"));
    }
    let mut e = [0u8; RECORD_BYTES];
    put_le(&mut e, 0, record.allocation_id, 8);
    put_le(&mut e, 8, record.first_unit, 8);
    put_le(&mut e, 16, record.unit_count, 8);
    put_le(&mut e, 24, record.logical_bytes, 8);
    put_le(&mut e, 32, record.identity.namespace.len() as u64, 2);
    put_le(&mut e, 34, record.identity.key_bytes.len() as u64, 2);
    let ns = record.identity.namespace.as_bytes();
    let kb = record.identity.key_bytes.as_bytes();
    e[64..64 + ns.len()].copy_from_slice(ns);
    e[320..320 + kb.len()].copy_from_slice(kb);
    let crc = crc32c(&e);
    put_le(&mut e, 40, crc as u64, 4);
    *out = e;
    Ok(())
}

/// Decode a record: lengths, CRC, then re-encode and compare byte-for-byte.
pub(crate) fn decode_record(
    bytes: &RecordBuffer,
    header: &FileHeader,
) -> Result<FileRecord, FormatError> {
    let bad = FormatError::Record;
    let mut checked = *bytes;
    put_le(&mut checked, 40, 0, 4);
    let ns_len = get_le(bytes, 32, 2) as usize;
    let key_len = get_le(bytes, 34, 2) as usize;
    if ns_len > MAX_NAMESPACE_BYTES as usize
        || key_len > header.max_key_bytes as usize
        || crc32c(&checked) as u64 != get_le(bytes, 40, 4)
    {
        return Err(bad("lengths/crc"));
    }
    // Non-ASCII bytes would also fail `valid_key` in the canonical re-encode.
    let ns = std::str::from_utf8(&bytes[64..64 + ns_len]).map_err(|_| bad("namespace"))?;
    let kb = std::str::from_utf8(&bytes[320..320 + key_len]).map_err(|_| bad("key"))?;
    let decoded = FileRecord {
        allocation_id: get_le(bytes, 0, 8),
        first_unit: get_le(bytes, 8, 8),
        unit_count: get_le(bytes, 16, 8),
        logical_bytes: get_le(bytes, 24, 8),
        identity: Key::new(ns, kb),
    };
    let mut canonical = [0u8; RECORD_BYTES];
    encode_record(&decoded, header, &mut canonical)?;
    if canonical != *bytes {
        return Err(bad("non-canonical encoding"));
    }
    Ok(decoded)
}

/// Fresh RFC 4122 v4 UUID from the OS RNG.
pub fn new_uuid() -> crate::error::Result<[u8; 16]> {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b)
        .map_err(|e| crate::error::Error::runtime(format!("OS random source unavailable: {e}")))?;
    set_uuid_v4_bits(&mut b);
    Ok(b)
}

/// Apply the version-4 / variant-1 bits (`byte[6]`, `byte[8]`).
pub(crate) fn set_uuid_v4_bits(b: &mut [u8; 16]) {
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
}

/// Canonical lowercase 8-4-4-4-12 text of a UUID.
pub fn uuid_to_string(uuid: &[u8; 16]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(36);
    for (i, b) in uuid.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            s.push('-');
        }
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_cases() {
        let mut c = DeviceConfig {
            capacity_bytes: 131072,
            ..Default::default()
        };
        let g = calculate_geometry(&c).unwrap();
        assert_eq!(
            (
                g.data_units,
                g.record_capacity,
                g.records_bytes,
                g.data_offset
            ),
            (1, 1, 4096, 65536)
        );
        c.capacity_bytes = 1048576;
        let g = calculate_geometry(&c).unwrap();
        assert_eq!(
            (g.data_units, g.records_bytes, g.data_offset),
            (15, 12288, 65536)
        );
        c.capacity_bytes = 131071;
        assert!(calculate_geometry(&c).is_none());
        c.capacity_bytes = 131072;
        c.unit_bytes = 4097;
        assert!(calculate_geometry(&c).is_none());
        c.unit_bytes = 0;
        assert!(calculate_geometry(&c).is_none());
        c.unit_bytes = 65536;
        c.min_object_bytes = 0;
        assert!(calculate_geometry(&c).is_none());
        c.min_object_bytes = 1;
        c.max_key_bytes = 257;
        assert!(calculate_geometry(&c).is_none());
        c.max_key_bytes = 256;
        c.capacity_bytes = u64::MAX;
        let g = calculate_geometry(&c).unwrap();
        let data = g.data_units.checked_mul(g.unit_bytes).unwrap();
        assert!(g.data_offset.checked_add(data).is_some());
    }

    #[test]
    fn geometry_u_is_maximal() {
        let mut c = DeviceConfig {
            unit_bytes: 4096,
            ..Default::default()
        };
        let mut cap = 8192u64;
        while cap <= 262144 {
            c.capacity_bytes = cap;
            cap += 997;
            let Some(g) = calculate_geometry(&c) else {
                continue;
            };
            let nu = g.data_units + 1;
            let nr = (nu * 576).div_ceil(4096) * 4096;
            let no = (4096 + nr).div_ceil(4096) * 4096;
            assert!(no + nu * 4096 > c.capacity_bytes);
        }
    }

    #[test]
    fn checked_arithmetic() {
        assert_eq!(checked_add(u64::MAX, 1), None);
        assert_eq!(checked_multiply(u64::MAX, 2), None);
        assert_eq!(checked_align_up(u64::MAX, 4096), None);
        assert_eq!(checked_align_up(1, 0), None);
        assert_eq!(checked_align_up(4096, 4096), Some(4096));
        assert_eq!(checked_align_up(4097, 4096), Some(8192));
    }

    #[test]
    fn crc_vector() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
    }

    fn test_header() -> FileHeader {
        let c = DeviceConfig {
            capacity_bytes: 1048576,
            ..Default::default()
        };
        FileHeader {
            geometry: calculate_geometry(&c).unwrap(),
            ..Default::default()
        }
    }

    #[test]
    fn record_validation_and_canonical_decode() {
        let h = test_header();
        let good = FileRecord {
            allocation_id: 5,
            first_unit: 2,
            unit_count: 2,
            logical_bytes: 65537,
            identity: Key::new("kv", "a\0b"),
        };
        let mut b = [0u8; RECORD_BYTES];
        encode_record(&good, &h, &mut b).unwrap();
        assert_eq!(decode_record(&b, &h).unwrap(), good);
        let mut other = [0u8; RECORD_BYTES];
        for mutate in [
            |r: &mut FileRecord| r.allocation_id = 0,
            |r: &mut FileRecord| r.unit_count = 3,
            |r: &mut FileRecord| r.logical_bytes = 0,
            |r: &mut FileRecord| r.logical_bytes = 15 * 65536 + 1,
            |r: &mut FileRecord| r.first_unit = 14,
            |r: &mut FileRecord| r.first_unit = u64::MAX,
            |r: &mut FileRecord| r.identity.key_bytes.clear(),
            |r: &mut FileRecord| r.identity.namespace = "bad/ns".into(),
        ] {
            let mut r = good.clone();
            mutate(&mut r);
            assert!(encode_record(&r, &h, &mut other).is_err());
        }
        // Non-canonical: set a reserved byte and repair the CRC.
        let mut c = b;
        c[44] = 1;
        c[40..44].fill(0);
        let crc = crc32c(&c);
        c[40..44].copy_from_slice(&crc.to_le_bytes());
        assert!(decode_record(&c, &h).is_err());
        // Padding garbage, CRC bad.
        let mut c = b;
        c[500] = 1;
        assert!(decode_record(&c, &h).is_err());
        // Length beyond max key bytes.
        let mut c = b;
        c[34] = 0xff;
        c[35] = 0x01;
        assert!(decode_record(&c, &h).is_err());
    }

    #[test]
    fn uuid_text_and_bits() {
        let mut u = [0xffu8; 16];
        set_uuid_v4_bits(&mut u);
        assert_eq!(u[6], 0x4f);
        assert_eq!(u[8], 0xbf);
        assert_eq!(uuid_to_string(&u), "ffffffff-ffff-4fff-bfff-ffffffffffff");
        let z: [u8; 16] = std::array::from_fn(|i| i as u8);
        assert_eq!(uuid_to_string(&z), "00010203-0405-0607-0809-0a0b0c0d0e0f");
        let n = new_uuid().unwrap();
        assert_eq!(n[6] >> 4, 4);
        assert_eq!(n[8] >> 6, 2);
        assert_ne!(n, new_uuid().unwrap());
    }
}
