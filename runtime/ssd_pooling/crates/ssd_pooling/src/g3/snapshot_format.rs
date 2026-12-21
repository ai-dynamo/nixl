// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Pure geometry and authority validation for the proposed snapshot format.

use super::format::{checked_add, checked_align_up, checked_multiply, crc32c};
use super::types::DeviceConfig;

const ALIGN: u64 = 4096;
const RECORD_BYTES: u64 = 576;
const PREFIX: u64 = 3 * ALIGN;
const AUTHORITY_MAGIC: &[u8; 8] = b"G3AUTH02";
const AUTHORITY_CRC: usize = 56;

/// The reserved geometry; independent of how much of each image is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SnapshotGeometry {
    pub units: u64,
    pub region_bytes: u64,
    pub data_offset: u64,
}

fn for_units(config: &DeviceConfig, units: u64) -> Option<SnapshotGeometry> {
    let raw = checked_multiply(units, RECORD_BYTES)?;
    let region_bytes = checked_align_up(checked_add(ALIGN, raw)?, ALIGN)?;
    let metadata = checked_add(PREFIX, checked_multiply(2, region_bytes)?)?;
    let data_offset = checked_align_up(metadata, config.unit_bytes)?;
    let end = checked_add(data_offset, checked_multiply(units, config.unit_bytes)?)?;
    (end <= config.capacity_bytes).then_some(SnapshotGeometry {
        units,
        region_bytes,
        data_offset,
    })
}

/// Find the largest payload capacity after reserving both worst-case regions.
pub(super) fn geometry(config: &DeviceConfig) -> Option<SnapshotGeometry> {
    if config.unit_bytes == 0
        || !config.unit_bytes.is_multiple_of(ALIGN)
        || config.max_key_bytes == 0
        || config.max_key_bytes > 256
        || config.min_object_bytes == 0
    {
        return None;
    }
    let mut low = 0;
    let mut high = config.capacity_bytes / config.unit_bytes;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if for_units(config, middle).is_some() {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    if low == 0 {
        return None;
    }
    for_units(config, low)
}

/// Stable device identity and geometry; RESET permits interruption-safe initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DeviceHeader {
    pub incarnation: [u8; 16],
    pub reset: bool,
    pub geometry: SnapshotGeometry,
}

impl DeviceHeader {
    pub fn encode(self, config: &DeviceConfig) -> Option<[u8; ALIGN as usize]> {
        if geometry(config)? != self.geometry {
            return None;
        }
        let mut out = [0; ALIGN as usize];
        out[..8].copy_from_slice(b"NIXLG3F2");
        out[8..12].copy_from_slice(&2u32.to_le_bytes());
        out[12..16].copy_from_slice(&(ALIGN as u32).to_le_bytes());
        out[16..32].copy_from_slice(&self.incarnation);
        out[32..36].copy_from_slice(&(if self.reset { 1u32 } else { 2u32 }).to_le_bytes());
        out[40..48].copy_from_slice(&config.capacity_bytes.to_le_bytes());
        out[48..56].copy_from_slice(&config.unit_bytes.to_le_bytes());
        out[56..64].copy_from_slice(&config.min_object_bytes.to_le_bytes());
        // Bytes 64..72 are reserved and zero.
        out[72..76].copy_from_slice(&config.max_key_bytes.to_le_bytes());
        out[76..80].copy_from_slice(&256u32.to_le_bytes());
        out[80..84].copy_from_slice(&(RECORD_BYTES as u32).to_le_bytes());
        out[88..96].copy_from_slice(&self.geometry.units.to_le_bytes());
        out[96..104].copy_from_slice(&self.geometry.region_bytes.to_le_bytes());
        out[104..112].copy_from_slice(&self.geometry.data_offset.to_le_bytes());
        let crc = crc32c(&out);
        out[112..116].copy_from_slice(&crc.to_le_bytes());
        Some(out)
    }

    pub fn decode(bytes: &[u8; ALIGN as usize], config: &DeviceConfig) -> Option<Self> {
        let state = u32::from_le_bytes(bytes[32..36].try_into().ok()?);
        let header = Self {
            incarnation: bytes[16..32].try_into().ok()?,
            reset: match state {
                1 => true,
                2 => false,
                _ => return None,
            },
            geometry: SnapshotGeometry {
                units: u64::from_le_bytes(bytes[88..96].try_into().ok()?),
                region_bytes: u64::from_le_bytes(bytes[96..104].try_into().ok()?),
                data_offset: u64::from_le_bytes(bytes[104..112].try_into().ok()?),
            },
        };
        (header.encode(config)? == *bytes).then_some(header)
    }
}

/// One independently checked authority block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Authority {
    pub incarnation: [u8; 16],
    pub sequence: u64,
    pub generation: u64,
    pub region: u32,
    pub snapshot_crc: u32,
}

impl Authority {
    pub fn encode(self) -> Option<[u8; ALIGN as usize]> {
        if self.sequence == 0 || self.generation == 0 || self.region > 1 {
            return None;
        }
        let mut out = [0; ALIGN as usize];
        out[..8].copy_from_slice(AUTHORITY_MAGIC);
        out[8..12].copy_from_slice(&2u32.to_le_bytes());
        out[12..16].copy_from_slice(&(ALIGN as u32).to_le_bytes());
        out[16..32].copy_from_slice(&self.incarnation);
        out[32..40].copy_from_slice(&self.sequence.to_le_bytes());
        out[40..48].copy_from_slice(&self.generation.to_le_bytes());
        out[48..52].copy_from_slice(&self.region.to_le_bytes());
        out[52..56].copy_from_slice(&self.snapshot_crc.to_le_bytes());
        let crc = crc32c(&out);
        out[AUTHORITY_CRC..AUTHORITY_CRC + 4].copy_from_slice(&crc.to_le_bytes());
        Some(out)
    }

    pub fn decode(bytes: &[u8; ALIGN as usize]) -> Option<Self> {
        if &bytes[..8] != AUTHORITY_MAGIC
            || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != 2
            || u32::from_le_bytes(bytes[12..16].try_into().ok()?) != ALIGN as u32
            || bytes[60..].iter().any(|&b| b != 0)
        {
            return None;
        }
        let mut checked = *bytes;
        let expected = u32::from_le_bytes(bytes[AUTHORITY_CRC..60].try_into().ok()?);
        checked[AUTHORITY_CRC..60].fill(0);
        if crc32c(&checked) != expected {
            return None;
        }
        let result = Self {
            incarnation: bytes[16..32].try_into().ok()?,
            sequence: u64::from_le_bytes(bytes[32..40].try_into().ok()?),
            generation: u64::from_le_bytes(bytes[40..48].try_into().ok()?),
            region: u32::from_le_bytes(bytes[48..52].try_into().ok()?),
            snapshot_crc: u32::from_le_bytes(bytes[52..56].try_into().ok()?),
        };
        (result.sequence != 0 && result.generation != 0 && result.region <= 1).then_some(result)
    }
}

/// Require both blocks to validate; never fall back when a block is damaged.
pub(super) fn select_authority(
    blocks: &[[u8; ALIGN as usize]; 2],
    incarnation: &[u8; 16],
) -> Option<Authority> {
    let a = Authority::decode(&blocks[0])?;
    let b = Authority::decode(&blocks[1])?;
    if &a.incarnation != incarnation || &b.incarnation != incarnation || a.sequence == b.sequence {
        return None;
    }
    Some(if a.sequence > b.sequence { a } else { b })
}

/// A snapshot header; the encoded body and zero alignment padding follow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SnapshotHeader {
    pub incarnation: [u8; 16],
    pub generation: u64,
    pub cutoff: u64,
    pub records: u64,
    pub codec: u32,
    pub encoded_len: u64,
    pub decoded_len: u64,
    pub encoded_crc: u32,
    pub decoded_crc: u32,
}

impl SnapshotHeader {
    fn valid(self, geometry: SnapshotGeometry) -> bool {
        self.generation != 0
            && self.records <= geometry.units
            && self.codec <= 1
            && self.records.checked_mul(RECORD_BYTES) == Some(self.decoded_len)
            && self.encoded_len <= self.decoded_len
            && (if self.codec == 0 {
                self.encoded_len == self.decoded_len
            } else {
                self.encoded_len < self.decoded_len
            })
            && checked_add(ALIGN, self.encoded_len)
                .and_then(|n| checked_align_up(n, ALIGN))
                .is_some_and(|n| n <= geometry.region_bytes)
    }

    pub fn encode(self, geometry: SnapshotGeometry) -> Option<[u8; ALIGN as usize]> {
        if !self.valid(geometry) {
            return None;
        }
        let mut out = [0; ALIGN as usize];
        out[..8].copy_from_slice(b"G3SNAP02");
        out[8..12].copy_from_slice(&2u32.to_le_bytes());
        out[12..16].copy_from_slice(&(ALIGN as u32).to_le_bytes());
        out[16..32].copy_from_slice(&self.incarnation);
        out[32..40].copy_from_slice(&self.generation.to_le_bytes());
        out[40..48].copy_from_slice(&self.cutoff.to_le_bytes());
        out[48..56].copy_from_slice(&self.records.to_le_bytes());
        out[56..60].copy_from_slice(&self.codec.to_le_bytes());
        out[60..64].copy_from_slice(&1u32.to_le_bytes());
        out[64..72].copy_from_slice(&self.encoded_len.to_le_bytes());
        out[72..80].copy_from_slice(&self.decoded_len.to_le_bytes());
        out[80..84].copy_from_slice(&self.encoded_crc.to_le_bytes());
        out[84..88].copy_from_slice(&self.decoded_crc.to_le_bytes());
        let crc = crc32c(&out);
        out[88..92].copy_from_slice(&crc.to_le_bytes());
        Some(out)
    }

    pub fn decode(bytes: &[u8; ALIGN as usize], geometry: SnapshotGeometry) -> Option<Self> {
        if &bytes[..8] != b"G3SNAP02"
            || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != 2
            || u32::from_le_bytes(bytes[12..16].try_into().ok()?) != ALIGN as u32
            || u32::from_le_bytes(bytes[60..64].try_into().ok()?) != 1
            || bytes[92..].iter().any(|&b| b != 0)
        {
            return None;
        }
        let mut checked = *bytes;
        let expected = u32::from_le_bytes(bytes[88..92].try_into().ok()?);
        checked[88..92].fill(0);
        if crc32c(&checked) != expected {
            return None;
        }
        let result = Self {
            incarnation: bytes[16..32].try_into().ok()?,
            generation: u64::from_le_bytes(bytes[32..40].try_into().ok()?),
            cutoff: u64::from_le_bytes(bytes[40..48].try_into().ok()?),
            records: u64::from_le_bytes(bytes[48..56].try_into().ok()?),
            codec: u32::from_le_bytes(bytes[56..60].try_into().ok()?),
            encoded_len: u64::from_le_bytes(bytes[64..72].try_into().ok()?),
            decoded_len: u64::from_le_bytes(bytes[72..80].try_into().ok()?),
            encoded_crc: u32::from_le_bytes(bytes[80..84].try_into().ok()?),
            decoded_crc: u32::from_le_bytes(bytes[84..88].try_into().ok()?),
        };
        result.valid(geometry).then_some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_examples_and_bounds() {
        let mut config = DeviceConfig {
            capacity_bytes: 131072,
            ..Default::default()
        };
        assert_eq!(
            geometry(&config),
            Some(SnapshotGeometry {
                units: 1,
                region_bytes: 8192,
                data_offset: 65536,
            })
        );
        config.capacity_bytes = 1 << 40;
        assert_eq!(
            geometry(&config),
            Some(SnapshotGeometry {
                units: 16487398,
                region_bytes: 9496748032,
                data_offset: 18993512448,
            })
        );
        config.unit_bytes = 4096;
        config.capacity_bytes = 32767;
        assert_eq!(geometry(&config), None);
        config.capacity_bytes = 32768;
        assert_eq!(geometry(&config).unwrap().units, 1);
    }

    #[test]
    fn nonzero_reserved_header_bytes_are_rejected() {
        let config = DeviceConfig {
            capacity_bytes: 131072,
            ..Default::default()
        };
        let header = DeviceHeader {
            incarnation: [4; 16],
            reset: false,
            geometry: geometry(&config).unwrap(),
        };
        let current = header.encode(&config).unwrap();
        assert_eq!(current[64..72], [0; 8]);
        assert_eq!(DeviceHeader::decode(&current, &config), Some(header));
        // Also with a valid CRC.
        let mut reserved = current;
        reserved[64..72].copy_from_slice(&65536u64.to_le_bytes());
        reserved[112..116].fill(0);
        let crc = crc32c(&reserved);
        reserved[112..116].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(DeviceHeader::decode(&reserved, &config), None);
    }

    #[test]
    fn reset_and_active_headers_require_exact_configuration() {
        let config = DeviceConfig {
            capacity_bytes: 131072,
            ..Default::default()
        };
        let header = DeviceHeader {
            incarnation: [9; 16],
            reset: true,
            geometry: geometry(&config).unwrap(),
        };
        let bytes = header.encode(&config).unwrap();
        assert_eq!(DeviceHeader::decode(&bytes, &config), Some(header));
        let active = DeviceHeader {
            reset: false,
            ..header
        };
        assert_eq!(
            DeviceHeader::decode(&active.encode(&config).unwrap(), &config),
            Some(active)
        );
        let mut corrupt = bytes;
        corrupt[37] = 1;
        corrupt[112..116].fill(0);
        let crc = crc32c(&corrupt);
        corrupt[112..116].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(DeviceHeader::decode(&corrupt, &config), None);
        let other = DeviceConfig {
            capacity_bytes: 262144,
            ..config
        };
        assert_eq!(DeviceHeader::decode(&bytes, &other), None);
    }

    #[test]
    fn snapshot_header_validates_lengths_and_integrity() {
        let geometry = SnapshotGeometry {
            units: 2,
            region_bytes: 8192,
            data_offset: 32768,
        };
        let header = SnapshotHeader {
            incarnation: [3; 16],
            generation: 1,
            cutoff: 4,
            records: 2,
            codec: 1,
            encoded_len: 500,
            decoded_len: 1152,
            encoded_crc: 5,
            decoded_crc: 6,
        };
        let mut bytes = header.encode(geometry).unwrap();
        assert_eq!(SnapshotHeader::decode(&bytes, geometry), Some(header));
        bytes[64] ^= 1;
        assert_eq!(SnapshotHeader::decode(&bytes, geometry), None);
        assert!(SnapshotHeader {
            decoded_len: 1151,
            ..header
        }
        .encode(geometry)
        .is_none());
        assert!(SnapshotHeader {
            encoded_len: 1153,
            ..header
        }
        .encode(geometry)
        .is_none());
        assert!(SnapshotHeader { codec: 0, ..header }
            .encode(geometry)
            .is_none());
    }

    #[test]
    fn invalid_authority_never_falls_back() {
        let a = Authority {
            incarnation: [7; 16],
            sequence: 1,
            generation: 1,
            region: 0,
            snapshot_crc: 11,
        };
        let b = Authority {
            sequence: 2,
            generation: 2,
            region: 1,
            snapshot_crc: 12,
            ..a
        };
        let mut blocks = [a.encode().unwrap(), b.encode().unwrap()];
        assert_eq!(select_authority(&blocks, &a.incarnation), Some(b));
        blocks[1][100] ^= 1;
        assert_eq!(select_authority(&blocks, &a.incarnation), None);
        blocks = [a.encode().unwrap(), b.encode().unwrap()];
        blocks[0][100] ^= 1;
        assert_eq!(select_authority(&blocks, &a.incarnation), None);
        blocks = [a.encode().unwrap(), b.encode().unwrap()];
        assert_eq!(select_authority(&blocks, &[8; 16]), None);
        blocks[1] = Authority {
            sequence: a.sequence,
            ..b
        }
        .encode()
        .unwrap();
        assert_eq!(select_authority(&blocks, &a.incarnation), None);
        blocks[0][60] = 1;
        blocks[0][AUTHORITY_CRC..60].fill(0);
        let crc = crc32c(&blocks[0]);
        blocks[0][AUTHORITY_CRC..60].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(Authority::decode(&blocks[0]), None);
    }
}
