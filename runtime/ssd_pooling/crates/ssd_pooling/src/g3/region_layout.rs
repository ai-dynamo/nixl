// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Checked sizing for a bounded, relocatable G3 index region.
//!
//! This module defines capacity calculations only. It does not attach a region or
//! authorize recovery from one; disk authority reconciliation is required first.

/// Version of the layout described by [`RegionLayout`].
pub const REGION_LAYOUT_VERSION: u32 = 1;
/// Required alignment of the start and length of a region.
pub const REGION_ALIGNMENT: u64 = 4096;
/// Bytes reserved for the fixed group header.
pub const REGION_HEADER_BYTES: u64 = 4096;
/// Bytes reserved for each ordered device descriptor.
pub const REGION_DEVICE_BYTES: u64 = 256;
/// Bytes reserved per mapping, including its device ordinal.
pub const REGION_MAPPING_BYTES: u64 = 640;
/// Bytes reserved per protected extent.
pub const REGION_PROTECTION_BYTES: u64 = 64;
/// Maximum number of devices in one group.
pub const REGION_MAX_DEVICES: u64 = 128;

/// Computed section offsets and capacities, all relative to the region start.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegionLayout {
    /// Number of ordered device descriptors.
    pub device_count: u64,
    /// Maximum number of simultaneously published mappings.
    pub mapping_capacity: u64,
    /// Maximum number of simultaneously protected extents.
    pub protection_capacity: u64,
    /// Offset of the ordered device descriptors.
    pub devices_offset: u64,
    /// Offset of the mapping slots.
    pub mappings_offset: u64,
    /// Offset of the protection slots.
    pub protections_offset: u64,
    /// Minimum page-aligned allocation length.
    pub region_bytes: u64,
}

fn align(value: u64) -> Option<u64> {
    let remainder = value % REGION_ALIGNMENT;
    value.checked_add(if remainder == 0 {
        0
    } else {
        REGION_ALIGNMENT - remainder
    })
}

impl RegionLayout {
    /// Compute a layout, returning `None` on invalid counts or arithmetic overflow.
    ///
    /// `data_units` contains the usable units for each device in assignment order.
    /// Both mapping and protection capacity are independently bounded by the sum
    /// of these units. A producer must reject a change before publication when a
    /// required slot is unavailable; it must never overwrite a committed record.
    pub fn for_data_units(data_units: &[u64]) -> Option<Self> {
        let device_count = u64::try_from(data_units.len()).ok()?;
        if device_count == 0 || device_count > REGION_MAX_DEVICES || data_units.contains(&0) {
            return None;
        }
        let capacity = data_units
            .iter()
            .try_fold(0u64, |n, &units| n.checked_add(units))?;
        let devices_offset = REGION_HEADER_BYTES;
        let mappings_offset =
            align(devices_offset.checked_add(device_count.checked_mul(REGION_DEVICE_BYTES)?)?)?;
        let protections_offset =
            align(mappings_offset.checked_add(capacity.checked_mul(REGION_MAPPING_BYTES)?)?)?;
        let region_bytes =
            align(protections_offset.checked_add(capacity.checked_mul(REGION_PROTECTION_BYTES)?)?)?;
        Some(Self {
            device_count,
            mapping_capacity: capacity,
            protection_capacity: capacity,
            devices_offset,
            mappings_offset,
            protections_offset,
            region_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_aligned_and_bounded() {
        let layout = RegionLayout::for_data_units(&[8, 4]).unwrap();
        assert_eq!(layout.device_count, 2);
        assert_eq!(layout.mapping_capacity, 12);
        assert_eq!(layout.protection_capacity, 12);
        assert_eq!(layout.devices_offset, 4096);
        assert_eq!(layout.mappings_offset, 8192);
        assert_eq!(layout.protections_offset, 16384);
        assert_eq!(layout.region_bytes, 20480);
    }

    #[test]
    fn layout_rejects_invalid_counts_and_overflow() {
        assert_eq!(RegionLayout::for_data_units(&[]), None);
        assert_eq!(RegionLayout::for_data_units(&[0]), None);
        assert_eq!(RegionLayout::for_data_units(&[1; 129]), None);
        assert_eq!(RegionLayout::for_data_units(&[u64::MAX, 1]), None);
        assert_eq!(RegionLayout::for_data_units(&[u64::MAX]), None);
    }
}

/// Ordered identity and immutable geometry of one assigned device.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegionDevice {
    /// Versioned identity derived from the opened device by [`device_identity`].
    pub identity: [u8; 32],
    /// Incarnation read from the v2 disk header.
    pub incarnation: [u8; 16],
    /// Total configured device size in bytes.
    pub capacity_bytes: u64,
    /// Allocation unit size in bytes.
    pub unit_bytes: u64,
    /// Minimum object size accepted by the device.
    pub min_object_bytes: u64,
    /// Maximum key length accepted by the device.
    pub max_key_bytes: u32,
    /// Number of usable data units after v2 metadata.
    pub data_units: u64,
    /// Byte offset of the data region.
    pub data_offset: u64,
    /// Size of each v2 snapshot region in bytes.
    pub snapshot_region_bytes: u64,
}

/// Expected immutable assignment for a region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegionAssignment {
    /// Group identifier as opaque bytes, at most 256 bytes.
    pub group: Vec<u8>,
    /// Namespace identifier as opaque bytes, at most 256 bytes.
    pub namespace: Vec<u8>,
    /// Digest of the full compatibility contract.
    pub compatibility_digest: [u8; 32],
    /// Devices in grant order.
    pub devices: Vec<RegionDevice>,
}

/// Immutable-header validation error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegionHeaderError {
    /// The supplied descriptor itself is invalid or cannot be represented.
    InvalidDescriptor,
    /// The region is too short or its immutable header is damaged or unsupported.
    Damaged,
    /// A valid header belongs to another assignment.
    AssignmentMismatch,
}

const MAGIC: &[u8; 8] = b"G3REGN01";
const CRC_OFFSET: usize = 32;
const COMMIT_OFFSET: usize = 16;
/// Offset of mutable, checksummed group state inside the header.
pub const REGION_STATE_OFFSET: usize = 640;
/// Size in bytes of mutable group state.
pub const REGION_STATE_BYTES: usize = 32;

fn write_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn descriptor_layout(assignment: &RegionAssignment) -> Result<RegionLayout, RegionHeaderError> {
    if assignment.group.len() > 256 || assignment.namespace.len() > 256 {
        return Err(RegionHeaderError::InvalidDescriptor);
    }
    for (i, device) in assignment.devices.iter().enumerate() {
        let config = super::types::DeviceConfig {
            capacity_bytes: device.capacity_bytes,
            unit_bytes: device.unit_bytes,
            min_object_bytes: device.min_object_bytes,
            max_key_bytes: device.max_key_bytes,
            ..Default::default()
        };
        let geometry = super::snapshot_format::geometry(&config);
        if device.identity == [0; 32]
            || device.incarnation == [0; 16]
            || device.unit_bytes == 0
            || device.snapshot_region_bytes == 0
            || device.min_object_bytes == 0
            || !(1..=256).contains(&device.max_key_bytes)
            || geometry.is_none_or(|geometry| {
                geometry.units != device.data_units
                    || geometry.data_offset != device.data_offset
                    || geometry.region_bytes != device.snapshot_region_bytes
            })
            || assignment.devices[..i]
                .iter()
                .any(|other| other.identity == device.identity)
        {
            return Err(RegionHeaderError::InvalidDescriptor);
        }
    }
    RegionLayout::for_data_units(
        &assignment
            .devices
            .iter()
            .map(|d| d.data_units)
            .collect::<Vec<_>>(),
    )
    .ok_or(RegionHeaderError::InvalidDescriptor)
}

fn canonical_header(assignment: &RegionAssignment) -> Result<Vec<u8>, RegionHeaderError> {
    let layout = descriptor_layout(assignment)?;
    let len = usize::try_from(layout.mappings_offset)
        .map_err(|_| RegionHeaderError::InvalidDescriptor)?;
    let mut bytes = vec![0; len];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8..12].copy_from_slice(&REGION_LAYOUT_VERSION.to_le_bytes());
    write_u64(&mut bytes, 24, layout.region_bytes);
    write_u64(&mut bytes, 40, layout.device_count);
    write_u64(&mut bytes, 48, layout.mappings_offset);
    write_u64(&mut bytes, 56, layout.protections_offset);
    write_u64(&mut bytes, 64, layout.mapping_capacity);
    write_u64(&mut bytes, 72, layout.protection_capacity);
    write_u64(&mut bytes, 80, assignment.group.len() as u64);
    write_u64(&mut bytes, 88, assignment.namespace.len() as u64);
    bytes[96..128].copy_from_slice(&assignment.compatibility_digest);
    bytes[128..128 + assignment.group.len()].copy_from_slice(&assignment.group);
    bytes[384..384 + assignment.namespace.len()].copy_from_slice(&assignment.namespace);
    for (ordinal, device) in assignment.devices.iter().enumerate() {
        let offset = REGION_HEADER_BYTES as usize + ordinal * REGION_DEVICE_BYTES as usize;
        bytes[offset..offset + 32].copy_from_slice(&device.identity);
        bytes[offset + 32..offset + 48].copy_from_slice(&device.incarnation);
        write_u64(&mut bytes, offset + 48, device.capacity_bytes);
        write_u64(&mut bytes, offset + 56, device.unit_bytes);
        write_u64(&mut bytes, offset + 64, device.data_units);
        write_u64(&mut bytes, offset + 72, device.data_offset);
        write_u64(&mut bytes, offset + 80, device.snapshot_region_bytes);
        write_u64(&mut bytes, offset + 88, device.min_object_bytes);
        bytes[offset + 96..offset + 100].copy_from_slice(&device.max_key_bytes.to_le_bytes());
    }
    let checksum = crc32c::crc32c(&bytes);
    bytes[CRC_OFFSET..CRC_OFFSET + 4].copy_from_slice(&checksum.to_le_bytes());
    bytes[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
        .copy_from_slice(&encode_region_state(0, 0, 0).expect("zero state is valid"));
    Ok(bytes)
}

/// Encode the committed occupied-prefix counts and their generation.
/// The caller must publish these bytes in the same transaction as slot updates.
pub fn encode_region_state(
    mappings: u64,
    protections: u64,
    generation: u64,
) -> Result<[u8; REGION_STATE_BYTES], RegionHeaderError> {
    if generation > u64::MAX >> 1 {
        return Err(RegionHeaderError::InvalidDescriptor);
    }
    let mut state = [0; REGION_STATE_BYTES];
    write_u64(&mut state, 0, mappings);
    write_u64(&mut state, 8, protections);
    write_u64(&mut state, 16, generation);
    let checksum = crc32c::crc32c(&state);
    state[24..28].copy_from_slice(&checksum.to_le_bytes());
    Ok(state)
}

/// Validate occupied-prefix counts against the clean commit generation.
/// The caller must hold exclusive ownership and acquire the commit word first.
pub fn decode_region_state(bytes: &[u8]) -> Result<(u64, u64, u64), RegionHeaderError> {
    if bytes.len() < REGION_STATE_OFFSET + REGION_STATE_BYTES {
        return Err(RegionHeaderError::Damaged);
    }
    let word = read_u64(bytes, COMMIT_OFFSET);
    if word & 1 != 0 || word == 0 {
        return Err(RegionHeaderError::Damaged);
    }
    let mut state: [u8; REGION_STATE_BYTES] = bytes
        [REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
        .try_into()
        .expect("checked state range");
    let stored = u32::from_le_bytes(state[24..28].try_into().expect("fixed range"));
    state[24..28].fill(0);
    if crc32c::crc32c(&state) != stored
        || state[28..].iter().any(|&b| b != 0)
        || read_u64(&state, 16) != word >> 1
    {
        return Err(RegionHeaderError::Damaged);
    }
    Ok((
        read_u64(&state, 0),
        read_u64(&state, 8),
        read_u64(&state, 16),
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("validated fixed range"),
    )
}

fn decode_assignment(bytes: &[u8], count: usize) -> Result<RegionAssignment, RegionHeaderError> {
    let group_len = usize::try_from(read_u64(bytes, 80)).map_err(|_| RegionHeaderError::Damaged)?;
    let namespace_len =
        usize::try_from(read_u64(bytes, 88)).map_err(|_| RegionHeaderError::Damaged)?;
    if group_len > 256 || namespace_len > 256 {
        return Err(RegionHeaderError::Damaged);
    }
    let mut devices = Vec::with_capacity(count);
    for ordinal in 0..count {
        let offset = REGION_HEADER_BYTES as usize + ordinal * REGION_DEVICE_BYTES as usize;
        devices.push(RegionDevice {
            identity: bytes[offset..offset + 32]
                .try_into()
                .expect("validated directory"),
            incarnation: bytes[offset + 32..offset + 48]
                .try_into()
                .expect("validated directory"),
            capacity_bytes: read_u64(bytes, offset + 48),
            unit_bytes: read_u64(bytes, offset + 56),
            data_units: read_u64(bytes, offset + 64),
            data_offset: read_u64(bytes, offset + 72),
            snapshot_region_bytes: read_u64(bytes, offset + 80),
            min_object_bytes: read_u64(bytes, offset + 88),
            max_key_bytes: u32::from_le_bytes(
                bytes[offset + 96..offset + 100]
                    .try_into()
                    .expect("validated directory"),
            ),
        });
    }
    Ok(RegionAssignment {
        group: bytes[128..128 + group_len].to_vec(),
        namespace: bytes[384..384 + namespace_len].to_vec(),
        compatibility_digest: bytes[96..128].try_into().expect("validated header"),
        devices,
    })
}

/// Construct immutable header bytes for a new, externally fenced region.
///
/// This does not initialize mapping slots, publish a clean generation, map a file,
/// or attach an Agent. The caller must initialize the whole region before any
/// publication and keep it inaccessible until disk authority has been reconciled.
pub fn encode_region_header(assignment: &RegionAssignment) -> Result<Vec<u8>, RegionHeaderError> {
    canonical_header(assignment)
}

/// Validate an immutable header against an independently supplied assignment.
///
/// The commit word is excluded from the checksum and comparison. This function
/// does not inspect that word or validate any mutable records, and cannot by
/// itself establish that the region is safe for recovery or extent reuse.
pub fn validate_region_header(
    bytes: &[u8],
    assignment: &RegionAssignment,
) -> Result<RegionLayout, RegionHeaderError> {
    validate_region_header_impl(bytes, assignment, true)
}

/// Validate only the immutable directory embedded in a differently sized image.
pub(super) fn validate_region_directory(
    bytes: &[u8],
    assignment: &RegionAssignment,
) -> Result<RegionLayout, RegionHeaderError> {
    validate_region_header_impl(bytes, assignment, false)
}

fn validate_region_header_impl(
    bytes: &[u8],
    assignment: &RegionAssignment,
    require_full_region: bool,
) -> Result<RegionLayout, RegionHeaderError> {
    let expected = canonical_header(assignment)?;
    let layout = descriptor_layout(assignment)?;
    // The untrusted header's own device count determines the checked checksum
    // span. Never use an untrusted offset to index the region.
    if bytes.len() < REGION_HEADER_BYTES as usize || &bytes[..8] != MAGIC {
        return Err(RegionHeaderError::Damaged);
    }
    if u32::from_le_bytes(bytes[8..12].try_into().expect("fixed slice")) != REGION_LAYOUT_VERSION {
        return Err(RegionHeaderError::Damaged);
    }
    let count = u64::from_le_bytes(bytes[40..48].try_into().expect("fixed slice"));
    if count == 0 || count > REGION_MAX_DEVICES {
        return Err(RegionHeaderError::Damaged);
    }
    let header_len = align(REGION_HEADER_BYTES + count * REGION_DEVICE_BYTES)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(RegionHeaderError::Damaged)?;
    let Some(raw) = bytes.get(..header_len) else {
        return Err(RegionHeaderError::Damaged);
    };
    let mut actual = raw.to_vec();
    let stored = u32::from_le_bytes(
        actual[CRC_OFFSET..CRC_OFFSET + 4]
            .try_into()
            .expect("fixed slice"),
    );
    actual[CRC_OFFSET..CRC_OFFSET + 4].fill(0);
    actual[COMMIT_OFFSET..COMMIT_OFFSET + 8].fill(0);
    actual[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES].fill(0);
    if crc32c::crc32c(&actual) != stored {
        return Err(RegionHeaderError::Damaged);
    }
    actual[CRC_OFFSET..CRC_OFFSET + 4].copy_from_slice(&stored.to_le_bytes());
    let decoded = decode_assignment(&actual, count as usize)?;
    let decoded_layout = descriptor_layout(&decoded).map_err(|_| RegionHeaderError::Damaged)?;
    let mut canonical = canonical_header(&decoded).map_err(|_| RegionHeaderError::Damaged)?;
    canonical[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES].fill(0);
    if canonical != actual
        || (require_full_region
            && u64::try_from(bytes.len()).map_err(|_| RegionHeaderError::Damaged)?
                < decoded_layout.region_bytes)
    {
        return Err(RegionHeaderError::Damaged);
    }
    let mut expected = expected;
    expected[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES].fill(0);
    if actual != expected {
        return Err(RegionHeaderError::AssignmentMismatch);
    }
    Ok(layout)
}

#[cfg(test)]
mod header_tests {
    use super::*;

    fn assignment() -> RegionAssignment {
        RegionAssignment {
            group: b"group".to_vec(),
            namespace: b"namespace".to_vec(),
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

    #[test]
    fn embedded_directory_checks_identity_without_requiring_legacy_storage() {
        let assignment = assignment();
        let header = encode_region_header(&assignment).unwrap();
        let layout = RegionLayout::for_data_units(&[22]).unwrap();
        assert!(header.len() < layout.region_bytes as usize);
        assert_eq!(validate_region_directory(&header, &assignment), Ok(layout));
        assert_eq!(
            validate_region_header(&header, &assignment),
            Err(RegionHeaderError::Damaged)
        );
        let mut other = assignment.clone();
        other.group.push(42);
        assert_eq!(
            validate_region_directory(&header, &other),
            Err(RegionHeaderError::AssignmentMismatch)
        );
        let mut damaged = header.clone();
        damaged[100] ^= 1;
        assert_eq!(
            validate_region_directory(&damaged, &assignment),
            Err(RegionHeaderError::Damaged)
        );
        assert_eq!(
            validate_region_directory(&header[..4096], &assignment),
            Err(RegionHeaderError::Damaged)
        );
    }

    #[test]
    fn header_validation_distinguishes_damage_and_assignment() {
        let assignment = assignment();
        let layout = descriptor_layout(&assignment).unwrap();
        let header = encode_region_header(&assignment).unwrap();
        let mut region = vec![0; layout.region_bytes as usize];
        region[..header.len()].copy_from_slice(&header);
        assert_eq!(validate_region_header(&region, &assignment), Ok(layout));
        region[COMMIT_OFFSET] = 7;
        assert_eq!(validate_region_header(&region, &assignment), Ok(layout));
        let mut other = assignment.clone();
        other.group.push(42);
        assert_eq!(
            validate_region_header(&region, &other),
            Err(RegionHeaderError::AssignmentMismatch)
        );
        let mut malformed = region.clone();
        malformed[48] ^= 1; // Invalid offset with a valid checksum.
        malformed[COMMIT_OFFSET..COMMIT_OFFSET + 8].fill(0);
        malformed[CRC_OFFSET..CRC_OFFSET + 4].fill(0);
        malformed[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES].fill(0);
        let checksum = crc32c::crc32c(&malformed[..header.len()]);
        malformed[CRC_OFFSET..CRC_OFFSET + 4].copy_from_slice(&checksum.to_le_bytes());
        assert_eq!(
            validate_region_header(&malformed, &assignment),
            Err(RegionHeaderError::Damaged)
        );
        region[100] ^= 1;
        assert_eq!(
            validate_region_header(&region, &assignment),
            Err(RegionHeaderError::Damaged)
        );
        assert_eq!(
            validate_region_header(&region[..30], &assignment),
            Err(RegionHeaderError::Damaged)
        );
    }

    #[test]
    fn header_rejects_invalid_descriptor() {
        let mut assignment = assignment();
        assignment.devices.push(assignment.devices[0].clone());
        assert_eq!(
            encode_region_header(&assignment),
            Err(RegionHeaderError::InvalidDescriptor)
        );
        assignment.devices.pop();
        assignment.devices[0].data_offset = u64::MAX;
        assert_eq!(
            encode_region_header(&assignment),
            Err(RegionHeaderError::InvalidDescriptor)
        );
    }
}

/// Canonical bytes for one published mapping slot. An all-zero slot is empty.
pub type RegionMappingSlot = [u8; REGION_MAPPING_BYTES as usize];

fn record_header(device: &RegionDevice) -> super::format::FileHeader {
    super::format::FileHeader {
        min_object_bytes: device.min_object_bytes,
        max_key_bytes: device.max_key_bytes,
        geometry: super::format::DeviceGeometry {
            capacity_bytes: device.capacity_bytes,
            unit_bytes: device.unit_bytes,
            data_units: device.data_units,
            data_offset: device.data_offset,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Encode one mapping, after validating it against the assignment's geometry.
///
/// Encoding does not modify or publish a mapped region. A writer must reserve
/// all slots and generation capacity before beginning a recoverable transaction.
pub fn encode_mapping_slot(
    assignment: &RegionAssignment,
    device_ordinal: usize,
    record: &super::format::FileRecord,
) -> Result<RegionMappingSlot, RegionHeaderError> {
    descriptor_layout(assignment)?;
    encode_mapping_slot_validated(assignment, device_ordinal, record)
}

/// Encode a slot after the caller has validated the immutable assignment.
pub(super) fn encode_mapping_slot_validated(
    assignment: &RegionAssignment,
    device_ordinal: usize,
    record: &super::format::FileRecord,
) -> Result<RegionMappingSlot, RegionHeaderError> {
    let device = assignment
        .devices
        .get(device_ordinal)
        .ok_or(RegionHeaderError::InvalidDescriptor)?;
    if record.identity.namespace.as_bytes() != assignment.namespace {
        return Err(RegionHeaderError::InvalidDescriptor);
    }
    let mut record_bytes = [0; super::format::RECORD_BYTES];
    super::format::encode_record(record, &record_header(device), &mut record_bytes)
        .map_err(|_| RegionHeaderError::Damaged)?;
    let mut slot = [0; REGION_MAPPING_BYTES as usize];
    write_u64(&mut slot, 0, device_ordinal as u64 + 1);
    slot[8..8 + super::format::RECORD_BYTES].copy_from_slice(&record_bytes);
    let crc_offset = 8 + super::format::RECORD_BYTES;
    let checksum = crc32c::crc32c(&slot);
    slot[crc_offset..crc_offset + 4].copy_from_slice(&checksum.to_le_bytes());
    Ok(slot)
}

/// Decode and validate one mapping slot. A zero slot returns `None`.
///
/// This does not check uniqueness or physical overlap with other slots.
pub fn decode_mapping_slot(
    assignment: &RegionAssignment,
    slot: &RegionMappingSlot,
) -> Result<Option<(usize, super::format::FileRecord)>, RegionHeaderError> {
    descriptor_layout(assignment)?;
    decode_mapping_slot_validated(assignment, slot)
}

pub(super) fn decode_mapping_slot_validated(
    assignment: &RegionAssignment,
    slot: &RegionMappingSlot,
) -> Result<Option<(usize, super::format::FileRecord)>, RegionHeaderError> {
    let encoded_ordinal = read_u64(slot, 0);
    if encoded_ordinal == 0 {
        return if slot.iter().all(|&byte| byte == 0) {
            Ok(None)
        } else {
            Err(RegionHeaderError::Damaged)
        };
    }
    let ordinal = usize::try_from(encoded_ordinal - 1).map_err(|_| RegionHeaderError::Damaged)?;
    let device = assignment
        .devices
        .get(ordinal)
        .ok_or(RegionHeaderError::Damaged)?;
    let crc_offset = 8 + super::format::RECORD_BYTES;
    let stored = u32::from_le_bytes(
        slot[crc_offset..crc_offset + 4]
            .try_into()
            .expect("fixed checksum range"),
    );
    let mut checked = *slot;
    checked[crc_offset..crc_offset + 4].fill(0);
    if crc32c::crc32c(&checked) != stored || slot[crc_offset + 4..].iter().any(|&byte| byte != 0) {
        return Err(RegionHeaderError::Damaged);
    }
    let bytes = slot[8..8 + super::format::RECORD_BYTES]
        .try_into()
        .expect("fixed record range");
    let record = super::format::decode_record(bytes, &record_header(device))
        .map_err(|_| RegionHeaderError::Damaged)?;
    if record.identity.namespace.as_bytes() != assignment.namespace {
        return Err(RegionHeaderError::Damaged);
    }
    Ok(Some((ordinal, record)))
}

#[cfg(test)]
mod mapping_slot_tests {
    use super::*;
    use crate::g3::format::FileRecord;
    use crate::g3::types::Key;

    #[test]
    fn mapping_roundtrip_and_corruption() {
        let assignment = RegionAssignment {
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
        };
        let record = FileRecord {
            allocation_id: 7,
            first_unit: 2,
            unit_count: 1,
            logical_bytes: 16,
            identity: Key::new("ns", "key"),
        };
        let mut wrong_namespace = record.clone();
        wrong_namespace.identity = Key::new("other", "key");
        assert_eq!(
            encode_mapping_slot(&assignment, 0, &wrong_namespace),
            Err(RegionHeaderError::InvalidDescriptor)
        );
        let mut slot = encode_mapping_slot(&assignment, 0, &record).unwrap();
        assert_eq!(
            decode_mapping_slot(&assignment, &slot),
            Ok(Some((0, record.clone())))
        );
        slot[8] ^= 1;
        assert_eq!(
            decode_mapping_slot(&assignment, &slot),
            Err(RegionHeaderError::Damaged)
        );
        assert_eq!(
            decode_mapping_slot(&assignment, &[0; REGION_MAPPING_BYTES as usize]),
            Ok(None)
        );
        let layout = descriptor_layout(&assignment).unwrap();
        let mut region = vec![0; layout.region_bytes as usize];
        let header = encode_region_header(&assignment).unwrap();
        region[..header.len()].copy_from_slice(&header);
        let offset = layout.mappings_offset as usize;
        let valid = encode_mapping_slot(&assignment, 0, &record).unwrap();
        region[offset..offset + valid.len()].copy_from_slice(&valid);
        region[COMMIT_OFFSET..COMMIT_OFFSET + 8].copy_from_slice(&2u64.to_le_bytes());
        region[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
            .copy_from_slice(&encode_region_state(1, 0, 1).unwrap());
        assert_eq!(
            decode_region_mappings(&region, &assignment),
            Ok(vec![(0, record.clone())])
        );
        let protection = RegionProtection {
            device_ordinal: 0,
            first_unit: 4,
            unit_count: 1,
            cutoff: 9,
            kind: RegionProtectionKind::Retired,
            authority_mask: 3,
        };
        let protection_slot = encode_protection_slot(&assignment, &protection).unwrap();
        let protection_offset = layout.protections_offset as usize;
        region[protection_offset..protection_offset + protection_slot.len()]
            .copy_from_slice(&protection_slot);
        region[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
            .copy_from_slice(&encode_region_state(1, 1, 1).unwrap());
        assert_eq!(
            decode_region_protections(&region, &assignment),
            Ok(vec![protection])
        );
        let overlapping_protection = RegionProtection {
            first_unit: record.first_unit,
            ..protection
        };
        let bad = encode_protection_slot(&assignment, &overlapping_protection).unwrap();
        region[protection_offset..protection_offset + bad.len()].copy_from_slice(&bad);
        assert_eq!(
            decode_region_protections(&region, &assignment),
            Err(RegionHeaderError::Damaged)
        );
        region[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
            .copy_from_slice(&encode_region_state(1, 0, 1).unwrap());
        let mut overlapping = record.clone();
        overlapping.allocation_id += 1;
        overlapping.identity = Key::new("ns", "other");
        let second = encode_mapping_slot(&assignment, 0, &overlapping).unwrap();
        region[offset + valid.len()..offset + valid.len() + second.len()].copy_from_slice(&second);
        region[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
            .copy_from_slice(&encode_region_state(2, 0, 1).unwrap());
        assert_eq!(
            decode_region_mappings(&region, &assignment),
            Err(RegionHeaderError::Damaged)
        );
        region[offset + valid.len()..offset + valid.len() * 2].copy_from_slice(&valid);
        assert_eq!(
            decode_region_mappings(&region, &assignment),
            Err(RegionHeaderError::Damaged)
        );
    }
}

/// Decode all mapping slots and reject duplicate identities, allocation IDs and
/// overlapping extents on a device. This is not a complete recovery validation:
/// protected extents and disk authority must be validated separately.
pub fn decode_region_mappings(
    bytes: &[u8],
    assignment: &RegionAssignment,
) -> Result<Vec<(usize, super::format::FileRecord)>, RegionHeaderError> {
    let layout = validate_region_header(bytes, assignment)?;
    let mut identities = std::collections::BTreeSet::new();
    let mut ids = std::collections::BTreeSet::new();
    let mut extents = std::collections::BTreeMap::new();
    let mut records = Vec::new();
    let (mapping_count, protection_count, _) = decode_region_state(bytes)?;
    if mapping_count > layout.mapping_capacity || protection_count > layout.protection_capacity {
        return Err(RegionHeaderError::Damaged);
    }
    for slot_index in 0..mapping_count {
        let offset = slot_index
            .checked_mul(REGION_MAPPING_BYTES)
            .and_then(|n| layout.mappings_offset.checked_add(n))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(RegionHeaderError::Damaged)?;
        let end = offset
            .checked_add(REGION_MAPPING_BYTES as usize)
            .ok_or(RegionHeaderError::Damaged)?;
        let slot: &RegionMappingSlot = bytes
            .get(offset..end)
            .ok_or(RegionHeaderError::Damaged)?
            .try_into()
            .map_err(|_| RegionHeaderError::Damaged)?;
        if let Some((device, record)) = decode_mapping_slot_validated(assignment, slot)? {
            if !identities.insert((device, record.identity.clone()))
                || !ids.insert((device, record.allocation_id))
                || extents
                    .insert((device, record.first_unit), record.unit_count)
                    .is_some()
            {
                return Err(RegionHeaderError::Damaged);
            }
            records.push((device, record));
        } else {
            return Err(RegionHeaderError::Damaged);
        }
    }
    let mut previous_device = None;
    let mut previous_end = 0u64;
    for ((device, first), count) in extents {
        if previous_device == Some(device) && first < previous_end {
            return Err(RegionHeaderError::Damaged);
        }
        previous_device = Some(device);
        previous_end = first.checked_add(count).ok_or(RegionHeaderError::Damaged)?;
    }
    Ok(records)
}

/// Purpose of a protected physical extent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegionProtectionKind {
    /// A payload write has reserved this extent but not published a mapping.
    Reservation,
    /// A removed mapping remains protected by one or both v2 authorities.
    Retired,
}

/// Relocatable extent protection metadata; it cannot itself prove disk authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegionProtection {
    /// Device ordinal in the ordered assignment.
    pub device_ordinal: usize,
    /// First physical allocation unit.
    pub first_unit: u64,
    /// Number of units protected.
    pub unit_count: u64,
    /// Removal mutation cutoff; zero for a reservation.
    pub cutoff: u64,
    /// Kind of protection.
    pub kind: RegionProtectionKind,
    /// Bit mask of v2 authorities that may reference a retired extent.
    pub authority_mask: u8,
}

/// Canonical bytes for one protection slot.
pub type RegionProtectionSlot = [u8; REGION_PROTECTION_BYTES as usize];

/// Encode one protected extent against the assigned device geometry.
pub fn encode_protection_slot(
    assignment: &RegionAssignment,
    protection: &RegionProtection,
) -> Result<RegionProtectionSlot, RegionHeaderError> {
    descriptor_layout(assignment)?;
    encode_protection_slot_validated(assignment, protection)
}

fn encode_protection_slot_validated(
    assignment: &RegionAssignment,
    protection: &RegionProtection,
) -> Result<RegionProtectionSlot, RegionHeaderError> {
    let device = assignment
        .devices
        .get(protection.device_ordinal)
        .ok_or(RegionHeaderError::InvalidDescriptor)?;
    let end = protection
        .first_unit
        .checked_add(protection.unit_count)
        .ok_or(RegionHeaderError::InvalidDescriptor)?;
    let flags = match protection.kind {
        RegionProtectionKind::Reservation
            if protection.cutoff == 0 && protection.authority_mask == 0 =>
        {
            1u64
        }
        RegionProtectionKind::Retired
            if protection.cutoff != 0 && (1..=3).contains(&protection.authority_mask) =>
        {
            2 | (u64::from(protection.authority_mask) << 8)
        }
        _ => return Err(RegionHeaderError::InvalidDescriptor),
    };
    if protection.unit_count == 0 || end > device.data_units {
        return Err(RegionHeaderError::InvalidDescriptor);
    }
    let mut slot = [0u8; REGION_PROTECTION_BYTES as usize];
    write_u64(&mut slot, 0, protection.device_ordinal as u64 + 1);
    write_u64(&mut slot, 8, protection.first_unit);
    write_u64(&mut slot, 16, protection.unit_count);
    write_u64(&mut slot, 24, protection.cutoff);
    write_u64(&mut slot, 32, flags);
    let checksum = crc32c::crc32c(&slot);
    slot[40..44].copy_from_slice(&checksum.to_le_bytes());
    Ok(slot)
}

/// Decode one protection record. The occupied prefix cannot contain zero slots.
pub fn decode_protection_slot(
    assignment: &RegionAssignment,
    slot: &RegionProtectionSlot,
) -> Result<RegionProtection, RegionHeaderError> {
    descriptor_layout(assignment)?;
    decode_protection_slot_validated(assignment, slot)
}

fn decode_protection_slot_validated(
    assignment: &RegionAssignment,
    slot: &RegionProtectionSlot,
) -> Result<RegionProtection, RegionHeaderError> {
    let ordinal = read_u64(slot, 0)
        .checked_sub(1)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(RegionHeaderError::Damaged)?;
    let flags = read_u64(slot, 32);
    let (kind, authority_mask) = match flags {
        1 => (RegionProtectionKind::Reservation, 0),
        0x102 => (RegionProtectionKind::Retired, 1),
        0x202 => (RegionProtectionKind::Retired, 2),
        0x302 => (RegionProtectionKind::Retired, 3),
        _ => return Err(RegionHeaderError::Damaged),
    };
    let protection = RegionProtection {
        device_ordinal: ordinal,
        first_unit: read_u64(slot, 8),
        unit_count: read_u64(slot, 16),
        cutoff: read_u64(slot, 24),
        kind,
        authority_mask,
    };
    let canonical = encode_protection_slot_validated(assignment, &protection)
        .map_err(|_| RegionHeaderError::Damaged)?;
    if canonical != *slot {
        return Err(RegionHeaderError::Damaged);
    }
    Ok(protection)
}

/// Validate protected extents against each other and committed mappings.
///
/// Disk authority must still be reconciled before any protected extent is reused.
pub fn decode_region_protections(
    bytes: &[u8],
    assignment: &RegionAssignment,
) -> Result<Vec<RegionProtection>, RegionHeaderError> {
    let mappings = decode_region_mappings(bytes, assignment)?;
    decode_protections_with_mappings(bytes, assignment, &mappings)
}

/// Validated mapping and protection records from a shared image.
#[doc(hidden)] // recovery support
pub type DecodedRegionImage = (
    Vec<(usize, super::format::FileRecord)>,
    Vec<RegionProtection>,
);

/// Validate and decode both occupied sections without decoding mappings twice.
#[doc(hidden)] // recovery support
pub fn decode_region_image(
    bytes: &[u8],
    assignment: &RegionAssignment,
) -> Result<DecodedRegionImage, RegionHeaderError> {
    let mappings = decode_region_mappings(bytes, assignment)?;
    let protections = decode_protections_with_mappings(bytes, assignment, &mappings)?;
    Ok((mappings, protections))
}

fn decode_protections_with_mappings(
    bytes: &[u8],
    assignment: &RegionAssignment,
    mappings: &[(usize, super::format::FileRecord)],
) -> Result<Vec<RegionProtection>, RegionHeaderError> {
    let layout = validate_region_header(bytes, assignment)?;
    let (_, protection_count, _) = decode_region_state(bytes)?;
    if protection_count > layout.protection_capacity {
        return Err(RegionHeaderError::Damaged);
    }
    let mut extents = std::collections::BTreeMap::new();
    for (device, record) in mappings {
        if extents
            .insert((*device, record.first_unit), record.unit_count)
            .is_some()
        {
            return Err(RegionHeaderError::Damaged);
        }
    }
    let mut protections = Vec::new();
    for index in 0..protection_count {
        let offset = index
            .checked_mul(REGION_PROTECTION_BYTES)
            .and_then(|n| layout.protections_offset.checked_add(n))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(RegionHeaderError::Damaged)?;
        let end = offset
            .checked_add(REGION_PROTECTION_BYTES as usize)
            .ok_or(RegionHeaderError::Damaged)?;
        let slot: &RegionProtectionSlot = bytes
            .get(offset..end)
            .ok_or(RegionHeaderError::Damaged)?
            .try_into()
            .map_err(|_| RegionHeaderError::Damaged)?;
        let protection = decode_protection_slot_validated(assignment, slot)?;
        if extents
            .insert(
                (protection.device_ordinal, protection.first_unit),
                protection.unit_count,
            )
            .is_some()
        {
            return Err(RegionHeaderError::Damaged);
        }
        protections.push(protection);
    }
    let mut previous_device = None;
    let mut previous_end = 0u64;
    for ((device, first), count) in extents {
        if previous_device == Some(device) && first < previous_end {
            return Err(RegionHeaderError::Damaged);
        }
        previous_device = Some(device);
        previous_end = first.checked_add(count).ok_or(RegionHeaderError::Damaged)?;
    }
    Ok(protections)
}

/// Derive the versioned Linux device identity from the already-open file.
///
/// Regular files use `st_dev` and `st_ino`; block devices use `st_rdev`.
/// Bytes 0..8 are `G3DVID01`, byte 8 is kind (1 regular, 2 block), bytes
/// 9..16 are zero, and two little-endian u64 fields occupy 16..24 and 24..32.
/// The second field is zero for block devices. The caller must compare this
/// value, the disk incarnation and geometry while holding the exclusive fence.
pub fn device_identity(fd: std::os::fd::BorrowedFd<'_>) -> std::io::Result<[u8; 32]> {
    use std::os::fd::AsRawFd;
    // SAFETY: zero initializes a stat buffer that fstat writes before it is read.
    let mut stat = unsafe { std::mem::zeroed::<libc::stat>() };
    // SAFETY: fd is borrowed and stat points to writable storage.
    if unsafe { libc::fstat(fd.as_raw_fd(), &mut stat) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut identity = [0u8; 32];
    identity[..8].copy_from_slice(b"G3DVID01");
    match stat.st_mode & libc::S_IFMT {
        libc::S_IFREG => {
            identity[8] = 1;
            identity[16..24].copy_from_slice(&stat.st_dev.to_le_bytes());
            identity[24..32].copy_from_slice(&stat.st_ino.to_le_bytes());
        }
        libc::S_IFBLK => {
            identity[8] = 2;
            identity[16..24].copy_from_slice(&stat.st_rdev.to_le_bytes());
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "unsupported device type",
            ))
        }
    }
    Ok(identity)
}

#[cfg(test)]
mod device_identity_tests {
    use super::*;
    use std::os::fd::AsFd;

    #[test]
    fn identity_is_stable_for_opened_regular_file() {
        let executable = std::env::current_exe().unwrap();
        let first = std::fs::File::open(&executable).unwrap();
        let second = std::fs::File::open(&executable).unwrap();
        let identity = device_identity(first.as_fd()).unwrap();
        assert_eq!(identity, device_identity(second.as_fd()).unwrap());
        assert_eq!(&identity[..8], b"G3DVID01");
        assert_eq!(identity[8], 1);
        assert!(identity[9..16].iter().all(|&b| b == 0));
        let character = std::fs::File::open("/dev/null").unwrap();
        assert_eq!(
            device_identity(character.as_fd()).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
    }
}
