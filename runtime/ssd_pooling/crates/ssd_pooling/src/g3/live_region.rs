// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Ownership, layout and publication for the mapped G3 indexes.

use std::cell::RefCell;
use std::collections::HashSet;
use std::ops::Range;
use std::rc::Rc;

use crate::placement::keys::{key_of_order_id, order_id};
use crate::placement::store_reclaimer::{KeyLocation, StoreReclaimer};
use crate::types::DeviceId;

use super::mapped_extent_allocator::MappedExtentAllocator;
use super::mapped_key_index::{MappedKeyIndex, MappedMembership};
use super::region_layout::{
    self, RegionAssignment, RegionHeaderError, RegionLayout, RegionProtection,
};
use super::region_mapping::{RegionMapping, RegionPublicationObserver, RegionPublicationStage};
use super::types::{Key, Status};

const MAGIC: &[u8; 8] = b"G3LIVE01";
const PAGE: usize = 4096;
const PROGRESS_BYTES: usize = 64;
const ALIGN: usize = 64;
const PROTECTION_BYTES: usize = region_layout::REGION_PROTECTION_BYTES as usize;

fn align(value: usize, alignment: usize) -> Option<usize> {
    Some(value.checked_add(alignment - 1)? & !(alignment - 1))
}

struct DeviceLayout {
    progress: usize,
    keys: Range<usize>,
    allocator: Range<usize>,
    ages: Range<usize>,
    units: u64,
}

/// Checked per-assignment layout for a live region.
pub struct LiveRegionLayout {
    directory: Range<usize>,
    devices: Vec<DeviceLayout>,
    protections: Range<usize>,
    bytes: usize,
}

impl LiveRegionLayout {
    /// Size a fresh live region for the ordered post-v2 unit counts.
    pub fn required_bytes(units: &[u64]) -> Option<usize> {
        Some(Self::new(units)?.bytes)
    }

    fn new(units: &[u64]) -> Option<Self> {
        let old = RegionLayout::for_data_units(units)?;
        let directory = PAGE..PAGE.checked_add(usize::try_from(old.mappings_offset).ok()?)?;
        let mut next = directory.end;
        let mut devices = Vec::with_capacity(units.len());
        for &units in units {
            let progress = align(next, ALIGN)?;
            let keys_start = progress.checked_add(PROGRESS_BYTES)?;
            let keys =
                keys_start..keys_start.checked_add(MappedKeyIndex::required_bytes(units)?)?;
            let first = align(keys.end, ALIGN)?;
            let allocator =
                first..first.checked_add(MappedExtentAllocator::required_bytes(units)?)?;
            let ages = allocator.end..allocator.end.checked_add(usize::try_from(units).ok()?)?;
            next = ages.end;
            devices.push(DeviceLayout {
                progress,
                keys,
                allocator,
                ages,
                units,
            });
        }
        let first = align(next, ALIGN)?;
        let protection_count = usize::try_from(old.protection_capacity).ok()?;
        let protections =
            first..first.checked_add(protection_count.checked_mul(PROTECTION_BYTES)?)?;
        let bytes = align(protections.end, PAGE)?;
        (bytes <= isize::MAX as usize).then_some(Self {
            directory,
            devices,
            protections,
            bytes,
        })
    }

    fn for_assignment(assignment: &RegionAssignment) -> Option<Self> {
        let units: Vec<_> = assignment
            .devices
            .iter()
            .map(|device| device.data_units)
            .collect();
        Self::new(&units)
    }
}

/// Per-device persistent progress of the live metadata.
#[derive(Clone, Copy)]
pub(super) struct LiveProgress {
    pub next_allocation_id: u64,
    pub next_generation: u64,
    pub mutation_sequence: u64,
    pub readable: u64,
}

impl Default for LiveProgress {
    fn default() -> Self {
        Self {
            next_allocation_id: 1,
            next_generation: 1,
            mutation_sequence: 0,
            readable: 0,
        }
    }
}

fn read_word(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("word layout"))
}

fn write_word(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn checksum(bytes: &[u8]) -> u64 {
    u64::from(crc32c::crc32c(bytes))
}

/// A mapped image accessed on the owning Agent thread.
pub(super) struct LiveRegionImage {
    mapping: RegionMapping,
    layout: LiveRegionLayout,
    assignment: RegionAssignment,
}

impl LiveRegionImage {
    pub(super) fn key_table(&mut self, device: usize) -> Result<MappedKeyIndex<'_>, Status> {
        let section = self
            .layout
            .devices
            .get(device)
            .ok_or(Status::InvalidArgument)?;
        MappedKeyIndex::attach(
            &mut self.mapping.bytes_mut()[section.keys.clone()],
            &self.assignment,
        )
        .map_err(|_| Status::IoError)
    }

    pub(super) fn allocator(&mut self, device: usize) -> Result<MappedExtentAllocator<'_>, Status> {
        let section = self
            .layout
            .devices
            .get(device)
            .ok_or(Status::InvalidArgument)?;
        MappedExtentAllocator::attach(
            &mut self.mapping.bytes_mut()[section.allocator.clone()],
            section.units,
        )
        .ok_or(Status::IoError)
    }

    pub(super) fn progress(&self, device: usize) -> Result<LiveProgress, Status> {
        let section = self
            .layout
            .devices
            .get(device)
            .ok_or(Status::InvalidArgument)?;
        let bytes = self
            .mapping
            .live_bytes(section.progress..section.progress + PROGRESS_BYTES);
        if read_word(bytes, 32) != checksum(&bytes[..32]) || read_word(bytes, 24) > section.units {
            return Err(Status::IoError);
        }
        Ok(LiveProgress {
            next_allocation_id: read_word(bytes, 0),
            next_generation: read_word(bytes, 8),
            mutation_sequence: read_word(bytes, 16),
            readable: read_word(bytes, 24),
        })
    }

    pub(super) fn set_progress(
        &mut self,
        device: usize,
        progress: LiveProgress,
    ) -> Result<(), Status> {
        let section = self
            .layout
            .devices
            .get(device)
            .ok_or(Status::InvalidArgument)?;
        if progress.readable > section.units {
            return Err(Status::InvalidArgument);
        }
        let bytes =
            &mut self.mapping.bytes_mut()[section.progress..section.progress + PROGRESS_BYTES];
        write_word(bytes, 0, progress.next_allocation_id);
        write_word(bytes, 8, progress.next_generation);
        write_word(bytes, 16, progress.mutation_sequence);
        write_word(bytes, 24, progress.readable);
        let crc = checksum(&bytes[..32]);
        write_word(bytes, 32, crc);
        Ok(())
    }

    pub(super) fn owns_key(&self, key: &Key) -> bool {
        self.assignment.namespace == key.namespace.as_bytes()
    }

    fn validate_pending(&mut self) -> Result<(), Status> {
        use super::extent_allocator::Extent;
        use super::region_layout::RegionProtectionKind;
        let mut seen = HashSet::new();
        let mut reserved_units = vec![0_u64; self.layout.devices.len()];
        for slot in 0..self.protection_count()? {
            let protection = self.protection_at(slot)?;
            let ordinal = protection.device_ordinal;
            let reserved = protection.kind == RegionProtectionKind::Reservation;
            let extent = Extent::new(protection.first_unit, protection.unit_count);
            if !seen.insert((ordinal, extent.first_unit))
                || protection.cutoff > self.progress(ordinal)?.mutation_sequence
                || !self.allocator(ordinal)?.matches_claim(extent, reserved)
            {
                return Err(Status::IoError);
            }
            if reserved {
                reserved_units[ordinal] = reserved_units[ordinal]
                    .checked_add(extent.unit_count)
                    .ok_or(Status::IoError)?;
            }
        }
        for (ordinal, expected) in reserved_units.into_iter().enumerate() {
            if self.allocator(ordinal)?.reserved_units() != expected {
                return Err(Status::IoError);
            }
        }
        Ok(())
    }

    fn protection_count(&self) -> Result<usize, Status> {
        let bytes = self.mapping.live_bytes(24..40);
        let count = usize::try_from(read_word(bytes, 0)).map_err(|_| Status::IoError)?;
        if read_word(bytes, 8) != checksum(&bytes[..8])
            || count > self.layout.protections.len() / PROTECTION_BYTES
        {
            return Err(Status::IoError);
        }
        Ok(count)
    }

    fn write_protection_count(&mut self, count: usize) {
        let bytes = self.mapping.bytes_mut();
        write_word(bytes, 24, count as u64);
        let crc = checksum(&bytes[24..32]);
        write_word(bytes, 32, crc);
    }

    fn protection_slot(&self, index: usize) -> Range<usize> {
        let start = self.layout.protections.start + index * PROTECTION_BYTES;
        start..start + PROTECTION_BYTES
    }

    /// Read the outstanding protection prefix, which can be reconciled on takeover.
    pub(super) fn protections(&self) -> Result<Vec<RegionProtection>, Status> {
        (0..self.protection_count()?)
            .map(|slot| self.protection_at(slot))
            .collect()
    }

    /// Reconcile fenced outstanding claims after the caller validates and retires
    /// disk authority. The dense protection prefix is compacted in one pass.
    pub(super) fn reconcile_protections(
        &mut self,
        protections: Vec<RegionProtection>,
        cutoffs: &[u64],
    ) -> Result<Vec<RegionProtection>, Status> {
        use super::extent_allocator::Extent;
        let mut retained = Vec::with_capacity(protections.len());
        for protection in protections {
            let ordinal = protection.device_ordinal;
            let cutoff = *cutoffs.get(ordinal).ok_or(Status::IoError)?;
            if protection.cutoff <= cutoff {
                let extent = Extent::new(protection.first_unit, protection.unit_count);
                if !self.allocator(ordinal)?.release(extent) {
                    return Err(Status::IoError);
                }
            } else {
                let encoded = region_layout::encode_protection_slot(&self.assignment, &protection)
                    .map_err(|_| Status::IoError)?;
                let slot = self.protection_slot(retained.len());
                self.mapping.bytes_mut()[slot].copy_from_slice(&encoded);
                retained.push(protection);
            }
        }
        self.write_protection_count(retained.len());
        Ok(retained)
    }

    fn protection_at(&self, slot: usize) -> Result<RegionProtection, Status> {
        let bytes = self.mapping.live_bytes(self.protection_slot(slot));
        region_layout::decode_protection_slot(
            &self.assignment,
            bytes.try_into().expect("slot length"),
        )
        .map_err(|_| Status::IoError)
    }

    pub(super) fn append_protection(&mut self, protection: RegionProtection) -> Result<(), Status> {
        let count = self.protection_count()?;
        if count == self.layout.protections.len() / PROTECTION_BYTES {
            return Err(Status::DiskFull);
        }
        let encoded = region_layout::encode_protection_slot(&self.assignment, &protection)
            .map_err(|_| Status::InvalidArgument)?;
        let slot = self.protection_slot(count);
        self.mapping.bytes_mut()[slot].copy_from_slice(&encoded);
        self.write_protection_count(count + 1);
        Ok(())
    }

    pub(super) fn remove_protection(&mut self, protection: RegionProtection) -> Result<(), Status> {
        let count = self.protection_count()?;
        for index in 0..count {
            if self.protection_at(index)? != protection {
                continue;
            }
            let last = self.protection_slot(count - 1);
            let slot = self.protection_slot(index);
            self.mapping.bytes_mut().copy_within(last, slot.start);
            self.write_protection_count(count - 1);
            return Ok(());
        }
        Err(Status::NotFound)
    }

    fn touch_age(&mut self, device: usize, key: &Key) -> Result<(), Status> {
        let found = self
            .key_table(device)?
            .get_with_slot(device, key)
            .map_err(|_| Status::IoError)?;
        if let Some((slot, _)) = found {
            let address = self.layout.devices[device].ages.start + slot;
            let age = &mut self.mapping.bytes_mut()[address];
            *age = (*age).saturating_add(1).min(3);
        }
        Ok(())
    }

    fn clock_victims(
        &mut self,
        device: usize,
        limit: usize,
        skip: &HashSet<Vec<u8>>,
    ) -> Result<Vec<Vec<u8>>, Status> {
        let high = self.key_table(device)?.record_high_water();
        if high == 0 || limit == 0 {
            return Ok(Vec::new());
        }
        let section = &self.layout.devices[device];
        let hand_field = section.progress + 40;
        let ages = section.ages.start;
        let mut hand = usize::try_from(read_word(self.mapping.bytes(), hand_field))
            .ok()
            .filter(|&index| index < high)
            .unwrap_or(0);
        let mut picks = Vec::new();
        let mut selected = HashSet::new();
        for _ in 0..=3 {
            let mut progress = false;
            for _ in 0..high {
                let slot = hand;
                hand = (hand + 1) % high;
                if selected.contains(&slot) {
                    continue;
                }
                let Some((owner, record)) = self
                    .key_table(device)?
                    .record_at(slot)
                    .map_err(|_| Status::IoError)?
                else {
                    continue;
                };
                if owner != device {
                    return Err(Status::IoError);
                }
                let id = order_id(&record.identity);
                if skip.contains(&id) {
                    continue;
                }
                let age = &mut self.mapping.bytes_mut()[ages + slot];
                if *age == 0 {
                    selected.insert(slot);
                    picks.push(id);
                    if picks.len() == limit {
                        break;
                    }
                } else {
                    *age = (*age).min(3) - 1;
                }
                progress = true;
            }
            if !progress || picks.len() == limit {
                break;
            }
        }
        write_word(self.mapping.bytes_mut(), hand_field, hand as u64);
        Ok(picks)
    }

    fn membership(&self, ordinal: usize, key: &Key) -> Option<bool> {
        let section = self.layout.devices.get(ordinal)?;
        match MappedKeyIndex::membership(
            self.mapping.live_bytes(section.keys.clone()),
            &self.assignment,
            ordinal,
            key,
            64,
        ) {
            Ok(MappedMembership::Present) => Some(true),
            Ok(MappedMembership::Absent) => Some(false),
            Ok(MappedMembership::Unknown) => None,
            Err(_) => {
                self.mapping.poison_live();
                None
            }
        }
    }
}

/// The owning Agent's handle to the shared bytes and local observers.
pub(super) struct LiveRegion {
    image: RefCell<Option<LiveRegionImage>>,
    observer: RefCell<Option<RegionPublicationObserver>>,
}

impl LiveRegion {
    fn own(
        mut mapping: RegionMapping,
        layout: LiveRegionLayout,
        assignment: RegionAssignment,
    ) -> Self {
        let observer = mapping.take_publication_observer();
        let image = LiveRegionImage {
            mapping,
            layout,
            assignment,
        };
        Self {
            image: RefCell::new(Some(image)),
            observer: RefCell::new(observer),
        }
    }

    /// Validate the descriptor before any fallback overwrites a mapped image.
    pub(super) fn validate_destination(
        mapping: &RegionMapping,
        assignment: &RegionAssignment,
    ) -> Result<(), RegionHeaderError> {
        let layout = LiveRegionLayout::for_assignment(assignment)
            .ok_or(RegionHeaderError::InvalidDescriptor)?;
        let bytes = mapping.bytes();
        if bytes.len() < layout.bytes {
            return Err(RegionHeaderError::InvalidDescriptor);
        }
        if bytes[..16].iter().all(|&byte| byte == 0)
            && bytes[24..PAGE].iter().all(|&byte| byte == 0)
            && bytes[layout.directory.clone()]
                .iter()
                .all(|&byte| byte == 0)
        {
            return Ok(());
        }
        if &bytes[..8] == MAGIC {
            match region_layout::validate_region_directory(&bytes[PAGE..], assignment) {
                Ok(_) => return Ok(()),
                Err(RegionHeaderError::Damaged) if mapping.initial_dirty() => return Ok(()),
                Err(error) => return Err(error),
            }
        }
        if mapping.initial_dirty() {
            return Ok(());
        }
        Err(RegionHeaderError::InvalidDescriptor)
    }

    /// Wrap a clean validated image and check the fixed roots without scanning live data.
    pub(super) fn attach(
        mapping: RegionMapping,
        assignment: RegionAssignment,
    ) -> Result<Self, Box<(RegionMapping, RegionHeaderError)>> {
        let started = std::time::Instant::now();
        let Some(layout) = LiveRegionLayout::for_assignment(&assignment) else {
            return Err(Box::new((mapping, RegionHeaderError::InvalidDescriptor)));
        };
        if mapping
            .clean_generation()
            .is_none_or(|generation| generation == 0)
            || mapping.bytes().len() < layout.bytes
            || &mapping.bytes()[..8] != MAGIC
            || read_word(mapping.bytes(), 8) != layout.bytes as u64
        {
            return Err(Box::new((mapping, RegionHeaderError::Damaged)));
        }
        if let Err(error) =
            region_layout::validate_region_directory(&mapping.bytes()[PAGE..], &assignment)
        {
            return Err(Box::new((mapping, error)));
        }
        let mut mapping = mapping;
        let observer = mapping.take_publication_observer();
        let mut image = LiveRegionImage {
            mapping,
            layout,
            assignment,
        };
        let valid = image.protection_count().is_ok()
            && (0..image.layout.devices.len()).all(|ordinal| {
                image.progress(ordinal).is_ok()
                    && image.key_table(ordinal).is_ok()
                    && image.allocator(ordinal).is_ok()
            });
        if !valid || image.validate_pending().is_err() {
            image.mapping.set_publication_observer_for_test(observer);
            return Err(Box::new((image.mapping, RegionHeaderError::Damaged)));
        }
        tracing::debug!(
            devices = image.layout.devices.len(),
            protections = image.protection_count().unwrap_or_default(),
            attach_us = started.elapsed().as_micros() as u64,
            "g3: verified mapped roots and outstanding protections"
        );
        Ok(Self {
            image: RefCell::new(Some(image)),
            observer: RefCell::new(observer),
        })
    }

    /// Seed a fresh or dirty image while the caller holds the media fence and validated disk state.
    pub(super) fn begin_rebuild(
        mapping: RegionMapping,
        assignment: RegionAssignment,
    ) -> Result<Self, Status> {
        Self::validate_destination(&mapping, &assignment).map_err(|_| Status::InvalidArgument)?;
        let header = region_layout::encode_region_header(&assignment)
            .map_err(|_| Status::InvalidArgument)?;
        let layout =
            LiveRegionLayout::for_assignment(&assignment).ok_or(Status::InvalidArgument)?;
        if mapping.bytes().len() < layout.bytes || header.len() != layout.directory.len() {
            return Err(Status::InvalidArgument);
        }
        let owner = Self::own(mapping, layout, assignment);
        {
            let mut guard = owner.image.borrow_mut();
            let image = guard.as_mut().ok_or(Status::IoError)?;
            image.mapping.poison();
            owner.observe(RegionPublicationStage::Dirty);
            let bytes = image.mapping.bytes_mut();
            bytes[..8].copy_from_slice(MAGIC);
            write_word(bytes, 8, image.layout.bytes as u64);
            bytes[image.layout.directory.clone()].copy_from_slice(&header);
            image.write_protection_count(0);
            for ordinal in 0..image.layout.devices.len() {
                let section = &image.layout.devices[ordinal];
                let bytes = image.mapping.bytes_mut();
                bytes[section.keys.clone()].fill(0);
                bytes[section.ages.clone()].fill(0);
                write_word(bytes, section.progress + 40, 0);
                MappedKeyIndex::initialize(&mut bytes[section.keys.clone()], section.units)
                    .map_err(|_| Status::IoError)?;
                MappedExtentAllocator::initialize(
                    &mut bytes[section.allocator.clone()],
                    section.units,
                )
                .ok_or(Status::IoError)?;
                image.set_progress(ordinal, LiveProgress::default())?;
            }
        }
        Ok(owner)
    }

    /// Mutate one batch of an unpublished rebuild.
    pub(super) fn rebuild_batch<T>(
        &self,
        change: impl FnOnce(&mut LiveRegionImage) -> Result<T, Status>,
    ) -> Result<T, Status> {
        let mut guard = self.image.borrow_mut();
        let image = guard.as_mut().ok_or(Status::IoError)?;
        if image.mapping.clean_generation().is_some() {
            return Err(Status::IoError);
        }
        change(image)
    }

    pub(super) fn publish_rebuild(&self) -> Result<(), Status> {
        self.rebuild_batch(|image| {
            image.mapping.publish_live_generation(1);
            Ok(())
        })?;
        self.observe(RegionPublicationStage::Clean);
        Ok(())
    }

    pub(super) fn detach(&self) {
        self.image.borrow_mut().take();
    }

    fn observe(&self, stage: RegionPublicationStage) {
        if let Some(observer) = &*self.observer.borrow() {
            observer(stage);
        }
    }

    pub(super) fn set_observer(&self, observer: Option<RegionPublicationObserver>) {
        *self.observer.borrow_mut() = observer;
    }

    pub(super) fn contains(&self, ordinal: usize, key: &Key) -> Option<bool> {
        self.read(|image| Ok(image.membership(ordinal, key)))
            .ok()
            .flatten()
    }

    pub(super) fn read<T>(
        &self,
        read: impl FnOnce(&LiveRegionImage) -> Result<T, Status>,
    ) -> Result<T, Status> {
        let guard = self.image.borrow();
        let image = guard.as_ref().ok_or(Status::IoError)?;
        image.mapping.clean_generation().ok_or(Status::IoError)?;
        let result = read(image);
        if matches!(result, Err(Status::IoError)) {
            image.mapping.poison_live();
        }
        result
    }

    /// Use mutable views for synchronous operations that do not change mapped bytes.
    pub(super) fn inspect<T>(
        &self,
        read: impl FnOnce(&mut LiveRegionImage) -> Result<T, Status>,
    ) -> Result<T, Status> {
        let mut guard = self.image.borrow_mut();
        let image = guard.as_mut().ok_or(Status::IoError)?;
        image.mapping.clean_generation().ok_or(Status::IoError)?;
        let result = read(image);
        if matches!(result, Err(Status::IoError)) {
            image.mapping.poison_live();
        }
        result
    }

    /// Publish one group-wide transaction. An error leaves the mapping dirty
    /// so a future owner recovers from validated disk authority.
    pub(super) fn transact<T>(
        &self,
        change: impl FnOnce(&mut LiveRegionImage) -> Result<T, Status>,
    ) -> Result<T, Status> {
        let mut guard = self.image.borrow_mut();
        let image = guard.as_mut().ok_or(Status::IoError)?;
        let generation = image.mapping.clean_generation().ok_or(Status::IoError)?;
        if generation == u64::MAX >> 1 {
            return Err(Status::IoError);
        }
        image.mapping.poison();
        self.observe(RegionPublicationStage::Dirty);
        let result = change(image)?;
        image.mapping.publish_live_generation(generation + 1);
        self.observe(RegionPublicationStage::Clean);
        Ok(result)
    }
}

/// Generational clock over the same arena slots used by the live key hash table.
/// Ages and the clock hand influence victim priority only. They are clamped on
/// read, and an interrupted age update cannot change mappings or ownership.
pub(super) struct LiveClock {
    region: Rc<LiveRegion>,
    devices: Vec<DeviceId>,
}

impl LiveClock {
    pub(super) fn new(region: Rc<LiveRegion>, devices: Vec<DeviceId>) -> Self {
        Self { region, devices }
    }

    fn ordinal(&self, device: DeviceId) -> Option<usize> {
        self.devices.iter().position(|&id| id == device)
    }
}

impl StoreReclaimer for LiveClock {
    fn enabled(&self) -> bool {
        true
    }

    fn touch(&mut self, device_id: DeviceId, identity: &[u8]) {
        if let (Some(ordinal), Some(key)) = (self.ordinal(device_id), key_of_order_id(identity)) {
            if self
                .region
                .inspect(|image| image.touch_age(ordinal, &key))
                .is_err()
            {
                tracing::warn!(device_id, "g3: could not age live record");
            }
        }
    }

    fn forget(&mut self, _: DeviceId, _: &[u8]) {
        // A deleted arena slot is no longer visible to the clock.
    }

    fn seed(&mut self, _: &[KeyLocation]) {
        // The clock already covers the live arena.
    }

    fn victims(
        &mut self,
        device_id: DeviceId,
        limit: usize,
        skip: &HashSet<Vec<u8>>,
    ) -> Vec<Vec<u8>> {
        let Some(ordinal) = self.ordinal(device_id) else {
            return Vec::new();
        };
        self.region
            .inspect(|image| image.clock_victims(ordinal, limit, skip))
            .unwrap_or_else(|_| {
                tracing::warn!(device_id, "g3: could not read live eviction clock");
                Vec::new()
            })
    }
}
