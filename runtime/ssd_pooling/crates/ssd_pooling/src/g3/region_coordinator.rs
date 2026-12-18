// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Group coordination for shared mappings, reservations and retired extents.
//!
//! LocalG3 reconciles disk authority and reconstructs allocator state before
//! using a coordinator recovered from a clean image.

use std::collections::{BTreeMap, BTreeSet};

use super::device_index::EntryToken;
use super::format::FileRecord;
use super::region_layout::{
    self, RegionAssignment, RegionLayout, RegionProtection, RegionProtectionKind,
    REGION_MAPPING_BYTES, REGION_PROTECTION_BYTES, REGION_STATE_OFFSET,
};
use super::region_mapping::{PublicationError, RegionMapping, SlotUpdate};
use super::types::Key;

#[derive(Clone)]
struct Reservation {
    protection: RegionProtection,
    token: Option<EntryToken>,
    logical_bytes: u64,
}

/// Completion of one previously reserved store.
pub struct RegionCompletion {
    /// Ordered device ordinal.
    pub device: usize,
    /// Token returned by the native index reservation.
    pub token: EntryToken,
    /// First unit of the protected extent.
    pub first_unit: u64,
    /// Mapping after successful retired I/O, or `None` for rollback.
    pub record: Option<FileRecord>,
}

/// Dense slot coordinator for a new empty assignment.
///
/// Each pending reservation retains one generation for its eventual completion
/// or rollback. This prevents unrelated new reservations consuming that space.
pub struct RegionCoordinator {
    region: RegionMapping,
    assignment: RegionAssignment,
    layout: RegionLayout,
    mappings: Vec<(usize, FileRecord)>,
    mapping_slots: BTreeMap<(usize, Key), usize>,
    reservations: Vec<Reservation>,
    ranges: BTreeMap<(usize, u64), u64>,
    identities: BTreeSet<(usize, Key)>,
    ids: BTreeSet<(usize, u64)>,
    last_generation: BTreeMap<usize, u64>,
    last_cutoff: BTreeMap<usize, u64>,
}

impl RegionCoordinator {
    /// Start on a freshly initialized empty region; existing images are rejected.
    /// This is not a recovery entry point.
    pub fn for_empty(
        region: RegionMapping,
        assignment: RegionAssignment,
    ) -> Result<Self, PublicationError> {
        let generation = region.clean_generation().ok_or(PublicationError::Dirty)?;
        if generation != 1 {
            return Err(PublicationError::InvalidUpdate);
        }
        let layout = region_layout::validate_region_header(region.bytes(), &assignment)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        let state = region_layout::decode_region_state(region.bytes())
            .map_err(|_| PublicationError::InvalidUpdate)?;
        if state != (0, 0, 1) {
            return Err(PublicationError::InvalidUpdate);
        }
        Ok(Self {
            region,
            assignment,
            layout,
            mappings: Vec::new(),
            mapping_slots: BTreeMap::new(),
            reservations: Vec::new(),
            ranges: BTreeMap::new(),
            identities: BTreeSet::new(),
            ids: BTreeSet::new(),
            last_generation: BTreeMap::new(),
            last_cutoff: BTreeMap::new(),
        })
    }

    /// Rebuild the coordinator's bookkeeping from a clean, validated image.
    ///
    /// Before allowing any operation, the caller must reconcile the disk
    /// authorities and reconstruct the allocator and its protected extents.
    /// Every intervening writer under the assignment fence must maintain this
    /// region, or invalidate and retire it before mutating disk-only state or
    /// reusing extents. A retained image cannot safely be attached after a
    /// writer bypasses it, even if disk authority has not advanced.
    #[doc(hidden)] // recovery integration support
    pub fn from_clean_image(
        region: RegionMapping,
        assignment: RegionAssignment,
    ) -> Result<Self, PublicationError> {
        region.clean_generation().ok_or(PublicationError::Dirty)?;
        let layout = region_layout::validate_region_header(region.bytes(), &assignment)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        let (mappings, protections) =
            region_layout::decode_region_image(region.bytes(), &assignment)
                .map_err(|_| PublicationError::InvalidUpdate)?;
        let mut mapping_slots = BTreeMap::new();
        let mut ranges = BTreeMap::new();
        let mut identities = BTreeSet::new();
        let mut ids = BTreeSet::new();
        let mut last_cutoff = BTreeMap::new();
        for (slot, (device, record)) in mappings.iter().enumerate() {
            mapping_slots.insert((*device, record.identity.clone()), slot);
            ranges.insert((*device, record.first_unit), record.unit_count);
            identities.insert((*device, record.identity.clone()));
            ids.insert((*device, record.allocation_id));
        }
        let mut reservations = Vec::with_capacity(protections.len());
        for protection in protections {
            ranges.insert(
                (protection.device_ordinal, protection.first_unit),
                protection.unit_count,
            );
            if protection.kind == RegionProtectionKind::Retired {
                let cutoff = last_cutoff.entry(protection.device_ordinal).or_insert(0);
                *cutoff = (*cutoff).max(protection.cutoff);
            }
            reservations.push(Reservation {
                protection,
                token: None,
                logical_bytes: 0,
            });
        }
        Ok(Self {
            region,
            assignment,
            layout,
            mappings,
            mapping_slots,
            reservations,
            ranges,
            identities,
            ids,
            last_generation: BTreeMap::new(),
            last_cutoff,
        })
    }

    fn has_overlap(&self, device: usize, first: u64, count: u64) -> bool {
        let Some(end) = first.checked_add(count) else {
            return true;
        };
        if count == 0 {
            return true;
        }
        if let Some((&(other, start), &len)) = self.ranges.range(..=(device, first)).next_back() {
            if other == device && start.checked_add(len).is_none_or(|limit| limit > first) {
                return true;
            }
        }
        self.ranges
            .range((device, first)..)
            .next()
            .is_some_and(|(&(other, start), _)| other == device && start < end)
    }

    /// Install the synchronous publication observer used by recovery tests.
    #[doc(hidden)] // integration test support
    pub fn set_publication_observer_for_test(
        &mut self,
        observer: Option<super::region_mapping::RegionPublicationObserver>,
    ) {
        self.region.set_publication_observer_for_test(observer);
    }

    /// Mark the mapped image unavailable after a native/shared inconsistency.
    pub fn poison(&mut self) {
        self.region.poison();
    }

    /// Ordered assignment represented by this coordinator.
    pub fn assignment(&self) -> &RegionAssignment {
        &self.assignment
    }

    /// Protect one reservation before submitting payload I/O.
    pub fn reserve(
        &mut self,
        device: usize,
        token: &EntryToken,
        first: u64,
        count: u64,
        logical_bytes: u64,
    ) -> Result<(), PublicationError> {
        let generation = self
            .region
            .clean_generation()
            .ok_or(PublicationError::Dirty)?;
        let remaining = (u64::MAX >> 1) - generation;
        let held = u64::try_from(self.reservations.len())
            .map_err(|_| PublicationError::GenerationExhausted)?;
        if remaining
            < held
                .checked_add(2)
                .ok_or(PublicationError::GenerationExhausted)?
        {
            return Err(PublicationError::GenerationExhausted);
        }
        let intended = FileRecord {
            allocation_id: token.allocation_id,
            first_unit: first,
            unit_count: count,
            logical_bytes,
            identity: token.identity.clone(),
        };
        region_layout::encode_mapping_slot(&self.assignment, device, &intended)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        if token.generation <= self.last_generation.get(&device).copied().unwrap_or(0)
            || token.allocation_id == 0
            || token.generation == 0
            || token.reader_id != 0
            || token.identity.namespace.as_bytes() != self.assignment.namespace
            || self.identities.contains(&(device, token.identity.clone()))
            || self.ids.contains(&(device, token.allocation_id))
            || self.reservations.iter().any(|r| {
                r.protection.device_ordinal == device
                    && r.token.as_ref().is_some_and(|pending| {
                        pending.identity == token.identity
                            || pending.allocation_id == token.allocation_id
                    })
            })
            || self.reservations.len() as u64 >= self.layout.protection_capacity
            || (self.mappings.len() as u64)
                .checked_add(self.reservations.len() as u64)
                .is_none_or(|n| n >= self.layout.mapping_capacity)
            || self.has_overlap(device, first, count)
        {
            return Err(PublicationError::InvalidUpdate);
        }
        let protection = RegionProtection {
            device_ordinal: device,
            first_unit: first,
            unit_count: count,
            cutoff: 0,
            kind: RegionProtectionKind::Reservation,
            authority_mask: 0,
        };
        let slot = region_layout::encode_protection_slot(&self.assignment, &protection)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        let state = region_layout::encode_region_state(
            self.mappings.len() as u64,
            self.reservations.len() as u64 + 1,
            generation + 1,
        )
        .map_err(|_| PublicationError::InvalidUpdate)?;
        let offset = self.layout.protections_offset
            + self.reservations.len() as u64 * REGION_PROTECTION_BYTES;
        let updates = [
            SlotUpdate {
                offset: usize::try_from(offset).map_err(|_| PublicationError::InvalidUpdate)?,
                bytes: &slot,
            },
            SlotUpdate {
                offset: REGION_STATE_OFFSET,
                bytes: &state,
            },
        ];
        self.region.publish_updates(&self.assignment, &updates)?;
        self.ranges.insert((device, first), count);
        self.last_generation.insert(device, token.generation);
        self.reservations.push(Reservation {
            protection,
            token: Some(token.clone()),
            logical_bytes,
        });
        Ok(())
    }

    /// Hide a mapping and retain its extent as conservatively protected.
    /// The caller must first prevent new native readers and must not release the
    /// extent until readers, captures and disk authority have been reconciled.
    pub fn hide(
        &mut self,
        device: usize,
        identity: &Key,
        cutoff: u64,
    ) -> Result<RegionProtection, PublicationError> {
        if cutoff <= self.last_cutoff.get(&device).copied().unwrap_or(0) {
            return Err(PublicationError::InvalidUpdate);
        }
        let index = *self
            .mapping_slots
            .get(&(device, identity.clone()))
            .ok_or(PublicationError::InvalidUpdate)?;
        let generation = self
            .region
            .clean_generation()
            .ok_or(PublicationError::Dirty)?;
        let remaining = (u64::MAX >> 1) - generation;
        let held = u64::try_from(self.reservations.len())
            .map_err(|_| PublicationError::GenerationExhausted)?;
        if remaining
            < held
                .checked_add(2)
                .ok_or(PublicationError::GenerationExhausted)?
        {
            return Err(PublicationError::GenerationExhausted);
        }
        if self.reservations.len() as u64 >= self.layout.protection_capacity {
            return Err(PublicationError::InvalidUpdate);
        }
        let (_, record) = &self.mappings[index];
        let protection = RegionProtection {
            device_ordinal: device,
            first_unit: record.first_unit,
            unit_count: record.unit_count,
            cutoff,
            kind: RegionProtectionKind::Retired,
            authority_mask: 3,
        };
        let protection_slot = region_layout::encode_protection_slot(&self.assignment, &protection)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        let moved = if index + 1 < self.mappings.len() {
            let (moved_device, moved_record) = self.mappings.last().expect("nonempty mappings");
            Some(
                region_layout::encode_mapping_slot(&self.assignment, *moved_device, moved_record)
                    .map_err(|_| PublicationError::InvalidUpdate)?,
            )
        } else {
            None
        };
        let state = region_layout::encode_region_state(
            self.mappings.len() as u64 - 1,
            self.reservations.len() as u64 + 1,
            generation + 1,
        )
        .map_err(|_| PublicationError::InvalidUpdate)?;
        let mut updates = Vec::with_capacity(3);
        if let Some(slot) = moved.as_ref() {
            let offset = self.layout.mappings_offset + index as u64 * REGION_MAPPING_BYTES;
            updates.push(SlotUpdate {
                offset: usize::try_from(offset).map_err(|_| PublicationError::InvalidUpdate)?,
                bytes: slot,
            });
        }
        let offset = self.layout.protections_offset
            + self.reservations.len() as u64 * REGION_PROTECTION_BYTES;
        updates.push(SlotUpdate {
            offset: usize::try_from(offset).map_err(|_| PublicationError::InvalidUpdate)?,
            bytes: &protection_slot,
        });
        updates.push(SlotUpdate {
            offset: REGION_STATE_OFFSET,
            bytes: &state,
        });
        self.region.publish_updates(&self.assignment, &updates)?;
        let (_, removed) = self.mappings.swap_remove(index);
        self.mapping_slots
            .remove(&(device, removed.identity.clone()));
        self.identities.remove(&(device, removed.identity));
        self.ids.remove(&(device, removed.allocation_id));
        if let Some((moved_device, moved_record)) = self.mappings.get(index) {
            self.mapping_slots
                .insert((*moved_device, moved_record.identity.clone()), index);
        }
        self.last_cutoff.insert(device, cutoff);
        self.reservations.push(Reservation {
            protection,
            token: None,
            logical_bytes: 0,
        });
        Ok(protection)
    }

    /// Retire a previously hidden extent after all readers, captures and v2
    /// disk authorities have independently stopped protecting it.
    /// This prototype does not perform that reconciliation; callers must prove
    /// it before invoking this method. It is not a recovery entry point.
    pub fn release_retired(
        &mut self,
        protection: RegionProtection,
    ) -> Result<(), PublicationError> {
        if protection.kind != RegionProtectionKind::Retired {
            return Err(PublicationError::InvalidUpdate);
        }
        self.release_protection(protection)
    }

    /// Release a reservation recovered after the previous owner and its I/O retired.
    pub(crate) fn release_abandoned(
        &mut self,
        protection: RegionProtection,
    ) -> Result<(), PublicationError> {
        if protection.kind != RegionProtectionKind::Reservation {
            return Err(PublicationError::InvalidUpdate);
        }
        self.release_protection(protection)
    }

    fn release_protection(&mut self, protection: RegionProtection) -> Result<(), PublicationError> {
        let index = self
            .reservations
            .iter()
            .position(|r| r.token.is_none() && r.protection == protection)
            .ok_or(PublicationError::InvalidUpdate)?;
        let generation = self
            .region
            .clean_generation()
            .ok_or(PublicationError::Dirty)?;
        let next = generation
            .checked_add(1)
            .filter(|&n| n <= u64::MAX >> 1)
            .ok_or(PublicationError::GenerationExhausted)?;
        let moved = if index + 1 < self.reservations.len() {
            Some(
                region_layout::encode_protection_slot(
                    &self.assignment,
                    &self
                        .reservations
                        .last()
                        .expect("nonempty protections")
                        .protection,
                )
                .map_err(|_| PublicationError::InvalidUpdate)?,
            )
        } else {
            None
        };
        let state = region_layout::encode_region_state(
            self.mappings.len() as u64,
            self.reservations.len() as u64 - 1,
            next,
        )
        .map_err(|_| PublicationError::InvalidUpdate)?;
        let mut updates = Vec::with_capacity(2);
        if let Some(slot) = moved.as_ref() {
            let offset = self.layout.protections_offset + index as u64 * REGION_PROTECTION_BYTES;
            updates.push(SlotUpdate {
                offset: usize::try_from(offset).map_err(|_| PublicationError::InvalidUpdate)?,
                bytes: slot,
            });
        }
        updates.push(SlotUpdate {
            offset: REGION_STATE_OFFSET,
            bytes: &state,
        });
        self.region.publish_updates(&self.assignment, &updates)?;
        self.reservations.swap_remove(index);
        self.ranges
            .remove(&(protection.device_ordinal, protection.first_unit));
        Ok(())
    }

    /// Complete or roll back one reservation after payload I/O retires.
    pub fn finish(
        &mut self,
        device: usize,
        token: &EntryToken,
        first: u64,
        record: Option<FileRecord>,
    ) -> Result<(), PublicationError> {
        self.finish_batch(vec![RegionCompletion {
            device,
            token: token.clone(),
            first_unit: first,
            record,
        }])
    }

    /// Publish all completions in one group generation, including across devices.
    /// All validation and slot encoding finish before the dirty word is published.
    pub fn finish_batch(
        &mut self,
        completions: Vec<RegionCompletion>,
    ) -> Result<(), PublicationError> {
        if completions.is_empty() {
            return Ok(());
        }
        let generation = self
            .region
            .clean_generation()
            .ok_or(PublicationError::Dirty)?;
        let next = generation
            .checked_add(1)
            .filter(|&n| n <= u64::MAX >> 1)
            .ok_or(PublicationError::GenerationExhausted)?;
        let mut reservations = self.reservations.clone();
        let mut touched = BTreeSet::new();
        let mut added = Vec::new();
        let mut released = Vec::new();
        for completion in completions {
            let position = reservations
                .iter()
                .position(|r| {
                    r.protection.device_ordinal == completion.device
                        && r.protection.first_unit == completion.first_unit
                        && r.token.as_ref() == Some(&completion.token)
                })
                .ok_or(PublicationError::InvalidUpdate)?;
            let reservation = reservations.swap_remove(position);
            if position < reservations.len() {
                touched.insert(position);
            }
            if let Some(record) = completion.record {
                if record.first_unit != completion.first_unit
                    || record.unit_count != reservation.protection.unit_count
                    || record.identity != completion.token.identity
                    || record.allocation_id != completion.token.allocation_id
                    || record.logical_bytes != reservation.logical_bytes
                    || self
                        .identities
                        .contains(&(completion.device, record.identity.clone()))
                    || self
                        .ids
                        .contains(&(completion.device, record.allocation_id))
                {
                    return Err(PublicationError::InvalidUpdate);
                }
                let slot = region_layout::encode_mapping_slot(
                    &self.assignment,
                    completion.device,
                    &record,
                )
                .map_err(|_| PublicationError::InvalidUpdate)?;
                added.push((completion.device, record, slot));
            } else {
                released.push((completion.device, completion.first_unit));
            }
        }
        let mapping_count = self
            .mappings
            .len()
            .checked_add(added.len())
            .ok_or(PublicationError::InvalidUpdate)?;
        if mapping_count as u64 > self.layout.mapping_capacity {
            return Err(PublicationError::InvalidUpdate);
        }
        let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
        for (index, (_, _, slot)) in added.iter().enumerate() {
            let offset = self.layout.mappings_offset
                + (self.mappings.len() + index) as u64 * REGION_MAPPING_BYTES;
            writes.push((
                usize::try_from(offset).map_err(|_| PublicationError::InvalidUpdate)?,
                slot.to_vec(),
            ));
        }
        for index in touched
            .into_iter()
            .filter(|&index| index < reservations.len())
        {
            let offset = self.layout.protections_offset + index as u64 * REGION_PROTECTION_BYTES;
            let slot = region_layout::encode_protection_slot(
                &self.assignment,
                &reservations[index].protection,
            )
            .map_err(|_| PublicationError::InvalidUpdate)?;
            writes.push((
                usize::try_from(offset).map_err(|_| PublicationError::InvalidUpdate)?,
                slot.to_vec(),
            ));
        }
        let state = region_layout::encode_region_state(
            mapping_count as u64,
            reservations.len() as u64,
            next,
        )
        .map_err(|_| PublicationError::InvalidUpdate)?;
        writes.push((REGION_STATE_OFFSET, state.to_vec()));
        let updates: Vec<_> = writes
            .iter()
            .map(|(offset, bytes)| SlotUpdate {
                offset: *offset,
                bytes,
            })
            .collect();
        self.region.publish_updates(&self.assignment, &updates)?;
        self.reservations = reservations;
        for (device, record, _) in added {
            self.identities.insert((device, record.identity.clone()));
            self.ids.insert((device, record.allocation_id));
            self.mapping_slots
                .insert((device, record.identity.clone()), self.mappings.len());
            self.mappings.push((device, record));
        }
        for range in released {
            self.ranges.remove(&range);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::region_layout::RegionDevice;
    use super::*;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    fn coordinator() -> RegionCoordinator {
        let mut assignment = RegionAssignment {
            group: b"g".to_vec(),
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
        let mut other = assignment.devices[0].clone();
        other.identity = [4; 32];
        other.incarnation = [5; 16];
        assignment.devices.push(other);
        // SAFETY: the name and flags are valid for memfd_create.
        let raw = unsafe {
            libc::memfd_create(
                c"g3-coordinator".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(raw >= 0);
        // SAFETY: raw is a newly created, uniquely owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: fd is valid and the requested length is representable.
        let truncated = unsafe { libc::ftruncate(fd.as_raw_fd(), 65536) };
        assert_eq!(truncated, 0);
        // SAFETY: the fd is valid and the seal flags are supported for memfds.
        let sealed = unsafe {
            libc::fcntl(
                fd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            )
        };
        assert_eq!(sealed, 0);
        // SAFETY: the test exclusively owns this new size-sealed memfd.
        let mut region = unsafe { RegionMapping::map(fd, 0, 65536) }.unwrap();
        // SAFETY: the test models freshly provisioned empty media and a new region.
        unsafe { region.initialize_empty(&assignment) }.unwrap();
        RegionCoordinator::for_empty(region, assignment).unwrap()
    }

    #[test]
    fn clean_image_retains_protection_until_retirement() {
        let mut original = coordinator();
        let token = EntryToken {
            identity: Key::new("ns", "first"),
            allocation_id: 1,
            generation: 1,
            reader_id: 0,
        };
        original.reserve(0, &token, 0, 2, 1024 * 1024 + 1).unwrap();
        let record = FileRecord {
            allocation_id: 1,
            first_unit: 0,
            unit_count: 2,
            logical_bytes: 1024 * 1024 + 1,
            identity: token.identity.clone(),
        };
        original.finish(0, &token, 0, Some(record)).unwrap();
        let retired = original.hide(0, &token.identity, 3).unwrap();
        let RegionCoordinator {
            region, assignment, ..
        } = original;
        let mut restored = RegionCoordinator::from_clean_image(region, assignment).unwrap();
        let replacement = EntryToken {
            identity: Key::new("ns", "replacement"),
            allocation_id: 2,
            generation: 2,
            reader_id: 0,
        };
        assert_eq!(
            restored.reserve(0, &replacement, 1, 1, 1),
            Err(PublicationError::InvalidUpdate)
        );
        restored.release_retired(retired).unwrap();
        restored.reserve(0, &replacement, 1, 1, 1).unwrap();
    }

    #[test]
    fn recovered_inflight_reservation_cannot_be_released_as_retired() {
        let mut original = coordinator();
        let token = EntryToken {
            identity: Key::new("ns", "pending"),
            allocation_id: 1,
            generation: 1,
            reader_id: 0,
        };
        original.reserve(0, &token, 0, 1, 1).unwrap();
        let protection = original.reservations[0].protection;
        let RegionCoordinator {
            region, assignment, ..
        } = original;
        let mut restored = RegionCoordinator::from_clean_image(region, assignment).unwrap();
        assert_eq!(
            restored.release_retired(protection),
            Err(PublicationError::InvalidUpdate)
        );
        assert!(restored.has_overlap(0, 0, 1));
    }

    #[test]
    fn batch_finishes_two_devices_in_one_generation() {
        let mut coordinator = coordinator();
        let first = EntryToken {
            identity: Key::new("ns", "first"),
            allocation_id: 1,
            generation: 1,
            reader_id: 0,
        };
        let second = EntryToken {
            identity: Key::new("ns", "second"),
            allocation_id: 1,
            generation: 1,
            reader_id: 0,
        };
        coordinator.reserve(0, &first, 0, 1, 1).unwrap();
        coordinator.reserve(1, &second, 0, 1, 1).unwrap();
        let before = coordinator.region.clean_generation().unwrap();
        let first_record = FileRecord {
            allocation_id: 1,
            first_unit: 0,
            unit_count: 1,
            logical_bytes: 1,
            identity: first.identity.clone(),
        };
        let second_record = FileRecord {
            allocation_id: 1,
            first_unit: 0,
            unit_count: 1,
            logical_bytes: 1,
            identity: second.identity.clone(),
        };
        coordinator
            .finish_batch(vec![
                RegionCompletion {
                    device: 0,
                    token: first,
                    first_unit: 0,
                    record: Some(first_record.clone()),
                },
                RegionCompletion {
                    device: 1,
                    token: second,
                    first_unit: 0,
                    record: Some(second_record.clone()),
                },
            ])
            .unwrap();
        assert_eq!(coordinator.region.clean_generation(), Some(before + 1));
        assert_eq!(
            region_layout::decode_region_mappings(
                coordinator.region.bytes(),
                &coordinator.assignment
            ),
            Ok(vec![(0, first_record), (1, second_record.clone())])
        );
        assert!(region_layout::decode_region_protections(
            coordinator.region.bytes(),
            &coordinator.assignment
        )
        .unwrap()
        .is_empty());
        let protection = coordinator.hide(0, &Key::new("ns", "first"), 3).unwrap();
        assert_eq!(
            region_layout::decode_region_mappings(
                coordinator.region.bytes(),
                &coordinator.assignment
            ),
            Ok(vec![(1, second_record)])
        );
        assert_eq!(
            region_layout::decode_region_protections(
                coordinator.region.bytes(),
                &coordinator.assignment
            ),
            Ok(vec![protection])
        );
        let replacement = EntryToken {
            identity: Key::new("ns", "replacement"),
            allocation_id: 2,
            generation: 2,
            reader_id: 0,
        };
        assert_eq!(
            coordinator.reserve(0, &replacement, 0, 1, 1),
            Err(PublicationError::InvalidUpdate)
        );
        coordinator.release_retired(protection).unwrap();
        coordinator.reserve(0, &replacement, 0, 1, 1).unwrap();
        let record = FileRecord {
            allocation_id: 2,
            first_unit: 0,
            unit_count: 1,
            logical_bytes: 1,
            identity: replacement.identity.clone(),
        };
        coordinator
            .finish(0, &replacement, 0, Some(record))
            .unwrap();
        let newer = coordinator.hide(0, &replacement.identity, 4).unwrap();
        let before = coordinator.region.bytes().to_vec();
        assert_eq!(
            coordinator.release_retired(protection),
            Err(PublicationError::InvalidUpdate)
        );
        assert_eq!(coordinator.region.bytes(), before);
        coordinator.release_retired(newer).unwrap();
    }

    #[test]
    fn pending_reservations_keep_cleanup_generation() {
        let mut coordinator = coordinator();
        let generation = (u64::MAX >> 1) - 2;
        let state = region_layout::encode_region_state(0, 0, generation).unwrap();
        coordinator.region.bytes_mut()[16..24].copy_from_slice(&(generation << 1).to_le_bytes());
        coordinator.region.bytes_mut()
            [region_layout::REGION_STATE_OFFSET..region_layout::REGION_STATE_OFFSET + state.len()]
            .copy_from_slice(&state);
        let first = EntryToken {
            identity: Key::new("ns", "first"),
            allocation_id: 1,
            generation: 1,
            reader_id: 0,
        };
        let second = EntryToken {
            identity: Key::new("ns", "second"),
            allocation_id: 2,
            generation: 2,
            reader_id: 0,
        };
        coordinator.reserve(0, &first, 0, 1, 1).unwrap();
        let before = coordinator.region.bytes().to_vec();
        assert_eq!(
            coordinator.reserve(0, &second, 2, 1, 1),
            Err(PublicationError::GenerationExhausted)
        );
        assert_eq!(coordinator.region.bytes(), before);
        coordinator.finish(0, &first, 0, None).unwrap();
        assert_eq!(coordinator.region.clean_generation(), Some(u64::MAX >> 1));
        assert!(region_layout::decode_region_protections(
            coordinator.region.bytes(),
            &coordinator.assignment
        )
        .unwrap()
        .is_empty());
    }

    #[test]
    fn reservations_publish_and_rollback_in_dense_slots() {
        let mut coordinator = coordinator();
        let first = EntryToken {
            identity: Key::new("ns", "first"),
            allocation_id: 1,
            generation: 1,
            reader_id: 0,
        };
        let second = EntryToken {
            identity: Key::new("ns", "key"),
            allocation_id: 7,
            generation: 2,
            reader_id: 0,
        };
        coordinator.reserve(0, &first, 0, 1, 1).unwrap();
        coordinator.reserve(0, &second, 2, 1, 1).unwrap();
        let before = coordinator.region.bytes().to_vec();
        assert_eq!(
            coordinator.reserve(0, &second, 2, 1, 1),
            Err(PublicationError::InvalidUpdate)
        );
        assert_eq!(coordinator.region.bytes(), before);
        coordinator.finish(0, &first, 0, None).unwrap();
        let record = FileRecord {
            allocation_id: 7,
            first_unit: 2,
            unit_count: 1,
            logical_bytes: 1,
            identity: Key::new("ns", "key"),
        };
        let mut wrong_length = record.clone();
        wrong_length.logical_bytes = 2;
        let before = coordinator.region.bytes().to_vec();
        assert_eq!(
            coordinator.finish(0, &second, 2, Some(wrong_length)),
            Err(PublicationError::InvalidUpdate)
        );
        assert_eq!(coordinator.region.bytes(), before);
        coordinator
            .finish(0, &second, 2, Some(record.clone()))
            .unwrap();
        assert_eq!(
            region_layout::decode_region_mappings(
                coordinator.region.bytes(),
                &coordinator.assignment
            ),
            Ok(vec![(0, record)])
        );
        assert!(region_layout::decode_region_protections(
            coordinator.region.bytes(),
            &coordinator.assignment
        )
        .unwrap()
        .is_empty());
        assert_eq!(
            coordinator.reserve(0, &first, 0, 1, 1),
            Err(PublicationError::InvalidUpdate)
        );
        let replacement = EntryToken {
            identity: Key::new("ns", "replacement"),
            allocation_id: 2,
            generation: 3,
            reader_id: 0,
        };
        coordinator.reserve(0, &replacement, 0, 1, 1).unwrap();
        let before = coordinator.region.bytes().to_vec();
        assert_eq!(
            coordinator.finish(0, &first, 0, None),
            Err(PublicationError::InvalidUpdate)
        );
        assert_eq!(coordinator.region.bytes(), before);
        assert_eq!(
            coordinator.reserve(0, &second, 2, 1, 1),
            Err(PublicationError::InvalidUpdate)
        );
        coordinator.finish(0, &replacement, 0, None).unwrap();
    }
}
