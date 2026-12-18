// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Ownership of a shared index mapping. This does not attach an Agent.

use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::ptr::NonNull;

use super::region_layout::REGION_ALIGNMENT;

/// Deterministic publication observation points for recovery tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegionPublicationStage {
    /// The dirty word is ordered before any recoverable bytes are copied.
    Dirty,
    /// The consistent metadata has been release-published clean.
    Clean,
}

/// Synchronous test observer, called on the Agent thread only.
pub type RegionPublicationObserver = std::rc::Rc<dyn Fn(RegionPublicationStage)>;

/// Owns a shared mapping and its file descriptor until it is dropped.
///
/// Only the exclusive G3 owner may access its bytes. Owning this mapping does
/// not itself establish that fence, validate records, or authorize recovery.
pub struct RegionMapping {
    address: NonNull<u8>,
    length: usize,
    _fd: OwnedFd,
    observer: Option<RegionPublicationObserver>,
    validated: Option<(
        super::region_layout::RegionAssignment,
        super::region_layout::RegionLayout,
    )>,
}

impl RegionMapping {
    /// Map a page-aligned range from an owned, size-sealed memfd descriptor.
    ///
    /// The descriptor is consumed on both success and failure. Dropping the
    /// result unmaps the range and closes it. Callers may duplicate the original
    /// descriptor before passing it if they need to retain their own handle.
    ///
    /// # Safety
    /// The caller must hold the exclusive G3 fence for the assignment. No other
    /// mapping or file operation may access these bytes concurrently, and the
    /// backing file must not be otherwise invalidated until this
    /// value is dropped. The fence must remain held for the entire mapping
    /// lifetime; drop this value before releasing it, and create and validate a
    /// new mapping after any subsequent fence acquisition.
    pub unsafe fn map(fd: OwnedFd, offset: u64, length: u64) -> io::Result<Self> {
        if length == 0
            || !offset.is_multiple_of(REGION_ALIGNMENT)
            || !length.is_multiple_of(REGION_ALIGNMENT)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid region alignment or length",
            ));
        }
        let end = offset
            .checked_add(length)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "region range overflow"))?;
        let size = usize::try_from(length).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "region length exceeds address space",
            )
        })?;
        if size > isize::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "region length exceeds slice limit",
            ));
        }
        let file_offset = libc::off_t::try_from(offset).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "region offset exceeds off_t")
        })?;
        // SAFETY: F_GETFD and F_SETFD access only descriptor flags for the owned fd.
        let descriptor_flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) };
        if descriptor_flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: setting FD_CLOEXEC prevents this owned descriptor leaking across exec.
        if unsafe {
            libc::fcntl(
                fd.as_raw_fd(),
                libc::F_SETFD,
                descriptor_flags | libc::FD_CLOEXEC,
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fcntl reads seals from the open descriptor without modifying memory.
        let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0
            || seals & (libc::F_SEAL_SHRINK | libc::F_SEAL_GROW)
                != (libc::F_SEAL_SHRINK | libc::F_SEAL_GROW)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "region file must be sealed against resizing",
            ));
        }
        // SAFETY: fstat initializes the supplied stat structure on success and
        // fd is owned and valid for the duration of this call.
        let mut stat = unsafe { std::mem::zeroed::<libc::stat>() };
        // SAFETY: stat points to writable storage and fd remains open.
        if unsafe { libc::fstat(fd.as_raw_fd(), &mut stat) } != 0 {
            return Err(io::Error::last_os_error());
        }
        if (stat.st_mode & libc::S_IFMT) != libc::S_IFREG
            || stat.st_size < 0
            || end > stat.st_size as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "region exceeds regular file",
            ));
        }
        // SAFETY: the range and offset were checked; the caller guarantees the
        // required exclusive access and backing-file lifetime.
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                file_offset,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(address) = NonNull::new(address.cast::<u8>()) else {
            // SAFETY: null was returned as a valid mapping address, with this length.
            unsafe {
                libc::munmap(address, size);
            }
            return Err(io::Error::other("mmap returned null"));
        };
        Ok(Self {
            address,
            length: size,
            _fd: fd,
            observer: None,
            validated: None,
        })
    }

    /// Borrow bytes while the exclusive fence remains held.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: map's caller guarantees backing lifetime and exclusive access;
        // the borrow cannot outlive self and the mapping covers length bytes.
        unsafe { std::slice::from_raw_parts(self.address.as_ptr(), self.length) }
    }

    /// Borrow live metadata on the owning Agent thread, excluding the atomic publication word.
    pub(super) fn live_bytes(&self, range: std::ops::Range<usize>) -> &[u8] {
        assert!(range.start <= range.end && range.end <= self.length);
        assert!(range.end <= 16 || range.start >= 24);
        // SAFETY: the sealed mapping covers the range and outlives this borrow.
        // The exclusive fence prevents another process from writing these bytes.
        // The atomic publication word is excluded from the slice.
        unsafe { std::slice::from_raw_parts(self.address.as_ptr().add(range.start), range.len()) }
    }

    /// Mutably borrow bytes while the exclusive fence remains held.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        self.validated = None;
        // SAFETY: map's caller guarantees backing lifetime and exclusive access;
        // the unique borrow cannot outlive self and covers the mapped range.
        unsafe { std::slice::from_raw_parts_mut(self.address.as_ptr(), self.length) }
    }
}

impl Drop for RegionMapping {
    fn drop(&mut self) {
        // SAFETY: address and length are exactly those returned by mmap and the
        // mapping is owned exclusively by self until this drop.
        unsafe {
            libc::munmap(self.address.as_ptr().cast(), self.length);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::FromRawFd;

    fn region_file() -> OwnedFd {
        // SAFETY: the name is NUL terminated and flags are valid for memfd_create.
        let raw = unsafe {
            libc::memfd_create(
                c"g3-region".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(raw >= 0);
        // SAFETY: raw is a newly created, uniquely owned file descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: fd is open and the requested length is representable.
        assert_eq!(unsafe { libc::ftruncate(fd.as_raw_fd(), 65536) }, 0);
        fd
    }

    fn sealed_file() -> OwnedFd {
        let fd = region_file();
        // SAFETY: the argument is a valid set of memfd seals.
        let result = unsafe {
            libc::fcntl(
                fd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            )
        };
        assert_eq!(result, 0);
        fd
    }

    fn descriptor_identity(fd: i32) -> Option<(libc::dev_t, libc::ino_t)> {
        // SAFETY: zero is a valid initial byte pattern for stat before fstat fills it.
        let mut stat = unsafe { std::mem::zeroed::<libc::stat>() };
        // SAFETY: stat is writable and fstat does not retain the pointer.
        (unsafe { libc::fstat(fd, &mut stat) } == 0).then_some((stat.st_dev, stat.st_ino))
    }

    #[test]
    fn owned_mapping_rejects_bad_ranges() {
        let fd = sealed_file();
        let invalid = fd.try_clone().unwrap();
        let invalid_raw = invalid.as_raw_fd();
        let original_identity = descriptor_identity(invalid_raw);
        // SAFETY: the test controls the backing file throughout the invalid mapping attempt.
        assert!(unsafe { RegionMapping::map(invalid, 65536, 8192) }.is_err());
        assert_ne!(descriptor_identity(invalid_raw), original_identity);

        for (offset, length) in [(1, 8192), (0, 8191), (0, 0), (u64::MAX - 4095, 4096)] {
            let invalid = fd.try_clone().unwrap();
            // SAFETY: this process has sole access, and all ranges are invalid.
            let error = unsafe { RegionMapping::map(invalid, offset, length) }
                .err()
                .expect("invalid descriptor range was accepted");
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        }

        // SAFETY: the test controls the unsealed backing file throughout this attempt.
        let error = unsafe { RegionMapping::map(region_file(), 0, 8192) }
            .err()
            .expect("unsealed descriptor was accepted");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        // SAFETY: this test holds the sole access to the file until the mapping is dropped.
        let mut mapped = unsafe { RegionMapping::map(fd, 0, 8192) }.unwrap();
        mapped.bytes_mut()[4096] = 42;
        assert_eq!(mapped.bytes()[4096], 42);
        let raw = mapped._fd.as_raw_fd();
        let original_identity = descriptor_identity(raw);
        drop(mapped);
        assert_ne!(descriptor_identity(raw), original_identity);
    }

    #[test]
    fn initialization_and_typed_publication() {
        use crate::g3::format::FileRecord;
        use crate::g3::region_layout::{self, RegionAssignment, RegionDevice, REGION_STATE_OFFSET};
        use crate::g3::types::Key;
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
        // SAFETY: the test has exclusive access and the memfd is new and zero-filled.
        let mut mapped = unsafe { RegionMapping::map(sealed_file(), 0, 32768) }.unwrap();
        // SAFETY: the fixture models a newly provisioned empty device and region.
        unsafe { mapped.initialize_empty(&assignment) }.unwrap();
        assert_eq!(mapped.clean_generation(), Some(1));
        let record = FileRecord {
            allocation_id: 1,
            first_unit: 0,
            unit_count: 1,
            logical_bytes: 1,
            identity: Key::new("ns", "key"),
        };
        let slot = region_layout::encode_mapping_slot(&assignment, 0, &record).unwrap();
        let state = region_layout::encode_region_state(1, 0, 2).unwrap();
        let layout = region_layout::RegionLayout::for_data_units(&[22]).unwrap();
        let updates = [
            SlotUpdate {
                offset: layout.mappings_offset as usize,
                bytes: &slot,
            },
            SlotUpdate {
                offset: REGION_STATE_OFFSET,
                bytes: &state,
            },
        ];
        assert_eq!(mapped.publish_updates(&assignment, &updates), Ok(2));
        assert_eq!(mapped.clean_generation(), Some(2));
        assert_eq!(
            region_layout::decode_region_mappings(mapped.bytes(), &assignment),
            Ok(vec![(0, record.clone())])
        );
        let before = mapped.bytes().to_vec();
        let duplicate = [
            SlotUpdate {
                offset: REGION_STATE_OFFSET,
                bytes: &state,
            },
            SlotUpdate {
                offset: REGION_STATE_OFFSET,
                bytes: &state,
            },
        ];
        assert_eq!(
            mapped.publish_updates(&assignment, &duplicate),
            Err(PublicationError::InvalidUpdate)
        );
        assert_eq!(mapped.bytes(), before);
        let over_capacity =
            region_layout::encode_region_state(layout.mapping_capacity + 1, 0, 3).unwrap();
        let update = SlotUpdate {
            offset: REGION_STATE_OFFSET,
            bytes: &over_capacity,
        };
        assert_eq!(
            mapped.publish_updates(&assignment, &[update]),
            Err(PublicationError::InvalidUpdate)
        );
        assert_eq!(mapped.bytes(), before);
        let last_generation = u64::MAX >> 1;
        let last_state = region_layout::encode_region_state(1, 0, last_generation).unwrap();
        mapped.bytes_mut()[16..24].copy_from_slice(&(last_generation << 1).to_le_bytes());
        mapped.bytes_mut()[REGION_STATE_OFFSET..REGION_STATE_OFFSET + last_state.len()]
            .copy_from_slice(&last_state);
        assert_eq!(
            region_layout::decode_region_mappings(mapped.bytes(), &assignment),
            Ok(vec![(0, record)])
        );
        let before_exhaustion = mapped.bytes().to_vec();
        let update = SlotUpdate {
            offset: REGION_STATE_OFFSET,
            bytes: &last_state,
        };
        assert_eq!(
            mapped.publish_updates(&assignment, &[update]),
            Err(PublicationError::GenerationExhausted)
        );
        assert_eq!(mapped.bytes(), before_exhaustion);
    }

    fn relocation_fixture() -> (
        crate::g3::region_layout::RegionAssignment,
        Vec<(usize, crate::g3::format::FileRecord)>,
        Vec<crate::g3::region_layout::RegionProtection>,
    ) {
        use crate::g3::format::FileRecord;
        use crate::g3::region_layout::{
            RegionAssignment, RegionDevice, RegionProtection, RegionProtectionKind,
        };
        use crate::g3::types::Key;
        let device = RegionDevice {
            identity: [1; 32],
            incarnation: [2; 16],
            capacity_bytes: 23 * 1024 * 1024,
            unit_bytes: 1024 * 1024,
            min_object_bytes: 1,
            max_key_bytes: 256,
            data_units: 22,
            data_offset: 1024 * 1024,
            snapshot_region_bytes: 20480,
        };
        let mut other = device.clone();
        other.identity = [4; 32];
        other.incarnation = [5; 16];
        let assignment = RegionAssignment {
            group: b"g".to_vec(),
            namespace: b"ns".to_vec(),
            compatibility_digest: [3; 32],
            devices: vec![device, other],
        };
        let record = FileRecord {
            allocation_id: 7,
            first_unit: 2,
            unit_count: 1,
            logical_bytes: 16,
            identity: Key::new("ns", "key"),
        };
        let mut second = record.clone();
        second.identity = Key::new("ns", "second");
        let protection = RegionProtection {
            device_ordinal: 1,
            first_unit: 5,
            unit_count: 1,
            cutoff: 3,
            kind: RegionProtectionKind::Retired,
            authority_mask: 3,
        };
        (assignment, vec![(0, record), (1, second)], vec![protection])
    }

    #[test]
    fn relocation_child() {
        use crate::g3::region_layout::{self, RegionLayout};
        use std::os::fd::FromRawFd;
        let Ok(raw) = std::env::var("G3_TEST_REGION_FD") else {
            return;
        };
        let raw: i32 = raw.parse().unwrap();
        let parent_address: usize = std::env::var("G3_TEST_PARENT_ADDRESS")
            .unwrap()
            .parse()
            .unwrap();
        let (assignment, records, protections) = relocation_fixture();
        let length = RegionLayout::for_data_units(&[22, 22])
            .unwrap()
            .region_bytes;
        // SAFETY: the parent deliberately passed this uniquely owned descriptor through exec.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        let second = fd.try_clone().unwrap();
        // SAFETY: the parent has retired its mapping; this child has exclusive access.
        let first = unsafe { RegionMapping::map(fd, 0, length) }.unwrap();
        // SAFETY: the second mapping is not accessed concurrently with the first.
        let second = unsafe { RegionMapping::map(second, 0, length) }.unwrap();
        assert!(
            first.address.as_ptr() as usize != parent_address
                || second.address.as_ptr() as usize != parent_address
        );
        for mapped in [&first, &second] {
            assert_eq!(mapped.clean_generation(), Some(2));
            assert_eq!(
                region_layout::decode_region_mappings(mapped.bytes(), &assignment),
                Ok(records.clone())
            );
            assert_eq!(
                region_layout::decode_region_protections(mapped.bytes(), &assignment),
                Ok(protections.clone())
            );
        }
    }

    #[test]
    fn independent_process_relocates_mapping() {
        use crate::g3::region_layout::{
            self, RegionLayout, REGION_MAPPING_BYTES, REGION_STATE_OFFSET,
        };
        let (assignment, records, protections) = relocation_fixture();
        let layout = RegionLayout::for_data_units(&[22, 22]).unwrap();
        let fd = sealed_file();
        // SAFETY: F_DUPFD returns a new descriptor without CLOEXEC for this test subprocess.
        let inherited = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD, 3) };
        assert!(inherited >= 0);
        // SAFETY: inherited is the newly created unique descriptor.
        let inherited = unsafe { OwnedFd::from_raw_fd(inherited) };
        // SAFETY: no other process accesses the file while this mapping is live.
        let mut mapped = unsafe { RegionMapping::map(fd, 0, layout.region_bytes) }.unwrap();
        // SAFETY: the test models newly provisioned empty media and a new zeroed memfd.
        unsafe { mapped.initialize_empty(&assignment) }.unwrap();
        let first =
            region_layout::encode_mapping_slot(&assignment, records[0].0, &records[0].1).unwrap();
        let second =
            region_layout::encode_mapping_slot(&assignment, records[1].0, &records[1].1).unwrap();
        let protection =
            region_layout::encode_protection_slot(&assignment, &protections[0]).unwrap();
        let state = region_layout::encode_region_state(2, 1, 2).unwrap();
        let updates = [
            SlotUpdate {
                offset: layout.mappings_offset as usize,
                bytes: &first,
            },
            SlotUpdate {
                offset: (layout.mappings_offset + REGION_MAPPING_BYTES) as usize,
                bytes: &second,
            },
            SlotUpdate {
                offset: layout.protections_offset as usize,
                bytes: &protection,
            },
            SlotUpdate {
                offset: REGION_STATE_OFFSET,
                bytes: &state,
            },
        ];
        assert_eq!(mapped.publish_updates(&assignment, &updates), Ok(2));
        let parent_address = mapped.address.as_ptr() as usize;
        drop(mapped);
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "g3::region_mapping::tests::relocation_child",
                "--nocapture",
            ])
            .env("G3_TEST_REGION_FD", inherited.as_raw_fd().to_string())
            .env("G3_TEST_PARENT_ADDRESS", parent_address.to_string())
            .output()
            .unwrap();
        drop(inherited);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }

    #[test]
    fn dirty_publication_child() {
        let Ok(raw) = std::env::var("G3_TEST_DIRTY_FD") else {
            return;
        };
        let raw: i32 = raw.parse().unwrap();
        let (assignment, _, _) = relocation_fixture();
        let length = crate::g3::region_layout::RegionLayout::for_data_units(&[22, 22])
            .unwrap()
            .region_bytes;
        // SAFETY: the parent transfers exclusive access and this inherited descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: the parent has retired its own mapping before this child runs.
        let mut mapped = unsafe { RegionMapping::map(fd, 0, length) }.unwrap();
        mapped.set_publication_observer_for_test(Some(std::rc::Rc::new(|stage| {
            if stage == RegionPublicationStage::Dirty {
                std::process::exit(0);
            }
        })));
        let state = crate::g3::region_layout::encode_region_state(0, 0, 2).unwrap();
        let update = SlotUpdate {
            offset: crate::g3::region_layout::REGION_STATE_OFFSET,
            bytes: &state,
        };
        let _ = mapped.publish_updates(&assignment, &[update]);
        panic!("dirty pause was not reached");
    }

    #[test]
    fn interrupted_publication_is_observed_dirty() {
        let (assignment, _, _) = relocation_fixture();
        let length = crate::g3::region_layout::RegionLayout::for_data_units(&[22, 22])
            .unwrap()
            .region_bytes;
        let fd = sealed_file();
        let reopen = fd.try_clone().unwrap();
        // SAFETY: F_DUPFD returns a new descriptor without CLOEXEC for this test subprocess.
        let inherited = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD, 3) };
        assert!(inherited >= 0);
        // SAFETY: inherited is a newly created unique descriptor.
        let inherited = unsafe { OwnedFd::from_raw_fd(inherited) };
        // SAFETY: this process has exclusive access to the new sealed memfd.
        let mut mapped = unsafe { RegionMapping::map(fd, 0, length) }.unwrap();
        // SAFETY: the fixture models newly provisioned empty media and region.
        unsafe { mapped.initialize_empty(&assignment) }.unwrap();
        drop(mapped);
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "g3::region_mapping::tests::dirty_publication_child",
                "--nocapture",
            ])
            .env("G3_TEST_DIRTY_FD", inherited.as_raw_fd().to_string())
            .output()
            .unwrap();
        drop(inherited);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        // SAFETY: the child has exited and ownership has returned to this process.
        let mapped = unsafe { RegionMapping::map(reopen, 0, length) }.unwrap();
        assert_eq!(mapped.clean_generation(), None);
    }

    #[test]
    fn publication_preflights_capacity_and_generation() {
        // SAFETY: the test has exclusive access to the sealed file and mapping.
        let mut mapped = unsafe { RegionMapping::map(sealed_file(), 0, 8192) }.unwrap();
        let payload = [3u8; 4];
        let update = SlotUpdate {
            offset: 4096,
            bytes: &payload,
        };
        assert_eq!(mapped.publish_raw_updates(4096, 8192, &[update]), Ok(1));
        assert_eq!(mapped.clean_generation(), Some(1));
        let before = mapped.bytes().to_vec();
        let invalid = SlotUpdate {
            offset: 8191,
            bytes: &payload,
        };
        assert_eq!(
            mapped.publish_raw_updates(4096, 8192, &[invalid]),
            Err(PublicationError::InvalidUpdate)
        );
        assert_eq!(mapped.bytes(), before);
        mapped.bytes_mut()[16..24].copy_from_slice(&(u64::MAX - 1).to_le_bytes());
        let before = mapped.bytes().to_vec();
        let update = SlotUpdate {
            offset: 4096,
            bytes: &payload,
        };
        assert_eq!(
            mapped.publish_raw_updates(4096, 8192, &[update]),
            Err(PublicationError::GenerationExhausted)
        );
        assert_eq!(mapped.bytes(), before);
    }
}

/// One replacement of a fixed-size slot in a published region section.
pub struct SlotUpdate<'a> {
    /// Byte offset from the start of the mapping.
    pub offset: usize,
    /// Complete replacement slot bytes.
    pub bytes: &'a [u8],
}

/// A rejected group publication leaves the current bytes unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublicationError {
    /// The group was left dirty by an interrupted writer.
    Dirty,
    /// The finite clean generation space has been exhausted.
    GenerationExhausted,
    /// An update is empty, overlaps another update, or lies outside its section.
    InvalidUpdate,
}

impl RegionMapping {
    fn commit_word(&self) -> &std::sync::atomic::AtomicU64 {
        // SAFETY: mmap is page-aligned and the word at offset 16 is aligned and
        // contains only valid AtomicU64 bit patterns. The mapping outlives the
        // reference. The exclusive fence prevents other ordinary byte accesses.
        unsafe {
            &*self
                .address
                .as_ptr()
                .add(16)
                .cast::<std::sync::atomic::AtomicU64>()
        }
    }

    /// Permanently mark this image unavailable after an unexpected group failure.
    /// The exclusive fence must remain held until the owner has closed.
    pub fn poison(&mut self) {
        self.poison_live();
        self.validated = None;
    }

    pub(super) fn poison_live(&self) {
        let current = u64::from_le(
            self.commit_word()
                .load(std::sync::atomic::Ordering::Acquire),
        );
        self.commit_word()
            .store((current | 1).to_le(), std::sync::atomic::Ordering::SeqCst);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// Install a synchronous publication observer for deterministic recovery tests.
    /// A callback may pause or terminate the test process; it must not mutate the
    /// mapping, reenter LocalG3, unwind, or issue SSD I/O. Normal Agents leave
    /// the observer unset.
    #[doc(hidden)] // integration test support
    pub fn set_publication_observer_for_test(
        &mut self,
        observer: Option<RegionPublicationObserver>,
    ) {
        self.observer = observer;
    }

    pub(super) fn take_publication_observer(&mut self) -> Option<RegionPublicationObserver> {
        self.observer.take()
    }

    pub(super) fn publish_live_generation(&mut self, generation: u64) {
        self.commit_word().store(
            (generation << 1).to_le(),
            std::sync::atomic::Ordering::Release,
        );
    }

    fn observe(&self, stage: RegionPublicationStage) {
        if let Some(observer) = &self.observer {
            observer(stage);
        }
    }

    /// Acquire a clean generation, or return `None` when a writer left it dirty.
    pub fn clean_generation(&self) -> Option<u64> {
        let word = u64::from_le(
            self.commit_word()
                .load(std::sync::atomic::Ordering::Acquire),
        );
        (word & 1 == 0).then_some(word >> 1)
    }

    /// Whether the first initialization was interrupted before any clean generation.
    pub(crate) fn initial_dirty(&self) -> bool {
        u64::from_le(
            self.commit_word()
                .load(std::sync::atomic::Ordering::Acquire),
        ) == 1
    }

    /// Initialize a fresh, empty region with generation one.
    ///
    /// # Safety
    /// The caller must have proven that this is a newly allocated zero-filled
    /// region and that the fenced, validated disk assignment is empty. A region
    /// with any existing recoverable disk mapping or protection must not use this
    /// operation. No process may access the region concurrently.
    pub unsafe fn initialize_empty(
        &mut self,
        assignment: &super::region_layout::RegionAssignment,
    ) -> Result<(), PublicationError> {
        use super::region_layout::{self, REGION_STATE_BYTES, REGION_STATE_OFFSET};
        let mut header = region_layout::encode_region_header(assignment)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        let units = assignment
            .devices
            .iter()
            .map(|d| d.data_units)
            .collect::<Vec<_>>();
        let layout = region_layout::RegionLayout::for_data_units(&units)
            .ok_or(PublicationError::InvalidUpdate)?;
        if u64::try_from(self.length).map_err(|_| PublicationError::InvalidUpdate)?
            < layout.region_bytes
            || self.bytes()[..header.len()].iter().any(|&b| b != 0)
        {
            return Err(PublicationError::InvalidUpdate);
        }
        let state = region_layout::encode_region_state(0, 0, 1)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        header[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
            .copy_from_slice(&state);
        if self
            .commit_word()
            .compare_exchange(
                0,
                1u64.to_le(),
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_err()
        {
            return Err(PublicationError::Dirty);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.observe(RegionPublicationStage::Dirty);
        // SAFETY: header length is validated against the mapping; the two
        // ranges explicitly exclude the atomic commit word at 16..24. The
        // caller guarantees exclusive access and a fresh backing region.
        unsafe {
            std::ptr::copy_nonoverlapping(header.as_ptr(), self.address.as_ptr(), 16);
            std::ptr::copy_nonoverlapping(
                header.as_ptr().add(24),
                self.address.as_ptr().add(24),
                header.len() - 24,
            );
        }
        self.commit_word()
            .store(2u64.to_le(), std::sync::atomic::Ordering::Release);
        self.observe(RegionPublicationStage::Clean);
        self.validated = Some((assignment.clone(), layout));
        Ok(())
    }

    /// Replace an unusable image with a validated authoritative disk view.
    ///
    /// # Safety
    /// The caller holds the exclusive assignment fence, has validated every disk
    /// identity and selected snapshot, and has retired prior disk authorities.
    /// No previous owner or reader may still access this mapping or payload I/O.
    pub(crate) unsafe fn initialize_recovered(
        &mut self,
        assignment: &super::region_layout::RegionAssignment,
        records: &[(usize, super::format::FileRecord)],
    ) -> Result<(), PublicationError> {
        use super::region_layout::{
            self, REGION_MAPPING_BYTES, REGION_STATE_BYTES, REGION_STATE_OFFSET,
        };
        let mut header = region_layout::encode_region_header(assignment)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        let units: Vec<_> = assignment
            .devices
            .iter()
            .map(|device| device.data_units)
            .collect();
        let layout = region_layout::RegionLayout::for_data_units(&units)
            .ok_or(PublicationError::InvalidUpdate)?;
        if self.length < layout.region_bytes as usize
            || records.len() as u64 > layout.mapping_capacity
        {
            return Err(PublicationError::InvalidUpdate);
        }
        let slots: Vec<_> = records
            .iter()
            .map(|(device, record)| {
                region_layout::encode_mapping_slot(assignment, *device, record)
                    .map_err(|_| PublicationError::InvalidUpdate)
            })
            .collect::<Result<_, _>>()?;
        let state = region_layout::encode_region_state(records.len() as u64, 0, 1)
            .map_err(|_| PublicationError::InvalidUpdate)?;
        header[REGION_STATE_OFFSET..REGION_STATE_OFFSET + REGION_STATE_BYTES]
            .copy_from_slice(&state);
        self.poison();
        self.observe(RegionPublicationStage::Dirty);
        // SAFETY: descriptor-derived layout and every encoded slot were validated before
        // poisoning; the exclusive fence prevents concurrent access. The atomic word is excluded.
        unsafe {
            std::ptr::copy_nonoverlapping(header.as_ptr(), self.address.as_ptr(), 16);
            std::ptr::copy_nonoverlapping(
                header.as_ptr().add(24),
                self.address.as_ptr().add(24),
                header.len() - 24,
            );
            for (index, slot) in slots.iter().enumerate() {
                let offset =
                    layout.mappings_offset as usize + index * REGION_MAPPING_BYTES as usize;
                std::ptr::copy_nonoverlapping(
                    slot.as_ptr(),
                    self.address.as_ptr().add(offset),
                    slot.len(),
                );
            }
        }
        self.commit_word()
            .store(2u64.to_le(), std::sync::atomic::Ordering::Release);
        self.observe(RegionPublicationStage::Clean);
        self.validated = Some((assignment.clone(), layout));
        Ok(())
    }

    /// Publish complete slot updates and group state using descriptor-derived bounds.
    ///
    /// Callers must prevalidate the logical records, protection state and whole
    /// operation capacity before calling. A nonempty transaction includes exactly
    /// one group-state update with the next generation. Generation zero denotes
    /// initialization and is never a recoverable attached image.
    pub fn publish_updates(
        &mut self,
        assignment: &super::region_layout::RegionAssignment,
        updates: &[SlotUpdate<'_>],
    ) -> Result<u64, PublicationError> {
        use super::region_layout::{
            self, REGION_MAPPING_BYTES, REGION_PROTECTION_BYTES, REGION_STATE_BYTES,
            REGION_STATE_OFFSET,
        };
        let current = self.clean_generation().ok_or(PublicationError::Dirty)?;
        let layout = match &self.validated {
            Some((cached, layout)) if cached == assignment => *layout,
            _ => {
                let layout = region_layout::validate_region_header(self.bytes(), assignment)
                    .map_err(|_| PublicationError::InvalidUpdate)?;
                self.validated = Some((assignment.clone(), layout));
                layout
            }
        };
        if updates.is_empty() {
            return Ok(current);
        }
        let next = current
            .checked_add(1)
            .filter(|&n| n <= u64::MAX >> 1)
            .ok_or(PublicationError::GenerationExhausted)?;
        let mut states = 0;
        for update in updates {
            let offset =
                u64::try_from(update.offset).map_err(|_| PublicationError::InvalidUpdate)?;
            let len =
                u64::try_from(update.bytes.len()).map_err(|_| PublicationError::InvalidUpdate)?;
            let end = offset
                .checked_add(len)
                .ok_or(PublicationError::InvalidUpdate)?;
            let mapping = offset >= layout.mappings_offset
                && end <= layout.protections_offset
                && len == REGION_MAPPING_BYTES
                && (offset - layout.mappings_offset).is_multiple_of(REGION_MAPPING_BYTES)
                && (offset - layout.mappings_offset) / REGION_MAPPING_BYTES
                    < layout.mapping_capacity;
            let protection = offset >= layout.protections_offset
                && end <= layout.region_bytes
                && len == REGION_PROTECTION_BYTES
                && (offset - layout.protections_offset).is_multiple_of(REGION_PROTECTION_BYTES)
                && (offset - layout.protections_offset) / REGION_PROTECTION_BYTES
                    < layout.protection_capacity;
            if update.offset == REGION_STATE_OFFSET && update.bytes.len() == REGION_STATE_BYTES {
                states += 1;
                let mut header = vec![0; REGION_STATE_OFFSET + REGION_STATE_BYTES];
                header[16..24].copy_from_slice(&(next << 1).to_le_bytes());
                header[REGION_STATE_OFFSET..].copy_from_slice(update.bytes);
                let (mappings, protections, _) = region_layout::decode_region_state(&header)
                    .map_err(|_| PublicationError::InvalidUpdate)?;
                if mappings > layout.mapping_capacity || protections > layout.protection_capacity {
                    return Err(PublicationError::InvalidUpdate);
                }
            } else if !mapping && !protection {
                return Err(PublicationError::InvalidUpdate);
            }
        }
        if states != 1 {
            return Err(PublicationError::InvalidUpdate);
        }
        self.publish_raw_updates(REGION_STATE_OFFSET, self.length, updates)
    }

    /// Publish prevalidated, nonoverlapping replacements in one group commit.
    ///
    /// This low-level primitive validates ranges and generation capacity only;
    /// callers must validate the descriptor, record uniqueness, allocation and
    /// protection state, and reserve capacity for the complete logical operation
    /// before invoking it. It does not enable recovery or authorize extent reuse.
    /// All updates must lie in `[section_start, section_end)` after the immutable
    /// directory. No user code or disk I/O runs inside the dirty window.
    fn publish_raw_updates(
        &mut self,
        section_start: usize,
        section_end: usize,
        updates: &[SlotUpdate<'_>],
    ) -> Result<u64, PublicationError> {
        if section_start < super::region_layout::REGION_STATE_OFFSET
            || section_start > section_end
            || section_end > self.length
        {
            return Err(PublicationError::InvalidUpdate);
        }
        let mut ranges = Vec::with_capacity(updates.len());
        for update in updates {
            let end = update
                .offset
                .checked_add(update.bytes.len())
                .ok_or(PublicationError::InvalidUpdate)?;
            if update.bytes.is_empty() || update.offset < section_start || end > section_end {
                return Err(PublicationError::InvalidUpdate);
            }
            ranges.push((update.offset, end));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(PublicationError::InvalidUpdate);
        }
        let current = u64::from_le(
            self.commit_word()
                .load(std::sync::atomic::Ordering::Acquire),
        );
        if current & 1 != 0 {
            return Err(PublicationError::Dirty);
        }
        let generation = current >> 1;
        if updates.is_empty() {
            return Ok(generation);
        }
        let next = generation
            .checked_add(1)
            .filter(|&n| n <= u64::MAX >> 1)
            .ok_or(PublicationError::GenerationExhausted)?;
        // A sequentially consistent store and fence order dirty publication
        // before all following recoverable writes on x86-64 and AArch64.
        self.commit_word()
            .store((current | 1).to_le(), std::sync::atomic::Ordering::SeqCst);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.observe(RegionPublicationStage::Dirty);
        for update in updates {
            // SAFETY: each validated range lies in the mapping and does not
            // include the commit word. The exclusive fence excludes aliases.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    update.bytes.as_ptr(),
                    self.address.as_ptr().add(update.offset),
                    update.bytes.len(),
                );
            }
        }
        self.commit_word()
            .store((next << 1).to_le(), std::sync::atomic::Ordering::Release);
        self.observe(RegionPublicationStage::Clean);
        Ok(next)
    }
}
