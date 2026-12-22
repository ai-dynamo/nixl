// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::os::fd::{AsFd, AsRawFd, OwnedFd};

use nixl_store_ipc::{MemfdError, PageSize, REQUIRED_SEALS, SealedMemfd, SharedMapping};
use rustix::fs::{MemfdFlags, SealFlags};
use rustix::io::Errno;

const LENGTH: u64 = 8192;

/// A memfd of `length` bytes carrying exactly `seals`, as a peer could send.
fn memfd(length: u64, seals: SealFlags) -> OwnedFd {
    let fd =
        rustix::fs::memfd_create(c"test", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING).unwrap();
    rustix::fs::ftruncate(&fd, length).unwrap();
    rustix::fs::fcntl_add_seals(&fd, seals).unwrap();
    fd
}

#[test]
fn a_created_memfd_is_sealed_at_its_length() {
    let sealed = SealedMemfd::create(c"test", LENGTH).unwrap();

    assert_eq!(sealed.length(), LENGTH);
    assert_eq!(rustix::fs::fstat(&sealed).unwrap().st_size, LENGTH as i64);
    assert!(
        rustix::fs::fcntl_get_seals(&sealed)
            .unwrap()
            .contains(REQUIRED_SEALS)
    );
    assert_eq!(rustix::fs::ftruncate(&sealed, 2 * LENGTH), Err(Errno::PERM));
    assert_eq!(rustix::fs::ftruncate(&sealed, LENGTH / 2), Err(Errno::PERM));
}

#[test]
fn a_zero_length_memfd_is_rejected() {
    assert!(matches!(
        SealedMemfd::create(c"test", 0),
        Err(MemfdError::ZeroLength)
    ));
    assert!(matches!(
        SealedMemfd::from_received(memfd(LENGTH, REQUIRED_SEALS), 0),
        Err(MemfdError::ZeroLength)
    ));
}

#[test]
fn a_received_memfd_without_each_required_seal_is_rejected() {
    for missing in [SealFlags::SHRINK, SealFlags::GROW, SealFlags::SEAL] {
        let fd = memfd(LENGTH, REQUIRED_SEALS.difference(missing));
        assert!(
            matches!(
                SealedMemfd::from_received(fd, LENGTH),
                Err(MemfdError::NotSealed(_))
            ),
            "accepted a memfd without {missing:?}"
        );
    }
}

#[test]
fn a_received_memfd_of_another_size_is_rejected() {
    for announced in [LENGTH - 1, LENGTH + 1] {
        assert!(matches!(
            SealedMemfd::from_received(memfd(LENGTH, REQUIRED_SEALS), announced),
            Err(MemfdError::LengthMismatch { expected, actual })
                if expected == announced && actual == LENGTH
        ));
    }
}

#[test]
fn a_received_memfd_maps_the_bytes_the_creator_wrote() {
    let created = SealedMemfd::create(c"test", LENGTH).unwrap();
    let writer = created.map().unwrap();
    // SAFETY: the mapping is LENGTH bytes long and only this test accesses it.
    unsafe { writer.as_ptr().add(LENGTH as usize - 1).write(0xA5) };

    let fd = rustix::io::dup(&created).unwrap();
    let received = SealedMemfd::from_received(fd, LENGTH).unwrap();
    let reader = received.map().unwrap();

    assert_eq!(reader.len() as u64, LENGTH);
    assert_ne!(reader.as_ptr(), writer.as_ptr());
    assert_eq!(
        // SAFETY: as above.
        unsafe { reader.as_ptr().add(LENGTH as usize - 1).read() },
        0xA5
    );
}

#[test]
fn a_mapping_outlives_its_memfd() {
    let sealed = SealedMemfd::create(c"test", LENGTH).unwrap();
    let mapping = sealed.map().unwrap();
    drop(sealed);

    // SAFETY: the mapping is LENGTH bytes long and only this test accesses it.
    unsafe {
        mapping.as_ptr().write(7);
        assert_eq!(mapping.as_ptr().read(), 7);
    }
}

const HUGE_LENGTH: u64 = 2 << 20;

#[test]
fn a_huge_page_memfd_of_unaligned_length_is_rejected() {
    for length in [HUGE_LENGTH / 2, HUGE_LENGTH + 4096] {
        assert!(matches!(
            SealedMemfd::create_with_page_size(c"test", length, PageSize::Huge2MiB),
            Err(MemfdError::UnalignedLength { length: rejected, page_size: HUGE_LENGTH })
                if rejected == length
        ));
    }
}

/// Creating a huge page memfd reserves no pages, so this needs only a kernel
/// with hugetlbfs. Mapping it needs reserved 2 MiB pages, which most CI hosts
/// lack; the mapping is checked only where the pool has them.
#[test]
fn a_huge_page_memfd_is_sealed_at_its_length_and_maps_where_pages_are_reserved() {
    let sealed = match SealedMemfd::create_with_page_size(c"test", HUGE_LENGTH, PageSize::Huge2MiB)
    {
        Ok(sealed) => sealed,
        Err(MemfdError::Io(errno)) => {
            eprintln!("skipped: kernel cannot create a hugetlb memfd ({errno})");
            return;
        }
        Err(error) => panic!("{error}"),
    };

    assert_eq!(
        rustix::fs::fstat(&sealed).unwrap().st_size,
        HUGE_LENGTH as i64
    );
    assert!(
        rustix::fs::fcntl_get_seals(&sealed)
            .unwrap()
            .contains(REQUIRED_SEALS)
    );
    assert_eq!(
        rustix::fs::fstat(&sealed).unwrap().st_blksize as u64,
        HUGE_LENGTH
    );

    match sealed.map() {
        Ok(mapping) => assert_eq!(mapping.len() as u64, HUGE_LENGTH),
        Err(MemfdError::Io(Errno::NOMEM)) => {
            eprintln!("skipped mapping: no 2 MiB huge pages are reserved");
        }
        Err(error) => panic!("{error}"),
    }
}

/// The `VmFlags` of the mapping that holds `address`, from `/proc/self/smaps`.
fn vm_flags(address: usize) -> Vec<String> {
    let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let mut inside = false;
    for line in smaps.lines() {
        if let Some((start, end)) = line
            .split_whitespace()
            .next()
            .and_then(|s| s.split_once('-'))
            && let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start, 16),
                usize::from_str_radix(end, 16),
            )
        {
            inside = start <= address && address < end;
        }
        if inside && let Some(flags) = line.strip_prefix("VmFlags:") {
            return flags.split_whitespace().map(str::to_owned).collect();
        }
    }
    panic!("no mapping holds {address:#x}");
}

/// A created and a received mapping of one memfd.
fn created_and_received(name: &std::ffi::CStr) -> [SharedMapping; 2] {
    let created = SealedMemfd::create(name, LENGTH).unwrap();
    let received = SealedMemfd::from_received(rustix::io::dup(&created).unwrap(), LENGTH).unwrap();
    [created.map().unwrap(), received.map().unwrap()]
}

#[test]
fn created_and_received_mappings_are_excluded_from_fork() {
    for map in created_and_received(c"dontfork") {
        assert!(
            vm_flags(map.as_ptr() as usize)
                .iter()
                .any(|flag| flag == "dc"),
            "all shared memfd mappings must carry MADV_DONTFORK"
        );
    }
}

/// Whether the kernel accepts `MADV_HUGEPAGE`, probed on a private anonymous
/// mapping. Without `CONFIG_TRANSPARENT_HUGEPAGE` it fails with `EINVAL`.
/// `/sys/kernel/mm/transparent_hugepage` is not checked: a container may hide
/// `/sys` on a kernel with THP.
fn kernel_has_thp() -> bool {
    let len = 4096;
    // SAFETY: a fresh private anonymous mapping aliases no Rust object and is
    // unmapped below; the advice changes no contents.
    unsafe {
        let ptr = rustix::mm::mmap_anonymous(
            std::ptr::null_mut(),
            len,
            rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE,
            rustix::mm::MapFlags::PRIVATE,
        )
        .unwrap();
        let advised = rustix::mm::madvise(ptr, len, rustix::mm::Advice::LinuxHugepage);
        rustix::mm::munmap(ptr, len).unwrap();
        match advised {
            Ok(()) => true,
            Err(Errno::INVAL) => false,
            Err(error) => panic!("MADV_HUGEPAGE probe: {error}"),
        }
    }
}

#[test]
fn created_and_received_mappings_advise_huge_pages() {
    if !kernel_has_thp() {
        eprintln!("skipped: the kernel has no transparent huge pages");
        return;
    }
    for map in created_and_received(c"hugepage") {
        assert!(
            vm_flags(map.as_ptr() as usize)
                .iter()
                .any(|flag| flag == "hg"),
            "standard-page shared memfd mappings advise MADV_HUGEPAGE"
        );
    }
}

#[test]
fn a_clone_names_the_same_sealed_file() {
    let original = SealedMemfd::create(c"test", 4096).unwrap();
    let clone = original.try_clone().unwrap();

    assert_eq!(clone.length(), 4096);
    assert_eq!(rustix::fs::fstat(&clone).unwrap().st_size, 4096);
    assert!(
        rustix::fs::fcntl_get_seals(&clone)
            .unwrap()
            .contains(REQUIRED_SEALS)
    );
    assert_ne!(clone.as_fd().as_raw_fd(), original.as_fd().as_raw_fd());
    let (a, b) = (
        rustix::fs::fstat(&original).unwrap(),
        rustix::fs::fstat(&clone).unwrap(),
    );
    assert_eq!((a.st_dev, a.st_ino), (b.st_dev, b.st_ino));
    assert!(
        rustix::io::fcntl_getfd(&clone)
            .unwrap()
            .contains(rustix::io::FdFlags::CLOEXEC)
    );

    let writer = original.map().unwrap();
    let reader = clone.map().unwrap();
    // SAFETY: both mappings are live and cover 4096 bytes.
    unsafe {
        writer.as_ptr().write_volatile(0xA5);
        assert_eq!(reader.as_ptr().read_volatile(), 0xA5);
    }
}
