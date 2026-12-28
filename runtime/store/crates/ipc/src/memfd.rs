// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sealed memfds shared between the NSClient and its connectors.
//!
//! Each shared region and each attachment's completion file is one
//! [`SealedMemfd`].

use std::ffi::CStr;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::ptr::NonNull;

use anodized::spec;
use rustix::fs::{MemfdFlags, SealFlags};
use rustix::mm::{MapFlags, ProtFlags};

/// Seals every shared memfd carries: its size can never change, and the seal
/// set itself is frozen.
pub const REQUIRED_SEALS: SealFlags = SealFlags::SHRINK
    .union(SealFlags::GROW)
    .union(SealFlags::SEAL);

/// The pages that back a memfd. In a config file the names are `standard`,
/// `2MiB` and `1GiB`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, serde::Deserialize)]
pub enum PageSize {
    /// The system's base pages.
    #[default]
    #[serde(rename = "standard")]
    Standard,
    /// 2 MiB pages from the hugetlb pool.
    #[serde(rename = "2MiB")]
    Huge2MiB,
    /// 1 GiB pages from the hugetlb pool.
    #[serde(rename = "1GiB")]
    Huge1GiB,
}

impl PageSize {
    /// The size of one huge page in bytes, or `None` for standard pages.
    pub const fn huge_page_bytes(self) -> Option<u64> {
        match self {
            Self::Standard => None,
            Self::Huge2MiB => Some(2 << 20),
            Self::Huge1GiB => Some(1 << 30),
        }
    }

    const fn memfd_flags(self) -> MemfdFlags {
        match self {
            Self::Standard => MemfdFlags::empty(),
            Self::Huge2MiB => MemfdFlags::HUGETLB.union(MemfdFlags::HUGE_2MB),
            Self::Huge1GiB => MemfdFlags::HUGETLB.union(MemfdFlags::HUGE_1GB),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MemfdError {
    #[error("memfd length must be nonzero")]
    ZeroLength,
    #[error("memfd length {length} is not a multiple of the {page_size}-byte huge page")]
    UnalignedLength { length: u64, page_size: u64 },
    #[error("memfd length {0} does not fit this process's address space")]
    TooLarge(u64),
    #[error("memfd has length {actual}, expected {expected}")]
    LengthMismatch { expected: u64, actual: u64 },
    #[error("memfd is missing required seals (has {0:?})")]
    NotSealed(SealFlags),
    #[error("memfd system call failed: {0}")]
    Io(#[from] rustix::io::Errno),
}

/// A memfd of fixed length, sealed against shrinking and growing.
///
/// Nobody holding the fd can resize it, so no process can make another
/// fault by truncating it. The memory is released when the last fd and
/// mapping are gone.
#[derive(Debug)]
pub struct SealedMemfd {
    fd: OwnedFd,
    length: u64,
}

impl SealedMemfd {
    /// Creates a new zero-filled memfd of standard pages. `name` only labels
    /// the memfd in `/proc/<pid>/fd` and has no namespace meaning.
    pub fn create(name: &CStr, length: u64) -> Result<Self, MemfdError> {
        Self::create_with_page_size(name, length, PageSize::Standard)
    }

    /// Creates a new zero-filled memfd backed by `page_size` pages. A huge
    /// page memfd needs a length that is a multiple of its page size. Its
    /// pages are reserved when it is mapped, and mapping fails with `ENOMEM`
    /// when the hugetlb pool is short.
    #[spec(ensures: |memfd| memfd
        .as_ref()
        .map_or(true, |memfd| memfd.length() == length && memfd.sealed_at_length()))]
    pub fn create_with_page_size(
        name: &CStr,
        length: u64,
        page_size: PageSize,
    ) -> Result<Self, MemfdError> {
        if length == 0 {
            return Err(MemfdError::ZeroLength);
        }
        if let Some(page_size) = page_size.huge_page_bytes()
            && !length.is_multiple_of(page_size)
        {
            return Err(MemfdError::UnalignedLength { length, page_size });
        }
        usize::try_from(length).map_err(|_| MemfdError::TooLarge(length))?;
        let flags = MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING | page_size.memfd_flags();
        let fd = rustix::fs::memfd_create(name, flags)?;
        rustix::fs::ftruncate(&fd, length)?;
        rustix::fs::fcntl_add_seals(&fd, REQUIRED_SEALS)?;
        Ok(Self { fd, length })
    }

    /// Accepts a memfd received from a peer, after checking that it has the
    /// announced length and carries every required seal.
    /// The socket receiver must use `MSG_CMSG_CLOEXEC` with `recvmsg` to set
    /// close-on-exec when it receives the fd. This method does not receive fds.
    #[spec(ensures: |memfd| memfd
        .as_ref()
        .map_or(true, |memfd| memfd.length() == length && memfd.sealed_at_length()))]
    pub fn from_received(fd: OwnedFd, length: u64) -> Result<Self, MemfdError> {
        if length == 0 {
            return Err(MemfdError::ZeroLength);
        }
        usize::try_from(length).map_err(|_| MemfdError::TooLarge(length))?;
        let seals = rustix::fs::fcntl_get_seals(&fd)?;
        if !seals.contains(REQUIRED_SEALS) {
            return Err(MemfdError::NotSealed(seals));
        }
        // Checked after the seals: with SHRINK and GROW in place the size
        // cannot change between this check and any later mapping.
        let actual = u64::try_from(rustix::fs::fstat(&fd)?.st_size).unwrap_or(0);
        if actual != length {
            return Err(MemfdError::LengthMismatch {
                expected: length,
                actual,
            });
        }
        Ok(Self { fd, length })
    }

    /// Wraps an fd without validation, to send malformed memfds in tests.
    #[cfg(test)]
    pub(crate) fn unchecked(fd: OwnedFd, length: u64) -> Self {
        Self { fd, length }
    }

    pub const fn length(&self) -> u64 {
        self.length
    }

    /// Duplicates the fd: another descriptor, close-on-exec, for the same
    /// sealed file and length.
    #[spec(ensures: |clone| clone
        .as_ref()
        .map_or(true, |clone| clone.length() == self.length && clone.sealed_at_length()))]
    pub fn try_clone(&self) -> Result<Self, MemfdError> {
        let fd = rustix::io::fcntl_dupfd_cloexec(&self.fd, 0)?;
        Ok(Self {
            fd,
            length: self.length,
        })
    }

    /// Whether the fd carries every required seal and its size is `length`:
    /// what makes a mapping of the whole memfd stay backed. Checked by specs.
    fn sealed_at_length(&self) -> bool {
        let sealed =
            rustix::fs::fcntl_get_seals(&self.fd).is_ok_and(|seals| seals.contains(REQUIRED_SEALS));
        let size = rustix::fs::fstat(&self.fd)
            .ok()
            .and_then(|stat| u64::try_from(stat.st_size).ok());
        sealed && size == Some(self.length)
    }

    /// Maps the whole memfd read-write and shared, with `MADV_DONTFORK`, and
    /// advises transparent huge pages (`MADV_HUGEPAGE`) as a hint.
    #[spec(
        requires: self.sealed_at_length(),
        ensures: |mapping| mapping
            .as_ref()
            .map_or(true, |mapping| mapping.len() as u64 == self.length),
    )]
    pub fn map(&self) -> Result<SharedMapping, MemfdError> {
        let len = usize::try_from(self.length).map_err(|_| MemfdError::TooLarge(self.length))?;
        // SAFETY: a fresh mapping at a kernel-chosen address aliases no Rust
        // object. The fd is sealed against resizing and `len` equals its size,
        // so every byte of the mapping stays backed for its whole lifetime.
        let ptr = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                &self.fd,
                0,
            )?
        };
        let ptr = NonNull::new(ptr.cast::<u8>()).expect("mmap never returns null on success");
        let mapping = SharedMapping { ptr, len };
        // SAFETY: this value owns the exact live mapping. On error, its Drop
        // implementation unmaps the region before this method returns.
        unsafe {
            rustix::mm::madvise(ptr.as_ptr().cast(), len, rustix::mm::Advice::LinuxDontFork)?;
        }
        // Ask for transparent huge pages. The page size of a shared page is
        // set by the process that touches it first, so both NSClient and the
        // connector ask. It is only a hint: the host's `shmem_enabled` setting
        // decides, a hugetlb memfd ignores it, and the memory works either way.
        // SAFETY: as above; the advice changes no contents of the mapping.
        let _ = unsafe {
            rustix::mm::madvise(ptr.as_ptr().cast(), len, rustix::mm::Advice::LinuxHugepage)
        };
        Ok(mapping)
    }
}

impl AsFd for SealedMemfd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// A read-write shared mapping of a whole [`SealedMemfd`], unmapped on drop.
///
/// Other processes write this memory concurrently, so no safe byte-slice view
/// is offered. Callers access it through [`SharedMapping::as_ptr`] under the
/// buffer ownership rules of the IPC protocol. The mapping stays valid after
/// the memfd is closed.
#[derive(Debug)]
pub struct SharedMapping {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is plain shared memory with no thread affinity. Access
// goes through raw pointers, whose use is already `unsafe` for callers.
unsafe impl Send for SharedMapping {}
// SAFETY: as above; `&SharedMapping` only exposes the base pointer and length.
unsafe impl Sync for SharedMapping {}

impl SharedMapping {
    pub const fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always false: memfds have nonzero length.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for SharedMapping {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` are exactly the region returned by `mmap`
        // for this value, and it is unmapped only once.
        let result = unsafe { rustix::mm::munmap(self.ptr.as_ptr().cast(), self.len) };
        debug_assert!(result.is_ok(), "munmap of an owned mapping failed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Also fails when spec checks are off (no `--cfg anodized_panic`).
    #[test]
    #[should_panic(expected = "precondition failed")]
    fn mapping_an_unsealed_fd_violates_the_precondition() {
        let fd = rustix::fs::memfd_create(c"unsealed", MemfdFlags::CLOEXEC).unwrap();
        rustix::fs::ftruncate(&fd, 4096).unwrap();
        let _ = SealedMemfd::unchecked(fd, 4096).map();
    }

    #[test]
    fn page_sizes_deserialize_from_their_config_names() {
        use serde::Deserialize;
        use serde::de::IntoDeserializer;
        use serde::de::value::{Error, StrDeserializer};

        let parse = |name: &str| {
            let deserializer: StrDeserializer<'_, Error> = name.into_deserializer();
            PageSize::deserialize(deserializer)
        };
        assert_eq!(parse("standard").unwrap(), PageSize::Standard);
        assert_eq!(parse("2MiB").unwrap(), PageSize::Huge2MiB);
        assert_eq!(parse("1GiB").unwrap(), PageSize::Huge1GiB);
        assert!(parse("Huge2MiB").is_err());
    }
}
