// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Linux receive ring backed by two adjacent mappings of the same memfd.
//!
//! The whole mapped range is treated as one allocation, so a readable slice
//! may cross the boundary between the two mappings. See
//! `docs/mirrored-ring.md` for this project decision and its rules.

#![cfg(target_os = "linux")]

use std::{io, ptr, slice};

use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, ftruncate, memfd_create};
use rustix::mm::{Advice, MapFlags, ProtFlags, madvise, mmap, mmap_anonymous, munmap};

/// A fixed-capacity byte ring for receiving from a socket.
#[derive(Debug)]
pub struct DoubleMappedRing {
    mapping: Mapping,
    capacity: usize,
    head: usize,
    len: usize,
}

impl DoubleMappedRing {
    /// Creates an empty ring with a nonzero, page-aligned capacity.
    ///
    /// Invalid capacities return `InvalidInput`. Mapping and file errors
    /// propagate as OS errors. After `new` succeeds, forked children do not
    /// inherit the ring's memory (`MADV_DONTFORK`). Forking concurrently with
    /// construction is unsupported.
    pub fn new(capacity: usize) -> io::Result<Self> {
        if capacity == 0 || !capacity.is_multiple_of(rustix::param::page_size()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ring capacity must be nonzero and page-aligned",
            ));
        }
        let extent = capacity
            .checked_mul(2)
            .filter(|&extent| extent <= isize::MAX as usize)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ring address range is too large",
                )
            })?;
        Ok(Self {
            mapping: Mapping::new(capacity, extent)?,
            capacity,
            head: 0,
            len: 0,
        })
    }

    /// Returns the number of bytes the ring can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of readable bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns whether the ring has any readable bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrows the readable bytes as one slice of at most `capacity()` bytes.
    ///
    /// The slice may cross from the first mapping into the second; the
    /// project treats the mapped range as one allocation
    /// (`docs/mirrored-ring.md`).
    ///
    /// # Safety
    ///
    /// Finish all raw writes before calling this method, and do not write to
    /// the readable bytes through either mapping while the slice is borrowed.
    pub unsafe fn readable_slice(&self) -> &[u8] {
        // SAFETY: `head < capacity` and `len <= capacity`, so the slice lies
        // within the mapped range, which the ring keeps alive and which the
        // project treats as one allocation. The caller keeps the bytes
        // unchanged while the slice is borrowed.
        unsafe { slice::from_raw_parts(self.mapping.base.add(self.head), self.len) }
    }

    /// Returns the address and length of the free window.
    ///
    /// Use it as a destination for synchronous socket I/O, then call
    /// [`Self::produce`] with the number of bytes received. Finish the I/O
    /// before accessing the ring again or dropping it.
    pub fn writable_window(&mut self) -> (*mut u8, usize) {
        let tail = self.head + self.len;
        (
            self.mapping.base.wrapping_add(tail),
            self.capacity - self.len,
        )
    }

    /// Discards bytes from the readable window.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is larger than `len()`.
    pub fn consume(&mut self, bytes: usize) {
        assert!(
            bytes <= self.len,
            "cannot consume {bytes} bytes from a readable window of {}",
            self.len
        );
        self.len -= bytes;
        if self.len == 0 {
            self.head = 0;
        } else {
            self.head += bytes;
            if self.head >= self.capacity {
                self.head -= self.capacity;
            }
        }
    }

    /// Adds bytes written into the free window to the readable window.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is larger than the free window.
    pub fn produce(&mut self, bytes: usize) {
        let free = self.capacity - self.len;
        assert!(
            bytes <= free,
            "cannot produce {bytes} bytes into a writable window of {free}"
        );
        self.len += bytes;
    }
}

/// Owns the reserved address range `base..base + extent`.
#[derive(Debug)]
struct Mapping {
    base: *mut u8,
    extent: usize,
}

// SAFETY: The mapping has one owner and no thread affinity. Moving it keeps
// its address stable. Window users must prevent concurrent access.
unsafe impl Send for Mapping {}

impl Mapping {
    fn new(capacity: usize, extent: usize) -> io::Result<Self> {
        let fd = memfd_create(
            c"nixl-store-mirrored-ring",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )?;
        ftruncate(&fd, capacity as u64)?;
        // The size seals keep every page of both mappings backed. The fd is
        // closed when this function returns, so no write seal is needed.
        fcntl_add_seals(&fd, SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL)?;

        // Reserve the whole range first so no other thread can claim a part
        // of it while the halves are mapped into it.
        // SAFETY: A null hint lets the kernel select an unused range, which
        // aliases no Rust object.
        let base = unsafe {
            mmap_anonymous(
                ptr::null_mut(),
                extent,
                ProtFlags::empty(),
                MapFlags::PRIVATE,
            )?
        }
        .cast::<u8>();
        // From here on, dropping `mapping` releases the whole range,
        // including any half already mapped into it.
        let mapping = Self { base, extent };
        if base.is_null() {
            return Err(io::Error::other("ring address cannot be null"));
        }

        for half in [base, base.wrapping_add(capacity)] {
            // SAFETY: `MAP_FIXED` replaces only pages of the reservation that
            // `mapping` owns and no Rust object borrows. The fd is sealed at
            // `capacity` bytes, so the new mapping stays backed.
            let mapped = unsafe {
                mmap(
                    half.cast(),
                    capacity,
                    ProtFlags::READ | ProtFlags::WRITE,
                    MapFlags::SHARED | MapFlags::FIXED,
                    &fd,
                    0,
                )?
            };
            debug_assert_eq!(mapped.cast::<u8>(), half);
        }

        // Shared mappings would otherwise alias the same pages in a forked
        // child, letting it overwrite the parent's ring.
        // SAFETY: `mapping` owns the whole range, and the advice changes only
        // whether a child inherits it.
        unsafe { madvise(base.cast(), extent, Advice::LinuxDontFork)? };
        Ok(mapping)
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: This value owns the whole virtual address range, and window
        // users must keep the ring alive while they use it.
        let _ = unsafe { munmap(self.base.cast(), self.extent) };
    }
}

#[cfg(test)]
mod tests;
