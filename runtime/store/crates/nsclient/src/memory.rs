// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Page-aligned backing memory for NIXL regions.

use std::ffi::CStr;
use std::os::fd::{AsFd, BorrowedFd};
use std::ptr::NonNull;

use nixl_store_ipc::{MemfdError, PageSize, REQUIRED_SEALS, SealedMemfd, SharedMapping};
use nixl_sys::{MemType, MemoryRegion, NixlDescriptor};
use rustix::fs::SealFlags;
use rustix::io::Errno;
use rustix::mm::{MapFlags, ProtFlags};

use crate::CoreError;

/// Seals every shared memory file carries: its size can never change, and the
/// seal set itself is frozen.
pub const SHARED_MEMORY_SEALS: SealFlags = REQUIRED_SEALS;

/// Zero-filled DRAM backed by a sealed `memfd` and mapped into this process.
///
/// Use it for memory that connector processes must also map, such as staging
/// and local segments. The file is sealed against shrinking and growing, so no
/// holder of its descriptor can resize it. The mapping is page aligned and is
/// removed on drop; the memory itself is released when the last descriptor and
/// mapping are gone.
#[derive(Debug)]
pub struct SharedMemory {
    mapping: SharedMapping,
    memfd: SealedMemfd,
}

impl SharedMemory {
    /// Creates, seals, and maps `len` bytes of zero-filled shared memory.
    ///
    /// `name` only labels the file in `/proc/<pid>/fd`. Returns
    /// `CoreError::Memory` when `len` is zero or a system call fails.
    pub fn create(name: &CStr, len: usize) -> Result<Self, CoreError> {
        Self::create_with_page_size(name, len, PageSize::Standard)
    }

    /// Like [`SharedMemory::create`], backed by `page_size` pages. Also
    /// returns `CoreError::Memory` when a huge-page `len` is not a multiple of
    /// the page size (`EINVAL`) or the hugetlb pool is short (`ENOMEM`).
    pub fn create_with_page_size(
        name: &CStr,
        len: usize,
        page_size: PageSize,
    ) -> Result<Self, CoreError> {
        let length = u64::try_from(len).map_err(|_| CoreError::Memory(Errno::FBIG))?;
        let memfd =
            SealedMemfd::create_with_page_size(name, length, page_size).map_err(memory_error)?;
        let mapping = memfd.map().map_err(memory_error)?;
        Ok(Self { mapping, memfd })
    }
}

/// Maps an error of a freshly created memfd to the core's memory error.
fn memory_error(error: MemfdError) -> CoreError {
    CoreError::Memory(match error {
        MemfdError::ZeroLength | MemfdError::UnalignedLength { .. } => Errno::INVAL,
        MemfdError::TooLarge(_) => Errno::FBIG,
        MemfdError::Io(errno) => errno,
        MemfdError::LengthMismatch { .. } | MemfdError::NotSealed(_) => {
            unreachable!("a created memfd is sealed at its length")
        }
    })
}

impl SharedMemory {
    /// The sealed memfd that backs the region, to send to a peer.
    pub const fn memfd(&self) -> &SealedMemfd {
        &self.memfd
    }
}

impl AsFd for SharedMemory {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.memfd.as_fd()
    }
}

impl MemoryRegion for SharedMemory {
    unsafe fn as_ptr(&self) -> *const u8 {
        self.mapping.as_ptr()
    }

    fn size(&self) -> usize {
        self.mapping.len()
    }
}

impl NixlDescriptor for SharedMemory {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }

    fn device_id(&self) -> u64 {
        0
    }
}

/// Zero-filled DRAM private to this process, from an anonymous mapping.
///
/// Use it for memory that only NIXL accesses, such as global segments. The
/// mapping is page aligned, and creating it returns an error instead of
/// aborting when the memory cannot be reserved. The mapping is removed on drop.
#[derive(Debug)]
pub struct PrivateMemory {
    mapping: Mapping,
}

impl PrivateMemory {
    /// Maps `len` bytes of zero-filled private memory, with a request for
    /// transparent huge pages.
    ///
    /// Returns `CoreError::Memory` when `len` is zero or the mapping fails.
    pub fn create(len: usize) -> Result<Self, CoreError> {
        Self::create_with_page_size(len, PageSize::Standard)
    }

    /// Like [`PrivateMemory::create`], backed by `page_size` pages. Also
    /// returns `CoreError::Memory` when a huge-page `len` is not a multiple of
    /// the page size (`EINVAL`) or the hugetlb pool is short (`ENOMEM`).
    pub fn create_with_page_size(len: usize, page_size: PageSize) -> Result<Self, CoreError> {
        if len == 0 {
            return Err(CoreError::Memory(Errno::INVAL));
        }
        let huge_page_flags = match page_size {
            PageSize::Standard => MapFlags::empty(),
            PageSize::Huge2MiB => MapFlags::HUGETLB | MapFlags::HUGE_2MB,
            PageSize::Huge1GiB => MapFlags::HUGETLB | MapFlags::HUGE_1GB,
        };
        if let Some(huge_page) = page_size.huge_page_bytes()
            && !(len as u64).is_multiple_of(huge_page)
        {
            return Err(CoreError::Memory(Errno::INVAL));
        }
        // SAFETY: a fresh anonymous mapping at a kernel-chosen address
        // aliases no Rust object.
        let ptr = unsafe {
            rustix::mm::mmap_anonymous(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::PRIVATE | huge_page_flags,
            )?
        };
        if page_size == PageSize::Standard {
            // Ask for transparent huge pages, which make NIC accesses of global
            // segments cheaper. It is only a hint: the kernel may refuse it, and
            // the memory works either way.
            // SAFETY: `ptr` and `len` describe the mapping created above.
            let _ = unsafe { rustix::mm::madvise(ptr, len, rustix::mm::Advice::LinuxHugepage) };
        }
        Ok(Self {
            mapping: Mapping::new(ptr, len),
        })
    }
}

impl MemoryRegion for PrivateMemory {
    unsafe fn as_ptr(&self) -> *const u8 {
        self.mapping.ptr.as_ptr()
    }

    fn size(&self) -> usize {
        self.mapping.len
    }
}

impl NixlDescriptor for PrivateMemory {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }

    fn device_id(&self) -> u64 {
        0
    }
}

/// One owned read-write mapping, unmapped on drop.
#[derive(Debug)]
struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is plain memory with no thread affinity. Access goes
// through raw pointers, whose use is already `unsafe` for callers.
unsafe impl Send for Mapping {}
// SAFETY: as above; `&Mapping` only exposes the base pointer and the length.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Takes ownership of a successful `mmap` result of `len` bytes.
    fn new(ptr: *mut std::ffi::c_void, len: usize) -> Self {
        let ptr = NonNull::new(ptr.cast::<u8>()).expect("mmap never returns null on success");
        Self { ptr, len }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` are exactly the mapping returned by `mmap`
        // for this value, and it is unmapped only once.
        let result = unsafe { rustix::mm::munmap(self.ptr.as_ptr().cast(), self.len) };
        debug_assert!(result.is_ok(), "munmap of an owned mapping failed");
    }
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd;

    use super::*;

    #[test]
    fn shared_memory_is_sealed_at_its_length() {
        let memory = SharedMemory::create(c"nsclient-test", 4096).unwrap();

        assert_eq!(memory.size(), 4096);
        assert_eq!(rustix::fs::fstat(&memory).unwrap().st_size, 4096);
        assert!(
            rustix::fs::fcntl_get_seals(&memory)
                .unwrap()
                .contains(SHARED_MEMORY_SEALS)
        );
        assert_eq!(
            rustix::fs::ftruncate(&memory, 8192),
            Err(Errno::PERM),
            "a sealed file cannot grow"
        );
    }

    #[test]
    fn shared_memory_exposes_its_sealed_memfd() {
        let memory = SharedMemory::create(c"nsclient-test", 4096).unwrap();

        assert_eq!(memory.memfd().length(), 4096);
        assert_eq!(
            memory.memfd().as_fd().as_raw_fd(),
            memory.as_fd().as_raw_fd()
        );
    }

    #[test]
    fn a_second_mapping_of_the_descriptor_sees_the_same_bytes() {
        let memory = SharedMemory::create(c"nsclient-test", 4096).unwrap();
        // SAFETY: the region is 4096 bytes long and nothing else accesses it.
        unsafe { memory.as_ptr().cast_mut().add(100).write(0xA5) };

        // SAFETY: a fresh mapping of the sealed file aliases no Rust object.
        let other = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                4096,
                ProtFlags::READ,
                MapFlags::SHARED,
                &memory,
                0,
            )
            .unwrap()
        };
        // SAFETY: `other` maps 4096 readable bytes.
        assert_eq!(unsafe { other.cast::<u8>().add(100).read() }, 0xA5);
        // SAFETY: `other` is exactly the mapping created above.
        unsafe { rustix::mm::munmap(other, 4096).unwrap() };
    }

    #[test]
    fn private_memory_is_page_aligned_zeroed_and_writable() {
        let memory = PrivateMemory::create(8192).unwrap();
        // SAFETY: the pointer is only read and written within the mapping below.
        let ptr = unsafe { memory.as_ptr() };

        assert_eq!(memory.size(), 8192);
        assert_eq!(ptr as usize % 4096, 0, "mappings start on a page boundary");
        // SAFETY: the mapping is 8192 bytes long and nothing else accesses it.
        unsafe {
            assert_eq!(ptr.add(8191).read(), 0);
            ptr.cast_mut().add(8191).write(0x5A);
            assert_eq!(ptr.add(8191).read(), 0x5A);
        }
    }

    #[test]
    fn zero_length_private_memory_is_rejected() {
        assert_eq!(
            PrivateMemory::create(0).unwrap_err(),
            CoreError::Memory(Errno::INVAL)
        );
    }

    #[test]
    fn zero_length_shared_memory_is_rejected() {
        assert_eq!(
            SharedMemory::create(c"nsclient-test", 0).unwrap_err(),
            CoreError::Memory(Errno::INVAL)
        );
    }

    #[test]
    fn unaligned_huge_page_memory_is_rejected() {
        let len = 3 << 20;
        assert_eq!(
            SharedMemory::create_with_page_size(c"nsclient-test", len, PageSize::Huge2MiB)
                .unwrap_err(),
            CoreError::Memory(Errno::INVAL)
        );
        assert_eq!(
            PrivateMemory::create_with_page_size(len, PageSize::Huge2MiB).unwrap_err(),
            CoreError::Memory(Errno::INVAL)
        );
    }
}
