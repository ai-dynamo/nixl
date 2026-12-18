// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Helpers shared by the micro-benchmark examples.
#![allow(dead_code)]

use nixl_sys::{MemType, MemoryRegion, NixlDescriptor};
use std::time::Duration;

/// 4096-aligned DRAM buffer from `posix_memalign`.
#[derive(Debug)]
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the buffer is plain heap memory owned exclusively by this value.
unsafe impl Send for AlignedBuf {}
// SAFETY: concurrent access is coordinated by the callers (disjoint ranges).
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> Self {
        let mut p: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer; alignment is a power of two multiple of sizeof(void*).
        let rc = unsafe { libc::posix_memalign(&mut p, 4096, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        // SAFETY: p points to `len` writable bytes.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, len) };
        Self { ptr: p.cast(), len }
    }
    pub fn addr(&self) -> usize {
        self.ptr as usize
    }
    pub fn fill(&mut self, v: u8) {
        // SAFETY: exclusive access via &mut self.
        unsafe { std::ptr::write_bytes(self.ptr, v, self.len) };
    }
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr/len describe our allocation.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with posix_memalign.
        unsafe { libc::free(self.ptr.cast()) };
    }
}

impl MemoryRegion for AlignedBuf {
    /// # Safety
    ///
    /// The pointer is valid for `len` bytes until `self` is dropped (it is owned by `self`).
    unsafe fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
    fn size(&self) -> usize {
        self.len
    }
}

impl NixlDescriptor for AlignedBuf {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
}

/// A file registered with the POSIX backend (address 0, dev_id = fd).
#[derive(Debug)]
pub struct FileRegion {
    pub fd: i32,
    pub len: usize,
}

impl MemoryRegion for FileRegion {
    /// # Safety
    ///
    /// Always null: the region is the file descriptor in `fd`, never dereferenced as memory.
    unsafe fn as_ptr(&self) -> *const u8 {
        std::ptr::null()
    }
    fn size(&self) -> usize {
        self.len
    }
}

impl NixlDescriptor for FileRegion {
    fn mem_type(&self) -> MemType {
        MemType::File
    }
    fn device_id(&self) -> u64 {
        self.fd as u64
    }
}

pub fn pct(v: &mut [Duration], p: f64) -> f64 {
    v.sort();
    let i = ((v.len() as f64 * p).ceil() as usize).clamp(1, v.len()) - 1;
    v[i].as_secs_f64() * 1e6
}

pub fn report(name: &str, v: &mut [Duration]) {
    println!(
        "{name}: n={} p50={:.1}us p99={:.1}us max={:.1}us",
        v.len(),
        pct(v, 0.50),
        pct(v, 0.99),
        pct(v, 1.0)
    );
}

/// Block SIGINT and SIGTERM in this thread (and so in the threads the Agent starts later).
pub fn block_stop_signals() -> libc::sigset_t {
    // SAFETY: plain libc signal-set calls on a local, initialised set.
    unsafe {
        let mut stop: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut stop);
        libc::sigaddset(&mut stop, libc::SIGINT);
        libc::sigaddset(&mut stop, libc::SIGTERM);
        libc::pthread_sigmask(libc::SIG_BLOCK, &stop, std::ptr::null_mut());
        stop
    }
}

/// Wait up to `secs` seconds for a stop signal; true if one arrived.
pub fn stop_requested(stop: &libc::sigset_t, secs: i64) -> bool {
    let timeout = libc::timespec {
        tv_sec: secs,
        tv_nsec: 0,
    };
    // SAFETY: `stop` is the initialised set blocked by `block_stop_signals`; no siginfo wanted.
    unsafe { libc::sigtimedwait(stop, std::ptr::null_mut(), &timeout) > 0 }
}

const PAGE: usize = 4096;
const HUGE_PAGE: usize = 2 << 20;

/// An anonymous 2 MiB aligned mapping, unmapped on drop.
pub struct Mapping {
    base: *mut u8,
    pub len: usize,
    map_base: *mut libc::c_void,
    map_len: usize,
}

// SAFETY: the mapping is plain memory owned by this value; users coordinate disjoint ranges.
unsafe impl Send for Mapping {}
// SAFETY: as above; shared access is read-only or to disjoint ranges.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Map `len` bytes, 2 MiB aligned. `hugetlb` uses explicit huge pages, else transparent huge
    /// pages are requested with `madvise`. The memory is touched.
    pub fn new(len: usize, hugetlb: bool) -> Result<Self, String> {
        let flags =
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | if hugetlb { libc::MAP_HUGETLB } else { 0 };
        let map_len = len.next_multiple_of(HUGE_PAGE) + HUGE_PAGE;
        // SAFETY: anonymous mapping with a null hint; the result is checked.
        let map_base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                flags,
                -1,
                0,
            )
        };
        if map_base == libc::MAP_FAILED {
            return Err(format!(
                "mmap of {map_len} bytes failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let aligned = (map_base as usize).next_multiple_of(HUGE_PAGE);
        let mapping = Self {
            base: aligned as *mut u8,
            len,
            map_base,
            map_len,
        };
        if !hugetlb {
            // SAFETY: the range lies inside the mapping.
            let rc = unsafe { libc::madvise(mapping.base.cast(), len, libc::MADV_HUGEPAGE) };
            if rc != 0 {
                eprintln!(
                    "warning: madvise(MADV_HUGEPAGE) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
        mapping.touch();
        Ok(mapping)
    }

    /// Write one byte per page from several threads (page faults / huge page allocation).
    fn touch(&self) {
        let part = (self.len / worker_threads()).next_multiple_of(HUGE_PAGE);
        // SAFETY: nothing else uses the fresh mapping; the chunks are disjoint.
        let all = unsafe { self.bytes(0, self.len as u64) };
        std::thread::scope(|scope| {
            for chunk in all.chunks_mut(part) {
                scope.spawn(move || chunk.iter_mut().step_by(PAGE).for_each(|b| *b = 1));
            }
        });
    }

    pub fn addr(&self) -> u64 {
        self.base as u64
    }

    /// The bytes `[offset, offset + len)` of the mapping.
    ///
    /// # Safety
    /// No transfer or other access may touch the range while the slice is alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn bytes(&self, offset: u64, len: u64) -> &mut [u8] {
        assert!(offset + len <= self.len as u64);
        // SAFETY: in bounds (asserted); the caller guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.base.add(offset as usize), len as usize) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly the mapping created in `new`; nothing uses it afterwards.
        unsafe { libc::munmap(self.map_base, self.map_len) };
    }
}

pub fn worker_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get().min(16))
}

pub fn round_up(n: u64, to: u64) -> u64 {
    n.div_ceil(to) * to
}
