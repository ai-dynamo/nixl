// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{CompletionError, ConnectorRecords, PeerRecords, notify, record::SharedRecord};
use crate::{SealedMemfd, SharedMapping};
use nixl_store_types::internal::{IpcSessionId, RecordIndex};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::{Arc, OnceLock, atomic::AtomicBool};

pub(super) const HEADER: usize = 64;
pub(super) const STRIDE: usize = 128;

/// Which role a notification area wakes. Each direction has one writer role
/// and one reader role.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Direction {
    /// Written by NSClient, read by the connector.
    ToConnector,
    /// Written by the connector, read by NSClient.
    ToPeer,
}
/// One value per direction, in wire order [to connector, to peer].
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PerDirection<T>(pub [T; 2]);
impl<T> std::ops::Index<Direction> for PerDirection<T> {
    type Output = T;
    fn index(&self, direction: Direction) -> &T {
        &self.0[direction as usize]
    }
}
/// Absolute byte offsets of one direction's bitmaps, each 64-byte aligned.
#[derive(Clone, Copy, Debug)]
pub(super) struct NotifyArea {
    /// Record bitmap: one bit per record, set when the record has news.
    pub records: usize,
    /// Summary bitmap: one bit per record-bitmap word that has a set bit.
    pub summary: usize,
}

/// Byte geometry of one completion file: header, records, then one
/// notification area per direction.
#[derive(Clone, Copy)]
pub(super) struct Layout {
    /// Number of records, each STRIDE bytes after the header.
    pub capacity: u32,
    /// u64 words in each record bitmap.
    pub record_words: usize,
    /// u64 words in each summary bitmap.
    pub summary_words: usize,
    /// Where each direction's bitmaps start.
    pub areas: PerDirection<NotifyArea>,
    /// Total file size in bytes.
    pub length: usize,
}
impl Layout {
    pub fn new(capacity: u32) -> Result<Self, CompletionError> {
        if capacity == 0 {
            return Err(CompletionError::LayoutNotSupported);
        }
        let n = usize::try_from(capacity).map_err(|_| CompletionError::LayoutNotSupported)?;
        let record_words = n.div_ceil(64);
        let summary_words = n.div_ceil(4096);
        let bytes = |words: usize| words.checked_mul(8)?.checked_add(63).map(|n| n & !63);
        let record_bytes = bytes(record_words).ok_or(CompletionError::LayoutNotSupported)?;
        let area = bytes(summary_words)
            .and_then(|v| v.checked_add(record_bytes))
            .ok_or(CompletionError::LayoutNotSupported)?;
        let first = n
            .checked_mul(STRIDE)
            .and_then(|v| v.checked_add(HEADER))
            .ok_or(CompletionError::LayoutNotSupported)?;
        let second = first
            .checked_add(area)
            .ok_or(CompletionError::LayoutNotSupported)?;
        let length = second
            .checked_add(area)
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or(CompletionError::LayoutNotSupported)?;
        let area = |start| NotifyArea {
            records: start,
            summary: start + record_bytes,
        };
        Ok(Self {
            capacity,
            record_words,
            summary_words,
            areas: PerDirection([area(first), area(second)]),
            length,
        })
    }
    pub fn header(self, session: IpcSessionId) -> [u8; HEADER] {
        let mut bytes = [0; HEADER];
        bytes[..8].copy_from_slice(b"NSCOMP03");
        for (offset, value) in [
            (8, 3_u32),
            (12, 1),
            (24, self.capacity),
            (28, STRIDE as u32),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (offset, value) in [
            (16, session.get()),
            (32, self.length as u64),
            (40, HEADER as u64),
            (48, self.areas[Direction::ToConnector].records as u64),
            (56, self.areas[Direction::ToPeer].records as u64),
        ] {
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

/// A sealed, DONTFORK mapping and its directed eventfds. Each mapping backs
/// exactly one role, fixed by its constructor; the role and its tokens retain
/// it until their last access ends.
pub struct CompletionMapping {
    pub(super) memory: SharedMapping,
    pool: SealedMemfd,
    pub(super) layout: Layout,
    pub(super) session: IpcSessionId,
    pub(super) events: PerDirection<OwnedFd>,
    /// The last eventfd write failed. Only this process's serialized writer of
    /// that direction touches it.
    pub(super) unrung: PerDirection<AtomicBool>,
    /// Kept until the mapping is gone: declared after `memory`, so it drops
    /// after the unmap.
    kept: OnceLock<Arc<dyn Send + Sync>>,
}
impl CompletionMapping {
    /// Creates the attachment table and its eventfds and returns the NSClient
    /// role. Send the role's table fd and `eventfds()` to the connector before
    /// the first dispatch.
    ///
    /// # Safety
    /// Every fd/mapping alias must obey docs/ipc-shared-completion.md: immutable
    /// header, exactly one writer per role globally, matching acquire/release
    /// publications and quiescent reuse. Do not use pwrite or arbitrary mappings
    /// to mutate it. After fork, no inherited view may be used or dropped.
    pub unsafe fn create(
        session: IpcSessionId,
        capacity: u32,
    ) -> Result<PeerRecords, CompletionError> {
        let events = notify::new_events()?;
        // SAFETY: the caller accepts the creator's contract.
        Ok(PeerRecords::new(unsafe {
            Self::new_table(session, capacity, events)?
        }))
    }
    /// Validates a received sealed file against negotiated session and capacity,
    /// and the eventfds received with it, and returns the connector role.
    ///
    /// # Safety
    /// The creator's safety contract applies to all aliases. Map each attachment
    /// file once: a second received mapping would be a second connector writer.
    /// The header must already be initialized and immutable. The socket
    /// handshake must associate the eventfds with this exact attachment.
    pub unsafe fn map_received(
        fd: OwnedFd,
        events: [OwnedFd; 2],
        session: IpcSessionId,
        capacity: u32,
    ) -> Result<ConnectorRecords, CompletionError> {
        notify::validate_received(&events)?;
        // SAFETY: the caller accepts the receiver's contract.
        Ok(ConnectorRecords::new(unsafe {
            Self::open_table(fd, events, session, capacity)?
        }))
    }
    /// # Safety
    /// As `create`; `events` are not validated.
    pub(super) unsafe fn new_table(
        session: IpcSessionId,
        capacity: u32,
        events: [OwnedFd; 2],
    ) -> Result<Arc<Self>, CompletionError> {
        let layout = Layout::new(capacity)?;
        let pool = SealedMemfd::create(c"ns-completion-v3", layout.length as u64)?;
        let map = Self::map(pool, layout, session, events)?;
        // SAFETY: this fresh file has no aliases or other accessors yet.
        unsafe {
            map.memory
                .as_ptr()
                .copy_from_nonoverlapping(layout.header(session).as_ptr(), HEADER);
        }
        // ftruncate supplies zero-filled records and bitmap words. SharedRecord
        // has a const-checked valid zero representation; phase zero is unused.
        Ok(Arc::new(map))
    }
    /// # Safety
    /// As `map_received`; `events` are not validated.
    pub(super) unsafe fn open_table(
        fd: OwnedFd,
        events: [OwnedFd; 2],
        session: IpcSessionId,
        capacity: u32,
    ) -> Result<Arc<Self>, CompletionError> {
        let layout = Layout::new(capacity)?;
        let pool = SealedMemfd::from_received(fd, layout.length as u64)?;
        let map = Self::map(pool, layout, session, events)?;
        // SAFETY: sealed exact length backs HEADER bytes; the header is immutable.
        let header = unsafe { std::ptr::read(map.memory.as_ptr().cast::<[u8; HEADER]>()) };
        if header != layout.header(session) {
            return Err(CompletionError::HeaderMismatch);
        }
        Ok(Arc::new(map))
    }
    fn map(
        pool: SealedMemfd,
        layout: Layout,
        session: IpcSessionId,
        events: [OwnedFd; 2],
    ) -> Result<Self, CompletionError> {
        if !cfg!(all(
            target_os = "linux",
            target_pointer_width = "64",
            target_endian = "little",
            target_has_atomic = "64"
        )) {
            return Err(CompletionError::LayoutNotSupported);
        }
        let memory = pool.map()?;
        Ok(Self {
            memory,
            pool,
            layout,
            session,
            events: PerDirection(events),
            unrung: Default::default(),
            kept: OnceLock::new(),
        })
    }
    pub fn capacity(&self) -> u32 {
        self.layout.capacity
    }
    pub fn session(&self) -> IpcSessionId {
        self.session
    }
    /// Keeps `value` until this mapping is unmapped, that is, until the role
    /// and every token of it are gone. Fails, returning `value`, if the
    /// mapping already keeps something.
    pub(crate) fn keep_until_unmapped(
        &self,
        value: Arc<dyn Send + Sync>,
    ) -> Result<(), Arc<dyn Send + Sync>> {
        self.kept.set(value)
    }
    /// The directed eventfds, [to connector, to peer], to send with the table fd.
    pub fn eventfds(&self) -> [BorrowedFd<'_>; 2] {
        self.events.0.each_ref().map(AsFd::as_fd)
    }
    pub(super) fn record(&self, index: RecordIndex) -> Result<&SharedRecord, CompletionError> {
        if index.get() >= self.layout.capacity {
            return Err(CompletionError::IndexOutOfRange {
                index: index.get(),
                capacity: self.layout.capacity,
            });
        }
        // SAFETY: checked index and canonical layout, page-aligned mapping plus
        // 64-byte header/128-byte stride; initialized by the immutable-header contract.
        Ok(unsafe {
            &*self
                .memory
                .as_ptr()
                .add(HEADER + index.get() as usize * STRIDE)
                .cast::<SharedRecord>()
        })
    }
}
impl AsFd for CompletionMapping {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.pool.as_fd()
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::*;
    #[test]
    fn fresh_backing_has_zero_records_and_notification_words() {
        // SAFETY: no external aliases can write this fresh file.
        let peer = unsafe { CompletionMapping::create(IpcSessionId::new(1), 65).unwrap() };
        let map = peer.mapping();
        let mut bytes = vec![255; map.layout.length - HEADER];
        assert_eq!(
            rustix::io::pread(map, &mut bytes, HEADER as u64).unwrap(),
            bytes.len()
        );
        assert!(bytes.iter().all(|byte| *byte == 0));
    }
    #[test]
    fn created_and_received_mappings_are_excluded_from_fork() {
        // SAFETY: the roles write nothing; both aliases remain local.
        let peer = unsafe { CompletionMapping::create(IpcSessionId::new(1), 1).unwrap() };
        let fd = rustix::io::dup(peer.mapping().as_fd()).unwrap();
        let events = peer
            .mapping()
            .eventfds()
            .map(|fd| rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap());
        // SAFETY: as above, the received alias writes nothing and stays local.
        let connector = unsafe {
            CompletionMapping::map_received(fd, events, IpcSessionId::new(1), 1).unwrap()
        };
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        for map in [peer.mapping(), connector.mapping()] {
            let address = map.memory.as_ptr() as usize;
            let mut inside = false;
            let mut dontfork = false;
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
                if inside && line.starts_with("VmFlags:") {
                    dontfork = line.split_whitespace().any(|flag| flag == "dc");
                    break;
                }
            }
            assert!(dontfork, "completion mapping must carry MADV_DONTFORK");
        }
    }
}
