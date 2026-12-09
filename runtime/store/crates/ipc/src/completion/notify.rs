// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Directed ready bitmaps and eventfds of one completion mapping.

use super::layout::Direction;
use super::{CompletionError, CompletionMapping, PublicationError};
use nixl_store_types::internal::RecordIndex;
use rustix::{
    event::{EventfdFlags, PollFd, PollFlags, Timespec, eventfd},
    io::Errno,
};
use std::{
    collections::VecDeque,
    os::fd::{AsRawFd, OwnedFd},
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) fn new_events() -> Result<[OwnedFd; 2], CompletionError> {
    let flags = EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK;
    Ok([eventfd(0, flags)?, eventfd(0, flags)?])
}
/// Requires nonblocking, CLOEXEC, read/write descriptors. Eventfd identity
/// and semaphore checks are best effort when fdinfo fields are unavailable.
/// The caller must supply distinct non-semaphore eventfds even then.
pub(super) fn validate_received(events: &[OwnedFd; 2]) -> Result<(), CompletionError> {
    let info = events
        .each_ref()
        .map(|fd| std::fs::read_to_string(format!("/proc/self/fdinfo/{}", fd.as_raw_fd())));
    validate_events(events, info)
}

/// What `take_ready` appended, and whether the caller may sleep.
#[must_use = "only Drained allows sleeping on notification_fd()"]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Taken {
    /// Claimed indices remain queued past the budget. They do not make the
    /// eventfd readable: call take_ready again before sleeping.
    More(usize),
    /// The private queue is empty. Anything published but not yet claimed has
    /// made the eventfd readable, so sleeping on notification_fd() is safe.
    Drained(usize),
}
impl Taken {
    /// How many indices this call appended.
    pub fn count(self) -> usize {
        match self {
            Self::More(n) | Self::Drained(n) => n,
        }
    }
}

impl CompletionMapping {
    fn record_word(&self, direction: Direction, word: usize) -> &AtomicU64 {
        assert!(word < self.layout.record_words);
        self.bitmap_word(self.layout.areas[direction].records + word * 8)
    }
    fn summary_word(&self, direction: Direction, word: usize) -> &AtomicU64 {
        assert!(word < self.layout.summary_words);
        self.bitmap_word(self.layout.areas[direction].summary + word * 8)
    }
    fn bitmap_word(&self, offset: usize) -> &AtomicU64 {
        // SAFETY: callers bound the word inside a canonical checked area, so
        // this aligned AtomicU64 is backed. Only atomic accesses touch bitmap
        // words; the mapping lives through self.
        unsafe { &*self.memory.as_ptr().add(offset).cast::<AtomicU64>() }
    }
    pub(super) fn publish(
        &self,
        direction: Direction,
        index: RecordIndex,
    ) -> Result<(), CompletionError> {
        let index = index.get() as usize;
        // Every caller publishes a validated token's index; bitmap_word still
        // bounds-checks the memory access.
        debug_assert!(index < self.capacity() as usize);
        let word = index / 64;
        self.record_word(direction, word)
            .fetch_or(1 << (index % 64), Ordering::Release);
        let group = 1 << (word % 64);
        let summary = self
            .summary_word(direction, word / 64)
            .fetch_or(group, Ordering::Release);
        // Ring only on the summary bit's 0 -> 1 edge. A set bit means an earlier
        // publication already rang and the reader has not claimed this group:
        // its claim swaps the summary word after the eventfd reset, so the next
        // edge rings again. After a failed ring, ring every time until one
        // succeeds; that wakes the reader for every bit set so far. A failed
        // ring is After, which is fatal, so this only matters for publications
        // made during teardown: each one tries to wake the other role again and
        // reports After itself, instead of returning Ok without a wakeup.
        let unrung = &self.unrung[direction];
        if summary & group != 0 && !unrung.load(Ordering::Relaxed) {
            return Ok(());
        }
        // The caller has already release-published its payload and state.
        // EINTR is not retried: it is a failed ring, like any other error.
        let rung = match rustix::io::write(&self.events[direction], &1_u64.to_ne_bytes()) {
            Ok(8) | Err(Errno::AGAIN) => Ok(()), // saturated means already readable
            Ok(_) => Err(Errno::IO.into()),
            Err(e) => Err(e.into()),
        };
        unrung.store(rung.is_err(), Ordering::Relaxed);
        rung
    }
    pub(super) fn notify_published<I, O>(
        &self,
        direction: Direction,
        index: RecordIndex,
        published: O,
    ) -> Result<O, PublicationError<I, O>> {
        match self.publish(direction, index) {
            Ok(()) => Ok(published),
            Err(error) => Err(PublicationError::After { error, published }),
        }
    }
    pub(super) fn take(
        &self,
        direction: Direction,
        pending: &mut VecDeque<u32>,
        ready: &mut Vec<RecordIndex>,
        budget: usize,
    ) -> Result<Taken, CompletionError> {
        // Older claims must finish before newly reused low indices can
        // overtake them. Leave the eventfd readable while bits remain unclaimed.
        if pending.is_empty() {
            self.reset(direction)?;
            self.claim(direction, pending)?;
        }
        let n = budget.min(pending.len());
        ready.extend(pending.drain(..n).map(RecordIndex::new));
        Ok(if pending.is_empty() {
            Taken::Drained(n)
        } else {
            Taken::More(n)
        })
    }
    fn reset(&self, direction: Direction) -> Result<(), CompletionError> {
        let event = &self.events[direction];
        // Reset BEFORE any bitmap claims: later signals remain readable.
        // Both endpoints share the eventfd's open file description and so its
        // O_NONBLOCK flag, which the peer can clear. Read only a counter that
        // poll reports readable: only this role reads the eventfd, so the
        // counter stays nonzero until the read, which then cannot block.
        // EINTR is returned, not retried. Nothing is claimed yet, so the
        // caller can retry.
        let mut poll = [PollFd::new(event, PollFlags::IN)];
        let now = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        if rustix::event::poll(&mut poll, Some(&now))? == 0 {
            return Ok(());
        }
        let mut counter = [0; 8];
        match rustix::io::read(event, &mut counter) {
            Ok(8) | Err(Errno::AGAIN) => {}
            Ok(_) => return Err(Errno::IO.into()),
            Err(e) => return Err(e.into()),
        }
        Ok(())
    }
    fn claim(
        &self,
        direction: Direction,
        pending: &mut VecDeque<u32>,
    ) -> Result<(), CompletionError> {
        // take() claims only into an empty queue. Each word is taken once, so
        // the snapshot contains at most one entry per index and fits capacity.
        debug_assert!(pending.is_empty());
        for group in 0..self.layout.summary_words {
            let mut marked = self
                .summary_word(direction, group)
                .swap(0, Ordering::Acquire);
            while marked != 0 {
                let bit = marked.trailing_zeros() as usize;
                marked &= marked - 1;
                let word = group * 64 + bit;
                if word >= self.layout.record_words {
                    return Err(CompletionError::Encoding);
                }
                let mut records = self.record_word(direction, word).swap(0, Ordering::Acquire);
                while records != 0 {
                    let bit = records.trailing_zeros() as usize;
                    records &= records - 1;
                    let index = word * 64 + bit;
                    if index >= self.capacity() as usize {
                        return Err(CompletionError::Encoding);
                    }
                    pending.push_back(index as u32);
                }
            }
        }
        // Repeated publications coalesce in the bitmap before the claim.
        Ok(())
    }
}

/// Whether a `take` error must close the reading role. EINTR comes only from
/// the eventfd reset, before any claim, so retrying it loses nothing.
pub(super) fn closes_reader(error: &CompletionError) -> bool {
    !matches!(error, CompletionError::Io(Errno::INTR))
}
fn validate_events(
    events: &[OwnedFd; 2],
    info: [std::io::Result<String>; 2],
) -> Result<(), CompletionError> {
    let [first, second] = info;
    if let (Some(first), Some(second)) = (
        event_identity(&events[0], first)?,
        event_identity(&events[1], second)?,
    ) && first == second
    {
        return Err(CompletionError::NotificationDescriptor);
    }
    Ok(())
}
fn event_identity(
    fd: &OwnedFd,
    info: std::io::Result<String>,
) -> Result<Option<u64>, CompletionError> {
    let mode = rustix::fs::fcntl_getfl(fd)?;
    if !mode.contains(rustix::fs::OFlags::NONBLOCK)
        || mode & rustix::fs::OFlags::RWMODE != rustix::fs::OFlags::RDWR
        || !rustix::io::fcntl_getfd(fd)?.contains(rustix::io::FdFlags::CLOEXEC)
    {
        return Err(CompletionError::NotificationDescriptor);
    }
    // Linux metadata is optional in restricted environments. OwnedFd prevents
    // descriptor reuse during validation. Never probe by reading/resetting it.
    let Ok(info) = info else {
        return Ok(None);
    };
    let field = |name| {
        info.lines()
            .find_map(|line| line.strip_prefix(name).map(str::trim))
    };
    if let Some(mode) = field("eventfd-semaphore:")
        && mode != "0"
    {
        return Err(CompletionError::NotificationDescriptor);
    }
    field("eventfd-id:")
        .map(|s| {
            s.parse()
                .map_err(|_| CompletionError::NotificationDescriptor)
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::completion::record::{COMPLETED, encode_peer_terminal, word};
    use crate::completion::*;
    use nixl_store_types::internal::*;
    use std::{collections::BTreeSet, os::fd::AsFd, sync::Arc};

    fn take(s: &CompletionMapping, pending: &mut VecDeque<u32>, budget: usize) -> Vec<RecordIndex> {
        let mut ready = Vec::new();
        assert_eq!(
            s.take(Direction::ToConnector, pending, &mut ready, budget)
                .unwrap()
                .count(),
            ready.len()
        );
        ready
    }
    fn ready(c: &mut ConnectorRecords, budget: usize) -> Vec<RecordIndex> {
        let mut ready = Vec::new();
        assert_eq!(
            c.take_ready(&mut ready, budget).unwrap().count(),
            ready.len()
        );
        ready
    }
    fn table(capacity: u32) -> Arc<CompletionMapping> {
        // SAFETY: bitmap tests only publish hints and never touch record payloads.
        unsafe {
            CompletionMapping::new_table(IpcSessionId::new(1), capacity, new_events().unwrap())
                .unwrap()
        }
    }
    fn events() -> [OwnedFd; 2] {
        new_events().unwrap()
    }
    /// Both roles over one file. `broken` replaces only the wakeup descriptor
    /// its writer uses; record publication and bitmap writes remain real, so
    /// these tests catch a lost post-publication phase token.
    fn roles(broken: Option<Direction>) -> (ConnectorRecords, PeerRecords) {
        let mut peer_events = events();
        let mut connector_events = peer_events
            .each_ref()
            .map(|fd| rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap());
        let bad = || -> OwnedFd { std::fs::File::open("/proc/self/status").unwrap().into() };
        match broken {
            Some(Direction::ToConnector) => peer_events[0] = bad(),
            Some(Direction::ToPeer) => connector_events[1] = bad(),
            _ => {}
        }
        // SAFETY: one serialized writer per role; the fixture never forks.
        unsafe {
            let p = CompletionMapping::new_table(IpcSessionId::new(1), 1, peer_events).unwrap();
            let fd = rustix::io::dup(p.as_fd()).unwrap();
            let c = CompletionMapping::open_table(fd, connector_events, IpcSessionId::new(1), 1)
                .unwrap();
            (ConnectorRecords::new(c), PeerRecords::new(p))
        }
    }
    #[test]
    fn unavailable_metadata_does_not_reject_valid_descriptor_flags() {
        for kind in [
            std::io::ErrorKind::NotFound,
            std::io::ErrorKind::PermissionDenied,
        ] {
            let info = std::array::from_fn(|_| Err(std::io::Error::from(kind)));
            assert!(validate_events(&events(), info).is_ok());
            assert!(
                validate_events(
                    &events(),
                    [
                        Err(std::io::Error::from(kind)),
                        Ok("eventfd-id: 17\n".into())
                    ],
                )
                .is_ok()
            );
            assert!(
                validate_events(
                    &events(),
                    [
                        Ok("eventfd-id: 17\n".into()),
                        Err(std::io::Error::from(kind))
                    ],
                )
                .is_ok()
            );
        }
    }
    #[test]
    fn missing_metadata_fields_are_independently_optional() {
        for (first, second) in [
            ("", ""),
            ("pos:\t0\nflags:\t02004002\n", ""),
            ("eventfd-id: 17\n", ""),
            ("", "eventfd-id: 17\n"),
            ("eventfd-semaphore: 0\n", "eventfd-semaphore: 0\n"),
            ("eventfd-id: 17\n", "eventfd-id: 18\n"),
        ] {
            assert!(validate_events(&events(), [Ok(first.into()), Ok(second.into())]).is_ok());
        }
    }
    #[test]
    fn known_invalid_metadata_is_rejected_with_other_fields_missing() {
        for invalid in [
            "eventfd-semaphore: 1\n",
            "eventfd-semaphore: invalid\n",
            "eventfd-id: invalid\n",
            "eventfd-id: -1\n",
            "eventfd-id: 18446744073709551616\n",
        ] {
            for info in [
                [Ok(invalid.into()), Ok(String::new())],
                [Ok(String::new()), Ok(invalid.into())],
            ] {
                assert!(matches!(
                    validate_events(&events(), info),
                    Err(CompletionError::NotificationDescriptor)
                ));
            }
        }
    }
    #[test]
    fn known_equal_counter_identities_are_rejected_without_semaphore_metadata() {
        let [first, _second] = events();
        let alias = rustix::io::fcntl_dupfd_cloexec(&first, 0).unwrap();
        assert!(matches!(
            validate_events(
                &[first, alias],
                [Ok("eventfd-id: 17\n".into()), Ok("eventfd-id: 17\n".into())],
            ),
            Err(CompletionError::NotificationDescriptor)
        ));
    }
    #[test]
    fn mandatory_flags_are_rejected_without_metadata() {
        for flags in [EventfdFlags::CLOEXEC, EventfdFlags::NONBLOCK] {
            let mut events = events();
            events[0] = eventfd(0, flags).unwrap();
            assert!(matches!(
                validate_events(
                    &events,
                    std::array::from_fn(|_| Err(std::io::ErrorKind::PermissionDenied.into())),
                ),
                Err(CompletionError::NotificationDescriptor)
            ));
        }
        let mut events = events();
        events[0] = rustix::fs::open(
            "/dev/null",
            rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NONBLOCK | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .unwrap();
        assert!(matches!(
            validate_events(
                &events,
                std::array::from_fn(|_| Err(std::io::ErrorKind::PermissionDenied.into())),
            ),
            Err(CompletionError::NotificationDescriptor)
        ));
    }
    /// Clears O_NONBLOCK on the open file description of `fd`, which both
    /// endpoints share.
    fn clear_nonblock(fd: &OwnedFd) {
        let flags = rustix::fs::fcntl_getfl(fd).unwrap();
        rustix::fs::fcntl_setfl(fd, flags.difference(rustix::fs::OFlags::NONBLOCK)).unwrap();
    }
    /// Runs `take` on another thread. If it has not returned after two
    /// seconds, rings `wake` to free the thread and fails.
    fn returns_at_once<T: Send + 'static>(
        wake: OwnedFd,
        take: impl FnOnce() -> T + Send + 'static,
    ) -> T {
        let (sender, receiver) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || sender.send(take()).unwrap());
        match receiver.recv_timeout(std::time::Duration::from_secs(2)) {
            Ok(taken) => {
                thread.join().unwrap();
                taken
            }
            Err(_) => {
                rustix::io::write(&wake, &1_u64.to_ne_bytes()).unwrap();
                thread.join().unwrap();
                panic!("take_ready blocked on a zero counter");
            }
        }
    }
    #[test]
    fn a_cleared_nonblock_flag_does_not_block_take_ready() {
        let (mut c, mut p) = roles(None);
        let to_peer = &c.mapping().events[Direction::ToPeer];
        let to_connector = &p.mapping().events[Direction::ToConnector];
        clear_nonblock(to_peer);
        clear_nonblock(to_connector);
        let wake_peer = rustix::io::fcntl_dupfd_cloexec(to_peer, 0).unwrap();
        let wake_connector = rustix::io::fcntl_dupfd_cloexec(to_connector, 0).unwrap();
        let ring = |fd: &OwnedFd| rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap();

        // NSClient's side: a zero counter, then one ready record.
        let (mut p, taken) = returns_at_once(ring(&wake_peer), move || {
            let mut ready = Vec::new();
            let taken = p.take_ready(&mut ready, 4).unwrap();
            (p, (taken, ready))
        });
        assert_eq!(taken, (Taken::Drained(0), vec![]));
        c.mapping()
            .publish(Direction::ToPeer, RecordIndex::new(0))
            .unwrap();
        let (_p, taken) = returns_at_once(wake_peer, move || {
            let mut ready = Vec::new();
            let taken = p.take_ready(&mut ready, 4).unwrap();
            (p, (taken, ready))
        });
        assert_eq!(taken, (Taken::Drained(1), vec![RecordIndex::new(0)]));

        // The connector's side resets its eventfd the same way.
        let (c, taken) = returns_at_once(ring(&wake_connector), move || {
            let mut ready = Vec::new();
            let taken = c.take_ready(&mut ready, 4).unwrap();
            (c, (taken, ready))
        });
        assert_eq!(taken, (Taken::Drained(0), vec![]));
        drop((c, wake_connector));
    }
    #[test]
    fn signal_after_counter_reset_remains_readable_after_claim() {
        let s = table(65);
        let mut pending = VecDeque::with_capacity(65);
        s.publish(Direction::ToConnector, RecordIndex::new(0))
            .unwrap();
        s.reset(Direction::ToConnector).unwrap();
        // Writer runs precisely between the reader's reset and bitmap claim.
        s.publish(Direction::ToConnector, RecordIndex::new(64))
            .unwrap();
        s.claim(Direction::ToConnector, &mut pending).unwrap();
        assert_eq!(pending, VecDeque::from([0, 64]));
        pending.clear();
        let mut counter = [0; 8];
        assert_eq!(
            rustix::io::read(&s.events[Direction::ToConnector], &mut counter).unwrap(),
            8
        );
        assert_eq!(u64::from_ne_bytes(counter), 1);
        assert!(take(&s, &mut pending, 2).is_empty());
    }
    #[test]
    fn publications_ring_once_per_unclaimed_summary_bit() {
        let s = table(4097);
        let counter = || {
            let mut counter = [0; 8];
            match rustix::io::read(&s.events[Direction::ToConnector], &mut counter) {
                Ok(8) => u64::from_ne_bytes(counter),
                Err(Errno::AGAIN) => 0,
                other => panic!("{other:?}"),
            }
        };
        // Indices 0, 1 and 63 share record word 0; 64 is word 1 in the same
        // summary group. 4096 is in another summary word.
        for index in [0, 1, 63, 64] {
            s.publish(Direction::ToConnector, RecordIndex::new(index))
                .unwrap();
        }
        assert_eq!(counter(), 2, "word 0 and word 1 each set a summary bit");
        s.publish(Direction::ToConnector, RecordIndex::new(4096))
            .unwrap();
        assert_eq!(counter(), 1);
        let mut pending = VecDeque::with_capacity(4097);
        assert_eq!(take(&s, &mut pending, 8).len(), 5);
        // The claim cleared the summary bits, so the next edge rings again.
        s.publish(Direction::ToConnector, RecordIndex::new(1))
            .unwrap();
        s.publish(Direction::ToConnector, RecordIndex::new(2))
            .unwrap();
        assert_eq!(counter(), 1);
    }
    #[test]
    fn concurrent_setters_and_clearing_reader_preserve_every_index() {
        let s = table(4097);
        let gate = Arc::new(std::sync::Barrier::new(5));
        let mut writers = Vec::new();
        for lane in 0..4 {
            let s = Arc::clone(&s);
            let gate = Arc::clone(&gate);
            writers.push(std::thread::spawn(move || {
                gate.wait();
                for index in (lane..4097).step_by(4) {
                    s.publish(Direction::ToConnector, RecordIndex::new(index))
                        .unwrap();
                    std::thread::yield_now();
                }
            }));
        }
        gate.wait();
        let mut pending = VecDeque::with_capacity(4097);
        let mut seen = BTreeSet::new();
        while seen.len() < 4097 {
            if pending.is_empty() {
                let mut poll = [rustix::event::PollFd::new(
                    &s.events[Direction::ToConnector],
                    rustix::event::PollFlags::IN,
                )];
                let timeout = rustix::event::Timespec {
                    tv_sec: 5,
                    tv_nsec: 0,
                };
                assert_eq!(
                    rustix::event::poll(&mut poll, Some(&timeout)).unwrap(),
                    1,
                    "lost wakeup"
                );
            }
            for index in take(&s, &mut pending, 13) {
                assert!(seen.insert(index.get()), "duplicate claimed index");
            }
        }
        for writer in writers {
            writer.join().unwrap();
        }
        assert_eq!(seen, (0..4097).collect());
    }
    #[test]
    fn saturation_and_empty_summary_hints_are_harmless() {
        let s = table(65);
        rustix::io::write(
            &s.events[Direction::ToConnector],
            &(u64::MAX - 1).to_ne_bytes(),
        )
        .unwrap();
        // write(1) gets EAGAIN: the already-readable counter covers this bit.
        s.publish(Direction::ToConnector, RecordIndex::new(64))
            .unwrap();
        let mut pending = VecDeque::with_capacity(65);
        assert_eq!(take(&s, &mut pending, 1), vec![RecordIndex::new(64)]);
        // A late summary setter can legitimately point at an already-taken word.
        s.summary_word(Direction::ToConnector, 0)
            .fetch_or(2, Ordering::Release);
        assert!(take(&s, &mut pending, 1).is_empty());
    }
    #[test]
    fn corrupt_bitmap_closes_the_role() {
        let (mut c, _p) = roles(None);
        // A peer sets a record bit past capacity 1, and its summary bit.
        c.mapping()
            .record_word(Direction::ToConnector, 0)
            .fetch_or(0b10, Ordering::Release);
        c.mapping()
            .summary_word(Direction::ToConnector, 0)
            .fetch_or(1, Ordering::Release);
        let mut ready = Vec::new();
        assert!(matches!(
            c.take_ready(&mut ready, 1),
            Err(CompletionError::Encoding)
        ));
        assert!(matches!(
            c.take_ready(&mut ready, 1),
            Err(CompletionError::AttachmentClosed)
        ));
        assert!(matches!(
            c.prepare(RecordIndex::new(0), CompletionKind::Clear),
            Err(CompletionError::AttachmentClosed)
        ));
    }
    #[test]
    fn eintr_keeps_the_reader_open_but_notification_faults_propagate() {
        assert!(!closes_reader(&CompletionError::Io(Errno::INTR)));
        assert!(closes_reader(&CompletionError::Io(Errno::BADF)));
        assert!(closes_reader(&CompletionError::Encoding));
        let (c, _p) = roles(Some(Direction::ToPeer));
        assert!(
            c.mapping()
                .publish(Direction::ToPeer, RecordIndex::new(0))
                .is_err()
        );
    }
    #[test]
    fn terminal_published_before_hint_failure_is_directly_observable() {
        let (mut c, mut p) = roles(None);
        let a = c
            .prepare(RecordIndex::new(0), CompletionKind::Clear)
            .unwrap();
        let (a, _) = c.dispatch(a).unwrap();
        let identity = a.assignment();
        let accepted = p.accept(identity, CompletionKind::Clear).unwrap();
        drop(accepted);
        let terminal = early().result(CompletionKind::Clear);
        let r = p.mapping().record(identity.index).unwrap();
        // SAFETY: controlled crash window: sole peer writer, no old access,
        // terminal payload precedes Completed. Neither bitmap is touched.
        unsafe {
            r.terminal.get().write(
                encode_peer_terminal(CompletionKind::Clear, PeerTerminal::Result(terminal))
                    .unwrap(),
            );
        }
        r.state.store(word(identity, COMPLETED), Ordering::Release);
        drop(p);
        assert!(ready(&mut c, 1).is_empty());
        let AssignedPoll::Completed(end) = c.poll_assigned(a).unwrap() else {
            panic!("missing terminal")
        };
        assert_eq!(end.result(), terminal);
        c.retire(end).unwrap();
    }
    fn grant() -> BufferGrant {
        BufferGrant {
            reference: IpcBufferRef::new(RegionId::new(1), 0, 17, PoolEpoch::new(1)),
            direction: BufferDirection::FromStore,
        }
    }
    fn early() -> EarlyTerminal {
        EarlyTerminal::Success(CompletionMetadata::None)
    }
    fn delivered() -> StoreTerminal {
        StoreTerminal::Success(CompletionMetadata::Length(17))
    }
    fn assigned(c: &mut ConnectorRecords, kind: CompletionKind) -> (Assigned, Option<CopyCancel>) {
        let prepared = c.prepare(RecordIndex::new(0), kind).unwrap();
        c.dispatch(prepared).unwrap()
    }
    fn queue(c: &mut ConnectorRecords, ready: Ready) -> (CopyPending, CopyWork) {
        c.queue_copy(
            ready,
            IpcRegionInfo::new(
                RegionId::new(1),
                IpcRegionKind::Local,
                17,
                PoolEpoch::new(1),
            ),
            17,
        )
        .unwrap()
    }
    #[test]
    fn grant_and_terminal_wakeup_failures_preserve_published_turns() {
        let (mut c, mut p) = roles(Some(Direction::ToConnector));
        let (a, _) = assigned(&mut c, CompletionKind::Get);
        let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
        let PublicationError::After {
            error: CompletionError::Io(_),
            published: waiting,
        } = p.publish_buffer(accepted, grant()).unwrap_err()
        else {
            panic!("grant was already published")
        };
        let AssignedPoll::Ready(ready) = c.poll_assigned(a).unwrap() else {
            panic!("grant not visible")
        };
        let (pending, work) = queue(&mut c, ready);
        // SAFETY: this fixture performs no actual data-buffer access.
        let report = unsafe { work.try_start().unwrap().finish(Ok(())) };
        let done = c.finish_copy(pending, report).unwrap();
        let CopyPoll::Succeeded(copy) = p.poll_copy(waiting).unwrap() else {
            panic!("copy not visible")
        };
        assert!(matches!(
            p.complete(copy, delivered()),
            Err(PublicationError::After {
                error: CompletionError::Io(_),
                published: ()
            })
        ));
        let DonePoll::Completed(end) = c.poll_done(done).unwrap() else {
            panic!("terminal not visible")
        };
        assert_eq!(
            end.result().metadata,
            CompletionMetadata::Length(17),
            "delivered GET length"
        );
        c.retire(end).unwrap();
    }
    #[test]
    fn early_terminal_wakeup_failure_still_allows_retirement() {
        let (mut c, mut p) = roles(Some(Direction::ToConnector));
        let (a, _) = assigned(&mut c, CompletionKind::Clear);
        let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
        assert!(matches!(
            p.complete_without_buffer(accepted, early()),
            Err(PublicationError::After {
                error: CompletionError::Io(_),
                published: ()
            })
        ));
        let AssignedPoll::Completed(end) = c.poll_assigned(a).unwrap() else {
            panic!("early terminal not visible")
        };
        c.retire(end).unwrap();
    }
    #[test]
    fn copy_wakeup_failure_returns_the_new_phase_for_both_finish_paths() {
        for mode in 0..3 {
            let (mut c, mut p) = roles(Some(Direction::ToPeer));
            let (a, cancel) = assigned(&mut c, CompletionKind::Get);
            let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
            let waiting = p.publish_buffer(accepted, grant()).unwrap();
            let AssignedPoll::Ready(ready) = c.poll_assigned(a).unwrap() else {
                panic!("grant not visible")
            };
            let error = if mode == 0 {
                match c
                    .finish_unstarted(ready, cancel.unwrap().exclude().unwrap())
                    .unwrap_err()
                {
                    PublicationError::After { error, published } => (error, published),
                    PublicationError::Before(_) => panic!("copy should have been published"),
                }
            } else {
                let (pending, work) = queue(&mut c, ready);
                let report = if mode == 1 {
                    // SAFETY: this fixture performs no actual data-buffer access.
                    unsafe { work.try_start().unwrap().finish(Ok(())) }
                } else {
                    let report = cancel.unwrap().exclude().unwrap();
                    assert!(work.try_start().is_none());
                    report
                };
                match c.finish_copy(pending, report).unwrap_err() {
                    PublicationError::After { error, published } => (error, published),
                    PublicationError::Before(_) => panic!("copy should have been published"),
                }
            };
            let (CompletionError::Io(_), done) = error else {
                panic!("lost published CopyDone")
            };
            match p.poll_copy(waiting).unwrap() {
                CopyPoll::Succeeded(copy) => {
                    assert_eq!(mode, 1);
                    p.complete(copy, delivered()).unwrap();
                }
                CopyPoll::NotSucceeded(copy) => {
                    assert_ne!(mode, 1);
                    assert_eq!(copy.outcome(), CopyOutcome::NotStarted);
                    p.release(copy).unwrap();
                }
                CopyPoll::Waiting(_) => panic!("copy not visible"),
            }
            let DonePoll::Completed(end) = c.poll_done(done).unwrap() else {
                panic!("terminal not visible")
            };
            c.retire(end).unwrap();
        }
    }
    #[test]
    fn rejected_grant_returns_input_and_does_not_notify() {
        let (mut c, mut p) = roles(None);
        let (a, _) = assigned(&mut c, CompletionKind::Get);
        let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
        let mut bad = grant();
        bad.direction = BufferDirection::ToStore;
        let PublicationError::Before(error) = p.publish_buffer(accepted, bad).unwrap_err() else {
            panic!("bad grant was published")
        };
        assert!(ready(&mut c, 1).is_empty());
        let AssignedPoll::Waiting(a) = c.poll_assigned(a).unwrap() else {
            panic!("rejected grant changed state")
        };
        let _waiting = p.publish_buffer(error.input, grant()).unwrap();
        assert_eq!(ready(&mut c, 1), vec![RecordIndex::new(0)]);
        assert!(matches!(
            c.poll_assigned(a).unwrap(),
            AssignedPoll::Ready(_)
        ));
    }
}
