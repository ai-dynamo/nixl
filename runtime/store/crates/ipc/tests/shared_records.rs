// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]

use nixl_store_types::internal::AllocationSerial;
use std::os::fd::{AsFd, OwnedFd};
use std::time::{Duration, Instant};

use nixl_store_ipc::completion::*;
use nixl_store_types::internal::*;
#[path = "support/inherit.rs"]
mod inherit;

/// Maps one attachment file once per role, as the two endpoints would.
fn roles() -> (ConnectorRecords, PeerRecords) {
    // SAFETY: these tests keep exactly one serialized writer per role.
    unsafe {
        let p = CompletionMapping::create(IpcSessionId::new(9), 2).unwrap();
        let fd = rustix::io::dup(p.mapping().as_fd()).unwrap();
        let c = CompletionMapping::map_received(fd, events(&p), IpcSessionId::new(9), 2).unwrap();
        (c, p)
    }
}
/// The peer's eventfds as a connector receives them.
fn events(p: &PeerRecords) -> [OwnedFd; 2] {
    p.mapping()
        .eventfds()
        .map(|fd| rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap())
}
/// Unwraps a publishing step rejected before it changed shared state.
fn before<I: std::fmt::Debug, O: std::fmt::Debug>(
    error: PublicationError<I, O>,
) -> TransitionError<I> {
    match error {
        PublicationError::Before(error) => error,
        PublicationError::After { .. } => panic!("rejected publication changed state"),
    }
}
fn grant(length: u64) -> BufferGrant {
    BufferGrant {
        reference: IpcBufferRef::new(RegionId::new(3), 24, length, PoolEpoch::new(8)),
        direction: BufferDirection::FromStore,
    }
}
fn region() -> IpcRegionInfo {
    IpcRegionInfo::new(
        RegionId::new(3),
        IpcRegionKind::Local,
        1 << 20,
        PoolEpoch::new(8),
    )
}
fn result(kind: CompletionKind, length: u64) -> CompletionResult {
    CompletionResult {
        kind,
        status: CompletionStatus::Success,
        metadata: if kind == CompletionKind::Clear {
            CompletionMetadata::None
        } else {
            CompletionMetadata::Length(length)
        },
    }
}
fn early(kind: CompletionKind, length: u64) -> EarlyTerminal {
    EarlyTerminal::Success(result(kind, length).metadata)
}
fn delivered(length: u64) -> StoreTerminal {
    StoreTerminal::Success(CompletionMetadata::Length(length))
}
fn dispatch(
    c: &mut ConnectorRecords,
    index: u32,
    operation: u64,
    kind: CompletionKind,
) -> (Assigned, Option<CopyCancel>) {
    let prepared = c.prepare(RecordIndex::new(index), kind).unwrap();
    assert_eq!(
        prepared.assignment().operation,
        IpcOperationId::new(operation)
    );
    c.dispatch(prepared).unwrap()
}
fn ready(c: &mut ConnectorRecords, mut a: Assigned) -> Ready {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match c.poll_assigned(a).unwrap() {
            AssignedPoll::Ready(r) => return r,
            AssignedPoll::Waiting(next) => a = next,
            other => panic!("expected BufferReady, got {other:?}"),
        }
        assert!(Instant::now() < deadline, "BufferReady deadline");
        std::thread::yield_now();
    }
}
fn peer_done(p: &mut PeerRecords, mut w: WaitingCopy) -> CopyPoll {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match p.poll_copy(w).unwrap() {
            CopyPoll::Waiting(next) => w = next,
            done => return done,
        }
        assert!(Instant::now() < deadline, "CopyDone deadline");
        std::thread::yield_now();
    }
}
fn succeeded(p: &mut PeerRecords, w: WaitingCopy) -> CopySucceeded {
    match peer_done(p, w) {
        CopyPoll::Succeeded(done) => done,
        other => panic!("expected a successful copy, got {other:?}"),
    }
}
fn not_succeeded(p: &mut PeerRecords, w: WaitingCopy) -> CopyNotSucceeded {
    match peer_done(p, w) {
        CopyPoll::NotSucceeded(done) => done,
        other => panic!("expected a failed or unstarted copy, got {other:?}"),
    }
}
fn completed(c: &mut ConnectorRecords, mut done: CopyDone) -> Completed {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match c.poll_done(done).unwrap() {
            DonePoll::Completed(end) => return end,
            DonePoll::Waiting(next) => done = next,
        }
        assert!(Instant::now() < deadline, "Completed deadline");
        std::thread::yield_now();
    }
}
fn finish_success(c: &mut ConnectorRecords, r: Ready) -> CopyDone {
    let (pending, work) = c.queue_copy(r, region(), 1 << 20).unwrap();
    let started = work.try_start().unwrap();
    // SAFETY: the record tests do not access actual data buffers.
    let report = unsafe { started.finish(Ok(())) };
    c.finish_copy(pending, report).unwrap()
}
fn bytes(map: &CompletionMapping, offset: u64, length: usize) -> Vec<u8> {
    let mut data = vec![0; length];
    assert_eq!(rustix::io::pread(map, &mut data, offset).unwrap(), length);
    data
}
fn state(map: &CompletionMapping, index: u32) -> u64 {
    u64::from_le_bytes(
        bytes(map, 64 + u64::from(index) * 128, 8)
            .try_into()
            .unwrap(),
    )
}

#[test]
fn prepared_is_unpublished_and_abandon_consumes_counters() {
    let (mut c, mut p) = roles();
    for n in 1..=3 {
        let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Get).unwrap();
        let a = prepared.assignment();
        assert_eq!(a.operation.get(), n);
        assert_eq!(state(c.mapping(), 0), 0);
        assert!(p.accept(a, CompletionKind::Get).is_err());
        c.abandon(prepared).unwrap();
    }
    let (a, _) = dispatch(&mut c, 0, 4, CompletionKind::Clear);
    assert_eq!(a.assignment().operation.get(), 4);
    let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
    p.complete_without_buffer(accepted, early(CompletionKind::Clear, 0))
        .unwrap();
    let end = match c.poll_assigned(a).unwrap() {
        AssignedPoll::Completed(end) => end,
        other => panic!("{other:?}"),
    };
    c.retire(end).unwrap();
    let old_word = state(c.mapping(), 0);
    let prepared = c
        .prepare(RecordIndex::new(0), CompletionKind::Clear)
        .unwrap();
    assert_eq!(state(c.mapping(), 0), old_word);
    assert!(
        p.accept(prepared.assignment(), CompletionKind::Clear)
            .is_err()
    );
    c.abandon(prepared).unwrap();
    assert_eq!(state(c.mapping(), 0), old_word);
}

#[test]
fn four_handoffs_keep_grant_and_terminal_separate() {
    let (mut c, mut p) = roles();
    let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    let identity = a.assignment();
    assert_eq!(state(c.mapping(), 0), 9);
    let accepted = p.accept(identity, CompletionKind::Get).unwrap();
    let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
    assert_eq!(state(c.mapping(), 0), 10);
    let saved_grant = bytes(c.mapping(), 64 + 24, 40);
    let r = ready(&mut c, a);
    assert_eq!(r.grant().unwrap(), grant(17));
    let done = finish_success(&mut c, r);
    assert_eq!(state(c.mapping(), 0), 11);
    let peer_copy = succeeded(&mut p, waiting);
    p.complete(peer_copy, delivered(17)).unwrap();
    assert_eq!(state(c.mapping(), 0), 12);
    assert_eq!(bytes(c.mapping(), 64 + 24, 40), saved_grant);
    let end = completed(&mut c, done);
    let saved = end.result();
    c.retire(end).unwrap();
    let (a, _) = dispatch(&mut c, 0, 2, CompletionKind::SizeQuery);
    assert_eq!(a.assignment().operation.get(), 2);
    assert!(p.accept(identity, CompletionKind::Get).is_err());
    let accepted = p.accept(a.assignment(), CompletionKind::SizeQuery).unwrap();
    p.complete_without_buffer(accepted, early(CompletionKind::SizeQuery, 91))
        .unwrap();
    let end = match c.poll_assigned(a).unwrap() {
        AssignedPoll::Completed(end) => end,
        other => panic!("{other:?}"),
    };
    assert_eq!(end.result(), result(CompletionKind::SizeQuery, 91));
    c.retire(end).unwrap();
    assert_eq!(saved, result(CompletionKind::Get, 17));
}

#[test]
fn early_completion_has_no_copy_phase() {
    for (kind, terminal) in [
        (CompletionKind::Clear, early(CompletionKind::Clear, 0)),
        (
            CompletionKind::SizeQuery,
            early(CompletionKind::SizeQuery, 123456),
        ),
        (CompletionKind::Get, EarlyTerminal::Cancelled),
    ] {
        let (mut c, mut p) = roles();
        let (a, _) = dispatch(&mut c, 0, 1, kind);
        let accepted = p.accept(a.assignment(), kind).unwrap();
        p.complete_without_buffer(accepted, terminal).unwrap();
        assert_eq!(state(c.mapping(), 0), 12);
        let end = match c.poll_assigned(a).unwrap() {
            AssignedPoll::Completed(end) => end,
            other => panic!("{other:?}"),
        };
        assert_eq!(end.result(), terminal.result(kind));
        c.retire(end).unwrap();
    }
    // Copy kinds cannot succeed, fail a copy or skip one without a copy phase.
    for kind in [
        CompletionKind::Put,
        CompletionKind::Upsert,
        CompletionKind::Get,
    ] {
        let (mut c, mut p) = roles();
        let (a, _) = dispatch(&mut c, 0, 1, kind);
        let accepted = p.accept(a.assignment(), kind).unwrap();
        let success = EarlyTerminal::Success(if kind == CompletionKind::Get {
            CompletionMetadata::Length(17)
        } else {
            CompletionMetadata::Placement(nixl_store_types::api::PlacementDescriptor::new(
                SlotRef::new(
                    SegmentRef::new(
                        PeerId::new(1),
                        SegmentId::try_new(1, AllocationAuthority::NsClient).unwrap(),
                    ),
                    PoolEpoch::new(8),
                    AllocationSerial::new(1),
                ),
                0,
                17,
            ))
        });
        let error = p.complete_without_buffer(accepted, success).unwrap_err();
        let error = before(error);
        assert!(matches!(error.error, CompletionError::TerminalNotAllowed));
        assert_eq!(state(c.mapping(), 0), 9);
        p.complete_without_buffer(error.input, EarlyTerminal::Cancelled)
            .unwrap();
    }
}

#[test]
fn early_exclusion_waits_for_the_turn() {
    let (mut c, mut p) = roles();
    let (a, cancel) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    let report = cancel.unwrap().exclude().unwrap();
    assert_eq!(state(c.mapping(), 0), 9);
    let a = match c.poll_assigned(a).unwrap() {
        AssignedPoll::Waiting(a) => a,
        other => panic!("{other:?}"),
    };
    let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
    let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
    let r = ready(&mut c, a);
    let done = c.finish_unstarted(r, report).unwrap();
    let peer_copy = not_succeeded(&mut p, waiting);
    assert_eq!(peer_copy.outcome(), CopyOutcome::NotStarted);
    p.release(peer_copy).unwrap();
    let end = completed(&mut c, done);
    assert_eq!(end.result().status, CompletionStatus::NotStarted);
    c.retire(end).unwrap();

    let (a, cancel) = dispatch(&mut c, 0, 2, CompletionKind::Get);
    let old_report = cancel.unwrap().exclude().unwrap();
    let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
    p.complete_without_buffer(accepted, EarlyTerminal::Cancelled)
        .unwrap();
    let end = match c.poll_assigned(a).unwrap() {
        AssignedPoll::Completed(end) => end,
        other => panic!("{other:?}"),
    };
    c.retire(end).unwrap();
    let (a, cancel) = dispatch(&mut c, 0, 3, CompletionKind::Get);
    let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
    let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
    let r = ready(&mut c, a);
    let error = c.finish_unstarted(r, old_report).unwrap_err();
    let error = before(error);
    assert!(matches!(error.error, CompletionError::AssignmentMismatch));
    assert_eq!(state(c.mapping(), 0), 26);
    let (r, _) = error.input;
    let done = c
        .finish_unstarted(r, cancel.unwrap().exclude().unwrap())
        .unwrap();
    let copy = not_succeeded(&mut p, waiting);
    p.cancel_unstarted(copy).unwrap();
    let end = completed(&mut c, done);
    c.retire(end).unwrap();
}

#[test]
fn started_copy_blocks_early_completion() {
    let (mut c, mut p) = roles();
    let (a, cancel) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
    let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
    let r = ready(&mut c, a);
    let (pending, work) = c.queue_copy(r, region(), 17).unwrap();
    let started = work.try_start().unwrap();
    assert!(matches!(
        cancel.unwrap().exclude(),
        Err(ExcludeError::Started)
    ));
    let waiting = match p.poll_copy(waiting).unwrap() {
        CopyPoll::Waiting(waiting) => waiting,
        other => panic!("{other:?}"),
    };
    assert_eq!(state(c.mapping(), 0), 10);
    // SAFETY: this test performs no actual data access.
    let report = unsafe { started.finish(Err(CopyError::CallbackFailed)) };
    let done = c.finish_copy(pending, report).unwrap();
    let copy = not_succeeded(&mut p, waiting);
    assert_eq!(
        copy.outcome(),
        CopyOutcome::Failed(CopyError::CallbackFailed)
    );
    // Cancelled would hide a partly written GET destination.
    let error = p.cancel_unstarted(copy).unwrap_err();
    let error = before(error);
    assert!(matches!(error.error, CompletionError::TerminalNotAllowed));
    assert_eq!(state(c.mapping(), 0), 11);
    p.release(error.input).unwrap();
    let end = completed(&mut c, done);
    assert_eq!(
        end.result().status,
        CompletionStatus::CopyFailed(CopyDetail::CallbackFailed)
    );
    c.retire(end).unwrap();
}

#[test]
fn queued_exclusion_prevents_late_start() {
    let (mut c, mut p) = roles();
    let (a, cancel) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
    let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
    let r = ready(&mut c, a);
    let (pending, work) = c.queue_copy(r, region(), 17).unwrap();
    let report = cancel.unwrap().exclude().unwrap();
    let done = c.finish_copy(pending, report).unwrap();
    let copy = not_succeeded(&mut p, waiting);
    p.cancel_unstarted(copy).unwrap();
    let end = completed(&mut c, done);
    c.retire(end).unwrap();
    assert!(work.try_start().is_none());
}

#[test]
fn bad_grant_can_be_excluded_without_copy() {
    for (context, capacity) in [
        (
            IpcRegionInfo::new(
                RegionId::new(4),
                IpcRegionKind::Local,
                100,
                PoolEpoch::new(8),
            ),
            17,
        ),
        (
            IpcRegionInfo::new(
                RegionId::new(3),
                IpcRegionKind::Local,
                100,
                PoolEpoch::new(9),
            ),
            17,
        ),
        (
            IpcRegionInfo::new(
                RegionId::new(3),
                IpcRegionKind::Local,
                40,
                PoolEpoch::new(8),
            ),
            17,
        ),
        (region(), 16),
    ] {
        let (mut c, mut p) = roles();
        let (a, cancel) = dispatch(&mut c, 0, 1, CompletionKind::Get);
        let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
        let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
        let r = ready(&mut c, a);
        let error = c.queue_copy(r, context, capacity).unwrap_err();
        assert_eq!(state(c.mapping(), 0), 10);
        let done = c
            .finish_unstarted(error.input, cancel.unwrap().exclude().unwrap())
            .unwrap();
        let copy = not_succeeded(&mut p, waiting);
        p.cancel_unstarted(copy).unwrap();
        let end = completed(&mut c, done);
        c.retire(end).unwrap();
    }
}

#[test]
fn tokens_and_reports_reject_another_mapping_or_assignment() {
    let (mut c1, mut p1) = roles();
    let (mut c2, mut p2) = roles();
    let prepared = c1
        .prepare(RecordIndex::new(0), CompletionKind::Get)
        .unwrap();
    let error = c2.dispatch(prepared).unwrap_err();
    assert!(matches!(error.error, CompletionError::AssignmentMismatch));
    let (a1, cancel1) = c1.dispatch(error.input).unwrap();
    let (a2, cancel2) = dispatch(&mut c2, 0, 1, CompletionKind::Get);
    assert_eq!(a1.assignment(), a2.assignment());
    let accepted1 = p1.accept(a1.assignment(), CompletionKind::Get).unwrap();
    let error = p2.publish_buffer(accepted1, grant(17)).unwrap_err();
    let error = before(error);
    let w1 = p1.publish_buffer(error.input, grant(17)).unwrap();
    let accepted2 = p2.accept(a2.assignment(), CompletionKind::Get).unwrap();
    let w2 = p2.publish_buffer(accepted2, grant(17)).unwrap();
    let r1 = ready(&mut c1, a1);
    let r2 = ready(&mut c2, a2);
    let report1 = cancel1.unwrap().exclude().unwrap();
    let error = c2.finish_unstarted(r2, report1).unwrap_err();
    let error = before(error);
    assert!(matches!(error.error, CompletionError::AssignmentMismatch));
    assert_eq!(state(c2.mapping(), 0), 10);
    let (r2, report1) = error.input;
    let d1 = c1.finish_unstarted(r1, report1).unwrap();
    let d2 = c2
        .finish_unstarted(r2, cancel2.unwrap().exclude().unwrap())
        .unwrap();
    let done1 = not_succeeded(&mut p1, w1);
    p1.cancel_unstarted(done1).unwrap();
    let done2 = not_succeeded(&mut p2, w2);
    p2.cancel_unstarted(done2).unwrap();
    let end1 = completed(&mut c1, d1);
    let end2 = completed(&mut c2, d2);
    let error = c2.retire(end1).unwrap_err();
    c1.retire(error.input).unwrap();
    c2.retire(end2).unwrap();
}

#[test]
fn terminal_validation_preserves_credit() {
    let (mut c, mut p) = roles();
    let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
    let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
    let r = ready(&mut c, a);
    let done = finish_success(&mut c, r);
    let copy = succeeded(&mut p, waiting);
    // A successful GET copy fully wrote the destination: not Cancelled.
    let error = p.complete(copy, StoreTerminal::Cancelled).unwrap_err();
    let error = before(error);
    assert!(matches!(error.error, CompletionError::TerminalNotAllowed));
    let error = p.complete(error.input, delivered(18)).unwrap_err();
    let error = before(error);
    assert!(matches!(
        error.error,
        CompletionError::GetLengthMismatch {
            grant: 17,
            terminal: 18
        }
    ));
    assert_eq!(state(c.mapping(), 0), 11);
    assert!(matches!(
        c.prepare(RecordIndex::new(0), CompletionKind::Get),
        Err(CompletionError::RecordInUse)
    ));
    p.complete(error.input, delivered(17)).unwrap();
    let end = completed(&mut c, done);
    assert_eq!(end.result(), result(CompletionKind::Get, 17));
    c.retire(end).unwrap();
}

#[test]
fn independent_mappings_exchange_owned_snapshots() {
    let (mut c, mut p) = roles();
    let (a, _) = dispatch(&mut c, 1, 1, CompletionKind::SizeQuery);
    let accepted = p.accept(a.assignment(), CompletionKind::SizeQuery).unwrap();
    p.complete_without_buffer(accepted, early(CompletionKind::SizeQuery, 123456))
        .unwrap();
    let end = match c.poll_assigned(a).unwrap() {
        AssignedPoll::Completed(end) => end,
        other => panic!("{other:?}"),
    };
    assert_eq!(end.result(), result(CompletionKind::SizeQuery, 123456));
    c.retire(end).unwrap();
}

#[test]
fn layout_rejects_truncated_overflowing_and_incompatible_files() {
    let (_c, p) = roles();
    let map = p.mapping();
    let mut header = [0; 64];
    assert_eq!(rustix::io::pread(map.as_fd(), &mut header, 0).unwrap(), 64);
    assert_eq!(&header[..8], b"NSCOMP03");
    assert_eq!(&header[8..16], &[3, 0, 0, 0, 1, 0, 0, 0]);
    assert_eq!(&header[24..32], &[2, 0, 0, 0, 128, 0, 0, 0]);
    assert_eq!(&header[32..40], &[64, 2, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&header[48..56], &[64, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&header[56..64], &[192, 1, 0, 0, 0, 0, 0, 0]);
    let fd = rustix::io::dup(map.as_fd()).unwrap();
    assert!(matches!(
        // SAFETY: the mismatched header is rejected before any role exists.
        unsafe { CompletionMapping::map_received(fd, events(&p), IpcSessionId::new(8), 2) },
        Err(CompletionError::HeaderMismatch)
    ));
    assert!(matches!(
        // SAFETY: a zero capacity is rejected before any mapping exists.
        unsafe { CompletionMapping::create(IpcSessionId::new(9), 0) },
        Err(CompletionError::LayoutNotSupported)
    ));
    for offset in [0, 8, 12, 24, 28, 32, 40, 48, 56] {
        let mut malformed = header;
        malformed[offset..offset + 4].fill(255);
        assert!(
            // SAFETY: a malformed header is rejected before any role exists.
            unsafe {
                CompletionMapping::map_received(
                    sealed_file(&malformed, 576),
                    events(&p),
                    IpcSessionId::new(9),
                    2,
                )
            }
            .is_err()
        );
    }
    // Version 2 has the same layout but tags records with a reuse counter.
    let mut v2 = header;
    v2[..8].copy_from_slice(b"NSCOMP02");
    v2[8..12].copy_from_slice(&2_u32.to_le_bytes());
    assert!(
        // SAFETY: the file is rejected before any role exists.
        unsafe {
            CompletionMapping::map_received(
                sealed_file(&v2, 576),
                events(&p),
                IpcSessionId::new(9),
                2,
            )
        }
        .is_err()
    );
    let mut old = header;
    old[..8].copy_from_slice(b"NSCOMP01");
    old[8..12].copy_from_slice(&1_u32.to_le_bytes());
    old[28..32].copy_from_slice(&256_u32.to_le_bytes());
    for length in [576, 832] {
        assert!(
            // SAFETY: the file is rejected before any role exists.
            unsafe {
                CompletionMapping::map_received(
                    sealed_file(&old, length),
                    events(&p),
                    IpcSessionId::new(9),
                    2,
                )
            }
            .is_err()
        );
    }
    assert!(
        // SAFETY: the file is rejected before any role exists.
        unsafe {
            CompletionMapping::map_received(
                sealed_file(&header, 64),
                events(&p),
                IpcSessionId::new(9),
                2,
            )
        }
        .is_err()
    );
}
fn sealed_file(header: &[u8; 64], length: u64) -> OwnedFd {
    use rustix::fs::{MemfdFlags, SealFlags};
    let fd = rustix::fs::memfd_create(
        c"bad-completion",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )
    .unwrap();
    rustix::fs::ftruncate(&fd, length).unwrap();
    rustix::io::pwrite(&fd, header, 0).unwrap();
    rustix::fs::fcntl_add_seals(&fd, SealFlags::SHRINK | SealFlags::GROW | SealFlags::SEAL)
        .unwrap();
    fd
}

#[test]
fn assignment_validation_prevents_second_writers() {
    let (mut c, mut p) = roles();
    assert!(matches!(
        c.prepare(RecordIndex::new(2), CompletionKind::Get),
        Err(CompletionError::IndexOutOfRange {
            index: 2,
            capacity: 2
        })
    ));
    let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    assert!(matches!(
        c.prepare(RecordIndex::new(0), CompletionKind::Get),
        Err(CompletionError::RecordInUse)
    ));
    let next = c.prepare(RecordIndex::new(1), CompletionKind::Get).unwrap();
    assert_eq!(next.assignment().operation, IpcOperationId::new(2));
    c.abandon(next).unwrap();
    let mut wrong = a.assignment();
    wrong.session = IpcSessionId::new(10);
    assert!(p.accept(wrong, CompletionKind::Get).is_err());
    wrong = a.assignment();
    wrong.operation = IpcOperationId::new(99);
    assert!(p.accept(wrong, CompletionKind::Get).is_err());
    let _accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
}

#[test]
fn invalid_buffer_ranges_are_rejected_before_publication() {
    for (offset, length) in [(0, 0), (u64::MAX, 1), (u64::MAX - 1, 3)] {
        let (mut c, mut p) = roles();
        let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Get);
        let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
        let error = p
            .publish_buffer(
                accepted,
                BufferGrant {
                    reference: IpcBufferRef::new(
                        RegionId::new(3),
                        offset,
                        length,
                        PoolEpoch::new(8),
                    ),
                    direction: BufferDirection::FromStore,
                },
            )
            .unwrap_err();
        let error = before(error);
        assert!(matches!(error.error, CompletionError::Grant(_)));
        assert_eq!(state(c.mapping(), 0), 9);
        let waiting = p.publish_buffer(error.input, grant(17)).unwrap();
        let r = ready(&mut c, a);
        let done = finish_success(&mut c, r);
        let copy = succeeded(&mut p, waiting);
        p.complete(copy, delivered(17)).unwrap();
        let end = completed(&mut c, done);
        c.retire(end).unwrap();
    }
}

#[test]
fn dropping_a_handle_does_not_return_credit() {
    let (mut c, mut p) = roles();
    let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Clear);
    let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
    p.complete_without_buffer(accepted, early(CompletionKind::Clear, 0))
        .unwrap();
    let end = match c.poll_assigned(a).unwrap() {
        AssignedPoll::Completed(end) => end,
        other => panic!("{other:?}"),
    };
    drop(end);
    assert!(matches!(
        c.prepare(RecordIndex::new(0), CompletionKind::Clear),
        Err(CompletionError::RecordInUse)
    ));
}

#[test]
fn concurrent_roles_preserve_payloads_across_repeated_reuse() {
    let (mut c, mut p) = roles();
    let (send, receive) = std::sync::mpsc::channel::<Assignment>();
    let worker = std::thread::spawn(move || {
        for a in receive {
            let accepted = p.accept(a, CompletionKind::Get).unwrap();
            let waiting = p
                .publish_buffer(accepted, grant(a.operation.get()))
                .unwrap();
            let copy = succeeded(&mut p, waiting);
            p.complete(copy, delivered(a.operation.get())).unwrap();
            assert!(p.accept(a, CompletionKind::Get).is_err());
        }
    });
    let mut saved = Vec::new();
    for n in 1..=1000 {
        let (a, _) = dispatch(&mut c, 0, n, CompletionKind::Get);
        send.send(a.assignment()).unwrap();
        let r = ready(&mut c, a);
        assert_eq!(r.grant().unwrap(), grant(n));
        let done = finish_success(&mut c, r);
        let end = completed(&mut c, done);
        assert_eq!(end.result(), result(CompletionKind::Get, n));
        saved.push(end.result());
        c.retire(end).unwrap();
    }
    drop(send);
    worker.join().unwrap();
    assert_eq!(saved[0], result(CompletionKind::Get, 1));
    assert_eq!(saved[999], result(CompletionKind::Get, 1000));
}

#[test]
fn reports_reject_another_active_index() {
    let (mut c, mut p) = roles();
    let (a0, cancel0) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    let (a1, cancel1) = dispatch(&mut c, 1, 2, CompletionKind::Get);
    let accepted0 = p.accept(a0.assignment(), CompletionKind::Get).unwrap();
    let accepted1 = p.accept(a1.assignment(), CompletionKind::Get).unwrap();
    let waiting0 = p.publish_buffer(accepted0, grant(17)).unwrap();
    let waiting1 = p.publish_buffer(accepted1, grant(17)).unwrap();
    let ready0 = ready(&mut c, a0);
    let ready1 = ready(&mut c, a1);
    let error = c
        .finish_unstarted(ready1, cancel0.unwrap().exclude().unwrap())
        .unwrap_err();
    let error = before(error);
    assert!(matches!(error.error, CompletionError::AssignmentMismatch));
    assert_eq!(state(c.mapping(), 0), 10);
    assert_eq!(state(c.mapping(), 1), 2 << 3 | 2);
    let (ready1, report0) = error.input;
    let done0 = c.finish_unstarted(ready0, report0).unwrap();
    let done1 = c
        .finish_unstarted(ready1, cancel1.unwrap().exclude().unwrap())
        .unwrap();
    let copy0 = not_succeeded(&mut p, waiting0);
    p.cancel_unstarted(copy0).unwrap();
    let copy1 = not_succeeded(&mut p, waiting1);
    p.cancel_unstarted(copy1).unwrap();
    let end0 = completed(&mut c, done0);
    let end1 = completed(&mut c, done1);
    c.retire(end0).unwrap();
    c.retire(end1).unwrap();
}

struct ChildGuard(Option<std::process::Child>);
impl ChildGuard {
    fn check(&mut self) {
        if let Some(status) = self.0.as_mut().unwrap().try_wait().unwrap() {
            assert!(status.success(), "record child failed: {status}");
        }
    }
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// The parent acts as the peer; the same test, re-executed, is the connector.
#[test]
fn process_handoffs_and_reuse() {
    use std::process::Stdio;
    const EVENTS: &str = "NSC_RECORD_CHILD_EVENTS";
    if let Some(events) = inherit::child(EVENTS) {
        return record_child(events.try_into().unwrap());
    }
    // SAFETY: this process keeps the sole peer role; the child maps the fd
    // after exec as the sole connector.
    let mut p = unsafe { CompletionMapping::create(IpcSessionId::new(9), 2).unwrap() };
    let fd = rustix::io::dup(p.mapping().as_fd()).unwrap();
    let child = inherit::rerun("process_handoffs_and_reuse", EVENTS, events(&p).into())
        .stdin(Stdio::from(fd))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child = ChildGuard(Some(child));
    let mut old = None;
    for n in 1..=1001 {
        let a = Assignment {
            session: IpcSessionId::new(9),
            operation: IpcOperationId::new(n),
            index: RecordIndex::new(0),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        let accepted = loop {
            if let Some(old) = old {
                assert!(p.accept(old, CompletionKind::Get).is_err());
            }
            match p.accept(a, CompletionKind::Get) {
                Ok(accepted) => break accepted,
                Err(CompletionError::AssignmentMismatch) => {}
                Err(error) => panic!("accept failed: {error}"),
            }
            child.check();
            assert!(Instant::now() < deadline, "process Assigned deadline");
            std::thread::yield_now();
        };
        if n == 1001 {
            p.complete_without_buffer(accepted, EarlyTerminal::Cancelled)
                .unwrap();
        } else {
            let mut waiting = p.publish_buffer(accepted, grant(n)).unwrap();
            let copy = loop {
                match p.poll_copy(waiting).unwrap() {
                    CopyPoll::Succeeded(copy) => break copy,
                    CopyPoll::Waiting(next) => waiting = next,
                    other => panic!("expected a successful copy, got {other:?}"),
                }
                child.check();
                assert!(Instant::now() < deadline, "process CopyDone deadline");
                std::thread::yield_now();
            };
            p.complete(copy, delivered(n)).unwrap();
        }
        old = Some(a);
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.0.as_mut().unwrap().try_wait().unwrap().is_none() {
        assert!(Instant::now() < deadline, "record child exit deadline");
        std::thread::yield_now();
    }
    let output = child.0.take().unwrap().wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "child stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("record-child: 1001 handoffs"));
    inherit::assert_ran(&output.stdout);
}

/// The connector half of process_handoffs_and_reuse, in the re-executed child.
fn record_child(events: [OwnedFd; 2]) {
    let fd = rustix::io::dup(std::io::stdin().as_fd()).unwrap();
    // SAFETY: the parent keeps only the peer role; this new process maps the
    // explicit fd after exec as the sole connector.
    let mut c =
        unsafe { CompletionMapping::map_received(fd, events, IpcSessionId::new(9), 2).unwrap() };
    let mut saved = Vec::new();
    for n in 1..=1001 {
        let (mut a, _) = dispatch(&mut c, 0, n, CompletionKind::Get);
        let deadline = Instant::now() + Duration::from_secs(10);
        let end = loop {
            match c.poll_assigned(a).unwrap() {
                AssignedPoll::Waiting(next) => a = next,
                AssignedPoll::Completed(end) => {
                    assert_eq!(n, 1001);
                    break end;
                }
                AssignedPoll::Ready(r) => {
                    assert!(n <= 1000);
                    assert_eq!(r.grant().unwrap(), grant(n));
                    let done = finish_success(&mut c, r);
                    break completed(&mut c, done);
                }
            }
            assert!(Instant::now() < deadline, "child BufferReady deadline");
            std::thread::yield_now();
        };
        assert_eq!(
            end.result(),
            if n == 1001 {
                EarlyTerminal::Cancelled.result(CompletionKind::Get)
            } else {
                result(CompletionKind::Get, n)
            }
        );
        saved.push(end.result());
        c.retire(end).unwrap();
    }
    assert_eq!(saved[0], result(CompletionKind::Get, 1));
    assert_eq!(saved[999], result(CompletionKind::Get, 1000));
    println!("record-child: 1001 handoffs");
}

#[test]
fn an_unknown_store_outcome_reaches_the_connector() {
    let (mut c, mut p) = roles();
    let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Put);
    let accepted = p.accept(a.assignment(), CompletionKind::Put).unwrap();
    let to_store = BufferGrant {
        direction: BufferDirection::ToStore,
        ..grant(17)
    };
    let waiting = p.publish_buffer(accepted, to_store).unwrap();
    let r = ready(&mut c, a);
    let done = finish_success(&mut c, r);
    let copied = succeeded(&mut p, waiting);
    p.complete(copied, StoreTerminal::OutcomeUnknown).unwrap();
    assert_eq!(
        completed(&mut c, done).result(),
        CompletionResult {
            kind: CompletionKind::Put,
            status: CompletionStatus::OutcomeUnknown,
            metadata: CompletionMetadata::None,
        }
    );
}

#[test]
fn an_unsupported_request_is_refused_before_a_copy() {
    let (mut c, mut p) = roles();
    let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Clear);
    let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
    let refusal = EarlyTerminal::ResolveRefusal(RefusalDetail::Unsupported);
    p.complete_without_buffer(accepted, refusal).unwrap();
    let end = match c.poll_assigned(a).unwrap() {
        AssignedPoll::Completed(end) => end,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        end.result().status,
        CompletionStatus::ResolveRefusal(RefusalDetail::Unsupported)
    );
}

#[test]
fn a_put_refusal_and_contention_reach_the_connector_after_a_copy() {
    for (kind, terminal, expected) in [
        (
            CompletionKind::Put,
            StoreTerminal::ResolveRefusal(RefusalDetail::KeyAlreadyBound),
            CompletionStatus::ResolveRefusal(RefusalDetail::KeyAlreadyBound),
        ),
        (
            CompletionKind::Upsert,
            StoreTerminal::MutationContention,
            CompletionStatus::MutationContention,
        ),
    ] {
        let (mut c, mut p) = roles();
        let (a, _) = dispatch(&mut c, 0, 1, kind);
        let accepted = p.accept(a.assignment(), kind).unwrap();
        let to_store = BufferGrant {
            direction: BufferDirection::ToStore,
            ..grant(17)
        };
        let waiting = p.publish_buffer(accepted, to_store).unwrap();
        let r = ready(&mut c, a);
        let done = finish_success(&mut c, r);
        let copied = succeeded(&mut p, waiting);
        p.complete(copied, terminal).unwrap();
        assert_eq!(
            completed(&mut c, done).result(),
            CompletionResult {
                kind,
                status: expected,
                metadata: CompletionMetadata::None,
            }
        );
    }

    let (mut c, mut p) = roles();
    let (a, _) = dispatch(&mut c, 0, 1, CompletionKind::Get);
    let accepted = p.accept(a.assignment(), CompletionKind::Get).unwrap();
    let waiting = p.publish_buffer(accepted, grant(17)).unwrap();
    let r = ready(&mut c, a);
    let _done = finish_success(&mut c, r);
    let copied = succeeded(&mut p, waiting);
    let err = p
        .complete(
            copied,
            StoreTerminal::ResolveRefusal(RefusalDetail::MissingKey),
        )
        .unwrap_err();
    assert!(matches!(
        before(err).error,
        CompletionError::TerminalNotAllowed
    ));
}
