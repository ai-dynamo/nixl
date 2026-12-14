// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Deliberate wire faults, isolated from the peer's ordinary IPC path.
//! Offsets below are NSCOMP03 / ABI 3. Production connector code has no raw access.
use nixl_store_ipc::{
    SealedMemfd,
    completion::{Accepted, PeerRecords},
};
use nixl_store_types::internal::CompletionStatus;
use std::{
    os::fd::AsFd,
    sync::atomic::{AtomicU64, Ordering},
};
pub fn inject(
    records: &PeerRecords,
    good: Accepted,
    bad: Accepted,
    scenario: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let fd = rustix::io::dup(records.mapping().as_fd())?;
    let length = rustix::fs::fstat(&fd)?.st_size as u64;
    let file = SealedMemfd::from_received(fd, length)?;
    let map = file.map()?;
    let identity = good.assignment();
    let bad = bad.assignment();
    let n = records.mapping().capacity() as usize;
    assert!(n < 64);
    let offset = 64 + identity.index.get() as usize * 128;
    let (status, detail) = CompletionStatus::Success.to_wire();
    let mut terminal = [0_u8; 64];
    terminal[..2]
        .copy_from_slice(&(nixl_store_types::internal::CompletionKind::Clear as u16).to_le_bytes());
    terminal[2..4].copy_from_slice(&status.to_le_bytes());
    terminal[4..8].copy_from_slice(&detail.to_le_bytes());
    // SAFETY: the fixture owns both Accepted turns, exactly matching Assigned.
    // It writes good's immutable terminal before release, without a ready hint.
    // Other writes are aligned atomics and intentionally violate protocol validity.
    unsafe {
        let atomic = |offset| &*map.as_ptr().add(offset).cast::<AtomicU64>();
        assert_eq!(
            atomic(offset).load(Ordering::Acquire),
            identity.operation.get() << 3 | 1
        );
        map.as_ptr()
            .add(offset + 64)
            .copy_from_nonoverlapping(terminal.as_ptr(), 64);
        atomic(offset).store(identity.operation.get() << 3 | 4, Ordering::Release);
        if scenario != "close-unhinted" {
            let area = 64 + n * 128;
            let hint = if scenario == "record-fault" {
                atomic(64 + bad.index.get() as usize * 128)
                    .store(bad.operation.get() << 3 | 7, Ordering::Release);
                bad.index.get() as usize
            } else {
                n
            };
            atomic(area).fetch_or(1 << hint, Ordering::Release);
            atomic(area + 64).fetch_or(1, Ordering::Release);
            rustix::io::write(records.mapping().eventfds()[0], &1_u64.to_ne_bytes())?;
        }
    }
    Ok(())
}

pub struct RawGrant {
    mapping: nixl_store_ipc::SharedMapping,
    assignment: nixl_store_types::internal::Assignment,
}
pub fn publish_bad_grant(
    records: &PeerRecords,
    accepted: Accepted,
    grant: nixl_store_types::internal::BufferGrant,
) -> Result<RawGrant, Box<dyn std::error::Error>> {
    let assignment = accepted.assignment();
    let fd = rustix::io::dup(records.mapping().as_fd())?;
    let length = rustix::fs::fstat(&fd)?.st_size as u64;
    let mapping = SealedMemfd::from_received(fd, length)?.map()?;
    let n = records.mapping().capacity() as usize;
    assert!(n <= 64);
    let offset = 64 + assignment.index.get() as usize * 128;
    let r = grant.reference;
    let fields = [
        r.region_id().get(),
        r.offset(),
        r.length(),
        r.pool_epoch().get(),
        grant.direction as u64,
    ];
    let mut bytes = [0; 40];
    for (field, value) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(fields) {
        field.copy_from_slice(&value.to_le_bytes());
    }
    // SAFETY: sole peer writer owns matching Assigned; bad grant bytes precede
    // release BufferReady. All hint/state accesses are aligned shared atomics.
    unsafe {
        let atomic = |offset| &*mapping.as_ptr().add(offset).cast::<AtomicU64>();
        assert_eq!(
            atomic(offset).load(Ordering::Acquire),
            assignment.operation.get() << 3 | 1
        );
        mapping
            .as_ptr()
            .add(offset + 24)
            .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        atomic(offset).store(assignment.operation.get() << 3 | 2, Ordering::Release);
        atomic(64 + n * 128).fetch_or(1 << assignment.index.get(), Ordering::Release);
        atomic(64 + n * 128 + 64).fetch_or(1, Ordering::Release);
        rustix::io::write(records.mapping().eventfds()[0], &1_u64.to_ne_bytes())?;
    }
    Ok(RawGrant {
        mapping,
        assignment,
    })
}
impl RawGrant {
    pub fn poll_not_started(&self) -> bool {
        let offset = 64 + self.assignment.index.get() as usize * 128;
        // SAFETY: state word is aligned. Only after acquiring matching CopyDone
        // may this fixture read the immutable connector-owned outcome bytes.
        unsafe {
            let state = &*self.mapping.as_ptr().add(offset).cast::<AtomicU64>();
            let state = state.load(Ordering::Acquire);
            if state == self.assignment.operation.get() << 3 | 2 {
                return false;
            }
            assert_eq!(state, self.assignment.operation.get() << 3 | 3);
            let bytes = self
                .mapping
                .as_ptr()
                .add(offset + 16)
                .cast::<[u8; 8]>()
                .read();
            assert_eq!(bytes, [3, 0, 0, 0, 0, 0, 0, 0]);
        }
        crate::event(format_args!(
            "COPY {} NotStarted",
            self.assignment.operation.get()
        ));
        true
    }
}

pub fn complete_unhinted_get(
    records: &PeerRecords,
    token: nixl_store_ipc::completion::CopySucceeded,
    length: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let assignment = token.assignment();
    assert_eq!(token.grant().reference.length(), length);
    assert_eq!(
        token.grant().direction,
        nixl_store_types::internal::BufferDirection::FromStore
    );
    let fd = rustix::io::dup(records.mapping().as_fd())?;
    let size = rustix::fs::fstat(&fd)?.st_size as u64;
    let mapping = SealedMemfd::from_received(fd, size)?.map()?;
    let offset = 64 + assignment.index.get() as usize * 128;
    let mut bytes = [0; 64];
    bytes[..2]
        .copy_from_slice(&(nixl_store_types::internal::CompletionKind::Get as u16).to_le_bytes());
    let (status, detail) = CompletionStatus::Success.to_wire();
    bytes[2..4].copy_from_slice(&status.to_le_bytes());
    bytes[4..8].copy_from_slice(&detail.to_le_bytes());
    bytes[8..16].copy_from_slice(&length.to_le_bytes());
    // SAFETY: CopySucceeded acquired matching CopyDone. This sole peer writer
    // owns the terminal bytes and publishes Completed before ending its turn.
    // This failing-session fixture deliberately omits the notification hint.
    unsafe {
        let state = &*mapping.as_ptr().add(offset).cast::<AtomicU64>();
        assert_eq!(
            state.load(Ordering::Acquire),
            assignment.operation.get() << 3 | 3
        );
        mapping
            .as_ptr()
            .add(offset + 64)
            .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        state.store(assignment.operation.get() << 3 | 4, Ordering::Release);
    }
    Ok(())
}
