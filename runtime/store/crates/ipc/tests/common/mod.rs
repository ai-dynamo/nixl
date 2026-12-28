// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Helpers shared by the integration tests. Each test crate uses a subset.
#![allow(dead_code)]

use nixl_store_ipc::SealedMemfd;
use nixl_store_ipc::attach::{ClientAttachment, accept};
use nixl_store_ipc::completion::{CompletionMapping, PeerRecords};
use nixl_store_types::api::{IdentifierLimits, Namespace};
use nixl_store_types::internal::{IpcRegionInfo, IpcRegionKind, IpcSessionId, PoolEpoch, RegionId};
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

pub const SESSION: IpcSessionId = IpcSessionId::new(21);

pub fn soon() -> Instant {
    Instant::now() + Duration::from_secs(10)
}

pub fn limits() -> IdentifierLimits {
    IdentifierLimits::new(64, 16)
}

pub fn namespace() -> Namespace {
    Namespace::try_new(b"tenant", limits()).unwrap()
}

pub fn regions() -> [(IpcRegionInfo, SealedMemfd); 2] {
    let region = |id, kind, length| {
        let info = IpcRegionInfo::new(RegionId::new(id), kind, length, PoolEpoch::INITIAL);
        (info, SealedMemfd::create(c"attach-region", length).unwrap())
    };
    [
        region(1, IpcRegionKind::Staging, 4096),
        region(2, IpcRegionKind::Local, 8192),
    ]
}

/// NSClient side: accepts, grants at most two records and offers `regions`.
pub fn serve(
    stream: UnixStream,
    regions: &[(IpcRegionInfo, SealedMemfd)],
) -> (ClientAttachment, PeerRecords) {
    let request = accept(stream, limits(), soon()).unwrap();
    assert_eq!(request.namespace(), &namespace());
    // SAFETY: each role is mapped once and used only through its API.
    let records = unsafe { CompletionMapping::create(SESSION, request.capacity().min(2)) }.unwrap();
    let offered: Vec<_> = regions.iter().map(|(info, memfd)| (*info, memfd)).collect();
    (request.offer(&records, &offered).unwrap(), records)
}

pub fn readable(fd: BorrowedFd<'_>, timeout: Duration) -> bool {
    let mut poll = [rustix::event::PollFd::new(
        &fd,
        rustix::event::PollFlags::IN,
    )];
    let timeout = rustix::event::Timespec::try_from(timeout).unwrap();
    rustix::event::poll(&mut poll, Some(&timeout)).unwrap() == 1
}
