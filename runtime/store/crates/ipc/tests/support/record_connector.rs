// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_ipc::completion::*;
use nixl_store_types::internal::*;
use std::collections::BTreeSet;
use std::os::fd::{BorrowedFd, OwnedFd};

pub fn readable(fd: BorrowedFd<'_>) {
    let mut poll = [rustix::event::PollFd::new(
        &fd,
        rustix::event::PollFlags::IN,
    )];
    let timeout = rustix::event::Timespec {
        tv_sec: 5,
        tv_nsec: 0,
    };
    assert_eq!(
        rustix::event::poll(&mut poll, Some(&timeout)).unwrap(),
        1,
        "notification timed out"
    );
}

/// A notification fixture, not the production socket handshake or connector.
/// It dispatches SizeQuery at index 64 (operation 1), then GET at index 0
/// (operation 2), and drives both from wakeups alone through an `Outstanding`
/// slab. NSClient may publish before a token is parked; the slab then hands the
/// token back for an immediate poll.
pub fn run(fds: Vec<OwnedFd>) {
    let mut fds = fds.into_iter();
    let table = fds.next().unwrap();
    let events = [fds.next().unwrap(), fds.next().unwrap()];
    // SAFETY: the parent keeps only the peer role; this process maps the table
    // once after exec as the sole connector.
    let mut c =
        unsafe { CompletionMapping::map_received(table, events, IpcSessionId::new(71), 65) }
            .unwrap();
    let mut waiting = Outstanding::<ConnectorWaiting>::new(65);
    // Tokens to poll now: returned by park after a missed wakeup, or taken by index.
    let mut now = Vec::new();
    let park = |waiting: &mut Outstanding<_>, now: &mut Vec<_>, token| {
        now.extend(waiting.park(token).unwrap());
    };
    for (index, kind) in [(64, CompletionKind::SizeQuery), (0, CompletionKind::Get)] {
        let prepared = c.prepare(RecordIndex::new(index), kind).unwrap();
        let (assigned, _) = c.dispatch(prepared).unwrap();
        park(&mut waiting, &mut now, assigned.into());
    }
    let mut indices = Vec::new();
    let mut completed = BTreeSet::new();
    let mut copied = false;
    let mut sleep = true;
    while completed.len() < 2 {
        if now.is_empty() {
            if sleep {
                readable(c.notification_fd());
            }
            sleep = matches!(c.take_ready(&mut indices, 1).unwrap(), Taken::Drained(_));
            now.extend(indices.drain(..).filter_map(|index| waiting.take(index)));
        }
        while let Some(token) = now.pop() {
            match c.poll(token).unwrap() {
                ConnectorPoll::Waiting(token) => park(&mut waiting, &mut now, token),
                ConnectorPoll::Ready(ready) => {
                    assert!(!copied);
                    assert_eq!(ready.assignment().index, RecordIndex::new(0));
                    assert_eq!(ready.grant().unwrap().reference.length(), 17);
                    let (pending, work) = c
                        .queue_copy(
                            ready,
                            IpcRegionInfo::new(
                                RegionId::new(3),
                                IpcRegionKind::Local,
                                100,
                                PoolEpoch::new(8),
                            ),
                            17,
                        )
                        .unwrap();
                    // SAFETY: this fixture performs no data-buffer accesses.
                    let report = unsafe { work.try_start().unwrap().finish(Ok(())) };
                    let done = c.finish_copy(pending, report).unwrap();
                    park(&mut waiting, &mut now, done.into());
                    copied = true;
                }
                ConnectorPoll::Completed(end) => {
                    let index = end.assignment().index.get();
                    let expected = if index == 64 {
                        (CompletionKind::SizeQuery, CompletionMetadata::Length(909))
                    } else {
                        assert!(copied);
                        (CompletionKind::Get, CompletionMetadata::Length(17))
                    };
                    assert_eq!(end.result().status, CompletionStatus::Success);
                    assert_eq!((end.result().kind, end.result().metadata), expected);
                    assert!(completed.insert(index));
                    c.retire(end).unwrap();
                }
            }
        }
    }
    assert!(waiting.drain().next().is_none());
}
