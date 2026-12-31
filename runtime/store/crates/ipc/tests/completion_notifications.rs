// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]

use nixl_store_ipc::completion::*;
use nixl_store_types::internal::*;
use std::{
    collections::BTreeSet,
    os::fd::{AsFd, OwnedFd},
    time::{Duration, Instant},
};
mod support {
    #[path = "inherit.rs"]
    pub mod inherit;
    #[path = "record_connector.rs"]
    pub mod record_connector;
}
use support::{inherit, record_connector};

fn create(capacity: u32) -> PeerRecords {
    // SAFETY: exactly one view per role; all aliases use the completion helpers.
    unsafe { CompletionMapping::create(IpcSessionId::new(71), capacity).unwrap() }
}
fn events(p: &PeerRecords) -> [OwnedFd; 2] {
    p.mapping()
        .eventfds()
        .map(|fd| rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap())
}
/// Maps one attachment file once per role, as the two endpoints would.
fn roles(capacity: u32) -> (ConnectorRecords, PeerRecords) {
    let p = create(capacity);
    let fd = rustix::io::dup(p.mapping().as_fd()).unwrap();
    // SAFETY: the file is mapped once as the connector.
    let c = unsafe {
        CompletionMapping::map_received(fd, events(&p), IpcSessionId::new(71), capacity).unwrap()
    };
    (c, p)
}
fn dispatch(c: &mut ConnectorRecords, index: u32, kind: CompletionKind) -> Assigned {
    let prepared = c.prepare(RecordIndex::new(index), kind).unwrap();
    c.dispatch(prepared).unwrap().0
}
fn ready(c: &mut ConnectorRecords, budget: usize) -> Vec<RecordIndex> {
    let mut ready = Vec::new();
    assert_eq!(
        c.take_ready(&mut ready, budget).unwrap().count(),
        ready.len()
    );
    ready
}
fn clear() -> EarlyTerminal {
    EarlyTerminal::Success(CompletionMetadata::None)
}
fn complete_clear(c: &mut ConnectorRecords, a: Assigned) {
    let AssignedPoll::Completed(end) = c.poll_assigned(a).unwrap() else {
        panic!("missing terminal")
    };
    assert_eq!(end.result(), clear().result(CompletionKind::Clear));
    c.retire(end).unwrap();
}

#[test]
fn claimed_work_survives_small_and_zero_processing_budgets() {
    let (mut c, mut p) = roles(65);
    let mut active = Vec::new();
    for index in 0..65 {
        let a = dispatch(&mut c, index, CompletionKind::Clear);
        let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
        p.complete_without_buffer(accepted, clear()).unwrap();
        active.push(Some(a));
    }
    let mut batch = Vec::new();
    assert_eq!(c.take_ready(&mut batch, 0).unwrap(), Taken::More(0));
    assert!(c.has_pending_ready());
    let mut seen = BTreeSet::new();
    loop {
        let taken = c.take_ready(&mut batch, 3).unwrap();
        for index in batch.drain(..) {
            assert!(seen.insert(index.get()));
            let a = active[index.get() as usize].take().unwrap();
            complete_clear(&mut c, a);
        }
        if taken == Taken::Drained(2) {
            break;
        }
        assert_eq!(taken, Taken::More(3));
    }
    assert_eq!(seen.len(), 65);
    assert!(!c.has_pending_ready());
    assert_eq!(c.take_ready(&mut batch, 3).unwrap(), Taken::Drained(0));
}

#[test]
fn delayed_hint_is_checked_against_the_current_assignment() {
    let (mut c, mut p) = roles(1);
    let old = dispatch(&mut c, 0, CompletionKind::Clear);
    let old_identity = old.assignment();
    let accepted = p.accept(old_identity, CompletionKind::Clear).unwrap();
    p.complete_without_buffer(accepted, clear()).unwrap();
    // Direct polling also works before the old hint is drained.
    complete_clear(&mut c, old);
    let next = dispatch(&mut c, 0, CompletionKind::Clear);
    let next_identity = next.assignment();
    assert_eq!(ready(&mut c, 1), vec![next_identity.index]);
    let AssignedPoll::Waiting(next) = c.poll_assigned(next).unwrap() else {
        panic!("stale hint advanced new assignment")
    };
    assert!(p.accept(old_identity, CompletionKind::Clear).is_err());
    let accepted = p.accept(next_identity, CompletionKind::Clear).unwrap();
    p.complete_without_buffer(accepted, clear()).unwrap();
    assert_eq!(ready(&mut c, 1), vec![next_identity.index]);
    complete_clear(&mut c, next);
}

#[test]
fn record_and_summary_word_boundaries_share_the_completion_mapping() {
    let (mut c, mut p) = roles(4097);
    let wanted = [0, 63, 64, 4095, 4096];
    for index in wanted {
        let a = dispatch(&mut c, index, CompletionKind::Clear);
        let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
        p.complete_without_buffer(accepted, clear()).unwrap();
    }
    let mut seen = BTreeSet::new();
    loop {
        let batch = ready(&mut c, 2);
        if batch.is_empty() {
            break;
        }
        seen.extend(batch.into_iter().map(RecordIndex::get));
    }
    assert_eq!(seen, wanted.into_iter().collect());
}

#[test]
fn received_eventfds_with_wrong_flags_or_kind_are_rejected() {
    use rustix::event::{EventfdFlags as F, eventfd};
    let p = create(1);
    let receive = |events| {
        let fd = rustix::io::dup(p.mapping().as_fd()).unwrap();
        // SAFETY: each attempt is rejected before any role exists.
        unsafe { CompletionMapping::map_received(fd, events, IpcSessionId::new(71), 1) }
    };
    for flags in [F::CLOEXEC, F::NONBLOCK] {
        let a = eventfd(0, flags).unwrap();
        let b = eventfd(0, F::CLOEXEC | F::NONBLOCK).unwrap();
        assert!(matches!(
            receive([a, b]),
            Err(CompletionError::NotificationDescriptor)
        ));
    }
    // Identity and semaphore checks have deterministic metadata fixtures in
    // notify.rs. This public-API check also works without optional procfs data.
    let wrong = rustix::io::fcntl_dupfd_cloexec(p.mapping().as_fd(), 0).unwrap();
    let event = eventfd(0, F::CLOEXEC | F::NONBLOCK).unwrap();
    assert!(receive([wrong, event]).is_err());
}

/// The parent acts as the peer; the same test, re-executed, is the connector.
#[test]
fn exec_connector_publishes_and_acquires_real_shared_records() {
    const FDS: &str = "NSC_RECORD_CONNECTOR_FDS";
    if let Some(fds) = inherit::child(FDS) {
        return record_connector::run(fds);
    }
    let mut p = create(65);
    let table = rustix::io::dup(p.mapping().as_fd()).unwrap();
    let [to_connector, to_peer] = events(&p);
    let child = inherit::rerun(
        "exec_connector_publishes_and_acquires_real_shared_records",
        FDS,
        vec![table, to_connector, to_peer],
    )
    .stdout(std::process::Stdio::piped())
    .spawn()
    .unwrap();
    let assignment = |index, operation| Assignment {
        session: IpcSessionId::new(71),
        operation: IpcOperationId::new(operation),
        index: RecordIndex::new(index),
    };
    // The socket would carry these; here the child mints them in this order.
    let size = assignment(64, 1);
    let get = assignment(0, 2);
    let mut accept = |a, kind| {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match p.accept(a, kind) {
                Ok(accepted) => return accepted,
                Err(CompletionError::AssignmentMismatch) => {}
                Err(error) => panic!("accept failed: {error}"),
            }
            assert!(Instant::now() < deadline, "Assigned deadline");
            std::thread::yield_now();
        }
    };
    let size = accept(size, CompletionKind::SizeQuery);
    let accepted = accept(get, CompletionKind::Get);
    p.complete_without_buffer(
        size,
        EarlyTerminal::Success(CompletionMetadata::Length(909)),
    )
    .unwrap();
    let waiting = p
        .publish_buffer(
            accepted,
            BufferGrant {
                reference: IpcBufferRef::new(RegionId::new(3), 24, 17, PoolEpoch::new(8)),
                direction: BufferDirection::FromStore,
            },
        )
        .unwrap();
    record_connector::readable(p.notification_fd());
    let mut ready = Vec::new();
    assert_eq!(p.take_ready(&mut ready, 1).unwrap(), Taken::Drained(1));
    assert_eq!(ready, vec![get.index]);
    let CopyPoll::Succeeded(done) = p.poll_copy(waiting).unwrap() else {
        panic!("missing successful CopyDone")
    };
    p.complete(done, StoreTerminal::Success(CompletionMetadata::Length(17)))
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    inherit::assert_ran(&output.stdout);
}

#[test]
fn older_pending_work_is_not_overtaken_by_reused_low_indices() {
    let (mut c, mut p) = roles(2);
    let low = dispatch(&mut c, 0, CompletionKind::Clear);
    let high = dispatch(&mut c, 1, CompletionKind::Clear);
    for a in [&low, &high] {
        let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
        p.complete_without_buffer(accepted, clear()).unwrap();
    }
    assert_eq!(ready(&mut c, 1), vec![RecordIndex::new(0)]);
    complete_clear(&mut c, low);
    let fresh = dispatch(&mut c, 0, CompletionKind::Clear);
    let accepted = p.accept(fresh.assignment(), CompletionKind::Clear).unwrap();
    p.complete_without_buffer(accepted, clear()).unwrap();
    // A repeated low-index stream must not starve the older pending index.
    assert_eq!(ready(&mut c, 1), vec![RecordIndex::new(1)]);
    complete_clear(&mut c, high);
    assert_eq!(ready(&mut c, 1), vec![RecordIndex::new(0)]);
    complete_clear(&mut c, fresh);
}

#[test]
fn wakeup_before_parking_hands_the_token_back() {
    let (mut c, mut p) = roles(2);
    let mut waiting = Outstanding::<ConnectorWaiting>::new(2);
    let a = dispatch(&mut c, 1, CompletionKind::Clear);
    // NSClient completes before the connector parks the dispatched token.
    let accepted = p.accept(a.assignment(), CompletionKind::Clear).unwrap();
    p.complete_without_buffer(accepted, clear()).unwrap();
    assert_eq!(ready(&mut c, 1), vec![RecordIndex::new(1)]);
    assert!(waiting.take(RecordIndex::new(1)).is_none());
    let token = waiting.park(a.into()).unwrap().expect("missed wakeup");
    let ConnectorPoll::Completed(end) = c.poll(token).unwrap() else {
        panic!("missing terminal")
    };
    c.retire(end).unwrap();
    // The miss is consumed: the next token parks and waits for its own wakeup.
    let next = dispatch(&mut c, 1, CompletionKind::Clear);
    let identity = next.assignment();
    assert!(waiting.park(next.into()).unwrap().is_none());
    assert!(ready(&mut c, 1).is_empty());
    let accepted = p.accept(identity, CompletionKind::Clear).unwrap();
    p.complete_without_buffer(accepted, clear()).unwrap();
    let [index] = ready(&mut c, 1)[..] else {
        panic!("one wakeup")
    };
    let token = waiting.take(index).expect("parked token");
    assert!(matches!(
        c.poll(token).unwrap(),
        ConnectorPoll::Completed(_)
    ));
}

#[test]
fn outstanding_rejects_a_second_token_and_drains_for_teardown() {
    let (mut c, _p) = roles(2);
    let mut waiting = Outstanding::<ConnectorWaiting>::new(2);
    let a = dispatch(&mut c, 0, CompletionKind::Clear);
    let identity = a.assignment();
    assert!(waiting.park(a.into()).unwrap().is_none());
    let (mut other, _q) = roles(2);
    let foreign = dispatch(&mut other, 0, CompletionKind::Clear);
    let Err(foreign) = waiting.park(foreign.into()) else {
        panic!("slot already holds a token")
    };
    assert_eq!(foreign.assignment().index, identity.index);
    let drained: Vec<_> = waiting.drain().map(|t| t.assignment()).collect();
    assert_eq!(drained, vec![identity]);
    assert!(waiting.take(identity.index).is_none());
}
