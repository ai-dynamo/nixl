// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Barrier};

use nixl_store_types::api::{IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{FenceOwner, PoolEpoch, SlotGeneration, SlotId, SlotIndex};

use super::*;

const OWNER: PeerId = PeerId::new(1);
const REMOTE: PeerId = PeerId::new(2);
const LOCAL: AllocationAuthority = AllocationAuthority::NsClient;

fn object() -> ObjectId {
    let limits = IdentifierLimits::new(64, 64);
    ObjectId::new(
        Namespace::try_new(b"test", limits).unwrap(),
        Key::try_new(b"key", limits).unwrap(),
    )
}

fn slot(index: u64) -> SlotRef {
    SlotRef::new(
        SlotId::new(OWNER, SlotIndex::new(index)),
        PoolEpoch::INITIAL,
        SlotGeneration::INITIAL,
    )
}

fn requester(peer_id: PeerId) -> ClearRequester {
    ClearRequester {
        peer_id,
        rpc_session_id: RpcSessionId::new(peer_id.get()),
        request_seq: RequestSeq::new(7),
    }
}

fn start(handler: &ClearHandler, peer_id: PeerId) -> ClearAttempt {
    handler.start_clear(object(), requester(peer_id))
}

fn drain(slot_ref: SlotRef, authority: AllocationAuthority) -> DrainStarted {
    DrainStarted {
        object_id: object(),
        slot_ref,
        authority,
    }
}

fn answer(peer_id: PeerId, response: ClearResponse) -> ManagerOutbound {
    ManagerOutbound::ClearResponse {
        requester: requester(peer_id),
        response,
    }
}

fn release(slot_ref: SlotRef, authority: AllocationAuthority) -> ReadyRelease {
    ReadyRelease {
        slot_ref,
        authority,
    }
}

/// The fence a clear by `peer_id` installs: its owner is that clear request.
fn install(peer_id: PeerId, slot_ref: SlotRef) -> ManagerOutbound {
    let requester = requester(peer_id);
    let owner = FenceOwner::new(
        requester.peer_id,
        requester.rpc_session_id,
        requester.request_seq,
    );
    ManagerOutbound::InstallReadFence(InstallReadFence::new(
        owner,
        object(),
        slot_ref,
        ReadFenceKind::Hold,
    ))
}

fn resolve(slot_ref: SlotRef) -> ManagerOutbound {
    ManagerOutbound::DrainWithInvalidate(DrainWithInvalidate::new(object(), slot_ref))
}

fn step(message: ManagerOutbound, release: Option<ReadyRelease>) -> DrainStep {
    DrainStep {
        message: Some(message),
        release,
    }
}

// Global clears answer Completed, while an owner clearing its Local slot gets
// InvalidateLocally. Each path emits release only once.
#[test]
fn immediate_clear_cases_answer_and_release_once() {
    let handler = ClearHandler::default();
    let global = slot(0);
    let attempt = start(&handler, REMOTE);
    assert_eq!(
        handler.begin_drain(drain(global, AllocationAuthority::Manager)),
        DrainStep::default()
    );
    assert_eq!(
        handler.finish_clear(attempt, ClearDisposition::BindingInvalidated),
        Some(answer(REMOTE, ClearResponse::Completed))
    );
    assert_eq!(
        handler.manager_references_drained(global),
        Some(release(global, AllocationAuthority::Manager))
    );
    let local = slot(1);
    let attempt = start(&handler, OWNER);
    assert_eq!(
        handler.finish_clear(attempt, ClearDisposition::FenceRequired { slot_ref: local }),
        Some(install(OWNER, local))
    );
    assert_eq!(
        handler.begin_drain(drain(local, LOCAL)),
        step(
            answer(
                OWNER,
                ClearResponse::InvalidateLocally {
                    object_id: object(),
                    slot_ref: local,
                }
            ),
            None
        )
    );
    assert_eq!(
        handler.manager_references_drained(local),
        Some(release(local, LOCAL))
    );
}

// Cancelling an unpublished reservation completes the clear immediately and
// does not create a drain workflow.
#[test]
fn cancelled_reservation_answers_completed() {
    let handler = ClearHandler::default();
    let attempt = start(&handler, REMOTE);

    assert_eq!(
        handler.finish_clear(attempt, ClearDisposition::ReservationCancelled),
        Some(answer(REMOTE, ClearResponse::Completed))
    );
}

// A remote Local requester is answered on fence resolution, while slot release
// depends only on reader drain; either event may arrive first.
#[test]
fn remote_answer_and_release_are_independent() {
    for release_first in [true, false] {
        let handler = ClearHandler::default();
        let slot_ref = slot(10 + u64::from(release_first));
        let attempt = start(&handler, REMOTE);
        assert_eq!(
            handler.finish_clear(attempt, ClearDisposition::FenceRequired { slot_ref }),
            Some(install(REMOTE, slot_ref))
        );
        assert_eq!(
            handler.begin_drain(drain(slot_ref, LOCAL)),
            step(resolve(slot_ref), None)
        );

        if release_first {
            assert_eq!(
                handler.manager_references_drained(slot_ref),
                Some(release(slot_ref, LOCAL))
            );
        }
        assert_eq!(
            handler.fence_resolved(slot_ref),
            Some(answer(REMOTE, ClearResponse::Completed))
        );
        assert_eq!(handler.fence_resolved(slot_ref), None);
        if !release_first {
            assert_eq!(
                handler.manager_references_drained(slot_ref),
                Some(release(slot_ref, LOCAL))
            );
        }
    }
}

// A fence failure answers the held requester with the service's error exactly
// once, and leaves no workflow to drain.
#[test]
fn fence_failure_answers_the_requester_once() {
    let handler = ClearHandler::default();
    let slot_ref = slot(20);
    let attempt = start(&handler, REMOTE);
    assert_eq!(
        handler.finish_clear(attempt, ClearDisposition::FenceRequired { slot_ref }),
        Some(install(REMOTE, slot_ref))
    );
    let error = ClearRpcError::SessionExpired;
    assert_eq!(
        handler.fence_failed(slot_ref, error),
        Some(answer(REMOTE, ClearResponse::Rejected { error }))
    );
    assert_eq!(handler.fence_failed(slot_ref, error), None);
    assert!(handler.state.lock().unwrap().workflows.is_empty());
}

// A final reader release that arrives before workflow installation is retained
// and returned alongside the answer from begin_drain.
#[test]
fn reader_release_before_drain_is_returned_by_begin_drain() {
    let handler = ClearHandler::default();
    let slot_ref = slot(30);
    assert_eq!(handler.manager_references_drained(slot_ref), None);
    let attempt = start(&handler, REMOTE);
    assert_eq!(
        handler.begin_drain(drain(slot_ref, AllocationAuthority::Manager)),
        DrainStep {
            message: None,
            release: Some(release(slot_ref, AllocationAuthority::Manager)),
        }
    );
    assert_eq!(
        handler.finish_clear(attempt, ClearDisposition::BindingInvalidated),
        Some(answer(REMOTE, ClearResponse::Completed))
    );
}

// A Local drain with no clear requester still resolves the owner fence, but it
// does not wait for a requester response before release.
#[test]
fn requesterless_local_drain_does_not_wait_for_admission() {
    let handler = ClearHandler::default();
    let slot_ref = slot(40);
    assert_eq!(
        handler.begin_drain(drain(slot_ref, LOCAL)),
        step(resolve(slot_ref), None)
    );
    assert_eq!(
        handler.manager_references_drained(slot_ref),
        Some(release(slot_ref, LOCAL))
    );
    assert_eq!(handler.fence_resolved(slot_ref), None);
}

// Concurrent duplicate fence-resolution acknowledgements answer the requester
// at most once.
#[test]
fn concurrent_duplicate_fence_resolutions_are_one_shot() {
    let handler = Arc::new(ClearHandler::default());
    let slot_ref = slot(50);
    let attempt = start(&handler, REMOTE);
    assert_eq!(
        handler.finish_clear(attempt, ClearDisposition::FenceRequired { slot_ref }),
        Some(install(REMOTE, slot_ref))
    );
    assert_eq!(
        handler.begin_drain(drain(slot_ref, LOCAL)),
        step(resolve(slot_ref), None)
    );

    let barrier = Arc::new(Barrier::new(9));
    let resolutions: Vec<_> = (0..8)
        .map(|_| {
            let handler = Arc::clone(&handler);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                handler.fence_resolved(slot_ref)
            })
        })
        .collect();

    barrier.wait();
    assert_eq!(
        resolutions
            .into_iter()
            .filter_map(|thread| thread.join().unwrap())
            .count(),
        1
    );
    assert_eq!(
        handler.manager_references_drained(slot_ref),
        Some(release(slot_ref, LOCAL))
    );
}
