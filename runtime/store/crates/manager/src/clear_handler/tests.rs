// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Barrier, OnceLock};

use nixl_store_types::api::{IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{
    AllocationSerial, FenceOwner, FenceResolution, PeerId, PoolEpoch, ReadFenceKind, RequestSeq,
    ResolveReadFence, RpcSessionId, SegmentId, SegmentRef,
};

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
        SegmentRef::new(
            OWNER,
            SegmentId::try_new(1, AllocationAuthority::NsClient).unwrap(),
        ),
        PoolEpoch::INITIAL,
        AllocationSerial::new(index + 1),
    )
}

fn requester(peer_id: PeerId) -> RequestContext {
    RequestContext::new(
        peer_id,
        RpcSessionId::new(peer_id.get()),
        RequestSeq::new(7),
    )
}

fn object_ref() -> &'static ObjectId {
    static OBJECT: OnceLock<ObjectId> = OnceLock::new();
    OBJECT.get_or_init(object)
}

fn drain(slot_ref: SlotRef, kind: DrainKind) -> DrainStarted<'static> {
    DrainStarted {
        object_id: object_ref(),
        slot_ref,
        kind,
    }
}

fn answer(peer_id: PeerId, response: ClearResponse) -> ManagerOutbound {
    ManagerOutbound::ClearResponse {
        context: requester(peer_id),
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
fn install_request(peer_id: PeerId, slot_ref: SlotRef) -> InstallReadFence {
    InstallReadFence::new(
        requester(peer_id).into(),
        object(),
        slot_ref,
        ReadFenceKind::Remove,
    )
}

fn install(peer_id: PeerId, slot_ref: SlotRef) -> ManagerOutbound {
    ManagerOutbound::InstallReadFence(install_request(peer_id, slot_ref))
}

/// The resolve for the fence a clear by `peer_id` installed on `slot_ref`.
fn resolve(peer_id: PeerId, slot_ref: SlotRef, resolution: FenceResolution) -> ManagerOutbound {
    ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
        requester(peer_id).into(),
        object(),
        slot_ref,
        resolution,
    ))
}

fn collect_fence(
    handler: &ClearHandler,
    slot_ref: SlotRef,
    peer_id: PeerId,
    install: Option<InstallReadFence>,
) -> Vec<ManagerOutbound> {
    let mut out = Vec::new();
    handler.begin_fence(slot_ref, requester(peer_id), install, &mut |a| out.push(a));
    out
}

fn collect_drain(
    handler: &ClearHandler,
    event: DrainStarted<'_>,
) -> (Vec<ManagerOutbound>, Option<ReadyRelease>) {
    let mut out = Vec::new();
    let release = handler.begin_drain(event, &mut |a| out.push(a));
    (out, release)
}

// Global and Local clears release each slot once; a plain Local clear answers
// Completed on begin_drain because its InstallReadFence(Remove) already dropped
// the owner's entry.
#[test]
fn immediate_clear_cases_answer_and_release_once() {
    let handler = ClearHandler::default();
    let global = slot(0);
    assert_eq!(
        collect_drain(&handler, drain(global, DrainKind::Global)),
        (Vec::new(), None)
    );
    assert_eq!(
        handler.manager_references_drained(global),
        Some(release(global, AllocationAuthority::Manager))
    );
    let local = slot(1);
    assert_eq!(
        collect_fence(&handler, local, OWNER, Some(install_request(OWNER, local))),
        vec![install(OWNER, local)]
    );
    assert_eq!(
        collect_drain(&handler, drain(local, DrainKind::LocalAlreadyRemoved)),
        (vec![answer(OWNER, ClearResponse::Completed)], None)
    );
    assert_eq!(
        handler.manager_references_drained(local),
        Some(release(local, LOCAL))
    );
}

// A remote Local requester is answered when the drain starts, since its fence
// already removed the owner's entry. Slot release depends only on reader drain
// and may arrive before or after the owner's acknowledgement.
#[test]
fn remote_answer_and_release_are_independent() {
    for release_first in [true, false] {
        let handler = ClearHandler::default();
        let slot_ref = slot(10 + u64::from(release_first));
        assert_eq!(
            collect_fence(
                &handler,
                slot_ref,
                REMOTE,
                Some(install_request(REMOTE, slot_ref))
            ),
            vec![install(REMOTE, slot_ref)]
        );
        if release_first {
            assert_eq!(handler.manager_references_drained(slot_ref), None);
        }
        assert_eq!(
            collect_drain(&handler, drain(slot_ref, DrainKind::LocalAlreadyRemoved)),
            (
                vec![answer(REMOTE, ClearResponse::Completed)],
                release_first.then_some(release(slot_ref, LOCAL))
            )
        );
        if !release_first {
            assert_eq!(
                handler.manager_references_drained(slot_ref),
                Some(release(slot_ref, LOCAL))
            );
        }
        let mut resolved = Vec::new();
        handler.fence_resolved(OWNER, requester(REMOTE).into(), &mut |a| resolved.push(a));
        assert!(resolved.is_empty());
        assert!(handler.state.lock().unwrap().workflows.is_empty());
    }
}

// A fence failure answers the held requester with the service's error exactly
// once, and leaves no workflow to drain.
#[test]
fn fence_failure_answers_the_requester_once() {
    let handler = ClearHandler::default();
    let slot_ref = slot(20);
    assert_eq!(
        collect_fence(
            &handler,
            slot_ref,
            REMOTE,
            Some(install_request(REMOTE, slot_ref))
        ),
        vec![install(REMOTE, slot_ref)]
    );
    let error = ClearRpcError::SessionExpired;
    let mut failed = Vec::new();
    handler.fence_failed(slot_ref, error, &mut |a| failed.push(a));
    assert_eq!(
        failed,
        vec![answer(REMOTE, ClearResponse::Rejected { error })]
    );
    failed.clear();
    handler.fence_failed(slot_ref, error, &mut |a| failed.push(a));
    assert!(failed.is_empty());
    assert!(handler.state.lock().unwrap().workflows.is_empty());
}

// A final reader release that arrives before workflow installation is retained
// and returned alongside the answer from begin_drain.
#[test]
fn reader_release_before_drain_is_returned_by_begin_drain() {
    let handler = ClearHandler::default();
    let slot_ref = slot(30);
    assert_eq!(handler.manager_references_drained(slot_ref), None);
    assert_eq!(
        collect_drain(&handler, drain(slot_ref, DrainKind::Global)),
        (
            Vec::new(),
            Some(release(slot_ref, AllocationAuthority::Manager))
        )
    );
}

// A Local drain with no clear requester still resolves the owner fence, but it
// does not wait for a requester response before release.
#[test]
fn requesterless_local_drain_does_not_wait_for_admission() {
    let owner: FenceOwner = requester(REMOTE).into();
    let replacement = slot(42);
    for (index, kind, expected) in [
        (
            40,
            DrainKind::LocalRemove {
                owner,
                takeover_requester: None,
            },
            FenceResolution::RemoveOld,
        ),
        (
            41,
            DrainKind::LocalReplace {
                owner,
                new_slot: replacement,
            },
            FenceResolution::ReplaceWith(replacement),
        ),
    ] {
        let handler = ClearHandler::default();
        let slot_ref = slot(index);
        assert_eq!(
            collect_drain(&handler, drain(slot_ref, kind)),
            (vec![resolve(REMOTE, slot_ref, expected)], None)
        );
        assert_eq!(
            handler.manager_references_drained(slot_ref),
            Some(release(slot_ref, LOCAL))
        );
        let mut resolved = Vec::new();
        handler.fence_resolved(OWNER, owner, &mut |a| resolved.push(a));
        assert!(resolved.is_empty());
    }
}

// Concurrent duplicate fence-resolution acknowledgements answer a Clear that
// took over an Update fence at most once.
#[test]
fn concurrent_duplicate_fence_resolutions_are_one_shot() {
    let handler = Arc::new(ClearHandler::default());
    let slot_ref = slot(50);
    let update_owner = FenceOwner::new(PeerId::new(9), RpcSessionId::new(11), RequestSeq::new(44));
    let event = drain(
        slot_ref,
        DrainKind::LocalRemove {
            owner: update_owner,
            takeover_requester: Some(requester(REMOTE)),
        },
    );
    assert_eq!(
        collect_drain(&handler, event),
        (
            vec![ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                update_owner,
                object(),
                slot_ref,
                FenceResolution::RemoveOld,
            ))],
            None
        )
    );

    let barrier = Arc::new(Barrier::new(9));
    let resolutions: Vec<_> = (0..8)
        .map(|_| {
            let handler = Arc::clone(&handler);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                let mut out = Vec::new();
                handler.fence_resolved(OWNER, update_owner, &mut |a| out.push(a));
                out
            })
        })
        .collect();

    barrier.wait();
    assert_eq!(
        resolutions
            .into_iter()
            .flat_map(|thread| thread.join().unwrap())
            .count(),
        1
    );
    assert_eq!(
        handler.manager_references_drained(slot_ref),
        Some(release(slot_ref, LOCAL))
    );
}

#[test]
fn taken_over_update_fence_resolves_with_update_owner_and_waits_for_resolution() {
    let handler = ClearHandler::default();
    let update_owner = FenceOwner::new(PeerId::new(9), RpcSessionId::new(11), RequestSeq::new(42));

    // 1. Synchronous takeover of an Installed Update fence by a remote Clear
    //    resolves under `update_owner` and defers ClearResponse::Completed until
    //    `fence_resolved` runs.
    let slot_remote = slot(10);
    assert_eq!(
        collect_drain(
            &handler,
            drain(
                slot_remote,
                DrainKind::LocalRemove {
                    owner: update_owner,
                    takeover_requester: Some(requester(REMOTE)),
                },
            ),
        ),
        (
            vec![ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                update_owner,
                object(),
                slot_remote,
                FenceResolution::RemoveOld,
            ))],
            None,
        )
    );
    // Mismatched peer must not complete or drop the pending Clear.
    let mut resolved = Vec::new();
    handler.fence_resolved(REMOTE, update_owner, &mut |a| resolved.push(a));
    assert!(resolved.is_empty());

    handler.fence_resolved(OWNER, update_owner, &mut |a| resolved.push(a));
    assert_eq!(resolved, vec![answer(REMOTE, ClearResponse::Completed)]);

    // 2. Owner-peer Clear taking over a foreign Update fence must still send
    //    ResolveReadFence(update_owner) rather than answering at once.
    let slot_self = slot(11);
    let update_owner_2 =
        FenceOwner::new(PeerId::new(9), RpcSessionId::new(11), RequestSeq::new(43));
    assert_eq!(
        collect_drain(
            &handler,
            drain(
                slot_self,
                DrainKind::LocalRemove {
                    owner: update_owner_2,
                    takeover_requester: Some(requester(OWNER)),
                },
            ),
        ),
        (
            vec![ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                update_owner_2,
                object(),
                slot_self,
                FenceResolution::RemoveOld,
            ))],
            None,
        )
    );
    let mut resolved = Vec::new();
    handler.fence_resolved(OWNER, update_owner_2, &mut |a| resolved.push(a));
    assert_eq!(resolved, vec![answer(OWNER, ClearResponse::Completed)]);

    // 3. Takeover of an Installing Update fence records the requester without
    //    sending a second InstallReadFence, then resolves under update_owner.
    let slot_installing = slot(12);
    let update_owner_3 =
        FenceOwner::new(PeerId::new(9), RpcSessionId::new(11), RequestSeq::new(45));
    assert!(collect_fence(&handler, slot_installing, REMOTE, None).is_empty());
    assert_eq!(
        collect_drain(
            &handler,
            drain(
                slot_installing,
                DrainKind::LocalRemove {
                    owner: update_owner_3,
                    takeover_requester: None,
                },
            ),
        ),
        (
            vec![ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                update_owner_3,
                object(),
                slot_installing,
                FenceResolution::RemoveOld,
            ))],
            None,
        )
    );
    let mut resolved = Vec::new();
    handler.fence_resolved(OWNER, update_owner_3, &mut |a| resolved.push(a));
    assert_eq!(resolved, vec![answer(REMOTE, ClearResponse::Completed)]);
}
