// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use nixl_store_types::internal::{
    AllocationAuthority, ClearResponse, ClearRpcError, FenceOwner, FenceResolution,
    InstallReadFence, ObjectId, PeerId, ResolveReadFence, SlotRef,
};
use tracing::{trace, warn};

use crate::outbound::ManagerOutbound;
use crate::rpc::RequestContext;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReadyRelease {
    pub(crate) slot_ref: SlotRef,
    pub(crate) authority: AllocationAuthority,
}

/// Authority and Local-fence handling for a slot entering `DRAINING`.
///
/// Only `RemoveOld` and `ReplaceWith` are representable; `RestoreOld` is never
/// valid once a binding has moved to `DRAINING`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DrainKind {
    /// Global slot: Manager owns release directly, no Local read fence.
    Global,
    /// Local slot whose owner already removed its entry via a Clear
    /// `InstallReadFence(Remove)`: answers the registered Clear requester with
    /// `Completed` and emits no `ResolveReadFence`.
    LocalAlreadyRemoved,
    /// Local slot whose owner still holds a `Hold` fence that must be removed
    /// via `ResolveReadFence(RemoveOld)`.
    ///
    /// Covers both requesterless drains (Update to Global or another peer) and
    /// Clear taking over an Update's `Hold` fence (requester either registered
    /// in `state.fencing` for an Installing takeover, or passed directly in
    /// `takeover_requester` for a synchronous Installed takeover).
    LocalRemove {
        owner: FenceOwner,
        takeover_requester: Option<RequestContext>,
    },
    /// Local slot drained by a same-peer Local Update: replaces the owner's
    /// fenced binding with `new_slot`.
    LocalReplace {
        owner: FenceOwner,
        new_slot: SlotRef,
    },
}

impl DrainKind {
    /// Returns the allocation authority that owns release for this drain.
    const fn authority(self) -> AllocationAuthority {
        match self {
            Self::Global => AllocationAuthority::Manager,
            Self::LocalAlreadyRemoved | Self::LocalRemove { .. } | Self::LocalReplace { .. } => {
                AllocationAuthority::NsClient
            }
        }
    }
}

/// A slot that SlotTable just moved to `DRAINING`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DrainStarted<'a> {
    pub(crate) object_id: &'a ObjectId,
    pub(crate) slot_ref: SlotRef,
    pub(crate) kind: DrainKind,
}

struct DrainingWorkflow {
    authority: AllocationAuthority,
    waiting_requester: Option<RequestContext>,
    release_authorized: bool,
}

impl DrainingWorkflow {
    fn is_done(&self) -> bool {
        self.release_authorized && self.waiting_requester.is_none()
    }
}

#[derive(Default)]
struct ClearState {
    /// Requesters waiting for their Local binding to enter `DRAINING`.
    fencing: HashMap<SlotRef, RequestContext>,
    /// Active `ResolveReadFence` owners mapped to their draining slot so
    /// `ReadFenceResolved` can verify the host peer before answering the
    /// waiting requester.
    resolving: HashMap<FenceOwner, SlotRef>,
    workflows: HashMap<SlotRef, DrainingWorkflow>,
    /// Slots whose last reader completed before their workflow was installed.
    /// A stored generation-fenced reference must be consumed by the matching
    /// `begin_drain`; released SlotRefs are never reused.
    early_releasable: HashSet<SlotRef>,
}

/// Generation-fenced clear workflows awaiting requester or release completion.
/// Its mutex is a leaf lock: methods mutate only this state and invoke the
/// non-blocking outbound sink so invalidation always precedes release.
#[derive(Default)]
pub(crate) struct ClearHandler {
    state: Mutex<ClearState>,
}

impl ClearHandler {
    /// Records the Clear requester waiting for a Local binding's read fence to
    /// install, and emits `install` when Clear claimed a fresh fence. Called
    /// inside `SlotTable::clear`'s object-shard lock so a concurrent
    /// `ReadFenceInstalled` cannot race ahead of `state.fencing`.
    pub(crate) fn begin_fence(
        &self,
        slot_ref: SlotRef,
        requester: RequestContext,
        install: Option<InstallReadFence>,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        let mut state = self.state.lock().unwrap();
        debug_assert!(!state.workflows.contains_key(&slot_ref));
        let previous = state.fencing.insert(slot_ref, requester);
        debug_assert!(previous.is_none(), "a slot has one fenced clear");
        if let Some(fence) = install {
            emit(ManagerOutbound::InstallReadFence(fence));
        }
    }

    /// Installs the workflow for removal of one published `READABLE` binding,
    /// emitting any answer or resolve message while holding the lock so a
    /// concurrent reader drain cannot emit release ahead of it.
    pub(crate) fn begin_drain(
        &self,
        event: DrainStarted<'_>,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) -> Option<ReadyRelease> {
        let mut state = self.state.lock().unwrap();
        if state.workflows.contains_key(&event.slot_ref) {
            warn!(slot_ref = ?event.slot_ref, "duplicate drain workflow; ignored");
            debug_assert!(false, "duplicate drain workflow");
            return None;
        }

        let authority = event.kind.authority();
        let (message, waiting_requester, resolving_owner) = match event.kind {
            DrainKind::Global => {
                let unexpected = state.fencing.remove(&event.slot_ref);
                debug_assert!(unexpected.is_none(), "global drain has no fenced clear");
                (None, None, None)
            }
            DrainKind::LocalAlreadyRemoved => match state.fencing.remove(&event.slot_ref) {
                // The owner removed its entry when it installed the Clear
                // fence, so the Clear is complete once the binding is gone.
                Some(requester) => (
                    Some(Self::answer(requester, ClearResponse::Completed)),
                    None,
                    None,
                ),
                None => {
                    warn!(
                        slot_ref = ?event.slot_ref,
                        "local clear drain without registered requester; ignored"
                    );
                    debug_assert!(false, "local clear drain without registered requester");
                    return None;
                }
            },
            DrainKind::LocalRemove {
                owner,
                takeover_requester,
            } => {
                let requester = state.fencing.remove(&event.slot_ref).or(takeover_requester);
                (
                    Some(Self::resolve_fence(
                        owner,
                        event.object_id.clone(),
                        event.slot_ref,
                        FenceResolution::RemoveOld,
                    )),
                    requester,
                    requester.map(|_| owner),
                )
            }
            DrainKind::LocalReplace { owner, new_slot } => {
                debug_assert!(
                    !state.fencing.contains_key(&event.slot_ref),
                    "same-peer replace drain should not have a fenced clear"
                );
                (
                    Some(Self::resolve_fence(
                        owner,
                        event.object_id.clone(),
                        event.slot_ref,
                        FenceResolution::ReplaceWith(new_slot),
                    )),
                    None,
                    None,
                )
            }
        };

        let release_authorized = state.early_releasable.remove(&event.slot_ref);
        if let Some(message) = message {
            emit(message);
        }
        if let Some(fence_owner) = resolving_owner {
            let previous = state.resolving.insert(fence_owner, event.slot_ref);
            debug_assert!(previous.is_none(), "a fence owner resolves one clear");
        }
        state.workflows.insert(
            event.slot_ref,
            DrainingWorkflow {
                authority,
                waiting_requester,
                release_authorized,
            },
        );
        trace!(
            object_id = ?event.object_id,
            slot_ref = ?event.slot_ref,
            ?authority,
            release_authorized,
            "slot drain started"
        );

        Self::retire_if_done(&mut state, event.slot_ref);
        release_authorized.then_some(ReadyRelease {
            slot_ref: event.slot_ref,
            authority,
        })
    }

    /// Records SlotTable's report that a draining slot has no Manager
    /// references. A report that arrives before `begin_drain` is held for it.
    /// Returns `Some` on the workflow's first report and `None` before
    /// installation or on a duplicate.
    pub(crate) fn manager_references_drained(&self, slot_ref: SlotRef) -> Option<ReadyRelease> {
        let mut state = self.state.lock().unwrap();
        if !state.workflows.contains_key(&slot_ref) {
            state.early_releasable.insert(slot_ref);
            return None;
        }
        Self::manager_references_drained_locked(&mut state, slot_ref)
    }

    /// Answers a waiting Clear requester after the slot owner resolves the read
    /// fence identified by `fence_owner`. Ignores acknowledgements from another
    /// peer without disturbing the pending Clear.
    pub(crate) fn fence_resolved(
        &self,
        from_peer: PeerId,
        fence_owner: FenceOwner,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        let mut state = self.state.lock().unwrap();
        let Some(&slot_ref) = state.resolving.get(&fence_owner) else {
            return;
        };
        if slot_ref.slot_id().peer_id() != from_peer {
            warn!(
                ?from_peer,
                expected_peer = ?slot_ref.slot_id().peer_id(),
                ?fence_owner,
                "mismatched ReadFenceResolved peer; ignored"
            );
            return;
        }
        state.resolving.remove(&fence_owner);
        let Some(workflow) = state.workflows.get_mut(&slot_ref) else {
            return;
        };
        let Some(requester) = workflow.waiting_requester.take() else {
            return;
        };
        Self::retire_if_done(&mut state, slot_ref);
        emit(Self::answer(requester, ClearResponse::Completed));
    }

    /// Cancels a fence that cannot proceed and answers its requester with the
    /// service-chosen error. The binding was never removed, so nothing drains.
    pub(crate) fn fence_failed(
        &self,
        slot_ref: SlotRef,
        error: ClearRpcError,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        let mut state = self.state.lock().unwrap();
        let Some(requester) = state.fencing.remove(&slot_ref) else {
            return;
        };
        emit(Self::answer(requester, ClearResponse::Rejected { error }));
    }

    fn manager_references_drained_locked(
        state: &mut ClearState,
        slot_ref: SlotRef,
    ) -> Option<ReadyRelease> {
        let workflow = state.workflows.get_mut(&slot_ref)?;
        if workflow.release_authorized {
            return None;
        }
        workflow.release_authorized = true;
        trace!(?slot_ref, "slot drained; release ready");
        let ready = ReadyRelease {
            slot_ref,
            authority: workflow.authority,
        };
        Self::retire_if_done(state, slot_ref);
        Some(ready)
    }

    fn retire_if_done(state: &mut ClearState, slot_ref: SlotRef) {
        if state
            .workflows
            .get(&slot_ref)
            .is_some_and(DrainingWorkflow::is_done)
        {
            state.workflows.remove(&slot_ref);
        }
    }

    fn answer(context: RequestContext, response: ClearResponse) -> ManagerOutbound {
        ManagerOutbound::ClearResponse { context, response }
    }

    /// Builds the resolve request for the fence on `slot_ref`, sent to its owner.
    fn resolve_fence(
        owner: FenceOwner,
        object_id: ObjectId,
        slot_ref: SlotRef,
        resolution: FenceResolution,
    ) -> ManagerOutbound {
        ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
            owner, object_id, slot_ref, resolution,
        ))
    }
}

#[cfg(test)]
mod tests;
