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
    InstallReadFence, ObjectId, ReadFenceKind, ResolveReadFence, SlotRef,
};
use tracing::{trace, warn};

use crate::outbound::ManagerOutbound;
use crate::rpc::RequestContext;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReadyRelease {
    pub(crate) slot_ref: SlotRef,
    pub(crate) authority: AllocationAuthority,
}

/// Opaque token for one synchronous `SlotTable::clear` call.
#[must_use = "a started clear must be finished"]
#[derive(Debug)]
pub(crate) struct ClearAttempt {
    object_id: ObjectId,
    requester: RequestContext,
}

/// What the synchronous SlotTable clear call decided.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ClearDisposition {
    /// SlotTable cancelled an unpublished reservation.
    ReservationCancelled,
    /// SlotTable removed a published binding and invoked the drain callback.
    BindingInvalidated,
    /// A Local binding remains until its owner installs a read fence.
    FenceRequired { slot_ref: SlotRef },
    /// SlotTable rejected the operation; ManagerService owns the error reply.
    Aborted,
}

/// Authority and Local-fence handling for a slot entering `DRAINING`.
///
/// Only `RemoveOld` and `ReplaceWith` are representable; `RestoreOld` is never
/// valid once a binding has moved to `DRAINING`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DrainKind {
    /// Global slot: Manager owns release directly, no Local read fence.
    Global,
    /// Local slot drained by a fenced Clear registered in `ClearHandler`.
    LocalFencedClear,
    /// Local slot drained without a waiting Clear requester (for example, an
    /// Update to Global or another peer): removes the owner's fenced binding.
    LocalRemove { owner: FenceOwner },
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
            Self::LocalFencedClear | Self::LocalRemove { .. } | Self::LocalReplace { .. } => {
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
    /// Captures the requester for one synchronous `SlotTable::clear` call.
    pub(crate) fn start_clear(
        &self,
        object_id: ObjectId,
        requester: RequestContext,
    ) -> ClearAttempt {
        ClearAttempt {
            object_id,
            requester,
        }
    }

    /// Records what `SlotTable::clear` decided, admits a fenced requester when
    /// needed, and emits the ready answer or fence install.
    pub(crate) fn finish_clear(
        &self,
        attempt: ClearAttempt,
        disposition: ClearDisposition,
        emit: &mut dyn FnMut(ManagerOutbound),
    ) {
        match disposition {
            ClearDisposition::ReservationCancelled | ClearDisposition::BindingInvalidated => {
                emit(Self::answer(attempt.requester, ClearResponse::Completed));
            }
            ClearDisposition::Aborted => {}
            ClearDisposition::FenceRequired { slot_ref } => {
                let mut state = self.state.lock().unwrap();
                debug_assert!(!state.workflows.contains_key(&slot_ref));
                let previous = state.fencing.insert(slot_ref, attempt.requester);
                debug_assert!(previous.is_none(), "a slot has one fenced clear");
                emit(Self::install_fence(
                    attempt.requester.into(),
                    attempt.object_id,
                    slot_ref,
                ));
            }
        }
    }

    /// Installs the workflow for removal of one published `READABLE` binding,
    /// emitting any invalidation/resolve message while holding the lock so a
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
        let (message, waiting_requester) = match event.kind {
            DrainKind::Global => {
                let unexpected = state.fencing.remove(&event.slot_ref);
                debug_assert!(unexpected.is_none(), "global drain has no fenced clear");
                (None, None)
            }
            DrainKind::LocalFencedClear => match state.fencing.remove(&event.slot_ref) {
                Some(requester) if requester.peer_id() == event.slot_ref.slot_id().peer_id() => (
                    Some(Self::answer(
                        requester,
                        ClearResponse::InvalidateLocally {
                            object_id: event.object_id.clone(),
                            slot_ref: event.slot_ref,
                        },
                    )),
                    None,
                ),
                Some(requester) => (
                    Some(Self::resolve_fence(
                        requester.into(),
                        event.object_id.clone(),
                        event.slot_ref,
                        FenceResolution::RemoveOld,
                    )),
                    Some(requester),
                ),
                None => {
                    warn!(
                        slot_ref = ?event.slot_ref,
                        "local fenced clear drain without registered requester; ignored"
                    );
                    debug_assert!(
                        false,
                        "local fenced clear drain without registered requester"
                    );
                    return None;
                }
            },
            DrainKind::LocalRemove { owner } => {
                debug_assert!(
                    !state.fencing.contains_key(&event.slot_ref),
                    "requesterless drain should not have a fenced clear"
                );
                (
                    Some(Self::resolve_fence(
                        owner,
                        event.object_id.clone(),
                        event.slot_ref,
                        FenceResolution::RemoveOld,
                    )),
                    None,
                )
            }
            DrainKind::LocalReplace { owner, new_slot } => {
                debug_assert!(
                    !state.fencing.contains_key(&event.slot_ref),
                    "requesterless drain should not have a fenced clear"
                );
                (
                    Some(Self::resolve_fence(
                        owner,
                        event.object_id.clone(),
                        event.slot_ref,
                        FenceResolution::ReplaceWith(new_slot),
                    )),
                    None,
                )
            }
        };

        let release_authorized = state.early_releasable.remove(&event.slot_ref);
        if let Some(message) = message {
            emit(message);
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

    /// Answers a remote requester after its owner resolves the read fence.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn fence_resolved(&self, slot_ref: SlotRef, emit: &mut dyn FnMut(ManagerOutbound)) {
        let mut state = self.state.lock().unwrap();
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
    #[cfg_attr(not(test), allow(dead_code))]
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

    fn install_fence(owner: FenceOwner, object_id: ObjectId, slot_ref: SlotRef) -> ManagerOutbound {
        ManagerOutbound::InstallReadFence(InstallReadFence::new(
            owner,
            object_id,
            slot_ref,
            ReadFenceKind::Hold,
        ))
    }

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
