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
    AllocationAuthority, ClearResponse, ClearRpcError, DrainWithInvalidate, FenceOwner,
    InstallReadFence, ObjectId, PeerId, ReadFenceKind, RequestSeq, RpcSessionId, SlotRef,
};
use tracing::{trace, warn};

use crate::outbound::ManagerOutbound;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ClearRequester {
    pub(crate) peer_id: PeerId,
    pub(crate) rpc_session_id: RpcSessionId,
    pub(crate) request_seq: RequestSeq,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReadyRelease {
    pub(crate) slot_ref: SlotRef,
    pub(crate) authority: AllocationAuthority,
}

/// Work produced by `begin_drain`. `message` is sent before `release` is
/// performed, so a Local owner sees its answer or resolve first.
#[must_use]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DrainStep {
    pub(crate) message: Option<ManagerOutbound>,
    pub(crate) release: Option<ReadyRelease>,
}

/// Opaque token for one synchronous `SlotTable::clear` call.
#[must_use = "a started clear must be finished"]
#[derive(Debug)]
pub(crate) struct ClearAttempt {
    object_id: ObjectId,
    requester: ClearRequester,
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

/// A slot that SlotTable just moved to `DRAINING`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DrainStarted {
    pub(crate) object_id: ObjectId,
    pub(crate) slot_ref: SlotRef,
    pub(crate) authority: AllocationAuthority,
}

struct DrainingWorkflow {
    authority: AllocationAuthority,
    waiting_requester: Option<ClearRequester>,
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
    fencing: HashMap<SlotRef, ClearRequester>,
    workflows: HashMap<SlotRef, DrainingWorkflow>,
    /// Slots whose last reader completed before their workflow was installed.
    /// A stored generation-fenced reference must be consumed by the matching
    /// `begin_drain`; released SlotRefs are never reused.
    early_releasable: HashSet<SlotRef>,
}

/// Generation-fenced clear workflows awaiting requester or release completion.
/// Its mutex is a leaf lock: methods mutate only this state and never call out.
#[derive(Default)]
pub(crate) struct ClearHandler {
    state: Mutex<ClearState>,
}

impl ClearHandler {
    /// Captures the requester for one synchronous `SlotTable::clear` call.
    pub(crate) fn start_clear(
        &self,
        object_id: ObjectId,
        requester: ClearRequester,
    ) -> ClearAttempt {
        ClearAttempt {
            object_id,
            requester,
        }
    }

    /// Records what `SlotTable::clear` decided and admits a fenced requester
    /// when needed. Returns the answer or fence install that became ready.
    pub(crate) fn finish_clear(
        &self,
        attempt: ClearAttempt,
        disposition: ClearDisposition,
    ) -> Option<ManagerOutbound> {
        match disposition {
            ClearDisposition::ReservationCancelled | ClearDisposition::BindingInvalidated => {
                Some(Self::answer(attempt.requester, ClearResponse::Completed))
            }
            ClearDisposition::Aborted => None,
            ClearDisposition::FenceRequired { slot_ref } => {
                let mut state = self.state.lock().unwrap();
                debug_assert!(!state.workflows.contains_key(&slot_ref));
                let previous = state.fencing.insert(slot_ref, attempt.requester);
                debug_assert!(previous.is_none(), "a slot has one fenced clear");
                let owner = FenceOwner::new(
                    attempt.requester.peer_id,
                    attempt.requester.rpc_session_id,
                    attempt.requester.request_seq,
                );
                Some(Self::install_fence(owner, attempt.object_id, slot_ref))
            }
        }
    }

    /// Installs the workflow for removal of one published `READABLE` binding.
    /// Cancelled reservations use `finish_clear(ReservationCancelled)` and must
    /// not call this method.
    pub(crate) fn begin_drain(&self, event: DrainStarted) -> DrainStep {
        let mut state = self.state.lock().unwrap();
        if state.workflows.contains_key(&event.slot_ref) {
            warn!(slot_ref = ?event.slot_ref, "duplicate drain workflow; ignored");
            debug_assert!(false, "duplicate drain workflow");
            return DrainStep::default();
        }

        let requester = state.fencing.remove(&event.slot_ref);
        let release_authorized = state.early_releasable.remove(&event.slot_ref);

        let (message, waiting_requester) = match event.authority {
            AllocationAuthority::Manager => (None, None),
            AllocationAuthority::NsClient => match requester {
                Some(requester) if requester.peer_id == event.slot_ref.slot_id().peer_id() => (
                    Some(Self::answer(
                        requester,
                        ClearResponse::InvalidateLocally {
                            object_id: event.object_id.clone(),
                            slot_ref: event.slot_ref,
                        },
                    )),
                    None,
                ),
                requester => (
                    Some(ManagerOutbound::DrainWithInvalidate(
                        DrainWithInvalidate::new(event.object_id.clone(), event.slot_ref),
                    )),
                    requester,
                ),
            },
        };
        state.workflows.insert(
            event.slot_ref,
            DrainingWorkflow {
                authority: event.authority,
                waiting_requester,
                release_authorized,
            },
        );
        trace!(
            object_id = ?event.object_id,
            slot_ref = ?event.slot_ref,
            authority = ?event.authority,
            release_authorized,
            "slot drain started"
        );

        Self::retire_if_done(&mut state, event.slot_ref);
        DrainStep {
            message,
            release: release_authorized.then_some(ReadyRelease {
                slot_ref: event.slot_ref,
                authority: event.authority,
            }),
        }
    }

    /// Records SlotTable's report that a draining slot has no
    /// Manager references. A report that arrives before `begin_drain` is held for it.
    /// Returns `Some` on the workflow's first report and `None` before installation or on a duplicate.
    pub(crate) fn manager_references_drained(&self, slot_ref: SlotRef) -> Option<ReadyRelease> {
        let mut state = self.state.lock().unwrap();
        if !state.workflows.contains_key(&slot_ref) {
            state.early_releasable.insert(slot_ref);
            return None;
        }
        Self::manager_references_drained_locked(&mut state, slot_ref)
    }

    /// Answers a remote requester after its owner resolves the read fence.
    pub(crate) fn fence_resolved(&self, slot_ref: SlotRef) -> Option<ManagerOutbound> {
        let mut state = self.state.lock().unwrap();
        let workflow = state.workflows.get_mut(&slot_ref)?;
        let requester = workflow.waiting_requester.take()?;
        Self::retire_if_done(&mut state, slot_ref);
        Some(Self::answer(requester, ClearResponse::Completed))
    }

    /// Cancels a fence that cannot proceed and answers its requester with the
    /// service-chosen error. The binding was never removed, so nothing drains.
    pub(crate) fn fence_failed(
        &self,
        slot_ref: SlotRef,
        error: ClearRpcError,
    ) -> Option<ManagerOutbound> {
        let mut state = self.state.lock().unwrap();
        let requester = state.fencing.remove(&slot_ref)?;
        Some(Self::answer(requester, ClearResponse::Rejected { error }))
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

    fn answer(requester: ClearRequester, response: ClearResponse) -> ManagerOutbound {
        ManagerOutbound::ClearResponse {
            requester,
            response,
        }
    }

    fn install_fence(owner: FenceOwner, object_id: ObjectId, slot_ref: SlotRef) -> ManagerOutbound {
        ManagerOutbound::InstallReadFence(InstallReadFence::new(
            owner,
            object_id,
            slot_ref,
            ReadFenceKind::Hold,
        ))
    }
}

#[cfg(test)]
mod tests;
