// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The clear state machine.
//!
//! A clear moves no bytes: it asks the Manager to remove the key and ends with
//! the answer. It holds nothing but its admission slot.

use nixl_store_types::internal::{ClearRequest, ClearResponse, ClearRpcError};
use tracing::warn;

use super::{
    ConnectorReply, Event, ManagerRequest, ManagerResponse, OperationPermit, OperationRef, Outcome,
    StepContext,
};

/// One clear, from admission to retirement.
#[derive(Debug)]
pub struct ClearOperation {
    operation: OperationRef,
    /// The operation's admission slot, returned when the operation is dropped.
    _permit: OperationPermit,
}

impl ClearOperation {
    /// Starts a clear by sending `request` to the Manager.
    ///
    /// `permit` comes from admission.
    pub fn start(
        operation: OperationRef,
        request: ClearRequest,
        permit: OperationPermit,
        ctx: &mut StepContext,
    ) -> Self {
        ctx.send_to_manager(ManagerRequest::Clear(request));
        Self {
            operation,
            _permit: permit,
        }
    }

    /// Moves the clear forward by one event.
    ///
    /// The Manager's answer is the result, even after a session teardown,
    /// because a clear already sent may have taken effect. Returns whether the
    /// operation retired.
    pub fn step(&mut self, event: Event, ctx: &mut StepContext) -> bool {
        let outcome = match event {
            Event::ManagerResponse(_, ManagerResponse::Clear(response)) => match response {
                ClearResponse::Completed => Outcome::Cleared,
                ClearResponse::InvalidateLocally { .. } => {
                    // TODO: invalidate the local binding once this NSClient
                    // hosts a local segment.
                    warn!(
                        ipc_session = self.operation.session_id().get(),
                        operation = self.operation.operation_id().get(),
                        "CLEAR of a Local binding; unsupported"
                    );
                    Outcome::ClearRejected(ClearRpcError::Internal)
                }
                ClearResponse::Rejected { error } => Outcome::ClearRejected(error),
            },
            // No answer will come.
            Event::ManagerSessionLost => Outcome::ManagerSessionLost,
            Event::SessionTeardown => return false,
            event => {
                warn!(
                    ipc_session = self.operation.session_id().get(),
                    operation = self.operation.operation_id().get(),
                    ?event,
                    "unexpected event for a CLEAR; ignored"
                );
                return false;
            }
        };
        ctx.reply(ConnectorReply::Completed(outcome));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orchestration::Effect;
    use crate::orchestration::test_support::{
        Rig, SESSION, Services, assert_completed, manager_event, object_id, operation, remote_slot,
    };

    /// Starts a clear of a test key.
    fn rig() -> Rig<ClearOperation> {
        let services = Services::new(1);
        let permit = services.admission.admit_clear(SESSION).unwrap();
        let request = ClearRequest::new(object_id(b"key"));
        Rig::new(operation(1), services, ClearOperation::step, |ctx| {
            (
                ClearOperation::start(operation(1), request, permit, ctx),
                false,
            )
        })
    }

    #[test]
    fn a_clear_ends_with_the_managers_answer() {
        let local = ClearResponse::InvalidateLocally {
            object_id: object_id(b"key"),
            slot_ref: remote_slot(10).slot_ref(),
        };
        let missing = ClearRpcError::MissingKey;
        for (response, outcome) in [
            (ClearResponse::Completed, Outcome::Cleared),
            (local, Outcome::ClearRejected(ClearRpcError::Internal)),
            (
                ClearResponse::Rejected { error: missing },
                Outcome::ClearRejected(missing),
            ),
        ] {
            let mut rig = rig();
            assert!(matches!(
                &rig.started[..],
                [Effect::Manager(ManagerRequest::Clear(_))]
            ));
            let effects = rig.retired(manager_event(ManagerResponse::Clear(response)));
            assert_completed(&effects, outcome);
        }
    }

    #[test]
    fn a_teardown_still_reports_the_managers_answer() {
        let mut torn_down = rig();
        assert!(torn_down.active(Event::SessionTeardown).is_empty());
        let answer = manager_event(ManagerResponse::Clear(ClearResponse::Completed));
        assert_completed(&torn_down.retired(answer), Outcome::Cleared);

        let mut lost = rig();
        assert_completed(
            &lost.retired(Event::ManagerSessionLost),
            Outcome::ManagerSessionLost,
        );
    }
}
