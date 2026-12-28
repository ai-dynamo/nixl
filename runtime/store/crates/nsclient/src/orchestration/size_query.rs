// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The size query state machine.
//!
//! A size query moves no bytes: it asks the Manager for the length of a key's
//! value and ends with the answer. It holds nothing but its admission slot.

use nixl_store_types::internal::{SizeQueryRequest, SizeQueryResponse};
use tracing::warn;

use super::{
    ConnectorReply, Event, ManagerRequest, ManagerResponse, OperationPermit, OperationRef, Outcome,
    StepContext,
};

/// One size query, from admission to retirement.
#[derive(Debug)]
pub struct SizeQueryOperation {
    operation: OperationRef,
    /// Whether the connector has been sent its one `Completed` reply.
    completed: bool,
    /// The operation's admission slot, returned when the operation is dropped.
    _permit: OperationPermit,
}

impl SizeQueryOperation {
    /// Starts a size query by sending `request` to the Manager.
    ///
    /// `permit` comes from admission.
    pub fn start(
        operation: OperationRef,
        request: SizeQueryRequest,
        permit: OperationPermit,
        ctx: &mut StepContext,
    ) -> Self {
        ctx.send_to_manager(ManagerRequest::SizeQuery(request));
        Self {
            operation,
            completed: false,
            _permit: permit,
        }
    }

    /// Moves the size query forward by one event.
    ///
    /// A session teardown reports `Aborted` at once, but the query waits for
    /// the answer, so its admission slot covers the outstanding request.
    /// Returns whether the operation retired.
    pub fn step(&mut self, event: Event, ctx: &mut StepContext) -> bool {
        let outcome = match event {
            Event::ManagerResponse(_, ManagerResponse::SizeQuery(response)) => match response {
                SizeQueryResponse::Size { value_length } => Outcome::Size(value_length),
                SizeQueryResponse::Rejected { error } => Outcome::SizeQueryRejected(error),
            },
            // No answer will come.
            Event::ManagerSessionLost => Outcome::ManagerSessionLost,
            Event::SessionTeardown => {
                self.finish(ctx, Outcome::Aborted);
                return false;
            }
            event => {
                warn!(
                    ipc_session = self.operation.session_id().get(),
                    operation = self.operation.operation_id().get(),
                    ?event,
                    "unexpected event for a size query; ignored"
                );
                return false;
            }
        };
        self.finish(ctx, outcome);
        true
    }

    /// Sends the connector its one terminal result.
    fn finish(&mut self, ctx: &mut StepContext, outcome: Outcome) {
        if !self.completed {
            self.completed = true;
            ctx.reply(ConnectorReply::Completed(outcome));
        }
    }
}

#[cfg(test)]
mod tests {
    use nixl_store_types::internal::SizeQueryRpcError;

    use super::*;
    use crate::orchestration::Effect;
    use crate::orchestration::test_support::{
        Rig, SESSION, Services, assert_completed, completed, manager_event, object_id, operation,
    };

    /// Starts a size query of a test key.
    fn rig() -> Rig<SizeQueryOperation> {
        let services = Services::new(1);
        let permit = services.admission.admit_size_query(SESSION).unwrap();
        let request = SizeQueryRequest::new(object_id(b"key"));
        Rig::new(operation(1), services, SizeQueryOperation::step, |ctx| {
            (
                SizeQueryOperation::start(operation(1), request, permit, ctx),
                false,
            )
        })
    }

    #[test]
    fn a_size_query_ends_with_the_length_or_the_refusal() {
        let missing = SizeQueryRpcError::MissingKey;
        for (response, outcome) in [
            (
                SizeQueryResponse::Size { value_length: 42 },
                Outcome::Size(42),
            ),
            (
                SizeQueryResponse::Rejected { error: missing },
                Outcome::SizeQueryRejected(missing),
            ),
        ] {
            let mut rig = rig();
            assert!(matches!(
                &rig.started[..],
                [Effect::Manager(ManagerRequest::SizeQuery(_))]
            ));
            let effects = rig.retired(manager_event(ManagerResponse::SizeQuery(response)));
            assert_completed(&effects, outcome);
        }
    }

    #[test]
    fn a_teardown_ends_the_size_query_but_its_answer_is_awaited() {
        let mut torn_down = rig();
        let effects = torn_down.active(Event::SessionTeardown);
        assert_completed(&effects, Outcome::Aborted);
        let answer = manager_event(ManagerResponse::SizeQuery(SizeQueryResponse::Size {
            value_length: 1,
        }));
        assert!(completed(&torn_down.retired(answer)).is_empty());

        let mut lost = rig();
        assert_completed(
            &lost.retired(Event::ManagerSessionLost),
            Outcome::ManagerSessionLost,
        );
    }
}
