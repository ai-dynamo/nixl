// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Routes the orchestrator's replies to the session that owns the operation.

use std::collections::HashMap;
use std::sync::Mutex;

use nixl_store_types::internal::{IpcOperationId, IpcSessionId};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::orchestration::{ConnectorPort, ConnectorReply, OperationRef, lock};

/// The replies of one session, in the order the orchestrator sent them.
pub(crate) type ReplyReceiver = UnboundedReceiver<(IpcOperationId, ConnectorReply)>;

/// The orchestrator's [`ConnectorPort`]: a registry of session queues.
///
/// Only the session tasks that `spawn_session` starts register and
/// unregister their sessions.
///
/// `reply` never blocks. It queues the reply for the session that owns the
/// operation and drops it if that session is not registered or its receiver is
/// gone.
#[derive(Debug, Default)]
pub struct SessionReplies {
    sessions: Mutex<HashMap<IpcSessionId, UnboundedSender<(IpcOperationId, ConnectorReply)>>>,
}

impl SessionReplies {
    /// Registers `session` and returns the receiver of its replies, or `None`
    /// if `session` is already registered.
    pub(crate) fn register(&self, session: IpcSessionId) -> Option<ReplyReceiver> {
        use std::collections::hash_map::Entry;
        match lock(&self.sessions).entry(session) {
            Entry::Occupied(_) => None,
            Entry::Vacant(slot) => {
                let (sender, receiver) = unbounded_channel();
                slot.insert(sender);
                Some(receiver)
            }
        }
    }

    /// Removes `session`; replies for it are dropped from now on.
    pub(crate) fn unregister(&self, session: IpcSessionId) {
        lock(&self.sessions).remove(&session);
    }
}

impl ConnectorPort for SessionReplies {
    fn reply(&self, operation: OperationRef, reply: ConnectorReply) {
        let sessions = lock(&self.sessions);
        if let Some(sender) = sessions.get(&operation.session_id()) {
            // A closed receiver means the session is ending; the reply is moot.
            let _ = sender.send((operation.operation_id(), reply));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orchestration::Outcome;

    fn op(session: u64, id: u64) -> OperationRef {
        OperationRef::new(IpcSessionId::new(session), IpcOperationId::new(id))
    }

    fn done(bytes: u64) -> ConnectorReply {
        ConnectorReply::Completed(Outcome::Read(bytes))
    }

    #[test]
    fn a_reply_reaches_its_sessions_receiver() {
        let replies = SessionReplies::default();
        let mut one = replies.register(IpcSessionId::new(1)).unwrap();
        let mut two = replies.register(IpcSessionId::new(2)).unwrap();
        replies.reply(op(1, 10), done(1));
        replies.reply(op(2, 20), done(2));
        assert_eq!(one.try_recv().unwrap(), (IpcOperationId::new(10), done(1)));
        assert_eq!(two.try_recv().unwrap(), (IpcOperationId::new(20), done(2)));
        assert!(one.try_recv().is_err());
        assert!(two.try_recv().is_err());
    }

    #[test]
    fn a_reply_for_an_unregistered_session_is_dropped() {
        let replies = SessionReplies::default();
        replies.reply(op(1, 10), done(1));
        let mut late = replies.register(IpcSessionId::new(1)).unwrap();
        assert!(late.try_recv().is_err());
        replies.unregister(IpcSessionId::new(1));
        replies.reply(op(1, 11), done(1));
    }

    #[test]
    fn a_session_registers_once() {
        let replies = SessionReplies::default();
        let first = replies.register(IpcSessionId::new(1));
        assert!(first.is_some());
        assert!(replies.register(IpcSessionId::new(1)).is_none());
        replies.unregister(IpcSessionId::new(1));
        assert!(replies.register(IpcSessionId::new(1)).is_some());
    }
}
