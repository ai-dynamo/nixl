// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Delivery of events to the shard that owns an operation.
//!
//! The router picks a shard for each new operation by hashing its key, and
//! remembers which shard owns each live operation. Every send is a
//! non-blocking push into the shard's mailbox.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use nixl_store_types::internal::{
    ClearRequest, GetIpcRequest, IpcSessionId, ObjectId, PutIpcRequest, PutRequestKind, RequestSeq,
    RpcSessionId, SizeQueryRequest,
};
use thiserror::Error;
use tokio::sync::mpsc;
use tracing::debug;

use super::{
    CompletionCredit, Event, ManagerReservation, ManagerResponse, OperationPermit, OperationRef,
    lock,
};

/// A message in a shard's mailbox.
#[derive(Debug)]
pub enum ShardMessage {
    /// A new PUT or upsert.
    StartPut {
        /// The new operation.
        operation: OperationRef,
        /// What the connector asked for.
        request: PutIpcRequest,
        /// Whether the write may replace an existing key.
        kind: PutRequestKind,
        /// The operation's admission slot.
        permit: OperationPermit,
        /// RPC capacity reserved before admission completed.
        reservation: Arc<dyn ManagerReservation>,
    },
    /// A new GET.
    StartGet {
        /// The new operation.
        operation: OperationRef,
        /// What the connector asked for.
        request: GetIpcRequest,
        /// The operation's admission slot.
        permit: OperationPermit,
        /// RPC capacity reserved before admission completed.
        reservation: Arc<dyn ManagerReservation>,
        /// The completion credit the GET reserved at admission.
        credit: CompletionCredit,
    },
    /// A new clear.
    StartClear {
        /// The new operation.
        operation: OperationRef,
        /// The request to send to the Manager.
        request: ClearRequest,
        /// The operation's admission slot.
        permit: OperationPermit,
        /// RPC capacity reserved before admission completed.
        reservation: Arc<dyn ManagerReservation>,
    },
    /// A new size query.
    StartSizeQuery {
        /// The new operation.
        operation: OperationRef,
        /// The request to send to the Manager.
        request: SizeQueryRequest,
        /// The operation's admission slot.
        permit: OperationPermit,
        /// RPC capacity reserved before admission completed.
        reservation: Arc<dyn ManagerReservation>,
    },
    /// The Manager's answer to a request this shard recorded.
    ManagerResponse {
        /// The RPC session the request was sent under. Sequences repeat across
        /// sessions.
        session: RpcSessionId,
        /// The sequence of the answered request.
        request_seq: RequestSeq,
        /// The answer.
        response: ManagerResponse,
    },
    /// IPC session `session` ended. Each of its live operations is told.
    SessionTeardown {
        /// The ended session.
        session: IpcSessionId,
    },
    /// The Manager RPC session `old_session` ended. Operations that started
    /// under any other session are unaffected by this notification.
    ManagerSessionChanged {
        /// The session that was replaced.
        old_session: RpcSessionId,
    },
    /// An event for a live operation.
    Event {
        /// The operation the event is for.
        operation: OperationRef,
        /// The event.
        event: Event,
    },
}

/// Why an operation could not be handed to a shard.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum RouteError {
    /// A live operation already has this identity.
    #[error("an operation with this identity is already live")]
    DuplicateOperation,
    /// The shard has stopped.
    #[error("the shard has stopped")]
    ShardStopped,
}

/// What the router knows about one Manager request.
#[derive(Debug)]
enum ResponseRoute {
    /// The shard with this index sent the request. No answer yet.
    Waiting(usize),
    /// The answer came before the shard recorded the request.
    Early(ManagerResponse),
}

/// The response routes of the current RPC session.
#[derive(Debug, Default)]
struct Responses {
    /// The current RPC session, once the first session change named it. Until
    /// then only the starting session exists.
    session: Option<RpcSessionId>,
    /// The shard that sent each outstanding Manager request, or the answer
    /// that came before the shard recorded it. A response names only its RPC
    /// session and request sequence.
    routes: HashMap<(RpcSessionId, RequestSeq), ResponseRoute>,
}

impl Responses {
    /// Whether `session` is older than the current one, so its requests
    /// have no answer to wait for.
    fn is_stale(&self, session: RpcSessionId) -> bool {
        self.session.is_some_and(|current| current != session)
    }
}

/// Routes messages to shards.
#[derive(Debug)]
pub struct Router {
    shards: Vec<mpsc::UnboundedSender<ShardMessage>>,
    /// The shard of each live operation.
    directory: Mutex<HashMap<OperationRef, usize>>,
    /// The response routes, under one lock with the session they belong to.
    responses: Mutex<Responses>,
}

impl Router {
    /// Creates a router for `shard_count` shards.
    ///
    /// Returns the router and one mailbox receiver per shard, in shard order.
    pub fn new(
        shard_count: NonZeroUsize,
    ) -> (Arc<Self>, Vec<mpsc::UnboundedReceiver<ShardMessage>>) {
        let (senders, receivers) = (0..shard_count.get())
            .map(|_| mpsc::unbounded_channel())
            .unzip();
        let router = Self {
            shards: senders,
            directory: Mutex::new(HashMap::new()),
            responses: Mutex::new(Responses::default()),
        };
        (Arc::new(router), receivers)
    }

    /// Returns the shard that owns operations on `object_id`.
    pub fn shard_for(&self, object_id: &ObjectId) -> usize {
        let hash = BuildHasherDefault::<DefaultHasher>::default().hash_one(object_id);
        // The remainder is below the shard count, so it fits `usize`.
        (hash % self.shards.len() as u64) as usize
    }

    /// Hands the start message of a new operation to `shard`, which must be
    /// [`Self::shard_for`] the operation's key.
    ///
    /// Returns an error, dropping the message and its admission slot, when the
    /// identity is already live or the shard has stopped.
    pub fn start(
        &self,
        operation: OperationRef,
        shard: usize,
        message: ShardMessage,
    ) -> Result<(), RouteError> {
        match lock(&self.directory).entry(operation) {
            Entry::Occupied(_) => return Err(RouteError::DuplicateOperation),
            Entry::Vacant(slot) => slot.insert(shard),
        };
        self.shards[shard].send(message).map_err(|_| {
            self.forget(operation);
            RouteError::ShardStopped
        })
    }

    /// Sends `event` to the shard that owns `operation`.
    ///
    /// Returns the event back when the operation is not live, so the caller can
    /// decide what an event for a retired operation means.
    pub fn send(&self, operation: OperationRef, event: Event) -> Result<(), Event> {
        let Some(shard) = lock(&self.directory).get(&operation).copied() else {
            return Err(event);
        };
        self.send_to(shard, operation, event)
    }

    /// Pushes one event into a known shard.
    fn send_to(&self, shard: usize, operation: OperationRef, event: Event) -> Result<(), Event> {
        self.shards[shard]
            .send(ShardMessage::Event { operation, event })
            .map_err(|error| match error.0 {
                ShardMessage::Event { event, .. } => event,
                _ => unreachable!("an event message was sent"),
            })
    }

    /// Sends a Manager answer to `shard`, which knows the operation that waits
    /// for it.
    pub fn send_manager_response(
        &self,
        shard: usize,
        session: RpcSessionId,
        request_seq: RequestSeq,
        response: ManagerResponse,
    ) {
        // A closed mailbox means the shards have stopped.
        let _ = self.shards[shard].send(ShardMessage::ManagerResponse {
            session,
            request_seq,
            response,
        });
    }

    /// Records that shard `shard` sent request `request_seq` of RPC `session`.
    ///
    /// A response that arrived earlier is delivered to the shard now. Whichever
    /// of the two comes second completes the route and removes the entry. A
    /// request of an older session is not recorded, since its answer is dropped.
    pub fn expect_response(&self, session: RpcSessionId, request_seq: RequestSeq, shard: usize) {
        let mut responses = lock(&self.responses);
        if responses.is_stale(session) {
            return;
        }
        match responses.routes.entry((session, request_seq)) {
            Entry::Occupied(route) if matches!(route.get(), ResponseRoute::Early(_)) => {
                if let ResponseRoute::Early(response) = route.remove() {
                    self.send_manager_response(shard, session, request_seq, response);
                }
            }
            route => {
                route.insert_entry(ResponseRoute::Waiting(shard));
            }
        }
    }

    /// Removes a completed exchange whose reservation owner has retired.
    /// Unlike route_response, this never retains an unmatched early answer.
    pub fn forget_response(&self, session: RpcSessionId, request_seq: RequestSeq) {
        lock(&self.responses).routes.remove(&(session, request_seq));
    }

    /// Delivers a Manager response to the shard that sent its request.
    ///
    /// If no shard has recorded the request yet, the response is kept until it
    /// does. A response of an older session is dropped: its operation ends
    /// with the session change.
    pub fn route_response(
        &self,
        session: RpcSessionId,
        request_seq: RequestSeq,
        response: ManagerResponse,
    ) {
        let mut responses = lock(&self.responses);
        if responses.is_stale(session) {
            debug!(
                rpc_session = session.get(),
                request_seq = request_seq.get(),
                "response of an old RPC session; dropped"
            );
            return;
        }
        match responses.routes.entry((session, request_seq)) {
            Entry::Occupied(route) if matches!(route.get(), ResponseRoute::Waiting(_)) => {
                if let ResponseRoute::Waiting(shard) = route.remove() {
                    self.send_manager_response(shard, session, request_seq, response);
                }
            }
            route => {
                route.insert_entry(ResponseRoute::Early(response));
            }
        }
    }

    /// Makes `session` the current RPC session: drops the routes of every
    /// other session, and from now on their answers and requests too.
    pub fn keep_response_session(&self, session: RpcSessionId) {
        let mut responses = lock(&self.responses);
        responses.session = Some(session);
        responses
            .routes
            .retain(|(entry_session, _), _| *entry_session == session);
    }

    /// Tells every shard that IPC session `session` ended.
    ///
    /// Each shard tells the session's live operations, so no shared lock is
    /// held while they are found.
    pub fn teardown_session(&self, session: IpcSessionId) {
        for shard in &self.shards {
            // A closed mailbox means the shards have stopped.
            let _ = shard.send(ShardMessage::SessionTeardown { session });
        }
    }

    /// Tells every shard that Manager RPC session `old_session` ended.
    ///
    /// Each shard ends only operations that started under that session, so a
    /// delayed notification cannot end operations using a later session.
    pub fn manager_session_changed(&self, old_session: RpcSessionId) {
        for shard in &self.shards {
            // A closed mailbox means the shards have stopped.
            let _ = shard.send(ShardMessage::ManagerSessionChanged { old_session });
        }
    }

    /// Forgets a retired operation.
    pub fn forget(&self, operation: OperationRef) {
        lock(&self.directory).remove(&operation);
    }
}

#[cfg(test)]
mod tests {
    use nixl_store_types::internal::{StableMetadataQueryResponse, StableMetadataQueryRpcError};

    use super::*;
    use crate::orchestration::test_support::{
        MANAGER_SESSION, SESSION, Services, object_id, operation, start_put,
    };

    const SEQ: RequestSeq = RequestSeq::new(1);

    fn router(shards: usize) -> (Arc<Router>, Vec<mpsc::UnboundedReceiver<ShardMessage>>) {
        Router::new(NonZeroUsize::new(shards).unwrap())
    }

    #[test]
    fn a_key_always_maps_to_the_same_shard() {
        let (router, _receivers) = router(4);
        let shard = router.shard_for(&object_id(b"alpha"));
        assert!(shard < 4);
        assert_eq!(router.shard_for(&object_id(b"alpha")), shard);
        let spread: std::collections::HashSet<_> = (0..64u8)
            .map(|byte| router.shard_for(&object_id(&[byte])))
            .collect();
        assert!(spread.len() > 1);
    }

    #[test]
    fn a_new_operation_reaches_its_shard_and_later_events_follow_it() {
        let services = Services::new(1);
        let (router, mut receivers) = router(3);
        start_put(
            &router,
            &services.admission,
            operation(1),
            b"k",
            crate::orchestration::test_support::test_reservation(
                crate::orchestration::test_support::MANAGER_SESSION,
            ),
        )
        .unwrap();
        assert_eq!(lock(&router.directory).len(), 1);

        let shard = router.shard_for(&object_id(b"k"));
        assert!(matches!(
            receivers[shard].try_recv(),
            Ok(ShardMessage::StartPut { .. })
        ));
        router.send(operation(1), Event::SessionTeardown).unwrap();
        assert!(matches!(
            receivers[shard].try_recv(),
            Ok(ShardMessage::Event {
                event: Event::SessionTeardown,
                ..
            })
        ));
    }

    #[test]
    fn start_rejects_duplicate_operations_and_stopped_shards() {
        let services = Services::new(1);
        let (live, _receivers) = router(1);
        start_put(
            &live,
            &services.admission,
            operation(1),
            b"k",
            crate::orchestration::test_support::test_reservation(
                crate::orchestration::test_support::MANAGER_SESSION,
            ),
        )
        .unwrap();
        assert_eq!(
            start_put(
                &live,
                &services.admission,
                operation(1),
                b"k",
                crate::orchestration::test_support::test_reservation(
                    crate::orchestration::test_support::MANAGER_SESSION
                )
            ),
            Err(RouteError::DuplicateOperation)
        );
        live.forget(operation(1));
        start_put(
            &live,
            &services.admission,
            operation(1),
            b"k",
            crate::orchestration::test_support::test_reservation(
                crate::orchestration::test_support::MANAGER_SESSION,
            ),
        )
        .unwrap();

        let services = Services::new(1);
        let (router, receivers) = router(1);
        drop(receivers);
        let result = start_put(
            &router,
            &services.admission,
            operation(1),
            b"k",
            crate::orchestration::test_support::test_reservation(
                crate::orchestration::test_support::MANAGER_SESSION,
            ),
        );
        assert_eq!(result, Err(RouteError::ShardStopped));
        assert!(lock(&router.directory).is_empty());
        assert_eq!(services.admission.active_operations(), 0);
    }

    #[test]
    fn session_teardown_reaches_every_shard() {
        let (router, mut receivers) = router(2);
        router.teardown_session(SESSION);
        for receiver in &mut receivers {
            assert!(matches!(
                receiver.try_recv(),
                Ok(ShardMessage::SessionTeardown { session }) if session == SESSION
            ));
        }
    }

    #[test]
    fn a_manager_session_change_reaches_every_shard() {
        let (router, mut receivers) = router(2);
        let old_session = RpcSessionId::new(5);
        router.manager_session_changed(old_session);
        for receiver in &mut receivers {
            assert!(matches!(
                receiver.try_recv(),
                Ok(ShardMessage::ManagerSessionChanged { old_session: ended })
                    if ended == old_session
            ));
        }
    }

    /// An answer to a metadata query.
    fn metadata_answer() -> ManagerResponse {
        ManagerResponse::StableMetadataQuery(StableMetadataQueryResponse::Rejected {
            error: StableMetadataQueryRpcError::Internal,
        })
    }

    /// Returns the number of Manager responses that wait in `receiver`.
    fn queued_responses(receiver: &mut mpsc::UnboundedReceiver<ShardMessage>) -> usize {
        std::iter::from_fn(|| receiver.try_recv().ok())
            .filter(|message| matches!(message, ShardMessage::ManagerResponse { .. }))
            .count()
    }

    #[test]
    fn an_answer_after_the_request_goes_to_the_shard_that_sent_it() {
        let (router, mut receivers) = router(2);
        router.expect_response(MANAGER_SESSION, SEQ, 1);
        router.route_response(MANAGER_SESSION, SEQ, metadata_answer());
        assert_eq!(queued_responses(&mut receivers[0]), 0);
        assert_eq!(queued_responses(&mut receivers[1]), 1);
        assert!(lock(&router.responses).routes.is_empty());
    }

    #[test]
    fn an_answer_before_the_request_is_kept_until_the_shard_records_it() {
        let (router, mut receivers) = router(2);
        router.route_response(MANAGER_SESSION, SEQ, metadata_answer());
        assert_eq!(queued_responses(&mut receivers[1]), 0);

        router.expect_response(MANAGER_SESSION, SEQ, 1);
        assert_eq!(queued_responses(&mut receivers[1]), 1);
        assert!(lock(&router.responses).routes.is_empty());
    }

    #[test]
    fn a_new_session_drops_the_routes_of_the_old_ones() {
        let (router, mut receivers) = router(1);
        router.expect_response(MANAGER_SESSION, SEQ, 0);
        router.route_response(MANAGER_SESSION, RequestSeq::new(2), metadata_answer());
        let current = RpcSessionId::new(MANAGER_SESSION.get() + 1);
        router.expect_response(current, SEQ, 0);
        router.keep_response_session(current);
        assert_eq!(lock(&router.responses).routes.len(), 1);

        // Late requests and answers of the old session leave nothing behind.
        router.expect_response(MANAGER_SESSION, RequestSeq::new(3), 0);
        router.route_response(MANAGER_SESSION, RequestSeq::new(4), metadata_answer());
        router.route_response(MANAGER_SESSION, SEQ, metadata_answer());
        assert_eq!(lock(&router.responses).routes.len(), 1);
        assert_eq!(queued_responses(&mut receivers[0]), 0);
    }
}
