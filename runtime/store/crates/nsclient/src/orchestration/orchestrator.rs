// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The orchestration as a whole: the entry points for the IPC frontend and the
//! Manager communication layer, and the start and stop of its parts.

use std::collections::HashMap;
use std::io;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use nixl_store_types::api::{IdentifierLimits, MemoryType, Namespace};
use nixl_store_types::internal::{
    ClearRequest, CompletionKind, GetIpcRequest, IpcOperationId, IpcSessionId, ObjectId,
    PutIpcRequest, PutRequestKind, RequestSeq, RpcSessionId, SizeQueryRequest, TransferError,
};
use thiserror::Error;
use tokio::task::JoinSet;
use tracing::{debug, info, trace, warn};

use super::{
    Admission, AdmissionError, ConnectorPort, CopyOutcome, EnqueueError, Event, InvalidConfig,
    ManagerPort, ManagerReservation, ManagerResponse, OperationRef, OrchestrationConfig,
    OutputChannels, RequestRefusal, RequestValidator, RouteError, Router, Shard, ShardEnv,
    ShardMessage, SharedServices, TransferBackend, TransferEngine, manager_credits, read_lock,
    write_lock,
};

/// Why an operation was not started.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SubmitError {
    /// The request is invalid. Nothing was admitted.
    #[error("the request was refused: {0}")]
    Refused(#[from] RequestRefusal),
    /// The operation was not admitted.
    #[error("the operation was not admitted: {0}")]
    NotAdmitted(#[from] AdmissionError),
    /// The operation could not be handed to its shard.
    #[error("the operation could not be routed: {0}")]
    Route(#[from] RouteError),
}

/// Why the orchestration did not start.
#[derive(Debug, Error)]
pub enum StartError {
    /// The config is invalid.
    #[error(transparent)]
    InvalidConfig(#[from] InvalidConfig),
    /// The transfer backend could not be built.
    #[error("the transfer backend could not be built: {0}")]
    Backend(TransferError),
    /// The transfer engine thread could not be created.
    #[error("the transfer engine thread could not be created: {0}")]
    Thread(#[from] io::Error),
}

/// The running orchestration.
#[derive(Debug)]
pub struct Orchestrator {
    admission: Admission,
    validators: RwLock<HashMap<IpcSessionId, RequestValidator>>,
    /// The shard tasks, aborted when the orchestrator is dropped. An aborted
    /// shard drops its operations without giving back their staging, so
    /// nothing the connector or a transfer may still access is reused.
    shards: JoinSet<()>,
    router: Arc<Router>,
    env: Arc<ShardEnv>,
}

impl Orchestrator {
    /// Starts the shards and the transfer engine.
    /// Call it inside a Tokio runtime. `backend` builds the transfer backend on
    /// the engine thread; this waits until it is built and returns its error.
    pub fn start<B, F>(
        config: &OrchestrationConfig,
        services: SharedServices,
        connector: Arc<dyn ConnectorPort>,
        manager: Arc<dyn ManagerPort>,
        manager_session: RpcSessionId,
        backend: F,
    ) -> Result<Self, StartError>
    where
        B: TransferBackend,
        F: FnOnce() -> Result<B, TransferError> + Send + 'static,
    {
        config.validate()?;
        let (router, mailboxes) = Router::new(config.shard_count);
        let engine = TransferEngine::start(backend, Arc::clone(&router), config)?;
        let outputs = OutputChannels {
            connector,
            manager,
            transfers: Arc::new(engine),
        };
        let env = Arc::new(ShardEnv::new(services, outputs, manager_session));
        let shards = mailboxes
            .into_iter()
            .enumerate()
            .map(|(index, mailbox)| {
                let shard = Shard::new(index, Arc::clone(&env), Arc::clone(&router), config);
                shard.run(mailbox)
            })
            .collect();
        Ok(Self {
            admission: Admission::new(config),
            validators: RwLock::new(HashMap::new()),
            router,
            shards,
            env,
        })
    }

    /// The most sessions the orchestrator admits at once.
    pub fn max_sessions(&self) -> usize {
        self.admission.max_sessions()
    }

    /// Switches to a new Manager RPC session and ends live operations that
    /// started under the session it replaces.
    pub fn manager_session_changed(&self, session: RpcSessionId) {
        // The router drops the old session's routes before any request is sent
        // under the new one, so no route of the new session is dropped. Each
        // queued notification identifies only the session replaced here, even
        // if another change happens before the shard processes it.
        self.router.keep_response_session(session);
        let old_session = self.env.set_manager_session(session);
        if old_session != session {
            debug!(
                previous_rpc_session = old_session.get(),
                rpc_session = session.get(),
                "Manager session changed"
            );
            self.router.manager_session_changed(old_session);
        }
    }

    /// Starts accepting operations from a session attached to `namespace`.
    pub fn open_session(
        &self,
        session: IpcSessionId,
        namespace: Namespace,
        limits: IdentifierLimits,
    ) -> Result<(), AdmissionError> {
        let mut validators = write_lock(&self.validators);
        self.admission.open_session(session)?;
        validators.insert(session, RequestValidator::new(namespace, limits));
        drop(validators);
        info!(
            ipc_session = session.get(),
            "connector session admission opened"
        );
        Ok(())
    }

    /// Ends a session: no new operations, and each live one is told.
    pub fn close_session(&self, session: IpcSessionId) {
        let mut validators = write_lock(&self.validators);
        self.admission.close_session(session);
        self.router.teardown_session(session);
        let removed = validators.remove(&session).is_some();
        drop(validators);
        if removed {
            info!(
                ipc_session = session.get(),
                "connector session admission closed"
            );
        }
    }

    /// Validates, admits and starts a PUT or upsert.
    pub fn put(
        &self,
        session: IpcSessionId,
        operation_id: IpcOperationId,
        request: PutIpcRequest,
        kind: PutRequestKind,
        device: MemoryType,
    ) -> Result<(), SubmitError> {
        self.with_session(session, operation_id, |validator| {
            validator.validate_put(&request, device)?;
            let completion_kind = match kind {
                PutRequestKind::Put => CompletionKind::Put,
                PutRequestKind::Upsert => CompletionKind::Upsert,
            };
            let reservation =
                self.reserve_manager_capacity(request.object_id(), completion_kind)?;
            let permit = self.admission.admit_put(session)?;
            let operation = OperationRef::new(session, operation_id);
            let shard = self.router.shard_for(request.object_id());
            self.router.start(
                operation,
                shard,
                ShardMessage::StartPut {
                    operation,
                    request,
                    kind,
                    permit,
                    reservation,
                },
            )?;
            Ok(())
        })
    }

    /// Validates, admits and starts a GET.
    pub fn get(
        &self,
        session: IpcSessionId,
        operation_id: IpcOperationId,
        request: GetIpcRequest,
        device: MemoryType,
    ) -> Result<(), SubmitError> {
        self.with_session(session, operation_id, |validator| {
            validator.validate_get(&request, device)?;
            let reservation =
                self.reserve_manager_capacity(request.object_id(), CompletionKind::Get)?;
            let (permit, credit) = self.admission.admit_get(session)?;
            let operation = OperationRef::new(session, operation_id);
            let shard = self.router.shard_for(request.object_id());
            self.router.start(
                operation,
                shard,
                ShardMessage::StartGet {
                    operation,
                    request,
                    permit,
                    reservation,
                    credit,
                },
            )?;
            Ok(())
        })
    }

    /// Validates, admits and starts a clear of `object_id`.
    pub fn clear(
        &self,
        session: IpcSessionId,
        operation_id: IpcOperationId,
        object_id: ObjectId,
    ) -> Result<(), SubmitError> {
        self.with_session(session, operation_id, |validator| {
            validator.validate_key(&object_id)?;
            let reservation = self.reserve_manager_capacity(&object_id, CompletionKind::Clear)?;
            let permit = self.admission.admit_clear(session)?;
            let operation = OperationRef::new(session, operation_id);
            let shard = self.router.shard_for(&object_id);
            self.router.start(
                operation,
                shard,
                ShardMessage::StartClear {
                    operation,
                    request: ClearRequest::new(object_id),
                    permit,
                    reservation,
                },
            )?;
            Ok(())
        })
    }

    /// Validates, admits and starts a query of the length of `object_id`'s
    /// value.
    pub fn size_query(
        &self,
        session: IpcSessionId,
        operation_id: IpcOperationId,
        object_id: ObjectId,
    ) -> Result<(), SubmitError> {
        self.with_session(session, operation_id, |validator| {
            validator.validate_key(&object_id)?;
            let reservation =
                self.reserve_manager_capacity(&object_id, CompletionKind::SizeQuery)?;
            let permit = self.admission.admit_size_query(session)?;
            let operation = OperationRef::new(session, operation_id);
            let shard = self.router.shard_for(&object_id);
            self.router.start(
                operation,
                shard,
                ShardMessage::StartSizeQuery {
                    operation,
                    request: SizeQueryRequest::new(object_id),
                    permit,
                    reservation,
                },
            )?;
            Ok(())
        })
    }

    /// Passes the connector's copy report to its operation.
    ///
    /// Use it with `ConnectorExited` for each buffer still published when the
    /// connector process is proven to have exited.
    pub fn copy_done(&self, operation: OperationRef, outcome: CopyOutcome) {
        let _ = self.router.send(operation, Event::CopyDone(outcome));
    }

    /// Delivers the Manager's answer to the request that got `request_seq`
    /// under RPC `session`.
    ///
    /// Use it for every response the Manager layer receives, in any order. An
    /// answer that arrives before its request is recorded is kept until it is.
    pub fn manager_response(
        &self,
        session: RpcSessionId,
        request_seq: RequestSeq,
        response: ManagerResponse,
    ) {
        self.router.route_response(session, request_seq, response);
    }

    /// Stops the orchestration after every operation has ended.
    pub async fn shutdown(mut self) {
        info!(
            active_operations = self.admission.active_operations(),
            "orchestration stopping; waiting for live operations"
        );
        self.admission.close();
        // A credit returns only once its completion's delivery is resolved, so
        // this also waits for completions the Manager layer still holds.
        while self.admission.active_operations() > 0
            || self.admission.completion_credits_in_use() > 0
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        self.shards.shutdown().await;
        log_staging(&self.env.services.staging);
        log_local_slots(&self.env.services.local_slots);
        // The last reference stops the transfer engine, which joins its thread,
        // so it is dropped off the async workers.
        let env = self.env;
        if let Err(error) = tokio::task::spawn_blocking(move || drop(env)).await {
            warn!(%error, "orchestration shared state could not be released cleanly");
        }
        info!("orchestration stopped");
    }

    /// Gives the communication adapter access to existing response routing.
    pub fn router(&self) -> Arc<Router> {
        Arc::clone(&self.router)
    }

    /// Stops new operations while existing work and cleanup are settled.
    pub fn close_admission(&self) {
        debug!("orchestration admission closed");
        self.admission.close();
    }

    /// Reserves the Manager credits of an operation of `kind` on `object`, and
    /// checks that its requests fit the send limit.
    fn reserve_manager_capacity(
        &self,
        object: &ObjectId,
        kind: CompletionKind,
    ) -> Result<Arc<dyn ManagerReservation>, SubmitError> {
        let reservation = self
            .env
            .outputs
            .manager
            .reserve_credits(self.env.manager_session(), manager_credits(kind))
            .map_err(Self::manager_admission_error)?;
        reservation
            .validate_operation(object, kind)
            .map_err(Self::manager_admission_error)?;
        Ok(reservation)
    }

    fn manager_admission_error(error: EnqueueError) -> SubmitError {
        match error {
            EnqueueError::MessageTooLarge { size, maximum } => {
                SubmitError::Refused(RequestRefusal::ManagerMessageTooLarge { size, maximum })
            }
            EnqueueError::QueueFull => SubmitError::NotAdmitted(AdmissionError::Busy),
            EnqueueError::SessionMismatch
            | EnqueueError::Unavailable
            | EnqueueError::InvalidRequest => SubmitError::NotAdmitted(AdmissionError::Closed),
        }
    }

    /// Runs the submission of operation `operation_id` while session closure
    /// is excluded.
    fn with_session<T>(
        &self,
        session: IpcSessionId,
        operation_id: IpcOperationId,
        submit: impl FnOnce(&RequestValidator) -> Result<T, SubmitError>,
    ) -> Result<T, SubmitError> {
        let validators = read_lock(&self.validators);
        validators
            .get(&session)
            .ok_or(SubmitError::NotAdmitted(AdmissionError::UnknownSession))
            .and_then(submit)
            .inspect_err(|error| {
                trace!(
                    ipc_session = session.get(),
                    operation = operation_id.get(),
                    %error,
                    "operation not started"
                );
            })
    }

    /// The staging pool, for tests that check what an operation left in it.
    #[cfg(test)]
    pub(crate) fn staging(&self) -> &super::StagingPool {
        &self.env.services.staging
    }

    /// The Local slot bookkeeping, for tests that check it is the one given.
    #[cfg(test)]
    pub(crate) fn local_slots(&self) -> &Arc<crate::LocalSlots> {
        &self.env.services.local_slots
    }

    /// Whether `session` is open, for tests that wait for its closure.
    #[cfg(test)]
    pub(crate) fn is_open(&self, session: IpcSessionId) -> bool {
        read_lock(&self.validators).contains_key(&session)
    }
}

/// Logs the staging slots once every operation has ended: with no session
/// left, none is allocated unless one leaked or was quarantined.
fn log_staging(staging: &super::StagingPool) {
    let capacity = staging.capacity();
    for class in capacity.by_size_class() {
        info!(
            slot_size = class.slot_capacity(),
            total = class.total_slots(),
            free = class.free_slots(),
            allocated = class.allocated_slots(),
            "staging class at stop"
        );
    }
    info!(
        total = capacity.total_slots(),
        free = capacity.free_slots(),
        allocated = capacity.allocated_slots(),
        quarantined = staging.quarantined(),
        waiting = staging.waiting(),
        "staging at stop"
    );
}

/// Logs each Local segment's slots once every operation has ended.
fn log_local_slots(local_slots: &crate::LocalSlots) {
    for (segment_id, counts) in local_slots.counts() {
        info!(
            segment_id = segment_id.get(),
            proposed = counts.proposed,
            bound = counts.bound,
            orphaned = counts.orphaned,
            quarantined = counts.quarantined,
            allocated_bytes = counts.allocated_bytes,
            "Local segment at stop"
        );
    }
}

#[cfg(test)]
#[path = "orchestrator_tests.rs"]
mod tests;
