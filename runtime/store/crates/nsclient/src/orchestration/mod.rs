// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transfer orchestration: how the NSClient drives a connector PUT or GET from
//! admission to its last reply. See `docs/nsclient-transfer-orchestration.md`.

use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

mod admission;
mod clear;
mod config;
mod get;
mod model;
mod nixl_backend;
mod orchestrator;
mod peer_cache;
mod ports;
mod put;
mod router;
mod shard;
mod size_query;
mod staging;
mod step;
#[cfg(test)]
pub(crate) mod test_support;
mod transfer;
mod validation;

/// Locks a mutex and recovers its data after a panic.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Reads an `RwLock` and recovers its data after a panic.
fn read_lock<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Writes an `RwLock` and recovers its data after a panic.
fn write_lock<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub use admission::{Admission, AdmissionError, CompletionCredit, OperationPermit};
pub use clear::ClearOperation;
pub use config::{InvalidConfig, OrchestrationConfig};
pub use get::GetOperation;
pub use model::{CopyOutcome, OperationRef, Outcome};
pub use nixl_backend::{NixlRequest, NixlTransferBackend};
pub use orchestrator::{Orchestrator, StartError, SubmitError};
pub use peer_cache::{PeerMetadataCache, ResolvedPeer};
pub use ports::{
    ConnectorPort, ConnectorReply, EnqueueError, InstallFenceResponder, ManagerPort,
    ManagerRequest, ManagerReservation, ManagerResponse, OutputChannels, PendingCompletion,
    RemoteTransfer, ResolveFenceResponder, TransferPlan, TransferPort, TransferResultRoute,
    manager_credits,
};
pub use put::PutOperation;
pub use router::{ManagerReplyRoute, RouteError, Router, ShardMessage};
pub use shard::{Shard, ShardEnv};
pub use size_query::SizeQueryOperation;
pub use staging::{StagingBuffer, StagingError, StagingPool};
pub use step::{AcquireSeqGenerator, Effect, Event, SharedServices, StepContext, TransferResult};
pub use transfer::{TransferBackend, TransferEngine};
pub use validation::{RequestRefusal, RequestValidator};
