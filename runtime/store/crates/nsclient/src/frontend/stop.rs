// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The stop of the listener and the orchestrator under one grace period. See
//! `docs/nsclient-ipc-frontend.md`, section "Process stop".

use std::sync::Arc;
use std::time::{Duration, Instant};

use nixl_store_types::internal::IpcSessionId;

use super::{IpcListener, ShutdownOutcome};
use crate::orchestration::Orchestrator;

/// How [`shut_down`] ended.
#[derive(Debug, PartialEq, Eq)]
pub enum StopOutcome {
    /// The listener and the orchestrator stopped within the grace period.
    Clean,
    /// The grace period passed while the listener waited. The sessions are
    /// those the listener had not seen end; the list can be empty.
    SessionsRunning(Vec<IpcSessionId>),
    /// The grace period passed while the orchestrator waited for operations.
    OperationsRunning,
}

/// Stops `listener`, then shuts `orchestrator` down, both within `grace`.
///
/// `orchestrator` must be the one `listener` serves, and no one but the
/// listener may hold another reference to it: once the listener has stopped
/// cleanly, this one is the last. Panics otherwise.
pub async fn shut_down(
    listener: IpcListener,
    orchestrator: Arc<Orchestrator>,
    grace: Duration,
) -> StopOutcome {
    let started = Instant::now();
    if let ShutdownOutcome::TimedOut { running } = listener.shutdown(grace).await {
        return StopOutcome::SessionsRunning(running);
    }
    let orchestrator = Arc::try_unwrap(orchestrator)
        .map_err(|_| ())
        .expect("only the listener shares the orchestrator, and it has stopped");
    let left = grace.saturating_sub(started.elapsed());
    match tokio::time::timeout(left, orchestrator.shutdown()).await {
        Ok(()) => StopOutcome::Clean,
        Err(_) => StopOutcome::OperationsRunning,
    }
}
