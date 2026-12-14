// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The IPC frontend: the listener on the socket path, the session driver
//! that serves each connector session and routes the orchestrator's replies
//! to it, and the stop of both with the orchestrator. Linux only.

use std::num::NonZeroUsize;
use std::time::Duration;

mod core;
mod driver;
mod listener;
mod mapping;
mod replies;
mod stop;
#[cfg(test)]
mod test_harness;

pub use driver::{SessionError, SessionHandle, spawn_session};
pub use listener::{
    IpcListener, ListenerConfig, ListenerError, OfferedRegions, RegionsError, ShutdownOutcome,
};
pub use replies::SessionReplies;
pub use stop::{StopOutcome, shut_down};

/// Messages read from a session channel per `SessionChannel::read`.
pub(crate) const READ_BUDGET: NonZeroUsize = NonZeroUsize::new(64).unwrap();

/// Orchestrator replies handled per wakeup of a session task.
pub(crate) const REPLY_BUDGET: usize = 64;

/// Completion record indices taken per `take_ready`.
pub(crate) const READY_BUDGET: usize = 64;

/// First wait between liveness checks of the connector.
pub(crate) const LIVENESS_FIRST: Duration = Duration::from_millis(10);

/// Longest wait between liveness checks; the wait doubles up to this.
pub(crate) const LIVENESS_MAX: Duration = Duration::from_secs(1);
