// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Settings of the transfer orchestration.

use std::num::NonZeroUsize;
use std::time::Duration;

use thiserror::Error;

/// A setting is zero, or two settings contradict each other.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[error("invalid orchestration config: {0}")]
pub struct InvalidConfig(pub(super) &'static str);

/// Settings of the transfer orchestration.
///
/// Start from [`OrchestrationConfig::default`], change the fields you need, and
/// call [`OrchestrationConfig::validate`] before use. The config file's
/// `[orchestration]` table holds the same keys; a key it leaves out keeps its
/// default.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OrchestrationConfig {
    /// The number of key shards. Each shard is one worker task.
    pub shard_count: NonZeroUsize,
    /// The most sessions, which are connector attachments, open at once.
    pub max_sessions: usize,
    /// The most operations one session may have admitted at once.
    pub session_admission_limit: usize,
    /// The most operations all sessions together may have admitted.
    pub process_admission_limit: usize,
    /// The number of GET completions that may wait to be sent.
    pub get_completion_credits: usize,
    /// How long an operation may wait for staging.
    #[serde(deserialize_with = "crate::settings::duration")]
    pub staging_wait_deadline: Duration,
    /// How long a transfer may run before it is treated as lost.
    #[serde(deserialize_with = "crate::settings::duration")]
    pub transfer_deadline: Duration,
    /// How often running transfers are polled for completion.
    #[serde(deserialize_with = "crate::settings::duration")]
    pub transfer_poll_interval: Duration,
    /// How long the transfer engine keeps polling running transfers without
    /// sleeping after the last progress (a new command or a finished
    /// transfer), before it falls back to the poll interval. Zero never spins.
    #[serde(deserialize_with = "crate::settings::duration")]
    pub transfer_spin: Duration,
    /// The most segment metadata entries the peer cache keeps.
    pub peer_cache_capacity: usize,
    /// Whether a PUT proposes a Local slot to the Manager. Needs a Local
    /// segment; off by default.
    pub local_proposals: bool,
}

impl Default for OrchestrationConfig {
    fn default() -> Self {
        Self {
            shard_count: NonZeroUsize::new(4).expect("four is not zero"),
            max_sessions: 64,
            session_admission_limit: 256,
            process_admission_limit: 4096,
            get_completion_credits: 8192,
            staging_wait_deadline: Duration::from_secs(60),
            transfer_deadline: Duration::from_secs(30),
            transfer_poll_interval: Duration::from_micros(200),
            transfer_spin: Duration::from_millis(10),
            peer_cache_capacity: 1024,
            local_proposals: false,
        }
    }
}

impl OrchestrationConfig {
    /// Checks the settings against each other.
    ///
    /// Returns an error when a limit, capacity, deadline or interval is zero,
    /// when the session limit exceeds the process-wide limit, when the GET
    /// completion credits do not exceed the process-wide limit, or when the
    /// staging-wait deadline is shorter than the transfer deadline.
    pub fn validate(&self) -> Result<(), InvalidConfig> {
        let zero = self.max_sessions == 0
            || self.session_admission_limit == 0
            || self.process_admission_limit == 0
            || self.get_completion_credits == 0
            || self.peer_cache_capacity == 0
            || self.staging_wait_deadline.is_zero()
            || self.transfer_deadline.is_zero()
            || self.transfer_poll_interval.is_zero();
        [
            (zero, "a limit, capacity, deadline or interval is zero"),
            (
                self.session_admission_limit > self.process_admission_limit,
                "the session admission limit exceeds the process-wide limit",
            ),
            (
                self.get_completion_credits <= self.process_admission_limit,
                "GET completion credits must exceed the process-wide admission limit",
            ),
            (
                self.staging_wait_deadline < self.transfer_deadline,
                "the staging-wait deadline must be at least the transfer deadline",
            ),
        ]
        .into_iter()
        .find(|(invalid, _)| *invalid)
        .map_or(Ok(()), |(_, message)| Err(InvalidConfig(message)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn invalid(change: impl FnOnce(&mut OrchestrationConfig)) {
        let mut config = OrchestrationConfig::default();
        change(&mut config);
        assert!(config.validate().is_err(), "{config:?}");
    }

    #[test]
    fn configuration_validation_covers_valid_and_invalid_boundaries() {
        OrchestrationConfig::default().validate().unwrap();

        let config = OrchestrationConfig {
            process_admission_limit: 100,
            session_admission_limit: 100,
            get_completion_credits: 101,
            transfer_deadline: Duration::from_secs(10),
            staging_wait_deadline: Duration::from_secs(10),
            ..OrchestrationConfig::default()
        };
        config.validate().unwrap();

        invalid(|c| c.max_sessions = 0);
        invalid(|c| c.session_admission_limit = 0);
        invalid(|c| c.peer_cache_capacity = 0);
        invalid(|c| c.transfer_poll_interval = Duration::ZERO);
        invalid(|c| c.session_admission_limit = c.process_admission_limit + 1);
        invalid(|c| c.get_completion_credits = c.process_admission_limit);
        invalid(|c| c.staging_wait_deadline = c.transfer_deadline / 2);
    }
}
