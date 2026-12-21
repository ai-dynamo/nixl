// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-device checkpoint deadlines, independent of mutation timing.

use std::time::Duration;
use tokio::time::Instant;

pub(super) struct RoutineSchedule {
    interval: Duration,
    deadline: Option<Instant>,
    retry_seconds: u64,
}

impl RoutineSchedule {
    pub fn new(interval: Duration, now: Instant) -> Self {
        Self {
            interval,
            deadline: now.checked_add(interval),
            retry_seconds: 1,
        }
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub fn due(&self, now: Instant) -> bool {
        self.deadline.is_some_and(|deadline| deadline <= now)
    }

    pub fn success(&mut self, now: Instant) {
        self.deadline = now.checked_add(self.interval);
        self.retry_seconds = 1;
    }

    pub fn failed(&mut self, now: Instant) {
        self.deadline = now.checked_add(Duration::from_secs(self.retry_seconds));
        self.retry_seconds = (self.retry_seconds * 2).min(60);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_cadence_does_not_debounce_on_continuous_mutations() {
        let start = Instant::now();
        let mut schedule = RoutineSchedule::new(Duration::from_secs(600), start);
        for second in 0..600 {
            // A store changes dirty state, not the original due time.
            assert!(!schedule.due(start + Duration::from_secs(second)));
        }
        let first = start + Duration::from_secs(600);
        assert!(schedule.due(first));
        schedule.success(first);
        assert!(!schedule.due(first + Duration::from_secs(599)));
        assert!(schedule.due(first + Duration::from_secs(600)));
    }

    #[test]
    fn clean_ticks_and_failed_publications_reschedule_without_overflow() {
        let start = Instant::now();
        let mut schedule = RoutineSchedule::new(Duration::from_secs(600), start);
        // A clean tick advances the deadline without requiring a publication.
        schedule.success(start + Duration::from_secs(600));
        assert!(!schedule.due(start + Duration::from_secs(601)));
        let failed = start + Duration::from_secs(1200);
        schedule.failed(failed);
        assert!(!schedule.due(failed));
        assert!(schedule.due(failed + Duration::from_secs(1)));
        schedule.failed(failed + Duration::from_secs(1));
        assert!(!schedule.due(failed + Duration::from_secs(2)));
        assert!(schedule.due(failed + Duration::from_secs(3)));
        let extreme = RoutineSchedule::new(Duration::MAX, start);
        assert!(extreme.deadline().is_none());
    }
}
