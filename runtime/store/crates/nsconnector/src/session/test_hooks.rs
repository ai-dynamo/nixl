// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::{ActiveOperation, Assignment};
use crate::copy::{CopyBarrier, ExitControl, WorkerHooks};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

pub(super) struct ProgressPause {
    pub(super) entered: mpsc::SyncSender<()>,
    pub(super) resume: Mutex<mpsc::Receiver<()>>,
}
#[derive(Default)]
pub(super) struct TestHooks {
    pub(super) flush_blocked: Option<mpsc::SyncSender<()>>,
    pub(super) copy_barrier: Option<Arc<CopyBarrier>>,
    pub(super) worker_exit: Option<Arc<ExitControl>>,
    pub(super) coordinator_pause: Option<Arc<ProgressPause>>,
    pub(super) report_written: Option<mpsc::SyncSender<()>>,
    pub(super) age_queue: Option<Arc<AtomicBool>>,
    pub(super) dispatch_clocks: Option<mpsc::SyncSender<Vec<(usize, Instant)>>>,
}
impl TestHooks {
    pub(super) fn worker(&self) -> WorkerHooks {
        WorkerHooks {
            barrier: self.copy_barrier.clone(),
            exit: self.worker_exit.clone(),
            report_written: self.report_written.clone(),
        }
    }
    pub(super) fn on_flush_blocked(&self) {
        if let Some(observed) = &self.flush_blocked {
            let _ = observed.try_send(());
        }
    }
    pub(super) fn before_expiration(
        &self,
        active: &[Option<ActiveOperation>],
        queue: &mut VecDeque<crate::batch::Call>,
        timeout: Duration,
    ) {
        if self
            .age_queue
            .as_ref()
            .is_some_and(|age| age.swap(false, Ordering::AcqRel))
        {
            for call in queue {
                call.since = Instant::now() - timeout;
            }
        }
        if active
            .iter()
            .flatten()
            .any(|op| op.callback_start.is_some())
            && let Some(pause) = &self.coordinator_pause
            && pause.entered.try_send(()).is_ok()
        {
            let _ = pause.resume.lock().unwrap().recv();
        }
    }
    pub(super) fn on_dispatch(&self, active: &[Option<ActiveOperation>]) {
        if let Some(observed) = &self.dispatch_clocks {
            let clocks = active
                .iter()
                .enumerate()
                .filter_map(|(index, op)| op.as_ref().map(|op| (index, op.since)))
                .collect();
            let _ = observed.try_send(clocks);
        }
    }
    pub(super) fn on_copy_queued(&self, queued: bool, assignment: Assignment) {
        if queued && let Some(barrier) = &self.copy_barrier {
            let _ = barrier.queued.try_send(assignment);
        }
    }
}
thread_local! { pub(super) static UNWIND_AFTER_SUBMIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(super) fn before_wait_access() {
    UNWIND_AFTER_SUBMIT
        .with(|flag| assert!(!flag.replace(false), "test synchronous-wrapper unwind"));
}
