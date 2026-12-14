// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::{Assignment, MappedRegion};
use std::sync::{Arc, Mutex, Weak, mpsc};

pub(crate) struct StartedEvent {
    pub assignment: Assignment,
    pub mapping: Weak<MappedRegion>,
}
pub(crate) struct CopyBarrier {
    pub entered: mpsc::SyncSender<StartedEvent>,
    pub queued: mpsc::SyncSender<Assignment>,
    pub resume: Mutex<mpsc::Receiver<()>>,
}
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum ExitPoint {
    BeforeStart,
    AfterStart,
}
pub(crate) struct ExitControl {
    pub point: ExitPoint,
    pub entered: mpsc::SyncSender<()>,
    pub release: Mutex<mpsc::Receiver<()>>,
}
impl ExitControl {
    fn reached(&self, point: ExitPoint) -> bool {
        if self.point != point {
            return false;
        }
        let _ = self.entered.send(());
        let _ = self
            .release
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .recv();
        true
    }
}
#[derive(Default)]
pub(crate) struct WorkerHooks {
    pub barrier: Option<Arc<CopyBarrier>>,
    pub exit: Option<Arc<ExitControl>>,
    pub report_written: Option<mpsc::SyncSender<()>>,
}
impl WorkerHooks {
    pub(super) fn before_start(&self) -> bool {
        self.exit
            .as_ref()
            .is_some_and(|exit| exit.reached(ExitPoint::BeforeStart))
    }
    pub(super) fn on_started(&mut self, assignment: Assignment, mapping: &Arc<MappedRegion>) {
        if let Some(barrier) = self.barrier.take() {
            let _ = barrier.entered.send(StartedEvent {
                assignment,
                mapping: Arc::downgrade(mapping),
            });
            let _ = barrier
                .resume
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv();
        }
    }
    pub(super) fn after_start(&self) -> bool {
        self.exit
            .as_ref()
            .is_some_and(|exit| exit.reached(ExitPoint::AfterStart))
    }
    pub(super) fn on_report_written(&self) {
        if let Some(written) = &self.report_written {
            let _ = written.try_send(());
        }
    }
}
