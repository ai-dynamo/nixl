// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-device checkpoint authority, in-flight work and retired extents.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use rustc_hash::FxHashSet;

use tokio::sync::Notify;

use super::extent_allocator::Extent;
use super::snapshot_format::{Authority, DeviceHeader};

/// An extent that is hidden but still protected by a recovery authority or reader.
pub(super) struct RetiredExtent {
    pub extent: Extent,
    pub cutoff: u64,
    pub batch: u64,
    pub recovered_protection: Option<super::region_layout::RegionProtection>,
}

/// Exact authority write to retry when the previous outcome is unknown.
#[derive(Clone, Copy)]
pub(super) struct PendingAuthority {
    pub slot: usize,
    pub authority: Authority,
    pub cutoff: u64,
    pub retirement: bool,
}

/// One-shot deterministic capture pause, installed only by tests.
pub(super) struct CheckpointPause {
    pub entered: Rc<Notify>,
    pub resume: Rc<Notify>,
}

/// Coordinator state remains on the owning Agent thread.
pub(super) struct SnapshotState {
    pub disk_header: Cell<DeviceHeader>,
    pub authorities: RefCell<[Authority; 2]>,
    pub persisted_cutoff: Cell<u64>,
    pub quarantine: RefCell<Vec<RetiredExtent>>,
    pub finished_batches: RefCell<FxHashSet<u64>>,
    pub pending: Cell<Option<PendingAuthority>>,
    pub native_bytes: Rc<Cell<usize>>,
    pub candidate_cutoff: Cell<u64>,
    pub last_success: Cell<bool>,
    pub in_flight: Cell<bool>,
    pub active_scopes: Cell<usize>,
    pub next_batch: Cell<u64>,
    pub release_epoch: Cell<u64>,
    pub completed_release_epoch: Cell<u64>,
    pub schedule: RefCell<super::snapshot_schedule::RoutineSchedule>,
    pub changed: Notify,
    pub pause: RefCell<Option<CheckpointPause>>,
}

impl SnapshotState {
    pub fn new(disk_header: DeviceHeader, authorities: [Authority; 2], cutoff: u64) -> Self {
        Self {
            disk_header: Cell::new(disk_header),
            authorities: RefCell::new(authorities),
            persisted_cutoff: Cell::new(cutoff),
            quarantine: RefCell::new(Vec::new()),
            finished_batches: RefCell::new(FxHashSet::default()),
            pending: Cell::new(None),
            native_bytes: Rc::new(Cell::new(0)),
            candidate_cutoff: Cell::new(cutoff),
            last_success: Cell::new(true),
            in_flight: Cell::new(false),
            active_scopes: Cell::new(0),
            next_batch: Cell::new(1),
            release_epoch: Cell::new(0),
            completed_release_epoch: Cell::new(0),
            schedule: RefCell::new(super::snapshot_schedule::RoutineSchedule::new(
                std::time::Duration::from_secs(600),
                tokio::time::Instant::now(),
            )),
            changed: Notify::new(),
            pause: RefCell::new(None),
        }
    }
}
