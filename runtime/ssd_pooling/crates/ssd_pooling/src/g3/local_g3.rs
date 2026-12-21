// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `LocalG3`: whole-value local disk store over one NIXL POSIX agent.
//!
//! Lifecycle helpers for recovery, persistence and retirement live in [`super::lifecycle`].
//!
//! # Threading
//! A `LocalG3` lives on the agent thread (`!Send`, `Rc`/`Cell` state, no locks). Every method
//! must be called from a task on that thread. Blocking syscalls (`stat`, `open`,
//! `ftruncate`, `fallocate`, `close`) only run during `init`/`close` on tokio's blocking pool;
//! steady-state I/O goes through [`nixl_sys`] POSIX transfers awaited on the reactor.
//!
//! # Notes
//! * Files are opened by this module (`O_RDWR[|O_DIRECT]`, see `DeviceConfig`) and
//!   registered with NIXL in fd mode (`devId = fd`).
//! * `execute_threads > 0` runs payload transfers on lane threads ([`super::lanes`]).
//! * No cancellation tokens: dropping a `load`/`store` future rolls the batch back,
//!   but already submitted NIXL requests keep running.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use nixl_sys::{MemType, MemoryRegion, NixlDescriptor, RegistrationHandle, XferDescList, XferOp};
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::sync::Notify;

use super::device_index::{DeviceIndex, EntryResult};
use super::extent_allocator::{Extent, ExtentAllocator};
use super::format::{DeviceGeometry, FileHeader, HEADER_BYTES};
use super::lanes::{Lanes, Payload};
pub(super) use super::types::DeviceConfig;
use super::types::{
    valid_key, valid_key_default, CloseMode, CloseStatus, DeviceCloseResult, DeviceId,
    DeviceIdentity, DeviceStats, InitStatus, Key, KeyLocation, Lifecycle, LocalG3Config,
    RegistrationStatus, RegistrationToken, Removal, Status,
};
use crate::error::Error;
use crate::nixl_rt::{AgentRuntime, Keepalive, NixlAsyncAgent};
use crate::telemetry::{self, Context, Detail, StageMetrics, XferTraceInfo};

/// One load/store item.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Transfer {
    /// Exact identity.
    pub identity: Key,
    /// Device holding / receiving the value.
    pub device_id: DeviceId,
    /// Token of the registered DRAM region that contains the buffer.
    pub registration: RegistrationToken,
    /// Buffer address (4096-aligned for direct-I/O devices).
    pub address: usize,
    /// Exact value length.
    pub logical_bytes: u64,
    /// Parent of the `nixl.xfer` span of the request, e.g. `local.read` (invalid: none).
    pub trace: Context,
    /// The `key.*` span of this object; the request's `key.ssd_*` span is its child.
    pub key_trace: Context,
    /// Name of that per-key span; empty: `key.ssd_read` / `key.ssd_write`.
    pub key_span: &'static str,
}

/// `g3BatchResult`: batch status plus one status per item in input order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchResult {
    /// `InvalidArgument`/`Busy` reject the whole batch (no items).
    pub status: Status,
    /// Per-item statuses.
    pub items: Vec<Status>,
}

impl BatchResult {
    fn rejected(status: Status) -> Self {
        Self {
            status,
            items: Vec::new(),
        }
    }

    /// An admitted load: `Success` iff every item succeeded, else the status of the first
    /// failing item (a `Cancelled` one only if nothing else failed). Items are unchanged.
    fn from_items(items: Vec<Status>) -> Self {
        let status = items.iter().copied().filter(|&s| s != Status::Success);
        let status = status.min_by_key(|&s| s == Status::Cancelled);
        Self {
            status: status.unwrap_or(Status::Success),
            items,
        }
    }
}

/// Outcome of registering a memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegistrationResult {
    /// Outcome.
    pub status: RegistrationStatus,
    /// Valid only on success.
    pub token: RegistrationToken,
}

/// Outcome of closing the device set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloseResult {
    /// Aggregate status.
    pub status: CloseStatus,
    /// Per-device outcomes.
    pub devices: Vec<DeviceCloseResult>,
    /// True allows safe destruction even when close reported an error.
    pub resources_retired: bool,
}

impl Default for CloseResult {
    fn default() -> Self {
        Self {
            status: CloseStatus::Success,
            devices: Vec::new(),
            resources_retired: false,
        }
    }
}

/// Persistence stages observable by tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistenceStage {
    /// The reset marker header write.
    ResetHeader,
    /// The active device header write.
    ActiveHeader,
    /// A snapshot body or its header write.
    SnapshotBody,
    /// A commit authority write.
    CommitAuthority,
    /// An authority retirement write.
    RetireAuthority,
    /// File registration retirement.
    FileRetire,
}

/// Fault-injection hook around persistence actions (tests only).
pub trait PersistenceObserver {
    /// `false` skips the action and injects a failure.
    fn before(&self, device_id: DeviceId, stage: PersistenceStage) -> bool;
    /// `false` injects a failure; `true` cannot turn `success == false` into success.
    fn after(&self, device_id: DeviceId, stage: PersistenceStage, success: bool) -> bool;
}

/// Whole-value local storage interface.
///
/// Import this trait to call storage operations on [`LocalG3`]. Operations run on the
/// owning Agent thread; their futures are not required to be `Send`.
#[allow(async_fn_in_trait)]
pub trait LocalStorage {
    /// Validate and recover configured files, then accept work.
    ///
    /// Only valid from NEW or after a failed init; otherwise `Busy`. Valid
    /// media recovers its selected snapshot; media without the `NIXLG3F2` header is
    /// rejected (`InvalidArgument`), except a blank block device on a clean start. A
    /// missing file is created only when permitted.
    async fn init(&self, configs: Vec<DeviceConfig>) -> InitStatus;

    /// Register caller DRAM and return a token; the registration never owns the memory.
    ///
    /// Null/zero/overflowing/overlapping ranges: `InvalidArgument`; not READY: `Busy`;
    /// NIXL failure: `IoError`.
    fn register_memory(&self, address: usize, length: u64) -> RegistrationResult;

    /// Deregister a token without freeing caller memory. Unknown token: `InvalidArgument`;
    /// not READY: `Busy`.
    fn deregister_memory(&self, token: RegistrationToken) -> Status;

    /// Readable healthy device ids per key (config order). No lease is taken.
    fn locate(&self, keys: &[Key]) -> Vec<Vec<DeviceId>>;

    /// Every readable key on a healthy device, in index order per device.
    fn list_keys(&self) -> Vec<KeyLocation>;

    /// Per-device allocator counters.
    fn stats(&self, device_ids: &[DeviceId]) -> Vec<DeviceStats>;

    /// Persistent UUID and generation per device.
    fn identities(&self, device_ids: &[DeviceId]) -> Vec<DeviceIdentity>;

    /// Load exact-length values into caller buffers.
    ///
    /// Structural/token/address errors reject the batch. If any item fails to resolve
    /// nothing is submitted and the others report `Cancelled`. Items of a failed native
    /// request report `IoError`; items after a failure report `Cancelled`.
    ///
    /// The batch status is `Success` only if every item is `Success`; otherwise it is the
    /// status of the first failing item (`Cancelled` only if no item failed otherwise). The
    /// per-item statuses stay as each item ended, so `[Success, IoError, Cancelled]` is a
    /// failed batch whose first item was still loaded.
    async fn load(&self, transfers: Vec<Transfer>) -> BatchResult;

    /// Store immutable whole values on caller-selected devices.
    ///
    /// One failed item fails the batch: nothing is committed and the otherwise-successful
    /// items report `Cancelled`. A readable value with the same key and length succeeds
    /// without I/O; a pending one returns `Busy`. There is no eviction.
    async fn store(&self, transfers: Vec<Transfer>) -> BatchResult;

    /// Hide keys, drain readers, and persist their removal before freeing extents.
    ///
    /// Invalid/duplicate keys reject the batch; items report `Success`, `NotFound`, `Busy`
    /// (pending or removing) or `IoError`. Not READY: `Busy`. Admitted removal work
    /// continues if the caller drops its future.
    async fn remove(&self, keys_and_device_ids: Vec<Removal>) -> BatchResult;

    /// Stop admission, await active operations, persist and retire native resources.
    ///
    /// `Clean` persists dirty mappings; `Discard` writes a reset marker. Concurrent
    /// close/init returns `Busy`. A failed persistence attempt can be retried.
    /// A completed close returns its cached result.
    async fn close(&self, mode: CloseMode) -> CloseResult;
}

/// Local disk store on the agent thread (`localG3`).
pub struct LocalG3 {
    pub(super) rt: AgentRuntime,
    pub(super) config: LocalG3Config,
    pub(super) expected_region: RefCell<Option<super::region_layout::RegionAssignment>>,
    pub(super) expected_clean: RefCell<Option<CleanRegionImage>>,
    pub(super) expected_rebuild: Cell<bool>,
    pub(super) live_region: RefCell<Option<Rc<super::live_region::LiveRegion>>>,
    pub(super) pending_live_region: RefCell<
        Option<(
            super::region_mapping::RegionMapping,
            super::region_layout::RegionAssignment,
        )>,
    >,

    defer_timers: Cell<bool>,
    pub(super) observer: Rc<RefCell<Option<Rc<dyn PersistenceObserver>>>>,
    pub(super) nixl_agent: RefCell<Option<NixlAsyncAgent>>,
    pub(super) lanes: RefCell<Option<Rc<Lanes>>>,
    pub(super) devices: RefCell<Vec<Rc<Device>>>,
    pub(super) snapshot_timers: RefCell<Vec<tokio::task::JoinHandle<()>>>,
    pub(super) files: RefCell<Vec<FileEntry>>,
    pub(super) regions: RefCell<FxHashMap<u64, Region>>,
    pub(super) next_region_id: Cell<u64>,
    pub(super) state: Cell<Lifecycle>,
    pub(super) active_ops: Cell<usize>,
    fail_retired_store_for_test: Cell<bool>,
    payload_post_observer: RefCell<Option<Rc<dyn Fn()>>>,
    pub(super) drained: Notify,
    pub(super) close_active: Cell<bool>,
    pub(super) persistence_ready: Cell<bool>,
    pub(super) persisted_mode: Cell<CloseMode>,
    pub(super) retirement_results: RefCell<Vec<DeviceCloseResult>>,
    pub(super) final_close: RefCell<CloseResult>,
    pub(super) stages: StageMetrics,
}

/// Validated shared records held privately until disk assignment validation completes.
pub(super) struct CleanRegionImage {
    pub mappings: Vec<(usize, super::format::FileRecord)>,
    pub protections: Vec<super::region_layout::RegionProtection>,
}

impl LocalG3 {
    /// Configure read-only opened-device validation before v2 authority retirement.
    pub(crate) fn expect_fresh_region(
        &self,
        assignment: super::region_layout::RegionAssignment,
    ) -> crate::error::Result<()> {
        if self.state.get() != Lifecycle::New
            || !self.config.require_existing_v2
            || self.config.clean_start
            || self.config.ephemeral_index
        {
            return Err(crate::error::Error::invalid(
                "fresh shared region requires existing v2 media",
            ));
        }
        *self.expected_region.borrow_mut() = Some(assignment);
        Ok(())
    }

    pub(crate) fn expect_clean_region(
        &self,
        assignment: super::region_layout::RegionAssignment,
        mappings: Vec<(usize, super::format::FileRecord)>,
        protections: Vec<super::region_layout::RegionProtection>,
    ) -> crate::error::Result<()> {
        self.expect_fresh_region(assignment)?;
        *self.expected_clean.borrow_mut() = Some(CleanRegionImage {
            mappings,
            protections,
        });
        Ok(())
    }

    pub(crate) fn expect_rebuilt_region(
        &self,
        assignment: super::region_layout::RegionAssignment,
    ) -> crate::error::Result<()> {
        self.expect_fresh_region(assignment)?;
        self.expected_rebuild.set(true);
        Ok(())
    }

    pub(crate) fn recovered_region_records(
        &self,
    ) -> crate::error::Result<Vec<(usize, super::format::FileRecord)>> {
        let mut records = Vec::new();
        for (ordinal, device) in self.devices.borrow().iter().enumerate() {
            let capture = device
                .index
                .start_capture()
                .ok_or_else(|| crate::error::Error::runtime("recovery capture busy"))?;
            let mut after = 0;
            loop {
                let chunk = capture.capture_chunk(after, 256);
                if chunk.failed {
                    return Err(crate::error::Error::runtime("recovery capture damaged"));
                }
                records.extend(chunk.records.into_iter().map(|record| (ordinal, record)));
                if chunk.done {
                    break;
                }
                after = chunk.next;
            }
        }
        Ok(records)
    }

    /// Initialize from a fenced shared image and its existing-v2 disks.
    ///
    /// # Safety
    /// The caller holds the exclusive assignment fence through resource retirement;
    /// no previous owner, reader, or payload I/O may remain active.
    pub(crate) async unsafe fn init_with_region(
        &self,
        configs: Vec<DeviceConfig>,
        mut mapping: super::region_mapping::RegionMapping,
        assignment: super::region_layout::RegionAssignment,
    ) -> InitStatus {
        use super::region_layout::{self, RegionLayout};
        let Ok(header) = region_layout::encode_region_header(&assignment) else {
            return InitStatus::InvalidArgument;
        };
        let units: Vec<_> = assignment
            .devices
            .iter()
            .map(|device| device.data_units)
            .collect();
        let magic = mapping.bytes().get(..8);
        let live = magic == Some(b"G3LIVE01")
            || (magic != Some(b"G3REGN01")
                && super::live_region::LiveRegionLayout::required_bytes(&units)
                    .is_some_and(|length| mapping.bytes().len() >= length));
        if live {
            return self
                .init_with_live_region(configs, mapping, assignment)
                .await;
        }
        let Some(layout) = RegionLayout::for_data_units(&units) else {
            return InitStatus::InvalidArgument;
        };
        if mapping.bytes().len() < layout.region_bytes as usize {
            return InitStatus::InvalidArgument;
        }
        let generation = mapping.clean_generation();
        let blank = mapping.bytes()[..16].iter().all(|&byte| byte == 0)
            && mapping.bytes()[24..header.len()]
                .iter()
                .all(|&byte| byte == 0);
        let clean = if blank {
            None
        } else {
            match region_layout::validate_region_header(mapping.bytes(), &assignment) {
                Ok(_) => {}
                Err(region_layout::RegionHeaderError::Damaged) if mapping.initial_dirty() => {}
                Err(error) => {
                    tracing::error!(group = ?assignment.group, reason = ?error, "g3: shared recovery rejected assignment");
                    return InitStatus::InvalidArgument;
                }
            }
            if generation.is_some() {
                match region_layout::decode_region_image(mapping.bytes(), &assignment) {
                    Ok(image) => Some(image),
                    Err(reason) => {
                        tracing::warn!(group = ?assignment.group, reason = ?reason, "g3: shared metadata unusable; recovering disk snapshot");
                        None
                    }
                }
            } else {
                None
            }
        };
        let is_clean = clean.is_some();
        tracing::info!(group = ?assignment.group,
            source = if is_clean { "shared" } else { "disk" },
            reason = if is_clean { "clean validated image" } else if blank { "uninitialized region" } else if generation.is_none() { "dirty region" } else { "invalid mutable metadata" },
            "g3: selected recovery source");
        let expected = if let Some((records, protections)) = clean {
            self.expect_clean_region(assignment.clone(), records, protections)
        } else {
            self.expect_rebuilt_region(assignment.clone())
        };
        if expected.is_err() {
            return InitStatus::InvalidArgument;
        }
        self.defer_timers.set(true);
        let status = self.init(configs).await;
        if status != InitStatus::Success {
            tracing::error!(group = ?assignment.group, ?status, "g3: recovery failed during disk validation");
            return status;
        }
        if self.validate_region_assignment(&assignment).is_err() {
            tracing::error!(group = ?assignment.group, "g3: recovery assignment rejected after disk initialization");
            return InitStatus::InvalidArgument;
        }
        let coordinator = if is_clean {
            super::region_coordinator::RegionCoordinator::from_clean_image(mapping, assignment)
        } else {
            let Ok(records) = self.recovered_region_records() else {
                return InitStatus::InvalidArgument;
            };
            // SAFETY: caller's fence is held; init validated disks and retired authorities.
            if unsafe { mapping.initialize_recovered(&assignment, &records) }.is_err() {
                return InitStatus::InvalidArgument;
            }
            super::region_coordinator::RegionCoordinator::from_clean_image(mapping, assignment)
        };
        let Ok(coordinator) = coordinator else {
            return InitStatus::InvalidArgument;
        };
        // SAFETY: the caller's exclusive assignment fence remains held.
        if unsafe { self.install_fresh_region(coordinator) }.is_err() {
            return InitStatus::InvalidArgument;
        }
        let devices = self.devices.borrow().clone();
        for device in devices {
            if !super::snapshot_publication::release_eligible(&device).await {
                return InitStatus::IoError;
            }
        }
        self.defer_timers.set(false);
        if !self.config.ephemeral_index {
            super::snapshot_publication::start_timers(self);
        }
        InitStatus::Success
    }

    /// Whether this Agent directly uses the live shared layout.
    #[doc(hidden)] // integration test support
    pub fn uses_live_region_for_test(&self) -> bool {
        self.has_live_region()
    }

    pub(crate) fn has_live_region(&self) -> bool {
        self.live_region.borrow().is_some()
    }

    pub(crate) fn live_eviction_order(
        &self,
    ) -> Option<Box<dyn crate::placement::store_reclaimer::StoreReclaimer>> {
        let region = self.live_region.borrow().clone()?;
        let ids = self
            .devices
            .borrow()
            .iter()
            .map(|device| device.config.device_id)
            .collect();
        Some(Box::new(super::live_region::LiveClock::new(region, ids)))
    }

    async fn init_with_live_region(
        &self,
        configs: Vec<DeviceConfig>,
        mapping: super::region_mapping::RegionMapping,
        assignment: super::region_layout::RegionAssignment,
    ) -> InitStatus {
        use super::live_region::LiveRegion;
        use super::region_layout::RegionHeaderError;
        if LiveRegion::validate_destination(&mapping, &assignment).is_err()
            || self.expect_rebuilt_region(assignment.clone()).is_err()
        {
            tracing::error!(group = ?assignment.group, "g3: live assignment rejected");
            return InitStatus::InvalidArgument;
        }
        match LiveRegion::attach(mapping, assignment.clone()) {
            Ok(region) => {
                tracing::info!(group = ?assignment.group, source = "live", "g3: selected recovery source");
                *self.live_region.borrow_mut() = Some(Rc::new(region));
            }
            Err(failure) => {
                let (mapping, error) = *failure;
                if error != RegionHeaderError::Damaged {
                    return InitStatus::InvalidArgument;
                }
                tracing::info!(group = ?assignment.group, source = "disk", "g3: selected recovery source");
                *self.pending_live_region.borrow_mut() = Some((mapping, assignment));
            }
        }
        self.defer_timers.set(true);
        let status = self.init(configs).await;
        if status != InitStatus::Success {
            if let Some(region) = self.live_region.borrow_mut().take() {
                region.detach();
            }
            self.pending_live_region.borrow_mut().take();
            return status;
        }
        let devices = self.devices.borrow().clone();
        for device in devices {
            if !super::snapshot_publication::release_eligible(&device).await {
                return InitStatus::IoError;
            }
        }
        self.defer_timers.set(false);
        if !self.config.ephemeral_index {
            super::snapshot_publication::start_timers(self);
        }
        InitStatus::Success
    }

    /// Initialize with the same fenced recovery path used by the Agent.
    ///
    /// # Safety
    /// The exclusive assignment fence must be held through resource retirement;
    /// no prior owner, reader, or payload I/O may remain active.
    #[doc(hidden)] // integration test support
    pub async unsafe fn init_with_region_for_test(
        &self,
        configs: Vec<DeviceConfig>,
        mapping: super::region_mapping::RegionMapping,
        assignment: super::region_layout::RegionAssignment,
    ) -> InitStatus {
        // SAFETY: the test caller promises the same fence and retirement guarantees.
        unsafe { self.init_with_region(configs, mapping, assignment).await }
    }

    /// Configure clean-image recovery before `init`, for fenced integration tests.
    #[doc(hidden)] // test support
    pub fn expect_clean_region_for_test(
        &self,
        assignment: super::region_layout::RegionAssignment,
        mapping: &super::region_mapping::RegionMapping,
    ) -> crate::error::Result<()> {
        mapping
            .clean_generation()
            .ok_or_else(|| crate::error::Error::invalid("dirty region"))?;
        let mappings = super::region_layout::decode_region_mappings(mapping.bytes(), &assignment)
            .map_err(|_| crate::error::Error::invalid("invalid shared mappings"))?;
        let protections =
            super::region_layout::decode_region_protections(mapping.bytes(), &assignment)
                .map_err(|_| crate::error::Error::invalid("invalid shared protections"))?;
        self.expect_clean_region(assignment, mappings, protections)
    }

    /// Validate the live opened devices before touching a supplied shared region.
    pub(crate) fn validate_region_assignment(
        &self,
        assignment: &super::region_layout::RegionAssignment,
    ) -> crate::error::Result<()> {
        use std::os::fd::BorrowedFd;
        let invalid = || {
            crate::error::Error::invalid(
                "shared region requires an idle existing-v2 assignment with matching devices",
            )
        };
        let clean = self.expected_clean.borrow().is_some() || self.expected_rebuild.get();
        if self.state.get() != Lifecycle::Ready
            || self.active_ops.get() != 0
            || !self.config.require_existing_v2
            || self.config.clean_start
            || self.config.ephemeral_index
        {
            return Err(invalid());
        }
        let devices = self.devices.borrow();
        if devices.len() != assignment.devices.len() || devices.is_empty() {
            return Err(invalid());
        }
        for (device, expected) in devices.iter().zip(&assignment.devices) {
            let disk = device.snapshot.disk_header.get();
            let geometry = disk.geometry;
            // SAFETY: Device owns this live descriptor while LocalG3 is Ready;
            // installation is synchronous on the owning Agent thread.
            let fd = unsafe { BorrowedFd::borrow_raw(device.fd) };
            let identity = super::region_layout::device_identity(fd).map_err(|_| invalid())?;
            let allocator = device.allocator.borrow();
            if identity != expected.identity
                || disk.incarnation != expected.incarnation
                || device.config.capacity_bytes != expected.capacity_bytes
                || device.config.unit_bytes != expected.unit_bytes
                || device.config.min_object_bytes != expected.min_object_bytes
                || device.config.max_key_bytes != expected.max_key_bytes
                || geometry.units != expected.data_units
                || geometry.data_offset != expected.data_offset
                || geometry.region_bytes != expected.snapshot_region_bytes
                || (!clean
                    && (device.index.readable_len() != 0
                        || allocator.allocated_units() != 0
                        || allocator.reserved_units() != 0
                        || !device.snapshot.quarantine.borrow().is_empty()))
                || device.snapshot.pending.get().is_some()
                || device.failed.load(std::sync::atomic::Ordering::Acquire)
                || device.snapshot.in_flight.get()
                || device.snapshot.active_scopes.get() != 0
                || device.shared_region.borrow().is_some()
            {
                return Err(invalid());
            }
        }
        Ok(())
    }

    /// Install a coordinator on an idle, validated v2 assignment.
    /// A clean image must first be configured for recovery before initialization.
    ///
    /// # Safety
    /// The caller must hold the exclusive G3 fence and retain it until the store and all deferred
    /// I/O and readers have closed. The coordinator must not have been used before
    /// installation. No concurrent process may access the region.
    #[doc(hidden)] // integration test support
    pub unsafe fn install_fresh_region(
        &self,
        coordinator: super::region_coordinator::RegionCoordinator,
    ) -> crate::error::Result<()> {
        self.validate_region_assignment(coordinator.assignment())?;
        let devices = self.devices.borrow();
        let failed_devices = Rc::new(
            devices
                .iter()
                .map(|device| device.failed.clone())
                .collect::<Vec<_>>(),
        );
        let coordinator = Rc::new(RefCell::new(coordinator));
        for (ordinal, device) in devices.iter().enumerate() {
            *device.shared_region.borrow_mut() = Some(RegionBinding {
                coordinator: coordinator.clone(),
                ordinal,
                failed_devices: failed_devices.clone(),
            });
        }
        self.expected_clean.borrow_mut().take();
        Ok(())
    }

    /// Check the usable device indexes without yielding on the Agent thread.
    pub(crate) fn local_contains(&self, key: &Key) -> Option<bool> {
        if !self.ready() {
            return None;
        }
        let mut result = Some(false);
        for device in self.devices.borrow().iter() {
            if device.failed.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            match device.index.membership(key) {
                Some(true) => return Some(true),
                None => result = None,
                Some(false) => {}
            }
        }
        result
    }

    /// Create the (uninitialised) store. `rt` is the agent runtime of the calling thread;
    /// the POSIX agent is added to it as a [`NixlAsyncAgent`] by [`LocalStorage::init`] using
    /// `config.polling_interval` as the disk poll interval.
    pub fn new(rt: AgentRuntime, config: LocalG3Config) -> Self {
        Self {
            stages: StageMetrics::new(&config.telemetry_agent),
            rt,
            config,
            expected_region: RefCell::new(None),
            expected_clean: RefCell::new(None),
            expected_rebuild: Cell::new(false),
            live_region: RefCell::new(None),
            pending_live_region: RefCell::new(None),

            defer_timers: Cell::new(false),
            observer: Rc::new(RefCell::new(None)),
            nixl_agent: RefCell::new(None),
            lanes: RefCell::new(None),
            devices: RefCell::new(Vec::new()),
            snapshot_timers: RefCell::new(Vec::new()),
            files: RefCell::new(Vec::new()),
            regions: RefCell::new(FxHashMap::default()),
            next_region_id: Cell::new(1),
            state: Cell::new(Lifecycle::New),
            active_ops: Cell::new(0),
            fail_retired_store_for_test: Cell::new(false),
            payload_post_observer: RefCell::new(None),
            drained: Notify::new(),
            close_active: Cell::new(false),
            persistence_ready: Cell::new(false),
            persisted_mode: Cell::new(CloseMode::Discard),
            retirement_results: RefCell::new(Vec::new()),
            final_close: RefCell::new(CloseResult::default()),
        }
    }

    /// Observe an asynchronous payload write after native post and before status polling.
    /// The callback must not unwind or reenter the Agent. Only the direct, non-lane path
    /// invokes it; synchronous native completions do not invoke it.
    #[doc(hidden)] // test support
    pub fn set_payload_post_observer_for_test(&self, observer: Option<Rc<dyn Fn()>>) {
        *self.payload_post_observer.borrow_mut() = observer;
    }

    /// Install a synchronous shared-publication observer for recovery tests.
    /// Returns false when this LocalG3 has no shared region.
    #[doc(hidden)] // integration test support
    pub fn set_region_observer_for_test(
        &self,
        observer: Option<super::region_mapping::RegionPublicationObserver>,
    ) -> bool {
        if let Some(region) = self.live_region.borrow().as_ref() {
            region.set_observer(observer);
            return true;
        }
        let binding = self
            .devices
            .borrow()
            .first()
            .and_then(|device| device.shared_region.borrow().clone());
        if let Some(binding) = binding {
            binding
                .coordinator
                .borrow_mut()
                .set_publication_observer_for_test(observer);
            true
        } else {
            false
        }
    }

    /// Inject an item-level failed outcome after payload I/O retires, before publication.
    /// This does not simulate a NIXL request failure or mark the device failed.
    #[doc(hidden)] // deterministic integration test support
    pub fn fail_next_retired_store_for_test(&self) {
        self.fail_retired_store_for_test.set(true);
    }

    /// Number of payload lanes (`execute_threads`) that are running.
    #[doc(hidden)] // test support
    pub fn lane_count(&self) -> usize {
        self.lanes.borrow().as_ref().map_or(0, |l| l.len())
    }

    /// Install a fault-injection observer (tests only).
    #[doc(hidden)] // test support
    pub fn set_persistence_observer(&self, observer: Rc<dyn PersistenceObserver>) {
        *self.observer.borrow_mut() = Some(observer);
    }

    /// Publish the current index on every device using the shared snapshot protocol.
    pub(crate) async fn checkpoint(&self) -> crate::error::Result<()> {
        if !self.ready() {
            return Err(Error::runtime("local storage is not ready for checkpoint"));
        }
        // A snapshot taken while removals reuse extents at once could later be recovered with
        // keys whose extents hold other values.
        if self.config.ephemeral_index {
            return Err(Error::runtime(
                "checkpoint is not available with ephemeral_index",
            ));
        }
        let _guard = OpGuard::new(self);
        let devices = self.devices.borrow().clone();
        let results = futures_util::future::join_all(devices.into_iter().map(|device| async {
            let id = device.config.device_id;
            if super::snapshot_publication::checkpoint(self, device).await {
                Ok(())
            } else {
                Err(Error::runtime(format!(
                    "checkpoint failed on local device {id}"
                )))
            }
        }))
        .await;
        results.into_iter().collect()
    }

    /// Force a checkpoint on one device for persistence fault-injection tests.
    #[doc(hidden)] // test support
    pub async fn checkpoint_for_test(&self, id: DeviceId) -> CloseStatus {
        let Some(device) = self.find_device(id) else {
            return CloseStatus::IoError;
        };
        if super::snapshot_publication::checkpoint(self, device).await {
            CloseStatus::Success
        } else {
            CloseStatus::IoError
        }
    }

    /// Pause the next captured checkpoint until its resume notification.
    #[doc(hidden)] // test support
    pub fn pause_checkpoint_for_test(&self, id: DeviceId) -> Option<(Rc<Notify>, Rc<Notify>)> {
        let device = self.find_device(id)?;
        let entered = Rc::new(Notify::new());
        let resume = Rc::new(Notify::new());
        *device.snapshot.pause.borrow_mut() = Some(super::snapshot_state::CheckpointPause {
            entered: entered.clone(),
            resume: resume.clone(),
        });
        Some((entered, resume))
    }

    /// Hold a read lease until the returned guard is dropped.
    #[doc(hidden)] // test support
    pub fn hold_reader_for_test(&self, id: DeviceId, key: &Key, bytes: u64) -> Option<HeldReader> {
        let device = self.find_device(id)?;
        let result = device.index.begin_read(key, bytes);
        (result.status == Status::Success).then_some(HeldReader {
            device,
            token: result.token,
        })
    }

    /// Current lifecycle state.
    #[doc(hidden)] // test support
    pub fn lifecycle(&self) -> Lifecycle {
        self.state.get()
    }
}

impl LocalStorage for LocalG3 {
    async fn init(&self, configs: Vec<DeviceConfig>) -> InitStatus {
        let st = self.state.get();
        if self.close_active.get() || (st != Lifecycle::New && st != Lifecycle::Failed) {
            return InitStatus::Busy;
        }
        let validated = self.validate_configs(&configs);
        if validated != InitStatus::Success {
            return validated;
        }
        self.state.set(Lifecycle::Initializing);
        let _settle = InitSettle(self);
        if self.nixl_agent.borrow().is_some() || !self.files.borrow().is_empty() {
            // A previous failed initialisation could not retire its registrations.
            if !self.discard().await {
                return InitStatus::IoError;
            }
        }
        self.retirement_results.borrow_mut().clear();
        let initialized = self.initialize_files(&configs).await;
        if initialized != InitStatus::Success {
            let _ = self.discard().await; // a retained registration is retried later
            return initialized;
        }
        self.state.set(Lifecycle::Ready);
        // An ephemeral index publishes only at a clean close (`LocalG3Config::ephemeral_index`).
        if !self.config.ephemeral_index && !self.defer_timers.get() {
            super::snapshot_publication::start_timers(self);
        }
        InitStatus::Success
    }

    fn register_memory(&self, address: usize, length: u64) -> RegistrationResult {
        let fail = |status| RegistrationResult {
            status,
            token: RegistrationToken::default(),
        };
        if !self.ready() {
            return fail(RegistrationStatus::Busy);
        }
        if !valid_address(address, length) {
            return fail(RegistrationStatus::InvalidArgument);
        }
        let end = address + length as usize;
        if self
            .regions
            .borrow()
            .values()
            .any(|r| address < r.addr + r.len && r.addr < end)
        {
            return fail(RegistrationStatus::InvalidArgument);
        }
        let Some(ep) = self.nixl_agent.borrow().clone() else {
            return fail(RegistrationStatus::IoError);
        };
        let handle = match ep.agent().register_memory(
            &DramRegion {
                addr: address,
                len: length as usize,
            },
            None,
        ) {
            Ok(h) => h,
            Err(e) => {
                tracing::warn!(error = ?e, "g3: DRAM registration failed");
                return fail(RegistrationStatus::IoError);
            }
        };
        // IDs are never reused, so a stale token can never match a later registration.
        let id = self.next_region_id.get();
        self.next_region_id.set(id + 1);
        if let Some(l) = self.lanes.borrow().as_ref() {
            if !l.register_region(id, address, length as usize) {
                return fail(RegistrationStatus::IoError); // `handle` deregisters on drop
            }
        }
        self.regions.borrow_mut().insert(
            id,
            Region {
                addr: address,
                len: length as usize,
                _handle: handle,
            },
        );
        RegistrationResult {
            status: RegistrationStatus::Success,
            token: RegistrationToken { id },
        }
    }

    fn deregister_memory(&self, token: RegistrationToken) -> Status {
        if !self.ready() {
            return Status::Busy;
        }
        let removed = self.regions.borrow_mut().remove(&token.id);
        match removed {
            Some(_) => {
                if let Some(l) = self.lanes.borrow().as_ref() {
                    l.deregister_region(token.id);
                }
                Status::Success // dropping the handle deregisters
            }
            None => Status::InvalidArgument,
        }
    }

    fn locate(&self, keys: &[Key]) -> Vec<Vec<DeviceId>> {
        let mut result = vec![Vec::new(); keys.len()];
        if !self.ready() {
            return result;
        }
        let devices = self.devices.borrow();
        for (slot, key) in result.iter_mut().zip(keys) {
            for d in devices.iter() {
                if !d.failed.load(std::sync::atomic::Ordering::Acquire) && d.index.is_readable(key)
                {
                    slot.push(d.config.device_id);
                }
            }
        }
        result
    }

    fn list_keys(&self) -> Vec<KeyLocation> {
        let mut result = Vec::new();
        if !self.ready() {
            return result;
        }
        for d in self.devices.borrow().iter() {
            if d.failed.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            for r in d.index.records_sorted() {
                result.push(KeyLocation {
                    identity: r.identity,
                    device_id: d.config.device_id,
                });
            }
        }
        result
    }

    fn stats(&self, device_ids: &[DeviceId]) -> Vec<DeviceStats> {
        device_ids
            .iter()
            .map(|&id| {
                let mut s = DeviceStats {
                    device_id: id,
                    ..Default::default()
                };
                if let Some(d) = self.ready().then(|| self.find_device(id)).flatten() {
                    let g = d.geometry();
                    let counts = d.allocation_counts();
                    s.status =
                        if counts.is_err() || d.failed.load(std::sync::atomic::Ordering::Acquire) {
                            Status::IoError
                        } else {
                            Status::Success
                        };
                    s.unit_bytes = g.unit_bytes;
                    s.data_bytes = g.data_units * g.unit_bytes;
                    if let Ok((free, reserved, allocated)) = counts {
                        s.allocated_bytes = allocated * g.unit_bytes;
                        s.reserved_bytes = reserved * g.unit_bytes;
                        s.free_bytes = free * g.unit_bytes;
                    }
                    s.live_records = d.index.readable_len() as u64;
                }
                s
            })
            .collect()
    }

    fn identities(&self, device_ids: &[DeviceId]) -> Vec<DeviceIdentity> {
        device_ids
            .iter()
            .map(|&id| {
                let mut r = DeviceIdentity {
                    device_id: id,
                    ..Default::default()
                };
                if let Some(d) = self.ready().then(|| self.find_device(id)).flatten() {
                    r.uuid = super::format::uuid_to_string(&d.header.borrow().uuid);
                    r.generation = "1".into();
                    r.status = Status::Success;
                }
                r
            })
            .collect()
    }

    async fn load(&self, transfers: Vec<Transfer>) -> BatchResult {
        if !self.ready() {
            return BatchResult::rejected(Status::Busy);
        }
        if !self.valid_transfers(&transfers) {
            return BatchResult::rejected(Status::InvalidArgument);
        }
        let _guard = OpGuard::new(self);
        // Leases block remove() until this batch returns.
        let mut leases = self.resolve_and_lock(&transfers);
        drop(transfers);
        if !all_succeeded(&leases.items) {
            replace_success(&mut leases.items, Status::Cancelled);
            return BatchResult::from_items(statuses(&leases.items));
        }
        let Some(ep) = self.nixl_agent.borrow().clone() else {
            fail_request(&mut leases.items);
            return BatchResult::from_items(statuses(&leases.items));
        };
        if !self
            .post(XferOp::Read, &ep, &leases.items, leases.keepalive())
            .await
        {
            fail_request(&mut leases.items);
        }
        BatchResult::from_items(statuses(&leases.items))
    }

    async fn store(&self, transfers: Vec<Transfer>) -> BatchResult {
        if !self.ready() {
            return BatchResult::rejected(Status::Busy);
        }
        if !self.valid_transfers(&transfers) {
            return BatchResult::rejected(Status::InvalidArgument);
        }
        let _guard = OpGuard::new(self);
        // Reservations stay invisible to readers until commit.
        let mut res = self.resolve_and_reserve(&transfers);
        drop(transfers);
        if !all_succeeded(&res.items) {
            return BatchResult {
                status: Status::Success,
                items: res.rollback(),
            };
        }
        let Some(ep) = self.nixl_agent.borrow().clone() else {
            fail_request(&mut res.items);
            return BatchResult {
                status: Status::Success,
                items: res.rollback(),
            };
        };
        let items = if self
            .post(XferOp::Write, &ep, &res.items, res.keepalive())
            .await
        {
            if self.fail_retired_store_for_test.replace(false) {
                for item in res.items.iter_mut().filter(|item| item.active) {
                    item.status = Status::IoError;
                }
                res.rollback()
            } else {
                res.commit()
            }
        } else {
            fail_request(&mut res.items);
            res.rollback()
        };
        BatchResult {
            status: Status::Success,
            items,
        }
    }

    async fn remove(&self, keys_and_device_ids: Vec<Removal>) -> BatchResult {
        if !self.ready() {
            return BatchResult::rejected(Status::Busy);
        }
        let mut seen: FxHashSet<&Key> = FxHashSet::default();
        if keys_and_device_ids
            .iter()
            .any(|r| !valid_key_default(&r.identity) || !seen.insert(&r.identity))
        {
            return BatchResult::rejected(Status::InvalidArgument);
        }
        drop(seen);
        let _guard = OpGuard::new(self);
        let Some(ep) = self.nixl_agent.borrow().clone() else {
            return BatchResult::rejected(Status::IoError);
        };
        let io = super::snapshot_publication::SnapshotIo {
            ep,
            observer: self.observer.clone(),
        };
        let work: Vec<_> = keys_and_device_ids
            .into_iter()
            .map(|item| {
                let device = self.find_device(item.device_id);
                (item, device)
            })
            .collect();
        let mut devices = FxHashMap::default();
        for (_, device) in &work {
            if let Some(device) = device {
                devices
                    .entry(device.config.device_id)
                    .or_insert_with(|| device.clone());
            }
        }
        for device in devices.values() {
            device
                .snapshot
                .active_scopes
                .set(device.snapshot.active_scopes.get() + 1);
        }
        let rt = self.rt.clone();
        let worker_rt = rt.clone();
        let ephemeral = self.config.ephemeral_index;
        let mut future = Box::pin(async move {
            let _scope = RemovalScopeGuard(devices.values().cloned().collect());
            let mut results = Vec::with_capacity(work.len());
            for (item, device) in &work {
                let status = if let Some(device) = device {
                    remove_one(device, &item.identity, 0, ephemeral).await
                } else {
                    Status::NotFound
                };
                results.push(status);
            }
            if !ephemeral {
                checkpoint_removed(&worker_rt, &io, &devices, &work, &mut results).await;
            }
            BatchResult {
                status: Status::Success,
                items: results,
            }
        });
        match futures_util::poll!(future.as_mut()) {
            std::task::Poll::Ready(result) => result,
            std::task::Poll::Pending => rt
                .spawn_tracked(future)
                .await
                .unwrap_or_else(|_| BatchResult::rejected(Status::IoError)),
        }
    }

    async fn close(&self, mode: CloseMode) -> CloseResult {
        self.close_impl(mode, true).await
    }
}

/// Name of the POSIX NIXL agent (a local transfer: the "remote" agent is itself).
pub(super) const AGENT_NAME: &str = "local_g3";

impl LocalG3 {
    /// Close the owned store. The Agent shuts down its runtime even if persistence fails.
    pub(crate) async fn close_for_shutdown(&self, mode: CloseMode) -> CloseResult {
        self.close_impl(mode, false).await
    }

    async fn close_impl(&self, mode: CloseMode, keep_for_retry: bool) -> CloseResult {
        if self.state.get() == Lifecycle::Closed {
            return self.final_close.borrow().clone();
        }
        let shared = self.has_live_region()
            || self
                .devices
                .borrow()
                .iter()
                .any(|device| device.shared_region.borrow().is_some());
        if mode == CloseMode::Discard && shared {
            return CloseResult {
                status: CloseStatus::IoError,
                ..Default::default()
            };
        }
        if self.state.get() == Lifecycle::Initializing || self.close_active.get() {
            return CloseResult {
                status: CloseStatus::Busy,
                ..Default::default()
            };
        }
        self.close_active.set(true);
        let _done = CloseDone(&self.close_active);
        if self.state.get() == Lifecycle::Failed {
            // Failed initialisation never published a usable device set: retry registration
            // cleanup, not snapshot persistence.
            if !self.discard().await {
                return CloseResult {
                    status: CloseStatus::IoError,
                    ..Default::default()
                };
            }
            self.final_close.borrow_mut().resources_retired = true;
            self.state.set(Lifecycle::Closed);
            return self.final_close.borrow().clone();
        }
        self.state.set(Lifecycle::Closing);
        for timer in self.snapshot_timers.borrow_mut().drain(..) {
            timer.abort();
        }
        self.drain_operations().await;
        let devices = self.devices.borrow().clone();
        for device in devices {
            loop {
                let notified = device.snapshot.changed.notified();
                if device.snapshot.active_scopes.get() == 0 && !device.snapshot.in_flight.get() {
                    break;
                }
                notified.await;
            }
        }
        if self.nixl_agent.borrow().is_some() {
            if !self.persistence_ready.get() || mode != self.persisted_mode.get() {
                let mut persisted = self.persist(mode).await;
                if persisted.status != CloseStatus::Success {
                    if !keep_for_retry && !shared && self.discard().await {
                        persisted.resources_retired = true;
                        *self.final_close.borrow_mut() = persisted.clone();
                        self.state.set(Lifecycle::Closed);
                    }
                    return persisted;
                }
                self.persistence_ready.set(true);
                self.persisted_mode.set(mode);
            }
            // Posted requests (also those of cancelled futures) may still use the registered
            // memory and the file descriptors: wait for them, or leak instead of closing.
            if !self.wait_requests_done(Duration::from_secs(5)).await {
                tracing::warn!("local storage: posted transfers still running; files left open");
                return CloseResult {
                    status: CloseStatus::IoError,
                    ..Default::default()
                };
            }
            self.clear_regions(); // deregisters the DRAM
            let mut retired = self.retire_files().await;
            if shared && retired.status != CloseStatus::Success {
                retired.resources_retired = false;
            }
            *self.final_close.borrow_mut() = retired.clone();
            if !retired.resources_retired {
                return retired;
            }
            *self.nixl_agent.borrow_mut() = None;
            self.stop_lanes();
        } else {
            self.final_close.borrow_mut().resources_retired = true;
        }
        for device in self.devices.borrow().iter() {
            device.shared_region.borrow_mut().take();
        }
        if let Some(region) = self.live_region.borrow_mut().take() {
            region.detach();
        }
        self.state.set(Lifecycle::Closed);
        self.final_close.borrow().clone()
    }

    /// Drop all DRAM registrations on the main agent and every lane.
    pub(super) fn clear_regions(&self) {
        self.regions.borrow_mut().clear();
        if let Some(l) = self.lanes.borrow().as_ref() {
            l.clear_regions();
        }
    }

    /// Join the lane threads (after their registrations were retired).
    pub(super) fn stop_lanes(&self) {
        if let Some(l) = self.lanes.borrow_mut().take() {
            l.shutdown();
        }
    }

    fn ready(&self) -> bool {
        self.state.get() == Lifecycle::Ready
    }

    fn find_device(&self, id: DeviceId) -> Option<Rc<Device>> {
        self.devices
            .borrow()
            .iter()
            .find(|d| d.config.device_id == id)
            .cloned()
    }

    fn valid_transfers(&self, transfers: &[Transfer]) -> bool {
        let regions = self.regions.borrow();
        let mut seen: FxHashSet<&Key> =
            FxHashSet::with_capacity_and_hasher(transfers.len(), Default::default());
        transfers.iter().all(|t| {
            valid_key_default(&t.identity)
                && valid_address(t.address, t.logical_bytes)
                && regions.contains_key(&t.registration.id)
                && t.registration.id != 0
                && seen.insert(&t.identity)
        })
        // Buffer overlap, task concurrency and region containment are the caller's duty.
    }

    fn validate_item(&self, t: &Transfer) -> Result<Rc<Device>, Status> {
        let device = self.find_device(t.device_id).ok_or(Status::NotFound)?;
        if device.failed.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Status::IoError);
        }
        let c = &device.config;
        if !valid_key(&t.identity, c.max_key_bytes) || t.logical_bytes < c.min_object_bytes {
            return Err(Status::InvalidArgument);
        }
        // An object larger than the data area can never be stored; `div_ceil` cannot overflow.
        if t.logical_bytes.div_ceil(c.unit_bytes) > device.geometry().data_units {
            return Err(Status::InvalidArgument);
        }
        if c.direct_io && !t.address.is_multiple_of(HEADER_BYTES) {
            return Err(Status::InvalidArgument); // O_DIRECT needs 4096-byte-aligned memory
        }
        Ok(device)
    }

    /// Resolve keys and reserve index entries and extents for new values.
    fn resolve_and_reserve(&self, transfers: &[Transfer]) -> StoreReservations {
        let live = self.live_region.borrow().clone();
        let mut items = Vec::with_capacity(transfers.len());
        for t in transfers {
            let mut item = Item::of(t);
            match self.validate_item(t) {
                Ok(d) => item.device = Some(d),
                Err(s) => {
                    item.status = s;
                    items.push(item);
                    continue;
                }
            }
            let device = item.device.clone().expect("set above");
            item.bytes = transfer_bytes(&device.config, t.logical_bytes);
            if let Some(region) = live.as_ref() {
                match region.read(|image| Ok(image.owns_key(&t.identity))) {
                    Ok(true) => {}
                    Ok(false) => {
                        item.status = Status::InvalidArgument;
                        items.push(item);
                        continue;
                    }
                    Err(status) => {
                        item.status = status;
                        items.push(item);
                        continue;
                    }
                }
            }
            item.entry = device.index.reserve_store(&t.identity, t.logical_bytes);
            item.status = item.entry.status;
            if item.status != Status::Success || item.entry.already_readable {
                items.push(item); // an existing same-length value needs no space or I/O
                continue;
            }
            // validate_item bounded the unit count by the data area.
            let units = t.logical_bytes.div_ceil(device.config.unit_bytes);
            if let Some(region) = live.as_ref() {
                let ordinal = self
                    .devices
                    .borrow()
                    .iter()
                    .position(|d| Rc::ptr_eq(d, &device))
                    .expect("device remains listed during reservation");
                Self::reserve_live_item(&mut item, &device, region, ordinal, units);
                items.push(item);
                continue;
            }
            let allocation = device.allocator.borrow_mut().reserve(units);
            match allocation {
                Ok(region) => {
                    item.entry.record.first_unit = region.first_unit;
                    item.entry.record.unit_count = region.unit_count;
                    let binding = device.shared_region.borrow().clone();
                    let protected = binding.as_ref().is_none_or(|binding| {
                        binding
                            .coordinator
                            .borrow_mut()
                            .reserve(
                                binding.ordinal,
                                &item.entry.token,
                                region.first_unit,
                                region.unit_count,
                                item.entry.record.logical_bytes,
                            )
                            .is_ok()
                    });
                    if protected {
                        item.active = true;
                    } else {
                        if !device.allocator.borrow_mut().release(region) {
                            if let Some(binding) = binding {
                                binding.fail_group();
                            }
                        }
                        item.status = device.index.complete_store(
                            &item.entry.token,
                            &item.entry.record,
                            Status::IoError,
                        );
                    }
                }
                Err(status) => {
                    item.status =
                        device
                            .index
                            .complete_store(&item.entry.token, &item.entry.record, status);
                }
            }
            items.push(item);
        }
        StoreReservations {
            items,
            pin: Rc::default(),
        }
    }

    fn reserve_live_item(
        item: &mut Item,
        device: &Device,
        region: &Rc<super::live_region::LiveRegion>,
        ordinal: usize,
        units: u64,
    ) {
        use super::region_layout::{RegionProtection, RegionProtectionKind};
        let token = &item.entry.token;
        let reserved = region
            .transact(|image| {
                let allocation = match image.allocator(ordinal)?.reserve(units) {
                    Ok(extent) => extent,
                    Err(status @ (Status::FragmentationFull | Status::DiskFull)) => {
                        return Ok(Err(status))
                    }
                    Err(status) => return Err(status),
                };
                let protection = RegionProtection {
                    device_ordinal: ordinal,
                    first_unit: allocation.first_unit,
                    unit_count: allocation.unit_count,
                    cutoff: 0,
                    kind: RegionProtectionKind::Reservation,
                    authority_mask: 0,
                };
                image.append_protection(protection)?;
                let mut progress = image.progress(ordinal)?;
                progress.next_allocation_id = token.allocation_id.checked_add(1).unwrap_or(0);
                progress.next_generation = token.generation.checked_add(1).unwrap_or(0);
                image.set_progress(ordinal, progress)?;
                Ok(Ok(protection))
            })
            .and_then(|result| result);
        match reserved {
            Ok(protection) => {
                item.entry.record.first_unit = protection.first_unit;
                item.entry.record.unit_count = protection.unit_count;
                item.live_reservation = Some((region.clone(), protection));
                item.active = true;
            }
            Err(status) => {
                item.status = device
                    .index
                    .complete_store(token, &item.entry.record, status);
                if status == Status::IoError {
                    device
                        .failed
                        .store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }
    }

    /// Resolve keys to extents and take a read lease for each resolvable item.
    fn resolve_and_lock(&self, transfers: &[Transfer]) -> ReadLeases {
        let mut items = Vec::with_capacity(transfers.len());
        for t in transfers {
            let mut item = Item::of(t);
            match self.validate_item(t) {
                Ok(d) => {
                    item.bytes = transfer_bytes(&d.config, t.logical_bytes);
                    item.entry = d.index.begin_read(&t.identity, t.logical_bytes);
                    item.status = item.entry.status;
                    item.active = item.status == Status::Success;
                    item.device = Some(d);
                }
                Err(s) => item.status = s,
            }
            items.push(item);
        }
        ReadLeases {
            items,
            pin: Rc::default(),
        }
    }

    /// Post the active items as ONE native request of caller buffers (one descriptor list
    /// per batch, not per object). `true` on success.
    async fn post(&self, op: XferOp, ep: &NixlAsyncAgent, items: &[Item], keep: Keepalive) -> bool {
        let lanes = self.lanes.borrow().clone();
        if let Some(lanes) = lanes {
            let mut payload = Payload {
                op,
                local: Vec::with_capacity(items.len()),
                remote: Vec::with_capacity(items.len()),
                info: trace_of(op, items),
                bytes: 0,
                queued_at: telemetry::start_timing(),
                stages: self.stages.clone(),
            };
            for item in items.iter().filter(|i| i.active) {
                let Some(device) = &item.device else { continue };
                let offset = device.geometry().data_offset
                    + item.entry.record.first_unit * device.config.unit_bytes;
                payload.bytes += item.bytes;
                payload.local.push((item.address, item.bytes as usize));
                payload
                    .remote
                    .push((offset as usize, item.bytes as usize, device.fd as u64));
            }
            if payload.local.is_empty() {
                return true; // only already-stored values in a store batch
            }
            if let Some(ok) = lanes.execute(&self.rt, payload, keep).await {
                return ok;
            }
            return false;
        }
        let mut local = match XferDescList::new(MemType::Dram) {
            Ok(l) => l,
            Err(_) => return false,
        };
        let mut remote = match XferDescList::new(MemType::File) {
            Ok(l) => l,
            Err(_) => return false,
        };
        let mut count = 0usize;
        let mut payload_bytes = 0u64;
        for item in items.iter().filter(|i| i.active) {
            let Some(device) = &item.device else {
                continue; // cannot happen: active items have a device
            };
            let offset = device.geometry().data_offset
                + item.entry.record.first_unit * device.config.unit_bytes;
            local.add_desc(item.address, item.bytes as usize, 0);
            remote.add_desc(offset as usize, item.bytes as usize, device.fd as u64);
            payload_bytes += item.bytes;
            count += 1;
        }
        if count == 0 {
            return true; // only already-stored values in a store batch
        }
        let info = trace_of(op, items);
        self.run_xfer(op, ep, &local, &remote, keep, Some((payload_bytes, &info)))
            .await
    }

    /// Transfer `local` <-> `remote` on the POSIX agent; `observe` = (payload bytes, trace)
    /// counts it in the request metrics and traces it.
    pub(super) async fn run_xfer(
        &self,
        op: XferOp,
        ep: &NixlAsyncAgent,
        local: &XferDescList<'_>,
        remote: &XferDescList<'_>,
        keep: Keepalive,
        observe: Option<(u64, &XferTraceInfo)>,
    ) -> bool {
        let res = match observe {
            Some((bytes, info)) => {
                let observer = if op == XferOp::Write {
                    self.payload_post_observer.borrow().clone()
                } else {
                    None
                };
                if let Some(observer) = observer {
                    ep.transfer_with_post_observer(
                        op, local, remote, AGENT_NAME, keep, bytes, info, observer,
                    )
                    .await
                } else {
                    ep.transfer_observed(op, local, remote, AGENT_NAME, keep, bytes, info)
                        .await
                }
            }
            None => ep.transfer(op, local, remote, AGENT_NAME, keep).await,
        };
        match res {
            Ok(()) => true,
            Err(crate::nixl_rt::Error::CreateXfer(e)) => {
                tracing::warn!(error = ?e, "g3: create_xfer_req failed");
                false
            }
            Err(e) => {
                tracing::warn!(error = ?e, "g3: transfer failed");
                false
            }
        }
    }

    /// Wait until every admitted load/store/remove finished.
    pub(super) async fn drain_operations(&self) {
        while self.active_ops.get() != 0 {
            self.drained.notified().await;
        }
    }
}

impl Drop for LocalG3 {
    fn drop(&mut self) {
        for timer in self.snapshot_timers.get_mut().drain(..) {
            timer.abort();
        }
        let pending = self
            .nixl_agent
            .get_mut()
            .as_ref()
            .is_some_and(|agent| agent.pending_len() != 0)
            || self.devices.get_mut().iter().any(|device| {
                device.snapshot.in_flight.get() || device.snapshot.active_scopes.get() != 0
            });
        if !pending {
            return;
        }
        // Posted work can still access registered memory and files.
        std::mem::forget(self.nixl_agent.get_mut().take());
        std::mem::forget(self.lanes.get_mut().take());
        std::mem::forget(std::mem::take(self.files.get_mut()));
        std::mem::forget(std::mem::take(self.regions.get_mut()));
        std::mem::forget(std::mem::take(self.devices.get_mut()));
    }
}

/// Registered DRAM range handed to NIXL (never owns the memory).
#[derive(Debug)]
pub(super) struct DramRegion {
    pub addr: usize,
    pub len: usize,
}

impl MemoryRegion for DramRegion {
    /// # Safety
    ///
    /// `addr`/`len` describe memory owned by the caller of `register_memory`, who must keep it
    /// mapped until the registration is removed (the transfer keepalive holds the registration).
    unsafe fn as_ptr(&self) -> *const u8 {
        self.addr as *const u8
    }
    fn size(&self) -> usize {
        self.len
    }
}

impl NixlDescriptor for DramRegion {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
}

/// An open device file registered with the POSIX backend (address 0, `dev_id = fd`).
#[derive(Debug)]
pub(super) struct FileRegion {
    pub fd: i32,
    pub len: usize,
}

impl MemoryRegion for FileRegion {
    /// # Safety
    ///
    /// Always null: the region is the file descriptor in `fd`, never dereferenced as memory.
    unsafe fn as_ptr(&self) -> *const u8 {
        std::ptr::null()
    }
    fn size(&self) -> usize {
        self.len
    }
}

impl NixlDescriptor for FileRegion {
    fn mem_type(&self) -> MemType {
        MemType::File
    }
    fn device_id(&self) -> u64 {
        self.fd as u64
    }
}

/// 4096-aligned zeroed heap buffer for O_DIRECT metadata I/O.
pub(super) struct AlignedBuf(Rc<RawBuf>);

/// The allocation behind [`AlignedBuf`]; shared so a posted transfer can outlive its owner.
struct RawBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    pub(super) fn new(len: usize) -> Option<Self> {
        let layout = std::alloc::Layout::from_size_align(len.max(1), 4096).ok()?;
        // SAFETY: layout has non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        (!ptr.is_null()).then(|| Self(Rc::new(RawBuf { ptr, len })))
    }
    pub(super) fn addr(&self) -> usize {
        self.0.ptr as usize
    }
    pub(super) fn len(&self) -> usize {
        self.0.len
    }
    pub(super) fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr/len describe our live allocation.
        unsafe { std::slice::from_raw_parts(self.0.ptr, self.0.len) }
    }
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the buffer is only written through the (unique) owner while no transfer
        // is in flight; transfers hold clones of the handle only for their duration.
        unsafe { std::slice::from_raw_parts_mut(self.0.ptr, self.0.len) }
    }
    /// A second handle that keeps the allocation alive (for transfer keepalives).
    pub(super) fn handle(&self) -> Keepalive {
        Keepalive::new(self.0.clone())
    }
}

impl Drop for RawBuf {
    fn drop(&mut self) {
        if let Ok(layout) = std::alloc::Layout::from_size_align(self.len.max(1), 4096) {
            // SAFETY: allocated in `new` with the identical layout.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

/// Test-only owned read lease.
#[doc(hidden)] // test support
pub struct HeldReader {
    device: Rc<Device>,
    token: super::device_index::EntryToken,
}

impl Drop for HeldReader {
    fn drop(&mut self) {
        self.device.index.release_read(&self.token);
    }
}

/// Shared-region ownership retained by devices and deferred I/O completion.
#[derive(Clone)]
pub(super) struct RegionBinding {
    pub coordinator: Rc<RefCell<super::region_coordinator::RegionCoordinator>>,
    pub ordinal: usize,
    pub failed_devices: Rc<Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>>,
}

impl RegionBinding {
    pub fn fail_group(&self) {
        self.coordinator.borrow_mut().poison();
        for failed in self.failed_devices.iter() {
            failed.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// One file's configuration, geometry and validated in-memory state (`g3Device`).
pub(super) struct Device {
    pub config: DeviceConfig,
    pub header: RefCell<FileHeader>,
    pub index: DeviceIndex,
    pub snapshot: super::snapshot_state::SnapshotState,
    pub allocator: RefCell<ExtentAllocator>,
    pub shared_region: RefCell<Option<RegionBinding>>,
    pub live: Option<(Rc<super::live_region::LiveRegion>, usize)>,
    pub failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Open descriptor, also the NIXL FILE_SEG device id.
    pub fd: i32,
}

impl Device {
    fn allocation_counts(&self) -> Result<(u64, u64, u64), Status> {
        if let Some((region, ordinal)) = &self.live {
            return region.inspect(|image| {
                let allocator = image.allocator(*ordinal)?;
                Ok((
                    allocator.free_units(),
                    allocator.reserved_units(),
                    allocator.allocated_units(),
                ))
            });
        }
        let allocator = self.allocator.borrow();
        Ok((
            allocator.free_units(),
            allocator.reserved_units(),
            allocator.allocated_units(),
        ))
    }

    fn can_allocate_after_releasing(&self, count: u64, extents: &[Extent]) -> bool {
        if let Some((region, ordinal)) = &self.live {
            return region
                .inspect(|image| {
                    let allocator = image.allocator(*ordinal)?;
                    Ok(allocator.can_allocate_after_releasing(count, extents.iter().copied()))
                })
                .unwrap_or(false);
        }
        let allocator = self.allocator.borrow();
        if extents.is_empty() {
            allocator.can_allocate(count)
        } else {
            allocator.can_allocate_after_releasing(count, extents.iter().copied())
        }
    }

    pub(super) fn geometry(&self) -> DeviceGeometry {
        self.header.borrow().geometry
    }
}

/// A registered caller DRAM range.
pub(super) struct Region {
    pub addr: usize,
    pub len: usize,
    /// Dropping deregisters from NIXL.
    pub _handle: RegistrationHandle,
}

/// File registered with NIXL; the handle deregisters on drop, then the fd is closed.
pub(super) struct FileEntry {
    pub device_id: DeviceId,
    pub fd: i32,
    pub handle: Option<RegistrationHandle>,
}

/// Per-item batch state.
struct Item {
    device: Option<Rc<Device>>,
    live_reservation: Option<(
        Rc<super::live_region::LiveRegion>,
        super::region_layout::RegionProtection,
    )>,
    entry: EntryResult,
    address: usize,
    /// `logical_bytes`, padded to 4096 for O_DIRECT.
    bytes: u64,
    status: Status,
    /// Holds a read lease or a store reservation.
    active: bool,
    trace: Context,
    key_trace: Context,
    key_span: &'static str,
}

impl Item {
    fn new(address: usize) -> Self {
        Self {
            device: None,
            live_reservation: None,
            entry: EntryResult::default(),
            address,
            bytes: 0,
            status: Status::Success,
            active: false,
            trace: Context::default(),
            key_trace: Context::default(),
            key_span: "",
        }
    }

    fn of(t: &Transfer) -> Self {
        let mut item = Item::new(t.address);
        item.trace = t.trace;
        item.key_trace = t.key_trace;
        item.key_span = t.key_span;
        item
    }
}

/// Where the spans of the request made of `items` go.
fn trace_of(op: XferOp, items: &[Item]) -> XferTraceInfo {
    let mut info = XferTraceInfo::default();
    if !telemetry::detail_at_least(Detail::Chunk) {
        return info;
    }
    let keyed = telemetry::detail_at_least(Detail::Key);
    let mut key_span = ""; // The items of one request share a name.
    for item in items.iter().filter(|i| i.active) {
        if !info.parent.valid() {
            info.parent = item.trace;
        }
        if keyed && item.key_trace.valid() {
            info.keys.push(item.key_trace);
            key_span = item.key_span;
        }
    }
    info.key_span_name = if !key_span.is_empty() {
        key_span
    } else if op == XferOp::Write {
        "key.ssd_write"
    } else {
        "key.ssd_read"
    };
    info
}

fn all_succeeded(items: &[Item]) -> bool {
    items.iter().all(|i| i.status == Status::Success)
}

fn replace_success(items: &mut [Item], status: Status) {
    for item in items.iter_mut().filter(|i| i.status == Status::Success) {
        item.status = status;
    }
}

/// A failed request does not identify which descriptors completed.
fn fail_request(items: &mut [Item]) {
    for item in items.iter_mut().filter(|i| i.active) {
        item.status = Status::IoError;
        if let Some(d) = &item.device {
            d.failed.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

fn statuses(items: &[Item]) -> Vec<Status> {
    items.iter().map(|i| i.status).collect()
}

/// Defers the release of a buffer owner while a posted transfer still uses it.
///
/// The owner (`ReadLeases`, `StoreReservations`) hands out [`Pin`]s that travel with the
/// pending request (`NixlAsyncAgent::transfer` keepalive). If the owner is dropped while pinned
/// (e.g. the awaiting future was dropped), its content moves here and is released when the
/// last pin goes away, i.e. after the request completed.
struct PinCell<T> {
    deferred: RefCell<Option<T>>,
}

impl<T> Default for PinCell<T> {
    fn default() -> Self {
        Self {
            deferred: RefCell::new(None),
        }
    }
}

/// Keeps a buffer owner's resources alive until dropped.
struct Pin<T>(Rc<PinCell<T>>);

impl<T> Drop for Pin<T> {
    fn drop(&mut self) {
        // Pins are counted by the `Rc`: only the last one (the owner is already gone when
        // something is deferred) releases the deferred owner.
        if Rc::strong_count(&self.0) > 1 {
            return;
        }
        let deferred = self.0.deferred.borrow_mut().take();
        drop(deferred); // runs the owner's release logic
    }
}

/// Read leases of one load batch; released on drop.
struct ReadLeases {
    items: Vec<Item>,
    pin: Rc<PinCell<ReadLeases>>,
}

impl ReadLeases {
    /// Keepalive for a transfer using the leased extents / caller buffers.
    fn keepalive(&self) -> Keepalive {
        Keepalive::new(Pin(self.pin.clone()))
    }
}

impl Drop for ReadLeases {
    fn drop(&mut self) {
        if Rc::strong_count(&self.pin) > 1 {
            // A posted transfer still reads these extents: release when it is done.
            let items = std::mem::take(&mut self.items);
            *self.pin.deferred.borrow_mut() = Some(ReadLeases {
                items,
                pin: Rc::default(),
            });
            return;
        }
        for item in self.items.iter().filter(|i| i.active) {
            if let Some(d) = &item.device {
                d.index.release_read(&item.entry.token);
            }
        }
    }
}

/// Index reservations and extents of one store batch; rolled back on drop.
struct StoreReservations {
    items: Vec<Item>,
    pin: Rc<PinCell<StoreReservations>>,
}

impl StoreReservations {
    /// Keepalive for a transfer writing into the reserved extents.
    fn keepalive(&self) -> Keepalive {
        Keepalive::new(Pin(self.pin.clone()))
    }

    fn finish_item(item: &mut Item) {
        if !item.active {
            return;
        }
        item.active = false;
        let Some(device) = item.device.clone() else {
            return;
        };
        let alloc = Extent::new(item.entry.record.first_unit, item.entry.record.unit_count);
        let success = item.status == Status::Success;
        let retired = {
            let mut a = device.allocator.borrow_mut();
            if success {
                a.commit(alloc)
            } else {
                a.release(alloc)
            }
        };
        if !retired {
            if let Some(binding) = device.shared_region.borrow().as_ref() {
                binding.fail_group();
            }
            item.status = Status::IoError;
            device
                .failed
                .store(true, std::sync::atomic::Ordering::Release);
        }
        let status =
            device
                .index
                .complete_store(&item.entry.token, &item.entry.record, item.status);
        if status != item.status {
            if let Some(binding) = device.shared_region.borrow().as_ref() {
                binding.fail_group();
            }
            if item.status == Status::Success {
                device.allocator.borrow_mut().release(alloc);
            }
            item.status = Status::IoError;
            device
                .failed
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    fn finish_live(&mut self, region: Rc<super::live_region::LiveRegion>) -> Vec<Status> {
        let result = region.transact(|image| {
            for item in self.items.iter_mut().filter(|item| item.active) {
                let (owner, protection) = item.live_reservation.as_ref().ok_or(Status::IoError)?;
                if !Rc::ptr_eq(owner, &region) {
                    return Err(Status::IoError);
                }
                let extent = Extent::new(protection.first_unit, protection.unit_count);
                let mut allocator = image.allocator(protection.device_ordinal)?;
                let retired = if item.status == Status::Success {
                    allocator.commit(extent)
                } else {
                    allocator.release(extent)
                };
                if !retired {
                    return Err(Status::IoError);
                }
                image.remove_protection(*protection)?;
                let device = item.device.as_ref().ok_or(Status::IoError)?;
                device.index.complete_live_store(
                    image,
                    &item.entry.token,
                    &item.entry.record,
                    item.status,
                )?;
            }
            Ok(())
        });
        for item in self.items.iter_mut().filter(|item| item.active) {
            item.active = false;
            if result.is_err() {
                item.status = Status::IoError;
                if let Some(device) = &item.device {
                    device
                        .failed
                        .store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }
        statuses(&self.items)
    }

    fn finish(&mut self) -> Vec<Status> {
        if let Some(region) = self
            .items
            .iter()
            .filter(|item| item.active)
            .find_map(|item| {
                item.live_reservation
                    .as_ref()
                    .map(|(region, _)| region.clone())
            })
        {
            return self.finish_live(region);
        }

        let mut group: Option<RegionBinding> = None;
        let mut mismatch = false;
        let mut completions = Vec::new();
        for item in self.items.iter().filter(|item| item.active) {
            if let Some(binding) = item
                .device
                .as_ref()
                .and_then(|device| device.shared_region.borrow().clone())
            {
                if group.as_ref().is_some_and(|previous| {
                    !Rc::ptr_eq(&previous.coordinator, &binding.coordinator)
                }) {
                    binding.fail_group();
                    if let Some(previous) = &group {
                        previous.fail_group();
                    }
                    mismatch = true;
                    break;
                }
                completions.push(super::region_coordinator::RegionCompletion {
                    device: binding.ordinal,
                    token: item.entry.token.clone(),
                    first_unit: item.entry.record.first_unit,
                    record: (item.status == Status::Success).then(|| item.entry.record.clone()),
                });
                group = Some(binding);
            }
        }
        if mismatch {
            for item in &mut self.items {
                if item.active {
                    item.status = Status::IoError;
                }
            }
            return self
                .items
                .iter_mut()
                .map(|item| {
                    Self::finish_item(item);
                    item.status
                })
                .collect();
        }
        if let Some(binding) = group {
            let outcome = binding.coordinator.borrow_mut().finish_batch(completions);
            if outcome.is_err() {
                binding.fail_group();
                for item in &mut self.items {
                    if item.active {
                        item.status = Status::IoError;
                    }
                }
            }
        }
        self.items
            .iter_mut()
            .map(|item| {
                Self::finish_item(item);
                item.status
            })
            .collect()
    }

    /// Publish written items; returns final statuses.
    fn commit(&mut self) -> Vec<Status> {
        let mut counts = FxHashMap::<DeviceId, (Rc<Device>, usize)>::default();
        for item in self.items.iter().filter(|item| item.active) {
            if let Some(device) = item.device.as_ref() {
                let entry = counts
                    .entry(device.config.device_id)
                    .or_insert_with(|| (device.clone(), 0));
                entry.1 += 1;
            }
        }
        if counts
            .values()
            .any(|(device, count)| !device.index.can_publish_mutations(*count))
        {
            if let Some(item) = self.items.iter_mut().find(|item| item.active) {
                item.status = Status::IoError;
            }
            return self.rollback();
        }
        self.finish()
    }

    /// Report otherwise-successful items CANCELLED and free their space.
    fn rollback(&mut self) -> Vec<Status> {
        replace_success(&mut self.items, Status::Cancelled);
        if Rc::strong_count(&self.pin) > 1 {
            let statuses = statuses(&self.items);
            let items = std::mem::take(&mut self.items);
            *self.pin.deferred.borrow_mut() = Some(StoreReservations {
                items,
                pin: Rc::default(),
            });
            return statuses;
        }
        self.finish()
    }
}

impl Drop for StoreReservations {
    fn drop(&mut self) {
        if !self.items.is_empty() && Rc::strong_count(&self.pin) > 1 {
            // A posted transfer still writes these extents: roll back when it is done.
            let items = std::mem::take(&mut self.items);
            *self.pin.deferred.borrow_mut() = Some(StoreReservations {
                items,
                pin: Rc::default(),
            });
            return;
        }
        // Only reached with active items when the batch was abandoned.
        if !self.items.iter().any(|item| item.active) {
            return;
        }
        if self
            .items
            .iter()
            .all(|item| item.live_reservation.is_none())
            && self
                .items
                .iter()
                .filter_map(|item| item.device.as_ref())
                .all(|device| device.shared_region.borrow().is_none())
        {
            for item in &mut self.items {
                if item.active {
                    item.status = Status::Cancelled;
                    Self::finish_item(item);
                }
            }
            return;
        }
        for item in &mut self.items {
            if item.active {
                item.status = Status::Cancelled;
            }
        }
        let _ = self.finish();
    }
}

/// Sets FAILED if init exits (also by drop) still INITIALIZING.
struct InitSettle<'a>(&'a LocalG3);

impl Drop for InitSettle<'_> {
    fn drop(&mut self) {
        if self.0.state.get() == Lifecycle::Initializing {
            self.0.state.set(Lifecycle::Failed);
        }
    }
}

struct CloseDone<'a>(&'a Cell<bool>);

impl Drop for CloseDone<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

/// Counts an admitted load/store/remove; `close` waits for zero.
struct OpGuard<'a>(&'a LocalG3);

impl<'a> OpGuard<'a> {
    fn new(owner: &'a LocalG3) -> Self {
        owner.active_ops.set(owner.active_ops.get() + 1);
        Self(owner)
    }
}

impl Drop for OpGuard<'_> {
    fn drop(&mut self) {
        let n = self.0.active_ops.get() - 1;
        self.0.active_ops.set(n);
        if n == 0 {
            self.0.drained.notify_one();
        }
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a).saturating_mul(a)
}

fn valid_address(address: usize, length: u64) -> bool {
    address != 0 && length != 0 && length <= (usize::MAX - address) as u64
}

/// Bytes one item transfers: direct-I/O devices use whole 4096-byte blocks.
fn transfer_bytes(config: &DeviceConfig, logical_bytes: u64) -> u64 {
    if config.direct_io {
        align_up(logical_bytes, HEADER_BYTES as u64)
    } else {
        logical_bytes
    }
}

/// Keeps close and native resource retirement behind an independently owned removal task.
struct RemovalScopeGuard(Vec<Rc<Device>>);

impl Drop for RemovalScopeGuard {
    fn drop(&mut self) {
        for device in &self.0 {
            device
                .snapshot
                .active_scopes
                .set(device.snapshot.active_scopes.get() - 1);
            device.snapshot.changed.notify_waiters();
        }
    }
}

/// Remove one key. With `ephemeral` (`LocalG3Config::ephemeral_index`) its extent is released
/// at once instead of being quarantined: no durable snapshot of this incarnation names it.
async fn remove_one(device: &Device, identity: &Key, batch: u64, ephemeral: bool) -> Status {
    if device.failed.load(std::sync::atomic::Ordering::Acquire) {
        return Status::IoError;
    }
    let removal_cutoff = Cell::new(0);
    let removed = loop {
        let notified = device.snapshot.changed.notified();
        if device.index.capture_blocks_removal(identity) && device.snapshot.in_flight.get() {
            notified.await;
            continue;
        }
        if device.live.is_some() {
            let (result, cutoff) = device.index.remove_live(identity).await;
            removal_cutoff.set(cutoff);
            if result.status == Status::IoError {
                device
                    .failed
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            break result;
        }
        if device.shared_region.borrow().is_none() {
            let result = device.index.remove(identity).await;
            removal_cutoff.set(device.index.mutation_sequence());
            break result;
        }
        break device
            .index
            .remove_with_hide(identity, |_, cutoff| {
                if let Some(binding) = device.shared_region.borrow().clone() {
                    if binding
                        .coordinator
                        .borrow_mut()
                        .hide(binding.ordinal, identity, cutoff)
                        .is_err()
                    {
                        return false;
                    }
                }
                removal_cutoff.set(cutoff);
                true
            })
            .await;
    };
    if removed.status == Status::Success {
        let extent = Extent::new(removed.record.first_unit, removed.record.unit_count);
        let retired = if ephemeral {
            release_extent(device, extent)
        } else {
            retire_extent(device, extent, batch, removal_cutoff.get())
        };
        if !retired {
            if let Some(binding) = device.shared_region.borrow().as_ref() {
                binding.fail_group();
            }
            return Status::IoError;
        }
    }
    removed.status
}

/// Return a removed key's extent to the allocator; readers have drained (`DeviceIndex::remove`).
fn release_extent(device: &Device, extent: Extent) -> bool {
    if !device.allocator.borrow_mut().release(extent) {
        device
            .failed
            .store(true, std::sync::atomic::Ordering::Release);
        return false;
    }
    true
}

/// Quarantine a removed key's extent until a snapshot that no longer references it is
/// durable (and, for a reclamation batch, the batch is finalized).
fn retire_extent(device: &Device, extent: Extent, batch: u64, cutoff: u64) -> bool {
    device
        .snapshot
        .quarantine
        .borrow_mut()
        .push(super::snapshot_state::RetiredExtent {
            extent,
            cutoff,
            batch,
            recovered_protection: None,
        });
    bump_release_epoch(device)
}

/// Checkpoint every device on which the batch removed at least one key, so the removal is
/// durable and its extents leave quarantine. A failed checkpoint turns the successes on that
/// device into `IoError`.
async fn checkpoint_removed(
    rt: &AgentRuntime,
    io: &super::snapshot_publication::SnapshotIo,
    devices: &FxHashMap<DeviceId, Rc<Device>>,
    work: &[(Removal, Option<Rc<Device>>)],
    results: &mut [Status],
) {
    let on = |candidate: &Option<Rc<Device>>, device: &Rc<Device>| {
        candidate.as_ref().is_some_and(|d| Rc::ptr_eq(d, device))
    };
    for device in devices.values() {
        if !work
            .iter()
            .zip(results.iter())
            .any(|((_, candidate), status)| *status == Status::Success && on(candidate, device))
        {
            continue;
        }
        if !super::snapshot_publication::checkpoint_owned(rt.clone(), io.clone(), device.clone())
            .await
        {
            for ((_, candidate), status) in work.iter().zip(results.iter_mut()) {
                if *status == Status::Success && on(candidate, device) {
                    *status = Status::IoError;
                }
            }
        }
    }
}

struct ReclamationWork {
    pending: Cell<usize>,
    changed: Cell<bool>,
    done: Notify,
}

/// A logical eviction operation whose retired extents stay protected until finalization.
pub(crate) struct ReclamationBatch {
    device: Rc<Device>,
    rt: AgentRuntime,
    io: super::snapshot_publication::SnapshotIo,
    id: u64,
    work: Rc<ReclamationWork>,
    started: bool,
    /// `LocalG3Config::ephemeral_index`: extents are released at removal, nothing to finalize.
    ephemeral: bool,
}

impl ReclamationBatch {
    pub(crate) fn projected_free_bytes(&self) -> u64 {
        let unit = self.device.config.unit_bytes;
        let pending: u64 = self
            .device
            .snapshot
            .quarantine
            .borrow()
            .iter()
            .filter(|retired| retired.batch == self.id)
            .map(|retired| retired.extent.unit_count)
            .sum();
        self.device.allocation_counts().map_or(0, |(free, _, _)| {
            free.saturating_add(pending).saturating_mul(unit)
        })
    }

    pub(crate) fn can_allocate(&self, bytes: u64) -> bool {
        let unit = self.device.config.unit_bytes;
        let Some(rounded) = bytes.checked_add(unit - 1) else {
            return false;
        };
        let mut extents: Vec<_> = self
            .device
            .snapshot
            .quarantine
            .borrow()
            .iter()
            .filter(|retired| retired.batch == self.id)
            .map(|retired| retired.extent)
            .collect();
        extents.sort_unstable();
        self.device
            .can_allocate_after_releasing(rounded / unit, &extents)
    }

    fn start_finalization(&mut self) -> tokio::task::JoinHandle<bool> {
        self.started = true;
        let device = self.device.clone();
        let io = self.io.clone();
        let rt = self.rt.clone();
        let worker_rt = rt.clone();
        let work = self.work.clone();
        let id = self.id;
        let ephemeral = self.ephemeral;
        rt.spawn_tracked(async move {
            let _scope = RemovalScopeGuard(vec![device.clone()]);
            loop {
                let notified = work.done.notified();
                if work.pending.get() == 0 {
                    break;
                }
                notified.await;
            }
            if ephemeral || !work.changed.get() {
                return true;
            }
            device.snapshot.finished_batches.borrow_mut().insert(id);
            if !bump_release_epoch(&device) {
                return false;
            }
            super::snapshot_publication::checkpoint_owned(worker_rt, io, device).await
        })
    }

    pub(crate) async fn finish(mut self) -> bool {
        self.start_finalization().await.unwrap_or(false)
    }
}

impl Drop for ReclamationBatch {
    fn drop(&mut self) {
        if !self.started {
            drop(self.start_finalization());
        }
    }
}

struct ReclamationPending(Rc<ReclamationWork>);

impl Drop for ReclamationPending {
    fn drop(&mut self) {
        self.0.pending.set(self.0.pending.get() - 1);
        self.0.done.notify_waiters();
    }
}

impl LocalG3 {
    pub(crate) fn begin_reclamation(
        self: &Rc<Self>,
        device_id: DeviceId,
    ) -> Option<ReclamationBatch> {
        if !self.ready() {
            return None;
        }
        let device = self.find_device(device_id)?;
        let ep = self.nixl_agent.borrow().clone()?;
        let id = device.snapshot.next_batch.get();
        let next = id.checked_add(1)?;
        device.snapshot.next_batch.set(next);
        device
            .snapshot
            .active_scopes
            .set(device.snapshot.active_scopes.get() + 1);
        Some(ReclamationBatch {
            device,
            rt: self.rt.clone(),
            io: super::snapshot_publication::SnapshotIo {
                ep,
                observer: self.observer.clone(),
            },
            id,
            work: Rc::new(ReclamationWork {
                pending: Cell::new(0),
                changed: Cell::new(false),
                done: Notify::new(),
            }),
            started: false,
            ephemeral: self.config.ephemeral_index,
        })
    }

    /// Retry a failed release under capacity pressure, without checkpointing unrelated dirt.
    pub(crate) async fn relieve_pressure(&self, device_id: DeviceId) -> bool {
        if !self.ready() {
            return false;
        }
        if self.config.ephemeral_index {
            // Nothing is quarantined, and a mid-run snapshot would be unsafe (see `checkpoint`).
            return true;
        }
        let Some(device) = self.find_device(device_id) else {
            return false;
        };
        let eligible = {
            let finished = device.snapshot.finished_batches.borrow();
            device
                .snapshot
                .quarantine
                .borrow()
                .iter()
                .any(|retired| retired.batch == 0 || finished.contains(&retired.batch))
        };
        if !eligible {
            return true;
        }
        super::snapshot_publication::checkpoint(self, device).await
    }

    pub(crate) fn can_allocate(&self, device_id: DeviceId, bytes: u64) -> bool {
        let Some(device) = self.find_device(device_id) else {
            return false;
        };
        let unit = device.config.unit_bytes;
        let Some(rounded) = bytes.checked_add(unit - 1) else {
            return false;
        };
        device.can_allocate_after_releasing(rounded / unit, &[])
    }

    pub(crate) async fn remove_in_reclamation(
        &self,
        batch: &ReclamationBatch,
        removals: Vec<Removal>,
    ) -> BatchResult {
        if !self.ready() || batch.started {
            return BatchResult::rejected(Status::Busy);
        }
        let mut seen = FxHashSet::default();
        if removals.iter().any(|item| {
            item.device_id != batch.device.config.device_id
                || !valid_key_default(&item.identity)
                || !seen.insert(&item.identity)
        }) {
            return BatchResult::rejected(Status::InvalidArgument);
        }
        let device = batch.device.clone();
        let work = batch.work.clone();
        let id = batch.id;
        let ephemeral = batch.ephemeral;
        work.pending.set(work.pending.get() + 1);
        let mut future = Box::pin(async move {
            let _pending = ReclamationPending(work);
            let mut results = Vec::with_capacity(removals.len());
            for item in removals {
                let status = remove_one(&device, &item.identity, id, ephemeral).await;
                if status == Status::Success {
                    _pending.0.changed.set(true);
                }
                results.push(status);
            }
            BatchResult {
                status: Status::Success,
                items: results,
            }
        });
        match futures_util::poll!(future.as_mut()) {
            std::task::Poll::Ready(result) => result,
            std::task::Poll::Pending => self
                .rt
                .spawn_tracked(future)
                .await
                .unwrap_or_else(|_| BatchResult::rejected(Status::IoError)),
        }
    }
}

fn bump_release_epoch(device: &Device) -> bool {
    let Some(next) = device.snapshot.release_epoch.get().checked_add(1) else {
        device
            .failed
            .store(true, std::sync::atomic::Ordering::Release);
        return false;
    };
    device.snapshot.release_epoch.set(next);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use Status::{Cancelled, IoError, NotFound, Success};

    #[test]
    fn a_batch_succeeds_only_if_every_item_did() {
        let status = |items: &[Status]| BatchResult::from_items(items.to_vec()).status;
        assert_eq!(status(&[]), Success);
        assert_eq!(status(&[Success, Success]), Success);
        assert_eq!(
            status(&[Success, Success, IoError, Cancelled, Cancelled]),
            IoError
        );
        assert_eq!(status(&[Cancelled, NotFound]), NotFound);
        assert_eq!(status(&[Success, NotFound, Success]), NotFound);
        assert_eq!(status(&[Cancelled, Cancelled]), Cancelled);
        let r = BatchResult::from_items(vec![Success, IoError, Cancelled]);
        assert_eq!(r.items, vec![Success, IoError, Cancelled]);
    }
}
