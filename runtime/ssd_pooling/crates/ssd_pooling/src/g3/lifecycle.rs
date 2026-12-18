// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `LocalG3` helpers for initialization, snapshot recovery and resource retirement.
//!
//! See `docs/g3_disk_format.md` for the on-disk format.

use std::cell::RefCell;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::rc::Rc;
use std::time::Duration;

use nixl_sys::{Agent, AgentConfig, MemType, Params, ThreadSync, XferDescList, XferOp};
use rustc_hash::FxHashSet;

use super::block_device;
use super::extent_allocator::ExtentAllocator;
use super::format::{new_uuid, DeviceGeometry, FileHeader, HeaderBuffer, HEADER_BYTES};
use super::lanes::Lanes;
use super::local_g3::{
    AlignedBuf, CloseResult, Device, DramRegion, FileEntry, FileRegion, LocalG3, PersistenceStage,
    AGENT_NAME,
};
use super::snapshot_format::{self, Authority, DeviceHeader, SnapshotHeader};
use super::snapshot_recovery::recover_snapshot;
use super::snapshot_state::SnapshotState;
use super::types::{
    CloseMode, CloseStatus, DeviceCloseResult, DeviceConfig, DeviceId, InitStatus, IoBackend,
    LocalG3Config,
};
use crate::g3::DeviceIndex;
use crate::nixl_rt::{Keepalive, NixlAsyncAgentConfig};
use crate::telemetry::NixlXferLabels;

/// Run blocking work on tokio's blocking pool (init/close only). `None`: the task panicked.
async fn run_blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    tokio::task::spawn_blocking(f).await.ok()
}

fn is_valid_config(config: &LocalG3Config) -> bool {
    (16..=1024).contains(&config.native_kernel_queue)
        && config.execute_threads <= 64
        && !config.snapshot_interval.is_zero()
        && config.snapshot_memory_bytes >= 16 << 20
        // Without a fresh, empty authority an older durable snapshot could still name extents
        // that the ephemeral index reuses at once.
        && (!config.ephemeral_index || config.clean_start)
}

/// Create and preallocate a new device file (blocking). `O_EXCL`, mode 0600.
fn create_file(config: &DeviceConfig) -> Option<i32> {
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC | if config.direct_io { libc::O_DIRECT } else { 0 })
        .open(&config.path)
    {
        Ok(f) => f,
        Err(_) => return None,
    };
    use std::os::fd::{AsRawFd, IntoRawFd};
    if file.set_len(config.capacity_bytes).is_err() {
        return None;
    }
    loop {
        // SAFETY: valid open fd; plain syscall without pointers.
        let rc = unsafe {
            libc::posix_fallocate(file.as_raw_fd(), 0, config.capacity_bytes as libc::off_t)
        };
        match rc {
            0 => break,
            libc::EINTR => continue,
            _ => return None,
        }
    }
    file.sync_all().ok()?;
    Some(file.into_raw_fd())
}

/// `open(2)` flags of a device: read-write, `O_DIRECT` for direct I/O and, for a block device,
/// `O_EXCL`, which makes the open fail with `EBUSY` while the device is mounted or claimed by
/// another exclusive opener. Never `O_SYNC`: durability comes from [`sync_data`] barriers.
fn device_open_flags(config: &DeviceConfig, block: bool) -> i32 {
    let mut flags = libc::O_RDWR | libc::O_CLOEXEC;
    if block {
        flags |= libc::O_EXCL;
    }
    if config.direct_io {
        flags |= libc::O_DIRECT;
    }
    flags
}

/// Open the device with [`device_open_flags`].
fn open_device(config: &DeviceConfig, block: bool) -> Option<i32> {
    let path = std::ffi::CString::new(config.path.as_bytes()).ok()?;
    // SAFETY: valid NUL-terminated path; the return value is checked.
    let fd = unsafe { libc::open(path.as_ptr(), device_open_flags(config, block)) };
    (fd >= 0).then_some(fd)
}

/// `fdatasync` the device file on the blocking pool: every write that completed before the
/// call is durable when it returns `true`. The device is not opened with `O_SYNC`; the snapshot
/// protocol calls this wherever it needs durability.
pub(super) async fn sync_data(fd: i32) -> bool {
    run_blocking(move || loop {
        // SAFETY: plain syscall on an fd the device owns until `close_fds`; no pointers.
        if unsafe { libc::fdatasync(fd) } == 0 {
            return true;
        }
        if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return false;
        }
    })
    .await
    .unwrap_or(false)
}

fn close_fds(fds: Vec<i32>) {
    for fd in fds {
        // SAFETY: the fds were opened by `open_device` and are closed exactly once.
        unsafe { libc::close(fd) };
    }
}

/// A POSIX NIXL agent with the store's I/O configuration (main agent and every lane).
pub(super) fn create_posix_agent(
    name: &str,
    config: &LocalG3Config,
    sync: ThreadSync,
) -> Option<Agent> {
    let cfg = AgentConfig {
        enable_prog_thread: false,
        thread_sync: sync,
        ..Default::default()
    };
    let agent = match Agent::new_configured(name, &cfg) {
        Ok(a) => a,
        Err(e) => {
            tracing::error!(error = ?e, "g3: agent creation failed");
            return None;
        }
    };
    let io = if config.backend == IoBackend::Uring {
        "use_uring"
    } else {
        "use_aio"
    };
    let params = Params::from([
        ("kernel_queue_size", config.native_kernel_queue.to_string()),
        (io, "true".to_string()),
    ]);
    params
        .and_then(|p| agent.create_backend("POSIX", &p))
        .map_err(|e| tracing::error!(error = ?e, "g3: POSIX backend creation failed"))
        .ok()?;
    Some(agent)
}

/// How a configured device path is initialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceKind {
    /// The path does not exist: create the file (`allow_creation`).
    Missing,
    /// An existing regular file.
    File,
    /// An existing block device.
    Block,
}

/// Whether an existing device path is acceptable: a regular file of exactly the configured
/// size that no earlier device of the same init already uses.
fn is_valid_existing_file(
    m: &std::fs::Metadata,
    config: &DeviceConfig,
    inodes: &mut FxHashSet<(u64, u64)>,
) -> bool {
    m.file_type().is_file() && m.len() == config.capacity_bytes && inodes.insert((m.dev(), m.ino()))
}

/// Whether an existing block device is acceptable: queryable, passing
/// [`block_device::validate`], and not used by an earlier device of the same init (compared by
/// `st_rdev`, as several nodes can name one device).
fn is_valid_block_device(
    m: &std::fs::Metadata,
    config: &DeviceConfig,
    inodes: &mut FxHashSet<(u64, u64)>,
) -> bool {
    let info = match block_device::query(&config.path) {
        Ok(info) => info,
        Err(e) => {
            tracing::error!(error = ?e, path = config.path, "g3: block device query failed");
            return false;
        }
    };
    if let Err(reason) = block_device::validate(config, info) {
        tracing::error!(path = config.path, reason, "g3: block device rejected");
        return false;
    }
    // `u64::MAX` is no inode number: it keeps the key apart from regular files.
    inodes.insert((m.rdev(), u64::MAX))
}

/// Blocking `stat` checks; one [`DeviceKind`] per device.
fn prepare_files(configs: &[DeviceConfig]) -> Result<Vec<DeviceKind>, InitStatus> {
    let mut inodes = FxHashSet::default();
    let mut kinds = Vec::with_capacity(configs.len());
    for config in configs {
        match std::fs::metadata(&config.path) {
            Ok(m) if m.file_type().is_block_device() => {
                if !is_valid_block_device(&m, config, &mut inodes) {
                    return Err(InitStatus::InvalidArgument);
                }
                kinds.push(DeviceKind::Block)
            }
            Ok(m) if is_valid_existing_file(&m, config, &mut inodes) => {
                kinds.push(DeviceKind::File)
            }
            Ok(_) => return Err(InitStatus::InvalidArgument),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && config.allow_creation => {
                kinds.push(DeviceKind::Missing)
            }
            Err(_) => return Err(InitStatus::IoError),
        }
    }
    Ok(kinds)
}

impl LocalG3 {
    pub(super) fn validate_configs(&self, configs: &[DeviceConfig]) -> InitStatus {
        if !is_valid_config(&self.config)
            || (self.config.require_existing_v2
                && (self.config.clean_start || configs.iter().any(|c| c.allow_creation)))
        {
            return InitStatus::InvalidArgument;
        }
        let mut ids = FxHashSet::default();
        let mut paths = FxHashSet::default();
        for c in configs {
            if c.path.is_empty()
                || c.capacity_bytes > i64::MAX as u64
                || snapshot_format::geometry(c).is_none()
                || !ids.insert(c.device_id)
                || !paths.insert(c.path.as_str())
            {
                return InitStatus::InvalidArgument;
            }
        }
        InitStatus::Success
    }

    /// Create the POSIX agent + backend and add it to the reactor, then the
    /// payload lanes (`execute_threads`).
    fn setup_agent(&self) -> bool {
        let Some(agent) = create_posix_agent(AGENT_NAME, &self.config, ThreadSync::Rw) else {
            return false;
        };
        if self.config.execute_threads > 0 {
            let Some(lanes) = Lanes::start(self.config.execute_threads, &self.config) else {
                return false;
            };
            *self.lanes.borrow_mut() = Some(Rc::new(lanes));
        }
        let ep = self.rt.add_nixl_agent(
            agent,
            NixlAsyncAgentConfig {
                poll_interval: self.config.polling_interval,
                xfer_labels: NixlXferLabels {
                    agent: self.config.telemetry_agent.clone(),
                    label: "g3".into(),
                    backend: "POSIX".into(),
                },
            },
        );
        *self.nixl_agent.borrow_mut() = Some(ep);
        true
    }

    /// Register an open device file with NIXL.
    fn register_file(&self, device_id: DeviceId, fd: i32, capacity: u64) -> bool {
        let Some(ep) = self.nixl_agent.borrow().clone() else {
            return false;
        };
        match ep.agent().register_memory(
            &FileRegion {
                fd,
                len: capacity as usize,
            },
            None,
        ) {
            Ok(h) => {
                if let Some(lanes) = self.lanes.borrow().as_ref() {
                    if !lanes.register_file(fd, capacity as usize) {
                        return false; // `h` deregisters on drop
                    }
                }
                self.files.borrow_mut().push(FileEntry {
                    device_id,
                    fd,
                    handle: Some(h),
                });
                true
            }
            Err(e) => {
                tracing::error!(error = ?e, "g3: file registration failed");
                false
            }
        }
    }

    /// Read or write `buf` at file offset `offset` through NIXL: a temporary
    /// DRAM registration of the aligned buffer, one transfer, deregistration.
    pub(super) async fn metadata_io(
        &self,
        fd: i32,
        buf: &AlignedBuf,
        offset: u64,
        write: bool,
    ) -> bool {
        let Some(ep) = self.nixl_agent.borrow().clone() else {
            return false;
        };
        let reg = ep.agent().register_memory(
            &DramRegion {
                addr: buf.addr(),
                len: buf.len(),
            },
            None,
        );
        let Ok(reg) = reg else {
            return false;
        };
        let (Ok(mut local), Ok(mut remote)) = (
            XferDescList::new(MemType::Dram),
            XferDescList::new(MemType::File),
        ) else {
            return false;
        };
        local.add_desc(buf.addr(), buf.len(), 0);
        remote.add_desc(offset as usize, buf.len(), fd as u64);
        let op = if write { XferOp::Write } else { XferOp::Read };
        // The buffer handle and the registration travel with the request.
        let keep = Keepalive::new(reg).with(buf.handle());
        self.run_xfer(op, &ep, &local, &remote, keep, None).await
    }

    /// Validate existing format/authority before any device is modified. The records of a
    /// device that is reset (`clean_start`) are deliberately never read.
    async fn read_device(&self, device: &mut DeviceState, missing: bool) -> InitStatus {
        if self.config.require_existing_v2
            && (missing || self.config.clean_start || device.config.allow_creation)
        {
            return InitStatus::InvalidArgument;
        }
        if !missing {
            let Some(buf) = AlignedBuf::new(HEADER_BYTES) else {
                return InitStatus::IoError;
            };
            if !self.metadata_io(device.fd, &buf, 0, false).await {
                return InitStatus::IoError;
            }
            let bytes: HeaderBuffer = buf.as_slice().try_into().expect("header size");
            if self.config.require_existing_v2 && &bytes[..8] != b"NIXLG3F2" {
                return InitStatus::InvalidArgument;
            }
            if &bytes[..8] == b"NIXLG3F2" {
                let Some(header) = DeviceHeader::decode(&bytes, &device.config) else {
                    return InitStatus::InvalidArgument;
                };
                if self.config.require_existing_v2 && header.reset {
                    return InitStatus::InvalidArgument;
                }
                // A clean start keeps the fresh incarnation made by `initialize_files`: the
                // old snapshot is never read and its authority blocks do not match the new
                // incarnation.
                if self.config.clean_start {
                    device.reset_required = true;
                } else {
                    device.disk_header = header;
                    device.reset_required = header.reset;
                }
                if !device.reset_required {
                    let mut blocks = [[0; HEADER_BYTES]; 2];
                    for (slot, block) in blocks.iter_mut().enumerate() {
                        let Some(buf) = AlignedBuf::new(HEADER_BYTES) else {
                            return InitStatus::IoError;
                        };
                        if !self
                            .metadata_io(
                                device.fd,
                                &buf,
                                (slot as u64 + 1) * HEADER_BYTES as u64,
                                false,
                            )
                            .await
                        {
                            return InitStatus::IoError;
                        }
                        block.copy_from_slice(buf.as_slice());
                    }
                    let Some(authority) =
                        snapshot_format::select_authority(&blocks, &header.incarnation)
                    else {
                        return InitStatus::InvalidArgument;
                    };
                    device.authorities = [
                        Authority::decode(&blocks[0]).expect("validated authority"),
                        Authority::decode(&blocks[1]).expect("validated authority"),
                    ];
                    tracing::debug!(
                        device = device.config.device_id,
                        generation = authority.generation,
                        region = authority.region,
                        "g3: selected disk authority"
                    );
                    let clean = self.expected_clean.borrow().is_some()
                        || self.live_region.borrow().is_some();
                    if clean {
                        let Some(cutoff) = super::snapshot_recovery::validate_encoded_snapshot(
                            self, device.fd, header, authority,
                        )
                        .await
                        else {
                            return InitStatus::InvalidArgument;
                        };
                        device.recovered_cutoff = cutoff;
                        tracing::debug!(
                            device = device.config.device_id,
                            cutoff,
                            "g3: validated encoded snapshot without decoding records"
                        );
                    } else if self.pending_live_region.borrow().is_none() {
                        let Some((index, allocator)) =
                            recover_snapshot(self, device.fd, &device.config, header, authority)
                                .await
                        else {
                            return InitStatus::InvalidArgument;
                        };
                        device.index = index;
                        device.allocator = allocator;
                    }
                }
            } else if device.block && self.config.clean_start && bytes.iter().all(|&b| b == 0) {
                // A blank (all-zero header) block device is formatted only on a clean start (see "Device types"
                // in docs/g3_contract.md): the fresh incarnation of `initialize_files` stays.
            } else {
                if device.block {
                    tracing::error!(
                        path = device.config.path,
                        "g3: block device holds no NSP header; it is formatted only when it \
                         is blank (first 4096 bytes zero) and clean_start is set"
                    );
                }
                return InitStatus::InvalidArgument;
            }
        }
        device.header.uuid = device.disk_header.incarnation;
        device
            .index
            .configure_snapshot_retention(self.config.snapshot_memory_bytes - (12 << 20));
        // Recovery builds the final allocator while decoding. Only a new/reset device
        // needs initialization here; no record-count-sized temporary extent list is needed.
        if device.reset_required
            && !device
                .allocator
                .rebuild(device.header.geometry.data_units, &[])
        {
            return InitStatus::InvalidArgument;
        }
        InitStatus::Success
    }

    /// Durable RESET precedes body/authority initialization; ACTIVE is written last.
    /// Repeating a valid RESET uses the same incarnation and never imports old payload.
    async fn initialize_empty_snapshot(&self, device: &mut DeviceState) -> bool {
        let mut header = device.disk_header;
        header.reset = true;
        let Some(bytes) = header.encode(&device.config) else {
            return false;
        };
        if !self
            .write_snapshot_block(
                device.config.device_id,
                device.fd,
                0,
                &bytes,
                PersistenceStage::ResetHeader,
            )
            .await
        {
            return false;
        }
        let snapshot = SnapshotHeader {
            incarnation: header.incarnation,
            generation: 1,
            cutoff: 0,
            records: 0,
            codec: 0,
            encoded_len: 0,
            decoded_len: 0,
            encoded_crc: 0,
            decoded_crc: 0,
        };
        let Some(body) = snapshot.encode(header.geometry) else {
            return false;
        };
        let snapshot_crc = u32::from_le_bytes(body[88..92].try_into().expect("CRC size"));
        if !self
            .write_snapshot_block(
                device.config.device_id,
                device.fd,
                3 * HEADER_BYTES as u64,
                &body,
                PersistenceStage::SnapshotBody,
            )
            .await
        {
            return false;
        }
        for slot in 0..2 {
            let authority = Authority {
                incarnation: header.incarnation,
                sequence: slot as u64 + 1,
                generation: 1,
                region: 0,
                snapshot_crc,
            };
            let Some(bytes) = authority.encode() else {
                return false;
            };
            let stage = if slot == 0 {
                PersistenceStage::CommitAuthority
            } else {
                PersistenceStage::RetireAuthority
            };
            if !self
                .write_snapshot_block(
                    device.config.device_id,
                    device.fd,
                    (slot as u64 + 1) * HEADER_BYTES as u64,
                    &bytes,
                    stage,
                )
                .await
            {
                return false;
            }
            device.authorities[slot] = authority;
        }
        header.reset = false;
        let Some(bytes) = header.encode(&device.config) else {
            return false;
        };
        if !self
            .write_snapshot_block(
                device.config.device_id,
                device.fd,
                0,
                &bytes,
                PersistenceStage::ActiveHeader,
            )
            .await
        {
            return false;
        }
        device.disk_header = header;
        device.reset_required = false;
        true
    }

    /// Complete an interrupted retirement before allocator gaps become usable again.
    async fn retire_recovered_authority(&self, device: &mut DeviceState) -> bool {
        let [a, b] = device.authorities;
        if a.generation == b.generation && a.region == b.region && a.snapshot_crc == b.snapshot_crc
        {
            return true;
        }
        let slot = usize::from(a.sequence > b.sequence);
        let selected = if slot == 0 { b } else { a };
        let Some(sequence) = selected.sequence.checked_add(1) else {
            return false;
        };
        let retirement = Authority {
            sequence,
            ..selected
        };
        let Some(bytes) = retirement.encode() else {
            return false;
        };
        if !self
            .write_snapshot_block(
                device.config.device_id,
                device.fd,
                (slot as u64 + 1) * HEADER_BYTES as u64,
                &bytes,
                PersistenceStage::RetireAuthority,
            )
            .await
        {
            return false;
        }
        device.authorities[slot] = retirement;
        true
    }

    /// Write one aligned protocol block and preserve uncertain outcomes as failures. The block is
    /// made durable with `fdatasync` before the write counts as done.
    pub(super) async fn write_snapshot_block(
        &self,
        device_id: DeviceId,
        fd: i32,
        offset: u64,
        bytes: &[u8; HEADER_BYTES],
        stage: PersistenceStage,
    ) -> bool {
        let Some(mut buffer) = AlignedBuf::new(HEADER_BYTES) else {
            return false;
        };
        buffer.as_mut_slice().copy_from_slice(bytes);
        if !self.stage_before(device_id, stage) {
            return false;
        }
        let mut written = self.metadata_io(fd, &buffer, offset, true).await;
        if written {
            written = sync_data(fd).await;
        }
        self.stage_after(device_id, stage, written)
    }

    pub(super) async fn initialize_files(&self, configs: &[DeviceConfig]) -> InitStatus {
        let cfgs = configs.to_vec();
        let kinds = match run_blocking(move || prepare_files(&cfgs)).await {
            Some(Ok(m)) => m,
            Some(Err(s)) => return s,
            None => return InitStatus::IoError,
        };
        if self.config.require_new_media && kinds.iter().any(|kind| *kind != DeviceKind::Missing) {
            return InitStatus::InvalidArgument;
        }
        if !self.setup_agent() {
            return InitStatus::IoError;
        }
        let mut states = Vec::with_capacity(configs.len());
        for (config, &kind) in configs.iter().zip(&kinds) {
            let was_missing = kind == DeviceKind::Missing;
            let block = kind == DeviceKind::Block;
            let c = config.clone();
            let fd = run_blocking(move || {
                if was_missing {
                    create_file(&c)
                } else {
                    open_device(&c, block)
                }
            })
            .await
            .flatten();
            let Some(fd) = fd else {
                return InitStatus::IoError;
            };
            if !self.register_file(config.device_id, fd, config.capacity_bytes) {
                // The fd is owned by `files` once registered; close it here otherwise.
                close_fds(vec![fd]);
                return InitStatus::IoError;
            }
            let Some(snapshot_geometry) = snapshot_format::geometry(config) else {
                return InitStatus::InvalidArgument;
            };
            let Ok(incarnation) = new_uuid() else {
                return InitStatus::IoError;
            };
            let disk_header = DeviceHeader {
                incarnation,
                reset: true,
                geometry: snapshot_geometry,
            };
            let geometry = DeviceGeometry {
                capacity_bytes: config.capacity_bytes,
                unit_bytes: config.unit_bytes,
                record_capacity: snapshot_geometry.units,
                records_bytes: snapshot_geometry.region_bytes - HEADER_BYTES as u64,
                data_offset: snapshot_geometry.data_offset,
                data_units: snapshot_geometry.units,
            };
            let empty_authority = Authority {
                incarnation,
                sequence: 1,
                generation: 1,
                region: 0,
                snapshot_crc: 0,
            };
            let mut state = DeviceState {
                disk_header,
                authorities: [empty_authority; 2],
                reset_required: true,
                config: config.clone(),
                header: FileHeader {
                    geometry,
                    min_object_bytes: config.min_object_bytes,
                    max_key_bytes: config.max_key_bytes,
                    ..Default::default()
                },
                index: DeviceIndex::new(),
                allocator: ExtentAllocator::new(),
                fd,
                block,
                recovered_cutoff: 0,
                recovered_quarantine: Vec::new(),
            };
            let read = self.read_device(&mut state, was_missing).await;
            if read != InitStatus::Success {
                return read;
            }
            states.push(state);
        }
        if let Some(clean) = self.expected_clean.borrow().as_ref() {
            use super::device_index::SnapshotReconstruction;
            use super::extent_allocator::Extent;
            for (ordinal, state) in states.iter_mut().enumerate() {
                let mut builder = SnapshotReconstruction::new(state.disk_header.geometry.units);
                for (_, record) in clean
                    .mappings
                    .iter()
                    .filter(|(device, _)| *device == ordinal)
                {
                    if !builder.push_record(record.clone()) {
                        return InitStatus::InvalidArgument;
                    }
                }
                let mut cutoff = state.recovered_cutoff;
                for protection in clean
                    .protections
                    .iter()
                    .filter(|p| p.device_ordinal == ordinal)
                {
                    cutoff = cutoff.max(protection.cutoff);
                }
                let Some(cutoff) = cutoff.checked_add(1) else {
                    return InitStatus::InvalidArgument;
                };
                let (index, mut allocator) = builder.finish(cutoff);
                for protection in clean
                    .protections
                    .iter()
                    .filter(|p| p.device_ordinal == ordinal)
                {
                    let extent = Extent::new(protection.first_unit, protection.unit_count);
                    if !allocator.recover_extent(extent) {
                        return InitStatus::InvalidArgument;
                    }
                    state
                        .recovered_quarantine
                        .push(super::snapshot_state::RetiredExtent {
                            extent,
                            cutoff: protection.cutoff,
                            batch: 0,
                            recovered_protection: Some(*protection),
                        });
                }
                state.header.live_records = index.readable_len() as u64;
                index.configure_snapshot_retention(self.config.snapshot_memory_bytes - (12 << 20));
                state.index = index;
                state.allocator = allocator;
            }
        }
        if let Some(assignment) = self.expected_region.borrow().as_ref() {
            use std::os::fd::BorrowedFd;
            if states.len() != assignment.devices.len() || states.is_empty() {
                return InitStatus::InvalidArgument;
            }
            for (state, expected) in states.iter().zip(&assignment.devices) {
                // SAFETY: each DeviceState owns a registered open fd throughout initialization.
                let fd = unsafe { BorrowedFd::borrow_raw(state.fd) };
                let Ok(identity) = super::region_layout::device_identity(fd) else {
                    return InitStatus::InvalidArgument;
                };
                let disk = state.disk_header;
                let geometry = disk.geometry;
                if state.reset_required
                    || identity != expected.identity
                    || disk.incarnation != expected.incarnation
                    || state.config.capacity_bytes != expected.capacity_bytes
                    || state.config.unit_bytes != expected.unit_bytes
                    || state.config.min_object_bytes != expected.min_object_bytes
                    || state.config.max_key_bytes != expected.max_key_bytes
                    || geometry.units != expected.data_units
                    || geometry.data_offset != expected.data_offset
                    || geometry.region_bytes != expected.snapshot_region_bytes
                    || (self.expected_clean.borrow().is_none()
                        && !self.expected_rebuild.get()
                        && (state.index.readable_len() != 0
                            || state.allocator.allocated_units() != 0
                            || state.allocator.reserved_units() != 0))
                {
                    return InitStatus::InvalidArgument;
                }
            }
        }
        if let Some(region) = self.live_region.borrow().as_ref() {
            for (ordinal, state) in states.iter().enumerate() {
                if region
                    .read(|image| image.progress(ordinal))
                    .map_or(true, |progress| {
                        progress.mutation_sequence < state.recovered_cutoff
                    })
                {
                    return InitStatus::InvalidArgument;
                }
            }
        }
        // The assignment has now been checked against every actual device. Keep the
        // destination poisoned while decoding and until all authorities are retired.
        let pending = self.pending_live_region.borrow_mut().take();
        let rebuilding = if let Some((mapping, assignment)) = pending {
            let region = match super::live_region::LiveRegion::begin_rebuild(mapping, assignment) {
                Ok(region) => Rc::new(region),
                Err(_) => return InitStatus::InvalidArgument,
            };
            for (ordinal, state) in states.iter_mut().enumerate() {
                let started = std::time::Instant::now();
                let authority = if state.authorities[0].sequence > state.authorities[1].sequence {
                    state.authorities[0]
                } else {
                    state.authorities[1]
                };
                let mut ids = std::collections::HashSet::new();
                let mut maximum_id = 0u64;
                let mut count = 0u64;
                let mut last_start = None;
                let cutoff = super::snapshot_recovery::recover_snapshot_into(
                    self,
                    state.fd,
                    &state.config,
                    state.disk_header,
                    authority,
                    |records| {
                        region
                            .rebuild_batch(|image| {
                                for record in records.drain(..) {
                                    if record.allocation_id == 0
                                        || record.unit_count == 0
                                        || record.logical_bytes == 0
                                        || !super::types::valid_key_default(&record.identity)
                                        || !ids.insert(record.allocation_id)
                                        || !image.allocator(ordinal)?.bulk_recover_claim(
                                            super::extent_allocator::Extent::new(
                                                record.first_unit,
                                                record.unit_count,
                                            ),
                                        )
                                    {
                                        return Err(super::types::Status::IoError);
                                    }
                                    image
                                        .key_table(ordinal)?
                                        .insert(ordinal, &record)
                                        .map_err(|_| super::types::Status::IoError)?;
                                    last_start =
                                        Some(last_start.map_or(record.first_unit, |last: u64| {
                                            last.max(record.first_unit)
                                        }));
                                    maximum_id = maximum_id.max(record.allocation_id);
                                    count += 1;
                                }
                                Ok(())
                            })
                            .is_ok()
                    },
                )
                .await;
                let Some(cutoff) = cutoff else {
                    return InitStatus::InvalidArgument;
                };
                state.recovered_cutoff = cutoff;
                if region
                    .rebuild_batch(|image| {
                        if !image.allocator(ordinal)?.finish_bulk_recovery(last_start) {
                            return Err(super::types::Status::IoError);
                        }
                        image.set_progress(
                            ordinal,
                            super::live_region::LiveProgress {
                                next_allocation_id: maximum_id.checked_add(1).unwrap_or(0),
                                mutation_sequence: cutoff,
                                readable: count,
                                ..super::live_region::LiveProgress::default()
                            },
                        )
                    })
                    .is_err()
                {
                    return InitStatus::InvalidArgument;
                }
                tracing::debug!(
                    device = state.config.device_id,
                    records = count,
                    recover_us = started.elapsed().as_micros() as u64,
                    "g3: reconstructed snapshot directly into live region"
                );
            }
            Some(region)
        } else {
            None
        };
        // Validate every existing device before resetting any of them.
        for state in &mut states {
            if state.reset_required {
                if !self.initialize_empty_snapshot(state).await {
                    return InitStatus::IoError;
                }
            } else if !self.retire_recovered_authority(state).await {
                return InitStatus::IoError;
            }
        }
        if let Some(region) = rebuilding {
            if region.publish_rebuild().is_err() {
                return InitStatus::IoError;
            }
            *self.live_region.borrow_mut() = Some(region);
        }
        if self.live_region.borrow().is_some() {
            if let Err(status) = self.install_live_region(&mut states) {
                return status;
            }
        }
        let live = self.live_region.borrow().clone();
        let devices: Vec<Rc<Device>> = states
            .into_iter()
            .enumerate()
            .map(|(ordinal, s)| {
                Rc::new(Device {
                    snapshot: {
                        let clean = self.expected_clean.borrow().is_some()
                            || self.live_region.borrow().is_some();
                        let snapshot = SnapshotState::new(
                            s.disk_header,
                            s.authorities,
                            if clean {
                                s.recovered_cutoff
                            } else {
                                s.index.mutation_sequence()
                            },
                        );
                        *snapshot.quarantine.borrow_mut() = s.recovered_quarantine;
                        snapshot
                    },
                    config: s.config,
                    header: RefCell::new(s.header),
                    index: s.index,
                    allocator: RefCell::new(s.allocator),
                    shared_region: RefCell::new(None),
                    live: live.as_ref().map(|region| (region.clone(), ordinal)),
                    failed: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    fd: s.fd,
                })
            })
            .collect();
        *self.devices.borrow_mut() = devices;
        InitStatus::Success
    }

    fn install_live_region(&self, states: &mut [DeviceState]) -> Result<(), InitStatus> {
        use super::extent_allocator::Extent;
        use super::snapshot_state::RetiredExtent;

        let region = self
            .live_region
            .borrow()
            .clone()
            .ok_or(InitStatus::InvalidArgument)?;
        let protections = region
            .read(|image| image.protections())
            .map_err(|_| InitStatus::InvalidArgument)?;
        let cutoffs: Vec<_> = states.iter().map(|state| state.recovered_cutoff).collect();
        let eligible = protections.iter().any(|protection| {
            cutoffs
                .get(protection.device_ordinal)
                .is_some_and(|&cutoff| protection.cutoff <= cutoff)
        });
        let protections = if eligible {
            region
                .transact(|image| image.reconcile_protections(protections, &cutoffs))
                .map_err(|_| InitStatus::IoError)?
        } else {
            protections
        };

        for (ordinal, state) in states.iter_mut().enumerate() {
            let progress = region
                .read(|image| image.progress(ordinal))
                .map_err(|_| InitStatus::InvalidArgument)?;
            if progress.mutation_sequence < state.recovered_cutoff {
                return Err(InitStatus::InvalidArgument);
            }
            state.header.live_records = progress.readable;
            state.index = DeviceIndex::attach_live(region.clone(), ordinal)
                .map_err(|_| InitStatus::InvalidArgument)?;
            state
                .index
                .configure_snapshot_retention(self.config.snapshot_memory_bytes - (12 << 20));
            state.allocator = ExtentAllocator::new();
        }
        for protection in protections {
            let ordinal = protection.device_ordinal;
            let state = states.get_mut(ordinal).ok_or(InitStatus::InvalidArgument)?;
            let progress = region
                .read(|image| image.progress(ordinal))
                .map_err(|_| InitStatus::InvalidArgument)?;
            if protection.cutoff > progress.mutation_sequence {
                return Err(InitStatus::InvalidArgument);
            }
            state.recovered_quarantine.push(RetiredExtent {
                extent: Extent::new(protection.first_unit, protection.unit_count),
                cutoff: protection.cutoff,
                batch: 0,
                recovered_protection: Some(protection),
            });
        }
        tracing::debug!(
            devices = states.len(),
            "g3: attached live key and extent structures without replay"
        );
        Ok(())
    }

    /// Deregister one file registration. `false` keeps it registered (the fd must then stay
    /// open: closing an fd NIXL still knows lets the kernel reuse the number).
    fn deregister_file(&self, e: &mut FileEntry) -> bool {
        // Mirrors first: a lane may not keep a registration of a closed fd.
        if let Some(lanes) = self.lanes.borrow().as_ref() {
            if !lanes.deregister_file(e.fd) {
                return false;
            }
        }
        match e.handle.as_mut() {
            Some(h) => match h.deregister() {
                Ok(()) => true,
                Err(err) => {
                    tracing::error!(error = ?err, device = e.device_id, "g3: file deregistration failed");
                    false
                }
            },
            None => true,
        }
    }

    /// Retire every registration, close the files and drop the agent (`discard`). `false`
    /// when a registration could not be retired: it (with its fd, the devices and the
    /// agent) is retained for a retry.
    pub(super) async fn discard(&self) -> bool {
        let pending = self
            .nixl_agent
            .borrow()
            .as_ref()
            .is_some_and(|agent| agent.pending_len() != 0);
        if pending {
            return false;
        }
        self.clear_regions();
        let entries = std::mem::take(&mut *self.files.borrow_mut());
        let mut fds = Vec::with_capacity(entries.len());
        let mut kept = Vec::new();
        for mut e in entries {
            if self.deregister_file(&mut e) {
                fds.push(e.fd);
            } else {
                kept.push(e);
            }
        }
        let ok = kept.is_empty();
        self.files.borrow_mut().extend(kept);
        if ok {
            self.devices.borrow_mut().clear();
            *self.nixl_agent.borrow_mut() = None;
            self.stop_lanes();
        }
        let _ = run_blocking(move || close_fds(fds)).await;
        ok
    }

    pub(super) fn stage_before(&self, id: DeviceId, stage: PersistenceStage) -> bool {
        self.observer
            .borrow()
            .as_ref()
            .is_none_or(|o| o.before(id, stage))
    }

    pub(super) fn stage_after(&self, id: DeviceId, stage: PersistenceStage, success: bool) -> bool {
        match self.observer.borrow().as_ref() {
            Some(o) => o.after(id, stage, success) && success,
            None => success,
        }
    }

    pub(super) async fn persist(&self, mode: CloseMode) -> CloseResult {
        let mut result = CloseResult::default();
        let devices = self.devices.borrow().clone();
        for device in devices {
            let success = if device.failed.load(std::sync::atomic::Ordering::Acquire) {
                false
            } else if mode == CloseMode::Discard {
                super::snapshot_publication::discard(self, device.clone()).await
            } else if device.snapshot.disk_header.get().reset {
                false
            } else {
                super::snapshot_publication::checkpoint(self, device.clone()).await
            };
            let status = if success {
                CloseStatus::Success
            } else {
                CloseStatus::IoError
            };
            result.devices.push(DeviceCloseResult {
                device_id: device.config.device_id,
                status,
            });
            if !success {
                result.status = status;
            }
        }
        result
    }

    /// Wait until the main NIXL agent has no posted transfer, at most `limit`.
    pub(super) async fn wait_requests_done(&self, limit: Duration) -> bool {
        let Some(ep) = self.nixl_agent.borrow().clone() else {
            return true;
        };
        let end = tokio::time::Instant::now() + limit;
        while ep.pending_len() > 0 {
            if tokio::time::Instant::now() >= end {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        true
    }

    pub(super) async fn retire_files(&self) -> CloseResult {
        let mut result = CloseResult::default();
        {
            let mut rr = self.retirement_results.borrow_mut();
            if rr.is_empty() {
                *rr = self
                    .devices
                    .borrow()
                    .iter()
                    .map(|d| DeviceCloseResult {
                        device_id: d.config.device_id,
                        status: CloseStatus::Success,
                    })
                    .collect();
            }
        }
        let ids: Vec<DeviceId> = self.files.borrow().iter().map(|f| f.device_id).collect();
        // Pre-retirement failures retain ALL registrations.
        for &id in &ids {
            if !self.stage_before(id, PersistenceStage::FileRetire) {
                result.status = CloseStatus::IoError;
                result.devices = self.retirement_results.borrow().clone();
                set_status(&mut result.devices, id, CloseStatus::IoError);
                return result;
            }
        }
        let entries = std::mem::take(&mut *self.files.borrow_mut());
        let mut fds = Vec::with_capacity(entries.len());
        let mut kept = Vec::new();
        for mut e in entries {
            let device_id = e.device_id;
            let retired = self.deregister_file(&mut e);
            // A failed deregistration keeps the registration and its fd for a retry.
            let ok = self.stage_after(device_id, PersistenceStage::FileRetire, retired);
            if retired {
                fds.push(e.fd);
            } else {
                result.status = CloseStatus::IoError;
                kept.push(e);
            }
            set_status(
                &mut self.retirement_results.borrow_mut(),
                device_id,
                if ok {
                    CloseStatus::Success
                } else {
                    CloseStatus::IoError
                },
            );
        }
        self.files.borrow_mut().extend(kept);
        let _ = run_blocking(move || close_fds(fds)).await;
        result.devices = self.retirement_results.borrow().clone();
        for d in &result.devices {
            if d.status != CloseStatus::Success {
                result.status = d.status;
            }
        }
        result.resources_retired = self.files.borrow().is_empty();
        result
    }
}

fn set_status(results: &mut [DeviceCloseResult], id: DeviceId, status: CloseStatus) {
    for d in results.iter_mut().filter(|d| d.device_id == id) {
        d.status = status;
    }
}

/// Device under construction during init (before it is shared as `Rc<Device>`).
struct DeviceState {
    disk_header: DeviceHeader,
    authorities: [Authority; 2],
    reset_required: bool,
    config: DeviceConfig,
    header: FileHeader,
    index: DeviceIndex,
    allocator: ExtentAllocator,
    fd: i32,
    /// A block device (not a regular file).
    block: bool,
    recovered_cutoff: u64,
    recovered_quarantine: Vec<super::snapshot_state::RetiredExtent>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_device_opens_buffered_without_o_sync() {
        let flags = device_open_flags(&DeviceConfig::default(), false);
        assert_eq!(flags & libc::O_ACCMODE, libc::O_RDWR);
        assert_ne!(flags & libc::O_CLOEXEC, 0);
        assert_eq!(flags & libc::O_SYNC, 0);
        assert_eq!(flags & libc::O_DIRECT, 0);
    }

    #[test]
    fn sync_data_reports_syscall_failure() {
        let dir = std::env::temp_dir().join(format!("ssd_pooling-sync-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::fs::File::create(dir.join("f")).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        use std::os::fd::AsRawFd;
        assert!(rt.block_on(sync_data(file.as_raw_fd())));
        assert!(!rt.block_on(sync_data(-1)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn block_device_opens_exclusively() {
        let config = DeviceConfig::default();
        assert_eq!(device_open_flags(&config, false) & libc::O_EXCL, 0);
        assert_eq!(
            device_open_flags(&config, true) & libc::O_EXCL,
            libc::O_EXCL
        );
    }

    #[test]
    fn direct_io_adds_o_direct() {
        let config = DeviceConfig {
            direct_io: true,
            ..Default::default()
        };
        assert_ne!(device_open_flags(&config, false) & libc::O_DIRECT, 0);
    }
}
