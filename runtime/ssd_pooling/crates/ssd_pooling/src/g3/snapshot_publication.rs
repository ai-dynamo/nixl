// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-device streaming snapshot publication.

use std::rc::Rc;

use nixl_sys::{MemType, XferDescList, XferOp};

use super::device_index::SnapshotCapture;
use super::format::{encode_record, RECORD_BYTES};
use super::lifecycle::sync_data;
use super::local_g3::{
    AlignedBuf, Device, DramRegion, PersistenceObserver, PersistenceStage, AGENT_NAME,
};
use super::snapshot_codec::SnapshotEncoder;
use super::snapshot_format::{Authority, SnapshotHeader};
use crate::nixl_rt::{Keepalive, NixlAsyncAgent};

const ALIGN: usize = 4096;
const BODY_BUFFER: usize = 1024 * 1024;
const NATIVE_BUDGET: usize = 2 * BODY_BUFFER;

struct NativeCharge {
    total: Rc<std::cell::Cell<usize>>,
    bytes: usize,
}

impl Drop for NativeCharge {
    fn drop(&mut self) {
        self.total.set(self.total.get() - self.bytes);
    }
}

/// Owns all objects a publication needs even if its original waiter is cancelled.
#[derive(Clone)]
pub(super) struct SnapshotIo {
    pub ep: NixlAsyncAgent,
    pub observer: Rc<std::cell::RefCell<Option<Rc<dyn PersistenceObserver>>>>,
}

impl SnapshotIo {
    async fn write(
        &self,
        device: &Device,
        offset: u64,
        bytes: &[u8],
        stage: PersistenceStage,
    ) -> bool {
        if bytes.is_empty()
            || !bytes.len().is_multiple_of(ALIGN)
            || !offset.is_multiple_of(ALIGN as u64)
        {
            return false;
        }
        if self
            .observer
            .borrow()
            .as_ref()
            .is_some_and(|o| !o.before(device.config.device_id, stage))
        {
            return false;
        }
        let total = device.snapshot.native_bytes.clone();
        let Some(next) = total.get().checked_add(bytes.len()) else {
            return false;
        };
        if next > NATIVE_BUDGET {
            return false;
        }
        total.set(next);
        let charge = Rc::new(NativeCharge {
            total,
            bytes: bytes.len(),
        });
        let Some(mut buffer) = AlignedBuf::new(bytes.len()) else {
            return false;
        };
        buffer.as_mut_slice().copy_from_slice(bytes);
        let Ok(registration) = self.ep.agent().register_memory(
            &DramRegion {
                addr: buffer.addr(),
                len: buffer.len(),
            },
            None,
        ) else {
            return false;
        };
        let (Ok(mut local), Ok(mut remote)) = (
            XferDescList::new(MemType::Dram),
            XferDescList::new(MemType::File),
        ) else {
            return false;
        };
        local.add_desc(buffer.addr(), buffer.len(), 0);
        remote.add_desc(offset as usize, buffer.len(), device.fd as u64);
        let keepalive = Keepalive::new(registration)
            .with(buffer.handle())
            .with(charge);
        let mut result = self
            .ep
            .transfer(XferOp::Write, &local, &remote, AGENT_NAME, keepalive)
            .await
            .is_ok();
        // The device is not opened with `O_SYNC`: the write is durable only after a barrier.
        if result {
            result = sync_data(device.fd).await;
        }
        self.observer
            .borrow()
            .as_ref()
            .is_none_or(|o| o.after(device.config.device_id, stage, result))
            && result
    }
}

struct BodyWriter<'a> {
    io: &'a SnapshotIo,
    device: &'a Device,
    offset: u64,
    pending: Vec<u8>,
    total: u64,
    crc: u32,
}

impl<'a> BodyWriter<'a> {
    fn new(io: &'a SnapshotIo, device: &'a Device, region: u32) -> Self {
        let region_bytes = device.snapshot.disk_header.get().geometry.region_bytes;
        Self {
            io,
            device,
            offset: 3 * ALIGN as u64 + u64::from(region) * region_bytes + ALIGN as u64,
            pending: Vec::with_capacity(BODY_BUFFER),
            total: 0,
            crc: 0,
        }
    }

    async fn push(&mut self, mut data: &[u8], maximum: u64) -> bool {
        let Some(total) = self.total.checked_add(data.len() as u64) else {
            return false;
        };
        if total > maximum {
            return false;
        }
        self.total = total;
        self.crc = crc32c::crc32c_append(self.crc, data);
        while !data.is_empty() {
            let take = (BODY_BUFFER - self.pending.len()).min(data.len());
            self.pending.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.pending.len() == BODY_BUFFER && !self.flush().await {
                return false;
            }
        }
        true
    }

    async fn flush(&mut self) -> bool {
        if self.pending.is_empty() {
            return true;
        }
        self.pending
            .resize(self.pending.len().div_ceil(ALIGN) * ALIGN, 0);
        if !self
            .io
            .write(
                self.device,
                self.offset,
                &self.pending,
                PersistenceStage::SnapshotBody,
            )
            .await
        {
            return false;
        }
        self.offset += self.pending.len() as u64;
        self.pending.clear();
        true
    }
}

/// Result distinguishes a valid raw fallback from an I/O or encoding failure.
enum ImageResult {
    Complete(SnapshotHeader),
    Expansion,
    Failed,
}

async fn build_image(
    io: &SnapshotIo,
    device: &Device,
    capture: &SnapshotCapture,
    region: u32,
    generation: u64,
    compressed: bool,
) -> ImageResult {
    let disk_header = device.snapshot.disk_header.get();
    let maximum = match capture.record_count().checked_mul(RECORD_BYTES as u64) {
        Some(n) => n,
        None => return ImageResult::Failed,
    };
    let header = *device.header.borrow();
    let mut writer = BodyWriter::new(io, device, region);
    let mut encoder = if compressed {
        match SnapshotEncoder::new() {
            Ok(e) => Some(e),
            Err(_) => return ImageResult::Failed,
        }
    } else {
        None
    };
    let mut cursor = 0;
    let mut count = 0u64;
    let mut decoded_crc = 0u32;
    loop {
        let chunk = capture.capture_chunk(cursor, 256);
        if chunk.failed {
            return ImageResult::Failed;
        }
        cursor = chunk.next;
        let mut bytes = Vec::with_capacity(chunk.records.len() * RECORD_BYTES);
        for record in chunk.records {
            let mut record_bytes = [0; RECORD_BYTES];
            if encode_record(&record, &header, &mut record_bytes).is_err() {
                return ImageResult::Failed;
            }
            bytes.extend_from_slice(&record_bytes);
            count += 1;
        }
        decoded_crc = crc32c::crc32c_append(decoded_crc, &bytes);
        if let Some(mut codec) = encoder.take() {
            let result = tokio::task::spawn_blocking(move || {
                let output = codec.push(&bytes)?;
                Ok::<_, std::io::Error>((codec, output))
            })
            .await;
            let Ok(Ok((codec, output))) = result else {
                return ImageResult::Failed;
            };
            encoder = Some(codec);
            if writer.total.saturating_add(output.len() as u64) > maximum {
                return ImageResult::Expansion;
            }
            if !writer.push(&output, maximum).await {
                return ImageResult::Failed;
            }
        } else if !writer.push(&bytes, maximum).await {
            return ImageResult::Failed;
        }
        if chunk.done {
            break;
        }
        tokio::task::yield_now().await;
    }
    if count != capture.record_count() {
        return ImageResult::Failed;
    }
    let decoded_len = match count.checked_mul(RECORD_BYTES as u64) {
        Some(n) => n,
        None => return ImageResult::Failed,
    };
    if let Some(codec) = encoder {
        let Ok(Ok(output)) = tokio::task::spawn_blocking(move || codec.finish()).await else {
            return ImageResult::Failed;
        };
        if writer.total.saturating_add(output.len() as u64) >= decoded_len {
            return ImageResult::Expansion;
        }
        if !writer.push(&output, maximum).await {
            return ImageResult::Failed;
        }
    }
    if !writer.flush().await {
        return ImageResult::Failed;
    }
    ImageResult::Complete(SnapshotHeader {
        incarnation: disk_header.incarnation,
        generation,
        cutoff: capture.cutoff(),
        records: count,
        codec: u32::from(compressed),
        encoded_len: writer.total,
        decoded_len,
        encoded_crc: writer.crc,
        decoded_crc,
    })
}

/// Construct an inactive image. Caller must retain its view until the authorities retire.
pub(super) async fn write_image(
    io: &SnapshotIo,
    device: &Device,
    capture: &SnapshotCapture,
    region: u32,
    generation: u64,
) -> Option<SnapshotHeader> {
    let image = match build_image(io, device, capture, region, generation, true).await {
        ImageResult::Complete(header) => header,
        ImageResult::Expansion => {
            match build_image(io, device, capture, region, generation, false).await {
                ImageResult::Complete(header) => header,
                _ => return None,
            }
        }
        ImageResult::Failed => return None,
    };
    let bytes = image.encode(device.snapshot.disk_header.get().geometry)?;
    let offset = 3 * ALIGN as u64
        + u64::from(region) * device.snapshot.disk_header.get().geometry.region_bytes;
    io.write(device, offset, &bytes, PersistenceStage::SnapshotBody)
        .await
        .then_some(image)
}

/// Persist a single authority block, returning success only after its durable transfer.
pub(super) async fn write_authority(
    io: &SnapshotIo,
    device: &Device,
    slot: usize,
    authority: Authority,
    stage: PersistenceStage,
) -> bool {
    let Some(bytes) = authority.encode() else {
        return false;
    };
    io.write(device, (1 + slot as u64) * ALIGN as u64, &bytes, stage)
        .await
}

/// Retry the exact authority write after an uncertain result before making any other writes.
async fn resolve_pending(io: &SnapshotIo, device: &Device) -> bool {
    let Some(pending) = device.snapshot.pending.get() else {
        return true;
    };
    let stage = if pending.retirement {
        PersistenceStage::RetireAuthority
    } else {
        PersistenceStage::CommitAuthority
    };
    if !write_authority(io, device, pending.slot, pending.authority, stage).await {
        return false;
    }
    device.snapshot.authorities.borrow_mut()[pending.slot] = pending.authority;
    device.snapshot.candidate_cutoff.set(pending.cutoff);
    device.snapshot.pending.set(None);
    true
}

async fn authority_write(
    io: &SnapshotIo,
    device: &Device,
    pending: super::snapshot_state::PendingAuthority,
) -> bool {
    device.snapshot.pending.set(Some(pending));
    resolve_pending(io, device).await
}

/// Release only reader-drained extents covered by a retired authority and finalized scope.
pub(super) async fn release_eligible(device: &Device) -> bool {
    let cutoff = device.snapshot.persisted_cutoff.get();
    let epoch = device.snapshot.release_epoch.get();
    let mut index = 0;
    let mut live_batches = rustc_hash::FxHashSet::default();
    loop {
        let done = {
            let finished = device.snapshot.finished_batches.borrow();
            let mut quarantine = device.snapshot.quarantine.borrow_mut();
            let mut visited = 0;
            while index < quarantine.len() && visited < 256 {
                visited += 1;
                let retired = &quarantine[index];
                if retired.cutoff <= cutoff
                    && (retired.batch == 0 || finished.contains(&retired.batch))
                {
                    let extent = retired.extent;
                    if let Some((region, ordinal)) = &device.live {
                        let protection = retired.recovered_protection.unwrap_or(
                            super::region_layout::RegionProtection {
                                device_ordinal: *ordinal,
                                first_unit: extent.first_unit,
                                unit_count: extent.unit_count,
                                cutoff: retired.cutoff,
                                kind: super::region_layout::RegionProtectionKind::Retired,
                                authority_mask: 3,
                            },
                        );
                        if region
                            .transact(|image| {
                                image.remove_protection(protection)?;
                                if !image.allocator(*ordinal)?.release(extent) {
                                    return Err(crate::g3::Status::IoError);
                                }
                                Ok(())
                            })
                            .is_err()
                        {
                            device
                                .failed
                                .store(true, std::sync::atomic::Ordering::Release);
                            return false;
                        }
                        quarantine.swap_remove(index);
                        continue;
                    }
                    if let Some(binding) = device.shared_region.borrow().clone() {
                        use super::region_layout::RegionProtectionKind;
                        let protection = retired.recovered_protection.unwrap_or(
                            super::region_layout::RegionProtection {
                                device_ordinal: binding.ordinal,
                                first_unit: extent.first_unit,
                                unit_count: extent.unit_count,
                                cutoff: retired.cutoff,
                                kind: RegionProtectionKind::Retired,
                                authority_mask: 3,
                            },
                        );
                        let outcome = match protection.kind {
                            RegionProtectionKind::Retired => {
                                binding.coordinator.borrow_mut().release_retired(protection)
                            }
                            RegionProtectionKind::Reservation => binding
                                .coordinator
                                .borrow_mut()
                                .release_abandoned(protection),
                        };
                        if outcome.is_err() {
                            binding.fail_group();
                            return false;
                        }
                    }
                    if !device.allocator.borrow_mut().release(extent) {
                        if let Some(binding) = device.shared_region.borrow().as_ref() {
                            binding.fail_group();
                        }
                        device
                            .failed
                            .store(true, std::sync::atomic::Ordering::Release);
                        return false;
                    }
                    quarantine.swap_remove(index);
                } else {
                    if retired.batch != 0 {
                        live_batches.insert(retired.batch);
                    }
                    index += 1;
                }
            }
            index == quarantine.len()
        };
        if done {
            break;
        }
        tokio::task::yield_now().await;
    }
    device
        .snapshot
        .finished_batches
        .borrow_mut()
        .retain(|id| live_batches.contains(id));
    device.snapshot.completed_release_epoch.set(epoch);
    true
}

/// Resolve uncertainty, publish at most one new view, then retire the prior authority.
pub(super) async fn publish(io: &SnapshotIo, device: &Device) -> bool {
    use super::snapshot_state::PendingAuthority;
    if device.failed.load(std::sync::atomic::Ordering::Acquire)
        || !resolve_pending(io, device).await
    {
        return false;
    }
    while device.index.prune_snapshot_versions(256) != 0 {
        tokio::task::yield_now().await;
    }
    let authorities = *device.snapshot.authorities.borrow();
    let (older, newer) = if authorities[0].sequence < authorities[1].sequence {
        (0, 1)
    } else {
        (1, 0)
    };
    let a = authorities[newer];
    let b = authorities[older];
    if a.generation != b.generation || a.region != b.region || a.snapshot_crc != b.snapshot_crc {
        let Some(sequence) = a.sequence.checked_add(1) else {
            return false;
        };
        let retirement = Authority { sequence, ..a };
        if !authority_write(
            io,
            device,
            PendingAuthority {
                slot: older,
                authority: retirement,
                cutoff: device.snapshot.candidate_cutoff.get(),
                retirement: true,
            },
        )
        .await
        {
            return false;
        }
    }
    device
        .snapshot
        .persisted_cutoff
        .set(device.snapshot.candidate_cutoff.get());
    if !release_eligible(device).await {
        return false;
    }
    if device.index.mutation_sequence() == device.snapshot.persisted_cutoff.get() {
        return true;
    }
    let authorities = *device.snapshot.authorities.borrow();
    let (older, newer) = if authorities[0].sequence < authorities[1].sequence {
        (0, 1)
    } else {
        (1, 0)
    };
    let current = authorities[newer];
    let Some(commit_sequence) = current.sequence.checked_add(1) else {
        return false;
    };
    if commit_sequence.checked_add(1).is_none() {
        return false;
    }
    let Some(generation) = current.generation.checked_add(1) else {
        return false;
    };
    let Some(capture) = device.index.start_capture() else {
        return false;
    };
    let pause = device.snapshot.pause.borrow_mut().take();
    if let Some(pause) = pause {
        pause.entered.notify_one();
        pause.resume.notified().await;
    }
    // Payload of the captured view was written before it became visible; it must be
    // durable before any snapshot that refers to it.
    if !sync_data(device.fd).await {
        return false;
    }
    let region = 1 - current.region;
    let Some(image) = write_image(io, device, &capture, region, generation).await else {
        return false;
    };
    let Some(image_bytes) = image.encode(device.snapshot.disk_header.get().geometry) else {
        return false;
    };
    let snapshot_crc = u32::from_le_bytes(image_bytes[88..92].try_into().expect("CRC width"));
    let next = Authority {
        incarnation: current.incarnation,
        sequence: commit_sequence,
        generation,
        region,
        snapshot_crc,
    };
    device.snapshot.candidate_cutoff.set(image.cutoff);
    if !authority_write(
        io,
        device,
        PendingAuthority {
            slot: older,
            authority: next,
            cutoff: image.cutoff,
            retirement: false,
        },
    )
    .await
    {
        return false;
    }
    let retirement = Authority {
        sequence: commit_sequence + 1,
        ..next
    };
    if !authority_write(
        io,
        device,
        PendingAuthority {
            slot: newer,
            authority: retirement,
            cutoff: image.cutoff,
            retirement: true,
        },
    )
    .await
    {
        return false;
    }
    device.snapshot.persisted_cutoff.set(image.cutoff);
    drop(capture);
    while device.index.prune_snapshot_versions(256) != 0 {
        tokio::task::yield_now().await;
    }
    release_eligible(device).await
}

/// Ensure a cutoff is published while spawned work outlives a cancelled waiter.
pub(super) async fn checkpoint(store: &super::local_g3::LocalG3, device: Rc<Device>) -> bool {
    let Some(ep) = store.nixl_agent.borrow().clone() else {
        return false;
    };
    let io = SnapshotIo {
        ep,
        observer: store.observer.clone(),
    };
    checkpoint_owned(store.rt.clone(), io, device).await
}

/// Checkpoint from an independently owned operation or timer.
pub(super) async fn checkpoint_owned(
    rt: crate::nixl_rt::AgentRuntime,
    io: SnapshotIo,
    device: Rc<Device>,
) -> bool {
    let target = device.index.mutation_sequence();
    let target_epoch = device.snapshot.release_epoch.get();
    let mut waited = false;
    loop {
        let notified = device.snapshot.changed.notified();
        if !device.snapshot.in_flight.get() {
            if waited {
                if !device.snapshot.last_success.get() {
                    return false;
                }
                if device.snapshot.persisted_cutoff.get() >= target
                    && device.snapshot.pending.get().is_none()
                    && device.snapshot.completed_release_epoch.get() >= target_epoch
                {
                    return true;
                }
            }
            device.snapshot.in_flight.set(true);
            device.snapshot.last_success.set(false);
            let worker_device = device.clone();
            let worker_io = io.clone();
            rt.spawn_tracked(async move {
                let _guard = PublicationGuard(worker_device.clone());
                let success = publish(&worker_io, &worker_device).await;
                worker_device.snapshot.last_success.set(success);
                if success {
                    worker_device
                        .snapshot
                        .schedule
                        .borrow_mut()
                        .success(tokio::time::Instant::now());
                }
            });
        }
        waited = true;
        notified.await;
    }
}

struct PublicationGuard(Rc<Device>);

impl Drop for PublicationGuard {
    fn drop(&mut self) {
        self.0.snapshot.in_flight.set(false);
        self.0.snapshot.changed.notify_waiters();
    }
}

/// Persist a reset marker for explicit discard, keeping ownership if the waiter is cancelled.
pub(super) async fn discard(store: &super::local_g3::LocalG3, device: Rc<Device>) -> bool {
    loop {
        let notified = device.snapshot.changed.notified();
        if !device.snapshot.in_flight.get() {
            break;
        }
        notified.await;
    }
    let mut header = device.snapshot.disk_header.get();
    if !header.reset {
        let Ok(incarnation) = super::format::new_uuid() else {
            return false;
        };
        header.incarnation = incarnation;
        header.reset = true;
        device.snapshot.disk_header.set(header);
    }
    let Some(bytes) = header.encode(&device.config) else {
        return false;
    };
    let Some(ep) = store.nixl_agent.borrow().clone() else {
        return false;
    };
    let io = SnapshotIo {
        ep,
        observer: store.observer.clone(),
    };
    device.snapshot.in_flight.set(true);
    device.snapshot.last_success.set(false);
    let worker_device = device.clone();
    let handle = store.rt.spawn_tracked(async move {
        let _guard = PublicationGuard(worker_device.clone());
        let success = io
            .write(&worker_device, 0, &bytes, PersistenceStage::ResetHeader)
            .await;
        worker_device.snapshot.last_success.set(success);
        success
    });
    handle.await.unwrap_or(false)
}

/// Start untracked timers; only actual publication tasks hold runtime busy tokens.
pub(super) fn start_timers(store: &super::local_g3::LocalG3) {
    let Some(ep) = store.nixl_agent.borrow().clone() else {
        return;
    };
    let observer = store.observer.clone();
    let interval = store.config.snapshot_interval;
    for device in store.devices.borrow().iter() {
        *device.snapshot.schedule.borrow_mut() =
            super::snapshot_schedule::RoutineSchedule::new(interval, tokio::time::Instant::now());
        let weak = Rc::downgrade(device);
        let rt = store.rt.clone();
        let worker_rt = rt.clone();
        let io = SnapshotIo {
            ep: ep.clone(),
            observer: observer.clone(),
        };
        let task = rt.spawn_local(async move {
            loop {
                let Some(device) = weak.upgrade() else {
                    return;
                };
                let Some(deadline) = device.snapshot.schedule.borrow().deadline() else {
                    return;
                };
                drop(device);
                tokio::time::sleep_until(deadline).await;
                let Some(device) = weak.upgrade() else {
                    return;
                };
                if !device
                    .snapshot
                    .schedule
                    .borrow()
                    .due(tokio::time::Instant::now())
                {
                    continue;
                }
                if device.index.mutation_sequence() != device.snapshot.persisted_cutoff.get()
                    || device.snapshot.pending.get().is_some()
                {
                    let ok = checkpoint_owned(worker_rt.clone(), io.clone(), device.clone()).await;
                    if !ok {
                        device
                            .snapshot
                            .schedule
                            .borrow_mut()
                            .failed(tokio::time::Instant::now());
                    }
                } else {
                    device
                        .snapshot
                        .schedule
                        .borrow_mut()
                        .success(tokio::time::Instant::now());
                }
            }
        });
        store.snapshot_timers.borrow_mut().push(task);
    }
}
