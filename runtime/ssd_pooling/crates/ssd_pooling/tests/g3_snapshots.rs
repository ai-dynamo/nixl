// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Full-payload snapshot recovery and authority retirement tests over real NIXL I/O.
//!
//! Test images live in a process-specific temporary directory.
//!
//! Tests are serialised: several POSIX agents in one process are fragile.

use std::cell::Cell;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Mutex;
use std::time::Duration;

use ssd_pooling::g3::format::HEADER_BYTES;
use ssd_pooling::g3::types::{
    CloseMode, CloseStatus, DeviceConfig, InitStatus, Key, LocalG3Config, RegistrationStatus,
    RegistrationToken, Removal, Status,
};
use ssd_pooling::g3::{
    BatchResult, LocalG3, LocalStorage, PersistenceObserver, PersistenceStage, Transfer,
};
use ssd_pooling::nixl_rt::{AgentRuntime, AgentThread, AgentThreadConfig};

static SERIAL: Mutex<()> = Mutex::new(());
const UNIT: u64 = 4096;

/// Directory of the disk files: `SSD_POOLING_TEST_DIR` (docs/testing.md) or the target directory
/// of the build, which is on a disk and not on tmpfs (O_DIRECT).
fn root() -> PathBuf {
    std::env::var_os("SSD_POOLING_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")))
        .join("ssd_pooling-rs-snapshots")
}

struct Buf {
    ptr: *mut u8,
    len: usize,
}

impl Buf {
    fn new(len: usize) -> Self {
        let mut p: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer, power-of-two alignment.
        assert_eq!(unsafe { libc::posix_memalign(&mut p, 4096, len) }, 0);
        // SAFETY: p points to len writable bytes.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, len) };
        Self { ptr: p.cast(), len }
    }
    fn addr(&self) -> usize {
        self.ptr as usize
    }
    fn slice(&self) -> &[u8] {
        // SAFETY: our allocation.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    fn slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: allocated by posix_memalign.
        unsafe { libc::free(self.ptr.cast()) };
    }
}

/// Deterministic value bytes (same function as the Python helper).
fn pattern(i: usize, size: usize) -> Vec<u8> {
    (0..size).map(|j| ((i * 31 + j) % 251) as u8).collect()
}

/// Run `f` as a task on a fresh agent thread; panics inside fail the test.
fn run_agent<F, Fut>(f: F)
where
    F: FnOnce(AgentRuntime) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + 'static,
{
    let thread = AgentThread::start(AgentThreadConfig::default()).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    thread
        .submit(move |rt| {
            let rt2 = rt.clone();
            let h = rt.spawn_local(async move { f(rt2).await });
            rt.spawn_local(async move {
                let _ = tx.send(h.await.is_ok());
            });
        })
        .unwrap();
    let ok = rx
        .recv_timeout(Duration::from_secs(1400))
        .expect("test timed out");
    thread.shutdown();
    assert!(ok, "task panicked");
}

/// Serialised test with its own directory, removed on success.
fn with_dir<F, Fut>(name: &str, f: F)
where
    F: FnOnce(AgentRuntime, PathBuf) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + 'static,
{
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = root().join(std::process::id().to_string()).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d2 = dir.clone();
    run_agent(move |rt| f(rt, d2));
    let _ = std::fs::remove_dir_all(&dir);
}

fn g3_config() -> LocalG3Config {
    LocalG3Config {
        polling_interval: Duration::from_micros(20),
        ..Default::default()
    }
}

fn cfg(dir: &Path, id: u64, capacity: u64, direct: bool) -> DeviceConfig {
    DeviceConfig {
        device_id: id,
        path: dir
            .join(format!("dev{id}.bin"))
            .to_string_lossy()
            .into_owned(),
        allow_creation: true,
        capacity_bytes: capacity,
        unit_bytes: UNIT,
        min_object_bytes: 1,
        max_key_bytes: 256,
        direct_io: direct,
    }
}

fn key(s: &str) -> Key {
    Key::new("", s)
}

struct Env {
    g3: Rc<LocalG3>,
    token: RegistrationToken,
    buf: Buf,
}

impl Env {
    async fn open(rt: &AgentRuntime, cfgs: Vec<DeviceConfig>) -> (Self, InitStatus) {
        let g3 = Rc::new(LocalG3::new(rt.clone(), g3_config()));
        let st = g3.init(cfgs).await;
        let buf = Buf::new(1 << 20);
        let token = if st == InitStatus::Success {
            let r = g3.register_memory(buf.addr(), buf.len as u64);
            assert_eq!(r.status, RegistrationStatus::Success);
            r.token
        } else {
            RegistrationToken::default()
        };
        (Self { g3, token, buf }, st)
    }

    async fn open_ok(rt: &AgentRuntime, cfgs: Vec<DeviceConfig>) -> Self {
        let (e, st) = Self::open(rt, cfgs).await;
        assert_eq!(st, InitStatus::Success);
        e
    }

    /// Transfer for slot `slot` (each slot is 32 KiB of the buffer).
    fn xfer(&self, k: &str, dev: u64, slot: usize, len: u64) -> Transfer {
        Transfer {
            identity: key(k),
            device_id: dev,
            registration: self.token,
            address: self.buf.addr() + slot * 32768,
            logical_bytes: len,
            ..Default::default()
        }
    }

    fn fill(&mut self, slot: usize, seed: usize, len: usize) {
        self.buf.slice_mut()[slot * 32768..slot * 32768 + len].copy_from_slice(&pattern(seed, len));
    }

    fn check(&self, slot: usize, seed: usize, len: usize) {
        assert_eq!(
            &self.buf.slice()[slot * 32768..slot * 32768 + len],
            &pattern(seed, len)[..],
            "slot {slot} differs"
        );
    }

    fn clear(&mut self) {
        self.buf.slice_mut().fill(0xA5);
    }
}

fn all(r: &BatchResult, s: Status) -> bool {
    r.status == Status::Success && r.items.iter().all(|&i| i == s)
}

/// Copy only after a checkpoint request has completed, without clean-close persistence.
fn crash_image(config: &DeviceConfig, suffix: &str) -> DeviceConfig {
    let mut image = config.clone();
    image.path = format!("{}.{}", config.path, suffix);
    image.allow_creation = false;
    std::fs::copy(&config.path, &image.path).unwrap();
    image
}

#[test]
fn committed_crash_image_recovers_complete_payload_buffered_and_direct() {
    for direct in [false, true] {
        with_dir(&format!("crash-{direct}"), move |rt, dir| async move {
            let config = cfg(&dir, 1, 4 << 20, direct);
            let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
            let keys = ["short".to_owned(), "x".repeat(256)];
            for (slot, name) in keys.iter().enumerate() {
                env.fill(slot, 101 + slot, 5000);
                assert!(all(
                    &env.g3.store(vec![env.xfer(name, 1, slot, 5000)]).await,
                    Status::Success
                ));
            }
            assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
            let image = crash_image(&config, "crash");
            assert_eq!(
                env.g3.close(CloseMode::Clean).await.status,
                CloseStatus::Success
            );
            drop(env);
            let mut recovered = Env::open_ok(&rt, vec![image]).await;
            assert_eq!(recovered.g3.list_keys().len(), keys.len());
            recovered.clear();
            for (slot, name) in keys.iter().enumerate() {
                assert!(all(
                    &recovered
                        .g3
                        .load(vec![recovered.xfer(name, 1, slot, 5000)])
                        .await,
                    Status::Success
                ));
                recovered.check(slot, 101 + slot, 5000);
            }
            assert_eq!(
                recovered.g3.close(CloseMode::Clean).await.status,
                CloseStatus::Success
            );
        });
    }
}

#[test]
fn deletion_retirement_and_reused_extent_never_resurrect_old_payload() {
    with_dir("reuse", |rt, dir| async move {
        let config = cfg(&dir, 1, 65536, false);
        let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
        env.fill(0, 1, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("same", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        assert!(all(
            &env.g3
                .remove(vec![Removal {
                    identity: key("same"),
                    device_id: 1
                }])
                .await,
            Status::Success
        ));
        env.fill(0, 2, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("same", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        let image = crash_image(&config, "crash");
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(env);
        let mut recovered = Env::open_ok(&rt, vec![image.clone()]).await;
        assert_eq!(recovered.g3.list_keys().len(), 1);
        recovered.clear();
        assert!(all(
            &recovered
                .g3
                .load(vec![recovered.xfer("same", 1, 0, 4096)])
                .await,
            Status::Success
        ));
        recovered.check(0, 2, 4096);
        assert_eq!(
            recovered.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(recovered);
        // Corrupt the authoritative region header after retirement and payload reuse.
        let mut bytes = std::fs::read(&image.path).unwrap();
        let sequence = |slot: usize| {
            u64::from_le_bytes(
                bytes[slot * HEADER_BYTES + 32..slot * HEADER_BYTES + 40]
                    .try_into()
                    .unwrap(),
            )
        };
        let authority = if sequence(1) > sequence(2) {
            HEADER_BYTES
        } else {
            2 * HEADER_BYTES
        };
        let region =
            u32::from_le_bytes(bytes[authority + 48..authority + 52].try_into().unwrap()) as usize;
        let region_bytes = u64::from_le_bytes(bytes[96..104].try_into().unwrap()) as usize;
        bytes[3 * HEADER_BYTES + region * region_bytes] ^= 1;
        std::fs::write(&image.path, bytes).unwrap();
        let (failed, status) = Env::open(&rt, vec![image]).await;
        assert_ne!(status, InitStatus::Success);
        failed.g3.close(CloseMode::Discard).await;
    });
}

#[test]
fn strict_modes_reject_existing_provisioning_and_missing_reopen() {
    with_dir("strict-modes", |rt, dir| async move {
        let config = cfg(&dir, 1, 4 << 20, false);
        let existing = vec![0xa5; config.capacity_bytes as usize];
        std::fs::write(&config.path, &existing).unwrap();
        let provision = LocalG3::new(
            rt.clone(),
            LocalG3Config {
                require_new_media: true,
                ..g3_config()
            },
        );
        assert_eq!(
            provision.init(vec![config.clone()]).await,
            InitStatus::InvalidArgument
        );
        assert_eq!(std::fs::read(&config.path).unwrap(), existing);
        std::fs::remove_file(&config.path).unwrap();
        let reopen = LocalG3::new(
            rt,
            LocalG3Config {
                require_existing_v2: true,
                ..g3_config()
            },
        );
        assert_eq!(
            reopen.init(vec![config.clone()]).await,
            InitStatus::InvalidArgument
        );
        assert!(!Path::new(&config.path).exists());
    });
}

#[test]
fn strict_v2_rejects_non_v2_media_without_modifying_it() {
    with_dir("strict-v2-foreign", |rt, dir| async move {
        let mut config = cfg(&dir, 1, 4 << 20, false);
        config.allow_creation = false;
        let mut bytes = vec![0xa5; config.capacity_bytes as usize];
        bytes[..8].copy_from_slice(b"NIXLG3F1");
        std::fs::write(&config.path, &bytes).unwrap();
        let g3 = LocalG3::new(
            rt,
            LocalG3Config {
                require_existing_v2: true,
                ..g3_config()
            },
        );
        assert_eq!(
            g3.init(vec![config.clone()]).await,
            InitStatus::InvalidArgument
        );
        assert_eq!(std::fs::read(&config.path).unwrap(), bytes);
    });
}

#[test]
fn media_without_the_current_header_is_rejected_even_on_a_clean_start() {
    with_dir("foreign-header", |rt, dir| async move {
        let config = cfg(&dir, 1, 4 << 20, false);
        let mut bytes = vec![0xa5; config.capacity_bytes as usize];
        bytes[..8].copy_from_slice(b"NIXLG3F1");
        std::fs::write(&config.path, &bytes).unwrap();
        for clean_start in [false, true] {
            let g3 = LocalG3::new(
                rt.clone(),
                LocalG3Config {
                    clean_start,
                    ..g3_config()
                },
            );
            assert_eq!(
                g3.init(vec![config.clone()]).await,
                InitStatus::InvalidArgument
            );
            assert_eq!(std::fs::read(&config.path).unwrap(), bytes);
        }
    });
}

/// Actual wall-clock default-cadence evidence; not an accelerated-clock substitute.
#[test]
fn slow_real_default_snapshot_intervals_recover_all_payload() {
    with_dir("real-default-intervals", |rt, dir| async move {
        let started = std::time::Instant::now();
        let config = cfg(&dir, 1, 4 << 20, false);
        let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
        assert_eq!(selected_generation(&config.path), 1);
        env.fill(0, 77, 5000);
        assert!(all(
            &env.g3.store(vec![env.xfer("first", 1, 0, 5000)]).await,
            Status::Success
        ));
        tokio::time::sleep(Duration::from_secs(610)).await;
        assert_eq!(selected_generation(&config.path), 2);
        tokio::time::sleep(Duration::from_secs(10)).await;
        assert_eq!(
            selected_generation(&config.path),
            2,
            "unchanged device rewrote snapshot"
        );
        env.fill(1, 88, 5000);
        assert!(all(
            &env.g3.store(vec![env.xfer("second", 1, 1, 5000)]).await,
            Status::Success
        ));
        tokio::time::sleep(Duration::from_secs(610)).await;
        assert_eq!(selected_generation(&config.path), 3);
        let image = crash_image(&config, "crash");
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(env);
        let mut recovered = Env::open_ok(&rt, vec![image]).await;
        assert_eq!(recovered.g3.list_keys().len(), 2);
        recovered.clear();
        assert!(all(
            &recovered
                .g3
                .load(vec![
                    recovered.xfer("first", 1, 0, 5000),
                    recovered.xfer("second", 1, 1, 5000)
                ])
                .await,
            Status::Success
        ));
        recovered.check(0, 77, 5000);
        recovered.check(1, 88, 5000);
        assert_eq!(
            recovered.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        eprintln!("default cadence evidence: elapsed={:?}, routine_publications=2, recovered_records=2, verified_payload_bytes=10000", started.elapsed());
    });
}

fn selected_generation(path: &str) -> u64 {
    let bytes = std::fs::read(path).unwrap();
    let mut selected = (0, 0);
    for slot in 1..=2 {
        let start = slot * HEADER_BYTES;
        let sequence = u64::from_le_bytes(bytes[start + 32..start + 40].try_into().unwrap());
        let generation = u64::from_le_bytes(bytes[start + 40..start + 48].try_into().unwrap());
        if sequence > selected.0 {
            selected = (sequence, generation);
        }
    }
    selected.1
}

struct FailBoundary {
    stage: PersistenceStage,
    after: bool,
    fired: Cell<bool>,
}

impl PersistenceObserver for FailBoundary {
    fn before(&self, _: u64, stage: PersistenceStage) -> bool {
        if !self.after && stage == self.stage && !self.fired.replace(true) {
            return false;
        }
        true
    }

    fn after(&self, _: u64, stage: PersistenceStage, success: bool) -> bool {
        if self.after && stage == self.stage && !self.fired.replace(true) {
            return false;
        }
        success
    }
}

#[test]
fn slow_publication_fault_boundaries_recover_only_permitted_complete_payload() {
    for stage in [
        PersistenceStage::SnapshotBody,
        PersistenceStage::CommitAuthority,
        PersistenceStage::RetireAuthority,
    ] {
        for after in [false, true] {
            with_dir(
                &format!("boundary-{stage:?}-{after}"),
                move |rt, dir| async move {
                    let config = cfg(&dir, 1, 4 << 20, false);
                    let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
                    env.fill(0, 11, 5000);
                    assert!(all(
                        &env.g3.store(vec![env.xfer("first", 1, 0, 5000)]).await,
                        Status::Success
                    ));
                    assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
                    env.fill(1, 22, 5000);
                    assert!(all(
                        &env.g3.store(vec![env.xfer("second", 1, 1, 5000)]).await,
                        Status::Success
                    ));
                    let fault = Rc::new(FailBoundary {
                        stage,
                        after,
                        fired: Cell::new(false),
                    });
                    env.g3.set_persistence_observer(fault.clone());
                    assert_ne!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
                    assert!(fault.fired.get());
                    let image = crash_image(&config, "crash");
                    assert_eq!(
                        env.g3.close(CloseMode::Clean).await.status,
                        CloseStatus::Success
                    );
                    drop(env);
                    let mut recovered = Env::open_ok(&rt, vec![image]).await;
                    let committed_second = stage == PersistenceStage::RetireAuthority
                        || (stage == PersistenceStage::CommitAuthority && after);
                    assert_eq!(
                        recovered.g3.list_keys().len(),
                        if committed_second { 2 } else { 1 }
                    );
                    recovered.clear();
                    assert!(all(
                        &recovered
                            .g3
                            .load(vec![recovered.xfer("first", 1, 0, 5000)])
                            .await,
                        Status::Success
                    ));
                    recovered.check(0, 11, 5000);
                    if committed_second {
                        assert!(all(
                            &recovered
                                .g3
                                .load(vec![recovered.xfer("second", 1, 1, 5000)])
                                .await,
                            Status::Success
                        ));
                        recovered.check(1, 22, 5000);
                    }
                    assert_eq!(
                        recovered.g3.close(CloseMode::Clean).await.status,
                        CloseStatus::Success
                    );
                },
            );
        }
    }
}

#[test]
fn slow_interrupted_clean_start_reset_resumes_without_payload_clear() {
    for stage in [
        PersistenceStage::ResetHeader,
        PersistenceStage::SnapshotBody,
        PersistenceStage::CommitAuthority,
        PersistenceStage::RetireAuthority,
        PersistenceStage::ActiveHeader,
    ] {
        for after in [false, true] {
            with_dir(
                &format!("reset-{stage:?}-{after}"),
                move |rt, dir| async move {
                    let config = cfg(&dir, 1, 4 << 20, false);
                    let clean = LocalG3Config {
                        clean_start: true,
                        ..g3_config()
                    };
                    let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
                    env.fill(0, 5, 4096);
                    assert!(all(
                        &env.g3.store(vec![env.xfer("old", 1, 0, 4096)]).await,
                        Status::Success
                    ));
                    assert_eq!(
                        env.g3.close(CloseMode::Clean).await.status,
                        CloseStatus::Success
                    );
                    drop(env);
                    let mut media = std::fs::read(&config.path).unwrap();
                    let tail = media.len() - HEADER_BYTES;
                    media[tail..].fill(0xa5);
                    std::fs::write(&config.path, media).unwrap();
                    let failed = LocalG3::new(rt.clone(), clean.clone());
                    let fault = Rc::new(FailBoundary {
                        stage,
                        after,
                        fired: Cell::new(false),
                    });
                    failed.set_persistence_observer(fault.clone());
                    assert_ne!(failed.init(vec![config.clone()]).await, InitStatus::Success);
                    assert!(fault.fired.get());
                    drop(failed);
                    let recovered = LocalG3::new(rt.clone(), clean);
                    assert_eq!(
                        recovered.init(vec![config.clone()]).await,
                        InitStatus::Success
                    );
                    assert!(recovered.list_keys().is_empty());
                    let media = std::fs::read(&config.path).unwrap();
                    assert!(media[media.len() - HEADER_BYTES..]
                        .iter()
                        .all(|&byte| byte == 0xa5));
                    assert_eq!(
                        recovered.close(CloseMode::Clean).await.status,
                        CloseStatus::Success
                    );
                },
            );
        }
    }
}

#[test]
fn torn_authority_block_rejects_media_with_other_valid_slot() {
    with_dir("torn-authority", |rt, dir| async move {
        let config = cfg(&dir, 1, 4 << 20, false);
        let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
        env.fill(0, 44, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("value", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        let pristine = std::fs::read(&config.path).unwrap();
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(env);
        for slot in [1, 2] {
            let mut torn = pristine.clone();
            // Model a sector-sized part of an authority replaced by unrelated bytes.
            torn[slot * HEADER_BYTES + 512..slot * HEADER_BYTES + 1024].fill(0x6d);
            std::fs::write(&config.path, torn).unwrap();
            let failed = LocalG3::new(rt.clone(), g3_config());
            assert_ne!(failed.init(vec![config.clone()]).await, InitStatus::Success);
        }
    });
}

#[derive(Default)]
struct SnapshotWrites(Cell<usize>, Cell<usize>, Cell<usize>);

impl PersistenceObserver for SnapshotWrites {
    fn before(&self, _: u64, stage: PersistenceStage) -> bool {
        if stage == PersistenceStage::CommitAuthority {
            self.1.set(self.1.get() + 1);
        }
        if stage == PersistenceStage::RetireAuthority {
            self.2.set(self.2.get() + 1);
        }
        if matches!(
            stage,
            PersistenceStage::SnapshotBody
                | PersistenceStage::CommitAuthority
                | PersistenceStage::RetireAuthority
        ) {
            self.0.set(self.0.get() + 1);
        }
        true
    }

    fn after(&self, _: u64, _: PersistenceStage, success: bool) -> bool {
        success
    }
}

#[test]
fn unchanged_failed_and_duplicate_operations_do_not_checkpoint() {
    with_dir("skip-clean", |rt, dir| async move {
        let config = cfg(&dir, 1, 4 << 20, false);
        let mut env = Env::open_ok(&rt, vec![config]).await;
        let writes = Rc::new(SnapshotWrites::default());
        env.g3.set_persistence_observer(writes.clone());
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        assert_eq!(writes.0.get(), 0);
        env.fill(0, 55, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("value", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        assert!(writes.0.get() > 0);
        writes.0.set(0);
        assert!(all(
            &env.g3.store(vec![env.xfer("value", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_ne!(
            env.g3
                .store(vec![env.xfer("value", 1, 0, 5000)])
                .await
                .items,
            vec![Status::Success]
        );
        assert_eq!(
            env.g3
                .remove(vec![Removal {
                    identity: key("missing"),
                    device_id: 1
                }])
                .await
                .items,
            vec![Status::NotFound]
        );
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        assert_eq!(writes.0.get(), 0);
        env.fill(1, 66, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("dirty", 1, 1, 4096)]).await,
            Status::Success
        ));
        assert_eq!(
            env.g3
                .remove(vec![Removal {
                    identity: key("still-missing"),
                    device_id: 1
                }])
                .await
                .items,
            vec![Status::NotFound]
        );
        assert_eq!(
            writes.0.get(),
            0,
            "missing-key removal persisted unrelated dirty state"
        );
        let order = Rc::new(std::cell::RefCell::new(
            ssd_pooling::placement::store_reclaimer::make_store_reclaimer(
                ssd_pooling::types::EvictionPolicy::Lru,
            ),
        ));
        let tracked = ssd_pooling::tracked_g3::TrackedLocalG3::new(env.g3.clone(), order);
        let reclaimer = ssd_pooling::tracked_g3::make_disk_reclaimer(
            Some(tracked),
            vec![1],
            ssd_pooling::types::EvictionConfig {
                policy: ssd_pooling::types::EvictionPolicy::Lru,
                low_watermark: 1.0,
                high_watermark: 1.0,
            },
            None,
        );
        assert_eq!(
            reclaimer
                .reclaim(1, 4096, std::collections::HashSet::new())
                .await,
            ssd_pooling::tracked_g3::ReclaimStatus::Reclaimed
        );
        assert_eq!(
            writes.0.get(),
            0,
            "no-victim reclamation persisted unrelated dirty state"
        );
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        assert!(writes.0.get() > 0);
        writes.0.set(0);

        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        assert_eq!(writes.0.get(), 0);
    });
}

#[test]
fn slow_multichunk_reclamation_commits_once_and_verifies_every_survivor() {
    with_dir("multichunk-reclaim", |rt, dir| async move {
        let config = cfg(&dir, 1, 1 << 20, false);
        let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
        let units = env.g3.stats(&[1])[0].data_bytes / UNIT;
        let count = units as usize - 8;
        assert!(count > 64);
        let order = Rc::new(std::cell::RefCell::new(
            ssd_pooling::placement::store_reclaimer::make_store_reclaimer(
                ssd_pooling::types::EvictionPolicy::Lru,
            ),
        ));
        for id in 0..count {
            let name = format!("value-{id}");
            env.fill(0, id, 4096);
            assert!(all(
                &env.g3.store(vec![env.xfer(&name, 1, 0, 4096)]).await,
                Status::Success
            ));
            order
                .borrow_mut()
                .touch(1, &ssd_pooling::placement::keys::order_id(&key(&name)));
        }
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        let writes = Rc::new(SnapshotWrites::default());
        env.g3.set_persistence_observer(writes.clone());
        let tracked = ssd_pooling::tracked_g3::TrackedLocalG3::new(env.g3.clone(), order);
        let reclaimer = ssd_pooling::tracked_g3::make_disk_reclaimer(
            Some(tracked),
            vec![1],
            ssd_pooling::types::EvictionConfig {
                policy: ssd_pooling::types::EvictionPolicy::Lru,
                low_watermark: 1.0,
                high_watermark: 1.0,
            },
            None,
        );
        assert_eq!(
            reclaimer
                .reclaim(1, (units - 16) * UNIT, std::collections::HashSet::new())
                .await,
            ssd_pooling::tracked_g3::ReclaimStatus::Reclaimed
        );
        assert_eq!(
            writes.1.get(),
            1,
            "reclamation checkpointed per victim chunk"
        );
        assert_eq!(writes.2.get(), 1);
        let survivors = env.g3.list_keys();
        assert!(count - survivors.len() > 32);
        let image = crash_image(&config, "crash");
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(env);
        let mut recovered = Env::open_ok(&rt, vec![image]).await;
        assert_eq!(recovered.g3.list_keys(), survivors);
        for entry in survivors {
            let name = entry.identity.key_bytes;
            let id: usize = name.strip_prefix("value-").unwrap().parse().unwrap();
            recovered.clear();
            assert!(all(
                &recovered
                    .g3
                    .load(vec![recovered.xfer(&name, 1, 0, 4096)])
                    .await,
                Status::Success
            ));
            recovered.check(0, id, 4096);
        }
        assert_eq!(
            recovered.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    });
}

#[test]
fn slow_cancelled_remover_and_stalled_capture_preserve_payload_and_device_independence() {
    with_dir("cancel-capture", |rt, dir| async move {
        let first = cfg(&dir, 1, 4 << 20, false);
        let second = cfg(&dir, 2, 4 << 20, false);
        let mut env = Env::open_ok(&rt, vec![first.clone(), second.clone()]).await;
        env.fill(0, 10, 4096);
        env.fill(1, 20, 4096);
        assert!(all(
            &env.g3
                .store(vec![
                    env.xfer("same", 1, 0, 4096),
                    env.xfer("other", 2, 1, 4096)
                ])
                .await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        assert_eq!(env.g3.checkpoint_for_test(2).await, CloseStatus::Success);
        // A new mutation ensures a real publishable view is captured before pausing.
        env.fill(2, 30, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("extra", 1, 2, 4096)]).await,
            Status::Success
        ));
        let reader = env.g3.hold_reader_for_test(1, &key("same"), 4096).unwrap();
        let (entered, resume) = env.g3.pause_checkpoint_for_test(1).unwrap();
        let raw = env.g3.clone();
        let publishing = tokio::task::spawn_local(async move { raw.checkpoint_for_test(1).await });
        tokio::time::timeout(Duration::from_secs(3), entered.notified())
            .await
            .unwrap();
        let before = env.g3.stats(&[1])[0].free_bytes;
        let raw = env.g3.clone();
        let deleting = tokio::task::spawn_local(async move {
            raw.remove(vec![Removal {
                identity: key("same"),
                device_id: 1,
            }])
            .await
        });
        tokio::time::timeout(Duration::from_secs(3), async {
            while !env.g3.locate(&[key("same")])[0].is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, before);
        deleting.abort();
        let _ = deleting.await;
        drop(reader);
        env.fill(3, 40, 4096);
        assert!(all(
            &env.g3
                .store(vec![env.xfer("independent", 2, 3, 4096)])
                .await,
            Status::Success
        ));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(3), env.g3.checkpoint_for_test(2))
                .await
                .unwrap(),
            CloseStatus::Success
        );
        assert!(
            !publishing.is_finished(),
            "first device did not remain stalled"
        );
        assert_eq!(
            env.g3.stats(&[1])[0].free_bytes,
            before,
            "publishable old view lost payload protection"
        );
        resume.notify_one();
        assert_eq!(publishing.await.unwrap(), CloseStatus::Success);
        tokio::time::timeout(Duration::from_secs(3), async {
            while env.g3.stats(&[1])[0].free_bytes != before + UNIT {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        env.fill(0, 99, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("same", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        let first_image = crash_image(&first, "crash");
        let second_image = crash_image(&second, "crash");
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(env);
        let mut recovered = Env::open_ok(&rt, vec![first_image, second_image]).await;
        assert_eq!(recovered.g3.list_keys().len(), 4);
        for (name, device, slot, seed) in [
            ("same", 1, 0, 99),
            ("extra", 1, 1, 30),
            ("other", 2, 2, 20),
            ("independent", 2, 3, 40),
        ] {
            recovered.clear();
            assert!(all(
                &recovered
                    .g3
                    .load(vec![recovered.xfer(name, device, slot, 4096)])
                    .await,
                Status::Success
            ));
            recovered.check(slot, seed, 4096);
        }
        assert_eq!(
            recovered.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    });
}

#[test]
fn pressure_retries_failed_delete_with_no_remaining_victims() {
    with_dir("failed-delete-pressure", |rt, dir| async move {
        let config = cfg(&dir, 1, 65536, false);
        let mut env = Env::open_ok(&rt, vec![config.clone()]).await;
        env.fill(0, 41, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("old", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        let before = env.g3.stats(&[1])[0].free_bytes;
        env.g3.set_persistence_observer(Rc::new(FailBoundary {
            stage: PersistenceStage::RetireAuthority,
            after: false,
            fired: Cell::new(false),
        }));
        assert_eq!(
            env.g3
                .remove(vec![Removal {
                    identity: key("old"),
                    device_id: 1
                }])
                .await
                .items,
            vec![Status::IoError]
        );
        assert!(env.g3.list_keys().is_empty());
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, before);
        let writes = Rc::new(SnapshotWrites::default());
        env.g3.set_persistence_observer(writes.clone());
        let order = Rc::new(std::cell::RefCell::new(
            ssd_pooling::placement::store_reclaimer::make_store_reclaimer(
                ssd_pooling::types::EvictionPolicy::Lru,
            ),
        ));
        let tracked = ssd_pooling::tracked_g3::TrackedLocalG3::new(env.g3.clone(), order);
        let reclaimer = ssd_pooling::tracked_g3::make_disk_reclaimer(
            Some(tracked),
            vec![1],
            ssd_pooling::types::EvictionConfig {
                policy: ssd_pooling::types::EvictionPolicy::Lru,
                low_watermark: 1.0,
                high_watermark: 1.0,
            },
            None,
        );
        let capacity = env.g3.stats(&[1])[0].data_bytes;
        assert_eq!(
            reclaimer
                .reclaim(1, capacity, std::collections::HashSet::new())
                .await,
            ssd_pooling::tracked_g3::ReclaimStatus::Reclaimed
        );
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, capacity);
        assert!(
            writes.0.get() > 0,
            "pressure did not retry the earlier authority retirement"
        );
        env.fill(0, 42, 4096);
        assert!(all(
            &env.g3.store(vec![env.xfer("new", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
        let image = crash_image(&config, "crash");
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(env);
        let mut recovered = Env::open_ok(&rt, vec![image]).await;
        assert_eq!(recovered.g3.list_keys().len(), 1);
        recovered.clear();
        assert!(all(
            &recovered
                .g3
                .load(vec![recovered.xfer("new", 1, 0, 4096)])
                .await,
            Status::Success
        ));
        recovered.check(0, 42, 4096);
        assert_eq!(
            recovered.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    });
}

/// Open with `clean_start` and `ephemeral_index`.
async fn open_ephemeral(rt: &AgentRuntime, cfgs: Vec<DeviceConfig>) -> Env {
    let config = LocalG3Config {
        clean_start: true,
        ephemeral_index: true,
        ..g3_config()
    };
    let g3 = Rc::new(LocalG3::new(rt.clone(), config));
    assert_eq!(g3.init(cfgs).await, InitStatus::Success);
    let buf = Buf::new(1 << 20);
    let r = g3.register_memory(buf.addr(), buf.len as u64);
    assert_eq!(r.status, RegistrationStatus::Success);
    Env {
        g3,
        token: r.token,
        buf,
    }
}

/// Store `value-{id}` (one unit, pattern `id`) for every id in `ids`.
async fn store_values(env: &mut Env, ids: std::ops::Range<usize>) {
    for id in ids {
        env.fill(0, id, 4096);
        let name = format!("value-{id}");
        assert!(all(
            &env.g3.store(vec![env.xfer(&name, 1, 0, 4096)]).await,
            Status::Success
        ));
    }
}

async fn remove_value(env: &Env, id: usize) -> BatchResult {
    env.g3
        .remove(vec![Removal {
            identity: key(&format!("value-{id}")),
            device_id: 1,
        }])
        .await
}

#[test]
fn default_delete_checkpoints_before_completing() {
    with_dir("default-delete", |rt, dir| async move {
        let mut env = Env::open_ok(&rt, vec![cfg(&dir, 1, 1 << 20, false)]).await;
        store_values(&mut env, 0..2).await;
        let writes = Rc::new(SnapshotWrites::default());
        env.g3.set_persistence_observer(writes.clone());
        assert!(all(&remove_value(&env, 0).await, Status::Success));
        assert_eq!(writes.1.get(), 1, "delete did not commit a snapshot");
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    });
}

#[test]
fn ephemeral_index_deletes_without_checkpoint_and_reuses_space_at_once() {
    with_dir("ephemeral", |rt, dir| async move {
        let config = cfg(&dir, 1, 1 << 20, false);
        let mut env = open_ephemeral(&rt, vec![config.clone()]).await;
        let units = (env.g3.stats(&[1])[0].data_bytes / UNIT) as usize;
        store_values(&mut env, 0..units).await;
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, 0);
        let writes = Rc::new(SnapshotWrites::default());
        env.g3.set_persistence_observer(writes.clone());

        // A delete writes no snapshot and its unit is allocatable when it returns.
        assert!(all(&remove_value(&env, 0).await, Status::Success));
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, UNIT);
        store_values(&mut env, units..units + 1).await;
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, 0);

        // So does an eviction.
        let order = Rc::new(std::cell::RefCell::new(
            ssd_pooling::placement::store_reclaimer::make_store_reclaimer(
                ssd_pooling::types::EvictionPolicy::Lru,
            ),
        ));
        for id in 1..=units {
            order.borrow_mut().touch(
                1,
                &ssd_pooling::placement::keys::order_id(&key(&format!("value-{id}"))),
            );
        }
        let tracked = ssd_pooling::tracked_g3::TrackedLocalG3::new(env.g3.clone(), order);
        let reclaimer = ssd_pooling::tracked_g3::make_disk_reclaimer(
            Some(tracked),
            vec![1],
            ssd_pooling::types::EvictionConfig {
                policy: ssd_pooling::types::EvictionPolicy::Lru,
                low_watermark: 1.0,
                high_watermark: 1.0,
            },
            None,
        );
        assert_eq!(
            reclaimer
                .reclaim(1, 2 * UNIT, std::collections::HashSet::new())
                .await,
            ssd_pooling::tracked_g3::ReclaimStatus::Reclaimed
        );
        assert!(env.g3.stats(&[1])[0].free_bytes >= 2 * UNIT);
        assert_eq!(writes.0.get(), 0, "ephemeral index wrote a snapshot");

        // The reused unit holds the new value.
        env.clear();
        let name = format!("value-{units}");
        assert!(all(
            &env.g3.load(vec![env.xfer(&name, 1, 0, 4096)]).await,
            Status::Success
        ));
        env.check(0, units, 4096);

        // A crash now recovers the empty snapshot of the clean start, also without clean_start.
        let crashed = crash_image(&config, "crash");
        let survivors = env.g3.list_keys();
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        assert!(writes.1.get() >= 1, "clean close did not persist");
        drop(env);
        let recovered = Env::open_ok(&rt, vec![crashed]).await;
        assert!(recovered.g3.list_keys().is_empty());
        assert_eq!(recovered.g3.stats(&[1])[0].allocated_bytes, 0);
        assert_eq!(
            recovered.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(recovered);

        // A clean close persists the final index with the values of reused extents.
        let mut reopened = Env::open_ok(&rt, vec![config]).await;
        assert_eq!(reopened.g3.list_keys(), survivors);
        for entry in survivors {
            let name = entry.identity.key_bytes;
            let id: usize = name.strip_prefix("value-").unwrap().parse().unwrap();
            reopened.clear();
            assert!(all(
                &reopened
                    .g3
                    .load(vec![reopened.xfer(&name, 1, 0, 4096)])
                    .await,
                Status::Success
            ));
            reopened.check(0, id, 4096);
        }
        assert_eq!(
            reopened.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    });
}

#[test]
fn ephemeral_index_requires_clean_start() {
    with_dir("ephemeral-invalid", |rt, dir| async move {
        let config = LocalG3Config {
            ephemeral_index: true,
            ..g3_config()
        };
        let g3 = LocalG3::new(rt.clone(), config);
        assert_eq!(
            g3.init(vec![cfg(&dir, 1, 1 << 20, false)]).await,
            InitStatus::InvalidArgument
        );
        g3.close(CloseMode::Discard).await;
        assert!(!dir.join("dev1.bin").exists());
    });
}

#[test]
fn mapped_region_keeps_two_device_payloads_and_retires_deleted_extent() {
    use std::io::Read;
    use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};

    use ssd_pooling::g3::region_coordinator::RegionCoordinator;
    use ssd_pooling::g3::region_layout::{
        decode_region_mappings, decode_region_protections, device_identity, RegionAssignment,
        RegionDevice, RegionLayout,
    };
    use ssd_pooling::g3::region_mapping::RegionMapping;

    with_dir("mapped-payloads", |rt, dir| async move {
        let mut disks = vec![
            cfg(&dir, 1, 16 * UNIT, false),
            cfg(&dir, 2, 16 * UNIT, false),
        ];
        let provisioned = Env::open_ok(&rt, disks.clone()).await;
        assert_eq!(
            provisioned.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(provisioned);
        let assignment = RegionAssignment {
            group: b"mapped-payloads".to_vec(),
            namespace: Vec::new(),
            compatibility_digest: [7; 32],
            devices: disks
                .iter_mut()
                .map(|disk| {
                    disk.allow_creation = false;
                    let mut file = std::fs::File::open(&disk.path).unwrap();
                    let mut header = [0; HEADER_BYTES];
                    file.read_exact(&mut header).unwrap();
                    assert_eq!(&header[..8], b"NIXLG3F2");
                    RegionDevice {
                        identity: device_identity(file.as_fd()).unwrap(),
                        incarnation: header[16..32].try_into().unwrap(),
                        capacity_bytes: disk.capacity_bytes,
                        unit_bytes: disk.unit_bytes,
                        min_object_bytes: disk.min_object_bytes,
                        max_key_bytes: disk.max_key_bytes,
                        data_units: u64::from_le_bytes(header[88..96].try_into().unwrap()),
                        snapshot_region_bytes: u64::from_le_bytes(
                            header[96..104].try_into().unwrap(),
                        ),
                        data_offset: u64::from_le_bytes(header[104..112].try_into().unwrap()),
                    }
                })
                .collect(),
        };
        let units: Vec<_> = assignment
            .devices
            .iter()
            .map(|disk| disk.data_units)
            .collect();
        let length = RegionLayout::for_data_units(&units).unwrap().region_bytes;
        let g3 = Rc::new(LocalG3::new(
            rt.clone(),
            LocalG3Config {
                require_existing_v2: true,
                ..g3_config()
            },
        ));
        assert_eq!(g3.init(disks.clone()).await, InitStatus::Success);

        // SAFETY: The null-terminated name and flags are valid for memfd creation.
        let raw = unsafe {
            libc::memfd_create(
                c"mapped-g3-test".as_ptr(),
                libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
            )
        };
        assert!(raw >= 0);
        // SAFETY: memfd_create returned a new descriptor owned by this process.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: fd remains open and the test layout length fits into off_t.
        let resized = unsafe { libc::ftruncate(fd.as_raw_fd(), length.try_into().unwrap()) };
        assert_eq!(resized, 0);
        // SAFETY: fcntl uses an integer seal mask with this command.
        let sealed = unsafe {
            libc::fcntl(
                fd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            )
        };
        assert_eq!(sealed, 0);
        let inspect = fd.try_clone().unwrap();
        let descriptor_path = format!("/proc/self/fd/{raw}");
        let original_target = std::fs::read_link(&descriptor_path).unwrap();

        // SAFETY: The test owns the fenced, empty v2 disks and exclusive access to this memfd.
        let mut mapping = unsafe { RegionMapping::map(fd, 0, length) }.unwrap();
        // SAFETY: The disk assignment was provisioned empty and memfd is newly allocated.
        unsafe { mapping.initialize_empty(&assignment) }.unwrap();
        let coordinator = RegionCoordinator::for_empty(mapping, assignment.clone()).unwrap();
        // SAFETY: The idle LocalG3 owns the same fenced disks and the coordinator owns the mapping.
        unsafe { g3.install_fresh_region(coordinator) }.unwrap();

        let buf = Buf::new(1 << 20);
        let registration = g3.register_memory(buf.addr(), buf.len as u64);
        assert_eq!(registration.status, RegistrationStatus::Success);
        let mut env = Env {
            g3,
            token: registration.token,
            buf,
        };
        let writes = Rc::new(SnapshotWrites::default());
        env.g3.set_persistence_observer(writes.clone());
        use ssd_pooling::g3::region_mapping::RegionPublicationStage;
        let stages = Rc::new(std::cell::RefCell::new(Vec::new()));
        let observed = stages.clone();
        assert!(env
            .g3
            .set_region_observer_for_test(Some(Rc::new(move |stage| observed
                .borrow_mut()
                .push(stage)))));
        env.fill(0, 17, UNIT as usize);
        env.fill(1, 31, UNIT as usize);
        assert!(all(
            &env.g3
                .store(vec![env.xfer("a", 1, 0, UNIT), env.xfer("b", 2, 1, UNIT),])
                .await,
            Status::Success
        ));
        assert_eq!(
            &*stages.borrow(),
            &[
                RegionPublicationStage::Dirty,
                RegionPublicationStage::Clean,
                RegionPublicationStage::Dirty,
                RegionPublicationStage::Clean,
                RegionPublicationStage::Dirty,
                RegionPublicationStage::Clean,
            ]
        );
        assert!(env.g3.set_region_observer_for_test(None));
        let free_before_failure = env.g3.stats(&[1])[0].free_bytes;
        env.g3.fail_next_retired_store_for_test();
        let failed = env
            .g3
            .store(vec![env.xfer("failed-retired", 1, 2, UNIT)])
            .await;
        assert_ne!(failed.items, vec![Status::Success]);
        assert!(env.g3.locate(&[key("failed-retired")])[0].is_empty());
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free_before_failure);
        let free_before_rollback = env.g3.stats(&[1])[0].free_bytes;
        let aborted = env
            .g3
            .store(vec![
                env.xfer("rolled-back", 1, 2, UNIT),
                env.xfer("b", 2, 1, UNIT + 1),
            ])
            .await;
        assert_ne!(aborted.items, vec![Status::Success, Status::Success]);
        assert!(env.g3.locate(&[key("rolled-back")])[0].is_empty());
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free_before_rollback);
        env.fill(1, 99, UNIT as usize);
        assert!(all(
            &env.g3.store(vec![env.xfer("b", 2, 1, UNIT)]).await,
            Status::Success
        ));
        assert_eq!(writes.0.get(), 0);
        env.clear();
        assert!(all(
            &env.g3
                .load(vec![env.xfer("a", 1, 0, UNIT), env.xfer("b", 2, 1, UNIT),])
                .await,
            Status::Success
        ));
        env.check(0, 17, UNIT as usize);
        env.check(1, 31, UNIT as usize);
        assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);

        let free_before = env.g3.stats(&[1])[0].free_bytes;
        let reader = env.g3.hold_reader_for_test(1, &key("a"), UNIT).unwrap();
        let g3 = env.g3.clone();
        let remove = rt.spawn_local(async move {
            g3.remove(vec![Removal {
                identity: key("a"),
                device_id: 1,
            }])
            .await
        });
        tokio::time::timeout(Duration::from_secs(3), async {
            while !env.g3.locate(&[key("a")])[0].is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(!remove.is_finished());
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free_before);
        drop(reader);
        assert!(all(&remove.await.unwrap(), Status::Success));
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free_before + UNIT);

        env.fill(2, 47, UNIT as usize);
        assert!(all(
            &env.g3.store(vec![env.xfer("c", 1, 2, UNIT)]).await,
            Status::Success
        ));
        env.clear();
        assert!(all(
            &env.g3
                .load(vec![env.xfer("c", 1, 2, UNIT), env.xfer("b", 2, 1, UNIT),])
                .await,
            Status::Success
        ));
        env.check(2, 47, UNIT as usize);
        env.check(1, 31, UNIT as usize);
        assert_eq!(
            env.g3.load(vec![env.xfer("a", 1, 0, UNIT)]).await.items,
            vec![Status::NotFound]
        );
        assert!(env.buf.slice()[..UNIT as usize]
            .iter()
            .all(|&byte| byte == 0xA5));
        env.fill(3, 59, UNIT as usize);
        let mut fill = Vec::new();
        for disk in &disks {
            let free_units = env.g3.stats(&[disk.device_id])[0].free_bytes / UNIT;
            for index in 0..free_units {
                let identity = format!("fill-{}-{index}", disk.device_id);
                fill.push(env.xfer(&identity, disk.device_id, 3, UNIT));
            }
        }
        assert!(all(&env.g3.store(fill).await, Status::Success));
        let before_full_store = env.g3.list_keys();
        assert_eq!(before_full_store.len(), units.iter().sum::<u64>() as usize);
        assert_eq!(
            env.g3.load(vec![env.xfer("a", 1, 0, UNIT)]).await.items,
            vec![Status::NotFound]
        );
        assert_eq!(
            env.g3
                .store(vec![env.xfer("over-capacity", 1, 3, UNIT)])
                .await
                .items,
            vec![Status::DiskFull]
        );
        assert_eq!(env.g3.list_keys(), before_full_store);
        env.clear();
        assert!(all(
            &env.g3
                .load(vec![env.xfer("c", 1, 2, UNIT), env.xfer("b", 2, 1, UNIT)])
                .await,
            Status::Success
        ));
        env.check(2, 47, UNIT as usize);
        env.check(1, 31, UNIT as usize);
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        assert_ne!(
            std::fs::read_link(&descriptor_path).ok().as_ref(),
            Some(&original_target)
        );
        drop(env);

        // SAFETY: LocalG3 closed and the test owns the only remaining access to the memfd.
        let mapping = unsafe { RegionMapping::map(inspect, 0, length) }.unwrap();
        assert!(mapping.clean_generation().is_some());
        let records = decode_region_mappings(mapping.bytes(), &assignment).unwrap();
        assert_eq!(records.len(), before_full_store.len());
        assert!(records.iter().any(|(ordinal, record)| *ordinal == 0
            && record.first_unit == 0
            && record.identity == key("c")));
        assert!(records
            .iter()
            .any(|(ordinal, record)| *ordinal == 1 && record.identity == key("b")));
        assert!(decode_region_protections(mapping.bytes(), &assignment)
            .unwrap()
            .is_empty());
    });
}

#[path = "g3_snapshots/recovery_crash.rs"]
mod recovery_crash;
