// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Reopen disposable mapped G3 assignments across SIGKILL boundaries.

use super::*;
use ssd_pooling::g3::live_region::LiveRegionLayout;
use ssd_pooling::g3::region_layout::{
    decode_region_mappings, device_identity, RegionAssignment, RegionDevice, RegionLayout,
};
use ssd_pooling::g3::region_mapping::{RegionMapping, RegionPublicationStage};
use std::fs::File;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::{fs::FileExt, process::ExitStatusExt};
use std::process::Command;
use std::time::Instant;

const CASES: &[&str] = &[
    "reservation",
    "payload-in-flight",
    "store-dirty",
    "store-clean",
    "delete-dirty",
    "snapshot-body",
    "commit",
    "retirement",
    "first-reuse",
    "partial-device",
    "rebuild-pressure",
    "first-seed",
];

fn disks(dir: &Path, create: bool) -> Vec<DeviceConfig> {
    (1..=2)
        .map(|id| DeviceConfig {
            allow_creation: create,
            ..cfg(dir, id, 16 * UNIT, false)
        })
        .collect()
}

fn word(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn assignment(disks: &[DeviceConfig]) -> RegionAssignment {
    let devices = disks
        .iter()
        .map(|disk| {
            let file = File::open(&disk.path).unwrap();
            let mut header = [0; HEADER_BYTES];
            file.read_exact_at(&mut header, 0).unwrap();
            assert_eq!(&header[..8], b"NIXLG3F2");
            RegionDevice {
                identity: device_identity(file.as_fd()).unwrap(),
                incarnation: header[16..32].try_into().unwrap(),
                capacity_bytes: disk.capacity_bytes,
                unit_bytes: disk.unit_bytes,
                min_object_bytes: disk.min_object_bytes,
                max_key_bytes: disk.max_key_bytes,
                data_units: word(&header, 88),
                snapshot_region_bytes: word(&header, 96),
                data_offset: word(&header, 104),
            }
        })
        .collect();
    RegionAssignment {
        group: b"recovery-crash".to_vec(),
        namespace: Vec::new(),
        compatibility_digest: [7; 32],
        devices,
    }
}

fn region_len(assignment: &RegionAssignment) -> u64 {
    let units: Vec<_> = assignment
        .devices
        .iter()
        .map(|disk| disk.data_units)
        .collect();
    RegionLayout::for_data_units(&units).unwrap().region_bytes
}

fn live_region_len(assignment: &RegionAssignment) -> u64 {
    let units: Vec<_> = assignment
        .devices
        .iter()
        .map(|device| device.data_units)
        .collect();
    LiveRegionLayout::required_bytes(&units).unwrap() as u64
}

fn fd_len(fd: &OwnedFd) -> u64 {
    File::from(fd.try_clone().unwrap())
        .metadata()
        .unwrap()
        .len()
}

fn create_region(length: u64) -> OwnedFd {
    // SAFETY: The fixed null-terminated name and flags are valid for memfd creation.
    let raw = unsafe {
        libc::memfd_create(
            c"recovery-crash".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    assert!(raw >= 0);
    // SAFETY: memfd_create returned a new descriptor owned by this process.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    // SAFETY: The fd is live and the fixture size fits into off_t.
    let resized = unsafe { libc::ftruncate(raw, length.try_into().unwrap()) };
    assert_eq!(resized, 0);
    // SAFETY: fcntl takes an integer seal mask for F_ADD_SEALS.
    let sealed = unsafe {
        libc::fcntl(
            raw,
            libc::F_ADD_SEALS,
            libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
        )
    };
    assert_eq!(sealed, 0);
    fd
}

fn child_command(dir: &Path, fd: &OwnedFd, actor: &str, case: &str) -> (Command, OwnedFd) {
    // SAFETY: F_DUPFD returns a new inheritable file descriptor for the child.
    let raw = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD, 3) };
    assert!(raw >= 0);
    // SAFETY: The returned descriptor is uniquely owned here until the child inherits it.
    let inherited = unsafe { OwnedFd::from_raw_fd(raw) };
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "recovery_crash::crash_worker", "--nocapture"])
        .env("G3_TEST_RECOVERY_ACTOR", actor)
        .env("G3_TEST_RECOVERY_DIR", dir)
        .env("G3_TEST_RECOVERY_CASE", case)
        .env("G3_TEST_RECOVERY_FD", raw.to_string());
    (command, inherited)
}

fn pause(path: &Path) -> ! {
    std::fs::write(path, b"reached").unwrap();
    loop {
        std::thread::park();
    }
}

struct PauseOnPersistence {
    path: PathBuf,
    stage: PersistenceStage,
    device: u64,
    before: bool,
}

impl PersistenceObserver for PauseOnPersistence {
    fn before(&self, id: u64, stage: PersistenceStage) -> bool {
        if self.before && id == self.device && stage == self.stage {
            pause(&self.path);
        }
        true
    }

    fn after(&self, id: u64, stage: PersistenceStage, success: bool) -> bool {
        if !self.before && id == self.device && stage == self.stage && success {
            pause(&self.path);
        }
        true
    }
}

async fn open_mapped(rt: &AgentRuntime, dir: &Path, fd: OwnedFd) -> Env {
    open_region(rt, dir, fd, false).await
}

async fn open_region(rt: &AgentRuntime, dir: &Path, fd: OwnedFd, interrupt: bool) -> Env {
    let disks = disks(dir, false);
    let assignment = assignment(&disks);
    let length = fd_len(&fd);
    let live = length == live_region_len(&assignment);
    let g3 = Rc::new(LocalG3::new(
        rt.clone(),
        LocalG3Config {
            require_existing_v2: true,
            ..g3_config()
        },
    ));
    // SAFETY: The parent transfers exclusive region access after any prior process exits.
    let mut mapping = unsafe { RegionMapping::map(fd, 0, length) }.unwrap();
    if interrupt {
        let marker = dir.join("paused");
        mapping.set_publication_observer_for_test(Some(Rc::new(move |stage| {
            if stage == RegionPublicationStage::Dirty {
                pause(&marker);
            }
        })));
    }
    // SAFETY: Only this process owns the assignment and can access the region.
    let status = unsafe {
        g3.init_with_region_for_test(disks, mapping, assignment)
            .await
    };
    assert_eq!(status, InitStatus::Success);
    assert_eq!(g3.uses_live_region_for_test(), live);
    let buf = Buf::new(1 << 20);
    let registration = g3.register_memory(buf.addr(), buf.len as u64);
    assert_eq!(registration.status, RegistrationStatus::Success);
    Env {
        g3,
        token: registration.token,
        buf,
    }
}

async fn store(env: &mut Env, name: &str, device: u64, seed: usize) {
    env.fill(0, seed, UNIT as usize);
    let result = env.g3.store(vec![env.xfer(name, device, 0, UNIT)]).await;
    assert!(all(&result, Status::Success), "{result:?}");
}

async fn erase(env: &Env) {
    let result = env
        .g3
        .remove(vec![Removal {
            identity: key("a"),
            device_id: 1,
        }])
        .await;
    assert!(all(&result, Status::Success), "{result:?}");
}

async fn checkpoint(env: &Env, device: u64) {
    assert_eq!(
        env.g3.checkpoint_for_test(device).await,
        CloseStatus::Success
    );
}

fn observe_publication(env: &Env, path: PathBuf, stage: RegionPublicationStage, nth: u32) {
    let seen = Cell::new(0);
    assert!(env
        .g3
        .set_region_observer_for_test(Some(Rc::new(move |observed| {
            if observed == stage {
                seen.set(seen.get() + 1);
                if seen.get() == nth {
                    pause(&path);
                }
            }
        }))));
}

async fn writer(rt: &AgentRuntime, dir: &Path, fd: OwnedFd, case: &str) {
    let mut env = open_mapped(rt, dir, fd).await;
    store(&mut env, "a", 1, 17).await;
    store(&mut env, "d", 2, 31).await;
    if case == "rebuild-pressure" {
        let free = env.g3.stats(&[1])[0].free_bytes / UNIT;
        for index in 0..free {
            store(&mut env, &format!("fill-{index}"), 1, index as usize + 80).await;
        }
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, 0);
    }
    checkpoint(&env, 1).await;
    checkpoint(&env, 2).await;
    let marker = dir.join("paused");
    match case {
        "reservation" | "store-dirty" | "store-clean" => {
            let (stage, ordinal) = match case {
                "reservation" => (RegionPublicationStage::Clean, 1),
                "store-dirty" => (RegionPublicationStage::Dirty, 2),
                _ => (RegionPublicationStage::Clean, 2),
            };
            observe_publication(&env, marker, stage, ordinal);
            store(&mut env, "b", 1, 47).await;
        }
        "payload-in-flight" => {
            env.g3
                .set_payload_post_observer_for_test(Some(Rc::new(move || pause(&marker))));
            store(&mut env, "b", 1, 47).await;
        }
        "delete-dirty" | "rebuild-pressure" => {
            observe_publication(&env, marker, RegionPublicationStage::Dirty, 1);
            erase(&env).await;
        }
        "first-reuse" => {
            erase(&env).await;
            observe_publication(&env, marker, RegionPublicationStage::Clean, 2);
            store(&mut env, "b", 1, 47).await;
        }
        _ => {
            store(&mut env, "b", 1, 47).await;
            if case == "partial-device" {
                store(&mut env, "e", 2, 59).await;
                checkpoint(&env, 1).await;
            }
            let stage = match case {
                "snapshot-body" => PersistenceStage::SnapshotBody,
                "commit" | "partial-device" => PersistenceStage::CommitAuthority,
                "retirement" => PersistenceStage::RetireAuthority,
                _ => panic!("unknown crash case {case}"),
            };
            let partial = case == "partial-device";
            env.g3.set_persistence_observer(Rc::new(PauseOnPersistence {
                path: marker,
                stage,
                device: if partial { 2 } else { 1 },
                before: partial,
            }));
            if matches!(case, "commit" | "retirement") {
                erase(&env).await;
            } else {
                checkpoint(&env, if partial { 2 } else { 1 }).await;
            }
        }
    }
    panic!("crash point {case} was not reached");
}

async fn verify(rt: &AgentRuntime, dir: &Path, fd: OwnedFd, case: &str) {
    let before = commit_word(&fd);
    let mut env = open_mapped(rt, dir, fd.try_clone().unwrap()).await;
    let after = commit_word(&fd);
    assert_eq!(after & 1, 0);
    let actual_source = if after == 2 { "snapshot" } else { "shared" };
    let expected_source = if before & 1 == 1 {
        "snapshot"
    } else {
        "shared"
    };
    assert_eq!(actual_source, expected_source, "{case}");
    println!(
        "case={case} actual_source={actual_source} recovered_generation={}",
        after >> 1
    );
    let empty = case == "first-seed";
    let pressure = case == "rebuild-pressure";
    let mut expected = vec![
        (
            "a".to_owned(),
            1,
            17,
            !empty && !matches!(case, "first-reuse" | "commit" | "retirement"),
        ),
        (
            "b".to_owned(),
            1,
            47,
            !empty
                && !matches!(
                    case,
                    "reservation"
                        | "payload-in-flight"
                        | "store-dirty"
                        | "delete-dirty"
                        | "rebuild-pressure"
                ),
        ),
        ("d".to_owned(), 2, 31, !empty),
        ("e".to_owned(), 2, 59, case == "partial-device"),
    ];
    if pressure {
        let units = assignment(&disks(dir, false)).devices[0].data_units;
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, 0);
        assert_eq!(env.g3.stats(&[1])[0].allocated_bytes, units * UNIT);
        for index in 0..units - 1 {
            expected.push((format!("fill-{index}"), 1, index as usize + 80, true));
        }
    }
    for (name, device, seed, present) in &expected {
        verify_key(&mut env, name, *device, *seed, *present).await;
    }
    let count = expected
        .iter()
        .filter(|(_, _, _, present)| *present)
        .count();
    assert_eq!(env.g3.list_keys().len(), count, "{case}");
    if pressure {
        erase(&env).await;
        store(&mut env, "b", 1, 47).await;
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, 0);
        verify_key(&mut env, "a", 1, 17, false).await;
        verify_key(&mut env, "b", 1, 47, true).await;
        for (name, device, seed, present) in &expected[4..] {
            verify_key(&mut env, name, *device, *seed, *present).await;
        }
    }
    let before = env.g3.stats(&[1, 2]);
    let allocated: Vec<_> = before.iter().map(|stats| stats.allocated_bytes).collect();
    println!("case={case} byte_checks={expected:?} allocated_bytes={allocated:?}");
    assert_eq!(
        env.g3.close(CloseMode::Clean).await.status,
        CloseStatus::Success
    );
    drop(env);

    let assignment = assignment(&disks(dir, false));
    let length = fd_len(&fd);
    if length == live_region_len(&assignment) {
        if case == "first-reuse" || pressure {
            let mut bytes = [0; UNIT as usize];
            let disk = File::open(dir.join("dev1.bin")).unwrap();
            disk.read_exact_at(&mut bytes, assignment.devices[0].data_offset)
                .unwrap();
            assert_eq!(&bytes[..], &pattern(47, UNIT as usize));
        }
        return;
    }
    // SAFETY: The Agent closed and no process retains write or live read access.
    let mapping = unsafe { RegionMapping::map(fd, 0, length) }.unwrap();
    let records = decode_region_mappings(mapping.bytes(), &assignment).unwrap();
    assert_eq!(records.len(), count);
    if case == "first-reuse" || pressure {
        assert!(records.iter().any(|(ordinal, record)| *ordinal == 0
            && record.identity == key("b")
            && record.first_unit == 0));
    }
}

async fn verify_key(env: &mut Env, name: &str, device: u64, seed: usize, present: bool) {
    env.clear();
    let result = env.g3.load(vec![env.xfer(name, device, 0, UNIT)]).await;
    let status = if present {
        Status::Success
    } else {
        Status::NotFound
    };
    assert_eq!(result.items, vec![status], "key {name}: {result:?}");
    if present {
        env.check(0, seed, UNIT as usize);
    } else {
        assert_eq!(&env.buf.slice()[..UNIT as usize], &[0xA5; UNIT as usize]);
    }
}

#[test]
fn crash_worker() {
    let Ok(actor) = std::env::var("G3_TEST_RECOVERY_ACTOR") else {
        return;
    };
    let dir = PathBuf::from(std::env::var_os("G3_TEST_RECOVERY_DIR").unwrap());
    let case = std::env::var("G3_TEST_RECOVERY_CASE").unwrap();
    let raw = std::env::var("G3_TEST_RECOVERY_FD")
        .unwrap()
        .parse()
        .unwrap();
    // SAFETY: The parent explicitly transfers this unique inherited test descriptor.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    run_agent(move |rt| async move {
        match actor.as_str() {
            "writer" => writer(&rt, &dir, fd, &case).await,
            "verify" => verify(&rt, &dir, fd, &case).await,
            "rebuild" => {
                open_region(&rt, &dir, fd, true).await;
                panic!("rebuild did not reach its pause");
            }
            _ => panic!("unknown test worker {actor}"),
        }
    });
}

fn read_authorities(dir: &Path) -> Vec<[(u64, u64); 2]> {
    disks(dir, false)
        .iter()
        .map(|disk| {
            let mut blocks = [0; 2 * HEADER_BYTES];
            File::open(&disk.path)
                .unwrap()
                .read_exact_at(&mut blocks, HEADER_BYTES as u64)
                .unwrap();
            [0, HEADER_BYTES].map(|offset| (word(&blocks, offset + 32), word(&blocks, offset + 40)))
        })
        .collect()
}

#[test]
fn slow_mapped_recovery_crash_matrix() {
    run_crash_matrix(false);
}

#[test]
fn slow_live_recovery_crash_matrix() {
    run_crash_matrix(true);
}

fn run_crash_matrix(live: bool) {
    for &case in CASES {
        with_dir(case, move |rt, dir| async move {
            let env = Env::open_ok(&rt, disks(&dir, true)).await;
            assert_eq!(
                env.g3.close(CloseMode::Clean).await.status,
                CloseStatus::Success
            );
            drop(env);
            let assignment = assignment(&disks(&dir, false));
            let length = if live {
                live_region_len(&assignment)
            } else {
                region_len(&assignment)
            };
            let region = create_region(length);
            let actor = if case == "first-seed" {
                "rebuild"
            } else {
                "writer"
            };
            kill_at_pause(&dir, &region, actor, case);
            if case == "rebuild-pressure" {
                for attempt in 1..=2 {
                    std::fs::remove_file(dir.join("paused")).unwrap();
                    kill_at_pause(&dir, &region, "rebuild", case);
                    println!("case={case} reconstruction_retry={attempt} killed_before_clean");
                }
            }
            let commit_word = commit_word(&region);
            let authority = read_authorities(&dir);
            let dirty = matches!(
                case,
                "store-dirty" | "delete-dirty" | "rebuild-pressure" | "first-seed"
            );
            let source = if dirty { "snapshot" } else { "shared" };
            assert_eq!(commit_word & 1 == 1, dirty, "{case}");
            println!(
                "case={case} shared_generation={} dirty={dirty} disk_sequence_generation={authority:?} expected_source={source}",
                commit_word >> 1
            );
            let (mut command, inherit) = child_command(&dir, &region, "verify", case);
            let status = command.status().unwrap();
            drop(inherit);
            assert!(status.success(), "fresh verifier failed for {case}");
        });
    }
}

fn kill_at_pause(dir: &Path, region: &OwnedFd, actor: &str, case: &str) {
    let (mut command, inherit) = child_command(dir, region, actor, case);
    let mut child = command.spawn().unwrap();
    drop(inherit);
    let stop = Instant::now() + Duration::from_secs(8);
    loop {
        if dir.join("paused").exists() {
            break;
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!("{actor} for {case} exited before its pause: {status}");
        }
        if Instant::now() >= stop {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("{actor} for {case} did not reach its pause");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    child.kill().unwrap();
    assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
}

async fn provision_mapped(rt: &AgentRuntime, dir: &Path, live: bool) -> Env {
    let provisioned = Env::open_ok(rt, disks(dir, true)).await;
    assert_eq!(
        provisioned.g3.close(CloseMode::Clean).await.status,
        CloseStatus::Success
    );
    drop(provisioned);
    let assignment = assignment(&disks(dir, false));
    let length = if live {
        live_region_len(&assignment)
    } else {
        region_len(&assignment)
    };
    open_mapped(rt, dir, create_region(length)).await
}

async fn wait_hidden(env: &Env) {
    tokio::time::timeout(Duration::from_secs(3), async {
        while !env.g3.locate(&[key("a")])[0].is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[test]
fn mapped_uncertain_publication_holds_space_through_reader_drain_and_retry() {
    check_uncertain_publication(false);
}

#[test]
fn live_uncertain_publication_holds_space_through_reader_drain_and_retry() {
    check_uncertain_publication(true);
}

fn check_uncertain_publication(live: bool) {
    with_dir("mapped-uncertain", move |rt, dir| async move {
        let mut env = provision_mapped(&rt, &dir, live).await;
        store(&mut env, "a", 1, 17).await;
        checkpoint(&env, 1).await;
        let free = env.g3.stats(&[1])[0].free_bytes;
        let reader = env.g3.hold_reader_for_test(1, &key("a"), UNIT).unwrap();
        let failure = Rc::new(FailBoundary {
            stage: PersistenceStage::CommitAuthority,
            after: true,
            fired: Cell::new(false),
        });
        env.g3.set_persistence_observer(failure.clone());
        let g3 = env.g3.clone();
        let deletion = tokio::task::spawn_local(async move {
            g3.remove(vec![Removal {
                identity: key("a"),
                device_id: 1,
            }])
            .await
        });
        wait_hidden(&env).await;
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free);
        assert!(!deletion.is_finished());
        drop(reader);
        let result = deletion.await.unwrap();
        assert_eq!(result.items, vec![Status::IoError]);
        assert!(failure.fired.get());
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free);
        let authorities = read_authorities(&dir)[0];
        assert_ne!(authorities[0].1, authorities[1].1);
        checkpoint(&env, 1).await;
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free + UNIT);
        let authorities = read_authorities(&dir)[0];
        assert_eq!(authorities[0].1, authorities[1].1);
        store(&mut env, "b", 1, 47).await;
        verify_key(&mut env, "a", 1, 17, false).await;
        verify_key(&mut env, "b", 1, 47, true).await;
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    });
}

#[test]
fn mapped_delete_overlapping_capture_stays_pending_and_unchanged_close_skips() {
    check_delete_overlapping_capture(false);
}

#[test]
fn live_delete_overlapping_capture_stays_pending_and_unchanged_close_skips() {
    check_delete_overlapping_capture(true);
}

fn check_delete_overlapping_capture(live: bool) {
    with_dir("mapped-overlap", move |rt, dir| async move {
        let mut env = provision_mapped(&rt, &dir, live).await;
        store(&mut env, "a", 1, 17).await;
        checkpoint(&env, 1).await;
        let disk = &disks(&dir, false)[0].path;
        let first_generation = selected_generation(disk);
        store(&mut env, "b", 1, 47).await;
        let (entered, resume) = env.g3.pause_checkpoint_for_test(1).unwrap();
        let g3 = env.g3.clone();
        let capture = tokio::task::spawn_local(async move { g3.checkpoint_for_test(1).await });
        tokio::time::timeout(Duration::from_secs(3), entered.notified())
            .await
            .unwrap();
        let free = env.g3.stats(&[1])[0].free_bytes;
        let g3 = env.g3.clone();
        let deletion = tokio::task::spawn_local(async move {
            g3.remove(vec![Removal {
                identity: key("a"),
                device_id: 1,
            }])
            .await
        });
        wait_hidden(&env).await;
        assert!(!deletion.is_finished());
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free);
        resume.notify_one();
        assert_eq!(capture.await.unwrap(), CloseStatus::Success);
        assert!(all(&deletion.await.unwrap(), Status::Success));
        assert_eq!(selected_generation(disk), first_generation + 2);
        assert_eq!(env.g3.stats(&[1])[0].free_bytes, free + UNIT);
        let writes = Rc::new(SnapshotWrites::default());
        env.g3.set_persistence_observer(writes.clone());
        assert_eq!(
            env.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        assert_eq!(writes.0.get(), 0);
        assert_eq!(writes.1.get(), 0);
        drop(env);
        let mut recovered = Env::open_ok(&rt, disks(&dir, false)).await;
        verify_key(&mut recovered, "a", 1, 17, false).await;
        verify_key(&mut recovered, "b", 1, 47, true).await;
        assert_eq!(
            recovered.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    });
}

fn commit_word(fd: &OwnedFd) -> u64 {
    let file = File::from(fd.try_clone().unwrap());
    let mut bytes = [0; 8];
    file.read_exact_at(&mut bytes, 16).unwrap();
    u64::from_le_bytes(bytes)
}

#[test]
fn mapped_recovery_rejects_device_order_and_incarnation_without_writes() {
    with_dir("mapped-assignment-mismatch", |rt, dir| async move {
        let provisioned = Env::open_ok(&rt, disks(&dir, true)).await;
        assert_eq!(
            provisioned.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(provisioned);
        let configs = disks(&dir, false);
        let expected = assignment(&configs);
        let length = region_len(&expected);
        let region = create_region(length);
        let mut first = open_mapped(&rt, &dir, region.try_clone().unwrap()).await;
        store(&mut first, "a", 1, 17).await;
        assert_eq!(
            first.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
        drop(first);
        let bytes: Vec<_> = configs
            .iter()
            .map(|config| std::fs::read(&config.path).unwrap())
            .collect();
        let before = commit_word(&region);
        for change_order in [true, false] {
            let mut devices = configs.clone();
            let mut descriptor = expected.clone();
            if change_order {
                devices.reverse();
            } else {
                descriptor.devices[0].incarnation[0] ^= 1;
            }
            let g3 = LocalG3::new(
                rt.clone(),
                LocalG3Config {
                    require_existing_v2: true,
                    ..g3_config()
                },
            );
            // SAFETY: The previous Agent closed, and the test owns the only mapping access.
            let mapping =
                unsafe { RegionMapping::map(region.try_clone().unwrap(), 0, length) }.unwrap();
            // SAFETY: Neither prior reader nor writer remains for the fenced fixture.
            let status = unsafe {
                g3.init_with_region_for_test(devices, mapping, descriptor)
                    .await
            };
            assert_eq!(status, InitStatus::InvalidArgument);
            assert_eq!(commit_word(&region), before);
            for (disk, expected_bytes) in configs.iter().zip(&bytes) {
                assert_eq!(&std::fs::read(&disk.path).unwrap(), expected_bytes);
            }
        }
    });
}
