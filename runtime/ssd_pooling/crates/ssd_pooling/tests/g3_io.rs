// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `LocalG3` I/O tests over NIXL POSIX (real files under `SSD_POOLING_TEST_DIR`).
//!
//! Covers the I/O behaviour of `LocalG3`: round trips (buffered and O_DIRECT), snapshot recovery, rejection of foreign or
//! damaged images, full disk, remove vs. readers, fault injection.
//!
//! Tests are serialised: several POSIX agents in one process are fragile.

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
#[cfg(feature = "otel-testing")]
use ssd_pooling::telemetry::testing::MemorySink;
#[cfg(feature = "otel-testing")]
use ssd_pooling::telemetry::Session;

static SERIAL: Mutex<()> = Mutex::new(());
const UNIT: u64 = 4096;

/// Directory of the disk files: `SSD_POOLING_TEST_DIR` (docs/testing.md) or the target directory
/// of the build, which is on a disk and not on tmpfs (O_DIRECT).
fn root() -> PathBuf {
    std::env::var_os("SSD_POOLING_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")))
        .join("ssd_pooling-rs-g3io")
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
        .recv_timeout(Duration::from_secs(120))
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
    let dir = root().join(name);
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

struct TestHeader {
    state: u32,
    snapshot_offset: u64,
    live_records: u64,
    snapshot_generation: u64,
}

fn header_of(path: &str) -> TestHeader {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).unwrap();
    let mut prefix = [0u8; 3 * HEADER_BYTES];
    file.read_exact(&mut prefix).unwrap();
    assert_eq!(&prefix[..8], b"NIXLG3F2");
    let u64_at = |offset| u64::from_le_bytes(prefix[offset..offset + 8].try_into().unwrap());
    let u32_at = |offset| u32::from_le_bytes(prefix[offset..offset + 4].try_into().unwrap());
    let slot = if u64_at(HEADER_BYTES + 32) > u64_at(2 * HEADER_BYTES + 32) {
        1
    } else {
        2
    };
    let region = u32_at(slot * HEADER_BYTES + 48) as u64;
    let snapshot_offset = 3 * HEADER_BYTES as u64 + region * u64_at(96);
    file.seek(SeekFrom::Start(snapshot_offset)).unwrap();
    let mut snapshot = [0u8; HEADER_BYTES];
    file.read_exact(&mut snapshot).unwrap();
    TestHeader {
        state: u32_at(32),
        snapshot_offset,
        live_records: u64::from_le_bytes(snapshot[48..56].try_into().unwrap()),
        snapshot_generation: u64::from_le_bytes(snapshot[32..40].try_into().unwrap()),
    }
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

    /// Open with `clean_start`.
    async fn open_clean(rt: &AgentRuntime, cfgs: Vec<DeviceConfig>) -> Self {
        let config = LocalG3Config {
            clean_start: true,
            ..g3_config()
        };
        let g3 = Rc::new(LocalG3::new(rt.clone(), config));
        assert_eq!(g3.init(cfgs).await, InitStatus::Success);
        let buf = Buf::new(1 << 20);
        let r = g3.register_memory(buf.addr(), buf.len as u64);
        assert_eq!(r.status, RegistrationStatus::Success);
        Self {
            g3,
            token: r.token,
            buf,
        }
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

fn keys_of(e: &Env) -> Vec<Key> {
    e.g3.list_keys().into_iter().map(|k| k.identity).collect()
}

fn all(r: &BatchResult, s: Status) -> bool {
    r.status == Status::Success && r.items.iter().all(|&i| i == s)
}

const SIZES: [usize; 6] = [1, 4096, 5000, 8192, 100, 4097];

#[test]
fn store_load_roundtrip_buffered_and_direct() {
    for direct in [false, true] {
        with_dir(&format!("roundtrip_{direct}"), move |rt, dir| async move {
            let mut e = Env::open_ok(&rt, vec![cfg(&dir, 7, 4 << 20, direct)]).await;
            for (i, &n) in SIZES.iter().enumerate() {
                e.fill(i, i, n);
            }
            let st: Vec<_> = SIZES
                .iter()
                .enumerate()
                .map(|(i, &n)| e.xfer(&format!("k{i}"), 7, i, n as u64))
                .collect();
            let r = e.g3.store(st).await;
            assert!(all(&r, Status::Success), "{r:?}");
            // Same key + length again: SUCCESS without I/O; different length: error.
            let again = e.g3.store(vec![e.xfer("k0", 7, 0, 1)]).await;
            assert!(all(&again, Status::Success));
            let bad = e.g3.store(vec![e.xfer("k0", 7, 0, 2)]).await;
            assert_eq!(bad.items, vec![Status::InvalidArgument]);

            let keys: Vec<Key> = (0..SIZES.len()).map(|i| key(&format!("k{i}"))).collect();
            assert!(e.g3.locate(&keys).iter().all(|d| d == &[7]));
            assert_eq!(e.g3.locate(&[key("nope")]), vec![Vec::<u64>::new()]);
            assert_eq!(e.g3.list_keys().len(), SIZES.len());
            let stats = e.g3.stats(&[7, 99]);
            assert_eq!(stats[0].status, Status::Success);
            assert_eq!(stats[0].live_records, SIZES.len() as u64);
            // 1,1,2,2,1,2 units.
            assert_eq!(stats[0].allocated_bytes, 9 * UNIT);
            assert_eq!(stats[1].status, Status::NotFound);

            e.clear();
            let lt: Vec<_> = SIZES
                .iter()
                .enumerate()
                .map(|(i, &n)| e.xfer(&format!("k{i}"), 7, i, n as u64))
                .collect();
            let r = e.g3.load(lt).await;
            assert!(all(&r, Status::Success), "{r:?}");
            for (i, &n) in SIZES.iter().enumerate() {
                e.check(i, i, n);
                if !direct {
                    // Buffered I/O transfers exactly the value.
                    assert_eq!(e.buf.slice()[i * 32768 + n], 0xA5);
                }
            }
            // Wrong length / missing key / duplicate / unknown token.
            let r = e.g3.load(vec![e.xfer("k1", 7, 0, 4095)]).await;
            assert_eq!(r.items, vec![Status::InvalidArgument]);
            assert_eq!(r.status, Status::InvalidArgument);
            let r =
                e.g3.load(vec![e.xfer("k1", 7, 0, 4096), e.xfer("zz", 7, 1, 10)])
                    .await;
            assert_eq!(r.items, vec![Status::Cancelled, Status::NotFound]);
            // A missing key among loadable ones fails the batch, not just its own item.
            assert_eq!(r.status, Status::NotFound);
            let r = e.g3.load(vec![e.xfer("k1", 8, 0, 4096)]).await;
            assert_eq!(r.items, vec![Status::NotFound]);
            let r =
                e.g3.load(vec![e.xfer("k1", 7, 0, 4096), e.xfer("k1", 7, 1, 4096)])
                    .await;
            assert_eq!((r.status, r.items.len()), (Status::InvalidArgument, 0));
            let mut t = e.xfer("k1", 7, 0, 4096);
            t.registration = RegistrationToken { id: 999 };
            assert_eq!(e.g3.load(vec![t]).await.status, Status::InvalidArgument);
            let r = e.g3.close(CloseMode::Clean).await;
            assert_eq!(r.status, CloseStatus::Success);
            assert!(r.resources_retired);
        });
    }
}

#[test]
fn direct_io_rejects_unaligned_and_pads() {
    with_dir("direct", |rt, dir| async move {
        let mut e = Env::open_ok(&rt, vec![cfg(&dir, 1, 2 << 20, true)]).await;
        e.fill(0, 3, 5000);
        let mut t = e.xfer("a", 1, 0, 5000);
        t.address += 8;
        let r = e.g3.store(vec![t]).await;
        assert_eq!(r.items, vec![Status::InvalidArgument]);
        let r = e.g3.store(vec![e.xfer("a", 1, 0, 5000)]).await;
        assert!(all(&r, Status::Success));
        // Direct loads overwrite the padding up to the next 4096 boundary.
        e.clear();
        let r = e.g3.load(vec![e.xfer("a", 1, 0, 5000)]).await;
        assert!(all(&r, Status::Success));
        e.check(0, 3, 5000);
        assert_ne!(e.buf.slice()[5000], 0xA5);
        assert_eq!(e.buf.slice()[8192], 0xA5);
        e.g3.close(CloseMode::Discard).await;
    });
}

#[test]
fn clean_close_recovers_and_discard_resets() {
    with_dir("recover", |rt, dir| async move {
        let c = cfg(&dir, 5, 4 << 20, true);
        let path = c.path.clone();
        let mut e = Env::open_ok(&rt, vec![c.clone()]).await;
        let uuid1 = e.g3.identities(&[5])[0].uuid.clone();
        assert_eq!(uuid1.len(), 36);
        for (i, &n) in SIZES.iter().enumerate() {
            e.fill(i, i, n);
        }
        let st: Vec<_> = SIZES
            .iter()
            .enumerate()
            .map(|(i, &n)| e.xfer(&format!("k{i}"), 5, i, n as u64))
            .collect();
        assert!(all(&e.g3.store(st).await, Status::Success));
        // Active media remains recoverable while the device is open.
        assert_eq!(header_of(&path).state, 2);
        assert!(e.g3.close(CloseMode::Clean).await.resources_retired);
        let h = header_of(&path);
        assert_eq!(h.state, 2);
        assert_eq!(h.live_records, SIZES.len() as u64);
        assert_eq!(h.snapshot_generation, 2);
        drop(e);

        // Reopen on a fresh agent runtime state: same UUID, same keys, same data, same
        // free space accounting.
        let mut e = Env::open_ok(&rt, vec![c.clone()]).await;
        assert_eq!(e.g3.identities(&[5])[0].uuid, uuid1);
        assert_eq!(header_of(&path).state, 2);
        assert_eq!(e.g3.list_keys().len(), SIZES.len());
        assert_eq!(e.g3.stats(&[5])[0].allocated_bytes, 9 * UNIT);
        e.clear();
        let lt: Vec<_> = SIZES
            .iter()
            .enumerate()
            .map(|(i, &n)| e.xfer(&format!("k{i}"), 5, i, n as u64))
            .collect();
        assert!(all(&e.g3.load(lt).await, Status::Success));
        for (i, &n) in SIZES.iter().enumerate() {
            e.check(i, i, n);
        }
        // New stores reuse space after the recovered extents (no overlap).
        e.fill(6, 6, 4096);
        assert!(all(
            &e.g3.store(vec![e.xfer("new", 5, 6, 4096)]).await,
            Status::Success
        ));
        e.clear();
        assert!(all(
            &e.g3.load(vec![e.xfer("k3", 5, 0, 8192)]).await,
            Status::Success
        ));
        e.check(0, 3, 8192);
        // DISCARD writes RESET: the next open resets (new UUID, no keys).
        assert!(e.g3.close(CloseMode::Discard).await.resources_retired);
        assert_eq!(header_of(&path).state, 1);
        drop(e);
        let e = Env::open_ok(&rt, vec![c]).await;
        assert!(e.g3.list_keys().is_empty());
        assert_ne!(e.g3.identities(&[5])[0].uuid, uuid1);
        let r = e.g3.close(CloseMode::Clean).await;
        assert_eq!(r.status, CloseStatus::Success);
        // A completed close returns its cached result and refuses new work.
        assert_eq!(e.g3.close(CloseMode::Clean).await, r);
        assert_eq!(e.g3.load(vec![]).await.status, Status::Busy);
        assert_eq!(
            e.g3.register_memory(e.buf.addr(), 4096).status,
            RegistrationStatus::Busy
        );
        assert_eq!(e.g3.stats(&[5])[0].status, Status::NotFound);
    });
}

#[test]
fn clean_start_drops_keys_and_stale_checkpoints() {
    with_dir("clean_start", |rt, dir| async move {
        let c = cfg(&dir, 5, 4 << 20, true);
        let other = dir.join("unrelated.bin");
        std::fs::write(&other, b"keep me").unwrap();

        // Old key on disk, checkpointed by a clean close.
        let mut e = Env::open_ok(&rt, vec![c.clone()]).await;
        let uuid1 = e.g3.identities(&[5])[0].uuid.clone();
        e.fill(0, 1, 4096);
        assert!(all(
            &e.g3.store(vec![e.xfer("old", 5, 0, 4096)]).await,
            Status::Success
        ));
        assert!(e.g3.close(CloseMode::Clean).await.resources_retired);
        drop(e);

        // Default open recovers the key.
        let e = Env::open_ok(&rt, vec![c.clone()]).await;
        assert_eq!(keys_of(&e), vec![key("old")]);
        assert_eq!(e.g3.identities(&[5])[0].uuid, uuid1);
        assert!(e.g3.close(CloseMode::Clean).await.resources_retired);
        drop(e);

        // Clean start: empty keyspace, full free space, new incarnation.
        let mut e = Env::open_clean(&rt, vec![c.clone()]).await;
        assert!(e.g3.list_keys().is_empty());
        assert_eq!(e.g3.stats(&[5])[0].allocated_bytes, 0);
        assert_eq!(e.g3.stats(&[5])[0].live_records, 0);
        assert_ne!(e.g3.identities(&[5])[0].uuid, uuid1);
        assert_eq!(e.g3.locate(&[key("old")]), vec![Vec::<u64>::new()]);
        e.fill(1, 2, 4096);
        assert!(all(
            &e.g3.store(vec![e.xfer("new", 5, 1, 4096)]).await,
            Status::Success
        ));
        assert!(e.g3.close(CloseMode::Clean).await.resources_retired);
        drop(e);

        // Restart without clean_start: only the fresh key; the old key stays gone.
        let e = Env::open_ok(&rt, vec![c.clone()]).await;
        assert_eq!(keys_of(&e), vec![key("new")]);
        assert!(e.g3.close(CloseMode::Clean).await.resources_retired);
        drop(e);

        // Files that are not disk files are untouched.
        assert_eq!(std::fs::read(&other).unwrap(), b"keep me");
    });
}

#[test]
fn many_records_span_metadata_pages() {
    with_dir("many", |rt, dir| async move {
        let c = cfg(&dir, 2, 64 << 20, false);
        let mut e = Env::open_ok(&rt, vec![c.clone()]).await;
        let n = 1500;
        e.fill(0, 9, 4096);
        // 8 values per batch (one 32 KiB slot each is unnecessary: one buffer, distinct
        // keys, store sequentially).
        for chunk in (0..n).collect::<Vec<_>>().chunks(1) {
            let t: Vec<_> = chunk
                .iter()
                .map(|i| e.xfer(&format!("key-{i:05}"), 2, 0, 4096))
                .collect();
            assert!(all(&e.g3.store(t).await, Status::Success));
        }
        assert!(e.g3.close(CloseMode::Clean).await.resources_retired);
        let h = header_of(&c.path);
        assert_eq!(h.live_records, n as u64);
        drop(e);
        let e = Env::open_ok(&rt, vec![c]).await;
        assert_eq!(e.g3.list_keys().len(), n);
        // List order is bytewise key order.
        let keys = e.g3.list_keys();
        assert!(keys.windows(2).all(|w| w[0].identity < w[1].identity));
        e.g3.close(CloseMode::Clean).await;
    });
}

#[test]
fn full_disk_rolls_back_batch() {
    with_dir("full", |rt, dir| async move {
        let c = cfg(&dir, 3, 256 * 1024, false);
        let mut e = Env::open_ok(&rt, vec![c]).await;
        let total = e.g3.stats(&[3])[0].data_bytes;
        let per = 16384u64;
        let fits = (total / per) as usize;
        assert!((2..32).contains(&fits));
        e.fill(0, 1, 16384);
        // fits+1 objects: the last one cannot be allocated, nothing is committed.
        let t: Vec<_> = (0..=fits)
            .map(|i| e.xfer(&format!("f{i}"), 3, 0, per))
            .collect();
        // Distinct keys share one buffer slot; the buffer content is irrelevant here.
        let r = e.g3.store(t).await;
        assert_eq!(r.status, Status::Success);
        assert_eq!(r.items[fits], Status::DiskFull);
        assert!(r.items[..fits].iter().all(|&s| s == Status::Cancelled));
        let s = e.g3.stats(&[3])[0].clone();
        assert_eq!(
            (s.allocated_bytes, s.reserved_bytes, s.live_records),
            (0, 0, 0)
        );
        assert_eq!(s.free_bytes, total);
        // Exactly `fits` objects succeed, then the disk is full.
        let t: Vec<_> = (0..fits)
            .map(|i| e.xfer(&format!("f{i}"), 3, 0, per))
            .collect();
        assert!(all(&e.g3.store(t).await, Status::Success));
        let r = e.g3.store(vec![e.xfer("extra", 3, 0, per)]).await;
        assert_eq!(r.items, vec![Status::DiskFull]);
        // Removing one object frees its space for the next store.
        let r =
            e.g3.remove(vec![Removal {
                identity: key("f0"),
                device_id: 3,
            }])
            .await;
        assert_eq!(r.items, vec![Status::Success]);
        assert!(all(
            &e.g3.store(vec![e.xfer("extra", 3, 0, per)]).await,
            Status::Success
        ));
        e.g3.close(CloseMode::Clean).await;
    });
}

/// A dropped load future must not release the read lease while the posted transfer still
/// fills the caller buffer (review H2): `remove` waits for the transfer, data is complete.
#[test]
fn dropped_load_future_keeps_lease_until_transfer_ends() {
    with_dir("drop_load", |rt, dir| async move {
        let mut e = Env::open_ok(&rt, vec![cfg(&dir, 4, 4 << 20, false)]).await;
        e.fill(0, 7, 16384);
        assert!(all(
            &e.g3.store(vec![e.xfer("victim", 4, 0, 16384)]).await,
            Status::Success
        ));
        let g3 = e.g3.clone();
        let t = e.xfer("victim", 4, 1, 16384);
        let load = rt.spawn_local(async move { g3.load(vec![t]).await });
        tokio::task::yield_now().await; // leases taken, transfer posted
        load.abort(); // drops the awaiting future mid-transfer
        let r =
            e.g3.remove(vec![Removal {
                identity: key("victim"),
                device_id: 4,
            }])
            .await;
        assert_eq!(r.items, vec![Status::Success]);
        e.check(1, 7, 16384);
        assert_eq!(e.g3.stats(&[4])[0].allocated_bytes, 0);
        e.g3.close(CloseMode::Clean).await;
    });
}

#[test]
fn remove_waits_for_readers_and_hides_key() {
    with_dir("remove", |rt, dir| async move {
        let mut e = Env::open_ok(&rt, vec![cfg(&dir, 4, 4 << 20, false)]).await;
        e.fill(0, 5, 16384);
        assert!(all(
            &e.g3.store(vec![e.xfer("victim", 4, 0, 16384)]).await,
            Status::Success
        ));
        let g3 = e.g3.clone();
        let t = e.xfer("victim", 4, 1, 16384);
        let done = Rc::new(std::cell::Cell::new(false));
        let d2 = done.clone();
        let load = rt.spawn_local(async move {
            let r = g3.load(vec![t]).await;
            d2.set(true);
            r
        });
        tokio::task::yield_now().await; // the load takes its read lease and posts
        let r =
            e.g3.remove(vec![Removal {
                identity: key("victim"),
                device_id: 4,
            }])
            .await;
        assert_eq!(r.items, vec![Status::Success]);
        assert!(done.get(), "remove must wait for the active reader");
        assert!(all(&load.await.unwrap(), Status::Success));
        e.check(1, 5, 16384);
        assert_eq!(e.g3.locate(&[key("victim")]), vec![Vec::<u64>::new()]);
        let r =
            e.g3.remove(vec![Removal {
                identity: key("victim"),
                device_id: 4,
            }])
            .await;
        assert_eq!(r.items, vec![Status::NotFound]);
        let r =
            e.g3.remove(vec![Removal {
                identity: key("a"),
                device_id: 9,
            }])
            .await;
        assert_eq!(r.items, vec![Status::NotFound]);
        let r =
            e.g3.remove(vec![
                Removal {
                    identity: key("a"),
                    device_id: 4,
                },
                Removal {
                    identity: key("a"),
                    device_id: 4,
                },
            ])
            .await;
        assert_eq!(r.status, Status::InvalidArgument);
        assert_eq!(e.g3.stats(&[4])[0].allocated_bytes, 0);
        e.g3.close(CloseMode::Clean).await;
    });
}

#[test]
fn multiple_devices_and_registration_rules() {
    with_dir("multi", |rt, dir| async move {
        let cfgs = vec![cfg(&dir, 1, 2 << 20, false), cfg(&dir, 2, 2 << 20, true)];
        let mut e = Env::open_ok(&rt, cfgs.clone()).await;
        e.fill(0, 1, 4096);
        assert!(all(
            &e.g3
                .store(vec![e.xfer("x", 1, 0, 4096), e.xfer("y", 2, 1, 4096)])
                .await,
            Status::Success
        ));
        assert!(all(
            &e.g3.store(vec![e.xfer("y", 1, 0, 4096)]).await,
            Status::Success
        ));
        assert_eq!(
            e.g3.locate(&[key("x"), key("y")]),
            vec![vec![1], vec![1, 2]]
        );
        let ids: Vec<_> =
            e.g3.list_keys()
                .iter()
                .map(|k| (k.identity.key_bytes.clone(), k.device_id))
                .collect();
        assert_eq!(ids, vec![("x".into(), 1), ("y".into(), 1), ("y".into(), 2)]);
        assert_ne!(e.g3.identities(&[1])[0].uuid, e.g3.identities(&[2])[0].uuid);
        // Overlapping / invalid / unknown registrations.
        let a = e.buf.addr();
        assert_eq!(
            e.g3.register_memory(a + 10, 10).status,
            RegistrationStatus::InvalidArgument
        );
        assert_eq!(
            e.g3.register_memory(0, 10).status,
            RegistrationStatus::InvalidArgument
        );
        assert_eq!(
            e.g3.register_memory(a, 0).status,
            RegistrationStatus::InvalidArgument
        );
        assert_eq!(
            e.g3.deregister_memory(RegistrationToken { id: 77 }),
            Status::InvalidArgument
        );
        assert_eq!(e.g3.deregister_memory(e.token), Status::Success);
        assert_eq!(
            e.g3.load(vec![e.xfer("x", 1, 0, 4096)]).await.status,
            Status::InvalidArgument
        );
        let r = e.g3.register_memory(a, 1 << 20);
        assert_eq!(r.status, RegistrationStatus::Success);
        assert_ne!(r.token, e.token, "tokens are never reused");
        e.g3.close(CloseMode::Clean).await;
    });
}

#[test]
fn init_rejects_foreign_or_changed_images() {
    with_dir("reject", |rt, dir| async move {
        let c = cfg(&dir, 1, 2 << 20, false);
        // Missing file without allow_creation: IO error.
        let mut nc = c.clone();
        nc.allow_creation = false;
        let (e, st) = Env::open(&rt, vec![nc.clone()]).await;
        assert_eq!(st, InitStatus::IoError);
        assert_eq!(
            e.g3.close(CloseMode::Discard).await.status,
            CloseStatus::Success
        );
        drop(e);
        // Invalid configs.
        for bad in [
            DeviceConfig {
                path: String::new(),
                ..c.clone()
            },
            DeviceConfig {
                unit_bytes: 100,
                ..c.clone()
            },
            DeviceConfig {
                max_key_bytes: 0,
                ..c.clone()
            },
        ] {
            let g3 = LocalG3::new(rt.clone(), g3_config());
            assert_eq!(g3.init(vec![bad]).await, InitStatus::InvalidArgument);
        }
        let g3 = LocalG3::new(rt.clone(), g3_config());
        assert_eq!(
            g3.init(vec![c.clone(), c.clone()]).await,
            InitStatus::InvalidArgument
        );
        let g3 = LocalG3::new(
            rt.clone(),
            LocalG3Config {
                native_kernel_queue: 10,
                ..g3_config()
            },
        );
        assert_eq!(g3.init(vec![c.clone()]).await, InitStatus::InvalidArgument);

        // Create a valid CLEAN image, then try incompatible reopen configs.
        let e = Env::open_ok(&rt, vec![c.clone()]).await;
        e.g3.close(CloseMode::Clean).await;
        drop(e);
        for bad in [
            DeviceConfig {
                min_object_bytes: 2,
                ..c.clone()
            },
            DeviceConfig {
                max_key_bytes: 128,
                ..c.clone()
            },
            DeviceConfig {
                capacity_bytes: 4 << 20,
                ..c.clone()
            },
        ] {
            let (e, st) = Env::open(&rt, vec![bad]).await;
            assert_eq!(st, InitStatus::InvalidArgument);
            e.g3.close(CloseMode::Discard).await;
        }
        // The rejected opens must not have touched the image.
        assert_eq!(header_of(&c.path).state, 2);
        // Corrupt a header byte: CRC failure.
        let mut bytes = std::fs::read(&c.path).unwrap();
        bytes[100] ^= 1;
        std::fs::write(&c.path, &bytes).unwrap();
        let (e, st) = Env::open(&rt, vec![c.clone()]).await;
        assert_eq!(st, InitStatus::InvalidArgument);
        e.g3.close(CloseMode::Discard).await;
        drop(e);
        // Same device file twice (hard link) and a failed init can be retried.
        let g3 = LocalG3::new(rt.clone(), g3_config());
        assert_eq!(g3.init(vec![c.clone()]).await, InitStatus::InvalidArgument);
        assert_eq!(g3.lifecycle(), ssd_pooling::g3::types::Lifecycle::Failed);
        std::fs::remove_file(&c.path).unwrap();
        assert_eq!(g3.init(vec![c.clone()]).await, InitStatus::Success);
        assert_eq!(g3.init(vec![c.clone()]).await, InitStatus::Busy);
        g3.close(CloseMode::Clean).await;
    });
}

#[test]
fn corrupt_record_region_rejected() {
    with_dir("badrecords", |rt, dir| async move {
        let c = cfg(&dir, 1, 2 << 20, false);
        let mut e = Env::open_ok(&rt, vec![c.clone()]).await;
        e.fill(0, 1, 4096);
        assert!(all(
            &e.g3.store(vec![e.xfer("a", 1, 0, 4096)]).await,
            Status::Success
        ));
        e.g3.close(CloseMode::Clean).await;
        drop(e);
        let mut bytes = std::fs::read(&c.path).unwrap();
        let offset = header_of(&c.path).snapshot_offset as usize;
        bytes[offset + HEADER_BYTES] ^= 0x20; // authoritative encoded body CRC
        std::fs::write(&c.path, &bytes).unwrap();
        let (e, st) = Env::open(&rt, vec![c]).await;
        assert_eq!(st, InitStatus::InvalidArgument);
        e.g3.close(CloseMode::Discard).await;
    });
}

struct Fail(PersistenceStage);

impl PersistenceObserver for Fail {
    fn before(&self, _d: u64, s: PersistenceStage) -> bool {
        s != self.0
    }
    fn after(&self, _d: u64, _s: PersistenceStage, _ok: bool) -> bool {
        true
    }
}

#[test]
fn persistence_fault_injection_retries_safely() {
    with_dir("faults", |rt, dir| async move {
        let c = cfg(&dir, 1, 2 << 20, false);
        for stage in [
            PersistenceStage::SnapshotBody,
            PersistenceStage::CommitAuthority,
            PersistenceStage::RetireAuthority,
        ] {
            let mut e = Env::open_ok(&rt, vec![c.clone()]).await;
            e.fill(0, 1, 4096);
            e.g3.store(vec![e.xfer("a", 1, 0, 4096)]).await;
            e.g3.set_persistence_observer(Rc::new(Fail(stage)));
            let r = e.g3.close(CloseMode::Clean).await;
            assert_eq!(r.status, CloseStatus::IoError, "{stage:?}");
            assert!(!r.resources_retired);
            assert_eq!(header_of(&c.path).state, 2);
            // Retry without the fault: the close completes and the data is persisted.
            e.g3.set_persistence_observer(Rc::new(Fail(PersistenceStage::FileRetire)));
            let r = e.g3.close(CloseMode::Clean).await;
            assert_eq!(r.status, CloseStatus::IoError, "file retire fault");
            assert!(!r.resources_retired);
            e.g3.set_persistence_observer(Rc::new(NoFail));
            let r = e.g3.close(CloseMode::Clean).await;
            assert_eq!(r.status, CloseStatus::Success, "{r:?}");
            assert!(r.resources_retired);
            assert_eq!(header_of(&c.path).state, 2);
            drop(e);
            let e = Env::open_ok(&rt, vec![c.clone()]).await;
            assert_eq!(e.g3.list_keys().len(), 1, "{stage:?}");
            e.g3.close(CloseMode::Discard).await;
        }
    });
}

struct NoFail;

impl PersistenceObserver for NoFail {
    fn before(&self, _d: u64, _s: PersistenceStage) -> bool {
        true
    }
    fn after(&self, _d: u64, _s: PersistenceStage, _ok: bool) -> bool {
        true
    }
}

/// Concurrent store/load/drop/close with N payload lanes.
#[test]
fn execute_lanes_concurrent_store_load_close() {
    for (lanes, direct) in [(2usize, true), (3, false), (4, true)] {
        with_dir(&format!("lanes_{lanes}"), move |rt, dir| async move {
            let g3 = Rc::new(LocalG3::new(
                rt.clone(),
                LocalG3Config {
                    execute_threads: lanes,
                    ..g3_config()
                },
            ));
            let st = g3
                .init(vec![
                    cfg(&dir, 1, 4 << 20, direct),
                    cfg(&dir, 2, 4 << 20, direct),
                ])
                .await;
            assert_eq!(st, InitStatus::Success);
            assert_eq!(g3.lane_count(), lanes);
            let mut buf = Buf::new(1 << 20);
            let reg = g3.register_memory(buf.addr(), buf.len as u64);
            assert_eq!(reg.status, RegistrationStatus::Success);
            let tasks = 12usize;
            for i in 0..tasks {
                let v = pattern(i, 12000);
                buf.slice_mut()[i * 32768..i * 32768 + 12000].copy_from_slice(&v);
            }
            let base = buf.addr();
            let xfer = move |k: String, dev: u64, slot: usize| Transfer {
                identity: key(&k),
                device_id: dev,
                registration: reg.token,
                address: base + slot * 32768,
                logical_bytes: 12000,
                ..Default::default()
            };
            let mut hs = Vec::new();
            for i in 0..tasks {
                let g = g3.clone();
                let x = xfer;
                hs.push(rt.spawn_local(async move {
                    let dev = 1 + (i as u64 % 2);
                    let k = format!("key{i}");
                    let r = g.store(vec![x(k.clone(), dev, i)]).await;
                    assert!(all(&r, Status::Success), "{r:?}");
                    let r = g.load(vec![x(k, dev, 16 + i)]).await;
                    assert!(all(&r, Status::Success), "{r:?}");
                }));
            }
            for h in hs {
                h.await.unwrap();
            }
            for i in 0..tasks {
                assert_eq!(
                    &buf.slice()[(16 + i) * 32768..(16 + i) * 32768 + 12000],
                    &pattern(i, 12000)[..]
                );
            }
            // Dropping a load mid-transfer keeps the lease until the lane finished.
            let g = g3.clone();
            let t = xfer("key0".into(), 1, 30);
            let load = rt.spawn_local(async move { g.load(vec![t]).await });
            tokio::task::yield_now().await;
            load.abort();
            let r = g3
                .remove(vec![Removal {
                    identity: key("key0"),
                    device_id: 1,
                }])
                .await;
            assert_eq!(r.items, vec![Status::Success]);
            assert_eq!(
                &buf.slice()[30 * 32768..30 * 32768 + 12000],
                &pattern(0, 12000)[..]
            );
            assert_eq!(g3.deregister_memory(reg.token), Status::Success);
            let r = g3.close(CloseMode::Clean).await;
            assert_eq!(r.status, CloseStatus::Success);
            assert!(r.resources_retired);
            assert_eq!(g3.lane_count(), 0);
        });
    }
}

#[cfg(feature = "otel-testing")]
async fn check_worker_request_metrics(rt: AgentRuntime, dir: PathBuf, workers: usize) {
    let sink = MemorySink::new();
    let _session = Session::new();
    let g3 = Rc::new(LocalG3::new(
        rt,
        LocalG3Config {
            execute_threads: workers,
            telemetry_agent: "g3-worker-metrics".into(),
            ..g3_config()
        },
    ));
    assert_eq!(
        g3.init(vec![cfg(&dir, 1, 4 << 20, false)]).await,
        InitStatus::Success
    );
    let buf = Buf::new(1 << 20);
    let registration = g3.register_memory(buf.addr(), buf.len as u64);
    assert_eq!(registration.status, RegistrationStatus::Success);
    let mut env = Env {
        g3,
        token: registration.token,
        buf,
    };
    // Two complete scheduling rounds for each operation, without requiring sampled spans.
    let objects = 2 * workers;
    for i in 0..objects {
        env.fill(i, i, UNIT as usize);
        let result = env
            .g3
            .store(vec![env.xfer(&format!("key{i}"), 1, i, UNIT)])
            .await;
        assert!(all(&result, Status::Success), "{result:?}");
    }
    for i in 0..objects {
        let result = env
            .g3
            .load(vec![env.xfer(&format!("key{i}"), 1, objects + i, UNIT)])
            .await;
        assert!(all(&result, Status::Success), "{result:?}");
        env.check(objects + i, i, UNIT as usize);
    }
    let closed = env.g3.close(CloseMode::Clean).await;
    assert_eq!(closed.status, CloseStatus::Success);
    assert!(closed.resources_retired);

    // Histogram counts report finished request observations, including the worker label.
    let completed = sink.metric("nixl.ssd_pooling.nixl.request.duration");
    for worker in 0..workers {
        let label = format!("g3-lane-{worker}");
        for op in ["READ", "WRITE"] {
            let count: u64 = completed
                .iter()
                .filter(|point| {
                    point
                        .attributes
                        .get("nixl.ssd_pooling.agent")
                        .map(String::as_str)
                        == Some("g3-worker-metrics")
                        && point.attributes.get("backend").map(String::as_str) == Some("POSIX")
                        && point.attributes.get("nixl_agent") == Some(&label)
                        && point.attributes.get("op").map(String::as_str) == Some(op)
                })
                .map(|point| point.count)
                .sum();
            assert_eq!(count, 2, "{label}: expected two completed {op} requests");
        }
    }
}

#[cfg(feature = "otel-testing")]
#[test]
fn execute_lanes_report_requests_per_worker() {
    for workers in [2, 3, 4] {
        with_dir(&format!("lane_metrics_{workers}"), move |rt, dir| {
            check_worker_request_metrics(rt, dir, workers)
        });
    }
}

// A batch larger than the former SsdPooling descriptor setting must be one NIXL request.
#[cfg(feature = "otel-testing")]
async fn check_large_batch_request(rt: AgentRuntime, dir: PathBuf, workers: usize) {
    const COUNT: usize = 4097;
    let sink = MemorySink::new();
    let _session = Session::new();
    let g3 = Rc::new(LocalG3::new(
        rt,
        LocalG3Config {
            telemetry_agent: format!("g3-large-batch-{workers}"),
            execute_threads: workers,
            ..g3_config()
        },
    ));
    assert_eq!(
        g3.init(vec![cfg(&dir, 1, 32 << 20, false)]).await,
        InitStatus::Success
    );
    let mut buf = Buf::new(COUNT);
    for (i, byte) in buf.slice_mut().iter_mut().enumerate() {
        *byte = (i % 251) as u8;
    }
    let registration = g3.register_memory(buf.addr(), buf.len as u64);
    assert_eq!(registration.status, RegistrationStatus::Success);
    let transfers: Vec<_> = (0..COUNT)
        .map(|i| Transfer {
            identity: key(&format!("key-{i}")),
            device_id: 1,
            registration: registration.token,
            address: buf.addr() + i,
            logical_bytes: 1,
            ..Default::default()
        })
        .collect();
    let result = g3.store(transfers.clone()).await;
    assert!(all(&result, Status::Success), "{result:?}");
    buf.slice_mut().fill(0);
    let result = g3.load(transfers).await;
    assert!(all(&result, Status::Success), "{result:?}");
    for (i, byte) in buf.slice().iter().enumerate() {
        assert_eq!(*byte, (i % 251) as u8);
    }
    assert_eq!(g3.deregister_memory(registration.token), Status::Success);
    assert_eq!(
        g3.close(CloseMode::Clean).await.status,
        CloseStatus::Success
    );

    let completed = sink.metric("nixl.ssd_pooling.nixl.request.duration");
    let agent = format!("g3-large-batch-{workers}");
    for op in ["READ", "WRITE"] {
        let count: u64 = completed
            .iter()
            .filter(|point| {
                point
                    .attributes
                    .get("nixl.ssd_pooling.agent")
                    .map(String::as_str)
                    == Some(agent.as_str())
                    && point.attributes.get("backend").map(String::as_str) == Some("POSIX")
                    && point.attributes.get("op").map(String::as_str) == Some(op)
            })
            .map(|point| point.count)
            .sum();
        assert_eq!(count, 1, "expected one completed {op} request");
    }
}

#[cfg(feature = "otel-testing")]
#[test]
fn large_batch_posts_one_request_per_operation() {
    for workers in [0, 2] {
        with_dir(
            &format!("large_batch_single_request_{workers}"),
            move |rt, dir| check_large_batch_request(rt, dir, workers),
        );
    }
}
