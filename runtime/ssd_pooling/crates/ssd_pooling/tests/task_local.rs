// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Local task layer over a real `LocalG3` (NIXL POSIX files under `SSD_POOLING_TEST_DIR`).
//!
//! Covers the reclaimer (LRU eviction on demand and in the background, seeding, report
//! ordering), the split of stores by the node selector and the local paths of the load task.
//! The real store is used, so cases that need a "busy" victim are not covered. Tests are
//! serialised: several POSIX agents in one process are fragile.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Mutex;
use std::time::Duration;

use futures_core::future::LocalBoxFuture;
use tokio::sync::Notify;

use ssd_pooling::events::{KeyChange, KeyChangeObserver, KeyChanges};
use ssd_pooling::g3::format::{calculate_snapshot_geometry, DeviceGeometry};
use ssd_pooling::g3::types::{
    CloseMode, DeviceConfig, InitStatus, Key, LocalG3Config, RegistrationStatus, RegistrationToken,
};
use ssd_pooling::g3::{LocalG3, LocalStorage, Transfer};
use ssd_pooling::nixl_rt::{AgentRuntime, AgentThread, AgentThreadConfig};
use ssd_pooling::placement::keys::order_id;
use ssd_pooling::placement::node_selector::{LocalNodeSelector, NodeSelector};
use ssd_pooling::placement::store_placement::{StoreDisk, StorePlacement};
use ssd_pooling::placement::store_reclaimer::{make_store_reclaimer, KeyLocation};
use ssd_pooling::task::exists_local::exists_local;
use ssd_pooling::task::load::{LoadItem, LoadTask};
use ssd_pooling::task::local_deleter::LocalDeleter;
use ssd_pooling::task::local_storer::{LocalStorer, StoreItem};
use ssd_pooling::task::requester::api::{
    NoRemoteLoad, RemoteLoad, RemoteLoadItem, RemoteLoadResult, RemoteStatus, RemoteStore,
    RemoteStoreItem, RemoteStoreResult,
};
use ssd_pooling::task::store::StoreTask;
use ssd_pooling::telemetry::Context;
use ssd_pooling::tracked_g3::{make_disk_reclaimer, DiskReclaimer, ReclaimStatus};
use ssd_pooling::tracked_g3::{SharedOrder, TrackedLocalG3};
use ssd_pooling::types::{
    BufferDescriptor, EvictionConfig, EvictionPolicy, KeyChangeKind, ObjectDescriptor,
};
use ssd_pooling::types::{PresenceResult, QueryStatus};

static SERIAL: Mutex<()> = Mutex::new(());
const UNIT: u64 = 4096;

/// Directory of the disk files: `SSD_POOLING_TEST_DIR` (docs/testing.md) or the target directory
/// of the build, which is on a disk and not on tmpfs (O_DIRECT).
fn root() -> PathBuf {
    std::env::var_os("SSD_POOLING_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")))
        .join("ssd_pooling-rs-local")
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
    fn addr(&self) -> u64 {
        self.ptr as u64
    }
    fn slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: exclusive access to our allocation.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    fn slice(&self) -> &[u8] {
        // SAFETY: our allocation.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: allocated by posix_memalign.
        unsafe { libc::free(self.ptr.cast()) };
    }
}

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

fn device(dir: &Path, units: u64) -> DeviceConfig {
    let mut c = DeviceConfig {
        device_id: 1,
        path: dir.join("dev1.bin").to_string_lossy().into_owned(),
        allow_creation: true,
        unit_bytes: UNIT,
        min_object_bytes: 1,
        max_key_bytes: 256,
        ..Default::default()
    };
    // The smallest file with exactly `units` data units.
    for k in 2.. {
        c.capacity_bytes = k * UNIT;
        if let Some(DeviceGeometry { data_units, .. }) = calculate_snapshot_geometry(&c) {
            if data_units == units {
                return c;
            }
            assert!(data_units < units, "no file has exactly {units} data units");
        }
    }
    unreachable!()
}

/// Records key changes; can hold REMOVED reports back like a slow etcd.
struct Rec {
    changes: RefCell<Vec<KeyChange>>,
    hold: Cell<bool>,
    held: Cell<bool>,
    report_held: Notify,
    /// Every report fails.
    fail: Cell<bool>,
    /// Reports of stored keys fail.
    fail_stored: Cell<bool>,
    gate: Notify,
}

impl Rec {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            changes: RefCell::new(Vec::new()),
            hold: Cell::new(false),
            held: Cell::new(false),
            report_held: Notify::new(),
            fail: Cell::new(false),
            fail_stored: Cell::new(false),
            gate: Notify::new(),
        })
    }

    async fn wait_for_held_report(&self) {
        let reported = self.report_held.notified();
        tokio::pin!(reported);
        reported.as_mut().enable();
        if !self.held.get() {
            tokio::time::timeout(Duration::from_secs(5), reported)
                .await
                .expect("the removal was never reported");
        }
    }

    fn release(&self) {
        self.hold.set(false);
        self.gate.notify_waiters();
    }

    fn kinds_of(&self, key: &str) -> Vec<KeyChangeKind> {
        self.changes
            .borrow()
            .iter()
            .filter(|c| c.identity.1 == key.as_bytes())
            .map(|c| c.kind)
            .collect()
    }
}

impl KeyChangeObserver for Rec {
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, ssd_pooling::Result<()>> {
        Box::pin(async move {
            if self.hold.get() && changes[0].kind == KeyChangeKind::Removed {
                self.held.set(true);
                self.report_held.notify_waiters();
                loop {
                    let n = self.gate.notified();
                    tokio::pin!(n);
                    n.as_mut().enable();
                    if !self.hold.get() {
                        break;
                    }
                    n.await;
                }
            }
            if self.fail.get()
                || (self.fail_stored.get() && changes[0].kind == KeyChangeKind::Stored)
            {
                return Err(ssd_pooling::Error::runtime("injected"));
            }
            self.changes.borrow_mut().extend(changes.iter().cloned());
            Ok(())
        })
    }
}

struct Rig {
    g3: Rc<LocalG3>,
    tracked: TrackedLocalG3,
    order: SharedOrder,
    reclaimer: Rc<dyn DiskReclaimer>,
    storer: Rc<LocalStorer>,
    deleter: Rc<LocalDeleter>,
    obs: Rc<Rec>,
    token: RegistrationToken,
    buf: Buf,
}

fn lru(high: f64, low: f64) -> EvictionConfig {
    EvictionConfig {
        policy: EvictionPolicy::Lru,
        high_watermark: high,
        low_watermark: low,
    }
}

fn kv(name: &str) -> Key {
    Key::new("kv", name)
}

impl Rig {
    async fn open(
        rt: &AgentRuntime,
        dir: &Path,
        units: u64,
        eviction: EvictionConfig,
        report_stores: bool,
    ) -> Rig {
        let g3 = Rc::new(LocalG3::new(
            rt.clone(),
            LocalG3Config {
                polling_interval: Duration::from_micros(20),
                ..Default::default()
            },
        ));
        assert_eq!(g3.init(vec![device(dir, units)]).await, InitStatus::Success);
        let buf = Buf::new(1 << 20);
        let r = g3.register_memory(buf.addr() as usize, buf.len as u64);
        assert_eq!(r.status, RegistrationStatus::Success);
        let order: SharedOrder = Rc::new(RefCell::new(make_store_reclaimer(eviction.policy)));
        let tracked = TrackedLocalG3::new(g3.clone(), order.clone());
        let obs = Rec::new();
        let reclaimer = make_disk_reclaimer(Some(tracked.clone()), vec![1], eviction, {
            let o: Rc<dyn KeyChangeObserver> = obs.clone();
            Some(o)
        });
        let storer = Rc::new(LocalStorer::new(
            Some(tracked.clone()),
            "me",
            StorePlacement::new(vec![StoreDisk {
                device_id: 1,
                unit_bytes: UNIT,
                min_object_bytes: 1,
                data_bytes: units * UNIT,
                max_key_bytes: 256,
                numa_node: None,
            }]),
            reclaimer.clone(),
            report_stores.then(|| {
                let o: Rc<dyn KeyChangeObserver> = obs.clone();
                o
            }),
        ));
        let deleter = Rc::new(LocalDeleter::new(Some(tracked.clone()), {
            let o: Rc<dyn KeyChangeObserver> = obs.clone();
            Some(o)
        }));
        Rig {
            g3,
            tracked,
            order,
            reclaimer,
            storer,
            deleter,
            obs,
            token: r.token,
            buf,
        }
    }

    fn item(&self, name: &str, slot: u64, len: u64) -> StoreItem {
        StoreItem {
            object: ObjectDescriptor {
                key: name.as_bytes().to_vec(),
                namespace: "kv".into(),
                buffer: Some(BufferDescriptor {
                    address: self.buf.addr() + slot * UNIT,
                    length: len,
                    ..Default::default()
                }),
                location_hints: Vec::new(),
            },
            registration: self.token,
            numa_node: None,
            ..Default::default()
        }
    }

    async fn store(&self, names: &[&str]) -> Vec<QueryStatus> {
        let items = names
            .iter()
            .enumerate()
            .map(|(i, n)| self.item(n, i as u64, UNIT))
            .collect();
        self.storer
            .store(items)
            .await
            .into_iter()
            .map(|r| r.status)
            .collect()
    }

    async fn delete(&self, names: &[&str]) -> Vec<QueryStatus> {
        let ids: Vec<_> = names
            .iter()
            .map(|n| ("kv".to_owned(), n.as_bytes().to_vec()))
            .collect();
        self.deleter.delete(&ids, &Context::default()).await
    }

    async fn load(&self, name: &str) {
        let r = self
            .tracked
            .load(vec![Transfer {
                identity: kv(name),
                device_id: 1,
                registration: self.token,
                address: self.buf.addr() as usize + 100 * UNIT as usize,
                logical_bytes: UNIT,
                ..Default::default()
            }])
            .await;
        assert_eq!(r.items, vec![ssd_pooling::g3::Status::Success]);
    }

    fn stored(&self) -> BTreeSet<String> {
        self.g3
            .list_keys()
            .into_iter()
            .map(|l| l.identity.key_bytes)
            .collect()
    }

    async fn finish(self) {
        self.reclaimer.close();
        let r = self.g3.close(CloseMode::Discard).await;
        assert!(r.resources_retired);
    }
}

fn names(v: &[&str]) -> BTreeSet<String> {
    v.iter().map(|s| s.to_string()).collect()
}

use QueryStatus::{Error as Err_, Success as Ok_};

#[test]
fn evicts_least_recently_used_when_store_fits_no_disk() {
    with_dir("evict", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), false).await;
        assert_eq!(rig.store(&["a", "b", "c", "d"]).await, vec![Ok_; 4]);
        assert_eq!(rig.store(&["e"]).await, vec![Ok_]);
        assert_eq!(rig.stored(), names(&["b", "c", "d", "e"]));
        let ch = rig.obs.changes.borrow().clone();
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].kind, KeyChangeKind::Removed);
        assert_eq!(ch[0].identity, ("kv".to_owned(), b"a".to_vec()));
        assert_eq!(ch[0].device_id, 1);
        rig.finish().await;
    });
}

#[test]
fn one_reclaim_makes_room_for_more_than_three_waiting_objects() {
    with_dir("evict_batch_capacity", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 6, lru(1.0, 1.0), false).await;
        assert_eq!(
            rig.store(&["a", "b", "c", "d", "e", "f"]).await,
            vec![Ok_; 6]
        );
        assert_eq!(rig.store(&["g", "h", "i", "j"]).await, vec![Ok_; 4]);
        assert_eq!(rig.stored(), names(&["e", "f", "g", "h", "i", "j"]));
        rig.finish().await;
    });
}

#[test]
fn loads_and_repeated_stores_refresh_keys() {
    with_dir("refresh", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), false).await;
        rig.store(&["a", "b", "c", "d"]).await;
        rig.load("a").await;
        assert_eq!(rig.store(&["b"]).await, vec![Ok_]); // A repeated store refreshes b.
        rig.store(&["e"]).await;
        assert_eq!(rig.stored(), names(&["a", "b", "d", "e"])); // c was the oldest.
        rig.finish().await;
    });
}

#[test]
fn never_evicts_keys_of_the_call() {
    with_dir("protected", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 2, lru(1.0, 0.8), false).await;
        rig.store(&["a", "b"]).await;
        // a is the oldest but stored again by this call: b goes.
        assert_eq!(rig.store(&["a", "c"]).await, vec![Ok_, Ok_]);
        assert_eq!(rig.stored(), names(&["a", "c"]));
        rig.finish().await;
    });
}

#[test]
fn none_policy_never_evicts_and_reclaims_nothing() {
    with_dir("none", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 2, EvictionConfig::default(), false).await;
        rig.store(&["a", "b"]).await;
        assert_eq!(
            rig.reclaimer.reclaim(1, UNIT, Default::default()).await,
            ReclaimStatus::NotPossible
        );
        assert_eq!(rig.store(&["c"]).await, vec![QueryStatus::CapacityFull]);
        assert_eq!(rig.stored(), names(&["a", "b"]));
        rig.finish().await;
    });
}

#[test]
fn reclaim_reports_whether_the_space_is_there() {
    with_dir("reclaim", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 2, lru(1.0, 0.8), false).await;
        rig.store(&["a", "b"]).await;
        assert_eq!(
            rig.reclaimer.reclaim(1, UNIT, Default::default()).await,
            ReclaimStatus::Reclaimed
        );
        assert_eq!(rig.stored(), names(&["b"])); // a, the oldest key, went.
        assert_eq!(
            rig.reclaimer.reclaim(1, UNIT, Default::default()).await,
            ReclaimStatus::Reclaimed
        ); // Is free.
        assert_eq!(
            rig.reclaimer.reclaim(1, 3 * UNIT, Default::default()).await,
            ReclaimStatus::NotPossible
        );
        // Nothing evictable: the only key is protected.
        let protected = [kv("b")].into_iter().collect();
        assert_eq!(
            rig.reclaimer.reclaim(1, 2 * UNIT, protected).await,
            ReclaimStatus::NotPossible
        );
        assert_eq!(rig.stored(), names(&["b"]));
        rig.finish().await;
    });
}

#[test]
fn low_watermark_of_one_evicts_only_on_demand_and_only_what_is_needed() {
    with_dir("lowone", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(0.5, 1.0), false).await;
        rig.store(&["a", "b", "c", "d"]).await;
        tokio::task::yield_now().await;
        assert!(rig.obs.changes.borrow().is_empty());
        assert_eq!(rig.store(&["e"]).await, vec![Ok_]);
        assert_eq!(rig.stored(), names(&["b", "c", "d", "e"])); // Only a went.
        rig.finish().await;
    });
}

#[test]
fn background_pass_reclaims_down_to_the_low_watermark() {
    with_dir("background", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 10, lru(0.9, 0.5), false).await;
        let nine = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8"];
        rig.store(&nine).await;
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        assert_eq!(rig.stored().len(), 9); // 90% is not above the high watermark.
        rig.store(&["k9"]).await; // 100%: the pass evicts the oldest keys down to 50%.
        for _ in 0..500 {
            if rig.stored().len() == 5 && rig.obs.changes.borrow().len() == 5 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(rig.stored(), names(&["k5", "k6", "k7", "k8", "k9"]));
        assert_eq!(rig.obs.changes.borrow().len(), 5);
        rig.finish().await;
    });
}

#[test]
fn seeded_keys_are_evicted_before_touched_ones() {
    with_dir("seeded", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 3, lru(1.0, 0.8), false).await;
        rig.store(&["old1", "old2"]).await;
        // As after a restart: forget the recency, then seed from the disk order.
        {
            let mut order = rig.order.borrow_mut();
            for k in ["old1", "old2"] {
                order.forget(1, &order_id(&kv(k)));
            }
            let located: Vec<KeyLocation> = rig
                .g3
                .list_keys()
                .iter()
                .map(|l| KeyLocation {
                    identity: order_id(&l.identity),
                    device_id: l.device_id,
                })
                .collect();
            order.seed(&located);
        }
        rig.store(&["a"]).await;
        rig.store(&["b"]).await; // Full: old1 goes first, then old2 for the next one.
        rig.store(&["c"]).await;
        assert_eq!(rig.stored(), names(&["a", "b", "c"]));
        let removed: Vec<_> = rig
            .obs
            .changes
            .borrow()
            .iter()
            .map(|c| String::from_utf8(c.identity.1.clone()).unwrap())
            .collect();
        assert_eq!(removed, vec!["old1".to_owned(), "old2".to_owned()]);
        rig.finish().await;
    });
}

#[test]
fn eviction_skips_a_key_that_is_being_stored() {
    with_dir("evict_skips_locked", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 3, lru(1.0, 0.8), true).await;
        rig.store(&["a", "b", "c"]).await;
        rig.obs.changes.borrow_mut().clear();
        // The store of a holds a's lock while the store of d needs room: a, the oldest key,
        // is not evicted, b is.
        let restoring = rig.storer.store(vec![rig.item("a", 11, UNIT)]);
        let evicting = rig.storer.store(vec![rig.item("d", 10, UNIT)]);
        let (r, e) = futures::join!(restoring, evicting);
        assert_eq!(r.iter().map(|x| x.status).collect::<Vec<_>>(), vec![Ok_]);
        assert_eq!(e.iter().map(|x| x.status).collect::<Vec<_>>(), vec![Ok_]);
        assert_eq!(rig.stored(), names(&["a", "c", "d"]));
        assert_eq!(rig.obs.kinds_of("a"), vec![KeyChangeKind::Stored]);
        assert_eq!(rig.obs.kinds_of("b"), vec![KeyChangeKind::Removed]);
        rig.finish().await;
    });
}

#[test]
fn store_waits_for_the_removed_report_of_its_key() {
    with_dir("report_order", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 3, lru(1.0, 0.8), true).await;
        rig.store(&["a", "b", "c"]).await;
        rig.obs.changes.borrow_mut().clear();
        rig.obs.hold.set(true); // The REMOVED report of the eviction is slow.
        let evicting = rig.storer.store(vec![rig.item("d", 10, UNIT)]);
        // Starts after the eviction took a's lock (it runs ahead of this one below).
        let restoring = async {
            rig.obs.wait_for_held_report().await;
            rig.storer.store(vec![rig.item("a", 11, UNIT)]).await
        };
        let obs = rig.obs.clone();
        let releaser = async move {
            obs.wait_for_held_report().await;
            for _ in 0..50 {
                tokio::task::yield_now().await;
            }
            obs.release();
        };
        let ((e, r), ()) = futures::join!(futures::future::join(evicting, restoring), releaser);
        assert_eq!(e.iter().map(|x| x.status).collect::<Vec<_>>(), vec![Ok_]);
        assert_eq!(r.iter().map(|x| x.status).collect::<Vec<_>>(), vec![Ok_]);
        assert!(rig.stored().contains("a"));
        // The key changes of a arrive in the order of the disk: removed, then stored again.
        assert_eq!(
            rig.obs.kinds_of("a"),
            vec![KeyChangeKind::Removed, KeyChangeKind::Stored]
        );
        rig.finish().await;
    });
}

#[test]
fn delete_removes_stops_serving_and_reports() {
    with_dir("delete_basic", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        rig.store(&["a", "b"]).await;
        rig.obs.changes.borrow_mut().clear();
        assert_eq!(
            rig.delete(&["a", "missing"]).await,
            vec![Ok_, QueryStatus::NotFound]
        );
        assert_eq!(rig.stored(), names(&["b"]));
        let ids = [
            ("kv".to_owned(), b"a".to_vec()),
            ("kv".to_owned(), b"b".to_vec()),
        ];
        assert_eq!(
            exists_local(Some(&rig.tracked), &ids),
            vec![QueryStatus::NotFound, Ok_]
        );
        let ch = rig.obs.changes.borrow().clone();
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].kind, KeyChangeKind::Removed);
        assert_eq!(ch[0].identity, ("kv".to_owned(), b"a".to_vec()));
        assert_eq!((ch[0].device_id, ch[0].repeated), (1, false));
        // A repeated delete finds nothing and announces nothing; an empty one is empty.
        assert_eq!(rig.delete(&["a"]).await, vec![QueryStatus::NotFound]);
        assert!(rig.delete(&[]).await.is_empty());
        assert_eq!(rig.obs.changes.borrow().len(), 1);
        // The space is free again, the key can be stored again, and the order forgot it.
        assert_eq!(rig.store(&["a", "c", "d"]).await, vec![Ok_; 3]);
        assert_eq!(rig.stored(), names(&["a", "b", "c", "d"]));
        rig.finish().await;
    });
}

#[test]
fn a_batch_with_a_duplicate_key_is_rejected_as_a_whole() {
    with_dir("delete_dups", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        rig.store(&["a", "b"]).await;
        rig.obs.changes.borrow_mut().clear();
        // batch_delete rejects duplicates at admission; a faulty peer's request that reaches
        // the deleter is refused by the store: nothing is removed or announced.
        assert_eq!(rig.delete(&["a", "a", "b"]).await, vec![Err_; 3]);
        assert_eq!(rig.stored(), names(&["a", "b"]));
        assert!(rig.obs.changes.borrow().is_empty());
        rig.finish().await;
    });
}

#[test]
fn delete_is_an_error_if_the_removal_cannot_be_reported() {
    with_dir("delete_report_fails", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        rig.store(&["a"]).await;
        rig.obs.fail.set(true);
        // The key stopped being served; the caller learns that the metadata may be stale.
        assert_eq!(rig.delete(&["a"]).await, vec![Err_]);
        assert!(rig.stored().is_empty());
        rig.finish().await;
    });
}

#[test]
fn a_store_whose_announcement_failed_leaves_no_value_on_the_disk() {
    with_dir("store_undo", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        rig.obs.fail_stored.set(true);
        assert_eq!(rig.store(&["a", "b"]).await, vec![Err_, Err_]);
        // Nothing stays that the metadata does not know; the removals are announced, because
        // the failed announcement may have reached the metadata or the callback.
        assert!(rig.stored().is_empty());
        assert_eq!(rig.obs.kinds_of("a"), vec![KeyChangeKind::Removed]);
        assert_eq!(rig.obs.kinds_of("b"), vec![KeyChangeKind::Removed]);
        // The space is free: the same keys store and announce normally afterwards.
        rig.obs.fail_stored.set(false);
        rig.obs.changes.borrow_mut().clear();
        assert_eq!(rig.store(&["a", "b"]).await, vec![Ok_, Ok_]);
        assert!(rig.obs.changes.borrow().iter().all(|c| !c.repeated));
        // A value that was readable before the call is not taken back.
        rig.obs.fail_stored.set(true);
        assert_eq!(rig.store(&["a"]).await, vec![Err_]);
        assert_eq!(rig.stored(), names(&["a", "b"]));
        rig.finish().await;
    });
}

#[test]
fn delete_without_storage_finds_nothing() {
    with_dir("delete_nostorage", |_rt, _dir| async move {
        let deleter = LocalDeleter::new(None, None);
        let ids = [("kv".to_owned(), b"a".to_vec())];
        assert_eq!(
            deleter.delete(&ids, &Context::default()).await,
            vec![QueryStatus::NotFound]
        );
    });
}

#[test]
fn a_store_started_during_a_delete_is_reported_after_its_removal() {
    with_dir("delete_then_store", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        rig.store(&["a"]).await;
        rig.obs.changes.borrow_mut().clear();
        rig.obs.hold.set(true); // The REMOVED report of the delete is slow.
        let deleting = rig.delete(&["a"]);
        let storing = async {
            rig.obs.wait_for_held_report().await;
            let stored = rig.storer.store(vec![rig.item("a", 5, UNIT)]);
            let release = async {
                for _ in 0..50 {
                    tokio::task::yield_now().await;
                }
                // The store is waiting for the key; the delete's removal is done.
                assert!(rig.stored().is_empty());
                assert_eq!(rig.obs.kinds_of("a"), Vec::<KeyChangeKind>::new());
                rig.obs.release();
            };
            futures::join!(stored, release).0
        };
        let (d, s) = futures::join!(deleting, storing);
        assert_eq!(d, vec![Ok_]);
        assert_eq!(s[0].status, Ok_);
        assert!(rig.stored().contains("a"));
        assert_eq!(
            rig.obs.kinds_of("a"),
            vec![KeyChangeKind::Removed, KeyChangeKind::Stored]
        );
        rig.finish().await;
    });
}

#[test]
fn a_delete_during_a_slow_store_report_is_reported_after_the_store() {
    with_dir("store_then_delete", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        // The store holds a's lock until its STORED report finished; the delete waits for it.
        let storing = rig.storer.store(vec![rig.item("a", 5, UNIT)]);
        let deleting = rig.delete(&["a"]);
        let (s, d) = futures::join!(storing, deleting);
        assert_eq!(s[0].status, Ok_);
        assert_eq!(d, vec![Ok_]);
        assert!(rig.stored().is_empty());
        assert_eq!(
            rig.obs.kinds_of("a"),
            vec![KeyChangeKind::Stored, KeyChangeKind::Removed]
        );
        rig.finish().await;
    });
}

#[test]
fn a_delete_waits_for_an_eviction_of_its_key_and_finds_it_gone() {
    with_dir("delete_vs_evict", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 3, lru(1.0, 0.8), true).await;
        rig.store(&["a", "b", "c"]).await;
        rig.obs.changes.borrow_mut().clear();
        rig.obs.hold.set(true);
        let evicting = rig.storer.store(vec![rig.item("d", 10, UNIT)]);
        let deleting = async {
            rig.obs.wait_for_held_report().await;
            let delete = rig.delete(&["a"]);
            let release = async {
                for _ in 0..50 {
                    tokio::task::yield_now().await;
                }
                rig.obs.release();
            };
            futures::join!(delete, release).0
        };
        let (e, d) = futures::join!(evicting, deleting);
        assert_eq!(e[0].status, Ok_);
        // a was evicted first; the delete saw it absent and announced nothing more.
        assert_eq!(d, vec![QueryStatus::NotFound]);
        assert_eq!(rig.obs.kinds_of("a"), vec![KeyChangeKind::Removed]);
        rig.finish().await;
    });
}

/// Stores and deletes of one key from many tasks: whatever the interleaving, the reports of
/// the key alternate like the disk did, and the last report says what the disk holds.
#[test]
fn concurrent_stores_and_deletes_keep_the_reports_in_disk_order() {
    with_dir("delete_race", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for round in 0..20 {
            let mut tasks: Vec<LocalBoxFuture<'_, ()>> = Vec::new();
            for slot in 0..6u64 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                if seed.is_multiple_of(2) {
                    let rig = &rig;
                    tasks.push(Box::pin(async move {
                        let r = rig.storer.store(vec![rig.item("a", slot, UNIT)]).await;
                        assert_eq!(r[0].status, Ok_);
                    }));
                } else {
                    let rig = &rig;
                    tasks.push(Box::pin(async move {
                        let r = rig.delete(&["a"]).await;
                        assert!(matches!(r[0], Ok_ | QueryStatus::NotFound), "round {round}");
                    }));
                }
            }
            futures::future::join_all(tasks).await;
            let kinds: Vec<(KeyChangeKind, bool)> = rig
                .obs
                .changes
                .borrow()
                .iter()
                .filter(|c| c.identity.1 == b"a")
                .map(|c| (c.kind, c.repeated))
                .collect();
            let present = rig.stored().contains("a");
            let last = kinds.last().map(|k| k.0);
            assert_eq!(
                last == Some(KeyChangeKind::Stored),
                present,
                "round {round}: last report {last:?} but the disk holds the key: {present}"
            );
            // A key that is absent is never reported removed twice in a row, and a first
            // store after a removal is never marked as a repeat.
            let mut held = false;
            for (kind, repeated) in kinds {
                match kind {
                    KeyChangeKind::Stored => {
                        assert_eq!(repeated, held, "round {round}");
                        held = true;
                    }
                    KeyChangeKind::Removed => {
                        assert!(held, "round {round}: removed while not stored");
                        held = false;
                    }
                }
            }
            rig.obs.changes.borrow_mut().clear();
            // The next round starts from what the disk holds.
            if present {
                rig.obs.changes.borrow_mut().push(KeyChange {
                    kind: KeyChangeKind::Stored,
                    identity: ("kv".into(), b"a".to_vec()),
                    device_id: 1,
                    repeated: false,
                });
            }
        }
        rig.finish().await;
    });
}

#[test]
fn stored_keys_are_announced_and_repeats_are_marked() {
    with_dir("announce", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), true).await;
        rig.store(&["a", "b"]).await;
        rig.store(&["a"]).await;
        let ch = rig.obs.changes.borrow().clone();
        assert_eq!(ch.len(), 3);
        assert!(ch.iter().all(|c| c.kind == KeyChangeKind::Stored));
        assert_eq!(
            ch.iter().map(|c| c.repeated).collect::<Vec<_>>(),
            [false, false, true]
        );
        let r = rig.storer.store(vec![rig.item("a", 0, UNIT)]).await;
        assert_eq!(r[0].owner.as_deref(), Some("me"));
        rig.finish().await;
    });
}

#[test]
fn exists_local_sees_stored_keys() {
    with_dir("exists", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, EvictionConfig::default(), false).await;
        rig.store(&["a"]).await;
        let ids = vec![
            ("kv".to_owned(), b"a".to_vec()),
            ("kv".to_owned(), b"zzz".to_vec()),
        ];
        assert_eq!(
            exists_local(Some(&rig.tracked), &ids),
            vec![QueryStatus::Success, QueryStatus::NotFound]
        );
        assert_eq!(
            exists_local(None, &ids),
            vec![QueryStatus::NotFound, QueryStatus::NotFound]
        );
        rig.finish().await;
    });
}

/// Remote store fake: records the items, answers `Success` from their owners.
#[derive(Default)]
struct FakeRemoteStore {
    seen: RefCell<Vec<RemoteStoreItem>>,
}

impl RemoteStore for FakeRemoteStore {
    fn store(
        &self,
        items: Vec<RemoteStoreItem>,
        _trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteStoreResult>> {
        Box::pin(async move {
            let out = items
                .iter()
                .map(|i| RemoteStoreResult {
                    status: RemoteStatus::Success,
                    owner: Some(std::sync::Arc::from(i.owner.as_str())),
                })
                .collect();
            self.seen.borrow_mut().extend(items);
            out
        })
    }
}

#[test]
fn store_task_splits_local_and_remote_by_the_selector() {
    with_dir("storetask", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, EvictionConfig::default(), false).await;
        let remote = Rc::new(FakeRemoteStore::default());
        let selector: Rc<dyn NodeSelector> = Rc::new(LocalNodeSelector::new("me"));
        let mut items = vec![
            rig.item("l1", 0, UNIT),
            rig.item("r1", 1, UNIT),
            rig.item("l2", 2, UNIT),
            rig.item("self", 3, UNIT),
        ];
        items[1].object.location_hints = vec!["peer".into(), "me".into()];
        items[3].object.location_hints = vec!["me".into()];
        let results = StoreTask::new(rig.storer.clone(), selector, remote.clone(), items)
            .exec()
            .await;
        let owners: Vec<_> = results.iter().map(|r| r.owner.clone().unwrap()).collect();
        assert_eq!(owners, ["me", "peer", "me", "me"]);
        assert!(results.iter().all(|r| r.status == Ok_));
        assert_eq!(rig.stored(), names(&["l1", "l2", "self"]));
        {
            let seen = remote.seen.borrow();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].identity, ("kv".to_owned(), b"r1".to_vec()));
            assert_eq!(seen[0].owner, "peer");
        }
        rig.finish().await;
    });
}

/// Remote load fake with a fixed answer.
struct FakeRemoteLoad {
    status: RemoteStatus,
    seen: RefCell<Vec<RemoteLoadItem>>,
}

impl FakeRemoteLoad {
    fn new(status: RemoteStatus) -> Rc<Self> {
        Rc::new(Self {
            status,
            seen: RefCell::new(Vec::new()),
        })
    }
}

impl RemoteLoad for FakeRemoteLoad {
    fn load(
        &self,
        items: Vec<RemoteLoadItem>,
        _trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteLoadResult>> {
        Box::pin(async move {
            let out = items
                .iter()
                .map(|i| RemoteLoadResult {
                    status: self.status,
                    owner: (self.status == RemoteStatus::Success)
                        .then(|| std::sync::Arc::from(i.candidates[0].as_str())),
                })
                .collect();
            self.seen.borrow_mut().extend(items);
            out
        })
    }
}

fn load_item(rig: &Rig, name: &str, len: u64, hints: &[&str]) -> LoadItem {
    let mut item = rig.item(name, 200, len);
    item.object.location_hints = hints.iter().map(|s| s.to_string()).collect();
    LoadItem {
        object: item.object,
        registration: rig.token,
    }
}

fn summary(r: &[PresenceResult]) -> Vec<(QueryStatus, Option<String>)> {
    r.iter().map(|p| (p.status, p.owner.clone())).collect()
}

#[test]
fn load_task_reads_local_values_and_falls_back_to_remote() {
    with_dir("loadtask", |rt, dir| async move {
        let mut rig = Rig::open(&rt, &dir, 4, EvictionConfig::default(), false).await;
        let content: Vec<u8> = (0..UNIT as usize).map(|i| (i % 251) as u8).collect();
        rig.buf.slice_mut()[..UNIT as usize].copy_from_slice(&content);
        assert_eq!(rig.store(&["x"]).await, vec![Ok_]);
        rig.buf.slice_mut()[200 * UNIT as usize..201 * UNIT as usize].fill(0);

        // Local hit; unknown key without hints or lookup is not asked anywhere.
        let remote = FakeRemoteLoad::new(RemoteStatus::Success);
        let out = LoadTask::new(
            Some(rig.tracked.clone()),
            "me",
            None,
            remote.clone(),
            vec![load_item(&rig, "x", UNIT, &[])],
        )
        .exec()
        .await;
        assert_eq!(summary(&out.results), vec![(Ok_, Some("me".to_owned()))]);
        assert_eq!(
            &rig.buf.slice()[200 * UNIT as usize..201 * UNIT as usize],
            &content[..]
        );
        let out = LoadTask::new(
            Some(rig.tracked.clone()),
            "me",
            None,
            remote.clone(),
            vec![load_item(&rig, "nope", UNIT, &[])],
        )
        .exec()
        .await;
        assert_eq!(summary(&out.results), vec![(QueryStatus::NotFound, None)]);
        assert!(remote.seen.borrow().is_empty());

        // A hint to another agent goes there; own name in the hints is not a candidate.
        let out = LoadTask::new(
            Some(rig.tracked.clone()),
            "me",
            None,
            remote.clone(),
            vec![load_item(&rig, "nope", UNIT, &["me", "peer", "peer"])],
        )
        .exec()
        .await;
        assert_eq!(summary(&out.results), vec![(Ok_, Some("peer".to_owned()))]);
        assert_eq!(remote.seen.borrow()[0].candidates, vec!["peer".to_owned()]);

        // A failing local read (wrong length) falls back to the hinted peer.
        let out = LoadTask::new(
            Some(rig.tracked.clone()),
            "me",
            None,
            remote.clone(),
            vec![load_item(&rig, "x", 100, &["me", "peer"])],
        )
        .exec()
        .await;
        assert_eq!(summary(&out.results), vec![(Ok_, Some("peer".to_owned()))]);

        // Remote errors are ERROR (absence unverified); quarantine unsettles the batch.
        let failing = FakeRemoteLoad::new(RemoteStatus::Error);
        let out = LoadTask::new(
            Some(rig.tracked.clone()),
            "me",
            None,
            failing,
            vec![load_item(&rig, "nope", UNIT, &["peer"])],
        )
        .exec()
        .await;
        assert_eq!(summary(&out.results), vec![(Err_, None)]);
        assert!(!out.unsettled);
        let quarantining = FakeRemoteLoad::new(RemoteStatus::Quarantined);
        let out = LoadTask::new(
            Some(rig.tracked.clone()),
            "me",
            None,
            quarantining,
            vec![load_item(&rig, "nope", UNIT, &["peer"])],
        )
        .exec()
        .await;
        assert_eq!(summary(&out.results), vec![(Err_, None)]);
        assert!(out.unsettled);

        // Without disks nothing is found locally; the unavailable remote stub fails.
        let out = LoadTask::new(
            None,
            "me",
            None,
            Rc::new(NoRemoteLoad),
            vec![load_item(&rig, "x", UNIT, &["peer"])],
        )
        .exec()
        .await;
        assert_eq!(summary(&out.results), vec![(Err_, None)]);
        rig.finish().await;
    });
}

/// A local read the G3 rejects (here: one item of the wrong length) fails every item of the
/// read; each falls back to the peer.
#[test]
fn a_rejected_local_read_fails_every_item_and_falls_back_to_the_peer() {
    with_dir("loadrejected", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, EvictionConfig::default(), false).await;
        assert_eq!(rig.store(&["x", "y"]).await, vec![Ok_, Ok_]);
        let mut items = vec![
            load_item(&rig, "x", UNIT, &["me", "peer"]),
            load_item(&rig, "y", 100, &["me", "peer"]),
        ];
        items[1].object.buffer.as_mut().unwrap().address += UNIT;
        let remote = FakeRemoteLoad::new(RemoteStatus::Success);
        let out = LoadTask::new(Some(rig.tracked.clone()), "me", None, remote.clone(), items)
            .exec()
            .await;
        let peer = Some("peer".to_owned());
        assert_eq!(
            summary(&out.results),
            vec![(Ok_, peer.clone()), (Ok_, peer)]
        );
        assert_eq!(remote.seen.borrow().len(), 2);
        rig.finish().await;
    });
}

// ---- store task cases -------------------------------------------------------------------

/// Without an eviction policy a full disk fails exactly the objects that fit nowhere and keeps
/// the ones that fit; nothing is announced for the failed ones.
#[test]
fn fails_only_objects_that_fit_no_disk_and_announces_nothing_for_them() {
    with_dir("fitnowhere", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, EvictionConfig::default(), true).await;
        let got = rig.store(&["a", "b", "c", "d", "e", "f"]).await;
        assert_eq!(
            got,
            vec![
                Ok_,
                Ok_,
                Ok_,
                Ok_,
                QueryStatus::CapacityFull,
                QueryStatus::CapacityFull
            ]
        );
        assert_eq!(rig.stored(), names(&["a", "b", "c", "d"]));
        assert_eq!(rig.obs.kinds_of("e"), Vec::<KeyChangeKind>::new());
        assert_eq!(rig.obs.kinds_of("f"), Vec::<KeyChangeKind>::new());
        assert_eq!(rig.obs.kinds_of("a"), vec![KeyChangeKind::Stored]);
        // Nothing stored at all: nothing announced.
        let before = rig.obs.changes.borrow().len();
        assert_eq!(rig.store(&["g"]).await, vec![QueryStatus::CapacityFull]);
        assert_eq!(rig.obs.changes.borrow().len(), before);
        rig.finish().await;
    });
}

/// An object longer than the data area can never fit: it fails as an error at once and
/// evicts nothing, even with an eviction policy.
#[test]
fn an_object_longer_than_the_data_area_fails_without_evicting() {
    with_dir("toolarge", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, lru(1.0, 0.8), false).await;
        assert_eq!(rig.store(&["a", "b", "c", "d"]).await, vec![Ok_; 4]);
        let before = rig.obs.changes.borrow().len();
        let got = rig.storer.store(vec![rig.item("big", 8, 5 * UNIT)]).await;
        assert_eq!(got[0].status, Err_);
        assert_eq!(rig.stored(), names(&["a", "b", "c", "d"]));
        assert_eq!(rig.obs.changes.borrow().len(), before);
        // An object of exactly the data area evicts everything else to fit.
        let got = rig.storer.store(vec![rig.item("all", 8, 4 * UNIT)]).await;
        assert_eq!(got[0].status, Ok_);
        assert_eq!(rig.stored(), names(&["all"]));
        rig.finish().await;
    });
}

/// A storer without disks fails every object.
#[test]
fn storer_without_disks_fails_every_object() {
    with_dir("nodisks", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 2, EvictionConfig::default(), false).await;
        let storer = LocalStorer::new(
            None,
            "me",
            StorePlacement::new(Vec::new()),
            rig.reclaimer.clone(),
            None,
        );
        let res = storer
            .store(vec![rig.item("x", 0, UNIT), rig.item("y", 1, UNIT)])
            .await;
        assert!(res.iter().all(|r| r.status == Err_));
        assert_eq!(rig.stored(), names(&[]));
        rig.finish().await;
    });
}

/// Remote store that fails every object.
struct FailingRemoteStore;

impl RemoteStore for FailingRemoteStore {
    fn store(
        &self,
        items: Vec<RemoteStoreItem>,
        _trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteStoreResult>> {
        Box::pin(async move {
            items
                .iter()
                .map(|_| RemoteStoreResult {
                    status: RemoteStatus::Error,
                    owner: None,
                })
                .collect()
        })
    }
}

/// A hinted owner that fails (or when no remote storer exists at all) is an error: the object
/// is not stored locally instead.
#[test]
fn failing_or_missing_remote_owners_are_errors_without_local_fallback() {
    with_dir("remotefail", |rt, dir| async move {
        let rig = Rig::open(&rt, &dir, 4, EvictionConfig::default(), false).await;
        let selector: Rc<dyn NodeSelector> = Rc::new(LocalNodeSelector::new("me"));
        let mk = |rig: &Rig| {
            let mut items = vec![rig.item("l", 0, UNIT), rig.item("r", 1, UNIT)];
            items[1].object.location_hints = vec!["peer".into()];
            items
        };
        let failing: Rc<dyn RemoteStore> = Rc::new(FailingRemoteStore);
        let res = StoreTask::new(rig.storer.clone(), selector.clone(), failing, mk(&rig))
            .exec()
            .await;
        assert_eq!(res[0].status, Ok_);
        assert_eq!(res[1].status, Err_);
        let none: Rc<dyn RemoteStore> = Rc::new(ssd_pooling::task::requester::api::NoRemoteStore);
        let res = StoreTask::new(rig.storer.clone(), selector, none, mk(&rig))
            .exec()
            .await;
        assert_eq!(res[1].status, Err_);
        assert_eq!(
            rig.stored(),
            names(&["l"]),
            "no local fallback for remote hints"
        );
        rig.finish().await;
    });
}
