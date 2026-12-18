// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Local `batch_store` / `batch_load` of values larger than one staging slot, through the
//! public API with disposable disk files (`std::env::temp_dir()`): round trips, mixed batches,
//! concurrency with a one-slot pool, rollback of a store that fails in the middle of the
//! value, an object larger than the disk's data area, and the unchanged slot limit of peers. Each test runs with
//! buffered and with direct I/O where it applies. Agents with disks must not run concurrently
//! in one process, so the tests are serialised.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::g3::format::{calculate_snapshot_geometry, DeviceGeometry};
use ssd_pooling::g3::types::DeviceConfig as G3DeviceConfig;
use ssd_pooling::types::{
    AgentConfig, BatchResult, BufferDescriptor, DeviceConfig, DiskCapacityEntry, DiskConfig,
    ObjectDescriptor, PeerEndpoint, TerminalStatus, TransferHandle, TransferStatus,
};

static SERIAL: Mutex<()> = Mutex::new(());
static COUNTER: AtomicU64 = AtomicU64::new(0);

const UNIT: u64 = 4096;
/// The staging slot: four units.
const SLOT: u64 = 4 * UNIT;
/// A big object: sixty-four slots.
const BIG: u64 = 64 * SLOT;
const DISK_BYTES: u64 = 8 << 20;
const BUFFER_BYTES: usize = 8 << 20;
const LIMIT: Duration = Duration::from_secs(20);

fn serialize() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A disposable disk file, removed on drop.
struct DiskFile(PathBuf);

impl DiskFile {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("ssd_pooling-large-{}-{n}.bin", std::process::id())))
    }

    fn config(&self, direct_io: bool) -> DiskConfig {
        DiskConfig {
            device: DeviceConfig {
                device_id: 1,
                path: self.0.to_string_lossy().into_owned(),
                allow_creation: true,
                capacity_bytes: DISK_BYTES,
                unit_bytes: UNIT,
                direct_io,
                ..Default::default()
            },
            numa_node: None,
        }
    }

    /// Byte offset of the data area in the file.
    fn data_offset(&self) -> u64 {
        self.geometry().data_offset
    }

    /// Size of the data area in bytes.
    fn data_bytes(&self) -> u64 {
        let g = self.geometry();
        g.data_units * g.unit_bytes
    }

    fn geometry(&self) -> DeviceGeometry {
        calculate_snapshot_geometry(&G3DeviceConfig {
            capacity_bytes: DISK_BYTES,
            unit_bytes: UNIT,
            ..Default::default()
        })
        .expect("geometry")
    }
}

impl Drop for DiskFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A zeroed buffer aligned to 4096 bytes (direct I/O).
struct Buffer {
    ptr: *mut u8,
    layout: Layout,
}

impl Buffer {
    fn new(len: usize) -> Self {
        let layout = Layout::from_size_align(len, UNIT as usize).unwrap();
        // SAFETY: the layout has a nonzero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self { ptr, layout }
    }

    fn addr(&self) -> u64 {
        self.ptr as u64
    }

    fn slice(&self, off: u64, len: u64) -> &[u8] {
        assert!(off + len <= self.layout.size() as u64);
        // SAFETY: in bounds of the allocation; no transfer runs while a test inspects it.
        unsafe { std::slice::from_raw_parts(self.ptr.add(off as usize), len as usize) }
    }

    fn slice_mut(&mut self, off: u64, len: u64) -> &mut [u8] {
        assert!(off + len <= self.layout.size() as u64);
        // SAFETY: as in `slice`, and `&mut self` is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off as usize), len as usize) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// One object of a test: key, offset in the buffer, length.
#[derive(Clone, Copy)]
struct Spec {
    key: &'static str,
    off: u64,
    len: u64,
}

fn pattern(seed: u64, i: u64) -> u8 {
    ((i.wrapping_mul(131).wrapping_add(seed.wrapping_mul(17)) >> 1) as u8) | 1
}

struct Node {
    agent: SsdPoolingAgent,
    buffer: Buffer,
}

impl Node {
    fn start(name: &str, slots: usize, disks: Vec<DiskConfig>) -> Node {
        let agent = SsdPoolingAgent::new(AgentConfig {
            name: name.into(),
            staging_slots: slots,
            staging_slot_bytes: SLOT,
            disks,
            ..Default::default()
        })
        .unwrap();
        let buffer = Buffer::new(BUFFER_BYTES);
        agent
            .register_memory(&[BufferDescriptor {
                address: buffer.addr(),
                length: BUFFER_BYTES as u64,
                device_id: 0,
                numa_node: None,
            }])
            .unwrap();
        Node { agent, buffer }
    }

    fn object(&self, spec: Spec, hints: &[&str]) -> ObjectDescriptor {
        ObjectDescriptor {
            key: spec.key.as_bytes().to_vec(),
            namespace: "ns".into(),
            buffer: Some(BufferDescriptor {
                address: self.buffer.addr() + spec.off,
                length: spec.len,
                device_id: 0,
                numa_node: None,
            }),
            location_hints: hints.iter().map(|h| (*h).into()).collect(),
        }
    }

    fn objects(&self, specs: &[Spec], hints: &[&str]) -> Vec<ObjectDescriptor> {
        specs.iter().map(|s| self.object(*s, hints)).collect()
    }

    fn fill(&mut self, specs: &[Spec], seed: u64) {
        for (k, s) in specs.iter().enumerate() {
            for (i, b) in self.buffer.slice_mut(s.off, s.len).iter_mut().enumerate() {
                *b = pattern(seed + k as u64, i as u64);
            }
        }
    }

    fn zero(&mut self, specs: &[Spec]) {
        for s in specs {
            self.buffer.slice_mut(s.off, s.len).fill(0);
        }
    }

    fn check(&self, specs: &[Spec], seed: u64) {
        for (k, s) in specs.iter().enumerate() {
            let got = self.buffer.slice(s.off, s.len);
            for (i, b) in got.iter().enumerate() {
                assert_eq!(*b, pattern(seed + k as u64, i as u64), "{} byte {i}", s.key);
            }
        }
    }

    /// Poll to the terminal state, read the results and release.
    fn finish(&self, h: TransferHandle) -> (TransferStatus, BatchResult) {
        let t = Instant::now();
        let status = loop {
            let status = self.agent.poll(h).unwrap();
            if status != TransferStatus::InProg {
                break status;
            }
            assert!(t.elapsed() < LIMIT, "operation did not finish");
            std::thread::sleep(Duration::from_millis(2));
        };
        let result = self.agent.get_results(h).unwrap();
        self.agent.release(h).unwrap();
        (status, result)
    }

    fn store_ok(&self, objects: &[ObjectDescriptor]) {
        let h = self.agent.batch_store(objects, "").unwrap();
        let (status, result) = self.finish(h);
        assert_eq!(status, TransferStatus::Success, "{result:?}");
        assert!(result
            .objects
            .iter()
            .all(|(_, r)| r.status == TerminalStatus::Success));
    }

    fn load_ok(&self, objects: &[ObjectDescriptor]) {
        let h = self.agent.batch_load(objects, "").unwrap();
        let (status, result) = self.finish(h);
        assert_eq!(status, TransferStatus::Success, "{result:?}");
    }

    fn staging_free(&self) -> u64 {
        self.agent.stats().staging_free_slots
    }

    fn peer(&self) -> PeerEndpoint {
        PeerEndpoint {
            transfer: self.agent.info().transfer.unwrap(),
        }
    }
}

fn connect(a: (&str, &Node), b: (&str, &Node)) {
    a.1.agent.add_peer(b.0, b.1.peer()).unwrap();
    b.1.agent.add_peer(a.0, a.1.peer()).unwrap();
    for (me, other) in [(a.1, b.0), (b.1, a.0)] {
        let t = Instant::now();
        while me.agent.get_peers().unwrap()[other].state != "connected" {
            assert!(t.elapsed() < LIMIT, "{other} did not connect");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// 1.5 slots, 3 slots, a big object and (without direct I/O) a length that is not a
/// multiple of 4096.
#[test]
fn large_values_round_trip() {
    let _g = serialize();
    for direct in [false, true] {
        let disk = DiskFile::new();
        let mut node = Node::start("N", 2, vec![disk.config(direct)]);
        let mut specs = vec![
            Spec {
                key: "one_and_half",
                off: 0,
                len: SLOT + SLOT / 2,
            },
            Spec {
                key: "three",
                off: 1 << 20,
                len: 3 * SLOT,
            },
            Spec {
                key: "big",
                off: 2 << 20,
                len: BIG,
            },
        ];
        if !direct {
            specs.push(Spec {
                key: "three_and_a_bit",
                off: 3 << 20,
                len: 3 * SLOT + 17,
            });
        }
        for (k, s) in specs.iter().enumerate() {
            let one = [*s];
            node.fill(&one, 100 * k as u64);
            node.store_ok(&node.objects(&one, &[]));
            node.zero(&one);
            node.load_ok(&node.objects(&one, &[]));
            node.check(&one, 100 * k as u64);
            assert_eq!(node.staging_free(), 2, "no slot is used, direct={direct}");
        }
        // All of them once more in one batch, loaded into other places.
        let moved: Vec<Spec> = specs
            .iter()
            .map(|s| Spec {
                off: s.off + (4 << 20),
                ..*s
            })
            .collect();
        node.load_ok(&node.objects(&moved, &[]));
        for (k, s) in moved.iter().enumerate() {
            node.check(&[*s], 100 * k as u64);
        }
    }
}

/// Small and large objects in one batch, stored and loaded as batches.
#[test]
fn mixed_small_and_large_batch() {
    let _g = serialize();
    for direct in [false, true] {
        let disk = DiskFile::new();
        let mut node = Node::start("N", 2, vec![disk.config(direct)]);
        let specs = [
            Spec {
                key: "s1",
                off: 0,
                len: UNIT,
            },
            Spec {
                key: "l1",
                off: 1 << 20,
                len: 3 * SLOT,
            },
            Spec {
                key: "s2",
                off: 2 << 20,
                len: 2 * UNIT,
            },
            Spec {
                key: "l2",
                off: 3 << 20,
                len: SLOT + SLOT / 2,
            },
            Spec {
                key: "s3",
                off: 4 << 20,
                len: SLOT,
            },
        ];
        node.fill(&specs, 7);
        node.store_ok(&node.objects(&specs, &[]));
        node.zero(&specs);
        node.load_ok(&node.objects(&specs, &[]));
        node.check(&specs, 7);
        assert_eq!(node.staging_free(), 2);
    }
}

/// With a pool of one slot, many concurrent batches of large objects neither wait for the
/// slot nor take it.
#[test]
fn concurrent_large_batches_leave_a_one_slot_pool_alone() {
    let _g = serialize();
    for direct in [false, true] {
        let disk = DiskFile::new();
        let mut node = Node::start("N", 1, vec![disk.config(direct)]);
        const BATCHES: u64 = 8;
        let keys = [
            "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "d0", "d1", "d2", "d3", "d4", "d5",
            "d6", "d7",
        ];
        // Batch b: a large and a small object; the buffer slices are disjoint.
        let spec = |b: u64, large: bool| Spec {
            key: keys[b as usize + if large { 0 } else { 8 }],
            off: b * (512 << 10) + if large { 0 } else { 256 << 10 },
            len: if large { 3 * SLOT } else { UNIT },
        };
        let all: Vec<Spec> = (0..BATCHES)
            .flat_map(|b| [spec(b, true), spec(b, false)])
            .collect();
        node.fill(&all, 3);
        let handles: Vec<TransferHandle> = (0..BATCHES)
            .map(|b| {
                let objects = node.objects(&[spec(b, true), spec(b, false)], &[]);
                node.agent.batch_store(&objects, "").unwrap()
            })
            .collect();
        assert_eq!(node.staging_free(), 1);
        for h in handles {
            let (status, result) = node.finish(h);
            assert_eq!(status, TransferStatus::Success, "{result:?}");
        }
        node.zero(&all);
        let handles: Vec<TransferHandle> = (0..BATCHES)
            .map(|b| {
                let objects = node.objects(&[spec(b, true), spec(b, false)], &[]);
                node.agent.batch_load(&objects, "").unwrap()
            })
            .collect();
        assert_eq!(node.staging_free(), 1);
        for h in handles {
            let (status, result) = node.finish(h);
            assert_eq!(status, TransferStatus::Success, "{result:?}");
        }
        node.check(&all, 3);
        assert_eq!(node.staging_free(), 1);
    }
}

/// An object longer than the data area is refused and evicts nothing; a peer keeps the
/// slot limit.
#[test]
fn an_object_beyond_the_data_area_is_refused_and_the_peer_slot_limit_stays() {
    let _g = serialize();
    let disk = DiskFile::new();
    let mut owner = Node::start("O", 2, vec![disk.config(false)]);
    assert!(disk.data_bytes() < BUFFER_BYTES as u64);
    let kept = Spec {
        key: "kept",
        off: BUFFER_BYTES as u64 - SLOT,
        len: SLOT,
    };
    owner.fill(&[kept], 3);
    owner.store_ok(&owner.objects(&[kept], &[]));
    let too_big = Spec {
        key: "too_big",
        off: 0,
        len: disk.data_bytes() + UNIT,
    };
    assert!(too_big.len < kept.off);
    owner.fill(&[too_big], 1);
    let h = owner
        .agent
        .batch_store(&owner.objects(&[too_big], &[]), "")
        .unwrap();
    let (status, result) = owner.finish(h);
    assert_eq!(status, TransferStatus::Error);
    assert_eq!(result.objects[0].1.status, TerminalStatus::Error);
    let h = owner
        .agent
        .batch_load(&owner.objects(&[too_big], &[]), "")
        .unwrap();
    let (status, _) = owner.finish(h);
    assert_eq!(status, TransferStatus::NotFound);
    // Nothing was evicted for it.
    owner.zero(&[kept]);
    owner.load_ok(&owner.objects(&[kept], &[]));
    owner.check(&[kept], 3);

    // A peer: a two-slot value is on the owner's disk, but a requester with a slot of SLOT
    // cannot load it, and cannot store such a value to the owner. Small values work.
    let two = Spec {
        key: "two_slots",
        off: 1 << 20,
        len: 2 * SLOT,
    };
    let small = Spec {
        key: "small",
        off: 2 << 20,
        len: SLOT,
    };
    owner.fill(&[two, small], 5);
    owner.store_ok(&owner.objects(&[two, small], &[]));
    let mut requester = Node::start("R", 2, vec![]);
    connect(("O", &owner), ("R", &requester));
    let h = requester
        .agent
        .batch_load(&requester.objects(&[two, small], &["O"]), "")
        .unwrap();
    let (_, result) = requester.finish(h);
    assert_eq!(result.objects[0].1.status, TerminalStatus::Error);
    assert_eq!(result.objects[1].1.status, TerminalStatus::Success);
    requester.check(&[small], 5 + 1);
    let remote_two = Spec {
        key: "remote_two",
        ..two
    };
    let remote_small = Spec {
        key: "remote_small",
        ..small
    };
    requester.fill(&[remote_two, remote_small], 9);
    let h = requester
        .agent
        .batch_store(&requester.objects(&[remote_two, remote_small], &["O"]), "")
        .unwrap();
    let (_, result) = requester.finish(h);
    assert_eq!(result.objects[0].1.status, TerminalStatus::Error);
    assert_eq!(result.objects[1].1.status, TerminalStatus::Success);
    assert_eq!(requester.staging_free(), 2);
    assert_eq!(owner.staging_free(), 2);
    // Nothing of the failed remote store is on the owner.
    owner.zero(&[remote_two, remote_small]);
    let h = owner
        .agent
        .batch_load(&owner.objects(&[remote_two], &[]), "")
        .unwrap();
    assert_eq!(owner.finish(h).0, TransferStatus::NotFound);
    owner.load_ok(&owner.objects(&[remote_small], &[]));
    owner.check(&[remote_small], 9 + 1);
}

/// Sets `RLIMIT_FSIZE` of the process and restores it.
struct FileSizeLimit {
    limit: libc::rlimit,
    signal: libc::sighandler_t,
}

impl FileSizeLimit {
    fn set(bytes: u64) -> Self {
        let signal;
        let mut old = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: plain syscalls on local values; SIGXFSZ is ignored so that a write past the
        // limit fails with EFBIG instead of killing the process.
        unsafe {
            assert_eq!(libc::getrlimit(libc::RLIMIT_FSIZE, &mut old), 0);
            signal = libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
            let new = libc::rlimit {
                rlim_cur: bytes as libc::rlim_t,
                rlim_max: old.rlim_max,
            };
            assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &new), 0);
        }
        Self { limit: old, signal }
    }
}

impl Drop for FileSizeLimit {
    fn drop(&mut self) {
        // SAFETY: restores the saved limit and signal disposition.
        unsafe {
            libc::setrlimit(libc::RLIMIT_FSIZE, &self.limit);
            libc::signal(libc::SIGXFSZ, self.signal);
        }
    }
}

/// The write of a large value fails after its first bytes: the whole object is rolled back,
/// also across a restart.
#[test]
fn a_large_store_failing_in_the_middle_leaves_nothing() {
    let _g = serialize();
    for direct in [false, true] {
        let disk = DiskFile::new();
        // The metadata regions lie before the data area, so only data writes cross the cut.
        let cut = disk.data_offset() + 2 * UNIT;
        assert!(cut < DISK_BYTES);
        let mut node = Node::start("N", 2, vec![disk.config(direct)]);
        let big = Spec {
            key: "big",
            off: 0,
            len: 3 * SLOT,
        };
        node.fill(&[big], 11);
        {
            let _limit = FileSizeLimit::set(cut);
            let h = node
                .agent
                .batch_store(&node.objects(&[big], &[]), "")
                .unwrap();
            let (status, result) = node.finish(h);
            assert_eq!(status, TransferStatus::Error);
            assert_eq!(result.objects[0].1.status, TerminalStatus::Error);
            assert_eq!(result.objects[0].1.owner, None);
        }
        node.zero(&[big]);
        let h = node
            .agent
            .batch_load(&node.objects(&[big], &[]), "")
            .unwrap();
        let (status, _) = node.finish(h);
        assert_ne!(status, TransferStatus::Success);
        assert!(node.buffer.slice(0, big.len).iter().all(|&b| b == 0));
        assert_eq!(node.staging_free(), 2);
        let capacity = node
            .agent
            .disk_capacity(None, Duration::from_secs(5))
            .unwrap();
        match &capacity["N"] {
            DiskCapacityEntry::Disks(d) => {
                for c in &d.disks {
                    assert_eq!(c.reserved_bytes, 0, "the reservation is released");
                    assert_eq!(c.used_bytes, 0);
                    assert_eq!(c.live_records, 0);
                }
            }
            DiskCapacityEntry::Unreachable { reason } => panic!("local disks: {reason}"),
        }
        let _ = node.agent.close("CLEAN");
        drop(node);

        // A new agent on the same file sees no trace of the object.
        let mut node = Node::start("N", 2, vec![disk.config(direct)]);
        let h = node
            .agent
            .batch_load(&node.objects(&[big], &[]), "")
            .unwrap();
        assert_eq!(node.finish(h).0, TransferStatus::NotFound);
        node.fill(&[big], 12);
        node.store_ok(&node.objects(&[big], &[]));
        node.zero(&[big]);
        node.load_ok(&node.objects(&[big], &[]));
        node.check(&[big], 12);
    }
}
