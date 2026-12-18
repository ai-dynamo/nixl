// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A 3 GiB value round trip through the public API, for every combination of direct I/O
//! on/off and local/remote. The value is larger than the 2 GiB a single `pread`/`pwrite`
//! moves, so this also checks that the disk I/O of one object is not capped.
//!
//! Local: one Agent stores and loads the value on its own disk (its staging slots are small:
//! local I/O uses none). Remote: a diskless requester stores the value to an owner and loads
//! it back; remote transfers copy through staging slots, so both Agents get slots of 3 GiB.
//! The owner also reads the value from its disk.
//!
//! The remote owner runs one execute lane (`execute_threads: 1`): with buffered I/O the kernel
//! copies a multi-GiB write synchronously inside the submitting thread. On the agent thread
//! that blocks the event loop for seconds, so the peer looks dead and the request is lost
//! (observed from about 1.5 GiB). Direct I/O does not block. Disk files live in `std::env::temp_dir()`
//! (about 5 GiB) and are removed afterwards. The tests are `slow_*` and serialised.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{
    AgentConfig, BufferDescriptor, DeviceConfig, DiskConfig, ObjectDescriptor, PeerEndpoint,
    TerminalStatus, TransferHandle, TransferStatus,
};

static SERIAL: Mutex<()> = Mutex::new(());
static COUNTER: AtomicU64 = AtomicU64::new(0);

const PAGE: usize = 4096;
const VALUE: u64 = 3 << 30;
const UNIT: u64 = 1 << 20;
const DISK_BYTES: u64 = 5 << 30;
const LIMIT: Duration = Duration::from_secs(900);

fn serialize() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A disposable disk file, removed on drop.
struct DiskFile(PathBuf);

impl DiskFile {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("ssd_pooling-huge-{}-{n}.bin", std::process::id())))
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
}

impl Drop for DiskFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A zeroed, page-aligned buffer of `VALUE` bytes.
struct Buffer {
    ptr: *mut u8,
    layout: Layout,
}

impl Buffer {
    fn new() -> Self {
        let layout = Layout::from_size_align(VALUE as usize, PAGE).unwrap();
        // SAFETY: the layout has a nonzero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self { ptr, layout }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the whole allocation; no transfer runs while a test inspects it.
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `bytes`, and `&mut self` is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }

    /// Every page is the seed's template page with its own index in the first 8 bytes.
    fn fill(&mut self, seed: u8) {
        let template = template(seed);
        for (i, page) in self.bytes_mut().chunks_exact_mut(PAGE).enumerate() {
            page.copy_from_slice(&template);
            page[..8].copy_from_slice(&(i as u64).to_le_bytes());
        }
    }

    fn clear(&mut self) {
        self.bytes_mut().fill(0);
    }

    fn check(&self, seed: u8, what: &str) {
        let template = template(seed);
        for (i, page) in self.bytes().chunks_exact(PAGE).enumerate() {
            assert_eq!(
                page[..8],
                (i as u64).to_le_bytes(),
                "{what}: page {i} index"
            );
            assert!(page[8..] == template[8..], "{what}: page {i} content");
        }
    }
}

fn template(seed: u8) -> Vec<u8> {
    (0..PAGE)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed) | 1)
        .collect()
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

struct Node {
    agent: SsdPoolingAgent,
    buffer: Buffer,
    slots: u64,
}

impl Node {
    fn start(name: &str, slot_bytes: u64, disks: Vec<DiskConfig>, execute_threads: usize) -> Node {
        let slots = 2;
        let agent = SsdPoolingAgent::new(AgentConfig {
            name: name.into(),
            staging_slots: slots,
            staging_slot_bytes: slot_bytes,
            disks,
            execute_threads,
            ..Default::default()
        })
        .unwrap();
        let buffer = Buffer::new();
        agent
            .register_memory(&[BufferDescriptor {
                address: buffer.ptr as u64,
                length: VALUE,
                device_id: 0,
                numa_node: None,
            }])
            .unwrap();
        Node {
            agent,
            buffer,
            slots: slots as u64,
        }
    }

    fn object(&self, hints: &[&str]) -> ObjectDescriptor {
        ObjectDescriptor {
            key: b"huge".to_vec(),
            namespace: "ns".into(),
            buffer: Some(BufferDescriptor {
                address: self.buffer.ptr as u64,
                length: VALUE,
                device_id: 0,
                numa_node: None,
            }),
            location_hints: hints.iter().map(|h| (*h).into()).collect(),
        }
    }

    fn finish(&self, h: TransferHandle, what: &str) {
        let t = Instant::now();
        let status = loop {
            let status = self.agent.poll(h).unwrap();
            if status != TransferStatus::InProg {
                break status;
            }
            assert!(t.elapsed() < LIMIT, "{what} did not finish");
            std::thread::sleep(Duration::from_millis(20));
        };
        let result = self.agent.get_results(h).unwrap();
        self.agent.release(h).unwrap();
        assert_eq!(status, TransferStatus::Success, "{what}: {result:?}");
        assert!(result
            .objects
            .iter()
            .all(|(_, r)| r.status == TerminalStatus::Success));
    }

    fn store(&self, hints: &[&str], what: &str) {
        let h = self.agent.batch_store(&[self.object(hints)], "").unwrap();
        self.finish(h, what);
    }

    fn load(&self, hints: &[&str], what: &str) {
        let h = self.agent.batch_load(&[self.object(hints)], "").unwrap();
        self.finish(h, what);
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
            assert!(
                t.elapsed() < Duration::from_secs(20),
                "{other} did not connect"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn local(direct_io: bool) {
    let _g = serialize();
    let disk = DiskFile::new();
    let mut node = Node::start("N", 16 << 20, vec![disk.config(direct_io)], 0);
    node.buffer.fill(1);
    node.store(&[], "local store");
    node.buffer.clear();
    node.load(&[], "local load");
    node.buffer.check(1, "local");
    assert_eq!(node.staging_free(), node.slots, "local I/O uses no slot");
}

fn remote(direct_io: bool) {
    let _g = serialize();
    let disk = DiskFile::new();
    let mut owner = Node::start("O", VALUE, vec![disk.config(direct_io)], 1);
    let mut requester = Node::start("R", VALUE, vec![], 0);
    connect(("O", &owner), ("R", &requester));
    requester.buffer.fill(2);
    requester.store(&["O"], "remote store");
    // The owner reads the value from its own disk ...
    owner.load(&[], "owner load");
    owner.buffer.check(2, "owner");
    // ... and the requester loads it back from the owner.
    requester.buffer.clear();
    requester.load(&["O"], "remote load");
    requester.buffer.check(2, "requester");
    assert_eq!(owner.staging_free(), owner.slots);
    assert_eq!(requester.staging_free(), requester.slots);
    owner.buffer.clear();
}

#[test]
fn slow_huge_value_local_buffered() {
    local(false);
}

#[test]
fn slow_huge_value_local_direct_io() {
    local(true);
}

#[test]
fn slow_huge_value_remote_buffered() {
    remote(false);
}

#[test]
fn slow_huge_value_remote_direct_io() {
    remote(true);
}
