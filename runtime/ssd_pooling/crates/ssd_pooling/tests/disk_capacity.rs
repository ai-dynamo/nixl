// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Disk capacity and store outcomes through the public API, without a metadata provider:
//! peers are added by hand. Agents with disks must not run concurrently in one process (NIXL's
//! POSIX backend), so one owner (two disks) answers a diskless requester; an owner restart
//! reuses the same disk files one after the other.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::g3::format::calculate_snapshot_geometry;
use ssd_pooling::g3::types::DeviceConfig as G3DeviceConfig;
use ssd_pooling::types::{
    AgentConfig, BatchResult, BufferDescriptor, DeviceConfig, DiskCapacity, DiskCapacityEntry,
    DiskConfig, DiskStatus, EvictionConfig, EvictionPolicy, ObjectDescriptor, PeerDisks,
    PeerEndpoint, TerminalStatus, TransferHandle, TransferStatus,
};

static SERIAL: Mutex<()> = Mutex::new(());
static COUNTER: AtomicU64 = AtomicU64::new(0);

const UNIT: u64 = 4096;
const SLOT: u64 = 16384;
const LIMIT: Duration = Duration::from_secs(10);

fn serialize() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Two fresh disk files, removed on drop.
struct Disks(Vec<PathBuf>);

impl Disks {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir();
        Disks(
            (0..2)
                .map(|i| {
                    dir.join(format!(
                        "ssd_pooling-capacity-{}-{n}-{i}.bin",
                        std::process::id()
                    ))
                })
                .collect(),
        )
    }

    fn exact(&self, disk: usize, units: u64) -> DiskConfig {
        let mut config = self.configs().swap_remove(disk);
        for file_units in units..units + 32 {
            config.device.capacity_bytes = file_units * UNIT;
            let geometry = calculate_snapshot_geometry(&G3DeviceConfig {
                capacity_bytes: config.device.capacity_bytes,
                unit_bytes: UNIT,
                ..Default::default()
            });
            if geometry.is_some_and(|g| g.data_units == units) {
                return config;
            }
        }
        panic!("no disk geometry with {units} usable units");
    }

    fn configs(&self) -> Vec<DiskConfig> {
        self.0
            .iter()
            .enumerate()
            .map(|(i, path)| DiskConfig {
                device: DeviceConfig {
                    device_id: 10 + i as u64,
                    path: path.to_string_lossy().into_owned(),
                    allow_creation: true,
                    capacity_bytes: (1 + i as u64) << 20,
                    unit_bytes: UNIT,
                    ..Default::default()
                },
                numa_node: None,
            })
            .collect()
    }
}

impl Drop for Disks {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// An agent with a registered 64 KiB buffer.
struct Node {
    agent: SsdPoolingAgent,
    buffer: Box<[u8]>,
}

impl Node {
    fn start(name: &str, disks: Vec<DiskConfig>) -> Node {
        Self::start_with(AgentConfig {
            name: name.into(),
            staging_slots: 2,
            staging_slot_bytes: 2 * SLOT,
            disks,
            ..Default::default()
        })
    }

    fn start_with(config: AgentConfig) -> Node {
        let agent = SsdPoolingAgent::new(config).unwrap();
        let mut buffer = vec![0u8; 16 * UNIT as usize].into_boxed_slice();
        agent
            .register_memory(&[BufferDescriptor {
                address: buffer.as_mut_ptr() as u64,
                length: buffer.len() as u64,
                device_id: 0,
                numa_node: None,
            }])
            .unwrap();
        Node { agent, buffer }
    }

    fn endpoint(&self) -> PeerEndpoint {
        PeerEndpoint {
            transfer: self.agent.info().transfer.unwrap(),
        }
    }

    fn object(&self, key: &str, len: u64) -> ObjectDescriptor {
        ObjectDescriptor {
            key: key.as_bytes().to_vec(),
            namespace: "ns".into(),
            buffer: Some(BufferDescriptor {
                address: self.buffer.as_ptr() as u64,
                length: len,
                device_id: 0,
                numa_node: None,
            }),
            location_hints: vec![],
        }
    }

    fn complete(&self, h: TransferHandle, expected: TransferStatus) -> BatchResult {
        let t = Instant::now();
        loop {
            let status = self.agent.poll(h).unwrap();
            if status != TransferStatus::InProg {
                assert_eq!(status, expected);
                break;
            }
            assert!(t.elapsed() < LIMIT, "operation did not finish");
            std::thread::sleep(Duration::from_millis(2));
        }
        let result = self.agent.get_results(h).unwrap();
        assert_eq!(self.agent.get_results(h).unwrap(), result);
        self.agent.release(h).unwrap();
        result
    }

    fn store_batch(&self, objects: &[ObjectDescriptor], expected: TransferStatus) -> BatchResult {
        let h = self.agent.batch_store(objects, "").unwrap();
        self.complete(h, expected)
    }

    fn store(&self, key: &str, len: u64) {
        let r = self.store_batch(&[self.object(key, len)], TransferStatus::Success);
        assert_eq!(r.status, TerminalStatus::Success, "store {key}");
    }

    fn fill_units(&self, units: u64) {
        for i in 0..units {
            self.store(&format!("extent-{i}"), UNIT);
        }
    }

    fn delete_holes(&self) {
        let objects = [0, 1, 2, 4, 5, 6, 8, 9, 10].map(|i| ObjectDescriptor {
            buffer: None,
            ..self.object(&format!("extent-{i}"), UNIT)
        });
        let h = self.agent.batch_delete(&objects, "").unwrap();
        assert_eq!(
            self.complete(h, TransferStatus::Success).status,
            TerminalStatus::Success
        );
        self.agent.checkpoint().unwrap();
    }

    fn verify_payload(&mut self, key: &str, len: u64, byte: u8) {
        self.buffer.fill(0);
        let h = self.agent.batch_load(&[self.object(key, len)], "").unwrap();
        self.complete(h, TransferStatus::Success);
        assert!(self.buffer[..len as usize].iter().all(|&b| b == byte));
    }
}

/// Connect two agents both ways and wait until both sides say "connected".
fn connect(a: (&str, &Node), b: (&str, &Node)) {
    a.1.agent.add_peer(b.0, b.1.endpoint()).unwrap();
    b.1.agent.add_peer(a.0, a.1.endpoint()).unwrap();
    for (me, other) in [(a.1, b.0), (b.1, a.0)] {
        wait_connected(&me.agent, other);
    }
}

fn wait_connected(agent: &SsdPoolingAgent, peer: &str) {
    let t = Instant::now();
    while agent.get_peers().unwrap()[peer].state != "connected" {
        assert!(t.elapsed() < LIMIT, "{peer} did not connect");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn capacity(node: &Node) -> BTreeMap<String, DiskCapacityEntry> {
    node.agent
        .disk_capacity(None, Duration::from_secs(5))
        .unwrap()
}

fn disks_of(map: &BTreeMap<String, DiskCapacityEntry>, name: &str) -> PeerDisks {
    match &map[name] {
        DiskCapacityEntry::Disks(d) => d.clone(),
        DiskCapacityEntry::Unreachable { reason } => panic!("{name} unreachable: {reason}"),
    }
}

fn unreachable_reason(map: &BTreeMap<String, DiskCapacityEntry>, name: &str) -> String {
    match &map[name] {
        DiskCapacityEntry::Unreachable { reason } => reason.clone(),
        DiskCapacityEntry::Disks(_) => panic!("{name} answered"),
    }
}

fn check_invariants(d: &DiskCapacity) {
    assert_eq!(d.status, DiskStatus::Ok);
    assert_eq!(d.unit_bytes, UNIT);
    assert!(d.capacity_bytes > 0 && d.capacity_bytes <= (2 << 20));
    for v in [
        d.capacity_bytes,
        d.used_bytes,
        d.reserved_bytes,
        d.free_bytes,
    ] {
        assert_eq!(v % UNIT, 0);
    }
    assert_eq!(
        d.used_bytes + d.reserved_bytes + d.free_bytes,
        d.capacity_bytes
    );
    assert_eq!(d.pending_reclaim_bytes, 0);
    assert_eq!(d.disk_uuid.len(), 36);
    assert_eq!(d.generation, "1");
}

/// The disks of the owner "O" seen by itself and by the diskless requester "R" agree; stores
/// move `used_bytes` by whole extents.
#[test]
fn local_and_remote_entries_report_the_owner_disks() {
    let _g = serialize();
    let files = Disks::new();
    let owner = Node::start("O", files.configs());
    let requester = Node::start("R", vec![]);
    connect(("O", &owner), ("R", &requester));

    let before = capacity(&owner);
    let local = disks_of(&before, "O");
    assert_eq!(local.agent, "O");
    assert_eq!(local.incarnation, owner.agent.info().incarnation);
    assert_eq!(local.age_ms, 0);
    assert_eq!(local.disks.len(), 2);
    assert!(local.disks.iter().all(check_invariants_ref));
    assert_eq!(local.disks[0].device_id, 10);
    assert_eq!(local.disks[1].device_id, 11);
    assert_ne!(local.disks[0].disk_uuid, local.disks[1].disk_uuid);
    // The data area excludes the header and the record table of the file.
    assert!((1 << 19..=1 << 20).contains(&local.disks[0].capacity_bytes));
    assert!((1 << 20..=2 << 20).contains(&local.disks[1].capacity_bytes));
    assert!(local.disks.iter().all(|d| d.used_bytes == 0));
    assert!(before.contains_key("R"), "the peer of the pool is listed");

    // The requester has no disks: its own entry is empty; the owner's entry is the remote view.
    let seen = capacity(&requester);
    assert!(disks_of(&seen, "R").disks.is_empty());
    let remote = disks_of(&seen, "O");
    assert_eq!(remote.incarnation, owner.agent.info().incarnation);
    assert_eq!(remote.disks, local.disks, "same numbers before any change");
    assert!(remote.received_at_ms > 0 && remote.sampled_at_ms > 0);

    // Values of 5000 and 4096 bytes occupy two and one extents.
    owner.store("a", 5000);
    owner.store("b", UNIT);
    let after = disks_of(&capacity(&requester), "O");
    assert!(after.sampled_at_ms >= remote.sampled_at_ms);
    for d in &after.disks {
        check_invariants(d);
    }
    let used: u64 = after.disks.iter().map(|d| d.used_bytes).sum();
    assert_eq!(used, 3 * UNIT);
    assert_eq!(after.disks.iter().map(|d| d.live_records).sum::<u64>(), 2);
    let free_before: u64 = local.disks.iter().map(|d| d.free_bytes).sum();
    let free_after: u64 = after.disks.iter().map(|d| d.free_bytes).sum();
    assert_eq!(free_before - free_after, 3 * UNIT);
    // The owner's own view agrees.
    assert_eq!(disks_of(&capacity(&owner), "O").disks, after.disks);
}

fn check_invariants_ref(d: &DiskCapacity) -> bool {
    check_invariants(d);
    true
}

/// Asking selected agents, unknown names and an agent that is gone.
#[test]
fn selected_unknown_and_unreachable_agents() {
    let _g = serialize();
    let files = Disks::new();
    let owner = Node::start("O", files.configs());
    let requester = Node::start("R", vec![]);
    connect(("O", &owner), ("R", &requester));

    let only_owner = requester
        .agent
        .disk_capacity(Some(&["O".to_owned()]), Duration::from_secs(5))
        .unwrap();
    assert_eq!(only_owner.keys().collect::<Vec<_>>(), ["O"]);
    check_invariants(&disks_of(&only_owner, "O").disks[0]);

    let asked = ["ghost".to_owned(), "R".to_owned()];
    let m = requester
        .agent
        .disk_capacity(Some(&asked), Duration::from_secs(5))
        .unwrap();
    assert_eq!(unreachable_reason(&m, "ghost"), "unknown peer");
    assert!(disks_of(&m, "R").disks.is_empty());
    assert!(requester
        .agent
        .disk_capacity(Some(&[]), Duration::from_secs(1))
        .unwrap()
        .is_empty());

    // A peer that never answers HELLO (its metadata belongs to an agent that is gone) is not
    // asked: its state says why.
    let gone = Node::start("G", vec![]);
    let endpoint = gone.endpoint();
    drop(gone);
    requester.agent.add_peer("G", endpoint).unwrap();
    let m = capacity(&requester);
    assert!(unreachable_reason(&m, "G").starts_with("peer is "), "{m:?}");
    assert!(matches!(m["O"], DiskCapacityEntry::Disks(_)));

    // The owner closes after the connection was up: the request gets no answer in time, the
    // entry is unreachable (never "free").
    owner.agent.close("CLEAN").unwrap();
    let m = requester
        .agent
        .disk_capacity(Some(&["O".to_owned()]), Duration::from_millis(1500))
        .unwrap();
    assert!(!unreachable_reason(&m, "O").is_empty());
}

/// A restarted owner has a new incarnation and the same disk identities; the requester sees
/// the new process only after it learned its endpoint.
#[test]
fn restart_changes_the_incarnation_not_the_disk_identity() {
    let _g = serialize();
    let files = Disks::new();
    let requester = Node::start("R", vec![]);
    let first = Node::start("O", files.configs());
    connect(("O", &first), ("R", &requester));
    first.store("kept", 5000);
    let old = disks_of(&capacity(&requester), "O");
    let old_incarnation = first.agent.info().incarnation;
    assert_eq!(old.incarnation, old_incarnation);
    first.agent.close("CLEAN").unwrap();
    drop(first);

    let second = Node::start("O", files.configs());
    let new_incarnation = second.agent.info().incarnation;
    assert_ne!(new_incarnation, old_incarnation);
    requester.agent.update_peer("O", second.endpoint()).unwrap();
    second.agent.add_peer("R", requester.endpoint()).unwrap();
    let t = Instant::now();
    let new = loop {
        let m = capacity(&requester);
        if let DiskCapacityEntry::Disks(d) = &m["O"] {
            if d.incarnation == new_incarnation {
                break d.clone();
            }
        }
        assert!(t.elapsed() < LIMIT, "new incarnation not seen: {m:?}");
        std::thread::sleep(Duration::from_millis(20));
    };
    let ids = |d: &PeerDisks| -> Vec<(u64, String)> {
        d.disks
            .iter()
            .map(|x| (x.device_id, x.disk_uuid.clone()))
            .collect()
    };
    assert_eq!(ids(&new), ids(&old), "the disks keep their identity");
    // The value stored by the first process survived the clean close.
    assert_eq!(new.disks.iter().map(|d| d.live_records).sum::<u64>(), 1);
    assert_eq!(
        new.disks.iter().map(|d| d.used_bytes).sum::<u64>(),
        2 * UNIT
    );
}

/// A closed agent reports an error instead of capacities.
#[test]
fn closed_agent_is_an_error() {
    let _g = serialize();
    let a = Node::start("C", vec![]);
    a.agent.close("CLEAN").unwrap();
    assert!(a.agent.disk_capacity(None, Duration::from_secs(1)).is_err());
}

fn lru_config(name: &str, disk: DiskConfig) -> AgentConfig {
    AgentConfig {
        name: name.into(),
        disks: vec![disk],
        eviction: EvictionConfig {
            policy: EvictionPolicy::Lru,
            low_watermark: 1.0,
            high_watermark: 1.0,
        },
        ..Default::default()
    }
}

/// The sole eligible victim adds a hole without producing a fitting run.
#[test]
fn post_eviction_fragmentation_is_a_public_object_result() {
    let _g = serialize();
    let files = Disks::new();
    let node = Node::start_with(lru_config("L", files.exact(0, 16)));
    node.fill_units(16);
    node.delete_holes();
    let objects: Vec<_> = std::iter::once(node.object("large", 4 * UNIT))
        .chain([3, 7, 11, 13, 14, 15].map(|i| node.object(&format!("extent-{i}"), UNIT)))
        .collect();
    let result = node.store_batch(&objects, TransferStatus::Error);
    assert_eq!(result.status, TerminalStatus::Error);
    assert_eq!(result.objects[0].0, objects[0].identity());
    assert_eq!(
        result.objects[0].1.status,
        TerminalStatus::FragmentationFull
    );
    assert_eq!(result.objects[0].1.owner, None);
    assert!(result.objects[1..]
        .iter()
        .all(|(_, r)| r.status == TerminalStatus::Success));
    let after = &disks_of(&capacity(&node), "L").disks[0];
    assert_eq!(after.free_bytes, 10 * UNIT, "one victim was reclaimed");
    assert_eq!(after.reserved_bytes, 0);
    node.store("large", UNIT);
}

/// A single remote reply preserves a fragmented object and its successful sibling.
#[test]
fn remote_fragmentation_preserves_public_batch_results() {
    let _g = serialize();
    let files = Disks::new();
    let mut owner = Node::start("O", vec![files.exact(0, 12)]);
    owner.fill_units(12);
    let full = owner.store_batch(&[owner.object("full", UNIT)], TransferStatus::Error);
    assert_eq!(full.objects[0].1.status, TerminalStatus::CapacityFull);
    owner.delete_holes();

    let mut requester = Node::start("R", vec![]);
    requester.buffer.fill(0xA5);
    connect(("O", &owner), ("R", &requester));
    let mut objects = [
        requester.object("large", 4 * UNIT),
        requester.object("small", UNIT),
    ];
    for object in &mut objects {
        object.location_hints.push("O".into());
    }
    let result = requester.store_batch(&objects, TransferStatus::Error);
    assert_eq!(result.status, TerminalStatus::Error);
    assert_eq!(result.objects[0].0, objects[0].identity());
    assert_eq!(
        result.objects[0].1.status,
        TerminalStatus::FragmentationFull
    );
    assert_eq!(result.objects[0].1.owner, None);
    assert_eq!(result.objects[1].0, objects[1].identity());
    assert_eq!(result.objects[1].1.status, TerminalStatus::Success);
    assert_eq!(result.objects[1].1.owner.as_deref(), Some("O"));
    owner.verify_payload("small", UNIT, 0xA5);
    assert_eq!(disks_of(&capacity(&owner), "O").disks[0].reserved_bytes, 0);
}

#[test]
fn fragmented_store_uses_the_next_disk() {
    let _g = serialize();
    let files = Disks::new();
    let mut other = files.exact(1, 12);
    other.device.max_key_bytes = 7; // Only disk 0 accepts the "extent-N" keys.
    let mut node = Node::start("D", vec![files.exact(0, 12), other]);
    node.fill_units(12);
    node.delete_holes();
    node.buffer.fill(0x5A);
    let length = 3 * UNIT + 1; // Rounds up past every hole on the first disk.
    node.store("large", length);
    let rows = disks_of(&capacity(&node), "D");
    assert_eq!(rows.disks[0].free_bytes, 9 * UNIT);
    assert_eq!(rows.disks[1].used_bytes, 4 * UNIT);
    node.verify_payload("large", length, 0x5A);

    node.store("extra1", 4 * UNIT);
    node.store("extra2", 4 * UNIT);
    assert_eq!(disks_of(&capacity(&node), "D").disks[1].free_bytes, 0);
    let result = node.store_batch(&[node.object("no-fit", length)], TransferStatus::Error);
    assert_eq!(
        result.objects[0].1.status,
        TerminalStatus::FragmentationFull
    );
}

#[test]
fn useful_eviction_creates_a_fitting_extent() {
    let _g = serialize();
    let files = Disks::new();
    let mut node = Node::start_with(lru_config("E", files.exact(0, 12)));
    node.fill_units(12);
    node.delete_holes();
    node.buffer.fill(0x5A);
    node.store("large", 4 * UNIT);
    let disk = &disks_of(&capacity(&node), "E").disks[0];
    assert!(disk.free_bytes > 5 * UNIT, "the store required an eviction");
    assert_eq!(disk.reserved_bytes, 0);
    node.verify_payload("large", 4 * UNIT, 0x5A);
}
