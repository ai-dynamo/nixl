// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Telemetry end to end (feature `otel`): an owner with a disk and a diskless requester in one
//! process, so that one in-memory exporter sees both sides and the owner's spans must join the
//! requester's trace through the context carried by the peer request.
#![cfg(feature = "otel-testing")]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::telemetry::testing::{FinishedSpan, MemorySink};
use ssd_pooling::types::{
    AgentConfig, BufferDescriptor, DeviceConfig, DiskConfig, ObjectDescriptor, PeerEndpoint,
    TransferStatus, UcxConfig,
};

const TRACE_ID: &str = "0af7651916cd43dd8448eb211c80319c";
const TRACEPARENT: &str = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
const OWNER: &str = "trace-owner";
const REQUESTER: &str = "trace-requester";
const OBJECTS: usize = 3;
const LEN: u64 = 5000;

/// The SDK is process-global: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

struct Rig {
    // Declared first: agents close before the sink goes away.
    requester: SsdPoolingAgent,
    owner: SsdPoolingAgent,
    sink: MemorySink,
    mem: *mut u8,
    disk: String,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.disk);
    }
}

fn detail(level: &str) {
    std::env::set_var("NIXL_SSD_POOLING_TRACE_DETAIL", level);
}

impl Rig {
    fn new(level: &str) -> Rig {
        let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        detail(level);
        let sink = MemorySink::new();
        let disk = std::env::temp_dir()
            .join(format!(
                "ssd_pooling-tel-{}-{level}.bin",
                std::process::id()
            ))
            .to_string_lossy()
            .into_owned();
        let _ = std::fs::remove_file(&disk);
        let owner = SsdPoolingAgent::new(AgentConfig {
            name: OWNER.into(),
            // One UCX context, so that every UCX transfer carries the `ucx` label the
            // assertions below expect (with per-NIC scheduling on a multi-NIC host the
            // other contexts are labelled `ucx-group-N`).
            ucx: single_context(),
            staging_slots: 4,
            staging_slot_bytes: 65536,
            // An observer to announce to.
            key_change_callback: Some(std::sync::Arc::new(|_| Ok(()))),
            disks: vec![DiskConfig {
                device: DeviceConfig {
                    device_id: 1,
                    path: disk.clone(),
                    allow_creation: true,
                    capacity_bytes: 1 << 20,
                    unit_bytes: 4096,
                    ..Default::default()
                },
                numa_node: None,
            }],
            ..Default::default()
        })
        .expect("owner");
        owner.register_memory(&[]).expect("owner regions");
        let requester = SsdPoolingAgent::new(AgentConfig {
            name: REQUESTER.into(),
            ucx: single_context(),
            staging_slots: 2,
            staging_slot_bytes: 65536,
            direct_receive: false,
            ..Default::default()
        })
        .expect("requester");
        let len = 8192 * (OBJECTS + 2);
        // SAFETY: plain aligned allocation, zeroed, freed by the OS at exit (the test process
        // is short-lived and the agents never outlive the rig).
        let mem = unsafe {
            let p = libc::aligned_alloc(4096, len) as *mut u8;
            assert!(!p.is_null());
            std::ptr::write_bytes(p, 7, len);
            p
        };
        requester
            .register_memory(&[BufferDescriptor {
                address: mem as u64,
                length: len as u64,
                device_id: 0,
                numa_node: None,
            }])
            .expect("requester regions");
        requester
            .add_peer(
                OWNER,
                PeerEndpoint {
                    transfer: owner.info().transfer.expect("owner metadata"),
                },
            )
            .unwrap();
        owner
            .add_peer(
                REQUESTER,
                PeerEndpoint {
                    transfer: requester.info().transfer.expect("requester metadata"),
                },
            )
            .unwrap();
        let t = Instant::now();
        while requester.get_peers().unwrap()[OWNER].state == "connecting"
            && t.elapsed() < Duration::from_secs(10)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        Rig {
            requester,
            owner,
            sink,
            mem,
            disk,
            _guard: guard,
        }
    }

    fn objects(&self, prefix: &str) -> Vec<ObjectDescriptor> {
        (0..OBJECTS)
            .map(|i| ObjectDescriptor {
                key: format!("{prefix}-{i}").into_bytes(),
                namespace: "ns".into(),
                buffer: Some(BufferDescriptor {
                    // SAFETY: inside the allocation of `OBJECTS + 2` 8 KiB blocks.
                    address: unsafe { self.mem.add(8192 * i) } as u64,
                    length: LEN,
                    device_id: 0,
                    numa_node: None,
                }),
                location_hints: vec![OWNER.into()],
            })
            .collect()
    }

    fn run(&self, kind: &str, objects: &[ObjectDescriptor]) -> TransferStatus {
        let h = match kind {
            "load" => self.requester.batch_load(objects, TRACEPARENT),
            "store" => self.requester.batch_store(objects, TRACEPARENT),
            _ => self.requester.batch_exists(objects, TRACEPARENT),
        }
        .expect("batch");
        let t = Instant::now();
        let mut s;
        loop {
            s = self.requester.poll(h).unwrap();
            if s != TransferStatus::InProg || t.elapsed() > Duration::from_secs(30) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.requester.release(h).unwrap();
        s
    }

    fn spans(&self) -> Vec<FinishedSpan> {
        self.sink.spans()
    }
}

type SpanMap = BTreeMap<String, FinishedSpan>;

/// The spans of the test's trace by name (`staging.acquire/RECEIVE` or `/SERVE` for the two
/// sides); a name that occurs twice keeps its last span.
fn trace_spans(spans: &[FinishedSpan]) -> SpanMap {
    let mut m = SpanMap::new();
    for s in spans.iter().filter(|s| s.trace_id == TRACE_ID) {
        let key = match s.attributes.get("use") {
            Some(u) => format!("{}/{u}", s.name),
            None => s.name.clone(),
        };
        m.insert(key, s.clone());
    }
    m
}

fn named<'a>(spans: &'a [FinishedSpan], name: &str) -> Vec<&'a FinishedSpan> {
    spans
        .iter()
        .filter(|s| s.trace_id == TRACE_ID && s.name == name)
        .collect()
}

#[track_caller]
fn expect_child(m: &SpanMap, name: &str, parent: &str) {
    let c = m.get(name).unwrap_or_else(|| panic!("no span {name}"));
    let p = m.get(parent).unwrap_or_else(|| panic!("no span {parent}"));
    assert_eq!(c.parent_span_id, p.span_id, "{name} under {parent}");
}

/// `phase` spans below each of `parents`: the parent's span id, one link to a nixl.xfer
/// request of `agent` and the exact timing of that request.
#[track_caller]
fn expect_key_phases(all: &[FinishedSpan], parents: &[&FinishedSpan], phase: &str, agent: &str) {
    let xfers = named(all, "nixl.xfer");
    let phases = named(all, phase);
    assert_eq!(phases.len(), parents.len(), "{phase}");
    for parent in parents {
        let found = phases
            .iter()
            .find(|p| p.parent_span_id == parent.span_id)
            .unwrap_or_else(|| panic!("{phase} of {:?}", parent.attributes.get("key")));
        assert_eq!(found.links.len(), 1);
        let xfer = xfers
            .iter()
            .find(|x| x.span_id == found.links[0])
            .expect("linked request");
        assert_eq!(xfer.attributes["nixl_agent"], agent);
        assert_eq!(found.start_ns, xfer.start_ns);
        assert_eq!(found.end_ns, xfer.end_ns);
    }
}

fn metric_sum(sink: &MemorySink, name: &str, want: &[(&str, &str)]) -> f64 {
    sink.metric(name)
        .iter()
        .filter(|p| {
            want.iter()
                .all(|(k, v)| p.attributes.get(*k).map(String::as_str) == Some(*v))
        })
        .map(|p| p.value)
        .sum()
}

#[test]
fn store_then_load_join_the_owners_spans_to_the_requesters_trace() {
    let rig = Rig::new("key");
    let objs = rig.objects("k");
    assert_eq!(rig.run("store", &objs), TransferStatus::Success);
    let all = rig.spans();
    let m = trace_spans(&all);
    // Requester: batch > remote.store > remote.owner > remote.request > rpc and siblings.
    // The task start waited on the Agent thread: a child of the root that starts after it.
    expect_child(&m, "agent.queue_wait", "nixl.ssd_pooling.batch_store");
    let (root, wait) = (&m["nixl.ssd_pooling.batch_store"], &m["agent.queue_wait"]);
    assert!(wait.start_ns >= root.start_ns && wait.end_ns <= root.end_ns);
    expect_child(&m, "remote.store", "nixl.ssd_pooling.batch_store");
    expect_child(&m, "remote.owner", "remote.store");
    expect_child(&m, "remote.request", "remote.owner");
    expect_child(&m, "rpc STORE_BATCH", "remote.request");
    assert_eq!(m["rpc STORE_BATCH"].kind, "Client");
    // Owner: the server span hangs below the requester's rpc span, in the same trace.
    expect_child(&m, "nixl.ssd_pooling.serve_store", "rpc STORE_BATCH");
    assert_eq!(m["nixl.ssd_pooling.serve_store"].kind, "Server");
    assert_eq!(
        m["nixl.ssd_pooling.serve_store"].attributes["requester"],
        REQUESTER
    );
    expect_child(&m, "staging.acquire/SERVE", "nixl.ssd_pooling.serve_store");
    expect_child(&m, "read_from_requester", "nixl.ssd_pooling.serve_store");
    expect_child(&m, "store_from_slot", "nixl.ssd_pooling.serve_store");
    // The owner's key phases hang below the requester's key spans.
    let keys = named(&all, "key.store");
    assert_eq!(keys.len(), OBJECTS);
    for k in &keys {
        assert_eq!(k.attributes["source"], "remote");
        assert_eq!(k.attributes["status"], "SUCCESS");
    }
    expect_key_phases(&all, &keys, "key.network_to_staging", "ucx");
    expect_key_phases(&all, &keys, "key.staging_to_ssd", "g3");
    assert_eq!(named(&all, "key.remote").len(), OBJECTS);
    assert_eq!(
        m["nixl.ssd_pooling.batch_store"].attributes["nixl.ssd_pooling.agent"],
        REQUESTER
    );
    assert_eq!(
        m["nixl.ssd_pooling.batch_store"].attributes["objects"],
        OBJECTS.to_string()
    );

    // Load them back.
    rig.sink.reset_spans();
    let objs = rig.objects("k");
    assert_eq!(rig.run("load", &objs), TransferStatus::Success);
    let all = rig.spans();
    let m = trace_spans(&all);
    expect_child(&m, "agent.queue_wait", "nixl.ssd_pooling.batch_load");
    expect_child(&m, "remote.load", "nixl.ssd_pooling.batch_load");
    expect_child(&m, "remote.owner", "remote.load");
    expect_child(&m, "remote.request", "remote.owner");
    for child in [
        "owner_window.wait",
        "staging.acquire/RECEIVE",
        "rpc LOAD_BATCH",
        "staging.copy",
    ] {
        expect_child(&m, child, "remote.request");
    }
    let request = &m["remote.request"];
    assert_eq!(request.attributes["owner"], OWNER);
    assert_eq!(request.attributes["objects"], OBJECTS.to_string());
    assert_eq!(request.attributes["status"], "success");
    expect_child(&m, "nixl.ssd_pooling.serve_load", "rpc LOAD_BATCH");
    expect_child(&m, "staging.acquire/SERVE", "nixl.ssd_pooling.serve_load");
    assert_eq!(
        m["nixl.ssd_pooling.serve_load"].attributes["requester"],
        REQUESTER
    );
    assert!(m.contains_key("local.index_lookup"));
    expect_child(&m, "group", "nixl.ssd_pooling.serve_load");
    expect_child(&m, "ssd_to_staging", "group");
    expect_child(&m, "staging_to_network", "group");
    assert_eq!(m["group"].attributes["objects"], OBJECTS.to_string());
    let mut xfer_parents: BTreeMap<String, String> = BTreeMap::new();
    for s in all
        .iter()
        .filter(|s| s.trace_id == TRACE_ID && s.name == "nixl.xfer")
    {
        xfer_parents.insert(s.attributes["nixl_agent"].clone(), s.parent_span_id.clone());
    }
    assert_eq!(xfer_parents["g3"], m["ssd_to_staging"].span_id);
    assert_eq!(xfer_parents["ucx"], m["staging_to_network"].span_id);
    let keys = named(&all, "key.load");
    assert_eq!(keys.len(), OBJECTS);
    expect_key_phases(&all, &keys, "key.ssd_to_staging", "g3");
    expect_key_phases(&all, &keys, "key.staging_to_network", "ucx");
    let remote = named(&all, "key.remote");
    assert_eq!(remote.len(), OBJECTS);
    for k in &keys {
        assert_eq!(k.attributes["source"], "remote");
        let r = remote
            .iter()
            .find(|r| r.parent_span_id == k.span_id)
            .expect("key.remote below key.load");
        assert_eq!(r.attributes["owner"], OWNER);
        assert_eq!(r.links, vec![request.span_id.clone()]);
    }
    assert_eq!(named(&all, "key.staging_copy").len(), OBJECTS);

    // Metrics of both sides.
    let bytes = (OBJECTS as u64 * LEN) as f64;
    let sink = &rig.sink;
    let agent = [("nixl.ssd_pooling.agent", REQUESTER)];
    assert_eq!(
        metric_sum(
            sink,
            "nixl.ssd_pooling.load.remote.bytes",
            &[agent[0], ("owner", OWNER)]
        ),
        bytes
    );
    assert_eq!(
        metric_sum(
            sink,
            "nixl.ssd_pooling.load.remote.objects",
            &[("owner", OWNER)]
        ),
        OBJECTS as f64
    );
    assert_eq!(
        metric_sum(
            sink,
            "nixl.ssd_pooling.store.remote.bytes",
            &[("owner", OWNER)]
        ),
        bytes
    );
    assert_eq!(
        metric_sum(
            sink,
            "nixl.ssd_pooling.serve.load.bytes",
            &[("requester", REQUESTER)]
        ),
        bytes
    );
    assert_eq!(
        metric_sum(
            sink,
            "nixl.ssd_pooling.serve.store.objects",
            &[("requester", REQUESTER)]
        ),
        OBJECTS as f64
    );
    let batches = sink.metric("nixl.ssd_pooling.batch.duration");
    for (op, status) in [("load", "SUCCESS"), ("store", "SUCCESS")] {
        assert!(
            batches
                .iter()
                .any(|p| p.attributes.get("op").map(String::as_str) == Some(op)
                    && p.attributes.get("status").map(String::as_str) == Some(status)
                    && p.count == 1),
            "{op}"
        );
    }
    // NIXL requests of the UCX wrapper and the g3 wrapper.
    for wrapper in ["g3", "ucx"] {
        assert!(
            metric_sum(
                sink,
                "nixl.ssd_pooling.nixl.requests.posted",
                &[("nixl_agent", wrapper)]
            ) >= 1.0,
            "{wrapper}"
        );
        assert_eq!(
            metric_sum(
                sink,
                "nixl.ssd_pooling.nixl.requests.inflight",
                &[("nixl_agent", wrapper)]
            ),
            0.0
        );
    }
    // Staging: all slots free again and the pool never had to wait.
    let slots = sink.metric("nixl.ssd_pooling.staging.slots");
    let free: f64 = slots
        .iter()
        .filter(|p| {
            p.attributes
                .get("nixl.ssd_pooling.agent")
                .map(String::as_str)
                == Some(REQUESTER)
        })
        .filter(|p| p.attributes.get("state").map(String::as_str) == Some("free"))
        .map(|p| p.value)
        .sum();
    assert_eq!(free, 2.0);
    assert!(!sink
        .metric("nixl.ssd_pooling.staging.acquire.duration")
        .is_empty());
    assert!(!sink.metric("nixl.ssd_pooling.stage.duration").is_empty());
    assert!(!sink
        .metric("nixl.ssd_pooling.key.announce.duration")
        .is_empty());
    assert!(!sink
        .metric("nixl.ssd_pooling.agent.in_progress_batches")
        .is_empty());
    let _ = rig.owner.stats();
}

#[test]
fn exists_crosses_the_wire() {
    let rig = Rig::new("key");
    // An unknown key: the owner answers NOT_FOUND over an EXISTS_BATCH.
    let objs = rig.objects("absent");
    assert_eq!(rig.run("exists", &objs), TransferStatus::NotFound);
    let m = trace_spans(&rig.spans());
    expect_child(&m, "rpc EXISTS_BATCH", "nixl.ssd_pooling.batch_exists");
    expect_child(&m, "nixl.ssd_pooling.serve_exists", "rpc EXISTS_BATCH");
    assert_eq!(
        m["nixl.ssd_pooling.serve_exists"].attributes["objects"],
        OBJECTS.to_string()
    );
    assert_eq!(
        m["nixl.ssd_pooling.batch_exists"].attributes["status"],
        "NOT_FOUND"
    );
}

#[test]
fn batch_detail_limits_spans() {
    let rig = Rig::new("batch");
    let objs = rig.objects("d");
    assert_eq!(rig.run("store", &objs), TransferStatus::Success);
    let all = rig.spans();
    let names: Vec<&str> = all
        .iter()
        .filter(|s| s.trace_id == TRACE_ID)
        .map(|s| s.name.as_str())
        .collect();
    for want in [
        "nixl.ssd_pooling.batch_store",
        "agent.queue_wait",
        "remote.store",
        "remote.owner",
        "remote.request",
        "rpc STORE_BATCH",
        "nixl.ssd_pooling.serve_store",
    ] {
        assert!(names.contains(&want), "{want} in {names:?}");
    }
    for unwanted in [
        "key.store",
        "key.remote",
        "nixl.xfer",
        "staging.acquire",
        "local.store",
        "read_from_requester",
    ] {
        assert!(!names.contains(&unwanted), "{unwanted} at batch detail");
    }
}

#[test]
fn chunk_detail_omits_key_spans() {
    let rig = Rig::new("chunk");
    let objs = rig.objects("c");
    assert_eq!(rig.run("store", &objs), TransferStatus::Success);
    let all = rig.spans();
    let names: Vec<&str> = all
        .iter()
        .filter(|s| s.trace_id == TRACE_ID)
        .map(|s| s.name.as_str())
        .collect();
    assert!(names.contains(&"nixl.xfer"));
    assert!(names.contains(&"read_from_requester"));
    assert!(!names
        .iter()
        .any(|n| n.starts_with("key.") && *n != "key.announce"));
}

#[test]
fn malformed_traceparent_starts_a_new_trace() {
    let rig = Rig::new("key");
    let objs = rig.objects("m");
    let h = rig
        .requester
        .batch_exists(&objs, "not a traceparent")
        .unwrap();
    let t = Instant::now();
    while rig.requester.poll(h).unwrap() == TransferStatus::InProg
        && t.elapsed() < Duration::from_secs(20)
    {
        std::thread::sleep(Duration::from_millis(1));
    }
    rig.requester.release(h).unwrap();
    let all = rig.spans();
    let root = all
        .iter()
        .find(|s| s.name == "nixl.ssd_pooling.batch_exists")
        .expect("root span");
    assert!(root.parent_span_id.is_empty());
    assert_ne!(root.trace_id, TRACE_ID);
}

fn single_context() -> UcxConfig {
    UcxConfig {
        grouped: false,
        ..Default::default()
    }
}
