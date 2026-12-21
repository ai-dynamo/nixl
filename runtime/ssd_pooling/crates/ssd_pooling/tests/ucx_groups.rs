// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Grouped UCX contexts (explicit groups and per-NIC scheduling). Most hosts have too
//! few RDMA devices to group by discovery, so these tests force the contexts:
//!
//! * the transport tests build composite transports of several contexts that leave the device
//!   choice to NIXL (`RemoteTransfer::new_with_groups`) and move data between two agents in
//!   one process over whatever transports the host has (shared memory / loopback), through
//!   the composite metadata envelope, with one and with both sides grouped;
//! * the agent tests use explicit `ucx.groups` over real RDMA devices and are ignored unless
//!   `NIXL_SSD_POOLING_UCX_GROUP_DEVICES=dev0,dev1,...` lists at least one device, grouped in pairs
//!   per NUMA node (run with `--ignored`).
//!

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::nixl_rt::{AgentThread, AgentThreadConfig};
use ssd_pooling::transport::{decode_composite_metadata, is_composite, UcxContextGroup};
use ssd_pooling::transport::{
    ControlSend, RemoteRead, RemoteTransfer, RemoteWrite, TransferConfig,
};
use ssd_pooling::types::{
    AgentConfig, BufferDescriptor, DeviceConfig, DiskConfig, ObjectDescriptor, PeerEndpoint,
    TransferMetadata, TransferStatus, UcxConfig, UcxGroupConfig,
};

static SERIAL: Mutex<()> = Mutex::new(());
static COUNTER: AtomicU64 = AtomicU64::new(0);

fn serialize() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const BUF_LEN: usize = 4 << 20;

/// An agent thread with one transport (single or grouped) and one registered buffer.
struct Node {
    thread: AgentThread,
    md: TransferMetadata,
    addr: usize,
    _buf: Box<[u8]>,
}

fn config(name: &str) -> TransferConfig {
    TransferConfig {
        name: name.into(),
        incarnation: format!("inc-{}", COUNTER.fetch_add(1, Ordering::Relaxed)),
        ucx: UcxConfig {
            grouped: false,
            pin_progress: false,
            ..Default::default()
        },
        poll_interval: Duration::ZERO,
    }
}

thread_local! {
    static T: std::cell::RefCell<Option<RemoteTransfer>> = const { std::cell::RefCell::new(None) };
}

fn transfer() -> RemoteTransfer {
    T.with(|t| t.borrow().clone().expect("transport"))
}

impl Node {
    /// `nodes`: the NUMA nodes of the contexts of a grouped transport (empty: one context);
    /// `per_nic`: per-NIC scheduling (contexts dispatched by bytes) instead of explicit groups.
    fn start(name: &str, nodes: &[i32], per_nic: bool) -> Node {
        let thread = AgentThread::start(AgentThreadConfig {
            thread_name: format!("g-{name}"),
            ..Default::default()
        })
        .unwrap();
        let mut buf = vec![0u8; BUF_LEN].into_boxed_slice();
        let addr = buf.as_mut_ptr() as usize;
        let cfg = config(name);
        let groups: Vec<UcxContextGroup> = nodes
            .iter()
            .map(|&node| UcxContextGroup {
                node,
                devices: String::new(),
            })
            .collect();
        let md = thread
            .run_on_agent_thread(move |rt| {
                let t = if groups.is_empty() {
                    RemoteTransfer::new(rt, &cfg).unwrap()
                } else {
                    RemoteTransfer::new_with_groups(rt, &cfg, &groups, per_nic).unwrap()
                };
                t.register_memory(addr, BUF_LEN).unwrap();
                let md = t.local_metadata().unwrap();
                T.with(|c| *c.borrow_mut() = Some(t));
                md
            })
            .unwrap();
        Node {
            thread,
            md,
            addr,
            _buf: buf,
        }
    }

    fn run<R: Send + 'static, F, Fut>(&self, f: F) -> R
    where
        F: FnOnce(RemoteTransfer) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = R> + 'static,
    {
        let (tx, rx) = std::sync::mpsc::channel();
        self.thread
            .submit(move |rt| {
                let t = transfer();
                rt.spawn_local(async move {
                    let _ = tx.send(f(t).await);
                });
            })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(60)).expect("result")
    }

    fn write_buf(&self, off: usize, data: &[u8]) {
        // SAFETY: inside the buffer; no transfer touches this range while the test writes.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), (self.addr + off) as *mut u8, data.len())
        };
    }

    fn read_buf(&self, off: usize, len: usize) -> Vec<u8> {
        // SAFETY: inside the buffer; the transfer that wrote it has completed.
        unsafe { std::slice::from_raw_parts((self.addr + off) as *const u8, len) }.to_vec()
    }
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

#[test]
fn composite_metadata_carries_four_contexts() {
    let _g = serialize();
    let a = Node::start("GA", &[0, 0, 1, 1], false);
    assert!(
        is_composite(&a.md.blob),
        "grouped transport announces the envelope"
    );
    let children = decode_composite_metadata(&a.md.blob, 4).unwrap();
    assert!(children
        .iter()
        .all(|c| c.backend == "UCX" && !c.blob.is_empty()));
    let blobs: std::collections::BTreeSet<_> = children.iter().map(|c| c.blob.clone()).collect();
    assert_eq!(blobs.len(), 4, "every context has its own metadata");
    let single = Node::start("GS", &[], true);
    assert!(
        !is_composite(&single.md.blob),
        "single context keeps the plain blob"
    );
    // Per-NIC contexts: any count of 2-64, node -1.
    let nics = Node::start("GN", &[-1, -1, -1], true);
    let children = decode_composite_metadata(&nics.md.blob, 3).unwrap();
    assert_eq!(children.len(), 3);
    assert!(
        decode_composite_metadata(&nics.md.blob, 4).is_err(),
        "context counts must match"
    );
    assert_eq!(
        decode_composite_metadata(&nics.md.blob, 0).unwrap().len(),
        3
    );
}

#[test]
fn grouped_both_sides_write_and_read() {
    let _g = serialize();
    let a = Node::start("GA", &[-1; 4], true);
    let b = Node::start("GB", &[-1; 4], true);
    // Many requests so that byte balancing uses every context.
    for i in 0..16usize {
        let data = pattern(100_000, i as u8);
        a.write_buf(i * 100_000, &data);
        let w = RemoteWrite {
            source: (a.addr + i * 100_000) as u64,
            destination: (b.addr + i * 100_000) as u64,
            length: data.len() as u64,
        };
        let md = b.md.clone();
        assert!(a.run(move |t| async move { t.write("GB", &md, &[w]).await }));
        assert_eq!(b.read_buf(i * 100_000, data.len()), data, "write {i}");
    }
    let stats = a.run(|t| async move { t.group_stats() });
    assert_eq!(stats.len(), 4);
    assert_eq!(stats.iter().map(|s| s.1).sum::<u64>(), 16);
    assert!(
        stats.iter().all(|s| s.1 == 4 && s.2 == 400_000),
        "per-NIC scheduling spreads the bytes evenly: {stats:?}"
    );
    // And back: B's memory read into A.
    let back = pattern(50_000, 99);
    b.write_buf(3_000_000, &back);
    let md = b.md.clone();
    let r = RemoteRead {
        source: (b.addr + 3_000_000) as u64,
        destination: (a.addr + 3_500_000) as u64,
        length: back.len() as u64,
    };
    assert!(a.run(move |t| async move { t.read("GB", &md, &[r]).await }));
    assert_eq!(a.read_buf(3_500_000, back.len()), back);
}

#[test]
fn source_numa_locality_keeps_to_the_matching_contexts() {
    let _g = serialize();
    // Contexts 0-2 on node 0, context 3 on node 1; explicit groups follow the node of the
    // source pages (unknown node: context 0).
    let a = Node::start("GA", &[0, 0, 0, 1], false);
    let b = Node::start("GB", &[0, 0, 0, 1], false);
    // Where the kernel places the source pages depends on the host (first touch, memory
    // policy, cgroup cpusets), so check each write against the node its page actually lies on.
    let mut before = a.run(|t| async move { t.group_stats() });
    for i in 0..12usize {
        let data = pattern(65_536, i as u8);
        a.write_buf(i * 65_536, &data);
        let source = a.addr + i * 65_536;
        let w = RemoteWrite {
            source: source as u64,
            destination: (b.addr + i * 65_536) as u64,
            length: data.len() as u64,
        };
        let md = b.md.clone();
        assert!(a.run(move |t| async move { t.write("GB", &md, &[w]).await }));
        assert_eq!(b.read_buf(i * 65_536, data.len()), data);
        let after = a.run(|t| async move { t.group_stats() });
        let used: Vec<usize> = (0..after.len())
            .filter(|&c| after[c].1 > before[c].1)
            .collect();
        assert_eq!(used.len(), 1, "one context per write: {after:?}");
        let context_node = after[used[0]].0;
        match page_node(source) {
            // A node with contexts: one of its contexts serves the write.
            Some(node) if after.iter().any(|s| s.0 == node) => {
                assert_eq!(context_node, node, "write {i} from node {node}: {after:?}")
            }
            // Unknown node or no context on it: the first context.
            _ => assert_eq!(used[0], 0, "write {i}: {after:?}"),
        }
        before = after;
    }
    let stats = a.run(|t| async move { t.group_stats() });
    assert_eq!(stats.iter().map(|s| s.1).sum::<u64>(), 12);
}

/// NUMA node of the page holding `addr` (get_mempolicy MPOL_F_NODE | MPOL_F_ADDR), if known.
fn page_node(addr: usize) -> Option<i32> {
    const MPOL_F_NODE: libc::c_ulong = 1;
    const MPOL_F_ADDR: libc::c_ulong = 2;
    let mut node: libc::c_int = -1;
    // SAFETY: get_mempolicy writes one int to `node`; no nodemask is requested (null, 0).
    let rc = unsafe {
        libc::syscall(
            libc::SYS_get_mempolicy,
            &mut node as *mut libc::c_int,
            std::ptr::null_mut::<libc::c_ulong>(),
            0 as libc::c_ulong,
            addr as *mut libc::c_void,
            MPOL_F_NODE | MPOL_F_ADDR,
        )
    };
    (rc == 0 && node >= 0).then_some(node)
}

#[test]
fn grouped_and_single_context_peers_interoperate() {
    let _g = serialize();
    let g = Node::start("GA", &[0, 0, 1, 1], false);
    let s = Node::start("SB", &[], false);
    // Grouped -> single: the peer announced a plain blob, so context 0 is used.
    let data = pattern(70_000, 5);
    g.write_buf(0, &data);
    let w = RemoteWrite {
        source: g.addr as u64,
        destination: (s.addr + 4096) as u64,
        length: data.len() as u64,
    };
    let md = s.md.clone();
    assert!(g.run(move |t| async move { t.write("SB", &md, &[w]).await }));
    assert_eq!(s.read_buf(4096, data.len()), data);
    // Single -> grouped: the single context picks context 0 of the peer's envelope.
    let back = pattern(33_000, 6);
    s.write_buf(1_000_000, &back);
    let w = RemoteWrite {
        source: (s.addr + 1_000_000) as u64,
        destination: (g.addr + 2_000_000) as u64,
        length: back.len() as u64,
    };
    let md = g.md.clone();
    assert!(s.run(move |t| async move { t.write("GA", &md, &[w]).await }));
    assert_eq!(g.read_buf(2_000_000, back.len()), back);
}

#[test]
fn per_nic_peers_with_different_counts_and_single_context_peers() {
    let _g = serialize();
    let a = Node::start("GA", &[-1; 3], true);
    let b = Node::start("GB", &[-1; 2], true);
    let s = Node::start("SB", &[], true);
    let data = pattern(40_000, 9);
    a.write_buf(0, &data);
    let w = RemoteWrite {
        source: a.addr as u64,
        destination: b.addr as u64,
        length: data.len() as u64,
    };
    let md = b.md.clone();
    assert!(
        !a.run(move |t| async move { t.write("GB", &md, &[w]).await }),
        "composite peers require matching context counts"
    );
    // A single-context peer uses child zero of an envelope of any count.
    let w = RemoteWrite {
        source: a.addr as u64,
        destination: s.addr as u64,
        length: data.len() as u64,
    };
    let md = s.md.clone();
    assert!(a.run(move |t| async move { t.write("SB", &md, &[w]).await }));
    assert_eq!(s.read_buf(0, data.len()), data);
    let w = RemoteWrite {
        source: s.addr as u64,
        destination: (a.addr + 100_000) as u64,
        length: data.len() as u64,
    };
    let md = a.md.clone();
    assert!(s.run(move |t| async move { t.write("GA", &md, &[w]).await }));
    assert_eq!(a.read_buf(100_000, data.len()), data);
}

#[test]
fn per_nic_transfers_balance_over_different_context_counts() {
    let _g = serialize();
    for count in [2usize, 3, 8] {
        let nodes = vec![-1; count];
        let a = Node::start("GA", &nodes, true);
        let b = Node::start("GB", &nodes, true);
        for i in 0..2 * count {
            let data = pattern(8192, i as u8);
            a.write_buf(i * 8192, &data);
            let w = RemoteWrite {
                source: (a.addr + i * 8192) as u64,
                destination: (b.addr + i * 8192) as u64,
                length: 8192,
            };
            let md = b.md.clone();
            assert!(a.run(move |t| async move { t.write("GB", &md, &[w]).await }));
            assert_eq!(b.read_buf(i * 8192, 8192), data);
        }
        let stats = a.run(|t| async move { t.group_stats() });
        assert!(
            stats.len() == count && stats.iter().all(|s| s.1 == 2 && s.2 == 16384),
            "{count} contexts: {stats:?}"
        );
    }
}

#[test]
fn control_notifications_use_context_zero() {
    let _g = serialize();
    let a = Node::start("GA", &[-1; 3], true);
    let b = Node::start("GB", &[-1; 3], true);
    let (tx, rx) = std::sync::mpsc::channel();
    b.run(move |t| async move {
        t.set_control_handler(Some(Box::new(move |n| {
            let _ = tx.send((n.sender, n.payload));
        })));
    });
    let md = b.md.clone();
    let sent = a.run(move |t| async move {
        t.send_control(
            "GB",
            &md,
            b"hello",
            Some(Instant::now() + Duration::from_secs(10)),
        )
        .await
    });
    assert_eq!(sent, ControlSend::Sent);
    let (sender, payload) = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("notification");
    assert_eq!(payload, b"hello");
    // The sender is context zero: the canonical identity `<name>@<incarnation>`.
    assert!(
        sender.starts_with("GA@") && !sender.contains("ucx-group"),
        "{sender}"
    );
}

/// Notifications queued on the NIXL agent that the reactor has not drained.
fn undrained(ep: &ssd_pooling::nixl_rt::NixlAsyncAgent) -> usize {
    let mut map = nixl_sys::NotificationMap::new().unwrap();
    ep.agent().get_notifications(&mut map, None).unwrap();
    map.len().unwrap()
}

#[test]
fn payload_contexts_are_progressed_only_while_a_control_handler_is_installed() {
    let _g = serialize();
    let a = Node::start("GA", &[-1; 3], true);
    let md = a.md.clone();
    a.run(move |t| async move {
        let blob = decode_composite_metadata(&md.blob, 3)
            .unwrap()
            .remove(2)
            .blob;
        let payload = t.group_nixl_agent(2).unwrap();
        let cfg = nixl_sys::AgentConfig {
            enable_prog_thread: true,
            ..Default::default()
        };
        let peer = nixl_sys::Agent::new_configured("payload-peer", &cfg).unwrap();
        let (_mems, params) = peer.get_plugin_params("UCX").unwrap();
        peer.create_backend("UCX", &params).unwrap();
        peer.load_remote_md(&blob).unwrap();
        let settle = || tokio::time::sleep(Duration::from_millis(300));

        t.set_control_handler(Some(Box::new(|_| {})));
        peer.send_notification(payload.name(), b"one", None)
            .unwrap();
        settle().await;
        assert_eq!(undrained(&payload), 0, "a payload context is progressed");

        t.set_control_handler(None);
        peer.send_notification(payload.name(), b"two", None)
            .unwrap();
        settle().await;
        assert_eq!(undrained(&payload), 1, "polling stopped with the handler");
    });
}

// then send again).
#[test]
fn control_resend_after_forget_peer_reaches_the_peer() {
    let _g = serialize();
    let a = Node::start("GA", &[-1; 3], true);
    let b = Node::start("GB", &[-1; 3], true);
    let (tx, rx) = std::sync::mpsc::channel();
    b.run(move |t| async move {
        t.set_control_handler(Some(Box::new(move |n| {
            let _ = tx.send((n.sender, n.payload));
        })));
    });
    let md = b.md.clone();
    let sent = a.run(move |t| async move {
        let mut out = Vec::new();
        for text in [&b"first"[..], b"second"] {
            let deadline = Some(Instant::now() + Duration::from_secs(10));
            out.push(t.send_control("GB", &md, text, deadline).await);
            // Reloading after the invalidation must still target context zero.
            t.forget_peer("GB");
        }
        out
    });
    assert_eq!(sent, vec![ControlSend::Sent; 2]);
    for text in [&b"first"[..], b"second"] {
        let (sender, payload) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("notification");
        assert_eq!(payload, text);
        assert!(
            sender.starts_with("GA@") && !sender.contains("ucx-group"),
            "{sender}"
        );
    }
}

// The backend check comes first; a request of only zero lengths is dispatched and
// counted, an empty one is not.
#[test]
fn empty_and_zero_length_requests_are_accounted_like_dispatched_ones() {
    let _g = serialize();
    let a = Node::start("GA", &[-1; 2], true);
    let b = Node::start("GB", &[-1; 2], true);
    let md = b.md.clone();
    let (empty, zero, stats, foreign) = a.run(move |t| async move {
        let empty = t.write("GB", &md, &[]).await;
        let zero = t
            .write(
                "GB",
                &md,
                &[RemoteWrite {
                    source: 0x1000,
                    destination: 0x1000,
                    length: 0,
                }],
            )
            .await;
        let other = TransferMetadata {
            backend: "OTHER".into(),
            blob: md.blob.clone(),
        };
        let foreign = t.write("GB", &other, &[]).await;
        (empty, zero, t.group_stats(), foreign)
    });
    assert!(empty && zero && !foreign);
    assert_eq!(stats.iter().map(|s| s.1).sum::<u64>(), 1, "{stats:?}");
    assert_eq!(stats.iter().map(|s| s.2).sum::<u64>(), 0);
}

fn agent_error_with_net_devices(list: &str) -> ssd_pooling::error::Error {
    let prev = std::env::var("UCX_NET_DEVICES").ok();
    std::env::set_var("UCX_NET_DEVICES", list);
    let r = SsdPoolingAgent::new(AgentConfig {
        name: "nic-list".into(),
        ..Default::default()
    });
    match prev {
        Some(v) => std::env::set_var("UCX_NET_DEVICES", v),
        None => std::env::remove_var("UCX_NET_DEVICES"),
    }
    r.err().expect("construction fails")
}

#[test]
fn invalid_nic_lists_are_value_errors_with_a_fixed_message() {
    use ssd_pooling::error::ErrorKind;
    let _g = serialize();
    let e = agent_error_with_net_devices("mlx5_0:1,mlx5_0:1");
    assert_eq!(e.kind(), ErrorKind::Value, "{e}");
    assert_eq!(e.to_string(), "repeated explicit UCX NIC");
    let many: Vec<String> = (0..65).map(|i| format!("mlx5_{i}:1")).collect();
    let e = agent_error_with_net_devices(&many.join(","));
    assert_eq!(e.kind(), ErrorKind::Value, "{e}");
    assert_eq!(e.to_string(), "at most 64 explicit UCX NICs are supported");
}

#[test]
fn registrations_stay_consistent_across_contexts() {
    let _g = serialize();
    let a = Node::start("GA", &[0, 0, 1, 1], false);
    let md0 = a.md.clone();
    let addr = a.addr;
    let (md1, double, wrong_len, ok_dereg) = a.run(move |t| async move {
        // A second range: the envelope changes; the same start twice is an error.
        let extra = vec![0u8; 8192].into_boxed_slice();
        let extra_addr = extra.as_ptr() as usize;
        t.register_memory(extra_addr, 8192).unwrap();
        let md1 = t.local_metadata().unwrap();
        let double = t.register_memory(extra_addr, 8192).is_err();
        let wrong_len = !t.deregister_memory(extra_addr, 4096);
        let ok_dereg = t.deregister_memory(extra_addr, 8192);
        let _ = addr;
        drop(extra);
        (md1, double, wrong_len, ok_dereg)
    });
    assert_ne!(md0.blob, md1.blob, "registering changes the envelope");
    assert!(double && wrong_len && ok_dereg);
}

// ---- real RDMA devices (ignored without device names) ------------------------------

fn devices_from_env() -> Vec<UcxGroupConfig> {
    let list = std::env::var("NIXL_SSD_POOLING_UCX_GROUP_DEVICES").unwrap_or_default();
    let names: Vec<&str> = list.split(',').filter(|s| !s.is_empty()).collect();
    assert!(
        !names.is_empty(),
        "NIXL_SSD_POOLING_UCX_GROUP_DEVICES needs at least one device name"
    );
    names
        .chunks(2)
        .enumerate()
        .map(|(i, pair)| UcxGroupConfig {
            numa_node: i as i32,
            devices: pair.iter().map(|d| (*d).to_owned()).collect(),
        })
        .collect()
}

fn wait(agent: &SsdPoolingAgent, h: u64) -> TransferStatus {
    let t = Instant::now();
    loop {
        let s = agent.poll(h).unwrap();
        if s != TransferStatus::InProg || t.elapsed() > Duration::from_secs(30) {
            agent.release(h).unwrap();
            return s;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn agents_round_trip(pin_progress: bool) {
    let _g = serialize();
    let ucx = || UcxConfig {
        groups: devices_from_env(),
        pin_progress,
        ..Default::default()
    };
    let disk = std::env::temp_dir().join(format!("ssd_pooling-groups-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&disk);
    let owner = SsdPoolingAgent::new(AgentConfig {
        name: "grp-owner".into(),
        staging_slots: 4,
        staging_slot_bytes: 65536,
        ucx: ucx(),
        disks: vec![DiskConfig {
            device: DeviceConfig {
                device_id: 1,
                path: disk.to_string_lossy().into_owned(),
                allow_creation: true,
                capacity_bytes: 1 << 20,
                unit_bytes: 4096,
                ..Default::default()
            },
            numa_node: None,
        }],
        ..Default::default()
    })
    .expect("owner with explicit UCX groups");
    owner.register_memory(&[]).unwrap();
    let requester = SsdPoolingAgent::new(AgentConfig {
        name: "grp-requester".into(),
        staging_slots: 2,
        staging_slot_bytes: 65536,
        direct_receive: false,
        ucx: ucx(),
        ..Default::default()
    })
    .expect("requester with explicit UCX groups");
    let mut mem = vec![0u8; 8192 * 7].into_boxed_slice();
    let base = mem.as_mut_ptr() as u64;
    requester
        .register_memory(&[BufferDescriptor {
            address: base,
            length: mem.len() as u64,
            device_id: 0,
            numa_node: None,
        }])
        .unwrap();
    for a in [&owner, &requester] {
        assert!(is_composite(&a.info().transfer.unwrap().blob));
    }
    requester
        .add_peer(
            "grp-owner",
            PeerEndpoint {
                transfer: owner.info().transfer.unwrap(),
            },
        )
        .unwrap();
    owner
        .add_peer(
            "grp-requester",
            PeerEndpoint {
                transfer: requester.info().transfer.unwrap(),
            },
        )
        .unwrap();
    let t = Instant::now();
    while requester.get_peers().unwrap()["grp-owner"].state == "connecting"
        && t.elapsed() < Duration::from_secs(10)
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    let objects = || -> Vec<ObjectDescriptor> {
        (0..6u64)
            .map(|i| ObjectDescriptor {
                key: format!("g-{i}").into_bytes(),
                namespace: "ns".into(),
                buffer: Some(BufferDescriptor {
                    address: base + 8192 * i,
                    length: 6000,
                    device_id: 0,
                    numa_node: None,
                }),
                location_hints: vec!["grp-owner".into()],
            })
            .collect()
    };
    for i in 0..6usize {
        mem[8192 * i..8192 * i + 6000].fill(i as u8 + 1);
    }
    let h = requester.batch_store(&objects(), "").unwrap();
    assert_eq!(wait(&requester, h), TransferStatus::Success);
    mem.fill(0);
    let h = requester.batch_load(&objects(), "").unwrap();
    assert_eq!(wait(&requester, h), TransferStatus::Success);
    for i in 0..6usize {
        assert!(
            mem[8192 * i..8192 * i + 6000]
                .iter()
                .all(|&b| b == i as u8 + 1),
            "object {i}"
        );
    }
    drop(requester);
    drop(owner);
    let _ = std::fs::remove_file(&disk);
}

#[test]
#[ignore = "needs RDMA devices: NIXL_SSD_POOLING_UCX_GROUP_DEVICES=dev0,dev1,..., run with --ignored"]
fn agents_with_explicit_groups_pinned() {
    agents_round_trip(true);
}

#[test]
#[ignore = "needs RDMA devices: NIXL_SSD_POOLING_UCX_GROUP_DEVICES=dev0,dev1,..., run with --ignored"]
fn agents_with_explicit_groups_unpinned() {
    agents_round_trip(false);
}

#[test]
fn explicit_groups_without_rdma_transports_are_rejected() {
    let _g = serialize();
    let prev = std::env::var("UCX_TLS").ok();
    std::env::set_var("UCX_TLS", "tcp,self");
    let groups: Vec<UcxGroupConfig> = (0..4)
        .map(|i| UcxGroupConfig {
            numa_node: 0,
            devices: vec![format!("mlx5_{}", 2 * i), format!("mlx5_{}", 2 * i + 1)],
        })
        .collect();
    let r = SsdPoolingAgent::new(AgentConfig {
        name: "no-rdma".into(),
        ucx: UcxConfig {
            groups,
            ..Default::default()
        },
        ..Default::default()
    });
    match prev {
        Some(v) => std::env::set_var("UCX_TLS", v),
        None => std::env::remove_var("UCX_TLS"),
    }
    let err = r.err().expect("construction fails");
    // A runtime error, reported without a prefix.
    assert_eq!(err.kind(), ssd_pooling::error::ErrorKind::Runtime);
    assert_eq!(
        err.to_string(),
        "explicit ucx.groups require RDMA enabled by UCX_TLS"
    );
}

#[test]
fn default_policy_is_one_context_without_two_rdma_devices() {
    let _g = serialize();
    // Per-NIC discovery makes one context per accessible RDMA device: with at most one
    // device (and no UCX_NET_DEVICES list) the default is a single plain context. A host with
    // more devices legitimately groups, which this test does not cover.
    if std::fs::read_dir("/sys/class/infiniband").is_ok_and(|d| d.count() >= 2)
        || std::env::var_os("UCX_NET_DEVICES").is_some()
    {
        eprintln!("skipped: the host has two or more RDMA devices");
        return;
    }
    let a = SsdPoolingAgent::new(AgentConfig {
        name: "single".into(),
        ..Default::default()
    })
    .unwrap();
    a.register_memory(&[]).unwrap();
    assert!(!is_composite(&a.info().transfer.unwrap().blob));
}
