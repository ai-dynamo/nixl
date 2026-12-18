// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! UCX transport between two agents in one process.

mod peer_common;

use std::time::Duration;

use peer_common::{pattern, serialize, Node};
use ssd_pooling::peer::control::ControlConfig;
use ssd_pooling::transport::{ControlSend, RemoteRead, RemoteWrite};
use ssd_pooling::types::TransferMetadata;

fn raw_pair() -> (Node, Node) {
    let a = Node::start("A", false, ControlConfig::default());
    let b = Node::start("B", false, ControlConfig::default());
    (a, b)
}

fn write_of(a: &Node, b: &Node, off_a: usize, off_b: usize, len: usize) -> RemoteWrite {
    RemoteWrite {
        source: (a.addr + off_a) as u64,
        destination: (b.addr + off_b) as u64,
        length: len as u64,
    }
}

#[test]
fn write_then_read_round_trip() {
    let _g = serialize();
    let (a, b) = raw_pair();
    let data = pattern(65536, 3);
    a.write_buf(0, &data);
    let md = b.md.clone();
    let w = write_of(&a, &b, 0, 8192, data.len());
    assert!(a.run(move |h| async move { h.transfer.write("B", &md, &[w]).await }));
    assert_eq!(b.read_buf(8192, data.len()), data);

    // B's memory read by A into A's memory.
    let back = pattern(40000, 9);
    b.write_buf(100_000, &back);
    let md = b.md.clone();
    let r = RemoteRead {
        source: (b.addr + 100_000) as u64,
        destination: (a.addr + 1_000_000) as u64,
        length: back.len() as u64,
    };
    assert!(a.run(move |h| async move { h.transfer.read("B", &md, &[r]).await }));
    assert_eq!(a.read_buf(1_000_000, back.len()), back);
}

#[test]
fn contiguous_and_scattered_descriptors() {
    let _g = serialize();
    let (a, b) = raw_pair();
    let data = pattern(32 * 4096, 5);
    a.write_buf(0, &data);
    // 16 contiguous pieces (coalesced into one request), then a gap on the remote side.
    let mut ws: Vec<RemoteWrite> = (0..16)
        .map(|i| write_of(&a, &b, i * 4096, i * 4096, 4096))
        .collect();
    ws.extend((16..32).map(|i| write_of(&a, &b, i * 4096, 100_000 + i * 4096, 4096)));
    ws.push(RemoteWrite {
        source: a.addr as u64,
        destination: b.addr as u64,
        length: 0, // empty entries are ignored
    });
    let md = b.md.clone();
    assert!(a.run(move |h| async move { h.transfer.write("B", &md, &ws).await }));
    assert_eq!(b.read_buf(0, 16 * 4096), data[..16 * 4096]);
    assert_eq!(
        b.read_buf(100_000 + 16 * 4096, 16 * 4096),
        data[16 * 4096..]
    );
    // An empty list succeeds trivially.
    let md = b.md.clone();
    assert!(a.run(move |h| async move { h.transfer.write("B", &md, &[]).await }));
}

#[test]
fn failures_are_reported_not_panicked() {
    let _g = serialize();
    let (a, b) = raw_pair();
    // Another backend's metadata is refused.
    let wrong = TransferMetadata {
        backend: "OTHER".into(),
        blob: b.md.blob.clone(),
    };
    let w = write_of(&a, &b, 0, 0, 4096);
    assert!(!a.run(move |h| async move { h.transfer.write("B", &wrong, &[w]).await }));
    // Garbage metadata cannot be imported.
    let junk = TransferMetadata {
        backend: "UCX".into(),
        blob: vec![1, 2, 3],
    };
    assert!(!a.run(move |h| async move { h.transfer.write("B", &junk, &[w]).await }));
    // A destination outside the peer's registration cannot be addressed.
    let md = b.md.clone();
    let outside = RemoteWrite {
        source: a.addr as u64,
        destination: 0x1000,
        length: 64,
    };
    assert!(!a.run(move |h| async move { h.transfer.write("B", &md, &[outside]).await }));
    // The transport still works afterwards.
    let md = b.md.clone();
    assert!(a.run(move |h| async move { h.transfer.write("B", &md, &[w]).await }));
    // Overflowing ranges are refused up front.
    let md = b.md.clone();
    let overflow = RemoteWrite {
        source: u64::MAX - 2,
        destination: 0,
        length: 64,
    };
    assert!(!a.run(move |h| async move { h.transfer.write("B", &md, &[overflow]).await }));
}

#[test]
fn announced_metadata_change_is_reimported() {
    let _g = serialize();
    let (a, b) = raw_pair();
    let md1 = b.md.clone();
    // B registers another region; its new metadata covers it.
    let extra: &'static mut [u8] = Box::leak(vec![0u8; 65536].into_boxed_slice());
    let extra_addr = extra.as_ptr() as usize;
    let md2 = b.run(move |h| async move {
        h.transfer.register_memory(extra_addr, 65536).unwrap();
        h.transfer.local_metadata().unwrap()
    });
    assert_ne!(md1.blob, md2.blob);
    let data = pattern(8192, 1);
    a.write_buf(0, &data);
    let w1 = write_of(&a, &b, 0, 0, 8192);
    let to_extra = RemoteWrite {
        source: a.addr as u64,
        destination: extra_addr as u64,
        length: 8192,
    };
    let (m1, m2) = (md1.clone(), md2.clone());
    let (r1, r2, r3, r4) = a.run(move |h| async move {
        let r1 = h.transfer.write("B", &m1, &[w1]).await;
        // Not covered by the old metadata.
        let r2 = h.transfer.write("B", &m1, &[to_extra]).await;
        // New announcement: re-imported (no transfer is active), now it works.
        let r3 = h.transfer.write("B", &m2, &[to_extra]).await;
        let r4 = h.transfer.write("B", &m2, &[w1]).await;
        (r1, r2, r3, r4)
    });
    assert!(r1 && r3 && r4);
    assert!(!r2);
    // SAFETY: `extra` is leaked, so valid; the write completed.
    let got = unsafe { std::slice::from_raw_parts(extra_addr as *const u8, 8192) };
    assert_eq!(got, &data[..]);
}

#[test]
fn concurrent_writes_and_reads() {
    let _g = serialize();
    let (a, b) = raw_pair();
    let data = pattern(1 << 20, 7);
    a.write_buf(0, &data);
    let md = b.md.clone();
    let (a_addr, b_addr) = (a.addr, b.addr);
    let ok = a.run(move |h| async move {
        let mut tasks = Vec::new();
        for i in 0..8usize {
            let (t, md) = (h.transfer.clone(), md.clone());
            tasks.push(h.rt.spawn_local(async move {
                let w = RemoteWrite {
                    source: (a_addr + i * 131072) as u64,
                    destination: (b_addr + i * 131072) as u64,
                    length: 131072,
                };
                t.write("B", &md, &[w]).await
            }));
        }
        let mut ok = true;
        for t in tasks {
            ok &= t.await.unwrap();
        }
        ok
    });
    assert!(ok);
    assert_eq!(b.read_buf(0, data.len()), data);
    // Read it all back into a different range of A concurrently.
    let md = b.md.clone();
    let ok = a.run(move |h| async move {
        let mut tasks = Vec::new();
        for i in 0..8usize {
            let (t, md) = (h.transfer.clone(), md.clone());
            tasks.push(h.rt.spawn_local(async move {
                let r = RemoteRead {
                    source: (b_addr + i * 131072) as u64,
                    destination: (a_addr + (1 << 20) + i * 131072) as u64,
                    length: 131072,
                };
                t.read("B", &md, &[r]).await
            }));
        }
        let mut ok = true;
        for t in tasks {
            ok &= t.await.unwrap();
        }
        ok
    });
    assert!(ok);
    assert_eq!(a.read_buf(1 << 20, data.len()), data);
}

#[test]
fn control_notifications_carry_sender_and_bytes() {
    let _g = serialize();
    let (a, b) = raw_pair();
    let (tx, rx) = std::sync::mpsc::channel();
    b.run(move |h| async move {
        h.transfer.set_control_handler(Some(Box::new(move |n| {
            let _ = tx.send((n.sender, n.payload));
        })));
    });
    let md = b.md.clone();
    let msg = pattern(300, 2);
    let m2 = msg.clone();
    let r = a.run(move |h| async move {
        let r = h.transfer.send_control("B", &md, &m2, None).await;
        // An unusable backend fails.
        let wrong = TransferMetadata {
            backend: "X".into(),
            blob: vec![],
        };
        (r, h.transfer.send_control("B", &wrong, &m2, None).await)
    });
    assert_eq!(r.0, ControlSend::Sent);
    assert_eq!(r.1, ControlSend::Failed);
    let (sender, payload) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(sender.starts_with("A@inc-A-"), "sender {sender}");
    assert_eq!(payload, msg);
}
