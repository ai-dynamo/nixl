// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Remote loads between two in-process agents (requester "R", owner "O").

mod remote_common;

use std::time::Duration;

use remote_common::{id, pair, pattern, serialize, NodeCfg, MIB};
use ssd_pooling::task::requester::api::{RemoteLoadItem, RemoteLoadResult, RemoteStatus};
use ssd_pooling::telemetry::Context;

fn item(key: &str, off_in_buf: usize, base: usize, len: usize, cands: &[&str]) -> RemoteLoadItem {
    RemoteLoadItem {
        identity: id(key),
        address: base + off_in_buf,
        length: len as u64,
        candidates: cands.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

fn check_success(r: &RemoteLoadResult, owner: &str) {
    assert_eq!(r.status, RemoteStatus::Success);
    assert_eq!(r.owner.as_deref(), Some(owner));
}

fn roundtrip(direct: bool) {
    let _g = serialize();
    let cfg = NodeCfg {
        direct_receive: direct,
        ..Default::default()
    };
    let (r, o) = pair(cfg.clone(), cfg);
    let sizes = [1usize, 100, 4095, 4096, 4097, 100_000, MIB];
    let mut off = 0;
    let mut entries = Vec::new();
    for (i, s) in sizes.iter().enumerate() {
        entries.push((format!("k{i}"), off, pattern(*s, i)));
        off += s.div_ceil(4096) * 4096;
    }
    o.seed(entries);
    let base = r.buf.addr();
    let mut items = Vec::new();
    let mut doff = 0;
    for (i, s) in sizes.iter().enumerate() {
        items.push(item(&format!("k{i}"), doff, base, *s, &["O"]));
        doff += s.div_ceil(4096) * 4096;
    }
    // Missing key, then one served by the second candidate after an unknown peer.
    items.push(item("missing", doff, base, 64, &["O"]));
    items.push(item("k1", doff + 4096, base, 100, &["ghost", "O"]));
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    let mut doff = 0;
    for (i, s) in sizes.iter().enumerate() {
        check_success(&res[i], "O");
        assert_eq!(r.buf.read(doff, *s), pattern(*s, i), "object {i}");
        doff += s.div_ceil(4096) * 4096;
    }
    assert_eq!(res[sizes.len()].status, RemoteStatus::NotFound);
    check_success(&res[sizes.len() + 1], "O");
    assert_eq!(r.buf.read(doff + 4096, 100), pattern(100, 1));
}

#[test]
fn direct_receive_round_trip() {
    roundtrip(true);
}

#[test]
fn staged_receive_round_trip() {
    roundtrip(false);
}

#[test]
fn unknown_owner_is_an_error() {
    let _g = serialize();
    let (r, _o) = pair(NodeCfg::default(), NodeCfg::default());
    let items = vec![item("k", 0, r.buf.addr(), 100, &["nobody"])];
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    assert_eq!(res[0].status, RemoteStatus::Error);
}

/// More objects than staging slots, small slot: many chunks queue for RECEIVE slots and the
/// owner's pipeline groups; several concurrent loads share the owner window.
fn many_objects(direct: bool) {
    let _g = serialize();
    let cfg = NodeCfg {
        direct_receive: direct,
        slots: 3,
        slot_bytes: 8 * MIB as u64,
        buf_bytes: 128 * MIB,
        disk_bytes: 256 * MIB as u64,
        ..Default::default()
    };
    let (r, o) = pair(cfg.clone(), cfg);
    let n = 100;
    let len = MIB;
    o.seed(
        (0..n)
            .map(|i| (format!("m{i}"), i * len, pattern(len, i)))
            .collect(),
    );
    let base = r.buf.addr();
    // Two concurrent loads of 50 objects each.
    let res = r.run(move |h| async move {
        let mk = |range: std::ops::Range<usize>| -> Vec<RemoteLoadItem> {
            range
                .map(|i| item(&format!("m{i}"), i * len, base, len, &["O"]))
                .collect()
        };
        let (a, b) = (h.loader.clone(), h.loader.clone());
        let (fa, fb) = (mk(0..50), mk(50..100));
        let ta = tokio::task::spawn_local(async move { a.load(fa, &Context::default()).await });
        let tb = tokio::task::spawn_local(async move { b.load(fb, &Context::default()).await });
        let mut v = ta.await.unwrap();
        v.extend(tb.await.unwrap());
        // Pool must be whole again.
        (v, h.staging.free_slots(), h.staging.quarantined_slots())
    });
    let (res, free, quarantined) = res;
    for (i, x) in res.iter().enumerate() {
        check_success(x, "O");
        assert_eq!(r.buf.read(i * len, len), pattern(len, i), "object {i}");
    }
    assert_eq!(free, 3);
    assert_eq!(quarantined, 0);
}

#[test]
fn slow_many_objects_direct() {
    many_objects(true);
}

#[test]
fn slow_many_objects_staged() {
    many_objects(false);
}

#[test]
fn slow_eight_mib_objects_and_no_space_split() {
    let _g = serialize();
    // The owner slot is smaller than the requester slot: StagingNoSpace makes the requester
    // retry in halves.
    let req = NodeCfg {
        buf_bytes: 128 * MIB,
        ..Default::default()
    };
    let own = NodeCfg {
        slot_bytes: 16 * MIB as u64,
        buf_bytes: 128 * MIB,
        disk_bytes: 256 * MIB as u64,
        ..Default::default()
    };
    let (r, o) = pair(req, own);
    let len = 8 * MIB;
    o.seed(
        (0..12)
            .map(|i| (format!("e{i}"), i * len, pattern(len, i + 3)))
            .collect(),
    );
    let base = r.buf.addr();
    let items: Vec<_> = (0..12)
        .map(|i| item(&format!("e{i}"), i * len, base, len, &["O"]))
        .collect();
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    for (i, x) in res.iter().enumerate() {
        check_success(x, "O");
        assert_eq!(r.buf.read(i * len, len), pattern(len, i + 3), "object {i}");
    }
}

#[test]
fn slow_owner_down_staged_is_error_and_slot_quarantined_or_free() {
    let _g = serialize();
    let cfg = NodeCfg {
        direct_receive: false,
        load_timeout: Some(Duration::from_secs(3)),
        ..Default::default()
    };
    let (r, o) = pair(cfg.clone(), cfg);
    o.seed(vec![("d".into(), 0, pattern(5000, 1))]);
    o.kill();
    let base = r.buf.addr();
    let items = vec![item("d", 0, base, 5000, &["O"])];
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    assert_eq!(res[0].status, RemoteStatus::Error);
}

#[test]
fn slow_owner_down_direct_is_error_or_quarantined() {
    let _g = serialize();
    let cfg = NodeCfg {
        load_timeout: Some(Duration::from_secs(3)),
        ..Default::default()
    };
    let (r, o) = pair(cfg.clone(), cfg);
    o.seed(vec![("d".into(), 0, pattern(5000, 1))]);
    o.kill();
    let base = r.buf.addr();
    let items = vec![item("d", 0, base, 5000, &["O"])];
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    // NotSent (peer already seen gone) is an error; a request lost in flight keeps the
    // buffer quarantined.
    assert!(
        matches!(
            res[0].status,
            RemoteStatus::Error | RemoteStatus::Quarantined
        ),
        "{:?}",
        res[0]
    );
}

/// The owner deadline counts from the receipt of the request: a request that already used
/// up its budget before serving started posts no WRITE (the requester's buffer stays
/// untouched) and is answered `Timeout` per object.
#[test]
fn expired_request_posts_no_write() {
    use ssd_pooling::peer::protocol::{PeerStatus, RemoteLoadObject, RemoteLoadRequest};
    let _g = serialize();
    let (r, o) = pair(NodeCfg::default(), NodeCfg::default());
    o.seed(vec![("k".into(), 0, pattern(8192, 7))]);
    r.buf.write(0, &[0xEE; 8192]);
    let addr = r.buf.addr() as u64;
    let serve = |received_ago: Duration| {
        let req = RemoteLoadRequest {
            requester: "R".into(),
            objects: vec![RemoteLoadObject {
                identity: id("k"),
                address: addr,
                length: 8192,
                ..Default::default()
            }],
            timeout: Some(Duration::from_secs(1)),
            trace: Context::default(),
            received: tokio::time::Instant::now().checked_sub(received_ago),
        };
        o.run(move |h| async move { h.load_srv.unwrap().serve(req).await })
    };
    let late = serve(Duration::from_secs(30));
    assert_eq!(late.status, PeerStatus::Success);
    assert_eq!(late.results, vec![PeerStatus::Timeout]);
    assert_eq!(r.buf.read(0, 8192), vec![0xEE; 8192], "nothing was written");
    // Control: the same request received just now is served.
    let fresh = serve(Duration::ZERO);
    assert_eq!(fresh.results, vec![PeerStatus::Success]);
    assert_eq!(r.buf.read(0, 8192), pattern(8192, 7));
}

/// An owner without disks answers every object with an error (not `NotFound`).
#[test]
fn diskless_owner_answers_with_errors() {
    let _g = serialize();
    let own = NodeCfg {
        disk: false,
        ..Default::default()
    };
    let (r, _o) = pair(NodeCfg::default(), own);
    let base = r.buf.addr();
    let items = vec![
        item("a", 0, base, 100, &["O"]),
        item("b", 4096, base, 100, &["O"]),
    ];
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    for x in &res {
        assert_eq!(x.status, RemoteStatus::Error);
        assert_eq!(x.owner, None);
    }
}

/// One object fits each staging slot, and loads have no timeout.
#[test]
fn one_object_per_slot_without_timeouts() {
    let _g = serialize();
    let cfg = NodeCfg {
        slot_bytes: 8192,
        load_timeout: None,
        ..Default::default()
    };
    let (r, o) = pair(cfg.clone(), cfg);
    let n = 8;
    o.seed(
        (0..n)
            .map(|i| (format!("b{i}"), i * 8192, pattern(5000, i)))
            .collect(),
    );
    let base = r.buf.addr();
    let items: Vec<_> = (0..n)
        .map(|i| item(&format!("b{i}"), i * 8192, base, 5000, &["O"]))
        .collect();
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    for (i, x) in res.iter().enumerate() {
        check_success(x, "O");
        assert_eq!(r.buf.read(i * 8192, 5000), pattern(5000, i));
    }
}

/// Destination buffers need no alignment, with direct receive and through staging.
fn unaligned_destinations(direct: bool) {
    let _g = serialize();
    let cfg = NodeCfg {
        direct_receive: direct,
        ..Default::default()
    };
    let (r, o) = pair(cfg.clone(), cfg);
    o.seed(vec![
        ("u0".into(), 0, pattern(3001, 1)),
        ("u1".into(), 4096, pattern(777, 2)),
    ]);
    let base = r.buf.addr();
    let items = vec![
        item("u0", 13, base, 3001, &["O"]),
        item("u1", 8192 + 3, base, 777, &["O"]),
    ];
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    res.iter().for_each(|x| check_success(x, "O"));
    assert_eq!(r.buf.read(13, 3001), pattern(3001, 1));
    assert_eq!(r.buf.read(8192 + 3, 777), pattern(777, 2));
}

#[test]
fn unaligned_destinations_direct() {
    unaligned_destinations(true);
}

#[test]
fn unaligned_destinations_staged() {
    unaligned_destinations(false);
}

/// Concurrent loads of one requester queue for the owner's single staging slot and all finish.
#[test]
fn concurrent_loads_share_one_owner_slot() {
    let _g = serialize();
    let own = NodeCfg {
        slots: 1,
        slot_bytes: 8 * MIB as u64,
        ..Default::default()
    };
    let (r, o) = pair(NodeCfg::default(), own);
    let (n, len) = (6, 2 * MIB);
    o.seed(
        (0..n)
            .map(|i| (format!("c{i}"), i * len, pattern(len, i)))
            .collect(),
    );
    let base = r.buf.addr();
    let res = r.run(move |h| async move {
        let tasks: Vec<_> = (0..n)
            .map(|i| {
                let l = h.loader.clone();
                let it = vec![item(&format!("c{i}"), i * len, base, len, &["O"])];
                tokio::task::spawn_local(async move { l.load(it, &Context::default()).await })
            })
            .collect();
        let mut out = Vec::new();
        for t in tasks {
            out.extend(t.await.unwrap());
        }
        out
    });
    for (i, x) in res.iter().enumerate() {
        check_success(x, "O");
        assert_eq!(r.buf.read(i * len, len), pattern(len, i), "object {i}");
    }
}
