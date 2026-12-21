// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed peer RPCs between agents in one process: HELLO, exists, load (owner WRITEs into the
//! requester), store (owner READs), errors and timeouts.

mod peer_common;

use std::time::Duration;

use peer_common::{id, pair, pattern, serialize, Node};
use ssd_pooling::peer::control::{ControlConfig, RequestError};
use ssd_pooling::peer::protocol::{Delivery, PeerStatus, RemoteLoadObject, RemoteLoadRequest};
use ssd_pooling::peer::protocol::{RemoteStoreObject, RemoteStoreRequest};
use ssd_pooling::telemetry::Context;
use ssd_pooling::types::QueryStatus;

fn put(n: &Node, key: &str, v: Vec<u8>) {
    let k = id(key);
    n.run(move |h| async move {
        h.fake.values.borrow_mut().insert(k, v);
    });
}

fn load_req(a: &Node, items: &[(&str, usize, u64)]) -> RemoteLoadRequest {
    RemoteLoadRequest {
        requester: "A".into(),
        objects: items
            .iter()
            .map(|(k, off, len)| RemoteLoadObject {
                identity: id(k),
                address: (a.addr + off) as u64,
                length: *len,
                ..Default::default()
            })
            .collect(),
        timeout: Some(Duration::from_secs(5)),
        trace: Context::default(),
        received: None,
    }
}

#[test]
fn hello_connects_both_sides_and_pool_reports_states() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    let peers = a.run(|h| async move { h.pool.get_peers().unwrap() });
    assert_eq!(peers["B"].state, "connected");
    assert_eq!(peers["B"].endpoint, b.endpoint());
    let cp = a.run(|h| async move { h.control.unwrap().connected_peers() });
    assert_eq!(cp, vec!["B".to_owned()]);
    assert_eq!(b.state_of("A"), "connected");
    // Unknown peers are "connecting" and requests to them were never sent.
    assert_eq!(a.state_of("nobody"), "connecting");
    let r = a.run(|h| async move {
        h.rpc
            .unwrap()
            .exists("nobody", &[id("k")], &Context::default())
            .await
    });
    assert!(matches!(r, Err(RequestError::NotSent(_))));
}

#[test]
fn exists_rpc() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    put(&b, "present", vec![1; 10]);
    let ids = vec![id("present"), id("absent")];
    let r = a
        .run(move |h| async move { h.rpc.unwrap().exists("B", &ids, &Context::default()).await })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success, QueryStatus::NotFound]);
    // An invalid identity is answered INVALID_INPUT, which maps to ERROR.
    let ids = vec![id("present"), ("bad ns!".to_owned(), b"k".to_vec())];
    let r = a
        .run(move |h| async move { h.rpc.unwrap().exists("B", &ids, &Context::default()).await })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success, QueryStatus::Error]);
    // Handler failure -> IO_ERROR -> ERROR for all.
    b.run(|h| async move { h.fake.fail.set(true) });
    let r = a
        .run(move |h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("present")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Error]);
    // Both sides can ask.
    b.run(|h| async move { h.fake.fail.set(false) });
    put(&a, "mine", vec![2; 4]);
    let r = b
        .run(move |h| async move {
            h.rpc
                .unwrap()
                .exists("A", &[id("mine")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success]);
}

#[test]
fn delete_rpc_acknowledges_after_the_owner_removed_the_key() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    put(&b, "present", vec![1; 10]);
    put(&b, "other", vec![2; 10]);
    let ids = vec![id("present"), id("absent")];
    let r = a
        .run(move |h| async move { h.rpc.unwrap().delete("B", &ids, &Context::default()).await })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success, QueryStatus::NotFound]);
    // The owner no longer has the key; a repeated delete finds nothing.
    let r = a
        .run(move |h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("present"), id("other")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::NotFound, QueryStatus::Success]);
    let r = a
        .run(move |h| async move {
            h.rpc
                .unwrap()
                .delete("B", &[id("present")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::NotFound]);
    assert_eq!(b.run(|h| async move { h.fake.delete_calls.get() }), 2);
    // An invalid identity is answered INVALID_INPUT (ERROR) and nothing is deleted for it.
    let ids = vec![id("other"), ("bad ns!".to_owned(), b"k".to_vec())];
    let r = a
        .run(move |h| async move { h.rpc.unwrap().delete("B", &ids, &Context::default()).await })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success, QueryStatus::Error]);
    // A failing owner is ERROR for every key; a peer that is not known is not sent to.
    put(&b, "again", vec![3; 4]);
    b.run(|h| async move { h.fake.fail.set(true) });
    let r = a
        .run(move |h| async move {
            h.rpc
                .unwrap()
                .delete("B", &[id("again")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Error]);
    let r = a.run(|h| async move {
        h.rpc
            .unwrap()
            .delete("nobody", &[id("k")], &Context::default())
            .await
    });
    assert!(matches!(r, Err(RequestError::NotSent(_))));
    // Both sides can ask.
    b.run(|h| async move { h.fake.fail.set(false) });
    put(&a, "mine", vec![2; 4]);
    let r = b
        .run(move |h| async move {
            h.rpc
                .unwrap()
                .delete("A", &[id("mine")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success]);
}

#[test]
fn delete_splits_at_wire_count_and_preserves_order() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    put(&b, "present", vec![1]);
    let n = u16::MAX as usize + 2;
    // Every even identity is the one present key, which the first of them deletes.
    let ids = (0..n)
        .map(|i| id(if i % 2 == 0 { "present" } else { "absent" }))
        .collect::<Vec<_>>();
    let results = a
        .run(move |h| async move { h.rpc.unwrap().delete("B", &ids, &Context::default()).await })
        .unwrap();
    assert_eq!(results.len(), n);
    assert_eq!(b.run(|h| async move { h.fake.delete_calls.get() }), 2);
    assert!(results.iter().all(|s| *s != QueryStatus::Error));
}

#[test]
fn exists_splits_at_wire_count_and_preserves_order() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    put(&b, "present", vec![1]);
    let n = u16::MAX as usize + 2;
    let ids = (0..n)
        .map(|i| id(if i % 2 == 0 { "present" } else { "absent" }))
        .collect::<Vec<_>>();
    let results = a
        .run(move |h| async move { h.rpc.unwrap().exists("B", &ids, &Context::default()).await })
        .unwrap();
    assert_eq!(results.len(), n);
    for (i, status) in results.into_iter().enumerate() {
        assert_eq!(
            status,
            if i % 2 == 0 {
                QueryStatus::Success
            } else {
                QueryStatus::NotFound
            }
        );
    }
    assert_eq!(b.run(|h| async move { h.fake.exists_calls.get() }), 2);
}

#[test]
fn load_rpc_owner_writes_into_requester() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    let (v1, v2, v3) = (pattern(10_000, 1), pattern(4096, 2), pattern(65_536, 3));
    put(&b, "k1", v1.clone());
    put(&b, "k2", v2.clone());
    put(&b, "k3", v3.clone());
    // k1/k2 land back to back (one coalesced WRITE), k3 elsewhere, "gone" does not exist.
    let req = load_req(
        &a,
        &[
            ("k1", 0, 10_000),
            ("k2", 10_000, 4096),
            ("gone", 20_000, 100),
            ("k3", 100_000, 65_536),
        ],
    );
    let out = a.run(move |h| async move { h.rpc.unwrap().remote_load("B", &req, None).await });
    assert_eq!(out.delivery, Delivery::Replied);
    assert_eq!(out.reply.status, PeerStatus::Success);
    assert_eq!(
        out.reply.results,
        vec![
            PeerStatus::Success,
            PeerStatus::Success,
            PeerStatus::NotFound,
            PeerStatus::Success
        ]
    );
    assert_eq!(a.read_buf(0, 10_000), v1);
    assert_eq!(a.read_buf(10_000, 4096), v2);
    assert_eq!(a.read_buf(100_000, 65_536), v3);

    // Wrong length -> InvalidInput for that object only.
    let req = load_req(&a, &[("k2", 200_000, 99)]);
    let out = a.run(move |h| async move { h.rpc.unwrap().remote_load("B", &req, None).await });
    assert_eq!(out.reply.results, vec![PeerStatus::InvalidInput]);

    // A malformed request is rejected by the dispatcher before the handler runs.
    let mut req = load_req(&a, &[("k2", 200_000, 4096)]);
    req.objects[0].address = 0;
    let out = a.run(move |h| async move { h.rpc.unwrap().remote_load("B", &req, None).await });
    assert_eq!(out.delivery, Delivery::Replied);
    assert_eq!(out.reply.status, PeerStatus::InvalidInput);
    assert!(out.reply.results.is_empty());
    assert_eq!(b.run(|h| async move { h.fake.load_calls.get() }), 2);

    // Handler failure -> IO_ERROR.
    b.run(|h| async move { h.fake.fail.set(true) });
    let req = load_req(&a, &[("k2", 200_000, 4096)]);
    let out = a.run(move |h| async move { h.rpc.unwrap().remote_load("B", &req, None).await });
    assert_eq!(out.delivery, Delivery::Replied);
    assert_eq!(out.reply.status, PeerStatus::IoError);
}

#[test]
fn store_rpc_owner_reads_from_requester() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    let (v1, v2) = (pattern(12_345, 4), pattern(5000, 5));
    a.write_buf(0, &v1);
    a.write_buf(12_345, &v2);
    let req = RemoteStoreRequest {
        requester: "A".into(),
        objects: vec![
            RemoteStoreObject {
                identity: id("s1"),
                address: a.addr as u64,
                length: 12_345,
                ..Default::default()
            },
            RemoteStoreObject {
                identity: id("s2"),
                address: (a.addr + 12_345) as u64,
                length: 5000,
                ..Default::default()
            },
        ],
        timeout: Some(Duration::from_secs(5)),
        trace: Context::default(),
        received: None,
    };
    let out = a.run(move |h| async move { h.rpc.unwrap().remote_store("B", &req, None).await });
    assert_eq!(out.delivery, Delivery::Replied);
    assert_eq!(out.reply.status, PeerStatus::Success);
    assert_eq!(out.reply.results, vec![PeerStatus::Success; 2]);
    let (g1, g2) = b.run(|h| async move {
        let v = h.fake.values.borrow();
        (v[&id("s1")].clone(), v[&id("s2")].clone())
    });
    assert_eq!((g1, g2), (v1, v2));
}

#[test]
fn timeouts_and_late_replies() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    put(&b, "k", pattern(4096, 6));
    b.run(|h| async move { h.fake.delay.set(Duration::from_millis(600)) });
    // exists: the reply deadline fails the request; the peer is still fine.
    let r = a.run(|h| async move {
        h.rpc
            .unwrap()
            .exists_with_timeout(
                "B",
                &[id("k")],
                &Context::default(),
                Some(Duration::from_millis(100)),
            )
            .await
    });
    assert!(matches!(r, Err(RequestError::NoReply(_))), "{r:?}");
    // load: sent but no reply in time -> Uncertain (the owner may still write).
    let req = load_req(&a, &[("k", 0, 4096)]);
    let out = a.run(move |h| async move {
        h.rpc
            .unwrap()
            .remote_load("B", &req, Some(Duration::from_millis(100)))
            .await
    });
    assert_eq!(out.delivery, Delivery::Uncertain);
    assert_eq!(out.reply.status, PeerStatus::IoError);
    // store likewise.
    let sreq = RemoteStoreRequest {
        requester: "A".into(),
        objects: vec![RemoteStoreObject {
            identity: id("x"),
            address: a.addr as u64,
            length: 16,
            ..Default::default()
        }],
        timeout: None,
        trace: Context::default(),
        received: None,
    };
    let out = a.run(move |h| async move {
        h.rpc
            .unwrap()
            .remote_store("B", &sreq, Some(Duration::from_millis(100)))
            .await
    });
    assert_eq!(out.delivery, Delivery::Uncertain);
    // Late replies are dropped and a later request works.
    std::thread::sleep(Duration::from_millis(900));
    b.run(|h| async move { h.fake.delay.set(Duration::ZERO) });
    let r = a
        .run(|h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("k")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success]);
    assert_eq!(a.state_of("B"), "connected");
}

#[test]
fn three_agents_concurrent_requests() {
    let _g = serialize();
    let a = Node::start("A", true, ControlConfig::default());
    let b = Node::start("B", true, ControlConfig::default());
    let c = Node::start("C", true, ControlConfig::default());
    for (x, y) in [(&a, &b), (&a, &c), (&b, &a), (&b, &c), (&c, &a), (&c, &b)] {
        x.add_peer(y);
    }
    for (x, ys) in [(&a, ["B", "C"]), (&b, ["A", "C"]), (&c, ["A", "B"])] {
        for y in ys {
            x.wait_state(y, "connected", Duration::from_secs(5));
        }
    }
    let (vb, vc) = (pattern(30_000, 8), pattern(50_000, 9));
    put(&b, "kb", vb.clone());
    put(&c, "kc", vc.clone());
    let (ra, rb) = (
        load_req(&a, &[("kb", 0, 30_000)]),
        load_req(&a, &[("kc", 100_000, 50_000)]),
    );
    let (oa, ob) = a.run(move |h| async move {
        let rpc = h.rpc.unwrap();
        let (r1, r2) = (rpc.clone(), rpc.clone());
        let t1 =
            h.rt.spawn_local(async move { r1.remote_load("B", &ra, None).await });
        let t2 =
            h.rt.spawn_local(async move { r2.remote_load("C", &rb, None).await });
        (t1.await.unwrap(), t2.await.unwrap())
    });
    assert_eq!(oa.reply.results, vec![PeerStatus::Success]);
    assert_eq!(ob.reply.results, vec![PeerStatus::Success]);
    assert_eq!(a.read_buf(0, 30_000), vb);
    assert_eq!(a.read_buf(100_000, 50_000), vc);
    // C asks B whether it has what A loaded from B (nothing) and B asks C.
    let r = c
        .run(|h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("kb"), id("kc")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::Success, QueryStatus::NotFound]);
}
