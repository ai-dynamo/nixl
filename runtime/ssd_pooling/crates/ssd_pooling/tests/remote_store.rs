// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Remote stores: requester "R" pushes values to owner "O", which commits them to its disk.

mod remote_common;

use remote_common::{id, pair, pattern, serialize, NodeCfg, MIB};
use ssd_pooling::g3::types::Key;
use ssd_pooling::g3::LocalStorage;
use ssd_pooling::task::requester::api::{RemoteLoadItem, RemoteStatus, RemoteStoreItem};
use ssd_pooling::telemetry::Context;

#[test]
fn remote_store_then_local_load_on_owner() {
    let _g = serialize();
    let (r, o) = pair(NodeCfg::default(), NodeCfg::default());
    let sizes = [1usize, 4096, 5000, 100_000, MIB, 3 * MIB + 17];
    let mut off = 0;
    let mut items = Vec::new();
    for (i, s) in sizes.iter().enumerate() {
        r.buf.write(off, &pattern(*s, i));
        items.push(RemoteStoreItem {
            identity: id(&format!("s{i}")),
            address: r.buf.addr() + off,
            length: *s as u64,
            owner: "O".into(),
            ..Default::default()
        });
        off += s.div_ceil(4096) * 4096;
    }
    items.push(RemoteStoreItem {
        identity: id("nowhere"),
        address: r.buf.addr(),
        length: 10,
        owner: "ghost".into(),
        ..Default::default()
    });
    let res = r.run(move |h| async move { h.storer.store(items, &Context::default()).await });
    for (i, x) in res.iter().take(sizes.len()).enumerate() {
        assert_eq!(x.status, RemoteStatus::Success, "{i}");
        assert_eq!(x.owner.as_deref(), Some("O"));
    }
    assert_eq!(res[sizes.len()].status, RemoteStatus::Error);

    // The owner has them on disk: load locally into its buffer.
    let sizes2 = sizes;
    let ok = o.run(move |h| async move {
        use ssd_pooling::g3::Transfer;
        let g3 = h.g3.clone().unwrap();
        let mut off = 0usize;
        let transfers = sizes2
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let t = Transfer {
                    identity: Key::new("ns", format!("s{i}")),
                    device_id: 1,
                    registration: h.buf_token,
                    address: h.buf + off,
                    logical_bytes: *s as u64,
                    ..Default::default()
                };
                off += s.div_ceil(4096) * 4096;
                t
            })
            .collect();
        let r = g3.load(transfers).await;
        r.items
            .iter()
            .all(|s| *s == ssd_pooling::g3::types::Status::Success)
    });
    assert!(ok);
    let mut off = 0;
    for (i, s) in sizes.iter().enumerate() {
        assert_eq!(o.buf.read(off, *s), pattern(*s, i), "stored object {i}");
        off += s.div_ceil(4096) * 4096;
    }
}

#[test]
fn store_then_remote_load_back() {
    let _g = serialize();
    let cfg = NodeCfg {
        slots: 3,
        slot_bytes: MIB as u64,
        ..Default::default()
    };
    let (r, _o) = pair(cfg.clone(), cfg);
    let len = 4096;
    let n = 257; // 256 objects fit one slot; the last object needs another request.
    for i in 0..n {
        r.buf.write(i * len, &pattern(len, i));
    }
    let base = r.buf.addr();
    let items: Vec<_> = (0..n)
        .map(|i| RemoteStoreItem {
            identity: id(&format!("b{i}")),
            address: base + i * len,
            length: len as u64,
            owner: "O".into(),
            ..Default::default()
        })
        .collect();
    let res = r.run(move |h| async move { h.storer.store(items, &Context::default()).await });
    assert!(res.iter().all(|x| x.status == RemoteStatus::Success));
    // Overwrite the sources with zeros, load back.
    for i in 0..n {
        r.buf.write(i * len, &vec![0u8; len]);
    }
    let items: Vec<_> = (0..n)
        .map(|i| RemoteLoadItem {
            identity: id(&format!("b{i}")),
            address: base + i * len,
            length: len as u64,
            candidates: vec!["O".into()],
            ..Default::default()
        })
        .collect();
    let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
    for (i, x) in res.iter().enumerate() {
        assert_eq!(x.status, RemoteStatus::Success);
        assert_eq!(r.buf.read(i * len, len), pattern(len, i));
    }
}

/// The owner deadline counts from the receipt of the request: a request that already used
/// up its budget before serving started posts no READ and stores nothing (`Timeout`).
#[test]
fn expired_request_posts_no_read() {
    use ssd_pooling::peer::protocol::PeerStatus;
    use ssd_pooling::peer::protocol::{RemoteStoreObject, RemoteStoreRequest};
    use std::time::Duration;
    let _g = serialize();
    let (r, o) = pair(NodeCfg::default(), NodeCfg::default());
    r.buf.write(0, &pattern(8192, 3));
    let addr = r.buf.addr() as u64;
    let serve = |received_ago: Duration| {
        let req = RemoteStoreRequest {
            requester: "R".into(),
            objects: vec![RemoteStoreObject {
                identity: id("late"),
                address: addr,
                length: 8192,
                ..Default::default()
            }],
            timeout: Some(Duration::from_secs(1)),
            trace: Context::default(),
            received: tokio::time::Instant::now().checked_sub(received_ago),
        };
        o.run(move |h| async move { h.store_srv.unwrap().serve(req).await })
    };
    let late = serve(Duration::from_secs(30));
    assert_eq!(late.status, PeerStatus::Success);
    assert_eq!(late.results, vec![PeerStatus::Timeout]);
    let stored = o.run(|h| async move { h.g3.unwrap().locate(&[Key::new("ns", "late")]) });
    assert!(stored[0].is_empty(), "an expired store commits nothing");
    // Control: the same request received just now is stored.
    let fresh = serve(Duration::ZERO);
    assert_eq!(fresh.results, vec![PeerStatus::Success]);
}

/// The owner decides about identities it already holds: the same length again succeeds, another
/// length is an error and names no owner.
#[test]
fn owner_decides_about_existing_identities() {
    let _g = serialize();
    let (r, _o) = pair(NodeCfg::default(), NodeCfg::default());
    r.buf.write(0, &pattern(8192, 3));
    let base = r.buf.addr();
    let store = |reqs: Vec<(&'static str, u64)>| {
        let items: Vec<_> = reqs
            .into_iter()
            .map(|(k, len)| RemoteStoreItem {
                identity: id(k),
                address: base,
                length: len,
                owner: "O".into(),
                ..Default::default()
            })
            .collect();
        r.run(move |h| async move { h.storer.store(items, &Context::default()).await })
    };
    assert_eq!(store(vec![("same", 4096)])[0].status, RemoteStatus::Success);
    let again = store(vec![("same", 4096), ("other", 4096)]);
    assert!(again.iter().all(|x| x.status == RemoteStatus::Success));
    let longer = store(vec![("same", 8192)]);
    assert_eq!(longer[0].status, RemoteStatus::Error);
    assert_eq!(longer[0].owner, None);
}

/// An owner without disks answers a store with an error.
#[test]
fn diskless_owner_answers_a_store_with_an_error() {
    let _g = serialize();
    let own = NodeCfg {
        disk: false,
        ..Default::default()
    };
    let (r, _o) = pair(NodeCfg::default(), own);
    r.buf.write(0, &pattern(4096, 4));
    let items = vec![RemoteStoreItem {
        identity: id("nodisk"),
        address: r.buf.addr(),
        length: 4096,
        owner: "O".into(),
        ..Default::default()
    }];
    let res = r.run(move |h| async move { h.storer.store(items, &Context::default()).await });
    assert_eq!(res[0].status, RemoteStatus::Error);
    assert_eq!(res[0].owner, None);
}
