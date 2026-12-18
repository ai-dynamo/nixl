// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Sixteen agents in one process:
//! one requester, seven holders of a key and eight agents without it, every request in flight at
//! the same time over the peer RPC. Slow phase (`slow_` prefix, see docs/testing.md).

mod peer_common;

use std::time::Duration;

use peer_common::{id, serialize, Node};
use ssd_pooling::peer::control::ControlConfig;
use ssd_pooling::telemetry::Context;
use ssd_pooling::types::QueryStatus;

fn wait_all(nodes: &[(&str, &Node)], peers: &[&str]) {
    for (name, n) in nodes {
        for p in peers {
            if p != name {
                n.wait_state(p, "connected", Duration::from_secs(30));
            }
        }
    }
}

#[test]
fn slow_sixteen_agents_resolve_exists_over_p2p() {
    let _g = serialize();
    let holder_names: Vec<String> = (0..7).map(|i| format!("holder-{i}")).collect();
    let empty_names: Vec<String> = (0..8).map(|i| format!("empty-{i}")).collect();
    let cfg = ControlConfig::default();
    let requester = Node::start("requester", true, cfg);
    let holders: Vec<Node> = holder_names
        .iter()
        .map(|n| Node::start(n, true, cfg))
        .collect();
    let empties: Vec<Node> = empty_names
        .iter()
        .map(|n| Node::start(n, true, cfg))
        .collect();
    for h in &holders {
        h.run(|h| async move {
            h.fake
                .values
                .borrow_mut()
                .insert(id("stored"), vec![1, 2, 3]);
        });
    }
    let peers: Vec<&Node> = holders.iter().chain(empties.iter()).collect();
    // The requester knows all 15 peers; the 14 others also know holder-1 (requests and replies
    // are notifications, so both sides of a pair need the other's metadata).
    let hub = &holders[1];
    for p in &peers {
        requester.add_peer(p);
        p.add_peer(&requester);
        if p.name != hub.name {
            p.add_peer(hub);
            hub.add_peer(p);
        }
    }
    let names: Vec<&str> = peers.iter().map(|p| p.name.as_str()).collect();
    wait_all(&[("requester", &requester)], &names);
    for p in peers.iter().filter(|p| p.name != hub.name) {
        p.wait_state(&hub.name, "connected", Duration::from_secs(30));
    }

    // Fan-out: all 15 peers asked at the same time about a stored, a missing and a foreign key.
    let res = requester.run({
        let names: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        move |h| async move {
            let rpc = h.rpc.unwrap();
            let ids = [
                id("stored"),
                id("missing-key"),
                ("other".to_owned(), b"stored".to_vec()),
            ];
            let futs: Vec<_> = names
                .iter()
                .map(|n| {
                    let rpc = rpc.clone();
                    let (n, ids) = (n.clone(), ids.clone());
                    tokio::task::spawn_local(async move {
                        (n.clone(), rpc.exists(&n, &ids, &Context::default()).await)
                    })
                })
                .collect();
            let mut out = Vec::new();
            for f in futs {
                out.push(f.await.unwrap());
            }
            out
        }
    });
    assert_eq!(res.len(), 15);
    for (name, r) in res {
        let got = r.unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let holds = name.starts_with("holder-");
        let first = if holds {
            QueryStatus::Success
        } else {
            QueryStatus::NotFound
        };
        assert_eq!(
            got,
            vec![first, QueryStatus::NotFound, QueryStatus::NotFound],
            "{name}"
        );
    }

    // Fan-in: the 14 other agents ask holder-1 at the same time.
    let hub_name = hub.name.clone();
    std::thread::scope(|s| {
        let joins: Vec<_> = peers
            .iter()
            .filter(|p| p.name != hub_name)
            .map(|p| {
                let hub_name = hub_name.clone();
                s.spawn(move || {
                    p.run(move |h| async move {
                        h.rpc
                            .unwrap()
                            .exists(&hub_name, &[id("stored")], &Context::default())
                            .await
                    })
                })
            })
            .collect();
        assert_eq!(joins.len(), 14);
        for j in joins {
            assert_eq!(j.join().unwrap().unwrap(), vec![QueryStatus::Success]);
        }
    });

    // An agent that is not a peer is not asked at all.
    let r = requester.run(|h| async move {
        h.rpc
            .unwrap()
            .exists("ghost", &[id("stored")], &Context::default())
            .await
    });
    assert!(r.is_err());
}
