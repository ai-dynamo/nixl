// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Control channel behaviour: HELLO refusals, PING / gone, peer removal and metadata change,
//! and the serving side's answers (NOT_READY, BUSY, dropped spoofs).

mod peer_common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

use peer_common::{id, pair, serialize, Node};
use ssd_pooling::peer::control::{ControlConfig, RequestError};
use ssd_pooling::peer::protocol::PeerStatus;
use ssd_pooling::peer::wire::{self, Body, Header, HelloStatus, Opcode};
use ssd_pooling::telemetry::Context;
use ssd_pooling::types::QueryStatus;

fn fast() -> ControlConfig {
    ControlConfig {
        ping_after: Duration::from_millis(100),
        ping_timeout: Duration::from_millis(500),
        ..Default::default()
    }
}

#[test]
fn version_mismatch_makes_the_peer_unusable_on_both_sides() {
    let _g = serialize();
    let a = Node::start(
        "A",
        true,
        ControlConfig {
            version: 1,
            ..Default::default()
        },
    );
    let b = Node::start("B", true, ControlConfig::default());
    a.add_peer(&b);
    b.add_peer(&a);
    a.wait_state("B", "failed", Duration::from_secs(5));
    b.wait_state("A", "failed", Duration::from_secs(5));
    let r = a.run(|h| async move {
        h.rpc
            .unwrap()
            .exists("B", &[id("k")], &Context::default())
            .await
    });
    match r {
        Err(RequestError::NotSent(m)) => {
            assert!(
                m.contains("protocol v2") && m.contains("upgrade this node"),
                "{m}"
            );
        }
        other => panic!("{other:?}"),
    }
    let r = b.run(|h| async move {
        h.rpc
            .unwrap()
            .exists("A", &[id("k")], &Context::default())
            .await
    });
    match r {
        Err(RequestError::NotSent(m)) => {
            assert!(
                m.contains("protocol v1") && !m.contains("upgrade this node"),
                "{m}"
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn hello_for_another_name_is_refused() {
    let _g = serialize();
    let a = Node::start("A", true, ControlConfig::default());
    let b = Node::start("B", true, ControlConfig::default());
    // A believes B's endpoint belongs to "X".
    let ep = b.endpoint();
    a.run(move |h| async move { h.pool.add_peer("X", ep).unwrap() });
    b.add_peer(&a);
    a.wait_state("X", "failed", Duration::from_secs(5));
    let r = a.run(|h| async move {
        h.rpc
            .unwrap()
            .exists("X", &[id("k")], &Context::default())
            .await
    });
    assert!(matches!(r, Err(RequestError::NotSent(_))), "{r:?}");
}

#[test]
fn ping_keeps_a_delayed_request_alive() {
    let _g = serialize();
    let (a, b) = pair(fast());
    b.run(|h| async move { h.fake.delay.set(Duration::from_millis(1200)) });
    let t = Instant::now();
    let r = a
        .run(|h| async move {
            h.rpc
                .unwrap()
                .exists_with_timeout(
                    "B",
                    &[id("k")],
                    &Context::default(),
                    Some(Duration::from_secs(10)),
                )
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::NotFound]);
    assert!(t.elapsed() >= Duration::from_millis(1100));
    // Several PINGs were answered meanwhile: the peer is not gone.
    assert_eq!(a.state_of("B"), "connected");
}

#[test]
fn dead_peer_is_declared_gone_after_ping_timeout() {
    let _g = serialize();
    let (a, b) = pair(fast());
    b.run(|h| async move { h.fake.delay.set(Duration::from_secs(5)) });
    let t = Instant::now();
    let res = std::thread::scope(|s| {
        let req = s.spawn(|| {
            a.run(|h| async move {
                h.rpc
                    .unwrap()
                    .exists_with_timeout(
                        "B",
                        &[id("k")],
                        &Context::default(),
                        Some(Duration::from_secs(20)),
                    )
                    .await
            })
        });
        std::thread::sleep(Duration::from_millis(150));
        b.kill();
        req.join().unwrap()
    });
    assert!(matches!(res, Err(RequestError::NoReply(_))), "{res:?}");
    assert!(
        t.elapsed() < Duration::from_secs(5),
        "took {:?}",
        t.elapsed()
    );
    assert_eq!(a.state_of("B"), "failed");
    // During the cool-down requests are not even sent.
    let r = a.run(|h| async move {
        h.rpc
            .unwrap()
            .exists("B", &[id("k")], &Context::default())
            .await
    });
    assert!(matches!(r, Err(RequestError::NotSent(_))), "{r:?}");
}

#[test]
fn removing_a_peer_fails_its_pending_requests_and_it_can_return() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    b.run(|h| async move { h.fake.delay.set(Duration::from_millis(1500)) });
    let t = Instant::now();
    let res = std::thread::scope(|s| {
        let req = s.spawn(|| {
            a.run(|h| async move {
                h.rpc
                    .unwrap()
                    .exists_with_timeout(
                        "B",
                        &[id("k")],
                        &Context::default(),
                        Some(Duration::from_secs(20)),
                    )
                    .await
            })
        });
        std::thread::sleep(Duration::from_millis(200));
        a.run(|h| async move { h.pool.remove_peer("B").unwrap() });
        req.join().unwrap()
    });
    assert!(matches!(res, Err(RequestError::NoReply(_))), "{res:?}");
    assert!(t.elapsed() < Duration::from_millis(1400));
    // Without the directory entry nothing is sent.
    let r = a.run(|h| async move {
        h.rpc
            .unwrap()
            .exists("B", &[id("k")], &Context::default())
            .await
    });
    assert!(matches!(r, Err(RequestError::NotSent(_))));
    // Adding it again greets it again.
    b.run(|h| async move { h.fake.delay.set(Duration::ZERO) });
    std::thread::sleep(Duration::from_millis(1500)); // let the old slow reply drain
    a.add_peer(&b);
    a.wait_state("B", "connected", Duration::from_secs(5));
    let r = a
        .run(|h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("k")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::NotFound]);
}

#[test]
fn announcing_new_metadata_greets_again_and_keeps_working() {
    let _g = serialize();
    let (a, b) = pair(ControlConfig::default());
    // B registers more memory and announces new metadata.
    let extra: &'static mut [u8] = Box::leak(vec![0u8; 8192].into_boxed_slice());
    let extra_addr = extra.as_ptr() as usize;
    let md2 = b.run(move |h| async move {
        h.transfer.register_memory(extra_addr, 8192).unwrap();
        h.transfer.local_metadata().unwrap()
    });
    assert_ne!(md2, b.md);
    let ep = ssd_pooling::types::PeerEndpoint { transfer: md2 };
    a.run(move |h| async move { h.pool.update_peer("B", ep).unwrap() });
    a.wait_state("B", "connected", Duration::from_secs(5));
    let r = a
        .run(|h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("k")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::NotFound]);
}

/// Stand-in for the old incarnation of "B": answers the HELLO, counts the requests and PINGs
/// it receives and answers neither of them.
struct SilentPeer {
    node: Node,
    requests: Arc<AtomicUsize>,
    pings: Arc<AtomicUsize>,
}

impl SilentPeer {
    fn start(a: &Node) -> SilentPeer {
        let node = Node::start("B", false, ControlConfig::default());
        let (requests, pings) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (rq, pg) = (requests.clone(), pings.clone());
        let (a_md, inc) = (a.md.clone(), node.incarnation.clone());
        node.run(move |h| async move {
            let (rt, transfer) = (h.rt.clone(), h.transfer.clone());
            h.transfer.set_control_handler(Some(Box::new(move |n| {
                let Some(d) = wire::decode(&n.payload, 2) else {
                    return;
                };
                match d.body {
                    Body::Hello { .. } => {
                        let head = Header {
                            version: 2,
                            code: Opcode::Ping,
                            id: d.head.id,
                            sender: "B",
                            instance: &inc,
                        };
                        let mut out = Vec::new();
                        wire::encode_hello_reply(&mut out, &head, HelloStatus::Ok).unwrap();
                        let (t, md) = (transfer.clone(), a_md.clone());
                        rt.spawn_local(async move {
                            let _ = t.send_control("A", &md, &out, None).await;
                        });
                    }
                    Body::ExistsBatch(_) => {
                        rq.fetch_add(1, Ordering::SeqCst);
                    }
                    Body::Ping => {
                        pg.fetch_add(1, Ordering::SeqCst);
                    }
                    _ => {}
                }
            })));
        });
        SilentPeer {
            node,
            requests,
            pings,
        }
    }
}

fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(10), "waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A request without timeout is pending at the old incarnation of B, which received it (and,
/// if `ping_in_flight`, a PING that it leaves unanswered); then B restarts. The request must
/// fail at once, and the unanswered PING must not make the new incarnation gone.
fn restart_fails_the_old_incarnations_requests(ping_in_flight: bool) {
    let _g = serialize();
    let cfg = ControlConfig {
        ping_after: Duration::from_millis(if ping_in_flight { 100 } else { 60_000 }),
        ping_timeout: Duration::from_secs(10),
        ..Default::default()
    };
    let a = Node::start("A", true, cfg);
    let old = SilentPeer::start(&a);
    a.add_peer(&old.node);
    a.wait_state("B", "connected", Duration::from_secs(5));
    let (res, b2, took) = std::thread::scope(|s| {
        let req = s.spawn(|| {
            a.run(|h| async move {
                // The outer timeout keeps a regression from hanging the test.
                tokio::time::timeout(
                    Duration::from_secs(20),
                    h.rpc
                        .unwrap()
                        .exists_with_timeout("B", &[id("k")], &Context::default(), None),
                )
                .await
            })
        });
        wait_until("the old B to get the request", || {
            old.requests.load(Ordering::SeqCst) == 1
        });
        if ping_in_flight {
            wait_until("the old B to get a PING", || {
                old.pings.load(Ordering::SeqCst) >= 1
            });
        }
        // B restarts (new incarnation) and discovery announces it.
        let t = Instant::now();
        let b2 = Node::start("B", true, cfg);
        b2.add_peer(&a);
        let ep = b2.endpoint();
        a.run(move |h| async move { h.pool.update_peer("B", ep).unwrap() });
        let res = req.join().unwrap();
        (res, b2, t.elapsed())
    });
    let res = res.expect("the request to the old incarnation hung");
    assert!(matches!(res, Err(RequestError::NoReply(_))), "{res:?}");
    assert!(took < Duration::from_secs(5), "took {took:?}");
    // The unanswered PING of the old incarnation failed with the request: not a dead peer.
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(a.state_of("B"), "connected");
    let r = a
        .run(|h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("k")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::NotFound]);
    drop(b2);
}

#[test]
fn restarted_peer_fails_requests_to_its_old_incarnation() {
    restart_fails_the_old_incarnations_requests(false);
}

#[test]
fn restarted_peer_with_a_ping_in_flight_is_not_declared_gone() {
    restart_fails_the_old_incarnations_requests(true);
}

#[test]
fn repeated_cancellation_during_an_unanswered_hello_still_ends_in_failed() {
    let _g = serialize();
    let a = Node::start("A", true, fast());
    let b = Node::start("B", true, fast());
    // B does not know A, so the HELLO stays unanswered. Callers keep giving up on it; the
    // handshake's deadline (ping_timeout) must not restart with each of them.
    let ep = b.endpoint();
    let (took, state) = a.run(move |h| async move {
        let (c, rpc) = (h.control.unwrap(), h.rpc.unwrap());
        let start = Instant::now();
        h.pool.add_peer("B", ep).unwrap();
        while c.state_of("B") != "failed" && start.elapsed() < Duration::from_secs(5) {
            let _ = tokio::time::timeout(
                Duration::from_millis(20),
                rpc.exists("B", &[id("k")], &Context::default()),
            )
            .await;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        (start.elapsed(), c.state_of("B"))
    });
    assert_eq!(state, "failed");
    assert!(took < Duration::from_millis(1200), "took {took:?}");
}

#[test]
fn dropping_a_request_during_hello_does_not_wedge_the_peer() {
    let _g = serialize();
    let a = Node::start("A", true, ControlConfig::default());
    let b = Node::start("B", true, ControlConfig::default());
    // B does not know A yet, so it cannot answer the HELLO. The request starts the
    // handshake (the greeting task spawned by add_peer only runs afterwards) and is dropped
    // in the middle of it.
    let ep = b.endpoint();
    let r = a.run(move |h| async move {
        h.pool.add_peer("B", ep).unwrap();
        tokio::time::timeout(
            Duration::from_millis(50),
            h.rpc.unwrap().exists("B", &[id("k")], &Context::default()),
        )
        .await
        .is_err()
    });
    assert!(r, "the request should have been cut off during the HELLO");
    assert_ne!(a.state_of("B"), "connected");
    b.add_peer(&a);
    a.wait_state("B", "connected", Duration::from_secs(5));
    let r = a
        .run(|h| async move {
            h.rpc
                .unwrap()
                .exists("B", &[id("k")], &Context::default())
                .await
        })
        .unwrap();
    assert_eq!(r, vec![QueryStatus::NotFound]);
}

// ---- the serving side, driven by a raw peer ------------------------------------------------

struct Raw {
    a: Node,
    b: Node,
    rx: Receiver<Vec<u8>>,
}

impl Raw {
    fn new() -> Raw {
        let a = Node::start("A", false, ControlConfig::default());
        let b = Node::start("B", true, ControlConfig::default());
        let (tx, rx) = std::sync::mpsc::channel();
        a.run(move |h| async move {
            h.transfer.set_control_handler(Some(Box::new(move |n| {
                let _ = tx.send(n.payload);
            })));
        });
        b.add_peer(&a); // B can answer A (it also greets A, which never answers)
        Raw { a, b, rx }
    }

    fn send(&self, bytes: Vec<u8>) {
        let md = self.b.md.clone();
        let ok = self
            .a
            .run(move |h| async move { h.transfer.send_control("B", &md, &bytes, None).await });
        assert_eq!(ok, ssd_pooling::transport::ControlSend::Sent);
    }

    fn head<'a>(&'a self, version: u16, id: u64, sender: &'a str) -> Header<'a> {
        Header {
            version,
            code: Opcode::Ping,
            id,
            sender,
            instance: &self.a.incarnation,
        }
    }

    /// First message for which `f` returns something.
    fn recv<T>(
        &self,
        within: Duration,
        mut f: impl FnMut(&wire::Decoded<'_>) -> Option<T>,
    ) -> Option<T> {
        let end = Instant::now() + within;
        loop {
            let left = end.checked_duration_since(Instant::now())?;
            let bytes = self.rx.recv_timeout(left).ok()?;
            if let Some(d) = wire::decode(&bytes, 2) {
                if let Some(v) = f(&d) {
                    return Some(v);
                }
            }
        }
    }

    fn reply_status(&self, id: u64, code: Opcode, within: Duration) -> Option<PeerStatus> {
        self.recv(within, |d| match d.body {
            Body::ExistsReply(v) | Body::LoadReply(v) | Body::StoreReply(v)
                if d.head.id == id && d.head.code == code =>
            {
                Some(v.status)
            }
            _ => None,
        })
    }
}

fn exists_msg(raw: &Raw, version: u16, req_id: u64, sender: &str, target: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let ids = [id("k")];
    wire::encode_exists_batch(
        &mut out,
        &raw.head(version, req_id, sender),
        target,
        &ssd_pooling::telemetry::Context::default(),
        ids.iter().map(|(n, k)| (n.as_str(), k.as_slice())),
    )
    .unwrap();
    out
}

#[test]
fn hello_answers_ok_wrong_name_and_version_mismatch() {
    let _g = serialize();
    let raw = Raw::new();
    let hello = |version, req_id, target: &str| {
        let mut out = Vec::new();
        wire::encode_hello(&mut out, &raw.head(version, req_id, "A"), target).unwrap();
        raw.send(out);
        raw.recv(Duration::from_secs(5), |d| match d.body {
            Body::HelloReply(s) if d.head.id == req_id => Some((
                s,
                d.head.version,
                d.head.sender.to_owned(),
                d.head.instance.to_owned(),
            )),
            _ => None,
        })
        .expect("HELLO_REPLY")
    };
    let (s, v, sender, inst) = hello(2, 1001, "B");
    assert_eq!((s, v, sender.as_str()), (HelloStatus::Ok, 2, "B"));
    assert_eq!(inst, raw.b.incarnation);
    assert_eq!(hello(2, 1002, "someone-else").0, HelloStatus::WrongName);
    // A newer protocol is answered with its frozen HELLO body; the reply carries our version.
    let (s, v, _, _) = hello(7, 1003, "B");
    assert_eq!((s, v), (HelloStatus::VersionMismatch, 2));
}

#[test]
fn ping_is_answered_and_request_for_another_incarnation_is_not_ready() {
    let _g = serialize();
    let raw = Raw::new();
    let mut out = Vec::new();
    wire::encode_ping(&mut out, &raw.head(2, 2001, "A")).unwrap();
    raw.send(out);
    assert!(raw
        .recv(Duration::from_secs(5), |d| matches!(d.body, Body::Pong)
            .then_some(())
            .filter(|_| d.head.id == 2001))
        .is_some());

    // Target = incarnation of a former run.
    raw.send(exists_msg(&raw, 2, 2002, "A", "old-incarnation"));
    assert_eq!(
        raw.reply_status(2002, Opcode::ExistsReply, Duration::from_secs(5)),
        Some(PeerStatus::NotReady)
    );
    // The right target is served.
    let target = raw.b.incarnation.clone();
    raw.send(exists_msg(&raw, 2, 2003, "A", &target));
    assert_eq!(
        raw.reply_status(2003, Opcode::ExistsReply, Duration::from_secs(5)),
        Some(PeerStatus::Success)
    );
    // A LOAD_BATCH for another incarnation is NOT_READY too (reply opcode follows the request).
    let mut out = Vec::new();
    wire::encode_load_batch(
        &mut out,
        &raw.head(2, 2004, "A"),
        "old-incarnation",
        &ssd_pooling::telemetry::Context::default(),
        None,
        std::iter::empty(),
    )
    .unwrap();
    raw.send(out);
    assert_eq!(
        raw.reply_status(2004, Opcode::LoadReply, Duration::from_secs(5)),
        Some(PeerStatus::NotReady)
    );
}

#[test]
fn spoofed_sender_and_garbage_are_dropped() {
    let _g = serialize();
    let raw = Raw::new();
    let target = raw.b.incarnation.clone();
    // Claims to be "Z" while the transport says "A@...".
    raw.send(exists_msg(&raw, 2, 3001, "Z", &target));
    raw.send(vec![0xB1, 0, 0, 0xFF]);
    raw.send(vec![]);
    assert_eq!(
        raw.reply_status(3001, Opcode::ExistsReply, Duration::from_millis(500)),
        None
    );
    // Still serving afterwards.
    raw.send(exists_msg(&raw, 2, 3002, "A", &target));
    assert_eq!(
        raw.reply_status(3002, Opcode::ExistsReply, Duration::from_secs(5)),
        Some(PeerStatus::Success)
    );
}

#[test]
fn more_than_128_requests_in_service_are_answered_busy() {
    let _g = serialize();
    let raw = Raw::new();
    raw.b
        .run(|h| async move { h.fake.delay.set(Duration::from_millis(800)) });
    let target = raw.b.incarnation.clone();
    for i in 0..140u64 {
        raw.send(exists_msg(&raw, 2, 4000 + i, "A", &target));
    }
    let (mut ok, mut busy) = (0, 0);
    let end = Instant::now() + Duration::from_secs(10);
    while ok + busy < 140 && Instant::now() < end {
        let got = raw.recv(Duration::from_secs(5), |d| match d.body {
            Body::ExistsReply(v) if (4000..4140).contains(&d.head.id) => Some(v.status),
            _ => None,
        });
        match got {
            Some(PeerStatus::Success) => ok += 1,
            Some(PeerStatus::Busy) => busy += 1,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!((ok, busy), (128, 12));
}
