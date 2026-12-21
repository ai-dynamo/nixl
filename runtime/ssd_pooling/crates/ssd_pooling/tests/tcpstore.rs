// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! TCPStore client tests against an in-process fake of the PyTorch TCPStore server (VALIDATE and
//! COMPARE_SET only). The real torch server is exercised by `tests/test_tcpstore.py`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ssd_pooling::directory::RemoteKeyLookup;
use ssd_pooling::directory::{PeerDirectory, PeerDirectoryError};
use ssd_pooling::events::{KeyChange, KeyChangeObserver, KeyChanges};
use ssd_pooling::tcpstore::{CasRequest, TcpStoreClient, TcpStoreDisk, Transport};
use ssd_pooling::types::{KeyChangeKind, LocalAgentInfo, PeerEndpoint, TransferMetadata};

type Store = Arc<Mutex<HashMap<Vec<u8>, Vec<u8>>>>;

struct FakeServer {
    port: u16,
    store: Store,
    /// Connections that touch a key containing this text are closed without a reply.
    drop_key: Arc<Mutex<Option<Vec<u8>>>>,
    /// A write to a key containing this text is applied, but its connection is closed without
    /// the reply (a lost reply).
    lose_reply: Arc<Mutex<Option<Vec<u8>>>>,
}

fn read_u64(s: &mut TcpStream) -> Option<u64> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_bytes(s: &mut TcpStream) -> Option<Vec<u8>> {
    let n = read_u64(s)? as usize;
    let mut v = vec![0u8; n];
    s.read_exact(&mut v).ok()?;
    Some(v)
}

impl FakeServer {
    fn start() -> Self {
        Self::start_at(0)
    }

    fn start_at(port: u16) -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let store: Store = Arc::default();
        let shared = store.clone();
        let drop_key: Arc<Mutex<Option<Vec<u8>>>> = Arc::default();
        let dropped = drop_key.clone();
        let lose_reply: Arc<Mutex<Option<Vec<u8>>>> = Arc::default();
        let lossy = lose_reply.clone();
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut conn) = conn else { return };
                let store = shared.clone();
                let dropped = dropped.clone();
                let lossy = lossy.clone();
                std::thread::spawn(move || {
                    let mut cmd = [0u8; 1];
                    while conn.read_exact(&mut cmd).is_ok() {
                        match cmd[0] {
                            0 => {
                                let mut magic = [0u8; 4];
                                if conn.read_exact(&mut magic).is_err()
                                    || u32::from_le_bytes(magic) != 0x3C85F7CE
                                {
                                    return;
                                }
                            }
                            2 => {
                                let (Some(key), Some(expected), Some(desired)) = (
                                    read_bytes(&mut conn),
                                    read_bytes(&mut conn),
                                    read_bytes(&mut conn),
                                ) else {
                                    return;
                                };
                                let blocked = dropped.lock().unwrap().clone();
                                if blocked.is_some_and(|b| key.windows(b.len()).any(|w| w == b)) {
                                    return;
                                }
                                let lose = lossy
                                    .lock()
                                    .unwrap()
                                    .clone()
                                    .is_some_and(|l| key.windows(l.len()).any(|w| w == l))
                                    && !desired.is_empty();
                                let reply = {
                                    let mut map = store.lock().unwrap();
                                    match map.get(&key).cloned() {
                                        None if expected.is_empty() => {
                                            map.insert(key, desired.clone());
                                            desired
                                        }
                                        None => expected,
                                        Some(cur) if cur == expected => {
                                            map.insert(key, desired.clone());
                                            desired
                                        }
                                        Some(cur) => cur,
                                    }
                                };
                                if lose {
                                    return;
                                }
                                let mut out = (reply.len() as u64).to_le_bytes().to_vec();
                                out.extend_from_slice(&reply);
                                if conn.write_all(&out).is_err() {
                                    return;
                                }
                            }
                            _ => return,
                        }
                    }
                });
            }
        });
        FakeServer {
            port,
            store,
            drop_key,
            lose_reply,
        }
    }
}

fn run<F: Future>(f: F) -> F::Output {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&rt, f)
}

#[derive(Default)]
struct Directory {
    peers: RefCell<Vec<String>>,
    removed: RefCell<Vec<String>>,
    /// Owners whose `add_peer` / `update_peer` fail with `Invalid`.
    reject: RefCell<HashSet<String>>,
}

impl PeerDirectory for Directory {
    fn add_peer(&self, owner: &str, _: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        if self.reject.borrow().contains(owner) {
            return Err(PeerDirectoryError::Invalid(owner.into()));
        }
        let mut peers = self.peers.borrow_mut();
        if peers.iter().any(|p| p == owner) {
            return Err(PeerDirectoryError::AlreadyExists(owner.into()));
        }
        peers.push(owner.into());
        Ok(())
    }
    fn update_peer(&self, owner: &str, _: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        if self.reject.borrow().contains(owner) {
            return Err(PeerDirectoryError::Invalid(owner.into()));
        }
        Ok(())
    }
    fn remove_peer(&self, owner: &str) {
        self.peers.borrow_mut().retain(|p| p != owner);
        self.removed.borrow_mut().push(owner.into());
    }
}

fn info(name: &str) -> LocalAgentInfo {
    LocalAgentInfo {
        name: name.into(),
        incarnation: format!("inc-{name}-{}", rand_suffix()),
        transfer: None,
    }
}

fn rand_suffix() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

fn transfer() -> TransferMetadata {
    TransferMetadata {
        backend: "UCX".into(),
        blob: vec![1, 2, 3],
    }
}

/// A started client with the given poll interval; it has not published transfer metadata (which
/// would also wake its retry loop).
fn bare_client(
    port: u16,
    ns: &str,
    name: &str,
    disks: Vec<TcpStoreDisk>,
    interval: Duration,
) -> Rc<TcpStoreClient> {
    let dir = Rc::new(Directory::default());
    let c = TcpStoreClient::new("127.0.0.1", port, ns, &info(name), dir).unwrap();
    c.set_disks(disks);
    c.set_interval(interval);
    c.start();
    c
}

fn client(
    port: u16,
    ns: &str,
    name: &str,
    disks: Vec<TcpStoreDisk>,
) -> (Rc<TcpStoreClient>, Rc<Directory>) {
    let dir = Rc::new(Directory::default());
    let c = TcpStoreClient::new("127.0.0.1", port, ns, &info(name), dir.clone()).unwrap();
    c.set_disks(disks);
    c.set_interval(Duration::from_millis(100));
    c.start();
    c.publish_transfer(transfer());
    (c, dir)
}

fn disk(id: u64, uuid: &str) -> TcpStoreDisk {
    TcpStoreDisk {
        device_id: id,
        uuid: uuid.into(),
        generation: "1".into(),
        numa_node: None,
    }
}

async fn until<F: FnMut() -> bool>(what: &str, mut f: F) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !f() {
        assert!(Instant::now() < deadline, "timed out: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn change(kind: KeyChangeKind, key: &[u8], device: u64) -> KeyChange {
    KeyChange {
        kind,
        identity: ("ns".into(), key.to_vec()),
        device_id: device,
        repeated: false,
    }
}

#[test]
fn transport_compare_set_semantics_and_pipelining() {
    let server = FakeServer::start();
    run(async {
        let t = Transport::new("127.0.0.1", server.port, "ns").unwrap();
        // A read of an absent key creates an empty value.
        assert_eq!(
            t.compare_set("k".into(), "".into(), "".into())
                .await
                .unwrap(),
            ""
        );
        assert_eq!(
            t.compare_set("k".into(), "".into(), "v".into())
                .await
                .unwrap(),
            "v"
        );
        // A mismatch returns the competing value.
        assert_eq!(
            t.compare_set("k".into(), "x".into(), "w".into())
                .await
                .unwrap(),
            "v"
        );
        assert_eq!(
            t.compare_set("k".into(), "v".into(), "w".into())
                .await
                .unwrap(),
            "w"
        );
        // More requests than one chunk; replies in order; the key gets a "/" on the wire.
        let writes: Vec<_> = (0..1200)
            .map(|i| CasRequest {
                key: format!("many/{i}"),
                expected: String::new(),
                desired: format!("value-{i}"),
            })
            .collect();
        // Absent key with empty expected: set.
        let replies = t.compare_set_many(&writes).await.unwrap();
        assert_eq!(replies.len(), 1200);
        assert!(replies
            .iter()
            .enumerate()
            .all(|(i, r)| *r == format!("value-{i}")));
        assert!(server
            .store
            .lock()
            .unwrap()
            .contains_key(b"/many/7".as_slice()));
        // Parked connections are reused; a large value round-trips.
        let big = "x".repeat(3 << 20);
        let got = t
            .compare_set("big".into(), "".into(), big.clone())
            .await
            .unwrap();
        assert_eq!(got, big);
    });
}

#[test]
fn transport_cancel_drops_the_pool_and_reconnects() {
    let server = FakeServer::start();
    run(async {
        let t = Transport::new("127.0.0.1", server.port, "ns").unwrap();
        t.compare_set("k".into(), "".into(), "1".into())
            .await
            .unwrap();
        // Parked connection is closed by the transport owner side only; emulate a server-side
        // close by cancelling (drops the pool), then use again on a fresh connection.
        t.cancel();
        assert_eq!(
            t.compare_set("k".into(), "1".into(), "2".into())
                .await
                .unwrap(),
            "2"
        );
    });
}

#[test]
fn transport_times_out_on_a_silent_server() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    run(async {
        let t = Transport::new("127.0.0.1", port, "ns").unwrap();
        let start = Instant::now();
        let r = t.compare_set("k".into(), "".into(), "".into()).await;
        assert!(r.is_err());
        let took = start.elapsed();
        assert!(
            took >= Duration::from_secs(3) && took < Duration::from_secs(5),
            "{took:?}"
        );
    });
    drop(listener);
}

#[test]
fn publish_discover_lookup_remove_and_offline() {
    let server = FakeServer::start();
    run(async {
        let (a, _dir_a) = client(server.port, "job", "a", vec![disk(0, "uuid-a")]);
        let (b, dir_b) = client(server.port, "job", "b", vec![]);
        let (c, _dir_c) = client(server.port, "other-job", "c", vec![]);
        until("a registered", || a.registered()).await;
        let stored = KeyChanges::from(vec![
            change(KeyChangeKind::Stored, b"k1", 0),
            change(KeyChangeKind::Stored, b"k2", 0),
            change(KeyChangeKind::Stored, b"k1", 0), // repeated key keeps its order
        ]);
        a.on_key_changes(stored).await.unwrap();
        let ids = vec![
            ("ns".to_string(), b"k1".to_vec()),
            ("ns".to_string(), b"k2".to_vec()),
            ("ns".to_string(), b"missing".to_vec()),
        ];
        // b sees a once a is online and b discovered it (lookups fail until a is online).
        let mut hints = None;
        let deadline = Instant::now() + Duration::from_secs(15);
        while hints.is_none() {
            match RemoteKeyLookup::find_remote(&*b, ids.clone()).await {
                Ok(h) => hints = Some(h),
                Err(e) => {
                    assert!(Instant::now() < deadline, "lookup keeps failing: {e}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
        let hints = hints.unwrap();
        assert_eq!(hints[&ids[0]], ["a"]);
        assert_eq!(hints[&ids[1]], ["a"]);
        assert!(!hints.contains_key(&ids[2]));
        assert_eq!(RemoteKeyLookup::provider(&*b), "tcpstore");
        until("b discovers a", || {
            dir_b.peers.borrow().contains(&"a".into())
        })
        .await;
        // Another job namespace is isolated.
        assert!(RemoteKeyLookup::find_remote(&*c, ids.clone())
            .await
            .unwrap()
            .is_empty());
        // Removal keeps the record as an empty list: the key is absent from the hints.
        let removed = KeyChanges::from(vec![change(KeyChangeKind::Removed, b"k1", 0)]);
        KeyChangeObserver::on_key_changes(&*a, removed)
            .await
            .unwrap();
        let hints = RemoteKeyLookup::find_remote(&*b, ids.clone())
            .await
            .unwrap();
        assert!(!hints.contains_key(&ids[0]));
        assert_eq!(hints[&ids[1]], ["a"]);
        // Close publishes offline: the keys of a are misses (not errors) and b drops the peer.
        a.close().await.unwrap();
        assert!(RemoteKeyLookup::find_remote(&*b, ids.clone())
            .await
            .unwrap()
            .is_empty());
        until("b drops a", || dir_b.removed.borrow().contains(&"a".into())).await;
        b.close().await.unwrap();
        c.close().await.unwrap();
    });
}

#[test]
fn restart_on_the_same_disk_keeps_key_locations() {
    let server = FakeServer::start();
    run(async {
        let (a, _) = client(server.port, "job", "a", vec![disk(0, "uuid-a")]);
        let (b, _) = client(server.port, "job", "b", vec![]);
        until("a registered", || a.registered()).await;
        let k = ("ns".to_string(), b"key".to_vec());
        a.on_key_changes(KeyChanges::from(vec![change(
            KeyChangeKind::Stored,
            b"key",
            0,
        )]))
        .await
        .unwrap();
        a.close().await.unwrap();
        // The replacement incarnation takes the member slot (epoch 2) and the disk over.
        let (a2, _) = client(server.port, "job", "a", vec![disk(5, "uuid-a")]);
        until("a2 registered", || a2.registered()).await;
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            match RemoteKeyLookup::find_remote(&*b, vec![k.clone()]).await {
                Ok(h) => {
                    assert_eq!(h[&k], ["a"]);
                    break;
                }
                Err(e) => {
                    assert!(Instant::now() < deadline, "{e}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
        a2.close().await.unwrap();
        b.close().await.unwrap();
    });
}

#[test]
fn replaced_owner_is_fenced_by_its_heartbeat() {
    let server = FakeServer::start();
    run(async {
        let (a, _) = client(server.port, "job", "same", vec![]);
        until("registered", || a.registered()).await;
        let (a2, _) = client(server.port, "job", "same", vec![]);
        until("fenced", || a.fenced()).await;
        assert!(!a.registered());
        assert!(!a2.fenced());
        // A fenced provider fails every later operation.
        let r = RemoteKeyLookup::find_remote(&*a, vec![("ns".into(), b"x".to_vec())]).await;
        assert!(r.is_err());
        a.close().await.unwrap();
        a2.close().await.unwrap();
    });
}

#[test]
fn registration_retries_until_the_server_comes_up() {
    // Reserve a port with no listener, start the client, then serve on it.
    let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    run(async {
        let (a, _) = client(port, "job", "a", vec![disk(0, "uuid-a")]);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!a.registered() && !a.fenced());
        let server = FakeServer::start_at(port);
        until("registered after the server came up", || a.registered()).await;
        a.on_key_changes(KeyChanges::from(vec![change(
            KeyChangeKind::Stored,
            b"k",
            0,
        )]))
        .await
        .unwrap();
        let k = ("ns".to_string(), b"k".to_vec());
        let hints = RemoteKeyLookup::find_remote(&*a, vec![k.clone()])
            .await
            .unwrap();
        assert_eq!(hints[&k], ["a"]);
        assert!(server.store.lock().unwrap().len() >= 4);
        a.close().await.unwrap();
    });
}

#[test]
fn registration_retry_keeps_the_claimed_epoch() {
    // The first attempt fails mid-way (disk key unreachable); the slot is claimed once.
    let server = FakeServer::start();
    *server.drop_key.lock().unwrap() = Some(b"disk/".to_vec());
    run(async {
        let (a, _) = client(server.port, "job", "a", vec![disk(0, "uuid-a")]);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!a.registered());
        *server.drop_key.lock().unwrap() = None;
        until("registered", || a.registered()).await;
        let member = server
            .store
            .lock()
            .unwrap()
            .iter()
            .find(|(k, _)| k.ends_with(b"member/YQ=="))
            .map(|(_, v)| String::from_utf8(v.clone()).unwrap())
            .unwrap();
        assert!(member.contains("\"epoch\":1"), "{member}");
        assert!(!a.fenced());
        a.close().await.unwrap();
    });
}

#[test]
fn find_remote_omits_missing_and_emptied_keys() {
    let server = FakeServer::start();
    run(async {
        let (a, _) = client(server.port, "job", "a", vec![disk(0, "uuid-a")]);
        let (b, _) = client(server.port, "job", "b", vec![]);
        until("registered", || a.registered() && b.registered()).await;
        let ids: Vec<_> = [&b"gone"[..], b"kept", b"never"]
            .iter()
            .map(|k| ("ns".to_string(), k.to_vec()))
            .collect();
        a.on_key_changes(KeyChanges::from(vec![
            change(KeyChangeKind::Stored, b"gone", 0),
            change(KeyChangeKind::Stored, b"kept", 0),
            change(KeyChangeKind::Removed, b"gone", 0),
        ]))
        .await
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        let hints = loop {
            match RemoteKeyLookup::find_remote(&*b, ids.clone()).await {
                Ok(h) => break h,
                Err(e) => {
                    assert!(Instant::now() < deadline, "{e}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        };
        assert_eq!(hints.len(), 1, "{hints:?}");
        assert_eq!(hints[&ids[1]], ["a"]);
        a.close().await.unwrap();
        b.close().await.unwrap();
    });
}

#[test]
fn unregistered_device_is_invalid_and_writes_nothing() {
    let server = FakeServer::start();
    run(async {
        let (a, _) = client(server.port, "job", "a", vec![disk(0, "uuid-a")]);
        until("registered", || a.registered()).await;
        let before = server.store.lock().unwrap().clone();
        // The valid first change must not be published when a later one is invalid.
        let err = a
            .on_key_changes(KeyChanges::from(vec![
                change(KeyChangeKind::Stored, b"k1", 0),
                change(KeyChangeKind::Stored, b"k2", 9),
            ]))
            .await
            .unwrap_err();
        assert!(
            matches!(err, ssd_pooling::Error::InvalidArgument(_)),
            "{err:?}"
        );
        let after = server.store.lock().unwrap().clone();
        assert_eq!(before.len(), after.len());
        assert!(!after.keys().any(|k| k.windows(4).any(|w| w == b"key/")));
        a.close().await.unwrap();
    });
}

#[test]
fn heartbeat_failure_does_not_stop_discovery() {
    let server = FakeServer::start();
    run(async {
        let (a, dir_a) = client(server.port, "job", "a", vec![]);
        until("a registered", || a.registered()).await;
        // a's own member record becomes unreadable: its heartbeat fails, but it is not fenced.
        *server.drop_key.lock().unwrap() = Some(b"member/YQ==".to_vec());
        let (b, _) = client(server.port, "job", "b", vec![]);
        until("a discovers b", || {
            dir_a.peers.borrow().contains(&"b".into())
        })
        .await;
        assert!(!a.fenced());
        *server.drop_key.lock().unwrap() = None;
        a.close().await.unwrap();
        b.close().await.unwrap();
    });
}

#[test]
fn invalid_configuration_is_rejected() {
    let dir = Rc::new(Directory::default());
    for (host, port, ns) in [
        ("localhost", 1, "ns"),
        ("127.0.0.1", 0, "ns"),
        ("127.0.0.1", 1, ""),
    ] {
        assert!(TcpStoreClient::new(host, port, ns, &info("x"), dir.clone()).is_err());
    }
}

/// Write a member record (and its registry entry) straight into the fake server's store.
fn inject(server: &FakeServer, ns: &str, owner: &str, record: &str) {
    use base64::engine::general_purpose::STANDARD as B64;
    use base64::Engine as _;
    let root = format!("/nixl_ssd_pooling/tcpstore/v1/{}/", B64.encode(ns));
    let mut map = server.store.lock().unwrap();
    let registry = root.clone() + "members";
    let mut members: serde_json::Map<String, serde_json::Value> = map
        .get(registry.as_bytes())
        .map(|v| serde_json::from_slice(v).unwrap())
        .unwrap_or_default();
    members.insert(owner.into(), serde_json::Value::Bool(true));
    map.insert(registry.into_bytes(), serde_json::to_vec(&members).unwrap());
    let key = format!("{root}member/{}", B64.encode(owner));
    map.insert(key.into_bytes(), record.as_bytes().to_vec());
}

fn good_record() -> String {
    let stamp = rand_suffix() / 1_000_000_000;
    format!(
        r#"{{"instance":"inc-x","epoch":1,"timestamp":{stamp},"online":true,
            "transfer":{{"backend":"UCX","metadata":"AQID"}}}}"#
    )
}

fn bad_records() -> Vec<(&'static str, String)> {
    let good = good_record();
    vec![
        ("b1", "{not json".to_owned()),
        ("b2", good.replace("AQID", "***")),
        ("b3", good.replace("\"UCX\"", "\"\"")),
        ("b4", good.replace("inc-x", "")),
        ("b5", good.replace("\"timestamp\"", "\"stamp\"")),
    ]
}

#[test]
fn bad_peer_records_do_not_stop_discovery_of_others() {
    let server = FakeServer::start();
    run(async {
        let (a, dir_a) = client(server.port, "job", "a", vec![]);
        until("a registered", || a.registered()).await;
        for (owner, record) in bad_records() {
            inject(&server, "job", owner, &record);
        }
        let (c, _) = client(server.port, "job", "c", vec![]);
        until("a discovers c", || {
            dir_a.peers.borrow().contains(&"c".into())
        })
        .await;
        assert!(dir_a.peers.borrow().iter().all(|p| !p.starts_with('b')));
        let (d, _) = client(server.port, "job", "d", vec![]);
        until("a discovers d", || {
            dir_a.peers.borrow().contains(&"d".into())
        })
        .await;
        assert!(a.registered() && !a.fenced());

        // Fixing a record brings the peer back.
        inject(&server, "job", "b1", &good_record());
        until("a discovers fixed b1", || {
            dir_a.peers.borrow().contains(&"b1".into())
        })
        .await;
        for client in [a, c, d] {
            client.close().await.unwrap();
        }
    });
}

#[test]
fn rejected_and_broken_peers_are_dropped_and_recover() {
    let server = FakeServer::start();
    run(async {
        let (a, dir_a) = client(server.port, "job", "a", vec![]);
        until("a registered", || a.registered()).await;
        dir_a.reject.borrow_mut().insert("b".into());
        inject(&server, "job", "b", &good_record());
        let (c, _) = client(server.port, "job", "c", vec![]);
        until("a discovers c", || {
            dir_a.peers.borrow().contains(&"c".into())
        })
        .await;
        assert!(!dir_a.peers.borrow().contains(&"b".into()));
        // Peer records expire after 5 s without a heartbeat: refresh it.
        inject(&server, "job", "b", &good_record());
        dir_a.reject.borrow_mut().clear();
        until("a adds b once accepted", || {
            dir_a.peers.borrow().contains(&"b".into())
        })
        .await;

        // A previously valid peer whose record turns bad is removed, then re-added.
        let removed_before = dir_a.removed.borrow().len();
        inject(&server, "job", "b", "{not json");
        until("a drops broken b", || {
            !dir_a.peers.borrow().contains(&"b".into())
        })
        .await;
        assert!(dir_a.removed.borrow().len() > removed_before);
        inject(&server, "job", "b", &good_record());
        until("a re-adds b", || dir_a.peers.borrow().contains(&"b".into())).await;
        assert!(dir_a.peers.borrow().contains(&"c".into()));
        a.close().await.unwrap();
        c.close().await.unwrap();
    });
}

fn b64(text: &str) -> String {
    use base64::engine::general_purpose::STANDARD as B64;
    use base64::Engine as _;
    B64.encode(text)
}

/// Write `value` at `suffix` below the namespace root of the fake server's store.
fn put(server: &FakeServer, ns: &str, suffix: &str, value: &str) {
    let key = format!("/nixl_ssd_pooling/tcpstore/v1/{}/{suffix}", b64(ns));
    server
        .store
        .lock()
        .unwrap()
        .insert(key.into_bytes(), value.as_bytes().to_vec());
}

/// The non-empty value at `suffix` below the namespace root.
fn get(server: &FakeServer, ns: &str, suffix: &str) -> Option<String> {
    let key = format!("/nixl_ssd_pooling/tcpstore/v1/{}/{suffix}", b64(ns));
    let map = server.store.lock().unwrap();
    map.get(key.as_bytes())
        .filter(|v| !v.is_empty())
        .map(|v| String::from_utf8(v.clone()).unwrap())
}

fn unix_now() -> u64 {
    (rand_suffix() / 1_000_000_000) as u64
}

/// A member record of another incarnation at `epoch`.
fn other_member(epoch: u64) -> String {
    format!(
        r#"{{"instance":"other","epoch":{epoch},"timestamp":{},"online":false}}"#,
        unix_now()
    )
}

#[test]
fn lost_reply_of_the_claim_is_recognised() {
    let server = FakeServer::start();
    *server.lose_reply.lock().unwrap() = Some(b"member/YQ==".to_vec());
    run(async {
        let a = bare_client(
            server.port,
            "job",
            "a",
            vec![disk(0, "uuid-a")],
            Duration::from_millis(500),
        );
        until("claim applied", || {
            get(&server, "job", "member/YQ==").is_some()
        })
        .await;
        *server.lose_reply.lock().unwrap() = None;
        until("registered", || a.registered()).await;
        let member = get(&server, "job", "member/YQ==").unwrap();
        assert!(member.contains("\"epoch\":1"), "{member}");
        assert!(!a.fenced());
        a.close().await.unwrap();
    });
}

#[test]
fn replacement_after_a_failed_claim_fences() {
    let server = FakeServer::start();
    *server.lose_reply.lock().unwrap() = Some(b"member/YQ==".to_vec());
    run(async {
        let a = bare_client(server.port, "job", "a", vec![], Duration::from_millis(500));
        until("claim applied", || {
            get(&server, "job", "member/YQ==").is_some()
        })
        .await;
        // Another incarnation takes the slot (epoch >= ours) before the retry.
        let newer = other_member(1);
        put(&server, "job", "member/YQ==", &newer);
        *server.lose_reply.lock().unwrap() = None;
        until("fenced", || a.fenced()).await;
        assert!(!a.registered());
        // The newer record is untouched.
        assert_eq!(get(&server, "job", "member/YQ==").unwrap(), newer);
        a.close().await.unwrap();
        assert_eq!(get(&server, "job", "member/YQ==").unwrap(), newer);
    });
}

#[test]
fn close_without_a_confirmed_claim_is_quick_and_clean() {
    let server = FakeServer::start();
    *server.lose_reply.lock().unwrap() = Some(b"member/YQ==".to_vec());
    run(async {
        let a = bare_client(server.port, "job", "a", vec![], Duration::from_millis(500));
        until("claim applied", || {
            get(&server, "job", "member/YQ==").is_some()
        })
        .await;
        let start = Instant::now();
        a.close().await.unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));
    });
}

#[test]
fn failing_disk_registration_keeps_the_claim_fresh_and_sees_replacement() {
    let server = FakeServer::start();
    *server.drop_key.lock().unwrap() = Some(b"disk/".to_vec());
    run(async {
        let (a, _) = client(server.port, "job", "a", vec![disk(0, "uuid-a")]);
        until("claimed", || get(&server, "job", "member/YQ==").is_some()).await;
        // Age the member record: the retries must refresh the timestamp.
        let mut record: serde_json::Value =
            serde_json::from_str(&get(&server, "job", "member/YQ==").unwrap()).unwrap();
        record["timestamp"] = 0.into();
        put(&server, "job", "member/YQ==", &record.to_string());
        until("timestamp refreshed", || {
            let record: serde_json::Value =
                serde_json::from_str(&get(&server, "job", "member/YQ==").unwrap()).unwrap();
            record["timestamp"].as_u64().unwrap() + 5 >= unix_now()
        })
        .await;
        assert!(!a.registered() && !a.fenced());
        // A newer incarnation takes the slot: the retries notice and stop writing.
        put(&server, "job", "member/YQ==", &other_member(2));
        until("fenced", || a.fenced()).await;
        a.close().await.unwrap();
    });
}

/// Store `ids` (JSON array text) as the owners of `key`.
fn put_key(server: &FakeServer, key: &str, disks: &str) {
    put(
        server,
        "job",
        &format!("key/{}:{}", b64("ns"), b64(key)),
        disks,
    );
}

fn put_disk(server: &FakeServer, uuid: &str, owner: &str, instance: &str, status: &str) {
    let record = format!(
        r#"{{"owner":"{owner}","instance":"{instance}","disk_uuid":"{uuid}","generation":"1","status":"{status}"}}"#
    );
    put(server, "job", &format!("disk/{}", b64(uuid)), &record);
}

fn put_member(server: &FakeServer, owner: &str, instance: &str, age: u64) {
    let record = format!(
        r#"{{"instance":"{instance}","epoch":1,"timestamp":{},"online":true,
            "transfer":{{"backend":"UCX","metadata":"AQID"}}}}"#,
        unix_now() - age
    );
    put(server, "job", &format!("member/{}", b64(owner)), &record);
}

fn ident(key: &str) -> (String, Vec<u8>) {
    ("ns".to_string(), key.as_bytes().to_vec())
}

#[test]
fn find_remote_skips_dead_owners_and_fails_on_corrupt_records() {
    let server = FakeServer::start();
    run(async {
        let (a, _) = client(server.port, "job", "a", vec![disk(0, "uuid-a")]);
        let (b, _) = client(server.port, "job", "b", vec![disk(0, "uuid-b")]);
        let (r, _) = client(server.port, "job", "r", vec![]);
        until("registered", || {
            a.registered() && b.registered() && r.registered()
        })
        .await;
        for (client, stored) in [(&a, &["both", "only_a"][..]), (&b, &["both", "only_b"][..])] {
            let changes = stored
                .iter()
                .map(|k| change(KeyChangeKind::Stored, k.as_bytes(), 0))
                .collect::<Vec<_>>();
            client
                .on_key_changes(KeyChanges::from(changes))
                .await
                .unwrap();
        }
        // Owners that are gone: unknown (no member record), expired heartbeat, a replaced
        // incarnation (b's disk record names an older instance), an unusable member record, and
        // an offline disk.
        put_disk(&server, "uuid-ghost", "ghost", "inc-g", "online");
        put_disk(&server, "uuid-stale", "stale", "inc-s", "online");
        put_member(&server, "stale", "inc-s", 60);
        put_disk(&server, "uuid-old", "b", "old-incarnation", "online");
        put_disk(&server, "uuid-broken", "broken", "inc-x", "online");
        put(
            &server,
            "job",
            &format!("member/{}", b64("broken")),
            "{not json",
        );
        put_disk(&server, "uuid-off", "a", "inc-off", "offline");
        let all_dead = r#"["uuid-ghost","uuid-stale","uuid-old","uuid-broken","uuid-off"]"#;
        put_key(&server, "dead", all_dead);
        put_key(&server, "mixed", r#"["uuid-ghost","uuid-b","uuid-stale"]"#);
        let ids: Vec<_> = ["both", "only_a", "only_b", "dead", "mixed", "none"]
            .iter()
            .map(|k| ident(k))
            .collect();
        let deadline = Instant::now() + Duration::from_secs(15);
        let hints = loop {
            // Both owners must be online (transfer metadata announced) first.
            let hints = RemoteKeyLookup::find_remote(&*r, ids.clone())
                .await
                .unwrap();
            if hints.contains_key(&ids[0]) && hints[&ids[0]].len() == 2 {
                break hints;
            }
            assert!(Instant::now() < deadline, "{hints:?}");
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        let owners = |hints: &ssd_pooling::types::LocationHints, i: usize| {
            let mut v = hints.get(&ids[i]).cloned().unwrap_or_default();
            v.sort();
            v
        };
        assert_eq!(owners(&hints, 0), ["a", "b"]);
        assert_eq!(owners(&hints, 1), ["a"]);
        assert_eq!(owners(&hints, 2), ["b"]);
        assert!(owners(&hints, 3).is_empty(), "{hints:?}");
        assert_eq!(owners(&hints, 4), ["b"]);
        assert!(owners(&hints, 5).is_empty());

        // A retired owner (graceful close) is a miss, the other owner stays.
        a.close().await.unwrap();
        let hints = RemoteKeyLookup::find_remote(&*r, ids.clone())
            .await
            .unwrap();
        assert_eq!(owners(&hints, 0), ["b"]);
        assert!(owners(&hints, 1).is_empty());
        assert_eq!(owners(&hints, 2), ["b"]);

        // Corrupt catalog data is still an error.
        put(
            &server,
            "job",
            &format!("disk/{}", b64("uuid-corrupt")),
            "{not json",
        );
        put(
            &server,
            "job",
            &format!("disk/{}", b64("uuid-partial")),
            r#"{"owner":"b"}"#,
        );
        put_key(&server, "corrupt-disk", r#"["uuid-corrupt"]"#);
        put_key(&server, "partial-disk", r#"["uuid-partial"]"#);
        put_key(&server, "missing-disk", r#"["uuid-nowhere"]"#);
        put_key(&server, "corrupt-key", "{");
        for key in [
            "corrupt-disk",
            "partial-disk",
            "missing-disk",
            "corrupt-key",
        ] {
            let result = RemoteKeyLookup::find_remote(&*r, vec![ident(key)]).await;
            assert!(result.is_err(), "{key}: {result:?}");
        }
        // The healthy keys still resolve in a lookup of their own.
        let hints = RemoteKeyLookup::find_remote(&*r, vec![ident("only_b")])
            .await
            .unwrap();
        assert_eq!(hints[&ident("only_b")], ["b"]);
        b.close().await.unwrap();
        r.close().await.unwrap();
    });
}
