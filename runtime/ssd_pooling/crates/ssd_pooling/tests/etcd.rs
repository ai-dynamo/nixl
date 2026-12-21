// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Integration tests against a throwaway local etcd (`NIXL_SSD_POOLING_ETCD_BINARY` or `etcd` on PATH).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use ssd_pooling::directory::{PeerDirectory, PeerDirectoryError};
use ssd_pooling::etcd::{EtcdClient, EtcdConfig, EtcdDisk, HttpClient};
use ssd_pooling::events::{KeyChange, KeyChangeObserver, KeyChanges};
use ssd_pooling::types::{KeyChangeKind, LocalAgentInfo, PeerEndpoint, TransferMetadata};

fn etcd_binary() -> Option<String> {
    if let Ok(b) = std::env::var("NIXL_SSD_POOLING_ETCD_BINARY") {
        return Some(b);
    }
    std::env::var("PATH")
        .ok()?
        .split(':')
        .map(|d| PathBuf::from(d).join("etcd"))
        .find(|p| p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
}

fn free_port() -> u16 {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

struct EtcdServer {
    child: Child,
    dir: PathBuf,
    url: String,
}

impl EtcdServer {
    fn start(binary: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "ssd_pooling-etcd-{}-{}",
            std::process::id(),
            free_port()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let port = free_port();
        let mut peer = free_port();
        while peer == port {
            peer = free_port();
        }
        let url = format!("http://127.0.0.1:{port}");
        let peer_url = format!("http://127.0.0.1:{peer}");
        let log = std::fs::File::create(dir.join("etcd.log")).unwrap();
        let child = Command::new(binary)
            .args(["--name", "test", "--data-dir"])
            .arg(dir.join("data"))
            .args([
                "--listen-client-urls",
                &url,
                "--advertise-client-urls",
                &url,
            ])
            .args(["--listen-peer-urls", &peer_url])
            .args(["--initial-advertise-peer-urls", &peer_url])
            .args(["--initial-cluster", &format!("test={peer_url}")])
            .stdout(Stdio::from(log.try_clone().unwrap()))
            .stderr(Stdio::from(log))
            .spawn()
            .unwrap();
        let mut server = EtcdServer { child, dir, url };
        server.wait_ready(port);
        server
    }

    fn wait_ready(&mut self, port: u16) {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                panic!("etcd exited early ({status}), see {:?}", self.dir);
            }
            if let Ok(mut s) = TcpStream::connect((Ipv4Addr::LOCALHOST, port)) {
                let _ = s.write_all(
                    b"GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                );
                let mut reply = String::new();
                let _ = s.read_to_string(&mut reply);
                if reply.contains("\"health\":\"true\"") {
                    return;
                }
            }
            assert!(Instant::now() < deadline, "etcd did not become healthy");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for EtcdServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Run `f` on a current-thread runtime + LocalSet, like the agent thread.
fn run<F: Future>(f: F) -> F::Output {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&rt, f)
}

macro_rules! server {
    () => {
        match etcd_binary() {
            Some(b) => EtcdServer::start(&b),
            None => {
                eprintln!("etcd binary not found; skipping");
                return;
            }
        }
    };
}

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[derive(Default)]
struct Peers {
    events: RefCell<Vec<String>>,
    map: RefCell<BTreeMap<String, PeerEndpoint>>,
}

impl Peers {
    fn has(&self, owner: &str) -> bool {
        self.map.borrow().contains_key(owner)
    }
    fn blob(&self, owner: &str) -> Option<Vec<u8>> {
        self.map
            .borrow()
            .get(owner)
            .map(|e| e.transfer.blob.clone())
    }
    fn events(&self) -> Vec<String> {
        self.events.borrow().clone()
    }
}

impl PeerDirectory for Peers {
    fn add_peer(&self, owner: &str, ep: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        self.events.borrow_mut().push(format!("add:{owner}"));
        if self.has(owner) {
            return Err(PeerDirectoryError::AlreadyExists(owner.into()));
        }
        self.map.borrow_mut().insert(owner.into(), ep);
        Ok(())
    }
    fn update_peer(&self, owner: &str, ep: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        self.events.borrow_mut().push(format!("update:{owner}"));
        self.map.borrow_mut().insert(owner.into(), ep);
        Ok(())
    }
    fn remove_peer(&self, owner: &str) {
        self.events.borrow_mut().push(format!("remove:{owner}"));
        self.map.borrow_mut().remove(owner);
    }
}

fn namespace(tag: &str) -> String {
    format!("/test-{tag}-{}", std::process::id())
}

fn config(url: &str, ns: &str) -> EtcdConfig {
    let mut c = EtcdConfig::new(vec![url.to_owned()]);
    c.namespace = Some(ns.to_owned());
    c.retry = Duration::from_millis(100);
    c.expiry_interval = Duration::from_millis(100);
    c
}

fn info(name: &str, incarnation: &str) -> LocalAgentInfo {
    LocalAgentInfo {
        name: name.into(),
        incarnation: incarnation.into(),
        transfer: None,
    }
}

fn transfer(blob: &[u8]) -> TransferMetadata {
    TransferMetadata {
        backend: "UCX".into(),
        blob: blob.to_vec(),
    }
}

fn disk(device_id: u64, uuid: &str) -> EtcdDisk {
    EtcdDisk {
        device_id,
        uuid: uuid.into(),
        generation: "g1".into(),
        numa_node: Some(0),
    }
}

fn change(kind: KeyChangeKind, key: &str, device_id: u64) -> KeyChange {
    KeyChange {
        kind,
        identity: ("ns".into(), key.as_bytes().to_vec()),
        device_id,
        repeated: false,
    }
}

async fn raw_get(http: &HttpClient, key: &str) -> Option<String> {
    let r = http
        .request("/v3/kv/range", &json!({"key": b64(key)}))
        .await
        .unwrap();
    let kv = r.get("kvs")?.as_array()?.first()?.clone();
    let v = unb64(kv["value"].as_str().unwrap());
    Some(v)
}

fn b64(s: &str) -> String {
    ssd_pooling::etcd::codec::encode_base64(s.as_bytes())
}

fn unb64(s: &str) -> String {
    String::from_utf8(ssd_pooling::etcd::codec::decode_base64(s).unwrap()).unwrap()
}

async fn raw_put(http: &HttpClient, key: &str, value: &str) {
    http.request("/v3/kv/put", &json!({"key": b64(key), "value": b64(value)}))
        .await
        .unwrap();
}

#[test]
fn publish_discover_watch_and_offline() {
    let server = server!();
    run(async {
        let ns = namespace("member");
        let pa = Rc::new(Peers::default());
        let pb = Rc::new(Peers::default());
        let a = EtcdClient::new(config(&server.url, &ns), &info("a", "inc-a"), pa.clone()).unwrap();
        let b = EtcdClient::new(config(&server.url, &ns), &info("b", "inc-b"), pb.clone()).unwrap();
        a.start();
        b.start();
        wait_until("a registered", || a.registered()).await;
        wait_until("b registered", || b.registered()).await;
        // Without transfer metadata a peer is not reachable, hence not announced.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!pb.has("a"));
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let rec = raw_get(&http, &format!("{ns}/ssd_pooling/client-status/a"))
            .await
            .unwrap();
        let rec: Value = serde_json::from_str(&rec).unwrap();
        assert_eq!(rec["status"], "online");
        assert_eq!(rec["instance_id"], "inc-a");
        assert!(rec.get("transfer").is_none());

        a.publish_transfer(transfer(b"blob-1"));
        wait_until("b sees a", || pb.has("a")).await;
        assert_eq!(pb.blob("a").unwrap(), b"blob-1");
        // The watch (not a snapshot) delivers later changes.
        a.publish_transfer(transfer(b"blob-2"));
        wait_until("b sees update", || {
            pb.blob("a").as_deref() == Some(b"blob-2")
        })
        .await;
        assert_eq!(pb.events(), ["add:a", "update:a"]);
        assert!(!pa.has("a"), "own record is skipped");
        assert_eq!(b.discovered_peers(), ["a"]);

        // A new client discovers existing peers from the snapshot.
        let pc = Rc::new(Peers::default());
        let c = EtcdClient::new(config(&server.url, &ns), &info("c", "inc-c"), pc.clone()).unwrap();
        c.start();
        wait_until("c snapshot", || pc.has("a")).await;

        // Invalid records are ignored (and never reach the manager).
        raw_put(
            &http,
            &format!("{ns}/ssd_pooling/client-status/bad"),
            "{not json",
        )
        .await;
        raw_put(&http, &format!("{ns}/ssd_pooling/client-status/x/y"), "{}").await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!pb.has("bad") && !pb.has("x/y"));

        // Close publishes offline, which removes the peer on the others.
        a.close().await.unwrap();
        let rec = raw_get(&http, &format!("{ns}/ssd_pooling/client-status/a"))
            .await
            .unwrap();
        assert!(rec.contains("\"offline\""));
        wait_until("b removes a", || !pb.has("a")).await;
        wait_until("c removes a", || !pc.has("a")).await;
        b.close().await.unwrap();
        c.close().await.unwrap();
    });
}

#[test]
fn heartbeat_expiry_and_stale_records() {
    let server = server!();
    run(async {
        let ns = namespace("expire");
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let record = |ts: u64| {
            json!({"status": "online", "timestamp": ts, "instance_id": "i",
                   "disks": [], "transfer": {"backend": "UCX", "metadata": b64("m")}})
            .to_string()
        };
        // Already stale at discovery: ignored.
        raw_put(
            &http,
            &format!("{ns}/ssd_pooling/client-status/old"),
            &record(now - 100),
        )
        .await;
        raw_put(
            &http,
            &format!("{ns}/ssd_pooling/client-status/fresh"),
            &record(now),
        )
        .await;
        let peers = Rc::new(Peers::default());
        let mut cfg = config(&server.url, &ns);
        cfg.peer_ttl = Duration::from_secs(3);
        let client = EtcdClient::new(cfg, &info("me", "inc-me"), peers.clone()).unwrap();
        client.start();
        wait_until("fresh discovered", || peers.has("fresh")).await;
        assert!(!peers.has("old"));
        // The heartbeat never advances: the expiry sweep drops it.
        wait_until("fresh expires", || !peers.has("fresh")).await;
        assert_eq!(peers.events(), ["add:fresh", "remove:fresh"]);
        client.close().await.unwrap();
    });
}

#[test]
fn replacement_incarnation_fences_the_old_one() {
    let server = server!();
    run(async {
        let ns = namespace("fence");
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let key = format!("{ns}/ssd_pooling/client-status/a");
        let mut fast = config(&server.url, &ns);
        fast.heartbeat = Duration::from_millis(100);
        let old = EtcdClient::new(fast, &info("a", "old"), Rc::new(Peers::default())).unwrap();
        old.start();
        wait_until("old registered", || old.registered()).await;
        // A replacement takes over the record while the old one still heartbeats; the old
        // incarnation's next compare-and-swap fails and it is fenced for good.
        let new = EtcdClient::new(
            config(&server.url, &ns),
            &info("a", "new"),
            Rc::new(Peers::default()),
        )
        .unwrap();
        new.start();
        wait_until("new registered", || new.registered()).await;
        wait_until("old fenced", || old.fenced()).await;
        let rec: Value = serde_json::from_str(&raw_get(&http, &key).await.unwrap()).unwrap();
        assert_eq!(rec["instance_id"], "new");
        old.close().await.unwrap(); // must not touch the replacement's record
        let rec: Value = serde_json::from_str(&raw_get(&http, &key).await.unwrap()).unwrap();
        assert_eq!(rec["instance_id"], "new");
        assert_eq!(rec["status"], "online");
        new.close().await.unwrap();
        let rec: Value = serde_json::from_str(&raw_get(&http, &key).await.unwrap()).unwrap();
        assert_eq!(rec["status"], "offline");
    });
}

#[test]
fn find_remote_skips_dead_owners() {
    let server = server!();
    run(async {
        let ns = namespace("lenient");
        let root = format!("{ns}/ssd_pooling/");
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let pb = Rc::new(Peers::default());
        let a = EtcdClient::new(
            config(&server.url, &ns),
            &info("a", "inc-a"),
            Rc::new(Peers::default()),
        )
        .unwrap();
        a.set_disks(vec![disk(1, "uuid-a1")]);
        let b = EtcdClient::new(config(&server.url, &ns), &info("b", "inc-b"), pb.clone()).unwrap();
        b.set_disks(vec![disk(1, "uuid-b1")]);
        a.start();
        wait_until("a catalog", || a.catalog_registered()).await;
        b.start();
        wait_until("b catalog", || b.catalog_registered()).await;
        // Disk 1 belongs to a, disk 2 to b. A third disk 3 belongs to a crashed agent "ghost"
        // whose records were never retired.
        raw_put(
            &http,
            &format!("{root}diskid-lookup/3"),
            &json!({"owner": "ghost", "instance_id": "inc-g", "disk_uuid": "uuid-g",
                    "generation": "g1", "status": "online"})
            .to_string(),
        )
        .await;
        let key = |k: &str| ("ns".to_string(), k.as_bytes().to_vec());
        let (live, dead, both, none) = (key("live"), key("dead"), key("both"), key("none"));
        raw_put(&http, &format!("{root}keyloc/ns/live"), "2").await;
        raw_put(&http, &format!("{root}keyloc/ns/dead"), "3").await;
        raw_put(&http, &format!("{root}keyloc/ns/both"), "1,2,3").await;
        a.publish_transfer(transfer(b"x"));
        wait_until("b sees a", || pb.has("a")).await;
        let hints = b
            .find_remote(vec![live.clone(), dead.clone(), both.clone(), none.clone()])
            .await
            .unwrap();
        assert_eq!(hints.len(), 2, "{hints:?}");
        assert_eq!(hints[&live], ["b"]);
        assert_eq!(hints[&both], ["a", "b"]);
        assert!(!hints.contains_key(&dead) && !hints.contains_key(&none));

        // A missing diskid-lookup record is still corrupt data, not a dead owner.
        raw_put(&http, &format!("{root}keyloc/ns/orphan"), "99").await;
        let err = b.find_remote(vec![key("orphan")]).await.unwrap_err();
        assert!(err.to_string().contains("unresolved"), "{err}");
        a.close().await.unwrap();
        b.close().await.unwrap();
    });
}

#[test]
fn directory_rejection_does_not_abort_discovery() {
    struct Picky(Peers);
    impl PeerDirectory for Picky {
        fn add_peer(&self, owner: &str, ep: PeerEndpoint) -> Result<(), PeerDirectoryError> {
            if owner == "p2" {
                self.0.events.borrow_mut().push(format!("reject:{owner}"));
                return Err(PeerDirectoryError::Invalid(owner.into()));
            }
            self.0.add_peer(owner, ep)
        }
        fn update_peer(&self, owner: &str, ep: PeerEndpoint) -> Result<(), PeerDirectoryError> {
            self.0.update_peer(owner, ep)
        }
        fn remove_peer(&self, owner: &str) {
            self.0.remove_peer(owner)
        }
    }
    let server = server!();
    run(async {
        let ns = namespace("picky");
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let record = |name: &str| {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs();
            json!({"status": "online", "instance_id": format!("inc-{name}"),
                   "timestamp": now, "transfer": {"backend": "UCX",
                   "metadata": ssd_pooling::etcd::codec::encode_base64(name.as_bytes())}})
            .to_string()
        };
        for name in ["p1", "p2", "p3"] {
            raw_put(
                &http,
                &format!("{ns}/ssd_pooling/client-status/{name}"),
                &record(name),
            )
            .await;
        }
        let peers = Rc::new(Picky(Peers::default()));
        let c =
            EtcdClient::new(config(&server.url, &ns), &info("c", "inc-c"), peers.clone()).unwrap();
        c.start();
        wait_until("p1 and p3 discovered", || {
            peers.0.has("p1") && peers.0.has("p3")
        })
        .await;
        assert!(!peers.0.has("p2"));
        assert_eq!(c.discovered_peers(), ["p1", "p3"]);
        // The watch survives: a later peer still arrives; so does a retried add of the rejected peer's record.
        raw_put(
            &http,
            &format!("{ns}/ssd_pooling/client-status/p4"),
            &record("p4"),
        )
        .await;
        wait_until("p4 via watch", || peers.0.has("p4")).await;
        raw_put(
            &http,
            &format!("{ns}/ssd_pooling/client-status/p2"),
            &record("p2"),
        )
        .await;
        raw_put(
            &http,
            &format!("{ns}/ssd_pooling/client-status/p5"),
            &record("p5"),
        )
        .await;
        wait_until("p5 via watch", || peers.0.has("p5")).await;
        assert!(!peers.0.has("p2"));
        assert_eq!(c.discovered_peers(), ["p1", "p3", "p4", "p5"]);
        c.close().await.unwrap();
    });
}

#[test]
fn catalog_announce_and_find_remote() {
    let server = server!();
    run(async {
        let ns = namespace("catalog");
        let root = format!("{ns}/ssd_pooling/");
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let a = EtcdClient::new(
            config(&server.url, &ns),
            &info("a", "inc-a"),
            Rc::new(Peers::default()),
        )
        .unwrap();
        a.set_disks(vec![disk(1, "uuid-a1"), disk(2, "uuid-a2")]);
        let pb = Rc::new(Peers::default());
        let b = EtcdClient::new(config(&server.url, &ns), &info("b", "inc-b"), pb.clone()).unwrap();
        b.set_disks(vec![disk(1, "uuid-b1")]);
        // Disk ids are handed out in registration order, so register `a` before starting `b`
        // (starting both at once makes the allocation order a race).
        a.start();
        wait_until("a catalog", || a.catalog_registered()).await;
        b.start();
        wait_until("b catalog", || b.catalog_registered()).await;
        assert_eq!(a.disk_id(1), Some(1));
        assert_eq!(a.disk_id(2), Some(2));
        assert_eq!(b.disk_id(1), Some(3));
        assert_eq!(
            raw_get(&http, &format!("{root}diskid-next")).await.unwrap(),
            "4"
        );
        assert_eq!(
            raw_get(&http, &format!("{root}diskuuid/uuid-a2"))
                .await
                .unwrap(),
            "2"
        );
        let lookup: Value = serde_json::from_str(
            &raw_get(&http, &format!("{root}diskid-lookup/1"))
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(lookup["owner"], "a");
        assert_eq!(lookup["instance_id"], "inc-a");
        assert_eq!(lookup["status"], "online");
        assert_eq!(lookup["numa_node"], 0);

        a.on_key_changes(KeyChanges::from(vec![
            change(KeyChangeKind::Stored, "k1", 1),
            change(KeyChangeKind::Stored, "k2", 2),
            change(KeyChangeKind::Stored, "k1", 2), // k1 on two disks
            change(KeyChangeKind::Stored, "k1", 1), // idempotent
        ]))
        .await
        .unwrap();
        b.on_key_changes(KeyChanges::from(vec![change(
            KeyChangeKind::Stored,
            "k1",
            1,
        )]))
        .await
        .unwrap();
        assert_eq!(
            raw_get(&http, &format!("{root}keyloc/ns/k1"))
                .await
                .unwrap(),
            "1,2,3"
        );
        assert_eq!(
            raw_get(&http, &format!("{root}keyloc/ns/k2"))
                .await
                .unwrap(),
            "2"
        );

        // b must discover a (with transfer metadata) before it resolves a's disks.
        a.publish_transfer(transfer(b"x"));
        wait_until("b sees a", || pb.has("a")).await;
        let ids = vec![
            ("ns".to_string(), b"k1".to_vec()),
            ("ns".to_string(), b"k2".to_vec()),
            ("ns".to_string(), b"missing".to_vec()),
        ];
        let hints = b.find_remote(ids.clone()).await.unwrap();
        assert_eq!(hints.len(), 2, "{hints:?}");
        assert_eq!(hints[&ids[0]], ["a", "b"]);
        assert_eq!(hints[&ids[1]], ["a"]);

        // Removal drops one id; the last removal deletes the key.
        a.on_key_changes(KeyChanges::from(vec![
            change(KeyChangeKind::Removed, "k1", 1),
            change(KeyChangeKind::Removed, "k2", 2),
            change(KeyChangeKind::Removed, "nothing", 1),
        ]))
        .await
        .unwrap();
        assert_eq!(
            raw_get(&http, &format!("{root}keyloc/ns/k1"))
                .await
                .unwrap(),
            "2,3"
        );
        assert!(raw_get(&http, &format!("{root}keyloc/ns/k2"))
            .await
            .is_none());

        // Unknown device is a caller bug.
        let err = a
            .on_key_changes(KeyChanges::from(vec![change(
                KeyChangeKind::Stored,
                "z",
                9,
            )]))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("unknown device"), "{err}");

        // A dead owner is skipped (not a failure): a goes offline.
        a.close().await.unwrap();
        let lookup: Value = serde_json::from_str(
            &raw_get(&http, &format!("{root}diskid-lookup/1"))
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(lookup["status"], "offline");
        wait_until("b drops a", || !pb.has("a")).await;
        let hints = b.find_remote(ids[..1].to_vec()).await.unwrap();
        assert_eq!(hints[&ids[0]], ["b"]);
        // Keys that only b holds still resolve.
        let only_b = vec![("ns".to_string(), b"only-b".to_vec())];
        b.on_key_changes(KeyChanges::from(vec![change(
            KeyChangeKind::Stored,
            "only-b",
            1,
        )]))
        .await
        .unwrap();
        let hints = b.find_remote(only_b.clone()).await.unwrap();
        assert_eq!(hints[&only_b[0]], ["b"]);
        b.close().await.unwrap();

        // A restarted agent with the same disk uuids keeps its ids.
        let a2 = EtcdClient::new(
            config(&server.url, &ns),
            &info("a", "inc-a2"),
            Rc::new(Peers::default()),
        )
        .unwrap();
        a2.set_disks(vec![disk(7, "uuid-a2"), disk(8, "uuid-a1")]);
        a2.start();
        wait_until("a2 catalog", || a2.catalog_registered()).await;
        assert_eq!(a2.disk_id(7), Some(2));
        assert_eq!(a2.disk_id(8), Some(1));
        let lookup: Value = serde_json::from_str(
            &raw_get(&http, &format!("{root}diskid-lookup/1"))
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(lookup["instance_id"], "inc-a2");
        a2.close().await.unwrap();
    });
}

/// Membership only (`key_catalog = false`): peers are discovered and become unreachable on
/// close, but no catalog record is written, announcements are no-ops and a lookup is an error.
#[test]
fn membership_without_key_catalog() {
    let server = server!();
    run(async {
        let ns = namespace("nocatalog");
        let root = format!("{ns}/ssd_pooling/");
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let mut quiet = config(&server.url, &ns);
        quiet.key_catalog = false;
        let pa = Rc::new(Peers::default());
        let a = EtcdClient::new(quiet, &info("a", "inc-a"), pa.clone()).unwrap();
        assert!(!a.key_catalog());
        // A disk handed over by mistake is not published either.
        a.set_disks(vec![disk(1, "uuid-a1")]);
        // A combined client in the same cluster discovers it, and is discovered by it.
        let pb = Rc::new(Peers::default());
        let b = EtcdClient::new(config(&server.url, &ns), &info("b", "inc-b"), pb.clone()).unwrap();
        assert!(b.key_catalog());
        a.start();
        b.start();
        wait_until("a registered", || a.registered()).await;
        wait_until("b registered", || b.registered()).await;
        a.publish_transfer(transfer(b"blob-a"));
        b.publish_transfer(transfer(b"blob-b"));
        wait_until("b sees a", || pb.has("a")).await;
        wait_until("a sees b", || pa.has("b")).await;

        a.on_key_changes(KeyChanges::from(vec![change(
            KeyChangeKind::Stored,
            "k1",
            1,
        )]))
        .await
        .unwrap();
        let err = a.find_remote(vec![("ns".into(), b"k1".to_vec())]).await;
        assert!(err.unwrap_err().to_string().contains("catalog is disabled"));
        assert_eq!(a.disk_id(1), None);
        for key in ["diskuuid/uuid-a1", "diskid-lookup/1", "keyloc/ns/k1"] {
            assert!(
                raw_get(&http, &format!("{root}{key}")).await.is_none(),
                "{key} must not exist"
            );
        }
        // Closing publishes offline; the combined peer drops it.
        a.close().await.unwrap();
        wait_until("b removes a", || !pb.has("a")).await;
        let rec = raw_get(&http, &format!("{root}client-status/a"))
            .await
            .unwrap();
        assert!(rec.contains("\"offline\""));
        b.close().await.unwrap();
    });
}

async fn batch_roundtrip(attempts: Option<usize>, tag: &str) {
    let server = server!();
    let ns = namespace(tag);
    let root = format!("{ns}/ssd_pooling/");
    let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
    let a = EtcdClient::new(
        config(&server.url, &ns),
        &info("a", "inc-a"),
        Rc::new(Peers::default()),
    )
    .unwrap();
    a.set_disks(vec![disk(1, "u1")]);
    if let Some(n) = attempts {
        a.set_batch_attempts_for_test(n);
    }
    a.start();
    wait_until("catalog", || a.catalog_registered()).await;
    // More than 64 keys: several chunks, plus a repeated key that keeps its order.
    let mut changes: Vec<KeyChange> = (0..200)
        .map(|i| change(KeyChangeKind::Stored, &format!("key-{i}"), 1))
        .collect();
    changes.push(change(KeyChangeKind::Removed, "key-3", 1));
    changes.push(change(KeyChangeKind::Stored, "key-3", 1));
    changes.push(change(KeyChangeKind::Removed, "key-4", 1));
    a.on_key_changes(KeyChanges::from(changes)).await.unwrap();
    for i in 0..200 {
        let v = raw_get(&http, &format!("{root}keyloc/ns/key-{i}")).await;
        if i == 4 {
            assert!(v.is_none());
        } else {
            assert_eq!(v.as_deref(), Some("1"), "key-{i}");
        }
    }
    let removals: Vec<KeyChange> = (0..200)
        .map(|i| change(KeyChangeKind::Removed, &format!("key-{i}"), 1))
        .collect();
    a.on_key_changes(KeyChanges::from(removals)).await.unwrap();
    for i in 0..200 {
        assert!(raw_get(&http, &format!("{root}keyloc/ns/key-{i}"))
            .await
            .is_none());
    }
    a.close().await.unwrap();
}

#[test]
fn batched_announce_spans_transactions() {
    run(batch_roundtrip(None, "batch"));
}

#[test]
fn per_key_fallback_announces_and_removes() {
    run(batch_roundtrip(Some(0), "perkey"));
}

#[test]
fn concurrent_writers_keep_all_locations() {
    let server = server!();
    run(async {
        let ns = namespace("race");
        let root = format!("{ns}/ssd_pooling/");
        let http = HttpClient::new(std::slice::from_ref(&server.url)).unwrap();
        let mut clients = Vec::new();
        for n in 0..4 {
            let c = EtcdClient::new(
                config(&server.url, &ns),
                &info(&format!("w{n}"), &format!("inc{n}")),
                Rc::new(Peers::default()),
            )
            .unwrap();
            c.set_disks(vec![disk(1, &format!("race-{n}"))]);
            c.start();
            clients.push(c);
        }
        for c in &clients {
            wait_until("catalog", || c.catalog_registered()).await;
        }
        let keys: Vec<KeyChange> = (0..100)
            .map(|i| change(KeyChangeKind::Stored, &format!("shared-{i}"), 1))
            .collect();
        let futures = clients
            .iter()
            .map(|c| c.on_key_changes(KeyChanges::from(keys.clone())));
        for r in futures::future::join_all(futures).await {
            r.unwrap();
        }
        for i in 0..100 {
            let v = raw_get(&http, &format!("{root}keyloc/ns/shared-{i}"))
                .await
                .unwrap();
            let mut ids: Vec<u32> = v.split(',').map(|x| x.parse().unwrap()).collect();
            ids.sort();
            assert_eq!(ids, [1, 2, 3, 4], "shared-{i}");
        }
        for c in &clients {
            c.close().await.unwrap();
        }
    });
}

#[test]
fn failover_to_second_endpoint() {
    let server = server!();
    run(async {
        let dead = format!("http://127.0.0.1:{}", free_port());
        for hosts in [
            vec![dead.clone(), server.url.clone()],
            vec![server.url.clone(), dead.clone()],
        ] {
            // Plain requests: a failure rotates to the next replica, then it works.
            let http = HttpClient::new(&hosts).unwrap();
            let mut ok = 0;
            for _ in 0..4 {
                if http
                    .request("/v3/kv/range", &json!({"key": b64("x")}))
                    .await
                    .is_ok()
                {
                    ok += 1;
                }
            }
            assert!(ok >= 3, "{ok}");
            assert_eq!(hosts[http.current_endpoint()], server.url);

            // The full client survives a dead first endpoint (retry loops rotate).
            let ns = namespace("failover");
            let mut cfg = config(&server.url, &ns);
            cfg.hosts = hosts.clone();
            let pb = Rc::new(Peers::default());
            let c = EtcdClient::new(cfg.clone(), &info("f", "inc-f"), Rc::new(Peers::default()))
                .unwrap();
            let obs = EtcdClient::new(cfg, &info("obs", "inc-obs"), pb.clone()).unwrap();
            c.start();
            obs.start();
            wait_until("registered", || c.registered() && obs.registered()).await;
            c.publish_transfer(transfer(b"fo"));
            wait_until("observer sees f", || pb.has("f")).await;
            c.close().await.unwrap();
            obs.close().await.unwrap();
        }
    });
}

#[test]
fn failover_when_the_server_dies() {
    let Some(binary) = etcd_binary() else {
        eprintln!("etcd binary not found; skipping");
        return;
    };
    let first = EtcdServer::start(&binary);
    let second = EtcdServer::start(&binary);
    run(async {
        let hosts = vec![first.url.clone(), second.url.clone()];
        let http = HttpClient::new(&hosts).unwrap();
        http.request("/v3/kv/range", &json!({"key": b64("x")}))
            .await
            .unwrap();
        // Kill the replica in use: requests fail over to the other (independent) server.
        let victim = http.current_endpoint();
        let (mut doomed, alive) = if victim == 0 {
            (first, second)
        } else {
            (second, first)
        };
        let _ = doomed.child.kill();
        let _ = doomed.child.wait();
        let mut ok = false;
        for _ in 0..3 {
            if http
                .request("/v3/kv/range", &json!({"key": b64("x")}))
                .await
                .is_ok()
            {
                ok = true;
                break;
            }
        }
        assert!(ok);
        assert_eq!(hosts[http.current_endpoint()], alive.url);
    });
}
