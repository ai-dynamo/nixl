// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The etcd client asks for serializable (stale-tolerant) reads exactly where staleness is
//! harmless. A fake gateway records every request body the client really sends, so a request
//! option that is configured but never reaches the wire fails here. Needs no etcd binary.

use std::cell::Cell;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use ssd_pooling::directory::{PeerDirectory, PeerDirectoryError};
use ssd_pooling::etcd::codec::{decode_base64, encode_base64};
use ssd_pooling::etcd::{EtcdClient, EtcdConfig};
use ssd_pooling::types::{LocalAgentInfo, PeerEndpoint};

type Log = Arc<Mutex<Vec<(String, Value)>>>;

struct NoPeers;

impl PeerDirectory for NoPeers {
    fn add_peer(&self, _: &str, _: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        Ok(())
    }
    fn update_peer(&self, _: &str, _: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        Ok(())
    }
    fn remove_peer(&self, _: &str) {}
}

fn unb64(text: &str) -> String {
    String::from_utf8(decode_base64(text).unwrap()).unwrap()
}

/// Answer one range operation. A key under `keyloc/` lives on disk 1; `diskid-lookup/1` is
/// only known to a linearizable read (the fake replica "lags" for serializable ones).
fn range_reply(range: &Value) -> Value {
    let key = unb64(range["key"].as_str().unwrap());
    let stale = range["serializable"] == json!(true);
    let value = if key.contains("/keyloc/") {
        Some("1".to_owned())
    } else if key.ends_with("/diskid-lookup/1") && !stale {
        Some(
            json!({"owner": "ghost", "instance_id": "i", "disk_uuid": "u",
                   "generation": "g", "status": "online"})
            .to_string(),
        )
    } else {
        None
    };
    let kvs: Vec<Value> = value
        .map(|v| {
            json!({"key": encode_base64(key.as_bytes()), "value": encode_base64(v.as_bytes()),
                   "mod_revision": "3"})
        })
        .into_iter()
        .collect();
    json!({"header": {"revision": "5"}, "kvs": kvs})
}

fn reply_for(path: &str, body: &Value) -> String {
    match path {
        "/v3/kv/range" if body.get("range_end").is_some() => range_reply_prefix(),
        "/v3/kv/range" => range_reply(body).to_string(),
        "/v3/kv/txn" => {
            let ops = body["success"].as_array().cloned().unwrap_or_default();
            let responses: Vec<Value> = ops
                .iter()
                .map(|op| match op.get("request_range") {
                    Some(range) => json!({"response_range": range_reply(range)}),
                    None => json!({"response_put": {}}),
                })
                .collect();
            json!({"succeeded": true, "responses": responses}).to_string()
        }
        _ => "{}".to_owned(),
    }
}

fn range_reply_prefix() -> String {
    json!({"header": {"revision": "5"}}).to_string()
}

fn serve_connection(mut stream: TcpStream, log: Log) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let (head_len, length) = loop {
            if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
                let length = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .map_or(0, |v| v.trim().parse().unwrap());
                break (end + 4, length);
            }
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        };
        while buf.len() < head_len + length {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        let head = String::from_utf8_lossy(&buf[..head_len]).into_owned();
        let path = head.split_whitespace().nth(1).unwrap().to_owned();
        let body: Value = serde_json::from_slice(&buf[head_len..head_len + length]).unwrap();
        buf.drain(..head_len + length);
        let reply = reply_for(&path, &body);
        log.lock().unwrap().push((path.clone(), body));
        // The watch ends at once; the client reopens it after its retry delay.
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            reply.len(),
            reply
        );
        if stream.write_all(response.as_bytes()).is_err() {
            return;
        }
    }
}

/// Fake gateway on a free port; returns its URL and the request log.
fn fake_gateway() -> (String, Log) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let log: Log = Arc::default();
    let shared = log.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let log = shared.clone();
            std::thread::spawn(move || serve_connection(stream, log));
        }
    });
    (url, log)
}

fn run<F: std::future::Future>(f: F) -> F::Output {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&rt, f)
}

fn client(url: &str) -> Rc<EtcdClient> {
    let mut cfg = EtcdConfig::new(vec![url.to_owned()]);
    cfg.namespace = Some("/ser".to_owned());
    cfg.retry = Duration::from_millis(50);
    let info = LocalAgentInfo {
        name: "me".into(),
        incarnation: "inc".into(),
        transfer: None,
    };
    EtcdClient::new(cfg, &info, Rc::new(NoPeers)).unwrap()
}

/// Every range operation of a request body (plain range or inside a transaction).
fn ranges(body: &Value) -> Vec<&Value> {
    let mut out: Vec<&Value> = Vec::new();
    for branch in ["success", "failure"] {
        for op in body[branch].as_array().into_iter().flatten() {
            out.extend(op.get("request_range"));
        }
    }
    if body.get("key").is_some() {
        out.push(body);
    }
    out
}

fn is_serializable(range: &Value) -> bool {
    range["serializable"] == json!(true)
}

fn find_remote_ids() -> Vec<(String, Vec<u8>)> {
    vec![("ns".into(), b"k1".to_vec()), ("ns".into(), b"k2".to_vec())]
}

#[test]
fn lookups_are_serializable_and_retry_missing_disk_records_strongly() {
    let (url, log) = fake_gateway();
    run(async {
        let hints = client(&url).find_remote(find_remote_ids()).await.unwrap();
        assert!(
            hints.is_empty(),
            "owner 'ghost' is not a live peer: {hints:?}"
        );
    });
    let log = log.lock().unwrap();
    let txns: Vec<&Value> = log.iter().map(|(_, b)| b).collect();
    // keyloc read, diskid-lookup read, then the linearizable re-read of the missing record.
    assert_eq!(txns.len(), 3, "{txns:?}");
    assert!(log.iter().all(|(p, _)| p == "/v3/kv/txn"));
    for stale in &txns[..2] {
        let r = ranges(stale);
        assert!(
            !r.is_empty() && r.iter().all(|r| is_serializable(r)),
            "{stale}"
        );
        assert!(stale.get("compare").is_none());
    }
    let strong = ranges(txns[2]);
    assert_eq!(strong.len(), 1);
    assert!(!is_serializable(strong[0]), "{}", txns[2]);
}

/// Delete must reach every owner whose announcement completed: its lookup reads linearizably.
#[test]
fn the_fresh_lookup_of_a_delete_is_linearizable() {
    let (url, log) = fake_gateway();
    run(async {
        let hints = client(&url)
            .find_remote_fresh(find_remote_ids())
            .await
            .unwrap();
        assert!(
            hints.is_empty(),
            "owner 'ghost' is not a live peer: {hints:?}"
        );
    });
    let log = log.lock().unwrap();
    // keyloc read and diskid-lookup read; a linearizable read needs no strong re-read.
    assert_eq!(log.len(), 2, "{log:?}");
    for (path, body) in log.iter() {
        assert_eq!(path, "/v3/kv/txn");
        let r = ranges(body);
        assert!(
            !r.is_empty() && r.iter().all(|r| !is_serializable(r)),
            "{body}"
        );
    }
}

/// Discovery snapshot: serializable. Everything that feeds a write decision (own record,
/// catalog registration, compare-and-swap transactions) and the watch: not.
#[test]
fn background_traffic_uses_serializable_only_for_the_membership_snapshot() {
    let (url, log) = fake_gateway();
    let registered = Rc::new(Cell::new(false));
    run(async {
        let c = client(&url);
        c.start();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !(c.registered() && log.lock().unwrap().iter().any(|(p, _)| p == "/v3/watch")) {
            assert!(Instant::now() < deadline, "client never registered");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        registered.set(true);
        c.close().await.unwrap();
    });
    assert!(registered.get());
    let log = log.lock().unwrap();
    let mut snapshots = 0;
    let mut own_reads = 0;
    for (path, body) in log.iter() {
        match path.as_str() {
            "/v3/kv/range" if body.get("range_end").is_some() => {
                snapshots += 1;
                assert!(
                    is_serializable(body),
                    "snapshot must be serializable: {body}"
                );
            }
            "/v3/kv/range" => {
                own_reads += 1;
                assert!(
                    !is_serializable(body),
                    "own record read feeds the CAS: {body}"
                );
            }
            "/v3/watch" => {
                assert!(!body.to_string().contains("serializable"), "{body}");
            }
            _ => {
                assert!(body.get("compare").is_some() || !ranges(body).is_empty());
                assert!(
                    ranges(body).iter().all(|r| !is_serializable(r)),
                    "transaction must stay linearizable: {body}"
                );
            }
        }
    }
    assert!(snapshots >= 1 && own_reads >= 1, "{log:?}");
}
