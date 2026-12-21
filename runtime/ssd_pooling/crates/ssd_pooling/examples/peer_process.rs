// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Test subprocess owning one Agent.
//!
//! `peer_process CONFIG_JSON PEERS_JSON`: prints `{"pid":..,"endpoint":..}`, then answers
//! `get_peers` on stdin with a JSON snapshot and exits on `close`.
//! Used by the Python tests through `NIXL_SSD_POOLING_PEER_PROCESS`.

use std::io::BufRead;

use serde_json::{json, Value};
use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{
    AgentConfig, KeyLookupMethod, PeerDiscoveryMethod, PeerEndpoint, TransferMetadata,
};

fn hex_encode(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if !s.len().is_multiple_of(2) {
        return Err("odd hex length".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

/// A JSON `{type: etcd|tcpstore, ...}` endpoint, used for discovery and key lookup alike.
enum Endpoint {
    Etcd(Vec<String>),
    TcpStore(String, u16, String),
}

fn read_endpoint(p: &Value, field: &str) -> Result<Endpoint, String> {
    match p["type"].as_str() {
        Some("etcd") => {
            let hosts = p["hosts"]
                .as_array()
                .ok_or("hosts missing")?
                .iter()
                .filter_map(|h| h.as_str().map(str::to_owned))
                .collect();
            Ok(Endpoint::Etcd(hosts))
        }
        Some("tcpstore") => Ok(Endpoint::TcpStore(
            p["host"].as_str().ok_or("host missing")?.to_owned(),
            p["port"].as_u64().ok_or("port missing")? as u16,
            p["namespace"]
                .as_str()
                .ok_or("namespace missing")?
                .to_owned(),
        )),
        _ => Err(format!("{field}.type must be etcd or tcpstore")),
    }
}

fn read_config(v: &Value) -> Result<AgentConfig, String> {
    let mut cfg = AgentConfig {
        name: v["name"].as_str().ok_or("name missing")?.to_owned(),
        ..Default::default()
    };
    if let Some(p) = v.get("peer_discovery_method").filter(|p| !p.is_null()) {
        cfg.peer_discovery_method = Some(match read_endpoint(p, "peer_discovery_method")? {
            Endpoint::Etcd(hosts) => PeerDiscoveryMethod::Etcd { hosts },
            Endpoint::TcpStore(host, port, namespace) => PeerDiscoveryMethod::TcpStore {
                host,
                port,
                namespace,
            },
        });
    }
    if let Some(p) = v.get("key_lookup_method").filter(|p| !p.is_null()) {
        cfg.key_lookup_method = Some(match read_endpoint(p, "key_lookup_method")? {
            Endpoint::Etcd(hosts) => KeyLookupMethod::Etcd { hosts },
            Endpoint::TcpStore(host, port, namespace) => KeyLookupMethod::TcpStore {
                host,
                port,
                namespace,
            },
        });
    }
    Ok(cfg)
}

fn endpoint_from_json(v: &Value) -> Result<PeerEndpoint, String> {
    let t = &v["transfer"];
    Ok(PeerEndpoint {
        transfer: TransferMetadata {
            backend: t["backend"].as_str().ok_or("backend missing")?.to_owned(),
            blob: hex_decode(t["metadata_hex"].as_str().ok_or("metadata_hex missing")?)?,
        },
    })
}

fn endpoint_json(e: &PeerEndpoint) -> Value {
    json!({"transfer": {"backend": e.transfer.backend, "metadata_hex": hex_encode(&e.transfer.blob)}})
}

fn serve() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: peer_process CONFIG_JSON PEERS_JSON".into());
    }
    let config: Value = serde_json::from_str(&args[1]).map_err(|e| e.to_string())?;
    let peers: Value = serde_json::from_str(&args[2]).map_err(|e| e.to_string())?;
    let agent = SsdPoolingAgent::new(read_config(&config)?).map_err(|e| e.to_string())?;
    agent.register_memory(&[]).map_err(|e| e.to_string())?; // A pure owner.
    for (owner, ep) in peers.as_object().ok_or("peers must be an object")? {
        agent
            .add_peer(owner, endpoint_from_json(ep)?)
            .map_err(|e| e.to_string())?;
    }
    let endpoint = agent.info().endpoint().ok_or("no transfer metadata")?;
    println!(
        "{}",
        json!({"pid": std::process::id(), "endpoint": endpoint_json(&endpoint)})
    );
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        match line.trim() {
            "close" => break,
            "get_peers" => {
                let mut snap = serde_json::Map::new();
                for (owner, p) in agent.get_peers().map_err(|e| e.to_string())? {
                    snap.insert(
                        owner,
                        json!({"endpoint": endpoint_json(&p.endpoint), "state": p.state}),
                    );
                }
                println!("{}", Value::Object(snap));
            }
            _ => return Err("unknown test command".into()),
        }
    }
    agent.close("CLEAN").map_err(|e| e.to_string())
}

fn main() {
    if let Err(e) = serve() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
