// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! One end of the etcd end-to-end tests (`tests/test_e2e_etcd.py`, `test_e2e_placement.py`);
//! it uses only the public agent API.
//!
//! ```text
//! e2e_client store --name N --etcd URL --disk PATH --key K
//! e2e_client load  --name N --etcd URL --key K --timeout S
//! e2e_client place --name N --etcd URL --disk PATH --placement P --peers K --count C --timeout S
//! ```

use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::time::{Duration, Instant};

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{
    AgentConfig, BatchResult, BufferDescriptor, DeviceConfig, DiskConfig, KeyLookupMethod,
    ObjectDescriptor, PeerDiscoveryMethod, PlacementPolicy, TerminalStatus, TransferStatus,
};

const ALIGN: usize = 4096;
const VALUE_BYTES: usize = 5000;
const SLOT_BYTES: u64 = 8192;

type Options = HashMap<String, String>;
type Res<T> = Result<T, String>;

fn opt<'a>(o: &'a Options, name: &str) -> Res<&'a str> {
    o.get(name)
        .map(String::as_str)
        .ok_or_else(|| format!("missing --{name}"))
}

/// Deterministic value of a key (any fixed function shared by store and load).
fn fill_pattern(target: &mut [u8], key: &str) {
    let mut seed = key.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    });
    for t in target.iter_mut().take(VALUE_BYTES) {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *t = (seed >> 56) as u8;
    }
}

fn wait(
    agent: &SsdPoolingAgent,
    objects: &[ObjectDescriptor],
    op: fn(&SsdPoolingAgent, &[ObjectDescriptor], &str) -> ssd_pooling::Result<u64>,
    limit: Duration,
) -> Res<BatchResult> {
    let h = op(agent, objects, "").map_err(|e| e.to_string())?;
    let deadline = Instant::now() + limit;
    while agent.poll(h).map_err(|e| e.to_string())? == TransferStatus::InProg {
        if Instant::now() > deadline {
            return Err("batch did not complete".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let r = agent.get_results(h).map_err(|e| e.to_string())?;
    agent.release(h).map_err(|e| e.to_string())?;
    Ok(r)
}

struct Client {
    mem: *mut u8,
    agent: SsdPoolingAgent,
}

impl Client {
    fn new(o: &Options, with_disk: bool) -> Res<Self> {
        let mut cfg = AgentConfig {
            name: opt(o, "name")?.to_owned(),
            staging_slots: 2,
            staging_slot_bytes: SLOT_BYTES,
            peer_discovery_method: Some(PeerDiscoveryMethod::Etcd {
                hosts: vec![opt(o, "etcd")?.to_owned()],
            }),
            key_lookup_method: Some(KeyLookupMethod::Etcd {
                hosts: vec![opt(o, "etcd")?.to_owned()],
            }),
            ..Default::default()
        };
        if with_disk {
            cfg.disks = vec![DiskConfig {
                device: DeviceConfig {
                    device_id: 1,
                    path: opt(o, "disk")?.to_owned(),
                    allow_creation: true,
                    capacity_bytes: 1 << 20,
                    unit_bytes: ALIGN as u64,
                    ..Default::default()
                },
                numa_node: None,
            }];
        }
        if let Some(p) = o.get("placement") {
            cfg.placement = match p.as_str() {
                "ALWAYS_LOCAL" => PlacementPolicy::AlwaysLocal,
                "AUTO" => PlacementPolicy::Auto,
                "RR" => PlacementPolicy::Rr,
                _ => return Err("placement must be ALWAYS_LOCAL, AUTO or RR".into()),
            };
        }
        // SAFETY: plain aligned allocation, freed in Drop; zeroed before use.
        let mem = unsafe {
            let p = libc::aligned_alloc(ALIGN, ALIGN * 2) as *mut u8;
            if p.is_null() {
                return Err("allocation failed".into());
            }
            std::ptr::write_bytes(p, 0, ALIGN * 2);
            p
        };
        let agent = SsdPoolingAgent::new(cfg).map_err(|e| e.to_string())?;
        agent
            .register_memory(&[BufferDescriptor {
                address: mem as u64,
                length: (ALIGN * 2) as u64,
                device_id: 0,
                numa_node: None,
            }])
            .map_err(|e| e.to_string())?;
        Ok(Self { mem, agent })
    }

    fn object(&self, key: &str) -> ObjectDescriptor {
        ObjectDescriptor {
            key: key.as_bytes().to_vec(),
            namespace: "e2e".into(),
            buffer: Some(BufferDescriptor {
                address: self.mem as u64,
                length: VALUE_BYTES as u64,
                device_id: 0,
                numa_node: None,
            }),
            location_hints: Vec::new(), // etcd alone tells where the key is.
        }
    }

    fn buffer(&mut self) -> &mut [u8] {
        // SAFETY: `mem` is a live allocation of 2 * ALIGN bytes; no batch is in flight when
        // the caller touches it.
        unsafe { std::slice::from_raw_parts_mut(self.mem, ALIGN * 2) }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.agent.close("CLEAN");
        // SAFETY: allocated by aligned_alloc in `new`; the agent is closed.
        unsafe { libc::free(self.mem as *mut libc::c_void) };
    }
}

fn wait_stdin_eof() {
    let mut sink = Vec::new();
    let _ = std::io::stdin().read_to_end(&mut sink);
}

fn wait_for_peers(agent: &SsdPoolingAgent, count: usize, limit: Duration) -> Res<()> {
    let deadline = Instant::now() + limit;
    loop {
        let connected = agent
            .get_peers()
            .map_err(|e| e.to_string())?
            .values()
            .filter(|p| p.state == "connected")
            .count();
        if connected >= count {
            return Ok(());
        }
        if Instant::now() > deadline {
            return Err("peers did not connect".into());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn owners_of(r: &BatchResult, what: &str) -> Res<BTreeSet<String>> {
    let mut owners = BTreeSet::new();
    for (_, o) in &r.objects {
        match (&o.status, &o.owner) {
            (TerminalStatus::Success, Some(owner)) => {
                owners.insert(owner.clone());
            }
            _ => return Err(format!("{what} failed for a key")),
        }
    }
    Ok(owners)
}

fn run_store(o: &Options) -> Res<i32> {
    let mut c = Client::new(o, true)?;
    let key = opt(o, "key")?;
    fill_pattern(c.buffer(), key);
    let objs = [c.object(key)];
    let r = wait(
        &c.agent,
        &objs,
        SsdPoolingAgent::batch_store,
        Duration::from_secs(30),
    )?;
    if r.objects.len() != 1 || r.objects[0].1.status != TerminalStatus::Success {
        eprintln!("store failed");
        return Ok(1);
    }
    println!("STORED {key}");
    wait_stdin_eof();
    Ok(0)
}

fn run_load(o: &Options) -> Res<i32> {
    let mut c = Client::new(o, false)?;
    let key = opt(o, "key")?;
    let timeout: u64 = opt(o, "timeout")?.parse().map_err(|_| "bad --timeout")?;
    let deadline = Instant::now() + Duration::from_secs(timeout);
    let objs = [c.object(key)];
    loop {
        let f = wait(
            &c.agent,
            &objs,
            SsdPoolingAgent::batch_exists,
            Duration::from_secs(10),
        )?;
        if f.objects[0].1.status == TerminalStatus::Success {
            println!(
                "FOUND {key} at {}",
                f.objects[0].1.owner.clone().unwrap_or_default()
            );
            break;
        }
        if Instant::now() > deadline {
            eprintln!("key never became visible");
            return Ok(1);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    wait_for_peers(&c.agent, 1, Duration::from_secs(30))?;
    let l = wait(
        &c.agent,
        &objs,
        SsdPoolingAgent::batch_load,
        Duration::from_secs(30),
    )?;
    if l.objects[0].1.status != TerminalStatus::Success {
        eprintln!("load of an existing key failed");
        return Ok(1);
    }
    let mut expected = vec![0u8; VALUE_BYTES];
    fill_pattern(&mut expected, key);
    if c.buffer()[..VALUE_BYTES] != expected[..] {
        eprintln!("loaded bytes differ");
        return Ok(1);
    }
    println!("LOADED {key}");
    Ok(0)
}

fn run_place(o: &Options) -> Res<i32> {
    let mut c = Client::new(o, true)?;
    let name = opt(o, "name")?.to_owned();
    let peers: usize = opt(o, "peers")?.parse().map_err(|_| "bad --peers")?;
    let count: usize = opt(o, "count")?.parse().map_err(|_| "bad --count")?;
    let limit = Duration::from_secs(opt(o, "timeout")?.parse().map_err(|_| "bad --timeout")?);
    wait_for_peers(&c.agent, peers, limit)?;
    // Peers import our transfer metadata from etcd independently of the connection.
    std::thread::sleep(Duration::from_secs(2));
    let objs: Vec<_> = (0..count)
        .map(|i| c.object(&format!("{name}-{i}")))
        .collect();
    fill_pattern(c.buffer(), &name);
    let stored = owners_of(
        &wait(&c.agent, &objs, SsdPoolingAgent::batch_store, limit)?,
        "store",
    )?;
    // Give the owners time to announce the keys to etcd, then ask where they are.
    std::thread::sleep(Duration::from_secs(1));
    let deadline = Instant::now() + limit;
    let found = loop {
        match owners_of(
            &wait(&c.agent, &objs, SsdPoolingAgent::batch_exists, limit)?,
            "exists",
        ) {
            Ok(f) => break f,
            Err(e) if Instant::now() > deadline => return Err(e),
            Err(_) => std::thread::sleep(Duration::from_millis(200)),
        }
    };
    let owners = found.iter().cloned().collect::<Vec<_>>().join(",");
    if found != stored || found.len() != peers + 1 || !found.contains(&name) {
        eprintln!("keys of {name} are on: {owners}");
        return Ok(1);
    }
    println!("CHECKED {name} {owners}");
    wait_stdin_eof();
    Ok(0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let run = || -> Res<i32> {
        if args.len() < 2 {
            return Err("usage: e2e_client store|load|place --option value ...".into());
        }
        let mut o = Options::new();
        let mut i = 2;
        while i + 1 < args.len() {
            let n = args[i]
                .strip_prefix("--")
                .ok_or("expected --option value pairs")?;
            o.insert(n.to_owned(), args[i + 1].clone());
            i += 2;
        }
        match args[1].as_str() {
            "store" => run_store(&o),
            "load" => run_load(&o),
            "place" => run_place(&o),
            _ => Err("role must be store, load or place".into()),
        }
    };
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
