// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A standalone peer Agent that only serves its disks.
//!
//! ```text
//! serve NAME PATH [PATH ...] --etcd URL [--etcd URL ...]
//!       [--capacity-bytes N] [--staging-slots N] [--staging-slot-bytes N]
//! ```
//!
//! Starts an Agent called NAME with one disk per PATH (each file is created with
//! `--capacity-bytes`, default 1 GiB, if missing) and announces itself through etcd. Staging is
//! DRAM for peer loads: `--staging-slots` slots of `--staging-slot-bytes` each (defaults 8 x
//! 32 MiB); a slot holds one peer request, so size it for the largest batch of objects. Runs
//! until SIGINT or SIGTERM.

mod common;

use common::block_stop_signals;
use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{
    AgentConfig, DeviceConfig, DiskConfig, KeyLookupMethod, PeerDiscoveryMethod,
};

const USAGE: &str = "usage: serve NAME PATH [PATH ...] --etcd URL [--etcd URL ...] \
[--capacity-bytes N] [--staging-slots N] [--staging-slot-bytes N]";

struct Options {
    name: String,
    paths: Vec<String>,
    etcd_hosts: Vec<String>,
    capacity_bytes: u64,
    staging_slots: usize,
    staging_slot_bytes: u64,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let defaults = AgentConfig::default();
    let mut options = Options {
        name: String::new(),
        paths: Vec::new(),
        etcd_hosts: Vec::new(),
        capacity_bytes: 1 << 30,
        staging_slots: defaults.staging_slots,
        staging_slot_bytes: defaults.staging_slot_bytes,
    };
    let mut positional = Vec::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if !arg.starts_with("--") {
            positional.push(arg.clone());
            continue;
        }
        let value = it.next().ok_or(format!("missing value for {arg}"))?;
        let number = |v: &String| v.parse::<u64>().map_err(|e| format!("{arg}: {e}"));
        match arg.as_str() {
            "--etcd" => options.etcd_hosts.push(value.clone()),
            "--capacity-bytes" => options.capacity_bytes = number(value)?,
            "--staging-slots" => options.staging_slots = number(value)? as usize,
            "--staging-slot-bytes" => options.staging_slot_bytes = number(value)?,
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if positional.len() < 2 || options.etcd_hosts.is_empty() {
        return Err(USAGE.into());
    }
    options.name = positional.remove(0);
    options.paths = positional;
    Ok(options)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = parse_options(&args)?;
    let stop = block_stop_signals();
    let disks = options
        .paths
        .iter()
        .zip(1u64..)
        .map(|(path, device_id)| DiskConfig {
            device: DeviceConfig {
                device_id,
                path: path.clone(),
                allow_creation: true,
                capacity_bytes: options.capacity_bytes,
                ..Default::default()
            },
            numa_node: None,
        })
        .collect();
    let agent = SsdPoolingAgent::new(AgentConfig {
        name: options.name.clone(),
        peer_discovery_method: Some(PeerDiscoveryMethod::Etcd {
            hosts: options.etcd_hosts.clone(),
        }),
        key_lookup_method: Some(KeyLookupMethod::Etcd {
            hosts: options.etcd_hosts.clone(),
        }),
        staging_slots: options.staging_slots,
        staging_slot_bytes: options.staging_slot_bytes,
        disks,
        ..Default::default()
    })
    .map_err(|e| e.to_string())?;
    // Serves only: reachable once registered, no caller memory.
    agent.register_memory(&[]).map_err(|e| e.to_string())?;
    println!(
        "Serving {} with {} disk(s)",
        options.name,
        options.paths.len()
    );
    let mut received = 0;
    // SAFETY: `stop` is the initialised set blocked above.
    unsafe { libc::sigwait(&stop, &mut received) };
    agent.close("CLEAN").map_err(|e| e.to_string())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(if e == USAGE { 2 } else { 1 });
    }
}
