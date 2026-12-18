// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Fan-in (incast) bandwidth: one reader Agent loads objects from N owner Agents at once, to
//! saturate the reader's ingress NIC.
//!
//! ```text
//! fanin_bw serve NAME FILE [FILE ...] --etcd URL [--etcd URL ...]
//!          [--objects K=2048] [--size S=33554432] [--staging-slots N=16]
//!          [--staging-slot-bytes N=max(256 MiB, S)] [--io-backend uring|aio=uring]
//!          [--capacity-bytes N] [--stats-secs N=0]
//! fanin_bw read --etcd URL [--etcd URL ...] --owners s1,s2,... [--name NAME=fanin-reader]
//!          [--objects K=2048] [--size S=33554432] [--batch B=64] [--inflight F=16]
//!          [--duration T=20] [--warmup W=2] [--verify-per-batch V=1] [--verify-bytes N=1048576]
//!          [--hugetlb] [--json PATH]
//! ```
//!
//! `serve` starts an Agent NAME with one O_DIRECT disk per FILE (a file or device, NOT a
//! directory; created when missing), stores K objects of S bytes under the keys `NAME/0 ..
//! NAME/K-1`, prints `READY name=... objects=... bytes=...` and serves peer loads until
//! SIGINT/SIGTERM (which also stop the store phase). The content of an object is a pure function
//! of its key and the byte offset (`fill_pattern`), so the reader verifies what it received
//! without a side channel. A peer load request must fit one owner staging slot (default
//! `max(256 MiB, S)`, 16 slots); a batch of B objects sends B/N objects to each owner in ONE
//! request, and a slot of B/N*S bytes or more avoids splitting it. `--stats-secs N` prints the
//! staging and batch counters to stderr.
//!
//! `read` mmaps ONE host buffer of F*B*S bytes (THP via `MADV_HUGEPAGE`, or `--hugetlb`),
//! touches and registers it, and keeps F batches of B loads in flight for `--warmup` +
//! `--duration` seconds. Objects go round robin over the owners and cycle over the K stored
//! objects (O_DIRECT disks: every load reads the disk); `location_hints` names the owner, so
//! the timed loop does no placement lookup. Per batch, `--verify-per-batch` objects (picked by
//! a hash of the batch number, so every owner and position is covered for any owner count) are
//! checked against the pattern (head, middle and tail `--verify-bytes`).
//!
//! Measurement: a fixed wall window [from, to] = [end of the warmup, + `--duration`]. Every
//! batch overlapping it (also those still in flight at `to`, which are waited for) contributes
//! its successful bytes times the fraction of [submitted, completed] inside the window;
//! `gbps` = sum / (to - from). `gbps_completion_span` is a second figure (bytes of the
//! batches completing in (t0, t1] / (t1 - t0), t0/t1 = completions), biased up by waves. The
//! warmup should cover at least one wave (F*B*S bytes at the link rate). One JSON line
//! goes to stdout (and `--json PATH`). Non-zero exit: any failed object (also outside the
//! window), a verify mismatch, fewer than 3 completions in the window, or a stop signal. Set
//! `UCX_NET_DEVICES` / `UCX_TLS` as for any Agent (runtime/ssd_pooling/docs/environment.md); all processes use
//! the same etcd namespace. The Agent facade is poll based, so no async runtime is needed.

mod common;

use std::io::Write;
use std::time::{Duration, Instant};

use common::{block_stop_signals, round_up, stop_requested, worker_threads, Mapping};
use serde_json::json;
use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{
    AgentConfig, BatchResult, BufferDescriptor, DeviceConfig, DiskConfig, IoBackend,
    KeyLookupMethod, ObjectDescriptor, PeerDiscoveryMethod, TerminalStatus, TransferHandle,
    TransferStatus,
};

const MIB: u64 = 1 << 20;
const PAGE: u64 = 4096;
/// Longest accepted `--duration` / `--warmup` in seconds.
const MAX_SECS: f64 = 86_400.0;
/// Fewest completions in the measured window for a meaningful rate.
const MIN_WINDOW_BATCHES: usize = 3;
const USAGE: &str = "usage:\n  fanin_bw serve NAME FILE [FILE ...] --etcd URL [--objects K] \
[--size S] [--staging-slots N] [--staging-slot-bytes N] [--io-backend uring|aio] \
[--capacity-bytes N] [--stats-secs N]   (FILE: a disk file or device, not a directory)\n  \
fanin_bw read --etcd URL --owners s1,s2,... [--name NAME] [--objects K] [--size S] [--batch B] \
[--inflight F] [--duration T] [--warmup W] [--verify-per-batch V] [--verify-bytes N] \
[--hugetlb] [--json PATH]";

/// Why the program stops: a bad command line (exit 2) or a failed run (exit 1).
enum Fail {
    Usage(String),
    Run(String),
}

impl From<String> for Fail {
    fn from(e: String) -> Self {
        Self::Run(e)
    }
}

fn usage(msg: impl Into<String>) -> Fail {
    Fail::Usage(msg.into())
}

// ---------------------------------------------------------------- pattern

/// SplitMix64 finaliser.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The seed of a key's pattern.
fn key_seed(key: &str) -> u64 {
    key.bytes().fold(0, |h, b| mix(h ^ u64::from(b)))
}

/// The 8 pattern bytes of the object with `seed` at 8-byte word number `index`.
fn word(seed: u64, index: u64) -> [u8; 8] {
    mix(seed.wrapping_add(index.wrapping_mul(0x9e37_79b9_7f4a_7c15))).to_le_bytes()
}

/// Write the pattern of `seed` for the object offsets `offset..offset + out.len()` into `out`.
/// `offset` must be a multiple of 8.
fn fill_pattern(seed: u64, offset: u64, out: &mut [u8]) {
    for (i, chunk) in out.chunks_mut(8).enumerate() {
        chunk.copy_from_slice(&word(seed, offset / 8 + i as u64)[..chunk.len()]);
    }
}

/// Whether `data` (object offsets `offset..`) equals the pattern of `seed`.
fn matches_pattern(seed: u64, offset: u64, data: &[u8]) -> bool {
    (0..data.len()).step_by(8).all(|at| {
        data[at..].starts_with(&word(seed, (offset + at as u64) / 8)[..(data.len() - at).min(8)])
    })
}

// ---------------------------------------------------------------- options

/// The command line of both subcommands.
struct Options {
    etcd: Vec<String>,
    objects: u64,
    size: u64,
    name: String,
    // serve
    paths: Vec<String>,
    staging_slots: usize,
    staging_slot_bytes: Option<u64>,
    io_backend: IoBackend,
    capacity_bytes: Option<u64>,
    stats_secs: u64,
    // read
    owners: Vec<String>,
    batch: usize,
    inflight: usize,
    duration: f64,
    warmup: f64,
    verify_per_batch: usize,
    verify_bytes: u64,
    hugetlb: bool,
    json: Option<String>,
}

fn parse_options(args: &[String], serve: bool) -> Result<Options, Fail> {
    let mut o = Options {
        etcd: Vec::new(),
        objects: 2048,
        size: 32 * MIB,
        name: "fanin-reader".into(),
        paths: Vec::new(),
        staging_slots: 16,
        staging_slot_bytes: None,
        io_backend: IoBackend::Uring,
        capacity_bytes: None,
        stats_secs: 0,
        owners: Vec::new(),
        batch: 64,
        inflight: 16,
        duration: 20.0,
        warmup: 2.0,
        verify_per_batch: 1,
        verify_bytes: MIB,
        hugetlb: false,
        json: None,
    };
    let mut positional = Vec::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if !arg.starts_with("--") {
            positional.push(arg.clone());
            continue;
        }
        if arg == "--hugetlb" && !serve {
            o.hugetlb = true;
            continue;
        }
        let value = it
            .next()
            .ok_or_else(|| usage(format!("missing value for {arg}")))?;
        let num = || {
            value
                .parse::<u64>()
                .map_err(|e| usage(format!("{arg}: {e}")))
        };
        let secs = || {
            value
                .parse::<f64>()
                .ok()
                .filter(|v| (0.0..=MAX_SECS).contains(v))
                .ok_or_else(|| usage(format!("{arg}: not a number in 0..={MAX_SECS}")))
        };
        match arg.as_str() {
            "--etcd" => o.etcd.push(value.clone()),
            "--objects" => o.objects = num()?,
            "--size" => o.size = num()?,
            "--staging-slots" if serve => o.staging_slots = num()? as usize,
            "--staging-slot-bytes" if serve => o.staging_slot_bytes = Some(num()?),
            "--io-backend" if serve => {
                o.io_backend = match value.as_str() {
                    "uring" => IoBackend::Uring,
                    "aio" => IoBackend::Aio,
                    _ => return Err(usage("--io-backend must be uring or aio")),
                }
            }
            "--capacity-bytes" if serve => o.capacity_bytes = Some(num()?),
            "--stats-secs" if serve => o.stats_secs = num()?,
            "--name" if !serve => o.name = value.clone(),
            "--owners" if !serve => {
                o.owners = value
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect()
            }
            "--batch" if !serve => o.batch = num()? as usize,
            "--inflight" if !serve => o.inflight = num()? as usize,
            "--duration" if !serve => o.duration = secs()?,
            "--warmup" if !serve => o.warmup = secs()?,
            "--verify-per-batch" if !serve => o.verify_per_batch = num()? as usize,
            "--verify-bytes" if !serve => o.verify_bytes = num()?.max(8) & !7,
            "--json" if !serve => o.json = Some(value.clone()),
            _ => return Err(usage(format!("unknown option {arg}"))),
        }
    }
    if o.etcd.is_empty() {
        return Err(usage("--etcd is required"));
    }
    if o.objects == 0 || o.size == 0 || !o.size.is_multiple_of(PAGE) {
        return Err(usage(
            "--objects must be > 0 and --size a positive multiple of 4096",
        ));
    }
    if serve {
        if positional.len() < 2 {
            return Err(usage("serve needs NAME and at least one FILE"));
        }
        o.name = positional.remove(0);
        o.paths = positional;
        return Ok(o);
    }
    if !positional.is_empty() {
        return Err(usage(format!("unexpected argument {}", positional[0])));
    }
    let mut unique = o.owners.clone();
    unique.sort();
    unique.dedup();
    if o.owners.is_empty() || unique.len() != o.owners.len() {
        return Err(usage("--owners needs distinct, non-empty owner names"));
    }
    if o.batch == 0 || o.inflight == 0 || o.duration <= 0.0 {
        return Err(usage("--batch, --inflight and --duration must be > 0"));
    }
    let reachable = o.owners.len() as u64 * o.objects;
    if o.batch as u64 > reachable {
        return Err(usage(format!(
            "--batch {} exceeds owners * objects = {reachable} (identities of a batch are distinct)",
            o.batch
        )));
    }
    if buffer_bytes(&o).is_none() {
        return Err(usage("--inflight * --batch * --size overflows"));
    }
    o.verify_per_batch = o.verify_per_batch.min(o.batch);
    Ok(o)
}

/// F * B * S, the size of the read buffer.
fn buffer_bytes(o: &Options) -> Option<u64> {
    (o.inflight as u64)
        .checked_mul(o.batch as u64)?
        .checked_mul(o.size)
}

fn key_of(owner: &str, index: u64) -> String {
    format!("{owner}/{index}")
}

fn buffer_descriptor(buffer: &Mapping, offset: u64, length: u64) -> BufferDescriptor {
    BufferDescriptor {
        address: buffer.addr() + offset,
        length,
        device_id: 0,
        numa_node: None,
    }
}

/// Create the Agent, register `buffer` with it, run `body` and close the Agent whatever happened.
/// The buffer is owned by the caller, so it outlives the Agent on every path.
fn with_agent<T>(
    config: AgentConfig,
    buffer: &Mapping,
    body: impl FnOnce(&SsdPoolingAgent) -> Result<T, String>,
) -> Result<T, String> {
    let agent = SsdPoolingAgent::new(config).map_err(|e| e.to_string())?;
    let result = agent
        .register_memory(&[buffer_descriptor(buffer, 0, buffer.len as u64)])
        .map_err(|e| e.to_string())
        .and_then(|()| body(&agent));
    let closed = agent.close("CLEAN").map_err(|e| e.to_string());
    let value = result?;
    closed?;
    Ok(value)
}

/// Peer discovery through etcd (all processes use the same etcd namespace).
fn discovery(o: &Options) -> Option<PeerDiscoveryMethod> {
    Some(PeerDiscoveryMethod::Etcd {
        hosts: o.etcd.clone(),
    })
}

/// Key catalog in etcd (owners announce their keys). The reader names the owner of every object
/// (`location_hints`), so it does not need it.
fn key_lookup(o: &Options) -> Option<KeyLookupMethod> {
    Some(KeyLookupMethod::Etcd {
        hosts: o.etcd.clone(),
    })
}

// ---------------------------------------------------------------- serve

/// Wait for a batch to become terminal, release its handle and return the result.
fn wait_batch(agent: &SsdPoolingAgent, handle: TransferHandle) -> Result<BatchResult, String> {
    while agent.poll(handle).map_err(|e| e.to_string())? == TransferStatus::InProg {
        std::thread::sleep(Duration::from_micros(200));
    }
    let result = agent.get_results(handle).map_err(|e| e.to_string())?;
    agent.release(handle).map_err(|e| e.to_string())?;
    Ok(result)
}

fn disk_configs(o: &Options, unit: u64) -> Vec<DiskConfig> {
    let size = round_up(o.size, unit);
    let per_disk = o.objects.div_ceil(o.paths.len() as u64);
    // Slack for the header and records, and for an uneven spread of the objects.
    let default_capacity = (per_disk + 1) * size + 64 * MIB;
    (1u64..)
        .zip(&o.paths)
        .map(|(device_id, path)| DiskConfig {
            device: DeviceConfig {
                device_id,
                path: path.clone(),
                allow_creation: true,
                capacity_bytes: o.capacity_bytes.unwrap_or(default_capacity),
                unit_bytes: unit,
                min_object_bytes: o.size,
                direct_io: true,
                ..Default::default()
            },
            numa_node: None,
        })
        .collect()
}

/// Fill slot `slot` of `buffer` with the pattern of `key`, from several threads.
fn fill_slot(buffer: &Mapping, slot: u64, size: u64, key: &str) {
    // SAFETY: no transfer uses the buffer between batches; the slots are disjoint.
    let bytes = unsafe { buffer.bytes(slot * size, size) };
    let seed = key_seed(key);
    let part = (bytes.len() / worker_threads()).next_multiple_of(8);
    std::thread::scope(|scope| {
        for (i, piece) in bytes.chunks_mut(part).enumerate() {
            scope.spawn(move || fill_pattern(seed, (i * part) as u64, piece));
        }
    });
}

/// Store the K objects through the registered buffer, one batch per buffer's worth; stops
/// between batches when a stop signal arrives.
fn store_objects(
    agent: &SsdPoolingAgent,
    buffer: &Mapping,
    o: &Options,
    stop: &libc::sigset_t,
) -> Result<(), String> {
    let per_batch = buffer.len as u64 / o.size;
    let mut next = 0;
    while next < o.objects {
        if stop_requested(stop, 0) {
            return Err("interrupted while storing".into());
        }
        let count = per_batch.min(o.objects - next);
        let mut objects = Vec::new();
        for slot in 0..count {
            let key = key_of(&o.name, next + slot);
            fill_slot(buffer, slot, o.size, &key);
            objects.push(ObjectDescriptor {
                key: key.into_bytes(),
                namespace: String::new(),
                buffer: Some(buffer_descriptor(buffer, slot * o.size, o.size)),
                location_hints: Vec::new(),
            });
        }
        let handle = agent.batch_store(&objects, "").map_err(|e| e.to_string())?;
        let result = wait_batch(agent, handle)?;
        if result.status != TerminalStatus::Success {
            return Err(format!(
                "store of objects {next}..{} failed: {:?}",
                next + count,
                result.status
            ));
        }
        next += count;
    }
    Ok(())
}

fn run_serve(args: &[String]) -> Result<(), Fail> {
    let o = parse_options(args, true)?;
    let stop = block_stop_signals();
    let unit = MIB.min(o.size);
    let slot_bytes = o
        .staging_slot_bytes
        .map_or((256 * MIB).max(o.size), |b| round_up(b, PAGE));
    if slot_bytes < o.size {
        return Err(usage(
            "--staging-slot-bytes must hold one object (a peer request is one slot)",
        ));
    }
    // Source memory of the stores: up to 8 objects (the owner serves from its own disks).
    // Declared before the Agent: it is dropped after it.
    let buffer = Mapping::new((o.objects.min(8) * o.size) as usize, false)?;
    let config = AgentConfig {
        name: o.name.clone(),
        peer_discovery_method: discovery(&o),
        key_lookup_method: key_lookup(&o),
        staging_slots: o.staging_slots,
        staging_slot_bytes: slot_bytes,
        disks: disk_configs(&o, unit),
        disk_io: o.io_backend,
        ..Default::default()
    };
    with_agent(config, &buffer, |agent| {
        let started = Instant::now();
        store_objects(agent, &buffer, &o, &stop)?;
        eprintln!(
            "stored {} x {} bytes in {:.1} s",
            o.objects,
            o.size,
            started.elapsed().as_secs_f64()
        );
        println!(
            "READY name={} objects={} bytes={}",
            o.name,
            o.objects,
            o.objects * o.size
        );
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        while !stop_requested(&stop, o.stats_secs.max(1) as i64) {
            if o.stats_secs > 0 {
                let s = agent.stats();
                eprintln!(
                    "stats name={} staging_free_slots={} in_progress_batches={} \
                     quarantined_slots={}",
                    o.name,
                    s.staging_free_slots,
                    s.in_progress_batches,
                    s.staging_quarantined_slots
                );
            }
        }
        Ok(())
    })
    .map_err(Fail::Run)
}

// ---------------------------------------------------------------- read

/// A batch in flight: its handle, number, start time and objects as (owner index, object index).
struct InFlight {
    handle: TransferHandle,
    batch_no: u64,
    started: Instant,
    objects: Vec<(usize, u64)>,
}

/// One finished batch.
struct Completion {
    /// Taken right after the poll that saw the batch terminal.
    at: Instant,
    started: Instant,
    owner_bytes: Vec<u64>,
    failed: u64,
}

/// Everything the run observed.
struct Observed {
    completions: Vec<Completion>,
    verify_mismatches: u64,
    verified_per_owner: Vec<u64>,
}

/// The measured part of a run.
struct Window<'a> {
    from: Instant,
    to: Instant,
    /// Every batch overlapping [from, to].
    batches: Vec<&'a Completion>,
    /// The completion-span estimator: (t1 - t0 in seconds, completions in (t0, t1]).
    span: Option<(f64, &'a [Completion])>,
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// The descriptors of batch number `batch_no`, living in the slot at `slot_offset`.
/// Object `n` of the run goes to owner `n % N` and is that owner's object `(n / N) % K`.
fn build_batch(
    o: &Options,
    buffer: &Mapping,
    batch_no: u64,
    slot_offset: u64,
) -> (Vec<ObjectDescriptor>, Vec<(usize, u64)>) {
    let n_owners = o.owners.len() as u64;
    (0..o.batch as u64)
        .map(|j| {
            let n = batch_no * o.batch as u64 + j;
            let (owner, index) = ((n % n_owners) as usize, (n / n_owners) % o.objects);
            let descriptor = ObjectDescriptor {
                key: key_of(&o.owners[owner], index).into_bytes(),
                namespace: String::new(),
                buffer: Some(buffer_descriptor(buffer, slot_offset + j * o.size, o.size)),
                // The explicit owner: no placement lookup in the timed loop.
                location_hints: vec![o.owners[owner].clone()],
            };
            (descriptor, (owner, index))
        })
        .unzip()
}

/// Check `window` bytes at the head, middle and tail of the object (all of it if it is small).
fn verify_object(buffer: &Mapping, offset: u64, key: &str, size: u64, window: u64) -> bool {
    let seed = key_seed(key);
    let spans = if size <= 3 * window {
        vec![(0, size)]
    } else {
        vec![
            (0, window),
            ((size / 2 - window / 2) & !7, window),
            (size - window, window),
        ]
    };
    spans.into_iter().all(|(start, len)| {
        // SAFETY: the batch is terminal, so no transfer writes the slot until it is reissued.
        matches_pattern(seed, start, unsafe { buffer.bytes(offset + start, len) })
    })
}

/// The positions of a batch to verify: a hash of the batch number, so owners and positions are
/// covered evenly in expectation for every owner count (a rotation aliases with it).
fn verify_indices(batch_no: u64, count: usize, batch: usize) -> Vec<usize> {
    let mut picked: Vec<usize> = Vec::with_capacity(count);
    for i in 0..count as u64 {
        let j = (mix(batch_no.wrapping_mul(count as u64).wrapping_add(i)) % batch as u64) as usize;
        if !picked.contains(&j) {
            picked.push(j);
        }
    }
    picked
}

/// Collect a terminal batch (polled terminal at `at`) into `seen`.
fn finish_batch(
    agent: &SsdPoolingAgent,
    o: &Options,
    buffer: &Mapping,
    slot_offset: u64,
    flight: &InFlight,
    at: Instant,
    seen: &mut Observed,
) -> Result<(), String> {
    let result = agent
        .get_results(flight.handle)
        .map_err(|e| e.to_string())?;
    agent.release(flight.handle).map_err(|e| e.to_string())?;
    debug_assert_eq!(result.objects.len(), flight.objects.len());
    let mut owner_bytes = vec![0; o.owners.len()];
    let mut succeeded = vec![false; flight.objects.len()];
    for (j, (_, object)) in result.objects.iter().enumerate().take(succeeded.len()) {
        if object.status == TerminalStatus::Success {
            succeeded[j] = true;
            owner_bytes[flight.objects[j].0] += o.size;
        }
    }
    let mut failed = succeeded.iter().filter(|ok| !**ok).count() as u64;
    if failed == 0 && result.status != TerminalStatus::Success {
        failed = 1;
    }
    for j in verify_indices(flight.batch_no, o.verify_per_batch, flight.objects.len()) {
        if !succeeded[j] {
            continue;
        }
        let (owner, index) = flight.objects[j];
        let key = key_of(&o.owners[owner], index);
        let at_byte = slot_offset + j as u64 * o.size;
        seen.verified_per_owner[owner] += 1;
        if !verify_object(buffer, at_byte, &key, o.size, o.verify_bytes) {
            seen.verify_mismatches += 1;
            eprintln!(
                "error: verification of {key} failed (batch {})",
                flight.batch_no
            );
        }
    }
    seen.completions.push(Completion {
        at,
        started: flight.started,
        owner_bytes,
        failed,
    });
    Ok(())
}

/// Wait for every batch still in flight (results ignored), so no transfer outlives the buffer.
fn drain(agent: &SsdPoolingAgent, slots: &mut [Option<InFlight>]) {
    for flight in slots.iter_mut().filter_map(Option::take) {
        let _ = wait_batch(agent, flight.handle);
    }
}

/// Wait until every owner is a connected peer (etcd announces them).
fn wait_for_peers(
    agent: &SsdPoolingAgent,
    owners: &[String],
    stop: &libc::sigset_t,
) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let peers = agent.get_peers().map_err(|e| e.to_string())?;
        let missing: Vec<&String> = owners
            .iter()
            .filter(|o| peers.get(*o).is_none_or(|p| p.state != "connected"))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        if Instant::now() > deadline {
            return Err(format!("owners not connected after 120 s: {missing:?}"));
        }
        if stop_requested(stop, 0) {
            return Err("interrupted while waiting for the owners".into());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Keep `inflight` batches going until the window ends and every batch drained. Stops issuing on
/// a stop signal (and then reports it as an error after the drain). On an error the batches still
/// in flight are drained too, so no transfer outlives the buffer.
fn drive_loads(
    agent: &SsdPoolingAgent,
    o: &Options,
    buffer: &Mapping,
    stop: &libc::sigset_t,
    seen: &mut Observed,
    measure_to: Instant,
) -> Result<(), String> {
    let mut slots: Vec<Option<InFlight>> = (0..o.inflight).map(|_| None).collect();
    let result = pump(agent, o, buffer, stop, seen, &mut slots, measure_to);
    drain(agent, &mut slots);
    result
}

fn pump(
    agent: &SsdPoolingAgent,
    o: &Options,
    buffer: &Mapping,
    stop: &libc::sigset_t,
    seen: &mut Observed,
    slots: &mut [Option<InFlight>],
    measure_to: Instant,
) -> Result<(), String> {
    let slot_len = o.batch as u64 * o.size;
    let (mut next_batch, mut interrupted) = (0u64, false);
    loop {
        interrupted |= stop_requested(stop, 0);
        let issuing = !interrupted && Instant::now() < measure_to;
        let mut progressed = false;
        for (i, slot) in slots.iter_mut().enumerate() {
            let offset = i as u64 * slot_len;
            if let Some(flight) = slot {
                if agent.poll(flight.handle).map_err(|e| e.to_string())? == TransferStatus::InProg {
                    continue;
                }
                let at = Instant::now();
                finish_batch(agent, o, buffer, offset, flight, at, seen)?;
                *slot = None;
                progressed = true;
            }
            if issuing {
                let (objects, picked) = build_batch(o, buffer, next_batch, offset);
                let started = Instant::now();
                let handle = agent.batch_load(&objects, "").map_err(|e| e.to_string())?;
                let objects = picked;
                *slot = Some(InFlight {
                    handle,
                    batch_no: next_batch,
                    started,
                    objects,
                });
                next_batch += 1;
            }
        }
        if !issuing && slots.iter().all(Option::is_none) {
            return if interrupted {
                Err("interrupted by a signal".into())
            } else {
                Ok(())
            };
        }
        if !progressed {
            std::thread::sleep(Duration::from_micros(20));
        }
    }
}

/// The batches overlapping [from, to] (completed after `from`, submitted before `to`), and the
/// completion-span view: completions in (t0, t1], t0 the first completion at/after `from`,
/// t1 the last one before `to`. `None` if fewer than `MIN_WINDOW_BATCHES` batches overlap.
fn window(seen: &Observed, from: Instant, to: Instant) -> Option<Window<'_>> {
    let overlapping: Vec<&Completion> = seen
        .completions
        .iter()
        .filter(|c| c.at > from && c.started < to)
        .collect();
    if overlapping.len() < MIN_WINDOW_BATCHES {
        return None;
    }
    let span = (|| {
        let first = seen.completions.iter().position(|c| c.at >= from)?;
        let last = seen.completions.iter().rposition(|c| c.at < to)?;
        let batches = seen.completions.get(first + 1..=last)?;
        Some((
            (seen.completions[last].at - seen.completions[first].at).as_secs_f64(),
            batches,
        ))
    })();
    Some(Window {
        from,
        to,
        batches: overlapping,
        span,
    })
}

/// The part of [c.started, c.at] inside [from, to], as a fraction of its length.
fn overlap_fraction(c: &Completion, from: Instant, to: Instant) -> f64 {
    let total = (c.at - c.started).as_secs_f64();
    let (a, b) = (c.started.max(from), c.at.min(to));
    if total <= 0.0 || b <= a {
        return 0.0;
    }
    (b - a).as_secs_f64() / total
}

fn result_json(
    o: &Options,
    seen: &Observed,
    win: Option<&Window>,
    failed_outside_window: u64,
) -> serde_json::Value {
    let n = o.owners.len();
    let mut per_owner = vec![0f64; n];
    let (mut lat, mut failed, mut duration) = (Vec::new(), 0, 0.0);
    let mut span_gbps = None;
    if let Some(w) = win {
        duration = (w.to - w.from).as_secs_f64();
        for c in &w.batches {
            failed += c.failed;
            let f = overlap_fraction(c, w.from, w.to);
            per_owner
                .iter_mut()
                .zip(&c.owner_bytes)
                .for_each(|(a, b)| *a += *b as f64 * f);
            if c.started >= w.from && c.at <= w.to {
                lat.push((c.at - c.started).as_secs_f64() * 1e3);
            }
        }
        span_gbps = w.span.map(|(t, batches)| {
            let bytes: u64 = batches.iter().flat_map(|c| &c.owner_bytes).sum();
            bytes as f64 / t / 1e9
        });
    }
    lat.sort_by(f64::total_cmp);
    let bytes: f64 = per_owner.iter().sum();
    let per_owner: Vec<u64> = per_owner.iter().map(|b| b.round() as u64).collect();
    let by_owner = |values: &[u64]| -> serde_json::Map<String, serde_json::Value> {
        o.owners
            .iter()
            .cloned()
            .zip(values.iter().map(|v| json!(v)))
            .collect()
    };
    json!({
        "benchmark": "fanin_bw",
        "owners": o.owners,
        "n_owners": n,
        "objects_per_owner": o.objects,
        "size": o.size,
        "batch": o.batch,
        "inflight": o.inflight,
        "duration_s": duration,
        "requested_duration_s": o.duration,
        "warmup_s": o.warmup,
        "bytes": bytes.round() as u64,
        "gbps": win.map(|_| bytes / duration / 1e9),
        "gbps_completion_span": span_gbps,
        "per_owner_bytes": by_owner(&per_owner),
        "batches": win.map_or(0, |w| w.batches.len()),
        "batch_latency_ms": {
            "p50": percentile(&lat, 0.50),
            "p99": percentile(&lat, 0.99),
            "max": lat.last().copied().unwrap_or(0.0),
        },
        "failed_objects": failed,
        "failed_outside_window": failed_outside_window,
        "verified_objects": seen.verified_per_owner.iter().sum::<u64>(),
        "verified_per_owner": by_owner(&seen.verified_per_owner),
        "verify_mismatches": seen.verify_mismatches,
        "config": {
            "buffer_bytes": buffer_bytes(o),
            "hugetlb": o.hugetlb,
            "verify_per_batch": o.verify_per_batch,
            "verify_bytes": o.verify_bytes,
            "ucx_net_devices": std::env::var("UCX_NET_DEVICES").ok(),
            "ucx_tls": std::env::var("UCX_TLS").ok(),
        },
    })
}

fn run_read(args: &[String]) -> Result<(), Fail> {
    let o = parse_options(args, false)?;
    let stop = block_stop_signals();
    let bytes = buffer_bytes(&o).unwrap_or(0);
    let wave_s = bytes as f64 / 40e9;
    if o.warmup < wave_s {
        eprintln!(
            "warning: --warmup {} s is shorter than one wave ({wave_s:.2} s for {bytes} bytes at \
             40 GB/s); the first completions are lock-stepped",
            o.warmup
        );
    }
    // Declared before the Agent: it is dropped (unmapped) after the Agent is closed.
    let buffer = Mapping::new(bytes as usize, o.hugetlb)?;
    // A load buffer is capped by the staging slot size; the pool exists even for direct receive.
    let config = AgentConfig {
        name: o.name.clone(),
        peer_discovery_method: discovery(&o),
        staging_slot_bytes: o.size.max(32 * MIB),
        max_inflight: (o.inflight + 16).max(1024),
        load_timeout: Some(Duration::from_secs(120)),
        ..Default::default()
    };
    let failure = with_agent(config, &buffer, |agent| {
        wait_for_peers(agent, &o.owners, &stop)?;
        let mut seen = Observed {
            completions: Vec::new(),
            verify_mismatches: 0,
            verified_per_owner: vec![0; o.owners.len()],
        };
        let measure_from = Instant::now() + Duration::from_secs_f64(o.warmup);
        let measure_to = measure_from + Duration::from_secs_f64(o.duration);
        drive_loads(agent, &o, &buffer, &stop, &mut seen, measure_to)?;
        let win = window(&seen, measure_from, measure_to);
        let total_failed: u64 = seen.completions.iter().map(|c| c.failed).sum();
        let in_window: u64 = win
            .as_ref()
            .map_or(0, |w| w.batches.iter().map(|c| c.failed).sum());
        let json = result_json(&o, &seen, win.as_ref(), total_failed - in_window);
        let line = json.to_string();
        println!("{line}");
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        if let Some(path) = &o.json {
            std::fs::write(path, format!("{line}\n")).map_err(|e| format!("{path}: {e}"))?;
        }
        if win.is_none() {
            return Err(format!(
                "fewer than {MIN_WINDOW_BATCHES} batches completed in the window; lengthen \
                 --duration or --warmup/--inflight"
            ));
        }
        if total_failed > 0 || seen.verify_mismatches > 0 {
            return Err(format!(
                "{total_failed} failed objects, {} verify mismatches",
                seen.verify_mismatches
            ));
        }
        Ok(())
    });
    failure.map_err(Fail::Run)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("serve") => run_serve(&args[1..]),
        Some("read") => run_read(&args[1..]),
        _ => Err(usage("expected a subcommand: serve or read")),
    };
    match result {
        Ok(()) => {}
        Err(Fail::Usage(e)) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
        Err(Fail::Run(e)) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_depends_on_key_and_offset() {
        let (a, b) = (key_seed("a/1"), key_seed("a/2"));
        let mut data = vec![0; 4099];
        fill_pattern(a, 64, &mut data);
        assert!(matches_pattern(a, 64, &data));
        assert!(!matches_pattern(b, 64, &data), "another key");
        assert!(!matches_pattern(a, 72, &data), "another offset");
        data[4098] ^= 1;
        assert!(!matches_pattern(a, 64, &data), "a flipped byte");
    }

    #[test]
    fn verify_selection_covers_every_owner_evenly() {
        let b = 64usize;
        for owners in 1..=8usize {
            for per_batch in [1usize, 2] {
                let mut share = vec![0u64; owners];
                let mut positions = vec![0u64; b];
                for batch_no in 0..10_000u64 {
                    let idx = verify_indices(batch_no, per_batch, b);
                    assert!(idx.len() <= per_batch && !idx.is_empty());
                    for j in idx {
                        share[((batch_no * b as u64 + j as u64) % owners as u64) as usize] += 1;
                        positions[j] += 1;
                    }
                }
                let mean = share.iter().sum::<u64>() as f64 / owners as f64;
                for s in &share {
                    assert!(
                        (*s as f64 - mean).abs() <= 0.2 * mean,
                        "owners {owners} v {per_batch}: {share:?}"
                    );
                }
                assert!(positions.iter().all(|p| *p > 0), "positions {positions:?}");
            }
        }
    }
}
