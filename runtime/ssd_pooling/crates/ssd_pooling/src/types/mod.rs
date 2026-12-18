// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Public value types: agent configuration, object/buffer descriptors, results and statuses.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use crate::error::{Error, Result};

mod capacity;
mod key;
mod methods;

pub(crate) use capacity::{unix_ms_now, unix_secs_now};
pub use capacity::{DiskCapacity, DiskCapacityEntry, DiskStatus, PeerDisks};
pub(crate) use key::valid_identity;
pub use key::{PresenceResult, QueryStatus};
pub(crate) use methods::EffectiveMethods;
pub use methods::{KeyLookupMethod, PeerDiscoveryMethod};

/// Device id of a disk.
pub type DeviceId = u64;
/// Handle of an admitted batch.
pub type TransferHandle = u64;
/// `(namespace, key)` of an object.
pub type ObjectIdentity = (String, Vec<u8>);
/// Location hints per object.
pub type LocationHints = BTreeMap<ObjectIdentity, Vec<String>>;
/// Metadata lookup callback; runs on the agent thread, must return promptly.
pub type MetadataLookup = Arc<dyn Fn(&[ObjectIdentity]) -> Result<LocationHints> + Send + Sync>;
/// Receives nonempty, ordered batches of key changes on a worker thread.
pub type KeyChangeCallback = Arc<dyn Fn(Vec<KeyChangeEvent>) -> Result<()> + Send + Sync>;

/// Maximum registered memory regions.
pub(crate) const MAX_REGISTERED_REGIONS: usize = 65536;
/// Maximum staging slots.
const MAX_STAGING_SLOTS: usize = 4096;
/// Maximum timeout in milliseconds for load/store.
const MAX_TIMEOUT_MS: u128 = 2_147_483_647;
/// Peer protocol version (NIXL notification messages), checked by HELLO.
pub(crate) const PEER_PROTOCOL_VERSION: u16 = 2;
/// Memory block (O_DIRECT) size.
pub(crate) const BLOCK_BYTES: u64 = 4096;

/// Kind of a key change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyChangeKind {
    /// Key became readable.
    Stored,
    /// Key was removed from a disk by eviction or by a delete.
    Removed,
}

/// One change of this agent's locally readable keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyChangeEvent {
    /// Kind of change.
    pub kind: KeyChangeKind,
    /// Object namespace.
    pub namespace: String,
    /// Exact key bytes.
    pub key: Vec<u8>,
    /// Owner agent name.
    pub owner: String,
    /// NUMA node of the disk / agent, else -1.
    pub numa_node: i32,
    /// Strictly increasing per agent lifetime, starting at 1.
    pub sequence: u64,
}

/// Kernel interface of disk I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoBackend {
    /// Linux AIO.
    #[default]
    Aio,
    /// io_uring.
    Uring,
}

/// Fixed file configuration of one disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceConfig {
    /// Device id (1..N by order in Python).
    pub device_id: DeviceId,
    /// Regular file or block device path (`g3::types::DeviceConfig::path`).
    pub path: String,
    /// Create the file when missing. Invalid for a block device.
    pub allow_creation: bool,
    /// Capacity in bytes.
    pub capacity_bytes: u64,
    /// Allocation unit.
    pub unit_bytes: u64,
    /// Smallest object.
    pub min_object_bytes: u64,
    /// Longest key.
    pub max_key_bytes: u32,
    /// O_DIRECT.
    pub direct_io: bool,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            path: String::new(),
            allow_creation: false,
            capacity_bytes: 0,
            unit_bytes: 65536,
            min_object_bytes: 1,
            max_key_bytes: 256,
            direct_io: false,
        }
    }
}

/// One agent disk: its local G3 configuration and optional NUMA node.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiskConfig {
    /// File configuration.
    pub device: DeviceConfig,
    /// NUMA node of the disk.
    pub numa_node: Option<i32>,
}

/// Where stores without location hints go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlacementPolicy {
    /// This agent's disks.
    #[default]
    AlwaysLocal,
    /// Automatic (today: round robin).
    Auto,
    /// Round robin over this agent and peers.
    Rr,
}

/// Eviction policy of the local disks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvictionPolicy {
    /// Never evict.
    #[default]
    None,
    /// Least recently used.
    Lru,
}

/// Eviction of the local disks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvictionConfig {
    /// Policy.
    pub policy: EvictionPolicy,
    /// Reclaim starts above this fraction of capacity.
    pub high_watermark: f64,
    /// Reclaim stops at this fraction.
    pub low_watermark: f64,
}

impl Default for EvictionConfig {
    fn default() -> Self {
        Self {
            policy: EvictionPolicy::None,
            high_watermark: 0.9,
            low_watermark: 0.8,
        }
    }
}

/// One UCX context's NUMA node and its RDMA devices.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UcxGroupConfig {
    /// Physical NUMA node.
    pub numa_node: i32,
    /// One or more device names (optional `:1` suffix).
    pub devices: Vec<String>,
}

/// Per-agent UCX policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UcxConfig {
    /// Use several contexts: explicit groups, or per-NIC scheduling (one context per NIC).
    pub grouped: bool,
    /// Enable native UCX progress thread.
    pub progress_threads: bool,
    /// Pin progress threads.
    pub pin_progress: bool,
    /// Explicit groups (empty, or 1 to `MAX_UCX_CONTEXTS`).
    pub groups: Vec<UcxGroupConfig>,
}

impl Default for UcxConfig {
    fn default() -> Self {
        Self {
            grouped: true,
            progress_threads: true,
            pin_progress: true,
            groups: Vec::new(),
        }
    }
}

/// Agent configuration.
#[derive(Clone)]
pub struct AgentConfig {
    /// Agent name (1..=512 bytes).
    pub name: String,
    /// How peers are discovered; `None`: the application calls `add_peer`.
    pub peer_discovery_method: Option<PeerDiscoveryMethod>,
    /// How owners of unhinted keys are found; `None`: no key lookup, so objects without
    /// location hints are served from the local disks only (see `docs/discovery_key_lookup.md`).
    pub key_lookup_method: Option<KeyLookupMethod>,
    /// Max in-flight batches, 1..=65536.
    pub max_inflight: usize,
    /// Staging slots, 1..=4096.
    pub staging_slots: usize,
    /// Bytes per staging slot (multiple of 4096).
    pub staging_slot_bytes: u64,
    /// NUMA node per local disk for owner-serving staging.
    pub staging_device_numa_nodes: BTreeMap<DeviceId, i32>,
    /// Receive directly into the requester memory.
    pub direct_receive: bool,
    /// Peer load timeout (None = infinite).
    pub load_timeout: Option<Duration>,
    /// Peer store timeout (None = infinite).
    pub store_timeout: Option<Duration>,
    /// Local disks.
    pub disks: Vec<DiskConfig>,
    /// NUMA node of regions without one.
    pub numa_node: Option<i32>,
    /// Key-change callback.
    pub key_change_callback: Option<KeyChangeCallback>,
    /// Replay existing keys after construction.
    pub replay_existing_keys: bool,
    /// Start with empty local disks: recovered keys and old checkpoints are dropped (see
    /// `docs/store.md`). Default `false`: the keys of the last checkpoint are recovered.
    pub clean_start: bool,
    /// Keep the local disk index in memory only (see `docs/store.md`, "Ephemeral index"):
    /// deletes complete without a checkpoint and freed space is reusable at once; no routine
    /// snapshot is written, `checkpoint` fails, a crash loses every local key, and a CLEAN
    /// close still persists them. Requires `clean_start`. Default `false`.
    pub ephemeral_index: bool,
    /// Require existing active v2 media and never create or reset it. Default false.
    pub require_existing_v2: bool,
    /// Require exclusively created new regular files. Default false.
    pub require_new_media: bool,
    /// Placement of unhinted stores.
    pub placement: PlacementPolicy,
    /// Disk I/O interface.
    pub disk_io: IoBackend,
    /// Disk transfer status poll interval (0 = every turn), 0..=1 s.
    pub disk_poll_interval: Duration,
    /// Routine disk snapshot interval; defaults to 600 seconds and must be nonzero.
    pub disk_snapshot_interval: Duration,
    /// Per-device transient snapshot memory budget; defaults to 64 MiB, minimum 16 MiB.
    pub disk_snapshot_memory_bytes: usize,
    /// Network transfer status poll interval (0 = every turn), 0..=1 s.
    pub net_poll_interval: Duration,
    /// UCX policy.
    pub ucx: UcxConfig,
    /// Owner pipeline threshold (4096 multiple in [4096, 64 MiB]).
    pub pipeline_group_bytes: u64,
    /// Disk execute threads, 0..=64.
    pub execute_threads: usize,
    /// Spin tail of the event loop, 0..=1 s.
    pub loop_spin_tail: Duration,
    /// Eviction.
    pub eviction: EvictionConfig,
    /// Idle poll period of the control channel, 1 us..=1 s.
    pub net_control_idle_poll: Duration,
    /// Send a PING after this much silence, 1 ms..=1 h.
    pub ping_after: Duration,
    /// Peer is gone if no PONG within this time, 1 ms..=1 h.
    pub ping_timeout: Duration,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            peer_discovery_method: None,
            key_lookup_method: None,
            max_inflight: 32767,
            staging_slots: 8,
            staging_slot_bytes: 33_554_432,
            staging_device_numa_nodes: BTreeMap::new(),
            direct_receive: true,
            load_timeout: Some(Duration::from_millis(30_000)),
            store_timeout: Some(Duration::from_millis(300_000)),
            disks: Vec::new(),
            numa_node: None,
            key_change_callback: None,
            replay_existing_keys: false,
            clean_start: false,
            ephemeral_index: false,
            require_existing_v2: false,
            require_new_media: false,
            placement: PlacementPolicy::AlwaysLocal,
            disk_io: IoBackend::Aio,
            disk_poll_interval: Duration::ZERO,
            disk_snapshot_interval: Duration::from_secs(600),
            disk_snapshot_memory_bytes: 64 << 20,
            net_poll_interval: Duration::ZERO,
            ucx: UcxConfig::default(),
            pipeline_group_bytes: 67_108_864,
            execute_threads: 0,
            loop_spin_tail: Duration::from_micros(300),
            eviction: EvictionConfig::default(),
            net_control_idle_poll: Duration::from_micros(100),
            ping_after: Duration::from_millis(500),
            ping_timeout: Duration::from_millis(2000),
        }
    }
}

impl fmt::Debug for AgentConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentConfig")
            .field("name", &self.name)
            .field("peer_discovery_method", &self.peer_discovery_method)
            .field("key_lookup_method", &self.key_lookup_method)
            .field("max_inflight", &self.max_inflight)
            .field("staging_slots", &self.staging_slots)
            .field("staging_slot_bytes", &self.staging_slot_bytes)
            .field("disks", &self.disks)
            .field("key_change_callback", &self.key_change_callback.is_some())
            .finish_non_exhaustive()
    }
}

pub(crate) fn normalized_device(name: &str) -> Result<String> {
    let n = name.strip_suffix(":1").unwrap_or(name);
    if n.is_empty()
        || !n
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
    {
        return Err(Error::invalid(
            "ucx.groups devices must be RDMA names with optional :1",
        ));
    }
    Ok(n.to_owned())
}

/// Most UCX contexts one agent may own (explicit groups, or one per NIC); also the cap of the
/// composite metadata envelope.
pub(crate) const MAX_UCX_CONTEXTS: usize = 64;

pub(crate) fn validate_ucx(c: &UcxConfig) -> Result<()> {
    if c.groups.is_empty() {
        return Ok(());
    }
    if c.groups.len() > MAX_UCX_CONTEXTS {
        return Err(Error::invalid(format!(
            "ucx.groups must contain 1-{MAX_UCX_CONTEXTS} groups"
        )));
    }
    let mut devices = BTreeSet::new();
    for g in &c.groups {
        if g.numa_node < 0 || g.numa_node >= 1024 {
            return Err(Error::invalid(
                "ucx.groups numa_node must be in [0, CPU_SETSIZE)",
            ));
        }
        if g.devices.is_empty() {
            return Err(Error::invalid(
                "ucx.groups must contain at least one device per group",
            ));
        }
        for d in &g.devices {
            if !devices.insert(normalized_device(d)?) {
                return Err(Error::invalid(
                    "ucx.groups devices must be unique across groups",
                ));
            }
        }
    }
    Ok(())
}

fn validate_numa(n: Option<i32>) -> Result<()> {
    if n.is_some_and(|n| n < 0) {
        return Err(Error::invalid("numa_node must be nonnegative"));
    }
    Ok(())
}

fn validate_staging_numa(c: &AgentConfig) -> Result<()> {
    let map = &c.staging_device_numa_nodes;
    if map.is_empty() {
        return Ok(());
    }
    const MSG: &str =
        "staging_device_numa_nodes must cover every configured local disk exactly once";
    if map.len() != c.disks.len() {
        return Err(Error::invalid(MSG));
    }
    let mut seen = BTreeSet::new();
    for d in &c.disks {
        let id = d.device.device_id;
        if !seen.insert(id) || !map.contains_key(&id) {
            return Err(Error::invalid(MSG));
        }
    }
    let nodes: BTreeSet<i32> = map.values().copied().collect();
    if nodes.iter().any(|&n| n < 0) {
        return Err(Error::invalid("staging NUMA node must be nonnegative"));
    }
    let n = nodes.len() as u64;
    if c.staging_slot_bytes == 0 || !c.staging_slot_bytes.is_multiple_of(n) {
        return Err(Error::invalid(
            "staging slot must divide evenly into NUMA slabs",
        ));
    }
    if !(c.staging_slot_bytes / n).is_multiple_of(2 << 20) {
        return Err(Error::invalid(
            "staging NUMA slabs must be multiples of 2 MiB",
        ));
    }
    Ok(())
}

fn in_range(d: Duration, lo: Duration, hi: Duration) -> bool {
    d >= lo && d <= hi
}

impl AgentConfig {
    /// The discovery and lookup the configuration selects.
    pub(crate) fn effective_methods(&self) -> EffectiveMethods {
        EffectiveMethods {
            discovery: self.peer_discovery_method.clone(),
            lookup: self.key_lookup_method.clone(),
        }
    }

    /// Validate like the native `validateConfig` (same checks, order and messages).
    pub fn validate(&self) -> Result<()> {
        validate_ucx(&self.ucx)?;
        let p = self.pipeline_group_bytes;
        if !(4096..=(64 << 20)).contains(&p) || !p.is_multiple_of(4096) {
            return Err(Error::invalid(
                "pipeline_group_bytes must be a 4096-byte multiple from 4096 through 67108864",
            ));
        }
        if self.disk_snapshot_interval.is_zero() {
            return Err(Error::invalid("disk_snapshot_interval_ms must be positive"));
        }
        if self.disk_snapshot_memory_bytes < 16 << 20 {
            return Err(Error::invalid(
                "disk_snapshot_memory_bytes must be at least 16777216",
            ));
        }
        if self.ephemeral_index && !self.clean_start {
            return Err(Error::invalid("ephemeral_index requires clean_start"));
        }
        if self.require_existing_v2
            && (self.clean_start || self.disks.iter().any(|disk| disk.device.allow_creation))
        {
            return Err(Error::invalid(
                "require_existing_v2 forbids clean_start and disk creation",
            ));
        }
        if self.require_new_media
            && (self.require_existing_v2
                || self.disks.iter().any(|disk| !disk.device.allow_creation))
        {
            return Err(Error::invalid(
                "require_new_media requires creation and forbids require_existing_v2",
            ));
        }
        if self.execute_threads > 64 {
            return Err(Error::invalid("execute_threads must be in 0-64"));
        }
        if self.name.is_empty() || self.name.len() > 512 {
            return Err(Error::invalid(
                "name must be nonempty and at most 512 bytes",
            ));
        }
        if self.max_inflight == 0 || self.max_inflight > 65536 {
            return Err(Error::invalid("max_inflight must be in 1-65536"));
        }
        let methods = self.effective_methods();
        methods.validate()?;
        let builtin = methods
            .lookup
            .as_ref()
            .is_some_and(KeyLookupMethod::announces_keys);
        if self.replay_existing_keys && self.key_change_callback.is_none() && !builtin {
            return Err(Error::invalid(
                "replay_existing_keys needs a key_change_callback or a key_lookup_method that announces keys (etcd, tcpstore)",
            ));
        }
        if self.staging_slots == 0 || self.staging_slots > MAX_STAGING_SLOTS {
            return Err(Error::invalid("staging_slots must be in 1-4096"));
        }
        if self.staging_slot_bytes == 0 || !self.staging_slot_bytes.is_multiple_of(BLOCK_BYTES) {
            return Err(Error::invalid(
                "staging_slot_bytes must be a positive multiple of 4096",
            ));
        }
        if self.staging_slot_bytes > (usize::MAX as u64) / (self.staging_slots as u64) {
            return Err(Error::invalid("staging pool size overflows size_t"));
        }
        if let Some(t) = self.load_timeout {
            if t.is_zero() || t.as_millis() > MAX_TIMEOUT_MS {
                return Err(Error::invalid(
                    "load_timeout_ms must be in 1-2147483647 or None",
                ));
            }
        }
        if let Some(t) = self.store_timeout {
            if t.is_zero() || t.as_millis() > MAX_TIMEOUT_MS {
                return Err(Error::invalid(
                    "store_timeout_ms must be in 1-2147483647 or None",
                ));
            }
        }
        let e = &self.eviction;
        if !(e.low_watermark > 0.0 && e.low_watermark <= 1.0)
            || (e.low_watermark < 1.0
                && !(e.low_watermark < e.high_watermark && e.high_watermark <= 1.0))
        {
            return Err(Error::invalid(
                "eviction_policy watermarks need 0 < low_watermark < high_watermark <= 1, \
                 or low_watermark == 1",
            ));
        }
        let sec = Duration::from_secs(1);
        if self.disk_poll_interval > sec {
            return Err(Error::invalid("disk_poll_interval_us must be 0-1000000"));
        }
        if self.net_poll_interval > sec {
            return Err(Error::invalid("net_poll_interval_us must be 0-1000000"));
        }
        if self.loop_spin_tail > sec {
            return Err(Error::invalid("loop_spin_tail_us must be 0-1000000"));
        }
        if !in_range(self.net_control_idle_poll, Duration::from_micros(1), sec) {
            return Err(Error::invalid("net_control_idle_poll_us must be 1-1000000"));
        }
        for l in [self.ping_after, self.ping_timeout] {
            if !in_range(l, Duration::from_millis(1), Duration::from_secs(3600)) {
                return Err(Error::invalid(
                    "ping_after_ms and ping_timeout_ms must be 1-3600000",
                ));
            }
        }
        validate_numa(self.numa_node)?;
        for d in &self.disks {
            validate_numa(d.numa_node)?;
        }
        validate_staging_numa(self)
    }
}

/// What an owner needs to write into an agent's registered memory.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TransferMetadata {
    /// Transport name ("UCX").
    pub backend: String,
    /// Opaque transport metadata.
    pub blob: Vec<u8>,
}

/// How to reach a peer.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PeerEndpoint {
    /// Transfer metadata.
    pub transfer: TransferMetadata,
}

/// A peer and its connection state ("connected" | "connecting" | "failed").
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PeerInfo {
    /// Endpoint.
    pub endpoint: PeerEndpoint,
    /// State string.
    pub state: String,
}

/// Local identity, fixed for an agent's lifetime.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LocalAgentInfo {
    /// Agent name.
    pub name: String,
    /// UUID v4 string of this incarnation.
    pub incarnation: String,
    /// Current transfer metadata (set in `info()`).
    pub transfer: Option<TransferMetadata>,
}

impl LocalAgentInfo {
    /// The endpoint peers use; `None` until transfer metadata is set.
    pub fn endpoint(&self) -> Option<PeerEndpoint> {
        self.transfer
            .clone()
            .map(|transfer| PeerEndpoint { transfer })
    }
}

/// Statistics snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AgentStats {
    /// Handles not yet released.
    pub retained_handles: u64,
    /// Batches still in progress.
    pub in_progress_batches: u64,
    /// Registered regions.
    pub registered_regions: u64,
    /// Free staging slots.
    pub staging_free_slots: u64,
    /// Quarantined staging slots (out of use until their hold ends; refreshed when the pool is
    /// used).
    pub staging_quarantined_slots: u64,
    /// Handles whose caller buffers are quarantined after an uncertain transfer.
    pub direct_quarantined_handles: u64,
    /// Key-change callback batches that failed.
    pub key_change_callback_errors: u64,
    /// Units of work keeping the event loop spinning.
    pub outstanding_work: u64,
}

/// Host DRAM buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferDescriptor {
    /// Start address.
    pub address: u64,
    /// Length in bytes.
    pub length: u64,
    /// Device id (host DRAM only: must be 0).
    pub device_id: i32,
    /// NUMA node (registration only).
    pub numa_node: Option<i32>,
}

/// One object of a batch.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ObjectDescriptor {
    /// Key bytes.
    pub key: Vec<u8>,
    /// Namespace (default empty).
    pub namespace: String,
    /// Memory for the value.
    pub buffer: Option<BufferDescriptor>,
    /// Owners to try first.
    pub location_hints: Vec<String>,
}

impl ObjectDescriptor {
    /// `(namespace, key)` of the object.
    pub fn identity(&self) -> ObjectIdentity {
        (self.namespace.clone(), self.key.clone())
    }
}

/// Status of a batch while in flight or terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferStatus {
    /// Still running.
    InProg,
    /// Completed.
    Success,
    /// Some key was not found.
    NotFound,
    /// Failed.
    Error,
}

impl TransferStatus {
    /// The Python status string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InProg => "IN_PROG",
            Self::Success => "SUCCESS",
            Self::NotFound => "NOT_FOUND",
            Self::Error => "ERROR",
        }
    }
}

/// Terminal status of an object or batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TerminalStatus {
    /// Done.
    Success,
    /// Missing.
    NotFound,
    /// Failed.
    #[default]
    Error,
    /// No contiguous extent fits despite sufficient free bytes.
    FragmentationFull,
    /// Eligible disks have insufficient free capacity.
    CapacityFull,
}

impl TerminalStatus {
    /// The Python status string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Success => "SUCCESS",
            Self::NotFound => "NOT_FOUND",
            Self::Error => "ERROR",
            Self::FragmentationFull => "FRAGMENTATION_FULL",
            Self::CapacityFull => "CAPACITY_FULL",
        }
    }
}

/// Result of one object.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ObjectResult {
    /// Status.
    pub status: TerminalStatus,
    /// Owner that served / stores the object.
    pub owner: Option<String>,
}

/// Result of a batch: one entry per submitted object, in order, duplicates included.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BatchResult {
    /// Batch status.
    pub status: TerminalStatus,
    /// Per-object results.
    pub objects: Vec<(ObjectIdentity, ObjectResult)>,
}

/// Mode of `close()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseMode {
    /// Persist state.
    Clean,
    /// Discard state.
    Discard,
}

impl CloseMode {
    /// Parse `"CLEAN"` / `"DISCARD"`.
    pub(crate) fn parse(s: &str) -> Result<Self> {
        match s {
            "CLEAN" => Ok(Self::Clean),
            "DISCARD" => Ok(Self::Discard),
            _ => Err(Error::invalid("close mode must be CLEAN or DISCARD")),
        }
    }
}

/// Key bytes as G3 key text (valid keys are ASCII; others are rejected by G3 later).
pub(crate) fn key_text(bytes: &[u8]) -> String {
    match String::from_utf8(bytes.to_vec()) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok() -> AgentConfig {
        AgentConfig {
            name: "a".into(),
            ..Default::default()
        }
    }

    fn err(c: &AgentConfig) -> String {
        c.validate().unwrap_err().to_string()
    }

    #[test]
    fn defaults_valid() {
        let config = ok();
        config.validate().unwrap();
        assert_eq!(config.disk_snapshot_interval, Duration::from_secs(600));
        assert_eq!(config.disk_snapshot_memory_bytes, 64 << 20);
    }

    #[test]
    fn rejects() {
        let mut c = AgentConfig::default();
        assert!(err(&c).starts_with("name must"));
        c = ok();
        c.disk_snapshot_interval = Duration::ZERO;
        assert!(err(&c).starts_with("disk_snapshot_interval_ms"));
        c = ok();
        c.disk_snapshot_memory_bytes = (16 << 20) - 1;
        assert!(err(&c).starts_with("disk_snapshot_memory_bytes"));
        c = ok();
        c.ephemeral_index = true;
        assert_eq!(err(&c), "ephemeral_index requires clean_start");
        c.clean_start = true;
        c.validate().unwrap();
        c = ok();
        c.max_inflight = 0;
        assert_eq!(err(&c), "max_inflight must be in 1-65536");
        c = ok();
        c.staging_slot_bytes = 100;
        assert!(err(&c).starts_with("staging_slot_bytes"));
        c = ok();
        c.load_timeout = Some(Duration::ZERO);
        assert!(err(&c).starts_with("load_timeout_ms"));
        c = ok();
        c.net_control_idle_poll = Duration::ZERO;
        assert!(err(&c).starts_with("net_control_idle_poll_us"));
        c = ok();
        c.eviction.low_watermark = 0.95;
        assert!(err(&c).starts_with("eviction_policy"));
        c.eviction.low_watermark = 1.0;
        c.validate().unwrap();
        c = ok();
        c.replay_existing_keys = true;
        assert!(err(&c).starts_with("replay_existing_keys"));
        c = ok();
        c.pipeline_group_bytes = 5000;
        assert!(err(&c).starts_with("pipeline_group_bytes"));
        c = ok();
        c.ucx.groups = vec![UcxGroupConfig::default()];
        assert_eq!(
            err(&c),
            "ucx.groups must contain at least one device per group"
        );
        c = ok();
        c.ucx.groups = (0..65).map(|i| group(0, &[&format!("mlx5_{i}")])).collect();
        assert_eq!(err(&c), "ucx.groups must contain 1-64 groups");
        c = ok();
        c.ucx.groups = vec![group(0, &["mlx5_0", "mlx5_1"]), group(1, &["mlx5_1:1"])];
        assert_eq!(err(&c), "ucx.groups devices must be unique across groups");
        c = ok();
        c.ucx.groups = vec![group(0, &["mlx5_0"])];
        c.validate().unwrap();
        c.ucx.groups = vec![
            group(0, &["mlx5_0", "mlx5_1", "mlx5_2"]),
            group(1, &["mlx5_3"]),
            group(2, &["mlx5_4", "mlx5_5"]),
        ];
        c.validate().unwrap();
        c.ucx.groups = (0..64).map(|i| group(0, &[&format!("mlx5_{i}")])).collect();
        c.validate().unwrap();
        c = ok();
        c.staging_device_numa_nodes.insert(1, 0);
        assert!(err(&c).starts_with("staging_device_numa_nodes"));
    }

    fn group(numa_node: i32, devices: &[&str]) -> UcxGroupConfig {
        UcxGroupConfig {
            numa_node,
            devices: devices.iter().map(|d| (*d).to_owned()).collect(),
        }
    }

    #[test]
    fn close_mode() {
        assert_eq!(CloseMode::parse("CLEAN").unwrap(), CloseMode::Clean);
        assert!(CloseMode::parse("x").is_err());
    }
}
