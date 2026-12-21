// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Shared G3 value types.
//!
//! Only the pure data types live here; the transfer/telemetry-carrying
//! structs belong to the I/O layer.

/// Device identifier.
pub type DeviceId = u64;

/// Per-item outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Status {
    /// The item completed.
    #[default]
    Success,
    /// The key or the device doesn't exist.
    NotFound,
    /// No free extents or record slots are left on the device.
    DiskFull,
    /// Free units suffice in total but no contiguous extent fits.
    FragmentationFull,
    /// Invalid key, size, registration token or alignment.
    InvalidArgument,
    /// A store of the same key is pending, or the store isn't ready.
    Busy,
    /// Not committed, because another item of the batch failed or the operation was cancelled.
    Cancelled,
    /// A native I/O request failed.
    IoError,
}

/// Outcome of `init`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InitStatus {
    /// Every device is open and ready.
    #[default]
    Success,
    /// A device configuration is invalid, or an existing file doesn't match it.
    InvalidArgument,
    /// The store isn't new or failed, or a `close` is running.
    Busy,
    /// Opening, reading or preparing a device file failed.
    IoError,
}

/// Outcome of a memory registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegistrationStatus {
    /// The memory is registered.
    #[default]
    Success,
    /// The range is invalid or overlaps an existing registration.
    InvalidArgument,
    /// The store isn't ready.
    Busy,
    /// NIXL failed to register the memory.
    IoError,
}

/// Outcome of closing a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CloseStatus {
    /// Closed and persisted in the requested mode.
    #[default]
    Success,
    /// `init` or another `close` is running.
    Busy,
    /// Persisting or releasing resources failed; `close` may be retried.
    IoError,
}

/// How a device is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseMode {
    /// Write the live records, then a CLEAN header, so the next `init` keeps the values.
    Clean,
    /// Leave the media DIRTY, so the next `init` resets the device.
    Discard,
}

/// Lifecycle state of a `LocalG3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifecycle {
    /// Created; `init` hasn't run.
    New,
    /// `init` is running.
    Initializing,
    /// Accepting work.
    Ready,
    /// `close` is running; new work is refused.
    Closing,
    /// `close` completed.
    Closed,
    /// `init` failed; it may be retried.
    Failed,
}

/// Exact identity: namespace plus key bytes.
///
/// Both are validated to be ASCII (`valid_key`), so `String` is lossless; the
/// derived `Ord` is bytewise (namespace first, then key), which is the ordering of the on-disk records.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Key {
    /// Namespace.
    pub namespace: String,
    /// Key bytes; may contain NUL.
    pub key_bytes: String,
}

impl Key {
    /// Convenience constructor.
    pub fn new(namespace: impl Into<String>, key_bytes: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            key_bytes: key_bytes.into(),
        }
    }
}

/// Owner-local DRAM registration token (id 0 is invalid).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RegistrationToken {
    /// Registration id. Ids are never reused, so a stale token is rejected.
    pub id: u64,
}

/// A readable key and the device that holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyLocation {
    /// The key.
    pub identity: Key,
    /// The device that holds it.
    pub device_id: DeviceId,
}

/// A removal request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Removal {
    /// The key to remove.
    pub identity: Key,
    /// The device to remove it from.
    pub device_id: DeviceId,
}

/// Kernel interface of the NIXL POSIX backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoBackend {
    /// Linux AIO.
    #[default]
    Aio,
    /// io_uring.
    Uring,
}

/// Per-device configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceConfig {
    /// Caller-chosen id that names the device in every other call.
    pub device_id: DeviceId,
    /// Regular file or block device that holds the store; see "Device types" in
    /// `docs/g3_contract.md`.
    pub path: String,
    /// Create the file if it doesn't exist. Invalid for a block device.
    pub allow_creation: bool,
    /// Size of the store: header, records and data area. An existing regular file must be
    /// exactly this long; a block device must be at least this large (the rest is unused).
    pub capacity_bytes: u64,
    /// Extent size; every value occupies whole extents. A multiple of 4096.
    pub unit_bytes: u64,
    /// Smallest value accepted. The largest is limited only by the data area.
    pub min_object_bytes: u64,
    /// Longest key accepted, 1..=256.
    pub max_key_bytes: u32,
    /// Open with O_DIRECT. Buffers must then be 4096-byte aligned.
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

/// I/O execution configuration for [`super::LocalG3`].
///
/// Selects the backend, worker count, kernel queue size, polling interval, and telemetry
/// identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalG3Config {
    /// Kernel interface of the NIXL POSIX backend.
    pub backend: IoBackend,
    /// 0: owner executor; 1..=64: native payload workers.
    pub execute_threads: usize,
    /// Bounded kernel submission queue size, 16..=1024 (default 256).
    pub native_kernel_queue: usize,
    /// How often the reactor polls native requests for completion.
    pub polling_interval: std::time::Duration,
    /// Routine snapshot interval; defaults to 600 seconds.
    pub snapshot_interval: std::time::Duration,
    /// Per-device transient snapshot memory budget; defaults to 64 MiB.
    pub snapshot_memory_bytes: usize,
    /// Start every device empty: a recognized device keeps its geometry but gets a fresh
    /// incarnation, and its snapshot is not read, so no old key is recovered and no stale
    /// checkpoint can be selected later. Defaults to `false` (recover).
    pub clean_start: bool,
    /// Keep the index of this open in memory only: no routine or delete-forced snapshot is
    /// written and `checkpoint` fails, so a removal completes after the index update and its
    /// extent is allocatable again at once. Only `close(CloseMode::Clean)` publishes a
    /// snapshot, after all operations drained. After a crash every device opens empty, since
    /// the only durable snapshot of the incarnation is the empty one `clean_start` wrote;
    /// hence `init` rejects this option without `clean_start`. Defaults to `false`.
    pub ephemeral_index: bool,
    /// Require existing active v2 media and never create or reset it.
    pub require_existing_v2: bool,
    /// Require exclusively created new regular files.
    pub require_new_media: bool,
    /// SsdPooling Agent name for telemetry attributes; may be empty.
    pub telemetry_agent: String,
}

impl Default for LocalG3Config {
    fn default() -> Self {
        Self {
            backend: IoBackend::Aio,
            execute_threads: 0,
            native_kernel_queue: 256,
            polling_interval: std::time::Duration::from_micros(1000),
            snapshot_interval: std::time::Duration::from_secs(600),
            snapshot_memory_bytes: 64 * 1024 * 1024,
            clean_start: false,
            ephemeral_index: false,
            require_existing_v2: false,
            require_new_media: false,
            telemetry_agent: String::new(),
        }
    }
}

/// Per-device space accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceStats {
    /// The device.
    pub device_id: DeviceId,
    /// `Success`, `IoError` for a failed device, or `NotFound` if the device is unknown or
    /// the store isn't ready.
    pub status: Status,
    /// Extent size of the device (the granularity of every byte value); 0 if unknown.
    pub unit_bytes: u64,
    /// Size of the data area: free + reserved + allocated.
    pub data_bytes: u64,
    /// Extents not in use.
    pub free_bytes: u64,
    /// Extents held by stores that haven't committed yet.
    pub reserved_bytes: u64,
    /// Extents of readable values.
    pub allocated_bytes: u64,
    /// Number of readable values.
    pub live_records: u64,
}

impl Default for DeviceStats {
    fn default() -> Self {
        Self {
            device_id: 0,
            status: Status::NotFound,
            unit_bytes: 0,
            data_bytes: 0,
            free_bytes: 0,
            reserved_bytes: 0,
            allocated_bytes: 0,
            live_records: 0,
        }
    }
}

/// Persistent device identity for catalog records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceIdentity {
    /// The device.
    pub device_id: DeviceId,
    /// `Success`, or `NotFound` if the device is unknown or the store isn't ready.
    pub status: Status,
    /// Canonical lowercase UUID text; empty unless `Success`.
    pub uuid: String,
    /// Always `"1"`.
    pub generation: String,
}

impl Default for DeviceIdentity {
    fn default() -> Self {
        Self {
            device_id: 0,
            status: Status::NotFound,
            uuid: String::new(),
            generation: String::new(),
        }
    }
}

/// Per-device close outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCloseResult {
    /// The device.
    pub device_id: DeviceId,
    /// How closing it went.
    pub status: CloseStatus,
}

/// Validate namespace syntax and `1..=max_key_bytes` ASCII key bytes
/// (NUL allowed).
pub fn valid_key(identity: &Key, max_key_bytes: u32) -> bool {
    if max_key_bytes == 0
        || max_key_bytes > 256
        || identity.key_bytes.is_empty()
        || identity.key_bytes.len() > max_key_bytes as usize
        || identity.namespace.len() > 256
    {
        return false;
    }
    identity.key_bytes.bytes().all(|b| b < 128)
        && identity
            .namespace
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b',' | b'.' | b':' | b'-' | b'_'))
}

/// `valid_key` with the default `max_key_bytes` of 256.
pub fn valid_key_default(identity: &Key) -> bool {
    valid_key(identity, 256)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_validation() {
        assert!(valid_key_default(&Key::new("kv,A.0:_-", "key")));
        assert!(valid_key_default(&Key::new("", "a\0b")));
        assert!(!valid_key_default(&Key::new("bad/name", "key")));
        assert!(!valid_key_default(&Key::new("bad name", "key")));
        assert!(!valid_key_default(&Key::new("kv", "")));
        assert!(!valid_key_default(&Key::new("kv", "\u{80}")));
        assert!(valid_key_default(&Key::new("kv", "a".repeat(256))));
        assert!(!valid_key_default(&Key::new("kv", "a".repeat(257))));
        assert!(!valid_key(&Key::new("kv", "abc"), 2));
        assert!(!valid_key(&Key::new("kv", "a"), 257));
        assert!(!valid_key(&Key::new("kv", "a"), 0));
        assert!(valid_key_default(&Key::new("n".repeat(256), "a")));
        assert!(!valid_key_default(&Key::new("n".repeat(257), "a")));
    }

    #[test]
    fn key_order_is_bytewise_namespace_first() {
        let mut v = [Key::new("kv", "b"), Key::new("a", "z"), Key::new("kv", "a")];
        v.sort();
        assert_eq!(v[0], Key::new("a", "z"));
        assert_eq!(v[1], Key::new("kv", "a"));
    }

    #[test]
    fn defaults_are_the_documented_ones() {
        let c = DeviceConfig::default();
        assert_eq!((c.unit_bytes, c.min_object_bytes), (65536, 1));
        assert_eq!(c.max_key_bytes, 256);
        let config = LocalG3Config::default();
        assert_eq!(config.native_kernel_queue, 256);
    }
}
