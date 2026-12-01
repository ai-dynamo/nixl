// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The NSClient config file.
//!
//! The file is TOML. It holds the memory layout, the orchestration and
//! listener settings and the process options. Every top-level key and table
//! is optional and defaults to the built-in value; `length` in a Global
//! segment is required. An unknown key is an error.
//! `crates/nsclient/nsclient.example.toml` lists every key.

use std::fmt::{self, Display};
use std::io;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::{Path, PathBuf};
use std::time::Duration;

use nixl_store_allocator::SlotClassLayout;
use nixl_store_rpc::{
    DEFAULT_READ_AHEAD_BYTES, DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_BYTES,
    DEFAULT_SEND_BATCH_FRAMES, read_ahead_capacity, send_batch_capacity, validate_nonzero,
};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationConstraints, RegionId, SegmentId, SizeClassId, SlotIndex,
};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer};

use crate::frontend::ListenerConfig;
use crate::orchestration::OrchestrationConfig;
use crate::{
    AllocatorConfig, ClientSlotLayout, CoreError, NsClientConfig, PageSize, RegionConfig,
    SegmentConfig,
};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const STAGING_REGION_ID: RegionId = RegionId::new(1);

/// The contents of an NSClient config file. A key or table it leaves out
/// keeps its default.
#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// The Manager address; the default is `127.0.0.1:50051`.
    pub manager: SocketAddr,
    /// The RPC read-ahead capacity in bytes. The default is 32 KiB.
    #[serde(deserialize_with = "size_in_bytes")]
    pub rpc_read_ahead_bytes: usize,
    /// The RPC send batch capacity in bytes. The default is 32 KiB.
    #[serde(deserialize_with = "size_in_bytes")]
    pub rpc_send_batch_bytes: usize,
    /// Maximum number of frames in one RPC send batch. The default is 32.
    pub rpc_send_batch_frames: usize,
    /// Maximum number of received RPC frames handled before the RPC worker
    /// polls other work. The default is 32.
    pub rpc_receive_batch_frames: usize,
    /// The socket path that connectors attach to; there is no default, see
    /// [`Settings::socket_path`].
    pub socket: Option<PathBuf>,
    /// How long stopping the listener and the orchestrator may take; the
    /// default is 10 seconds.
    #[serde(deserialize_with = "duration")]
    pub shutdown_grace: Duration,
    /// The allocator of staging; the default is buddy.
    allocator: Allocator,
    staging: StagingSettings,
    /// The default is one segment; `global_segment = []` has none.
    global_segment: Vec<GlobalSegmentSettings>,
    /// Validated when the file is parsed.
    pub orchestration: OrchestrationConfig,
    pub listener: ListenerConfig,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            manager: SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 50051)),
            rpc_read_ahead_bytes: DEFAULT_READ_AHEAD_BYTES,
            rpc_send_batch_bytes: DEFAULT_SEND_BATCH_BYTES,
            rpc_send_batch_frames: DEFAULT_SEND_BATCH_FRAMES,
            rpc_receive_batch_frames: DEFAULT_RECEIVE_BATCH_FRAMES,
            socket: None,
            shutdown_grace: Duration::from_secs(10),
            allocator: Allocator::Buddy,
            staging: StagingSettings::default(),
            global_segment: vec![GlobalSegmentSettings {
                length: Size(2 * MIB),
                page_size: PageSize::Standard,
                min_object: GlobalSegmentSettings::default_min_object(),
                max_object: GlobalSegmentSettings::default_max_object(),
                alignment: GlobalSegmentSettings::default_alignment(),
            }],
            orchestration: OrchestrationConfig::default(),
            listener: ListenerConfig::default(),
        }
    }
}

/// A config file that cannot be read, parsed or used.
#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    /// The file cannot be read.
    #[error("cannot read {}: {source}", .path.display())]
    Read { path: PathBuf, source: io::Error },
    /// The file is not valid TOML, has an unknown key or a value of the wrong
    /// type. The message names the key and its line.
    #[error(transparent)]
    Parse(#[from] toml::de::Error),
    /// A value is rejected by the configuration it builds.
    #[error("{key}: {reason}")]
    Invalid { key: String, reason: String },
}

/// The allocator that divides staging into buffers.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Allocator {
    #[default]
    Buddy,
    SizeClasses,
}

/// The staging region. With the buddy allocator its buffers are given by
/// `buddy`; with size classes they are `classes`, laid out one after another.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct StagingSettings {
    page_size: PageSize,
    buddy: Option<BuddySettings>,
    /// The default is 16 slots of 64 KiB.
    classes: Option<Vec<ClassSettings>>,
}

/// Buddy blocks of `min_buffer` to `max_buffer` bytes over `length` bytes.
#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct BuddySettings {
    length: Size,
    min_buffer: Size,
    max_buffer: Size,
}

impl Default for BuddySettings {
    fn default() -> Self {
        Self {
            length: Size(MIB),
            min_buffer: Size(64 * KIB),
            max_buffer: Size(64 * KIB),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClassSettings {
    count: u64,
    size: Size,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GlobalSegmentSettings {
    length: Size,
    #[serde(default)]
    page_size: PageSize,
    #[serde(default = "GlobalSegmentSettings::default_min_object")]
    min_object: Size,
    #[serde(default = "GlobalSegmentSettings::default_max_object")]
    max_object: Size,
    #[serde(default = "GlobalSegmentSettings::default_alignment")]
    alignment: u64,
}

/// A byte count: an integer, or a string `"<n>KiB"`, `"<n>MiB"` or `"<n>GiB"`.
#[derive(Clone, Copy, Debug)]
struct Size(u64);

impl<'de> Deserialize<'de> for Size {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SizeVisitor;

        impl Visitor<'_> for SizeVisitor {
            type Value = Size;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str(r#"a byte count or "<n>KiB", "<n>MiB", "<n>GiB""#)
            }

            fn visit_u64<E: de::Error>(self, bytes: u64) -> Result<Size, E> {
                Ok(Size(bytes))
            }

            fn visit_i64<E: de::Error>(self, bytes: i64) -> Result<Size, E> {
                u64::try_from(bytes)
                    .map(Size)
                    .map_err(|_| E::invalid_value(de::Unexpected::Signed(bytes), &self))
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<Size, E> {
                parse_size(text)
                    .map(Size)
                    .ok_or_else(|| E::invalid_value(de::Unexpected::Str(text), &self))
            }
        }

        deserializer.deserialize_any(SizeVisitor)
    }
}

fn size_in_bytes<'de, D: Deserializer<'de>>(deserializer: D) -> Result<usize, D::Error> {
    let Size(bytes) = Size::deserialize(deserializer)?;
    usize::try_from(bytes).map_err(|_| de::Error::custom("byte count exceeds usize::MAX"))
}

/// Parses `"<n>KiB"`, `"<n>MiB"` or `"<n>GiB"` with a decimal integer `n`.
fn parse_size(text: &str) -> Option<u64> {
    let (number, unit) = [("KiB", KIB), ("MiB", MIB), ("GiB", 1024 * MIB)]
        .into_iter()
        .find_map(|(suffix, unit)| text.strip_suffix(suffix).map(|number| (number, unit)))?;
    if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    number.parse::<u64>().ok()?.checked_mul(unit)
}

/// A duration: a string `"<n>s"`, `"<n>ms"` or `"<n>us"` with a decimal
/// integer `n`. It holds at most `u64::MAX` milliseconds, far below the range
/// of `Instant`.
#[derive(Clone, Copy, Debug)]
struct ConfigDuration(Duration);

impl<'de> Deserialize<'de> for ConfigDuration {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DurationVisitor;

        impl Visitor<'_> for DurationVisitor {
            type Value = ConfigDuration;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str(r#"a duration "<n>s", "<n>ms" or "<n>us""#)
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<ConfigDuration, E> {
                parse_duration(text)
                    .map(ConfigDuration)
                    .ok_or_else(|| E::invalid_value(de::Unexpected::Str(text), &self))
            }
        }

        deserializer.deserialize_str(DurationVisitor)
    }
}

/// Parses `"<n>s"`, `"<n>ms"` or `"<n>us"` with a decimal integer `n`, up to
/// `u64::MAX` milliseconds.
fn parse_duration(text: &str) -> Option<Duration> {
    type FromCount = fn(u64) -> Option<Duration>;
    let (number, from_count): (&str, FromCount) = if let Some(number) = text.strip_suffix("ms") {
        (number, |count| Some(Duration::from_millis(count)))
    } else if let Some(number) = text.strip_suffix("us") {
        (number, |count| Some(Duration::from_micros(count)))
    } else {
        let number = text.strip_suffix('s')?;
        (number, |count| {
            count.checked_mul(1000).map(Duration::from_millis)
        })
    };
    if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    from_count(number.parse().ok()?)
}

/// Deserializes a duration field of a config struct (see [`ConfigDuration`]).
pub(crate) fn duration<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
    ConfigDuration::deserialize(deserializer).map(|duration| duration.0)
}

/// Deserializes a duration field that MUST NOT be zero.
pub(crate) fn nonzero_duration<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Duration, D::Error> {
    let duration = duration(deserializer)?;
    if duration.is_zero() {
        return Err(de::Error::invalid_value(
            de::Unexpected::Str("0"),
            &"a nonzero duration",
        ));
    }
    Ok(duration)
}

fn invalid(key: impl Into<String>, reason: impl Display) -> SettingsError {
    SettingsError::Invalid {
        key: key.into(),
        reason: reason.to_string(),
    }
}

impl Settings {
    /// Parses the text of a config file.
    pub fn from_toml(text: &str) -> Result<Self, SettingsError> {
        let settings: Self = toml::from_str(text)?;
        read_ahead_capacity(settings.rpc_read_ahead_bytes)
            .map_err(|error| invalid("rpc_read_ahead_bytes", error))?;
        send_batch_capacity(settings.rpc_send_batch_bytes)
            .map_err(|error| invalid("rpc_send_batch_bytes", error))?;
        validate_nonzero("rpc_send_batch_frames", settings.rpc_send_batch_frames)
            .map_err(|error| invalid("rpc_send_batch_frames", error))?;
        validate_nonzero(
            "rpc_receive_batch_frames",
            settings.rpc_receive_batch_frames,
        )
        .map_err(|error| invalid("rpc_receive_batch_frames", error))?;
        settings
            .orchestration
            .validate()
            .map_err(|error| invalid("orchestration", error))?;
        Ok(settings)
    }

    /// Reads and parses the config file at `path`.
    pub fn load(path: &Path) -> Result<Self, SettingsError> {
        let text = std::fs::read_to_string(path).map_err(|source| SettingsError::Read {
            path: path.to_owned(),
            source,
        })?;
        Self::from_toml(&text)
    }

    /// The socket path; an error without one.
    pub fn socket_path(&self) -> Result<&Path, SettingsError> {
        self.socket.as_deref().ok_or_else(|| {
            invalid(
                "socket",
                "no socket path: give --socket or the config file's socket key",
            )
        })
    }

    /// Builds the memory configuration: staging and the Global segments.
    ///
    /// Staging is region 1. Global segment `i` (from 0, in file order) gets
    /// segment ID `i + 1` and region ID `i + 2`, and its capacity is its length.
    pub fn nsclient_config(&self) -> Result<NsClientConfig, SettingsError> {
        let (staging, allocator) = match self.allocator {
            Allocator::Buddy => self.buddy_staging()?,
            Allocator::SizeClasses => self.size_class_staging()?,
        };
        let segments = self.global_segments()?;
        NsClientConfig::try_new(staging, allocator, segments)
            .map_err(|error| invalid(key_of(&error), error))
    }

    /// The staging region and its buddy buffer sizes.
    fn buddy_staging(&self) -> Result<(RegionConfig, AllocatorConfig), SettingsError> {
        let staging = &self.staging;
        if staging.classes.is_some() {
            return Err(invalid(
                "staging.classes",
                "needs allocator = \"size_classes\"",
            ));
        }
        let default = BuddySettings::default();
        let buddy = staging.buddy.as_ref().unwrap_or(&default);
        let region =
            RegionConfig::try_with_page_size(STAGING_REGION_ID, buddy.length.0, staging.page_size)
                .map_err(|error| invalid("staging.buddy", error))?;
        let staging_buffers = buddy.min_buffer.0..=buddy.max_buffer.0;
        Ok((region, AllocatorConfig::Buddy { staging_buffers }))
    }

    /// The staging region and its size classes, which get class IDs from 1
    /// and lie one after another; the region is as long as the classes.
    fn size_class_staging(&self) -> Result<(RegionConfig, AllocatorConfig), SettingsError> {
        let staging = &self.staging;
        if staging.buddy.is_some() {
            return Err(invalid("staging.buddy", "needs allocator = \"buddy\""));
        }
        let default_classes = [ClassSettings {
            count: 16,
            size: Size(64 * KIB),
        }];
        let classes = staging.classes.as_deref().unwrap_or(&default_classes);

        let overflow = || invalid("staging.classes", "the staging length overflows u64");
        let mut starts = Vec::with_capacity(classes.len());
        let (mut first_index, mut length) = (0_u64, 0_u64);
        for class in classes {
            starts.push((first_index, length));
            let bytes = class.count.checked_mul(class.size.0).ok_or_else(overflow)?;
            first_index = first_index.checked_add(class.count).ok_or_else(overflow)?;
            length = length.checked_add(bytes).ok_or_else(overflow)?;
        }
        let region = RegionConfig::try_with_page_size(STAGING_REGION_ID, length, staging.page_size)
            .map_err(|error| invalid("staging", error))?;
        let staging_classes = classes
            .iter()
            .zip(starts)
            .enumerate()
            .map(|(index, (class, (first_index, offset)))| {
                let key = || format!("staging.classes[{index}]");
                let id =
                    u32::try_from(index + 1).map_err(|_| invalid(key(), "too many classes"))?;
                let layout = SlotClassLayout::try_new(
                    SlotIndex::new(first_index),
                    class.count,
                    class.size.0,
                    offset,
                    class.size.0,
                    length,
                )
                .map_err(|error| invalid(key(), error))?;
                Ok((SizeClassId::new(id), layout))
            })
            .collect::<Result<_, SettingsError>>()?;
        let allocator = AllocatorConfig::SizeClasses {
            staging_classes,
            client_slot_layout: ClientSlotLayout::default(),
        };
        Ok((region, allocator))
    }

    fn global_segments(&self) -> Result<Vec<SegmentConfig>, SettingsError> {
        self.global_segment
            .iter()
            .enumerate()
            .map(|(index, segment)| {
                segment
                    .segment_config(index as u64)
                    .map_err(|reason| invalid(format!("global_segment[{index}]"), reason))
            })
            .collect()
    }
}

impl GlobalSegmentSettings {
    const fn default_min_object() -> Size {
        Size(1)
    }

    const fn default_max_object() -> Size {
        Size(256 * KIB)
    }

    const fn default_alignment() -> u64 {
        64
    }

    /// The config of the segment at `index` in file order.
    fn segment_config(&self, index: u64) -> Result<SegmentConfig, String> {
        let region_id = index.checked_add(2).ok_or("too many Global segments")?;
        let region = RegionConfig::try_with_page_size(
            RegionId::new(region_id),
            self.length.0,
            self.page_size,
        )
        .map_err(|error| error.to_string())?;
        let id = SegmentId::try_new(index + 1, AllocationAuthority::Manager)
            .map_err(|error| error.to_string())?;
        let constraints =
            AllocationConstraints::new(self.min_object.0, self.max_object.0, self.alignment);
        SegmentConfig::try_new(id, region, constraints, self.length.0)
            .map_err(|error| error.to_string())
    }
}

/// The key of the file that an error of the whole memory configuration
/// comes from, found by the region or segment the error names.
fn key_of(error: &CoreError) -> String {
    use CoreError::*;
    let region = |id: RegionId| {
        if id == STAGING_REGION_ID {
            "staging".to_owned()
        } else {
            format!("global_segment[{}]", id.get() - 2)
        }
    };
    let segment = |id: SegmentId| format!("global_segment[{}]", id.get() - 1);
    match *error {
        LocalClassTooLarge(id) | InvalidClassGeometry(id) | DuplicateClassCapacity(id)
            if id == STAGING_REGION_ID =>
        {
            "staging.classes".to_owned()
        }
        InvalidStagingBuffers(_) => "staging.buddy".to_owned(),
        InvalidRegion(id) | UnalignedHugePageRegion(id, ..) | DuplicateSegmentRegion(id) => {
            region(id)
        }
        InvalidAllocationConstraints(id)
        | DuplicateSegment(id)
        | SegmentUsesStagingRegion(id)
        | SegmentCapacityExceedsRegion(id, _)
        | CapacityBelowMinimumObject(id)
        | CapacityBelowMaximumObject(id) => segment(id),
        _ => "memory".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroUsize};
    use std::path::Path;
    use std::time::Duration;

    use nixl_store_allocator::BuddyLayout;
    use nixl_store_types::internal::{
        AllocationAuthority, AllocationConstraints, RegionId, SegmentId,
    };

    use super::*;
    use crate::frontend::ListenerConfig;
    use crate::orchestration::OrchestrationConfig;
    use crate::{PageSize, SlotGeometry};

    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    const GIB: u64 = 1024 * MIB;

    fn parse(text: &str) -> Settings {
        Settings::from_toml(text).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The message of the parse error `text` gives.
    fn parse_error(text: &str) -> String {
        match Settings::from_toml(text) {
            Err(error @ SettingsError::Parse(_)) => error.to_string(),
            other => panic!("expected a parse error for {text:?}, got {other:?}"),
        }
    }

    /// The key of the error that parsing `text` or building the memory
    /// configuration from it gives.
    fn invalid_key(text: &str) -> String {
        let error = match Settings::from_toml(text) {
            Err(error) => error,
            Ok(settings) => settings
                .nsclient_config()
                .expect_err("the memory configuration is invalid"),
        };
        match error {
            SettingsError::Invalid { key, .. } => key,
            other => panic!("expected an invalid setting, got {other:?}"),
        }
    }

    fn staging_length(text: &str) -> u64 {
        parse(text)
            .nsclient_config()
            .unwrap()
            .staging_region()
            .length()
    }

    fn assert_built_in(settings: &Settings) {
        let config = settings.nsclient_config().unwrap();
        assert_eq!(config.total_memory_bytes(), 3 * MIB);
        let staging = config.staging_region();
        assert_eq!(staging.id(), RegionId::new(1));
        assert_eq!(staging.length(), MIB);
        assert_eq!(staging.page_size(), PageSize::Standard);
        assert_eq!(
            config.staging_layout(),
            &SlotGeometry::Buddy {
                first_slot_index: SlotIndex::new(0),
                layout: BuddyLayout::try_new(MIB, 64 * KIB, 64 * KIB).unwrap()
            }
        );
        let segments: Vec<_> = config.segments().collect();
        assert_eq!(segments.len(), 1);
        let segment = segments[0];
        assert_eq!(
            segment.id(),
            SegmentId::try_new(1, AllocationAuthority::Manager).unwrap()
        );
        assert_eq!(segment.region_id(), RegionId::new(2));
        assert_eq!(segment.region().length(), 2 * MIB);
        assert_eq!(segment.region().page_size(), PageSize::Standard);
        assert_eq!(
            segment.allocation_constraints(),
            AllocationConstraints::new(1, 256 * KIB, 64)
        );
        assert_eq!(segment.total_capacity_bytes(), 2 * MIB);

        assert_eq!(settings.orchestration, OrchestrationConfig::default());
        let listener = settings.listener;
        let default = ListenerConfig::default();
        assert_eq!(listener.handshake_deadline, default.handshake_deadline);
        assert_eq!(listener.max_handshakes, default.max_handshakes);
        assert_eq!(listener.max_records, default.max_records);
    }

    fn assert_process_defaults(settings: &Settings) {
        assert_eq!(settings.manager, "127.0.0.1:50051".parse().unwrap());
        assert_eq!(settings.rpc_read_ahead_bytes, DEFAULT_READ_AHEAD_BYTES);
        assert_eq!(settings.rpc_send_batch_bytes, DEFAULT_SEND_BATCH_BYTES);
        assert_eq!(settings.rpc_send_batch_frames, DEFAULT_SEND_BATCH_FRAMES);
        assert_eq!(
            settings.rpc_receive_batch_frames,
            DEFAULT_RECEIVE_BATCH_FRAMES
        );
        assert_eq!(settings.socket, None);
        assert!(settings.socket_path().is_err());
        assert_eq!(settings.shutdown_grace, Duration::from_secs(10));
    }

    #[test]
    fn an_empty_file_is_the_built_in_setup() {
        let settings = parse("");
        assert_built_in(&settings);
        assert_process_defaults(&settings);
    }

    #[test]
    fn the_example_file_is_the_built_in_setup() {
        let settings = parse(include_str!("../nsclient.example.toml"));
        assert_built_in(&settings);
        assert_process_defaults(&settings);
    }

    #[test]
    fn every_key_is_applied() {
        let settings = parse(
            r#"
            manager = "10.0.0.5:50051"
            rpc_read_ahead_bytes = 49152
            rpc_send_batch_bytes = 8192
            rpc_send_batch_frames = 8
            rpc_receive_batch_frames = 4
            socket = "/run/x.sock"
            shutdown_grace = "3s"

            [staging]
            page_size = "standard"

            [staging.buddy]
            length = "4MiB"
            min_buffer = "4KiB"
            max_buffer = "1MiB"

            [[global_segment]]
            length = "4MiB"
            page_size = "standard"
            min_object = 64
            max_object = "1MiB"
            alignment = 128

            [[global_segment]]
            length = "2MiB"

            [orchestration]
            shard_count = 2
            max_sessions = 8
            session_admission_limit = 16
            process_admission_limit = 128
            get_completion_credits = 256
            staging_wait_deadline = "7s"
            transfer_deadline = "5000ms"
            transfer_poll_interval = "300us"
            transfer_spin = "0s"
            peer_cache_capacity = 32

            [listener]
            handshake_deadline = "1500ms"
            max_handshakes = 3
            max_records = 77
            "#,
        );
        assert_eq!(settings.manager, "10.0.0.5:50051".parse().unwrap());
        assert_eq!(settings.rpc_read_ahead_bytes, 49152);
        assert_eq!(settings.rpc_send_batch_bytes, 8192);
        assert_eq!(settings.rpc_send_batch_frames, 8);
        assert_eq!(settings.rpc_receive_batch_frames, 4);
        assert_eq!(settings.socket_path().unwrap(), Path::new("/run/x.sock"));
        assert_eq!(settings.shutdown_grace, Duration::from_secs(3));

        let config = settings.nsclient_config().unwrap();
        assert_eq!(config.staging_region().length(), 4 * MIB);
        assert_eq!(
            config.staging_layout(),
            &SlotGeometry::Buddy {
                first_slot_index: SlotIndex::new(0),
                layout: BuddyLayout::try_new(4 * MIB, 4 * KIB, MIB).unwrap()
            }
        );
        assert_eq!(config.segments().count(), 2);
        for (index, length, constraints) in [
            (0, 4 * MIB, AllocationConstraints::new(64, MIB, 128)),
            (1, 2 * MIB, AllocationConstraints::new(1, 256 * KIB, 64)),
        ] {
            let id = SegmentId::try_new(index + 1, AllocationAuthority::Manager).unwrap();
            let segment = config.segment(id).unwrap();
            assert_eq!(segment.region_id(), RegionId::new(index + 2));
            assert_eq!(segment.region().length(), length);
            assert_eq!(segment.total_capacity_bytes(), length);
            assert_eq!(segment.allocation_constraints(), constraints);
        }

        assert_eq!(
            settings.orchestration,
            OrchestrationConfig {
                shard_count: NonZeroUsize::new(2).unwrap(),
                max_sessions: 8,
                session_admission_limit: 16,
                process_admission_limit: 128,
                get_completion_credits: 256,
                staging_wait_deadline: Duration::from_millis(7000),
                transfer_deadline: Duration::from_millis(5000),
                transfer_poll_interval: Duration::from_micros(300),
                transfer_spin: Duration::ZERO,
                peer_cache_capacity: 32,
            }
        );
        let listener = settings.listener;
        assert_eq!(listener.handshake_deadline, Duration::from_millis(1500));
        assert_eq!(listener.max_handshakes, NonZeroUsize::new(3).unwrap());
        assert_eq!(listener.max_records, NonZeroU32::new(77).unwrap());
    }

    #[test]
    fn sizes_take_bytes_or_binary_units() {
        let one_class = |size: &str| {
            format!("[staging.buddy]\nlength = {size}\nmin_buffer = 1\nmax_buffer = 1\n")
        };
        let rpc_read_ahead = |size: &str| format!("rpc_read_ahead_bytes = {size}");
        for (size, bytes) in [
            ("4096", 4096),
            (r#""64KiB""#, 64 * KIB),
            (r#""2MiB""#, 2 * MIB),
            (r#""1GiB""#, GIB),
        ] {
            assert_eq!(staging_length(&one_class(size)), bytes, "{size}");
            assert_eq!(
                parse(&rpc_read_ahead(size)).rpc_read_ahead_bytes,
                usize::try_from(bytes).unwrap(),
                "{size}"
            );
            assert_eq!(
                parse(&format!("rpc_send_batch_bytes = {size}")).rpc_send_batch_bytes,
                usize::try_from(bytes).unwrap(),
                "{size}"
            );
        }
        for size in [
            r#""64KB""#,
            r#""1.5MiB""#,
            r#""MiB""#,
            r#""-1KiB""#,
            "-1",
            r#""20000000000GiB""#,
        ] {
            parse_error(&one_class(size));
            parse_error(&rpc_read_ahead(size));
            parse_error(&format!("rpc_send_batch_bytes = {size}"));
        }

        #[cfg(target_pointer_width = "32")]
        parse_error(&rpc_read_ahead(r#""4GiB""#));
    }

    #[test]
    fn page_sizes_are_named() {
        for (name, page_size) in [
            ("standard", PageSize::Standard),
            ("2MiB", PageSize::Huge2MiB),
            ("1GiB", PageSize::Huge1GiB),
        ] {
            let config = parse(&format!(
                r#"
                [staging]
                page_size = "{name}"
                [staging.buddy]
                length = "1GiB"
                [[global_segment]]
                length = "1GiB"
                page_size = "{name}"
                "#
            ))
            .nsclient_config()
            .unwrap();
            assert_eq!(config.staging_region().page_size(), page_size);
            let segment = config.segments().next().unwrap();
            assert_eq!(segment.region().page_size(), page_size);
        }
        parse_error("[staging]\npage_size = \"4KiB\"\n");
    }

    #[test]
    fn unknown_keys_are_rejected() {
        for text in [
            "bogus = 1",
            "[staging]\nbogus = 1",
            "[[global_segment]]\nlength = 64\nbogus = 1",
            "[orchestration]\nbogus = 1",
            "[listener]\nbogus = 1",
        ] {
            let message = parse_error(text);
            assert!(message.contains("bogus"), "{text:?}: {message}");
        }
    }

    #[test]
    fn errors_name_their_key() {
        let too_large_kib = (isize::MAX as u64 + 1) / KIB;
        for key in ["rpc_read_ahead_bytes", "rpc_send_batch_bytes"] {
            assert_eq!(invalid_key(&format!("{key} = 0")), key);
            assert_eq!(
                invalid_key(&format!(r#"{key} = "{too_large_kib}KiB""#)),
                key
            );
        }
        for key in ["rpc_send_batch_frames", "rpc_receive_batch_frames"] {
            assert_eq!(invalid_key(&format!("{key} = 0")), key);
        }
        let inverted_buffers = "[staging.buddy]\nmin_buffer = 8192\nmax_buffer = 4096\n";
        assert_eq!(invalid_key(inverted_buffers), "staging.buddy");
        let unaligned = "[[global_segment]]\nlength = \"2MiB\"\n\
                         [[global_segment]]\nlength = \"3MiB\"\npage_size = \"2MiB\"\n";
        assert_eq!(invalid_key(unaligned), "global_segment[1]");
        let inverted =
            "[[global_segment]]\nlength = \"2MiB\"\nmin_object = 512\nmax_object = 256\n";
        assert_eq!(invalid_key(inverted), "global_segment[0]");
        let too_small = "[[global_segment]]\nlength = \"2MiB\"\n\
                         min_object = \"4MiB\"\nmax_object = \"4MiB\"\n";
        assert_eq!(invalid_key(too_small), "global_segment[0]");
        let max_too_large = "[[global_segment]]\nlength = \"2MiB\"\n\
                             [[global_segment]]\nlength = \"2MiB\"\nmax_object = \"4MiB\"\n";
        assert_eq!(invalid_key(max_too_large), "global_segment[1]");
        let session_limit = "[orchestration]\nsession_admission_limit = 5000\n";
        assert_eq!(invalid_key(session_limit), "orchestration");
    }

    #[test]
    fn a_missing_required_key_is_named() {
        let message = parse_error("[[global_segment]]\nmin_object = 1");
        assert!(message.contains("missing field `length`"), "{message}");
    }

    /// The staging classes of a size-class configuration.
    fn staging_classes(config: &NsClientConfig) -> Vec<(u32, u64, u64, u64, u64)> {
        let SlotGeometry::SizeClasses(classes) = config.staging_layout() else {
            panic!("staging uses size classes");
        };
        classes
            .iter()
            .map(|(id, class)| {
                (
                    id.get(),
                    class.first_slot_index().get(),
                    class.slot_count(),
                    class.slot_capacity(),
                    class.offset_within_region(),
                )
            })
            .collect()
    }

    #[test]
    fn size_classes_lie_one_after_another() {
        let settings = parse(
            r#"
            allocator = "size_classes"

            [staging]
            page_size = "standard"

            [[staging.classes]]
            count = 8
            size = "4KiB"

            [[staging.classes]]
            count = 4
            size = "1MiB"
            "#,
        );
        let config = settings.nsclient_config().unwrap();
        assert_eq!(config.staging_region().length(), 8 * 4 * KIB + 4 * MIB);
        assert_eq!(
            staging_classes(&config),
            [(1, 0, 8, 4 * KIB, 0), (2, 8, 4, MIB, 32 * KIB)]
        );
    }

    #[test]
    fn size_class_errors_name_their_key() {
        let size_classes = "allocator = \"size_classes\"\n";
        let equal_sizes = "[[staging.classes]]\ncount = 1\nsize = 4096\n\
                           [[staging.classes]]\ncount = 2\nsize = 4096\n";
        assert_eq!(
            invalid_key(&format!("{size_classes}{equal_sizes}")),
            "staging.classes"
        );
        // Buddy keys and classes exclude each other.
        let text = format!("{size_classes}[staging.buddy]\nlength = 64\n");
        assert_eq!(invalid_key(&text), "staging.buddy");
        assert_eq!(invalid_key(equal_sizes), "staging.classes");
    }

    #[test]
    fn a_table_with_some_keys_keeps_the_defaults_of_the_rest() {
        let settings =
            parse("[staging]\npage_size = \"standard\"\n[[global_segment]]\nlength = \"2MiB\"\n");
        assert_built_in(&settings);
    }

    #[test]
    fn no_global_segment_leaves_staging_only() {
        let config = parse("global_segment = []").nsclient_config().unwrap();
        assert_eq!(config.segments().count(), 0);
        assert_eq!(config.total_memory_bytes(), MIB);
    }

    #[test]
    fn durations_take_seconds_milliseconds_or_microseconds() {
        let spin = |value: &str| {
            parse(&format!("[orchestration]\ntransfer_spin = {value}\n"))
                .orchestration
                .transfer_spin
        };
        for (value, duration) in [
            (r#""2s""#, Duration::from_secs(2)),
            (r#""15ms""#, Duration::from_millis(15)),
            (r#""250us""#, Duration::from_micros(250)),
            (r#""0us""#, Duration::ZERO),
            (
                r#""18446744073709551615ms""#,
                Duration::from_millis(u64::MAX),
            ),
        ] {
            assert_eq!(spin(value), duration, "{value}");
        }
        // A bare number was the old format; it names no unit.
        for value in [
            "10",
            r#""10""#,
            r#""1.5s""#,
            r#""10 s""#,
            r#""10m""#,
            r#""s""#,
            r#""18446744073709552s""#,
        ] {
            parse_error(&format!("[orchestration]\ntransfer_spin = {value}\n"));
        }
    }

    #[test]
    fn a_zero_handshake_deadline_is_rejected() {
        let message = parse_error("[listener]\nhandshake_deadline = \"0s\"\n");
        assert!(message.contains("handshake_deadline"), "{message}");
        assert!(message.contains("nonzero duration"), "{message}");
    }

    #[test]
    fn a_missing_file_names_its_path() {
        let error = Settings::load(Path::new("/nonexistent/nsclient.toml")).unwrap_err();
        assert!(matches!(error, SettingsError::Read { .. }), "{error:?}");
        assert!(
            error.to_string().contains("/nonexistent/nsclient.toml"),
            "{error}"
        );
    }
}
