// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Disk capacity of an agent and of its peers (`SsdPoolingAgent::disk_capacity`).
//!
//! All byte values are multiples of the disk's `unit_bytes` (the extent size of its
//! allocator) and describe the data area only: the header and the record table of the disk
//! file are not counted.

use std::time::{SystemTime, UNIX_EPOCH};

use super::DeviceId;

/// The wall clock as Unix milliseconds (0 if the clock is before the epoch).
pub(crate) fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The wall clock as Unix seconds (0 if the clock is before the epoch).
pub(crate) fn unix_secs_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// Whether a disk is usable. Clients must check it before reading the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskStatus {
    /// The disk is healthy; the numbers are valid.
    Ok,
    /// The disk was marked failed after an I/O error. Its identity (device id, uuid,
    /// generation) is reported, but capacity, used, reserved, free and live records are 0:
    /// `free_bytes == 0` on a failed disk means *unusable*, not *full*.
    Failed,
}

impl DiskStatus {
    /// Name used by the Python API: `"ok"` or `"failed"`.
    pub fn text(self) -> &'static str {
        match self {
            DiskStatus::Ok => "ok",
            DiskStatus::Failed => "failed",
        }
    }

    /// Wire code.
    pub(crate) fn code(self) -> u8 {
        match self {
            DiskStatus::Ok => 0,
            DiskStatus::Failed => 1,
        }
    }

    /// Decode a wire code.
    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(DiskStatus::Ok),
            1 => Some(DiskStatus::Failed),
            _ => None,
        }
    }
}

/// Space accounting of one disk, as the owner's extent allocator sees it.
///
/// For an `Ok` disk `used_bytes + reserved_bytes + free_bytes == capacity_bytes`. A `Failed`
/// disk reports all numbers as 0 (check `status` first). The allocator is first-fit
/// and a value needs one contiguous run, so `free_bytes` does not guarantee that a given
/// value fits. The numbers are advisory: stores and removals change them at any time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskCapacity {
    /// Device id of the disk in the owner's configuration (local to that agent).
    pub device_id: DeviceId,
    /// Persistent disk identity (stable across restarts); also set on a failed disk.
    pub disk_uuid: String,
    /// Generation of the disk identity.
    pub generation: String,
    /// `Ok`, or `Failed` (the numbers below are then 0 and mean unusable, not full).
    pub status: DiskStatus,
    /// Extent size: the granularity of every byte value below.
    pub unit_bytes: u64,
    /// Size of the data area (`data_units * unit_bytes`).
    pub capacity_bytes: u64,
    /// Committed extents. A value occupies whole extents, so this can exceed the sum of the
    /// logical value sizes.
    pub used_bytes: u64,
    /// Extents held by in-flight stores; they become used or return to free.
    pub reserved_bytes: u64,
    /// Space that can be allocated now (not necessarily as one run).
    pub free_bytes: u64,
    /// Bytes of removed values that are not yet reusable. Always 0 today: a removal frees
    /// its extents at once.
    pub pending_reclaim_bytes: u64,
    /// Number of readable records.
    pub live_records: u64,
}

/// The disks of one agent at one moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerDisks {
    /// Agent name.
    pub agent: String,
    /// Incarnation (one running process) of the agent that answered.
    pub incarnation: String,
    /// Wall clock of the owner (Unix ms) when it sampled the disks. For display only: it
    /// is not comparable with this host's clock.
    pub sampled_at_ms: u64,
    /// Wall clock of this host (Unix ms) when the answer arrived.
    pub received_at_ms: u64,
    /// Time between the arrival of the answer and the return of the call, measured on this
    /// host's monotonic clock (0 for the local agent).
    pub age_ms: u64,
    /// One entry per configured disk, in the owner's configuration order.
    pub disks: Vec<DiskCapacity>,
}

/// Result for one agent of `SsdPoolingAgent::disk_capacity`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskCapacityEntry {
    /// The agent answered.
    Disks(PeerDisks),
    /// The agent did not answer; its capacity is unknown (not free).
    Unreachable {
        /// Why: peer state or the failed request.
        reason: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_codes_round_trip() {
        for s in [DiskStatus::Ok, DiskStatus::Failed] {
            assert_eq!(DiskStatus::from_code(s.code()), Some(s));
        }
        assert_eq!(DiskStatus::from_code(2), None);
        assert_eq!(DiskStatus::Failed.text(), "failed");
    }
}
