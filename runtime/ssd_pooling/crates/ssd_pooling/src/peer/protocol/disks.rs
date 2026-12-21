// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! DISK_STATS: the owner reports the space accounting of its disks.

use crate::types::DiskCapacity;

/// Most disks one DISK_STATS_REPLY carries (the wire count is a `u16`; an agent has few).
pub const MAX_REPORT_DISKS: usize = 1024;

/// Longest disk uuid or generation text of a report, in bytes (a uuid has 36).
pub const MAX_DISK_TEXT: usize = 64;

/// How long the owner works on a DISK_STATS request, counted from its receipt. It bounds the
/// wait for the requester's metadata import; the answer itself is immediate. Equals the
/// default `ping_timeout`, the default timeout of `disk_capacity`.
pub const DISK_STATS_BUDGET: std::time::Duration = std::time::Duration::from_secs(2);

/// Answer of an owner to DISK_STATS: its disks at one moment. The agent name and
/// incarnation are those of the reply header.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiskReport {
    /// Wall clock of the owner (Unix ms) when it sampled the disks.
    pub sampled_at_ms: u64,
    /// One entry per configured disk.
    pub disks: Vec<DiskCapacity>,
}
