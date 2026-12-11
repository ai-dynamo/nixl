// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::{SystemTime, UNIX_EPOCH};

/// Temporary instance label: creation time, process ID, and a configured suffix
/// or hostname. Used for RPC queue affinity and distinct NIXL endpoint names.
/// TODO: Session rejoin will define persistent peer/session identity separately.
pub fn new_instance_id(suffix: Option<&str>) -> String {
    let timestamp = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(elapsed) => elapsed.as_nanos().to_string(),
        Err(error) => format!("-{}", error.duration().as_nanos()),
    };
    let suffix = suffix.map(str::to_owned).unwrap_or_else(|| {
        rustix::system::uname()
            .nodename()
            .to_string_lossy()
            .into_owned()
    });
    format!("{timestamp},{},{suffix}", std::process::id())
}
