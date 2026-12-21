// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Presence of keys on the local disks.

use crate::placement::keys::g3_key;
use crate::tracked_g3::TrackedLocalG3;
use crate::types::{ObjectIdentity, QueryStatus};

/// `Success` for every identity readable on a healthy local disk, else `NotFound`.
/// `locate` takes no lease, so this is a prediction.
pub fn exists_local(
    storage: Option<&TrackedLocalG3>,
    identities: &[ObjectIdentity],
) -> Vec<QueryStatus> {
    let mut statuses = vec![QueryStatus::NotFound; identities.len()];
    let Some(storage) = storage else {
        return statuses;
    };
    if identities.is_empty() {
        return statuses;
    }
    let keys: Vec<_> = identities.iter().map(g3_key).collect();
    for (s, devices) in statuses.iter_mut().zip(storage.locate(&keys)) {
        if !devices.is_empty() {
            *s = QueryStatus::Success;
        }
    }
    statuses
}
