// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The owner lookup of the load and exists tasks: one span and one timer per call.

use crate::directory::RemoteKeyLookup;
use crate::error::Result;
use crate::telemetry::{self, Context, SsdPoolingMetrics};
use crate::types::{LocationHints, ObjectIdentity};

/// Ask `lookup` which agents hold `ids`: with the provider's non-stale read
/// ([`RemoteKeyLookup::find_remote_fresh`]) if `fresh`, else with [`RemoteKeyLookup::find_remote`].
/// A failure is recorded on the span and returned; the caller logs it (under its own tracing
/// target) and must treat the objects as unverified, not as absent.
pub(super) async fn lookup_owners(
    trace: &Context,
    metrics: &SsdPoolingMetrics,
    lookup: &dyn RemoteKeyLookup,
    ids: Vec<ObjectIdentity>,
    fresh: bool,
) -> Result<LocationHints> {
    let mut span = telemetry::metadata_lookup_span(trace, lookup.provider(), ids.len());
    let _timer = metrics.metadata_lookup(lookup.provider());
    let found = if fresh {
        lookup.find_remote_fresh(ids).await
    } else {
        lookup.find_remote(ids).await
    };
    match &found {
        Ok(owners) => span.set_int("found", owners.len() as i64),
        Err(e) => span.set_error(&e.to_string()),
    }
    found
}
