// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Key-change types and the key-change observer trait.

use std::sync::Arc;

use futures_core::future::LocalBoxFuture;

use crate::error::Result;
use crate::telemetry::Context;
use crate::types::{DeviceId, KeyChangeKind, ObjectIdentity};

/// One change of the keys readable on a local device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyChange {
    /// Stored or removed.
    pub kind: KeyChangeKind,
    /// `(namespace, key)`.
    pub identity: ObjectIdentity,
    /// Device holding the key.
    pub device_id: DeviceId,
    /// The key was readable on this device already (repeated store, or startup replay).
    /// Publishers (etcd) repeat the idempotent publication, observers of changes ignore it.
    pub repeated: bool,
}

/// Shared immutable batch of key changes.
pub type KeyChanges = Arc<[KeyChange]>;

/// Reacts to key changes of the local disks.
pub trait KeyChangeObserver {
    /// React to the changes and resolve once they are processed.
    ///
    /// An error means the change is not confirmed (an etcd key may be published nevertheless);
    /// the caller can repeat the call. Precondition: every change names a registered device
    /// whose disk is still in use.
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, Result<()>>;

    /// [`Self::on_key_changes`] below the span `trace` (the `key.announce` span of the
    /// report); observers that do not trace ignore it.
    fn on_key_changes_traced(
        &self,
        changes: KeyChanges,
        _trace: &Context,
    ) -> LocalBoxFuture<'_, Result<()>> {
        self.on_key_changes(changes)
    }
}
