// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Deletes keys from the local disks and announces the removal.
//!
//! The owner side of a delete: the key stops being served at once (the local index hides it),
//! the extent is released after the readers finished, and the removal is announced as
//! `REMOVED` to the metadata provider and the client callback, which drops only this agent's
//! disk from the key's location set. The call returns after the announcement.
//!
//! Only what was removed is announced: the metadata is assumed to agree with the disks.
//! Reconciling a stale entry (for example after a removal whose announcement failed) is not
//! done here.

use std::rc::Rc;

use crate::events::{KeyChange, KeyChangeObserver, KeyChanges};
use crate::g3::types::{Key, Removal, Status};
use crate::placement::keys::{g3_key, identity_of};
use crate::telemetry::{self, Context};
use crate::tracked_g3::TrackedLocalG3;
use crate::types::{KeyChangeKind, ObjectIdentity, QueryStatus};

/// `LocalDeleter` — deletes batches from the local disks. Agent thread only.
pub struct LocalDeleter {
    storage: Option<TrackedLocalG3>,
    observer: Option<Rc<dyn KeyChangeObserver>>,
}

impl LocalDeleter {
    /// Deleter over `storage` (without storage nothing is held, so every key is absent);
    /// removals are announced to `observer`.
    pub fn new(
        storage: Option<TrackedLocalG3>,
        observer: Option<Rc<dyn KeyChangeObserver>>,
    ) -> Self {
        Self { storage, observer }
    }

    /// Delete `identities`; one status per identity in order. `Success`: the key was held and is
    /// removed from every local disk and the removal is announced. `NotFound`: no local disk
    /// held it (also a repeated delete; nothing is announced). `Error`: a removal or the
    /// announcement failed; the key may be removed from some disks.
    ///
    /// The identities must be distinct: `batch_delete` rejects duplicates at admission, before
    /// any work is queued, and this call does not look for them. A batch with a duplicate that
    /// reaches it anyway (a faulty peer) is rejected by the local store as a whole, so every
    /// key that is held answers `Error` and nothing is removed.
    ///
    /// The keys stay locked until the announcement finished, so a store of the same key is
    /// reported before or after this delete, in the order the disk saw them.
    pub async fn delete(&self, identities: &[ObjectIdentity], trace: &Context) -> Vec<QueryStatus> {
        let Some(storage) = &self.storage else {
            return vec![QueryStatus::NotFound; identities.len()];
        };
        if identities.is_empty() {
            return Vec::new();
        }
        let keys: Vec<Key> = identities.iter().map(g3_key).collect();
        let _locks = storage.lock_keys(keys.clone()).await;
        let located = storage.locate(&keys);
        let mut removals: Vec<Removal> = Vec::new();
        let mut owners: Vec<usize> = Vec::new(); // Index into `keys` per removal.
        for (i, devices) in located.iter().enumerate() {
            for &device_id in devices {
                removals.push(Removal {
                    identity: keys[i].clone(),
                    device_id,
                });
                owners.push(i);
            }
        }
        let mut status = vec![QueryStatus::NotFound; keys.len()];
        if removals.is_empty() {
            return status;
        }
        let result = storage.remove(removals.clone()).await;
        let mut removed: Vec<usize> = Vec::new(); // Indices into `removals`.
        if result.status != Status::Success || result.items.len() != removals.len() {
            tracing::warn!("local delete rejected: {:?}", result.status);
            for &i in &owners {
                status[i] = QueryStatus::Error;
            }
        } else {
            for (n, s) in result.items.iter().enumerate() {
                let i = owners[n];
                match s {
                    Status::Success => {
                        removed.push(n);
                        if status[i] == QueryStatus::NotFound {
                            status[i] = QueryStatus::Success;
                        }
                    }
                    Status::NotFound => {} // Gone since it was located: nothing to announce.
                    other => {
                        tracing::warn!("local delete of a key failed: {other:?}");
                        status[i] = QueryStatus::Error;
                    }
                }
            }
        }
        if let Some(observer) = &self.observer {
            if !removed.is_empty() {
                let changes: Vec<KeyChange> = removed
                    .iter()
                    .map(|&n| KeyChange {
                        kind: KeyChangeKind::Removed,
                        identity: identity_of(&removals[n].identity),
                        device_id: removals[n].device_id,
                        repeated: false,
                    })
                    .collect();
                let mut span = telemetry::announce_span(trace, changes.len(), || 0);
                if let Err(e) = observer
                    .on_key_changes_traced(KeyChanges::from(changes), &span.context())
                    .await
                {
                    tracing::warn!("key removal handling failed: {e}");
                    span.set_error(&e.to_string());
                    for &n in &removed {
                        status[owners[n]] = QueryStatus::Error;
                    }
                }
            }
        }
        status
    }
}
