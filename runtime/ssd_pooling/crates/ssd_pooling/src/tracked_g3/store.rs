// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! LRU bookkeeping decorator of the local store.
//!
//! Keys that were loaded or stored successfully are touched (most recently used); keys that
//! were removed are forgotten. Everything else is forwarded to [`LocalG3`].

use std::cell::RefCell;
use std::rc::Rc;

use super::key_locks::{KeyGuard, KeyLocks};
use crate::g3::local_g3::{BatchResult, LocalG3, LocalStorage, ReclamationBatch, Transfer};
use crate::g3::types::{DeviceId, DeviceIdentity, DeviceStats, Key, Removal, Status};
use crate::placement::keys::order_id;
use crate::placement::store_reclaimer::StoreReclaimer;

/// Shared recency tracker.
pub type SharedOrder = Rc<RefCell<Box<dyn StoreReclaimer>>>;

/// [`LocalG3`] plus recency tracking. Cheap to clone.
#[derive(Clone)]
pub struct TrackedLocalG3 {
    storage: Rc<LocalG3>,
    order: SharedOrder,
    locks: Rc<KeyLocks>,
}

impl TrackedLocalG3 {
    /// Decorate `storage`; `order` is updated after successful loads/stores/removals.
    pub fn new(storage: Rc<LocalG3>, order: SharedOrder) -> Self {
        Self {
            storage,
            order,
            locks: KeyLocks::new(),
        }
    }

    /// Lock `keys` until the guard drops (see `key_locks`). Every task that changes keys on the
    /// disks holds this from before its first disk operation until its announcement is done.
    pub(crate) async fn lock_keys(&self, keys: Vec<Key>) -> KeyGuard {
        self.locks.lock(keys).await
    }

    /// Lock those of `keys` that are free, without waiting; see [`KeyLocks::try_lock`].
    pub(crate) fn try_lock_keys(&self, keys: &[Key]) -> (KeyGuard, Vec<bool>) {
        self.locks.try_lock(keys)
    }

    /// The recency tracker.
    pub(crate) fn order(&self) -> &SharedOrder {
        &self.order
    }

    /// See [`LocalStorage::locate`].
    pub(crate) fn locate(&self, keys: &[Key]) -> Vec<Vec<DeviceId>> {
        self.storage.locate(keys)
    }

    /// See [`LocalStorage::stats`].
    pub(crate) fn stats(&self, ids: &[DeviceId]) -> Vec<DeviceStats> {
        self.storage.stats(ids)
    }

    /// See [`LocalStorage::identities`].
    pub(crate) fn identities(&self, ids: &[DeviceId]) -> Vec<DeviceIdentity> {
        self.storage.identities(ids)
    }

    /// Mark `keys` most recently used on the disk that holds them (reads served to peers go
    /// around this wrapper). Keys that are not stored are ignored.
    pub(crate) fn touch(&self, keys: &[Key]) {
        if !self.enabled() {
            return;
        }
        let located = self.storage.locate(keys);
        let mut order = self.order.borrow_mut();
        for (key, devices) in keys.iter().zip(located) {
            if let Some(&device) = devices.first() {
                order.touch(device, &order_id(key));
            }
        }
    }

    fn enabled(&self) -> bool {
        self.order.borrow().enabled()
    }

    fn touch_succeeded(&self, located: &[(DeviceId, Vec<u8>)], result: &BatchResult) {
        if result.status != Status::Success || result.items.len() != located.len() {
            return;
        }
        let mut order = self.order.borrow_mut();
        for ((device, id), s) in located.iter().zip(&result.items) {
            if *s == Status::Success {
                order.touch(*device, id);
            }
        }
    }

    fn locations(&self, transfers: &[Transfer]) -> Vec<(DeviceId, Vec<u8>)> {
        if !self.enabled() {
            return Vec::new();
        }
        transfers
            .iter()
            .map(|t| (t.device_id, order_id(&t.identity)))
            .collect()
    }

    /// Load, then touch the keys that succeeded.
    pub async fn load(&self, transfers: Vec<Transfer>) -> BatchResult {
        let located = self.locations(&transfers);
        let result = self.storage.load(transfers).await;
        self.touch_succeeded(&located, &result);
        result
    }

    /// Store, then touch the keys that succeeded.
    pub(crate) async fn store(&self, transfers: Vec<Transfer>) -> BatchResult {
        let located = self.locations(&transfers);
        let result = self.storage.store(transfers).await;
        self.touch_succeeded(&located, &result);
        result
    }

    /// Remove, then forget the keys that are gone. Callers hold the keys' locks.
    pub(crate) async fn remove(&self, removals: Vec<Removal>) -> BatchResult {
        let located = self.removal_locations(&removals);
        let result = self.storage.remove(removals).await;
        self.forget_removed(&located, &result);
        result
    }

    /// Start one logical eviction operation, retaining extents until its final checkpoint.
    pub(crate) fn begin_reclamation(&self, device_id: DeviceId) -> Option<ReclamationBatch> {
        self.storage.begin_reclamation(device_id)
    }

    /// Retry persistence of earlier finalized quarantine before selecting more victims.
    pub(crate) async fn relieve_pressure(&self, device_id: DeviceId) -> bool {
        self.storage.relieve_pressure(device_id).await
    }

    /// Whether current allocatable space can fit this one contiguous object.
    pub(crate) fn can_allocate(&self, device_id: DeviceId, bytes: u64) -> bool {
        self.storage.can_allocate(device_id, bytes)
    }

    fn removal_locations(&self, removals: &[Removal]) -> Vec<(DeviceId, Vec<u8>)> {
        if !self.enabled() {
            return Vec::new();
        }
        removals
            .iter()
            .map(|r| (r.device_id, order_id(&r.identity)))
            .collect()
    }

    fn forget_removed(&self, located: &[(DeviceId, Vec<u8>)], result: &BatchResult) {
        if result.status == Status::Success && result.items.len() == located.len() {
            let mut order = self.order.borrow_mut();
            for ((device, id), status) in located.iter().zip(&result.items) {
                if matches!(status, Status::Success | Status::NotFound) {
                    order.forget(*device, id);
                }
            }
        }
    }

    /// Hide one victim chunk within a logical operation and update recency immediately.
    pub(crate) async fn remove_in_reclamation(
        &self,
        batch: &ReclamationBatch,
        removals: Vec<Removal>,
    ) -> BatchResult {
        let located = self.removal_locations(&removals);
        let result = self.storage.remove_in_reclamation(batch, removals).await;
        self.forget_removed(&located, &result);
        result
    }
}
