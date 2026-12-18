// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Requester-side interfaces of remote loads / stores: the traits, the item / result / status
//! types and the "not available" stubs. The local task layer depends only on this file; the
//! engines ([`super::loader`], [`super::storer`]) implement the traits. The owner-side traits
//! live in [`crate::task::serve`].

use std::sync::Arc;

use futures_core::future::LocalBoxFuture;

use crate::telemetry::Context;
use crate::types::ObjectIdentity;

/// Final state of one remotely loaded or stored object. Loads produce `Success`, `NotFound`, `Error` and `Quarantined`; stores
/// produce `Success`, `Error`, `FragmentationFull` and `CapacityFull`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemoteStatus {
    /// Delivered / stored; `owner` names the peer.
    Success,
    /// Every consulted source confirmed absence.
    NotFound,
    /// Failure or unverified absence (unknown peer, timeout, owner error, ...).
    Error,
    /// A direct-receive request was sent without a reply: the owner may still write the
    /// caller buffer, which must stay reserved. Never retried.
    Quarantined,
    /// No sufficiently large contiguous extent.
    FragmentationFull,
    /// No eligible disk has sufficient free capacity.
    CapacityFull,
}

/// One object to fetch.
#[derive(Clone, Debug, Default)]
pub struct RemoteLoadItem {
    /// Namespace and key bytes.
    pub identity: ObjectIdentity,
    /// Caller buffer (registered with UCX when `direct_receive`); receives exactly `length` bytes.
    pub address: usize,
    /// Value length in bytes.
    pub length: u64,
    /// Owners to try in order (hints minus self, deduplicated).
    pub candidates: Vec<String>,
    /// Context of the object's `key.load` span (invalid: none); its span id travels with the
    /// object so the owner's per-key spans are its children.
    pub key_trace: Context,
}

/// Result of one [`RemoteLoadItem`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteLoadResult {
    /// Final status.
    pub status: RemoteStatus,
    /// The owner that delivered the value (`Success` only).
    pub owner: Option<Arc<str>>,
}

/// One object to store on `owner`.
#[derive(Clone, Debug, Default)]
pub struct RemoteStoreItem {
    /// Namespace and key bytes.
    pub identity: ObjectIdentity,
    /// Caller buffer registered with UCX holding the value.
    pub address: usize,
    /// Value length in bytes.
    pub length: u64,
    /// Destination agent.
    pub owner: String,
    /// Context of the object's `key.store` span (invalid: none); its span id travels with the
    /// object so the owner's per-key spans are its children.
    pub key_trace: Context,
}

/// Result of one [`RemoteStoreItem`]: `Success` (committed on `owner`), allocation failures, or `Error`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteStoreResult {
    /// Final status.
    pub status: RemoteStatus,
    /// The owner that stored the value (`Success` only).
    pub owner: Option<Arc<str>>,
}

/// Requester side of remote loads.
pub trait RemoteLoad {
    /// Fetch all `items` from their candidate owners; one result per item in order.
    fn load(
        &self,
        items: Vec<RemoteLoadItem>,
        trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteLoadResult>>;
}

/// Requester side of remote stores.
pub trait RemoteStore {
    /// Store all `items`; one result per item in order.
    fn store(
        &self,
        items: Vec<RemoteStoreItem>,
        trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteStoreResult>>;
}

/// Remote loads are not available: every item is `Error` (absence is not verified).
pub struct NoRemoteLoad;

impl RemoteLoad for NoRemoteLoad {
    fn load(
        &self,
        items: Vec<RemoteLoadItem>,
        _trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteLoadResult>> {
        Box::pin(async move {
            items
                .iter()
                .map(|_| RemoteLoadResult {
                    status: RemoteStatus::Error,
                    owner: None,
                })
                .collect()
        })
    }
}

/// Remote stores are not available: every item fails.
pub struct NoRemoteStore;

impl RemoteStore for NoRemoteStore {
    fn store(
        &self,
        items: Vec<RemoteStoreItem>,
        _trace: &Context,
    ) -> LocalBoxFuture<'_, Vec<RemoteStoreResult>> {
        Box::pin(async move {
            items
                .iter()
                .map(|_| RemoteStoreResult {
                    status: RemoteStatus::Error,
                    owner: None,
                })
                .collect()
        })
    }
}
