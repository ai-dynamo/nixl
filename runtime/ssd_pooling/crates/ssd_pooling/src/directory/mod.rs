// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Peer directory and remote key lookup contracts.

use futures_core::future::LocalBoxFuture;
use thiserror::Error as ThisError;

use crate::error::Result;
use crate::types::{LocationHints, ObjectIdentity, PeerEndpoint};

/// Failure of a [`PeerDirectory`] call.
#[derive(Debug, ThisError)]
pub enum PeerDirectoryError {
    /// `add_peer` of an existing owner.
    #[error("peer already exists: {0}")]
    AlreadyExists(String),
    /// Invalid or unknown peer.
    #[error("{0}")]
    Invalid(String),
}

/// What the membership watchers drive.
pub trait PeerDirectory {
    /// Add an owner; duplicates fail with [`PeerDirectoryError::AlreadyExists`].
    fn add_peer(
        &self,
        owner: &str,
        endpoint: PeerEndpoint,
    ) -> std::result::Result<(), PeerDirectoryError>;
    /// Replace an owner's endpoint.
    fn update_peer(
        &self,
        owner: &str,
        endpoint: PeerEndpoint,
    ) -> std::result::Result<(), PeerDirectoryError>;
    /// Remove an owner; unknown owners are harmless.
    fn remove_peer(&self, owner: &str);
}

/// Finds which owners hold keys.
pub trait RemoteKeyLookup {
    /// Resolve location hints (owner names) per identity; unknown keys are absent.
    fn find_remote(&self, ids: Vec<ObjectIdentity>) -> LocalBoxFuture<'_, Result<LocationHints>>;
    /// Like [`Self::find_remote`], but the answer must not be older than the last announcement
    /// that completed before the call. Only for requests that cannot tolerate a missed owner
    /// (delete); GETs keep the fast, possibly stale [`Self::find_remote`]. The default is
    /// `find_remote`, for providers whose reads are never stale (TCPStore, the callback).
    fn find_remote_fresh(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalBoxFuture<'_, Result<LocationHints>> {
        self.find_remote(ids)
    }
    /// Provider name for traces: `"etcd"`, `"tcpstore"` or `"callback"`.
    fn provider(&self) -> &str;
}
