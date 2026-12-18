// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Directory of peers and their transfer metadata.
//!
//! Fed by discovery or the application; the latest announcement is the truth. The pool makes
//! no connections: [`super::control::Control`] learns of changes through the change hook and
//! reports peer states through the state hook. Agent-thread only (`Rc`/`RefCell`).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::transport::TransferDirectory;
use crate::types::{PeerEndpoint, PeerInfo, TransferMetadata};

/// Maximum number of peers.
pub(super) const MAX_PEERS: usize = 128;
/// Maximum owner name length in bytes.
pub(super) const MAX_OWNER_BYTES: usize = 1024;

/// Pool failures.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PoolError {
    /// An otherwise valid owner is already registered.
    #[error("peer already exists")]
    AlreadyExists,
    /// Invalid input (-> `ValueError`).
    #[error("{0}")]
    Invalid(&'static str),
    /// The pool is full.
    #[error("peer capacity exhausted")]
    Capacity,
    /// The agent is closed.
    #[error("Agent is closed")]
    Closed,
}

impl From<PoolError> for crate::Error {
    fn from(e: PoolError) -> Self {
        match e {
            PoolError::AlreadyExists | PoolError::Invalid(_) => {
                crate::Error::InvalidArgument(e.to_string())
            }
            PoolError::Capacity | PoolError::Closed => crate::Error::Runtime(e.to_string()),
        }
    }
}

type ChangeHook = Rc<dyn Fn(&str, bool)>;
type StateHook = Rc<dyn Fn(&str) -> String>;

/// The peer directory.
pub struct PeerPool {
    my_name: String,
    peers: RefCell<BTreeMap<String, PeerEndpoint>>,
    closing: Cell<bool>,
    on_change: RefCell<Option<ChangeHook>>,
    state_of: RefCell<Option<StateHook>>,
}

impl PeerPool {
    /// New pool for the agent called `my_name` (which cannot be its own peer).
    pub fn new(my_name: impl Into<String>) -> Rc<Self> {
        Rc::new(Self {
            my_name: my_name.into(),
            peers: RefCell::new(BTreeMap::new()),
            closing: Cell::new(false),
            on_change: RefCell::new(None),
            state_of: RefCell::new(None),
        })
    }

    /// Hook called after a peer was added or updated (`removed == false`) or removed.
    pub(super) fn set_on_change(&self, h: Option<ChangeHook>) {
        *self.on_change.borrow_mut() = h;
    }

    /// Hook giving the connection state shown by [`Self::get_peers`].
    pub(super) fn set_state_of(&self, h: Option<StateHook>) {
        *self.state_of.borrow_mut() = h;
    }

    fn validate_owner(&self, owner: &str) -> Result<(), PoolError> {
        if owner.is_empty() || owner.len() > MAX_OWNER_BYTES || owner == self.my_name {
            return Err(PoolError::Invalid(
                "owner must be nonempty, at most 1024 bytes, and not self",
            ));
        }
        Ok(())
    }

    fn add(&self, owner: &str, endpoint: PeerEndpoint, update: bool) -> Result<(), PoolError> {
        if self.closing.get() {
            return Err(PoolError::Closed);
        }
        self.validate_owner(owner)?;
        if endpoint.transfer.backend.is_empty() {
            return Err(PoolError::Invalid(
                "peer transfer metadata requires a backend",
            ));
        }
        {
            let mut peers = self.peers.borrow_mut();
            let found = peers.contains_key(owner);
            if update && !found {
                return Err(PoolError::Invalid("cannot update an unknown peer"));
            }
            if !update && found {
                return Err(PoolError::AlreadyExists);
            }
            if !update && peers.len() >= MAX_PEERS {
                return Err(PoolError::Capacity);
            }
            peers.insert(owner.to_owned(), endpoint);
        }
        self.notify(owner, false);
        Ok(())
    }

    fn notify(&self, owner: &str, removed: bool) {
        let hook = self.on_change.borrow().clone();
        if let Some(h) = hook {
            h(owner, removed);
        }
    }

    /// Add an owner; duplicates fail with [`PoolError::AlreadyExists`].
    pub fn add_peer(&self, owner: &str, endpoint: PeerEndpoint) -> Result<(), PoolError> {
        self.add(owner, endpoint, false)
    }

    /// Replace an owner's endpoint; unknown owners are rejected.
    pub fn update_peer(&self, owner: &str, endpoint: PeerEndpoint) -> Result<(), PoolError> {
        self.add(owner, endpoint, true)
    }

    /// Remove an owner; an unknown owner is harmless.
    pub fn remove_peer(&self, owner: &str) -> Result<(), PoolError> {
        if self.closing.get() {
            return Err(PoolError::Closed);
        }
        self.validate_owner(owner)?;
        let removed = self.peers.borrow_mut().remove(owner).is_some();
        if removed {
            self.notify(owner, true);
        }
        Ok(())
    }

    /// Endpoints with their control state (`connecting` without a state hook).
    pub fn get_peers(&self) -> Result<BTreeMap<String, PeerInfo>, PoolError> {
        if self.closing.get() {
            return Err(PoolError::Closed);
        }
        let hook = self.state_of.borrow().clone();
        Ok(self
            .peers
            .borrow()
            .iter()
            .map(|(k, v)| {
                let state = hook
                    .as_ref()
                    .map_or_else(|| "connecting".to_owned(), |h| h(k));
                (
                    k.clone(),
                    PeerInfo {
                        endpoint: v.clone(),
                        state,
                    },
                )
            })
            .collect())
    }

    /// Names of all peers, sorted.
    pub(super) fn names(&self) -> Vec<String> {
        self.peers.borrow().keys().cloned().collect()
    }

    /// Forget everything; later changes fail.
    pub(crate) fn close(&self) {
        self.closing.set(true);
        self.peers.borrow_mut().clear();
        *self.on_change.borrow_mut() = None;
        *self.state_of.borrow_mut() = None;
    }
}

impl TransferDirectory for PeerPool {
    fn peer_metadata(&self, peer: &str) -> Option<TransferMetadata> {
        if self.closing.get() {
            return None;
        }
        self.peers.borrow().get(peer).map(|e| e.transfer.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(blob: &[u8]) -> PeerEndpoint {
        PeerEndpoint {
            transfer: TransferMetadata {
                backend: "UCX".into(),
                blob: blob.to_vec(),
            },
        }
    }

    #[test]
    fn add_update_remove_and_hooks() {
        let pool = PeerPool::new("me");
        let log = Rc::new(RefCell::new(Vec::new()));
        let l2 = log.clone();
        pool.set_on_change(Some(Rc::new(move |p, r| {
            l2.borrow_mut().push((p.to_owned(), r))
        })));
        pool.set_state_of(Some(Rc::new(|p| format!("st-{p}"))));
        pool.add_peer("a", ep(b"1")).unwrap();
        assert_eq!(pool.add_peer("a", ep(b"1")), Err(PoolError::AlreadyExists));
        pool.update_peer("a", ep(b"2")).unwrap();
        assert_eq!(pool.peer_metadata("a").unwrap().blob, b"2");
        assert!(pool.update_peer("b", ep(b"1")).is_err());
        let peers = pool.get_peers().unwrap();
        assert_eq!(peers["a"].state, "st-a");
        pool.remove_peer("a").unwrap();
        pool.remove_peer("a").unwrap(); // harmless
        assert!(pool.peer_metadata("a").is_none());
        assert_eq!(
            *log.borrow(),
            vec![
                ("a".to_owned(), false),
                ("a".to_owned(), false),
                ("a".to_owned(), true)
            ]
        );
    }

    #[test]
    fn validation_and_limits() {
        let pool = PeerPool::new("me");
        assert!(matches!(
            pool.add_peer("me", ep(b"1")),
            Err(PoolError::Invalid(_))
        ));
        assert!(matches!(
            pool.add_peer("", ep(b"1")),
            Err(PoolError::Invalid(_))
        ));
        assert!(matches!(
            pool.add_peer(&"x".repeat(1025), ep(b"1")),
            Err(PoolError::Invalid(_))
        ));
        assert!(matches!(
            pool.add_peer("a", PeerEndpoint::default()),
            Err(PoolError::Invalid(_))
        ));
        for i in 0..MAX_PEERS {
            pool.add_peer(&format!("p{i}"), ep(b"1")).unwrap();
        }
        assert_eq!(pool.add_peer("over", ep(b"1")), Err(PoolError::Capacity));
        pool.update_peer("p0", ep(b"2")).unwrap(); // update at capacity is fine
        pool.close();
        assert_eq!(pool.get_peers().unwrap_err(), PoolError::Closed);
        assert!(pool.peer_metadata("p0").is_none());
    }
}
