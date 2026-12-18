// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Import cache of peer metadata: one import per peer and blob, re-imported when the announced
//! blob changes once the transfers using the old one finished; composite envelopes of peers are
//! decoded once per blob.

use std::borrow::Cow;
use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;

use tokio::sync::Notify;

use super::envelope;
use super::{RemoteTransfer, TransferError, UCX_BACKEND};
use crate::types::TransferMetadata;

/// A peer's composite envelope and the per-context metadata decoded from it.
pub(super) type PeerComposite = (Vec<u8>, Rc<Vec<TransferMetadata>>);

/// Imported metadata of one peer.
pub(super) struct PeerImport {
    /// NIXL agent name the blob announced.
    pub(super) agent: String,
    pub(super) blob: Vec<u8>,
    /// Forgotten while in use: the next `prepare` re-imports once the users ended.
    pub(super) stale: Cell<bool>,
    /// Transfers currently using this import.
    pub(super) active: Cell<usize>,
    /// Callers waiting to import a different blob over this one; new users of this blob
    /// yield to them.
    pub(super) refreshing: Cell<usize>,
    pub(super) idle: Notify,
}

/// Keeps a peer import in use; wakes re-importers when the last user is gone.
pub(super) struct Prepared {
    pub(super) imp: Rc<PeerImport>,
}

impl Drop for Prepared {
    fn drop(&mut self) {
        let n = self.imp.active.get() - 1;
        self.imp.active.set(n);
        if n == 0 {
            self.imp.idle.notify_waiters();
        }
    }
}

impl RemoteTransfer {
    async fn wait_until(
        wait: impl std::future::Future<Output = ()>,
        deadline: Option<Instant>,
    ) -> Option<()> {
        match deadline {
            Some(d) => tokio::time::timeout_at(tokio::time::Instant::from_std(d), wait)
                .await
                .ok(),
            None => {
                wait.await;
                Some(())
            }
        }
    }

    /// NIXL agent name announced by `md` (imports it if needed).
    ///
    /// `None` if the import was not possible or did not finish before `deadline`.
    pub(crate) async fn agent_of(
        &self,
        peer: &str,
        md: &TransferMetadata,
        deadline: Option<Instant>,
    ) -> Option<String> {
        if let Some(c) = &self.0.composite {
            if c.failed.get() || !Self::composite_consistent(c) {
                return None;
            }
            let md = self.metadata_for_child(peer, md, 0).ok()?;
            return c.children[0].agent_of_leaf(peer, &md, deadline).await;
        }
        let md = self.metadata_for_child(peer, md, 0).ok()?;
        self.agent_of_leaf(peer, &md, deadline).await
    }

    async fn agent_of_leaf(
        &self,
        peer: &str,
        md: &TransferMetadata,
        deadline: Option<Instant>,
    ) -> Option<String> {
        self.prepare(peer, md, deadline)
            .await
            .map(|p| p.imp.agent.clone())
    }

    /// The leaf part of [`Self::forget_peer`]: the import of a single context.
    pub(super) fn forget_leaf(&self, peer: &str) {
        let mut peers = self.0.peers.borrow_mut();
        let Some(imp) = peers.get(peer).cloned() else {
            return;
        };
        if imp.active.get() == 0 {
            peers.remove(peer);
            drop(peers);
            let _ = self.0.ep.agent().invalidate_remote_md(&imp.agent);
            imp.idle.notify_waiters();
        } else {
            imp.stale.set(true);
        }
    }

    /// The metadata to use with context `child` of this transport: the peer's context of
    /// that index if it announced a composite envelope, else the metadata itself.
    pub(super) fn metadata_for_child<'a>(
        &self,
        peer: &str,
        md: &'a TransferMetadata,
        child: usize,
    ) -> Result<Cow<'a, TransferMetadata>, TransferError> {
        if !envelope::is_composite(&md.blob) {
            return Ok(Cow::Borrowed(md));
        }
        let expected = self.0.composite.as_ref().map_or(0, |c| c.children.len());
        let mut cache = self.0.peer_composites.borrow_mut();
        let cached = match cache.get(peer) {
            Some((blob, decoded)) if *blob == md.blob => decoded.clone(),
            _ => {
                let decoded = Rc::new(
                    envelope::decode_composite_metadata(&md.blob, expected)
                        .map_err(|e| TransferError::Invalid(e.to_string()))?,
                );
                cache.insert(peer.to_owned(), (md.blob.clone(), decoded.clone()));
                decoded
            }
        };
        cached
            .get(child)
            .cloned()
            .map(Cow::Owned)
            .ok_or_else(|| TransferError::Invalid("invalid composite UCX child index".into()))
    }

    /// Make sure `md` is imported for `peer`. A different blob is imported after the
    /// transfers using the old one are done (waiting at most until `deadline`).
    pub(super) async fn prepare(
        &self,
        peer: &str,
        md: &TransferMetadata,
        deadline: Option<Instant>,
    ) -> Option<Prepared> {
        if md.backend != UCX_BACKEND || md.blob.is_empty() {
            return None;
        }
        loop {
            let cur = self.0.peers.borrow().get(peer).cloned();
            if let Some(imp) = cur {
                if imp.blob == md.blob && !imp.stale.get() {
                    if imp.refreshing.get() > 0 {
                        // A refresher waits for the current users: let it go first.
                        if imp.active.get() > 0 {
                            let wait = imp.idle.notified();
                            Self::wait_until(wait, deadline).await?;
                        } else {
                            tokio::task::yield_now().await;
                        }
                        continue;
                    }
                    imp.active.set(imp.active.get() + 1);
                    return Some(Prepared { imp });
                }
                if imp.active.get() > 0 {
                    imp.refreshing.set(imp.refreshing.get() + 1);
                    let wait = imp.idle.notified();
                    let r = Self::wait_until(wait, deadline).await;
                    imp.refreshing.set(imp.refreshing.get() - 1);
                    r?;
                    continue;
                }
                self.0.peers.borrow_mut().remove(peer);
                let _ = self.0.ep.agent().invalidate_remote_md(&imp.agent);
            }
            let agent = match self.0.ep.agent().load_remote_md(&md.blob) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(peer, error = ?e, "loading peer transfer metadata failed");
                    return None;
                }
            };
            let imp = Rc::new(PeerImport {
                agent,
                blob: md.blob.clone(),
                stale: Cell::new(false),
                active: Cell::new(1),
                refreshing: Cell::new(0),
                idle: Notify::new(),
            });
            self.0
                .peers
                .borrow_mut()
                .insert(peer.to_owned(), imp.clone());
            return Some(Prepared { imp });
        }
    }
}
