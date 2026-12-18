// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Remote-store target selection.
use crate::types::PlacementPolicy;
use std::cell::Cell;
use std::rc::Rc;

/// Source of the currently connected peers.
pub(crate) trait ConnectedPeers {
    /// Names of peers in the READY state.
    fn connected_peers(&self) -> Vec<String>;
}

/// Chooses the owner of a store: `None` means store locally.
pub trait NodeSelector {
    /// `hints`: first hint wins unless it is this node; otherwise the policy decides.
    fn select(&self, hints: &[String]) -> Option<String>;
}

fn hinted(hints: &[String], me: &str) -> Option<String> {
    match hints.first() {
        Some(first) if first != me => Some(first.clone()),
        _ => None,
    }
}

/// Everything is stored locally unless a hint names another node.
// test support
#[doc(hidden)]
pub struct LocalNodeSelector {
    me: String,
}

impl LocalNodeSelector {
    /// Selector for the node named `me`.
    pub fn new(me: impl Into<String>) -> Self {
        Self { me: me.into() }
    }
}

impl NodeSelector for LocalNodeSelector {
    fn select(&self, hints: &[String]) -> Option<String> {
        hinted(hints, &self.me)
    }
}

/// Round robin over the sorted connected peers plus this node, starting at `seed`.
struct RoundRobinNodeSelector {
    me: String,
    peers: Rc<dyn ConnectedPeers>,
    next: Cell<u64>,
}

impl RoundRobinNodeSelector {
    /// Selector for `me` over `peers`; `seed` positions the first pick (use [`random_seed`]).
    fn new(me: impl Into<String>, peers: Rc<dyn ConnectedPeers>, seed: u64) -> Self {
        Self {
            me: me.into(),
            peers,
            next: Cell::new(seed),
        }
    }
}

impl NodeSelector for RoundRobinNodeSelector {
    fn select(&self, hints: &[String]) -> Option<String> {
        if !hints.is_empty() {
            return hinted(hints, &self.me);
        }
        let mut nodes = self.peers.connected_peers();
        nodes.push(self.me.clone());
        nodes.sort();
        let n = self.next.get();
        self.next.set(n.wrapping_add(1));
        let node = nodes.swap_remove((n % nodes.len() as u64) as usize);
        (node != self.me).then_some(node)
    }
}

/// A random seed, from the std hasher's per-process randomness.
pub(crate) fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish()
}

/// Build the selector for `policy`.
pub(crate) fn make_node_selector(
    policy: PlacementPolicy,
    me: impl Into<String>,
    peers: Rc<dyn ConnectedPeers>,
    seed: u64,
) -> Box<dyn NodeSelector> {
    match policy {
        PlacementPolicy::AlwaysLocal => Box::new(LocalNodeSelector::new(me)),
        PlacementPolicy::Auto | PlacementPolicy::Rr => {
            Box::new(RoundRobinNodeSelector::new(me, peers, seed))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct Peers(RefCell<Vec<String>>);
    impl ConnectedPeers for Peers {
        fn connected_peers(&self) -> Vec<String> {
            self.0.borrow().clone()
        }
    }

    fn peers(names: &[&str]) -> Rc<Peers> {
        Rc::new(Peers(RefCell::new(
            names.iter().map(|s| s.to_string()).collect(),
        )))
    }

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn first_hint_wins_unless_it_is_this_node() {
        let l = LocalNodeSelector::new("me");
        assert_eq!(l.select(&v(&["other", "x"])), Some("other".into()));
        assert_eq!(l.select(&v(&["me", "other"])), None);
        assert_eq!(l.select(&[]), None);
        let r = RoundRobinNodeSelector::new("me", peers(&["a"]), 0);
        assert_eq!(r.select(&v(&["b"])), Some("b".into()));
        assert_eq!(r.select(&v(&["me"])), None); // hinted to self: no round robin
    }

    #[test]
    fn round_robin_over_sorted_peers_and_self() {
        let p = peers(&["c", "a"]);
        let r = RoundRobinNodeSelector::new("b", p.clone(), 0);
        // sorted: a, b(me), c
        assert_eq!(r.select(&[]), Some("a".into()));
        assert_eq!(r.select(&[]), None);
        assert_eq!(r.select(&[]), Some("c".into()));
        assert_eq!(r.select(&[]), Some("a".into()));
        // Seed offsets the start; peers changing is picked up.
        let r = RoundRobinNodeSelector::new("b", p.clone(), 5);
        assert_eq!(r.select(&[]), Some("c".into())); // 5 % 3 == 2
        p.0.borrow_mut().clear();
        assert_eq!(r.select(&[]), None); // only me
    }

    #[test]
    fn seed_wraps_without_overflow() {
        let r = RoundRobinNodeSelector::new("a", peers(&["b"]), u64::MAX);
        assert!(r.select(&[]).is_some() || r.select(&[]).is_none());
    }

    #[test]
    fn factory_follows_policy() {
        let p = peers(&["a"]);
        let local = make_node_selector(PlacementPolicy::AlwaysLocal, "me", p.clone(), 0);
        for _ in 0..4 {
            assert_eq!(local.select(&[]), None);
        }
        for policy in [PlacementPolicy::Auto, PlacementPolicy::Rr] {
            let s = make_node_selector(policy, "me", p.clone(), 0);
            let picks: Vec<_> = (0..4).map(|_| s.select(&[])).collect();
            assert_eq!(picks, vec![Some("a".into()), None, Some("a".into()), None]);
        }
        let _ = random_seed();
    }
}
