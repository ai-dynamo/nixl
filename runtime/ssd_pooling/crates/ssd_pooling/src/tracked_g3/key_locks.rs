// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-key locks of the local store.
//!
//! A change of the local disks (a store, a delete, an eviction) and the announcement of that
//! change to the metadata and the client callback must reach the observers in the order the
//! changes happened on the disk. A task therefore holds the lock of every key it changes from
//! before its first disk operation until its announcement finished. Two tasks on one key
//! are serialised; tasks on different keys do not wait for each other.
//!
//! Waiters take their keys in the `Key` order, so batches that overlap cannot deadlock;
//! eviction never waits: it skips keys that are locked ([`KeyLocks::try_lock`]).

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use tokio::sync::Notify;

use crate::g3::types::Key;

/// The set of locked keys of one agent. Agent thread only.
#[derive(Default)]
pub(crate) struct KeyLocks {
    held: RefCell<HashSet<Key>>,
    released: Notify,
}

/// Holds keys locked until dropped.
pub(crate) struct KeyGuard {
    locks: Rc<KeyLocks>,
    keys: Vec<Key>,
}

impl KeyGuard {
    /// The keys held.
    #[cfg(test)]
    pub(crate) fn keys(&self) -> &[Key] {
        &self.keys
    }
}

impl Drop for KeyGuard {
    fn drop(&mut self) {
        if self.keys.is_empty() {
            return;
        }
        let mut held = self.locks.held.borrow_mut();
        for k in &self.keys {
            held.remove(k);
        }
        drop(held);
        self.locks.released.notify_waiters();
    }
}

impl KeyLocks {
    /// A new, empty set of locks.
    pub(crate) fn new() -> Rc<Self> {
        Rc::new(Self::default())
    }

    /// Lock `keys` (duplicates count once), waiting for every key that is held. Dropping the
    /// future releases what it took so far.
    pub(crate) async fn lock(self: &Rc<Self>, mut keys: Vec<Key>) -> KeyGuard {
        keys.sort();
        keys.dedup();
        let mut guard = KeyGuard {
            locks: self.clone(),
            keys: Vec::with_capacity(keys.len()),
        };
        for key in keys {
            loop {
                let notified = self.released.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.held.borrow_mut().insert(key.clone()) {
                    guard.keys.push(key);
                    break;
                }
                notified.await;
            }
        }
        guard
    }

    /// Lock the keys of `keys` that are free, without waiting. Returns the guard and, for every
    /// input key in order, whether it was locked by this call.
    pub(crate) fn try_lock(self: &Rc<Self>, keys: &[Key]) -> (KeyGuard, Vec<bool>) {
        let mut guard = KeyGuard {
            locks: self.clone(),
            keys: Vec::new(),
        };
        let mut held = self.held.borrow_mut();
        let locked = keys
            .iter()
            .map(|k| {
                let free = held.insert(k.clone());
                if free {
                    guard.keys.push(k.clone());
                }
                free
            })
            .collect();
        drop(held);
        (guard, locked)
    }

    /// Whether `key` is locked.
    #[cfg(test)]
    pub(crate) fn is_locked(&self, key: &Key) -> bool {
        self.held.borrow().contains(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn k(s: &str) -> Key {
        Key::new("ns", s)
    }

    fn local<F: std::future::Future>(f: F) -> F::Output {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&rt, f)
    }

    #[test]
    fn a_held_key_blocks_the_next_taker_until_the_guard_drops() {
        local(async {
            let locks = KeyLocks::new();
            let first = locks.lock(vec![k("a"), k("b")]).await;
            assert_eq!(first.keys().len(), 2);
            let got = Rc::new(Cell::new(false));
            let (l, g) = (locks.clone(), got.clone());
            let waiter = tokio::task::spawn_local(async move {
                let _second = l.lock(vec![k("b"), k("c")]).await;
                g.set(true);
            });
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
            assert!(!got.get(), "b is held");
            assert!(!locks.is_locked(&k("c")), "c is taken only after b");
            drop(first);
            waiter.await.unwrap();
            assert!(got.get());
            assert!(!locks.is_locked(&k("b")));
        });
    }

    #[test]
    fn duplicates_count_once_and_other_keys_do_not_wait() {
        local(async {
            let locks = KeyLocks::new();
            let _a = locks.lock(vec![k("a"), k("a")]).await;
            let _b = locks.lock(vec![k("b")]).await;
            assert!(locks.is_locked(&k("a")) && locks.is_locked(&k("b")));
        });
    }

    #[test]
    fn try_lock_skips_held_keys_and_releases_only_its_own() {
        local(async {
            let locks = KeyLocks::new();
            let held = locks.lock(vec![k("b")]).await;
            let (guard, locked) = locks.try_lock(&[k("a"), k("b"), k("c")]);
            assert_eq!(locked, vec![true, false, true]);
            drop(guard);
            assert!(locks.is_locked(&k("b")));
            assert!(!locks.is_locked(&k("a")) && !locks.is_locked(&k("c")));
            drop(held);
            assert!(!locks.is_locked(&k("b")));
        });
    }

    #[test]
    fn a_dropped_waiter_releases_what_it_took() {
        local(async {
            let locks = KeyLocks::new();
            let held = locks.lock(vec![k("b")]).await;
            let l = locks.clone();
            let waiter = tokio::task::spawn_local(async move {
                let _g = l.lock(vec![k("a"), k("b")]).await;
            });
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
            assert!(locks.is_locked(&k("a")), "a taken while waiting for b");
            waiter.abort();
            let _ = waiter.await;
            assert!(!locks.is_locked(&k("a")));
            drop(held);
        });
    }
}
