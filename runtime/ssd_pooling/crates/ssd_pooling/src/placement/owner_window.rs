// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-owner FIFO request windows.
//!
//! At most `limit` permits per owner are outstanding across all callers; further callers queue
//! FIFO and a released permit passes directly to the oldest waiter (nobody can overtake it).
//! Single-threaded (agent thread).
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use thiserror::Error;
use tokio::sync::Notify;

/// The windows were closed.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("owner windows closed")]
pub struct WindowClosed;

struct Waiter {
    granted: Cell<bool>,
    aborted: Cell<bool>,
    notify: Notify,
}

#[derive(Default)]
struct OwnerState {
    active: usize,
    waiters: VecDeque<Rc<Waiter>>,
}

struct Inner {
    closed: Cell<bool>,
    limit: usize,
    owners: RefCell<HashMap<Rc<str>, OwnerState>>,
}

/// The set of per-owner windows. Cheap to clone (shared handle).
#[derive(Clone)]
pub struct OwnerWindows {
    inner: Rc<Inner>,
}

/// RAII permit: dropping it frees (or hands over) the window slot.
pub struct Permit {
    inner: Option<Rc<Inner>>,
    owner: Rc<str>,
}

impl Permit {
    /// Release now (idempotent).
    fn release(&mut self) {
        let Some(inner) = self.inner.take() else {
            return;
        };
        let mut owners = inner.owners.borrow_mut();
        if let Some(state) = owners.get_mut(&*self.owner) {
            // The permit passes to the longest waiter: `active` stays, so nobody overtakes it.
            if let Some(w) = state.waiters.pop_front() {
                w.granted.set(true);
                w.notify.notify_one();
            } else {
                state.active -= 1;
            }
        }
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.release();
    }
}

struct AbandonGuard<'a> {
    inner: &'a Rc<Inner>,
    owner: Rc<str>,
    waiter: Rc<Waiter>,
    armed: bool,
}

impl Drop for AbandonGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if self.waiter.granted.get() {
            // Granted but never collected: pass it on at once.
            drop(Permit {
                inner: Some(self.inner.clone()),
                owner: self.owner.clone(),
            });
        } else if !self.waiter.aborted.get() {
            if let Some(state) = self.inner.owners.borrow_mut().get_mut(&*self.owner) {
                state.waiters.retain(|w| !Rc::ptr_eq(w, &self.waiter));
            }
        }
    }
}

impl OwnerWindows {
    /// Windows of `limit` permits per owner (`limit == 0` behaves as 1).
    pub fn new(limit: usize) -> Self {
        Self {
            inner: Rc::new(Inner {
                closed: Cell::new(false),
                limit: limit.max(1),
                owners: RefCell::new(HashMap::new()),
            }),
        }
    }

    /// Permits currently handed out for `owner` (including hand-offs in flight).
    #[cfg(test)]
    fn active(&self, owner: &str) -> usize {
        self.inner
            .owners
            .borrow()
            .get(owner)
            .map_or(0, |s| s.active)
    }

    /// Callers queued for `owner`.
    #[cfg(test)]
    fn waiting(&self, owner: &str) -> usize {
        self.inner
            .owners
            .borrow()
            .get(owner)
            .map_or(0, |s| s.waiters.len())
    }

    /// Take a permit for `owner`, waiting FIFO if the window is full. Dropping the future
    /// cancels the wait. Fails with [`WindowClosed`] after [`close`](Self::close).
    pub async fn acquire(&self, owner: &str) -> Result<Permit, WindowClosed> {
        if self.inner.closed.get() {
            return Err(WindowClosed);
        }
        let (key, waiter) = {
            let mut owners = self.inner.owners.borrow_mut();
            if !owners.contains_key(owner) {
                owners.insert(Rc::from(owner), OwnerState::default());
            }
            let key = owners.get_key_value(owner).map(|(k, _)| k.clone());
            let key = key.unwrap_or_else(|| Rc::from(owner));
            let state = owners.get_mut(owner).expect("just inserted");
            if state.active < self.inner.limit && state.waiters.is_empty() {
                state.active += 1;
                return Ok(Permit {
                    inner: Some(self.inner.clone()),
                    owner: key,
                });
            }
            let waiter = Rc::new(Waiter {
                granted: Cell::new(false),
                aborted: Cell::new(false),
                notify: Notify::new(),
            });
            state.waiters.push_back(waiter.clone());
            (key, waiter)
        };
        let mut guard = AbandonGuard {
            inner: &self.inner,
            owner: key.clone(),
            waiter: waiter.clone(),
            armed: true,
        };
        loop {
            if waiter.aborted.get() {
                guard.armed = false;
                return Err(WindowClosed);
            }
            if waiter.granted.get() {
                guard.armed = false;
                return Ok(Permit {
                    inner: Some(self.inner.clone()),
                    owner: key,
                });
            }
            waiter.notify.notified().await;
        }
    }

    /// Abort all waiters and refuse further acquisitions. Held permits stay valid.
    pub fn close(&self) {
        self.inner.closed.set(true);
        let mut owners = self.inner.owners.borrow_mut();
        for state in owners.values_mut() {
            for w in std::mem::take(&mut state.waiters) {
                w.aborted.set(true);
                w.notify.notify_one();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::task::LocalSet;

    fn run<F: std::future::Future<Output = ()>>(f: F) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        LocalSet::new().block_on(&rt, f);
    }

    async fn settle() {
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
    }

    type Log = Rc<RefCell<Vec<i32>>>;
    type Held = Rc<RefCell<Vec<Permit>>>;

    fn spawn_acquire(w: &OwnerWindows, owner: &'static str, id: i32, log: &Log, held: &Held) {
        let (w, log, held) = (w.clone(), log.clone(), held.clone());
        tokio::task::spawn_local(async move {
            match w.acquire(owner).await {
                Ok(p) => {
                    log.borrow_mut().push(id);
                    held.borrow_mut().push(p);
                }
                Err(_) => log.borrow_mut().push(-id),
            }
        });
    }

    #[test]
    fn limits_all_callers_of_one_owner_together() {
        run(async {
            let w = OwnerWindows::new(2);
            let (log, held): (Log, Held) = Default::default();
            for i in 1..=4 {
                spawn_acquire(&w, "a", i, &log, &held);
            }
            settle().await;
            assert_eq!(*log.borrow(), vec![1, 2]);
            assert_eq!(w.active("a"), 2);
            assert_eq!(w.waiting("a"), 2);
            held.borrow_mut().remove(0);
            settle().await;
            assert_eq!(*log.borrow(), vec![1, 2, 3]);
            held.borrow_mut().clear();
            settle().await;
            assert_eq!(*log.borrow(), vec![1, 2, 3, 4]);
            held.borrow_mut().clear();
            assert_eq!(w.active("a"), 0);
        });
    }

    #[test]
    fn owners_have_windows_of_their_own() {
        run(async {
            let w = OwnerWindows::new(1);
            let (log, held): (Log, Held) = Default::default();
            spawn_acquire(&w, "a", 1, &log, &held);
            spawn_acquire(&w, "b", 2, &log, &held);
            spawn_acquire(&w, "a", 3, &log, &held);
            settle().await;
            assert_eq!(*log.borrow(), vec![1, 2]);
        });
    }

    #[test]
    fn released_permit_goes_to_the_oldest_waiter_not_a_newcomer() {
        run(async {
            let w = OwnerWindows::new(1);
            let (log, held): (Log, Held) = Default::default();
            spawn_acquire(&w, "a", 1, &log, &held);
            spawn_acquire(&w, "a", 2, &log, &held);
            settle().await;
            let first = held.borrow_mut().remove(0);
            drop(first); // handed to waiter 2 while `active` stays 1
            assert_eq!(w.active("a"), 1);
            // A newcomer arriving before waiter 2 runs must queue.
            spawn_acquire(&w, "a", 3, &log, &held);
            settle().await;
            assert_eq!(*log.borrow(), vec![1, 2]);
            held.borrow_mut().clear();
            settle().await;
            assert_eq!(*log.borrow(), vec![1, 2, 3]);
        });
    }

    #[test]
    fn zero_limit_still_allows_one_request() {
        run(async {
            let w = OwnerWindows::new(0);
            let p = w.acquire("a").await.unwrap();
            assert_eq!(w.active("a"), 1);
            drop(p);
            assert!(w.acquire("a").await.is_ok());
        });
    }

    #[test]
    fn close_aborts_waiters_and_refuses_new_acquires() {
        run(async {
            let w = OwnerWindows::new(1);
            let (log, held): (Log, Held) = Default::default();
            spawn_acquire(&w, "a", 1, &log, &held);
            spawn_acquire(&w, "a", 2, &log, &held);
            spawn_acquire(&w, "a", 3, &log, &held);
            settle().await;
            w.close();
            settle().await;
            assert_eq!(*log.borrow(), vec![1, -2, -3]);
            assert_eq!(w.acquire("a").await.err(), Some(WindowClosed));
            held.borrow_mut().clear(); // releasing after close is fine
            assert_eq!(w.active("a"), 0);
        });
    }

    #[test]
    fn cancelled_waiter_leaves_the_queue() {
        run(async {
            let w = OwnerWindows::new(1);
            let p = w.acquire("a").await.unwrap();
            let w2 = w.clone();
            let h = tokio::task::spawn_local(async move {
                let _ = w2.acquire("a").await;
            });
            settle().await;
            assert_eq!(w.waiting("a"), 1);
            h.abort();
            let _ = h.await;
            assert_eq!(w.waiting("a"), 0);
            drop(p);
            assert_eq!(w.active("a"), 0);
        });
    }

    #[test]
    fn cancelled_after_grant_passes_the_permit_on() {
        run(async {
            let w = OwnerWindows::new(1);
            let p = w.acquire("a").await.unwrap();
            let w2 = w.clone();
            let h = tokio::task::spawn_local(async move {
                let _ = w2.acquire("a").await;
            });
            let (log, held): (Log, Held) = Default::default();
            settle().await;
            spawn_acquire(&w, "a", 9, &log, &held);
            settle().await;
            drop(p); // granted to the first waiter
            h.abort(); // ... which is cancelled before it runs
            let _ = h.await;
            settle().await;
            assert_eq!(*log.borrow(), vec![9]);
        });
    }
}
