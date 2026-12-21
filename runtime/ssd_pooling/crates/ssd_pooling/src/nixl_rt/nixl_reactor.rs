// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The single reactor of an agent thread: polls the transfers and notifications of all NIXL agents.
//!
//! The reactor is driven by the agent thread's root loop ([`super::AgentRuntime`]): each
//! `NixlReactor::turn` checks the in-flight transfers of every NIXL agent (respecting its poll
//! interval) and delivers incoming notifications. Spinning versus parking is decided by the
//! root loop from `NixlReactor::is_busy`.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use nixl_sys::Agent;
use tokio::sync::Notify;

use super::busy::{BusyCounter, BusyGuard};
use super::nixl_async_agent::{NixlAsyncAgent, NixlAsyncAgentConfig, NixlAsyncAgentInner};

struct NixlReactorInner {
    busy: BusyCounter,
    wake: Notify,
    closed: Cell<bool>,
    turn_start: Cell<Instant>,
    nixl_agents: RefCell<Vec<Rc<NixlAsyncAgentInner>>>,
}

/// Cloneable `!Send` handle to the reactor of the current agent thread.
#[derive(Clone)]
pub(crate) struct NixlReactor(Rc<NixlReactorInner>);

impl NixlReactor {
    pub(crate) fn new(busy: BusyCounter) -> Self {
        Self(Rc::new(NixlReactorInner {
            busy,
            wake: Notify::new(),
            closed: Cell::new(false),
            turn_start: Cell::new(Instant::now()),
            nixl_agents: RefCell::new(Vec::new()),
        }))
    }

    /// The outstanding-work counter.
    pub(crate) fn busy(&self) -> &BusyCounter {
        &self.0.busy
    }

    /// Take a busy unit and make sure a parked reactor starts spinning.
    pub(crate) fn busy_guard(&self) -> BusyGuard {
        let g = self.0.busy.guard();
        self.wake();
        g
    }

    /// Wake a parked reactor loop (stores a permit if it is not parked).
    pub(crate) fn wake(&self) {
        self.0.wake.notify_one();
    }

    pub(crate) async fn woken(&self) {
        self.0.wake.notified().await;
    }

    /// True once the reactor was shut down.
    pub(crate) fn is_closed(&self) -> bool {
        self.0.closed.get()
    }

    /// Register a NIXL agent; the reactor polls it until the returned handle (and all
    /// clones) are dropped and outstanding transfers and keepalives are gone.
    pub(crate) fn add_nixl_agent(
        &self,
        agent: Agent,
        cfg: NixlAsyncAgentConfig,
        error_grace: std::time::Duration,
    ) -> NixlAsyncAgent {
        let inner = NixlAsyncAgentInner::new(agent, self.clone(), cfg, error_grace);
        self.0.nixl_agents.borrow_mut().push(inner.clone());
        NixlAsyncAgent(inner)
    }

    /// Drop the NIXL agents nobody references any more now instead of at the next turn, so
    /// their NIXL agents (UCX workers, progress threads) are gone on return.
    pub(crate) fn reap(&self) {
        self.0
            .nixl_agents
            .borrow_mut()
            .retain(|e| Rc::strong_count(e) > 1 || e.has_work());
    }

    /// True while a transfer is in flight on any NIXL agent or the busy counter is positive.
    pub(crate) fn is_busy(&self) -> bool {
        self.0.busy.busy() || self.0.nixl_agents.borrow().iter().any(|e| e.has_pending())
    }

    /// Earliest expiry for a failed transfer retained while the reactor is idle.
    pub(crate) fn next_deadline(&self) -> Option<Instant> {
        self.0
            .nixl_agents
            .borrow()
            .iter()
            .filter_map(|agent| agent.next_expiry())
            .min()
    }

    /// True if some NIXL agent needs periodic notification polling while idle.
    pub(crate) fn needs_idle_poll(&self) -> bool {
        self.0
            .nixl_agents
            .borrow()
            .iter()
            .any(|e| e.notifs_enabled())
    }

    /// Poll every NIXL agent once; returns the number of completed transfers and delivered
    /// notifications.
    pub(crate) fn turn(&self, now: Instant) -> usize {
        let mut activity = 0;
        let mut i = 0;
        loop {
            let ep = {
                let mut eps = self.0.nixl_agents.borrow_mut();
                // Drop NIXL agents nobody references any more (only the reactor's own Rc).
                while i < eps.len() && Rc::strong_count(&eps[i]) == 1 && !eps[i].has_work() {
                    eps.swap_remove(i);
                }
                match eps.get(i) {
                    Some(e) => e.clone(),
                    None => break,
                }
            };
            activity += ep.poll_pending(now);
            activity += ep.poll_notifs();
            i += 1;
        }
        // Tasks run after this point: their budget starts now, not before the polling above.
        self.0.turn_start.set(Instant::now());
        activity
    }

    /// Time since the current reactor turn began. A task that is about to start blocking
    /// work (a native post can take milliseconds inline) uses it to yield first when the
    /// turn already ran long, so the root loop can admit new commands and poll in between
    pub(crate) fn turn_age(&self) -> std::time::Duration {
        self.0.turn_start.get().elapsed()
    }

    /// Stop the reactor: fail pending transfers, drop handlers and NIXL agents.
    pub(crate) fn close(&self) {
        self.0.closed.set(true);
        let eps = std::mem::take(&mut *self.0.nixl_agents.borrow_mut());
        for e in eps {
            e.close();
        }
    }
}
