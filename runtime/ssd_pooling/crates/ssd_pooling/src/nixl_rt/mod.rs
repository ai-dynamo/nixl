// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Async (tokio) runtime bridge to NIXL agents.
//!
//! # Model
//!
//! An [`AgentThread`] owns ONE OS thread running a tokio `current_thread` runtime with a
//! `LocalSet`. All agent state
//! lives there and may use `Rc`/`RefCell`. On that thread an [`AgentRuntime`] gives access to
//! `spawn_local`, the single reactor and NIXL agent registration.
//!
//! Other threads talk to the agent thread through [`AgentThread::submit`] (fire and forget)
//! and [`AgentThread::run_on_agent_thread`] (blocking, inline when already on the thread).
//!
//! The root future of the runtime is the reactor loop. Each turn it drains commands, polls
//! all [`NixlAsyncAgent`]s (in-flight transfers, notifications) and then
//!
//! * **spins** (`yield_now`) while work is outstanding (busy counter, pending transfers) or
//!   less than `spin_tail` has passed since the last activity; the yield lets spawned tasks
//!   and tokio's non-blocking IO driver run, so there is no thread wake-up cost;
//! * **parks** otherwise, waiting for a command, a reactor wake-up or a periodic `timerfd`
//!   tick (`idle_poll`, only while some NIXL agent polls notifications).
//!
//! Tasks `await` [`NixlAsyncAgent::transfer`] directly: no channel hop.

mod busy;
mod nixl_async_agent;
mod nixl_reactor;
mod timerfd;

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio::task::LocalSet;

pub use busy::{BusyCounter, BusyGuard};
pub use nixl_async_agent::{Keepalive, NixlAsyncAgent, NixlAsyncAgentConfig, Notif};
use nixl_reactor::NixlReactor;
use timerfd::TimerFd;

/// Errors of the runtime bridge.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A NIXL call failed.
    #[error("nixl: {0}")]
    Nixl(#[from] nixl_sys::NixlError),
    /// Creating a transfer request failed (nothing was posted).
    #[error("nixl create_xfer_req: {0}")]
    CreateXfer(nixl_sys::NixlError),
    /// The runtime was shut down before the operation finished.
    #[error("nixl runtime closed")]
    Closed,
    /// A closure run on the agent thread panicked.
    #[error("task on the agent thread panicked")]
    Panicked,
    /// OS-level failure (thread, timerfd, runtime creation).
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

impl From<Error> for crate::error::Error {
    fn from(e: Error) -> Self {
        crate::error::Error::Rt(Box::new(e))
    }
}

/// Reactor-loop tuning.
#[derive(Debug, Clone)]
pub struct AgentThreadConfig {
    /// Keep spinning this long after the last activity (default 300 us).
    pub spin_tail: Duration,
    /// Notification poll period while parked (default 100 us).
    pub idle_poll: Duration,
    /// Name of the agent OS thread.
    pub thread_name: String,
}

impl Default for AgentThreadConfig {
    fn default() -> Self {
        Self {
            spin_tail: Duration::from_micros(300),
            idle_poll: Duration::from_micros(100),
            thread_name: "nixl-agent".into(),
        }
    }
}

type Job = Box<dyn FnOnce(&AgentRuntime) + Send>;

enum Cmd {
    Run(Job),
    Shutdown,
}

thread_local! {
    static CURRENT: RefCell<Option<AgentRuntime>> = const { RefCell::new(None) };
}

/// Counts top-level tasks that must finish before the loop may stop (the loop
/// runs until every outstanding task completed).
#[derive(Default)]
struct TaskTracker {
    count: Cell<usize>,
    idle: tokio::sync::Notify,
}

struct TrackGuard(Rc<TaskTracker>);

impl Drop for TrackGuard {
    fn drop(&mut self) {
        let n = self.0.count.get() - 1;
        self.0.count.set(n);
        if n == 0 {
            self.0.idle.notify_waiters();
        }
    }
}

struct RuntimeInner {
    tracker: Rc<TaskTracker>,
    local: Rc<LocalSet>,
    reactor: NixlReactor,
    stop: Cell<bool>,
}

/// On-thread handle of the agent runtime (`!Send`, cheap to clone).
#[derive(Clone)]
pub struct AgentRuntime(Rc<RuntimeInner>);

impl AgentRuntime {
    /// The runtime of the calling thread, if it is an agent thread.
    pub fn current() -> Option<AgentRuntime> {
        CURRENT.with(|c| c.borrow().clone())
    }

    /// Spawn a `!Send` task on the agent thread's `LocalSet`.
    pub fn spawn_local<F>(&self, fut: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: Future + 'static,
        F::Output: 'static,
    {
        self.0.local.spawn_local(fut)
    }

    /// Spawn a `!Send` task that [`Self::drain_tracked`] waits for.
    pub fn spawn_tracked<F>(&self, fut: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: Future + 'static,
        F::Output: 'static,
    {
        let t = &self.0.tracker;
        t.count.set(t.count.get() + 1);
        let guard = TrackGuard(t.clone());
        self.0.local.spawn_local(async move {
            let _guard = guard;
            fut.await
        })
    }

    /// Number of tracked tasks still running.
    pub fn tracked_len(&self) -> usize {
        self.0.tracker.count.get()
    }

    /// Wait until no tracked task runs, at most `limit`. Returns whether all finished.
    pub async fn drain_tracked(&self, limit: Duration) -> bool {
        let t = self.0.tracker.clone();
        let wait = async {
            loop {
                let notified = t.idle.notified();
                if t.count.get() == 0 {
                    return;
                }
                notified.await;
            }
        };
        tokio::time::timeout(limit, wait).await.is_ok()
    }

    /// Drop the NIXL agents nobody references any more now (instead of at the next
    /// reactor turn), e.g. before building replacements for failed ones.
    pub fn reap_nixl_agents(&self) {
        self.0.reactor.reap();
    }

    /// The outstanding-work counter.
    pub fn busy(&self) -> &BusyCounter {
        self.0.reactor.busy()
    }

    /// Take a busy unit (keeps the reactor spinning while held) and wake a parked reactor.
    pub fn busy_guard(&self) -> BusyGuard {
        self.0.reactor.busy_guard()
    }

    /// Register a NIXL agent with the reactor of this thread.
    pub fn add_nixl_agent(
        &self,
        agent: nixl_sys::Agent,
        cfg: NixlAsyncAgentConfig,
    ) -> NixlAsyncAgent {
        self.add_nixl_agent_with_error_grace(agent, cfg, Duration::ZERO)
    }

    /// Register a peer agent whose failed transfers may keep accessing buffers briefly.
    #[doc(hidden)] // test support
    pub fn add_nixl_agent_with_error_grace(
        &self,
        agent: nixl_sys::Agent,
        cfg: NixlAsyncAgentConfig,
        error_grace: Duration,
    ) -> NixlAsyncAgent {
        self.0.reactor.add_nixl_agent(agent, cfg, error_grace)
    }

    /// Ask the reactor loop to stop (usable from tasks on the agent thread).
    pub(crate) fn request_shutdown(&self) {
        self.0.stop.set(true);
        self.0.reactor.wake();
    }

    async fn run(self, mut rx: mpsc::UnboundedReceiver<Cmd>, cfg: AgentThreadConfig) {
        let reactor = self.0.reactor.clone();
        let mut timer: Option<TimerFd> = None;
        let mut last_activity = Instant::now();
        'outer: loop {
            let mut activity = 0;
            loop {
                match rx.try_recv() {
                    Ok(cmd) => {
                        activity += 1;
                        if self.handle(cmd) {
                            break 'outer;
                        }
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => break 'outer,
                }
            }
            if self.0.stop.get() {
                break;
            }
            let now = Instant::now();
            activity += reactor.turn(now);
            let busy = reactor.is_busy();
            if activity > 0 || busy {
                last_activity = now;
            }
            if busy || now.duration_since(last_activity) < cfg.spin_tail {
                tokio::task::yield_now().await;
                continue;
            }
            // Idle: park until a command, a wake-up, an idle-poll tick or a keepalive expiry.
            if reactor.needs_idle_poll() {
                if timer.is_none() {
                    match TimerFd::new(cfg.idle_poll) {
                        Ok(t) => timer = Some(t),
                        Err(e) => tracing::error!(error = ?e, "timerfd failed; no idle polling"),
                    }
                }
            } else {
                timer = None;
            }
            let tick = async {
                match &timer {
                    Some(t) => {
                        if let Err(e) = t.tick().await {
                            tracing::error!(error = ?e, "timerfd read failed");
                        }
                    }
                    None => std::future::pending::<()>().await,
                }
            };
            let expiry = async {
                match reactor.next_deadline() {
                    Some(deadline) => {
                        tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
                    }
                    None => std::future::pending::<()>().await,
                }
            };
            tokio::select! {
                biased;
                cmd = rx.recv() => match cmd {
                    Some(c) => {
                        if self.handle(c) {
                            break 'outer;
                        }
                        last_activity = Instant::now();
                    }
                    None => break 'outer,
                },
                () = reactor.woken() => {}
                () = tick => {}
                () = expiry => {}
            }
            if self.0.stop.get() {
                break;
            }
        }
        // Keep the loop running while tasks/transfers are outstanding:
        // let in-flight transfers finish (bounded) before failing the rest.
        let until = Instant::now() + Duration::from_secs(2);
        while reactor.is_busy() && Instant::now() < until {
            reactor.turn(Instant::now());
            tokio::task::yield_now().await;
        }
        // Shutdown: fail pending transfers, drop queued commands, let woken tasks observe it.
        reactor.close();
        rx.close();
        while rx.try_recv().is_ok() {}
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    /// Returns true when shutdown was requested.
    fn handle(&self, cmd: Cmd) -> bool {
        match cmd {
            Cmd::Run(job) => {
                if catch_unwind(AssertUnwindSafe(|| job(self))).is_err() {
                    tracing::error!("closure on the agent thread panicked");
                }
                self.0.stop.get()
            }
            Cmd::Shutdown => true,
        }
    }
}

struct ThreadShared {
    tx: mpsc::UnboundedSender<Cmd>,
    busy: BusyCounter,
    thread_id: ThreadId,
    closed: AtomicBool,
    join: Mutex<Option<JoinHandle<()>>>,
}

/// Thread-safe owner of an agent thread (cheap to clone; the thread stops on
/// [`AgentThread::shutdown`] or when the last clone drops).
#[derive(Clone)]
pub struct AgentThread(Arc<ThreadShared>);

impl AgentThread {
    /// Start the agent thread.
    pub fn start(cfg: AgentThreadConfig) -> Result<Self, Error> {
        let (tx, rx) = mpsc::unbounded_channel();
        let (init_tx, init_rx) = std::sync::mpsc::channel();
        let busy = BusyCounter::default();
        let b2 = busy.clone();
        let join = thread::Builder::new()
            .name(cfg.thread_name.clone())
            .spawn(move || {
                // Drop order: LocalSet (tasks) before the runtime.
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                let _ = init_tx.send(Ok(thread::current().id()));
                let local = Rc::new(LocalSet::new());
                let ar = AgentRuntime(Rc::new(RuntimeInner {
                    tracker: Rc::default(),
                    local: local.clone(),
                    reactor: NixlReactor::new(b2),
                    stop: Cell::new(false),
                }));
                CURRENT.with(|c| *c.borrow_mut() = Some(ar.clone()));
                rt.block_on(local.run_until(ar.clone().run(rx, cfg)));
                CURRENT.with(|c| *c.borrow_mut() = None);
                drop(ar);
                drop(local);
            })?;
        let thread_id = init_rx.recv().map_err(|_| Error::Closed)??;
        Ok(Self(Arc::new(ThreadShared {
            tx,
            busy,
            thread_id,
            closed: AtomicBool::new(false),
            join: Mutex::new(Some(join)),
        })))
    }

    /// True when called from the agent thread itself.
    pub fn is_agent_thread(&self) -> bool {
        thread::current().id() == self.0.thread_id
    }

    /// The outstanding-work counter shared with the reactor.
    pub fn busy(&self) -> &BusyCounter {
        &self.0.busy
    }

    /// True once shutdown was requested.
    fn is_closed(&self) -> bool {
        self.0.closed.load(Ordering::Acquire)
    }

    /// Queue `f` to run on the agent thread (fire and forget).
    pub fn submit<F>(&self, f: F) -> Result<(), Error>
    where
        F: FnOnce(&AgentRuntime) + Send + 'static,
    {
        self.0
            .tx
            .send(Cmd::Run(Box::new(f)))
            .map_err(|_| Error::Closed)
    }

    /// Run `f` on the agent thread and wait for its result; inline if already on it.
    pub fn run_on_agent_thread<T, F>(&self, f: F) -> Result<T, Error>
    where
        T: Send + 'static,
        F: FnOnce(&AgentRuntime) -> T + Send + 'static,
    {
        if self.is_agent_thread() {
            let rt = AgentRuntime::current().ok_or(Error::Closed)?;
            return Ok(f(&rt));
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.submit(move |rt| {
            let _ = tx.send(f(rt));
        })?;
        rx.recv().map_err(|_| {
            if self.is_closed() {
                Error::Closed
            } else {
                Error::Panicked
            }
        })
    }

    /// Stop the reactor and join the thread (not joined when called on the thread itself).
    /// Pending transfers fail with [`Error::Closed`]. Idempotent.
    pub fn shutdown(&self) {
        self.0.closed.store(true, Ordering::Release);
        let _ = self.0.tx.send(Cmd::Shutdown);
        if self.is_agent_thread() {
            if let Some(rt) = AgentRuntime::current() {
                rt.request_shutdown();
            }
            return;
        }
        if let Some(j) = self.0.join.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = j.join();
        }
    }
}

impl Drop for ThreadShared {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        let _ = self.tx.send(Cmd::Shutdown);
        if thread::current().id() != self.thread_id {
            if let Some(j) = self.join.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = j.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_on_agent_thread_and_inline() {
        let t = AgentThread::start(AgentThreadConfig::default()).unwrap();
        assert!(!t.is_agent_thread());
        let t2 = t.clone();
        let v = t
            .run_on_agent_thread(move |_| {
                assert!(t2.is_agent_thread());
                t2.run_on_agent_thread(|_| 41).unwrap() + 1
            })
            .unwrap();
        assert_eq!(v, 42);
    }

    #[test]
    fn drain_waits_for_tracked_tasks() {
        let t = AgentThread::start(AgentThreadConfig::default()).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        t.submit(move |rt| {
            let done = Rc::new(Cell::new(false));
            let d2 = done.clone();
            rt.spawn_tracked(async move {
                tokio::time::sleep(Duration::from_millis(150)).await;
                d2.set(true);
            });
            let rt2 = rt.clone();
            rt.spawn_local(async move {
                let all = rt2.drain_tracked(Duration::from_secs(5)).await;
                let _ = tx.send((all, done.get()));
            });
        })
        .unwrap();
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            (true, true)
        );
        // A task that never ends is abandoned after the limit.
        let (tx, rx) = std::sync::mpsc::channel();
        t.submit(move |rt| {
            rt.spawn_tracked(std::future::pending::<()>());
            let rt2 = rt.clone();
            rt.spawn_local(async move {
                let _ = tx.send(rt2.drain_tracked(Duration::from_millis(50)).await);
            });
        })
        .unwrap();
        assert!(!rx.recv_timeout(Duration::from_secs(10)).unwrap());
    }

    #[test]
    fn spawn_local_and_busy() {
        let t = AgentThread::start(AgentThreadConfig::default()).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        t.submit(move |rt| {
            let g = rt.busy_guard();
            rt.spawn_local(async move {
                tokio::task::yield_now().await;
                drop(g);
                tx.send(7).unwrap();
            });
        })
        .unwrap();
        assert_eq!(rx.recv().unwrap(), 7);
        t.shutdown();
        assert!(matches!(t.submit(|_| {}), Err(Error::Closed)));
        assert!(matches!(t.run_on_agent_thread(|_| 1), Err(Error::Closed)));
    }

    #[test]
    fn panic_is_reported() {
        let t = AgentThread::start(AgentThreadConfig::default()).unwrap();
        let r = t.run_on_agent_thread(|_| -> u32 { panic!("boom") });
        assert!(matches!(r, Err(Error::Panicked)));
        assert_eq!(t.run_on_agent_thread(|_| 1).unwrap(), 1);
    }
}
