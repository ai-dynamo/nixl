// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! One NIXL agent (plus its backend) as seen by the reactor.
//!
//! A [`NixlAsyncAgent`] lives on the agent thread (`!Send`). Tasks running there call
//! [`NixlAsyncAgent::transfer`] directly: the request is posted, its status is checked once
//! immediately and, if still in flight, the reactor polls it every turn (or at the
//! configured poll interval) and wakes the waiting task.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use super::busy::BusyGuard;
use super::nixl_reactor::NixlReactor;
use super::Error;
use crate::telemetry::{
    NativeCall, NativeCallMetrics, NixlXferLabels, NixlXferMetrics, Phase, XferScope, XferTraceInfo,
};
use nixl_sys::{Agent, NixlError, NotificationMap, XferDescList, XferOp, XferRequest, XferStatus};

/// Longest a reactor turn may run before further posts yield to the root loop.
const TURN_BUDGET: Duration = Duration::from_micros(100);

/// An incoming notification.
#[derive(Debug, Clone)]
pub struct Notif {
    /// Name of the sending agent.
    pub sender: String,
    /// Raw payload (binary-safe).
    pub payload: Vec<u8>,
}

/// Per-agent tuning.
#[derive(Debug, Clone, Default)]
pub struct NixlAsyncAgentConfig {
    /// Interval at which in-flight transfers are polled after the immediate first check.
    /// Zero: check on every reactor turn.
    pub poll_interval: Duration,
    /// Names the wrapper in the request metrics and spans (`label` empty: not observed).
    pub xfer_labels: NixlXferLabels,
}

/// Completion slot shared between the reactor and the awaiting task.
#[derive(Default)]
struct XferState {
    result: RefCell<Option<Result<(), Error>>>,
    waker: RefCell<Option<Waker>>,
}

impl XferState {
    fn complete(&self, r: Result<(), Error>) {
        *self.result.borrow_mut() = Some(r);
        if let Some(w) = self.waker.borrow_mut().take() {
            w.wake();
        }
    }
}

struct XferWait(Rc<XferState>);

impl Future for XferWait {
    type Output = Result<(), Error>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(r) = self.0.result.borrow_mut().take() {
            return Poll::Ready(r);
        }
        *self.0.waker.borrow_mut() = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// Opaque owner of everything a posted transfer touches (buffers, leases, slots,
/// registrations). Dropped after the request is released and any error grace expires.
pub struct Keepalive {
    owner: Box<dyn std::any::Any>,
    // Dropped after the request in every case, also after an error (declared after `owner`).
    guards: Option<Box<dyn std::any::Any>>,
}

impl Keepalive {
    /// Keep `owner` alive through request release and any error grace period.
    pub fn new(owner: impl std::any::Any) -> Self {
        Self {
            owner: Box::new(owner),
            guards: None,
        }
    }

    /// Additionally keep `extra` alive (same lifetime rules).
    #[must_use]
    pub fn with(mut self, extra: impl std::any::Any) -> Self {
        self.owner = Box::new((self.owner, extra));
        self
    }

    /// Hold bookkeeping through request release, even if the owner stays pinned longer.
    #[must_use]
    pub fn guard(mut self, guard: impl std::any::Any) -> Self {
        self.guards = Some(match self.guards.take() {
            Some(g) => Box::new((g, guard)),
            None => Box::new(guard),
        });
        self
    }
}

struct Pending {
    req: XferRequest,
    state: Rc<XferState>,
    _guard: BusyGuard,
    /// Metrics and span of the request; finished when the request completes.
    scope: XferScope,
    // Declared last: dropped after `req` (the request is released before its buffers).
    keep: Keepalive,
}

type Handler = Box<dyn FnMut(Notif)>;

#[derive(Default)]
struct NotifState {
    handler: Option<Handler>,
    map: Option<NotificationMap>,
}

pub(crate) struct NixlAsyncAgentInner {
    name: String,
    agent: Agent,
    reactor: NixlReactor,
    poll_interval: Duration,
    next_poll: Cell<Option<Instant>>,
    pending: RefCell<Vec<Pending>>,
    error_grace: Duration,
    /// Keepalives of failed transfers, ordered by expiry.
    quarantined: RefCell<VecDeque<(Instant, Keepalive)>>,
    notif: RefCell<NotifState>,
    notifs_on: Cell<bool>,
    xfers: NixlXferMetrics,
    calls: NativeCallMetrics,
}

impl Drop for NixlAsyncAgentInner {
    fn drop(&mut self) {
        // A peer may still access these buffers if the runtime stops before expiry.
        for (_, keep) in self.quarantined.get_mut().drain(..) {
            std::mem::forget(keep);
        }
    }
}

impl NixlAsyncAgentInner {
    pub(crate) fn new(
        agent: Agent,
        reactor: NixlReactor,
        cfg: NixlAsyncAgentConfig,
        error_grace: Duration,
    ) -> Rc<Self> {
        Rc::new(Self {
            name: agent.name(),
            agent,
            reactor,
            poll_interval: cfg.poll_interval,
            next_poll: Cell::new(None),
            pending: RefCell::new(Vec::new()),
            error_grace,
            quarantined: RefCell::new(VecDeque::new()),
            notif: RefCell::new(NotifState::default()),
            notifs_on: Cell::new(false),
            xfers: NixlXferMetrics::new(&cfg.xfer_labels),
            calls: NativeCallMetrics::new(&cfg.xfer_labels),
        })
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.borrow().is_empty()
    }

    /// Keep polling this agent while it owns pending or quarantined transfers.
    pub(crate) fn has_work(&self) -> bool {
        self.has_pending() || !self.quarantined.borrow().is_empty()
    }

    /// Earliest deadline for releasing a failed transfer's keepalive.
    pub(crate) fn next_expiry(&self) -> Option<Instant> {
        self.quarantined
            .borrow()
            .front()
            .map(|(deadline, _)| *deadline)
    }

    fn expire_quarantined(&self, now: Instant) {
        let mut expired = Vec::new();
        {
            let mut quarantined = self.quarantined.borrow_mut();
            while quarantined
                .front()
                .is_some_and(|(deadline, _)| *deadline <= now)
            {
                expired.extend(quarantined.pop_front());
            }
        }
        drop(expired); // Owner cleanup can call back into the runtime.
    }

    /// A peer error can arrive while UCX sub-requests are winding down.
    fn release_keepalive(&self, mut keep: Keepalive, failed: bool) {
        if failed && !self.error_grace.is_zero() {
            // Peer-import bookkeeping can settle immediately. The memory stays pinned.
            let guards = keep.guards.take();
            self.quarantined
                .borrow_mut()
                .push_back((Instant::now() + self.error_grace, keep));
            drop(guards);
        }
    }

    pub(crate) fn notifs_enabled(&self) -> bool {
        self.notifs_on.get()
    }

    /// Poll in-flight transfers; returns the number completed.
    pub(crate) fn poll_pending(&self, now: Instant) -> usize {
        self.expire_quarantined(now);
        if self.pending.borrow().is_empty() {
            return 0;
        }
        let iv = self.poll_interval;
        if !iv.is_zero() {
            if self.next_poll.get().is_some_and(|t| now < t) {
                return 0;
            }
            self.next_poll.set(Some(now + iv));
        }
        // Keepalive cleanup runs outside the borrow of `pending`.
        let mut done = Vec::new();
        {
            let mut p = self.pending.borrow_mut();
            let mut i = 0;
            while i < p.len() {
                p[i].scope.count_poll();
                let status = {
                    let _t = self.calls.time(NativeCall::Status);
                    self.agent.get_xfer_status(&p[i].req)
                };
                let res = match status {
                    Ok(XferStatus::InProgress) => {
                        i += 1;
                        continue;
                    }
                    Ok(XferStatus::Success) => Ok(()),
                    Err(e) => Err(Error::Nixl(e)),
                };
                let item = p.swap_remove(i);
                let Pending {
                    req,
                    state,
                    keep,
                    mut scope,
                    ..
                } = item;
                scope.lap(Phase::Idle);
                {
                    let _t = self.calls.time(NativeCall::Release);
                    drop(req); // release the finished request before its buffers
                }
                scope.finish(if res.is_ok() {
                    "NIXL_SUCCESS"
                } else {
                    "NIXL_ERR_BACKEND"
                });
                done.push((state, res, keep));
            }
        }
        let n = done.len();
        for (state, res, keep) in done {
            self.release_keepalive(keep, res.is_err());
            state.complete(res);
        }
        n
    }

    /// Poll incoming notifications and deliver them; returns the number delivered.
    pub(crate) fn poll_notifs(&self) -> usize {
        if !self.notifs_on.get() {
            return 0;
        }
        let batch = self.fetch_notifs();
        if batch.is_empty() {
            return 0;
        }
        let n = batch.len();
        // The handler runs without any borrow held so it may use the agent freely.
        let taken = self.notif.borrow_mut().handler.take();
        if let Some(mut h) = taken {
            for m in batch {
                h(m);
            }
            let mut st = self.notif.borrow_mut();
            if st.handler.is_none() && self.notifs_on.get() {
                st.handler = Some(h);
            }
        }
        n
    }

    fn fetch_notifs(&self) -> Vec<Notif> {
        let mut st = self.notif.borrow_mut();
        if st.map.is_none() {
            match NotificationMap::new() {
                Ok(m) => st.map = Some(m),
                Err(e) => {
                    tracing::warn!(error = ?e, "notification map alloc failed; polling off");
                    self.notifs_on.set(false);
                    return Vec::new();
                }
            }
        }
        let map = st.map.as_mut().expect("map allocated above");
        if let Err(e) = self.agent.get_notifications(map, None) {
            tracing::warn!(error = ?e, "get_notifications failed; polling disabled");
            self.notifs_on.set(false);
            return Vec::new();
        }
        if map.len().unwrap_or(0) == 0 {
            return Vec::new(); // keep reusing the empty map: no allocation on the hot path
        }
        let names: Vec<String> = map
            .agents()
            .filter_map(Result::ok)
            .map(str::to_owned)
            .collect();
        let mut out = Vec::new();
        for name in names {
            let Ok(it) = map.get_notifications(&name) else {
                continue;
            };
            for payload in it.flatten() {
                out.push(Notif {
                    sender: name.clone(),
                    payload,
                });
            }
        }
        // nixl-sys has no public clear(); the native map is appended to, so replace it.
        st.map = None;
        out
    }

    /// Fail every in-flight transfer with [`Error::Closed`] and drop the handler.
    pub(crate) fn close(&self) {
        let pending = std::mem::take(&mut *self.pending.borrow_mut());
        for p in pending {
            p.state.complete(Err(Error::Closed));
            // The request may still be executing and use `keep` (buffers, leases, slots, fds):
            // releasing either now is a use-after-free for NIXL. Leak them instead
            // (transfers are normally awaited to completion before anything is released).
            std::mem::forget(p);
        }
        self.notifs_on.set(false);
        let mut st = self.notif.borrow_mut();
        st.handler = None;
        st.map = None;
    }
}

/// A NIXL agent registered with the reactor. Cheap to clone; `!Send`.
#[derive(Clone)]
pub struct NixlAsyncAgent(pub(crate) Rc<NixlAsyncAgentInner>);

impl NixlAsyncAgent {
    /// The wrapped NIXL agent (use it for registration, request creation, metadata).
    pub fn agent(&self) -> &Agent {
        &self.0.agent
    }

    /// Name of the NIXL agent. Test seam.
    #[doc(hidden)]
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// Number of transfers currently polled by the reactor.
    pub fn pending_len(&self) -> usize {
        self.0.pending.borrow().len()
    }

    /// Create a request moving `local` to (`Write`) or from (`Read`) `remote` of
    /// `remote_agent`, post it, and await its completion via the reactor.
    ///
    /// The request is created when this is called and posted when the returned future is
    /// first polled. A failing `create_xfer_req` yields [`Error::CreateXfer`] (nothing was
    /// posted). The descriptor lists are only read during this call.
    ///
    /// Dropping the future does not cancel a posted transfer: it runs to completion and the
    /// result is discarded. `keep` owns every buffer, lease, slot and registration the
    /// request touches. It remains alive until the request is released and any configured
    /// error grace period ends. A busy guard is held while the request is in flight.
    pub fn transfer<'a>(
        &'a self,
        op: XferOp,
        local: &XferDescList<'_>,
        remote: &XferDescList<'_>,
        remote_agent: &str,
        keep: Keepalive,
    ) -> impl Future<Output = Result<(), Error>> + 'a {
        self.create_and_post(
            op,
            local,
            remote,
            remote_agent,
            keep,
            XferScope::none(),
            None,
        )
    }

    /// [`Self::transfer`], counted in the request metrics and traced as a `nixl.xfer` span
    /// (`bytes`: payload size, recorded only if something records; parent span from `info`).
    #[allow(clippy::too_many_arguments)]
    pub fn transfer_observed<'a>(
        &'a self,
        op: XferOp,
        local: &XferDescList<'_>,
        remote: &XferDescList<'_>,
        remote_agent: &str,
        keep: Keepalive,
        bytes: u64,
        info: &XferTraceInfo,
    ) -> impl Future<Output = Result<(), Error>> + 'a {
        let descriptors = local.len().unwrap_or(0);
        let scope = self
            .0
            .xfers
            .begin(op == XferOp::Write, || bytes, descriptors, info);
        self.create_and_post(op, local, remote, remote_agent, keep, scope, None)
    }

    /// Observed transfer with a test callback after an asynchronous native post.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transfer_with_post_observer<'a>(
        &'a self,
        op: XferOp,
        local: &XferDescList<'_>,
        remote: &XferDescList<'_>,
        remote_agent: &str,
        keep: Keepalive,
        bytes: u64,
        info: &XferTraceInfo,
        observer: Rc<dyn Fn()>,
    ) -> impl Future<Output = Result<(), Error>> + 'a {
        let descriptors = local.len().unwrap_or(0);
        let scope = self
            .0
            .xfers
            .begin(op == XferOp::Write, || bytes, descriptors, info);
        self.create_and_post(op, local, remote, remote_agent, keep, scope, Some(observer))
    }

    /// Create the request now (timed as the create phase of `scope`); post and await it
    /// in the returned future.
    #[allow(clippy::too_many_arguments)]
    fn create_and_post<'a>(
        &'a self,
        op: XferOp,
        local: &XferDescList<'_>,
        remote: &XferDescList<'_>,
        remote_agent: &str,
        keep: Keepalive,
        mut scope: XferScope,
        post_observer: Option<Rc<dyn Fn()>>,
    ) -> impl Future<Output = Result<(), Error>> + 'a {
        let req = {
            let _t = self.0.calls.time(NativeCall::Create);
            self.0
                .agent
                .create_xfer_req(op, local, remote, remote_agent, None)
        };
        scope.lap(Phase::Create);
        async move {
            let req = req.map_err(Error::CreateXfer)?;
            self.post_and_wait(req, keep, scope, post_observer).await
        }
    }

    /// Post `req`, check the status once, then await completion via the reactor.
    async fn post_and_wait(
        &self,
        req: XferRequest,
        keep: Keepalive,
        mut scope: XferScope,
        post_observer: Option<Rc<dyn Fn()>>,
    ) -> Result<(), Error> {
        let inner = &*self.0;
        if inner.reactor.is_closed() {
            return Err(Error::Closed);
        }
        // Wakes a parked reactor: this task may suspend below, before anything is pending.
        let guard = inner.reactor.busy_guard();
        // A previous inline post may have kept this turn busy for milliseconds: let the root
        // loop take newly arrived commands first (see `NixlReactor::turn_age`).
        while inner.reactor.turn_age() > TURN_BUDGET {
            tokio::task::yield_now().await;
            if inner.reactor.is_closed() {
                return Err(Error::Closed);
            }
        }
        let posted = {
            let _t = inner.calls.time(NativeCall::Post);
            inner.agent.post_xfer_req(&req, None)
        };
        scope.lap(Phase::Post);
        match posted {
            Ok(true) => {
                if let Some(observer) = post_observer {
                    observer();
                }
            }
            Ok(false) => {
                drop(req);
                scope.finish("NIXL_SUCCESS");
                return Ok(());
            }
            Err(e) => {
                drop(req);
                scope.finish("NIXL_ERR_BACKEND");
                return Err(Error::Nixl(e));
            }
        }
        scope.count_poll();
        let first = {
            let _t = inner.calls.time(NativeCall::Status);
            inner.agent.get_xfer_status(&req)
        };
        // Only InProgress needs another status poll. Both completion paths apply the
        // same keepalive policy to an error status.
        match first {
            Ok(XferStatus::InProgress) => {}
            Ok(XferStatus::Success) => {
                scope.lap(Phase::Idle);
                drop(req);
                scope.finish("NIXL_SUCCESS");
                return Ok(());
            }
            Err(e) => {
                scope.lap(Phase::Idle);
                drop(req);
                scope.finish("NIXL_ERR_BACKEND");
                inner.release_keepalive(keep, true);
                return Err(Error::Nixl(e));
            }
        }
        let state = Rc::new(XferState::default());
        inner.pending.borrow_mut().push(Pending {
            req,
            state: state.clone(),
            _guard: guard,
            scope,
            keep,
        });
        inner.reactor.wake();
        XferWait(state).await
    }

    /// Send a notification to `to` right away (on the agent thread).
    pub fn send_notif(&self, to: &str, bytes: &[u8]) -> Result<(), Error> {
        self.0
            .agent
            .send_notification(to, bytes, None)
            .map_err(|e: NixlError| Error::Nixl(e))
    }

    /// Enable notification polling and deliver every notification to `handler`
    /// (called on the agent thread, from the reactor, without any borrow held).
    pub fn set_notification_handler(&self, handler: impl FnMut(Notif) + 'static) {
        self.0.notif.borrow_mut().handler = Some(Box::new(handler));
        self.0.notifs_on.set(true);
        self.0.reactor.wake();
    }

    /// Stop notification polling and drop the handler.
    pub fn disable_notifications(&self) {
        self.0.notifs_on.set(false);
        self.0.notif.borrow_mut().handler = None;
    }
}
