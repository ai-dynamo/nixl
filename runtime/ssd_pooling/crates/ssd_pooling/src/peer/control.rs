// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Peer sessions over NIXL notifications.
//!
//! LOAD_BATCH, EXISTS_BATCH, STORE_BATCH, DELETE_BATCH and DISK_STATS travel as binary
//! notifications ([`super::wire`]) to the owner's NIXL agent; replies come back the same way.
//! Every peer starts with a HELLO (the expected name, own name, instance and protocol version; the
//! answer carries the peer's instance). A request unanswered for `ping_after` makes this node
//! PING; no PONG within `ping_timeout` makes the peer *gone*: pending requests fail, the imported
//! metadata is dropped and a new HELLO follows after `ping_timeout` (or at once when the metadata
//! changed).
//!
//! `Control` is the session layer: handshake, liveness, reply matching, admission of incoming
//! requests. The typed requests and replies live in [`super::rpc_client`], which sends them
//! through `Control::call`; on the serving side the request kinds live in
//! [`super::dispatcher`], which turns an admitted message into an `Accepted` request that
//! `Control` only schedules and answers (it checks the incarnation of the requester's
//! metadata before the handler runs and before the reply goes out).
//!
//! Everything runs on the agent thread. Incoming notifications are delivered by the reactor
//! (every turn while busy, every idle poll tick otherwise).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;
use tokio::sync::{oneshot, Notify};
use tokio::time::{timeout, timeout_at};

use super::dispatcher::{Accepted, PeerRequestDispatcher};
use super::pool::PeerPool;
use super::wire::{self, Body, Header, HelloStatus, Opcode, RawReply, WireError};
use crate::nixl_rt::AgentRuntime;
use crate::peer::protocol::PeerStatus;
use crate::transport::{ControlSend, RemoteTransfer, TransferDirectory};
use crate::types::TransferMetadata;

/// Concurrently served peer requests; more are answered `BUSY`.
pub(super) const MAX_SERVED_REQUESTS: usize = 128;
/// Per-attempt HELLO timeout (the peer may learn our metadata a moment after we learn its).
pub(super) const HELLO_RETRY: Duration = Duration::from_millis(200);

/// Timing and version of the control channel (defaults are those of the agent config).
#[derive(Debug, Clone, Copy)]
pub struct ControlConfig {
    /// Silence of a watched request after which the peer is PINGed.
    pub ping_after: Duration,
    /// Time a peer has to answer a PING / HELLO.
    pub ping_timeout: Duration,
    /// Protocol version spoken.
    pub version: u16,
}

impl Default for ControlConfig {
    fn default() -> Self {
        Self {
            ping_after: Duration::from_millis(500),
            ping_timeout: Duration::from_millis(2000),
            version: wire::PROTOCOL_VERSION,
        }
    }
}

/// Why a request produced no reply.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum RequestError {
    /// The request never left (no metadata, HELLO failed, send failed, closing).
    #[error("not sent: {0}")]
    NotSent(String),
    /// It was sent but no reply arrived (timeout, peer gone, closing); the peer may still
    /// act on it.
    #[error("no reply: {0}")]
    NoReply(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    None,
    Hello,
    Ready,
    Unusable,
    Gone,
}

struct PeerState {
    phase: Cell<Phase>,
    /// Counts the times the peer was declared gone or removed.
    epoch: Cell<u64>,
    /// Directory metadata the phase refers to.
    blob: RefCell<Vec<u8>>,
    instance: RefCell<Rc<str>>,
    reason: RefCell<String>,
    retry_at: Cell<Option<Instant>>,
    watching: Cell<bool>,
    probing: Cell<bool>,
    reported: Cell<bool>,
    changed: Notify,
    watch: Notify,
    retry: Notify,
}

impl PeerState {
    fn new() -> Self {
        Self {
            phase: Cell::new(Phase::None),
            epoch: Cell::new(0),
            blob: RefCell::new(Vec::new()),
            instance: RefCell::new(Rc::from("")),
            reason: RefCell::new(String::new()),
            retry_at: Cell::new(None),
            watching: Cell::new(false),
            probing: Cell::new(false),
            reported: Cell::new(false),
            changed: Notify::new(),
            watch: Notify::new(),
            retry: Notify::new(),
        }
    }
}

/// A decoded reply handed to the waiting request.
struct Reply {
    version: u16,
    sender: String,
    instance: String,
    hello: HelloStatus,
    reply: RawReply,
}

struct Pending {
    peer: String,
    /// Opcode of the awaited answer.
    reply: Opcode,
    /// Instance the answer must come from (empty: any).
    instance: Rc<str>,
    sent: Cell<Option<Instant>>,
    tx: RefCell<Option<oneshot::Sender<Reply>>>,
}

impl Pending {
    /// Whether the PING watchdog of `peer` (currently at incarnation `current`) watches this
    /// request: not the handshake or a PING itself, and not a request to an older
    /// incarnation (the HELLO that learns the new one fails it; the new one's PONGs say
    /// nothing about it).
    fn is_watched(&self, peer: &str, current: &str) -> bool {
        self.peer == peer
            && !self.reply.is_session_reply()
            && (self.instance.is_empty() || *self.instance == *current)
    }
}

struct Inner {
    rt: AgentRuntime,
    transfer: RemoteTransfer,
    pool: Rc<PeerPool>,
    name: String,
    incarnation: String,
    cfg: ControlConfig,
    dispatcher: RefCell<Option<Rc<PeerRequestDispatcher>>>,
    peers: RefCell<BTreeMap<String, Rc<PeerState>>>,
    pending: RefCell<FxHashMap<u64, Rc<Pending>>>,
    seq: Cell<u64>,
    serving: Cell<usize>,
    started: Cell<bool>,
    stopped: Cell<bool>,
}

/// Removes a request from the pending map when its exchange ends.
struct PendingGuard(Control, u64);

impl Drop for PendingGuard {
    fn drop(&mut self) {
        self.0 .0.pending.borrow_mut().remove(&self.1);
    }
}

/// Counts one served request while it runs.
struct ServingScope(Control);

impl Drop for ServingScope {
    fn drop(&mut self) {
        let s = &self.0 .0.serving;
        s.set(s.get() - 1);
    }
}

/// Until when the reply of a served request may wait for its requester's metadata: `cap`
/// from now. Deliberately NOT counted from the request's owner deadline: a handler answers
/// at (or just after) that deadline with what it has, and a reply dropped for that reason
/// reaches the requester as "no reply" (`Uncertain`), which retires its staging slot.
fn reply_deadline(cap: Duration) -> tokio::time::Instant {
    tokio::time::Instant::from_std(after(cap))
}

/// Random starting point of the request ids: a reply meant for a previous
/// incarnation of this agent name can then not match a new pending request.
fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(std::process::id() as u64);
    // Keep far from wrap-around.
    h.finish() >> 2
}

fn from_matches(from: &str, sender: &str, instance: &str) -> bool {
    from.strip_prefix(sender)
        .and_then(|r| r.strip_prefix('@'))
        .is_some_and(|r| r == instance)
}

/// The control channel of one agent. Cheap to clone; `!Send`.
#[derive(Clone)]
pub struct Control(Rc<Inner>);

impl Control {
    /// Create the channel. Nothing is polled before [`Control::start`].
    pub fn new(
        rt: &AgentRuntime,
        transfer: RemoteTransfer,
        pool: Rc<PeerPool>,
        name: impl Into<String>,
        incarnation: impl Into<String>,
        cfg: ControlConfig,
    ) -> Self {
        Self(Rc::new(Inner {
            rt: rt.clone(),
            transfer,
            pool,
            name: name.into(),
            incarnation: incarnation.into(),
            cfg,
            dispatcher: RefCell::new(None),
            peers: RefCell::new(BTreeMap::new()),
            pending: RefCell::new(FxHashMap::default()),
            seq: Cell::new(random_seed()),
            serving: Cell::new(0),
            started: Cell::new(false),
            stopped: Cell::new(false),
        }))
    }

    /// Begin receiving; requests are served by `dispatcher`. Wires the pool hooks and greets
    /// all peers already in the pool.
    pub fn start(&self, dispatcher: Rc<PeerRequestDispatcher>) {
        let i = &self.0;
        if i.started.get() || i.stopped.get() {
            return;
        }
        i.started.set(true);
        *i.dispatcher.borrow_mut() = Some(dispatcher);
        let w = Rc::downgrade(&self.0);
        i.transfer.set_control_handler(Some(Box::new({
            let w = w.clone();
            move |n| {
                if let Some(c) = w.upgrade() {
                    Control(c).on_message(&n.sender, &n.payload);
                }
            }
        })));
        i.transfer.set_on_disconnect(Some(Rc::new({
            let w = w.clone();
            move |peer| {
                if let Some(c) = w.upgrade() {
                    Control(c).suspect(peer);
                }
            }
        })));
        i.pool.set_on_change(Some(Rc::new({
            let w = w.clone();
            move |peer, removed| {
                if let Some(c) = w.upgrade() {
                    Control(c).peer_changed(peer, removed);
                }
            }
        })));
        i.pool.set_state_of(Some(Rc::new(move |peer| {
            w.upgrade()
                .map_or("connecting", |c| Control(c).state_of(peer))
                .to_owned()
        })));
        for peer in i.pool.names() {
            self.spawn_greet(peer);
        }
    }

    /// Stop receiving and fail the requests waiting for a reply.
    pub(crate) fn stop(&self) {
        let i = &self.0;
        i.stopped.set(true);
        i.transfer.set_control_handler(None);
        i.transfer.set_on_disconnect(None);
        i.pool.set_on_change(None);
        i.pool.set_state_of(None);
        // The dispatcher reaches the request handlers, which lead back to the agent core:
        // let go of it so the core (and its UCX contexts) can be dropped.
        i.dispatcher.borrow_mut().take();
        let pend: Vec<_> = i.pending.borrow().values().cloned().collect();
        for p in pend {
            p.tx.borrow_mut().take();
        }
        for p in i.peers.borrow().values() {
            p.changed.notify_waiters();
            p.watch.notify_waiters();
            p.retry.notify_waiters();
        }
    }

    /// The directory added, updated (`removed == false`) or removed a peer.
    pub(super) fn peer_changed(&self, peer: &str, removed: bool) {
        let i = &self.0;
        if !i.started.get() || i.stopped.get() {
            return;
        }
        if removed {
            self.gone(peer, "removed", false);
        } else {
            self.spawn_greet(peer.to_owned());
        }
    }

    /// Peers whose HELLO succeeded, ordered by name.
    pub fn connected_peers(&self) -> Vec<String> {
        self.0
            .peers
            .borrow()
            .iter()
            .filter(|(_, s)| s.phase.get() == Phase::Ready)
            .map(|(k, _)| k.clone())
            .collect()
    }

    /// `"connected"` (HELLO done), `"failed"` (refused or gone) or `"connecting"`.
    pub fn state_of(&self, peer: &str) -> &'static str {
        match self.0.peers.borrow().get(peer).map(|s| s.phase.get()) {
            Some(Phase::Ready) => "connected",
            Some(Phase::Unusable | Phase::Gone) => "failed",
            _ => "connecting",
        }
    }

    fn state(&self, peer: &str) -> Rc<PeerState> {
        self.0
            .peers
            .borrow_mut()
            .entry(peer.to_owned())
            .or_insert_with(|| Rc::new(PeerState::new()))
            .clone()
    }

    fn spawn_greet(&self, peer: String) {
        let c = self.clone();
        self.0.rt.spawn_local(async move {
            let _ = c.ready(&peer).await;
        });
    }

    /// Fail the peer's requests, drop its metadata and require a new HELLO.
    fn gone(&self, peer: &str, why: &str, cooldown: bool) {
        let i = &self.0;
        let known = self.state(peer);
        known.epoch.set(known.epoch.get() + 1);
        if cooldown && !known.reported.get() {
            tracing::warn!(peer, why, "peer is gone");
            known.reported.set(true);
        }
        known
            .phase
            .set(if cooldown { Phase::Gone } else { Phase::None });
        known.retry_at.set(Some(after(i.cfg.ping_timeout)));
        let victims: Vec<_> = i
            .pending
            .borrow()
            .values()
            .filter(|p| p.peer == peer)
            .cloned()
            .collect();
        for p in victims {
            p.tx.borrow_mut().take(); // the waiting request sees "no reply"
        }
        i.transfer.forget_peer(peer);
        known.changed.notify_waiters();
        known.watch.notify_waiters();
        known.retry.notify_waiters();
        if cooldown && !i.stopped.get() {
            let c = self.clone();
            let (peer, epoch) = (peer.to_owned(), known.epoch.get());
            i.rt.spawn_local(async move { c.regreet(peer, epoch).await });
        }
    }

    /// The transport reported a failure toward `peer`. nixl-sys folds every non-success
    /// status into `BackendError`, so a mere error (stale remote key, bad address, transient
    /// UCX failure) cannot be told from a disconnect. Probe with a PING and declare the peer gone only when it does not answer.
    fn suspect(&self, peer: &str) {
        let i = &self.0;
        let known = self.state(peer);
        if i.stopped.get() || known.probing.get() || known.phase.get() == Phase::Gone {
            return;
        }
        known.probing.set(true);
        let (c, peer) = (self.clone(), peer.to_owned());
        i.rt.spawn_local(async move {
            let known = c.state(&peer);
            let epoch = known.epoch.get();
            let alive = match c.0.pool.peer_metadata(&peer) {
                Some(md) => {
                    let inst = known.instance.borrow().clone();
                    c.exchange(
                        &peer,
                        &md,
                        Opcode::Pong,
                        inst.clone(),
                        Some(c.0.cfg.ping_timeout),
                        wire::encode_ping,
                    )
                    .await
                    .is_ok()
                        // A restart meanwhile fails the PING to the old incarnation.
                        || *known.instance.borrow() != inst
                }
                None => false,
            };
            known.probing.set(false);
            if !alive && !c.0.stopped.get() && known.epoch.get() == epoch {
                c.gone(
                    &peer,
                    "the transport reports a failure and the peer does not answer",
                    true,
                );
            }
        });
    }

    /// Greet a gone peer again after the cool-down, unless it changed meanwhile.
    async fn regreet(&self, peer: String, epoch: u64) {
        let known = self.state(&peer);
        let woken = timeout(self.0.cfg.ping_timeout, known.retry.notified())
            .await
            .is_ok();
        if !woken
            && !self.0.stopped.get()
            && known.epoch.get() == epoch
            && known.phase.get() == Phase::Gone
        {
            let _ = self.ready(&peer).await;
        }
    }

    /// Send a request built by `build` and await its reply.
    async fn exchange<F>(
        &self,
        peer: &str,
        md: &TransferMetadata,
        awaited: Opcode,
        instance: Rc<str>,
        timeout: Option<Duration>,
        build: F,
    ) -> Result<Reply, RequestError>
    where
        F: FnOnce(&mut Vec<u8>, &Header<'_>) -> Result<(), WireError>,
    {
        let i = &self.0;
        if i.stopped.get() {
            return Err(RequestError::NotSent("the Agent is closing".into()));
        }
        let id = i.seq.get() + 1;
        i.seq.set(id);
        let head = Header {
            version: i.cfg.version,
            code: Opcode::Ping, // ignored by the encoders
            id,
            sender: &i.name,
            instance: &i.incarnation,
        };
        let mut bytes = Vec::with_capacity(256);
        build(&mut bytes, &head).map_err(|e| RequestError::NotSent(e.to_string()))?;
        let (tx, rx) = oneshot::channel();
        let pending = Rc::new(Pending {
            peer: peer.to_owned(),
            reply: awaited,
            instance,
            sent: Cell::new(None),
            tx: RefCell::new(Some(tx)),
        });
        i.pending.borrow_mut().insert(id, pending.clone());
        let _guard = PendingGuard(self.clone(), id);

        // The request deadline also bounds the wait for transfers of an older incarnation.
        // A timeout too large to represent is no timeout.
        let send_deadline = timeout.and_then(|t| Instant::now().checked_add(t));
        match i
            .transfer
            .send_control(peer, md, &bytes, send_deadline)
            .await
        {
            ControlSend::Sent => {}
            ControlSend::Disconnected => {
                self.suspect(peer);
                return Err(RequestError::NotSent(
                    "NIXL notification could not be sent".into(),
                ));
            }
            ControlSend::Failed => {
                return Err(RequestError::NotSent(
                    "NIXL notification could not be sent".into(),
                ))
            }
        }
        let sent = Instant::now();
        pending.sent.set(Some(sent));
        if !awaited.is_session_reply() {
            let known = self.state(peer);
            if !known.watching.get() {
                known.watching.set(true);
                let c = self.clone();
                let peer = peer.to_owned();
                i.rt.spawn_local(async move { c.watchdog(peer).await });
            }
        }
        let got = match timeout.and_then(|t| sent.checked_add(t)) {
            Some(end) => tokio::time::timeout_at(tokio::time::Instant::from_std(end), rx)
                .await
                .map_err(|_| RequestError::NoReply("timed out".into()))?,
            None => rx.await,
        };
        got.map_err(|_| RequestError::NoReply("peer gone or closing".into()))
    }

    /// The peer's current metadata and instance once its HELLO succeeded.
    async fn ready(&self, peer: &str) -> Result<(TransferMetadata, Rc<str>), RequestError> {
        let i = &self.0;
        loop {
            let md = match i.pool.peer_metadata(peer) {
                Some(md) if !i.stopped.get() => md,
                _ => {
                    return Err(RequestError::NotSent(
                        "no transfer metadata of the peer (it has not called register_memory)"
                            .into(),
                    ))
                }
            };
            let known = self.state(peer);
            let phase = known.phase.get();
            // Announced again, perhaps by a new incarnation: say HELLO again.
            if !matches!(phase, Phase::None | Phase::Hello) && *known.blob.borrow() != md.blob {
                known.phase.set(Phase::None);
            }
            if known.phase.get() == Phase::Gone {
                if known.retry_at.get().is_some_and(|t| Instant::now() < t) {
                    return Err(RequestError::NotSent("the peer is gone".into()));
                }
                known.phase.set(Phase::None);
            }
            match known.phase.get() {
                Phase::Ready => {
                    let inst = known.instance.borrow().clone();
                    return Ok((md, inst));
                }
                Phase::Unusable => {
                    return Err(RequestError::NotSent(known.reason.borrow().clone()));
                }
                Phase::None | Phase::Gone => {
                    known.phase.set(Phase::Hello);
                    *known.blob.borrow_mut() = md.blob.clone();
                    // The handshake belongs to the peer, not to the caller that happened to
                    // start it: callers come and go (cancelled requests) while its deadline
                    // runs on.
                    let c = self.clone();
                    let peer = peer.to_owned();
                    let epoch = known.epoch.get();
                    i.rt.spawn_local(async move { c.hello(&peer, md, epoch).await });
                    known.changed.notified().await;
                }
                Phase::Hello => known.changed.notified().await,
            }
        }
    }

    /// The handshake with `peer`, run as a task of its own (see [`Control::ready`]). It ends
    /// with the phase `Ready`, `Unusable` or `Gone`, or with whoever declared the peer gone
    /// or removed meanwhile (`epoch` differs); the waiters are woken in every case.
    async fn hello(&self, peer: &str, md: TransferMetadata, epoch: u64) {
        let i = &self.0;
        let known = self.state(peer);
        let deadline = after(i.cfg.ping_timeout);
        let mut reply = None;
        let mut failure = String::new();
        // The peer cannot answer before it knows our metadata, which discovery may announce
        // to it a moment after ours: say HELLO again until the deadline.
        while reply.is_none() && failure.is_empty() {
            let left = deadline.saturating_duration_since(Instant::now());
            let t = left.clamp(Duration::from_millis(1), HELLO_RETRY);
            let r = self
                .exchange(
                    peer,
                    &md,
                    Opcode::HelloReply,
                    Rc::from(""),
                    Some(t),
                    |out, head| wire::encode_hello(out, head, peer),
                )
                .await;
            match r {
                Ok(r) => reply = Some(r),
                Err(e) => {
                    if known.epoch.get() != epoch {
                        return; // removed, or gone for another reason
                    }
                    if matches!(e, RequestError::NotSent(_)) || Instant::now() >= deadline {
                        failure = e.to_string();
                    }
                }
            }
        }
        let Some(reply) = reply else {
            if !i.stopped.get() {
                self.gone(peer, &format!("HELLO failed: {failure}"), true);
            }
            return;
        };
        if known.epoch.get() == epoch && known.phase.get() == Phase::Hello {
            let fail = |reason: String| {
                tracing::warn!("{reason}");
                known.phase.set(Phase::Unusable);
                *known.reason.borrow_mut() = reason;
            };
            if reply.hello == HelloStatus::VersionMismatch || reply.version != i.cfg.version {
                fail(format!(
                    "peer {peer} runs protocol v{}, this node v{}{}",
                    reply.version,
                    i.cfg.version,
                    if reply.version > i.cfg.version {
                        ": upgrade this node"
                    } else {
                        ": the peer has to be upgraded"
                    }
                ));
            } else if reply.hello != HelloStatus::Ok || reply.sender != peer {
                fail(format!(
                    "peer {peer} is the node {} or refused the name {peer}",
                    reply.sender
                ));
            } else {
                known.phase.set(Phase::Ready);
                known.reported.set(false);
                let previous = std::mem::replace(
                    &mut *known.instance.borrow_mut(),
                    Rc::from(reply.instance.as_str()),
                );
                if !previous.is_empty() && *previous != *reply.instance {
                    // The peer restarted: nothing from the new incarnation can answer the
                    // requests sent to the old one.
                    self.fail_stale(peer, &reply.instance);
                }
            }
        }
        known.changed.notify_waiters();
    }

    /// Fail the requests to `peer` addressed to an incarnation other than `current`, as a
    /// lost connection would (the callers see "no reply"). The HELLO exchange itself (no
    /// instance yet) stays.
    fn fail_stale(&self, peer: &str, current: &str) {
        let stale: Vec<_> = self
            .0
            .pending
            .borrow()
            .values()
            .filter(|p| p.peer == peer && !p.instance.is_empty() && *p.instance != *current)
            .cloned()
            .collect();
        for p in stale {
            p.tx.borrow_mut().take();
        }
    }

    /// PING peers whose watched requests are silent; a missing PONG makes the peer gone.
    async fn watchdog(&self, peer: String) {
        let i = &self.0;
        let known = self.state(&peer);
        let mut last: Option<Instant> = None;
        while !i.stopped.get() {
            // Due when the oldest request is unanswered for ping_after, and ping_after
            // after a PING.
            let current = known.instance.borrow().clone();
            let oldest = i
                .pending
                .borrow()
                .values()
                .filter(|p| p.is_watched(&peer, &current))
                .filter_map(|p| p.sent.get())
                .min();
            let Some(oldest) = oldest else { break };
            let mut due = oldest + i.cfg.ping_after;
            if let Some(l) = last {
                due = due.max(l + i.cfg.ping_after);
            }
            if Instant::now() < due {
                let _ = timeout_at(due.into(), known.watch.notified()).await;
                continue;
            }
            last = Some(Instant::now());
            let Some(md) = i.pool.peer_metadata(&peer) else {
                self.gone(&peer, "no answer to PING: no transfer metadata", true);
                break;
            };
            let inst = known.instance.borrow().clone();
            let r = self
                .exchange(
                    &peer,
                    &md,
                    Opcode::Pong,
                    inst.clone(),
                    Some(i.cfg.ping_timeout),
                    wire::encode_ping,
                )
                .await;
            if let Err(e) = r {
                if *known.instance.borrow() != inst {
                    continue; // the peer restarted meanwhile: that PING was for the old one
                }
                self.gone(&peer, &format!("no answer to PING: {e}"), true);
                break;
            }
        }
        known.watching.set(false);
    }

    // ---- requests ------------------------------------------------------------------------

    /// Send a request to `peer` once its HELLO succeeded and await the reply with opcode
    /// `reply`. `encode` writes the message; it gets the header and the peer's instance (the
    /// target the owner checks). `timeout` bounds the wait for the reply (`None`: no limit).
    /// The typed layer ([`super::rpc_client`]) builds the message and checks the reply.
    pub(super) async fn call<F>(
        &self,
        peer: &str,
        reply: Opcode,
        timeout: Option<Duration>,
        encode: F,
    ) -> Result<RawReply, RequestError>
    where
        F: FnOnce(&mut Vec<u8>, &Header<'_>, &str) -> Result<(), WireError>,
    {
        self.call_from(peer, reply, timeout, encode)
            .await
            .map(|(r, _)| r)
    }

    /// [`Self::call`] that also returns the incarnation that answered (the one addressed:
    /// an answer of another incarnation is not matched to the request).
    pub(super) async fn call_from<F>(
        &self,
        peer: &str,
        reply: Opcode,
        timeout: Option<Duration>,
        encode: F,
    ) -> Result<(RawReply, String), RequestError>
    where
        F: FnOnce(&mut Vec<u8>, &Header<'_>, &str) -> Result<(), WireError>,
    {
        let (md, inst) = self.ready(peer).await?;
        let target = inst.clone();
        let r = self
            .exchange(peer, &md, reply, inst, timeout, |out, head| {
                encode(out, head, &target)
            })
            .await?;
        Ok((r.reply, r.instance))
    }

    // ---- receiving -----------------------------------------------------------------------

    fn on_message(&self, from: &str, bytes: &[u8]) {
        let i = &self.0;
        let Some(msg) = wire::decode(bytes, i.cfg.version) else {
            tracing::warn!(from, "malformed NIXL peer message dropped");
            return;
        };
        let head = msg.head;
        // The transport names the sender: a message cannot claim to come from another agent.
        if i.stopped.get()
            || i.dispatcher.borrow().is_none()
            || !from_matches(from, head.sender, head.instance)
        {
            tracing::warn!(from, "NIXL peer message from an unexpected sender dropped");
            return;
        }
        let mk = |hello, reply| Reply {
            version: head.version,
            sender: head.sender.to_owned(),
            instance: head.instance.to_owned(),
            hello,
            reply,
        };
        match msg.body {
            Body::Undecoded => {}
            Body::Hello { target } => self.serve_hello(&head, target),
            Body::HelloReply(s) => self.complete(&head, mk(s, RawReply::default())),
            Body::Pong => self.complete(&head, mk(HelloStatus::Ok, RawReply::default())),
            Body::Ping => {
                let mut out = Vec::with_capacity(64);
                if wire::encode_pong(&mut out, &self.own(head.id)).is_ok() {
                    self.spawn_answer(head.sender.to_owned(), out);
                }
            }
            // Requests and answers of the services built on the session: the session layer
            // does not tell them apart.
            body => {
                if let Some(r) = body.raw_reply() {
                    self.complete(&head, mk(HelloStatus::Ok, r));
                } else if body.is_request() {
                    self.admit(&head, body);
                }
            }
        }
    }

    fn own(&self, id: u64) -> Header<'_> {
        Header {
            version: self.0.cfg.version,
            code: Opcode::Ping,
            id,
            sender: &self.0.name,
            instance: &self.0.incarnation,
        }
    }

    /// Match a reply to its pending request (id, expected opcode, sender, instance).
    fn complete(&self, head: &Header<'_>, reply: Reply) {
        let Some(p) = self.0.pending.borrow().get(&head.id).cloned() else {
            return;
        };
        if (p.peer != head.sender && head.code != Opcode::HelloReply)
            || p.reply != head.code
            || (!p.instance.is_empty() && *p.instance != *head.instance)
        {
            return; // late, unknown or from another incarnation
        }
        let tx = p.tx.borrow_mut().take();
        if let Some(tx) = tx {
            let _ = tx.send(reply);
        }
    }

    fn serve_hello(&self, head: &Header<'_>, target: &str) {
        let i = &self.0;
        let mut status = HelloStatus::Ok;
        if head.version != i.cfg.version {
            status = HelloStatus::VersionMismatch;
            if head.version > i.cfg.version {
                tracing::warn!(
                    "peer {} runs protocol v{}, this node v{}: upgrade this node",
                    head.sender,
                    head.version,
                    i.cfg.version
                );
            }
        } else if target != i.name {
            status = HelloStatus::WrongName;
            tracing::warn!(
                "peer {} expected the node {target}, this is {}",
                head.sender,
                i.name
            );
        }
        let mut out = Vec::with_capacity(64);
        if wire::encode_hello_reply(&mut out, &self.own(head.id), status).is_ok() {
            self.spawn_answer(head.sender.to_owned(), out);
        }
    }

    /// Admission of a request: wrong incarnation -> NOT_READY, over the limit -> BUSY. Only
    /// then is the request converted to owned values (by the dispatcher) and served.
    fn admit(&self, head: &Header<'_>, request: Body<'_>) {
        let i = &self.0;
        let Some(code) = head.code.reply() else {
            return;
        };
        let early = if request.request_target() != Some(i.incarnation.as_str()) {
            Some(PeerStatus::NotReady) // meant for another incarnation
        } else if i.serving.get() >= MAX_SERVED_REQUESTS {
            Some(PeerStatus::Busy)
        } else {
            None
        };
        let sender = head.sender.to_owned();
        if let Some(status) = early {
            let mut out = Vec::with_capacity(64);
            if wire::encode_reply(&mut out, &self.own(head.id), code, status, &[]).is_ok() {
                self.spawn_answer(sender, out);
            }
            return;
        }
        let Some(dispatcher) = i.dispatcher.borrow().clone() else {
            return;
        };
        let Some(accepted) = dispatcher.accept(head.sender, request) else {
            return;
        };
        i.serving.set(i.serving.get() + 1);
        let scope = ServingScope(self.clone());
        let c = self.clone();
        let id = head.id;
        let instance = head.instance.to_owned();
        i.rt.spawn_tracked(async move {
            let _scope = scope;
            c.serve(sender, instance, id, accepted).await;
        });
    }

    /// Whether the directory metadata of `peer` belongs to the incarnation `instance` that
    /// sent the request (the transport names the NIXL agent `name@incarnation`). A request of
    /// an older incarnation must not be served against the metadata of the restarted agent.
    ///
    /// The metadata import is bounded by `deadline` (the request's owner deadline); `None`
    /// is returned if it expired first.
    async fn directory_is(
        &self,
        peer: &str,
        instance: &str,
        deadline: Option<tokio::time::Instant>,
    ) -> Option<bool> {
        let Some(md) = self.0.pool.peer_metadata(peer) else {
            return Some(false);
        };
        let expected = format!("{peer}@{instance}");
        let d = deadline.map(tokio::time::Instant::into_std);
        let fresh =
            d.is_none_or(|d| tokio::time::Instant::now() < tokio::time::Instant::from_std(d));
        if !fresh {
            return None;
        }
        match self.0.transfer.agent_of(peer, &md, d).await {
            Some(a) => Some(a == expected),
            None if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) => None,
            None => Some(false),
        }
    }

    /// Serve an admitted request. Order matters for incarnation safety: the requester's
    /// metadata must belong to the incarnation that sent the request before the handler
    /// runs, and again before the reply goes out.
    async fn serve(&self, sender: String, instance: String, id: u64, accepted: Accepted) {
        let code = accepted.reply_opcode();
        let deadline = accepted.deadline();
        match self.directory_is(&sender, &instance, deadline).await {
            Some(true) => {}
            Some(false) => {
                tracing::warn!(peer = %sender, "request of a previous incarnation dropped");
                return;
            }
            None => {
                // The owner deadline expired before the requester's metadata was usable:
                // nothing was transferred. Tell the requester it can stop waiting.
                tracing::warn!(peer = %sender, "request expired before its metadata import");
                let mut out = Vec::with_capacity(64);
                if wire::encode_reply(&mut out, &self.own(id), code, PeerStatus::NotReady, &[])
                    .is_ok()
                {
                    self.answer(&sender, &out).await;
                }
                return;
            }
        }
        let reply = accepted.run().await;
        let mut out = Vec::with_capacity(32 + reply.results.len());
        let head = self.own(id);
        let encoded = match &reply.disks {
            Some(report) => wire::encode_disk_stats_reply(&mut out, &head, report),
            None => wire::encode_reply(&mut out, &head, code, reply.status, &reply.results),
        };
        if encoded.is_err() {
            let _ = wire::encode_reply(&mut out, &head, code, PeerStatus::IoError, &[]);
        }
        // The slot is held until here: bound the wait, counted from now. NOT from the owner
        // deadline: the handler has just answered at (or after) it, and a reply dropped for
        // that reason reaches the requester as "no reply" (`Uncertain`), which retires its
        // staging slot / quarantines its buffers for good. The requester's own timeout ends
        // its wait when the reply is dropped.
        let bound = reply_deadline(self.0.cfg.ping_timeout);
        match self.directory_is(&sender, &instance, Some(bound)).await {
            Some(true) => {}
            Some(false) => return, // the requester restarted meanwhile: its new metadata is not the target
            None => {
                tracing::warn!(peer = %sender, "reply dropped: the requester's metadata was not usable in time");
                return;
            }
        }
        self.answer(&sender, &out).await;
    }

    fn spawn_answer(&self, peer: String, bytes: Vec<u8>) {
        let c = self.clone();
        self.0
            .rt
            .spawn_local(async move { c.answer(&peer, &bytes).await });
    }

    /// Send `bytes` to `peer` using its directory metadata (dropped without it; the
    /// requester's deadline ends the wait).
    async fn answer(&self, peer: &str, bytes: &[u8]) {
        let md = match self.0.pool.peer_metadata(peer) {
            Some(md) if !self.0.stopped.get() => md,
            _ => {
                tracing::warn!(peer, "no transfer metadata to answer the peer");
                return;
            }
        };
        if self.0.transfer.send_control(peer, &md, bytes, None).await == ControlSend::Disconnected {
            self.suspect(peer);
        }
    }
}

/// The instant `span` from now. A span too large to represent (the configuration is not
/// bounded) is clamped to a far future instead of overflowing.
fn after(span: Duration) -> Instant {
    const FAR: Duration = Duration::from_secs(100 * 365 * 24 * 3600);
    let now = Instant::now();
    now.checked_add(span)
        .or_else(|| now.checked_add(FAR))
        .unwrap_or(now)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pending(peer: &str, reply: Opcode, instance: &str) -> Pending {
        Pending {
            peer: peer.to_owned(),
            reply,
            instance: Rc::from(instance),
            sent: Cell::new(None),
            tx: RefCell::new(None),
        }
    }

    #[test]
    fn reply_bound_is_counted_from_now_not_from_the_owner_deadline() {
        let cap = Duration::from_secs(2);
        // The handler answers at the owner deadline: the bound must still have `cap` left.
        let owner = tokio::time::Instant::now();
        let bound = reply_deadline(cap);
        assert!(
            bound >= owner + cap,
            "a bound from the owner deadline is already expired"
        );
        assert!(bound <= tokio::time::Instant::now() + cap);
    }

    #[test]
    fn an_unrepresentable_span_is_a_far_future() {
        let now = Instant::now();
        assert!(after(Duration::MAX) > now + Duration::from_secs(365 * 24 * 3600));
        let bound = reply_deadline(Duration::MAX);
        assert!(bound > tokio::time::Instant::now() + Duration::from_secs(365 * 24 * 3600));
        let near = after(Duration::from_secs(3));
        assert!(near > now && near <= Instant::now() + Duration::from_secs(3));
    }

    #[test]
    fn watchdog_ignores_requests_of_an_older_incarnation() {
        let load = |inst| pending("B", Opcode::LoadReply, inst);
        assert!(load("inc-2").is_watched("B", "inc-2"));
        assert!(!load("inc-1").is_watched("B", "inc-2"));
        assert!(!load("inc-2").is_watched("C", "inc-2"));
        // The handshake and PINGs are not watched, whatever their instance.
        assert!(!pending("B", Opcode::HelloReply, "").is_watched("B", "inc-2"));
        assert!(!pending("B", Opcode::Pong, "inc-2").is_watched("B", "inc-2"));
    }
}
