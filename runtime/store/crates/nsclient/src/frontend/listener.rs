// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The listener: binds the socket path of NSClient, accepts connectors, runs
//! the attachment handshake with each and starts its session. See
//! `docs/nsclient-ipc-frontend.md`, section "Listener".

use std::collections::{HashMap, HashSet};
use std::io;
use std::net::Shutdown;
use std::num::{NonZeroU32, NonZeroUsize};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use nixl_store_ipc::attach::MAX_REGIONS;
use nixl_store_ipc::{MemfdError, SealedMemfd};
use nixl_store_types::api::IdentifierLimits;
use nixl_store_types::internal::{IpcRegionInfo, IpcRegionKind, IpcSessionId, RegionId};
use socket2::{Domain, SockAddr, Socket, Type};
use tokio::net::UnixListener;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError, watch};
use tokio::task::JoinHandle;

use super::replies::SessionReplies;
use crate::orchestration::Orchestrator;
use crate::{NsClientRuntime, Region, SharedMemory};

mod accept;
mod connection;

/// The session IDs of this process: from 1, never reused, across listeners.
static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

/// The settings of the listener. The config file's `[listener]` table holds
/// the same keys; a key it leaves out keeps its default.
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ListenerConfig {
    /// The time limit of one handshake. A deadline beyond the range of the
    /// clock makes every handshake fail.
    #[serde(deserialize_with = "crate::settings::nonzero_duration")]
    pub handshake_deadline: Duration,
    /// The most handshakes in progress at once. A value above
    /// [`Semaphore::MAX_PERMITS`] counts as that maximum.
    pub max_handshakes: NonZeroUsize,
    /// The most completion records for one attachment.
    pub max_records: NonZeroU32,
}

impl Default for ListenerConfig {
    fn default() -> Self {
        Self {
            handshake_deadline: Duration::from_secs(5),
            max_handshakes: NonZeroUsize::new(64).unwrap(),
            max_records: NonZeroU32::new(16384).unwrap(),
        }
    }
}

/// The shared regions that NSClient offers to every connector, with their
/// memfds.
#[derive(Debug)]
pub struct OfferedRegions(Vec<(IpcRegionInfo, SealedMemfd)>);

impl OfferedRegions {
    /// Offers `regions`, which must fit in one Offer: at most
    /// [`MAX_REGIONS`] regions with distinct IDs, each memfd of its region's
    /// length and no two memfds the same file.
    pub fn new(regions: Vec<(IpcRegionInfo, SealedMemfd)>) -> Result<Self, RegionsError> {
        if regions.len() > MAX_REGIONS {
            return Err(RegionsError::TooMany(regions.len()));
        }
        let mut ids = HashSet::new();
        let mut files = HashMap::new();
        for (info, memfd) in &regions {
            if !ids.insert(info.region_id()) {
                return Err(RegionsError::DuplicateId(info.region_id()));
            }
            if info.length() != memfd.length() {
                return Err(RegionsError::LengthMismatch(info.region_id()));
            }
            let stat = rustix::fs::fstat(memfd).map_err(MemfdError::from)?;
            if let Some(first) = files.insert((stat.st_dev, stat.st_ino), info.region_id()) {
                return Err(RegionsError::SameFile(first, info.region_id()));
            }
        }
        Ok(Self(regions))
    }

    /// Offers the regions of `core` as they are registered now: the staging
    /// region, then each registered Local segment in segment ID order.
    pub fn for_core(core: &NsClientRuntime) -> Result<Self, RegionsError> {
        let offer = |region: &Region<SharedMemory>, kind| {
            let memfd = region.memory().memfd();
            let info = IpcRegionInfo::new(
                region.config().id(),
                kind,
                memfd.length(),
                region.pool_epoch(),
            );
            memfd.try_clone().map(|memfd| (info, memfd))
        };
        let mut regions = vec![offer(core.staging(), IpcRegionKind::Staging)?];
        for segment in core.local_segments() {
            regions.push(offer(segment.region(), IpcRegionKind::Local)?);
        }
        Self::new(regions)
    }

    /// The offered regions, each with its memfd.
    pub fn regions(&self) -> &[(IpcRegionInfo, SealedMemfd)] {
        &self.0
    }
}

/// Why a list of regions cannot be offered.
#[derive(Debug, thiserror::Error)]
pub enum RegionsError {
    #[error("{0} regions are more than one Offer carries ({MAX_REGIONS})")]
    TooMany(usize),
    #[error("region {0:?} is offered twice")]
    DuplicateId(RegionId),
    #[error("the memfd of region {0:?} differs from the region in length")]
    LengthMismatch(RegionId),
    #[error("regions {0:?} and {1:?} have the same memfd file")]
    SameFile(RegionId, RegionId),
    #[error("reading the identity of a region memfd failed: {0}")]
    Memfd(#[from] MemfdError),
}

/// Why the listener did not bind.
#[derive(Debug, thiserror::Error)]
pub enum ListenerError {
    #[error("the socket path {0} is in use by a live listener")]
    InUse(PathBuf),
    #[error("the socket path {0} names a file that is no socket")]
    NotASocket(PathBuf),
    #[error("binding the socket path failed: {0}")]
    Io(#[from] io::Error),
}

/// The socket file that the listener bound, named by its identity.
#[derive(Debug)]
struct BoundPath {
    path: PathBuf,
    dev: u64,
    ino: u64,
    unlinked: bool,
}

impl BoundPath {
    /// Removes the path only if it still names the file that was bound, and
    /// only once: once the file is gone, a newer socket at the path can reuse
    /// its inode number.
    fn unlink(&mut self) {
        if std::mem::replace(&mut self.unlinked, true) {
            return;
        }
        let Ok(meta) = std::fs::symlink_metadata(&self.path) else {
            return;
        };
        if meta.dev() == self.dev && meta.ino() == self.ino {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Binds the socket path of NSClient and starts a session for every connector
/// that attaches.
///
/// Dropping the listener without [`shutdown`](Self::shutdown) starts the
/// same stop and waits for nothing: it unlinks the socket path, cuts every
/// handshake in progress short and stops every session.
#[derive(Debug)]
pub struct IpcListener {
    bound: BoundPath,
    state: Arc<ListenerState>,
    /// The accept task.
    task: JoinHandle<()>,
}

impl IpcListener {
    /// Binds `path` as the socket path rules of the specification require
    /// and starts accepting on the current Tokio runtime, which must be the
    /// orchestrator's.
    pub fn bind(
        path: &Path,
        config: ListenerConfig,
        orchestrator: Arc<Orchestrator>,
        replies: Arc<SessionReplies>,
        regions: OfferedRegions,
        limits: IdentifierLimits,
    ) -> Result<Self, ListenerError> {
        clear_stale_socket(path)?;
        let listener = std::os::unix::net::UnixListener::bind(path)?;
        let meta = match std::fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(error) => {
                let _ = std::fs::remove_file(path);
                return Err(error.into());
            }
        };
        let mut bound = BoundPath {
            path: path.to_path_buf(),
            dev: meta.dev(),
            ino: meta.ino(),
            unlinked: false,
        };
        let socket = listener
            .set_nonblocking(true)
            .and_then(|()| UnixListener::from_std(listener));
        let socket = match socket {
            Ok(socket) => socket,
            Err(error) => {
                bound.unlink();
                return Err(error.into());
            }
        };
        let state = Arc::new(ListenerState::new(orchestrator.max_sessions()));
        let context = Arc::new(Context {
            config,
            orchestrator,
            replies,
            regions,
            limits,
            state: Arc::clone(&state),
        });
        let task = tokio::spawn(accept::accept_loop(socket, context));
        Ok(Self { bound, state, task })
    }

    /// The socket path.
    pub fn path(&self) -> &Path {
        &self.bound.path
    }

    /// The failure signal: set to the error's text when accepting stopped on
    /// an error that a retry cannot fix. The listener then keeps serving the
    /// sessions it started, and keeps ending them. A panic of a task of the
    /// listener sets nothing.
    ///
    /// The receiver can already hold a failure that was set before the
    /// subscription, and `changed()` does not report a value that the
    /// receiver has already seen. The owner waits with
    /// `wait_for(Option::is_some)`, or checks `borrow()` first.
    pub fn failure(&self) -> watch::Receiver<Option<String>> {
        self.state.failure.subscribe()
    }

    /// Stops the listener as the specification's "Listener stop" requires:
    /// stops accepting and unlinks the socket path, cuts every handshake in
    /// progress short, stops every session, and waits up to `grace` for the
    /// accept task, which ends once every connection task has ended, each
    /// after its handshake and its session task. Raises a panic of those
    /// tasks again.
    ///
    /// Leaves the admission of the orchestrator open.
    pub async fn shutdown(mut self, grace: Duration) -> ShutdownOutcome {
        self.state.begin_stop();
        self.bound.unlink();
        match tokio::time::timeout(grace, &mut self.task).await {
            Ok(Ok(())) => ShutdownOutcome::Clean,
            Ok(Err(error)) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
            // Cancelled: only the runtime's shutdown does that, and it says
            // nothing about the sessions.
            Ok(Err(_)) | Err(_) => ShutdownOutcome::TimedOut {
                running: self.state.running(),
            },
        }
    }
}

/// How [`IpcListener::shutdown`] ended.
#[derive(Debug, PartialEq, Eq)]
pub enum ShutdownOutcome {
    /// The accept task, every connection task (the specification's handshake
    /// tasks) and every session task have ended: no task of the listener
    /// holds the orchestrator.
    Clean,
    /// The grace period passed first. `running` lists, sorted, the sessions
    /// that the listener had not yet seen end when the grace period ran out,
    /// for instance because a connector pins a published buffer. The list can
    /// be empty, for instance when only a handshake outlived the grace
    /// period. The listener keeps ending the sessions.
    TimedOut { running: Vec<IpcSessionId> },
}

impl Drop for IpcListener {
    fn drop(&mut self) {
        // Without `shutdown`, the tasks stop as they would there, and nobody
        // waits for them. After `shutdown`, this repeats nothing.
        self.state.begin_stop();
        self.bound.unlink();
    }
}

/// What the listener shares with its tasks. Holds nothing of the
/// orchestrator.
#[derive(Debug)]
struct ListenerState {
    /// One permit per session, held from the decision after Hello until the
    /// session task has ended.
    slots: Arc<Semaphore>,
    failure: watch::Sender<Option<String>>,
    /// Set once by the stop, under the `tracking` lock.
    stop: watch::Sender<bool>,
    tracking: Mutex<Tracking>,
}

/// The handshakes and sessions in progress, for the stop.
#[derive(Debug, Default)]
struct Tracking {
    next_connection: u64,
    /// A clone of the stream of every handshake in progress, by connection.
    handshakes: HashMap<u64, Arc<UnixStream>>,
    /// The sessions whose task has started and not yet ended.
    running: HashSet<IpcSessionId>,
}

/// Why the listener refused a connector after its Hello.
#[derive(Clone, Copy, Debug, thiserror::Error)]
enum Refusal {
    #[error("the listener is shutting down")]
    ShuttingDown,
    #[error("the sessions reach the session limit")]
    SessionLimit,
    #[error("the session IDs are exhausted")]
    SessionIdsExhausted,
}

impl ListenerState {
    fn new(max_sessions: usize) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(max_sessions.min(Semaphore::MAX_PERMITS))),
            failure: watch::Sender::new(None),
            stop: watch::Sender::new(false),
            tracking: Mutex::default(),
        }
    }

    /// Decides after Hello, in the order of the specification: takes a
    /// session slot and assigns a session ID, or says why not.
    fn reserve(&self) -> Result<(IpcSessionId, OwnedSemaphorePermit), Refusal> {
        let slot = match Arc::clone(&self.slots).try_acquire_owned() {
            Ok(slot) => slot,
            // The stop closes the slots.
            Err(TryAcquireError::Closed) => return Err(Refusal::ShuttingDown),
            Err(_) => return Err(Refusal::SessionLimit),
        };
        let session = NEXT_SESSION
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| Refusal::SessionIdsExhausted)?;
        Ok((IpcSessionId::new(session), slot))
    }

    /// The state; a panic under the lock leaves it consistent, since each
    /// change under it is one step: an insert, a removal, a counter
    /// increment, or setting the stop and closing the slots.
    fn lock(&self) -> MutexGuard<'_, Tracking> {
        self.tracking.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sets the stop signal, refuses every later decision after Hello and
    /// cuts every handshake in progress short. Waits for nothing.
    fn begin_stop(&self) {
        let handshakes: Vec<Arc<UnixStream>> = {
            let tracking = self.lock();
            self.stop.send_replace(true);
            self.slots.close();
            tracking.handshakes.values().cloned().collect()
        };
        for stream in handshakes {
            // The blocking handshake fails at once instead of at its deadline.
            let _ = stream.shutdown(Shutdown::Both);
        }
    }

    /// Waits until the stop has begun.
    async fn stopped(&self) {
        // The sender lives as long as `self`, so the wait ends only by the stop.
        let _ = self.stop.subscribe().wait_for(|stop| *stop).await;
    }

    /// Registers a clone of the stream of a handshake that starts, so that
    /// the stop can cut it short. `None` once the stop has begun.
    fn register(self: &Arc<Self>, stream: &UnixStream) -> io::Result<Option<InFlight>> {
        let clone = stream.try_clone()?;
        let mut tracking = self.lock();
        if *self.stop.borrow() {
            return Ok(None);
        }
        let connection = tracking.next_connection;
        tracking.next_connection += 1;
        tracking.handshakes.insert(connection, Arc::new(clone));
        Ok(Some(InFlight {
            state: Arc::clone(self),
            connection,
        }))
    }

    /// The sessions whose task has started and not yet ended, sorted.
    fn running(&self) -> Vec<IpcSessionId> {
        let mut running: Vec<IpcSessionId> = self.lock().running.iter().copied().collect();
        running.sort_by_key(|session| session.get());
        running
    }
}

/// A handshake in progress; unregisters its stream clone on drop.
#[derive(Debug)]
struct InFlight {
    state: Arc<ListenerState>,
    connection: u64,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let clone = self.state.lock().handshakes.remove(&self.connection);
        // Closed after the lock is released.
        drop(clone);
    }
}

/// What the accept task and the connection tasks need, and only they hold:
/// once they have ended, the listener holds nothing of the orchestrator.
struct Context {
    config: ListenerConfig,
    orchestrator: Arc<Orchestrator>,
    replies: Arc<SessionReplies>,
    regions: OfferedRegions,
    limits: IdentifierLimits,
    state: Arc<ListenerState>,
}

impl Context {
    /// Accepting stopped on an error that a retry cannot fix.
    fn accept_failed(&self, error: &io::Error) {
        tracing::error!(%error, "IPC listener stopped accepting connectors");
        self.state.failure.send_replace(Some(error.to_string()));
    }
}

/// Decides what to do with an existing file at `path`: unlinks a stale socket,
/// and fails for a live one, for a file that is no socket and for an unclear
/// state. Does nothing when the path names no file.
fn clear_stale_socket(path: &Path) -> Result<(), ListenerError> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if !meta.file_type().is_socket() {
        return Err(ListenerError::NotASocket(path.to_path_buf()));
    }
    match probe(path) {
        Ok(()) => Err(ListenerError::InUse(path.to_path_buf())),
        Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {
            match std::fs::remove_file(path) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error.into()),
                _ => Ok(()),
            }
        }
        // A full accept queue shows a live listener that is busy.
        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
            Err(ListenerError::InUse(path.to_path_buf()))
        }
        Err(error) => Err(error.into()),
    }
}

/// Connects to `path` without waiting and drops the connection.
fn probe(path: &Path) -> io::Result<()> {
    let socket = Socket::new(Domain::UNIX, Type::STREAM, None)?;
    socket.set_nonblocking(true)?;
    socket.connect(&SockAddr::unix(path)?)
}

#[cfg(test)]
#[path = "listener_tests.rs"]
mod tests;
