// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session task: one Tokio task per attached session, which drives the
//! session core from the socket, the completion records, the orchestrator's
//! replies and the connector's liveness lock. See
//! `docs/nsclient-ipc-frontend.md`, section "Session driver".

use std::fmt::Display;
use std::io;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::time::Duration;

use nixl_store_ipc::attach::ClientAttachment;
use nixl_store_ipc::completion::{PeerRecords, Taken};
use nixl_store_ipc::liveness::{LivenessError, PeerLiveness, PeerState};
use nixl_store_ipc::session::{ChannelError, ConnectorMessage, NsClientChannel, Received};
use nixl_store_types::api::IdentifierLimits;
use nixl_store_types::internal::{IpcOperationId, IpcSessionId};
use tokio::io::Interest;
use tokio::io::unix::AsyncFd;
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::core::{OrchestratorSession, SessionCore, SessionFault};
use super::replies::{ReplyReceiver, SessionReplies};
use super::{LIVENESS_FIRST, LIVENESS_MAX, READ_BUDGET, REPLY_BUDGET};
use crate::orchestration::{AdmissionError, ConnectorReply, Orchestrator};

/// Why a session task did not run.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("the orchestrator did not open the session: {0}")]
    Open(#[source] AdmissionError),
    #[error("a task for this session is already running")]
    AlreadyRegistered,
    #[error("the completion records belong to another session or capacity than the attachment")]
    RecordsMismatch,
    #[error("setting up the session's descriptors failed: {0}")]
    Io(#[from] io::Error),
}

/// The task that serves one session, started by [`spawn_session`].
///
/// Dropping the handle leaves the task running: the session ends only by
/// Detach, a socket end, a protocol fault or [`stop`](Self::stop), and the
/// task ends only once no published buffer remains pinned. The handle has no
/// way to abort the task, since an aborted task could neither close the
/// session nor release its buffers.
#[derive(Debug)]
pub struct SessionHandle {
    stop: Arc<Notify>,
    task: JoinHandle<()>,
    /// Whether a [`join`](Self::join) has returned.
    joined: bool,
}

impl SessionHandle {
    /// Asks the task to end the session, as after a socket end: it shuts the
    /// socket down and closes the session with the orchestrator, then waits
    /// until every published buffer is released before it ends.
    pub fn stop(&self) {
        // Stores a permit if the task is not waiting now.
        self.stop.notify_one();
    }

    /// Whether the task has ended.
    pub fn is_finished(&self) -> bool {
        self.task.is_finished()
    }

    /// Waits until the task ends. A panic of the task is raised again here,
    /// by the first join that sees the end.
    ///
    /// A join after one that returned returns at once. Dropping a join before
    /// it returns leaves the handle as it was: a later join waits again.
    pub async fn join(&mut self) {
        if self.joined {
            return;
        }
        let ended = (&mut self.task).await;
        self.joined = true;
        match ended {
            Ok(()) => {}
            Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
            // The runtime is shutting down; nothing else cancels the task.
            Err(_) => {}
        }
    }
}

/// Starts the task that serves one attached session.
///
/// `records` must be the NSClient role of the completion records offered to
/// `attachment`: the same session and record capacity, else
/// [`SessionError::RecordsMismatch`]. Registers the session's reply queue
/// with `replies`, which must be the orchestrator's connector port, opens the
/// session with the orchestrator and spawns the task on the current Tokio
/// runtime, which must be the orchestrator's. A protocol fault is logged and
/// ends the session; the task then ends once every operation is finished,
/// and unregisters the queue.
pub fn spawn_session(
    orchestrator: Arc<Orchestrator>,
    replies: Arc<SessionReplies>,
    attachment: ClientAttachment,
    records: PeerRecords,
    limits: IdentifierLimits,
) -> Result<SessionHandle, SessionError> {
    let ClientAttachment {
        stream,
        peer_liveness,
        namespace,
        session,
        capacity,
        ..
    } = attachment;
    let mapping = records.mapping();
    if mapping.session() != session || mapping.capacity() != capacity {
        return Err(SessionError::RecordsMismatch);
    }
    // The core and the descriptors first: a failure here leaves nothing to
    // undo, since the core calls the orchestrator only on events.
    let port = OrchestratorSession {
        orchestrator: Arc::clone(&orchestrator),
        session,
    };
    let core = SessionCore::new(port, records, session, namespace.clone(), limits);
    let socket = AsyncFd::with_interest(NsClientChannel::new(stream)?, Interest::READABLE)?;
    let notifications =
        rustix::io::fcntl_dupfd_cloexec(core.notification_fd(), 0).map_err(io::Error::from)?;
    let notifications = AsyncFd::with_interest(notifications, Interest::READABLE)?;
    let receiver = replies
        .register(session)
        .ok_or(SessionError::AlreadyRegistered)?;
    if let Err(error) = orchestrator.open_session(session, namespace, limits) {
        replies.unregister(session);
        return Err(SessionError::Open(error));
    }
    let stop = Arc::new(Notify::new());
    let mut task = SessionTask {
        core,
        session,
        stop: Arc::clone(&stop),
        socket,
        reading: true,
        notifications,
        replies: receiver,
        replies_open: true,
        liveness: peer_liveness,
        next_check: None,
        warned: false,
        batch: Vec::new(),
        reply_batch: Vec::new(),
    };
    let task = tokio::spawn(async move {
        task.run().await;
        replies.unregister(session);
        // Dropping the task closes the socket and the records.
        drop(task);
    });
    Ok(SessionHandle {
        stop,
        task,
        joined: false,
    })
}

/// What a liveness check of the connector means for the pinned buffers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LivenessAction {
    /// The connector exited: no buffer is accessed any more.
    Gone,
    /// The connector may still access its buffers.
    Keep,
    /// The lock is no evidence of an exit: keep the buffers, and log it.
    KeepAndWarn,
}

fn liveness_action(state: Result<PeerState, LivenessError>) -> LivenessAction {
    match state {
        Ok(PeerState::Gone) => LivenessAction::Gone,
        Ok(PeerState::Alive) => LivenessAction::Keep,
        Err(_) => LivenessAction::KeepAndWarn,
    }
}

/// When to check the connector's liveness lock next.
#[derive(Clone, Copy, Debug)]
struct LivenessCheck {
    at: Instant,
    /// The wait before this check.
    wait: Duration,
    /// Armed after the session ended: the waits double from
    /// `LIVENESS_FIRST`. Before, the wait is `LIVENESS_MAX`.
    after_end: bool,
}

impl LivenessCheck {
    fn after(wait: Duration, after_end: bool) -> Self {
        Self {
            at: Instant::now() + wait,
            wait,
            after_end,
        }
    }
}

/// The state of one session task.
struct SessionTask {
    core: SessionCore<OrchestratorSession>,
    session: IpcSessionId,
    /// Notified by [`SessionHandle::stop`].
    stop: Arc<Notify>,
    socket: AsyncFd<NsClientChannel>,
    /// The socket is read until it ends, the session has a fault, or Detach
    /// is accepted.
    reading: bool,
    /// A duplicate of the records' notification eventfd.
    notifications: AsyncFd<OwnedFd>,
    replies: ReplyReceiver,
    replies_open: bool,
    liveness: PeerLiveness,
    /// The next check of the connector's liveness, while a buffer is pinned.
    next_check: Option<LivenessCheck>,
    /// A liveness error was logged.
    warned: bool,
    /// Messages read from the socket, kept to reuse its allocation.
    batch: Vec<ConnectorMessage>,
    /// Replies taken from the queue, kept to reuse its allocation.
    reply_batch: Vec<(IpcOperationId, ConnectorReply)>,
}

impl SessionTask {
    async fn run(&mut self) {
        // Ready records may wait from before the task started.
        self.drain();
        while !self.core.is_finished() {
            self.arm_liveness();
            let watching = !self.core.records_are_closed();
            let check_at = self.next_check.map(|check| check.at);
            tokio::select! {
                read = read(&mut self.socket, &mut self.batch), if self.reading => {
                    self.on_read(read);
                }
                woken = woken(&self.notifications), if watching => match woken {
                    Ok(()) => self.drain(),
                    Err(error) => {
                        // Without the eventfd, copy reports cannot be read.
                        self.core.close_records();
                        self.fault(error);
                    }
                },
                taken = self.replies.recv_many(&mut self.reply_batch, REPLY_BUDGET),
                    if self.replies_open =>
                {
                    // Zero only once the queue is closed and empty.
                    if taken == 0 {
                        self.replies_open = false;
                    }
                    self.on_replies();
                }
                () = sleep_until(check_at), if check_at.is_some() => self.check_liveness(),
                // Once reading stopped, the session has ended: stop has
                // nothing left to do.
                () = self.stop.notified(), if self.reading => self.on_stop(),
                else => {
                    tracing::error!(
                        ipc_session = self.session.get(),
                        "the session cannot progress: its reply queue was removed",
                    );
                    break;
                }
            }
        }
    }

    /// Handles the messages and the result of one socket read.
    fn on_read(&mut self, read: io::Result<Result<Received, ChannelError>>) {
        let mut batch = std::mem::take(&mut self.batch);
        for message in batch.drain(..) {
            // A fault or Detach ends reading; the messages after it are dropped.
            if !self.reading {
                break;
            }
            let handled = match message {
                ConnectorMessage::Requests(requests) => self.core.requests(requests),
                ConnectorMessage::Detach => {
                    self.reading = false;
                    self.core.detach()
                }
            };
            if let Err(fault) = handled {
                self.fault(fault);
            }
        }
        self.batch = batch;
        match read {
            Ok(Ok(Received::More | Received::WouldBlock)) => {}
            // The end of file came before Detach, or after it in the same
            // read; closing the session again after Detach does nothing.
            Ok(Ok(Received::Eof { .. })) => {
                self.reading = false;
                self.core.socket_ended();
            }
            Ok(Err(error)) => self.fault(SessionFault::Channel(error)),
            Err(error) => self.fault(error),
        }
    }

    /// Takes ready records until none remain.
    fn drain(&mut self) {
        loop {
            match self.core.drain_ready() {
                Ok(Taken::More(_)) => {}
                Ok(Taken::Drained(_)) => return,
                Err(fault) => return self.fault(fault),
            }
        }
    }

    /// Ends the session after a fault, and shuts the socket down so that the
    /// connector sees EOF. A fault after the end is only logged.
    /// Passes the replies taken from the queue to the core, in order. A
    /// fault does not stop the batch: the core takes replies after a fault
    /// too, as it would one per wakeup.
    fn on_replies(&mut self) {
        let mut replies = std::mem::take(&mut self.reply_batch);
        for (operation, reply) in replies.drain(..) {
            if let Err(fault) = self.core.reply(operation, reply) {
                self.fault(fault);
            }
        }
        self.reply_batch = replies;
    }

    fn fault(&mut self, error: impl Display) {
        tracing::warn!(
            ipc_session = self.session.get(),
            %error,
            "session fault; the session ends",
        );
        self.end_socket();
    }

    /// Handles [`SessionHandle::stop`]: ends the session as a fault does.
    fn on_stop(&mut self) {
        tracing::info!(
            ipc_session = self.session.get(),
            "connector session stop requested"
        );
        self.end_socket();
    }

    /// Stops reading, closes the session and shuts the socket down.
    fn end_socket(&mut self) {
        self.reading = false;
        self.core.socket_ended();
        // A socket the peer already closed may refuse; nothing is lost then.
        let _ = socket2::SockRef::from(self.socket.get_ref()).shutdown(std::net::Shutdown::Both);
    }

    /// Checks the connector's liveness while a published buffer is pinned:
    /// every `LIVENESS_MAX` while the session is open, and from
    /// `LIVENESS_FIRST` on, doubling, once it ended. Stops when no buffer is
    /// pinned.
    fn arm_liveness(&mut self) {
        if !self.core.has_pinned() {
            self.next_check = None;
            return;
        }
        let ended = self.core.has_ended();
        match self.next_check {
            Some(check) if check.after_end || !ended => {}
            // The first pinned buffer, or the session just ended.
            _ if ended => self.next_check = Some(LivenessCheck::after(LIVENESS_FIRST, true)),
            _ => self.next_check = Some(LivenessCheck::after(LIVENESS_MAX, false)),
        }
    }

    fn check_liveness(&mut self) {
        let Some(check) = self.next_check else {
            return;
        };
        let state = self.liveness.check();
        let error = state.as_ref().err().map(ToString::to_string);
        match liveness_action(state) {
            LivenessAction::Gone => {
                // A copy report published just before the exit keeps its
                // outcome.
                self.drain();
                if !self.core.has_ended() {
                    // A copy of the socket outlives the connector, for
                    // example in a child that fork created.
                    tracing::warn!(
                        ipc_session = self.session.get(),
                        "the connector exited while its socket stayed open; the session ends",
                    );
                    self.end_socket();
                }
                self.core.connector_gone();
                self.next_check = None;
                return;
            }
            LivenessAction::Keep => {}
            LivenessAction::KeepAndWarn => {
                if !std::mem::replace(&mut self.warned, true) {
                    tracing::warn!(
                        ipc_session = self.session.get(),
                        error = error.as_deref().unwrap_or_default(),
                        "the connector's liveness lock is no evidence of its exit; \
                         its buffers stay pinned",
                    );
                }
            }
        }
        let wait = if check.after_end {
            (check.wait * 2).min(LIVENESS_MAX)
        } else {
            LIVENESS_MAX
        };
        self.next_check = Some(LivenessCheck::after(wait, check.after_end));
    }
}

/// Reads the next messages once the socket is readable.
///
/// A read that appended messages returns even if the socket then had no
/// complete frame, so that they are handled before the next wait.
async fn read(
    socket: &mut AsyncFd<NsClientChannel>,
    batch: &mut Vec<ConnectorMessage>,
) -> io::Result<Result<Received, ChannelError>> {
    loop {
        let mut ready = socket.readable_mut().await?;
        let read = ready.try_io(|socket| match socket.get_mut().read(batch, READ_BUDGET) {
            Ok(Received::WouldBlock) if batch.is_empty() => Err(io::ErrorKind::WouldBlock.into()),
            read => Ok(read),
        });
        if let Ok(read) = read {
            return read;
        }
    }
}

/// Waits until the records' eventfd is readable. Clears the readiness before
/// the caller takes the ready records: a wakeup after that take is not lost.
async fn woken(notifications: &AsyncFd<OwnedFd>) -> io::Result<()> {
    notifications.readable().await?.clear_ready();
    Ok(())
}

async fn sleep_until(deadline: Option<Instant>) {
    if let Some(deadline) = deadline {
        tokio::time::sleep_until(deadline).await;
    }
}

#[cfg(test)]
#[path = "driver_tests.rs"]
mod tests;
