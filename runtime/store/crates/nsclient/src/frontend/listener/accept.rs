// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The accept task: accepts connections under the handshake permits, starts
//! a connection task for each and reaps those tasks. See
//! `docs/nsclient-ipc-frontend.md`, section "Handshakes".

use std::io;
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use rustix::io::Errno;
use tokio::net::UnixListener;
use tokio::sync::Semaphore;
use tokio::task::{JoinError, JoinSet};

use super::{Context, connection};

/// The first wait after accept fails for lack of descriptors or memory.
const BACKOFF_FIRST: Duration = Duration::from_millis(5);

/// The longest wait after accept fails; the wait doubles up to this.
const BACKOFF_MAX: Duration = Duration::from_secs(1);

/// Accepts connections until accepting stops on an error that a retry
/// cannot fix, then waits until every connection task has ended. Raises a
/// panic of a connection task again.
///
/// Once the stop has begun, stops accepting at once and waits the same way:
/// each connection task sees the stop by itself.
pub(super) async fn accept_loop(socket: UnixListener, context: Arc<Context>) {
    let mut connections = JoinSet::new();
    tokio::select! {
        () = accept(socket, &context, &mut connections) => {}
        () = context.state.stopped() => {}
    }
    // The socket is closed now.
    while let Some(ended) = connections.join_next().await {
        raise_panic(ended);
    }
}

/// Accepts connections, one handshake permit each, and starts a connection
/// task for each in `connections`, reaping those that end meanwhile. Returns
/// when accept fails with an error that a retry cannot fix.
async fn accept(socket: UnixListener, context: &Arc<Context>, connections: &mut JoinSet<()>) {
    let max = context.config.max_handshakes.get();
    let permits = Arc::new(Semaphore::new(max.min(Semaphore::MAX_PERMITS)));
    let mut backoff = Backoff::default();
    loop {
        let permit = reaping(connections, Arc::clone(&permits).acquire_owned())
            .await
            .expect("the semaphore is never closed");
        match reaping(connections, socket.accept()).await {
            Ok((stream, _)) => {
                backoff.reset();
                connections.spawn(connection::run(Arc::clone(context), stream, permit));
            }
            Err(error) => match after_accept_error(&error) {
                AcceptAction::Retry => {}
                AcceptAction::BackOff => {
                    let wait = backoff.next_wait();
                    tracing::warn!(%error, ?wait, "accepting a connector failed; backing off");
                    reaping(connections, tokio::time::sleep(wait)).await;
                }
                AcceptAction::Stop => {
                    context.accept_failed(&error);
                    return;
                }
            },
        }
    }
}

/// Waits for `future`, and meanwhile reaps the connection tasks that end.
async fn reaping<F: Future>(connections: &mut JoinSet<()>, future: F) -> F::Output {
    let mut future = pin!(future);
    loop {
        tokio::select! {
            output = &mut future => return output,
            // Disabled while no connection task is left.
            Some(ended) = connections.join_next() => raise_panic(ended),
        }
    }
}

/// Raises a panic of a connection task again. Only the runtime's shutdown
/// cancels such a task.
fn raise_panic(ended: Result<(), JoinError>) {
    if let Err(error) = ended
        && error.is_panic()
    {
        std::panic::resume_unwind(error.into_panic());
    }
}

/// What the accept loop does after accept failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum AcceptAction {
    /// Accept again at once.
    Retry,
    /// Wait, then accept again: descriptors or memory ran out.
    BackOff,
    /// Stop accepting.
    Stop,
}

pub(super) fn after_accept_error(error: &io::Error) -> AcceptAction {
    match Errno::from_io_error(error) {
        Some(Errno::CONNABORTED | Errno::INTR) => AcceptAction::Retry,
        Some(Errno::MFILE | Errno::NFILE | Errno::NOBUFS | Errno::NOMEM) => AcceptAction::BackOff,
        _ => AcceptAction::Stop,
    }
}

/// The waits after accept failed for lack of descriptors or memory: from
/// [`BACKOFF_FIRST`], doubling up to [`BACKOFF_MAX`], until an accept
/// succeeds.
#[derive(Debug, Default)]
pub(super) struct Backoff {
    last: Option<Duration>,
}

impl Backoff {
    pub(super) fn next_wait(&mut self) -> Duration {
        let wait = self
            .last
            .map_or(BACKOFF_FIRST, |last| (last * 2).min(BACKOFF_MAX));
        self.last = Some(wait);
        wait
    }

    pub(super) fn reset(&mut self) {
        self.last = None;
    }
}
