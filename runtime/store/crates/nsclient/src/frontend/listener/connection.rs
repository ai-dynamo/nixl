// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One connection: the attachment handshake, the decision after Hello, and
//! the session from its start to its end. See `docs/nsclient-ipc-frontend.md`,
//! sections "Handshakes", "Decision after Hello" and "Session start".
//!
//! The connection task is what the specification calls a handshake task: the
//! handshake runs as a blocking task of it, and after Attached the connection
//! task also waits until the session task has ended.

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::time::Instant;

use nixl_store_ipc::SealedMemfd;
use nixl_store_ipc::attach::{
    AttachRejection, AttachRequest, ClientAttachment, HandshakeError, accept,
};
use nixl_store_ipc::completion::{CompletionError, CompletionMapping, PeerRecords};
use nixl_store_types::internal::IpcRegionInfo;
use tokio::sync::OwnedSemaphorePermit;

use super::{Context, Refusal};
use crate::frontend::driver::spawn_session;

/// Why a handshake ended without an attachment.
#[derive(Debug, thiserror::Error)]
enum Failure {
    #[error(transparent)]
    Handshake(#[from] HandshakeError),
    #[error("the handshake deadline lies beyond the range of the clock")]
    Deadline,
    #[error("refused: {0}")]
    Refused(Refusal),
    #[error("refused: creating the completion records failed: {0}")]
    Records(CompletionError),
}

/// An attached connector, with its session's slot.
struct Attached {
    attachment: ClientAttachment,
    records: PeerRecords,
    slot: OwnedSemaphorePermit,
}

/// Serves one accepted connection: runs the blocking handshake on a blocking
/// thread under the handshake permit `permit`, then starts the session and
/// waits until its task has ended. Holds the session's slot until then.
pub(super) async fn run(
    context: Arc<Context>,
    stream: tokio::net::UnixStream,
    permit: OwnedSemaphorePermit,
) {
    let peer = stream.peer_cred().ok();
    let stream = match stream.into_std() {
        Ok(stream) => stream,
        Err(error) => {
            tracing::debug!(peer_cred = ?peer, %error, "connector socket could not be set up");
            return;
        }
    };
    let in_flight = match context.state.register(&stream) {
        Ok(Some(in_flight)) => in_flight,
        Ok(None) => {
            tracing::debug!(
                peer_cred = ?peer,
                "connector turned away; the listener is shutting down"
            );
            return;
        }
        // Cloning the descriptor failed: NSClient is short of descriptors.
        Err(error) => {
            tracing::warn!(peer_cred = ?peer, %error, "connector socket could not be registered");
            return;
        }
    };
    let blocking = Arc::clone(&context);
    let negotiated = tokio::task::spawn_blocking(move || negotiate(&blocking, stream)).await;
    // The handshake has ended: release what it held.
    drop(in_flight);
    drop(permit);
    let Attached {
        attachment,
        records,
        slot,
    } = match negotiated {
        Ok(Ok(attached)) => attached,
        // NSClient ran out of resources or has a bad configuration, which
        // is not the peer's fault.
        Ok(Err(error @ (Failure::Records(_) | Failure::Deadline))) => {
            tracing::warn!(peer_cred = ?peer, %error, "connector handshake failed on NSClient's side");
            return;
        }
        // Expected during shutdown, and a connector at the session limit may
        // retry until a slot frees, so a warning each time would be noise.
        Ok(Err(error @ Failure::Refused(Refusal::ShuttingDown | Refusal::SessionLimit))) => {
            tracing::debug!(
                peer_cred = ?peer,
                %error,
                "connector refused while shutting down or at the session limit"
            );
            return;
        }
        // Warn on every other refusal, such as session IDs running out, and
        // when a connector fails the protocol version, namespace, or peer
        // admission checks.
        Ok(Err(
            error @ (Failure::Refused(_)
            | Failure::Handshake(
                HandshakeError::VersionMismatch { .. }
                | HandshakeError::Namespace(_)
                | HandshakeError::PeerNotAdmitted(_),
            )),
        )) => {
            tracing::warn!(peer_cred = ?peer, %error, "connector refused");
            return;
        }
        Ok(Err(error)) => {
            tracing::debug!(peer_cred = ?peer, %error, "connector handshake failed");
            return;
        }
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        // Only the runtime's shutdown cancels the blocking task.
        Err(_) => return,
    };
    let session = attachment.session;
    let spawned = spawn_session(
        Arc::clone(&context.orchestrator),
        Arc::clone(&context.replies),
        attachment,
        records,
        context.limits,
    );
    let mut handle = match spawned {
        Ok(handle) => handle,
        Err(error) => {
            tracing::warn!(ipc_session = session.get(), %error, "connector session did not start");
            return;
        }
    };
    context.state.lock().running.insert(session);
    tokio::select! {
        () = handle.join() => {}
        // Also when the stop began before the session started.
        () = context.state.stopped() => {
            handle.stop();
            handle.join().await;
        }
    }
    context.state.lock().running.remove(&session);
    // The session task has ended: its slot is free.
    drop(slot);
}

/// The blocking handshake: reads Hello, decides, and either rejects or
/// offers and waits for Attached. The deadline covers all of it.
fn negotiate(context: &Context, stream: UnixStream) -> Result<Attached, Failure> {
    let deadline = Instant::now()
        .checked_add(context.config.handshake_deadline)
        .ok_or(Failure::Deadline)?;
    let request = accept(stream, context.limits, deadline)?;
    let (session, slot) = match context.state.reserve() {
        Ok(reserved) => reserved,
        Err(refusal) => return Err(refuse(request, Failure::Refused(refusal))),
    };
    let capacity = request.capacity().min(context.config.max_records.get());
    // SAFETY: each role is mapped once: NSClient's here, used only through its
    // API by the session task, and the connector's once it receives the
    // memfd.
    let records = match unsafe { CompletionMapping::create(session, capacity) } {
        Ok(records) => records,
        Err(error) => {
            drop(slot);
            return Err(refuse(request, Failure::Records(error)));
        }
    };
    let regions: Vec<(IpcRegionInfo, &SealedMemfd)> = context
        .regions
        .regions()
        .iter()
        .map(|(info, memfd)| (*info, memfd))
        .collect();
    let attachment = request.offer(&records, &regions)?;
    Ok(Attached {
        attachment,
        records,
        slot,
    })
}

/// Sends Rejected with `Refused` and returns `failure`. The reply is best
/// effort: the handshake fails whether or not the connector learns why.
fn refuse(request: AttachRequest, failure: Failure) -> Failure {
    let _ = request.reject(AttachRejection::Refused);
    failure
}
