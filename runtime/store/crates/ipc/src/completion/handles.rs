// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{CompletionError, CompletionMapping, CopyCancel, record::decode_buffer};
use nixl_store_types::internal::*;
use std::sync::Arc;

/// A rejected step returns every consumed input for retry or attachment cleanup.
#[derive(Debug)]
pub struct TransitionError<T> {
    pub error: CompletionError,
    pub input: T,
}
impl<T: std::fmt::Debug> std::fmt::Display for TransitionError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}
impl<T: std::fmt::Debug> std::error::Error for TransitionError<T> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}
/// A publishing step can fail before its state change or after it, while notifying.
/// Only Before returns the old inputs. After returns the published phase instead.
#[derive(Debug)]
pub enum PublicationError<I, O> {
    /// Validation failed; nothing was published. Retry with the returned input.
    Before(TransitionError<I>),
    /// The new phase is published and the other role can already read it, but
    /// its wakeup may be lost. This is fatal to the attachment: start attachment
    /// teardown. Keep `published` only to poll it directly during cleanup, not
    /// to wait for a wakeup. The role stays open so that cleanup can poll.
    After {
        error: CompletionError,
        published: O,
    },
}
impl<I, O> From<TransitionError<I>> for PublicationError<I, O> {
    fn from(error: TransitionError<I>) -> Self {
        Self::Before(error)
    }
}
impl<I: std::fmt::Debug, O: std::fmt::Debug> std::fmt::Display for PublicationError<I, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Before(error) => error.fmt(f),
            Self::After { error, .. } => {
                write!(f, "shared state published, notification failed: {error}")
            }
        }
    }
}
impl<I: std::fmt::Debug, O: std::fmt::Debug> std::error::Error for PublicationError<I, O> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Before(error) => &error.error,
            Self::After { error, .. } => error,
        })
    }
}
/// A failed poll. Local misuse returns the token unchanged for a correct retry.
/// A peer violation means the peer published bytes that break the protocol:
/// they are immutable, so retrying cannot help. The role closes, and the token
/// is quarantined for attachment teardown. Closing is local and does not notify
/// the other side: on PeerViolation the caller must start attachment teardown
/// (close the session/socket). ConnectorRecords::begin_cleanup then permits
/// checked cleanup of other tracked tokens; the quarantined token stays unusable.
#[derive(Debug)]
pub enum PollError<T> {
    Local(TransitionError<T>),
    PeerViolation {
        error: CompletionError,
        token: Quarantined<T>,
    },
}
impl<T> PollError<T> {
    pub(super) fn map<U>(self, f: impl FnOnce(T) -> U) -> PollError<U> {
        match self {
            Self::Local(TransitionError { error, input }) => PollError::Local(TransitionError {
                error,
                input: f(input),
            }),
            Self::PeerViolation { error, token } => PollError::PeerViolation {
                error,
                token: Quarantined {
                    assignment: token.assignment,
                    _token: f(token._token),
                },
            },
        }
    }
    pub fn error(&self) -> &CompletionError {
        match self {
            Self::Local(e) => &e.error,
            Self::PeerViolation { error, .. } => error,
        }
    }
}
impl<T: std::fmt::Debug> std::fmt::Display for PollError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Local(e) => e.error.fmt(f),
            Self::PeerViolation { error, .. } => write!(f, "peer protocol violation: {error}"),
        }
    }
}
impl<T: std::fmt::Debug> std::error::Error for PollError<T> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.error())
    }
}

/// A token whose shared record violated the protocol. It cannot be polled,
/// copied or retired again; teardown inspects its assignment directly.
#[derive(Debug)]
#[must_use = "a quarantined token belongs to attachment teardown"]
pub struct Quarantined<T> {
    assignment: Assignment,
    _token: T,
}
impl<T> Quarantined<T> {
    pub fn assignment(&self) -> Assignment {
        self.assignment
    }
}
/// Reads untrusted state published by the other role. The read consumes the
/// token: it returns it only in `Err`, which closes the role and quarantines
/// it, or inside a Waiting reply. Any successful step has already moved the
/// token into the next phase. Local checks belong in `checked` before this read.
pub(super) fn observed<T: Token, R>(
    closed: &mut bool,
    input: T,
    read: impl FnOnce(T) -> Result<R, (CompletionError, T)>,
) -> Result<R, PollError<T>> {
    read(input).map_err(|(error, input)| {
        *closed = true;
        PollError::PeerViolation {
            error,
            token: Quarantined {
                assignment: input.assignment(),
                _token: input,
            },
        }
    })
}
pub(super) fn checked<T, U>(
    input: T,
    check: impl FnOnce(&T) -> Result<U, CompletionError>,
) -> Result<(T, U), TransitionError<T>> {
    match check(&input) {
        Ok(value) => Ok((input, value)),
        Err(error) => Err(TransitionError { error, input }),
    }
}

// One allocation per local assignment keeps tokens and recoverable errors small.
// The same box moves through all phases; no token borrows the whole endpoint.
// Copy gates are preallocated in the connector, one word per record index.
pub(super) struct Core {
    pub map: Arc<CompletionMapping>,
    pub assignment: Assignment,
    pub kind: CompletionKind,
}
impl std::fmt::Debug for Core {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordToken")
            .field("assignment", &self.assignment)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LocalPhase {
    Prepared,
    Assigned,
    Ready,
    CopyPending,
    CopyDone,
    Completed,
    Accepted,
    WaitingCopy,
    PeerCopyDone,
}
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct Active {
    pub assignment: Assignment,
    pub kind: CompletionKind,
    pub phase: LocalPhase,
}
pub(super) fn validate(
    map: &Arc<CompletionMapping>,
    active: &[Option<Active>],
    closed: bool,
    core: &Core,
    phase: LocalPhase,
) -> Result<usize, CompletionError> {
    if closed {
        return Err(CompletionError::AttachmentClosed);
    }
    if !Arc::ptr_eq(map, &core.map) || core.assignment.session != map.session {
        return Err(CompletionError::AssignmentMismatch);
    }
    map.record(core.assignment.index)?;
    let i = core.assignment.index.get() as usize;
    if active[i]
        != Some(Active {
            assignment: core.assignment,
            kind: core.kind,
            phase,
        })
    {
        return Err(CompletionError::AssignmentMismatch);
    }
    Ok(i)
}

mod sealed {
    pub trait Sealed {}
}
/// A record token that can wait for the other role. Sealed: only the phases of
/// this module implement it.
pub trait Token: sealed::Sealed {
    fn assignment(&self) -> Assignment;
}

macro_rules! token {
    ($(#[$meta:meta])* $name:ident $(, $field:ident: $ty:ty)*) => {
        $(#[$meta])*
        #[derive(Debug)]
        #[must_use = "dropping a record token does not return record credit"]
        pub struct $name {
            pub(super) core: Box<Core>,
            $(pub(super) $field: $ty,)*
        }
        impl $name {
            /// Identity for dispatch or correlation; it is not record access permission.
            pub fn assignment(&self) -> Assignment { self.core.assignment }
        }
        impl sealed::Sealed for $name {}
        impl Token for $name {
            fn assignment(&self) -> Assignment { self.core.assignment }
        }
    };
}
token!(/// Unpublished local reservation. Only this token can be abandoned.
    ///
    /// A complete no-copy handoff:
    /// ```no_run
    /// use nixl_store_ipc::completion::{AssignedPoll, ConnectorRecords, PeerRecords};
    /// use nixl_store_types::internal::*;
    /// fn clear(c: &mut ConnectorRecords, p: &mut PeerRecords) -> Result<(), Box<dyn std::error::Error>> {
    ///     let prepared = c.prepare(RecordIndex::new(0), CompletionKind::Clear)?;
    ///     let (assigned, _) = c.dispatch(prepared)?;
    ///     let accepted = p.accept(assigned.assignment(), CompletionKind::Clear)?;
    ///     p.complete_without_buffer(
    ///         accepted,
    ///         EarlyTerminal::Success(CompletionMetadata::None),
    ///     )?;
    ///     let AssignedPoll::Completed(end) = c.poll_assigned(assigned)? else { unreachable!() };
    ///     c.retire(end)?;
    ///     Ok(())
    /// }
    /// ```
    /// A reservation cannot be retired before completion:
    /// ```compile_fail,E0308
    /// use nixl_store_ipc::completion::{ConnectorRecords, Prepared};
    /// fn wrong(c: &mut ConnectorRecords, prepared: Prepared) {
    ///     c.retire(prepared).unwrap();
    /// }
    /// ```
    /// Dispatch consumes the reservation:
    /// ```compile_fail,E0382
    /// use nixl_store_ipc::completion::{ConnectorRecords, Prepared};
    /// fn twice(c: &mut ConnectorRecords, prepared: Prepared) {
    ///     let _ = c.dispatch(prepared).unwrap();
    ///     c.abandon(prepared).unwrap();
    /// }
    /// ```
    Prepared, cancel: Option<CopyCancel>);
token!(
    /// Dispatched request. NSClient owns the shared turn.
    ///
    /// Dispatched records cannot be abandoned:
    /// ```compile_fail,E0308
    /// use nixl_store_ipc::completion::{Assigned, ConnectorRecords};
    /// fn wrong(c: &mut ConnectorRecords, assigned: Assigned) {
    ///     c.abandon(assigned).unwrap();
    /// }
    /// ```
    Assigned
);
token!(/// Acquired BufferReady. The grant still needs context validation.
    Ready, buffer: [u8; 40]);
token!(/// Validated work queued locally. The connector retains the shared turn.
    CopyPending, grant: BufferGrant);
token!(/// Ended copy published. NSClient owns the shared turn.
    CopyDone, grant: Option<BufferGrant>, outcome: CopyOutcome);
token!(/// Validated owned terminal snapshot, awaiting explicit retirement.
    Completed, result: CompletionResult);
token!(
    /// Acquired Assigned. NSClient can publish a grant or an early terminal.
    Accepted
);
token!(/// Published grant. The connector owns the shared turn.
    ///
    /// Acquire CopyDone before publishing a terminal:
    /// ```compile_fail,E0308
    /// use nixl_store_ipc::completion::{PeerRecords, WaitingCopy};
    /// use nixl_store_types::internal::StoreTerminal;
    /// fn wrong(p: &mut PeerRecords, waiting: WaitingCopy, result: StoreTerminal) {
    ///     p.complete(waiting, result).unwrap();
    /// }
    /// ```
    WaitingCopy, grant: BufferGrant);
token!(/// Acquired CopyDone with a successful copy. NSClient reports the store side.
    ///
    /// A failed or unstarted copy can only be released, never completed:
    /// ```compile_fail,E0308
    /// use nixl_store_ipc::completion::{CopyNotSucceeded, PeerRecords};
    /// use nixl_store_types::internal::StoreTerminal;
    /// fn wrong(p: &mut PeerRecords, failed: CopyNotSucceeded) {
    ///     p.complete(failed, StoreTerminal::Cancelled).unwrap();
    /// }
    /// ```
    CopySucceeded, grant: BufferGrant);
token!(/// Acquired CopyDone with a failed or unstarted copy. The connector owns that
    /// result; NSClient can only release, or cancel an unstarted copy.
    CopyNotSucceeded, grant: BufferGrant, outcome: CopyOutcome);

impl Ready {
    pub fn grant(&self) -> Result<BufferGrant, CompletionError> {
        decode_buffer(self.buffer)
    }
}
impl Completed {
    pub fn result(&self) -> CompletionResult {
        self.result
    }
}
impl CopySucceeded {
    pub fn grant(&self) -> BufferGrant {
        self.grant
    }
}
impl CopyNotSucceeded {
    pub fn grant(&self) -> BufferGrant {
        self.grant
    }
    pub fn outcome(&self) -> CopyOutcome {
        self.outcome
    }
}
#[derive(Debug)]
pub enum AssignedPoll {
    Waiting(Assigned),
    Ready(Ready),
    Completed(Completed),
}
/// Either connector token that waits for NSClient, for one `Outstanding` slab.
#[derive(Debug)]
pub enum ConnectorWaiting {
    Assigned(Assigned),
    CopyDone(CopyDone),
}
impl sealed::Sealed for ConnectorWaiting {}
impl Token for ConnectorWaiting {
    fn assignment(&self) -> Assignment {
        match self {
            Self::Assigned(t) => t.assignment(),
            Self::CopyDone(t) => t.assignment(),
        }
    }
}
impl From<Assigned> for ConnectorWaiting {
    fn from(t: Assigned) -> Self {
        Self::Assigned(t)
    }
}
impl From<CopyDone> for ConnectorWaiting {
    fn from(t: CopyDone) -> Self {
        Self::CopyDone(t)
    }
}
#[derive(Debug)]
pub enum ConnectorPoll {
    Waiting(ConnectorWaiting),
    Ready(Ready),
    Completed(Completed),
}
#[derive(Debug)]
pub enum DonePoll {
    Waiting(CopyDone),
    Completed(Completed),
}
#[derive(Debug)]
pub enum CopyPoll {
    Waiting(WaitingCopy),
    Succeeded(CopySucceeded),
    NotSucceeded(CopyNotSucceeded),
}
