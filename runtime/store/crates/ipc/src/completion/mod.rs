// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ownership handoffs through shared completion storage. See docs/ipc-shared-completion.md.
mod connector;
mod copy;
mod handles;
mod layout;
mod notify;
mod outstanding;
mod peer;
mod record;

pub use connector::ConnectorRecords;
pub use copy::{CopyCancel, CopyReport, CopyWork, ExcludeError, StartedCopy};
pub use handles::{
    Accepted, Assigned, AssignedPoll, Completed, ConnectorPoll, ConnectorWaiting, CopyDone,
    CopyNotSucceeded, CopyPending, CopyPoll, CopySucceeded, DonePoll, PollError, Prepared,
    PublicationError, Quarantined, Ready, Token, TransitionError, WaitingCopy,
};
pub use layout::CompletionMapping;
pub use notify::Taken;
pub use outstanding::Outstanding;
pub use peer::PeerRecords;

use nixl_store_types::internal::BufferGrantError;

#[derive(Debug, thiserror::Error)]
pub enum CompletionError {
    #[error("invalid or unsupported completion layout")]
    LayoutNotSupported,
    #[error("completion header does not match the negotiated layout")]
    HeaderMismatch,
    #[error("record index {index} is outside capacity {capacity}")]
    IndexOutOfRange { index: u32, capacity: u32 },
    #[error("record index already has an active assignment")]
    RecordInUse,
    #[error("stale or mismatched assignment")]
    AssignmentMismatch,
    #[error("illegal completion transition")]
    Transition,
    #[error("unknown or inconsistent completion encoding")]
    Encoding,
    #[error("GET terminal length {terminal} differs from grant length {grant}")]
    GetLengthMismatch { grant: u64, terminal: u64 },
    #[error(transparent)]
    Grant(#[from] BufferGrantError),
    #[error("application buffer holds {available} bytes but copy needs {required}")]
    ApplicationBufferTooSmall { required: u64, available: u64 },
    #[error("invalid directed eventfd descriptor")]
    NotificationDescriptor,
    #[error("assignment counter exhausted")]
    Exhausted,
    #[error("peer changed a record state while the connector held its turn")]
    PeerOutOfTurn,
    #[error("attachment closed after a peer protocol violation")]
    AttachmentClosed,
    #[error("terminal status contradicts the copy outcome")]
    TerminalNotAllowed,
    #[error(transparent)]
    Memfd(#[from] crate::MemfdError),
    #[error(transparent)]
    Io(#[from] rustix::io::Errno),
}
