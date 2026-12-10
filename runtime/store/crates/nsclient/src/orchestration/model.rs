// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operation identity, the copy report and operation results.
//!
//! The IPC records carry the requests and buffers. These types add what the
//! core needs on top of them: an operation key, the copy report with its
//! never-started case, and the terminal result.

use nixl_store_types::internal::{
    ClearRpcError, CommitError, CopyError, IpcOperationId, IpcSessionId, SizeQueryRpcError,
    SlotBufferRef, StableMetadataQueryRpcError, StartGetError, StartPutError, TransferError,
};

/// Identity of one connector operation inside the NSClient.
///
/// The connector mints the operation id, and the session scopes it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct OperationRef {
    session_id: IpcSessionId,
    operation_id: IpcOperationId,
}

impl OperationRef {
    /// Names `operation_id` within `session_id`.
    pub const fn new(session_id: IpcSessionId, operation_id: IpcOperationId) -> Self {
        Self {
            session_id,
            operation_id,
        }
    }

    /// Returns the session that started the operation.
    pub const fn session_id(self) -> IpcSessionId {
        self.session_id
    }

    /// Returns the connector-minted operation id.
    pub const fn operation_id(self) -> IpcOperationId {
        self.operation_id
    }
}

/// The connector's report on its copy.
///
/// `NotStarted` proves the connector never touched, and never will touch, the
/// published buffer. `ConnectorExited` proves only that it no longer does.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CopyOutcome {
    /// The copy finished.
    Success,
    /// The copy failed.
    Failed(CopyError),
    /// The copy never started.
    NotStarted,
    /// The connector process exited, so it no longer touches the buffer. The
    /// copy may have run partly. The frontend reports it for each buffer still
    /// published when it has proof of the exit.
    ConnectorExited,
}

impl CopyOutcome {
    /// Returns the operation result this report ends the operation with, or
    /// `None` when the copy finished and the operation goes on.
    pub const fn failure(self) -> Option<Outcome> {
        match self {
            Self::Success => None,
            Self::Failed(error) => Some(Outcome::CopyFailed(error)),
            Self::NotStarted => Some(Outcome::CopyNotStarted),
            // The session has ended, so no caller sees the result.
            Self::ConnectorExited => Some(Outcome::Aborted),
        }
    }
}

/// The one terminal result of an operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    /// PUT: the value is committed at `placement`.
    Stored(SlotBufferRef),
    /// GET: `value_length` bytes were copied into the caller's buffer.
    Read(u64),
    /// Clear: the key is removed.
    Cleared,
    /// Size query: the key's value is this many bytes long.
    Size(u64),
    /// PUT: the Manager refused the put.
    PutRejected(StartPutError),
    /// GET: the Manager could not resolve the key.
    GetRejected(StartGetError),
    /// Clear: the Manager refused the clear.
    ClearRejected(ClearRpcError),
    /// Size query: the Manager could not answer it.
    SizeQueryRejected(SizeQueryRpcError),
    /// GET: the caller's buffer cannot hold the value.
    BufferTooSmall(u64),
    /// The value is larger than the staging capacity.
    ValueTooLarge,
    /// No staging became free before the staging-wait deadline.
    StagingExhausted,
    /// The connector's copy failed.
    CopyFailed(CopyError),
    /// The connector never copied.
    CopyNotStarted,
    /// The transfer to or from the Manager-placed slot failed.
    TransferFailed(TransferError),
    /// The slot belongs to a segment epoch that is no longer registered.
    StalePlacement,
    /// The Manager could not supply the slot's segment transfer metadata.
    PeerMetadataUnavailable(StableMetadataQueryRpcError),
    /// PUT: the Manager refused the commit.
    CommitRejected(CommitError),
    /// PUT: the Manager cancelled the put, for example because of a racing clear.
    Cancelled,
    /// The operation's session ended before it finished.
    Aborted,
    /// The Manager RPC session ended or was replaced before the operation
    /// finished. Whether a PUT's commit took effect is unknown. Queue saturation
    /// alone does not produce this outcome.
    ManagerSessionLost,
}
