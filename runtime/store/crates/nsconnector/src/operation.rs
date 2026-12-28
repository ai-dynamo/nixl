// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::{CompletionResult, buffer::CallerMemory, copy::Payload};
use nixl_store_ipc::{
    completion::{CopyCancel, CopyPending},
    session::Request,
};
use std::{sync::Arc, time::Instant};

/// A failure selected locally. Dispatched work may have affected the store.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum LocalFailure {
    #[error("invalid local input")]
    InvalidInput,
    #[error("key occurs more than once in this logical batch")]
    DuplicateKey,
    #[error("callback cannot submit to or wait for its own attachment")]
    Reentry,
    #[error("callback timed out; dispatched effects may be unknown")]
    CallbackTimeout,
    #[error("a write must contain at least one byte")]
    InvalidValueSize,
    #[error("the buffer grant does not match the requested copy")]
    InvalidGrant,
    #[error("the destination is smaller than the granted value")]
    BufferTooSmall,
    #[error("the admission limit is full")]
    Busy,
    #[error("the session is closed")]
    Closed,
    #[error("an inherited connector or handle cannot be used after fork")]
    PostFork,
    #[error("a blocking call cannot wait for its own coordinator")]
    Reentrant,
    #[error("the peer's operation outcome is unknown")]
    OutcomeUnknown,
    #[error("the peer violated the IPC contract")]
    ProtocolFault,
    #[error("the operation deadline expired; dispatched effects may be unknown")]
    Deadline,
    #[error("the copy worker stopped unexpectedly")]
    WorkerFailed,
}
/// Known destination state, separate from the selected store/session outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GetDisposition {
    Unchanged,
    Copied(u64),
    MayBeModified,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GetResult {
    pub outcome: Result<CompletionResult, LocalFailure>,
    pub disposition: GetDisposition,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ItemResult {
    Peer(CompletionResult),
    Local(LocalFailure),
    Get(GetResult),
}
impl ItemResult {
    pub fn into_result(self) -> Result<CompletionResult, LocalFailure> {
        match self {
            Self::Peer(result) => Ok(result),
            Self::Local(error) => Err(error),
            Self::Get(result) => result.outcome,
        }
    }
    pub fn get_disposition(self) -> Option<GetDisposition> {
        match self {
            Self::Get(result) => Some(result.disposition),
            _ => None,
        }
    }
}
pub(crate) fn item_result(
    request: Request,
    result: ItemResult,
    disposition: GetDisposition,
) -> ItemResult {
    if matches!(request, Request::Get(_)) {
        ItemResult::Get(GetResult {
            outcome: result.into_result(),
            disposition,
        })
    } else {
        result
    }
}
pub(crate) struct PendingCopy {
    pub token: CopyPending,
    pub payload: Payload,
    pub clock: Arc<crate::copy::CallbackClock>,
}
pub(crate) struct ActiveOperation {
    pub slot: crate::batch::Slot,
    pub since: Instant,
    pub request: Request,
    pub memory: Option<CallerMemory>,
    pub cancel: Option<CopyCancel>,
    pub pending: Option<PendingCopy>,
    pub selected: Option<ItemResult>,
    pub disposition: GetDisposition,
    pub callback_start: Option<Instant>,
}
