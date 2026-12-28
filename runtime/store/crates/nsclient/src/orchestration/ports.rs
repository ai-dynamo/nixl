// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The boundaries to the IPC frontend, the Manager communication layer and the
//! transfer engine, the messages they carry, and the bundle of them that shards
//! send to.
//!
//! The internals of the frontend and the Manager layer are out of scope for the
//! orchestration. Every method must return without blocking or awaiting,
//! because shards call them between steps. A message for a session or request
//! that no longer exists is dropped.

use std::sync::Arc;

use nixl_store_types::internal::{
    AbortPutRequest, AbortPutResponse, ClearRequest, ClearResponse, CommitRequest, CommitResponse,
    CompletionKind, CompletionRecord, IpcBufferRef, ObjectId, ReadFenceInstalled,
    ReadFenceResolved, RequestSeq, RpcSessionId, SizeQueryRequest, SizeQueryResponse,
    SlotBufferRef, StableMetadataQueryRequest, StableMetadataQueryResponse, StartGetRequest,
    StartGetResponse, StartPutRequest, StartPutResponse, WriteFailed,
};
use thiserror::Error;

use super::{CompletionCredit, ManagerReplyRoute, OperationRef, Outcome, ResolvedPeer};

/// A message from the core to the connector that owns an operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConnectorReply {
    /// The connector may write the value into this buffer (PUT) and must then
    /// report its copy.
    ToStore(IpcBufferRef),
    /// The connector may read the value out of this buffer (GET) and must then
    /// report its copy.
    FromStore(IpcBufferRef),
    /// The operation is terminal. No further reply follows for it.
    Completed(Outcome),
}

/// A request to the Manager on behalf of an operation.
#[derive(Debug)]
pub enum ManagerRequest {
    /// Asks to admit a write and place its value.
    StartPut(StartPutRequest),
    /// Commits a written value.
    Commit(CommitRequest),
    /// Cancels an admitted write.
    AbortPut(AbortPutRequest),
    /// Asks for the location of a value and takes a read reference on it.
    StartGet(StartGetRequest),
    /// Asks for the transfer metadata of a segment.
    StableMetadataQuery(StableMetadataQueryRequest),
    /// Removes a key.
    Clear(ClearRequest),
    /// Asks for the length of a key's value.
    SizeQuery(SizeQueryRequest),
}

/// The Manager's answer to a [`ManagerRequest`].
#[derive(Clone, Debug)]
pub enum ManagerResponse {
    /// Answer to `StartPut`.
    StartPut(StartPutResponse),
    /// Answer to `Commit`.
    Commit(CommitResponse),
    /// Answer to `AbortPut`.
    AbortPut(AbortPutResponse),
    /// Answer to `StartGet`.
    StartGet(StartGetResponse),
    /// Answer to `StableMetadataQuery`.
    StableMetadataQuery(StableMetadataQueryResponse),
    /// Answer to `Clear`.
    Clear(ClearResponse),
    /// Answer to `SizeQuery`.
    SizeQuery(SizeQueryResponse),
}

/// One remote transfer between a local region and a Manager-placed slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RemoteTransfer {
    /// The local range: a GET reads into it, a PUT writes from it.
    pub local: IpcBufferRef,
    /// The remote slot.
    pub slot: SlotBufferRef,
    /// The validated metadata of the slot's segment.
    pub peer: ResolvedPeer,
}

/// Work for the transfer engine.
///
/// Every plan carries the metadata of its remote segment, so the engine never
/// reads shared state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TransferPlan {
    /// Read a remote slot into staging.
    Read(RemoteTransfer),
    /// Write staging into a remote slot.
    Write(RemoteTransfer),
}

/// The IPC frontend, as the shards see it.
pub trait ConnectorPort: std::fmt::Debug + Send + Sync + 'static {
    /// Sends a message to the connector that owns `operation`.
    fn reply(&self, operation: OperationRef, reply: ConnectorReply);
}

/// A GET completion handed to the Manager layer, which releases the GET's
/// Manager read reference.
#[derive(Debug)]
pub struct PendingCompletion {
    /// The acquisition to release.
    pub record: CompletionRecord,
    /// The credit to drop once the record's delivery is resolved.
    pub credit: CompletionCredit,
}

/// Why RPC capacity could not be reserved or a reserved message was refused.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum EnqueueError {
    /// RPC capacity is unavailable. This is normal before admission; returning
    /// it for an admitted request violates the reservation's capacity guarantee.
    #[error("RPC capacity towards the Manager is exhausted")]
    QueueFull,
    /// The message names an RPC session that is no longer the current one.
    #[error("the message names an RPC session that is no longer current")]
    SessionMismatch,
    /// The connection or communication service has stopped. No message was queued.
    #[error("the Manager communication service is unavailable")]
    Unavailable,
    /// The request cannot be encoded or exceeds the negotiated send limit.
    #[error("the Manager request is invalid")]
    InvalidRequest,
    /// The operation's control requests cannot fit the negotiated send limit.
    #[error("Manager request length {size} exceeds send limit {maximum}")]
    MessageTooLarge { size: usize, maximum: usize },
}

/// Returns the RPC credits an operation of `kind` reserves before admission.
///
/// It is the most requests the operation has in flight at once; sequential
/// exchanges reuse their credits. A PUT, upsert or GET can overlap
/// metadata/abort or WriteFailed/abort. A clear or size query sends one request.
pub fn manager_credits(kind: CompletionKind) -> usize {
    match kind {
        CompletionKind::Put | CompletionKind::Upsert | CompletionKind::Get => 2,
        CompletionKind::Clear | CompletionKind::SizeQuery => 1,
    }
}

/// Capacity owned by one admitted operation. The communication adapter keeps
/// the transport tokens; the operation only submits through this handle.
/// Outstanding exchanges keep their own credits after this handle is dropped.
pub trait ManagerReservation: std::fmt::Debug + Send + Sync + 'static {
    /// The session captured when capacity was reserved.
    fn session_id(&self) -> RpcSessionId;

    /// Checks before local admission that the requests an operation of `kind`
    /// on `object` sends fit the send limit.
    /// In-memory test ports without serialization need no size check.
    fn validate_operation(
        &self,
        _object: &ObjectId,
        _kind: CompletionKind,
    ) -> Result<(), EnqueueError> {
        Ok(())
    }

    /// Submits using one reserved credit, returning the request sequence.
    /// The answer may enter `reply_to`'s mailbox before this method returns.
    /// The originating shard finishes recording the request before reading its
    /// mailbox again. Credits return to this reservation before delivery.
    fn request(
        &self,
        request: ManagerRequest,
        reply_to: &ManagerReplyRoute,
    ) -> Result<RequestSeq, EnqueueError>;

    /// Sends a failure report. The adapter consumes its acknowledgement and
    /// retains the credit until then, including after operation retirement.
    fn write_failed(&self, failure: WriteFailed) -> Result<(), EnqueueError>;

    /// Sends a GET completion, which releases the GET's Manager read reference.
    ///
    /// Like `write_failed`, it uses one reserved credit, and the adapter
    /// consumes the acknowledgement. The adapter keeps the completion's credit
    /// until its delivery is resolved: the Manager acknowledged it, or session
    /// cleanup settled it, even after the GET retired.
    fn completion(&self, completion: PendingCompletion) -> Result<(), EnqueueError>;
}

/// The Manager communication layer, as the shards see it. Reservation is local,
/// nonblocking, and all-or-nothing. No message is sent before admission succeeds.
pub trait ManagerPort: std::fmt::Debug + Send + Sync + 'static {
    fn reserve_credits(
        &self,
        session: RpcSessionId,
        count: usize,
    ) -> Result<Arc<dyn ManagerReservation>, EnqueueError>;
}

/// Identifies the operation and shard that receive a transfer or fence result.
#[derive(Clone, Copy, Debug)]
pub struct TransferResultRoute {
    /// The originating shard's mailbox index in the engine's router.
    pub(super) shard: usize,
    pub operation: OperationRef,
}

/// The transfer engine, as the shards see it.
pub trait TransferPort: std::fmt::Debug + Send + Sync + 'static {
    /// Hands `plan` to the engine and sends its result to `route`.
    fn submit(&self, route: TransferResultRoute, plan: TransferPlan);

    /// Stops new transfers to `peer`'s endpoint. A write already posted may
    /// still land.
    ///
    /// Sends the result to `route` as an `Event::FenceResult`.
    fn fence(&self, route: TransferResultRoute, peer: ResolvedPeer);
}

/// Everything a shard sends its steps' effects to.
#[derive(Debug)]
pub struct OutputChannels {
    /// The IPC frontend.
    pub connector: Arc<dyn ConnectorPort>,
    /// The Manager communication layer.
    pub manager: Arc<dyn ManagerPort>,
    /// The transfer engine.
    pub transfers: Arc<dyn TransferPort>,
}

/// Replies to a Manager `InstallReadFence` request.
pub trait InstallFenceResponder: std::fmt::Debug + Send {
    fn respond(self: Box<Self>, response: ReadFenceInstalled);
    fn reject(self: Box<Self>, reason: &str);
}

/// Replies to a Manager `ResolveReadFence` request.
pub trait ResolveFenceResponder: std::fmt::Debug + Send {
    fn respond(self: Box<Self>, response: ReadFenceResolved);
}
