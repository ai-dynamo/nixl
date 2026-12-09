// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Internal NSConnector-to-NSClient IPC records.

use crate::api::{CopySpec, PlacementDescriptor};
use crate::ids::{IpcOperationId, IpcSessionId, Namespace, ObjectId, PoolEpoch, RegionId};
use crate::rpc::{StartGetError, StartPutError};

#[derive(Clone, Copy, Debug, Eq, thiserror::Error, PartialEq)]
pub enum TransferError {
    #[error("the remote peer disconnected")]
    RemoteDisconnected,
    #[error("the transfer backend failed")]
    BackendFailure,
    #[error("the transfer's completion was lost")]
    CompletionLost,
    /// The endpoint was already fenced. This transfer was never posted and
    /// cannot access either buffer.
    #[error("the remote endpoint is fenced")]
    PeerFenced,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CopyError {
    NoCopyFnRegistered,
    CallbackFailed,
    UnsupportedDevice,
    UnexpectedCopySpec,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PutError {
    Resolve(StartPutError),
    Transfer(TransferError),
    Copy(CopyError),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GetError {
    Resolve(StartGetError),
    BufferTooSmall,
    UnsupportedDevice,
    Transfer(TransferError),
    Copy(CopyError),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClearError {
    MissingKey,
    SessionExpired,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SizeQueryError {
    MissingKey,
    SessionExpired,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttachError {
    Rejected,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DetachError {
    UnknownSession,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbortOperationError {
    UnknownOperation,
    TooLate,
}

/// Session and operation identity shared by every operation-scoped IPC message.
#[derive(Clone, Debug)]
pub struct IpcOperationEnvelope<T> {
    session_id: IpcSessionId,
    operation_id: IpcOperationId,
    payload: T,
}

/// Byte range in one region, named across the IPC boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IpcBufferRef {
    region_id: RegionId,
    offset: u64,
    length: u64,
    pool_epoch: PoolEpoch,
}

impl IpcBufferRef {
    pub const fn new(region_id: RegionId, offset: u64, length: u64, pool_epoch: PoolEpoch) -> Self {
        Self {
            region_id,
            offset,
            length,
            pool_epoch,
        }
    }

    pub const fn region_id(self) -> RegionId {
        self.region_id
    }

    /// Offset from the start of the region.
    pub const fn offset(self) -> u64 {
        self.offset
    }

    pub const fn length(self) -> u64 {
        self.length
    }

    pub const fn pool_epoch(self) -> PoolEpoch {
        self.pool_epoch
    }
}

/// Kind of a region that a connector maps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IpcRegionKind {
    Staging,
    Local,
}

/// Descriptor of a region that a connector maps. The region has its own
/// memfd, and `length` is the size of that memfd.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IpcRegionInfo {
    region_id: RegionId,
    kind: IpcRegionKind,
    length: u64,
    pool_epoch: PoolEpoch,
}

impl IpcRegionInfo {
    pub const fn new(
        region_id: RegionId,
        kind: IpcRegionKind,
        length: u64,
        pool_epoch: PoolEpoch,
    ) -> Self {
        Self {
            region_id,
            kind,
            length,
            pool_epoch,
        }
    }

    pub const fn region_id(self) -> RegionId {
        self.region_id
    }

    pub const fn kind(self) -> IpcRegionKind {
        self.kind
    }

    pub const fn length(self) -> u64 {
        self.length
    }

    pub const fn pool_epoch(self) -> PoolEpoch {
        self.pool_epoch
    }
}

#[derive(Clone, Debug)]
pub struct AttachIpcRequest {
    namespace: Namespace,
}

#[derive(Debug)]
pub enum AttachIpcResponse {
    Attached {
        session_id: IpcSessionId,
        regions: Vec<IpcRegionInfo>,
    },
    Rejected {
        error: AttachError,
    },
}

#[derive(Clone, Debug)]
pub struct DetachIpcRequest {
    session_id: IpcSessionId,
}

#[derive(Clone, Debug)]
pub enum DetachIpcResponse {
    Detached,
    Rejected { error: DetachError },
}

#[derive(Clone, Debug)]
pub struct PutIpcRequest {
    object_id: ObjectId,
    value_length: u64,
    copy_spec: CopySpec,
}

impl PutIpcRequest {
    /// Asks to store `value_length` bytes under `object_id`, copied as `copy_spec` says.
    pub const fn new(object_id: ObjectId, value_length: u64, copy_spec: CopySpec) -> Self {
        Self {
            object_id,
            value_length,
            copy_spec,
        }
    }

    /// Returns the key being written.
    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    /// Returns the value length in bytes.
    pub const fn value_length(&self) -> u64 {
        self.value_length
    }

    /// Returns how the connector copies the value.
    pub const fn copy_spec(&self) -> CopySpec {
        self.copy_spec
    }
}

#[derive(Clone, Debug)]
pub enum PutIpcResponse {
    Completed {
        placement_descriptor: PlacementDescriptor,
    },
    Rejected {
        error: PutError,
    },
}

#[derive(Clone, Debug)]
pub struct GetIpcRequest {
    object_id: ObjectId,
    buffer_capacity: u64,
    copy_spec: CopySpec,
}

impl GetIpcRequest {
    /// Asks to read `object_id` into a caller buffer of `buffer_capacity` bytes,
    /// copied as `copy_spec` says.
    pub const fn new(object_id: ObjectId, buffer_capacity: u64, copy_spec: CopySpec) -> Self {
        Self {
            object_id,
            buffer_capacity,
            copy_spec,
        }
    }

    /// Returns the key being read.
    pub const fn object_id(&self) -> &ObjectId {
        &self.object_id
    }

    /// Returns the capacity of the caller's destination buffer in bytes.
    pub const fn buffer_capacity(&self) -> u64 {
        self.buffer_capacity
    }

    /// Returns how the connector copies the value.
    pub const fn copy_spec(&self) -> CopySpec {
        self.copy_spec
    }
}

#[derive(Clone, Debug)]
pub struct GetIpcRejected {
    error: GetError,
}

#[derive(Clone, Debug)]
pub struct ClearIpcRequest {
    object_id: ObjectId,
}

#[derive(Clone, Debug)]
pub enum ClearIpcResponse {
    Cleared,
    Rejected { error: ClearError },
}

#[derive(Clone, Debug)]
pub struct SizeQueryIpcRequest {
    object_id: ObjectId,
}

#[derive(Clone, Debug)]
pub enum SizeQueryIpcResponse {
    Size { value_length: u64 },
    Rejected { error: SizeQueryError },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CopyResult {
    Completed,
    Failed { error: CopyError },
}

/// NSClient directive describing the connector-local copy phase.
#[derive(Clone, Debug)]
pub enum CopyIpcRequest {
    ToStore { buffer: IpcBufferRef },
    FromStore { buffer: IpcBufferRef },
}

/// One-way connector notification that its requested copy phase has completed.
#[derive(Clone, Debug)]
pub struct CopyCompleteRequest {
    result: CopyResult,
}

#[derive(Clone, Debug)]
pub struct AbortOperationIpcRequest;

#[derive(Clone, Debug)]
pub enum AbortOperationIpcResponse {
    Aborted,
    Rejected { error: AbortOperationError },
}
