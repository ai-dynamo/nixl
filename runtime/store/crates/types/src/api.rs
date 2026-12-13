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

//! Types exposed by the application-facing NSConnector API.

pub use crate::ids::{IdentifierLimits, IdentifierTooLong, Key, Namespace};
use crate::ids::{SegmentId, SlotRef};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum MemoryType {
    CpuDram,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[non_exhaustive]
pub enum CopySpec {
    #[default]
    Auto,
    Callback,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlacementDescriptor {
    slot_ref: SlotRef,
    segment_id: SegmentId,
    offset: u64,
    length: u64,
}

impl PlacementDescriptor {
    pub const fn new(slot_ref: SlotRef, segment_id: SegmentId, offset: u64, length: u64) -> Self {
        Self {
            slot_ref,
            segment_id,
            offset,
            length,
        }
    }

    pub const fn slot_ref(self) -> SlotRef {
        self.slot_ref
    }

    pub const fn segment_id(self) -> SegmentId {
        self.segment_id
    }

    pub const fn offset(self) -> u64 {
        self.offset
    }

    pub const fn length(self) -> u64 {
        self.length
    }
}

/// Caller-visible status codes for store and connector operation results.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Status {
    Completed,
    MissingKey,
    PutReject,
    InsufficientCapacity,
    ValueTooLarge,
    NoCopyFnRegistered,
    BufferTooSmall,
    UnsupportedDevice,
    StalePlacementFallback,
    UnexpectedCopySpec,
    NotReady,
    TransferFailed,
    MutationContention,
    CopyFailed,
    NotStarted,
    CommitRejected,
    Cancelled,
    StalePlacement,
    PeerMetadataUnavailable,
    Busy,
    BackendFailure,
    SessionExpired,
    InvalidKey,
    NamespaceMismatch,
    Unsupported,
    OutcomeUnknown,
}
