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

//! Shared completion record identities and payload values.

use crate::api::{PlacementDescriptor, Status};
use crate::ids::{IpcOperationId, IpcSessionId};
use crate::ipc::{CopyError, IpcBufferRef, IpcRegionInfo};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("unknown completion code {0}")]
pub struct UnknownCompletionCode(pub u64);

// Declare each wire code once, for both publication and checked decoding.
macro_rules! wire_enum {
    (pub enum $name:ident: $wire:ty { $($variant:ident = $code:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[repr($wire)]
        pub enum $name { $($variant = $code),+ }
        impl $name {
            /// Every variant, in declaration order.
            pub const ALL: &[Self] = &[$(Self::$variant),+];
        }
        impl TryFrom<$wire> for $name {
            type Error = UnknownCompletionCode;
            fn try_from(value: $wire) -> Result<Self, Self::Error> {
                match value {
                    $($code => Ok(Self::$variant),)+
                    _ => Err(UnknownCompletionCode(u64::from(value))),
                }
            }
        }
    };
}

/// Index into one attachment's completion table. Serialized as its `u32`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct RecordIndex(u32);
impl RecordIndex {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// One record assignment. The operation ID is the record's tag: the connector
/// mints it, nonzero and strictly increasing, and packs it above the three
/// phase bits of the state word.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Assignment {
    pub session: IpcSessionId,
    pub operation: IpcOperationId,
    pub index: RecordIndex,
}
impl Assignment {
    /// The largest operation ID that fits above the phase bits.
    pub const MAX_OPERATION: u64 = u64::MAX >> 3;
}

wire_enum! {
    pub enum BufferDirection: u32 {
        ToStore = 1,
        FromStore = 2,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BufferGrant {
    pub reference: IpcBufferRef,
    pub direction: BufferDirection,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BufferGrantError {
    #[error("buffer length is zero")]
    Empty,
    #[error("buffer offset plus length overflows")]
    RangeOverflow,
    #[error("operation has no buffer grant")]
    NoBuffer,
    #[error("buffer direction does not match the operation")]
    Direction,
    #[error("buffer region does not match the mapped region")]
    Region,
    #[error("buffer epoch does not match the mapped region")]
    Epoch,
    #[error("buffer range exceeds the mapped region")]
    OutOfBounds,
}

impl BufferGrant {
    /// Checks facts that do not need operation or region information.
    pub fn validate_shape(self) -> Result<(), BufferGrantError> {
        if self.reference.length() == 0 {
            return Err(BufferGrantError::Empty);
        }
        self.reference
            .offset()
            .checked_add(self.reference.length())
            .ok_or(BufferGrantError::RangeOverflow)?;
        Ok(())
    }

    /// Call before accessing a grant, with the request's kind and the current
    /// mapped region descriptor. Also check the application's buffer capacity
    /// and obtain local copy permission before accessing data.
    pub fn validate(
        self,
        kind: CompletionKind,
        region: IpcRegionInfo,
    ) -> Result<(), BufferGrantError> {
        self.validate_shape()?;
        let expected = match kind {
            CompletionKind::Put | CompletionKind::Upsert => BufferDirection::ToStore,
            CompletionKind::Get => BufferDirection::FromStore,
            _ => return Err(BufferGrantError::NoBuffer),
        };
        if self.direction != expected {
            return Err(BufferGrantError::Direction);
        }
        if self.reference.region_id() != region.region_id() {
            return Err(BufferGrantError::Region);
        }
        if self.reference.pool_epoch() != region.pool_epoch() {
            return Err(BufferGrantError::Epoch);
        }
        // validate_shape checked this addition.
        if self.reference.offset() + self.reference.length() > region.length() {
            return Err(BufferGrantError::OutOfBounds);
        }
        Ok(())
    }
}

wire_enum! {
    pub enum CompletionKind: u16 {
        Put = 1, Upsert = 2, Get = 3, SizeQuery = 4, Clear = 5,
    }
}
// Detail codes are shared across the detail enums: one u32 code space, so a
// detail keeps its wire value under every status that allows it.
wire_enum! {
    pub enum RefusalDetail: u32 {
        MissingKey = 1, KeyAlreadyBound = 2, InvalidValueSize = 3,
        InsufficientCapacity = 4, SessionExpired = 5, BufferTooSmall = 6,
        UnsupportedDevice = 9, UnexpectedCopySpec = 10,
        BackendFailure = 12, StaleReference = 14, NoEligibleSegment = 15,
        RetainedGenerationLimit = 16, StalePlacement = 17, PeerMetadataUnavailable = 18,
        Busy = 19, StagingExhausted = 20, InvalidKey = 22, NamespaceMismatch = 23,
        Unsupported = 24,
    }
}
wire_enum! {
    pub enum CopyDetail: u32 {
        CopyFunctionMissing = 7, CallbackFailed = 8, UnsupportedDevice = 9,
        UnexpectedCopySpec = 10,
    }
}
wire_enum! {
    pub enum TransferDetail: u32 {
        RemoteDisconnected = 11, BackendFailure = 12, CompletionLost = 13,
        StalePlacement = 17, PeerMetadataUnavailable = 18,
    }
}
wire_enum! {
    pub enum CommitDetail: u32 {
        SessionExpired = 5, BackendFailure = 12, StaleReference = 14,
        BaseVersionMismatch = 21,
    }
}

/// Terminal status. Each failure carries only the details valid for it, so an
/// invalid status/detail pair cannot be built.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompletionStatus {
    Success,
    ResolveRefusal(RefusalDetail),
    MutationContention,
    CopyFailed(CopyDetail),
    NotStarted,
    TransferFailed(TransferDetail),
    CommitRejected(CommitDetail),
    Cancelled,
    /// NSClient cannot tell whether the store applied the mutation.
    OutcomeUnknown,
}
impl CompletionStatus {
    /// Wire tags: (status code, detail code). Statuses without a detail use 0.
    /// Status code 9 is reserved for `PeerTerminal::RELEASED_WIRE`.
    pub fn to_wire(self) -> (u16, u32) {
        use CompletionStatus as S;
        match self {
            S::Success => (1, 0),
            S::ResolveRefusal(d) => (2, d as u32),
            S::MutationContention => (3, 0),
            S::CopyFailed(d) => (4, d as u32),
            S::NotStarted => (5, 0),
            S::TransferFailed(d) => (6, d as u32),
            S::CommitRejected(d) => (7, d as u32),
            S::Cancelled => (8, 0),
            S::OutcomeUnknown => (10, 0),
        }
    }
    /// The only decoder of wire tags; rejects unknown codes and invalid pairs.
    pub fn from_wire(status: u16, detail: u32) -> Result<Self, UnknownCompletionCode> {
        use CompletionStatus as S;
        let none = |status| {
            if detail == 0 {
                Ok(status)
            } else {
                Err(UnknownCompletionCode(u64::from(detail)))
            }
        };
        match status {
            1 => none(S::Success),
            2 => RefusalDetail::try_from(detail).map(S::ResolveRefusal),
            3 => none(S::MutationContention),
            4 => CopyDetail::try_from(detail).map(S::CopyFailed),
            5 => none(S::NotStarted),
            6 => TransferDetail::try_from(detail).map(S::TransferFailed),
            7 => CommitDetail::try_from(detail).map(S::CommitRejected),
            8 => none(S::Cancelled),
            10 => none(S::OutcomeUnknown),
            _ => Err(UnknownCompletionCode(u64::from(status))),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompletionMetadata {
    None,
    Length(u64),
    Placement(PlacementDescriptor),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompletionResult {
    pub kind: CompletionKind,
    pub status: CompletionStatus,
    pub metadata: CompletionMetadata,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("completion kind, status or metadata are inconsistent")]
pub struct InvalidCompletionResult;

impl CompletionResult {
    /// Kind and metadata rules. Status/detail pairs are already valid by type.
    /// The wire encoder and decoder both use this check.
    pub fn validate(self) -> Result<(), InvalidCompletionResult> {
        use CompletionKind as K;
        use CompletionStatus as S;
        use RefusalDetail as R;
        let copy = matches!(self.kind, K::Put | K::Upsert | K::Get);
        let mutation = matches!(self.kind, K::Put | K::Upsert);
        let metadata = matches!(
            (self.status == S::Success, self.kind, self.metadata),
            (true, K::Put | K::Upsert, CompletionMetadata::Placement(_))
                | (true, K::Get | K::SizeQuery, CompletionMetadata::Length(_))
                | (true, K::Clear, CompletionMetadata::None)
                | (false, _, CompletionMetadata::None)
        );
        let kind = match self.status {
            S::Success | S::Cancelled => true,
            S::ResolveRefusal(detail) => match detail {
                R::MissingKey => matches!(self.kind, K::Get | K::SizeQuery | K::Clear),
                R::KeyAlreadyBound => self.kind == K::Put,
                R::NoEligibleSegment | R::RetainedGenerationLimit => mutation,
                R::InvalidValueSize
                | R::InsufficientCapacity
                | R::StalePlacement
                | R::PeerMetadataUnavailable
                | R::StagingExhausted => copy,
                R::BufferTooSmall | R::StaleReference => self.kind == K::Get,
                R::SessionExpired
                | R::BackendFailure
                | R::Busy
                | R::InvalidKey
                | R::NamespaceMismatch
                | R::Unsupported => true,
                R::UnsupportedDevice | R::UnexpectedCopySpec => copy,
            },
            S::MutationContention | S::CommitRejected(_) | S::OutcomeUnknown => mutation,
            S::CopyFailed(_) | S::NotStarted | S::TransferFailed(_) => copy,
        };
        (metadata && kind)
            .then_some(())
            .ok_or(InvalidCompletionResult)
    }
}

impl From<CompletionStatus> for Status {
    fn from(status: CompletionStatus) -> Self {
        use CompletionStatus as S;
        match status {
            S::Success => Status::Completed,
            S::MutationContention => Status::MutationContention,
            S::NotStarted => Status::NotStarted,
            // The same cause yields the same caller status in every phase.
            S::CommitRejected(CommitDetail::SessionExpired) => Status::SessionExpired,
            S::CommitRejected(_) => Status::CommitRejected,
            // Cancelled is the safely Aborted result in the orchestration design.
            S::Cancelled => Status::Cancelled,
            S::OutcomeUnknown => Status::OutcomeUnknown,
            S::CopyFailed(detail) => match detail {
                CopyDetail::CopyFunctionMissing => Status::NoCopyFnRegistered,
                CopyDetail::CallbackFailed => Status::CopyFailed,
                CopyDetail::UnsupportedDevice => Status::UnsupportedDevice,
                CopyDetail::UnexpectedCopySpec => Status::UnexpectedCopySpec,
            },
            S::TransferFailed(detail) => match detail {
                TransferDetail::StalePlacement => Status::StalePlacement,
                TransferDetail::PeerMetadataUnavailable => Status::PeerMetadataUnavailable,
                TransferDetail::RemoteDisconnected
                | TransferDetail::BackendFailure
                | TransferDetail::CompletionLost => Status::TransferFailed,
            },
            S::ResolveRefusal(detail) => match detail {
                RefusalDetail::MissingKey => Status::MissingKey,
                RefusalDetail::KeyAlreadyBound => Status::PutReject,
                RefusalDetail::InvalidValueSize => Status::ValueTooLarge,
                RefusalDetail::InsufficientCapacity
                | RefusalDetail::NoEligibleSegment
                | RefusalDetail::RetainedGenerationLimit
                | RefusalDetail::StagingExhausted => Status::InsufficientCapacity,
                RefusalDetail::SessionExpired => Status::SessionExpired,
                RefusalDetail::BufferTooSmall => Status::BufferTooSmall,
                RefusalDetail::StaleReference | RefusalDetail::StalePlacement => {
                    Status::StalePlacement
                }
                RefusalDetail::PeerMetadataUnavailable => Status::PeerMetadataUnavailable,
                RefusalDetail::Busy => Status::Busy,
                RefusalDetail::BackendFailure => Status::BackendFailure,
                RefusalDetail::InvalidKey => Status::InvalidKey,
                RefusalDetail::NamespaceMismatch => Status::NamespaceMismatch,
                RefusalDetail::Unsupported => Status::Unsupported,
                RefusalDetail::UnsupportedDevice => Status::UnsupportedDevice,
                RefusalDetail::UnexpectedCopySpec => Status::UnexpectedCopySpec,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CopyOutcome {
    Success,
    Failed(CopyError),
    NotStarted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClientPublication {
    BufferReady(BufferGrant),
    Completed(CompletionResult),
}

impl From<CopyError> for CopyDetail {
    fn from(error: CopyError) -> Self {
        match error {
            CopyError::NoCopyFnRegistered => Self::CopyFunctionMissing,
            CopyError::CallbackFailed => Self::CallbackFailed,
            CopyError::UnsupportedDevice => Self::UnsupportedDevice,
            CopyError::UnexpectedCopySpec => Self::UnexpectedCopySpec,
        }
    }
}

/// NSClient's terminal when the operation never reached a copy phase.
/// It cannot state a copy result: no copy happened.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EarlyTerminal {
    /// SizeQuery and Clear only.
    Success(CompletionMetadata),
    ResolveRefusal(RefusalDetail),
    MutationContention,
    /// Get only: its transfer precedes the copy.
    TransferFailed(TransferDetail),
    Cancelled,
}
impl EarlyTerminal {
    pub fn result(self, kind: CompletionKind) -> CompletionResult {
        let (status, metadata) = match self {
            Self::Success(metadata) => (CompletionStatus::Success, metadata),
            Self::ResolveRefusal(d) => (
                CompletionStatus::ResolveRefusal(d),
                CompletionMetadata::None,
            ),
            Self::MutationContention => (
                CompletionStatus::MutationContention,
                CompletionMetadata::None,
            ),
            Self::TransferFailed(d) => (
                CompletionStatus::TransferFailed(d),
                CompletionMetadata::None,
            ),
            Self::Cancelled => (CompletionStatus::Cancelled, CompletionMetadata::None),
        };
        CompletionResult {
            kind,
            status,
            metadata,
        }
    }
}

/// NSClient's terminal after the connector's copy succeeded. It reports only
/// the store side; the copy result is the connector's.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoreTerminal {
    Success(CompletionMetadata),
    /// Put and Upsert only, as are the other failures. A proposed Local slot
    /// is published before `StartPut` is answered, so admission can refuse
    /// the mutation after the copy.
    ResolveRefusal(RefusalDetail),
    MutationContention,
    TransferFailed(TransferDetail),
    CommitRejected(CommitDetail),
    /// The publication was cancelled; the store is unchanged.
    Cancelled,
    /// The store may or may not have applied the mutation.
    OutcomeUnknown,
}
impl StoreTerminal {
    pub fn result(self, kind: CompletionKind) -> CompletionResult {
        let (status, metadata) = match self {
            Self::Success(metadata) => (CompletionStatus::Success, metadata),
            Self::ResolveRefusal(d) => (
                CompletionStatus::ResolveRefusal(d),
                CompletionMetadata::None,
            ),
            Self::MutationContention => (
                CompletionStatus::MutationContention,
                CompletionMetadata::None,
            ),
            Self::TransferFailed(d) => (
                CompletionStatus::TransferFailed(d),
                CompletionMetadata::None,
            ),
            Self::CommitRejected(d) => (
                CompletionStatus::CommitRejected(d),
                CompletionMetadata::None,
            ),
            Self::Cancelled => (CompletionStatus::Cancelled, CompletionMetadata::None),
            Self::OutcomeUnknown => (CompletionStatus::OutcomeUnknown, CompletionMetadata::None),
        };
        CompletionResult {
            kind,
            status,
            metadata,
        }
    }
}

/// What NSClient writes as its final record state. NSClient never restates the
/// connector's copy outcome: after a failed or unstarted copy it only releases.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PeerTerminal {
    Result(CompletionResult),
    Released,
}
impl PeerTerminal {
    /// Peer-only status code, in the same space as `CompletionStatus::to_wire`
    /// (1..=8 and 10). `CompletionStatus::from_wire` rejects it: it never reaches the
    /// application.
    pub const RELEASED_WIRE: u16 = 9;
}

/// Combines NSClient's final state with the connector's copy outcome (`None`:
/// no copy phase). This is the only definition of which terminal may follow
/// which outcome. The connector enforces it on every terminal it reads; NSClient
/// applies it before publishing.
pub fn combine_terminal(
    kind: CompletionKind,
    copy: Option<CopyOutcome>,
    peer: PeerTerminal,
) -> Result<CompletionResult, InvalidCompletionResult> {
    use CompletionKind as K;
    use CompletionStatus as S;
    let mutation = matches!(kind, K::Put | K::Upsert);
    let derived = |status| CompletionResult {
        kind,
        status,
        metadata: CompletionMetadata::None,
    };
    let result = match (copy, peer) {
        (Some(CopyOutcome::Failed(error)), PeerTerminal::Released) => {
            derived(S::CopyFailed(error.into()))
        }
        (Some(CopyOutcome::NotStarted), PeerTerminal::Released) => derived(S::NotStarted),
        (Some(CopyOutcome::NotStarted), PeerTerminal::Result(r)) if r.status == S::Cancelled => r,
        (Some(CopyOutcome::Success), PeerTerminal::Result(r))
            if match r.status {
                S::Success => true,
                S::ResolveRefusal(_)
                | S::MutationContention
                | S::TransferFailed(_)
                | S::CommitRejected(_)
                | S::Cancelled
                | S::OutcomeUnknown => mutation,
                _ => false,
            } =>
        {
            r
        }
        (None, PeerTerminal::Result(r))
            if match r.status {
                S::Success => matches!(kind, K::SizeQuery | K::Clear),
                S::ResolveRefusal(_) | S::MutationContention | S::Cancelled => true,
                S::TransferFailed(_) => kind == K::Get,
                _ => false,
            } =>
        {
            r
        }
        _ => return Err(InvalidCompletionResult),
    };
    if result.kind != kind {
        return Err(InvalidCompletionResult);
    }
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{PoolEpoch, RegionId};
    use crate::ipc::{IpcRegionInfo, IpcRegionKind};

    #[test]
    fn copy_grants_require_the_expected_operation_and_current_region() {
        let grant = BufferGrant {
            reference: IpcBufferRef::new(RegionId::new(3), 24, 17, PoolEpoch::new(8)),
            direction: BufferDirection::FromStore,
        };
        let region = |id, length, epoch| {
            IpcRegionInfo::new(
                RegionId::new(id),
                IpcRegionKind::Local,
                length,
                PoolEpoch::new(epoch),
            )
        };
        assert!(
            grant
                .validate(CompletionKind::Get, region(3, 41, 8))
                .is_ok()
        );
        assert!(
            grant
                .validate(CompletionKind::Put, region(3, 41, 8))
                .is_err()
        );
        assert!(
            grant
                .validate(CompletionKind::SizeQuery, region(3, 41, 8))
                .is_err()
        );
        for wrong_region in [region(4, 41, 8), region(3, 41, 9), region(3, 40, 8)] {
            assert!(grant.validate(CompletionKind::Get, wrong_region).is_err());
        }
    }

    #[test]
    fn caller_status_preserves_distinct_operation_outcomes() {
        use crate::api::Status;
        use CompletionStatus as S;
        for (status, expected) in [
            (
                S::ResolveRefusal(RefusalDetail::MissingKey),
                Status::MissingKey,
            ),
            (
                S::ResolveRefusal(RefusalDetail::InvalidValueSize),
                Status::ValueTooLarge,
            ),
            (S::MutationContention, Status::MutationContention),
            (
                S::CopyFailed(CopyDetail::CallbackFailed),
                Status::CopyFailed,
            ),
            (S::NotStarted, Status::NotStarted),
            (
                S::TransferFailed(TransferDetail::PeerMetadataUnavailable),
                Status::PeerMetadataUnavailable,
            ),
            (
                S::TransferFailed(TransferDetail::CompletionLost),
                Status::TransferFailed,
            ),
            (
                S::CommitRejected(CommitDetail::BaseVersionMismatch),
                Status::CommitRejected,
            ),
            (
                S::CommitRejected(CommitDetail::SessionExpired),
                Status::SessionExpired,
            ),
            (S::Cancelled, Status::Cancelled),
            (S::ResolveRefusal(RefusalDetail::Busy), Status::Busy),
            (
                S::ResolveRefusal(RefusalDetail::SessionExpired),
                Status::SessionExpired,
            ),
            (
                S::ResolveRefusal(RefusalDetail::StalePlacement),
                Status::StalePlacement,
            ),
            (
                S::ResolveRefusal(RefusalDetail::StagingExhausted),
                Status::InsufficientCapacity,
            ),
            (
                S::ResolveRefusal(RefusalDetail::BackendFailure),
                Status::BackendFailure,
            ),
            (S::Success, Status::Completed),
            (
                S::ResolveRefusal(RefusalDetail::InvalidKey),
                Status::InvalidKey,
            ),
            (
                S::ResolveRefusal(RefusalDetail::NamespaceMismatch),
                Status::NamespaceMismatch,
            ),
            (
                S::ResolveRefusal(RefusalDetail::Unsupported),
                Status::Unsupported,
            ),
            (
                S::ResolveRefusal(RefusalDetail::UnsupportedDevice),
                Status::UnsupportedDevice,
            ),
            (
                S::ResolveRefusal(RefusalDetail::UnexpectedCopySpec),
                Status::UnexpectedCopySpec,
            ),
            (S::OutcomeUnknown, Status::OutcomeUnknown),
        ] {
            assert_eq!(Status::from(status), expected);
        }
    }

    #[test]
    fn kind_rules_still_apply_to_valid_status_detail_pairs() {
        use CompletionKind as K;
        use CompletionStatus as S;
        let result = |kind, status| CompletionResult {
            kind,
            status,
            metadata: CompletionMetadata::None,
        };
        for (kind, status) in [
            (K::Get, S::ResolveRefusal(RefusalDetail::KeyAlreadyBound)),
            (K::Put, S::ResolveRefusal(RefusalDetail::BufferTooSmall)),
            (K::Clear, S::TransferFailed(TransferDetail::BackendFailure)),
            (K::SizeQuery, S::CopyFailed(CopyDetail::CallbackFailed)),
            (K::Get, S::CommitRejected(CommitDetail::StaleReference)),
            // No device and no copy without a buffer.
            (
                K::SizeQuery,
                S::ResolveRefusal(RefusalDetail::UnsupportedDevice),
            ),
            (
                K::Clear,
                S::ResolveRefusal(RefusalDetail::UnexpectedCopySpec),
            ),
            // Only a mutation has a store effect to be unknown.
            (K::Get, S::OutcomeUnknown),
            (K::Clear, S::OutcomeUnknown),
        ] {
            assert!(
                result(kind, status).validate().is_err(),
                "{kind:?} {status:?}"
            );
        }
        for (kind, status) in [
            (K::Clear, S::ResolveRefusal(RefusalDetail::Unsupported)),
            (K::SizeQuery, S::ResolveRefusal(RefusalDetail::InvalidKey)),
            (K::Put, S::ResolveRefusal(RefusalDetail::NamespaceMismatch)),
            (K::Get, S::ResolveRefusal(RefusalDetail::UnsupportedDevice)),
            (K::Upsert, S::OutcomeUnknown),
        ] {
            assert!(
                result(kind, status).validate().is_ok(),
                "{kind:?} {status:?}"
            );
        }
        // Only Success carries metadata.
        assert!(
            CompletionResult {
                kind: K::Put,
                status: S::OutcomeUnknown,
                metadata: CompletionMetadata::Length(1),
            }
            .validate()
            .is_err()
        );
        assert!(
            result(K::Put, S::ResolveRefusal(RefusalDetail::KeyAlreadyBound))
                .validate()
                .is_ok()
        );
        // Success metadata must match the kind.
        assert!(
            CompletionResult {
                kind: K::Get,
                status: S::Success,
                metadata: CompletionMetadata::Length(17),
            }
            .validate()
            .is_ok()
        );
        assert!(result(K::Get, S::Success).validate().is_err());
    }

    #[test]
    fn status_wire_tags_round_trip_and_reject_invalid_pairs() {
        use CompletionStatus as S;
        for status in [
            S::Success,
            S::ResolveRefusal(RefusalDetail::StagingExhausted),
            S::MutationContention,
            S::CopyFailed(CopyDetail::UnexpectedCopySpec),
            S::NotStarted,
            S::TransferFailed(TransferDetail::BackendFailure),
            S::CommitRejected(CommitDetail::SessionExpired),
            S::Cancelled,
            S::ResolveRefusal(RefusalDetail::Unsupported),
            S::OutcomeUnknown,
        ] {
            let (code, detail) = status.to_wire();
            assert_eq!(S::from_wire(code, detail), Ok(status));
            assert_ne!(code, PeerTerminal::RELEASED_WIRE, "{status:?}");
        }
        for (code, detail) in [
            (1, 8),  // Success with a detail
            (5, 2),  // NotStarted with a detail
            (4, 2),  // CopyFailed + KeyAlreadyBound
            (2, 8),  // ResolveRefusal + CallbackFailed
            (6, 21), // TransferFailed + BaseVersionMismatch
            (7, 0),  // CommitRejected without a detail
            (0, 0),
            (9, 0),
            (10, 5), // OutcomeUnknown with a detail
            (11, 0),
        ] {
            assert!(S::from_wire(code, detail).is_err(), "{code} {detail}");
        }
        assert_eq!(S::OutcomeUnknown.to_wire(), (10, 0));
    }

    #[test]
    fn detail_codes_form_one_code_space() {
        use std::collections::HashMap;
        let details = RefusalDetail::ALL
            .iter()
            .map(|d| (format!("{d:?}"), *d as u32))
            .chain(
                CopyDetail::ALL
                    .iter()
                    .map(|d| (format!("{d:?}"), *d as u32)),
            )
            .chain(
                TransferDetail::ALL
                    .iter()
                    .map(|d| (format!("{d:?}"), *d as u32)),
            )
            .chain(
                CommitDetail::ALL
                    .iter()
                    .map(|d| (format!("{d:?}"), *d as u32)),
            );
        let mut by_name = HashMap::new();
        let mut by_code = HashMap::new();
        for (name, code) in details {
            assert_ne!(code, 0, "{name}: 0 means no detail");
            // A shared detail keeps one wire code under every status.
            assert_eq!(*by_name.entry(name.clone()).or_insert(code), code, "{name}");
            // One code never names two different details.
            assert_eq!(*by_code.entry(code).or_insert(name.clone()), name, "{code}");
        }
        // The shared details known today, so a dropped variant is noticed too.
        for shared in [
            "SessionExpired",
            "BackendFailure",
            "StaleReference",
            "StalePlacement",
            "PeerMetadataUnavailable",
            "UnsupportedDevice",
            "UnexpectedCopySpec",
        ] {
            assert!(by_name.contains_key(shared), "{shared}");
        }
    }

    #[test]
    fn terminals_follow_the_connector_copy_outcome() {
        use CompletionKind as K;
        use CompletionStatus as S;
        let r = |kind, status| {
            PeerTerminal::Result(CompletionResult {
                kind,
                status,
                metadata: CompletionMetadata::None,
            })
        };
        let ok = |kind, copy, peer| combine_terminal(kind, copy, peer).map(|r| r.status);
        let failed = Some(CopyOutcome::Failed(CopyError::CallbackFailed));
        let unstarted = Some(CopyOutcome::NotStarted);
        let copied = Some(CopyOutcome::Success);
        // The connector builds the copy statuses; NSClient only releases.
        assert_eq!(
            ok(K::Get, failed, PeerTerminal::Released),
            Ok(S::CopyFailed(CopyDetail::CallbackFailed))
        );
        assert_eq!(
            ok(K::Put, unstarted, PeerTerminal::Released),
            Ok(S::NotStarted)
        );
        assert_eq!(
            ok(K::Get, unstarted, r(K::Get, S::Cancelled)),
            Ok(S::Cancelled)
        );
        for (kind, status) in [
            (K::Put, S::ResolveRefusal(RefusalDetail::KeyAlreadyBound)),
            (
                K::Upsert,
                S::ResolveRefusal(RefusalDetail::InsufficientCapacity),
            ),
            (K::Put, S::MutationContention),
            (K::Upsert, S::MutationContention),
            (K::Put, S::Cancelled),
            (K::Put, S::TransferFailed(TransferDetail::BackendFailure)),
            (
                K::Upsert,
                S::CommitRejected(CommitDetail::BaseVersionMismatch),
            ),
            (K::Put, S::OutcomeUnknown),
            (K::Upsert, S::OutcomeUnknown),
        ] {
            assert_eq!(ok(kind, copied, r(kind, status)), Ok(status));
        }
        assert_eq!(
            ok(
                K::Clear,
                None,
                r(K::Clear, S::ResolveRefusal(RefusalDetail::Unsupported))
            ),
            Ok(S::ResolveRefusal(RefusalDetail::Unsupported))
        );
        for (kind, status) in [
            (K::Clear, S::Success),
            (K::Put, S::MutationContention),
            (K::Get, S::TransferFailed(TransferDetail::StalePlacement)),
            (K::Get, S::Cancelled),
        ] {
            assert_eq!(ok(kind, None, r(kind, status)), Ok(status));
        }
        for (kind, copy, peer) in [
            // A copy ran, but NSClient claims it did not start.
            (K::Get, copied, r(K::Get, S::NotStarted)),
            (K::Get, failed, r(K::Get, S::NotStarted)),
            // No copy phase, yet NSClient reports a copy failure or non-start.
            (
                K::Get,
                None,
                r(K::Get, S::CopyFailed(CopyDetail::CallbackFailed)),
            ),
            (K::Put, None, r(K::Put, S::NotStarted)),
            // NSClient never restates the copy outcome.
            (
                K::Get,
                failed,
                r(K::Get, S::CopyFailed(CopyDetail::CallbackFailed)),
            ),
            // Nothing to refuse, cancel, transfer or commit after a failed copy.
            (
                K::Put,
                failed,
                r(K::Put, S::ResolveRefusal(RefusalDetail::KeyAlreadyBound)),
            ),
            (K::Put, failed, r(K::Put, S::MutationContention)),
            (K::Put, failed, r(K::Put, S::Cancelled)),
            (
                K::Put,
                failed,
                r(K::Put, S::TransferFailed(TransferDetail::BackendFailure)),
            ),
            (
                K::Put,
                failed,
                r(K::Put, S::CommitRejected(CommitDetail::StaleReference)),
            ),
            // GET resolves before its copy; a successful GET copy wrote the destination.
            (
                K::Get,
                copied,
                r(K::Get, S::ResolveRefusal(RefusalDetail::MissingKey)),
            ),
            (K::Get, copied, r(K::Get, S::Cancelled)),
            // Release only follows a failed or unstarted copy.
            (K::Get, copied, PeerTerminal::Released),
            (K::Clear, None, PeerTerminal::Released),
            // PUT transfers after its copy; copy kinds cannot succeed early.
            (
                K::Put,
                None,
                r(K::Put, S::TransferFailed(TransferDetail::BackendFailure)),
            ),
            (K::Get, None, r(K::Get, S::Success)),
            // The terminal must be for this operation's kind.
            (K::Get, None, r(K::Clear, S::Cancelled)),
            // An unknown store outcome needs a successful mutation copy.
            (K::Get, copied, r(K::Get, S::OutcomeUnknown)),
            (K::Put, None, r(K::Put, S::OutcomeUnknown)),
            (K::Put, unstarted, r(K::Put, S::OutcomeUnknown)),
        ] {
            assert!(
                combine_terminal(kind, copy, peer).is_err(),
                "{kind:?} {copy:?} {peer:?}"
            );
        }
    }

    #[test]
    fn store_terminal_outcome_unknown_is_a_mutation_result() {
        assert_eq!(
            StoreTerminal::OutcomeUnknown.result(CompletionKind::Upsert),
            CompletionResult {
                kind: CompletionKind::Upsert,
                status: CompletionStatus::OutcomeUnknown,
                metadata: CompletionMetadata::None,
            }
        );
    }

    #[test]
    fn unknown_wire_codes_cannot_become_results() {
        assert!(CompletionKind::try_from(0_u16).is_err());
        assert!(CompletionKind::try_from(6_u16).is_err());
        assert!(CompletionStatus::from_wire(PeerTerminal::RELEASED_WIRE, 0).is_err());
        assert!(RefusalDetail::try_from(u32::MAX).is_err());
        assert!(BufferDirection::try_from(3_u32).is_err());
    }
}
