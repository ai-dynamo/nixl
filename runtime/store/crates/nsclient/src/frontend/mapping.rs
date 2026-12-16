// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure mappings of the session driver: a connector request to an
//! orchestrator submission, and orchestrator refusals and outcomes to the
//! terminals of shared completion records. See `docs/nsclient-ipc-frontend.md`,
//! section "Result mapping".

use nixl_store_ipc::session::Request;
use nixl_store_types::api::{IdentifierLimits, Key, MemoryType, Namespace, PlacementDescriptor};
use nixl_store_types::internal::{
    ClearRpcError, CommitDetail, CommitError, CompletionMetadata, CopyOutcome as RecordCopyOutcome,
    EarlyTerminal, GetIpcRequest, ObjectId, PutIpcRequest, PutRequestKind, RefusalDetail,
    SizeQueryRpcError, SlotBufferRef, StartGetError, StartPutError, StoreTerminal, TransferDetail,
    TransferError,
};

use crate::orchestration::{
    AdmissionError, CopyOutcome, Outcome, RequestRefusal, RouteError, SubmitError,
};

/// What the driver does with a request.
#[derive(Clone, Debug)]
pub(crate) enum Submission {
    Put {
        request: PutIpcRequest,
        kind: PutRequestKind,
        device: MemoryType,
    },
    Get {
        request: GetIpcRequest,
        device: MemoryType,
    },
    SizeQuery(ObjectId),
    Clear(ObjectId),
    /// The request ends without reaching the orchestrator.
    Refuse(EarlyTerminal),
}

/// Converts a connector request for `key` of a session in `namespace`.
pub(crate) fn submission(
    namespace: &Namespace,
    limits: IdentifierLimits,
    key: &[u8],
    request: Request,
) -> Submission {
    let Ok(key) = Key::try_new(key, limits) else {
        return Submission::Refuse(EarlyTerminal::ResolveRefusal(RefusalDetail::InvalidKey));
    };
    let object_id = ObjectId::new(namespace.clone(), key);
    let (args, put_kind) = match request {
        Request::Put(args) => (args, Some(PutRequestKind::Put)),
        Request::Upsert(args) => (args, Some(PutRequestKind::Upsert)),
        Request::Get(args) => (args, None),
        Request::SizeQuery => return Submission::SizeQuery(object_id),
        Request::Clear => return Submission::Clear(object_id),
    };
    let (copy, device) = (args.copy.into(), args.device.into());
    match put_kind {
        Some(kind) => Submission::Put {
            request: PutIpcRequest::new(object_id, args.length, copy),
            kind,
            device,
        },
        None => Submission::Get {
            request: GetIpcRequest::new(object_id, args.length, copy),
            device,
        },
    }
}

/// The terminal of a submission the orchestrator refused, or `None` for
/// `RouteError::DuplicateOperation`, which is a session fault.
pub(crate) fn refusal(error: SubmitError) -> Option<EarlyTerminal> {
    let refuse = |detail| Some(EarlyTerminal::ResolveRefusal(detail));
    match error {
        SubmitError::Refused(refusal) => refuse(match refusal {
            // The key does not fit the Manager link's request size limit.
            RequestRefusal::KeyTooLong | RequestRefusal::ManagerMessageTooLarge { .. } => {
                RefusalDetail::InvalidKey
            }
            RequestRefusal::NamespaceMismatch => RefusalDetail::NamespaceMismatch,
            RequestRefusal::UnsupportedDevice => RefusalDetail::UnsupportedDevice,
            RequestRefusal::UnsupportedCopySpec => RefusalDetail::UnexpectedCopySpec,
            RequestRefusal::EmptyValue => RefusalDetail::InvalidValueSize,
            RequestRefusal::EmptyDestination => RefusalDetail::BufferTooSmall,
        }),
        SubmitError::NotAdmitted(AdmissionError::Busy) => refuse(RefusalDetail::Busy),
        // Nothing happened: the session or the NSClient is closing.
        SubmitError::NotAdmitted(AdmissionError::Closed) => Some(EarlyTerminal::Cancelled),
        SubmitError::NotAdmitted(_) => refuse(RefusalDetail::BackendFailure),
        SubmitError::Route(RouteError::ShardStopped) => refuse(RefusalDetail::BackendFailure),
        SubmitError::Route(RouteError::DuplicateOperation) => None,
    }
}

/// The terminal of an operation that reached no copy phase.
///
/// Panics on an outcome the orchestrator does not produce before a copy.
pub(crate) fn early(outcome: Outcome) -> EarlyTerminal {
    let refuse = EarlyTerminal::ResolveRefusal;
    match outcome {
        Outcome::PutRejected(error) => match put_refusal(error) {
            Some(detail) => refuse(detail),
            None => EarlyTerminal::MutationContention,
        },
        Outcome::GetRejected(error) => refuse(match error {
            StartGetError::MissingKey => RefusalDetail::MissingKey,
            StartGetError::StaleReference => RefusalDetail::StaleReference,
            StartGetError::SessionExpired => RefusalDetail::SessionExpired,
            StartGetError::Internal => RefusalDetail::BackendFailure,
        }),
        Outcome::BufferTooSmall(_) => refuse(RefusalDetail::BufferTooSmall),
        Outcome::ValueTooLarge => refuse(RefusalDetail::InvalidValueSize),
        Outcome::StagingExhausted => refuse(RefusalDetail::StagingExhausted),
        Outcome::TransferFailed(error) => EarlyTerminal::TransferFailed(transfer_detail(error)),
        Outcome::StalePlacement => EarlyTerminal::TransferFailed(TransferDetail::StalePlacement),
        Outcome::PeerMetadataUnavailable(_) => {
            EarlyTerminal::TransferFailed(TransferDetail::PeerMetadataUnavailable)
        }
        // CopyNotStarted: the driver withheld the buffer after the socket ended.
        Outcome::Cancelled | Outcome::Aborted | Outcome::CopyNotStarted => EarlyTerminal::Cancelled,
        Outcome::ManagerSessionLost => refuse(RefusalDetail::SessionExpired),
        Outcome::Cleared => EarlyTerminal::Success(CompletionMetadata::None),
        Outcome::Size(length) => EarlyTerminal::Success(CompletionMetadata::Length(length)),
        Outcome::ClearRejected(error) => refuse(match error {
            ClearRpcError::MissingKey => RefusalDetail::MissingKey,
            ClearRpcError::SessionExpired => RefusalDetail::SessionExpired,
            ClearRpcError::Internal => RefusalDetail::BackendFailure,
        }),
        Outcome::SizeQueryRejected(error) => refuse(match error {
            SizeQueryRpcError::MissingKey => RefusalDetail::MissingKey,
            SizeQueryRpcError::SessionExpired => RefusalDetail::SessionExpired,
            SizeQueryRpcError::Internal => RefusalDetail::BackendFailure,
        }),
        Outcome::Stored(_)
        | Outcome::Read(_)
        | Outcome::CopyFailed(_)
        | Outcome::CommitRejected(_) => {
            panic!("the orchestrator produced {outcome:?} before a copy")
        }
    }
}

/// The terminal of an operation after a successful copy.
///
/// Panics on an outcome the orchestrator does not produce after a copy.
pub(crate) fn store(outcome: Outcome) -> StoreTerminal {
    match outcome {
        Outcome::Stored(slot) => {
            StoreTerminal::Success(CompletionMetadata::Placement(placement(slot)))
        }
        Outcome::Read(length) => StoreTerminal::Success(CompletionMetadata::Length(length)),
        Outcome::PutRejected(error) => match put_refusal(error) {
            Some(detail) => StoreTerminal::ResolveRefusal(detail),
            None => StoreTerminal::MutationContention,
        },
        Outcome::TransferFailed(error) => StoreTerminal::TransferFailed(transfer_detail(error)),
        Outcome::StalePlacement => StoreTerminal::TransferFailed(TransferDetail::StalePlacement),
        Outcome::PeerMetadataUnavailable(_) => {
            StoreTerminal::TransferFailed(TransferDetail::PeerMetadataUnavailable)
        }
        Outcome::CommitRejected(error) => StoreTerminal::CommitRejected(match error {
            CommitError::StaleReference => CommitDetail::StaleReference,
            CommitError::BaseVersionMismatch => CommitDetail::BaseVersionMismatch,
            CommitError::SessionExpired => CommitDetail::SessionExpired,
            CommitError::Internal => CommitDetail::BackendFailure,
        }),
        Outcome::Cancelled | Outcome::Aborted => StoreTerminal::Cancelled,
        Outcome::ManagerSessionLost => StoreTerminal::OutcomeUnknown,
        Outcome::GetRejected(_)
        | Outcome::BufferTooSmall(_)
        | Outcome::ValueTooLarge
        | Outcome::StagingExhausted
        | Outcome::CopyFailed(_)
        | Outcome::CopyNotStarted
        | Outcome::Cleared
        | Outcome::Size(_)
        | Outcome::ClearRejected(_)
        | Outcome::SizeQueryRejected(_) => {
            panic!("the orchestrator produced {outcome:?} after a copy")
        }
    }
}

/// Maps `StartPutError` to its refusal detail, or `None` for contention.
const fn put_refusal(error: StartPutError) -> Option<RefusalDetail> {
    match error {
        StartPutError::MutationContention => None,
        StartPutError::KeyAlreadyBound => Some(RefusalDetail::KeyAlreadyBound),
        StartPutError::RetainedGenerationLimit => Some(RefusalDetail::RetainedGenerationLimit),
        StartPutError::InvalidValueSize => Some(RefusalDetail::InvalidValueSize),
        StartPutError::NoEligibleSegment => Some(RefusalDetail::NoEligibleSegment),
        StartPutError::InsufficientCapacity => Some(RefusalDetail::InsufficientCapacity),
        StartPutError::SessionExpired => Some(RefusalDetail::SessionExpired),
        StartPutError::Internal => Some(RefusalDetail::BackendFailure),
    }
}

/// `PeerFenced` has no detail of its own: no transfer was posted, so it is
/// reported as a backend failure.
const fn transfer_detail(error: TransferError) -> TransferDetail {
    match error {
        TransferError::RemoteDisconnected => TransferDetail::RemoteDisconnected,
        TransferError::CompletionLost => TransferDetail::CompletionLost,
        TransferError::BackendFailure | TransferError::PeerFenced => TransferDetail::BackendFailure,
    }
}

/// The orchestrator's form of the connector's copy report.
pub(crate) fn copy_outcome(report: RecordCopyOutcome) -> CopyOutcome {
    match report {
        RecordCopyOutcome::Success => CopyOutcome::Success,
        RecordCopyOutcome::Failed(error) => CopyOutcome::Failed(error),
        RecordCopyOutcome::NotStarted => CopyOutcome::NotStarted,
    }
}

/// The placement a stored slot names.
pub(crate) const fn placement(slot: SlotBufferRef) -> PlacementDescriptor {
    PlacementDescriptor::new(slot.slot_ref(), slot.offset(), slot.length())
}

#[cfg(test)]
mod tests {
    use RefusalDetail as R;
    use nixl_store_types::api::CopySpec;
    use nixl_store_types::internal::{
        AllocationAuthority, AllocationSerial, CompletionKind, CopyError, PeerId, PoolEpoch,
        SegmentId, SegmentRef, SlotRef,
    };

    use nixl_store_ipc::session::{CopyArgs, WireCopy, WireDevice};

    use super::*;

    const LIMITS: IdentifierLimits = IdentifierLimits::new(8, 8);

    fn namespace() -> Namespace {
        Namespace::try_new(b"ns", LIMITS).unwrap()
    }

    fn slot() -> SlotBufferRef {
        let slot_ref = SlotRef::new(
            SegmentRef::new(
                PeerId::new(9),
                SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
            ),
            PoolEpoch::INITIAL,
            AllocationSerial::new(1),
        );
        SlotBufferRef::new(slot_ref, 16, 100)
    }

    fn put(upsert: bool) -> Request {
        let args = CopyArgs {
            length: 100,
            copy: WireCopy::Callback,
            device: WireDevice::CpuDram,
        };
        if upsert {
            Request::Upsert(args)
        } else {
            Request::Put(args)
        }
    }

    fn get() -> Request {
        Request::Get(CopyArgs {
            length: 64,
            copy: WireCopy::Auto,
            device: WireDevice::CpuDram,
        })
    }

    #[test]
    fn submission_converts_each_request_kind() {
        let object_id = nixl_store_types::internal::ObjectId::new(
            namespace(),
            Key::try_new(b"key", LIMITS).unwrap(),
        );
        for (upsert, expected) in [(false, PutRequestKind::Put), (true, PutRequestKind::Upsert)] {
            let Submission::Put {
                request,
                kind,
                device,
            } = submission(&namespace(), LIMITS, b"key", put(upsert))
            else {
                panic!("expected a put submission");
            };
            assert_eq!(request.object_id(), &object_id);
            assert_eq!(request.value_length(), 100);
            assert_eq!(request.copy_spec(), CopySpec::Callback);
            assert_eq!(kind, expected);
            assert_eq!(device, MemoryType::CpuDram);
        }
        let Submission::Get { request, device } = submission(&namespace(), LIMITS, b"key", get())
        else {
            panic!("expected a get submission");
        };
        assert_eq!(request.object_id(), &object_id);
        assert_eq!(request.buffer_capacity(), 64);
        assert_eq!(request.copy_spec(), CopySpec::Auto);
        assert_eq!(device, MemoryType::CpuDram);
        let Submission::SizeQuery(object) =
            submission(&namespace(), LIMITS, b"key", Request::SizeQuery)
        else {
            panic!("expected a size query submission");
        };
        assert_eq!(object, object_id);
        let Submission::Clear(object) = submission(&namespace(), LIMITS, b"key", Request::Clear)
        else {
            panic!("expected a clear submission");
        };
        assert_eq!(object, object_id);

        let vram_args = CopyArgs {
            length: 48,
            copy: WireCopy::Auto,
            device: WireDevice::Vram,
        };
        for (req, expected) in [
            (Request::Put(vram_args), PutRequestKind::Put),
            (Request::Upsert(vram_args), PutRequestKind::Upsert),
        ] {
            let Submission::Put {
                request,
                kind,
                device,
            } = submission(&namespace(), LIMITS, b"key", req)
            else {
                panic!("expected a vram put submission");
            };
            assert_eq!(request.value_length(), 48);
            assert_eq!(kind, expected);
            assert_eq!(device, MemoryType::Vram);
        }
        let Submission::Get { request, device } =
            submission(&namespace(), LIMITS, b"key", Request::Get(vram_args))
        else {
            panic!("expected a vram get submission");
        };
        assert_eq!(request.buffer_capacity(), 48);
        assert_eq!(device, MemoryType::Vram);
    }

    #[test]
    fn a_key_over_the_limit_is_an_invalid_key() {
        let long = [b'k'; 9];
        for request in [put(false), put(true), get()] {
            assert!(matches!(
                submission(&namespace(), LIMITS, &long, request),
                Submission::Refuse(EarlyTerminal::ResolveRefusal(R::InvalidKey))
            ));
        }
    }

    #[test]
    fn refusals_map_to_early_terminals() {
        use AdmissionError as A;
        use RequestRefusal as Q;
        let refuse = EarlyTerminal::ResolveRefusal;
        let rows = [
            (SubmitError::Refused(Q::KeyTooLong), refuse(R::InvalidKey)),
            (
                SubmitError::Refused(Q::ManagerMessageTooLarge {
                    size: 300,
                    maximum: 256,
                }),
                refuse(R::InvalidKey),
            ),
            (
                SubmitError::Refused(Q::NamespaceMismatch),
                refuse(R::NamespaceMismatch),
            ),
            (
                SubmitError::Refused(Q::UnsupportedDevice),
                refuse(R::UnsupportedDevice),
            ),
            (
                SubmitError::Refused(Q::UnsupportedCopySpec),
                refuse(R::UnexpectedCopySpec),
            ),
            (
                SubmitError::Refused(Q::EmptyValue),
                refuse(R::InvalidValueSize),
            ),
            (
                SubmitError::Refused(Q::EmptyDestination),
                refuse(R::BufferTooSmall),
            ),
            (SubmitError::NotAdmitted(A::Busy), refuse(R::Busy)),
            (
                SubmitError::NotAdmitted(A::Closed),
                EarlyTerminal::Cancelled,
            ),
            (
                SubmitError::NotAdmitted(A::UnknownSession),
                refuse(R::BackendFailure),
            ),
            (
                SubmitError::NotAdmitted(A::DuplicateSession),
                refuse(R::BackendFailure),
            ),
            (
                SubmitError::NotAdmitted(A::TooManySessions),
                refuse(R::BackendFailure),
            ),
            (
                SubmitError::Route(RouteError::ShardStopped),
                refuse(R::BackendFailure),
            ),
        ];
        for (error, terminal) in rows {
            assert_eq!(refusal(error), Some(terminal), "{error:?}");
        }
    }

    #[test]
    fn duplicate_operation_is_not_a_refusal() {
        assert_eq!(
            refusal(SubmitError::Route(RouteError::DuplicateOperation)),
            None
        );
    }

    #[test]
    fn outcomes_map_to_early_terminals() {
        use EarlyTerminal as E;
        let refuse = E::ResolveRefusal;
        let rows = [
            (
                Outcome::PutRejected(StartPutError::KeyAlreadyBound),
                refuse(R::KeyAlreadyBound),
            ),
            (
                Outcome::PutRejected(StartPutError::MutationContention),
                E::MutationContention,
            ),
            (
                Outcome::PutRejected(StartPutError::RetainedGenerationLimit),
                refuse(R::RetainedGenerationLimit),
            ),
            (
                Outcome::PutRejected(StartPutError::InvalidValueSize),
                refuse(R::InvalidValueSize),
            ),
            (
                Outcome::PutRejected(StartPutError::NoEligibleSegment),
                refuse(R::NoEligibleSegment),
            ),
            (
                Outcome::PutRejected(StartPutError::InsufficientCapacity),
                refuse(R::InsufficientCapacity),
            ),
            (
                Outcome::PutRejected(StartPutError::SessionExpired),
                refuse(R::SessionExpired),
            ),
            (
                Outcome::PutRejected(StartPutError::Internal),
                refuse(R::BackendFailure),
            ),
            (
                Outcome::GetRejected(StartGetError::MissingKey),
                refuse(R::MissingKey),
            ),
            (
                Outcome::GetRejected(StartGetError::StaleReference),
                refuse(R::StaleReference),
            ),
            (
                Outcome::GetRejected(StartGetError::SessionExpired),
                refuse(R::SessionExpired),
            ),
            (
                Outcome::GetRejected(StartGetError::Internal),
                refuse(R::BackendFailure),
            ),
            (
                Outcome::Size(42),
                E::Success(CompletionMetadata::Length(42)),
            ),
            (
                Outcome::SizeQueryRejected(SizeQueryRpcError::MissingKey),
                refuse(R::MissingKey),
            ),
            (
                Outcome::SizeQueryRejected(SizeQueryRpcError::SessionExpired),
                refuse(R::SessionExpired),
            ),
            (
                Outcome::SizeQueryRejected(SizeQueryRpcError::Internal),
                refuse(R::BackendFailure),
            ),
            (Outcome::Cleared, E::Success(CompletionMetadata::None)),
            (
                Outcome::ClearRejected(ClearRpcError::MissingKey),
                refuse(R::MissingKey),
            ),
            (
                Outcome::ClearRejected(ClearRpcError::SessionExpired),
                refuse(R::SessionExpired),
            ),
            (
                Outcome::ClearRejected(ClearRpcError::Internal),
                refuse(R::BackendFailure),
            ),
            (Outcome::BufferTooSmall(10), refuse(R::BufferTooSmall)),
            (Outcome::ValueTooLarge, refuse(R::InvalidValueSize)),
            (Outcome::StagingExhausted, refuse(R::StagingExhausted)),
            (
                Outcome::TransferFailed(TransferError::RemoteDisconnected),
                E::TransferFailed(TransferDetail::RemoteDisconnected),
            ),
            (
                Outcome::TransferFailed(TransferError::BackendFailure),
                E::TransferFailed(TransferDetail::BackendFailure),
            ),
            (
                Outcome::TransferFailed(TransferError::CompletionLost),
                E::TransferFailed(TransferDetail::CompletionLost),
            ),
            // PeerFenced has no detail of its own: no transfer was posted.
            (
                Outcome::TransferFailed(TransferError::PeerFenced),
                E::TransferFailed(TransferDetail::BackendFailure),
            ),
            (
                Outcome::StalePlacement,
                E::TransferFailed(TransferDetail::StalePlacement),
            ),
            (
                Outcome::PeerMetadataUnavailable(
                    nixl_store_types::internal::StableMetadataQueryRpcError::SessionExpired,
                ),
                E::TransferFailed(TransferDetail::PeerMetadataUnavailable),
            ),
            (Outcome::Cancelled, E::Cancelled),
            (Outcome::Aborted, E::Cancelled),
            (Outcome::CopyNotStarted, E::Cancelled),
            (Outcome::ManagerSessionLost, refuse(R::SessionExpired)),
        ];
        for (outcome, terminal) in rows {
            assert_eq!(early(outcome), terminal, "{outcome:?}");
        }
    }

    #[test]
    fn outcomes_map_to_store_terminals() {
        use StoreTerminal as S;
        let refuse = S::ResolveRefusal;
        let rows = [
            (
                Outcome::Stored(slot()),
                S::Success(CompletionMetadata::Placement(placement(slot()))),
            ),
            (
                Outcome::Read(42),
                S::Success(CompletionMetadata::Length(42)),
            ),
            (
                Outcome::PutRejected(StartPutError::KeyAlreadyBound),
                refuse(R::KeyAlreadyBound),
            ),
            (
                Outcome::PutRejected(StartPutError::RetainedGenerationLimit),
                refuse(R::RetainedGenerationLimit),
            ),
            (
                Outcome::PutRejected(StartPutError::InvalidValueSize),
                refuse(R::InvalidValueSize),
            ),
            (
                Outcome::PutRejected(StartPutError::NoEligibleSegment),
                refuse(R::NoEligibleSegment),
            ),
            (
                Outcome::PutRejected(StartPutError::InsufficientCapacity),
                refuse(R::InsufficientCapacity),
            ),
            (
                Outcome::PutRejected(StartPutError::SessionExpired),
                refuse(R::SessionExpired),
            ),
            (
                Outcome::PutRejected(StartPutError::MutationContention),
                S::MutationContention,
            ),
            (
                Outcome::PutRejected(StartPutError::Internal),
                refuse(R::BackendFailure),
            ),
            (
                Outcome::TransferFailed(TransferError::RemoteDisconnected),
                S::TransferFailed(TransferDetail::RemoteDisconnected),
            ),
            (
                Outcome::TransferFailed(TransferError::PeerFenced),
                S::TransferFailed(TransferDetail::BackendFailure),
            ),
            (
                Outcome::StalePlacement,
                S::TransferFailed(TransferDetail::StalePlacement),
            ),
            (
                Outcome::PeerMetadataUnavailable(
                    nixl_store_types::internal::StableMetadataQueryRpcError::SessionExpired,
                ),
                S::TransferFailed(TransferDetail::PeerMetadataUnavailable),
            ),
            (
                Outcome::CommitRejected(CommitError::StaleReference),
                S::CommitRejected(CommitDetail::StaleReference),
            ),
            (
                Outcome::CommitRejected(CommitError::BaseVersionMismatch),
                S::CommitRejected(CommitDetail::BaseVersionMismatch),
            ),
            (
                Outcome::CommitRejected(CommitError::SessionExpired),
                S::CommitRejected(CommitDetail::SessionExpired),
            ),
            (
                Outcome::CommitRejected(CommitError::Internal),
                S::CommitRejected(CommitDetail::BackendFailure),
            ),
            (Outcome::Cancelled, S::Cancelled),
            (Outcome::Aborted, S::Cancelled),
            (Outcome::ManagerSessionLost, S::OutcomeUnknown),
        ];
        for (outcome, terminal) in rows {
            assert_eq!(store(outcome), terminal, "{outcome:?}");
        }
    }

    fn put_rejections(kind: CompletionKind) -> Vec<Outcome> {
        let mut rejections = vec![
            StartPutError::RetainedGenerationLimit,
            StartPutError::InvalidValueSize,
            StartPutError::NoEligibleSegment,
            StartPutError::InsufficientCapacity,
            StartPutError::SessionExpired,
            StartPutError::MutationContention,
            StartPutError::Internal,
        ];
        // The orchestrator ends an upsert's KeyAlreadyBound as Internal.
        if kind == CompletionKind::Put {
            rejections.push(StartPutError::KeyAlreadyBound);
        }
        rejections.into_iter().map(Outcome::PutRejected).collect()
    }

    /// Every outcome the orchestrator produces for a record kind, with no copy
    /// phase, as the spec's "Record `Accepted`" column lists them.
    fn early_outcomes(kind: CompletionKind) -> Vec<Outcome> {
        use nixl_store_types::internal::StableMetadataQueryRpcError as Rpc;
        let transfers = || {
            [
                TransferError::RemoteDisconnected,
                TransferError::CompletionLost,
                TransferError::BackendFailure,
                TransferError::PeerFenced,
            ]
            .map(Outcome::TransferFailed)
        };
        let mut outcomes = vec![Outcome::Aborted, Outcome::ManagerSessionLost];
        let copies = [
            Outcome::ValueTooLarge,
            Outcome::StagingExhausted,
            Outcome::CopyNotStarted,
        ];
        match kind {
            CompletionKind::Put | CompletionKind::Upsert => {
                outcomes.extend(put_rejections(kind));
                outcomes.push(Outcome::Cancelled);
                outcomes.extend(copies);
            }
            CompletionKind::Get => {
                outcomes.extend(
                    [
                        StartGetError::MissingKey,
                        StartGetError::StaleReference,
                        StartGetError::SessionExpired,
                        StartGetError::Internal,
                    ]
                    .map(Outcome::GetRejected),
                );
                outcomes.push(Outcome::BufferTooSmall(10));
                outcomes.extend(transfers());
                outcomes.push(Outcome::StalePlacement);
                outcomes.push(Outcome::PeerMetadataUnavailable(Rpc::SessionExpired));
                outcomes.extend(copies);
            }
            CompletionKind::SizeQuery => {
                outcomes.push(Outcome::Size(42));
                outcomes.extend(
                    [
                        SizeQueryRpcError::MissingKey,
                        SizeQueryRpcError::SessionExpired,
                        SizeQueryRpcError::Internal,
                    ]
                    .map(Outcome::SizeQueryRejected),
                );
            }
            CompletionKind::Clear => {
                outcomes.push(Outcome::Cleared);
                outcomes.extend(
                    [
                        ClearRpcError::MissingKey,
                        ClearRpcError::SessionExpired,
                        ClearRpcError::Internal,
                    ]
                    .map(Outcome::ClearRejected),
                );
            }
        }
        outcomes
    }

    /// Every outcome the orchestrator produces for a record kind after a
    /// successful copy, as the spec's "After a successful copy" column lists
    /// them.
    fn store_outcomes(kind: CompletionKind) -> Vec<Outcome> {
        use nixl_store_types::internal::StableMetadataQueryRpcError as Rpc;
        match kind {
            CompletionKind::Put | CompletionKind::Upsert => {
                let mut outcomes = vec![
                    Outcome::Stored(slot()),
                    Outcome::StalePlacement,
                    Outcome::PeerMetadataUnavailable(Rpc::SessionExpired),
                    Outcome::Cancelled,
                    Outcome::Aborted,
                    Outcome::ManagerSessionLost,
                ];
                outcomes.extend(put_rejections(kind));
                outcomes.extend(
                    [
                        TransferError::RemoteDisconnected,
                        TransferError::CompletionLost,
                        TransferError::BackendFailure,
                        TransferError::PeerFenced,
                    ]
                    .map(Outcome::TransferFailed),
                );
                outcomes.extend(
                    [
                        CommitError::StaleReference,
                        CommitError::BaseVersionMismatch,
                        CommitError::SessionExpired,
                        CommitError::Internal,
                    ]
                    .map(Outcome::CommitRejected),
                );
                outcomes
            }
            CompletionKind::Get => vec![Outcome::Read(42)],
            // Neither has a copy phase.
            CompletionKind::SizeQuery | CompletionKind::Clear => Vec::new(),
        }
    }

    /// The terminals the mapping gives are ones the records accept for the
    /// record's kind: a refused terminal panics the driver.
    #[test]
    fn mapped_terminals_follow_the_record_kind_rules() {
        use nixl_store_types::internal::{CopyOutcome as Copy, PeerTerminal, combine_terminal};
        for kind in [
            CompletionKind::Put,
            CompletionKind::Upsert,
            CompletionKind::Get,
            CompletionKind::SizeQuery,
            CompletionKind::Clear,
        ] {
            for outcome in early_outcomes(kind) {
                let peer = PeerTerminal::Result(early(outcome).result(kind));
                assert!(
                    combine_terminal(kind, None, peer).is_ok(),
                    "{kind:?}: {outcome:?} before a copy gives {peer:?}"
                );
            }
            for outcome in store_outcomes(kind) {
                let peer = PeerTerminal::Result(store(outcome).result(kind));
                assert!(
                    combine_terminal(kind, Some(Copy::Success), peer).is_ok(),
                    "{kind:?}: {outcome:?} after a copy gives {peer:?}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "before a copy")]
    fn a_store_outcome_before_a_copy_panics() {
        early(Outcome::Stored(slot()));
    }

    #[test]
    #[should_panic(expected = "after a copy")]
    fn a_resolve_outcome_after_a_copy_panics() {
        store(Outcome::GetRejected(StartGetError::MissingKey));
    }

    #[test]
    fn copy_reports_convert_to_orchestrator_outcomes() {
        assert_eq!(
            copy_outcome(RecordCopyOutcome::Success),
            CopyOutcome::Success
        );
        assert_eq!(
            copy_outcome(RecordCopyOutcome::NotStarted),
            CopyOutcome::NotStarted
        );
        assert_eq!(
            copy_outcome(RecordCopyOutcome::Failed(CopyError::CallbackFailed)),
            CopyOutcome::Failed(CopyError::CallbackFailed)
        );
    }

    #[test]
    fn placement_keeps_every_field_of_the_slot() {
        let slot = slot();
        let placed = placement(slot);
        assert_eq!(placed.slot_ref(), slot.slot_ref());
        assert_eq!(placed.segment_id(), slot.segment_id());
        assert_eq!(placed.offset(), slot.offset());
        assert_eq!(placed.length(), slot.length());
    }
}
