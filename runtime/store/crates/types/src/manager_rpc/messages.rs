// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Business-message conversions. Transport envelopes and generic-response policy
//! remain the responsibility of the endpoint adapters.

use super::{WireToDomainError, wire};
use crate::api::{Key, Namespace};
use crate::internal as d;

fn required<T>(value: Option<T>, field: &'static str) -> Result<T, WireToDomainError> {
    value.ok_or(WireToDomainError::MissingField { field })
}

fn nonzero(value: u64, field: &'static str) -> Result<u64, WireToDomainError> {
    if value == 0 {
        Err(WireToDomainError::OutOfRange { field })
    } else {
        Ok(value)
    }
}

fn unsupported(field: &'static str, value: i32) -> WireToDomainError {
    WireToDomainError::UnsupportedEnumValue { field, value }
}

pub fn object_id_to_wire(object: &d::ObjectId) -> wire::ObjectId {
    wire::ObjectId {
        namespace: object.namespace().as_bytes().to_vec(),
        key: object.key().as_bytes().to_vec(),
    }
}

fn object_id_from_wire(
    object: Option<wire::ObjectId>,
    limits: d::IdentifierLimits,
    field: &'static str,
) -> Result<d::ObjectId, WireToDomainError> {
    let object = required(object, field)?;
    let namespace = Namespace::try_new(&object.namespace, limits).map_err(|_| {
        WireToDomainError::OutOfRange {
            field: "object_id.namespace",
        }
    })?;
    let key = Key::try_new(&object.key, limits).map_err(|_| WireToDomainError::OutOfRange {
        field: "object_id.key",
    })?;
    Ok(d::ObjectId::new(namespace, key))
}

pub fn slot_ref_to_wire(slot: d::SlotRef) -> wire::SlotRef {
    let segment = slot.segment_ref();
    wire::SlotRef {
        peer_id: segment.peer_id().get(),
        pool_epoch: slot.pool_epoch().get(),
        segment_id: Some(segment_id_to_wire(segment.segment_id())),
        allocation_serial: slot.allocation_serial().get(),
    }
}

pub fn slot_ref_from_wire(slot: wire::SlotRef) -> Result<d::SlotRef, WireToDomainError> {
    let segment_id = segment_id_from_wire(required(slot.segment_id, "slot_ref.segment_id")?)?;
    let peer = d::PeerId::new(nonzero(slot.peer_id, "slot_ref.peer_id")?);
    let epoch = d::PoolEpoch::new(nonzero(slot.pool_epoch, "slot_ref.pool_epoch")?);
    let serial = d::AllocationSerial::new(nonzero(
        slot.allocation_serial,
        "slot_ref.allocation_serial",
    )?);
    Ok(d::SlotRef::new(
        d::SegmentRef::new(peer, segment_id),
        epoch,
        serial,
    ))
}
fn segment_id_to_wire(segment: d::SegmentId) -> wire::SegmentId {
    wire::SegmentId {
        id: segment.get(),
        allocation_authority: match segment.allocation_authority() {
            d::AllocationAuthority::Manager => wire::AllocationAuthority::Manager as i32,
            d::AllocationAuthority::NsClient => wire::AllocationAuthority::Nsclient as i32,
        },
    }
}

fn segment_id_from_wire(segment: wire::SegmentId) -> Result<d::SegmentId, WireToDomainError> {
    let authority = match wire::AllocationAuthority::try_from(segment.allocation_authority) {
        Ok(wire::AllocationAuthority::Manager) => d::AllocationAuthority::Manager,
        Ok(wire::AllocationAuthority::Nsclient) => d::AllocationAuthority::NsClient,
        _ => {
            return Err(unsupported(
                "segment_id.allocation_authority",
                segment.allocation_authority,
            ));
        }
    };
    d::SegmentId::try_new(nonzero(segment.id, "segment_id.id")?, authority).map_err(|_| {
        WireToDomainError::OutOfRange {
            field: "segment_id.id",
        }
    })
}

fn slot_buffer_to_wire(buffer: d::SlotBufferRef) -> wire::SlotBufferRef {
    wire::SlotBufferRef {
        slot_ref: Some(slot_ref_to_wire(buffer.slot_ref())),
        offset: buffer.offset(),
        length: buffer.length(),
    }
}

fn slot_buffer_from_wire(
    buffer: wire::SlotBufferRef,
) -> Result<d::SlotBufferRef, WireToDomainError> {
    nonzero(buffer.length, "slot_buffer.length")?;
    buffer
        .offset
        .checked_add(buffer.length)
        .ok_or(WireToDomainError::OutOfRange {
            field: "slot_buffer.range",
        })?;
    Ok(d::SlotBufferRef::new(
        slot_ref_from_wire(required(buffer.slot_ref, "slot_buffer.slot_ref")?)?,
        buffer.offset,
        buffer.length,
    ))
}

pub(super) fn capacity_report_from_wire(report: wire::CapacityReport) -> d::CapacityReport {
    d::CapacityReport::new(
        d::CapacityReportSeq::new(report.report_seq),
        report
            .by_size_class
            .into_iter()
            .map(|class| {
                d::SizeClassCapacity::new(
                    class.slot_size_bytes,
                    class.total_count,
                    class.free_count,
                    class.free_capacity_bytes,
                )
            })
            .collect(),
        report.largest_allocatable_extent_bytes,
    )
}

pub(super) fn capacity_report_to_wire(report: &d::CapacityReport) -> wire::CapacityReport {
    wire::CapacityReport {
        report_seq: report.report_seq().get(),
        by_size_class: report
            .by_size_class()
            .iter()
            .map(|class| wire::SizeClassCapacity {
                slot_size_bytes: class.slot_size_bytes(),
                total_count: class.total_count(),
                free_count: class.free_count(),
                free_capacity_bytes: class.free_capacity_bytes(),
            })
            .collect(),
        largest_allocatable_extent_bytes: report.largest_allocatable_extent_bytes(),
    }
}

pub fn start_put_request_from_wire(
    request: wire::StartPutRequest,
    limits: d::IdentifierLimits,
) -> Result<d::StartPutRequest, WireToDomainError> {
    let object = object_id_from_wire(request.object_id, limits, "start_put.object_id")?;
    let capacity = request.capacity_report.map(capacity_report_from_wire);
    let proposal = request
        .local_proposal
        .map(|buffer| slot_buffer_from_wire(*buffer))
        .transpose()?;
    let domain = match wire::PutRequestKind::try_from(request.request_kind) {
        Ok(wire::PutRequestKind::Put) => {
            d::StartPutRequest::new(object, request.value_length, capacity)
        }
        Ok(wire::PutRequestKind::Upsert) => {
            d::StartPutRequest::new_upsert(object, request.value_length, capacity)
        }
        _ => return Err(unsupported("start_put.request_kind", request.request_kind)),
    };
    let Some(buffer) = proposal else {
        return Ok(domain);
    };
    d::LocalSlotProposal::new(buffer)
        .and_then(|proposal| domain.with_local_proposal(proposal))
        .map_err(|_| WireToDomainError::OutOfRange {
            field: "start_put.local_proposal",
        })
}

pub fn start_put_request_to_wire(request: &d::StartPutRequest) -> wire::StartPutRequest {
    wire::StartPutRequest {
        object_id: Some(object_id_to_wire(request.object_id())),
        value_length: request.value_length(),
        capacity_report: request.capacity_report().map(capacity_report_to_wire),
        request_kind: match request.request_kind() {
            d::PutRequestKind::Put => wire::PutRequestKind::Put as i32,
            d::PutRequestKind::Upsert => wire::PutRequestKind::Upsert as i32,
        },
        local_proposal: request
            .local_proposal()
            .map(|proposal| Box::new(slot_buffer_to_wire(proposal.buffer()))),
    }
}

pub fn commit_request_from_wire(
    request: wire::CommitRequest,
    limits: d::IdentifierLimits,
) -> Result<d::CommitRequest, WireToDomainError> {
    Ok(d::CommitRequest::new_upsert(
        object_id_from_wire(request.object_id, limits, "commit.object_id")?,
        slot_ref_from_wire(required(request.slot_ref, "commit.slot_ref")?)?,
        d::RequestSeq::new(nonzero(
            request.mutation_request_seq,
            "commit.mutation_request_seq",
        )?),
        request.base_version.map(slot_ref_from_wire).transpose()?,
    ))
}

pub fn commit_request_to_wire(request: &d::CommitRequest) -> wire::CommitRequest {
    wire::CommitRequest {
        object_id: Some(object_id_to_wire(request.object_id())),
        slot_ref: Some(slot_ref_to_wire(request.slot_ref())),
        mutation_request_seq: request.mutation_request_seq().get(),
        base_version: request.base_version().map(slot_ref_to_wire),
    }
}

pub fn abort_put_request_to_wire(request: &d::AbortPutRequest) -> wire::AbortPutRequest {
    wire::AbortPutRequest {
        object_id: Some(object_id_to_wire(request.object_id())),
        slot_ref: request.slot_ref().map(slot_ref_to_wire),
        mutation_request_seq: request.mutation_request_seq().get(),
    }
}

pub fn start_get_request_from_wire(
    request: wire::StartGetRequest,
    limits: d::IdentifierLimits,
) -> Result<d::StartGetRequest, WireToDomainError> {
    Ok(d::StartGetRequest::new(
        object_id_from_wire(request.object_id, limits, "start_get.object_id")?,
        d::AcquireSeqNum::new(nonzero(
            request.acquire_seq_num,
            "start_get.acquire_seq_num",
        )?),
        request.destination_capacity,
    ))
}

pub fn start_get_request_to_wire(request: &d::StartGetRequest) -> wire::StartGetRequest {
    wire::StartGetRequest {
        object_id: Some(object_id_to_wire(request.object_id())),
        acquire_seq_num: request.acquire_seq_num().get(),
        destination_capacity: request.destination_capacity(),
    }
}

pub fn clear_request_from_wire(
    request: wire::ClearRequest,
    limits: d::IdentifierLimits,
) -> Result<d::ClearRequest, WireToDomainError> {
    Ok(d::ClearRequest::new(object_id_from_wire(
        request.object_id,
        limits,
        "clear.object_id",
    )?))
}

pub fn clear_request_to_wire(request: &d::ClearRequest) -> wire::ClearRequest {
    wire::ClearRequest {
        object_id: Some(object_id_to_wire(request.object_id())),
    }
}

pub fn size_query_request_from_wire(
    request: wire::SizeQueryRequest,
    limits: d::IdentifierLimits,
) -> Result<d::SizeQueryRequest, WireToDomainError> {
    Ok(d::SizeQueryRequest::new(object_id_from_wire(
        request.object_id,
        limits,
        "size_query.object_id",
    )?))
}

pub fn size_query_request_to_wire(request: &d::SizeQueryRequest) -> wire::SizeQueryRequest {
    wire::SizeQueryRequest {
        object_id: Some(object_id_to_wire(request.object_id())),
    }
}

pub fn stable_metadata_query_request_from_wire(
    request: wire::StableMetadataQueryRequest,
) -> Result<d::StableMetadataQueryRequest, WireToDomainError> {
    Ok(d::StableMetadataQueryRequest::new(d::SegmentRef::new(
        d::PeerId::new(nonzero(request.peer_id, "stable_metadata_query.peer_id")?),
        segment_id_from_wire(required(
            request.segment_id,
            "stable_metadata_query.segment_id",
        )?)?,
    )))
}

pub fn stable_metadata_query_request_to_wire(
    request: &d::StableMetadataQueryRequest,
) -> wire::StableMetadataQueryRequest {
    wire::StableMetadataQueryRequest {
        peer_id: request.segment_ref().peer_id().get(),
        segment_id: Some(segment_id_to_wire(request.segment_ref().segment_id())),
    }
}

pub fn completion_notif_from_wire(
    request: wire::CompletionNotif,
) -> Result<d::CompletionNotif, WireToDomainError> {
    let completions = request
        .completions
        .into_iter()
        .map(|completion| {
            Ok(d::CompletionRecord::new(
                d::PeerId::new(nonzero(completion.peer_id, "completion.peer_id")?),
                d::AcquireSeqNum::new(nonzero(
                    completion.acquire_seq_num,
                    "completion.acquire_seq_num",
                )?),
            ))
        })
        .collect::<Result<_, WireToDomainError>>()?;
    Ok(d::CompletionNotif::new(completions))
}

pub fn completion_notif_to_wire(records: &[d::CompletionRecord]) -> wire::CompletionNotif {
    wire::CompletionNotif {
        completions: records
            .iter()
            .map(|completion| wire::CompletionRecord {
                peer_id: completion.peer_id().get(),
                acquire_seq_num: completion.acquire_seq_num().get(),
            })
            .collect(),
    }
}

pub fn write_failed_from_wire(
    request: wire::WriteFailed,
) -> Result<d::WriteFailed, WireToDomainError> {
    let reason = match wire::WriteFailureReason::try_from(request.reason) {
        Ok(wire::WriteFailureReason::RemoteDisconnected) => {
            d::WriteFailureReason::RemoteDisconnected
        }
        Ok(wire::WriteFailureReason::BackendFailure) => d::WriteFailureReason::BackendFailure,
        Ok(wire::WriteFailureReason::CompletionLost) => d::WriteFailureReason::CompletionLost,
        _ => return Err(unsupported("write_failed.reason", request.reason)),
    };
    Ok(d::WriteFailed::new(
        slot_ref_from_wire(required(request.slot_ref, "write_failed.slot_ref")?)?,
        reason,
    ))
}

pub fn write_failed_to_wire(request: &d::WriteFailed) -> wire::WriteFailed {
    wire::WriteFailed {
        slot_ref: Some(slot_ref_to_wire(request.slot_ref())),
        reason: match request.reason() {
            d::WriteFailureReason::RemoteDisconnected => {
                wire::WriteFailureReason::RemoteDisconnected as i32
            }
            d::WriteFailureReason::BackendFailure => {
                wire::WriteFailureReason::BackendFailure as i32
            }
            d::WriteFailureReason::CompletionLost => {
                wire::WriteFailureReason::CompletionLost as i32
            }
        },
    }
}

fn put_placement_to_wire(placement: d::Placement) -> wire::PutPlacement {
    use wire::put_placement::Placement;
    wire::PutPlacement {
        placement: Some(match placement {
            d::Placement::Local { segment_id } => {
                Placement::LocalSegment(segment_id_to_wire(segment_id))
            }
            d::Placement::Global { buffer } => Placement::GlobalBuffer(slot_buffer_to_wire(buffer)),
            d::Placement::LocalAccepted { buffer } => {
                Placement::LocalAccepted(slot_buffer_to_wire(buffer))
            }
        }),
    }
}

fn put_placement_from_wire(
    placement: wire::PutPlacement,
) -> Result<d::Placement, WireToDomainError> {
    match required(placement.placement, "start_put.placement")? {
        wire::put_placement::Placement::LocalSegment(segment) => {
            let segment_id = segment_id_from_wire(segment)?;
            if segment_id.allocation_authority() != d::AllocationAuthority::NsClient {
                return Err(WireToDomainError::OutOfRange {
                    field: "start_put.local_segment",
                });
            }
            Ok(d::Placement::Local { segment_id })
        }
        wire::put_placement::Placement::GlobalBuffer(buffer) => {
            let buffer = slot_buffer_from_wire(buffer)?;
            if buffer.segment_id().allocation_authority() != d::AllocationAuthority::Manager {
                return Err(WireToDomainError::OutOfRange {
                    field: "start_put.global_buffer",
                });
            }
            Ok(d::Placement::Global { buffer })
        }
        wire::put_placement::Placement::LocalAccepted(buffer) => {
            let buffer = slot_buffer_from_wire(buffer)?;
            if buffer.segment_id().allocation_authority() != d::AllocationAuthority::NsClient {
                return Err(WireToDomainError::OutOfRange {
                    field: "start_put.local_accepted",
                });
            }
            Ok(d::Placement::LocalAccepted { buffer })
        }
    }
}

pub fn start_put_response_to_wire(response: d::StartPutResponse) -> wire::StartPutResponse {
    use wire::start_put_response::Outcome;
    wire::StartPutResponse {
        outcome: Some(match response {
            d::StartPutResponse::Put { placement } => {
                Outcome::Put(put_placement_to_wire(placement))
            }
            d::StartPutResponse::Update {
                placement,
                base_version,
            } => {
                let placement =
                    put_placement_to_wire(placement)
                        .placement
                        .map(|placement| match placement {
                            wire::put_placement::Placement::LocalSegment(segment) => {
                                wire::update_placement::Placement::LocalSegment(segment)
                            }
                            wire::put_placement::Placement::GlobalBuffer(buffer) => {
                                wire::update_placement::Placement::GlobalBuffer(buffer)
                            }
                            wire::put_placement::Placement::LocalAccepted(buffer) => {
                                wire::update_placement::Placement::LocalAccepted(buffer)
                            }
                        });
                Outcome::Update(wire::UpdatePlacement {
                    base_version: Some(slot_ref_to_wire(base_version)),
                    placement,
                })
            }
            d::StartPutResponse::Rejected { error } => Outcome::Rejected(wire::StartPutRejected {
                code: match error {
                    d::StartPutError::KeyAlreadyBound => {
                        wire::StartPutRejectionCode::KeyAlreadyBound
                    }
                    d::StartPutError::MutationContention => {
                        wire::StartPutRejectionCode::MutationContention
                    }
                    d::StartPutError::RetainedGenerationLimit => {
                        wire::StartPutRejectionCode::RetainedGenerationLimit
                    }
                    d::StartPutError::InvalidValueSize => {
                        wire::StartPutRejectionCode::InvalidValueSize
                    }
                    d::StartPutError::NoEligibleSegment => {
                        wire::StartPutRejectionCode::NoEligibleSegment
                    }
                    d::StartPutError::InsufficientCapacity => {
                        wire::StartPutRejectionCode::InsufficientCapacity
                    }
                    d::StartPutError::SessionExpired => wire::StartPutRejectionCode::SessionExpired,
                    d::StartPutError::Internal => wire::StartPutRejectionCode::Internal,
                } as i32,
            }),
        }),
    }
}

pub fn start_put_response_from_wire(
    response: wire::StartPutResponse,
    _limits: d::IdentifierLimits,
) -> Result<d::StartPutResponse, WireToDomainError> {
    use wire::start_put_response::Outcome;
    Ok(
        match required(response.outcome, "start_put_response.outcome")? {
            Outcome::Put(placement) => d::StartPutResponse::Put {
                placement: put_placement_from_wire(placement)?,
            },
            Outcome::Update(update) => {
                let placement = required(update.placement, "start_put_response.placement")?;
                let placement = match placement {
                    wire::update_placement::Placement::LocalSegment(segment) => {
                        wire::put_placement::Placement::LocalSegment(segment)
                    }
                    wire::update_placement::Placement::GlobalBuffer(buffer) => {
                        wire::put_placement::Placement::GlobalBuffer(buffer)
                    }
                    wire::update_placement::Placement::LocalAccepted(buffer) => {
                        wire::put_placement::Placement::LocalAccepted(buffer)
                    }
                };
                d::StartPutResponse::Update {
                    placement: put_placement_from_wire(wire::PutPlacement {
                        placement: Some(placement),
                    })?,
                    base_version: slot_ref_from_wire(required(
                        update.base_version,
                        "start_put_response.base_version",
                    )?)?,
                }
            }
            Outcome::Rejected(rejected) => d::StartPutResponse::Rejected {
                error: match wire::StartPutRejectionCode::try_from(rejected.code) {
                    Ok(wire::StartPutRejectionCode::KeyAlreadyBound) => {
                        d::StartPutError::KeyAlreadyBound
                    }
                    Ok(wire::StartPutRejectionCode::MutationContention) => {
                        d::StartPutError::MutationContention
                    }
                    Ok(wire::StartPutRejectionCode::RetainedGenerationLimit) => {
                        d::StartPutError::RetainedGenerationLimit
                    }
                    Ok(wire::StartPutRejectionCode::InvalidValueSize) => {
                        d::StartPutError::InvalidValueSize
                    }
                    Ok(wire::StartPutRejectionCode::NoEligibleSegment) => {
                        d::StartPutError::NoEligibleSegment
                    }
                    Ok(wire::StartPutRejectionCode::InsufficientCapacity) => {
                        d::StartPutError::InsufficientCapacity
                    }
                    Ok(wire::StartPutRejectionCode::SessionExpired) => {
                        d::StartPutError::SessionExpired
                    }
                    Ok(wire::StartPutRejectionCode::Internal) => d::StartPutError::Internal,
                    _ => return Err(unsupported("start_put_response.rejected", rejected.code)),
                },
            },
        },
    )
}

pub fn commit_response_to_wire(response: d::CommitResponse) -> wire::CommitResponse {
    use wire::commit_response::Outcome;
    wire::CommitResponse {
        outcome: Some(match response {
            d::CommitResponse::Committed { publish } => Outcome::Committed(wire::Committed {
                publish: publish.map(|publish| wire::LocalPublish {
                    object_id: Some(object_id_to_wire(publish.object_id())),
                    slot_ref: Some(slot_ref_to_wire(publish.slot_ref())),
                    value_length: publish.value_length(),
                }),
            }),
            d::CommitResponse::Cancelled => Outcome::Cancelled(wire::Cancelled {}),
            d::CommitResponse::Rejected { error } => Outcome::Rejected(wire::CommitRejected {
                code: match error {
                    d::CommitError::StaleReference => wire::CommitRejectionCode::StaleReference,
                    d::CommitError::BaseVersionMismatch => {
                        wire::CommitRejectionCode::BaseVersionMismatch
                    }
                    d::CommitError::SessionExpired => wire::CommitRejectionCode::SessionExpired,
                    d::CommitError::Internal => wire::CommitRejectionCode::Internal,
                } as i32,
            }),
        }),
    }
}

pub fn commit_response_from_wire(
    response: wire::CommitResponse,
    limits: d::IdentifierLimits,
) -> Result<d::CommitResponse, WireToDomainError> {
    use wire::commit_response::Outcome;
    Ok(
        match required(response.outcome, "commit_response.outcome")? {
            Outcome::Committed(committed) => d::CommitResponse::Committed {
                publish: committed
                    .publish
                    .map(|publish| {
                        Ok(d::LocalPublish::new(
                            object_id_from_wire(
                                publish.object_id,
                                limits,
                                "commit_response.publish.object_id",
                            )?,
                            slot_ref_from_wire(required(
                                publish.slot_ref,
                                "commit_response.publish.slot_ref",
                            )?)?,
                            nonzero(publish.value_length, "commit_response.publish.value_length")?,
                        ))
                    })
                    .transpose()?,
            },
            Outcome::Cancelled(_) => d::CommitResponse::Cancelled,
            Outcome::Rejected(rejected) => d::CommitResponse::Rejected {
                error: match wire::CommitRejectionCode::try_from(rejected.code) {
                    Ok(wire::CommitRejectionCode::StaleReference) => d::CommitError::StaleReference,
                    Ok(wire::CommitRejectionCode::BaseVersionMismatch) => {
                        d::CommitError::BaseVersionMismatch
                    }
                    Ok(wire::CommitRejectionCode::SessionExpired) => d::CommitError::SessionExpired,
                    Ok(wire::CommitRejectionCode::Internal) => d::CommitError::Internal,
                    _ => return Err(unsupported("commit_response.rejected", rejected.code)),
                },
            },
        },
    )
}

pub fn abort_put_response_from_wire(
    response: wire::AbortPutResponse,
    _limits: d::IdentifierLimits,
) -> Result<d::AbortPutResponse, WireToDomainError> {
    use wire::abort_put_response::Outcome;
    Ok(
        match required(response.outcome, "abort_put_response.outcome")? {
            Outcome::Aborted(_) => d::AbortPutResponse::Aborted,
            Outcome::Rejected(rejected) => d::AbortPutResponse::Rejected {
                error: match wire::AbortPutRejectionCode::try_from(rejected.code) {
                    Ok(wire::AbortPutRejectionCode::NotFound) => d::AbortPutError::NotFound,
                    Ok(wire::AbortPutRejectionCode::SessionExpired) => {
                        d::AbortPutError::SessionExpired
                    }
                    Ok(wire::AbortPutRejectionCode::Internal) => d::AbortPutError::Internal,
                    _ => return Err(unsupported("abort_put_response.rejected", rejected.code)),
                },
            },
        },
    )
}

pub fn start_get_response_to_wire(response: d::StartGetResponse) -> wire::StartGetResponse {
    use wire::start_get_response::Outcome;
    wire::StartGetResponse {
        outcome: Some(match response {
            d::StartGetResponse::Acquired { buffer } => {
                Outcome::Acquired(slot_buffer_to_wire(buffer))
            }
            d::StartGetResponse::Rejected { error } => Outcome::Rejected(match error {
                d::StartGetError::MissingKey => wire::StartGetRejectionCode::MissingKey,
                d::StartGetError::StaleReference => wire::StartGetRejectionCode::StaleReference,
                d::StartGetError::SessionExpired => wire::StartGetRejectionCode::SessionExpired,
                d::StartGetError::Internal => wire::StartGetRejectionCode::Internal,
            } as i32),
            d::StartGetResponse::BufferTooSmall { required_length } => {
                Outcome::BufferTooSmall(required_length)
            }
        }),
    }
}

pub fn start_get_response_from_wire(
    response: wire::StartGetResponse,
    _limits: d::IdentifierLimits,
) -> Result<d::StartGetResponse, WireToDomainError> {
    use wire::start_get_response::Outcome;
    Ok(
        match required(response.outcome, "start_get_response.outcome")? {
            Outcome::Acquired(buffer) => d::StartGetResponse::Acquired {
                buffer: slot_buffer_from_wire(buffer)?,
            },
            Outcome::Rejected(code) => d::StartGetResponse::Rejected {
                error: match wire::StartGetRejectionCode::try_from(code) {
                    Ok(wire::StartGetRejectionCode::MissingKey) => d::StartGetError::MissingKey,
                    Ok(wire::StartGetRejectionCode::StaleReference) => {
                        d::StartGetError::StaleReference
                    }
                    Ok(wire::StartGetRejectionCode::SessionExpired) => {
                        d::StartGetError::SessionExpired
                    }
                    Ok(wire::StartGetRejectionCode::Internal) => d::StartGetError::Internal,
                    _ => return Err(unsupported("start_get_response.rejected", code)),
                },
            },
            Outcome::BufferTooSmall(required_length) => d::StartGetResponse::BufferTooSmall {
                required_length: nonzero(required_length, "start_get_response.buffer_too_small")?,
            },
        },
    )
}

pub fn clear_response_to_wire(response: d::ClearResponse) -> wire::ClearResponse {
    use wire::clear_response::Outcome;
    wire::ClearResponse {
        outcome: Some(match response {
            d::ClearResponse::Completed => Outcome::Completed(wire::ClearCompleted {}),
            d::ClearResponse::Rejected { error } => Outcome::Rejected(wire::ClearRejected {
                code: match error {
                    d::ClearRpcError::MissingKey => wire::ClearRejectionCode::MissingKey,
                    d::ClearRpcError::SessionExpired => wire::ClearRejectionCode::SessionExpired,
                    d::ClearRpcError::Internal => wire::ClearRejectionCode::Internal,
                } as i32,
            }),
        }),
    }
}

pub fn clear_response_from_wire(
    response: wire::ClearResponse,
) -> Result<d::ClearResponse, WireToDomainError> {
    use wire::clear_response::Outcome;
    Ok(
        match required(response.outcome, "clear_response.outcome")? {
            Outcome::Completed(_) => d::ClearResponse::Completed,
            Outcome::Rejected(rejected) => d::ClearResponse::Rejected {
                error: match wire::ClearRejectionCode::try_from(rejected.code) {
                    Ok(wire::ClearRejectionCode::MissingKey) => d::ClearRpcError::MissingKey,
                    Ok(wire::ClearRejectionCode::SessionExpired) => {
                        d::ClearRpcError::SessionExpired
                    }
                    Ok(wire::ClearRejectionCode::Internal) => d::ClearRpcError::Internal,
                    // TODO: The domain does not expose AlreadyClearing separately.
                    _ => return Err(unsupported("clear_response.rejected", rejected.code)),
                },
            },
        },
    )
}

pub fn size_query_response_to_wire(response: d::SizeQueryResponse) -> wire::SizeQueryResponse {
    use wire::size_query_response::Outcome;
    wire::SizeQueryResponse {
        outcome: Some(match response {
            d::SizeQueryResponse::Size { value_length } => {
                Outcome::Size(wire::ObjectSize { value_length })
            }
            d::SizeQueryResponse::Rejected { error } => {
                Outcome::Rejected(wire::SizeQueryRejected {
                    code: match error {
                        d::SizeQueryRpcError::MissingKey => {
                            wire::SizeQueryRejectionCode::MissingKey
                        }
                        d::SizeQueryRpcError::SessionExpired => {
                            wire::SizeQueryRejectionCode::SessionExpired
                        }
                        d::SizeQueryRpcError::Internal => wire::SizeQueryRejectionCode::Internal,
                    } as i32,
                })
            }
        }),
    }
}

pub fn size_query_response_from_wire(
    response: wire::SizeQueryResponse,
    _limits: d::IdentifierLimits,
) -> Result<d::SizeQueryResponse, WireToDomainError> {
    use wire::size_query_response::Outcome;
    Ok(
        match required(response.outcome, "size_query_response.outcome")? {
            Outcome::Size(size) => d::SizeQueryResponse::Size {
                value_length: size.value_length,
            },
            Outcome::Rejected(rejected) => d::SizeQueryResponse::Rejected {
                error: match wire::SizeQueryRejectionCode::try_from(rejected.code) {
                    Ok(wire::SizeQueryRejectionCode::MissingKey) => {
                        d::SizeQueryRpcError::MissingKey
                    }
                    Ok(wire::SizeQueryRejectionCode::SessionExpired) => {
                        d::SizeQueryRpcError::SessionExpired
                    }
                    Ok(wire::SizeQueryRejectionCode::Internal) => d::SizeQueryRpcError::Internal,
                    _ => return Err(unsupported("size_query_response.rejected", rejected.code)),
                },
            },
        },
    )
}

pub fn stable_metadata_query_response_to_wire(
    response: d::StableMetadataQueryResponse,
) -> wire::StableMetadataQueryResponse {
    use wire::stable_metadata_query_response::Outcome;
    wire::StableMetadataQueryResponse {
        outcome: Some(match response {
            d::StableMetadataQueryResponse::Metadata(metadata) => {
                // Destructuring by name moves the owned strings and blobs and
                // makes a field added to either domain type a compile error.
                let d::StableSegmentMetadata {
                    pool_epoch,
                    remote_descriptor:
                        d::NixlRemoteDescriptor {
                            base_address,
                            device_id,
                            memory_type,
                            remote_agent,
                        },
                    transport_metadata,
                    connection_metadata,
                } = metadata;
                Outcome::Metadata(wire::StableSegmentMetadata {
                    pool_epoch: pool_epoch.get(),
                    base_address,
                    device_id,
                    memory_type: match memory_type {
                        d::MemoryType::CpuDram => wire::MemoryType::CpuDram as i32,
                    },
                    remote_agent,
                    transport_metadata,
                    connection_metadata,
                })
            }
            d::StableMetadataQueryResponse::Rejected { error } => {
                Outcome::Rejected(wire::StableMetadataQueryRejected {
                    code: match error {
                        d::StableMetadataQueryRpcError::UnknownSegment => {
                            wire::StableMetadataQueryRejectionCode::UnknownSegment
                        }
                        d::StableMetadataQueryRpcError::SessionExpired => {
                            wire::StableMetadataQueryRejectionCode::SessionExpired
                        }
                        d::StableMetadataQueryRpcError::Internal => {
                            wire::StableMetadataQueryRejectionCode::Internal
                        }
                    } as i32,
                })
            }
        }),
    }
}

pub fn stable_metadata_query_response_from_wire(
    response: wire::StableMetadataQueryResponse,
    _limits: d::IdentifierLimits,
) -> Result<d::StableMetadataQueryResponse, WireToDomainError> {
    use wire::stable_metadata_query_response::Outcome;
    Ok(
        match required(response.outcome, "stable_metadata_query_response.outcome")? {
            Outcome::Metadata(metadata) => {
                let memory_type = match wire::MemoryType::try_from(metadata.memory_type) {
                    Ok(wire::MemoryType::CpuDram) => d::MemoryType::CpuDram,
                    _ => {
                        return Err(unsupported(
                            "stable_metadata.memory_type",
                            metadata.memory_type,
                        ));
                    }
                };
                d::StableMetadataQueryResponse::Metadata(d::StableSegmentMetadata::new(
                    d::PoolEpoch::new(nonzero(metadata.pool_epoch, "stable_metadata.pool_epoch")?),
                    d::NixlRemoteDescriptor::new(
                        metadata.base_address,
                        metadata.device_id,
                        memory_type,
                        metadata.remote_agent,
                    ),
                    metadata.transport_metadata,
                    metadata.connection_metadata,
                ))
            }
            Outcome::Rejected(rejected) => d::StableMetadataQueryResponse::Rejected {
                error: match wire::StableMetadataQueryRejectionCode::try_from(rejected.code) {
                    Ok(wire::StableMetadataQueryRejectionCode::UnknownSegment) => {
                        d::StableMetadataQueryRpcError::UnknownSegment
                    }
                    Ok(wire::StableMetadataQueryRejectionCode::SessionExpired) => {
                        d::StableMetadataQueryRpcError::SessionExpired
                    }
                    Ok(wire::StableMetadataQueryRejectionCode::Internal) => {
                        d::StableMetadataQueryRpcError::Internal
                    }
                    _ => {
                        return Err(unsupported(
                            "stable_metadata_query_response.rejected",
                            rejected.code,
                        ));
                    }
                },
            },
        },
    )
}

fn fence_owner_to_wire(owner: d::FenceOwner) -> wire::FenceOwner {
    wire::FenceOwner {
        peer_id: owner.peer_id().get(),
        session_id: owner.session_id().get(),
        request_seq: owner.request_seq().get(),
    }
}

fn fence_owner_from_wire(
    owner: Option<wire::FenceOwner>,
    field: &'static str,
) -> Result<d::FenceOwner, WireToDomainError> {
    let owner = required(owner, field)?;
    Ok(d::FenceOwner::new(
        d::PeerId::new(owner.peer_id),
        d::RpcSessionId::new(owner.session_id),
        d::RequestSeq::new(nonzero(owner.request_seq, "fence_owner.request_seq")?),
    ))
}

pub fn install_read_fence_to_wire(request: &d::InstallReadFence) -> wire::InstallReadFence {
    wire::InstallReadFence {
        fence_owner: Some(fence_owner_to_wire(request.fence_owner())),
        object_id: Some(object_id_to_wire(request.object_id())),
        old_slot_ref: Some(slot_ref_to_wire(request.slot_ref())),
        kind: match request.kind() {
            d::ReadFenceKind::Hold => wire::ReadFenceKind::Hold,
            d::ReadFenceKind::Remove => wire::ReadFenceKind::Remove,
        } as i32,
    }
}

pub fn install_read_fence_from_wire(
    request: wire::InstallReadFence,
    limits: d::IdentifierLimits,
) -> Result<d::InstallReadFence, WireToDomainError> {
    let kind = match wire::ReadFenceKind::try_from(request.kind) {
        Ok(wire::ReadFenceKind::Hold) => d::ReadFenceKind::Hold,
        Ok(wire::ReadFenceKind::Remove) => d::ReadFenceKind::Remove,
        _ => return Err(unsupported("install_read_fence.kind", request.kind)),
    };
    Ok(d::InstallReadFence::new(
        fence_owner_from_wire(request.fence_owner, "install_read_fence.fence_owner")?,
        object_id_from_wire(request.object_id, limits, "install_read_fence.object_id")?,
        slot_ref_from_wire(required(
            request.old_slot_ref,
            "install_read_fence.old_slot_ref",
        )?)?,
        kind,
    ))
}

pub fn read_fence_installed_to_wire(response: &d::ReadFenceInstalled) -> wire::ReadFenceInstalled {
    wire::ReadFenceInstalled {
        fence_owner: Some(fence_owner_to_wire(response.fence_owner())),
        object_id: Some(object_id_to_wire(response.object_id())),
        old_slot_ref: Some(slot_ref_to_wire(response.slot_ref())),
    }
}

pub fn read_fence_installed_from_wire(
    response: wire::ReadFenceInstalled,
    limits: d::IdentifierLimits,
) -> Result<d::ReadFenceInstalled, WireToDomainError> {
    Ok(d::ReadFenceInstalled::new(
        fence_owner_from_wire(response.fence_owner, "read_fence_installed.fence_owner")?,
        object_id_from_wire(response.object_id, limits, "read_fence_installed.object_id")?,
        slot_ref_from_wire(required(
            response.old_slot_ref,
            "read_fence_installed.old_slot_ref",
        )?)?,
    ))
}

pub fn resolve_read_fence_to_wire(request: &d::ResolveReadFence) -> wire::ResolveReadFence {
    use wire::resolve_read_fence::Resolution;
    wire::ResolveReadFence {
        fence_owner: Some(fence_owner_to_wire(request.fence_owner())),
        object_id: Some(object_id_to_wire(request.object_id())),
        old_slot_ref: Some(Box::new(slot_ref_to_wire(request.slot_ref()))),
        resolution: Some(match request.resolution() {
            d::FenceResolution::RestoreOld => Resolution::RestoreOld(wire::RestoreOldBinding {}),
            d::FenceResolution::RemoveOld => Resolution::RemoveOld(wire::RemoveOldBinding {}),
            d::FenceResolution::ReplaceWith(slot) => {
                Resolution::ReplaceWith(slot_ref_to_wire(slot))
            }
        }),
    }
}

pub fn resolve_read_fence_from_wire(
    request: wire::ResolveReadFence,
    limits: d::IdentifierLimits,
) -> Result<d::ResolveReadFence, WireToDomainError> {
    use wire::resolve_read_fence::Resolution;
    let fence_owner = fence_owner_from_wire(request.fence_owner, "resolve_read_fence.fence_owner")?;
    let object_id = object_id_from_wire(request.object_id, limits, "resolve_read_fence.object_id")?;
    let slot_ref = slot_ref_from_wire(*required(
        request.old_slot_ref,
        "resolve_read_fence.old_slot_ref",
    )?)?;
    let resolution = match required(request.resolution, "resolve_read_fence.resolution")? {
        Resolution::RestoreOld(_) => d::FenceResolution::RestoreOld,
        Resolution::RemoveOld(_) => d::FenceResolution::RemoveOld,
        Resolution::ReplaceWith(slot) => {
            let new_slot = slot_ref_from_wire(slot)?;
            if new_slot.segment_ref().segment_id().allocation_authority()
                != d::AllocationAuthority::NsClient
            {
                return Err(WireToDomainError::OutOfRange {
                    field: "resolve_read_fence.replace_with.segment_id",
                });
            }
            if new_slot.slot_id().peer_id() != slot_ref.slot_id().peer_id() {
                return Err(WireToDomainError::OutOfRange {
                    field: "resolve_read_fence.replace_with.peer_id",
                });
            }
            d::FenceResolution::ReplaceWith(new_slot)
        }
    };
    Ok(d::ResolveReadFence::new(
        fence_owner,
        object_id,
        slot_ref,
        resolution,
    ))
}

pub fn read_fence_resolved_to_wire(response: &d::ReadFenceResolved) -> wire::ReadFenceResolved {
    wire::ReadFenceResolved {
        fence_owner: Some(fence_owner_to_wire(response.fence_owner())),
        object_id: Some(object_id_to_wire(response.object_id())),
    }
}

pub fn read_fence_resolved_from_wire(
    response: wire::ReadFenceResolved,
    limits: d::IdentifierLimits,
) -> Result<d::ReadFenceResolved, WireToDomainError> {
    Ok(d::ReadFenceResolved::new(
        fence_owner_from_wire(response.fence_owner, "read_fence_resolved.fence_owner")?,
        object_id_from_wire(response.object_id, limits, "read_fence_resolved.object_id")?,
    ))
}

pub fn release_authorization_to_wire(
    request: &d::ReleaseAuthorization,
) -> wire::ReleaseAuthorization {
    wire::ReleaseAuthorization {
        slot_ref: Some(slot_ref_to_wire(request.slot_ref())),
    }
}

pub fn release_authorization_from_wire(
    request: wire::ReleaseAuthorization,
    _limits: d::IdentifierLimits,
) -> Result<d::ReleaseAuthorization, WireToDomainError> {
    Ok(d::ReleaseAuthorization::new(slot_ref_from_wire(required(
        request.slot_ref,
        "release_authorization.slot_ref",
    )?)?))
}

#[cfg(test)]
mod tests {
    use prost::Message as _;

    use super::*;

    const LIMITS: d::IdentifierLimits = d::IdentifierLimits::new(4, 3);

    fn object() -> wire::ObjectId {
        wire::ObjectId {
            namespace: vec![0xff, 0, 1],
            key: vec![0, 1, 0xff, 3],
        }
    }

    fn slot() -> wire::SlotRef {
        wire::SlotRef {
            peer_id: 3,
            pool_epoch: 7,
            segment_id: Some(wire::SegmentId {
                id: 5,
                allocation_authority: wire::AllocationAuthority::Manager as i32,
            }),
            allocation_serial: 11,
        }
    }

    fn global_buffer() -> wire::SlotBufferRef {
        wire::SlotBufferRef {
            slot_ref: Some(slot()),
            offset: 1024,
            length: 37,
        }
    }

    fn local_buffer() -> wire::SlotBufferRef {
        wire::SlotBufferRef {
            slot_ref: Some(wire::SlotRef {
                segment_id: Some(wire::SegmentId {
                    id: 5,
                    allocation_authority: wire::AllocationAuthority::Nsclient as i32,
                }),
                ..slot()
            }),
            offset: 0,
            length: 64,
        }
    }

    fn proposed_put(value_length: u64, buffer: wire::SlotBufferRef) -> wire::StartPutRequest {
        wire::StartPutRequest {
            object_id: Some(object()),
            value_length,
            request_kind: wire::PutRequestKind::Put as i32,
            local_proposal: Some(Box::new(buffer)),
            ..Default::default()
        }
    }

    #[test]
    fn v2_slot_ref_round_trips_both_authorities_and_rejects_legacy_identity() {
        for current in [slot(), local_buffer().slot_ref.unwrap()] {
            assert_eq!(
                slot_ref_to_wire(slot_ref_from_wire(current).unwrap()),
                current
            );
            let missing_serial = wire::SlotRef {
                allocation_serial: 0,
                ..current
            };
            assert!(slot_ref_from_wire(missing_serial).is_err());
            let missing_segment = wire::SlotRef {
                segment_id: None,
                ..current
            };
            assert!(slot_ref_from_wire(missing_segment).is_err());
        }

        // v1 encoded peer=3, index=1, epoch=7, generation=11.
        let legacy = wire::SlotRef::decode(&[8, 3, 16, 1, 24, 7, 32, 11][..]).unwrap();
        assert!(slot_ref_from_wire(legacy).is_err());
    }

    #[test]
    fn start_put_proposal_round_trips_for_put_and_upsert() {
        for kind in [wire::PutRequestKind::Put, wire::PutRequestKind::Upsert] {
            let put = wire::StartPutRequest {
                request_kind: kind as i32,
                ..proposed_put(37, local_buffer())
            };
            let domain = start_put_request_from_wire(put.clone(), LIMITS).unwrap();
            assert_eq!(domain.local_proposal().unwrap().buffer().length(), 64);
            assert_eq!(start_put_request_to_wire(&domain), put);
        }
        let plain = wire::StartPutRequest {
            local_proposal: None,
            ..proposed_put(37, local_buffer())
        };
        let domain = start_put_request_from_wire(plain, LIMITS).unwrap();
        assert_eq!(domain.local_proposal(), None);
    }

    #[test]
    fn start_put_proposal_checks_authority_and_range() {
        assert_eq!(
            start_put_request_from_wire(proposed_put(37, global_buffer()), LIMITS).unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "start_put.local_proposal"
            }
        );
        let overflow = wire::SlotBufferRef {
            offset: u64::MAX,
            ..local_buffer()
        };
        assert_eq!(
            start_put_request_from_wire(proposed_put(37, overflow), LIMITS).unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "slot_buffer.range"
            }
        );
    }

    #[test]
    fn start_put_proposal_shorter_than_value_is_rejected() {
        assert_eq!(
            start_put_request_from_wire(proposed_put(65, local_buffer()), LIMITS).unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "start_put.local_proposal"
            }
        );
        assert!(start_put_request_from_wire(proposed_put(64, local_buffer()), LIMITS).is_ok());
    }

    #[test]
    fn local_accepted_round_trips_in_put_and_update() {
        let buffer = slot_buffer_from_wire(local_buffer()).unwrap();
        let placement = d::Placement::LocalAccepted { buffer };
        let put = d::StartPutResponse::Put {
            placement: placement.clone(),
        };
        let wire_put = start_put_response_to_wire(put.clone());
        assert!(matches!(
            &wire_put.outcome,
            Some(wire::start_put_response::Outcome::Put(wire::PutPlacement {
                placement: Some(wire::put_placement::Placement::LocalAccepted(_))
            }))
        ));
        assert_eq!(start_put_response_from_wire(wire_put, LIMITS).unwrap(), put);

        let update = d::StartPutResponse::Update {
            placement,
            base_version: slot_ref_from_wire(slot()).unwrap(),
        };
        let wire_update = start_put_response_to_wire(update.clone());
        assert!(matches!(
            &wire_update.outcome,
            Some(wire::start_put_response::Outcome::Update(
                wire::UpdatePlacement {
                    placement: Some(wire::update_placement::Placement::LocalAccepted(_)),
                    ..
                }
            ))
        ));
        assert_eq!(
            start_put_response_from_wire(wire_update, LIMITS).unwrap(),
            update
        );
    }

    #[test]
    fn local_accepted_with_manager_authority_is_rejected() {
        let response = wire::StartPutResponse {
            outcome: Some(wire::start_put_response::Outcome::Put(wire::PutPlacement {
                placement: Some(wire::put_placement::Placement::LocalAccepted(
                    global_buffer(),
                )),
            })),
        };
        assert_eq!(
            start_put_response_from_wire(response, LIMITS).unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "start_put.local_accepted"
            }
        );
    }

    fn fence_owner() -> wire::FenceOwner {
        wire::FenceOwner {
            peer_id: 3,
            session_id: 4,
            request_seq: 5,
        }
    }

    fn domain_object() -> d::ObjectId {
        object_id_from_wire(Some(object()), LIMITS, "test.object_id").unwrap()
    }

    #[test]
    fn fence_messages_round_trip() {
        let owner = d::FenceOwner::new(
            d::PeerId::new(3),
            d::RpcSessionId::new(4),
            d::RequestSeq::new(5),
        );
        let wire_slot = local_buffer().slot_ref.unwrap();
        let slot = slot_ref_from_wire(wire_slot).unwrap();
        let replacement = slot_ref_from_wire(wire::SlotRef {
            allocation_serial: 12,
            ..wire_slot
        })
        .unwrap();

        for kind in [d::ReadFenceKind::Hold, d::ReadFenceKind::Remove] {
            let install = d::InstallReadFence::new(owner, domain_object(), slot, kind);
            assert_eq!(
                install_read_fence_from_wire(install_read_fence_to_wire(&install), LIMITS).unwrap(),
                install
            );
        }
        let installed = d::ReadFenceInstalled::new(owner, domain_object(), slot);
        assert_eq!(
            read_fence_installed_from_wire(read_fence_installed_to_wire(&installed), LIMITS)
                .unwrap(),
            installed
        );
        for resolution in [
            d::FenceResolution::RestoreOld,
            d::FenceResolution::RemoveOld,
            d::FenceResolution::ReplaceWith(replacement),
        ] {
            let resolve = d::ResolveReadFence::new(owner, domain_object(), slot, resolution);
            assert_eq!(
                resolve_read_fence_from_wire(resolve_read_fence_to_wire(&resolve), LIMITS).unwrap(),
                resolve
            );
        }
        let resolved = d::ReadFenceResolved::new(owner, domain_object());
        assert_eq!(
            read_fence_resolved_from_wire(read_fence_resolved_to_wire(&resolved), LIMITS).unwrap(),
            resolved
        );
        let release = d::ReleaseAuthorization::new(slot);
        assert_eq!(
            release_authorization_from_wire(release_authorization_to_wire(&release), LIMITS)
                .unwrap(),
            release
        );
    }

    #[test]
    fn resolve_read_fence_replace_with_requires_same_peer_local_slot() {
        let owner = d::FenceOwner::new(
            d::PeerId::new(11),
            d::RpcSessionId::new(4),
            d::RequestSeq::new(5),
        );
        let local = local_buffer().slot_ref.unwrap();
        let old_slot = slot_ref_from_wire(local).unwrap();
        let global_replacement = slot_ref_from_wire(slot()).unwrap();
        let foreign_replacement = slot_ref_from_wire(wire::SlotRef {
            peer_id: 9,
            allocation_serial: 12,
            ..local
        })
        .unwrap();

        let bad_global = resolve_read_fence_to_wire(&d::ResolveReadFence::new(
            owner,
            domain_object(),
            old_slot,
            d::FenceResolution::ReplaceWith(global_replacement),
        ));
        assert_eq!(
            resolve_read_fence_from_wire(bad_global, LIMITS),
            Err(WireToDomainError::OutOfRange {
                field: "resolve_read_fence.replace_with.segment_id",
            })
        );

        let bad_peer = resolve_read_fence_to_wire(&d::ResolveReadFence::new(
            owner,
            domain_object(),
            old_slot,
            d::FenceResolution::ReplaceWith(foreign_replacement),
        ));
        assert_eq!(
            resolve_read_fence_from_wire(bad_peer, LIMITS),
            Err(WireToDomainError::OutOfRange {
                field: "resolve_read_fence.replace_with.peer_id",
            })
        );
    }

    #[test]
    fn fence_messages_require_an_owner() {
        let missing = |field| WireToDomainError::MissingField { field };
        assert_eq!(
            install_read_fence_from_wire(
                wire::InstallReadFence {
                    fence_owner: None,
                    object_id: Some(object()),
                    old_slot_ref: Some(slot()),
                    kind: wire::ReadFenceKind::Hold as i32,
                },
                LIMITS
            )
            .unwrap_err(),
            missing("install_read_fence.fence_owner")
        );
        assert_eq!(
            install_read_fence_from_wire(
                wire::InstallReadFence {
                    fence_owner: Some(fence_owner()),
                    object_id: Some(object()),
                    old_slot_ref: Some(slot()),
                    kind: wire::ReadFenceKind::Unspecified as i32,
                },
                LIMITS
            )
            .unwrap_err(),
            WireToDomainError::UnsupportedEnumValue {
                field: "install_read_fence.kind",
                value: 0,
            }
        );
        assert_eq!(
            read_fence_installed_from_wire(
                wire::ReadFenceInstalled {
                    fence_owner: None,
                    object_id: Some(object()),
                    old_slot_ref: Some(slot()),
                },
                LIMITS
            )
            .unwrap_err(),
            missing("read_fence_installed.fence_owner")
        );
        assert_eq!(
            resolve_read_fence_from_wire(
                wire::ResolveReadFence {
                    fence_owner: None,
                    object_id: Some(object()),
                    old_slot_ref: Some(Box::new(slot())),
                    resolution: Some(wire::resolve_read_fence::Resolution::RemoveOld(
                        wire::RemoveOldBinding {}
                    )),
                },
                LIMITS
            )
            .unwrap_err(),
            missing("resolve_read_fence.fence_owner")
        );
        assert_eq!(
            read_fence_resolved_from_wire(
                wire::ReadFenceResolved {
                    fence_owner: None,
                    object_id: Some(object()),
                },
                LIMITS
            )
            .unwrap_err(),
            missing("read_fence_resolved.fence_owner")
        );
        assert_eq!(
            read_fence_resolved_from_wire(
                wire::ReadFenceResolved {
                    fence_owner: Some(wire::FenceOwner {
                        request_seq: 0,
                        ..fence_owner()
                    }),
                    object_id: Some(object()),
                },
                LIMITS
            )
            .unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "fence_owner.request_seq"
            }
        );
        assert_eq!(
            resolve_read_fence_from_wire(
                wire::ResolveReadFence {
                    fence_owner: Some(fence_owner()),
                    object_id: Some(object()),
                    old_slot_ref: Some(Box::new(slot())),
                    resolution: None,
                },
                LIMITS
            )
            .unwrap_err(),
            missing("resolve_read_fence.resolution")
        );
        assert_eq!(
            resolve_read_fence_from_wire(
                wire::ResolveReadFence {
                    fence_owner: Some(fence_owner()),
                    object_id: Some(object()),
                    old_slot_ref: None,
                    resolution: Some(wire::resolve_read_fence::Resolution::RemoveOld(
                        wire::RemoveOldBinding {}
                    )),
                },
                LIMITS
            )
            .unwrap_err(),
            missing("resolve_read_fence.old_slot_ref")
        );
    }

    #[test]
    fn write_requests_preserve_binary_keys_mutation_identity_and_update_base() {
        let put = wire::StartPutRequest {
            object_id: Some(object()),
            value_length: 37,
            capacity_report: Some(wire::CapacityReport {
                report_seq: 8,
                by_size_class: vec![wire::SizeClassCapacity {
                    slot_size_bytes: 64,
                    total_count: 8,
                    free_count: 2,
                    free_capacity_bytes: 128,
                }],
                largest_allocatable_extent_bytes: Some(64),
            }),
            request_kind: wire::PutRequestKind::Upsert as i32,
            local_proposal: None,
        };
        let domain = start_put_request_from_wire(put.clone(), LIMITS).unwrap();
        assert_eq!(domain.request_kind(), d::PutRequestKind::Upsert);
        assert_eq!(domain.object_id().key().as_bytes(), object().key);
        assert_eq!(start_put_request_to_wire(&domain), put);

        let commit = wire::CommitRequest {
            object_id: Some(object()),
            slot_ref: Some(slot()),
            mutation_request_seq: u64::MAX,
            base_version: Some(wire::SlotRef {
                allocation_serial: 10,
                ..slot()
            }),
        };
        let domain = commit_request_from_wire(commit.clone(), LIMITS).unwrap();
        assert_eq!(domain.mutation_request_seq().get(), u64::MAX);
        assert_eq!(domain.base_version().unwrap().allocation_serial().get(), 10);
        assert_eq!(commit_request_to_wire(&domain), commit);
    }

    #[test]
    fn query_and_notification_requests_keep_their_reference_identity() {
        let get = wire::StartGetRequest {
            object_id: Some(object()),
            acquire_seq_num: u64::MAX,
            destination_capacity: u64::MAX,
        };
        assert_eq!(
            start_get_request_to_wire(&start_get_request_from_wire(get.clone(), LIMITS).unwrap()),
            get
        );
        let metadata = wire::StableMetadataQueryRequest {
            peer_id: 3,
            segment_id: slot().segment_id,
        };
        assert_eq!(
            stable_metadata_query_request_to_wire(
                &stable_metadata_query_request_from_wire(metadata).unwrap()
            ),
            metadata
        );
        let completions = wire::CompletionNotif {
            completions: vec![
                wire::CompletionRecord {
                    peer_id: 3,
                    acquire_seq_num: 9,
                },
                wire::CompletionRecord {
                    peer_id: 3,
                    acquire_seq_num: 2,
                },
            ],
        };
        let decoded = completion_notif_from_wire(completions.clone()).unwrap();
        assert_eq!(completion_notif_to_wire(decoded.completions()), completions);
        let failure = wire::WriteFailed {
            slot_ref: Some(slot()),
            reason: wire::WriteFailureReason::CompletionLost as i32,
        };
        assert_eq!(
            write_failed_to_wire(&write_failed_from_wire(failure).unwrap()),
            failure
        );
    }

    #[test]
    fn get_destination_capacity_preserves_zero_and_full_width_values() {
        for destination_capacity in [0, 37, u64::MAX] {
            let request = wire::StartGetRequest {
                object_id: Some(object()),
                acquire_seq_num: u64::MAX,
                destination_capacity,
            };
            let decoded =
                wire::StartGetRequest::decode(request.encode_to_vec().as_slice()).unwrap();
            let domain = start_get_request_from_wire(decoded, LIMITS).unwrap();
            assert_eq!(domain.destination_capacity(), destination_capacity);
            assert_eq!(start_get_request_to_wire(&domain), request);
        }
    }

    #[test]
    fn get_buffer_too_small_preserves_required_length() {
        for required_length in [1, 37, u64::MAX] {
            let response = wire::StartGetResponse {
                outcome: Some(wire::start_get_response::Outcome::BufferTooSmall(
                    required_length,
                )),
            };
            let decoded =
                wire::StartGetResponse::decode(response.encode_to_vec().as_slice()).unwrap();
            let domain = start_get_response_from_wire(decoded, LIMITS).unwrap();
            assert_eq!(
                domain,
                d::StartGetResponse::BufferTooSmall { required_length }
            );
            assert_eq!(start_get_response_to_wire(domain), response);
        }
    }

    #[test]
    fn request_decoding_rejects_missing_oversized_and_unsupported_fields() {
        let mut put = wire::StartPutRequest {
            object_id: Some(object()),
            value_length: 37,
            request_kind: wire::PutRequestKind::Put as i32,
            ..Default::default()
        };
        put.object_id = None;
        assert!(matches!(
            start_put_request_from_wire(put.clone(), LIMITS),
            Err(WireToDomainError::MissingField {
                field: "start_put.object_id"
            })
        ));
        put.object_id = Some(object());
        assert!(matches!(
            start_put_request_from_wire(put.clone(), d::IdentifierLimits::new(3, 3)),
            Err(WireToDomainError::OutOfRange {
                field: "object_id.key"
            })
        ));
        assert!(matches!(
            start_put_request_from_wire(put.clone(), d::IdentifierLimits::new(4, 2)),
            Err(WireToDomainError::OutOfRange {
                field: "object_id.namespace"
            })
        ));
        put.request_kind = 12345;
        assert!(matches!(
            start_put_request_from_wire(put.clone(), LIMITS),
            Err(WireToDomainError::UnsupportedEnumValue { .. })
        ));
        let commit = wire::CommitRequest {
            object_id: Some(object()),
            slot_ref: Some(slot()),
            mutation_request_seq: 0,
            base_version: None,
        };
        assert!(matches!(
            commit_request_from_wire(commit, LIMITS),
            Err(WireToDomainError::OutOfRange {
                field: "commit.mutation_request_seq"
            })
        ));
        assert!(
            write_failed_from_wire(wire::WriteFailed {
                slot_ref: Some(slot()),
                reason: 0
            })
            .is_err()
        );
        assert!(
            completion_notif_from_wire(wire::CompletionNotif {
                completions: vec![wire::CompletionRecord {
                    peer_id: 3,
                    acquire_seq_num: 0
                }]
            })
            .is_err()
        );
    }

    #[test]
    fn placement_and_commit_responses_preserve_the_fixed_update_identity() {
        let response = wire::StartPutResponse {
            outcome: Some(wire::start_put_response::Outcome::Update(
                wire::UpdatePlacement {
                    base_version: Some(slot()),
                    placement: Some(wire::update_placement::Placement::GlobalBuffer(
                        global_buffer(),
                    )),
                },
            )),
        };
        let domain = start_put_response_from_wire(response, LIMITS).unwrap();
        assert!(matches!(
            &domain,
            d::StartPutResponse::Update {
                placement: d::Placement::Global { .. },
                ..
            }
        ));
        assert_eq!(start_put_response_to_wire(domain), response);
        let response = wire::CommitResponse {
            outcome: Some(wire::commit_response::Outcome::Committed(wire::Committed {
                publish: Some(wire::LocalPublish {
                    object_id: Some(object()),
                    slot_ref: Some(slot()),
                    value_length: 37,
                }),
            })),
        };
        assert_eq!(
            commit_response_to_wire(commit_response_from_wire(response.clone(), LIMITS).unwrap()),
            response
        );
        let acquired = wire::StartGetResponse {
            outcome: Some(wire::start_get_response::Outcome::Acquired(global_buffer())),
        };
        assert_eq!(
            start_get_response_to_wire(start_get_response_from_wire(acquired, LIMITS).unwrap()),
            acquired
        );
    }

    #[test]
    fn typed_response_decoding_rejects_absent_outcomes_and_unknown_rejections() {
        let missing = [
            start_put_response_from_wire(wire::StartPutResponse::default(), LIMITS).map(|_| ()),
            commit_response_from_wire(wire::CommitResponse::default(), LIMITS).map(|_| ()),
            abort_put_response_from_wire(wire::AbortPutResponse::default(), LIMITS).map(|_| ()),
            start_get_response_from_wire(wire::StartGetResponse::default(), LIMITS).map(|_| ()),
            clear_response_from_wire(wire::ClearResponse::default()).map(|_| ()),
            size_query_response_from_wire(wire::SizeQueryResponse::default(), LIMITS).map(|_| ()),
            stable_metadata_query_response_from_wire(
                wire::StableMetadataQueryResponse::default(),
                LIMITS,
            )
            .map(|_| ()),
        ];
        assert!(
            missing
                .into_iter()
                .all(|result| matches!(result, Err(WireToDomainError::MissingField { .. })))
        );
        assert!(matches!(
            start_get_response_from_wire(
                wire::StartGetResponse {
                    outcome: Some(wire::start_get_response::Outcome::Rejected(777))
                },
                LIMITS
            ),
            Err(WireToDomainError::UnsupportedEnumValue { value: 777, .. })
        ));
        assert!(matches!(
            start_get_response_from_wire(
                wire::StartGetResponse {
                    outcome: Some(wire::start_get_response::Outcome::BufferTooSmall(0))
                },
                LIMITS
            ),
            Err(WireToDomainError::OutOfRange {
                field: "start_get_response.buffer_too_small"
            })
        ));
        assert!(
            clear_response_from_wire(wire::ClearResponse {
                outcome: Some(wire::clear_response::Outcome::Rejected(
                    wire::ClearRejected {
                        code: wire::ClearRejectionCode::AlreadyClearing as i32
                    }
                ))
            },)
            .is_err()
        );
    }

    #[test]
    fn acquired_buffers_reject_invalid_identity_authority_and_overflowing_ranges() {
        let mut buffer = global_buffer();
        for bad in [
            wire::SlotBufferRef {
                offset: u64::MAX,
                ..buffer
            },
            wire::SlotBufferRef {
                length: 0,
                ..buffer
            },
            wire::SlotBufferRef {
                slot_ref: None,
                ..buffer
            },
        ] {
            assert!(
                start_get_response_from_wire(
                    wire::StartGetResponse {
                        outcome: Some(wire::start_get_response::Outcome::Acquired(bad))
                    },
                    LIMITS
                )
                .is_err()
            );
        }
        buffer
            .slot_ref
            .as_mut()
            .unwrap()
            .segment_id
            .as_mut()
            .unwrap()
            .allocation_authority = wire::AllocationAuthority::Nsclient as i32;
        let wrong_authority = wire::StartPutResponse {
            outcome: Some(wire::start_put_response::Outcome::Put(wire::PutPlacement {
                placement: Some(wire::put_placement::Placement::GlobalBuffer(buffer)),
            })),
        };
        assert!(start_put_response_from_wire(wrong_authority, LIMITS).is_err());
        assert!(
            slot_ref_from_wire(wire::SlotRef {
                pool_epoch: 0,
                ..slot()
            })
            .is_err()
        );
    }

    #[test]
    fn stable_metadata_preserves_both_metadata_blobs_and_rejects_unknown_memory_types() {
        let response = wire::StableMetadataQueryResponse {
            outcome: Some(wire::stable_metadata_query_response::Outcome::Metadata(
                wire::StableSegmentMetadata {
                    pool_epoch: 9,
                    base_address: 0x4000,
                    device_id: 2,
                    memory_type: wire::MemoryType::CpuDram as i32,
                    remote_agent: "global-agent".to_owned(),
                    transport_metadata: vec![0, 0xff, 2],
                    connection_metadata: vec![3, 0, 4],
                },
            )),
        };
        let domain = stable_metadata_query_response_from_wire(response.clone(), LIMITS).unwrap();
        assert_eq!(stable_metadata_query_response_to_wire(domain), response);
        let mut malformed = response;
        let Some(wire::stable_metadata_query_response::Outcome::Metadata(metadata)) =
            &mut malformed.outcome
        else {
            unreachable!()
        };
        metadata.memory_type = 123;
        assert!(stable_metadata_query_response_from_wire(malformed, LIMITS).is_err());
    }
}
