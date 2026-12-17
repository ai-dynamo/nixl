// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conversion between Manager RPC wire and domain types.
//! Registration queue/frame limits and client identity are transport-owned;
//! RPC fills them before sending.

use crate::internal;
use thiserror::Error;

mod messages;
pub use messages::*;

pub const PROTOCOL_VERSION: internal::ProtocolVersion = internal::ProtocolVersion::new(2);

pub mod wire {
    include!(concat!(env!("OUT_DIR"), "/nixl.store.manager.v2.rs"));
}

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum WireToDomainError {
    #[error("missing required field `{field}`")]
    MissingField { field: &'static str },
    #[error("field `{field}` is unexpected")]
    UnexpectedField { field: &'static str },
    #[error("unsupported value {value} for field `{field}`")]
    UnsupportedEnumValue { field: &'static str, value: i32 },
    #[error("value for field `{field}` is out of range")]
    OutOfRange { field: &'static str },
}

impl TryFrom<wire::RegisterRequest> for internal::RegisterRequest {
    type Error = WireToDomainError;

    fn try_from(request: wire::RegisterRequest) -> Result<Self, Self::Error> {
        let protocol_version = u16::try_from(request.protocol_version)
            .map(internal::ProtocolVersion::new)
            .map_err(|_| WireToDomainError::OutOfRange {
                field: "register.protocol_version",
            })?;
        let segments = request
            .segments
            .into_iter()
            .map(segment_from_wire)
            .collect::<Result<_, _>>()?;
        Ok(Self::new(
            protocol_version,
            segments,
            request.transport_metadata,
        ))
    }
}

impl From<&internal::RegisterRequest> for wire::RegisterRequest {
    fn from(request: &internal::RegisterRequest) -> Self {
        Self {
            protocol_version: u32::from(request.protocol_version().get()),
            segments: request.segments().iter().map(segment_to_wire).collect(),
            transport_metadata: request.transport_metadata().to_vec(),
            incoming_request_queue_capacity: 0,
            client_id: String::new(),
            max_frame_bytes: 0,
        }
    }
}

pub fn register_response_to_wire(response: internal::RegisterResponse) -> wire::RegisterResponse {
    let outcome = match response {
        internal::RegisterResponse::Registered { peer_id, session } => {
            wire::register_response::Outcome::Registered(wire::Registered {
                peer_id: peer_id.get(),
                session_id: session.get(),
            })
        }
        internal::RegisterResponse::ReRegisterPool {
            minimum_next_epochs,
        } => wire::register_response::Outcome::ReRegisterPool(wire::ReRegisterPool {
            minimum_next_epochs: minimum_next_epochs
                .into_iter()
                .map(|epoch| wire::MinimumNextEpoch {
                    segment_id: epoch.segment_id().get(),
                    minimum_next_epoch: epoch.minimum_next_epoch().get(),
                })
                .collect(),
        }),
        internal::RegisterResponse::Rejected { error } => {
            let (code, reason) = register_error_to_wire(error);
            wire::register_response::Outcome::Rejected(wire::RegisterRejected {
                code: code as i32,
                reason: reason.to_owned(),
            })
        }
    };
    wire::RegisterResponse {
        protocol_version: u32::from(PROTOCOL_VERSION.get()),
        outcome: Some(outcome),
        incoming_request_queue_capacity: 0,
        max_frame_bytes: 0,
    }
}

/// Decodes an abort with the store's configured object-identifier limits.
pub fn abort_put_request_from_wire(
    request: wire::AbortPutRequest,
    limits: internal::IdentifierLimits,
) -> Result<internal::AbortPutRequest, WireToDomainError> {
    let object_id = request.object_id.ok_or(WireToDomainError::MissingField {
        field: "abort_put.object_id",
    })?;
    let namespace = crate::api::Namespace::try_new(&object_id.namespace, limits).map_err(|_| {
        WireToDomainError::OutOfRange {
            field: "abort_put.object_id.namespace",
        }
    })?;
    let key = crate::api::Key::try_new(&object_id.key, limits).map_err(|_| {
        WireToDomainError::OutOfRange {
            field: "abort_put.object_id.key",
        }
    })?;
    let object_id = internal::ObjectId::new(namespace, key);
    if request.mutation_request_seq == 0 {
        return Err(WireToDomainError::OutOfRange {
            field: "abort_put.mutation_request_seq",
        });
    }
    let mutation_request_seq = internal::RequestSeq::new(request.mutation_request_seq);
    Ok(match request.slot_ref {
        None => internal::AbortPutRequest::Reserved {
            object_id,
            mutation_request_seq,
        },
        Some(slot_ref) => internal::AbortPutRequest::Allocated {
            object_id,
            slot_ref: slot_ref_from_wire(slot_ref)?,
            mutation_request_seq,
        },
    })
}

pub fn abort_put_response_to_wire(response: internal::AbortPutResponse) -> wire::AbortPutResponse {
    let outcome = match response {
        internal::AbortPutResponse::Aborted => {
            wire::abort_put_response::Outcome::Aborted(wire::Aborted {})
        }
        internal::AbortPutResponse::Rejected { error } => {
            let code = match error {
                internal::AbortPutError::NotFound => wire::AbortPutRejectionCode::NotFound,
                internal::AbortPutError::SessionExpired => {
                    wire::AbortPutRejectionCode::SessionExpired
                }
                internal::AbortPutError::Internal => wire::AbortPutRejectionCode::Internal,
            };
            wire::abort_put_response::Outcome::Rejected(wire::AbortPutRejected {
                code: code as i32,
            })
        }
    };
    wire::AbortPutResponse {
        outcome: Some(outcome),
    }
}

fn register_error_to_wire(
    error: internal::RegisterError,
) -> (wire::RegisterRejectionCode, &'static str) {
    match error {
        internal::RegisterError::UnsupportedProtocolVersion => (
            wire::RegisterRejectionCode::UnsupportedProtocolVersion,
            "unsupported protocol version",
        ),
        internal::RegisterError::SessionExpired => (
            wire::RegisterRejectionCode::SessionExpired,
            "RPC session expired",
        ),
        internal::RegisterError::RegistrationFailed => (
            wire::RegisterRejectionCode::RegistrationFailed,
            "registration failed",
        ),
    }
}

fn segment_from_wire(
    segment: wire::SegmentInfo,
) -> Result<internal::SegmentInfo, WireToDomainError> {
    if segment.segment_id == 0 {
        return Err(WireToDomainError::OutOfRange {
            field: "segment.segment_id",
        });
    }

    let memory_type = match wire::MemoryType::try_from(segment.memory_type) {
        Ok(wire::MemoryType::CpuDram) => internal::MemoryType::CpuDram,
        _ => {
            return Err(WireToDomainError::UnsupportedEnumValue {
                field: "segment.memory_type",
                value: segment.memory_type,
            });
        }
    };
    let allocation_authority =
        match wire::AllocationAuthority::try_from(segment.allocation_authority) {
            Ok(wire::AllocationAuthority::Nsclient) => internal::AllocationAuthority::NsClient,
            Ok(wire::AllocationAuthority::Manager) => internal::AllocationAuthority::Manager,
            _ => {
                return Err(WireToDomainError::UnsupportedEnumValue {
                    field: "segment.allocation_authority",
                    value: segment.allocation_authority,
                });
            }
        };
    let constraints = segment
        .allocation_constraints
        .ok_or(WireToDomainError::MissingField {
            field: "segment.allocation_constraints",
        })?;
    let capacity = match (allocation_authority, segment.capacity_report) {
        (internal::AllocationAuthority::NsClient, Some(report)) => {
            internal::SegmentCapacity::NsClient(messages::capacity_report_from_wire(report))
        }
        (internal::AllocationAuthority::NsClient, None) => {
            return Err(WireToDomainError::MissingField {
                field: "segment.capacity_report",
            });
        }
        (internal::AllocationAuthority::Manager, Some(_)) => {
            return Err(WireToDomainError::UnexpectedField {
                field: "segment.capacity_report",
            });
        }
        (internal::AllocationAuthority::Manager, None) => internal::SegmentCapacity::Manager,
    };
    let segment_id = internal::SegmentId::try_new(segment.segment_id, allocation_authority)
        .map_err(|_| WireToDomainError::OutOfRange {
            field: "segment.segment_id",
        })?;
    Ok(internal::SegmentInfo::new(
        segment_id,
        internal::RegionId::new(segment.region_id),
        internal::PoolEpoch::new(segment.pool_epoch),
        internal::NixlRemoteDescriptor::new(
            segment.base_address,
            segment.device_id,
            memory_type,
            segment.remote_agent,
        ),
        capacity,
        internal::AllocationConstraints::new(
            constraints.minimum_object_size_bytes,
            constraints.maximum_object_size_bytes,
            constraints.alignment_bytes,
        ),
        segment.total_capacity_bytes,
        segment.transport_metadata,
    ))
}

fn segment_to_wire(segment: &internal::SegmentInfo) -> wire::SegmentInfo {
    wire::SegmentInfo {
        segment_id: segment.segment_id().get(),
        region_id: segment.region_id().get(),
        pool_epoch: segment.pool_epoch().get(),
        memory_type: match segment.memory_type() {
            internal::MemoryType::CpuDram => wire::MemoryType::CpuDram as i32,
        },
        allocation_authority: match segment.allocation_authority() {
            internal::AllocationAuthority::NsClient => wire::AllocationAuthority::Nsclient as i32,
            internal::AllocationAuthority::Manager => wire::AllocationAuthority::Manager as i32,
        },
        allocation_constraints: Some(wire::AllocationConstraints {
            minimum_object_size_bytes: segment.allocation_constraints().minimum_object_size_bytes(),
            maximum_object_size_bytes: segment.allocation_constraints().maximum_object_size_bytes(),
            alignment_bytes: segment.allocation_constraints().alignment_bytes(),
        }),
        total_capacity_bytes: segment.total_capacity_bytes(),
        capacity_report: segment
            .capacity_report()
            .map(messages::capacity_report_to_wire),
        transport_metadata: segment.transport_metadata().to_vec(),
        base_address: segment.remote_descriptor().base_address(),
        device_id: segment.remote_descriptor().device_id(),
        remote_agent: segment.remote_descriptor().remote_agent().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn abort_request(slot_ref: Option<wire::SlotRef>) -> wire::AbortPutRequest {
        wire::AbortPutRequest {
            object_id: Some(wire::ObjectId {
                namespace: vec![0, 0xff, 1],
                key: vec![0xfe, 0, 1, 2],
            }),
            slot_ref,
            mutation_request_seq: u64::MAX,
        }
    }

    #[test]
    fn abort_conversion_preserves_both_placement_states_and_mutation_identity() {
        let limits = internal::IdentifierLimits::new(4, 3);
        for slot_ref in [
            None,
            Some(wire::SlotRef {
                peer_id: 17,
                pool_epoch: 3,
                segment_id: Some(wire::SegmentId {
                    id: 5,
                    allocation_authority: wire::AllocationAuthority::Manager as i32,
                }),
                allocation_serial: u64::MAX,
            }),
        ] {
            let allocated = slot_ref.is_some();
            let request = abort_put_request_from_wire(abort_request(slot_ref), limits).unwrap();
            assert_eq!(request.object_id().namespace().as_bytes(), &[0, 0xff, 1]);
            assert_eq!(request.object_id().key().as_bytes(), &[0xfe, 0, 1, 2]);
            assert_eq!(request.mutation_request_seq().get(), u64::MAX);
            if allocated {
                assert!(matches!(
                    request,
                    internal::AbortPutRequest::Allocated { .. }
                ));
                let slot = request.slot_ref().unwrap();
                assert_eq!(slot.slot_id().peer_id().get(), 17);
                assert_eq!(slot.pool_epoch().get(), 3);
                assert_eq!(slot.allocation_serial().get(), u64::MAX);
            } else {
                assert!(matches!(
                    request,
                    internal::AbortPutRequest::Reserved { .. }
                ));
                assert!(request.slot_ref().is_none());
            }
        }
    }

    #[test]
    fn abort_requires_object_identity_and_original_mutation_sequence() {
        let limits = internal::IdentifierLimits::new(4, 3);
        let mut request = abort_request(None);
        request.object_id = None;
        assert_eq!(
            abort_put_request_from_wire(request, limits).unwrap_err(),
            WireToDomainError::MissingField {
                field: "abort_put.object_id",
            },
        );

        let mut request = abort_request(None);
        request.mutation_request_seq = 0;
        assert_eq!(
            abort_put_request_from_wire(request, limits).unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "abort_put.mutation_request_seq",
            },
        );
    }

    #[test]
    fn abort_enforces_configured_key_and_namespace_limits() {
        for (limits, field) in [
            (
                internal::IdentifierLimits::new(3, 3),
                "abort_put.object_id.key",
            ),
            (
                internal::IdentifierLimits::new(4, 2),
                "abort_put.object_id.namespace",
            ),
        ] {
            assert_eq!(
                abort_put_request_from_wire(abort_request(None), limits).unwrap_err(),
                WireToDomainError::OutOfRange { field },
            );
        }
        // Identifier lengths exactly at their configured limits are accepted.
        abort_put_request_from_wire(abort_request(None), internal::IdentifierLimits::new(4, 3))
            .unwrap();
    }

    #[test]
    fn abort_preserves_empty_identifiers_when_the_configured_limits_allow_them() {
        let request = abort_put_request_from_wire(
            wire::AbortPutRequest {
                object_id: Some(wire::ObjectId::default()),
                slot_ref: None,
                mutation_request_seq: 1,
            },
            internal::IdentifierLimits::new(0, 0),
        )
        .unwrap();
        assert!(request.object_id().namespace().as_bytes().is_empty());
        assert!(request.object_id().key().as_bytes().is_empty());
        assert_eq!(request.mutation_request_seq().get(), 1);
    }

    #[test]
    fn abort_response_conversion_encodes_success_and_all_rejections() {
        use prost::Message as _;

        let response = abort_put_response_to_wire(internal::AbortPutResponse::Aborted);
        assert_eq!(
            wire::AbortPutResponse::decode(response.encode_to_vec().as_slice())
                .unwrap()
                .outcome,
            Some(wire::abort_put_response::Outcome::Aborted(wire::Aborted {})),
        );
        for (error, code) in [
            (
                internal::AbortPutError::NotFound,
                wire::AbortPutRejectionCode::NotFound,
            ),
            (
                internal::AbortPutError::SessionExpired,
                wire::AbortPutRejectionCode::SessionExpired,
            ),
            (
                internal::AbortPutError::Internal,
                wire::AbortPutRejectionCode::Internal,
            ),
        ] {
            let response =
                abort_put_response_to_wire(internal::AbortPutResponse::Rejected { error });
            assert_eq!(
                wire::AbortPutResponse::decode(response.encode_to_vec().as_slice())
                    .unwrap()
                    .outcome,
                Some(wire::abort_put_response::Outcome::Rejected(
                    wire::AbortPutRejected { code: code as i32 }
                )),
            );
        }
    }

    fn capacity_report() -> wire::CapacityReport {
        wire::CapacityReport {
            report_seq: 1,
            by_size_class: vec![wire::SizeClassCapacity {
                slot_size_bytes: 1024,
                total_count: 4,
                free_count: 3,
                free_capacity_bytes: 3072,
            }],
            largest_allocatable_extent_bytes: Some(1024),
        }
    }

    fn segment(
        authority: wire::AllocationAuthority,
        capacity_report: Option<wire::CapacityReport>,
    ) -> wire::SegmentInfo {
        wire::SegmentInfo {
            segment_id: 1,
            region_id: 2,
            pool_epoch: 1,
            memory_type: wire::MemoryType::CpuDram as i32,
            allocation_authority: authority as i32,
            allocation_constraints: Some(wire::AllocationConstraints {
                minimum_object_size_bytes: 1,
                maximum_object_size_bytes: 4096,
                alignment_bytes: 64,
            }),
            total_capacity_bytes: 4096,
            capacity_report,
            transport_metadata: vec![],
            base_address: 0x1000,
            device_id: 7,
            remote_agent: "peer-a".to_owned(),
        }
    }

    #[test]
    fn nsclient_segment_requires_capacity_report() {
        let error =
            segment_from_wire(segment(wire::AllocationAuthority::Nsclient, None)).unwrap_err();

        assert_eq!(
            error,
            WireToDomainError::MissingField {
                field: "segment.capacity_report"
            }
        );
    }

    #[test]
    fn manager_segment_rejects_capacity_report() {
        let error = segment_from_wire(segment(
            wire::AllocationAuthority::Manager,
            Some(capacity_report()),
        ))
        .unwrap_err();

        assert_eq!(
            error,
            WireToDomainError::UnexpectedField {
                field: "segment.capacity_report"
            }
        );
    }

    #[test]
    fn manager_segment_accepts_absent_capacity_report() {
        let segment = segment_from_wire(segment(wire::AllocationAuthority::Manager, None)).unwrap();

        assert_eq!(
            segment.allocation_authority(),
            internal::AllocationAuthority::Manager
        );
        assert_eq!(
            segment.segment_id().allocation_authority(),
            internal::AllocationAuthority::Manager
        );
        assert_eq!(segment_to_wire(&segment).segment_id, 1);
        assert!(segment.capacity_report().is_none());
    }

    #[test]
    fn zero_segment_id_is_rejected() {
        let mut segment = segment(wire::AllocationAuthority::Nsclient, Some(capacity_report()));
        segment.segment_id = 0;

        assert_eq!(
            segment_from_wire(segment).unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "segment.segment_id"
            }
        );
    }

    #[test]
    fn segment_id_authority_bit_is_reserved() {
        let mut segment = segment(wire::AllocationAuthority::Manager, None);
        segment.segment_id = 1 << 63;

        assert_eq!(
            segment_from_wire(segment).unwrap_err(),
            WireToDomainError::OutOfRange {
                field: "segment.segment_id"
            }
        );
    }

    #[test]
    fn byte_units_survive_nsclient_segment_conversion() {
        let segment = segment_from_wire(segment(
            wire::AllocationAuthority::Nsclient,
            Some(capacity_report()),
        ))
        .unwrap();
        let constraints = segment.allocation_constraints();
        let report = segment.capacity_report().unwrap();

        assert_eq!(segment.total_capacity_bytes(), 4096);
        assert_eq!(constraints.minimum_object_size_bytes(), 1);
        assert_eq!(constraints.maximum_object_size_bytes(), 4096);
        assert_eq!(constraints.alignment_bytes(), 64);
        assert_eq!(report.by_size_class()[0].slot_size_bytes(), 1024);
        assert_eq!(report.by_size_class()[0].free_capacity_bytes(), 3072);
        assert_eq!(report.largest_allocatable_extent_bytes(), Some(1024));
        assert_eq!(segment.remote_descriptor().base_address(), 0x1000);
        assert_eq!(segment.remote_descriptor().device_id(), 7);
        assert_eq!(segment.remote_descriptor().remote_agent(), "peer-a");
    }

    #[test]
    fn response_envelope_always_carries_protocol_version() {
        let response = register_response_to_wire(internal::RegisterResponse::Rejected {
            error: internal::RegisterError::RegistrationFailed,
        });

        assert_eq!(response.protocol_version, u32::from(PROTOCOL_VERSION.get()));
        assert!(matches!(
            response.outcome,
            Some(wire::register_response::Outcome::Rejected(_))
        ));
    }
}
