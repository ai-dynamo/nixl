// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_rpc::{
    Endpoint, MessageKind, ProtocolError, RequestKind, effective_frame_limit,
    effective_in_flight_limit, validate_message,
};
use nixl_store_types::manager_rpc::wire::{self, message::Payload};
use prost::Message as _;

#[test]
fn registration_uses_the_smaller_in_flight_limit() {
    for (configured, peer_capacity, expected) in [(3, 7, 3), (7, 3, 3), (7, 7, 7)] {
        assert_eq!(
            effective_in_flight_limit(configured, peer_capacity),
            Ok(expected)
        );
    }
}

#[test]
fn zero_registration_capacity_is_rejected() {
    assert_eq!(
        effective_in_flight_limit(7, 0),
        Err(ProtocolError::ZeroIncomingRequestCapacity)
    );
}

#[test]
fn maximum_wire_capacity_does_not_overflow_the_local_limit() {
    assert_eq!(effective_in_flight_limit(7, u64::MAX), Ok(7));
    assert_eq!(
        effective_in_flight_limit(usize::MAX, u64::MAX),
        Ok(usize::MAX)
    );
}

#[test]
fn registration_uses_the_smaller_frame_limit() {
    for (configured, peer_max, expected) in [(128, 512, 128), (512, 128, 128), (512, 512, 512)] {
        assert_eq!(effective_frame_limit(configured, peer_max), Ok(expected));
    }
    assert_eq!(effective_frame_limit(7, u32::MAX), Ok(7));
    assert_eq!(
        effective_frame_limit(usize::MAX, u32::MAX),
        Ok(usize::try_from(u32::MAX).unwrap_or(usize::MAX))
    );
}

#[test]
fn zero_registration_frame_limit_is_rejected() {
    assert_eq!(
        effective_frame_limit(512, 0),
        Err(ProtocolError::ZeroMaxFrameBytes)
    );
}

#[test]
fn registration_frame_limits_roundtrip_without_losing_other_transport_fields() {
    for max_frame_bytes in [1, 4 * 1024 * 1024, u32::MAX] {
        for payload in [
            Payload::RegisterRequest(wire::RegisterRequest {
                incoming_request_queue_capacity: 37,
                client_id: "frame-limit-test".to_owned(),
                max_frame_bytes,
                ..Default::default()
            }),
            Payload::RegisterResponse(wire::RegisterResponse {
                incoming_request_queue_capacity: 37,
                max_frame_bytes,
                outcome: Some(wire::register_response::Outcome::Registered(
                    wire::Registered {
                        peer_id: 11,
                        session_id: 17,
                    },
                )),
                ..Default::default()
            }),
        ] {
            let original = wire::Message {
                payload: Some(payload),
                ..Default::default()
            };
            assert_eq!(
                wire::Message::decode(original.encode_to_vec().as_slice()).unwrap(),
                original
            );
        }
    }
}

/// One fixture for every current payload, including both request directions.
fn payloads() -> Vec<(Endpoint, MessageKind, Payload)> {
    use Endpoint::{Manager, NsClient};
    use MessageKind::{Request, Response};
    use RequestKind::*;

    vec![
        (
            NsClient,
            MessageKind::RegisterRequest,
            Payload::RegisterRequest(wire::RegisterRequest::default()),
        ),
        (
            Manager,
            MessageKind::RegisterResponse,
            Payload::RegisterResponse(wire::RegisterResponse::default()),
        ),
        (
            NsClient,
            Request(StartPut),
            Payload::StartPutRequest(wire::StartPutRequest::default()),
        ),
        (
            Manager,
            Response(StartPut),
            Payload::StartPutResponse(wire::StartPutResponse::default()),
        ),
        (
            NsClient,
            Request(Commit),
            Payload::CommitRequest(wire::CommitRequest::default()),
        ),
        (
            Manager,
            Response(Commit),
            Payload::CommitResponse(wire::CommitResponse::default()),
        ),
        (
            NsClient,
            Request(AbortPut),
            Payload::AbortPutRequest(wire::AbortPutRequest::default()),
        ),
        (
            Manager,
            Response(AbortPut),
            Payload::AbortPutResponse(wire::AbortPutResponse::default()),
        ),
        (
            NsClient,
            Request(StartGet),
            Payload::StartGetRequest(wire::StartGetRequest::default()),
        ),
        (
            Manager,
            Response(StartGet),
            Payload::StartGetResponse(wire::StartGetResponse::default()),
        ),
        (
            NsClient,
            Request(Clear),
            Payload::ClearRequest(wire::ClearRequest::default()),
        ),
        (
            Manager,
            Response(Clear),
            Payload::ClearResponse(wire::ClearResponse::default()),
        ),
        (
            NsClient,
            Request(SizeQuery),
            Payload::SizeQueryRequest(wire::SizeQueryRequest::default()),
        ),
        (
            Manager,
            Response(SizeQuery),
            Payload::SizeQueryResponse(wire::SizeQueryResponse::default()),
        ),
        (
            NsClient,
            Request(Completion),
            Payload::Completion(wire::CompletionNotif::default()),
        ),
        (
            NsClient,
            Request(WriteFailed),
            Payload::WriteFailed(wire::WriteFailed::default()),
        ),
        (
            NsClient,
            Response(InstallReadFence),
            Payload::ReadFenceInstalled(wire::ReadFenceInstalled::default()),
        ),
        (
            NsClient,
            Response(ResolveReadFence),
            Payload::ReadFenceResolved(wire::ReadFenceResolved::default()),
        ),
        (
            Manager,
            Request(InstallReadFence),
            Payload::InstallReadFence(wire::InstallReadFence::default()),
        ),
        (
            Manager,
            Request(ResolveReadFence),
            Payload::ResolveReadFence(wire::ResolveReadFence::default()),
        ),
        (
            Manager,
            Request(ReleaseAuthorization),
            Payload::ReleaseAuthorization(wire::ReleaseAuthorization::default()),
        ),
        (
            NsClient,
            Request(StableMetadataQuery),
            Payload::StableMetadataQueryRequest(wire::StableMetadataQueryRequest::default()),
        ),
        (
            Manager,
            Response(StableMetadataQuery),
            Payload::StableMetadataQueryResponse(wire::StableMetadataQueryResponse::default()),
        ),
        (
            Manager,
            MessageKind::GenericResponse,
            Payload::GenericResponse(wire::GenericResponse {
                code: wire::GenericResponseCode::Overloaded as i32,
                reason: "incoming request queue is full".to_owned(),
            }),
        ),
    ]
}

fn envelope(kind: MessageKind, payload: Payload) -> wire::Message {
    let registration = matches!(
        kind,
        MessageKind::RegisterRequest | MessageKind::RegisterResponse
    );
    wire::Message {
        session_id: if registration { 0 } else { 17 },
        sequence: if registration { 0 } else { 41 },
        payload: Some(payload),
    }
}

#[test]
fn every_payload_has_the_expected_classification_and_sender_direction() {
    for (sender, kind, payload) in payloads() {
        let message = envelope(kind, payload);
        assert_eq!(validate_message(&message, sender), Ok(kind), "{kind:?}");

        let other = match sender {
            Endpoint::NsClient => Endpoint::Manager,
            Endpoint::Manager => Endpoint::NsClient,
        };
        let expected = if kind == MessageKind::GenericResponse {
            Ok(kind)
        } else {
            Err(ProtocolError::WrongSender {
                expected: sender,
                actual: other,
            })
        };
        assert_eq!(validate_message(&message, other), expected, "{kind:?}");
    }
}

#[test]
fn registration_uses_zero_session_and_sequence() {
    for (sender, kind, payload) in payloads().into_iter().filter(|(_, kind, _)| {
        matches!(
            kind,
            MessageKind::RegisterRequest | MessageKind::RegisterResponse
        )
    }) {
        let valid = envelope(kind, payload);
        assert_eq!(validate_message(&valid, sender), Ok(kind));

        for (session_id, sequence) in [(1, 0), (0, 1), (1, 1)] {
            let malformed = wire::Message {
                session_id,
                sequence,
                ..valid.clone()
            };
            assert_eq!(
                validate_message(&malformed, sender),
                Err(ProtocolError::InvalidRegistrationEnvelope),
            );
        }
    }
}

#[test]
fn every_session_payload_requires_a_nonzero_session_and_sequence() {
    for (sender, kind, payload) in payloads().into_iter().filter(|(_, kind, _)| {
        !matches!(
            kind,
            MessageKind::RegisterRequest | MessageKind::RegisterResponse
        )
    }) {
        let valid = envelope(kind, payload);
        for (session_id, sequence, expected) in [
            (0, 41, ProtocolError::ZeroSessionId),
            (17, 0, ProtocolError::ZeroSequence),
        ] {
            let malformed = wire::Message {
                session_id,
                sequence,
                ..valid.clone()
            };
            assert_eq!(
                validate_message(&malformed, sender),
                Err(expected),
                "{kind:?}"
            );
        }
        // Submission order need not match wire order; only the identity
        // requirements belong to envelope validation.
        for sequence in [1, u64::MAX] {
            let unordered = wire::Message {
                sequence,
                ..valid.clone()
            };
            assert_eq!(validate_message(&unordered, sender), Ok(kind));
        }
    }
}

#[test]
fn missing_payload_is_rejected_before_interpreting_envelope_fields() {
    for sender in [Endpoint::Manager, Endpoint::NsClient] {
        assert_eq!(
            validate_message(&wire::Message::default(), sender),
            Err(ProtocolError::MissingPayload),
        );
    }
}

#[test]
fn each_request_accepts_its_typed_response_or_a_generic_error() {
    use RequestKind::*;
    for request in [
        StartPut,
        Commit,
        AbortPut,
        StartGet,
        Clear,
        SizeQuery,
        StableMetadataQuery,
        InstallReadFence,
        ResolveReadFence,
        Completion,
        WriteFailed,
        ReleaseAuthorization,
    ] {
        for (_, kind, payload) in payloads() {
            let expected =
                kind == MessageKind::Response(request) || kind == MessageKind::GenericResponse;
            assert_eq!(
                request.accepts_response(&payload),
                expected,
                "{request:?}, {kind:?}"
            );
        }
    }
}

#[test]
fn generic_response_roundtrips_every_code_and_retains_the_reason() {
    use wire::GenericResponseCode;
    for code in [
        GenericResponseCode::Unspecified as i32,
        GenericResponseCode::Overloaded as i32,
        GenericResponseCode::Success as i32,
        GenericResponseCode::Failure as i32,
        GenericResponseCode::Dropped as i32,
        2_000_000_000,
    ] {
        let original = envelope(
            MessageKind::GenericResponse,
            Payload::GenericResponse(wire::GenericResponse {
                code,
                reason: "business logic result".to_owned(),
            }),
        );
        let decoded = wire::Message::decode(original.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, original);
        for sender in [Endpoint::Manager, Endpoint::NsClient] {
            assert_eq!(
                validate_message(&decoded, sender),
                Ok(MessageKind::GenericResponse)
            );
        }
        let Some(Payload::GenericResponse(response)) = decoded.payload else {
            panic!("generic response payload was lost");
        };
        assert_eq!(response.code, code);
        assert_eq!(response.reason, "business logic result");
    }
}

#[test]
fn generic_success_acknowledges_only_requests_without_a_dedicated_response() {
    use RequestKind::*;
    let success = Payload::GenericResponse(wire::GenericResponse {
        code: wire::GenericResponseCode::Success as i32,
        reason: String::new(),
    });
    for kind in [
        StartPut,
        Commit,
        AbortPut,
        StartGet,
        Clear,
        SizeQuery,
        StableMetadataQuery,
        InstallReadFence,
        ResolveReadFence,
        Completion,
        WriteFailed,
        ReleaseAuthorization,
    ] {
        assert_eq!(
            kind.accepts_response(&success),
            matches!(kind, Completion | WriteFailed | ReleaseAuthorization),
            "{kind:?}",
        );
        for code in [
            wire::GenericResponseCode::Unspecified as i32,
            wire::GenericResponseCode::Overloaded as i32,
            wire::GenericResponseCode::Failure as i32,
            wire::GenericResponseCode::Dropped as i32,
            2_000_000_000,
        ] {
            assert!(
                kind.accepts_response(&Payload::GenericResponse(wire::GenericResponse {
                    code,
                    reason: String::new(),
                })),
                "{kind:?}, {code}"
            );
        }
    }
}
