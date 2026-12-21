// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::net::SocketAddr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nixl_store_nsclient::rpc::{
    Endpoint, MessageKind, ProtocolError, RequestId, RequestKind, Rpc, RpcConfig, RpcConfigError,
    TcpKeepaliveConfig, validate_message,
};
use nixl_store_rpc::{
    DEFAULT_READ_AHEAD_BYTES, DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_BYTES,
    DEFAULT_SEND_BATCH_FRAMES,
};
use nixl_store_types::internal::{RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::wire::{self, message::Payload};
use prost::Message as _;

fn config() -> RpcConfig {
    RpcConfig::new("192.0.2.42:50333".parse().unwrap())
}

#[test]
fn client_identity_uses_instantiation_time_pid_and_configured_suffix_or_hostname() {
    for suffix in [None, Some("custom-client".to_owned())] {
        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let rpc = Rpc::new(RpcConfig {
            client_id_suffix: suffix.clone(),
            ..config()
        })
        .unwrap();
        let after = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut parts = rpc.client_id().splitn(3, ',');
        let timestamp: u128 = parts.next().unwrap().parse().unwrap();
        assert!((before..=after).contains(&timestamp));
        assert_eq!(
            parts.next().unwrap().parse::<u32>().unwrap(),
            std::process::id()
        );
        let expected_suffix = suffix.unwrap_or_else(|| {
            rustix::system::uname()
                .nodename()
                .to_string_lossy()
                .into_owned()
        });
        assert_eq!(parts.next().unwrap(), expected_suffix);
    }
}

#[test]
fn configuration_admission_is_local_and_accepts_explicit_ipv4_and_ipv6_addresses() {
    // Documentation-only addresses need no listening server: construction only
    // initializes local state, without spawning a worker or connecting.
    for address in ["192.0.2.42:50333", "[2001:db8::17]:50334"] {
        let address: SocketAddr = address.parse().unwrap();
        let options = RpcConfig {
            incoming_request_queue_capacity: 7,
            incoming_response_queue_capacity: 5,
            max_in_flight_requests: 3,
            ..RpcConfig::new(address)
        };

        let rpc = Rpc::new(options).unwrap();

        assert_eq!(rpc.config().manager_addr, address);
        // These independent bounds need not be equal or ordered.
        assert_eq!(rpc.config().incoming_request_queue_capacity, 7);
        assert_eq!(rpc.config().incoming_response_queue_capacity, 5);
        assert_eq!(rpc.config().max_in_flight_requests, 3);
        assert_eq!(rpc.config().outgoing_queue_capacity().unwrap(), 12);
    }
}

#[test]
fn outgoing_capacity_is_derived_with_checked_arithmetic() {
    assert_eq!(config().outgoing_queue_capacity().unwrap(), 512);
    for (credits, window) in [(usize::MAX, 1), (1, usize::MAX)] {
        let options = RpcConfig {
            incoming_response_queue_capacity: credits,
            incoming_request_queue_capacity: window,
            ..config()
        };
        let expected = RpcConfigError::OutgoingQueueCapacityOutOfRange;
        assert_eq!(options.outgoing_queue_capacity(), Err(expected.clone()));
        assert_eq!(options.validate(), Err(expected.clone()));
        assert_eq!(Rpc::new(options).unwrap_err(), expected);
    }
    let options = RpcConfig {
        incoming_response_queue_capacity: usize::MAX - 1,
        incoming_request_queue_capacity: 1,
        ..config()
    };
    assert_eq!(options.outgoing_queue_capacity().unwrap(), usize::MAX);
    // Construction validates limits without allocating their maximum storage.
    Rpc::new(options).unwrap();
}

#[test]
fn configuration_rejects_unspecified_manager_addresses() {
    for address in ["0.0.0.0:50333", "[::]:50333"] {
        let options = RpcConfig::new(address.parse().unwrap());
        assert_eq!(
            options.validate(),
            Err(RpcConfigError::UnspecifiedManagerAddress),
        );
        assert_eq!(
            Rpc::new(options).unwrap_err(),
            RpcConfigError::UnspecifiedManagerAddress,
        );
    }
}

#[test]
fn configuration_rejects_zero_manager_port_for_both_address_families() {
    for address in ["192.0.2.42:0", "[2001:db8::17]:0"] {
        let options = RpcConfig::new(address.parse().unwrap());
        assert_eq!(options.validate(), Err(RpcConfigError::ZeroManagerPort));
        assert_eq!(
            Rpc::new(options).unwrap_err(),
            RpcConfigError::ZeroManagerPort
        );
    }
}

#[test]
fn configuration_rejects_every_zero_timeout_and_capacity() {
    macro_rules! check_zero {
        ($zero:expr; $($field:ident),+ $(,)?) => {
            $(
                let options = RpcConfig { $field: $zero, ..config() };
                let expected = RpcConfigError::Zero { field: stringify!($field) };
                assert_eq!(options.validate(), Err(expected.clone()));
                assert_eq!(Rpc::new(options).unwrap_err(), expected);
            )+
        };
    }

    check_zero!(Duration::ZERO;
        connect_timeout,
        register_timeout,
        reconnect_delay,
        heartbeat_interval,
    );
    check_zero!(0;
        max_frame_bytes,
        read_ahead_bytes,
        send_batch_bytes,
        send_batch_frames,
        receive_batch_frames,
        max_in_flight_requests,
        incoming_request_queue_capacity,
        incoming_response_queue_capacity,
    );
}

#[test]
fn construction_resolves_read_ahead_capacity() {
    assert_eq!(config().read_ahead_bytes, DEFAULT_READ_AHEAD_BYTES);
    let options = RpcConfig {
        read_ahead_bytes: 1,
        ..config()
    };
    assert_eq!(Rpc::new(options).unwrap().config().read_ahead_bytes, 4);

    let invalid = RpcConfig {
        read_ahead_bytes: usize::MAX,
        ..config()
    };
    assert_eq!(
        invalid.validate(),
        Err(RpcConfigError::ReadAheadCapacityOutOfRange)
    );
}

#[test]
fn construction_keeps_the_receive_batch_limit() {
    assert_eq!(config().receive_batch_frames, DEFAULT_RECEIVE_BATCH_FRAMES);
    let options = RpcConfig {
        receive_batch_frames: 5,
        ..config()
    };
    assert_eq!(Rpc::new(options).unwrap().config().receive_batch_frames, 5);
}

#[test]
fn construction_resolves_send_batch_capacity() {
    assert_eq!(config().send_batch_bytes, DEFAULT_SEND_BATCH_BYTES);
    assert_eq!(config().send_batch_frames, DEFAULT_SEND_BATCH_FRAMES);
    let options = RpcConfig {
        send_batch_bytes: 1,
        send_batch_frames: 3,
        ..config()
    };
    let rpc = Rpc::new(options).unwrap();
    assert_eq!(rpc.config().send_batch_bytes, 4);
    assert_eq!(rpc.config().send_batch_frames, 3);

    let invalid = RpcConfig {
        send_batch_bytes: usize::MAX,
        ..config()
    };
    assert_eq!(
        invalid.validate(),
        Err(RpcConfigError::SendBatchCapacityOutOfRange)
    );
}

#[test]
fn configuration_rejects_durations_that_cannot_form_timer_deadlines() {
    macro_rules! check_duration {
        ($($field:ident),+ $(,)?) => {
            $(
                let options = RpcConfig { $field: Duration::MAX, ..config() };
                assert_eq!(
                    options.validate(),
                    Err(RpcConfigError::DurationOutOfRange { field: stringify!($field) }),
                );
                assert_eq!(
                    Rpc::new(options).unwrap_err(),
                    RpcConfigError::DurationOutOfRange { field: stringify!($field) },
                );
            )+
        };
    }

    check_duration!(
        connect_timeout,
        register_timeout,
        reconnect_delay,
        heartbeat_interval,
    );
}

#[test]
fn configuration_accepts_explicit_socket_options() {
    let options = RpcConfig {
        tcp_nodelay: false,
        tcp_keepalive: Some(TcpKeepaliveConfig {
            idle: Duration::from_secs(60),
            interval: Duration::from_secs(15),
            retries: 4,
        }),
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(128 * 1024),
        ..config()
    };
    options.validate().unwrap();
    let rpc = Rpc::new(options).unwrap();
    assert!(!rpc.config().tcp_nodelay);
    let keepalive = rpc.config().tcp_keepalive.as_ref().unwrap();
    assert_eq!(keepalive.idle, Duration::from_secs(60));
    assert_eq!(keepalive.interval, Duration::from_secs(15));
    assert_eq!(keepalive.retries, 4);
    assert_eq!(rpc.config().send_buffer_bytes, Some(64 * 1024));
    assert_eq!(rpc.config().recv_buffer_bytes, Some(128 * 1024));
}

#[test]
fn configuration_rejects_keepalive_durations_outside_whole_nonzero_u32_seconds() {
    for value in [
        Duration::ZERO,
        Duration::from_nanos(1),
        Duration::from_secs(1) + Duration::from_nanos(1),
        Duration::from_secs(u64::from(u32::MAX) + 1),
        Duration::MAX,
    ] {
        for field in ["tcp_keepalive.idle", "tcp_keepalive.interval"] {
            let mut keepalive = TcpKeepaliveConfig {
                idle: Duration::from_secs(60),
                interval: Duration::from_secs(15),
                retries: 4,
            };
            if field == "tcp_keepalive.idle" {
                keepalive.idle = value;
            } else {
                keepalive.interval = value;
            }
            let options = RpcConfig {
                tcp_keepalive: Some(keepalive),
                ..config()
            };
            let expected = RpcConfigError::InvalidKeepaliveDuration { field };
            assert_eq!(
                options.validate(),
                Err(expected.clone()),
                "{field}: {value:?}"
            );
            assert_eq!(Rpc::new(options).unwrap_err(), expected);
        }
    }
}

#[test]
fn configuration_accepts_the_keepalive_duration_boundary() {
    let options = RpcConfig {
        tcp_keepalive: Some(TcpKeepaliveConfig {
            idle: Duration::from_secs(u64::from(u32::MAX)),
            interval: Duration::from_secs(u64::from(u32::MAX)),
            retries: u32::MAX,
        }),
        ..config()
    };
    options.validate().unwrap();
}

#[test]
fn configuration_rejects_zero_keepalive_retry_count() {
    let options = RpcConfig {
        tcp_keepalive: Some(TcpKeepaliveConfig {
            idle: Duration::from_secs(60),
            interval: Duration::from_secs(15),
            retries: 0,
        }),
        ..config()
    };
    let expected = RpcConfigError::Zero {
        field: "tcp_keepalive.retries",
    };
    assert_eq!(options.validate(), Err(expected.clone()));
    assert_eq!(Rpc::new(options).unwrap_err(), expected);
}

#[test]
fn configuration_rejects_zero_socket_buffer_sizes() {
    for field in ["send_buffer_bytes", "recv_buffer_bytes"] {
        let mut options = config();
        if field == "send_buffer_bytes" {
            options.send_buffer_bytes = Some(0);
        } else {
            options.recv_buffer_bytes = Some(0);
        }
        let expected = RpcConfigError::Zero { field };
        assert_eq!(options.validate(), Err(expected.clone()));
        assert_eq!(Rpc::new(options).unwrap_err(), expected);
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn configuration_socket_buffers_must_fit_the_socket_api() {
    for size in [u32::MAX as usize + 1, usize::MAX] {
        for field in ["send_buffer_bytes", "recv_buffer_bytes"] {
            let mut options = config();
            if field == "send_buffer_bytes" {
                options.send_buffer_bytes = Some(size);
            } else {
                options.recv_buffer_bytes = Some(size);
            }
            let expected = RpcConfigError::SocketBufferOutOfRange { field };
            assert_eq!(options.validate(), Err(expected.clone()));
            assert_eq!(Rpc::new(options).unwrap_err(), expected);
        }
    }
    RpcConfig {
        send_buffer_bytes: Some(u32::MAX as usize),
        recv_buffer_bytes: Some(u32::MAX as usize),
        ..config()
    }
    .validate()
    .unwrap();
}

#[cfg(target_pointer_width = "64")]
#[test]
fn configuration_frame_limit_must_fit_the_u32_wire_prefix() {
    let maximum = RpcConfig {
        max_frame_bytes: u32::MAX as usize,
        ..config()
    };
    // Admission of this limit must not allocate a buffer of the configured size.
    assert!(Rpc::new(maximum).is_ok());

    for length in [u32::MAX as usize + 1, usize::MAX] {
        let options = RpcConfig {
            max_frame_bytes: length,
            ..config()
        };
        assert_eq!(
            Rpc::new(options).unwrap_err(),
            RpcConfigError::FrameLengthOutOfRange,
        );
    }
}

#[test]
fn request_identity_excludes_registration_and_is_scoped_to_the_session() {
    for (session, sequence, error) in [
        (0, 1, ProtocolError::ZeroSessionId),
        (1, 0, ProtocolError::ZeroSequence),
        (0, 0, ProtocolError::ZeroSessionId),
    ] {
        assert_eq!(
            RequestId::try_new(RpcSessionId::new(session), RequestSeq::new(sequence)),
            Err(error),
        );
    }

    let identities = [(1, 1), (2, 1), (1, 2), (u64::MAX, u64::MAX)].map(|(session, sequence)| {
        RequestId::try_new(RpcSessionId::new(session), RequestSeq::new(sequence)).unwrap()
    });
    assert_eq!(HashSet::from(identities).len(), 4);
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
fn abort_put_request_roundtrips_reservations_and_allocated_placements() {
    let mutation_request_seq = 37;
    let abort_sequence = 113;
    for slot_ref in [
        None,
        Some(wire::SlotRef {
            peer_id: 7,
            allocation_serial: 11,
            pool_epoch: 3,
            segment_id: Some(wire::SegmentId {
                id: 1,
                allocation_authority: wire::AllocationAuthority::Nsclient as i32,
            }),
        }),
    ] {
        let original = wire::Message {
            sequence: abort_sequence,
            ..envelope(
                MessageKind::Request(RequestKind::AbortPut),
                Payload::AbortPutRequest(wire::AbortPutRequest {
                    object_id: Some(wire::ObjectId {
                        namespace: b"namespace".to_vec(),
                        key: b"object".to_vec(),
                    }),
                    slot_ref,
                    mutation_request_seq,
                }),
            )
        };
        let decoded = wire::Message::decode(original.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, original);
        assert_eq!(
            validate_message(&decoded, Endpoint::NsClient),
            Ok(MessageKind::Request(RequestKind::AbortPut)),
        );
        let Some(Payload::AbortPutRequest(request)) = decoded.payload else {
            panic!("AbortPut request payload was lost");
        };
        assert_eq!(decoded.sequence, abort_sequence);
        assert_eq!(request.mutation_request_seq, mutation_request_seq);
        assert_ne!(decoded.sequence, request.mutation_request_seq);
    }
}

#[test]
fn abort_put_response_roundtrips_every_outcome_and_correlates_to_the_abort() {
    use wire::abort_put_response::Outcome;

    let abort_sequence = 113;
    for outcome in [
        Outcome::Aborted(wire::Aborted {}),
        Outcome::Rejected(wire::AbortPutRejected {
            code: wire::AbortPutRejectionCode::NotFound as i32,
        }),
        Outcome::Rejected(wire::AbortPutRejected {
            code: wire::AbortPutRejectionCode::SessionExpired as i32,
        }),
        Outcome::Rejected(wire::AbortPutRejected {
            code: wire::AbortPutRejectionCode::Internal as i32,
        }),
    ] {
        let original = wire::Message {
            sequence: abort_sequence,
            ..envelope(
                MessageKind::Response(RequestKind::AbortPut),
                Payload::AbortPutResponse(wire::AbortPutResponse {
                    outcome: Some(outcome),
                }),
            )
        };
        let decoded = wire::Message::decode(original.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, original);
        assert_eq!(decoded.sequence, abort_sequence);
        assert_eq!(
            validate_message(&decoded, Endpoint::Manager),
            Ok(MessageKind::Response(RequestKind::AbortPut)),
        );
    }
}

#[test]
fn write_failed_roundtrips_the_slot_and_failure_reason() {
    for reason in [
        wire::WriteFailureReason::RemoteDisconnected as i32,
        wire::WriteFailureReason::BackendFailure as i32,
        wire::WriteFailureReason::CompletionLost as i32,
        2_000_000_000,
    ] {
        let original = envelope(
            MessageKind::Request(RequestKind::WriteFailed),
            Payload::WriteFailed(wire::WriteFailed {
                slot_ref: Some(wire::SlotRef {
                    peer_id: 7,
                    allocation_serial: 11,
                    pool_epoch: 3,
                    segment_id: Some(wire::SegmentId {
                        id: 1,
                        allocation_authority: wire::AllocationAuthority::Nsclient as i32,
                    }),
                }),
                reason,
            }),
        );
        let decoded = wire::Message::decode(original.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, original);
        assert_eq!(
            validate_message(&decoded, Endpoint::NsClient),
            Ok(MessageKind::Request(RequestKind::WriteFailed)),
        );
    }
}
