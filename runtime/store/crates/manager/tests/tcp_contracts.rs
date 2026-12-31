// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::net::SocketAddr;
use std::time::Duration;

use nixl_store_manager::rpc::tcp::{Rpc, RpcConfig, RpcConfigError, TcpKeepaliveConfig};
use nixl_store_rpc::{
    DEFAULT_READ_AHEAD_BYTES, DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_BYTES,
    DEFAULT_SEND_BATCH_FRAMES,
};

fn config() -> RpcConfig {
    RpcConfig::new("127.0.0.1:0".parse().unwrap())
}

#[test]
fn server_configuration_accepts_wildcard_and_ephemeral_addresses_without_binding() {
    for address in [
        "127.0.0.1:0",
        "0.0.0.0:0",
        "0.0.0.0:50051",
        "[::1]:0",
        "[::]:0",
        "[::]:50051",
        "192.0.2.42:50333",
        "[2001:db8::17]:50334",
    ] {
        let address: SocketAddr = address.parse().unwrap();
        let options = RpcConfig::new(address);
        options.validate().unwrap();
        assert_eq!(options.listen_addr, address);
        assert!(Rpc::new(options).is_ok());
    }
}

#[test]
fn per_peer_global_and_in_flight_limits_are_independent() {
    let options = RpcConfig {
        max_connections: 7,
        incoming_request_queue_count: 3,
        incoming_response_queue_capacity: 3,
        per_peer_request_queue_capacity: 11,
        per_peer_response_queue_capacity: 13,
        max_in_flight_requests: 17,
        ..config()
    };
    options.validate().unwrap();
    assert_eq!(
        options.incoming_request_queue_capacity().unwrap(),
        7 * (11 + 2)
    );
    assert_eq!(options.outgoing_queue_capacity().unwrap(), 13 + 11);
}

#[test]
fn configuration_rejects_every_zero_timeout_and_capacity() {
    macro_rules! check_zero {
        ($zero:expr; $($field:ident),+ $(,)?) => {
            $(
                let options = RpcConfig { $field: $zero, ..config() };
                assert_eq!(
                    options.validate(),
                    Err(RpcConfigError::Zero { field: stringify!($field) }),
                );
            )+
        };
    }

    check_zero!(Duration::ZERO;
        register_timeout,
        accept_retry_delay,
        heartbeat_interval,
    );
    check_zero!(0;
        max_connections,
        max_frame_bytes,
        read_ahead_bytes,
        send_batch_bytes,
        send_batch_frames,
        receive_batch_frames,
        incoming_request_queue_count,
        incoming_response_queue_capacity,
        per_peer_request_queue_capacity,
        per_peer_response_queue_capacity,
        max_in_flight_requests,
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
fn construction_resolves_send_batch_limits() {
    assert_eq!(config().send_batch_bytes, DEFAULT_SEND_BATCH_BYTES);
    assert_eq!(config().send_batch_frames, DEFAULT_SEND_BATCH_FRAMES);
    for (requested, expected) in [(1, 4), (64 * 1024, 64 * 1024)] {
        let options = RpcConfig {
            send_batch_bytes: requested,
            send_batch_frames: 64,
            ..config()
        };
        let rpc = Rpc::new(options).unwrap();
        assert_eq!(rpc.config().send_batch_bytes, expected);
        assert_eq!(rpc.config().send_batch_frames, 64);
    }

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
fn request_queue_capacity_includes_every_client_window_and_lifecycle_slots() {
    for queue_count in [1, 3, 7] {
        let options = RpcConfig {
            max_connections: 4,
            incoming_request_queue_count: queue_count,
            per_peer_request_queue_capacity: 3,
            ..config()
        };
        options.validate().unwrap();
        // Hashing may assign all clients to any single queue.
        assert_eq!(
            options.incoming_request_queue_capacity().unwrap(),
            4 * (3 + 2)
        );
    }
    assert_eq!(
        config().incoming_request_queue_capacity().unwrap(),
        128 * (256 + 2)
    );
}

#[test]
fn request_queue_capacity_rejects_addition_and_multiplication_overflow() {
    for (clients, window) in [(1, usize::MAX), (2, usize::MAX - 2), (usize::MAX, 1)] {
        let options = RpcConfig {
            max_connections: clients,
            per_peer_request_queue_capacity: window,
            ..config()
        };
        assert_eq!(
            options.validate(),
            Err(RpcConfigError::RequestQueueCapacityOutOfRange)
        );
        assert_eq!(
            options.incoming_request_queue_capacity(),
            Err(RpcConfigError::RequestQueueCapacityOutOfRange)
        );
    }
    let boundary = RpcConfig {
        max_connections: 1,
        per_peer_request_queue_capacity: usize::MAX - 2,
        per_peer_response_queue_capacity: 1,
        ..config()
    };
    boundary.validate().unwrap();
    assert_eq!(
        boundary.incoming_request_queue_capacity().unwrap(),
        usize::MAX
    );
}

#[test]
fn outgoing_queue_capacity_covers_request_credits_and_peer_replies() {
    let options = RpcConfig {
        per_peer_response_queue_capacity: 3,
        per_peer_request_queue_capacity: 7,
        ..config()
    };
    options.validate().unwrap();
    assert_eq!(options.outgoing_queue_capacity().unwrap(), 10);
    assert_eq!(config().outgoing_queue_capacity().unwrap(), 512);
}

#[test]
fn outgoing_queue_capacity_rejects_overflow_and_accepts_the_boundary() {
    for (credits, window) in [(usize::MAX, 1), (usize::MAX - 1, 2)] {
        let options = RpcConfig {
            max_connections: 1,
            per_peer_response_queue_capacity: credits,
            per_peer_request_queue_capacity: window,
            ..config()
        };
        assert_eq!(
            options.validate(),
            Err(RpcConfigError::OutgoingQueueCapacityOutOfRange)
        );
        assert_eq!(
            options.outgoing_queue_capacity(),
            Err(RpcConfigError::OutgoingQueueCapacityOutOfRange)
        );
    }
    let boundary = RpcConfig {
        max_connections: 1,
        per_peer_response_queue_capacity: usize::MAX - 1,
        per_peer_request_queue_capacity: 1,
        ..config()
    };
    boundary.validate().unwrap();
    assert_eq!(boundary.outgoing_queue_capacity().unwrap(), usize::MAX);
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
            )+
        };
    }
    check_duration!(register_timeout, accept_retry_delay, heartbeat_interval);
}

#[test]
fn configuration_accepts_explicit_socket_options() {
    RpcConfig {
        tcp_nodelay: false,
        tcp_keepalive: Some(TcpKeepaliveConfig {
            idle: Duration::from_secs(60),
            interval: Duration::from_secs(15),
            retries: 4,
        }),
        send_buffer_bytes: Some(64 * 1024),
        recv_buffer_bytes: Some(128 * 1024),
        ..config()
    }
    .validate()
    .unwrap();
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
            assert_eq!(
                options.validate(),
                Err(RpcConfigError::InvalidKeepaliveDuration { field }),
                "{field}: {value:?}",
            );
        }
    }
}

#[test]
fn configuration_accepts_keepalive_boundary_and_rejects_zero_retries() {
    let mut options = RpcConfig {
        tcp_keepalive: Some(TcpKeepaliveConfig {
            idle: Duration::from_secs(u64::from(u32::MAX)),
            interval: Duration::from_secs(u64::from(u32::MAX)),
            retries: u32::MAX,
        }),
        ..config()
    };
    options.validate().unwrap();
    options.tcp_keepalive.as_mut().unwrap().retries = 0;
    assert_eq!(
        options.validate(),
        Err(RpcConfigError::Zero {
            field: "tcp_keepalive.retries",
        }),
    );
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
        assert_eq!(options.validate(), Err(RpcConfigError::Zero { field }));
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
            assert_eq!(
                options.validate(),
                Err(RpcConfigError::SocketBufferOutOfRange { field }),
            );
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
    RpcConfig {
        max_frame_bytes: u32::MAX as usize,
        ..config()
    }
    .validate()
    .unwrap();
    for length in [u32::MAX as usize + 1, usize::MAX] {
        let options = RpcConfig {
            max_frame_bytes: length,
            ..config()
        };
        assert_eq!(
            options.validate(),
            Err(RpcConfigError::FrameLengthOutOfRange),
        );
    }
}
