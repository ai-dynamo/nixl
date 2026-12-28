// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::net::SocketAddr;
use std::time::Duration;

use nixl_store_rpc::{
    ConfigError, DEFAULT_READ_AHEAD_BYTES, DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_BYTES,
    DEFAULT_SEND_BATCH_FRAMES, TcpKeepaliveConfig, TcpOptions, derived_outgoing_queue_capacity,
    read_ahead_capacity, send_batch_capacity, validate_duration, validate_frame_limit,
    validate_nonzero,
};

pub(super) const LIFECYCLE_SLOTS_PER_CLIENT: usize = 2;

/// Fixed construction-time settings for the Manager TCP transport.
/// Queue capacities count messages. The frame limit excludes the length prefix.
#[derive(Clone, Debug)]
pub struct RpcConfig {
    /// Wildcard addresses and port zero are valid for a listener.
    pub listen_addr: SocketAddr,
    pub register_timeout: Duration,
    pub accept_retry_delay: Duration,
    pub heartbeat_interval: Duration,
    /// Global TCP connection limit, including accepted connections before registration.
    /// Each request queue also has this many client slots, retained until the
    /// corresponding Disconnected event is dequeued.
    pub max_connections: usize,
    /// Receive payload limit, advertised during registration. Outgoing frames
    /// also obey the peer's advertised limit. The four-byte prefix is excluded.
    pub max_frame_bytes: usize,
    /// Per-connection read-ahead capacity in bytes after registration.
    pub read_ahead_bytes: usize,
    /// Per-connection send batch capacity, including frame prefixes.
    pub send_batch_bytes: usize,
    /// Maximum number of frames held in one send batch.
    pub send_batch_frames: usize,
    /// Maximum number of inbound frames one connection handles per receive
    /// turn before its worker polls other work.
    pub receive_batch_frames: usize,
    /// Number of single-consumer request/lifecycle queues.
    pub incoming_request_queue_count: usize,
    /// Global request-credit budget and shared response queue capacity, including
    /// unused reservations and credits held by business logic.
    pub incoming_response_queue_capacity: usize,
    /// Fixed incoming request window per connection, advertised during registration.
    /// Together with max_connections, this determines each request queue's capacity.
    pub per_peer_request_queue_capacity: usize,
    /// Per-peer request-credit budget, charged until each credit is dropped.
    pub per_peer_response_queue_capacity: usize,
    /// Configured ceiling for requests fully written to one peer and awaiting replies.
    /// Registration can lower it to that peer's advertised incoming capacity.
    pub max_in_flight_requests: usize,
    pub tcp_nodelay: bool,
    /// None disables TCP keepalive.
    pub tcp_keepalive: Option<TcpKeepaliveConfig>,
    /// Requested OS buffer sizes; the OS may adjust the actual sizes.
    pub send_buffer_bytes: Option<usize>,
    pub recv_buffer_bytes: Option<usize>,
}

impl RpcConfig {
    pub fn new(listen_addr: SocketAddr) -> Self {
        Self {
            listen_addr,
            register_timeout: Duration::from_secs(5),
            accept_retry_delay: Duration::from_millis(100),
            heartbeat_interval: Duration::from_secs(5),
            max_connections: 128,
            max_frame_bytes: 4 * 1024 * 1024,
            read_ahead_bytes: DEFAULT_READ_AHEAD_BYTES,
            send_batch_bytes: DEFAULT_SEND_BATCH_BYTES,
            send_batch_frames: DEFAULT_SEND_BATCH_FRAMES,
            receive_batch_frames: DEFAULT_RECEIVE_BATCH_FRAMES,
            incoming_request_queue_count: 1,
            incoming_response_queue_capacity: 1024,
            per_peer_request_queue_capacity: 256,
            per_peer_response_queue_capacity: 256,
            max_in_flight_requests: 256,
            tcp_nodelay: true,
            tcp_keepalive: None,
            send_buffer_bytes: None,
            recv_buffer_bytes: None,
        }
    }

    /// Maximum messages and lifecycle reservations in each request queue.
    /// All clients may hash to one queue, so each permits the full connection
    /// limit. Two extra slots per client cover registration and disconnection.
    /// Queues grow on demand; this does not preallocate their storage.
    pub fn incoming_request_queue_capacity(&self) -> Result<usize, RpcConfigError> {
        self.per_peer_request_queue_capacity
            .checked_add(LIFECYCLE_SLOTS_PER_CLIENT)
            .and_then(|per_client| self.max_connections.checked_mul(per_client))
            .ok_or(RpcConfigError::RequestQueueCapacityOutOfRange)
    }

    /// Per-connection space for every local request credit and every reply owed
    /// within the advertised incoming-request window. Storage grows on demand.
    pub fn outgoing_queue_capacity(&self) -> Result<usize, RpcConfigError> {
        derived_outgoing_queue_capacity(
            self.per_peer_response_queue_capacity,
            self.per_peer_request_queue_capacity,
        )
        .map_err(Into::into)
    }

    /// Checks settings without allocating queues or binding a socket.
    pub fn validate(&self) -> Result<(), RpcConfigError> {
        for (field, value) in [
            ("register_timeout", self.register_timeout),
            ("accept_retry_delay", self.accept_retry_delay),
            ("heartbeat_interval", self.heartbeat_interval),
        ] {
            validate_duration(field, value)?;
        }
        for (field, value) in [
            ("max_connections", self.max_connections),
            ("max_frame_bytes", self.max_frame_bytes),
            ("send_batch_frames", self.send_batch_frames),
            ("receive_batch_frames", self.receive_batch_frames),
            (
                "incoming_request_queue_count",
                self.incoming_request_queue_count,
            ),
            (
                "incoming_response_queue_capacity",
                self.incoming_response_queue_capacity,
            ),
            (
                "per_peer_request_queue_capacity",
                self.per_peer_request_queue_capacity,
            ),
            (
                "per_peer_response_queue_capacity",
                self.per_peer_response_queue_capacity,
            ),
            ("max_in_flight_requests", self.max_in_flight_requests),
        ] {
            validate_nonzero(field, value)?;
        }
        self.incoming_request_queue_capacity()?;
        self.outgoing_queue_capacity()?;
        self.tcp_options().validate()?;
        validate_frame_limit(self.max_frame_bytes)?;
        read_ahead_capacity(self.read_ahead_bytes)?;
        send_batch_capacity(self.send_batch_bytes)?;
        Ok(())
    }

    pub(super) fn tcp_options(&self) -> TcpOptions {
        TcpOptions {
            tcp_nodelay: self.tcp_nodelay,
            tcp_keepalive: self.tcp_keepalive.clone(),
            send_buffer_bytes: self.send_buffer_bytes,
            recv_buffer_bytes: self.recv_buffer_bytes,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RpcConfigError {
    #[error("RPC option `{field}` must be nonzero")]
    Zero { field: &'static str },
    #[error("derived incoming request queue capacity exceeds usize")]
    RequestQueueCapacityOutOfRange,
    #[error("derived outgoing queue capacity exceeds usize")]
    OutgoingQueueCapacityOutOfRange,
    #[error("RPC duration `{field}` cannot be represented as a timer deadline")]
    DurationOutOfRange { field: &'static str },
    #[error("RPC keepalive duration `{field}` must be whole nonzero u32 seconds")]
    InvalidKeepaliveDuration { field: &'static str },
    #[error("RPC socket buffer `{field}` must fit u32")]
    SocketBufferOutOfRange { field: &'static str },
    #[error("maximum frame length must fit u32 and the framed buffer must fit usize")]
    FrameLengthOutOfRange,
    #[error("RPC read-ahead capacity exceeds isize::MAX")]
    ReadAheadCapacityOutOfRange,
    #[error("RPC send batch capacity exceeds isize::MAX")]
    SendBatchCapacityOutOfRange,
}

impl From<ConfigError> for RpcConfigError {
    fn from(error: ConfigError) -> Self {
        match error {
            ConfigError::Zero { field } => Self::Zero { field },
            ConfigError::DurationOutOfRange { field } => Self::DurationOutOfRange { field },
            ConfigError::InvalidKeepaliveDuration { field } => {
                Self::InvalidKeepaliveDuration { field }
            }
            ConfigError::SocketBufferOutOfRange { field } => Self::SocketBufferOutOfRange { field },
            ConfigError::FrameLengthOutOfRange => Self::FrameLengthOutOfRange,
            ConfigError::ReadAheadCapacityOutOfRange => Self::ReadAheadCapacityOutOfRange,
            ConfigError::SendBatchCapacityOutOfRange => Self::SendBatchCapacityOutOfRange,
            ConfigError::OutgoingQueueCapacityOutOfRange => Self::OutgoingQueueCapacityOutOfRange,
        }
    }
}
