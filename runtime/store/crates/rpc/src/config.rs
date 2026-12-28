// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::{Duration, Instant};

use crate::FRAME_HEADER_BYTES;

pub const DEFAULT_READ_AHEAD_BYTES: usize = 32 * 1024;
pub const DEFAULT_SEND_BATCH_BYTES: usize = 32 * 1024;
/// Default bound on per-frame work and metadata in one send batch.
pub const DEFAULT_SEND_BATCH_FRAMES: usize = 32;
/// Default number of inbound frames handled in one receive turn before the
/// connection worker polls other work.
pub const DEFAULT_RECEIVE_BATCH_FRAMES: usize = 32;

/// Validation errors for shared RPC options.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ConfigError {
    #[error("RPC option `{field}` must be nonzero")]
    Zero { field: &'static str },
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
    #[error("derived outgoing queue capacity exceeds usize")]
    OutgoingQueueCapacityOutOfRange,
}

/// Bounds the mixed outgoing queue by local requests and replies owed to the peer.
/// Endpoint configuration validates the two component limits separately.
pub fn derived_outgoing_queue_capacity(
    request_credit_capacity: usize,
    incoming_request_window: usize,
) -> Result<usize, ConfigError> {
    request_credit_capacity
        .checked_add(incoming_request_window)
        .ok_or(ConfigError::OutgoingQueueCapacityOutOfRange)
}

pub fn validate_nonzero(field: &'static str, value: usize) -> Result<(), ConfigError> {
    if value == 0 {
        return Err(ConfigError::Zero { field });
    }
    Ok(())
}

pub fn validate_duration(field: &'static str, value: Duration) -> Result<(), ConfigError> {
    if value.is_zero() {
        return Err(ConfigError::Zero { field });
    }
    if Instant::now().checked_add(value).is_none() {
        return Err(ConfigError::DurationOutOfRange { field });
    }
    Ok(())
}

pub fn validate_frame_limit(maximum: usize) -> Result<(), ConfigError> {
    validate_nonzero("max_frame_bytes", maximum)?;
    if u32::try_from(maximum).is_err() || maximum.checked_add(FRAME_HEADER_BYTES).is_none() {
        return Err(ConfigError::FrameLengthOutOfRange);
    }
    Ok(())
}

/// Resolves the requested capacity without allocating or logging.
pub fn read_ahead_capacity(requested: usize) -> Result<usize, ConfigError> {
    frame_buffer_capacity(
        requested,
        "read_ahead_bytes",
        ConfigError::ReadAheadCapacityOutOfRange,
    )
}

/// Resolves the requested capacity and logs any adjustment.
pub fn normalize_read_ahead_bytes(requested: usize) -> Result<usize, ConfigError> {
    let capacity = read_ahead_capacity(requested)?;
    if capacity != requested {
        tracing::warn!(
            requested_bytes = requested,
            effective_bytes = capacity,
            "RPC read-ahead capacity increased to fit the frame header"
        );
    }
    Ok(capacity)
}

/// Resolves the requested send buffer capacity without allocating or logging.
pub fn send_batch_capacity(requested: usize) -> Result<usize, ConfigError> {
    frame_buffer_capacity(
        requested,
        "send_batch_bytes",
        ConfigError::SendBatchCapacityOutOfRange,
    )
}

/// Resolves the requested send buffer capacity and logs any adjustment.
pub fn normalize_send_batch_bytes(requested: usize) -> Result<usize, ConfigError> {
    let capacity = send_batch_capacity(requested)?;
    if capacity != requested {
        tracing::warn!(
            requested_bytes = requested,
            effective_bytes = capacity,
            "RPC send batch capacity increased to fit the frame header"
        );
    }
    Ok(capacity)
}

fn frame_buffer_capacity(
    requested: usize,
    field: &'static str,
    out_of_range: ConfigError,
) -> Result<usize, ConfigError> {
    validate_nonzero(field, requested)?;
    if requested > isize::MAX as usize {
        return Err(out_of_range);
    }
    Ok(requested.max(FRAME_HEADER_BYTES))
}
