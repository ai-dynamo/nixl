// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared framing, protocol rules, credits, and TCP helpers for Manager/NSClient RPC.
//! Connection management, queues, and business dispatch belong to each endpoint.

#![forbid(unsafe_code)]

mod config;
mod credits;
mod framing;
mod protocol;
mod send_queue;
mod tcp;

const FRAME_HEADER_BYTES: usize = 4;

pub use config::{
    ConfigError, DEFAULT_READ_AHEAD_BYTES, DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_BYTES,
    DEFAULT_SEND_BATCH_FRAMES, derived_outgoing_queue_capacity, normalize_read_ahead_bytes,
    normalize_send_batch_bytes, read_ahead_capacity, send_batch_capacity, validate_duration,
    validate_frame_limit, validate_nonzero,
};
pub use credits::{CreditPermit, CreditPool};
pub use framing::{
    FrameError, FrameReader, OutgoingBatch, OutgoingFrame, ReadProgress, WriteProgress,
};
pub use protocol::{
    ConnectionLimits, Endpoint, MessageKind, ProtocolError, RequestKind, effective_frame_limit,
    effective_in_flight_limit, validate_message,
};
pub use send_queue::{SendBudget, take_send_batch};
#[cfg(feature = "send-queue-diagnostics")]
pub use send_queue::{SendQueueDiagnostics, take_send_batch_with_diagnostics};
pub use tcp::{TcpKeepaliveConfig, TcpOptions, receive_frame, send_frame};
