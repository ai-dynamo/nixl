// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session messages: what the connector and NSClient send each other on the
//! connected socket after the attachment handshake, specified in
//! `docs/ipc-session.md`.
//!
//! In this version only the connector sends: [`ConnectorMessage::Requests`],
//! batches of items that each name their operation and completion record,
//! and [`ConnectorMessage::Detach`]. Results travel in the shared completion
//! records, not on the socket.

use serde::Serialize;
use serde::de::DeserializeOwned;

mod channel;
mod message;

pub use channel::*;
pub use message::*;

/// NSClient's end of a session: it sends [`NsClientMessage`] and receives
/// [`ConnectorMessage`].
pub type NsClientChannel = SessionChannel<NsClientMessage, ConnectorMessage>;

/// The connector's end of a session: it sends [`ConnectorMessage`] and
/// receives [`NsClientMessage`].
pub type ConnectorChannel = SessionChannel<ConnectorMessage, NsClientMessage>;

/// Largest payload of a session frame.
pub const MAX_PAYLOAD: u32 = 64 << 10;

/// The payload length of `message` in a session frame, computed with the
/// encoding that [`SessionChannel::send`] uses, without encoding it.
pub fn payload_length<M: SessionMessage>(message: &M) -> Result<usize, postcard::Error> {
    postcard::experimental::serialized_size(message)
}

/// Whether `message` fits one session frame. A sender that cuts a batch into
/// messages checks each message with it before
/// [`send`](SessionChannel::send), which refuses a message that does not fit.
pub fn fits<M: SessionMessage>(message: &M) -> Result<bool, postcard::Error> {
    Ok(payload_length(message)? <= MAX_PAYLOAD as usize)
}

/// A message one side of a session sends.
pub trait SessionMessage: Serialize + DeserializeOwned {
    /// Whether a frame of this message type can carry descriptors. If not,
    /// its receiver reads many frames per `recvmsg`.
    const CARRIES_DESCRIPTORS: bool;

    /// Whether its sender may send nothing after it.
    fn is_final(&self) -> bool;

    /// Checks the rules a decoded message must keep beyond its encoding. The
    /// channel calls it on every message it receives, before handing the
    /// message out; a fault fails the channel.
    fn check(&self) -> Result<(), MessageFault>;
}
