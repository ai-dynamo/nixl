// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_types::manager_rpc::wire;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Endpoint {
    NsClient,
    Manager,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestKind {
    StartPut,
    Commit,
    AbortPut,
    StartGet,
    Clear,
    SizeQuery,
    StableMetadataQuery,
    Completion,
    WriteFailed,
    InstallReadFence,
    ResolveReadFence,
    ReleaseAuthorization,
}

impl RequestKind {
    /// Accepts this request's typed response, a generic error, or a generic
    /// SUCCESS for a request without a dedicated response type.
    pub fn accepts_response(self, payload: &wire::message::Payload) -> bool {
        if let wire::message::Payload::GenericResponse(response) = payload {
            return response.code != wire::GenericResponseCode::Success as i32
                || matches!(
                    self,
                    Self::Completion | Self::WriteFailed | Self::ReleaseAuthorization
                );
        }
        payload_info(payload).0 == MessageKind::Response(self)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MessageKind {
    RegisterRequest,
    RegisterResponse,
    Request(RequestKind),
    Response(RequestKind),
    GenericResponse,
}

/// Send limits negotiated for one TCP connection. Local receive limits remain
/// unchanged; reconnect negotiates the limits again.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConnectionLimits {
    /// Fully written requests awaiting responses.
    pub max_in_flight_requests: usize,
    /// Encoded Message bytes, excluding the four-byte length prefix.
    pub max_send_frame_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ProtocolError {
    #[error("RPC message has no payload")]
    MissingPayload,
    #[error("RPC message is from {actual:?}, expected {expected:?}")]
    WrongSender {
        expected: Endpoint,
        actual: Endpoint,
    },
    #[error("registration envelope must have session ID and sequence zero")]
    InvalidRegistrationEnvelope,
    #[error("session ID must be nonzero")]
    ZeroSessionId,
    #[error("session message sequence must be nonzero")]
    ZeroSequence,
    #[error("registration incoming-request queue capacity must be nonzero")]
    ZeroIncomingRequestCapacity,
    #[error("registration receive frame limit must be nonzero")]
    ZeroMaxFrameBytes,
    #[error("registration client ID must not be empty")]
    EmptyClientId,
}

/// Caps outgoing requests by the peer's advertised receive capacity. The local
/// configured limit has already been validated as nonzero during construction.
pub fn effective_in_flight_limit(
    configured: usize,
    peer_capacity: u64,
) -> Result<usize, ProtocolError> {
    if peer_capacity == 0 {
        return Err(ProtocolError::ZeroIncomingRequestCapacity);
    }
    // Only the minimum matters when the peer's limit exceeds the local usize.
    Ok(configured.min(usize::try_from(peer_capacity).unwrap_or(usize::MAX)))
}

/// Caps encoded outgoing Message size by the peer's advertised receive limit.
/// The configured local limit has already been validated during construction.
pub fn effective_frame_limit(configured: usize, peer_max: u32) -> Result<usize, ProtocolError> {
    if peer_max == 0 {
        return Err(ProtocolError::ZeroMaxFrameBytes);
    }
    Ok(configured.min(usize::try_from(peer_max).unwrap_or(usize::MAX)))
}

/// Checks envelope shape and sender direction. Endpoints separately match
/// responses to outstanding requests; business fields are not checked here.
/// Sequence order is unrestricted.
pub fn validate_message(
    message: &wire::Message,
    sender: Endpoint,
) -> Result<MessageKind, ProtocolError> {
    let payload = message
        .payload
        .as_ref()
        .ok_or(ProtocolError::MissingPayload)?;
    let (kind, expected) = payload_info(payload);
    if let Some(expected) = expected
        && expected != sender
    {
        return Err(ProtocolError::WrongSender {
            expected,
            actual: sender,
        });
    }
    if matches!(
        kind,
        MessageKind::RegisterRequest | MessageKind::RegisterResponse
    ) {
        if message.session_id != 0 || message.sequence != 0 {
            return Err(ProtocolError::InvalidRegistrationEnvelope);
        }
    } else {
        if message.session_id == 0 {
            return Err(ProtocolError::ZeroSessionId);
        }
        if message.sequence == 0 {
            return Err(ProtocolError::ZeroSequence);
        }
    }
    Ok(kind)
}

fn payload_info(payload: &wire::message::Payload) -> (MessageKind, Option<Endpoint>) {
    use Endpoint::{Manager, NsClient};
    use MessageKind::{Request, Response};
    use RequestKind::*;
    use wire::message::Payload as P;
    match payload {
        P::RegisterRequest(_) => (MessageKind::RegisterRequest, Some(NsClient)),
        P::RegisterResponse(_) => (MessageKind::RegisterResponse, Some(Manager)),
        P::StartPutRequest(_) => (Request(StartPut), Some(NsClient)),
        P::StartPutResponse(_) => (Response(StartPut), Some(Manager)),
        P::CommitRequest(_) => (Request(Commit), Some(NsClient)),
        P::CommitResponse(_) => (Response(Commit), Some(Manager)),
        P::AbortPutRequest(_) => (Request(AbortPut), Some(NsClient)),
        P::AbortPutResponse(_) => (Response(AbortPut), Some(Manager)),
        P::StartGetRequest(_) => (Request(StartGet), Some(NsClient)),
        P::StartGetResponse(_) => (Response(StartGet), Some(Manager)),
        P::ClearRequest(_) => (Request(Clear), Some(NsClient)),
        P::ClearResponse(_) => (Response(Clear), Some(Manager)),
        P::SizeQueryRequest(_) => (Request(SizeQuery), Some(NsClient)),
        P::SizeQueryResponse(_) => (Response(SizeQuery), Some(Manager)),
        P::StableMetadataQueryRequest(_) => (Request(StableMetadataQuery), Some(NsClient)),
        P::StableMetadataQueryResponse(_) => (Response(StableMetadataQuery), Some(Manager)),
        P::Completion(_) => (Request(Completion), Some(NsClient)),
        P::WriteFailed(_) => (Request(WriteFailed), Some(NsClient)),
        P::InstallReadFence(_) => (Request(InstallReadFence), Some(Manager)),
        P::ReadFenceInstalled(_) => (Response(InstallReadFence), Some(NsClient)),
        P::ResolveReadFence(_) => (Request(ResolveReadFence), Some(Manager)),
        P::ReadFenceResolved(_) => (Response(ResolveReadFence), Some(NsClient)),
        P::ReleaseAuthorization(_) => (Request(ReleaseAuthorization), Some(Manager)),
        P::GenericResponse(_) => (MessageKind::GenericResponse, None),
    }
}
