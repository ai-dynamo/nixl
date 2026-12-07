// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_types::internal::{
    ClearResponse, CommitResponse, InstallReadFence, ReleaseAuthorization, ResolveReadFence,
};

use crate::rpc::RequestContext;

/// Transport-neutral messages emitted inside `SlotTable` / `ClearHandler` locks
/// for the outbound actor to route and encode in causal order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ManagerOutbound {
    /// Answer to a Clear request (immediate, rejected, self-clear, or fenced).
    ClearResponse {
        context: RequestContext,
        response: ClearResponse,
    },
    /// Answer to a Commit request (immediate or completed after a fence).
    CommitResponse {
        context: RequestContext,
        response: CommitResponse,
    },
    /// Request to the slot owner (taken from the slot) to fence its local reads.
    InstallReadFence(InstallReadFence),
    /// Request to the slot owner (taken from the slot) to resolve a fence it installed.
    ResolveReadFence(ResolveReadFence),
    /// Request to the slot owner (taken from the slot) to release a drained
    /// Local slot.
    AuthorizeLocalRelease(ReleaseAuthorization),
}
