// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_types::internal::{
    ClearResponse, DrainWithInvalidate, InstallReadFence, ReleaseAuthorization,
};

use crate::clear_handler::ClearRequester;

/// Transport-neutral messages for the RPC layer to route and encode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ManagerOutbound {
    ClearResponse {
        requester: ClearRequester,
        response: ClearResponse,
    },
    InstallReadFence(InstallReadFence),
    DrainWithInvalidate(DrainWithInvalidate),
    AuthorizeLocalRelease(ReleaseAuthorization),
}
