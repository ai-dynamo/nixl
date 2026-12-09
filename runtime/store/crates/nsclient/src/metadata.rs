// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Opaque NIXL metadata for the local agent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NixlAgentMetadata(Vec<u8>);

impl NixlAgentMetadata {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

/// Opaque NIXL metadata for a registered region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NixlRegionMetadata(Vec<u8>);

impl NixlRegionMetadata {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}
