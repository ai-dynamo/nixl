// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::Namespace;
use std::{path::PathBuf, time::Duration};

/// Local bounds. The handshake does not negotiate key or queue limits.
#[derive(Clone, Debug)]
pub struct Options {
    pub socket: PathBuf,
    pub namespace: Namespace,
    pub record_capacity: u32,
    pub active_calls: usize,
    pub queued_calls: usize,
    pub maximum_key_length: usize,
    pub maximum_batch_items: usize,
    pub microbatch_items: usize,
    pub microbatch_encoded_bytes: usize,
    pub maximum_namespace_length: usize,
    pub connect_timeout: Duration,
    pub operation_timeout: Duration,
    pub callback_timeout: Duration,
}
impl Options {
    pub fn new(socket: impl Into<PathBuf>, namespace: Namespace) -> Self {
        Self {
            socket: socket.into(),
            namespace,
            record_capacity: 64,
            active_calls: 64,
            queued_calls: 64,
            maximum_key_length: 4096,
            maximum_batch_items: 4096,
            microbatch_items: 64,
            microbatch_encoded_bytes: 65_536,
            maximum_namespace_length: 1024,
            connect_timeout: Duration::from_secs(5),
            operation_timeout: Duration::from_secs(30),
            callback_timeout: Duration::from_secs(30),
        }
    }
    pub(crate) fn valid(&self) -> bool {
        self.maximum_batch_items > 0
            && self.microbatch_items > 0
            && self.microbatch_encoded_bytes > 0
            && self.record_capacity > 0
            && self.active_calls > 0
            && self.maximum_key_length <= nixl_store_ipc::session::MAX_PAYLOAD as usize
            && self.active_calls.checked_add(self.queued_calls).is_some()
            && self.namespace.as_bytes().len() <= self.maximum_namespace_length
            && !self.connect_timeout.is_zero()
            && !self.operation_timeout.is_zero()
            && !self.callback_timeout.is_zero()
            && std::time::Instant::now()
                .checked_add(self.callback_timeout)
                .is_some()
            && std::time::Instant::now()
                .checked_add(self.connect_timeout)
                .is_some()
            && std::time::Instant::now()
                .checked_add(self.operation_timeout)
                .is_some()
    }
}
