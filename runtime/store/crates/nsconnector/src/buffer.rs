// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::copy::CopyAction;
use nixl_store_types::api::MemoryType;
use std::{ptr::NonNull, sync::Arc};

/// An unchecked caller-memory promise, private to submission and the worker.
pub(crate) struct CallerMemory<A = Option<CopyAction>> {
    pub address: NonNull<u8>,
    pub capacity: usize,
    pub device: MemoryType,
    _context: Arc<dyn Send + Sync>,
    pub action: A,
}
impl CallerMemory {
    pub fn new(
        address: *mut u8,
        capacity: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
        action: Option<CopyAction>,
    ) -> Option<Self> {
        Some(Self {
            address: NonNull::new(address)?,
            capacity,
            device,
            _context: context,
            action,
        })
    }

    /// Extract the executable copy action for the worker, or return `self` if none is available.
    pub fn into_executable(self) -> Result<CallerMemory<CopyAction>, Self> {
        match self.action {
            Some(action) => Ok(CallerMemory {
                address: self.address,
                capacity: self.capacity,
                device: self.device,
                _context: self._context,
                action,
            }),
            None => Err(self),
        }
    }
}
// SAFETY: only unsafe submission creates this value. Its caller keeps the range
// valid, immutable for writes/exclusive for reads, through true readiness.
// A single successful CopyWork gate permits one worker to access it. Queued
// exclusion removes and drops its data before readiness. No shared references
// expose this raw address; the coordinator never dereferences it.
unsafe impl<A: Send> Send for CallerMemory<A> {}
