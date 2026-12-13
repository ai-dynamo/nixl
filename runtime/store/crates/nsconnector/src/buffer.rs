// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use std::{ptr::NonNull, sync::Arc};

/// An unchecked caller-memory promise, private to submission and the worker.
pub(crate) struct CallerMemory {
    pub address: NonNull<u8>,
    pub capacity: usize,
    _context: Arc<dyn Send + Sync>,
    pub function: Option<Arc<crate::copy::CopyFunction>>,
}
impl CallerMemory {
    pub fn new(
        address: *mut u8,
        capacity: usize,
        context: Arc<dyn Send + Sync>,
        function: Option<Arc<crate::copy::CopyFunction>>,
    ) -> Option<Self> {
        Some(Self {
            address: NonNull::new(address)?,
            capacity,
            _context: context,
            function,
        })
    }
}
// SAFETY: only unsafe submission creates this value. Its caller keeps the range
// valid, immutable for writes/exclusive for reads, through true readiness.
// A single successful CopyWork gate permits one worker to access it. Queued
// exclusion removes and drops its data before readiness. No shared references
// expose this raw address; the coordinator never dereferences it.
unsafe impl Send for CallerMemory {}
