// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::process::ProcessOwned;
use nixl_store_nsconnector::OperationHandle;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{mem::ManuallyDrop, time::Duration};

/// Caller roots outlive this wait, including signal handling, through true readiness.
pub(crate) fn wait<T: Clone + Send + Sync>(
    py: Python<'_>,
    handle: OperationHandle<T>,
) -> PyResult<T> {
    let handle = ProcessOwned::new(handle);
    let mut interrupted = None;
    loop {
        let observed = py.detach(|| {
            handle
                .get()?
                .wait_timeout(Duration::from_millis(50))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })?;
        handle.check()?;
        if interrupted.is_none() {
            // A signal hook may fork, even when it raises. Abandon its inherited error.
            let mut signals = ManuallyDrop::new(py.check_signals());
            handle.check()?;
            // SAFETY: checked original PID after the hook; take exactly once.
            interrupted = unsafe { ManuallyDrop::take(&mut signals) }.err();
        }
        if let Some(value) = observed {
            return interrupted.map_or(Ok(value), Err);
        }
    }
}
