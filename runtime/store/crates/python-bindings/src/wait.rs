// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use nixl_store_nsconnector::OperationHandle;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::time::Duration;

/// Caller roots outlive this wait, including signal handling, through true readiness:
/// a signal's error is raised only once the native operation is ready.
pub(crate) fn wait<T: Clone + Send + Sync>(
    py: Python<'_>,
    handle: OperationHandle<T>,
) -> PyResult<T> {
    let mut interrupted = None;
    loop {
        let observed = py
            .detach(|| handle.wait_timeout(Duration::from_millis(50)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if interrupted.is_none() {
            interrupted = py.check_signals().err();
        }
        if let Some(value) = observed {
            return interrupted.map_or(Ok(value), Err);
        }
    }
}
