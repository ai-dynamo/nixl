// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::results::{self, Status};
use nixl_store_nsconnector::{BatchResult, ItemResult, LocalFailure, OperationHandle};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::time::{Duration, Instant};

enum Handle {
    One(OperationHandle<ItemResult>),
    Many(OperationHandle<BatchResult>),
}
enum Value {
    One(ItemResult),
    Many(BatchResult),
}
impl Handle {
    /// The native handle rejects an inherited handle with PostFork.
    fn wait_timeout(&self, timeout: Duration) -> PyResult<Option<Value>> {
        match self {
            Self::One(handle) => handle.wait_timeout(timeout).map(|v| v.map(Value::One)),
            Self::Many(handle) => handle.wait_timeout(timeout).map(|v| v.map(Value::Many)),
        }
        .map_err(|e: LocalFailure| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyclass(frozen, weakref, module = "nixl_store._native")]
pub struct Future {
    handle: Handle,
}
impl Future {
    pub(crate) fn many(handle: OperationHandle<BatchResult>) -> Self {
        Self {
            handle: Handle::Many(handle),
        }
    }
    pub(crate) fn new(handle: OperationHandle<ItemResult>) -> Self {
        Self {
            handle: Handle::One(handle),
        }
    }
}
#[pymethods]
impl Future {
    fn done(&self) -> PyResult<bool> {
        Ok(self.handle.wait_timeout(Duration::ZERO)?.is_some())
    }
    #[pyo3(signature = (timeout=None))]
    fn wait(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<Py<PyAny>> {
        let deadline = timeout
            .map(|value| {
                if !value.is_finite() || value < 0.0 {
                    return Err(PyValueError::new_err(
                        "timeout must be finite and nonnegative",
                    ));
                }
                Duration::try_from_secs_f64(value)
                    .ok()
                    .and_then(|value| Instant::now().checked_add(value))
                    .ok_or_else(|| PyValueError::new_err("timeout is unrepresentable"))
            })
            .transpose()?;
        loop {
            let slice = deadline.map_or(Duration::from_millis(50), |end| {
                end.saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(50))
            });
            let observed = py.detach(|| self.handle.wait_timeout(slice));
            py.check_signals()?;
            if let Some(value) = observed? {
                return match value {
                    Value::One(value) => results::status(py, value),
                    Value::Many(value) => results::statuses(py, value),
                };
            }
            if deadline.is_some_and(|end| Instant::now() >= end) {
                return Py::new(py, Status::NotReady).map(|v| v.into_any());
            }
        }
    }
}
