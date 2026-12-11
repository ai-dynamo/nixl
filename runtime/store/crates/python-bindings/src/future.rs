// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::{
    process::ProcessOwned,
    results::{self, Status},
};
use nixl_store_nsconnector::{BatchResult, ItemResult, LocalFailure, OperationHandle};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{
    mem::ManuallyDrop,
    time::{Duration, Instant},
};

enum Handle {
    One(OperationHandle<ItemResult>),
    Many(OperationHandle<BatchResult>),
}
enum Value {
    One(ItemResult),
    Many(BatchResult),
}
impl Handle {
    fn wait_timeout(&self, timeout: Duration) -> Result<Option<Value>, LocalFailure> {
        match self {
            Self::One(handle) => handle.wait_timeout(timeout).map(|v| v.map(Value::One)),
            Self::Many(handle) => handle.wait_timeout(timeout).map(|v| v.map(Value::Many)),
        }
    }
}

#[pyclass(frozen, weakref, module = "nixl_store._native")]
pub struct Future {
    handle: ProcessOwned<Handle>,
}
impl Future {
    pub(crate) fn many(handle: OperationHandle<BatchResult>) -> Self {
        Self {
            handle: ProcessOwned::new(Handle::Many(handle)),
        }
    }
    pub(crate) fn new(handle: OperationHandle<ItemResult>) -> Self {
        Self {
            handle: ProcessOwned::new(Handle::One(handle)),
        }
    }
}
#[pymethods]
impl Future {
    /// Check origin and abandon captured Python values in a forked child.
    #[pyo3(signature = (value=None))]
    fn _check_process(&self, value: Option<Py<PyAny>>) -> PyResult<Option<Py<PyAny>>> {
        crate::process::after_hook(self.handle.pid, Ok(value))
    }

    fn done(&self) -> PyResult<bool> {
        self.handle
            .get()?
            .wait_timeout(Duration::ZERO)
            .map(|value| value.is_some())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
    #[pyo3(signature = (timeout=None))]
    fn wait(&self, py: Python<'_>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let handle = self.handle.get()?;
        let timeout = timeout
            .map(|value| crate::process::after_hook(self.handle.pid, value.extract::<f64>()))
            .transpose()?;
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
            let observed = py.detach(|| handle.wait_timeout(slice));
            self.handle.check()?;
            let mut signals = ManuallyDrop::new(py.check_signals());
            self.handle.check()?;
            // SAFETY: original PID checked after the arbitrary signal hook.
            unsafe { ManuallyDrop::take(&mut signals) }?;
            if let Some(value) = observed.map_err(|e| PyRuntimeError::new_err(e.to_string()))? {
                return crate::process::after_hook(
                    self.handle.pid,
                    match value {
                        Value::One(value) => results::status(py, value),
                        Value::Many(value) => results::statuses(py, value),
                    },
                );
            }
            if deadline.is_some_and(|end| Instant::now() >= end) {
                return crate::process::after_hook(
                    self.handle.pid,
                    Py::new(py, Status::NotReady).map(|v| v.into_any()),
                );
            }
        }
    }
}
