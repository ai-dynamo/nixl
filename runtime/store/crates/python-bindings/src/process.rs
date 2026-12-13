// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::mem::ManuallyDrop;

/// Abandon inherited native state instead of dropping mappings or taking locks.
pub(crate) struct ProcessOwned<T> {
    pub pid: u32,
    value: ManuallyDrop<T>,
}
impl<T> ProcessOwned<T> {
    pub fn new(value: T) -> Self {
        Self::at(std::process::id(), value)
    }
    pub fn at(pid: u32, value: T) -> Self {
        Self {
            pid,
            value: ManuallyDrop::new(value),
        }
    }

    #[allow(dead_code, reason = "used by dependent batch bindings")]
    pub fn into_inner(mut self) -> PyResult<T> {
        self.check()?;
        // SAFETY: take once in the creating process and suppress this wrapper's Drop.
        let value = unsafe { ManuallyDrop::take(&mut self.value) };
        std::mem::forget(self);
        Ok(value)
    }
    pub fn check(&self) -> PyResult<()> {
        check(self.pid)
    }
    pub fn get(&self) -> PyResult<&T> {
        self.check()?;
        Ok(&self.value)
    }
}
pub(crate) fn check(pid: u32) -> PyResult<()> {
    if pid != std::process::id() {
        Err(PyRuntimeError::new_err(
            "inherited NIXL Store state cannot be used after fork",
        ))
    } else {
        Ok(())
    }
}
impl<T> Drop for ProcessOwned<T> {
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            // SAFETY: exactly once, only in the creating process.
            unsafe { ManuallyDrop::drop(&mut self.value) };
        }
    }
}

/// Recheck origin before using a Python hook result, including its error.
pub(crate) fn after_hook<T>(pid: u32, value: PyResult<T>) -> PyResult<T> {
    let mut value = ManuallyDrop::new(value);
    check(pid)?;
    // SAFETY: take once after checking the PID; inherited values are abandoned.
    unsafe { ManuallyDrop::take(&mut value) }
}
