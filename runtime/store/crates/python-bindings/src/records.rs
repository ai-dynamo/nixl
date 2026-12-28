// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::buffer::{BufferRef, BufferRole, DataBuffer};
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyRuntimeError, PyTypeError},
    ffi,
    prelude::*,
    types::PyBytes,
};
use std::mem::ManuallyDrop;

pub(crate) struct BufferItem {
    pid: u32,
    key: ManuallyDrop<Py<PyBytes>>,
    buffer: ManuallyDrop<Py<PyAny>>,
}

impl Drop for BufferItem {
    fn drop(&mut self) {
        // A last decref of either input can run a Python finalizer after fork.
        if self.pid == std::process::id() {
            // SAFETY: both references are initialized in new and dropped only here.
            unsafe {
                ManuallyDrop::drop(&mut self.key);
                ManuallyDrop::drop(&mut self.buffer);
            }
        }
    }
}

impl BufferItem {
    fn new(
        key: &Bound<'_, PyBytes>,
        buffer: &Bound<'_, PyAny>,
        role: BufferRole,
    ) -> PyResult<Self> {
        if let Ok(reference) = buffer.cast::<BufferRef>() {
            reference.get().operation_address(role)?;
        // SAFETY: buffer is a live object under the GIL. This does not call its exporter.
        } else if unsafe { ffi::PyObject_CheckBuffer(buffer.as_ptr()) } == 0 {
            return Err(PyTypeError::new_err(
                "expected a buffer export or BufferRef",
            ));
        }
        Ok(Self {
            pid: std::process::id(),
            key: ManuallyDrop::new(key.clone().unbind()),
            buffer: ManuallyDrop::new(buffer.clone().unbind()),
        })
    }

    pub(crate) fn parts(
        &self,
        py: Python<'_>,
        role: BufferRole,
    ) -> PyResult<(Vec<u8>, DataBuffer)> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                nixl_store_nsconnector::LocalFailure::PostFork.to_string(),
            ));
        }
        let key = self.key.bind(py).as_bytes().to_vec();
        let buffer = DataBuffer::new(self.buffer.bind(py), role)?;
        Ok((key, buffer))
    }

    fn traverse(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if self.pid == std::process::id() {
            visit.call(&*self.key)?;
            visit.call(&*self.buffer)?;
        }
        Ok(())
    }
}

#[pyclass(frozen, module = "nixl_store._native")]
pub struct PutItem(pub(crate) BufferItem);

#[pymethods]
impl PutItem {
    #[new]
    #[pyo3(signature = (key, value, /))]
    fn new(key: &Bound<'_, PyBytes>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        BufferItem::new(key, value, BufferRole::Source).map(Self)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.0.traverse(visit)
    }
}

#[pyclass(frozen, module = "nixl_store._native")]
pub struct GetItem(pub(crate) BufferItem);

#[pymethods]
impl GetItem {
    #[new]
    #[pyo3(signature = (key, dest, /))]
    fn new(key: &Bound<'_, PyBytes>, dest: &Bound<'_, PyAny>) -> PyResult<Self> {
        BufferItem::new(key, dest, BufferRole::Destination).map(Self)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.0.traverse(visit)
    }
}
