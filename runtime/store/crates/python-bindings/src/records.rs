// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::{
    buffer::{BufferRef, BufferRole, DataBuffer},
    process::ProcessOwned,
};
use pyo3::{PyTraverseError, PyVisit, exceptions::PyTypeError, ffi, prelude::*, types::PyBytes};

pub(crate) struct BufferItem {
    key: ProcessOwned<Py<PyBytes>>,
    buffer: ProcessOwned<Py<PyAny>>,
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
            key: ProcessOwned::new(key.clone().unbind()),
            buffer: ProcessOwned::new(buffer.clone().unbind()),
        })
    }

    pub(crate) fn parts(
        &self,
        py: Python<'_>,
        role: BufferRole,
    ) -> PyResult<(Vec<u8>, DataBuffer)> {
        let key = self.key.get()?.bind(py).as_bytes().to_vec();
        let buffer = DataBuffer::new(self.buffer.get()?.bind(py), role)?;
        Ok((key, buffer))
    }

    fn traverse(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if self.key.pid == std::process::id() {
            if let Ok(value) = self.key.get() {
                visit.call(value)?;
            }
            if let Ok(value) = self.buffer.get() {
                visit.call(value)?;
            }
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
