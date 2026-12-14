// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Pinned Python buffers stay on the calling stack, never in native contexts.
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyBufferError, PyRuntimeError, PyValueError},
    ffi,
    prelude::*,
    types::PyBytes,
};
use std::{
    mem::ManuallyDrop,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

struct Export {
    pid: u32,
    view: Box<ffi::Py_buffer>,
    owner: ManuallyDrop<Py<PyAny>>,
    view_owner: ManuallyDrop<Option<Py<PyAny>>>,
}
// SAFETY: immutable export metadata pins Python storage. Release attaches to the
// GIL; callers exclude conflicting memory access. Native execution never owns it.
unsafe impl Send for Export {}
unsafe impl Sync for Export {}
impl Drop for Export {
    fn drop(&mut self) {
        // A forked child leaks the export and its references: release or a last
        // decref may run exporter code that is unsafe after fork. Release under
        // the GIL; leak during finalization.
        if self.pid != std::process::id() {
            return;
        }
        let _ = Python::try_attach(|_| {
            // SAFETY: exactly one successful acquisition, released once; each
            // reference is dropped once, here, and never accessed afterwards.
            unsafe {
                ffi::PyBuffer_Release(self.view.as_mut());
                ManuallyDrop::drop(&mut self.owner);
                ManuallyDrop::drop(&mut self.view_owner);
            }
        });
    }
}
#[pyclass(
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "nixl_store._native"
)]
#[derive(Clone, Copy, PartialEq)]
pub enum MemoryType {
    CpuDram,
}

#[pyclass(frozen, weakref, module = "nixl_store._native")]
pub struct BufferRef {
    pid: u32,
    address: usize,
    capacity: usize,
    writable: bool,
    device: MemoryType,
    export: Option<Export>,
    scope: Option<Arc<AtomicBool>>,
}
impl BufferRef {
    pub(crate) fn borrowed(
        address: usize,
        capacity: usize,
        writable: bool,
        scope: Arc<AtomicBool>,
    ) -> Self {
        Self {
            pid: std::process::id(),
            address,
            capacity,
            writable,
            device: MemoryType::CpuDram,
            export: None,
            scope: Some(scope),
        }
    }
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                nixl_store_nsconnector::LocalFailure::PostFork.to_string(),
            ));
        }
        if self
            .scope
            .as_ref()
            .is_some_and(|scope| !scope.load(Ordering::Acquire))
        {
            return Err(PyRuntimeError::new_err(
                "callback BufferRef is no longer active",
            ));
        }
        Ok(())
    }
    pub(crate) fn operation_address(&self, role: BufferRole) -> PyResult<usize> {
        self.check()?;
        // Holding a callback view cannot keep its underlying storage alive.
        if self.scope.is_some() {
            return Err(PyValueError::new_err(match role {
                BufferRole::Source => "callback BufferRef cannot be used as a write source",
                BufferRole::Destination => "callback BufferRef cannot be used as a GET destination",
            }));
        }
        if matches!(role, BufferRole::Destination) && !self.writable {
            return Err(PyBufferError::new_err(
                "destination buffer must be writable",
            ));
        }
        self.range_address()
    }

    fn range_address(&self) -> PyResult<usize> {
        if self.address == 0
            || self
                .address
                .checked_add(self.capacity)
                .is_none_or(|end| end > isize::MAX as usize)
        {
            return Err(PyValueError::new_err(
                "null, overflowing or unrepresentable memory range",
            ));
        }
        Ok(self.address)
    }

    fn acquire(obj: &Bound<'_, PyAny>, flags: std::ffi::c_int) -> PyResult<Self> {
        let pid = std::process::id();
        // PyBuffer_FillInfo metadata can refer into Py_buffer: never move its pointee.
        let mut view = Box::<ffi::Py_buffer>::new_uninit();
        // SAFETY: final-address output is uninitialized, obj is live under the GIL.
        let acquired = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), flags) };
        if acquired != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        // SAFETY: successful GetBuffer initialized the entire structure.
        let view = unsafe { view.assume_init() };
        let export = Export {
            pid,
            owner: ManuallyDrop::new(obj.clone().unbind()),
            // SAFETY: successful GetBuffer's obj is null or a live owned reference.
            view_owner: ManuallyDrop::new(unsafe {
                Py::from_borrowed_ptr_or_opt(obj.py(), view.obj)
            }),
            view,
        };
        let view = export.view.as_ref();
        // SAFETY: live metadata. SIMPLE omits optional shape and stride fields.
        let contiguous = unsafe { ffi::PyBuffer_IsContiguous(view, b'C' as std::ffi::c_char) } != 0;
        let indirect = !view.suboffsets.is_null()
            && (0..view.ndim).any(|i| unsafe { *view.suboffsets.add(i as usize) } >= 0);
        if !contiguous || indirect || view.len < 0 || view.ndim < 0 {
            return Err(PyBufferError::new_err(
                "a C-contiguous direct buffer is required",
            ));
        }
        Ok(Self {
            pid,
            address: view.buf as usize,
            capacity: view.len as usize,
            writable: view.readonly == 0,
            device: MemoryType::CpuDram,
            export: Some(export),
            scope: None,
        })
    }
}
#[derive(Clone, Copy)]
pub(crate) enum BufferRole {
    Source,
    Destination,
}

/// The caller roots the input through completion. Direct Python buffers also
/// need a separate export for the duration of the operation.
pub(crate) struct DataBuffer {
    pub(crate) address: usize,
    pub(crate) length: usize,
    _export: Option<BufferRef>,
}

impl DataBuffer {
    pub(crate) fn new(value: &Bound<'_, PyAny>, role: BufferRole) -> PyResult<Self> {
        if let Ok(buffer) = value.cast::<BufferRef>() {
            let buffer = buffer.get();
            return Ok(Self {
                address: buffer.operation_address(role)?,
                length: buffer.capacity,
                _export: None,
            });
        }
        if matches!(role, BufferRole::Source)
            && let Ok(bytes) = value.cast::<PyBytes>()
        {
            let bytes = bytes.as_bytes();
            return Ok(Self {
                address: bytes.as_ptr() as usize,
                length: bytes.len(),
                _export: None,
            });
        }
        let flags = match role {
            BufferRole::Source => ffi::PyBUF_SIMPLE,
            BufferRole::Destination => ffi::PyBUF_WRITABLE,
        };
        let buffer = BufferRef::acquire(value, flags).map_err(|error| {
            let py = value.py();
            if error.is_instance_of::<PyValueError>(py) {
                // Some exporters report an unsupported layout or access request as ValueError.
                let refused = PyBufferError::new_err(
                    "buffer exporter rejected the requested layout or access",
                );
                refused.set_cause(py, Some(error));
                refused
            } else {
                error
            }
        })?;
        Ok(Self {
            address: buffer.operation_address(role)?,
            length: buffer.capacity,
            _export: Some(buffer),
        })
    }
}

#[pymethods]
impl BufferRef {
    #[staticmethod]
    fn from_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::acquire(obj, ffi::PyBUF_FULL_RO)
    }

    #[staticmethod]
    #[pyo3(signature = (ptr, nbytes, device=MemoryType::CpuDram))]
    fn from_address(ptr: usize, nbytes: usize, device: MemoryType) -> PyResult<Self> {
        let buffer = Self {
            pid: std::process::id(),
            address: ptr,
            capacity: nbytes,
            writable: true,
            device,
            export: None,
            scope: None,
        };
        buffer.range_address()?;
        Ok(buffer)
    }
    #[getter]
    fn ptr(&self) -> PyResult<usize> {
        self.check()?;
        Ok(self.address)
    }
    #[getter]
    fn nbytes(&self) -> PyResult<usize> {
        self.check()?;
        Ok(self.capacity)
    }
    #[getter]
    fn device(&self) -> PyResult<MemoryType> {
        self.check()?;
        Ok(self.device)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if self.pid == std::process::id()
            && let Some(export) = &self.export
        {
            visit.call(&*export.owner)?;
            if let Some(owner) = &*export.view_owner {
                visit.call(owner)?;
                // One more edge is owned by Py_buffer.obj, until Release.
                visit.call(owner)?;
            }
        }
        Ok(())
    }
}
