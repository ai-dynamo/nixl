// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::{
    buffer::{BufferRole, DataBuffer},
    callback, results,
    wait::wait,
};
use nixl_store_nsconnector::{
    BatchKind, Connector as Native, IdentifierLimits, Namespace, Options,
};
use pyo3::{
    exceptions::{PyOSError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use std::sync::Arc;

#[pyclass(frozen, module = "nixl_store._native")]
pub struct Connector {
    pid: u32,
    native: Native,
}
#[pymethods]
impl Connector {
    #[new]
    fn new(py: Python<'_>, socket: String, namespace: &Bound<'_, PyBytes>) -> PyResult<Self> {
        Self::connect(py, socket, namespace)
    }
    #[staticmethod]
    fn connect(py: Python<'_>, socket: String, namespace: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let namespace = Namespace::try_new(namespace.as_bytes(), IdentifierLimits::new(4096, 1024))
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        let options = Options::new(socket, namespace);
        let native = py
            .detach(|| Native::connect(options))
            .map_err(|e| PyOSError::new_err(e.to_string()))?;
        Ok(Self {
            pid: std::process::id(),
            native,
        })
    }
    fn register_copy_fn(
        &self,
        src_device: crate::buffer::MemoryType,
        dst_device: crate::buffer::MemoryType,
        r#fn: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let native = self.native()?;
        if src_device != crate::buffer::MemoryType::CpuDram
            || dst_device != crate::buffer::MemoryType::CpuDram
        {
            return Err(PyValueError::new_err("only CPU_DRAM copies are supported"));
        }
        let selected = crate::callback::function(r#fn, "fn")?;
        let result = native.register_copy_fn(
            nixl_store_types::api::MemoryType::CpuDram,
            nixl_store_types::api::MemoryType::CpuDram,
            selected,
        );
        result.map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    #[pyo3(signature = (key, value, /, *, copy=None))]
    fn put(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyBytes>,
        value: &Bound<'_, PyAny>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<results::PutResult> {
        self.write(py, key, value, copy, false)
    }

    #[pyo3(signature = (key, value, /, *, copy=None))]
    fn upsert(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyBytes>,
        value: &Bound<'_, PyAny>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<results::PutResult> {
        self.write(py, key, value, copy, true)
    }

    #[pyo3(signature = (key, dest, /, *, copy=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyBytes>,
        dest: &Bound<'_, PyAny>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<results::GetResult> {
        let native = self.native()?;
        let mode = callback::mode(copy)?;
        let destination = DataBuffer::new(dest, BufferRole::Destination)?;
        // SAFETY: the argument and any direct export pin storage through readiness,
        // including deferred signals. The caller keeps destination access exclusive.
        let handle = unsafe {
            native.submit_get_with(
                key.as_bytes(),
                destination.address as *mut u8,
                destination.length,
                nixl_store_types::api::MemoryType::CpuDram,
                Arc::new(()),
                mode,
            )
        };
        let result = wait(py, handle);
        drop(destination);
        results::get(result?)
    }

    fn size_query(&self, py: Python<'_>, key: &Bound<'_, PyBytes>) -> PyResult<u64> {
        let handle = self.native()?.submit_size_query(key.as_bytes());
        results::size(py, wait(py, handle)?)
    }
    fn clear(&self, key: &Bound<'_, PyBytes>) -> PyResult<crate::future::Future> {
        Ok(crate::future::Future::new(
            self.native()?.clear(key.as_bytes()),
        ))
    }
    fn size_query_many(&self, py: Python<'_>, keys: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let native = self.native()?;
        let keys = crate::batch::keys(keys)?;
        let keys = keys.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let value = wait(py, native.submit_size_query_many(&keys))?;
        results::sizes(py, value)
    }
    fn clear_many(&self, keys: &Bound<'_, PyAny>) -> PyResult<crate::future::Future> {
        let native = self.native()?;
        let keys = crate::batch::keys(keys)?;
        let keys = keys.iter().map(Vec::as_slice).collect::<Vec<_>>();
        Ok(crate::future::Future::many(native.clear_many(&keys)))
    }
    #[pyo3(signature = (items, *, copy=None))]
    fn put_many(
        &self,
        py: Python<'_>,
        items: &Bound<'_, PyAny>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.write_many(py, items, BatchKind::Put, copy)
    }

    #[pyo3(signature = (items, *, copy=None))]
    fn upsert_many(
        &self,
        py: Python<'_>,
        items: &Bound<'_, PyAny>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.write_many(py, items, BatchKind::Upsert, copy)
    }

    #[pyo3(signature = (items, *, copy=None))]
    fn get_many(
        &self,
        py: Python<'_>,
        items: &Bound<'_, PyAny>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let native = self.native()?;
        let mode = callback::mode(copy)?;
        let result = crate::batch::data(py, native, items, BatchKind::Get, mode)?;
        results::gets(py, result)
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let native = self.native()?;
        let result = py.detach(|| {
            native.shutdown()?;
            // Release Python registration ownership only after actual native drain.
            native.clear_copy_fns()
        });
        result.map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}
impl Connector {
    /// Inherited use after fork raises; the native Connector also rejects it and
    /// leaks its inherited state on drop in the child.
    fn native(&self) -> PyResult<&Native> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                nixl_store_nsconnector::LocalFailure::PostFork.to_string(),
            ));
        }
        Ok(&self.native)
    }

    fn write_many(
        &self,
        py: Python<'_>,
        items: &Bound<'_, PyAny>,
        kind: BatchKind,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let native = self.native()?;
        let mode = callback::mode(copy)?;
        let result = crate::batch::data(py, native, items, kind, mode)?;
        results::puts(py, result)
    }

    fn write(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyBytes>,
        value: &Bound<'_, PyAny>,
        copy: Option<&Bound<'_, PyAny>>,
        upsert: bool,
    ) -> PyResult<results::PutResult> {
        let native = self.native()?;
        let mode = callback::mode(copy)?;
        let source = DataBuffer::new(value, BufferRole::Source)?;
        let address = source.address as *const u8;
        // SAFETY: value and the source export stay rooted through native readiness.
        // The caller keeps the source immutable and any raw allocation alive.
        let handle = unsafe {
            if upsert {
                native.submit_upsert_with(
                    key.as_bytes(),
                    address,
                    source.length,
                    nixl_store_types::api::MemoryType::CpuDram,
                    Arc::new(()),
                    mode,
                )
            } else {
                native.submit_put_with(
                    key.as_bytes(),
                    address,
                    source.length,
                    nixl_store_types::api::MemoryType::CpuDram,
                    Arc::new(()),
                    mode,
                )
            }
        };
        let result = wait(py, handle);
        drop(source);
        results::put(result?)
    }
}
