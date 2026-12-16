// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Python callable conversion only; Rust selects and executes the copy.
use crate::{buffer::BufferRef, results::Status};
use nixl_store_nsconnector::{CopyDestination, CopyFunction, CopyMode, CopySource};
use nixl_store_types::internal::CopyError;
use pyo3::{exceptions::PyTypeError, ffi, prelude::*};
use std::{
    mem::ManuallyDrop,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

struct Callable(ManuallyDrop<Py<PyAny>>);
impl Drop for Callable {
    fn drop(&mut self) {
        // Native handles retain their inherited state in the child, including callback Arcs.
        // Release under the GIL; during interpreter finalization, leak instead of deferring.
        let _ = Python::try_attach(|_| {
            // SAFETY: released once, under the GIL.
            unsafe { ManuallyDrop::drop(&mut self.0) };
        });
    }
}
struct Scope(Arc<AtomicBool>);
impl Scope {
    fn end(&self) {
        self.0.store(false, Ordering::Release);
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        self.end();
    }
}
impl Callable {
    fn invoke(
        &self,
        source: CopySource<'_>,
        mut destination: CopyDestination<'_>,
    ) -> Result<(), CopyError> {
        if source.device() != nixl_store_types::api::MemoryType::CpuDram
            || destination.device() != nixl_store_types::api::MemoryType::CpuDram
        {
            return Err(CopyError::UnsupportedDevice);
        }
        Python::try_attach(|py| {
            let scope = Scope(Arc::new(AtomicBool::new(true)));
            let size = source.len();
            let dst = BufferRef::borrowed(
                destination.as_mut_ptr() as usize,
                size,
                true,
                scope.0.clone(),
            );
            let src = BufferRef::borrowed(source.as_ptr() as usize, size, false, scope.0.clone());
            let value = self.0.bind(py).call1((dst, src, size));
            // Expire views before return conversion, error/frame destruction or close.
            scope.end();
            let value = value.map_err(|_| CopyError::CallbackFailed)?;
            if let Ok(status) = value.extract::<Status>() {
                return match status {
                    Status::Completed => Ok(()),
                    Status::NoCopyFnRegistered => Err(CopyError::NoCopyFnRegistered),
                    Status::UnsupportedDevice => Err(CopyError::UnsupportedDevice),
                    Status::UnexpectedCopySpec => Err(CopyError::UnexpectedCopySpec),
                    _ => Err(CopyError::CallbackFailed),
                };
            }
            // A synchronous wrapper can return a coroutine; close only that exact type.
            // SAFETY: value is a live Python object under the GIL.
            if unsafe { ffi::PyCoro_CheckExact(value.as_ptr()) } != 0 {
                let _ = value.call_method0("close");
            }
            Err(CopyError::CallbackFailed)
        })
        .unwrap_or(Err(CopyError::CallbackFailed))
    }
}

pub(crate) fn function(
    callback: &Bound<'_, PyAny>,
    argument: &str,
) -> PyResult<Option<Arc<CopyFunction>>> {
    if callback.is_none() {
        return Ok(None);
    }
    if !callback.is_callable() {
        return Err(PyTypeError::new_err(format!(
            "{argument} must be callable or None"
        )));
    }
    let is_async = PyModule::import(callback.py(), "nixl_store._callback")?
        .getattr("is_async_copy")?
        .call1((callback,))?
        .extract::<bool>()?;
    if is_async {
        return Err(PyTypeError::new_err("copy callback must be synchronous"));
    }
    let owner = Callable(ManuallyDrop::new(callback.clone().unbind()));
    Ok(Some(Arc::new(move |source, destination| {
        owner.invoke(source, destination)
    })))
}

pub(crate) fn mode(copy: Option<&Bound<'_, PyAny>>) -> PyResult<CopyMode> {
    let callback = copy
        .map(|function_arg| function(function_arg, "copy"))
        .transpose()?
        .flatten();
    Ok(callback.map_or(CopyMode::Auto, CopyMode::Callback))
}
