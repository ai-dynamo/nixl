// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Python sequence conversion only. Rust validates and admits the complete batch.
use crate::{
    buffer::BufferRole,
    process::{self, ProcessOwned, after_hook},
    records::{GetItem, PutItem},
};
use nixl_store_nsconnector::{BatchBuffer, BatchKind};
use pyo3::{
    exceptions::{PyBufferError, PyTypeError},
    prelude::*,
    types::PyBytes,
};
use std::sync::Arc;

fn vector<T>(length: usize) -> PyResult<Vec<T>> {
    let mut value = Vec::new();
    value
        .try_reserve_exact(length)
        .map_err(|_| pyo3::exceptions::PyMemoryError::new_err("batch input cannot be allocated"))?;
    Ok(value)
}

fn indexed_item_result<T>(
    py: Python<'_>,
    pid: u32,
    index: usize,
    result: PyResult<T>,
) -> PyResult<T> {
    ProcessOwned::at(pid, result)
        .into_inner()?
        .map_err(|error| {
            if error.is_instance_of::<PyBufferError>(py) {
                let indexed =
                    PyBufferError::new_err(format!("batch item {index} has an unusable buffer"));
                indexed.set_cause(py, Some(error));
                indexed
            } else {
                error
            }
        })
}

pub(crate) fn keys(pid: u32, values: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<u8>>> {
    process::check(pid)?;
    let sequence = values;
    let length = after_hook(pid, sequence.len())?;
    let mut keys = vector(length)?;
    for index in 0..length {
        let item = ProcessOwned::new(after_hook(pid, sequence.get_item(index))?.unbind());
        let key = ProcessOwned::new(
            item.get()?
                .bind(values.py())
                .cast::<PyBytes>()
                .map(|key| key.as_bytes().to_vec())
                .map_err(|_| PyTypeError::new_err("batch keys must be bytes")),
        );
        drop(item);
        process::check(pid)?; // a temporary key destructor can fork
        keys.push(key.into_inner()??);
    }
    Ok(keys)
}

pub(crate) fn data(
    py: Python<'_>,
    native: &nixl_store_nsconnector::Connector,
    pid: u32,
    values: &Bound<'_, PyAny>,
    kind: BatchKind,
    mode: nixl_store_nsconnector::CopyMode,
) -> PyResult<nixl_store_nsconnector::BatchResult> {
    // Covers cleanup on every error return from the conversion/submission scope.
    after_hook(pid, data_inner(py, native, pid, values, kind, mode))
}
fn data_inner(
    py: Python<'_>,
    native: &nixl_store_nsconnector::Connector,
    pid: u32,
    values: &Bound<'_, PyAny>,
    kind: BatchKind,
    mode: nixl_store_nsconnector::CopyMode,
) -> PyResult<nixl_store_nsconnector::BatchResult> {
    let length = after_hook(pid, values.len())?;
    let mut roots = vector(length)?;
    for index in 0..length {
        let item = indexed_item_result(py, pid, index, values.get_item(index))?;
        roots.push(ProcessOwned::new(item.unbind()));
    }
    let mut keys = vector(length)?;
    let mut buffers = vector(length)?;
    let mut pinned = vector(length)?;
    for (index, root) in roots.iter().enumerate() {
        let value = root.get()?.bind(py);
        let (item, role) = match kind {
            BatchKind::Get => {
                let item = value
                    .cast::<GetItem>()
                    .map_err(|_| PyTypeError::new_err("get_many requires GetItem values"))?;
                (&item.get().0, BufferRole::Destination)
            }
            BatchKind::Put | BatchKind::Upsert => {
                let item = value
                    .cast::<PutItem>()
                    .map_err(|_| PyTypeError::new_err("write batches require PutItem values"))?;
                (&item.get().0, BufferRole::Source)
            }
            _ => unreachable!("data batches require PUT, UPSERT, or GET"),
        };
        let (key, buffer) = indexed_item_result(py, pid, index, item.parts(py, role))?;
        keys.push(key);
        buffers.push(BatchBuffer {
            address: buffer.address as *mut u8,
            length: buffer.length,
            context: Arc::new(()),
        });
        pinned.push(buffer);
    }
    if matches!(kind, BatchKind::Get) {
        // Disjointness is an unsafe-memory promise of the native API, not Store admission.
        let mut ranges = buffers
            .iter()
            .filter(|v| v.length != 0)
            .map(|v| (v.address as usize, v.address as usize + v.length))
            .collect::<Vec<_>>();
        ranges.sort_unstable();
        if ranges.windows(2).any(|v| v[0].1 > v[1].0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "GET destinations must be disjoint",
            ));
        }
    }
    let keys = keys.iter().map(Vec::as_slice).collect::<Vec<_>>();
    // SAFETY: item roots and direct exports stay alive through native readiness.
    // Callers keep write sources immutable and raw ranges valid. GET destinations
    // are exclusive and disjoint. Rust selects the copy function for the whole batch.
    let handle = unsafe { native.submit_many(kind, &keys, buffers, mode) };
    let result = ProcessOwned::at(pid, crate::wait::wait(py, handle));
    drop(pinned);
    drop(roots);
    process::check(pid)?; // a last exporter/key/item destructor may fork
    result.into_inner()?
}
