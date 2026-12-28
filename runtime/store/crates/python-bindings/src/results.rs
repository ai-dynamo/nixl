// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use nixl_store_nsconnector::{ItemResult, LocalFailure};
use nixl_store_types::{api::Status as Shared, internal::CompletionMetadata};
use pyo3::{exceptions::PyRuntimeError, prelude::*};

#[pyclass(
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "nixl_store._native"
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Status {
    Completed,
    MissingKey,
    PutReject,
    InsufficientCapacity,
    ValueTooLarge,
    NoCopyFnRegistered,
    BufferTooSmall,
    UnsupportedDevice,
    StalePlacementFallback,
    UnexpectedCopySpec,
    NotReady,
    TransferFailed,
    MutationContention,
    CopyFailed,
    NotStarted,
    CommitRejected,
    Cancelled,
    StalePlacement,
    PeerMetadataUnavailable,
    Busy,
    BackendFailure,
    SessionExpired,
    InvalidKey,
    NamespaceMismatch,
    Unsupported,
    OutcomeUnknown,
    InvalidInput,
    DuplicateKey,
    Reentry,
    CallbackTimeout,
    InvalidValueSize,
    InvalidGrant,
    Closed,
    PostFork,
    Reentrant,
    ProtocolFault,
    Deadline,
    WorkerFailed,
}
impl TryFrom<Shared> for Status {
    type Error = PyErr;
    fn try_from(value: Shared) -> PyResult<Self> {
        Ok(match value {
            Shared::Completed => Self::Completed,
            Shared::MissingKey => Self::MissingKey,
            Shared::PutReject => Self::PutReject,
            Shared::InsufficientCapacity => Self::InsufficientCapacity,
            Shared::ValueTooLarge => Self::ValueTooLarge,
            Shared::NoCopyFnRegistered => Self::NoCopyFnRegistered,
            Shared::BufferTooSmall => Self::BufferTooSmall,
            Shared::UnsupportedDevice => Self::UnsupportedDevice,
            Shared::StalePlacementFallback => Self::StalePlacementFallback,
            Shared::UnexpectedCopySpec => Self::UnexpectedCopySpec,
            Shared::NotReady => Self::NotReady,
            Shared::TransferFailed => Self::TransferFailed,
            Shared::MutationContention => Self::MutationContention,
            Shared::CopyFailed => Self::CopyFailed,
            Shared::NotStarted => Self::NotStarted,
            Shared::CommitRejected => Self::CommitRejected,
            Shared::Cancelled => Self::Cancelled,
            Shared::StalePlacement => Self::StalePlacement,
            Shared::PeerMetadataUnavailable => Self::PeerMetadataUnavailable,
            Shared::Busy => Self::Busy,
            Shared::BackendFailure => Self::BackendFailure,
            Shared::SessionExpired => Self::SessionExpired,
            Shared::InvalidKey => Self::InvalidKey,
            Shared::NamespaceMismatch => Self::NamespaceMismatch,
            Shared::Unsupported => Self::Unsupported,
            Shared::OutcomeUnknown => Self::OutcomeUnknown,
            _ => return Err(PyRuntimeError::new_err("unmapped native Store status")),
        })
    }
}
impl From<LocalFailure> for Status {
    fn from(value: LocalFailure) -> Self {
        match value {
            LocalFailure::InvalidInput => Self::InvalidInput,
            LocalFailure::DuplicateKey => Self::DuplicateKey,
            LocalFailure::Reentry => Self::Reentry,
            LocalFailure::CallbackTimeout => Self::CallbackTimeout,
            LocalFailure::InvalidValueSize => Self::InvalidValueSize,
            LocalFailure::InvalidGrant => Self::InvalidGrant,
            LocalFailure::BufferTooSmall => Self::BufferTooSmall,
            LocalFailure::Busy => Self::Busy,
            LocalFailure::Closed => Self::Closed,
            LocalFailure::PostFork => Self::PostFork,
            LocalFailure::Reentrant => Self::Reentrant,
            LocalFailure::OutcomeUnknown => Self::OutcomeUnknown,
            LocalFailure::ProtocolFault => Self::ProtocolFault,
            LocalFailure::Deadline => Self::Deadline,
            LocalFailure::WorkerFailed => Self::WorkerFailed,
        }
    }
}
#[pyclass(frozen, module = "nixl_store._native")]
#[derive(Clone)]
pub struct PlacementDescriptor {
    inner: nixl_store_types::api::PlacementDescriptor,
}
#[pymethods]
impl PlacementDescriptor {
    #[getter]
    fn length(&self) -> u64 {
        self.inner.length()
    }
    #[getter]
    fn segment_id(&self) -> u64 {
        self.inner.segment_id().get()
    }
}
#[pyclass(frozen, get_all, module = "nixl_store._native")]
pub struct PutResult {
    pub status: Status,
    pub placement_descriptor: Option<PlacementDescriptor>,
}
pub(crate) fn outcome(value: ItemResult) -> PyResult<(Status, Option<CompletionMetadata>)> {
    match value.into_result() {
        Ok(value) => Ok((Shared::from(value.status).try_into()?, Some(value.metadata))),
        Err(error) => Ok((error.into(), None)),
    }
}
pub(crate) fn put(value: ItemResult) -> PyResult<PutResult> {
    let (status, metadata) = outcome(value)?;
    let placement_descriptor = match metadata {
        Some(CompletionMetadata::Placement(inner)) => Some(PlacementDescriptor { inner }),
        _ => None,
    };
    Ok(PutResult {
        status,
        placement_descriptor,
    })
}

#[pyclass(
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "nixl_store._native"
)]
#[derive(Clone, Copy, PartialEq)]
pub enum DestinationState {
    Untouched,
    MayBePartial,
    Complete,
}
#[pyclass(frozen, get_all, module = "nixl_store._native")]
pub struct GetResult {
    pub status: Status,
    pub destination_state: DestinationState,
    pub bytes_copied: Option<u64>,
}
#[pymethods]
impl GetResult {
    #[getter]
    fn value(&self) -> Option<Py<PyAny>> {
        None
    }
    #[getter]
    fn corrected_placement_descriptor(&self) -> Option<Py<PyAny>> {
        None
    }
}
pub(crate) fn get(value: ItemResult) -> PyResult<GetResult> {
    use nixl_store_nsconnector::GetDisposition;
    let (destination_state, bytes_copied) =
        match value.get_disposition().unwrap_or(GetDisposition::Unchanged) {
            GetDisposition::Unchanged => (DestinationState::Untouched, None),
            GetDisposition::Copied(n) => (DestinationState::Complete, Some(n)),
            GetDisposition::MayBeModified => (DestinationState::MayBePartial, None),
        };
    Ok(GetResult {
        status: outcome(value)?.0,
        destination_state,
        bytes_copied,
    })
}

pyo3::create_exception!(_native, StoreError, pyo3::exceptions::PyException);
pub(crate) fn store_error(py: Python<'_>, status: Status) -> PyResult<PyErr> {
    let error = StoreError::new_err(format!("native Store failure: {status:?}"));
    error.value(py).setattr("status", status)?;
    Ok(error)
}
pub(crate) fn size(py: Python<'_>, value: ItemResult) -> PyResult<u64> {
    let (status, metadata) = outcome(value)?;
    if status != Status::Completed {
        return Err(store_error(py, status)?);
    }
    match metadata {
        Some(CompletionMetadata::Length(value)) => Ok(value),
        _ => Err(PyRuntimeError::new_err(
            "native size_query returned no length",
        )),
    }
}

pub(crate) fn status(py: Python<'_>, value: ItemResult) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, outcome(value)?.0)?.into_any())
}
pub(crate) fn batch(
    py: Python<'_>,
    value: nixl_store_nsconnector::BatchResult,
) -> PyResult<Vec<ItemResult>> {
    match value {
        Ok(values) => Ok(values),
        Err(error) => Err(store_error(py, error.into())?),
    }
}
pub(crate) fn statuses(
    py: Python<'_>,
    value: nixl_store_nsconnector::BatchResult,
) -> PyResult<Py<PyAny>> {
    let values = batch(py, value)?
        .into_iter()
        .map(|value| outcome(value).map(|v| v.0))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(pyo3::types::PyList::new(py, values)?.unbind().into_any())
}
#[pyclass(frozen, get_all, module = "nixl_store._native")]
pub struct SizeResult {
    pub status: Status,
    pub size: Option<u64>,
}
pub(crate) fn sizes(
    py: Python<'_>,
    value: nixl_store_nsconnector::BatchResult,
) -> PyResult<Py<PyAny>> {
    let values = batch(py, value)?
        .into_iter()
        .map(|value| {
            let (status, metadata) = outcome(value)?;
            let size = if status == Status::Completed {
                match metadata {
                    Some(CompletionMetadata::Length(value)) => Some(value),
                    _ => {
                        return Err(PyRuntimeError::new_err(
                            "native size_query returned no length",
                        ));
                    }
                }
            } else {
                None
            };
            Ok(SizeResult { status, size })
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(pyo3::types::PyList::new(py, values)?.unbind().into_any())
}

pub(crate) fn puts(
    py: Python<'_>,
    value: nixl_store_nsconnector::BatchResult,
) -> PyResult<Py<PyAny>> {
    let values = batch(py, value)?
        .into_iter()
        .map(put)
        .collect::<PyResult<Vec<_>>>()?;
    Ok(pyo3::types::PyList::new(py, values)?.unbind().into_any())
}
pub(crate) fn gets(
    py: Python<'_>,
    value: nixl_store_nsconnector::BatchResult,
) -> PyResult<Py<PyAny>> {
    let values = batch(py, value)?
        .into_iter()
        .map(get)
        .collect::<PyResult<Vec<_>>>()?;
    Ok(pyo3::types::PyList::new(py, values)?.unbind().into_any())
}
