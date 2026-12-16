// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Raw FFI bindings to the NIXL library
//!
//! This crate provides low-level bindings to the NIXL C++ library.
//! It is not meant to be used directly, but rather through the higher-level
//! `nixl` crate.

use libc::uintptr_t;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::ptr::NonNull;
use std::sync::{Arc, RwLock};
use thiserror::Error;

// Include the generated bindings
mod bindings {
    #![allow(non_upper_case_globals)]
    #![allow(non_camel_case_types)]
    #![allow(non_snake_case)]
    #![allow(dead_code)]
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

// Re-export types from the included bindings
use bindings::{
    nixl_capi_create_agent, nixl_capi_create_backend, nixl_capi_create_notif_map,
    nixl_capi_create_opt_args, nixl_capi_create_reg_dlist, nixl_capi_create_xfer_dlist,
    nixl_capi_deregister_mem, nixl_capi_destroy_agent, nixl_capi_destroy_backend,
    nixl_capi_destroy_mem_list, nixl_capi_destroy_notif_map, nixl_capi_destroy_opt_args,
    nixl_capi_destroy_params, nixl_capi_destroy_reg_dlist, nixl_capi_destroy_string_list,
    nixl_capi_destroy_xfer_dlist, nixl_capi_get_available_plugins, nixl_capi_get_backend_params,
    nixl_capi_get_local_md, nixl_capi_get_notifs, nixl_capi_get_plugin_params,
    nixl_capi_get_xfer_status, nixl_capi_invalidate_remote_md, nixl_capi_load_remote_md,
    nixl_capi_mem_list_get, nixl_capi_mem_list_is_empty, nixl_capi_mem_list_size,
    nixl_capi_mem_type_t, nixl_capi_mem_type_to_string, nixl_capi_notif_map_clear,
    nixl_capi_notif_map_get_agent_at, nixl_capi_notif_map_get_notif,
    nixl_capi_notif_map_get_notifs_size, nixl_capi_notif_map_size, nixl_capi_opt_args_add_backend,
    nixl_capi_opt_args_get_custom_param, nixl_capi_opt_args_get_has_notif,
    nixl_capi_opt_args_get_notif_msg, nixl_capi_opt_args_get_skip_desc_merge,
    nixl_capi_opt_args_set_custom_param, nixl_capi_opt_args_set_has_notif,
    nixl_capi_opt_args_set_notif_msg, nixl_capi_opt_args_set_skip_desc_merge,
    nixl_capi_params_create_iterator, nixl_capi_params_destroy_iterator, nixl_capi_params_is_empty,
    nixl_capi_params_iterator_next, nixl_capi_post_xfer_req, nixl_capi_reg_dlist_add_desc,
    nixl_capi_reg_dlist_clear, nixl_capi_register_mem, nixl_capi_string_list_get,
    nixl_capi_string_list_size, nixl_capi_xfer_dlist_add_desc, nixl_capi_xfer_dlist_clear,
    nixl_capi_agent_make_connection,
    nixl_capi_reg_dlist_print, nixl_capi_xfer_dlist_print, nixl_capi_gen_notif, nixl_capi_estimate_xfer_cost,
    nixl_capi_query_mem, nixl_capi_create_query_resp_list, nixl_capi_destroy_query_resp_list,
    nixl_capi_query_resp_list_size, nixl_capi_query_resp_list_has_value,
    nixl_capi_query_resp_list_get_params, nixl_capi_prep_xfer_dlist, nixl_capi_release_xfer_dlist_handle,
    nixl_capi_make_xfer_req, nixl_capi_get_local_partial_md,
    nixl_capi_send_local_partial_md, nixl_capi_query_xfer_backend, nixl_capi_opt_args_set_ip_addr,
    nixl_capi_opt_args_set_port, nixl_capi_get_xfer_telemetry,
    nixl_capi_create_params, nixl_capi_params_add, nixl_capi_is_stub,
    nixl_capi_prep_mem_view_local, nixl_capi_prep_mem_view_remote, nixl_capi_release_mem_view,
    nixl_capi_create_remote_dlist, nixl_capi_destroy_remote_dlist, nixl_capi_remote_dlist_add_desc
};

// Re-export status codes
pub use bindings::{
    nixl_capi_status_t_NIXL_CAPI_ERROR_BACKEND as NIXL_CAPI_ERROR_BACKEND,
    nixl_capi_status_t_NIXL_CAPI_ERROR_INVALID_PARAM as NIXL_CAPI_ERROR_INVALID_PARAM,
    nixl_capi_status_t_NIXL_CAPI_IN_PROG as NIXL_CAPI_IN_PROG,
    nixl_capi_status_t_NIXL_CAPI_SUCCESS as NIXL_CAPI_SUCCESS,
    nixl_capi_status_t_NIXL_CAPI_ERROR_NO_TELEMETRY as NIXL_CAPI_ERROR_NO_TELEMETRY,
    nixl_capi_status_t_NIXL_CAPI_ERROR_NOT_FOUND as NIXL_CAPI_ERROR_NOT_FOUND
};

mod agent;
mod descriptors;
mod notify;
mod utils;
mod xfer;

pub use agent::*;
pub use descriptors::*;
pub use notify::*;
pub use utils::*;
pub use xfer::*;

/// Errors that can occur when using NIXL
#[derive(Error, Debug)]
pub enum NixlError {
    #[error("Invalid parameter provided to NIXL")]
    InvalidParam,
    #[error("Backend error occurred")]
    BackendError,
    #[error("Failed to create CString from input: {0}")]
    StringConversionError(#[from] std::ffi::NulError),
    #[error("Index out of bounds")]
    IndexOutOfBounds,
    #[error("Invalid data pointer")]
    InvalidDataPointer,
    #[error("Failed to create XferRequest")]
    FailedToCreateXferRequest,
    #[error("Failed to create registration descriptor list")]
    RegDescListCreationFailed,
    #[error("Failed to add registration descriptor")]
    RegDescAddFailed,
    #[error("Failed to create XferDlistHandle")]
    FailedToCreateXferDlistHandle,
    #[error("Failed to create backend")]
    FailedToCreateBackend,
    #[error("Telemetry is not enabled or transfer is not complete")]
    NoTelemetry,
    #[error("Not found")]
    NotFound,
}

/// A safe wrapper around NIXL memory list
pub struct MemList {
    inner: NonNull<bindings::nixl_capi_mem_list_s>,
}

impl Drop for MemList {
    fn drop(&mut self) {
        // SAFETY: self.inner is guaranteed to be valid by NonNull
        unsafe {
            nixl_capi_destroy_mem_list(self.inner.as_ptr());
        }
    }
}

#[derive(Debug)]
pub struct RegistrationHandle {
    agent: Option<Arc<RwLock<AgentInner>>>,
    ptr: usize,
    size: usize,
    dev_id: u64,
    mem_type: MemType,
}

impl RegistrationHandle {
    pub fn agent_name(&self) -> Option<String> {
        self.agent
            .as_ref()
            .map(|agent| agent.read().unwrap().name.clone())
    }

    pub fn deregister(&mut self) -> Result<(), NixlError> {
        if self.agent.is_none() {
            return Ok(());
        }
        tracing::trace!(
            ptr = self.ptr,
            size = self.size,
            dev_id = self.dev_id,
            mem_type = ?self.mem_type,
            "Deregistering memory"
        );
        let mut reg_dlist = RegDescList::new(self.mem_type)?;
        reg_dlist.add_desc(self.ptr, self.size, self.dev_id);
        let opt_args = OptArgs::new()?;
        if let Some(agent) = self.agent.take() {
            unsafe {
                nixl_capi_deregister_mem(
                    agent.write().unwrap().handle.as_ptr(),
                    reg_dlist.handle(),
                    opt_args.inner.as_ptr(),
                );
            }
        }
        tracing::trace!("Memory deregistered successfully");
        Ok(())
    }
}

impl Drop for RegistrationHandle {
    fn drop(&mut self) {
        tracing::trace!(
            ptr = self.ptr,
            size = self.size,
            dev_id = self.dev_id,
            mem_type = ?self.mem_type,
            "Dropping registration handle"
        );
        if let Err(e) = self.deregister() {
            tracing::debug!(error = ?e, "Failed to deregister memory");
        }
    }
}

/// A prepared memory view, released on drop
#[derive(Debug)]
pub struct MemView {
    agent: Arc<RwLock<AgentInner>>,
    inner: NonNull<bindings::nixl_capi_mem_view_s>,
}

impl MemView {
    pub(crate) fn new(
        agent: Arc<RwLock<AgentInner>>,
        inner: NonNull<bindings::nixl_capi_mem_view_s>,
    ) -> Self {
        Self { agent, inner }
    }

    /// The underlying `nixlMemViewH`, for passing to device-side transfer code
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.inner.as_ptr().cast()
    }
}

// SAFETY: a view is only released in Drop, and nixlAgent serializes prepMemView
// and releaseMemView under its own lock, so releasing from a different thread
// than prepared it is safe. AgentInner is already Send + Sync.
unsafe impl Send for MemView {}

impl Drop for MemView {
    fn drop(&mut self) {
        tracing::trace!(view = ?self.inner, "Dropping memory view");
        let agent_guard = self.agent.write().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            nixl_capi_release_mem_view(agent_guard.handle.as_ptr(), self.inner.as_ptr())
        };
        if status != NIXL_CAPI_SUCCESS {
            tracing::debug!(status, "Failed to release memory view");
        }
    }
}

/// A NIXL backend that can be used for data transfer
#[derive(Debug)]
pub struct Backend {
    inner: NonNull<bindings::nixl_capi_backend_s>,
}

unsafe impl Send for Backend {}
unsafe impl Sync for Backend {}

/// Transfer telemetry data wrapper
#[derive(Debug)]
pub struct XferTelemetry {
    /// Start time in microseconds since epoch
    pub start_time_us: u64,
    /// Post operation duration in microseconds
    pub post_duration_us: u64,
    /// Transfer duration in microseconds
    pub xfer_duration_us: u64,
    /// Total bytes transferred
    pub total_bytes: u64,
    /// Number of descriptors
    pub desc_count: u64,
}

impl XferTelemetry {
    /// Get the start time as a Duration since Unix epoch
    pub fn start_time(&self) -> std::time::Duration {
        std::time::Duration::from_micros(self.start_time_us)
    }

    /// Get the post operation duration
    pub fn post_duration(&self) -> std::time::Duration {
        std::time::Duration::from_micros(self.post_duration_us)
    }

    /// Get the transfer duration
    pub fn xfer_duration(&self) -> std::time::Duration {
        std::time::Duration::from_micros(self.xfer_duration_us)
    }

    /// Get the total duration (post + transfer)
    pub fn total_duration(&self) -> std::time::Duration {
        std::time::Duration::from_micros(self.post_duration_us + self.xfer_duration_us)
    }

    /// Calculate the transfer rate in bytes per second
    pub fn transfer_rate_bps(&self) -> f64 {
        if self.xfer_duration_us == 0 {
            0.0
        } else {
            (self.total_bytes as f64) / (self.xfer_duration_us as f64 / 1_000_000.0)
        }
    }
}

/// A safe wrapper around NIXL optional arguments
pub struct OptArgs {
    inner: NonNull<bindings::nixl_capi_opt_args_s>,
}

/// Copies out a blob the C API malloc'd, and frees it.
fn take_capi_blob(
    status: bindings::nixl_capi_status_t,
    data: *mut std::ffi::c_void,
    len: usize,
) -> Result<Vec<u8>, NixlError> {
    match status {
        NIXL_CAPI_SUCCESS if data.is_null() => Ok(Vec::new()),
        NIXL_CAPI_SUCCESS => {
            // SAFETY: on success the C API left len bytes at data for us to own
            let bytes = unsafe {
                let vec = std::slice::from_raw_parts(data as *const u8, len).to_vec();
                libc::free(data);
                vec
            };
            Ok(bytes)
        }
        NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
        _ => Err(NixlError::BackendError),
    }
}

impl OptArgs {
    /// Creates a new empty optional arguments struct
    pub fn new() -> Result<Self, NixlError> {
        let mut args = ptr::null_mut();

        let status = unsafe { nixl_capi_create_opt_args(&mut args) };

        match status {
            0 => {
                // SAFETY: If status is 0, args was successfully created and is non-null
                let inner = unsafe { NonNull::new_unchecked(args) };
                Ok(Self { inner })
            }
            -1 => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Add a backend to the optional arguments
    pub fn add_backend(&mut self, backend: &Backend) -> Result<(), NixlError> {
        let status =
            unsafe { nixl_capi_opt_args_add_backend(self.inner.as_ptr(), backend.inner.as_ptr()) };
        match status {
            NIXL_CAPI_SUCCESS => Ok(()),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Set the notification message
    pub fn set_notification_message(&mut self, message: &[u8]) -> Result<(), NixlError> {
        let status = unsafe {
            nixl_capi_opt_args_set_notif_msg(
                self.inner.as_ptr(),
                message.as_ptr() as *const _,
                message.len(),
            )
        };
        match status {
            NIXL_CAPI_SUCCESS => Ok(()),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Get the notification message
    pub fn get_notification_message(&self) -> Result<Vec<u8>, NixlError> {
        let mut data = ptr::null_mut();
        let mut len = 0;
        let status =
            unsafe { nixl_capi_opt_args_get_notif_msg(self.inner.as_ptr(), &mut data, &mut len) };

        take_capi_blob(status, data, len)
    }

    /// Opaque blob forwarded to the backend; its contents are backend-defined.
    pub fn set_custom_param(&mut self, param: &[u8]) -> Result<(), NixlError> {
        let status = unsafe {
            nixl_capi_opt_args_set_custom_param(
                self.inner.as_ptr(),
                param.as_ptr() as *const _,
                param.len(),
            )
        };
        match status {
            NIXL_CAPI_SUCCESS => Ok(()),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    pub fn get_custom_param(&self) -> Result<Vec<u8>, NixlError> {
        let mut data = ptr::null_mut();
        let mut len = 0;
        let status = unsafe {
            nixl_capi_opt_args_get_custom_param(self.inner.as_ptr(), &mut data, &mut len)
        };
        take_capi_blob(status, data, len)
    }

    /// Set whether notification is enabled
    pub fn set_has_notification(&mut self, has_notification: bool) -> Result<(), NixlError> {
        let status =
            unsafe { nixl_capi_opt_args_set_has_notif(self.inner.as_ptr(), has_notification) };
        match status {
            NIXL_CAPI_SUCCESS => Ok(()),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Get whether notification is enabled
    pub fn has_notification(&self) -> Result<bool, NixlError> {
        let mut has_notification = false;
        let status =
            unsafe { nixl_capi_opt_args_get_has_notif(self.inner.as_ptr(), &mut has_notification) };
        match status {
            NIXL_CAPI_SUCCESS => Ok(has_notification),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Set whether to skip descriptor merging
    pub fn set_skip_descriptor_merge(&mut self, skip_merge: bool) -> Result<(), NixlError> {
        let status =
            unsafe { nixl_capi_opt_args_set_skip_desc_merge(self.inner.as_ptr(), skip_merge) };
        match status {
            NIXL_CAPI_SUCCESS => Ok(()),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Get whether descriptor merging is skipped
    pub fn skip_descriptor_merge(&self) -> Result<bool, NixlError> {
        let mut skip_merge = false;
        let status =
            unsafe { nixl_capi_opt_args_get_skip_desc_merge(self.inner.as_ptr(), &mut skip_merge) };
        match status {
            NIXL_CAPI_SUCCESS => Ok(skip_merge),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Set the IP address
    /// used in sendLocalMD, fetchRemoteMD, invalidateLocalMD, sendLocalPartialMD.
    pub fn set_ip_addr(&mut self, ip_addr: &str) -> Result<(), NixlError> {
        let c_str = CString::new(ip_addr).expect("Failed to convert string to CString");
        let status = unsafe { nixl_capi_opt_args_set_ip_addr(self.inner.as_ptr(), c_str.as_ptr()) };
        match status {
            NIXL_CAPI_SUCCESS => Ok(()),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Set the port
    /// used in sendLocalMD, fetchRemoteMD, invalidateLocalMD, sendLocalPartialMD.
    pub fn set_port(&mut self, port: u16) -> Result<(), NixlError> {
        let status = unsafe { nixl_capi_opt_args_set_port(self.inner.as_ptr(), port) };
        match status {
            NIXL_CAPI_SUCCESS => Ok(()),
            NIXL_CAPI_ERROR_INVALID_PARAM => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }
}

impl Drop for OptArgs {
    fn drop(&mut self) {
        tracing::trace!("Dropping optional arguments");
        unsafe {
            nixl_capi_destroy_opt_args(self.inner.as_ptr());
        }
        tracing::trace!("Optional arguments dropped");
    }
}

impl MemList {
    /// Returns true if the memory list is empty
    pub fn is_empty(&self) -> Result<bool, NixlError> {
        let mut is_empty = false;

        // SAFETY: self.inner is guaranteed to be valid by NonNull
        let status = unsafe { nixl_capi_mem_list_is_empty(self.inner.as_ptr(), &mut is_empty) };

        match status {
            0 => Ok(is_empty),
            -1 => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Returns the number of memory types in the list
    pub fn len(&self) -> Result<usize, NixlError> {
        let mut size = 0;

        // SAFETY: self.inner is guaranteed to be valid by NonNull
        let status = unsafe { nixl_capi_mem_list_size(self.inner.as_ptr(), &mut size) };

        match status {
            0 => Ok(size),
            -1 => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Returns the memory type at the given index
    pub fn get(&self, index: usize) -> Result<MemType, NixlError> {
        let mut mem_type = 0;

        // SAFETY: self.inner is guaranteed to be valid by NonNull
        let status = unsafe { nixl_capi_mem_list_get(self.inner.as_ptr(), index, &mut mem_type) };

        match status {
            0 => Ok(MemType::from(mem_type)),
            -1 => Err(NixlError::InvalidParam),
            _ => Err(NixlError::BackendError),
        }
    }

    /// Returns an iterator over the memory types
    pub fn iter(&self) -> MemListIterator<'_> {
        MemListIterator {
            list: self,
            index: 0,
            length: self.len().unwrap_or(0),
        }
    }
}

/// An iterator over memory types in a MemList
pub struct MemListIterator<'a> {
    list: &'a MemList,
    index: usize,
    length: usize,
}

impl Iterator for MemListIterator<'_> {
    type Item = Result<MemType, NixlError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.length {
            None
        } else {
            let result = self.list.get(self.index);
            self.index += 1;
            Some(result)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.length - self.index;
        (remaining, Some(remaining))
    }
}

/// A trait for storage types that can be used with NIXL
pub trait MemoryRegion: std::fmt::Debug + Send + Sync {
    /// Get a raw pointer to the storage
    ///
    /// # Safety
    /// The caller must ensure:
    /// - The pointer is not used after the storage is dropped
    /// - Access patterns respect the storage's thread safety model
    unsafe fn as_ptr(&self) -> *const u8;

    /// Returns the total size of the storage in bytes
    fn size(&self) -> usize;
}

/// A trait for types that can be added to NIXL descriptor lists
pub trait NixlDescriptor: MemoryRegion {
    /// Get the memory type for this descriptor
    fn mem_type(&self) -> MemType;

    /// Get the device ID for this memory region
    fn device_id(&self) -> u64;
}

/// A trait for types that can be registered with NIXL
pub trait NixlRegistration: NixlDescriptor {
    fn register(&mut self, agent: &Agent, opt_args: Option<&OptArgs>) -> Result<(), NixlError>;
}

/// System memory storage implementation using a Vec<u8>
#[derive(Debug)]
pub struct SystemStorage {
    data: Vec<u8>,
    handle: Option<RegistrationHandle>,
}

impl SystemStorage {
    /// Create a new system storage with the given size
    pub fn new(size: usize) -> Result<Self, NixlError> {
        let data = vec![0; size];
        Ok(Self { data, handle: None })
    }

    /// Fill the storage with a specific byte value
    pub fn memset(&mut self, value: u8) {
        self.data.fill(value);
    }

    /// Get a slice of the underlying data
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }
}

impl MemoryRegion for SystemStorage {
    fn size(&self) -> usize {
        self.data.len()
    }

    unsafe fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }
}

impl NixlDescriptor for SystemStorage {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }

    fn device_id(&self) -> u64 {
        0
    }
}

impl NixlRegistration for SystemStorage {
    fn register(&mut self, agent: &Agent, opt_args: Option<&OptArgs>) -> Result<(), NixlError> {
        let handle = agent.register_memory(self, opt_args)?;
        self.handle = Some(handle);
        Ok(())
    }
}

pub fn is_stub() -> bool {
    unsafe { nixl_capi_is_stub() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::time::Duration;

    #[test]
    fn test_capi_status_constants() {
        assert_eq!(NIXL_CAPI_SUCCESS, 0);
        assert_eq!(NIXL_CAPI_IN_PROG, 1);
        assert_eq!(NIXL_CAPI_ERROR_INVALID_PARAM, -1);
        assert_eq!(NIXL_CAPI_ERROR_BACKEND, -2);
        assert_eq!(bindings::nixl_capi_status_t_NIXL_CAPI_ERROR_INVALID_STATE, -3);
        assert_eq!(bindings::nixl_capi_status_t_NIXL_CAPI_ERROR_EXCEPTION, -4);
        assert_eq!(NIXL_CAPI_ERROR_NO_TELEMETRY, -5);
        assert_eq!(NIXL_CAPI_ERROR_NOT_FOUND, -6);
    }

    #[test]
    fn test_nixl_error_display_and_source() {
        let cases: [(NixlError, &str); 11] = [
            (NixlError::InvalidParam, "Invalid parameter provided to NIXL"),
            (NixlError::BackendError, "Backend error occurred"),
            (NixlError::IndexOutOfBounds, "Index out of bounds"),
            (NixlError::InvalidDataPointer, "Invalid data pointer"),
            (NixlError::FailedToCreateXferRequest, "Failed to create XferRequest"),
            (NixlError::RegDescListCreationFailed, "Failed to create registration descriptor list"),
            (NixlError::RegDescAddFailed, "Failed to add registration descriptor"),
            (NixlError::FailedToCreateXferDlistHandle, "Failed to create XferDlistHandle"),
            (NixlError::FailedToCreateBackend, "Failed to create backend"),
            (NixlError::NoTelemetry, "Telemetry is not enabled or transfer is not complete"),
            (NixlError::NotFound, "Not found"),
        ];

        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            assert!(err.source().is_none());
            assert!(!format!("{err:?}").is_empty());
        }

        let nul_err = CString::new("bad\0name").unwrap_err();
        let conv_err: NixlError = nul_err.into();
        assert!(matches!(conv_err, NixlError::StringConversionError(_)));
        assert!(conv_err.to_string().starts_with("Failed to create CString from input: "));
        assert!(conv_err.source().is_some());
    }

    #[test]
    fn test_mem_type_from_capi_and_serde() {
        assert_eq!(
            MemType::from(bindings::nixl_capi_mem_type_t_NIXL_CAPI_MEM_DRAM),
            MemType::Dram
        );
        assert_eq!(
            MemType::from(bindings::nixl_capi_mem_type_t_NIXL_CAPI_MEM_VRAM),
            MemType::Vram
        );
        assert_eq!(
            MemType::from(bindings::nixl_capi_mem_type_t_NIXL_CAPI_MEM_BLOCK),
            MemType::Block
        );
        assert_eq!(
            MemType::from(bindings::nixl_capi_mem_type_t_NIXL_CAPI_MEM_OBJECT),
            MemType::Object
        );
        assert_eq!(
            MemType::from(bindings::nixl_capi_mem_type_t_NIXL_CAPI_MEM_FILE),
            MemType::File
        );
        assert_eq!(
            MemType::from(bindings::nixl_capi_mem_type_t_NIXL_CAPI_MEM_UNKNOWN),
            MemType::Unknown
        );

        let out_of_range: nixl_capi_mem_type_t = 99;
        assert_eq!(MemType::from(out_of_range), MemType::Unknown);

        let all_variants = [
            MemType::Dram,
            MemType::Vram,
            MemType::Block,
            MemType::Object,
            MemType::File,
            MemType::Unknown,
        ];
        for mem_type in all_variants {
            let encoded = bincode::serialize(&mem_type).unwrap();
            let decoded: MemType = bincode::deserialize(&encoded).unwrap();
            assert_eq!(decoded, mem_type);
        }
    }

    #[test]
    fn test_thread_sync_to_capi() {
        assert_eq!(
            bindings::nixl_capi_thread_sync_t::from(ThreadSync::None),
            bindings::nixl_capi_thread_sync_t_NIXL_CAPI_THREAD_SYNC_NONE
        );
        assert_eq!(
            bindings::nixl_capi_thread_sync_t::from(ThreadSync::Strict),
            bindings::nixl_capi_thread_sync_t_NIXL_CAPI_THREAD_SYNC_STRICT
        );
        assert_eq!(
            bindings::nixl_capi_thread_sync_t::from(ThreadSync::Rw),
            bindings::nixl_capi_thread_sync_t_NIXL_CAPI_THREAD_SYNC_RW
        );
        assert_eq!(
            bindings::nixl_capi_thread_sync_t::from(ThreadSync::Default),
            bindings::nixl_capi_thread_sync_t_NIXL_CAPI_THREAD_SYNC_DEFAULT
        );
        assert_eq!(
            bindings::nixl_capi_thread_sync_t::from(ThreadSync::Default),
            bindings::nixl_capi_thread_sync_t::from(ThreadSync::None)
        );
    }

    #[test]
    fn test_agent_config_default_and_custom() {
        assert_eq!(DEFAULT_COMM_PORT, 8888);

        let cfg = AgentConfig::default();
        assert!(cfg.enable_prog_thread);
        assert!(!cfg.enable_listen_thread);
        assert_eq!(cfg.listen_port, DEFAULT_COMM_PORT);
        assert!(matches!(cfg.thread_sync, ThreadSync::None));
        assert_eq!(cfg.num_workers, 1);
        assert_eq!(cfg.pthr_delay_us, 0);
        assert_eq!(cfg.lthr_delay_us, 100_000);
        assert!(!cfg.capture_telemetry);

        let custom = AgentConfig {
            enable_listen_thread: true,
            listen_port: 0,
            thread_sync: ThreadSync::Strict,
            num_workers: 4,
            pthr_delay_us: 50,
            lthr_delay_us: 250,
            capture_telemetry: true,
            ..Default::default()
        };
        let cloned = custom.clone();
        assert!(cloned.enable_prog_thread);
        assert!(cloned.enable_listen_thread);
        assert_eq!(cloned.listen_port, 0);
        assert!(matches!(cloned.thread_sync, ThreadSync::Strict));
        assert_eq!(cloned.num_workers, 4);
        assert_eq!(cloned.pthr_delay_us, 50);
        assert_eq!(cloned.lthr_delay_us, 250);
        assert!(cloned.capture_telemetry);
        assert!(!format!("{cloned:?}").is_empty());
    }

    #[test]
    fn test_xfer_op_status_and_cost_method() {
        assert_eq!(
            XferOp::Read as bindings::nixl_capi_xfer_op_t,
            bindings::nixl_capi_xfer_op_t_NIXL_CAPI_XFER_OP_READ
        );
        assert_eq!(
            XferOp::Write as bindings::nixl_capi_xfer_op_t,
            bindings::nixl_capi_xfer_op_t_NIXL_CAPI_XFER_OP_WRITE
        );
        assert_ne!(XferOp::Read, XferOp::Write);

        assert!(XferStatus::Success.is_success());
        assert!(!XferStatus::InProgress.is_success());
        assert_ne!(XferStatus::Success, XferStatus::InProgress);

        assert_eq!(
            CostMethod::from(bindings::nixl_capi_cost_t_NIXL_CAPI_COST_ANALYTICAL_BACKEND),
            CostMethod::AnalyticalBackend
        );
        assert_eq!(CostMethod::from(1), CostMethod::Unknown);
        assert_eq!(CostMethod::from(u32::MAX), CostMethod::Unknown);
    }

    #[test]
    fn test_xfer_telemetry_durations_and_rate() {
        let telemetry = XferTelemetry {
            start_time_us: 1_700_000_000_000_000,
            post_duration_us: 250,
            xfer_duration_us: 500_000,
            total_bytes: 1_000_000,
            desc_count: 4,
        };

        assert_eq!(
            telemetry.start_time(),
            Duration::from_micros(1_700_000_000_000_000)
        );
        assert_eq!(telemetry.post_duration(), Duration::from_micros(250));
        assert_eq!(telemetry.xfer_duration(), Duration::from_micros(500_000));
        assert_eq!(telemetry.total_duration(), Duration::from_micros(500_250));
        assert!((telemetry.transfer_rate_bps() - 2_000_000.0).abs() < 1e-6);

        let zero_duration = XferTelemetry {
            start_time_us: 0,
            post_duration_us: 10,
            xfer_duration_us: 0,
            total_bytes: 4096,
            desc_count: 1,
        };
        assert!(zero_duration.transfer_rate_bps().abs() < f64::EPSILON);

        let zero_bytes = XferTelemetry {
            start_time_us: 0,
            post_duration_us: 0,
            xfer_duration_us: 100,
            total_bytes: 0,
            desc_count: 0,
        };
        assert!(zero_bytes.transfer_rate_bps().abs() < f64::EPSILON);
    }

    #[test]
    fn test_system_storage_traits_and_operations() {
        fn assert_send<T: Send>() {}
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<Agent>();
        assert_send_sync::<Backend>();
        assert_send_sync::<SystemStorage>();
        assert_send_sync::<XferRequest>();
        assert_send::<MemView>();

        let empty = SystemStorage::new(0).unwrap();
        assert_eq!(empty.size(), 0);
        assert!(empty.as_slice().is_empty());
        assert_eq!(empty.mem_type(), MemType::Dram);
        assert_eq!(empty.device_id(), 0);

        let mut storage = SystemStorage::new(256).unwrap();
        assert_eq!(storage.size(), 256);
        assert_eq!(storage.as_slice().len(), 256);
        assert!(storage.as_slice().iter().all(|&b| b == 0));
        assert_eq!(unsafe { storage.as_ptr() }, storage.as_slice().as_ptr());
        assert_eq!(storage.mem_type(), MemType::Dram);
        assert_eq!(storage.device_id(), 0);

        storage.memset(0x5A);
        assert!(storage.as_slice().iter().all(|&b| b == 0x5A));

        storage.memset(0xA5);
        assert!(storage.as_slice().iter().all(|&b| b == 0xA5));
    }

    #[test]
    fn test_descriptor_structs_and_bincode_roundtrip() {
        let reg = RegDescriptor {
            addr: 0x1000,
            len: 4096,
            dev_id: 2,
            metadata: vec![0x01, 0x00, 0xFF],
        };
        let reg_bytes = bincode::serialize(&reg).unwrap();
        let reg_decoded: RegDescriptor = bincode::deserialize(&reg_bytes).unwrap();
        let reg_clone = reg.clone();
        assert_eq!(reg_decoded, reg);
        assert_eq!(reg_clone, reg);

        let xfer = XferDescriptor {
            addr: 0x2000,
            len: 8192,
            dev_id: 3,
        };
        let xfer_bytes = bincode::serialize(&xfer).unwrap();
        let xfer_decoded: XferDescriptor = bincode::deserialize(&xfer_bytes).unwrap();
        let xfer_clone = xfer.clone();
        assert_eq!(xfer_decoded, xfer);
        assert_eq!(xfer_clone, xfer);

        let remote_named = RemoteDescriptor {
            addr: 0x3000,
            len: 512,
            dev_id: 1,
            remote_agent: Some("peer_agent"),
        };
        assert_eq!(remote_named.remote_agent, Some("peer_agent"));
        assert!(!format!("{remote_named:?}").is_empty());

        let remote_null = RemoteDescriptor {
            addr: 0,
            len: 0,
            dev_id: 0,
            remote_agent: None,
        };
        assert_eq!(remote_null.remote_agent, None);

        assert!(matches!(
            RegDescList::deserialize(&[]),
            Err(NixlError::RegDescListCreationFailed)
        ));
        assert!(matches!(
            RegDescList::deserialize(&[0xFF, 0xFF, 0xFF]),
            Err(NixlError::RegDescListCreationFailed)
        ));
        assert!(matches!(
            XferDescList::deserialize(&[]),
            Err(NixlError::FailedToCreateXferDlistHandle)
        ));
        assert!(matches!(
            XferDescList::deserialize(&[0xFF, 0xFF, 0xFF]),
            Err(NixlError::FailedToCreateXferDlistHandle)
        ));
    }

    #[test]
    fn test_agent_new_rejects_interior_nul_before_ffi() {
        assert!(matches!(
            Agent::new("invalid\0agent"),
            Err(NixlError::StringConversionError(_))
        ));
        assert!(matches!(
            Agent::new_configured("invalid\0agent", &AgentConfig::default()),
            Err(NixlError::StringConversionError(_))
        ));
    }

    #[test]
    fn test_take_capi_blob_handling() {
        assert!(
            take_capi_blob(NIXL_CAPI_SUCCESS, ptr::null_mut(), 0)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            take_capi_blob(NIXL_CAPI_ERROR_INVALID_PARAM, ptr::null_mut(), 0),
            Err(NixlError::InvalidParam)
        ));
        assert!(matches!(
            take_capi_blob(NIXL_CAPI_ERROR_BACKEND, ptr::null_mut(), 0),
            Err(NixlError::BackendError)
        ));
        assert!(matches!(
            take_capi_blob(NIXL_CAPI_ERROR_NOT_FOUND, ptr::null_mut(), 0),
            Err(NixlError::BackendError)
        ));

        let payload = [0x01u8, 0x00, 0x02, 0xFF];
        // SAFETY: libc::malloc allocates payload.len() bytes, we initialize all bytes,
        // and take_capi_blob takes ownership and frees the allocation via libc::free.
        let raw = unsafe { libc::malloc(payload.len()) };
        assert!(!raw.is_null(), "libc::malloc failed");
        unsafe {
            ptr::copy_nonoverlapping(payload.as_ptr(), raw.cast::<u8>(), payload.len());
        }
        let taken = take_capi_blob(NIXL_CAPI_SUCCESS, raw, payload.len()).unwrap();
        assert_eq!(taken, payload);
    }

    #[test]
    fn test_empty_registration_handle_deregister_is_noop() {
        let mut handle = RegistrationHandle {
            agent: None,
            ptr: 0x1000,
            size: 64,
            dev_id: 0,
            mem_type: MemType::Dram,
        };
        assert_eq!(handle.agent_name(), None);
        assert!(handle.deregister().is_ok());
    }

    // `stubs.cpp` resolves `libnixl_capi.so` lazily via `dlopen`: `is_stub()`
    // returns `true` only when `libnixl_capi.so` cannot be loaded (and calling
    // any other native C API function without it calls `std::abort()`).
    #[test]
    fn test_is_stub_ffi_callable() {
        let first = is_stub();
        let second = is_stub();
        assert_eq!(first, second);
    }
}
