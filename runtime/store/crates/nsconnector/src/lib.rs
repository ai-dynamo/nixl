// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Application-side GENERAL operations over the shared IPC session.
//! Each attachment progresses on its own coordinator and copy worker.
//! Result observation never drives IPC. Region backings are fixed per attachment.
#![cfg(target_os = "linux")]
// External and internal process tests share a helper that imports this library
// by name. This alias lets that import work inside the library's own tests.
#[cfg(test)]
extern crate self as nixl_store_nsconnector;
mod batch;
mod buffer;
mod config;
mod copy;
mod operation;
mod result;
mod session;
mod transport;
pub use batch::{BatchBuffer, BatchKind, BatchResult};
pub use config::Options;
pub use copy::{CopyDestination, CopyFunction, CopyMode, CopySource};
pub use nixl_store_types::api::{IdentifierLimits, MemoryType, Namespace};
pub use nixl_store_types::internal::{
    CommitDetail, CompletionMetadata, CompletionResult, CompletionStatus, CopyDetail, CopyError,
    RefusalDetail,
};
pub use operation::{GetDisposition, GetResult, ItemResult, LocalFailure};
pub use result::OperationHandle;
pub use session::Connector;
pub use transport::ConnectError;
