// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! SSD Pooling: tiered object store over NIXL (POSIX + UCX).
//!
//! Each module has a `README.md` next to its sources. The main entry point is
//! [`agent::SsdPoolingAgent`]; its configuration and shared types live in [`types`], and
//! errors in [`error`].

pub mod agent;
pub mod directory;
pub mod error;
pub mod etcd;
pub mod events;
pub mod g3;
pub mod nixl_rt;
pub mod peer;
pub mod placement;
pub mod staging;
pub mod task;
pub mod tcpstore;
pub mod telemetry;
pub mod tracked_g3;
pub mod transport;
pub mod types;

pub use error::{Error, ErrorKind, Result};
