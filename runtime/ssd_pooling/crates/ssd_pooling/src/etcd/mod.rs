// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! ETCD discovery and disk catalog.
mod catalog;
mod client;
pub mod codec;
mod http;
mod kv;

pub use catalog::EtcdDisk;
pub use client::{EtcdClient, EtcdConfig};
pub use http::HttpClient;
