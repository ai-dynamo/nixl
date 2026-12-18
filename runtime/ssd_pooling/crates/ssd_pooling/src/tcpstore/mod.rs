// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! TCPStore metadata provider.
mod client;
mod transport;

pub use client::{TcpStoreClient, TcpStoreDisk};
pub use transport::{CasRequest, Transport, TransportError};
