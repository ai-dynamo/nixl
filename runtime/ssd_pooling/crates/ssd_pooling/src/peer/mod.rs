// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Peer control channel: directory, wire codec, protocol value types, requests and serving. See
//! `README.md`.
pub mod control;
pub mod dispatcher;
pub mod pool;
pub mod protocol;
pub mod rpc_client;
// test support: the codec is used by the control-channel integration tests.
#[doc(hidden)]
pub mod wire;
