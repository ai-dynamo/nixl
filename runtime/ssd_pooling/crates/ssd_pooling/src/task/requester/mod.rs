// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Requester side of remote loads and stores: the traits the local task layer uses and their
//! implementations over the peer RPC channel and the UCX transfer layer.
pub mod api;
pub mod loader;
pub mod storer;
