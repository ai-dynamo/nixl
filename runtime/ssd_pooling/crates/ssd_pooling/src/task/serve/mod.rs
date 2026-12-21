// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Owner side of remote loads / stores: the servers, the local store sink they write to and
//! the staging layout planning.
mod common;
pub mod load;
pub(crate) mod numa;
pub mod sink;
pub mod store;
