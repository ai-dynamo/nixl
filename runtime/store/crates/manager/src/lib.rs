// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Manager TCP transport and the Global-storage business adapter.

#![forbid(unsafe_code)]

// These modules include deferred Local-storage and resiliency entry points.
#[allow(dead_code)]
mod catalog;
#[allow(dead_code)]
mod clear_handler;
#[allow(dead_code)]
mod outbound;
#[allow(dead_code)]
mod placement;
#[allow(dead_code)]
mod service;
#[allow(dead_code)]
mod slot_table;

pub mod business;
pub mod rpc;
