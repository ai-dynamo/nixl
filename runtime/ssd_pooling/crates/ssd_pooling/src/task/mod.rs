// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Operation logic of an agent: local and remote loads, stores and presence checks. See
//! `README.md`.
pub(crate) mod delete;
pub(crate) mod exists;
pub mod exists_local;
pub(crate) mod factory;
pub mod load;
pub mod local_deleter;
pub mod local_storer;
mod lookup;
pub mod requester;
pub mod serve;
pub mod store;
