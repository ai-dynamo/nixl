// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Pure placement, key and bookkeeping helpers (no I/O).
pub(crate) mod key_span;
pub mod keys;
pub(crate) mod location_hints;
pub mod node_selector;
pub mod owner_window;
pub mod store_placement;
pub mod store_reclaimer;
