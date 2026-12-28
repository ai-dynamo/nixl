// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NSConnector-NSClient IPC: sealed shared memory, shared completion records,
//! the attachment handshake, liveness locks and session messages.
//!
//! The memfd rules are specified in `docs/ipc-shared-memory.md`, the records
//! in `docs/ipc-shared-completion.md`, the handshake in
//! `docs/ipc-attach-handshake.md` and the session messages in
//! `docs/ipc-session.md`.
//!
//! Internal invariants are Anodized specs (`#[spec]`), checked at run time
//! only when built with `--cfg anodized_panic --cfg anodized_print`. The
//! workspace `.cargo/config.toml` sets both; any other build of this crate,
//! such as a connector's Python extension, must set them itself. A violated
//! spec is a bug in this crate, never bad peer input, which is always a
//! typed error.

mod memfd;

pub use memfd::{MemfdError, PageSize, REQUIRED_SEALS, SealedMemfd, SharedMapping};

#[cfg(target_os = "linux")]
pub mod attach;
#[cfg(target_os = "linux")]
pub mod completion;
#[cfg(target_os = "linux")]
mod frame;
#[cfg(target_os = "linux")]
pub mod liveness;
#[cfg(target_os = "linux")]
pub mod session;
