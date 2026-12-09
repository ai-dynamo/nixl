// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared logging setup for NIXL Store processes.

#![forbid(unsafe_code)]

use tracing::{debug, error};
use tracing_subscriber::EnvFilter;

/// Installs the process-wide tracing subscriber.
///
/// Libraries embedded in another process should not call this function; the
/// application is responsible for installing its global subscriber.
pub fn init_tracing(service: &'static str) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::fmt().with_env_filter(filter).init();
    debug!(service, "tracing initialized");
}

/// Makes every panic in the process fatal: reports it, then aborts.
///
/// A panic means a broken invariant, and NIXL Store processes cannot roll
/// back a half-done state change, so continuing would serve from corrupt
/// state. Without this hook an async runtime catches a panic in the task
/// that raised it and keeps the process running, leaving that task's work
/// unanswered.
///
/// The report goes through the previously installed hook (by default the
/// message, location, and a backtrace when `RUST_BACKTRACE` is set) and as a
/// `tracing` error. Only binaries call this: libraries and their tests keep
/// ordinary unwinding panics.
pub fn abort_on_panic(service: &'static str) {
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report(info);
        error!(service, panic = %info, "aborting after a panic");
        std::process::abort();
    }));
}
