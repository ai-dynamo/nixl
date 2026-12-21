// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Reference-counted process-global telemetry lifetime.

use std::sync::atomic::Ordering;
use std::sync::Mutex;

use super::LEVEL;

/// Number of live sessions; held only for the increment/decrement, never across SDK work.
static SESSIONS: Mutex<usize> = Mutex::new(0);

/// Serializes the SDK transitions (start by the first session, stop by the last). `start()` and
/// `stop()` block (exporter setup, flush and shutdown with network timeouts), so they must not
/// run under `SESSIONS`. A session that is created while the SDK is stopping waits here until
/// the stop is done and then starts a fresh SDK; a session created while it is starting waits
/// until it is up, so it never runs without telemetry that the first one enabled.
static TRANSITION: Mutex<()> = Mutex::new(());

/// Held by every Agent: the first session initializes the SDK from the `OTEL_*` environment,
/// the last one flushes and shuts it down. Telemetry is on if `OTEL_SDK_DISABLED` is not
/// "true" and an OTLP endpoint is set (and the crate is built with the `otel` feature).
pub struct Session {
    _private: (),
}

impl Session {
    /// Join (or start) the process-global telemetry.
    pub fn new() -> Session {
        let _transition = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
        let first = {
            let mut sessions = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
            *sessions += 1;
            *sessions == 1
        };
        #[cfg(feature = "otel")]
        if first && super::sdk::wanted() && super::sdk::start() {
            LEVEL.store(super::sdk::parse_detail() as i32, Ordering::Relaxed);
        }
        #[cfg(not(feature = "otel"))]
        let _ = first;
        Session { _private: () }
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _transition = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
        let last = {
            let mut sessions = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
            *sessions -= 1;
            *sessions == 0
        };
        if !last {
            return;
        }
        LEVEL.store(-1, Ordering::Relaxed);
        #[cfg(feature = "otel")]
        super::sdk::stop();
    }
}

/// Export everything recorded so far now (no-op while telemetry is off).
#[cfg(feature = "otel-testing")]
pub(crate) fn force_flush() {
    super::sdk::flush();
}
