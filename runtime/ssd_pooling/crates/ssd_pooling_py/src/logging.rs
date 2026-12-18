// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Where the Rust `tracing` events of the `ssd_pooling` crate go (DEVELOPING.md, "Logging").
//!
//! The crate emits `tracing` events and installs no subscriber. This module enables the `log`
//! feature of `tracing` (see Cargo.toml), so with no tracing subscriber every event becomes a
//! `log` record, and installs ONE global `log::Log` at module init (the `log` crate allows only
//! one). That dispatcher sends each record to
//!
//! - **python**: [`pyo3_log`] (logger `ssd_pooling.<module path>`, e.g. `ssd_pooling.peer.control`), with
//!   `Caching::LoggersAndLevels`: the level of a Python logger is cached, so a record the Python
//!   side would drop never takes the GIL; [`reset_log_levels`] clears the cache; or
//! - **stderr**: one line per record, no GIL, no Python.
//!
//! The Rust-side gate is `log::set_max_level`: records more verbose than the level are dropped
//! by one atomic load in the logging macro. pyo3-log's own filter is left at `Trace`, so this
//! level is the only Rust-side gate (Python logger levels filter further).
//!
//! Logging is OFF by default: `log_level` defaults to `off` (`LevelFilter::Off`), and the
//! process starts with the level `Off`, so nothing is routed (and nothing costs more than one
//! atomic load per macro) until an Agent opts in.
//!
//! Both settings are per Agent (`log_target`, `log_level` in the config) but the logger is
//! process-global: the effective level is the most verbose among the live Agents (`off` is the
//! least verbose; with no live Agent it is `Off`). The effective target is `python` if any live
//! Agent with a level other than `off` chose it, else `stderr` (Agents with `off` do not vote).

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use log::{LevelFilter, Log, Metadata, Record};
use pyo3::prelude::*;
use pyo3_log::{Caching, ResetHandle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    Python = 0,
    Stderr = 1,
}

/// The per-Agent logging settings (`log_target`, `log_level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Settings {
    pub target: Target,
    pub level: LevelFilter,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            target: Target::Python,
            level: LevelFilter::Off,
        }
    }
}

// Index of a level in the live-Agent counters (Error..Trace); `Off` is not counted.
fn level_slot(l: LevelFilter) -> Option<usize> {
    (l != LevelFilter::Off).then(|| l as usize - 1)
}

const LEVELS: [LevelFilter; 5] = [
    LevelFilter::Error,
    LevelFilter::Warn,
    LevelFilter::Info,
    LevelFilter::Debug,
    LevelFilter::Trace,
];

/// Live-Agent counts per target and per level.
struct Registry {
    targets: [usize; 2],
    levels: [usize; 5],
    current: Settings,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    targets: [0; 2],
    levels: [0; 5],
    current: Settings {
        target: Target::Python,
        level: LevelFilter::Off,
    },
});

/// Effective target, read by the dispatcher on every record.
static TARGET: AtomicU8 = AtomicU8::new(Target::Python as u8);

static PYTHON: OnceLock<pyo3_log::Logger> = OnceLock::new();
static RESET: OnceLock<ResetHandle> = OnceLock::new();

impl Registry {
    /// Publish the effective settings; `Off` while no Agent has a level other than `off`.
    fn apply(&mut self) {
        self.current.target = if self.targets[Target::Stderr as usize] > 0
            && self.targets[Target::Python as usize] == 0
        {
            Target::Stderr
        } else {
            Target::Python
        };
        self.current.level = (0..5)
            .rev()
            .find(|&i| self.levels[i] > 0)
            .map_or(LevelFilter::Off, |i| LEVELS[i]);
        TARGET.store(self.current.target as u8, Ordering::Relaxed);
        log::set_max_level(self.current.level);
    }
}

/// One live Agent's contribution; released exactly once, by `close()` or by drop.
pub(crate) struct Registration {
    settings: Settings,
    live: AtomicBool,
}

impl Registration {
    /// Count a new Agent and recompute the process-wide settings.
    pub fn new(settings: Settings) -> Registration {
        let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = level_slot(settings.level) {
            r.targets[settings.target as usize] += 1;
            r.levels[i] += 1;
        }
        r.apply();
        Registration {
            settings,
            live: AtomicBool::new(true),
        }
    }

    /// Remove the Agent from the count (idempotent).
    pub fn release(&self) {
        if !self.live.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = level_slot(self.settings.level) {
            r.targets[self.settings.target as usize] -= 1;
            r.levels[i] -= 1;
        }
        r.apply();
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.release();
    }
}

/// The global logger: delegates by the effective target.
struct Dispatch;

impl Log for Dispatch {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if record.level() > log::max_level() {
            return;
        }
        if TARGET.load(Ordering::Relaxed) == Target::Stderr as u8 {
            // Best effort: a closed stderr must not panic an agent thread.
            let _ = writeln!(
                std::io::stderr().lock(),
                "[ssd_pooling {} {}] {}",
                record.level(),
                record.target(),
                record.args()
            );
        } else if let Some(py) = PYTHON.get() {
            py.log(record);
        }
    }

    fn flush(&self) {}
}

/// Install the dispatcher (module init). A second call, e.g. when the module is initialized
/// again, keeps the first.
pub(crate) fn install(py: Python<'_>) -> PyResult<()> {
    if PYTHON.get().is_some() {
        return Ok(());
    }
    let python = pyo3_log::Logger::new(py, Caching::LoggersAndLevels)?.filter(LevelFilter::Trace);
    let _ = RESET.set(python.reset_handle());
    let _ = PYTHON.set(python);
    if log::set_logger(&Dispatch).is_ok() {
        REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).apply();
    }
    Ok(())
}

/// Forget the cached levels of the Python loggers; call after changing the level of a
/// `ssd_pooling.*` logger (or its handlers' filters) at runtime.
#[pyfunction]
pub(crate) fn reset_log_levels() {
    if let Some(h) = RESET.get() {
        h.reset();
    }
}
