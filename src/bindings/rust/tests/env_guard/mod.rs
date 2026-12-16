// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! RAII guard for serializing and restoring environment variables in tests.

#![allow(dead_code)]

use std::cell::RefCell;
use std::env;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Process-global lock coordinating environment variable access in tests.
///
/// Tests that mutate process-global environment variables acquire the write lock
/// via [`EnvGuard::new`]; tests that only read environment variables (including
/// C++ `getenv()` inside `Agent::new`) acquire a shared read lock via
/// [`EnvGuard::read_lock`], so non-mutating tests run concurrently while never
/// racing against `setenv`/`unsetenv`.
static ENV_LOCK: RwLock<()> = RwLock::new(());

/// Shared guard held by non-mutating tests while creating NIXL agents or
/// reading environment variables.
pub struct EnvReadGuard {
    _lock: RwLockReadGuard<'static, ()>,
}

/// RAII guard for tests that mutate process-global environment variables.
///
/// On construction it acquires an exclusive write lock (serializing all
/// `EnvGuard` users against each other and against `EnvReadGuard` readers)
/// and snapshots the current values of the requested variables. `set`/`remove`
/// also snapshot a key on first mutation, so any variable they touch is restored
/// even if it was not passed to `new`. On drop it restores each recorded variable
/// to its previous value, or removes it if it was unset. Restoration runs on drop,
/// so it is panic-safe: a failing assertion still leaves the environment clean for
/// subsequent tests.
pub struct EnvGuard {
    _lock: RwLockWriteGuard<'static, ()>,
    saved: RefCell<Vec<(String, Option<String>)>>,
}

impl EnvGuard {
    /// Acquires a shared read lock so non-mutating tests run concurrently with
    /// each other without racing against an active [`EnvGuard`] mutator.
    pub fn read_lock() -> EnvReadGuard {
        let lock = ENV_LOCK
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        EnvReadGuard { _lock: lock }
    }

    /// Acquires the exclusive env write lock and snapshots the given variables.
    pub fn new<I, S>(vars: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let lock = ENV_LOCK
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let saved: Vec<(String, Option<String>)> = vars
            .into_iter()
            .map(|var| {
                let key = var.into();
                let prev = env::var(&key).ok();
                (key, prev)
            })
            .collect();
        Self {
            _lock: lock,
            saved: RefCell::new(saved),
        }
    }

    /// Sets a variable for the lifetime of the guard.
    pub fn set(&self, key: &str, value: &str) {
        self.snapshot(key);
        env::set_var(key, value);
    }

    /// Removes a variable for the lifetime of the guard.
    pub fn remove(&self, key: &str) {
        self.snapshot(key);
        env::remove_var(key);
    }

    /// Records `key`'s current value once, so Drop can restore it even when the
    /// key was not passed to `new`.
    fn snapshot(&self, key: &str) {
        let mut saved = self.saved.borrow_mut();
        if !saved.iter().any(|(k, _)| k == key) {
            saved.push((key.to_string(), env::var(key).ok()));
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, prev) in self.saved.get_mut() {
            match prev {
                Some(value) => env::set_var(key, value),
                None => env::remove_var(key),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{EnvGuard, ENV_LOCK};
    use std::env;

    fn set_var_locked(key: &str, value: &str) {
        let _lock = ENV_LOCK
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        env::set_var(key, value);
    }

    fn remove_var_locked(key: &str) {
        let _lock = ENV_LOCK
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        env::remove_var(key);
    }

    // Each test uses a unique throwaway key and mutates the environment only
    // while holding ENV_LOCK so it cannot race with parallel tests.

    // A key not listed in new() is still snapshotted on first mutation, so an
    // originally-unset key is removed again on drop (the leak the guard prevents).
    #[test]
    fn set_restores_unsnapshotted_key_to_unset() {
        let key = "NIXL_ENVGUARD_SELFTEST_UNSNAPSHOTTED";
        remove_var_locked(key);
        {
            let guard = EnvGuard::new(Vec::<String>::new());
            guard.set(key, "value");
            assert_eq!(env::var(key).as_deref(), Ok("value"));
        }
        {
            let _read = EnvGuard::read_lock();
            assert!(env::var(key).is_err(), "key must be unset after drop");
        }
    }

    // A pre-existing value is restored after the guard mutates it.
    #[test]
    fn set_restores_preexisting_value() {
        let key = "NIXL_ENVGUARD_SELFTEST_PREEXISTING";
        set_var_locked(key, "original");
        {
            let guard = EnvGuard::new([key]);
            guard.set(key, "changed");
            assert_eq!(env::var(key).as_deref(), Ok("changed"));
        }
        {
            let _read = EnvGuard::read_lock();
            assert_eq!(env::var(key).as_deref(), Ok("original"));
        }
        remove_var_locked(key);
    }

    // remove() inside the guard is undone on drop.
    #[test]
    fn remove_restores_value_on_drop() {
        let key = "NIXL_ENVGUARD_SELFTEST_REMOVE";
        set_var_locked(key, "original");
        {
            let guard = EnvGuard::new([key]);
            guard.remove(key);
            assert!(env::var(key).is_err());
        }
        {
            let _read = EnvGuard::read_lock();
            assert_eq!(env::var(key).as_deref(), Ok("original"));
        }
        remove_var_locked(key);
    }

    // read_lock() acquires and releases the shared env lock cleanly.
    #[test]
    fn read_lock_allows_reading_env() {
        let _read = EnvGuard::read_lock();
        let _ = env::var("PATH");
    }
}
