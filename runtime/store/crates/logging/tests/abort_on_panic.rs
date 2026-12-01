// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The panic hook of NIXL Store binaries, checked in a child process.

use std::os::unix::process::ExitStatusExt;
use std::process::{Command, Stdio};

/// Set in the child process, which installs the hook and panics.
const CHILD: &str = "NIXL_STORE_LOGGING_ABORT_CHILD";
/// The signal `std::process::abort` raises.
const SIGABRT: i32 = 6;

#[test]
fn a_panic_in_any_thread_aborts_the_process() {
    if std::env::var_os(CHILD).is_some() {
        nixl_store_logging::abort_on_panic("test");
        // Without the hook only the panicking thread would end.
        let _ = std::thread::spawn(|| panic!("a deliberate panic")).join();
        return;
    }
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["a_panic_in_any_thread_aborts_the_process", "--exact"])
        .env(CHILD, "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert_eq!(status.signal(), Some(SIGABRT), "{status:?}");
}
