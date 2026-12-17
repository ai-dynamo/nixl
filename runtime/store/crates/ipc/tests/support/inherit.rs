// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Re-executes one test as its own child process and passes it owned
//! descriptors, named in an env var. The same test runs as the child when that
//! variable is set, so no separate ignored entry point is needed.

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::process::Command;

/// The descriptors passed by the parent, or None outside the re-executed child.
pub fn child(var: &str) -> Option<Vec<OwnedFd>> {
    std::env::var_os(var).is_some().then(|| take(var))
}
/// A command that runs only `test` from this test binary, as the child.
pub fn rerun(test: &str, var: &str, fds: Vec<OwnedFd>) -> Command {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", test, "--nocapture"]);
    pass(&mut command, var, fds);
    command
}
/// Checks that the child ran exactly one test: a renamed test would otherwise
/// let the child succeed without running anything.
pub fn assert_ran(stdout: &[u8]) {
    let stdout = String::from_utf8_lossy(stdout);
    assert!(
        stdout.contains("test result: ok. 1 passed"),
        "child ran no test: {stdout}"
    );
}

fn pass(command: &mut Command, var: &str, fds: Vec<OwnedFd>) {
    let names = fds
        .iter()
        .map(|fd| fd.as_raw_fd().to_string())
        .collect::<Vec<_>>()
        .join(",");
    command.env(var, names);
    // SAFETY: pre_exec performs only async-signal-safe fcntl calls on owned
    // descriptors; no mapping or role access occurs in the forked child.
    unsafe {
        command.pre_exec(move || {
            for fd in &fds {
                rustix::io::fcntl_setfd(fd, rustix::io::FdFlags::empty())?;
            }
            Ok(())
        });
    }
}

fn take(var: &str) -> Vec<OwnedFd> {
    std::env::var(var)
        .expect("inherited descriptors")
        .split(',')
        .map(|name| {
            // SAFETY: the parent passed these distinct owned descriptors through exec.
            let fd = unsafe { OwnedFd::from_raw_fd(name.parse().unwrap()) };
            rustix::io::fcntl_setfd(&fd, rustix::io::FdFlags::CLOEXEC).unwrap();
            fd
        })
        .collect()
}
