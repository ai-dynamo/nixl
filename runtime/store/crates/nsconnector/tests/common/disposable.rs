// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use std::{
    os::unix::process::CommandExt,
    process::Command,
    time::{Duration, Instant},
};
/// Isolate tests that deliberately lose access evidence or could deadlock on a regression.
pub fn run(test: &str, marker: &str) {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(marker, "1")
        .process_group(0)
        .spawn()
        .unwrap();
    let until = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "disposable process failed: {status}");
            return;
        }
        if Instant::now() >= until {
            // SAFETY: the new process group contains only this child and its
            // test peers. Terminate that group, then reap the owned child.
            unsafe {
                libc::kill(-(child.id() as i32), libc::SIGKILL);
            }
            child.wait().unwrap();
            panic!("disposable process deadline: {test}");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}
