// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Closing an agent that registered memory releases its file descriptors and threads
//! (UCX contexts, workers and progress threads included). Linux only (`/proc`).
#![cfg(target_os = "linux")]

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{AgentConfig, BufferDescriptor};

fn count(dir: &str) -> usize {
    std::fs::read_dir(dir).map(|d| d.count()).unwrap_or(0)
}

fn cycle(buf: &mut [u8], register: bool) {
    let a = SsdPoolingAgent::new(AgentConfig {
        name: "leak".into(),
        ..Default::default()
    })
    .unwrap();
    if register {
        let region = BufferDescriptor {
            address: buf.as_mut_ptr() as u64,
            length: 4096,
            ..Default::default()
        };
        a.register_memory(&[region]).unwrap();
    }
    a.close("CLEAN").unwrap();
}

#[test]
fn close_after_register_memory_does_not_leak_fds_or_threads() {
    let mut buf = vec![0u8; 8192];
    // Warm-up: process-wide lazily created state is not a leak.
    for _ in 0..2 {
        cycle(&mut buf, true);
    }
    let fds = count("/proc/self/fd");
    let threads = count("/proc/self/task");
    for _ in 0..6 {
        cycle(&mut buf, true);
    }
    let (fds2, threads2) = (count("/proc/self/fd"), count("/proc/self/task"));
    assert!(fds2 <= fds + 4, "fd leak: {fds} -> {fds2}");
    assert!(
        threads2 <= threads + 1,
        "thread leak: {threads} -> {threads2}"
    );
}
