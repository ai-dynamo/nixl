// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! LocalG3 store/load throughput (O_DIRECT, 1 MiB objects, batches of BATCH).
//! env: N (objects, default 2048), BATCH (default 64), SIZE (bytes, default 1 MiB), POLL_US (0),
//! SSD_POOLING_BENCH_DIR (directory of the device file, must support O_DIRECT; default: the
//! system temporary directory).

use std::time::{Duration, Instant};

use ssd_pooling::g3::types::{CloseMode, DeviceConfig, Key, LocalG3Config};
use ssd_pooling::g3::{LocalG3, LocalStorage, Transfer};
use ssd_pooling::nixl_rt::{AgentThread, AgentThreadConfig};

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() {
    let (n, batch, size) = (env("N", 2048), env("BATCH", 64), env("SIZE", 1 << 20));
    let poll = Duration::from_micros(env("POLL_US", 0) as u64);
    let dir = std::env::var("SSD_POOLING_BENCH_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("ssd_pooling-g3-bench");
    std::fs::create_dir_all(&dir).unwrap();
    let path = format!("{}/bench.bin", dir.display());
    let _ = std::fs::remove_file(&path);
    let thread = AgentThread::start(AgentThreadConfig::default()).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    thread
        .submit(move |rt| {
            let rt2 = rt.clone();
            rt.spawn_local(async move {
                let g3 = LocalG3::new(
                    rt2,
                    LocalG3Config {
                        polling_interval: poll,
                        ..Default::default()
                    },
                );
                let cfg = DeviceConfig {
                    device_id: 1,
                    path,
                    allow_creation: true,
                    capacity_bytes: (n * size) as u64 * 2 + (64 << 20),
                    unit_bytes: 1 << 20,
                    min_object_bytes: 1,
                    max_key_bytes: 64,
                    direct_io: true,
                };
                let t0 = Instant::now();
                assert_eq!(
                    g3.init(vec![cfg]).await,
                    ssd_pooling::g3::types::InitStatus::Success
                );
                println!("init: {:?}", t0.elapsed());
                let mut mem = vec![0u8; batch * size + 4096];
                let base = (mem.as_mut_ptr() as usize + 4095) & !4095;
                let reg = g3.register_memory(base, (batch * size) as u64);
                let mk = |b: usize| -> Vec<Transfer> {
                    (0..batch)
                        .map(|i| Transfer {
                            identity: Key::new("", format!("key-{:08}", b * batch + i)),
                            device_id: 1,
                            registration: reg.token,
                            address: base + i * size,
                            logical_bytes: size as u64,
                            ..Default::default()
                        })
                        .collect()
                };
                for (name, store) in [("store", true), ("load", false)] {
                    let t = Instant::now();
                    for b in 0..n / batch {
                        let r = if store {
                            g3.store(mk(b)).await
                        } else {
                            g3.load(mk(b)).await
                        };
                        assert!(r
                            .items
                            .iter()
                            .all(|s| *s == ssd_pooling::g3::types::Status::Success));
                    }
                    let s = t.elapsed().as_secs_f64();
                    println!(
                        "{name}: {:.2} GB/s, {:.0} us per object",
                        (n * size) as f64 / s / 1e9,
                        s * 1e6 / n as f64
                    );
                }
                let t = Instant::now();
                g3.close(CloseMode::Clean).await;
                println!("close(CLEAN, {n} records): {:?}", t.elapsed());
                tx.send(()).unwrap();
            });
        })
        .unwrap();
    rx.recv().unwrap();
    thread.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}
