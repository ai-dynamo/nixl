// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Remote load bandwidth between two in-process agents over UCX loopback (sanity number).
//! env: SIZE (bytes, default 8 MiB), BATCH (default 64), ROUNDS (default 5), DIRECT (1|0, default
//! 1), SLOTS (default 8), SLOT_MIB (default 64).
//! Run: `UCX_TLS=rc,self,cuda_copy cargo run --release --example remote_load_bw` (see
//! runtime/ssd_pooling/docs/environment.md); the owner's reads come from the directory `ROOT`
//! of `tests/remote_common/mod.rs` (it must support O_DIRECT).

#[path = "../tests/remote_common/mod.rs"]
mod remote_common;

use std::time::Instant;

use remote_common::{id, pair, pattern, NodeCfg, MIB};
use ssd_pooling::task::requester::api::{RemoteLoadItem, RemoteStatus};
use ssd_pooling::telemetry::Context;

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() {
    let (size, batch, rounds) = (env("SIZE", 8 * MIB), env("BATCH", 64), env("ROUNDS", 5));
    let direct = env("DIRECT", 1) != 0;
    let cfg = NodeCfg {
        direct_receive: direct,
        slots: env("SLOTS", 8),
        slot_bytes: (env("SLOT_MIB", 64) * MIB) as u64,
        buf_bytes: batch * size.div_ceil(4096) * 4096,
        disk_bytes: (batch * size * 2 + 64 * MIB) as u64,
        ..Default::default()
    };
    let (r, o) = pair(cfg.clone(), cfg);
    let stride = size.div_ceil(4096) * 4096;
    o.seed(
        (0..batch)
            .map(|i| (format!("b{i}"), i * stride, pattern(size, i)))
            .collect(),
    );
    let base = r.buf.addr();
    let mut best = 0f64;
    for round in 0..rounds {
        let items: Vec<RemoteLoadItem> = (0..batch)
            .map(|i| RemoteLoadItem {
                identity: id(&format!("b{i}")),
                address: base + i * stride,
                length: size as u64,
                candidates: vec!["O".into()],
                ..Default::default()
            })
            .collect();
        let t = Instant::now();
        let res = r.run(move |h| async move { h.loader.load(items, &Context::default()).await });
        let dt = t.elapsed().as_secs_f64();
        assert!(res.iter().all(|x| x.status == RemoteStatus::Success));
        let gbps = (batch * size) as f64 / dt / 1e9;
        best = best.max(gbps);
        println!(
            "round {round}: {:.1} ms, {gbps:.2} GB/s ({} receive)",
            dt * 1e3,
            if direct { "direct" } else { "staged" }
        );
    }
    assert_eq!(r.buf.read(0, 64), pattern(64, 0));
    println!("best {best:.2} GB/s");
}
