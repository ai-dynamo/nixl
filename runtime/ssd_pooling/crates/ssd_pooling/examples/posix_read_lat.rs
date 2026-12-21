// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! POSIX O_DIRECT read latency / bandwidth through `NixlAsyncAgent::transfer` (tasks run on the
//! agent thread).
//!
//! env: READ_N (sequential reads per size, default 2000), DEEP_TOTAL (1 MiB reads
//! for the deep-queue test, default 4096), DEPTH (default 64), POLL_US (disk poll
//! interval, default 0), SPIN_TAIL_US, IDLE_POLL_US, PROG_THREAD=1,
//! SSD_POOLING_BENCH_DIR (directory of the test file, must support O_DIRECT; default: the system
//! temporary directory).

mod common;

use std::rc::Rc;
use std::time::{Duration, Instant};

use common::{report, AlignedBuf, FileRegion};
use nixl_sys::{Agent, AgentConfig, MemType, ThreadSync, XferDescList, XferOp};
use ssd_pooling::nixl_rt::{
    AgentRuntime, AgentThread, AgentThreadConfig, NixlAsyncAgent, NixlAsyncAgentConfig,
};

const FILE_SIZE: usize = 64 << 20;
const MIB: usize = 1 << 20;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

struct Ctx {
    ep: NixlAsyncAgent,
    name: String,
    fd: i32,
    buf: AlignedBuf,
}

impl Ctx {
    fn lists(
        &self,
        slot_off: usize,
        file_off: usize,
        len: usize,
    ) -> (XferDescList<'_>, XferDescList<'_>) {
        let mut l = XferDescList::new(MemType::Dram).unwrap();
        l.add_desc(self.buf.addr() + slot_off, len, 0);
        let mut r = XferDescList::new(MemType::File).unwrap();
        r.add_desc(file_off, len, self.fd as u64);
        (l, r)
    }

    async fn read(&self, slot_off: usize, file_off: usize, len: usize) {
        let (l, r) = self.lists(slot_off, file_off, len);
        self.ep
            .transfer(
                XferOp::Read,
                &l,
                &r,
                &self.name,
                ssd_pooling::nixl_rt::Keepalive::new(()),
            )
            .await
            .expect("transfer");
    }

    async fn seq(&self, len: usize, n: usize) -> (Vec<Duration>, Vec<Duration>) {
        let (mut lat, mut create) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let off = (i * len) % (FILE_SIZE - len + 1) / 4096 * 4096;
            // create_xfer_req alone (request dropped unposted), then the full transfer.
            let (l, r) = self.lists(0, off, len);
            let t0 = Instant::now();
            let req = self
                .ep
                .agent()
                .create_xfer_req(XferOp::Read, &l, &r, &self.name, None);
            create.push(t0.elapsed());
            drop(req.expect("create_xfer_req"));
            let t1 = Instant::now();
            self.read(0, off, len).await;
            lat.push(t1.elapsed());
        }
        (lat, create)
    }

    async fn deep(self: &Rc<Self>, rt: &AgentRuntime, depth: usize, total: usize) -> f64 {
        let t0 = Instant::now();
        let next = Rc::new(std::cell::Cell::new(0usize));
        let mut tasks = Vec::new();
        for slot in 0..depth {
            let (c, next) = (self.clone(), next.clone());
            tasks.push(rt.spawn_local(async move {
                loop {
                    let i = next.get();
                    next.set(i + 1);
                    if i >= total {
                        break;
                    }
                    let off = (i * 7919 % (FILE_SIZE / MIB)) * MIB;
                    c.read(slot * MIB, off, MIB).await;
                }
            }));
        }
        for t in tasks {
            t.await.unwrap();
        }
        (total * MIB) as f64 / t0.elapsed().as_secs_f64() / 1e9
    }
}

async fn bench(c: Rc<Ctx>, rt: AgentRuntime, n: usize, depth: usize, total: usize) {
    let (mut l, mut cr) = c.seq(4096, n).await;
    report("4KiB seq read (create+post->done)", &mut l);
    report("4KiB create_xfer_req", &mut cr);
    let (mut l, mut cr) = c.seq(MIB, n).await;
    report("1MiB seq read (create+post->done)", &mut l);
    report("1MiB create_xfer_req", &mut cr);
    let gbs = c.deep(&rt, depth, total).await;
    println!("deep queue depth={depth} 1MiB x{total}: {gbs:.2} GB/s");
}

fn main() {
    let n = env_usize("READ_N", 2000);
    let depth = env_usize("DEPTH", 64);
    let total = env_usize("DEEP_TOTAL", 4096);

    let dir = std::env::var("SSD_POOLING_BENCH_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("ssd_pooling-posix-read-lat");
    std::fs::create_dir_all(&dir).unwrap();
    let path = std::ffi::CString::new(dir.join("test64m.bin").to_str().unwrap()).unwrap();
    // SAFETY: valid NUL-terminated path; return value checked.
    let fd = unsafe {
        libc::open(
            path.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_DIRECT,
            0o644,
        )
    };
    assert!(fd >= 0, "open: {}", std::io::Error::last_os_error());
    let mut fill = AlignedBuf::new(MIB);
    fill.fill(0xA5);
    for i in 0..FILE_SIZE / MIB {
        // SAFETY: aligned buffer of MIB bytes, O_DIRECT-compatible offset/len.
        let rc =
            unsafe { libc::pwrite(fd, fill.as_slice().as_ptr().cast(), MIB, (i * MIB) as i64) };
        assert_eq!(rc as usize, MIB, "pwrite");
    }

    let cfg = AgentConfig {
        enable_prog_thread: std::env::var("PROG_THREAD").is_ok(),
        thread_sync: ThreadSync::Rw,
        ..Default::default()
    };
    let agent = Agent::new_configured("posix-read-lat", &cfg).unwrap();
    let (_m, params) = agent.get_plugin_params("POSIX").unwrap();
    let _backend = agent.create_backend("POSIX", &params).unwrap();
    let buf = AlignedBuf::new(depth.max(1) * MIB);
    let _rb = agent.register_memory(&buf, None).unwrap();
    let _rf = agent
        .register_memory(&FileRegion { fd, len: FILE_SIZE }, None)
        .unwrap();

    let thread = AgentThread::start(AgentThreadConfig {
        spin_tail: Duration::from_micros(env_usize("SPIN_TAIL_US", 300) as u64),
        idle_poll: Duration::from_micros(env_usize("IDLE_POLL_US", 100) as u64),
        thread_name: "posix-agent".into(),
    })
    .unwrap();
    let poll = Duration::from_micros(env_usize("POLL_US", 0) as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    println!("n={n} poll={poll:?}");
    thread
        .submit(move |rt| {
            let ep = rt.add_nixl_agent(
                agent,
                NixlAsyncAgentConfig {
                    poll_interval: poll,
                    ..Default::default()
                },
            );
            let ctx = Rc::new(Ctx {
                ep,
                name: "posix-read-lat".into(),
                fd,
                buf,
            });
            let rt2 = rt.clone();
            rt.spawn_local(async move {
                bench(ctx, rt2, n, depth, total).await;
                tx.send(()).unwrap();
            });
        })
        .unwrap();
    rx.recv().unwrap();
    thread.shutdown();
}
