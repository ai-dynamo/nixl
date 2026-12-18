// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Two UCX NIXL agents in one process, each with its own agent thread: notification
//! ping-pong RTT and WRITE latency / bandwidth (16 in flight). The benchmark tasks run on
//! A's agent thread, B echoes from its notification handler on B's thread.
//!
//! env: PING_N (default 5000), LAT_N (default 300), INFLIGHT (16), POLL_US (net poll
//! interval, default 0), UCX_TLS (honoured by UCX), SPIN_TAIL_US, IDLE_POLL_US, PROG_THREAD=1.

mod common;

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{report, AlignedBuf};
use nixl_sys::{Agent, AgentConfig, MemType, ThreadSync, XferDescList, XferOp};
use ssd_pooling::nixl_rt::{
    AgentRuntime, AgentThread, AgentThreadConfig, NixlAsyncAgent, NixlAsyncAgentConfig,
};

const MIB: usize = 1 << 20;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

struct Side {
    agent: Agent,
    thread: AgentThread,
    buf: AlignedBuf,
    _reg: nixl_sys::RegistrationHandle,
}

fn make_side(name: &'static str, slots: usize) -> Side {
    let cfg = AgentConfig {
        enable_prog_thread: std::env::var("PROG_THREAD").is_ok(),
        thread_sync: ThreadSync::Rw,
        ..Default::default()
    };
    let agent = Agent::new_configured(name, &cfg).unwrap();
    let (_m, params) = agent.get_plugin_params("UCX").unwrap();
    agent.create_backend("UCX", &params).unwrap();
    let buf = AlignedBuf::new(slots * 8 * MIB);
    let reg = agent.register_memory(&buf, None).unwrap();
    let thread = AgentThread::start(AgentThreadConfig {
        spin_tail: Duration::from_micros(env_usize("SPIN_TAIL_US", 300) as u64),
        idle_poll: Duration::from_micros(env_usize("IDLE_POLL_US", 100) as u64),
        thread_name: format!("nixl-{name}"),
    })
    .unwrap();
    Side {
        agent,
        thread,
        buf,
        _reg: reg,
    }
}

/// State of the benchmark driver on A's thread.
struct Ctx {
    ep: NixlAsyncAgent,
    a_addr: usize,
    b_addr: usize,
    b_notifs: Arc<AtomicUsize>,
}

impl Ctx {
    async fn write(&self, slot: usize, len: usize, notif: bool) {
        let off = slot * 8 * MIB;
        let mut l = XferDescList::new(MemType::Dram).unwrap();
        l.add_desc(self.a_addr + off, len, 0);
        let mut r = XferDescList::new(MemType::Dram).unwrap();
        r.add_desc(self.b_addr + off, len, 0);
        let keep = ssd_pooling::nixl_rt::Keepalive::new(());
        self.ep
            .transfer(XferOp::Write, &l, &r, "B", keep)
            .await
            .expect("transfer");
        if notif {
            // Notify B separately once the write has completed.
            self.ep.send_notif("B", b"W").expect("send_notif");
        }
    }

    async fn write_lat(&self, len: usize, notif: bool, n: usize) -> Vec<Duration> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let t = Instant::now();
            self.write(0, len, notif).await;
            v.push(t.elapsed());
        }
        v
    }

    async fn write_bw(
        self: &Rc<Self>,
        rt: &AgentRuntime,
        len: usize,
        notif: bool,
        inflight: usize,
        total: usize,
    ) -> f64 {
        let next = Rc::new(Cell::new(0usize));
        let t0 = Instant::now();
        let tasks: Vec<_> = (0..inflight)
            .map(|slot| {
                let (c, next) = (self.clone(), next.clone());
                rt.spawn_local(async move {
                    loop {
                        let i = next.get();
                        next.set(i + 1);
                        if i >= total {
                            break;
                        }
                        c.write(slot, len, notif).await;
                    }
                })
            })
            .collect();
        for t in tasks {
            t.await.unwrap();
        }
        (total * len) as f64 / t0.elapsed().as_secs_f64() / 1e9
    }
}

async fn bench(c: Rc<Ctx>, rt: AgentRuntime, ping_n: usize, lat_n: usize, inflight: usize) {
    // Notification ping-pong (A -> B -> A).
    // The handler runs inside the reactor; forward into a channel the benchmark awaits.
    let (tx_a, mut rx_a) = tokio::sync::mpsc::unbounded_channel();
    c.ep.set_notification_handler(move |n| {
        let _ = tx_a.send(n);
    });
    for _ in 0..100 {
        c.ep.send_notif("B", b"Pwarm").unwrap();
        rx_a.recv().await.unwrap();
    }
    let mut rtt = Vec::with_capacity(ping_n);
    for i in 0..ping_n {
        let t = Instant::now();
        let msg = [b"P".as_slice(), &(i as u64).to_le_bytes()].concat();
        c.ep.send_notif("B", &msg).unwrap();
        let n = rx_a.recv().await.unwrap();
        rtt.push(t.elapsed());
        assert_eq!(n.payload, msg);
        assert_eq!(n.sender, "B");
    }
    report("notif ping-pong RTT", &mut rtt);

    for (len, total) in [(MIB, 2000), (8 * MIB, 400)] {
        let mb = len / MIB;
        for notif in [false, true] {
            let before = c.b_notifs.load(Ordering::Relaxed);
            let mut l = c.write_lat(len, notif, lat_n).await;
            report(&format!("WRITE {mb}MiB notif={notif} latency"), &mut l);
            let gbs = c.write_bw(&rt, len, notif, inflight, total).await;
            println!("WRITE {mb}MiB notif={notif} inflight={inflight}: {gbs:.2} GB/s");
            if notif {
                tokio::time::sleep(Duration::from_millis(50)).await;
                let got = c.b_notifs.load(Ordering::Relaxed) - before;
                println!(
                    "  notifications received at B: {got} (expected {})",
                    lat_n + total
                );
            }
        }
    }
    println!("done");
}

fn main() {
    let ping_n = env_usize("PING_N", 5000);
    let lat_n = env_usize("LAT_N", 300);
    let inflight = env_usize("INFLIGHT", 16);
    let poll = Duration::from_micros(env_usize("POLL_US", 0) as u64);

    let mut a = make_side("A", inflight);
    let b = make_side("B", inflight);
    a.buf.fill(0x5A);
    // Metadata exchange (after registration so rkeys are included).
    let md_a = a.agent.get_local_md().unwrap();
    let md_b = b.agent.get_local_md().unwrap();
    assert_eq!(b.agent.load_remote_md(&md_a).unwrap(), "A");
    assert_eq!(a.agent.load_remote_md(&md_b).unwrap(), "B");

    // B: echo "P" notifications, count the others (write notifications).
    let b_notifs = Arc::new(AtomicUsize::new(0));
    let cnt = b_notifs.clone();
    let b_agent = b.agent.clone();
    b.thread
        .run_on_agent_thread(move |rt| {
            let ep = rt.add_nixl_agent(
                b_agent,
                NixlAsyncAgentConfig {
                    poll_interval: poll,
                    ..Default::default()
                },
            );
            let echo = ep.clone();
            ep.set_notification_handler(move |n| {
                if n.payload.first() == Some(&b'P') {
                    echo.send_notif(&n.sender, &n.payload).unwrap();
                } else {
                    cnt.fetch_add(1, Ordering::Relaxed);
                }
            });
        })
        .unwrap();

    println!(
        "UCX_TLS={} poll={poll:?}",
        std::env::var("UCX_TLS").unwrap_or_else(|_| "<default>".into())
    );
    let (tx, rx) = std::sync::mpsc::channel();
    let (a_agent, a_addr, b_addr) = (a.agent.clone(), a.buf.addr(), b.buf.addr());
    a.thread
        .submit(move |rt| {
            let ep = rt.add_nixl_agent(
                a_agent,
                NixlAsyncAgentConfig {
                    poll_interval: poll,
                    ..Default::default()
                },
            );
            let c = Rc::new(Ctx {
                ep,
                a_addr,
                b_addr,
                b_notifs,
            });
            let rt2 = rt.clone();
            rt.spawn_local(async move {
                bench(c, rt2, ping_n, lat_n, inflight).await;
                tx.send(()).unwrap();
            });
        })
        .unwrap();
    rx.recv().unwrap();
    a.thread.shutdown();
    b.thread.shutdown();
}
