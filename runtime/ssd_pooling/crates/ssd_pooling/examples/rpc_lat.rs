// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Peer RPC round-trip latency between two agents (own thread + UCX each) in one process:
//! exists RPC (1 key), and a 64 KiB load RPC (owner WRITEs into the requester, then replies).
//!
//! env: EXISTS_N (default 5000), LOAD_N (2000), LOAD_BYTES (65536), SPIN_TAIL_US, IDLE_POLL_US,
//! PROG_THREAD=0 to disable the NIXL progress thread, UCX_TLS (honoured by UCX).

mod common;

use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use common::{report, AlignedBuf};
use ssd_pooling::nixl_rt::{AgentThread, AgentThreadConfig};
use ssd_pooling::peer::control::{Control, ControlConfig};
use ssd_pooling::peer::dispatcher::{
    HandlerResult, LocalFut, PeerRequestDispatcher, PeerRequestHandler,
};
use ssd_pooling::peer::pool::PeerPool;
use ssd_pooling::peer::protocol::{
    PeerStatus, RemoteLoadObject, RemoteLoadReply, RemoteLoadRequest,
};
use ssd_pooling::peer::protocol::{RemoteStoreReply, RemoteStoreRequest};
use ssd_pooling::peer::rpc_client::PeerRpcClient;
use ssd_pooling::telemetry::Context;
use ssd_pooling::transport::{RemoteTransfer, RemoteWrite, TransferConfig, TransferDirectory};
use ssd_pooling::types::PeerEndpoint;
use ssd_pooling::types::{ObjectIdentity, QueryStatus};

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// Owner: every key exists; loads write `src` (registered) into the requester.
struct Owner {
    transfer: RemoteTransfer,
    pool: Rc<PeerPool>,
    src: u64,
}

impl PeerRequestHandler for Owner {
    fn serve_exists(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        Box::pin(async move { Ok(vec![QueryStatus::Success; ids.len()]) })
    }

    fn serve_delete(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        // This harness holds nothing that a delete could remove.
        Box::pin(async move { Ok(vec![QueryStatus::NotFound; ids.len()]) })
    }

    fn serve_load(&self, r: RemoteLoadRequest) -> LocalFut<'_, HandlerResult<RemoteLoadReply>> {
        Box::pin(async move {
            let md = self
                .pool
                .peer_metadata(&r.requester)
                .ok_or("unknown requester")?;
            let writes: Vec<_> = r
                .objects
                .iter()
                .map(|o| RemoteWrite {
                    source: self.src,
                    destination: o.address,
                    length: o.length,
                })
                .collect();
            let ok = self.transfer.write(&r.requester, &md, &writes).await;
            let s = if ok {
                PeerStatus::Success
            } else {
                PeerStatus::IoError
            };
            Ok(RemoteLoadReply {
                status: PeerStatus::Success,
                results: vec![s; r.objects.len()],
            })
        })
    }

    fn serve_store(&self, _r: RemoteStoreRequest) -> LocalFut<'_, HandlerResult<RemoteStoreReply>> {
        Box::pin(async { Err("unsupported".into()) })
    }
}

/// Per-thread state of an agent (lives on its agent thread).
#[derive(Clone)]
struct State {
    pool: Rc<PeerPool>,
    rpc: PeerRpcClient,
}

thread_local! {
    static STATE: std::cell::RefCell<Option<State>> = const { std::cell::RefCell::new(None) };
}

struct Side {
    thread: AgentThread,
    buf: AlignedBuf,
    endpoint: PeerEndpoint,
}

fn make_side(name: &'static str, buf_len: usize) -> Side {
    let thread = AgentThread::start(AgentThreadConfig {
        spin_tail: Duration::from_micros(env_usize("SPIN_TAIL_US", 300) as u64),
        idle_poll: Duration::from_micros(env_usize("IDLE_POLL_US", 100) as u64),
        thread_name: format!("rpc-{name}"),
    })
    .unwrap();
    let mut buf = AlignedBuf::new(buf_len);
    buf.fill(0x5A);
    let addr = buf.addr();
    let prog = env_usize("PROG_THREAD", 1) != 0;
    let endpoint = thread
        .run_on_agent_thread(move |rt| {
            let transfer = RemoteTransfer::new(
                rt,
                &TransferConfig {
                    name: name.into(),
                    incarnation: "bench".into(),
                    ucx: ssd_pooling::types::UcxConfig {
                        grouped: false,
                        progress_threads: prog,
                        ..Default::default()
                    },
                    poll_interval: Duration::ZERO,
                },
            )
            .unwrap();
            transfer.register_memory(addr, buf_len).unwrap();
            let md = transfer.local_metadata().unwrap();
            let pool = PeerPool::new(name);
            let control = Control::new(
                rt,
                transfer.clone(),
                pool.clone(),
                name,
                "bench",
                ControlConfig::default(),
            );
            let owner = Rc::new(Owner {
                transfer,
                pool: pool.clone(),
                src: addr as u64,
            });
            control.start(Rc::new(PeerRequestDispatcher::new(
                owner,
                rt.busy().clone(),
            )));
            STATE.with(|s| {
                *s.borrow_mut() = Some(State {
                    pool,
                    rpc: PeerRpcClient::new(control),
                })
            });
            PeerEndpoint { transfer: md }
        })
        .unwrap();
    Side {
        thread,
        buf,
        endpoint,
    }
}

fn main() {
    let exists_n = env_usize("EXISTS_N", 5000);
    let load_n = env_usize("LOAD_N", 2000);
    let load_bytes = env_usize("LOAD_BYTES", 65536);
    let a = make_side("A", 4 << 20);
    let b = make_side("B", 4 << 20);
    println!(
        "UCX_TLS={} exists_n={exists_n} load_n={load_n} load_bytes={load_bytes}",
        std::env::var("UCX_TLS").unwrap_or_else(|_| "<default>".into())
    );

    // B learns A first so it can answer A's HELLO; then A adds B and runs the benchmark.
    let a_ep = a.endpoint.clone();
    b.thread
        .run_on_agent_thread(move |_| {
            let st = STATE.with(|s| s.borrow().clone()).unwrap();
            st.pool.add_peer("A", a_ep).unwrap();
        })
        .unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let (a_addr, b_ep) = (a.buf.addr(), b.endpoint.clone());
    a.thread
        .submit(move |rt| {
            let st = STATE.with(|s| s.borrow().clone()).unwrap();
            rt.spawn_local(async move {
                st.pool.add_peer("B", b_ep).unwrap();
                let t0 = Instant::now();
                while st.rpc.control().state_of("B") != "connected" {
                    assert!(t0.elapsed() < Duration::from_secs(10), "no HELLO answer");
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                println!("connected after {:?}", t0.elapsed());
                bench(&st.rpc, a_addr, exists_n, load_n, load_bytes).await;
                tx.send(()).unwrap();
            });
        })
        .unwrap();
    rx.recv().unwrap();
    a.thread.shutdown();
    b.thread.shutdown();
}

async fn bench(rpc: &PeerRpcClient, a_addr: usize, exists_n: usize, load_n: usize, bytes: usize) {
    let ids = vec![("ns".to_owned(), b"key".to_vec())];
    for _ in 0..200 {
        rpc.exists("B", &ids, &Context::default()).await.unwrap();
    }
    let mut v = Vec::with_capacity(exists_n);
    for _ in 0..exists_n {
        let t = Instant::now();
        let r = rpc.exists("B", &ids, &Context::default()).await.unwrap();
        v.push(t.elapsed());
        assert_eq!(r, vec![QueryStatus::Success]);
    }
    report("exists RPC round trip (1 key)", &mut v);

    let req = RemoteLoadRequest {
        requester: "A".into(),
        objects: vec![RemoteLoadObject {
            identity: ("ns".into(), b"key".to_vec()),
            address: (a_addr + (2 << 20)) as u64,
            length: bytes as u64,
            ..Default::default()
        }],
        timeout: Some(Duration::from_secs(10)),
        trace: Context::default(),
        received: None,
    };
    let ok = Cell::new(0usize);
    for _ in 0..100 {
        rpc.remote_load("B", &req, None).await;
    }
    let mut v = Vec::with_capacity(load_n);
    for _ in 0..load_n {
        let t = Instant::now();
        let o = rpc.remote_load("B", &req, None).await;
        v.push(t.elapsed());
        if o.reply.results == [PeerStatus::Success] {
            ok.set(ok.get() + 1);
        }
    }
    report(&format!("load RPC round trip ({bytes} B)"), &mut v);
    println!("load successes: {}/{load_n}", ok.get());
}
