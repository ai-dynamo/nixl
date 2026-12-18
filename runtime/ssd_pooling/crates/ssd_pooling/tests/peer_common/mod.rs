// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Shared harness of the peer tests: agents (own thread + UCX endpoint) in one process.
#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::future::Future;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ssd_pooling::nixl_rt::{AgentRuntime, AgentThread, AgentThreadConfig};
use ssd_pooling::peer::control::{Control, ControlConfig};
use ssd_pooling::peer::dispatcher::{
    HandlerResult, LocalFut, PeerRequestDispatcher, PeerRequestHandler,
};
use ssd_pooling::peer::pool::PeerPool;
use ssd_pooling::peer::protocol::{PeerStatus, RemoteLoadReply, RemoteLoadRequest};
use ssd_pooling::peer::protocol::{RemoteStoreReply, RemoteStoreRequest};
use ssd_pooling::peer::rpc_client::PeerRpcClient;
use ssd_pooling::transport::{
    RemoteRead, RemoteTransfer, RemoteWrite, TransferConfig, TransferDirectory,
};
use ssd_pooling::types::{ObjectIdentity, QueryStatus};
use ssd_pooling::types::{PeerEndpoint, TransferMetadata};

static GLOBAL: Mutex<()> = Mutex::new(());
static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// UCX agents of different tests must not overlap in time.
pub fn serialize() -> MutexGuard<'static, ()> {
    GLOBAL.lock().unwrap_or_else(|e| e.into_inner())
}

pub const BUF_LEN: usize = 4 << 20;

/// Owner-side fake of the task layer.
pub struct Fake {
    pub transfer: RemoteTransfer,
    pub pool: Rc<PeerPool>,
    pub scratch: usize,
    pub values: RefCell<HashMap<ObjectIdentity, Vec<u8>>>,
    pub delay: Cell<Duration>,
    pub fail: Cell<bool>,
    pub exists_calls: Cell<usize>,
    pub delete_calls: Cell<usize>,
    pub load_calls: Cell<usize>,
}

impl Fake {
    async fn pause(&self) {
        let d = self.delay.get();
        if !d.is_zero() {
            tokio::time::sleep(d).await;
        }
    }
}

impl PeerRequestHandler for Fake {
    fn serve_exists(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        Box::pin(async move {
            self.exists_calls.set(self.exists_calls.get() + 1);
            self.pause().await;
            if self.fail.get() {
                return Err("injected".into());
            }
            let v = self.values.borrow();
            Ok(ids
                .iter()
                .map(|i| {
                    if v.contains_key(i) {
                        QueryStatus::Success
                    } else {
                        QueryStatus::NotFound
                    }
                })
                .collect())
        })
    }

    fn serve_delete(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        Box::pin(async move {
            self.delete_calls.set(self.delete_calls.get() + 1);
            self.pause().await;
            if self.fail.get() {
                return Err("injected".into());
            }
            let mut v = self.values.borrow_mut();
            Ok(ids
                .iter()
                .map(|i| {
                    if v.remove(i).is_some() {
                        QueryStatus::Success
                    } else {
                        QueryStatus::NotFound
                    }
                })
                .collect())
        })
    }

    fn serve_load(&self, req: RemoteLoadRequest) -> LocalFut<'_, HandlerResult<RemoteLoadReply>> {
        Box::pin(async move {
            self.load_calls.set(self.load_calls.get() + 1);
            self.pause().await;
            if self.fail.get() {
                return Err("injected".into());
            }
            let Some(md) = self.pool.peer_metadata(&req.requester) else {
                return Ok(RemoteLoadReply {
                    status: PeerStatus::IoError,
                    results: vec![],
                });
            };
            let mut results = vec![PeerStatus::NotFound; req.objects.len()];
            let mut writes = Vec::new();
            let mut idx = Vec::new();
            let mut off = 0usize;
            for (i, o) in req.objects.iter().enumerate() {
                let found = self.values.borrow().get(&o.identity).cloned();
                if let Some(v) = found {
                    if v.len() as u64 != o.length {
                        results[i] = PeerStatus::InvalidInput;
                        continue;
                    }
                    let src = self.scratch + off;
                    // SAFETY: scratch lies inside the registered test buffer owned by the node
                    // and is only used by one request at a time.
                    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), src as *mut u8, v.len()) };
                    writes.push(RemoteWrite {
                        source: src as u64,
                        destination: o.address,
                        length: o.length,
                    });
                    idx.push(i);
                    off += v.len();
                }
            }
            let ok = self.transfer.write(&req.requester, &md, &writes).await;
            for i in idx {
                results[i] = if ok {
                    PeerStatus::Success
                } else {
                    PeerStatus::IoError
                };
            }
            Ok(RemoteLoadReply {
                status: PeerStatus::Success,
                results,
            })
        })
    }

    fn serve_store(
        &self,
        req: RemoteStoreRequest,
    ) -> LocalFut<'_, HandlerResult<RemoteStoreReply>> {
        Box::pin(async move {
            self.pause().await;
            if self.fail.get() {
                return Err("injected".into());
            }
            let Some(md) = self.pool.peer_metadata(&req.requester) else {
                return Ok(RemoteStoreReply {
                    status: PeerStatus::IoError,
                    results: vec![],
                });
            };
            let mut reads = Vec::new();
            let mut off = 0usize;
            for o in &req.objects {
                reads.push(RemoteRead {
                    source: o.address,
                    destination: (self.scratch + off) as u64,
                    length: o.length,
                });
                off += o.length as usize;
            }
            let ok = self.transfer.read(&req.requester, &md, &reads).await;
            if !ok {
                return Ok(RemoteStoreReply {
                    status: PeerStatus::Success,
                    results: vec![PeerStatus::IoError; req.objects.len()],
                });
            }
            let mut off = 0usize;
            for o in &req.objects {
                let mut v = vec![0u8; o.length as usize];
                // SAFETY: the read above filled this range of the registered buffer.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (self.scratch + off) as *const u8,
                        v.as_mut_ptr(),
                        v.len(),
                    )
                };
                off += v.len();
                self.values.borrow_mut().insert(o.identity.clone(), v);
            }
            Ok(RemoteStoreReply {
                status: PeerStatus::Success,
                results: vec![PeerStatus::Success; req.objects.len()],
            })
        })
    }
}

/// Everything of a node that lives on its agent thread.
#[derive(Clone)]
pub struct H {
    pub rt: AgentRuntime,
    pub transfer: RemoteTransfer,
    pub pool: Rc<PeerPool>,
    pub control: Option<Control>,
    pub rpc: Option<PeerRpcClient>,
    pub fake: Rc<Fake>,
}

thread_local! {
    static STATE: RefCell<Option<H>> = const { RefCell::new(None) };
}

/// An agent with its own thread, UCX transport and one registered buffer.
pub struct Node {
    pub name: String,
    pub incarnation: String,
    pub thread: AgentThread,
    pub md: TransferMetadata,
    pub addr: usize,
    buf: Box<[u8]>,
}

impl Node {
    /// A node with control channel (`full`) or just transport + pool (raw tests).
    pub fn start(name: &str, full: bool, cfg: ControlConfig) -> Node {
        let incarnation = format!("inc-{name}-{}", COUNTER.fetch_add(1, Ordering::Relaxed));
        let thread = AgentThread::start(AgentThreadConfig {
            thread_name: format!("t-{name}"),
            ..Default::default()
        })
        .unwrap();
        let buf = vec![0u8; BUF_LEN].into_boxed_slice();
        let addr = buf.as_ptr() as usize;
        let (n, i) = (name.to_owned(), incarnation.clone());
        let md = thread
            .run_on_agent_thread(move |rt| {
                let transfer = RemoteTransfer::new(
                    rt,
                    &TransferConfig {
                        name: n.clone(),
                        incarnation: i.clone(),
                        ucx: ssd_pooling::types::UcxConfig {
                            grouped: false,
                            ..Default::default()
                        },
                        poll_interval: Duration::ZERO,
                    },
                )
                .unwrap();
                transfer.register_memory(addr, BUF_LEN).unwrap();
                let md = transfer.local_metadata().unwrap();
                let pool = PeerPool::new(n.clone());
                let fake = Rc::new(Fake {
                    transfer: transfer.clone(),
                    pool: pool.clone(),
                    scratch: addr + BUF_LEN / 2,
                    values: RefCell::new(HashMap::new()),
                    delay: Cell::new(Duration::ZERO),
                    fail: Cell::new(false),
                    exists_calls: Cell::new(0),
                    delete_calls: Cell::new(0),
                    load_calls: Cell::new(0),
                });
                let (mut control, mut rpc) = (None, None);
                if full {
                    let c = Control::new(rt, transfer.clone(), pool.clone(), n, i, cfg);
                    let d = Rc::new(PeerRequestDispatcher::new(fake.clone(), rt.busy().clone()));
                    c.start(d);
                    rpc = Some(PeerRpcClient::new(c.clone()));
                    control = Some(c);
                }
                STATE.with(|s| {
                    *s.borrow_mut() = Some(H {
                        rt: rt.clone(),
                        transfer,
                        pool,
                        control,
                        rpc,
                        fake,
                    })
                });
                md
            })
            .unwrap();
        Node {
            name: name.to_owned(),
            incarnation,
            thread,
            md,
            addr,
            buf,
        }
    }

    /// Run `f` on the agent thread and wait for its result.
    pub fn run<T, F, Fut>(&self, f: F) -> T
    where
        T: Send + 'static,
        F: FnOnce(H) -> Fut + Send + 'static,
        Fut: Future<Output = T> + 'static,
    {
        let (tx, rx) = std::sync::mpsc::channel();
        self.thread
            .submit(move |rt| {
                let h = STATE.with(|s| s.borrow().clone()).expect("node state");
                rt.spawn_local(async move {
                    let _ = tx.send(f(h).await);
                });
            })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(60))
            .expect("test future timed out")
    }

    pub fn endpoint(&self) -> PeerEndpoint {
        PeerEndpoint {
            transfer: self.md.clone(),
        }
    }

    /// Add `other` to this node's pool.
    pub fn add_peer(&self, other: &Node) {
        let (name, ep) = (other.name.clone(), other.endpoint());
        self.run(move |h| async move { h.pool.add_peer(&name, ep).unwrap() });
    }

    pub fn state_of(&self, peer: &str) -> String {
        let p = peer.to_owned();
        self.run(move |h| async move { h.control.unwrap().state_of(&p).to_owned() })
    }

    /// Poll until the node reports `state` for `peer`.
    pub fn wait_state(&self, peer: &str, state: &str, within: Duration) {
        let t = Instant::now();
        loop {
            let s = self.state_of(peer);
            if s == state {
                return;
            }
            assert!(
                t.elapsed() < within,
                "{} sees {peer} as {s}, wanted {state}",
                self.name
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn read_buf(&self, off: usize, len: usize) -> Vec<u8> {
        // SAFETY: the buffer is alive; UCX writes into it ended before the caller reads.
        unsafe { std::slice::from_raw_parts((self.addr + off) as *const u8, len).to_vec() }
    }

    pub fn write_buf(&self, off: usize, data: &[u8]) {
        assert!(off + data.len() <= BUF_LEN / 2);
        // SAFETY: inside our buffer; no transfer is using this range right now.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), (self.addr + off) as *mut u8, data.len())
        };
    }

    /// Stop the agent thread (its UCX endpoint goes away).
    pub fn kill(&self) {
        self.thread.shutdown();
    }
}

/// Two fully wired nodes that are connected to each other.
pub fn pair(cfg: ControlConfig) -> (Node, Node) {
    let a = Node::start("A", true, cfg);
    let b = Node::start("B", true, cfg);
    a.add_peer(&b);
    b.add_peer(&a);
    a.wait_state("B", "connected", Duration::from_secs(5));
    b.wait_state("A", "connected", Duration::from_secs(5));
    (a, b)
}

pub fn id(key: &str) -> ObjectIdentity {
    ("ns".to_owned(), key.as_bytes().to_vec())
}

pub fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}
