// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Harness of the remote load/store tests: full agents (thread, UCX transport, control channel,
//! staging pool, LocalG3 on real files) built from the components, in one process.
#![allow(dead_code)]

use std::cell::RefCell;
use std::future::Future;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use ssd_pooling::g3::types::{DeviceConfig, InitStatus, Key, LocalG3Config, Status};
use ssd_pooling::g3::{LocalG3, LocalStorage, Transfer};
use ssd_pooling::nixl_rt::{AgentThread, AgentThreadConfig};
use ssd_pooling::peer::control::{Control, ControlConfig};
use ssd_pooling::peer::dispatcher::{
    HandlerResult, LocalFut, PeerRequestDispatcher, PeerRequestHandler,
};
use ssd_pooling::peer::pool::PeerPool;
use ssd_pooling::peer::protocol::{PeerStatus, RemoteLoadReply, RemoteLoadRequest};
use ssd_pooling::peer::protocol::{RemoteStoreReply, RemoteStoreRequest};
use ssd_pooling::peer::rpc_client::PeerRpcClient;
use ssd_pooling::placement::owner_window::OwnerWindows;
use ssd_pooling::staging::pool::StagingPool;

use ssd_pooling::task::requester::loader::{RemoteLoader, RemoteLoaderConfig};
use ssd_pooling::task::requester::storer::{RemoteStorer, RemoteStorerConfig};
use ssd_pooling::task::serve::load::{
    RemoteLoadServer, RemoteLoadServerConfig, DEFAULT_PIPELINE_GROUP_BYTES,
};
use ssd_pooling::task::serve::sink::{LocalStoreSink, StagedStoreBatch};
use ssd_pooling::task::serve::store::{RemoteStoreServer, RemoteStoreServerConfig};
use ssd_pooling::transport::{RemoteTransfer, TransferConfig, TransferDirectory};
use ssd_pooling::types::{ObjectIdentity, QueryStatus};
use ssd_pooling::types::{PeerEndpoint, TransferMetadata};

static GLOBAL: Mutex<()> = Mutex::new(());
static COUNTER: AtomicUsize = AtomicUsize::new(0);
pub const MIB: usize = 1 << 20;

/// Directory of the disk files: `SSD_POOLING_TEST_DIR` (docs/testing.md) or the target directory
/// of the build, which is on a disk and not on tmpfs (O_DIRECT). The examples
/// that include this module get no `CARGO_TARGET_TMPDIR` and fall back to the system temporary
/// directory.
pub fn root() -> PathBuf {
    std::env::var_os("SSD_POOLING_TEST_DIR")
        .map(PathBuf::from)
        .or_else(|| option_env!("CARGO_TARGET_TMPDIR").map(PathBuf::from))
        .unwrap_or_else(std::env::temp_dir)
        .join("ssd_pooling-rs-remote")
}

/// Tests share UCX/POSIX state; run them one at a time.
pub fn serialize() -> MutexGuard<'static, ()> {
    GLOBAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// 4096-aligned zeroed heap block.
/// Test peer handler: the owner-side servers behind the peer control channel; `exists` is
/// answered from the local G3.
pub struct RemoteHandler {
    g3: Rc<LocalG3>,
    load: RemoteLoadServer,
    store: RemoteStoreServer,
}

impl RemoteHandler {
    pub fn new(g3: Rc<LocalG3>, load: RemoteLoadServer, store: RemoteStoreServer) -> Self {
        Self { g3, load, store }
    }
}

impl PeerRequestHandler for RemoteHandler {
    fn serve_exists(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        Box::pin(async move {
            let mut out = vec![QueryStatus::NotFound; ids.len()];
            let mut keys: Vec<Key> = Vec::with_capacity(ids.len());
            let mut pos = Vec::with_capacity(ids.len());
            for (i, id) in ids.iter().enumerate() {
                if let Ok(k) = std::str::from_utf8(&id.1) {
                    keys.push(Key::new(id.0.as_str(), k));
                    pos.push(i);
                }
            }
            for (p, devs) in pos.into_iter().zip(self.g3.locate(&keys)) {
                if !devs.is_empty() {
                    out[p] = QueryStatus::Success;
                }
            }
            Ok(out)
        })
    }

    fn serve_delete(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
        // This harness holds nothing that a delete could remove.
        Box::pin(async move { Ok(vec![QueryStatus::NotFound; ids.len()]) })
    }

    fn own_budget(&self, store: bool) -> Option<Duration> {
        if store {
            self.store.own_budget()
        } else {
            self.load.own_budget()
        }
    }

    fn serve_load(
        &self,
        request: RemoteLoadRequest,
    ) -> LocalFut<'_, HandlerResult<RemoteLoadReply>> {
        Box::pin(async move { Ok(self.load.serve(request).await) })
    }

    fn serve_store(
        &self,
        request: RemoteStoreRequest,
    ) -> LocalFut<'_, HandlerResult<RemoteStoreReply>> {
        Box::pin(async move { Ok(self.store.serve(request).await) })
    }
}

pub struct Aligned {
    ptr: *mut u8,
    pub len: usize,
}

// SAFETY: plain heap memory, accessed by disjoint ranges under the tests' control.
unsafe impl Send for Aligned {}

impl Aligned {
    pub fn new(len: usize) -> Self {
        let mut p: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: valid out pointer, power-of-two alignment.
        assert_eq!(unsafe { libc::posix_memalign(&mut p, 4096, len) }, 0);
        // SAFETY: p points to len writable bytes.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, len) };
        Self { ptr: p.cast(), len }
    }
    pub fn addr(&self) -> usize {
        self.ptr as usize
    }
    pub fn write(&self, off: usize, data: &[u8]) {
        assert!(off + data.len() <= self.len);
        // SAFETY: in bounds; no transfer targets this range while the test writes it.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(off), data.len()) };
    }
    pub fn read(&self, off: usize, len: usize) -> Vec<u8> {
        assert!(off + len <= self.len);
        // SAFETY: in bounds; transfers into the range completed before the call.
        unsafe { std::slice::from_raw_parts(self.ptr.add(off), len).to_vec() }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated by posix_memalign.
        unsafe { libc::free(self.ptr.cast()) };
    }
}

/// Stores staged values on device 1 of the local G3 (the factory's local storer in real use).
pub struct G3Sink {
    pub g3: Rc<LocalG3>,
}

impl LocalStoreSink for G3Sink {
    fn store_from_staging(&self, b: StagedStoreBatch) -> LocalFut<'_, Vec<PeerStatus>> {
        Box::pin(async move {
            let n = b.items.len();
            let transfers = b
                .items
                .into_iter()
                .map(|it| Transfer {
                    identity: it.identity,
                    device_id: 1,
                    registration: b.registration,
                    address: it.address,
                    logical_bytes: it.length,
                    ..Default::default()
                })
                .collect();
            let r = self.g3.store(transfers).await;
            if r.status != Status::Success || r.items.len() != n {
                return vec![PeerStatus::IoError; n];
            }
            r.items
                .iter()
                .map(|s| match s {
                    Status::Success => PeerStatus::Success,
                    Status::DiskFull => PeerStatus::StagingNoSpace,
                    _ => PeerStatus::IoError,
                })
                .collect()
        })
    }
}

/// Node parameters.
#[derive(Clone)]
pub struct NodeCfg {
    pub slots: usize,
    pub slot_bytes: u64,
    pub buf_bytes: usize,
    pub disk_bytes: u64,
    pub direct_receive: bool,
    pub load_timeout: Option<Duration>,
    pub disk: bool,
}

impl Default for NodeCfg {
    fn default() -> Self {
        Self {
            slots: 4,
            slot_bytes: 32 * MIB as u64,
            buf_bytes: 64 * MIB,
            disk_bytes: 256 * MIB as u64,
            direct_receive: true,
            load_timeout: Some(Duration::from_secs(20)),
            disk: true,
        }
    }
}

/// Everything of a node that lives on its agent thread.
#[derive(Clone)]
pub struct H {
    pub g3: Option<Rc<LocalG3>>,
    pub staging: StagingPool,
    pub pool: Rc<PeerPool>,
    pub loader: RemoteLoader,
    pub storer: RemoteStorer,
    pub windows: OwnerWindows,
    pub buf: usize,
    pub buf_token: ssd_pooling::g3::types::RegistrationToken,
    /// Owner-side servers (present with a disk), for tests that call `serve` directly.
    pub load_srv: Option<RemoteLoadServer>,
    pub store_srv: Option<RemoteStoreServer>,
}

thread_local! {
    static STATE: RefCell<Option<H>> = const { RefCell::new(None) };
}

pub struct Node {
    pub name: String,
    pub thread: AgentThread,
    pub md: TransferMetadata,
    pub buf: Aligned,
    pub dir: PathBuf,
}

impl Node {
    pub fn start(name: &str, cfg: NodeCfg) -> Node {
        let incarnation = format!("inc-{name}-{}", COUNTER.fetch_add(1, Ordering::Relaxed));
        let dir = root().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let thread = AgentThread::start(AgentThreadConfig {
            thread_name: format!("t-{name}"),
            ..Default::default()
        })
        .unwrap();
        let buf = Aligned::new(cfg.buf_bytes);
        let buf_addr = buf.addr();
        let (n, i, d) = (name.to_owned(), incarnation, dir.clone());
        let md = thread
            .run_on_agent_thread(move |rt| {
                let rt = rt.clone();
                // Setup is async (G3 init); run it as a task and hand the result back.
                let (tx, rx) = std::sync::mpsc::channel();
                let rt2 = rt.clone();
                rt.spawn_local(async move {
                    let md = setup(rt2, n, i, d, cfg, buf_addr).await;
                    let _ = tx.send(md);
                });
                rx
            })
            .unwrap()
            .recv_timeout(Duration::from_secs(60))
            .expect("node setup");
        Node {
            name: name.to_owned(),
            thread,
            md,
            buf,
            dir,
        }
    }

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
        rx.recv_timeout(Duration::from_secs(120))
            .expect("test future timed out")
    }

    pub fn add_peer(&self, other: &Node) {
        let (name, ep) = (
            other.name.clone(),
            PeerEndpoint {
                transfer: other.md.clone(),
            },
        );
        self.run(move |h| async move { h.pool.add_peer(&name, ep).unwrap() });
    }

    /// Put `data` at `off` in the node's buffer and store it under `key` on its disk.
    pub fn seed(&self, entries: Vec<(String, usize, Vec<u8>)>) {
        for (_, off, data) in &entries {
            self.buf.write(*off, data);
        }
        self.run(move |h| async move {
            let g3 = h.g3.clone().unwrap();
            let transfers = entries
                .iter()
                .map(|(k, off, data)| Transfer {
                    identity: Key::new("ns", k.as_str()),
                    device_id: 1,
                    registration: h.buf_token,
                    address: h.buf + off,
                    logical_bytes: data.len() as u64,
                    ..Default::default()
                })
                .collect();
            let r = g3.store(transfers).await;
            assert_eq!(r.status, Status::Success);
            assert!(
                r.items.iter().all(|s| *s == Status::Success),
                "{:?}",
                r.items
            );
        });
    }

    pub fn kill(&self) {
        self.thread.shutdown();
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        self.thread.shutdown();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn setup(
    rt: ssd_pooling::nixl_rt::AgentRuntime,
    name: String,
    incarnation: String,
    dir: PathBuf,
    cfg: NodeCfg,
    buf: usize,
) -> TransferMetadata {
    let transfer = RemoteTransfer::new(
        &rt,
        &TransferConfig {
            name: name.clone(),
            incarnation: incarnation.clone(),
            ucx: ssd_pooling::types::UcxConfig {
                grouped: false,
                ..Default::default()
            },
            poll_interval: Duration::ZERO,
        },
    )
    .unwrap();
    let staging =
        StagingPool::build(cfg.slots, cfg.slot_bytes, &Default::default(), false).unwrap();
    let (sbase, stotal) = (staging.base() as usize, staging.total_bytes() as usize);
    transfer.register_memory(sbase, stotal).unwrap();
    transfer.register_memory(buf, cfg.buf_bytes).unwrap();
    let md = transfer.local_metadata().unwrap();
    let pool = PeerPool::new(name.clone());
    let directory: Rc<dyn TransferDirectory> = pool.clone();
    let (mut g3, mut staging_token, mut buf_token) = (None, Default::default(), Default::default());
    if cfg.disk {
        let g = Rc::new(LocalG3::new(
            rt.clone(),
            LocalG3Config {
                polling_interval: Duration::from_micros(20),
                ..Default::default()
            },
        ));
        let dc = DeviceConfig {
            device_id: 1,
            path: dir.join("dev1.bin").to_string_lossy().into_owned(),
            allow_creation: true,
            capacity_bytes: cfg.disk_bytes,
            unit_bytes: 4096,
            min_object_bytes: 1,
            max_key_bytes: 64,
            direct_io: true,
        };
        assert_eq!(g.init(vec![dc]).await, InitStatus::Success);
        let r = g.register_memory(sbase, stotal as u64);
        staging_token = r.token;
        buf_token = g.register_memory(buf, cfg.buf_bytes as u64).token;
        g3 = Some(g);
    }
    let control = Control::new(
        &rt,
        transfer.clone(),
        pool.clone(),
        name.clone(),
        incarnation,
        ControlConfig::default(),
    );
    let windows = OwnerWindows::new(32);
    let mut servers = (None, None);
    if let Some(g) = &g3 {
        let load = RemoteLoadServer::new(
            g.clone(),
            staging.clone(),
            transfer.clone(),
            directory.clone(),
            RemoteLoadServerConfig {
                load_timeout: cfg.load_timeout,
                pipeline_group_bytes: DEFAULT_PIPELINE_GROUP_BYTES.min(8 << 20),
                staging_registration: staging_token,
                ..Default::default()
            },
            None,
        );
        let store = RemoteStoreServer::new(
            staging.clone(),
            transfer.clone(),
            directory,
            Rc::new(G3Sink { g3: g.clone() }),
            RemoteStoreServerConfig {
                store_timeout: Some(Duration::from_secs(60)),
                staging_registration: staging_token,
                numa_node: None,
                ..Default::default()
            },
        );
        servers = (Some(load.clone()), Some(store.clone()));
        let handler = Rc::new(RemoteHandler::new(g.clone(), load, store));
        control.start(Rc::new(PeerRequestDispatcher::new(
            handler,
            rt.busy().clone(),
        )));
    } else {
        struct Nothing;
        impl ssd_pooling::peer::dispatcher::PeerRequestHandler for Nothing {
            fn serve_exists(
                &self,
                ids: Vec<ObjectIdentity>,
            ) -> LocalFut<
                '_,
                ssd_pooling::peer::dispatcher::HandlerResult<Vec<ssd_pooling::types::QueryStatus>>,
            > {
                Box::pin(async move { Err(format!("no disk {}", ids.len())) })
            }
            fn serve_delete(
                &self,
                ids: Vec<ObjectIdentity>,
            ) -> LocalFut<
                '_,
                ssd_pooling::peer::dispatcher::HandlerResult<Vec<ssd_pooling::types::QueryStatus>>,
            > {
                Box::pin(async move { Err(format!("no disk {}", ids.len())) })
            }
            fn serve_load(
                &self,
                _: ssd_pooling::peer::protocol::RemoteLoadRequest,
            ) -> LocalFut<
                '_,
                ssd_pooling::peer::dispatcher::HandlerResult<
                    ssd_pooling::peer::protocol::RemoteLoadReply,
                >,
            > {
                Box::pin(async { Err("no disk".into()) })
            }
            fn serve_store(
                &self,
                _: ssd_pooling::peer::protocol::RemoteStoreRequest,
            ) -> LocalFut<
                '_,
                ssd_pooling::peer::dispatcher::HandlerResult<
                    ssd_pooling::peer::protocol::RemoteStoreReply,
                >,
            > {
                Box::pin(async { Err("no disk".into()) })
            }
        }
        control.start(Rc::new(PeerRequestDispatcher::new(
            Rc::new(Nothing),
            rt.busy().clone(),
        )));
    }
    let rpc = PeerRpcClient::new(control);
    let loader = RemoteLoader::new(
        RemoteLoaderConfig {
            self_name: name.clone(),
            requests_inflight: 32,
            direct_receive: cfg.direct_receive,
            load_timeout: cfg.load_timeout,
            ..Default::default()
        },
        rpc.clone(),
        staging.clone(),
        windows.clone(),
    );
    let storer = RemoteStorer::new(
        RemoteStorerConfig {
            self_name: name,
            slot_bytes: cfg.slot_bytes,
            store_timeout: Some(Duration::from_secs(60)),
        },
        rpc,
    );
    STATE.with(|s| {
        *s.borrow_mut() = Some(H {
            g3,
            staging,
            pool,
            loader,
            storer,
            windows,
            buf,
            buf_token,
            load_srv: servers.0,
            store_srv: servers.1,
        })
    });
    md
}

/// Two nodes that know each other: `requester` ("R") and `owner` ("O").
pub fn pair(req: NodeCfg, own: NodeCfg) -> (Node, Node) {
    let o = Node::start("O", own);
    let r = Node::start("R", req);
    r.add_peer(&o);
    o.add_peer(&r);
    // Give HELLO a moment; remote_load waits for readiness itself.
    std::thread::sleep(Duration::from_millis(200));
    (r, o)
}

pub fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i.wrapping_mul(31).wrapping_add(seed * 7)) as u8)
        .collect()
}

pub fn id(key: &str) -> ObjectIdentity {
    ("ns".to_owned(), key.as_bytes().to_vec())
}
