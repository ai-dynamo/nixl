// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Use POSIX short I/O at EOF to exercise both runtime keepalive policies.

use std::cell::Cell;
use std::os::fd::AsRawFd;
use std::rc::Rc;
use std::sync::mpsc;
use std::time::Duration;

use nixl_sys::{
    Agent, AgentConfig, MemType, MemoryRegion, NixlDescriptor, ThreadSync, XferDescList, XferOp,
};
use ssd_pooling::nixl_rt::{
    AgentThread, AgentThreadConfig, Keepalive, NixlAsyncAgent, NixlAsyncAgentConfig,
};

const LEN: usize = 4096;

#[derive(Debug)]
struct Buf(*mut u8);

// SAFETY: plain heap memory owned by the value; only the agent thread touches it.
unsafe impl Send for Buf {}
// SAFETY: as above; the address is only read.
unsafe impl Sync for Buf {}

impl Buf {
    fn new() -> Self {
        let mut p: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer, power-of-two alignment.
        assert_eq!(unsafe { libc::posix_memalign(&mut p, 4096, LEN) }, 0);
        // SAFETY: `p` points to `LEN` writable bytes.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0x5a, LEN) };
        Self(p.cast())
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: allocated by posix_memalign.
        unsafe { libc::free(self.0.cast()) };
    }
}

impl MemoryRegion for Buf {
    /// # Safety
    ///
    /// The pointer is valid for `LEN` bytes while `self` lives.
    unsafe fn as_ptr(&self) -> *const u8 {
        self.0
    }
    fn size(&self) -> usize {
        LEN
    }
}

impl NixlDescriptor for Buf {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
}

#[derive(Debug)]
struct FileRegion(i32);

impl MemoryRegion for FileRegion {
    /// # Safety
    ///
    /// Always null: the region is the descriptor, never dereferenced.
    unsafe fn as_ptr(&self) -> *const u8 {
        std::ptr::null()
    }
    fn size(&self) -> usize {
        4 * LEN
    }
}

impl NixlDescriptor for FileRegion {
    fn mem_type(&self) -> MemType {
        MemType::File
    }
    fn device_id(&self) -> u64 {
        self.0 as u64
    }
}

/// Drop sentinel standing for a buffer owner.
struct Flag(Rc<Cell<bool>>, Option<mpsc::Sender<()>>);

impl Drop for Flag {
    fn drop(&mut self) {
        self.0.set(true);
        if let Some(sender) = self.1.take() {
            let _ = sender.send(());
        }
    }
}

/// What one transfer left behind.
#[derive(Debug)]
struct Outcome {
    ok: bool,
    owner_dropped: bool,
    guard_dropped: bool,
    pending: usize,
}

async fn run(
    ep: &NixlAsyncAgent,
    buf: &Buf,
    fd: i32,
    offset: usize,
    owner_released: Option<mpsc::Sender<()>>,
) -> Outcome {
    let mut l = XferDescList::new(MemType::Dram).unwrap();
    l.add_desc(buf.0 as usize, LEN, 0);
    let mut r = XferDescList::new(MemType::File).unwrap();
    r.add_desc(offset, LEN, fd as u64);
    let owner = Rc::new(Cell::new(false));
    let guard = Rc::new(Cell::new(false));
    let keep = Keepalive::new(Flag(owner.clone(), owner_released)).guard(Flag(guard.clone(), None));
    let res = ep.transfer(XferOp::Read, &l, &r, ep.name(), keep).await;
    assert!(
        !matches!(res, Err(ssd_pooling::nixl_rt::Error::CreateXfer(_))),
        "{res:?}"
    );
    Outcome {
        ok: res.is_ok(),
        owner_dropped: owner.get(),
        guard_dropped: guard.get(),
        pending: ep.pending_len(),
    }
}

fn check_error_grace(grace: Duration) {
    let path = std::env::temp_dir().join(format!(
        "ssd_pooling-ep-err-{}-{}.bin",
        std::process::id(),
        grace.as_millis()
    ));
    std::fs::write(&path, vec![1u8; LEN]).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let fd = file.as_raw_fd();

    let cfg = AgentConfig {
        thread_sync: ThreadSync::Rw,
        ..Default::default()
    };
    let agent = Agent::new_configured("ep-err", &cfg).unwrap();
    let (_m, params) = agent.get_plugin_params("POSIX").unwrap();
    let _backend = agent.create_backend("POSIX", &params).unwrap();
    let buf = Buf::new();
    let registration = agent.register_memory(&buf, None).unwrap();
    let _f1 = agent.register_memory(&FileRegion(fd), None).unwrap();

    let thread = AgentThread::start(AgentThreadConfig::default()).unwrap();
    let (tx, rx) = mpsc::channel();
    let (owner_released, released) = mpsc::channel();
    thread
        .submit(move |rt| {
            let cfg = NixlAsyncAgentConfig::default();
            let ep = if grace.is_zero() {
                rt.add_nixl_agent(agent, cfg)
            } else {
                rt.add_nixl_agent_with_error_grace(agent, cfg, grace)
            };
            rt.spawn_local(async move {
                let good = run(&ep, &buf, fd, 0, None).await;
                let bad = run(&ep, &buf, fd, LEN, Some(owner_released)).await;
                let _ = tx.send((good, bad, buf));
            });
        })
        .unwrap();
    let (good, bad, buf) = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("transfers finished");
    // Keep the runtime idle so the release depends on its expiry timer.
    let released_after_result = released.recv_timeout(Duration::from_secs(5));
    thread.shutdown();
    drop(registration);
    drop(buf);
    std::fs::remove_file(&path).ok();

    assert!(good.ok, "{good:?}");
    assert!(!bad.ok, "{bad:?}");
    assert!(good.owner_dropped, "{good:?}");
    assert_eq!(bad.owner_dropped, grace.is_zero(), "{bad:?}");
    for outcome in [good, bad] {
        assert!(outcome.guard_dropped, "{outcome:?}");
        assert_eq!(outcome.pending, 0, "{outcome:?}");
    }
    released_after_result.expect("failed transfer owner released even with the runtime idle");
}

#[test]
fn terminal_status_releases_the_keepalive() {
    check_error_grace(Duration::ZERO);
}

#[test]
fn opted_in_error_keeps_owners_until_grace_expires() {
    check_error_grace(Duration::from_millis(250));
}
