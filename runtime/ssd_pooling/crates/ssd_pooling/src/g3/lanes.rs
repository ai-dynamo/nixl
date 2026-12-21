// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Payload execute lanes (`execute_threads > 0`).
//!
//! Each lane is an [`AgentThread`] (own OS thread, own `current_thread` runtime and
//! reactor) owning one independent POSIX NIXL agent with its own kernel queue. File and DRAM
//! registrations of the owning [`super::LocalG3`] are mirrored to every lane. The agent
//! thread keeps all index/allocator/metadata state; only the payload request is created,
//! posted and polled on a lane. A payload is dispatched round-robin; the buffer owners
//! (read leases, store reservations: the H2 keepalive) never leave the agent thread: a
//! tracked local task holds them together with a busy token until the lane reports
//! completion through a oneshot channel, so they outlive the transfer even when the
//! awaiting `load`/`store` future is dropped.

use std::cell::{Cell, RefCell};

use nixl_sys::{MemType, RegistrationHandle, ThreadSync, XferDescList, XferOp};
use rustc_hash::FxHashMap;
use tokio::sync::oneshot;

use super::lifecycle::create_posix_agent;
use super::local_g3::{DramRegion, FileRegion};
use super::types::LocalG3Config;
use crate::nixl_rt::{
    AgentRuntime, AgentThread, AgentThreadConfig, Keepalive, NixlAsyncAgent, NixlAsyncAgentConfig,
};
use crate::telemetry::{NixlXferLabels, Stage, StageMetrics, Timing, XferTraceInfo};

/// Everything a lane owns; lives in a thread-local of the lane thread.
struct LaneState {
    // Field order = drop order: registrations before the NIXL agent.
    files: FxHashMap<i32, RegistrationHandle>,
    regions: FxHashMap<u64, RegistrationHandle>,
    ep: NixlAsyncAgent,
    name: String,
}

thread_local! {
    static LANE: RefCell<Option<LaneState>> = const { RefCell::new(None) };
}

/// One payload request in plain, `Send` form (descriptor lists are built on the lane).
pub(super) struct Payload {
    pub op: XferOp,
    /// `(address, bytes)` DRAM descriptors.
    pub local: Vec<(usize, usize)>,
    /// `(file offset, bytes, fd)` FILE descriptors.
    pub remote: Vec<(usize, usize, u64)>,
    /// Where the spans of the request go.
    pub info: XferTraceInfo,
    /// Sum of the descriptor lengths.
    pub bytes: u64,
    /// When the payload was queued for the lane (only while telemetry is on).
    pub queued_at: Timing,
    /// Stage metrics of the owning store.
    pub stages: StageMetrics,
}

/// The set of lanes of one `LocalG3`.
pub(super) struct Lanes {
    threads: Vec<AgentThread>,
    next: Cell<usize>,
}

impl Lanes {
    /// Start `n` lanes, each with its own POSIX agent.
    pub(super) fn start(n: usize, config: &LocalG3Config) -> Option<Self> {
        let mut threads = Vec::with_capacity(n);
        for i in 0..n {
            let t = AgentThread::start(AgentThreadConfig {
                thread_name: format!("g3-lane-{i}"),
                ..Default::default()
            })
            .map_err(|e| tracing::error!(error = ?e, "g3: lane thread start failed"))
            .ok()?;
            let lane_config = config.clone();
            let name = format!("local_g3_lane{i}");
            let ok = t
                .run_on_agent_thread(move |rt| setup_lane(rt, &name, &lane_config, i))
                .unwrap_or(false);
            if !ok {
                threads.push(t);
                Self::shutdown_threads(&threads);
                return None;
            }
            threads.push(t);
        }
        Some(Self {
            threads,
            next: Cell::new(0),
        })
    }

    /// Number of lanes.
    pub(super) fn len(&self) -> usize {
        self.threads.len()
    }

    fn on_all(&self, f: impl Fn() -> Box<dyn FnOnce() -> bool + Send> + Sync) -> bool {
        let mut ok = true;
        for t in &self.threads {
            let job = f();
            ok &= t.run_on_agent_thread(move |_| job()).unwrap_or(false);
        }
        ok
    }

    /// Mirror an open file to every lane; rolled back on failure.
    pub(super) fn register_file(&self, fd: i32, len: usize) -> bool {
        let ok = self.on_all(|| Box::new(move || lane_register_file(fd, len)));
        if !ok {
            self.deregister_file(fd);
        }
        ok
    }

    /// Remove a mirrored file registration (idempotent). `false` if some lane failed.
    pub(super) fn deregister_file(&self, fd: i32) -> bool {
        self.on_all(|| Box::new(move || lane_deregister_file(fd)))
    }

    /// Mirror a DRAM registration to every lane; rolled back on failure.
    pub(super) fn register_region(&self, id: u64, addr: usize, len: usize) -> bool {
        let ok = self.on_all(|| Box::new(move || lane_register_region(id, addr, len)));
        if !ok {
            self.deregister_region(id);
        }
        ok
    }

    /// Remove a mirrored DRAM registration (idempotent).
    pub(super) fn deregister_region(&self, id: u64) {
        self.on_all(|| {
            Box::new(move || {
                LANE.with(|l| {
                    if let Some(s) = l.borrow_mut().as_mut() {
                        s.regions.remove(&id);
                    }
                });
                true
            })
        });
    }

    /// Drop every mirrored DRAM registration.
    pub(super) fn clear_regions(&self) {
        self.on_all(|| {
            Box::new(|| {
                LANE.with(|l| {
                    if let Some(s) = l.borrow_mut().as_mut() {
                        s.regions.clear();
                    }
                });
                true
            })
        });
    }

    /// Run one payload on the next lane. `keep` (buffer owners) and a busy token stay on the
    /// calling agent thread until the lane completed the transfer, even if the returned
    /// future is dropped. `None`: the lane is gone (caller may fall back).
    pub(super) async fn execute(
        &self,
        rt: &AgentRuntime,
        payload: Payload,
        keep: Keepalive,
    ) -> Option<bool> {
        let lane = self.next.get() % self.threads.len();
        self.next.set(self.next.get().wrapping_add(1));
        let (tx, rx) = oneshot::channel::<bool>();
        self.threads[lane]
            .submit(move |lrt| {
                lrt.spawn_local(async move {
                    let ok = run_payload(payload).await;
                    let _ = tx.send(ok);
                });
            })
            .ok()?;
        let busy = rt.busy_guard();
        let waiter = rt.spawn_tracked(async move {
            let r = rx.await.ok();
            drop(busy);
            if r.is_none() {
                // A stopped lane cannot report the result of work it may have posted.
                std::mem::forget(keep);
                return std::future::pending().await;
            }
            drop(keep);
            r
        });
        waiter.await.ok().flatten()
    }

    fn shutdown_threads(threads: &[AgentThread]) {
        for t in threads {
            let _ = t.run_on_agent_thread(|_| {
                LANE.with(|l| l.borrow_mut().take());
            });
            t.shutdown();
        }
    }

    /// Drop the lane agents and join the threads (`close`: after registrations retired).
    pub(super) fn shutdown(&self) {
        Self::shutdown_threads(&self.threads);
    }
}

impl Drop for Lanes {
    fn drop(&mut self) {
        Self::shutdown_threads(&self.threads);
    }
}

fn setup_lane(rt: &AgentRuntime, name: &str, config: &LocalG3Config, lane: usize) -> bool {
    let label = format!("g3-lane-{lane}");
    let Some(agent) = create_posix_agent(name, config, ThreadSync::None) else {
        return false;
    };
    let ep = rt.add_nixl_agent(
        agent,
        NixlAsyncAgentConfig {
            poll_interval: config.polling_interval,
            xfer_labels: NixlXferLabels {
                agent: config.telemetry_agent.clone(),
                label,
                backend: "POSIX".into(),
            },
        },
    );
    LANE.with(|l| {
        *l.borrow_mut() = Some(LaneState {
            files: FxHashMap::default(),
            regions: FxHashMap::default(),
            ep,
            name: name.to_owned(),
        });
    });
    true
}

fn lane_register_file(fd: i32, len: usize) -> bool {
    LANE.with(|l| {
        let mut l = l.borrow_mut();
        let Some(s) = l.as_mut() else { return false };
        match s.ep.agent().register_memory(&FileRegion { fd, len }, None) {
            Ok(h) => {
                s.files.insert(fd, h);
                true
            }
            Err(e) => {
                tracing::error!(error = ?e, "g3: lane file registration failed");
                false
            }
        }
    })
}

fn lane_deregister_file(fd: i32) -> bool {
    LANE.with(|l| {
        let mut l = l.borrow_mut();
        let Some(s) = l.as_mut() else { return true };
        match s.files.get_mut(&fd) {
            None => true,
            Some(h) => match h.deregister() {
                Ok(()) => {
                    s.files.remove(&fd);
                    true
                }
                Err(e) => {
                    tracing::error!(error = ?e, "g3: lane file deregistration failed");
                    false
                }
            },
        }
    })
}

fn lane_register_region(id: u64, addr: usize, len: usize) -> bool {
    LANE.with(|l| {
        let mut l = l.borrow_mut();
        let Some(s) = l.as_mut() else { return false };
        match s
            .ep
            .agent()
            .register_memory(&DramRegion { addr, len }, None)
        {
            Ok(h) => {
                s.regions.insert(id, h);
                true
            }
            Err(e) => {
                tracing::error!(error = ?e, "g3: lane DRAM registration failed");
                false
            }
        }
    })
}

/// Create, post and await one request on this lane.
async fn run_payload(mut p: Payload) -> bool {
    p.stages.record(Stage::DiskQueue, p.queued_at, 0);
    // Records disk_payload also when the transfer fails.
    let mut payload = p.stages.scope(Stage::DiskPayload, p.bytes);
    if let (Some(queued), Some(started)) = (p.queued_at, crate::telemetry::start_timing()) {
        p.info.queue_wait_us = Some(started.saturating_duration_since(queued).as_micros() as i64);
    }
    let ok = run_payload_inner(&p).await;
    payload.finish();
    ok
}

async fn run_payload_inner(p: &Payload) -> bool {
    let (ep, name) =
        match LANE.with(|l| l.borrow().as_ref().map(|s| (s.ep.clone(), s.name.clone()))) {
            Some(x) => x,
            None => return false,
        };
    let (Ok(mut local), Ok(mut remote)) = (
        XferDescList::new(MemType::Dram),
        XferDescList::new(MemType::File),
    ) else {
        return false;
    };
    for &(addr, len) in &p.local {
        local.add_desc(addr, len, 0);
    }
    for &(off, len, fd) in &p.remote {
        remote.add_desc(off, len, fd);
    }
    let keep = Keepalive::new(());
    match ep
        .transfer_observed(p.op, &local, &remote, &name, keep, p.bytes, &p.info)
        .await
    {
        Ok(()) => true,
        Err(crate::nixl_rt::Error::CreateXfer(e)) => {
            tracing::warn!(error = ?e, "g3: lane create_xfer_req failed");
            false
        }
        Err(e) => {
            tracing::warn!(error = ?e, "g3: lane transfer failed");
            false
        }
    }
}
