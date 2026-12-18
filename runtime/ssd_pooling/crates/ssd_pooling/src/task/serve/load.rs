// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Owner side of a peer load (`LOAD_BATCH`).
//!
//! Locate the keys in the local G3, read them into one `SERVE` staging slot in pipeline groups
//! (one G3 batch per group) and write each group to the requester with one UCX request as soon
//! as it is read, while the other groups are still being read from disk.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;
use tokio::time::Instant;

use super::common::{has_duplicates, key_of, Served};
use super::numa::plan_staging;
use crate::g3::local_g3::{LocalG3, LocalStorage, Transfer};
use crate::g3::types::{DeviceId, Key, RegistrationToken, Status};
use crate::peer::protocol::{
    owner_budget, owner_deadline, PeerStatus, RemoteLoadReply, RemoteLoadRequest,
};
use crate::staging::pool::{padded, Slot, StagingPool};
use crate::telemetry::StagingUse;
use crate::telemetry::{
    self, attr, child_span, Context, Detail, SsdPoolingMetrics, Stage, StageMetrics, Volume,
    XferTraceInfo,
};
use crate::transport::{RemoteTransfer, RemoteWrite, TransferDirectory};
use futures_util::future::join_all;

/// Called with the keys of successfully served objects (LRU touch).
pub(crate) type TouchHook = Rc<dyn Fn(&[Key])>;

/// Default owner pipeline group size.
pub const DEFAULT_PIPELINE_GROUP_BYTES: u64 = 64 << 20;

/// Configuration of the owner side of loads.
#[derive(Clone, Debug)]
pub struct RemoteLoadServerConfig {
    /// The agent's own load timeout; the owner budget is `min(request.timeout, timeout / 3)`.
    pub load_timeout: Option<Duration>,
    /// Cumulative padded bytes after which a pipeline group is closed.
    pub pipeline_group_bytes: u64,
    /// Token of the staging pool registered with the local G3.
    pub staging_registration: RegistrationToken,
    /// Pipeline stage metrics (`owner_slot_wait`, `owner_read_await`, `owner_write_await`).
    pub stages: StageMetrics,
    /// Agent-level metrics (volume of served requests).
    pub metrics: SsdPoolingMetrics,
}

impl Default for RemoteLoadServerConfig {
    /// The defaults of `AgentConfig`: 30 s load timeout, 64 MiB pipeline groups, no staging
    /// registration, metrics off.
    fn default() -> Self {
        Self {
            load_timeout: Some(Duration::from_millis(30_000)),
            pipeline_group_bytes: DEFAULT_PIPELINE_GROUP_BYTES,
            staging_registration: RegistrationToken::default(),
            stages: StageMetrics::default(),
            metrics: SsdPoolingMetrics::default(),
        }
    }
}

/// Owner-side load server. Cheap to clone.
#[derive(Clone)]
pub struct RemoteLoadServer(Rc<Inner>);

struct Inner {
    g3: Rc<LocalG3>,
    staging: StagingPool,
    transfer: RemoteTransfer,
    directory: Rc<dyn TransferDirectory>,
    config: RemoteLoadServerConfig,
    touch: Option<TouchHook>,
}

fn reply(status: PeerStatus) -> RemoteLoadReply {
    RemoteLoadReply {
        status,
        results: Vec::new(),
    }
}

/// Everything the concurrently running groups share.
struct Ctx<'a> {
    requester: &'a str,
    metadata: crate::types::TransferMetadata,
    req: &'a RemoteLoadRequest,
    slot: &'a Slot,
    base: usize,
    deadline: Option<Instant>,
    keys: RefCell<Vec<Key>>,
    devices: &'a [DeviceId],
    offsets: &'a [u64],
    found: &'a [usize],
    results: RefCell<Vec<PeerStatus>>,
    /// The `nixl.ssd_pooling.serve_load` span (invalid: not traced).
    trace: Context,
}

impl RemoteLoadServer {
    /// Build the server.
    pub fn new(
        g3: Rc<LocalG3>,
        staging: StagingPool,
        transfer: RemoteTransfer,
        directory: Rc<dyn TransferDirectory>,
        config: RemoteLoadServerConfig,
        touch: Option<TouchHook>,
    ) -> Self {
        Self(Rc::new(Inner {
            g3,
            staging,
            transfer,
            directory,
            config,
            touch,
        }))
    }

    /// The owner's own budget (`load_timeout / 3`), if any.
    #[doc(hidden)] // test support
    pub fn own_budget(&self) -> Option<Duration> {
        self.0.config.load_timeout.map(owner_budget)
    }

    /// Serve one validated `LOAD_BATCH` below its `nixl.ssd_pooling.serve_load` SERVER span and count
    /// the delivered volume.
    pub async fn serve(&self, req: RemoteLoadRequest) -> RemoteLoadReply {
        let served = Served::new(
            &self.0.config.metrics,
            Volume::ServeLoad,
            &req.requester,
            req.objects.iter().map(|o| o.length),
        );
        let serve = telemetry::server_span("nixl.ssd_pooling.serve_load", &req.trace, || {
            vec![
                attr("requester", req.requester.as_str()),
                attr("objects", req.objects.len()),
            ]
        });
        let reply = self.serve_traced(req, serve.context()).await;
        drop(serve);
        served.count(reply.status, &reply.results);
        reply
    }

    async fn serve_traced(&self, req: RemoteLoadRequest, trace: Context) -> RemoteLoadReply {
        let inner = &*self.0;
        let n = req.objects.len();
        let slot_bytes = inner.staging.slot_bytes();
        if n == 0 || has_duplicates(req.objects.iter().map(|o| &o.identity)) {
            return reply(PeerStatus::InvalidInput);
        }
        let numa = inner.staging.numa_layout();
        let mut total = 0u64;
        for o in &req.objects {
            let p = padded(o.length);
            total = total.saturating_add(p);
            if p > slot_bytes {
                return reply(PeerStatus::StagingNoSpace);
            }
        }
        if !numa.enabled() && total > slot_bytes {
            return reply(PeerStatus::StagingNoSpace);
        }
        // The owner deadline counts from the receipt of the request, not from now.
        let deadline = owner_deadline(
            req.received,
            req.timeout,
            inner.config.load_timeout.map(owner_budget),
        );

        // Locate; the first device holding a key serves it.
        let mut keys = Vec::with_capacity(n);
        let mut results = vec![PeerStatus::NotFound; n];
        for (i, o) in req.objects.iter().enumerate() {
            match key_of(&o.identity) {
                Some(k) => keys.push(k),
                None => {
                    results[i] = PeerStatus::InvalidInput;
                    keys.push(Key::default());
                }
            }
        }
        let mut lookup = telemetry::index_lookup_span(&trace, n);
        let located = inner.g3.locate(&keys);
        let mut found = Vec::new();
        let mut devices = Vec::new();
        for (i, devs) in located.iter().enumerate() {
            if results[i] == PeerStatus::NotFound {
                if let Some(&d) = devs.first() {
                    found.push(i);
                    devices.push(d);
                }
            }
        }
        lookup.set_int("located", found.len() as i64);
        lookup.end();
        if found.is_empty() {
            return RemoteLoadReply {
                status: PeerStatus::Success,
                results,
            };
        }
        let specs: Vec<(DeviceId, u64)> = found
            .iter()
            .zip(&devices)
            .map(|(&i, &d)| (d, req.objects[i].length))
            .collect();
        let Some(plan) = plan_staging(numa, slot_bytes, inner.config.pipeline_group_bytes, &specs)
        else {
            return reply(PeerStatus::StagingNoSpace);
        };
        let fail_found = |results: &mut Vec<PeerStatus>, st: PeerStatus| {
            for &i in &found {
                results[i] = st;
            }
        };
        let Some(metadata) = inner.directory.peer_metadata(&req.requester) else {
            fail_found(&mut results, PeerStatus::IoError);
            return RemoteLoadReply {
                status: PeerStatus::Success,
                results,
            };
        };
        // Expired before any transfer: nothing was posted, answer Timeout per object.
        if deadline.is_some_and(|d| Instant::now() >= d) {
            fail_found(&mut results, PeerStatus::Timeout);
            return RemoteLoadReply {
                status: PeerStatus::Success,
                results,
            };
        }
        let mut staging_wait = inner.config.stages.scope(Stage::OwnerSlot, 0);
        let mut acquire = child_span(
            Detail::Chunk,
            "staging.acquire",
            &trace,
            || vec![attr("use", "SERVE")],
            None,
        );
        let acquired = inner.staging.acquire(StagingUse::Serve, deadline).await;
        staging_wait.finish();
        acquire.set_str("outcome", if acquired.is_ok() { "ok" } else { "timeout" });
        acquire.end();
        let slot = match acquired {
            Ok(s) => s,
            Err(_) => {
                fail_found(&mut results, PeerStatus::Timeout);
                return RemoteLoadReply {
                    status: PeerStatus::Success,
                    results,
                };
            }
        };
        // Found objects are IO_ERROR until their group read and write succeeded.
        fail_found(&mut results, PeerStatus::IoError);
        let ctx = Ctx {
            requester: &req.requester,
            metadata,
            req: &req,
            slot: &slot,
            base: slot.data() as usize,
            deadline,
            keys: RefCell::new(keys),
            devices: &devices,
            offsets: &plan.offsets,
            found: &found,
            results: RefCell::new(results),
            trace,
        };
        let futs: Vec<Pin<Box<dyn Future<Output = ()> + '_>>> = plan
            .groups
            .iter()
            .enumerate()
            .map(|(index, g)| {
                Box::pin(self.serve_group(&ctx, g, index)) as Pin<Box<dyn Future<Output = ()> + '_>>
            })
            .collect();
        join_all(futs).await;
        let results = ctx.results.into_inner();
        drop(slot);
        RemoteLoadReply {
            status: PeerStatus::Success,
            results,
        }
    }

    /// Read `group` (indices into the found list) into the slot, then write it to the requester.
    async fn serve_group(&self, ctx: &Ctx<'_>, group: &[usize], index: usize) {
        let inner = &*self.0;
        let span = child_span(
            Detail::Chunk,
            "group",
            &ctx.trace,
            || {
                vec![
                    attr("index", index),
                    attr("objects", group.len()),
                    attr(
                        "bytes",
                        telemetry::sum_bytes(group.iter().map(|&j| ctx.found[j]), |i| {
                            ctx.req.objects[i].length
                        }),
                    ),
                ]
            },
            None,
        );
        let group_ctx = span.context();
        let touch = inner.touch.is_some();
        let mut touched = Vec::new();
        let read_span = child_span(
            Detail::Chunk,
            "ssd_to_staging",
            &group_ctx,
            || vec![attr("items", group.len())],
            None,
        );
        let read_ctx = read_span.context();
        let transfers: Vec<Transfer> = {
            let mut keys = ctx.keys.borrow_mut();
            group
                .iter()
                .map(|&j| {
                    let i = ctx.found[j];
                    let identity = std::mem::take(&mut keys[i]);
                    if touch {
                        touched.push(identity.clone());
                    }
                    Transfer {
                        identity,
                        device_id: ctx.devices[j],
                        registration: inner.config.staging_registration,
                        address: ctx.base + ctx.offsets[j] as usize,
                        logical_bytes: ctx.req.objects[i].length,
                        trace: read_ctx,
                        key_trace: telemetry::remote_key_context(
                            &ctx.req.trace,
                            ctx.req.objects[i].parent_span,
                        ),
                        key_span: "key.ssd_to_staging",
                    }
                })
                .collect()
        };
        let mut read_stage = inner.config.stages.scope(Stage::OwnerRead, 0);
        let slot_guard = super::common::NativeSlotGuard::new(ctx.slot);
        let batch = inner.g3.load(transfers).await;
        slot_guard.settle();
        read_stage.finish();
        drop(read_span);
        // Per-item answers count whatever the batch status: items read before a failure arrived.
        let ok = batch.items.len() == group.len();
        let mut writes = Vec::with_capacity(group.len());
        let mut written = Vec::with_capacity(group.len());
        let expired = ctx.deadline.is_some_and(|d| Instant::now() >= d);
        {
            let mut results = ctx.results.borrow_mut();
            for (k, &j) in group.iter().enumerate() {
                let i = ctx.found[j];
                let st = if ok { batch.items[k] } else { Status::IoError };
                results[i] = match st {
                    Status::Success if expired => PeerStatus::Timeout,
                    Status::Success => {
                        let o = &ctx.req.objects[i];
                        writes.push(RemoteWrite {
                            source: (ctx.base + ctx.offsets[j] as usize) as u64,
                            destination: o.address,
                            length: o.length,
                        });
                        written.push(k);
                        PeerStatus::Success
                    }
                    Status::NotFound => PeerStatus::NotFound,
                    _ => PeerStatus::IoError,
                };
            }
        }
        if writes.is_empty() {
            return;
        }
        // The requester may have restarted during the staging wait / disk reads: its metadata
        // captured earlier then names the dead incarnation and must not be imported again.
        let current = inner
            .directory
            .peer_metadata(ctx.requester)
            .is_some_and(|m| m.backend == ctx.metadata.backend && m.blob == ctx.metadata.blob);
        let write_span = child_span(
            Detail::Chunk,
            "staging_to_network",
            &group_ctx,
            || {
                vec![
                    attr("items", writes.len()),
                    attr("bytes", telemetry::sum_bytes(writes.iter(), |w| w.length)),
                ]
            },
            None,
        );
        // Each written object's requester span gets a `key.staging_to_network` that shares
        // the timing of the UCX request.
        let mut info = XferTraceInfo::with_parent(write_span.context());
        info.key_span_name = "key.staging_to_network";
        for &k in &written {
            let key = telemetry::remote_key_context(
                &ctx.req.trace,
                ctx.req.objects[ctx.found[group[k]]].parent_span,
            );
            if key.valid() {
                info.keys.push(key);
            }
        }
        let mut write_stage = inner.config.stages.scope(Stage::OwnerWrite, 0);
        let sent = current
            && inner
                .transfer
                .write_pinned(
                    ctx.requester,
                    &ctx.metadata,
                    &writes,
                    ctx.slot.keepalive(),
                    ctx.deadline.map(tokio::time::Instant::into_std),
                    info,
                )
                .await;
        write_stage.finish();
        drop(write_span);
        if !sent {
            let late = ctx.deadline.is_some_and(|d| Instant::now() >= d);
            let mut results = ctx.results.borrow_mut();
            for &k in &written {
                results[ctx.found[group[k]]] = if late {
                    PeerStatus::Timeout
                } else {
                    PeerStatus::IoError
                };
            }
        } else if let Some(hook) = &inner.touch {
            let ok_keys: Vec<Key> = written.iter().map(|&k| touched[k].clone()).collect();
            hook(&ok_keys);
        }
    }
}
