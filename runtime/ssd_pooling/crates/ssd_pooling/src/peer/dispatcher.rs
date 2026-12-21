// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Server side of the peer requests: validation, then the task layer.
//!
//! [`super::control::Control`] is blind to the request kind: it hands the decoded message to
//! `PeerRequestDispatcher::accept`, which converts it to an owned `Accepted` request.
//! `Accepted::run` validates it (`INVALID_INPUT` otherwise), holds a busy unit while the
//! request is in service and hands native values to the [`PeerRequestHandler`] implemented
//! by the task layer; the result comes back as `ReplyParts` ready for the wire.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use super::wire::{Body, Opcode};
use crate::nixl_rt::BusyCounter;
use crate::peer::protocol::{
    DiskReport, PeerStatus, RemoteLoadReply, RemoteLoadRequest, DISK_STATS_BUDGET,
    MAX_LOAD_TIMEOUT, MAX_WIRE_BATCH_OBJECTS,
};
use crate::peer::protocol::{RemoteStoreReply, RemoteStoreRequest, MAX_STORE_TIMEOUT};
use crate::telemetry::{self, Context};
use crate::types::{valid_identity, ObjectIdentity, QueryStatus};

/// A boxed `!Send` future (everything runs on the agent thread).
pub type LocalFut<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Handler failure; the requester gets `IO_ERROR`.
pub type HandlerResult<T> = Result<T, String>;

/// The task layer's side of the peer requests. Requests arrive validated.
pub trait PeerRequestHandler {
    /// Presence of the (valid) identities, one status per identity in order.
    fn serve_exists(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>>;
    /// Remove the (valid) identities from the local disks and from the metadata (this
    /// agent's entry of the key's location set), one status per identity in order:
    /// `Success` removed, `NotFound` not held, `Error` not removed or not reported. The
    /// future resolves after the metadata update; its result is the delete's acknowledgement.
    fn serve_delete(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>>;
    /// The owner's own budget for loads (`store == false`) or stores (`store == true`), i.e.
    /// what is combined with the request's budget; `None` if unlimited.
    fn own_budget(&self, _store: bool) -> Option<std::time::Duration> {
        None
    }
    /// The space accounting of the local disks (empty without disks), sampled now. The
    /// default answers `IO_ERROR`: a handler without disks has nothing to report.
    fn serve_disk_stats(&self) -> LocalFut<'_, HandlerResult<DiskReport>> {
        Box::pin(async { Err("disk statistics are not supported by this handler".to_owned()) })
    }
    /// Write whole local values to the requester's memory.
    fn serve_load(
        &self,
        request: RemoteLoadRequest,
    ) -> LocalFut<'_, HandlerResult<RemoteLoadReply>>;
    /// Read whole values from the requester's memory and store them locally.
    fn serve_store(
        &self,
        request: RemoteStoreRequest,
    ) -> LocalFut<'_, HandlerResult<RemoteStoreReply>>;
}

fn valid_objects<'a>(objects: impl Iterator<Item = (&'a ObjectIdentity, u64, u64)>) -> bool {
    for (id, address, length) in objects {
        if !valid_identity(&id.0, &id.1)
            || address == 0
            || length == 0
            || length > isize::MAX as u64
            || length > (usize::MAX as u64) - address
        {
            return false;
        }
    }
    true
}

fn valid_load(r: &RemoteLoadRequest) -> bool {
    !r.requester.is_empty()
        && !r.objects.is_empty()
        && r.objects.len() <= MAX_WIRE_BATCH_OBJECTS
        && r.timeout.is_none_or(|t| t <= MAX_LOAD_TIMEOUT)
        && valid_objects(r.objects.iter().map(|o| (&o.identity, o.address, o.length)))
}

fn valid_store(r: &RemoteStoreRequest) -> bool {
    !r.requester.is_empty()
        && !r.objects.is_empty()
        && r.objects.len() <= MAX_WIRE_BATCH_OBJECTS
        && r.timeout.is_none_or(|t| t <= MAX_STORE_TIMEOUT)
        && valid_objects(r.objects.iter().map(|o| (&o.identity, o.address, o.length)))
}

/// The answer to a request, as the wire carries it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReplyParts {
    /// Whole-request status.
    pub(super) status: PeerStatus,
    /// Per-object results.
    pub(super) results: Vec<PeerStatus>,
    /// The disks of a DISK_STATS answer (`status` is then success); `None` for the others.
    pub(super) disks: Option<DiskReport>,
}

/// The owned form of a request, of any kind.
#[derive(Debug)]
enum Request {
    Load(RemoteLoadRequest),
    Store(RemoteStoreRequest),
    Exists(Vec<ObjectIdentity>, Context),
    Delete(Vec<ObjectIdentity>, Context),
    DiskStats(Context),
}

/// An admitted request in owned form, of any kind, together with the dispatcher that serves
/// it: the caller needs to know nothing but the answer's opcode, the deadline and `run`.
pub(super) struct Accepted {
    dispatcher: Rc<PeerRequestDispatcher>,
    request: Request,
}

impl Accepted {
    /// Opcode of the answer.
    pub(super) fn reply_opcode(&self) -> Opcode {
        match self.request {
            Request::Load(_) => Opcode::LoadReply,
            Request::Store(_) => Opcode::StoreReply,
            Request::Exists(..) => Opcode::ExistsReply,
            Request::Delete(..) => Opcode::DeleteReply,
            Request::DiskStats(_) => Opcode::DiskStatsReply,
        }
    }

    /// When the owner stops working on the request; `None` if it has no deadline.
    pub(super) fn deadline(&self) -> Option<tokio::time::Instant> {
        let d = &self.dispatcher;
        match &self.request {
            Request::Load(r) => d.owner_deadline(false, r.received, r.timeout),
            Request::Store(r) => d.owner_deadline(true, r.received, r.timeout),
            Request::Exists(..) | Request::Delete(..) => None,
            Request::DiskStats(_) => Some(tokio::time::Instant::now() + DISK_STATS_BUDGET),
        }
    }

    /// Validate and serve. A handler failure is answered `IO_ERROR`.
    pub(super) async fn run(self) -> ReplyParts {
        let d = self.dispatcher;
        let res = match self.request {
            Request::Load(r) => d.serve_load(r).await.map(|r| ReplyParts {
                status: r.status,
                results: r.results,
                disks: None,
            }),
            Request::Store(r) => d.serve_store(r).await.map(|r| ReplyParts {
                status: r.status,
                results: r.results,
                disks: None,
            }),
            Request::Exists(ids, trace) => d.serve_exists(ids, trace).await.map(|r| ReplyParts {
                status: r.status,
                results: r.results,
                disks: None,
            }),
            Request::DiskStats(trace) => d.serve_disk_stats(trace).await.map(|report| ReplyParts {
                status: PeerStatus::Success,
                results: Vec::new(),
                disks: Some(report),
            }),
            Request::Delete(ids, trace) => d.serve_delete(ids, trace).await.map(|r| ReplyParts {
                status: r.status,
                results: r.results,
                disks: None,
            }),
        };
        res.unwrap_or_else(|e| {
            tracing::warn!("NIXL peer request failed: {e}");
            ReplyParts {
                status: PeerStatus::IoError,
                results: Vec::new(),
                disks: None,
            }
        })
    }
}

fn peer_status_of(s: QueryStatus) -> PeerStatus {
    match s {
        QueryStatus::Success => PeerStatus::Success,
        QueryStatus::NotFound => PeerStatus::NotFound,
        QueryStatus::Error => PeerStatus::IoError,
        QueryStatus::FragmentationFull | QueryStatus::CapacityFull => PeerStatus::IoError,
    }
}

/// Validating front of a [`PeerRequestHandler`].
pub struct PeerRequestDispatcher {
    handler: Rc<dyn PeerRequestHandler>,
    busy: BusyCounter,
}

impl PeerRequestDispatcher {
    /// `busy` counts each request in service as outstanding work.
    pub fn new(handler: Rc<dyn PeerRequestHandler>, busy: BusyCounter) -> Self {
        Self { handler, busy }
    }

    /// Owner deadline of a request received at `received` with the offered `timeout`.
    fn owner_deadline(
        &self,
        store: bool,
        received: Option<tokio::time::Instant>,
        timeout: Option<std::time::Duration>,
    ) -> Option<tokio::time::Instant> {
        crate::peer::protocol::owner_deadline(received, timeout, self.handler.own_budget(store))
    }

    /// Take a LOAD/STORE/EXISTS/DISK_STATS request received from `sender` (the transport's name of
    /// the requester) as an owned request; `None` for any other message.
    pub(super) fn accept(self: &Rc<Self>, sender: &str, body: Body<'_>) -> Option<Accepted> {
        let request = match body {
            Body::LoadBatch(v) => Request::Load(v.to_load_request(sender)),
            Body::StoreBatch(v) => Request::Store(v.to_store_request(sender)),
            Body::ExistsBatch(v) => Request::Exists(v.to_identities(), v.trace),
            Body::DeleteBatch(v) => Request::Delete(v.to_identities(), v.trace),
            Body::DiskStats(v) => Request::DiskStats(v.trace),
            _ => return None,
        };
        Some(Accepted {
            dispatcher: self.clone(),
            request,
        })
    }

    fn guard(&self) -> crate::nixl_rt::BusyGuard {
        self.busy.guard()
    }

    /// LOAD_BATCH: nonempty wire-sized batch of valid objects, else `INVALID_INPUT`.
    pub(super) async fn serve_load(
        &self,
        request: RemoteLoadRequest,
    ) -> HandlerResult<RemoteLoadReply> {
        if !valid_load(&request) {
            return Ok(RemoteLoadReply {
                status: PeerStatus::InvalidInput,
                results: Vec::new(),
            });
        }
        let _busy = self.guard();
        self.handler.serve_load(request).await
    }

    /// EXISTS_BATCH: more identities than the wire count allows -> `INVALID_INPUT`.
    /// Invalid identities get `INVALID_INPUT` individually; the others are checked.
    pub(super) async fn serve_exists(
        &self,
        ids: Vec<ObjectIdentity>,
        trace: Context,
    ) -> HandlerResult<RemoteLoadReply> {
        let _serve = telemetry::server_span("nixl.ssd_pooling.serve_exists", &trace, || {
            vec![telemetry::attr("objects", ids.len())]
        });
        if ids.len() > MAX_WIRE_BATCH_OBJECTS {
            return Ok(RemoteLoadReply {
                status: PeerStatus::InvalidInput,
                results: Vec::new(),
            });
        }
        let mut results = vec![PeerStatus::InvalidInput; ids.len()];
        let mut positions = Vec::new();
        let mut valid = Vec::new();
        for (i, id) in ids.into_iter().enumerate() {
            if valid_identity(&id.0, &id.1) {
                positions.push(i);
                valid.push(id);
            }
        }
        let _busy = self.guard();
        let statuses = self.handler.serve_exists(valid).await?;
        if statuses.len() != positions.len() {
            return Err("exists handler returned a wrong number of statuses".into());
        }
        for (pos, s) in positions.into_iter().zip(statuses) {
            results[pos] = peer_status_of(s);
        }
        Ok(RemoteLoadReply {
            status: PeerStatus::Success,
            results,
        })
    }

    /// DELETE_BATCH: validated like exists (a batch above the wire count is `INVALID_INPUT`,
    /// an invalid identity is answered `INVALID_INPUT` on its own and nothing is deleted for
    /// it); the valid identities are deleted and the reply follows the metadata update.
    pub(super) async fn serve_delete(
        &self,
        ids: Vec<ObjectIdentity>,
        trace: Context,
    ) -> HandlerResult<RemoteLoadReply> {
        let _serve = telemetry::server_span("nixl.ssd_pooling.serve_delete", &trace, || {
            vec![telemetry::attr("objects", ids.len())]
        });
        if ids.len() > MAX_WIRE_BATCH_OBJECTS {
            return Ok(RemoteLoadReply {
                status: PeerStatus::InvalidInput,
                results: Vec::new(),
            });
        }
        let mut results = vec![PeerStatus::InvalidInput; ids.len()];
        let mut positions = Vec::new();
        let mut valid = Vec::new();
        for (i, id) in ids.into_iter().enumerate() {
            if valid_identity(&id.0, &id.1) {
                positions.push(i);
                valid.push(id);
            }
        }
        if valid.is_empty() {
            return Ok(RemoteLoadReply {
                status: PeerStatus::Success,
                results,
            });
        }
        let _busy = self.guard();
        let statuses = self.handler.serve_delete(valid).await?;
        if statuses.len() != positions.len() {
            return Err("delete handler returned a wrong number of statuses".into());
        }
        for (pos, s) in positions.into_iter().zip(statuses) {
            results[pos] = peer_status_of(s);
        }
        Ok(RemoteLoadReply {
            status: PeerStatus::Success,
            results,
        })
    }

    /// DISK_STATS: the handler's report; it needs no validation.
    pub(super) async fn serve_disk_stats(&self, trace: Context) -> HandlerResult<DiskReport> {
        let _serve = telemetry::server_span("nixl.ssd_pooling.serve_disk_stats", &trace, Vec::new);
        let _busy = self.guard();
        self.handler.serve_disk_stats().await
    }

    /// STORE_BATCH: validated like loads.
    pub(super) async fn serve_store(
        &self,
        request: RemoteStoreRequest,
    ) -> HandlerResult<RemoteStoreReply> {
        if !valid_store(&request) {
            return Ok(RemoteStoreReply {
                status: PeerStatus::InvalidInput,
                results: Vec::new(),
            });
        }
        let _busy = self.guard();
        self.handler.serve_store(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peer::protocol::RemoteLoadObject;
    use std::time::Duration;

    struct Echo;
    impl PeerRequestHandler for Echo {
        fn serve_exists(
            &self,
            ids: Vec<ObjectIdentity>,
        ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
            Box::pin(async move {
                Ok(ids
                    .iter()
                    .map(|i| {
                        if i.1 == b"here" {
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
                Ok(ids
                    .iter()
                    .map(|i| {
                        if i.1 == b"here" {
                            QueryStatus::Success
                        } else {
                            QueryStatus::NotFound
                        }
                    })
                    .collect())
            })
        }
        fn serve_load(&self, r: RemoteLoadRequest) -> LocalFut<'_, HandlerResult<RemoteLoadReply>> {
            Box::pin(async move {
                Ok(RemoteLoadReply {
                    status: PeerStatus::Success,
                    results: vec![PeerStatus::Success; r.objects.len()],
                })
            })
        }
        fn serve_store(
            &self,
            _r: RemoteStoreRequest,
        ) -> LocalFut<'_, HandlerResult<RemoteStoreReply>> {
            Box::pin(async { Err("boom".to_string()) })
        }
    }

    fn obj(key: &[u8], address: u64, length: u64) -> RemoteLoadObject {
        RemoteLoadObject {
            identity: ("ns".into(), key.to_vec()),
            address,
            length,
            parent_span: [0; 8],
        }
    }

    fn block_on<F: Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    #[test]
    fn load_validation() {
        let d = PeerRequestDispatcher::new(Rc::new(Echo), BusyCounter::default());
        let mk = |objects| RemoteLoadRequest {
            requester: "r".into(),
            objects,
            timeout: None,
            trace: Context::default(),
            received: None,
        };
        let st = |r: RemoteLoadRequest| block_on(d.serve_load(r)).unwrap().status;
        assert_eq!(st(mk(vec![obj(b"k", 4096, 10)])), PeerStatus::Success);
        assert_eq!(st(mk(vec![])), PeerStatus::InvalidInput);
        assert_eq!(st(mk(vec![obj(b"k", 0, 10)])), PeerStatus::InvalidInput);
        assert_eq!(st(mk(vec![obj(b"k", 8, 0)])), PeerStatus::InvalidInput);
        assert_eq!(st(mk(vec![obj(b"", 8, 1)])), PeerStatus::InvalidInput);
        assert_eq!(
            st(mk(vec![obj(b"k", u64::MAX, 2)])),
            PeerStatus::InvalidInput
        );
        assert_eq!(
            st(mk(vec![obj(b"k", 8, isize::MAX as u64 + 1)])),
            PeerStatus::InvalidInput
        );
        assert_eq!(
            st(mk(vec![obj(b"k", 8, u64::MAX - 1)])),
            PeerStatus::InvalidInput
        );
        assert_eq!(
            st(mk(vec![obj(b"k", 8, 1); MAX_WIRE_BATCH_OBJECTS + 1])),
            PeerStatus::InvalidInput
        );
        let mut r = mk(vec![obj(b"k", 8, 1)]);
        r.timeout = Some(MAX_LOAD_TIMEOUT + Duration::from_millis(1));
        assert_eq!(st(r), PeerStatus::InvalidInput);
        let mut r = mk(vec![obj(b"k", 8, 1)]);
        r.requester.clear();
        assert_eq!(st(r), PeerStatus::InvalidInput);
    }

    #[test]
    fn exists_mixes_valid_and_invalid() {
        let d = PeerRequestDispatcher::new(Rc::new(Echo), BusyCounter::default());
        let ids = vec![
            ("ns".to_string(), b"here".to_vec()),
            ("bad ns!".to_string(), b"k".to_vec()),
            ("ns".to_string(), b"gone".to_vec()),
        ];
        let r = block_on(d.serve_exists(ids, Context::default())).unwrap();
        assert_eq!(r.status, PeerStatus::Success);
        assert_eq!(
            r.results,
            vec![
                PeerStatus::Success,
                PeerStatus::InvalidInput,
                PeerStatus::NotFound
            ]
        );
        let many = vec![("ns".to_string(), b"k".to_vec()); MAX_WIRE_BATCH_OBJECTS + 1];
        assert_eq!(
            block_on(d.serve_exists(many, Context::default()))
                .unwrap()
                .status,
            PeerStatus::InvalidInput
        );
    }

    #[test]
    fn delete_mixes_valid_and_invalid() {
        let d = PeerRequestDispatcher::new(Rc::new(Echo), BusyCounter::default());
        let ids = vec![
            ("ns".to_string(), b"here".to_vec()),
            ("ns".to_string(), Vec::new()),
            ("ns".to_string(), b"gone".to_vec()),
        ];
        let r = block_on(d.serve_delete(ids, Context::default())).unwrap();
        assert_eq!(r.status, PeerStatus::Success);
        assert_eq!(
            r.results,
            vec![
                PeerStatus::Success,
                PeerStatus::InvalidInput,
                PeerStatus::NotFound
            ]
        );
        let many = vec![("ns".to_string(), b"k".to_vec()); MAX_WIRE_BATCH_OBJECTS + 1];
        assert_eq!(
            block_on(d.serve_delete(many, Context::default()))
                .unwrap()
                .status,
            PeerStatus::InvalidInput
        );
    }

    #[test]
    fn accepted_requests_run_to_reply_parts() {
        let d = Rc::new(PeerRequestDispatcher::new(
            Rc::new(Echo),
            BusyCounter::default(),
        ));
        let accepted = |request| Accepted {
            dispatcher: d.clone(),
            request,
        };
        let exists = accepted(Request::Exists(
            vec![("ns".into(), b"here".to_vec())],
            Context::default(),
        ));
        let delete = accepted(Request::Delete(
            vec![("ns".into(), b"here".to_vec())],
            Context::default(),
        ));
        assert_eq!(delete.reply_opcode(), Opcode::DeleteReply);
        assert_eq!(delete.deadline(), None);
        assert_eq!(block_on(delete.run()).results, vec![PeerStatus::Success]);
        assert_eq!(exists.reply_opcode(), Opcode::ExistsReply);
        assert_eq!(exists.deadline(), None);
        let parts = block_on(exists.run());
        assert_eq!(parts.status, PeerStatus::Success);
        assert_eq!(parts.results, vec![PeerStatus::Success]);
        // Only batch requests are accepted.
        assert!(d.accept("r", Body::Ping).is_none());
        assert!(d.accept("r", Body::Pong).is_none());
        // A failing handler is answered IO_ERROR without results.
        let store = accepted(Request::Store(RemoteStoreRequest {
            requester: "r".into(),
            objects: vec![crate::peer::protocol::RemoteStoreObject {
                identity: ("ns".into(), b"k".to_vec()),
                address: 8,
                length: 1,
                parent_span: [0; 8],
            }],
            timeout: None,
            trace: Context::default(),
            received: None,
        }));
        assert_eq!(store.reply_opcode(), Opcode::StoreReply);
        let parts = block_on(store.run());
        assert_eq!(parts.status, PeerStatus::IoError);
        assert!(parts.results.is_empty());
    }

    /// A handler that reports one empty disk list at a fixed time.
    struct Reporter;
    impl PeerRequestHandler for Reporter {
        fn serve_delete(
            &self,
            _: Vec<ObjectIdentity>,
        ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
            Box::pin(async { Ok(Vec::new()) })
        }
        fn serve_exists(
            &self,
            _: Vec<ObjectIdentity>,
        ) -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> {
            Box::pin(async { Ok(Vec::new()) })
        }
        fn serve_load(&self, _: RemoteLoadRequest) -> LocalFut<'_, HandlerResult<RemoteLoadReply>> {
            Box::pin(async { Err(String::new()) })
        }
        fn serve_store(
            &self,
            _: RemoteStoreRequest,
        ) -> LocalFut<'_, HandlerResult<RemoteStoreReply>> {
            Box::pin(async { Err(String::new()) })
        }
        fn serve_disk_stats(&self) -> LocalFut<'_, HandlerResult<DiskReport>> {
            Box::pin(async {
                Ok(DiskReport {
                    sampled_at_ms: 42,
                    disks: Vec::new(),
                })
            })
        }
    }

    #[test]
    fn disk_stats_is_served_by_the_handler_or_answered_io_error() {
        let serve = |handler: Rc<dyn PeerRequestHandler>| {
            let d = Rc::new(PeerRequestDispatcher::new(handler, BusyCounter::default()));
            let accepted = Accepted {
                dispatcher: d,
                request: Request::DiskStats(Context::default()),
            };
            assert_eq!(accepted.reply_opcode(), Opcode::DiskStatsReply);
            assert!(accepted.deadline().is_some());
            block_on(accepted.run())
        };
        let parts = serve(Rc::new(Reporter));
        assert_eq!(parts.status, PeerStatus::Success);
        assert_eq!(parts.disks.map(|r| r.sampled_at_ms), Some(42));
        // A handler without disk support keeps the default.
        let parts = serve(Rc::new(Echo));
        assert_eq!(parts.status, PeerStatus::IoError);
        assert_eq!(parts.disks, None);
    }

    #[test]
    fn handler_errors_propagate() {
        let d = PeerRequestDispatcher::new(Rc::new(Echo), BusyCounter::default());
        let r = RemoteStoreRequest {
            requester: "r".into(),
            objects: vec![crate::peer::protocol::RemoteStoreObject {
                identity: ("ns".into(), b"k".to_vec()),
                address: 8,
                length: 1,
                parent_span: [0; 8],
            }],
            timeout: None,
            trace: Context::default(),
            received: None,
        };
        assert!(block_on(d.serve_store(r)).is_err());
    }
}
