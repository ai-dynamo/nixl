// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Handle table and batch operation state.
//!
//! Concurrency design. Python calls `poll()` in tight loops from arbitrary threads while the
//! agent thread publishes results. Instead of one global mutex, the handle
//! map is an `RwLock<FxHashMap<handle, Arc<Operation>>>` and each operation keeps its status in
//! an `AtomicU8`: `poll` takes the read lock for one hash lookup, clones nothing and reads an
//! atomic, so concurrent pollers never exclude each other and are never blocked by result
//! publication (which only locks that one operation's `Mutex`, not the map). Only
//! admit/release (map insert/remove) take the write lock, with a constant-time critical
//! section. Results are written before the status is released (`Release`/`Acquire`), so a
//! thread that observes a terminal status sees complete results.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use rustc_hash::FxHasher;

use crate::error::{Error, Result};
use crate::nixl_rt::BusyGuard;
use crate::telemetry::{
    self, attr, sum_bytes, BatchOp, Context, Span, SpanKind, SsdPoolingMetrics, SsdPoolingTimer,
};
use crate::types::{
    BatchResult, ObjectDescriptor, ObjectIdentity, ObjectResult, TerminalStatus, TransferHandle,
    TransferStatus,
};

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Per-object results of a batch, in submission order.
pub(super) type ObjectResults = Vec<(ObjectIdentity, ObjectResult)>;

fn encode(s: TransferStatus) -> u8 {
    match s {
        TransferStatus::InProg => 0,
        TransferStatus::Success => 1,
        TransferStatus::NotFound => 2,
        TransferStatus::Error => 3,
    }
}

fn decode(v: u8) -> TransferStatus {
    match v {
        0 => TransferStatus::InProg,
        1 => TransferStatus::Success,
        2 => TransferStatus::NotFound,
        _ => TransferStatus::Error,
    }
}

fn terminal(s: TransferStatus) -> TerminalStatus {
    match s {
        TransferStatus::Success => TerminalStatus::Success,
        TransferStatus::NotFound => TerminalStatus::NotFound,
        // IN_PROG never reaches here (callers check).
        TransferStatus::Error | TransferStatus::InProg => TerminalStatus::Error,
    }
}

/// Fold of statuses: ERROR > NOT_FOUND > SUCCESS.
fn combine_status(a: TerminalStatus, b: TerminalStatus) -> TerminalStatus {
    use TerminalStatus::*;
    match (a, b) {
        (Error, _) | (_, Error) => Error,
        (FragmentationFull | CapacityFull, _) | (_, FragmentationFull | CapacityFull) => Error,
        (NotFound, _) | (_, NotFound) => NotFound,
        _ => Success,
    }
}

/// Batch status of per-object results (SUCCESS for an empty set).
pub(super) fn fold_results(results: &[(ObjectIdentity, ObjectResult)]) -> TransferStatus {
    match results.iter().fold(TerminalStatus::Success, |acc, (_, r)| {
        combine_status(acc, r.status)
    }) {
        TerminalStatus::Success => TransferStatus::Success,
        TerminalStatus::NotFound => TransferStatus::NotFound,
        TerminalStatus::Error
        | TerminalStatus::FragmentationFull
        | TerminalStatus::CapacityFull => TransferStatus::Error,
    }
}

#[derive(Default)]
struct OpInner {
    results: ObjectResults,
    reservation: Option<u64>,
    busy: Option<BusyGuard>,
    /// Root span `nixl.ssd_pooling.batch_*`: started at admission, ended when the result is
    /// published. Its context goes to the tasks.
    trace: Span,
    /// `nixl.ssd_pooling.batch.duration`: the sample from admission to the result.
    duration: SsdPoolingTimer,
    /// The root span has ended and the duration is recorded.
    finished: bool,
}

impl OpInner {
    /// Record the final status on the root span and end it; once only, so every path may
    /// call it. `None` = abandoned (no duration sample).
    fn finish(&mut self, status: Option<TransferStatus>) {
        if self.finished {
            return;
        }
        self.finished = true;
        match status {
            Some(s) => {
                self.duration.set_outcome(s.as_str());
                self.duration.finish();
                self.trace.finish(s.as_str(), s == TransferStatus::Error);
            }
            None => {
                self.duration.finish();
                self.trace.add_event("abandoned");
                self.trace.finish("abandoned", true);
            }
        }
    }
}

impl Drop for Operation {
    /// An operation dropped before it was published (a failed start, a stopped loop) ends its
    /// root span with the event "abandoned".
    fn drop(&mut self) {
        self.inner
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .finish(None);
    }
}

/// One admitted batch. Shared between the handle table and the task that completes it.
pub(super) struct Operation {
    status: AtomicU8,
    canceled: AtomicBool,
    quarantined: AtomicBool,
    store: bool,
    inner: Mutex<OpInner>,
}

impl Operation {
    /// New IN_PROG operation. `store` marks store sources (may overlap other stores);
    /// `busy` is the outstanding-work token held until the result is published.
    pub(super) fn new(store: bool, busy: Option<BusyGuard>) -> Self {
        Self {
            status: AtomicU8::new(encode(TransferStatus::InProg)),
            canceled: AtomicBool::new(false),
            quarantined: AtomicBool::new(false),
            store,
            inner: Mutex::new(OpInner {
                busy,
                ..Default::default()
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, OpInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Start the root span and the duration sample of an admitted batch, as a child of
    /// `traceparent` (a new trace if empty or malformed).
    pub(super) fn start_trace(
        &self,
        metrics: &SsdPoolingMetrics,
        op: BatchOp,
        agent: &str,
        handle: TransferHandle,
        traceparent: &str,
        objects: &[ObjectDescriptor],
    ) {
        let duration = metrics.batch(op);
        if !telemetry::enabled() {
            return;
        }
        let name = match op {
            BatchOp::Load => "nixl.ssd_pooling.batch_load",
            BatchOp::Store => "nixl.ssd_pooling.batch_store",
            BatchOp::Exists => "nixl.ssd_pooling.batch_exists",
            BatchOp::Delete => "nixl.ssd_pooling.batch_delete",
        };
        let parent = Context::parse(traceparent).unwrap_or_default();
        let trace = Span::new(
            name,
            &parent,
            SpanKind::Internal,
            vec![
                attr(telemetry::AGENT_KEY, agent),
                attr("handle", handle as i64),
                attr("objects", objects.len()),
                attr(
                    "bytes",
                    sum_bytes(objects, |o| o.buffer.map_or(0, |b| b.length)),
                ),
            ],
            &[],
            None,
        );
        let mut g = self.lock();
        g.duration = duration;
        g.trace = trace;
        // An empty exists batch is published at admission, before its trace exists.
        g.finished = false;
        let status = self.status();
        if status != TransferStatus::InProg {
            g.finish(Some(status));
        }
    }

    /// Context of the root span for the tasks; invalid without telemetry.
    pub(super) fn trace_context(&self) -> Context {
        if !telemetry::enabled() {
            return Context::default();
        }
        self.lock().trace.context()
    }

    /// Set every object to the initial `ERROR`/no-owner result.
    pub(super) fn init_objects(&self, identities: impl IntoIterator<Item = ObjectIdentity>) {
        self.lock().results = identities
            .into_iter()
            .map(|i| (i, ObjectResult::default()))
            .collect();
    }

    /// Current status (one atomic load).
    pub(super) fn status(&self) -> TransferStatus {
        decode(self.status.load(Ordering::Acquire))
    }

    /// Whether this operation holds store sources.
    pub(super) fn is_store(&self) -> bool {
        self.store
    }

    /// Whether `cancel` was called while IN_PROG (only exists consults it).
    pub(super) fn is_canceled(&self) -> bool {
        self.canceled.load(Ordering::Acquire)
    }

    /// Whether a peer may still write the buffers (the batch stays IN_PROG).
    fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    /// Identities of the objects, in submission order.
    pub(super) fn identities(&self) -> Vec<ObjectIdentity> {
        self.lock().results.iter().map(|(i, _)| i.clone()).collect()
    }

    /// Remember the buffer reservation to release at publication.
    pub(super) fn set_reservation(&self, id: u64) {
        self.lock().reservation = Some(id);
    }

    /// Take (forget) the reservation id.
    pub(super) fn take_reservation(&self) -> Option<u64> {
        self.lock().reservation.take()
    }

    /// Publish a terminal result; drops the busy token. `results = None` keeps the initial
    /// per-object results (task-level failure).
    pub(super) fn publish(&self, status: TransferStatus, results: Option<ObjectResults>) {
        debug_assert!(status != TransferStatus::InProg);
        let mut g = self.lock();
        g.busy = None;
        if let Some(r) = results {
            g.results = r;
        }
        g.finish(Some(status));
        self.status.store(encode(status), Ordering::Release);
    }

    /// Quarantine caller buffers: results are kept, the batch stays IN_PROG and keeps
    /// its reservation for the Agent lifetime.
    pub(super) fn quarantine(&self, results: ObjectResults) {
        let mut g = self.lock();
        g.busy = None;
        g.results = results;
        g.trace.add_event("quarantined");
        g.finish(Some(TransferStatus::Error));
        self.quarantined.store(true, Ordering::Release);
    }

    fn results(&self) -> Result<BatchResult> {
        let status = self.status();
        if status == TransferStatus::InProg {
            return Err(Error::runtime("batch still in progress"));
        }
        let g = self.lock();
        Ok(BatchResult {
            status: terminal(status),
            objects: g.results.clone(),
        })
    }

    /// Set every result to ERROR/no owner, keeping identities (canceled exists).
    #[cfg(test)]
    pub(super) fn error_all(&self) {
        for (_, r) in self.lock().results.iter_mut() {
            *r = ObjectResult::default();
        }
    }
}

struct Table {
    map: FxMap<TransferHandle, Arc<Operation>>,
    next: u64,
}

/// Counters of the table for `stats()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct TableStats {
    /// Handles not yet released.
    pub(super) retained: u64,
    /// Batches IN_PROG.
    pub(super) in_progress: u64,
    /// Quarantined batches.
    pub(super) quarantined: u64,
}

/// Bounded handle table (handles start at 1).
pub(super) struct OperationTable {
    max_inflight: usize,
    table: RwLock<Table>,
}

fn unknown() -> Error {
    Error::invalid("unknown handle")
}

impl OperationTable {
    /// Table holding at most `max_inflight` handles (pending + retained terminal).
    pub(super) fn new(max_inflight: usize) -> Self {
        Self {
            max_inflight,
            table: RwLock::new(Table {
                map: FxMap::default(),
                next: 0,
            }),
        }
    }

    /// Insert `op`, returning its handle. "handle capacity exhausted" when full.
    pub(super) fn admit(&self, op: Arc<Operation>) -> Result<TransferHandle> {
        let mut t = self.table.write().unwrap_or_else(|e| e.into_inner());
        if t.map.len() >= self.max_inflight {
            return Err(Error::runtime("handle capacity exhausted"));
        }
        if t.next == u64::MAX {
            return Err(Error::runtime("handle sequence exhausted"));
        }
        t.next += 1;
        let h = t.next;
        t.map.insert(h, op);
        Ok(h)
    }

    /// The operation of `handle`, if any.
    pub(super) fn get(&self, handle: TransferHandle) -> Option<Arc<Operation>> {
        let t = self.table.read().unwrap_or_else(|e| e.into_inner());
        t.map.get(&handle).cloned()
    }

    /// Remove without checks (failed start); returns the operation.
    pub(super) fn remove(&self, handle: TransferHandle) -> Option<Arc<Operation>> {
        let mut t = self.table.write().unwrap_or_else(|e| e.into_inner());
        t.map.remove(&handle)
    }

    /// Status of a batch. Cheap: one read lock, one hash lookup, one atomic load.
    pub(super) fn poll(&self, handle: TransferHandle) -> Result<TransferStatus> {
        let t = self.table.read().unwrap_or_else(|e| e.into_inner());
        t.map.get(&handle).map(|o| o.status()).ok_or_else(unknown)
    }

    /// Results of a terminal batch (repeatable until `release`).
    pub(super) fn get_results(&self, handle: TransferHandle) -> Result<BatchResult> {
        self.get(handle).ok_or_else(unknown)?.results()
    }

    /// Mark an IN_PROG batch canceled; a no-op otherwise.
    pub(super) fn cancel(&self, handle: TransferHandle) -> Result<()> {
        let op = self.get(handle).ok_or_else(unknown)?;
        if op.status() == TransferStatus::InProg {
            op.canceled.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Forget a terminal batch; its capacity returns.
    pub(super) fn release(&self, handle: TransferHandle) -> Result<()> {
        let mut t = self.table.write().unwrap_or_else(|e| e.into_inner());
        let op = t.map.get(&handle).ok_or_else(unknown)?;
        if op.status() == TransferStatus::InProg {
            return Err(Error::runtime("batch still in progress"));
        }
        t.map.remove(&handle);
        Ok(())
    }

    /// Counters for `stats()`.
    pub(super) fn stats(&self) -> TableStats {
        let t = self.table.read().unwrap_or_else(|e| e.into_inner());
        let mut s = TableStats {
            retained: t.map.len() as u64,
            ..Default::default()
        };
        for op in t.map.values() {
            if op.status() == TransferStatus::InProg {
                s.in_progress += 1;
            }
            if op.is_quarantined() {
                s.quarantined += 1;
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nixl_rt::BusyCounter;

    fn id(k: &str) -> ObjectIdentity {
        ("ns".into(), k.as_bytes().to_vec())
    }

    fn op(keys: &[&str]) -> Arc<Operation> {
        let o = Arc::new(Operation::new(false, None));
        o.init_objects(keys.iter().map(|k| id(k)));
        o
    }

    fn ok(owner: &str) -> ObjectResult {
        ObjectResult {
            status: TerminalStatus::Success,
            owner: Some(owner.into()),
        }
    }

    #[test]
    fn handles_start_at_one_and_errors() {
        let t = OperationTable::new(4);
        let h = t.admit(op(&["a"])).unwrap();
        assert_eq!(h, 1);
        assert_eq!(t.admit(op(&["a"])).unwrap(), 2);
        for r in [
            t.poll(99).map(|_| ()),
            t.get_results(99).map(|_| ()),
            t.cancel(99),
            t.release(99),
        ] {
            let e = r.unwrap_err();
            assert_eq!(e.to_string(), "unknown handle");
            assert_eq!(e.kind(), crate::error::ErrorKind::Value);
        }
        assert_eq!(t.poll(h).unwrap(), TransferStatus::InProg);
        let e = t.get_results(h).unwrap_err();
        assert_eq!(e.to_string(), "batch still in progress");
        assert_eq!(e.kind(), crate::error::ErrorKind::Runtime);
        assert_eq!(
            t.release(h).unwrap_err().to_string(),
            "batch still in progress"
        );
    }

    #[test]
    fn publish_results_and_release() {
        let t = OperationTable::new(4);
        let o = op(&["a", "b"]);
        let h = t.admit(o.clone()).unwrap();
        let busy = BusyCounter::default();
        // Busy token dropped on publish.
        let o2 = Arc::new(Operation::new(true, Some(busy.guard())));
        assert!(busy.busy());
        o2.init_objects([id("x")]);
        let h2 = t.admit(o2.clone()).unwrap();
        o2.publish(TransferStatus::Error, None);
        assert!(!busy.busy());
        let r = t.get_results(h2).unwrap();
        assert_eq!(r.status, TerminalStatus::Error);
        assert_eq!(r.objects, vec![(id("x"), ObjectResult::default())]);

        let res = vec![(id("a"), ok("o1")), (id("b"), ok("o2"))];
        assert_eq!(fold_results(&res), TransferStatus::Success);
        o.publish(TransferStatus::Success, Some(res.clone()));
        assert_eq!(t.poll(h).unwrap(), TransferStatus::Success);
        // Repeatable and stable.
        assert_eq!(t.get_results(h).unwrap().objects, res);
        assert_eq!(t.get_results(h).unwrap().objects, res);
        assert_eq!(t.poll(h).unwrap(), TransferStatus::Success);
        // Cancel after terminal is a no-op.
        t.cancel(h).unwrap();
        assert!(!o.is_canceled());
        t.release(h).unwrap();
        assert!(t.poll(h).is_err());
    }

    #[test]
    fn cancel_in_progress_sets_flag() {
        let t = OperationTable::new(2);
        let o = op(&["a"]);
        let h = t.admit(o.clone()).unwrap();
        t.cancel(h).unwrap();
        assert!(o.is_canceled());
        assert_eq!(t.poll(h).unwrap(), TransferStatus::InProg);
        o.error_all();
        o.publish(TransferStatus::Error, None);
        assert_eq!(t.get_results(h).unwrap().status, TerminalStatus::Error);
    }

    #[test]
    fn capacity_counts_retained_terminal() {
        let t = OperationTable::new(2);
        let o = op(&["a"]);
        let h1 = t.admit(o.clone()).unwrap();
        t.admit(op(&["b"])).unwrap();
        assert_eq!(
            t.admit(op(&["c"])).unwrap_err().to_string(),
            "handle capacity exhausted"
        );
        o.publish(TransferStatus::NotFound, None);
        // Terminal but retained: still full.
        assert!(t.admit(op(&["c"])).is_err());
        t.release(h1).unwrap();
        // Handles are never reused.
        assert_eq!(t.admit(op(&["c"])).unwrap(), 3);
    }

    #[test]
    fn quarantine_stays_in_progress() {
        let t = OperationTable::new(2);
        let o = op(&["a"]);
        let h = t.admit(o.clone()).unwrap();
        o.quarantine(vec![(id("a"), ok("p"))]);
        assert_eq!(t.poll(h).unwrap(), TransferStatus::InProg);
        assert!(t.get_results(h).is_err());
        assert!(t.release(h).is_err());
        let s = t.stats();
        assert_eq!((s.retained, s.in_progress, s.quarantined), (1, 1, 1));
    }

    #[test]
    fn combine() {
        use TerminalStatus::*;
        assert_eq!(combine_status(Success, NotFound), NotFound);
        assert_eq!(combine_status(NotFound, Error), Error);
        assert_eq!(combine_status(Success, Success), Success);
        assert_eq!(fold_results(&[]), TransferStatus::Success);
        let mixed = vec![
            (id("a"), ok("x")),
            (
                id("b"),
                ObjectResult {
                    status: NotFound,
                    owner: None,
                },
            ),
        ];
        assert_eq!(fold_results(&mixed), TransferStatus::NotFound);
        for status in [FragmentationFull, CapacityFull] {
            for other in [Success, NotFound, Error] {
                assert_eq!(combine_status(status, other), Error);
                assert_eq!(combine_status(other, status), Error);
            }
            let items = vec![
                (
                    id("space"),
                    ObjectResult {
                        status,
                        owner: None,
                    },
                ),
                (id("ok"), ok("x")),
            ];
            assert_eq!(fold_results(&items), TransferStatus::Error);
        }
    }

    #[test]
    fn concurrent_poll_while_publishing() {
        let t = Arc::new(OperationTable::new(1024));
        let ops: Vec<_> = (0..200).map(|_| op(&["a"])).collect();
        let handles: Vec<_> = ops.iter().map(|o| t.admit(o.clone()).unwrap()).collect();
        let pollers: Vec<_> = (0..4)
            .map(|_| {
                let t = t.clone();
                let hs = handles.clone();
                std::thread::spawn(move || {
                    for h in hs {
                        loop {
                            match t.poll(h).unwrap() {
                                TransferStatus::InProg => std::thread::yield_now(),
                                TransferStatus::Success => {
                                    // Terminal status implies complete results.
                                    let r = t.get_results(h).unwrap();
                                    assert_eq!(r.objects[0].1.owner.as_deref(), Some("o"));
                                    break;
                                }
                                other => panic!("{other:?}"),
                            }
                        }
                    }
                })
            })
            .collect();
        for o in &ops {
            o.publish(TransferStatus::Success, Some(vec![(id("a"), ok("o"))]));
        }
        for p in pollers {
            p.join().unwrap();
        }
    }
}
