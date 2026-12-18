// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Delivers key changes to the application callback, asynchronously and in order.
//!
//! Repeated changes are dropped (the readable set did not change); stores and removals are
//! queued. One worker thread drains the queue (unbounded) into nonempty batches of
//! at most [`MAX_BATCH`] events and calls the callback outside the lock. It delivers only
//! after [`ClientKeyChangeNotifier::open`]. Sequence numbers start at 1 and are assigned when
//! an event is queued.

use std::collections::{BTreeMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{JoinHandle, ThreadId};

use futures_core::future::LocalBoxFuture;

use super::{KeyChange, KeyChangeObserver, KeyChanges};
use crate::error::{Error, Result};
use crate::types::{DeviceId, KeyChangeCallback, KeyChangeEvent};

/// Upper bound of a batch (singleton batches are valid).
const MAX_BATCH: usize = 256;

type Marker = Box<dyn FnOnce() + Send>;

enum Entry {
    Event(KeyChangeEvent),
    Marker(Marker),
}

#[derive(Default)]
struct State {
    queue: VecDeque<Entry>,
    next_sequence: u64,
    open: bool,
    closing: bool,
}

struct Shared {
    owner: String,
    device_numa: BTreeMap<DeviceId, Option<i32>>,
    default_numa: Option<i32>,
    callback: KeyChangeCallback,
    state: Mutex<State>,
    wake: Condvar,
    errors: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn make_event(&self, change: &KeyChange) -> KeyChangeEvent {
        let numa = self
            .device_numa
            .get(&change.device_id)
            .copied()
            .flatten()
            .or(self.default_numa);
        KeyChangeEvent {
            kind: change.kind,
            namespace: change.identity.0.clone(),
            key: change.identity.1.clone(),
            owner: self.owner.clone(),
            numa_node: numa.unwrap_or(-1),
            sequence: 0,
        }
    }

    /// Pop the next batch or a lone marker; empty when stopping.
    fn take_batch<'a>(&self, mut st: MutexGuard<'a, State>) -> (Vec<Entry>, MutexGuard<'a, State>) {
        while !(st.closing || (st.open && !st.queue.is_empty())) {
            st = self.wake.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        let mut batch = Vec::new();
        if !st.open || st.queue.is_empty() {
            // Closing: events never became deliverable; markers must still run.
            if !st.open {
                batch.extend(st.queue.drain(..).filter(|e| matches!(e, Entry::Marker(_))));
            }
            return (batch, st);
        }
        // A marker runs alone, after all events queued before it were delivered.
        if matches!(st.queue.front(), Some(Entry::Marker(_))) {
            batch.extend(st.queue.pop_front());
            return (batch, st);
        }
        while batch.len() < MAX_BATCH && matches!(st.queue.front(), Some(Entry::Event(_))) {
            batch.extend(st.queue.pop_front());
        }
        (batch, st)
    }

    fn deliver(&self, batch: Vec<KeyChangeEvent>) {
        let cb = self.callback.clone();
        // A callback reports failure with `Err`; a panic is caught only so that it cannot kill
        // the worker (it is counted the same way). A failed batch is not retried.
        match catch_unwind(AssertUnwindSafe(move || cb(batch))) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                self.errors.fetch_add(1, Ordering::Relaxed);
                tracing::warn!("key change callback failed: {e}");
            }
            Err(_) => {
                self.errors.fetch_add(1, Ordering::Relaxed);
                tracing::error!("key change callback panicked");
            }
        }
    }

    fn run(&self) {
        let mut st = self.lock();
        loop {
            let (entries, guard) = self.take_batch(st);
            st = guard;
            if entries.is_empty() {
                if st.closing && (st.queue.is_empty() || !st.open) {
                    return;
                }
                continue;
            }
            drop(st);
            let mut events = Vec::new();
            for e in entries {
                match e {
                    Entry::Event(ev) => events.push(ev),
                    Entry::Marker(m) => m(),
                }
            }
            if !events.is_empty() {
                self.deliver(events);
            }
            st = self.lock();
        }
    }
}

/// The client key-change notifier. Thread-safe; dropping it closes it.
pub(crate) struct ClientKeyChangeNotifier {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    worker_id: ThreadId,
}

impl ClientKeyChangeNotifier {
    /// Start the worker thread. `device_numa`: NUMA node of each local disk; `default_numa`:
    /// reported for disks without one (else -1).
    pub(crate) fn new(
        owner: impl Into<String>,
        device_numa: BTreeMap<DeviceId, Option<i32>>,
        default_numa: Option<i32>,
        callback: KeyChangeCallback,
    ) -> Result<Self> {
        let shared = Arc::new(Shared {
            owner: owner.into(),
            device_numa,
            default_numa,
            callback,
            state: Mutex::new(State {
                next_sequence: 1,
                ..Default::default()
            }),
            wake: Condvar::new(),
            errors: AtomicU64::new(0),
        });
        let s = shared.clone();
        let handle = std::thread::Builder::new()
            .name("ssd_pooling-keychange".into())
            .spawn(move || s.run())
            .map_err(|e| Error::runtime(format!("cannot start the key change worker: {e}")))?;
        let worker_id = handle.thread().id();
        Ok(Self {
            shared,
            worker: Mutex::new(Some(handle)),
            worker_id,
        })
    }

    /// Queue the non-repeated changes; never fails. Ignored once closing.
    pub(crate) fn enqueue(&self, changes: &[KeyChange]) {
        let mut st = self.shared.lock();
        if st.closing {
            return;
        }
        let mut queued = false;
        for c in changes.iter().filter(|c| !c.repeated) {
            let mut ev = self.shared.make_event(c);
            ev.sequence = st.next_sequence;
            st.next_sequence += 1;
            st.queue.push_back(Entry::Event(ev));
            queued = true;
        }
        drop(st);
        if queued {
            self.shared.wake.notify_one();
        }
    }

    /// Call `done` on the worker thread once everything queued before was delivered.
    pub(crate) fn when_delivered(&self, done: impl FnOnce() + Send + 'static) {
        self.shared
            .lock()
            .queue
            .push_back(Entry::Marker(Box::new(done)));
        self.shared.wake.notify_one();
    }

    /// Allow the worker to deliver. Idempotent.
    pub(crate) fn open(&self) {
        self.shared.lock().open = true;
        self.shared.wake.notify_one();
    }

    /// Deliver the queue if open, then stop and join the worker (events queued without
    /// `open` are discarded, markers still run). Idempotent; must not be called from the
    /// callback (it then only initiates closing).
    pub(crate) fn close(&self) {
        self.shared.lock().closing = true;
        self.shared.wake.notify_one();
        if std::thread::current().id() == self.worker_id {
            return;
        }
        let handle = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }

    /// Number of batches whose callback panicked.
    pub(crate) fn callback_errors(&self) -> u64 {
        self.shared.errors.load(Ordering::Relaxed)
    }
}

impl Drop for ClientKeyChangeNotifier {
    fn drop(&mut self) {
        self.close();
    }
}

impl KeyChangeObserver for ClientKeyChangeNotifier {
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, Result<()>> {
        Box::pin(async move {
            self.enqueue(&changes);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::KeyChangeKind;
    use std::sync::mpsc;
    use std::time::Duration;

    type Batches = Arc<Mutex<Vec<Vec<KeyChangeEvent>>>>;

    fn change(i: usize, device: DeviceId) -> KeyChange {
        KeyChange {
            kind: KeyChangeKind::Stored,
            identity: ("ns".into(), format!("k{i}").into_bytes()),
            device_id: device,
            repeated: false,
        }
    }

    fn recorder() -> (Batches, KeyChangeCallback) {
        let b: Batches = Arc::default();
        let b2 = b.clone();
        (
            b,
            Arc::new(move |ev| {
                b2.lock().unwrap().push(ev);
                Ok(())
            }),
        )
    }

    fn notifier(cb: KeyChangeCallback) -> ClientKeyChangeNotifier {
        ClientKeyChangeNotifier::new("me", BTreeMap::from([(1, Some(3)), (2, None)]), Some(7), cb)
            .unwrap()
    }

    fn barrier(n: &ClientKeyChangeNotifier) {
        let (tx, rx) = mpsc::channel();
        n.when_delivered(move || tx.send(()).unwrap());
        rx.recv_timeout(Duration::from_secs(10)).unwrap();
    }

    fn total(b: &Batches) -> usize {
        b.lock().unwrap().iter().map(Vec::len).sum()
    }

    #[test]
    fn nothing_before_open_then_in_order() {
        let (b, cb) = recorder();
        let n = notifier(cb);
        n.enqueue(&[change(0, 1), change(1, 1)]);
        std::thread::sleep(Duration::from_millis(50));
        assert!(b.lock().unwrap().is_empty());
        n.open();
        n.open();
        barrier(&n);
        let got: Vec<_> = b.lock().unwrap().iter().flatten().cloned().collect();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].sequence, 1);
        assert_eq!(got[1].sequence, 2);
        assert_eq!(got[0].owner, "me");
        assert_eq!(got[0].key, b"k0");
        assert_eq!(got[0].namespace, "ns");
    }

    #[test]
    fn batches_bounded_and_nonempty() {
        let (b, cb) = recorder();
        let n = notifier(cb);
        let all: Vec<_> = (0..600).map(|i| change(i, 1)).collect();
        n.enqueue(&all);
        n.open();
        barrier(&n);
        let batches = b.lock().unwrap();
        assert!(batches
            .iter()
            .all(|x| !x.is_empty() && x.len() <= MAX_BATCH));
        let seq: Vec<u64> = batches.iter().flatten().map(|e| e.sequence).collect();
        assert_eq!(seq, (1..=600).collect::<Vec<_>>());
    }

    #[test]
    fn repeated_are_not_changes_and_removed_is_queued() {
        let (b, cb) = recorder();
        let n = notifier(cb);
        n.open();
        let mut r = change(0, 1);
        r.repeated = true;
        n.enqueue(&[r, change(1, 1)]);
        let mut rem = change(2, 1);
        rem.kind = KeyChangeKind::Removed;
        n.enqueue(&[rem]);
        barrier(&n);
        let got: Vec<_> = b.lock().unwrap().iter().flatten().cloned().collect();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].key, b"k1");
        assert_eq!(got[0].sequence, 1); // the repeated change consumed no sequence number
        assert_eq!(got[1].kind, KeyChangeKind::Removed);
        assert_eq!(got[1].sequence, 2);
    }

    #[test]
    fn numa_fallback() {
        let (b, cb) = recorder();
        let n = notifier(cb);
        n.open();
        // disk numa; disk without numa -> agent; unknown device -> agent
        n.enqueue(&[change(0, 1), change(1, 2), change(2, 9)]);
        barrier(&n);
        let nodes: Vec<i32> = b
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .map(|e| e.numa_node)
            .collect();
        assert_eq!(nodes, vec![3, 7, 7]);
        let (b, cb) = recorder();
        let n = ClientKeyChangeNotifier::new("me", BTreeMap::new(), None, cb).unwrap();
        n.open();
        n.enqueue(&[change(0, 1)]);
        barrier(&n);
        assert_eq!(b.lock().unwrap()[0][0].numa_node, -1);
    }

    #[test]
    fn failed_batch_counted_not_retried() {
        let calls = Arc::new(AtomicU64::new(0));
        let c2 = calls.clone();
        let cb: KeyChangeCallback = Arc::new(move |_| {
            if c2.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(Error::runtime("first fails"));
            }
            Ok(())
        });
        let n = notifier(cb);
        n.open();
        n.enqueue(&[change(0, 1)]);
        barrier(&n);
        n.enqueue(&[change(1, 1)]);
        barrier(&n);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(n.callback_errors(), 1);
    }

    #[test]
    fn panicking_callback_is_counted_and_worker_survives() {
        let calls = Arc::new(AtomicU64::new(0));
        let c2 = calls.clone();
        let cb: KeyChangeCallback = Arc::new(move |_| {
            if c2.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("first panics");
            }
            Ok(())
        });
        let n = notifier(cb);
        n.open();
        n.enqueue(&[change(0, 1)]);
        barrier(&n);
        n.enqueue(&[change(1, 1)]);
        barrier(&n);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(n.callback_errors(), 1);
    }

    #[test]
    fn close_delivers_queued_when_open() {
        let (b, cb) = recorder();
        let n = notifier(cb);
        n.open();
        n.enqueue(&(0..10).map(|i| change(i, 1)).collect::<Vec<_>>());
        n.close();
        n.close();
        assert_eq!(total(&b), 10);
        // Closed: later changes are ignored.
        n.enqueue(&[change(99, 1)]);
        assert_eq!(total(&b), 10);
    }

    #[test]
    fn close_without_open_discards_events_but_runs_markers() {
        let (b, cb) = recorder();
        let n = notifier(cb);
        n.enqueue(&[change(0, 1)]);
        let (tx, rx) = mpsc::channel();
        n.when_delivered(move || tx.send(()).unwrap());
        n.close();
        assert!(b.lock().unwrap().is_empty());
        rx.try_recv().unwrap();
    }

    #[test]
    fn marker_runs_after_earlier_events() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let o1 = order.clone();
        let cb: KeyChangeCallback = Arc::new(move |e| {
            o1.lock().unwrap().push(format!("b{}", e.len()));
            Ok(())
        });
        let n = notifier(cb);
        n.enqueue(&[change(0, 1)]);
        let o2 = order.clone();
        n.when_delivered(move || o2.lock().unwrap().push("m".into()));
        n.enqueue(&[change(1, 1)]);
        n.open();
        n.close();
        assert_eq!(*order.lock().unwrap(), vec!["b1", "m", "b1"]);
    }

    #[test]
    fn observer_interface_queues_without_failing() {
        let (b, cb) = recorder();
        let n = notifier(cb);
        n.open();
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(n.on_key_changes(super::super::KeyChanges::from(vec![change(0, 1)])))
            .unwrap();
        barrier(&n);
        assert_eq!(b.lock().unwrap().len(), 1);
    }
}
