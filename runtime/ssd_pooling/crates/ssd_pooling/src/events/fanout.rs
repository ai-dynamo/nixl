// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Reports each change to several observers, in order.

use std::rc::Rc;

use futures_core::future::LocalBoxFuture;

use super::{KeyChangeObserver, KeyChanges};
use crate::error::Result;
use crate::telemetry::{self, Context, Detail, SsdPoolingMetrics};

/// One observer of the fanout with the names of its `key.announce` child span and of its
/// `nixl.ssd_pooling.key.announce.duration{observer}` label.
pub(crate) struct FanoutObserver {
    /// The observer.
    pub(crate) observer: Rc<dyn KeyChangeObserver>,
    /// Span name, e.g. `announce.etcd`.
    pub(crate) span_name: &'static str,
    /// Metric label, e.g. `etcd`.
    pub(crate) metric_name: &'static str,
}

/// Calls its observers in the given order (agent: etcd, tcpstore, client). Every observer sees
/// every change even if an earlier one failed (a failed etcd publication must not hide a key
/// from the application callback); the first error is returned after all ran.
pub(crate) struct KeyChangeFanout {
    observers: Vec<FanoutObserver>,
    metrics: SsdPoolingMetrics,
}

impl KeyChangeFanout {
    /// Fan out to `observers` in order, tracing and timing each one.
    pub(crate) fn named(observers: Vec<FanoutObserver>, metrics: SsdPoolingMetrics) -> Self {
        Self { observers, metrics }
    }
}

impl KeyChangeObserver for KeyChangeFanout {
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, Result<()>> {
        self.on_key_changes_traced(changes, &Context::default())
    }

    fn on_key_changes_traced(
        &self,
        changes: KeyChanges,
        parent: &Context,
    ) -> LocalBoxFuture<'_, Result<()>> {
        let parent = *parent;
        Box::pin(async move {
            let mut first = Ok(());
            for o in &self.observers {
                let mut span =
                    telemetry::child_span_plain(Detail::Batch, o.span_name, &parent, None);
                let _announce = self.metrics.key_announce(o.metric_name);
                if let Err(e) = o.observer.on_key_changes(changes.clone()).await {
                    span.set_error(&e.to_string());
                    if first.is_ok() {
                        first = Err(e);
                    }
                }
            }
            first
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::events::{KeyChange, KeyChanges};
    use crate::types::KeyChangeKind;
    use std::sync::Arc;
    use std::sync::Mutex;

    struct Rec {
        name: &'static str,
        fail: bool,
        log: Arc<Mutex<Vec<(&'static str, usize)>>>,
    }

    impl KeyChangeObserver for Rec {
        fn on_key_changes(&self, c: KeyChanges) -> LocalBoxFuture<'_, Result<()>> {
            Box::pin(async move {
                self.log.lock().unwrap().push((self.name, c.len()));
                if self.fail {
                    Err(Error::runtime(self.name))
                } else {
                    Ok(())
                }
            })
        }
    }

    fn fanout(observers: Vec<Rc<dyn KeyChangeObserver>>) -> KeyChangeFanout {
        let named = observers
            .into_iter()
            .map(|observer| FanoutObserver {
                observer,
                span_name: "announce.observer",
                metric_name: "observer",
            })
            .collect();
        KeyChangeFanout::named(named, SsdPoolingMetrics::default())
    }

    fn run<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    fn change() -> KeyChange {
        KeyChange {
            kind: KeyChangeKind::Stored,
            identity: ("n".into(), b"k".to_vec()),
            device_id: 1,
            repeated: false,
        }
    }

    #[test]
    fn every_observer_sees_changes_and_first_failure_returned() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mk = |name, fail| {
            Rc::new(Rec {
                name,
                fail,
                log: log.clone(),
            }) as Rc<dyn KeyChangeObserver>
        };
        let f = fanout(vec![mk("etcd", true), mk("tcp", false), mk("client", true)]);
        let err = run(f.on_key_changes(KeyChanges::from(vec![change(), change()]))).unwrap_err();
        assert_eq!(err.to_string(), "etcd");
        assert_eq!(
            *log.lock().unwrap(),
            vec![("etcd", 2), ("tcp", 2), ("client", 2)]
        );
        log.lock().unwrap().clear();
        let f = fanout(vec![mk("a", false), mk("b", false)]);
        run(f.on_key_changes(KeyChanges::from(vec![change()]))).unwrap();
        assert_eq!(*log.lock().unwrap(), vec![("a", 1), ("b", 1)]);
        run(fanout(vec![]).on_key_changes(KeyChanges::from(vec![change()]))).unwrap();
    }
}
