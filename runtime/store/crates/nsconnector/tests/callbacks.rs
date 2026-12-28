// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]
mod common;
#[path = "common/disposable.rs"]
mod disposable;
#[path = "callbacks/rejections.rs"]
mod rejections;
#[path = "callbacks/waits.rs"]
mod waits;
use common::Peer;
use nixl_store_nsconnector::{
    CompletionStatus, Connector, CopyFunction, CopyMode, GetDisposition, ItemResult, LocalFailure,
    MemoryType, RefusalDetail,
};
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};
type Gate = Arc<(Mutex<bool>, Condvar)>;
fn wait(gate: &Gate) {
    let mut released = gate.0.lock().unwrap();
    while !*released {
        released = gate.1.wait(released).unwrap();
    }
}
struct ReleaseAndDrain {
    gate: Gate,
    connectors: Vec<Connector>,
}
impl Drop for ReleaseAndDrain {
    fn drop(&mut self) {
        *self.gate.0.lock().unwrap() = true;
        self.gate.1.notify_all();
        for connector in &self.connectors {
            let _ = connector.shutdown();
        }
    }
}
#[test]
fn callback_and_context_destruction_cannot_reenter_their_own_attachment() {
    const PROBE: &str = "NSCONNECTOR_CALLBACK_REENTRY_PROBE";
    if std::env::var_os(PROBE).is_none() {
        disposable::run(
            "callback_and_context_destruction_cannot_reenter_their_own_attachment",
            PROBE,
        );
        return;
    }

    let mut peer_a = Peer::start("values", 2);
    let mut peer_b = Peer::start("values", 2);
    let a = Connector::connect(peer_a.options()).unwrap();
    let b = Connector::connect(peer_b.options()).unwrap();
    let mut closed_peer = Peer::start("values", 1);
    let closed = Connector::connect(closed_peer.options()).unwrap();
    closed.shutdown().unwrap();
    closed_peer.finish();
    struct Reenter {
        own: Connector,
        outcome: Arc<Mutex<Option<Result<(), LocalFailure>>>>,
    }
    impl Drop for Reenter {
        fn drop(&mut self) {
            *self.outcome.lock().unwrap() = Some(self.own.shutdown());
        }
    }
    let nested = Arc::new(Mutex::new(None));
    let function: Arc<CopyFunction> = {
        let own = a.clone();
        let other = b.clone();
        let nested = nested.clone();
        Arc::new(move |source, mut destination| {
            assert_eq!(
                own.clear(b"recursive").wait().unwrap(),
                ItemResult::Local(LocalFailure::Reentry)
            );
            assert_eq!(own.size_query(b"seed"), Err(LocalFailure::Reentry));
            assert_eq!(own.shutdown(), Err(LocalFailure::Reentry));
            rejections::check_entry(&own);
            assert!(other.size_query(b"seed").is_ok());
            let context = Arc::new(Reenter {
                own: own.clone(),
                outcome: nested.clone(),
            });
            // SAFETY: closed attachment cannot dispatch; source remains valid here.
            let refused = unsafe {
                closed.submit_put(
                    b"nested",
                    source.as_ptr(),
                    source.len(),
                    MemoryType::CpuDram,
                    context,
                )
            };
            assert_eq!(
                refused.wait().unwrap(),
                ItemResult::Local(LocalFailure::Closed)
            );
            assert_eq!(*nested.lock().unwrap(), Some(Err(LocalFailure::Reentry)));
            destination
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(source.as_slice().unwrap());
            Ok(())
        })
    };
    assert_eq!(
        a.put_with(b"reentry", b"value", CopyMode::Callback(function))
            .unwrap()
            .status,
        CompletionStatus::Success
    );
    let request = peer_a.event();
    assert!(
        request.starts_with("REQUEST 1 ") && request.ends_with("COPY=callback"),
        "{request}"
    );
    let mut destination = [0; 5];
    a.get(b"reentry", &mut destination).outcome.unwrap();
    assert_eq!(&destination, b"value");
    a.shutdown().unwrap();
    b.shutdown().unwrap();
    peer_a.finish();
    peer_b.finish();
}
#[test]
fn clear_keeps_started_callback_grants_and_prevents_late_write_publication() {
    for operation in ["put", "upsert", "get"] {
        let mut peer = Peer::start("values", 4);
        let connector = Connector::connect(peer.options()).unwrap();
        if operation != "put" {
            connector.put(b"key", b"old\0\xff").unwrap();
        }
        let source = Arc::new(b"new\0\xfe".to_vec());
        let mut destination = [0x77; 9];
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let _cleanup = ReleaseAndDrain {
            gate: gate.clone(),
            connectors: vec![connector.clone()],
        };
        let (entered, starts) = mpsc::channel();
        let function: Arc<CopyFunction> = {
            let gate = gate.clone();
            Arc::new(move |source, mut destination| {
                entered.send(()).unwrap();
                wait(&gate);
                destination
                    .as_mut_slice()
                    .unwrap()
                    .copy_from_slice(source.as_slice().unwrap());
                Ok(())
            })
        };
        // SAFETY: source and exclusive destination remain live until readiness/drain.
        let handle = unsafe {
            match operation {
                "put" => connector.submit_put_with(
                    b"key",
                    source.as_ptr(),
                    source.len(),
                    MemoryType::CpuDram,
                    source.clone(),
                    CopyMode::Callback(function),
                ),
                "upsert" => connector.submit_upsert_with(
                    b"key",
                    source.as_ptr(),
                    source.len(),
                    MemoryType::CpuDram,
                    source.clone(),
                    CopyMode::Callback(function),
                ),
                _ => connector.submit_get_with(
                    b"key",
                    destination.as_mut_ptr(),
                    destination.len(),
                    MemoryType::CpuDram,
                    Arc::new(()),
                    CopyMode::Callback(function),
                ),
            }
        };
        starts.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(
            connector
                .clear(b"key")
                .wait_timeout(Duration::from_secs(3))
                .unwrap()
                .expect("metadata progress blocked by callback")
                .into_result()
                .unwrap()
                .status,
            CompletionStatus::Success
        );
        let mut missing = [0x44; 9];
        assert_eq!(
            connector.get(b"key", &mut missing).outcome.unwrap().status,
            CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey)
        );
        assert_eq!(handle.wait_timeout(Duration::ZERO).unwrap(), None);
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let result = handle.wait().unwrap();
        let copy_operation = if operation == "put" { 1 } else { 2 };
        let mut callback_wire = false;
        loop {
            let event = peer.event();
            if event.starts_with(&format!("REQUEST {copy_operation} ")) {
                callback_wire = event.ends_with("COPY=callback");
            }
            if event == format!("COPY {copy_operation} Success") {
                break;
            }
        }
        assert!(
            callback_wire,
            "CALLBACK mode was not sent in the production request"
        );
        if operation == "get" {
            assert_eq!(
                result.into_result().unwrap().status,
                CompletionStatus::Success
            );
            assert_eq!(result.get_disposition(), Some(GetDisposition::Copied(5)));
            assert_eq!(&destination[..5], b"old\0\xff");
            assert_eq!(&destination[5..], &[0x77; 4]);
        } else {
            assert_eq!(
                result.into_result().unwrap().status,
                CompletionStatus::Cancelled
            );
        }
        assert_eq!(
            connector.get(b"key", &mut missing).outcome.unwrap().status,
            CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey)
        );
        connector.shutdown().unwrap();
        peer.finish();
    }
}

#[test]
fn callback_timeout_stops_at_ended_access_even_if_the_store_terminal_is_delayed() {
    let mut peer = Peer::start("after-copy", 1);
    let mut options = peer.options();
    options.callback_timeout = Duration::from_millis(500);
    options.operation_timeout = Duration::from_secs(3);
    let connector = Connector::connect(options).unwrap();
    let function: Arc<CopyFunction> = Arc::new(|source, mut destination| {
        destination
            .as_mut_slice()
            .unwrap()
            .copy_from_slice(source.as_slice().unwrap());
        Ok(())
    });
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(function))
        .unwrap();
    let mut destination = [0xa5; 12];
    struct Drain(Connector);
    impl Drop for Drain {
        fn drop(&mut self) {
            let _ = self.0.shutdown();
        }
    }
    // Declared after storage: unwind must drain before the destination is dropped.
    let _drain = Drain(connector.clone());
    // SAFETY: exclusive storage stays live through the handle and drain below.
    let read = unsafe {
        connector.submit_get(
            b"seed",
            destination.as_mut_ptr(),
            destination.len(),
            MemoryType::CpuDram,
            Arc::new(()),
        )
    };
    while peer.event() != "COPY 1 Success" {}
    assert_eq!(
        read.wait_timeout(Duration::from_millis(1000)).unwrap(),
        None,
        "the callback clock continued after actual access ended"
    );
    peer.command("finish");
    let result = read.wait().unwrap();
    assert_eq!(
        result.into_result().unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(result.get_disposition(), Some(GetDisposition::Copied(4)));
    assert_eq!(&destination[..4], &[0, 255, 2, 3]);
    assert_eq!(&destination[4..], &[0xa5; 8]);
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn registered_function_snapshots_use_one_worker_and_survive_dropped_observers() {
    struct Alive(Arc<AtomicBool>);
    impl Drop for Alive {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let mut peer = Peer::start("values", 4);
    let connector = Connector::connect(peer.options()).unwrap();
    let bytes = [Arc::new(vec![1_u8]), Arc::new(vec![2]), Arc::new(vec![3])];
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let mut cleanup = ReleaseAndDrain {
        gate: gate.clone(),
        connectors: vec![connector.clone()],
    };
    let (entered, starts) = mpsc::channel();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let destroyed = Arc::new(AtomicBool::new(false));
    let alive = Arc::new(Alive(destroyed.clone()));
    let retained = Arc::downgrade(&alive);
    let old: Arc<CopyFunction> = {
        let calls = calls.clone();
        let gate = gate.clone();
        Arc::new(move |source, mut destination| {
            let _keep = &alive;
            let source = source.as_slice().unwrap();
            calls
                .lock()
                .unwrap()
                .push((0, source[0], std::thread::current().id()));
            if source[0] == 1 {
                entered.send(()).unwrap();
                wait(&gate);
            }
            destination.as_mut_slice().unwrap().copy_from_slice(source);
            Ok(())
        })
    };
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(old))
        .unwrap();
    // SAFETY: all source allocations remain owned through drain below.
    let first = unsafe {
        connector.submit_put(
            b"one",
            bytes[0].as_ptr(),
            1,
            MemoryType::CpuDram,
            bytes[0].clone(),
        )
    };
    starts.recv_timeout(Duration::from_secs(3)).unwrap();
    // SAFETY: `bytes` keeps these immutable one-byte allocations alive through drain.
    let second = unsafe {
        connector.submit_put(
            b"two",
            bytes[1].as_ptr(),
            1,
            MemoryType::CpuDram,
            bytes[1].clone(),
        )
    };
    let new: Arc<CopyFunction> = {
        let calls = calls.clone();
        Arc::new(move |source, mut destination| {
            let source = source.as_slice().unwrap();
            calls
                .lock()
                .unwrap()
                .push((1, source[0], std::thread::current().id()));
            destination.as_mut_slice().unwrap().copy_from_slice(source);
            Ok(())
        })
    };
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(new))
        .unwrap();
    // SAFETY: `bytes` keeps these immutable one-byte allocations alive through drain.
    let third = unsafe {
        connector.submit_put(
            b"three",
            bytes[2].as_ptr(),
            1,
            MemoryType::CpuDram,
            bytes[2].clone(),
        )
    };
    drop(first);
    assert!(retained.upgrade().is_some());
    assert!(!destroyed.load(Ordering::Acquire));
    assert_eq!(
        calls.lock().unwrap().len(),
        1,
        "one attachment ran two copy functions concurrently"
    );
    *cleanup.gate.0.lock().unwrap() = true;
    cleanup.gate.1.notify_all();
    assert_eq!(
        second.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(
        third.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::Success
    );
    assert!(retained.upgrade().is_none());
    assert!(destroyed.load(Ordering::Acquire));
    let calls = calls.lock().unwrap();
    assert_eq!(
        calls
            .iter()
            .map(|call| (call.0, call.1))
            .collect::<Vec<_>>(),
        [(0, 1), (0, 2), (1, 3)]
    );
    assert!(calls.iter().all(|call| call.2 == calls[0].2));
    assert_ne!(calls[0].2, std::thread::current().id());
    drop(calls);
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, None)
        .unwrap();
    for (key, expected) in [(b"one".as_slice(), 1), (b"two", 2), (b"three", 3)] {
        let mut value = [0];
        connector.get(key, &mut value).outcome.unwrap();
        assert_eq!(value, [expected]);
    }
    cleanup.connectors.clear();
    connector.shutdown().unwrap();
    peer.finish();
}
