// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Callback checks against the real NSClient/Manager/NIXL stack of the binary test.
//! Controlled record faults and worker-exit schedules stay with the small peer.

use super::{NsClientProcess, assert_reads, status};
use nixl_store_nsconnector::{
    CompletionStatus, Connector, CopyDetail, CopyError, CopyFunction, CopyMode, GetDisposition,
    IdentifierLimits, ItemResult, LocalFailure, MemoryType, Namespace, OperationHandle, Options,
    RefusalDetail,
};
use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(10);
pub(super) type Gate = Arc<(Mutex<bool>, Condvar)>;

fn options(socket: &Path, namespace: &[u8]) -> Options {
    Options::new(
        socket,
        Namespace::try_new(namespace, IdentifierLimits::new(4096, 1024)).unwrap(),
    )
}
pub(super) fn wait(gate: &Gate) {
    let mut released = gate.0.lock().unwrap();
    while !*released {
        released = gate.1.wait(released).unwrap();
    }
}
pub(super) fn release(gate: &Gate) {
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();
}
/// Release callbacks and drain before caller storage leaves scope, also on panic.
pub(super) struct ReleaseAndDrain {
    pub(super) gate: Gate,
    pub(super) connectors: Vec<Connector>,
}
impl Drop for ReleaseAndDrain {
    fn drop(&mut self) {
        release(&self.gate);
        for connector in &self.connectors {
            let _ = connector.shutdown();
        }
    }
}

pub(super) fn check(socket: &Path, nsclient: &NsClientProcess) {
    explicit_callbacks(socket, nsclient);
    pending_handle_waits(socket, nsclient);
    registered_snapshots(socket, nsclient);
    independent_connections(socket, nsclient);
    clear_during_read(socket, nsclient);
    timeout_retains_access(socket, nsclient);
}

fn explicit_callbacks(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real NSClient: callback round trips, reentry, errors and partial GET");
    let connector = Connector::connect(options(socket, b"callback-copy")).unwrap();
    let other = Connector::connect(options(socket, b"callback-copy")).unwrap();
    assert_eq!(
        status(other.put(b"seed", b"seed"), nsclient),
        CompletionStatus::Success
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let caller = std::thread::current().id();
    let function: Arc<CopyFunction> = {
        let own = connector.clone();
        let other = other.clone();
        let calls = calls.clone();
        Arc::new(move |source, mut destination| {
            assert_ne!(std::thread::current().id(), caller);
            assert_eq!(own.size_query(b"seed"), Err(LocalFailure::Reentry));
            assert_eq!(
                other.size_query(b"seed").unwrap().status,
                CompletionStatus::Success
            );
            calls.fetch_add(1, Ordering::Relaxed);
            destination
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(source.as_slice().unwrap());
            Ok(())
        })
    };
    assert_eq!(
        status(
            connector.put_with(b"key", b"\0\xfffirst", CopyMode::Callback(function.clone())),
            nsclient
        ),
        CompletionStatus::Success
    );
    assert_eq!(
        status(
            connector.upsert_with(b"key", b"\xfe\0next", CopyMode::Callback(function.clone())),
            nsclient
        ),
        CompletionStatus::Success
    );
    let mut destination = [0xa5; 11];
    let read = connector.get_with(b"key", &mut destination, CopyMode::Callback(function));
    assert_eq!(status(read.outcome, nsclient), CompletionStatus::Success);
    assert_eq!(read.disposition, GetDisposition::Copied(6));
    assert_eq!(&destination[..6], b"\xfe\0next");
    assert_eq!(&destination[6..], &[0xa5; 5]);
    assert_eq!(calls.load(Ordering::Relaxed), 3);

    let attempts = Arc::new(AtomicUsize::new(0));
    for (key, panic) in [(b"error".as_slice(), false), (b"panic", true)] {
        let attempts = attempts.clone();
        let function: Arc<CopyFunction> = Arc::new(move |_, _| {
            attempts.fetch_add(1, Ordering::Relaxed);
            assert!(!panic, "deliberate callback panic");
            Err(CopyError::CallbackFailed)
        });
        assert_eq!(
            status(
                connector.put_with(key, b"value", CopyMode::Callback(function)),
                nsclient
            ),
            CompletionStatus::CopyFailed(CopyDetail::CallbackFailed)
        );
        assert_eq!(
            status(connector.size_query(key), nsclient),
            CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey)
        );
        assert_eq!(
            status(connector.upsert(b"still-works", b"\0\xff"), nsclient),
            CompletionStatus::Success
        );
    }
    assert_eq!(
        attempts.load(Ordering::Relaxed),
        2,
        "failed copy was retried"
    );
    let function: Arc<CopyFunction> = Arc::new(|_, mut destination| {
        destination.as_mut_slice().unwrap()[0] = 0x99;
        Err(CopyError::CallbackFailed)
    });
    let mut destination = [0x77; 8];
    let read = connector.get_with(b"key", &mut destination, CopyMode::Callback(function));
    assert_eq!(
        status(read.outcome, nsclient),
        CompletionStatus::CopyFailed(CopyDetail::CallbackFailed)
    );
    assert_eq!(read.disposition, GetDisposition::MayBeModified);
    assert_eq!(
        destination,
        [0x99, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77]
    );
    assert_reads(&connector, b"key", b"\xfe\0next", nsclient);
    connector.shutdown().unwrap();
    other.shutdown().unwrap();
}

fn pending_handle_waits(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real NSClient: pending own and queued handle waits reject reentry");
    let connector = Connector::connect(options(socket, b"callback-handle-waits")).unwrap();
    let bytes = Arc::new(b"\0\xffwait".to_vec());
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let _cleanup = ReleaseAndDrain {
        gate: gate.clone(),
        connectors: vec![connector.clone()],
    };
    let handles = Arc::new(Mutex::new(Vec::<OperationHandle<ItemResult>>::new()));
    let (entered, starts) = mpsc::channel();
    let function: Arc<CopyFunction> = {
        let gate = gate.clone();
        let handles = handles.clone();
        Arc::new(move |source, mut destination| {
            entered.send(()).unwrap();
            wait(&gate);
            let pending = std::mem::take(&mut *handles.lock().unwrap());
            assert_eq!(pending.len(), 2);
            for handle in pending {
                for observer in [handle.clone(), handle] {
                    assert_eq!(
                        observer.wait_timeout(Duration::from_millis(100)),
                        Err(LocalFailure::Reentry)
                    );
                }
            }
            destination
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(source.as_slice().unwrap());
            Ok(())
        })
    };
    // SAFETY: both operations retain their immutable source until ended access.
    let first = unsafe {
        connector.submit_put_with(
            b"self",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
            CopyMode::Callback(function),
        )
    };
    starts.recv_timeout(WAIT).unwrap();
    // SAFETY: `bytes` keeps the immutable source alive through both operations and drain.
    let queued = unsafe {
        connector.submit_put(
            b"queued",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
        )
    };
    *handles.lock().unwrap() = vec![first.clone(), queued.clone()];
    release(&gate);
    for handle in [first, queued] {
        assert_eq!(
            status(
                handle
                    .wait_timeout(WAIT)
                    .unwrap()
                    .expect("copy stalled")
                    .into_result(),
                nsclient
            ),
            CompletionStatus::Success
        );
    }
    assert_reads(&connector, b"self", &bytes, nsclient);
    assert_reads(&connector, b"queued", &bytes, nsclient);
    connector.shutdown().unwrap();
}

fn registered_snapshots(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real NSClient: registered snapshots and dropped observer");
    let connector = Connector::connect(options(socket, b"registered-copy")).unwrap();
    let bytes = [Arc::new(vec![1_u8]), Arc::new(vec![2]), Arc::new(vec![3])];
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let _cleanup = ReleaseAndDrain {
        gate: gate.clone(),
        connectors: vec![connector.clone()],
    };
    let (entered, starts) = mpsc::channel();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let old: Arc<CopyFunction> = {
        let gate = gate.clone();
        let calls = calls.clone();
        Arc::new(move |source, mut destination| {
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
    let retained = Arc::downgrade(&old);
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(old))
        .unwrap();
    // SAFETY: these immutable source allocations remain owned through drain.
    let first = unsafe {
        connector.submit_put(
            b"one",
            bytes[0].as_ptr(),
            1,
            MemoryType::CpuDram,
            bytes[0].clone(),
        )
    };
    starts.recv_timeout(WAIT).unwrap();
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
    assert_eq!(
        calls.lock().unwrap().len(),
        1,
        "one connection overlapped callbacks"
    );
    release(&gate);
    for handle in [second, third] {
        assert_eq!(
            status(
                handle
                    .wait_timeout(WAIT)
                    .unwrap()
                    .expect("registered copy stalled")
                    .into_result(),
                nsclient
            ),
            CompletionStatus::Success
        );
    }
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, None)
        .unwrap();
    // Drain also settles the first write whose observer was deliberately dropped.
    connector.shutdown().unwrap();
    assert!(retained.upgrade().is_none());
    let calls = calls.lock().unwrap();
    let mut selected: Vec<_> = calls.iter().map(|call| (call.0, call.1)).collect();
    selected.sort_unstable();
    assert_eq!(selected, [(0, 1), (0, 2), (1, 3)]);
    assert!(calls.iter().all(|call| call.2 == calls[0].2));
    assert_ne!(calls[0].2, std::thread::current().id());
    drop(calls);
    let reader = Connector::connect(options(socket, b"registered-copy")).unwrap();
    for (key, expected) in [(b"one".as_slice(), 1), (b"two", 2), (b"three", 3)] {
        assert_reads(&reader, key, &[expected], nsclient);
    }
    reader.shutdown().unwrap();
}

fn independent_connections(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real NSClient: independent connections copy concurrently");
    let a = Connector::connect(options(socket, b"independent-copy")).unwrap();
    let b = Connector::connect(options(socket, b"independent-copy")).unwrap();
    let bytes = Arc::new(vec![0_u8, 255]);
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let _cleanup = ReleaseAndDrain {
        gate: gate.clone(),
        connectors: vec![a.clone(), b.clone()],
    };
    let (entered, starts) = mpsc::channel();
    for (label, connector) in [(0, &a), (1, &b)] {
        let gate = gate.clone();
        let entered = entered.clone();
        let function: Arc<CopyFunction> = Arc::new(move |source, mut destination| {
            entered.send((label, std::thread::current().id())).unwrap();
            wait(&gate);
            destination
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(source.as_slice().unwrap());
            Ok(())
        });
        connector
            .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(function))
            .unwrap();
    }
    // SAFETY: immutable source backing remains owned through both drains.
    let first = unsafe {
        a.submit_put(
            b"a",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
        )
    };
    // SAFETY: `bytes` backs this immutable source through both connection drains.
    let second = unsafe {
        b.submit_put(
            b"b",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
        )
    };
    let first_call = starts.recv_timeout(WAIT).unwrap();
    let second_call = starts.recv_timeout(WAIT).unwrap();
    assert_ne!(first_call.1, second_call.1);
    let mut labels = [first_call.0, second_call.0];
    labels.sort_unstable();
    assert_eq!(
        labels,
        [0, 1],
        "default registration leaked between connections"
    );
    release(&gate);
    for handle in [first, second] {
        assert_eq!(
            status(
                handle
                    .wait_timeout(WAIT)
                    .unwrap()
                    .expect("independent copy stalled")
                    .into_result(),
                nsclient
            ),
            CompletionStatus::Success
        );
    }
    a.register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, None)
        .unwrap();
    b.register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, None)
        .unwrap();
    assert_reads(&a, b"a", &bytes, nsclient);
    assert_reads(&b, b"b", &bytes, nsclient);
    a.shutdown().unwrap();
    b.shutdown().unwrap();
}

fn clear_during_read(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real NSClient: CLEAR preserves a started read's staging");
    let connector = Connector::connect(options(socket, b"clear-during-copy")).unwrap();
    assert_eq!(
        status(connector.put(b"key", b"old\0\xff"), nsclient),
        CompletionStatus::Success
    );
    let mut destination = [0x77; 9];
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    // Declared after destination: panic cleanup drains before its storage ends.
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
    // SAFETY: exclusive destination storage outlives readiness and unwind drain.
    let read = unsafe {
        connector.submit_get_with(
            b"key",
            destination.as_mut_ptr(),
            destination.len(),
            MemoryType::CpuDram,
            Arc::new(()),
            CopyMode::Callback(function),
        )
    };
    starts.recv_timeout(WAIT).unwrap();
    assert_eq!(
        status(
            connector
                .clear(b"key")
                .wait_timeout(WAIT)
                .unwrap()
                .expect("CLEAR blocked by callback")
                .into_result(),
            nsclient
        ),
        CompletionStatus::Success
    );
    assert_eq!(
        status(connector.size_query(b"key"), nsclient),
        CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey)
    );
    assert_eq!(read.wait_timeout(Duration::ZERO).unwrap(), None);
    release(&gate);
    let read = read.wait_timeout(WAIT).unwrap().expect("held GET stalled");
    assert_eq!(
        status(read.into_result(), nsclient),
        CompletionStatus::Success
    );
    assert_eq!(read.get_disposition(), Some(GetDisposition::Copied(5)));
    assert_eq!(&destination[..5], b"old\0\xff");
    assert_eq!(&destination[5..], &[0x77; 4]);
    connector.shutdown().unwrap();
}

fn timeout_retains_access(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real NSClient: callback timeout retains access until actual return");
    let mut config = options(socket, b"callback-timeout");
    config.callback_timeout = Duration::from_millis(100);
    config.operation_timeout = WAIT;
    let connector = Connector::connect(config).unwrap();
    let healthy = Connector::connect(options(socket, b"callback-timeout")).unwrap();
    assert_eq!(
        status(healthy.put(b"seed", b"healthy"), nsclient),
        CompletionStatus::Success
    );
    let bytes = Arc::new(b"\0\xffheld".to_vec());
    let retained_bytes = Arc::downgrade(&bytes);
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
    let retained_function = Arc::downgrade(&function);
    // SAFETY: the retained context owns immutable source backing until access ends.
    let pending = unsafe {
        connector.submit_put_with(
            b"held",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
            CopyMode::Callback(function),
        )
    };
    drop(bytes);
    starts.recv_timeout(WAIT).unwrap();
    assert_eq!(
        pending.wait_timeout(Duration::from_millis(500)).unwrap(),
        None
    );
    assert_eq!(
        connector.clear(b"closed").wait_timeout(WAIT).unwrap(),
        Some(nixl_store_nsconnector::ItemResult::Local(
            LocalFailure::Closed
        ))
    );
    assert!(retained_bytes.upgrade().is_some());
    assert!(retained_function.upgrade().is_some());
    assert_eq!(
        status(healthy.size_query(b"seed"), nsclient),
        CompletionStatus::Success
    );
    release(&gate);
    assert_eq!(
        pending
            .wait_timeout(WAIT)
            .unwrap()
            .expect("timed-out callback did not drain")
            .into_result(),
        Err(LocalFailure::CallbackTimeout)
    );
    connector.shutdown().unwrap();
    assert!(retained_bytes.upgrade().is_none());
    assert!(retained_function.upgrade().is_none());
    assert_reads(&healthy, b"seed", b"healthy", nsclient);
    healthy.shutdown().unwrap();
}
