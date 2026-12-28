// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]
mod common;
#[path = "common/disposable.rs"]
mod disposable;
use common::Peer;
use nixl_store_nsconnector::{
    BatchResult, CompletionMetadata, CompletionResult, CompletionStatus, ConnectError, Connector,
    CopyMode, GetDisposition, GetResult, ItemResult, LocalFailure,
};
use std::time::Duration;

fn peer_result(result: ItemResult) -> nixl_store_nsconnector::CompletionResult {
    match result {
        ItemResult::Peer(result) => result,
        other => panic!("{other:?}"),
    }
}
#[test]
fn metadata_results_survive_record_reuse_and_observers_do_not_drive_progress() {
    let mut peer = Peer::start("normal", 1);
    let mut options = peer.options();
    options.maximum_key_length = nixl_store_ipc::session::MAX_PAYLOAD as usize + 1;
    assert!(matches!(
        Connector::connect(options.clone()),
        Err(ConnectError::InvalidOptions)
    ));
    options.maximum_key_length = nixl_store_ipc::session::MAX_PAYLOAD as usize;
    let connector = Connector::connect(options).unwrap();
    assert_eq!(
        connector.clear(&vec![0; 65_536]).wait().unwrap(),
        ItemResult::Local(LocalFailure::InvalidInput)
    );
    let first = connector.submit_size_query(b"seed");
    assert!(peer.event().starts_with("REQUEST 1 "));
    assert_eq!(peer.event(), "DONE 1");
    // The peer completed before the application observed the handle.
    assert_eq!(
        peer_result(first.wait().unwrap()).metadata,
        CompletionMetadata::Length(4)
    );
    let clone = connector.clone();
    for operation in 2..=20 {
        drop(clone.submit_size_query(b"seed"));
        assert!(peer.event().starts_with(&format!("REQUEST {operation} ")));
        assert_eq!(peer.event(), format!("DONE {operation}"));
    }
    let clear = connector.clear(b"seed");
    assert_eq!(
        peer_result(clear.wait().unwrap()).status,
        CompletionStatus::Success
    );
    assert_eq!(
        connector.size_query(b"seed").unwrap().status,
        CompletionStatus::ResolveRefusal(nixl_store_nsconnector::RefusalDetail::MissingKey)
    );
    // Retaining a completed handle did not consume the single record.
    assert_eq!(
        peer_result(first.wait().unwrap()).metadata,
        CompletionMetadata::Length(4)
    );
    connector.shutdown().unwrap();
    while peer.event() != "DETACH" {}
    peer.finish();
}
#[test]
fn admission_is_bounded_and_wait_timeout_does_not_cancel() {
    let mut peer = Peer::start("hold", 1);
    let mut options = peer.options();
    options.active_calls = 2;
    options.queued_calls = 1;
    let connector = Connector::connect(options).unwrap();
    let first = connector.submit_size_query(b"seed");
    assert!(peer.event().starts_with("REQUEST 1 "));
    let second = connector.submit_size_query(b"seed");
    let third = connector.clear(b"missing");
    assert_eq!(
        connector.clear(b"extra").wait().unwrap(),
        ItemResult::Local(LocalFailure::Busy)
    );
    assert!(
        first
            .wait_timeout(Duration::from_millis(20))
            .unwrap()
            .is_none()
    );
    peer.command("complete");
    assert_eq!(peer.event(), "DONE 1");
    assert!(peer.event().starts_with("REQUEST 2 "));
    assert_eq!(
        peer_result(first.wait().unwrap()).status,
        CompletionStatus::Success
    );
    peer.command("complete");
    assert_eq!(peer.event(), "DONE 2");
    assert!(peer.event().starts_with("REQUEST 3 "));
    peer.command("complete");
    assert_eq!(
        peer_result(second.wait().unwrap()).status,
        CompletionStatus::Success
    );
    assert_eq!(
        peer_result(third.wait().unwrap()).status,
        CompletionStatus::ResolveRefusal(nixl_store_nsconnector::RefusalDetail::MissingKey)
    );
    let last = connector.submit_size_query(b"seed");
    while !peer.event().starts_with("REQUEST 4 ") {}
    drop(connector);
    peer.command("complete");
    assert_eq!(
        peer_result(last.wait().unwrap()).status,
        CompletionStatus::Success
    );
    while peer.event() != "DETACH" {}
    peer.finish();
}
#[test]
fn cleanup_preserves_an_unhinted_terminal_after_eof_or_protocol_fault() {
    for scenario in ["close-unhinted", "record-fault", "notification-fault"] {
        let mut peer = Peer::start(scenario, 2);
        let connector = Connector::connect(peer.options()).unwrap();
        let good = connector.clear(b"seed");
        let failed = connector.clear(b"other");
        assert_eq!(
            peer_result(good.wait().unwrap()).status,
            CompletionStatus::Success,
            "{scenario}"
        );
        assert!(matches!(
            failed.wait().unwrap(),
            ItemResult::Local(LocalFailure::OutcomeUnknown | LocalFailure::ProtocolFault)
        ));
        assert_eq!(
            connector.clear(b"new").wait().unwrap(),
            ItemResult::Local(LocalFailure::Closed)
        );
        connector.shutdown().unwrap();
        peer.finish();
    }
}
#[test]
fn queued_shutdown_keeps_local_work_moving_past_one_service_budget() {
    use std::future::Future;
    use std::sync::{Arc, Mutex, mpsc};
    use std::task::{Context, Wake, Waker};
    struct PauseWake {
        entered: mpsc::Sender<()>,
        resume: Mutex<mpsc::Receiver<()>>,
    }
    impl Wake for PauseWake {
        fn wake(self: Arc<Self>) {
            self.entered.send(()).unwrap();
            let _ = self.resume.lock().unwrap().recv();
        }
    }
    let mut peer = Peer::start("hold", 1);
    let mut options = peer.options();
    options.active_calls = 256;
    options.queued_calls = 0;
    let connector = Connector::connect(options).unwrap();
    let mut first = connector.submit_size_query(b"seed");
    assert!(peer.event().starts_with("REQUEST 1 "));
    let (entered, waiting) = mpsc::channel();
    let (resume, resumed) = mpsc::channel();
    let waker = Waker::from(Arc::new(PauseWake {
        entered,
        resume: Mutex::new(resumed),
    }));
    assert!(
        std::pin::Pin::new(&mut first)
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
    );
    peer.command("complete");
    waiting.recv_timeout(Duration::from_secs(3)).unwrap();
    // The coordinator is in wake code outside its locks. Queue one coalesced burst.
    let tails: Vec<_> = (0..150).map(|_| connector.clear(b"queued")).collect();
    let owner = connector.clone();
    let (tx, rx) = mpsc::channel();
    let shutdown = std::thread::spawn(move || {
        tx.send(owner.shutdown()).unwrap();
    });
    let until = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        if connector
            .clear(b"gate")
            .wait_timeout(Duration::ZERO)
            .unwrap()
            == Some(ItemResult::Local(LocalFailure::Closed))
        {
            break;
        }
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    resume.send(()).unwrap();
    assert_eq!(
        peer_result(first.wait().unwrap()).status,
        CompletionStatus::Success
    );
    rx.recv_timeout(Duration::from_secs(3))
        .expect("local budget tail stalled drain")
        .unwrap();
    shutdown.join().unwrap();
    for tail in tails {
        assert_eq!(
            tail.wait().unwrap(),
            ItemResult::Local(LocalFailure::Closed)
        );
    }
    peer.finish();
}

#[test]
fn inherited_session_entry_and_drop_reject_use_in_a_disposable_child() {
    const PROBE: &str = "NSCONNECTOR_FORK_PROBE";
    if std::env::var_os(PROBE).is_some() {
        let mut peer = Peer::start("hold", 1);
        let connector = Connector::connect(peer.options()).unwrap();
        let pending = connector.submit_size_query(b"seed");
        assert!(peer.event().starts_with("REQUEST 1 "));
        let ready = connector.clear(&vec![0; 4097]);
        assert_eq!(
            ready.wait(),
            Ok(ItemResult::Local(LocalFailure::InvalidInput))
        );
        // SAFETY: disposable process; child tests only PID rejection and then _exit.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            use nixl_store_nsconnector::{BatchBuffer, BatchKind, MemoryType};
            use std::{
                panic::{AssertUnwindSafe, catch_unwind},
                sync::{
                    Arc,
                    atomic::{AtomicUsize, Ordering},
                },
            };
            struct RefusedDrop {
                connector: Connector,
                observed: Arc<AtomicUsize>,
                bit: usize,
                panics: bool,
            }
            impl Drop for RefusedDrop {
                fn drop(&mut self) {
                    let submit = self.connector.clear(b"nested-child").wait();
                    let shutdown = self.connector.shutdown();
                    if submit == Ok(ItemResult::Local(LocalFailure::PostFork))
                        && shutdown == Err(LocalFailure::PostFork)
                    {
                        self.observed.fetch_or(self.bit, Ordering::Relaxed);
                    }
                    if self.panics {
                        panic!("deliberate post-fork argument destructor panic");
                    }
                }
            }
            let mut cleanup = true;
            for case in ["single", "batch", "mode"] {
                let observed = Arc::new(AtomicUsize::new(0));
                let probe = |bit, panics| {
                    Arc::new(RefusedDrop {
                        connector: connector.clone(),
                        observed: observed.clone(),
                        bit,
                        panics,
                    })
                };
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    let capture = probe(1, case == "mode");
                    let mode = CopyMode::Callback(Arc::new(move |source, mut destination| {
                        let _keep = &capture;
                        destination
                            .as_mut_slice()
                            .unwrap()
                            .copy_from_slice(source.as_slice().unwrap());
                        Ok(())
                    }));
                    // SAFETY: inherited APIs reject by PID before buffer access.
                    unsafe {
                        match case {
                            "single" => connector
                                .submit_put_with(
                                    b"child",
                                    b"v".as_ptr(),
                                    1,
                                    MemoryType::CpuDram,
                                    probe(2, true),
                                    mode,
                                )
                                .wait()
                                .unwrap()
                                .into_result()
                                .map(|_| ()),
                            "batch" => connector
                                .submit_many(
                                    BatchKind::Put,
                                    &[b"first", b"later"],
                                    [probe(2, true), probe(4, false)]
                                        .into_iter()
                                        .map(|context| BatchBuffer {
                                            address: b"v".as_ptr().cast_mut(),
                                            length: 1,
                                            device: MemoryType::CpuDram,
                                            context,
                                        })
                                        .collect(),
                                    mode,
                                )
                                .wait()
                                .unwrap()
                                .map(|_| ()),
                            _ => connector.put_with(b"child", b"v", mode).map(|_| ()),
                        }
                    }
                }));
                let returned = matches!(outcome, Ok(Err(LocalFailure::PostFork)));
                let mask = observed.load(Ordering::Relaxed);
                let expected = match case {
                    "single" => 3,
                    "batch" => 7,
                    _ => 1,
                };
                if !returned || mask != expected {
                    eprintln!(
                        "{case}: PostFork returned={returned}, destructor mask={mask}/{expected}"
                    );
                    cleanup = false;
                }
            }
            let mut destination = [0xa5; 4];
            let get = connector.get(b"seed", &mut destination);
            let batch_get_with =
                connector.get_many_with(&[b"seed"], &mut [&mut destination[..]], CopyMode::Auto);
            let valid = cleanup
                && connector.clear(b"child").wait()
                    == Ok(ItemResult::Local(LocalFailure::PostFork))
                && connector.size_query(b"seed") == Err(LocalFailure::PostFork)
                && connector.size_query_many(&[b"seed"]) == Err(LocalFailure::PostFork)
                && connector.put(b"child", b"value") == Err(LocalFailure::PostFork)
                && connector.upsert(b"child", b"value") == Err(LocalFailure::PostFork)
                && connector.put_many_with(&[b"child"], &[b"value"], CopyMode::Auto)
                    == Err(LocalFailure::PostFork)
                && batch_get_with == Err(LocalFailure::PostFork)
                && get.outcome == Err(LocalFailure::PostFork)
                && get.disposition == GetDisposition::Unchanged
                && destination == [0xa5; 4]
                && pending.wait() == Err(LocalFailure::PostFork)
                && pending.wait_timeout(Duration::ZERO) == Err(LocalFailure::PostFork)
                && ready.wait() == Err(LocalFailure::PostFork)
                && {
                    use std::{
                        future::Future,
                        pin::Pin,
                        task::{Context, Poll, Waker},
                    };
                    let mut inherited = pending.clone();
                    Pin::new(&mut inherited).poll(&mut Context::from_waker(Waker::noop()))
                        == Poll::Ready(Err(LocalFailure::PostFork))
                }
                && connector.register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, None)
                    == Err(LocalFailure::PostFork)
                && connector.clear_copy_fns() == Err(LocalFailure::PostFork)
                && connector.shutdown() == Err(LocalFailure::PostFork);
            drop(pending);
            drop(connector);
            // SAFETY: terminate without running inherited thread/runtime teardown.
            unsafe { libc::_exit(if valid { 0 } else { 1 }) };
        }
        let until = std::time::Instant::now() + Duration::from_secs(3);
        let mut status = 0;
        loop {
            // SAFETY: wait only for our known child, with a live status pointer.
            let result = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
            if result == pid {
                break;
            }
            if std::time::Instant::now() >= until {
                // SAFETY: kill/reap only the child created above.
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                    libc::waitpid(pid, &mut status, 0);
                }
                panic!("inherited API or drop took an inherited lock");
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(status, 0);
        peer.command("complete");
        assert_eq!(
            peer_result(pending.wait().unwrap()).status,
            CompletionStatus::Success
        );
        connector.shutdown().unwrap();
        peer.finish();
        return;
    }
    disposable::run(
        "inherited_session_entry_and_drop_reject_use_in_a_disposable_child",
        PROBE,
    );
}

#[test]
fn a_completion_waker_cannot_block_its_own_connector() {
    const PROBE: &str = "NSCONNECTOR_BLOCKING_WAKE_PROBE";
    if std::env::var_os(PROBE).is_none() {
        disposable::run("a_completion_waker_cannot_block_its_own_connector", PROBE);
        return;
    }
    use std::future::Future;
    use std::sync::{Arc, Mutex, mpsc};
    use std::task::{Context, Wake, Waker};
    struct Observed {
        calls: [Result<CompletionResult, LocalFailure>; 6],
        batches: [BatchResult; 3],
        get: [GetResult; 2],
        shutdown: [Result<(), LocalFailure>; 2],
        independent_get: GetResult,
        independent_bytes: [u8; 4],
    }
    struct BlockingWake {
        connector: Connector,
        independent: Connector,
        source: Vec<u8>,
        destination: Mutex<[u8; 8]>,
        result: mpsc::Sender<Observed>,
    }
    impl Wake for BlockingWake {
        fn wake(self: Arc<Self>) {
            let put_with = self
                .connector
                .put_with(b"wake-put-with", &self.source, CopyMode::Auto);
            let upsert_with =
                self.connector
                    .upsert_with(b"wake-upsert-with", &self.source, CopyMode::Auto);
            let get_with = self.connector.get_with(
                b"seed",
                &mut *self.destination.lock().unwrap(),
                CopyMode::Auto,
            );
            let put = self.connector.put(b"wake-put", &self.source);
            let upsert = self.connector.upsert(b"wake-upsert", &self.source);
            let get = self
                .connector
                .get(b"seed", &mut *self.destination.lock().unwrap());
            let size = self.connector.size_query(b"seed");
            let batch = self.connector.size_query_many(&[b"seed"]);
            let batch_put_with =
                self.connector
                    .put_many_with(&[b"wake-put-with"], &[&self.source], CopyMode::Auto);
            let batch_get_with = {
                let mut destination = self.destination.lock().unwrap();
                self.connector.get_many_with(
                    &[b"seed"],
                    &mut [&mut destination[..]],
                    CopyMode::Auto,
                )
            };
            let own = self.connector.shutdown();
            let other_put = self.independent.put(b"other", &self.source);
            let mut independent_bytes = [0; 4];
            let independent_get = self.independent.get(b"other", &mut independent_bytes);
            let other = self.independent.shutdown();
            self.result
                .send(Observed {
                    calls: [put, upsert, put_with, upsert_with, size, other_put],
                    batches: [batch, batch_put_with, batch_get_with],
                    get: [get, get_with],
                    shutdown: [own, other],
                    independent_get,
                    independent_bytes,
                })
                .unwrap();
        }
    }
    struct Drain(Connector);
    impl Drop for Drain {
        fn drop(&mut self) {
            let _ = self.0.shutdown();
        }
    }
    let mut peer = Peer::start("hold", 1);
    let connector = Connector::connect(peer.options()).unwrap();
    let mut independent_peer = Peer::start("values", 1);
    let independent = Connector::connect(independent_peer.options()).unwrap();
    let mut first = connector.submit_size_query(b"seed");
    assert!(peer.event().starts_with("REQUEST 1 "));
    let (sent, received) = mpsc::channel();
    let observer = Arc::new(BlockingWake {
        connector: connector.clone(),
        independent,
        source: vec![0, 255, 3, 4],
        destination: Mutex::new([0xa5; 8]),
        result: sent,
    });
    let waker = Waker::from(observer.clone());
    // Drain before observer/storage destruction, including assertion failures.
    // A true self-deadlock is contained by the outer disposable-child deadline.
    let _drain = Drain(connector.clone());
    assert!(
        std::pin::Pin::new(&mut first)
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
    );
    peer.command("complete");
    let observed = received
        .recv_timeout(Duration::from_secs(3))
        .expect("blocking calls in the completion waker did not return");
    for (method, outcome) in ["put", "upsert", "put_with", "upsert_with", "size_query"]
        .into_iter()
        .zip(&observed.calls[..5])
    {
        assert_eq!(*outcome, Err(LocalFailure::Reentrant), "{method}");
    }
    for (method, outcome) in ["size_query_many", "put_many_with", "get_many_with"]
        .into_iter()
        .zip(observed.batches)
    {
        assert_eq!(outcome, Err(LocalFailure::Reentrant), "{method}");
    }
    for get in observed.get {
        assert_eq!(get.outcome, Err(LocalFailure::Reentrant));
        assert_eq!(get.disposition, GetDisposition::Unchanged);
    }
    assert_eq!(observed.shutdown, [Err(LocalFailure::Reentrant), Ok(())]);
    assert_eq!(observed.calls[5].unwrap().status, CompletionStatus::Success);
    assert_eq!(
        observed.independent_get.outcome.unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(
        observed.independent_get.disposition,
        GetDisposition::Copied(4)
    );
    assert_eq!(observed.independent_bytes, [0, 255, 3, 4]);
    assert_eq!(
        peer_result(first.wait().unwrap()).status,
        CompletionStatus::Success
    );
    // Rejected calls must not consume IDs, close admission or stop progress.
    assert_eq!(peer.event(), "DONE 1");
    let next = connector.submit_size_query(b"seed");
    let request = peer.event();
    assert!(
        request.starts_with("REQUEST 2 ") && request.ends_with("SizeQuery COPY=none"),
        "{request}"
    );
    peer.command("complete");
    assert_eq!(
        peer_result(next.wait().unwrap()).status,
        CompletionStatus::Success
    );
    connector.shutdown().unwrap();
    assert_eq!(*observer.destination.lock().unwrap(), [0xa5; 8]);
    peer.finish();
    independent_peer.finish();
}
