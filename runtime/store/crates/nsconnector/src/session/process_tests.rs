// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::{CompletionMetadata, CompletionStatus};
use nixl_store_ipc::session::RequestItem;
use std::time::Instant;
#[path = "../../tests/common/mod.rs"]
mod common;
use common::Peer;
fn peer_result(result: ItemResult) -> CompletionResult {
    match result {
        ItemResult::Peer(result) => result,
        other => panic!("{other:?}"),
    }
}

#[test]
fn copy_worker_wake_descriptors_are_close_on_exec() {
    use std::{
        fs,
        process::{Command, Stdio},
        time::Instant,
    };

    const EXEC_CHILD: &str = "NSCONNECTOR_WAKE_FD_EXEC_CHILD";
    const CHECKED: &str = "wake descriptors checked after exec";
    if std::env::var_os(EXEC_CHILD).is_some() {
        // This child creates no connector. Any eventfd here survived exec.
        for entry in fs::read_dir("/proc/self/fd").unwrap() {
            let path = entry.unwrap().path();
            let target = match fs::read_link(&path) {
                Ok(target) => target,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => panic!("cannot inspect {path:?}: {error}"),
            };
            assert_ne!(
                target,
                std::path::Path::new("anon_inode:[eventfd]"),
                "{path:?} survived exec"
            );
        }
        println!("{CHECKED}");
        return;
    }

    let mut peer = Peer::start("normal", 1);
    let connector = Connector::connect(peer.options()).unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "session::process_tests::copy_worker_wake_descriptors_are_close_on_exec",
            "--nocapture",
        ])
        .env(EXEC_CHILD, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(8);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("exec descriptor check did not finish");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains(CHECKED),
        "exec descriptor check failed: {stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn a_full_socket_does_not_block_completion_or_an_independent_attachment() {
    let mut peer = Peer::start("backpressure", 64);
    let mut options = peer.options();
    options.active_calls = 128;
    options.queued_calls = 1;
    options.maximum_key_length = 60_000;
    let (blocked, observed) = mpsc::sync_channel(1);
    let connector = Connector::connect_with(
        options,
        TestHooks {
            flush_blocked: Some(blocked),
            ..Default::default()
        },
    )
    .unwrap();
    let first = connector.submit_size_query(b"seed");
    let second = connector.submit_size_query(b"seed");
    assert!(peer.event().starts_with("REQUEST 1 "));
    assert!(peer.event().starts_with("REQUEST 2 "));
    let key = vec![b'x'; 60_000];
    let tails: Vec<_> = (0..100).map(|_| connector.clear(&key)).collect();
    observed
        .recv_timeout(Duration::from_secs(3))
        .expect("no real WouldBlock was observed");
    peer.command("all");
    assert_eq!(
        peer_result(first.wait().unwrap()).status,
        CompletionStatus::Success
    );
    assert_eq!(
        peer_result(second.wait().unwrap()).status,
        CompletionStatus::Success
    );
    let mut other_peer = Peer::start("normal", 1);
    let other = Connector::connect(other_peer.options()).unwrap();
    assert_eq!(
        other.size_query(b"seed").unwrap().metadata,
        CompletionMetadata::Length(4)
    );
    other.shutdown().unwrap();
    other_peer.finish();
    peer.command("close");
    for tail in tails {
        assert!(matches!(tail.wait().unwrap(), ItemResult::Local(_)));
    }
    connector.shutdown().unwrap();
    peer.finish();
}

fn event_until(peer: &Peer, expected: &str) {
    let until = Instant::now() + Duration::from_secs(8);
    let mut seen = VecDeque::new();
    while Instant::now() < until {
        let event = peer.event();
        if event == expected {
            return;
        }
        if seen.len() == 16 {
            seen.pop_front();
        }
        seen.push_back(event);
    }
    panic!("missing peer event {expected}; last events {seen:?}");
}
fn planned_queries(
    connector: &Connector,
    keys: &[&[u8]],
    since: Instant,
) -> OperationHandle<crate::BatchResult> {
    let (handle, state) = result::pair(Some(connector.shared.identity.clone()));
    let mut call = crate::batch::plan(
        keys,
        keys.iter()
            .map(|_| crate::batch::Input {
                request: Request::SizeQuery,
                memory: None,
                invalid: None,
            })
            .collect(),
        crate::batch::Reply::Many(state),
        &connector.shared.options,
        connector.shared.capacity,
        connector.shared.id(),
    );
    call.since = since;
    connector.enqueue(call);
    handle
}

#[test]
fn queued_deadline_is_local_and_consumes_no_record_identity() {
    let mut peer = Peer::start("hold", 1);
    let mut options = peer.options();
    options.active_calls = 1;
    let timeout = options.operation_timeout;
    let connector = Connector::connect(options).unwrap();
    let active = connector.submit_size_query(b"seed");
    assert!(peer.event().starts_with("REQUEST 1 "));
    let queued = planned_queries(&connector, &[b"expired"], Instant::now() - timeout);
    assert_eq!(
        queued.wait_timeout(Duration::from_secs(3)).unwrap(),
        Some(Ok(vec![ItemResult::Local(LocalFailure::Deadline)]))
    );
    assert_eq!(active.wait_timeout(Duration::ZERO).unwrap(), None);
    assert!(!connector.shared.admission.lock().unwrap().closing);
    peer.command("complete");
    assert_eq!(
        peer_result(active.wait().unwrap()).status,
        CompletionStatus::Success
    );
    let fresh = connector.submit_size_query(b"seed");
    while !peer.event().starts_with("REQUEST 2 ") {}
    peer.command("complete");
    assert_eq!(
        peer_result(fresh.wait().unwrap()).status,
        CompletionStatus::Success
    );
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn execution_deadline_clocks_start_at_dispatch_and_keep_older_slice_clocks() {
    let mut peer = Peer::start("hold", 2);
    let mut options = peer.options();
    options.microbatch_items = 1;
    let (dispatched, clocks) = mpsc::sync_channel(2);
    let connector = Connector::connect_with(
        options,
        TestHooks {
            dispatch_clocks: Some(dispatched),
            ..Default::default()
        },
    )
    .unwrap();
    let dispatch_after = Instant::now();
    let submitted = dispatch_after - Duration::from_secs(1);
    let handle = planned_queries(&connector, &[b"seed", b"missing"], submitted);
    let first = clocks.recv_timeout(Duration::from_secs(3)).unwrap();
    let second = clocks.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(second.len(), 2);
    assert_eq!(first[0], second[0], "later dispatch reset an active clock");
    assert!(
        first[0].1 >= dispatch_after,
        "execution clock includes queued time"
    );
    assert!(second[1].1 >= first[0].1);
    while !peer.event().starts_with("REQUEST 2 ") {}
    peer.command("all");
    let results = handle.wait().unwrap().unwrap();
    assert_eq!(peer_result(results[0]).status, CompletionStatus::Success);
    assert_eq!(
        peer_result(results[1]).status,
        CompletionStatus::ResolveRefusal(nixl_store_types::internal::RefusalDetail::MissingKey)
    );
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn batch_tail_deadline_preserves_completed_and_started_items() {
    use crate::{BatchBuffer, BatchKind, CopyFunction, CopyMode};
    use std::sync::atomic::AtomicBool;
    let mut peer = Peer::start("batch-values", 2);
    let mut options = peer.options();
    options.microbatch_items = 1;
    let age_queue = Arc::new(AtomicBool::new(false));
    let connector = Connector::connect_with(
        options,
        TestHooks {
            age_queue: Some(age_queue.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let (entered, started) = mpsc::sync_channel(1);
    let (resume, resumed) = mpsc::channel();
    let mut cleanup = ResumeAndDrain {
        resume: Some(resume),
        connector: connector.clone(),
    };
    let resumed = Mutex::new(resumed);
    let function: Arc<CopyFunction> = Arc::new(move |source, mut destination| {
        let source = source.as_slice().unwrap();
        if source[0] == 2 {
            entered.send(()).unwrap();
            resumed.lock().unwrap().recv().unwrap();
        }
        destination.as_mut_slice().unwrap().copy_from_slice(source);
        Ok(())
    });
    let sources: Vec<_> = (1..=4)
        .map(|byte| {
            Arc::new(Source {
                bytes: Arc::new(vec![byte, 0, 255]),
                dropped: Arc::new(AtomicBool::new(false)),
            })
        })
        .collect();
    let retained: Vec<_> = sources.iter().map(Arc::downgrade).collect();
    let buffers = sources
        .iter()
        .map(|source| BatchBuffer {
            address: source.bytes.as_ptr().cast_mut(),
            length: source.bytes.len(),
            device: MemoryType::CpuDram,
            context: source.clone(),
        })
        .collect();
    // SAFETY: each context owns its immutable source through actual ended access.
    let handle = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"one", b"two", b"three", b"four"],
            buffers,
            CopyMode::Callback(function),
        )
    };
    drop(sources);
    started.recv_timeout(Duration::from_secs(3)).unwrap();
    while !peer.event().starts_with("REQUEST 3 ") {}
    age_queue.store(true, Ordering::Release);
    connector.shared.notify();
    let until = Instant::now() + Duration::from_secs(3);
    while retained[3].upgrade().is_some() {
        assert!(
            Instant::now() < until,
            "expired tail retained caller context"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(retained[0].upgrade().is_none());
    assert!(retained[1].upgrade().is_some());
    assert!(retained[2].upgrade().is_some());
    assert_eq!(handle.wait_timeout(Duration::ZERO).unwrap(), None);
    assert!(!connector.shared.admission.lock().unwrap().closing);
    cleanup.resume.take().unwrap().send(()).unwrap();
    let results = handle
        .wait_timeout(Duration::from_secs(3))
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(results[3], ItemResult::Local(LocalFailure::Deadline));
    assert!(
        results[..3]
            .iter()
            .all(|item| peer_result(*item).status == CompletionStatus::Success)
    );
    assert!(retained.iter().all(|source| source.upgrade().is_none()));
    assert_eq!(
        connector.size_query(b"three").unwrap().metadata,
        CompletionMetadata::Length(3)
    );
    while !peer.event().starts_with("REQUEST 4 ") {}
    connector.shutdown().unwrap();
    peer.finish();
}

struct ResumeAndDrain {
    resume: Option<mpsc::Sender<()>>,
    connector: Connector,
}
impl Drop for ResumeAndDrain {
    fn drop(&mut self) {
        if let Some(resume) = self.resume.take() {
            let _ = resume.send(());
        }
        let _ = self.connector.shutdown();
    }
}
struct Source {
    bytes: Arc<Vec<u8>>,
    dropped: Arc<std::sync::atomic::AtomicBool>,
}
impl Drop for Source {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}
#[test]
fn failed_sessions_keep_started_data_and_report_excluded_queue_entries() {
    use crate::copy::CopyBarrier;
    use std::sync::atomic::AtomicBool;
    for scenario in ["held-eof", "held-record-fault"] {
        let mut peer = Peer::start(scenario, 4);
        let (entered, starts) = mpsc::sync_channel(4);
        let (queued, queues) = mpsc::sync_channel(8);
        let (resume, resumed) = mpsc::channel();
        let connector = Connector::connect_with(
            peer.options(),
            TestHooks {
                copy_barrier: Some(Arc::new(CopyBarrier {
                    entered,
                    queued,
                    resume: Mutex::new(resumed),
                })),
                ..Default::default()
            },
        )
        .unwrap();
        let first_storage = Arc::new(vec![0, 255, 3, 4]);
        let second_storage = Arc::new(vec![0xfe, 0, 2]);
        let mut cleanup = ResumeAndDrain {
            resume: Some(resume),
            connector: connector.clone(),
        };
        let dropped = Arc::new(AtomicBool::new(false));
        let source = Arc::new(Source {
            bytes: first_storage.clone(),
            dropped: dropped.clone(),
        });
        let retained = Arc::downgrade(&source);
        // SAFETY: the context owns the immutable source through actual ended access.
        let first = unsafe {
            connector.submit_put(
                b"held",
                source.bytes.as_ptr(),
                source.bytes.len(),
                MemoryType::CpuDram,
                source.clone(),
            )
        };
        drop(source);
        let started = starts.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(started.assignment.operation.get(), 1);
        let mapping = started.mapping;
        let second_dropped = Arc::new(AtomicBool::new(false));
        let source = Arc::new(Source {
            bytes: second_storage.clone(),
            dropped: second_dropped.clone(),
        });
        let queued_context = Arc::downgrade(&source);
        // SAFETY: as above; the queued context also owns its source.
        let second = unsafe {
            connector.submit_put(
                b"queued",
                source.bytes.as_ptr(),
                source.bytes.len(),
                MemoryType::CpuDram,
                source.clone(),
            )
        };
        drop(source);
        loop {
            if queues
                .recv_timeout(Duration::from_secs(3))
                .unwrap()
                .operation
                .get()
                == 2
            {
                break;
            }
        }
        let extra = if scenario == "held-record-fault" {
            let good = connector.clear(b"good");
            let bad = connector.clear(b"bad");
            loop {
                if peer.event().starts_with("REQUEST 4 ") {
                    break;
                }
            }
            Some((good, bad))
        } else {
            None
        };
        peer.command("break");
        event_until(&peer, "BROKEN");
        assert!(matches!(
            second.wait_timeout(Duration::from_secs(3)).unwrap(),
            Some(ItemResult::Local(
                LocalFailure::OutcomeUnknown | LocalFailure::ProtocolFault
            ))
        ));
        event_until(&peer, "COPY 2 NotStarted");
        assert!(second_dropped.load(Ordering::Acquire));
        assert!(
            queued_context.upgrade().is_none(),
            "empty queued ticket still retained caller context"
        );
        assert_eq!(first.wait_timeout(Duration::from_millis(20)).unwrap(), None);
        assert!(!dropped.load(Ordering::Acquire));
        assert!(retained.upgrade().is_some());
        assert!(mapping.upgrade().is_some());
        if let Some((good, bad)) = extra {
            assert_eq!(
                peer_result(good.wait().unwrap()).status,
                CompletionStatus::Success
            );
            assert!(matches!(bad.wait().unwrap(), ItemResult::Local(_)));
        }
        peer.command("check");
        event_until(&peer, "ALIVE");
        cleanup.resume.take().unwrap().send(()).unwrap();
        assert!(matches!(
            first.wait_timeout(Duration::from_secs(3)).unwrap(),
            Some(ItemResult::Local(
                LocalFailure::OutcomeUnknown | LocalFailure::ProtocolFault
            ))
        ));
        assert!(dropped.load(Ordering::Acquire));
        assert!(retained.upgrade().is_none());
        event_until(&peer, "COPY 1 Success");
        connector.shutdown().unwrap();
        assert!(mapping.upgrade().is_none());
        // Completed handles remain alive; none retains attachment liveness.
        peer.command("check");
        event_until(&peer, "GONE");
        peer.command("close");
        peer.finish();
    }
}
#[test]
fn a_safe_get_keeps_its_borrow_through_failure_and_unwind() {
    use crate::copy::CopyBarrier;
    use std::sync::atomic::AtomicBool;
    struct Released(Arc<AtomicBool>);
    impl Drop for Released {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    for (unwind, batch, deadline) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (false, false, true),
    ] {
        let mut peer = Peer::start("held-eof", 2);
        let (entered, starts) = mpsc::sync_channel(4);
        let (queued, _queues) = mpsc::sync_channel(4);
        let (resume, resumed) = mpsc::channel();
        let mut options = peer.options();
        if deadline {
            options.operation_timeout = Duration::from_millis(300);
        }
        let connector = Connector::connect_with(
            options,
            TestHooks {
                copy_barrier: Some(Arc::new(CopyBarrier {
                    entered,
                    queued,
                    resume: Mutex::new(resumed),
                })),
                ..Default::default()
            },
        )
        .unwrap();
        let released = Arc::new(AtomicBool::new(false));
        let mut destination = [0xa5; 12];
        std::thread::scope(|scope| {
            // This guard resumes and drains even if an assertion fails. The
            // destination remains allocated outside the scope in that case.
            let mut cleanup = ResumeAndDrain {
                resume: Some(resume),
                connector: connector.clone(),
            };
            let (tx, rx) = mpsc::channel();
            let borrow_released = released.clone();
            let connector = &connector;
            let buffer = &mut destination;
            scope.spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _released = Released(borrow_released);
                    UNWIND_AFTER_SUBMIT.with(|flag| flag.set(unwind));
                    if batch {
                        let mut missing = [0xa5; 8];
                        let results = connector
                            .get_many(&[b"seed", b"missing"], &mut [buffer, &mut missing])
                            .unwrap();
                        assert_eq!(
                            results[1].get_disposition(),
                            Some(GetDisposition::Unchanged)
                        );
                        assert_eq!(missing, [0xa5; 8]);
                        match results[0] {
                            ItemResult::Get(result) => result,
                            _ => unreachable!(),
                        }
                    } else {
                        connector.get(b"seed", buffer)
                    }
                }))
                .map_err(|_| ());
                tx.send(outcome).unwrap();
            });
            let started = starts.recv_timeout(Duration::from_secs(3)).unwrap();
            assert_eq!(started.assignment.operation.get(), 1);
            if deadline {
                let until = Instant::now() + Duration::from_secs(3);
                while !connector.shared.admission.lock().unwrap().closing {
                    assert!(Instant::now() < until, "active operation did not expire");
                    std::thread::sleep(Duration::from_millis(1));
                }
            } else {
                peer.command("break");
                event_until(&peer, "BROKEN");
            }
            assert!(rx.recv_timeout(Duration::from_millis(30)).is_err());
            assert!(
                !released.load(Ordering::Acquire),
                "caller borrow ended under an active copy"
            );
            assert!(started.mapping.upgrade().is_some());
            peer.command("check");
            event_until(&peer, "ALIVE");
            cleanup.resume.take().unwrap().send(()).unwrap();
            let result = rx.recv_timeout(Duration::from_secs(3)).unwrap();
            if unwind {
                assert!(result.is_err());
            } else {
                let result = result.unwrap();
                assert_eq!(
                    result.outcome,
                    Err(if deadline {
                        LocalFailure::Deadline
                    } else {
                        LocalFailure::OutcomeUnknown
                    })
                );
                assert_eq!(result.disposition, GetDisposition::Copied(4));
            }
            connector.shutdown().unwrap();
        });
        assert!(released.load(Ordering::Acquire));
        assert_eq!(&destination[..4], &[0, 255, 2, 3]);
        assert_eq!(&destination[4..], &[0xa5; 8]);
        peer.command("close");
        peer.finish();
    }
}

#[test]
fn test_peer_rejects_detach_while_a_copied_result_is_held() {
    use nixl_store_ipc::completion::AssignedPoll;
    use nixl_store_types::internal::CompletionKind;
    let mut peer = Peer::start("unhinted-get", 1);
    let mut transport = Transport::connect(&peer.options()).unwrap();
    let prepared = transport
        .records
        .prepare(RecordIndex::new(0), CompletionKind::Get)
        .unwrap();
    let assignment = prepared.assignment();
    let (mut assigned, _cancel) = transport.records.dispatch(prepared).unwrap();
    transport
        .channel
        .send(&ConnectorMessage::Requests(Requests {
            items: vec![RequestItem {
                operation: assignment.operation,
                record: assignment.index,
                key: b"seed".to_vec(),
                request: Request::Get(copy_args(4, WireCopy::Auto, WireDevice::CpuDram)),
            }],
        }))
        .unwrap();
    transport.channel.flush().unwrap();
    assert!(!transport.channel.wants_write());
    let until = Instant::now() + Duration::from_secs(3);
    let ready = loop {
        match transport.records.poll_assigned(assigned).unwrap() {
            AssignedPoll::Ready(ready) => break ready,
            AssignedPoll::Waiting(next) => assigned = next,
            other => panic!("expected a GET grant: {other:?}"),
        }
        assert!(Instant::now() < until, "peer did not publish the GET grant");
        thread::sleep(Duration::from_millis(1));
    };
    let grant = ready.grant().unwrap();
    assert_eq!(grant.reference.length(), 4);
    let mapping = transport
        .regions
        .iter()
        .find(|region| region.info().region_id() == grant.reference.region_id())
        .unwrap();
    let mut bytes = [0; 4];
    let (pending, work) = transport
        .records
        .queue_copy(ready, mapping.info(), bytes.len() as u64)
        .unwrap();
    let started = work.try_start().unwrap();
    // SAFETY: queue_copy validated this mapped GET range and destination capacity.
    // The start gate is held; the stack destination and mapping remain live.
    unsafe {
        std::ptr::copy_nonoverlapping(
            mapping
                .mapping()
                .as_ptr()
                .add(usize::try_from(grant.reference.offset()).unwrap()),
            bytes.as_mut_ptr(),
            bytes.len(),
        );
    }
    assert_eq!(bytes, [0, 255, 2, 3]);
    // SAFETY: the synchronous copy ended; no worker retains either range.
    let report = unsafe { started.finish(Ok(())) };
    let _done = transport.records.finish_copy(pending, report).unwrap();
    event_until(&peer, "COPY 1 Success");
    // The peer has copied bytes but deliberately holds its terminal result.
    transport.channel.send(&ConnectorMessage::Detach).unwrap();
    transport.channel.flush().unwrap();
    assert!(!transport.channel.wants_write());
    let stderr = peer.finish_with_status(false);
    assert!(
        stderr.contains("cannot detach with pending operations"),
        "{stderr}"
    );
}

#[test]
fn callback_failure_and_timeout_retain_access_until_actual_return() {
    use crate::copy::CopyBarrier;
    use crate::{CopyFunction, CopyMode};
    for scenario in ["held-eof", "held-record-fault", "timeout"] {
        let mut peer = Peer::start(
            if scenario == "timeout" {
                "held-eof"
            } else {
                scenario
            },
            4,
        );
        let first_bytes = Arc::new(vec![1_u8, 0, 255]);
        let second_bytes = Arc::new(vec![2_u8, 0, 254]);
        let (entered, starts) = mpsc::sync_channel(4);
        let (queued, queues) = mpsc::sync_channel(8);
        let (resume_start, resumed) = mpsc::channel();
        resume_start.send(()).unwrap();
        let mut options = peer.options();
        options.operation_timeout = Duration::from_secs(5);
        options.callback_timeout = Duration::from_millis(50);
        if scenario != "timeout" {
            options.callback_timeout = Duration::from_secs(5);
        }
        let connector = Connector::connect_with(
            options,
            TestHooks {
                copy_barrier: Some(Arc::new(CopyBarrier {
                    entered,
                    queued,
                    resume: Mutex::new(resumed),
                })),
                ..Default::default()
            },
        )
        .unwrap();
        let (release, released) = mpsc::channel();
        let _cleanup = ResumeAndDrain {
            resume: Some(release.clone()),
            connector: connector.clone(),
        };
        let released = Arc::new(Mutex::new(Some(released)));
        let (running, in_function) = mpsc::channel();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let function: Arc<CopyFunction> = {
            let calls = calls.clone();
            let released = released.clone();
            Arc::new(move |source, mut destination| {
                calls.fetch_add(1, Ordering::Relaxed);
                let _ = running.send(());
                let gate = released.lock().unwrap().take();
                if let Some(gate) = gate {
                    let _ = gate.recv();
                }
                destination
                    .as_mut_slice()
                    .unwrap()
                    .copy_from_slice(source.as_slice().unwrap());
                Ok(())
            })
        };
        let retained = Arc::downgrade(&function);
        // SAFETY: the backing byte allocations stay owned through drain.
        let first = unsafe {
            connector.submit_put_with(
                b"held",
                first_bytes.as_ptr(),
                first_bytes.len(),
                MemoryType::CpuDram,
                first_bytes.clone(),
                CopyMode::Callback(function.clone()),
            )
        };
        let started = starts.recv_timeout(Duration::from_secs(3)).unwrap();
        in_function.recv_timeout(Duration::from_secs(3)).unwrap();
        let second = if scenario == "timeout" {
            drop(function);
            None
        } else {
            // SAFETY: `second_bytes` stays owned and immutable through drain.
            let second = unsafe {
                connector.submit_put_with(
                    b"queued",
                    second_bytes.as_ptr(),
                    second_bytes.len(),
                    MemoryType::CpuDram,
                    second_bytes.clone(),
                    CopyMode::Callback(function),
                )
            };
            loop {
                if queues
                    .recv_timeout(Duration::from_secs(3))
                    .unwrap()
                    .operation
                    .get()
                    == 2
                {
                    break;
                }
            }
            Some(second)
        };
        let extra = if scenario == "held-record-fault" {
            let good = connector.clear(b"good");
            let bad = connector.clear(b"bad");
            loop {
                if peer.event().starts_with("REQUEST 4 ") {
                    break;
                }
            }
            Some((good, bad))
        } else {
            None
        };
        if scenario == "timeout" {
            let until = Instant::now() + Duration::from_secs(2);
            loop {
                if connector
                    .shared
                    .admission
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .closing
                {
                    break;
                }
                assert!(
                    Instant::now() < until,
                    "callback start timeout did not close admission"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
            // Observe autonomous closure first; this refusal must not drive the timer.
            assert_eq!(
                connector
                    .clear(b"probe")
                    .wait_timeout(Duration::from_secs(1))
                    .unwrap(),
                Some(ItemResult::Local(LocalFailure::Closed))
            );
        } else {
            peer.command("break");
            event_until(&peer, "BROKEN");
        }
        if let Some(second) = second {
            assert!(matches!(
                second.wait_timeout(Duration::from_secs(3)).unwrap(),
                Some(ItemResult::Local(_))
            ));
            event_until(&peer, "COPY 2 NotStarted");
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(retained.upgrade().is_some());
        assert!(started.mapping.upgrade().is_some());
        assert_eq!(first.wait_timeout(Duration::from_millis(20)).unwrap(), None);
        if let Some((good, bad)) = extra {
            assert_eq!(
                peer_result(good.wait().unwrap()).status,
                CompletionStatus::Success
            );
            assert!(matches!(bad.wait().unwrap(), ItemResult::Local(_)));
        }
        peer.command("check");
        event_until(&peer, "ALIVE");
        release.send(()).unwrap();
        let outcome = first
            .wait_timeout(Duration::from_secs(3))
            .unwrap()
            .unwrap()
            .into_result();
        assert_eq!(
            outcome,
            Err(match scenario {
                "timeout" => LocalFailure::CallbackTimeout,
                "held-record-fault" => LocalFailure::ProtocolFault,
                _ => LocalFailure::OutcomeUnknown,
            })
        );
        event_until(&peer, "COPY 1 Success");
        assert!(retained.upgrade().is_none());
        connector.shutdown().unwrap();
        assert!(started.mapping.upgrade().is_none());
        peer.command("check");
        event_until(&peer, "GONE");
        peer.command("close");
        peer.finish();
    }
}

#[test]
fn replacing_a_registered_function_destroys_it_outside_internal_locks() {
    use crate::CopyFunction;
    use std::sync::atomic::AtomicBool;
    struct OnDrop {
        shared: std::sync::Weak<Shared>,
        unlocked: Arc<AtomicBool>,
    }
    impl Drop for OnDrop {
        fn drop(&mut self) {
            let shared = self.shared.upgrade().unwrap();
            self.unlocked
                .store(shared.functions.try_lock().is_ok(), Ordering::Release);
        }
    }
    let mut peer = Peer::start("values", 1);
    let connector = Connector::connect(peer.options()).unwrap();
    let unlocked = Arc::new(AtomicBool::new(false));
    let marker = OnDrop {
        shared: Arc::downgrade(&connector.shared),
        unlocked: unlocked.clone(),
    };
    let function: Arc<CopyFunction> = Arc::new(move |source, mut destination| {
        let _keep = &marker;
        destination
            .as_mut_slice()
            .unwrap()
            .copy_from_slice(source.as_slice().unwrap());
        Ok(())
    });
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(function))
        .unwrap();
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, None)
        .unwrap();
    assert!(unlocked.load(Ordering::Acquire));
    connector.shutdown().unwrap();
    peer.finish();
}

#[path = "../../tests/common/disposable.rs"]
mod disposable;

#[test]
fn worker_exit_before_start_wakes_progress_and_reports_real_exclusion() {
    use crate::copy::{ExitControl, ExitPoint};
    use crate::{CopyFunction, CopyMode};
    let mut peer = Peer::start("held-eof", 1);
    let mut options = peer.options();
    options.operation_timeout = Duration::from_secs(10);
    let bytes = Arc::new(vec![0_u8, 255, 3]);
    let (entered, at_exit) = mpsc::sync_channel(1);
    let (exit, permitted) = mpsc::channel();
    let connector = Connector::connect_with(
        options,
        TestHooks {
            worker_exit: Some(Arc::new(ExitControl {
                point: ExitPoint::BeforeStart,
                entered,
                release: Mutex::new(permitted),
            })),
            ..Default::default()
        },
    )
    .unwrap();
    let _cleanup = ResumeAndDrain {
        resume: Some(exit.clone()),
        connector: connector.clone(),
    };
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let function: Arc<CopyFunction> = {
        let calls = calls.clone();
        Arc::new(move |_, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
    };
    // SAFETY: bytes remain owned until the result and drain below.
    let handle = unsafe {
        connector.submit_put_with(
            b"unstarted",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
            CopyMode::Callback(function),
        )
    };
    at_exit.recv_timeout(Duration::from_secs(3)).unwrap();
    // The only peer hint is fully published/consumed before we terminate worker.
    event_until(&peer, "GRANT 1 1");
    exit.send(()).unwrap();
    assert_eq!(
        handle.wait_timeout(Duration::from_secs(1)).unwrap(),
        Some(ItemResult::Local(LocalFailure::WorkerFailed)),
        "worker disconnection did not wake the coordinator"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    event_until(&peer, "COPY 1 NotStarted");
    connector.shutdown().unwrap();
    peer.command("check");
    event_until(&peer, "GONE");
    peer.command("close");
    peer.finish();
}

#[test]
fn worker_exit_after_start_keeps_missing_ended_evidence_quarantined() {
    use crate::copy::{CopyBarrier, ExitControl, ExitPoint};
    use crate::{CopyFunction, CopyMode};
    const PROBE: &str = "NSCONNECTOR_LOST_REPORT_PROBE";
    if std::env::var_os(PROBE).is_none() {
        disposable::run(
            "session::process_tests::worker_exit_after_start_keeps_missing_ended_evidence_quarantined",
            PROBE,
        );
        return;
    }
    let mut peer = Peer::start("held-eof", 1);
    let mut options = peer.options();
    options.operation_timeout = Duration::from_secs(10);
    let bytes = Arc::new(vec![0_u8, 255, 3]);
    let (entered, starts) = mpsc::sync_channel(1);
    let (queued, _queues) = mpsc::sync_channel(1);
    let (resume, resumed) = mpsc::channel();
    resume.send(()).unwrap();
    let (exiting, at_exit) = mpsc::sync_channel(1);
    let (exit, permitted) = mpsc::channel();
    let connector = Connector::connect_with(
        options,
        TestHooks {
            copy_barrier: Some(Arc::new(CopyBarrier {
                entered,
                queued,
                resume: Mutex::new(resumed),
            })),
            worker_exit: Some(Arc::new(ExitControl {
                point: ExitPoint::AfterStart,
                entered: exiting,
                release: Mutex::new(permitted),
            })),
            ..Default::default()
        },
    )
    .unwrap();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let function: Arc<CopyFunction> = {
        let calls = calls.clone();
        Arc::new(move |_, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
    };
    // SAFETY: this deliberate lost-report process keeps bytes allocated until exit.
    let handle = unsafe {
        connector.submit_put_with(
            b"lost",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
            CopyMode::Callback(function),
        )
    };
    let started = starts.recv_timeout(Duration::from_secs(3)).unwrap();
    at_exit.recv_timeout(Duration::from_secs(3)).unwrap();
    event_until(&peer, "GRANT 1 1");
    exit.send(()).unwrap();
    let until = Instant::now() + Duration::from_secs(2);
    loop {
        let closing = connector.shared.admission.lock().unwrap().closing;
        if closing {
            break;
        }
        assert!(Instant::now() < until, "worker exit was not detected");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        handle.wait_timeout(Duration::from_millis(30)).unwrap(),
        None
    );
    assert!(started.mapping.upgrade().is_some());
    peer.command("check");
    event_until(&peer, "ALIVE");
    peer.command("pending");
    event_until(&peer, "PENDING");
    // No invented CopyDone or early readiness can release this unknown assignment.
    peer.command("close");
    peer.finish();
    std::mem::forget(bytes); // preserve the unchecked caller-memory promise to process exit
    // The quarantined coordinator intentionally stays alive in this disposable process.
}

#[test]
fn an_ended_callback_does_not_expire_while_its_report_waits_for_the_coordinator() {
    use crate::{CopyFunction, CopyMode};
    let mut peer = Peer::start("values", 2);
    let (paused, pause_seen) = mpsc::sync_channel(1);
    let (resume_progress, progress) = mpsc::channel();
    let (reported, report_seen) = mpsc::sync_channel(1);
    let (release, released) = mpsc::channel();
    let mut options = peer.options();
    options.callback_timeout = Duration::from_millis(200);
    let connector = Connector::connect_with(
        options,
        TestHooks {
            coordinator_pause: Some(Arc::new(ProgressPause {
                entered: paused,
                resume: Mutex::new(progress),
            })),
            report_written: Some(reported),
            ..Default::default()
        },
    )
    .unwrap();
    struct Release {
        worker: mpsc::Sender<()>,
        progress: mpsc::Sender<()>,
        connector: Connector,
    }
    impl Drop for Release {
        fn drop(&mut self) {
            let _ = self.worker.send(());
            let _ = self.progress.send(());
            let _ = self.connector.shutdown();
        }
    }
    let _cleanup = Release {
        worker: release.clone(),
        progress: resume_progress.clone(),
        connector: connector.clone(),
    };
    let released = Mutex::new(released);
    let function: Arc<CopyFunction> = Arc::new(move |source, mut destination| {
        let _ = released.lock().unwrap().recv();
        destination
            .as_mut_slice()
            .unwrap()
            .copy_from_slice(source.as_slice().unwrap());
        Ok(())
    });
    let bytes = Arc::new(vec![1, 0, 255]);
    // SAFETY: immutable backing stays owned through readiness and cleanup.
    let handle = unsafe {
        connector.submit_put_with(
            b"clock",
            bytes.as_ptr(),
            bytes.len(),
            MemoryType::CpuDram,
            bytes.clone(),
            CopyMode::Callback(function),
        )
    };
    pause_seen.recv_timeout(Duration::from_secs(3)).unwrap();
    release.send(()).unwrap();
    report_seen.recv_timeout(Duration::from_secs(3)).unwrap();
    // Positive evidence: Finished is already queued, but coordinator still has Started.
    std::thread::sleep(Duration::from_millis(250));
    resume_progress.send(()).unwrap();
    assert_eq!(
        handle
            .wait_timeout(Duration::from_secs(3))
            .unwrap()
            .unwrap()
            .into_result()
            .unwrap()
            .status,
        CompletionStatus::Success
    );
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn vram_without_registered_copy_fn_reports_copy_function_missing_after_peer_refusals() {
    use crate::{CopyDetail, RefusalDetail};

    let mut peer = Peer::start("values", 4);
    let connector = Connector::connect_with(peer.options(), TestHooks::default()).unwrap();

    // Put with Vram and no registered copy fn -> CopyFailed(CopyFunctionMissing)
    let src = Arc::new(vec![1_u8, 2, 3]);
    // SAFETY: `src` stays owned and immutable until handle readiness.
    let put = unsafe {
        connector.submit_put(
            b"vram-put",
            src.as_ptr(),
            src.len(),
            MemoryType::Vram,
            src.clone(),
        )
    };
    assert_eq!(
        put.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::CopyFailed(CopyDetail::CopyFunctionMissing)
    );

    // Get on existing key with Vram and no registered copy fn -> CopyFailed(CopyFunctionMissing) + Unchanged
    let mut dst = [0xa5_u8; 8];
    // SAFETY: `dst` stays exclusive and live until handle readiness.
    let get = unsafe {
        connector.submit_get(
            b"seed",
            dst.as_mut_ptr(),
            dst.len(),
            MemoryType::Vram,
            Arc::new(()),
        )
    };
    let get_result = get.wait().unwrap();
    assert_eq!(
        get_result.into_result().unwrap().status,
        CompletionStatus::CopyFailed(CopyDetail::CopyFunctionMissing)
    );
    assert_eq!(
        get_result.get_disposition(),
        Some(GetDisposition::Unchanged)
    );
    assert_eq!(dst, [0xa5; 8]);

    // MissingKey takes precedence over NoCopyFnRegistered
    // SAFETY: `dst` stays exclusive and live until handle readiness.
    let missing = unsafe {
        connector.submit_get(
            b"absent",
            dst.as_mut_ptr(),
            dst.len(),
            MemoryType::Vram,
            Arc::new(()),
        )
    };
    let missing_result = missing.wait().unwrap();
    assert_eq!(
        missing_result.into_result().unwrap().status,
        CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey)
    );
    assert_eq!(
        missing_result.get_disposition(),
        Some(GetDisposition::Unchanged)
    );

    // BufferTooSmall takes precedence over NoCopyFnRegistered
    let mut small = [0x44_u8; 2];
    // SAFETY: `small` stays exclusive and live until handle readiness.
    let too_small = unsafe {
        connector.submit_get(
            b"seed",
            small.as_mut_ptr(),
            small.len(),
            MemoryType::Vram,
            Arc::new(()),
        )
    };
    let too_small_result = too_small.wait().unwrap();
    assert_eq!(
        too_small_result.into_result().unwrap().status,
        CompletionStatus::ResolveRefusal(RefusalDetail::BufferTooSmall)
    );
    assert_eq!(
        too_small_result.get_disposition(),
        Some(GetDisposition::Unchanged)
    );

    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn vram_missing_copy_fn_handles_teardown_and_deadline_after_copy_done() {
    for deadline in [false, true] {
        let mut peer = Peer::start("hold-failed-copy", 2);
        let mut options = peer.options();
        if deadline {
            options.operation_timeout = Duration::from_millis(200);
        }
        let connector = Connector::connect_with(options, TestHooks::default()).unwrap();
        let mut dst = [0x66_u8; 8];
        // SAFETY: `dst` stays exclusive and live until handle readiness and shutdown.
        let get = unsafe {
            connector.submit_get(
                b"seed",
                dst.as_mut_ptr(),
                dst.len(),
                MemoryType::Vram,
                Arc::new(()),
            )
        };
        event_until(&peer, "COPY 1 Failed(NoCopyFnRegistered)");
        if !deadline {
            peer.command("break");
            event_until(&peer, "BROKEN");
        }
        let res = get.wait_timeout(Duration::from_secs(3)).unwrap().unwrap();
        assert_eq!(res.get_disposition(), Some(GetDisposition::Unchanged));
        assert_eq!(
            res.into_result(),
            Err(if deadline {
                LocalFailure::Deadline
            } else {
                LocalFailure::OutcomeUnknown
            })
        );
        assert_eq!(dst, [0x66; 8]);
        connector.shutdown().unwrap();
        if !deadline {
            peer.command("close");
        }
        peer.finish();
    }
}
