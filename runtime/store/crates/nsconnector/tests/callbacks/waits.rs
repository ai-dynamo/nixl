// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::{Gate, Peer, ReleaseAndDrain, disposable, wait};
use nixl_store_nsconnector::{
    BatchBuffer, BatchKind, BatchResult, CompletionStatus, CopyFunction, CopyMode, ItemResult,
    LocalFailure, MemoryType, OperationHandle,
};
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Condvar, Mutex, mpsc},
    task::{Context, Poll, Waker},
    time::Duration,
};

fn reject_pending<T: Clone + std::fmt::Debug + PartialEq>(handle: OperationHandle<T>, timed: bool) {
    let mut observer = handle.clone();
    assert!(
        Pin::new(&mut observer)
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending(),
        "nonblocking observation must remain available within a callback"
    );
    for observer in [handle, observer] {
        if timed {
            for timeout in [Duration::ZERO, Duration::from_millis(100)] {
                assert_eq!(
                    observer.wait_timeout(timeout),
                    Err(LocalFailure::Reentry),
                    "a callback waited on an existing pending attachment handle"
                );
            }
        } else {
            assert_eq!(
                observer.wait(),
                Err(LocalFailure::Reentry),
                "a callback waited on an existing pending attachment handle"
            );
        }
    }
}

struct WaitOnDrop {
    target: Arc<Mutex<Option<OperationHandle<ItemResult>>>>,
    timed: bool,
    // Own the caller's immutable source until worker-side destruction.
    _bytes: Arc<Vec<u8>>,
}
impl Drop for WaitOnDrop {
    fn drop(&mut self) {
        let target = self.target.lock().unwrap().take().unwrap();
        reject_pending(target, self.timed);
    }
}

fn check_existing_pending_handles(timed: bool) {
    for from_drop in [false, true] {
        for queued in [false, true] {
            let mut peer = Peer::start("values", 4);
            let connector = nixl_store_nsconnector::Connector::connect(peer.options()).unwrap();
            let mut other_peer = Peer::start("values", 1);
            let other = nixl_store_nsconnector::Connector::connect(other_peer.options()).unwrap();
            let ready = connector.submit_size_query(b"seed");
            assert_eq!(
                ready.wait().unwrap().into_result().unwrap().status,
                CompletionStatus::Success
            );
            let bytes = Arc::new(b"value".to_vec());
            let retained = Arc::downgrade(&bytes);
            let gate: Gate = Arc::new((Mutex::new(false), Condvar::new()));
            let _cleanup = ReleaseAndDrain {
                gate: gate.clone(),
                connectors: vec![connector.clone(), other.clone()],
            };
            let target = Arc::new(Mutex::new(None));
            let batch_target: Arc<Mutex<Option<OperationHandle<BatchResult>>>> =
                Arc::new(Mutex::new(None));
            let (entered, starts) = mpsc::channel();
            let function: Arc<CopyFunction> = {
                let gate = gate.clone();
                let target = target.clone();
                let batch_target = batch_target.clone();
                let retained = retained.clone();
                let other = other.clone();
                Arc::new(move |source, mut destination| {
                    entered.send(()).unwrap();
                    wait(&gate);
                    // A completed handle with the same owner is safe to read.
                    assert_eq!(
                        ready.wait().unwrap().into_result().unwrap().status,
                        CompletionStatus::Success
                    );
                    assert!(ready.wait_timeout(Duration::ZERO).unwrap().is_some());
                    let mut completed = ready.clone();
                    assert!(matches!(
                        Pin::new(&mut completed).poll(&mut Context::from_waker(Waker::noop())),
                        Poll::Ready(Ok(_))
                    ));
                    // The restriction is per attachment, not per callback thread.
                    let independent = other.submit_size_query(b"seed");
                    let result = if timed {
                        independent
                            .wait_timeout(Duration::from_secs(3))
                            .unwrap()
                            .unwrap()
                    } else {
                        independent.wait().unwrap()
                    };
                    assert_eq!(
                        result.into_result().unwrap().status,
                        CompletionStatus::Success
                    );
                    if !from_drop {
                        let pending = target.lock().unwrap().take().unwrap();
                        reject_pending(pending, timed);
                        assert!(
                            retained.upgrade().is_some(),
                            "rejection released active memory"
                        );
                    }
                    if let Some(batch) = batch_target.lock().unwrap().take() {
                        reject_pending(batch, timed);
                    }
                    destination
                        .as_mut_slice()
                        .unwrap()
                        .copy_from_slice(source.as_slice().unwrap());
                    Ok(())
                })
            };
            let context: Arc<dyn Send + Sync> = if from_drop {
                Arc::new(WaitOnDrop {
                    target: target.clone(),
                    timed,
                    _bytes: bytes.clone(),
                })
            } else {
                bytes.clone()
            };
            // SAFETY: context owns the source until worker access and destruction end.
            let first = unsafe {
                connector.submit_put_with(
                    b"first",
                    bytes.as_ptr(),
                    bytes.len(),
                    MemoryType::CpuDram,
                    context,
                    CopyMode::Callback(function),
                )
            };
            starts.recv_timeout(Duration::from_secs(3)).unwrap();
            let batch = if !from_drop && !queued {
                // SAFETY: the batch context retains this immutable source through readiness.
                let batch = unsafe {
                    connector.submit_many(
                        BatchKind::Put,
                        &[b"batch"],
                        vec![BatchBuffer {
                            address: bytes.as_ptr().cast_mut(),
                            length: bytes.len(),
                            device: MemoryType::CpuDram,
                            context: bytes.clone(),
                        }],
                        CopyMode::Auto,
                    )
                };
                while !peer.event().starts_with("REQUEST 3 ") {}
                *batch_target.lock().unwrap() = Some(batch.clone());
                Some(batch)
            } else {
                None
            };
            let mut observer = first.clone();
            let pending = if queued {
                // SAFETY: this operation also retains the same immutable source.
                let second = unsafe {
                    connector.submit_put(
                        b"queued",
                        bytes.as_ptr(),
                        bytes.len(),
                        MemoryType::CpuDram,
                        bytes.clone(),
                    )
                };
                // The second copy is admitted behind the active callback.
                while !peer.event().starts_with("REQUEST 3 ") {}
                drop(first);
                second
            } else {
                first
            };
            let target_observer = pending.clone();
            *target.lock().unwrap() = Some(pending);
            drop(bytes);
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
            assert_eq!(
                observer
                    .wait_timeout(Duration::from_secs(3))
                    .unwrap()
                    .expect("callback did not return after rejecting its wait")
                    .into_result()
                    .unwrap()
                    .status,
                CompletionStatus::Success,
                "from_drop={from_drop}, queued={queued}, timed={timed}"
            );
            assert!(matches!(
                Pin::new(&mut observer).poll(&mut Context::from_waker(Waker::noop())),
                Poll::Ready(Ok(_))
            ));
            assert_eq!(
                target_observer
                    .wait_timeout(Duration::from_secs(3))
                    .unwrap()
                    .expect("rejected waiting cancelled the observed operation")
                    .into_result()
                    .unwrap()
                    .status,
                CompletionStatus::Success
            );
            if let Some(batch) = batch {
                let items = batch
                    .wait_timeout(Duration::from_secs(3))
                    .unwrap()
                    .expect("rejected batch wait cancelled the operation")
                    .unwrap();
                assert_eq!(items.len(), 1);
                assert_eq!(
                    items[0].into_result().unwrap().status,
                    CompletionStatus::Success
                );
            }
            connector.shutdown().unwrap();
            other.shutdown().unwrap();
            assert!(
                retained.upgrade().is_none(),
                "source survived completed drain"
            );
            peer.finish();
            other_peer.finish();
        }
    }
}

#[test]
fn blocking_wait_rejects_existing_callback_and_context_handles() {
    const PROBE: &str = "NSCONNECTOR_EXISTING_WAIT_PROBE";
    if std::env::var_os(PROBE).is_none() {
        disposable::run(
            "waits::blocking_wait_rejects_existing_callback_and_context_handles",
            PROBE,
        );
        return;
    }
    check_existing_pending_handles(false);
}

#[test]
fn timed_wait_rejects_existing_callback_and_context_handles() {
    const PROBE: &str = "NSCONNECTOR_EXISTING_TIMED_WAIT_PROBE";
    if std::env::var_os(PROBE).is_none() {
        disposable::run(
            "waits::timed_wait_rejects_existing_callback_and_context_handles",
            PROBE,
        );
        return;
    }
    check_existing_pending_handles(true);
}
