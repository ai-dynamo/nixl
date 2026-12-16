// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;
use nixl_store_nsconnector::{BatchBuffer, BatchKind};
use std::panic::{AssertUnwindSafe, catch_unwind};

type Observation = (
    Result<Option<ItemResult>, LocalFailure>,
    Result<(), LocalFailure>,
);
struct Probe {
    own: Connector,
    dropped: mpsc::Sender<Observation>,
}
impl Drop for Probe {
    fn drop(&mut self) {
        let submit = self
            .own
            .clear(b"destructor-reentry")
            .wait_timeout(Duration::from_secs(2));
        let shutdown = self.own.shutdown();
        self.dropped.send((submit, shutdown)).unwrap();
        panic!("intentional rejected capture destructor panic");
    }
}
fn probe(own: &Connector) -> (Arc<Probe>, mpsc::Receiver<Observation>) {
    let (dropped, observations) = mpsc::channel();
    (
        Arc::new(Probe {
            own: own.clone(),
            dropped,
        }),
        observations,
    )
}
fn callback(probe: Arc<Probe>) -> CopyMode {
    CopyMode::Callback(Arc::new(move |source, mut destination| {
        let _keep = &probe;
        destination
            .as_mut_slice()
            .unwrap()
            .copy_from_slice(source.as_slice().unwrap());
        Ok(())
    }))
}
fn observed(observations: &mpsc::Receiver<Observation>) -> bool {
    observations.recv_timeout(Duration::from_secs(2)).unwrap()
        == (
            Ok(Some(ItemResult::Local(LocalFailure::Reentry))),
            Err(LocalFailure::Reentry),
        )
}
fn buffer(context: Arc<dyn Send + Sync>) -> BatchBuffer {
    BatchBuffer {
        address: b"vv".as_ptr().cast_mut(),
        length: 1,
        device: MemoryType::CpuDram,
        context,
    }
}

#[test]
fn rejected_contexts_and_unused_copy_captures_are_isolated() {
    const NAME: &str = "rejections::rejected_contexts_and_unused_copy_captures_are_isolated";
    const PROBE: &str = "NSCONNECTOR_REJECTION_CLEANUP_PROBE";
    if std::env::var_os(PROBE).is_none() {
        disposable::run(NAME, PROBE);
        return;
    }
    // Each row releases its last Arc from a distinct refusal boundary. Removing
    // scoped disposal must expose reentry, propagate the panic, or lose a sibling.
    let mut failures = Vec::new();
    for case in [
        "single-zero",
        "single-large",
        "single-null",
        "single-key",
        "batch-duplicate",
        "batch-key",
        "batch-encoded",
        "batch-zero",
        "batch-large",
        "batch-null",
        "batch-shape",
        "batch-count",
        "metadata-buffers",
        "single-mode",
        "batch-shape-mode",
        "empty-mode",
        "metadata-mode",
        "snapshot",
    ] {
        let mut peer = Peer::start("batch-values", 4);
        let mut options = peer.options();
        options.maximum_batch_items = 4;
        options.maximum_key_length = 128;
        options.microbatch_encoded_bytes = 80;
        let own = Connector::connect(options).unwrap();
        let (capture, observations) = probe(&own);
        let mode_capture = case.ends_with("mode") || case == "snapshot";
        let mut context: Arc<dyn Send + Sync> = Arc::new(());
        let mut mode = CopyMode::Auto;
        if mode_capture {
            mode = callback(capture);
        } else {
            context = capture;
        }
        let key = vec![b'k'; 129];
        let encoded = vec![b'e'; 100];
        let invalid = ItemResult::Local(LocalFailure::InvalidInput);
        let mut expected = vec![invalid];
        let mut whole = false;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            if case.starts_with("single-") {
                let length = match case {
                    "single-zero" | "single-mode" => 0,
                    "single-large" => isize::MAX as usize + 1,
                    _ => 1,
                };
                if length == 0 {
                    expected[0] = ItemResult::Local(LocalFailure::InvalidValueSize);
                }
                let address = if case == "single-null" {
                    std::ptr::null()
                } else {
                    b"v".as_ptr()
                };
                let key = if case == "single-key" {
                    &key[..]
                } else {
                    b"bad"
                };
                return Ok(vec![
                    // SAFETY: rejected ranges are never accessed; other bytes are static.
                    unsafe {
                        own.submit_put_with(
                            key,
                            address,
                            length,
                            MemoryType::CpuDram,
                            context,
                            mode,
                        )
                    }
                    .wait()
                    .unwrap(),
                ]);
            }
            let mut keys: Vec<&[u8]> = vec![b"bad", b"good"];
            let mut buffers = vec![buffer(context), buffer(Arc::new(()))];
            let mut kind = BatchKind::Put;
            match case {
                "batch-duplicate" => {
                    keys = vec![b"dup", b"good", b"dup"];
                    buffers.push(buffer(Arc::new(())));
                    expected[0] = ItemResult::Local(LocalFailure::DuplicateKey);
                }
                "batch-key" => keys[0] = &key,
                "batch-encoded" => keys[0] = &encoded,
                "batch-zero" => {
                    buffers[0].length = 0;
                    expected[0] = ItemResult::Local(LocalFailure::InvalidValueSize);
                }
                "batch-large" => buffers[0].length = isize::MAX as usize + 1,
                "batch-null" => buffers[0].address = std::ptr::null_mut(),
                "batch-shape" | "batch-shape-mode" => {
                    keys.pop();
                    whole = true;
                }
                "batch-count" => {
                    keys = vec![b"a", b"b", b"c", b"d", b"e"];
                    buffers.extend((0..3).map(|_| buffer(Arc::new(()))));
                    whole = true;
                }
                "metadata-buffers" => {
                    kind = BatchKind::Clear;
                    whole = true;
                }
                "empty-mode" | "metadata-mode" => {
                    keys.clear();
                    buffers.clear();
                    expected.clear();
                    if case == "metadata-mode" {
                        kind = BatchKind::Clear;
                    }
                }
                "snapshot" => {
                    struct Unregister(Connector);
                    impl Drop for Unregister {
                        fn drop(&mut self) {
                            self.0
                                .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, None)
                                .unwrap();
                        }
                    }
                    let CopyMode::Callback(function) = mode else {
                        unreachable!()
                    };
                    own.register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(function))
                        .unwrap();
                    mode = CopyMode::Auto;
                    keys.pop();
                    buffers.pop();
                    buffers[0].address = std::ptr::null_mut();
                    buffers[0].context = Arc::new(Unregister(own.clone()));
                }
                _ => unreachable!(),
            }
            // SAFETY: invalid buffers cannot dispatch; accepted sources are static.
            unsafe { own.submit_many(kind, &keys, buffers, mode) }
                .wait()
                .unwrap()
        }));
        let guarded = observed(&observations);
        let matched = match outcome {
            Ok(Err(LocalFailure::InvalidInput)) => whole,
            Ok(Ok(items)) if !whole => {
                if case == "batch-duplicate" {
                    expected.push(ItemResult::Local(LocalFailure::DuplicateKey));
                }
                items.len()
                    == if case.starts_with("batch-") && !whole {
                        expected.len() + 1
                    } else {
                        expected.len()
                    }
                    && items.iter().enumerate().all(|(index, &item)| {
                        if index == 1 {
                            item.into_result()
                                .is_ok_and(|r| r.status == CompletionStatus::Success)
                        } else {
                            item == expected[if index == 0 { 0 } else { 1 }]
                        }
                    })
            }
            _ => false,
        };
        let healthy = own
            .put(b"later", b"v")
            .is_ok_and(|r| r.status == CompletionStatus::Success);
        if !guarded || !matched || !healthy {
            failures.push(format!(
                "{case}: guarded={guarded}, outcome={matched}, healthy={healthy}"
            ));
        }
        own.shutdown().unwrap();
        peer.finish();
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

pub(super) fn check_entry(own: &Connector) {
    for case in [
        "single-context",
        "single-mode",
        "batch-context",
        "batch-mode",
        "put",
        "upsert",
        "get",
        "put-many",
        "upsert-many",
        "get-many",
    ] {
        let (capture, observations) = probe(own);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let mut context: Arc<dyn Send + Sync> = Arc::new(());
            let mode = if case.ends_with("context") {
                context = capture;
                CopyMode::Auto
            } else {
                callback(capture)
            };
            let mut destination = [0];
            // SAFETY: same-attachment reentry refuses before touching any bytes.
            unsafe {
                match case {
                    "single-context" | "single-mode" => assert_eq!(
                        own.submit_put_with(
                            b"nested",
                            b"v".as_ptr(),
                            1,
                            MemoryType::CpuDram,
                            context,
                            mode
                        )
                        .wait()
                        .unwrap(),
                        ItemResult::Local(LocalFailure::Reentry)
                    ),
                    "batch-context" | "batch-mode" => assert_eq!(
                        own.submit_many(BatchKind::Put, &[b"nested"], vec![buffer(context)], mode)
                            .wait()
                            .unwrap(),
                        Err(LocalFailure::Reentry)
                    ),
                    "put" => assert_eq!(
                        own.put_with(b"nested", b"v", mode),
                        Err(LocalFailure::Reentry)
                    ),
                    "upsert" => assert_eq!(
                        own.upsert_with(b"nested", b"v", mode),
                        Err(LocalFailure::Reentry)
                    ),
                    "get" => assert_eq!(
                        own.get_with(b"nested", &mut destination, mode).outcome,
                        Err(LocalFailure::Reentry)
                    ),
                    "put-many" => assert_eq!(
                        own.put_many_with(&[b"nested"], &[b"v"], mode),
                        Err(LocalFailure::Reentry)
                    ),
                    "upsert-many" => assert_eq!(
                        own.upsert_many_with(&[b"nested"], &[b"v"], mode),
                        Err(LocalFailure::Reentry)
                    ),
                    "get-many" => assert_eq!(
                        own.get_many_with(&[b"nested"], &mut [&mut destination], mode),
                        Err(LocalFailure::Reentry)
                    ),
                    _ => unreachable!(),
                }
            }
        }));
        assert!(outcome.is_ok(), "{case}: destructor panic escaped refusal");
        assert!(
            observed(&observations),
            "{case}: destructor reentered attachment"
        );
    }
}
