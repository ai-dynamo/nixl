// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! C4 batches through the real NSClient binary, Manager and NIXL stack.
//! Controlled terminal order, faults and dispatch schedules stay with the peer.

use super::{
    NsClientProcess, PATIENCE, assert_reads,
    callbacks::{ReleaseAndDrain, release, wait},
    status,
};
use nixl_store_nsconnector::{
    BatchBuffer, BatchKind, BatchResult, CompletionMetadata, CompletionStatus, Connector,
    CopyDetail, CopyError, CopyFunction, CopyMode, GetDisposition, IdentifierLimits, ItemResult,
    LocalFailure, MemoryType, Namespace, OperationHandle, Options, RefusalDetail,
};
use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

fn options(socket: &Path, namespace: &[u8]) -> Options {
    Options::new(
        socket,
        Namespace::try_new(namespace, IdentifierLimits::new(4096, 1024)).unwrap(),
    )
}

fn done(handle: &OperationHandle<BatchResult>) -> Vec<ItemResult> {
    handle
        .wait_timeout(PATIENCE)
        .unwrap()
        .expect("real batch did not finish")
        .unwrap()
}

pub(super) fn check_metadata(socket: &Path, nsclient: &NsClientProcess) {
    metadata_round_trips(socket, nsclient);
    metadata_validation(socket, nsclient);
}

fn metadata_round_trips(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real C4: metadata batches, record reuse and CLEAR effects");
    let mut config = options(socket, b"c4-metadata");
    config.record_capacity = 64;
    let connector = Connector::connect(config).unwrap();
    for (key, bytes) in [
        (b"short".as_slice(), b"\0\xffA".as_slice()),
        (b"long".as_slice(), b"\xfflong".as_slice()),
    ] {
        assert_eq!(
            status(connector.put(key, bytes), nsclient),
            CompletionStatus::Success
        );
        assert_reads(&connector, key, bytes, nsclient);
    }
    let mut keys: Vec<Vec<u8>> = (0..1000)
        .map(|n| format!("missing-{n}").into_bytes())
        .collect();
    keys[0] = b"short".to_vec();
    keys[64] = b"long".to_vec();
    let keys: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let handle = connector.submit_size_query_many(&keys);
    let retained = done(&handle);
    assert_eq!(retained.len(), 1000);
    let missing = CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey);
    for (index, item) in retained.iter().enumerate() {
        if let Some(length) = match index {
            0 => Some(3),
            64 => Some(5),
            _ => None,
        } {
            let result = item.into_result().unwrap();
            assert_eq!(result.status, CompletionStatus::Success);
            assert_eq!(result.metadata, CompletionMetadata::Length(length));
        } else {
            assert_eq!(status(item.into_result(), nsclient), missing);
        }
    }
    for count in [63, 64, 65] {
        assert_eq!(
            connector.size_query_many(&keys[..count]).unwrap(),
            retained[..count]
        );
    }
    let cleared = done(&connector.clear_many(&[b"long", b"missing", b"short"]));
    assert_eq!(cleared.len(), 3);
    for (item, expected) in cleared.into_iter().zip([
        CompletionStatus::Success,
        missing,
        CompletionStatus::Success,
    ]) {
        assert_eq!(status(item.into_result(), nsclient), expected);
    }
    assert!(
        connector
            .size_query_many(&[b"short", b"long"])
            .unwrap()
            .into_iter()
            .all(|item| status(item.into_result(), nsclient) == missing)
    );
    assert_eq!(
        done(&handle),
        retained,
        "results changed after record reuse and CLEAR"
    );
    connector.shutdown().unwrap();
}

fn metadata_validation(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real C4: whole-call and per-item metadata validation");
    let mut config = options(socket, b"c4-metadata-validation");
    config.record_capacity = 2;
    config.microbatch_items = 2;
    config.maximum_batch_items = 8;
    config.maximum_key_length = 200;
    config.microbatch_encoded_bytes = 80;
    let connector = Connector::connect(config).unwrap();
    for (key, bytes) in [
        (b"dup".as_slice(), b"keep".as_slice()),
        (b"first".as_slice(), b"\0A".as_slice()),
        (b"second".as_slice(), b"\xffBCD".as_slice()),
    ] {
        assert_eq!(
            status(connector.put(key, bytes), nsclient),
            CompletionStatus::Success
        );
    }
    assert_eq!(connector.size_query_many(&[]), Ok(Vec::new()));
    assert_eq!(done(&connector.clear_many(&[])), Vec::new());
    assert_eq!(
        connector.size_query_many(&[b"unused".as_slice(); 9]),
        Err(LocalFailure::InvalidInput)
    );
    assert_eq!(
        connector
            .clear_many(&[b"dup".as_slice(); 9])
            .wait()
            .unwrap(),
        Err(LocalFailure::InvalidInput)
    );
    let encoded_oversize = vec![b'x'; 100];
    let key_oversize = vec![b'y'; 201];
    let results = done(&connector.clear_many(&[
        b"dup",
        b"first",
        &encoded_oversize,
        b"second",
        b"dup",
        &key_oversize,
        b"absent",
    ]));
    assert_eq!(results.len(), 7);
    for index in [0, 4] {
        assert_eq!(
            results[index],
            ItemResult::Local(LocalFailure::DuplicateKey)
        );
    }
    for index in [2, 5] {
        assert_eq!(
            results[index],
            ItemResult::Local(LocalFailure::InvalidInput)
        );
    }
    for index in [1, 3] {
        assert_eq!(
            status(results[index].into_result(), nsclient),
            CompletionStatus::Success
        );
    }
    let missing = CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey);
    assert_eq!(status(results[6].into_result(), nsclient), missing);
    assert_reads(&connector, b"dup", b"keep", nsclient);
    assert!(
        connector
            .size_query_many(&[b"first", b"second"])
            .unwrap()
            .into_iter()
            .all(|item| status(item.into_result(), nsclient) == missing)
    );
    connector.shutdown().unwrap();
}

pub(super) fn check_values(socket: &Path, nsclient: &NsClientProcess) {
    value_round_trips(socket, nsclient);
    registered_batch_snapshot(socket, nsclient);
    borrowed_get_shutdown(socket, nsclient);
}

fn successful(result: BatchResult, count: usize, nsclient: &NsClientProcess) {
    let items = result.unwrap();
    assert_eq!(items.len(), count);
    for item in items {
        assert_eq!(
            status(item.into_result(), nsclient),
            CompletionStatus::Success
        );
    }
}

fn batch_reads(
    connector: &Connector,
    keys: &[&[u8]],
    expected: &[&[u8]],
    mode: CopyMode,
    nsclient: &NsClientProcess,
) {
    let mut destinations = vec![vec![0xa5; 8]; keys.len()];
    let got = connector
        .get_many_with(
            keys,
            &mut destinations
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
            mode,
        )
        .unwrap();
    assert_eq!(got.len(), expected.len());
    for (index, item) in got.into_iter().enumerate() {
        assert_eq!(
            status(item.into_result(), nsclient),
            CompletionStatus::Success
        );
        assert_eq!(
            item.get_disposition(),
            Some(GetDisposition::Copied(expected[index].len() as u64))
        );
        assert_eq!(
            &destinations[index][..expected[index].len()],
            expected[index]
        );
        assert!(
            destinations[index][expected[index].len()..]
                .iter()
                .all(|&byte| byte == 0xa5)
        );
    }
}

fn value_round_trips(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real C4: sliced binary values and original-index local/peer refusals");
    let mut config = options(socket, b"c4-values");
    config.record_capacity = 2;
    config.microbatch_items = 2;
    config.microbatch_encoded_bytes = 80;
    config.maximum_key_length = 200;
    let connector = Connector::connect(config).unwrap();
    let keys: &[&[u8]] = &[b"a", b"b", b"c"];
    let original: &[&[u8]] = &[b"\0\xffA", b"B\0\xfeC", b"\xffD\0EE"];
    successful(connector.put_many(keys, original), 3, nsclient);
    batch_reads(&connector, keys, original, CopyMode::Auto, nsclient);
    let calls = Arc::new(AtomicUsize::new(0));
    let function: Arc<CopyFunction> = {
        let calls = calls.clone();
        Arc::new(move |source, mut destination| {
            calls.fetch_add(1, Ordering::Relaxed);
            destination
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(source.as_slice().unwrap());
            Ok(())
        })
    };
    let updated: &[&[u8]] = &[b"\0\xffa", b"\xfe\0bb", b"c\0\xff"];
    successful(
        connector.upsert_many_with(keys, updated, CopyMode::Callback(function.clone())),
        3,
        nsclient,
    );
    batch_reads(
        &connector,
        keys,
        updated,
        CopyMode::Callback(function.clone()),
        nsclient,
    );
    assert_eq!(calls.load(Ordering::Relaxed), 6);
    assert_eq!(
        connector.put_many_with(&[b"x", b"y"], &[b"x"], CopyMode::Callback(function.clone())),
        Err(LocalFailure::InvalidInput)
    );
    assert_eq!(
        connector.put_many_with(&[], &[], CopyMode::Callback(function.clone())),
        Ok(Vec::new())
    );
    assert_eq!(
        status(connector.put(b"dup", b"keep"), nsclient),
        CompletionStatus::Success
    );
    let encoded_oversize = vec![b'x'; 100];
    let key_oversize = vec![b'y'; 201];
    let reader = Connector::connect(options(socket, b"c4-values")).unwrap();
    // One valid allocation crosses the former default budget. GET capacity is
    // not transferred value size; writes still reach NSClient storage checks.
    let mut large = vec![0xa5; (64 << 20) + 1];
    let got = reader.get(b"a", &mut large);
    let put = reader.put(b"above-storage-capacity", &large);
    assert_eq!(
        (got.outcome.map(|r| r.status), put.map(|r| r.status)),
        (
            Ok(CompletionStatus::Success),
            Ok(CompletionStatus::ResolveRefusal(
                RefusalDetail::InvalidValueSize
            ))
        ),
        "{}",
        nsclient.log()
    );
    assert_eq!(got.disposition, GetDisposition::Copied(3));
    assert_eq!(&large[..3], b"\0\xffa");
    assert!(large[3..].iter().all(|&byte| byte == 0xa5));
    drop(large);
    let results = connector
        .put_many_with(
            &[
                b"dup",
                b"a",
                b"empty",
                &encoded_oversize,
                b"dup",
                b"fresh",
                b"large",
                b"new",
                &key_oversize,
            ],
            &[
                b"x",
                b"x",
                b"",
                b"x",
                b"x",
                b"\0ok",
                b"123456789",
                b"\xff\xfe",
                b"x",
            ],
            CopyMode::Callback(function),
        )
        .unwrap();
    assert_eq!(results.len(), 9);
    for (index, expected) in [
        (0, LocalFailure::DuplicateKey),
        (2, LocalFailure::InvalidValueSize),
        (3, LocalFailure::InvalidInput),
        (4, LocalFailure::DuplicateKey),
        (8, LocalFailure::InvalidInput),
    ] {
        assert_eq!(results[index], ItemResult::Local(expected));
    }
    assert_eq!(
        status(results[1].into_result(), nsclient),
        CompletionStatus::ResolveRefusal(RefusalDetail::KeyAlreadyBound)
    );
    for index in [5, 6, 7] {
        assert_eq!(
            status(results[index].into_result(), nsclient),
            CompletionStatus::Success
        );
    }
    assert_eq!(
        calls.load(Ordering::Relaxed),
        9,
        "invalid/refused items copied"
    );
    assert_reads(&reader, b"dup", b"keep", nsclient);
    assert_reads(&reader, b"fresh", b"\0ok", nsclient);
    let mut complete = [0xa5; 8];
    let mut short = [0x55; 1];
    let mut absent = [0x66; 8];
    let got = connector
        .get_many(
            &[b"a", b"b", b"absent"],
            &mut [&mut complete, &mut short, &mut absent],
        )
        .unwrap();
    assert_eq!(
        status(got[0].into_result(), nsclient),
        CompletionStatus::Success
    );
    assert_eq!(got[0].get_disposition(), Some(GetDisposition::Copied(3)));
    assert_eq!(complete, [0, 255, b'a', 0xa5, 0xa5, 0xa5, 0xa5, 0xa5]);
    for (index, detail) in [
        (1, RefusalDetail::BufferTooSmall),
        (2, RefusalDetail::MissingKey),
    ] {
        assert_eq!(
            status(got[index].into_result(), nsclient),
            CompletionStatus::ResolveRefusal(detail)
        );
        assert_eq!(
            got[index].get_disposition(),
            Some(GetDisposition::Unchanged)
        );
    }
    assert_eq!(short, [0x55]);
    assert_eq!(absent, [0x66; 8]);
    let partial: Arc<CopyFunction> = Arc::new(|source, mut destination| {
        let source = source.as_slice().unwrap();
        let destination = destination.as_mut_slice().unwrap();
        if source[0] == 0 {
            destination[0] = 0x99;
            return Err(CopyError::CallbackFailed);
        }
        destination.copy_from_slice(source);
        Ok(())
    });
    let mut first = [0x77; 8];
    let mut second = [0xa5; 8];
    let got = connector
        .get_many_with(
            &[b"a", b"b"],
            &mut [&mut first, &mut second],
            CopyMode::Callback(partial),
        )
        .unwrap();
    assert_eq!(
        status(got[0].into_result(), nsclient),
        CompletionStatus::CopyFailed(CopyDetail::CallbackFailed)
    );
    assert_eq!(
        got[0].get_disposition(),
        Some(GetDisposition::MayBeModified)
    );
    assert_eq!(first, [0x99, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77]);
    assert_eq!(
        status(got[1].into_result(), nsclient),
        CompletionStatus::Success
    );
    assert_eq!(got[1].get_disposition(), Some(GetDisposition::Copied(4)));
    assert_eq!(second, [0xfe, 0, b'b', b'b', 0xa5, 0xa5, 0xa5, 0xa5]);
    connector.shutdown().unwrap();
    reader.shutdown().unwrap();
}

fn owned_buffer(bytes: Arc<Vec<u8>>) -> BatchBuffer {
    BatchBuffer {
        address: bytes.as_ptr().cast_mut(),
        length: bytes.len(),
        device: MemoryType::CpuDram,
        context: bytes,
    }
}

fn registered_batch_snapshot(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real C4: one AUTO snapshot across slices and a dropped observer");
    let mut config = options(socket, b"c4-batch-registry");
    config.record_capacity = 2;
    config.microbatch_items = 2;
    let connector = Connector::connect(config).unwrap();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let _cleanup = ReleaseAndDrain {
        gate: gate.clone(),
        connectors: vec![connector.clone()],
    };
    let (entered, starts) = mpsc::channel();
    let selected = Arc::new(Mutex::new(Vec::new()));
    let old: Arc<CopyFunction> = {
        let gate = gate.clone();
        let selected = selected.clone();
        Arc::new(move |source, mut destination| {
            let source = source.as_slice().unwrap();
            selected.lock().unwrap().push(source[0]);
            if source[0] == 1 {
                entered.send(()).unwrap();
                wait(&gate);
            }
            destination.as_mut_slice().unwrap().copy_from_slice(source);
            Ok(())
        })
    };
    let retained_function = Arc::downgrade(&old);
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(old))
        .unwrap();
    let sources: Vec<_> = (1..=4).map(|n| Arc::new(vec![n, 0, 255])).collect();
    let retained_source = Arc::downgrade(&sources[0]);
    let keys: &[&[u8]] = &[b"one", b"two", b"three", b"four"];
    // SAFETY: each context owns immutable source storage through readiness or drain.
    let observer = unsafe {
        connector.submit_many(
            BatchKind::Put,
            keys,
            sources.into_iter().map(owned_buffer).collect(),
            CopyMode::Auto,
        )
    };
    starts.recv_timeout(PATIENCE).unwrap();
    drop(observer);
    let replacement_calls = Arc::new(AtomicUsize::new(0));
    let replacement: Arc<CopyFunction> = {
        let calls = replacement_calls.clone();
        Arc::new(move |source, mut destination| {
            calls.fetch_add(1, Ordering::Relaxed);
            destination
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(source.as_slice().unwrap());
            Ok(())
        })
    };
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(replacement))
        .unwrap();
    assert!(retained_source.upgrade().is_some());
    assert!(retained_function.upgrade().is_some());
    // SAFETY: its context owns the following call's source independently of this stack.
    let following = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"new"],
            vec![owned_buffer(Arc::new(vec![9, 0, 255]))],
            CopyMode::Auto,
        )
    };
    release(&gate);
    successful(Ok(done(&following)), 1, nsclient);
    let reader = Connector::connect(options(socket, b"c4-batch-registry")).unwrap();
    let deadline = Instant::now() + PATIENCE;
    loop {
        let sizes = reader.size_query_many(keys).unwrap();
        if sizes
            .iter()
            .all(|item| status(item.into_result(), nsclient) == CompletionStatus::Success)
        {
            break;
        }
        assert!(Instant::now() < deadline, "dropped batch did not commit");
        std::thread::yield_now();
    }
    for (key, expected) in keys
        .iter()
        .zip([[1, 0, 255], [2, 0, 255], [3, 0, 255], [4, 0, 255]])
    {
        assert_reads(&reader, key, &expected, nsclient);
    }
    assert_reads(&reader, b"new", &[9, 0, 255], nsclient);
    connector.shutdown().unwrap();
    reader.shutdown().unwrap();
    let mut selected = selected.lock().unwrap().clone();
    selected.sort_unstable();
    assert_eq!(selected, [1, 2, 3, 4]);
    assert_eq!(replacement_calls.load(Ordering::Relaxed), 1);
    assert!(retained_source.upgrade().is_none());
    assert!(retained_function.upgrade().is_none());
}

fn borrowed_get_shutdown(socket: &Path, nsclient: &NsClientProcess) {
    eprintln!("real C4: borrowed GET batch and shutdown wait for callback return");
    let mut config = options(socket, b"c4-batch-shutdown");
    config.record_capacity = 2;
    config.microbatch_items = 2;
    let connector = Connector::connect(config).unwrap();
    for (key, bytes) in [
        (b"first".as_slice(), b"\0\xffold".as_slice()),
        (b"second".as_slice(), b"\xfe\0".as_slice()),
    ] {
        assert_eq!(
            status(connector.put(key, bytes), nsclient),
            CompletionStatus::Success
        );
    }
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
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
    let mut destinations = [vec![0xa5; 8], vec![0x77; 8]];
    std::thread::scope(|scope| {
        // Declared after destination owners; runs before scoped joins on panic.
        let _cleanup = ReleaseAndDrain {
            gate: gate.clone(),
            connectors: vec![connector.clone()],
        };
        let read = scope.spawn(|| {
            connector.get_many_with(
                &[b"first", b"second"],
                &mut destinations
                    .iter_mut()
                    .map(Vec::as_mut_slice)
                    .collect::<Vec<_>>(),
                CopyMode::Callback(function),
            )
        });
        starts.recv_timeout(PATIENCE).unwrap();
        let drain = connector.clone();
        let stopped = scope.spawn(move || drain.shutdown());
        let deadline = Instant::now() + PATIENCE;
        loop {
            if connector
                .clear(b"closed")
                .wait_timeout(Duration::from_millis(20))
                .unwrap()
                == Some(ItemResult::Local(LocalFailure::Closed))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "shutdown did not close admission"
            );
        }
        assert!(
            !read.is_finished(),
            "borrowed GET returned while its callback can write"
        );
        assert!(
            !stopped.is_finished(),
            "shutdown released active batch storage"
        );
        release(&gate);
        let results = read.join().unwrap().unwrap();
        stopped.join().unwrap().unwrap();
        assert_eq!(results.len(), 2);
        for (item, copied) in results.into_iter().zip([5, 2]) {
            assert_eq!(
                status(item.into_result(), nsclient),
                CompletionStatus::Success
            );
            assert_eq!(item.get_disposition(), Some(GetDisposition::Copied(copied)));
        }
    });
    assert_eq!(
        destinations[0],
        [0, 255, b'o', b'l', b'd', 0xa5, 0xa5, 0xa5]
    );
    assert_eq!(
        destinations[1],
        [0xfe, 0, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77]
    );
}
