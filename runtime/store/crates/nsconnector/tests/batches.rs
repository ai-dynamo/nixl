// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]
mod common;
use common::Peer;
use nixl_store_nsconnector::{
    BatchBuffer, BatchKind, BatchResult, CompletionMetadata, CompletionStatus, Connector, CopyMode,
    ItemResult, LocalFailure, MemoryType, OperationHandle,
};
use std::{sync::Arc, time::Duration};

fn done(handle: &OperationHandle<BatchResult>) -> Vec<ItemResult> {
    handle
        .wait_timeout(Duration::from_secs(8))
        .unwrap()
        .expect("batch readiness")
        .unwrap()
}
fn status(result: ItemResult) -> CompletionStatus {
    result.into_result().unwrap().status
}
fn until(peer: &Peer, expected: &str) {
    loop {
        if peer.event() == expected {
            return;
        }
    }
}
fn request(peer: &Peer, id: u64) {
    loop {
        if peer.event().starts_with(&format!("REQUEST {id} ")) {
            return;
        }
    }
}
fn bytes(value: Arc<Vec<u8>>) -> BatchBuffer {
    BatchBuffer {
        address: value.as_ptr().cast_mut(),
        length: value.len(),
        device: MemoryType::CpuDram,
        context: value,
    }
}

#[test]
fn thousand_item_binary_batch_progresses_without_observation_and_reuses_64_records() {
    let mut peer = Peer::start("batch-values", 64);
    let connector = Connector::connect(peer.options()).unwrap();
    let keys: Vec<Vec<u8>> = (0..1000u16)
        .map(|n| [b"key\0".as_slice(), &n.to_le_bytes()].concat())
        .collect();
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let sources: Vec<Arc<Vec<u8>>> = (0..1000u16)
        .map(|n| Arc::new(vec![n as u8, 0, 255, (n >> 8) as u8]))
        .collect();
    // SAFETY: each immutable allocation is retained by its per-item context through readiness.
    let handle = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &refs,
            sources.iter().cloned().map(bytes).collect(),
            CopyMode::Auto,
        )
    };
    let mut frames = Vec::new();
    let mut records = std::collections::HashSet::new();
    let mut requests = 0;
    let mut terminals = 0;
    while terminals < 1000 {
        let event = peer.event();
        if event.starts_with("FRAME ") {
            frames.push(
                event
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse::<usize>()
                    .unwrap(),
            );
        }
        if event.starts_with("REQUEST ") {
            let fields: Vec<_> = event.split_whitespace().collect();
            requests += 1;
            assert_eq!(fields[1].parse::<usize>().unwrap(), requests);
            records.insert(fields[2].parse::<usize>().unwrap());
        }
        if event.starts_with("DONE ") {
            terminals += 1;
        }
    }
    assert_eq!(requests, 1000);
    assert!(
        records.len() <= 64,
        "record reuse exceeded the granted pool"
    );
    assert_eq!(frames, [vec![32; 31], vec![8]].concat());
    let results = done(&handle);
    assert_eq!(results.len(), 1000);
    assert!(
        results
            .iter()
            .all(|&r| status(r) == CompletionStatus::Success)
    );
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn complete_validation_keeps_indices_and_rejects_every_duplicate_before_dispatch() {
    let mut peer = Peer::start("batch-values", 8);
    let mut options = peer.options();
    options.maximum_batch_items = 16;
    options.microbatch_items = 3;
    options.microbatch_encoded_bytes = 80;
    options.maximum_key_length = 200;
    let connector = Connector::connect(options).unwrap();
    assert_eq!(
        connector.put_many(&[b"a", b"b"], &[b"x"]),
        Err(LocalFailure::InvalidInput)
    );
    assert_eq!(
        connector.size_query_many(&vec![b"x".as_slice(); 17]),
        Err(LocalFailure::InvalidInput)
    );
    let long = vec![b'l'; 100];
    let malformed = vec![b'm'; 201];
    let keys: Vec<&[u8]> = vec![
        b"dup", b"a", b"empty", &long, b"dup", b"b", b"large", b"c", b"d", b"e", &malformed,
    ];
    let values: Vec<&[u8]> = vec![
        b"xxx", b"aaa", b"", b"x", b"xxx", b"bbb", b"1234567", b"ccc", b"ddd", b"eee", b"x",
    ];
    let _ = connector.put_many(&keys, &values).unwrap();
    let encoded: Vec<Vec<u8>> = (0..3).map(|n| vec![b'x' + n; 40]).collect();
    let encoded_refs: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let _ = connector.size_query_many(&encoded_refs).unwrap();
    connector.shutdown().unwrap();
    let mut frames = Vec::new();
    let mut requests = 0;
    loop {
        let event = peer.event();
        if event == "DETACH" {
            break;
        }
        if event.starts_with("FRAME ") {
            frames.push(
                event
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse::<usize>()
                    .unwrap(),
            );
        }
        if event.starts_with("REQUEST ") {
            requests += 1;
            assert_eq!(
                event
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse::<usize>()
                    .unwrap(),
                requests
            );
        }
    }
    assert_eq!(requests, 9); // rejected structure/items consumed no assignment
    assert_eq!(frames, vec![3, 3, 1, 1, 1]); // item count, then encoded bytes
    peer.finish();
    // The protocol cap applies even when the configured encoded bound is larger.
    let mut peer = Peer::start("batch-values", 8);
    let mut options = peer.options();
    options.maximum_key_length = 65_536;
    options.microbatch_encoded_bytes = usize::MAX;
    let connector = Connector::connect(options).unwrap();
    let keys = [
        vec![b'a'; 30_000],
        vec![b'b'; 30_000],
        vec![b'c'; 30_000],
        vec![b'd'; 65_536],
    ];
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let results = connector.size_query_many(&refs).unwrap();
    assert_eq!(results[3], ItemResult::Local(LocalFailure::InvalidInput));
    connector.shutdown().unwrap();
    let mut frames = Vec::new();
    loop {
        let event = peer.event();
        if event == "DETACH" {
            break;
        }
        if event.starts_with("FRAME ") {
            frames.push(event);
        }
    }
    assert_eq!(frames, ["FRAME 2", "FRAME 1"]);
    peer.finish();

    // Worst-width operation (9), record (5), key prefix + byte (2), and
    // request tag (1): two items + Requests tag/count need exactly 36 bytes.
    for (budget, expected) in [
        (36, vec!["FRAME 2", "FRAME 1"]),
        (35, vec!["FRAME 1", "FRAME 1", "FRAME 1"]),
    ] {
        let mut peer = Peer::start("batch-values", 4);
        let mut options = peer.options();
        options.microbatch_encoded_bytes = budget;
        let connector = Connector::connect(options).unwrap();
        assert_eq!(
            connector
                .size_query_many(&[b"a", b"b", b"c"])
                .unwrap()
                .len(),
            3
        );
        connector.shutdown().unwrap();
        let mut frames = Vec::new();
        loop {
            let event = peer.event();
            if event == "DETACH" {
                break;
            }
            if event.starts_with("FRAME ") {
                frames.push(event);
            }
        }
        assert_eq!(frames, expected);
        peer.finish();
    }
}

#[test]
fn blocked_fifo_batch_cannot_be_bypassed_and_logical_calls_own_tickets() {
    let mut peer = Peer::start("batch-hold", 4);
    let mut options = peer.options();
    options.active_calls = 2;
    options.queued_calls = 1;
    options.microbatch_items = 3;
    let connector = Connector::connect(options).unwrap();
    let first = connector.clear_many(&[b"a", b"b", b"c", b"d", b"e", b"f"]);
    let mut records = std::collections::HashSet::new();
    for group in [1..=2, 3..=4] {
        assert_eq!(peer.event(), "FRAME 2");
        for id in group {
            let event = peer.event();
            let fields: Vec<_> = event.split_whitespace().collect();
            assert_eq!(fields[0], "REQUEST");
            assert_eq!(fields[1].parse::<u64>().unwrap(), id);
            records.insert(fields[2].parse::<usize>().unwrap());
        }
    }
    assert_eq!(records.len(), 4, "both slices occupy the granted pool");
    let second = connector.submit_size_query(b"seed");
    let third = connector.submit_size_query(b"seed");
    assert_eq!(
        connector.clear(b"busy").wait().unwrap(),
        ItemResult::Local(LocalFailure::Busy)
    );
    peer.command("complete");
    assert_eq!(peer.event(), "DONE 1");
    peer.command("complete");
    // One returned credit could not dispatch a partial slice or bypass it.
    assert_eq!(peer.event(), "DONE 2");
    assert_eq!(peer.event(), "FRAME 2");
    for id in 5..=6 {
        let event = peer.event();
        let fields: Vec<_> = event.split_whitespace().collect();
        assert_eq!(fields[0], "REQUEST");
        assert_eq!(fields[1].parse::<u64>().unwrap(), id);
        assert!(records.contains(&fields[2].parse::<usize>().unwrap()));
    }
    // Items 3 and 4 are still held: reuse does not wait for the whole group.
    peer.command("complete");
    until(&peer, "DONE 3");
    assert_eq!(peer.event(), "FRAME 1");
    request(&peer, 7);
    assert_eq!(first.wait_timeout(Duration::ZERO).unwrap(), None);
    assert_eq!(third.wait_timeout(Duration::ZERO).unwrap(), None);
    peer.command("all");
    until(&peer, "DONE 7");
    assert_eq!(peer.event(), "FRAME 1");
    request(&peer, 8);
    peer.command("all");
    assert_eq!(done(&first).len(), 6);
    assert_eq!(
        second
            .wait_timeout(Duration::from_secs(3))
            .unwrap()
            .unwrap()
            .into_result()
            .unwrap()
            .metadata,
        CompletionMetadata::Length(4)
    );
    assert_eq!(
        third
            .wait_timeout(Duration::from_secs(3))
            .unwrap()
            .unwrap()
            .into_result()
            .unwrap()
            .metadata,
        CompletionMetadata::Length(4)
    );
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn slices_follow_small_negotiated_capacity_and_leave_one_record_for_odd_pools() {
    for (capacity, expected) in [(1, vec![1; 7]), (5, vec![2, 2, 2, 1])] {
        let mut peer = Peer::start("batch-values", capacity);
        let mut options = peer.options();
        options.record_capacity = 64; // The grant, not this request, bounds slices.
        let connector = Connector::connect(options).unwrap();
        let results = connector
            .size_query_many(&[b"a", b"b", b"c", b"d", b"e", b"f", b"g"])
            .unwrap();
        assert_eq!(results.len(), 7);
        assert!(results.iter().all(|&item| {
            status(item)
                == CompletionStatus::ResolveRefusal(
                    nixl_store_nsconnector::RefusalDetail::MissingKey,
                )
        }));
        connector.shutdown().unwrap();
        let mut frames = Vec::new();
        let mut requests = 0;
        loop {
            let event = peer.event();
            if event == "DETACH" {
                break;
            }
            if event.starts_with("FRAME ") {
                frames.push(
                    event
                        .split_whitespace()
                        .nth(1)
                        .unwrap()
                        .parse::<usize>()
                        .unwrap(),
                );
            }
            if event.starts_with("REQUEST ") {
                requests += 1;
                assert_eq!(
                    event
                        .split_whitespace()
                        .nth(1)
                        .unwrap()
                        .parse::<usize>()
                        .unwrap(),
                    requests
                );
            }
        }
        assert_eq!(requests, 7);
        assert_eq!(frames, expected);
        peer.finish();
    }
}

#[test]
fn batch_copy_readiness_and_terminal_order_are_independent_of_input_results() {
    let mut peer = Peer::start("batch-order", 4);
    let connector = Connector::connect(peer.options()).unwrap();
    let data = [
        Arc::new(vec![1]),
        Arc::new(vec![2; 2]),
        Arc::new(vec![3; 3]),
    ];
    // SAFETY: contexts retain all three immutable source allocations.
    let handle = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"one", b"two", b"three"],
            data.into_iter().map(bytes).collect(),
            CopyMode::Auto,
        )
    };
    for id in 1..=3 {
        request(&peer, id);
    }
    for id in [3, 1, 2] {
        peer.command(&format!("release {id}"));
        until(&peer, &format!("COPY {id} Success"));
        assert_eq!(handle.wait_timeout(Duration::ZERO).unwrap(), None);
    }
    for id in [3, 1, 2] {
        peer.command(&format!("finish {id}"));
        until(&peer, &format!("DONE {id}"));
    }
    let results = done(&handle);
    for (i, result) in results.into_iter().enumerate() {
        match result.into_result().unwrap().metadata {
            CompletionMetadata::Placement(p) => assert_eq!(p.length(), i as u64 + 1),
            other => panic!("{other:?}"),
        }
    }
    let source = Arc::new(vec![9, 0, 255]);
    let retained = Arc::downgrade(&source);
    // SAFETY: per-item context owns immutable allocation, even with no observer.
    let dropped = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"dropped"],
            vec![bytes(source)],
            CopyMode::Auto,
        )
    };
    drop(dropped);
    request(&peer, 4);
    assert!(retained.upgrade().is_some());
    peer.command("release 4");
    until(&peer, "COPY 4 Success");
    assert!(
        retained.upgrade().is_none(),
        "ended copy retained caller context"
    );
    peer.command("finish 4");
    until(&peer, "DONE 4");
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn normal_shutdown_keeps_worker_for_dispatched_items_and_closes_only_batch_tails() {
    let mut peer = Peer::start("batch-shutdown", 2);
    let mut options = peer.options();
    options.microbatch_items = 2;
    let connector = Connector::connect(options).unwrap();
    let data: Vec<_> = (0..5).map(|n| Arc::new(vec![n, 0, 255])).collect();
    // SAFETY: each immutable source is retained by its own context through readiness/drain.
    let handle = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"a", b"b", b"c", b"d", b"e"],
            data.into_iter().map(bytes).collect(),
            CopyMode::Auto,
        )
    };
    for id in 1..=2 {
        request(&peer, id);
    }
    let queued = connector.clear(b"queued");
    let (stopped, stop) = std::sync::mpsc::channel();
    let drain = connector.clone();
    std::thread::spawn(move || {
        let _ = stopped.send(drain.shutdown());
    });
    let close_deadline = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        if connector
            .clear(b"closed")
            .wait_timeout(Duration::from_millis(5))
            .unwrap()
            == Some(ItemResult::Local(LocalFailure::Closed))
        {
            break;
        }
        assert!(std::time::Instant::now() < close_deadline);
    }
    assert_eq!(
        queued.wait().unwrap(),
        ItemResult::Local(LocalFailure::Closed)
    );
    assert_eq!(handle.wait_timeout(Duration::ZERO).unwrap(), None);
    assert!(stop.try_recv().is_err());
    peer.command("release 2");
    until(&peer, "DONE 2");
    assert_eq!(handle.wait_timeout(Duration::ZERO).unwrap(), None);
    peer.command("release 1");
    until(&peer, "DONE 1");
    let results = done(&handle);
    for &r in &results[..2] {
        assert_eq!(status(r), CompletionStatus::Success);
    }
    for &r in &results[2..] {
        assert_eq!(r, ItemResult::Local(LocalFailure::Closed));
    }
    stop.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    peer.finish();
}
