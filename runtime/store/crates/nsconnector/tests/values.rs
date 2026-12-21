// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]
mod common;
use common::Peer;
use nixl_store_nsconnector::{
    CompletionMetadata, CompletionStatus, Connector, GetDisposition, ItemResult, LocalFailure,
    MemoryType, RefusalDetail,
};
use std::{sync::Arc, time::Duration};
#[test]
fn binary_values_round_trip_through_local_and_staging_without_changing_get_tails() {
    let mut peer = Peer::start("values", 4);
    let connector = Connector::connect(peer.options()).unwrap();
    let binary: Vec<u8> = (0..4097).map(|n| (n * 37) as u8).collect();
    assert_eq!(
        connector.put(b"binary\0key", &binary).unwrap().status,
        CompletionStatus::Success
    );
    let mut destination = vec![0xa5; binary.len() + 31];
    let result = connector.get(b"binary\0key", &mut destination);
    assert_eq!(result.outcome.unwrap().status, CompletionStatus::Success);
    assert_eq!(
        result.disposition,
        GetDisposition::Copied(binary.len() as u64)
    );
    assert_eq!(&destination[..binary.len()], binary);
    assert_eq!(&destination[binary.len()..], &[0xa5; 31]);
    assert_eq!(
        connector.put(b"binary\0key", b"x").unwrap().status,
        CompletionStatus::ResolveRefusal(RefusalDetail::KeyAlreadyBound)
    );
    assert_eq!(
        connector.upsert(b"new", b"\0\xffnew").unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(
        connector
            .upsert(b"binary\0key", b"\xfe\0replace")
            .unwrap()
            .status,
        CompletionStatus::Success
    );
    let mut replaced = [0x77; 20];
    assert_eq!(
        connector.get(b"binary\0key", &mut replaced).disposition,
        GetDisposition::Copied(9)
    );
    assert_eq!(&replaced[..9], b"\xfe\0replace");
    assert_eq!(&replaced[9..], &[0x77; 11]);
    assert_eq!(
        connector.size_query(b"binary\0key").unwrap().metadata,
        CompletionMetadata::Length(9)
    );
    connector.shutdown().unwrap();
    let mut regions = std::collections::HashSet::new();
    loop {
        let event = peer.event();
        if event == "DETACH" {
            break;
        }
        if event.starts_with("GRANT ") {
            regions.insert(event.split_whitespace().last().unwrap().to_owned());
        }
    }
    assert_eq!(
        regions,
        std::collections::HashSet::from(["1".to_owned(), "2".to_owned()])
    );
    peer.finish();
}
#[test]
fn invalid_and_refused_copies_leave_memory_unchanged_and_session_usable() {
    for scenario in ["values", "short-write-grant"] {
        let mut peer = Peer::start(scenario, 2);
        let connector = Connector::connect(peer.options()).unwrap();
        assert_eq!(
            connector.put(b"empty", b""),
            Err(LocalFailure::InvalidValueSize)
        );
        assert_eq!(
            connector.upsert(b"empty", b""),
            Err(LocalFailure::InvalidValueSize)
        );
        if scenario == "short-write-grant" {
            assert_eq!(
                connector.put(b"short", b"abcdef"),
                Err(LocalFailure::InvalidGrant)
            );
        } else {
            connector.put(b"object", b"\0\xffabcdef").unwrap();
            let mut small = [0x44; 3];
            let result = connector.get(b"object", &mut small);
            assert_eq!(result.disposition, GetDisposition::Unchanged);
            assert_eq!(
                result.outcome.unwrap().status,
                CompletionStatus::ResolveRefusal(RefusalDetail::BufferTooSmall)
            );
            assert_eq!(small, [0x44; 3]);
        }
        assert_eq!(
            connector.upsert(b"usable", b"valid").unwrap().status,
            CompletionStatus::Success
        );
        let mut out = [0; 5];
        assert_eq!(
            connector.get(b"usable", &mut out).outcome.unwrap().status,
            CompletionStatus::Success
        );
        assert_eq!(&out, b"valid");
        connector.shutdown().unwrap();
        peer.finish();
    }
}
#[test]
fn copies_progress_without_observation_and_ready_order_can_differ_from_request_order() {
    let mut peer = Peer::start("reverse-copies", 2);
    let connector = Connector::connect(peer.options()).unwrap();
    let first_bytes: Arc<Vec<u8>> = Arc::new(vec![0, 255, 1, 2]);
    let second_bytes: Arc<Vec<u8>> = Arc::new(vec![5, 0, 254]);
    // SAFETY: `first_bytes` remains owned and immutable until the operations drain.
    let first = unsafe {
        connector.submit_put(
            b"first",
            first_bytes.as_ptr(),
            first_bytes.len(),
            MemoryType::CpuDram,
            first_bytes.clone(),
        )
    };
    // SAFETY: `second_bytes` remains owned and immutable until the operations drain.
    let second = unsafe {
        connector.submit_put(
            b"second",
            second_bytes.as_ptr(),
            second_bytes.len(),
            MemoryType::CpuDram,
            second_bytes.clone(),
        )
    };
    assert!(peer.event().starts_with("REQUEST 1 "));
    assert!(peer.event().starts_with("REQUEST 2 "));
    assert_eq!(peer.event(), "GRANT 2 1");
    assert_eq!(peer.event(), "COPY 2 Success");
    assert_eq!(peer.event(), "DONE 2");
    assert_eq!(first.wait_timeout(Duration::ZERO).unwrap(), None);
    assert!(
        matches!(second.wait().unwrap(), ItemResult::Peer(result) if result.status == CompletionStatus::Success)
    );
    peer.command("release");
    assert!(
        matches!(first.wait().unwrap(), ItemResult::Peer(result) if result.status == CompletionStatus::Success)
    );
    let dropped_source = Arc::new(vec![0xfe_u8, 0, 0xff]);
    // SAFETY: dropped_source stays valid until shutdown; context is also retained.
    drop(unsafe {
        connector.submit_put(
            b"dropped",
            dropped_source.as_ptr(),
            dropped_source.len(),
            MemoryType::CpuDram,
            dropped_source.clone(),
        )
    });
    while !peer.event().starts_with("DONE 3") {}
    let mut copied = [0; 3];
    assert_eq!(
        connector
            .get(b"dropped", &mut copied)
            .outcome
            .unwrap()
            .status,
        CompletionStatus::Success
    );
    assert_eq!(copied, [0xfe, 0, 0xff]);
    connector.shutdown().unwrap();
    peer.finish();
}
#[test]
fn a_pinned_old_get_finishes_after_replace_and_clear() {
    let mut peer = Peer::start("pin-read", 4);
    let connector = Connector::connect(peer.options()).unwrap();
    connector.put(b"pin", b"old\0\xff").unwrap();
    let storage = Arc::new(std::sync::Mutex::new(vec![0x33; 8]));
    let mut old = storage.lock().unwrap();
    // SAFETY: the context owns the destination even if this test unwinds.
    // Only the worker accesses its bytes until the handle proves readiness.
    let read = unsafe {
        connector.submit_get(
            b"pin",
            old.as_mut_ptr(),
            old.len(),
            MemoryType::CpuDram,
            storage.clone(),
        )
    };
    while peer.event() != "PIN 2" {}
    assert_eq!(
        connector.upsert(b"pin", b"new").unwrap().status,
        CompletionStatus::Success
    );
    assert!(
        matches!(connector.clear(b"pin").wait().unwrap(), ItemResult::Peer(result) if result.status == CompletionStatus::Success)
    );
    peer.command("release");
    let result = read.wait().unwrap();
    assert_eq!(result.get_disposition(), Some(GetDisposition::Copied(5)));
    assert_eq!(
        result.into_result().unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(&old[..5], b"old\0\xff");
    assert_eq!(&old[5..], &[0x33; 3]);
    let mut missing = [0x22; 8];
    assert_eq!(
        connector.get(b"pin", &mut missing).outcome.unwrap().status,
        CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey)
    );
    assert_eq!(missing, [0x22; 8]);
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn invalid_grants_never_touch_a_get_destination() {
    for scenario in [
        "bad-region",
        "bad-epoch",
        "bad-range",
        "bad-direction",
        "bad-overflow",
        "oversized-get",
    ] {
        let capacity = if matches!(scenario, "bad-direction" | "bad-overflow") {
            64
        } else {
            2
        };
        let mut peer = Peer::start(scenario, capacity);
        let connector = Connector::connect(peer.options()).unwrap();
        let mut destination = vec![0x77; if scenario == "oversized-get" { 2 } else { 8 }];
        let result = connector.get(b"seed", &mut destination);
        assert_eq!(result.disposition, GetDisposition::Unchanged, "{scenario}");
        assert_eq!(
            result.outcome,
            Err(if scenario == "oversized-get" {
                LocalFailure::BufferTooSmall
            } else {
                LocalFailure::ProtocolFault
            }),
            "{scenario}"
        );
        assert!(destination.iter().all(|byte| *byte == 0x77), "{scenario}");
        if scenario == "oversized-get" {
            assert_eq!(
                connector.size_query(b"seed").unwrap().metadata,
                CompletionMetadata::Length(4)
            );
        }
        connector.shutdown().unwrap();
        peer.finish();
    }
}

#[test]
fn upsert_contention_and_commit_refusal_do_not_replace_a_valid_binding() {
    let mut peer = Peer::start("reverse-copies", 2);
    let connector = Connector::connect(peer.options()).unwrap();
    let one = Arc::new(b"one".to_vec());
    let two = Arc::new(b"two".to_vec());
    // SAFETY: both immutable source allocations remain owned until drain.
    let first = unsafe {
        connector.submit_upsert(
            b"same",
            one.as_ptr(),
            one.len(),
            MemoryType::CpuDram,
            one.clone(),
        )
    };
    // SAFETY: `two` remains owned and immutable until the operations drain.
    let second = unsafe {
        connector.submit_upsert(
            b"same",
            two.as_ptr(),
            two.len(),
            MemoryType::CpuDram,
            two.clone(),
        )
    };
    assert!(peer.event().starts_with("REQUEST 1 "));
    assert!(peer.event().starts_with("REQUEST 2 "));
    assert_eq!(
        second.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::MutationContention
    );
    assert_eq!(first.wait_timeout(Duration::ZERO).unwrap(), None);
    peer.command("release");
    assert_eq!(
        first.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::Success
    );
    let mut bytes = [0; 3];
    connector.get(b"same", &mut bytes).outcome.unwrap();
    assert_eq!(&bytes, b"one");
    connector.shutdown().unwrap();
    peer.finish();

    let mut peer = Peer::start("reject-upsert", 2);
    let connector = Connector::connect(peer.options()).unwrap();
    connector.put(b"stable", b"old").unwrap();
    assert_eq!(
        connector.upsert(b"stable", b"new").unwrap().status,
        CompletionStatus::CommitRejected(nixl_store_nsconnector::CommitDetail::BackendFailure)
    );
    connector.get(b"stable", &mut bytes).outcome.unwrap();
    assert_eq!(&bytes, b"old");
    connector.shutdown().unwrap();
    peer.finish();
}
#[test]
fn normal_drain_keeps_the_worker_for_a_late_grant() {
    let mut peer = Peer::start("reverse-copies", 2);
    let mut options = peer.options();
    options.active_calls = 1;
    options.queued_calls = 1;
    let connector = Connector::connect(options).unwrap();
    let source = Arc::new(vec![0, 255, 9]);
    // SAFETY: source stays owned until the handle settles and drain completes.
    let first = unsafe {
        connector.submit_put(
            b"late",
            source.as_ptr(),
            source.len(),
            MemoryType::CpuDram,
            source.clone(),
        )
    };
    assert!(peer.event().starts_with("REQUEST 1 "));
    let undispatched = connector.clear(b"tail");
    let owner = connector.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let shutdown = std::thread::spawn(move || tx.send(owner.shutdown()).unwrap());
    assert_eq!(
        undispatched.wait_timeout(Duration::from_secs(3)).unwrap(),
        Some(ItemResult::Local(LocalFailure::Closed))
    );
    assert!(rx.try_recv().is_err());
    peer.command("release");
    assert_eq!(
        first.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::Success
    );
    rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    shutdown.join().unwrap();
    peer.finish();
}
#[test]
fn socket_failure_preserves_facts_before_grant_after_copy_and_after_terminal() {
    let mut peer = Peer::start("reverse-copies", 1);
    let connector = Connector::connect(peer.options()).unwrap();
    let source = Arc::new(vec![0, 255, 9]);
    // SAFETY: source remains owned through drain below.
    let before = unsafe {
        connector.submit_put(
            b"no-grant",
            source.as_ptr(),
            source.len(),
            MemoryType::CpuDram,
            source.clone(),
        )
    };
    assert!(peer.event().starts_with("REQUEST 1 "));
    peer.command("break");
    assert_eq!(
        before.wait().unwrap(),
        ItemResult::Local(LocalFailure::OutcomeUnknown)
    );
    connector.shutdown().unwrap();
    peer.command("close");
    peer.finish();
    for scenario in ["after-copy", "unhinted-get"] {
        let mut peer = Peer::start(scenario, 1);
        let connector = Connector::connect(peer.options()).unwrap();
        let storage = Arc::new(std::sync::Mutex::new(vec![0xa5; 12]));
        let mut destination = storage.lock().unwrap();
        // SAFETY: the context owns the destination even if this test unwinds.
        // Only the worker accesses its bytes until the handle proves readiness.
        let read = unsafe {
            connector.submit_get(
                b"seed",
                destination.as_mut_ptr(),
                destination.len(),
                MemoryType::CpuDram,
                storage.clone(),
            )
        };
        while peer.event() != "COPY 1 Success" {}
        if scenario == "unhinted-get" {
            peer.command("unhinted");
            while peer.event() != "UNHINTED" {}
        }
        peer.command("break");
        let result = read.wait_timeout(Duration::from_secs(3)).unwrap().unwrap();
        assert_eq!(result.get_disposition(), Some(GetDisposition::Copied(4)));
        if scenario == "unhinted-get" {
            assert_eq!(
                result.into_result().unwrap().status,
                CompletionStatus::Success
            );
        } else {
            assert_eq!(result.into_result(), Err(LocalFailure::OutcomeUnknown));
        }
        assert_eq!(&destination[..4], &[0, 255, 2, 3]);
        assert_eq!(&destination[4..], &[0xa5; 8]);
        connector.shutdown().unwrap();
        peer.command("close");
        peer.finish();
    }
}
