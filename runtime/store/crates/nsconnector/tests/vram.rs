// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]
mod common;
use common::Peer;
use nixl_store_nsconnector::{
    BatchBuffer, BatchKind, CompletionStatus, Connector, CopyDetail, CopyFunction, CopyMode,
    GetDisposition, ItemResult, LocalFailure, MemoryType, RefusalDetail,
};
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

fn simulated_vram_to_cpu() -> Arc<CopyFunction> {
    Arc::new(|source, mut destination| {
        assert_eq!(source.device(), MemoryType::Vram);
        assert!(source.as_slice().is_none());
        assert_eq!(destination.device(), MemoryType::CpuDram);
        let dst = destination
            .as_mut_slice()
            .expect("store mapping is CpuDram");
        // SAFETY: Test passes a host-backed buffer as simulated VRAM.
        let src = unsafe { std::slice::from_raw_parts(source.as_ptr(), source.len()) };
        dst.copy_from_slice(src);
        Ok(())
    })
}

fn simulated_cpu_to_vram() -> Arc<CopyFunction> {
    Arc::new(|source, mut destination| {
        assert_eq!(source.device(), MemoryType::CpuDram);
        let src = source.as_slice().expect("store mapping is CpuDram");
        assert_eq!(destination.device(), MemoryType::Vram);
        assert!(destination.as_mut_slice().is_none());
        // SAFETY: Test passes a host-backed buffer as simulated VRAM.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(destination.as_mut_ptr(), destination.len()) };
        dst.copy_from_slice(src);
        Ok(())
    })
}

/// Submit a simulated-VRAM put or upsert and wait for its completion status.
fn vram_write(
    connector: &Connector,
    upsert: bool,
    key: &[u8],
    data: &[u8],
    mode: CopyMode,
) -> CompletionStatus {
    let bytes = Arc::new(data.to_vec());
    // SAFETY: `bytes` stays owned and immutable until wait() settles.
    let handle = unsafe {
        if upsert {
            connector.submit_upsert_with(
                key,
                bytes.as_ptr(),
                bytes.len(),
                MemoryType::Vram,
                bytes.clone(),
                mode,
            )
        } else {
            connector.submit_put_with(
                key,
                bytes.as_ptr(),
                bytes.len(),
                MemoryType::Vram,
                bytes.clone(),
                mode,
            )
        }
    };
    handle.wait().unwrap().into_result().unwrap().status
}

/// Submit a simulated-VRAM get into `dst` and wait for its item result.
fn vram_get(connector: &Connector, key: &[u8], dst: &mut [u8], mode: CopyMode) -> ItemResult {
    // SAFETY: `dst` stays exclusive and live until wait() settles.
    let handle = unsafe {
        connector.submit_get_with(
            key,
            dst.as_mut_ptr(),
            dst.len(),
            MemoryType::Vram,
            Arc::new(()),
            mode,
        )
    };
    handle.wait().unwrap()
}

/// Read peer events until `expected.len()` `REQUEST` lines have been observed,
/// asserting each operation ID, request kind, and wire device received by the peer.
fn assert_peer_request_devices(peer: &Peer, expected: &[(u64, &str, &str)]) {
    let mut seen = Vec::with_capacity(expected.len());
    while seen.len() < expected.len() {
        let line = peer.event();
        if line.starts_with("REQUEST ") {
            seen.push(line);
        }
    }
    for (line, (op, kind, device)) in seen.iter().zip(expected) {
        let prefix = format!("REQUEST {op} ");
        let req_part = format!(" {kind}(CopyArgs {{");
        let dev_part = format!("device: {device} }})");
        assert!(
            line.starts_with(&prefix) && line.contains(&req_part) && line.contains(&dev_part),
            "unexpected peer request for op {op}: {line}"
        );
    }
}

#[test]
fn vram_put_upsert_get_with_registered_copy_fns_and_vram_to_vram_rejected() {
    let mut peer = Peer::start("values", 4);
    let connector = Connector::connect(peer.options()).unwrap();

    let rejected: Arc<CopyFunction> = Arc::new(|_, _| Ok(()));
    let weak = Arc::downgrade(&rejected);
    assert_eq!(
        connector.register_copy_fn(MemoryType::Vram, MemoryType::Vram, Some(rejected)),
        Err(LocalFailure::InvalidInput)
    );
    assert!(weak.upgrade().is_none());

    connector
        .register_copy_fn(
            MemoryType::Vram,
            MemoryType::CpuDram,
            Some(simulated_vram_to_cpu()),
        )
        .unwrap();
    connector
        .register_copy_fn(
            MemoryType::CpuDram,
            MemoryType::Vram,
            Some(simulated_cpu_to_vram()),
        )
        .unwrap();

    assert_eq!(
        vram_write(
            &connector,
            false,
            b"gpu-key",
            &[0, 255, 11, 22, 33],
            CopyMode::Auto
        ),
        CompletionStatus::Success
    );
    assert_eq!(
        vram_write(
            &connector,
            true,
            b"gpu-key",
            &[0xfe, 0x00, 0x77, 0x88],
            CopyMode::Auto
        ),
        CompletionStatus::Success
    );

    let mut dest = [0xa5_u8; 8];
    let result = vram_get(&connector, b"gpu-key", &mut dest, CopyMode::Auto);
    assert_eq!(
        result.into_result().unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(result.get_disposition(), Some(GetDisposition::Copied(4)));
    assert_eq!(&dest[..4], &[0xfe, 0x00, 0x77, 0x88]);
    assert_eq!(&dest[4..], &[0xa5; 4]);

    // Clearing all overrides keeps built-in CpuDram copies working and fails Auto Vram.
    connector.clear_copy_fns().unwrap();
    let mut cpu_out = [0_u8; 4];
    let cpu_read = connector.get(b"gpu-key", &mut cpu_out);
    assert_eq!(cpu_read.outcome.unwrap().status, CompletionStatus::Success);
    assert_eq!(cpu_out, [0xfe, 0x00, 0x77, 0x88]);
    assert_eq!(
        vram_write(&connector, false, b"after-clear", b"gpu", CopyMode::Auto),
        CompletionStatus::CopyFailed(CopyDetail::CopyFunctionMissing)
    );
    assert_peer_request_devices(
        &peer,
        &[
            (1, "Put", "Vram"),
            (2, "Upsert", "Vram"),
            (3, "Get", "Vram"),
            (4, "Get", "CpuDram"),
            (5, "Put", "Vram"),
        ],
    );

    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn vram_callback_overrides_auto_and_reports_accurate_devices() {
    let mut peer = Peer::start("values", 4);
    let connector = Connector::connect(peer.options()).unwrap();

    let auto_calls = Arc::new(AtomicUsize::new(0));
    let auto_fn: Arc<CopyFunction> = {
        let auto_calls = auto_calls.clone();
        Arc::new(move |_, _| {
            auto_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
    };
    connector
        .register_copy_fn(MemoryType::Vram, MemoryType::CpuDram, Some(auto_fn.clone()))
        .unwrap();
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::Vram, Some(auto_fn))
        .unwrap();

    let cb_devices = Arc::new(Mutex::new(Vec::new()));
    let cb: Arc<CopyFunction> = {
        let cb_devices = cb_devices.clone();
        Arc::new(move |source, mut destination| {
            cb_devices
                .lock()
                .unwrap()
                .push((source.device(), destination.device()));
            // SAFETY: Test passes host-backed buffers as simulated VRAM.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.as_ptr(),
                    destination.as_mut_ptr(),
                    source.len(),
                );
            }
            Ok(())
        })
    };

    assert_eq!(
        vram_write(
            &connector,
            false,
            b"cb-key",
            b"vram-cb",
            CopyMode::Callback(cb.clone())
        ),
        CompletionStatus::Success
    );
    assert_eq!(
        vram_write(
            &connector,
            true,
            b"cb-key",
            b"vram-up",
            CopyMode::Callback(cb.clone())
        ),
        CompletionStatus::Success
    );

    let mut dest = [0_u8; 7];
    let get = vram_get(&connector, b"cb-key", &mut dest, CopyMode::Callback(cb));
    assert_eq!(get.into_result().unwrap().status, CompletionStatus::Success);
    assert_eq!(&dest, b"vram-up");
    assert_eq!(auto_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        *cb_devices.lock().unwrap(),
        vec![
            (MemoryType::Vram, MemoryType::CpuDram),
            (MemoryType::Vram, MemoryType::CpuDram),
            (MemoryType::CpuDram, MemoryType::Vram),
        ]
    );
    assert_peer_request_devices(
        &peer,
        &[
            (1, "Put", "Vram"),
            (2, "Upsert", "Vram"),
            (3, "Get", "Vram"),
        ],
    );

    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn mixed_cpu_and_vram_batch_does_not_retain_unrelated_pair_arcs() {
    let mut peer = Peer::start("batch-values", 4);
    let connector = Connector::connect(peer.options()).unwrap();

    let cpu_calls = Arc::new(AtomicUsize::new(0));
    let vram_calls = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let (entered, started) = mpsc::channel();

    let cpu_fn: Arc<CopyFunction> = {
        let cpu_calls = cpu_calls.clone();
        let gate = gate.clone();
        Arc::new(move |source, mut destination| {
            if cpu_calls.fetch_add(1, Ordering::Relaxed) == 1 {
                entered.send(()).unwrap();
                let mut open = gate.0.lock().unwrap();
                while !*open {
                    open = gate.1.wait(open).unwrap();
                }
            }
            destination
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(source.as_slice().unwrap());
            Ok(())
        })
    };
    let vram_fn: Arc<CopyFunction> = {
        let vram_calls = vram_calls.clone();
        let copy = simulated_vram_to_cpu();
        Arc::new(move |source, destination| {
            vram_calls.fetch_add(1, Ordering::Relaxed);
            copy(source, destination)
        })
    };
    let weak_vram = Arc::downgrade(&vram_fn);
    connector
        .register_copy_fn(MemoryType::CpuDram, MemoryType::CpuDram, Some(cpu_fn))
        .unwrap();
    connector
        .register_copy_fn(MemoryType::Vram, MemoryType::CpuDram, Some(vram_fn))
        .unwrap();

    let buf = |data: &[u8], device| {
        let storage = Arc::new(data.to_vec());
        BatchBuffer {
            address: storage.as_ptr().cast_mut(),
            length: storage.len(),
            device,
            context: storage,
        }
    };

    // SAFETY: Each BatchBuffer context owns its immutable Vec through readiness.
    let mixed = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"k-cpu", b"k-vram"],
            vec![
                buf(b"cpu-item", MemoryType::CpuDram),
                buf(b"gpu-item", MemoryType::Vram),
            ],
            CopyMode::Auto,
        )
    };
    let results = mixed.wait().unwrap().unwrap();
    assert_eq!(results.len(), 2);
    for item in results {
        assert_eq!(
            item.into_result().unwrap().status,
            CompletionStatus::Success
        );
    }
    assert_eq!(cpu_calls.load(Ordering::Relaxed), 1);
    assert_eq!(vram_calls.load(Ordering::Relaxed), 1);
    assert_peer_request_devices(&peer, &[(1, "Put", "CpuDram"), (2, "Put", "Vram")]);

    // A CpuDram-only batch blocked in cpu_fn must not retain the (Vram, CpuDram) Arc.
    struct GateRelease(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for GateRelease {
        fn drop(&mut self) {
            *self.0.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.0.1.notify_all();
        }
    }
    let gate_release = GateRelease(gate.clone());
    // SAFETY: The BatchBuffer context owns its immutable Vec through readiness.
    let cpu_only = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"k-cpu-2"],
            vec![buf(b"cpu-only", MemoryType::CpuDram)],
            CopyMode::Auto,
        )
    };
    started.recv_timeout(Duration::from_secs(3)).unwrap();
    connector
        .register_copy_fn(MemoryType::Vram, MemoryType::CpuDram, None)
        .unwrap();
    assert!(
        weak_vram.upgrade().is_none(),
        "CpuDram-only batch retained unrelated (Vram, CpuDram) Arc"
    );

    drop(gate_release);
    assert_eq!(
        cpu_only.wait().unwrap().unwrap()[0]
            .into_result()
            .unwrap()
            .status,
        CompletionStatus::Success
    );

    // Mixed Auto batch after clearing (Vram, CpuDram): CpuDram succeeds while Vram fails cleanly.
    // SAFETY: Each BatchBuffer context owns its immutable Vec through readiness.
    let partial = unsafe {
        connector.submit_many(
            BatchKind::Put,
            &[b"k-cpu-ok", b"k-vram-miss"],
            vec![
                buf(b"cpu-ok", MemoryType::CpuDram),
                buf(b"vram-no", MemoryType::Vram),
            ],
            CopyMode::Auto,
        )
    };
    let partial_results = partial.wait().unwrap().unwrap();
    assert_eq!(
        partial_results[0].into_result().unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(
        partial_results[1].into_result().unwrap().status,
        CompletionStatus::CopyFailed(CopyDetail::CopyFunctionMissing)
    );

    let mut out = [0_u8; 8];
    connector.get(b"k-vram", &mut out).outcome.unwrap();
    assert_eq!(&out, b"gpu-item");
    assert_peer_request_devices(
        &peer,
        &[
            (3, "Put", "CpuDram"),
            (4, "Put", "CpuDram"),
            (5, "Put", "Vram"),
            (6, "Get", "CpuDram"),
        ],
    );

    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn peer_rejects_vram_with_unsupported_device_while_cpu_dram_succeeds() {
    let mut peer = Peer::start("reject-vram", 4);
    let connector = Connector::connect(peer.options()).unwrap();

    let cb: Arc<CopyFunction> = Arc::new(|_, _| panic!("refused request must not copy"));
    assert_eq!(
        vram_write(
            &connector,
            false,
            b"vram-put",
            &[1, 2, 3],
            CopyMode::Callback(cb.clone())
        ),
        CompletionStatus::ResolveRefusal(RefusalDetail::UnsupportedDevice)
    );
    assert_eq!(
        vram_write(
            &connector,
            true,
            b"vram-upsert",
            &[1, 2, 3],
            CopyMode::Callback(cb.clone())
        ),
        CompletionStatus::ResolveRefusal(RefusalDetail::UnsupportedDevice)
    );

    let mut dst = [0x55_u8; 8];
    let get = vram_get(&connector, b"seed", &mut dst, CopyMode::Callback(cb));
    assert_eq!(
        get.into_result().unwrap().status,
        CompletionStatus::ResolveRefusal(RefusalDetail::UnsupportedDevice)
    );
    assert_eq!(get.get_disposition(), Some(GetDisposition::Unchanged));
    assert_eq!(dst, [0x55; 8]);

    assert_eq!(
        connector.put(b"cpu-ok", b"ok").unwrap().status,
        CompletionStatus::Success
    );
    assert_peer_request_devices(
        &peer,
        &[
            (1, "Put", "Vram"),
            (2, "Upsert", "Vram"),
            (3, "Get", "Vram"),
            (4, "Put", "CpuDram"),
        ],
    );
    connector.shutdown().unwrap();
    peer.finish();
}

#[test]
fn vram_callback_preserves_high_bit_64bit_addresses() {
    let mut peer = Peer::start("values", 4);
    let connector = Connector::connect(peer.options()).unwrap();

    let synthetic_addr = (1_usize << (usize::BITS - 1)) | 0x1000;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cb: Arc<CopyFunction> = {
        let seen = seen.clone();
        Arc::new(move |source, mut destination| {
            if source.device() == MemoryType::Vram {
                seen.lock().unwrap().push(source.as_ptr() as usize);
                destination.as_mut_slice().unwrap().copy_from_slice(b"hi64");
            } else {
                seen.lock().unwrap().push(destination.as_mut_ptr() as usize);
                assert_eq!(source.as_slice().unwrap(), b"hi64");
            }
            Ok(())
        })
    };

    // SAFETY: Callback checks only the raw pointer value and never dereferences it.
    let put = unsafe {
        connector.submit_put_with(
            b"hi64-key",
            synthetic_addr as *const u8,
            4,
            MemoryType::Vram,
            Arc::new(()),
            CopyMode::Callback(cb.clone()),
        )
    };
    assert_eq!(
        put.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::Success
    );

    // SAFETY: Callback checks only the raw pointer value and never dereferences it.
    let get = unsafe {
        connector.submit_get_with(
            b"hi64-key",
            synthetic_addr as *mut u8,
            4,
            MemoryType::Vram,
            Arc::new(()),
            CopyMode::Callback(cb),
        )
    };
    assert_eq!(
        get.wait().unwrap().into_result().unwrap().status,
        CompletionStatus::Success
    );
    assert_eq!(*seen.lock().unwrap(), vec![synthetic_addr, synthetic_addr]);
    assert_peer_request_devices(&peer, &[(1, "Put", "Vram"), (2, "Get", "Vram")]);

    connector.shutdown().unwrap();
    peer.finish();
}
