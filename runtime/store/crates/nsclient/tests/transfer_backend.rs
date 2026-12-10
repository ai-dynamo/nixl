// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runs the NIXL transfer backend between two agents of one process.

mod common;

use std::time::{Duration, Instant};

use nixl_store_nsclient::orchestration::{
    NixlTransferBackend, PeerMetadataCache, RemoteTransfer, TransferBackend, TransferPlan,
};
use nixl_store_nsclient::{NixlAgent, PrivateMemory, RegionConfig, SharedMemory};
use nixl_store_types::internal::{
    AllocationAuthority, IpcBufferRef, MemoryType, NixlRemoteDescriptor, PeerId, PoolEpoch,
    RegionId, SegmentId, SegmentRef, SlotBufferRef, SlotGeneration, SlotId, SlotIndex, SlotRef,
    StableSegmentMetadata, TransferError,
};

const LENGTH: usize = 4096;
const VALUE: &[u8] = b"hello from the remote segment";

/// Waits for a started transfer to finish.
fn finish(backend: &mut NixlTransferBackend, plan: &TransferPlan) {
    let mut request = backend.submit(plan).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match backend.poll(&mut request) {
            Some(Ok(())) => return,
            None => {
                assert!(Instant::now() < deadline, "the transfer did not finish");
                std::thread::sleep(Duration::from_millis(1));
            }
            Some(Err(error)) => panic!("the transfer failed: {error:?}"),
        }
    }
}

#[test]
fn real_nixl_reads_and_writes_a_remote_segment() {
    if !common::nixl_available() {
        return;
    }
    let pid = std::process::id();
    let initiator = NixlAgent::new(&format!("nixl-store-initiator-{pid}")).unwrap();
    let target = NixlAgent::new(&format!("nixl-store-target-{pid}")).unwrap();

    let staging_config = RegionConfig::try_new(RegionId::new(1), LENGTH as u64).unwrap();
    let mut staging = initiator
        .register_region(
            staging_config,
            SharedMemory::create(c"nixl-store-backend-test", LENGTH).unwrap(),
        )
        .unwrap();
    // A second local region, as a Local segment's region is beside staging.
    let local_config = RegionConfig::try_new(RegionId::new(3), LENGTH as u64).unwrap();
    let mut local = initiator
        .register_region(
            local_config,
            SharedMemory::create(c"nixl-store-backend-test-local", LENGTH).unwrap(),
        )
        .unwrap();
    let segment_config = RegionConfig::try_new(RegionId::new(2), LENGTH as u64).unwrap();
    let mut segment = target
        .register_region(segment_config, PrivateMemory::create(LENGTH).unwrap())
        .unwrap();

    // Put a value into the target's memory.
    // SAFETY: the segment is a live mapping of LENGTH bytes that nothing else uses.
    unsafe {
        std::ptr::copy_nonoverlapping(
            VALUE.as_ptr(),
            segment.base_address() as *mut u8,
            VALUE.len(),
        );
    }

    // Describe the segment the way the Manager would hand it out.
    let segment_id = SegmentId::try_new(1, AllocationAuthority::Manager).unwrap();
    let slot = SlotBufferRef::new(
        SlotRef::new(
            SlotId::new(PeerId::new(9), SlotIndex::new(0)),
            PoolEpoch::INITIAL,
            SlotGeneration::INITIAL,
        ),
        segment_id,
        0,
        VALUE.len() as u64,
    );
    let descriptor = NixlRemoteDescriptor::new(
        segment.base_address(),
        0,
        MemoryType::CpuDram,
        target.name(),
    );
    let cache = PeerMetadataCache::new(4);
    cache.seed(
        SegmentRef::new(PeerId::new(9), segment_id),
        StableSegmentMetadata::new(
            PoolEpoch::INITIAL,
            descriptor,
            segment.metadata().as_bytes().to_vec(),
            target.local_metadata().unwrap().as_bytes().to_vec(),
        ),
    );
    let peer = cache.lookup(slot.segment_ref(), slot.pool_epoch()).unwrap();

    let mut backend = NixlTransferBackend::new(&initiator, [&staging, &local]).unwrap();
    let range = IpcBufferRef::new(RegionId::new(1), 0, VALUE.len() as u64, PoolEpoch::INITIAL);

    // Read the value into staging.
    finish(
        &mut backend,
        &TransferPlan::Read(RemoteTransfer {
            slot,
            local: range,
            peer: peer.clone(),
        }),
    );
    // SAFETY: staging is a live mapping of LENGTH bytes, and no transfer is running.
    let staged =
        unsafe { std::slice::from_raw_parts(staging.base_address() as *const u8, VALUE.len()) };
    assert_eq!(staged, VALUE);

    // Read the value into the second region, away from its start.
    const LOCAL_OFFSET: u64 = 512;
    finish(
        &mut backend,
        &TransferPlan::Read(RemoteTransfer {
            slot,
            local: IpcBufferRef::new(
                RegionId::new(3),
                LOCAL_OFFSET,
                VALUE.len() as u64,
                local.pool_epoch(),
            ),
            peer: peer.clone(),
        }),
    );
    // SAFETY: the second region is a live mapping of LENGTH bytes, and no
    // transfer is running.
    let read_locally = unsafe {
        std::slice::from_raw_parts(
            (local.base_address() as *const u8).add(LOCAL_OFFSET as usize),
            VALUE.len(),
        )
    };
    assert_eq!(read_locally, VALUE);

    // Overwrite the target through a write of new staging bytes.
    let replacement = b"written back by the initiator";
    // SAFETY: as above; the write transfer has not started.
    unsafe {
        std::ptr::copy_nonoverlapping(
            replacement.as_ptr(),
            staging.base_address() as *mut u8,
            replacement.len(),
        );
    }
    let slot = SlotBufferRef::new(slot.slot_ref(), segment_id, 0, replacement.len() as u64);
    finish(
        &mut backend,
        &TransferPlan::Write(RemoteTransfer {
            local: IpcBufferRef::new(
                RegionId::new(1),
                0,
                replacement.len() as u64,
                PoolEpoch::INITIAL,
            ),
            slot,
            peer: peer.clone(),
        }),
    );
    // SAFETY: the segment is a live mapping and the write has finished.
    let stored = unsafe {
        std::slice::from_raw_parts(segment.base_address() as *const u8, replacement.len())
    };
    assert_eq!(stored, replacement);

    // Fencing an endpoint again succeeds, so two operations can fence one peer.
    // A fenced endpoint stays unavailable to later transfers.
    backend.fence(&peer).unwrap();
    backend.fence(&peer).unwrap();
    assert!(matches!(
        backend.submit(&TransferPlan::Read(RemoteTransfer {
            slot,
            local: IpcBufferRef::new(
                RegionId::new(1),
                0,
                replacement.len() as u64,
                PoolEpoch::INITIAL,
            ),
            peer,
        })),
        Err(TransferError::PeerFenced)
    ));

    drop(backend);
    initiator.deregister_region(&mut staging).unwrap();
    initiator.deregister_region(&mut local).unwrap();
    target.deregister_region(&mut segment).unwrap();
}
