// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Barrier};

use nixl_store_allocator::{
    CapacitySnapshot, GlobalSegmentAllocator, SegmentAllocator, SlotAllocation, SlotArena,
    SlotClass, SlotClassLayout,
};
use nixl_store_types::api::{IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{
    AcquireSeqNum, AllocationAuthority, AllocationConstraints, AllocationSerial, CapacityReport,
    CapacityReportSeq, ClearResponse, CompletionRecord, LocalSlotProposal, MemoryType,
    NixlRemoteDescriptor, PoolEpoch, ProtocolVersion, RegionId, RegisterRequest, RequestSeq,
    RpcSessionId, SegmentCapacity, SegmentId, SegmentInfo, SegmentRef, SizeClassCapacity,
    SizeClassId, SlotBufferRef, SlotIndex, StableSegmentMetadata, WriteFailed, WriteFailureReason,
};
use nixl_store_types::internal::{
    FenceOwner, FenceResolution, LocalPublish, ReadFenceKind, ReleaseAuthorization,
    ResolveReadFence,
};

use super::*;

const METADATA_CAPACITY: usize = 8;
const WRITER_LOCAL_SEGMENT_ID: u64 = 10;
const GLOBAL_SEGMENT_ID: u64 = 20;
const READER_SEGMENT_ID: u64 = 30;
const REGION_ID_BASE: u64 = 100;
const SLOT_COUNT: u64 = 2;
const SLOT_CAPACITY: u64 = 64;
const SEGMENT_CAPACITY: u64 = SLOT_COUNT * SLOT_CAPACITY;
const VALUE_LENGTH: u64 = SLOT_CAPACITY / 2;
const CONCURRENT_REQUEST_COUNT: u64 = 8;

fn object(name: &[u8]) -> ObjectId {
    let limits = IdentifierLimits::new(64, 64);
    ObjectId::new(
        Namespace::try_new(b"service", limits).unwrap(),
        Key::try_new(name, limits).unwrap(),
    )
}

fn mutation_id(peer_id: PeerId, request: u64) -> MutationId {
    MutationId::new(peer_id, RpcSessionId::new(1), RequestSeq::new(request))
}

fn context(peer_id: PeerId, request: u64) -> RequestContext {
    RequestContext::new(peer_id, RpcSessionId::new(1), RequestSeq::new(request))
}

fn answer_clear(peer_id: PeerId, request: u64, response: ClearResponse) -> ManagerOutbound {
    ManagerOutbound::ClearResponse {
        context: context(peer_id, request),
        response,
    }
}

fn local_capacity() -> CapacityReport {
    CapacityReport::new(
        CapacityReportSeq::new(1),
        vec![SizeClassCapacity::new(
            SLOT_CAPACITY,
            SLOT_COUNT,
            SLOT_COUNT,
            SEGMENT_CAPACITY,
        )],
        Some(SLOT_CAPACITY),
    )
}

fn remote_descriptor(segment_id: u64) -> NixlRemoteDescriptor {
    NixlRemoteDescriptor::new(
        0x1000 * segment_id,
        segment_id,
        MemoryType::CpuDram,
        "nsclient-agent".to_owned(),
    )
}

fn segment(segment_id: u64, authority: AllocationAuthority) -> SegmentInfo {
    SegmentInfo::new(
        SegmentId::try_new(segment_id, authority).unwrap(),
        RegionId::new(REGION_ID_BASE + segment_id),
        PoolEpoch::INITIAL,
        remote_descriptor(segment_id),
        match authority {
            AllocationAuthority::NsClient => SegmentCapacity::NsClient(local_capacity()),
            AllocationAuthority::Manager => SegmentCapacity::Manager,
        },
        AllocationConstraints::new(1, SLOT_CAPACITY, 1),
        SEGMENT_CAPACITY,
        vec![segment_id as u8],
    )
}

fn register(catalog: &ClientCatalog, infos: Vec<SegmentInfo>) -> PeerId {
    let segment_ids: Vec<_> = infos.iter().map(SegmentInfo::segment_id).collect();
    let peer_id = catalog
        .register(&RegisterRequest::new(
            PROTOCOL_VERSION,
            infos,
            vec![1, 2, 3],
        ))
        .unwrap();
    for segment_id in segment_ids {
        catalog.activate_segment(peer_id, segment_id).unwrap();
    }
    catalog.activate_peer(peer_id).unwrap();
    peer_id
}

fn global_layout() -> SlotClassLayout {
    SlotClassLayout::try_new(
        SlotIndex::new(100),
        SLOT_COUNT,
        SLOT_CAPACITY,
        0,
        SLOT_CAPACITY,
        SEGMENT_CAPACITY,
    )
    .unwrap()
}

fn global_segment_id() -> SegmentId {
    SegmentId::try_new(GLOBAL_SEGMENT_ID, AllocationAuthority::Manager).unwrap()
}

fn global_arena() -> SlotArena {
    SlotArena::try_new(
        RegionId::new(REGION_ID_BASE + GLOBAL_SEGMENT_ID),
        vec![SlotClass::new(SizeClassId::new(1), global_layout())],
    )
    .unwrap()
}

fn global_allocator(
    segment_ref: SegmentRef,
    arena: impl SegmentAllocator + 'static,
) -> GlobalAllocator {
    let allocator = GlobalAllocator::new();
    allocator
        .register_segment(
            segment_ref,
            GlobalSegmentAllocator::new(arena, PoolEpoch::INITIAL),
        )
        .unwrap();
    allocator
}

fn service() -> (
    ManagerService<METADATA_CAPACITY>,
    PeerId,
    PeerId,
    SegmentRef,
) {
    service_with_global_arena(global_arena())
}

fn service_with_global_arena(
    arena: impl SegmentAllocator + 'static,
) -> (
    ManagerService<METADATA_CAPACITY>,
    PeerId,
    PeerId,
    SegmentRef,
) {
    let catalog = ClientCatalog::new();
    let writer = register(
        &catalog,
        vec![
            segment(WRITER_LOCAL_SEGMENT_ID, AllocationAuthority::NsClient),
            segment(GLOBAL_SEGMENT_ID, AllocationAuthority::Manager),
        ],
    );
    let reader = register(
        &catalog,
        vec![segment(READER_SEGMENT_ID, AllocationAuthority::NsClient)],
    );
    let global_segment = SegmentRef::new(writer, global_segment_id());
    let slot_table = SlotTable::new(8, 8, 8, 2).unwrap();
    slot_table.register_peer(writer).unwrap();
    slot_table.register_peer(reader).unwrap();
    (
        ManagerService::new(
            catalog,
            slot_table,
            global_allocator(global_segment, arena),
            PlacementPolicy::LocalFirst,
            ManagerConfig::default().max_global_slots_per_peer,
            GlobalSlotLayout::SizeClasses,
        ),
        writer,
        reader,
        global_segment,
    )
}

fn put_global(
    service: &ManagerService<METADATA_CAPACITY>,
    writer: PeerId,
    request: u64,
    object_id: &ObjectId,
) -> SlotRef {
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, request),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    assert_eq!(
        service.handle_commit(
            context(writer, request),
            CommitRequest::new_put(
                object_id.clone(),
                buffer.slot_ref(),
                RequestSeq::new(request),
            ),
        ),
        CommitResponse::Committed { publish: None }
    );
    buffer.slot_ref()
}

/// Starts an Upsert that must resolve to Update with a Global placement.
fn start_update(
    service: &ManagerService<METADATA_CAPACITY>,
    writer: PeerId,
    request: u64,
    object_id: &ObjectId,
) -> (SlotBufferRef, SlotRef) {
    let StartPutResponse::Update {
        placement: Placement::Global { buffer },
        base_version,
    } = service.handle_start_put(
        context(writer, request),
        StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("visible-key Upsert must resolve to Update");
    };
    (buffer, base_version)
}

/// Returns the number of allocator slots currently in use on a segment.
fn allocated_slots(service: &ManagerService<METADATA_CAPACITY>, segment_ref: SegmentRef) -> u64 {
    service
        .allocator
        .capacity_snapshot(segment_ref)
        .unwrap()
        .allocated_slots()
}

#[test]
fn absent_global_upsert_resolves_to_put_and_commits() {
    let (service, writer, _, _) = service();
    let object_id = object(b"upsert-absent");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 60),
        StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("absent Upsert must resolve to Put mode");
    };

    assert_eq!(
        service.handle_commit(
            context(writer, 61),
            CommitRequest::new_upsert(
                object_id.clone(),
                buffer.slot_ref(),
                RequestSeq::new(60),
                None,
            ),
        ),
        CommitResponse::Committed { publish: None }
    );
    assert_eq!(
        service.handle_start_get(
            context(writer, 61),
            StartGetRequest::new(object_id, AcquireSeqNum::new(60), SLOT_CAPACITY),
        ),
        StartGetResponse::Acquired { buffer }
    );
}

#[test]
fn repeated_start_upsert_is_refused_without_disturbing_the_first() {
    let (service, writer, _, segment_ref) = service();
    let object_id = object(b"upsert-repeat");
    let request = || {
        service.handle_start_put(
            context(writer, 60),
            StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
        )
    };
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = request()
    else {
        panic!("absent Upsert must resolve to Put mode");
    };

    assert_eq!(
        request(),
        StartPutResponse::Rejected {
            error: StartPutError::Internal
        }
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    assert_eq!(
        service.handle_commit(
            context(writer, 61),
            CommitRequest::new_upsert(object_id, buffer.slot_ref(), RequestSeq::new(60), None),
        ),
        CommitResponse::Committed { publish: None }
    );
}

#[test]
fn start_put_ignores_a_local_proposal_and_places_globally() {
    let (service, writer, _, _) = service();
    let proposal = LocalSlotProposal::new(SlotBufferRef::new(
        SlotRef::new(
            SegmentRef::new(
                writer,
                SegmentId::try_new(9, AllocationAuthority::NsClient).unwrap(),
            ),
            PoolEpoch::new(1),
            AllocationSerial::new(1),
        ),
        0,
        SLOT_CAPACITY,
    ))
    .unwrap();
    let request = StartPutRequest::new(object(b"proposed"), VALUE_LENGTH, None)
        .with_local_proposal(proposal)
        .unwrap();

    assert!(matches!(
        service.handle_start_put(context(writer, 60), request),
        StartPutResponse::Put {
            placement: Placement::Global { .. }
        }
    ));
}

#[test]
fn global_upsert_update_swaps_visibility_and_reclaims_old() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"upsert-global");
    let old = put_global(&service, writer, 70, &object_id);

    let (new_buffer, base_version) = start_update(&service, writer, 71, &object_id);
    assert_eq!(base_version, old);
    assert_eq!(
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(70), u64::MAX)
            .unwrap()
            .slot_ref(),
        old
    );

    assert_eq!(
        service.handle_commit(
            context(writer, 72),
            CommitRequest::new_upsert(
                object_id.clone(),
                new_buffer.slot_ref(),
                RequestSeq::new(71),
                Some(old),
            ),
        ),
        CommitResponse::Committed { publish: None }
    );
    assert_eq!(
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(71), u64::MAX)
            .unwrap()
            .slot_ref(),
        new_buffer.slot_ref()
    );
    assert_eq!(
        allocated_slots(&service, segment_ref),
        2,
        "the old generation remains while its reader is active"
    );
    assert_eq!(
        service.handle_completion(CompletionNotif::new(vec![CompletionRecord::new(
            reader,
            AcquireSeqNum::new(70),
        )])),
        Vec::new()
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
}

#[test]
fn global_update_without_readers_releases_old_generation_immediately() {
    let (service, writer, _, segment_ref) = service();
    let object_id = object(b"upsert-immediate-release");
    let old = put_global(&service, writer, 80, &object_id);
    let (buffer, base_version) = start_update(&service, writer, 81, &object_id);
    assert_eq!(base_version, old);
    assert_eq!(
        service.handle_commit(
            context(writer, 82),
            CommitRequest::new_upsert(
                object_id,
                buffer.slot_ref(),
                RequestSeq::new(81),
                Some(old),
            ),
        ),
        CommitResponse::Committed { publish: None }
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
}

#[test]
fn update_commit_with_wrong_base_is_rejected_without_hiding_old_value() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"upsert-invalid-base");
    let old = put_global(&service, writer, 90, &object_id);
    let (buffer, _) = start_update(&service, writer, 91, &object_id);

    let wrong_base = SlotRef::new(
        old.segment_ref(),
        old.pool_epoch(),
        old.allocation_serial().checked_next().unwrap(),
    );
    assert_eq!(
        service.handle_commit(
            context(writer, 93),
            CommitRequest::new_upsert(
                object_id.clone(),
                buffer.slot_ref(),
                RequestSeq::new(91),
                Some(wrong_base),
            ),
        ),
        CommitResponse::Rejected {
            error: CommitError::BaseVersionMismatch,
        }
    );
    assert_eq!(
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(90), u64::MAX)
            .unwrap()
            .slot_ref(),
        old
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
}

#[test]
fn clear_wins_pending_update_and_late_commit_is_cancelled() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"upsert-clear-race");
    let old = put_global(&service, writer, 100, &object_id);
    let (buffer, base_version) = start_update(&service, writer, 101, &object_id);
    assert_eq!(base_version, old);
    assert_eq!(
        service.handle_clear(context(reader, 100), ClearRequest::new(object_id.clone())),
        vec![answer_clear(reader, 100, ClearResponse::Completed)]
    );
    assert_eq!(
        service.handle_commit(
            context(writer, 102),
            CommitRequest::new_upsert(
                object_id,
                buffer.slot_ref(),
                RequestSeq::new(101),
                Some(old),
            ),
        ),
        CommitResponse::Cancelled
    );
    assert_eq!(allocated_slots(&service, segment_ref), 0);
}

#[test]
fn failed_update_placement_preserves_old_value_and_is_retryable() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"upsert-capacity-rollback");
    let old = put_global(&service, writer, 110, &object_id);
    // Fill the remaining Global slot so the Update has nowhere to go.
    let filler = object(b"upsert-capacity-filler");
    put_global(&service, writer, 111, &filler);
    assert_eq!(
        service.handle_start_put(
            context(writer, 112),
            StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
        ),
        StartPutResponse::Rejected {
            error: StartPutError::InsufficientCapacity,
        }
    );
    assert_eq!(
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(110), u64::MAX)
            .unwrap()
            .slot_ref(),
        old
    );
    assert_eq!(
        service.handle_clear(context(reader, 111), ClearRequest::new(filler)),
        vec![answer_clear(reader, 111, ClearResponse::Completed)]
    );
    assert!(matches!(
        service.handle_start_put(
            context(writer, 113),
            StartPutRequest::new_upsert(object_id, VALUE_LENGTH, None),
        ),
        StartPutResponse::Update { .. }
    ));
}

#[test]
fn second_update_reports_contention_and_third_hits_retention_limit() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"upsert-contention");
    put_global(&service, writer, 120, &object_id);
    let (buffer, base_version) = start_update(&service, writer, 121, &object_id);
    assert_eq!(
        service.handle_start_put(
            context(writer, 122),
            StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
        ),
        StartPutResponse::Rejected {
            error: StartPutError::MutationContention,
        }
    );

    // A reader keeps the old generation retained after the swap, so a third
    // generation exceeds the per-key limit.
    service
        .slot_table
        .acquire(&object_id, reader, AcquireSeqNum::new(120), u64::MAX)
        .unwrap();
    assert_eq!(
        service.handle_commit(
            context(writer, 123),
            CommitRequest::new_upsert(
                object_id.clone(),
                buffer.slot_ref(),
                RequestSeq::new(121),
                Some(base_version),
            ),
        ),
        CommitResponse::Committed { publish: None }
    );
    assert_eq!(
        service.handle_start_put(
            context(writer, 124),
            StartPutRequest::new_upsert(object_id, VALUE_LENGTH, None),
        ),
        StartPutResponse::Rejected {
            error: StartPutError::RetainedGenerationLimit,
        }
    );
}

// Exercises the minimal Global happy path through placement, commit,
// Manager-mediated GET, and completion while Local eligibility also exists.
#[test]
fn global_put_get_flow_uses_the_canonical_slot() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"global-flow");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 1),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };

    assert_eq!(
        service.handle_commit(
            context(writer, 1),
            CommitRequest::new_put(object_id.clone(), buffer.slot_ref(), RequestSeq::new(1)),
        ),
        CommitResponse::Committed { publish: None }
    );

    assert_eq!(
        service.handle_start_get(
            context(reader, 1),
            StartGetRequest::new(object_id, AcquireSeqNum::new(1), VALUE_LENGTH),
        ),
        StartGetResponse::Acquired { buffer }
    );
    assert_eq!(
        service.handle_completion(CompletionNotif::new(vec![CompletionRecord::new(
            reader,
            AcquireSeqNum::new(1),
        )])),
        Vec::new()
    );
}

#[test]
fn undersized_get_returns_required_length_without_holding_the_slot() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"get-capacity");
    put_global(&service, writer, 1, &object_id);
    for capacity in [0, VALUE_LENGTH - 1] {
        assert_eq!(
            service.handle_start_get(
                context(reader, 1),
                StartGetRequest::new(object_id.clone(), AcquireSeqNum::new(1), capacity),
            ),
            StartGetResponse::BufferTooSmall {
                required_length: VALUE_LENGTH,
            }
        );
    }
    assert_eq!(
        service.slot_table.complete(reader, AcquireSeqNum::new(1)),
        Ok(None)
    );
    assert!(matches!(
        service.slot_table.clear(
            &object_id,
            FenceOwner::new(reader, RpcSessionId::new(1), RequestSeq::new(99)),
            |_| {}
        ),
        Ok(crate::slot_table::ClearOutcome::BindingInvalidated {
            release_ready: true,
            ..
        })
    ));
}

// Typed handlers map stable response errors, preserve StartPut identity through
// Commit, and reject a duplicate key before another allocator claim.
#[test]
fn typed_handlers_map_errors_and_put_identity() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"typed-errors");
    assert_eq!(
        service.handle_start_get(
            context(reader, 1),
            StartGetRequest::new(object_id.clone(), AcquireSeqNum::new(1), SLOT_CAPACITY),
        ),
        StartGetResponse::Rejected {
            error: StartGetError::MissingKey,
        }
    );

    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 1),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    assert_eq!(
        service.handle_start_put(
            context(writer, 2),
            StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
        ),
        StartPutResponse::Rejected {
            error: StartPutError::KeyAlreadyBound,
        }
    );
    assert_eq!(
        service
            .allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .allocated_slots(),
        1
    );
    assert_eq!(
        service.handle_commit(
            context(writer, 2),
            CommitRequest::new_put(object_id.clone(), buffer.slot_ref(), RequestSeq::new(2)),
        ),
        CommitResponse::Rejected {
            error: CommitError::StaleReference,
        }
    );
    assert_eq!(
        service.handle_commit(
            context(writer, 3),
            CommitRequest::new_put(object_id, buffer.slot_ref(), RequestSeq::new(1)),
        ),
        CommitResponse::Committed { publish: None }
    );
}

// StartPut distinguishes an invalid value size from the absence of any
// Manager-owned segment eligible for placement.
#[test]
fn start_put_rejects_invalid_size_and_missing_global_segments() {
    let (service, writer, _, global_segment) = service();
    assert_eq!(
        service.handle_start_put(
            context(writer, 1),
            StartPutRequest::new(object(b"zero"), 0, None),
        ),
        StartPutResponse::Rejected {
            error: StartPutError::InvalidValueSize,
        }
    );

    service
        .catalog
        .begin_segment_draining(writer, global_segment.segment_id())
        .unwrap();
    assert_eq!(
        service.handle_start_put(
            context(writer, 2),
            StartPutRequest::new(object(b"no-global"), VALUE_LENGTH, None),
        ),
        StartPutResponse::Rejected {
            error: StartPutError::NoEligibleSegment,
        }
    );
}

// Concurrent duplicate PUTs admit one key owner and consume one physical slot.
#[test]
fn concurrent_duplicate_puts_admit_one_allocation() {
    let (service, writer, _, segment_ref) = service();
    let service = Arc::new(service);
    let object_id = object(b"concurrent");
    let barrier = Arc::new(Barrier::new(
        usize::try_from(CONCURRENT_REQUEST_COUNT + 1).unwrap(),
    ));
    let threads: Vec<_> = (1..=CONCURRENT_REQUEST_COUNT)
        .map(|request| {
            let service = Arc::clone(&service);
            let object_id = object_id.clone();
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                service.handle_start_put(
                    context(writer, request),
                    StartPutRequest::new(object_id, VALUE_LENGTH, None),
                )
            })
        })
        .collect();

    barrier.wait();
    let results: Vec<_> = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect();
    assert_eq!(
        results
            .iter()
            .filter(|result| {
                matches!(
                    result,
                    StartPutResponse::Put {
                        placement: Placement::Global { .. }
                    }
                )
            })
            .count(),
        1
    );
    assert!(
        results
            .iter()
            .filter(|result| matches!(result, StartPutResponse::Rejected { .. }))
            .all(|result| {
                matches!(
                    result,
                    StartPutResponse::Rejected {
                        error: StartPutError::KeyAlreadyBound
                    }
                )
            })
    );
    assert_eq!(
        service
            .allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .allocated_slots(),
        1
    );
}

// An allocator-capacity failure rolls back the key reservation so admission
// can be retried once capacity becomes available.
#[test]
fn capacity_failure_rolls_back_key_reservation() {
    let (service, writer, _, segment_ref) = service();
    for request in 1..=SLOT_COUNT {
        assert!(matches!(
            service.handle_start_put(
                context(writer, request),
                StartPutRequest::new(
                    object(format!("full-{request}").as_bytes()),
                    VALUE_LENGTH,
                    None,
                ),
            ),
            StartPutResponse::Put {
                placement: Placement::Global { .. }
            }
        ));
    }
    let retry_id = object(b"retry");
    let retry_request = SLOT_COUNT + 1;
    let retry_owner = mutation_id(writer, retry_request);
    assert_eq!(
        service.handle_start_put(
            context(writer, retry_request),
            StartPutRequest::new(retry_id.clone(), VALUE_LENGTH, None),
        ),
        StartPutResponse::Rejected {
            error: StartPutError::InsufficientCapacity,
        }
    );

    assert_eq!(
        service
            .slot_table
            .begin_put(retry_id.clone(), retry_owner, segment_ref, VALUE_LENGTH),
        Ok(())
    );
    assert!(matches!(
        service
            .slot_table
            .abort_put(&retry_id, retry_owner, None, |_| {}),
        Ok(crate::slot_table::ClearOutcome::ReservationCancelled { slot_ref: None, .. })
    ));
}

#[test]
fn global_clear_releases_immediately_or_after_the_final_reader() {
    let (service, writer, reader, segment_ref) = service();
    let delayed_id = object(b"clear-global-delayed");
    put_global(&service, writer, 10, &delayed_id);
    service
        .slot_table
        .acquire(&delayed_id, reader, AcquireSeqNum::new(10), u64::MAX)
        .unwrap();
    service
        .slot_table
        .acquire(&delayed_id, reader, AcquireSeqNum::new(11), u64::MAX)
        .unwrap();

    assert_eq!(
        service.handle_clear(context(reader, 10), ClearRequest::new(delayed_id.clone()),),
        vec![answer_clear(reader, 10, ClearResponse::Completed)]
    );
    assert_eq!(
        service.handle_start_get(
            context(reader, 12),
            StartGetRequest::new(delayed_id.clone(), AcquireSeqNum::new(12), SLOT_CAPACITY),
        ),
        StartGetResponse::Rejected {
            error: StartGetError::MissingKey,
        }
    );
    assert_eq!(
        service
            .allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .allocated_slots(),
        1
    );
    assert_eq!(
        service.handle_completion(CompletionNotif::new(vec![
            CompletionRecord::new(PeerId::new(999), AcquireSeqNum::new(1)),
            CompletionRecord::new(reader, AcquireSeqNum::new(10)),
        ])),
        Vec::new()
    );
    assert_eq!(
        service
            .allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .allocated_slots(),
        1
    );
    assert_eq!(
        service.handle_completion(CompletionNotif::new(vec![CompletionRecord::new(
            reader,
            AcquireSeqNum::new(11),
        )])),
        Vec::new()
    );
    assert_eq!(
        service
            .allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .allocated_slots(),
        0
    );

    // Once the final reader releases the old generation, the key can be put
    // again and a reader-free clear reclaims it immediately.
    put_global(&service, writer, 11, &delayed_id);
    assert_eq!(
        service.handle_clear(context(reader, 11), ClearRequest::new(delayed_id)),
        vec![answer_clear(reader, 11, ClearResponse::Completed)]
    );
    assert_eq!(
        service
            .allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .allocated_slots(),
        0
    );
}

/// Wraps a real arena so its first physical release fails.
fn fail_first_global_release() -> impl SegmentAllocator {
    #[derive(Debug)]
    struct FailRelease {
        arena: SlotArena,
        fail: bool,
    }

    impl SegmentAllocator for FailRelease {
        fn allocate(&mut self, size: u64) -> Result<SlotAllocation, AllocatorError> {
            SegmentAllocator::allocate(&mut self.arena, size)
        }

        fn release(&mut self, index: SlotIndex) -> Result<(), AllocatorError> {
            if std::mem::take(&mut self.fail) {
                return Err(AllocatorError::InvalidSlot);
            }
            SegmentAllocator::release(&mut self.arena, index)
        }

        fn region_id(&self) -> RegionId {
            self.arena.region_id()
        }

        fn is_allocated(&self, index: SlotIndex) -> Result<bool, AllocatorError> {
            self.arena.is_allocated(index)
        }

        fn capacity_snapshot(&self) -> CapacitySnapshot {
            self.arena.capacity_snapshot()
        }
    }

    FailRelease {
        arena: global_arena(),
        fail: true,
    }
}

#[test]
fn global_clear_keeps_its_response_when_allocator_release_fails() {
    let (service, writer, reader, segment_ref) =
        service_with_global_arena(fail_first_global_release());
    let object_id = object(b"clear-release-failure");
    let slot_ref = put_global(&service, writer, 20, &object_id);

    assert_eq!(
        service.handle_clear(context(reader, 20), ClearRequest::new(object_id.clone())),
        vec![answer_clear(reader, 20, ClearResponse::Completed)]
    );
    assert_eq!(service.slot_table.retained_count(&object_id), None);
    assert_eq!(
        service.slot_table.slot_identity(slot_ref),
        Err(SlotTableError::StaleReference)
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    assert_eq!(
        service.allocator.unregister_segment(segment_ref),
        Err(AllocatorError::SegmentBusy)
    );
    let mut failed = std::mem::take(&mut *service.failed_global_releases.lock().unwrap());
    assert_eq!(failed.reservations.len(), 1);
    assert_eq!(failed.capacity_bytes, SLOT_CAPACITY);
    let reservation = failed.reservations.pop().unwrap();
    assert_eq!(
        reservation.serial().get(),
        slot_ref.allocation_serial().get()
    );
    service.allocator.release_reservation(reservation).unwrap();
    assert_eq!(allocated_slots(&service, segment_ref), 0);
}

#[test]
fn missing_clear_is_returned_to_the_requester() {
    let (service, _, reader, _) = service();
    let missing = object(b"clear-missing");
    assert_eq!(
        service.handle_clear(context(reader, 50), ClearRequest::new(missing)),
        vec![answer_clear(
            reader,
            50,
            ClearResponse::Rejected {
                error: ClearRpcError::MissingKey,
            },
        )]
    );
}

#[test]
fn clear_cancels_a_writing_global_put_and_late_commit_releases_it() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"clear-writing");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 40),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    assert_eq!(
        service.handle_clear(context(reader, 40), ClearRequest::new(object_id.clone()),),
        vec![answer_clear(reader, 40, ClearResponse::Completed)]
    );
    assert_eq!(
        service.handle_commit(
            context(writer, 40),
            CommitRequest::new_put(object_id, buffer.slot_ref(), RequestSeq::new(40)),
        ),
        CommitResponse::Cancelled
    );
    assert_eq!(
        service
            .allocator
            .capacity_snapshot(segment_ref)
            .unwrap()
            .allocated_slots(),
        0
    );
}

// SizeQuery answers only for visible objects, and reports the stored value
// length rather than the rounded slot capacity.
#[test]
fn size_query_reports_value_length_only_while_visible() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"size-visible");
    let missing = SizeQueryResponse::Rejected {
        error: SizeQueryRpcError::MissingKey,
    };
    let query = |peer: PeerId, request: u64| {
        service.handle_size_query(
            context(peer, request),
            SizeQueryRequest::new(object_id.clone()),
        )
    };

    assert_eq!(query(reader, 1), missing);

    // A WRITING occupancy is not visible, so it must not be sized.
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 1),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    assert_eq!(query(reader, 2), missing);

    assert_eq!(
        service.handle_commit(
            context(writer, 1),
            CommitRequest::new_put(object_id.clone(), buffer.slot_ref(), RequestSeq::new(1)),
        ),
        CommitResponse::Committed { publish: None }
    );
    assert_ne!(VALUE_LENGTH, SLOT_CAPACITY);
    assert_eq!(
        query(reader, 3),
        SizeQueryResponse::Size {
            value_length: VALUE_LENGTH,
        }
    );

    service
        .slot_table
        .clear(
            &object_id,
            FenceOwner::new(reader, RpcSessionId::new(1), RequestSeq::new(99)),
            |_| {},
        )
        .expect("clear visible object");
    assert_eq!(query(reader, 4), missing);
}

// SizeQuery must not take a reader reference: a later clear is immediately
// releasable, unlike after a GET acquisition which holds the slot.
#[test]
fn size_query_does_not_hold_a_reader_reference() {
    let (service, writer, reader, _) = service();

    let queried = object(b"size-no-ref");
    put_global(&service, writer, 1, &queried);
    for request in 1..=2 {
        assert_eq!(
            service.handle_size_query(
                context(reader, request),
                SizeQueryRequest::new(queried.clone()),
            ),
            SizeQueryResponse::Size {
                value_length: VALUE_LENGTH,
            }
        );
    }
    assert!(matches!(
        service.slot_table.clear(
            &queried,
            FenceOwner::new(reader, RpcSessionId::new(1), RequestSeq::new(99)),
            |_| {}
        ),
        Ok(crate::slot_table::ClearOutcome::BindingInvalidated {
            release_ready: true,
            ..
        })
    ));

    // Control: an acquired GET does hold the slot, so the probe above is
    // capable of detecting a leaked reference.
    let acquired = object(b"size-control");
    put_global(&service, writer, 2, &acquired);
    assert!(matches!(
        service.handle_start_get(
            context(reader, 3),
            StartGetRequest::new(acquired.clone(), AcquireSeqNum::new(1), SLOT_CAPACITY),
        ),
        StartGetResponse::Acquired { .. }
    ));
    assert!(matches!(
        service.slot_table.clear(
            &acquired,
            FenceOwner::new(reader, RpcSessionId::new(1), RequestSeq::new(100)),
            |_| {}
        ),
        Ok(crate::slot_table::ClearOutcome::BindingInvalidated {
            release_ready: false,
            ..
        })
    ));
}

// The stable metadata query returns the registered metadata and epoch, also
// while the segment drains, and rejects segments the peer never registered.
#[test]
fn stable_metadata_query_returns_registered_metadata() {
    let (service, writer, reader, global_segment) = service();
    service
        .catalog
        .begin_segment_draining(writer, global_segment.segment_id())
        .unwrap();
    let query = |segment_ref| {
        service.handle_stable_metadata_query(
            context(reader, 1),
            StableMetadataQueryRequest::new(segment_ref),
        )
    };
    assert_eq!(
        query(global_segment),
        StableMetadataQueryResponse::Metadata(StableSegmentMetadata::new(
            PoolEpoch::INITIAL,
            remote_descriptor(GLOBAL_SEGMENT_ID),
            vec![GLOBAL_SEGMENT_ID as u8],
            vec![1, 2, 3],
        ))
    );
    assert_eq!(
        query(SegmentRef::new(reader, global_segment.segment_id())),
        StableMetadataQueryResponse::Rejected {
            error: StableMetadataQueryRpcError::UnknownSegment,
        }
    );
}

// Only an absent or non-visible key is a client-visible miss; any other slot
// table failure is reported as Internal.
#[test]
fn size_query_error_mapping_separates_miss_from_internal() {
    type Service = ManagerService<METADATA_CAPACITY>;
    assert_eq!(
        Service::size_query_error(SlotTableError::NotReadable),
        SizeQueryRpcError::MissingKey
    );
    assert_eq!(
        Service::size_query_error(SlotTableError::StaleReference),
        SizeQueryRpcError::Internal
    );
    assert_eq!(
        Service::size_query_error(SlotTableError::SlotUnavailable),
        SizeQueryRpcError::Internal
    );
}

#[test]
fn abort_global_put_uses_original_mutation_and_releases_allocator_capacity() {
    let (service, writer, _, segment_ref) = service();
    let object_id = object(b"abort-put");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 200),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 201),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: buffer.slot_ref(),
                mutation_request_seq: RequestSeq::new(200),
            },
        ),
        AbortPutResponse::Aborted
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 0);
    assert_eq!(
        service.release_writer_slot(buffer.slot_ref()),
        Err(ManagerError::SlotTable(SlotTableError::StaleReference))
    );
    assert!(matches!(
        service.handle_start_put(
            context(writer, 202),
            StartPutRequest::new(object_id, VALUE_LENGTH, None),
        ),
        StartPutResponse::Put {
            placement: Placement::Global { .. }
        }
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 1);
}

#[test]
fn failed_remote_write_is_quarantined_before_abort_without_stopping_other_work() {
    let (service, destination, writer, segment_ref) = service();
    let object_id = object(b"failed-remote-write");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 300),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    let failed = buffer.slot_ref();
    assert_eq!(failed.slot_id().peer_id(), destination);
    let report = WriteFailed::new(failed, WriteFailureReason::CompletionLost);
    service
        .handle_write_failed(context(writer, 301), report.clone())
        .unwrap();
    service
        .handle_write_failed(context(writer, 302), report)
        .unwrap();
    assert!(matches!(
        service.handle_commit(
            context(writer, 303),
            CommitRequest::new_put(object_id.clone(), failed, RequestSeq::new(300)),
        ),
        CommitResponse::Rejected { .. }
    ));
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 304),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: failed,
                mutation_request_seq: RequestSeq::new(300),
            },
        ),
        AbortPutResponse::Aborted
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 1);

    // Cancellation frees the mutation, but only the other physical slot is usable.
    let replacement = put_global(&service, writer, 305, &object_id);
    assert_ne!(replacement.slot_id(), failed.slot_id());
    assert_eq!(allocated_slots(&service, segment_ref), SLOT_COUNT);
    assert_eq!(
        service.handle_clear(context(writer, 306), ClearRequest::new(object_id)),
        vec![answer_clear(writer, 306, ClearResponse::Completed)]
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
}

#[test]
fn failed_global_update_preserves_base_and_quarantines_only_the_hidden_writer() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"failed-update");
    let old = put_global(&service, writer, 310, &object_id);
    let (buffer, base) = start_update(&service, writer, 311, &object_id);
    assert_eq!(base, old);
    service
        .handle_write_failed(
            context(writer, 312),
            WriteFailed::new(buffer.slot_ref(), WriteFailureReason::BackendFailure),
        )
        .unwrap();
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 313),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: buffer.slot_ref(),
                mutation_request_seq: RequestSeq::new(311),
            },
        ),
        AbortPutResponse::Aborted
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 2);
    let acquire_seq = AcquireSeqNum::new(310);
    let original = service
        .slot_table
        .acquire(&object_id, reader, acquire_seq, u64::MAX)
        .unwrap();
    assert_eq!(original.slot_ref(), old);
    assert!(
        service
            .handle_completion(CompletionNotif::new(vec![CompletionRecord::new(
                reader,
                acquire_seq,
            )]))
            .is_empty()
    );
    assert_eq!(
        service.handle_clear(context(writer, 314), ClearRequest::new(object_id.clone())),
        vec![answer_clear(writer, 314, ClearResponse::Completed)]
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    let replacement = put_global(&service, writer, 315, &object_id);
    let replacement_buffer = service
        .slot_table
        .acquire(&object_id, reader, AcquireSeqNum::new(311), u64::MAX)
        .unwrap();
    assert_eq!(replacement_buffer.slot_ref(), replacement);
    assert_eq!(replacement_buffer.offset(), original.offset());
    assert_ne!(replacement_buffer.offset(), buffer.offset());
    assert!(replacement.allocation_serial() > old.allocation_serial());
}

#[test]
fn failed_clear_cancelled_writer_stays_quarantined_after_late_abort_or_commit() {
    for late_commit in [false, true] {
        let (service, writer, reader, segment_ref) = service();
        let object_id = object(b"failed-cancelled-write");
        let StartPutResponse::Put {
            placement: Placement::Global { buffer },
        } = service.handle_start_put(
            context(writer, 320),
            StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
        )
        else {
            panic!("Global placement must succeed");
        };
        assert_eq!(
            service.handle_clear(context(reader, 321), ClearRequest::new(object_id.clone())),
            vec![answer_clear(reader, 321, ClearResponse::Completed)]
        );
        service
            .handle_write_failed(
                context(writer, 322),
                WriteFailed::new(buffer.slot_ref(), WriteFailureReason::RemoteDisconnected),
            )
            .unwrap();
        if late_commit {
            assert_eq!(
                service.handle_commit(
                    context(writer, 323),
                    CommitRequest::new_put(
                        object_id.clone(),
                        buffer.slot_ref(),
                        RequestSeq::new(320),
                    ),
                ),
                CommitResponse::Cancelled
            );
        } else {
            assert!(matches!(
                service.handle_abort_put(
                    context(writer, 323),
                    AbortPutRequest::Allocated {
                        object_id: object_id.clone(),
                        slot_ref: buffer.slot_ref(),
                        mutation_request_seq: RequestSeq::new(320),
                    },
                ),
                AbortPutResponse::Aborted
            ));
        }
        assert_eq!(allocated_slots(&service, segment_ref), 1);
        let replacement = put_global(&service, writer, 324, &object_id);
        assert_ne!(replacement.slot_id(), buffer.slot_ref().slot_id());
        assert_eq!(allocated_slots(&service, segment_ref), 2);
    }
}

#[test]
fn rejected_write_failures_leave_the_current_writer_committable_and_releasable() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"failed-write-identity");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 330),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    let slot_ref = buffer.slot_ref();
    let stale_epoch = SlotRef::new(
        slot_ref.segment_ref(),
        PoolEpoch::new(slot_ref.pool_epoch().get() + 1),
        slot_ref.allocation_serial(),
    );
    let stale_generation = SlotRef::new(
        slot_ref.segment_ref(),
        slot_ref.pool_epoch(),
        AllocationSerial::new(slot_ref.allocation_serial().get() + 1),
    );
    for (reporter, reference) in [
        (context(reader, 331), slot_ref),
        (
            RequestContext::new(writer, RpcSessionId::new(2), RequestSeq::new(332)),
            slot_ref,
        ),
        (context(writer, 333), stale_epoch),
        (context(writer, 334), stale_generation),
    ] {
        assert!(
            service
                .handle_write_failed(
                    reporter,
                    WriteFailed::new(reference, WriteFailureReason::CompletionLost),
                )
                .is_err()
        );
    }
    assert_eq!(
        service.handle_commit(
            context(writer, 335),
            CommitRequest::new_put(object_id.clone(), slot_ref, RequestSeq::new(330)),
        ),
        CommitResponse::Committed { publish: None }
    );
    assert_eq!(
        service.handle_clear(context(writer, 336), ClearRequest::new(object_id)),
        vec![answer_clear(writer, 336, ClearResponse::Completed)]
    );
    assert_eq!(allocated_slots(&service, segment_ref), 0);
}

#[test]
fn abort_global_update_releases_only_hidden_writer_and_preserves_readable_base() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"abort-update");
    let old = put_global(&service, writer, 210, &object_id);
    let (buffer, base) = start_update(&service, writer, 211, &object_id);
    assert_eq!(base, old);
    assert_eq!(allocated_slots(&service, segment_ref), 2);
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 212),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: buffer.slot_ref(),
                mutation_request_seq: RequestSeq::new(211),
            },
        ),
        AbortPutResponse::Aborted
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    assert_eq!(
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(210), u64::MAX)
            .unwrap()
            .slot_ref(),
        old
    );
    let (_, next_base) = start_update(&service, writer, 213, &object_id);
    assert_eq!(
        next_base, old,
        "the aborted mutation must not retain its reservation"
    );
    assert_eq!(allocated_slots(&service, segment_ref), 2);
}

#[test]
fn abort_rejects_inexact_identity_without_disturbing_the_pending_writer() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"abort-identity");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 220),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    let slot_ref = buffer.slot_ref();
    let stale = SlotRef::new(
        slot_ref.segment_ref(),
        slot_ref.pool_epoch(),
        AllocationSerial::new(slot_ref.allocation_serial().get() + 1),
    );
    let cases = [
        (context(reader, 221), object_id.clone(), Some(slot_ref), 220),
        (
            RequestContext::new(writer, RpcSessionId::new(2), RequestSeq::new(222)),
            object_id.clone(),
            Some(slot_ref),
            220,
        ),
        (context(writer, 223), object_id.clone(), Some(slot_ref), 219),
        (context(writer, 224), object_id.clone(), Some(stale), 220),
        (context(writer, 225), object_id.clone(), None, 220),
        (
            context(writer, 226),
            object(b"another-abort-key"),
            Some(slot_ref),
            220,
        ),
    ];
    for (request_context, key, placement, mutation) in cases {
        let request = match placement {
            Some(slot_ref) => AbortPutRequest::Allocated {
                object_id: key,
                slot_ref,
                mutation_request_seq: RequestSeq::new(mutation),
            },
            None => AbortPutRequest::Reserved {
                object_id: key,
                mutation_request_seq: RequestSeq::new(mutation),
            },
        };
        assert!(matches!(
            service.handle_abort_put(request_context, request),
            AbortPutResponse::Rejected {
                error: AbortPutError::NotFound
            }
        ));
        assert_eq!(allocated_slots(&service, segment_ref), 1);
    }
    assert_eq!(
        service.handle_commit(
            context(writer, 227),
            CommitRequest::new_put(object_id, slot_ref, RequestSeq::new(220)),
        ),
        CommitResponse::Committed { publish: None }
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
}

#[test]
fn abort_slotless_put_and_upsert_remove_only_the_pending_reservation() {
    for (upsert, visible_base) in [(false, false), (true, false), (true, true)] {
        let (service, writer, reader, segment_ref) = service();
        let object_id = object(b"abort-slotless");
        let old = visible_base.then(|| put_global(&service, writer, 230, &object_id));
        if upsert {
            service
                .slot_table
                .begin_upsert(
                    object_id.clone(),
                    mutation_id(writer, 231),
                    VALUE_LENGTH,
                    |_| panic!("Global base must not require a Local read fence"),
                )
                .unwrap();
        } else {
            service
                .slot_table
                .begin_put(
                    object_id.clone(),
                    mutation_id(writer, 231),
                    segment_ref,
                    VALUE_LENGTH,
                )
                .unwrap();
        }
        assert!(matches!(
            service.handle_abort_put(
                context(writer, 232),
                AbortPutRequest::Reserved {
                    object_id: object_id.clone(),
                    mutation_request_seq: RequestSeq::new(231)
                },
            ),
            AbortPutResponse::Aborted
        ));
        assert_eq!(
            allocated_slots(&service, segment_ref),
            u64::from(visible_base)
        );
        if let Some(old) = old {
            assert_eq!(
                service
                    .slot_table
                    .acquire(&object_id, reader, AcquireSeqNum::new(230), u64::MAX)
                    .unwrap()
                    .slot_ref(),
                old
            );
        }
        let retry = if visible_base {
            StartPutRequest::new_upsert(object_id, VALUE_LENGTH, None)
        } else {
            StartPutRequest::new(object_id, VALUE_LENGTH, None)
        };
        assert!(matches!(
            service.handle_start_put(context(writer, 233), retry),
            StartPutResponse::Put {
                placement: Placement::Global { .. }
            } | StartPutResponse::Update {
                placement: Placement::Global { .. },
                ..
            }
        ));
        assert_eq!(
            allocated_slots(&service, segment_ref),
            u64::from(visible_base) + 1
        );
    }
}

#[test]
fn late_abort_after_clear_releases_cancelled_global_writer_once() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"abort-after-clear");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 240),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    assert_eq!(
        service.handle_clear(context(reader, 240), ClearRequest::new(object_id.clone())),
        vec![answer_clear(reader, 240, ClearResponse::Completed)]
    );
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    let request = AbortPutRequest::Allocated {
        object_id: object_id.clone(),
        slot_ref: buffer.slot_ref(),
        mutation_request_seq: RequestSeq::new(240),
    };
    assert!(matches!(
        service.handle_abort_put(context(writer, 241), request.clone()),
        AbortPutResponse::Aborted
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 0);
    let replacement = put_global(&service, writer, 242, &object_id);
    assert_ne!(replacement, buffer.slot_ref());
    assert!(matches!(
        service.handle_abort_put(context(writer, 243), request),
        AbortPutResponse::Rejected {
            error: AbortPutError::NotFound
        }
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    assert_eq!(
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(241), u64::MAX)
            .unwrap()
            .slot_ref(),
        replacement
    );
}

#[test]
fn abort_after_commit_does_not_release_a_published_global_value() {
    let (service, writer, reader, segment_ref) = service();
    let object_id = object(b"abort-after-commit");
    let committed = put_global(&service, writer, 250, &object_id);
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 251),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: committed,
                mutation_request_seq: RequestSeq::new(250)
            },
        ),
        AbortPutResponse::Rejected {
            error: AbortPutError::NotFound
        }
    ));
    assert_eq!(allocated_slots(&service, segment_ref), 1);
    assert_eq!(
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(250), u64::MAX)
            .unwrap()
            .slot_ref(),
        committed
    );
}

#[test]
fn abort_reports_internal_error_when_allocator_cleanup_fails() {
    let (service, writer, _, _) = service_with_global_arena(fail_first_global_release());
    let object_id = object(b"abort-release-failure");
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(writer, 260),
        StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("Global placement must succeed");
    };
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 261),
            AbortPutRequest::Allocated {
                object_id,
                slot_ref: buffer.slot_ref(),
                mutation_request_seq: RequestSeq::new(260)
            },
        ),
        AbortPutResponse::Rejected {
            error: AbortPutError::Internal
        }
    ));
}

fn writer_local_segment(writer: PeerId) -> SegmentRef {
    SegmentRef::new(
        writer,
        SegmentId::try_new(WRITER_LOCAL_SEGMENT_ID, AllocationAuthority::NsClient).unwrap(),
    )
}

/// Returns the range at `index` in the writer's Local segment with `serial`.
fn local_slot_at(writer: PeerId, index: u64, serial: AllocationSerial) -> ResolvedSlot {
    ResolvedSlot::new(
        SlotRef::new(writer_local_segment(writer), PoolEpoch::INITIAL, serial),
        index * SLOT_CAPACITY,
        SLOT_CAPACITY,
    )
}

/// Returns the initial allocation at `index` in the writer's Local segment.
fn local_slot(writer: PeerId, index: u64) -> ResolvedSlot {
    local_slot_at(writer, index, AllocationSerial::new(index + 1))
}

/// Admits a Put into a slot the writer allocated in its own Local segment.
fn begin_local_put(
    service: &ManagerService<METADATA_CAPACITY>,
    writer: PeerId,
    request: u64,
    object_id: &ObjectId,
    slot: ResolvedSlot,
) -> SlotRef {
    service
        .slot_table
        .begin_put_with_slot(
            object_id.clone(),
            mutation_id(writer, request),
            slot,
            VALUE_LENGTH,
        )
        .unwrap()
}

/// Asserts that the Manager freed its bookkeeping of a Local slot, by
/// admitting the owner's reuse of it with a fresh serial.
fn assert_local_slot_reusable(
    service: &ManagerService<METADATA_CAPACITY>,
    writer: PeerId,
    index: u64,
    request: u64,
) {
    let next = AllocationSerial::new((1 << 32) + request);
    begin_local_put(
        service,
        writer,
        request,
        &object(format!("local-reuse-{index}").as_bytes()),
        local_slot_at(writer, index, next),
    );
}

#[test]
fn local_put_commit_returns_its_publish() {
    let (service, writer, _, global_segment) = service();
    let object_id = object(b"local-put-commit");
    let slot_ref = begin_local_put(&service, writer, 270, &object_id, local_slot(writer, 0));
    assert_eq!(
        service.handle_commit(
            context(writer, 271),
            CommitRequest::new_put(object_id.clone(), slot_ref, RequestSeq::new(270)),
        ),
        CommitResponse::Committed {
            publish: Some(LocalPublish::new(object_id, slot_ref, VALUE_LENGTH))
        }
    );
    assert_eq!(allocated_slots(&service, global_segment), 0);
}

#[test]
fn update_into_a_local_slot_publishes_or_frees_it() {
    for wrong_base in [false, true] {
        let (service, writer, reader, global_segment) = service();
        let object_id = object(b"local-update-commit");
        let old = put_global(&service, writer, 280, &object_id);
        let mutation = mutation_id(writer, 281);
        service
            .slot_table
            .begin_upsert(object_id.clone(), mutation, VALUE_LENGTH, |_| {
                panic!("a Global base needs no read fence")
            })
            .unwrap();
        let new = service
            .slot_table
            .install_local_writing_slot(&object_id, mutation, local_slot(writer, 0))
            .unwrap();
        let base = if wrong_base { new } else { old };
        let response = service.handle_commit(
            context(writer, 282),
            CommitRequest::new_upsert(object_id.clone(), new, RequestSeq::new(281), Some(base)),
        );
        let visible = service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(280), u64::MAX)
            .unwrap()
            .slot_ref();
        if wrong_base {
            assert_eq!(
                response,
                CommitResponse::Rejected {
                    error: CommitError::BaseVersionMismatch
                }
            );
            assert_eq!(visible, old);
            assert_eq!(allocated_slots(&service, global_segment), 1);
            assert_local_slot_reusable(&service, writer, 0, 283);
        } else {
            assert_eq!(
                response,
                CommitResponse::Committed {
                    publish: Some(LocalPublish::new(object_id, new, VALUE_LENGTH))
                }
            );
            assert_eq!(visible, new);
            assert_eq!(
                allocated_slots(&service, global_segment),
                0,
                "the replaced Global value had no readers"
            );
        }
    }
}

#[test]
fn cancelled_local_writes_free_bookkeeping_without_authorizing_release() {
    let (service, writer, reader, global_segment) = service();
    let aborted = object(b"local-abort");
    let slot_ref = begin_local_put(&service, writer, 290, &aborted, local_slot(writer, 0));
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 291),
            AbortPutRequest::Allocated {
                object_id: aborted,
                slot_ref,
                mutation_request_seq: RequestSeq::new(290),
            },
        ),
        AbortPutResponse::Aborted
    ));
    assert_eq!(
        service.release_writer_slot(slot_ref),
        Err(ManagerError::SlotTable(SlotTableError::StaleReference))
    );

    let cleared = object(b"local-clear-then-commit");
    let slot_ref = begin_local_put(&service, writer, 292, &cleared, local_slot(writer, 1));
    assert_eq!(
        service.handle_clear(context(reader, 293), ClearRequest::new(cleared.clone())),
        vec![answer_clear(reader, 293, ClearResponse::Completed)]
    );
    assert_eq!(
        service.handle_commit(
            context(writer, 294),
            CommitRequest::new_put(cleared, slot_ref, RequestSeq::new(292)),
        ),
        CommitResponse::Cancelled
    );

    assert_eq!(allocated_slots(&service, global_segment), 0);
    assert_local_slot_reusable(&service, writer, 0, 295);
    assert_local_slot_reusable(&service, writer, 1, 296);
}

#[test]
fn abort_of_a_slotless_local_reservation_removes_only_the_reservation() {
    let (service, writer, _, global_segment) = service();
    let object_id = object(b"abort-local-pending");
    service
        .slot_table
        .begin_put(
            object_id.clone(),
            mutation_id(writer, 297),
            writer_local_segment(writer),
            VALUE_LENGTH,
        )
        .unwrap();
    assert!(matches!(
        service.handle_abort_put(
            context(writer, 298),
            AbortPutRequest::Reserved {
                object_id: object_id.clone(),
                mutation_request_seq: RequestSeq::new(297)
            },
        ),
        AbortPutResponse::Aborted
    ));
    assert_eq!(allocated_slots(&service, global_segment), 0);
    assert!(matches!(
        service.handle_start_put(
            context(writer, 299),
            StartPutRequest::new(object_id, VALUE_LENGTH, None)
        ),
        StartPutResponse::Put {
            placement: Placement::Global { .. }
        }
    ));
}

#[test]
fn drained_local_slot_authorizes_its_owner_to_release_it_once() {
    let (service, writer, _, _) = service();
    let object_id = object(b"local-drained");
    let slot_ref = begin_local_put(&service, writer, 300, &object_id, local_slot(writer, 0));
    assert!(matches!(
        service.handle_commit(
            context(writer, 301),
            CommitRequest::new_put(object_id.clone(), slot_ref, RequestSeq::new(300)),
        ),
        CommitResponse::Committed { publish: Some(_) }
    ));
    // The owner's own Clear fences the binding with a fence that removes its
    // entry, so no ResolveReadFence follows.
    let clear_ctx = context(writer, 310);
    let owner: FenceOwner = clear_ctx.into();
    assert_eq!(
        service.handle_clear(clear_ctx, ClearRequest::new(object_id.clone())),
        vec![ManagerOutbound::InstallReadFence(InstallReadFence::new(
            owner,
            object_id.clone(),
            slot_ref,
            ReadFenceKind::Remove,
        ))]
    );

    // The owner's ack removes the binding, answers the Clear, and, with no
    // readers left, authorizes the owner to release the slot.
    let mut actions = Vec::new();
    ClientMessageHandler::handle_read_fence_installed(
        &service,
        writer,
        ReadFenceInstalled::new(owner, object_id.clone(), slot_ref),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![
            ManagerOutbound::ClearResponse {
                context: clear_ctx,
                response: ClearResponse::Completed,
            },
            ManagerOutbound::AuthorizeLocalRelease(ReleaseAuthorization::new(slot_ref)),
        ]
    );
    actions.clear();
    service.release_drained_slot(slot_ref, &mut |a| actions.push(a));
    assert!(actions.is_empty());
    assert_eq!(
        service.handle_size_query(context(writer, 311), SizeQueryRequest::new(object_id)),
        SizeQueryResponse::Rejected {
            error: SizeQueryRpcError::MissingKey
        }
    );
    assert_local_slot_reusable(&service, writer, 0, 302);
}

#[test]
fn clear_takeover_of_installed_update_fence_answers_requester_on_read_fence_resolved() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"local-takeover-resolved");
    let slot_ref = begin_local_put(&service, writer, 350, &object_id, local_slot(writer, 0));
    assert!(matches!(
        service.handle_commit(
            context(writer, 351),
            CommitRequest::new_put(object_id.clone(), slot_ref, RequestSeq::new(350)),
        ),
        CommitResponse::Committed { .. }
    ));

    // Start an Update on the Local binding and acknowledge its read fence.
    let update_ctx = context(reader, 352);
    let update_mutation = MutationId::new(
        update_ctx.peer_id(),
        update_ctx.session_id(),
        update_ctx.request_seq(),
    );
    let update_owner: FenceOwner = update_ctx.into();
    let mut install_fence = None;
    service
        .slot_table
        .begin_upsert(object_id.clone(), update_mutation, VALUE_LENGTH, |f| {
            install_fence = Some(f);
        })
        .unwrap();
    let fence = install_fence.expect("Local Update requires a read fence");
    assert_eq!(fence.fence_owner(), update_owner);
    let mut ack_actions = Vec::new();
    ClientMessageHandler::handle_read_fence_installed(
        &service,
        writer,
        ReadFenceInstalled::new(update_owner, object_id.clone(), slot_ref),
        &mut |a| ack_actions.push(a),
    );
    assert!(ack_actions.is_empty());

    // Clear takes over the installed Update fence: emits ResolveReadFence under
    // `update_owner` + AuthorizeLocalRelease, and withholds ClearResponse::Completed
    // until ReadFenceResolved arrives.
    let clear_ctx = context(reader, 353);
    let clear_actions = service.handle_clear(clear_ctx, ClearRequest::new(object_id.clone()));
    assert_eq!(
        clear_actions,
        vec![
            ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                update_owner,
                object_id.clone(),
                slot_ref,
                FenceResolution::RemoveOld,
            )),
            ManagerOutbound::AuthorizeLocalRelease(ReleaseAuthorization::new(slot_ref)),
        ]
    );

    // ReadFenceResolved from the owner peer answers the parked Clear requester once.
    let mut resolved_actions = Vec::new();
    ClientMessageHandler::handle_read_fence_resolved(
        &service,
        writer,
        ReadFenceResolved::new(update_owner, object_id),
        &mut |a| resolved_actions.push(a),
    );
    assert_eq!(
        resolved_actions,
        vec![ManagerOutbound::ClearResponse {
            context: clear_ctx,
            response: ClearResponse::Completed,
        }]
    );
}

#[test]
fn clear_takeover_of_installing_update_fence_resolves_and_answers_requester() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"clear-takeover-installing-update");
    let slot_ref = begin_local_put(&service, writer, 354, &object_id, local_slot(writer, 0));
    assert!(matches!(
        service.handle_commit(
            context(writer, 355),
            CommitRequest::new_put(object_id.clone(), slot_ref, RequestSeq::new(354)),
        ),
        CommitResponse::Committed { publish: Some(_) }
    ));

    // Start an Update whose Hold fence stays Installing.
    let update_ctx = context(writer, 356);
    let update_owner: FenceOwner = update_ctx.into();
    let mut actions = Vec::new();
    let StartPutResponse::Update { .. } = ClientMessageHandler::handle_start_put(
        &service,
        update_ctx,
        StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
        &mut |a| actions.push(a),
    ) else {
        panic!("expected Update");
    };
    assert_eq!(
        actions,
        vec![ManagerOutbound::InstallReadFence(InstallReadFence::new(
            update_owner,
            object_id.clone(),
            slot_ref,
            ReadFenceKind::Hold,
        ))]
    );

    // Clear takes over the Installing Update fence without sending a second InstallReadFence.
    let clear_ctx = context(reader, 357);
    assert!(
        service
            .handle_clear(clear_ctx, ClearRequest::new(object_id.clone()))
            .is_empty()
    );

    // When the owner acknowledges the Update's Hold fence, Clear removes the
    // binding, emits ResolveReadFence(RemoveOld) + AuthorizeLocalRelease, and
    // answers ClearResponse::Completed on ReadFenceResolved.
    actions.clear();
    ClientMessageHandler::handle_read_fence_installed(
        &service,
        writer,
        ReadFenceInstalled::new(update_owner, object_id.clone(), slot_ref),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![
            ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                update_owner,
                object_id.clone(),
                slot_ref,
                FenceResolution::RemoveOld,
            )),
            ManagerOutbound::AuthorizeLocalRelease(ReleaseAuthorization::new(slot_ref)),
        ]
    );

    actions.clear();
    ClientMessageHandler::handle_read_fence_resolved(
        &service,
        writer,
        ReadFenceResolved::new(update_owner, object_id),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::ClearResponse {
            context: clear_ctx,
            response: ClearResponse::Completed,
        }]
    );
}

#[test]
fn local_upsert_service_emits_fences_for_abort_commit_and_clear_failure() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"local-upsert-service-flow");
    let old_slot = begin_local_put(&service, writer, 360, &object_id, local_slot(writer, 0));
    assert!(matches!(
        service.handle_commit(
            context(writer, 361),
            CommitRequest::new_put(object_id.clone(), old_slot, RequestSeq::new(360)),
        ),
        CommitResponse::Committed { publish: Some(_) }
    ));

    // 1. StartPut Upsert on a Local binding emits InstallReadFence; AbortPut after
    //    ReadFenceInstalled emits ResolveReadFence(RestoreOld).
    let mut actions = Vec::new();
    let abort_ctx = context(reader, 362);
    let StartPutResponse::Update {
        placement: Placement::Global { buffer },
        base_version,
    } = ClientMessageHandler::handle_start_put(
        &service,
        abort_ctx,
        StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
        &mut |a| actions.push(a),
    )
    else {
        panic!("Upsert on a Local binding must resolve to Update");
    };
    assert_eq!(base_version, old_slot);
    let abort_owner: FenceOwner = abort_ctx.into();
    assert_eq!(
        actions,
        vec![ManagerOutbound::InstallReadFence(InstallReadFence::new(
            abort_owner,
            object_id.clone(),
            old_slot,
            ReadFenceKind::Hold,
        ))]
    );
    actions.clear();
    ClientMessageHandler::handle_read_fence_installed(
        &service,
        writer,
        ReadFenceInstalled::new(abort_owner, object_id.clone(), old_slot),
        &mut |a| actions.push(a),
    );
    assert!(actions.is_empty());
    assert!(matches!(
        ClientMessageHandler::handle_abort_put(
            &service,
            context(reader, 363),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: buffer.slot_ref(),
                mutation_request_seq: RequestSeq::new(362),
            },
            &mut |a| actions.push(a),
        ),
        AbortPutResponse::Aborted
    ));
    assert_eq!(
        actions,
        vec![ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
            abort_owner,
            object_id.clone(),
            old_slot,
            FenceResolution::RestoreOld,
        ))]
    );

    // 2. Same-owner Local->Local Update commit emits CommitResponse(LocalPublish),
    //    ResolveReadFence(ReplaceWith(new_slot)), and AuthorizeLocalRelease(old_slot).
    actions.clear();
    let update_ctx = context(writer, 364);
    let second = proposal(writer, 1);
    let new_slot = second.buffer().slot_ref();
    assert_eq!(
        ClientMessageHandler::handle_start_put(
            &service,
            update_ctx,
            upsert_with_proposal(&object_id, second),
            &mut |a| actions.push(a),
        ),
        StartPutResponse::Update {
            placement: Placement::LocalAccepted {
                buffer: second.buffer(),
            },
            base_version: old_slot,
        }
    );
    let update_owner: FenceOwner = update_ctx.into();
    assert_eq!(
        actions,
        vec![ManagerOutbound::InstallReadFence(InstallReadFence::new(
            update_owner,
            object_id.clone(),
            old_slot,
            ReadFenceKind::Hold,
        ))]
    );
    actions.clear();
    ClientMessageHandler::handle_read_fence_installed(
        &service,
        writer,
        ReadFenceInstalled::new(update_owner, object_id.clone(), old_slot),
        &mut |a| actions.push(a),
    );
    assert!(actions.is_empty());

    let commit_ctx = context(writer, 365);
    ClientMessageHandler::handle_commit(
        &service,
        commit_ctx,
        CommitRequest::new_upsert(
            object_id.clone(),
            new_slot,
            RequestSeq::new(364),
            Some(old_slot),
        ),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![
            ManagerOutbound::CommitResponse {
                context: commit_ctx,
                response: CommitResponse::Committed {
                    publish: Some(LocalPublish::new(object_id.clone(), new_slot, VALUE_LENGTH)),
                },
            },
            ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                update_owner,
                object_id.clone(),
                old_slot,
                FenceResolution::ReplaceWith(new_slot),
            )),
            ManagerOutbound::AuthorizeLocalRelease(ReleaseAuthorization::new(old_slot)),
        ]
    );

    // 3. Aborted Local Update whose in-flight InstallReadFence later fails is a
    //    clean no-op (does not hit live-Update failure), and Clear fence failure
    //    clears ClearHandler::fencing under the shard lock so a subsequent Clear
    //    on the same SlotRef succeeds cleanly.
    actions.clear();
    let aborted_ctx = context(reader, 366);
    let StartPutResponse::Update {
        placement: Placement::Global {
            buffer: aborted_buf,
        },
        ..
    } = ClientMessageHandler::handle_start_put(
        &service,
        aborted_ctx,
        StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
        &mut |a| actions.push(a),
    )
    else {
        panic!("Upsert on a Local binding must resolve to Update");
    };
    let aborted_fence = InstallReadFence::new(
        aborted_ctx.into(),
        object_id.clone(),
        new_slot,
        ReadFenceKind::Hold,
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::InstallReadFence(aborted_fence.clone())]
    );
    actions.clear();
    assert!(matches!(
        ClientMessageHandler::handle_abort_put(
            &service,
            context(reader, 367),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: aborted_buf.slot_ref(),
                mutation_request_seq: RequestSeq::new(366),
            },
            &mut |a| actions.push(a),
        ),
        AbortPutResponse::Aborted
    ));
    assert!(actions.is_empty());
    ClientMessageHandler::handle_read_fence_install_failed(
        &service,
        writer,
        &aborted_fence,
        ClearRpcError::Internal,
        &mut |a| actions.push(a),
    );
    assert!(actions.is_empty());

    let clear_ctx = context(reader, 368);
    let clear_owner: FenceOwner = clear_ctx.into();
    let expected_fence = InstallReadFence::new(
        clear_owner,
        object_id.clone(),
        new_slot,
        ReadFenceKind::Remove,
    );
    assert_eq!(
        service.handle_clear(clear_ctx, ClearRequest::new(object_id.clone())),
        vec![ManagerOutbound::InstallReadFence(expected_fence.clone())]
    );
    actions.clear();
    ClientMessageHandler::handle_read_fence_install_failed(
        &service,
        writer,
        &expected_fence,
        ClearRpcError::Internal,
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::ClearResponse {
            context: clear_ctx,
            response: ClearResponse::Rejected {
                error: ClearRpcError::Internal,
            },
        }]
    );

    // A second Clear on the same SlotRef succeeds without hitting a stale
    // ClearHandler::fencing entry.
    let clear_ctx_2 = context(reader, 369);
    let clear_owner_2: FenceOwner = clear_ctx_2.into();
    assert_eq!(
        service.handle_clear(clear_ctx_2, ClearRequest::new(object_id.clone())),
        vec![ManagerOutbound::InstallReadFence(InstallReadFence::new(
            clear_owner_2,
            object_id,
            new_slot,
            ReadFenceKind::Remove,
        ))]
    );
}

#[test]
fn reader_completions_authorize_a_removed_local_slot_release_once() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"local-readers-drain");
    let slot_ref = begin_local_put(&service, writer, 303, &object_id, local_slot(writer, 0));
    assert!(matches!(
        service.handle_commit(
            context(writer, 304),
            CommitRequest::new_put(object_id.clone(), slot_ref, RequestSeq::new(303)),
        ),
        CommitResponse::Committed { publish: Some(_) }
    ));
    for seq in [20, 21] {
        service
            .slot_table
            .acquire(&object_id, reader, AcquireSeqNum::new(seq), u64::MAX)
            .unwrap();
    }

    // A remote Clear removes the binding while both readers still hold the
    // slot. The owner's fence already removed its entry, so the Clear is
    // answered at once and release waits for the readers.
    let clear_ctx = context(reader, 310);
    let owner: FenceOwner = clear_ctx.into();
    assert_eq!(
        service.handle_clear(clear_ctx, ClearRequest::new(object_id.clone())),
        vec![ManagerOutbound::InstallReadFence(InstallReadFence::new(
            owner,
            object_id.clone(),
            slot_ref,
            ReadFenceKind::Remove,
        ))]
    );
    let mut actions = Vec::new();
    ClientMessageHandler::handle_read_fence_installed(
        &service,
        writer,
        ReadFenceInstalled::new(owner, object_id, slot_ref),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::ClearResponse {
            context: clear_ctx,
            response: ClearResponse::Completed,
        }]
    );

    let complete = |seq: u64| {
        service.handle_completion(CompletionNotif::new(vec![CompletionRecord::new(
            reader,
            AcquireSeqNum::new(seq),
        )]))
    };
    assert_eq!(complete(20), Vec::new());
    assert_eq!(
        complete(21),
        vec![ManagerOutbound::AuthorizeLocalRelease(
            ReleaseAuthorization::new(slot_ref)
        )]
    );
    assert_eq!(complete(21), Vec::new());
    assert_local_slot_reusable(&service, writer, 0, 305);
}

/// Builds a proposal of slot `index` of the writer's Local segment at `epoch`,
/// `offset` bytes into the segment.
fn proposal_at(writer: PeerId, index: u64, epoch: PoolEpoch, offset: u64) -> LocalSlotProposal {
    let slot = local_slot(writer, index).slot_ref();
    LocalSlotProposal::new(SlotBufferRef::new(
        SlotRef::new(slot.segment_ref(), epoch, slot.allocation_serial()),
        offset,
        SLOT_CAPACITY,
    ))
    .unwrap()
}

/// Builds a proposal of slot `index` of the writer's Local segment.
fn proposal(writer: PeerId, index: u64) -> LocalSlotProposal {
    proposal_at(writer, index, PoolEpoch::INITIAL, index * SLOT_CAPACITY)
}

fn put_with_proposal(object_id: &ObjectId, proposal: LocalSlotProposal) -> StartPutRequest {
    StartPutRequest::new(object_id.clone(), VALUE_LENGTH, None)
        .with_local_proposal(proposal)
        .unwrap()
}

fn upsert_with_proposal(object_id: &ObjectId, proposal: LocalSlotProposal) -> StartPutRequest {
    StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None)
        .with_local_proposal(proposal)
        .unwrap()
}

#[test]
fn accepted_local_proposal_commits_with_its_publish() {
    let (service, writer, _, global_segment) = service();
    let object_id = object(b"proposal-put");
    let proposal = proposal(writer, 0);
    assert_eq!(
        service.handle_start_put(
            context(writer, 310),
            put_with_proposal(&object_id, proposal)
        ),
        StartPutResponse::Put {
            placement: Placement::LocalAccepted {
                buffer: proposal.buffer()
            }
        }
    );
    let slot_ref = proposal.buffer().slot_ref();
    assert_eq!(
        service.handle_commit(
            context(writer, 311),
            CommitRequest::new_put(object_id.clone(), slot_ref, RequestSeq::new(310)),
        ),
        CommitResponse::Committed {
            publish: Some(LocalPublish::new(object_id, slot_ref, VALUE_LENGTH))
        }
    );
    assert_eq!(allocated_slots(&service, global_segment), 0);
}

#[test]
fn upsert_accepts_local_proposals_for_put_and_update() {
    let (service, writer, reader, global_segment) = service();
    let absent = object(b"proposal-upsert-absent");
    let first = proposal(writer, 0);
    assert_eq!(
        service.handle_start_put(context(writer, 320), upsert_with_proposal(&absent, first)),
        StartPutResponse::Put {
            placement: Placement::LocalAccepted {
                buffer: first.buffer()
            }
        }
    );

    let replaced = object(b"proposal-upsert-update");
    let old = put_global(&service, writer, 321, &replaced);
    let second = proposal(writer, 1);
    assert_eq!(
        service.handle_start_put(
            context(writer, 322),
            upsert_with_proposal(&replaced, second)
        ),
        StartPutResponse::Update {
            placement: Placement::LocalAccepted {
                buffer: second.buffer()
            },
            base_version: old,
        }
    );
    let new = second.buffer().slot_ref();
    assert_eq!(
        service.handle_commit(
            context(writer, 323),
            CommitRequest::new_upsert(replaced.clone(), new, RequestSeq::new(322), Some(old)),
        ),
        CommitResponse::Committed {
            publish: Some(LocalPublish::new(replaced.clone(), new, VALUE_LENGTH))
        }
    );
    assert_eq!(
        service
            .slot_table
            .acquire(&replaced, reader, AcquireSeqNum::new(320), u64::MAX)
            .unwrap()
            .slot_ref(),
        new
    );
    assert_eq!(allocated_slots(&service, global_segment), 0);
}

#[test]
fn refused_local_proposals_are_placed_global() {
    let (service, writer, reader, global_segment) = service();
    let busy = object(b"proposal-busy");
    begin_local_put(&service, writer, 330, &busy, local_slot(writer, 0));
    let next_epoch = PoolEpoch::INITIAL.checked_next().unwrap();
    let cases = [
        // Another peer's slot.
        (reader, proposal(writer, 1)),
        // A slot outside the segment.
        (
            writer,
            proposal_at(writer, 1, PoolEpoch::INITIAL, SEGMENT_CAPACITY),
        ),
        // A pool epoch the segment was not registered at.
        (writer, proposal_at(writer, 1, next_epoch, SLOT_CAPACITY)),
        // A slot that is still being written.
        (writer, proposal(writer, 0)),
    ];
    for (request, (peer, proposal)) in (331..).zip(cases) {
        let object_id = object(format!("proposal-refused-{request}").as_bytes());
        let StartPutResponse::Put {
            placement: Placement::Global { buffer },
        } = service.handle_start_put(
            context(peer, request),
            put_with_proposal(&object_id, proposal),
        )
        else {
            panic!("a refused proposal must be placed Global");
        };
        assert_eq!(allocated_slots(&service, global_segment), 1);
        // Free the Global slot for the next case.
        assert!(matches!(
            service.handle_abort_put(
                context(peer, request + 100),
                AbortPutRequest::Allocated {
                    object_id,
                    slot_ref: buffer.slot_ref(),
                    mutation_request_seq: RequestSeq::new(request),
                },
            ),
            AbortPutResponse::Aborted
        ));
    }
    assert_eq!(allocated_slots(&service, global_segment), 0);
}

#[test]
fn local_proposal_for_a_bound_key_is_rejected_for_the_key() {
    let (service, writer, _, global_segment) = service();
    let object_id = object(b"proposal-bound");
    put_global(&service, writer, 350, &object_id);
    assert_eq!(
        service.handle_start_put(
            context(writer, 351),
            put_with_proposal(&object_id, proposal(writer, 0))
        ),
        StartPutResponse::Rejected {
            error: StartPutError::KeyAlreadyBound
        }
    );
    assert_eq!(allocated_slots(&service, global_segment), 1);
    assert_local_slot_unused(&service, writer, 0, 352);
}

/// Asserts that the Manager never recorded slot `index` of the writer's
/// Local segment, by admitting it at its first generation.
fn assert_local_slot_unused(
    service: &ManagerService<METADATA_CAPACITY>,
    writer: PeerId,
    index: u64,
    request: u64,
) {
    begin_local_put(
        service,
        writer,
        request,
        &object(format!("local-unused-{index}").as_bytes()),
        local_slot(writer, index),
    );
}

/// Creates a service with no registered peers.
fn empty_service() -> ManagerService<METADATA_CAPACITY> {
    empty_service_with_slot_limit(ManagerConfig::default().max_global_slots_per_peer)
}

fn empty_service_with_slot_limit(limit: u64) -> ManagerService<METADATA_CAPACITY> {
    ManagerService::new(
        ClientCatalog::new(),
        SlotTable::new(8, 8, 8, 2).unwrap(),
        GlobalAllocator::new(),
        PlacementPolicy::LocalFirst,
        limit,
        GlobalSlotLayout::SizeClasses,
    )
}

fn register_request(segments: Vec<SegmentInfo>) -> RegisterRequest {
    RegisterRequest::new(PROTOCOL_VERSION, segments, vec![1, 2, 3])
}

/// Registers one peer with a Global segment, without activating it.
fn register_peer(service: &ManagerService<METADATA_CAPACITY>, session: RpcSessionId) -> PeerId {
    let RegisterResponse::Registered {
        peer_id,
        session: registered,
    } = service.handle_register(
        session,
        register_request(vec![segment(
            GLOBAL_SEGMENT_ID,
            AllocationAuthority::Manager,
        )]),
    )
    else {
        panic!("registration must succeed");
    };
    assert_eq!(registered, session);
    peer_id
}

fn start_put(
    service: &ManagerService<METADATA_CAPACITY>,
    peer_id: PeerId,
    request: u64,
) -> StartPutResponse {
    service.handle_start_put(
        context(peer_id, request),
        StartPutRequest::new(object(b"registered"), VALUE_LENGTH, None),
    )
}

#[test]
fn registration_makes_a_global_segment_placeable_once_the_peer_is_active() {
    let service = empty_service();
    let peer_id = register_peer(&service, RpcSessionId::new(7));
    assert!(matches!(
        start_put(&service, peer_id, 1),
        StartPutResponse::Rejected {
            error: StartPutError::NoEligibleSegment
        }
    ));

    service.activate_peer(peer_id).unwrap();
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = start_put(&service, peer_id, 2)
    else {
        panic!("Global placement must succeed");
    };
    assert_eq!(buffer.segment_id(), global_segment_id());
    assert_eq!(buffer.slot_ref().slot_id().peer_id(), peer_id);
}

#[test]
fn aborted_registration_removes_the_peer_and_its_allocator() {
    let service = empty_service();
    let peer_id = register_peer(&service, RpcSessionId::new(1));

    service.abort_registration(peer_id);
    assert_eq!(
        service.activate_peer(peer_id),
        Err(ActivationError::UnknownPeer)
    );
    assert_eq!(
        service
            .allocator
            .reserve(SegmentRef::new(peer_id, global_segment_id()), VALUE_LENGTH)
            .unwrap_err(),
        AllocatorError::InvalidSegment
    );
    assert_eq!(
        service.slot_table.abort_registration(peer_id),
        Err(SlotTableError::UnknownPeer)
    );
}

#[test]
fn abort_registration_leaves_an_active_peer_in_place() {
    let service = empty_service();
    let peer_id = register_peer(&service, RpcSessionId::new(1));
    service.activate_peer(peer_id).unwrap();

    service.abort_registration(peer_id);
    assert!(matches!(
        start_put(&service, peer_id, 1),
        StartPutResponse::Put {
            placement: Placement::Global { .. }
        }
    ));
}

#[test]
fn registration_rejects_a_global_segment_too_small_for_its_largest_slot() {
    let service = empty_service();
    let too_small = SegmentInfo::new(
        global_segment_id(),
        RegionId::new(REGION_ID_BASE + GLOBAL_SEGMENT_ID),
        PoolEpoch::INITIAL,
        remote_descriptor(GLOBAL_SEGMENT_ID),
        SegmentCapacity::Manager,
        AllocationConstraints::new(1, SLOT_CAPACITY, 1),
        SLOT_CAPACITY - 1,
        vec![],
    );
    assert!(matches!(
        service.handle_register(RpcSessionId::new(1), register_request(vec![too_small])),
        RegisterResponse::Rejected {
            error: RegisterError::RegistrationFailed
        }
    ));
    // The rollback removed the provisional peer.
    assert_eq!(
        service.activate_peer(PeerId::new(1)),
        Err(ActivationError::UnknownPeer)
    );
}

#[test]
fn registration_accepts_local_and_mixed_segments() {
    for (segments, has_global) in [
        (
            vec![segment(
                WRITER_LOCAL_SEGMENT_ID,
                AllocationAuthority::NsClient,
            )],
            false,
        ),
        (
            vec![
                segment(GLOBAL_SEGMENT_ID, AllocationAuthority::Manager),
                segment(WRITER_LOCAL_SEGMENT_ID, AllocationAuthority::NsClient),
            ],
            true,
        ),
    ] {
        let service = empty_service();
        let RegisterResponse::Registered { peer_id, .. } =
            service.handle_register(RpcSessionId::new(1), register_request(segments))
        else {
            panic!("Local and mixed registrations must succeed");
        };
        assert_eq!(service.activate_peer(peer_id), Ok(()));
        let local_segment =
            SegmentId::try_new(WRITER_LOCAL_SEGMENT_ID, AllocationAuthority::NsClient).unwrap();
        assert!(matches!(
            service.handle_stable_metadata_query(
                context(peer_id, 1),
                StableMetadataQueryRequest::new(SegmentRef::new(peer_id, local_segment)),
            ),
            StableMetadataQueryResponse::Metadata(_)
        ));
        // A peer with only Local segments has no Global allocator entries,
        // while a mixed peer can also place Global puts.
        let global_put = service.handle_start_put(
            context(peer_id, 2),
            StartPutRequest::new(object(b"mixed-global-put"), 16, None),
        );
        if has_global {
            assert!(matches!(
                global_put,
                StartPutResponse::Put {
                    placement: Placement::Global { .. }
                }
            ));
        } else {
            assert_eq!(
                global_put,
                StartPutResponse::Rejected {
                    error: StartPutError::NoEligibleSegment
                }
            );
        }
    }
}

#[test]
fn registration_rejects_another_protocol_version() {
    let service = empty_service();
    let version = ProtocolVersion::new(PROTOCOL_VERSION.get() + 1);
    assert!(matches!(
        service.handle_register(
            RpcSessionId::new(1),
            RegisterRequest::new(version, vec![], vec![])
        ),
        RegisterResponse::Rejected {
            error: RegisterError::UnsupportedProtocolVersion
        }
    ));
}

/// Builds a Manager-owned segment with the given capacity and constraints.
fn sized_global_segment(
    segment_id: u64,
    capacity: u64,
    constraints: AllocationConstraints,
) -> SegmentInfo {
    SegmentInfo::new(
        SegmentId::try_new(segment_id, AllocationAuthority::Manager).unwrap(),
        RegionId::new(REGION_ID_BASE + segment_id),
        PoolEpoch::INITIAL,
        remote_descriptor(segment_id),
        SegmentCapacity::Manager,
        constraints,
        capacity,
        vec![],
    )
}

/// Returns `(first slot index, slot count, slot size, offset)` of every class.
fn class_layouts(arena: &SlotArena) -> Vec<(u64, u64, u64, u64)> {
    arena
        .capacity_snapshot()
        .by_size_class()
        .iter()
        .map(|class| {
            let layout = arena.class(class.size_class_id()).unwrap().layout();
            (
                layout.first_slot_index().get(),
                layout.slot_count(),
                layout.slot_capacity(),
                layout.offset_within_region(),
            )
        })
        .collect()
}

#[test]
fn global_size_classes_are_powers_of_two_with_equal_shares() {
    // 1 KiB with objects of 100 to 200 bytes: classes of 128 and 256 bytes,
    // 512 bytes each. This peer already reserved space for ten slots.
    let segment = sized_global_segment(1, 1024, AllocationConstraints::new(100, 200, 64));
    let (arena, end) = global_slot_arena(&segment, 10, 16).unwrap();
    assert_eq!(
        class_layouts(&arena),
        vec![(0, 4, 128, 0), (4, 2, 256, 512)]
    );
    assert_eq!(end, 16);

    // 500 bytes cannot give both classes a 256-byte slot, so only the largest
    // class remains.
    let segment = sized_global_segment(1, 500, AllocationConstraints::new(100, 200, 64));
    let (arena, end) = global_slot_arena(&segment, 0, 1).unwrap();
    assert_eq!(class_layouts(&arena), vec![(0, 1, 256, 0)]);
    assert_eq!(end, 1);
}

#[test]
fn a_peer_with_two_global_segments_issues_serials_per_segment() {
    let service = empty_service();
    let constraints = AllocationConstraints::new(1, SLOT_CAPACITY, 1);
    let RegisterResponse::Registered { peer_id, .. } = service.handle_register(
        RpcSessionId::new(1),
        register_request(vec![
            sized_global_segment(2, SEGMENT_CAPACITY, constraints),
            sized_global_segment(1, SEGMENT_CAPACITY, constraints),
        ]),
    ) else {
        panic!("registration must succeed");
    };
    let serials = |segment_id| {
        let segment_ref = SegmentRef::new(
            peer_id,
            SegmentId::try_new(segment_id, AllocationAuthority::Manager).unwrap(),
        );
        let mut issued = Vec::new();
        while let Ok(allocation) = service.allocator.reserve(segment_ref, 1) {
            issued.push(allocation.serial().get());
        }
        issued.sort_unstable();
        issued
    };
    assert_eq!(serials(1), vec![1, 2, 3]);
    assert_eq!(serials(2), vec![1, 2, 3]);
}

#[test]
fn global_slot_limit_counts_every_size_class_without_changing_layout() {
    let segment = sized_global_segment(1, 1024, AllocationConstraints::new(100, 200, 64));
    let (arena, end) = global_slot_arena(&segment, 0, 6).unwrap();
    assert_eq!(
        class_layouts(&arena),
        vec![(0, 4, 128, 0), (4, 2, 256, 512)]
    );
    assert_eq!(end, 6);
    for limit in [0, 4, 5] {
        assert_eq!(
            global_slot_arena(&segment, 0, limit).unwrap_err(),
            ManagerError::TooManyGlobalSlots { limit }
        );
    }
}

#[test]
fn huge_global_slot_counts_and_budget_overflow_are_rejected_before_allocation() {
    let limit = ManagerConfig::default().max_global_slots_per_peer;
    let segment = sized_global_segment(1, 1 << 40, AllocationConstraints::new(1, 1, 1));
    assert_eq!(
        global_slot_arena(&segment, 0, limit).unwrap_err(),
        ManagerError::TooManyGlobalSlots { limit }
    );
    assert_eq!(
        global_slot_arena(&segment, u64::MAX, u64::MAX).unwrap_err(),
        ManagerError::TooManyGlobalSlots { limit: u64::MAX }
    );
}

#[test]
fn unrepresentable_global_free_lists_reject_registration_without_a_panic() {
    let service = empty_service_with_slot_limit(u64::MAX);
    let count = (isize::MAX as u64) / std::mem::size_of::<usize>() as u64 + 1;
    let segment = sized_global_segment(1, count, AllocationConstraints::new(1, 1, 1));
    assert_eq!(
        service
            .register(&register_request(vec![segment]))
            .unwrap_err(),
        ManagerError::Allocator(AllocatorError::InvalidLayout)
    );
    let peer_id = PeerId::new(1);
    assert_eq!(
        service.activate_peer(peer_id),
        Err(ActivationError::UnknownPeer)
    );
    assert_eq!(
        service.slot_table.abort_registration(peer_id),
        Err(SlotTableError::UnknownPeer)
    );
    let segment_ref = SegmentRef::new(
        peer_id,
        SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
    );
    assert_eq!(
        service.allocator.reserve(segment_ref, 1).unwrap_err(),
        AllocatorError::InvalidSegment
    );
    let peer_id = register_peer(&service, RpcSessionId::new(2));
    service.activate_peer(peer_id).unwrap();
}

#[test]
fn exceeding_the_slot_limit_rolls_back_every_registration_component() {
    let constraints = AllocationConstraints::new(100, 200, 64);
    // The first case fails in its second class. The second fails after an
    // earlier segment's allocator has already been registered.
    for (limit, segment_count) in [(5, 1), (11, 2)] {
        let service = empty_service_with_slot_limit(limit);
        let segments = (1..=segment_count)
            .map(|id| sized_global_segment(id, 1024, constraints))
            .collect();
        assert_eq!(
            service.register(&register_request(segments)).unwrap_err(),
            ManagerError::TooManyGlobalSlots { limit }
        );
        let peer_id = PeerId::new(1);
        assert_eq!(
            service.activate_peer(peer_id),
            Err(ActivationError::UnknownPeer)
        );
        assert_eq!(
            service.slot_table.abort_registration(peer_id),
            Err(SlotTableError::UnknownPeer)
        );
        for id in 1..=segment_count {
            let segment_ref = SegmentRef::new(
                peer_id,
                SegmentId::try_new(id, AllocationAuthority::Manager).unwrap(),
            );
            assert_eq!(
                service.allocator.reserve(segment_ref, 128).unwrap_err(),
                AllocatorError::InvalidSegment
            );
        }
        let peer_id = service
            .register(&register_request(vec![sized_global_segment(
                1,
                1024,
                AllocationConstraints::new(256, 256, 64),
            )]))
            .unwrap();
        service.activate_peer(peer_id).unwrap();
    }
}

#[test]
fn zero_slot_budget_allows_peers_without_global_segments() {
    let service = empty_service_with_slot_limit(0);
    assert_eq!(
        service
            .register(&register_request(vec![sized_global_segment(
                1,
                64,
                AllocationConstraints::new(64, 64, 1),
            )]))
            .unwrap_err(),
        ManagerError::TooManyGlobalSlots { limit: 0 }
    );
    let peer_id = service.register(&register_request(vec![])).unwrap();
    service.activate_peer(peer_id).unwrap();
}

#[test]
fn global_buddy_slots_are_every_block_of_the_segment() {
    // 1 KiB with objects of 100 to 200 bytes: four 256-byte blocks, then
    // their eight 128-byte halves. Ten slots were counted in another segment.
    let segment = sized_global_segment(1, 1024, AllocationConstraints::new(100, 200, 64));
    let (arena, end) = buddy_slot_arena(&segment, 10, 22).unwrap();
    assert_eq!(end, 22);
    assert_eq!(
        (0..5)
            .map(|index| arena.offset_and_capacity(SlotIndex::new(index)).unwrap())
            .collect::<Vec<_>>(),
        vec![(0, 256), (256, 256), (512, 256), (768, 256), (0, 128)]
    );
    for limit in [0, 4, 21] {
        assert_eq!(
            buddy_slot_arena(&segment, 10, limit).unwrap_err(),
            ManagerError::TooManyGlobalSlots { limit }
        );
    }
    assert_eq!(
        buddy_slot_arena(&segment, u64::MAX - 11, u64::MAX).unwrap_err(),
        ManagerError::TooManyGlobalSlots { limit: u64::MAX }
    );
    let segment = sized_global_segment(1, 200, AllocationConstraints::new(100, 200, 64));
    assert_eq!(
        buddy_slot_arena(&segment, 0, u64::MAX).unwrap_err(),
        ManagerError::SegmentTooSmall
    );
}

#[test]
fn buddy_slots_support_put_clear_and_reuse_of_merged_blocks() {
    let mut service = empty_service_with_slot_limit(12);
    service.global_slot_layout = GlobalSlotLayout::Buddy;
    service.placement = PlacementPolicy::LocalityBased;
    let constraints = AllocationConstraints::new(100, 200, 64);
    let owner = service
        .register(&register_request(vec![sized_global_segment(
            1,
            1024,
            constraints,
        )]))
        .unwrap();
    service.activate_peer(owner).unwrap();
    let put = |request, length| {
        let StartPutResponse::Put {
            placement: Placement::Global { buffer },
        } = service.handle_start_put(
            context(owner, request),
            StartPutRequest::new(object(b"buddy"), length, None),
        )
        else {
            panic!("buddy capacity must accept the PUT");
        };
        let slot = buffer.slot_ref();
        let commit = CommitRequest::new_put(object(b"buddy"), slot, RequestSeq::new(request));
        assert_eq!(
            service.handle_commit(context(owner, request), commit),
            CommitResponse::Committed { publish: None }
        );
        buffer
    };

    // Four 256-byte blocks (indices 0 to 3), then their 128-byte halves (4 to
    // 11). A small value splits the first block.
    let old = put(1, 100);
    assert_eq!(old.offset(), 0);
    assert_eq!(
        service.handle_clear(context(owner, 2), ClearRequest::new(object(b"buddy"))),
        vec![answer_clear(owner, 2, ClearResponse::Completed)]
    );
    // The halves merged back; a large value takes the whole block.
    let new = put(3, 200);
    assert_eq!(new.offset(), old.offset());
    assert_eq!(
        service.finish_global_release(old.slot_ref()),
        Err(ManagerError::SlotTable(SlotTableError::StaleReference))
    );
    assert!(service.slot_table.slot_identity(new.slot_ref()).is_ok());
}

#[test]
fn registered_global_classes_and_segments_support_put_get_clear_and_reuse() {
    let mut service = empty_service_with_slot_limit(12);
    service.placement = PlacementPolicy::LocalityBased;
    let constraints = AllocationConstraints::new(100, 200, 64);
    let owner = service
        .register(&register_request(vec![
            sized_global_segment(2, 1024, constraints),
            sized_global_segment(1, 1024, constraints),
        ]))
        .unwrap();
    service.activate_peer(owner).unwrap();
    let requester = service.register(&register_request(vec![])).unwrap();
    service.activate_peer(requester).unwrap();

    let put_get = |sequence: u64, key: &[u8], length: u64| {
        let object_id = object(key);
        let StartPutResponse::Put {
            placement: Placement::Global { buffer },
        } = service.handle_start_put(
            context(requester, sequence),
            StartPutRequest::new(object_id.clone(), length, None),
        )
        else {
            panic!("registered Global capacity must accept the PUT");
        };
        assert_eq!(buffer.slot_ref().slot_id().peer_id(), owner);
        assert_eq!(buffer.pool_epoch(), PoolEpoch::INITIAL);
        assert_eq!(buffer.length(), length);
        assert_eq!(
            service.handle_commit(
                context(requester, sequence + 100),
                CommitRequest::new_put(
                    object_id.clone(),
                    buffer.slot_ref(),
                    RequestSeq::new(sequence),
                ),
            ),
            CommitResponse::Committed { publish: None }
        );
        let acquisition = AcquireSeqNum::new(sequence + 300);
        assert_eq!(
            service.handle_start_get(
                context(requester, sequence + 200),
                StartGetRequest::new(object_id.clone(), acquisition, length),
            ),
            StartGetResponse::Acquired { buffer }
        );
        (object_id, buffer, acquisition)
    };
    let complete_clear = |sequence, object_id: ObjectId, acquisition| {
        assert!(
            service
                .handle_completion(CompletionNotif::new(vec![CompletionRecord::new(
                    requester,
                    acquisition,
                )]))
                .is_empty()
        );
        assert_eq!(
            service.handle_clear(context(requester, sequence), ClearRequest::new(object_id)),
            vec![answer_clear(requester, sequence, ClearResponse::Completed)]
        );
    };
    let mut values = Vec::new();
    // Each segment has four 128-byte slots followed by two 256-byte slots.
    // Fill segment 1 before placing either class in segment 2.
    for (index, (segment_id, offset, length)) in [
        (1, 0, 100),
        (1, 128, 100),
        (1, 256, 100),
        (1, 384, 100),
        (1, 512, 200),
        (1, 768, 200),
        (2, 0, 100),
        (2, 128, 100),
        (2, 256, 100),
        (2, 384, 100),
        (2, 512, 200),
        (2, 768, 200),
    ]
    .into_iter()
    .enumerate()
    {
        let value = put_get(
            index as u64 + 1,
            format!("registered-{index}").as_bytes(),
            length,
        );
        assert_eq!(value.1.segment_id().get(), segment_id);
        assert_eq!(value.1.offset(), offset);
        // Each segment starts its own allocation serial at one.
        assert_eq!(
            value.1.slot_ref().allocation_serial().get(),
            (index % 6 + 1) as u64
        );
        values.push(value);
    }
    for segment_id in [1, 2] {
        let segment_ref = SegmentRef::new(
            owner,
            SegmentId::try_new(segment_id, AllocationAuthority::Manager).unwrap(),
        );
        assert_eq!(allocated_slots(&service, segment_ref), 6);
    }
    for (index, (object_id, _, acquisition)) in values.iter().enumerate() {
        complete_clear(index as u64 + 400, object_id.clone(), *acquisition);
    }
    for segment_id in [1, 2] {
        let segment_ref = SegmentRef::new(
            owner,
            SegmentId::try_new(segment_id, AllocationAuthority::Manager).unwrap(),
        );
        assert_eq!(allocated_slots(&service, segment_ref), 0);
    }
    for (sequence, length, old) in [(20, 100, values[3].1), (21, 200, values[5].1)] {
        let (object_id, buffer, acquisition) =
            put_get(sequence, format!("reused-{length}").as_bytes(), length);
        assert_ne!(buffer.slot_ref(), old.slot_ref());
        assert_eq!(buffer.segment_id(), old.segment_id());
        assert_eq!(buffer.offset(), old.offset());
        assert_eq!(
            service.finish_global_release(old.slot_ref()),
            Err(ManagerError::SlotTable(SlotTableError::StaleReference))
        );
        let current = buffer.slot_ref();
        let stale_epoch = SlotRef::new(
            current.segment_ref(),
            PoolEpoch::new(2),
            current.allocation_serial(),
        );
        assert_eq!(
            service.slot_table.slot_identity(stale_epoch),
            Err(SlotTableError::StaleReference)
        );
        assert!(service.slot_table.slot_identity(current).is_ok());
        complete_clear(sequence + 400, object_id, acquisition);
    }
}

#[test]
fn rejected_global_installation_releases_an_unpublished_reservation() {
    let (service, writer, _, segment) = service();
    let key = object(b"rejected-global-install");
    let owner = MutationId::new(writer, RpcSessionId::new(1), RequestSeq::new(1));
    let candidate = service.catalog.eligible_global_segments(None, VALUE_LENGTH)[0];
    service
        .slot_table
        .begin_put(
            key.clone(),
            owner,
            writer_local_segment(writer),
            VALUE_LENGTH,
        )
        .unwrap();

    let mut rejected = None;
    let result =
        service.allocate_and_install(&key, owner, candidate, VALUE_LENGTH, |reservation| {
            let handle = reservation
                .as_ref()
                .expect("the slot allocator reserved a range");
            let reference =
                SlotRef::new(handle.segment_ref(), handle.pool_epoch(), handle.serial());
            assert_eq!(
                service.slot_table.slot_identity(reference),
                Err(SlotTableError::StaleReference)
            );
            assert_eq!(allocated_slots(&service, segment), 1);
            rejected = Some(reference);
            service.rollback_reservation(&key, owner, reservation)
        });
    assert_eq!(
        result,
        Err(ManagerError::SlotTable(SlotTableError::SegmentMismatch))
    );
    assert_eq!(allocated_slots(&service, segment), 0);

    let rejected = rejected.unwrap();
    let current = put_global(&service, writer, 2, &key);
    assert_ne!(rejected.slot_id(), current.slot_id());
    assert!(current.allocation_serial() > rejected.allocation_serial());
    assert_eq!(
        service.finish_global_release(rejected),
        Err(ManagerError::SlotTable(SlotTableError::StaleReference))
    );
    assert_eq!(
        service.slot_table.slot_identity(current),
        Ok((segment, key))
    );
}

/// Publishes a Local binding on slot 0, starts a Local Upsert on slot 1, and
/// parks its Commit before `ReadFenceInstalled` arrives.
fn park_local_update(
    service: &ManagerService<METADATA_CAPACITY>,
    writer: PeerId,
    base_seq: u64,
    object_id: &ObjectId,
) -> (SlotRef, SlotRef, RequestContext, InstallReadFence) {
    let old_slot = begin_local_put(service, writer, base_seq, object_id, local_slot(writer, 0));
    assert!(matches!(
        service.handle_commit(
            context(writer, base_seq + 1),
            CommitRequest::new_put(object_id.clone(), old_slot, RequestSeq::new(base_seq)),
        ),
        CommitResponse::Committed { publish: Some(_) }
    ));
    let update_ctx = context(writer, base_seq + 2);
    let second = proposal(writer, 1);
    let new_slot = second.buffer().slot_ref();
    let mut actions = Vec::new();
    assert!(matches!(
        ClientMessageHandler::handle_start_put(
            service,
            update_ctx,
            upsert_with_proposal(object_id, second),
            &mut |a| actions.push(a),
        ),
        StartPutResponse::Update {
            placement: Placement::LocalAccepted { .. },
            base_version,
        } if base_version == old_slot
    ));
    let fence = InstallReadFence::new(
        update_ctx.into(),
        object_id.clone(),
        old_slot,
        ReadFenceKind::Hold,
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::InstallReadFence(fence.clone())]
    );
    actions.clear();

    let commit_ctx = context(writer, base_seq + 3);
    ClientMessageHandler::handle_commit(
        service,
        commit_ctx,
        CommitRequest::new_upsert(
            object_id.clone(),
            new_slot,
            RequestSeq::new(base_seq + 2),
            Some(old_slot),
        ),
        &mut |a| actions.push(a),
    );
    assert!(actions.is_empty());
    (old_slot, new_slot, commit_ctx, fence)
}

#[test]
fn clear_cancels_parked_local_update_commit_and_takes_over_fence() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"service-clear-parked-commit");
    let (old_slot, new_slot, commit_ctx, fence) =
        park_local_update(&service, writer, 510, &object_id);

    // Duplicate Commit (even with a wrong base) and AbortPut are rejected
    // without disturbing the parked Commit.
    let mut rejected = Vec::new();
    ClientMessageHandler::handle_commit(
        &service,
        context(writer, 516),
        CommitRequest::new_upsert(
            object_id.clone(),
            new_slot,
            RequestSeq::new(512),
            Some(new_slot),
        ),
        &mut |a| rejected.push(a),
    );
    assert_eq!(
        rejected,
        vec![ManagerOutbound::CommitResponse {
            context: context(writer, 516),
            response: CommitResponse::Rejected {
                error: CommitError::Internal,
            },
        }]
    );
    assert!(matches!(
        ClientMessageHandler::handle_abort_put(
            &service,
            context(writer, 517),
            AbortPutRequest::Allocated {
                object_id: object_id.clone(),
                slot_ref: new_slot,
                mutation_request_seq: RequestSeq::new(512),
            },
            &mut |_| panic!("rejected AbortPut must not emit outbound work"),
        ),
        AbortPutResponse::Rejected {
            error: AbortPutError::Internal,
        }
    ));

    assert_eq!(
        service.handle_clear(context(reader, 514), ClearRequest::new(object_id.clone())),
        vec![ManagerOutbound::CommitResponse {
            context: commit_ctx,
            response: CommitResponse::Cancelled,
        }]
    );
    assert_local_slot_reusable(&service, writer, 1, 515);

    let mut actions = Vec::new();
    ClientMessageHandler::handle_read_fence_installed(
        &service,
        writer,
        ReadFenceInstalled::new(fence.fence_owner(), object_id.clone(), old_slot),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![
            ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                fence.fence_owner(),
                object_id.clone(),
                old_slot,
                FenceResolution::RemoveOld,
            )),
            ManagerOutbound::AuthorizeLocalRelease(ReleaseAuthorization::new(old_slot)),
        ]
    );
    actions.clear();
    ClientMessageHandler::handle_read_fence_resolved(
        &service,
        writer,
        ReadFenceResolved::new(fence.fence_owner(), object_id),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![answer_clear(reader, 514, ClearResponse::Completed)]
    );
}

#[test]
fn live_update_fence_failure_rejects_parked_and_late_commits() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"service-live-update-fence-fail");
    let (old_slot, _, commit1_ctx, fence1) = park_local_update(&service, writer, 520, &object_id);

    let mut actions = Vec::new();
    ClientMessageHandler::handle_read_fence_install_failed(
        &service,
        writer,
        &fence1,
        ClearRpcError::Internal,
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::CommitResponse {
            context: commit1_ctx,
            response: CommitResponse::Rejected {
                error: CommitError::Internal,
            },
        }]
    );
    assert_local_slot_reusable(&service, writer, 1, 524);

    // Fence failure before Commit unblocks the key and rejects late Commit.
    actions.clear();
    let update2_ctx = context(reader, 525);
    let StartPutResponse::Update {
        placement: Placement::Global { buffer },
        ..
    } = ClientMessageHandler::handle_start_put(
        &service,
        update2_ctx,
        StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
        &mut |a| actions.push(a),
    )
    else {
        panic!("expected Global placement");
    };
    let fence2 = InstallReadFence::new(
        update2_ctx.into(),
        object_id.clone(),
        old_slot,
        ReadFenceKind::Hold,
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::InstallReadFence(fence2.clone())]
    );
    actions.clear();

    ClientMessageHandler::handle_read_fence_install_failed(
        &service,
        writer,
        &fence2,
        ClearRpcError::Internal,
        &mut |a| actions.push(a),
    );
    assert!(actions.is_empty());

    let commit2_ctx = context(reader, 526);
    ClientMessageHandler::handle_commit(
        &service,
        commit2_ctx,
        CommitRequest::new_upsert(
            object_id,
            buffer.slot_ref(),
            RequestSeq::new(525),
            Some(old_slot),
        ),
        &mut |a| actions.push(a),
    );
    assert_eq!(
        actions,
        vec![ManagerOutbound::CommitResponse {
            context: commit2_ctx,
            response: CommitResponse::Rejected {
                error: CommitError::Internal,
            },
        }]
    );

    // Every Global slot is free again, proving the late Commit released its
    // Global reservation.
    for i in 0..SLOT_COUNT {
        let reuse_key = object(format!("reuse-global-{i}").as_bytes());
        assert!(matches!(
            service.handle_start_put(
                context(reader, 527 + i),
                StartPutRequest::new(reuse_key, VALUE_LENGTH, None),
            ),
            StartPutResponse::Put {
                placement: Placement::Global { .. },
            }
        ));
    }
}

#[test]
fn rollback_upsert_start_ignores_replacement_mutation() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"service-rollback-replacement-mutation");

    // Admit a live mutation owned by `reader`.
    let StartPutResponse::Put {
        placement: Placement::Global { buffer },
    } = service.handle_start_put(
        context(reader, 530),
        StartPutRequest::new_upsert(object_id.clone(), VALUE_LENGTH, None),
    )
    else {
        panic!("expected Put placement");
    };

    // A stale slotless Upsert rollback from `writer` hits `MutationIdMismatch`
    // and succeeds without touching the replacement mutation or emitting work.
    let stale_id = mutation_id(writer, 529);
    let mut actions = Vec::new();
    assert!(
        service
            .rollback_upsert_start(&object_id, stale_id, &mut |a| actions.push(a))
            .is_ok()
    );
    assert!(actions.is_empty());

    assert_eq!(
        service.handle_commit(
            context(reader, 531),
            CommitRequest::new_upsert(object_id, buffer.slot_ref(), RequestSeq::new(530), None),
        ),
        CommitResponse::Committed { publish: None }
    );
}

#[test]
fn clear_between_parked_take_and_commit_cancels_writer_and_reuses_slot() {
    let (service, writer, reader, _) = service();
    let object_id = object(b"service-clear-between-take-and-commit");
    let (old_slot, _new_slot, commit_ctx, fence) =
        park_local_update(&service, writer, 540, &object_id);
    let mutation = mutation_id(writer, 542);

    // Fence acknowledgement installs the Update fence and claims the parked Commit
    // before resuming it.
    assert_eq!(
        service.slot_table.acknowledge_read_fence(
            &object_id,
            fence.fence_owner(),
            old_slot,
            |_| {}
        ),
        Ok(ReadFenceAck::Update {
            mutation,
            commit_parked: true,
        })
    );
    let (taken_ctx, taken_req) = service
        .parked_commits
        .take(mutation)
        .expect("parked commit must be present");
    assert_eq!(taken_ctx, commit_ctx);

    // Clear arrives between `parked_commits.take(mutation)` and `commit()`:
    // it cancels the Update and takes over the installed fence without emitting
    // a duplicate CommitResponse because the fence-ack handler already owns it.
    let clear_actions =
        service.handle_clear(context(reader, 544), ClearRequest::new(object_id.clone()));
    assert_eq!(
        clear_actions,
        vec![
            ManagerOutbound::ResolveReadFence(ResolveReadFence::new(
                fence.fence_owner(),
                object_id.clone(),
                old_slot,
                FenceResolution::RemoveOld,
            )),
            ManagerOutbound::AuthorizeLocalRelease(ReleaseAuthorization::new(old_slot)),
        ]
    );

    // Resuming the already-claimed Commit sends exactly one Cancelled response
    // and frees the replacement Local slot for reuse at its next generation.
    let mut commit_actions = Vec::new();
    service.commit(taken_ctx, taken_req, CommitSource::Parked, &mut |a| {
        commit_actions.push(a);
    });
    assert_eq!(
        commit_actions,
        vec![ManagerOutbound::CommitResponse {
            context: commit_ctx,
            response: CommitResponse::Cancelled,
        }]
    );
    assert_local_slot_reusable(&service, writer, 1, 545);
}
