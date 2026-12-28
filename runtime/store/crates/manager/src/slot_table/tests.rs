// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Deref;
use std::sync::{Arc, Barrier, Mutex};

use nixl_store_allocator::{
    GlobalAllocator, GlobalSegmentAllocator, SlotArena, SlotClass, SlotClassLayout,
};
use nixl_store_types::api::{IdentifierLimits, Key, Namespace};
use nixl_store_types::internal::{
    AcquireSeqNum, AllocationSerial, FenceOwner, ObjectId, PeerId, PoolEpoch, RegionId, RequestSeq,
    RpcSessionId, SegmentId, SegmentRef, SizeClassId, SlotIndex,
};

use super::*;

const METADATA_CAPACITY: usize = 8;
const RETAINED_GENERATION_LIMIT: usize = 2;
const GLOBAL_SLOT_COUNT: u64 = 32;
const SLOT_CAPACITY: u64 = 1024;

fn object(name: &[u8]) -> ObjectId {
    let limits = IdentifierLimits::new(64, 64);
    ObjectId::new(
        Namespace::try_new(b"test", limits).unwrap(),
        Key::try_new(name, limits).unwrap(),
    )
}

fn owner(peer: u64, request: u64) -> MutationId {
    MutationId::new(
        PeerId::new(peer),
        RpcSessionId::new(1),
        RequestSeq::new(request),
    )
}

fn segment_id(id: u64, authority: AllocationAuthority) -> SegmentId {
    SegmentId::try_new(id, authority).unwrap()
}

fn segment(peer: u64, authority: AllocationAuthority) -> SegmentRef {
    SegmentRef::new(PeerId::new(peer), segment_id(peer, authority))
}

fn slot(peer: u64, index: u64) -> ResolvedSlot {
    ResolvedSlot::new(
        SlotRef::new(
            segment(peer, AllocationAuthority::NsClient),
            PoolEpoch::INITIAL,
            AllocationSerial::new(index + 1),
        ),
        index * SLOT_CAPACITY,
        SLOT_CAPACITY,
    )
}

struct Fixture {
    table: SlotTable<METADATA_CAPACITY>,
    allocator: GlobalAllocator,
    pending_reservations: Mutex<HashMap<SlotRef, GlobalReservation>>,
}

impl Deref for Fixture {
    type Target = SlotTable<METADATA_CAPACITY>;

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl Fixture {
    fn reserve_global(&self, peer: u64) -> ResolvedSlot {
        let reservation = self
            .allocator
            .reserve(segment(peer, AllocationAuthority::Manager), SLOT_CAPACITY)
            .unwrap();
        let slot = ResolvedSlot::from_global_reservation(&reservation);
        self.pending_reservations
            .lock()
            .unwrap()
            .insert(slot.slot_ref(), reservation);
        slot
    }

    fn install_slot(
        &self,
        object_id: &ObjectId,
        mutation: MutationId,
        slot: ResolvedSlot,
    ) -> Result<SlotRef, SlotTableError> {
        if slot.segment_ref().segment_id().allocation_authority() == AllocationAuthority::NsClient {
            return self.install_local_writing_slot(object_id, mutation, slot);
        }
        let reservation = self
            .pending_reservations
            .lock()
            .unwrap()
            .remove(&slot.slot_ref())
            .unwrap();
        match self.install_global_reservation(object_id, mutation, reservation) {
            Ok(installed) => Ok(installed.slot_ref()),
            Err((error, reservation)) => {
                self.pending_reservations
                    .lock()
                    .unwrap()
                    .insert(slot.slot_ref(), reservation);
                Err(error)
            }
        }
    }

    fn begin_global_put(
        &self,
        object_id: &ObjectId,
        mutation: MutationId,
        slot: ResolvedSlot,
        value_length: u64,
    ) {
        self.begin_put(
            object_id.clone(),
            mutation,
            slot.segment_ref(),
            value_length,
        )
        .unwrap();
        self.install_slot(object_id, mutation, slot).unwrap();
    }
}

fn register_global_segment(allocator: &GlobalAllocator, segment: SegmentRef, epoch: PoolEpoch) {
    let layout = SlotClassLayout::try_new(
        SlotIndex::new(0),
        GLOBAL_SLOT_COUNT,
        SLOT_CAPACITY,
        0,
        SLOT_CAPACITY,
        GLOBAL_SLOT_COUNT * SLOT_CAPACITY,
    )
    .unwrap();
    let arena = SlotArena::try_new(
        RegionId::new(segment.peer_id().get()),
        vec![SlotClass::new(SizeClassId::new(1), layout)],
    )
    .unwrap();
    allocator
        .register_segment(segment, GlobalSegmentAllocator::new(arena, epoch))
        .unwrap();
}

fn table() -> Fixture {
    table_with_retained_limit(RETAINED_GENERATION_LIMIT)
}

fn table_with_retained_limit(limit: usize) -> Fixture {
    let table = SlotTable::new(4, 4, 4, limit).unwrap();
    let allocator = GlobalAllocator::new();
    for peer in 1..=3 {
        table.register_peer(PeerId::new(peer)).unwrap();
        register_global_segment(
            &allocator,
            segment(peer, AllocationAuthority::Manager),
            PoolEpoch::INITIAL,
        );
    }
    Fixture {
        table,
        allocator,
        pending_reservations: Mutex::default(),
    }
}

fn clear_owner(seq: u64) -> FenceOwner {
    FenceOwner::new(PeerId::new(1), RpcSessionId::new(1), RequestSeq::new(seq))
}

// Clears an owner-published key: its Clear fence removes the binding as soon as
// the owner acknowledges it, which a Local binding requires before its slot can
// be released.
fn clear_fenced(table: &SlotTable<METADATA_CAPACITY>, object_id: &ObjectId) {
    let co = clear_owner(9000);
    let mut fence = None;
    let ClearOutcome::FenceRequired { slot_ref } = table
        .clear(object_id, co, |action| {
            let ClearAction::InstallFence(f) = action else {
                panic!("expected InstallFence, got {action:?}");
            };
            fence = Some(f);
        })
        .unwrap()
    else {
        panic!("an owner-published binding must be fenced before removal");
    };
    assert_eq!(
        fence,
        Some(InstallReadFence::new(
            co,
            object_id.clone(),
            slot_ref,
            ReadFenceKind::Remove,
        ))
    );
    let mut action = None;
    assert!(matches!(
        table.acknowledge_read_fence(object_id, co, slot_ref, |a| action = Some(a)),
        Ok(ReadFenceAck::Cleared { .. })
    ));
    // The owner removed its entry when it installed the Clear fence, so there
    // is no fence left to resolve.
    assert_eq!(
        action,
        Some(ReadFenceAction::Drain {
            slot_ref,
            resolve_owner: None,
        })
    );
}

fn release_global(
    table: &Fixture,
    slot_ref: SlotRef,
) -> Result<GlobalReleaseOutcome, SlotTableError> {
    table.finalize_global_release(slot_ref, |reservation| {
        table.allocator.release_reservation(reservation).unwrap();
        Ok(())
    })
}

// Returns the slot's state, reference count, and object ID.
fn slot_state(
    table: &SlotTable<METADATA_CAPACITY>,
    resolved: ResolvedSlot,
) -> (ManagerSlotState, u64, Option<ObjectId>) {
    let slots = table.slot_shards[table.slot_shard_index(resolved.slot_ref().slot_id())]
        .lock()
        .unwrap();
    let entry = slots.get(&resolved.slot_ref().slot_id()).unwrap();
    (entry.state, entry.global_ref_count, entry.object_id.clone())
}

// Returns the object's bound state, reservation state, and retained generation.
fn object_state(
    table: &SlotTable<METADATA_CAPACITY>,
    object_id: &ObjectId,
) -> (bool, bool, Option<usize>) {
    let objects = table.object_shards[table.object_shard_index(object_id)]
        .lock()
        .unwrap();
    (
        objects.objects.contains_key(object_id),
        objects.pending_mutations.contains_key(object_id),
        objects.retained_counts.get(object_id).copied(),
    )
}

fn reader_count(table: &SlotTable<METADATA_CAPACITY>, peer_id: PeerId) -> usize {
    table
        .peer_indexes(peer_id)
        .unwrap()
        .active_readers
        .lock()
        .unwrap()
        .len()
}

fn commit_put_outcome(
    table: &SlotTable<METADATA_CAPACITY>,
    object_id: &ObjectId,
    mutation: MutationId,
    slot_ref: SlotRef,
    metadata: Option<&[u8]>,
    publish_callback: impl FnOnce(LocalPublish),
) -> Result<CommitOutcome, SlotTableError> {
    table.commit_mutation(
        object_id,
        mutation,
        slot_ref,
        None,
        metadata,
        CommitSource::Request,
        |action| {
            let CommitAction::LocalPublish(publish) = action else {
                unreachable!("PUT commit cannot produce an Update action")
            };
            publish_callback(publish);
        },
    )
}

fn commit_object(
    table: &Fixture,
    object_id: &ObjectId,
    mutation: MutationId,
    resolved: ResolvedSlot,
    value_length: u64,
) {
    if resolved.segment_ref().segment_id().allocation_authority() == AllocationAuthority::Manager {
        table.begin_global_put(object_id, mutation, resolved, value_length);
    } else {
        table
            .begin_put_with_slot(object_id.clone(), mutation, resolved, value_length)
            .unwrap();
    }
    table
        .commit_mutation(
            object_id,
            mutation,
            resolved.slot_ref(),
            None,
            None,
            CommitSource::Request,
            |_| {},
        )
        .unwrap();
}

fn install_upsert_generation(
    table: &Fixture,
    object_id: &ObjectId,
    mutation: MutationId,
    resolved: ResolvedSlot,
    value_length: u64,
) -> UpsertAdmission {
    let admission = table
        .begin_upsert(object_id.clone(), mutation, value_length, |_| {})
        .unwrap();
    table.install_slot(object_id, mutation, resolved).unwrap();
    admission
}

fn clear_installed_update(
    table: &Fixture,
    object_id: &ObjectId,
    old: ResolvedSlot,
    hidden: ResolvedSlot,
    request: u64,
) -> MutationId {
    commit_object(table, object_id, owner(1, request), old, 1);
    let mutation = owner(1, request + 1);
    install_upsert_generation(table, object_id, mutation, hidden, 2);
    assert!(matches!(
        table
            .clear(object_id, clear_owner(request + 2), |_| {})
            .unwrap(),
        ClearOutcome::UpdateCancelled { .. }
    ));
    mutation
}

fn commit_update_outcome(
    table: &SlotTable<METADATA_CAPACITY>,
    object_id: &ObjectId,
    mutation: MutationId,
    new_slot: ResolvedSlot,
    base_version: SlotRef,
    metadata: Option<&[u8]>,
) -> CommitOutcome {
    table
        .commit_mutation(
            object_id,
            mutation,
            new_slot.slot_ref(),
            Some(base_version),
            metadata,
            CommitSource::Request,
            |_| {},
        )
        .unwrap()
}

fn peer_has_binding(
    table: &SlotTable<METADATA_CAPACITY>,
    peer_id: PeerId,
    object_id: &ObjectId,
) -> bool {
    table
        .peer_indexes(peer_id)
        .unwrap()
        .bindings
        .lock()
        .unwrap()
        .contains(object_id)
}

fn reserve_global_matching_shard(
    table: &Fixture,
    reference: ResolvedSlot,
    peer: u64,
    same_shard: bool,
) -> ResolvedSlot {
    let reference_shard = table.slot_shard_index(reference.slot_ref().slot_id());
    // Hold skipped reservations until a match is found so the allocator tries
    // a different physical slot each time.
    let mut skipped = Vec::new();
    let selected = loop {
        let candidate = table.reserve_global(peer);
        if (table.slot_shard_index(candidate.slot_ref().slot_id()) == reference_shard) == same_shard
        {
            break candidate;
        }
        skipped.push(candidate.slot_ref());
    };
    for slot_ref in skipped {
        let reservation = table
            .pending_reservations
            .lock()
            .unwrap()
            .remove(&slot_ref)
            .unwrap();
        table.allocator.release_reservation(reservation).unwrap();
    }
    selected
}

// Verifies constructor validation, idempotent peer registration, and rejection
// of PUTs targeting an unregistered peer.
#[test]
fn construction_and_registration_validate_lifecycle() {
    assert!(matches!(
        SlotTable::<METADATA_CAPACITY>::new(0, 1, 1, RETAINED_GENERATION_LIMIT),
        Err(SlotTableError::InvalidShardCount)
    ));
    assert!(matches!(
        SlotTable::<METADATA_CAPACITY>::new(1, 1, 1, 0),
        Err(SlotTableError::InvalidRetainedGenerationLimit)
    ));
    let table = table();
    table.register_peer(PeerId::new(1)).unwrap();
    assert_eq!(
        table.begin_put(
            object(b"unknown"),
            owner(1, 1),
            segment(4, AllocationAuthority::Manager),
            1,
        ),
        Err(SlotTableError::UnknownPeer)
    );
}

// Verifies PUT owners and resolved slots retain every component needed for
// operation ownership and generation-fenced slot identity.
#[test]
fn mutation_id_and_resolved_slot_preserve_exact_identity() {
    let mutation_id = owner(1, 7);
    assert_eq!(mutation_id.peer_id(), PeerId::new(1));
    assert_eq!(mutation_id.session_id, RpcSessionId::new(1));
    assert_eq!(mutation_id.request_seq, RequestSeq::new(7));
    let resolved = slot(2, 3);
    assert_eq!(resolved.slot_ref().slot_id().peer_id(), PeerId::new(2));
    assert_eq!(
        resolved.slot_ref().allocation_serial(),
        AllocationSerial::new(4)
    );
}

// Verifies allocate-first Local PUT and separately installed Global placement
// commit the same canonical slot data, and that only the Local one publishes.
#[test]
fn local_and_preinstalled_puts_commit_the_same_canonical_data() {
    let table = table();
    for (name, resolved, preinstall) in [
        (b"local".as_slice(), slot(1, 1), false),
        (b"global".as_slice(), table.reserve_global(2), true),
    ] {
        let object_id = object(name);
        let put_owner = owner(1, if preinstall { 2 } else { 1 });
        if preinstall {
            table.begin_global_put(&object_id, put_owner, resolved, 32);
        } else {
            table
                .begin_put_with_slot(object_id.clone(), put_owner, resolved, 32)
                .unwrap();
        }
        let events = Mutex::new(Vec::new());
        let outcome = commit_put_outcome(
            &table,
            &object_id,
            put_owner,
            resolved.slot_ref(),
            Some(b"meta"),
            |event| events.lock().unwrap().push(event),
        )
        .unwrap();
        assert!(matches!(
            outcome,
            CommitOutcome::Committed {
                slot_ref,
                value_length: 32,
            } if slot_ref == resolved.slot_ref()
        ));
        if preinstall {
            // A Manager-allocated slot has no local key index to publish into.
            assert!(events.lock().unwrap().is_empty());
        } else {
            assert_eq!(events.lock().unwrap()[0].slot_ref(), resolved.slot_ref());
        }
    }
}

// Verifies object-shard serialization admits exactly one of two concurrent
// writers for the same key.
#[test]
fn concurrent_puts_admit_only_one_writer() {
    let table = Arc::new(table());
    let object_id = object(b"race");
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for request in 1..=2 {
        let table = Arc::clone(&table);
        let object_id = object_id.clone();
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            table.begin_put(
                object_id,
                owner(1, request),
                segment(1, AllocationAuthority::Manager),
                1,
            )
        }));
    }
    barrier.wait();
    let outcomes: Vec<_> = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect();
    assert_eq!(outcomes.iter().filter(|result| result.is_ok()).count(), 1);
    assert_eq!(
        outcomes
            .iter()
            .filter(|result| **result == Err(SlotTableError::KeyAlreadyBound))
            .count(),
        1
    );
}

// Verifies duplicate GET acquisition and completion calls are idempotent and
// do not double-increment or double-decrement the slot reference count.
#[test]
fn get_acquisition_and_completion_are_idempotent() {
    let table = table();
    let object_id = object(b"get");
    let put_owner = owner(1, 1);
    let resolved = slot(2, 5);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 64)
        .unwrap();
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();
    assert_eq!(slot_state(&table, resolved).1, 0);
    assert_eq!(reader_count(&table, PeerId::new(3)), 0);

    let acquired = table
        .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();
    assert_eq!(slot_state(&table, resolved).1, 1);
    assert_eq!(reader_count(&table, PeerId::new(3)), 1);
    assert_eq!(
        table.acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), 63),
        Err(SlotTableError::BufferTooSmall {
            required_length: 64,
        })
    );
    assert_eq!(slot_state(&table, resolved).1, 1);
    assert_eq!(reader_count(&table, PeerId::new(3)), 1);
    assert_eq!(
        table
            .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
            .unwrap(),
        acquired
    );
    assert_eq!(slot_state(&table, resolved).1, 1);
    assert_eq!(reader_count(&table, PeerId::new(3)), 1);
    assert_eq!(
        table.complete(PeerId::new(3), AcquireSeqNum::new(1)),
        Ok(None)
    );
    assert_eq!(slot_state(&table, resolved).1, 0);
    assert_eq!(reader_count(&table, PeerId::new(3)), 0);
    assert_eq!(
        table.complete(PeerId::new(3), AcquireSeqNum::new(1)),
        Ok(None)
    );
    assert_eq!(slot_state(&table, resolved).1, 0);
    assert_eq!(reader_count(&table, PeerId::new(3)), 0);
}

#[test]
fn destination_capacity_is_checked_before_get_acquires_a_reader() {
    for capacity in [0, 63, 64, 65, u64::MAX] {
        let table = table();
        let object_id = object(b"get-capacity");
        let resolved = table.reserve_global(2);
        let put_owner = owner(1, 1);
        let reader = PeerId::new(3);
        let sequence = AcquireSeqNum::new(1);
        table.begin_global_put(&object_id, put_owner, resolved, 64);
        commit_put_outcome(
            &table,
            &object_id,
            put_owner,
            resolved.slot_ref(),
            None,
            |_| {},
        )
        .unwrap();

        let acquired = table.acquire(&object_id, reader, sequence, capacity);
        if capacity < 64 {
            assert_eq!(
                acquired,
                Err(SlotTableError::BufferTooSmall {
                    required_length: 64,
                })
            );
            assert_eq!(slot_state(&table, resolved).1, 0);
            assert_eq!(reader_count(&table, reader), 0);
            assert_eq!(table.complete(reader, sequence), Ok(None));
            // The rejected acquisition did not consume the sequence.
            assert_eq!(
                table.acquire(&object_id, reader, sequence, 64).unwrap(),
                resolved.buffer_ref(64)
            );
        } else {
            assert_eq!(acquired.unwrap(), resolved.buffer_ref(64));
        }
        assert_eq!(slot_state(&table, resolved).1, 1);
        assert_eq!(reader_count(&table, reader), 1);
        assert!(matches!(
            table.clear(&object_id, clear_owner(9001), |_| {}),
            Ok(ClearOutcome::BindingInvalidated {
                release_ready: false,
                ..
            })
        ));
        assert_eq!(
            table.complete(reader, sequence),
            Ok(Some(resolved.slot_ref()))
        );
        assert_eq!(slot_state(&table, resolved).1, 0);
        assert_eq!(reader_count(&table, reader), 0);
    }
}

// Verifies failed allocate-first admission rolls back the losing key's
// reservation and retention while preserving the existing slot owner.
#[test]
fn admission_failure_rolls_back_all_key_state() {
    let table = table();
    let first = object(b"first");
    let second = object(b"second");
    let occupied = slot(2, 10);
    let alternative = slot(2, 11);

    table
        .begin_put_with_slot(first.clone(), owner(1, 1), occupied, 1)
        .unwrap();
    assert_eq!(
        table.begin_put_with_slot(second.clone(), owner(1, 2), occupied, 1),
        Err(SlotTableError::SlotUnavailable)
    );
    assert_eq!(object_state(&table, &second), (false, false, None));
    assert_eq!(
        slot_state(&table, occupied),
        (ManagerSlotState::Writing, 1, Some(first))
    );

    table
        .begin_put_with_slot(second.clone(), owner(1, 2), alternative, 1)
        .unwrap();
    assert_eq!(object_state(&table, &second), (false, true, Some(1)));
}

// Verifies every rejected commit leaves its reservation and writing slot
// untouched, emits no event, and remains recoverable by the valid commit.
#[test]
fn commit_failures_are_atomic_and_recoverable() {
    let resolved = slot(2, 20);
    let valid_owner = owner(1, 1);
    let failures = [
        (
            MutationId::new(PeerId::new(1), RpcSessionId::new(2), RequestSeq::new(1)),
            resolved,
            1,
            None,
            SlotTableError::MutationIdMismatch,
        ),
        (
            owner(1, 2),
            resolved,
            1,
            None,
            SlotTableError::MutationIdMismatch,
        ),
        (
            owner(3, 1),
            resolved,
            1,
            None,
            SlotTableError::MutationIdMismatch,
        ),
        (
            valid_owner,
            ResolvedSlot {
                slot_ref: SlotRef::new(
                    resolved.segment_ref(),
                    resolved.slot_ref().pool_epoch(),
                    AllocationSerial::new(22),
                ),
                ..resolved
            },
            1,
            None,
            SlotTableError::StaleReference,
        ),
        (
            valid_owner,
            ResolvedSlot {
                slot_ref: SlotRef::new(
                    resolved.segment_ref(),
                    resolved.slot_ref().pool_epoch(),
                    AllocationSerial::new(2),
                ),
                ..resolved
            },
            1,
            None,
            SlotTableError::StaleReference,
        ),
        (
            valid_owner,
            ResolvedSlot {
                slot_ref: SlotRef::new(
                    resolved.segment_ref(),
                    PoolEpoch::new(2),
                    resolved.slot_ref().allocation_serial(),
                ),
                ..resolved
            },
            1,
            None,
            SlotTableError::StaleReference,
        ),
        (
            valid_owner,
            resolved,
            1,
            Some([0; METADATA_CAPACITY + 1]),
            SlotTableError::MetadataTooLarge,
        ),
    ];

    for (case, (attempt_owner, attempted_slot, value_length, metadata, expected)) in
        failures.into_iter().enumerate()
    {
        let table = table();
        let object_id = object(format!("commit-{case}").as_bytes());
        table
            .begin_put_with_slot(object_id.clone(), valid_owner, resolved, value_length)
            .unwrap();
        let events = Mutex::new(Vec::new());

        assert!(matches!(
            commit_put_outcome(
                &table,
                &object_id,
                attempt_owner,
                attempted_slot.slot_ref(),
                metadata
                    .as_ref()
                    .map(<[_; METADATA_CAPACITY + 1]>::as_slice),
                |event| events.lock().unwrap().push(event),
            ),
            Err(error) if error == expected
        ));
        assert!(events.lock().unwrap().is_empty());
        assert_eq!(object_state(&table, &object_id), (false, true, Some(1)));
        assert_eq!(
            slot_state(&table, resolved),
            (ManagerSlotState::Writing, 1, Some(object_id.clone()))
        );

        commit_put_outcome(
            &table,
            &object_id,
            valid_owner,
            resolved.slot_ref(),
            None,
            |_| {},
        )
        .unwrap();
    }
}

// Verifies installation errors do not consume the original slotless
// reservation and that duplicate installation is rejected.
#[test]
fn installation_rejections_leave_reservations_recoverable() {
    let table = table();
    let object_id = object(b"install");
    let put_owner = owner(1, 1);
    let usable = table.reserve_global(2);

    assert_eq!(
        table.install_slot(&object_id, put_owner, usable),
        Err(SlotTableError::PutNotFound)
    );
    table
        .begin_put(object_id.clone(), put_owner, usable.segment_ref(), 1)
        .unwrap();
    assert_eq!(
        table.install_slot(&object_id, owner(1, 2), usable),
        Err(SlotTableError::MutationIdMismatch)
    );
    assert_eq!(
        table.install_slot(&object_id, put_owner, table.reserve_global(3)),
        Err(SlotTableError::SegmentMismatch)
    );

    assert_eq!(object_state(&table, &object_id), (false, true, Some(1)));

    table.install_slot(&object_id, put_owner, usable).unwrap();
    assert_eq!(
        table.install_slot(&object_id, put_owner, table.reserve_global(2)),
        Err(SlotTableError::SlotAlreadyAssigned)
    );
}

#[test]
fn local_admission_and_installation_reject_global_slots_without_a_handle() {
    let table = table();
    let object_id = object(b"local-install-global");
    let mutation = owner(1, 1);
    let global = table.reserve_global(2);
    assert_eq!(
        table.begin_put_with_slot(object_id.clone(), mutation, global, 1),
        Err(SlotTableError::SlotUnavailable)
    );
    assert_eq!(object_state(&table, &object_id), (false, false, None));
    table
        .begin_put(object_id.clone(), mutation, global.segment_ref(), 1)
        .unwrap();
    assert_eq!(
        table.install_local_writing_slot(&object_id, mutation, global),
        Err(SlotTableError::SlotUnavailable)
    );
    assert_eq!(
        table.install_slot(&object_id, mutation, global),
        Ok(global.slot_ref())
    );
}

// Verifies absent, slotless, and Writing objects remain invisible to GET;
// commit then exposes all canonical placement fields.
#[test]
fn objects_become_visible_only_after_commit() {
    let table = table();
    let missing = object(b"missing");
    assert_eq!(
        table.acquire(&missing, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX),
        Err(SlotTableError::NotReadable)
    );

    let slotless = object(b"slotless");
    let segment_ref = segment(2, AllocationAuthority::Manager);
    table
        .begin_put(slotless.clone(), owner(1, 1), segment_ref, 1)
        .unwrap();
    assert_eq!(
        table.acquire(&slotless, PeerId::new(3), AcquireSeqNum::new(2), u64::MAX),
        Err(SlotTableError::NotReadable)
    );

    let object_id = object(b"writing");
    let put_owner = owner(1, 2);
    let resolved = slot(2, 40);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 64)
        .unwrap();
    assert_eq!(
        table.acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(3), u64::MAX),
        Err(SlotTableError::NotReadable)
    );

    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();
    let acquired = table
        .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(3), u64::MAX)
        .unwrap();
    assert_eq!(acquired.slot_ref(), resolved.slot_ref());
    assert_eq!(acquired.segment_id(), resolved.segment_ref().segment_id());
    assert_eq!(acquired.offset(), resolved.offset);
    assert_eq!(acquired.length(), 64);
}

// Verifies commit atomically updates the reservation, binding, slot, host
// index, retention record, metadata, and exactly one publication event.
#[test]
fn successful_commit_updates_all_bookkeeping() {
    let table = table();
    let object_id = object(b"bookkeeping");
    let put_owner = owner(1, 1);
    let resolved = slot(2, 50);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 64)
        .unwrap();
    let events = Mutex::new(Vec::new());

    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        Some(b"metadata"),
        |event| events.lock().unwrap().push(event),
    )
    .unwrap();

    assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
    assert_eq!(
        slot_state(&table, resolved),
        (ManagerSlotState::Readable, 0, Some(object_id.clone()))
    );
    let objects = table.object_shards[table.object_shard_index(&object_id)]
        .lock()
        .unwrap();
    let binding = objects.objects.get(&object_id).unwrap();
    assert_eq!(binding.slot_ref, resolved.slot_ref());
    assert_eq!(binding.value_length, 64);
    let metadata = binding.opaque_metadata.as_ref().unwrap();
    assert_eq!(metadata.length, METADATA_CAPACITY);
    assert_eq!(&metadata.bytes[..metadata.length], b"metadata");
    drop(objects);
    assert!(
        table
            .peer_indexes(PeerId::new(2))
            .unwrap()
            .bindings
            .lock()
            .unwrap()
            .contains(&object_id)
    );
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[LocalPublish::new(object_id, resolved.slot_ref(), 64)]
    );
}

// Verifies acquisition sequence identity is isolated by peer and cannot be
// reused for another object by the same peer.
#[test]
fn acquisition_identity_isolated_by_peer_and_object() {
    let table = table();
    let first = object(b"read-first");
    let second = object(b"read-second");
    let first_slot = slot(2, 60);
    let second_slot = slot(2, 61);
    for (object_id, resolved, request) in [(&first, first_slot, 1), (&second, second_slot, 2)] {
        let put_owner = owner(1, request);
        table
            .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
            .unwrap();
        commit_put_outcome(
            &table,
            object_id,
            put_owner,
            resolved.slot_ref(),
            None,
            |_| {},
        )
        .unwrap();
    }

    table
        .acquire(&first, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();
    for capacity in [0, u64::MAX] {
        assert_eq!(
            table.acquire(&second, PeerId::new(3), AcquireSeqNum::new(1), capacity),
            Err(SlotTableError::AcquireSequenceConflict)
        );
    }
    assert_eq!(slot_state(&table, first_slot).1, 1);
    assert_eq!(slot_state(&table, second_slot).1, 0);

    table
        .acquire(&second, PeerId::new(2), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();
    table
        .complete(PeerId::new(3), AcquireSeqNum::new(1))
        .unwrap();
    assert_eq!(slot_state(&table, first_slot).1, 0);
    assert_eq!(slot_state(&table, second_slot).1, 1);
    table
        .complete(PeerId::new(2), AcquireSeqNum::new(1))
        .unwrap();
    assert_eq!(slot_state(&table, second_slot).1, 0);
}

// Verifies slot-shard serialization admits only one of two different keys
// concurrently attempting to claim the same physical slot.
#[test]
fn concurrent_different_keys_admit_only_one_slot_owner() {
    let table = Arc::new(table());
    let resolved = slot(2, 70);
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for request in 1..=2 {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            let object_id = object(format!("slot-race-{request}").as_bytes());
            barrier.wait();
            (
                object_id.clone(),
                table.begin_put_with_slot(object_id, owner(1, request), resolved, 1),
            )
        }));
    }

    barrier.wait();
    let outcomes: Vec<_> = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect();
    assert_eq!(
        outcomes.iter().filter(|(_, result)| result.is_ok()).count(),
        1
    );
    assert_eq!(
        outcomes
            .iter()
            .filter(|(_, result)| *result == Err(SlotTableError::SlotUnavailable))
            .count(),
        1
    );
    for (object_id, result) in outcomes {
        let expected = if result.is_ok() {
            (false, true, Some(1))
        } else {
            (false, false, None)
        };
        assert_eq!(object_state(&table, &object_id), expected);
    }
}

// Verifies concurrent duplicate acquisitions create one reader record and
// increment the slot reference count exactly once.
#[test]
fn concurrent_duplicate_acquisitions_are_idempotent() {
    let table = Arc::new(table());
    let object_id = object(b"concurrent-acquire");
    let resolved = slot(2, 80);
    let put_owner = owner(1, 1);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
        .unwrap();
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();

    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for _ in 0..2 {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        let object_id = object_id.clone();
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            table.acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
        }));
    }
    barrier.wait();
    let outcomes: Vec<_> = threads
        .into_iter()
        .map(|thread| thread.join().unwrap().unwrap())
        .collect();

    assert_eq!(outcomes[0], outcomes[1]);
    assert_eq!(slot_state(&table, resolved).1, 1);
    assert_eq!(reader_count(&table, PeerId::new(3)), 1);
}

// Verifies concurrent duplicate completions remove one reader record and
// decrement the slot reference count exactly once.
#[test]
fn concurrent_duplicate_completions_are_idempotent() {
    let table = Arc::new(table());
    let object_id = object(b"concurrent-complete");
    let resolved = slot(2, 81);
    let put_owner = owner(1, 1);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
        .unwrap();
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();
    table
        .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();

    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for _ in 0..2 {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            table.complete(PeerId::new(3), AcquireSeqNum::new(1))
        }));
    }
    barrier.wait();
    for thread in threads {
        assert_eq!(thread.join().unwrap(), Ok(None));
    }
    assert_eq!(slot_state(&table, resolved).1, 0);
    assert_eq!(reader_count(&table, PeerId::new(3)), 0);
}

// Verifies an acquisition racing commit sees either the unpublished or fully
// published state and never leaves partial publication or excess references.
#[test]
fn acquisition_racing_commit_is_atomic() {
    let table = Arc::new(table());
    let object_id = object(b"commit-acquire-race");
    let resolved = slot(2, 82);
    let put_owner = owner(1, 1);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
        .unwrap();

    let barrier = Arc::new(Barrier::new(3));
    let commit_table = Arc::clone(&table);
    let commit_barrier = Arc::clone(&barrier);
    let commit_object = object_id.clone();
    let commit = std::thread::spawn(move || {
        commit_barrier.wait();
        commit_put_outcome(
            &commit_table,
            &commit_object,
            put_owner,
            resolved.slot_ref(),
            None,
            |_| {},
        )
    });
    let acquire_table = Arc::clone(&table);
    let acquire_barrier = Arc::clone(&barrier);
    let acquire_object = object_id.clone();
    let acquire = std::thread::spawn(move || {
        acquire_barrier.wait();
        acquire_table.acquire(
            &acquire_object,
            PeerId::new(3),
            AcquireSeqNum::new(1),
            u64::MAX,
        )
    });

    barrier.wait();
    commit.join().unwrap().unwrap();
    match acquire.join().unwrap() {
        Ok(acquired) => assert_eq!(acquired.slot_ref(), resolved.slot_ref()),
        Err(SlotTableError::NotReadable) => {
            table
                .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
                .unwrap();
        }
        Err(error) => panic!("unexpected acquire result: {error}"),
    }
    assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
    assert_eq!(
        slot_state(&table, resolved),
        (ManagerSlotState::Readable, 1, Some(object_id.clone()))
    );
    assert_eq!(reader_count(&table, PeerId::new(3)), 1);
}

// Verifies constructor, slot-layout, value, metadata, peer, and existing-key
// boundaries, including exact-capacity success.
#[test]
fn admission_and_commit_boundaries_are_enforced() {
    assert!(matches!(
        SlotTable::<METADATA_CAPACITY>::new(1, 0, 1, RETAINED_GENERATION_LIMIT),
        Err(SlotTableError::InvalidShardCount)
    ));
    assert!(matches!(
        SlotTable::<METADATA_CAPACITY>::new(1, 1, 0, RETAINED_GENERATION_LIMIT),
        Err(SlotTableError::InvalidShardCount)
    ));
    let table = table();
    let zero_capacity = ResolvedSlot {
        capacity: 0,
        ..slot(2, 90)
    };
    assert_eq!(
        table.begin_put_with_slot(object(b"zero"), owner(1, 1), zero_capacity, 1),
        Err(SlotTableError::InvalidSlotLayout)
    );
    let overflow = ResolvedSlot {
        offset: u64::MAX,
        capacity: 1,
        ..slot(2, 91)
    };
    assert_eq!(
        table.begin_put_with_slot(object(b"overflow"), owner(1, 2), overflow, 1),
        Err(SlotTableError::InvalidSlotLayout)
    );

    let oversized_id = object(b"oversized");
    let oversized_owner = owner(1, 3);
    let oversized_slot = slot(2, 91);
    table
        .begin_put_with_slot(
            oversized_id.clone(),
            oversized_owner,
            oversized_slot,
            oversized_slot.capacity + 1,
        )
        .unwrap();
    assert!(matches!(
        commit_put_outcome(
            &table,
            &oversized_id,
            oversized_owner,
            oversized_slot.slot_ref(),
            None,
            |_| {},
        ),
        Err(SlotTableError::ValueTooLarge)
    ));

    let object_id = object(b"exact");
    let resolved = slot(2, 92);
    let put_owner = owner(1, 4);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, resolved.capacity)
        .unwrap();
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        Some(&[0; METADATA_CAPACITY]),
        |_| {},
    )
    .unwrap();
    assert_eq!(
        table.begin_put(object_id.clone(), owner(1, 5), resolved.segment_ref(), 1),
        Err(SlotTableError::KeyAlreadyBound)
    );
    assert_eq!(
        table.begin_put(
            object(b"unknown-writer"),
            owner(4, 1),
            resolved.segment_ref(),
            1,
        ),
        Err(SlotTableError::UnknownPeer)
    );
    assert_eq!(
        table.acquire(&object_id, PeerId::new(4), AcquireSeqNum::new(1), u64::MAX),
        Err(SlotTableError::UnknownPeer)
    );
}

// Verifies idempotent peer registration preserves populated reader and
// hosting indexes rather than replacing them.
#[test]
fn peer_reregistration_preserves_existing_indexes() {
    let table = table();
    let object_id = object(b"reregister");
    let resolved = slot(2, 93);
    let put_owner = owner(1, 1);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
        .unwrap();
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();
    table
        .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();

    table.register_peer(PeerId::new(2)).unwrap();
    table.register_peer(PeerId::new(3)).unwrap();

    assert_eq!(reader_count(&table, PeerId::new(3)), 1);
    assert!(
        table
            .peer_indexes(PeerId::new(2))
            .unwrap()
            .bindings
            .lock()
            .unwrap()
            .contains(&object_id)
    );
}

// Verifies slotless abort releases admission accounting while slotted abort
// preserves retention until release and validates the exact PUT owner.
#[test]
fn abort_put_handles_slotless_and_slotted_reservations() {
    let table = table();
    let slotless = object(b"abort-slotless");
    let put_owner = owner(1, 1);
    table
        .begin_put(
            slotless.clone(),
            put_owner,
            segment(2, AllocationAuthority::Manager),
            1,
        )
        .unwrap();
    assert_eq!(
        table.abort_put(&slotless, owner(1, 2), None, |_| {}),
        Err(SlotTableError::MutationIdMismatch)
    );
    assert_eq!(
        table.abort_put(&slotless, put_owner, None, |_| {}),
        Ok(ClearOutcome::ReservationCancelled {
            slot_ref: None,
            release_ready: false,
        })
    );
    assert_eq!(object_state(&table, &slotless), (false, false, None));

    let slotted = object(b"abort-slotted");
    let resolved = slot(2, 100);
    table
        .begin_put_with_slot(slotted.clone(), put_owner, resolved, 1)
        .unwrap();
    assert_eq!(
        table.abort_put(&slotted, put_owner, Some(resolved.slot_ref()), |_| {}),
        Ok(ClearOutcome::ReservationCancelled {
            slot_ref: Some(resolved.slot_ref()),
            release_ready: true,
        })
    );
    assert_eq!(object_state(&table, &slotted), (false, false, Some(1)));
    assert_eq!(
        slot_state(&table, resolved),
        (ManagerSlotState::Draining, 0, Some(slotted))
    );

    let cleared = object(b"abort-after-clear");
    let cleared_slot = slot(2, 101);
    table
        .begin_put_with_slot(cleared.clone(), put_owner, cleared_slot, 1)
        .unwrap();
    table.clear(&cleared, clear_owner(9002), |_| {}).unwrap();
    assert_eq!(
        table.abort_put(&cleared, put_owner, Some(cleared_slot.slot_ref()), |_| {}),
        Ok(ClearOutcome::ReservationCancelled {
            slot_ref: Some(cleared_slot.slot_ref()),
            release_ready: true,
        })
    );
}

#[test]
fn abort_put_cancels_local_reservations() {
    for allocated in [false, true] {
        let table = table();
        let object_id = object(b"abort-local-reservation");
        let mutation = owner(1, 300);
        let local = slot(2, 300);
        let reference = allocated.then_some(local.slot_ref());
        if allocated {
            table
                .begin_put_with_slot(object_id.clone(), mutation, local, 1)
                .unwrap();
        } else {
            table
                .begin_put(
                    object_id.clone(),
                    mutation,
                    segment(2, AllocationAuthority::NsClient),
                    1,
                )
                .unwrap();
        }
        let before = object_state(&table, &object_id);
        assert_eq!(
            table.abort_put(&object_id, owner(1, 301), reference, |_| {}),
            Err(SlotTableError::MutationIdMismatch)
        );
        if allocated {
            assert_eq!(
                table.abort_put(&object_id, mutation, None, |_| {}),
                Err(SlotTableError::StaleReference)
            );
        }
        assert_eq!(object_state(&table, &object_id), before);
        assert_eq!(
            table.abort_put(&object_id, mutation, reference, |_| {}),
            Ok(ClearOutcome::ReservationCancelled {
                slot_ref: reference,
                release_ready: allocated,
            })
        );
        assert!(!object_state(&table, &object_id).1);
        if allocated {
            assert_eq!(
                slot_state(&table, local),
                (ManagerSlotState::Draining, 0, Some(object_id))
            );
        }
    }
}

#[test]
fn abort_put_acknowledges_cancelled_local_writers() {
    let table = table();
    let object_id = object(b"abort-cancelled-local");
    let mutation = owner(1, 302);
    let local = slot(2, 302);
    table
        .begin_put_with_slot(object_id.clone(), mutation, local, 1)
        .unwrap();
    table.clear(&object_id, clear_owner(9003), |_| {}).unwrap();
    assert_eq!(
        table.abort_put(&object_id, owner(1, 303), Some(local.slot_ref()), |_| {}),
        Err(SlotTableError::PutNotFound)
    );
    assert_eq!(
        slot_state(&table, local),
        (ManagerSlotState::Draining, 1, Some(object_id.clone()))
    );
    assert_eq!(
        table.abort_put(&object_id, mutation, Some(local.slot_ref()), |_| {}),
        Ok(ClearOutcome::ReservationCancelled {
            slot_ref: Some(local.slot_ref()),
            release_ready: true,
        })
    );
    assert_eq!(
        slot_state(&table, local),
        (ManagerSlotState::Draining, 0, Some(object_id))
    );
}

#[test]
fn abort_put_restores_installed_local_update_fence_under_lock() {
    for (local_base, local_new, allocated) in [
        (true, false, false),
        (true, false, true),
        (false, true, true),
    ] {
        let table = table();
        let object_id = object(b"abort-local-update");
        let old = if local_base {
            slot(2, 304)
        } else {
            table.reserve_global(2)
        };
        let hidden = if local_new {
            slot(3, 305)
        } else {
            table.reserve_global(3)
        };
        commit_object(&table, &object_id, owner(1, 304), old, 1);
        let mutation = owner(1, 305);
        table
            .begin_upsert(object_id.clone(), mutation, 2, |_| {})
            .unwrap();
        let fence_owner =
            FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
        if local_base && allocated {
            assert_eq!(
                table.acknowledge_read_fence(&object_id, fence_owner, old.slot_ref(), |_| {}),
                Ok(ReadFenceAck::Update {
                    mutation,
                    commit_parked: false,
                })
            );
        }
        let reference = allocated.then_some(hidden.slot_ref());
        if allocated {
            table.install_slot(&object_id, mutation, hidden).unwrap();
        }
        let mut restored = None;
        assert_eq!(
            table.abort_put(&object_id, mutation, reference, |req| {
                restored = Some(req);
            }),
            Ok(ClearOutcome::UpdateAborted {
                slot_ref: reference,
                release_ready: allocated,
            })
        );
        // Only an already-installed Local fence emits RestoreOld immediately on abort;
        // an in-flight Installing fence defers RestoreOld until ReadFenceInstalled.
        let expected_restore = (local_base && allocated).then(|| {
            ResolveReadFence::new(
                fence_owner,
                object_id.clone(),
                old.slot_ref(),
                FenceResolution::RestoreOld,
            )
        });
        assert_eq!(restored, expected_restore);
        assert_eq!(table.size_query(&object_id), Ok(1));
        assert_eq!(
            slot_state(&table, old),
            (ManagerSlotState::Readable, 0, Some(object_id.clone()))
        );
    }
}

// Verifies size queries expose only committed Readable bindings and do not
// acquire or alter reader references.
#[test]
fn size_query_is_read_only_and_visibility_gated() {
    let table = table();
    let object_id = object(b"size");
    let resolved = slot(2, 102);
    let put_owner = owner(1, 1);
    assert_eq!(
        table.size_query(&object_id),
        Err(SlotTableError::NotReadable)
    );
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 77)
        .unwrap();
    assert_eq!(
        table.size_query(&object_id),
        Err(SlotTableError::NotReadable)
    );
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();
    assert_eq!(table.size_query(&object_id), Ok(77));
    assert_eq!(slot_state(&table, resolved).1, 0);
    assert_eq!(reader_count(&table, PeerId::new(3)), 0);
}

// Verifies CLEAR cancels slotless and installed reservations atomically and
// invokes no invalidation callback for unpublished data.
#[test]
fn clear_cancels_unpublished_reservations() {
    let table = table();
    let events = Mutex::new(Vec::new());
    let slotless = object(b"clear-slotless");
    table
        .begin_put(
            slotless.clone(),
            owner(1, 1),
            segment(2, AllocationAuthority::Manager),
            1,
        )
        .unwrap();
    assert_eq!(
        table.clear(&slotless, clear_owner(101), |action| {
            if let ClearAction::Drain { slot_ref, .. } = action {
                events.lock().unwrap().push(slot_ref);
            }
        }),
        Ok(ClearOutcome::ReservationCancelled {
            slot_ref: None,
            release_ready: false,
        })
    );
    // Slotless cancellation has no writer guard to retain.
    assert_eq!(object_state(&table, &slotless), (false, false, None));
    assert_eq!(
        table.install_slot(&slotless, owner(1, 1), slot(2, 102)),
        Err(SlotTableError::PutNotFound)
    );
    assert_eq!(
        table.abort_put(&slotless, owner(1, 1), None, |_| {}),
        Err(SlotTableError::PutNotFound)
    );
    assert_eq!(object_state(&table, &slotless), (false, false, None));

    let slotted = object(b"clear-slotted");
    let resolved = slot(2, 103);
    table
        .begin_put_with_slot(
            slotted.clone(),
            owner(1, 2),
            resolved,
            resolved.capacity + 1,
        )
        .unwrap();
    assert_eq!(
        table.clear(&slotted, clear_owner(102), |action| {
            if let ClearAction::Drain { slot_ref, .. } = action {
                events.lock().unwrap().push(slot_ref);
            }
        }),
        Ok(ClearOutcome::ReservationCancelled {
            slot_ref: Some(resolved.slot_ref()),
            release_ready: false,
        })
    );
    assert!(matches!(
        table.commit_mutation(
            &slotted,
            owner(1, 2),
            resolved.slot_ref(),
            None,
            Some(&[0; METADATA_CAPACITY + 1]),
            CommitSource::Request,
            |_| {},
        ),
        Ok(CommitOutcome::Cancelled { releasable_slot })
            if releasable_slot == resolved.slot_ref()
    ));
    assert!(events.lock().unwrap().is_empty());
    assert_eq!(
        slot_state(&table, resolved),
        (ManagerSlotState::Draining, 0, Some(slotted.clone()))
    );
    table.authorize_local_release(resolved.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &slotted), (false, false, None));
}

// Verifies an owner-published binding serializes CLEAR behind the read fence,
// preserves existing readers, and orders publication before invalidation.
#[test]
fn clear_invalidates_published_binding_and_drains_readers() {
    let table = table();
    let object_id = object(b"clear-binding");
    let resolved = slot(2, 104);
    let put_owner = owner(1, 1);
    let ordered_events = Mutex::new(Vec::new());
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
        .unwrap();
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| ordered_events.lock().unwrap().push("publish"),
    )
    .unwrap();
    table
        .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();

    // No clear holds the turn yet, so an unsolicited fence ack cannot remove
    // the binding out from under a key that nobody asked to clear.
    assert_eq!(
        table.acknowledge_read_fence(&object_id, clear_owner(500), resolved.slot_ref(), |_| {
            panic!("invalidated without a clear")
        }),
        Err(SlotTableError::FenceNotHeld)
    );

    // The clear asks for the read fence instead of invalidating, because the
    // key is resolvable from the owner's index.
    let co = clear_owner(501);
    let mut fence = None;
    assert_eq!(
        table.clear(&object_id, co, |action| {
            let ClearAction::InstallFence(f) = action else {
                panic!("invalidated before fencing: {action:?}");
            };
            fence = Some(f);
        }),
        Ok(ClearOutcome::FenceRequired {
            slot_ref: resolved.slot_ref(),
        })
    );
    assert_eq!(
        fence,
        Some(InstallReadFence::new(
            co,
            object_id.clone(),
            resolved.slot_ref(),
            ReadFenceKind::Remove,
        ))
    );
    assert_eq!(
        table.clear(&object_id, clear_owner(502), |_| panic!(
            "duplicate clear must not invoke callback"
        )),
        Err(SlotTableError::AlreadyClearing)
    );
    // Still the visible binding: the fence only redirects local resolution.
    assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
    // The owner's acknowledgement removes the binding in the same step.
    assert_eq!(
        table.acknowledge_read_fence(&object_id, co, resolved.slot_ref(), |action| {
            assert_eq!(
                action,
                ReadFenceAction::Drain {
                    slot_ref: resolved.slot_ref(),
                    resolve_owner: None,
                }
            );
            ordered_events.lock().unwrap().push("invalidate");
        }),
        Ok(ReadFenceAck::Cleared {
            release_ready: false
        })
    );
    assert_eq!(
        table.acknowledge_read_fence(&object_id, co, resolved.slot_ref(), |_| {
            panic!("removed twice")
        }),
        Err(SlotTableError::FenceNotHeld)
    );
    assert_eq!(
        ordered_events.lock().unwrap().as_slice(),
        &["publish", "invalidate"]
    );
    assert_eq!(object_state(&table, &object_id), (false, false, Some(1)));
    assert_eq!(
        table.acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(2), u64::MAX),
        Err(SlotTableError::NotReadable)
    );
    assert_eq!(
        table.complete(PeerId::new(3), AcquireSeqNum::new(1)),
        Ok(Some(resolved.slot_ref()))
    );
}

// Verifies Global release waits for readers, reclaims the physical range once,
// and permits reuse only with a fresh allocation serial.
#[test]
fn global_release_reclaims_the_range_after_drain() {
    let table = table();
    let object_id = object(b"global-release");
    let resolved = table.reserve_global(2);
    let put_owner = owner(1, 1);
    table.begin_global_put(&object_id, put_owner, resolved, 1);
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();
    table
        .acquire(&object_id, PeerId::new(3), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();
    table.clear(&object_id, clear_owner(9003), |_| {}).unwrap();
    let mut releases = 0;
    let mut release = |reservation| {
        releases += 1;
        table.allocator.release_reservation(reservation).unwrap();
        Ok::<(), SlotTableError>(())
    };
    assert_eq!(
        table.finalize_global_release(resolved.slot_ref(), &mut release),
        Err(SlotTableError::SlotUnavailable)
    );
    table
        .complete(PeerId::new(3), AcquireSeqNum::new(1))
        .unwrap();

    assert_eq!(
        table.finalize_global_release(resolved.slot_ref(), &mut release),
        Ok(GlobalReleaseOutcome::Released {
            slot_ref: resolved.slot_ref(),
        })
    );
    assert_eq!(object_state(&table, &object_id), (false, false, None));
    assert_eq!(
        table.slot_identity(resolved.slot_ref()),
        Err(SlotTableError::StaleReference)
    );
    assert_eq!(
        table.finalize_global_release(resolved.slot_ref(), &mut release),
        Err(SlotTableError::StaleReference)
    );
    assert_eq!(releases, 1);
    assert_eq!(
        table
            .allocator
            .capacity_snapshot(resolved.segment_ref())
            .unwrap()
            .allocated_slots(),
        0
    );
    {
        let slots = table.slot_shards[table.slot_shard_index(resolved.slot_ref().slot_id())]
            .lock()
            .unwrap();
        assert!(slots.is_empty());
    }
    let reused = table.reserve_global(2);
    assert_eq!(
        (reused.offset, reused.capacity),
        (resolved.offset, resolved.capacity)
    );
    assert!(reused.slot_ref().allocation_serial() > resolved.slot_ref().allocation_serial());
}

#[test]
fn global_release_rejects_local_backing_before_accounting() {
    let table = table();
    let object_id = object(b"global-release-local-backing");
    let resolved = table.reserve_global(2);
    let slot_ref = resolved.slot_ref();
    let put_owner = owner(1, 1);
    table.begin_global_put(&object_id, put_owner, resolved, 1);
    let shard = &table.slot_shards[table.slot_shard_index(slot_ref.slot_id())];
    let _original_backing = {
        let mut slots = shard.lock().unwrap();
        let entry = slots.get_mut(&slot_ref.slot_id()).unwrap();
        std::mem::replace(&mut entry.backing, SlotBacking::Local)
    };
    assert_eq!(
        table.write_failed(
            &object_id,
            put_owner.peer_id(),
            put_owner.session_id,
            slot_ref
        ),
        Err(SlotTableError::SlotUnavailable)
    );
    table
        .abort_put(&object_id, put_owner, Some(slot_ref), |_| {})
        .unwrap();
    shard
        .lock()
        .unwrap()
        .get_mut(&slot_ref.slot_id())
        .unwrap()
        .quarantined = true;
    let capacity_before = table
        .allocator
        .capacity_snapshot(resolved.segment_ref())
        .unwrap();
    assert_eq!(capacity_before.allocated_slots(), 1);

    for retained_count in [Some(1), None] {
        if retained_count.is_none() {
            table.object_shards[table.object_shard_index(&object_id)]
                .lock()
                .unwrap()
                .retained_counts
                .remove(&object_id);
        }
        assert_eq!(
            table.finalize_global_release(slot_ref, |_| -> Result<(), SlotTableError> {
                panic!("invalid backing must never reach the allocator")
            }),
            Err(SlotTableError::SlotUnavailable)
        );
        assert_eq!(
            slot_state(&table, resolved),
            (ManagerSlotState::Draining, 0, Some(object_id.clone()))
        );
        assert_eq!(
            object_state(&table, &object_id),
            (false, false, retained_count)
        );
        {
            let slots = shard.lock().unwrap();
            let entry = slots.get(&slot_ref.slot_id()).unwrap();
            assert!(entry.quarantined);
            assert!(matches!(entry.backing, SlotBacking::Local));
        }
        assert_eq!(
            table
                .allocator
                .capacity_snapshot(resolved.segment_ref())
                .unwrap(),
            capacity_before
        );
    }
}

#[test]
fn release_rejects_invalid_retained_accounting_without_changing_the_slot() {
    for authority in [AllocationAuthority::Manager, AllocationAuthority::NsClient] {
        for retained_count in [None, Some(0)] {
            let table = table();
            let object_id = object(b"release-invalid-retention");
            let put_owner = owner(1, 1);
            let resolved = if authority == AllocationAuthority::Manager {
                let resolved = table.reserve_global(2);
                table.begin_global_put(&object_id, put_owner, resolved, 1);
                resolved
            } else {
                let resolved = slot(2, 105);
                table
                    .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
                    .unwrap();
                resolved
            };
            table
                .abort_put(&object_id, put_owner, Some(resolved.slot_ref()), |_| {})
                .unwrap();
            {
                let mut objects = table.object_shards[table.object_shard_index(&object_id)]
                    .lock()
                    .unwrap();
                match retained_count {
                    Some(count) => {
                        objects.retained_counts.insert(object_id.clone(), count);
                    }
                    None => {
                        objects.retained_counts.remove(&object_id);
                    }
                }
            }

            let result = match authority {
                AllocationAuthority::Manager => {
                    release_global(&table, resolved.slot_ref()).map(|_| ())
                }
                AllocationAuthority::NsClient => table
                    .authorize_local_release(resolved.slot_ref())
                    .map(|_| ()),
            };
            assert_eq!(
                result,
                Err(if retained_count.is_none() {
                    SlotTableError::StaleReference
                } else {
                    SlotTableError::SlotUnavailable
                })
            );
            assert_eq!(
                slot_state(&table, resolved),
                (ManagerSlotState::Draining, 0, Some(object_id.clone()))
            );
            assert_eq!(
                object_state(&table, &object_id),
                (false, false, retained_count)
            );
        }
    }
}

#[test]
fn old_epoch_cannot_release_a_replacement_with_the_same_serial() {
    let table = table();
    let old = table.reserve_global(2);
    let object_id = object(b"epoch-reuse");
    commit_object(&table, &object_id, owner(1, 1), old, 1);
    table.clear(&object_id, clear_owner(9003), |_| {}).unwrap();
    release_global(&table, old.slot_ref()).unwrap();

    let segment = old.segment_ref();
    table.allocator.unregister_segment(segment).unwrap();
    register_global_segment(&table.allocator, segment, PoolEpoch::new(2));
    let current = table.reserve_global(2);
    assert_eq!(old.slot_ref().slot_id(), current.slot_ref().slot_id());
    assert_eq!(old.offset, current.offset);
    commit_object(&table, &object_id, owner(1, 2), current, 1);
    table.clear(&object_id, clear_owner(9004), |_| {}).unwrap();

    assert_eq!(
        table.finalize_global_release(old.slot_ref(), |_| -> Result<(), SlotTableError> {
            panic!("an old epoch cannot authorize a physical release")
        }),
        Err(SlotTableError::StaleReference)
    );
    assert_eq!(
        table
            .allocator
            .capacity_snapshot(segment)
            .unwrap()
            .allocated_slots(),
        1
    );
    release_global(&table, current.slot_ref()).unwrap();
    assert_eq!(
        table
            .allocator
            .capacity_snapshot(segment)
            .unwrap()
            .allocated_slots(),
        0
    );
}

// The owner can reuse a released range with a fresh serial through the
// Manager-authorized Local fallback.
#[test]
fn manager_authorized_local_fallback_accepts_a_new_serial_for_reused_bytes() {
    let table = table();
    let resolved = slot(2, 112);
    let put_owner = owner(2, 1);
    let first = object(b"fallback-first");
    table
        .begin_put_with_slot(first.clone(), put_owner, resolved, 1)
        .unwrap();
    commit_put_outcome(&table, &first, put_owner, resolved.slot_ref(), None, |_| {}).unwrap();
    clear_fenced(&table, &first);
    table.authorize_local_release(resolved.slot_ref()).unwrap();

    let fallback = object(b"fallback-reuse");
    table
        .begin_put(fallback.clone(), put_owner, resolved.segment_ref(), 1)
        .unwrap();
    let reallocated = ResolvedSlot {
        slot_ref: SlotRef::new(
            resolved.segment_ref(),
            resolved.slot_ref().pool_epoch(),
            resolved
                .slot_ref()
                .allocation_serial()
                .checked_next()
                .unwrap(),
        ),
        ..resolved
    };
    assert_eq!(
        table.install_slot(&fallback, put_owner, reallocated),
        Ok(reallocated.slot_ref())
    );
}

// Authorization removes the retired record and refunds the retention charge.
#[test]
fn local_release_authorization_frees_manager_bookkeeping() {
    let table = table();
    let object_id = object(b"local-release");
    let resolved = slot(2, 108);
    let put_owner = owner(1, 1);
    table
        .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
        .unwrap();
    commit_put_outcome(
        &table,
        &object_id,
        put_owner,
        resolved.slot_ref(),
        None,
        |_| {},
    )
    .unwrap();
    clear_fenced(&table, &object_id);
    assert_eq!(
        table.authorize_local_release(resolved.slot_ref()),
        Ok(ReleaseAuthorization::new(resolved.slot_ref()))
    );
    assert_eq!(object_state(&table, &object_id), (false, false, None));
    assert_eq!(
        table.slot_identity(resolved.slot_ref()),
        Err(SlotTableError::StaleReference)
    );
    let next = ResolvedSlot {
        slot_ref: SlotRef::new(
            resolved.segment_ref(),
            resolved.slot_ref().pool_epoch(),
            resolved
                .slot_ref()
                .allocation_serial()
                .checked_next()
                .unwrap(),
        ),
        ..resolved
    };
    let next_object = object(b"local-next");
    table
        .begin_put_with_slot(next_object.clone(), owner(1, 3), next, 1)
        .unwrap();
    assert_eq!(
        slot_state(&table, next),
        (ManagerSlotState::Writing, 1, Some(next_object))
    );
    assert_eq!(
        table.authorize_local_release(resolved.slot_ref()),
        Err(SlotTableError::StaleReference)
    );
}

#[test]
fn local_admission_accepts_distinct_serials_reported_out_of_order() {
    let table = table();
    let lower = slot(2, 40);
    let higher = slot(2, 41);
    table
        .begin_put_with_slot(object(b"first-reported"), owner(2, 1), higher, 1)
        .unwrap();
    table
        .begin_put_with_slot(object(b"second-reported"), owner(2, 2), lower, 1)
        .unwrap();
    for allocation in [lower, higher] {
        assert_eq!(slot_state(&table, allocation).0, ManagerSlotState::Writing);
    }
}

// Verifies a cleared generation keeps its retention charge, a replacement is
// admitted alongside it, the configured limit refuses the next one, and a
// release returns exactly one unit of budget.
#[test]
fn retained_generations_bound_concurrent_draining_occupancies() {
    let table = table();
    let object_id = object(b"retention");
    let first = slot(2, 120);
    let third = slot(2, 122);

    for (request, resolved) in [(1, first), (2, slot(2, 121))] {
        let put_owner = owner(1, request);
        table
            .begin_put_with_slot(object_id.clone(), put_owner, resolved, 1)
            .unwrap();
        commit_put_outcome(
            &table,
            &object_id,
            put_owner,
            resolved.slot_ref(),
            None,
            |_| {},
        )
        .unwrap();
        clear_fenced(&table, &object_id);
        assert_eq!(
            slot_state(&table, resolved),
            (ManagerSlotState::Draining, 0, Some(object_id.clone()))
        );
    }
    let at_limit = (false, false, Some(RETAINED_GENERATION_LIMIT));
    assert_eq!(object_state(&table, &object_id), at_limit);

    assert_eq!(
        table.begin_put_with_slot(object_id.clone(), owner(1, 3), third, 1),
        Err(SlotTableError::RetainedGenerationLimit)
    );
    assert_eq!(object_state(&table, &object_id), at_limit);
    assert!(
        table.slot_shards[table.slot_shard_index(third.slot_ref().slot_id())]
            .lock()
            .unwrap()
            .get(&third.slot_ref().slot_id())
            .is_none()
    );

    table.authorize_local_release(first.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &object_id), (false, false, Some(1)));
    table
        .begin_put_with_slot(object_id.clone(), owner(1, 3), third, 1)
        .unwrap();
    assert_eq!(
        object_state(&table, &object_id),
        (false, true, Some(RETAINED_GENERATION_LIMIT))
    );
}

#[test]
fn upsert_admission_fixes_and_replays_the_absent_put_branch() {
    let table = table();
    let object_id = object(b"upsert-put");
    let mutation = owner(1, 200);
    let resolved = table.reserve_global(2);

    let admitted = table
        .begin_upsert(object_id.clone(), mutation, 17, |_| {})
        .unwrap();
    assert_eq!(admitted.resolved_mode, ResolvedMode::Put);
    assert_eq!(admitted.base_version, None);
    assert!(!admitted.fence_required);
    assert!(!admitted.replayed);
    assert_eq!(
        table.begin_upsert(object_id.clone(), mutation, 18, |_| {}),
        Err(SlotTableError::MutationIdMismatch)
    );

    let replay = table
        .begin_upsert(object_id.clone(), mutation, 17, |_| {})
        .unwrap();
    assert_eq!(replay.resolved_mode, ResolvedMode::Put);
    assert!(replay.replayed);
    assert_eq!(
        table.begin_upsert(object_id.clone(), owner(1, 201), 18, |_| {}),
        Err(SlotTableError::MutationContention)
    );

    table.install_slot(&object_id, mutation, resolved).unwrap();
    assert!(matches!(
        table
            .commit_mutation(
                &object_id,
                mutation,
                resolved.slot_ref(),
                None,
                None,
                CommitSource::Request,
                |_| {},
            )
            .unwrap(),
        CommitOutcome::Committed {
            slot_ref,
            value_length: 17,
        } if slot_ref == resolved.slot_ref()
    ));
    assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
}

#[test]
fn failed_upsert_installation_keeps_placement_retryable() {
    let table = table();
    let occupied_id = object(b"occupied-upsert-slot");
    let occupied = slot(2, 205);
    commit_object(&table, &occupied_id, owner(1, 205), occupied, 1);

    let object_id = object(b"retry-upsert-placement");
    let mutation = owner(1, 206);
    table
        .begin_upsert(object_id.clone(), mutation, 1, |_| {})
        .unwrap();
    assert_eq!(
        table.install_slot(&object_id, mutation, occupied),
        Err(SlotTableError::SlotUnavailable)
    );

    let replacement = table.reserve_global(3);
    assert_eq!(
        table.install_slot(&object_id, mutation, replacement),
        Ok(replacement.slot_ref())
    );
}

#[test]
fn writing_upsert_replay_returns_original_buffer() {
    let table = table();
    let object_id = object(b"upsert-writing-replay");
    let old = table.reserve_global(2);
    let hidden = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 207), old, 1);
    let mutation = owner(1, 208);
    install_upsert_generation(&table, &object_id, mutation, hidden, 23);

    let replay = table
        .begin_upsert(object_id, mutation, 23, |_| {
            panic!("replay must not enqueue another fence")
        })
        .unwrap();
    let buffer = replay.buffer.expect("Writing replay returns its buffer");
    assert_eq!(buffer.slot_ref(), hidden.slot_ref());
    assert_eq!(buffer.length(), 23);
}

#[test]
fn upsert_update_keeps_old_visible_until_atomic_global_swap() {
    let table = table();
    let object_id = object(b"upsert-global");
    let old = table.reserve_global(2);
    let new = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 210), old, 11);
    table
        .acquire(&object_id, PeerId::new(1), AcquireSeqNum::new(1), u64::MAX)
        .unwrap();

    let mutation = owner(1, 211);
    let admission = install_upsert_generation(&table, &object_id, mutation, new, 23);
    assert_eq!(admission.resolved_mode, ResolvedMode::Update);
    assert_eq!(admission.base_version, Some(old.slot_ref()));
    assert!(!admission.fence_required);
    assert_eq!(
        table
            .acquire(&object_id, PeerId::new(1), AcquireSeqNum::new(2), u64::MAX)
            .unwrap()
            .slot_ref(),
        old.slot_ref()
    );

    let action = Mutex::new(None);
    let outcome = table
        .commit_mutation(
            &object_id,
            mutation,
            new.slot_ref(),
            Some(old.slot_ref()),
            Some(b"new"),
            CommitSource::Request,
            |event| *action.lock().unwrap() = Some(event),
        )
        .unwrap();
    let CommitOutcome::UpdateCommitted {
        slot_ref,
        value_length: 23,
    } = outcome
    else {
        panic!("global update must commit");
    };
    assert_eq!(slot_ref, new.slot_ref());
    let Some(CommitAction::UpdateVisibility {
        publish,
        old_slot_ref,
        old_authority,
        old_fence_owner,
        old_release_ready,
    }) = action.lock().unwrap().take()
    else {
        panic!("global update must queue visibility");
    };
    assert!(!old_release_ready);
    assert_eq!(old_authority, AllocationAuthority::Manager);
    assert!(old_fence_owner.is_none());
    assert!(publish.is_none());
    assert_eq!(old_slot_ref, old.slot_ref());
    assert_eq!(
        table
            .acquire(&object_id, PeerId::new(1), AcquireSeqNum::new(3), u64::MAX)
            .unwrap()
            .slot_ref(),
        new.slot_ref()
    );
    assert_eq!(
        slot_state(&table, old),
        (ManagerSlotState::Draining, 2, Some(object_id.clone()))
    );
    assert_eq!(
        slot_state(&table, new),
        (ManagerSlotState::Readable, 1, Some(object_id.clone()))
    );

    assert_eq!(
        table.complete(PeerId::new(1), AcquireSeqNum::new(1)),
        Ok(None)
    );
    assert_eq!(
        table.complete(PeerId::new(1), AcquireSeqNum::new(2)),
        Ok(Some(old.slot_ref()))
    );
    assert_eq!(object_state(&table, &object_id), (true, false, Some(2)));
    release_global(&table, old.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
}

#[test]
fn local_update_waits_for_the_exact_old_read_fence() {
    let table = table();
    let object_id = object(b"upsert-local-fence");
    let old = slot(2, 220);
    let new = slot(3, 221);
    commit_object(&table, &object_id, owner(1, 220), old, 1);
    let mutation = owner(1, 221);
    let fences = Mutex::new(Vec::new());
    let admission = table
        .begin_upsert(object_id.clone(), mutation, 2, |fence| {
            fences.lock().unwrap().push(fence)
        })
        .unwrap();
    table.install_slot(&object_id, mutation, new).unwrap();
    assert!(admission.fence_required);
    assert_eq!(admission.base_version, Some(old.slot_ref()));
    assert_eq!(fences.lock().unwrap().len(), 1);
    assert_eq!(fences.lock().unwrap()[0].object_id(), &object_id);
    assert_eq!(fences.lock().unwrap()[0].slot_ref(), old.slot_ref());
    assert_eq!(
        fences.lock().unwrap()[0].fence_owner(),
        FenceOwner::new(PeerId::new(1), RpcSessionId::new(1), RequestSeq::new(221))
    );

    let commit = || {
        table.commit_mutation(
            &object_id,
            mutation,
            new.slot_ref(),
            Some(old.slot_ref()),
            None,
            CommitSource::Request,
            |_| {},
        )
    };
    assert!(matches!(commit(), Ok(CommitOutcome::FencePending)));
    let fence_owner = FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
    assert_eq!(
        table.acknowledge_read_fence(&object_id, fence_owner, new.slot_ref(), |_| {}),
        Err(SlotTableError::StaleReference)
    );
    assert_eq!(commit(), Err(SlotTableError::MutationContention));
    assert_eq!(
        table.abort_put(&object_id, mutation, Some(new.slot_ref()), |_| {}),
        Err(SlotTableError::SlotUnavailable)
    );
    assert_eq!(
        table.acknowledge_read_fence(&object_id, fence_owner, old.slot_ref(), |_| {}),
        Ok(ReadFenceAck::Update {
            mutation,
            commit_parked: true,
        })
    );
    assert_eq!(
        table.acknowledge_read_fence(&object_id, fence_owner, old.slot_ref(), |_| {}),
        Ok(ReadFenceAck::Update {
            mutation,
            commit_parked: false,
        })
    );
    assert!(matches!(
        table.commit_mutation(
            &object_id,
            mutation,
            new.slot_ref(),
            Some(old.slot_ref()),
            None,
            CommitSource::Parked,
            |_| {},
        ),
        Ok(CommitOutcome::UpdateCommitted { .. })
    ));
}

#[test]
fn local_update_publishes_new_binding_and_moves_reverse_binding() {
    let table = table();
    let object_id = object(b"upsert-local-publish");
    let old = slot(2, 222);
    let new = slot(3, 223);
    commit_object(&table, &object_id, owner(1, 222), old, 1);
    let mutation = owner(1, 223);
    install_upsert_generation(&table, &object_id, mutation, new, 2);
    let fence_owner = FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
    assert_eq!(
        table.acknowledge_read_fence(&object_id, fence_owner, old.slot_ref(), |_| {}),
        Ok(ReadFenceAck::Update {
            mutation,
            commit_parked: false,
        })
    );

    let action = Mutex::new(None);
    let CommitOutcome::UpdateCommitted {
        slot_ref,
        value_length: 2,
    } = table
        .commit_mutation(
            &object_id,
            mutation,
            new.slot_ref(),
            Some(old.slot_ref()),
            None,
            CommitSource::Request,
            |event| *action.lock().unwrap() = Some(event),
        )
        .unwrap()
    else {
        panic!("fenced local update must commit");
    };
    assert_eq!(slot_ref, new.slot_ref());
    let Some(CommitAction::UpdateVisibility {
        publish,
        old_authority,
        old_fence_owner,
        old_release_ready,
        ..
    }) = action.lock().unwrap().take()
    else {
        panic!("local update must queue visibility");
    };
    assert!(old_release_ready);
    assert_eq!(old_authority, AllocationAuthority::NsClient);
    assert_eq!(old_fence_owner, Some(fence_owner));
    assert_eq!(publish.unwrap().slot_ref(), new.slot_ref());
    assert!(!peer_has_binding(&table, PeerId::new(2), &object_id));
    assert!(peer_has_binding(&table, PeerId::new(3), &object_id));

    // The new Local binding needs its own read fence before it can be cleared.
    let co = clear_owner(224);
    let mut fence = None;
    assert_eq!(
        table.clear(&object_id, co, |action| {
            let ClearAction::InstallFence(f) = action else {
                panic!("Local clear must fence first: {action:?}");
            };
            fence = Some(f);
        }),
        Ok(ClearOutcome::FenceRequired {
            slot_ref: new.slot_ref(),
        })
    );
    assert_eq!(
        fence,
        Some(InstallReadFence::new(
            co,
            object_id,
            new.slot_ref(),
            ReadFenceKind::Remove,
        ))
    );
}

#[test]
fn clear_before_update_swap_cancels_new_and_invalidates_old() {
    let table = table();
    let object_id = object(b"upsert-clear-before");
    let old = table.reserve_global(2);
    let new = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 230), old, 1);
    let mutation = owner(1, 231);
    install_upsert_generation(&table, &object_id, mutation, new, 2);

    let events = Mutex::new(Vec::new());
    assert!(matches!(
        table.clear(&object_id, clear_owner(232), |action| {
            let ClearAction::Drain {
                slot_ref,
                authority: AllocationAuthority::Manager,
                resolve_owner: None,
            } = action
            else {
                panic!("expected Global Drain, got {action:?}");
            };
            events.lock().unwrap().push(slot_ref);
        }),
        Ok(ClearOutcome::UpdateCancelled {
            slot_ref: Some(new_slot_ref),
            binding: BindingClearOutcome::BindingInvalidated {
                slot_ref: old_slot_ref,
                release_ready: true,
                resolve_fence_owner: None,
            },
            ..
        }) if new_slot_ref == new.slot_ref() && old_slot_ref == old.slot_ref()
    ));
    assert_eq!(events.lock().unwrap()[0], old.slot_ref());
    assert!(matches!(
        commit_update_outcome(&table, &object_id, mutation, new, old.slot_ref(), None),
        CommitOutcome::Cancelled {
            releasable_slot,
        } if releasable_slot == new.slot_ref()
    ));
    assert_eq!(
        slot_state(&table, new),
        (ManagerSlotState::Draining, 0, Some(object_id.clone()))
    );
    release_global(&table, old.slot_ref()).unwrap();
    release_global(&table, new.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &object_id), (false, false, None));
}

#[test]
fn clear_releases_key_ownership_before_writer_acknowledges_cancellation() {
    let table = table_with_retained_limit(3);
    let object_id = object(b"upsert-clear-unblocks-key");
    let old = table.reserve_global(2);
    let hidden = table.reserve_global(3);
    let cancelled = clear_installed_update(&table, &object_id, old, hidden, 233);

    // Retained occupancies still consume two units, but mutation ownership no
    // longer blocks admission of a replacement generation.
    assert_eq!(object_state(&table, &object_id), (false, false, Some(2)));
    let replacement = owner(1, 235);
    assert_eq!(
        table
            .begin_upsert(object_id.clone(), replacement, 3, |_| {})
            .unwrap()
            .resolved_mode,
        ResolvedMode::Put
    );

    table
        .abort_put(&object_id, replacement, None, |_| {})
        .unwrap();
    assert!(matches!(
        table
            .commit_mutation(
                &object_id,
                cancelled,
                hidden.slot_ref(),
                Some(old.slot_ref()),
                None,
                CommitSource::Request,
                |_| {},
            )
            .unwrap(),
        CommitOutcome::Cancelled { releasable_slot }
            if releasable_slot == hidden.slot_ref()
    ));
    release_global(&table, old.slot_ref()).unwrap();
    release_global(&table, hidden.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &object_id), (false, false, None));
}

#[test]
fn cancelled_commit_precedes_payload_shape_validation() {
    let table = table();
    let object_id = object(b"upsert-cancelled-commit-precedence");
    let old = table.reserve_global(2);
    let hidden = table.reserve_global(3);
    let cancelled = clear_installed_update(&table, &object_id, old, hidden, 235);

    // An Update normally requires base_version, but cancellation must consume
    // the retained writer guard before validating that payload shape.
    assert!(matches!(
        table
            .commit_mutation(
                &object_id,
                cancelled,
                hidden.slot_ref(),
                None,
                None,
                CommitSource::Request,
                |_| {},
            )
            .unwrap(),
        CommitOutcome::Cancelled { releasable_slot }
            if releasable_slot == hidden.slot_ref()
    ));
    release_global(&table, old.slot_ref()).unwrap();
    release_global(&table, hidden.slot_ref()).unwrap();
}

#[test]
fn rejected_update_clear_rolls_back_hidden_cancellation() {
    let table = table();
    let object_id = object(b"upsert-clear-rollback");
    let old = table.reserve_global(2);
    let hidden = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 237), old, 1);
    let mutation = owner(1, 238);
    install_upsert_generation(&table, &object_id, mutation, hidden, 2);

    // Given a visible host that becomes fenced after Update admission, force
    // visible-binding invalidation to fail after hidden cancellation starts.
    let old_owner = table.peer_indexes(PeerId::new(2)).unwrap();
    old_owner.detached.store(true, Ordering::Release);
    assert_eq!(
        table.clear(&object_id, clear_owner(239), |_| panic!(
            "rejected clear must not invalidate"
        )),
        Err(SlotTableError::PeerDetached)
    );

    // The rejected CLEAR restores every hidden and visible relationship.
    assert_eq!(object_state(&table, &object_id), (true, true, Some(2)));
    assert_eq!(
        slot_state(&table, old),
        (ManagerSlotState::Readable, 0, Some(object_id.clone()))
    );
    assert_eq!(
        slot_state(&table, hidden),
        (ManagerSlotState::Writing, 1, Some(object_id))
    );
}

#[test]
fn clear_takes_over_an_updates_old_local_fence() {
    let table = table();
    let object_id = object(b"upsert-local-clear");
    let old = slot(2, 235);
    let new = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 235), old, 1);
    let mutation = owner(1, 236);
    let update_owner = FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
    let admission = install_upsert_generation(&table, &object_id, mutation, new, 2);
    assert!(admission.fence_required);

    // Clear takes over the in-flight Update fence rather than installing a second one.
    let mut clear_action = None;
    assert!(matches!(
        table
            .clear(&object_id, clear_owner(237), |a| clear_action = Some(a))
            .unwrap(),
        ClearOutcome::UpdateCancelled {
            slot_ref: Some(new_slot_ref),
            binding: BindingClearOutcome::FenceTakenOver {
                slot_ref: old_slot_ref,
                fence_owner,
            },
            ..
        } if new_slot_ref == new.slot_ref()
            && old_slot_ref == old.slot_ref()
            && fence_owner == update_owner
    ));
    assert_eq!(
        clear_action,
        Some(ClearAction::TakeOverFence {
            slot_ref: old.slot_ref(),
        })
    );
    // The ack removes the binding; the taken-over Update fence still holds
    // the owner's entry, so the drain must resolve it with RemoveOld.
    let mut action = None;
    assert_eq!(
        table.acknowledge_read_fence(&object_id, update_owner, old.slot_ref(), |a| {
            action = Some(a)
        }),
        Ok(ReadFenceAck::Cleared {
            release_ready: true
        })
    );
    assert_eq!(
        action,
        Some(ReadFenceAction::Drain {
            slot_ref: old.slot_ref(),
            resolve_owner: Some(update_owner),
        })
    );
    assert!(matches!(
        commit_update_outcome(&table, &object_id, mutation, new, old.slot_ref(), None),
        CommitOutcome::Cancelled {
            releasable_slot,
        } if releasable_slot == new.slot_ref()
    ));
    table.authorize_local_release(old.slot_ref()).unwrap();
    release_global(&table, new.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &object_id), (false, false, None));
}

#[test]
fn slotless_update_clear_releases_charge_and_key_ownership() {
    let table = table();
    let object_id = object(b"upsert-slotless-clear");
    let old = table.reserve_global(2);
    commit_object(&table, &object_id, owner(1, 240), old, 1);
    let mutation = owner(1, 241);
    let admission = table
        .begin_upsert(object_id.clone(), mutation, 2, |_| {})
        .unwrap();
    assert_eq!(admission.resolved_mode, ResolvedMode::Update);
    assert_eq!(object_state(&table, &object_id), (true, true, Some(2)));

    assert!(matches!(
        table.clear(&object_id, clear_owner(241), |_| {}).unwrap(),
        ClearOutcome::UpdateCancelled {
            slot_ref: None,
            binding: BindingClearOutcome::BindingInvalidated { .. },
            ..
        }
    ));
    assert_eq!(object_state(&table, &object_id), (false, false, Some(1)));
    let replacement = owner(1, 242);
    let admission = table
        .begin_upsert(object_id.clone(), replacement, 2, |_| {})
        .unwrap();
    assert_eq!(admission.resolved_mode, ResolvedMode::Put);
    table
        .abort_put(&object_id, replacement, None, |_| {})
        .unwrap();
    release_global(&table, old.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &object_id), (false, false, None));
}

#[test]
fn clear_after_update_swap_targets_the_new_binding() {
    let table = table();
    let object_id = object(b"upsert-clear-after");
    let old = table.reserve_global(2);
    let new = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 250), old, 1);
    let mutation = owner(1, 251);
    install_upsert_generation(&table, &object_id, mutation, new, 2);
    let order = Mutex::new(Vec::new());
    assert!(matches!(
        table
            .commit_mutation(
                &object_id,
                mutation,
                new.slot_ref(),
                Some(old.slot_ref()),
                None,
                CommitSource::Request,
                |action| {
                    assert!(matches!(action, CommitAction::UpdateVisibility { .. }));
                    order.lock().unwrap().push("visibility");
                },
            )
            .unwrap(),
        CommitOutcome::UpdateCommitted { .. }
    ));
    assert_eq!(object_state(&table, &object_id), (true, false, Some(2)));
    assert_eq!(
        table.abort_put(&object_id, mutation, None, |_| {}),
        Err(SlotTableError::PutNotFound)
    );
    assert_eq!(
        table
            .clear(&object_id, clear_owner(250), |_| order
                .lock()
                .unwrap()
                .push("clear"))
            .unwrap(),
        ClearOutcome::BindingInvalidated {
            slot_ref: new.slot_ref(),
            release_ready: true,
            resolve_fence_owner: None,
        }
    );
    assert_eq!(order.lock().unwrap().as_slice(), &["visibility", "clear"]);
    release_global(&table, old.slot_ref()).unwrap();
    release_global(&table, new.slot_ref()).unwrap();
    assert_eq!(object_state(&table, &object_id), (false, false, None));
}

#[test]
fn update_base_mismatch_retires_new_without_touching_old() {
    for local_base in [false, true] {
        let table = table();
        let object_id = object(if local_base {
            b"upsert-cas-local"
        } else {
            b"upsert-cas-global"
        });
        let old = if local_base {
            slot(2, 260)
        } else {
            table.reserve_global(2)
        };
        let new = table.reserve_global(3);
        commit_object(&table, &object_id, owner(1, 260), old, 7);
        let mutation = owner(1, 261);
        install_upsert_generation(&table, &object_id, mutation, new, 9);
        let fence_owner =
            FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
        if local_base {
            assert_eq!(
                table.acknowledge_read_fence(&object_id, fence_owner, old.slot_ref(), |_| {}),
                Ok(ReadFenceAck::Update {
                    mutation,
                    commit_parked: false,
                })
            );
        }

        // An installed Local fence emits RestoreOld under the shard lock on mismatch.
        let wrong_base = table.reserve_global(2).slot_ref();
        let mut restored = None;
        let outcome = table
            .commit_mutation(
                &object_id,
                mutation,
                new.slot_ref(),
                Some(wrong_base),
                None,
                CommitSource::Request,
                |action| {
                    let CommitAction::RestoreOldFence(request) = action else {
                        panic!("mismatch may only emit RestoreOldFence");
                    };
                    restored = Some(request);
                },
            )
            .unwrap();
        assert_eq!(
            outcome,
            CommitOutcome::BaseVersionMismatch {
                releasable_slot: new.slot_ref(),
            }
        );
        let expected_restore = local_base.then(|| {
            ResolveReadFence::new(
                fence_owner,
                object_id.clone(),
                old.slot_ref(),
                FenceResolution::RestoreOld,
            )
        });
        assert_eq!(restored, expected_restore);
        assert_eq!(table.size_query(&object_id), Ok(7));
        assert_eq!(
            slot_state(&table, old),
            (ManagerSlotState::Readable, 0, Some(object_id.clone()))
        );
        assert_eq!(
            slot_state(&table, new),
            (ManagerSlotState::Draining, 0, Some(object_id.clone()))
        );
        release_global(&table, new.slot_ref()).unwrap();
        assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
    }
}

#[test]
fn local_update_abort_resolves_only_after_fence_install_is_queued() {
    let table = table();
    let object_id = object(b"upsert-local-fence-order");
    let old = slot(2, 268);
    let hidden = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 268), old, 1);
    let mutation = owner(1, 269);
    let update_owner = FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
    let order = Mutex::new(Vec::new());
    table
        .begin_upsert(object_id.clone(), mutation, 2, |_| {
            order.lock().unwrap().push("install")
        })
        .unwrap();
    table.install_slot(&object_id, mutation, hidden).unwrap();

    // Aborting while InstallReadFence is still in flight defers RestoreOld until ReadFenceInstalled.
    assert_eq!(
        table
            .abort_put(&object_id, mutation, Some(hidden.slot_ref()), |_| {
                panic!("in-flight fence must not emit RestoreOld before ReadFenceInstalled");
            })
            .unwrap(),
        ClearOutcome::UpdateAborted {
            slot_ref: Some(hidden.slot_ref()),
            release_ready: true,
        }
    );
    let mut restored = None;
    assert_eq!(
        table
            .acknowledge_read_fence(&object_id, update_owner, old.slot_ref(), |action| {
                let ReadFenceAction::Restore(request) = action else {
                    panic!("expected RestoreOld, got {action:?}");
                };
                order.lock().unwrap().push("resolve");
                restored = Some(request);
            },)
            .unwrap(),
        ReadFenceAck::Restored
    );
    assert_eq!(
        restored,
        Some(ResolveReadFence::new(
            update_owner,
            object_id,
            old.slot_ref(),
            FenceResolution::RestoreOld,
        ))
    );
    assert_eq!(order.lock().unwrap().as_slice(), &["install", "resolve"]);
}

#[test]
fn update_abort_retires_only_the_hidden_generation() {
    for local_base in [false, true] {
        let table = table();
        let object_id = object(if local_base {
            b"upsert-abort-local"
        } else {
            b"upsert-abort-global"
        });
        let old = if local_base {
            slot(2, 270)
        } else {
            table.reserve_global(2)
        };
        let new = table.reserve_global(3);
        commit_object(&table, &object_id, owner(1, 270), old, 5);
        let mutation = owner(1, 271);
        install_upsert_generation(&table, &object_id, mutation, new, 6);
        let fence_owner =
            FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
        if local_base {
            assert_eq!(
                table.acknowledge_read_fence(&object_id, fence_owner, old.slot_ref(), |_| {}),
                Ok(ReadFenceAck::Update {
                    mutation,
                    commit_parked: false,
                })
            );
        }

        // An installed Local base emits RestoreOld under the shard lock on abort.
        let mut restored = None;
        assert_eq!(
            table.abort_put(&object_id, mutation, Some(new.slot_ref()), |req| {
                restored = Some(req);
            }),
            Ok(ClearOutcome::UpdateAborted {
                slot_ref: Some(new.slot_ref()),
                release_ready: true,
            })
        );
        let expected_restore = local_base.then(|| {
            ResolveReadFence::new(
                fence_owner,
                object_id.clone(),
                old.slot_ref(),
                FenceResolution::RestoreOld,
            )
        });
        assert_eq!(restored, expected_restore);
        assert_eq!(table.size_query(&object_id), Ok(5));
        release_global(&table, new.slot_ref()).unwrap();
        assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
    }
}

#[test]
fn write_failed_validates_writer_and_exact_global_destination_before_quarantine() {
    let table = table();
    let object_id = object(b"failed-validation");
    let mutation = owner(1, 1);
    let destination = table.reserve_global(2);
    install_upsert_generation(&table, &object_id, mutation, destination, 1);
    let stale_serial = SlotRef::new(
        destination.segment_ref(),
        destination.slot_ref().pool_epoch(),
        AllocationSerial::new(2),
    );
    let stale_epoch = SlotRef::new(
        destination.segment_ref(),
        PoolEpoch::new(2),
        destination.slot_ref().allocation_serial(),
    );
    for (peer, session, slot_ref, expected) in [
        (
            2,
            1,
            destination.slot_ref(),
            SlotTableError::MutationIdMismatch,
        ),
        (
            1,
            2,
            destination.slot_ref(),
            SlotTableError::MutationIdMismatch,
        ),
        (1, 1, stale_serial, SlotTableError::StaleReference),
        (1, 1, stale_epoch, SlotTableError::StaleReference),
        (
            1,
            1,
            table.reserve_global(2).slot_ref(),
            SlotTableError::StaleReference,
        ),
    ] {
        assert_eq!(
            table.write_failed(
                &object_id,
                PeerId::new(peer),
                RpcSessionId::new(session),
                slot_ref,
            ),
            Err(expected)
        );
        assert_eq!(
            slot_state(&table, destination),
            (ManagerSlotState::Writing, 1, Some(object_id.clone()))
        );
    }

    let local_object = object(b"failed-local");
    let local = slot(2, 302);
    table
        .begin_put_with_slot(local_object.clone(), owner(1, 2), local, 1)
        .unwrap();
    assert_eq!(
        table.write_failed(
            &local_object,
            PeerId::new(1),
            RpcSessionId::new(1),
            local.slot_ref(),
        ),
        Err(SlotTableError::SlotUnavailable)
    );
    assert_eq!(
        slot_state(&table, local),
        (ManagerSlotState::Writing, 1, Some(local_object))
    );
}

#[test]
fn write_failed_revalidates_a_snapshot_after_slot_reuse() {
    let table = table();
    let old_object = object(b"failed-snapshot-old");
    let destination = table.reserve_global(2);
    let mutation = owner(1, 1);
    install_upsert_generation(&table, &old_object, mutation, destination, 1);
    let (segment_ref, snapshot_object) = table.slot_identity(destination.slot_ref()).unwrap();
    assert_eq!(segment_ref, destination.segment_ref());
    assert_eq!(snapshot_object, old_object);

    table
        .abort_put(&old_object, mutation, Some(destination.slot_ref()), |_| {})
        .unwrap();
    assert_eq!(
        release_global(&table, destination.slot_ref()),
        Ok(GlobalReleaseOutcome::Released {
            slot_ref: destination.slot_ref()
        })
    );
    let replacement = table.reserve_global(2);
    assert_eq!(replacement.offset, destination.offset);
    assert!(
        replacement.slot_ref().allocation_serial() > destination.slot_ref().allocation_serial()
    );
    let new_object = object(b"failed-snapshot-new");
    install_upsert_generation(&table, &new_object, owner(1, 2), replacement, 1);

    for slot_ref in [destination.slot_ref(), replacement.slot_ref()] {
        assert_eq!(
            table.write_failed(
                &snapshot_object,
                PeerId::new(1),
                RpcSessionId::new(1),
                slot_ref,
            ),
            Err(SlotTableError::StaleReference)
        );
    }
    assert_eq!(
        table.slot_identity(replacement.slot_ref()),
        Ok((segment_ref, new_object.clone()))
    );
    assert_eq!(
        slot_state(&table, replacement),
        (ManagerSlotState::Writing, 1, Some(new_object))
    );
}

#[test]
fn failed_write_waits_for_abort_then_retires_without_reusing_the_slot() {
    let table = table_with_retained_limit(1);
    let object_id = object(b"failed-abort");
    let destination = table.reserve_global(2);
    let mutation = owner(1, 1);
    install_upsert_generation(&table, &object_id, mutation, destination, 1);
    assert!(
        table
            .write_failed(
                &object_id,
                PeerId::new(1),
                RpcSessionId::new(1),
                destination.slot_ref(),
            )
            .unwrap()
    );
    assert!(
        !table
            .write_failed(
                &object_id,
                PeerId::new(1),
                RpcSessionId::new(1),
                destination.slot_ref(),
            )
            .unwrap()
    );
    assert_eq!(
        slot_state(&table, destination),
        (ManagerSlotState::Draining, 1, Some(object_id.clone()))
    );
    assert_eq!(
        release_global(&table, destination.slot_ref()),
        Err(SlotTableError::SlotUnavailable)
    );
    assert!(matches!(
        table.commit_mutation(
            &object_id,
            mutation,
            destination.slot_ref(),
            None,
            None,
            CommitSource::Request,
            |_| {}
        ),
        Err(SlotTableError::SlotUnavailable)
    ));
    table
        .abort_put(&object_id, mutation, Some(destination.slot_ref()), |_| {})
        .unwrap();
    assert_eq!(
        release_global(&table, destination.slot_ref()),
        Ok(GlobalReleaseOutcome::Retired {
            slot_ref: destination.slot_ref()
        })
    );
    assert_eq!(
        slot_state(&table, destination),
        (ManagerSlotState::Retired, 0, None)
    );
    assert!(
        table
            .write_failed(
                &object_id,
                PeerId::new(1),
                RpcSessionId::new(1),
                destination.slot_ref(),
            )
            .is_err()
    );
    assert_eq!(object_state(&table, &object_id), (false, false, None));
    // The per-key admission can be reused even though its old physical slot cannot.
    install_upsert_generation(&table, &object_id, owner(1, 2), table.reserve_global(2), 1);
}

#[test]
fn write_failed_accepts_cleared_writer_without_touching_new_mutation() {
    let table = table();
    let object_id = object(b"failed-cleared-writer");
    let old = table.reserve_global(2);
    let old_mutation = owner(1, 1);
    install_upsert_generation(&table, &object_id, old_mutation, old, 1);
    table.clear(&object_id, clear_owner(9003), |_| {}).unwrap();
    let new = table.reserve_global(3);
    install_upsert_generation(&table, &object_id, owner(3, 2), new, 2);

    table
        .write_failed(
            &object_id,
            PeerId::new(1),
            RpcSessionId::new(1),
            old.slot_ref(),
        )
        .unwrap();
    table
        .abort_put(&object_id, old_mutation, Some(old.slot_ref()), |_| {})
        .unwrap();
    assert_eq!(
        release_global(&table, old.slot_ref()),
        Ok(GlobalReleaseOutcome::Retired {
            slot_ref: old.slot_ref()
        })
    );
    assert_eq!(object_state(&table, &object_id), (false, true, Some(1)));
    assert_eq!(
        slot_state(&table, new),
        (ManagerSlotState::Writing, 1, Some(object_id))
    );
}

#[test]
fn failed_upsert_keeps_old_value_visible_after_abort() {
    let table = table();
    let object_id = object(b"failed-upsert");
    let old = table.reserve_global(2);
    let hidden = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 1), old, 5);
    let mutation = owner(1, 2);
    install_upsert_generation(&table, &object_id, mutation, hidden, 6);
    table
        .write_failed(
            &object_id,
            PeerId::new(1),
            RpcSessionId::new(1),
            hidden.slot_ref(),
        )
        .unwrap();
    assert!(matches!(
        table.commit_mutation(
            &object_id,
            mutation,
            hidden.slot_ref(),
            Some(old.slot_ref()),
            None,
            CommitSource::Request,
            |_| {}
        ),
        Err(SlotTableError::SlotUnavailable)
    ));
    assert_eq!(table.size_query(&object_id), Ok(5));
    table
        .abort_put(&object_id, mutation, Some(hidden.slot_ref()), |_| {})
        .unwrap();
    assert_eq!(
        release_global(&table, hidden.slot_ref()),
        Ok(GlobalReleaseOutcome::Retired {
            slot_ref: hidden.slot_ref()
        })
    );
    assert_eq!(table.size_query(&object_id), Ok(5));
    assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
    assert_eq!(
        slot_state(&table, old),
        (ManagerSlotState::Readable, 0, Some(object_id))
    );
}

#[test]
fn rejected_clear_does_not_restore_a_quarantined_writer() {
    let table = table();
    let object_id = object(b"failed-clear-rollback");
    let old = table.reserve_global(2);
    let hidden = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 1), old, 1);
    let mutation = owner(1, 2);
    install_upsert_generation(&table, &object_id, mutation, hidden, 2);
    table
        .write_failed(
            &object_id,
            PeerId::new(1),
            RpcSessionId::new(1),
            hidden.slot_ref(),
        )
        .unwrap();
    table
        .peer_indexes(PeerId::new(2))
        .unwrap()
        .detached
        .store(true, Ordering::Release);
    assert_eq!(
        table.clear(&object_id, clear_owner(301), |_| panic!(
            "a rejected clear must not invalidate"
        )),
        Err(SlotTableError::PeerDetached)
    );
    assert_eq!(
        slot_state(&table, hidden),
        (ManagerSlotState::Draining, 1, Some(object_id.clone()))
    );
    assert_eq!(object_state(&table, &object_id), (true, true, Some(2)));
}

#[test]
fn write_failed_racing_clear_keeps_writer_until_cancellation_acknowledgement() {
    let table = table();
    let object_id = object(b"failed-clear-race");
    let destination = table.reserve_global(2);
    let mutation = owner(1, 1);
    install_upsert_generation(&table, &object_id, mutation, destination, 1);
    let barrier = Barrier::new(2);
    std::thread::scope(|scope| {
        let clear = scope.spawn(|| {
            barrier.wait();
            table.clear(&object_id, clear_owner(9003), |_| {}).unwrap();
        });
        barrier.wait();
        table
            .write_failed(
                &object_id,
                PeerId::new(1),
                RpcSessionId::new(1),
                destination.slot_ref(),
            )
            .unwrap();
        clear.join().unwrap();
    });
    assert_eq!(
        slot_state(&table, destination),
        (ManagerSlotState::Draining, 1, Some(object_id.clone()))
    );
    assert!(matches!(
        table.commit_mutation(
            &object_id,
            mutation,
            destination.slot_ref(),
            None,
            None,
            CommitSource::Request,
            |_| {}
        ),
        Ok(CommitOutcome::Cancelled { .. })
    ));
    assert_eq!(
        release_global(&table, destination.slot_ref()),
        Ok(GlobalReleaseOutcome::Retired {
            slot_ref: destination.slot_ref()
        })
    );
}

#[test]
fn update_swap_handles_same_and_different_slot_shards() {
    for same_shard in [true, false] {
        let table = table();
        let object_id = object(if same_shard {
            b"upsert-same-shard"
        } else {
            b"upsert-cross-shard"
        });
        let old = table.reserve_global(2);
        let new = reserve_global_matching_shard(&table, old, 3, same_shard);
        assert_eq!(
            table.slot_shard_index(old.slot_ref().slot_id())
                == table.slot_shard_index(new.slot_ref().slot_id()),
            same_shard
        );
        commit_object(&table, &object_id, owner(1, 280), old, 1);
        let mutation = owner(1, 281);
        install_upsert_generation(&table, &object_id, mutation, new, 2);
        assert!(matches!(
            commit_update_outcome(&table, &object_id, mutation, new, old.slot_ref(), None),
            CommitOutcome::UpdateCommitted { .. }
        ));
        assert_eq!(
            slot_state(&table, old).0,
            ManagerSlotState::Draining,
            "old slot state for same_shard={same_shard}"
        );
        assert_eq!(
            slot_state(&table, new).0,
            ManagerSlotState::Readable,
            "new slot state for same_shard={same_shard}"
        );
    }
}

#[test]
fn update_swap_keeps_binding_index_for_same_slot_owner() {
    let table = table();
    let object_id = object(b"upsert-same-owner");
    let old = table.reserve_global(2);
    let new = table.reserve_global(2);
    commit_object(&table, &object_id, owner(1, 285), old, 1);
    let mutation = owner(1, 286);
    install_upsert_generation(&table, &object_id, mutation, new, 2);

    assert!(matches!(
        commit_update_outcome(&table, &object_id, mutation, new, old.slot_ref(), None),
        CommitOutcome::UpdateCommitted { slot_ref, .. } if slot_ref == new.slot_ref()
    ));
    assert!(peer_has_binding(&table, PeerId::new(2), &object_id));
    assert_eq!(slot_state(&table, old).0, ManagerSlotState::Draining);
    assert_eq!(slot_state(&table, new).0, ManagerSlotState::Readable);
}

#[test]
fn update_admission_respects_retained_generation_limit() {
    let table = table();
    let object_id = object(b"upsert-retention");
    let draining = table.reserve_global(2);
    let current = table.reserve_global(2);
    commit_object(&table, &object_id, owner(1, 290), draining, 1);
    assert!(matches!(
        table.clear(&object_id, clear_owner(302), |_| {}).unwrap(),
        ClearOutcome::BindingInvalidated { .. }
    ));
    commit_object(&table, &object_id, owner(1, 291), current, 2);
    assert_eq!(object_state(&table, &object_id), (true, false, Some(2)));
    assert_eq!(
        table.begin_upsert(object_id.clone(), owner(1, 292), 3, |_| {}),
        Err(SlotTableError::RetainedGenerationLimit)
    );
    assert_eq!(object_state(&table, &object_id), (true, false, Some(2)));
}

#[test]
fn update_swap_error_precedence_is_old_then_new() {
    let table = table();
    let object_id = object(b"upsert-swap-precedence");
    let old = table.reserve_global(2);
    let new = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 295), old, 1);
    install_upsert_generation(&table, &object_id, owner(1, 296), new, 2);

    let stale = |resolved: ResolvedSlot| {
        let slot_ref = resolved.slot_ref();
        SlotRef::new(
            slot_ref.segment_ref(),
            slot_ref.pool_epoch(),
            slot_ref.allocation_serial().checked_next().unwrap(),
        )
    };
    let swap = |old_slot_ref, new_slot_ref| {
        let old_indexes = table.peer_indexes(PeerId::new(2)).unwrap();
        let new_indexes = table.peer_indexes(PeerId::new(3)).unwrap();
        table
            .swap_update_slots(
                &object_id,
                UpdateSwap {
                    old_slot_ref,
                    new_slot_ref,
                    reserved_segment: new.segment_ref(),
                    value_length: 2,
                },
                &old_indexes,
                &new_indexes,
                || panic!("a rejected swap must not publish"),
            )
            .map(|_| ())
    };

    // Both generations stale: the old slot is reported first.
    assert_eq!(
        swap(stale(old), stale(new)),
        Err(SlotTableError::StaleReference)
    );

    // Old slot no longer readable and new generation stale: the old slot's
    // state is reported before the new slot's generation.
    table.slot_shards[table.slot_shard_index(old.slot_ref().slot_id())]
        .lock()
        .unwrap()
        .get_mut(&old.slot_ref().slot_id())
        .unwrap()
        .state = ManagerSlotState::Draining;
    assert_eq!(
        swap(old.slot_ref(), stale(new)),
        Err(SlotTableError::BaseVersionMismatch)
    );
    assert_eq!(
        slot_state(&table, new),
        (ManagerSlotState::Writing, 1, Some(object_id))
    );
}

#[test]
fn clear_takes_over_installed_update_fence_and_invalidates_immediately() {
    let table = table();
    let object_id = object(b"clear-takeover-installed");
    let old = slot(2, 400);
    let new = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 400), old, 1);
    let mutation = owner(1, 401);
    let update_owner = FenceOwner::new(mutation.peer_id, mutation.session_id, mutation.request_seq);
    install_upsert_generation(&table, &object_id, mutation, new, 2);
    assert_eq!(
        table.acknowledge_read_fence(&object_id, update_owner, old.slot_ref(), |_| {}),
        Ok(ReadFenceAck::Update {
            mutation,
            commit_parked: false,
        })
    );

    let mut observed = None;
    let outcome = table
        .clear(&object_id, clear_owner(402), |action| {
            observed = Some(action);
        })
        .unwrap();
    assert_eq!(
        outcome,
        ClearOutcome::UpdateCancelled {
            mutation,
            commit_parked: false,
            slot_ref: Some(new.slot_ref()),
            binding: BindingClearOutcome::BindingInvalidated {
                slot_ref: old.slot_ref(),
                release_ready: true,
                resolve_fence_owner: Some(update_owner),
            },
        }
    );
    assert_eq!(
        observed,
        Some(ClearAction::Drain {
            slot_ref: old.slot_ref(),
            authority: AllocationAuthority::NsClient,
            resolve_owner: Some(update_owner),
        })
    );
    table.authorize_local_release(old.slot_ref()).unwrap();
}

#[test]
fn abort_and_fence_failure_clear_fence_so_next_operation_orders_cleanly() {
    let table = table();
    let object_id = object(b"fence-restore-and-fail");
    let old = slot(2, 410);
    let hidden = table.reserve_global(3);
    commit_object(&table, &object_id, owner(1, 410), old, 1);

    // 1. Update installs fence, then aborts -> RestoreOld is emitted under the
    //    shard lock before any subsequent InstallReadFence can be queued.
    let events = Mutex::new(Vec::new());
    let m1 = owner(1, 411);
    let o1 = FenceOwner::new(m1.peer_id, m1.session_id, m1.request_seq);
    table
        .begin_upsert(object_id.clone(), m1, 2, |f| {
            events.lock().unwrap().push(("install", f.fence_owner()));
        })
        .unwrap();
    table.install_slot(&object_id, m1, hidden).unwrap();
    assert_eq!(
        table.acknowledge_read_fence(&object_id, o1, old.slot_ref(), |_| {}),
        Ok(ReadFenceAck::Update {
            mutation: m1,
            commit_parked: false,
        })
    );
    // Installed fences reject a contradictory `fail_read_fence` call.
    assert_eq!(
        table.fail_read_fence(&object_id, o1, old.slot_ref(), || {
            panic!("installed Update fence must not invoke on_clear_failed");
        }),
        Err(SlotTableError::FenceNotHeld)
    );
    assert_eq!(
        table
            .abort_put(&object_id, m1, Some(hidden.slot_ref()), |req| {
                assert!(
                    table.object_shards[table.object_shard_index(&object_id)]
                        .try_lock()
                        .is_err(),
                    "RestoreOld must run while holding the object-shard lock"
                );
                assert_eq!(req.resolution(), FenceResolution::RestoreOld);
                events.lock().unwrap().push(("restore", req.fence_owner()));
            })
            .unwrap(),
        ClearOutcome::UpdateAborted {
            slot_ref: Some(hidden.slot_ref()),
            release_ready: true,
        }
    );
    release_global(&table, hidden.slot_ref()).unwrap();

    // 2. A subsequent Update immediately claims a fresh fence behind RestoreOld;
    //    if it aborts while Installing and InstallReadFence fails, `fail_read_fence`
    //    reports `AbortedUpdate` rather than a live Update failure.
    let m2 = owner(1, 414);
    let o2 = FenceOwner::new(m2.peer_id, m2.session_id, m2.request_seq);
    table
        .begin_upsert(object_id.clone(), m2, 2, |f| {
            events.lock().unwrap().push(("install", f.fence_owner()));
        })
        .unwrap();
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("install", o1), ("restore", o1), ("install", o2)]
    );
    assert_eq!(
        table.abort_put(&object_id, m2, None, |_| {}).unwrap(),
        ClearOutcome::UpdateAborted {
            slot_ref: None,
            release_ready: false,
        }
    );
    assert_eq!(
        table.fail_read_fence(&object_id, o2, old.slot_ref(), || {
            panic!("Update fence failure must not invoke on_clear_failed");
        }),
        Ok(FailedReadFence::AbortedUpdate)
    );

    // 3. A live Update whose InstallReadFence fails cancels the Update and
    //    reports `LiveUpdate(m3)`.
    let m3 = owner(1, 415);
    let o3 = FenceOwner::new(m3.peer_id, m3.session_id, m3.request_seq);
    table
        .begin_upsert(object_id.clone(), m3, 2, |_| {})
        .unwrap();
    assert_eq!(
        table.fail_read_fence(&object_id, o3, old.slot_ref(), || {
            panic!("Update fence failure must not invoke on_clear_failed");
        }),
        Ok(FailedReadFence::LiveUpdate {
            mutation: m3,
            commit_parked: false,
        })
    );
    assert_eq!(
        table.abort_put(&object_id, m3, None, |_| {}),
        Err(SlotTableError::PutNotFound)
    );

    // 4. Clear fence failure runs `on_clear_failed` under lock and resets the
    //    binding so a subsequent Clear can fence again.
    let c1 = clear_owner(416);
    assert_eq!(
        table.clear(&object_id, c1, |_| {}),
        Ok(ClearOutcome::FenceRequired {
            slot_ref: old.slot_ref(),
        })
    );
    let mut clear_failed_called = false;
    assert_eq!(
        table.fail_read_fence(&object_id, c1, old.slot_ref(), || {
            clear_failed_called = true;
        }),
        Ok(FailedReadFence::Clear)
    );
    assert!(clear_failed_called);
    let c2 = clear_owner(417);
    assert_eq!(
        table.clear(&object_id, c2, |_| {}),
        Ok(ClearOutcome::FenceRequired {
            slot_ref: old.slot_ref(),
        })
    );
}

#[test]
fn clear_ack_from_a_detached_owner_fails_the_clear_and_frees_the_key() {
    let table = table();
    let object_id = object(b"clear-ack-detached-owner");
    let local = slot(2, 430);
    commit_object(&table, &object_id, owner(2, 430), local, 1);
    let co = clear_owner(431);
    assert!(matches!(
        table.clear(&object_id, co, |_| {}),
        Ok(ClearOutcome::FenceRequired { .. })
    ));

    // The owner acknowledges its fence, but has been detached meanwhile, so
    // the binding cannot be removed and the Clear must be answered with an error.
    table
        .peer_indexes(PeerId::new(2))
        .unwrap()
        .detached
        .store(true, Ordering::Release);
    let mut action = None;
    assert_eq!(
        table.acknowledge_read_fence(&object_id, co, local.slot_ref(), |a| action = Some(a)),
        Ok(ReadFenceAck::ClearFailed(SlotTableError::PeerDetached))
    );
    assert_eq!(action, Some(ReadFenceAction::FailClear));

    // The binding is unchanged and no longer fenced, so a later Clear can try again.
    assert_eq!(object_state(&table, &object_id), (true, false, Some(1)));
    assert!(matches!(
        table.clear(&object_id, clear_owner(432), |_| {}),
        Ok(ClearOutcome::FenceRequired { .. })
    ));
}
