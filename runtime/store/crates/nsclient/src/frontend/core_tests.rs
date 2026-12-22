// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::collections::VecDeque;
use std::os::fd::{AsFd, OwnedFd};

use nixl_store_ipc::completion::{
    Assigned, AssignedPoll, CompletionMapping, ConnectorRecords, CopyCancel, CopyDone, DonePoll,
    Ready,
};
use nixl_store_ipc::session::{CopyArgs, Request, RequestItem, Requests, WireCopy, WireDevice};
use nixl_store_types::api::{IdentifierLimits, MemoryType, Namespace};
use nixl_store_types::internal::{
    AllocationAuthority, AllocationSerial, ClearRpcError, CompletionKind, CompletionMetadata,
    CompletionResult, CompletionStatus, CopyDetail, CopyError, GetIpcRequest, IpcBufferRef,
    IpcOperationId, IpcRegionInfo, IpcRegionKind, IpcSessionId, ObjectId, PeerId, PoolEpoch,
    PutIpcRequest, PutRequestKind, RecordIndex, RefusalDetail, RegionId, SegmentId, SegmentRef,
    SizeQueryRpcError, SlotBufferRef, SlotRef, StartPutError,
};

use super::*;
use crate::frontend::mapping::placement;
use crate::orchestration::{AdmissionError, ConnectorReply, Outcome, RouteError, SubmitError};

const SESSION: IpcSessionId = IpcSessionId::new(9);
const LIMITS: IdentifierLimits = IdentifierLimits::new(8, 8);
const CAPACITY: u32 = 4;

/// What the core asked of the orchestrator.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Call {
    Put(IpcOperationId, PutRequestKind),
    Get(IpcOperationId),
    SizeQuery(IpcOperationId),
    Clear(IpcOperationId),
    CopyDone(IpcOperationId, CopyOutcome),
    Close,
}

/// Records calls; submissions return scripted results, then `Ok`.
#[derive(Default)]
struct FakePort {
    calls: RefCell<Vec<Call>>,
    devices: RefCell<Vec<MemoryType>>,
    results: RefCell<VecDeque<Result<(), SubmitError>>>,
}

impl FakePort {
    fn refusing(error: SubmitError) -> Self {
        let port = Self::default();
        port.results.borrow_mut().push_back(Err(error));
        port
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.borrow().clone()
    }

    fn submit(&self, call: Call) -> Result<(), SubmitError> {
        self.calls.borrow_mut().push(call);
        self.results.borrow_mut().pop_front().unwrap_or(Ok(()))
    }
}

impl SessionPort for &FakePort {
    fn put(
        &self,
        operation: IpcOperationId,
        _: PutIpcRequest,
        kind: PutRequestKind,
        device: MemoryType,
    ) -> Result<(), SubmitError> {
        self.devices.borrow_mut().push(device);
        self.submit(Call::Put(operation, kind))
    }

    fn get(
        &self,
        operation: IpcOperationId,
        _: GetIpcRequest,
        device: MemoryType,
    ) -> Result<(), SubmitError> {
        self.devices.borrow_mut().push(device);
        self.submit(Call::Get(operation))
    }

    fn size_query(&self, operation: IpcOperationId, _: ObjectId) -> Result<(), SubmitError> {
        self.submit(Call::SizeQuery(operation))
    }

    fn clear(&self, operation: IpcOperationId, _: ObjectId) -> Result<(), SubmitError> {
        self.submit(Call::Clear(operation))
    }

    fn copy_done(&self, operation: IpcOperationId, outcome: CopyOutcome) {
        self.calls
            .borrow_mut()
            .push(Call::CopyDone(operation, outcome));
    }

    fn close(&self) {
        self.calls.borrow_mut().push(Call::Close);
    }
}

/// The two roles of one attachment, each mapped once, as the endpoints would.
fn roles() -> (ConnectorRecords, PeerRecords) {
    // SAFETY: each test keeps exactly one serialized writer per role.
    unsafe {
        let peer = CompletionMapping::create(SESSION, CAPACITY).unwrap();
        let fd = rustix::io::dup(peer.mapping().as_fd()).unwrap();
        let events: [OwnedFd; 2] = peer
            .mapping()
            .eventfds()
            .map(|fd| rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap());
        let connector = CompletionMapping::map_received(fd, events, SESSION, CAPACITY).unwrap();
        (connector, peer)
    }
}

fn new_core(port: &FakePort, records: PeerRecords) -> SessionCore<&FakePort> {
    let namespace = Namespace::try_new(b"ns", LIMITS).unwrap();
    SessionCore::new(port, records, SESSION, namespace, LIMITS)
}

/// A key and the request for it.
type Keyed = (Vec<u8>, Request);

fn args(length: u64) -> CopyArgs {
    CopyArgs {
        length,
        copy: WireCopy::Auto,
        device: WireDevice::CpuDram,
    }
}

fn put(key: &[u8]) -> Keyed {
    (key.to_vec(), Request::Put(args(32)))
}

fn get(key: &[u8]) -> Keyed {
    (key.to_vec(), Request::Get(args(64)))
}

/// One connector dispatch: publishes Assigned for `request` on record `index`.
struct Dispatched {
    item: RequestItem,
    assigned: Assigned,
    cancel: Option<CopyCancel>,
}

impl Dispatched {
    fn operation(&self) -> IpcOperationId {
        self.item.operation
    }
}

fn dispatch(c: &mut ConnectorRecords, index: u32, (key, request): Keyed) -> Dispatched {
    let mut item = RequestItem {
        operation: IpcOperationId::new(0),
        record: RecordIndex::new(index),
        key,
        request,
    };
    let prepared = c.prepare(RecordIndex::new(index), item.kind()).unwrap();
    let (assigned, cancel) = c.dispatch(prepared).unwrap();
    item.operation = assigned.assignment().operation;
    Dispatched {
        item,
        assigned,
        cancel,
    }
}

fn requests(items: &[&Dispatched]) -> Requests {
    Requests {
        items: items.iter().map(|d| d.item.clone()).collect(),
    }
}

fn buffer(length: u64) -> IpcBufferRef {
    IpcBufferRef::new(RegionId::new(3), 24, length, PoolEpoch::new(8))
}

fn region() -> IpcRegionInfo {
    IpcRegionInfo::new(
        RegionId::new(3),
        IpcRegionKind::Local,
        1 << 20,
        PoolEpoch::new(8),
    )
}

fn slot() -> SlotBufferRef {
    SlotBufferRef::new(
        SlotRef::new(
            SegmentRef::new(
                PeerId::new(9),
                SegmentId::try_new(1, AllocationAuthority::Manager).unwrap(),
            ),
            PoolEpoch::INITIAL,
            AllocationSerial::new(1),
        ),
        16,
        32,
    )
}

/// The connector's view of a record NSClient has not finished.
fn connector_ready(c: &mut ConnectorRecords, assigned: Assigned) -> Ready {
    match c.poll_assigned(assigned).unwrap() {
        AssignedPoll::Ready(ready) => ready,
        other => panic!("expected a published buffer, got {other:?}"),
    }
}

/// The connector's copy, ended with `result`.
fn copy(c: &mut ConnectorRecords, ready: Ready, result: Result<(), CopyError>) -> CopyDone {
    let (pending, work) = c.queue_copy(ready, region(), 1 << 20).unwrap();
    let started = work.try_start().unwrap();
    // SAFETY: these tests access no data buffer.
    let report = unsafe { started.finish(result) };
    c.finish_copy(pending, report).unwrap()
}

/// The connector's copy that never started.
fn not_started(c: &mut ConnectorRecords, ready: Ready, cancel: &CopyCancel) -> CopyDone {
    let report = cancel.exclude().unwrap();
    c.finish_unstarted(ready, report).unwrap()
}

/// The result the connector reads after its copy, retired.
fn result_after_copy(c: &mut ConnectorRecords, done: CopyDone) -> CompletionResult {
    match c.poll_done(done).unwrap() {
        DonePoll::Completed(end) => {
            let result = end.result();
            c.retire(end).unwrap();
            result
        }
        DonePoll::Waiting(_) => panic!("NSClient has not finished the record"),
    }
}

/// The result the connector reads without a copy, retired.
fn result_without_copy(c: &mut ConnectorRecords, assigned: Assigned) -> CompletionResult {
    match c.poll_assigned(assigned).unwrap() {
        AssignedPoll::Completed(end) => {
            let result = end.result();
            c.retire(end).unwrap();
            result
        }
        other => panic!("expected a terminal, got {other:?}"),
    }
}

fn refused(kind: CompletionKind, detail: RefusalDetail) -> CompletionResult {
    CompletionResult {
        kind,
        status: CompletionStatus::ResolveRefusal(detail),
        metadata: CompletionMetadata::None,
    }
}

#[test]
fn a_put_runs_from_request_to_stored() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    assert_eq!(port.calls(), [Call::Put(op, PutRequestKind::Put)]);

    core.reply(op, ConnectorReply::ToStore(buffer(32))).unwrap();
    let ready = connector_ready(&mut c, d.assigned);
    let done = copy(&mut c, ready, Ok(()));
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(1));
    assert_eq!(
        port.calls()[1..],
        [Call::CopyDone(op, CopyOutcome::Success)]
    );

    core.reply(op, ConnectorReply::Completed(Outcome::Stored(slot())))
        .unwrap();
    assert_eq!(
        result_after_copy(&mut c, done),
        CompletionResult {
            kind: CompletionKind::Put,
            status: CompletionStatus::Success,
            metadata: CompletionMetadata::Placement(placement(slot())),
        }
    );
    assert!(core.operations.is_empty() && core.records.is_empty());
}

#[test]
fn a_get_runs_from_request_to_read() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 1, get(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    assert_eq!(port.calls(), [Call::Get(op)]);

    core.reply(op, ConnectorReply::FromStore(buffer(20)))
        .unwrap();
    let ready = connector_ready(&mut c, d.assigned);
    let done = copy(&mut c, ready, Ok(()));
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(1));
    assert_eq!(
        port.calls()[1..],
        [Call::CopyDone(op, CopyOutcome::Success)]
    );

    core.reply(op, ConnectorReply::Completed(Outcome::Read(20)))
        .unwrap();
    assert_eq!(
        result_after_copy(&mut c, done),
        CompletionResult {
            kind: CompletionKind::Get,
            status: CompletionStatus::Success,
            metadata: CompletionMetadata::Length(20),
        }
    );
    assert!(core.operations.is_empty() && core.records.is_empty());
}

#[test]
fn a_refused_submission_completes_the_record_at_once() {
    let (mut c, p) = roles();
    let port = FakePort::refusing(SubmitError::NotAdmitted(AdmissionError::Busy));
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    core.requests(requests(&[&d])).unwrap();
    assert_eq!(
        port.calls(),
        [Call::Put(d.operation(), PutRequestKind::Put)]
    );
    assert_eq!(
        result_without_copy(&mut c, d.assigned),
        refused(CompletionKind::Put, RefusalDetail::Busy)
    );
    assert!(core.operations.is_empty() && core.records.is_empty());
}

#[test]
fn size_query_and_clear_end_with_the_orchestrators_answer() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let query = dispatch(&mut c, 0, (b"k".to_vec(), Request::SizeQuery));
    let clear = dispatch(&mut c, 1, (b"k".to_vec(), Request::Clear));
    let missing = dispatch(&mut c, 2, (b"m".to_vec(), Request::SizeQuery));
    let refused_clear = dispatch(&mut c, 3, (b"m".to_vec(), Request::Clear));
    core.requests(requests(&[&query, &clear, &missing, &refused_clear]))
        .unwrap();
    assert_eq!(
        port.calls(),
        [
            Call::SizeQuery(query.operation()),
            Call::Clear(clear.operation()),
            Call::SizeQuery(missing.operation()),
            Call::Clear(refused_clear.operation()),
        ]
    );
    let answers = [
        (&query, Outcome::Size(42)),
        (&clear, Outcome::Cleared),
        (
            &missing,
            Outcome::SizeQueryRejected(SizeQueryRpcError::MissingKey),
        ),
        (
            &refused_clear,
            Outcome::ClearRejected(ClearRpcError::Internal),
        ),
    ];
    for (dispatched, outcome) in answers {
        core.reply(dispatched.operation(), ConnectorReply::Completed(outcome))
            .unwrap();
    }
    let success = |kind, metadata| CompletionResult {
        kind,
        status: CompletionStatus::Success,
        metadata,
    };
    assert_eq!(
        result_without_copy(&mut c, query.assigned),
        success(CompletionKind::SizeQuery, CompletionMetadata::Length(42))
    );
    assert_eq!(
        result_without_copy(&mut c, clear.assigned),
        success(CompletionKind::Clear, CompletionMetadata::None)
    );
    assert_eq!(
        result_without_copy(&mut c, missing.assigned),
        refused(CompletionKind::SizeQuery, RefusalDetail::MissingKey)
    );
    assert_eq!(
        result_without_copy(&mut c, refused_clear.assigned),
        refused(CompletionKind::Clear, RefusalDetail::BackendFailure)
    );
    assert!(core.operations.is_empty() && core.records.is_empty());
}

#[test]
fn a_failed_copy_is_reported_and_released() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    core.reply(op, ConnectorReply::ToStore(buffer(32))).unwrap();
    let ready = connector_ready(&mut c, d.assigned);
    let done = copy(&mut c, ready, Err(CopyError::CallbackFailed));
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(1));
    let failed = CopyOutcome::Failed(CopyError::CallbackFailed);
    assert_eq!(port.calls()[1..], [Call::CopyDone(op, failed)]);

    core.reply(
        op,
        ConnectorReply::Completed(Outcome::CopyFailed(CopyError::CallbackFailed)),
    )
    .unwrap();
    let result = result_after_copy(&mut c, done);
    assert_eq!(
        result.status,
        CompletionStatus::CopyFailed(CopyDetail::CallbackFailed)
    );
    assert!(core.operations.is_empty());
}

#[test]
fn an_unstarted_copy_is_released_whatever_the_outcome() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let aborted = dispatch(&mut c, 0, get(b"one"));
    let unstarted = dispatch(&mut c, 1, get(b"two"));
    core.requests(requests(&[&aborted, &unstarted])).unwrap();
    let mut done = Vec::new();
    for d in [aborted, unstarted] {
        core.reply(d.operation(), ConnectorReply::FromStore(buffer(20)))
            .unwrap();
        let ready = connector_ready(&mut c, d.assigned);
        done.push((
            d.item.operation,
            not_started(&mut c, ready, &d.cancel.unwrap()),
        ));
    }
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(2));
    let [(first, first_done), (second, second_done)] = <[_; 2]>::try_from(done).unwrap();
    assert_eq!(
        port.calls()[2..],
        [
            Call::CopyDone(first, CopyOutcome::NotStarted),
            Call::CopyDone(second, CopyOutcome::NotStarted),
        ]
    );

    // NSClient releases, and the connector's copy outcome stands.
    core.reply(first, ConnectorReply::Completed(Outcome::Aborted))
        .unwrap();
    assert_eq!(
        result_after_copy(&mut c, first_done).status,
        CompletionStatus::NotStarted
    );
    core.reply(second, ConnectorReply::Completed(Outcome::CopyNotStarted))
        .unwrap();
    assert_eq!(
        result_after_copy(&mut c, second_done).status,
        CompletionStatus::NotStarted
    );
    assert!(core.operations.is_empty());
}

#[test]
fn a_lost_manager_session_after_a_put_copy_is_an_unknown_outcome() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    core.reply(op, ConnectorReply::ToStore(buffer(32))).unwrap();
    let ready = connector_ready(&mut c, d.assigned);
    let done = copy(&mut c, ready, Ok(()));
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(1));
    core.reply(op, ConnectorReply::Completed(Outcome::ManagerSessionLost))
        .unwrap();
    assert_eq!(
        result_after_copy(&mut c, done).status,
        CompletionStatus::OutcomeUnknown
    );
}

#[test]
fn a_reused_operation_id_is_a_fault() {
    let (mut c, p) = roles();
    // The orchestrator still knows the operation.
    let port = FakePort::refusing(SubmitError::Route(RouteError::DuplicateOperation));
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    let fault = core.requests(requests(&[&d])).unwrap_err();
    assert!(
        matches!(fault, SessionFault::DuplicateOperation(op) if op == d.operation()),
        "{fault:?}"
    );
    assert!(core.operations.is_empty());

    // The driver still knows the operation: refused before any record access.
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let live = dispatch(&mut c, 0, put(b"key"));
    core.requests(requests(&[&live])).unwrap();
    let mut reused = dispatch(&mut c, 1, put(b"other"));
    reused.item.operation = live.item.operation;
    let fault = core.requests(requests(&[&reused])).unwrap_err();
    assert!(
        matches!(
            fault,
            SessionFault::OperationOrder { operation, last }
                if operation == live.operation() && last == live.operation()
        ),
        "{fault:?}"
    );
    assert_eq!(
        port.calls(),
        [Call::Put(live.operation(), PutRequestKind::Put)]
    );
    assert_eq!(core.operations.len(), 1);
}

#[test]
fn an_operation_id_reused_after_its_operation_finished_is_a_fault() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    // A put that the orchestrator rejects, and a put refused locally for
    // its key, longer than the limit.
    let put_item = dispatch(&mut c, 0, put(b"key"));
    let refused = dispatch(&mut c, 1, put(b"too-long-key"));
    core.requests(requests(&[&put_item, &refused])).unwrap();
    let rejected = Outcome::PutRejected(StartPutError::KeyAlreadyBound);
    core.reply(put_item.operation(), ConnectorReply::Completed(rejected))
        .unwrap();
    assert!(core.operations.is_empty());

    for (index, old) in [(2, &put_item), (3, &refused)] {
        let mut reused = dispatch(&mut c, index, put(b"other"));
        reused.item.operation = old.item.operation;
        let fault = core.requests(requests(&[&reused])).unwrap_err();
        assert!(
            matches!(fault, SessionFault::OperationOrder { operation, .. } if operation == old.operation()),
            "{fault:?}"
        );
    }
    assert_eq!(
        port.calls(),
        [Call::Put(put_item.operation(), PutRequestKind::Put)]
    );
}

#[test]
fn an_operation_id_below_an_earlier_one_is_a_fault() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let first = dispatch(&mut c, 0, put(b"one"));
    let second = dispatch(&mut c, 1, put(b"two"));
    // Sent in the reverse of their minting order.
    core.requests(requests(&[&second])).unwrap();
    let fault = core.requests(requests(&[&first])).unwrap_err();
    assert!(
        matches!(
            fault,
            SessionFault::OperationOrder { operation, last }
                if operation == first.operation() && last == second.operation()
        ),
        "{fault:?}"
    );
    assert_eq!(
        port.calls(),
        [Call::Put(second.operation(), PutRequestKind::Put)]
    );
}

#[test]
fn an_undispatched_record_is_a_fault_after_earlier_items_were_submitted() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let first = dispatch(&mut c, 0, put(b"key"));
    let (key, request) = put(b"other");
    let undispatched = RequestItem {
        operation: IpcOperationId::new(first.item.operation.get() + 1),
        record: RecordIndex::new(1),
        key,
        request,
    };
    let message = Requests {
        items: vec![first.item.clone(), undispatched],
    };
    let fault = core.requests(message).unwrap_err();
    assert!(matches!(fault, SessionFault::Record(_)), "{fault:?}");
    assert_eq!(
        port.calls(),
        [Call::Put(first.operation(), PutRequestKind::Put)]
    );

    let rejected = Outcome::PutRejected(StartPutError::KeyAlreadyBound);
    core.reply(first.operation(), ConnectorReply::Completed(rejected))
        .unwrap();
    assert_eq!(
        result_without_copy(&mut c, first.assigned),
        refused(CompletionKind::Put, RefusalDetail::KeyAlreadyBound)
    );
}

#[test]
#[should_panic(expected = "while the connector may still copy")]
fn completed_while_copying_panics() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    core.requests(requests(&[&d])).unwrap();
    core.reply(d.operation(), ConnectorReply::ToStore(buffer(32)))
        .unwrap();
    let _ = core.reply(
        d.operation(),
        ConnectorReply::Completed(Outcome::Stored(slot())),
    );
}

#[test]
#[should_panic(expected = "breaks the record contract")]
fn a_terminal_the_records_refuse_panics() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, get(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    core.reply(op, ConnectorReply::FromStore(buffer(20)))
        .unwrap();
    let ready = connector_ready(&mut c, d.assigned);
    let _done = copy(&mut c, ready, Ok(()));
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(1));
    // A GET has no store side to cancel after its copy.
    let _ = core.reply(op, ConnectorReply::Completed(Outcome::Cancelled));
}

#[test]
fn a_reply_for_an_unknown_operation_is_ignored_but_its_buffer_is_returned() {
    let (mut c, p) = roles();
    let port = FakePort::refusing(SubmitError::NotAdmitted(AdmissionError::Busy));
    let mut core = new_core(&port, p);
    core.reply(
        IpcOperationId::new(77),
        ConnectorReply::Completed(Outcome::Aborted),
    )
    .unwrap();
    // A refused operation is forgotten at once; a late reply for it is moot.
    let d = dispatch(&mut c, 0, put(b"key"));
    core.requests(requests(&[&d])).unwrap();
    core.reply(d.operation(), ConnectorReply::ToStore(buffer(32)))
        .unwrap();
    core.reply(d.operation(), ConnectorReply::Completed(Outcome::Aborted))
        .unwrap();
    // The buffer was never published: its copy did not start.
    assert_eq!(
        port.calls(),
        [
            Call::Put(d.operation(), PutRequestKind::Put),
            Call::CopyDone(d.operation(), CopyOutcome::NotStarted),
        ]
    );
    assert_eq!(
        result_without_copy(&mut c, d.assigned),
        refused(CompletionKind::Put, RefusalDetail::Busy)
    );
}

/// The connector's view of a record NSClient has neither published nor
/// finished.
fn still_assigned(c: &mut ConnectorRecords, assigned: Assigned) -> Assigned {
    match c.poll_assigned(assigned).unwrap() {
        AssignedPoll::Waiting(assigned) => assigned,
        other => panic!("expected an untouched record, got {other:?}"),
    }
}

/// Submits a Put on record `index` and publishes its buffer.
fn copying(
    c: &mut ConnectorRecords,
    core: &mut SessionCore<&FakePort>,
    index: u32,
) -> (IpcOperationId, Ready) {
    let d = dispatch(c, index, put(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    core.reply(op, ConnectorReply::ToStore(buffer(32))).unwrap();
    (op, connector_ready(c, d.assigned))
}

#[test]
fn detach_with_nothing_outstanding_closes() {
    let (_c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    assert!(!core.is_finished());
    core.detach().unwrap();
    assert!(core.is_finished());
    // The socket ends after Detach: the session was closed once.
    core.socket_ended();
    assert_eq!(port.calls(), [Call::Close]);
}

#[test]
fn detach_with_work_outstanding_is_a_fault() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    core.requests(requests(&[&d])).unwrap();
    let fault = core.detach().unwrap_err();
    assert!(
        matches!(fault, SessionFault::DetachWithWork(1)),
        "{fault:?}"
    );
    assert_eq!(
        port.calls(),
        [Call::Put(d.operation(), PutRequestKind::Put)]
    );
    assert!(!core.is_finished());
}

#[test]
fn after_the_socket_ends_unpublished_work_is_cancelled() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, put(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    core.socket_ended();
    core.socket_ended();
    assert_eq!(port.calls()[1..], [Call::Close]);
    assert!(!core.has_pinned() && !core.is_finished());

    core.reply(op, ConnectorReply::Completed(Outcome::Aborted))
        .unwrap();
    assert_eq!(
        result_without_copy(&mut c, d.assigned).status,
        CompletionStatus::Cancelled
    );
    assert!(core.is_finished());
}

#[test]
fn after_the_socket_ends_a_published_buffer_stays_pinned() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let (op, _ready) = copying(&mut c, &mut core, 0);
    core.socket_ended();
    assert!(core.has_pinned());
    assert!(!core.is_finished());
    assert_eq!(
        port.calls(),
        [Call::Put(op, PutRequestKind::Put), Call::Close]
    );
}

#[test]
fn a_copy_reported_after_the_socket_ended_is_passed_on() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let (op, ready) = copying(&mut c, &mut core, 0);
    core.socket_ended();
    let done = copy(&mut c, ready, Ok(()));
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(1));
    assert_eq!(
        port.calls()[1..],
        [Call::Close, Call::CopyDone(op, CopyOutcome::Success)]
    );
    assert!(!core.has_pinned());

    core.reply(op, ConnectorReply::Completed(Outcome::Aborted))
        .unwrap();
    assert_eq!(
        result_after_copy(&mut c, done).status,
        CompletionStatus::Cancelled
    );
    assert!(core.is_finished());
}

#[test]
fn a_buffer_offered_after_the_socket_ended_is_withheld() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let d = dispatch(&mut c, 0, get(b"key"));
    let op = d.operation();
    core.requests(requests(&[&d])).unwrap();
    core.socket_ended();
    core.reply(op, ConnectorReply::FromStore(buffer(20)))
        .unwrap();
    assert_eq!(
        port.calls()[1..],
        [Call::Close, Call::CopyDone(op, CopyOutcome::NotStarted)]
    );
    assert!(!core.has_pinned());
    let assigned = still_assigned(&mut c, d.assigned);

    core.reply(op, ConnectorReply::Completed(Outcome::CopyNotStarted))
        .unwrap();
    assert_eq!(port.calls().len(), 3);
    assert_eq!(
        result_without_copy(&mut c, assigned).status,
        CompletionStatus::Cancelled
    );
    assert!(core.is_finished());
}

#[test]
fn connector_exit_releases_every_pinned_buffer() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let (first, _first_ready) = copying(&mut c, &mut core, 0);
    let (second, _second_ready) = copying(&mut c, &mut core, 1);
    let unpublished = dispatch(&mut c, 2, put(b"other"));
    core.requests(requests(&[&unpublished])).unwrap();
    core.socket_ended();
    let before = port.calls().len();

    core.connector_gone();
    let mut exited = port.calls()[before..].to_vec();
    exited.sort_by_key(|call| match call {
        Call::CopyDone(op, _) => op.get(),
        other => panic!("unexpected call {other:?}"),
    });
    assert_eq!(
        exited,
        [
            Call::CopyDone(first, CopyOutcome::ConnectorExited),
            Call::CopyDone(second, CopyOutcome::ConnectorExited),
        ]
    );
    assert!(!core.has_pinned() && !core.is_finished());

    for op in [first, second, unpublished.operation()] {
        core.reply(op, ConnectorReply::Completed(Outcome::Aborted))
            .unwrap();
    }
    assert_eq!(port.calls().len(), before + 2);
    assert!(core.is_finished());
}

#[test]
fn closed_records_are_not_touched() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let (pinned, ready) = copying(&mut c, &mut core, 0);
    let offered = dispatch(&mut c, 1, put(b"one"));
    let finished = dispatch(&mut c, 2, put(b"two"));
    core.requests(requests(&[&offered, &finished])).unwrap();
    let _done = copy(&mut c, ready, Ok(()));
    core.close_records();
    let before = port.calls().len();

    // The copy report stays unread.
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(0));
    // A buffer is withheld; a terminal is not written.
    core.reply(offered.operation(), ConnectorReply::ToStore(buffer(32)))
        .unwrap();
    let rejected = Outcome::PutRejected(StartPutError::KeyAlreadyBound);
    core.reply(finished.operation(), ConnectorReply::Completed(rejected))
        .unwrap();
    core.reply(
        offered.operation(),
        ConnectorReply::Completed(Outcome::CopyNotStarted),
    )
    .unwrap();
    assert_eq!(
        port.calls()[before..],
        [Call::CopyDone(offered.operation(), CopyOutcome::NotStarted)]
    );
    let _ = still_assigned(&mut c, offered.assigned);
    let _ = still_assigned(&mut c, finished.assigned);
    // A request is not accepted.
    let late = dispatch(&mut c, 3, put(b"three"));
    core.requests(requests(&[&late])).unwrap();
    assert_eq!(port.calls().len(), before + 1);

    // The pinned buffer waits for the connector's exit.
    core.socket_ended();
    assert!(core.has_pinned());
    core.connector_gone();
    assert_eq!(
        port.calls()[before + 1..],
        [
            Call::Close,
            Call::CopyDone(pinned, CopyOutcome::ConnectorExited)
        ]
    );
    core.reply(pinned, ConnectorReply::Completed(Outcome::Aborted))
        .unwrap();
    assert!(core.is_finished());
}

/// Overwrites the shared state word of record `index`, as a connector that
/// breaks the protocol would.
fn corrupt_state(records: &PeerRecords, index: u32) {
    // Header and record stride of the completion memfd.
    let offset = 64 + index as usize * 128;
    let length = offset + 8;
    // SAFETY: a fresh shared mapping of the memfd, unmapped below; the state
    // word is 8-byte aligned and only accessed atomically.
    unsafe {
        let base = rustix::mm::mmap(
            std::ptr::null_mut(),
            length,
            rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE,
            rustix::mm::MapFlags::SHARED,
            records.mapping().as_fd(),
            0,
        )
        .unwrap();
        let state = &*base
            .cast::<u8>()
            .add(offset)
            .cast::<std::sync::atomic::AtomicU64>();
        state.store(0, std::sync::atomic::Ordering::Release);
        rustix::mm::munmap(base, length).unwrap();
    }
}

#[test]
fn a_peer_violation_closes_the_records_and_pins_the_buffer() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let (pinned, ready) = copying(&mut c, &mut core, 0);
    let waiting = dispatch(&mut c, 1, put(b"other"));
    core.requests(requests(&[&waiting])).unwrap();
    let _done = copy(&mut c, ready, Ok(()));
    corrupt_state(&core.peer, 0);
    let before = port.calls().len();

    let fault = core.drain_ready().unwrap_err();
    assert!(matches!(fault, SessionFault::Poll(_)), "{fault:?}");
    // No record call and no second fault.
    assert_eq!(core.drain_ready().unwrap(), Taken::Drained(0));
    core.reply(
        waiting.operation(),
        ConnectorReply::Completed(Outcome::Aborted),
    )
    .unwrap();
    let _ = still_assigned(&mut c, waiting.assigned);
    assert_eq!(port.calls().len(), before);

    core.socket_ended();
    assert!(core.has_pinned());
    core.connector_gone();
    assert_eq!(
        port.calls()[before..],
        [
            Call::Close,
            Call::CopyDone(pinned, CopyOutcome::ConnectorExited)
        ]
    );
    core.reply(pinned, ConnectorReply::Completed(Outcome::Aborted))
        .unwrap();
    assert!(core.is_finished());
}

#[test]
fn records_are_closed_by_the_task_or_by_a_poll_fault() {
    let port = FakePort::default();
    let (_c, p) = roles();
    let mut core = new_core(&port, p);
    assert!(!core.records_are_closed());
    core.close_records();
    assert!(core.records_are_closed());

    let (mut c, p) = roles();
    let mut core = new_core(&port, p);
    let (_pinned, ready) = copying(&mut c, &mut core, 0);
    let _done = copy(&mut c, ready, Ok(()));
    corrupt_state(&core.peer, 0);
    assert!(!core.records_are_closed());
    core.drain_ready().unwrap_err();
    assert!(core.records_are_closed());
}

#[test]
fn vram_requests_forward_memory_type_vram_to_the_port() {
    let (mut c, p) = roles();
    let port = FakePort::default();
    let mut core = new_core(&port, p);
    let vram_args = CopyArgs {
        length: 32,
        copy: WireCopy::Auto,
        device: WireDevice::Vram,
    };
    let d_put = dispatch(&mut c, 0, (b"k1".to_vec(), Request::Put(vram_args)));
    let d_upsert = dispatch(&mut c, 1, (b"k2".to_vec(), Request::Upsert(vram_args)));
    let d_get = dispatch(&mut c, 2, (b"k3".to_vec(), Request::Get(vram_args)));
    core.requests(requests(&[&d_put, &d_upsert, &d_get]))
        .unwrap();
    assert_eq!(
        *port.devices.borrow(),
        vec![MemoryType::Vram, MemoryType::Vram, MemoryType::Vram]
    );
    assert_eq!(
        port.calls(),
        vec![
            Call::Put(d_put.operation(), PutRequestKind::Put),
            Call::Put(d_upsert.operation(), PutRequestKind::Upsert),
            Call::Get(d_get.operation()),
        ]
    );
}
