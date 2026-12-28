// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests of the session task: a real handshake over a socket pair
//! and a real orchestrator, with the test as the connector and the Manager.

use std::ffi::c_void;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nixl_store_ipc::SealedMemfd;
use nixl_store_ipc::attach::{ClientAttachment, ConnectorAttachment, accept, attach};
use nixl_store_ipc::completion::CompletionMapping;
use nixl_store_ipc::session::{ConnectorChannel, Received, Request};
use nixl_store_types::api::Namespace;
use nixl_store_types::internal::{
    ClearResponse, CommitResponse, CompletionKind, CompletionMetadata, CompletionResult,
    CompletionStatus, IpcSessionId, RefusalDetail, SizeQueryResponse, StartGetResponse,
    StartPutError, StartPutResponse,
};

use super::*;
use crate::frontend::READ_BUDGET;
use crate::frontend::test_harness::{
    CAPACITY, Connector, LIMITS, LOCAL, NsClient, PATIENCE, STAGING, args, put,
};
use crate::orchestration::test_support::{block_staging, remote_slot};
use crate::orchestration::{ManagerRequest, ManagerResponse, OrchestrationConfig};

const SESSION: IpcSessionId = IpcSessionId::new(21);

impl NsClient {
    /// Attaches a connector and starts the session task for it.
    fn attach(&self) -> (Connector, RawRecords, SessionHandle) {
        let (connector, attachment, records) = handshake();
        let raw = RawRecords::new(&records);
        let task = self.spawn(attachment, records).unwrap();
        (Connector::new(connector), raw, task)
    }

    fn spawn(
        &self,
        attachment: ClientAttachment,
        records: PeerRecords,
    ) -> Result<SessionHandle, SessionError> {
        spawn_session(
            Arc::clone(&self.orchestrator),
            Arc::clone(&self.replies),
            attachment,
            records,
            LIMITS,
        )
    }

    /// Waits until the task has closed the session with the orchestrator.
    async fn session_closed(&self) {
        let deadline = Instant::now() + PATIENCE;
        while self.orchestrator.is_open(SESSION) {
            assert!(Instant::now() < deadline, "the session stayed open");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
}

/// Runs the handshake in process: the connector asks for `CAPACITY` records,
/// NSClient offers the staging and Local regions.
fn handshake() -> (ConnectorAttachment, ClientAttachment, PeerRecords) {
    let (connector, client) = UnixStream::pair().unwrap();
    let deadline = || Instant::now() + Duration::from_secs(10);
    let staging = SealedMemfd::create(c"staging", STAGING.length()).unwrap();
    let local = SealedMemfd::create(c"local", LOCAL.length()).unwrap();
    let namespace = Namespace::try_new(b"ns", LIMITS).unwrap();
    std::thread::scope(|scope| {
        let served = scope.spawn(|| {
            let request = accept(client, LIMITS, deadline()).unwrap();
            // SAFETY: each role is mapped once and used only through its API.
            let records =
                unsafe { CompletionMapping::create(SESSION, request.capacity()) }.unwrap();
            let attachment = request
                .offer(&records, &[(STAGING, &staging), (LOCAL, &local)])
                .unwrap();
            (attachment, records)
        });
        // SAFETY: as above.
        let connector = unsafe { attach(connector, &namespace, CAPACITY, deadline()) }.unwrap();
        let (attachment, records) = served.join().unwrap();
        (connector, attachment, records)
    })
}

/// Waits for the session task to end.
async fn ended(mut task: SessionHandle) {
    tokio::time::timeout(PATIENCE, task.join())
        .await
        .expect("the session task should end");
}

/// A request the orchestrator refuses at once, without the Manager: a PUT
/// of an empty value.
fn refused_at_once() -> Request {
    Request::Put(args(0))
}

/// A shared mapping of the completion memfd outside both roles, through
/// which a test breaks the protocol as a faulty connector would, or reads a
/// record's state. Offsets come from the header that
/// `docs/ipc-shared-completion.md` specifies.
struct RawRecords {
    base: *mut c_void,
    length: usize,
    /// The eventfd that wakes NSClient.
    to_nsclient: OwnedFd,
    /// The record table's offset and stride, from the header.
    table: usize,
    stride: usize,
    /// The summary words' offset in a directed area: after the record words,
    /// padded to 64 bytes.
    summary_after_records: usize,
}

// SAFETY: the mapping is only accessed through atomics.
unsafe impl Send for RawRecords {}

impl RawRecords {
    /// Header fields: the magic, the capacity (low half) and record stride
    /// (high half), the record table offset, and the offset of the directed
    /// area that NSClient reads.
    const MAGIC: usize = 0;
    const CAPACITY_AND_STRIDE: usize = 24;
    const TABLE: usize = 40;
    const TO_NSCLIENT_RECORDS: usize = 56;

    fn new(records: &PeerRecords) -> Self {
        let mapping = records.mapping();
        let length = rustix::fs::fstat(mapping.as_fd()).unwrap().st_size as usize;
        // SAFETY: a fresh shared mapping, unmapped on drop; the test touches
        // only aligned 8-byte words, atomically.
        let base = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                length,
                rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE,
                rustix::mm::MapFlags::SHARED,
                mapping.as_fd(),
                0,
            )
        }
        .unwrap();
        let [_, to_nsclient] = mapping.eventfds();
        let mut raw = Self {
            base,
            length,
            to_nsclient: rustix::io::fcntl_dupfd_cloexec(to_nsclient, 0).unwrap(),
            table: 0,
            stride: 0,
            summary_after_records: 0,
        };
        let header = |offset| raw.word(offset).load(Ordering::Relaxed);
        assert_eq!(header(Self::MAGIC).to_ne_bytes(), *b"NSCOMP03");
        let capacity_and_stride = header(Self::CAPACITY_AND_STRIDE);
        let capacity = (capacity_and_stride & 0xffff_ffff) as usize;
        let stride = (capacity_and_stride >> 32) as usize;
        let table = header(Self::TABLE) as usize;
        assert_eq!(capacity, CAPACITY as usize);
        (raw.table, raw.stride) = (table, stride);
        raw.summary_after_records = (capacity.div_ceil(64) * 8).next_multiple_of(64);
        raw
    }

    fn word(&self, offset: usize) -> &AtomicU64 {
        assert!(offset.is_multiple_of(8) && offset + 8 <= self.length);
        // SAFETY: in bounds and aligned, as checked; the mapping lives as long
        // as `self`.
        unsafe { &*self.base.cast::<u8>().add(offset).cast::<AtomicU64>() }
    }

    fn to_nsclient_records(&self) -> usize {
        self.word(Self::TO_NSCLIENT_RECORDS).load(Ordering::Relaxed) as usize
    }

    /// Sets the summary bit of the first record word, without a wakeup: the
    /// next publication does not ring, since it finds the bit set.
    fn hold_summary(&self) {
        let summary = self.to_nsclient_records() + self.summary_after_records;
        self.word(summary).fetch_or(1, Ordering::Release);
    }

    /// Marks record 63, past the capacity, as ready and wakes NSClient, whose
    /// next take of the ready records then fails.
    fn mark_past_capacity(&self) {
        self.word(self.to_nsclient_records())
            .fetch_or(1 << 63, Ordering::Release);
        self.hold_summary();
        rustix::io::write(&self.to_nsclient, &1_u64.to_ne_bytes()).unwrap();
    }

    /// The phase in the state word of record `index`: 3 is CopyDone, 4 is
    /// Completed.
    fn phase(&self, index: usize) -> u64 {
        self.word(self.table + index * self.stride)
            .load(Ordering::Acquire)
            & 7
    }
}

impl Drop for RawRecords {
    fn drop(&mut self) {
        // SAFETY: mapped in `new` with this length; no reference outlives `self`.
        unsafe { rustix::mm::munmap(self.base, self.length) }.unwrap();
    }
}

const BUFFER_READY: u64 = 2;
const COPY_DONE: u64 = 3;
const COMPLETED: u64 = 4;

#[tokio::test(flavor = "multi_thread")]
async fn a_put_is_stored_end_to_end_and_detach_ends_the_session() {
    let mut nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;
    let done = connector.copy(ready);
    let commit = nsclient.manager_request().await;
    assert!(matches!(commit, ManagerRequest::Commit(_)), "{commit:?}");
    nsclient.answer(
        2,
        ManagerResponse::Commit(CommitResponse::Committed { publish: None }),
    );
    let result = connector.result_after_copy(done).await;
    assert_eq!(result.status, CompletionStatus::Success);
    assert!(matches!(result.metadata, CompletionMetadata::Placement(_)));

    connector.detach();
    ended(task).await;
    assert!(
        nsclient.replies.register(SESSION).is_some(),
        "the task unregisters its session"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_get_is_read_end_to_end() {
    let mut nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, Request::Get(args(64)));
    connector.request(vec![item]);
    let request = nsclient.manager_request().await;
    assert!(
        matches!(request, ManagerRequest::StartGet(_)),
        "{request:?}"
    );
    nsclient.answer(
        1,
        ManagerResponse::StartGet(StartGetResponse::Acquired {
            buffer: remote_slot(10),
        }),
    );
    let ready = connector.buffer(assigned).await;
    let done = connector.copy(ready);
    let result = connector.result_after_copy(done).await;
    assert_eq!(
        result,
        CompletionResult {
            kind: CompletionKind::Get,
            status: CompletionStatus::Success,
            metadata: CompletionMetadata::Length(10),
        }
    );
    connector.detach();
    ended(task).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_manager_rejection_the_upsert_cannot_have_ends_as_a_backend_failure() {
    use nixl_store_types::internal::{StartPutError, StartPutResponse};
    let mut nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, Request::Upsert(args(10)));
    connector.request(vec![item]);
    let request = nsclient.manager_request().await;
    assert!(
        matches!(request, ManagerRequest::StartPut(_)),
        "{request:?}"
    );
    // The records allow KeyAlreadyBound for a Put only.
    nsclient.answer(
        1,
        ManagerResponse::StartPut(StartPutResponse::Rejected {
            error: StartPutError::KeyAlreadyBound,
        }),
    );
    let result = connector.result_without_copy(assigned).await;
    assert_eq!(
        result.status,
        CompletionStatus::ResolveRefusal(RefusalDetail::BackendFailure)
    );
    connector.detach();
    ended(task).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_retired_record_is_served_while_its_finished_put_still_aborts() {
    use nixl_store_types::internal::{Placement, StartPutResponse};
    let mut nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    // Every record is in use.
    let mut assigned = Vec::new();
    let mut items = Vec::new();
    for index in 0..CAPACITY {
        let (item, dispatched) = connector.dispatch(index, put());
        items.push(item);
        assigned.push(dispatched);
    }
    connector.request(items);
    for _ in 0..CAPACITY {
        let request = nsclient.manager_request().await;
        assert!(
            matches!(request, ManagerRequest::StartPut(_)),
            "{request:?}"
        );
    }
    // The key of the first Put is bound: NSClient rejects it and cancels the
    // placement, and the AbortPut stays unanswered.
    nsclient.answer(
        1,
        ManagerResponse::StartPut(StartPutResponse::Update {
            placement: Placement::Global {
                buffer: remote_slot(10),
            },
            base_version: remote_slot(10).slot_ref(),
        }),
    );
    let first = assigned.remove(0);
    assert_eq!(
        connector.result_without_copy(first).await.status,
        CompletionStatus::ResolveRefusal(RefusalDetail::KeyAlreadyBound)
    );
    let abort = nsclient.manager_request().await;
    assert!(matches!(abort, ManagerRequest::AbortPut(_)), "{abort:?}");

    // The connector retired record 0 and uses it again.
    let (item, again) = connector.dispatch(0, put());
    connector.request(vec![item]);
    let request = nsclient.manager_request().await;
    assert!(
        matches!(request, ManagerRequest::StartPut(_)),
        "the reused record is admitted, not refused as Busy: {request:?}"
    );
    drop((again, assigned, task));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_size_query_and_a_clear_are_answered_end_to_end() {
    let mut nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    let (query, query_assigned) = connector.dispatch(0, Request::SizeQuery);
    connector.request(vec![query]);
    let request = nsclient.manager_request().await;
    assert!(
        matches!(request, ManagerRequest::SizeQuery(_)),
        "{request:?}"
    );
    nsclient.answer(
        1,
        ManagerResponse::SizeQuery(SizeQueryResponse::Size { value_length: 42 }),
    );
    assert_eq!(
        connector.result_without_copy(query_assigned).await,
        CompletionResult {
            kind: CompletionKind::SizeQuery,
            status: CompletionStatus::Success,
            metadata: CompletionMetadata::Length(42),
        }
    );

    let (clear, clear_assigned) = connector.dispatch(1, Request::Clear);
    connector.request(vec![clear]);
    let request = nsclient.manager_request().await;
    assert!(matches!(request, ManagerRequest::Clear(_)), "{request:?}");
    nsclient.answer(2, ManagerResponse::Clear(ClearResponse::Completed));
    assert_eq!(
        connector.result_without_copy(clear_assigned).await,
        CompletionResult {
            kind: CompletionKind::Clear,
            status: CompletionStatus::Success,
            metadata: CompletionMetadata::None,
        }
    );
    connector.detach();
    ended(task).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_done_after_eof_releases_staging() {
    let mut nsclient = NsClient::start();
    // One of the two slots stays taken: the other is free only if the PUT
    // gives it back.
    let _blocker = block_staging(nsclient.orchestrator.staging());
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;
    connector.hang_up();
    nsclient.session_closed().await;
    assert!(!nsclient.staging_is_free());

    // A surviving connector reports its copy after the socket ended.
    let done = connector.copy(ready);
    let abort = nsclient.manager_request().await;
    assert!(matches!(abort, ManagerRequest::AbortPut(_)), "{abort:?}");
    let result = connector.result_after_copy(done).await;
    assert_eq!(result.status, CompletionStatus::Cancelled);
    ended(task).await;
    assert!(nsclient.staging_is_free());
}

#[tokio::test(flavor = "multi_thread")]
async fn connector_exit_releases_staging() {
    let mut nsclient = NsClient::start();
    let _blocker = block_staging(nsclient.orchestrator.staging());
    let (mut connector, raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;
    connector.hang_up();
    nsclient.session_closed().await;
    assert!(
        !nsclient.staging_is_free(),
        "EOF does not release the buffer"
    );

    // The exit: the connector's lock ends with its last mapping and token.
    drop(ready);
    drop(connector);
    ended(task).await;
    assert!(nsclient.staging_is_free());
    // The record of an abandoned operation is not touched.
    assert_eq!(
        raw.phase(0),
        BUFFER_READY,
        "the record is not touched again"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn connector_exit_releases_staging_while_a_copy_of_its_socket_lives_on() {
    let mut nsclient = NsClient::start();
    let _blocker = block_staging(nsclient.orchestrator.staging());
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;
    // A copy of the socket descriptor outlives the connector, as in a child
    // that fork created: NSClient sees no end of file.
    let inherited = rustix::io::dup(connector.channel.as_ref().unwrap().as_fd()).unwrap();

    // The exit: the connector's lock ends with its last mapping and token.
    drop(ready);
    drop(connector);
    ended(task).await;
    assert!(nsclient.staging_is_free());
    assert!(!nsclient.orchestrator.is_open(SESSION));
    drop(inherited);
}

#[tokio::test(flavor = "multi_thread")]
async fn one_frame_on_an_idle_socket_is_served() {
    let mut nsclient = NsClient::start();
    let (mut connector, _raw, _task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    // One frame, and nothing after it: the socket stays open and idle.
    connector.request(vec![item]);
    nsclient.place(1).await;
    let _ready = connector.buffer(assigned).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_driver_for_the_same_session_is_refused() {
    let nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    // A served request shows that the first task is running.
    let (item, assigned) = connector.dispatch(0, refused_at_once());
    connector.request(vec![item]);
    connector.result_without_copy(assigned).await;

    let (_second, attachment, records) = handshake();
    let refused = nsclient.spawn(attachment, records);
    assert!(
        matches!(refused, Err(SessionError::AlreadyRegistered)),
        "{refused:?}"
    );

    // The first session is unaffected.
    let (item, assigned) = connector.dispatch(1, refused_at_once());
    connector.request(vec![item]);
    connector.result_without_copy(assigned).await;
    connector.detach();
    ended(task).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_ends_an_idle_session() {
    let nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, refused_at_once());
    connector.request(vec![item]);
    connector.result_without_copy(assigned).await;

    task.stop();
    connector.sees_eof().await;
    nsclient.session_closed().await;
    ended(task).await;
    assert!(
        nsclient.replies.register(SESSION).is_some(),
        "the reply queue is unregistered"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_join_can_be_repeated_and_a_second_join_returns_at_once() {
    let nsclient = NsClient::start();
    let (mut connector, _raw, mut task) = nsclient.attach();
    let waited = tokio::time::timeout(Duration::from_millis(10), task.join()).await;
    assert!(waited.is_err(), "the session runs until it is stopped");

    task.stop();
    connector.sees_eof().await;
    nsclient.session_closed().await;
    tokio::time::timeout(PATIENCE, task.join())
        .await
        .expect("the session task should end");
    assert!(task.is_finished());
    tokio::time::timeout(PATIENCE, task.join())
        .await
        .expect("a second join returns at once");
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_keeps_a_published_buffer_pinned_until_its_copy_report() {
    let mut nsclient = NsClient::start();
    let _blocker = block_staging(nsclient.orchestrator.staging());
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;

    task.stop();
    connector.sees_eof().await;
    nsclient.session_closed().await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!nsclient.staging_is_free());
    assert!(!task.is_finished(), "the task waits for the buffer");

    let done = connector.copy(ready);
    let abort = nsclient.manager_request().await;
    assert!(matches!(abort, ManagerRequest::AbortPut(_)), "{abort:?}");
    let result = connector.result_after_copy(done).await;
    assert_eq!(result.status, CompletionStatus::Cancelled);
    ended(task).await;
    assert!(nsclient.staging_is_free());
    assert!(nsclient.replies.register(SESSION).is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_the_handle_leaves_the_session_served() {
    let nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    drop(task);

    let (item, assigned) = connector.dispatch(0, refused_at_once());
    connector.request(vec![item]);
    connector.result_without_copy(assigned).await;
    assert!(nsclient.orchestrator.is_open(SESSION));
    connector.detach();
    nsclient.session_closed().await;
    let deadline = Instant::now() + PATIENCE;
    while nsclient.replies.register(SESSION).is_none() {
        assert!(
            Instant::now() < deadline,
            "the reply queue stayed registered"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Takes an OFD read lock on the whole of `fd`, waiting for a conflicting lock
/// to go.
fn read_lock_waiting(fd: &OwnedFd) {
    use std::os::fd::AsRawFd;
    // SAFETY: `flock` is plain data, valid when zeroed.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    lock.l_type = libc::F_RDLCK as _;
    lock.l_whence = libc::SEEK_SET as _;
    // SAFETY: the fd is open, and `lock` is a valid `flock`.
    let locked = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_OFD_SETLKW, &raw mut lock) };
    assert_eq!(locked, 0, "{}", std::io::Error::last_os_error());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wrong_lock_keeps_buffers_pinned_until_it_goes() {
    let mut nsclient = NsClient::start();
    let _blocker = block_staging(nsclient.orchestrator.staging());
    let (connector, attachment, records) = handshake();
    // A description of the liveness memfd of its own, opened through /proc.
    let path = format!("/proc/self/fd/{}", {
        use std::os::fd::AsRawFd;
        attachment.peer_liveness.as_fd().as_raw_fd()
    });
    let wrong: OwnedFd = std::fs::File::open(path).unwrap().into();
    let task = nsclient.spawn(attachment, records).unwrap();
    let mut connector = Connector::new(connector);
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;
    // The socket outlives the connector, so the session stays open and the
    // driver checks the lock once per second.
    let inherited = rustix::io::dup(connector.channel.as_ref().unwrap().as_fd()).unwrap();

    // A read lock replaces the connector's write lock as the connector exits.
    let waiter = std::thread::spawn(move || {
        read_lock_waiting(&wrong);
        wrong
    });
    drop(ready);
    drop(connector);
    let wrong = waiter.join().unwrap();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert!(
        !nsclient.staging_is_free(),
        "a wrong lock is no evidence of the exit"
    );
    assert!(!task.is_finished());

    // The wrong lock goes: the lock is free, and the exit is proven.
    drop(wrong);
    ended(task).await;
    assert!(nsclient.staging_is_free());
    drop(inherited);
}

#[test]
fn a_wrong_lock_keeps_buffers_pinned() {
    assert_eq!(
        liveness_action(Err(LivenessError::WrongLock)),
        LivenessAction::KeepAndWarn
    );
    assert_eq!(
        liveness_action(Err(LivenessError::Io(rustix::io::Errno::BADF))),
        LivenessAction::KeepAndWarn
    );
    assert_eq!(liveness_action(Ok(PeerState::Alive)), LivenessAction::Keep);
    assert_eq!(liveness_action(Ok(PeerState::Gone)), LivenessAction::Gone);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_protocol_fault_ends_the_session() {
    let mut nsclient = NsClient::start();
    let (mut connector, _raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;

    // A Requests message without items is a protocol fault: the session
    // closes, and the copy is reported after closure.
    connector.request(Vec::new());
    nsclient.session_closed().await;
    connector.sees_eof().await;
    let done = connector.copy(ready);
    let abort = nsclient.manager_request().await;
    assert!(matches!(abort, ManagerRequest::AbortPut(_)), "{abort:?}");
    let result = connector.result_after_copy(done).await;
    assert_eq!(result.status, CompletionStatus::Cancelled);
    ended(task).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_records_fault_stops_record_access_until_the_connector_exits() {
    let mut nsclient = NsClient::start();
    let _blocker = block_staging(nsclient.orchestrator.staging());
    let (mut connector, raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;

    raw.mark_past_capacity();
    // The fault closes the session and shuts the socket down; the copy
    // report is not read any more.
    nsclient.session_closed().await;
    connector.sees_eof().await;
    let done = connector.copy(ready);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!nsclient.staging_is_free());
    assert!(!task.is_finished());

    drop(done);
    drop(connector);
    ended(task).await;
    assert!(nsclient.staging_is_free());
    assert_eq!(raw.phase(0), COPY_DONE, "the record is not finished");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_done_published_just_before_exit_keeps_its_outcome() {
    let mut nsclient = NsClient::start();
    let (mut connector, raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;
    connector.hang_up();
    nsclient.session_closed().await;

    // CopyDone without a wakeup, then the exit: only the drain before the
    // exit is acted on finds the report.
    raw.hold_summary();
    let done = connector.copy(ready);
    drop(done);
    drop(connector);
    ended(task).await;
    assert_eq!(
        raw.phase(0),
        COMPLETED,
        "the copy was passed on, so the record was finished"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fault_after_the_socket_ended_is_only_logged() {
    let mut nsclient = NsClient::start();
    let _blocker = block_staging(nsclient.orchestrator.staging());
    let (mut connector, raw, task) = nsclient.attach();
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;
    connector.hang_up();
    nsclient.session_closed().await;

    raw.mark_past_capacity();
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!nsclient.staging_is_free());
    assert!(!task.is_finished());
    drop(ready);
    drop(connector);
    ended(task).await;
    assert!(nsclient.staging_is_free());
}

#[tokio::test(flavor = "multi_thread")]
async fn records_of_another_session_or_capacity_are_refused() {
    let nsclient = NsClient::start();
    for (session, capacity) in [(IpcSessionId::new(99), CAPACITY), (SESSION, CAPACITY + 1)] {
        let (_connector, attachment, _records) = handshake();
        // SAFETY: the role is mapped once and used only through its API.
        let other = unsafe { CompletionMapping::create(session, capacity) }.unwrap();
        assert!(matches!(
            nsclient.spawn(attachment, other),
            Err(SessionError::RecordsMismatch)
        ));
        assert!(!nsclient.orchestrator.is_open(SESSION));
        assert!(nsclient.replies.register(SESSION).is_some());
        nsclient.replies.unregister(SESSION);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_open_unregisters_the_session() {
    let nsclient = NsClient::start();
    nsclient
        .orchestrator
        .open_session(SESSION, Namespace::try_new(b"ns", LIMITS).unwrap(), LIMITS)
        .unwrap();
    let (connector, attachment, records) = handshake();
    let refused = nsclient.spawn(attachment, records);
    assert!(matches!(refused, Err(SessionError::Open(_))), "{refused:?}");
    assert!(nsclient.replies.register(SESSION).is_some());
    let mut channel = ConnectorChannel::new(connector.stream).unwrap();
    assert_eq!(
        channel.read(&mut Vec::new(), READ_BUDGET).unwrap(),
        Received::Eof { after_final: false },
        "the socket is dropped"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_proposed_put_rejected_by_the_manager_completes_after_the_copy() {
    let mut nsclient = NsClient::start_with(OrchestrationConfig {
        local_proposals: true,
        ..OrchestrationConfig::default()
    });
    let (mut connector, _raw, mut task) = nsclient.attach();
    for (index, request, error, expected) in [
        (
            0,
            put(),
            StartPutError::KeyAlreadyBound,
            CompletionStatus::ResolveRefusal(RefusalDetail::KeyAlreadyBound),
        ),
        (
            1,
            Request::Upsert(args(32)),
            StartPutError::MutationContention,
            CompletionStatus::MutationContention,
        ),
    ] {
        let (item, assigned) = connector.dispatch(index, request);
        connector.request(vec![item]);

        let seq = u64::from(index) + 1;
        let start = nsclient.manager_request().await;
        assert!(
            matches!(&start, ManagerRequest::StartPut(req) if req.local_proposal().is_some()),
            "{start:?}"
        );
        // The proposed Local slot is published before the Manager answers, so
        // the connector copies into it and reports CopyDone while StartPut is
        // pending.
        let ready = connector.buffer(assigned).await;
        let done = connector.copy_in(ready, LOCAL);

        nsclient.answer(
            seq,
            ManagerResponse::StartPut(StartPutResponse::Rejected { error }),
        );
        let result = tokio::select! {
            result = connector.result_after_copy(done) => result,
            () = task.join() => panic!("the session task ended before completing the record"),
        };
        assert_eq!(result.status, expected);
    }
    assert_eq!(
        nsclient.orchestrator.local_slots().counts()[0].1,
        crate::SlotCounts::default()
    );

    connector.detach();
    ended(task).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_withheld_proposed_put_finishes_as_cancelled_on_manager_loss() {
    use nixl_store_ipc::session::Requests;
    use nixl_store_types::internal::{AbortPutRequest, Placement, RpcSessionId};

    // Accepted-then-loss-before-withhold is covered deterministically in
    // put::tests::manager_lost_while_proposed_pending_orphans_after_copy;
    // here `(true, false)` waits for the `Allocated` abort before switching
    // sessions so `ShardEnv::manager_session` cannot outrun `LocalAccepted`.
    for (accepted, loss_before_withhold) in [(false, false), (false, true), (true, false)] {
        let mut nsclient = NsClient::start_with(OrchestrationConfig {
            local_proposals: true,
            ..OrchestrationConfig::default()
        });
        let (connector_att, attachment, records) = handshake();
        let mut connector = Connector::new(connector_att);
        let mut replies = nsclient.replies.register(SESSION).unwrap();
        nsclient
            .orchestrator
            .open_session(SESSION, attachment.namespace.clone(), LIMITS)
            .unwrap();
        let mut core = SessionCore::new(
            OrchestratorSession {
                orchestrator: Arc::clone(&nsclient.orchestrator),
                session: SESSION,
            },
            records,
            SESSION,
            attachment.namespace,
            LIMITS,
        );

        let (item, assigned) = connector.dispatch(0, put());
        core.requests(Requests { items: vec![item] }).unwrap();

        let ManagerRequest::StartPut(start) = nsclient.manager_request().await else {
            panic!("expected StartPut");
        };
        let proposal = start.local_proposal().unwrap().buffer();
        if accepted {
            nsclient.answer(
                1,
                ManagerResponse::StartPut(StartPutResponse::Put {
                    placement: Placement::LocalAccepted { buffer: proposal },
                }),
            );
        }

        // Socket EOF arrives before ToStore reaches SessionCore, so ToStore is
        // withheld and reports CopyDone(NotStarted).
        core.socket_ended();
        if loss_before_withhold {
            nsclient
                .orchestrator
                .manager_session_changed(RpcSessionId::new(99));
        }
        let (op, to_store) = tokio::time::timeout(PATIENCE, replies.recv())
            .await
            .expect("the orchestrator should publish ToStore")
            .expect("the session reply channel is open");
        core.reply(op, to_store).unwrap();
        let (op, completed) = tokio::time::timeout(PATIENCE, replies.recv())
            .await
            .expect("CopyDone(NotStarted) should finish the PUT reply")
            .expect("the session reply channel is open");
        core.reply(op, completed).unwrap();
        if accepted {
            let abort = nsclient.manager_request().await;
            assert!(
                matches!(
                    abort,
                    ManagerRequest::AbortPut(AbortPutRequest::Allocated { .. })
                ),
                "expected Allocated AbortPut, got {abort:?}"
            );
        }
        if !loss_before_withhold {
            nsclient
                .orchestrator
                .manager_session_changed(RpcSessionId::new(99));
        }

        let result = connector.result_without_copy(assigned).await;
        assert_eq!(
            result.status,
            CompletionStatus::Cancelled,
            "accepted={accepted}, loss_before_withhold={loss_before_withhold}"
        );
        assert!(core.is_finished());
        drop(core);
        let local_slots = Arc::clone(nsclient.orchestrator.local_slots());
        let orchestrator = Arc::into_inner(nsclient.orchestrator).unwrap();
        tokio::time::timeout(PATIENCE, orchestrator.shutdown())
            .await
            .unwrap();
        assert_eq!(local_slots.counts()[0].1.orphaned, 1);
    }
}
