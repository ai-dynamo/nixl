// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of the listener: its socket path rules, and connectors attaching
//! through it, with the test as the connector and the Manager.

use std::io::{Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener as StdListener, UnixStream};
use std::time::Instant;

use nixl_store_ipc::attach::{AttachRejection, ConnectorAttachment, HandshakeError, attach};
use nixl_store_types::api::Namespace;
use nixl_store_types::internal::{
    CommitResponse, CompletionMetadata, CompletionStatus, IpcOperationId, IpcSessionId,
};
use tempfile::TempDir;

use super::accept::{AcceptAction, Backoff, after_accept_error};
use super::*;
use crate::frontend::test_harness::{
    CAPACITY, Connector, LIMITS, NsClient, PATIENCE, STAGING, put,
};
use crate::frontend::{StopOutcome, shut_down};
use crate::orchestration::test_support::{Sent, object_id};
use crate::orchestration::{ManagerRequest, ManagerResponse, OrchestrationConfig};

/// A listener on `path` with no regions, over a fresh in-process NSClient.
fn bind(path: &Path) -> Result<IpcListener, ListenerError> {
    let nsclient = NsClient::start();
    IpcListener::bind(
        path,
        ListenerConfig::default(),
        Arc::clone(&nsclient.orchestrator),
        Arc::clone(&nsclient.replies),
        OfferedRegions::new(Vec::new()).unwrap(),
        LIMITS,
    )
}

fn socket_path() -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nsclient.sock");
    (dir, path)
}

fn is_socket(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_socket())
}

#[tokio::test]
async fn bind_creates_the_socket_and_drop_unlinks_it() {
    let (_dir, path) = socket_path();
    let listener = bind(&path).unwrap();
    assert_eq!(listener.path(), path);
    assert!(is_socket(&path));
    drop(listener);
    assert!(!path.exists());
}

#[tokio::test]
async fn a_stale_socket_is_replaced() {
    let (_dir, path) = socket_path();
    drop(StdListener::bind(&path).unwrap());
    assert!(
        is_socket(&path),
        "the file stays after the listener is gone"
    );
    let listener = bind(&path).unwrap();
    assert!(UnixStream::connect(&path).is_ok());
    drop(listener);
}

#[tokio::test]
async fn a_live_listener_path_is_in_use() {
    let (_dir, path) = socket_path();
    let first = bind(&path).unwrap();
    match bind(&path) {
        Err(ListenerError::InUse(in_use)) => assert_eq!(in_use, path),
        other => panic!("expected InUse, got {other:?}"),
    }
    assert!(UnixStream::connect(&path).is_ok());
    drop(first);
}

#[tokio::test]
async fn a_regular_file_is_not_replaced() {
    let (_dir, path) = socket_path();
    std::fs::write(&path, b"precious").unwrap();
    match bind(&path) {
        Err(ListenerError::NotASocket(file)) => assert_eq!(file, path),
        other => panic!("expected NotASocket, got {other:?}"),
    }
    assert_eq!(std::fs::read(&path).unwrap(), b"precious");
}

#[tokio::test]
async fn bind_in_a_missing_directory_fails() {
    let (_dir, path) = socket_path();
    let path = path.join("missing").join("nsclient.sock");
    assert!(matches!(bind(&path), Err(ListenerError::Io(_))));
}

#[tokio::test]
async fn drop_leaves_a_replaced_path_alone() {
    let (_dir, path) = socket_path();
    let listener = bind(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let newer = StdListener::bind(&path).unwrap();
    drop(listener);
    assert!(is_socket(&path), "the newer socket file is still there");
    drop(newer);
}

#[test]
fn offered_regions_must_fit_one_offer() {
    let memfd = || SealedMemfd::create(c"staging", STAGING.length()).unwrap();
    let other = IpcRegionInfo::new(
        RegionId::new(2),
        IpcRegionKind::Staging,
        STAGING.length(),
        STAGING.pool_epoch(),
    );
    assert!(OfferedRegions::new(vec![(STAGING, memfd()), (other, memfd())]).is_ok());

    assert!(matches!(
        OfferedRegions::new(vec![(STAGING, memfd()), (STAGING, memfd())]),
        Err(RegionsError::DuplicateId(id)) if id == STAGING.region_id()
    ));
    let shared = memfd();
    assert!(matches!(
        OfferedRegions::new(vec![(STAGING, shared.try_clone().unwrap()), (other, shared)]),
        Err(RegionsError::SameFile(first, second))
            if first == STAGING.region_id() && second == other.region_id()
    ));
    let short = SealedMemfd::create(c"staging", STAGING.length() / 2).unwrap();
    assert!(matches!(
        OfferedRegions::new(vec![(STAGING, short)]),
        Err(RegionsError::LengthMismatch(id)) if id == STAGING.region_id()
    ));
    let one = memfd();
    let too_many = (0..=MAX_REGIONS as u64)
        .map(|id| {
            let info = IpcRegionInfo::new(
                RegionId::new(id),
                IpcRegionKind::Staging,
                STAGING.length(),
                STAGING.pool_epoch(),
            );
            (info, one.try_clone().unwrap())
        })
        .collect();
    assert!(matches!(
        OfferedRegions::new(too_many),
        Err(RegionsError::TooMany(count)) if count == MAX_REGIONS + 1
    ));
}

/// A listener on `path` over `nsclient`, offering the staging region of the
/// harness's staging pool.
fn listen(nsclient: &NsClient, path: &Path, config: ListenerConfig) -> IpcListener {
    let memfd = SealedMemfd::create(c"staging", STAGING.length()).unwrap();
    IpcListener::bind(
        path,
        config,
        Arc::clone(&nsclient.orchestrator),
        Arc::clone(&nsclient.replies),
        OfferedRegions::new(vec![(STAGING, memfd)]).unwrap(),
        LIMITS,
    )
    .unwrap()
}

/// An in-process NSClient whose orchestrator admits at most `max_sessions`.
fn nsclient_with(max_sessions: usize) -> NsClient {
    NsClient::start_with(OrchestrationConfig {
        max_sessions,
        ..OrchestrationConfig::default()
    })
}

/// Attaches to the listener on `path`, asking for `capacity` records. The
/// connector's own deadline is long: it may wait in the accept queue.
async fn connect(path: &Path, capacity: u32) -> Result<ConnectorAttachment, HandshakeError> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let stream = UnixStream::connect(&path).map_err(HandshakeError::Socket)?;
        let namespace = Namespace::try_new(b"ns", LIMITS).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        // SAFETY: each role is mapped once and used only through its API.
        unsafe { attach(stream, &namespace, capacity, deadline) }
    })
    .await
    .unwrap()
}

/// Attaches, retrying while the listener refuses (a slot is freed only once
/// the connection task has seen its session task end), up to `PATIENCE`.
async fn connect_when_free(path: &Path) -> ConnectorAttachment {
    let deadline = Instant::now() + PATIENCE;
    loop {
        match connect(path, CAPACITY).await {
            Ok(attachment) => return attachment,
            Err(HandshakeError::Rejected(AttachRejection::Refused)) => {}
            Err(error) => panic!("expected an attachment or Refused, got {error:?}"),
        }
        assert!(Instant::now() < deadline, "the listener kept refusing");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Waits until the orchestrator has opened `session`: the connector's
/// `attach` returns once it sent Attached, before NSClient starts the session.
async fn opens(nsclient: &NsClient, session: IpcSessionId) {
    let deadline = Instant::now() + PATIENCE;
    while !nsclient.orchestrator.is_open(session) {
        assert!(Instant::now() < deadline, "the session did not open");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Waits until the listener counts no session: every slot is free.
async fn no_session_counted(listener: &IpcListener, nsclient: &NsClient) {
    let deadline = Instant::now() + PATIENCE;
    while listener.state.slots.available_permits() != nsclient.orchestrator.max_sessions() {
        assert!(
            Instant::now() < deadline,
            "the listener still counts a session"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_put_through_the_listener_is_stored_end_to_end() {
    let mut nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listen(&nsclient, &path, ListenerConfig::default());
    let attachment = connect(&path, CAPACITY).await.unwrap();
    assert_eq!(attachment.regions.len(), 1);
    assert_eq!(attachment.regions[0].info(), STAGING);
    let session = attachment.session;
    opens(&nsclient, session).await;
    let mut connector = Connector::new(attachment);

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
    no_session_counted(&listener, &nsclient).await;
    assert!(!nsclient.orchestrator.is_open(session));
}

#[tokio::test(flavor = "multi_thread")]
async fn two_connectors_get_distinct_session_ids() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let _listener = listen(&nsclient, &path, ListenerConfig::default());
    let first = connect(&path, CAPACITY).await.unwrap();
    let second = connect(&path, CAPACITY).await.unwrap();
    assert_ne!(first.session, second.session);
    opens(&nsclient, first.session).await;
    opens(&nsclient, second.session).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_handshake_limit_beyond_the_semaphore_counts_as_its_maximum() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let config = ListenerConfig {
        max_handshakes: NonZeroUsize::MAX,
        ..ListenerConfig::default()
    };
    let listener = listen(&nsclient, &path, config);
    let attached = connect(&path, CAPACITY).await.unwrap();
    opens(&nsclient, attached.session).await;
    assert!(listener.failure().borrow().is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_deadline_beyond_the_clock_fails_handshakes_without_a_panic() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let config = ListenerConfig {
        handshake_deadline: Duration::MAX,
        ..ListenerConfig::default()
    };
    let listener = listen(&nsclient, &path, config);
    assert!(connect(&path, CAPACITY).await.is_err());
    assert!(connect(&path, CAPACITY).await.is_err());
    no_session_counted(&listener, &nsclient).await;
    // A panic of a connection task would be raised again here.
    assert_eq!(listener.shutdown(PATIENCE).await, ShutdownOutcome::Clean);
}

#[tokio::test(flavor = "multi_thread")]
async fn capacity_is_clamped_to_max_records_and_never_raised() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let config = ListenerConfig {
        max_records: NonZeroU32::new(8).unwrap(),
        ..ListenerConfig::default()
    };
    let _listener = listen(&nsclient, &path, config);
    let large = connect(&path, 4096).await.unwrap();
    assert_eq!(large.records.mapping().capacity(), 8);
    let small = connect(&path, 2).await.unwrap();
    assert_eq!(small.records.mapping().capacity(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_session_limit_rejects_before_offer() {
    let nsclient = nsclient_with(1);
    let (_dir, path) = socket_path();
    let _listener = listen(&nsclient, &path, ListenerConfig::default());
    let mut first = Connector::new(connect(&path, CAPACITY).await.unwrap());
    match connect(&path, CAPACITY).await {
        Err(HandshakeError::Rejected(AttachRejection::Refused)) => {}
        other => panic!(
            "expected Rejected(Refused), got {:?}",
            other.map(|a| a.session)
        ),
    }
    first.detach();
    let third = connect_when_free(&path).await;
    opens(&nsclient, third.session).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_silent_peer_does_not_stall_others() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let config = ListenerConfig {
        handshake_deadline: Duration::from_secs(5),
        max_handshakes: NonZeroUsize::new(2).unwrap(),
        ..ListenerConfig::default()
    };
    let _listener = listen(&nsclient, &path, config);
    let _silent = UnixStream::connect(&path).unwrap();
    let attachment = tokio::time::timeout(PATIENCE, connect(&path, CAPACITY))
        .await
        .expect("the connector should attach while the silent peer waits")
        .unwrap();
    opens(&nsclient, attachment.session).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_silent_peer_holds_its_permit_until_its_deadline() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let deadline = Duration::from_millis(300);
    let config = ListenerConfig {
        handshake_deadline: deadline,
        max_handshakes: NonZeroUsize::new(1).unwrap(),
        ..ListenerConfig::default()
    };
    let _listener = listen(&nsclient, &path, config);
    let start = Instant::now();
    let _silent = UnixStream::connect(&path).unwrap();
    let attachment = tokio::time::timeout(deadline + PATIENCE, connect(&path, CAPACITY))
        .await
        .expect("the connector should attach after the silent peer's deadline")
        .unwrap();
    assert!(
        start.elapsed() >= deadline,
        "attached after {:?}, before the silent peer's deadline",
        start.elapsed()
    );
    opens(&nsclient, attachment.session).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_malformed_hello_is_rejected_and_reserves_nothing() {
    let nsclient = nsclient_with(1);
    let (_dir, path) = socket_path();
    let _listener = listen(&nsclient, &path, ListenerConfig::default());
    let mut raw = UnixStream::connect(&path).unwrap();
    raw.set_read_timeout(Some(PATIENCE)).unwrap();
    // A whole frame of 12 bytes whose payload is no version number.
    let mut garbage = [0xff; 16];
    garbage[..4].copy_from_slice(&12u32.to_le_bytes());
    raw.write_all(&garbage).unwrap();
    let mut length = [0; 4];
    raw.read_exact(&mut length)
        .expect("NSClient should reply with a frame");
    let mut reply = vec![0; u32::from_le_bytes(length) as usize];
    raw.read_exact(&mut reply).unwrap();
    assert!(!reply.is_empty());
    let mut rest = Vec::new();
    raw.read_to_end(&mut rest)
        .expect("NSClient should close the connection after the reply");
    assert!(rest.is_empty(), "nothing follows Rejected");

    let attachment = tokio::time::timeout(PATIENCE, connect(&path, CAPACITY))
        .await
        .expect("the connector should attach")
        .unwrap();
    opens(&nsclient, attachment.session).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_connector_hanging_up_after_attached_frees_its_slot() {
    let nsclient = nsclient_with(1);
    let (_dir, path) = socket_path();
    let _listener = listen(&nsclient, &path, ListenerConfig::default());
    drop(connect(&path, CAPACITY).await.unwrap());
    let second = connect_when_free(&path).await;
    opens(&nsclient, second.session).await;
}

/// Waits until the listener has registered `count` handshakes in progress.
async fn handshakes_registered(listener: &IpcListener, count: usize) {
    let deadline = Instant::now() + PATIENCE;
    while listener.state.lock().handshakes.len() != count {
        assert!(Instant::now() < deadline, "the handshake did not register");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Whether connecting to `path` fails as it does with no listener behind it.
fn connect_fails_with_no_listener(path: &Path) -> bool {
    match UnixStream::connect(path) {
        Ok(_) => false,
        Err(error) => matches!(
            error.raw_os_error(),
            Some(libc::ENOENT | libc::ECONNREFUSED)
        ),
    }
}

/// Waits until the peer of `stream` has closed or shut down its end.
fn sees_eof(mut stream: UnixStream) {
    stream.set_read_timeout(Some(PATIENCE)).unwrap();
    let mut rest = Vec::new();
    stream
        .read_to_end(&mut rest)
        .expect("NSClient should end the connection");
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_stops_idle_sessions_and_unlinks() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listen(&nsclient, &path, ListenerConfig::default());
    let first = connect(&path, CAPACITY).await.unwrap();
    let second = connect(&path, CAPACITY).await.unwrap();
    opens(&nsclient, first.session).await;
    opens(&nsclient, second.session).await;
    let mut first = Connector::new(first);
    let mut second = Connector::new(second);

    assert_eq!(listener.shutdown(PATIENCE).await, ShutdownOutcome::Clean);
    first.sees_eof().await;
    second.sees_eof().await;
    assert!(!path.exists());
    assert!(connect_fails_with_no_listener(&path));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_pinned_buffer_makes_shutdown_time_out() {
    let mut nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listen(&nsclient, &path, ListenerConfig::default());
    let attachment = connect(&path, CAPACITY).await.unwrap();
    let session = attachment.session;
    opens(&nsclient, session).await;
    let mut connector = Connector::new(attachment);
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;

    assert_eq!(
        listener.shutdown(Duration::from_millis(200)).await,
        ShutdownOutcome::TimedOut {
            running: vec![session]
        }
    );
    // The session was stopped and still waits for the buffer: the copy
    // report releases it.
    connector.sees_eof().await;
    let done = connector.copy(ready);
    let abort = nsclient.manager_request().await;
    assert!(matches!(abort, ManagerRequest::AbortPut(_)), "{abort:?}");
    let result = connector.result_after_copy(done).await;
    assert_eq!(result.status, CompletionStatus::Cancelled);
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_cuts_a_handshake_short() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let config = ListenerConfig {
        handshake_deadline: Duration::from_secs(30),
        ..ListenerConfig::default()
    };
    let listener = listen(&nsclient, &path, config);
    let silent = UnixStream::connect(&path).unwrap();
    handshakes_registered(&listener, 1).await;

    let start = Instant::now();
    assert_eq!(listener.shutdown(PATIENCE).await, ShutdownOutcome::Clean);
    assert!(start.elapsed() < PATIENCE, "took {:?}", start.elapsed());
    tokio::task::spawn_blocking(move || sees_eof(silent))
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn clean_shutdown_releases_the_orchestrator() {
    let NsClient {
        orchestrator,
        replies,
        manager: _manager,
        ..
    } = NsClient::start();
    let (_dir, path) = socket_path();
    let memfd = SealedMemfd::create(c"staging", STAGING.length()).unwrap();
    let listener = IpcListener::bind(
        &path,
        ListenerConfig::default(),
        Arc::clone(&orchestrator),
        replies,
        OfferedRegions::new(vec![(STAGING, memfd)]).unwrap(),
        LIMITS,
    )
    .unwrap();
    let attachment = connect(&path, CAPACITY).await.unwrap();
    let deadline = Instant::now() + PATIENCE;
    while !orchestrator.is_open(attachment.session) {
        assert!(Instant::now() < deadline, "the session did not open");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    // A handshake in its blocking part holds the orchestrator too.
    let _silent = UnixStream::connect(&path).unwrap();
    handshakes_registered(&listener, 1).await;

    assert_eq!(listener.shutdown(PATIENCE).await, ShutdownOutcome::Clean);
    let orchestrator = Arc::try_unwrap(orchestrator)
        .map_err(|_| ())
        .expect("no task of the listener holds the orchestrator after Clean");
    tokio::time::timeout(PATIENCE, orchestrator.shutdown())
        .await
        .expect("the orchestrator should shut down");
    drop(attachment);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_connector_after_shutdown_is_refused() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listen(&nsclient, &path, ListenerConfig::default());
    assert_eq!(listener.shutdown(PATIENCE).await, ShutdownOutcome::Clean);
    assert!(connect_fails_with_no_listener(&path));
    assert!(matches!(
        connect(&path, CAPACITY).await,
        Err(HandshakeError::Socket(_))
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_the_listener_unlinks_and_stops() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listen(&nsclient, &path, ListenerConfig::default());
    let attachment = connect(&path, CAPACITY).await.unwrap();
    let session = attachment.session;
    opens(&nsclient, session).await;
    let mut connector = Connector::new(attachment);

    drop(listener);
    assert!(!path.exists());
    connector.sees_eof().await;
    let deadline = Instant::now() + PATIENCE;
    while nsclient.orchestrator.is_open(session) {
        assert!(Instant::now() < deadline, "the session stayed open");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_the_listener_cuts_a_handshake_short() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let config = ListenerConfig {
        handshake_deadline: Duration::from_secs(30),
        ..ListenerConfig::default()
    };
    let listener = listen(&nsclient, &path, config);
    let silent = UnixStream::connect(&path).unwrap();
    handshakes_registered(&listener, 1).await;

    let start = Instant::now();
    drop(listener);
    tokio::task::spawn_blocking(move || sees_eof(silent))
        .await
        .unwrap();
    assert!(start.elapsed() < PATIENCE, "took {:?}", start.elapsed());
}

#[tokio::test(flavor = "multi_thread")]
async fn failure_is_unset_while_accepting() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listen(&nsclient, &path, ListenerConfig::default());
    let attachment = connect(&path, CAPACITY).await.unwrap();
    opens(&nsclient, attachment.session).await;
    assert_eq!(*listener.failure().borrow(), None);
}

/// A listener whose socket is bound but never listens: accept fails on it
/// with `EINVAL`, which no retry fixes.
fn listener_that_cannot_accept(nsclient: &NsClient, path: &Path) -> IpcListener {
    let socket = Socket::new(Domain::UNIX, Type::STREAM, None).unwrap();
    socket.bind(&SockAddr::unix(path).unwrap()).unwrap();
    socket.set_nonblocking(true).unwrap();
    let socket = StdListener::from(OwnedFd::from(socket));
    let meta = std::fs::symlink_metadata(path).unwrap();
    let state = Arc::new(ListenerState::new(nsclient.orchestrator.max_sessions()));
    let context = Arc::new(Context {
        config: ListenerConfig::default(),
        orchestrator: Arc::clone(&nsclient.orchestrator),
        replies: Arc::clone(&nsclient.replies),
        regions: OfferedRegions::new(Vec::new()).unwrap(),
        limits: LIMITS,
        state: Arc::clone(&state),
    });
    IpcListener {
        bound: BoundPath {
            path: path.to_path_buf(),
            dev: meta.dev(),
            ino: meta.ino(),
            unlinked: false,
        },
        state,
        task: tokio::spawn(accept::accept_loop(
            UnixListener::from_std(socket).unwrap(),
            context,
        )),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fatal_accept_error_sets_the_failure_signal() {
    let nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listener_that_cannot_accept(&nsclient, &path);
    let mut failure = listener.failure();
    let failed = tokio::time::timeout(PATIENCE, failure.wait_for(Option::is_some))
        .await
        .expect("the failure signal should be set")
        .map(|failure| failure.clone());
    assert!(failed.unwrap().is_some());
    // With no connection task left, the accept task ends by itself.
    let deadline = Instant::now() + PATIENCE;
    while !listener.task.is_finished() {
        assert!(Instant::now() < deadline, "the accept task did not end");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    assert_eq!(listener.shutdown(PATIENCE).await, ShutdownOutcome::Clean);
    assert!(!path.exists());
}

#[test]
fn a_slot_is_held_until_dropped_and_session_ids_are_not_reused() {
    let state = ListenerState::new(1);
    let (first, slot) = state.reserve().unwrap();
    assert!(matches!(state.reserve(), Err(Refusal::SessionLimit)));
    drop(slot);
    let (second, _slot) = state.reserve().unwrap();
    assert_ne!(second, first, "session IDs are not reused");
}

#[test]
fn the_stop_refuses_before_the_session_limit() {
    let state = ListenerState::new(1);
    let _reserved = state.reserve().unwrap();
    state.begin_stop();
    assert!(matches!(state.reserve(), Err(Refusal::ShuttingDown)));
}

#[test]
fn accept_errors_are_retried_backed_off_or_fatal() {
    let action = |errno: rustix::io::Errno| after_accept_error(&io::Error::from(errno));
    for errno in [rustix::io::Errno::CONNABORTED, rustix::io::Errno::INTR] {
        assert_eq!(action(errno), AcceptAction::Retry, "{errno:?}");
    }
    for errno in [
        rustix::io::Errno::MFILE,
        rustix::io::Errno::NFILE,
        rustix::io::Errno::NOBUFS,
        rustix::io::Errno::NOMEM,
    ] {
        assert_eq!(action(errno), AcceptAction::BackOff, "{errno:?}");
    }
    for errno in [rustix::io::Errno::BADF, rustix::io::Errno::INVAL] {
        assert_eq!(action(errno), AcceptAction::Stop, "{errno:?}");
    }
}

#[test]
fn the_back_off_doubles_from_5_ms_to_1_s_and_resets() {
    let mut backoff = Backoff::default();
    let waits: Vec<_> = (0..10).map(|_| backoff.next_wait()).collect();
    assert_eq!(waits[0], Duration::from_millis(5));
    assert_eq!(waits[1], Duration::from_millis(10));
    assert_eq!(waits[7], Duration::from_millis(640));
    assert_eq!(waits[8], Duration::from_secs(1));
    assert_eq!(waits[9], Duration::from_secs(1));
    backoff.reset();
    assert_eq!(backoff.next_wait(), Duration::from_millis(5));
}

#[tokio::test(flavor = "multi_thread")]
async fn shut_down_stops_the_listener_then_the_orchestrator() {
    let NsClient {
        orchestrator,
        replies,
        manager: _manager,
        ..
    } = NsClient::start();
    let (_dir, path) = socket_path();
    let memfd = SealedMemfd::create(c"staging", STAGING.length()).unwrap();
    let listener = IpcListener::bind(
        &path,
        ListenerConfig::default(),
        Arc::clone(&orchestrator),
        replies,
        OfferedRegions::new(vec![(STAGING, memfd)]).unwrap(),
        LIMITS,
    )
    .unwrap();
    let attachment = connect(&path, CAPACITY).await.unwrap();
    let deadline = Instant::now() + PATIENCE;
    while !orchestrator.is_open(attachment.session) {
        assert!(Instant::now() < deadline, "the session did not open");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    assert_eq!(
        shut_down(listener, orchestrator, PATIENCE).await,
        StopOutcome::Clean
    );
    assert!(!path.exists());
    sees_eof(attachment.stream);
}

#[tokio::test(flavor = "multi_thread")]
async fn shut_down_reports_a_session_that_outlives_the_grace() {
    let mut nsclient = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = listen(&nsclient, &path, ListenerConfig::default());
    let attachment = connect(&path, CAPACITY).await.unwrap();
    let session = attachment.session;
    opens(&nsclient, session).await;
    let mut connector = Connector::new(attachment);
    let (item, assigned) = connector.dispatch(0, put());
    connector.request(vec![item]);
    nsclient.place(1).await;
    let ready = connector.buffer(assigned).await;

    // The harness holds the orchestrator too: the stop never gets that far.
    let orchestrator = Arc::clone(&nsclient.orchestrator);
    assert_eq!(
        shut_down(listener, orchestrator, Duration::from_millis(200)).await,
        StopOutcome::SessionsRunning(vec![session])
    );
    // The copy report releases the buffer and ends the session.
    connector.sees_eof().await;
    let done = connector.copy(ready);
    let abort = nsclient.manager_request().await;
    assert!(matches!(abort, ManagerRequest::AbortPut(_)), "{abort:?}");
    let result = connector.result_after_copy(done).await;
    assert_eq!(result.status, CompletionStatus::Cancelled);
}

#[tokio::test(flavor = "multi_thread")]
async fn shut_down_reports_an_operation_that_outlives_the_grace() {
    let NsClient {
        orchestrator,
        replies,
        mut manager,
        ..
    } = NsClient::start();
    let (_dir, path) = socket_path();
    let listener = IpcListener::bind(
        &path,
        ListenerConfig::default(),
        Arc::clone(&orchestrator),
        replies,
        OfferedRegions::new(Vec::new()).unwrap(),
        LIMITS,
    )
    .unwrap();
    // A size query outside any listener session, which the Manager never
    // answers: the listener stops cleanly, the orchestrator does not.
    let session = IpcSessionId::new(1 << 40);
    let namespace = Namespace::try_new(b"ns", LIMITS).unwrap();
    orchestrator
        .open_session(session, namespace, LIMITS)
        .unwrap();
    orchestrator
        .size_query(session, IpcOperationId::new(1), object_id(b"k"))
        .unwrap();
    let request = tokio::time::timeout(PATIENCE, manager.recv())
        .await
        .expect("the orchestrator should ask the Manager")
        .expect("the Manager port is alive");
    assert!(
        matches!(request, Sent::Manager(ManagerRequest::SizeQuery(_))),
        "{request:?}"
    );

    assert_eq!(
        shut_down(listener, orchestrator, Duration::from_millis(200)).await,
        StopOutcome::OperationsRunning
    );
    assert!(!path.exists());
}
