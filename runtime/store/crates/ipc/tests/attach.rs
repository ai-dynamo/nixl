// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]

mod common;

use common::*;
use nixl_store_ipc::SealedMemfd;
use nixl_store_ipc::attach::*;
use nixl_store_ipc::completion::*;
use nixl_store_ipc::liveness::{PeerLiveness, PeerState};
use nixl_store_types::internal::*;
use std::io::{Read, Write};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

#[test]
fn attached_roles_share_regions_and_completion_records() {
    let (connector, client) = UnixStream::pair().unwrap();
    let regions = regions();
    let (attachment, (client_side, mut p)) = std::thread::scope(|scope| {
        let served = scope.spawn(|| serve(client, &regions));
        // SAFETY: each role is mapped once and used only through its API.
        let attachment = unsafe { attach(connector, &namespace(), 8, soon()) }.unwrap();
        (attachment, served.join().unwrap())
    });
    assert_eq!(attachment.session, SESSION);
    assert_eq!(client_side.session, SESSION);
    assert_eq!(client_side.capacity, 2);
    assert_eq!(client_side.peer.pid(), std::process::id() as i32);
    // Both roles run in this process, and NSClient still sees the connector's lock.
    assert_eq!(client_side.peer_liveness.check().unwrap(), PeerState::Alive);
    assert_eq!(attachment.records.mapping().capacity(), 2);
    let infos: Vec<_> = attachment.regions.iter().map(MappedRegion::info).collect();
    assert_eq!(infos, regions.each_ref().map(|(info, _)| *info));

    // Bytes NSClient writes into a region are visible through the connector's mapping.
    let local = regions[1].1.map().unwrap();
    // SAFETY: both mappings are live and nothing else accesses the region.
    unsafe {
        local.as_ptr().add(100).write(0xA5);
        assert_eq!(
            attachment.regions[1].mapping().as_ptr().add(100).read(),
            0xA5
        );
    }

    // A record completed by NSClient wakes the connector through the eventfd.
    let mut c = attachment.records;
    let prepared = c
        .prepare(RecordIndex::new(1), CompletionKind::Clear)
        .unwrap();
    let assigned = c.dispatch(prepared).unwrap().0;
    let accepted = p
        .accept(assigned.assignment(), CompletionKind::Clear)
        .unwrap();
    p.complete_without_buffer(accepted, EarlyTerminal::Success(CompletionMetadata::None))
        .unwrap();
    assert!(readable(c.notification_fd(), Duration::from_secs(5)));
    let mut ready = Vec::new();
    assert_eq!(c.take_ready(&mut ready, 4).unwrap(), Taken::Drained(1));
    assert_eq!(ready, [RecordIndex::new(1)]);
    let AssignedPoll::Completed(completed) = c.poll_assigned(assigned).unwrap() else {
        panic!("missing terminal");
    };
    c.retire(completed).unwrap();
}

/// Attaches a connector to NSClient within this process.
fn attach_in_process(
    regions: &[(IpcRegionInfo, SealedMemfd)],
) -> (ConnectorAttachment, ClientAttachment, PeerRecords) {
    let (connector, client) = UnixStream::pair().unwrap();
    std::thread::scope(|scope| {
        let served = scope.spawn(|| serve(client, regions));
        // SAFETY: each role is mapped once and used only through its API.
        let attachment = unsafe { attach(connector, &namespace(), 8, soon()) }.unwrap();
        let (client_side, records) = served.join().unwrap();
        (attachment, client_side, records)
    })
}

#[test]
fn a_record_token_keeps_the_connector_lock() {
    let regions = regions();
    let (attachment, client_side, _p) = attach_in_process(&regions);
    let ConnectorAttachment {
        regions: mapped,
        mut records,
        ..
    } = attachment;
    let token = records
        .prepare(RecordIndex::new(1), CompletionKind::Clear)
        .unwrap();
    drop(records);
    drop(mapped);
    assert_eq!(client_side.peer_liveness.check().unwrap(), PeerState::Alive);
    drop(token);
    // A child that another test spawns can hold the lock until it executes.
    assert!(gone(&client_side.peer_liveness));
}

#[test]
fn a_mapped_region_keeps_the_connector_lock() {
    let regions = regions();
    let (attachment, client_side, _p) = attach_in_process(&regions);
    let ConnectorAttachment {
        regions: mut mapped,
        records,
        ..
    } = attachment;
    drop(records);
    let last = mapped.pop().unwrap();
    drop(mapped);
    assert_eq!(client_side.peer_liveness.check().unwrap(), PeerState::Alive);
    drop(last);
    assert!(gone(&client_side.peer_liveness));
}

#[test]
fn a_rejected_connector_learns_the_reason() {
    let (connector, client) = UnixStream::pair().unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let request = accept(client, limits(), soon()).unwrap();
            request.reject(AttachRejection::Refused).unwrap();
        });
        // SAFETY: a rejection maps nothing.
        let result = unsafe { attach(connector, &namespace(), 8, soon()) };
        assert!(matches!(
            result,
            Err(HandshakeError::Rejected(AttachRejection::Refused))
        ));
    });
}

/// A fresh abstract socket name.
fn socket_name() -> String {
    format!(
        "nsc-attach-test-{}-{:?}",
        std::process::id(),
        Instant::now()
    )
}

/// A listener on a fresh abstract address, as NSClient listens.
fn listener() -> (UnixListener, String) {
    let name = socket_name();
    let address = SocketAddr::from_abstract_name(&name).unwrap();
    (UnixListener::bind_addr(&address).unwrap(), name)
}

/// Starts a connector process in `mode` (see [`exec_attach_connector`]) and
/// serves its attachment. The child has written into the Local region once
/// this returns.
fn connector_process(
    mode: &str,
    regions: &[(IpcRegionInfo, SealedMemfd)],
) -> (Child, ClientAttachment, PeerRecords) {
    // Credentials of a socketpair name the process that created it, so the
    // child connects as a real connector does.
    let (listener, name) = listener();
    let child = fixture("exec_attach_connector", &name, mode);
    let (stream, _) = listener.accept().unwrap();
    let (mut attachment, records) = serve(stream, regions);
    assert_eq!(attachment.peer.pid(), child.id() as i32);
    attachment.stream.set_nonblocking(false).unwrap();
    assert_eq!(read_byte(&mut attachment.stream), Some(b'a'));
    assert_eq!(attachment.peer_liveness.check().unwrap(), PeerState::Alive);
    (child, attachment, records)
}

/// Runs the ignored test `name` of this binary in a child process.
fn fixture(name: &str, socket: &str, mode: &str) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--ignored", "--nocapture"])
        .env("NSC_ATTACH_SOCKET", socket)
        .env("NSC_ATTACH_MODE", mode)
        .spawn()
        .unwrap()
}

fn read_byte(stream: &mut UnixStream) -> Option<u8> {
    let mut byte = [0];
    (stream.read(&mut byte).unwrap() == 1).then_some(byte[0])
}

/// Waits until the peer's lock is free.
fn gone(peer: &PeerLiveness) -> bool {
    let deadline = soon();
    while Instant::now() < deadline {
        if peer.check().unwrap() == PeerState::Gone {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

fn connector_wrote(regions: &[(IpcRegionInfo, SealedMemfd)]) {
    let local = regions[1].1.map().unwrap();
    // SAFETY: the connector has ended access; this is the only mapping.
    let written = unsafe { std::slice::from_raw_parts(local.as_ptr(), 9) };
    assert_eq!(written, b"connector");
}

#[test]
fn nsclient_sees_the_connector_exit() {
    let regions = regions();
    let (mut child, mut attachment, _records) = connector_process("exit", &regions);
    attachment.stream.write_all(b"g").unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(attachment.peer_liveness.check().unwrap(), PeerState::Gone);
    connector_wrote(&regions);
}

#[test]
fn a_connector_that_executes_another_program_is_gone() {
    let regions = regions();
    let (mut child, mut attachment, _records) = connector_process("exec", &regions);
    attachment.stream.write_all(b"g").unwrap();
    assert!(gone(&attachment.peer_liveness));
    // The process still runs: exec, not exit, released the lock.
    assert!(child.try_wait().unwrap().is_none());
    child.kill().unwrap();
    child.wait().unwrap();
    connector_wrote(&regions);
}

/// A connector process. It attaches, writes "connector" into the Local
/// region and sends `a`. Then, by
/// `NSC_ATTACH_MODE`:
/// - `exit`: waits for `g` and exits;
/// - `exec`: waits for `g` and executes `sleep`.
#[test]
#[ignore = "child fixture, executed by the tests above"]
fn exec_attach_connector() {
    let name = std::env::var("NSC_ATTACH_SOCKET").unwrap();
    let address = SocketAddr::from_abstract_name(name).unwrap();
    let stream = UnixStream::connect_addr(&address).unwrap();
    // SAFETY: this process maps the completion memfd once and never touches it.
    let attachment = unsafe { attach(stream, &namespace(), 8, soon()) }.unwrap();
    let local = attachment.regions[1].mapping();
    // SAFETY: the mapping is live and 8192 bytes long.
    unsafe { std::ptr::copy_nonoverlapping(b"connector".as_ptr(), local.as_ptr(), 9) };
    let mut stream = attachment.stream;
    stream.set_nonblocking(false).unwrap();
    stream.write_all(b"a").unwrap();
    assert_eq!(read_byte(&mut stream), Some(b'g'));
    match std::env::var("NSC_ATTACH_MODE").unwrap().as_str() {
        // Exits without dropping the attachment, so the lock is still held.
        "exit" => std::process::exit(0),
        "exec" => {
            let error = Command::new("sleep").arg("30").exec();
            panic!("exec failed: {error}");
        }
        mode => panic!("unknown mode {mode}"),
    }
}
