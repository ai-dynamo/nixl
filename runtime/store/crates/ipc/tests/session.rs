// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(target_os = "linux")]

mod common;

use common::*;
use nixl_store_ipc::attach::attach;
use nixl_store_ipc::completion::{Assigned, AssignedPoll};
use nixl_store_ipc::session::*;
use nixl_store_types::internal::{
    Assignment, CompletionKind, EarlyTerminal, IpcOperationId, RecordIndex,
};
use std::io::Write;
use std::num::NonZeroUsize;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::time::Duration;

fn budget(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

#[test]
fn nsclient_accepts_the_records_of_received_requests() {
    let (connector, client) = UnixStream::pair().unwrap();
    let regions = regions();
    let (attachment, (client_side, mut peer_records)) = std::thread::scope(|scope| {
        let served = scope.spawn(|| serve(client, &regions));
        // SAFETY: each role is mapped once and used only through its API.
        let attachment = unsafe { attach(connector, &namespace(), 8, soon()) }.unwrap();
        (attachment, served.join().unwrap())
    });

    // The connector publishes Assigned in both records, then sends the items.
    let mut records = attachment.records;
    let mut assign = |index, kind| {
        let prepared = records.prepare(RecordIndex::new(index), kind).unwrap();
        records.dispatch(prepared).unwrap().0
    };
    let assigned = [
        assign(0, CompletionKind::Put),
        assign(1, CompletionKind::Get),
    ];
    let [put, get] = assigned.each_ref().map(Assigned::assignment);
    let item = |assignment: Assignment, key: &[u8], request| RequestItem {
        operation: assignment.operation,
        record: assignment.index,
        key: key.to_vec(),
        request,
    };
    let args = |length| CopyArgs {
        length,
        copy: WireCopy::Auto,
        device: WireDevice::CpuDram,
    };
    let requests = Requests {
        items: vec![
            item(put, b"a", Request::Put(args(100))),
            item(get, b"b", Request::Get(args(200))),
        ],
    };
    let mut connector = ConnectorChannel::new(attachment.stream).unwrap();
    connector
        .send(&ConnectorMessage::Requests(requests.clone()))
        .unwrap();
    assert_eq!(connector.flush().unwrap(), Flushed::Empty);

    // NSClient reads the frame and accepts the record of every item.
    let mut client = NsClientChannel::new(client_side.stream).unwrap();
    assert!(readable(client.as_fd(), Duration::from_secs(5)));
    let mut got = Vec::new();
    assert_eq!(
        client.read(&mut got, budget(8)).unwrap(),
        Received::WouldBlock
    );
    let [ConnectorMessage::Requests(received)] = got.as_slice() else {
        panic!("expected one Requests message, got {got:?}");
    };
    assert_eq!(received, &requests);
    for item in &received.items {
        let accepted = peer_records
            .accept(item.assignment(client_side.session), item.kind())
            .unwrap();
        // NSClient ends each item before handing out a buffer.
        peer_records
            .complete_without_buffer(accepted, EarlyTerminal::Cancelled)
            .unwrap();
    }

    // The connector retires every record before it sends Detach.
    for assigned in assigned {
        let AssignedPoll::Completed(completed) = records.poll_assigned(assigned).unwrap() else {
            panic!("missing terminal");
        };
        records.retire(completed).unwrap();
    }

    // Detach is the connector's last message; NSClient then sees end of file.
    connector.send(&ConnectorMessage::Detach).unwrap();
    assert_eq!(connector.flush().unwrap(), Flushed::Empty);
    drop(connector);
    let mut got = Vec::new();
    assert_eq!(
        client.read(&mut got, budget(8)).unwrap(),
        Received::Eof { after_final: true }
    );
    assert_eq!(got, [ConnectorMessage::Detach]);
}

#[test]
fn a_frame_fed_byte_by_byte_arrives_whole() {
    let (mut raw, client) = UnixStream::pair().unwrap();
    let mut client = NsClientChannel::new(client).unwrap();
    let message = ConnectorMessage::Requests(Requests {
        items: (0..2)
            .map(|n| RequestItem {
                operation: IpcOperationId::new(n + 1),
                record: RecordIndex::new(n as u32),
                key: vec![n as u8; 3],
                request: Request::SizeQuery,
            })
            .collect(),
    });
    let payload = postcard::to_allocvec(&message).unwrap();
    let frame = [&(payload.len() as u32).to_le_bytes()[..], &payload].concat();
    let mut got = Vec::new();
    for (sent, byte) in frame.iter().enumerate() {
        raw.write_all(&[*byte]).unwrap();
        assert_eq!(
            client.read(&mut got, budget(8)).unwrap(),
            Received::WouldBlock
        );
        let complete = sent + 1 == frame.len();
        assert_eq!(got.len(), usize::from(complete), "after byte {sent}");
    }
    assert_eq!(got, [message]);
}
