// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Test fixture only. Real requests and completion handoffs use production IPC.
//! Stdin/stdout are test control and evidence; they carry no operation results.
mod faults;
mod store;
use nixl_store_ipc::{
    SealedMemfd,
    attach::accept,
    completion::*,
    session::{ConnectorMessage, NsClientChannel, Received, Request, RequestItem},
};
use nixl_store_types::{api::IdentifierLimits, internal::*};
use std::{
    collections::{HashMap, VecDeque},
    io::{self, BufRead, Write},
    num::NonZeroUsize,
    os::unix::net::UnixListener,
    sync::mpsc,
    time::{Duration, Instant},
};
fn event(message: impl std::fmt::Display) {
    println!("{message}");
    io::stdout().flush().unwrap();
}
fn complete(
    records: &mut PeerRecords,
    values: &mut HashMap<Vec<u8>, u64>,
    item: RequestItem,
    accepted: Accepted,
) {
    let terminal = match item.request {
        Request::SizeQuery => values.get(&item.key).map_or(
            EarlyTerminal::ResolveRefusal(RefusalDetail::MissingKey),
            |length| EarlyTerminal::Success(CompletionMetadata::Length(*length)),
        ),
        Request::Clear => {
            if values.remove(&item.key).is_some() {
                EarlyTerminal::Success(CompletionMetadata::None)
            } else {
                EarlyTerminal::ResolveRefusal(RefusalDetail::MissingKey)
            }
        }
        _ => EarlyTerminal::ResolveRefusal(RefusalDetail::Unsupported),
    };
    records.complete_without_buffer(accepted, terminal).unwrap();
    event(format_args!("DONE {}", item.operation.get()));
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let listener = UnixListener::bind(&args[1])?;
    let scenario = args.get(2).map(String::as_str).unwrap_or("normal");
    let capacity: u32 = args.get(3).map(String::as_str).unwrap_or("64").parse()?;
    event("READY");
    let (stream, _) = listener.accept()?;
    let request = accept(
        stream,
        IdentifierLimits::new(65_000, 1024),
        Instant::now() + Duration::from_secs(8),
    )?;
    assert_eq!(request.namespace().as_bytes(), b"tenant");
    // SAFETY: one serialized peer role, with deliberate faults confined to faults.rs.
    let mut records = unsafe {
        CompletionMapping::create(IpcSessionId::new(7), capacity.min(request.capacity()))
    }?;
    let region = |id, kind| -> Result<_, nixl_store_ipc::MemfdError> {
        Ok((
            IpcRegionInfo::new(RegionId::new(id), kind, 1 << 20, PoolEpoch::INITIAL),
            SealedMemfd::create(c"connector-test-value", 1 << 20)?,
        ))
    };
    let regions = [
        region(1, IpcRegionKind::Staging)?,
        region(2, IpcRegionKind::Local)?,
    ];
    let offered: Vec<_> = regions.iter().map(|(info, fd)| (*info, fd)).collect();
    let attachment = request.offer(&records, &offered)?;
    let peer_liveness = attachment.peer_liveness;
    let mut channel = NsClientChannel::new(attachment.stream)?;
    let mut socket_closed = false;
    let keep_after_eof =
        ["held-eof", "held-record-fault"].contains(&scenario) || scenario.starts_with("bad-");
    let (tx, commands) = mpsc::channel();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    let mut store = store::Store::new(&regions, records.mapping().capacity(), scenario);
    let values_mode = ![
        "normal",
        "hold",
        "batch-hold",
        "backpressure",
        "close-unhinted",
        "record-fault",
        "notification-fault",
    ]
    .contains(&scenario);
    let mut values = HashMap::from([(b"seed".to_vec(), 4)]);
    let mut held = VecDeque::new();
    let mut received = 0;
    let mut last_operation = 0;
    let mut faulted = false;
    let until = Instant::now() + Duration::from_secs(25);
    loop {
        for command in commands.try_iter() {
            match command.as_str() {
                "complete" => {
                    if let Some((item, token)) = held.pop_front() {
                        complete(&mut records, &mut values, item, token);
                    }
                }
                "all" => {
                    while let Some((item, token)) = held.pop_front() {
                        complete(&mut records, &mut values, item, token);
                    }
                }
                "release" => store.release(&mut records),
                "unhinted" => store.unhinted(&mut records),
                "finish" => store.finish(&mut records),
                "pending" => event(if store.inspect_pending(&mut records) {
                    "PENDING"
                } else {
                    "SETTLED"
                }),
                "break" => {
                    if scenario == "held-record-fault" {
                        let (_, good) = held.pop_front().expect("good tracked clear");
                        let (_, bad) = held.pop_front().expect("faulted tracked clear");
                        faults::inject(&records, good, bad, "record-fault")?;
                    } else {
                        rustix::net::shutdown(&channel, rustix::net::Shutdown::Both)?;
                        socket_closed = true;
                    }
                    event("BROKEN");
                }
                "check" => event(match peer_liveness.check()? {
                    nixl_store_ipc::liveness::PeerState::Alive => "ALIVE",
                    nixl_store_ipc::liveness::PeerState::Gone => "GONE",
                }),
                "close" => return Ok(()),
                other if other.starts_with("release ") => {
                    store.release_operation(&mut records, other[8..].parse().unwrap())
                }
                other if other.starts_with("finish ") => {
                    store.finish_operation(&mut records, other[7..].parse().unwrap())
                }
                _ => panic!("unknown test control"),
            }
        }
        if !(socket_closed || (scenario == "backpressure" && received >= 2)) {
            let mut messages = Vec::new();
            let outcome = channel.read(&mut messages, NonZeroUsize::new(1).unwrap());
            for message in messages {
                match message {
                    ConnectorMessage::Detach => {
                        assert!(
                            held.is_empty() && !store.has_pending(),
                            "cannot detach with pending operations"
                        );
                        event("DETACH");
                        return Ok(());
                    }
                    ConnectorMessage::Requests(requests) => {
                        if scenario.starts_with("batch-") {
                            event(format_args!("FRAME {}", requests.items.len()));
                        }
                        for item in requests.items {
                            assert!(
                                item.operation.get() > last_operation,
                                "operation IDs must increase across all Requests items"
                            );
                            last_operation = item.operation.get();
                            let accepted = records
                                .accept(item.assignment(IpcSessionId::new(7)), item.kind())?;
                            let copy = match item.request {
                                Request::Put(args) | Request::Upsert(args) | Request::Get(args) => {
                                    match args.copy {
                                        nixl_store_ipc::session::WireCopy::Auto => "auto",
                                        nixl_store_ipc::session::WireCopy::Callback => "callback",
                                    }
                                }
                                _ => "none",
                            };
                            event(format_args!(
                                "REQUEST {} {} {:?} COPY={copy}",
                                item.operation.get(),
                                item.record.get(),
                                item.request
                            ));
                            received += 1;
                            if scenario == "held-record-fault"
                                && matches!(item.request, Request::Clear)
                            {
                                held.push_back((item, accepted));
                            } else if values_mode {
                                store.accept(&mut records, item, accepted);
                            } else if scenario == "normal" {
                                complete(&mut records, &mut values, item, accepted);
                            } else {
                                held.push_back((item, accepted));
                            }
                        }
                    }
                }
            }
            match outcome {
                Ok(Received::Eof { .. }) | Err(_) if keep_after_eof => {
                    socket_closed = true;
                }
                Ok(Received::Eof { .. }) => return Ok(()),
                other => {
                    other?;
                }
            }
        }
        if ["close-unhinted", "record-fault", "notification-fault"].contains(&scenario)
            && held.len() == 2
            && !faulted
        {
            let (_, good) = held.pop_front().unwrap();
            let (_, bad) = held.pop_front().unwrap();
            faults::inject(&records, good, bad, scenario)?;
            faulted = true;
            if scenario == "close-unhinted" {
                rustix::net::shutdown(&channel, rustix::net::Shutdown::Both)?;
            }
        }
        if values_mode {
            store.progress(&mut records);
        }
        if socket_closed && scenario.starts_with("bad-") && !store.has_pending() {
            return Ok(());
        }
        if Instant::now() > until {
            return Err("test peer deadline".into());
        }
        // Short bounded polling is sufficient for fixture control; product progress uses readiness.
        let notification = records.notification_fd();
        let mut fds = Vec::new();
        if !(socket_closed || (scenario == "backpressure" && received >= 2)) {
            fds.push(rustix::event::PollFd::new(
                &channel,
                rustix::event::PollFlags::IN,
            ));
        }
        fds.push(rustix::event::PollFd::new(
            &notification,
            rustix::event::PollFlags::IN,
        ));
        let timeout = rustix::event::Timespec::try_from(Duration::from_millis(2))?;
        rustix::event::poll(&mut fds, Some(&timeout))?;
    }
}
