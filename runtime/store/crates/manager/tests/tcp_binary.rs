// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/tcp_rpc.rs"]
mod common;

use std::io;
#[cfg(unix)]
use std::io::Read;
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::process::ExitStatus;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use common::{TEST_TIMEOUT, expect_closed, receive, registration, send};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};

struct ManagerProcess {
    child: Child,
    address: SocketAddr,
}

impl ManagerProcess {
    fn start() -> Self {
        Self::start_with_logging("error", Stdio::null())
    }

    fn start_with_logging(filter: &str, stdout: Stdio) -> Self {
        let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = reservation.local_addr().unwrap();
        drop(reservation);
        let child = Command::new(env!("CARGO_BIN_EXE_nixl-store-manager"))
            .args([
                "--listen",
                &address.to_string(),
                "--max-connections",
                "4",
                "--request-queues",
                "3",
                "--read-ahead-bytes",
                "49152",
                "--send-batch-bytes",
                "65536",
                "--send-batch-frames",
                "64",
                "--receive-batch-frames",
                "16",
            ])
            .env("RUST_LOG", filter)
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        Self { child, address }
    }

    fn connect(&mut self) -> TcpStream {
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            assert!(
                self.child.try_wait().unwrap().is_none(),
                "Manager exited before serving its TCP listener"
            );
            match TcpStream::connect_timeout(&self.address, Duration::from_millis(100)) {
                Ok(stream) => {
                    stream.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
                    stream.set_write_timeout(Some(TEST_TIMEOUT)).unwrap();
                    return stream;
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::ConnectionRefused
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::WouldBlock
                    ) =>
                {
                    assert!(
                        Instant::now() < deadline,
                        "Manager did not begin accepting TCP connections: {error}"
                    );
                    thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("could not connect to Manager: {error}"),
            }
        }
    }

    #[cfg(unix)]
    fn signal_and_wait(&mut self, signal: &str) -> ExitStatus {
        assert!(
            Command::new("/bin/kill")
                .arg(signal)
                .arg(self.child.id().to_string())
                .status()
                .unwrap()
                .success(),
            "could not signal the spawned Manager"
        );
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "Manager did not stop after {signal}"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for ManagerProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn expect_registration_success(stream: &mut TcpStream) -> wire::Registered {
    send(stream, &registration());
    let response = receive(stream);
    assert_eq!((response.session_id, response.sequence), (0, 0));
    let Some(wire::message::Payload::RegisterResponse(response)) = response.payload else {
        panic!("Manager binary did not return a plain TCP RegisterResponse");
    };
    assert_eq!(response.protocol_version, u32::from(PROTOCOL_VERSION.get()));
    assert_eq!(response.incoming_request_queue_capacity, 256);
    assert_eq!(response.max_frame_bytes, 4 * 1024 * 1024);
    let Some(wire::register_response::Outcome::Registered(registered)) = response.outcome else {
        panic!("registration must succeed");
    };
    assert_ne!(registered.peer_id, 0);
    assert_ne!(registered.session_id, 0);
    registered
}

#[test]
fn binary_serves_plain_tcp_and_accepts_registrations() {
    let mut manager = ManagerProcess::start();
    let mut first = manager.connect();
    let first_peer = expect_registration_success(&mut first);
    let mut second = manager.connect();
    let second_peer = expect_registration_success(&mut second);
    assert_ne!(first_peer.peer_id, second_peer.peer_id);
    assert_ne!(first_peer.session_id, second_peer.session_id);
    assert!(manager.child.try_wait().unwrap().is_none());
}

#[cfg(unix)]
#[test]
fn binary_request_logs_follow_request_span_filters() {
    use wire::message::Payload;

    const BUSINESS_TRACE_FILTER: &str = "nixl_store_manager::business=trace";

    for (filter, span_enabled, service_enabled) in [
        ("info", false, false),
        (BUSINESS_TRACE_FILTER, false, false),
        (
            concat!(
                "nixl_store_manager::business=error,",
                "nixl_store_manager::service=debug,",
                "nixl_store_manager::request=debug",
            ),
            true,
            true,
        ),
    ] {
        let mut manager = ManagerProcess::start_with_logging(filter, Stdio::piped());
        let mut stream = manager.connect();
        let binding = expect_registration_success(&mut stream);
        let payloads = [
            Payload::StartPutRequest(wire::StartPutRequest::default()),
            Payload::ClearRequest(wire::ClearRequest::default()),
            Payload::Completion(wire::CompletionNotif {
                completions: vec![wire::CompletionRecord {
                    peer_id: 0,
                    acquire_seq_num: 1,
                }],
            }),
            Payload::WriteFailed(wire::WriteFailed::default()),
            Payload::SizeQueryRequest(wire::SizeQueryRequest {
                object_id: Some(wire::ObjectId {
                    namespace: b"test".to_vec(),
                    key: b"missing".to_vec(),
                }),
            }),
        ];
        let size_query_seq = payloads.len() as u64;
        for (sequence, payload) in (1..).zip(payloads) {
            send(
                &mut stream,
                &wire::Message {
                    session_id: binding.session_id,
                    sequence,
                    payload: Some(payload),
                },
            );
            let response = receive(&mut stream);
            assert_eq!(
                (response.session_id, response.sequence),
                (binding.session_id, sequence)
            );
            if sequence == size_query_seq {
                assert!(matches!(
                    response.payload,
                    Some(Payload::SizeQueryResponse(wire::SizeQueryResponse {
                        outcome: Some(wire::size_query_response::Outcome::Rejected(_))
                    }))
                ));
            } else {
                assert!(matches!(
                    response.payload,
                    Some(Payload::GenericResponse(response))
                        if response.code == wire::GenericResponseCode::Failure as i32
                ));
            }
        }

        assert!(manager.signal_and_wait("-TERM").success());
        let mut logs = String::new();
        manager
            .child
            .stdout
            .take()
            .unwrap()
            .read_to_string(&mut logs)
            .unwrap();
        let request_identity = |sequence| {
            format!(
                "peer_id={} rpc_session={} request_seq={sequence}",
                binding.peer_id, binding.session_id,
            )
        };
        if filter == BUSINESS_TRACE_FILTER {
            let mut dequeues = logs
                .lines()
                .filter_map(|line| line.split_once("Manager request dequeued"));
            for sequence in 1..=size_query_seq {
                let (prefix, fields) = dequeues.next().unwrap_or_else(|| {
                    panic!("missing dequeue for sequence {sequence} under {filter}: {logs}")
                });
                assert!(
                    !prefix.contains("manager_request{"),
                    "unexpected span on dequeue for sequence {sequence} under {filter}: {prefix}"
                );
                assert!(
                    fields.contains(&request_identity(sequence)),
                    "missing dequeue identity for sequence {sequence} under {filter}: {fields}"
                );
            }
            assert!(
                dequeues.next().is_none(),
                "extra dequeue under {filter}: {logs}"
            );
        }
        let mut rejections = logs
            .lines()
            .filter_map(|line| line.split_once("business request rejected"));
        for sequence in 1..size_query_seq {
            let (prefix, fields) = rejections.next().unwrap_or_else(|| {
                panic!("missing rejection for sequence {sequence} under {filter}: {logs}")
            });
            let identity = request_identity(sequence);
            assert_eq!(
                prefix.contains("manager_request{"),
                span_enabled,
                "unexpected span for sequence {sequence} under {filter}: {prefix}"
            );
            if span_enabled {
                assert!(
                    prefix.contains(&format!("manager_request{{{identity}}}")),
                    "wrong span identity under {filter}: {prefix}"
                );
            }
            assert!(
                fields.contains(&identity),
                "missing event identity under {filter}: {fields}"
            );
        }
        assert!(
            rejections.next().is_none(),
            "extra rejection under {filter}: {logs}"
        );
        let service_log = logs
            .lines()
            .find(|line| line.contains("SizeQuery rejected"));
        if service_enabled {
            let span = format!("manager_request{{{}}}", request_identity(size_query_seq));
            assert!(
                service_log.is_some_and(|line| line.contains(&span)),
                "missing request span on service log: {logs}"
            );
        } else {
            assert!(service_log.is_none(), "unexpected service log: {logs}");
        }
    }
}

#[cfg(unix)]
#[test]
fn binary_shutdown_signals_stop_listener_and_pending_handshake() {
    for signal in ["-INT", "-TERM"] {
        let mut manager = ManagerProcess::start();
        let mut registered = manager.connect();
        expect_registration_success(&mut registered);
        let mut pending = manager.connect();

        let status = manager.signal_and_wait(signal);
        assert!(
            status.success(),
            "Manager shutdown failed after {signal}: {status}"
        );
        expect_closed(&mut registered);
        expect_closed(&mut pending);
        assert!(
            TcpStream::connect_timeout(&manager.address, Duration::from_millis(100)).is_err(),
            "Manager listener remained reachable after shutdown"
        );
    }
}
