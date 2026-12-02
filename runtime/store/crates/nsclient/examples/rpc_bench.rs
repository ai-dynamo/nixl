// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use nixl_store_manager::rpc::tcp as manager;
use nixl_store_nsclient::rpc as nsclient;
use nixl_store_rpc::{DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_FRAMES};
use nixl_store_types::internal::{PeerId, RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};

const VALUE_LENGTH: u64 = 4096;

#[derive(Parser)]
#[command(about = "Measure NSClient and Manager SizeQuery RPCs over loopback TCP")]
struct Args {
    /// Number of concurrent NSClient connections.
    #[arg(long, default_value_t = 1)]
    clients: usize,

    /// Maximum number of outstanding requests per client.
    #[arg(long, default_value_t = 32)]
    depth: usize,

    /// Measured requests per client.
    #[arg(long, default_value_t = 100_000)]
    requests: usize,

    /// Warmup requests per client.
    #[arg(long, default_value_t = 10_000)]
    warmup: usize,

    /// Send batch frame limit on both endpoints.
    #[arg(long, default_value_t = DEFAULT_SEND_BATCH_FRAMES)]
    send_batch_frames: usize,

    /// Receive batch frame limit on both endpoints.
    #[arg(long, default_value_t = DEFAULT_RECEIVE_BATCH_FRAMES)]
    receive_batch_frames: usize,

    /// Number of Manager request queues and handler threads.
    #[arg(long, default_value_t = 1)]
    request_queues: usize,

    /// Deadline in seconds for setup, warmup, measurement, and shutdown.
    #[arg(long, default_value_t = 120)]
    timeout_secs: u64,
}

fn serve(mut queue: manager::IncomingQueue) -> usize {
    let mut registrations = 0;
    while let Some(message) = queue.blocking_recv() {
        match message {
            manager::IncomingMessage::Register(request) => request
                .responder
                .accept(PeerId::new(request.session_id.get()))
                .expect("accept benchmark registration"),
            manager::IncomingMessage::Registered(_) => registrations += 1,
            manager::IncomingMessage::Disconnected(_) => {}
            manager::IncomingMessage::SizeQuery(request) => request
                .responder
                .respond(wire::SizeQueryResponse {
                    outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                        value_length: VALUE_LENGTH,
                    })),
                })
                .expect("reply to benchmark size query"),
            other => panic!("unexpected Manager event: {other:?}"),
        }
    }
    registrations
}

struct Workload {
    rpc: nsclient::RpcClient,
    responses: nsclient::ResponseQueue,
    session: RpcSessionId,
    credits: Vec<nsclient::RequestCredit>,
    pending: VecDeque<(RequestSeq, Instant)>,
    request: wire::SizeQueryRequest,
}

impl Workload {
    fn registered(
        rpc: nsclient::RpcClient,
        responses: nsclient::ResponseQueue,
        depth: usize,
    ) -> Self {
        let registration = responses.blocking_recv().expect("registration response");
        assert!(registration.credit.is_none());
        assert_eq!(
            (
                registration.message.session_id,
                registration.message.sequence
            ),
            (0, 0)
        );
        let Some(wire::message::Payload::RegisterResponse(response)) = registration.message.payload
        else {
            panic!("expected RegisterResponse");
        };
        let Some(wire::register_response::Outcome::Registered(registered)) = response.outcome
        else {
            panic!("benchmark registration failed: {:?}", response.outcome);
        };
        let session = RpcSessionId::new(registered.session_id);

        Self {
            credits: rpc
                .reserve_credits(session, depth)
                .expect("reserve request window"),
            pending: VecDeque::with_capacity(depth),
            request: wire::SizeQueryRequest {
                object_id: Some(wire::ObjectId {
                    namespace: b"rpc-bench".to_vec(),
                    key: b"size-query".to_vec(),
                }),
            },
            rpc,
            responses,
            session,
        }
    }

    fn exchange(&mut self, mut remaining: usize, latencies: &mut Vec<Duration>) {
        while remaining > 0 || !self.pending.is_empty() {
            while remaining > 0 {
                let Some(credit) = self.credits.pop() else {
                    break;
                };
                let request = self.request.clone();
                let sent = Instant::now();
                let sequence = self
                    .rpc
                    .size_query(credit, request)
                    .expect("submit size query");
                self.pending.push_back((sequence, sent));
                remaining -= 1;
            }

            let response = self.responses.blocking_recv().expect("size query response");
            let received = Instant::now();
            // Each connection has a single Manager handler that replies in dequeue order.
            let (sequence, sent) = self.pending.pop_front().expect("outstanding size query");
            assert_eq!(response.message.session_id, self.session.get());
            assert_eq!(response.message.sequence, sequence.get());
            assert!(matches!(
                response.message.payload,
                Some(wire::message::Payload::SizeQueryResponse(
                    wire::SizeQueryResponse {
                        outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                            value_length: VALUE_LENGTH,
                        })),
                    }
                )),
            ));
            self.credits
                .push(response.credit.expect("returned request credit"));
            latencies.push(received.duration_since(sent));
        }
    }
}

fn run(args: &Args, total_requests: usize) {
    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let mut manager = manager::Rpc::new(manager::RpcConfig {
        max_connections: args.clients,
        per_peer_request_queue_capacity: args.depth,
        max_in_flight_requests: args.depth,
        incoming_request_queue_count: args.request_queues,
        send_batch_frames: args.send_batch_frames,
        receive_batch_frames: args.receive_batch_frames,
        ..manager::RpcConfig::new(address)
    })
    .expect("configure Manager RPC");
    let handlers: Vec<_> = manager
        .take_incoming_requests()
        .expect("Manager request queues")
        .into_iter()
        .map(|queue| thread::spawn(move || serve(queue)))
        .collect();
    let address = manager.start().expect("start Manager RPC");

    let (ready, warmed_up) = mpsc::channel();
    let start = Arc::new(OnceLock::new());
    let mut endpoints = Vec::with_capacity(args.clients);
    let mut clients = Vec::with_capacity(args.clients);
    for index in 0..args.clients {
        let mut endpoint = nsclient::Rpc::new(nsclient::RpcConfig {
            client_id_suffix: Some(format!("rpc-bench-{index}")),
            incoming_request_queue_capacity: args.depth,
            incoming_response_queue_capacity: args.depth,
            max_in_flight_requests: args.depth,
            reconnect_after_registration: false,
            send_batch_frames: args.send_batch_frames,
            receive_batch_frames: args.receive_batch_frames,
            ..nsclient::RpcConfig::new(address)
        })
        .expect("configure NSClient RPC");
        endpoint
            .start(wire::RegisterRequest {
                protocol_version: u32::from(PROTOCOL_VERSION.get()),
                ..Default::default()
            })
            .expect("start NSClient RPC");

        let rpc = endpoint.client();
        let responses = endpoint.incoming_responses();
        let start = start.clone();
        let ready = ready.clone();
        let Args {
            depth,
            warmup,
            requests,
            ..
        } = *args;
        clients.push(thread::spawn(move || {
            let mut workload = Workload::registered(rpc, responses, depth);
            let mut latencies = Vec::with_capacity(requests.max(warmup));
            workload.exchange(warmup, &mut latencies);
            latencies.clear();
            ready.send(()).expect("report client warmup completion");
            drop(ready);
            start.wait();
            workload.exchange(requests, &mut latencies);
            (Instant::now(), latencies)
        }));
        endpoints.push(endpoint);
    }
    drop(ready);

    for _ in 0..args.clients {
        warmed_up.recv().expect("wait for client warmup");
    }
    let started_at = *start.get_or_init(Instant::now);
    let results: Vec<_> = clients
        .into_iter()
        .map(|client| client.join().expect("benchmark client thread"))
        .collect();
    let finished_at = results.iter().map(|(finish, _)| *finish).max().unwrap();
    let elapsed = finished_at.duration_since(started_at).as_secs_f64();

    for endpoint in &mut endpoints {
        endpoint.shutdown().expect("stop NSClient RPC");
    }
    manager.shutdown().expect("stop Manager RPC");
    let registrations_per_queue: Vec<_> = handlers
        .into_iter()
        .map(|handler| handler.join().expect("Manager benchmark handler thread"))
        .collect();
    assert_eq!(registrations_per_queue.iter().sum::<usize>(), args.clients);
    let registrations_per_queue = registrations_per_queue
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");

    let mut latencies = Vec::with_capacity(total_requests);
    for (_, samples) in results {
        latencies.extend(samples);
    }
    assert_eq!(latencies.len(), total_requests);
    latencies.sort_unstable();
    let percentile_us = |percent: u128| {
        let rank = (latencies.len() as u128 * percent).div_ceil(100) as usize;
        latencies[rank - 1].as_secs_f64() * 1_000_000.0
    };
    println!(
        concat!(
            "clients={} depth={} requests_per_client={} warmup_per_client={} request_queues={} ",
            "registrations_per_queue={} ",
            "send_batch_frames={} receive_batch_frames={} completed={} elapsed_s={:.6} ",
            "rpc_per_s={:.2} p50_us={:.3} p99_us={:.3}",
        ),
        args.clients,
        args.depth,
        args.requests,
        args.warmup,
        args.request_queues,
        registrations_per_queue,
        args.send_batch_frames,
        args.receive_batch_frames,
        total_requests,
        elapsed,
        total_requests as f64 / elapsed,
        percentile_us(50),
        percentile_us(99),
    );
}

fn main() {
    let args = Args::parse();
    assert!(args.clients > 0, "--clients must be positive");
    assert!(args.depth > 0, "--depth must be positive");
    assert!(args.requests > 0, "--requests must be positive");
    assert!(args.timeout_secs > 0, "--timeout-secs must be positive");
    let total_requests = args
        .clients
        .checked_mul(args.requests)
        .expect("total request count");
    let timeout = Duration::from_secs(args.timeout_secs);
    let (done, watch) = mpsc::channel::<()>();
    let watchdog = thread::spawn(move || {
        if watch.recv_timeout(timeout) == Err(mpsc::RecvTimeoutError::Timeout) {
            eprintln!("rpc_bench exceeded its {} s timeout", timeout.as_secs());
            std::process::exit(1);
        }
    });
    run(&args, total_requests);
    drop(done);
    watchdog.join().expect("benchmark watchdog thread");
}
