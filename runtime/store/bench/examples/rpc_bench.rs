// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use nixl_store_manager::rpc::tcp as manager;
use nixl_store_nsclient::rpc as nsclient;
use nixl_store_rpc::{DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_FRAMES};
use nixl_store_types::internal::{PeerId, RequestSeq, RpcSessionId};
use nixl_store_types::manager_rpc::{PROTOCOL_VERSION, wire};

const VALUE_LENGTH: u64 = 4096;
const NANOS_PER_SECOND: u32 = 1_000_000_000;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Mode {
    Unidirectional,
    Bidirectional,
    ReplyBypass,
    #[value(name = "nsclient-reply-bypass")]
    NsClientReplyBypass,
}

#[derive(Clone, Copy, Parser)]
#[command(about = "Measure NSClient and Manager RPCs over loopback TCP")]
struct Args {
    /// Traffic pattern to benchmark.
    #[arg(long, value_enum, default_value = "unidirectional")]
    mode: Mode,

    /// Number of concurrent NSClient connections.
    #[arg(long, default_value_t = 1)]
    clients: usize,

    /// Maximum number of outstanding requests per client.
    #[arg(long, default_value_t = 32)]
    depth: usize,

    /// Manager in-flight request limit per client in bidirectional mode (defaults to depth).
    #[arg(long)]
    manager_in_flight: Option<usize>,

    /// Measured requests per client in fixed-count modes.
    #[arg(long, default_value_t = 100_000)]
    requests: usize,

    /// Warmup requests per client in each active direction.
    #[arg(long, default_value_t = 10_000)]
    warmup: usize,

    /// Common measurement window for bidirectional and rate-controlled runs.
    #[arg(long, default_value_t = 3)]
    duration_secs: u64,

    /// Total scheduled SizeQuery requests per second across all clients.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=i64::from(NANOS_PER_SECOND)))]
    rate: Option<u32>,

    /// Requests queued behind the constrained endpoint's in-flight request in either bypass mode.
    #[arg(long, default_value_t = 32)]
    blocked_requests: usize,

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

impl Args {
    fn timed(self) -> bool {
        self.mode == Mode::Bidirectional || self.rate.is_some()
    }

    fn manager_window(self) -> usize {
        if self.mode == Mode::ReplyBypass {
            self.held_request_window()
        } else {
            self.depth
        }
    }

    fn nsclient_window(self) -> usize {
        if self.mode == Mode::NsClientReplyBypass {
            self.held_request_window()
        } else {
            self.depth
        }
    }

    fn held_request_window(self) -> usize {
        self.blocked_requests
            .checked_add(1)
            .expect("reply-bypass request window")
    }

    fn measurement(self, start: Instant) -> RunLength {
        if self.timed() {
            RunLength::Until(
                start
                    .checked_add(Duration::from_secs(self.duration_secs))
                    .expect("measurement deadline"),
            )
        } else {
            RunLength::Requests(self.requests)
        }
    }
}

#[derive(Clone, Copy)]
enum RunLength {
    Requests(usize),
    Until(Instant),
}

struct ArrivalSchedule {
    start: Instant,
    rate: u32,
    offered: usize,
    stride: usize,
    next_slot: usize,
}

impl ArrivalSchedule {
    fn next_arrival(&self) -> Option<Instant> {
        if self.next_slot >= self.offered {
            return None;
        }
        let nanos_per_second = u128::from(NANOS_PER_SECOND);
        let offset = (self.next_slot as u128 * nanos_per_second).div_ceil(u128::from(self.rate));
        Some(
            self.start
                + Duration::new(
                    (offset / nanos_per_second) as u64,
                    (offset % nanos_per_second) as u32,
                ),
        )
    }

    fn remaining(&self) -> usize {
        self.offered
            .saturating_sub(self.next_slot)
            .div_ceil(self.stride)
    }

    fn enqueue_due(
        &mut self,
        now: Instant,
        waiting: &mut VecDeque<Instant>,
        capacity: usize,
    ) -> usize {
        let Some(elapsed) = now.checked_duration_since(self.start) else {
            return 0;
        };
        // A slot rounded up to a nanosecond is due exactly when elapsed time reaches it.
        let due = elapsed.as_nanos() * u128::from(self.rate) / u128::from(NANOS_PER_SECOND) + 1;
        let due = due.min(self.offered as u128) as usize;
        let arrivals = due.saturating_sub(self.next_slot).div_ceil(self.stride);
        let admitted = arrivals.min(capacity - waiting.len());
        for _ in 0..admitted {
            waiting.push_back(self.next_arrival().expect("due arrival"));
            self.next_slot = self.next_slot.saturating_add(self.stride);
        }
        let missed = arrivals - admitted;
        self.next_slot = self
            .next_slot
            .saturating_add(missed.saturating_mul(self.stride));
        missed
    }
}

#[derive(Default)]
struct Samples {
    latencies: Vec<Duration>,
    drained: usize,
    missed: usize,
}

impl Samples {
    fn record(&mut self, length: RunLength, started: Instant, received: Instant) {
        self.latencies.push(received.duration_since(started));
        self.drained += usize::from(matches!(length, RunLength::Until(end) if received >= end));
    }

    fn summarize(mut self, elapsed: f64) -> Option<Stats> {
        let sample_count = self.latencies.len();
        if sample_count == 0 {
            return None;
        }
        let mut percentile_us = |permille: u128| {
            let rank = (sample_count as u128 * permille).div_ceil(1_000) as usize;
            let (_, sample, _) = self.latencies.select_nth_unstable(rank - 1);
            sample.as_secs_f64() * 1_000_000.0
        };
        let completed = sample_count - self.drained;
        Some(Stats {
            completed,
            drained: self.drained,
            rate: completed as f64 / elapsed,
            p50_us: percentile_us(500),
            p99_us: percentile_us(990),
            p999_us: percentile_us(999),
            max_us: percentile_us(1_000),
        })
    }
}

struct Stats {
    completed: usize,
    drained: usize,
    rate: f64,
    p50_us: f64,
    p99_us: f64,
    p999_us: f64,
    max_us: f64,
}

impl Stats {
    const NO_SAMPLES: Self = Self {
        completed: 0,
        drained: 0,
        rate: 0.0,
        p50_us: f64::NAN,
        p99_us: f64::NAN,
        p999_us: f64::NAN,
        max_us: f64::NAN,
    };
}

struct Window<C> {
    credits: Vec<C>,
    pending: VecDeque<(RequestSeq, Instant)>,
    submitted: usize,
}

impl<C> Window<C> {
    fn new(credits: Vec<C>) -> Self {
        Self {
            pending: VecDeque::with_capacity(credits.len()),
            credits,
            submitted: 0,
        }
    }

    fn fill<P>(
        &mut self,
        length: RunLength,
        mut prepare: impl FnMut() -> P,
        mut submit: impl FnMut(C, P) -> RequestSeq,
    ) -> usize {
        let before = self.submitted;
        while !self.credits.is_empty() {
            if matches!(length, RunLength::Requests(limit) if self.submitted >= limit) {
                break;
            }
            let request = prepare();
            let sent = Instant::now();
            if matches!(length, RunLength::Until(end) if sent >= end) {
                break;
            }
            self.submit(sent, |credit| submit(credit, request));
        }
        self.submitted - before
    }

    fn submit(&mut self, started: Instant, issue: impl FnOnce(C) -> RequestSeq) {
        let credit = self.credits.pop().expect("available request credit");
        self.pending.push_back((issue(credit), started));
        self.submitted += 1;
    }

    fn complete(&mut self, sequence: u64, credit: C) -> Instant {
        // Each connection has a single responder in each direction.
        let (expected, started) = self.pending.pop_front().expect("outstanding request");
        assert_eq!(sequence, expected.get());
        self.credits.push(credit);
        started
    }
}

type SizeQuery = manager::IncomingRequest<wire::SizeQueryRequest, wire::SizeQueryResponse>;

fn answer_size_query(request: SizeQuery) {
    request
        .responder
        .respond(wire::SizeQueryResponse {
            outcome: Some(wire::size_query_response::Outcome::Size(wire::ObjectSize {
                value_length: VALUE_LENGTH,
            })),
        })
        .expect("reply to benchmark size query");
}

fn serve(
    mut queue: manager::IncomingQueue,
    registered: Option<mpsc::Sender<manager::Peer>>,
    held_queries: Option<mpsc::Sender<SizeQuery>>,
) -> usize {
    let mut registrations = 0;
    while let Some(message) = queue.blocking_recv() {
        match message {
            manager::IncomingMessage::Register(request) => request
                .responder
                .accept(PeerId::new(request.session_id.get()))
                .expect("accept benchmark registration"),
            manager::IncomingMessage::Registered(peer) => {
                registrations += 1;
                if let Some(registered) = &registered {
                    registered
                        .send(peer)
                        .expect("report registered Manager peer");
                }
            }
            manager::IncomingMessage::Disconnected(_) => {}
            manager::IncomingMessage::SizeQuery(request) => {
                if let Some(held_queries) = &held_queries {
                    held_queries
                        .send(request)
                        .expect("hold benchmark size query");
                } else {
                    answer_size_query(request);
                }
            }
            other => panic!("unexpected Manager event: {other:?}"),
        }
    }
    registrations
}

struct NsClientWorkload {
    rpc: nsclient::RpcClient,
    responses: nsclient::ResponseQueue,
    session: RpcSessionId,
    window: Window<nsclient::RequestCredit>,
    request: wire::SizeQueryRequest,
}

impl NsClientWorkload {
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
            window: Window::new(
                rpc.reserve_credits(session, depth)
                    .expect("reserve NSClient request window"),
            ),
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

    fn fill(&mut self, length: RunLength) -> usize {
        self.window.fill(
            length,
            || self.request.clone(),
            |credit, request| {
                self.rpc
                    .size_query(credit, request)
                    .expect("submit size query")
            },
        )
    }

    fn next_response(&mut self) -> (Instant, Instant) {
        let response = self.responses.blocking_recv().expect("size query response");
        let received = Instant::now();
        (self.complete_response(response), received)
    }

    fn exchange(&mut self, length: RunLength, samples: &mut Samples) {
        self.window.submitted = 0;
        loop {
            self.fill(length);
            if self.window.pending.is_empty() {
                break;
            }
            let (sent, received) = self.next_response();
            samples.record(length, sent, received);
        }
    }

    fn relay_responses(
        &self,
    ) -> (
        mpsc::Receiver<nsclient::IncomingResponse>,
        thread::JoinHandle<()>,
    ) {
        let queue = self.responses.clone();
        let (sender, receiver) = mpsc::sync_channel(self.window.credits.len());
        let relay = thread::spawn(move || {
            while let Some(response) = queue.blocking_recv() {
                if sender.send(response).is_err() {
                    break;
                }
            }
        });
        (receiver, relay)
    }

    fn exchange_at_rate(
        &mut self,
        mut schedule: ArrivalSchedule,
        end: Instant,
        replies: mpsc::Receiver<nsclient::IncomingResponse>,
        samples: &mut Samples,
    ) {
        let length = RunLength::Until(end);
        self.window.submitted = 0;
        let backlog_limit = self.window.credits.len();
        let mut waiting = VecDeque::new();
        let mut reply = None;
        let mut observed_at = Instant::now();
        while observed_at < end {
            // Free credits let arrivals go straight to RPC, in addition to the waiting backlog.
            let capacity = backlog_limit + self.window.credits.len();
            // Count arrivals through the reply's dequeue time before returning its credit.
            samples.missed += schedule.enqueue_due(observed_at, &mut waiting, capacity);
            if let Some(response) = reply.take() {
                samples.record(length, self.complete_response(response), observed_at);
            }
            while !self.window.credits.is_empty() && !waiting.is_empty() {
                let request = self.request.clone();
                if Instant::now() >= end {
                    break;
                }
                let arrival = waiting.pop_front().expect("queued arrival");
                self.window.submit(arrival, |credit| {
                    self.rpc
                        .size_query(credit, request)
                        .expect("submit size query")
                });
            }
            // Without a credit we can account for elapsed arrivals when a reply returns one.
            let wake_at = if self.window.credits.is_empty() {
                end
            } else {
                schedule.next_arrival().unwrap_or(end)
            };
            reply = match replies.recv_timeout(wake_at.saturating_duration_since(Instant::now())) {
                Ok(reply) => Some(reply),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => panic!("size query response relay"),
            };
            observed_at = Instant::now();
        }
        samples.missed += waiting.len() + schedule.remaining();
        if let Some(response) = reply {
            samples.record(length, self.complete_response(response), observed_at);
        }
        while !self.window.pending.is_empty() {
            let response = replies.recv().expect("drain size query response");
            let received = Instant::now();
            samples.record(length, self.complete_response(response), received);
        }
    }

    fn complete_response(&mut self, response: nsclient::IncomingResponse) -> Instant {
        assert_eq!(response.message.session_id, self.session.get());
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
        self.window.complete(
            response.message.sequence,
            response.credit.expect("returned request credit"),
        )
    }
}

struct ManagerPeer {
    session: RpcSessionId,
    window: Window<manager::RequestCredit>,
}

struct ManagerWorkload {
    rpc: manager::RpcClient,
    responses: manager::ResponseQueue,
    peers: HashMap<PeerId, ManagerPeer>,
}

impl ManagerWorkload {
    fn new(manager: &manager::Rpc, registrations: Vec<manager::Peer>, depth: usize) -> Self {
        let rpc = manager.client();
        let peers = registrations
            .into_iter()
            .map(|peer| {
                let credits = rpc
                    .reserve_credits(peer.peer_id, peer.session_id, depth)
                    .expect("reserve Manager request window");
                (
                    peer.peer_id,
                    ManagerPeer {
                        session: peer.session_id,
                        window: Window::new(credits),
                    },
                )
            })
            .collect();
        Self {
            rpc,
            responses: manager.incoming_responses(),
            peers,
        }
    }

    fn fill(
        rpc: &manager::RpcClient,
        window: &mut Window<manager::RequestCredit>,
        length: RunLength,
    ) -> usize {
        window.fill(
            length,
            wire::InstallReadFence::default,
            |credit, request| {
                rpc.install_read_fence(credit, request)
                    .expect("submit read fence")
            },
        )
    }

    fn begin(&mut self, length: RunLength) -> usize {
        self.peers
            .values_mut()
            .map(|peer| {
                peer.window.submitted = 0;
                Self::fill(&self.rpc, &mut peer.window, length)
            })
            .sum()
    }

    fn next_response(&mut self) -> (&mut Window<manager::RequestCredit>, Instant, Instant) {
        let response = self.responses.blocking_recv().expect("read-fence response");
        let received = Instant::now();
        let peer = self
            .peers
            .get_mut(&response.peer_id)
            .expect("response peer");
        assert_eq!(response.message.session_id, peer.session.get());
        assert_eq!(
            response.message.payload,
            Some(wire::message::Payload::ReadFenceInstalled(
                wire::ReadFenceInstalled::default(),
            ))
        );
        let sent = peer
            .window
            .complete(response.message.sequence, response.credit);
        (&mut peer.window, sent, received)
    }

    fn exchange(&mut self, length: RunLength, samples: &mut Samples) {
        let rpc = self.rpc.clone();
        let mut pending = self.begin(length);
        while pending > 0 {
            let (window, sent, received) = self.next_response();
            samples.record(length, sent, received);
            pending = pending - 1 + Self::fill(&rpc, window, length);
        }
    }
}

type Fence = nsclient::IncomingRequest<wire::InstallReadFence, wire::ReadFenceInstalled>;

fn fence(message: nsclient::IncomingMessage) -> Fence {
    let nsclient::IncomingMessage::InstallReadFence(request) = message else {
        panic!("unexpected NSClient request: {message:?}");
    };
    assert_eq!(request.payload, wire::InstallReadFence::default());
    request
}

fn answer(request: Fence) {
    request
        .responder
        .respond(wire::ReadFenceInstalled::default())
        .expect("reply to read fence");
}

struct ClientResult {
    finished: Instant,
    samples: Samples,
    held_fence: Option<(nsclient::IncomingQueue, Fence)>,
    response_relay: Option<thread::JoinHandle<()>>,
}

fn run(args: &Args, expected_requests: Option<usize>) -> Result<(), &'static str> {
    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let nsclient_reply_bypass = args.mode == Mode::NsClientReplyBypass;
    let manager_window = args.manager_window();
    let nsclient_window = args.nsclient_window();
    let nsclient_in_flight = if nsclient_reply_bypass { 1 } else { args.depth };
    let total_manager_credits = args
        .clients
        .checked_mul(manager_window)
        .expect("total Manager request credits");
    let manager_in_flight = if args.mode == Mode::ReplyBypass {
        1
    } else {
        args.manager_in_flight.unwrap_or(args.depth)
    };
    let default_config = manager::RpcConfig::new(address);
    let mut manager = manager::Rpc::new(manager::RpcConfig {
        max_connections: args.clients,
        per_peer_request_queue_capacity: args.depth,
        per_peer_response_queue_capacity: default_config
            .per_peer_response_queue_capacity
            .max(manager_window),
        incoming_response_queue_capacity: default_config
            .incoming_response_queue_capacity
            .max(total_manager_credits),
        max_in_flight_requests: manager_in_flight,
        incoming_request_queue_count: args.request_queues,
        send_batch_frames: args.send_batch_frames,
        receive_batch_frames: args.receive_batch_frames,
        ..default_config
    })
    .expect("configure Manager RPC");
    let (registered, registrations) = mpsc::channel();
    let (hold_query, held_queries) = mpsc::channel();
    let handlers: Vec<_> = manager
        .take_incoming_requests()
        .expect("Manager request queues")
        .into_iter()
        .map(|queue| {
            let registered = (args.mode != Mode::Unidirectional).then(|| registered.clone());
            let hold_query = nsclient_reply_bypass.then(|| hold_query.clone());
            thread::spawn(move || serve(queue, registered, hold_query))
        })
        .collect();
    drop(registered);
    drop(hold_query);
    let address = manager.start().expect("start Manager RPC");

    let (ready, warmed_up) = mpsc::channel();
    let start = Arc::new(OnceLock::new());
    let mut endpoints = Vec::with_capacity(args.clients);
    let mut clients = Vec::with_capacity(args.clients);
    let mut client_helpers = Vec::new();
    let mut nsclient_backlogs = Vec::new();
    for index in 0..args.clients {
        let mut endpoint = nsclient::Rpc::new(nsclient::RpcConfig {
            client_id_suffix: Some(format!("rpc-bench-{index}")),
            incoming_request_queue_capacity: args.depth.max(manager_in_flight),
            incoming_response_queue_capacity: nsclient_window,
            max_in_flight_requests: nsclient_in_flight,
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
        let requests = endpoint.incoming_requests();
        if args.mode == Mode::Bidirectional || nsclient_reply_bypass {
            let requests = requests.clone();
            client_helpers.push(thread::spawn(move || {
                while let Some(message) = requests.blocking_recv() {
                    answer(fence(message));
                }
            }));
        }
        if nsclient_reply_bypass {
            let mut workload = NsClientWorkload::registered(rpc, responses, nsclient_window);
            assert_eq!(
                workload.fill(RunLength::Requests(nsclient_window)),
                nsclient_window
            );
            nsclient_backlogs.push(workload);
            endpoints.push(endpoint);
            continue;
        }
        let start = start.clone();
        let ready = ready.clone();
        let args = *args;
        clients.push(thread::spawn(move || {
            let mut workload = NsClientWorkload::registered(rpc, responses, args.depth);
            let held_fence = (args.mode == Mode::ReplyBypass).then(|| {
                // Leave the Manager's sole in-flight slot occupied throughout the run.
                fence(requests.blocking_recv().expect("first Manager read fence"))
            });
            let sample_capacity = if args.timed() {
                args.warmup
            } else {
                args.requests.max(args.warmup)
            };
            let mut samples = Samples {
                latencies: Vec::with_capacity(sample_capacity),
                ..Samples::default()
            };
            workload.exchange(RunLength::Requests(args.warmup), &mut samples);
            samples.latencies.clear();
            let pace = args.rate.map(|rate| {
                let offered = expected_requests.expect("rate-controlled arrival count");
                let sample_capacity = offered.div_ceil(args.clients);
                if let Err(error) = samples.latencies.try_reserve_exact(sample_capacity) {
                    eprintln!("could not preallocate rate-mode latency samples: {error}");
                }
                (rate, offered, workload.relay_responses())
            });
            ready.send(()).expect("report client warmup completion");
            drop(ready);
            let started_at = *start.wait();
            let length = args.measurement(started_at);
            let response_relay = if let Some((rate, offered, (replies, relay))) = pace {
                let RunLength::Until(end) = length else {
                    unreachable!("rate-controlled runs are timed");
                };
                let schedule = ArrivalSchedule {
                    start: started_at,
                    rate,
                    offered,
                    stride: args.clients,
                    next_slot: index,
                };
                workload.exchange_at_rate(schedule, end, replies, &mut samples);
                Some(relay)
            } else {
                workload.exchange(length, &mut samples);
                None
            };
            let finished = Instant::now();
            let held_fence = held_fence.map(|held| {
                assert!(
                    matches!(requests.try_recv(), Err(mpsc::TryRecvError::Empty)),
                    "another Manager request passed the in-flight limit"
                );
                (requests, held)
            });
            ClientResult {
                finished,
                samples,
                held_fence,
                response_relay,
            }
        }));
        endpoints.push(endpoint);
    }

    let mut held_size_queries = Vec::new();
    if nsclient_reply_bypass {
        let mut peers = HashSet::with_capacity(args.clients);
        for _ in 0..args.clients {
            let request = held_queries.recv().expect("first NSClient size query");
            assert!(peers.insert(request.request_id.peer_id()));
            held_size_queries.push(request);
        }
    }

    let mut backlog = None;
    let mut reverse = None;
    if args.mode != Mode::Unidirectional {
        // Manager reports Registered after activating the binding. The NSClient
        // can see its registration reply before that activation completes.
        let peers = (0..args.clients)
            .map(|_| registrations.recv().expect("Manager registration"))
            .collect();
        let mut workload = ManagerWorkload::new(&manager, peers, manager_window);
        if args.mode == Mode::ReplyBypass {
            assert_eq!(
                workload.begin(RunLength::Requests(manager_window)),
                total_manager_credits
            );
            backlog = Some(workload);
        } else {
            let start = start.clone();
            let ready = ready.clone();
            let args = *args;
            reverse = Some(thread::spawn(move || {
                let mut samples = Samples::default();
                if nsclient_reply_bypass {
                    let warmup = args.clients.checked_mul(args.warmup).expect("total warmup");
                    let measured = expected_requests.expect("Manager request count");
                    samples.latencies.reserve_exact(warmup.max(measured));
                }
                workload.exchange(RunLength::Requests(args.warmup), &mut samples);
                samples.latencies.clear();
                ready.send(()).expect("report Manager warmup completion");
                drop(ready);
                workload.exchange(args.measurement(*start.wait()), &mut samples);
                (samples, Instant::now())
            }));
        }
    }
    drop(ready);

    for _ in 0..clients.len() + usize::from(reverse.is_some()) {
        warmed_up.recv().expect("wait for warmup");
    }
    #[cfg(feature = "send-queue-diagnostics")]
    let diagnostics_start = manager.send_queue_diagnostics();
    let started_at = *start.get_or_init(Instant::now);
    let mut results: Vec<_> = clients
        .into_iter()
        .map(|client| client.join().expect("benchmark client thread"))
        .collect();
    let reverse = reverse.map(|worker| worker.join().expect("Manager benchmark driver"));
    let elapsed = match args.measurement(started_at) {
        RunLength::Until(end) => end.duration_since(started_at),
        RunLength::Requests(_) => {
            let finished = if nsclient_reply_bypass {
                reverse.as_ref().expect("Manager benchmark result").1
            } else {
                results.iter().map(|result| result.finished).max().unwrap()
            };
            finished.duration_since(started_at)
        }
    }
    .as_secs_f64();
    let reverse = reverse.map(|(samples, _)| samples);
    #[cfg(feature = "send-queue-diagnostics")]
    let diagnostics_end = manager.send_queue_diagnostics();

    if let Some(workload) = &backlog {
        assert!(
            matches!(
                workload.responses.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ),
            "a Manager request completed before its responder was released"
        );
    }
    let mut samples = Samples::default();
    if let Some((first, rest)) = results.split_first_mut() {
        // Reuse the first sample buffer and keep its fence for cleanup below.
        samples = std::mem::take(&mut first.samples);
        let extra_samples = rest
            .iter()
            .map(|result| result.samples.latencies.len())
            .sum();
        samples.latencies.reserve_exact(extra_samples);
    }
    for result in results {
        if let Some((queue, held)) = result.held_fence {
            answer(held);
            for _ in 0..args.blocked_requests {
                answer(fence(
                    queue.blocking_recv().expect("queued Manager read fence"),
                ));
            }
        }
        samples.latencies.extend(result.samples.latencies);
        samples.drained += result.samples.drained;
        samples.missed += result.samples.missed;
        client_helpers.extend(result.response_relay);
    }
    if let Some(mut workload) = backlog {
        for _ in 0..total_manager_credits {
            workload.next_response();
        }
    }

    if nsclient_reply_bypass {
        assert!(
            matches!(held_queries.try_recv(), Err(mpsc::TryRecvError::Empty)),
            "another NSClient request passed the in-flight limit"
        );
        for request in held_size_queries {
            answer_size_query(request);
        }
        let blocked = args
            .clients
            .checked_mul(args.blocked_requests)
            .expect("total blocked NSClient requests");
        for _ in 0..blocked {
            answer_size_query(held_queries.recv().expect("queued NSClient size query"));
        }
        for mut workload in nsclient_backlogs {
            for _ in 0..nsclient_window {
                workload.next_response();
            }
            assert!(workload.window.pending.is_empty());
            assert_eq!(workload.window.credits.len(), nsclient_window);
        }
    }

    for endpoint in &mut endpoints {
        endpoint.shutdown().expect("stop NSClient RPC");
    }
    for helper in client_helpers {
        helper.join().expect("NSClient benchmark helper");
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

    let (samples, reverse, direction, empty_error) = if nsclient_reply_bypass {
        (
            reverse.expect("Manager benchmark samples"),
            None,
            "manager-to-nsclient",
            "no latency samples in the Manager-to-NSClient direction",
        )
    } else {
        (
            samples,
            reverse,
            "nsclient-to-manager",
            "no latency samples in the NSClient-to-Manager direction",
        )
    };
    let missed = samples.missed;
    if let Some(expected) = expected_requests {
        assert_eq!(samples.latencies.len() + missed, expected);
    }
    let stats = match samples.summarize(elapsed) {
        Some(stats) => stats,
        None if args.rate.is_some() => Stats::NO_SAMPLES,
        None => return Err(empty_error),
    };
    let reverse = reverse
        .map(|samples| {
            samples
                .summarize(elapsed)
                .ok_or("no latency samples in the Manager-to-NSClient direction")
        })
        .transpose()?;
    let mode = args.mode.to_possible_value().expect("benchmark mode");
    let rate_fields = args.rate.map_or_else(String::new, |rate| {
        let offered = expected_requests.expect("rate-controlled arrival count");
        let missed_fraction = missed as f64 / offered as f64;
        format!(
            " offered_rpc_per_s={rate} offered={offered} missed={missed} \
             missed_fraction={missed_fraction} latency_scope=replies"
        )
    });
    println!(
        concat!(
            "clients={} depth={} requests_per_client={} warmup_per_client={} request_queues={} ",
            "registrations_per_queue={} ",
            "send_batch_frames={} receive_batch_frames={} completed={} elapsed_s={:.6} ",
            "rpc_per_s={:.2} p50_us={:.3} p99_us={:.3} p999_us={:.3} max_us={:.3} mode={} ",
            "direction={} drained={} blocked_requests_per_client={} ",
            "manager_in_flight={}{}{}",
        ),
        args.clients,
        args.depth,
        if args.timed() { 0 } else { args.requests },
        args.warmup,
        args.request_queues,
        registrations_per_queue,
        args.send_batch_frames,
        args.receive_batch_frames,
        stats.completed,
        elapsed,
        stats.rate,
        stats.p50_us,
        stats.p99_us,
        stats.p999_us,
        stats.max_us,
        mode.get_name(),
        direction,
        stats.drained,
        if args.mode == Mode::ReplyBypass || nsclient_reply_bypass {
            args.blocked_requests
        } else {
            0
        },
        manager_in_flight,
        if nsclient_reply_bypass {
            " nsclient_in_flight=1"
        } else {
            ""
        },
        rate_fields,
    );
    if let Some(reverse) = reverse {
        println!(
            concat!(
                "direction=manager-to-nsclient completed={} elapsed_s={:.6} ",
                "rpc_per_s={:.2} p50_us={:.3} p99_us={:.3} p999_us={:.3} max_us={:.3} ",
                "drained={} combined_rpc_per_s={:.2}",
            ),
            reverse.completed,
            elapsed,
            reverse.rate,
            reverse.p50_us,
            reverse.p99_us,
            reverse.p999_us,
            reverse.max_us,
            reverse.drained,
            stats.rate + reverse.rate,
        );
    }
    #[cfg(feature = "send-queue-diagnostics")]
    println!(
        concat!(
            "diagnostics=manager-send-queue bypasses={} middle_removals={} ",
            "middle_removals_with_trailing_requests={} ",
            "blocked_requests_scanned_with_reply={} blocked_requests_scanned_without_reply={}"
        ),
        diagnostics_end.bypasses - diagnostics_start.bypasses,
        diagnostics_end.middle_removals - diagnostics_start.middle_removals,
        diagnostics_end.middle_removals_with_trailing_requests
            - diagnostics_start.middle_removals_with_trailing_requests,
        diagnostics_end.blocked_requests_scanned_with_reply
            - diagnostics_start.blocked_requests_scanned_with_reply,
        diagnostics_end.blocked_requests_scanned_without_reply
            - diagnostics_start.blocked_requests_scanned_without_reply,
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    assert!(args.clients > 0, "--clients must be positive");
    assert!(args.depth > 0, "--depth must be positive");
    assert!(args.timeout_secs > 0, "--timeout-secs must be positive");
    if let Some(limit) = args.manager_in_flight {
        assert!(
            args.mode == Mode::Bidirectional,
            "--manager-in-flight requires bidirectional mode"
        );
        assert!(limit > 0, "--manager-in-flight must be positive");
    }
    if args.rate.is_some() {
        assert!(
            args.mode == Mode::Unidirectional,
            "--rate requires unidirectional mode"
        );
    }
    if args.timed() {
        assert!(args.duration_secs > 0, "--duration-secs must be positive");
        assert!(
            args.duration_secs < args.timeout_secs,
            "--duration-secs must be less than --timeout-secs"
        );
    }
    let expected_requests = if let Some(rate) = args.rate {
        Some(
            u64::from(rate)
                .checked_mul(args.duration_secs)
                .and_then(|total| usize::try_from(total).ok())
                .expect("total scheduled request count"),
        )
    } else if args.timed() {
        None
    } else {
        assert!(args.requests > 0, "--requests must be positive");
        Some(
            args.clients
                .checked_mul(args.requests)
                .expect("total request count"),
        )
    };
    let timeout = Duration::from_secs(args.timeout_secs);
    let (done, watch) = mpsc::channel::<()>();
    let watchdog = thread::spawn(move || {
        if watch.recv_timeout(timeout) == Err(mpsc::RecvTimeoutError::Timeout) {
            eprintln!("rpc_bench exceeded its {} s timeout", timeout.as_secs());
            std::process::exit(1);
        }
    });
    let result = run(&args, expected_requests);
    drop(done);
    watchdog.join().expect("benchmark watchdog thread");
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("rpc_bench: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_bypass_sizes_the_blocked_endpoint_independently_of_pipeline_depth() {
        for (mode, windows) in [
            ("reply-bypass", (129, 8)),
            ("nsclient-reply-bypass", (8, 129)),
        ] {
            let args = Args::try_parse_from([
                "rpc_bench",
                "--mode",
                mode,
                "--depth",
                "8",
                "--blocked-requests",
                "128",
            ])
            .unwrap();
            assert_eq!((args.manager_window(), args.nsclient_window()), windows);
        }
    }

    #[test]
    fn scheduled_arrivals_are_staggered_and_rounded_from_the_common_start() {
        let start = Instant::now();
        let mut even = ArrivalSchedule {
            start,
            rate: 3,
            offered: 6,
            stride: 2,
            next_slot: 0,
        };
        let mut odd = ArrivalSchedule {
            next_slot: 1,
            ..even
        };
        let at = |nanos| start + Duration::from_nanos(nanos);
        let mut waiting = VecDeque::new();

        assert_eq!(odd.next_arrival(), Some(at(333_333_334)));
        assert_eq!(odd.enqueue_due(at(333_333_333), &mut waiting, 3), 0);
        assert!(waiting.is_empty());
        assert_eq!(odd.enqueue_due(at(333_333_334), &mut waiting, 3), 0);
        assert_eq!(waiting.pop_front(), Some(at(333_333_334)));
        assert_eq!(odd.next_arrival(), Some(at(1_000_000_000)));
        assert_eq!(odd.enqueue_due(at(2_000_000_000), &mut waiting, 3), 0);
        assert_eq!(waiting, [at(1_000_000_000), at(1_666_666_667)]);
        assert_eq!(odd.remaining(), 0);

        waiting.clear();
        assert_eq!(even.enqueue_due(at(2_000_000_000), &mut waiting, 3), 0);
        assert_eq!(waiting, [start, at(666_666_667), at(1_333_333_334)]);
        assert_eq!(even.next_arrival(), None);
    }

    #[test]
    fn overdue_arrivals_keep_only_the_oldest_that_fit() {
        let start = Instant::now();
        let at = |millis| start + Duration::from_millis(millis);
        let mut schedule = ArrivalSchedule {
            start,
            rate: 10,
            offered: 10,
            stride: 1,
            next_slot: 0,
        };
        let mut waiting = VecDeque::new();

        assert_eq!(schedule.enqueue_due(at(500), &mut waiting, 2), 4);
        assert_eq!(waiting, [start, at(100)]);
        assert_eq!(schedule.next_arrival(), Some(at(600)));
        waiting.pop_front();
        assert_eq!(schedule.enqueue_due(at(700), &mut waiting, 2), 1);
        assert_eq!(waiting, [at(100), at(600)]);
        assert_eq!(schedule.remaining(), 2);
    }

    #[test]
    fn paced_latency_includes_waiting_for_credit_and_retains_late_replies() {
        let arrival = Instant::now();
        let submitted = arrival + Duration::from_micros(80);
        let received = submitted + Duration::from_micros(20);
        let length = RunLength::Until(submitted);
        let mut window = Window::new(vec![()]);
        let mut samples = Samples::default();
        window.submit(arrival, |()| RequestSeq::new(1));
        samples.record(length, window.complete(1, ()), received);

        assert_eq!(samples.latencies, [Duration::from_micros(100)]);
        assert_eq!(samples.drained, 1);
    }

    #[test]
    fn empty_measurement_has_no_latency_summary() {
        assert!(Samples::default().summarize(1.0).is_none());
    }

    #[test]
    fn latency_summary_uses_nearest_ranks_including_drained_replies() {
        let samples = Samples {
            latencies: (1..=1_001).rev().map(Duration::from_micros).collect(),
            drained: 1,
            ..Samples::default()
        };
        let stats = samples.summarize(1.0).unwrap();

        assert_eq!((stats.completed, stats.drained), (1_000, 1));
        for (latency, expected) in [
            (stats.p50_us, 501.0),
            (stats.p99_us, 991.0),
            (stats.p999_us, 1_000.0),
            (stats.max_us, 1_001.0),
        ] {
            assert!((latency - expected).abs() < 1e-9);
        }
    }
}
