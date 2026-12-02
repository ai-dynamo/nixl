// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque};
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

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Mode {
    Unidirectional,
    Bidirectional,
    ReplyBypass,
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

    /// Measured SizeQuery requests per client in unidirectional and reply-bypass modes.
    #[arg(long, default_value_t = 100_000)]
    requests: usize,

    /// Warmup requests per client in each active direction.
    #[arg(long, default_value_t = 10_000)]
    warmup: usize,

    /// Common measurement window in bidirectional mode.
    #[arg(long, default_value_t = 3)]
    duration_secs: u64,

    /// Manager requests queued behind one in-flight request per client in reply-bypass mode.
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
    fn manager_window(self) -> usize {
        match self.mode {
            Mode::Unidirectional | Mode::Bidirectional => self.depth,
            Mode::ReplyBypass => self
                .blocked_requests
                .checked_add(1)
                .expect("Manager request window"),
        }
    }

    fn measurement(self, start: Instant) -> RunLength {
        if self.mode == Mode::Bidirectional {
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

#[derive(Default)]
struct Samples {
    latencies: Vec<Duration>,
    drained: usize,
}

impl Samples {
    fn record(&mut self, length: RunLength, sent: Instant, received: Instant) {
        self.latencies.push(received.duration_since(sent));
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
            let credit = self.credits.pop().expect("available request credit");
            self.pending.push_back((submit(credit, request), sent));
            self.submitted += 1;
        }
        self.submitted - before
    }

    fn complete(&mut self, sequence: u64, credit: C) -> Instant {
        // Each connection has a single responder in each direction.
        let (expected, sent) = self.pending.pop_front().expect("outstanding request");
        assert_eq!(sequence, expected.get());
        self.credits.push(credit);
        sent
    }
}

fn serve(
    mut queue: manager::IncomingQueue,
    registered: Option<mpsc::Sender<manager::Peer>>,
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

    fn exchange(&mut self, length: RunLength, samples: &mut Samples) {
        self.window.submitted = 0;
        loop {
            self.window.fill(
                length,
                || self.request.clone(),
                |credit, request| {
                    self.rpc
                        .size_query(credit, request)
                        .expect("submit size query")
                },
            );
            if self.window.pending.is_empty() {
                break;
            }
            let response = self.responses.blocking_recv().expect("size query response");
            let received = Instant::now();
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
            let sent = self.window.complete(
                response.message.sequence,
                response.credit.expect("returned request credit"),
            );
            samples.record(length, sent, received);
        }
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
}

fn run(args: &Args, expected_requests: Option<usize>) -> Result<(), &'static str> {
    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let manager_window = args.manager_window();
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
    let handlers: Vec<_> = manager
        .take_incoming_requests()
        .expect("Manager request queues")
        .into_iter()
        .map(|queue| {
            let registered = (args.mode != Mode::Unidirectional).then(|| registered.clone());
            thread::spawn(move || serve(queue, registered))
        })
        .collect();
    drop(registered);
    let address = manager.start().expect("start Manager RPC");

    let (ready, warmed_up) = mpsc::channel();
    let start = Arc::new(OnceLock::new());
    let mut endpoints = Vec::with_capacity(args.clients);
    let mut clients = Vec::with_capacity(args.clients);
    let mut responders = Vec::new();
    for index in 0..args.clients {
        let mut endpoint = nsclient::Rpc::new(nsclient::RpcConfig {
            client_id_suffix: Some(format!("rpc-bench-{index}")),
            incoming_request_queue_capacity: args.depth.max(manager_in_flight),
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
        let requests = endpoint.incoming_requests();
        if args.mode == Mode::Bidirectional {
            let requests = requests.clone();
            responders.push(thread::spawn(move || {
                while let Some(message) = requests.blocking_recv() {
                    answer(fence(message));
                }
            }));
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
            let sample_capacity = if args.mode == Mode::Bidirectional {
                args.warmup
            } else {
                args.requests.max(args.warmup)
            };
            let mut samples = Samples {
                latencies: Vec::with_capacity(sample_capacity),
                drained: 0,
            };
            workload.exchange(RunLength::Requests(args.warmup), &mut samples);
            samples.latencies.clear();
            ready.send(()).expect("report client warmup completion");
            drop(ready);
            workload.exchange(args.measurement(*start.wait()), &mut samples);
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
            }
        }));
        endpoints.push(endpoint);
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
                workload.exchange(RunLength::Requests(args.warmup), &mut samples);
                samples.latencies.clear();
                ready.send(()).expect("report Manager warmup completion");
                drop(ready);
                workload.exchange(args.measurement(*start.wait()), &mut samples);
                samples
            }));
        }
    }
    drop(ready);

    for _ in 0..args.clients + usize::from(reverse.is_some()) {
        warmed_up.recv().expect("wait for warmup");
    }
    #[cfg(feature = "send-queue-diagnostics")]
    let diagnostics_start = manager.send_queue_diagnostics();
    let started_at = *start.get_or_init(Instant::now);
    let mut results: Vec<_> = clients
        .into_iter()
        .map(|client| client.join().expect("benchmark client thread"))
        .collect();
    let elapsed = match args.measurement(started_at) {
        RunLength::Until(end) => end.duration_since(started_at),
        RunLength::Requests(_) => {
            let finished = results.iter().map(|result| result.finished).max().unwrap();
            finished.duration_since(started_at)
        }
    }
    .as_secs_f64();
    let reverse = reverse.map(|worker| worker.join().expect("Manager benchmark driver"));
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
    let (first, rest) = results.split_first_mut().expect("benchmark client results");
    // Reuse the first sample buffer and keep its fence for cleanup below.
    let mut samples = std::mem::take(&mut first.samples);
    let extra_samples = rest
        .iter()
        .map(|result| result.samples.latencies.len())
        .sum();
    samples.latencies.reserve_exact(extra_samples);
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
    }
    if let Some(mut workload) = backlog {
        for _ in 0..total_manager_credits {
            workload.next_response();
        }
    }

    for endpoint in &mut endpoints {
        endpoint.shutdown().expect("stop NSClient RPC");
    }
    for responder in responders {
        responder.join().expect("NSClient benchmark responder");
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

    if let Some(expected) = expected_requests {
        assert_eq!(samples.latencies.len(), expected);
    }
    let stats = samples
        .summarize(elapsed)
        .ok_or("no latency samples in the NSClient-to-Manager direction")?;
    let reverse = reverse
        .map(|samples| {
            samples
                .summarize(elapsed)
                .ok_or("no latency samples in the Manager-to-NSClient direction")
        })
        .transpose()?;
    let mode = args.mode.to_possible_value().expect("benchmark mode");
    println!(
        concat!(
            "clients={} depth={} requests_per_client={} warmup_per_client={} request_queues={} ",
            "registrations_per_queue={} ",
            "send_batch_frames={} receive_batch_frames={} completed={} elapsed_s={:.6} ",
            "rpc_per_s={:.2} p50_us={:.3} p99_us={:.3} p999_us={:.3} max_us={:.3} mode={} ",
            "direction=nsclient-to-manager drained={} blocked_requests_per_client={} ",
            "manager_in_flight={}",
        ),
        args.clients,
        args.depth,
        if args.mode == Mode::Bidirectional {
            0
        } else {
            args.requests
        },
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
        stats.drained,
        if args.mode == Mode::ReplyBypass {
            args.blocked_requests
        } else {
            0
        },
        manager_in_flight,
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
    let expected_requests = if args.mode == Mode::Bidirectional {
        assert!(args.duration_secs > 0, "--duration-secs must be positive");
        assert!(
            args.duration_secs < args.timeout_secs,
            "--duration-secs must be less than --timeout-secs"
        );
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
    fn empty_measurement_has_no_latency_summary() {
        assert!(Samples::default().summarize(1.0).is_none());
    }

    #[test]
    fn latency_summary_uses_nearest_ranks_including_drained_replies() {
        let samples = Samples {
            latencies: (1..=1_001).rev().map(Duration::from_micros).collect(),
            drained: 1,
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
