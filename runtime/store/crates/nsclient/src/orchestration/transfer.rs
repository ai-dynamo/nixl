// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The transfer engine: the one thread that owns the NIXL agent.
//!
//! Only this thread touches the transfer backend. Shards submit plans through
//! a non-blocking queue. The engine starts each transfer, polls the running
//! ones at the configured interval, and reports every result to the owning
//! operation through the router. A transfer still running after the transfer
//! deadline is abandoned and reported as lost.

use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nixl_store_types::internal::TransferError;
use tracing::{debug, error, warn};

use super::{
    Event, OperationRef, OrchestrationConfig, ResolvedPeer, Router, StartError, TransferPlan,
    TransferPort, TransferResult,
};

/// The transport the engine drives, which only the engine thread calls.
///
/// The NIXL-backed implementation loads the plan's remote metadata into the
/// agent before the first transfer to a segment, and keeps it loaded.
pub trait TransferBackend {
    /// A transfer that was started and not yet reported.
    type Request;

    /// Starts a read or write.
    ///
    /// `PeerFenced` is reserved for rejection before posting, when this
    /// transfer cannot access either buffer. Other errors may be uncertain.
    fn submit(&mut self, plan: &TransferPlan) -> Result<Self::Request, TransferError>;

    /// Checks on a running transfer. Returns `None` while it is still running.
    fn poll(&mut self, request: &mut Self::Request) -> Option<TransferResult>;

    /// Gives up on a transfer that passed its deadline.
    ///
    /// The transfer may still touch its buffers.
    fn abandon(&mut self, request: Self::Request);

    /// Stops the backend from starting more transfers to the peer's endpoint.
    ///
    /// Returns success once the endpoint is unusable for new transfers. A write
    /// that was already posted may still land, so a caller that cannot tell
    /// whether its write landed must not assume its buffers are safe to reuse.
    fn fence(&mut self, peer: &ResolvedPeer) -> Result<(), TransferError>;
}

/// The most commands the engine handles before it polls the running transfers,
/// so a stream of commands cannot delay their results or deadlines.
const MAX_COMMANDS_PER_ROUND: usize = 64;

/// A message to the engine thread.
enum Command {
    Submit {
        operation: OperationRef,
        plan: TransferPlan,
    },
    Fence {
        operation: OperationRef,
        peer: ResolvedPeer,
    },
    Shutdown,
}

/// A transfer the engine is waiting for.
struct InFlight<R> {
    operation: OperationRef,
    request: R,
    deadline: Instant,
}

/// The handle to the engine thread.
///
/// Dropping the handle stops the thread. Transfers still running are dropped
/// without a result, so stop the engine only after no operation is active.
#[derive(Debug)]
pub struct TransferEngine {
    commands: mpsc::Sender<Command>,
    router: Arc<Router>,
    thread: Option<JoinHandle<()>>,
}

impl TransferEngine {
    /// Starts the engine thread.
    ///
    /// `backend` builds the transfer backend on the engine thread, so the
    /// backend itself need not be `Send`. Waits until it is built. Results go
    /// to the operations through `router`. Returns an error if the thread
    /// cannot be created or `backend` fails.
    pub fn start<B, F>(
        backend: F,
        router: Arc<Router>,
        config: &OrchestrationConfig,
    ) -> Result<Self, StartError>
    where
        B: TransferBackend,
        F: FnOnce() -> Result<B, TransferError> + Send + 'static,
    {
        let (commands, inbox) = mpsc::channel();
        let (built, ready) = mpsc::sync_channel(1);
        let results = Arc::clone(&router);
        let deadline = config.transfer_deadline;
        let interval = config.transfer_poll_interval;
        let spin = config.transfer_spin;
        let thread = std::thread::Builder::new()
            .name("nsclient-nixl-owner".into())
            .spawn(move || match backend() {
                Ok(backend) => {
                    let _ = built.send(Ok(()));
                    debug!("transfer engine started");
                    run(backend, &inbox, &results, deadline, interval, spin);
                    debug!("transfer engine stopped");
                }
                Err(error) => {
                    let _ = built.send(Err(error));
                }
            })?;
        let built = ready.recv();
        if let Ok(Ok(())) = built {
            return Ok(Self {
                commands,
                router,
                thread: Some(thread),
            });
        }
        // Without a backend the thread has ended, after sending its error or
        // in a panic that closed the channel. The panic goes on in the caller.
        if let Err(panic) = thread.join() {
            std::panic::resume_unwind(panic);
        }
        match built {
            Ok(Err(error)) => Err(StartError::Backend(error)),
            _ => unreachable!("only a panic ends the thread without a result"),
        }
    }
}

impl TransferPort for TransferEngine {
    /// Hands `plan` to the engine, which reports its result to `operation`.
    ///
    /// Never blocks. If the engine has stopped, the operation gets a failed
    /// transfer at once.
    fn submit(&self, operation: OperationRef, plan: TransferPlan) {
        if self
            .commands
            .send(Command::Submit { operation, plan })
            .is_err()
        {
            warn!(
                ipc_session = operation.session_id().get(),
                operation = operation.operation_id().get(),
                "transfer engine stopped; failing the transfer"
            );
            let event = Event::TransferResult(Err(TransferError::BackendFailure));
            let _ = self.router.send(operation, event);
        }
    }

    /// Hands a fence of `peer` to the engine, which reports its result to
    /// `operation`.
    ///
    /// Never blocks. If the engine has stopped, the operation gets a failed
    /// fence at once.
    fn fence(&self, operation: OperationRef, peer: ResolvedPeer) {
        if self
            .commands
            .send(Command::Fence { operation, peer })
            .is_err()
        {
            warn!(
                ipc_session = operation.session_id().get(),
                operation = operation.operation_id().get(),
                "transfer engine stopped; failing the fence"
            );
            let event = Event::FenceResult(Err(TransferError::BackendFailure));
            let _ = self.router.send(operation, event);
        }
    }
}

impl Drop for TransferEngine {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Shutdown);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            error!("transfer engine thread panicked");
        }
    }
}

/// The engine thread's loop.
fn run<B: TransferBackend>(
    mut backend: B,
    inbox: &mpsc::Receiver<Command>,
    router: &Router,
    transfer_deadline: Duration,
    poll_interval: Duration,
    spin: Duration,
) {
    let mut in_flight: Vec<InFlight<B::Request>> = Vec::new();
    let mut spin_until = Instant::now();
    loop {
        let first = if in_flight.is_empty() {
            // With nothing running there is nothing to poll, so wait for work.
            match inbox.recv() {
                Ok(command) => Some(command),
                Err(_) => return,
            }
        } else if Instant::now() < spin_until {
            // Poll without sleeping for a while: a blocking wait adds its
            // wake-up delay to every transfer.
            match inbox.try_recv() {
                Ok(command) => Some(command),
                Err(TryRecvError::Empty) => {
                    std::hint::spin_loop();
                    None
                }
                Err(TryRecvError::Disconnected) => return,
            }
        } else {
            match inbox.recv_timeout(poll_interval) {
                Ok(command) => Some(command),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        };
        let mut progressed = false;
        // Commands over the limit wait for the next round, which starts at once.
        for command in first
            .into_iter()
            .chain(std::iter::from_fn(|| inbox.try_recv().ok()))
            .take(MAX_COMMANDS_PER_ROUND)
        {
            progressed = true;
            match command {
                Command::Shutdown => return,
                Command::Submit { operation, plan } => {
                    start_transfer(
                        &mut backend,
                        &mut in_flight,
                        router,
                        transfer_deadline,
                        operation,
                        plan,
                    );
                }
                Command::Fence { operation, peer } => {
                    let result = backend.fence(&peer);
                    report(router, operation, Event::FenceResult(result));
                }
            }
        }
        let running = in_flight.len();
        poll_running(&mut backend, &mut in_flight, router);
        progressed |= in_flight.len() < running;
        if progressed {
            spin_until = Instant::now() + spin;
        }
    }
}

/// Starts one submitted plan, or reports its immediate result.
fn start_transfer<B: TransferBackend>(
    backend: &mut B,
    in_flight: &mut Vec<InFlight<B::Request>>,
    router: &Router,
    transfer_deadline: Duration,
    operation: OperationRef,
    plan: TransferPlan,
) {
    match backend.submit(&plan) {
        Ok(request) => in_flight.push(InFlight {
            operation,
            request,
            deadline: Instant::now() + transfer_deadline,
        }),
        Err(error) => report(router, operation, Event::TransferResult(Err(error))),
    }
}

/// Polls every running transfer and reports the ones that ended or timed out.
fn poll_running<B: TransferBackend>(
    backend: &mut B,
    in_flight: &mut Vec<InFlight<B::Request>>,
    router: &Router,
) {
    let now = Instant::now();
    let mut index = 0;
    while index < in_flight.len() {
        let polled = backend.poll(&mut in_flight[index].request);
        if polled.is_none() && now < in_flight[index].deadline {
            index += 1;
            continue;
        }
        let transfer = in_flight.swap_remove(index);
        let result = match polled {
            Some(result) => result,
            None => {
                backend.abandon(transfer.request);
                Err(TransferError::CompletionLost)
            }
        };
        report(router, transfer.operation, Event::TransferResult(result));
    }
}

/// Sends a result to its operation.
fn report(router: &Router, operation: OperationRef, event: Event) {
    // The operation may have retired, for example after a session teardown.
    let _ = router.send(operation, event);
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::num::NonZeroUsize;
    use std::sync::Mutex;

    use tokio::sync::mpsc::UnboundedReceiver;

    use super::*;
    use crate::orchestration::test_support::{
        Services, operation, remote_slot, resolved_peer, start_put,
    };
    use crate::orchestration::{RemoteTransfer, ShardMessage};
    use nixl_store_types::internal::{IpcBufferRef, PoolEpoch, RegionId};

    /// How one scripted transfer behaves.
    #[derive(Clone, Copy, Debug)]
    enum Behavior {
        /// Finishes after this many polls.
        DoneAfter(u32),
        /// Fails after this many polls.
        FailAfter(u32, TransferError),
        /// Cannot be started.
        RefusedToStart(TransferError),
        /// Never finishes.
        Never,
    }

    #[derive(Debug, Default)]
    struct Log {
        abandoned: usize,
        fenced: usize,
        polls: usize,
    }

    struct FakeBackend {
        script: VecDeque<Behavior>,
        log: Arc<Mutex<Log>>,
    }

    impl TransferBackend for FakeBackend {
        type Request = (Behavior, u32);

        fn submit(&mut self, _plan: &TransferPlan) -> Result<Self::Request, TransferError> {
            match self.script.pop_front().expect("a scripted behavior") {
                Behavior::RefusedToStart(error) => Err(error),
                behavior => Ok((behavior, 0)),
            }
        }

        fn poll(&mut self, request: &mut Self::Request) -> Option<TransferResult> {
            request.1 += 1;
            self.log.lock().unwrap().polls += 1;
            match request.0 {
                Behavior::DoneAfter(polls) if request.1 >= polls => Some(Ok(())),
                Behavior::FailAfter(polls, error) if request.1 >= polls => Some(Err(error)),
                _ => None,
            }
        }

        fn abandon(&mut self, _request: Self::Request) {
            self.log.lock().unwrap().abandoned += 1;
        }

        fn fence(&mut self, _peer: &ResolvedPeer) -> Result<(), TransferError> {
            self.log.lock().unwrap().fenced += 1;
            Ok(())
        }
    }

    struct Fixture {
        engine: TransferEngine,
        router: Arc<Router>,
        mailbox: UnboundedReceiver<ShardMessage>,
        log: Arc<Mutex<Log>>,
        services: Services,
    }

    impl Fixture {
        fn new(script: Vec<Behavior>, transfer_deadline: Duration) -> Self {
            Self::with_config(
                script,
                OrchestrationConfig {
                    transfer_deadline,
                    staging_wait_deadline: transfer_deadline,
                    transfer_poll_interval: Duration::from_millis(1),
                    ..OrchestrationConfig::default()
                },
            )
        }

        fn with_config(script: Vec<Behavior>, config: OrchestrationConfig) -> Self {
            config.validate().unwrap();
            let (router, mut mailboxes) = Router::new(NonZeroUsize::MIN);
            let log = Arc::new(Mutex::new(Log::default()));
            let backend_log = Arc::clone(&log);
            let engine = TransferEngine::start(
                move || {
                    Ok(FakeBackend {
                        script: script.into(),
                        log: backend_log,
                    })
                },
                Arc::clone(&router),
                &config,
            )
            .unwrap();
            Self {
                engine,
                router,
                mailbox: mailboxes.remove(0),
                log,
                services: Services::new(1),
            }
        }

        /// Makes `id` a live operation, so its events can be routed.
        fn register(&self, id: u64) {
            start_put(
                &self.router,
                &self.services.admission,
                operation(id),
                b"k",
                crate::orchestration::test_support::test_reservation(
                    crate::orchestration::test_support::MANAGER_SESSION,
                ),
            )
            .unwrap();
        }

        /// Registers an operation and submits its read plan.
        fn submit_read(&self, id: u64) {
            self.register(id);
            self.engine.submit(operation(id), read_plan());
        }

        /// Waits for the next event the engine reports.
        fn next_event(&mut self) -> (OperationRef, Event) {
            let give_up = Instant::now() + Duration::from_secs(5);
            while Instant::now() < give_up {
                match self.mailbox.try_recv() {
                    Ok(ShardMessage::Event { operation, event }) => return (operation, event),
                    Ok(_) => {}
                    Err(_) => std::thread::sleep(Duration::from_millis(1)),
                }
            }
            panic!("the engine reported nothing");
        }

        /// Returns one operation's transfer result.
        fn transfer_result(&mut self, id: u64) -> TransferResult {
            let (reported, event) = self.next_event();
            assert_eq!(reported, operation(id));
            let Event::TransferResult(result) = event else {
                panic!("expected a transfer result, got {event:?}");
            };
            result
        }
    }

    fn read_plan() -> TransferPlan {
        let slot = remote_slot(10);
        TransferPlan::Read(RemoteTransfer {
            slot,
            staging: IpcBufferRef::new(RegionId::new(1), 0, 10, PoolEpoch::INITIAL),
            peer: resolved_peer(slot),
        })
    }

    #[test]
    fn a_running_transfer_is_polled_without_sleeping_while_the_engine_spins() {
        // The poll interval is far too long for the result to arrive by sleeping.
        let mut fixture = Fixture::with_config(
            vec![Behavior::DoneAfter(3)],
            OrchestrationConfig {
                transfer_poll_interval: Duration::from_secs(3600),
                transfer_spin: Duration::from_secs(1),
                ..OrchestrationConfig::default()
            },
        );
        fixture.submit_read(1);

        assert_eq!(fixture.transfer_result(1), Ok(()));
    }

    #[test]
    fn a_stuck_transfer_is_polled_at_the_poll_interval_after_the_spin_window() {
        let fixture = Fixture::with_config(
            vec![Behavior::Never],
            OrchestrationConfig {
                transfer_poll_interval: Duration::from_millis(5),
                transfer_spin: Duration::from_millis(5),
                ..OrchestrationConfig::default()
            },
        );
        fixture.submit_read(1);
        // Wait for the engine to start the transfer, let the spin window pass,
        // then count the polls of a further 100 ms.
        let give_up = Instant::now() + Duration::from_secs(5);
        while fixture.log.lock().unwrap().polls == 0 {
            assert!(Instant::now() < give_up, "the engine never polled");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        let start = Instant::now();
        let before = fixture.log.lock().unwrap().polls;
        std::thread::sleep(Duration::from_millis(100));
        let after = fixture.log.lock().unwrap().polls;

        // Sleeping between polls gives one poll per 5 ms; spinning would give
        // far more. The bound follows the measured time, as a loaded machine
        // may oversleep.
        let expected = start.elapsed().as_millis() as usize / 5;
        let polls = after - before;
        assert!(
            polls < expected * 4 + 10,
            "{polls} polls, expected {expected}"
        );
    }

    #[test]
    fn failures_and_refusals_are_reported() {
        let mut fixture = Fixture::new(
            vec![
                Behavior::FailAfter(1, TransferError::RemoteDisconnected),
                Behavior::RefusedToStart(TransferError::BackendFailure),
            ],
            Duration::from_secs(5),
        );
        fixture.submit_read(1);
        assert_eq!(
            fixture.transfer_result(1),
            Err(TransferError::RemoteDisconnected)
        );
        fixture.submit_read(2);
        assert_eq!(
            fixture.transfer_result(2),
            Err(TransferError::BackendFailure)
        );
    }

    #[test]
    fn a_transfer_past_its_deadline_is_abandoned_and_reported_lost() {
        let mut fixture = Fixture::new(vec![Behavior::Never], Duration::from_millis(20));
        fixture.submit_read(1);
        assert_eq!(
            fixture.transfer_result(1),
            Err(TransferError::CompletionLost)
        );
        assert_eq!(fixture.log.lock().unwrap().abandoned, 1);
    }

    #[test]
    fn running_transfers_finish_independently() {
        let mut fixture = Fixture::new(
            vec![Behavior::Never, Behavior::DoneAfter(2)],
            Duration::from_secs(5),
        );
        fixture.submit_read(1);
        fixture.submit_read(2);
        assert_eq!(fixture.transfer_result(2), Ok(()));
    }

    #[test]
    fn running_transfers_are_polled_between_bursts_of_commands() {
        let (router, mut mailboxes) = Router::new(NonZeroUsize::MIN);
        let services = Services::new(1);
        let (commands, inbox) = mpsc::channel();
        let burst = MAX_COMMANDS_PER_ROUND + 5;
        for id in 1..=burst as u64 {
            start_put(
                &router,
                &services.admission,
                operation(id),
                b"k",
                crate::orchestration::test_support::test_reservation(
                    crate::orchestration::test_support::MANAGER_SESSION,
                ),
            )
            .unwrap();
            commands
                .send(Command::Submit {
                    operation: operation(id),
                    plan: read_plan(),
                })
                .unwrap();
        }
        commands.send(Command::Shutdown).unwrap();
        let backend = FakeBackend {
            script: vec![Behavior::DoneAfter(1); burst].into(),
            log: Arc::default(),
        };

        run(
            backend,
            &inbox,
            &router,
            Duration::from_secs(5),
            Duration::from_millis(1),
            Duration::ZERO,
        );

        // The first round handled a full batch and polled it. The shutdown that
        // followed the extra commands ended the engine before another poll.
        let mut results = 0;
        while let Ok(message) = mailboxes[0].try_recv() {
            if matches!(
                message,
                ShardMessage::Event {
                    event: Event::TransferResult(_),
                    ..
                }
            ) {
                results += 1;
            }
        }
        assert_eq!(results, MAX_COMMANDS_PER_ROUND);
    }

    #[test]
    fn a_fence_cuts_off_the_peer_and_reports_done() {
        let mut fixture = Fixture::new(vec![], Duration::from_secs(5));
        fixture.register(1);
        fixture
            .engine
            .fence(operation(1), resolved_peer(remote_slot(10)));
        let (_, event) = fixture.next_event();
        assert!(matches!(event, Event::FenceResult(Ok(()))));
        assert_eq!(fixture.log.lock().unwrap().fenced, 1);

        let mut fixture = Fixture::new(vec![], Duration::from_secs(5));
        fixture.register(1);
        fixture.engine.commands.send(Command::Shutdown).unwrap();
        let thread = fixture.engine.thread.take().unwrap();
        thread.join().unwrap();

        fixture.engine.submit(operation(1), read_plan());
        assert_eq!(
            fixture.transfer_result(1),
            Err(TransferError::BackendFailure)
        );
        fixture
            .engine
            .fence(operation(1), resolved_peer(remote_slot(10)));
        let (_, event) = fixture.next_event();
        assert!(matches!(
            event,
            Event::FenceResult(Err(TransferError::BackendFailure))
        ));
    }

    #[test]
    fn a_backend_that_cannot_be_built_does_not_start() {
        let (router, _mailboxes) = Router::new(NonZeroUsize::MIN);
        let result = TransferEngine::start(
            || Err::<FakeBackend, _>(TransferError::BackendFailure),
            router,
            &OrchestrationConfig::default(),
        );
        assert!(matches!(
            result.err().unwrap(),
            StartError::Backend(TransferError::BackendFailure)
        ));
    }

    #[test]
    #[should_panic(expected = "the backend builder panicked")]
    fn a_backend_builder_panic_reaches_the_caller() {
        let (router, _mailboxes) = Router::new(NonZeroUsize::MIN);
        let _ = TransferEngine::start(
            || -> Result<FakeBackend, TransferError> { panic!("the backend builder panicked") },
            router,
            &OrchestrationConfig::default(),
        );
    }
}
