// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::buffer::CallerMemory;
use nixl_store_ipc::{
    attach::MappedRegion,
    completion::{CopyReport, CopyWork},
};
use nixl_store_types::internal::{Assignment, BufferGrant, CompletionKind, CopyError};
use std::{
    cell::RefCell,
    os::fd::OwnedFd,
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::Instant,
};
/// A worker-safe copy function. Views cannot be retained after it returns.
/// Ok means all logical bytes were copied and every actual access ended.
pub type CopyFunction = dyn Fn(&[u8], &mut [u8]) -> Result<(), CopyError> + Send + Sync;
#[derive(Clone, Default)]
pub enum CopyMode {
    #[default]
    Auto,
    Callback(Arc<CopyFunction>),
}
thread_local! { static EXECUTING: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) }; }
pub(crate) fn in_session(owner: usize) -> bool {
    EXECUTING.with(|current| current.borrow().contains(&owner))
}
pub(crate) struct Entry {
    owner: usize,
    _thread: std::marker::PhantomData<*mut ()>,
}
pub(crate) fn enter(owner: usize) -> Entry {
    EXECUTING.with(|current| current.borrow_mut().push(owner));
    Entry {
        owner,
        _thread: std::marker::PhantomData,
    }
}
/// Release caller-owned values outside locks, with the same reentry and unwind
/// isolation used by worker cleanup. This does not contain aborts or double panics.
pub(crate) fn discard<T>(owner: usize, value: T) {
    let _scope = enter(owner);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(value)));
}
impl Drop for Entry {
    fn drop(&mut self) {
        EXECUTING.with(|current| {
            let owner = current.borrow_mut().pop();
            debug_assert_eq!(owner, Some(self.owner));
        });
    }
}
/// Only time bookkeeping holds this lock, never copy code or context destruction.
/// Ended access and timeout inspection use the same clock state, so a delayed
/// coordinator cannot expire a function whose Finished event is still queued.
#[derive(Default)]
pub(crate) struct CallbackClock(Mutex<Option<Instant>>);
impl CallbackClock {
    fn start(&self) -> Instant {
        let mut running = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let at = Instant::now();
        *running = Some(at);
        at
    }
    fn end(&self) -> Option<std::time::Duration> {
        let mut running = self.0.lock().unwrap_or_else(|e| e.into_inner());
        running.take().map(|at| at.elapsed())
    }
    pub fn remaining(&self, timeout: std::time::Duration) -> Option<std::time::Duration> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .map(|at| timeout.saturating_sub(at.elapsed()))
    }
}
pub(crate) struct CopyData {
    pub memory: CallerMemory,
    pub mapping: Arc<MappedRegion>,
    pub grant: BufferGrant,
    pub kind: CompletionKind,
}
/// Only the gate's start winner takes data. The exclusion winner removes it
/// outside locks before readiness. Empty tickets hold no caller data or context.
pub(crate) type Payload = Arc<Mutex<Option<CopyData>>>;
pub(crate) struct Job {
    pub assignment: Assignment,
    pub work: CopyWork,
    pub payload: Payload,
    pub clock: Arc<CallbackClock>,
}
pub(crate) struct Report {
    pub assignment: Assignment,
    pub report: CopyReport,
    pub outcome: Result<(), CopyError>,
    pub length: u64,
    pub callback_elapsed: Option<std::time::Duration>,
}
pub(crate) enum Event {
    Started { assignment: Assignment, at: Instant },
    Finished(Report),
}
#[cfg(test)]
mod test_hooks;
#[cfg(test)]
pub(crate) use test_hooks::{CopyBarrier, ExitControl, ExitPoint, WorkerHooks};
#[cfg(not(test))]
#[derive(Default)]
pub(crate) struct WorkerHooks {}
#[cfg(not(test))]
impl WorkerHooks {
    fn before_start(&self) -> bool {
        false
    }
    fn on_started(&mut self, _assignment: Assignment, _mapping: &Arc<MappedRegion>) {}
    fn after_start(&self) -> bool {
        false
    }
    fn on_report_written(&self) {}
}
pub(crate) struct CopyWorker {
    sender: Option<mpsc::Sender<Job>>,
    thread: Option<JoinHandle<()>>,
    pub reports: mpsc::Receiver<Event>,
}
struct Reporter {
    sender: Option<mpsc::Sender<Event>>,
    wake: OwnedFd,
}
impl Reporter {
    fn send(&self, event: Event) -> bool {
        let sent = self.sender.as_ref().unwrap().send(event).is_ok();
        let _ = rustix::io::write(&self.wake, &1_u64.to_ne_bytes());
        sent
    }
}
impl Drop for Reporter {
    fn drop(&mut self) {
        // Disconnection must be visible before the wake; otherwise it can be missed.
        self.sender.take();
        let _ = rustix::io::write(&self.wake, &1_u64.to_ne_bytes());
    }
}
impl CopyWorker {
    pub fn start(wake: OwnedFd, owner: usize, mut hooks: WorkerHooks) -> std::io::Result<Self> {
        let (sender, receiver) = mpsc::channel::<Job>();
        let (completed, reports) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("nsconnector-copy".into())
            .spawn(move || {
                let reporter = Reporter {
                    sender: Some(completed),
                    wake,
                };
                while let Ok(job) = receiver.recv() {
                    if hooks.before_start() {
                        break;
                    }
                    let Some(started) = job.work.try_start() else {
                        continue;
                    };
                    let data = job
                        .payload
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                        .expect("start winner owns data");
                    let length = data.grant.reference.length();
                    // Includes context/function destruction, so it cannot wait on this session.
                    let scope = enter(owner);
                    hooks.on_started(job.assignment, &data.mapping);
                    if hooks.after_start() {
                        let _ =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(data)));
                        drop(scope);
                        break;
                    }
                    let callback_start = data.memory.function.as_ref().map(|_| job.clock.start());
                    if let Some(at) = callback_start
                        && !reporter.send(Event::Started {
                            assignment: job.assignment,
                            at,
                        })
                    {
                        let _ =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(data)));
                        drop(scope);
                        break;
                    }
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        // SAFETY: validated range/direction/capacity and exact write
                        // length; this worker won the exclusive start gate.
                        unsafe { copy_bytes(&data) }
                    }))
                    .unwrap_or(Err(CopyError::CallbackFailed));
                    // Isolate a destructor panic separately from the function's panic.
                    let cleanup =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(data)))
                            .map_err(|_| CopyError::CallbackFailed);
                    let outcome = outcome.and(cleanup);
                    let callback_elapsed = job.clock.end();
                    drop(scope);
                    // SAFETY: scoped function access and worker-owned destruction ended.
                    let report = unsafe { started.finish(outcome) };
                    if !reporter.send(Event::Finished(Report {
                        assignment: job.assignment,
                        report,
                        outcome,
                        length,
                        callback_elapsed,
                    })) {
                        break;
                    }
                    hooks.on_report_written();
                }
            })?;
        Ok(Self {
            sender: Some(sender),
            thread: Some(thread),
            reports,
        })
    }
    pub fn push(&self, job: Job) -> bool {
        self.sender
            .as_ref()
            .is_some_and(|sender| sender.send(job).is_ok())
    }
}
impl Drop for CopyWorker {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
unsafe fn copy_bytes(data: &CopyData) -> Result<(), CopyError> {
    let reference = data.grant.reference;
    let length = usize::try_from(reference.length()).expect("validated mapped length");
    let offset = usize::try_from(reference.offset()).expect("validated mapped offset");
    // SAFETY: validated mapped and caller ranges, retained backing and caller
    // lifetime promise; source and destination are disjoint and access is exclusive.
    unsafe {
        let mapped = data.mapping.mapping().as_ptr().add(offset);
        let (source, destination) = match data.kind {
            CompletionKind::Put | CompletionKind::Upsert => (data.memory.address.as_ptr(), mapped),
            CompletionKind::Get => (mapped, data.memory.address.as_ptr()),
            _ => unreachable!("only copy operations receive jobs"),
        };
        if let Some(function) = &data.memory.function {
            function(
                std::slice::from_raw_parts(source, length),
                std::slice::from_raw_parts_mut(destination, length),
            )
        } else {
            std::ptr::copy_nonoverlapping(source, destination, length);
            Ok(())
        }
    }
}
