// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::buffer::CallerMemory;
use nixl_store_ipc::{
    attach::MappedRegion,
    completion::{CopyReport, CopyWork},
};
use nixl_store_types::{
    api::MemoryType,
    internal::{Assignment, BufferGrant, CompletionKind, CopyError},
};
use std::{
    cell::RefCell,
    marker::PhantomData,
    os::fd::OwnedFd,
    ptr::NonNull,
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::Instant,
};

/// Lifetime-scoped descriptor for the source range of a copy operation.
///
/// The underlying memory stays valid and immutable only until the copy function
/// returns. Call [`CopySource::as_slice`] for safe host access when the source
/// resides in [`MemoryType::CpuDram`].
#[derive(Clone, Copy, Debug)]
pub struct CopySource<'a> {
    ptr: NonNull<u8>,
    len: usize,
    device: MemoryType,
    _lifetime: PhantomData<&'a [u8]>,
}

impl<'a> CopySource<'a> {
    /// Construct a source descriptor valid for lifetime `'a`.
    ///
    /// # Safety
    /// For `MemoryType::CpuDram`, `ptr` must point to `len` initialized bytes
    /// within a single allocated object valid for immutable reads for all of `'a`
    /// (so [`CopySource::as_slice`] may safely call `slice::from_raw_parts`).
    /// For other devices, `ptr` must identify `len` readable bytes on `device`
    /// for all of `'a`.
    pub(crate) unsafe fn new(ptr: NonNull<u8>, len: usize, device: MemoryType) -> Self {
        Self {
            ptr,
            len,
            device,
            _lifetime: PhantomData,
        }
    }

    /// Return the raw starting address of the source range.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Return the byte length of the source range.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return true if the source range has zero length.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the memory class where the source range resides.
    pub fn device(&self) -> MemoryType {
        self.device
    }

    /// Return a shared byte slice if this source resides in [`MemoryType::CpuDram`].
    ///
    /// Returns `None` for non-CPU memory such as [`MemoryType::Vram`].
    pub fn as_slice(&self) -> Option<&'a [u8]> {
        if self.device == MemoryType::CpuDram {
            // SAFETY: Only `copy` constructs `CopySource`, guaranteeing valid
            // immutable host memory for `'a` when `device == CpuDram`.
            Some(unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) })
        } else {
            None
        }
    }
}

/// Lifetime-scoped descriptor for the destination range of a copy operation.
///
/// The underlying memory stays valid and exclusive only until the copy function
/// returns. Call [`CopyDestination::as_mut_slice`] for safe host access when
/// the destination resides in [`MemoryType::CpuDram`].
#[derive(Debug)]
pub struct CopyDestination<'a> {
    ptr: NonNull<u8>,
    len: usize,
    device: MemoryType,
    _lifetime: PhantomData<&'a mut [u8]>,
}

impl<'a> CopyDestination<'a> {
    /// Construct a destination descriptor valid for lifetime `'a`.
    ///
    /// # Safety
    /// For `MemoryType::CpuDram`, `ptr` must point to `len` initialized bytes
    /// within a single allocated object valid for exclusive reads and writes for
    /// all of `'a` (so [`CopyDestination::as_mut_slice`] may safely call
    /// `slice::from_raw_parts_mut`). For other devices, `ptr` must identify `len`
    /// writable, exclusive bytes on `device` for all of `'a`.
    pub(crate) unsafe fn new(ptr: NonNull<u8>, len: usize, device: MemoryType) -> Self {
        Self {
            ptr,
            len,
            device,
            _lifetime: PhantomData,
        }
    }

    /// Return the raw starting address of the destination range.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Return the byte length of the destination range.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return true if the destination range has zero length.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the memory class where the destination range resides.
    pub fn device(&self) -> MemoryType {
        self.device
    }

    /// Return a mutable byte slice if this destination resides in [`MemoryType::CpuDram`].
    ///
    /// Returns `None` for non-CPU memory such as [`MemoryType::Vram`]. The returned
    /// borrow is tied to `&mut self` to prevent aliasing mutable slices.
    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        if self.device == MemoryType::CpuDram {
            // SAFETY: Only `copy` constructs `CopyDestination`, guaranteeing valid
            // exclusive host memory for `'a` when `device == CpuDram`. Tying the
            // slice lifetime to `&mut self` prevents creating aliased slices.
            Some(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) })
        } else {
            None
        }
    }
}

/// A worker-safe copy function. Descriptors cannot be retained after it exits.
/// All host or device work accessing either range must finish before returning
/// `Ok`, returning `Err`, or unwinding. `Ok(())` means all logical bytes were copied.
pub type CopyFunction =
    dyn for<'a> Fn(CopySource<'a>, CopyDestination<'a>) -> Result<(), CopyError> + Send + Sync;

#[derive(Clone, Default)]
pub enum CopyMode {
    #[default]
    Auto,
    Callback(Arc<CopyFunction>),
}

/// Executable copy implementation chosen for one operation at submission time.
pub(crate) enum CopyAction {
    BuiltinCpu,
    Function(Arc<CopyFunction>),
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
    pub memory: CallerMemory<CopyAction>,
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
                    let callback_start = matches!(data.memory.action, CopyAction::Function(_))
                        .then(|| job.clock.start());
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
/// Execute one copy job on the copy worker thread.
unsafe fn copy_bytes(data: &CopyData) -> Result<(), CopyError> {
    let reference = data.grant.reference;
    let length = usize::try_from(reference.length()).expect("validated mapped length");
    let offset = usize::try_from(reference.offset()).expect("validated mapped offset");
    // SAFETY: validated mapped and caller ranges, retained backing and caller
    // lifetime promise; source and destination are disjoint and access is exclusive.
    let mapped = NonNull::new(unsafe { data.mapping.mapping().as_ptr().add(offset) })
        .expect("mapped region pointer is non-null");
    let (src_ptr, src_device, dst_ptr, dst_device) = match data.kind {
        CompletionKind::Put | CompletionKind::Upsert => (
            data.memory.address,
            data.memory.device,
            mapped,
            MemoryType::CpuDram,
        ),
        CompletionKind::Get => (
            mapped,
            MemoryType::CpuDram,
            data.memory.address,
            data.memory.device,
        ),
        _ => unreachable!("only copy operations receive jobs"),
    };
    match &data.memory.action {
        CopyAction::BuiltinCpu => {
            debug_assert_eq!(
                (src_device, dst_device),
                (MemoryType::CpuDram, MemoryType::CpuDram)
            );
            // SAFETY: Both ranges are validated disjoint CpuDram ranges of `length` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr.as_ptr(), dst_ptr.as_ptr(), length);
            }
            Ok(())
        }
        CopyAction::Function(function) => {
            // SAFETY: `src_ptr` is either the caller's validated immutable source range
            // (initialized when CpuDram per submit_put/submit_upsert/submit_many) or the
            // granted shared-memory mapping (initialized host memory), valid for this call.
            let source = unsafe { CopySource::new(src_ptr, length, src_device) };
            // SAFETY: `dst_ptr` is either the caller's validated exclusive destination
            // range (initialized when CpuDram per submit_get/submit_many) or the granted
            // shared-memory mapping (initialized host memory), valid for this call.
            let destination = unsafe { CopyDestination::new(dst_ptr, length, dst_device) };
            function(source, destination)
        }
    }
}
