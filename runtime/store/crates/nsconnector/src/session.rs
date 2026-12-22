// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::{
    CompletionResult, ConnectError, GetDisposition, GetResult, ItemResult, LocalFailure,
    MemoryType, OperationHandle, Options,
    buffer::CallerMemory,
    copy::{CopyAction, CopyData, CopyWorker, Event, Job, Report},
    operation::{ActiveOperation, PendingCopy, item_result},
    result,
    transport::Transport,
};
use nixl_store_ipc::{
    completion::{
        ConnectorPoll, ConnectorWaiting, CopyDone, Outstanding, PublicationError, Ready, Taken,
        Token,
    },
    session::{ConnectorMessage, Received, Request, Requests, WireCopy, WireDevice},
};
use nixl_store_types::internal::{Assignment, RecordIndex};
use rustix::event::{PollFd, PollFlags};
use std::{
    collections::VecDeque,
    mem::ManuallyDrop,
    num::NonZeroUsize,
    os::fd::OwnedFd,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self},
    time::Duration,
};
const BUDGET: usize = 64;
struct Admission {
    incoming: VecDeque<crate::batch::Submission>,
    tickets: usize,
    next_batch: u64,
    closing: bool,
    stopped: bool,
}
#[cfg(test)]
mod test_hooks;
#[cfg(test)]
use test_hooks::{ProgressPause, TestHooks, UNWIND_AFTER_SUBMIT, before_wait_access};
#[cfg(not(test))]
#[derive(Default)]
struct TestHooks {}
#[cfg(not(test))]
impl TestHooks {
    fn worker(&self) -> crate::copy::WorkerHooks {
        crate::copy::WorkerHooks::default()
    }
    fn on_flush_blocked(&self) {}
    fn before_expiration(
        &self,
        _active: &[Option<ActiveOperation>],
        _queue: &mut VecDeque<crate::batch::Call>,
        _timeout: Duration,
    ) {
    }
    fn on_dispatch(&self, _active: &[Option<ActiveOperation>]) {}
    fn on_copy_queued(&self, _queued: bool, _assignment: Assignment) {}
}
#[cfg(not(test))]
fn before_wait_access() {}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CopyPair {
    CpuToCpu = 0,
    VramToCpu = 1,
    CpuToVram = 2,
}

impl CopyPair {
    /// Map a supported `(src_device, dst_device)` pair to its registry slot.
    fn from_devices(src_device: MemoryType, dst_device: MemoryType) -> Option<Self> {
        match (src_device, dst_device) {
            (MemoryType::CpuDram, MemoryType::CpuDram) => Some(Self::CpuToCpu),
            (MemoryType::Vram, MemoryType::CpuDram) => Some(Self::VramToCpu),
            (MemoryType::CpuDram, MemoryType::Vram) => Some(Self::CpuToVram),
            _ => None,
        }
    }
}

#[derive(Clone, Default)]
struct CopyRegistry {
    slots: [Option<Arc<crate::CopyFunction>>; 3],
}

impl CopyRegistry {
    /// Resolve the `AUTO` action for `(src_device, dst_device)`, or `None` if no copy is available.
    fn resolve(&self, src_device: MemoryType, dst_device: MemoryType) -> Option<CopyAction> {
        let pair = CopyPair::from_devices(src_device, dst_device)?;
        match &self.slots[pair as usize] {
            Some(function) => Some(CopyAction::Function(Arc::clone(function))),
            None if pair == CopyPair::CpuToCpu => Some(CopyAction::BuiltinCpu),
            None => None,
        }
    }

    /// Remove and return all registered overrides so callers drop them outside the lock.
    fn clear(&mut self) -> [Option<Arc<crate::CopyFunction>>; 3] {
        std::mem::take(&mut self.slots)
    }
}

#[derive(Clone, Copy)]
enum CopyRequestKind {
    Put,
    Upsert,
    Get,
}

#[derive(Clone, Copy)]
enum BatchRequest {
    Copy(CopyRequestKind),
    Metadata(Request),
}

impl From<crate::BatchKind> for BatchRequest {
    fn from(kind: crate::BatchKind) -> Self {
        match kind {
            crate::BatchKind::Put => Self::Copy(CopyRequestKind::Put),
            crate::BatchKind::Upsert => Self::Copy(CopyRequestKind::Upsert),
            crate::BatchKind::Get => Self::Copy(CopyRequestKind::Get),
            crate::BatchKind::SizeQuery => Self::Metadata(Request::SizeQuery),
            crate::BatchKind::Clear => Self::Metadata(Request::Clear),
        }
    }
}

impl CopyRequestKind {
    /// Return `(src_device, dst_device)` for a caller buffer on `device`.
    fn devices(self, device: MemoryType) -> (MemoryType, MemoryType) {
        match self {
            Self::Get => (MemoryType::CpuDram, device),
            Self::Put | Self::Upsert => (device, MemoryType::CpuDram),
        }
    }

    /// Build a wire `Request` from copy arguments.
    fn request(self, args: nixl_store_ipc::session::CopyArgs) -> Request {
        match self {
            Self::Put => Request::Put(args),
            Self::Upsert => Request::Upsert(args),
            Self::Get => Request::Get(args),
        }
    }
}

enum CopySnapshot {
    Auto(CopyRegistry),
    Callback(Arc<crate::CopyFunction>),
}

impl CopySnapshot {
    /// Resolve one item's copy action without retaining unrelated registry pairs.
    fn resolve(&self, src_device: MemoryType, dst_device: MemoryType) -> Option<CopyAction> {
        match self {
            Self::Callback(function) => Some(CopyAction::Function(Arc::clone(function))),
            Self::Auto(registry) => registry.resolve(src_device, dst_device),
        }
    }
}

struct Shared {
    identity: Arc<()>,
    options: Options,
    capacity: usize,
    functions: Mutex<CopyRegistry>,
    pid: u32,
    clients: AtomicUsize,
    admission: Mutex<Admission>,
    stopped: Condvar,
    wake: OwnedFd,
    hooks: TestHooks,
}
impl Shared {
    fn id(&self) -> usize {
        Arc::as_ptr(&self.identity) as usize
    }
    fn notify(&self) {
        // EAGAIN means a wake is already pending.
        let _ = rustix::io::write(&self.wake, &1_u64.to_ne_bytes());
    }
    fn close(&self) {
        self.admission
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .closing = true;
        self.notify();
    }
}
/// Clones share one attachment. New connections have independent threads.
pub struct Connector {
    shared: ManuallyDrop<Arc<Shared>>,
    progress_thread: thread::ThreadId,
}
impl Connector {
    pub fn connect(options: Options) -> Result<Self, ConnectError> {
        Self::connect_with(options, TestHooks::default())
    }
    fn connect_with(options: Options, hooks: TestHooks) -> Result<Self, ConnectError> {
        let transport = Transport::connect(&options)?;
        let wake = rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::NONBLOCK | rustix::event::EventfdFlags::CLOEXEC,
        )
        .map_err(std::io::Error::from)?;
        let shared = Arc::new(Shared {
            identity: Arc::new(()),
            options,
            capacity: transport.records.mapping().capacity() as usize,
            functions: Mutex::new(CopyRegistry::default()),
            pid: std::process::id(),
            clients: AtomicUsize::new(1),
            admission: Mutex::new(Admission {
                incoming: VecDeque::new(),
                tickets: 0,
                next_batch: 0,
                closing: false,
                stopped: false,
            }),
            stopped: Condvar::new(),
            wake,
            hooks,
        });
        let worker = CopyWorker::start(
            rustix::io::fcntl_dupfd_cloexec(&shared.wake, 0).map_err(std::io::Error::from)?,
            shared.id(),
            shared.hooks.worker(),
        )?;
        let owner = shared.clone();
        let progress = thread::Builder::new()
            .name("nsconnector-progress".into())
            .spawn(move || {
                let mut session = Session::new(owner.clone(), transport, worker);
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| session.run())).is_err()
                {
                    session.fail(LocalFailure::ProtocolFault);
                }
                session.cleanup();
                drop(session); // worker and all attachment resources end before drain returns
                owner
                    .admission
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .stopped = true;
                owner.stopped.notify_all();
            })?;
        Ok(Self {
            shared: ManuallyDrop::new(shared),
            progress_thread: progress.thread().id(),
        })
    }
    fn entry(&self) -> Result<(), LocalFailure> {
        if std::process::id() != self.shared.pid {
            Err(LocalFailure::PostFork)
        } else if crate::copy::in_session(self.shared.id()) {
            Err(LocalFailure::Reentry)
        } else {
            Ok(())
        }
    }
    /// Select the `AUTO` copy function for `(src_device, dst_device)` on later calls.
    /// `None` clears the override and restores default `AUTO` behavior for that pair.
    /// Returns [`LocalFailure::InvalidInput`] for unsupported pairs and [`LocalFailure::PostFork`]
    /// in a forked child. Replaced or rejected functions are dropped after releasing the lock.
    pub fn register_copy_fn(
        &self,
        src_device: MemoryType,
        dst_device: MemoryType,
        function: Option<Arc<crate::CopyFunction>>,
    ) -> Result<(), LocalFailure> {
        if std::process::id() != self.shared.pid {
            return Err(LocalFailure::PostFork);
        }
        let Some(pair) = CopyPair::from_devices(src_device, dst_device) else {
            return Err(LocalFailure::InvalidInput);
        };
        let old = {
            let mut current = self
                .shared
                .functions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut current.slots[pair as usize], function)
        };
        drop(old);
        Ok(())
    }
    /// Clear all registered `AUTO` copy overrides, restoring default `AUTO` behavior.
    /// Returns [`LocalFailure::PostFork`] in a forked child. Cleared functions are dropped
    /// after releasing the registry lock.
    pub fn clear_copy_fns(&self) -> Result<(), LocalFailure> {
        if std::process::id() != self.shared.pid {
            return Err(LocalFailure::PostFork);
        }
        let old = {
            let mut current = self
                .shared
                .functions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            current.clear()
        };
        drop(old);
        Ok(())
    }
    /// Submit a raw source buffer with an explicit copy mode.
    ///
    /// # Safety
    /// Same caller-memory rules as [`Connector::submit_put`]; the function must
    /// support worker execution and handle `device`.
    pub unsafe fn submit_put_with(
        &self,
        key: &[u8],
        source: *const u8,
        length: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
        mode: crate::CopyMode,
    ) -> OperationHandle<ItemResult> {
        self.submit_memory(
            key,
            CopyRequestKind::Put,
            source.cast_mut(),
            length,
            device,
            context,
            mode,
        )
    }
    /// Submit a raw atomic upsert request with an explicit copy mode.
    ///
    /// # Safety
    /// Same caller-memory rules as [`Connector::submit_upsert`].
    pub unsafe fn submit_upsert_with(
        &self,
        key: &[u8],
        source: *const u8,
        length: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
        mode: crate::CopyMode,
    ) -> OperationHandle<ItemResult> {
        self.submit_memory(
            key,
            CopyRequestKind::Upsert,
            source.cast_mut(),
            length,
            device,
            context,
            mode,
        )
    }
    /// Submit a raw destination buffer with an explicit copy mode.
    ///
    /// # Safety
    /// Same caller-memory rules as [`Connector::submit_get`]; the destination stays exclusive.
    pub unsafe fn submit_get_with(
        &self,
        key: &[u8],
        destination: *mut u8,
        capacity: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
        mode: crate::CopyMode,
    ) -> OperationHandle<ItemResult> {
        self.submit_memory(
            key,
            CopyRequestKind::Get,
            destination,
            capacity,
            device,
            context,
            mode,
        )
    }
    pub fn put_with(
        &self,
        key: &[u8],
        source: &[u8],
        mode: crate::CopyMode,
    ) -> Result<CompletionResult, LocalFailure> {
        let mode = self.check_blocking_copy(mode)?;
        // SAFETY: the wrapper and unwind guard retain the caller's borrow.
        let handle = unsafe {
            self.submit_put_with(
                key,
                source.as_ptr(),
                source.len(),
                MemoryType::CpuDram,
                Arc::new(()),
                mode,
            )
        };
        wait_access(handle).into_result()
    }
    pub fn upsert_with(
        &self,
        key: &[u8],
        source: &[u8],
        mode: crate::CopyMode,
    ) -> Result<CompletionResult, LocalFailure> {
        let mode = self.check_blocking_copy(mode)?;
        // SAFETY: same bounded borrow as put_with, without replay.
        let handle = unsafe {
            self.submit_upsert_with(
                key,
                source.as_ptr(),
                source.len(),
                MemoryType::CpuDram,
                Arc::new(()),
                mode,
            )
        };
        wait_access(handle).into_result()
    }
    pub fn get_with(&self, key: &[u8], destination: &mut [u8], mode: crate::CopyMode) -> GetResult {
        let mode = match self.check_blocking_copy(mode) {
            Ok(mode) => mode,
            Err(error) => {
                return GetResult {
                    outcome: Err(error),
                    disposition: GetDisposition::Unchanged,
                };
            }
        };
        // SAFETY: exclusive destination borrow lasts through actual readiness/unwind.
        let handle = unsafe {
            self.submit_get_with(
                key,
                destination.as_mut_ptr(),
                destination.len(),
                MemoryType::CpuDram,
                Arc::new(()),
                mode,
            )
        };
        let result = wait_access(handle);
        GetResult {
            outcome: result.into_result(),
            disposition: result
                .get_disposition()
                .unwrap_or(GetDisposition::Unchanged),
        }
    }
    pub fn submit_size_query(&self, key: &[u8]) -> OperationHandle<ItemResult> {
        self.submit(key, Request::SizeQuery, None)
    }
    pub fn size_query(&self, key: &[u8]) -> Result<CompletionResult, LocalFailure> {
        self.check_blocking_call()?;
        self.submit_size_query(key).wait()?.into_result()
    }
    pub fn clear(&self, key: &[u8]) -> OperationHandle<ItemResult> {
        self.submit(key, Request::Clear, None)
    }
    /// Submit a raw source buffer without taking ownership of its bytes.
    ///
    /// # Safety
    /// The source range must stay valid and immutable on `device` until this handle
    /// (or a clone) is ready, or shutdown proves drain. When `device == MemoryType::CpuDram`,
    /// the range must also be initialized so callbacks may safely form `&[u8]` via
    /// [`crate::CopySource::as_slice`]. Dropping a handle does not end that promise.
    /// The range must not alias a granted mapping. The retained context does not by
    /// itself extend a borrowed buffer's lifetime.
    pub unsafe fn submit_put(
        &self,
        key: &[u8],
        source: *const u8,
        length: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
    ) -> OperationHandle<ItemResult> {
        self.submit_memory(
            key,
            CopyRequestKind::Put,
            source.cast_mut(),
            length,
            device,
            context,
            crate::CopyMode::Auto,
        )
    }
    /// Submit one atomic upsert request.
    ///
    /// # Safety
    /// Same caller-memory rules as [`Connector::submit_put`].
    pub unsafe fn submit_upsert(
        &self,
        key: &[u8],
        source: *const u8,
        length: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
    ) -> OperationHandle<ItemResult> {
        self.submit_memory(
            key,
            CopyRequestKind::Upsert,
            source.cast_mut(),
            length,
            device,
            context,
            crate::CopyMode::Auto,
        )
    }
    /// Submit a raw destination buffer without taking ownership of its bytes.
    ///
    /// # Safety
    /// The destination range must stay valid and exclusive on `device` to this operation
    /// until true readiness or proven drain. When `device == MemoryType::CpuDram`,
    /// the range must also be initialized so callbacks may safely form `&mut [u8]`
    /// via [`crate::CopyDestination::as_mut_slice`]. It must not alias a granted
    /// mapping. Dropping the observer does not release this memory promise.
    pub unsafe fn submit_get(
        &self,
        key: &[u8],
        destination: *mut u8,
        capacity: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
    ) -> OperationHandle<ItemResult> {
        self.submit_memory(
            key,
            CopyRequestKind::Get,
            destination,
            capacity,
            device,
            context,
            crate::CopyMode::Auto,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn submit_memory(
        &self,
        key: &[u8],
        kind: CopyRequestKind,
        address: *mut u8,
        length: usize,
        device: MemoryType,
        context: Arc<dyn Send + Sync>,
        mode: crate::CopyMode,
    ) -> OperationHandle<ItemResult> {
        let wire_device = match self.entry().and_then(|()| {
            validate_copy_buffer(
                address,
                length,
                device,
                matches!(kind, CopyRequestKind::Get),
            )
        }) {
            Ok(wire_device) => wire_device,
            Err(error) => {
                self.discard_refused(error, context);
                self.discard_refused(error, mode);
                return local_result(
                    kind.request(copy_args(length, WireCopy::Auto, WireDevice::CpuDram)),
                    error,
                );
            }
        };
        let (src_device, dst_device) = kind.devices(device);
        let (action, wire_copy) = self.select_copy_single(mode, src_device, dst_device);
        let request = kind.request(copy_args(length, wire_copy, wire_device));
        let memory = CallerMemory::new(address, length, device, context, action)
            .expect("validated non-null caller address");
        self.submit(key, request, Some(memory))
    }
    pub fn put(&self, key: &[u8], source: &[u8]) -> Result<CompletionResult, LocalFailure> {
        self.put_with(key, source, crate::CopyMode::Auto)
    }
    pub fn upsert(&self, key: &[u8], source: &[u8]) -> Result<CompletionResult, LocalFailure> {
        self.upsert_with(key, source, crate::CopyMode::Auto)
    }
    pub fn get(&self, key: &[u8], destination: &mut [u8]) -> GetResult {
        self.get_with(key, destination, crate::CopyMode::Auto)
    }
    fn discard_refused<T>(&self, error: LocalFailure, value: T) {
        if error == LocalFailure::PostFork {
            // Preserve PID-first child handling without entering inherited TLS.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(value)));
        } else {
            crate::copy::discard(self.shared.id(), value);
        }
    }
    fn check_blocking_copy(&self, mode: crate::CopyMode) -> Result<crate::CopyMode, LocalFailure> {
        match self.check_blocking_call() {
            Ok(()) => Ok(mode),
            Err(error) => {
                self.discard_refused(error, mode);
                Err(error)
            }
        }
    }
    fn check_blocking_call(&self) -> Result<(), LocalFailure> {
        self.entry()?;
        if thread::current().id() == self.progress_thread {
            return Err(LocalFailure::Reentrant);
        }
        Ok(())
    }
    fn submit(
        &self,
        key: &[u8],
        request: Request,
        memory: Option<CallerMemory>,
    ) -> OperationHandle<ItemResult> {
        if let Err(error) = self.entry() {
            self.discard_refused(error, memory);
            return local_result(request, error);
        }
        let (handle, state) = result::pair(Some(self.shared.identity.clone()));
        let call = crate::batch::plan(
            &[key],
            vec![crate::batch::Input {
                request,
                memory,
                invalid: None,
            }],
            crate::batch::Reply::Single(state, request),
            &self.shared.options,
            self.shared.capacity,
            self.shared.id(),
        );
        self.enqueue(call);
        handle
    }

    /// Submit a bounded batch. Whole-call refusal is `Err`; item outcomes keep input order.
    /// # Safety
    /// Each buffer follows submit_put/upsert/get lifetime rules through whole-batch
    /// readiness or proven drain. GET destinations are exclusive and disjoint.
    /// Contexts do not extend borrowed storage; dropping the handle does not cancel.
    pub unsafe fn submit_many(
        &self,
        kind: crate::BatchKind,
        keys: &[&[u8]],
        buffers: Vec<crate::BatchBuffer>,
        mode: crate::CopyMode,
    ) -> OperationHandle<crate::BatchResult> {
        let batch_kind = BatchRequest::from(kind);
        let copying = matches!(batch_kind, BatchRequest::Copy(_));
        let refusal = self.entry().err().or_else(|| {
            (keys.len() > self.shared.options.maximum_batch_items
                || (copying && keys.len() != buffers.len())
                || (!copying && !buffers.is_empty()))
            .then_some(LocalFailure::InvalidInput)
        });
        if let Some(error) = refusal {
            for buffer in buffers {
                self.discard_refused(error, buffer);
            }
            self.discard_refused(error, mode);
            return result::ready(Err(error));
        }
        let (snapshot, wire) = if copying {
            self.snapshot_copy(mode)
        } else {
            crate::copy::discard(self.shared.id(), mode);
            (None, WireCopy::Auto)
        };
        let mut buffers = buffers.into_iter();
        let inputs = (0..keys.len())
            .map(|_| match batch_kind {
                BatchRequest::Copy(copy_kind) => {
                    let buffer = buffers.next().unwrap();
                    let length = buffer.length;
                    match validate_copy_buffer(
                        buffer.address,
                        length,
                        buffer.device,
                        matches!(copy_kind, CopyRequestKind::Get),
                    ) {
                        Ok(wire_device) => {
                            let (src_device, dst_device) = copy_kind.devices(buffer.device);
                            let action = snapshot
                                .as_ref()
                                .expect("copying batch took snapshot")
                                .resolve(src_device, dst_device);
                            let memory = CallerMemory::new(
                                buffer.address,
                                length,
                                buffer.device,
                                buffer.context,
                                action,
                            );
                            crate::batch::Input {
                                request: copy_kind.request(copy_args(length, wire, wire_device)),
                                memory,
                                invalid: None,
                            }
                        }
                        Err(error) => {
                            crate::copy::discard(self.shared.id(), buffer.context);
                            crate::batch::Input {
                                request: copy_kind.request(copy_args(
                                    length,
                                    wire,
                                    WireDevice::CpuDram,
                                )),
                                memory: None,
                                invalid: Some(error),
                            }
                        }
                    }
                }
                BatchRequest::Metadata(request) => crate::batch::Input {
                    request,
                    memory: None,
                    invalid: None,
                },
            })
            .collect();
        // Release the submission snapshot before enqueue: a fast copy may finish
        // and registry replacement may otherwise leave this as its last owner.
        crate::copy::discard(self.shared.id(), snapshot);
        let (handle, state) = result::pair(Some(self.shared.identity.clone()));
        let call = crate::batch::plan(
            keys,
            inputs,
            crate::batch::Reply::Many(state),
            &self.shared.options,
            self.shared.capacity,
            self.shared.id(),
        );
        self.enqueue(call);
        handle
    }
    /// Resolve the copy action and wire mode for one single-item operation.
    fn select_copy_single(
        &self,
        mode: crate::CopyMode,
        src_device: MemoryType,
        dst_device: MemoryType,
    ) -> (Option<CopyAction>, WireCopy) {
        match mode {
            crate::CopyMode::Callback(function) => {
                (Some(CopyAction::Function(function)), WireCopy::Callback)
            }
            crate::CopyMode::Auto => (
                self.shared
                    .functions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .resolve(src_device, dst_device),
                WireCopy::Auto,
            ),
        }
    }
    /// Snapshot the registry or per-call callback once for a whole logical batch.
    fn snapshot_copy(&self, mode: crate::CopyMode) -> (Option<CopySnapshot>, WireCopy) {
        match mode {
            crate::CopyMode::Auto => (
                Some(CopySnapshot::Auto(
                    self.shared
                        .functions
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone(),
                )),
                WireCopy::Auto,
            ),
            crate::CopyMode::Callback(function) => {
                (Some(CopySnapshot::Callback(function)), WireCopy::Callback)
            }
        }
    }
    pub fn clear_many(&self, keys: &[&[u8]]) -> OperationHandle<crate::BatchResult> {
        // SAFETY: no application memory is passed.
        unsafe {
            self.submit_many(
                crate::BatchKind::Clear,
                keys,
                Vec::new(),
                crate::CopyMode::Auto,
            )
        }
    }
    pub fn submit_size_query_many(&self, keys: &[&[u8]]) -> OperationHandle<crate::BatchResult> {
        // SAFETY: no application memory is passed.
        unsafe {
            self.submit_many(
                crate::BatchKind::SizeQuery,
                keys,
                Vec::new(),
                crate::CopyMode::Auto,
            )
        }
    }
    pub fn size_query_many(&self, keys: &[&[u8]]) -> crate::BatchResult {
        self.check_blocking_call()?;
        self.submit_size_query_many(keys).wait().unwrap_or_else(Err)
    }
    fn write_many(
        &self,
        kind: crate::BatchKind,
        keys: &[&[u8]],
        sources: &[&[u8]],
        mode: crate::CopyMode,
    ) -> crate::BatchResult {
        let mode = self.check_blocking_copy(mode)?;
        let buffers = sources
            .iter()
            .map(|source| crate::BatchBuffer {
                address: source.as_ptr().cast_mut(),
                length: source.len(),
                device: MemoryType::CpuDram,
                context: Arc::new(()),
            })
            .collect();
        // SAFETY: borrows stay live through normal readiness and unwind cleanup.
        let handle = unsafe { self.submit_many(kind, keys, buffers, mode) };
        wait_guarded(handle).unwrap_or_else(Err)
    }
    pub fn put_many(&self, keys: &[&[u8]], sources: &[&[u8]]) -> crate::BatchResult {
        self.put_many_with(keys, sources, crate::CopyMode::Auto)
    }
    pub fn put_many_with(
        &self,
        keys: &[&[u8]],
        sources: &[&[u8]],
        mode: crate::CopyMode,
    ) -> crate::BatchResult {
        self.write_many(crate::BatchKind::Put, keys, sources, mode)
    }
    pub fn upsert_many(&self, keys: &[&[u8]], sources: &[&[u8]]) -> crate::BatchResult {
        self.upsert_many_with(keys, sources, crate::CopyMode::Auto)
    }
    pub fn upsert_many_with(
        &self,
        keys: &[&[u8]],
        sources: &[&[u8]],
        mode: crate::CopyMode,
    ) -> crate::BatchResult {
        self.write_many(crate::BatchKind::Upsert, keys, sources, mode)
    }
    pub fn get_many(&self, keys: &[&[u8]], destinations: &mut [&mut [u8]]) -> crate::BatchResult {
        self.get_many_with(keys, destinations, crate::CopyMode::Auto)
    }
    pub fn get_many_with(
        &self,
        keys: &[&[u8]],
        destinations: &mut [&mut [u8]],
        mode: crate::CopyMode,
    ) -> crate::BatchResult {
        let mode = self.check_blocking_copy(mode)?;
        let buffers = destinations
            .iter_mut()
            .map(|destination| crate::BatchBuffer {
                address: destination.as_mut_ptr(),
                length: destination.len(),
                device: MemoryType::CpuDram,
                context: Arc::new(()),
            })
            .collect();
        // SAFETY: unique disjoint borrows stay held until the whole batch's access ends.
        let handle = unsafe { self.submit_many(crate::BatchKind::Get, keys, buffers, mode) };
        wait_guarded(handle).unwrap_or_else(Err)
    }
    fn enqueue(&self, mut call: crate::batch::Submission) {
        if call.slices.is_empty() {
            call.reply.publish(
                call.results
                    .into_iter()
                    .map(|r| r.expect("locally settled"))
                    .collect(),
            );
            return;
        }
        let refusal = {
            let mut admission = self
                .shared
                .admission
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if admission.closing {
                Some(LocalFailure::Closed)
            } else if admission.tickets
                == self.shared.options.active_calls + self.shared.options.queued_calls
            {
                Some(LocalFailure::Busy)
            } else if let Some(next) = admission.next_batch.checked_add(1) {
                admission.next_batch = next;
                call.id = next;
                admission.tickets += 1;
                admission.incoming.push_back(call);
                self.shared.notify();
                return;
            } else {
                admission.closing = true;
                Some(LocalFailure::Closed)
            }
        };
        for slice in &mut call.slices {
            for item in &mut slice.items {
                drop_memory(self.shared.id(), item.memory.take());
            }
        }
        call.reply.fail(refusal.unwrap());
    }
    /// Stop admission and wait for local attachment access and cleanup to end.
    ///
    /// Completion wakers run on the coordinator and must not wait for this
    /// attachment. Calling this method there returns [`LocalFailure::Reentrant`]
    /// without requesting closure.
    pub fn shutdown(&self) -> Result<(), LocalFailure> {
        self.check_blocking_call()?;
        self.shared.close();
        let mut admission = self
            .shared
            .admission
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while !admission.stopped {
            admission = self
                .shared
                .stopped
                .wait(admission)
                .unwrap_or_else(|e| e.into_inner());
        }
        Ok(())
    }
}
impl Clone for Connector {
    fn clone(&self) -> Self {
        // Only private atomics are used in a child; operations still reject its PID.
        self.shared.clients.fetch_add(1, Ordering::Relaxed);
        Self {
            shared: ManuallyDrop::new(Arc::clone(&self.shared)),
            progress_thread: self.progress_thread,
        }
    }
}
impl Drop for Connector {
    fn drop(&mut self) {
        if std::process::id() != self.shared.pid {
            return;
        }
        if self.shared.clients.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.close();
        }
        // SAFETY: this process drops its own Arc exactly once. Child drops leak it.
        unsafe {
            ManuallyDrop::drop(&mut self.shared);
        }
    }
}

/// Validate a raw copy buffer and convert its device for the wire.
fn validate_copy_buffer(
    address: *mut u8,
    length: usize,
    device: MemoryType,
    is_get: bool,
) -> Result<WireDevice, LocalFailure> {
    let wire_device = WireDevice::try_from(device).map_err(|_| LocalFailure::InvalidInput)?;
    if length > isize::MAX as usize || address.is_null() {
        return Err(LocalFailure::InvalidInput);
    }
    if length == 0 && !is_get {
        return Err(LocalFailure::InvalidValueSize);
    }
    Ok(wire_device)
}

fn copy_args(
    length: usize,
    copy: WireCopy,
    device: WireDevice,
) -> nixl_store_ipc::session::CopyArgs {
    nixl_store_ipc::session::CopyArgs {
        length: length as u64,
        copy,
        device,
    }
}
fn local_result(request: Request, error: LocalFailure) -> OperationHandle<ItemResult> {
    result::ready(item_result(
        request,
        ItemResult::Local(error),
        GetDisposition::Unchanged,
    ))
}
fn wait_access(handle: OperationHandle<ItemResult>) -> ItemResult {
    wait_guarded(handle).unwrap_or_else(ItemResult::Local)
}
fn wait_guarded<T: Clone>(handle: OperationHandle<T>) -> Result<T, LocalFailure> {
    struct OnUnwind<'a, T: Clone>(&'a OperationHandle<T>);
    impl<T: Clone> Drop for OnUnwind<'_, T> {
        fn drop(&mut self) {
            let _ = self.0.wait();
        }
    }
    let _guard = OnUnwind(&handle);
    before_wait_access();
    handle.wait()
}
struct Session {
    shared: Arc<Shared>,
    transport: Transport,
    worker: CopyWorker,
    free: Vec<RecordIndex>,
    waiting: Outstanding<ConnectorWaiting>,
    active: Vec<Option<ActiveOperation>>,
    queue: VecDeque<crate::batch::Call>,
    active_calls: usize,
    failure: Option<LocalFailure>,
    detaching: bool,
}
impl Session {
    fn new(shared: Arc<Shared>, transport: Transport, worker: CopyWorker) -> Self {
        let capacity = transport.records.mapping().capacity();
        Self {
            shared,
            transport,
            worker,
            free: (0..capacity).rev().map(RecordIndex::new).collect(),
            waiting: Outstanding::new(capacity),
            active: (0..capacity).map(|_| None).collect(),
            queue: VecDeque::new(),
            active_calls: 0,
            failure: None,
            detaching: false,
        }
    }
    fn run(&mut self) {
        loop {
            let _ = rustix::io::read(&self.shared.wake, &mut [0; 8]);
            let more_reports = self.receive_reports();
            if self.failure.is_some() {
                return;
            }
            let (closing, local_more) = {
                let mut admission = self
                    .shared
                    .admission
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for _ in 0..BUDGET {
                    let Some(call) = admission.incoming.pop_front() else {
                        break;
                    };
                    self.queue.push_back(crate::batch::Call::new(call));
                }
                (admission.closing, !admission.incoming.is_empty())
            };
            if closing {
                while let Some(call) = self.queue.pop_front() {
                    self.reject(call, LocalFailure::Closed);
                }
            }
            let mut ready = Vec::new();
            let more = match self.transport.records.take_ready(&mut ready, BUDGET) {
                Ok(Taken::More(_)) => true,
                Ok(Taken::Drained(_)) => false,
                Err(nixl_store_ipc::completion::CompletionError::Io(rustix::io::Errno::INTR)) => {
                    true
                }
                Err(_) => {
                    self.fail(LocalFailure::ProtocolFault);
                    return;
                }
            };
            for index in ready {
                if let Some(token) = self.waiting.take(index) {
                    self.poll(token);
                }
                if self.failure.is_some() {
                    return;
                }
            }
            self.shared.hooks.before_expiration(
                &self.active,
                &mut self.queue,
                self.shared.options.operation_timeout,
            );
            if let Some(error) = self.expiration(!more_reports) {
                self.fail(error);
                return;
            }
            self.expire_queued();
            if !closing {
                self.dispatch();
            }
            if self.failure.is_some() {
                return;
            }
            let mut messages = Vec::new();
            match self
                .transport
                .channel
                .read(&mut messages, NonZeroUsize::new(BUDGET).unwrap())
            {
                Ok(Received::Eof { .. }) | Err(_) => {
                    self.fail(LocalFailure::OutcomeUnknown);
                    return;
                }
                Ok(_) => {}
            }
            if self.flush().is_err() {
                self.fail(LocalFailure::OutcomeUnknown);
                return;
            }
            if closing
                && self.active.iter().all(Option::is_none)
                && self.queue.is_empty()
                && self
                    .shared
                    .admission
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .incoming
                    .is_empty()
            {
                if !self.detaching {
                    if self
                        .transport
                        .channel
                        .send(&ConnectorMessage::Detach)
                        .is_err()
                    {
                        self.fail(LocalFailure::OutcomeUnknown);
                        return;
                    }
                    self.detaching = true;
                }
                if self.flush().is_err() {
                    self.fail(LocalFailure::OutcomeUnknown);
                    return;
                }
                if !self.transport.channel.wants_write() {
                    return;
                }
            }
            if more_reports || more || local_more || self.can_dispatch() {
                continue;
            }
            let notification = self.transport.records.notification_fd();
            let mut fds = [
                PollFd::new(&self.shared.wake, PollFlags::IN),
                PollFd::new(
                    &self.transport.channel,
                    PollFlags::IN
                        | if self.transport.channel.wants_write() {
                            PollFlags::OUT
                        } else {
                            PollFlags::empty()
                        },
                ),
                PollFd::new(&notification, PollFlags::IN),
            ];
            let timeout = rustix::event::Timespec::try_from(self.next_timeout()).unwrap();
            if let Err(error) = rustix::event::poll(&mut fds, Some(&timeout))
                && error != rustix::io::Errno::INTR
            {
                self.fail(LocalFailure::OutcomeUnknown);
                return;
            }
        }
    }
    fn flush(
        &mut self,
    ) -> Result<nixl_store_ipc::session::Flushed, nixl_store_ipc::session::ChannelError> {
        let result = self.transport.channel.flush();
        if matches!(&result, Ok(nixl_store_ipc::session::Flushed::WouldBlock)) {
            self.shared.hooks.on_flush_blocked();
        }
        result
    }
    fn expire_queued(&mut self) {
        for _ in 0..self.queue.len() {
            let call = self.queue.pop_front().unwrap();
            if call.since.elapsed() >= self.shared.options.operation_timeout {
                self.reject(call, LocalFailure::Deadline);
            } else {
                self.queue.push_back(call);
            }
        }
    }
    fn expiration(&self, check_callback: bool) -> Option<LocalFailure> {
        if check_callback
            && self
                .active
                .iter()
                .flatten()
                .filter(|op| op.callback_start.is_some())
                .filter_map(|op| {
                    op.pending
                        .as_ref()?
                        .clock
                        .remaining(self.shared.options.callback_timeout)
                })
                .any(|remaining| remaining.is_zero())
        {
            return Some(LocalFailure::CallbackTimeout);
        }
        self.active
            .iter()
            .flatten()
            .map(|op| op.since)
            .any(|since| since.elapsed() >= self.shared.options.operation_timeout)
            .then_some(LocalFailure::Deadline)
    }
    fn next_timeout(&self) -> Duration {
        self.active
            .iter()
            .flatten()
            .map(|op| op.since)
            .chain(self.queue.iter().map(|call| call.since))
            .map(|since| {
                self.shared
                    .options
                    .operation_timeout
                    .saturating_sub(since.elapsed())
            })
            .chain(
                self.active
                    .iter()
                    .flatten()
                    .filter(|op| op.callback_start.is_some())
                    .filter_map(|op| {
                        op.pending
                            .as_ref()?
                            .clock
                            .remaining(self.shared.options.callback_timeout)
                    }),
            )
            .min()
            .unwrap_or(self.shared.options.operation_timeout)
    }
    fn can_dispatch(&self) -> bool {
        !self.transport.channel.wants_write()
            && self.queue.front().is_some_and(|call| {
                (call.active() || self.active_calls < self.shared.options.active_calls)
                    && call
                        .slices
                        .front()
                        .is_some_and(|slice| slice.items.len() <= self.free.len())
            })
    }
    fn dispatch(&mut self) {
        for _ in 0..BUDGET {
            if !self.can_dispatch() {
                break;
            }
            let mut call = self.queue.pop_front().unwrap();
            let slice = call.slices.pop_front().unwrap();
            let slice_index = slice.index;
            let mut items: VecDeque<_> = slice.items.into();
            let mut reserved = VecDeque::new();
            // The sole coordinator checks the complete credit set before taking any.
            while let Some(item) = items.pop_front() {
                let index = self.free.pop().unwrap();
                match self.transport.records.prepare(index, item.wire.kind()) {
                    Ok(token) => reserved.push_back((token, item)),
                    Err(_) => {
                        items.push_front(item);
                        for (token, item) in reserved {
                            let _ = self.transport.records.abandon(token);
                            items.push_back(item);
                        }
                        call.slices.push_front(crate::batch::Slice {
                            index: slice_index,
                            items: items.into(),
                        });
                        self.reject(call, LocalFailure::ProtocolFault);
                        self.fail(LocalFailure::ProtocolFault);
                        return;
                    }
                }
            }
            let mut requests = Vec::new();
            while let Some((prepared, mut item)) = reserved.pop_front() {
                let identity = prepared.assignment();
                let dispatched = self.transport.records.dispatch(prepared);
                let (assigned, cancel) = match dispatched {
                    Ok(value) => value,
                    Err(_) => {
                        let mut unsent = vec![item];
                        for (token, item) in reserved {
                            let _ = self.transport.records.abandon(token);
                            unsent.push(item);
                        }
                        call.slices.push_front(crate::batch::Slice {
                            index: slice_index,
                            items: unsent,
                        });
                        self.reject(call, LocalFailure::ProtocolFault);
                        self.fail(LocalFailure::ProtocolFault);
                        return;
                    }
                };
                if call.activate() {
                    self.active_calls += 1;
                }
                item.wire.operation = identity.operation;
                item.wire.record = identity.index;
                self.active[identity.index.get() as usize] = Some(ActiveOperation {
                    slot: call.slot(item.input, slice_index),
                    since: std::time::Instant::now(),
                    request: item.wire.request,
                    memory: item.memory,
                    cancel,
                    pending: None,
                    selected: None,
                    disposition: GetDisposition::Unchanged,
                    callback_start: None,
                });
                self.shared.hooks.on_dispatch(&self.active);
                requests.push(item.wire);
                self.park(assigned.into());
                if self.failure.is_some() {
                    let mut unsent = Vec::new();
                    for (token, item) in reserved {
                        let _ = self.transport.records.abandon(token);
                        unsent.push(item);
                    }
                    if !unsent.is_empty() {
                        call.slices.push_front(crate::batch::Slice {
                            index: slice_index,
                            items: unsent,
                        });
                    }
                    self.reject(call, LocalFailure::Closed);
                    return;
                }
            }
            let message = ConnectorMessage::Requests(Requests { items: requests });
            if !call.slices.is_empty() {
                self.queue.push_front(call);
            }
            let sent = self
                .transport
                .channel
                .send_with_limit(&message, self.shared.options.microbatch_encoded_bytes);
            // The planner sizes each slice with maximum-width identities.
            debug_assert!(
                !matches!(
                    sent,
                    Err(nixl_store_ipc::session::SendError::TooLarge { .. })
                ),
                "the planner cut a batch the channel refuses: {sent:?}"
            );
            if sent.is_err() || self.flush().is_err() {
                self.fail(LocalFailure::OutcomeUnknown);
                return;
            }
        }
    }
    fn park(&mut self, token: ConnectorWaiting) {
        if let Some(token) = self
            .waiting
            .park(token)
            .expect("one waiting token per index")
        {
            self.poll(token);
        }
    }
    fn poll(&mut self, token: ConnectorWaiting) {
        let index = token.assignment().index;
        match self.transport.records.poll(token) {
            Ok(ConnectorPoll::Waiting(token)) => self.park(token),
            Ok(ConnectorPoll::Completed(end)) => {
                let result = end.result();
                if self.transport.records.retire(end).is_err() {
                    self.fail(LocalFailure::ProtocolFault);
                } else {
                    self.finish(index, ItemResult::Peer(result));
                }
            }
            Ok(ConnectorPoll::Ready(ready)) => self.grant(ready),
            Err(_) => self.fail(LocalFailure::ProtocolFault),
        }
    }
    fn grant(&mut self, ready: Ready) {
        let index = ready.assignment().index;
        let i = index.get() as usize;
        let grant = match ready.grant() {
            Ok(grant) => grant,
            Err(_) => {
                self.reject_grant(ready, LocalFailure::ProtocolFault, true);
                return;
            }
        };
        let Some(mapping) = self
            .transport
            .regions
            .iter()
            .find(|region| region.info().region_id() == grant.reference.region_id())
            .cloned()
        else {
            self.reject_grant(ready, LocalFailure::ProtocolFault, true);
            return;
        };
        let operation = self.active[i].as_ref().unwrap();
        let capacity = operation
            .memory
            .as_ref()
            .expect("copy request retains caller memory")
            .capacity as u64;
        if matches!(operation.request, Request::Put(_) | Request::Upsert(_))
            && grant.reference.length() != capacity
        {
            self.reject_grant(ready, LocalFailure::InvalidGrant, false);
            return;
        }
        match self
            .transport
            .records
            .queue_copy(ready, mapping.info(), capacity)
        {
            Ok((token, work)) => {
                let operation = self.active[i].as_mut().unwrap();
                let memory = match operation.memory.take().unwrap().into_executable() {
                    Ok(memory) => memory,
                    Err(memory) => {
                        drop_memory(self.shared.id(), Some(memory));
                        let started = work.try_start().expect("no copy has been queued");
                        // SAFETY: no copy was started and caller memory was dropped.
                        let report =
                            unsafe { started.finish(Err(crate::CopyError::NoCopyFnRegistered)) };
                        let result = self.transport.records.finish_copy(token, report);
                        self.reported(index, result);
                        return;
                    }
                };
                let payload = Arc::new(Mutex::new(Some(CopyData {
                    memory,
                    mapping,
                    grant,
                    kind: operation.request.kind(),
                })));
                let assignment = token.assignment();
                let clock = Arc::new(crate::copy::CallbackClock::default());
                operation.pending = Some(PendingCopy {
                    token,
                    payload: payload.clone(),
                    clock: clock.clone(),
                });
                let queued = self.worker.push(Job {
                    assignment,
                    work,
                    payload,
                    clock,
                });
                self.shared.hooks.on_copy_queued(queued, assignment);
                if !queued {
                    self.fail(LocalFailure::WorkerFailed);
                }
            }
            Err(error) => {
                let small = matches!(
                    error.error,
                    nixl_store_ipc::completion::CompletionError::ApplicationBufferTooSmall { .. }
                );
                self.reject_grant(
                    error.input,
                    if small {
                        LocalFailure::BufferTooSmall
                    } else {
                        LocalFailure::ProtocolFault
                    },
                    !small,
                );
            }
        }
    }
    fn reject_grant(&mut self, ready: Ready, error: LocalFailure, fatal: bool) {
        let index = ready.assignment().index;
        let operation = self.active[index.get() as usize].as_mut().unwrap();
        operation.selected = Some(ItemResult::Local(error));
        drop_memory(self.shared.id(), operation.memory.take());
        let report = operation
            .cancel
            .as_ref()
            .unwrap()
            .exclude()
            .expect("no copy has been queued");
        let result = self.transport.records.finish_unstarted(ready, report);
        self.reported(index, result);
        if fatal {
            self.fail(error);
        }
    }
    fn receive_reports(&mut self) -> bool {
        for _ in 0..BUDGET {
            match self.worker.reports.try_recv() {
                Ok(Event::Finished(report)) => self.receive_report(report),
                Ok(Event::Started { assignment, at }) => {
                    if let Some(operation) = self
                        .active
                        .get_mut(assignment.index.get() as usize)
                        .and_then(Option::as_mut)
                        && operation
                            .pending
                            .as_ref()
                            .is_some_and(|pending| pending.token.assignment() == assignment)
                    {
                        operation.callback_start = Some(at);
                    } else {
                        self.fail(LocalFailure::ProtocolFault);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.fail(LocalFailure::WorkerFailed);
                    return false;
                }
            }
        }
        true
    }
    fn receive_report(&mut self, report: Report) {
        let index = report.assignment.index;
        let Some(operation) = self
            .active
            .get_mut(index.get() as usize)
            .and_then(Option::as_mut)
        else {
            self.fail(LocalFailure::ProtocolFault);
            return;
        };
        if !operation
            .pending
            .as_ref()
            .is_some_and(|pending| pending.token.assignment() == report.assignment)
        {
            self.fail(LocalFailure::ProtocolFault);
            return;
        }
        let exceeded = report
            .callback_elapsed
            .is_some_and(|elapsed| elapsed >= self.shared.options.callback_timeout);
        if exceeded && self.failure.is_none() {
            self.fail(LocalFailure::CallbackTimeout);
        }
        let operation = self.active[index.get() as usize]
            .as_mut()
            .expect("started report remains tracked");
        operation.callback_start = None;
        let pending = operation.pending.take().unwrap();
        if matches!(operation.request, Request::Get(_)) {
            operation.disposition = if report.outcome.is_ok() {
                GetDisposition::Copied(report.length)
            } else {
                GetDisposition::MayBeModified
            };
        }
        let result = self
            .transport
            .records
            .finish_copy(pending.token, report.report);
        self.reported(index, result);
    }
    fn reported<I>(
        &mut self,
        index: RecordIndex,
        result: Result<CopyDone, PublicationError<I, CopyDone>>,
    ) {
        let (done, failed_notification) = match result {
            Ok(done) => (done, false),
            Err(PublicationError::After { published, .. }) => (published, true),
            Err(PublicationError::Before(_)) => {
                self.fail(LocalFailure::ProtocolFault);
                self.finish_if_safe(index);
                return;
            }
        };
        if self.failure.is_some() {
            // Published once, never rolled back or repeated. Failed sessions are
            // not reused; readiness needs ended local access, not another terminal.
            drop(done);
            self.finish_if_safe(index);
        } else {
            self.park(done.into());
            if failed_notification {
                self.fail(LocalFailure::OutcomeUnknown);
            }
        }
    }
    fn finish(&mut self, index: RecordIndex, result: ItemResult) {
        if let Some(mut operation) = self.active[index.get() as usize].take() {
            assert!(
                operation.pending.is_none(),
                "readiness requires actual ended access"
            );
            if self.failure.is_none() {
                self.free.push(index);
            }

            let outcome = item_result(
                operation.request,
                operation.selected.unwrap_or(result),
                operation.disposition,
            );
            drop_memory(self.shared.id(), operation.memory.take());
            self.settled(operation.slot, outcome);
        }
    }
    fn finish_if_safe(&mut self, index: RecordIndex) {
        if let Some(operation) = &self.active[index.get() as usize]
            && operation.pending.is_none()
        {
            let result = operation.selected.unwrap_or(ItemResult::Local(
                self.failure.unwrap_or(LocalFailure::ProtocolFault),
            ));
            self.finish(index, result);
        }
    }
    fn settled(&mut self, slot: crate::batch::Slot, outcome: ItemResult) {
        if let Some(finished) = slot.complete(outcome) {
            if finished.was_active {
                self.active_calls -= 1;
            }
            self.shared
                .admission
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tickets -= 1;
            finished.reply.publish(finished.items);
        }
    }
    fn reject(&mut self, mut call: crate::batch::Call, error: LocalFailure) {
        while let Some(slice) = call.slices.pop_front() {
            for mut item in slice.items {
                drop_memory(self.shared.id(), item.memory.take());
                self.settled(
                    call.slot(item.input, slice.index),
                    item_result(
                        item.wire.request,
                        ItemResult::Local(error),
                        GetDisposition::Unchanged,
                    ),
                );
            }
        }
    }
    fn fail(&mut self, error: LocalFailure) {
        if self.failure.is_some() {
            return;
        }
        self.failure = Some(error);
        self.shared.close();
        let _ = rustix::net::shutdown(&self.transport.channel, rustix::net::Shutdown::Both);
        self.transport.records.begin_cleanup();
        let tokens: Vec<_> = self.waiting.drain().collect();
        for token in tokens {
            let index = token.assignment().index;
            match self.transport.records.poll(token) {
                Ok(ConnectorPoll::Completed(end)) => {
                    let result = end.result();
                    if self.transport.records.retire(end).is_ok() {
                        self.finish(index, ItemResult::Peer(result));
                    }
                }
                Ok(ConnectorPoll::Ready(ready)) => {
                    let operation = self.active[index.get() as usize].as_mut().unwrap();
                    operation.selected.get_or_insert(ItemResult::Local(error));
                    drop_memory(self.shared.id(), operation.memory.take());
                    if let Ok(report) = operation.cancel.as_ref().unwrap().exclude() {
                        let result = self.transport.records.finish_unstarted(ready, report);
                        self.reported(index, result);
                    }
                }
                _ => {}
            }
        }
        for i in 0..self.active.len() {
            let index = RecordIndex::new(i as u32);
            let Some(operation) = self.active[i].as_mut() else {
                continue;
            };
            operation.selected.get_or_insert(ItemResult::Local(error));
            if let Some(cancel) = &operation.cancel
                && let Ok(report) = cancel.exclude()
                && let Some(pending) = operation.pending.take()
            {
                let data = pending
                    .payload
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                // Context/mapping destruction happens outside the cell lock.
                let scope = crate::copy::enter(self.shared.id());
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(data)));
                drop(scope);
                let result = self.transport.records.finish_copy(pending.token, report);
                self.reported(index, result);
            }
            self.finish_if_safe(index);
        }
        self.queue.extend(
            self.shared
                .admission
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .incoming
                .drain(..)
                .map(crate::batch::Call::new),
        );
        while let Some(call) = self.queue.pop_front() {
            self.reject(call, LocalFailure::Closed);
        }
    }
    fn cleanup(&mut self) {
        while self
            .active
            .iter()
            .flatten()
            .any(|operation| operation.pending.is_some())
        {
            let _ = rustix::io::read(&self.shared.wake, &mut [0; 8]);
            let more = self.receive_reports();
            if !self
                .active
                .iter()
                .flatten()
                .any(|operation| operation.pending.is_some())
            {
                return;
            }
            if more {
                continue;
            }
            // A closed socket and untrusted bitmap cannot drive cleanup. Only
            // genuine worker reports can release a started application buffer.
            let mut fds = [PollFd::new(&self.shared.wake, PollFlags::IN)];
            let _ = rustix::event::poll(&mut fds, None);
        }
    }
}
fn drop_memory(owner: usize, memory: Option<CallerMemory>) {
    crate::copy::discard(owner, memory);
}

#[cfg(test)]
mod process_tests;
