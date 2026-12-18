// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Staging memory pool.
//!
//! One anonymous mapping of `slots * slot_bytes`, 2 MiB aligned and `MADV_HUGEPAGE`-advised
//! (O_DIRECT reads into huge pages pin 512x fewer pages), optionally split into per-NUMA-node
//! slabs that are `mbind`ed to their node. Slots are leased through `StagingPool::acquire`
//! (FIFO waiters with an optional deadline) as RAII `Slot`s.
//!
//! Single-threaded: the pool and its slots live on the agent thread (`Rc`/`RefCell`).
//!
//! * A slot quarantined because a peer may still write into it (an undelivered remote request)
//!   stays out of use for a hold (`quarantine_hold`: the time UCX needs to complete or fail a posted
//!   transfer plus a margin, `NIXL_SSD_POOLING_STAGING_QUARANTINE_SECS` overrides it), then returns to
//!   the pool: a peer that is gone cannot write any more. Without the release a node whose peers
//!   keep dying loses its slots one by one until it can no longer serve.
//! * `mbind` failures are best effort (a warning is logged, the pool still works).
//! * A future dropped while waiting leaves the queue cleanly (and returns an already-granted
//!   slot to the pool); a grant racing with the deadline wins over the timeout.
use crate::nixl_rt::Keepalive;
use crate::telemetry::{SsdPoolingMetrics, StagingUse, Timing};
use crate::types::DeviceId;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;
use std::time::Duration;
use thiserror::Error;
use tokio::sync::Notify;
use tokio::time::{timeout_at, Instant};

const BLOCK_BYTES: u64 = 4096;
const MAX_SLOTS: usize = 4096;
const HUGE_BYTES: usize = 2 << 20;
/// Linux `MPOL_BIND`.
const MPOL_BIND: libc::c_ulong = 2;

/// Staging pool errors.
#[derive(Debug, Error)]
pub enum StagingError {
    /// Invalid slot count/size or NUMA geometry.
    #[error("invalid staging geometry: {0}")]
    InvalidGeometry(&'static str),
    /// The mapping could not be created.
    #[error("staging mmap failed: {0}")]
    Map(std::io::Error),
    /// The deadline passed before a slot was granted.
    #[error("timed out waiting for a staging slot")]
    Timeout,
}

/// Round `length` up to a whole number of 4096-byte blocks (direct-I/O padding).
/// Saturates at `u64::MAX` for peer-supplied lengths too large to pad; no slot is that big,
/// so space checks reject them.
pub(crate) fn padded(length: u64) -> u64 {
    length.div_ceil(BLOCK_BYTES).saturating_mul(BLOCK_BYTES)
}

/// Margin on top of UCX's failure time before a quarantined slot returns to the pool.
const QUARANTINE_MARGIN: Duration = Duration::from_secs(5);

/// A UCX time value (`1s`, `250ms`, `1000000.00us`, bare seconds).
fn parse_ucx_time(text: &str) -> Option<Duration> {
    let text = text.trim();
    let (number, scale) = if let Some(n) = text.strip_suffix("us") {
        (n, 1e-6)
    } else if let Some(n) = text.strip_suffix("ms") {
        (n, 1e-3)
    } else if let Some(n) = text.strip_suffix('s') {
        (n, 1.0)
    } else if let Some(n) = text.strip_suffix('m') {
        (n, 60.0)
    } else {
        (text, 1.0)
    };
    let seconds = number.trim().parse::<f64>().ok()? * scale;
    (seconds.is_finite() && seconds >= 0.0).then(|| Duration::from_secs_f64(seconds))
}

/// How long UCX takes to complete or fail a transfer to a dead peer over RDMA: the retries of
/// the reliable connection, (`*_RETRY_COUNT` + 1) times `*_TIMEOUT` (UCX rounds the InfiniBand
/// timeout up, hence a tenth more). Zero over TCP; an unset `UCX_TLS` may use RDMA.
fn ucx_failure_time(env: &dyn Fn(&str) -> Option<String>) -> Duration {
    let tls = env("UCX_TLS").unwrap_or_default();
    let mut longest = Duration::ZERO;
    for (prefix, name) in [("RC_MLX5", "rc"), ("DC_MLX5", "dc")] {
        if !tls.is_empty() && !tls.contains(name) {
            continue;
        }
        let timeout = env(&format!("UCX_{prefix}_TIMEOUT"))
            .and_then(|v| parse_ucx_time(&v))
            .unwrap_or(Duration::from_secs(1));
        let retries = env(&format!("UCX_{prefix}_RETRY_COUNT"))
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(7);
        longest = longest.max(timeout.mul_f64((f64::from(retries) + 1.0) * 1.1));
    }
    longest
}

/// How long a quarantined staging slot stays out of use: the time a posted transfer of a peer
/// can still run (`ucx_failure_time`) plus a margin. `NIXL_SSD_POOLING_STAGING_QUARANTINE_SECS`
/// overrides it.
pub(crate) fn quarantine_hold() -> Duration {
    let env = |name: &str| std::env::var(name).ok();
    if let Some(d) =
        env("NIXL_SSD_POOLING_STAGING_QUARANTINE_SECS").and_then(|v| parse_ucx_time(&v))
    {
        return d;
    }
    ucx_failure_time(&env) + QUARANTINE_MARGIN
}

/// Index of `use_` in the per-use waiter counters (`[Serve, Receive]`).
fn use_index(use_: StagingUse) -> usize {
    use_ as usize
}

/// Per-NUMA-node slab layout of a slot: one slab per distinct node (sorted), each
/// `slot_bytes / nodes` long and a multiple of 2 MiB.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StagingNumaLayout {
    /// Sorted distinct NUMA nodes.
    pub(crate) nodes: Vec<i32>,
    /// Slab index per device.
    pub(crate) device_slabs: BTreeMap<DeviceId, usize>,
    /// Bytes of one slab (0 when disabled).
    pub(crate) slab_bytes: u64,
}

impl StagingNumaLayout {
    /// Build the layout; an empty `device_nodes` gives the non-NUMA layout.
    pub(crate) fn new(
        slot_bytes: u64,
        device_nodes: &BTreeMap<DeviceId, i32>,
    ) -> Result<Self, StagingError> {
        let mut unique = BTreeSet::new();
        for &node in device_nodes.values() {
            if node < 0 {
                return Err(StagingError::InvalidGeometry(
                    "staging NUMA node must be nonnegative",
                ));
            }
            unique.insert(node);
        }
        if unique.is_empty() {
            return Ok(Self::default());
        }
        let nodes: Vec<i32> = unique.into_iter().collect();
        let n = nodes.len() as u64;
        if slot_bytes == 0 || !slot_bytes.is_multiple_of(n) {
            return Err(StagingError::InvalidGeometry(
                "staging slot must divide evenly into NUMA slabs",
            ));
        }
        let slab_bytes = slot_bytes / n;
        if !slab_bytes.is_multiple_of(HUGE_BYTES as u64) {
            return Err(StagingError::InvalidGeometry(
                "staging NUMA slabs must be multiples of 2 MiB",
            ));
        }
        let device_slabs = device_nodes
            .iter()
            .map(|(&d, &node)| (d, nodes.binary_search(&node).unwrap_or(0)))
            .collect();
        Ok(Self {
            nodes,
            device_slabs,
            slab_bytes,
        })
    }

    /// Whether NUMA slabs are in use.
    pub(crate) fn enabled(&self) -> bool {
        !self.nodes.is_empty()
    }

    /// The `mbind` node mask (array of `c_ulong` bits) of `slab`; `None` if out of range.
    pub(crate) fn node_mask(&self, slab: usize) -> Option<Vec<libc::c_ulong>> {
        const BITS: usize = std::mem::size_of::<libc::c_ulong>() * 8;
        let node = *self.nodes.get(slab)? as usize;
        let mut mask = vec![0; node / BITS + 1];
        mask[node / BITS] = 1 << (node % BITS);
        Some(mask)
    }
}

struct Waiter {
    use_: StagingUse,
    granted: Cell<Option<usize>>,
    notify: Notify,
}

/// Free / quarantined slot counts readable from any thread (for `stats()` while the agent
/// thread is busy). Updated on every change of the pool.
#[derive(Debug, Default)]
pub(crate) struct StagingGauges {
    /// Slots that can be acquired now.
    pub(crate) free: std::sync::atomic::AtomicU64,
    /// Slots quarantined: out of use until their hold ends (see `quarantine_hold`). Refreshed
    /// when the pool is used, so an idle pool may show a slot a little longer.
    pub(crate) quarantined: std::sync::atomic::AtomicU64,
    /// Slots leased for [`StagingUse::Receive`].
    pub(crate) receiving: std::sync::atomic::AtomicU64,
    /// Waiters queued per use (`[Serve, Receive]`).
    pub(crate) waiting: [std::sync::atomic::AtomicU64; 2],
}

struct State {
    gauges: Option<std::sync::Arc<StagingGauges>>,
    metrics: SsdPoolingMetrics,
    /// Since when the pool has no free slot (only while the metrics record).
    empty_since: Timing,
    free: Vec<usize>,
    receiving: usize,
    receive_limit: usize,
    quarantined: usize,
    /// The quarantined slots with the time their hold ends, oldest first.
    held: VecDeque<(Instant, usize)>,
    waiting: [u64; 2],
    waiters: VecDeque<Rc<Waiter>>,
}

fn receive_limit(usable: usize) -> usize {
    if usable > 1 {
        usable - 1
    } else {
        1
    }
}

impl State {
    fn publish(&self) {
        if let Some(g) = &self.gauges {
            use std::sync::atomic::Ordering::Relaxed;
            g.free.store(self.free.len() as u64, Relaxed);
            g.quarantined.store(self.quarantined as u64, Relaxed);
            g.receiving.store(self.receiving as u64, Relaxed);
            g.waiting[0].store(self.waiting[0], Relaxed);
            g.waiting[1].store(self.waiting[1], Relaxed);
        }
    }

    fn take(&mut self, use_: StagingUse) -> Option<usize> {
        if self.free.is_empty()
            || (use_ == StagingUse::Receive && self.receiving >= self.receive_limit)
        {
            return None;
        }
        let index = self.free.pop()?;
        if self.free.is_empty() {
            self.empty_since = self.metrics.start(); // No clock read while telemetry is off.
        }
        if use_ == StagingUse::Receive {
            self.receiving += 1;
        }
        self.publish();
        Some(index)
    }

    fn wake_waiters(&mut self) {
        let mut i = 0;
        while i < self.waiters.len() && !self.free.is_empty() {
            let use_ = self.waiters[i].use_;
            match self.take(use_) {
                // A receive waiter at its limit; later serve waiters may still proceed.
                None => i += 1,
                Some(index) => {
                    if let Some(w) = self.waiters.remove(i) {
                        self.waiting[use_index(use_)] -= 1;
                        self.publish();
                        w.granted.set(Some(index));
                        w.notify.notify_one();
                    }
                }
            }
        }
    }
}

struct Inner {
    slots: usize,
    slot_bytes: u64,
    numa: StagingNumaLayout,
    base: *mut u8,
    total: usize,
    /// How long a quarantined slot stays out of use.
    hold: Cell<Duration>,
    state: RefCell<State>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.release_expired();
        if self.state.borrow().quarantined > 0 {
            // A quarantined slot may still be written by a peer or the kernel: never unmap
            // (or reuse) its memory. The mapping is leaked on purpose.
            tracing::warn!("staging pool leaks its mapping: quarantined slots remain");
            return;
        }
        // SAFETY: `base`/`total` describe exactly the mapping created in `StagingPool::build`
        // and no slot (they hold an `Rc<Inner>`) can outlive it.
        unsafe {
            libc::munmap(self.base.cast(), self.total);
        }
    }
}

impl Inner {
    fn give_back(&self, index: usize, use_: StagingUse) {
        let mut s = self.state.borrow_mut();
        if s.free.is_empty() {
            let since = s.empty_since.take();
            s.metrics.staging_empty_ended(since);
        }
        s.free.push(index);
        if use_ == StagingUse::Receive {
            s.receiving -= 1;
        }
        s.publish();
        s.wake_waiters();
    }

    /// Quarantine slot `index`: out of use until its hold ends.
    fn retire(&self, index: usize, use_: StagingUse) {
        let mut s = self.state.borrow_mut();
        s.quarantined += 1;
        s.held.push_back((Instant::now() + self.hold.get(), index));
        if use_ == StagingUse::Receive {
            s.receiving -= 1;
        }
        // Keep one usable slot for serving while at least two remain.
        s.receive_limit = receive_limit(self.slots - s.quarantined);
        s.publish();
    }

    /// Return the quarantined slots whose hold ended to the pool.
    fn release_expired(&self) {
        let mut s = self.state.borrow_mut();
        let now = Instant::now();
        let mut any = false;
        while let Some(&(until, index)) = s.held.front() {
            if until > now {
                break;
            }
            s.held.pop_front();
            s.quarantined -= 1;
            if s.free.is_empty() {
                let since = s.empty_since.take();
                s.metrics.staging_empty_ended(since);
            }
            s.free.push(index);
            any = true;
        }
        if any {
            s.receive_limit = receive_limit(self.slots - s.quarantined);
            s.publish();
            s.wake_waiters();
        }
    }

    /// When the oldest quarantined slot returns.
    fn next_release(&self) -> Option<Instant> {
        self.state.borrow().held.front().map(|&(until, _)| until)
    }
}

/// The staging pool. Cheap to clone (shared handle).
#[derive(Clone)]
pub struct StagingPool {
    inner: Rc<Inner>,
}

impl StagingPool {
    /// Create a pool of `slots` (1..=4096) slots of `slot_bytes` (a positive multiple of 4096).
    /// `device_nodes` (device -> NUMA node) enables per-node slabs bound with `mbind`.
    pub(crate) fn new(
        slots: usize,
        slot_bytes: u64,
        device_nodes: &BTreeMap<DeviceId, i32>,
    ) -> Result<Self, StagingError> {
        Self::build(slots, slot_bytes, device_nodes, true)
    }

    // test support
    #[doc(hidden)]
    /// Like [`new`](Self::new) but with `bind_numa == false` skips the `mbind` calls (tests).
    pub fn build(
        slots: usize,
        slot_bytes: u64,
        device_nodes: &BTreeMap<DeviceId, i32>,
        bind_numa: bool,
    ) -> Result<Self, StagingError> {
        if slots == 0 || slots > MAX_SLOTS {
            return Err(StagingError::InvalidGeometry(
                "staging_slots must be in 1-4096",
            ));
        }
        if slot_bytes == 0 || !slot_bytes.is_multiple_of(BLOCK_BYTES) {
            return Err(StagingError::InvalidGeometry(
                "staging_slot_bytes must be a positive multiple of 4096",
            ));
        }
        let total = usize::try_from(slot_bytes)
            .ok()
            .and_then(|b| b.checked_mul(slots))
            .ok_or(StagingError::InvalidGeometry(
                "staging pool size overflows size_t",
            ))?;
        let numa = StagingNumaLayout::new(slot_bytes, device_nodes)?;
        let base = map_pool(total)?;
        // From here on `Inner::drop` unmaps on every path.
        let inner = Inner {
            slots,
            slot_bytes,
            numa,
            base,
            total,
            hold: Cell::new(quarantine_hold()),
            state: RefCell::new(State {
                gauges: None,
                metrics: SsdPoolingMetrics::default(),
                empty_since: None,
                // A stack: hand out low slots first.
                free: (0..slots).rev().collect(),
                receiving: 0,
                receive_limit: receive_limit(slots),
                quarantined: 0,
                held: VecDeque::new(),
                waiting: [0; 2],
                waiters: VecDeque::new(),
            }),
        };
        if bind_numa {
            bind_slots(&inner);
        }
        Ok(Self {
            inner: Rc::new(inner),
        })
    }

    /// Mirror the free / quarantined counts into `gauges` from now on.
    pub(crate) fn attach_gauges(&self, gauges: std::sync::Arc<StagingGauges>) {
        let mut s = self.inner.state.borrow_mut();
        s.gauges = Some(gauges);
        s.publish();
    }

    /// Record the staging metrics (acquire wait, exhaustion, empty time) from now on.
    pub(crate) fn attach_metrics(&self, metrics: SsdPoolingMetrics) {
        let mut s = self.inner.state.borrow_mut();
        s.empty_since = if s.free.is_empty() {
            metrics.start()
        } else {
            None
        };
        s.metrics = metrics;
    }

    /// Start of the mapping.
    pub fn base(&self) -> *mut u8 {
        self.inner.base
    }
    /// `slots * slot_bytes`.
    pub fn total_bytes(&self) -> u64 {
        self.inner.total as u64
    }
    /// Bytes per slot.
    pub(crate) fn slot_bytes(&self) -> u64 {
        self.inner.slot_bytes
    }
    /// The NUMA slab layout.
    pub(crate) fn numa_layout(&self) -> &StagingNumaLayout {
        &self.inner.numa
    }
    // test support
    #[doc(hidden)]
    /// Free slots right now.
    pub fn free_slots(&self) -> u64 {
        self.inner.release_expired();
        self.inner.state.borrow().free.len() as u64
    }
    // test support
    #[doc(hidden)]
    /// Quarantined slots (out of use until their hold ends).
    pub fn quarantined_slots(&self) -> u64 {
        self.inner.release_expired();
        self.inner.state.borrow().quarantined as u64
    }
    /// How long a slot quarantined from now on stays out of use.
    #[cfg(test)]
    pub(crate) fn set_quarantine_hold(&self, hold: Duration) {
        self.inner.hold.set(hold);
    }
    #[cfg(test)]
    /// Slots currently leased for [`StagingUse::Receive`].
    pub(crate) fn receiving_slots(&self) -> u64 {
        self.inner.state.borrow().receiving as u64
    }
    #[cfg(test)]
    /// Waiters queued for `use_`.
    pub(crate) fn waiters(&self, use_: StagingUse) -> u64 {
        self.inner.state.borrow().waiting[use_index(use_)]
    }

    /// Lease a slot, waiting FIFO until one is free (RECEIVE leases are capped at
    /// `usable - 1`, min 1) or `deadline` passes ([`StagingError::Timeout`]).
    pub(crate) async fn acquire(
        &self,
        use_: StagingUse,
        deadline: Option<Instant>,
    ) -> Result<Slot, StagingError> {
        self.inner.release_expired();
        let metrics = self.inner.state.borrow().metrics.clone();
        let mut sample = metrics.staging_acquire(use_);
        // wake_waiters() leaves a free slot behind only for waiters that may not take it, so
        // taking it directly never overtakes an eligible waiter.
        let taken = self.inner.state.borrow_mut().take(use_);
        if let Some(index) = taken {
            sample.set_outcome("ok");
            return Ok(self.slot(index, use_));
        }
        metrics.staging_exhausted(use_);
        let waiter = Rc::new(Waiter {
            use_,
            granted: Cell::new(None),
            notify: Notify::new(),
        });
        {
            let mut s = self.inner.state.borrow_mut();
            s.waiters.push_back(waiter.clone());
            s.waiting[use_index(use_)] += 1;
            s.publish();
        }
        let mut guard = WaiterGuard {
            inner: &self.inner,
            waiter: waiter.clone(),
            done: false,
        };
        loop {
            if let Some(index) = waiter.granted.take() {
                guard.done = true;
                sample.set_outcome("ok");
                return Ok(self.slot(index, use_));
            }
            // Wake at the deadline, and when a quarantined slot returns.
            let wake = match (deadline, self.inner.next_release()) {
                (Some(d), Some(r)) => Some(d.min(r)),
                (d, r) => d.or(r),
            };
            match wake {
                None => waiter.notify.notified().await,
                Some(w) => {
                    if timeout_at(w, waiter.notify.notified()).await.is_err() {
                        self.inner.release_expired();
                        if let Some(index) = waiter.granted.take() {
                            guard.done = true;
                            sample.set_outcome("ok");
                            return Ok(self.slot(index, use_));
                        }
                        if deadline.is_some_and(|d| Instant::now() >= d) {
                            // The guard removes the waiter from the queue.
                            sample.set_outcome("timeout");
                            return Err(StagingError::Timeout);
                        }
                    }
                }
            }
        }
    }

    fn slot(&self, index: usize, use_: StagingUse) -> Slot {
        Slot {
            pool: Some(self.inner.clone()),
            index,
            use_,
            hold: std::cell::OnceCell::new(),
        }
    }
}

/// Removes an abandoned waiter from the queue; returns a slot granted but never collected.
struct WaiterGuard<'a> {
    inner: &'a Rc<Inner>,
    waiter: Rc<Waiter>,
    done: bool,
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        if let Some(index) = self.waiter.granted.take() {
            self.inner.give_back(index, self.waiter.use_);
            return;
        }
        let mut s = self.inner.state.borrow_mut();
        if let Some(pos) = s.waiters.iter().position(|w| Rc::ptr_eq(w, &self.waiter)) {
            s.waiters.remove(pos);
            s.waiting[use_index(self.waiter.use_)] -= 1;
            s.publish();
        }
    }
}

/// An exclusive lease on one staging slot; dropping it releases the slot.
pub(crate) struct Slot {
    pool: Option<Rc<Inner>>,
    index: usize,
    use_: StagingUse,
    /// Created by the first [`Slot::pin`].
    hold: std::cell::OnceCell<Rc<SlotHold>>,
}

/// What to do with a slot whose release was deferred by a pin.
enum Deferred {
    Release,
    Quarantine,
}

type DeferredSlot = (Rc<Inner>, usize, StagingUse, Deferred);

/// Shared with the pins of in-flight transfers: the slot's final disposition runs when the
/// last pin is gone.
struct SlotHold {
    pins: Cell<usize>,
    /// A transfer using the slot failed: the slot is quarantined (see [`SlotPin::quarantine`]).
    poisoned: Cell<bool>,
    deferred: RefCell<Option<DeferredSlot>>,
}

/// Keeps a slot from being returned to the pool (or unmapped) while dropped later.
pub(crate) struct SlotPin(Rc<SlotHold>);

impl SlotPin {
    /// A transfer using the slot ended with an error: NIXL may still have sub-requests
    /// running that access it, so retire the slot for good (counted as quarantined) instead
    /// of ever handing it out again, whatever happens to the lease or the other pins.
    pub(crate) fn quarantine(&self) {
        self.0.poisoned.set(true);
        let d = self.0.deferred.borrow_mut().take();
        if let Some((p, index, use_, _)) = d {
            p.retire(index, use_);
        }
    }
}

impl Drop for SlotPin {
    fn drop(&mut self) {
        let n = self.0.pins.get() - 1;
        self.0.pins.set(n);
        if n > 0 {
            return; // another transfer still uses the slot
        }
        let d = self.0.deferred.borrow_mut().take();
        if let Some((p, index, use_, what)) = d {
            match what {
                Deferred::Release => p.give_back(index, use_),
                Deferred::Quarantine => p.retire(index, use_),
            }
        }
    }
}

impl Slot {
    #[cfg(test)]
    /// Whether the lease is still held (false after `release`/`quarantine`).
    pub(crate) fn is_held(&self) -> bool {
        self.pool.is_some()
    }
    #[cfg(test)]
    /// Slot size in bytes.
    pub(crate) fn bytes(&self) -> u64 {
        self.pool.as_ref().map_or(0, |p| p.slot_bytes)
    }
    /// Start address of the slot (null after release).
    pub(crate) fn data(&self) -> *mut u8 {
        match &self.pool {
            // SAFETY: index < slots, so the offset stays within the mapping.
            Some(p) => unsafe { p.base.add(self.index * p.slot_bytes as usize) },
            None => std::ptr::null_mut(),
        }
    }
    #[cfg(test)]
    /// The slot memory (empty after release).
    pub(crate) fn as_slice(&self) -> &[u8] {
        match &self.pool {
            // SAFETY: the lease gives exclusive access to `slot_bytes` valid, initialised
            // (zero-filled anonymous) bytes inside the mapping kept alive by the Rc.
            Some(p) => unsafe { std::slice::from_raw_parts(self.data(), p.slot_bytes as usize) },
            None => &[],
        }
    }
    #[cfg(test)]
    /// The slot memory, mutable (empty after release).
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        match &self.pool {
            // SAFETY: as in `as_slice`; `&mut self` makes the access unique.
            Some(p) => unsafe {
                std::slice::from_raw_parts_mut(self.data(), p.slot_bytes as usize)
            },
            None => &mut [],
        }
    }
    /// Pin the slot for a posted transfer: until the pin is dropped the slot is neither
    /// handed to another user nor unmapped, even if this `Slot` is released or dropped
    /// first (the release then runs when the last pin goes away).
    pub(crate) fn pin(&self) -> SlotPin {
        let hold = self.hold.get_or_init(|| {
            Rc::new(SlotHold {
                pins: Cell::new(0),
                poisoned: Cell::new(false),
                deferred: RefCell::new(None),
            })
        });
        hold.pins.set(hold.pins.get() + 1);
        SlotPin(hold.clone())
    }
    /// Pin this slot until its transfer reaches a terminal status.
    pub(crate) fn keepalive(&self) -> Keepalive {
        Keepalive::new(self.pin())
    }
    fn dispose(&mut self, what: Deferred) {
        let Some(p) = self.pool.take() else { return };
        let poisoned = self.hold.get().is_some_and(|h| h.poisoned.get());
        let what = if poisoned { Deferred::Quarantine } else { what };
        if let Some(h) = self
            .hold
            .get()
            .filter(|h| h.pins.get() > 0 && !h.poisoned.get())
        {
            *h.deferred.borrow_mut() = Some((p, self.index, self.use_, what));
            return;
        }
        match what {
            Deferred::Release => p.give_back(self.index, self.use_),
            Deferred::Quarantine => p.retire(self.index, self.use_),
        }
    }
    /// Return the slot to the pool (idempotent).
    pub(crate) fn release(&mut self) {
        self.dispose(Deferred::Release);
    }
    /// Take the slot out of use for the quarantine hold (e.g. a transfer into it may still be
    /// in flight), then it returns to the pool.
    pub(crate) fn quarantine(&mut self) {
        self.dispose(Deferred::Quarantine);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.release();
    }
}

/// Map `total` bytes, 2 MiB aligned with `MADV_HUGEPAGE` when large enough.
fn map_pool(total: usize) -> Result<*mut u8, StagingError> {
    let prot = libc::PROT_READ | libc::PROT_WRITE;
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    if (HUGE_BYTES..=usize::MAX - HUGE_BYTES).contains(&total) {
        // SAFETY: anonymous private mapping; the trimmed ends are unmapped below.
        let raw =
            unsafe { libc::mmap(std::ptr::null_mut(), total + HUGE_BYTES, prot, flags, -1, 0) };
        if raw != libc::MAP_FAILED {
            let start = raw as usize;
            let aligned = (start + HUGE_BYTES - 1) & !(HUGE_BYTES - 1);
            let end = start + total + HUGE_BYTES;
            let keep_end = (aligned + total + 4095) & !4095usize;
            // SAFETY: both ranges lie inside the mapping created above and are disjoint from
            // [aligned, keep_end).
            unsafe {
                if aligned > start {
                    libc::munmap(raw, aligned - start);
                }
                if end > keep_end {
                    libc::munmap(keep_end as *mut libc::c_void, end - keep_end);
                }
                // Best effort: failure only loses the speedup.
                libc::madvise(aligned as *mut libc::c_void, total, libc::MADV_HUGEPAGE);
            }
            return Ok(aligned as *mut u8);
        }
    }
    // SAFETY: plain anonymous mapping.
    let raw = unsafe { libc::mmap(std::ptr::null_mut(), total, prot, flags, -1, 0) };
    if raw == libc::MAP_FAILED {
        return Err(StagingError::Map(std::io::Error::last_os_error()));
    }
    Ok(raw.cast())
}

/// `mbind(MPOL_BIND)` every NUMA slab of every slot, before any page is touched. Best effort:
/// a failing call (no NUMA, no permission, offline node) is logged and ignored.
fn bind_slots(inner: &Inner) {
    let layout = &inner.numa;
    if !layout.enabled() {
        return;
    }
    if !(inner.base as usize).is_multiple_of(HUGE_BYTES) {
        tracing::warn!("NUMA staging mapping is not 2 MiB aligned; skipping mbind");
        return;
    }
    for slab in 0..layout.nodes.len() {
        let Some(mask) = layout.node_mask(slab) else {
            continue;
        };
        for slot in 0..inner.slots {
            let offset = slot * inner.slot_bytes as usize + slab * layout.slab_bytes as usize;
            // SAFETY: the range lies inside the mapping owned by `inner`; `mask` outlives the
            // call and `maxnode` is its size in bits.
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_mbind,
                    inner.base.add(offset),
                    layout.slab_bytes as libc::c_ulong,
                    MPOL_BIND,
                    mask.as_ptr(),
                    (mask.len() * std::mem::size_of::<libc::c_ulong>() * 8) as libc::c_ulong,
                    0 as libc::c_ulong,
                )
            };
            if rc != 0 {
                tracing::warn!(
                    node = layout.nodes[slab],
                    error = %std::io::Error::last_os_error(),
                    "binding disk-local staging NUMA slab failed; continuing unbound"
                );
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::task::LocalSet;

    const SLOT: u64 = 1 << 20;

    fn pool(slots: usize) -> StagingPool {
        StagingPool::new(slots, SLOT, &BTreeMap::new()).unwrap()
    }

    /// Spawns acquirers and records grants (positive id) and timeouts (negative id).
    struct Held {
        slots: Rc<RefCell<Vec<Slot>>>,
        order: Rc<RefCell<Vec<i32>>>,
    }

    impl Held {
        fn new() -> Self {
            Held {
                slots: Rc::new(RefCell::new(Vec::new())),
                order: Rc::new(RefCell::new(Vec::new())),
            }
        }
        fn spawn(&self, p: &StagingPool, id: i32, use_: StagingUse, deadline: Option<Instant>) {
            let (p, slots, order) = (p.clone(), self.slots.clone(), self.order.clone());
            tokio::task::spawn_local(async move {
                match p.acquire(use_, deadline).await {
                    Ok(s) => {
                        order.borrow_mut().push(id);
                        slots.borrow_mut().push(s);
                    }
                    Err(_) => order.borrow_mut().push(-id),
                }
            });
        }
        fn order(&self) -> Vec<i32> {
            self.order.borrow().clone()
        }
    }

    async fn settle() {
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
    }

    fn run<F: std::future::Future<Output = ()>>(f: F) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        LocalSet::new().block_on(&rt, f);
    }

    #[test]
    fn maps_aligned_disjoint_slots() {
        run(async {
            let p = pool(3);
            assert_eq!(p.total_bytes(), 3 * SLOT);
            assert_eq!(p.base() as usize % (2 << 20), 0);
            let held = Held::new();
            for i in 1..=3 {
                held.spawn(&p, i, StagingUse::Serve, None);
            }
            settle().await;
            let slots = held.slots.borrow();
            assert_eq!(slots.len(), 3);
            let mut starts = BTreeSet::new();
            for s in slots.iter() {
                assert_eq!(s.bytes(), SLOT);
                let off = s.data() as usize - p.base() as usize;
                assert!(off + SLOT as usize <= p.total_bytes() as usize);
                assert_eq!(off % SLOT as usize, 0);
                starts.insert(off);
            }
            assert_eq!(starts.len(), 3);
            assert_eq!(p.free_slots(), 0);
            drop(slots);
            held.slots.borrow_mut().clear();
            assert_eq!(p.free_slots(), 3);
        });
    }

    #[test]
    fn slot_memory_is_usable_and_zeroed() {
        run(async {
            let p = pool(1);
            let mut s = p.acquire(StagingUse::Serve, None).await.unwrap();
            assert!(s.as_slice().iter().all(|&b| b == 0));
            s.as_mut_slice()[..4].copy_from_slice(&[1, 2, 3, 4]);
            assert_eq!(&s.as_slice()[..4], &[1, 2, 3, 4]);
            s.release();
            assert!(!s.is_held());
            assert!(s.as_slice().is_empty());
            s.release(); // idempotent
            assert_eq!(p.free_slots(), 1);
        });
    }

    #[test]
    fn acquirers_wait_in_order_until_a_slot_is_released() {
        run(async {
            let p = pool(1);
            let held = Held::new();
            for i in 1..=3 {
                held.spawn(&p, i, StagingUse::Serve, None);
            }
            settle().await;
            assert_eq!(held.order(), vec![1]);
            assert_eq!(p.waiters(StagingUse::Serve), 2);
            held.slots.borrow_mut().remove(0).release();
            settle().await;
            assert_eq!(held.order(), vec![1, 2]);
            held.slots.borrow_mut().remove(0).release();
            settle().await;
            assert_eq!(held.order(), vec![1, 2, 3]);
            assert_eq!(p.waiters(StagingUse::Serve), 0);
        });
    }

    #[test]
    fn deadline_ends_the_wait_without_a_slot() {
        run(async {
            let p = pool(1);
            let held = Held::new();
            held.spawn(&p, 1, StagingUse::Serve, None);
            held.spawn(
                &p,
                2,
                StagingUse::Serve,
                Some(Instant::now() + Duration::from_millis(20)),
            );
            held.spawn(&p, 3, StagingUse::Serve, None);
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(held.order(), vec![1, -2]);
            assert_eq!(p.waiters(StagingUse::Serve), 1);
            // The expired waiter left the queue; the next one gets the slot.
            held.slots.borrow_mut().remove(0).release();
            settle().await;
            assert_eq!(held.order(), vec![1, -2, 3]);
        });
    }

    #[test]
    fn already_expired_deadline_still_takes_a_free_slot() {
        run(async {
            let p = pool(1);
            let s = p.acquire(StagingUse::Serve, Some(Instant::now())).await;
            assert!(s.is_ok());
            let e = p.acquire(StagingUse::Serve, Some(Instant::now())).await;
            assert!(matches!(e, Err(StagingError::Timeout)));
        });
    }

    #[test]
    fn dropped_waiter_leaves_the_queue_and_keeps_the_slot() {
        run(async {
            let p = pool(1);
            let first = p.acquire(StagingUse::Serve, None).await.unwrap();
            let p2 = p.clone();
            let h = tokio::task::spawn_local(async move {
                let _ = p2.acquire(StagingUse::Serve, None).await;
            });
            settle().await;
            assert_eq!(p.waiters(StagingUse::Serve), 1);
            h.abort();
            let _ = h.await;
            assert_eq!(p.waiters(StagingUse::Serve), 0);
            drop(first);
            assert_eq!(p.free_slots(), 1);
            // Granted but cancelled before collecting: the slot returns to the pool.
            let first = p.acquire(StagingUse::Serve, None).await.unwrap();
            let p3 = p.clone();
            let h = tokio::task::spawn_local(async move {
                let _ = p3.acquire(StagingUse::Serve, None).await;
            });
            settle().await;
            drop(first); // grants the waiter
            h.abort();
            let _ = h.await;
            assert_eq!(p.free_slots(), 1);
        });
    }

    #[test]
    fn receivers_leave_one_slot_for_serving() {
        run(async {
            let p = pool(2);
            let held = Held::new();
            held.spawn(&p, 1, StagingUse::Receive, None);
            held.spawn(&p, 2, StagingUse::Receive, None);
            held.spawn(&p, 3, StagingUse::Serve, None);
            settle().await;
            // The second receiver waits although a slot is free; the server behind it proceeds.
            assert_eq!(held.order(), vec![1, 3]);
            assert_eq!(p.receiving_slots(), 1);
            let first = held.slots.borrow_mut().remove(0); // receiver 1 finishes
            drop(first);
            settle().await;
            assert_eq!(held.order(), vec![1, 3, 2]);
        });
    }

    #[test]
    fn pinned_slot_is_released_only_after_the_pin() {
        let p = pool(2);
        LocalSet::new().block_on(
            &tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap(),
            async {
                let s = p.acquire(StagingUse::Serve, None).await.unwrap();
                assert_eq!(p.free_slots(), 1);
                let pin = s.pin();
                drop(s); // the transfer is still in flight
                assert_eq!(p.free_slots(), 1, "slot must stay leased while pinned");
                drop(pin);
                assert_eq!(p.free_slots(), 2);
                // Quarantine is deferred the same way.
                let mut s = p.acquire(StagingUse::Serve, None).await.unwrap();
                let pin = s.pin();
                s.quarantine();
                assert_eq!(p.quarantined_slots(), 0);
                drop(pin);
                assert_eq!(p.quarantined_slots(), 1);
            },
        );
    }

    #[test]
    fn parses_ucx_times_and_the_rdma_failure_time() {
        assert_eq!(parse_ucx_time("250ms"), Some(Duration::from_millis(250)));
        assert_eq!(parse_ucx_time("1000000.00us"), Some(Duration::from_secs(1)));
        assert_eq!(parse_ucx_time("2"), Some(Duration::from_secs(2)));
        assert_eq!(parse_ucx_time("inf"), None);
        let env = |vars: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                vars.iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| (*v).to_owned())
            }
        };
        // UCX defaults: (7 + 1) x 1 s, a tenth more.
        let rdma = ucx_failure_time(&env(&[("UCX_TLS", "rc_mlx5,ud_mlx5,self")]));
        assert!(rdma > Duration::from_millis(8700) && rdma < Duration::from_millis(8900));
        assert_eq!(ucx_failure_time(&env(&[])), rdma, "unset: UCX may use RDMA");
        let short = ucx_failure_time(&env(&[
            ("UCX_TLS", "rc_mlx5"),
            ("UCX_RC_MLX5_TIMEOUT", "250ms"),
        ]));
        assert!(short > Duration::from_millis(2100) && short < Duration::from_millis(2300));
        assert_eq!(
            ucx_failure_time(&env(&[("UCX_TLS", "tcp,cuda_copy")])),
            Duration::ZERO
        );
    }

    #[test]
    fn quarantined_slots_return_after_the_hold() {
        run(async {
            let p = pool(2);
            p.set_quarantine_hold(Duration::from_millis(60));
            let mut a = p.acquire(StagingUse::Serve, None).await.unwrap();
            a.quarantine();
            assert_eq!((p.quarantined_slots(), p.free_slots()), (1, 1));
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert_eq!((p.quarantined_slots(), p.free_slots()), (0, 2));
            // The returned slot is usable again.
            let _x = p.acquire(StagingUse::Serve, None).await.unwrap();
            let _y = p.acquire(StagingUse::Serve, None).await.unwrap();
        });
    }

    #[test]
    fn a_waiter_gets_the_slot_when_its_hold_ends() {
        run(async {
            let p = pool(1);
            p.set_quarantine_hold(Duration::from_millis(60));
            let mut a = p.acquire(StagingUse::Serve, None).await.unwrap();
            a.quarantine();
            assert_eq!(p.free_slots(), 0);
            let start = Instant::now();
            // No deadline, nobody frees anything: only the end of the hold can wake it.
            let b = p.acquire(StagingUse::Serve, None).await.unwrap();
            assert!(start.elapsed() >= Duration::from_millis(50));
            assert!(b.is_held());
            // With a deadline before the hold ends it times out.
            drop(b);
            let mut d = p.acquire(StagingUse::Serve, None).await.unwrap();
            d.quarantine();
            let early = Instant::now() + Duration::from_millis(10);
            assert!(matches!(
                p.acquire(StagingUse::Serve, Some(early)).await,
                Err(StagingError::Timeout)
            ));
        });
    }

    #[test]
    fn quarantined_slots_stay_out_of_use_during_the_hold() {
        run(async {
            let p = pool(2);
            let held = Held::new();
            held.spawn(&p, 1, StagingUse::Receive, None);
            settle().await;
            held.slots.borrow_mut()[0].quarantine();
            assert!(!held.slots.borrow()[0].is_held());
            assert_eq!(p.quarantined_slots(), 1);
            assert_eq!(p.free_slots(), 1);
            // With one usable slot left, receiving may use it.
            held.spawn(&p, 2, StagingUse::Receive, None);
            held.spawn(&p, 3, StagingUse::Serve, None);
            settle().await;
            assert_eq!(held.order(), vec![1, 2]);
            held.slots.borrow_mut().pop().unwrap().release();
            settle().await;
            assert_eq!(held.order(), vec![1, 2, 3]);
            assert_eq!(p.free_slots(), 0);
        });
    }

    #[test]
    fn failed_transfer_retires_the_slot_whatever_the_lease_does() {
        let p = pool(3);
        LocalSet::new().block_on(
            &tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap(),
            async {
                // Lease dropped first (the awaiting task is gone), then the transfer fails.
                let s = p.acquire(StagingUse::Serve, None).await.unwrap();
                let (pin, hook) = (s.pin(), s.pin());
                drop(s);
                assert_eq!(p.quarantined_slots(), 0);
                hook.quarantine();
                assert_eq!(p.quarantined_slots(), 1);
                drop((pin, hook));
                assert_eq!(p.free_slots(), 2, "the failed slot never returns");
                // The transfer fails while the lease is still held.
                let s = p.acquire(StagingUse::Serve, None).await.unwrap();
                s.pin().quarantine();
                drop(s);
                assert_eq!(p.quarantined_slots(), 2);
                assert_eq!(p.free_slots(), 1);
                // The keepalive of a request pins the slot (also while an errored request
                // still owns the slot); dropping it returns the slot.
                let s = p.acquire(StagingUse::Serve, None).await.unwrap();
                let keep = s.keepalive();
                drop(s);
                assert_eq!(p.free_slots(), 0, "pinned: not reusable yet");
                drop(keep);
                assert_eq!(p.quarantined_slots(), 2);
                assert_eq!(p.free_slots(), 1);
            },
        );
    }

    #[test]
    fn rejects_invalid_geometry() {
        let none = BTreeMap::new();
        for (slots, bytes) in [
            (0usize, SLOT),
            (4097, SLOT),
            (1, 0),
            (1, 4097),
            (4096, u64::MAX / 4096 * 4096),
        ] {
            assert!(
                matches!(
                    StagingPool::new(slots, bytes, &none),
                    Err(StagingError::InvalidGeometry(_))
                ),
                "{slots} x {bytes}"
            );
        }
    }

    #[test]
    fn padded_rounds_up_to_blocks() {
        assert_eq!(padded(0), 0);
        assert_eq!(padded(1), 4096);
        assert_eq!(padded(4096), 4096);
        assert_eq!(padded(4097), 8192);
    }

    #[test]
    fn padded_saturates_near_u64_max() {
        assert_eq!(padded(u64::MAX), u64::MAX);
        assert_eq!(padded(u64::MAX - 4094), u64::MAX);
        assert_eq!(padded(u64::MAX - 4095), u64::MAX - 4095);
        assert_eq!(padded(1 << 63), 1 << 63);
        assert_eq!(padded((1 << 63) + 1), (1 << 63) + 4096);
    }

    #[test]
    fn numa_empty_affinity_keeps_non_numa_geometry() {
        let l = StagingNumaLayout::new(SLOT, &BTreeMap::new()).unwrap();
        assert!(!l.enabled());
        assert!(l.nodes.is_empty() && l.device_slabs.is_empty());
        assert_eq!(l.slab_bytes, 0);
    }

    #[test]
    fn numa_sorts_distinct_nodes_and_shares_device_slabs() {
        let devices: BTreeMap<DeviceId, i32> = [(7, 17), (42, 2), (99, 17)].into();
        let l = StagingNumaLayout::new(12 << 20, &devices).unwrap();
        assert_eq!(l.nodes, vec![2, 17]);
        assert_eq!(l.slab_bytes, 6 << 20);
        assert_eq!(l.device_slabs[&42], 0);
        assert_eq!(l.device_slabs[&7], 1);
        assert_eq!(l.device_slabs[&99], 1);
    }

    #[test]
    fn numa_supports_one_node_and_dynamic_masks() {
        let l = StagingNumaLayout::new(6 << 20, &[(123, 65)].into()).unwrap();
        assert_eq!(l.slab_bytes, 6 << 20);
        assert_eq!(l.nodes, vec![65]);
        let mask = l.node_mask(0).unwrap();
        let bits = std::mem::size_of::<libc::c_ulong>() * 8;
        assert_eq!(mask.len(), 65 / bits + 1);
        assert_eq!(*mask.last().unwrap(), 1 << (65 % bits));
        assert_eq!(mask[0], 0);
        assert!(l.node_mask(1).is_none());
    }

    #[test]
    fn numa_rejects_negative_nodes_and_unequal_or_unaligned_slabs() {
        let bad = |bytes: u64, d: &[(DeviceId, i32)]| {
            let m: BTreeMap<_, _> = d.iter().copied().collect();
            assert!(StagingNumaLayout::new(bytes, &m).is_err(), "{bytes} {d:?}");
        };
        bad(4 << 20, &[(1, -1)]);
        bad(0, &[(1, 0)]);
        bad(8 << 20, &[(1, 0), (2, 2), (3, 65)]);
        bad(6 << 20, &[(1, 0), (2, 65)]);
        bad(4096, &[(1, 0)]);
    }

    #[test]
    fn numa_pool_without_binding_works() {
        run(async {
            let devices: BTreeMap<DeviceId, i32> = [(1, 0), (2, 1)].into();
            let p = StagingPool::build(2, 4 << 20, &devices, false).unwrap();
            assert_eq!(p.numa_layout().slab_bytes, 2 << 20);
            let s = p.acquire(StagingUse::Serve, None).await.unwrap();
            assert_eq!(s.bytes(), 4 << 20);
        });
    }

    #[test]
    fn numa_binding_is_best_effort() {
        // Node 0 exists on any Linux host; failure (sandbox) must not fail construction.
        let devices: BTreeMap<DeviceId, i32> = [(1, 0)].into();
        assert!(StagingPool::new(1, 2 << 20, &devices).is_ok());
    }
}
