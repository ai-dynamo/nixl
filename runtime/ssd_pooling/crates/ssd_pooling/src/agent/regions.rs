// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Registered memory regions and buffer reservations.
//!
//! One short-critical-section `Mutex` guards the region map and the reservations. A
//! reservation is kept per batch operation:
//! it lives from admission until the batch publishes its result (or for ever when the batch is
//! quarantined) and pins the covering regions via `references`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::error::{Error, Result};
use crate::g3::types::RegistrationToken;
use crate::types::{BufferDescriptor, BLOCK_BYTES, MAX_REGISTERED_REGIONS};

/// Half-open byte range `[begin, end)`.
type ByteRange = (u64, u64);

/// A registered caller DRAM region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Region {
    /// Length in bytes.
    pub(super) length: u64,
    /// Local G3 registration (id 0 without disks).
    pub(super) token: RegistrationToken,
    /// Nonterminal load/store batches with a buffer in this region.
    pub(super) references: usize,
    /// NUMA hint; stores prefer disks of this node.
    pub(super) numa_node: Option<i32>,
    /// Being deregistered: no new reservation may use it.
    removing: bool,
}

/// A region as requested by `register_memory`, with the NUMA node it records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RegionItem {
    /// Start address.
    pub(super) address: u64,
    /// Length in bytes.
    pub(super) length: u64,
    /// NUMA node (own, else the agent default).
    pub(super) numa_node: Option<i32>,
}

/// What a reserved buffer needs from its covering region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RegionRef {
    /// Start address of the covering region.
    pub(super) region: u64,
    /// G3 registration of the region.
    pub(super) token: RegistrationToken,
    /// NUMA node of the region.
    pub(super) numa_node: Option<i32>,
}

/// Whether a reservation belongs to a load or a store (store sources may overlap each other).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BufferKind {
    /// Destination buffers of a load.
    Load,
    /// Source buffers of a store.
    Store,
}

impl BufferKind {
    fn name(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::Store => "store",
        }
    }
}

/// Buffers reserved for one batch (release with [`RegionTable::release`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Reservation {
    /// Reservation id.
    pub(super) id: u64,
    /// One covering region per buffer, in buffer order.
    pub(super) covering: Vec<RegionRef>,
}

#[derive(Debug)]
struct Reserved {
    kind: BufferKind,
    ranges: Vec<ByteRange>,
    regions: Vec<u64>,
    /// Keys into `Inner::loading` of this batch's coalesced load-destination runs.
    loading_runs: Vec<u64>,
}

/// Backend of region registration (local G3 and UCX in the agent; fakes in tests).
pub(super) trait RegionBackend {
    /// Register `[address, address+length)`; returns the G3 token.
    /// `Error::InvalidArgument` is reported as is (`ValueError`).
    fn register(&mut self, address: u64, length: u64) -> Result<RegistrationToken>;
    /// Undo [`RegionBackend::register`].
    fn deregister(&mut self, address: u64, length: u64, region: &Region) -> Result<()>;
}

#[derive(Default)]
struct Inner {
    regions: BTreeMap<u64, Region>,
    reserved: HashMap<u64, Reserved>,
    /// Pending load destinations as disjoint `start -> end` runs (padding included), so
    /// admission does not scan every outstanding buffer.
    loading: BTreeMap<u64, u64>,
    next_reservation: u64,
}

/// Thread-safe region table.
#[derive(Default)]
pub(super) struct RegionTable {
    inner: Mutex<Inner>,
    registered: AtomicBool,
}

/// Whether two ranges overlap.
fn ranges_overlap(l: ByteRange, r: ByteRange) -> bool {
    l.0 < r.1 && r.0 < l.1
}

/// The `[begin, end)` range local G3 or a peer may access for `buffer`. With direct I/O the
/// range is padded to whole 4096-byte blocks.
pub(super) fn transfer_range(buffer: &BufferDescriptor, direct_io: bool) -> Result<ByteRange> {
    let padding = if direct_io {
        (BLOCK_BYTES - buffer.length % BLOCK_BYTES) % BLOCK_BYTES
    } else {
        0
    };
    if buffer.address == 0
        || buffer.length == 0
        || buffer.length > u64::MAX - buffer.address
        || padding > u64::MAX - buffer.address - buffer.length
    {
        return Err(Error::invalid(
            "buffer requires a nonzero address and length without overflow",
        ));
    }
    Ok((buffer.address, buffer.address + buffer.length + padding))
}

/// Validate the arguments of `register_memory` (everything checked on the caller thread).
/// The result is sorted by address.
pub(super) fn validate_registration(
    regions: &[BufferDescriptor],
    default_numa: Option<i32>,
) -> Result<Vec<RegionItem>> {
    if regions.len() > MAX_REGISTERED_REGIONS {
        return Err(Error::invalid("register at most 65536 memory regions"));
    }
    let mut out = Vec::with_capacity(regions.len());
    for r in regions {
        if r.device_id != 0 {
            return Err(Error::invalid("device_id must be zero for host DRAM"));
        }
        if matches!(r.numa_node, Some(n) if n < 0) {
            return Err(Error::invalid("numa_node must be nonnegative"));
        }
        if r.address == 0 || r.length == 0 || r.length > u64::MAX - r.address {
            return Err(Error::invalid(
                "memory region requires a non-null address and positive length without overflow",
            ));
        }
        out.push(RegionItem {
            address: r.address,
            length: r.length,
            numa_node: r.numa_node.or(default_numa),
        });
    }
    out.sort_by_key(|r| r.address);
    for w in out.windows(2) {
        if w[0].address + w[0].length > w[1].address {
            return Err(Error::invalid("memory regions must not overlap"));
        }
    }
    Ok(out)
}

impl RegionTable {
    /// Empty table.
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether `register_memory` succeeded.
    pub(super) fn is_registered(&self) -> bool {
        self.registered.load(Ordering::Acquire)
    }

    /// Number of registered regions.
    pub(super) fn len(&self) -> usize {
        self.lock().regions.len()
    }

    /// True without regions.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Snapshot of the region starting at `address`.
    #[cfg(test)]
    pub(super) fn get(&self, address: u64) -> Option<Region> {
        self.lock().regions.get(&address).cloned()
    }

    /// Insert one region after capacity and overlap checks, after the
    /// backend call.
    fn insert(&self, req: &RegionItem, token: RegistrationToken) -> Result<()> {
        let mut g = self.lock();
        if g.regions.len() >= MAX_REGISTERED_REGIONS {
            return Err(Error::runtime("registered region capacity exhausted"));
        }
        let range = (req.address, req.address + req.length);
        let next = g.regions.range(req.address..).next();
        let prev = g.regions.range(..req.address).next_back();
        let hit = |(s, r): (&u64, &Region)| ranges_overlap(range, (*s, *s + r.length));
        if next.is_some_and(hit) || prev.is_some_and(hit) {
            return Err(Error::invalid("memory regions must not overlap"));
        }
        g.regions.insert(
            req.address,
            Region {
                length: req.length,
                token,
                references: 0,
                numa_node: req.numa_node,
                removing: false,
            },
        );
        Ok(())
    }

    /// Pre-check of [`RegionTable::insert`] before the backend registers.
    fn check_room(&self, req: &RegionItem) -> Result<()> {
        let g = self.lock();
        if g.regions.len() >= MAX_REGISTERED_REGIONS {
            return Err(Error::runtime("registered region capacity exhausted"));
        }
        let range = (req.address, req.address + req.length);
        let next = g.regions.range(req.address..).next();
        let prev = g.regions.range(..req.address).next_back();
        let hit = |(s, r): (&u64, &Region)| ranges_overlap(range, (*s, *s + r.length));
        if next.is_some_and(hit) || prev.is_some_and(hit) {
            return Err(Error::invalid("memory regions must not overlap"));
        }
        Ok(())
    }

    /// Deregister one region. Fails when unknown or referenced; on a
    /// backend failure the region stays registered.
    fn remove_region(
        &self,
        address: u64,
        length: u64,
        backend: &mut dyn RegionBackend,
    ) -> Result<()> {
        let snapshot = {
            let mut g = self.lock();
            let r = match g.regions.get_mut(&address) {
                Some(r) if r.length == length => r,
                _ => return Err(Error::invalid("memory region is not registered")),
            };
            if r.references != 0 {
                return Err(Error::runtime("memory region is in use by a transfer"));
            }
            // From now on no reservation may use this region.
            r.removing = true;
            r.clone()
        };
        match backend.deregister(address, length, &snapshot) {
            Ok(()) => {
                self.lock().regions.remove(&address);
                Ok(())
            }
            Err(e) => {
                if let Some(r) = self.lock().regions.get_mut(&address) {
                    r.removing = false;
                }
                Err(e)
            }
        }
    }

    /// Register all `requests` or none. Fails with "memory is already
    /// registered; register it in one call" on a second successful call. `finish` runs after
    /// all regions were added (metadata export and publication); if it fails, or any region
    /// fails, the regions added by this call are rolled back (in reverse order) and the call
    /// may be retried.
    pub(super) fn register_all(
        &self,
        requests: &[RegionItem],
        backend: &mut dyn RegionBackend,
        finish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if self.is_registered() {
            return Err(Error::runtime(
                "memory is already registered; register it in one call",
            ));
        }
        let mut added = 0usize;
        let mut outcome = Ok(());
        for req in requests {
            let step = self.check_room(req).and_then(|()| {
                let token = backend.register(req.address, req.length)?;
                if let Err(e) = self.insert(req, token) {
                    let region = Region {
                        length: req.length,
                        token,
                        references: 0,
                        numa_node: req.numa_node,
                        removing: true,
                    };
                    let _ = backend.deregister(req.address, req.length, &region);
                    return Err(e);
                }
                Ok(())
            });
            match step {
                Ok(()) => added += 1,
                Err(e) => {
                    outcome = Err(e);
                    break;
                }
            }
        }
        if outcome.is_ok() {
            outcome = finish();
        }
        if let Err(e) = outcome {
            while added > 0 {
                added -= 1;
                let req = requests[added];
                if let Err(re) = self.remove_region(req.address, req.length, backend) {
                    tracing::warn!("rolling back a memory registration failed: {re}");
                }
            }
            return Err(e);
        }
        self.registered.store(true, Ordering::Release);
        Ok(())
    }

    /// Reserve `buffers` for a batch of `kind`: every (padded with `direct_io`) range must lie
    /// within ONE registered, non-removing region and must not overlap the buffers of a
    /// pending load/store (store vs. store exempt). Nothing changes on failure.
    pub(super) fn reserve(
        &self,
        kind: BufferKind,
        buffers: &[BufferDescriptor],
        direct_io: bool,
    ) -> Result<Reservation> {
        let mut g = self.lock();
        let mut ranges = Vec::with_capacity(buffers.len());
        let mut covering = Vec::with_capacity(buffers.len());
        for b in buffers {
            let range = transfer_range(b, direct_io)?;
            let found = g
                .regions
                .range(..=range.0)
                .next_back()
                .filter(|(s, r)| range.1 - **s <= r.length && !r.removing);
            let Some((&start, region)) = found else {
                return Err(Error::invalid(format!(
                    "{} buffer must lie within one registered region{}",
                    kind.name(),
                    if direct_io {
                        " (padded to 4096 bytes)"
                    } else {
                        ""
                    }
                )));
            };
            // Load destinations never overlap each other, so only the next run and its
            // predecessor can intersect this buffer. Store sources may overlap and nest,
            // so they keep a full scan (only needed for a load).
            let after = g.loading.range(range.0..).next();
            let before = g.loading.range(..range.0).next_back();
            if after.is_some_and(|(s, _)| *s < range.1) || before.is_some_and(|(_, e)| *e > range.0)
            {
                return Err(Error::invalid(format!(
                    "{} buffer overlaps a buffer of a pending load",
                    kind.name()
                )));
            }
            if kind == BufferKind::Load {
                for other in g.reserved.values().filter(|o| o.kind == BufferKind::Store) {
                    if other.ranges.iter().any(|r| ranges_overlap(range, *r)) {
                        return Err(Error::invalid(
                            "load buffer overlaps a buffer of a pending store",
                        ));
                    }
                }
            }
            covering.push(RegionRef {
                region: start,
                token: region.token,
                numa_node: region.numa_node,
            });
            ranges.push(range);
        }
        let regions: Vec<u64> = covering.iter().map(|c| c.region).collect();
        // Destination runs of a load: adjacent ranges of this batch coalesce, holes stay.
        let mut runs: Vec<ByteRange> = Vec::new();
        if kind == BufferKind::Load {
            let mut ordered = ranges.clone();
            ordered.sort_unstable();
            for r in ordered {
                match runs.last_mut() {
                    Some(last) if last.1 == r.0 => last.1 = r.1,
                    _ => runs.push(r),
                }
            }
        }
        let loading_runs: Vec<u64> = runs.iter().map(|r| r.0).collect();
        g.loading.extend(runs);
        for s in &regions {
            if let Some(r) = g.regions.get_mut(s) {
                r.references += 1;
            }
        }
        g.next_reservation += 1;
        let id = g.next_reservation;
        g.reserved.insert(
            id,
            Reserved {
                kind,
                ranges,
                regions,
                loading_runs,
            },
        );
        Ok(Reservation { id, covering })
    }

    /// Release a reservation (idempotent; returns whether it existed).
    pub(super) fn release(&self, id: u64) -> bool {
        let mut g = self.lock();
        let Some(res) = g.reserved.remove(&id) else {
            return false;
        };
        for s in res.loading_runs {
            g.loading.remove(&s);
        }
        for s in res.regions {
            if let Some(r) = g.regions.get_mut(&s) {
                r.references = r.references.saturating_sub(1);
            }
        }
        true
    }

    /// Number of live reservations.
    #[cfg(test)]
    pub(super) fn reservations(&self) -> usize {
        self.lock().reserved.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buf(address: u64, length: u64) -> BufferDescriptor {
        BufferDescriptor {
            address,
            length,
            device_id: 0,
            numa_node: None,
        }
    }

    #[derive(Default)]
    struct Fake {
        next: u64,
        live: Vec<u64>,
        fail_at: Option<u64>,
        fail_dereg: bool,
    }

    impl RegionBackend for Fake {
        fn register(&mut self, address: u64, _l: u64) -> Result<RegistrationToken> {
            if self.fail_at == Some(address) {
                return Err(Error::runtime("UCX memory registration failed"));
            }
            self.next += 1;
            self.live.push(address);
            Ok(RegistrationToken { id: self.next })
        }
        fn deregister(&mut self, address: u64, _l: u64, _r: &Region) -> Result<()> {
            if self.fail_dereg {
                return Err(Error::runtime("UCX memory deregistration failed"));
            }
            self.live.retain(|a| *a != address);
            Ok(())
        }
    }

    fn msg<T: std::fmt::Debug>(r: Result<T>) -> String {
        r.unwrap_err().to_string()
    }

    fn table(regions: &[(u64, u64)]) -> RegionTable {
        let t = RegionTable::new();
        let reqs: Vec<_> = regions
            .iter()
            .map(|&(address, length)| RegionItem {
                address,
                length,
                numa_node: None,
            })
            .collect();
        t.register_all(&reqs, &mut Fake::default(), || Ok(()))
            .unwrap();
        t
    }

    #[test]
    fn registration_validation() {
        let v = |r: &[BufferDescriptor]| validate_registration(r, Some(1));
        let mut dev = buf(4096, 10);
        dev.device_id = 1;
        assert_eq!(msg(v(&[dev])), "device_id must be zero for host DRAM");
        let mut neg = buf(4096, 10);
        neg.numa_node = Some(-1);
        assert_eq!(msg(v(&[neg])), "numa_node must be nonnegative");
        assert!(msg(v(&[buf(0, 10)])).starts_with("memory region requires"));
        assert!(msg(v(&[buf(10, 0)])).starts_with("memory region requires"));
        assert!(msg(v(&[buf(u64::MAX - 5, 10)])).starts_with("memory region requires"));
        assert_eq!(
            msg(v(&[buf(100, 50), buf(120, 10)])),
            "memory regions must not overlap"
        );
        let too_many = vec![buf(1, 1); MAX_REGISTERED_REGIONS + 1];
        assert_eq!(msg(v(&too_many)), "register at most 65536 memory regions");
        let ok = v(&[buf(200, 10), buf(100, 100)]).unwrap();
        assert_eq!(ok[0].address, 100);
        assert_eq!(ok[1].numa_node, Some(1)); // default
        assert!(v(&[]).unwrap().is_empty());
    }

    #[test]
    fn register_once_and_rollback() {
        let t = RegionTable::new();
        let reqs = [
            RegionItem {
                address: 1000,
                length: 100,
                numa_node: None,
            },
            RegionItem {
                address: 2000,
                length: 100,
                numa_node: Some(2),
            },
        ];
        // Backend fails on the second region: the first is rolled back.
        let mut f = Fake {
            fail_at: Some(2000),
            ..Default::default()
        };
        assert_eq!(
            msg(t.register_all(&reqs, &mut f, || Ok(()))),
            "UCX memory registration failed"
        );
        assert!(t.is_empty() && f.live.is_empty() && !t.is_registered());
        // The export step fails: everything is rolled back, retry works.
        let mut f = Fake::default();
        assert!(t
            .register_all(&reqs, &mut f, || Err(Error::runtime("export")))
            .is_err());
        assert!(t.is_empty() && f.live.is_empty());
        t.register_all(&reqs, &mut f, || Ok(())).unwrap();
        assert!(t.is_registered());
        assert_eq!(t.len(), 2);
        assert_eq!(t.get(2000).unwrap().numa_node, Some(2));
        assert_eq!(
            msg(t.register_all(&reqs, &mut f, || Ok(()))),
            "memory is already registered; register it in one call"
        );
        assert_eq!(t.len(), 2);
    }

    #[test]
    fn overlap_with_registered_and_remove() {
        let t = table(&[(1000, 100)]);
        let mut f = Fake::default();
        let r = RegionItem {
            address: 1050,
            length: 10,
            numa_node: None,
        };
        // A second registration is refused up front.
        assert!(t.register_all(&[r], &mut f, || Ok(())).is_err());
        assert_eq!(
            msg(t.insert(&r, RegistrationToken::default()).map(|_| ())),
            "memory regions must not overlap"
        );
        assert_eq!(
            msg(t.remove_region(1000, 99, &mut f)),
            "memory region is not registered"
        );
        let res = t
            .reserve(BufferKind::Load, &[buf(1000, 10)], false)
            .unwrap();
        assert_eq!(
            msg(t.remove_region(1000, 100, &mut f)),
            "memory region is in use by a transfer"
        );
        assert!(t.release(res.id));
        assert!(!t.release(res.id));
        f.fail_dereg = true;
        assert!(t.remove_region(1000, 100, &mut f).is_err());
        assert!(!t.get(1000).unwrap().removing);
        f.fail_dereg = false;
        t.remove_region(1000, 100, &mut f).unwrap();
        assert!(t.is_empty());
    }

    #[test]
    fn reserve_rules() {
        let t = table(&[(10_000, 8192), (20_000, 4096)]);
        // Not inside one region (spans the gap / beyond the end / unregistered).
        for b in [
            buf(10_000, 9000),
            buf(18_150, 100),
            buf(20_000, 5000),
            buf(5, 5),
        ] {
            assert_eq!(
                msg(t.reserve(BufferKind::Load, &[b], false)),
                "load buffer must lie within one registered region"
            );
        }
        assert_eq!(
            msg(t.reserve(BufferKind::Store, &[buf(20_001, 4096)], true)),
            "store buffer must lie within one registered region (padded to 4096 bytes)"
        );
        let l = t
            .reserve(
                BufferKind::Load,
                &[buf(10_000, 100), buf(10_200, 100)],
                false,
            )
            .unwrap();
        assert_eq!(l.covering.len(), 2);
        assert_eq!(t.get(10_000).unwrap().references, 2);
        // Overlaps with a pending load (both kinds), partial overlap included.
        assert_eq!(
            msg(t.reserve(BufferKind::Load, &[buf(10_050, 10)], false)),
            "load buffer overlaps a buffer of a pending load"
        );
        assert_eq!(
            msg(t.reserve(BufferKind::Store, &[buf(10_299, 10)], false)),
            "store buffer overlaps a buffer of a pending load"
        );
        // Adjacent is fine.
        let s1 = t
            .reserve(BufferKind::Store, &[buf(10_100, 100)], false)
            .unwrap();
        // Store-vs-store exempt; load vs store is not.
        let s2 = t
            .reserve(BufferKind::Store, &[buf(10_100, 100)], false)
            .unwrap();
        assert_eq!(
            msg(t.reserve(BufferKind::Load, &[buf(10_150, 1)], false)),
            "load buffer overlaps a buffer of a pending store"
        );
        // A failed batch retains nothing (second buffer fails).
        let before = t.get(10_000).unwrap().references;
        assert!(t
            .reserve(BufferKind::Load, &[buf(11_000, 10), buf(10_050, 1)], false)
            .is_err());
        assert_eq!(t.get(10_000).unwrap().references, before);
        for r in [l, s1, s2] {
            assert!(t.release(r.id));
        }
        assert_eq!(t.get(10_000).unwrap().references, 0);
        assert_eq!(t.reservations(), 0);
        t.reserve(BufferKind::Load, &[buf(10_050, 10)], false)
            .unwrap();
    }

    #[test]
    fn pending_load_ranges_reject_every_intersection_and_permit_adjacency() {
        let t = table(&[(1 << 20, 8192)]);
        let b = 1 << 20;
        let l = |t: &RegionTable, bs: &[BufferDescriptor]| t.reserve(BufferKind::Load, bs, false);
        let a = l(&t, &[buf(b + 1024, 1024)]).unwrap();
        let c = l(&t, &[buf(b + 4096, 256)]).unwrap();
        for bad in [buf(b + 900, 125), buf(b + 1500, 10), buf(b + 512, 4096)] {
            assert!(l(&t, &[bad]).is_err());
        }
        assert_eq!(
            msg(t.reserve(BufferKind::Store, &[buf(b + 1500, 10)], false)),
            "store buffer overlaps a buffer of a pending load"
        );
        // A rejected multi-object batch reserves nothing.
        assert!(l(&t, &[buf(b, 512), buf(b + 1024, 10)]).is_err());
        let free = l(&t, &[buf(b, 1024)]).unwrap();
        let gap = l(&t, &[buf(b + 2048, 2048)]).unwrap();
        assert_eq!(t.reservations(), 4);
        for r in [a, c, free, gap] {
            assert!(t.release(r.id));
        }
        // Completion returns every index entry.
        l(&t, &[buf(b, 8192)]).unwrap();
    }

    #[test]
    fn coalesced_load_runs_preserve_holes() {
        let t = table(&[(1 << 20, 8192)]);
        let b = 1 << 20;
        let l = |t: &RegionTable, bs: &[BufferDescriptor]| t.reserve(BufferKind::Load, bs, false);
        // Unsorted adjacent ranges form [0, 2048); [3072, 4096) leaves a hole.
        let first = l(
            &t,
            &[buf(b + 1024, 1024), buf(b, 1024), buf(b + 3072, 1024)],
        )
        .unwrap();
        assert!(l(&t, &[buf(b + 1500, 10)]).is_err());
        assert!(t
            .reserve(BufferKind::Store, &[buf(b + 3500, 10)], false)
            .is_err());
        // Another operation can own the hole while its neighbours stay reserved.
        let hole = l(&t, &[buf(b + 2048, 1024)]).unwrap();
        assert!(l(&t, &[buf(b + 2000, 1200)]).is_err());
        t.release(first.id);
        t.release(hole.id);
        l(&t, &[buf(b, 4096)]).unwrap();
    }

    #[test]
    fn direct_io_padding() {
        let t = table(&[(8192, 16384)]);
        // Length 100 pads to 4096: second buffer overlaps the padding.
        t.reserve(BufferKind::Load, &[buf(8192, 100)], true)
            .unwrap();
        assert_eq!(
            msg(t.reserve(BufferKind::Load, &[buf(8192 + 2048, 4096)], true)),
            "load buffer overlaps a buffer of a pending load"
        );
        t.reserve(BufferKind::Load, &[buf(12288, 4096)], true)
            .unwrap();
        // Padding past the end of the region is rejected.
        assert!(t
            .reserve(BufferKind::Load, &[buf(8192 + 16384 - 4096, 100)], true)
            .is_ok());
        assert!(t
            .reserve(BufferKind::Store, &[buf(24576, 4097)], true)
            .is_err());
        let r = transfer_range(&buf(4096, 1), true).unwrap();
        assert_eq!(r, (4096, 8192));
        assert!(transfer_range(&buf(u64::MAX - 100, 1), true).is_err());
    }

    #[test]
    fn removing_blocks_reservation() {
        let t = table(&[(1000, 100)]);
        t.lock().regions.get_mut(&1000).unwrap().removing = true;
        assert!(t.reserve(BufferKind::Load, &[buf(1000, 1)], false).is_err());
    }
}
