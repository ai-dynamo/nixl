// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Batch admission: validation pipeline of `batch_store` / `batch_load` / `batch_exists` and the
//! publication of results.
//!
//! Check order (it is part of the error contract, messages included):
//! count -> replay gate -> [`validate_objects`] -> [`validate_identities`] -> memory
//! registered -> buffer checks (direct-I/O alignment, load overlap) ->
//! closed -> storing set -> buffer reservation -> handle capacity.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::nixl_rt::BusyCounter;
use crate::types::valid_identity;
use crate::types::{
    AgentStats, ObjectDescriptor, ObjectIdentity, TransferHandle, TransferStatus, BLOCK_BYTES,
};

use super::operations::{fold_results, ObjectResults, Operation, OperationTable};
use super::regions::{transfer_range, BufferKind, RegionRef, RegionTable};

/// Kind of batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchKind {
    /// `batch_store`.
    Store,
    /// `batch_load`.
    Load,
    /// `batch_exists`.
    Exists,
    /// `batch_delete`.
    Delete,
}

/// Agent settings the checks depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AdmissionConfig {
    /// Any disk uses direct I/O (4096-byte alignment and padded ranges).
    pub(super) direct_io: bool,
}

/// Store/load require at least one object; exists also accepts an empty batch.
fn check_count(kind: BatchKind, n: usize) -> Result<()> {
    match kind {
        BatchKind::Store if n == 0 => Err(Error::invalid("store requires at least one object")),
        BatchKind::Load if n == 0 => Err(Error::invalid("load requires at least one object")),
        _ => Ok(()),
    }
}

/// Key length, namespace characters, buffer device id and numa.
fn validate_objects(objects: &[ObjectDescriptor]) -> Result<()> {
    for o in objects {
        if o.key.is_empty() || o.key.len() > 256 {
            return Err(Error::invalid("key must contain 1-256 bytes"));
        }
        if !o
            .namespace
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b",.:_-".contains(&c))
        {
            return Err(Error::invalid("namespace must match [A-Za-z0-9,.:_-]*"));
        }
        if let Some(b) = &o.buffer {
            if b.device_id != 0 {
                return Err(Error::invalid("device_id must be zero for host DRAM"));
            }
            if b.numa_node.is_some() {
                return Err(Error::invalid(
                    "numa_node belongs to registered regions, not transfer buffers",
                ));
            }
        }
    }
    Ok(())
}

/// ASCII identities, no duplicates, owner hints 1..=1024 bytes.
fn validate_identities(objects: &[ObjectDescriptor]) -> Result<()> {
    let mut seen: HashSet<(&str, &[u8])> = HashSet::with_capacity(objects.len());
    for o in objects {
        if !valid_identity(&o.namespace, &o.key) {
            return Err(Error::invalid("invalid key or namespace"));
        }
        if !seen.insert((o.namespace.as_str(), o.key.as_slice())) {
            return Err(Error::invalid("duplicate identity"));
        }
        if o.location_hints
            .iter()
            .any(|h| h.is_empty() || h.len() > 1024)
        {
            return Err(Error::invalid("invalid owner hint"));
        }
    }
    Ok(())
}

/// Load buffer checks, incl. overlap among the batch's own padded ranges.
fn validate_load_buffers(objects: &[ObjectDescriptor], cfg: &AdmissionConfig) -> Result<()> {
    let mut ranges = Vec::with_capacity(objects.len());
    for o in objects {
        let b = o
            .buffer
            .as_ref()
            .ok_or_else(|| Error::invalid("load requires a buffer"))?;
        if cfg.direct_io && b.address % BLOCK_BYTES != 0 {
            return Err(Error::invalid(
                "load buffer address must be 4096-byte aligned with direct I/O",
            ));
        }
        ranges.push(transfer_range(b, cfg.direct_io)?);
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[1].0 < w[0].1) {
        return Err(Error::invalid("load buffers must not overlap"));
    }
    Ok(())
}

/// Store buffer shape checks (sources may overlap).
fn validate_store_buffers(objects: &[ObjectDescriptor], cfg: &AdmissionConfig) -> Result<()> {
    for o in objects {
        let b = o
            .buffer
            .as_ref()
            .ok_or_else(|| Error::invalid("store requires a buffer"))?;
        if cfg.direct_io && (b.address % BLOCK_BYTES != 0 || b.length % BLOCK_BYTES != 0) {
            return Err(Error::invalid(
                "store buffer address and length must be multiples of 4096 bytes with direct I/O",
            ));
        }
        transfer_range(b, cfg.direct_io)?;
    }
    Ok(())
}

/// Whether an exists query may ask other agents: a hint naming another agent, or no hint with
/// a key lookup (etcd, tcpstore, callback).
pub(super) fn asks_peers(objects: &[ObjectDescriptor], my_name: &str, has_lookup: bool) -> bool {
    objects.iter().any(|o| {
        if o.location_hints.is_empty() {
            has_lookup
        } else {
            o.location_hints.iter().any(|h| h != my_name)
        }
    })
}

/// An admitted batch.
pub(super) struct Admission {
    /// The handle returned to the caller.
    pub(super) handle: TransferHandle,
    /// The operation; the task publishes its result through [`Admitter`].
    pub(super) op: Arc<Operation>,
    /// One covering region per object (load/store), in object order.
    pub(super) covering: Vec<RegionRef>,
}

/// Outcome of a load task.
pub(super) struct LoadOutcome {
    /// Per-object results.
    pub(super) results: ObjectResults,
    /// A peer may still write a buffer: quarantine the batch.
    pub(super) unsettled: bool,
}

#[derive(Default)]
struct AdmState {
    closed: bool,
    storing: HashSet<ObjectIdentity>,
}

/// Admission, publication and bookkeeping of batches (the task-independent part of
/// the agent). Thread-safe.
pub(super) struct Admitter {
    cfg: AdmissionConfig,
    regions: Arc<RegionTable>,
    ops: Arc<OperationTable>,
    busy: BusyCounter,
    replaying: AtomicBool,
    /// Serialises load/store admission against `close`.
    state: Mutex<AdmState>,
}

impl Admitter {
    /// New admitter over the shared tables.
    pub(super) fn new(
        cfg: AdmissionConfig,
        regions: Arc<RegionTable>,
        ops: Arc<OperationTable>,
        busy: BusyCounter,
    ) -> Self {
        Self {
            cfg,
            regions,
            ops,
            busy,
            replaying: AtomicBool::new(false),
            state: Mutex::new(AdmState::default()),
        }
    }

    /// The region table.
    #[cfg(test)]
    pub(super) fn regions(&self) -> &Arc<RegionTable> {
        &self.regions
    }

    /// The handle table.
    pub(super) fn operations(&self) -> &Arc<OperationTable> {
        &self.ops
    }

    /// While true all batches are refused ("replaying its existing keys").
    pub(super) fn set_replaying(&self, v: bool) {
        self.replaying.store(v, Ordering::Release);
    }

    /// Refuse further load/store admissions ("Agent is closed").
    pub(super) fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
    }

    fn require_admission(&self) -> Result<()> {
        if self.replaying.load(Ordering::Acquire) {
            return Err(Error::runtime("Agent is replaying its existing keys"));
        }
        Ok(())
    }

    /// `batch_store` admission.
    pub(super) fn admit_store(&self, objects: &[ObjectDescriptor]) -> Result<Admission> {
        check_count(BatchKind::Store, objects.len())?;
        self.require_admission()?;
        validate_objects(objects)?;
        validate_identities(objects)?;
        if !self.regions.is_registered() {
            return Err(Error::runtime(
                "register_memory must be called before stores",
            ));
        }
        validate_store_buffers(objects, &self.cfg)?;
        self.submit(BufferKind::Store, objects)
    }

    /// `batch_load` admission.
    pub(super) fn admit_load(&self, objects: &[ObjectDescriptor]) -> Result<Admission> {
        check_count(BatchKind::Load, objects.len())?;
        self.require_admission()?;
        validate_objects(objects)?;
        validate_identities(objects)?;
        if !self.regions.is_registered() {
            return Err(Error::runtime(
                "register_memory must be called before loads",
            ));
        }
        validate_load_buffers(objects, &self.cfg)?;
        self.submit(BufferKind::Load, objects)
    }

    /// `batch_exists` admission. `asks_peers` from [`asks_peers`]. An empty batch is admitted
    /// already SUCCESS.
    pub(super) fn admit_exists(
        &self,
        objects: &[ObjectDescriptor],
        asks_peers: bool,
    ) -> Result<Admission> {
        check_count(BatchKind::Exists, objects.len())?;
        self.require_admission()?;
        validate_objects(objects)?;
        validate_identities(objects)?;
        if !self.regions.is_registered() && asks_peers {
            return Err(Error::runtime(
                "register_memory must be called before remote operations",
            ));
        }
        let empty = objects.is_empty();
        let op = Arc::new(Operation::new(false, (!empty).then(|| self.busy.guard())));
        op.init_objects(objects.iter().map(|o| o.identity()));
        if empty {
            op.publish(TransferStatus::Success, None);
        }
        let handle = self.ops.admit(op.clone())?;
        Ok(Admission {
            handle,
            op,
            covering: Vec::new(),
        })
    }

    /// `batch_delete` admission: valid identities, no registered memory needed (a delete moves
    /// no payload, and its buffers, if any, are ignored). An empty batch is admitted already
    /// SUCCESS.
    pub(super) fn admit_delete(&self, objects: &[ObjectDescriptor]) -> Result<Admission> {
        check_count(BatchKind::Delete, objects.len())?;
        self.require_admission()?;
        validate_identities(objects)?;
        let empty = objects.is_empty();
        let op = Arc::new(Operation::new(false, (!empty).then(|| self.busy.guard())));
        op.init_objects(objects.iter().map(|o| o.identity()));
        if empty {
            op.publish(TransferStatus::Success, None);
        }
        let handle = self.ops.admit(op.clone())?;
        Ok(Admission {
            handle,
            op,
            covering: Vec::new(),
        })
    }

    /// Closed, storing set, reservation, capacity.
    fn submit(&self, kind: BufferKind, objects: &[ObjectDescriptor]) -> Result<Admission> {
        let store = kind == BufferKind::Store;
        let op = Arc::new(Operation::new(store, Some(self.busy.guard())));
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            return Err(Error::runtime("Agent is closed"));
        }
        let identities: Vec<ObjectIdentity> = objects.iter().map(|o| o.identity()).collect();
        if store {
            if identities.iter().any(|i| st.storing.contains(i)) {
                return Err(Error::invalid("an identity of the batch is being stored"));
            }
            st.storing.extend(identities.iter().cloned());
        }
        let undo_storing = |st: &mut AdmState| {
            if store {
                for i in &identities {
                    st.storing.remove(i);
                }
            }
        };
        op.init_objects(identities.iter().cloned());
        let buffers: Vec<_> = objects.iter().filter_map(|o| o.buffer).collect();
        let reservation = match self.regions.reserve(kind, &buffers, self.cfg.direct_io) {
            Ok(r) => r,
            Err(e) => {
                undo_storing(&mut st);
                return Err(e);
            }
        };
        op.set_reservation(reservation.id);
        match self.ops.admit(op.clone()) {
            Ok(handle) => Ok(Admission {
                handle,
                op,
                covering: reservation.covering,
            }),
            Err(e) => {
                self.regions.release(reservation.id);
                undo_storing(&mut st);
                Err(e)
            }
        }
    }

    /// Drop an admitted load/store whose task could not start.
    pub(super) fn abandon(&self, adm: &Admission) {
        self.finish_buffers(&adm.op);
        self.ops.remove(adm.handle);
    }

    fn finish_buffers(&self, op: &Operation) {
        if let Some(id) = op.take_reservation() {
            self.regions.release(id);
        }
        if op.is_store() {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for i in op.identities() {
                st.storing.remove(&i);
            }
        }
    }

    /// Publish a load. `Err` = task-level failure: batch ERROR, objects left at initial ERROR.
    /// An `unsettled` outcome quarantines the batch (stays IN_PROG with reservation).
    pub(super) fn publish_load(&self, op: &Operation, outcome: Result<LoadOutcome>) {
        match outcome {
            Ok(o) if o.unsettled => op.quarantine(o.results),
            Ok(o) => {
                self.finish_buffers(op);
                let status = fold_results(&o.results);
                op.publish(status, Some(o.results));
            }
            Err(_) => {
                self.finish_buffers(op);
                op.publish(TransferStatus::Error, None);
            }
        }
    }

    /// Publish a store (also erases the identities from the storing set).
    pub(super) fn publish_store(&self, op: &Operation, outcome: Result<ObjectResults>) {
        self.finish_buffers(op);
        match outcome {
            Ok(results) => {
                let status = fold_results(&results);
                op.publish(status, Some(results));
            }
            Err(_) => op.publish(TransferStatus::Error, None),
        }
    }

    /// Publish an exists. A canceled batch turns every result into ERROR.
    pub(super) fn publish_exists(&self, op: &Operation, outcome: Result<ObjectResults>) {
        match outcome {
            Err(_) => op.publish(TransferStatus::Error, None),
            Ok(mut results) => {
                if op.is_canceled() {
                    for (_, r) in results.iter_mut() {
                        *r = Default::default();
                    }
                }
                let status = fold_results(&results);
                op.publish(status, Some(results));
            }
        }
    }

    /// Publish a delete. A canceled batch is still published as it ended: the owners were
    /// asked and the results tell what they answered.
    pub(super) fn publish_delete(&self, op: &Operation, outcome: Result<ObjectResults>) {
        match outcome {
            Err(_) => op.publish(TransferStatus::Error, None),
            Ok(results) => {
                let status = fold_results(&results);
                op.publish(status, Some(results));
            }
        }
    }

    /// The table-derived part of the stats.
    pub(super) fn stats(&self) -> AgentStats {
        let t = self.ops.stats();
        AgentStats {
            retained_handles: t.retained,
            in_progress_batches: t.in_progress,
            registered_regions: self.regions.len() as u64,
            direct_quarantined_handles: t.quarantined,
            outstanding_work: self.busy.get() as u64,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::regions::{RegionBackend, RegionItem};
    use crate::g3::types::RegistrationToken;
    use crate::types::{BufferDescriptor, ObjectResult, TerminalStatus};

    struct B;
    impl RegionBackend for B {
        fn register(&mut self, a: u64, _l: u64) -> Result<RegistrationToken> {
            Ok(RegistrationToken { id: a })
        }
        fn deregister(
            &mut self,
            _a: u64,
            _l: u64,
            _r: &crate::agent::regions::Region,
        ) -> Result<()> {
            Ok(())
        }
    }

    const BASE: u64 = 1 << 20;

    fn setup(max_inflight: usize, direct_io: bool, register: bool) -> Admitter {
        let regions = Arc::new(RegionTable::new());
        if register {
            regions
                .register_all(
                    &[RegionItem {
                        address: BASE,
                        length: 1 << 20,
                        numa_node: Some(1),
                    }],
                    &mut B,
                    || Ok(()),
                )
                .unwrap();
        }
        Admitter::new(
            AdmissionConfig { direct_io },
            regions,
            Arc::new(OperationTable::new(max_inflight)),
            BusyCounter::default(),
        )
    }

    fn obj(key: &str, off: u64, len: u64) -> ObjectDescriptor {
        ObjectDescriptor {
            key: key.as_bytes().to_vec(),
            namespace: "ns".into(),
            buffer: Some(BufferDescriptor {
                address: BASE + off,
                length: len,
                device_id: 0,
                numa_node: None,
            }),
            location_hints: vec![],
        }
    }

    fn err<T>(r: Result<T>) -> String {
        match r {
            Ok(_) => panic!("expected error"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn count_and_gates() {
        let a = setup(8, false, true);
        assert_eq!(
            err(a.admit_store(&[])),
            "store requires at least one object"
        );
        assert_eq!(err(a.admit_load(&[])), "load requires at least one object");
        // The count check precedes the replay gate.
        a.set_replaying(true);
        assert_eq!(
            err(a.admit_store(&[])),
            "store requires at least one object"
        );
        assert_eq!(
            err(a.admit_store(&[obj("a", 0, 8)])),
            "Agent is replaying its existing keys"
        );
        assert!(a.admit_exists(&[], false).is_err());
        a.set_replaying(false);
        a.admit_store(&[obj("a", 0, 8)]).unwrap();
    }

    #[test]
    fn batches_larger_than_one_wire_request_are_admitted() {
        let many: Vec<_> = (0..=u16::MAX as u64)
            .map(|i| obj(&format!("k{i}"), i * 8, 8))
            .collect();
        let store = setup(8, false, true).admit_store(&many).unwrap();
        assert_eq!(store.covering.len(), many.len());
        let load = setup(8, false, true).admit_load(&many).unwrap();
        assert_eq!(load.covering.len(), many.len());
        setup(8, false, false).admit_exists(&many, false).unwrap();
    }

    #[test]
    fn object_validation_order() {
        let a = setup(8, false, false);
        let mut o = obj("a", 0, 8);
        o.key.clear();
        assert_eq!(err(a.admit_load(&[o])), "key must contain 1-256 bytes");
        let mut o = obj("a", 0, 8);
        o.namespace = "bad ns".into();
        assert_eq!(
            err(a.admit_load(&[o])),
            "namespace must match [A-Za-z0-9,.:_-]*"
        );
        let mut o = obj("a", 0, 8);
        o.buffer.as_mut().unwrap().device_id = 1;
        assert_eq!(
            err(a.admit_load(&[o])),
            "device_id must be zero for host DRAM"
        );
        let mut o = obj("a", 0, 8);
        o.buffer.as_mut().unwrap().numa_node = Some(0);
        assert_eq!(
            err(a.admit_load(&[o])),
            "numa_node belongs to registered regions, not transfer buffers"
        );
        let mut o = obj("a", 0, 8);
        o.key = vec![0x80];
        assert_eq!(err(a.admit_load(&[o])), "invalid key or namespace");
        assert_eq!(
            err(a.admit_load(&[obj("a", 0, 8), obj("a", 8, 8)])),
            "duplicate identity"
        );
        let mut o = obj("a", 0, 8);
        o.location_hints = vec![String::new()];
        assert_eq!(err(a.admit_load(&[o])), "invalid owner hint");
        let mut o = obj("a", 0, 8);
        o.location_hints = vec!["x".repeat(1025)];
        assert_eq!(err(a.admit_load(&[o])), "invalid owner hint");
        // Valid but nothing registered.
        assert_eq!(
            err(a.admit_load(&[obj("a", 0, 8)])),
            "register_memory must be called before loads"
        );
        assert_eq!(
            err(a.admit_store(&[obj("a", 0, 8)])),
            "register_memory must be called before stores"
        );
    }

    #[test]
    fn delete_rejects_duplicates_and_bad_identities_before_any_work() {
        let a = setup(8, false, false);
        let mut o = obj("a", 0, 8);
        o.buffer = None;
        assert_eq!(
            err(a.admit_delete(&[o.clone(), o.clone()])),
            "duplicate identity"
        );
        let mut empty = o.clone();
        empty.key.clear();
        assert_eq!(err(a.admit_delete(&[empty])), "invalid key or namespace");
        // Nothing was admitted, no memory is needed, an empty batch is already SUCCESS.
        let adm = a.admit_delete(&[o]).unwrap();
        assert_eq!(adm.op.status(), TransferStatus::InProg);
        let e = a.admit_delete(&[]).unwrap();
        assert_eq!(e.op.status(), TransferStatus::Success);
    }

    #[test]
    fn exists_needs_registration_only_for_peers() {
        let a = setup(8, false, false);
        let mut o = obj("a", 0, 8);
        o.buffer = None;
        assert_eq!(
            err(a.admit_exists(&[o.clone()], true)),
            "register_memory must be called before remote operations"
        );
        let adm = a.admit_exists(std::slice::from_ref(&o), false).unwrap();
        assert_eq!(
            a.operations().poll(adm.handle).unwrap(),
            TransferStatus::InProg
        );
        assert_eq!(a.stats().outstanding_work, 1);
        a.publish_exists(
            &adm.op,
            Ok(vec![(
                o.identity(),
                ObjectResult {
                    status: TerminalStatus::NotFound,
                    owner: None,
                },
            )]),
        );
        assert_eq!(a.stats().outstanding_work, 0);
        assert_eq!(
            a.operations().poll(adm.handle).unwrap(),
            TransferStatus::NotFound
        );
        // Empty exists: already SUCCESS, no registration needed, no busy.
        let e = a.admit_exists(&[], false).unwrap();
        assert_eq!(
            a.operations().poll(e.handle).unwrap(),
            TransferStatus::Success
        );
        assert!(a
            .operations()
            .get_results(e.handle)
            .unwrap()
            .objects
            .is_empty());
        assert_eq!(a.stats().outstanding_work, 0);
    }

    #[test]
    fn asks_peers_rules() {
        let mut o = obj("a", 0, 8);
        assert!(!asks_peers(&[o.clone()], "me", false));
        assert!(asks_peers(&[o.clone()], "me", true));
        o.location_hints = vec!["me".into()];
        assert!(!asks_peers(&[o.clone()], "me", true));
        o.location_hints = vec!["me".into(), "other".into()];
        assert!(asks_peers(&[o], "me", false));
    }

    #[test]
    fn canceled_exists_turns_error() {
        let a = setup(8, false, false);
        let o = obj("a", 0, 8);
        let adm = a.admit_exists(std::slice::from_ref(&o), false).unwrap();
        a.operations().cancel(adm.handle).unwrap();
        let ok = ObjectResult {
            status: TerminalStatus::Success,
            owner: Some("x".into()),
        };
        a.publish_exists(&adm.op, Ok(vec![(o.identity(), ok)]));
        let r = a.operations().get_results(adm.handle).unwrap();
        assert_eq!(r.status, TerminalStatus::Error);
        assert_eq!(r.objects[0].1, ObjectResult::default());
    }

    #[test]
    fn buffer_checks() {
        let a = setup(8, false, true);
        // The length is not bounded by the staging slot: local disk I/O uses the caller's
        // buffer itself (the disk's data area is the limit, checked at placement).
        a.admit_load(&[obj("big", 500_000, 65537)]).unwrap();
        a.admit_store(&[obj("big", 700_000, 1 << 18)]).unwrap();
        assert!(err(a.admit_load(&[obj("a", 0, 0)])).starts_with("buffer requires"));
        let mut nb = obj("a", 0, 8);
        nb.buffer = None;
        assert_eq!(err(a.admit_load(&[nb.clone()])), "load requires a buffer");
        assert_eq!(err(a.admit_store(&[nb])), "store requires a buffer");
        assert_eq!(
            err(a.admit_load(&[obj("a", 0, 100), obj("b", 50, 100)])),
            "load buffers must not overlap"
        );
        // Stores may overlap each other within the batch and across batches.
        a.admit_store(&[obj("a", 0, 100), obj("b", 50, 100)])
            .unwrap();
        a.admit_store(&[obj("c", 0, 100)]).unwrap();
        // Outside any region.
        assert_eq!(
            err(a.admit_load(&[obj("z", 4 << 20, 8)])),
            "load buffer must lie within one registered region"
        );
        // Load vs. pending store.
        assert_eq!(
            err(a.admit_load(&[obj("z", 10, 8)])),
            "load buffer overlaps a buffer of a pending store"
        );
    }

    #[test]
    fn direct_io_checks() {
        let a = setup(8, true, true);
        assert_eq!(
            err(a.admit_store(&[obj("a", 1, 4096)])),
            "store buffer address and length must be multiples of 4096 bytes with direct I/O"
        );
        assert_eq!(
            err(a.admit_store(&[obj("a", 0, 100)])),
            "store buffer address and length must be multiples of 4096 bytes with direct I/O"
        );
        assert_eq!(
            err(a.admit_load(&[obj("a", 100, 4096)])),
            "load buffer address must be 4096-byte aligned with direct I/O"
        );
        // Padded ranges overlap: [0,4096) and [4096-aligned..) fine, but 100 pads to 4096.
        a.admit_load(&[obj("a", 0, 100), obj("b", 4096, 4096)])
            .unwrap();
        assert_eq!(
            err(a.admit_load(&[obj("c", 0, 8)])),
            "load buffer overlaps a buffer of a pending load"
        );
    }

    #[test]
    fn storing_set_and_publish() {
        let a = setup(8, false, true);
        let s1 = a.admit_store(&[obj("a", 0, 8)]).unwrap();
        assert_eq!(s1.covering.len(), 1);
        assert_eq!(s1.covering[0].numa_node, Some(1));
        assert_eq!(s1.covering[0].token.id, BASE);
        assert_eq!(a.regions().get(BASE).unwrap().references, 1);
        assert_eq!(
            err(a.admit_store(&[obj("b", 100, 8), obj("a", 200, 8)])),
            "an identity of the batch is being stored"
        );
        // The failed batch leaves nothing behind.
        assert_eq!(a.regions().reservations(), 1);
        assert_eq!(a.stats().retained_handles, 1);
        // Loads of the same identity are fine.
        let l = a.admit_load(&[obj("a", 1000, 8)]).unwrap();
        let ok = ObjectResult {
            status: TerminalStatus::Success,
            owner: Some("me".into()),
        };
        a.publish_store(
            &s1.op,
            Ok(vec![(s1.op.identities()[0].clone(), ok.clone())]),
        );
        assert_eq!(a.regions().get(BASE).unwrap().references, 1);
        assert_eq!(a.stats().in_progress_batches, 1);
        a.admit_store(&[obj("a", 0, 8)]).unwrap(); // storing set cleared
        a.publish_load(
            &l.op,
            Ok(LoadOutcome {
                results: vec![(l.op.identities()[0].clone(), ok)],
                unsettled: false,
            }),
        );
        assert_eq!(
            a.operations().poll(l.handle).unwrap(),
            TransferStatus::Success
        );
        assert_eq!(a.regions().get(BASE).unwrap().references, 1);
        // Task-level failure: ERROR, initial results, reservation freed.
        let s = a.admit_store(&[obj("q", 5000, 8)]).unwrap();
        a.publish_store(&s.op, Err(Error::runtime("boom")));
        let r = a.operations().get_results(s.handle).unwrap();
        assert_eq!(r.status, TerminalStatus::Error);
        assert_eq!(r.objects[0].1, ObjectResult::default());
        a.admit_store(&[obj("q", 5000, 8)]).unwrap();
    }

    #[test]
    fn quarantined_load_keeps_reservation() {
        let a = setup(8, false, true);
        let l = a.admit_load(&[obj("a", 0, 8)]).unwrap();
        a.publish_load(
            &l.op,
            Ok(LoadOutcome {
                results: vec![(l.op.identities()[0].clone(), Default::default())],
                unsettled: true,
            }),
        );
        assert_eq!(
            a.operations().poll(l.handle).unwrap(),
            TransferStatus::InProg
        );
        assert_eq!(a.stats().direct_quarantined_handles, 1);
        assert_eq!(a.stats().outstanding_work, 0);
        assert_eq!(
            err(a.admit_load(&[obj("b", 4, 8)])),
            "load buffer overlaps a buffer of a pending load"
        );
        assert_eq!(
            err(a.admit_store(&[obj("c", 4, 8)])),
            "store buffer overlaps a buffer of a pending load"
        );
        assert_eq!(a.regions().get(BASE).unwrap().references, 1);
    }

    #[test]
    fn failed_admission_rolls_back_load_ranges() {
        let a = setup(1, false, true);
        let first = a.admit_load(&[obj("first", 0, 64)]).unwrap();
        // Capacity is exhausted: the whole batch is refused and reserves nothing.
        assert!(a
            .admit_load(&[obj("b", 100, 8), obj("c", 200, 8), obj("d", 300, 8)])
            .is_err());
        a.publish_load(
            &first.op,
            Ok(LoadOutcome {
                results: vec![(first.op.identities()[0].clone(), Default::default())],
                unsettled: false,
            }),
        );
        a.operations().release(first.handle).unwrap();
        a.admit_load(&[obj("b", 100, 300)]).unwrap();
    }

    #[test]
    fn capacity_closed_abandon() {
        let a = setup(2, false, true);
        let h1 = a.admit_load(&[obj("a", 0, 8)]).unwrap();
        a.admit_store(&[obj("b", 100, 8)]).unwrap();
        // Capacity exhausted rolls back reservation and storing entry.
        assert_eq!(
            err(a.admit_store(&[obj("c", 200, 8)])),
            "handle capacity exhausted"
        );
        assert_eq!(a.regions().reservations(), 2);
        a.publish_load(
            &h1.op,
            Ok(LoadOutcome {
                results: vec![(h1.op.identities()[0].clone(), Default::default())],
                unsettled: false,
            }),
        );
        // Terminal but retained -> still full.
        assert_eq!(
            err(a.admit_store(&[obj("c", 200, 8)])),
            "handle capacity exhausted"
        );
        a.operations().release(h1.handle).unwrap();
        let c = a.admit_store(&[obj("c", 200, 8)]).unwrap();
        a.abandon(&c);
        assert!(a.operations().poll(c.handle).is_err());
        assert_eq!(a.regions().reservations(), 1);
        a.close();
        assert_eq!(err(a.admit_store(&[obj("c", 200, 8)])), "Agent is closed");
        assert_eq!(err(a.admit_load(&[obj("c", 200, 8)])), "Agent is closed");
        // Existing results stay readable after close.
        assert!(a.operations().poll(2).is_ok());
    }
}
