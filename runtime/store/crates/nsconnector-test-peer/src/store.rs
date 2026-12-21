// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Retained occupancies for the separate test peer. No allocator, Manager or NIXL.
//! New writes always get fresh bytes; old read grants remain pinned independently.
use crate::event;
use nixl_store_ipc::{
    SealedMemfd, SharedMapping,
    completion::*,
    session::{Request, RequestItem},
};
use nixl_store_types::{api::PlacementDescriptor, internal::*};
use std::collections::{HashMap, VecDeque};
#[derive(Clone, Copy)]
struct Occupancy {
    region: usize,
    offset: u64,
    length: u64,
    serial: u64,
}
struct Grant {
    item: RequestItem,
    accepted: Accepted,
    occupancy: Occupancy,
    cancelled: bool,
}
struct CopyItem {
    item: RequestItem,
    occupancy: Occupancy,
    cancelled: bool,
}
pub struct Store {
    regions: Vec<IpcRegionInfo>,
    memory: Vec<SharedMapping>,
    next: Vec<u64>,
    serial: u64,
    values: HashMap<Vec<u8>, Occupancy>,
    mutations: HashMap<Vec<u8>, u64>,
    delayed: VecDeque<Grant>,
    waiting: Outstanding<WaitingCopy>,
    copies: Vec<Option<CopyItem>>,
    scenario: String,
    reversed: bool,
    pinned: bool,
    raw: Option<crate::faults::RawGrant>,
    terminals: VecDeque<(CopySucceeded, CopyItem)>,
    held_failed: VecDeque<(CopyNotSucceeded, CopyItem)>,
}
impl Store {
    pub fn new(regions: &[(IpcRegionInfo, SealedMemfd)], capacity: u32, scenario: &str) -> Self {
        let mut store = Self {
            regions: regions.iter().map(|(info, _)| *info).collect(),
            memory: regions.iter().map(|(_, fd)| fd.map().unwrap()).collect(),
            next: vec![0; regions.len()],
            serial: 0,
            values: HashMap::new(),
            mutations: HashMap::new(),
            delayed: VecDeque::new(),
            waiting: Outstanding::new(capacity),
            copies: (0..capacity).map(|_| None).collect(),
            scenario: scenario.into(),
            reversed: false,
            pinned: false,
            raw: None,
            terminals: VecDeque::new(),
            held_failed: VecDeque::new(),
        };
        let seed = store.allocate(1, 4).unwrap();
        // SAFETY: private fresh occupancy, not exposed to any connector yet.
        unsafe {
            store.memory[1]
                .as_ptr()
                .add(seed.offset as usize)
                .copy_from_nonoverlapping([0_u8, 255, 2, 3].as_ptr(), 4);
        }
        store.values.insert(b"seed".to_vec(), seed);
        store
    }
    fn allocate(&mut self, region: usize, length: u64) -> Option<Occupancy> {
        let offset = self.next[region];
        let end = offset.checked_add(length)?;
        if length == 0 || end > self.regions[region].length() {
            return None;
        }
        self.next[region] = end.checked_add(63)? & !63;
        self.serial += 1;
        Some(Occupancy {
            region,
            offset,
            length,
            serial: self.serial,
        })
    }
    fn early(
        &mut self,
        records: &mut PeerRecords,
        item: RequestItem,
        accepted: Accepted,
        terminal: EarlyTerminal,
    ) {
        records.complete_without_buffer(accepted, terminal).unwrap();
        event(format_args!("DONE {}", item.operation.get()));
    }
    pub fn accept(&mut self, records: &mut PeerRecords, item: RequestItem, accepted: Accepted) {
        let operation = item.operation.get();
        match item.request {
            Request::SizeQuery => {
                let terminal = self.values.get(&item.key).map_or(
                    EarlyTerminal::ResolveRefusal(RefusalDetail::MissingKey),
                    |value| EarlyTerminal::Success(CompletionMetadata::Length(value.length)),
                );
                self.early(records, item, accepted, terminal);
            }
            Request::Clear => {
                let existed = self.values.remove(&item.key).is_some()
                    | self.mutations.remove(&item.key).is_some();
                for copy in self.copies.iter_mut().flatten() {
                    if copy.item.key == item.key
                        && matches!(copy.item.request, Request::Put(_) | Request::Upsert(_))
                    {
                        copy.cancelled = true;
                    }
                }
                for (_, copy) in &mut self.terminals {
                    if copy.item.key == item.key
                        && matches!(copy.item.request, Request::Put(_) | Request::Upsert(_))
                    {
                        copy.cancelled = true;
                    }
                }
                for copy in &mut self.delayed {
                    if copy.item.key == item.key
                        && matches!(copy.item.request, Request::Put(_) | Request::Upsert(_))
                    {
                        copy.cancelled = true;
                    }
                }
                self.early(
                    records,
                    item,
                    accepted,
                    if existed {
                        EarlyTerminal::Success(CompletionMetadata::None)
                    } else {
                        EarlyTerminal::ResolveRefusal(RefusalDetail::MissingKey)
                    },
                );
            }
            Request::Put(args) | Request::Upsert(args) => {
                if self.scenario == "reject-vram"
                    && args.device == nixl_store_ipc::session::WireDevice::Vram
                {
                    self.early(
                        records,
                        item,
                        accepted,
                        EarlyTerminal::ResolveRefusal(RefusalDetail::UnsupportedDevice),
                    );
                    return;
                }
                if self.mutations.contains_key(&item.key) {
                    self.early(records, item, accepted, EarlyTerminal::MutationContention);
                    return;
                }
                if matches!(item.request, Request::Put(_)) && self.values.contains_key(&item.key) {
                    self.early(
                        records,
                        item,
                        accepted,
                        EarlyTerminal::ResolveRefusal(RefusalDetail::KeyAlreadyBound),
                    );
                    return;
                }
                let region = if matches!(item.request, Request::Put(_)) {
                    0
                } else {
                    1
                };
                let Some(occupancy) = self.allocate(region, args.length) else {
                    self.early(
                        records,
                        item,
                        accepted,
                        EarlyTerminal::ResolveRefusal(RefusalDetail::InsufficientCapacity),
                    );
                    return;
                };
                self.mutations.insert(item.key.clone(), operation);
                let grant = Grant {
                    item,
                    accepted,
                    occupancy,
                    cancelled: false,
                };
                if ["batch-order", "batch-shutdown"].contains(&self.scenario.as_str()) {
                    self.delayed.push_back(grant);
                } else if self.scenario == "reverse-copies" && !self.reversed {
                    self.reversed = true;
                    self.delayed.push_back(grant);
                } else {
                    self.publish(records, grant);
                }
            }
            Request::Get(args) => {
                if self.scenario == "reject-vram"
                    && args.device == nixl_store_ipc::session::WireDevice::Vram
                {
                    self.early(
                        records,
                        item,
                        accepted,
                        EarlyTerminal::ResolveRefusal(RefusalDetail::UnsupportedDevice),
                    );
                    return;
                }
                let Some(occupancy) = self.values.get(&item.key).copied() else {
                    self.early(
                        records,
                        item,
                        accepted,
                        EarlyTerminal::ResolveRefusal(RefusalDetail::MissingKey),
                    );
                    return;
                };
                if occupancy.length > args.length
                    && !self.scenario.starts_with("bad-")
                    && self.scenario != "oversized-get"
                {
                    self.early(
                        records,
                        item,
                        accepted,
                        EarlyTerminal::ResolveRefusal(RefusalDetail::BufferTooSmall),
                    );
                    return;
                }
                let grant = Grant {
                    item,
                    accepted,
                    occupancy,
                    cancelled: false,
                };
                if self.scenario == "pin-read" && !self.pinned {
                    self.pinned = true;
                    event(format_args!("PIN {operation}"));
                    self.delayed.push_back(grant);
                } else {
                    self.publish(records, grant);
                }
            }
        }
    }
    fn publish(&mut self, records: &mut PeerRecords, grant: Grant) {
        let occupancy = grant.occupancy;
        let index = grant.item.record;
        let operation = grant.item.operation.get();
        let region = self.regions[occupancy.region];
        let mut length = occupancy.length;
        if self.scenario == "short-write-grant" && grant.item.key == b"short" {
            length -= 1;
        }
        let mut reference = IpcBufferRef::new(
            region.region_id(),
            occupancy.offset,
            length,
            region.pool_epoch(),
        );
        if self.scenario == "bad-region" {
            reference = IpcBufferRef::new(
                RegionId::new(999),
                occupancy.offset,
                length,
                region.pool_epoch(),
            );
        }
        if self.scenario == "bad-epoch" {
            reference = IpcBufferRef::new(
                region.region_id(),
                occupancy.offset,
                length,
                PoolEpoch::new(999),
            );
        }
        if self.scenario == "bad-range" {
            reference = IpcBufferRef::new(
                region.region_id(),
                region.length() - 1,
                length,
                region.pool_epoch(),
            );
        }
        if self.scenario == "bad-overflow" {
            reference = IpcBufferRef::new(
                region.region_id(),
                u64::MAX - 1,
                length,
                region.pool_epoch(),
            );
        }
        let mut buffer = BufferGrant {
            reference,
            direction: if matches!(grant.item.request, Request::Get(_)) {
                BufferDirection::FromStore
            } else {
                BufferDirection::ToStore
            },
        };
        if ["bad-direction", "bad-overflow"].contains(&self.scenario.as_str()) {
            if self.scenario == "bad-direction" {
                buffer.direction = BufferDirection::ToStore;
            }
            self.raw =
                Some(crate::faults::publish_bad_grant(records, grant.accepted, buffer).unwrap());
            event(format_args!(
                "GRANT {operation} {}",
                region.region_id().get()
            ));
            return;
        }
        let waiting = records.publish_buffer(grant.accepted, buffer).unwrap();
        self.copies[index.get() as usize] = Some(CopyItem {
            item: grant.item,
            occupancy,
            cancelled: grant.cancelled,
        });
        event(format_args!(
            "GRANT {operation} {}",
            region.region_id().get()
        ));
        self.park(records, waiting);
    }
    pub fn release_operation(&mut self, records: &mut PeerRecords, operation: u64) {
        let index = self
            .delayed
            .iter()
            .position(|grant| grant.item.operation.get() == operation)
            .expect("delayed operation");
        let grant = self.delayed.remove(index).unwrap();
        self.publish(records, grant);
    }
    pub fn finish_operation(&mut self, records: &mut PeerRecords, operation: u64) {
        let index = self
            .terminals
            .iter()
            .position(|(_, copy)| copy.item.operation.get() == operation)
            .expect("copied operation");
        let (token, copy) = self.terminals.remove(index).unwrap();
        self.complete(records, token, copy);
    }
    pub fn release(&mut self, records: &mut PeerRecords) {
        if let Some(grant) = self.delayed.pop_front() {
            self.publish(records, grant);
        }
    }
    pub fn inspect_pending(&mut self, records: &mut PeerRecords) -> bool {
        let tokens: Vec<_> = self.waiting.drain().collect();
        for token in tokens {
            self.poll(records, token);
        }
        self.has_pending()
    }
    pub fn has_pending(&self) -> bool {
        !self.delayed.is_empty()
            || self.copies.iter().any(Option::is_some)
            || self.raw.is_some()
            || !self.terminals.is_empty()
            || !self.held_failed.is_empty()
    }
    fn park(&mut self, records: &mut PeerRecords, token: WaitingCopy) {
        if let Some(token) = self.waiting.park(token).unwrap() {
            self.poll(records, token);
        }
    }
    pub fn progress(&mut self, records: &mut PeerRecords) {
        if self.raw.as_ref().is_some_and(|raw| raw.poll_not_started()) {
            self.raw = None;
        }
        let mut ready = Vec::new();
        let _ = records.take_ready(&mut ready, 64).unwrap();
        for index in ready {
            if let Some(token) = self.waiting.take(index) {
                self.poll(records, token);
            }
        }
    }
    pub fn finish(&mut self, records: &mut PeerRecords) {
        let (token, copy) = self.terminals.pop_front().expect("held copied operation");
        self.complete(records, token, copy);
    }
    pub fn unhinted(&mut self, records: &mut PeerRecords) {
        let (token, copy) = self.terminals.pop_front().expect("held copied GET");
        assert!(matches!(copy.item.request, Request::Get(_)));
        crate::faults::complete_unhinted_get(records, token, copy.occupancy.length).unwrap();
        event("UNHINTED");
    }
    fn complete(&mut self, records: &mut PeerRecords, token: CopySucceeded, copy: CopyItem) {
        let operation = copy.item.operation.get();
        let terminal = if copy.cancelled {
            StoreTerminal::Cancelled
        } else if self.scenario == "reject-upsert"
            && matches!(copy.item.request, Request::Upsert(_))
        {
            StoreTerminal::CommitRejected(CommitDetail::BackendFailure)
        } else if matches!(copy.item.request, Request::Get(_)) {
            StoreTerminal::Success(CompletionMetadata::Length(copy.occupancy.length))
        } else {
            self.values.insert(copy.item.key.clone(), copy.occupancy);
            let occupancy = copy.occupancy;
            StoreTerminal::Success(CompletionMetadata::Placement(PlacementDescriptor::new(
                SlotRef::new(
                    SegmentRef::new(
                        PeerId::new(1),
                        SegmentId::try_new(
                            occupancy.region as u64 + 1,
                            AllocationAuthority::NsClient,
                        )
                        .unwrap(),
                    ),
                    PoolEpoch::INITIAL,
                    AllocationSerial::new(occupancy.serial),
                ),
                occupancy.offset,
                occupancy.length,
            )))
        };
        if self.mutations.get(&copy.item.key) == Some(&operation) {
            self.mutations.remove(&copy.item.key);
        }
        records.complete(token, terminal).unwrap();
        event(format_args!("DONE {operation}"));
    }
    fn poll(&mut self, records: &mut PeerRecords, token: WaitingCopy) {
        let index = token.assignment().index;
        match records.poll_copy(token).unwrap() {
            CopyPoll::Waiting(token) => self.park(records, token),
            CopyPoll::Succeeded(token) => {
                let copy = self.copies[index.get() as usize].take().unwrap();
                event(format_args!("COPY {} Success", copy.item.operation.get()));
                if ["after-copy", "unhinted-get", "batch-order"].contains(&self.scenario.as_str()) {
                    self.terminals.push_back((token, copy));
                } else {
                    self.complete(records, token, copy);
                }
            }
            CopyPoll::NotSucceeded(token) => {
                let copy = self.copies[index.get() as usize].take().unwrap();
                let operation = copy.item.operation.get();
                event(format_args!("COPY {operation} {:?}", token.outcome()));
                if self.mutations.get(&copy.item.key) == Some(&operation) {
                    self.mutations.remove(&copy.item.key);
                }
                if self.scenario == "hold-failed-copy" {
                    self.held_failed.push_back((token, copy));
                } else {
                    records.release(token).unwrap();
                    event(format_args!("DONE {operation}"));
                }
            }
        }
    }
}
