// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::{
    ItemResult, LocalFailure, Options, buffer::CallerMemory, operation::item_result,
    result::ResultState,
};
use nixl_store_ipc::session::{MAX_PAYLOAD, Request, RequestItem, Requests};
use nixl_store_types::internal::{Assignment, IpcOperationId, RecordIndex};
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

/// Whole-call refusal is Err; accepted calls retain one outcome per original input.
pub type BatchResult = Result<Vec<ItemResult>, LocalFailure>;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchKind {
    Put,
    Upsert,
    Get,
    SizeQuery,
    Clear,
}
/// Raw caller memory, with the same lifetime promises as the single-item submits.
/// context retains execution storage; it does not extend a borrowed buffer's life.
pub struct BatchBuffer {
    pub address: *mut u8,
    pub length: usize,
    pub device: nixl_store_types::api::MemoryType,
    pub context: Arc<dyn Send + Sync>,
}
pub(crate) enum Reply {
    Single(Arc<ResultState<ItemResult>>, Request),
    Many(Arc<ResultState<BatchResult>>),
}
impl Reply {
    pub fn publish(self, mut items: Vec<ItemResult>) {
        match self {
            Self::Single(state, _) => state.publish(items.pop().expect("single item")),
            Self::Many(state) => state.publish(Ok(items)),
        }
    }
    pub fn fail(self, error: LocalFailure) {
        match self {
            Self::Single(state, request) => state.publish(item_result(
                request,
                ItemResult::Local(error),
                crate::GetDisposition::Unchanged,
            )),
            Self::Many(state) => state.publish(Err(error)),
        }
    }
}
pub(crate) struct Input {
    pub request: Request,
    pub memory: Option<CallerMemory>,
    pub invalid: Option<LocalFailure>,
}
pub(crate) struct Item {
    pub input: usize,
    pub wire: RequestItem,
    pub memory: Option<CallerMemory>,
}
pub(crate) struct Slice {
    // Reserved local identity; no behavioral consumer and never sent on wire.
    pub index: usize,
    pub items: Vec<Item>,
}
pub(crate) struct Submission {
    // Reserved local identity; results route through shared CallState + input.
    pub id: u64,
    pub slices: VecDeque<Slice>,
    pub results: Vec<Option<ItemResult>>,
    pub reply: Reply,
    pub since: Instant,
}
/// Full validation precedes the first reservation, including duplicates in later slices.
pub(crate) fn plan(
    keys: &[&[u8]],
    inputs: Vec<Input>,
    reply: Reply,
    options: &Options,
    capacity: usize,
    owner: usize,
) -> Submission {
    let mut counts = HashMap::new();
    for &key in keys {
        if key.len() <= options.maximum_key_length && key.len() <= MAX_PAYLOAD as usize {
            *counts.entry(key).or_insert(0usize) += 1;
        }
    }
    let mut results = vec![None; keys.len()];
    let mut slices = VecDeque::new();
    let mut current = Vec::new();
    let mut bytes = 0usize;
    let limit = (capacity / 2).max(1).min(options.microbatch_items);
    let encoded_limit = options.microbatch_encoded_bytes.min(MAX_PAYLOAD as usize);
    for (input, (&key, mut data)) in keys.iter().zip(inputs).enumerate() {
        let invalid = if key.len() > options.maximum_key_length || key.len() > MAX_PAYLOAD as usize
        {
            Some(LocalFailure::InvalidInput)
        } else if counts[key] > 1 {
            Some(LocalFailure::DuplicateKey)
        } else {
            data.invalid
        };
        let fail = |error| {
            item_result(
                data.request,
                ItemResult::Local(error),
                crate::GetDisposition::Unchanged,
            )
        };
        if let Some(error) = invalid {
            results[input] = Some(fail(error));
            crate::copy::discard(owner, data.memory.take());
            continue;
        }
        let item = Item {
            input,
            wire: RequestItem {
                operation: IpcOperationId::new(Assignment::MAX_OPERATION),
                record: RecordIndex::new(u32::MAX),
                key: key.to_vec(),
                request: data.request,
            },
            memory: data.memory.take(),
        };
        // Assignment replaces these maximum-width identities at dispatch.
        // Measure the item once; adding it to a slice only measures its prefix.
        let size = item.wire.encoded_length().unwrap_or(usize::MAX);
        if Requests::payload_length(1, size).is_none_or(|length| length > encoded_limit) {
            results[input] = Some(fail(LocalFailure::InvalidInput));
            crate::copy::discard(owner, item.memory);
            continue;
        }
        let combined = bytes
            .checked_add(size)
            .and_then(|sum| Requests::payload_length(current.len().checked_add(1)?, sum));
        if !current.is_empty()
            && (current.len() == limit || combined.is_none_or(|length| length > encoded_limit))
        {
            slices.push_back(Slice {
                index: slices.len(),
                items: std::mem::take(&mut current),
            });
            bytes = 0;
        }
        bytes = bytes
            .checked_add(size)
            .expect("validated item and bounded aggregate");
        current.push(item);
    }
    if !current.is_empty() {
        slices.push_back(Slice {
            index: slices.len(),
            items: current,
        });
    }
    Submission {
        id: 0,
        slices,
        results,
        reply,
        since: Instant::now(),
    }
}
struct CallState {
    // Retain the reserved local call identity; it does not route completions.
    _id: u64,
    results: Vec<Option<ItemResult>>,
    remaining: usize,
    reply: Option<Reply>,
    active: bool,
}
pub(crate) struct Call {
    pub slices: VecDeque<Slice>,
    pub since: Instant,
    state: Rc<RefCell<CallState>>,
}
pub(crate) struct Slot {
    state: Rc<RefCell<CallState>>,
    input: usize,
    // Reserved local slice identity; state + input route the result.
    _microbatch: usize,
}
pub(crate) struct Finished {
    pub reply: Reply,
    pub items: Vec<ItemResult>,
    pub was_active: bool,
}
impl Call {
    pub fn new(submission: Submission) -> Self {
        Self {
            slices: submission.slices,
            since: submission.since,
            state: Rc::new(RefCell::new(CallState {
                _id: submission.id,
                remaining: submission.results.iter().filter(|r| r.is_none()).count(),
                results: submission.results,
                reply: Some(submission.reply),
                active: false,
            })),
        }
    }
    pub fn active(&self) -> bool {
        self.state.borrow().active
    }
    pub fn activate(&self) -> bool {
        let mut state = self.state.borrow_mut();
        !std::mem::replace(&mut state.active, true)
    }
    pub fn slot(&self, input: usize, microbatch: usize) -> Slot {
        Slot {
            state: self.state.clone(),
            input,
            _microbatch: microbatch,
        }
    }
}
impl Slot {
    pub fn complete(self, result: ItemResult) -> Option<Finished> {
        let mut state = self.state.borrow_mut();
        assert!(
            state.results[self.input].replace(result).is_none(),
            "one result per input"
        );
        state.remaining -= 1;
        if state.remaining != 0 {
            return None;
        }
        Some(Finished {
            reply: state.reply.take().expect("one publication per call"),
            items: std::mem::take(&mut state.results)
                .into_iter()
                .map(|r| r.expect("all items settled"))
                .collect(),
            was_active: state.active,
        })
    }
}
