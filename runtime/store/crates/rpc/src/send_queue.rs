// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;

use crate::FRAME_HEADER_BYTES;

/// Remaining room in an [`OutgoingBatch`](crate::OutgoingBatch).
///
/// [`take_send_batch`] and [`OutgoingBatch::append`](crate::OutgoingBatch::append)
/// use this budget to enforce the same byte and frame count limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SendBudget {
    bytes: usize,
    frames: usize,
    empty: bool,
}

impl SendBudget {
    pub(crate) fn new(bytes: usize, frames: usize, empty: bool) -> Self {
        Self {
            bytes,
            frames,
            empty,
        }
    }

    /// Whether no further frame can be admitted.
    pub fn is_exhausted(&self) -> bool {
        self.frames == 0 || (!self.empty && self.bytes < FRAME_HEADER_BYTES)
    }

    /// Reserves room for one frame with this payload length, header included.
    /// A frame larger than the remaining bytes is admitted only into an empty
    /// batch, which it then fills.
    pub fn admit(&mut self, payload_bytes: usize) -> bool {
        let frame_bytes = payload_bytes.saturating_add(FRAME_HEADER_BYTES);
        if self.frames == 0 || (!self.empty && frame_bytes > self.bytes) {
            return false;
        }
        self.frames -= 1;
        self.bytes = self.bytes.saturating_sub(frame_bytes);
        self.empty = false;
        true
    }
}

/// Moves a batch that fits `budget` into empty, reusable storage. `details`
/// returns the encoded payload length and whether the item needs an in-flight
/// request slot. Replies can pass requests waiting for a slot. Pass the
/// [`OutgoingBatch::budget`](crate::OutgoingBatch::budget) of the batch that
/// will encode the selected items.
pub fn take_send_batch<T>(
    outgoing: &mut VecDeque<T>,
    batch: &mut Vec<T>,
    mut request_slots: usize,
    mut budget: SendBudget,
    details: impl Fn(&T) -> (usize, bool),
) {
    assert!(batch.is_empty(), "the previous send batch must be drained");
    let mut index = 0;
    while !budget.is_exhausted() {
        if request_slots == 0 {
            let Some(skip) = outgoing
                .iter()
                .skip(index)
                .position(|item| !details(item).1)
            else {
                break;
            };
            index += skip;
        }
        let Some(item) = outgoing.get(index) else {
            break;
        };
        let (payload_bytes, request) = details(item);
        if !budget.admit(payload_bytes) {
            break;
        }
        batch.push(outgoing.remove(index).expect("selected outgoing item"));
        request_slots -= usize::from(request);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DEFAULT_SEND_BATCH_BYTES, DEFAULT_SEND_BATCH_FRAMES, OutgoingBatch};

    fn budget(bytes: usize, frames: usize) -> SendBudget {
        OutgoingBatch::<()>::new(bytes, frames).budget()
    }

    #[test]
    fn keeps_fifo_and_bypasses_only_requests_without_a_slot() {
        let mut queued = VecDeque::from([(1, true), (2, true), (3, false), (4, true), (5, false)]);
        let mut batch = Vec::new();
        take_send_batch(
            &mut queued,
            &mut batch,
            1,
            budget(64, DEFAULT_SEND_BATCH_FRAMES),
            |&(_, request)| (1, request),
        );
        assert_eq!(batch, [(1, true), (3, false), (5, false)]);
        assert_eq!(queued, [(2, true), (4, true)]);

        batch.clear();
        take_send_batch(
            &mut queued,
            &mut batch,
            0,
            budget(64, DEFAULT_SEND_BATCH_FRAMES),
            |&(_, request)| (1, request),
        );
        assert!(batch.is_empty());
        assert_eq!(queued, [(2, true), (4, true)]);
    }

    #[test]
    fn bounds_batches_and_keeps_an_oversized_frame_in_order() {
        let capacity = 32;
        let fitting = capacity / 2 - FRAME_HEADER_BYTES;
        let larger = fitting + 1;
        let mut queued = VecDeque::from([fitting, larger, capacity, 1]);
        let mut batch = Vec::new();
        for expected in [fitting, larger, capacity] {
            batch.clear();
            take_send_batch(
                &mut queued,
                &mut batch,
                0,
                budget(capacity, DEFAULT_SEND_BATCH_FRAMES),
                |&bytes| (bytes, false),
            );
            assert_eq!(batch, [expected]);
        }
        assert_eq!(queued, [1]);

        batch.clear();
        let frame_capacity = 3;
        queued.resize(frame_capacity + 1, 1);
        take_send_batch(
            &mut queued,
            &mut batch,
            0,
            budget(DEFAULT_SEND_BATCH_BYTES, frame_capacity),
            |&bytes| (bytes, false),
        );
        assert_eq!(batch.len(), frame_capacity);
        assert_eq!(queued, [1]);
    }

    #[test]
    fn nonempty_batch_requires_room_for_another_header() {
        let cases = [(FRAME_HEADER_BYTES - 1, true), (FRAME_HEADER_BYTES, false)];
        for (remaining, exhausted) in cases {
            let mut budget = budget(FRAME_HEADER_BYTES + remaining, 2);
            assert!(budget.admit(0));
            assert_eq!(budget.is_exhausted(), exhausted);
            assert_eq!(budget.admit(0), !exhausted);
        }
    }

    #[test]
    fn budget_admits_an_oversized_frame_only_into_an_empty_batch() {
        let mut empty = budget(8, 4);
        assert!(!empty.is_exhausted());
        assert!(empty.admit(64));
        assert!(empty.is_exhausted());
        assert!(!empty.admit(0));

        let mut partial = budget(8, 4);
        assert!(partial.admit(0));
        assert!(!partial.admit(1));
        assert!(partial.admit(0));
        assert!(partial.is_exhausted());

        let mut zero = budget(0, 1);
        assert!(!zero.is_exhausted());
        assert!(zero.admit(0));
        assert!(zero.is_exhausted());
    }
}
