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

/// Counts reply searches and selections past requests waiting for in-flight slots.
#[cfg(feature = "send-queue-diagnostics")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SendQueueDiagnostics {
    /// Blocked requests inspected in searches that found a reply.
    pub blocked_requests_scanned_with_reply: u64,
    /// Blocked requests inspected in searches that found no reply.
    pub blocked_requests_scanned_without_reply: u64,
    /// Replies selected after one or more blocked requests.
    pub bypasses: u64,
    /// Bypasses with at least one entry left behind the selected reply.
    pub middle_removals: u64,
    /// Middle removals with a request behind the selected reply.
    pub middle_removals_with_trailing_requests: u64,
}

/// Moves a batch that fits `budget` into empty, reusable storage. `details`
/// returns the encoded payload length and whether the item needs an in-flight
/// request slot. Replies can pass requests waiting for a slot. Pass the
/// [`OutgoingBatch::budget`](crate::OutgoingBatch::budget) of the batch that
/// will encode the selected items.
pub fn take_send_batch<T>(
    outgoing: &mut VecDeque<T>,
    batch: &mut Vec<T>,
    request_slots: usize,
    budget: SendBudget,
    details: impl Fn(&T) -> (usize, bool),
) {
    take_send_batch_inner(
        outgoing,
        batch,
        request_slots,
        budget,
        details,
        #[cfg(feature = "send-queue-diagnostics")]
        0,
        #[cfg(feature = "send-queue-diagnostics")]
        None,
    );
}

/// Like [`take_send_batch`], also recording reply searches and bypasses in `diagnostics`.
/// Pass the number of request entries currently in `outgoing` as `queued_requests`.
#[cfg(feature = "send-queue-diagnostics")]
pub fn take_send_batch_with_diagnostics<T>(
    outgoing: &mut VecDeque<T>,
    batch: &mut Vec<T>,
    request_slots: usize,
    budget: SendBudget,
    details: impl Fn(&T) -> (usize, bool),
    queued_requests: usize,
    diagnostics: &mut SendQueueDiagnostics,
) {
    take_send_batch_inner(
        outgoing,
        batch,
        request_slots,
        budget,
        details,
        queued_requests,
        Some(diagnostics),
    );
}

#[inline]
fn take_send_batch_inner<T>(
    outgoing: &mut VecDeque<T>,
    batch: &mut Vec<T>,
    mut request_slots: usize,
    mut budget: SendBudget,
    details: impl Fn(&T) -> (usize, bool),
    #[cfg(feature = "send-queue-diagnostics")] mut queued_requests: usize,
    #[cfg(feature = "send-queue-diagnostics")] mut diagnostics: Option<&mut SendQueueDiagnostics>,
) {
    assert!(batch.is_empty(), "the previous send batch must be drained");
    let mut index = 0;
    while !budget.is_exhausted() {
        if request_slots == 0 {
            let skip = outgoing
                .iter()
                .skip(index)
                .position(|item| !details(item).1);
            #[cfg(feature = "send-queue-diagnostics")]
            if let Some(diagnostics) = diagnostics.as_deref_mut() {
                match skip {
                    Some(skip) => diagnostics.blocked_requests_scanned_with_reply += skip as u64,
                    None => {
                        diagnostics.blocked_requests_scanned_without_reply +=
                            (outgoing.len() - index) as u64;
                    }
                }
            }
            let Some(skip) = skip else {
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
        #[cfg(feature = "send-queue-diagnostics")]
        if let Some(diagnostics) = diagnostics.as_deref_mut() {
            if index > 0 {
                diagnostics.bypasses += 1;
                if index < outgoing.len() {
                    diagnostics.middle_removals += 1;
                    // The prefix consists entirely of blocked requests.
                    if queued_requests > index {
                        diagnostics.middle_removals_with_trailing_requests += 1;
                    }
                }
            }
            queued_requests -= usize::from(request);
        }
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

    #[cfg(feature = "send-queue-diagnostics")]
    #[test]
    fn diagnostics_distinguish_tail_removal_and_middle_removals() {
        let mut queued = VecDeque::from([
            (1, true),
            (2, true),
            (3, false),
            (4, true),
            (5, false),
            (6, false),
        ]);
        let mut batch = Vec::new();
        let mut diagnostics = SendQueueDiagnostics::default();
        take_send_batch_with_diagnostics(
            &mut queued,
            &mut batch,
            1,
            budget(64, DEFAULT_SEND_BATCH_FRAMES),
            |&(_, request)| (1, request),
            3,
            &mut diagnostics,
        );
        assert_eq!(batch, [(1, true), (3, false), (5, false), (6, false)]);
        assert_eq!(queued, [(2, true), (4, true)]);
        assert_eq!(
            diagnostics,
            SendQueueDiagnostics {
                blocked_requests_scanned_with_reply: 2,
                blocked_requests_scanned_without_reply: 0,
                bypasses: 3,
                middle_removals: 2,
                middle_removals_with_trailing_requests: 1,
            }
        );

        batch.clear();
        take_send_batch_with_diagnostics(
            &mut queued,
            &mut batch,
            0,
            budget(64, DEFAULT_SEND_BATCH_FRAMES),
            |&(_, request)| (1, request),
            2,
            &mut diagnostics,
        );
        assert!(batch.is_empty());
        assert_eq!(queued, [(2, true), (4, true)]);
        assert_eq!(diagnostics.blocked_requests_scanned_with_reply, 2);
        assert_eq!(diagnostics.blocked_requests_scanned_without_reply, 2);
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
