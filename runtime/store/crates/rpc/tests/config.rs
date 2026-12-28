// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_rpc::{
    ConfigError, DEFAULT_READ_AHEAD_BYTES, DEFAULT_SEND_BATCH_BYTES,
    derived_outgoing_queue_capacity, read_ahead_capacity, send_batch_capacity,
};

#[test]
fn outgoing_capacity_covers_both_request_credits_and_peer_replies() {
    for (credits, window, expected) in [(256, 256, 512), (3, 7, 10), (7, 3, 10)] {
        assert_eq!(
            derived_outgoing_queue_capacity(credits, window),
            Ok(expected)
        );
    }
}

#[test]
fn capacity_calculation_leaves_component_validation_to_the_endpoint() {
    for (credits, window, expected) in [(0, 0, 0), (0, 7, 7), (7, 0, 7)] {
        assert_eq!(
            derived_outgoing_queue_capacity(credits, window),
            Ok(expected)
        );
    }
}

#[test]
fn outgoing_capacity_checks_the_usize_boundary_without_wrapping() {
    assert_eq!(
        derived_outgoing_queue_capacity(usize::MAX - 1, 1),
        Ok(usize::MAX)
    );
    for (credits, window) in [(usize::MAX, 1), (1, usize::MAX), (usize::MAX, usize::MAX)] {
        assert_eq!(
            derived_outgoing_queue_capacity(credits, window),
            Err(ConfigError::OutgoingQueueCapacityOutOfRange)
        );
    }
}

#[test]
fn read_ahead_capacity_fits_at_least_the_frame_header() {
    for (requested, expected) in [(1, 4), (3, 4), (4, 4), (5, 5), (32_769, 32_769)] {
        assert_eq!(read_ahead_capacity(requested), Ok(expected));
    }
    assert_eq!(
        read_ahead_capacity(0),
        Err(ConfigError::Zero {
            field: "read_ahead_bytes",
        })
    );
}

#[test]
fn read_ahead_default_is_32_kib() {
    assert_eq!(DEFAULT_READ_AHEAD_BYTES, 32 * 1024);
    assert_eq!(
        read_ahead_capacity(DEFAULT_READ_AHEAD_BYTES),
        Ok(DEFAULT_READ_AHEAD_BYTES)
    );
}

#[test]
fn read_ahead_capacity_rejects_sizes_that_do_not_fit_in_a_slice() {
    let limit = isize::MAX as usize;
    assert_eq!(read_ahead_capacity(limit), Ok(limit));
    for invalid in [limit + 1, usize::MAX] {
        assert_eq!(
            read_ahead_capacity(invalid),
            Err(ConfigError::ReadAheadCapacityOutOfRange)
        );
    }
}

#[test]
fn send_batch_capacity_normalizes_the_header_and_checks_slice_bounds() {
    assert_eq!(DEFAULT_SEND_BATCH_BYTES, 32 * 1024);
    for (requested, expected) in [(1, 4), (4, 4), (49_152, 49_152)] {
        assert_eq!(send_batch_capacity(requested), Ok(expected));
    }
    assert_eq!(
        send_batch_capacity(0),
        Err(ConfigError::Zero {
            field: "send_batch_bytes",
        })
    );
    let limit = isize::MAX as usize;
    assert_eq!(send_batch_capacity(limit), Ok(limit));
    assert_eq!(
        send_batch_capacity(limit + 1),
        Err(ConfigError::SendBatchCapacityOutOfRange)
    );
}
