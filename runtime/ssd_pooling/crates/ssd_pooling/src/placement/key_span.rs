// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Attributes of the per-object `key.load` / `key.store` spans.

use crate::telemetry::{attr, key_label, Attrs};
use crate::types::ObjectDescriptor;

/// The attributes of the `key.load` and `key.store` span of an object with a buffer.
pub(crate) fn key_span_attributes(object: &ObjectDescriptor) -> Attrs {
    vec![
        attr("ns", object.namespace.as_str()),
        attr("key", key_label(&object.key)),
        attr("bytes", object.buffer.map_or(0, |b| b.length)),
    ]
}
