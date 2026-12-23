// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Wire codec for `nixl-sys` descriptor lists.
//!
//! This module replaces the previously used `bincode` 1.x serializer with
//! `wincode` 0.6. `wincode`'s default wire format is byte-for-byte identical to
//! `bincode` 1.x for the shapes used here: little endian, fixed-width integers,
//! `u64` length prefixes, `u32` enum tags, and `usize` encoded as `u64`. Existing
//! on-the-wire buffers therefore stay readable and mixed-version deployments keep
//! interoperating, while the unmaintained `bincode` dependency
//! (`RUSTSEC-2025-0141`, no patched release) is removed.
//!
//! Bound each sequence by its actual wire payload before wincode allocates.
//! This preserves legacy lists larger than a fixed byte budget. The remaining
//! allocation ceiling is Rust's maximum object size.

use wincode::{config::Configuration, ReadError};

type WireConfig = Configuration<true, { isize::MAX as usize }>;
const WIRE_CONFIG: WireConfig =
    Configuration::default().with_preallocation_size_limit::<{ isize::MAX as usize }>();

/// Serialize `value` into the `nixl-sys` wire format.
pub(crate) fn serialize<T>(value: &T) -> Result<Vec<u8>, wincode::WriteError>
where
    T: wincode::SchemaWrite<WireConfig, Src = T> + ?Sized,
{
    wincode::config::serialize(value, WIRE_CONFIG)
}

/// Bind the length checks to the decoded type so callers cannot accidentally
/// apply transfer layout checks to a registration list.
pub(crate) trait DescriptorList {
    const HAS_METADATA: bool;
}

pub(crate) fn deserialize<'de, T>(bytes: &'de [u8]) -> Result<T, ReadError>
where
    T: DescriptorList + wincode::SchemaRead<'de, WireConfig, Dst = T>,
{
    // MemType tag, then the number of descriptors. Every entry has three
    // fixed-width fields (addr, len, dev_id), even on 32-bit hosts.
    let mut remaining = bytes;
    let (_, count): (u32, u64) = wincode::deserialize_from(&mut remaining)?;
    const INVALID: ReadError = ReadError::Custom("descriptor length exceeds remaining input");
    const FIELDS: usize = 3 * size_of::<u64>();
    let stride = FIELDS + if T::HAS_METADATA { size_of::<u64>() } else { 0 };
    if count > (remaining.len() / stride) as u64 {
        return Err(INVALID);
    }
    if T::HAS_METADATA {
        for _ in 0..count {
            // Skip the fixed fields and read only the metadata length. Advance
            // over the payload without copying it or adding untrusted lengths.
            remaining = remaining.get(FIELDS..).ok_or(INVALID)?;
            let len: u64 = wincode::deserialize_from(&mut remaining)?;
            let len = usize::try_from(len).map_err(|_| INVALID)?;
            remaining = remaining.get(len..).ok_or(INVALID)?;
        }
    }
    wincode::config::deserialize(bytes, WIRE_CONFIG)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_vec_u32_is_eight_zero_bytes() {
        // BincodeLen uses a u64 length prefix; an empty Vec therefore serializes
        // to eight zero bytes.
        let bytes = serialize(&Vec::<u32>::new()).unwrap();
        assert_eq!(bytes, vec![0u8; 8]);
    }

    #[test]
    fn vec_u32_layout_is_u64_length_prefix_then_le_elements() {
        let bytes = serialize(&vec![1u32, 2, 3]).unwrap();
        // u64 length prefix (= 3) followed by three little-endian u32s.
        assert_eq!(
            bytes,
            vec![
                3, 0, 0, 0, 0, 0, 0, 0, // length prefix
                1, 0, 0, 0, // 1
                2, 0, 0, 0, // 2
                3, 0, 0, 0, // 3
            ]
        );
    }
}
