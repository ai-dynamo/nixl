// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Key presence query statuses and object identities.

/// State of a key query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryStatus {
    /// Found.
    Success,
    /// Not found.
    NotFound,
    /// Failed.
    Error,
    /// Store failed because no contiguous extent fits despite sufficient free bytes.
    FragmentationFull,
    /// Store failed because eligible disks have insufficient free capacity.
    CapacityFull,
}

/// Whether `(namespace, key)` is acceptable: key 1..=256 ASCII bytes, namespace of
/// `[A-Za-z0-9,.:_-]*`.
pub(crate) fn valid_identity(namespace: &str, key: &[u8]) -> bool {
    !key.is_empty()
        && key.len() <= 256
        && key.iter().all(|&c| c < 128)
        && namespace
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b",.:-_".contains(&c))
}

/// Result of a presence query for one key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresenceResult {
    /// Query outcome (defaults to `Error`).
    pub status: QueryStatus,
    /// The owner that has the key, if known.
    pub owner: Option<String>,
}

impl Default for PresenceResult {
    fn default() -> Self {
        Self {
            status: QueryStatus::Error,
            owner: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_rules() {
        assert!(valid_identity("ns-1_a.b:c,d", b"key"));
        assert!(valid_identity("", b"key"));
        assert!(!valid_identity("ns", b""));
        assert!(!valid_identity("ns", &[b'a'; 257]));
        assert!(valid_identity("ns", &[b'a'; 256]));
        assert!(!valid_identity("ns", &[b'a', 0x80]));
        assert!(!valid_identity("n s", b"k"));
        assert!(!valid_identity("n/s", b"k"));
        assert!(valid_identity("ns", &[0, 1, 127]));
    }

    #[test]
    fn presence_default_is_error() {
        let p = PresenceResult::default();
        assert_eq!(p.status, QueryStatus::Error);
        assert!(p.owner.is_none());
    }
}
