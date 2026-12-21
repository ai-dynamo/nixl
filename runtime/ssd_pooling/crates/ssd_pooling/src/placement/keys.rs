// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Conversions between API identities and G3 keys / reclaimer identities.

use crate::g3::types::Key;
use crate::types::{key_text, ObjectIdentity};

/// G3 key of an identity.
pub fn g3_key(identity: &ObjectIdentity) -> Key {
    Key {
        namespace: identity.0.clone(),
        key_bytes: key_text(&identity.1),
    }
}

/// Identity of a G3 key.
pub(crate) fn identity_of(key: &Key) -> ObjectIdentity {
    (key.namespace.clone(), key.key_bytes.as_bytes().to_vec())
}

/// Reclaimer identity of a key: `namespace 0xFF key` (namespaces and keys are ASCII).
pub fn order_id(key: &Key) -> Vec<u8> {
    let mut v = Vec::with_capacity(key.namespace.len() + 1 + key.key_bytes.len());
    v.extend_from_slice(key.namespace.as_bytes());
    v.push(0xFF);
    v.extend_from_slice(key.key_bytes.as_bytes());
    v
}

/// Inverse of [`order_id`].
pub(crate) fn key_of_order_id(id: &[u8]) -> Option<Key> {
    let split = id.iter().position(|&b| b == 0xFF)?;
    Some(Key {
        namespace: String::from_utf8(id[..split].to_vec()).ok()?,
        key_bytes: String::from_utf8(id[split + 1..].to_vec()).ok()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_id_round_trip() {
        let k = Key::new("ns,1", "a\0b");
        assert_eq!(key_of_order_id(&order_id(&k)), Some(k.clone()));
        assert_eq!(identity_of(&k), ("ns,1".to_owned(), b"a\0b".to_vec()));
        assert_eq!(g3_key(&identity_of(&k)), k);
    }

    #[test]
    fn identity_converts_to_a_g3_key() {
        let id = ("kv".to_owned(), b"a\0b".to_vec());
        assert_eq!(g3_key(&id), Key::new("kv", "a\0b"));
    }
}
