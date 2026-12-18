// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The composite metadata envelope: one versioned blob that carries the metadata of every UCX
//! context of a grouped transport:
//! `NIXL_SSD_POOLING_UCX_GROUPS_V1:{"version":1,"children":[{"node":N,"blob":"<base64>"},...]}`
//! (`node` is -1 for per-NIC contexts).

use super::routing::{CPU_SETSIZE, MAX_CONTEXTS};
use super::UCX_BACKEND;
use crate::error::{Error, Result};
use crate::types::TransferMetadata;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;

/// Prefix of a composite metadata blob.
pub(crate) const COMPOSITE_PREFIX: &str = "NIXL_SSD_POOLING_UCX_GROUPS_V1:";

/// Metadata base64 (standard alphabet, padded).
pub(crate) fn encode_metadata(bytes: &[u8]) -> String {
    BASE64.encode(bytes)
}

/// Canonical base64 only (empty input is rejected too).
pub(crate) fn decode_metadata(encoded: &str) -> Result<Vec<u8>> {
    if encoded.is_empty() {
        return Err(Error::invalid("invalid composite UCX base64 length"));
    }
    BASE64
        .decode(encoded)
        .map_err(|_| Error::invalid("invalid composite UCX base64 data"))
}

/// The composite metadata of contexts `(node, local metadata blob)`.
pub(crate) fn encode_composite_metadata(children: &[(i32, &[u8])]) -> Vec<u8> {
    let mut out = String::from(COMPOSITE_PREFIX);
    out.push_str("{\"version\":1,\"children\":[");
    for (i, (node, blob)) in children.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"node\":{node},\"blob\":\"{}\"}}",
            encode_metadata(blob)
        ));
    }
    out.push_str("]}");
    out.into_bytes()
}

/// Whether `blob` is a composite envelope.
#[doc(hidden)] // test support
pub fn is_composite(blob: &[u8]) -> bool {
    blob.starts_with(COMPOSITE_PREFIX.as_bytes())
}

/// The per-context metadata of a composite envelope; the envelope must carry 1-64 contexts,
/// which must be `expected_children` unless that is 0 (a single-context receiver accepts any
/// count and uses child zero).
#[doc(hidden)] // test support
pub fn decode_composite_metadata(
    metadata: &[u8],
    expected_children: usize,
) -> Result<Vec<TransferMetadata>> {
    if !is_composite(metadata) {
        return Err(Error::invalid("invalid composite UCX metadata prefix"));
    }
    let bad = |m: &'static str| Error::invalid(m);
    let body = &metadata[COMPOSITE_PREFIX.len()..];
    let envelope: serde_json::Value =
        serde_json::from_slice(body).map_err(|_| bad("invalid composite UCX metadata"))?;
    let object = envelope
        .as_object()
        .ok_or_else(|| bad("invalid composite UCX metadata"))?;
    if object.get("version").and_then(|v| v.as_i64()) != Some(1) {
        return Err(bad("unsupported composite UCX metadata version"));
    }
    let parts = object
        .get("children")
        .and_then(|c| c.as_array())
        .ok_or_else(|| bad("invalid composite UCX metadata"))?;
    if parts.is_empty()
        || parts.len() > MAX_CONTEXTS
        || (expected_children != 0 && parts.len() != expected_children)
    {
        return Err(bad("mismatched composite UCX context count"));
    }
    let mut decoded = Vec::with_capacity(parts.len());
    for part in parts {
        let value = part
            .as_object()
            .ok_or_else(|| bad("invalid composite UCX metadata"))?;
        match value.get("node").and_then(|n| n.as_i64()) {
            Some(n) if (-1..CPU_SETSIZE as i64).contains(&n) => {}
            _ => return Err(bad("invalid composite UCX metadata node")),
        }
        let blob = value
            .get("blob")
            .and_then(|b| b.as_str())
            .ok_or_else(|| bad("invalid composite UCX metadata"))?;
        decoded.push(TransferMetadata {
            backend: UCX_BACKEND.into(),
            blob: decode_metadata(blob)?,
        });
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrips_and_rejects_malformed() {
        for size in 1..1024usize {
            let bytes: Vec<u8> = (0..size).map(|i| ((i * 73 + size) % 256) as u8).collect();
            assert_eq!(decode_metadata(&encode_metadata(&bytes)).unwrap(), bytes);
        }
        for invalid in [
            "", "a", "a===", "====", "AA=A", "AB==", "AAB=", "AA!A", "AA==AAAA",
        ] {
            assert!(decode_metadata(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn composite_metadata_roundtrips_and_checks_count_and_version() {
        let children: Vec<(i32, Vec<u8>)> = (0..4)
            .map(|i| (i, format!("child{i}").into_bytes()))
            .collect();
        let refs: Vec<(i32, &[u8])> = children.iter().map(|(n, b)| (*n, b.as_slice())).collect();
        let encoded = encode_composite_metadata(&refs);
        assert!(is_composite(&encoded));
        let decoded = decode_composite_metadata(&encoded, 4).unwrap();
        assert_eq!(decoded.len(), 4);
        assert_eq!(decoded[3].blob, b"child3");
        assert_eq!(decoded[0].backend, "UCX");
        assert!(
            decode_composite_metadata(&encoded, 3).is_err(),
            "context count"
        );
        let v2 = String::from_utf8(encoded.clone())
            .unwrap()
            .replace("\"version\":1", "\"version\":2");
        assert!(
            decode_composite_metadata(v2.as_bytes(), 4).is_err(),
            "version"
        );
        let negative = String::from_utf8(encoded.clone())
            .unwrap()
            .replace("\"node\":0", "\"node\":-2");
        assert!(
            decode_composite_metadata(negative.as_bytes(), 4).is_err(),
            "node"
        );
        assert!(decode_composite_metadata(b"plain", 4).is_err(), "prefix");
        let three = encode_composite_metadata(&refs[..3]);
        assert_eq!(decode_composite_metadata(&three, 3).unwrap().len(), 3);
        assert_eq!(
            decode_composite_metadata(&three, 0).unwrap().len(),
            3,
            "a single-context peer decodes any count"
        );
        for count in [0usize, 65] {
            let many: Vec<(i32, &[u8])> = (0..count).map(|_| (-1, &b"nic"[..])).collect();
            assert!(
                decode_composite_metadata(&encode_composite_metadata(&many), 0).is_err(),
                "empty or oversized context array ({count})"
            );
        }
        for count in [1usize, 2, 3, 8, 64] {
            let nics: Vec<(i32, &[u8])> = (0..count).map(|_| (-1, &b"nic"[..])).collect();
            let encoded = encode_composite_metadata(&nics);
            assert_eq!(
                decode_composite_metadata(&encoded, count).unwrap().len(),
                count
            );
            assert_eq!(decode_composite_metadata(&encoded, 0).unwrap().len(), count);
        }
        let nic_node = String::from_utf8(encode_composite_metadata(&refs[..1]))
            .unwrap()
            .replace("\"node\":0", "\"node\":-1");
        assert!(
            decode_composite_metadata(nic_node.as_bytes(), 1).is_ok(),
            "node -1 is a per-NIC context"
        );
        let bad_blob = String::from_utf8(encoded)
            .unwrap()
            .replace("Y2hpbGQw", "Y2hpbGQ");
        assert!(
            decode_composite_metadata(bad_blob.as_bytes(), 4).is_err(),
            "base64"
        );
    }
}
