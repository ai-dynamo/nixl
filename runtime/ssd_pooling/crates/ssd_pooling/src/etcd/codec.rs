// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Encoding helpers shared by the ETCD client and disk catalog.
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use thiserror::Error;

/// Most disk ids in one location string.
const MAX_DISK_IDS: usize = 128;

/// ETCD value decoding errors.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CodecError {
    /// Bad base64 in an ETCD field.
    #[error("invalid ETCD base64")]
    Base64,
    /// Empty string or trailing comma.
    #[error("invalid ETCD disk locations")]
    Locations,
    /// A token is not a positive u32, or more than 128 ids.
    #[error("invalid ETCD disk IDs")]
    DiskIds,
}

/// Base64-encode a key/value for the ETCD JSON API.
pub fn encode_base64(input: &[u8]) -> String {
    BASE64.encode(input)
}

/// Decode a base64 ETCD field.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, CodecError> {
    BASE64.decode(input).map_err(|_| CodecError::Base64)
}

/// Parse `"1,2,3"`: 1..=128 decimal ids, each a positive `u32` (no sign, no zero), no empty
/// token and no trailing comma.
pub(super) fn disk_ids(locations: &str) -> Result<Vec<u32>, CodecError> {
    if locations.is_empty() || locations.ends_with(',') {
        return Err(CodecError::Locations);
    }
    let mut ids = Vec::new();
    for token in locations.split(',') {
        // `u32::from_str` would accept a leading '+', std::from_chars does not.
        if token.is_empty() || !token.bytes().all(|c| c.is_ascii_digit()) {
            return Err(CodecError::DiskIds);
        }
        let id: u32 = token.parse().map_err(|_| CodecError::DiskIds)?;
        if id == 0 || ids.len() == MAX_DISK_IDS {
            return Err(CodecError::DiskIds);
        }
        ids.push(id);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_wrappers() {
        assert_eq!(encode_base64(b"hello"), "aGVsbG8=");
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("aGVsbG8"), Err(CodecError::Base64));
    }

    #[test]
    fn base64_rfc4648_vectors_and_binary_round_trip() {
        for (plain, enc) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(encode_base64(plain.as_bytes()), enc);
            assert_eq!(decode_base64(enc).unwrap(), plain.as_bytes());
        }
        let data: Vec<u8> = (0..=255u8).collect();
        for n in 0..data.len() {
            assert_eq!(
                decode_base64(&encode_base64(&data[..n])).unwrap(),
                &data[..n]
            );
        }
        assert_eq!(encode_base64(&[0xfb, 0xff, 0xbf]), "+/+/");
    }

    /// Decoding is canonical: padding required and only at the end, unused bits zero, no
    /// whitespace, no URL-safe alphabet.
    #[test]
    fn base64_rejects_non_canonical_input() {
        for bad in [
            "Zg",
            "Zg=",
            "Zg=a",
            "Z===",
            "====",
            "Zm9v=",
            "Zh==",
            "Zm9=",
            "Zm9v Zg==",
            "Zm=v",
            "Zg==Zm9v",
            "Zm9*",
            "Zm9-",
            "Zm9v\n",
            "Zg==\n",
            "é===",
        ] {
            assert_eq!(decode_base64(bad), Err(CodecError::Base64), "{bad:?}");
        }
    }

    #[test]
    fn parses_disk_ids() {
        assert_eq!(disk_ids("1").unwrap(), vec![1]);
        assert_eq!(disk_ids("1,2,3").unwrap(), vec![1, 2, 3]);
        assert_eq!(disk_ids("007,4294967295").unwrap(), vec![7, u32::MAX]);
    }

    #[test]
    fn rejects_malformed_disk_ids() {
        assert_eq!(disk_ids(""), Err(CodecError::Locations));
        assert_eq!(disk_ids("1,"), Err(CodecError::Locations));
        for bad in [
            "0",
            "1,0",
            "1,,2",
            ",1",
            "+1",
            "-1",
            "a",
            "1 ",
            " 1",
            "4294967296",
            "1.5",
            "0x1",
        ] {
            assert_eq!(disk_ids(bad), Err(CodecError::DiskIds), "{bad:?}");
        }
    }

    #[test]
    fn at_most_128_ids() {
        let ok: Vec<String> = (1..=128).map(|i| i.to_string()).collect();
        assert_eq!(disk_ids(&ok.join(",")).unwrap().len(), 128);
        let too_many: Vec<String> = (1..=129).map(|i| i.to_string()).collect();
        assert_eq!(disk_ids(&too_many.join(",")), Err(CodecError::DiskIds));
    }
}
