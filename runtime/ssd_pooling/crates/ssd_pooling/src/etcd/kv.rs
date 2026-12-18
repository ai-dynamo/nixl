// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! JSON helpers for the etcd v3 gateway shared by the client and the catalog.

use serde_json::{json, Value};

use super::codec::{decode_base64, encode_base64};
use crate::error::{Error, Result};

/// Base64 of a text key/value.
pub(crate) fn b64(text: &str) -> String {
    encode_base64(text.as_bytes())
}

/// Decode a base64 JSON string field to bytes.
pub(crate) fn dec_bytes(value: &Value) -> Result<Vec<u8>> {
    let text = value
        .as_str()
        .ok_or_else(|| Error::runtime("invalid ETCD field"))?;
    decode_base64(text).map_err(|e| Error::invalid(e.to_string()))
}

/// Decode a base64 JSON string field to text (lossy).
pub(crate) fn dec_text(value: &Value) -> Result<String> {
    Ok(String::from_utf8_lossy(&dec_bytes(value)?).into_owned())
}

/// Integer that the gateway renders either as a JSON string (int64) or a number.
pub(crate) fn json_i64(value: &Value) -> Result<i64> {
    match value {
        Value::String(s) => s
            .parse()
            .map_err(|_| Error::runtime("invalid ETCD integer")),
        Value::Number(n) => n
            .as_i64()
            .ok_or_else(|| Error::runtime("invalid ETCD integer")),
        _ => Err(Error::runtime("invalid ETCD integer")),
    }
}

/// `request_put` operation.
pub(crate) fn put_request(key: &str, value: &str) -> Value {
    json!({"request_put": {"key": b64(key), "value": b64(value)}})
}

/// `request_delete_range` operation of one key.
pub(crate) fn delete_request(key: &str) -> Value {
    json!({"request_delete_range": {"key": b64(key)}})
}

/// `request_range` operation of one key (linearizable).
pub(crate) fn range_request(key: &str) -> Value {
    json!({"request_range": {"key": b64(key)}})
}

/// `request_range` operation of one key, or a serializable one when `stale_ok`.
pub(crate) fn lookup_request(key: &str, stale_ok: bool) -> Value {
    let mut range = json!({"key": b64(key)});
    if stale_ok {
        range = serializable(range);
    }
    json!({"request_range": range})
}

/// Mark a `request_range` body or `/v3/kv/range` body as serializable: any replica answers
/// from its local state without a quorum round trip, so the result may be stale. Only for reads
/// whose staleness is harmless (see the module README); never for a read that feeds a decision
/// without a compare in the same transaction. Do not add it to a watch create request.
pub(crate) fn serializable(mut range: Value) -> Value {
    range["serializable"] = json!(true);
    range
}

/// Compare: the key's last modification is `revision` (0: the key is absent).
pub(crate) fn modified_at(key: &str, revision: i64) -> Value {
    json!({"key": b64(key), "target": "MOD", "result": "EQUAL", "mod_revision": revision.to_string()})
}

/// Compare: the key's value equals `value`.
pub(crate) fn value_is(key: &str, value: &str) -> Value {
    json!({"key": b64(key), "target": "VALUE", "result": "EQUAL", "value": b64(value)})
}

/// Did the transaction take the success branch?
pub(crate) fn succeeded(response: &Value) -> bool {
    response
        .get("succeeded")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// A key of a range response: value and modification revision.
#[derive(Debug, Clone)]
pub(crate) struct StoredValue {
    pub value: String,
    pub revision: i64,
}

/// First key of a transaction's `response_range`; `None` when absent.
pub(crate) fn range_value(response: &Value) -> Result<Option<StoredValue>> {
    let range = response
        .get("response_range")
        .ok_or_else(|| Error::runtime("invalid ETCD range response"))?;
    let Some(kv) = range
        .get("kvs")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    else {
        return Ok(None);
    };
    let value = dec_text(kv.get("value").unwrap_or(&Value::Null))?;
    let revision = json_i64(
        kv.get("mod_revision")
            .ok_or_else(|| Error::runtime("missing mod_revision"))?,
    )?;
    Ok(Some(StoredValue { value, revision }))
}

/// `responses` array of a transaction result.
pub(crate) fn responses(result: &Value) -> Result<&Vec<Value>> {
    result
        .get("responses")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::runtime("invalid ETCD transaction response"))
}

/// Range `[prefix, prefix+1)`; the prefix must be nonempty.
pub(crate) fn prefix_range(prefix: &str) -> Value {
    let mut end = prefix.as_bytes().to_vec();
    if let Some(last) = end.last_mut() {
        *last = last.wrapping_add(1);
    }
    json!({"key": b64(prefix), "range_end": encode_base64(&end)})
}
