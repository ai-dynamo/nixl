// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Validation of connector requests before admission.

use nixl_store_types::api::{CopySpec, IdentifierLimits, MemoryType, Namespace};
use nixl_store_types::internal::{GetIpcRequest, ObjectId, PutIpcRequest};
use thiserror::Error;

/// Why a request was refused before admission.
///
/// A refused request has no operation state and causes no Manager contact.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum RequestRefusal {
    /// The key belongs to another namespace than the session's.
    #[error("the key is in another namespace than the session's")]
    NamespaceMismatch,
    /// The key is longer than the configured limit.
    #[error("the key is longer than the maximum key length")]
    KeyTooLong,
    /// The copy mode is not supported.
    #[error("the copy mode is not supported")]
    UnsupportedCopySpec,
    /// The device is not supported.
    #[error("the device is not supported")]
    UnsupportedDevice,
    /// The value to store is empty.
    #[error("the value is empty")]
    EmptyValue,
    /// The destination buffer of a GET has no capacity.
    #[error("the destination buffer has no capacity")]
    EmptyDestination,
    /// A control request needed by this operation cannot fit the Manager link.
    #[error("Manager request length {size} exceeds send limit {maximum}")]
    ManagerMessageTooLarge { size: usize, maximum: usize },
}

/// Checks the requests of one session against the rules of its attachment.
#[derive(Clone, Debug)]
pub struct RequestValidator {
    namespace: Namespace,
    limits: IdentifierLimits,
}

impl RequestValidator {
    /// Creates a validator for a session attached to `namespace`.
    pub const fn new(namespace: Namespace, limits: IdentifierLimits) -> Self {
        Self { namespace, limits }
    }

    /// Checks a PUT or upsert.
    ///
    /// Returns the first problem found: a foreign namespace, a key that is too
    /// long, an unsupported copy mode or device, or an empty value.
    pub fn validate_put(
        &self,
        request: &PutIpcRequest,
        device: MemoryType,
    ) -> Result<(), RequestRefusal> {
        self.validate_common(request.object_id(), request.copy_spec(), device)?;
        if request.value_length() == 0 {
            return Err(RequestRefusal::EmptyValue);
        }
        Ok(())
    }

    /// Checks a GET.
    ///
    /// Returns the first problem found: a foreign namespace, a key that is too
    /// long, an unsupported copy mode or device, or a zero-capacity destination.
    pub fn validate_get(
        &self,
        request: &GetIpcRequest,
        device: MemoryType,
    ) -> Result<(), RequestRefusal> {
        self.validate_common(request.object_id(), request.copy_spec(), device)?;
        if request.buffer_capacity() == 0 {
            return Err(RequestRefusal::EmptyDestination);
        }
        Ok(())
    }

    /// Checks the key of a clear or a size query.
    ///
    /// Returns the first problem found: a foreign namespace or a key that is
    /// too long.
    pub fn validate_key(&self, object_id: &ObjectId) -> Result<(), RequestRefusal> {
        if object_id.namespace() != &self.namespace {
            return Err(RequestRefusal::NamespaceMismatch);
        }
        if object_id.key().as_bytes().len() > self.limits.maximum_key_length() {
            return Err(RequestRefusal::KeyTooLong);
        }
        Ok(())
    }

    /// Checks what PUT and GET have in common.
    fn validate_common(
        &self,
        object_id: &ObjectId,
        copy_spec: CopySpec,
        device: MemoryType,
    ) -> Result<(), RequestRefusal> {
        self.validate_key(object_id)?;
        // Both enums can grow; anything the MVP does not know is refused.
        match copy_spec {
            CopySpec::Auto | CopySpec::Callback => {}
            _ => return Err(RequestRefusal::UnsupportedCopySpec),
        }
        match device {
            MemoryType::CpuDram | MemoryType::Vram => {}
            _ => return Err(RequestRefusal::UnsupportedDevice),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use nixl_store_types::api::Key;

    use super::*;

    const LIMITS: IdentifierLimits = IdentifierLimits::new(8, 8);

    fn namespace(name: &[u8]) -> Namespace {
        Namespace::try_new(name, LIMITS).unwrap()
    }

    fn object(namespace_name: &[u8], key: &[u8]) -> ObjectId {
        // Keys are built with generous limits so the validator's own check is
        // what refuses a long key.
        let generous = IdentifierLimits::new(64, 64);
        ObjectId::new(
            namespace(namespace_name),
            Key::try_new(key, generous).unwrap(),
        )
    }

    fn validator() -> RequestValidator {
        RequestValidator::new(namespace(b"ns"), LIMITS)
    }

    fn put(object_id: ObjectId, length: u64) -> PutIpcRequest {
        PutIpcRequest::new(object_id, length, CopySpec::Auto)
    }

    fn get(object_id: ObjectId, capacity: u64, copy_spec: CopySpec) -> GetIpcRequest {
        GetIpcRequest::new(object_id, capacity, copy_spec)
    }

    #[test]
    fn validation_accepts_valid_requests_and_rejects_invalid_ones_in_order() {
        let valid = validator();
        valid
            .validate_put(&put(object(b"ns", b"key"), 1), MemoryType::CpuDram)
            .unwrap();
        valid
            .validate_get(
                &get(object(b"ns", b"key"), 1, CopySpec::Callback),
                MemoryType::CpuDram,
            )
            .unwrap();

        assert_eq!(
            validator().validate_put(&put(object(b"other", b"key"), 1), MemoryType::CpuDram),
            Err(RequestRefusal::NamespaceMismatch)
        );
        let request = get(object(b"ns", b"123456789"), 1, CopySpec::Auto);
        assert_eq!(
            validator().validate_get(&request, MemoryType::CpuDram),
            Err(RequestRefusal::KeyTooLong)
        );
        let at_limit = get(object(b"ns", b"12345678"), 1, CopySpec::Auto);
        validator()
            .validate_get(&at_limit, MemoryType::CpuDram)
            .unwrap();
        let checks = validator();
        assert_eq!(
            checks.validate_put(&put(object(b"ns", b"k"), 0), MemoryType::CpuDram),
            Err(RequestRefusal::EmptyValue)
        );
        assert_eq!(
            checks.validate_get(
                &get(object(b"ns", b"k"), 0, CopySpec::Auto),
                MemoryType::CpuDram
            ),
            Err(RequestRefusal::EmptyDestination)
        );
        assert_eq!(
            validator().validate_put(&put(object(b"other", b"k"), 0), MemoryType::CpuDram),
            Err(RequestRefusal::NamespaceMismatch)
        );
    }

    #[test]
    fn validation_accepts_cpu_dram_and_vram_for_auto_and_callback() {
        let valid = validator();
        for device in [MemoryType::CpuDram, MemoryType::Vram] {
            for copy_spec in [CopySpec::Auto, CopySpec::Callback] {
                let put_req = PutIpcRequest::new(object(b"ns", b"key"), 1, copy_spec);
                valid.validate_put(&put_req, device).unwrap();
                let get_req = get(object(b"ns", b"key"), 1, copy_spec);
                valid.validate_get(&get_req, device).unwrap();
            }
        }
    }

    #[test]
    fn a_key_alone_is_checked_for_its_namespace_and_length() {
        let checks = validator();
        checks.validate_key(&object(b"ns", b"12345678")).unwrap();
        assert_eq!(
            checks.validate_key(&object(b"other", b"key")),
            Err(RequestRefusal::NamespaceMismatch)
        );
        assert_eq!(
            checks.validate_key(&object(b"ns", b"123456789")),
            Err(RequestRefusal::KeyTooLong)
        );
    }
}
