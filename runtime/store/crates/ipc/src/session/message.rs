// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The messages of `docs/ipc-session.md`. Variant order is the wire order.

use std::collections::HashSet;

use nixl_store_types::api::{CopySpec, MemoryType};
use nixl_store_types::internal::{
    Assignment, CompletionKind, IpcOperationId, IpcSessionId, RecordIndex,
};
use serde::{Deserialize, Serialize};

use super::SessionMessage;

/// A message from the connector to NSClient.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ConnectorMessage {
    Requests(Requests),
    /// The connector's last message: every record of the session is retired.
    Detach,
}

impl SessionMessage for ConnectorMessage {
    const CARRIES_DESCRIPTORS: bool = false;

    fn is_final(&self) -> bool {
        matches!(self, Self::Detach)
    }

    fn check(&self) -> Result<(), MessageFault> {
        match self {
            Self::Requests(requests) => requests.check(),
            Self::Detach => Ok(()),
        }
    }
}

/// A message from NSClient to the connector. None exists in this version.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum NsClientMessage {}

impl SessionMessage for NsClientMessage {
    /// Region refresh will carry memfds.
    const CARRIES_DESCRIPTORS: bool = true;

    fn is_final(&self) -> bool {
        match *self {}
    }

    fn check(&self) -> Result<(), MessageFault> {
        match *self {}
    }
}

/// Items the connector dispatched together, each with its own record.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Requests {
    pub items: Vec<RequestItem>,
}

/// A decoded message that breaks a rule of its type.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum MessageFault {
    #[error("a Requests message has no items")]
    Empty,
    #[error("record {} appears twice in one Requests message", .0.get())]
    RepeatedRecord(RecordIndex),
    #[error("operation {} appears twice in one Requests message", .0.get())]
    RepeatedOperation(IpcOperationId),
}

impl Requests {
    /// Exact Requests payload length from a count and the sum of the items'
    /// [`RequestItem::encoded_length`] values. Returns `None` on overflow.
    /// The enum envelope and Postcard sequence-count encoding stay IPC-owned.
    pub fn payload_length(item_count: usize, item_bytes: usize) -> Option<usize> {
        let empty = ConnectorMessage::Requests(Self { items: Vec::new() });
        let envelope = super::payload_length(&empty)
            .ok()?
            .checked_sub(postcard::experimental::serialized_size(&0usize).ok()?)?;
        envelope
            .checked_add(postcard::experimental::serialized_size(&item_count).ok()?)?
            .checked_add(item_bytes)
    }

    /// Checks that the message has items and that no record or operation
    /// appears twice in it. The record of each item is checked separately,
    /// when NSClient accepts it.
    fn check(&self) -> Result<(), MessageFault> {
        let items = match self.items.as_slice() {
            [] => return Err(MessageFault::Empty),
            [_] => return Ok(()),
            items => items,
        };
        let mut records = HashSet::with_capacity(items.len());
        let mut operations = HashSet::with_capacity(items.len());
        for item in items {
            if !records.insert(item.record) {
                return Err(MessageFault::RepeatedRecord(item.record));
            }
            if !operations.insert(item.operation) {
                return Err(MessageFault::RepeatedOperation(item.operation));
            }
        }
        Ok(())
    }
}

/// One operation and the completion record the connector assigned to it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RequestItem {
    /// The item's operation, also the tag of its record.
    pub operation: IpcOperationId,
    /// The item's completion record.
    pub record: RecordIndex,
    /// Key of the object within the attachment's namespace.
    pub key: Vec<u8>,
    pub request: Request,
}

impl RequestItem {
    /// This item's encoded length, without allocating an encoded buffer.
    /// A planner can use maximum-width identities before record assignment.
    pub fn encoded_length(&self) -> Result<usize, postcard::Error> {
        postcard::experimental::serialized_size(self)
    }

    /// The record kind of the item's operation.
    pub fn kind(&self) -> CompletionKind {
        self.request.kind()
    }

    /// The record assignment the item names within `session`.
    pub fn assignment(&self, session: IpcSessionId) -> Assignment {
        Assignment {
            session,
            operation: self.operation,
            index: self.record,
        }
    }
}

/// An operation and the arguments it takes beyond the item's key.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Request {
    Put(CopyArgs),
    Upsert(CopyArgs),
    Get(CopyArgs),
    SizeQuery,
    Clear,
}

impl Request {
    /// The completion record kind for this operation.
    pub fn kind(self) -> CompletionKind {
        match self {
            Self::Put(_) => CompletionKind::Put,
            Self::Upsert(_) => CompletionKind::Upsert,
            Self::Get(_) => CompletionKind::Get,
            Self::SizeQuery => CompletionKind::SizeQuery,
            Self::Clear => CompletionKind::Clear,
        }
    }
}

/// The arguments of an operation that copies a value.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CopyArgs {
    /// For Put and Upsert, the length of the value to store; for Get, the
    /// length of the connector's destination buffer. In bytes.
    pub length: u64,
    pub copy: WireCopy,
    pub device: WireDevice,
}

/// [`CopySpec`] on the wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum WireCopy {
    Auto,
    Callback,
}

/// [`MemoryType`] on the wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum WireDevice {
    CpuDram,
    Vram,
}

impl From<WireCopy> for CopySpec {
    fn from(copy: WireCopy) -> Self {
        match copy {
            WireCopy::Auto => Self::Auto,
            WireCopy::Callback => Self::Callback,
        }
    }
}

/// A copy mode or memory type that the session wire cannot carry. Adding one
/// is a protocol change.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{0} has no session wire encoding")]
pub struct NoWireEncoding(&'static str);

impl TryFrom<CopySpec> for WireCopy {
    type Error = NoWireEncoding;

    fn try_from(copy: CopySpec) -> Result<Self, NoWireEncoding> {
        match copy {
            CopySpec::Auto => Ok(Self::Auto),
            CopySpec::Callback => Ok(Self::Callback),
            _ => Err(NoWireEncoding("copy mode")),
        }
    }
}

impl From<WireDevice> for MemoryType {
    fn from(device: WireDevice) -> Self {
        match device {
            WireDevice::CpuDram => Self::CpuDram,
            WireDevice::Vram => Self::Vram,
        }
    }
}

impl TryFrom<MemoryType> for WireDevice {
    type Error = NoWireEncoding;

    fn try_from(device: MemoryType) -> Result<Self, NoWireEncoding> {
        match device {
            MemoryType::CpuDram => Ok(Self::CpuDram),
            MemoryType::Vram => Ok(Self::Vram),
            _ => Err(NoWireEncoding("memory type")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear(operation: u64, record: u32) -> RequestItem {
        RequestItem {
            operation: IpcOperationId::new(operation),
            record: RecordIndex::new(record),
            key: b"k".to_vec(),
            request: Request::Clear,
        }
    }

    fn args(length: u64, copy: WireCopy) -> CopyArgs {
        CopyArgs {
            length,
            copy,
            device: WireDevice::CpuDram,
        }
    }

    fn vram_args(length: u64, copy: WireCopy) -> CopyArgs {
        CopyArgs {
            length,
            copy,
            device: WireDevice::Vram,
        }
    }

    #[test]
    fn every_message_round_trips() {
        for request in [
            Request::Put(args(7, WireCopy::Auto)),
            Request::Put(vram_args(7, WireCopy::Auto)),
            Request::Upsert(args(7, WireCopy::Callback)),
            Request::Upsert(vram_args(7, WireCopy::Callback)),
            Request::Get(args(9, WireCopy::Auto)),
            Request::Get(vram_args(9, WireCopy::Auto)),
            Request::SizeQuery,
            Request::Clear,
        ] {
            let message = ConnectorMessage::Requests(Requests {
                items: vec![RequestItem {
                    operation: IpcOperationId::new(3),
                    record: RecordIndex::new(1),
                    key: b"k".to_vec(),
                    request,
                }],
            });
            let bytes = postcard::to_allocvec(&message).unwrap();
            assert_eq!(
                postcard::from_bytes::<ConnectorMessage>(&bytes).unwrap(),
                message
            );
        }
        let bytes = postcard::to_allocvec(&ConnectorMessage::Detach).unwrap();
        assert_eq!(bytes, [1]);
    }

    #[test]
    fn the_wire_order_is_fixed() {
        // Requests (0), one item: operation 3, record 1, key "k", Clear (4).
        let message = ConnectorMessage::Requests(Requests {
            items: vec![clear(3, 1)],
        });
        assert_eq!(
            postcard::to_allocvec(&message).unwrap(),
            [0, 1, 3, 1, 1, b'k', 4]
        );
    }

    #[test]
    fn every_variant_has_its_wire_index() {
        let encode = |request| {
            postcard::to_allocvec(&ConnectorMessage::Requests(Requests {
                items: vec![RequestItem {
                    operation: IpcOperationId::new(3),
                    record: RecordIndex::new(1),
                    key: b"k".to_vec(),
                    request,
                }],
            }))
            .unwrap()
        };
        // Requests (0), one item, operation 3, record 1, key "k", then the
        // request: its index, then length, copy and device.
        let item = |request: &[u8]| [&[0, 1, 3, 1, 1, b'k'][..], request].concat();
        assert_eq!(
            encode(Request::Put(args(7, WireCopy::Callback))),
            item(&[0, 7, 1, 0])
        );
        assert_eq!(
            encode(Request::Put(vram_args(7, WireCopy::Callback))),
            item(&[0, 7, 1, 1])
        );
        assert_eq!(
            encode(Request::Upsert(args(7, WireCopy::Auto))),
            item(&[1, 7, 0, 0])
        );
        assert_eq!(
            encode(Request::Upsert(vram_args(7, WireCopy::Auto))),
            item(&[1, 7, 0, 1])
        );
        assert_eq!(
            encode(Request::Get(args(9, WireCopy::Auto))),
            item(&[2, 9, 0, 0])
        );
        assert_eq!(
            encode(Request::Get(vram_args(9, WireCopy::Auto))),
            item(&[2, 9, 0, 1])
        );
        assert_eq!(encode(Request::SizeQuery), item(&[3]));
        assert_eq!(encode(Request::Clear), item(&[4]));
    }

    #[test]
    fn request_payload_sizes_include_envelope_and_count_width() {
        assert_eq!(Requests::payload_length(1, usize::MAX), None);
        for count in [0, 1, 127, 128, 129] {
            for request in [
                Request::Clear,
                Request::SizeQuery,
                Request::Put(args(u64::MAX, WireCopy::Auto)),
                Request::Put(vram_args(u64::MAX, WireCopy::Auto)),
                Request::Upsert(args(128, WireCopy::Callback)),
                Request::Get(args(127, WireCopy::Auto)),
                Request::Get(vram_args(127, WireCopy::Callback)),
            ] {
                let items: Vec<RequestItem> = (0..count)
                    .map(|_| RequestItem {
                        operation: IpcOperationId::new(Assignment::MAX_OPERATION),
                        record: RecordIndex::new(u32::MAX),
                        key: vec![b'k'; 128],
                        request,
                    })
                    .collect();
                let item_bytes = items
                    .iter()
                    .map(|item| item.encoded_length().unwrap())
                    .sum();
                let incremental = Requests::payload_length(count, item_bytes).unwrap();
                let message = ConnectorMessage::Requests(Requests { items });
                let encoded = postcard::to_allocvec(&message).unwrap();
                assert_eq!(
                    super::super::payload_length(&message).unwrap(),
                    encoded.len()
                );
                assert_eq!(incremental, encoded.len());
                // Requests tag, followed by the count's unsigned varint.
                assert_eq!(
                    &encoded[..if count < 128 { 2 } else { 3 }],
                    match count {
                        0 => &[0, 0][..],
                        1 => &[0, 1][..],
                        127 => &[0, 127][..],
                        128 => &[0, 128, 1][..],
                        129 => &[0, 129, 1][..],
                        _ => unreachable!(),
                    }
                );
            }
        }
    }

    #[test]
    fn known_modes_and_devices_have_wire_encodings() {
        assert_eq!(
            WireCopy::try_from(CopySpec::Auto),
            Ok::<_, NoWireEncoding>(WireCopy::Auto)
        );
        assert_eq!(
            WireCopy::try_from(CopySpec::Callback),
            Ok::<_, NoWireEncoding>(WireCopy::Callback)
        );
        assert_eq!(
            WireDevice::try_from(MemoryType::CpuDram),
            Ok::<_, NoWireEncoding>(WireDevice::CpuDram)
        );
        assert_eq!(
            WireDevice::try_from(MemoryType::Vram),
            Ok::<_, NoWireEncoding>(WireDevice::Vram)
        );
        assert_eq!(MemoryType::from(WireDevice::CpuDram), MemoryType::CpuDram);
        assert_eq!(MemoryType::from(WireDevice::Vram), MemoryType::Vram);
    }

    #[test]
    fn check_rejects_only_empty_or_repeated_items() {
        let requests = |items| ConnectorMessage::Requests(Requests { items });
        assert_eq!(requests(vec![]).check(), Err(MessageFault::Empty));
        assert_eq!(requests(vec![clear(1, 0)]).check(), Ok(()));
        assert_eq!(
            requests(vec![clear(1, 0), clear(2, 0)]).check(),
            Err(MessageFault::RepeatedRecord(RecordIndex::new(0)))
        );
        assert_eq!(
            requests(vec![clear(1, 0), clear(1, 1)]).check(),
            Err(MessageFault::RepeatedOperation(IpcOperationId::new(1)))
        );
        assert_eq!(requests(vec![clear(1, 0), clear(2, 1)]).check(), Ok(()));
        assert_eq!(ConnectorMessage::Detach.check(), Ok(()));
    }

    #[test]
    fn an_item_names_its_record_and_kind() {
        let item = RequestItem {
            operation: IpcOperationId::new(5),
            record: RecordIndex::new(2),
            key: vec![1],
            request: Request::Get(args(1, WireCopy::Auto)),
        };
        assert_eq!(item.kind(), CompletionKind::Get);
        let assignment = item.assignment(IpcSessionId::new(9));
        assert_eq!(
            (assignment.session, assignment.operation, assignment.index),
            (
                IpcSessionId::new(9),
                IpcOperationId::new(5),
                RecordIndex::new(2)
            )
        );
    }

    #[test]
    fn nothing_decodes_as_an_nsclient_message() {
        assert!(postcard::from_bytes::<NsClientMessage>(&[0]).is_err());
    }
}
