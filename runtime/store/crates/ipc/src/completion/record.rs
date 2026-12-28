use nixl_store_types::internal::AllocationSerial;
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::CompletionError;
use nixl_store_types::{api::PlacementDescriptor, internal::*};
use std::{
    cell::UnsafeCell,
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) const ASSIGNED: u64 = 1;
pub(super) const BUFFER_READY: u64 = 2;
pub(super) const COPY_DONE: u64 = 3;
pub(super) const COMPLETED: u64 = 4;
pub(super) fn word(a: Assignment, phase: u64) -> u64 {
    a.operation.get() << 3 | phase
}

#[repr(C, align(64))]
pub(super) struct SharedRecord {
    pub state: AtomicU64,
    pub reserved: [u8; 8],
    pub copy: UnsafeCell<[u8; 8]>,
    pub buffer: UnsafeCell<[u8; 40]>,
    pub terminal: UnsafeCell<[u8; 64]>,
}
impl SharedRecord {
    #[cfg(test)]
    pub const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            reserved: [0; 8],
            copy: UnsafeCell::new([0; 8]),
            buffer: UnsafeCell::new([0; 40]),
            terminal: UnsafeCell::new([0; 64]),
        }
    }
}
// Const evaluation rejects additions that cannot contain all-zero bytes.
const _: () = {
    // SAFETY: every field has a valid zero representation; state zero is unused.
    let record = unsafe { std::mem::zeroed::<SharedRecord>() };
    assert!(record.state.into_inner() == 0);
};
pub(super) fn phase(r: &SharedRecord, a: Assignment) -> Result<u64, CompletionError> {
    let value = r.state.load(Ordering::Acquire);
    if value >> 3 != a.operation.get() {
        return Err(CompletionError::AssignmentMismatch);
    }
    match value & 7 {
        phase @ ASSIGNED..=COMPLETED => Ok(phase),
        _ => Err(CompletionError::Transition),
    }
}
pub(super) fn require(
    r: &SharedRecord,
    a: Assignment,
    expected: u64,
) -> Result<(), CompletionError> {
    if phase(r, a)? == expected {
        Ok(())
    } else {
        Err(CompletionError::Transition)
    }
}
fn put64(bytes: &mut [u8], values: &[u64]) {
    for (field, value) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(values) {
        field.copy_from_slice(&value.to_le_bytes());
    }
}
fn get64(bytes: &[u8], field: usize) -> u64 {
    u64::from_le_bytes(bytes[field * 8..field * 8 + 8].try_into().unwrap())
}

pub(super) fn encode_buffer(g: BufferGrant) -> [u8; 40] {
    let mut bytes = [0; 40];
    let r = g.reference;
    put64(
        &mut bytes,
        &[
            r.region_id().get(),
            r.offset(),
            r.length(),
            r.pool_epoch().get(),
            g.direction as u64,
        ],
    );
    bytes
}
pub(super) fn decode_buffer(bytes: [u8; 40]) -> Result<BufferGrant, CompletionError> {
    let direction = u32::try_from(get64(&bytes, 4))
        .ok()
        .and_then(|code| BufferDirection::try_from(code).ok())
        .ok_or(CompletionError::Encoding)?;
    if bytes[36..].iter().any(|b| *b != 0) {
        return Err(CompletionError::Encoding);
    }
    let grant = BufferGrant {
        reference: IpcBufferRef::new(
            RegionId::new(get64(&bytes, 0)),
            get64(&bytes, 1),
            get64(&bytes, 2),
            PoolEpoch::new(get64(&bytes, 3)),
        ),
        direction,
    };
    grant.validate_shape()?;
    Ok(grant)
}

pub(super) fn check_get_length(
    result: CompletionResult,
    grant: BufferGrant,
) -> Result<(), CompletionError> {
    if grant.direction != BufferDirection::FromStore {
        return Err(BufferGrantError::Direction.into());
    }
    match result.metadata {
        CompletionMetadata::Length(length) if length == grant.reference.length() => Ok(()),
        CompletionMetadata::Length(length) => Err(CompletionError::GetLengthMismatch {
            grant: grant.reference.length(),
            terminal: length,
        }),
        _ => Err(CompletionError::Encoding),
    }
}
pub(super) fn encode_copy(outcome: CopyOutcome) -> [u8; 8] {
    let (code, detail): (u32, u32) = match outcome {
        CopyOutcome::Success => (1, 0),
        CopyOutcome::NotStarted => (3, 0),
        CopyOutcome::Failed(e) => (
            2,
            match e {
                CopyError::NoCopyFnRegistered => 1,
                CopyError::CallbackFailed => 2,
                CopyError::UnsupportedDevice => 3,
                CopyError::UnexpectedCopySpec => 4,
            },
        ),
    };
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&code.to_le_bytes());
    bytes[4..].copy_from_slice(&detail.to_le_bytes());
    bytes
}
pub(super) fn decode_copy(bytes: [u8; 8]) -> Result<CopyOutcome, CompletionError> {
    match (
        u32::from_le_bytes(bytes[..4].try_into().unwrap()),
        u32::from_le_bytes(bytes[4..].try_into().unwrap()),
    ) {
        (1, 0) => Ok(CopyOutcome::Success),
        (3, 0) => Ok(CopyOutcome::NotStarted),
        (2, 1) => Ok(CopyOutcome::Failed(CopyError::NoCopyFnRegistered)),
        (2, 2) => Ok(CopyOutcome::Failed(CopyError::CallbackFailed)),
        (2, 3) => Ok(CopyOutcome::Failed(CopyError::UnsupportedDevice)),
        (2, 4) => Ok(CopyOutcome::Failed(CopyError::UnexpectedCopySpec)),
        _ => Err(CompletionError::Encoding),
    }
}

pub(super) fn encode_terminal(t: CompletionResult) -> Result<[u8; 64], CompletionError> {
    t.validate().map_err(|_| CompletionError::Encoding)?;
    let mut bytes = [0; 64];
    bytes[..2].copy_from_slice(&(t.kind as u16).to_le_bytes());
    let (status, detail) = t.status.to_wire();
    bytes[2..4].copy_from_slice(&status.to_le_bytes());
    bytes[4..8].copy_from_slice(&detail.to_le_bytes());
    let success = t.status == CompletionStatus::Success;
    match (success, t.kind, t.metadata) {
        (true, CompletionKind::Put | CompletionKind::Upsert, CompletionMetadata::Placement(p)) => {
            let slot = p.slot_ref();
            let seg = p.segment_id();
            let authority =
                u64::from(seg.allocation_authority() == AllocationAuthority::Manager) << 63;
            if slot.segment_ref().peer_id().get() == 0
                || slot.pool_epoch().get() == 0
                || seg.get() == 0
            {
                return Err(CompletionError::Encoding);
            }
            let serial = slot.allocation_serial().get();
            if serial == 0 {
                return Err(CompletionError::Encoding);
            }
            put64(
                &mut bytes[8..],
                &[
                    slot.segment_ref().peer_id().get(),
                    serial,
                    slot.pool_epoch().get(),
                    0,
                    seg.get() | authority,
                    p.offset(),
                    p.length(),
                ],
            );
        }
        (true, CompletionKind::Get | CompletionKind::SizeQuery, CompletionMetadata::Length(n)) => {
            put64(&mut bytes[8..], &[n])
        }
        (true, CompletionKind::Clear, CompletionMetadata::None)
        | (false, _, CompletionMetadata::None) => {}
        _ => return Err(CompletionError::Encoding),
    }
    Ok(bytes)
}
pub(super) fn encode_peer_terminal(
    kind: CompletionKind,
    peer: PeerTerminal,
) -> Result<[u8; 64], CompletionError> {
    match peer {
        PeerTerminal::Result(result) => encode_terminal(result),
        PeerTerminal::Released => {
            let mut bytes = [0; 64];
            bytes[..2].copy_from_slice(&(kind as u16).to_le_bytes());
            bytes[2..4].copy_from_slice(&PeerTerminal::RELEASED_WIRE.to_le_bytes());
            Ok(bytes)
        }
    }
}
pub(super) fn decode_peer_terminal(
    bytes: [u8; 64],
) -> Result<(CompletionKind, PeerTerminal), CompletionError> {
    if u16::from_le_bytes(bytes[2..4].try_into().unwrap()) != PeerTerminal::RELEASED_WIRE {
        let result = decode_terminal(bytes)?;
        return Ok((result.kind, PeerTerminal::Result(result)));
    }
    let kind = CompletionKind::try_from(u16::from_le_bytes(bytes[..2].try_into().unwrap()))
        .map_err(|_| CompletionError::Encoding)?;
    if bytes[4..].iter().any(|b| *b != 0) {
        return Err(CompletionError::Encoding);
    }
    Ok((kind, PeerTerminal::Released))
}
pub(super) fn decode_terminal(bytes: [u8; 64]) -> Result<CompletionResult, CompletionError> {
    let kind = CompletionKind::try_from(u16::from_le_bytes(bytes[..2].try_into().unwrap()))
        .map_err(|_| CompletionError::Encoding)?;
    let status = CompletionStatus::from_wire(
        u16::from_le_bytes(bytes[2..4].try_into().unwrap()),
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
    )
    .map_err(|_| CompletionError::Encoding)?;
    let p = &bytes[8..];
    let metadata = if status != CompletionStatus::Success {
        CompletionMetadata::None
    } else {
        match kind {
            CompletionKind::Put | CompletionKind::Upsert => {
                let segment = get64(p, 4);
                let authority = if segment >> 63 == 0 {
                    AllocationAuthority::NsClient
                } else {
                    AllocationAuthority::Manager
                };
                let segment = SegmentId::try_new(segment & !(1 << 63), authority)
                    .map_err(|_| CompletionError::Encoding)?;
                let segment_ref = SegmentRef::new(PeerId::new(get64(p, 0)), segment);
                let epoch = PoolEpoch::new(get64(p, 2));
                let slot_ref = SlotRef::new(segment_ref, epoch, AllocationSerial::new(get64(p, 1)));
                CompletionMetadata::Placement(PlacementDescriptor::new(
                    slot_ref,
                    get64(p, 5),
                    get64(p, 6),
                ))
            }
            CompletionKind::Get | CompletionKind::SizeQuery => {
                CompletionMetadata::Length(get64(p, 0))
            }
            CompletionKind::Clear => CompletionMetadata::None,
        }
    };
    let terminal = CompletionResult {
        kind,
        status,
        metadata,
    };
    if encode_terminal(terminal)? != bytes {
        return Err(CompletionError::Encoding);
    }
    Ok(terminal)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_and_golden_payloads_pin_the_abi() {
        assert_eq!(std::mem::size_of::<SharedRecord>(), 128);
        let initial = SharedRecord::new();
        // SAFETY: the fixed C layout below has no implicit padding. All fields
        // are initialized and only this test accesses these local atomics.
        let bytes =
            unsafe { std::ptr::read((&initial as *const SharedRecord).cast::<[u8; 128]>()) };
        assert_eq!(bytes, [0; 128]);
        assert_eq!(std::mem::align_of::<SharedRecord>(), 64);
        assert_eq!(std::mem::offset_of!(SharedRecord, state), 0);
        assert_eq!(std::mem::offset_of!(SharedRecord, reserved), 8);
        assert_eq!(std::mem::offset_of!(SharedRecord, copy), 16);
        assert_eq!(std::mem::offset_of!(SharedRecord, buffer), 24);
        assert_eq!(std::mem::offset_of!(SharedRecord, terminal), 64);
        let grant = BufferGrant {
            reference: IpcBufferRef::new(RegionId::new(1), 2, 3, PoolEpoch::new(4)),
            direction: BufferDirection::FromStore,
        };
        let mut golden = [0; 40];
        golden[0] = 1;
        golden[8] = 2;
        golden[16] = 3;
        golden[24] = 4;
        golden[32] = 2;
        assert_eq!(encode_buffer(grant), golden);
        assert_eq!(decode_buffer(golden).unwrap(), grant);
        assert_eq!(encode_copy(CopyOutcome::Success), [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            encode_copy(CopyOutcome::NotStarted),
            [3, 0, 0, 0, 0, 0, 0, 0]
        );
        for (i, e) in [
            CopyError::NoCopyFnRegistered,
            CopyError::CallbackFailed,
            CopyError::UnsupportedDevice,
            CopyError::UnexpectedCopySpec,
        ]
        .into_iter()
        .enumerate()
        {
            let expected = [2, 0, 0, 0, i as u8 + 1, 0, 0, 0];
            assert_eq!(encode_copy(CopyOutcome::Failed(e)), expected);
            assert_eq!(decode_copy(expected).unwrap(), CopyOutcome::Failed(e));
        }
        let segment = SegmentRef::new(
            PeerId::new(1),
            SegmentId::try_new(5, AllocationAuthority::Manager).unwrap(),
        );
        let placement = PlacementDescriptor::new(
            SlotRef::new(segment, PoolEpoch::new(3), AllocationSerial::new(2)),
            6,
            7,
        );
        let result = CompletionResult {
            kind: CompletionKind::Upsert,
            status: CompletionStatus::Success,
            metadata: CompletionMetadata::Placement(placement),
        };
        let mut golden = [0; 64];
        golden[0] = 2;
        golden[2] = 1;
        for i in 0..7 {
            golden[8 + 8 * i] = i as u8 + 1;
        }
        golden[32] = 0; // Reserved word.
        golden[47] = 128; // segment authority bit, preserved rather than get()'s masked ID
        assert_eq!(encode_terminal(result).unwrap(), golden);
        assert_eq!(decode_terminal(golden).unwrap(), result);

        let mut v1_global = golden;
        v1_global[32] = 4;
        assert!(matches!(
            decode_terminal(v1_global),
            Err(CompletionError::Encoding)
        ));

        let local = SlotRef::new(
            SegmentRef::new(
                PeerId::new(1),
                SegmentId::try_new(5, AllocationAuthority::NsClient).unwrap(),
            ),
            PoolEpoch::new(3),
            AllocationSerial::new(4),
        );
        let local_result = CompletionResult {
            metadata: CompletionMetadata::Placement(PlacementDescriptor::new(local, 6, 7)),
            ..result
        };
        golden[16] = 4;
        golden[47] = 0;
        assert_eq!(encode_terminal(local_result).unwrap(), golden);
        assert_eq!(decode_terminal(golden).unwrap(), local_result);

        let mut v1_local = golden;
        v1_local[16] = 2; // Physical index.
        v1_local[32] = 4; // Per-slot generation.
        assert!(matches!(
            decode_terminal(v1_local),
            Err(CompletionError::Encoding)
        ));
    }
    #[test]
    fn buffer_decoding_rejects_empty_and_overflowing_ranges() {
        for (offset, length) in [(0, 0), (u64::MAX, 1), (u64::MAX - 1, 3)] {
            let grant = BufferGrant {
                reference: IpcBufferRef::new(RegionId::new(1), offset, length, PoolEpoch::new(1)),
                direction: BufferDirection::FromStore,
            };
            assert!(
                decode_buffer(encode_buffer(grant)).is_err(),
                "accepted {grant:?}"
            );
        }
    }

    #[test]
    fn terminal_codec_rejects_status_detail_and_kind_conflicts() {
        // Valid status/detail pairs that conflict with the operation kind.
        for (kind, status) in [
            (
                CompletionKind::SizeQuery,
                CompletionStatus::CopyFailed(CopyDetail::CallbackFailed),
            ),
            (
                CompletionKind::Put,
                CompletionStatus::ResolveRefusal(RefusalDetail::BufferTooSmall),
            ),
            (
                CompletionKind::Clear,
                CompletionStatus::TransferFailed(TransferDetail::BackendFailure),
            ),
        ] {
            let result = CompletionResult {
                kind,
                status,
                metadata: CompletionMetadata::None,
            };
            assert!(encode_terminal(result).is_err(), "accepted {result:?}");
            // Independent wire fixture also checks the receive path.
            let (code, detail) = status.to_wire();
            let mut bytes = [0; 64];
            bytes[..2].copy_from_slice(&(kind as u16).to_le_bytes());
            bytes[2..4].copy_from_slice(&code.to_le_bytes());
            bytes[4..8].copy_from_slice(&detail.to_le_bytes());
            assert!(decode_terminal(bytes).is_err());
        }
        // Wire pairs that no status type can represent.
        for (code, detail) in [(5_u16, 1_u32), (4, 2), (1, 12)] {
            let mut bytes = [0; 64];
            bytes[..2].copy_from_slice(&(CompletionKind::Get as u16).to_le_bytes());
            bytes[2..4].copy_from_slice(&code.to_le_bytes());
            bytes[4..8].copy_from_slice(&detail.to_le_bytes());
            assert!(decode_terminal(bytes).is_err(), "decoded {code} {detail}");
        }
    }

    #[test]
    fn released_terminal_round_trips_and_is_canonical() {
        let bytes = encode_peer_terminal(CompletionKind::Put, PeerTerminal::Released).unwrap();
        assert_eq!(&bytes[..8], &[1, 0, 9, 0, 0, 0, 0, 0]);
        assert!(bytes[8..].iter().all(|b| *b == 0));
        assert_eq!(
            decode_peer_terminal(bytes).unwrap(),
            (CompletionKind::Put, PeerTerminal::Released)
        );
        for offset in [4, 8, 63] {
            let mut invalid = bytes;
            invalid[offset] = 1;
            assert!(decode_peer_terminal(invalid).is_err());
        }
        // The application-facing decoder never accepts the peer-only code.
        assert!(decode_terminal(bytes).is_err());
    }

    #[test]
    fn unknown_codes_and_noncanonical_payloads_are_faults() {
        for code in [0, 4, u32::MAX] {
            let mut bytes = [0; 8];
            bytes[..4].copy_from_slice(&code.to_le_bytes());
            assert!(decode_copy(bytes).is_err());
        }
        let mut buffer = [0; 40];
        buffer[32] = 1;
        buffer[36] = 1;
        assert!(decode_buffer(buffer).is_err());
        buffer[36] = 0;
        buffer[32] = 3;
        assert!(decode_buffer(buffer).is_err());
        let result = CompletionResult {
            kind: CompletionKind::SizeQuery,
            status: CompletionStatus::Success,
            metadata: CompletionMetadata::Length(u64::MAX),
        };
        let valid = encode_terminal(result).unwrap();
        assert_eq!(&valid[..8], &[4, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(&valid[8..16], &[255; 8]);
        for offset in [0, 2, 4, 16, 63] {
            let mut invalid = valid;
            invalid[offset] = 255;
            assert!(decode_terminal(invalid).is_err());
        }
        let invalid = CompletionResult {
            metadata: CompletionMetadata::None,
            ..result
        };
        assert!(encode_terminal(invalid).is_err());
        for status in [
            CompletionStatus::ResolveRefusal(RefusalDetail::NoEligibleSegment),
            CompletionStatus::MutationContention,
            CompletionStatus::CopyFailed(CopyDetail::CallbackFailed),
            CompletionStatus::NotStarted,
            CompletionStatus::TransferFailed(TransferDetail::BackendFailure),
            CompletionStatus::CommitRejected(CommitDetail::BaseVersionMismatch),
            CompletionStatus::Cancelled,
        ] {
            let result = CompletionResult {
                kind: CompletionKind::Put,
                status,
                metadata: CompletionMetadata::None,
            };
            assert_eq!(
                decode_terminal(encode_terminal(result).unwrap()).unwrap(),
                result
            );
        }
    }
}
