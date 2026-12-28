// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use nixl_store_types::internal::{
    CapacityReport, CapacityReportSeq, SegmentCapacity, SizeClassCapacity,
};
use nixl_store_types::manager_rpc::PROTOCOL_VERSION;

pub(super) const REMOTE_AGENT: &str = "nsclient-agent";

pub(super) fn class(slot_size: u64, total_count: u64, free_count: u64) -> SizeClassCapacity {
    SizeClassCapacity::new(slot_size, total_count, free_count, slot_size * free_count)
}

pub(super) fn report(
    report_seq: u64,
    classes: Vec<SizeClassCapacity>,
    largest_allocatable_extent: Option<u64>,
) -> CapacityReport {
    CapacityReport::new(
        CapacityReportSeq::new(report_seq),
        classes,
        largest_allocatable_extent,
    )
}

pub(super) fn valid_report() -> CapacityReport {
    report(1, vec![class(1024, 2, 1), class(256, 8, 5)], Some(1024))
}

pub(super) fn tagged_segment_id(id: u64, authority: AllocationAuthority) -> SegmentId {
    SegmentId::try_new(id, authority).unwrap()
}

pub(super) fn segment(
    segment_id: u64,
    authority: AllocationAuthority,
    report: CapacityReport,
) -> SegmentInfo {
    segment_with(
        segment_id,
        authority,
        report,
        PoolEpoch::INITIAL,
        AllocationConstraints::new(1, 4096, 64),
    )
}

pub(super) fn segment_with(
    segment_id: u64,
    authority: AllocationAuthority,
    report: CapacityReport,
    pool_epoch: PoolEpoch,
    constraints: AllocationConstraints,
) -> SegmentInfo {
    let total_capacity = report
        .by_size_class()
        .iter()
        .map(|class| class.slot_size_bytes() * class.total_count())
        .sum();
    segment_with_total(
        segment_id,
        authority,
        report,
        pool_epoch,
        constraints,
        total_capacity,
    )
}

pub(super) fn segment_with_total(
    segment_id: u64,
    authority: AllocationAuthority,
    report: CapacityReport,
    pool_epoch: PoolEpoch,
    constraints: AllocationConstraints,
    total_capacity: u64,
) -> SegmentInfo {
    let capacity = match authority {
        AllocationAuthority::NsClient => SegmentCapacity::NsClient(report),
        AllocationAuthority::Manager => SegmentCapacity::Manager,
    };
    SegmentInfo::new(
        tagged_segment_id(segment_id, authority),
        RegionId::new(segment_id + 100),
        pool_epoch,
        // A zero base address keeps the descriptor valid for any total capacity.
        NixlRemoteDescriptor::new(0, segment_id, MemoryType::CpuDram, REMOTE_AGENT.to_owned()),
        capacity,
        constraints,
        total_capacity,
        vec![segment_id as u8],
    )
}

pub(super) fn registration(segments: Vec<SegmentInfo>) -> RegisterRequest {
    RegisterRequest::new(PROTOCOL_VERSION, segments, vec![9, 8, 7])
}

pub(super) fn local_registration() -> RegisterRequest {
    registration(vec![segment(
        10,
        AllocationAuthority::NsClient,
        valid_report(),
    )])
}

pub(super) fn activate_registration(catalog: &ClientCatalog, peer_id: PeerId, segment_ids: &[u64]) {
    for &segment_id in segment_ids {
        let segment_id = {
            let peer = catalog.peer_entry(peer_id).unwrap();
            let peer = peer.lock().unwrap();
            *peer
                .segments
                .keys()
                .find(|candidate| candidate.get() == segment_id)
                .unwrap()
        };
        catalog.activate_segment(peer_id, segment_id).unwrap();
    }
    catalog.activate_peer(peer_id).unwrap();
}

pub(super) fn ok(_metadata: &CatalogSegmentMetadata) -> Result<(), CatalogError> {
    Ok(())
}

pub(super) fn admitted(_segment: &CatalogSegmentEntry) -> Result<(), CatalogError> {
    Ok(())
}
