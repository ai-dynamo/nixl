// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The local store path the owner side of stores writes to: the contract ([`LocalStoreSink`])
//! and its adapter over [`LocalStorer`].

use futures_core::future::LocalBoxFuture;

use crate::g3::types::{Key, RegistrationToken};
use crate::peer::protocol::PeerStatus;
use crate::placement::keys::identity_of;
use crate::task::local_storer::{LocalStorer, StoreItem};
use crate::telemetry::Context;
use crate::types::{BufferDescriptor, ObjectDescriptor, QueryStatus};

/// One value that sits in registered staging memory and must be stored locally.
#[derive(Clone, Debug)]
pub struct StagedStoreItem {
    /// Identity of the object.
    pub identity: Key,
    /// Address of the value inside the staging slot (4096-aligned, padding zeroed).
    pub address: usize,
    /// Exact value length.
    pub length: u64,
    /// The requester's `key.store` span of this object (invalid: none).
    pub key_trace: Context,
}

/// A batch for [`LocalStoreSink::store_from_staging`].
#[derive(Clone, Debug)]
pub struct StagedStoreBatch {
    /// The values; their addresses lie in the staging pool.
    pub items: Vec<StagedStoreItem>,
    /// Token of the staging pool registered with the local G3.
    pub registration: RegistrationToken,
    /// NUMA node of the agent (`None` if unset), for disk placement.
    pub numa_node: Option<i32>,
    /// Parent of the `local.store` span (`store_from_slot`; invalid: none).
    pub trace: Context,
}

/// The local store path the task factory provides.
///
/// Implementations place the values on local disks (eviction, retries, key announcement as
/// usual) and return one outcome per item **in order**. The staging memory stays valid until
/// the future completes.
pub trait LocalStoreSink {
    /// Store the staged values.
    fn store_from_staging(&self, batch: StagedStoreBatch) -> LocalBoxFuture<'_, Vec<PeerStatus>>;
}

/// Remote stores land on the owner's disks through the normal store path: placement,
/// eviction, retries and key announcements.
impl LocalStoreSink for LocalStorer {
    fn store_from_staging(&self, batch: StagedStoreBatch) -> LocalBoxFuture<'_, Vec<PeerStatus>> {
        Box::pin(async move {
            let items: Vec<StoreItem> = batch
                .items
                .iter()
                .map(|i| {
                    let (namespace, key) = identity_of(&i.identity);
                    StoreItem {
                        object: ObjectDescriptor {
                            key,
                            namespace,
                            buffer: Some(BufferDescriptor {
                                address: i.address as u64,
                                length: i.length,
                                device_id: 0,
                                numa_node: batch.numa_node,
                            }),
                            location_hints: Vec::new(),
                        },
                        registration: batch.registration,
                        numa_node: batch.numa_node,
                        trace: batch.trace,
                        key_trace: i.key_trace,
                        key_span: "key.staging_to_ssd",
                    }
                })
                .collect();
            self.store(items)
                .await
                .into_iter()
                .map(|r| match r.status {
                    QueryStatus::Success => PeerStatus::Success,
                    QueryStatus::FragmentationFull => PeerStatus::FragmentationFull,
                    QueryStatus::CapacityFull => PeerStatus::CapacityFull,
                    _ => PeerStatus::IoError,
                })
                .collect()
        })
    }
}
