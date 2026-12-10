// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Remote segment metadata that transfers need.
//!
//! A transfer to or from a Manager-placed slot needs the metadata its peer
//! registered for that segment and pool epoch. The cache is shared by all
//! shards. On a miss the operation sends its own query to the Manager and
//! passes the answer to [`PeerMetadataCache::on_answer`].
//!
//! TODO: operations that miss on the same segment at the same time each send
//! a query. Send a single Manager request for all of them and wake each
//! waiting operation with the answer.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use nixl_store_types::internal::{
    PoolEpoch, SegmentRef, StableMetadataQueryResponse, StableSegmentMetadata,
};

use super::{Outcome, read_lock, write_lock};

/// One registration incarnation of a remote segment.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PeerMetadataKey {
    segment: SegmentRef,
    pool_epoch: PoolEpoch,
}

/// Metadata checked to belong to one segment incarnation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedPeer {
    segment: SegmentRef,
    metadata: Arc<StableSegmentMetadata>,
}

impl ResolvedPeer {
    /// Returns the peer and segment this metadata describes.
    pub const fn segment(&self) -> SegmentRef {
        self.segment
    }

    /// Returns the pool epoch the metadata is valid for.
    pub fn pool_epoch(&self) -> PoolEpoch {
        self.metadata.pool_epoch()
    }

    /// Returns the incarnation this metadata is valid for.
    fn metadata_key(&self) -> PeerMetadataKey {
        PeerMetadataKey {
            segment: self.segment,
            pool_epoch: self.pool_epoch(),
        }
    }

    /// Returns the registered metadata.
    pub fn metadata(&self) -> &StableSegmentMetadata {
        &self.metadata
    }
}

/// A cached peer and the tick of its last use.
#[derive(Debug)]
struct Entry {
    peer: ResolvedPeer,
    last_used: AtomicU64,
}

/// Remote segment metadata keyed by segment incarnation.
///
/// When full, it evicts the entry that was used least recently. A lookup only
/// takes the read lock: it records its use with an atomic tick, so the order
/// is approximate when lookups race.
#[derive(Debug)]
pub struct PeerMetadataCache {
    capacity: usize,
    /// The source of use ticks.
    clock: AtomicU64,
    entries: RwLock<HashMap<PeerMetadataKey, Entry>>,
}

impl PeerMetadataCache {
    /// Creates an empty cache that keeps at most `capacity` entries, evicting
    /// the least recently used first.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            clock: AtomicU64::new(0),
            entries: RwLock::new(HashMap::new()),
        }
    }

    /// Returns a fresh tick, later than every tick given before.
    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Stores `peer` as just used, evicting the least recently used entry if
    /// that goes beyond the capacity.
    fn insert(&self, peer: ResolvedPeer) {
        let entry = Entry {
            last_used: AtomicU64::new(self.tick()),
            peer,
        };
        // A new key grows the cache by one at most, and a replacement does not
        // grow it, so one entry is displaced at most.
        let displaced = {
            let mut entries = write_lock(&self.entries);
            let replaced = entries.insert(entry.peer.metadata_key(), entry);
            replaced.or_else(|| {
                if entries.len() <= self.capacity {
                    return None;
                }
                let oldest = entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used.load(Ordering::Relaxed))
                    .map(|(key, _)| *key)?;
                entries.remove(&oldest)
            })
        };
        // Dropping it may free the metadata, which the lock need not wait for.
        drop(displaced);
    }

    /// Stores metadata the NSClient already knows, such as its own segments at
    /// registration. The entry is keyed by the epoch the metadata carries.
    pub fn seed(&self, segment: SegmentRef, metadata: StableSegmentMetadata) {
        self.insert(ResolvedPeer {
            segment,
            metadata: Arc::new(metadata),
        });
    }

    /// Returns the metadata of `segment` at `pool_epoch`, if it is cached, and
    /// counts it as just used.
    pub fn lookup(&self, segment: SegmentRef, pool_epoch: PoolEpoch) -> Option<ResolvedPeer> {
        let key = PeerMetadataKey {
            segment,
            pool_epoch,
        };
        let entries = read_lock(&self.entries);
        let entry = entries.get(&key)?;
        entry.last_used.store(self.tick(), Ordering::Relaxed);
        Some(entry.peer.clone())
    }

    /// Takes in the Manager's answer to the query for `segment`.
    ///
    /// Caches the metadata, under the epoch it carries. Returns it only if
    /// that is `pool_epoch`, the epoch the caller expects; otherwise the
    /// result is [`Outcome::StalePlacement`]. A refused query gives
    /// [`Outcome::PeerMetadataUnavailable`].
    pub fn on_answer(
        &self,
        segment: SegmentRef,
        pool_epoch: PoolEpoch,
        response: StableMetadataQueryResponse,
    ) -> Result<ResolvedPeer, Outcome> {
        let expected = PeerMetadataKey {
            segment,
            pool_epoch,
        };
        let metadata = match response {
            StableMetadataQueryResponse::Metadata(metadata) => metadata,
            StableMetadataQueryResponse::Rejected { error } => {
                return Err(Outcome::PeerMetadataUnavailable(error));
            }
        };
        let peer = ResolvedPeer {
            segment,
            metadata: Arc::new(metadata),
        };
        self.insert(peer.clone());
        if peer.metadata_key() == expected {
            Ok(peer)
        } else {
            Err(Outcome::StalePlacement)
        }
    }
}

#[cfg(test)]
mod tests {
    use nixl_store_types::internal::{
        AllocationAuthority, MemoryType, NixlRemoteDescriptor, PeerId, SegmentId,
        StableMetadataQueryRpcError,
    };

    use super::*;

    fn segment(peer: u64, id: u64) -> SegmentRef {
        SegmentRef::new(
            PeerId::new(peer),
            SegmentId::try_new(id, AllocationAuthority::Manager).unwrap(),
        )
    }

    fn metadata(epoch: u64) -> StableSegmentMetadata {
        StableSegmentMetadata::new(
            PoolEpoch::new(epoch),
            NixlRemoteDescriptor::new(0x1000, 0, MemoryType::CpuDram, "peer".to_owned()),
            vec![1],
            vec![2],
        )
    }

    fn answer(epoch: u64) -> StableMetadataQueryResponse {
        StableMetadataQueryResponse::Metadata(metadata(epoch))
    }

    #[test]
    fn cache_handles_seeded_queried_stale_and_refused_metadata() {
        let cache = PeerMetadataCache::new(4);
        cache.seed(segment(1, 1), metadata(3));
        let peer = cache.lookup(segment(1, 1), PoolEpoch::new(3)).unwrap();
        assert_eq!(peer.segment(), segment(1, 1));
        assert_eq!(peer.pool_epoch(), PoolEpoch::new(3));
        assert_eq!(peer.metadata().pool_epoch(), PoolEpoch::new(3));
        assert!(cache.lookup(segment(1, 1), PoolEpoch::new(4)).is_none());
        let cache = PeerMetadataCache::new(4);
        let target = segment(1, 1);
        let peer = cache
            .on_answer(target, PoolEpoch::new(1), answer(1))
            .unwrap();
        assert_eq!(peer.segment(), target);
        assert_eq!(peer.pool_epoch(), PoolEpoch::new(1));
        assert!(cache.lookup(target, PoolEpoch::new(1)).is_some());
        let cache = PeerMetadataCache::new(4);
        let target = segment(1, 1);
        assert_eq!(
            cache
                .on_answer(target, PoolEpoch::new(1), answer(2))
                .unwrap_err(),
            Outcome::StalePlacement
        );
        // The newer incarnation serves later lookups.
        assert!(cache.lookup(target, PoolEpoch::new(2)).is_some());
        assert!(cache.lookup(target, PoolEpoch::new(1)).is_none());
        let cache = PeerMetadataCache::new(4);
        let error = StableMetadataQueryRpcError::UnknownSegment;
        let answer = StableMetadataQueryResponse::Rejected { error };
        assert_eq!(
            cache
                .on_answer(segment(1, 1), PoolEpoch::new(1), answer)
                .unwrap_err(),
            Outcome::PeerMetadataUnavailable(error)
        );
        assert!(read_lock(&cache.entries).is_empty());

        let cache = PeerMetadataCache::new(2);
        cache.seed(segment(1, 1), metadata(1));
        cache.seed(segment(1, 2), metadata(1));
        cache.seed(segment(1, 3), metadata(1));
        assert_eq!(read_lock(&cache.entries).len(), 2);
        assert!(cache.lookup(segment(1, 1), PoolEpoch::new(1)).is_none());
        assert!(cache.lookup(segment(1, 3), PoolEpoch::new(1)).is_some());
    }

    #[test]
    fn the_least_recently_used_entry_is_evicted_first() {
        let cache = PeerMetadataCache::new(2);
        let (first, second, third) = (segment(1, 1), segment(1, 2), segment(1, 3));
        cache.seed(first, metadata(1));
        cache.seed(second, metadata(1));
        // Using the older entry keeps it, so the other one is evicted.
        assert!(cache.lookup(first, PoolEpoch::new(1)).is_some());
        cache.seed(third, metadata(1));
        assert!(cache.lookup(first, PoolEpoch::new(1)).is_some());
        assert!(cache.lookup(second, PoolEpoch::new(1)).is_none());
        assert!(cache.lookup(third, PoolEpoch::new(1)).is_some());
    }
}
