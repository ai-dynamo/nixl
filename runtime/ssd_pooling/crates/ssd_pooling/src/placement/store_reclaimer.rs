// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Approximate LRU (generational clock scan) of stored keys per device.
//!
//! Each device keeps its keys once in a vector with a one-byte age, found through a compact
//! `u32` hash index, and a clock hand that ages keys while it looks for victims. There are no
//! per-key list links: `touch`, `forget` and `seed` are O(1), `victims` is amortized O(1) per
//! returned key. Memory per key is about 55 B including the key itself, see `docs/reclaimer.md`.
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;

use rustc_hash::FxBuildHasher;

use crate::types::{DeviceId, EvictionPolicy};

/// A key together with the device that holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyLocation {
    /// Key bytes.
    pub identity: Vec<u8>,
    /// Device holding the key.
    pub device_id: DeviceId,
}

/// Recency tracking used to pick eviction victims. Agent-thread only (`&mut self` mutation;
/// wrap in `RefCell` when shared).
pub trait StoreReclaimer {
    /// Whether this reclaimer tracks anything.
    fn enabled(&self) -> bool;
    /// Record an access of `identity` on `device_id` (tracking it if new): it becomes less likely
    /// to be a victim.
    fn touch(&mut self, device_id: DeviceId, identity: &[u8]);
    /// Stop tracking `identity`.
    fn forget(&mut self, device_id: DeviceId, identity: &[u8]);
    /// Track recovered keys at the *front* (evicted first), keeping the given order and
    /// leaving already tracked keys where they are.
    fn seed(&mut self, located: &[KeyLocation]);
    /// Up to `limit` approximately least recently used keys of `device_id`, skipping `skip`.
    /// Advances the scan state (hence `&mut self`); keys that are not forgotten may be offered again.
    fn victims(
        &mut self,
        device_id: DeviceId,
        limit: usize,
        skip: &HashSet<Vec<u8>>,
    ) -> Vec<Vec<u8>>;
}

/// Tracks nothing.
#[derive(Default)]
struct NoReclaimer;

impl StoreReclaimer for NoReclaimer {
    fn enabled(&self) -> bool {
        false
    }
    fn touch(&mut self, _: DeviceId, _: &[u8]) {}
    fn forget(&mut self, _: DeviceId, _: &[u8]) {}
    fn seed(&mut self, _: &[KeyLocation]) {}
    fn victims(&mut self, _: DeviceId, _: usize, _: &HashSet<Vec<u8>>) -> Vec<Vec<u8>> {
        Vec::new()
    }
}

/// Highest age. Every access raises the age of a key by one up to this value (a new key starts
/// at 1, a recovered one at 0); each pass of the clock hand lowers it by one and only a key of
/// age 0 is a victim. So a key accessed `MAX_AGE` times survives `MAX_AGE` passes of the hand
/// after its last access, and rarely accessed keys go first even if they were stored late.
const MAX_AGE: u8 = 3;
/// Marks a key picked by the running `victims` call, so it is not returned twice.
const PICKED: u8 = u8::MAX;
/// Empty entry of the index table.
const EMPTY: u32 = u32::MAX;
/// Smallest index table (a power of two).
const MIN_TABLE: usize = 16;

/// A tracked key with its age. Keys live only here (one allocation, no `Rc`).
struct Slot {
    key: Box<[u8]>,
    age: u8,
}

/// Generational clock over the keys of one device.
///
/// `slots` holds the keys in insertion order (removal swaps the last key into the hole);
/// `table` is an open-addressing hash index (linear probing, `u32` slot ids, no stored
/// hashes and no copy of the keys) so that `touch`/`forget` find a key without a list.
#[derive(Default)]
struct DiskClock {
    slots: Vec<Slot>,
    table: Vec<u32>,
    /// Next slot the clock hand looks at.
    hand: usize,
}

fn hash_of(key: &[u8]) -> u64 {
    // Fibonacci mixing on top of Fx: the table index takes the high bits.
    FxBuildHasher
        .hash_one(key)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

impl DiskClock {
    #[cfg(test)]
    fn len(&self) -> usize {
        self.slots.len()
    }

    fn mask(&self) -> usize {
        self.table.len() - 1
    }

    /// First probe position of a key hash.
    fn home(&self, hash: u64) -> usize {
        (hash >> (64 - self.table.len().trailing_zeros())) as usize
    }

    /// Table position and slot of `key`.
    fn find(&self, key: &[u8]) -> Option<(usize, usize)> {
        if self.table.is_empty() {
            return None;
        }
        let mut p = self.home(hash_of(key));
        loop {
            match self.table[p] {
                EMPTY => return None,
                s if &*self.slots[s as usize].key == key => return Some((p, s as usize)),
                _ => p = (p + 1) & self.mask(),
            }
        }
    }

    /// Rebuild the index with `cap` entries (a power of two).
    fn rebuild(&mut self, cap: usize) {
        self.table = vec![EMPTY; cap];
        for s in 0..self.slots.len() {
            let mut p = self.home(hash_of(&self.slots[s].key));
            while self.table[p] != EMPTY {
                p = (p + 1) & self.mask();
            }
            self.table[p] = s as u32;
        }
    }

    fn insert_new(&mut self, key: &[u8], age: u8) {
        // Keep the load of the index at or below 3/4.
        if (self.slots.len() + 1) * 4 > self.table.len() * 3 {
            self.rebuild((self.table.len() * 2).max(MIN_TABLE));
        }
        let mut p = self.home(hash_of(key));
        while self.table[p] != EMPTY {
            p = (p + 1) & self.mask();
        }
        self.table[p] = self.slots.len() as u32;
        self.slots.push(Slot {
            key: key.into(),
            age,
        });
    }

    fn touch(&mut self, key: &[u8]) {
        match self.find(key) {
            Some((_, s)) => self.slots[s].age = (self.slots[s].age + 1).min(MAX_AGE),
            None => self.insert_new(key, 1),
        }
    }

    fn push_front_new(&mut self, key: &[u8]) {
        if self.find(key).is_none() {
            self.insert_new(key, 0);
        }
    }

    fn forget(&mut self, key: &[u8]) {
        let Some((p, s)) = self.find(key) else {
            return;
        };
        self.erase_table_entry(p);
        let last = self.slots.len() - 1;
        if s != last {
            // Point the entry of the key that moves into the hole at its new slot.
            let mut q = self.home(hash_of(&self.slots[last].key));
            while self.table[q] != last as u32 {
                q = (q + 1) & self.mask();
            }
            self.table[q] = s as u32;
        }
        self.slots.swap_remove(s);
        self.shrink();
    }

    /// Empty table position `i` and move later entries of its probe run back (no tombstones).
    fn erase_table_entry(&mut self, mut i: usize) {
        let mut j = i;
        loop {
            self.table[i] = EMPTY;
            loop {
                j = (j + 1) & self.mask();
                let s = self.table[j];
                if s == EMPTY {
                    return;
                }
                let home = self.home(hash_of(&self.slots[s as usize].key));
                // The entry at `j` may move to `i` unless its home lies in (i, j].
                let between = if i <= j {
                    i < home && home <= j
                } else {
                    i < home || home <= j
                };
                if !between {
                    self.table[i] = s;
                    i = j;
                    break;
                }
            }
        }
    }

    /// Give memory back after many removals (a drained device must not keep its peak).
    fn shrink(&mut self) {
        if self.slots.is_empty() {
            *self = Self::default();
            return;
        }
        if self.slots.capacity() > 4 * self.slots.len() + MIN_TABLE {
            self.slots.shrink_to(2 * self.slots.len());
        }
        let wanted = (self.slots.len() * 2).next_power_of_two().max(MIN_TABLE);
        if self.table.len() > 4 * wanted {
            self.rebuild(wanted * 2);
        }
    }

    /// Advance the hand over the keys until `limit` keys of age 0 that are not in `skip` are
    /// found. Every visited key that is not a victim ages by one; keys in `skip` are left
    /// alone. The search ends after a full pass that found and aged nothing.
    fn victims(&mut self, limit: usize, skip: &HashSet<Vec<u8>>) -> Vec<Vec<u8>> {
        let mut picked: Vec<usize> = Vec::new();
        let n = self.slots.len();
        if n == 0 || limit == 0 {
            return Vec::new();
        }
        let mut visited = 0usize;
        let mut progress = false;
        while picked.len() < limit {
            if visited == n {
                if !progress {
                    break;
                }
                visited = 0;
                progress = false;
            }
            if self.hand >= n {
                self.hand = 0;
            }
            let slot = &mut self.slots[self.hand];
            if slot.age != PICKED && !skip.contains(&*slot.key) {
                if slot.age == 0 {
                    slot.age = PICKED;
                    picked.push(self.hand);
                    progress = true;
                } else {
                    slot.age -= 1;
                    progress = true;
                }
            }
            self.hand += 1;
            visited += 1;
        }
        picked
            .into_iter()
            .map(|s| {
                self.slots[s].age = 0;
                self.slots[s].key.to_vec()
            })
            .collect()
    }
}

/// Approximate least-recently-used order per device (generational clock scan).
///
/// Per key it keeps one `u8` age and a 4-byte index entry besides the key. Ordering guarantees:
/// a key accessed more often (up to `MAX_AGE` times) since the hand last passed is never
/// chosen before keys accessed less; among keys of the same age the order is the insertion
/// order, not the exact access order.
#[derive(Default)]
struct ClockReclaimer {
    disks: HashMap<DeviceId, DiskClock>,
}

impl ClockReclaimer {
    /// Empty tracker.
    fn new() -> Self {
        Self::default()
    }

    /// Number of keys tracked on `device_id`.
    #[cfg(test)]
    fn len(&self, device_id: DeviceId) -> usize {
        self.disks.get(&device_id).map_or(0, DiskClock::len)
    }
}

impl StoreReclaimer for ClockReclaimer {
    fn enabled(&self) -> bool {
        true
    }

    fn touch(&mut self, device_id: DeviceId, identity: &[u8]) {
        self.disks.entry(device_id).or_default().touch(identity);
    }

    fn forget(&mut self, device_id: DeviceId, identity: &[u8]) {
        if let Some(d) = self.disks.get_mut(&device_id) {
            d.forget(identity);
        }
    }

    fn seed(&mut self, located: &[KeyLocation]) {
        for loc in located {
            self.disks
                .entry(loc.device_id)
                .or_default()
                .push_front_new(&loc.identity);
        }
    }

    fn victims(
        &mut self,
        device_id: DeviceId,
        limit: usize,
        skip: &HashSet<Vec<u8>>,
    ) -> Vec<Vec<u8>> {
        self.disks
            .get_mut(&device_id)
            .map_or_else(Vec::new, |d| d.victims(limit, skip))
    }
}

/// Build the reclaimer for `policy`.
pub fn make_store_reclaimer(policy: EvictionPolicy) -> Box<dyn StoreReclaimer> {
    match policy {
        EvictionPolicy::Lru => Box::new(ClockReclaimer::new()),
        EvictionPolicy::None => Box::new(NoReclaimer),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(s: &str) -> Vec<u8> {
        s.as_bytes().to_vec()
    }
    fn none() -> HashSet<Vec<u8>> {
        HashSet::new()
    }
    fn loc(s: &str, d: DeviceId) -> KeyLocation {
        KeyLocation {
            identity: k(s),
            device_id: d,
        }
    }
    fn name(i: usize) -> Vec<u8> {
        format!("k{i}").into_bytes()
    }

    /// Evict `n` keys like the reclaimer does: ask for victims, then forget them.
    fn evict(r: &mut ClockReclaimer, dev: DeviceId, n: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        while out.len() < n {
            let v = r.victims(dev, n - out.len(), &none());
            if v.is_empty() {
                break;
            }
            for key in &v {
                r.forget(dev, key);
            }
            out.extend(v);
        }
        out
    }

    #[test]
    fn untouched_keys_are_evicted_in_insertion_order_and_seeded_keys_first() {
        let mut r = ClockReclaimer::new();
        r.touch(1, b"a");
        r.touch(1, b"b");
        r.touch(2, b"x");
        r.seed(&[loc("r1", 1), loc("a", 1), loc("r2", 1)]); // a is tracked already.
        assert_eq!(r.len(1), 4);
        let v = r.victims(1, 10, &none());
        assert_eq!(v.len(), 4);
        assert_eq!(&v[..2], &[k("r1"), k("r2")]); // recovered keys go first
        assert_eq!(&v[2..], &[k("a"), k("b")]);
        assert_eq!(r.victims(2, 5, &none()), vec![k("x")]);
        assert!(r.victims(3, 5, &none()).is_empty());
    }

    #[test]
    fn victims_are_distinct_and_respect_limit_and_skip() {
        let mut r = ClockReclaimer::new();
        for i in 0..10 {
            r.touch(1, &name(i));
        }
        let skip: HashSet<_> = [name(0), name(1)].into();
        let v = r.victims(1, 3, &skip);
        assert_eq!(v, vec![name(2), name(3), name(4)]);
        assert!(r.victims(1, 0, &none()).is_empty());
        // Asking for more than exist returns each key once.
        let all = r.victims(1, 100, &skip);
        let set: HashSet<_> = all.iter().cloned().collect();
        assert_eq!(all.len(), 8);
        assert_eq!(set.len(), 8);
        assert!(!set.contains(&name(0)) && !set.contains(&name(1)));
    }

    #[test]
    fn hot_keys_survive_while_cold_keys_exist() {
        let mut r = ClockReclaimer::new();
        for i in 0..1000 {
            r.touch(1, &name(i));
        }
        // Evict 500 keys, re-touching the hot ones (the last 100 inserted) after every batch.
        // Keys of equal age leave in insertion order, so hot keys that were inserted first
        // would go in the first batch, before any touch could separate them from the rest.
        let mut evicted = HashSet::new();
        while evicted.len() < 500 {
            for key in r.victims(1, 32, &none()) {
                r.forget(1, &key);
                evicted.insert(key);
            }
            for i in 900..1000 {
                r.touch(1, &name(i));
            }
        }
        for i in 900..1000 {
            assert!(!evicted.contains(&name(i)), "hot key {i} evicted");
        }
        assert_eq!(r.len(1), 500 - (evicted.len() - 500));
    }

    #[test]
    fn a_recently_touched_key_outlives_older_untouched_ones() {
        let mut r = ClockReclaimer::new();
        for i in 0..8 {
            r.touch(1, &name(i));
        }
        // Age everything once, then touch k0: it is the youngest now.
        assert!(!r.victims(1, 1, &none()).is_empty());
        r.touch(1, &name(0));
        let order = evict(&mut r, 1, 8);
        assert_eq!(order.len(), 8);
        assert_eq!(order.last(), Some(&name(0)));
    }

    #[test]
    fn skipped_keys_are_not_aged_and_come_back_when_not_skipped() {
        let mut r = ClockReclaimer::new();
        for i in 0..4 {
            r.touch(1, &name(i));
        }
        let skip: HashSet<_> = [name(0)].into();
        for _ in 0..10 {
            let v = r.victims(1, 4, &skip);
            assert_eq!(v, vec![name(1), name(2), name(3)]);
        }
        // Only skipped keys left: nothing, and no endless scan.
        for i in 1..4 {
            r.forget(1, &name(i));
        }
        assert!(r.victims(1, 4, &skip).is_empty());
        assert_eq!(r.victims(1, 4, &none()), vec![name(0)]);
    }

    #[test]
    fn victims_that_are_not_removed_are_offered_again() {
        let mut r = ClockReclaimer::new();
        r.touch(1, b"a");
        r.touch(1, b"b");
        assert_eq!(r.victims(1, 1, &none()), vec![k("a")]);
        // `a` was busy and is still tracked; asking again may return it (callers pass `skip`).
        let again = r.victims(1, 2, &none());
        assert_eq!(again.len(), 2);
    }

    #[test]
    fn capacity_edges_empty_single_and_full_drain() {
        let mut r = ClockReclaimer::new();
        assert!(r.victims(1, 4, &none()).is_empty());
        r.forget(1, b"missing"); // unknown device
        r.touch(1, b"only");
        r.forget(1, b"missing"); // unknown key on a known device
        assert_eq!(r.victims(1, 4, &none()), vec![k("only")]);
        r.forget(1, b"only");
        assert_eq!(r.len(1), 0);
        assert!(r.victims(1, 4, &none()).is_empty());
        r.touch(1, b"z"); // usable again after draining
        assert_eq!(r.victims(1, 4, &none()), vec![k("z")]);
        // Many keys: index growth, a full drain and shrinking back.
        for i in 0..5000 {
            r.touch(1, &name(i));
        }
        let drained = evict(&mut r, 1, 10_000);
        assert_eq!(drained.len(), 5001);
        assert_eq!(r.len(1), 0);
        assert!(r.disks[&1].table.is_empty());
        assert_eq!(r.disks[&1].slots.capacity(), 0);
    }

    #[test]
    fn memory_is_given_back_after_mass_removal() {
        let mut r = ClockReclaimer::new();
        for i in 0..10_000 {
            r.touch(1, &name(i));
        }
        for i in 100..10_000 {
            r.forget(1, &name(i));
        }
        let d = &r.disks[&1];
        assert_eq!(d.len(), 100);
        assert!(d.slots.capacity() <= 4 * 100 + MIN_TABLE);
        assert!(d.table.len() <= 4096);
        for i in 0..100 {
            assert!(d.find(&name(i)).is_some());
        }
    }

    #[test]
    fn no_reclaimer_tracks_nothing() {
        let mut none_r = make_store_reclaimer(EvictionPolicy::None);
        none_r.touch(1, b"a");
        none_r.seed(&[loc("a", 1)]);
        none_r.forget(1, b"a");
        assert!(!none_r.enabled());
        assert!(none_r.victims(1, 5, &none()).is_empty());
        assert!(make_store_reclaimer(EvictionPolicy::Lru).enabled());
    }

    #[test]
    fn index_stays_consistent_with_a_set_model() {
        // Deterministic pseudo-random operations compared with a set; every tracked key must
        // be findable and every victim tracked and distinct.
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut r = ClockReclaimer::new();
        let mut model: HashSet<Vec<u8>> = HashSet::new();
        for step in 0..20_000 {
            let key = format!("key-{}", next() % 300).into_bytes();
            match next() % 5 {
                0 | 1 => {
                    r.touch(7, &key);
                    model.insert(key);
                }
                2 => {
                    r.forget(7, &key);
                    model.remove(&key);
                }
                3 => {
                    r.seed(&[loc(std::str::from_utf8(&key).unwrap(), 7)]);
                    model.insert(key);
                }
                _ => {
                    let v = r.victims(7, 1 + (next() % 40) as usize, &none());
                    let set: HashSet<_> = v.iter().cloned().collect();
                    assert_eq!(set.len(), v.len(), "duplicate victim at step {step}");
                    assert!(v.iter().all(|x| model.contains(x)));
                    for x in v {
                        if next() % 2 == 0 {
                            r.forget(7, &x);
                            model.remove(&x);
                        }
                    }
                }
            }
            assert_eq!(r.len(7), model.len());
            if step % 500 == 0 {
                let d = r.disks.get(&7);
                for key in &model {
                    assert!(d.unwrap().find(key).is_some());
                }
            }
        }
    }
}
