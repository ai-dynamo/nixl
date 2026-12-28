// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::handles::Token;
use nixl_store_types::internal::RecordIndex;

/// Waiting tokens parked by record index, so a wakeup finds its token without a
/// scan. Indices are dense and each has at most one waiting token.
///
/// A wakeup can arrive while its token is out of the slab: after dispatch, or
/// after a publication notified the other role, before the caller parks the new
/// token. `take` remembers that miss, and the next `park` on that index hands
/// the token back for an immediate poll instead of losing the wakeup. A stale
/// hint costs at most one extra poll.
pub struct Outstanding<T> {
    slots: Vec<Slot<T>>,
}
enum Slot<T> {
    Empty,
    Missed,
    Waiting(T),
}
impl<T: Token> Outstanding<T> {
    pub fn new(capacity: u32) -> Self {
        Self {
            slots: (0..capacity).map(|_| Slot::Empty).collect(),
        }
    }
    /// The token parked at a ready index. Without one, records the missed wakeup.
    pub fn take(&mut self, index: RecordIndex) -> Option<T> {
        let slot = self.slots.get_mut(index.get() as usize)?;
        match std::mem::replace(slot, Slot::Missed) {
            Slot::Waiting(token) => {
                *slot = Slot::Empty;
                Some(token)
            }
            Slot::Empty | Slot::Missed => None,
        }
    }
    /// Parks a Waiting token. `Ok(Some(token))` returns it because a wakeup
    /// arrived while it was out: poll it now. `Err` returns a token whose index
    /// is out of range or already holds one, which is a caller bug.
    pub fn park(&mut self, token: T) -> Result<Option<T>, T> {
        let Some(slot) = self.slots.get_mut(token.assignment().index.get() as usize) else {
            return Err(token);
        };
        match slot {
            Slot::Waiting(_) => Err(token),
            Slot::Missed => {
                *slot = Slot::Empty;
                Ok(Some(token))
            }
            Slot::Empty => {
                *slot = Slot::Waiting(token);
                Ok(None)
            }
        }
    }
    /// Removes every parked token, for attachment teardown.
    pub fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.slots
            .iter_mut()
            .filter_map(|slot| match std::mem::replace(slot, Slot::Empty) {
                Slot::Waiting(token) => Some(token),
                Slot::Empty | Slot::Missed => None,
            })
    }
}
