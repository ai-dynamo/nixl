// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Outstanding-work counter that keeps the agent reactor spinning: while any
//! [`BusyGuard`] is alive the reactor polls instead of parking. Guards must be dropped
//! to release their unit (a leaked guard keeps the reactor spinning forever); they may
//! be moved to and dropped on any thread.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Outstanding-work counter. Cheap to clone; clones share the count.
#[derive(Debug, Clone, Default)]
pub struct BusyCounter(Arc<AtomicUsize>);

impl BusyCounter {
    /// Current number of outstanding units.
    pub(crate) fn get(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }

    /// True while any unit is outstanding.
    pub(crate) fn busy(&self) -> bool {
        self.get() > 0
    }

    /// Take one unit; released when the guard drops.
    pub(crate) fn guard(&self) -> BusyGuard {
        self.0.fetch_add(1, Ordering::AcqRel);
        BusyGuard(self.0.clone())
    }
}

/// RAII token for one unit of outstanding work.
#[derive(Debug)]
pub struct BusyGuard(Arc<AtomicUsize>);

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_guards() {
        let c = BusyCounter::default();
        assert!(!c.busy());
        let a = c.guard();
        let b = c.clone().guard();
        assert_eq!(c.get(), 2);
        drop(a);
        assert_eq!(c.get(), 1);
        drop(b);
        assert!(!c.busy());
    }
}
