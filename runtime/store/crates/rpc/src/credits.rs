// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// Request capacity shared by an RPC instance, with a limit for each account.
/// NSClient uses one account; Manager uses a peer ID as the account.
#[derive(Debug)]
pub struct CreditPool {
    capacity: usize,
    per_account_capacity: usize,
    counts: Mutex<Counts>,
}

#[derive(Debug, Default)]
struct Counts {
    used: usize,
    accounts: HashMap<u64, usize>,
}

impl CreditPool {
    pub fn new(capacity: usize, per_account_capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            per_account_capacity,
            counts: Mutex::new(Counts::default()),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Counts> {
        self.counts.lock().expect("RPC credit state poisoned")
    }

    /// Reserves all requested credits and wraps each permit directly in the
    /// returned vector. A failed reservation leaves the pool unchanged. A
    /// request for zero credits returns an empty vector.
    ///
    /// The wrapper runs after the pool lock is released. If it panics, the pool
    /// releases the credits that have yet to become permits.
    pub fn reserve_with<T>(
        self: &Arc<Self>,
        account: u64,
        count: usize,
        mut wrap: impl FnMut(CreditPermit) -> T,
    ) -> Option<Vec<T>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let mut counts = self.lock();
        let account_used = counts.accounts.get(&account).copied().unwrap_or(0);
        if count > self.capacity - counts.used || count > self.per_account_capacity - account_used {
            return None;
        }
        // Reserve storage before charging quota so allocation failure leaves
        // the counts unchanged.
        let mut credits = Vec::new();
        if let Err(error) = credits.try_reserve_exact(count) {
            drop(counts);
            tracing::error!(count, %error, "RPC credit reservation allocation failed");
            return None;
        }
        counts.used += count;
        *counts.accounts.entry(account).or_default() += count;
        // Unlock before constructing the new permits. Dropping one would
        // acquire the pool mutex again.
        drop(counts);

        let mut unissued = UnissuedCredits {
            pool: self,
            account,
            remaining: count,
        };
        for _ in 0..count {
            let permit = CreditPermit {
                pool: self.clone(),
                account,
            };
            unissued.remaining -= 1;
            credits.push(wrap(permit));
        }
        Some(credits)
    }

    fn release(&self, account: u64, count: usize) {
        if count == 0 {
            return;
        }
        let mut counts = self.lock();
        counts.used -= count;
        let account_used = counts
            .accounts
            .get_mut(&account)
            .expect("a credit reserves its account");
        *account_used -= count;
        if *account_used == 0 {
            counts.accounts.remove(&account);
        }
    }

    /// Number of credits held by all accounts, including credits outside queues.
    pub fn used(&self) -> usize {
        self.lock().used
    }

    /// Number of credits held by one account.
    pub fn used_by(&self, account: u64) -> usize {
        self.lock().accounts.get(&account).copied().unwrap_or(0)
    }
}

/// Returns the reserved balance if wrapping stops before issuing every permit.
struct UnissuedCredits<'a> {
    pool: &'a CreditPool,
    account: u64,
    remaining: usize,
}

impl Drop for UnissuedCredits<'_> {
    fn drop(&mut self) {
        self.pool.release(self.account, self.remaining);
    }
}

/// One owned reservation. Moving it between a caller, request, and response does
/// not change accounting; dropping it returns the credit to its original pool.
#[derive(Debug)]
pub struct CreditPermit {
    pool: Arc<CreditPool>,
    account: u64,
}

impl CreditPermit {
    pub fn belongs_to(&self, pool: &Arc<CreditPool>) -> bool {
        Arc::ptr_eq(&self.pool, pool)
    }
}

impl Drop for CreditPermit {
    fn drop(&mut self) {
        self.pool.release(self.account, 1);
    }
}
