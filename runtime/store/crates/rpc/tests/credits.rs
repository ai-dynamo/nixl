// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use nixl_store_rpc::{CreditPermit, CreditPool};

fn reserve(pool: &Arc<CreditPool>, account: u64, count: usize) -> Option<Vec<CreditPermit>> {
    pool.reserve_with(account, count, std::convert::identity)
}

#[test]
fn reservations_are_all_or_nothing_under_global_and_account_limits() {
    let pool = CreditPool::new(5, 3);
    let mut first = reserve(&pool, 11, 3).unwrap();
    assert_eq!(first.len(), 3);
    assert_eq!(pool.used(), 3);
    assert_eq!(pool.used_by(11), 3);
    assert!(reserve(&pool, 11, 1).is_none());
    assert!(reserve(&pool, 12, 3).is_none());
    assert_eq!(pool.used(), 3);
    assert_eq!(pool.used_by(12), 0);

    let second = reserve(&pool, 12, 2).unwrap();
    assert_eq!(pool.used(), 5);
    assert_eq!(pool.used_by(12), 2);
    assert!(reserve(&pool, 13, 1).is_none());

    drop(first.pop());
    assert_eq!(pool.used(), 4);
    assert_eq!(pool.used_by(11), 2);
    let replacement = reserve(&pool, 13, 1).unwrap();
    assert_eq!(pool.used(), 5);

    drop(first);
    drop(second);
    drop(replacement);
    assert_eq!(pool.used(), 0);
    for account in [11, 12, 13] {
        assert_eq!(pool.used_by(account), 0);
        drop(reserve(&pool, account, 3).unwrap());
    }
}

#[test]
fn zero_credit_reservation_uses_no_capacity() {
    for (capacity, per_account_capacity) in [(0, 0), (0, 3), (3, 0)] {
        let pool = CreditPool::new(capacity, per_account_capacity);
        assert!(reserve(&pool, 11, 0).unwrap().is_empty());
        assert!(reserve(&pool, 11, 1).is_none());
        assert_eq!(pool.used(), 0);
        assert_eq!(pool.used_by(11), 0);
    }
}

#[test]
fn excessive_counts_do_not_overflow_or_change_accounting() {
    let pool = CreditPool::new(usize::MAX, usize::MAX);
    let first = reserve(&pool, 11, 1).unwrap();
    assert!(reserve(&pool, 11, usize::MAX).is_none());
    assert!(reserve(&pool, 12, usize::MAX).is_none());
    assert_eq!(pool.used(), 1);
    assert_eq!(pool.used_by(11), 1);
    assert_eq!(pool.used_by(12), 0);
    drop(first);
    assert_eq!(pool.used(), 0);

    let small = CreditPool::new(2, 1);
    assert!(reserve(&small, 11, usize::MAX).is_none());
    assert_eq!(small.used(), 0);
}

#[test]
fn permit_vector_capacity_failure_leaves_the_pool_usable() {
    let pool = CreditPool::new(usize::MAX, usize::MAX);
    assert!(reserve(&pool, 11, usize::MAX).is_none());
    assert_eq!(pool.used(), 0);
    assert_eq!(pool.used_by(11), 0);

    let permit = reserve(&pool, 11, 1).unwrap();
    assert_eq!(pool.used(), 1);
    assert_eq!(pool.used_by(11), 1);
    drop(permit);
    assert_eq!(pool.used(), 0);
}

#[test]
fn panicking_wrapper_releases_issued_and_unissued_credits() {
    let pool = CreditPool::new(5, 4);
    let same_account = reserve(&pool, 11, 1).unwrap();
    let other_account = reserve(&pool, 12, 1).unwrap();

    let result = std::panic::catch_unwind(|| {
        let mut wrapped = 0;
        pool.reserve_with(11, 3, |permit| {
            wrapped += 1;
            assert_ne!(wrapped, 2, "wrapper failed");
            (permit, wrapped)
        })
    });

    assert!(result.is_err());
    assert_eq!(pool.used(), 2);
    assert_eq!(pool.used_by(11), 1);
    assert_eq!(pool.used_by(12), 1);
    let restored = reserve(&pool, 11, 3).unwrap();
    assert_eq!(pool.used(), 5);
    drop((restored, same_account, other_account));
    assert_eq!(pool.used(), 0);
}

#[test]
fn moving_a_permit_preserves_its_pool_until_the_permit_is_dropped() {
    let pool = CreditPool::new(1, 1);
    let unrelated = CreditPool::new(1, 1);
    let permit = reserve(&pool, 11, 1).unwrap().pop().unwrap();
    assert!(permit.belongs_to(&pool));
    assert!(!permit.belongs_to(&unrelated));

    let weak = std::sync::Arc::downgrade(&pool);
    drop(pool);
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || sender.send(permit).unwrap())
        .join()
        .unwrap();
    let permit = receiver.recv().unwrap();
    assert_eq!(weak.upgrade().unwrap().used(), 1);
    drop(permit);
    assert!(weak.upgrade().is_none());
}

#[test]
fn concurrent_reservations_cannot_overbook_one_account() {
    let pool = CreditPool::new(3, 2);
    let (sender, receiver) = mpsc::channel();
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let pool = pool.clone();
            let sender = sender.clone();
            thread::spawn(move || sender.send(reserve(&pool, 11, 2)).unwrap())
        })
        .collect();
    drop(sender);
    // Successful reservations stay held in these received results while all
    // other threads attempt to reserve the same account's capacity.
    let results: Vec<_> = (0..8)
        .map(|_| receiver.recv_timeout(Duration::from_secs(5)).unwrap())
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(results.iter().filter(|result| result.is_some()).count(), 1);
    assert_eq!(pool.used(), 2);
    assert_eq!(pool.used_by(11), 2);
    let other_account = reserve(&pool, 12, 1).unwrap();
    assert_eq!(pool.used(), 3);

    drop(results);
    drop(other_account);
    assert_eq!(pool.used(), 0);
    assert_eq!(pool.used_by(11), 0);
    assert_eq!(pool.used_by(12), 0);
}
