// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::LocalFailure;
use std::{
    future::Future,
    mem::ManuallyDrop,
    pin::Pin,
    sync::{Arc, Condvar, Mutex},
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};
struct Value<T> {
    ready: Option<T>,
    observers: Vec<Option<Waker>>,
    free: Vec<usize>,
}
pub(crate) struct ResultState<T> {
    value: Mutex<Value<T>>,
    changed: Condvar,
    // Retain only the identity allocation, not attachment resources.
    owner: Option<Arc<()>>,
}
/// Observes private results only. Dropping an observer does not cancel work.
/// A Future is Rust's interface for asynchronous readiness observation.
pub struct OperationHandle<T> {
    state: ManuallyDrop<Arc<ResultState<T>>>,
    pid: u32,
    slot: Option<usize>,
}
pub(crate) fn pair<T>(owner: Option<Arc<()>>) -> (OperationHandle<T>, Arc<ResultState<T>>) {
    let state = Arc::new(ResultState {
        value: Mutex::new(Value {
            ready: None,
            observers: Vec::new(),
            free: Vec::new(),
        }),
        changed: Condvar::new(),
        owner,
    });
    (
        OperationHandle {
            state: ManuallyDrop::new(state.clone()),
            pid: std::process::id(),
            slot: None,
        },
        state,
    )
}
pub(crate) fn ready<T>(value: T) -> OperationHandle<T> {
    let (handle, state) = pair(None);
    state.publish(value);
    handle
}
impl<T> ResultState<T> {
    fn in_callback(&self) -> bool {
        self.owner
            .as_ref()
            .is_some_and(|owner| crate::copy::in_session(Arc::as_ptr(owner) as usize))
    }
    pub fn publish(&self, value: T) {
        let observers = {
            let mut state = self.value.lock().unwrap_or_else(|e| e.into_inner());
            if state.ready.is_some() {
                return;
            }
            state.ready = Some(value);
            state.free.clear();
            std::mem::take(&mut state.observers)
        };
        self.changed.notify_all();
        // User wake code runs after unlock. One panic cannot stop the coordinator.
        for observer in observers.into_iter().flatten() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer.wake()));
        }
    }
}
impl<T> Clone for OperationHandle<T> {
    fn clone(&self) -> Self {
        // Cloning only increments an Arc counter; no lock or IPC is touched.
        Self {
            state: ManuallyDrop::new(Arc::clone(&self.state)),
            pid: self.pid,
            slot: None,
        }
    }
}
impl<T> Drop for OperationHandle<T> {
    fn drop(&mut self) {
        if std::process::id() == self.pid {
            let old = self.slot.take().and_then(|slot| {
                let mut value = self.state.value.lock().unwrap_or_else(|e| e.into_inner());
                let old = value.observers.get_mut(slot).and_then(Option::take);
                if old.is_some() {
                    value.free.push(slot);
                }
                old
            });
            drop(old); // executor destruction can run user code, outside the lock
            // SAFETY: dropped exactly once, only in the creating process.
            unsafe {
                ManuallyDrop::drop(&mut self.state);
            }
        }
        // In a fork child, leak inherited state instead of touching locks or wakers.
    }
}
impl<T: Clone> OperationHandle<T> {
    /// Wait for readiness. A callback or retained-context destructor cannot wait
    /// on a pending handle from its own attachment; this returns Reentry.
    pub fn wait(&self) -> Result<T, LocalFailure> {
        if std::process::id() != self.pid {
            return Err(LocalFailure::PostFork);
        }
        let mut value = self.state.value.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(result) = &value.ready {
                return Ok(result.clone());
            }
            if self.state.in_callback() {
                return Err(LocalFailure::Reentry);
            }
            value = self
                .state
                .changed
                .wait(value)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
    /// None means not ready. Pending same-attachment callback waits return Reentry,
    /// including a zero timeout. Neither outcome cancels work or ends its memory obligations.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<Option<T>, LocalFailure> {
        if std::process::id() != self.pid {
            return Err(LocalFailure::PostFork);
        }
        let until = Instant::now().checked_add(timeout);
        let mut value = self.state.value.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(result) = &value.ready {
                return Ok(Some(result.clone()));
            }
            if self.state.in_callback() {
                return Err(LocalFailure::Reentry);
            }
            let left = until.map_or(timeout, |end| end.saturating_duration_since(Instant::now()));
            if left.is_zero() {
                return Ok(None);
            }
            let (next, status) = self
                .state
                .changed
                .wait_timeout(value, left)
                .unwrap_or_else(|e| e.into_inner());
            value = next;
            if status.timed_out() && value.ready.is_none() {
                return Ok(None);
            }
        }
    }
}
impl<T: Clone> Future for OperationHandle<T> {
    type Output = Result<T, LocalFailure>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if std::process::id() != this.pid {
            return Poll::Ready(Err(LocalFailure::PostFork));
        }
        // Clone, replace and destroy executor state outside the result lock.
        let mut observer = Some(cx.waker().clone());
        let mut old = None;
        let result = {
            let mut value = this.state.value.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(result) = &value.ready {
                this.slot = None;
                Some(result.clone())
            } else {
                if let Some(slot) = this.slot {
                    old = std::mem::replace(&mut value.observers[slot], observer.take());
                } else {
                    let slot = if let Some(slot) = value.free.pop() {
                        value.observers[slot] = observer.take();
                        slot
                    } else {
                        value.observers.push(observer.take());
                        value.observers.len() - 1
                    };
                    this.slot = Some(slot);
                }
                None
            }
        };
        drop(old);
        result.map_or(Poll::Pending, |result| Poll::Ready(Ok(result)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Wake, Waker};
    struct Observer {
        wakes: Arc<AtomicUsize>,
        panic: bool,
        state: std::sync::Weak<ResultState<i32>>,
    }
    impl Wake for Observer {
        fn wake(self: Arc<Self>) {
            assert!(
                self.state.upgrade().unwrap().value.try_lock().is_ok(),
                "wake ran under the result lock"
            );
            self.wakes.fetch_add(1, Ordering::Relaxed);
            assert!(!self.panic, "test observer panic");
        }
    }

    #[test]
    fn replacing_and_dropping_a_future_releases_its_old_executor() {
        let (mut handle, state) = pair::<i32>(None);
        let old = Arc::new(Observer {
            wakes: Arc::new(AtomicUsize::new(0)),
            panic: false,
            state: Arc::downgrade(&state),
        });
        let waker = Waker::from(old.clone());
        assert!(
            Pin::new(&mut handle)
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
        drop(waker);
        let next = Arc::new(Observer {
            wakes: Arc::new(AtomicUsize::new(0)),
            panic: false,
            state: Arc::downgrade(&state),
        });
        let waker = Waker::from(next.clone());
        assert!(
            Pin::new(&mut handle)
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
        assert_eq!(
            Arc::strong_count(&old),
            1,
            "stale executor was retained after repoll"
        );
        drop(waker);
        drop(handle);
        assert_eq!(
            Arc::strong_count(&next),
            1,
            "dropped observer retained its executor"
        );
        state.publish(1);
    }
    #[test]
    fn readiness_wakes_all_observers_outside_the_lock_and_is_once_only() {
        let (handle, state) = pair(None);
        assert_eq!(handle.wait_timeout(Duration::ZERO).unwrap(), None);
        let wakes = Arc::new(AtomicUsize::new(0));
        let mut clones = Vec::new();
        for panic in [true, false] {
            let waker = Waker::from(Arc::new(Observer {
                wakes: wakes.clone(),
                panic,
                state: Arc::downgrade(&state),
            }));
            let mut clone = handle.clone();
            assert!(
                Pin::new(&mut clone)
                    .poll(&mut Context::from_waker(&waker))
                    .is_pending()
            );
            clones.push(clone);
        }
        state.publish(42);
        state.publish(99);
        assert_eq!(wakes.load(Ordering::Relaxed), 2);
        for mut observer in clones {
            assert_eq!(observer.wait().unwrap(), 42);
            assert_eq!(
                Pin::new(&mut observer).poll(&mut Context::from_waker(Waker::noop())),
                Poll::Ready(Ok(42))
            );
        }
    }
    #[test]
    fn registering_a_future_cannot_lose_concurrent_completion() {
        for _ in 0..64 {
            let (mut handle, state) = pair(None);
            let wakes = Arc::new(AtomicUsize::new(0));
            let waker = Waker::from(Arc::new(Observer {
                wakes: wakes.clone(),
                panic: false,
                state: Arc::downgrade(&state),
            }));
            let thread = std::thread::spawn(move || state.publish(7));
            let first = Pin::new(&mut handle).poll(&mut Context::from_waker(&waker));
            thread.join().unwrap();
            if first.is_pending() {
                assert_eq!(wakes.load(Ordering::Relaxed), 1);
            }
            assert_eq!(handle.wait().unwrap(), 7);
        }
    }
}
