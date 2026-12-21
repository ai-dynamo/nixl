// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Periodic `timerfd` made awaitable through tokio's `AsyncFd`.
//!
//! tokio timers have 1 ms granularity; sub-millisecond idle polling needs a kernel timer fd.

use std::os::fd::{AsRawFd, RawFd};
use std::time::Duration;

use tokio::io::unix::AsyncFd;

struct OwnedTimer(RawFd);

impl AsRawFd for OwnedTimer {
    fn as_raw_fd(&self) -> RawFd {
        self.0
    }
}

impl Drop for OwnedTimer {
    fn drop(&mut self) {
        // SAFETY: the fd was created by timerfd_create and is owned by us.
        unsafe { libc::close(self.0) };
    }
}

/// Periodic timer; [`TimerFd::tick`] completes once per period.
pub(crate) struct TimerFd {
    fd: AsyncFd<OwnedTimer>,
}

impl TimerFd {
    /// Create a timer ticking every `period` (must be called inside a tokio runtime).
    pub(crate) fn new(period: Duration) -> std::io::Result<Self> {
        // SAFETY: plain syscall; result checked below.
        let fd = unsafe {
            libc::timerfd_create(
                libc::CLOCK_MONOTONIC,
                libc::TFD_NONBLOCK | libc::TFD_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let owned = OwnedTimer(fd); // closes on any error below
        let period = period.max(Duration::from_nanos(1));
        let ts = libc::timespec {
            tv_sec: period.as_secs() as libc::time_t,
            tv_nsec: i64::from(period.subsec_nanos()),
        };
        let spec = libc::itimerspec {
            it_interval: ts,
            it_value: ts,
        };
        // SAFETY: fd is a valid timerfd, `spec` outlives the call.
        if unsafe { libc::timerfd_settime(fd, 0, &spec, std::ptr::null_mut()) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `owned` owns a valid, non-blocking timerfd that stays open (and is never
        // replaced) for as long as the AsyncFd lives.
        let fd = unsafe { AsyncFd::register(owned) }
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        Ok(Self { fd })
    }

    /// Wait for the next tick and consume it.
    pub(crate) async fn tick(&self) -> std::io::Result<()> {
        loop {
            let mut g = self.fd.readable().await?;
            let r = g.try_io(|inner| {
                let mut n: u64 = 0;
                // SAFETY: reading 8 bytes into a valid u64 from a timerfd.
                let rc = unsafe { libc::read(inner.get_ref().0, (&mut n as *mut u64).cast(), 8) };
                if rc < 0 {
                    Err(std::io::Error::last_os_error())
                } else {
                    Ok(())
                }
            });
            if let Ok(res) = r {
                return res;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let t = TimerFd::new(Duration::from_micros(200)).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                t.tick().await.unwrap();
            }
            assert!(t0.elapsed() >= Duration::from_micros(800));
        });
    }
}
