// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Liveness locks: for each attachment the connector holds a write lock on a
//! memfd of its own and sends the memfd to NSClient, which tests the lock.
//!
//! A free lock tells NSClient that the connector has ended access to the
//! attachment's shared memory. The lock ends in one of two ways:
//!
//! - The connector process exits or executes another program. This frees
//!   the attachment of a connector that crashed.
//! - The connector drops the last mapping of the attachment. Every region
//!   mapping and the completion mapping, which the records' tokens share,
//!   keep the lock (see [`crate::attach::ConnectorAttachment`]). This frees
//!   an old attachment's staging and records when a connector reattaches in
//!   the same process.
//!
//! The connector never releases the lock as a protocol step: detach goes
//! over the socket, and the lock ends only once the connector's side is
//! closed.
//!
//! Only NSClient tests a lock, because only NSClient needs evidence that its
//! peer has ended access to the shared memory: NSClient reuses that memory
//! afterwards. The connector frees no shared memory, and learns that NSClient
//! has ended from the socket.
//!
//! The lock is an open file description (OFD) lock (`F_OFD_SETLK`) on a
//! description that never leaves the holder. The holder sends a second
//! description of the same memfd, opened through `/proc/self/fd`, so the
//! connector needs `/proc` mounted. The kernel releases the lock when the
//! last descriptor of the locked description closes: when the lock is
//! dropped, or when the holder exits or executes another program (the
//! descriptor is close-on-exec). A forked child gives up its copy at once
//! (see `LivenessLock::new`). Closing any other descriptor of the memfd,
//! such as a copy that NSClient sent back, leaves the lock in place. A POSIX
//! record lock would not: the kernel releases it when the holder closes any
//! descriptor of the file.

use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};

use rustix::fs::{MemfdFlags, SealFlags};
use rustix::io::Errno;

/// Seals of a liveness memfd: it stays empty and its seals are final.
pub const LIVENESS_SEALS: SealFlags = SealFlags::SHRINK
    .union(SealFlags::GROW)
    .union(SealFlags::WRITE)
    .union(SealFlags::SEAL);

#[derive(Debug, thiserror::Error)]
pub enum LivenessError {
    #[error("liveness descriptor is not an empty memfd with the liveness seals")]
    NotLivenessMemfd,
    #[error("the peer does not hold its liveness lock")]
    NotHeld,
    #[error("the liveness memfd holds a lock other than a whole-file OFD write lock")]
    WrongLock,
    #[error("liveness lock system call failed: {0}")]
    Io(#[from] Errno),
}

/// The connector's liveness lock for one attachment.
///
/// Keep it until this side of the attachment is closed, that is, until this
/// side has ended all access to the attachment's shared memory. Dropping it
/// releases the lock, and the peer then sees this side as gone; there is no
/// other way to release it.
#[derive(Debug)]
pub struct LivenessLock {
    /// The description that holds the lock. It never leaves this process.
    #[allow(dead_code, reason = "held for its lock, which closing it releases")]
    locked: OwnedFd,
    /// A second description of the same memfd, the one sent to the peer.
    sent: OwnedFd,
}

impl LivenessLock {
    /// Creates an empty sealed memfd, write-locks one description of it and
    /// opens a second description to send.
    ///
    /// A child that `fork` creates does not keep the lock: a `pthread_atfork`
    /// child handler replaces the lock descriptor there. The handlers stay
    /// registered for the life of the process.
    pub fn new() -> Result<Self, LivenessError> {
        let locked = rustix::fs::memfd_create(
            c"nixl-store-liveness",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )?;
        rustix::fs::fcntl_add_seals(&locked, LIVENESS_SEALS)?;
        // `File::open` opens read-only and close-on-exec.
        let sent = std::fs::File::open(format!("/proc/self/fd/{}", locked.as_raw_fd()))
            .map_err(|error| Errno::from_io_error(&error).unwrap_or(Errno::IO))?
            .into();
        let this = Self { locked, sent };
        // Registered before locking: a child forked in between gets an
        // unlocked descriptor, which is harmless.
        fork::register(this.locked.as_raw_fd(), this.sent.as_raw_fd())?;
        lock(this.locked.as_fd(), libc::F_OFD_SETLK, libc::F_WRLCK)?;
        Ok(this)
    }
}

impl Drop for LivenessLock {
    /// Unregisters the descriptors before the fields close them, so that a
    /// concurrent fork never replaces a descriptor number already reused.
    fn drop(&mut self) {
        fork::unregister(self.locked.as_raw_fd());
    }
}

impl AsFd for LivenessLock {
    /// The description to send to the peer, not the locked one.
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.sent.as_fd()
    }
}

/// What the peer's liveness lock shows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PeerState {
    /// The peer holds its lock, so it may still access the shared memory.
    Alive,
    /// The lock is free: the peer exited or executed another program, or
    /// its side of the attachment is closed.
    Gone,
}

/// The peer's liveness memfd, received in the handshake.
#[derive(Debug)]
pub struct PeerLiveness {
    fd: OwnedFd,
}

impl PeerLiveness {
    /// Checks a received liveness memfd and that the peer holds a whole-file
    /// OFD write lock on it.
    pub(crate) fn from_received(fd: OwnedFd) -> Result<Self, LivenessError> {
        let seals =
            rustix::fs::fcntl_get_seals(&fd).map_err(|_| LivenessError::NotLivenessMemfd)?;
        if !seals.contains(LIVENESS_SEALS) || rustix::fs::fstat(&fd)?.st_size != 0 {
            return Err(LivenessError::NotLivenessMemfd);
        }
        let peer = Self { fd };
        if peer.check()? == PeerState::Gone {
            return Err(LivenessError::NotHeld);
        }
        Ok(peer)
    }

    /// Tests the peer's lock without waiting.
    ///
    /// A lock other than a whole-file OFD write lock is an error, not
    /// [`PeerState::Gone`]: the peer broke the protocol, and the lock is no
    /// evidence that the peer ended access.
    pub fn check(&self) -> Result<PeerState, LivenessError> {
        let lock = lock(self.fd.as_fd(), libc::F_OFD_GETLK, libc::F_WRLCK)?;
        if lock.l_type == libc::F_UNLCK as libc::c_short {
            return Ok(PeerState::Gone);
        }
        // `F_OFD_GETLK` also reports a conflicting POSIX record lock, with
        // its holder's pid in `l_pid`; an OFD lock reports -1.
        let whole_file_ofd_write = lock.l_type == libc::F_WRLCK as libc::c_short
            && lock.l_pid == -1
            && lock.l_start == 0
            && lock.l_len == 0;
        if whole_file_ofd_write {
            Ok(PeerState::Alive)
        } else {
            Err(LivenessError::WrongLock)
        }
    }
}

/// The received liveness memfd. Do not lock it: any lock besides the peer's
/// own makes [`PeerLiveness::check`] report [`LivenessError::WrongLock`].
impl AsFd for PeerLiveness {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// Keeps the liveness locks out of children that `fork` creates.
///
/// A child inherits every descriptor, including each lock descriptor. Linux
/// has no close-on-fork flag, so the child would hold the lock until it
/// exits or executes another program, and NSClient would see the
/// connector's end only then. A `pthread_atfork` child handler instead
/// replaces each lock descriptor in the child with a copy of its sent
/// descriptor (`dup3`), which drops the child's reference to the locked
/// description. The descriptor number stays open in the child, so the
/// child's copy of a [`LivenessLock`] closes nothing else if it is dropped.
///
/// The handlers run on `fork` and `pthread_atfork`-aware wrappers such as
/// Python's `os.fork`. `vfork`, raw `clone` and glibc's `_Fork` skip them;
/// a child made so keeps the lock until it exits or executes another
/// program, which reports the connector's end late, never early. The
/// handlers stay registered for the life of the process, so this library
/// must not be unloaded once it has made a lock.
mod fork {
    use std::cell::UnsafeCell;
    use std::os::fd::RawFd;
    use std::sync::OnceLock;

    use rustix::io::Errno;

    /// The (lock descriptor, sent descriptor) pairs of the live locks, under
    /// a pthread mutex that the prepare handler holds across `fork`.
    struct Registry {
        mutex: UnsafeCell<libc::pthread_mutex_t>,
        pairs: UnsafeCell<Vec<(RawFd, RawFd)>>,
    }

    // SAFETY: `pairs` is accessed only with `mutex` held, or in the child
    // handler, where the forking thread holds it and is the only thread.
    unsafe impl Sync for Registry {}

    static REGISTRY: Registry = Registry {
        mutex: UnsafeCell::new(libc::PTHREAD_MUTEX_INITIALIZER),
        pairs: UnsafeCell::new(Vec::new()),
    };

    /// Result of the one `pthread_atfork` call.
    static HANDLERS: OnceLock<libc::c_int> = OnceLock::new();

    /// Runs `f` on the pairs with the mutex held.
    fn with_pairs<R>(f: impl FnOnce(&mut Vec<(RawFd, RawFd)>) -> R) -> R {
        // SAFETY: the mutex is initialized and this thread does not hold it.
        unsafe { libc::pthread_mutex_lock(REGISTRY.mutex.get()) };
        // SAFETY: the mutex is held, so no other reference to `pairs` exists.
        let result = f(unsafe { &mut *REGISTRY.pairs.get() });
        // SAFETY: this thread holds the mutex.
        unsafe { libc::pthread_mutex_unlock(REGISTRY.mutex.get()) };
        result
    }

    pub(super) fn register(locked: RawFd, sent: RawFd) -> Result<(), Errno> {
        let installed = *HANDLERS.get_or_init(|| {
            // SAFETY: the handlers are `extern "C"` functions that live for
            // the whole process.
            unsafe { libc::pthread_atfork(Some(prepare), Some(parent), Some(child)) }
        });
        if installed != 0 {
            return Err(Errno::from_raw_os_error(installed));
        }
        with_pairs(|pairs| pairs.push((locked, sent)));
        Ok(())
    }

    pub(super) fn unregister(locked: RawFd) {
        with_pairs(|pairs| {
            if let Some(position) = pairs.iter().position(|&(fd, _)| fd == locked) {
                pairs.swap_remove(position);
            }
        });
    }

    extern "C" fn prepare() {
        // SAFETY: the mutex is initialized; the forking thread is never
        // inside `with_pairs`.
        unsafe { libc::pthread_mutex_lock(REGISTRY.mutex.get()) };
    }

    extern "C" fn parent() {
        // SAFETY: `prepare` locked the mutex on this thread.
        unsafe { libc::pthread_mutex_unlock(REGISTRY.mutex.get()) };
    }

    /// Runs in the child, which has one thread: only async-signal-safe calls,
    /// no allocation.
    extern "C" fn child() {
        // SAFETY: `prepare` locked the mutex before the fork, so `pairs` is
        // consistent, and this is the only thread.
        let pairs = unsafe { &*REGISTRY.pairs.get() };
        for &(locked, sent) in pairs {
            // SAFETY: both descriptors were open at the fork. A failure
            // leaves the child holding the lock, which is late, never early.
            unsafe { libc::dup3(sent, locked, libc::O_CLOEXEC) };
        }
        // SAFETY: the forking thread, now the child's thread, holds it.
        unsafe { libc::pthread_mutex_unlock(REGISTRY.mutex.get()) };
    }
}

/// Runs the OFD lock command `cmd` with lock type `kind` on the whole file.
fn lock(fd: BorrowedFd<'_>, cmd: libc::c_int, kind: libc::c_int) -> Result<libc::flock, Errno> {
    // SAFETY: `flock` is plain data, valid when zeroed; OFD commands require
    // `l_pid` to be 0.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    lock.l_type = kind as _;
    lock.l_whence = libc::SEEK_SET as _;
    // SAFETY: the fd is open for the call, and `lock` is valid for reads and
    // writes of a `flock`.
    if unsafe { libc::fcntl(fd.as_raw_fd(), cmd, &raw mut lock) } == -1 {
        let error = io::Error::last_os_error();
        return Err(Errno::from_io_error(&error).unwrap_or(Errno::IO));
    }
    Ok(lock)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dup(fd: BorrowedFd<'_>) -> OwnedFd {
        rustix::io::fcntl_dupfd_cloexec(fd, 0).unwrap()
    }

    /// Waits until the peer's lock is free. A child that another test forks
    /// holds every lock of this process until its fork handler runs.
    fn gone(peer: &PeerLiveness) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if peer.check().unwrap() == PeerState::Gone {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        false
    }

    #[test]
    fn this_process_sees_its_own_lock_through_the_sent_description() {
        let lock = LivenessLock::new().unwrap();
        let peer = PeerLiveness::from_received(dup(lock.as_fd())).unwrap();
        assert_eq!(peer.check().unwrap(), PeerState::Alive);
        drop(lock);
        assert!(gone(&peer));
    }

    #[test]
    fn closing_a_copy_of_the_sent_description_keeps_the_lock() {
        // A peer can send this process's own liveness memfd back; closing
        // that copy must not release the lock.
        let lock = LivenessLock::new().unwrap();
        let peer = PeerLiveness::from_received(dup(lock.as_fd())).unwrap();
        drop(dup(lock.as_fd()));
        let reopened = std::fs::File::open(format!("/proc/self/fd/{}", lock.as_fd().as_raw_fd()));
        drop(reopened.unwrap());
        assert_eq!(peer.check().unwrap(), PeerState::Alive);
    }

    #[test]
    fn a_forked_child_does_not_keep_the_lock() {
        let lock = LivenessLock::new().unwrap();
        let peer = PeerLiveness::from_received(dup(lock.as_fd())).unwrap();
        let pipe = || {
            let mut ends = [0; 2];
            assert_eq!(
                // SAFETY: `ends` is valid for writes of two descriptors.
                unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) },
                0
            );
            ends
        };
        let ([ready_read, ready_write], [go_read, go_write]) = (pipe(), pipe());
        let mut byte = 0u8;
        // SAFETY: the child calls only async-signal-safe functions.
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            // The child handler has run: tell the parent, wait, exit.
            // SAFETY: the descriptors are open and `byte` is one byte.
            unsafe {
                libc::write(ready_write, (&raw const byte).cast(), 1);
                libc::read(go_read, (&raw mut byte).cast(), 1);
                libc::_exit(0);
            }
        }
        assert!(pid > 0);
        assert_eq!(
            // SAFETY: as in the child.
            unsafe { libc::read(ready_read, (&raw mut byte).cast(), 1) },
            1
        );
        drop(lock);
        // The child still runs, and does not hold the lock.
        let state = peer.check().unwrap();
        let mut status = 0;
        // SAFETY: as above; `status` is valid for writes.
        unsafe {
            libc::write(go_write, (&raw const byte).cast(), 1);
            assert_eq!(libc::waitpid(pid, &raw mut status, 0), pid);
            for fd in [ready_read, ready_write, go_read, go_write] {
                libc::close(fd);
            }
        }
        assert_eq!(state, PeerState::Gone);
    }

    #[test]
    fn rejects_the_locked_description_itself() {
        // Through the locked description, the lock is this description's
        // own and does not conflict.
        let lock = LivenessLock::new().unwrap();
        assert!(matches!(
            PeerLiveness::from_received(dup(lock.locked.as_fd())),
            Err(LivenessError::NotHeld)
        ));
    }

    /// A liveness memfd whose lock description holds the lock `cmd` of type
    /// `kind` on `length` bytes from 0, and the description to send.
    fn memfd_locked_with(cmd: libc::c_int, kind: libc::c_int, length: i64) -> (OwnedFd, OwnedFd) {
        let locked =
            rustix::fs::memfd_create(c"liveness", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
                .unwrap();
        rustix::fs::fcntl_add_seals(&locked, LIVENESS_SEALS).unwrap();
        let sent = std::fs::File::open(format!("/proc/self/fd/{}", locked.as_raw_fd()))
            .unwrap()
            .into();
        // SAFETY: `flock` is plain data, valid when zeroed.
        let mut lock: libc::flock = unsafe { std::mem::zeroed() };
        lock.l_type = kind as _;
        lock.l_whence = libc::SEEK_SET as _;
        lock.l_len = length;
        assert_eq!(
            // SAFETY: the fd is open, and `lock` is a valid `flock`.
            unsafe { libc::fcntl(locked.as_raw_fd(), cmd, &raw mut lock) },
            0
        );
        (locked, sent)
    }

    #[test]
    fn rejects_a_posix_record_lock() {
        // The kernel releases a POSIX lock when its holder closes any
        // descriptor of the memfd, while the holder lives on.
        let (_locked, sent) = memfd_locked_with(libc::F_SETLK, libc::F_WRLCK, 0);
        assert!(matches!(
            PeerLiveness::from_received(sent),
            Err(LivenessError::WrongLock)
        ));
    }

    #[test]
    fn rejects_a_read_lock() {
        let (_locked, sent) = memfd_locked_with(libc::F_OFD_SETLK, libc::F_RDLCK, 0);
        assert!(matches!(
            PeerLiveness::from_received(sent),
            Err(LivenessError::WrongLock)
        ));
    }

    #[test]
    fn rejects_a_lock_on_part_of_the_memfd() {
        let (_locked, sent) = memfd_locked_with(libc::F_OFD_SETLK, libc::F_WRLCK, 1);
        assert!(matches!(
            PeerLiveness::from_received(sent),
            Err(LivenessError::WrongLock)
        ));
    }

    #[test]
    fn a_lock_that_changes_kind_is_an_error_not_gone() {
        let lock = LivenessLock::new().unwrap();
        let peer = PeerLiveness::from_received(dup(lock.as_fd())).unwrap();
        // The holder turns its write lock into a read lock.
        super::lock(lock.locked.as_fd(), libc::F_OFD_SETLK, libc::F_RDLCK).unwrap();
        assert!(matches!(peer.check(), Err(LivenessError::WrongLock)));
    }

    #[test]
    fn rejects_a_memfd_without_the_liveness_seals_or_with_data() {
        let unsealed =
            rustix::fs::memfd_create(c"unsealed", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
                .unwrap();
        assert!(matches!(
            PeerLiveness::from_received(unsealed),
            Err(LivenessError::NotLivenessMemfd)
        ));
        let region = crate::SealedMemfd::create(c"region", 4096).unwrap();
        assert!(matches!(
            PeerLiveness::from_received(dup(region.as_fd())),
            Err(LivenessError::NotLivenessMemfd)
        ));
        let eventfd = rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).unwrap();
        assert!(matches!(
            PeerLiveness::from_received(eventfd),
            Err(LivenessError::NotLivenessMemfd)
        ));
    }
}
