// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Block-device disks over real NIXL I/O, on a loop device the tests create themselves.
//!
//! Every test makes its own loop device over a file in a private temporary directory (never
//! an existing block device) and detaches it and removes the directory when it ends, also
//! when it fails (`LoopDevice` is RAII). Creating a loop device needs `/dev/loop-control`, the
//! kernel loop driver and privileges (`CAP_SYS_ADMIN`, or a privileged container). Without
//! them the tests print `SKIP: ...` and pass, unless `NSP_REQUIRE_BLOCK_DEVICE=1` is set: then
//! they fail.
//!
//! Tests are serialised: several POSIX agents in one process are fragile.

use std::ffi::CString;
use std::future::Future;
use std::io::{Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Mutex;
use std::time::Duration;

use ssd_pooling::g3::types::{
    CloseMode, CloseStatus, DeviceConfig, InitStatus, Key, LocalG3Config, RegistrationStatus,
    RegistrationToken, Removal, Status,
};
use ssd_pooling::g3::{BatchResult, LocalG3, LocalStorage, Transfer};
use ssd_pooling::nixl_rt::{AgentRuntime, AgentThread, AgentThreadConfig};

static SERIAL: Mutex<()> = Mutex::new(());
const UNIT: u64 = 4096;
/// Size of the backing file of a loop device.
const DEVICE_BYTES: u64 = 16 << 20;
const OBJECT_BYTES: usize = 5000;
const KEYS: usize = 4;

// ---------------------------------------------------------------------------------------------
// Loop device (RAII)
// ---------------------------------------------------------------------------------------------

const LOOP_SET_FD: u64 = 0x4C00;
const LOOP_CLR_FD: u64 = 0x4C01;
const LOOP_SET_STATUS64: u64 = 0x4C04;
const LOOP_CTL_GET_FREE: u64 = 0x4C82;
const LO_FLAGS_AUTOCLEAR: u32 = 4;

/// `struct loop_info64` of `<linux/loop.h>`.
#[repr(C)]
struct LoopInfo64 {
    device: u64,
    inode: u64,
    rdevice: u64,
    offset: u64,
    size_limit: u64,
    number: u32,
    encrypt_type: u32,
    encrypt_key_size: u32,
    flags: u32,
    file_name: [u8; 64],
    crypt_name: [u8; 64],
    encrypt_key: [u8; 32],
    init: [u64; 2],
}

/// A loop device over a temporary file. Dropping it detaches the device and removes the
/// directory with the backing file and the private device node.
struct LoopDevice {
    dir: PathBuf,
    /// Node of the device inside `dir` (not in `/dev`, which a container may not refresh).
    node: PathBuf,
    /// Holds the device attached; closed after `LOOP_CLR_FD`.
    fd: OwnedFd,
}

fn ioctl_ptr<T>(fd: i32, request: u64, arg: *const T) -> std::io::Result<i32> {
    // SAFETY: valid fd; `arg` points to the structure the request expects (or is null for
    // requests without argument).
    let rc = unsafe { libc::ioctl(fd, request as _, arg) };
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

fn open_path(path: &Path, flags: i32) -> std::io::Result<OwnedFd> {
    let c = CString::new(path.to_str().unwrap()).unwrap();
    // SAFETY: valid NUL-terminated path; the result is checked.
    let fd = unsafe { libc::open(c.as_ptr(), flags | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a fresh descriptor we own.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

impl LoopDevice {
    /// Attach a new zero-filled backing file as a free loop device. `Err` says why not.
    fn create(name: &str) -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!(
            "ssd_pooling-blockdev-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|e| format!("temp dir: {e}"))?;
        // From here on `Drop` of the partial value cleans up.
        let result = Self::attach(&dir);
        if result.is_err() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        result
    }

    fn attach(dir: &Path) -> Result<Self, String> {
        let backing = dir.join("backing.img");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&backing)
            .map_err(|e| format!("backing file: {e}"))?;
        file.set_len(DEVICE_BYTES)
            .map_err(|e| format!("backing file size: {e}"))?;
        let control = open_path(Path::new("/dev/loop-control"), libc::O_RDWR)
            .map_err(|e| format!("/dev/loop-control: {e}"))?;
        let mut last = String::new();
        // Another process may take the free device between the two calls: try a few times.
        for _ in 0..8 {
            let number = ioctl_ptr(
                control.as_raw_fd(),
                LOOP_CTL_GET_FREE,
                std::ptr::null::<u8>(),
            )
            .map_err(|e| format!("LOOP_CTL_GET_FREE: {e}"))?;
            let node = dir.join(format!("loop{number}"));
            let c = CString::new(node.to_str().unwrap()).unwrap();
            // SAFETY: valid path; creates a node in our private directory.
            let rc = unsafe {
                libc::mknod(
                    c.as_ptr(),
                    libc::S_IFBLK | 0o600,
                    libc::makedev(7, number as u32),
                )
            };
            if rc != 0 {
                return Err(format!(
                    "mknod {}: {}",
                    node.display(),
                    std::io::Error::last_os_error()
                ));
            }
            let fd = open_path(&node, libc::O_RDWR)
                .map_err(|e| format!("open {}: {e}", node.display()))?;
            match ioctl_ptr(
                fd.as_raw_fd(),
                LOOP_SET_FD,
                file.as_raw_fd() as usize as *const u8,
            ) {
                Ok(_) => {
                    // The kernel detaches the device when its last descriptor closes, so a
                    // killed test process leaves nothing behind.
                    let info = LoopInfo64 {
                        device: 0,
                        inode: 0,
                        rdevice: 0,
                        offset: 0,
                        size_limit: 0,
                        number: 0,
                        encrypt_type: 0,
                        encrypt_key_size: 0,
                        flags: LO_FLAGS_AUTOCLEAR,
                        file_name: [0; 64],
                        crypt_name: [0; 64],
                        encrypt_key: [0; 32],
                        init: [0; 2],
                    };
                    let dev = Self {
                        dir: dir.to_path_buf(),
                        node,
                        fd,
                    };
                    ioctl_ptr(dev.fd.as_raw_fd(), LOOP_SET_STATUS64, &info)
                        .map_err(|e| format!("LOOP_SET_STATUS64: {e}"))?;
                    return Ok(dev);
                }
                Err(e) => {
                    last = format!("LOOP_SET_FD: {e}");
                    let _ = std::fs::remove_file(&node);
                }
            }
        }
        Err(last)
    }

    fn path(&self) -> String {
        self.node.to_string_lossy().into_owned()
    }
}

impl Drop for LoopDevice {
    fn drop(&mut self) {
        // Detaches now when nobody else has the device open, otherwise on the last close
        // (autoclear). Errors cannot be reported from `drop`.
        let _ = ioctl_ptr(self.fd.as_raw_fd(), LOOP_CLR_FD, std::ptr::null::<u8>());
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A loop device for the test `name`, or `None` (after printing why) when the machine cannot
/// make one. With `NSP_REQUIRE_BLOCK_DEVICE=1` that is a failure.
fn loop_device_or_skip(name: &str) -> Option<LoopDevice> {
    match LoopDevice::create(name) {
        Ok(dev) => Some(dev),
        Err(why) => {
            let message = format!("cannot create a loop device ({why})");
            if std::env::var("NSP_REQUIRE_BLOCK_DEVICE").is_ok_and(|v| v == "1") {
                panic!("NSP_REQUIRE_BLOCK_DEVICE=1: {message}");
            }
            eprintln!("SKIP {name}: {message}; set NSP_REQUIRE_BLOCK_DEVICE=1 to fail instead");
            None
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Agent harness
// ---------------------------------------------------------------------------------------------

struct Buf {
    ptr: *mut u8,
    len: usize,
}

impl Buf {
    fn new(len: usize) -> Self {
        let mut p: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer, power-of-two alignment.
        assert_eq!(unsafe { libc::posix_memalign(&mut p, 4096, len) }, 0);
        // SAFETY: p points to len writable bytes.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, len) };
        Self { ptr: p.cast(), len }
    }
    fn addr(&self) -> usize {
        self.ptr as usize
    }
    fn slice(&self) -> &[u8] {
        // SAFETY: our allocation.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    fn slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: allocated by posix_memalign.
        unsafe { libc::free(self.ptr.cast()) };
    }
}

fn pattern(i: usize, size: usize) -> Vec<u8> {
    (0..size).map(|j| ((i * 31 + j) % 251) as u8).collect()
}

/// Run `f` as a task on a fresh agent thread; panics inside fail the test.
fn run_agent<F, Fut>(f: F)
where
    F: FnOnce(AgentRuntime) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + 'static,
{
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let thread = AgentThread::start(AgentThreadConfig::default()).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    thread
        .submit(move |rt| {
            let rt2 = rt.clone();
            let h = rt.spawn_local(async move { f(rt2).await });
            rt.spawn_local(async move {
                let _ = tx.send(h.await.is_ok());
            });
        })
        .unwrap();
    let ok = rx
        .recv_timeout(Duration::from_secs(300))
        .expect("test timed out");
    thread.shutdown();
    assert!(ok, "task panicked");
}

fn g3_config(clean_start: bool) -> LocalG3Config {
    LocalG3Config {
        polling_interval: Duration::from_micros(20),
        clean_start,
        ..Default::default()
    }
}

/// Configuration of a block device (or of a regular file when `create`).
fn device(path: &str, capacity: u64, direct: bool, create: bool) -> DeviceConfig {
    DeviceConfig {
        device_id: 1,
        path: path.to_owned(),
        allow_creation: create,
        capacity_bytes: capacity,
        unit_bytes: UNIT,
        min_object_bytes: 1,
        max_key_bytes: 256,
        direct_io: direct,
    }
}

struct Env {
    g3: Rc<LocalG3>,
    token: RegistrationToken,
    buf: Buf,
}

impl Env {
    async fn open(
        rt: &AgentRuntime,
        clean_start: bool,
        config: DeviceConfig,
    ) -> (Self, InitStatus) {
        let g3 = Rc::new(LocalG3::new(rt.clone(), g3_config(clean_start)));
        let st = g3.init(vec![config]).await;
        let buf = Buf::new(1 << 20);
        let token = if st == InitStatus::Success {
            let r = g3.register_memory(buf.addr(), buf.len as u64);
            assert_eq!(r.status, RegistrationStatus::Success);
            r.token
        } else {
            RegistrationToken::default()
        };
        (Self { g3, token, buf }, st)
    }

    async fn open_ok(rt: &AgentRuntime, clean_start: bool, config: DeviceConfig) -> Self {
        let (e, st) = Self::open(rt, clean_start, config).await;
        assert_eq!(st, InitStatus::Success);
        e
    }

    /// Transfer of key `k` through slot `slot` (32 KiB of the buffer each).
    fn xfer(&self, k: usize, slot: usize) -> Transfer {
        Transfer {
            identity: key(k),
            device_id: 1,
            registration: self.token,
            address: self.buf.addr() + slot * 32768,
            logical_bytes: OBJECT_BYTES as u64,
            ..Default::default()
        }
    }

    async fn store(&mut self, k: usize) {
        self.buf.slice_mut()[k * 32768..k * 32768 + OBJECT_BYTES]
            .copy_from_slice(&pattern(k, OBJECT_BYTES));
        let r = self.g3.store(vec![self.xfer(k, k)]).await;
        assert!(all(&r, Status::Success), "store {k}: {r:?}");
    }

    async fn load_ok(&mut self, k: usize) {
        self.buf.slice_mut().fill(0xA5);
        let r = self.g3.load(vec![self.xfer(k, k)]).await;
        assert!(all(&r, Status::Success), "load {k}: {r:?}");
        assert_eq!(
            &self.buf.slice()[k * 32768..k * 32768 + OBJECT_BYTES],
            &pattern(k, OBJECT_BYTES)[..],
            "key {k} differs"
        );
    }

    async fn load_missing(&self, k: usize) {
        let r = self.g3.load(vec![self.xfer(k, k)]).await;
        assert_eq!(r.items, [Status::NotFound], "load of missing {k}: {r:?}");
    }

    async fn delete(&self, k: usize) {
        let r = self
            .g3
            .remove(vec![Removal {
                identity: key(k),
                device_id: 1,
            }])
            .await;
        assert!(all(&r, Status::Success), "remove {k}: {r:?}");
    }

    async fn close(self) {
        assert_eq!(
            self.g3.close(CloseMode::Clean).await.status,
            CloseStatus::Success
        );
    }
}

fn key(k: usize) -> Key {
    Key::new("", format!("key-{k}"))
}

fn all(r: &BatchResult, s: Status) -> bool {
    r.status == Status::Success && r.items.iter().all(|&i| i == s)
}

/// The scenario every device type must pass: format (first open), store, load, delete,
/// checkpoint + restart with recovery, then `clean_start` restart that drops everything.
/// `first` is the configuration of the first open (a regular file is created there);
/// `later` the one of the restarts (the device exists).
async fn round_trip(rt: AgentRuntime, first: DeviceConfig, later: DeviceConfig) {
    let mut env = Env::open_ok(&rt, true, first).await;
    for k in 0..KEYS {
        env.store(k).await;
    }
    for k in 0..KEYS {
        env.load_ok(k).await;
    }
    env.delete(1).await;
    env.load_missing(1).await;
    assert_eq!(env.g3.checkpoint_for_test(1).await, CloseStatus::Success);
    env.close().await;

    // Restart without clean_start: recovery from the checkpoint.
    let mut env = Env::open_ok(&rt, false, later.clone()).await;
    assert_eq!(env.g3.list_keys().len(), KEYS - 1);
    for k in [0, 2, 3] {
        env.load_ok(k).await;
    }
    env.load_missing(1).await;
    // The recovered device accepts new stores (allocator rebuilt) and deletes.
    env.store(1).await;
    env.delete(0).await;
    env.close().await;

    // clean_start: the old keys are gone and the device works again.
    let mut env = Env::open_ok(&rt, true, later.clone()).await;
    assert_eq!(env.g3.list_keys().len(), 0);
    env.load_missing(2).await;
    env.store(2).await;
    env.load_ok(2).await;
    env.close().await;

    // Without clean_start the third incarnation is recovered as well.
    let mut env = Env::open_ok(&rt, false, later).await;
    assert_eq!(env.g3.list_keys().len(), 1);
    env.load_ok(2).await;
    env.close().await;
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[test]
fn block_device_round_trip_all_open_modes() {
    for direct in [false, true] {
        let name = format!("round-trip-{direct}");
        let Some(dev) = loop_device_or_skip(&name) else {
            return;
        };
        let path = dev.path();
        // Use a capacity below the device size for the odd modes: only a prefix is used.
        let capacity = if direct {
            DEVICE_BYTES / 2
        } else {
            DEVICE_BYTES
        };
        let config = device(&path, capacity, direct, false);
        run_agent(move |rt| round_trip(rt, config.clone(), config));
        drop(dev);
    }
}

/// The same scenario on a regular file: the reference behaviour the block-device runs match.
#[test]
fn regular_file_round_trip_reference() {
    let dir = std::env::temp_dir().join(format!("ssd_pooling-blockdev-ref-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("file.bin").to_string_lossy().into_owned();
    let first = device(&path, 4 << 20, false, true);
    let later = device(&path, 4 << 20, false, false);
    run_agent(move |rt| round_trip(rt, first, later));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn blank_block_device_is_formatted_only_on_clean_start() {
    let Some(dev) = loop_device_or_skip("blank") else {
        return;
    };
    let config = device(&dev.path(), DEVICE_BYTES, false, false);
    run_agent(move |rt| async move {
        let (_e, st) = Env::open(&rt, false, config.clone()).await;
        assert_eq!(st, InitStatus::InvalidArgument, "blank without clean_start");
        let (e, st) = Env::open(&rt, true, config.clone()).await;
        assert_eq!(st, InitStatus::Success, "blank with clean_start");
        e.close().await;
        // Now it holds a header: a plain restart recovers it.
        let e = Env::open_ok(&rt, false, config).await;
        e.close().await;
    });
}

#[test]
fn non_blank_block_device_is_never_formatted() {
    let Some(dev) = loop_device_or_skip("foreign") else {
        return;
    };
    // Foreign data inside the header region (the magic of an ext4 superblock, say), written
    // through the device itself; the descriptor is closed before the store opens it.
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&dev.node)
            .unwrap();
        file.seek(SeekFrom::Start(1080)).unwrap();
        file.write_all(&[0x53, 0xEF]).unwrap();
        file.sync_all().unwrap();
    }
    let before = std::fs::read(&dev.node).unwrap();
    let config = device(&dev.path(), DEVICE_BYTES, false, false);
    run_agent(move |rt| async move {
        for clean_start in [false, true] {
            let (_e, st) = Env::open(&rt, clean_start, config.clone()).await;
            assert_eq!(st, InitStatus::InvalidArgument, "clean_start={clean_start}");
        }
    });
    let after = std::fs::read(&dev.node).unwrap();
    assert!(before == after, "a rejected device must stay untouched");
}

#[test]
fn block_device_configuration_errors() {
    let Some(dev) = loop_device_or_skip("config") else {
        return;
    };
    let path = dev.path();
    run_agent(move |rt| async move {
        let too_big = device(&path, DEVICE_BYTES + UNIT, false, false);
        let (_e, st) = Env::open(&rt, true, too_big).await;
        assert_eq!(st, InitStatus::InvalidArgument, "capacity above the device");
        let creating = device(&path, DEVICE_BYTES, false, true);
        let (_e, st) = Env::open(&rt, true, creating).await;
        assert_eq!(st, InitStatus::InvalidArgument, "allow_creation");
        // A loop device reports a 512-byte logical block: a capacity that is not a multiple
        // of it is refused with direct_io, accepted without.
        let unaligned = device(&path, DEVICE_BYTES - 256, true, false);
        let (_e, st) = Env::open(&rt, true, unaligned).await;
        assert_eq!(
            st,
            InitStatus::InvalidArgument,
            "unaligned capacity, direct_io"
        );
        let unaligned = device(&path, DEVICE_BYTES - 256, false, false);
        let (e, st) = Env::open(&rt, true, unaligned).await;
        assert_eq!(st, InitStatus::Success, "unaligned capacity, buffered");
        e.close().await;
    });
}
