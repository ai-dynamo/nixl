// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Block-device devices: size and logical block size, and the checks that a configuration
//! must pass on a block device.
//!
//! See "Device types" in `docs/g3_contract.md`. The functions here never write.

use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;

use super::format::HEADER_BYTES;
use super::types::DeviceConfig;

/// Size and logical block size of an open block device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockDeviceInfo {
    /// `BLKGETSIZE64`: bytes addressable on the device.
    pub(super) size_bytes: u64,
    /// `BLKSSZGET`: logical block size, the alignment `O_DIRECT` requires.
    pub(super) logical_block_bytes: u64,
}

// `_IOR(0x12, 114, size_t)` and `_IO(0x12, 104)` of `<linux/fs.h>`. The generic ioctl
// encoding (direction in the top two bits) is the one of x86_64 and aarch64.
const BLKSSZGET: u64 = 0x1268;
const BLKGETSIZE64: u64 =
    (2 << 30) | ((std::mem::size_of::<usize>() as u64) << 16) | (0x12 << 8) | 114;

/// Query the size and the logical block size of the block device at `path` (opened read-only,
/// without `O_EXCL`: nothing is claimed here).
pub(super) fn query(path: &str) -> std::io::Result<BlockDeviceInfo> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC)
        .open(path)?;
    let fd = file.as_raw_fd();
    let mut size: u64 = 0;
    // SAFETY: valid open fd; BLKGETSIZE64 stores one u64 through the pointer.
    if unsafe { libc::ioctl(fd, BLKGETSIZE64 as _, &mut size as *mut u64) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut block: libc::c_int = 0;
    // SAFETY: valid open fd; BLKSSZGET stores one int through the pointer.
    if unsafe { libc::ioctl(fd, BLKSSZGET as _, &mut block as *mut libc::c_int) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(BlockDeviceInfo {
        size_bytes: size,
        logical_block_bytes: u64::try_from(block).unwrap_or(0),
    })
}

/// Check a configuration against a block device. The rules:
///
/// * `allow_creation` is invalid: a block device is never created or sized by the store.
/// * `capacity_bytes` must not exceed the device size; a smaller value uses only the first
///   `capacity_bytes` of the device and leaves the rest untouched.
/// * The logical block size must be a power of two that divides the 4096-byte protocol
///   block (so every header, snapshot and extent offset is aligned for `O_DIRECT`), and with
///   `direct_io` the capacity must be a multiple of it.
pub(super) fn validate(config: &DeviceConfig, info: BlockDeviceInfo) -> Result<(), &'static str> {
    if config.allow_creation {
        return Err("allow_creation is invalid for a block device");
    }
    if config.capacity_bytes > info.size_bytes {
        return Err("capacity_bytes exceeds the size of the block device");
    }
    let block = info.logical_block_bytes;
    if block == 0 || !block.is_power_of_two() || block > HEADER_BYTES as u64 {
        return Err("unsupported logical block size of the block device");
    }
    if config.direct_io && !config.capacity_bytes.is_multiple_of(block) {
        return Err("capacity_bytes is not a multiple of the logical block size (direct_io)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(size: u64, block: u64) -> BlockDeviceInfo {
        BlockDeviceInfo {
            size_bytes: size,
            logical_block_bytes: block,
        }
    }

    fn config(capacity: u64) -> DeviceConfig {
        DeviceConfig {
            capacity_bytes: capacity,
            ..Default::default()
        }
    }

    #[test]
    fn capacity_up_to_the_device_size() {
        let size = 64 << 20;
        assert_eq!(validate(&config(size), info(size, 512)), Ok(()));
        assert_eq!(validate(&config(size - 4096), info(size, 512)), Ok(()));
        assert!(validate(&config(size + 1), info(size, 512)).is_err());
    }

    #[test]
    fn allow_creation_is_invalid() {
        let c = DeviceConfig {
            allow_creation: true,
            ..config(1 << 20)
        };
        assert!(validate(&c, info(1 << 20, 512)).is_err());
    }

    #[test]
    fn logical_block_size_must_divide_the_protocol_block() {
        for block in [512, 1024, 2048, 4096] {
            assert_eq!(validate(&config(1 << 20), info(1 << 20, block)), Ok(()));
        }
        for block in [0, 300, 8192] {
            assert!(validate(&config(1 << 20), info(1 << 20, block)).is_err());
        }
    }

    #[test]
    fn direct_io_capacity_is_block_aligned() {
        let c = DeviceConfig {
            direct_io: true,
            ..config((1 << 20) + 512)
        };
        assert!(validate(&c, info(2 << 20, 4096)).is_err());
        assert_eq!(validate(&c, info(2 << 20, 512)), Ok(()));
        // Buffered I/O has no such constraint.
        assert_eq!(
            validate(&config((1 << 20) + 512), info(2 << 20, 4096)),
            Ok(())
        );
    }

    #[test]
    fn query_rejects_a_regular_file() {
        let path = std::env::temp_dir().join(format!("ssd_pooling-blk-{}", std::process::id()));
        std::fs::write(&path, [0u8; 4096]).unwrap();
        // BLKGETSIZE64 on a regular file fails with ENOTTY.
        assert!(query(path.to_str().unwrap()).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
